//! Stage 1d (`#3197`): Lean Cranelift backend targeting `temen-kernel` + `temen-runtime`.
//!
//! ## Architecture (`#3187` red-team refinements #1–#4)
//! - **Acyclic DAG:** `temen-kernel` (`#![forbid(unsafe_code)]`) <- `temen-jit::kernel_engine`
//!   <- `temen-runtime` (`Engine::Cranelift`).
//! - **Lean `KernelVmCtx`:** offset 0 is `domain_poll: *const AtomicU64` (pointing directly to
//!   `Domain`'s shared poll word; L1-shared read-only on the hot path), followed by Carrier-owned
//!   `fuel: *mut FuelCell` (Decision 30), `runtime_ctx`, window geometry (`mem_base`,
//!   `mem_reserved`, `mem_mapped`), unified `fn_table` carrying canonical 64-bit structural
//!   `TypeId`s (Invariant 10), `pages`, Stage 4 `got` slot, `trap_code`, and `carrier_tls`.
//! - **Hardware guard reuse:** runs guest code through `crate::mem::GuestWindow` +
//!   `crate::mem::run_guarded_kernel` (audited Linux/macOS/Windows SIGSEGV/VEH trap capture),
//!   with one outermost guard per Carrier OS thread (zero nested `sigsetjmp` scopes, `#3158`).
//! - **Configurable confinement (`BoundMode`):** supports both `BakedImmediate` and
//!   `DynamicVmCtx` (`mem_reserved` loaded once at function entry from `KernelVmCtx`) so we can
//!   benchmark dynamic bounds directly for Stage 4 compile-once PIC shared libraries.

use core::ffi::c_void;
use core::sync::atomic::{AtomicBool, AtomicI64, AtomicPtr, AtomicU64, AtomicU8, Ordering};
use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};

use cranelift_codegen::ir::condcodes::{FloatCC, IntCC};
use cranelift_codegen::ir::types::{
    F32, F32X4, F64, F64X2, I128, I16, I16X8, I32, I32X4, I64, I64X2, I8, I8X16,
};
use cranelift_codegen::ir::{
    AbiParam, AtomicRmwOp as ClifRmwOp, Block as ClifBlock, BlockArg, ConstantData, Endianness,
    FuncRef, InstBuilder, JumpTableData, MemFlags, SigRef, Signature, StackSlotData, StackSlotKind,
    Type, Value,
};
use cranelift_codegen::isa::CallConv;
use cranelift_frontend::{FunctionBuilder, FunctionBuilderContext, Variable};
use cranelift_jit::{JITBuilder, JITModule};
use cranelift_module::{FuncId, Linkage, Module};

use temen_ir::{
    errno, AtomicRmwOp, BinOp, CastOp, CmpOp, ConvOp, FCmpOp, FloatTy, Func, FuncType, ImplExport,
    Import, Inst, IntTy, IntUnOp, Module as IrModule, Ordering as IrOrdering, Terminator,
    TypeEntry, VBinOp, VBitBinOp, VCvtOp, VFCmpOp, VICmpOp, VIntBinOp, VIntUnOp, VNarrowOp,
    VPMinMaxOp, VReduceOp, VSatBinOp, VShape, VShiftOp, VTernaryOp, VUnOp, ValIdx, ValType,
    CAP_DYN_TYPE_ID, CAP_IMPORT_ATTACH_TYPE_ID, CAP_IMPORT_TYPE_ID, CAP_SELF_TYPE_ID,
};
use temen_kernel::{
    va_reservation_insert, va_reservation_overlaps, va_reservation_remove, BackedRun, FuelCell,
    GuestMem, MemSpaceId, PageProt, PageRun, ProtTable, SharedBacking, Trap, TypeId, VaReservation,
    MAX_CAP_ARGS, MAX_VA_RESERVATIONS,
};
use temen_snapshot::runtime::{ContextFramesKind, ContextFramesSnap, FrameSnap, FrameVal};

use crate::mem::{self, GuestWindow, Prot};

/// How memory bounds checks lower the window reservation bound (red-team refinement #4).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum BoundMode {
    /// Bake the compile-time `reserved` constant as an immediate in each bounds check (current
    /// `temen-jit` posture; ties machine code to one `size_log2`).
    BakedImmediate,
    /// Load `mem_reserved` once per function entry from `KernelVmCtx` into an SSA register so the
    /// same compiled machine code runs on any domain's window size (Stage 4 PIC-library ready).
    DynamicVmCtx,
}

/// Sentinel `unit_id` passed to `krt_thread_spawn` by Stage 4 PIC libraries (`#3192`): the low
/// 32 bits carry a domain `fn_table` slot index rather than a module-local function index.
pub const PIC_SLOT_UNIT_ID: u32 = u32::MAX;

/// Immutable indirect dispatch record (`#2680`, Stage 4 `#3192`): `type_id` at `+0` (canonical
/// 64-bit structural [`TypeId`], Invariant 10), `code_ptr` at `+8`, and `got` at `+16` (the
/// callee library's immutable `LibraryGot` pointer, or null for non-PIC modules).
///
/// Each dispatch table slot holds an `AtomicPtr<KernelFnRecord>`. `call.dyn` performs **one** load
/// of the slot pointer, checks `record.type_id` at `+0`, loads `record.code_ptr` at `+8` and
/// `record.got` at `+16`, and swaps `KernelVmCtx.got` across the indirect call. Because records are
/// immutable and live for the table's lifetime, concurrent `Jit.install` / `Jit.uninstall` on
/// another thread can never pair one install's `type_id`, `code_ptr`, and `got`.
#[repr(C)]
#[derive(Debug)]
pub struct KernelFnRecord {
    pub type_id: u64,
    pub code_ptr: AtomicPtr<u8>,
    pub got: *const c_void,
}

impl KernelFnRecord {
    #[inline]
    pub(crate) fn new(type_id: u64, code_ptr: *const u8, got: *const c_void) -> Self {
        Self {
            type_id,
            code_ptr: AtomicPtr::new(code_ptr as *mut u8),
            got,
        }
    }

    #[inline]
    pub fn load_code(&self) -> *const u8 {
        self.code_ptr.load(Ordering::Acquire) as *const u8
    }

    #[inline]
    pub(crate) fn store_code(&self, p: *const u8) {
        self.code_ptr.store(p as *mut u8, Ordering::Release);
    }
}

// SAFETY: `code_ptr` points into immutable finalized JIT memory (or null before D76 lazy compile);
// `got` points into immutable `KernelGot` storage owned by `KernelFnTable`; `type_id` is plain data.
unsafe impl Send for KernelFnRecord {}
unsafe impl Sync for KernelFnRecord {}

/// Static padding record for empty / uninstalled dispatch table slots. Its `type_id` is
/// [`TypeId::PADDING`] (never produced by [`TypeId::of_sig`]), so every `call.dyn` of it traps
/// `Trap::IndirectCallType` before reading `code_ptr`.
static KERNEL_PADDING_RECORD: KernelFnRecord = KernelFnRecord {
    type_id: TypeId::PADDING.0,
    code_ptr: AtomicPtr::new(core::ptr::null_mut()),
    got: core::ptr::null(),
};

/// How one `PicLayout::call_syms[i]` entry resolves during [`KernelFnTable::new_linked`].
#[derive(Clone, Copy, Debug)]
pub enum LinkedCallTarget {
    /// Direct cross-library call to `libs[lib_idx].own_records[func_idx]` with `libs[lib_idx]`'s GOT.
    LibFunc { lib_idx: usize, func_idx: u32 },
    /// Retained capability-import fallback: call this library's own `call_sym_cap_thunks[call_sym_idx]`
    /// with this library's own GOT (which holds the remapped domain import slot).
    CapThunk { call_sym_idx: usize },
}

/// Opaque, `Send + Sync`, `#![forbid(unsafe_code)]`-friendly handle to an immutable pinned
/// `LibraryGot` owned by a domain's [`KernelFnTable`] (`#3192`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KernelGotHandle(*const c_void);

impl KernelGotHandle {
    /// Null GOT handle for non-PIC modules/units.
    pub const NULL: Self = Self(core::ptr::null());

    #[inline]
    pub fn is_null(self) -> bool {
        self.0.is_null()
    }
}

impl Default for KernelGotHandle {
    fn default() -> Self {
        Self::NULL
    }
}

// SAFETY: non-null `KernelGotHandle`s are only constructed from immutable `Box<[u64]>` GOT
// allocations pinned inside a `KernelFnTable` for its full lifetime.
unsafe impl Send for KernelGotHandle {}
unsafe impl Sync for KernelGotHandle {}

/// Immutable per-domain-instance Global Offset Table (`Box<[u64]>`) owned by [`KernelFnTable`] for
/// the domain's lifetime (`#3192`).
struct OwnedLibraryGot {
    module: Arc<CompiledKernelModule>,
    words: Box<[u64]>,
}

// SAFETY: `words` is immutable once constructed in `KernelFnTable::new_linked` and its heap address
// never moves for the lifetime of `KernelFnTable`.
unsafe impl Send for OwnedLibraryGot {}
unsafe impl Sync for OwnedLibraryGot {}

enum KernelSlotMeta {
    Occupied {
        module: Arc<CompiledKernelModule>,
        func_idx: u32,
        got: KernelGotHandle,
    },
    Reserved,
}

struct KernelFnTableState {
    /// Append-only heap-allocated records for installed §22 units and linked PIC libraries; each
    /// `Box` gives a stable address across `Vec` growth and is never freed while this table lives
    /// so racing `call.dyn` readers never dereference moved or freed memory (`#2680`).
    #[allow(clippy::vec_box)]
    installed_records: Vec<Box<KernelFnRecord>>,
    /// Append-only heap-pinned GOTs for dynamic §22 `Jit.compile_linked` PIC units (`#3192`).
    /// Never moved or freed while this table lives so live fibers, installed slots, and threads
    /// keep valid GOT pointers across concurrent `compile_linked` calls.
    dynamic_gots: Vec<Box<[u64]>>,
    /// Maps dynamic `unit_id` -> pinned GOT pointer inside `dynamic_gots`.
    dynamic_unit_gots: std::collections::HashMap<u32, KernelGotHandle>,
    /// Per-slot ownership metadata for `cont.new`, `invoke_upcall`, `uninstall`, and slot reuse.
    slot_meta: Vec<Option<KernelSlotMeta>>,
}

/// Per-domain mutable indirect dispatch table (`#2680`) for `Engine::Cranelift`.
///
/// Holds a boxed slice of `AtomicPtr<KernelFnRecord>` whose address never moves while running code
/// dispatches through it. Slots `0..n_own` hold the base module's (or linked PIC libraries')
/// immutable functions; slots `n_own..len` are available for §22 `Jit.install` / `ref.func`
/// placement and `Jit.uninstall`.
pub struct KernelFnTable {
    slots: Box<[AtomicPtr<KernelFnRecord>]>,
    n_own: usize,
    base: Arc<CompiledKernelModule>,
    /// Stage 4 linked PIC libraries and their immutable GOT allocations (pinned for table life).
    linked_gots: Vec<OwnedLibraryGot>,
    state: Mutex<KernelFnTableState>,
}

// SAFETY: `slots` only ever point to `&KERNEL_PADDING_RECORD`, `base.own_records`, or heap-boxed
// records retained in `state.installed_records` for the lifetime of `KernelFnTable`.
unsafe impl Send for KernelFnTable {}
unsafe impl Sync for KernelFnTable {}

impl KernelFnTable {
    /// Allocate a fresh per-domain dispatch table seeded with `base`'s own functions and padded to
    /// `max(next_pow2(base.nfuncs.max(1)), 1 << table_log2)` slots.
    pub fn new(base: Arc<CompiledKernelModule>, table_log2: u8) -> Arc<KernelFnTable> {
        let clamped_log2 = table_log2.min(temen_ir::MAX_TABLE_LOG2);
        let min_len = 1usize << clamped_log2;
        let n_own = base.own_records.len();
        let len = n_own.max(1).next_power_of_two().max(min_len);
        let pad_ptr = &KERNEL_PADDING_RECORD as *const KernelFnRecord as *mut KernelFnRecord;
        let slots: Box<[AtomicPtr<KernelFnRecord>]> = (0..len)
            .map(|i| {
                let p = base.own_records.get(i).map_or(pad_ptr, |r| {
                    r as *const KernelFnRecord as *mut KernelFnRecord
                });
                AtomicPtr::new(p)
            })
            .collect();
        let mut slot_meta = Vec::with_capacity(len);
        for i in 0..len {
            if i < n_own {
                slot_meta.push(Some(KernelSlotMeta::Occupied {
                    module: Arc::clone(&base),
                    func_idx: i as u32,
                    got: KernelGotHandle::NULL,
                }));
            } else if table_log2 == 0 {
                slot_meta.push(Some(KernelSlotMeta::Reserved));
            } else {
                slot_meta.push(None);
            }
        }
        Arc::new(KernelFnTable {
            slots,
            n_own,
            base,
            linked_gots: Vec::new(),
            state: Mutex::new(KernelFnTableState {
                installed_records: Vec::new(),
                dynamic_gots: Vec::new(),
                dynamic_unit_gots: std::collections::HashMap::new(),
                slot_meta,
            }),
        })
    }

    /// Build a per-domain [`KernelFnTable`] for a set of compile-once PIC shared libraries
    /// (`#3192`), populating each library's immutable `LibraryGot` (including mutual cross-library
    /// `call_syms` pointers) and assigning contiguous dispatch slots `[fbases[i] .. fbases[i] + n)`
    /// for each library's functions. Safe for `#![forbid(unsafe_code)]` callers (`temen-runtime`).
    pub fn new_linked(
        libs: Vec<Arc<CompiledKernelModule>>,
        mut got_words: Vec<Vec<u64>>,
        call_sym_targets: Vec<Vec<LinkedCallTarget>>,
        entry_lib: usize,
        table_log2: u8,
    ) -> (Arc<KernelFnTable>, Vec<u32>) {
        assert!(!libs.is_empty());
        assert_eq!(libs.len(), got_words.len());
        assert_eq!(libs.len(), call_sym_targets.len());

        // 1. Assign contiguous dispatch slots for every library's functions.
        let mut fbases: Vec<u32> = Vec::with_capacity(libs.len());
        let mut total_funcs: usize = 0;
        for lib in &libs {
            fbases.push(total_funcs as u32);
            total_funcs += lib.own_records.len();
        }

        // 2. Pin each library's GOT allocation on the heap first so its address is fixed before
        //    writing mutual cross-library `callee_got` pointers.
        let mut pinned_gots: Vec<Box<[u64]>> =
            got_words.drain(..).map(Vec::into_boxed_slice).collect();
        let got_ptrs: Vec<*const c_void> = pinned_gots
            .iter()
            .map(|b| b.as_ptr() as *const c_void)
            .collect();

        // 3. Patch each library's `call_syms` `(code_ptr, callee_got)` entries in-place before
        //    publishing the immutable allocations.
        for (lib_idx, (lib, targets)) in libs.iter().zip(call_sym_targets.iter()).enumerate() {
            let Some(pic) = lib.pic_meta.as_deref() else {
                continue;
            };
            let words = &mut pinned_gots[lib_idx];
            for (ci, target) in targets.iter().enumerate() {
                let w = pic.layout.call_sym_word(ci);
                let (code_ptr, callee_got) = match *target {
                    LinkedCallTarget::LibFunc {
                        lib_idx: dst_lib,
                        func_idx,
                    } => (
                        libs[dst_lib]
                            .ensure_func_compiled(func_idx as usize)
                            .unwrap_or(core::ptr::null()),
                        got_ptrs[dst_lib],
                    ),
                    LinkedCallTarget::CapThunk { call_sym_idx } => (
                        libs[lib_idx]
                            .ensure_cap_thunk_compiled(call_sym_idx)
                            .unwrap_or(core::ptr::null()),
                        got_ptrs[lib_idx],
                    ),
                };
                words[w] = code_ptr as usize as u64;
                words[w + 1] = callee_got as usize as u64;
            }
        }

        let linked_gots: Vec<OwnedLibraryGot> = libs
            .iter()
            .zip(pinned_gots)
            .map(|(m, words)| OwnedLibraryGot {
                module: Arc::clone(m),
                words,
            })
            .collect();

        // 4. Populate `slots`, `installed_records`, and `slot_meta` with per-library `got`.
        let clamped_log2 = table_log2.min(temen_ir::MAX_TABLE_LOG2);
        let min_len = 1usize << clamped_log2;
        let len = total_funcs.max(1).next_power_of_two().max(min_len);
        let pad_ptr = &KERNEL_PADDING_RECORD as *const KernelFnRecord as *mut KernelFnRecord;
        let mut slots_vec: Vec<AtomicPtr<KernelFnRecord>> =
            (0..len).map(|_| AtomicPtr::new(pad_ptr)).collect();
        let mut installed_records: Vec<Box<KernelFnRecord>> = Vec::with_capacity(total_funcs);
        let mut slot_meta: Vec<Option<KernelSlotMeta>> = Vec::with_capacity(len);

        for (lib_idx, lib) in libs.iter().enumerate() {
            let lib_got = linked_gots[lib_idx].words.as_ptr() as *const c_void;
            let fbase = fbases[lib_idx] as usize;
            for (fi, orig) in lib.own_records.iter().enumerate() {
                let boxed = Box::new(KernelFnRecord::new(orig.type_id, orig.load_code(), lib_got));
                let ptr = (&*boxed as *const KernelFnRecord) as *mut KernelFnRecord;
                installed_records.push(boxed);
                slots_vec[fbase + fi] = AtomicPtr::new(ptr);
                slot_meta.push(Some(KernelSlotMeta::Occupied {
                    module: Arc::clone(lib),
                    func_idx: fi as u32,
                    got: KernelGotHandle(lib_got),
                }));
            }
        }
        for _ in total_funcs..len {
            if table_log2 == 0 {
                slot_meta.push(Some(KernelSlotMeta::Reserved));
            } else {
                slot_meta.push(None);
            }
        }

        let base = Arc::clone(&libs[entry_lib]);
        let table = Arc::new(KernelFnTable {
            slots: slots_vec.into_boxed_slice(),
            n_own: total_funcs,
            base,
            linked_gots,
            state: Mutex::new(KernelFnTableState {
                installed_records,
                dynamic_gots: Vec::new(),
                dynamic_unit_gots: std::collections::HashMap::new(),
                slot_meta,
            }),
        });
        (table, fbases)
    }

    #[inline]
    pub fn base_ptr(&self) -> *const AtomicPtr<KernelFnRecord> {
        self.slots.as_ptr()
    }

    #[inline]
    pub fn mask(&self) -> u64 {
        (self.slots.len() - 1) as u64
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.slots.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.slots.is_empty()
    }

    #[inline]
    pub fn n_own(&self) -> usize {
        self.n_own
    }

    #[inline]
    pub fn linked_count(&self) -> usize {
        self.linked_gots.len()
    }

    #[inline]
    pub fn base_module(&self) -> &Arc<CompiledKernelModule> {
        &self.base
    }

    /// Look up the pinned GOT pointer bound to `module` in this domain's linked library table
    /// (`null` for non-PIC modules).
    #[inline]
    pub(crate) fn got_for_module(&self, module: &CompiledKernelModule) -> *const c_void {
        let target = module as *const CompiledKernelModule;
        for entry in &self.linked_gots {
            if Arc::as_ptr(&entry.module) == target {
                return entry.words.as_ptr() as *const c_void;
            }
        }
        core::ptr::null()
    }

    /// Ensure the guest function occupying dispatch `slot` has finalized native code (D76 lazy
    /// compilation across base modules and Stage 4 linked PIC libraries, `#3458`), publishing the
    /// finalized pointer into both the owning module's `own_records` and this table's per-domain
    /// `KernelFnRecord`.
    pub(crate) fn ensure_slot_compiled(&self, slot: usize) -> Result<*const u8, Trap> {
        if slot >= self.slots.len() {
            return Err(Trap::IndirectCallType);
        }
        let (module, func_idx) = {
            let st = self.state.lock().unwrap_or_else(|p| p.into_inner());
            match st.slot_meta.get(slot) {
                Some(Some(KernelSlotMeta::Occupied {
                    module, func_idx, ..
                })) => (Arc::clone(module), *func_idx),
                _ => return Err(Trap::IndirectCallType),
            }
        };
        let code_ptr = module.ensure_func_compiled(func_idx as usize)?;
        let st = self.state.lock().unwrap_or_else(|p| p.into_inner());
        if let Some(Some(KernelSlotMeta::Occupied {
            module: cur_mod,
            func_idx: cur_fi,
            ..
        })) = st.slot_meta.get(slot)
        {
            if Arc::ptr_eq(cur_mod, &module) && *cur_fi == func_idx {
                let rec_ptr = self.slots[slot].load(Ordering::Acquire);
                let pad_ptr =
                    &KERNEL_PADDING_RECORD as *const KernelFnRecord as *mut KernelFnRecord;
                if rec_ptr != pad_ptr {
                    // SAFETY: `rec_ptr` points to either `base.own_records[slot]` or a pinned
                    // `installed_records` entry that lives for the entire lifetime of `self`, and
                    // `store_code` performs an atomic `Release` store on `code_ptr`.
                    unsafe { (*rec_ptr).store_code(code_ptr) };
                }
            }
        }
        Ok(code_ptr)
    }

    /// Pin an immutable per-instance `LibraryGot` for a dynamic §22 `Jit.compile_linked` PIC unit
    /// (`#3192`), patching `call_syms` from immutable base/linked dispatch slots `< n_own`.
    ///
    /// Returns `None` if `module` has no PIC metadata or any target slot is out of immutable range.
    pub fn register_pic_unit(
        &self,
        unit_id: u32,
        module: &CompiledKernelModule,
        got_words: Vec<u64>,
        call_sym_slots: &[u32],
    ) -> Option<KernelGotHandle> {
        let pic = module.pic_meta.as_deref()?;
        if call_sym_slots.len() != pic.layout.call_syms.len() {
            return None;
        }
        let mut boxed = got_words.into_boxed_slice();
        if boxed.len() < pic.layout.total_words() {
            return None;
        }
        for (ci, &target_slot) in call_sym_slots.iter().enumerate() {
            let idx = target_slot as usize;
            if idx >= self.n_own {
                return None;
            }
            let rec_ptr = self.slots[idx].load(Ordering::Acquire);
            // SAFETY: slots `< n_own` point to immutable `base.own_records` or pinned
            // `installed_records` living for the entire lifetime of `self`.
            let rec = unsafe { &*rec_ptr };
            if rec.type_id == TypeId::PADDING.0 {
                return None;
            }
            let mut code_ptr = rec.load_code();
            if code_ptr.is_null() {
                code_ptr = self.ensure_slot_compiled(idx).ok()?;
            }
            if code_ptr.is_null() {
                return None;
            }
            let w = pic.layout.call_sym_word(ci);
            boxed[w] = code_ptr as usize as u64;
            boxed[w + 1] = rec.got as usize as u64;
        }
        let handle = KernelGotHandle(boxed.as_ptr() as *const c_void);
        let mut st = self.state.lock().unwrap_or_else(|p| p.into_inner());
        st.dynamic_gots.push(boxed);
        st.dynamic_unit_gots.insert(unit_id, handle);
        Some(handle)
    }

    /// Look up the pinned [`KernelGotHandle`] registered for dynamic PIC `unit_id` (`NULL` if none).
    pub fn unit_got(&self, unit_id: u32) -> KernelGotHandle {
        let st = self.state.lock().unwrap_or_else(|p| p.into_inner());
        st.dynamic_unit_gots
            .get(&unit_id)
            .copied()
            .unwrap_or(KernelGotHandle::NULL)
    }

    /// Install `module.own_records[func_idx]` into the first free padding slot `>= n_own`,
    /// publishing the immutable [`KernelFnRecord`] pointer with `Ordering::Release` (`#2680`).
    pub fn install(&self, module: Arc<CompiledKernelModule>, func_idx: u32) -> Option<u32> {
        self.install_with_got(module, func_idx, KernelGotHandle::NULL)
    }

    /// Like [`Self::install`], binding `got` into the installed [`KernelFnRecord`] and slot metadata
    /// (so `call.dyn`, `cont.new`, and `thread.spawn` enter a dynamic PIC unit with its exact GOT).
    pub fn install_with_got(
        &self,
        module: Arc<CompiledKernelModule>,
        func_idx: u32,
        got: KernelGotHandle,
    ) -> Option<u32> {
        let orig = module.own_records.get(func_idx as usize)?;
        let code_ptr = module.ensure_func_compiled(func_idx as usize).ok()?;
        let rec = KernelFnRecord::new(orig.type_id, code_ptr, got.0);
        let mut st = self.state.lock().unwrap_or_else(|p| p.into_inner());
        let slot = (self.n_own..self.slots.len()).find(|&i| st.slot_meta[i].is_none())?;
        let boxed = Box::new(rec);
        let ptr = (&*boxed as *const KernelFnRecord) as *mut KernelFnRecord;
        st.installed_records.push(boxed);
        st.slot_meta[slot] = Some(KernelSlotMeta::Occupied {
            module,
            func_idx,
            got,
        });
        self.slots[slot].store(ptr, Ordering::Release);
        Some(slot as u32)
    }

    /// Install `module.own_records[func_idx]` at an explicit slot `>= n_own` (used on thaw to
    /// reproduce exact pre-freeze `call.dyn` slot indices).
    pub fn install_at(&self, slot: u32, module: Arc<CompiledKernelModule>, func_idx: u32) -> bool {
        self.install_at_with_got(slot, module, func_idx, KernelGotHandle::NULL)
    }

    /// Like [`Self::install_at`], binding `got` into the installed record and slot metadata.
    pub fn install_at_with_got(
        &self,
        slot: u32,
        module: Arc<CompiledKernelModule>,
        func_idx: u32,
        got: KernelGotHandle,
    ) -> bool {
        let idx = slot as usize;
        if idx < self.n_own || idx >= self.slots.len() {
            return false;
        }
        let Some(orig) = module.own_records.get(func_idx as usize) else {
            return false;
        };
        let Ok(code_ptr) = module.ensure_func_compiled(func_idx as usize) else {
            return false;
        };
        let mut st = self.state.lock().unwrap_or_else(|p| p.into_inner());
        if st.slot_meta[idx].is_some() {
            return false;
        }
        let rec = KernelFnRecord::new(orig.type_id, code_ptr, got.0);
        let boxed = Box::new(rec);
        let ptr = (&*boxed as *const KernelFnRecord) as *mut KernelFnRecord;
        st.installed_records.push(boxed);
        st.slot_meta[idx] = Some(KernelSlotMeta::Occupied {
            module,
            func_idx,
            got,
        });
        self.slots[idx].store(ptr, Ordering::Release);
        true
    }

    /// Atomically reserve `count` free padding slots `>= n_own` before compiling a §22 unit that
    /// uses `ref.func` (DESIGN.md §22 "Unit-own funcrefs"). Reserved slots keep pointing at
    /// `KERNEL_PADDING_RECORD` until [`Self::publish_reserved_slots`] fills them.
    pub fn reserve_slots(&self, count: usize) -> Option<Vec<u32>> {
        let mut st = self.state.lock().unwrap_or_else(|p| p.into_inner());
        let free: Vec<usize> = (self.n_own..self.slots.len())
            .filter(|&i| st.slot_meta[i].is_none())
            .take(count)
            .collect();
        if free.len() < count {
            return None;
        }
        for &s in &free {
            st.slot_meta[s] = Some(KernelSlotMeta::Reserved);
        }
        Some(free.into_iter().map(|s| s as u32).collect())
    }

    /// Atomically reserve a **contiguous** run `[base .. base + count)` of free padding slots
    /// `>= n_own` for a dynamic PIC unit (`got.ref_func_base = base`, `#3192`).
    pub fn reserve_contiguous_slots(&self, count: usize) -> Option<Vec<u32>> {
        if count == 0 {
            return Some(Vec::new());
        }
        let mut st = self.state.lock().unwrap_or_else(|p| p.into_inner());
        let len = self.slots.len();
        let mut run_start = self.n_own;
        let mut run_len = 0usize;
        for i in self.n_own..len {
            if st.slot_meta[i].is_none() {
                if run_len == 0 {
                    run_start = i;
                }
                run_len += 1;
                if run_len == count {
                    let end = run_start + count;
                    for s in run_start..end {
                        st.slot_meta[s] = Some(KernelSlotMeta::Reserved);
                    }
                    return Some((run_start as u32..end as u32).collect());
                }
            } else {
                run_len = 0;
            }
        }
        None
    }

    /// Reserve explicit slot indices (used on thaw for units with persisted `ref_slots`).
    pub fn reserve_exact_slots(&self, slots: &[u32]) -> bool {
        let mut st = self.state.lock().unwrap_or_else(|p| p.into_inner());
        for &s in slots {
            let idx = s as usize;
            if idx < self.n_own || idx >= self.slots.len() || st.slot_meta[idx].is_some() {
                return false;
            }
        }
        for i in 0..slots.len() {
            if slots[i + 1..].contains(&slots[i]) {
                return false;
            }
        }
        for &s in slots {
            st.slot_meta[s as usize] = Some(KernelSlotMeta::Reserved);
        }
        true
    }

    /// Release previously reserved slots if unit compilation or data-image write fails.
    pub fn cancel_reserved_slots(&self, slots: &[u32]) {
        let mut st = self.state.lock().unwrap_or_else(|p| p.into_inner());
        for &s in slots {
            let idx = s as usize;
            if idx >= self.n_own
                && idx < self.slots.len()
                && matches!(st.slot_meta[idx], Some(KernelSlotMeta::Reserved))
            {
                st.slot_meta[idx] = None;
            }
        }
    }

    /// Publish all functions of `module` into its reserved slots (`slots[i]` -> `module.funcs[i]`).
    pub fn publish_reserved_slots(&self, slots: &[u32], module: Arc<CompiledKernelModule>) {
        self.publish_reserved_slots_with_got(slots, module, KernelGotHandle::NULL);
    }

    /// Like [`Self::publish_reserved_slots`], binding `got` into every published record and slot.
    pub fn publish_reserved_slots_with_got(
        &self,
        slots: &[u32],
        module: Arc<CompiledKernelModule>,
        got: KernelGotHandle,
    ) {
        let mut st = self.state.lock().unwrap_or_else(|p| p.into_inner());
        for (fi, &s) in slots.iter().enumerate() {
            let idx = s as usize;
            if idx >= self.n_own && idx < self.slots.len() {
                if let Some(orig) = module.own_records.get(fi) {
                    let Ok(code_ptr) = module.ensure_func_compiled(fi) else {
                        continue;
                    };
                    let rec = KernelFnRecord::new(orig.type_id, code_ptr, got.0);
                    let boxed = Box::new(rec);
                    let ptr = (&*boxed as *const KernelFnRecord) as *mut KernelFnRecord;
                    st.installed_records.push(boxed);
                    st.slot_meta[idx] = Some(KernelSlotMeta::Occupied {
                        module: Arc::clone(&module),
                        func_idx: fi as u32,
                        got,
                    });
                    self.slots[idx].store(ptr, Ordering::Release);
                }
            }
        }
    }

    /// Clear an installed slot `>= n_own` back to `KERNEL_PADDING_RECORD` with `Ordering::Release`.
    pub fn uninstall(&self, slot: u32) -> bool {
        let idx = slot as usize;
        if idx < self.n_own || idx >= self.slots.len() {
            return false;
        }
        let mut st = self.state.lock().unwrap_or_else(|p| p.into_inner());
        if !matches!(st.slot_meta[idx], Some(KernelSlotMeta::Occupied { .. })) {
            return false;
        }
        let pad_ptr = &KERNEL_PADDING_RECORD as *const KernelFnRecord as *mut KernelFnRecord;
        self.slots[idx].store(pad_ptr, Ordering::Release);
        st.slot_meta[idx] = None;
        true
    }

    /// Resolve a live dispatch slot to its owning `(CompiledKernelModule, func_idx, got)` (for
    /// `cont.new(funcref)` and PIC `thread.spawn` over base functions, linked libraries, and
    /// installed §22 units).
    pub fn resolve_slot_with_got(
        &self,
        slot: u32,
    ) -> Option<(Arc<CompiledKernelModule>, u32, KernelGotHandle)> {
        let idx = slot as usize;
        if idx >= self.slots.len() {
            return None;
        }
        let st = self.state.lock().unwrap_or_else(|p| p.into_inner());
        match st.slot_meta.get(idx)? {
            Some(KernelSlotMeta::Occupied {
                module,
                func_idx,
                got,
            }) => Some((Arc::clone(module), *func_idx, *got)),
            _ => None,
        }
    }

    /// Resolve a live dispatch slot to its owning `(CompiledKernelModule, func_idx)`.
    pub fn resolve_slot(&self, slot: u32) -> Option<(Arc<CompiledKernelModule>, u32)> {
        self.resolve_slot_with_got(slot).map(|(m, f, _)| (m, f))
    }

    /// Structural [`TypeId`] currently installed at `slot`, or `None` if OOB / padding.
    pub fn slot_type_id(&self, slot: u32) -> Option<TypeId> {
        let p = self.slots.get(slot as usize)?.load(Ordering::Acquire);
        // SAFETY: every slot points to `&KERNEL_PADDING_RECORD` or an immutable record living for
        // the lifetime of `self`.
        let tid = unsafe { (*p).type_id };
        (tid != TypeId::PADDING.0).then_some(TypeId(tid))
    }
}

/// Lean per-Carrier execution context passed as hidden parameter 0 (`vmctx`) to every compiled
/// guest function (`#3187` comment 1 + red-team refinement #2).
#[repr(C)]
pub struct KernelVmCtx {
    /// Offset 0: pointer to `Domain`'s shared safepoint poll `AtomicU64`.
    pub domain_poll: *const AtomicU64,
    /// Offset 8: pointer to the active Carrier's `FuelCell` (Decision 30).
    pub fuel: *mut FuelCell,
    /// Offset 16: opaque pointer to `&KernelBridgeHolder` for runtime thunks.
    pub runtime_ctx: *mut c_void,
    /// Offset 24: domain linear-memory window host base (`null` if memoryless).
    pub mem_base: *mut u8,
    /// Offset 32: domain window reservation length in bytes (power of two; also `guard_offset`).
    pub mem_reserved: u64,
    /// Offset 40: pointer to domain window backed/mapped length `AtomicU64`.
    pub mem_mapped: *const AtomicU64,
    /// Offset 48: unified `#2680` atomic dispatch table base (`*const AtomicPtr<KernelFnRecord>`).
    pub fn_table: *const AtomicPtr<KernelFnRecord>,
    /// Offset 56: `fn_table.len() - 1` function-table index mask (power of two minus 1).
    pub fn_table_mask: u64,
    /// Offset 64: optional demand-paged access table (`null` when not demand-paged).
    pub pages: *const AtomicU8,
    /// Offset 72: Stage 4 forward-compat per-domain GOT pointer (`null` until Stage 4).
    pub got: *const c_void,
    /// Offset 80: per-Context software trap word (`0` = running, else `temen_ir::trap_code::*`).
    pub trap_code: AtomicI64,
    /// Offset 88: pointer to active Carrier's `tls: i64` (`vcpu.tls.get`/`set`).
    pub carrier_tls: *mut i64,
    /// Offset 96: software stack-overflow threshold (`stack_low + RED_ZONE`, or `0` = inert;
    /// guest prologue traps `StackOverflow` when `SP < stack_limit`, `#3290`).
    pub stack_limit: u64,
    /// Offset 104: pointer to per-Context `KernelSetJmpTable` (`null` on non-`setjmp_rt` builds).
    pub setjmp_table: *mut c_void,
    /// Offset 112: per-Context async upcall nesting depth (capped at `MAX_SIG_HANDLER_NEST = 16`).
    pub upcall_depth: core::sync::atomic::AtomicU32,
    /// Host-only fast-path `krt_cap_call_r` trampoline (`cap_fast_tramp_for::<B>` or
    /// `krt_cap_call_r_dyn`) so `krt_cap_call_r` tail-jumps in a single instruction (`#3286`).
    pub cap_fast_tramp: CapFastTramp,
    /// Host-only concrete `&B` pointer paired with `cap_fast_tramp` (valid for the lifetime of
    /// `KernelBridgeHolder.bridge`).
    pub cap_fast_data: *const c_void,
    /// Host-only pointer to the owning [`CompiledKernelModule`] for D76 lazy per-function
    /// compilation (`krt_lazy_compile`, `#3411`). Strictly host-only; inaccessible to guest code.
    pub lazy_owner: *const c_void,
    /// Host-only pointer to the domain's [`KernelFnTable`] (when present) so `krt_lazy_compile`
    /// and `invoke_upcall` resolve slots across both base modules and Stage 4 linked PIC libraries
    /// through a single path (`#3458`). Strictly host-only; inaccessible to guest code.
    pub lazy_table: *const c_void,
}

/// Signature of a host-only `krt_cap_call_r` fast-path trampoline stored in `KernelVmCtx`.
pub type CapFastTramp = unsafe extern "C" fn(*mut KernelVmCtx, u64, u64, i64, i64, i64) -> i64;

/// Opaque monomorphized dispatch pair for `krt_cap_call_r` (`#3286`), constructible safely from
/// `#![forbid(unsafe_code)]` crates via [`fast_bridge_dispatch`].
#[derive(Clone, Copy)]
pub struct FastBridgeDispatch {
    tramp: CapFastTramp,
    data: *const c_void,
}

impl FastBridgeDispatch {
    /// Direct slow-path dispatch (`krt_cap_call_r_slow`): lets a bridge opt out of
    /// `cap_call_fast` once at activation setup (e.g. external powerboxes) with zero per-call
    /// branch overhead (`#3297`).
    #[inline]
    pub fn slow() -> Self {
        Self {
            tramp: krt_cap_call_r_slow,
            data: core::ptr::null(),
        }
    }
}

/// Bind a concrete `B: KernelBridge` to its monomorphized `krt_cap_call_r` trampoline.
///
/// The caller must return this only from `B::fast_dispatch(&self)` so the pointer remains pinned
/// inside the `Arc<dyn KernelBridge>` held by `KernelBridgeHolder` for the full activation.
#[inline]
pub fn fast_bridge_dispatch<B: KernelBridge + 'static>(bridge: &B) -> FastBridgeDispatch {
    FastBridgeDispatch {
        tramp: cap_fast_tramp_for::<B>,
        data: (bridge as *const B).cast::<c_void>(),
    }
}

pub(crate) const OFF_DOMAIN_POLL: i32 = 0;
pub(crate) const OFF_FUEL: i32 = 8;
pub(crate) const OFF_MEM_BASE: i32 = 24;
pub(crate) const OFF_MEM_RESERVED: i32 = 32;
pub(crate) const OFF_FN_TABLE: i32 = 48;
pub(crate) const OFF_FN_TABLE_MASK: i32 = 56;
pub(crate) const OFF_PAGES: i32 = 64;
pub(crate) const OFF_GOT: i32 = 72;
pub(crate) const OFF_TRAP_CODE: i32 = 80;
pub(crate) const OFF_CARRIER_TLS: i32 = 88;
pub(crate) const OFF_STACK_LIMIT: i32 = 96;

const _: () = {
    assert!(core::mem::offset_of!(KernelVmCtx, domain_poll) == OFF_DOMAIN_POLL as usize);
    assert!(core::mem::offset_of!(KernelVmCtx, fuel) == OFF_FUEL as usize);
    assert!(core::mem::offset_of!(KernelVmCtx, mem_base) == OFF_MEM_BASE as usize);
    assert!(core::mem::offset_of!(KernelVmCtx, mem_reserved) == OFF_MEM_RESERVED as usize);
    assert!(core::mem::offset_of!(KernelVmCtx, fn_table) == OFF_FN_TABLE as usize);
    assert!(core::mem::offset_of!(KernelVmCtx, fn_table_mask) == OFF_FN_TABLE_MASK as usize);
    assert!(core::mem::offset_of!(KernelVmCtx, pages) == OFF_PAGES as usize);
    assert!(core::mem::offset_of!(KernelVmCtx, got) == OFF_GOT as usize);
    assert!(core::mem::offset_of!(KernelVmCtx, trap_code) == OFF_TRAP_CODE as usize);
    assert!(core::mem::offset_of!(KernelVmCtx, carrier_tls) == OFF_CARRIER_TLS as usize);
    assert!(core::mem::offset_of!(KernelVmCtx, stack_limit) == OFF_STACK_LIMIT as usize);
    assert!(core::mem::size_of::<KernelFnRecord>() == 24);
    assert!(core::mem::offset_of!(KernelFnRecord, type_id) == 0);
    assert!(core::mem::offset_of!(KernelFnRecord, code_ptr) == 8);
    assert!(core::mem::offset_of!(KernelFnRecord, got) == 16);
};

impl KernelVmCtx {
    /// Record the first software trap on this context (`0` -> `code`).
    #[inline]
    pub fn raise_trap(&self, trap: Trap) {
        self.raise_trap_code(trap.code());
    }

    /// Record the first raw trap code on this context (`0` -> `code`).
    #[inline]
    pub fn raise_trap_code(&self, code: i64) {
        let _ = self
            .trap_code
            .compare_exchange(0, code, Ordering::AcqRel, Ordering::Acquire);
    }

    /// Record a clean host unwind (`trap_code::HOST_UNWIND`, e.g. committed `execve`).
    #[inline]
    pub fn raise_host_unwind(&self) {
        let _ = self.trap_code.compare_exchange(
            0,
            temen_ir::trap_code::HOST_UNWIND,
            Ordering::AcqRel,
            Ordering::Acquire,
        );
    }

    /// Whether this context unwound cleanly for an image replacement (`HOST_UNWIND`).
    #[inline]
    pub fn is_host_unwind(&self) -> bool {
        self.trap_code.load(Ordering::Acquire) == temen_ir::trap_code::HOST_UNWIND
    }

    /// Record a cold-path `FrameSnap` freeze/fork unwind (`trap_code::FREEZE`, `#3319`).
    #[inline]
    pub fn raise_freeze(&self) {
        let _ = self.trap_code.compare_exchange(
            0,
            temen_ir::trap_code::FREEZE,
            Ordering::AcqRel,
            Ordering::Acquire,
        );
    }

    /// Whether this context is unwinding along the cold `TRAP_FREEZE` frame-capture path.
    #[inline]
    pub fn is_freeze(&self) -> bool {
        self.trap_code.load(Ordering::Acquire) == temen_ir::trap_code::FREEZE
    }

    /// Read any recorded software trap on this context.
    #[inline]
    pub fn take_trap(&self) -> Option<Trap> {
        let code = self.trap_code.load(Ordering::Acquire);
        if code == 0 {
            None
        } else {
            Trap::from_code(code)
        }
    }

    /// Read live mapped window length in bytes.
    #[inline]
    pub(crate) unsafe fn mapped_bytes(&self) -> u64 {
        if self.mem_mapped.is_null() {
            0
        } else {
            (*self.mem_mapped).load(Ordering::Acquire)
        }
    }
}

/// Outcome of [`KernelBridge::on_poll`] at an IR safepoint or post-cap-call poll.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum PollOutcome {
    /// Keep executing normally.
    Continue,
    /// Invoke an async signal upcall directly on the active stack.
    Upcall {
        func_idx: u32,
        arg: i64,
        alt_data_sp: u64,
    },
    /// Unwind along the cold `TRAP_FREEZE` path to capture canonical `FrameSnap` frames (`#3319`).
    Freeze,
}

/// Error returned by blocking [`KernelBridge`] thunks, distinguishing guest traps from cold-path
/// `TRAP_FREEZE` unwinds (`#3319`).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum BridgeErr {
    Trap(Trap),
    Freeze,
    /// Freeze after completing the current instruction with a scalar result (e.g. spurious
    /// `WAIT_OK` when `REVOKE_EXTERNAL_REGIONS` unmaps the waited-on region on thaw, `#3548`).
    FreezeCompleted(i64),
}

impl From<Trap> for BridgeErr {
    #[inline]
    fn from(t: Trap) -> Self {
        Self::Trap(t)
    }
}

/// Outcome of [`KernelBridge::cap_call`] returned to `krt_cap_call`.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum BridgeCapOutcome {
    /// Completed normally with result words already written into `results`.
    Ready,
    /// Interrupted while parked (`WakeReason::Interrupted`): invoke optional pending async upcall
    /// directly on the active stack (so `longjmp` unwinds cleanly), then restart if `restart` is
    /// `true` (`SA_RESTART`) or write `-EINTR` otherwise.
    Interrupted {
        upcall: Option<(u32, i64, u64)>,
        restart: bool,
    },
    /// Unwind this execution cleanly without trapping (`execve` image replacement).
    HostUnwind,
    /// Unwind along the cold `TRAP_FREEZE` path (`#3319`). When `completed_results` is `Some`,
    /// the cap call completed (host-triggered freeze or `fork`/`clone_caller`), so the finalized
    /// top `FrameSnap` advances to `(block, inst + 1)` with those results injected into its
    /// destination register(s); when `None`, the cap call parked and thaw re-executes it.
    Freeze { completed_results: Option<Vec<i64>> },
    /// Decision 31 (#3155): invoke a §22 guest-JIT unit's entry trampoline directly on the active
    /// native stack (same `vmctx`, same `KernelFiber`, same `setjmp` table, zero nested hardware
    /// guard, zero lock held across the call). `tramp` is an opaque entry-target handle obtained
    /// from [`CompiledKernelModule::entry_trampoline_addr`] whose module outlives the domain;
    /// `args_offset` is the first unit argument index inside `args` (`1` for `Jit.invoke`).
    InvokeUnit {
        tramp: usize,
        args_offset: usize,
        got: KernelGotHandle,
    },
}

/// Outcome of [`KernelBridge::cap_call_fast`] returned directly in two registers `(rax, rdx)`
/// (`<= 16` bytes, zero `sret`, `#3286`).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum FastCapOutcome {
    /// Handled synchronously with single scalar result (no trap, no fuel mutation).
    Ready(i64),
    /// Handler raised a trap encoded via `Trap::code()` — do not re-invoke [`KernelBridge::cap_call`].
    TrapCode(i64),
    /// Not handled on the fast path — fall back to [`KernelBridge::cap_call`].
    Fallback,
}

const _: () = assert!(core::mem::size_of::<FastCapOutcome>() == 16);

impl FastCapOutcome {
    /// Encode a [`Trap`] into the 16-byte register-returnable [`FastCapOutcome::TrapCode`].
    #[inline]
    pub fn trap(t: Trap) -> Self {
        Self::TrapCode(t.code())
    }
}

/// Canonical frames captured on the host during a Cranelift cold-path `TRAP_FREEZE` unwind
/// (`#3319`), stored in bottom-to-top call order matching [`ContextFramesSnap`].
#[derive(Clone, PartialEq, Eq, Debug, Default)]
pub struct KernelCapturedFrames {
    /// Frames in bottom-to-top order (`frames[0]` = entry, `frames.last()` = frozen leaf).
    pub frames: Vec<FrameSnap>,
    /// Strictly ascending 1-indexed frame depths (`2..=frames.len()`) of live async upcalls.
    pub upcall_depths: Vec<u32>,
    /// True if the frozen leaf was a `GuestFiber` suspended at `Inst::Suspend`.
    pub pending_resume: bool,
    /// When `Some`, the top frame froze immediately after a completed `CapCall` (or `fork` /
    /// `clone_caller`); callers resolve `(block, inst) -> (block, inst + 1)` and inject these
    /// results (or a fork override) via [`Self::into_context_frames_snap`].
    pub completed_cap_results: Option<Vec<i64>>,
    /// True if the context held at least one live native `setjmp` checkpoint at freeze time.
    pub has_live_setjmp: bool,
}

impl KernelCapturedFrames {
    /// Finalize into a canonical [`ContextFramesSnap`], optionally overriding completed-cap
    /// results (e.g. injecting `0` for a fork child or `child_pid` for a fork parent) and
    /// resolving any completed `CapCall` at `(block, inst)` to `(block, inst + 1)`.
    pub fn into_context_frames_snap<'a>(
        mut self,
        kind: ContextFramesKind,
        is_fiber: bool,
        cap_result_override: Option<&[i64]>,
        mut resolve_module: impl FnMut(u32) -> Option<&'a IrModule>,
    ) -> Result<ContextFramesSnap, &'static str> {
        if self.frames.is_empty() {
            return Err("empty captured Cranelift frame stack");
        }
        if self.has_live_setjmp {
            return Err("cannot capture Cranelift frame stack with active native setjmp");
        }
        let completed_vals: Option<Vec<i64>> = cap_result_override
            .map(|s| s.to_vec())
            .or(self.completed_cap_results.take());
        if let Some(vals) = completed_vals {
            let top = self.frames.last_mut().ok_or("missing top frame")?;
            let m = resolve_module(top.unit_id).ok_or("missing module IR for completed CapCall")?;
            let f = m
                .funcs
                .get(top.func as usize)
                .ok_or("top frame func out of range")?;
            let blk = f
                .blocks
                .get(top.block as usize)
                .ok_or("top frame block out of range")?;
            if (top.inst as usize) >= blk.insts.len() {
                return Err("completed CapCall inst out of range");
            }
            let layout = temen_ir::frame_layout::compute_func_regs(m, f)
                .ok_or("failed to compute func register layout")?;
            if let Some((first_reg, tys)) =
                layout.inst_results(top.block as usize, top.inst as usize)
            {
                for (k, &ty) in tys.iter().enumerate() {
                    let raw = vals.get(k).copied().unwrap_or(0);
                    let reg_idx = first_reg + k as u32;
                    top.values.retain(|(r, _)| *r != reg_idx);
                    if raw != 0 {
                        let fv = match ty {
                            ValType::I32 | ValType::Cap => FrameVal::I32(raw as i32),
                            ValType::I64 | ValType::Ref => FrameVal::I64(raw),
                            ValType::F32 => FrameVal::F32(raw as u32),
                            ValType::F64 => FrameVal::F64(raw as u64),
                            ValType::V128 => return Err("v128 CapCall result unsupported"),
                        };
                        top.values.push((reg_idx, fv));
                    }
                }
            }
            top.inst = top.inst.saturating_add(1);
        }
        for fr in &mut self.frames {
            fr.values.sort_unstable_by_key(|(r, _)| *r);
            fr.values.dedup_by_key(|(r, _)| *r);
        }
        Ok(ContextFramesSnap {
            kind,
            frames: self.frames,
            setjmps: Vec::new(),
            next_setjmp_token: temen_ir::SETJMP_INITIAL_TOKEN,
            upcall_depths: self.upcall_depths,
            pending_resume: self.pending_resume,
            entry_pending_safepoint: false,
            is_fiber,
        })
    }
}

/// Host-side accumulator populated during a native Cranelift `TRAP_FREEZE` unwind.
#[derive(Default, Debug)]
struct KernelFreezeCollector {
    /// Frames pushed top-to-bottom as native frames unwind.
    frames: Vec<FrameSnap>,
    /// Indices into `frames` (top-to-bottom) marking the bottom frame of each live async upcall.
    upcall_top_indices: Vec<usize>,
    pending_resume: bool,
    completed_cap_results: Option<Vec<i64>>,
    has_live_setjmp: bool,
}

impl KernelFreezeCollector {
    fn finalize(&mut self) -> KernelCapturedFrames {
        let mut frames = core::mem::take(&mut self.frames);
        let n = frames.len();
        frames.reverse();
        for fr in &mut frames {
            fr.values.sort_unstable_by_key(|(r, _)| *r);
            fr.values.dedup_by_key(|(r, _)| *r);
        }
        let mut upcall_depths: Vec<u32> = self
            .upcall_top_indices
            .drain(..)
            .filter_map(|top_idx| {
                let depth = n.checked_sub(top_idx)?;
                (depth >= 2 && depth <= n).then_some(depth as u32)
            })
            .collect();
        upcall_depths.sort_unstable();
        upcall_depths.dedup();
        let pending_resume = core::mem::take(&mut self.pending_resume);
        let completed_cap_results = self.completed_cap_results.take();
        let has_live_setjmp = core::mem::take(&mut self.has_live_setjmp);
        KernelCapturedFrames {
            frames,
            upcall_depths,
            pending_resume,
            completed_cap_results,
            has_live_setjmp,
        }
    }
}

/// Result of [`CompiledKernelModule::run_entry_ex`], distinguishing normal return, trap, clean
/// `HostUnwind` (`execve`), and cold-path `FrameSnap` freeze/fork capture (`#3319`).
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum KernelRunOutcome {
    Returned(Vec<i64>),
    Trapped(Trap),
    HostUnwind,
    Frozen(KernelCapturedFrames),
}

/// Runtime callbacks implemented by `temen-runtime` (`DomainWorld`) and invoked from compiled
/// native Cranelift code via `extern "C"` thunks.
///
/// Every method takes safe Rust references and returns `Result<..., Trap>` / `BridgeErr`, keeping
/// both `temen-jit` acyclic with `temen-runtime` (red-team refinement #1) and `temen-runtime`
/// `#![forbid(unsafe_code)]`.
pub trait KernelBridge: Send + Sync {
    /// Handle non-zero `PollFlags` observed at a safepoint on a context currently `upcall_depth`
    /// async upcalls deep.
    fn on_poll(
        &self,
        flags: u64,
        upcall_depth: u32,
        fuel: &mut FuelCell,
    ) -> Result<PollOutcome, Trap>;

    /// Called when an injected async upcall returns normally or is unwound past by `longjmp`.
    fn on_upcall_finished(&self) {}

    /// Record a symbolized guest trap backtrace captured on the trapping OS thread (`-g` debug
    /// info, §5 W3). Default no-op.
    fn record_trap_backtrace(&self, _frames: Vec<crate::JitFrameLoc>) {}

    /// Record the trapping guest fiber handle when a trap originated inside a resumed fiber
    /// (`#3161`). Not called for traps originating in the root or a thread outside any fiber.
    fn record_trap_fiber(&self, _fiber: i64) {}

    /// Refill `fuel` from the domain's `BudgetTree` and charge 1 unit for the current safepoint.
    fn on_fuel_refill(&self, fuel: &mut FuelCell) -> Result<(), Trap>;

    /// `memory.wait`: compare and park via `WaitIndex`. When running inside a `KernelFiber`,
    /// parks via [`park_current_fiber`] (`FIBER_PARKED`) without blocking the Carrier OS thread.
    fn futex_wait(
        &self,
        addr: u64,
        expected: i64,
        width64: bool,
        timeout_ns: i64,
        fuel: &mut FuelCell,
    ) -> Result<i32, BridgeErr>;

    /// `memory.notify`: wake up to `count` waiters on `addr`.
    fn futex_notify(&self, addr: u64, count: u32) -> Result<i32, Trap>;

    /// `thread.spawn`: start a concurrent OS thread running `func_idx(arg0, arg1)` in module/unit
    /// `unit_id` (`0` = base module, `>= 1` = §22 guest-JIT unit).
    fn thread_spawn(
        &self,
        unit_id: u32,
        func_idx: u32,
        arg0: i64,
        arg1: i64,
        fuel: &mut FuelCell,
    ) -> Result<i32, Trap>;

    /// `thread.join`: wait for `handle`; returns `(status, exit_val)` where `status` is `0` or
    /// `-EBADF`.
    fn thread_join(&self, handle: i32, fuel: &mut FuelCell) -> Result<(i64, i64), BridgeErr>;

    /// `cont.new`: allocate a `GuestFiber` backed by a [`KernelFiber`] control stack.
    fn fiber_new(&self, func_idx: u32, arg0: i64) -> Result<i64, Trap>;

    /// `cont.resume` / `cont.resume.block`: claim & switch into `GuestFiber` `handle`. Returns
    /// `(status, value)` where `status` is `0`/`1`/`3`/`-9`.
    fn fiber_resume(
        &self,
        handle: i64,
        val: i64,
        block: bool,
        fuel: &mut FuelCell,
        carrier_tls: &mut i64,
    ) -> Result<(i32, i64), BridgeErr>;

    /// `suspend`: yield from the running `GuestFiber` back to its resumer delivering `val`,
    /// returning the next resume's delivered argument.
    fn fiber_suspend(&self, val: i64) -> Result<i64, BridgeErr>;

    /// `call.cap`: dispatch capability call; write results into `results`. Receives the active
    /// Carrier's `FuelCell` and current `upcall_depth` so `CapOutcome::Park` can handle fuel,
    /// `^C` interruption + pending upcall delivery, `SA_RESTART`, `execve` `HostUnwind`, and
    /// cold-path `FrameSnap` `Freeze`.
    #[allow(clippy::too_many_arguments)]
    fn cap_call(
        &self,
        handle: i32,
        type_id: u32,
        op: u32,
        args: &[i64],
        results: &mut [i64],
        upcall_depth: u32,
        fuel: &mut FuelCell,
        carrier_tls: &mut i64,
    ) -> Result<BridgeCapOutcome, Trap>;

    /// Optional fast register-ABI path for synchronous `call.cap` (`nargs <= 3 && nresults <= 1`)
    /// that completes without parking, invoking guest units, or mutating `fuel` (`#3286`).
    ///
    /// Arguments are packed via [`pack_cap_handle_counts`] / [`pack_cap_tid_op`] so all 6 inputs
    /// pass in SysV integer registers (`rdi..r9`) with zero stack-buffer marshalling.
    #[inline]
    fn cap_call_fast(
        &self,
        _handle_counts: u64,
        _tid_op: u64,
        _a0: i64,
        _a1: i64,
        _a2: i64,
    ) -> FastCapOutcome {
        FastCapOutcome::Fallback
    }

    /// Whether `Self::cap_call_direct` is implemented so `cap_fast_tramp_for::<Self>` splits the
    /// direct scalar fast path (saving only `vmctx`, zero miss-register spills) from the general
    /// `cap_call_fast` body (`#3442`).
    #[inline(always)]
    fn has_direct_cap() -> bool
    where
        Self: Sized,
    {
        false
    }

    /// Optional zero-call direct scalar lookup (`nresults == 1`, `nargs <= 2`, `#3442`): returns
    /// `Some(f)` from a lock-free cache without making any calls, allowing `cap_fast_tramp_for`
    /// to tail-jump to the general path on miss and save only `vmctx` across `f(a0, a1)` on hit.
    #[inline(always)]
    fn cap_call_direct(&self, _handle_counts: u64, _tid_op: u64) -> Option<fn(i64, i64) -> i64>
    where
        Self: Sized,
    {
        None
    }

    /// Optional monomorphized dispatch handle for `krt_cap_call_r` (`#3286`), constructed safely
    /// via [`fast_bridge_dispatch`] so `krt_cap_call_r` tail-jumps directly into an inlined
    /// `Self::cap_call_fast` trampoline with zero vtable call and zero `Arc` alignment math.
    #[inline]
    fn fast_dispatch(&self) -> Option<FastBridgeDispatch> {
        None
    }

    /// §2.2 demand-paged child page-table miss (`off..off+len`, `flags` = `0` read / `1` write /
    /// `2` fatal). Blocks the calling Carrier OS thread in place until the child's pager supplies
    /// every missing page in `[null_guard, demand_limit)` or returns `Err(BridgeErr::Trap(Trap::MemoryFault))`.
    fn demand_page_miss(&self, _off: u64, _len: u64, _flags: u64) -> Result<(), BridgeErr> {
        Err(BridgeErr::Trap(Trap::MemoryFault))
    }

    /// `#3004` — validate page protections for every host page spanned by a multi-page bulk memory
    /// op (`off..off+len`, `write = true` for dst) before writing any byte, so a mid-span `Ro` or
    /// `None` page traps `MemoryFault` with zero partial writes (matching the interpreter oracle).
    fn check_bulk_span(&self, _off: u64, _len: u64, _write: bool) -> Result<(), Trap> {
        Ok(())
    }
}

/// Maximum IR safepoints between `Domain.poll` checks inside a hot JIT loop (#3285).
/// Hot loops decrement register-cached `fuel_rem` with zero memory loads (`add r, -1; js slow`).
/// Every `<= SAFEPOINT_POLL_STRIDE` safepoints (<= 4096 under `temen-runtime`'s default metered
/// `fuel_chunk`, <= 16384 unmetered), `fuel_rem` underflows into the cold `PreserveAll`
/// `krt_safepoint_slow` trampoline, which polls `Domain.poll` and refills fuel.
const SAFEPOINT_POLL_STRIDE: u64 = 16_384;

/// Thin stack/heap holder whose address lives in `KernelVmCtx.runtime_ctx`.
pub struct KernelBridgeHolder {
    pub bridge: Arc<dyn KernelBridge>,
    /// Metered fuel held back above `SAFEPOINT_POLL_STRIDE` (or when `domain_poll != 0` at entry)
    /// so hot-loop safepoints check `domain_poll` at least every `SAFEPOINT_POLL_STRIDE` iterations
    /// without loading `domain_poll` on every back-edge (#3285). Always `0` for unmetered cells
    /// and for `temen-runtime` default chunks (`fuel_chunk = 4096 <= SAFEPOINT_POLL_STRIDE`).
    banked_fuel: core::cell::Cell<u64>,
    /// Cold-path `TRAP_FREEZE` frame accumulator (`#3319`), never touched on normal execution.
    freeze: core::cell::RefCell<KernelFreezeCollector>,
}

impl KernelBridgeHolder {
    #[inline]
    fn new(bridge: Arc<dyn KernelBridge>) -> Self {
        Self {
            bridge,
            banked_fuel: core::cell::Cell::new(0),
            freeze: core::cell::RefCell::new(KernelFreezeCollector::default()),
        }
    }

    #[cold]
    #[inline(never)]
    fn take_captured_frames(&self) -> KernelCapturedFrames {
        self.freeze.borrow_mut().finalize()
    }

    #[cold]
    #[inline(never)]
    fn set_completed_cap_results(&self, vals: Vec<i64>) {
        let mut f = self.freeze.borrow_mut();
        if f.completed_cap_results.is_none() {
            f.completed_cap_results = Some(vals);
        }
    }

    #[cold]
    #[inline(never)]
    fn mark_last_frame_jit_invoke(&self) {
        const FRAME_JIT_INVOKE: u8 = 1;
        let mut f = self.freeze.borrow_mut();
        if let Some(fr) = f.frames.last_mut() {
            fr.invoke_flags |= FRAME_JIT_INVOKE;
        }
    }

    #[cold]
    #[inline(never)]
    fn mark_upcall_boundary(&self) {
        let mut f = self.freeze.borrow_mut();
        if let Some(idx) = f.frames.len().checked_sub(1) {
            f.upcall_top_indices.push(idx);
        }
    }

    #[cold]
    #[inline(never)]
    fn mark_pending_resume(&self) {
        self.freeze.borrow_mut().pending_resume = true;
    }

    #[inline]
    fn fast_dispatch_pair(&self) -> (CapFastTramp, *const c_void) {
        match self.bridge.fast_dispatch() {
            Some(d) => (d.tramp, d.data),
            None => (krt_cap_call_r_dyn, core::ptr::null()),
        }
    }

    /// Cap `fuel.remaining` to `SAFEPOINT_POLL_STRIDE` (or `0` when `poll_pending` is true so the
    /// very next guest safepoint enters `krt_safepoint_slow` immediately), banking any excess
    /// metered fuel in `self.banked_fuel`.
    #[inline]
    fn clamp_fuel(&self, fuel: &mut FuelCell, poll_pending: bool) {
        let cap = if poll_pending {
            0
        } else {
            SAFEPOINT_POLL_STRIDE
        };
        if !fuel.metered {
            fuel.remaining = cap;
            return;
        }
        if fuel.remaining > cap {
            let excess = fuel.remaining - cap;
            self.banked_fuel
                .set(self.banked_fuel.get().saturating_add(excess));
            fuel.remaining = cap;
        }
    }

    /// Merge any banked metered fuel back into `fuel.remaining` and restore `u64::MAX` for
    /// unmetered cells when returning from guest execution.
    #[inline]
    fn unbank_fuel(&self, fuel: &mut FuelCell) {
        let banked = self.banked_fuel.replace(0);
        if fuel.metered {
            fuel.remaining = fuel.remaining.saturating_add(banked);
        } else {
            fuel.remaining = u64::MAX;
        }
    }

    /// Merge any banked metered fuel back into `fuel.remaining` before invoking a host callback
    /// that may inspect or refund `fuel`. Fast no-op when `banked_fuel == 0`.
    #[inline]
    fn unbank_for_bridge(&self, fuel: &mut FuelCell) {
        let banked = self.banked_fuel.get();
        if banked != 0 {
            self.banked_fuel.set(0);
            if fuel.metered {
                fuel.remaining = fuel.remaining.saturating_add(banked);
            }
        }
    }
}

struct KernelBackedPage {
    backing: Arc<dyn SharedBacking>,
    region_off: u64,
    writable: bool,
    max_writable: bool,
}

impl Drop for KernelBackedPage {
    fn drop(&mut self) {
        if self.max_writable {
            self.backing.release_write_mapping_pages(1);
        }
    }
}

struct KernelMemState {
    prots: ProtTable,
    backed: BTreeMap<u64, KernelBackedPage>,
    /// Sorted, disjoint uncommitted `PROT_NONE` VA reservations (`#3443`).
    reservations: Vec<VaReservation>,
}

fn validate_kernel_page_range(
    off: u64,
    len: u64,
    reserved: u64,
    null_guard: u64,
    page: u64,
) -> Result<(u64, u64, u64), i64> {
    if len == 0 || !off.is_multiple_of(page) || off < null_guard {
        return Err(errno::EINVAL);
    }
    let end = off.checked_add(len).ok_or(errno::EINVAL)?;
    let rounded_end = end
        .checked_add(page - 1)
        .map(|x| x & !(page - 1))
        .ok_or(errno::EINVAL)?;
    if rounded_end > reserved {
        return Err(errno::EINVAL);
    }
    let first = off / page;
    let last = (rounded_end / page) - 1;
    Ok((first, last, rounded_end))
}

/// Hardware guard-paged linear memory window for `Engine::Cranelift` (reuses `mem::GuestWindow`).
pub struct KernelMemory {
    /// Opt-in write-protect dirty-page tracker (`#3314`).
    ///
    /// **Drop order invariant:** MUST be declared BEFORE `window` so `WpHandle::drop` unregisters
    /// from the global fault registry and drains in-flight handlers BEFORE `GuestWindow::drop`
    /// releases the virtual address range.
    wp: std::sync::OnceLock<mem::WpHandle>,
    window: GuestWindow,
    reserved: u64,
    mapped: AtomicU64,
    /// Monotonic version counter bumped on any page-map mutation (`protect`/`grow`/`map_anon`/
    /// `unmap_range`/`protect_range`/`map_region`/`supply_page`), matching `BytecodeMem`.
    map_version: AtomicU64,
    /// Monotonic cursor bumped whenever dirty pages are drained, cleared, or re-armed (`#3314`).
    dirty_epoch: AtomicU64,
    null_guard: u64,
    /// Lowest byte offset above which all mapped pages in `[rw_floor, mapped)` are known
    /// `PageProt::Rw` (`u64::MAX` once any page-map op other than contiguous `grow` mutates
    /// protections, `#3583`).
    rw_floor: AtomicU64,
    /// §2.2 demand-paged declared window byte limit (`0` when not demand-paged).
    demand_limit: AtomicU64,
    /// §2.2 demand-paged access table (`declared_pages + 1` bytes; sentinel = `PAGE_READ | PAGE_WRITE`).
    access_table: std::sync::OnceLock<Arc<[AtomicU8]>>,
    /// True while `[null_guard, mapped)` is a single contiguous readable mapping on a single-carrier
    /// domain (no `PROT_NONE` holes, no demand paging, no `SharedRegion` aliases, no sibling threads),
    /// letting `read_bytes` bypass `sigsetjmp` (`mem::try_access`) safely (`#3577`).
    flat_readable: AtomicBool,
    /// True while `[null_guard, mapped)` is additionally all-writable (no RO segments, no dirty-page
    /// write-protection), letting `write_bytes` bypass `mem::try_access` safely (`#3577`).
    flat_writable: AtomicBool,
    state: Mutex<KernelMemState>,
}

// SAFETY: `GuestWindow` is an OS virtual memory mapping with no thread affinity; concurrent guest
// accesses synchronize via hardware atomic instructions and memory barriers.
unsafe impl Send for KernelMemory {}
unsafe impl Sync for KernelMemory {}

impl KernelMemory {
    /// Disable the flat-window fast path (`read_bytes`/`write_bytes` without `mem::try_access`).
    /// Must be called before spawning any concurrent carrier/thread on this domain so concurrent
    /// `vm.unmap`/`vm.protect` can never race with an unguarded host copy.
    #[inline]
    pub fn disable_flat_access(&self) {
        self.flat_readable.store(false, Ordering::Release);
        self.flat_writable.store(false, Ordering::Release);
    }

    /// Allocate a hardware guard-paged window for `size_log2`, seed `initial_data`, apply
    /// read-only page protections, and install the Invariant 13 `POWERBOX_NULL_GUARD`.
    pub fn try_new(size_log2: u8, initial_data: &[KernelInitialData]) -> Option<Arc<KernelMemory>> {
        Self::try_new_growable(size_log2, size_log2, initial_data)
    }

    /// Allocate a growable hardware guard-paged window backed for `initial_log2` inside a virtual
    /// reservation of `reserved_log2` (`>= initial_log2`).
    pub fn try_new_growable(
        initial_log2: u8,
        reserved_log2: u8,
        initial_data: &[KernelInitialData],
    ) -> Option<Arc<KernelMemory>> {
        let initial_bytes = 1usize.checked_shl(u32::from(initial_log2))?;
        let reserved_bytes = 1usize.checked_shl(u32::from(reserved_log2.max(initial_log2)))?;
        let page = mem::page_size();
        let p_u64 = page as u64;
        let alloc_reserved = reserved_bytes.max(page);
        let mut window = GuestWindow::try_new(initial_bytes, alloc_reserved)?;
        {
            let slice = window.rw_mut();
            for d in initial_data {
                let start = usize::try_from(d.offset).ok()?;
                let end = start.checked_add(d.bytes.len())?;
                if end > slice.len() {
                    return None;
                }
                slice[start..end].copy_from_slice(&d.bytes);
            }
        }
        let npages = (initial_bytes as u64).div_ceil(p_u64) as usize;
        let mut prots = ProtTable::from_fill(npages, PageProt::Rw);
        let mut rw_floor = 0u64;
        let mut has_ro = false;
        // Apply read-only protections on read-only data segments (page-aligned spans).
        for d in initial_data {
            if d.readonly && !d.bytes.is_empty() {
                has_ro = true;
                let aligned_off = d.offset & !(p_u64 - 1);
                let end = d.offset.checked_add(d.bytes.len() as u64)?;
                let aligned_len = (end - aligned_off).div_ceil(p_u64) * p_u64;
                if !window.protect(aligned_off, aligned_len, Prot::Ro) {
                    return None;
                }
                let first_pg = aligned_off / p_u64;
                let last_pg = ((aligned_off + aligned_len) / p_u64).min(npages as u64);
                prots.set_range(first_pg, last_pg, PageProt::Ro);
                rw_floor = rw_floor.max(aligned_off.saturating_add(aligned_len));
            }
        }
        // Invariant 13 (#1094): unconditionally unmap [0, POWERBOX_NULL_GUARD) when the window is
        // at least that large.
        let guard = temen_ir::module_null_guard();
        let null_guard = if guard > 0 && guard <= initial_bytes as u64 {
            if !window.seed_null_guard(guard) {
                return None;
            }
            let guard_pages = (guard / p_u64).min(npages as u64);
            prots.set_range(0, guard_pages, PageProt::None);
            guard
        } else {
            0
        };
        rw_floor = rw_floor.max(null_guard);
        // Install the process-wide signal/VEH guard once at window creation so `read_bytes` and
        // `write_bytes` don't repeat `Once::call_once` on every host buffer access (`#3297`).
        mem::install_guard();
        Some(Arc::new(KernelMemory {
            wp: std::sync::OnceLock::new(),
            window,
            reserved: reserved_bytes as u64,
            mapped: AtomicU64::new(initial_bytes as u64),
            map_version: AtomicU64::new(0),
            dirty_epoch: AtomicU64::new(0),
            null_guard,
            rw_floor: AtomicU64::new(rw_floor),
            demand_limit: AtomicU64::new(0),
            access_table: std::sync::OnceLock::new(),
            flat_readable: AtomicBool::new(true),
            flat_writable: AtomicBool::new(!has_ro),
            state: Mutex::new(KernelMemState {
                prots,
                backed: BTreeMap::new(),
                reservations: Vec::new(),
            }),
        }))
    }

    /// Empty placeholder window for memoryless modules.
    pub fn empty() -> Arc<KernelMemory> {
        Arc::new(KernelMemory {
            wp: std::sync::OnceLock::new(),
            window: GuestWindow::try_new(0, 0).expect("empty GuestWindow"),
            reserved: 0,
            mapped: AtomicU64::new(0),
            map_version: AtomicU64::new(0),
            dirty_epoch: AtomicU64::new(0),
            null_guard: 0,
            rw_floor: AtomicU64::new(u64::MAX),
            demand_limit: AtomicU64::new(0),
            access_table: std::sync::OnceLock::new(),
            flat_readable: AtomicBool::new(false),
            flat_writable: AtomicBool::new(false),
            state: Mutex::new(KernelMemState {
                prots: ProtTable::new(),
                backed: BTreeMap::new(),
                reservations: Vec::new(),
            }),
        })
    }

    /// Coalesce and apply OS `prot` to every contiguous run of `PageProt::Rw` non-backed host
    /// pages in `[null_guard, limit)`. Returns `true` if all OS `protect` calls succeeded.
    fn protect_all_anon_rw_runs(
        &self,
        st: &KernelMemState,
        limit_bytes: u64,
        prot: Prot,
        arm_wp: Option<&mem::WpHandle>,
    ) -> bool {
        let page = self.page_size();
        let first_pg = (self.null_guard / page) as usize;
        let prots = st.prots.as_slice();
        let max_pg = (limit_bytes.div_ceil(page) as usize).min(prots.len());
        let mut ok = true;
        let mut pg = first_pg;
        while pg < max_pg {
            if prots[pg] != PageProt::Rw || st.backed.contains_key(&(pg as u64)) {
                pg += 1;
                continue;
            }
            let run_start = pg;
            while pg < max_pg && prots[pg] == PageProt::Rw && !st.backed.contains_key(&(pg as u64))
            {
                pg += 1;
            }
            if let Some(wp) = arm_wp {
                wp.set_wp_range(run_start, pg);
            }
            let off = (run_start as u64) * page;
            let len = ((pg - run_start) as u64) * page;
            if !self.window.protect(off, len, prot) {
                ok = false;
            }
        }
        ok
    }

    /// Arm opt-in native write-protect dirty-page tracking (`#3314`), feeding directly into
    /// `temen_mem::DirtyBitmap` (Invariant #15).
    ///
    /// Completely inert to guest observation (`INVARIANTS.md` #9b): `page_runs()`, `page_prot()`,
    /// `read_bytes()`, `write_bytes()`, and guest `PageProt::Ro`/`None` faults behave identically
    /// whether armed or unarmed. Returns `false` if this window is empty or the process-wide
    /// tracker table is full (caller falls back transparently to compare-by-page).
    pub fn enable_dirty_tracking(&self) -> bool {
        if self.window.base().is_null() || self.reserved == 0 {
            return false;
        }
        let st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let wp = if let Some(existing) = self.wp.get() {
            existing
        } else {
            let Some(handle) = mem::WpHandle::try_register(self.window.base(), self.reserved)
            else {
                return false;
            };
            let _ = self.wp.set(handle);
            self.wp.get().expect("just set WpHandle")
        };
        let mapped = self.mapped();
        let tracked_lim = mapped.min(wp.tracked_bytes());
        wp.clear_all_and_drain();
        wp.set_active(true);
        self.flat_writable.store(false, Ordering::Release);
        let ok = self.protect_all_anon_rw_runs(&st, tracked_lim, Prot::Ro, Some(wp));
        wp.dirty().clear();
        if !ok || mapped > wp.tracked_bytes() {
            wp.dirty().mark_all_dirty();
        }
        self.dirty_epoch.fetch_add(1, Ordering::AcqRel);
        true
    }

    /// Disarm native write-protect dirty-page tracking and restore OS `Prot::Rw` on all logical
    /// `PageProt::Rw` non-backed pages.
    pub fn disable_dirty_tracking(&self) {
        let st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let Some(wp) = self.wp.get() else {
            return;
        };
        if !wp.is_active() {
            return;
        }
        wp.set_active(false);
        wp.clear_all_and_drain();
        let mapped = self.mapped();
        let _ = self.protect_all_anon_rw_runs(&st, mapped, Prot::Rw, None);
        wp.dirty().mark_all_dirty();
        self.dirty_epoch.fetch_add(1, Ordering::AcqRel);
    }

    /// Whether opt-in native write-protect dirty-page tracking is currently armed on this window.
    #[inline]
    pub fn is_dirty_tracking_enabled(&self) -> bool {
        self.wp.get().is_some_and(mem::WpHandle::is_active)
    }

    /// Monotonic page-map version counter (bumped on every `protect`/`grow`/`map_*`/`unmap_*`).
    #[inline]
    pub fn map_version(&self) -> u64 {
        self.map_version.load(Ordering::Acquire)
    }

    /// Monotonic dirty-tracking cursor (bumped whenever dirty pages are drained/cleared/armed).
    #[inline]
    pub fn dirty_epoch(&self) -> u64 {
        self.dirty_epoch.load(Ordering::Acquire)
    }

    /// Atomic snapshot of `(mapped_bytes, map_version, per_host_page_prots)` for `PageImage`.
    pub fn snapshot_state_meta(&self) -> (u64, u64, Vec<PageProt>) {
        let st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        (self.mapped(), self.map_version(), st.prots.to_vec())
    }

    /// `#3004` — check that every host page spanned by `offset..offset+len` permits `write`
    /// (`PageProt::Rw`) or read (`PageProt::Rw | PageProt::Ro`) before a bulk op mutates memory.
    pub fn check_bulk_span(&self, offset: u64, len: u64, write: bool) -> Result<(), Trap> {
        if len == 0 {
            return Ok(());
        }
        let end = offset.checked_add(len).ok_or(Trap::MemoryFault)?;
        let mapped = self.mapped();
        if offset < self.null_guard || end > mapped {
            return Err(Trap::MemoryFault);
        }
        // #3583: lock-free fast path when every page in `[rw_floor, mapped)` is known `PageProt::Rw`
        // (the common case for heap/stack spans above `.rodata` when only contiguous `grow` ran).
        if offset >= self.rw_floor.load(Ordering::Acquire) {
            return Ok(());
        }
        let page = self.page_size();
        let first = (offset / page) as usize;
        let last = ((end - 1) / page) as usize;
        let st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let prots = st.prots.as_slice();
        if last >= prots.len() {
            return Err(Trap::MemoryFault);
        }
        for &prot in &prots[first..=last] {
            let ok = if write {
                prot == PageProt::Rw
            } else {
                matches!(prot, PageProt::Rw | PageProt::Ro)
            };
            if !ok {
                return Err(Trap::MemoryFault);
            }
        }
        Ok(())
    }

    /// Clear pending dirty bits without changing OS page protections.
    pub fn clear_dirty_pages(&self) {
        if let Some(wp) = self.wp.get() {
            wp.dirty().clear();
            self.dirty_epoch.fetch_add(1, Ordering::AcqRel);
        }
    }

    /// Force the next [`Self::take_dirty_pages_and_rearm`] to return `None` (full compare-by-page).
    pub fn mark_all_dirty(&self) {
        if let Some(wp) = self.wp.get() {
            wp.dirty().mark_all_dirty();
            self.dirty_epoch.fetch_add(1, Ordering::AcqRel);
        }
    }

    /// Atomically drain the sorted list of canonical 4 KiB pages dirtied since the previous
    /// capture and re-arm write-protection **only** on the host pages that were dirtied
    /// (`O(|dirty|)` re-arm cost on sparse windows, `#3314`).
    ///
    /// Returns `None` if dirty tracking is unarmed or overflowed (in which case all logical RW
    /// pages are re-armed in coalesced runs so the *next* capture can run incrementally).
    pub fn take_dirty_pages_and_rearm(&self) -> Option<Vec<u64>> {
        let st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let wp = self.wp.get()?;
        if !wp.is_active() {
            return None;
        }
        let mapped = self.mapped();
        let page = self.page_size();
        let tracked_lim = mapped.min(wp.tracked_bytes());
        let dirty = wp.dirty().take_pages(mapped);
        if let Some(ref dirty_4k) = dirty {
            // Re-protect only the unique logical-RW non-backed host pages covered by `dirty_4k`,
            // coalesced into contiguous runs.
            let mut dirty_hps: Vec<usize> = Vec::with_capacity(dirty_4k.len());
            for &pg_4k in dirty_4k {
                let off = pg_4k.saturating_mul(temen_mem::DIRTY_PAGE_SIZE);
                if off < self.null_guard || off >= tracked_lim {
                    continue;
                }
                let hp = (off / page) as usize;
                if st.prots.get(hp) == Some(PageProt::Rw)
                    && !st.backed.contains_key(&(hp as u64))
                    && dirty_hps.last().copied() != Some(hp)
                {
                    dirty_hps.push(hp);
                }
            }
            let mut rearm_ok = true;
            let mut i = 0usize;
            while i < dirty_hps.len() {
                let start = dirty_hps[i];
                let mut end = start + 1;
                i += 1;
                while i < dirty_hps.len() && dirty_hps[i] == end {
                    end += 1;
                    i += 1;
                }
                wp.set_wp_range(start, end);
                let off = (start as u64) * page;
                let len = ((end - start) as u64) * page;
                if !self.window.protect(off, len, Prot::Ro) {
                    rearm_ok = false;
                }
            }
            if !rearm_ok {
                wp.dirty().mark_all_dirty();
            }
        } else {
            // Overflow / first resync: re-protect all logical-RW non-backed runs coalesced.
            wp.clear_all_and_drain();
            let ok = self.protect_all_anon_rw_runs(&st, tracked_lim, Prot::Ro, Some(wp));
            if !ok || mapped > wp.tracked_bytes() {
                wp.dirty().mark_all_dirty();
            }
        }
        self.dirty_epoch.fetch_add(1, Ordering::AcqRel);
        dirty
    }

    /// §2.2 / #2164 / #2438: switch this window into demand-paged mode before launching a paged
    /// child. Marks every page in `[0, mapped)` as `PageProt::None` and `PROT_NONE`, and installs
    /// the `declared_pages + 1`-byte access table (sentinel = `PAGE_READ | PAGE_WRITE`).
    pub fn enable_demand_paging(&self) -> bool {
        let page = self.page_size();
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(wp) = self.wp.get().filter(|w| w.is_active()) {
            wp.clear_all_and_drain();
            wp.dirty().mark_all_dirty();
        }
        let initial_bytes = self.mapped();
        let npages = initial_bytes.div_ceil(page) as usize;
        self.rw_floor.store(u64::MAX, Ordering::Release);
        self.disable_flat_access();
        if initial_bytes > 0 && !self.window.protect(0, initial_bytes, Prot::None) {
            return false;
        }
        st.prots.resize(npages, PageProt::None);
        st.prots.fill(PageProt::None);
        let mut tbl: Vec<AtomicU8> = Vec::with_capacity(npages + 1);
        for _ in 0..npages {
            tbl.push(AtomicU8::new(0));
        }
        tbl.push(AtomicU8::new(temen_ir::PAGE_READ | temen_ir::PAGE_WRITE));
        self.demand_limit.store(initial_bytes, Ordering::Release);
        let _ = self.access_table.set(tbl.into());
        self.map_version.fetch_add(1, Ordering::AcqRel);
        true
    }

    /// §2.2 / #2489: re-enable demand paging on a thawed child window after `PageImage` restore,
    /// preserving every already-supplied `Ro`/`Rw` page while keeping unsupplied `PageProt::None`
    /// pages faulting through `access_table` and hardware `PROT_NONE`.
    pub fn restore_demand_paging(&self, demand_limit: u64) -> bool {
        if demand_limit == 0 || demand_limit > self.mapped() {
            return false;
        }
        let page = self.page_size();
        let st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        self.rw_floor.store(u64::MAX, Ordering::Release);
        let npages = demand_limit.div_ceil(page) as usize;
        let mut tbl: Vec<AtomicU8> = Vec::with_capacity(npages + 1);
        for pg in 0..npages {
            let bits = match st.prots.prot_or_none(pg as u64) {
                PageProt::None => 0,
                PageProt::Ro => temen_ir::PAGE_READ,
                PageProt::Rw => temen_ir::PAGE_READ | temen_ir::PAGE_WRITE,
            };
            tbl.push(AtomicU8::new(bits));
        }
        tbl.push(AtomicU8::new(temen_ir::PAGE_READ | temen_ir::PAGE_WRITE));
        self.demand_limit.store(demand_limit, Ordering::Release);
        let _ = self.access_table.set(tbl.into());
        self.map_version.fetch_add(1, Ordering::AcqRel);
        true
    }

    /// Declared window byte limit for §2.2 demand paging (`0` when not demand-paged).
    #[inline]
    pub fn demand_limit(&self) -> u64 {
        self.demand_limit.load(Ordering::Acquire)
    }

    /// Pointer to the demand-paged access table (`null` when not demand-paged).
    #[inline]
    pub fn access_table_ptr(&self) -> *const AtomicU8 {
        self.access_table
            .get()
            .map_or(core::ptr::null(), |t| t.as_ptr())
    }

    /// Current page protection of page `page_idx` (`PageProt::None` if out of range).
    pub fn page_prot(&self, page_idx: u64) -> PageProt {
        let st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        st.prots.prot_or_none(page_idx)
    }

    /// Invariant 13 NULL-guard extent for this window.
    #[inline]
    pub fn null_guard(&self) -> u64 {
        self.null_guard
    }

    /// Mirror a page-protection update into the demand-paged access table (if enabled), and
    /// invalidate `rw_floor` so `check_bulk_span` consults `prots` after any non-`grow` page-map
    /// change (`#3583`).
    #[inline]
    fn sync_access_table(&self, first_pg: u64, last_pg: u64, prot: PageProt) {
        self.rw_floor.store(u64::MAX, Ordering::Release);
        let Some(tbl) = self.access_table.get() else {
            return;
        };
        let declared_pages = tbl.len().saturating_sub(1);
        if declared_pages == 0 {
            return;
        }
        let bits = match prot {
            PageProt::None => 0,
            PageProt::Ro => temen_ir::PAGE_READ,
            PageProt::Rw => temen_ir::PAGE_READ | temen_ir::PAGE_WRITE,
        };
        let hi = (last_pg as usize).min(declared_pages - 1);
        for pg in (first_pg as usize)..=hi {
            tbl[pg].store(bits, Ordering::Release);
        }
    }

    /// §2.2: write `bytes` into an unsupplied demand page at child-relative `page_base` and
    /// publish `PageProt::Rw` + `PAGE_READ | PAGE_WRITE` with release ordering so no guest thread
    /// observes the page mapped before its bytes are in place. Returns `true` if supplied (or
    /// already supplied by a racing thread).
    pub fn supply_page(&self, page_base: u64, bytes: &[u8]) -> bool {
        let page = self.page_size();
        let demand_limit = self.demand_limit();
        if demand_limit == 0
            || !page_base.is_multiple_of(page)
            || page_base < self.null_guard
            || page_base >= demand_limit
        {
            return false;
        }
        let expected_len = page.min(demand_limit - page_base) as usize;
        if bytes.len() != expected_len {
            return false;
        }
        let pg = (page_base / page) as usize;
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if st.prots.get(pg) != Some(PageProt::None) {
            return true;
        }
        if !self
            .window
            .protect(page_base, expected_len as u64, Prot::Rw)
        {
            return false;
        }
        // SAFETY: `page_base..page_base+expected_len` is within `[0, demand_limit <= mapped]`,
        // now `Prot::Rw`, and `access_table[pg]` is still 0 (no guest thread can touch it yet).
        unsafe {
            core::ptr::copy_nonoverlapping(
                bytes.as_ptr(),
                self.window.base().add(page_base as usize),
                expected_len,
            );
        }
        st.prots.set_one(pg as u64, PageProt::Rw);
        self.sync_access_table(pg as u64, pg as u64, PageProt::Rw);
        self.wp_note_rw_range(&st, pg, pg + 1, page_base, expected_len as u64);
        self.map_version.fetch_add(1, Ordering::AcqRel);
        true
    }

    #[inline]
    fn wp_clear_range(&self, first: usize, last: usize) {
        if let Some(wp) = self.wp.get().filter(|w| w.is_active()) {
            wp.clear_wp_range_and_drain(first, last);
        }
    }

    #[inline]
    fn wp_note_rw_range(&self, st: &KernelMemState, first: usize, last: usize, off: u64, len: u64) {
        let Some(wp) = self.wp.get().filter(|w| w.is_active()) else {
            return;
        };
        let page = self.page_size();
        let tracked_pages = (wp.tracked_bytes() / page) as usize;
        let guard_pages = (self.null_guard / page) as usize;
        for pg in first.max(guard_pages)..last.min(tracked_pages) {
            if !st.backed.contains_key(&(pg as u64)) {
                wp.set_wp_range(pg, pg + 1);
            }
        }
        wp.dirty().mark_range(off, len);
        if off.saturating_add(len) > wp.tracked_bytes() {
            wp.dirty().mark_all_dirty();
        }
    }

    /// Release all `SharedBacking` references held by aliased pages on domain teardown.
    pub fn clear_backed(&self) {
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .backed
            .clear();
    }

    /// Re-alias all §13 `SharedRegion` mappings from `self` into `dst` (used by `fork()`).
    pub fn clone_aliases_into(&self, dst: &KernelMemory) -> Result<(), i64> {
        self.clone_aliases_into_with(dst, &[])
    }

    /// Re-alias all §13 `SharedRegion` mappings from `self` into `dst`, substituting any
    /// `old_region_id` present in `remaps` with its replacement backing (`#2970`).
    pub fn clone_aliases_into_with(
        &self,
        dst: &KernelMemory,
        remaps: &[(u64, Arc<dyn SharedBacking>)],
    ) -> Result<(), i64> {
        struct AliasSpan {
            win_off: u64,
            region_off: u64,
            len: u64,
            writable: bool,
            backing: Arc<dyn SharedBacking>,
        }
        let page = self.page_size();
        let spans: Vec<AliasSpan> = {
            let st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            let mut out: Vec<AliasSpan> = Vec::new();
            for (&pg, bp) in &st.backed {
                let win_off = pg * page;
                let backing = remaps
                    .iter()
                    .find(|(id, _)| *id == bp.backing.region_id())
                    .map(|(_, b)| Arc::clone(b))
                    .unwrap_or_else(|| Arc::clone(&bp.backing));
                if let Some(last) = out.last_mut() {
                    if last.win_off + last.len == win_off
                        && last.backing.region_id() == backing.region_id()
                        && last.region_off + last.len == bp.region_off
                        && last.writable == bp.writable
                    {
                        last.len += page;
                        continue;
                    }
                }
                out.push(AliasSpan {
                    win_off,
                    region_off: bp.region_off,
                    len: page,
                    writable: bp.writable,
                    backing,
                });
            }
            out
        };
        for span in spans {
            dst.map_region(
                span.win_off,
                span.region_off,
                span.len,
                span.writable,
                span.backing,
            )?;
        }
        let res = self.va_reservations();
        if !res.is_empty() {
            dst.restore_va_reservations(&res)?;
        }
        Ok(())
    }

    fn map_anon_inner(&self, offset: u64, len: u64, prot: PageProt, excl: bool) -> Result<(), i64> {
        let page = self.page_size();
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let (first, last, rounded_end) =
            validate_kernel_page_range(offset, len, self.reserved, self.null_guard, page)?;
        let span_len = (last - first + 1) * page;
        if excl && va_reservation_overlaps(&st.reservations, offset, rounded_end) {
            return Err(errno::EEXIST);
        }
        for pg in first..=last {
            if st.backed.contains_key(&pg) {
                return Err(errno::EEXIST);
            }
            if excl && st.prots.prot_or_none(pg) != PageProt::None {
                return Err(errno::EEXIST);
            }
        }
        self.disable_flat_access();
        if prot == PageProt::None {
            self.wp_clear_range(first as usize, (last + 1) as usize);
            let cur_mapped = self.mapped();
            let unmap_end = rounded_end.min(cur_mapped);
            if unmap_end > offset {
                self.window.unmap_to_none(offset, unmap_end - offset)?;
            }
            let lim = (st.prots.len() as u64).min(last + 1);
            if first < lim {
                st.prots.set_range(first, lim, PageProt::None);
            }
            self.sync_access_table(first, last, PageProt::None);
            self.map_version.fetch_add(1, Ordering::AcqRel);
            return Ok(());
        }
        let hw = match prot {
            PageProt::Rw => Prot::Rw,
            PageProt::Ro => Prot::Ro,
            PageProt::None => Prot::None,
        };
        if prot != PageProt::Rw {
            self.wp_clear_range(first as usize, (last + 1) as usize);
        }
        self.window.map_anon_zeroed(offset, span_len, hw)?;
        st.prots.set_range(first, last + 1, prot);
        if prot == PageProt::Rw {
            self.wp_note_rw_range(&st, first as usize, (last + 1) as usize, offset, span_len);
        }
        self.sync_access_table(first, last, prot);
        let old = self.mapped();
        if rounded_end > old {
            self.mapped.store(rounded_end, Ordering::Release);
        }
        self.map_version.fetch_add(1, Ordering::AcqRel);
        Ok(())
    }

    #[inline]
    pub fn base(&self) -> *mut u8 {
        self.window.base()
    }

    #[inline]
    pub fn reserved(&self) -> u64 {
        self.reserved
    }

    #[inline]
    pub fn mapped(&self) -> u64 {
        self.mapped.load(Ordering::Acquire)
    }

    /// Restore read-write access on the prefix and read the low `mapped` bytes for post-run capture.
    pub(crate) fn snapshot_low(&self) -> Option<Vec<u8>> {
        self.disable_dirty_tracking();
        let len = self.mapped() as usize;
        if len == 0 {
            return Some(Vec::new());
        }
        if !self.window.restore_rw() {
            return None;
        }
        self.window.read_low(len)
    }

    #[inline]
    pub(crate) fn mapped_ptr(&self) -> *const AtomicU64 {
        &self.mapped as *const AtomicU64
    }

    #[inline]
    fn access_window(&self) -> crate::Window {
        crate::Window {
            base: self.window.base(),
            mapped: self.mapped(),
            reserved: self.reserved.max(mem::page_size() as u64),
        }
    }

    /// Atomic load from a naturally-aligned, in-bounds guest offset (used by `WaitIndex` futex
    /// compare predicates in `temen-runtime`).
    pub fn atomic_load(&self, addr: u64, width64: bool) -> Option<u64> {
        let width = if width64 { 8u64 } else { 4u64 };
        let mapped = self.mapped();
        let guard = self.null_guard;
        if guard > 0 && guard <= mapped && addr < guard {
            return None;
        }
        if !addr.is_multiple_of(width) || addr.checked_add(width).is_none_or(|e| e > mapped) {
            return None;
        }
        // SAFETY: `[addr, addr+width)` is committed and naturally aligned inside `self.window`;
        // `try_load_in` recovers cleanly if the page was dynamically unmapped (`Prot::None`).
        unsafe {
            let ptr = self.window.base().add(addr as usize);
            mem::try_load_in(
                self.window.base(),
                self.reserved.max(mem::page_size() as u64) as usize,
                ptr,
                width as u32,
            )
        }
    }

    /// Run `code` (a `CompiledKernelModule` trampoline) under the OS hardware guard (`SIGSEGV`/VEH).
    /// Returns `true` if a hardware memory fault in the window range was caught (`MemoryFault`).
    ///
    /// # Safety
    /// `code`, `args`, `results`, `fn_table`, and `vmctx` must be valid for the call duration.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn run_guarded(
        &self,
        code: *const u8,
        args: *const i64,
        results: *mut i64,
        fn_table: *const AtomicPtr<KernelFnRecord>,
        vmctx: *mut KernelVmCtx,
    ) -> bool {
        mem::run_guarded_kernel(
            &self.window,
            code,
            args,
            results,
            self.window.base(),
            fn_table as *const c_void,
            vmctx as *mut i64,
        )
    }
    /// Execute `f` with a zero-copy borrowed [`temen_mem::Region`] view over this window's live
    /// mapping (`[0, mapped)`), plus its current [`temen_mask::Window`], per-page [`PageProt`]
    /// snapshot, `null_guard`, `page_size`, and `demand_limit` so `Engine::Bytecode` can resume
    /// thawed `FrameSnap` frames directly against `KernelMemory` with true shared memory and
    /// hardware atomics across sibling Cranelift threads (`#3319`).
    pub fn with_borrowed_region<R>(
        &self,
        f: impl FnOnce(
            Option<(
                &temen_mem::Region,
                temen_mask::Window,
                &[PageProt],
                u64,
                u64,
                u64,
            )>,
        ) -> R,
    ) -> R {
        let base = self.window.base();
        if base.is_null() || self.reserved == 0 {
            return f(None);
        }
        let prots = self
            .state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .prots
            .to_vec();
        let mapped = self.mapped();
        let size_log2 = self.reserved.trailing_zeros() as u8;
        let win = temen_mask::Window::with_mapped(size_log2, mapped);
        let demand_limit = self.demand_limit.load(Ordering::Acquire);
        // SAFETY: `self.window` stays alive and pinned at `base` for the duration of `f`;
        // `mapped <= self.reserved`, and `prots` enforces `PageProt::None`/`Ro` before any read
        // or write touches a non-mapped or read-only page.
        let region = unsafe { temen_mem::Region::shared(base, mapped) };
        f(Some((
            &region,
            win,
            &prots,
            self.null_guard,
            mem::page_size() as u64,
            demand_limit,
        )))
    }

    fn unmap_range_inner(
        &self,
        offset: u64,
        len: u64,
        release_reservation: bool,
    ) -> Result<(), i64> {
        let page = self.page_size();
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let (first, last, _rounded_end) =
            validate_kernel_page_range(offset, len, self.reserved, self.null_guard, page)?;
        let span_len = (last - first + 1) * page;
        if release_reservation {
            va_reservation_remove(&mut st.reservations, offset, span_len);
        }
        self.rw_floor.store(u64::MAX, Ordering::Release);
        self.disable_flat_access();
        self.wp_clear_range(first as usize, (last + 1) as usize);
        self.window.unmap_to_none(offset, span_len)?;
        for pg in first..=last {
            st.backed.remove(&pg);
        }
        let lim = (st.prots.len() as u64).min(last + 1);
        if first < lim {
            st.prots.set_range(first, lim, PageProt::None);
        }
        self.sync_access_table(first, last, PageProt::None);
        self.map_version.fetch_add(1, Ordering::AcqRel);
        Ok(())
    }
}

impl GuestMem for KernelMemory {
    fn window_size(&self) -> u64 {
        self.mapped()
    }

    fn reserved_size(&self) -> u64 {
        self.reserved
    }

    fn page_size(&self) -> u64 {
        mem::page_size() as u64
    }

    fn region_page_size(&self) -> u64 {
        mem::region_granularity() as u64
    }

    fn read_bytes(&self, offset: u64, out: &mut [u8]) -> Result<(), Trap> {
        if out.is_empty() {
            return Ok(());
        }
        let mapped = self.mapped();
        let end = offset
            .checked_add(out.len() as u64)
            .ok_or(Trap::MemoryFault)?;
        if offset < self.null_guard || end > mapped || self.window.base().is_null() {
            return Err(Trap::MemoryFault);
        }
        if self.flat_readable.load(Ordering::Acquire) {
            // SAFETY: `flat_readable` guarantees `[null_guard, mapped)` is a single contiguous
            // readable mapping on a single-carrier domain with no `PROT_NONE` holes or external
            // file mappings; `atomic_read_from_ptr` uses aligned relaxed atomics (UB-free).
            unsafe {
                temen_mem::shared_mem::atomic_read_from_ptr(
                    self.window.base(),
                    mapped as usize,
                    offset,
                    out,
                );
            }
            return Ok(());
        }
        let w = self.access_window();
        // SAFETY: `offset + out.len() <= mapped <= reserved`; `try_access` catches unmapped
        // page faults cleanly as `false`.
        let ok = unsafe {
            let mut acc = mem::Access::Copy {
                dst: out.as_mut_ptr(),
                src: self.window.base().add(offset as usize),
                len: out.len(),
            };
            mem::try_access(&w, &mut acc)
        };
        if ok {
            Ok(())
        } else {
            Err(Trap::MemoryFault)
        }
    }

    fn write_bytes(&self, offset: u64, src: &[u8]) -> Result<(), Trap> {
        if src.is_empty() {
            return Ok(());
        }
        let mapped = self.mapped();
        let end = offset
            .checked_add(src.len() as u64)
            .ok_or(Trap::MemoryFault)?;
        if offset < self.null_guard || end > mapped || self.window.base().is_null() {
            return Err(Trap::MemoryFault);
        }
        if self.flat_writable.load(Ordering::Acquire) {
            // SAFETY: `flat_writable` guarantees `[null_guard, mapped)` is a single contiguous
            // RW mapping on a single-carrier domain with no RO segments or dirty-tracking WP.
            unsafe {
                temen_mem::shared_mem::atomic_write_to_ptr(
                    self.window.base(),
                    mapped as usize,
                    offset,
                    src,
                );
            }
            return Ok(());
        }
        let w = self.access_window();
        // SAFETY: `offset + src.len() <= mapped <= reserved`; `try_access` catches RO/unmapped
        // page faults cleanly as `false`.
        let ok = unsafe {
            let mut acc = mem::Access::Copy {
                dst: self.window.base().add(offset as usize),
                src: src.as_ptr(),
                len: src.len(),
            };
            mem::try_access(&w, &mut acc)
        };
        if ok {
            Ok(())
        } else {
            Err(Trap::MemoryFault)
        }
    }

    fn protect(&self, offset: u64, len: u64, prot: PageProt) -> Result<(), Trap> {
        if len == 0 {
            return Ok(());
        }
        let page = self.page_size();
        if !offset.is_multiple_of(page) || !len.is_multiple_of(page) {
            return Err(Trap::MemoryFault);
        }
        let end = offset.checked_add(len).ok_or(Trap::MemoryFault)?;
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let mapped = self.mapped();
        if end > mapped {
            return Err(Trap::MemoryFault);
        }
        let first = (offset / page) as usize;
        let last = (end / page) as usize;
        if prot == PageProt::Rw {
            for pg in first..last {
                if st
                    .backed
                    .get(&(pg as u64))
                    .is_some_and(|bp| !bp.max_writable)
                {
                    return Err(Trap::MemoryFault);
                }
            }
        }
        self.flat_writable.store(false, Ordering::Release);
        if prot == PageProt::None {
            self.flat_readable.store(false, Ordering::Release);
        }
        let hw = match prot {
            PageProt::None => Prot::None,
            PageProt::Ro => Prot::Ro,
            PageProt::Rw => Prot::Rw,
        };
        if prot != PageProt::Rw {
            self.rw_floor.store(u64::MAX, Ordering::Release);
            self.wp_clear_range(first, last);
        }
        if prot == PageProt::None {
            if self.window.unmap_to_none(offset, len).is_err() {
                return Err(Trap::MemoryFault);
            }
        } else if !self.window.protect(offset, len, hw) {
            return Err(Trap::MemoryFault);
        }
        let lim = st.prots.len().min(last);
        if first < lim {
            st.prots.set_range(first as u64, lim as u64, prot);
        }
        for pg in first..last {
            let pg_u64 = pg as u64;
            match prot {
                PageProt::None => {
                    st.backed.remove(&pg_u64);
                }
                PageProt::Ro => {
                    if let Some(bp) = st.backed.get_mut(&pg_u64) {
                        bp.writable = false;
                    }
                }
                PageProt::Rw => {
                    if let Some(bp) = st.backed.get_mut(&pg_u64) {
                        bp.writable = true;
                    }
                }
            }
        }
        if prot == PageProt::Rw {
            self.wp_note_rw_range(&st, first, last, offset, len);
        }
        if first < last {
            self.sync_access_table(first as u64, (last - 1) as u64, prot);
        }
        self.map_version.fetch_add(1, Ordering::AcqRel);
        Ok(())
    }

    fn grow(&self, new_size: u64) -> Result<u64, Trap> {
        let page = self.page_size();
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let old = self.mapped();
        if new_size <= old {
            return Ok(old);
        }
        let rounded = new_size
            .checked_add(page - 1)
            .map(|x| x & !(page - 1))
            .ok_or(Trap::MemoryFault)?;
        if rounded > self.reserved || self.window.base().is_null() {
            return Err(Trap::MemoryFault);
        }
        let commit_off = old
            .checked_add(page - 1)
            .map(|x| x & !(page - 1))
            .ok_or(Trap::MemoryFault)?;
        if rounded > commit_off && !self.window.commit_range(commit_off, rounded - commit_off) {
            return Err(Trap::MemoryFault);
        }
        let old_pages = st.prots.len();
        let target_pages = (rounded / page) as usize;
        if target_pages > old_pages {
            st.prots.resize(target_pages, PageProt::Rw);
            self.wp_note_rw_range(
                &st,
                old_pages,
                target_pages,
                (old_pages as u64) * page,
                ((target_pages - old_pages) as u64) * page,
            );
        }
        self.mapped.store(rounded, Ordering::Release);
        self.map_version.fetch_add(1, Ordering::AcqRel);
        Ok(old)
    }

    fn page_runs(&self) -> Vec<PageRun> {
        let st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        st.prots.page_runs(self.page_size())
    }

    fn page_run_count(&self) -> u64 {
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .prots
            .run_count()
    }

    fn projected_page_run_count(&self, at: u64, len: u64, prot: PageProt) -> u64 {
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .prots
            .projected_run_count(at, len, prot, self.page_size())
    }

    fn futex_key(&self, addr: u64, default_space: MemSpaceId) -> (MemSpaceId, u64) {
        let page = self.page_size();
        let st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let pg = addr / page;
        if let Some(bp) = st.backed.get(&pg) {
            return (bp.backing.mem_space(), bp.region_off + addr % page);
        }
        (default_space, addr)
    }

    fn map_anon(&self, offset: u64, len: u64, prot: PageProt) -> Result<(), i64> {
        self.map_anon_inner(offset, len, prot, false)
    }

    fn map_anon_excl(&self, offset: u64, len: u64, prot: PageProt) -> Result<(), i64> {
        self.map_anon_inner(offset, len, prot, true)
    }

    fn find_free_va(&self, search_lo: u64, search_hi: u64, len: u64, align: u64) -> Option<u64> {
        let page = self.page_size();
        let eff_align = if align == 0 { page } else { align };
        let demand = self.demand_limit.load(Ordering::Acquire);
        let lo = search_lo.max(self.null_guard).max(demand);
        let hi = search_hi.min(self.reserved);
        let st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        st.prots.find_free_va_range(
            |pg_lo, pg_hi| st.backed.range(pg_lo..pg_hi).next().map(|(&pg, _)| pg),
            st.backed.keys().next_back().copied(),
            &st.reservations,
            lo,
            hi,
            len,
            eff_align,
            page,
        )
    }

    fn map_anon_any(
        &self,
        search_lo: u64,
        search_hi: u64,
        len: u64,
        align: u64,
        prot: PageProt,
    ) -> Result<u64, i64> {
        let page = self.page_size();
        if len == 0 {
            return Err(errno::EINVAL);
        }
        let eff_align = if align == 0 { page } else { align };
        if !eff_align.is_power_of_two() || eff_align < page {
            return Err(errno::EINVAL);
        }
        let span_len = len
            .checked_add(page - 1)
            .map(|x| x & !(page - 1))
            .ok_or(errno::EINVAL)?;
        let demand = self.demand_limit.load(Ordering::Acquire);
        let lo = search_lo.max(self.null_guard).max(demand);
        let hi = search_hi.min(self.reserved);
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let addr = st
            .prots
            .find_free_va_range(
                |pg_lo, pg_hi| st.backed.range(pg_lo..pg_hi).next().map(|(&pg, _)| pg),
                st.backed.keys().next_back().copied(),
                &st.reservations,
                lo,
                hi,
                span_len,
                eff_align,
                page,
            )
            .ok_or(errno::ENOMEM)?;
        if prot == PageProt::None {
            va_reservation_insert(&mut st.reservations, addr, span_len, MAX_VA_RESERVATIONS)?;
            self.map_version.fetch_add(1, Ordering::AcqRel);
            return Ok(addr);
        }
        let rounded_end = addr.checked_add(span_len).ok_or(errno::EINVAL)?;
        let first = addr / page;
        let last = rounded_end / page - 1;
        let hw = match prot {
            PageProt::Rw => Prot::Rw,
            PageProt::Ro => Prot::Ro,
            PageProt::None => Prot::None,
        };
        self.disable_flat_access();
        if prot != PageProt::Rw {
            self.wp_clear_range(first as usize, (last + 1) as usize);
        }
        self.window.map_anon_zeroed(addr, span_len, hw)?;
        st.prots.set_range(first, last + 1, prot);
        if prot == PageProt::Rw {
            self.wp_note_rw_range(&st, first as usize, (last + 1) as usize, addr, span_len);
        }
        self.sync_access_table(first, last, prot);
        let old = self.mapped();
        if rounded_end > old {
            self.mapped.store(rounded_end, Ordering::Release);
        }
        self.map_version.fetch_add(1, Ordering::AcqRel);
        Ok(addr)
    }

    fn unmap_range(&self, offset: u64, len: u64) -> Result<(), i64> {
        self.unmap_range_inner(offset, len, true)
    }

    fn unmap_region(&self, offset: u64, len: u64) -> Result<(), i64> {
        self.unmap_range_inner(offset, len, false)
    }

    fn tail_anon_bytes(&self, declared: u64) -> u64 {
        let page = self.page_size();
        let st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let first_tail = declared.div_ceil(page);
        let non_none = st.prots.non_none_pages_from(first_tail);
        if non_none == 0 {
            return 0;
        }
        let backed_non_none = st
            .backed
            .range(first_tail..)
            .filter(|(&pg, _)| st.prots.prot_or_none(pg) != PageProt::None)
            .count() as u64;
        non_none.saturating_sub(backed_non_none) * page
    }

    fn tail_unheld_bytes(&self, declared: u64, offset: u64, len: u64) -> u64 {
        if len == 0 {
            return 0;
        }
        let page = self.page_size();
        let st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let Ok((first, last, _)) =
            validate_kernel_page_range(offset, len, self.reserved, self.null_guard, page)
        else {
            return 0;
        };
        let first_tail = declared.div_ceil(page);
        let start = first.max(first_tail);
        if start > last {
            return 0;
        }
        let mut pages = 0u64;
        for pg in start..=last {
            if st.backed.contains_key(&pg) {
                continue;
            }
            if st.prots.prot_or_none(pg) == PageProt::None {
                pages += 1;
            }
        }
        pages * page
    }

    fn protect_range(&self, offset: u64, len: u64, prot: PageProt) -> Result<(), i64> {
        let page = self.page_size();
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let (first, last, rounded_end) =
            validate_kernel_page_range(offset, len, self.reserved, self.null_guard, page)?;
        let span_len = (last - first + 1) * page;
        if prot == PageProt::Rw {
            for pg in first..=last {
                if st.backed.get(&pg).is_some_and(|bp| !bp.max_writable) {
                    return Err(errno::EACCES);
                }
            }
        }
        self.disable_flat_access();
        if prot == PageProt::None {
            self.wp_clear_range(first as usize, (last + 1) as usize);
            let cur_mapped = self.mapped();
            for pg in first..=last {
                let pg_off = pg * page;
                if st.backed.remove(&pg).is_some() {
                    self.window.unmap_to_none(pg_off, page)?;
                } else if pg_off < cur_mapped && !self.window.protect(pg_off, page, Prot::None) {
                    return Err(errno::ENOMEM);
                }
            }
            let lim = (st.prots.len() as u64).min(last + 1);
            if first < lim {
                st.prots.set_range(first, lim, PageProt::None);
            }
            self.sync_access_table(first, last, PageProt::None);
            self.map_version.fetch_add(1, Ordering::AcqRel);
            return Ok(());
        }
        let hw = match prot {
            PageProt::Rw => Prot::Rw,
            PageProt::Ro => Prot::Ro,
            PageProt::None => Prot::None,
        };
        if prot != PageProt::Rw {
            self.wp_clear_range(first as usize, (last + 1) as usize);
        }
        // Commit any currently-uncommitted (`PageProt::None`) private sub-runs in `[first..=last]`
        // without touching already-committed or backed pages (preserving their bytes and ensuring
        // Windows `VirtualProtect` never skips a `MEM_RESERVE` hole inside a `PROT_NONE` VA
        // reservation below `self.mapped()`).
        let old = self.mapped();
        let mut pg = first;
        while pg <= last {
            let uncommitted =
                st.prots.prot_or_none(pg) == PageProt::None && !st.backed.contains_key(&pg);
            if !uncommitted {
                pg += 1;
                continue;
            }
            let run_start = pg;
            while pg <= last
                && st.prots.prot_or_none(pg) == PageProt::None
                && !st.backed.contains_key(&pg)
            {
                pg += 1;
            }
            if !self
                .window
                .commit_range(run_start * page, (pg - run_start) * page)
            {
                return Err(errno::ENOMEM);
            }
        }
        if !self.window.protect(offset, span_len, hw) {
            return Err(errno::ENOMEM);
        }
        st.prots.set_range(first, last + 1, prot);
        for pg in first..=last {
            if let Some(bp) = st.backed.get_mut(&pg) {
                bp.writable = prot == PageProt::Rw;
            }
        }
        if prot == PageProt::Rw {
            self.wp_note_rw_range(&st, first as usize, (last + 1) as usize, offset, span_len);
        }
        self.sync_access_table(first, last, prot);
        if rounded_end > old {
            self.mapped.store(rounded_end, Ordering::Release);
        }
        self.map_version.fetch_add(1, Ordering::AcqRel);
        Ok(())
    }

    fn map_region(
        &self,
        win_off: u64,
        region_off: u64,
        len: u64,
        writable: bool,
        backing: Arc<dyn SharedBacking>,
    ) -> Result<(), i64> {
        let page = self.page_size();
        let gran = self.region_page_size();
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let (first, last, rounded_end) =
            validate_kernel_page_range(win_off, len, self.reserved, self.null_guard, page)?;
        if !region_off.is_multiple_of(page) {
            return Err(errno::EINVAL);
        }
        if gran > page
            && (!win_off.is_multiple_of(gran)
                || !region_off.is_multiple_of(gran)
                || !len.is_multiple_of(gran))
        {
            return Err(errno::EINVAL);
        }
        match region_off.checked_add(len) {
            Some(end) if end <= backing.len() => {}
            _ => return Err(errno::EINVAL),
        }
        let npages = last - first + 1;
        let span_len = npages * page;
        if writable {
            backing.retain_write_mapping_pages(npages)?;
        }
        // Backed pages are never write-protect tracked; clear + drain before aliasing.
        self.disable_flat_access();
        self.wp_clear_range(first as usize, (last + 1) as usize);
        if let Err(e) = self.window.map_shared(
            win_off,
            span_len,
            region_off,
            writable,
            backing.os_fd(),
            backing.os_section(),
        ) {
            if writable {
                backing.release_write_mapping_pages(npages);
            }
            return Err(e);
        }
        let prot = if writable { PageProt::Rw } else { PageProt::Ro };
        for pg in first..=last {
            let rel = (pg - first) * page;
            st.backed.insert(
                pg,
                KernelBackedPage {
                    backing: Arc::clone(&backing),
                    region_off: region_off + rel,
                    writable,
                    max_writable: writable,
                },
            );
        }
        st.prots.set_range(first, last + 1, prot);
        self.sync_access_table(first, last, prot);
        let old = self.mapped();
        if rounded_end > old {
            self.mapped.store(rounded_end, Ordering::Release);
        }
        self.map_version.fetch_add(1, Ordering::AcqRel);
        Ok(())
    }

    fn map_region_any(
        &self,
        search_lo: u64,
        search_hi: u64,
        region_off: u64,
        len: u64,
        writable: bool,
        repeat: u32,
        backing: Arc<dyn SharedBacking>,
    ) -> Result<u64, i64> {
        const MAX_REPEAT: u32 = 16;
        let page = self.page_size();
        let gran = self.region_page_size().max(page);
        if len == 0 || repeat == 0 || repeat > MAX_REPEAT {
            return Err(errno::EINVAL);
        }
        if !region_off.is_multiple_of(gran) || !len.is_multiple_of(gran) {
            return Err(errno::EINVAL);
        }
        match region_off.checked_add(len) {
            Some(end) if end <= backing.len() => {}
            _ => return Err(errno::EINVAL),
        }
        let total_len = len.checked_mul(u64::from(repeat)).ok_or(errno::EINVAL)?;
        let demand = self.demand_limit.load(Ordering::Acquire);
        let lo = search_lo.max(self.null_guard).max(demand);
        let hi = search_hi.min(self.reserved);
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let addr = st
            .prots
            .find_free_va_range(
                |pg_lo, pg_hi| st.backed.range(pg_lo..pg_hi).next().map(|(&pg, _)| pg),
                st.backed.keys().next_back().copied(),
                &st.reservations,
                lo,
                hi,
                total_len,
                gran,
                page,
            )
            .ok_or(errno::ENOMEM)?;
        let rounded_end = addr.checked_add(total_len).ok_or(errno::EINVAL)?;
        let first = addr / page;
        let last = rounded_end / page - 1;
        let total_npages = last - first + 1;
        if writable {
            backing.retain_write_mapping_pages(total_npages)?;
        }
        self.disable_flat_access();
        self.wp_clear_range(first as usize, (last + 1) as usize);
        for copy in 0..repeat {
            let copy_off = addr + u64::from(copy) * len;
            if let Err(e) = self.window.map_shared(
                copy_off,
                len,
                region_off,
                writable,
                backing.os_fd(),
                backing.os_section(),
            ) {
                if copy > 0 {
                    let _ = self.window.unmap_to_none(addr, u64::from(copy) * len);
                }
                if writable {
                    backing.release_write_mapping_pages(total_npages);
                }
                return Err(e);
            }
        }
        let prot = if writable { PageProt::Rw } else { PageProt::Ro };
        let pages_per_copy = len / page;
        for copy in 0..u64::from(repeat) {
            let copy_first = first + copy * pages_per_copy;
            for rel_pg in 0..pages_per_copy {
                let pg = copy_first + rel_pg;
                st.backed.insert(
                    pg,
                    KernelBackedPage {
                        backing: Arc::clone(&backing),
                        region_off: region_off + rel_pg * page,
                        writable,
                        max_writable: writable,
                    },
                );
            }
        }
        st.prots.set_range(first, last + 1, prot);
        self.sync_access_table(first, last, prot);
        let old = self.mapped();
        if rounded_end > old {
            self.mapped.store(rounded_end, Ordering::Release);
        }
        self.map_version.fetch_add(1, Ordering::AcqRel);
        Ok(addr)
    }

    fn va_reservations(&self) -> Vec<VaReservation> {
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .reservations
            .clone()
    }

    fn restore_va_reservations(&self, res: &[VaReservation]) -> Result<(), i64> {
        if res.len() > MAX_VA_RESERVATIONS {
            return Err(errno::EINVAL);
        }
        let page = self.page_size();
        let mut prev_end = self.null_guard;
        for r in res {
            if r.len == 0
                || !r.start.is_multiple_of(page)
                || !r.len.is_multiple_of(page)
                || r.start < prev_end
            {
                return Err(errno::EINVAL);
            }
            let end = r.start.checked_add(r.len).ok_or(errno::EINVAL)?;
            if end > self.reserved {
                return Err(errno::EINVAL);
            }
            prev_end = end;
        }
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        st.reservations = res.to_vec();
        self.map_version.fetch_add(1, Ordering::AcqRel);
        Ok(())
    }

    fn maps_region(&self, region_id: u64) -> bool {
        let st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        st.backed
            .values()
            .any(|bp| bp.backing.region_id() == region_id)
    }

    fn backed_runs(&self) -> Vec<BackedRun> {
        let page = self.page_size();
        let st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let mut runs: Vec<BackedRun> = Vec::new();
        for (&pg, bp) in &st.backed {
            let win_start = pg * page;
            let rid = bp.backing.region_id();
            if let Some(last) = runs.last_mut() {
                if last.win_start + last.len == win_start
                    && last.region_id == rid
                    && last.region_off + last.len == bp.region_off
                    && last.writable == bp.writable
                {
                    last.len += page;
                    continue;
                }
            }
            runs.push(BackedRun {
                win_start,
                len: page,
                region_id: rid,
                region_off: bp.region_off,
                writable: bp.writable,
            });
        }
        runs
    }

    fn snapshot_prefix(&self, len: usize) -> Option<Vec<u8>> {
        let mut out = vec![0u8; len];
        let mapped = self.mapped().min(len as u64);
        if mapped == 0 || self.window.base().is_null() {
            return Some(out);
        }
        let page = self.page_size();
        let st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        mem::install_guard();
        let w = self.access_window();
        let pages = mapped.div_ceil(page);
        for pg in 0..pages {
            let off = pg * page;
            if off < self.null_guard {
                continue;
            }
            let chunk = ((mapped - off) as usize).min(page as usize);
            let prot = st.prots.prot_or_none(pg);
            let temp_ro = prot == PageProt::None && self.window.protect(off, page, Prot::Ro);
            // SAFETY: `off + chunk <= mapped <= reserved`; `try_access` catches any unmapped page
            // fault cleanly without panicking.
            unsafe {
                let mut acc = mem::Access::Copy {
                    dst: out.as_mut_ptr().add(off as usize),
                    src: self.window.base().add(off as usize),
                    len: chunk,
                };
                let _ = mem::try_access(&w, &mut acc);
            }
            if temp_ro {
                let _ = self.window.protect(off, page, Prot::None);
            }
        }
        Some(out)
    }
}

/// Static data segment copied into a fresh `KernelMemory`.
#[derive(Clone, Debug)]
pub struct KernelInitialData {
    pub offset: u64,
    pub readonly: bool,
    pub bytes: Vec<u8>,
}

/// Compilation error for `kernel_engine`.
#[derive(Clone, Debug)]
pub enum KernelCompileError {
    Unsupported(&'static str),
    InvalidTypeRef(u32),
    Backend(String),
    Rejected(String),
}

impl std::fmt::Display for KernelCompileError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            KernelCompileError::Unsupported(op) => {
                write!(f, "unsupported op in kernel_engine: {op}")
            }
            KernelCompileError::InvalidTypeRef(t) => write!(f, "invalid type index {t}"),
            KernelCompileError::Backend(msg) => write!(f, "cranelift backend error: {msg}"),
            KernelCompileError::Rejected(msg) => write!(f, "validator rejected code: {msg}"),
        }
    }
}

impl std::error::Error for KernelCompileError {}

/// Stage 4 compile-once PIC shared-library metadata attached to [`CompiledKernelModule`] (`#3192`).
pub struct KernelPicMeta {
    /// Deterministic GOT layout matching the compiled machine code.
    pub layout: temen_ir::PicLayout,
    /// Per-`layout.call_syms[i]` `CallConv::Tail` fallback thunks invoking `krt_cap_call` when a
    /// `CallSym` binds to a retained capability import rather than another library's function.
    /// When `lazy_active` is enabled (`#3478`), slots start null and are compiled on demand by
    /// [`CompiledKernelModule::ensure_cap_thunk_compiled`] only when linked as `CapThunk`.
    pub call_sym_cap_thunks: Vec<AtomicPtr<u8>>,
    /// LinkUnit function exports (`name -> local func_idx`).
    pub unit_exports: Vec<(String, u32)>,
    /// LinkUnit data exports (`name`, `offset`, `tls`).
    pub data_exports: Vec<temen_ir::DataExport>,
    /// Un-relocated initial data segments (copied & relocated per domain).
    pub raw_data: Vec<temen_ir::Data>,
    /// Un-relocated initial thread-local template segments.
    pub raw_tls: Vec<temen_ir::Data>,
    /// Data-pointer relocations applied per domain.
    pub data_ptrs: Vec<temen_ir::DataPtr>,
    /// Named data-funcref relocations applied per domain.
    pub data_funcrefs: Vec<temen_ir::DataFuncref>,
    /// Pre-baked unit-local funcref slots shifted by `fbase` per domain.
    pub data_funcref_slots: Vec<u64>,
    /// Byte span of `raw_data` (`temen_ir::unit_data_span`).
    pub data_span: u64,
    /// Byte span of `raw_tls` (`temen_ir::tls_span`).
    pub tls_span: u64,
    /// Entry function (`funcs[0]`) parameter types for `Jit.invoke` validation.
    pub entry_params: Box<[temen_ir::ValType]>,
    /// Entry function (`funcs[0]`) result types for `Jit.invoke` validation.
    pub entry_results: Box<[temen_ir::ValType]>,
    /// Pre-scanned [`temen_ir::pic_flag`] summary bits (`#3273`).
    pub unit_flags: u8,
    /// Canonical 32-byte `link_unit_digest` populated by `temen-runtime::compile_library_cranelift`
    /// (`#3345`).
    pub unit_digest: [u8; 32],
    /// Canonical encoded `LinkUnit` IR bytes shared via `Arc<[u8]>` so `Jit.link_library` units
    /// can materialize runnable `TAG_JIT` IR on freeze (`#3345`).
    pub raw_unit_ir: std::sync::Arc<[u8]>,
}

// SAFETY: `call_sym_cap_thunks` point into immutable finalized JIT memory owned by the enclosing
// `CompiledKernelModule::_jit`.
unsafe impl Send for KernelPicMeta {}
unsafe impl Sync for KernelPicMeta {}

/// Stable `(tramp, callee)` pair pinned inside [`CompiledKernelModule`] so
/// `BridgeCapOutcome::InvokeUnit` passes both the shared signature trampoline and the unit's
/// `funcs[0]` entry code pointer through a single opaque `usize` handle (`#3415`).
#[repr(C)]
struct UnitInvokeTarget {
    tramp: *const u8,
    callee: *const u8,
}

// SAFETY: pointers target immutable finalized JIT code owned by `CompiledKernelModule::_jit`.
unsafe impl Send for UnitInvokeTarget {}
unsafe impl Sync for UnitInvokeTarget {}

enum LazyFuncSource {
    /// Full decoded AST (`compile_kernel_module_with_opts`).
    Ast(Arc<IrModule>),
    /// Zero-AST wire-backed source (`#3416`): `stub_module` holds module metadata and empty-block
    /// `Func` shells (signatures only); each called function body is decoded on demand from
    /// `&wire[lo..hi]` and dropped immediately after Cranelift lowering.
    Wire {
        wire: Arc<[u8]>,
        body_spans: Vec<(usize, usize)>,
        sym_blob_span: (usize, usize),
        sym_ends: Vec<u32>,
        object: bool,
        stub_module: Arc<IrModule>,
    },
}

impl LazyFuncSource {
    fn module(&self) -> &IrModule {
        match self {
            LazyFuncSource::Ast(m) => m,
            LazyFuncSource::Wire { stub_module, .. } => stub_module,
        }
    }

    fn with_func<R>(
        &self,
        idx: usize,
        run: impl FnOnce(&IrModule, &Func) -> Result<R, KernelCompileError>,
    ) -> Result<R, KernelCompileError> {
        match self {
            LazyFuncSource::Ast(m) => {
                let f = m.funcs.get(idx).ok_or_else(|| {
                    KernelCompileError::Backend("func index out of bounds".into())
                })?;
                run(m, f)
            }
            LazyFuncSource::Wire {
                wire,
                body_spans,
                sym_blob_span: (sym_lo, sym_hi),
                sym_ends,
                object,
                stub_module,
            } => {
                let &(lo, hi) = body_spans
                    .get(idx)
                    .ok_or_else(|| KernelCompileError::Backend("func span out of bounds".into()))?;
                let stub = stub_module
                    .funcs
                    .get(idx)
                    .ok_or_else(|| KernelCompileError::Backend("func stub out of bounds".into()))?;
                let syms = temen_encode::SymTableRef::from_parts(&wire[*sym_lo..*sym_hi], sym_ends);
                let decoded = temen_encode::decode_func_body(
                    &wire[lo..hi],
                    &stub.params,
                    &stub.results,
                    |callee| {
                        stub_module
                            .funcs
                            .get(callee as usize)
                            .map(|f| f.results.len())
                    },
                    &stub_module.imports,
                    &stub_module.types,
                    *object,
                    syms,
                )
                .map_err(|e| KernelCompileError::Backend(format!("wire func decode: {e:?}")))?;
                run(stub_module, &decoded)
            }
        }
    }
}

/// High bit set on [`CompiledKernelModule::func_tramp_sig`] entries whose signature includes
/// `ValType::V128` (rejected by scalar `run_entry`, accepted by `run_entry_raw_slots`).
const V128_TRAMP_FLAG: u32 = 1u32 << 31;

/// Canonical C-ABI entry-trampoline signature key (`#2825`).
///
/// Maps ABI-identical IR types (`Cap -> I32`, `Ref -> I64`) and collapses all multi-result `sret`
/// signatures (`results.len() > MAX_REG_RESULTS`, where the trampoline only forwards `res_ptr`
/// as `sret` and receives `fuel_rem`) into a single `reg_results: None` class.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct TrampSigKey {
    params: Vec<ValType>,
    /// `None` when `uses_sret(results)` is true; `Some(canonical_results)` for register returns.
    reg_results: Option<Vec<ValType>>,
}

#[inline]
fn canonical_tramp_ty(t: ValType) -> ValType {
    match t {
        ValType::Cap => ValType::I32,
        ValType::Ref => ValType::I64,
        other => other,
    }
}

impl TrampSigKey {
    fn fill_from(&mut self, params: &[ValType], results: &[ValType]) {
        self.params.clear();
        self.params
            .extend(params.iter().copied().map(canonical_tramp_ty));
        if uses_sret(results) {
            self.reg_results = None;
        } else {
            let dst = self.reg_results.get_or_insert_with(Vec::new);
            dst.clear();
            dst.extend(results.iter().copied().map(canonical_tramp_ty));
        }
    }
}

struct LazyCompileInner {
    jit: crate::code_ranges::NewModule,
    compiled_count: usize,
    compiled_tramps: usize,
    disk_replays: usize,
    code_bytes: usize,
    cached: Option<crate::code_dir::EmittedCode>,
    dirty: bool,
    ctx: cranelift_codegen::Context,
    fb_ctx: FunctionBuilderContext,
}

/// On-demand per-function and per-signature-trampoline Cranelift compilation state for lazy
/// [`CompiledKernelModule`]s (D76 / `#3411`, zero-AST wire-backed `#3416`, lazy `CodeDir` +
/// Stage 4 PIC `#3458`, lazy entry trampolines `#2825`). Only locked on a function or trampoline's
/// first-ever invocation; steady-state calls read `own_records[idx].code_ptr` and
/// `sig_trampolines[si]` lock-free with `Acquire`.
struct LazyCompileState {
    inner: Mutex<LazyCompileInner>,
    source: LazyFuncSource,
    func_ids: Vec<FuncId>,
    sig_tramp_ids: Vec<FuncId>,
    sig_tramp_keys: Vec<TrampSigKey>,
    tramp_sig: Signature,
    pic_cap_thunk_ids: Vec<FuncId>,
    host: HostThunks,
    bound_mode: BoundMode,
    baked_reserved: u64,
    min_reserved: u64,
    demand_pages: u64,
    freezable: bool,
    has_pic_callees: bool,
    table_len: u64,
    contracts: Vec<Option<crate::validate::Contract>>,
    type_contracts: KernelTypeContracts,
    window: Option<crate::validate::WindowLayout>,
    pic: Option<PicLowerInfo>,
    pic_call_sigs: Vec<u32>,
    kept_slot: Option<(crate::CodeDir, [u8; 32])>,
}

impl LazyCompileState {
    fn flush_code_dir(&self) {
        let Some((dir, key)) = self.kept_slot.as_ref() else {
            return;
        };
        let snapshot = {
            let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            if !inner.dirty {
                return;
            }
            inner.dirty = false;
            inner.cached.clone()
        };
        let Some(mut merged) = snapshot else {
            return;
        };
        if let Some(existing) = dir.load(key) {
            merged.merge_from(&existing);
        }
        dir.keep(key, &merged);
    }
}

impl Drop for LazyCompileState {
    fn drop(&mut self) {
        self.flush_code_dir();
    }
}

// SAFETY: `LazyCompileInner::jit` is protected by `inner: Mutex<_>`, and all remaining fields
// are immutable compile metadata shared across threads.
unsafe impl Send for LazyCompileState {}
unsafe impl Sync for LazyCompileState {}

enum ModuleJit {
    Eager(#[allow(dead_code)] Box<crate::code_ranges::NewModule>),
    Lazy(Box<LazyCompileState>),
}

/// Immutable finalized Cranelift native code artifact for `Engine::Cranelift`.
pub struct CompiledKernelModule {
    _jit: ModuleJit,
    /// Immutable dispatch records for this module's own functions (`0..m.funcs.len()`).
    pub own_records: Box<[KernelFnRecord]>,
    /// Default immutable 8-byte atomic slot table (used when no per-domain `KernelFnTable` is
    /// installed, zero allocation on the common path).
    default_slots: Box<[AtomicPtr<KernelFnRecord>]>,
    pub fn_table_mask: u64,
    /// Signature-deduplicated C-ABI entry trampolines (`0..sig_count`), indexed by
    /// `func_tramp_sig[func_idx] & !V128_TRAMP_FLAG`. Eager modules pre-populate all slots; lazy
    /// modules leave uncalled signatures null and compile them on demand (`#2825`).
    sig_trampolines: Box<[AtomicPtr<u8>]>,
    /// Per-function index into [`Self::sig_trampolines`], with [`V128_TRAMP_FLAG`] set for
    /// functions whose signature contains `ValType::V128`.
    func_tramp_sig: Box<[u32]>,
    /// Stable `(tramp, callee)` target for `funcs[0]` (`BridgeCapOutcome::InvokeUnit`, `#3415`),
    /// pre-populated for eager modules and lazily initialized if requested on a lazy module.
    entry_target: std::sync::OnceLock<Option<Box<UnitInvokeTarget>>>,
    /// Packed `i64` slot counts `(param_i64_slots, result_i64_slots)` for `v128`-signature
    /// functions, used by [`Self::run_entry_raw_slots`] (`#3346`). Scalar-only functions leave
    /// this map empty.
    v128_slot_counts: std::collections::HashMap<u32, (u16, u16)>,
    pub func_arities: Vec<(u16, u8)>,
    pub memory_size_log2: Option<u8>,
    /// Guaranteed minimum runtime window reservation (`1 << size_log2` for non-PIC base modules,
    /// `0` for PIC libraries and guest-JIT units). Enforced fail-closed on every entry (#3285).
    pub min_reserved: u64,
    pub initial_data: Vec<KernelInitialData>,
    pub exports: Vec<(String, u32)>,
    pub types: Vec<TypeEntry>,
    pub imports: Vec<Import>,
    pub impl_exports: Vec<ImplExport>,
    pub bound_mode: BoundMode,
    /// Machine-code source ranges for DWARF/GDB registration (`#3203`), empty without `-g`.
    src_ranges: Vec<crate::SrcRange>,
    src_files: Vec<String>,
    func_names: std::collections::HashMap<u32, String>,
    debug_types: Vec<temen_ir::TypeDef>,
    var_locs: Vec<crate::VarMachineInfo>,
    /// True if the module's child entry function satisfies `temen_ir::child_entry_ok`.
    pub child_entry_ok: bool,
    /// True if this compiled artifact carries §2.2 inline demand-page access-table checks.
    pub demand_paged: bool,
    /// True if this compiled artifact emitted cold-path `TRAP_FREEZE` `FrameSnap` capture stubs.
    pub freezable: bool,
    /// Original verified IR module for base modules (`unit_id == 0`) so a §14 demand-paged spawn
    /// can lazily compile its `demand_paged = true` variant without re-plumbing every embedder.
    pub source_module: Option<Arc<IrModule>>,
    /// True if this artifact's guest functions were replayed from an on-disk [`crate::CodeDir`]
    /// rather than compiled via Cranelift.
    pub replayed_from_disk: bool,
    /// Total emitted machine-code bytes (guest functions + trampolines) owned by this module.
    pub code_bytes: usize,
    /// Tight `[lo, hi)` virtual address span covering all finalized executable code (guest
    /// functions, trampolines, and PIC cap thunks) in this module — bounded to actual emitted
    /// code rather than the full 256 MiB arena reservation so conservative stack pinning
    /// (`#3325`) cannot false-positive on unrelated 4 GiB-aligned stack words.
    pub emitted_code_range: (usize, usize),
    /// Stage 4 PIC shared-library metadata (`Some` iff compiled via [`compile_kernel_library`]).
    pub pic_meta: Option<Box<KernelPicMeta>>,
}

// SAFETY: `JITModule`'s finalized code pages are immutable and executable from any OS thread;
// `default_slots` only point to `own_records` (pinned inside the `Box` for `self`'s lifetime) or
// `&KERNEL_PADDING_RECORD`.
unsafe impl Send for CompiledKernelModule {}
unsafe impl Sync for CompiledKernelModule {}

impl CompiledKernelModule {
    /// Total emitted machine-code bytes (guest functions + trampolines) owned by this module.
    pub fn code_bytes(&self) -> usize {
        match &self._jit {
            ModuleJit::Eager(_) => self.code_bytes,
            ModuleJit::Lazy(state) => self.code_bytes.saturating_add(
                state
                    .inner
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .code_bytes,
            ),
        }
    }

    /// Virtual address space / commit size of this module's underlying Cranelift JIT code arena
    /// (`#3006`), charged against the owning domain's `BudgetTree::mem` and `HostMemCaps`.
    pub fn code_arena_bytes(&self) -> u64 {
        let (lo, hi) = match &self._jit {
            ModuleJit::Eager(jit) => jit.range(),
            ModuleJit::Lazy(state) => state
                .inner
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .jit
                .range(),
        };
        hi.saturating_sub(lo) as u64
    }

    /// True if this module compiles guest functions lazily on first call (D76 / `#3411`).
    pub fn is_lazy(&self) -> bool {
        matches!(self._jit, ModuleJit::Lazy(_))
    }

    /// Number of guest functions compiled by Cranelift so far (`own_records.len()` for eager
    /// modules).
    pub fn lazy_compiled_count(&self) -> usize {
        match &self._jit {
            ModuleJit::Eager(_) => self.own_records.len(),
            ModuleJit::Lazy(state) => {
                state
                    .inner
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .compiled_count
            }
        }
    }

    /// Number of canonical C-ABI signature entry trampolines compiled by Cranelift so far
    /// (`sig_trampolines.len()` for eager modules, `#2825`).
    pub fn lazy_compiled_tramp_count(&self) -> usize {
        match &self._jit {
            ModuleJit::Eager(_) => self.sig_trampolines.len(),
            ModuleJit::Lazy(state) => {
                state
                    .inner
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .compiled_tramps
            }
        }
    }

    /// Number of distinct canonical C-ABI signature entry trampolines declared for this module.
    pub fn sig_trampoline_count(&self) -> usize {
        self.sig_trampolines.len()
    }

    /// Number of guest functions validated and replayed on demand from an on-disk [`crate::CodeDir`]
    /// (`#3458`).
    pub fn lazy_disk_replays(&self) -> usize {
        match &self._jit {
            ModuleJit::Eager(_) => 0,
            ModuleJit::Lazy(state) => {
                state
                    .inner
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .disk_replays
            }
        }
    }

    /// Flush any newly lazily compiled guest functions and trampolines to this module's on-disk
    /// [`crate::CodeDir`] (`#3458`, `#2825`). Also called automatically on drop; explicit callers
    /// (e.g. process-global caches held in a `OnceLock`) invoke this before exit. No-op when clean
    /// or eager.
    pub fn flush_code_dir(&self) {
        if let ModuleJit::Lazy(ref state) = self._jit {
            state.flush_code_dir();
        }
    }

    /// Ensure guest function `idx` has finalized native code, replaying from `CodeDir` or
    /// compiling and validating it on demand for lazy modules (D76 / `#3411`, `#3458`). Lock-free
    /// on the steady-state hit path.
    pub fn ensure_func_compiled(&self, idx: usize) -> Result<*const u8, Trap> {
        let Some(rec) = self.own_records.get(idx) else {
            return Err(Trap::IndirectCallType);
        };
        let ptr = rec.load_code();
        if !ptr.is_null() {
            return Ok(ptr);
        }
        let ModuleJit::Lazy(ref state) = self._jit else {
            return Err(Trap::IndirectCallType);
        };
        let compile_on_current_stack = || -> Result<usize, Trap> {
            let mut inner = state.inner.lock().unwrap_or_else(|e| e.into_inner());
            let ptr = rec.load_code();
            if !ptr.is_null() {
                return Ok(ptr as usize);
            }
            let guest = crate::validate::Guest {
                abi: crate::validate::Abi::Kernel {
                    dynamic_window: state.bound_mode == BoundMode::DynamicVmCtx,
                },
                window: state.window,
                table: state.table_len,
                types: &state.type_contracts.contracts,
                own: &state.type_contracts.own,
                type_hashes: &state.type_contracts.hashes,
                got: state.pic.as_ref().map(|pi| crate::validate::GotLayout {
                    total_bytes: pi.layout.total_bytes(),
                    call_start: pi.layout.call_syms_byte_start(),
                    call_sigs: &state.pic_call_sigs,
                }),
            };
            let callee = |id: u32| state.contracts.get(id as usize).copied().flatten();

            let checked = {
                let LazyCompileInner {
                    jit, ctx, fb_ctx, ..
                } = &mut *inner;
                let decls = jit.declarations();
                let isa = jit.isa();
                state
                    .source
                    .with_func(idx, |m, f| {
                        compile_one_guest_func(
                            m,
                            idx,
                            f,
                            &state.func_ids,
                            &state.host,
                            state.bound_mode,
                            state.baked_reserved,
                            state.min_reserved,
                            state.demand_pages,
                            0,
                            None,
                            state.pic.as_ref(),
                            None,
                            None,
                            state.freezable,
                            true,
                            state.has_pic_callees,
                            &guest,
                            &callee,
                            ctx,
                            fb_ctx,
                            decls,
                            isa,
                            None,
                        )
                    })
                    .map_err(|_| Trap::IndirectCallType)?
            };
            let code_len = checked.bytes().len();
            {
                let LazyCompileInner {
                    jit, cached, dirty, ..
                } = &mut *inner;
                if let Some(emitted) = cached.as_mut() {
                    if emitted.set_func(
                        idx,
                        jit,
                        &state.func_ids,
                        checked.align(),
                        checked.bytes(),
                        checked.relocs(),
                        checked.witness(),
                    ) {
                        *dirty = true;
                    }
                }
            }
            crate::validate::define_checked(&mut inner.jit, state.func_ids[idx], &checked)
                .map_err(|_| Trap::IndirectCallType)?;
            inner
                .jit
                .finalize_definitions()
                .map_err(|_| Trap::IndirectCallType)?;
            let ptr = inner.jit.get_finalized_function(state.func_ids[idx]);
            inner.compiled_count += 1;
            inner.code_bytes = inner.code_bytes.saturating_add(code_len);
            rec.store_code(ptr);
            Ok(ptr as usize)
        };
        // Avoid running Cranelift inside a 256 KiB `KernelFiber` stack (where debug builds can
        // exceed 256 KiB): hop onto a full OS stack only on the cold first-call miss.
        #[cfg(all(fiber_rt, not(loom)))]
        if in_kernel_fiber() {
            return std::thread::scope(|s| {
                s.spawn(compile_on_current_stack)
                    .join()
                    .unwrap_or(Err(Trap::IndirectCallType))
            })
            .map(|a| a as *const u8);
        }
        compile_on_current_stack().map(|a| a as *const u8)
    }

    /// Ensure the C-ABI entry trampoline for guest function `idx` is compiled and validated,
    /// compiling it on demand for lazy modules (`#2825`). Lock-free on the steady-state hit path.
    ///
    /// Rejects `v128`-signature functions when `allow_v128` is `false` (preserving scalar
    /// `run_entry` behavior while allowing `run_entry_raw_slots`).
    pub fn ensure_trampoline_compiled(
        &self,
        idx: usize,
        allow_v128: bool,
    ) -> Result<*const u8, Trap> {
        let Some(&tagged) = self.func_tramp_sig.get(idx) else {
            return Err(Trap::IndirectCallType);
        };
        if !allow_v128 && (tagged & V128_TRAMP_FLAG) != 0 {
            return Err(Trap::IndirectCallType);
        }
        let si = (tagged & !V128_TRAMP_FLAG) as usize;
        let Some(slot) = self.sig_trampolines.get(si) else {
            return Err(Trap::IndirectCallType);
        };
        let ptr = slot.load(Ordering::Acquire);
        if !ptr.is_null() {
            return Ok(ptr as *const u8);
        }
        let ModuleJit::Lazy(ref state) = self._jit else {
            return Err(Trap::IndirectCallType);
        };
        let compile_on_current_stack = || -> Result<usize, Trap> {
            let mut inner = state.inner.lock().unwrap_or_else(|e| e.into_inner());
            let ptr = slot.load(Ordering::Acquire);
            if !ptr.is_null() {
                return Ok(ptr as usize);
            }
            let Some(&tid) = state.sig_tramp_ids.get(si) else {
                return Err(Trap::IndirectCallType);
            };
            let Some(key) = state.sig_tramp_keys.get(si) else {
                return Err(Trap::IndirectCallType);
            };
            let callee = |id: u32| state.contracts.get(id as usize).copied().flatten();
            let checked = {
                let LazyCompileInner {
                    jit, ctx, fb_ctx, ..
                } = &mut *inner;
                compile_one_tramp(tid, key, &state.tramp_sig, &callee, ctx, fb_ctx, jit.isa())
                    .map_err(|_| Trap::IndirectCallType)?
            };
            let code_len = checked.bytes().len();
            {
                let LazyCompileInner {
                    jit, cached, dirty, ..
                } = &mut *inner;
                if let Some(emitted) = cached.as_mut() {
                    if emitted.set_tramp(
                        si,
                        jit,
                        &state.func_ids,
                        checked.align(),
                        checked.bytes(),
                        checked.relocs(),
                    ) {
                        *dirty = true;
                    }
                }
            }
            crate::validate::define_checked(&mut inner.jit, tid, &checked)
                .map_err(|_| Trap::IndirectCallType)?;
            inner
                .jit
                .finalize_definitions()
                .map_err(|_| Trap::IndirectCallType)?;
            let ptr = inner.jit.get_finalized_function(tid);
            inner.compiled_tramps += 1;
            inner.code_bytes = inner.code_bytes.saturating_add(code_len);
            slot.store(ptr as *mut u8, Ordering::Release);
            Ok(ptr as usize)
        };
        #[cfg(all(fiber_rt, not(loom)))]
        if in_kernel_fiber() {
            return std::thread::scope(|s| {
                s.spawn(compile_on_current_stack)
                    .join()
                    .unwrap_or(Err(Trap::IndirectCallType))
            })
            .map(|a| a as *const u8);
        }
        compile_on_current_stack().map(|a| a as *const u8)
    }

    /// Return the finalized code pointer for Stage 4 PIC capability fallback thunk `ci`,
    /// compiling and validating it on demand when this module is lazy (`#3478`).
    pub fn ensure_cap_thunk_compiled(&self, ci: usize) -> Result<*const u8, Trap> {
        let Some(pic_meta) = self.pic_meta.as_deref() else {
            return Err(Trap::IndirectCallType);
        };
        let Some(slot) = pic_meta.call_sym_cap_thunks.get(ci) else {
            return Err(Trap::IndirectCallType);
        };
        let ptr = slot.load(Ordering::Acquire);
        if !ptr.is_null() {
            return Ok(ptr as *const u8);
        }
        let ModuleJit::Lazy(ref state) = self._jit else {
            return Err(Trap::IndirectCallType);
        };
        let mut inner = state.inner.lock().unwrap_or_else(|e| e.into_inner());
        let ptr = slot.load(Ordering::Acquire);
        if !ptr.is_null() {
            return Ok(ptr as *const u8);
        }
        let Some(ref pi) = state.pic else {
            return Err(Trap::IndirectCallType);
        };
        let Some(&imp_idx) = pi.layout.call_syms.get(ci) else {
            return Err(Trap::IndirectCallType);
        };
        let Some(&thunk_id) = state.pic_cap_thunk_ids.get(ci) else {
            return Err(Trap::IndirectCallType);
        };
        let guest = crate::validate::Guest {
            abi: crate::validate::Abi::Kernel {
                dynamic_window: state.bound_mode == BoundMode::DynamicVmCtx,
            },
            window: state.window,
            table: state.table_len,
            types: &state.type_contracts.contracts,
            own: &state.type_contracts.own,
            type_hashes: &state.type_contracts.hashes,
            got: Some(crate::validate::GotLayout {
                total_bytes: pi.layout.total_bytes(),
                call_start: pi.layout.call_syms_byte_start(),
                call_sigs: &state.pic_call_sigs,
            }),
        };
        let callee = |id: u32| state.contracts.get(id as usize).copied().flatten();
        let checked = {
            let LazyCompileInner { jit, fb_ctx, .. } = &mut *inner;
            compile_one_pic_cap_thunk(
                jit,
                state.source.module(),
                pi,
                imp_idx,
                thunk_id,
                &state.host,
                &guest,
                &callee,
                fb_ctx,
            )
            .map_err(|_| Trap::IndirectCallType)?
        };
        let code_len = checked.bytes().len();
        crate::validate::define_checked(&mut inner.jit, thunk_id, &checked)
            .map_err(|_| Trap::IndirectCallType)?;
        inner
            .jit
            .finalize_definitions()
            .map_err(|_| Trap::IndirectCallType)?;
        let ptr = inner.jit.get_finalized_function(thunk_id);
        inner.code_bytes = inner.code_bytes.saturating_add(code_len);
        slot.store(ptr as *mut u8, Ordering::Release);
        Ok(ptr)
    }

    /// Tight `[lo, hi)` virtual address span covering all finalized executable code in this module.
    pub fn code_range(&self) -> (usize, usize) {
        self.emitted_code_range
    }
    /// Source-location ranges collected when compiled with `DebugInfo`.
    pub fn src_ranges(&self) -> &[crate::SrcRange] {
        &self.src_ranges
    }
    /// Per-source-variable machine-location lists resolved from Cranelift's `value_labels_ranges`.
    pub fn var_locations(&self) -> &[crate::VarMachineInfo] {
        &self.var_locs
    }
    /// Whether this artifact's guest functions were replayed from an on-disk `CodeDir`.
    pub fn replayed_from_code_dir(&self) -> bool {
        self.replayed_from_disk
    }

    fn func_extents(&self) -> Vec<(u32, u64, u64)> {
        let mut per_fn: std::collections::BTreeMap<u32, (u64, u64)> =
            std::collections::BTreeMap::new();
        for r in &self.src_ranges {
            let e = per_fn.entry(r.func).or_insert((r.lo, r.hi));
            e.0 = e.0.min(r.lo);
            e.1 = e.1.max(r.hi);
        }
        let mut funcs: Vec<(u32, u64, u64)> = per_fn
            .into_iter()
            .map(|(f, (lo, hi))| (f, lo, hi))
            .collect();
        funcs.sort_by_key(|&(_, lo, _)| lo);
        funcs
    }

    /// Synthesized DWARF `.debug_line` section. Empty without `-g`.
    pub fn debug_line_section(&self) -> Vec<u8> {
        if self.src_ranges.is_empty() {
            return Vec::new();
        }
        crate::dwarf::debug_line(&self.src_ranges, &self.src_files)
    }

    fn synth_debug_info(&self) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
        if self.src_ranges.is_empty() {
            return (Vec::new(), Vec::new(), Vec::new());
        }
        crate::dwarf::debug_info(
            &self.func_extents(),
            &self.debug_types,
            &self.var_locs,
            &self.func_names,
        )
    }

    /// Synthesized DWARF `(.debug_info, .debug_abbrev)`. Empty without `-g`.
    pub fn debug_info_sections(&self) -> (Vec<u8>, Vec<u8>) {
        let (info, abbrev, _) = self.synth_debug_info();
        (info, abbrev)
    }

    /// Synthesized DWARF `.debug_loc` location lists. Empty without `-g`.
    pub fn debug_loc_section(&self) -> Vec<u8> {
        self.synth_debug_info().2
    }

    /// Synthesized DWARF `.debug_frame` CFI section. Empty without `-g`.
    pub fn debug_frame_section(&self) -> Vec<u8> {
        if self.src_ranges.is_empty() {
            return Vec::new();
        }
        crate::dwarf::debug_frame(&self.func_extents())
    }

    /// Synthesize an in-memory ELF64 object containing `.text` (NOBITS at live JIT code address),
    /// `.debug_info`, `.debug_abbrev`, `.debug_line`, `.debug_frame`, and `.symtab` for GDB/LLDB
    /// JIT registration (`#3203`). Empty when the module was compiled without `DebugInfo`.
    pub fn elf_object(&self) -> Vec<u8> {
        if self.src_ranges.is_empty() {
            return Vec::new();
        }
        let funcs = self.func_extents();
        let code_base = funcs.iter().map(|f| f.1).min().unwrap_or(0);
        let code_end = funcs.iter().map(|f| f.2).max().unwrap_or(0);
        let (info, abbrev, loc) =
            crate::dwarf::debug_info(&funcs, &self.debug_types, &self.var_locs, &self.func_names);
        let line = crate::dwarf::debug_line(&self.src_ranges, &self.src_files);
        let frame = crate::dwarf::debug_frame(&funcs);
        crate::gdb::build_elf(
            code_base,
            code_end.saturating_sub(code_base),
            &funcs,
            &self.func_names,
            &info,
            &abbrev,
            &line,
            &loc,
            &frame,
        )
    }

    /// Register this module's JIT code + DWARF with gdb/lldb via the GDB JIT interface (`#3203`).
    /// The returned [`crate::gdb::GdbRegistration`] unregisters cleanly on drop. Returns `None`
    /// when the module carries no debug locations.
    pub fn register_with_gdb(&self) -> Option<crate::gdb::GdbRegistration> {
        let elf = self.elf_object();
        if elf.is_empty() {
            return None;
        }
        Some(crate::gdb::GdbRegistration::register(elf))
    }

    /// Check whether `func_idx` exists and return its canonical structural [`TypeId`].
    #[inline]
    pub fn func_type_id(&self, func_idx: u32) -> Option<TypeId> {
        self.own_records
            .get(func_idx as usize)
            .map(|r| TypeId(r.type_id))
    }

    /// Number of parameters declared by `func_idx`.
    #[inline]
    pub fn func_num_params(&self, func_idx: u32) -> Option<usize> {
        self.func_arities
            .get(func_idx as usize)
            .map(|&(p, _)| p as usize)
    }

    /// `(nparams, nresults)` of `funcs[0]` (entry function of a §22 guest-JIT unit).
    #[inline]
    pub fn entry_arity(&self) -> Option<(u16, u8)> {
        self.func_arities.first().copied()
    }

    /// Symbolize one machine PC into a source frame using this module's sorted `src_ranges`.
    pub fn symbolize(&self, pc: usize) -> Option<crate::JitFrameLoc> {
        let pc = pc as u64;
        let i = self.src_ranges.partition_point(|r| r.lo <= pc);
        let r = self.src_ranges[..i].last().filter(|r| pc < r.hi)?;
        Some(crate::JitFrameLoc {
            func: r.func,
            func_name: self.func_names.get(&r.func).cloned(),
            file: self
                .src_files
                .get(r.file as usize)
                .cloned()
                .unwrap_or_default(),
            line: r.line,
            col: r.col,
        })
    }

    /// Symbolize a captured hardware or explicit trap `(pc, rets)` into a source backtrace.
    pub fn trap_backtrace(&self, pc: usize, rets: &[usize]) -> Vec<crate::JitFrameLoc> {
        if self.src_ranges.is_empty() {
            return Vec::new();
        }
        crate::symbolize_capture(pc, rets, |a| self.symbolize(a))
    }

    /// Opaque entry-target handle for `funcs[0]` (`0` if absent or non-scalar), for Decision 31
    /// (`BridgeCapOutcome::InvokeUnit`) without requiring `unsafe` in `temen-runtime`.
    #[inline]
    pub fn entry_trampoline_addr(&self) -> usize {
        self.entry_target
            .get_or_init(|| {
                let tramp = self.ensure_trampoline_compiled(0, false).ok()?;
                let callee = self.ensure_func_compiled(0).ok()?;
                Some(Box::new(UnitInvokeTarget { tramp, callee }))
            })
            .as_deref()
            .map_or(0, |t| (t as *const UnitInvokeTarget) as usize)
    }

    /// Execute `func_idx(args)` under the OS hardware guard (`SIGSEGV`/VEH) on the calling
    /// Carrier thread. Safe entry point for `temen-runtime` (`#![forbid(unsafe_code)]`).
    #[allow(clippy::too_many_arguments)]
    pub fn run_entry(
        &self,
        func_idx: u32,
        args: &[i64],
        memory: &KernelMemory,
        domain_poll: &AtomicU64,
        fuel: &mut FuelCell,
        carrier_tls: &mut i64,
        bridge: Arc<dyn KernelBridge>,
    ) -> Result<Vec<i64>, Trap> {
        match self.run_entry_with_table(
            func_idx,
            args,
            memory,
            domain_poll,
            fuel,
            carrier_tls,
            None,
            KernelGotHandle::NULL,
            bridge,
        ) {
            KernelRunOutcome::Returned(v) => Ok(v),
            KernelRunOutcome::Trapped(t) => Err(t),
            KernelRunOutcome::HostUnwind | KernelRunOutcome::Frozen(_) => Err(Trap::Killed),
        }
    }

    /// Execute `func_idx(args)` under hardware guard recovery using this module's default table.
    #[allow(clippy::too_many_arguments)]
    pub fn run_entry_ex(
        &self,
        func_idx: u32,
        args: &[i64],
        memory: &KernelMemory,
        domain_poll: &AtomicU64,
        fuel: &mut FuelCell,
        carrier_tls: &mut i64,
        bridge: Arc<dyn KernelBridge>,
    ) -> KernelRunOutcome {
        self.run_entry_with_table(
            func_idx,
            args,
            memory,
            domain_poll,
            fuel,
            carrier_tls,
            None,
            KernelGotHandle::NULL,
            bridge,
        )
    }

    /// Execute `func_idx(args)` under hardware guard recovery, optionally binding a per-domain
    /// mutable [`KernelFnTable`] (for §22 `Jit.install`/`uninstall` + `ref.func` dispatch) and
    /// explicit per-instance [`KernelGotHandle`] (falls back to `ft.got_for_module(self)` when
    /// `KernelGotHandle::NULL`).
    #[allow(clippy::too_many_arguments)]
    pub fn run_entry_with_table(
        &self,
        func_idx: u32,
        args: &[i64],
        memory: &KernelMemory,
        domain_poll: &AtomicU64,
        fuel: &mut FuelCell,
        carrier_tls: &mut i64,
        fn_table: Option<&KernelFnTable>,
        initial_got: KernelGotHandle,
        bridge: Arc<dyn KernelBridge>,
    ) -> KernelRunOutcome {
        let idx = func_idx as usize;
        let Some(&(nparams, nresults)) = self.func_arities.get(idx) else {
            return KernelRunOutcome::Trapped(Trap::IndirectCallType);
        };
        if args.len() != usize::from(nparams) {
            return KernelRunOutcome::Trapped(Trap::IndirectCallType);
        }
        let tramp = match self.ensure_trampoline_compiled(idx, false) {
            Ok(p) => p,
            Err(t) => return KernelRunOutcome::Trapped(t),
        };
        let callee_ptr = match self.ensure_func_compiled(idx) {
            Ok(p) => p,
            Err(t) => return KernelRunOutcome::Trapped(t),
        };
        self.run_entry_with_tramp(
            tramp,
            callee_ptr,
            usize::from(nresults),
            args,
            memory,
            domain_poll,
            fuel,
            carrier_tls,
            fn_table,
            initial_got,
            bridge,
        )
    }

    /// Execute `func_idx(args)` using packed `i64` slots (1 slot per scalar, 2 little-endian `i64`
    /// slots per `v128` param/result), enabling resumed Cranelift frames to tier up directly into
    /// both scalar and `v128`-signature functions and OSR loop entries (`#3346`).
    #[allow(clippy::too_many_arguments)]
    pub fn run_entry_raw_slots(
        &self,
        func_idx: u32,
        args: &[i64],
        memory: &KernelMemory,
        domain_poll: &AtomicU64,
        fuel: &mut FuelCell,
        carrier_tls: &mut i64,
        fn_table: Option<&KernelFnTable>,
        initial_got: KernelGotHandle,
        bridge: Arc<dyn KernelBridge>,
    ) -> KernelRunOutcome {
        let idx = func_idx as usize;
        let Some(&tagged) = self.func_tramp_sig.get(idx) else {
            return KernelRunOutcome::Trapped(Trap::IndirectCallType);
        };
        let (expected_args, result_slots) = if (tagged & V128_TRAMP_FLAG) == 0 {
            let Some(&(nparams, nresults)) = self.func_arities.get(idx) else {
                return KernelRunOutcome::Trapped(Trap::IndirectCallType);
            };
            (usize::from(nparams), usize::from(nresults))
        } else {
            let Some((nparam_slots, nres_slots)) = self.v128_slot_counts.get(&func_idx).copied()
            else {
                return KernelRunOutcome::Trapped(Trap::IndirectCallType);
            };
            (usize::from(nparam_slots), usize::from(nres_slots))
        };
        if args.len() != expected_args {
            return KernelRunOutcome::Trapped(Trap::IndirectCallType);
        }
        let tramp = match self.ensure_trampoline_compiled(idx, true) {
            Ok(p) => p,
            Err(t) => return KernelRunOutcome::Trapped(t),
        };
        let callee_ptr = match self.ensure_func_compiled(idx) {
            Ok(p) => p,
            Err(t) => return KernelRunOutcome::Trapped(t),
        };
        self.run_entry_with_tramp(
            tramp,
            callee_ptr,
            result_slots,
            args,
            memory,
            domain_poll,
            fuel,
            carrier_tls,
            fn_table,
            initial_got,
            bridge,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn run_entry_with_tramp(
        &self,
        tramp: *const u8,
        callee_ptr: *const u8,
        result_slots: usize,
        args: &[i64],
        memory: &KernelMemory,
        domain_poll: &AtomicU64,
        fuel: &mut FuelCell,
        carrier_tls: &mut i64,
        fn_table: Option<&KernelFnTable>,
        initial_got: KernelGotHandle,
        bridge: Arc<dyn KernelBridge>,
    ) -> KernelRunOutcome {
        if self.min_reserved > 0 && memory.reserved() < self.min_reserved {
            return KernelRunOutcome::Trapped(Trap::MemoryFault);
        }
        let (tbl_ptr, tbl_mask, got_ptr) = match fn_table {
            Some(ft) => (
                ft.base_ptr(),
                ft.mask(),
                if initial_got.is_null() {
                    ft.got_for_module(self)
                } else {
                    initial_got.0
                },
            ),
            None => (
                self.default_slots.as_ptr(),
                self.fn_table_mask,
                initial_got.0,
            ),
        };
        let holder = KernelBridgeHolder::new(bridge);
        let (cap_fast_tramp, cap_fast_data) = holder.fast_dispatch_pair();
        let mut setjmp_table = KernelSetJmpTable::new();
        let mut results = vec![0i64; result_slots];
        let mut vmctx = KernelVmCtx {
            domain_poll: domain_poll as *const AtomicU64,
            fuel: fuel as *mut FuelCell,
            runtime_ctx: (&holder as *const KernelBridgeHolder) as *mut c_void,
            mem_base: memory.base(),
            mem_reserved: memory.reserved(),
            mem_mapped: memory.mapped_ptr(),
            fn_table: tbl_ptr,
            fn_table_mask: tbl_mask,
            pages: memory.access_table_ptr(),
            got: got_ptr,
            trap_code: AtomicI64::new(0),
            carrier_tls: carrier_tls as *mut i64,
            stack_limit: current_stack_limit(),
            setjmp_table: (&mut setjmp_table as *mut KernelSetJmpTable) as *mut c_void,
            upcall_depth: core::sync::atomic::AtomicU32::new(0),
            cap_fast_tramp,
            cap_fast_data,
            lazy_owner: (self as *const CompiledKernelModule) as *const c_void,
            lazy_table: fn_table.map_or(core::ptr::null(), |ft| {
                (ft as *const KernelFnTable) as *const c_void
            }),
        };
        let poll_pending = domain_poll.load(Ordering::Acquire) != 0;
        holder.clamp_fuel(fuel, poll_pending);
        let saved_fiber_depth = active_fiber_depth();
        let saved_running_depth = running_kfiber_depth();
        let saved_trap_fiber = mem::current_fiber();
        if saved_fiber_depth == 0 {
            let _ = mem::take_trap_frame();
        }
        let entry_sp_anchor: usize = 0;
        let _entry_sp_guard = EntrySpGuard::enter((&entry_sp_anchor as *const usize) as usize);
        // SAFETY: `holder`, `setjmp_table`, `args`, `results`, `memory`, `domain_poll`, `fuel`,
        // `carrier_tls`, and `vmctx` are all pinned on the current stack frame for the guarded call.
        // Arg 3 carries `callee_ptr` to the shared signature-deduplicated entry trampoline (#3415).
        let faulted = unsafe {
            memory.run_guarded(
                tramp,
                args.as_ptr(),
                results.as_mut_ptr(),
                callee_ptr as *const AtomicPtr<KernelFnRecord>,
                &mut vmctx as *mut KernelVmCtx,
            )
        };
        drop(_entry_sp_guard);
        // If a hardware `SIGSEGV`/VEH unwound across a nested `KernelFiber::resume_owned`, trim any
        // orphaned thread-local active-fiber frames, drop the orphaned `KernelFiber`s, and restore
        // the trap-capture fiber TLS.
        truncate_active_fibers(saved_fiber_depth);
        truncate_running_kfibers(saved_running_depth);
        let _ = mem::set_current_fiber(saved_trap_fiber);
        if faulted {
            let captured_frame = mem::take_trap_frame();
            // Fail-closed Invariant 3: hardware trap bypassed `emit_fuel_flush`; forfeit the
            // un-flushed slice rather than refunding stale fuel back to the budget tree.
            if fuel.metered {
                fuel.remaining = 0;
            }
            holder.unbank_fuel(fuel);
            if let Some((pc, rets, fiber)) = captured_frame {
                let bt = self.trap_backtrace(pc, &rets);
                if !bt.is_empty() {
                    holder.bridge.record_trap_backtrace(bt);
                }
                if fiber >= 0 {
                    holder.bridge.record_trap_fiber(fiber);
                }
            }
            return KernelRunOutcome::Trapped(Trap::MemoryFault);
        }
        holder.unbank_fuel(fuel);
        if vmctx.is_freeze() {
            let _ = mem::take_trap_frame();
            return KernelRunOutcome::Frozen(holder.take_captured_frames());
        }
        if vmctx.is_host_unwind() {
            let _ = mem::take_trap_frame();
            return KernelRunOutcome::HostUnwind;
        }
        if let Some(trap) = vmctx.take_trap() {
            let captured_frame = mem::take_trap_frame();
            if let Some((pc, rets, fiber)) = captured_frame {
                let bt = self.trap_backtrace(pc, &rets);
                if !bt.is_empty() {
                    holder.bridge.record_trap_backtrace(bt);
                }
                if fiber >= 0 {
                    holder.bridge.record_trap_fiber(fiber);
                }
            }
            return KernelRunOutcome::Trapped(trap);
        }
        KernelRunOutcome::Returned(results)
    }

    /// Execute an animated/pure offer handler (`OFFER_TRANSPORT.md` / `#3201`) on the calling
    /// Carrier using the provider's `memory`, `domain_poll`, and `bridge` while keeping the
    /// caller's `fuel` (caller-pays).
    #[allow(clippy::too_many_arguments)]
    pub fn run_animated_entry(
        &self,
        func_idx: u32,
        args: &[i64],
        memory: &KernelMemory,
        domain_poll: &AtomicU64,
        fuel: &mut FuelCell,
        carrier_tls: &mut i64,
        bridge: Arc<dyn KernelBridge>,
    ) -> Result<Vec<i64>, Trap> {
        self.run_animated_entry_with_table(
            func_idx,
            args,
            memory,
            domain_poll,
            fuel,
            carrier_tls,
            None,
            bridge,
        )
    }

    /// Animated offer handler entry with optional per-domain [`KernelFnTable`].
    #[allow(clippy::too_many_arguments)]
    pub fn run_animated_entry_with_table(
        &self,
        func_idx: u32,
        args: &[i64],
        memory: &KernelMemory,
        domain_poll: &AtomicU64,
        fuel: &mut FuelCell,
        carrier_tls: &mut i64,
        fn_table: Option<&KernelFnTable>,
        bridge: Arc<dyn KernelBridge>,
    ) -> Result<Vec<i64>, Trap> {
        if !in_kernel_fiber() {
            return match self.run_entry_with_table(
                func_idx,
                args,
                memory,
                domain_poll,
                fuel,
                carrier_tls,
                fn_table,
                KernelGotHandle::NULL,
                bridge,
            ) {
                KernelRunOutcome::Returned(v) => Ok(v),
                KernelRunOutcome::Trapped(t) => Err(t),
                KernelRunOutcome::HostUnwind | KernelRunOutcome::Frozen(_) => Err(Trap::Killed),
            };
        }
        let idx = func_idx as usize;
        let &(nparams, nresults) = self.func_arities.get(idx).ok_or(Trap::IndirectCallType)?;
        if args.len() != usize::from(nparams) {
            return Err(Trap::IndirectCallType);
        }
        let tramp = self.ensure_trampoline_compiled(idx, false)?;
        let callee_ptr = self.ensure_func_compiled(idx)?;
        if self.min_reserved > 0 && memory.reserved() < self.min_reserved {
            return Err(Trap::MemoryFault);
        }
        let (tbl_ptr, tbl_mask, initial_got) = match fn_table {
            Some(ft) => (ft.base_ptr(), ft.mask(), ft.got_for_module(self)),
            None => (
                self.default_slots.as_ptr(),
                self.fn_table_mask,
                core::ptr::null(),
            ),
        };
        let holder = KernelBridgeHolder::new(bridge);
        let (cap_fast_tramp, cap_fast_data) = holder.fast_dispatch_pair();
        let mut setjmp_table = KernelSetJmpTable::new();
        let mut results = vec![0i64; usize::from(nresults)];
        let mut vmctx = KernelVmCtx {
            domain_poll: domain_poll as *const AtomicU64,
            fuel: fuel as *mut FuelCell,
            runtime_ctx: (&holder as *const KernelBridgeHolder) as *mut c_void,
            mem_base: memory.base(),
            mem_reserved: memory.reserved(),
            mem_mapped: memory.mapped_ptr(),
            fn_table: tbl_ptr,
            fn_table_mask: tbl_mask,
            pages: memory.access_table_ptr(),
            got: initial_got,
            trap_code: AtomicI64::new(0),
            carrier_tls: carrier_tls as *mut i64,
            stack_limit: current_stack_limit(),
            setjmp_table: (&mut setjmp_table as *mut KernelSetJmpTable) as *mut c_void,
            upcall_depth: core::sync::atomic::AtomicU32::new(0),
            cap_fast_tramp,
            cap_fast_data,
            lazy_owner: (self as *const CompiledKernelModule) as *const c_void,
            lazy_table: fn_table.map_or(core::ptr::null(), |ft| {
                (ft as *const KernelFnTable) as *const c_void
            }),
        };
        let poll_pending = domain_poll.load(Ordering::Acquire) != 0;
        holder.clamp_fuel(fuel, poll_pending);
        let _fault_guard = mem::FaultRangeGuard::enter(&memory.window);
        // SAFETY: `tramp` has the `Entry` ABI; all pointers remain pinned for the duration of the
        // call, and `_fault_guard` swaps the Carrier's TLS fault range to `memory.window` without
        // opening a nested `sigsetjmp` frame on the fiber stack (`#3158`).
        unsafe {
            let f: unsafe extern "C" fn(*const i64, *mut i64, *mut u8, *const c_void, *mut i64) =
                core::mem::transmute(tramp);
            f(
                args.as_ptr(),
                results.as_mut_ptr(),
                memory.base(),
                callee_ptr as *const c_void,
                (&mut vmctx as *mut KernelVmCtx) as *mut i64,
            );
        }
        holder.unbank_fuel(fuel);
        if let Some(trap) = vmctx.take_trap() {
            return Err(trap);
        }
        Ok(results)
    }

    /// Direct raw-ABI fiber entry trampoline: invokes the signature trampoline for `func_idx`
    /// with `(vmctx, arg0, arg1)` after verifying canonical `TypeId::fiber_entry()`.
    ///
    /// # Safety
    /// `vmctx` must be a live, initialized `KernelVmCtx` for the active Carrier.
    pub unsafe fn call_fiber_entry(
        &self,
        func_idx: u32,
        vmctx: *mut KernelVmCtx,
        arg0: i64,
        arg1: i64,
    ) -> Result<i64, Trap> {
        let idx = func_idx as usize;
        if idx >= self.own_records.len() {
            return Err(Trap::IndirectCallType);
        }
        let entry = &self.own_records[idx];
        if entry.type_id != TypeId::fiber_entry().0 {
            return Err(Trap::IndirectCallType);
        }
        let tramp = self.ensure_trampoline_compiled(idx, false)?;
        let callee_ptr = self.ensure_func_compiled(idx)?;
        let args = [arg0, arg1];
        let mut results = [0i64; 1];
        let f: unsafe extern "C" fn(*const i64, *mut i64, *mut u8, *const c_void, *mut i64) =
            core::mem::transmute(tramp);
        let ctx = &*vmctx;
        f(
            args.as_ptr(),
            results.as_mut_ptr(),
            ctx.mem_base,
            callee_ptr as *const c_void,
            vmctx as *mut i64,
        );
        if let Some(t) = ctx.take_trap() {
            return Err(t);
        }
        Ok(results[0])
    }
}

// ---- Native migratable `KernelFiber` over `temen-fiber` ----------------------------------------

/// Default native control-stack size for a `KernelFiber` (256 KiB, matching `temen-jit`).
const KERNEL_FIBER_STACK_BYTES: usize = 256 * 1024;

const YIELD_KIND_NONE: u8 = 0;
const YIELD_KIND_SUSPEND: u8 = 1;
const YIELD_KIND_PARK: u8 = 2;

/// Out-of-band discriminator between guest `suspend(val)` (arbitrary 64-bit `val`) and
/// `FIBER_PARKED` (blocking `memory.wait` / `thread.join` inside a fiber), plus the fiber's
/// stack-pinned [`temen_fiber::Yielder`] pointer so `ACTIVE_FIBERS` can be pushed/popped on
/// whichever Carrier OS thread resumes this fiber (migratable fibers, D57).
struct FiberYieldSlot {
    kind: core::cell::Cell<u8>,
    #[cfg(fiber_rt)]
    yielder: core::cell::Cell<*const temen_fiber::Yielder>,
}

// SAFETY: only accessed by the single Carrier currently holding exclusive ownership of the fiber.
unsafe impl Send for FiberYieldSlot {}

#[cfg(fiber_rt)]
struct ActiveFiberFrame {
    yield_slot: *const FiberYieldSlot,
    fiber_fault_range: (usize, usize),
    /// This fiber's native stack `[usable_low, frames_top)` from `fiber.full_extent()`.
    fiber_stack_range: (usize, usize),
    /// Caller's stack pointer right before switching into this fiber (used to bound the paused OS
    /// stack slice during conservative stack scanning in `Jit.compact`, `#3325`).
    caller_sp: usize,
}

std::thread_local! {
    /// Stack-top anchors pushed around `CompiledKernelModule::run_entry_ex` (`#3325`).
    static ACTIVE_ENTRY_SP: core::cell::RefCell<Vec<usize>> =
        const { core::cell::RefCell::new(Vec::new()) };
    /// Stack pointer recorded at the guest->host boundary (`krt_cap_call_inner`) so
    /// `scan_live_stacks_for_ranges` scans guest frames without scanning `compact_jit_world`'s own
    /// host Rust frames (`#3325`).
    static LAST_CAP_CALL_SP: core::cell::Cell<usize> = const { core::cell::Cell::new(0) };
}

struct EntrySpGuard;

impl EntrySpGuard {
    #[inline(always)]
    fn enter(sp: usize) -> Self {
        ACTIVE_ENTRY_SP.with(|s| s.borrow_mut().push(sp));
        EntrySpGuard
    }
}

impl Drop for EntrySpGuard {
    fn drop(&mut self) {
        ACTIVE_ENTRY_SP.with(|s| {
            s.borrow_mut().pop();
        });
    }
}

struct CapCallSpGuard(usize);

impl CapCallSpGuard {
    #[inline(always)]
    fn enter(sp: usize) -> Self {
        let prev = LAST_CAP_CALL_SP.with(|c| c.replace(sp));
        CapCallSpGuard(prev)
    }
}

impl Drop for CapCallSpGuard {
    #[inline(always)]
    fn drop(&mut self) {
        LAST_CAP_CALL_SP.with(|c| c.set(self.0));
    }
}

#[cfg(any(unix, windows))]
extern "C" {
    fn temen_scan_stack_words(
        lo: usize,
        hi: usize,
        range_los: *const usize,
        range_his: *const usize,
        n_ranges: usize,
        hits: *mut u8,
    );
    fn temen_scan_active_stack(
        lo: usize,
        hi: usize,
        range_los: *const usize,
        range_his: *const usize,
        n_ranges: usize,
        hits: *mut u8,
    );
}

/// Conservatively scan every live guest stack on this thread (active OS stack, any enclosing
/// running fibers, and `parked_slices` from parked fibers) for words falling inside any `[lo, hi)`
/// entry of `ranges`. Returns a `Vec<bool>` of the same length as `ranges` where `true` means at
/// least one live stack word lies inside that code range (`#3325`).
#[inline(never)]
pub fn scan_live_stacks_for_ranges(
    ranges: &[(usize, usize)],
    parked_slices: &[&[u8]],
) -> Vec<bool> {
    if ranges.is_empty() {
        return Vec::new();
    }
    #[cfg(not(any(unix, windows)))]
    {
        let _ = parked_slices;
        return vec![true; ranges.len()];
    }
    #[cfg(any(unix, windows))]
    {
        let los: Vec<usize> = ranges.iter().map(|r| r.0).collect();
        let his: Vec<usize> = ranges.iter().map(|r| r.1).collect();
        let mut hits = vec![0u8; ranges.len()];
        let cur_anchor: usize = 0;
        let cur_sp = (&cur_anchor as *const usize) as usize;
        let cap_sp = LAST_CAP_CALL_SP.with(|c| c.get());
        let scan_span = |lo: usize, hi: usize, active: bool, hits: &mut [u8]| {
            if lo < hi {
                // SAFETY: caller guarantees `[lo, hi)` is a mapped live/parked stack range on this
                // quiescent single-threaded domain; both C helpers are `no_sanitize("address")`.
                unsafe {
                    if active {
                        temen_scan_active_stack(
                            lo,
                            hi,
                            los.as_ptr(),
                            his.as_ptr(),
                            ranges.len(),
                            hits.as_mut_ptr(),
                        );
                    } else {
                        temen_scan_stack_words(
                            lo,
                            hi,
                            los.as_ptr(),
                            his.as_ptr(),
                            ranges.len(),
                            hits.as_mut_ptr(),
                        );
                    }
                }
            }
        };

        // 1. Scan all parked fiber stacks passed by the runtime.
        for slice in parked_slices {
            let lo = slice.as_ptr() as usize;
            let hi = lo.saturating_add(slice.len());
            scan_span(lo, hi, false, &mut hits);
        }

        // 2. Scan active OS stack frames between current/paused SP and outermost entry SP.
        let os_hi = ACTIVE_ENTRY_SP.with(|s| s.borrow().first().copied());
        let active_os_lo = if let Some(hi) = os_hi {
            if cap_sp > cur_sp && cap_sp < hi {
                cap_sp
            } else {
                cur_sp
            }
        } else {
            cur_sp
        };
        let (os_lo, os_is_active) = {
            #[cfg(fiber_rt)]
            {
                ACTIVE_FIBERS.with(|s| match s.borrow().first() {
                    Some(f) => (f.caller_sp, false),
                    None => (active_os_lo, true),
                })
            }
            #[cfg(not(fiber_rt))]
            {
                (active_os_lo, true)
            }
        };
        if let Some(hi) = os_hi {
            // Bound to a sane 32 MiB OS stack span in case of mismatched stacks.
            if os_lo < hi && hi - os_lo <= 32 * 1024 * 1024 {
                scan_span(os_lo, hi, os_is_active, &mut hits);
            }
        }

        // 3. Scan any active (running) KernelFiber stacks on this thread.
        #[cfg(fiber_rt)]
        {
            ACTIVE_FIBERS.with(|s| {
                let frames = s.borrow();
                for f in frames.iter() {
                    let (flo, fhi) = f.fiber_stack_range;
                    if flo < fhi {
                        let on_this_fiber = cur_sp >= flo && cur_sp < fhi;
                        let scan_lo = if cap_sp >= flo && cap_sp < fhi && cap_sp > cur_sp {
                            cap_sp
                        } else if on_this_fiber {
                            cur_sp
                        } else {
                            flo
                        };
                        scan_span(scan_lo, fhi, on_this_fiber, &mut hits);
                    }
                }
            });
        }

        hits.into_iter().map(|b| b != 0).collect()
    }
}

#[cfg(fiber_rt)]
std::thread_local! {
    static ACTIVE_FIBERS: core::cell::RefCell<Vec<ActiveFiberFrame>> =
        const { core::cell::RefCell::new(Vec::new()) };
    /// Running [`KernelFiber`]s owned across [`KernelFiber::resume_owned`] on this Carrier OS
    /// thread. Each `KernelFiber` owns a heap-allocated `KernelFiberInner` at a stable address
    /// across nested resumes (a nested `cont.resume` may grow the `Vec` without moving the inner
    /// allocation or allocating per resume). If a hardware `SIGSEGV`/VEH `siglongjmp`s out of a
    /// fiber straight back to [`CompiledKernelModule::run_entry_ex`], `truncate_running_kfibers`
    /// drops every orphaned `KernelFiber` (freeing its native stack and releasing its
    /// `Arc<dyn KernelBridge>`).
    static RUNNING_KFIBERS: core::cell::RefCell<Vec<KernelFiber>> =
        const { core::cell::RefCell::new(Vec::new()) };
}

#[inline]
fn active_fiber_depth() -> usize {
    #[cfg(fiber_rt)]
    {
        ACTIVE_FIBERS.with(|s| s.borrow().len())
    }
    #[cfg(not(fiber_rt))]
    {
        0
    }
}

#[inline]
fn truncate_active_fibers(depth: usize) {
    #[cfg(fiber_rt)]
    {
        ACTIVE_FIBERS.with(|s| s.borrow_mut().truncate(depth));
    }
    #[cfg(not(fiber_rt))]
    {
        let _ = depth;
    }
}

#[inline]
fn running_kfiber_depth() -> usize {
    #[cfg(fiber_rt)]
    {
        RUNNING_KFIBERS.with(|s| s.borrow().len())
    }
    #[cfg(not(fiber_rt))]
    {
        0
    }
}

#[inline]
fn truncate_running_kfibers(depth: usize) {
    #[cfg(fiber_rt)]
    {
        let orphaned: Vec<KernelFiber> = RUNNING_KFIBERS.with(|s| {
            let mut v = s.borrow_mut();
            if v.len() > depth {
                v.drain(depth..).collect()
            } else {
                Vec::new()
            }
        });
        drop(orphaned);
    }
    #[cfg(not(fiber_rt))]
    {
        let _ = depth;
    }
}

/// Whether the calling Carrier thread is currently executing inside a [`KernelFiber`].
#[inline]
pub fn in_kernel_fiber() -> bool {
    active_fiber_depth() > 0
}

/// Suspend the currently running [`KernelFiber`] for guest `suspend(val)`, returning the value
/// delivered by the next `resume`. Returns `None` if not inside a [`KernelFiber`].
pub fn suspend_current_fiber(val: i64) -> Option<i64> {
    #[cfg(fiber_rt)]
    {
        let frame = ACTIVE_FIBERS.with(|s| {
            let b = s.borrow();
            b.last().map(|f| (f.yield_slot, f.fiber_fault_range))
        })?;
        // SAFETY: `frame.0` (`yield_slot`) lives on the active fiber's heap box for its lifetime.
        let y_ptr = unsafe { (*frame.0).yielder.get() };
        if y_ptr.is_null() {
            return None;
        }
        // If an animated offer swapped the Carrier's fault range on this fiber stack, restore the
        // fiber's own window range before yielding and re-apply the saved range on resume (even
        // if resumed on a different Carrier OS thread).
        let saved_range = mem::swap_fault_range_raw(frame.1 .0, frame.1 .1);
        // SAFETY: `y_ptr` (`yielder`) and `frame.0` (`yield_slot`) live on the active fiber's
        // stack/box and remain valid until this `suspend` returns.
        let resumed = unsafe {
            (*frame.0).kind.set(YIELD_KIND_SUSPEND);
            (*y_ptr).suspend(val as u64) as i64
        };
        if let Some((lo, hi)) = saved_range {
            let _ = mem::swap_fault_range_raw(lo, hi);
        }
        Some(resumed)
    }
    #[cfg(not(fiber_rt))]
    {
        let _ = val;
        None
    }
}

/// Suspend the currently running [`KernelFiber`] for a non-blocking `FIBER_PARKED` wait
/// (`memory.wait` / `thread.join`). Returns `Some(wake_val)` when any Carrier later wakes and
/// resumes the fiber, or `None` if called outside a [`KernelFiber`].
pub fn park_current_fiber() -> Option<i64> {
    #[cfg(fiber_rt)]
    {
        let frame = ACTIVE_FIBERS.with(|s| {
            let b = s.borrow();
            b.last().map(|f| (f.yield_slot, f.fiber_fault_range))
        })?;
        // SAFETY: `frame.0` (`yield_slot`) lives on the active fiber's heap box for its lifetime.
        let y_ptr = unsafe { (*frame.0).yielder.get() };
        if y_ptr.is_null() {
            return None;
        }
        let saved_range = mem::swap_fault_range_raw(frame.1 .0, frame.1 .1);
        // SAFETY: `y_ptr` and `frame.0` live for the active fiber's duration.
        let resumed = unsafe {
            (*frame.0).kind.set(YIELD_KIND_PARK);
            (*y_ptr).suspend(0) as i64
        };
        if let Some((lo, hi)) = saved_range {
            let _ = mem::swap_fault_range_raw(lo, hi);
        }
        Some(resumed)
    }
    #[cfg(not(fiber_rt))]
    {
        None
    }
}

/// Result of one [`KernelFiber::resume`] step.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum KernelFiberStep {
    /// Guest `suspend(val)` yielded `val` and stays resumable.
    Suspended(i64),
    /// Guest parked on a `WaitIndex` key (`FIBER_PARKED`, status 3) and stays migratable.
    Parked,
    /// Guest returned `val`; fiber is finished.
    Complete(i64),
    /// Guest raised a software trap; fiber is finished.
    Trapped(Trap),
    /// Fiber unwound along the cold `TRAP_FREEZE` path and captured canonical frames (`#3319`).
    Frozen(KernelCapturedFrames),
}

/// Pre-add `RED_ZONE` to a raw stack low bound so guest prologues can compare `sp < stack_limit`
/// directly in 2 instructions without subtracting `RED_ZONE` on every call (#3290). Keeps `0`
/// (disabled) as `0`.
#[inline]
fn guard_stack_limit(raw_low: u64) -> u64 {
    if raw_low == 0 {
        0
    } else {
        raw_low.saturating_add(crate::stack_check::RED_ZONE)
    }
}

/// Compute the software stack-overflow threshold (`low + RED_ZONE`) for a `run_entry` invocation
/// on the calling stack: if currently inside a [`KernelFiber`], use that fiber's `stack_low()`,
/// otherwise the OS thread's `stack_check::thread_limit()`.
#[inline]
fn current_stack_limit() -> u64 {
    #[cfg(fiber_rt)]
    {
        let sp = crate::stack_check::stack_pointer();
        let fiber_low = ACTIVE_FIBERS.with(|s| {
            let b = s.borrow();
            let f = b.last()?;
            // SAFETY: `f.yield_slot` is live for the active fiber frame on this thread.
            let y_ptr = unsafe { (*f.yield_slot).yielder.get() };
            if y_ptr.is_null() {
                return None;
            }
            let low = unsafe { (*y_ptr).stack_low() };
            if low != 0 && sp >= low && sp <= low.saturating_add(KERNEL_FIBER_STACK_BYTES as u64) {
                Some(low)
            } else {
                None
            }
        });
        if let Some(low) = fiber_low {
            return guard_stack_limit(low);
        }
    }
    guard_stack_limit(crate::stack_check::thread_limit())
}

/// Pooled per-fiber control state owned behind a stable heap pointer in [`KernelFiber`].
///
/// Combining `vmctx`, `bridge_holder`, `yield_slot`, `setjmp_table`, and `serve_results` into one
/// pooled heap allocation eliminates per-fiber `Box` allocations on `cont.new` and per-resume
/// boxing on `cont.resume` (`#2486`).
#[cfg(fiber_rt)]
struct KernelFiberInner {
    fiber: Option<temen_fiber::Fiber>,
    vmctx: KernelVmCtx,
    bridge_holder: core::mem::MaybeUninit<KernelBridgeHolder>,
    bridge_init: bool,
    yield_slot: FiberYieldSlot,
    setjmp_table: KernelSetJmpTable,
    serve_args: Vec<i64>,
    serve_results: Vec<i64>,
    is_serve: bool,
    _memory: Option<Arc<KernelMemory>>,
    _module: Option<Arc<CompiledKernelModule>>,
    _fn_table: Option<Arc<KernelFnTable>>,
    started: bool,
    guest_handle: i64,
}

#[cfg(fiber_rt)]
impl KernelFiberInner {
    fn blank() -> Self {
        Self {
            fiber: None,
            vmctx: KernelVmCtx {
                domain_poll: core::ptr::null(),
                fuel: core::ptr::null_mut(),
                runtime_ctx: core::ptr::null_mut(),
                mem_base: core::ptr::null_mut(),
                mem_reserved: 0,
                mem_mapped: core::ptr::null(),
                fn_table: core::ptr::null(),
                fn_table_mask: 0,
                pages: core::ptr::null(),
                got: core::ptr::null(),
                trap_code: AtomicI64::new(0),
                carrier_tls: core::ptr::null_mut(),
                stack_limit: 0,
                setjmp_table: core::ptr::null_mut(),
                upcall_depth: core::sync::atomic::AtomicU32::new(0),
                cap_fast_tramp: krt_cap_call_r_dyn,
                cap_fast_data: core::ptr::null(),
                lazy_owner: core::ptr::null(),
                lazy_table: core::ptr::null(),
            },
            bridge_holder: core::mem::MaybeUninit::uninit(),
            bridge_init: false,
            yield_slot: FiberYieldSlot {
                kind: core::cell::Cell::new(YIELD_KIND_NONE),
                yielder: core::cell::Cell::new(core::ptr::null()),
            },
            setjmp_table: KernelSetJmpTable::new(),
            serve_args: Vec::new(),
            serve_results: Vec::new(),
            is_serve: false,
            _memory: None,
            _module: None,
            _fn_table: None,
            started: false,
            guest_handle: -1,
        }
    }
}

#[cfg(fiber_rt)]
struct PooledFiberInner(*mut KernelFiberInner);

// SAFETY: Pooled `KernelFiberInner` entries are idle, exclusively owned by the pool, and hold no
// live `Fiber`, `Arc`, or Carrier pointers.
#[cfg(fiber_rt)]
unsafe impl Send for PooledFiberInner {}

#[cfg(fiber_rt)]
const MAX_POOLED_FIBER_INNERS: usize = 64;

#[cfg(fiber_rt)]
static FIBER_INNER_POOL: Mutex<Vec<PooledFiberInner>> = Mutex::new(Vec::new());

#[cfg(fiber_rt)]
fn alloc_fiber_inner() -> *mut KernelFiberInner {
    if let Some(p) = FIBER_INNER_POOL
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .pop()
    {
        return p.0;
    }
    Box::into_raw(Box::new(KernelFiberInner::blank()))
}

#[cfg(fiber_rt)]
unsafe fn release_fiber_inner(raw: *mut KernelFiberInner) {
    // Drop the `Fiber` stack FIRST before clearing the control fields its closure references.
    (*raw).fiber.take();
    if (*raw).bridge_init {
        (*raw).bridge_init = false;
        (*raw).bridge_holder.assume_init_drop();
    }
    (*raw)._memory = None;
    (*raw)._module = None;
    (*raw)._fn_table = None;
    (*raw).setjmp_table.reset();
    (*raw).serve_args.clear();
    (*raw).serve_results.clear();
    (*raw).is_serve = false;
    (*raw).started = false;
    (*raw).guest_handle = -1;
    (*raw).vmctx.domain_poll = core::ptr::null();
    (*raw).vmctx.fuel = core::ptr::null_mut();
    (*raw).vmctx.runtime_ctx = core::ptr::null_mut();
    (*raw).vmctx.mem_base = core::ptr::null_mut();
    (*raw).vmctx.mem_reserved = 0;
    (*raw).vmctx.mem_mapped = core::ptr::null();
    (*raw).vmctx.fn_table = core::ptr::null();
    (*raw).vmctx.fn_table_mask = 0;
    (*raw).vmctx.pages = core::ptr::null();
    (*raw).vmctx.got = core::ptr::null();
    (*raw).vmctx.trap_code.store(0, Ordering::Relaxed);
    (*raw).vmctx.carrier_tls = core::ptr::null_mut();
    (*raw).vmctx.stack_limit = 0;
    (*raw).vmctx.setjmp_table = core::ptr::null_mut();
    (*raw).vmctx.upcall_depth.store(0, Ordering::Relaxed);
    (*raw).vmctx.lazy_owner = core::ptr::null();
    (*raw).vmctx.lazy_table = core::ptr::null();
    (*raw).yield_slot.kind.set(YIELD_KIND_NONE);
    (*raw).yield_slot.yielder.set(core::ptr::null());

    let mut pool = FIBER_INNER_POOL.lock().unwrap_or_else(|e| e.into_inner());
    if pool.len() < MAX_POOLED_FIBER_INNERS {
        pool.push(PooledFiberInner(raw));
    } else {
        drop(pool);
        drop(Box::from_raw(raw));
    }
}

/// Owned migratable native guest fiber over `temen_fiber::Fiber` + stable pooled `KernelFiberInner`.
///
/// Because `KernelFiberInner` lives at a stable heap address for the fiber's lifetime, any Carrier
/// OS thread can claim this fiber, refresh `vmctx.fuel` and `vmctx.carrier_tls` to its own Carrier
/// cells, and resume the native machine stack cleanly across OS threads with zero per-switch heap
/// allocation.
#[cfg(fiber_rt)]
pub struct KernelFiber {
    inner: *mut KernelFiberInner,
}

// SAFETY: `Domain::claim_fiber_resume` enforces exclusive single-Carrier access to `KernelFiber`
// whenever it is running or migrated; `temen_fiber::Fiber` is `Send`, and `KernelFiberInner` is
// exclusively owned by this `KernelFiber`.
#[cfg(fiber_rt)]
unsafe impl Send for KernelFiber {}

#[cfg(fiber_rt)]
impl Drop for KernelFiber {
    fn drop(&mut self) {
        if !self.inner.is_null() {
            let raw = self.inner;
            self.inner = core::ptr::null_mut();
            // SAFETY: `raw` is exclusively owned by `self` and was allocated via
            // `alloc_fiber_inner`.
            unsafe { release_fiber_inner(raw) };
        }
    }
}

#[cfg(fiber_rt)]
impl KernelFiber {
    /// Create a fresh unstarted [`KernelFiber`] targeting `func_idx(arg0, first_resume_val)` using
    /// `module`'s default function table.
    #[allow(clippy::too_many_arguments)]
    pub fn try_new(
        module: Arc<CompiledKernelModule>,
        func_idx: u32,
        arg0: i64,
        memory: Arc<KernelMemory>,
        domain_poll: &AtomicU64,
        bridge: Arc<dyn KernelBridge>,
    ) -> Result<KernelFiber, Trap> {
        Self::try_new_with_table(
            module,
            func_idx,
            arg0,
            memory,
            domain_poll,
            None,
            KernelGotHandle::NULL,
            bridge,
        )
    }

    /// Create a fresh unstarted [`KernelFiber`] targeting `module.funcs[func_idx]`, dispatching
    /// indirect calls through `fn_table` when provided (supports fibers whose entry is an installed
    /// §22 guest-JIT unit function) and binding `initial_got` (falls back to
    /// `ft.got_for_module(&module)` when `KernelGotHandle::NULL`).
    #[allow(clippy::too_many_arguments)]
    pub fn try_new_with_table(
        module: Arc<CompiledKernelModule>,
        func_idx: u32,
        arg0: i64,
        memory: Arc<KernelMemory>,
        domain_poll: &AtomicU64,
        fn_table: Option<Arc<KernelFnTable>>,
        initial_got: KernelGotHandle,
        bridge: Arc<dyn KernelBridge>,
    ) -> Result<KernelFiber, Trap> {
        let idx = func_idx as usize;
        if idx >= module.own_records.len()
            || module.own_records[idx].type_id != TypeId::fiber_entry().0
        {
            return Err(Trap::IndirectCallType);
        }
        if module.min_reserved > 0 && memory.reserved() < module.min_reserved {
            return Err(Trap::MemoryFault);
        }
        let (tbl_ptr, tbl_mask, got_ptr) = match fn_table.as_deref() {
            Some(ft) => (
                ft.base_ptr(),
                ft.mask(),
                if initial_got.is_null() {
                    ft.got_for_module(&module)
                } else {
                    initial_got.0
                },
            ),
            None => (
                module.default_slots.as_ptr(),
                module.fn_table_mask,
                initial_got.0,
            ),
        };
        let lazy_owner = Arc::as_ptr(&module) as *const c_void;
        let lazy_table = fn_table.as_deref().map_or(core::ptr::null(), |ft| {
            (ft as *const KernelFnTable) as *const c_void
        });
        let raw = alloc_fiber_inner();
        let (vmctx_addr, slot_addr) = unsafe {
            (*raw).bridge_holder.write(KernelBridgeHolder::new(bridge));
            (*raw).bridge_init = true;
            (*raw).setjmp_table.reset();
            let (cap_fast_tramp, cap_fast_data) =
                (*raw).bridge_holder.assume_init_ref().fast_dispatch_pair();
            let bridge_ptr = (*raw).bridge_holder.as_mut_ptr() as *mut c_void;
            let setjmp_ptr = (&raw mut (*raw).setjmp_table) as *mut c_void;
            (*raw).vmctx = KernelVmCtx {
                domain_poll: domain_poll as *const AtomicU64,
                fuel: core::ptr::null_mut(),
                runtime_ctx: bridge_ptr,
                mem_base: memory.base(),
                mem_reserved: memory.reserved(),
                mem_mapped: memory.mapped_ptr(),
                fn_table: tbl_ptr,
                fn_table_mask: tbl_mask,
                pages: memory.access_table_ptr(),
                got: got_ptr,
                trap_code: AtomicI64::new(0),
                carrier_tls: core::ptr::null_mut(),
                stack_limit: 0,
                setjmp_table: setjmp_ptr,
                upcall_depth: core::sync::atomic::AtomicU32::new(0),
                cap_fast_tramp,
                cap_fast_data,
                lazy_owner,
                lazy_table,
            };
            (*raw).yield_slot.kind.set(YIELD_KIND_NONE);
            (*raw).yield_slot.yielder.set(core::ptr::null());
            (*raw).is_serve = false;
            (*raw).started = false;
            ((*raw)._memory, (*raw)._fn_table) = (Some(memory), fn_table);
            (
                (&raw mut (*raw).vmctx) as usize,
                (&raw mut (*raw).yield_slot) as usize,
            )
        };
        // `#3048`: keep the sole `Arc<CompiledKernelModule>` on `KernelFiberInner._module` (dropped
        // after `fiber` in `release_fiber_inner`), passing only a raw address into the
        // non-unwinding `Fiber::new` closure so abandoned parked fibers leak zero `Arc` refs.
        let mod_addr = Arc::as_ptr(&module) as usize;
        unsafe {
            (*raw)._module = Some(module);
        }

        let Some(fiber) = temen_fiber::Fiber::new(KERNEL_FIBER_STACK_BYTES, move |y, first_arg| {
            let y_ptr = y as *const temen_fiber::Yielder;
            let s_ptr = slot_addr as *const FiberYieldSlot;
            // SAFETY: `s_ptr` points into `KernelFiberInner.yield_slot`, exclusively owned by the
            // currently-resuming Carrier; `y` stays pinned on this fiber's stack across yields
            // and cross-thread migrations until this closure returns.
            unsafe {
                (*s_ptr).yielder.set(y_ptr);
            }
            let vm_ptr = vmctx_addr as *mut KernelVmCtx;
            // SAFETY: `vm_ptr` points into `KernelFiberInner.vmctx`, which outlives
            // `KernelFiberInner.fiber` (`Drop` releases `fiber` first) and has fresh `fuel` /
            // `carrier_tls` written by the resuming Carrier before each `resume`.
            unsafe {
                (*vm_ptr).stack_limit = guard_stack_limit(y.stack_low());
            }
            let mod_ref = unsafe { &*(mod_addr as *const CompiledKernelModule) };
            match unsafe { mod_ref.call_fiber_entry(func_idx, vm_ptr, arg0, first_arg as i64) } {
                Ok(v) => v as u64,
                Err(t) => {
                    unsafe {
                        (*vm_ptr).raise_trap(t);
                    }
                    0
                }
            }
        }) else {
            unsafe { release_fiber_inner(raw) };
            return Err(Trap::FiberFault);
        };

        unsafe {
            (*raw).fiber = Some(fiber);
        }
        Ok(KernelFiber { inner: raw })
    }

    /// Create a fresh unstarted [`KernelFiber`] for a §12a `ServeHandler` targeting arbitrary
    /// `module.funcs[func_idx](args)` with multi-result output collected via
    /// [`Self::take_serve_results`].
    #[allow(clippy::too_many_arguments)]
    pub fn try_new_serve(
        module: Arc<CompiledKernelModule>,
        func_idx: u32,
        args: Vec<i64>,
        memory: Arc<KernelMemory>,
        domain_poll: &AtomicU64,
        fn_table: Option<Arc<KernelFnTable>>,
        bridge: Arc<dyn KernelBridge>,
    ) -> Result<KernelFiber, Trap> {
        let idx = func_idx as usize;
        let &(nparams, nresults) = module.func_arities.get(idx).ok_or(Trap::IndirectCallType)?;
        if args.len() != usize::from(nparams) {
            return Err(Trap::IndirectCallType);
        }
        let tramp = module.ensure_trampoline_compiled(idx, false)?;
        let callee_addr = module.ensure_func_compiled(idx)? as usize;
        if module.min_reserved > 0 && memory.reserved() < module.min_reserved {
            return Err(Trap::MemoryFault);
        }
        let (tbl_ptr, tbl_mask, initial_got) = match fn_table.as_deref() {
            Some(ft) => (ft.base_ptr(), ft.mask(), ft.got_for_module(&module)),
            None => (
                module.default_slots.as_ptr(),
                module.fn_table_mask,
                core::ptr::null(),
            ),
        };
        let lazy_owner = Arc::as_ptr(&module) as *const c_void;
        let lazy_table = fn_table.as_deref().map_or(core::ptr::null(), |ft| {
            (ft as *const KernelFnTable) as *const c_void
        });
        let raw = alloc_fiber_inner();
        let mem_base_addr = memory.base() as usize;
        let (vmctx_addr, slot_addr, args_addr, res_addr) = unsafe {
            (*raw).bridge_holder.write(KernelBridgeHolder::new(bridge));
            (*raw).bridge_init = true;
            (*raw).setjmp_table.reset();
            // `#3048`: store `serve_args` on `KernelFiberInner` (cleared in `release_fiber_inner`)
            // rather than moving a `Vec<i64>` into the non-unwinding `Fiber::new` closure.
            (*raw).serve_args.clear();
            (*raw).serve_args.extend_from_slice(&args);
            (*raw).serve_results.clear();
            (*raw).serve_results.resize(usize::from(nresults), 0i64);
            let (cap_fast_tramp, cap_fast_data) =
                (*raw).bridge_holder.assume_init_ref().fast_dispatch_pair();
            let bridge_ptr = (*raw).bridge_holder.as_mut_ptr() as *mut c_void;
            let setjmp_ptr = (&raw mut (*raw).setjmp_table) as *mut c_void;
            (*raw).vmctx = KernelVmCtx {
                domain_poll: domain_poll as *const AtomicU64,
                fuel: core::ptr::null_mut(),
                runtime_ctx: bridge_ptr,
                mem_base: memory.base(),
                mem_reserved: memory.reserved(),
                mem_mapped: memory.mapped_ptr(),
                fn_table: tbl_ptr,
                fn_table_mask: tbl_mask,
                pages: memory.access_table_ptr(),
                got: initial_got,
                trap_code: AtomicI64::new(0),
                carrier_tls: core::ptr::null_mut(),
                stack_limit: 0,
                setjmp_table: setjmp_ptr,
                upcall_depth: core::sync::atomic::AtomicU32::new(0),
                cap_fast_tramp,
                cap_fast_data,
                lazy_owner,
                lazy_table,
            };
            (*raw).yield_slot.kind.set(YIELD_KIND_NONE);
            (*raw).yield_slot.yielder.set(core::ptr::null());
            (*raw).is_serve = true;
            (*raw).started = false;
            (*raw)._memory = Some(memory);
            (*raw)._module = Some(module);
            (*raw)._fn_table = fn_table;
            (
                (&raw mut (*raw).vmctx) as usize,
                (&raw mut (*raw).yield_slot) as usize,
                (&raw const (*raw).serve_args) as usize,
                (&raw mut (*raw).serve_results) as usize,
            )
        };
        let tramp_addr = tramp as usize;

        let Some(fiber) = temen_fiber::Fiber::new(KERNEL_FIBER_STACK_BYTES, move |y, _| {
            let y_ptr = y as *const temen_fiber::Yielder;
            let s_ptr = slot_addr as *const FiberYieldSlot;
            let vm_ptr = vmctx_addr as *mut KernelVmCtx;
            let args_vec = args_addr as *const Vec<i64>;
            let res_ptr = res_addr as *mut Vec<i64>;
            unsafe {
                (*s_ptr).yielder.set(y_ptr);
                (*vm_ptr).stack_limit = guard_stack_limit(y.stack_low());
                let f: unsafe extern "C" fn(
                    *const i64,
                    *mut i64,
                    *mut u8,
                    *const c_void,
                    *mut i64,
                ) = core::mem::transmute(tramp_addr);
                let out_ptr = if (*res_ptr).is_empty() {
                    core::ptr::null_mut()
                } else {
                    (*res_ptr).as_mut_ptr()
                };
                let args_ptr = if (*args_vec).is_empty() {
                    core::ptr::null()
                } else {
                    (*args_vec).as_ptr()
                };
                f(
                    args_ptr,
                    out_ptr,
                    mem_base_addr as *mut u8,
                    callee_addr as *const c_void,
                    vm_ptr as *mut i64,
                );
            }
            0
        }) else {
            unsafe { release_fiber_inner(raw) };
            return Err(Trap::FiberFault);
        };

        unsafe {
            (*raw).fiber = Some(fiber);
        }
        Ok(KernelFiber { inner: raw })
    }

    /// Bind the guest fiber handle (`>= 0`) for per-fiber trap attribution (`#3161`).
    pub fn set_guest_handle(&mut self, handle: i64) {
        if !self.inner.is_null() {
            // SAFETY: `&mut self` guarantees exclusive access while parked/unstarted.
            unsafe {
                (*self.inner).guest_handle = handle;
            }
        }
    }

    /// Take the multi-result vector produced by a completed [`Self::try_new_serve`] fiber.
    pub fn take_serve_results(&mut self) -> Vec<i64> {
        if self.inner.is_null() {
            return Vec::new();
        }
        unsafe { core::mem::take(&mut (*self.inner).serve_results) }
    }

    /// Resume a raw `KernelFiberInner` pointer on the calling Carrier without moving or boxing.
    unsafe fn resume_raw(
        raw: *mut KernelFiberInner,
        val: i64,
        fuel: &mut FuelCell,
        carrier_tls: &mut i64,
    ) -> KernelFiberStep {
        let Some(ref mut fiber) = (*raw).fiber else {
            return KernelFiberStep::Trapped(Trap::FiberFault);
        };
        // Exact IR fuel parity: `cont.resume` already charged 1 safepoint on entry to the fiber;
        // compensate for the fiber function prologue's `emit_safepoint` on first entry only.
        if !(*raw).started {
            (*raw).started = true;
            if !(*raw).is_serve && fuel.metered {
                fuel.remaining = fuel.remaining.saturating_add(1);
            }
        }
        let holder = (*raw).bridge_holder.assume_init_ref();
        let poll_pending = (*(*raw).vmctx.domain_poll).load(Ordering::Acquire) != 0;
        holder.clamp_fuel(fuel, poll_pending);
        (*raw).vmctx.fuel = fuel as *mut FuelCell;
        (*raw).vmctx.carrier_tls = carrier_tls as *mut i64;
        (*raw).yield_slot.kind.set(YIELD_KIND_NONE);

        // Push onto the *resuming* OS thread's `ACTIVE_FIBERS` stack so migrated fibers always
        // resolve their own `Yielder` on whichever Carrier runs their next slice (D57), and
        // publish `guest_handle` into trap-capture TLS with stack discipline (#3161).
        struct ActiveGuard {
            prev_fiber: i64,
        }
        impl Drop for ActiveGuard {
            fn drop(&mut self) {
                let _ = mem::set_current_fiber(self.prev_fiber);
                ACTIVE_FIBERS.with(|s| {
                    let _ = s.borrow_mut().pop();
                });
            }
        }
        let fiber_fault_range = (*raw)
            ._memory
            .as_ref()
            .map_or((0, 0), |m| m.window.fault_range());
        let (fs_lo, fs_hi) = fiber.full_extent();
        let fiber_stack_range = (fs_lo as usize, fs_hi as usize);
        let caller_anchor: usize = 0;
        let caller_sp = (&caller_anchor as *const usize) as usize;
        let yield_slot_ptr = &raw mut (*raw).yield_slot;
        ACTIVE_FIBERS.with(|s| {
            s.borrow_mut().push(ActiveFiberFrame {
                yield_slot: yield_slot_ptr,
                fiber_fault_range,
                fiber_stack_range,
                caller_sp,
            });
        });
        let prev_fiber = mem::set_current_fiber((*raw).guest_handle);
        let _active_guard = ActiveGuard { prev_fiber };

        let st = fiber.resume(val as u64);
        drop(_active_guard);

        holder.unbank_fuel(fuel);

        // Detach Carrier pointers before returning so no dangling pointer can ever be observed.
        (*raw).vmctx.fuel = core::ptr::null_mut();
        (*raw).vmctx.carrier_tls = core::ptr::null_mut();

        match st {
            temen_fiber::State::Yielded(v) => {
                let kind = (*raw).yield_slot.kind.get();
                match kind {
                    YIELD_KIND_PARK => KernelFiberStep::Parked,
                    _ => KernelFiberStep::Suspended(v as i64),
                }
            }
            temen_fiber::State::Complete(v) => {
                (*raw).fiber = None;
                if (*raw).vmctx.is_freeze() {
                    KernelFiberStep::Frozen(holder.take_captured_frames())
                } else if let Some(trap) = (*raw).vmctx.take_trap() {
                    KernelFiberStep::Trapped(trap)
                } else {
                    KernelFiberStep::Complete(v as i64)
                }
            }
        }
    }

    /// Resume this fiber on the calling Carrier, binding `fuel` and `carrier_tls` for the slice.
    pub fn resume(
        &mut self,
        val: i64,
        fuel: &mut FuelCell,
        carrier_tls: &mut i64,
    ) -> KernelFiberStep {
        if self.inner.is_null() {
            return KernelFiberStep::Trapped(Trap::FiberFault);
        }
        // SAFETY: `&mut self` guarantees exclusive Carrier access while not running.
        unsafe { Self::resume_raw(self.inner, val, fuel, carrier_tls) }
    }

    /// Resume `self` while stashing its ownership in the Carrier's thread-local
    /// `RUNNING_KFIBERS` stack so a hardware `SIGSEGV`/VEH `siglongjmp` unwinding past the
    /// caller's stack frame still drops `self` cleanly in [`CompiledKernelModule::run_entry_ex`].
    pub fn resume_owned(
        self,
        val: i64,
        fuel: &mut FuelCell,
        carrier_tls: &mut i64,
    ) -> (Option<KernelFiber>, KernelFiberStep) {
        let (f, step, _) = self.resume_serve_owned(val, fuel, carrier_tls);
        (f, step)
    }

    /// Like [`Self::resume_owned`], also returning the multi-result vector recorded by a
    /// [`Self::try_new_serve`] handler when `step` is [`KernelFiberStep::Complete`].
    pub fn resume_serve_owned(
        self,
        val: i64,
        fuel: &mut FuelCell,
        carrier_tls: &mut i64,
    ) -> (Option<KernelFiber>, KernelFiberStep, Vec<i64>) {
        let raw = self.inner;
        RUNNING_KFIBERS.with(|s| s.borrow_mut().push(self));
        // SAFETY: `raw` lives on the heap inside `RUNNING_KFIBERS` at a stable address for the
        // entire call (nested resumes may grow the `Vec`, not move `KernelFiberInner`), and
        // exclusive single-Carrier access is upheld by the caller.
        let step = unsafe { Self::resume_raw(raw, val, fuel, carrier_tls) };
        let mut kf = RUNNING_KFIBERS.with(|s| s.borrow_mut().pop());
        match step {
            KernelFiberStep::Suspended(_) | KernelFiberStep::Parked => (kf, step, Vec::new()),
            KernelFiberStep::Complete(_) => {
                let vals = kf
                    .as_mut()
                    .map(|f| f.take_serve_results())
                    .unwrap_or_default();
                drop(kf);
                (None, step, vals)
            }
            KernelFiberStep::Trapped(_) | KernelFiberStep::Frozen(_) => {
                drop(kf);
                (None, step, Vec::new())
            }
        }
    }

    /// Borrow the active portion of this parked fiber's native stack (`[sp, top)`), or `None` if
    /// not yet started or already finished.
    pub fn parked_stack_slice(&self) -> Option<&[u8]> {
        if self.inner.is_null() {
            return None;
        }
        // SAFETY: `self` is parked (not currently running on any carrier) and owns the stack;
        // `parked_extent()` returns `[saved_sp, stack_top)` within the allocated stack mapping.
        unsafe {
            if !(*self.inner).started {
                return None;
            }
            let f = (*self.inner).fiber.as_ref()?;
            let (lo, hi) = f.parked_extent();
            if lo.is_null() || hi <= lo {
                return None;
            }
            Some(core::slice::from_raw_parts(lo, hi.offset_from(lo) as usize))
        }
    }
}

#[cfg(not(fiber_rt))]
pub struct KernelFiber;

#[cfg(not(fiber_rt))]
impl KernelFiber {
    #[allow(clippy::too_many_arguments)]
    pub fn try_new(
        _module: Arc<CompiledKernelModule>,
        _func_idx: u32,
        _arg0: i64,
        _memory: Arc<KernelMemory>,
        _domain_poll: &AtomicU64,
        _bridge: Arc<dyn KernelBridge>,
    ) -> Result<KernelFiber, Trap> {
        Err(Trap::FiberFault)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn try_new_with_table(
        _module: Arc<CompiledKernelModule>,
        _func_idx: u32,
        _arg0: i64,
        _memory: Arc<KernelMemory>,
        _domain_poll: &AtomicU64,
        _fn_table: Option<Arc<KernelFnTable>>,
        _initial_got: KernelGotHandle,
        _bridge: Arc<dyn KernelBridge>,
    ) -> Result<KernelFiber, Trap> {
        Err(Trap::FiberFault)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn try_new_serve(
        _module: Arc<CompiledKernelModule>,
        _func_idx: u32,
        _args: Vec<i64>,
        _memory: Arc<KernelMemory>,
        _domain_poll: &AtomicU64,
        _fn_table: Option<Arc<KernelFnTable>>,
        _bridge: Arc<dyn KernelBridge>,
    ) -> Result<KernelFiber, Trap> {
        Err(Trap::FiberFault)
    }

    pub fn set_guest_handle(&mut self, _handle: i64) {}

    pub fn take_serve_results(&mut self) -> Vec<i64> {
        Vec::new()
    }

    pub fn resume(
        &mut self,
        _val: i64,
        _fuel: &mut FuelCell,
        _carrier_tls: &mut i64,
    ) -> KernelFiberStep {
        KernelFiberStep::Trapped(Trap::FiberFault)
    }

    pub fn resume_owned(
        self,
        _val: i64,
        _fuel: &mut FuelCell,
        _carrier_tls: &mut i64,
    ) -> (Option<KernelFiber>, KernelFiberStep) {
        (None, KernelFiberStep::Trapped(Trap::FiberFault))
    }

    pub fn resume_serve_owned(
        self,
        _val: i64,
        _fuel: &mut FuelCell,
        _carrier_tls: &mut i64,
    ) -> (Option<KernelFiber>, KernelFiberStep, Vec<i64>) {
        (None, KernelFiberStep::Trapped(Trap::FiberFault), Vec::new())
    }

    pub fn parked_stack_slice(&self) -> Option<&[u8]> {
        None
    }
}

// ---- `extern "C"` runtime thunks called by compiled Cranelift code ----------------------------

#[inline]
unsafe fn holder_of(vmctx: &KernelVmCtx) -> &KernelBridgeHolder {
    &*(vmctx.runtime_ctx as *const KernelBridgeHolder)
}

#[inline]
unsafe fn bridge_of(vmctx: &KernelVmCtx) -> &dyn KernelBridge {
    holder_of(vmctx).bridge.as_ref()
}

/// Run `bridge.on_poll` for pending `flags`, invoking an upcall, raising a trap, or starting a
/// cold-path `TRAP_FREEZE` unwind if signaled.
#[cold]
#[inline(never)]
unsafe fn run_poll_flags(vmctx: *mut KernelVmCtx, flags: u64) {
    let ctx = &*vmctx;
    let holder = holder_of(ctx);
    let fuel = &mut *ctx.fuel;
    holder.unbank_for_bridge(fuel);
    let depth = ctx.upcall_depth.load(Ordering::Relaxed);
    match holder.bridge.on_poll(flags, depth, fuel) {
        Ok(PollOutcome::Continue) => {}
        Ok(PollOutcome::Upcall {
            func_idx,
            arg,
            alt_data_sp,
        }) => {
            invoke_upcall(vmctx, func_idx, arg, alt_data_sp);
        }
        Ok(PollOutcome::Freeze) => {
            ctx.raise_freeze();
        }
        Err(t) => {
            ctx.raise_trap(t);
        }
    }
}

/// Re-clamp `fuel` before returning from a host thunk back into JIT code when `fuel.remaining`
/// exceeds `SAFEPOINT_POLL_STRIDE` or a `Domain.poll` flag is pending.
#[inline]
unsafe fn finish_thunk_fuel(ctx: &KernelVmCtx, holder: &KernelBridgeHolder, fuel: &mut FuelCell) {
    let flags = (*ctx.domain_poll).load(Ordering::Acquire);
    if flags != 0 || fuel.remaining > SAFEPOINT_POLL_STRIDE {
        holder.clamp_fuel(fuel, flags != 0);
    }
}

/// Invoke an async upcall handler (`void handler(int)` = `(i64 alt_data_sp, i32 arg) -> ()`)
/// directly on the active native stack so `longjmp` out of the handler (e.g. Bash
/// `throw_to_top_level`) unwinds cleanly to an enclosing `setjmp` frame with zero Rust Drop values
/// held across the call.
unsafe fn invoke_upcall(vmctx: *mut KernelVmCtx, func_idx: u32, arg: i64, alt_data_sp: u64) {
    let ctx = &*vmctx;
    let want_ty = TypeId::of_sig(&[ValType::I64, ValType::I32], &[]).0;
    if ctx.fn_table.is_null() {
        bridge_of(ctx).on_upcall_finished();
        return;
    }
    let base_mod: &CompiledKernelModule = if !ctx.lazy_table.is_null() {
        (&*(ctx.lazy_table as *const KernelFnTable)).base_module()
    } else if !ctx.lazy_owner.is_null() {
        &*(ctx.lazy_owner as *const CompiledKernelModule)
    } else {
        bridge_of(ctx).on_upcall_finished();
        return;
    };
    let idx = func_idx as usize;
    if idx >= base_mod.own_records.len() {
        bridge_of(ctx).on_upcall_finished();
        return;
    }
    let rec_ptr = (*ctx.fn_table.add(idx)).load(Ordering::Acquire);
    let entry = &*rec_ptr;
    if entry.type_id != want_ty {
        bridge_of(ctx).on_upcall_finished();
        return;
    }
    let Ok(tramp) = base_mod.ensure_trampoline_compiled(idx, false) else {
        bridge_of(ctx).on_upcall_finished();
        return;
    };
    let mut callee_ptr = entry.load_code();
    if callee_ptr.is_null() {
        if !ctx.lazy_table.is_null() {
            let tbl = &*(ctx.lazy_table as *const KernelFnTable);
            if let Ok(p) = tbl.ensure_slot_compiled(idx) {
                callee_ptr = p;
            }
        } else if !ctx.lazy_owner.is_null() {
            let owner = &*(ctx.lazy_owner as *const CompiledKernelModule);
            if let Ok(p) = owner.ensure_func_compiled(idx) {
                callee_ptr = p;
            }
        }
    }
    if callee_ptr.is_null() {
        bridge_of(ctx).on_upcall_finished();
        return;
    }
    let holder = holder_of(ctx);
    // Clamp into `holder.banked_fuel` (which lives above any `setjmp` frame on the stack, so a
    // `longjmp` out of the signal handler never loses banked fuel). Preserve pending `domain_poll`
    // flags so queued nested upcalls still fire at the handler's first safepoint.
    if !ctx.fuel.is_null() {
        let poll_pending = (*ctx.domain_poll).load(Ordering::Acquire) != 0;
        holder.clamp_fuel(&mut *ctx.fuel, poll_pending);
    }
    let saved_got = (*vmctx).got;
    (*vmctx).got = entry.got;
    ctx.upcall_depth.fetch_add(1, Ordering::Relaxed);
    // Cross from Rust `extern "C"` into the guest function's `CallConv::Tail` ABI via the
    // Cranelift-compiled entry trampoline (`ktramp_{idx}`): calling `entry.code_ptr` directly as
    // `extern "C"` corrupts the stack/frame on architectures where `CallConv::Tail` differs from
    // the platform C ABI (notably `aarch64-apple-darwin`).
    let args = [alt_data_sp as i64, i64::from(arg as i32)];
    let mut results = [0i64; 1];
    let f: unsafe extern "C" fn(*const i64, *mut i64, *mut u8, *const c_void, *mut i64) =
        core::mem::transmute(tramp);
    f(
        args.as_ptr(),
        results.as_mut_ptr(),
        ctx.mem_base,
        callee_ptr as *const c_void,
        vmctx as *mut i64,
    );
    // Normal return (did not longjmp): restore GOT, pop upcall depth, notify personality.
    (*vmctx).got = saved_got;
    (*vmctx).upcall_depth.fetch_sub(1, Ordering::Relaxed);
    if !ctx.fuel.is_null() {
        holder_of(&*vmctx).unbank_for_bridge(&mut *(*vmctx).fuel);
    }
    if (*vmctx).is_freeze() {
        holder_of(&*vmctx).mark_upcall_boundary();
        return;
    }
    bridge_of(&*vmctx).on_upcall_finished();
}

/// Cold D76 lazy-compilation host thunk (`"krt_lazy_compile"`, `#3411`, `#3458`): compiles or
/// replays the target slot on its first invocation and publishes `code_ptr` with `Release`.
unsafe extern "C" fn krt_lazy_compile(vmctx: *mut KernelVmCtx, func_idx: u32) {
    let ctx = &*vmctx;
    let res = if !ctx.lazy_table.is_null() {
        let tbl = &*(ctx.lazy_table as *const KernelFnTable);
        tbl.ensure_slot_compiled(func_idx as usize)
    } else if !ctx.lazy_owner.is_null() {
        let owner = &*(ctx.lazy_owner as *const CompiledKernelModule);
        owner.ensure_func_compiled(func_idx as usize)
    } else {
        Err(Trap::IndirectCallType)
    };
    if let Err(t) = res {
        ctx.raise_trap(t);
    }
}

/// Cold unified safepoint slow path (`CallConv::PreserveAll` trampoline target `"krt_fuel_refill"`,
/// #3285): invoked whenever register-cached `fuel_rem` underflows (at most every
/// `SAFEPOINT_POLL_STRIDE` safepoints, or immediately on entry/host-call when `Domain.poll != 0`).
/// Polls `Domain.poll` first (kill/freeze/pause/upcall take precedence over `OutOfFuel`), then
/// charges the tripping safepoint (refilling from `banked_fuel` or `bridge.on_fuel_refill`).
unsafe extern "C" fn krt_safepoint_slow(vmctx: *mut KernelVmCtx) {
    let ctx = &*vmctx;
    let holder = holder_of(ctx);
    let fuel = &mut *ctx.fuel;
    holder.unbank_for_bridge(fuel);

    let flags = (*ctx.domain_poll).load(Ordering::Acquire);
    if flags != 0 {
        let depth = ctx.upcall_depth.load(Ordering::Relaxed);
        match holder.bridge.on_poll(flags, depth, fuel) {
            Ok(PollOutcome::Continue) => {}
            Ok(PollOutcome::Upcall {
                func_idx,
                arg,
                alt_data_sp,
            }) => {
                invoke_upcall(vmctx, func_idx, arg, alt_data_sp);
                if ctx.trap_code.load(Ordering::Relaxed) != 0 {
                    return;
                }
            }
            Ok(PollOutcome::Freeze) => {
                ctx.raise_freeze();
                return;
            }
            Err(t) => {
                ctx.raise_trap(t);
                return;
            }
        }
    }

    if !fuel.metered {
        let poll_pending = (*ctx.domain_poll).load(Ordering::Acquire) != 0;
        fuel.remaining = if poll_pending {
            0
        } else {
            SAFEPOINT_POLL_STRIDE - 1
        };
        return;
    }

    if fuel.remaining > 0 {
        fuel.remaining -= 1;
    } else if let Err(t) = holder.bridge.on_fuel_refill(fuel) {
        ctx.raise_trap(t);
        return;
    }
    let poll_pending = (*ctx.domain_poll).load(Ordering::Acquire) != 0;
    holder.clamp_fuel(fuel, poll_pending);
}

/// Words in the per-function `[u64; FREEZE_BUF_WORDS]` stack buffer passed to [`krt_freeze_frame`]
/// (`#3458`).
///
/// Layout (`288` bytes total):
/// - word `0` (`off 0`): header = `entry_count | (flags << 32)`
///   - `FREEZE_FLAG_CONT` (`1`): append to the last `FrameSnap` instead of pushing a new one
///   - `FREEZE_FLAG_WIDE` (`2`): `u32` tags (`2` per word, max `12` entries) instead of `u16`
///     tags (`4` per word, max `24` entries)
/// - words `1..=6` (`off 8..56`): packed `(reg_idx, val_tag)` descriptors
///   - compact (`!WIDE`): `u16 = (reg_idx << 4) | val_tag` (covers `reg_idx < 4096`)
///   - wide (`WIDE`): `u32 = (reg_idx << 8) | val_tag` (covers `reg_idx < 16_777_216`)
/// - words `7..36` (`off 56..288`, `29` `u64` slots): direct typed value stores (`4` bytes for
///   `I32`/`F32`, `8` bytes for `I64`/`F64`, `16` bytes / `2` consecutive slots for `V128`).
const FREEZE_BUF_WORDS: usize = 36;
const FREEZE_BUF_BYTES: u32 = (FREEZE_BUF_WORDS * 8) as u32;
const FREEZE_TAG_WORDS: usize = 6;
const FREEZE_VAL_OFFSET_WORDS: usize = 1 + FREEZE_TAG_WORDS;
const FREEZE_VAL_WORDS: usize = FREEZE_BUF_WORDS - FREEZE_VAL_OFFSET_WORDS;
const FREEZE_MAX_COMPACT_ENTRIES: usize = FREEZE_TAG_WORDS * 4; // 24
const FREEZE_MAX_WIDE_ENTRIES: usize = FREEZE_TAG_WORDS * 2; // 12
const FREEZE_FLAG_CONT: u64 = 1;
const FREEZE_FLAG_WIDE: u64 = 2;

/// Cold `TRAP_FREEZE` thunk (`#3319`): begin capturing one unwinding guest frame `(unit_id, func)`
/// at IR location `(block, inst)` when the site has zero live SSA values.
#[cold]
#[inline(never)]
unsafe extern "C" fn krt_freeze_begin_frame(
    vmctx: *mut KernelVmCtx,
    unit_func: u64,
    block_inst: u64,
) {
    let ctx = &*vmctx;
    let holder = holder_of(ctx);
    let unit_id = (unit_func >> 32) as u32;
    let func = unit_func as u32;
    let block = (block_inst >> 32) as u32;
    let inst = block_inst as u32;
    let mut f = holder.freeze.borrow_mut();
    if !ctx.setjmp_table.is_null() {
        let sj = &*(ctx.setjmp_table as *const KernelSetJmpTable);
        if !sj.is_empty() {
            f.has_live_setjmp = true;
        }
    }
    f.frames.push(FrameSnap {
        unit_id,
        func,
        block,
        inst,
        invoke_flags: 0,
        values: Vec::new(),
    });
}

/// Cold `TRAP_FREEZE` batched thunk (`#3458`): begin (or continue) capturing an unwinding guest
/// frame and decode up to 24 packed live SSA values from the validator-checked `StackSlot` buffer
/// `buf` (`FREEZE_BUF_BYTES` bytes). Zero values are omitted to keep `FrameSnap` sparse and
/// canonical.
#[cold]
#[inline(never)]
unsafe extern "C" fn krt_freeze_frame(
    vmctx: *mut KernelVmCtx,
    unit_func: u64,
    block_inst: u64,
    buf: *const u8,
) {
    let ctx = &*vmctx;
    let holder = holder_of(ctx);
    let header = core::ptr::read_unaligned(buf as *const u64);
    let flags = header >> 32;
    let is_cont = (flags & FREEZE_FLAG_CONT) != 0;
    let is_wide = (flags & FREEZE_FLAG_WIDE) != 0;
    let max_entries = if is_wide {
        FREEZE_MAX_WIDE_ENTRIES
    } else {
        FREEZE_MAX_COMPACT_ENTRIES
    };
    let count = ((header & 0xffff_ffff) as usize).min(max_entries);

    let mut f = holder.freeze.borrow_mut();
    if !is_cont {
        if !ctx.setjmp_table.is_null() {
            let sj = &*(ctx.setjmp_table as *const KernelSetJmpTable);
            if !sj.is_empty() {
                f.has_live_setjmp = true;
            }
        }
        f.frames.push(FrameSnap {
            unit_id: (unit_func >> 32) as u32,
            func: unit_func as u32,
            block: (block_inst >> 32) as u32,
            inst: block_inst as u32,
            invoke_flags: 0,
            values: Vec::with_capacity(count),
        });
    }
    let Some(fr) = f.frames.last_mut() else {
        return;
    };

    let tag_base = buf.add(8);
    let val_base = buf.add(FREEZE_VAL_OFFSET_WORDS * 8);
    let mut val_word = 0usize;
    for i in 0..count {
        let (reg_idx, tag) = if is_wide {
            let raw = core::ptr::read_unaligned(tag_base.add(i * 4) as *const u32);
            (raw >> 8, (raw & 0xff) as u8)
        } else {
            let raw = core::ptr::read_unaligned(tag_base.add(i * 2) as *const u16);
            (u32::from(raw >> 4), (raw & 0x0f) as u8)
        };
        let need_words = if tag == 4 { 2 } else { 1 };
        if val_word + need_words > FREEZE_VAL_WORDS {
            break;
        }
        let vp = val_base.add(val_word * 8);
        val_word += need_words;
        // Read only the exact byte width stored by `stack_store` so upper padding bytes in 8-byte
        // slots are never touched.
        match tag {
            0 => {
                let bits = core::ptr::read_unaligned(vp as *const u32);
                if bits != 0 {
                    fr.values.push((reg_idx, FrameVal::I32(bits as i32)));
                }
            }
            1 => {
                let bits = core::ptr::read_unaligned(vp as *const u64);
                if bits != 0 {
                    fr.values.push((reg_idx, FrameVal::I64(bits as i64)));
                }
            }
            2 => {
                let bits = core::ptr::read_unaligned(vp as *const u32);
                if bits != 0 {
                    fr.values.push((reg_idx, FrameVal::F32(bits)));
                }
            }
            3 => {
                let bits = core::ptr::read_unaligned(vp as *const u64);
                if bits != 0 {
                    fr.values.push((reg_idx, FrameVal::F64(bits)));
                }
            }
            4 => {
                let mut bytes = [0u8; 16];
                core::ptr::copy_nonoverlapping(vp, bytes.as_mut_ptr(), 16);
                if bytes != [0u8; 16] {
                    fr.values.push((reg_idx, FrameVal::V128(bytes)));
                }
            }
            _ => {}
        }
    }
}

unsafe extern "C" fn krt_futex_wait(
    vmctx: *mut KernelVmCtx,
    addr: u64,
    expected: i64,
    width64: i32,
    timeout_ns: i64,
) -> i32 {
    let ctx = &*vmctx;
    let holder = holder_of(ctx);
    let fuel = &mut *ctx.fuel;
    holder.unbank_for_bridge(fuel);
    match holder
        .bridge
        .futex_wait(addr, expected, width64 != 0, timeout_ns, fuel)
    {
        Ok(rc) => {
            finish_thunk_fuel(ctx, holder, fuel);
            rc
        }
        Err(BridgeErr::Freeze) => {
            ctx.raise_freeze();
            0
        }
        Err(BridgeErr::FreezeCompleted(v)) => {
            holder.set_completed_cap_results(vec![v]);
            ctx.raise_freeze();
            0
        }
        Err(BridgeErr::Trap(t)) => {
            ctx.raise_trap(t);
            0
        }
    }
}

unsafe extern "C" fn krt_futex_notify(vmctx: *mut KernelVmCtx, addr: u64, count: u32) -> i32 {
    let ctx = &*vmctx;
    match bridge_of(ctx).futex_notify(addr, count) {
        Ok(rc) => rc,
        Err(t) => {
            ctx.raise_trap(t);
            0
        }
    }
}

unsafe extern "C" fn krt_thread_spawn(
    vmctx: *mut KernelVmCtx,
    target: u64,
    arg0: i64,
    arg1: i64,
) -> i32 {
    let ctx = &*vmctx;
    let holder = holder_of(ctx);
    let unit_id = (target >> 32) as u32;
    let func_idx = target as u32;
    let fuel = &mut *ctx.fuel;
    holder.unbank_for_bridge(fuel);
    match holder
        .bridge
        .thread_spawn(unit_id, func_idx, arg0, arg1, fuel)
    {
        Ok(h) => {
            finish_thunk_fuel(ctx, holder, fuel);
            h
        }
        Err(t) => {
            ctx.raise_trap(t);
            0
        }
    }
}

unsafe extern "C" fn krt_thread_join(
    vmctx: *mut KernelVmCtx,
    handle: i32,
    out_val: *mut i64,
) -> i64 {
    let ctx = &*vmctx;
    let holder = holder_of(ctx);
    let fuel = &mut *ctx.fuel;
    holder.unbank_for_bridge(fuel);
    match holder.bridge.thread_join(handle, fuel) {
        Ok((st, val)) => {
            finish_thunk_fuel(ctx, holder, fuel);
            *out_val = val;
            st
        }
        Err(BridgeErr::Freeze | BridgeErr::FreezeCompleted(_)) => {
            ctx.raise_freeze();
            *out_val = 0;
            0
        }
        Err(BridgeErr::Trap(t)) => {
            ctx.raise_trap(t);
            *out_val = 0;
            0
        }
    }
}

unsafe extern "C" fn krt_fiber_new(vmctx: *mut KernelVmCtx, func_idx: u32, arg0: i64) -> i64 {
    let ctx = &*vmctx;
    match bridge_of(ctx).fiber_new(func_idx, arg0) {
        Ok(h) => h,
        Err(t) => {
            ctx.raise_trap(t);
            0
        }
    }
}

unsafe extern "C" fn krt_fiber_resume(
    vmctx: *mut KernelVmCtx,
    handle: i64,
    val: i64,
    block: i32,
    out_val: *mut i64,
) -> i32 {
    let ctx = &*vmctx;
    let holder = holder_of(ctx);
    let fuel = &mut *ctx.fuel;
    holder.unbank_for_bridge(fuel);
    let tls = &mut *ctx.carrier_tls;
    match holder
        .bridge
        .fiber_resume(handle, val, block != 0, fuel, tls)
    {
        Ok((st, rv)) => {
            finish_thunk_fuel(ctx, holder, fuel);
            *out_val = rv;
            st
        }
        Err(BridgeErr::Freeze | BridgeErr::FreezeCompleted(_)) => {
            ctx.raise_freeze();
            *out_val = 0;
            0
        }
        Err(BridgeErr::Trap(t)) => {
            ctx.raise_trap(t);
            *out_val = 0;
            0
        }
    }
}

unsafe extern "C" fn krt_fiber_suspend(vmctx: *mut KernelVmCtx, val: i64) -> i64 {
    let ctx = &*vmctx;
    let holder = holder_of(ctx);
    if !ctx.fuel.is_null() {
        holder.unbank_for_bridge(&mut *ctx.fuel);
    }
    match holder.bridge.fiber_suspend(val) {
        Ok(rv) => {
            if !ctx.fuel.is_null() {
                finish_thunk_fuel(ctx, holder, &mut *ctx.fuel);
            }
            rv
        }
        Err(BridgeErr::Freeze | BridgeErr::FreezeCompleted(_)) => {
            holder.mark_pending_resume();
            ctx.raise_freeze();
            0
        }
        Err(BridgeErr::Trap(t)) => {
            ctx.raise_trap(t);
            0
        }
    }
}

/// Register-only capability call thunk (`nargs <= 3 && nresults <= 1`, `#3286`): tail-jumps
/// directly to `vmctx.cap_fast_tramp` (`jmpq *OFF(%rdi)` — zero prolog, zero callee-saved spills)
/// so concrete bridges inline `cap_call_fast` with zero `Arc` alignment math and zero vtable hop.
unsafe extern "C" fn krt_cap_call_r(
    vmctx: *mut KernelVmCtx,
    handle_counts: u64,
    tid_op: u64,
    a0: i64,
    a1: i64,
    a2: i64,
) -> i64 {
    ((*vmctx).cap_fast_tramp)(vmctx, handle_counts, tid_op, a0, a1, a2)
}

/// Monomorphized fast-path trampoline for a concrete `B: KernelBridge` (`#3286`, `#3442`).
unsafe extern "C" fn cap_fast_tramp_for<B: KernelBridge + 'static>(
    vmctx: *mut KernelVmCtx,
    handle_counts: u64,
    tid_op: u64,
    a0: i64,
    a1: i64,
    a2: i64,
) -> i64 {
    if B::has_direct_cap() {
        let ctx = &*vmctx;
        let bridge = &*(ctx.cap_fast_data as *const B);
        if let Some(f) = bridge.cap_call_direct(handle_counts, tid_op) {
            let val = f(a0, a1);
            // #3121 / #3285: deliver any synchronous self-raised signal, kill, freeze, or pause
            // armed by this host call before executing the next guest op.
            let flags = (*ctx.domain_poll).load(Ordering::Acquire);
            if flags == 0 {
                return val;
            }
            krt_cap_call_post_poll(vmctx, flags, val, 1);
            return val;
        }
        return cap_fast_tramp_body::<B>(vmctx, handle_counts, tid_op, a0, a1, a2);
    }
    cap_fast_tramp_inline::<B>(vmctx, handle_counts, tid_op, a0, a1, a2)
}

#[inline(never)]
unsafe extern "C" fn cap_fast_tramp_body<B: KernelBridge + 'static>(
    vmctx: *mut KernelVmCtx,
    handle_counts: u64,
    tid_op: u64,
    a0: i64,
    a1: i64,
    a2: i64,
) -> i64 {
    cap_fast_tramp_inline::<B>(vmctx, handle_counts, tid_op, a0, a1, a2)
}

#[inline(always)]
unsafe fn cap_fast_tramp_inline<B: KernelBridge + 'static>(
    vmctx: *mut KernelVmCtx,
    handle_counts: u64,
    tid_op: u64,
    a0: i64,
    a1: i64,
    a2: i64,
) -> i64 {
    let ctx = &*vmctx;
    let bridge = &*(ctx.cap_fast_data as *const B);
    match bridge.cap_call_fast(handle_counts, tid_op, a0, a1, a2) {
        FastCapOutcome::Ready(val) => {
            // #3121 / #3285: deliver any synchronous self-raised signal, kill, freeze, or pause
            // armed by this host call before executing the next guest op.
            let flags = (*ctx.domain_poll).load(Ordering::Acquire);
            if flags == 0 {
                return val;
            }
            let (_, _, nresults) = unpack_cap_handle_counts(handle_counts);
            krt_cap_call_post_poll(vmctx, flags, val, nresults);
            val
        }
        FastCapOutcome::TrapCode(code) => {
            ctx.raise_trap_code(code);
            0
        }
        FastCapOutcome::Fallback => krt_cap_call_r_slow(vmctx, handle_counts, tid_op, a0, a1, a2),
    }
}

/// Default dynamic trampoline for bridges that do not opt into [`KernelBridge::fast_dispatch`].
unsafe extern "C" fn krt_cap_call_r_dyn(
    vmctx: *mut KernelVmCtx,
    handle_counts: u64,
    tid_op: u64,
    a0: i64,
    a1: i64,
    a2: i64,
) -> i64 {
    let ctx = &*vmctx;
    let holder = holder_of(ctx);
    match holder
        .bridge
        .cap_call_fast(handle_counts, tid_op, a0, a1, a2)
    {
        FastCapOutcome::Ready(val) => {
            let flags = (*ctx.domain_poll).load(Ordering::Acquire);
            if flags == 0 {
                return val;
            }
            let (_, _, nresults) = unpack_cap_handle_counts(handle_counts);
            krt_cap_call_post_poll(vmctx, flags, val, nresults);
            val
        }
        FastCapOutcome::TrapCode(code) => {
            ctx.raise_trap_code(code);
            0
        }
        FastCapOutcome::Fallback => krt_cap_call_r_slow(vmctx, handle_counts, tid_op, a0, a1, a2),
    }
}

#[cold]
#[inline(never)]
unsafe fn krt_cap_call_post_poll(vmctx: *mut KernelVmCtx, flags: u64, val: i64, nresults: usize) {
    let ctx = &*vmctx;
    let holder = holder_of(ctx);
    run_poll_flags(vmctx, flags);
    if ctx.is_freeze() {
        let res = if nresults > 0 { vec![val] } else { Vec::new() };
        holder.set_completed_cap_results(res);
    } else if ctx.trap_code.load(Ordering::Relaxed) == 0 {
        finish_thunk_fuel(ctx, holder, &mut *ctx.fuel);
    }
}

#[cold]
#[inline(never)]
unsafe extern "C" fn krt_cap_call_r_slow(
    vmctx: *mut KernelVmCtx,
    handle_counts: u64,
    tid_op: u64,
    a0: i64,
    a1: i64,
    a2: i64,
) -> i64 {
    let (handle, nargs, nresults) = unpack_cap_handle_counts(handle_counts);
    let (type_id, op) = unpack_cap_tid_op(tid_op);
    let args_buf = [a0, a1, a2];
    let args = &args_buf[..nargs.min(MAX_FAST_CAP_ARGS)];
    let mut out = [0i64; 1];
    krt_cap_call_inner(
        vmctx,
        handle,
        type_id,
        op,
        args,
        out.as_mut_ptr(),
        nresults.min(1),
    );
    out[0]
}

/// Capability call thunk: 6 integer register arguments (`rdi..r9` on SysV) with a single combined
/// `[i64; MAX_CAP_ARGS]` caller frame slot (`buf`) carrying arguments in and results out, so the
/// validator verifies `buf` via `ArgTag::StackSlot` (#3212 / #2534). Used when `nargs > 3` or
/// `nresults > 1`; smaller calls go through [`krt_cap_call_r`].
unsafe extern "C" fn krt_cap_call(
    vmctx: *mut KernelVmCtx,
    buf: *mut i64,
    handle: i32,
    type_id: u32,
    op: u32,
    counts: u64,
) {
    let nargs = ((counts as u32) as usize).min(MAX_CAP_ARGS);
    let nresults = (((counts >> 32) as u32) as usize).min(MAX_CAP_ARGS);
    let mut args_copy = [core::mem::MaybeUninit::<i64>::uninit(); MAX_CAP_ARGS];
    match nargs {
        0 => {}
        1 => {
            args_copy[0].write(*buf);
        }
        2 => {
            args_copy[0].write(*buf);
            args_copy[1].write(*buf.add(1));
        }
        3 => {
            args_copy[0].write(*buf);
            args_copy[1].write(*buf.add(1));
            args_copy[2].write(*buf.add(2));
        }
        4 => {
            args_copy[0].write(*buf);
            args_copy[1].write(*buf.add(1));
            args_copy[2].write(*buf.add(2));
            args_copy[3].write(*buf.add(3));
        }
        _ => {
            core::ptr::copy_nonoverlapping(buf, args_copy.as_mut_ptr().cast::<i64>(), nargs);
        }
    }
    let args = core::slice::from_raw_parts(args_copy.as_ptr().cast::<i64>(), nargs);
    krt_cap_call_inner(vmctx, handle, type_id, op, args, buf, nresults);
}

std::thread_local! {
    static CURRENT_NATIVE_SETJMP_LIVE: core::cell::Cell<bool> = const { core::cell::Cell::new(false) };
}

/// True while a slow `krt_cap_call` is executing with a live native `setjmp` checkpoint on the
/// active Cranelift stack (`#2877`, `#3319`).
#[inline]
pub fn current_has_live_setjmp() -> bool {
    CURRENT_NATIVE_SETJMP_LIVE.with(|c| c.get())
}

/// Shared capability call driver backing both [`krt_cap_call`] and [`krt_cap_call_r_slow`]
/// (Invariant 15).
unsafe fn krt_cap_call_inner(
    vmctx: *mut KernelVmCtx,
    handle: i32,
    type_id: u32,
    op: u32,
    args: &[i64],
    res_ptr: *mut i64,
    nresults: usize,
) {
    let cap_sp_anchor: usize = 0;
    let _cap_sp_guard = CapCallSpGuard::enter((&cap_sp_anchor as *const usize) as usize);
    let ctx = &*vmctx;
    let res = if nresults == 0 {
        &mut []
    } else {
        core::slice::from_raw_parts_mut(res_ptr, nresults)
    };
    let mut fallback_tls = 0i64;
    let holder = holder_of(ctx);
    loop {
        let outcome = {
            let fuel = &mut *ctx.fuel;
            holder.unbank_for_bridge(fuel);
            let tls_ref = if ctx.carrier_tls.is_null() {
                &mut fallback_tls
            } else {
                &mut *ctx.carrier_tls
            };
            let depth = ctx.upcall_depth.load(Ordering::Relaxed);
            let live_sj = !ctx.setjmp_table.is_null()
                && !(&*(ctx.setjmp_table as *const KernelSetJmpTable)).is_empty();
            let prev_sj = CURRENT_NATIVE_SETJMP_LIVE.with(|c| c.replace(live_sj));
            struct ResetSj(bool);
            impl Drop for ResetSj {
                fn drop(&mut self) {
                    CURRENT_NATIVE_SETJMP_LIVE.with(|c| c.set(self.0));
                }
            }
            let _sj_guard = ResetSj(prev_sj);
            holder
                .bridge
                .cap_call(handle, type_id, op, args, res, depth, fuel, tls_ref)
        };
        match outcome {
            Ok(BridgeCapOutcome::Ready) => {
                // #3121 / #3285: deliver any synchronous self-raised signal, kill, freeze, or pause
                // armed by this host call before executing the next guest op.
                let flags = (*ctx.domain_poll).load(Ordering::Acquire);
                if flags != 0 {
                    run_poll_flags(vmctx, flags);
                    if ctx.is_freeze() {
                        holder.set_completed_cap_results(res.to_vec());
                        break;
                    }
                    if ctx.trap_code.load(Ordering::Relaxed) != 0 {
                        break;
                    }
                    finish_thunk_fuel(ctx, holder, &mut *ctx.fuel);
                } else {
                    let fuel = &mut *ctx.fuel;
                    if fuel.remaining > SAFEPOINT_POLL_STRIDE {
                        holder.clamp_fuel(fuel, false);
                    }
                }
                break;
            }
            Ok(BridgeCapOutcome::HostUnwind) => {
                ctx.raise_host_unwind();
                break;
            }
            Ok(BridgeCapOutcome::Freeze { completed_results }) => {
                if let Some(vals) = completed_results {
                    holder.set_completed_cap_results(vals);
                }
                ctx.raise_freeze();
                break;
            }
            Ok(BridgeCapOutcome::InvokeUnit {
                tramp,
                args_offset,
                got,
            }) => {
                if tramp == 0 || args_offset > args.len() {
                    ctx.raise_trap(Trap::CapFault);
                    break;
                }
                let target = &*(tramp as *const UnitInvokeTarget);
                if target.tramp.is_null() || target.callee.is_null() {
                    ctx.raise_trap(Trap::CapFault);
                    break;
                }
                struct InvokeUnitGuard {
                    vmctx: *mut KernelVmCtx,
                    saved_setjmp: *mut c_void,
                    saved_got: *const c_void,
                }
                impl Drop for InvokeUnitGuard {
                    fn drop(&mut self) {
                        unsafe {
                            (*self.vmctx).setjmp_table = self.saved_setjmp;
                            (*self.vmctx).got = self.saved_got;
                        }
                    }
                }
                let mut unit_setjmp = KernelSetJmpTable::new();
                let saved_setjmp = (*vmctx).setjmp_table;
                let saved_got = (*vmctx).got;
                (*vmctx).setjmp_table = (&mut unit_setjmp as *mut KernelSetJmpTable) as *mut c_void;
                (*vmctx).got = got.0;
                let _guard = InvokeUnitGuard {
                    vmctx,
                    saved_setjmp,
                    saved_got,
                };
                finish_thunk_fuel(ctx, holder, &mut *ctx.fuel);
                let unit_args = &args[args_offset..];
                let f: unsafe extern "C" fn(
                    *const i64,
                    *mut i64,
                    *mut u8,
                    *const c_void,
                    *mut i64,
                ) = core::mem::transmute(target.tramp);
                f(
                    unit_args.as_ptr(),
                    res_ptr,
                    ctx.mem_base,
                    target.callee as *const c_void,
                    vmctx as *mut i64,
                );
                if ctx.is_freeze() {
                    holder.mark_last_frame_jit_invoke();
                }
                break;
            }
            Ok(BridgeCapOutcome::Interrupted { upcall, restart }) => {
                if let Some((fi, arg, sp)) = upcall {
                    invoke_upcall(vmctx, fi, arg, sp);
                }
                if ctx.trap_code.load(Ordering::Acquire) != 0 {
                    break;
                }
                if restart {
                    continue;
                }
                if !res.is_empty() {
                    res[0] = temen_ir::errno::EINTR;
                }
                finish_thunk_fuel(ctx, holder, &mut *ctx.fuel);
                break;
            }
            Err(t) => {
                ctx.raise_trap(t);
                break;
            }
        }
    }
}

unsafe extern "C" fn krt_page_miss(vmctx: *mut KernelVmCtx, off: u64, len: u64, flags: u64) {
    let ctx = &*vmctx;
    let holder = holder_of(ctx);
    let fuel = &mut *ctx.fuel;
    holder.unbank_for_bridge(fuel);
    match holder.bridge.demand_page_miss(off, len, flags) {
        Ok(()) => finish_thunk_fuel(ctx, holder, fuel),
        Err(BridgeErr::Freeze | BridgeErr::FreezeCompleted(_)) => ctx.raise_freeze(),
        Err(BridgeErr::Trap(t)) => ctx.raise_trap(t),
    }
}

unsafe extern "C" fn krt_mem_copy(vmctx: *mut KernelVmCtx, dst: u64, src: u64, len: u64) {
    if len == 0 {
        return;
    }
    let ctx = &*vmctx;
    let mapped = ctx.mapped_bytes();
    let win = temen_mask::Window::with_mapped(ctx.mem_reserved.trailing_zeros() as u8, mapped);
    if win.span_checked(src, len).is_none() || src.checked_add(len).is_none_or(|e| e > mapped) {
        ctx.raise_trap(Trap::MemoryFault);
        return;
    }
    if !ctx.pages.is_null() {
        krt_page_miss(vmctx, src, len, 0);
        if ctx.trap_code.load(Ordering::Acquire) != 0 {
            return;
        }
    }
    if win.span_checked(dst, len).is_none() || dst.checked_add(len).is_none_or(|e| e > mapped) {
        ctx.raise_trap(Trap::MemoryFault);
        return;
    }
    if !ctx.pages.is_null() {
        krt_page_miss(vmctx, dst, len, crate::PAGE_MISS_WRITE);
        if ctx.trap_code.load(Ordering::Acquire) != 0 {
            return;
        }
    }
    // #3004: pre-check page protections across multi-page spans before writing any byte so a
    // mid-span read-only or unmapped page traps cleanly with zero partial writes (oracle parity).
    let page = mem::page_size() as u64;
    if !ctx.runtime_ctx.is_null() {
        let crosses = |off: u64| (off / page) != ((off + len - 1) / page);
        if crosses(src) || crosses(dst) {
            let holder = &*(ctx.runtime_ctx as *const KernelBridgeHolder);
            if holder.bridge.check_bulk_span(src, len, false).is_err()
                || holder.bridge.check_bulk_span(dst, len, true).is_err()
            {
                ctx.raise_trap(Trap::MemoryFault);
                return;
            }
        }
    }
    let w = crate::Window {
        base: ctx.mem_base,
        mapped,
        reserved: ctx.mem_reserved.max(page),
    };
    let mut acc = mem::Access::Copy {
        dst: ctx.mem_base.add(dst as usize),
        src: ctx.mem_base.add(src as usize),
        len: len as usize,
    };
    if !mem::try_access(&w, &mut acc) {
        ctx.raise_trap(Trap::MemoryFault);
    }
}

unsafe extern "C" fn krt_mem_fill(vmctx: *mut KernelVmCtx, dst: u64, val: i32, len: u64) {
    if len == 0 {
        return;
    }
    let ctx = &*vmctx;
    let mapped = ctx.mapped_bytes();
    let win = temen_mask::Window::with_mapped(ctx.mem_reserved.trailing_zeros() as u8, mapped);
    if win.span_checked(dst, len).is_none() || dst.checked_add(len).is_none_or(|e| e > mapped) {
        ctx.raise_trap(Trap::MemoryFault);
        return;
    }
    if !ctx.pages.is_null() {
        krt_page_miss(vmctx, dst, len, crate::PAGE_MISS_WRITE);
        if ctx.trap_code.load(Ordering::Acquire) != 0 {
            return;
        }
    }
    let page = mem::page_size() as u64;
    if !ctx.runtime_ctx.is_null() && (dst / page) != ((dst + len - 1) / page) {
        let holder = &*(ctx.runtime_ctx as *const KernelBridgeHolder);
        if holder.bridge.check_bulk_span(dst, len, true).is_err() {
            ctx.raise_trap(Trap::MemoryFault);
            return;
        }
    }
    let w = crate::Window {
        base: ctx.mem_base,
        mapped,
        reserved: ctx.mem_reserved.max(page),
    };
    let mut acc = mem::Access::Fill {
        dst: ctx.mem_base.add(dst as usize),
        val: val as u8,
        len: len as usize,
    };
    if !mem::try_access(&w, &mut acc) {
        ctx.raise_trap(Trap::MemoryFault);
    }
}

// ---- Per-Context `setjmp` / `longjmp` table (works across Root, OS threads, and KernelFibers) --

#[cfg(setjmp_rt)]
mod ksetjmp {
    use super::*;
    use std::cell::UnsafeCell;
    use std::os::raw::c_int;

    extern "C" {
        fn _setjmp(env: *mut c_void) -> c_int;
        fn _longjmp(env: *mut c_void, val: c_int) -> !;
    }

    pub(super) fn setjmp_addr() -> *const () {
        _setjmp as *const ()
    }

    #[repr(C, align(16))]
    struct JmpBufCell(UnsafeCell<[u8; 512]>);

    // SAFETY: Each `KernelSetJmpTable` is exclusively owned by a single `KernelVmCtx` (either
    // stack-local in `run_entry` or migrated exclusively with a `KernelFiber`).
    unsafe impl Send for JmpBufCell {}

    impl JmpBufCell {
        fn boxed() -> Box<Self> {
            Box::new(Self(UnsafeCell::new([0u8; 512])))
        }
        fn as_ptr(&self) -> *mut c_void {
            self.0.get().cast()
        }
    }

    thread_local! {
        static KSCRATCH: Box<JmpBufCell> = JmpBufCell::boxed();
    }

    struct Checkpoint {
        token: u64,
        fp: usize,
        upcall_depth: u32,
        got: *const c_void,
        env: Box<JmpBufCell>,
    }

    /// Per-Context checkpoint stack for `setjmp`/`longjmp`.
    pub(super) struct KernelSetJmpTable {
        slots: Vec<Checkpoint>,
        live: usize,
        /// Per-Context token counter (`#3042`): never leaks cross-domain counts and matches
        /// `OpOracle` and `Engine::Bytecode` (`temen_ir::SETJMP_INITIAL_TOKEN`).
        next_token: u64,
    }

    impl KernelSetJmpTable {
        pub(super) fn new() -> Self {
            Self {
                slots: Vec::new(),
                live: 0,
                next_token: temen_ir::SETJMP_INITIAL_TOKEN,
            }
        }

        pub(super) fn reset(&mut self) {
            self.live = 0;
            self.next_token = temen_ir::SETJMP_INITIAL_TOKEN;
        }

        pub(super) fn is_empty(&self) -> bool {
            self.live == 0
        }

        fn alloc_token(&mut self) -> u64 {
            let token = self.next_token;
            self.next_token = token.wrapping_add(1).max(1);
            token
        }

        fn push(
            &mut self,
            token: u64,
            fp: usize,
            upcall_depth: u32,
            got: *const c_void,
        ) -> *mut c_void {
            if self.live == self.slots.len() {
                self.slots.push(Checkpoint {
                    token,
                    fp,
                    upcall_depth,
                    got,
                    env: JmpBufCell::boxed(),
                });
            } else {
                let c = &mut self.slots[self.live];
                c.token = token;
                c.fp = fp;
                c.upcall_depth = upcall_depth;
                c.got = got;
            }
            self.live += 1;
            self.slots[self.live - 1].env.as_ptr()
        }

        fn leave(&mut self, fp: usize) {
            let deeper = self.slots[..self.live]
                .iter()
                .rev()
                .take_while(|c| c.fp <= fp)
                .count();
            self.live -= deeper;
        }
    }

    unsafe fn guest_store_u64(ctx: &KernelVmCtx, at: u64, val: u64) -> bool {
        let mapped = ctx.mapped_bytes();
        let guard = temen_ir::module_null_guard();
        if (guard > 0 && guard <= mapped && at < guard)
            || at.checked_add(8).is_none_or(|e| e > mapped)
            || ctx.mem_base.is_null()
        {
            ctx.raise_trap(Trap::MemoryFault);
            return false;
        }
        let page = mem::page_size() as u64;
        // `#3042`: pre-check writability of both pages when an 8-byte token straddles a page
        // boundary so a RW→RO straddling store traps cleanly with zero partial bytes written
        // (matching `OpOracle`, `Engine::Bytecode`, and `krt_mem_copy` `#3004`).
        if !ctx.runtime_ctx.is_null() && (at / page) != ((at + 7) / page) {
            let holder = &*(ctx.runtime_ctx as *const KernelBridgeHolder);
            if holder.bridge.check_bulk_span(at, 8, true).is_err() {
                ctx.raise_trap(Trap::MemoryFault);
                return false;
            }
        }
        let w = crate::Window {
            base: ctx.mem_base,
            mapped,
            reserved: ctx.mem_reserved.max(page),
        };
        let bytes = val.to_le_bytes();
        let mut acc = mem::Access::Copy {
            dst: ctx.mem_base.add(at as usize),
            src: bytes.as_ptr(),
            len: 8,
        };
        let ok = mem::try_access(&w, &mut acc);
        if !ok {
            ctx.raise_trap(Trap::MemoryFault);
        }
        ok
    }

    unsafe fn guest_load_u64(ctx: &KernelVmCtx, at: u64) -> Option<u64> {
        let mapped = ctx.mapped_bytes();
        let guard = temen_ir::module_null_guard();
        if (guard > 0 && guard <= mapped && at < guard)
            || at.checked_add(8).is_none_or(|e| e > mapped)
            || ctx.mem_base.is_null()
        {
            ctx.raise_trap(Trap::MemoryFault);
            return None;
        }
        let w = crate::Window {
            base: ctx.mem_base,
            mapped,
            reserved: ctx.mem_reserved.max(mem::page_size() as u64),
        };
        let mut bytes = [0u8; 8];
        let mut acc = mem::Access::Copy {
            dst: bytes.as_mut_ptr(),
            src: ctx.mem_base.add(at as usize),
            len: 8,
        };
        if !mem::try_access(&w, &mut acc) {
            ctx.raise_trap(Trap::MemoryFault);
            return None;
        }
        Some(u64::from_le_bytes(bytes))
    }

    pub(super) unsafe extern "C" fn krt_setjmp_slot(
        vmctx: *mut KernelVmCtx,
        fp: u64,
        buf: u64,
    ) -> *mut c_void {
        let ctx = &*vmctx;
        if ctx.setjmp_table.is_null() {
            ctx.raise_trap(Trap::Malformed);
            return KSCRATCH.with(|s| s.as_ptr());
        }
        let tbl = &mut *(ctx.setjmp_table as *mut KernelSetJmpTable);
        tbl.leave((fp as usize).saturating_sub(1));
        if tbl.live >= temen_ir::MAX_SETJMPS {
            ctx.raise_trap(Trap::StackOverflow);
            return KSCRATCH.with(|s| s.as_ptr());
        }
        let token = tbl.alloc_token();
        if !guest_store_u64(ctx, buf, token) {
            return KSCRATCH.with(|s| s.as_ptr());
        }
        tbl.push(
            token,
            fp as usize,
            ctx.upcall_depth.load(Ordering::Relaxed),
            ctx.got,
        )
    }

    pub(super) unsafe extern "C" fn krt_setjmp_leave(vmctx: *mut KernelVmCtx, fp: u64) {
        let ctx = &*vmctx;
        if !ctx.setjmp_table.is_null() {
            let tbl = &mut *(ctx.setjmp_table as *mut KernelSetJmpTable);
            tbl.leave(fp as usize);
        }
    }

    pub(super) unsafe extern "C" fn krt_longjmp(
        vmctx: *mut KernelVmCtx,
        fp: u64,
        buf: u64,
        val: c_int,
    ) {
        let ctx = &*vmctx;
        let Some(token) = guest_load_u64(ctx, buf) else {
            return;
        };
        if ctx.setjmp_table.is_null() {
            ctx.raise_trap(Trap::Malformed);
            return;
        }
        let tbl = &mut *(ctx.setjmp_table as *mut KernelSetJmpTable);
        let Some(idx) = tbl.slots[..tbl.live].iter().rposition(|c| c.token == token) else {
            ctx.raise_trap(Trap::Malformed);
            return;
        };
        let target_fp = tbl.slots[idx].fp;
        if target_fp < fp as usize {
            ctx.raise_trap(Trap::Malformed);
            return;
        }
        let target_upcall_depth = tbl.slots[idx].upcall_depth;
        let target_got = tbl.slots[idx].got;
        let env = tbl.slots[idx].env.as_ptr();
        tbl.leave(target_fp.saturating_sub(1));
        (*vmctx).got = target_got;
        let cur_upcall_depth = ctx.upcall_depth.load(Ordering::Relaxed);
        if cur_upcall_depth > target_upcall_depth {
            ctx.upcall_depth
                .store(target_upcall_depth, Ordering::Relaxed);
            for _ in 0..(cur_upcall_depth - target_upcall_depth) {
                super::bridge_of(ctx).on_upcall_finished();
            }
        }
        let rv = if val == 0 { 1 } else { val };
        _longjmp(env, rv);
    }
}

#[cfg(not(setjmp_rt))]
mod ksetjmp {
    pub(super) struct KernelSetJmpTable;
    impl KernelSetJmpTable {
        pub(super) fn new() -> Self {
            Self
        }
        pub(super) fn reset(&mut self) {}
        pub(super) fn is_empty(&self) -> bool {
            true
        }
    }
}

use ksetjmp::KernelSetJmpTable;

// ---- Cranelift lowering ------------------------------------------------------------------------

#[inline]
fn clif_ty(t: ValType) -> Result<Type, KernelCompileError> {
    match t {
        ValType::I32 | ValType::Cap => Ok(I32),
        ValType::I64 | ValType::Ref => Ok(I64),
        ValType::F32 => Ok(F32),
        ValType::F64 => Ok(F64),
        ValType::V128 => Ok(I8X16),
    }
}

#[inline]
fn mem_flags() -> MemFlags {
    let mut mf = MemFlags::new();
    mf.set_endianness(Endianness::Little);
    mf.set_alias_region(Some(cranelift_codegen::ir::AliasRegion::Heap));
    mf
}

#[inline]
fn width_ty(width: u32) -> Type {
    match width {
        1 => I8,
        2 => I16,
        4 => I32,
        _ => I64,
    }
}

fn func_sig(m: &IrModule, ty: u32) -> Result<&FuncType, KernelCompileError> {
    match m.types.get(ty as usize) {
        Some(TypeEntry::Func(ft)) => Ok(ft),
        _ => Err(KernelCompileError::InvalidTypeRef(ty)),
    }
}

struct HostThunks {
    fuel_refill: FuncId,
    freeze_begin_frame: FuncId,
    freeze_frame: FuncId,
    futex_wait: FuncId,
    futex_notify: FuncId,
    thread_spawn: FuncId,
    thread_join: FuncId,
    fiber_new: FuncId,
    fiber_resume: FuncId,
    fiber_suspend: FuncId,
    cap_call: FuncId,
    cap_call_r: FuncId,
    mem_copy: FuncId,
    mem_fill: FuncId,
    page_miss: FuncId,
    lazy_compile: FuncId,
    #[cfg(setjmp_rt)]
    setjmp_slot: FuncId,
    #[cfg(setjmp_rt)]
    setjmp_leave: FuncId,
    #[cfg(setjmp_rt)]
    longjmp: FuncId,
    #[cfg(setjmp_rt)]
    setjmp: FuncId,
    trap_capture: Option<FuncId>,
}

struct LocalThunks {
    fuel_refill: FuncRef,
    freeze_begin_frame: FuncRef,
    freeze_frame: FuncRef,
    futex_wait: FuncRef,
    futex_notify: FuncRef,
    thread_spawn: FuncRef,
    thread_join: FuncRef,
    fiber_new: FuncRef,
    fiber_resume: FuncRef,
    fiber_suspend: FuncRef,
    cap_call: FuncRef,
    cap_call_r: FuncRef,
    mem_copy: FuncRef,
    mem_fill: FuncRef,
    page_miss: FuncRef,
    lazy_compile: FuncRef,
    #[cfg(setjmp_rt)]
    setjmp_slot: FuncRef,
    #[cfg(setjmp_rt)]
    setjmp_leave: FuncRef,
    #[cfg(setjmp_rt)]
    longjmp: FuncRef,
    #[cfg(setjmp_rt)]
    setjmp: FuncRef,
    trap_capture: Option<FuncRef>,
}

/// Compile a verified [`IrModule`] into a [`CompiledKernelModule`] using `bound_mode`.
pub fn compile_kernel_module(
    m: &IrModule,
    bound_mode: BoundMode,
) -> Result<CompiledKernelModule, KernelCompileError> {
    compile_kernel_module_opts(m, bound_mode, false)
}

/// Compile a verified [`IrModule`] with explicit `freezable` toggle (used by benchmarks to compare
/// cold-path `TRAP_FREEZE` frame-capture stubs against non-freezable codegen, `#3319`).
/// Power-of-two virtual reservation (`8 GiB`, `1 << 33`) guaranteed to cover any `ExtendI32U`
/// (`0..=u32::MAX`) plus any 32-bit static offset + width (`<= 16`), allowing `in_window` elision
/// of 100% of wasm32-style memory checks with zero `validate::x86` changes (`#3412`).
pub const GUARDED_U32_RESERVED_LOG2: u8 = 33;

/// Consolidated compile options for [`compile_kernel_module_with_opts`] (Invariant 15).
#[derive(Clone, Copy)]
pub struct KernelCompileOpts<'a> {
    pub bound_mode: BoundMode,
    pub demand_paged: bool,
    pub freezable: bool,
    /// When `true` (and no debug info / PIC / guest-JIT unit / `CodeDir` hit applies), defer
    /// lowering and compiling each guest function until its first invocation (D76 / `#3411`).
    pub lazy: bool,
    /// Optional guaranteed minimum runtime virtual reservation (`log2`, clamped to `>= size_log2`
    /// and `<= 40`). When `>= 33` (8 GiB), `in_window` elides all `ExtendI32U` accesses (`#3412`).
    pub min_reserved_log2: Option<u8>,
    /// Optional override for the runnable module's declared linear-memory `size_log2` (`#3478`),
    /// allowing wire-backed runs with `RunConfig::memory_size_log2` to stay on the zero-AST path.
    pub memory_size_log2: Option<u8>,
    pub code_dir: Option<&'a crate::CodeDir>,
    pub precomputed_digest: Option<[u8; 32]>,
    /// Optional pre-wrapped `Arc<IrModule>` pointing to the same module being compiled (`#2825`).
    /// When present (and matching the `&IrModule` argument), avoids cloning the entire IR AST
    /// into `CompiledKernelModule::source_module` and `LazyFuncSource::Ast`.
    pub module_arc: Option<&'a Arc<IrModule>>,
    /// Cranelift optimization level (`Speed` by default; `None` for `#3417` Slice 0 / `#3581`).
    pub opt_level: crate::JitOptLevel,
    /// Optional per-phase compile-time accumulators (`#3581`). Zero overhead when `None`.
    pub phase_timings: Option<&'a crate::CompilePhaseTimings>,
}

impl Default for KernelCompileOpts<'_> {
    fn default() -> Self {
        Self {
            bound_mode: BoundMode::DynamicVmCtx,
            demand_paged: false,
            freezable: true,
            lazy: false,
            min_reserved_log2: None,
            memory_size_log2: None,
            code_dir: None,
            precomputed_digest: None,
            module_arc: None,
            opt_level: crate::JitOptLevel::Speed,
            phase_timings: None,
        }
    }
}

/// Returns `true` when `m` declares linear memory (`size_log2 <= 32`) and contains at least one
/// memory access whose address operand is directly zero-extended from `i32` (`ExtendI32U`,
/// typical of wasm32 modules), so raising `min_reserved` to [`GUARDED_U32_RESERVED_LOG2`] elides
/// its bounds checks (`#3412`).
pub fn module_uses_u32_mem_addrs(m: &IrModule) -> bool {
    let Some(mem) = m.memory.as_ref() else {
        return false;
    };
    if mem.size_log2 > 32 {
        return false;
    }
    for f in &m.funcs {
        let mut flags: Vec<bool> = Vec::new();
        for blk in &f.blocks {
            flags.resize(flags.len() + blk.params.len(), false);
            for inst in f.insts_of(blk) {
                let addr_idx = match inst {
                    Inst::Load { addr, .. }
                    | Inst::Store { addr, .. }
                    | Inst::AtomicLoad { addr, .. }
                    | Inst::AtomicStore { addr, .. }
                    | Inst::AtomicRmw { addr, .. }
                    | Inst::AtomicCmpxchg { addr, .. } => Some(*addr),
                    _ => None,
                };
                if let Some(a) = addr_idx {
                    if flags.get(a as usize).copied().unwrap_or(false) {
                        return true;
                    }
                }
                let nres = temen_verify::inst_result_count(inst, m);
                let produces_u32 = matches!(
                    inst,
                    Inst::Convert {
                        op: ConvOp::ExtendI32U,
                        ..
                    }
                );
                for _ in 0..nres {
                    flags.push(produces_u32);
                }
            }
        }
    }
    false
}

/// Compile a verified [`IrModule`] using consolidated [`KernelCompileOpts`] (Invariant 15).
pub fn compile_kernel_module_with_opts(
    m: &IrModule,
    opts: KernelCompileOpts<'_>,
) -> Result<CompiledKernelModule, KernelCompileError> {
    let (compiled, replayed) = compile_kernel_unit_inner_with_arc(
        ModuleInput::Borrowed(m, opts.module_arc),
        opts.bound_mode,
        0,
        None,
        opts.demand_paged,
        opts.code_dir,
        opts.precomputed_digest,
        None,
        opts.freezable,
        opts.min_reserved_log2,
        opts.lazy,
        None,
        opts.opt_level,
        opts.phase_timings,
    )?;
    if !replayed {
        crate::record_module_compile();
    }
    Ok(compiled)
}

/// Compile a verified [`IrModule`] lazily (D76 / `#3411`): guest functions are lowered,
/// compiled, and validated on first invocation rather than upfront.
pub fn compile_kernel_module_lazy(
    m: &IrModule,
    bound_mode: BoundMode,
) -> Result<CompiledKernelModule, KernelCompileError> {
    compile_kernel_module_with_opts(
        m,
        KernelCompileOpts {
            bound_mode,
            lazy: true,
            ..Default::default()
        },
    )
}

fn compute_min_reserved(
    memory: Option<&temen_ir::Memory>,
    unit_id: u32,
    is_pic: bool,
    min_reserved_log2: Option<u8>,
) -> u64 {
    if unit_id == 0 && !is_pic {
        let baked_reserved = memory
            .and_then(|mem| 1u64.checked_shl(u32::from(mem.size_log2)))
            .unwrap_or(0);
        let override_bytes = min_reserved_log2
            .filter(|_| memory.is_some())
            .map(|l| 1u64 << l.min(40))
            .unwrap_or(0);
        baked_reserved.max(override_bytes)
    } else {
        0
    }
}

#[allow(clippy::too_many_arguments)]
fn compute_kernel_cache_key(
    digest: &[u8; 32],
    bound_mode: BoundMode,
    freezable: bool,
    is_pic: bool,
    lazy_active: bool,
    demand_paged: bool,
    min_reserved: u64,
    opt_level: crate::JitOptLevel,
) -> [u8; 32] {
    let mode_tag = match bound_mode {
        BoundMode::DynamicVmCtx => 0,
        BoundMode::BakedImmediate => 1,
    } | if freezable { 2 } else { 0 }
        | if is_pic { 4 } else { 0 }
        | if lazy_active { 8 } else { 0 }
        | match opt_level {
            crate::JitOptLevel::Speed => 0,
            crate::JitOptLevel::None => 16,
        };
    crate::code_dir::kernel_key(
        digest,
        mode_tag,
        demand_paged,
        mem::page_size() as u64,
        mem::trailing_guard() as u64,
        min_reserved,
    )
}

/// Scan, streaming-verify without building a full IR AST (`#3416`), and compile a v17
/// wire-encoded runnable module (`#3470`).
///
/// When `opts.code_dir` hits on the wire digest (trusted owner-only `0o700` checksummed &
/// binary-stamped cache whose entry was written only after full verification succeeded), upfront
/// full-module body verification is skipped; metadata verification (`verify_scanned_meta`) and
/// fail-closed machine-code validation (`validate::define_checked`) still run unconditionally.
pub fn compile_kernel_module_from_wire(
    wire: Arc<[u8]>,
    opts: KernelCompileOpts<'_>,
) -> Result<CompiledKernelModule, KernelCompileError> {
    compile_kernel_from_wire_inner(wire, false, opts)
}

/// Scan, streaming-verify without building a full IR AST, and compile a v17 wire-encoded Stage 4
/// PIC shared library (`.temeno` or runnable `.temen` used as a PIC unit, `#3470`).
///
/// On a warm `CodeDir` hit carrying cached `pic_facts` (`PicLayout` + `pic_unit_flags`), skips
/// both full-module body verification and the `scan_pic_facts` body pass, replays validated
/// machine code directly, and populates `pic_meta.{unit_digest, raw_unit_ir}` with zero IR
/// re-encoding.
pub fn compile_kernel_library_from_wire(
    wire: Arc<[u8]>,
    opts: KernelCompileOpts<'_>,
) -> Result<CompiledKernelModule, KernelCompileError> {
    compile_kernel_from_wire_inner(wire, true, opts)
}

struct WireStub {
    stub_module: IrModule,
    stub_link_unit: Option<temen_ir::LinkUnit>,
    body_spans: Vec<(usize, usize)>,
    sym_blob_span: (usize, usize),
    sym_ends: Vec<u32>,
    total_body_bytes: usize,
    object: bool,
}

fn build_wire_stub(
    wire: &Arc<[u8]>,
    scanned: temen_encode::ScannedModule<'_>,
    is_library: bool,
) -> WireStub {
    let base_addr = wire.as_ptr() as usize;
    let total_body_bytes = scanned.body_bytes();
    let object = scanned.object;
    let sym_blob_span = scanned.sym_blob_span;
    let body_spans: Vec<(usize, usize)> = scanned
        .bodies
        .iter()
        .map(|b| {
            let lo = (b.as_ptr() as usize).saturating_sub(base_addr);
            (lo, lo.saturating_add(b.len()))
        })
        .collect();
    let stub_funcs: Vec<Func> = scanned.stub_funcs();
    let stub_link_unit = is_library.then(|| temen_ir::LinkUnit {
        module: IrModule::default(),
        exports: scanned
            .exports
            .iter()
            .map(|e| (e.name.clone(), e.func))
            .collect(),
        data_exports: scanned.data_exports.clone(),
    });
    let sym_ends = scanned.syms.into_ends();
    let stub_module = IrModule {
        data_ptrs: scanned.data_ptrs,
        data_funcrefs: scanned.data_funcrefs,
        data_funcref_slots: scanned.data_funcref_slots,
        tls: scanned.tls,
        funcs: stub_funcs,
        memory: scanned.memory,
        data: scanned.data,
        imports: scanned.imports,
        exports: scanned.exports,
        data_exports: scanned.data_exports,
        impl_exports: scanned.impl_exports,
        types: scanned.types,
        debug_info: scanned.debug_info,
    };
    WireStub {
        stub_module,
        stub_link_unit,
        body_spans,
        sym_blob_span,
        sym_ends,
        total_body_bytes,
        object,
    }
}

fn scan_wire(
    bytes: &[u8],
    is_library: bool,
) -> Result<temen_encode::ScannedModule<'_>, KernelCompileError> {
    let s = if is_library {
        temen_encode::scan_unit(bytes)
    } else {
        temen_encode::scan_module(bytes)
    };
    s.map_err(|e| KernelCompileError::Backend(format!("wire scan: {e:?}")))
}

fn compile_kernel_from_wire_inner(
    wire: Arc<[u8]>,
    is_library: bool,
    opts: KernelCompileOpts<'_>,
) -> Result<CompiledKernelModule, KernelCompileError> {
    let bound_mode = if is_library {
        BoundMode::DynamicVmCtx
    } else {
        opts.bound_mode
    };
    let demand_paged = !is_library && opts.demand_paged;
    let min_reserved_log2 = if is_library {
        None
    } else {
        opts.min_reserved_log2
    };

    let memory_override = if is_library {
        None
    } else {
        opts.memory_size_log2
    };
    let mut scanned = scan_wire(&wire, is_library)?;
    let mem_overridden = if let Some(size_log2) = memory_override {
        let changed = scanned.memory.map(|m| m.size_log2) != Some(size_log2);
        scanned.memory = Some(temen_ir::Memory { size_log2 });
        changed
    } else {
        false
    };
    temen_verify::verify_scanned_meta(&scanned)
        .map_err(|e| KernelCompileError::Backend(format!("wire verify: {e:?}")))?;

    let has_debug = scanned
        .debug_info
        .as_ref()
        .is_some_and(|di| !di.locs.is_empty() || !di.vars.is_empty());
    let use_wire_lazy = opts.lazy && !has_debug && scanned.func_count() > 0;
    let base_digest = opts.precomputed_digest.or_else(|| {
        if is_library {
            Some(temen_encode::link_unit_wire_digest(
                &wire,
                scanned.exports.iter().map(|e| (e.name.as_str(), e.func)),
                &scanned.data_exports,
            ))
        } else {
            opts.code_dir.map(|_| temen_encode::digest256(&wire))
        }
    });
    let digest = match (base_digest, mem_overridden, memory_override) {
        (Some(d), true, Some(size_log2)) => {
            let mut buf = [0u8; 41];
            buf[..32].copy_from_slice(&d);
            buf[32..40].copy_from_slice(b"mem_log2");
            buf[40] = size_log2;
            Some(temen_encode::digest256(&buf))
        }
        (d, _, _) => d,
    };

    // Warm `CodeDir` fast path (`#3470`): when an owner-only, checksummed, binary-stamped
    // `CodeDir` entry already exists for this exact wire digest + compile shape, full-module
    // body verification already passed before that entry was written. Replay directly without
    // re-verifying or scanning every function body; if replay rejects the entry for any reason,
    // fall through fail-closed to full verification and recompilation below.
    let can_skip_verify_on_hit = !has_debug && (use_wire_lazy || is_library);
    let preloaded = if can_skip_verify_on_hit {
        if let (Some(dir), Some(d)) = (opts.code_dir, digest) {
            let min_reserved =
                compute_min_reserved(scanned.memory.as_ref(), 0, is_library, min_reserved_log2);
            let key = compute_kernel_cache_key(
                &d,
                bound_mode,
                opts.freezable,
                is_library,
                use_wire_lazy,
                demand_paged,
                min_reserved,
                opts.opt_level,
            );
            dir.load(&key).filter(|emitted| {
                emitted.func_count() == scanned.func_count()
                    && (!is_library || emitted.pic_facts.is_some())
            })
        } else {
            None
        }
    } else {
        None
    };

    let scanned = if let Some(emitted) = preloaded {
        let pic_facts = emitted.pic_facts.clone();
        let WireStub {
            stub_module,
            stub_link_unit,
            body_spans,
            sym_blob_span,
            sym_ends,
            total_body_bytes,
            object,
        } = build_wire_stub(&wire, scanned, is_library);
        match compile_kernel_unit_checked(
            ModuleInput::OwnedWire(Box::new(stub_module)),
            bound_mode,
            0,
            None,
            demand_paged,
            opts.code_dir,
            digest,
            stub_link_unit.as_ref(),
            opts.freezable,
            min_reserved_log2,
            use_wire_lazy,
            Some(WireLazySource {
                wire: Arc::clone(&wire),
                body_spans,
                sym_blob_span,
                sym_ends,
                total_body_bytes,
                object,
                preloaded_emitted: Some(emitted),
                precomputed_pic_facts: pic_facts,
                require_replay: true,
            }),
            opts.opt_level,
            opts.phase_timings,
        )? {
            CompileUnitResult::Compiled(compiled, _replayed) => {
                let mut compiled = *compiled;
                if let (true, Some(ref mut pm), Some(d)) =
                    (is_library, compiled.pic_meta.as_mut(), digest)
                {
                    pm.unit_digest = d;
                    pm.raw_unit_ir = wire;
                }
                return Ok(compiled);
            }
            CompileUnitResult::ReplayRejected => {
                // Corrupt/incompatible cache entry: re-scan and fall through to fail-closed full
                // verification + fresh compile below.
                let mut rescan = scan_wire(&wire, is_library)?;
                if let Some(size_log2) = memory_override {
                    rescan.memory = Some(temen_ir::Memory { size_log2 });
                }
                rescan
            }
        }
    } else {
        scanned
    };

    // Cold / miss / uncached path: full fail-closed parallel streaming verification before any
    // lowering or `CodeDir` persistence.
    temen_verify::verify_scanned_module(&scanned)
        .map_err(|e| KernelCompileError::Backend(format!("wire verify: {e:?}")))?;

    if !use_wire_lazy {
        let mut m = scanned
            .decode_all()
            .map_err(|e| KernelCompileError::Backend(format!("wire decode: {e:?}")))?;
        if let Some(size_log2) = memory_override {
            m.memory = Some(temen_ir::Memory { size_log2 });
        }
        if is_library {
            let exports = m.exports.iter().map(|e| (e.name.clone(), e.func)).collect();
            let data_exports = m.data_exports.clone();
            let unit = temen_ir::LinkUnit {
                module: m,
                exports,
                data_exports,
            };
            let mut compiled = compile_kernel_library_with_opts(
                &unit,
                KernelCompileOpts {
                    precomputed_digest: digest,
                    ..opts
                },
            )?;
            if let (Some(ref mut pm), Some(d)) = (compiled.pic_meta.as_mut(), digest) {
                pm.unit_digest = d;
                pm.raw_unit_ir = wire;
            }
            return Ok(compiled);
        }
        let m_arc = Arc::new(m);
        return compile_kernel_module_with_opts(
            &m_arc,
            KernelCompileOpts {
                precomputed_digest: digest,
                module_arc: Some(&m_arc),
                ..opts
            },
        );
    }

    let pic_facts = if is_library {
        Some(
            scanned
                .scan_pic_facts()
                .map_err(|e| KernelCompileError::Backend(format!("wire pic scan: {e:?}")))?,
        )
    } else {
        None
    };
    let WireStub {
        stub_module,
        stub_link_unit,
        body_spans,
        sym_blob_span,
        sym_ends,
        total_body_bytes,
        object,
    } = build_wire_stub(&wire, scanned, is_library);

    let (mut compiled, replayed) = compile_kernel_unit_inner_with_arc(
        ModuleInput::OwnedWire(Box::new(stub_module)),
        bound_mode,
        0,
        None,
        demand_paged,
        opts.code_dir,
        digest,
        stub_link_unit.as_ref(),
        opts.freezable,
        min_reserved_log2,
        true,
        Some(WireLazySource {
            wire: Arc::clone(&wire),
            body_spans,
            sym_blob_span,
            sym_ends,
            total_body_bytes,
            object,
            preloaded_emitted: None,
            precomputed_pic_facts: pic_facts,
            require_replay: false,
        }),
        opts.opt_level,
        opts.phase_timings,
    )?;
    if let (true, Some(ref mut pm), Some(d)) = (is_library, compiled.pic_meta.as_mut(), digest) {
        pm.unit_digest = d;
        pm.raw_unit_ir = wire;
    }
    if !replayed {
        crate::record_module_compile();
    }
    Ok(compiled)
}

/// Like [`compile_kernel_module`], with an explicit `freezable` toggle (`#3411`).
pub fn compile_kernel_module_freezable(
    m: &IrModule,
    bound_mode: BoundMode,
    freezable: bool,
) -> Result<CompiledKernelModule, KernelCompileError> {
    compile_kernel_module_with_opts(
        m,
        KernelCompileOpts {
            bound_mode,
            freezable,
            ..Default::default()
        },
    )
}

/// Compile a verified [`IrModule`] with optional §2.2 `demand_paged` inline access-table checks
/// (Invariant 15: single codegen path).
pub fn compile_kernel_module_opts(
    m: &IrModule,
    bound_mode: BoundMode,
    demand_paged: bool,
) -> Result<CompiledKernelModule, KernelCompileError> {
    compile_kernel_module_with_opts(
        m,
        KernelCompileOpts {
            bound_mode,
            demand_paged,
            ..Default::default()
        },
    )
}

/// Like [`compile_kernel_module_opts`], additionally reading/writing validated machine code from
/// an on-disk [`crate::CodeDir`] (temen#2452): a cache hit validates every replayed function via
/// `validate::check_bytes` + `validate::define_checked` and skips Cranelift compilation (without
/// bumping [`crate::module_compiles`]).
pub fn compile_kernel_module_cached(
    m: &IrModule,
    bound_mode: BoundMode,
    demand_paged: bool,
    code_dir: Option<&crate::CodeDir>,
) -> Result<CompiledKernelModule, KernelCompileError> {
    compile_kernel_module_with_opts(
        m,
        KernelCompileOpts {
            bound_mode,
            demand_paged,
            code_dir,
            ..Default::default()
        },
    )
}

/// Like [`compile_kernel_module_cached`], accepting an explicit `freezable` toggle (`#3411`) and
/// an optional `precomputed_digest` (`#3415`) so callers that already hashed the wire module
/// (e.g. `CodeCache`) avoid re-encoding `m` on `CodeDir` lookups.
pub fn compile_kernel_module_cached_with_opts(
    m: &IrModule,
    bound_mode: BoundMode,
    demand_paged: bool,
    freezable: bool,
    code_dir: Option<&crate::CodeDir>,
    precomputed_digest: Option<[u8; 32]>,
) -> Result<CompiledKernelModule, KernelCompileError> {
    compile_kernel_module_with_opts(
        m,
        KernelCompileOpts {
            bound_mode,
            demand_paged,
            freezable,
            lazy: false,
            min_reserved_log2: None,
            memory_size_log2: None,
            code_dir,
            precomputed_digest,
            module_arc: None,
            ..Default::default()
        },
    )
}

/// Compile a verified object-dialect [`temen_ir::LinkUnit`] **once** into a position-independent
/// [`CompiledKernelModule`] (`BoundMode::DynamicVmCtx` + `KernelVmCtx.got` PIC lowering, `#3192`).
///
/// The returned artifact carries zero per-domain state and can be linked into arbitrarily many
/// domains via [`KernelFnTable::new_linked`] with zero recompilation.
pub fn compile_kernel_library(
    unit: &temen_ir::LinkUnit,
) -> Result<CompiledKernelModule, KernelCompileError> {
    compile_kernel_library_cached(unit, None, None)
}

/// Like [`compile_kernel_library`], additionally consulting an on-disk [`crate::CodeDir`] so a
/// later process replays validated PIC machine code without invoking Cranelift (`#3450`).
pub fn compile_kernel_library_cached(
    unit: &temen_ir::LinkUnit,
    code_dir: Option<&crate::CodeDir>,
    precomputed_digest: Option<[u8; 32]>,
) -> Result<CompiledKernelModule, KernelCompileError> {
    compile_kernel_library_with_opts(
        unit,
        KernelCompileOpts {
            code_dir,
            precomputed_digest,
            ..Default::default()
        },
    )
}

/// Like [`compile_kernel_library_cached`], compiling and validating each guest function on demand
/// (D76 lazy PIC + sparse `CodeDir` persistence, `#3458`).
pub fn compile_kernel_library_lazy_cached(
    unit: &temen_ir::LinkUnit,
    code_dir: Option<&crate::CodeDir>,
    precomputed_digest: Option<[u8; 32]>,
) -> Result<CompiledKernelModule, KernelCompileError> {
    compile_kernel_library_with_opts(
        unit,
        KernelCompileOpts {
            lazy: true,
            code_dir,
            precomputed_digest,
            ..Default::default()
        },
    )
}

/// Compile a Stage 4 PIC [`temen_ir::LinkUnit`] with explicit [`KernelCompileOpts`] (`freezable`,
/// `lazy`, `code_dir`, `precomputed_digest`; `#3467`, Invariant 15).
pub fn compile_kernel_library_with_opts(
    unit: &temen_ir::LinkUnit,
    opts: KernelCompileOpts<'_>,
) -> Result<CompiledKernelModule, KernelCompileError> {
    let (compiled, replayed) = compile_kernel_unit_inner(
        &unit.module,
        BoundMode::DynamicVmCtx,
        0,
        None,
        false,
        opts.code_dir,
        opts.precomputed_digest,
        Some(unit),
        opts.freezable,
        None,
        opts.lazy,
        None,
    )?;
    if !replayed {
        crate::record_module_compile();
    }
    Ok(compiled)
}

/// Compile a verified base module (`unit_id == 0`) or §22 guest-JIT unit (`unit_id >= 1`) into a
/// [`CompiledKernelModule`], validating every function fail-closed through `validate::define_checked`.
///
/// When `ref_func_slots` is `Some`, `Inst::RefFunc { func }` lowers to `ref_func_slots[func]`
/// (the unit's reserved slots in the domain's [`KernelFnTable`], DESIGN.md §22 "Unit-own funcrefs").
pub fn compile_kernel_unit(
    m: &IrModule,
    bound_mode: BoundMode,
    unit_id: u32,
    ref_func_slots: Option<&[u32]>,
) -> Result<CompiledKernelModule, KernelCompileError> {
    let (compiled, _) = compile_kernel_unit_inner(
        m,
        bound_mode,
        unit_id,
        ref_func_slots,
        false,
        None,
        None,
        None,
        true,
        None,
        false,
        None,
    )?;
    Ok(compiled)
}

/// Single signature table for every `krt_*` host thunk, shared by `compile_kernel_unit_inner` and
/// `CodeDir` `EmittedCode::{fits_with, replay_with}` (INVARIANTS #15).
///
/// The cold unified safepoint thunk (`krt_fuel_refill` -> [`krt_safepoint_slow`]) uses
/// `CallConv::PreserveAll` via a single process-global trampoline ([`safepoint_trampoline`]) so
/// loop-live XMM/GP registers are never clobbered or forced into callee-saved prologues (#3285).
fn kernel_thunk_sig(name: &str, c_cc: CallConv) -> Option<Signature> {
    let (cc, params, rets): (CallConv, &[Type], &[Type]) = match name {
        "krt_fuel_refill" => (CallConv::PreserveAll, &[I64], &[]),
        "krt_freeze_begin_frame" => (CallConv::PreserveAll, &[I64, I64, I64], &[]),
        "krt_freeze_frame" => (CallConv::PreserveAll, &[I64, I64, I64, I64], &[]),
        "krt_futex_wait" => (c_cc, &[I64, I64, I64, I32, I64], &[I32]),
        "krt_futex_notify" => (c_cc, &[I64, I64, I32], &[I32]),
        "krt_thread_spawn" => (c_cc, &[I64, I64, I64, I64], &[I32]),
        "krt_thread_join" => (c_cc, &[I64, I32, I64], &[I64]),
        "krt_fiber_new" => (c_cc, &[I64, I32, I64], &[I64]),
        "krt_fiber_resume" => (c_cc, &[I64, I64, I64, I32, I64], &[I32]),
        "krt_fiber_suspend" => (c_cc, &[I64, I64], &[I64]),
        "krt_cap_call" => (c_cc, &[I64, I64, I32, I32, I32, I64], &[]),
        "krt_cap_call_r" => (c_cc, &[I64, I64, I64, I64, I64, I64], &[I64]),
        "krt_mem_copy" => (c_cc, &[I64, I64, I64, I64], &[]),
        "krt_mem_fill" => (c_cc, &[I64, I64, I32, I64], &[]),
        "krt_page_miss" => (c_cc, &[I64, I64, I64, I64], &[]),
        "krt_lazy_compile" => (c_cc, &[I64, I32], &[]),
        #[cfg(setjmp_rt)]
        "krt_setjmp_slot" => (c_cc, &[I64, I64, I64], &[I64]),
        #[cfg(setjmp_rt)]
        "krt_setjmp_leave" => (c_cc, &[I64, I64], &[]),
        #[cfg(setjmp_rt)]
        "krt_longjmp" => (c_cc, &[I64, I64, I64, I32], &[]),
        #[cfg(setjmp_rt)]
        "krt_libc_setjmp" => (c_cc, &[I64], &[I32]),
        "krt_trap_capture" => (c_cc, &[I64], &[]),
        _ => return None,
    };
    let mut sig = Signature::new(cc);
    for &p in params {
        sig.params.push(AbiParam::new(p));
    }
    for &r in rets {
        sig.returns.push(AbiParam::new(r));
    }
    Some(sig)
}

/// Process-global `CallConv::PreserveAll` trampolines wrapping [`krt_safepoint_slow`],
/// [`krt_freeze_begin_frame`], and [`krt_freeze_frame`].
/// Keeps JIT hot paths free of caller-saved XMM/GP clobbers and callee-saved prologue spills at
/// every IR safepoint and cold `TRAP_FREEZE` capture stub while forwarding to normal `extern "C"`
/// Rust thunks (`#3285`, `#3319`, `#3458`). Validated via `validate::define_checked`.
struct OwnedPreserveAllTrampolines {
    _jit: crate::code_ranges::NewModule,
    fuel_refill: *const u8,
    freeze_begin_frame: *const u8,
    freeze_frame: *const u8,
}

// SAFETY: `_jit` holds finalized immutable machine code for `'static`; all three pointers point
// into `_jit` and remain valid for the life of the process.
unsafe impl Send for OwnedPreserveAllTrampolines {}
unsafe impl Sync for OwnedPreserveAllTrampolines {}

fn preserve_all_trampolines() -> Result<(*const u8, *const u8, *const u8), KernelCompileError> {
    static TRAMPOLINES: std::sync::OnceLock<OwnedPreserveAllTrampolines> =
        std::sync::OnceLock::new();
    if let Some(t) = TRAMPOLINES.get() {
        return Ok((t.fuel_refill, t.freeze_begin_frame, t.freeze_frame));
    }
    let isa = crate::jit_isa().map_err(|e| KernelCompileError::Backend(format!("{e:?}")))?;
    let mut builder = JITBuilder::with_isa(isa, cranelift_module::default_libcall_names());
    builder.symbol("krt_safepoint_slow_c", krt_safepoint_slow as *const u8);
    builder.symbol(
        "krt_freeze_begin_frame_c",
        krt_freeze_begin_frame as *const u8,
    );
    builder.symbol("krt_freeze_frame_c", krt_freeze_frame as *const u8);
    let mut jit = crate::code_ranges::arena_module_sized(builder, 256 << 10)
        .map_err(|e| KernelCompileError::Backend(format!("{e:?}")))?;
    let c_cc = jit.isa().default_call_conv();
    let backend = |e: cranelift_module::ModuleError| KernelCompileError::Backend(e.to_string());
    let map_jit_err = |e: crate::JitError| match e {
        crate::JitError::Rejected(msg) => KernelCompileError::Rejected(msg),
        crate::JitError::Backend(msg) => KernelCompileError::Backend(msg),
        other => KernelCompileError::Backend(format!("{other:?}")),
    };

    let specs: &[(&str, &str, usize)] = &[
        ("krt_safepoint_slow_c", "krt_safepoint_preserve_all", 1),
        (
            "krt_freeze_begin_frame_c",
            "krt_freeze_begin_frame_preserve_all",
            3,
        ),
        ("krt_freeze_frame_c", "krt_freeze_frame_preserve_all", 4),
    ];
    let mut pairs = Vec::with_capacity(specs.len());
    for &(c_name, pa_name, nargs) in specs {
        let mut c_sig = Signature::new(c_cc);
        let mut pa_sig = Signature::new(CallConv::PreserveAll);
        for _ in 0..nargs {
            c_sig.params.push(AbiParam::new(I64));
            pa_sig.params.push(AbiParam::new(I64));
        }
        let c_id = jit
            .declare_function(c_name, Linkage::Import, &c_sig)
            .map_err(backend)?;
        let pa_id = jit
            .declare_function(pa_name, Linkage::Local, &pa_sig)
            .map_err(backend)?;
        pairs.push((c_id, pa_id, pa_sig));
    }

    let contracts = kernel_callee_contracts(&jit);
    let callee = |id: u32| contracts.get(id as usize).copied().flatten();
    let mut ctx = jit.make_context();
    let mut fb_ctx = FunctionBuilderContext::new();
    for &(c_id, pa_id, ref pa_sig) in &pairs {
        jit.clear_context(&mut ctx);
        ctx.func.signature = pa_sig.clone();
        let target = jit.declare_func_in_func(c_id, &mut ctx.func);
        {
            let mut b = FunctionBuilder::new(&mut ctx.func, &mut fb_ctx);
            let entry = b.create_block();
            b.append_block_params_for_function_params(entry);
            b.switch_to_block(entry);
            b.seal_block(entry);
            let args: Vec<Value> = b.block_params(entry).to_vec();
            b.ins().call(target, &args);
            b.ins().return_(&[]);
            b.finalize();
        }
        let checked = crate::validate::compile_verified(
            jit.isa(),
            &mut ctx,
            pa_id,
            crate::validate::Entry::Host,
            &callee,
            None,
        )
        .map_err(map_jit_err)?;
        crate::validate::define_checked(&mut jit, pa_id, &checked).map_err(map_jit_err)?;
    }

    jit.finalize_definitions().map_err(backend)?;
    let fuel_refill = jit.get_finalized_function(pairs[0].1);
    let freeze_begin_frame = jit.get_finalized_function(pairs[1].1);
    let freeze_frame = jit.get_finalized_function(pairs[2].1);
    let built = OwnedPreserveAllTrampolines {
        _jit: jit,
        fuel_refill,
        freeze_begin_frame,
        freeze_frame,
    };
    let t = TRAMPOLINES.get_or_init(|| built);
    Ok((t.fuel_refill, t.freeze_begin_frame, t.freeze_frame))
}

struct PicLowerInfo {
    layout: temen_ir::PicLayout,
    data_sym_idx: std::collections::HashMap<(String, bool), usize>,
    ref_sym_idx: std::collections::HashMap<String, usize>,
    call_sym_idx: std::collections::HashMap<u32, usize>,
}

impl PicLowerInfo {
    fn from_layout(layout: temen_ir::PicLayout) -> Self {
        let data_sym_idx = layout
            .data_syms
            .iter()
            .enumerate()
            .map(|(i, k)| (k.clone(), i))
            .collect();
        let ref_sym_idx = layout
            .ref_syms
            .iter()
            .enumerate()
            .map(|(i, k)| (k.clone(), i))
            .collect();
        let call_sym_idx = layout
            .call_syms
            .iter()
            .enumerate()
            .map(|(i, &imp)| (imp, i))
            .collect();
        Self {
            layout,
            data_sym_idx,
            ref_sym_idx,
            call_sym_idx,
        }
    }
}

/// Conservative code-arena size estimate for `m` so tiny modules reserve 256 KiB rather than
/// 256 MiB (`#3414`, `#3006`) while large modules scale smoothly up to `code_ranges::ARENA`.
/// Lazy modules add one page per function because Cranelift's `ArenaMemoryProvider` freezes a
/// page-aligned segment on each incremental `finalize_definitions()` call (`#3411`).
fn estimate_arena_bytes(
    m: &IrModule,
    freezable: bool,
    lazy: bool,
    wire_body_bytes: Option<usize>,
) -> usize {
    let mut total_insts: usize = 0;
    let mut table_arms: usize = 0;
    for f in &m.funcs {
        for b in &f.blocks {
            total_insts = total_insts.saturating_add(b.insts.len() + 1);
            if let temen_ir::Terminator::BrTable { targets, .. } = &b.term {
                table_arms = table_arms.saturating_add(targets.len());
            }
        }
    }
    let per_inst = if freezable { 768 } else { 320 };
    let wire_est = wire_body_bytes.map_or(0, |b| b.saturating_mul(if freezable { 96 } else { 48 }));
    let lazy_pad = if lazy {
        m.funcs.len().saturating_mul(mem::page_size())
    } else {
        0
    };
    let est = (256usize << 10)
        .saturating_add(total_insts.saturating_mul(per_inst))
        .saturating_add(wire_est)
        .saturating_add(table_arms.saturating_mul(64))
        .saturating_add(m.funcs.len().saturating_mul(4096))
        .saturating_add(lazy_pad);
    let capped = est.min(crate::code_ranges::ARENA);
    capped
        .next_power_of_two()
        .clamp(256 << 10, crate::code_ranges::ARENA)
}

/// Shared single-function lowering + validation helper used by both eager compilation and D76
/// lazy per-function compilation (Invariant 15, `#3411`).
#[allow(clippy::too_many_arguments)]
fn compile_one_guest_func(
    m: &IrModule,
    idx: usize,
    f: &Func,
    func_ids: &[FuncId],
    host: &HostThunks,
    bound_mode: BoundMode,
    baked_reserved: u64,
    min_reserved: u64,
    demand_pages: u64,
    unit_id: u32,
    ref_func_slots: Option<&[u32]>,
    pic_info: Option<&PicLowerInfo>,
    srcloc_map: Option<&SrcLocsMap>,
    var_labels: Option<&VarLabelsMap>,
    freezable: bool,
    lazy: bool,
    has_pic_callees: bool,
    guest: &crate::validate::Guest<'_>,
    callee: &(impl Fn(u32) -> Option<crate::validate::Contract> + Sync),
    ctx: &mut cranelift_codegen::Context,
    fb_ctx: &mut FunctionBuilderContext,
    decls: &cranelift_module::ModuleDeclarations,
    isa: &dyn cranelift_codegen::isa::TargetIsa,
    phase_timings: Option<&crate::CompilePhaseTimings>,
) -> Result<crate::validate::CheckedCode<'static>, KernelCompileError> {
    let t_lower = phase_timings.map(|_| std::time::Instant::now());
    ctx.clear();
    ctx.func.signature = kernel_sig(&f.params, &f.results)?;
    if var_labels.is_some() {
        ctx.func.collect_debug_info();
    }

    let local_thunks = LocalThunks {
        fuel_refill: declare_func_in_func_ro(decls, host.fuel_refill, &mut ctx.func),
        freeze_begin_frame: declare_func_in_func_ro(decls, host.freeze_begin_frame, &mut ctx.func),
        freeze_frame: declare_func_in_func_ro(decls, host.freeze_frame, &mut ctx.func),
        futex_wait: declare_func_in_func_ro(decls, host.futex_wait, &mut ctx.func),
        futex_notify: declare_func_in_func_ro(decls, host.futex_notify, &mut ctx.func),
        thread_spawn: declare_func_in_func_ro(decls, host.thread_spawn, &mut ctx.func),
        thread_join: declare_func_in_func_ro(decls, host.thread_join, &mut ctx.func),
        fiber_new: declare_func_in_func_ro(decls, host.fiber_new, &mut ctx.func),
        fiber_resume: declare_func_in_func_ro(decls, host.fiber_resume, &mut ctx.func),
        fiber_suspend: declare_func_in_func_ro(decls, host.fiber_suspend, &mut ctx.func),
        cap_call: declare_func_in_func_ro(decls, host.cap_call, &mut ctx.func),
        cap_call_r: declare_func_in_func_ro(decls, host.cap_call_r, &mut ctx.func),
        mem_copy: declare_func_in_func_ro(decls, host.mem_copy, &mut ctx.func),
        mem_fill: declare_func_in_func_ro(decls, host.mem_fill, &mut ctx.func),
        page_miss: declare_func_in_func_ro(decls, host.page_miss, &mut ctx.func),
        lazy_compile: declare_func_in_func_ro(decls, host.lazy_compile, &mut ctx.func),
        #[cfg(setjmp_rt)]
        setjmp_slot: declare_func_in_func_ro(decls, host.setjmp_slot, &mut ctx.func),
        #[cfg(setjmp_rt)]
        setjmp_leave: declare_func_in_func_ro(decls, host.setjmp_leave, &mut ctx.func),
        #[cfg(setjmp_rt)]
        longjmp: declare_func_in_func_ro(decls, host.longjmp, &mut ctx.func),
        #[cfg(setjmp_rt)]
        setjmp: declare_func_in_func_ro(decls, host.setjmp, &mut ctx.func),
        trap_capture: host
            .trap_capture
            .map(|id| declare_func_in_func_ro(decls, id, &mut ctx.func)),
    };
    let local_funcs = declare_direct_callees(
        decls,
        f,
        func_ids,
        &mut ctx.func,
        lazy.then_some(idx as u32),
    );

    lower_func(
        m,
        idx as u32,
        f,
        &local_funcs,
        &local_thunks,
        bound_mode,
        baked_reserved,
        min_reserved,
        demand_pages,
        unit_id,
        ref_func_slots,
        pic_info,
        srcloc_map,
        var_labels,
        freezable,
        lazy,
        has_pic_callees,
        &mut ctx.func,
        fb_ctx,
    )?;
    if let (Some(pt), Some(t0)) = (phase_timings, t_lower) {
        pt.lower_ns.fetch_add(
            t0.elapsed().as_nanos() as u64,
            std::sync::atomic::Ordering::Relaxed,
        );
    }

    let sret_n = uses_sret(&f.results).then_some(f.results.len() as u32);
    crate::validate::compile_verified_timed(
        isa,
        ctx,
        func_ids[idx],
        crate::validate::Entry::Guest(guest),
        callee,
        sret_n,
        phase_timings.map(|pt| &pt.cranelift_ns),
        phase_timings.map(|pt| &pt.validate_ns),
    )
    .map_err(|e| match e {
        crate::JitError::Rejected(msg) => KernelCompileError::Rejected(msg),
        crate::JitError::Backend(msg) => KernelCompileError::Backend(msg),
        other => KernelCompileError::Backend(format!("{other:?}")),
    })
}

struct WireLazySource {
    wire: Arc<[u8]>,
    body_spans: Vec<(usize, usize)>,
    sym_blob_span: (usize, usize),
    sym_ends: Vec<u32>,
    total_body_bytes: usize,
    object: bool,
    preloaded_emitted: Option<crate::code_dir::EmittedCode>,
    precomputed_pic_facts: Option<(temen_ir::PicLayout, u8)>,
    /// When true, upfront full-module body verification was skipped because `preloaded_emitted`
    /// came from a matching `CodeDir` entry; if replay fails for any reason, return
    /// `CompileUnitResult::ReplayRejected` instead of compiling an unverified module.
    require_replay: bool,
}

enum CompileUnitResult {
    Compiled(Box<CompiledKernelModule>, bool),
    ReplayRejected,
}

enum ModuleInput<'a> {
    Borrowed(&'a IrModule, Option<&'a Arc<IrModule>>),
    OwnedWire(Box<IrModule>),
}

impl<'a> ModuleInput<'a> {
    #[inline]
    fn as_ref(&self) -> &IrModule {
        match self {
            ModuleInput::Borrowed(m, _) => m,
            ModuleInput::OwnedWire(m) => m,
        }
    }
}

/// Format `<prefix><idx>` into a fixed stack buffer with zero heap allocation.
#[inline]
fn fmt_indexed_name<'a>(prefix: &[u8], idx: usize, buf: &'a mut [u8; 32]) -> &'a str {
    let plen = prefix.len();
    buf[..plen].copy_from_slice(prefix);
    let mut digits = [0u8; 20];
    let mut n = idx;
    let mut d = 0usize;
    loop {
        digits[d] = b'0' + (n % 10) as u8;
        d += 1;
        n /= 10;
        if n == 0 {
            break;
        }
    }
    for i in 0..d {
        buf[plen + i] = digits[d - 1 - i];
    }
    // SAFETY: `prefix` is ASCII and `digits` are `'0'..='9'`.
    unsafe { core::str::from_utf8_unchecked(&buf[..plen + d]) }
}

#[allow(clippy::too_many_arguments)]
fn compile_kernel_unit_inner(
    m: &IrModule,
    bound_mode: BoundMode,
    unit_id: u32,
    ref_func_slots: Option<&[u32]>,
    demand_paged: bool,
    code_dir: Option<&crate::CodeDir>,
    precomputed_digest: Option<[u8; 32]>,
    pic_unit: Option<&temen_ir::LinkUnit>,
    freezable: bool,
    min_reserved_log2: Option<u8>,
    lazy: bool,
    wire_source: Option<WireLazySource>,
) -> Result<(CompiledKernelModule, bool), KernelCompileError> {
    compile_kernel_unit_inner_with_arc(
        ModuleInput::Borrowed(m, None),
        bound_mode,
        unit_id,
        ref_func_slots,
        demand_paged,
        code_dir,
        precomputed_digest,
        pic_unit,
        freezable,
        min_reserved_log2,
        lazy,
        wire_source,
        crate::JitOptLevel::Speed,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
fn compile_kernel_unit_inner_with_arc(
    module_input: ModuleInput<'_>,
    bound_mode: BoundMode,
    unit_id: u32,
    ref_func_slots: Option<&[u32]>,
    demand_paged: bool,
    code_dir: Option<&crate::CodeDir>,
    precomputed_digest: Option<[u8; 32]>,
    pic_unit: Option<&temen_ir::LinkUnit>,
    freezable: bool,
    min_reserved_log2: Option<u8>,
    lazy: bool,
    wire_source: Option<WireLazySource>,
    opt_level: crate::JitOptLevel,
    phase_timings: Option<&crate::CompilePhaseTimings>,
) -> Result<(CompiledKernelModule, bool), KernelCompileError> {
    match compile_kernel_unit_checked(
        module_input,
        bound_mode,
        unit_id,
        ref_func_slots,
        demand_paged,
        code_dir,
        precomputed_digest,
        pic_unit,
        freezable,
        min_reserved_log2,
        lazy,
        wire_source,
        opt_level,
        phase_timings,
    )? {
        CompileUnitResult::Compiled(c, r) => Ok((*c, r)),
        CompileUnitResult::ReplayRejected => Err(KernelCompileError::Backend(
            "unexpected CodeDir replay rejection".into(),
        )),
    }
}

#[allow(clippy::too_many_arguments)]
fn compile_kernel_unit_checked(
    module_input: ModuleInput<'_>,
    bound_mode: BoundMode,
    unit_id: u32,
    ref_func_slots: Option<&[u32]>,
    demand_paged: bool,
    code_dir: Option<&crate::CodeDir>,
    precomputed_digest: Option<[u8; 32]>,
    pic_unit: Option<&temen_ir::LinkUnit>,
    freezable: bool,
    min_reserved_log2: Option<u8>,
    lazy: bool,
    mut wire_source: Option<WireLazySource>,
    opt_level: crate::JitOptLevel,
    phase_timings: Option<&crate::CompilePhaseTimings>,
) -> Result<CompileUnitResult, KernelCompileError> {
    let m = module_input.as_ref();
    let has_pic_callees = if wire_source.is_some() {
        true
    } else {
        module_may_have_pic_callees(m, pic_unit.is_some(), unit_id)
    };
    let wire_body_bytes = wire_source.as_ref().map(|ws| ws.total_body_bytes);
    let preloaded_emitted = wire_source
        .as_mut()
        .and_then(|ws| ws.preloaded_emitted.take());
    let precomputed_pic_facts = wire_source
        .as_mut()
        .and_then(|ws| ws.precomputed_pic_facts.take());
    let require_replay = wire_source.as_ref().is_some_and(|ws| ws.require_replay);
    let isa =
        crate::jit_isa_for(opt_level).map_err(|e| KernelCompileError::Backend(format!("{e:?}")))?;
    let (fuel_refill_tramp, freeze_begin_tramp, freeze_frame_tramp) = preserve_all_trampolines()?;

    let mut builder = JITBuilder::with_isa(isa, cranelift_module::default_libcall_names());
    for (name, ptr) in crate::libcalls() {
        builder.symbol(name, ptr);
    }
    builder.symbol("krt_fuel_refill", fuel_refill_tramp);
    builder.symbol("krt_freeze_begin_frame", freeze_begin_tramp);
    builder.symbol("krt_freeze_frame", freeze_frame_tramp);
    builder.symbol("krt_futex_wait", krt_futex_wait as *const u8);
    builder.symbol("krt_futex_notify", krt_futex_notify as *const u8);
    builder.symbol("krt_thread_spawn", krt_thread_spawn as *const u8);
    builder.symbol("krt_thread_join", krt_thread_join as *const u8);
    builder.symbol("krt_fiber_new", krt_fiber_new as *const u8);
    builder.symbol("krt_fiber_resume", krt_fiber_resume as *const u8);
    builder.symbol("krt_fiber_suspend", krt_fiber_suspend as *const u8);
    builder.symbol("krt_cap_call", krt_cap_call as *const u8);
    builder.symbol("krt_cap_call_r", krt_cap_call_r as *const u8);
    builder.symbol("krt_mem_copy", krt_mem_copy as *const u8);
    builder.symbol("krt_mem_fill", krt_mem_fill as *const u8);
    builder.symbol("krt_page_miss", krt_page_miss as *const u8);
    builder.symbol("krt_lazy_compile", krt_lazy_compile as *const u8);
    #[cfg(setjmp_rt)]
    {
        builder.symbol("krt_setjmp_slot", ksetjmp::krt_setjmp_slot as *const u8);
        builder.symbol("krt_setjmp_leave", ksetjmp::krt_setjmp_leave as *const u8);
        builder.symbol("krt_longjmp", ksetjmp::krt_longjmp as *const u8);
        builder.symbol("krt_libc_setjmp", ksetjmp::setjmp_addr() as *const u8);
    }
    if let Some(addr) = crate::trap_capture_addr() {
        builder.symbol("krt_trap_capture", addr as *const u8);
    }

    let mut jit = crate::code_ranges::arena_module_sized(
        builder,
        estimate_arena_bytes(m, freezable, lazy, wire_body_bytes),
    )
    .map_err(|e| KernelCompileError::Backend(format!("{e:?}")))?;
    let c_cc = jit.isa().default_call_conv();

    let decl_host = |jit: &mut JITModule, name: &str| -> Result<FuncId, KernelCompileError> {
        let sig = kernel_thunk_sig(name, c_cc)
            .ok_or_else(|| KernelCompileError::Backend(format!("unknown kernel thunk {name}")))?;
        jit.declare_function(name, Linkage::Import, &sig)
            .map_err(|e| KernelCompileError::Backend(e.to_string()))
    };

    let trap_capture = if m.debug_info.as_ref().is_some_and(|di| !di.locs.is_empty())
        && crate::trap_capture_addr().is_some()
    {
        Some(decl_host(&mut jit, "krt_trap_capture")?)
    } else {
        None
    };

    let host = HostThunks {
        fuel_refill: decl_host(&mut jit, "krt_fuel_refill")?,
        freeze_begin_frame: decl_host(&mut jit, "krt_freeze_begin_frame")?,
        freeze_frame: decl_host(&mut jit, "krt_freeze_frame")?,
        futex_wait: decl_host(&mut jit, "krt_futex_wait")?,
        futex_notify: decl_host(&mut jit, "krt_futex_notify")?,
        thread_spawn: decl_host(&mut jit, "krt_thread_spawn")?,
        thread_join: decl_host(&mut jit, "krt_thread_join")?,
        fiber_new: decl_host(&mut jit, "krt_fiber_new")?,
        fiber_resume: decl_host(&mut jit, "krt_fiber_resume")?,
        fiber_suspend: decl_host(&mut jit, "krt_fiber_suspend")?,
        cap_call: decl_host(&mut jit, "krt_cap_call")?,
        cap_call_r: decl_host(&mut jit, "krt_cap_call_r")?,
        mem_copy: decl_host(&mut jit, "krt_mem_copy")?,
        mem_fill: decl_host(&mut jit, "krt_mem_fill")?,
        page_miss: decl_host(&mut jit, "krt_page_miss")?,
        lazy_compile: decl_host(&mut jit, "krt_lazy_compile")?,
        #[cfg(setjmp_rt)]
        setjmp_slot: decl_host(&mut jit, "krt_setjmp_slot")?,
        #[cfg(setjmp_rt)]
        setjmp_leave: decl_host(&mut jit, "krt_setjmp_leave")?,
        #[cfg(setjmp_rt)]
        longjmp: decl_host(&mut jit, "krt_longjmp")?,
        #[cfg(setjmp_rt)]
        setjmp: decl_host(&mut jit, "krt_libc_setjmp")?,
        trap_capture,
    };

    // Declare all guest functions with `CallConv::Tail` and hidden param 0 = `vmctx: I64`
    // (plus param 1 = `sret: I64` return-area pointer when `results.len() > MAX_REG_RESULTS`),
    // while simultaneously canonicalizing and deduplicating their entry-trampoline signatures
    // (`TrampSigKey`) and caching Cranelift `Signature` objects across functions (`#2825`).
    let mut func_ids: Vec<FuncId> = Vec::with_capacity(m.funcs.len());
    let mut type_ids: Vec<TypeId> = Vec::with_capacity(m.funcs.len());
    let mut func_arities: Vec<(u16, u8)> = Vec::with_capacity(m.funcs.len());
    let mut func_tramp_sig: Vec<u32> = Vec::with_capacity(m.funcs.len());
    let mut v128_slot_counts: std::collections::HashMap<u32, (u16, u16)> =
        std::collections::HashMap::new();
    let mut sig_to_idx: std::collections::HashMap<TrampSigKey, usize> =
        std::collections::HashMap::new();
    let mut sig_tramp_keys: Vec<TrampSigKey> = Vec::new();
    let mut sig_cached_clif: Vec<Signature> = Vec::new();
    let mut scratch_key = TrampSigKey {
        params: Vec::new(),
        reg_results: Some(Vec::new()),
    };
    let mut name_buf = [0u8; 32];
    let slot_count = |tys: &[ValType]| -> u16 {
        tys.iter()
            .map(|&t| if t == ValType::V128 { 2u16 } else { 1u16 })
            .sum()
    };

    for (idx, f) in m.funcs.iter().enumerate() {
        if uses_sret(&f.results) && f.results.contains(&ValType::V128) {
            return Err(KernelCompileError::Unsupported(
                "v128 in a many-result signature",
            ));
        }
        scratch_key.fill_from(&f.params, &f.results);
        let si = match sig_to_idx.get(&scratch_key).copied() {
            Some(si) => si,
            None => {
                let si = sig_tramp_keys.len();
                let owned_key = scratch_key.clone();
                let clif_sig = kernel_sig_from_tramp_key(&owned_key)?;
                sig_to_idx.insert(owned_key.clone(), si);
                sig_tramp_keys.push(owned_key);
                sig_cached_clif.push(clif_sig);
                si
            }
        };
        let id = jit
            .declare_function(
                fmt_indexed_name(b"kf_", idx, &mut name_buf),
                Linkage::Local,
                &sig_cached_clif[si],
            )
            .map_err(|e| KernelCompileError::Backend(e.to_string()))?;
        func_ids.push(id);
        type_ids.push(TypeId::of_sig(&f.params, &f.results));
        func_arities.push((f.params.len() as u16, f.results.len() as u8));
        let has_v128 = f.params.contains(&ValType::V128) || f.results.contains(&ValType::V128);
        if has_v128 {
            func_tramp_sig.push((si as u32) | V128_TRAMP_FLAG);
            v128_slot_counts.insert(idx as u32, (slot_count(&f.params), slot_count(&f.results)));
        } else {
            func_tramp_sig.push(si as u32);
        }
    }

    let (pic_info, pic_unit_flags_val): (Option<PicLowerInfo>, u8) = match pic_unit {
        Some(_) => {
            if let Some((layout, flags)) = precomputed_pic_facts {
                (Some(PicLowerInfo::from_layout(layout)), flags)
            } else {
                (
                    Some(PicLowerInfo::from_layout(temen_ir::PicLayout::from_module(
                        m,
                    ))),
                    temen_ir::pic_unit_flags(m),
                )
            }
        }
        None => (None, 0),
    };
    let mut pic_cap_thunk_ids: Vec<FuncId> = Vec::new();
    if let Some(ref pi) = pic_info {
        for (ci, &imp_idx) in pi.layout.call_syms.iter().enumerate() {
            let ft = m
                .import_op_sig(imp_idx, 0)
                .ok_or(KernelCompileError::InvalidTypeRef(imp_idx))?;
            let sig = kernel_sig(&ft.params, &ft.results)?;
            let id = jit
                .declare_function(&format!("kpic_cap_{ci}"), Linkage::Local, &sig)
                .map_err(|e| KernelCompileError::Backend(e.to_string()))?;
            pic_cap_thunk_ids.push(id);
        }
    }

    let baked_reserved: u64 = m
        .memory
        .as_ref()
        .and_then(|mem| 1u64.checked_shl(u32::from(mem.size_log2)))
        .unwrap_or(0);

    // Build validator contracts for all declared functions (16 `krt_*` host thunks + guest
    // functions) and the module's `validate::Guest` facts (#3212).
    let table_len = m.funcs.len().max(1).next_power_of_two();
    let demand_pages: u64 = if demand_paged {
        let page = mem::page_size() as u64;
        m.memory.as_ref().map_or(0, |mc| {
            1u64.checked_shl(u32::from(mc.size_log2))
                .unwrap_or(0)
                .div_ceil(page)
        })
    } else {
        0
    };
    let contracts = kernel_callee_contracts(&jit);
    let callee = |id: u32| contracts.get(id as usize).copied().flatten();
    let type_contracts = kernel_type_contracts(m, &type_ids)?;
    let pic_call_sigs: Vec<u32> = if let Some(ref pi) = pic_info {
        if crate::validate::gathers_facts() {
            let mut sigs = Vec::with_capacity(pi.layout.call_syms.len());
            for &imp_idx in &pi.layout.call_syms {
                let ft = m
                    .import_op_sig(imp_idx, 0)
                    .ok_or(KernelCompileError::InvalidTypeRef(imp_idx))?;
                let hash = TypeId::of_func_type(ft).0;
                let idx = type_contracts
                    .hashes
                    .iter()
                    .position(|&h| h == hash)
                    .ok_or(KernelCompileError::InvalidTypeRef(imp_idx))?;
                sigs.push(idx as u32);
            }
            sigs
        } else {
            Vec::new()
        }
    } else {
        Vec::new()
    };
    let min_reserved = compute_min_reserved(
        m.memory.as_ref(),
        unit_id,
        pic_unit.is_some(),
        min_reserved_log2,
    );
    let window = m.memory.as_ref().map(|_| crate::validate::WindowLayout {
        mask: baked_reserved.saturating_sub(1),
        guard_offset: baked_reserved.max(mem::page_size() as u64),
        min_reserved,
        pages: demand_pages,
    });
    let guest = crate::validate::Guest {
        abi: crate::validate::Abi::Kernel {
            dynamic_window: bound_mode == BoundMode::DynamicVmCtx,
        },
        window,
        table: table_len as u64,
        types: &type_contracts.contracts,
        own: &type_contracts.own,
        type_hashes: &type_contracts.hashes,
        got: pic_info.as_ref().map(|pi| crate::validate::GotLayout {
            total_bytes: pi.layout.total_bytes(),
            call_start: pi.layout.call_syms_byte_start(),
            call_sigs: &pic_call_sigs,
        }),
    };
    let map_jit_err = |e: crate::JitError| match e {
        crate::JitError::Rejected(msg) => KernelCompileError::Rejected(msg),
        crate::JitError::Backend(msg) => KernelCompileError::Backend(msg),
        other => KernelCompileError::Backend(format!("{other:?}")),
    };

    let srcloc_map: Option<std::collections::HashMap<(u32, u32, u32), u32>> =
        m.debug_info.as_ref().and_then(|di| {
            if di.locs.is_empty() {
                return None;
            }
            let mut map = std::collections::HashMap::with_capacity(di.locs.len());
            for (li, l) in di.locs.iter().enumerate() {
                map.entry((l.func, l.block, l.inst)).or_insert(li as u32);
            }
            Some(map)
        });
    type RawFuncSrcLocs = (u32, Vec<(u32, u32, u32)>);
    let mut raw_srclocs: Vec<RawFuncSrcLocs> = Vec::new();
    type VarLabelMap = std::collections::HashMap<u32, Vec<(u32, u32)>>;
    type VarLocRanges = Vec<(u32, u32, crate::VarMachineLoc)>;
    type RawVarLocs = Vec<(u32, Vec<(u32, VarLocRanges)>)>;
    let mut var_meta: Vec<(u32, String, Option<u32>)> = Vec::new();
    let mut var_label_map: VarLabelMap = std::collections::HashMap::new();
    if let Some(di) = m.debug_info.as_ref() {
        for v in &di.vars {
            let values: Vec<u32> = match &v.loc {
                temen_ir::VarLoc::Ssa { value } => vec![*value],
                temen_ir::VarLoc::SsaList(locs) => locs.iter().map(|l| l.value).collect(),
                _ => continue,
            };
            let label = var_meta.len() as u32;
            var_meta.push((v.func, v.name.clone(), v.type_id));
            let entry = var_label_map.entry(v.func).or_default();
            for value in values {
                entry.push((value, label));
            }
        }
    }
    let var_labels = (!var_label_map.is_empty()).then_some(&var_label_map);
    let mut raw_var_locs: RawVarLocs = Vec::new();

    let mut fb_ctx = FunctionBuilderContext::new();

    // Declare signature-deduplicated C-ABI entry trampolines matching `mem::Entry` (`#3415`,
    // `#2825`): arg 3 carries the target guest function's `code_ptr`, so every function sharing
    // a canonical `TrampSigKey` shares one trampoline (`ktramp_sig_{si}`). Eager modules compile
    // all trampolines in parallel; lazy modules compile each signature on its first host entry.
    let mut tramp_sig = Signature::new(c_cc);
    for _ in 0..5 {
        tramp_sig.params.push(AbiParam::new(I64));
    }
    let mut sig_tramp_ids: Vec<FuncId> = Vec::with_capacity(sig_tramp_keys.len());
    for si in 0..sig_tramp_keys.len() {
        let tid = jit
            .declare_function(
                fmt_indexed_name(b"ktramp_sig_", si, &mut name_buf),
                Linkage::Local,
                &tramp_sig,
            )
            .map_err(|e| KernelCompileError::Backend(e.to_string()))?;
        sig_tramp_ids.push(tid);
    }

    let lazy_active = lazy
        && unit_id == 0
        && ref_func_slots.is_none()
        && srcloc_map.is_none()
        && var_labels.is_none()
        && !m.funcs.is_empty();

    let kept_slot: Option<(&crate::CodeDir, [u8; 32])> = code_dir.and_then(|dir| {
        if unit_id != 0 || ref_func_slots.is_some() || srcloc_map.is_some() || var_labels.is_some()
        {
            return None;
        }
        let digest = precomputed_digest.unwrap_or_else(|| {
            if pic_unit.is_some() {
                temen_encode::digest256(&temen_encode::encode_unit(m))
            } else {
                temen_encode::digest256(&temen_encode::encode_module(m))
            }
        });
        let key = compute_kernel_cache_key(
            &digest,
            bound_mode,
            freezable,
            pic_unit.is_some(),
            lazy_active,
            demand_paged,
            min_reserved,
            opt_level,
        );
        Some((dir, key))
    });

    let sret_for = |i: usize| {
        m.funcs
            .get(i)
            .and_then(|f| uses_sret(&f.results).then_some(f.results.len() as u32))
    };
    let resolve_krt = |name: &str| kernel_thunk_sig(name, c_cc);
    let mut defined_spans: Vec<(FuncId, usize)> =
        Vec::with_capacity(func_ids.len() + sig_tramp_ids.len());
    let mut code_bytes: usize = 0;
    let mut lazy_cached: Option<crate::code_dir::EmittedCode> = None;
    let mut lazy_replayed: Vec<bool> = Vec::new();
    let mut lazy_replayed_tramps: Vec<bool> = Vec::new();
    let mut lazy_replayed_count: usize = 0;
    let mut lazy_dirty = false;
    let loaded_emitted =
        preloaded_emitted.or_else(|| kept_slot.and_then(|(dir, key)| dir.load(&key)));
    let replayed = if let Some(emitted) =
        loaded_emitted.filter(|code| code.fits_with(&func_ids, &sig_tramp_ids, &resolve_krt))
    {
        if lazy_active {
            let batch = emitted
                .replay_lazy_populated(
                    &mut jit,
                    &func_ids,
                    &sig_tramp_ids,
                    &resolve_krt,
                    &guest,
                    &callee,
                    &sret_for,
                )
                .map_err(map_jit_err)?;
            if let Some(batch) = batch {
                code_bytes = code_bytes
                    .saturating_add(batch.tramp_bytes)
                    .saturating_add(batch.func_bytes);
                lazy_replayed_tramps = vec![false; sig_tramp_ids.len()];
                for (ti, len) in batch.replayed_tramps {
                    lazy_replayed_tramps[ti] = true;
                    defined_spans.push((sig_tramp_ids[ti], len));
                }
                lazy_replayed = vec![false; m.funcs.len()];
                lazy_replayed_count = batch.replayed_funcs.len();
                for (fi, len) in batch.replayed_funcs {
                    lazy_replayed[fi] = true;
                    defined_spans.push((func_ids[fi], len));
                }
                lazy_cached = Some(emitted);
                true
            } else {
                false
            }
        } else {
            let replayed_bytes = emitted
                .replay_with(
                    &mut jit,
                    &func_ids,
                    &sig_tramp_ids,
                    &resolve_krt,
                    &guest,
                    &callee,
                    &sret_for,
                )
                .map_err(map_jit_err)?;
            if let Some(bytes) = replayed_bytes {
                code_bytes = code_bytes.saturating_add(bytes);
                for (&fid, len) in func_ids.iter().zip(emitted.func_lens()) {
                    defined_spans.push((fid, len));
                }
                for (&tid, len) in sig_tramp_ids.iter().zip(emitted.tramp_lens()) {
                    defined_spans.push((tid, len));
                }
                true
            } else {
                false
            }
        }
    } else {
        false
    };

    if require_replay && !replayed {
        return Ok(CompileUnitResult::ReplayRejected);
    }

    if !replayed {
        let mut keep_code = kept_slot.map(|_| {
            let mut code = if lazy_active {
                crate::code_dir::EmittedCode::with_empty_slots(m.funcs.len(), sig_tramp_ids.len())
            } else {
                crate::code_dir::EmittedCode::default()
            };
            if let Some(ref pi) = pic_info {
                code.pic_facts = Some((pi.layout.clone(), pic_unit_flags_val));
            }
            code
        });

        if !lazy_active {
            let compiled_funcs = {
                let decls = jit.declarations();
                let isa = jit.isa();
                crate::par_try_map(
                    m.funcs.len(),
                    || {
                        (
                            cranelift_codegen::Context::new(),
                            FunctionBuilderContext::new(),
                        )
                    },
                    |idx, (ctx, w_fb_ctx)| {
                        compile_one_guest_func(
                            m,
                            idx,
                            &m.funcs[idx],
                            &func_ids,
                            &host,
                            bound_mode,
                            baked_reserved,
                            min_reserved,
                            demand_pages,
                            unit_id,
                            ref_func_slots,
                            pic_info.as_ref(),
                            srcloc_map.as_ref(),
                            var_labels,
                            freezable,
                            false,
                            has_pic_callees,
                            &guest,
                            &callee,
                            ctx,
                            w_fb_ctx,
                            decls,
                            isa,
                            phase_timings,
                        )
                    },
                )?
            };
            let t_define = phase_timings.map(|_| std::time::Instant::now());

            for (idx, checked) in compiled_funcs.into_iter().enumerate() {
                #[cfg(all(
                    any(test, feature = "validator-mutants"),
                    any(target_arch = "x86_64", target_arch = "aarch64")
                ))]
                crate::validate::capture_code(|| crate::validate::CapturedFn {
                    code: checked.bytes().to_vec(),
                    relocs: crate::validate::relocs(
                        checked.relocs(),
                        &callee,
                        jit.isa().default_call_conv(),
                    ),
                    abi: guest.abi,
                    window: guest.window,
                    table: guest.table,
                    types: guest.types.to_vec(),
                    own: guest.own.to_vec(),
                    type_hashes: guest.type_hashes.to_vec(),
                    contract: callee(func_ids[idx].as_u32()),
                    sret_results: sret_for(idx),
                    got: None,
                });
                code_bytes = code_bytes.saturating_add(checked.bytes().len());
                defined_spans.push((func_ids[idx], checked.bytes().len()));
                if let Some(ref mut emitted) = keep_code {
                    if !emitted.push(
                        &jit,
                        &func_ids,
                        checked.align(),
                        checked.bytes(),
                        checked.relocs(),
                        checked.witness(),
                    ) {
                        keep_code = None;
                    }
                }
                crate::validate::define_checked(&mut jit, func_ids[idx], &checked)
                    .map_err(map_jit_err)?;

                if srcloc_map.is_some() {
                    if let Some(cc) = checked.compiled() {
                        let ranges: Vec<(u32, u32, u32)> = cc
                            .buffer
                            .get_srclocs_sorted()
                            .iter()
                            .filter(|s| !s.loc.is_default())
                            .map(|s| (s.start, s.end, s.loc.bits()))
                            .collect();
                        if !ranges.is_empty() {
                            raw_srclocs.push((idx as u32, ranges));
                        }
                    }
                }
                if var_labels.is_some() {
                    if let Some(cc) = checked.compiled() {
                        let isa = jit.isa();
                        let mut per_label: Vec<(u32, VarLocRanges)> = Vec::new();
                        for (label, ranges) in &cc.value_labels_ranges {
                            let mut out: VarLocRanges = Vec::new();
                            for r in ranges {
                                if r.end <= r.start {
                                    continue;
                                }
                                let loc = match r.loc {
                                    cranelift_codegen::LabelValueLoc::Reg(reg) => {
                                        match isa.map_regalloc_reg_to_dwarf(reg) {
                                            Ok(d) => crate::VarMachineLoc::Reg(d),
                                            Err(_) => continue,
                                        }
                                    }
                                    cranelift_codegen::LabelValueLoc::CFAOffset(off) => {
                                        crate::VarMachineLoc::CfaOffset(off)
                                    }
                                };
                                out.push((r.start, r.end, loc));
                            }
                            if !out.is_empty() {
                                per_label.push((label.as_u32(), out));
                            }
                        }
                        if !per_label.is_empty() {
                            raw_var_locs.push((idx as u32, per_label));
                        }
                    }
                }
            }
            if let (Some(pt), Some(t0)) = (phase_timings, t_define) {
                pt.define_ns.fetch_add(
                    t0.elapsed().as_nanos() as u64,
                    std::sync::atomic::Ordering::Relaxed,
                );
            }
            let t_tramp = phase_timings.map(|_| std::time::Instant::now());
            let compiled_tramps = {
                let isa = jit.isa();
                crate::par_try_map(
                    sig_tramp_keys.len(),
                    || {
                        (
                            cranelift_codegen::Context::new(),
                            FunctionBuilderContext::new(),
                        )
                    },
                    |wi, (ctx, w_fb_ctx)| {
                        compile_one_tramp(
                            sig_tramp_ids[wi],
                            &sig_tramp_keys[wi],
                            &tramp_sig,
                            &callee,
                            ctx,
                            w_fb_ctx,
                            isa,
                        )
                    },
                )?
            };
            for (wi, checked) in compiled_tramps.into_iter().enumerate() {
                let tid = sig_tramp_ids[wi];
                code_bytes = code_bytes.saturating_add(checked.bytes().len());
                defined_spans.push((tid, checked.bytes().len()));
                if let Some(ref mut emitted) = keep_code {
                    if !emitted.push_tramp(
                        &jit,
                        &func_ids,
                        checked.align(),
                        checked.bytes(),
                        checked.relocs(),
                    ) {
                        keep_code = None;
                    }
                }
                crate::validate::define_checked(&mut jit, tid, &checked).map_err(map_jit_err)?;
            }
            if let (Some(pt), Some(t0)) = (phase_timings, t_tramp) {
                pt.trampoline_ns.fetch_add(
                    t0.elapsed().as_nanos() as u64,
                    std::sync::atomic::Ordering::Relaxed,
                );
            }
        }
        if lazy_active {
            if let Some(emitted) = keep_code {
                lazy_cached = Some(emitted);
                lazy_dirty = true;
            }
        } else if let (Some((dir, key)), Some(emitted)) = (kept_slot, keep_code) {
            dir.keep(&key, &emitted);
        }
    }

    // Stage 4 (`#3192`, `#3478`): compile per-`call_sym` capability fallback thunks
    // (`kpic_cap_{ci}`), validated through the exact same `Entry::Guest(&guest)` fail-closed
    // validator gate. When `lazy_active` is enabled, defer compilation to
    // `CompiledKernelModule::ensure_cap_thunk_compiled` so PIC units do not burn Cranelift time
    // on warm startup compiling fallback thunks for `call_syms` bound to `LibFunc`.
    if !lazy_active {
        if let Some(ref pi) = pic_info {
            for (ci, &imp_idx) in pi.layout.call_syms.iter().enumerate() {
                let thunk_id = pic_cap_thunk_ids[ci];
                let checked = compile_one_pic_cap_thunk(
                    &mut jit,
                    m,
                    pi,
                    imp_idx,
                    thunk_id,
                    &host,
                    &guest,
                    &callee,
                    &mut fb_ctx,
                )?;
                code_bytes = code_bytes.saturating_add(checked.bytes().len());
                defined_spans.push((thunk_id, checked.bytes().len()));
                crate::validate::define_checked(&mut jit, thunk_id, &checked)
                    .map_err(map_jit_err)?;
            }
        }
    }

    let t_fin = phase_timings.map(|_| std::time::Instant::now());
    jit.finalize_definitions()
        .map_err(|e| KernelCompileError::Backend(e.to_string()))?;
    if let (Some(pt), Some(t0)) = (phase_timings, t_fin) {
        pt.finalize_ns.fetch_add(
            t0.elapsed().as_nanos() as u64,
            std::sync::atomic::Ordering::Relaxed,
        );
        pt.code_bytes
            .fetch_add(code_bytes as u64, std::sync::atomic::Ordering::Relaxed);
        pt.func_count
            .fetch_add(m.funcs.len() as u64, std::sync::atomic::Ordering::Relaxed);
    }

    let mut code_lo = usize::MAX;
    let mut code_hi = 0usize;
    for (fid, len) in defined_spans {
        let start = jit.get_finalized_function(fid) as usize;
        // `+ 1` so a return address immediately after a tail-end `call` still satisfies the
        // strict `w < range_his[i]` bound in `temen_scan_stack_words`.
        let end = start.saturating_add(len).saturating_add(1);
        if start < code_lo {
            code_lo = start;
        }
        if end > code_hi {
            code_hi = end;
        }
    }
    let emitted_code_range = if !lazy_active && code_lo < code_hi {
        (code_lo, code_hi)
    } else {
        jit.range()
    };

    let (src_ranges, src_files, func_names, debug_types) = match m.debug_info.as_ref() {
        Some(di) => {
            let mut ranges = Vec::new();
            for (fi, rs) in &raw_srclocs {
                let base = jit.get_finalized_function(func_ids[*fi as usize]) as u64;
                for &(start, end, loc) in rs {
                    if let Some(l) = di.locs.get(loc as usize) {
                        ranges.push(crate::SrcRange {
                            lo: base + u64::from(start),
                            hi: base + u64::from(end),
                            func: l.func,
                            file: l.file,
                            line: l.line,
                            col: l.col,
                        });
                    }
                }
            }
            ranges.sort_by_key(|r| r.lo);
            let names = di
                .func_names
                .iter()
                .map(|fn_info| (fn_info.func, fn_info.name.clone()))
                .collect();
            (ranges, di.files.clone(), names, di.types.clone())
        }
        None => (
            Vec::new(),
            Vec::new(),
            std::collections::HashMap::new(),
            Vec::new(),
        ),
    };

    let var_locs: Vec<crate::VarMachineInfo> = if var_meta.is_empty() {
        Vec::new()
    } else {
        let mut by_label: std::collections::HashMap<u32, Vec<crate::VarRange>> =
            std::collections::HashMap::new();
        for (fi, per_label) in &raw_var_locs {
            let base = jit.get_finalized_function(func_ids[*fi as usize]) as u64;
            for (label, ranges) in per_label {
                let entry = by_label.entry(*label).or_default();
                for &(s, e, loc) in ranges {
                    entry.push(crate::VarRange {
                        lo: base + u64::from(s),
                        hi: base + u64::from(e),
                        loc,
                    });
                }
            }
        }
        var_meta
            .iter()
            .enumerate()
            .map(|(label, (func, name, type_id))| {
                let mut ranges = by_label.remove(&(label as u32)).unwrap_or_default();
                ranges.sort_by_key(|r| r.lo);
                crate::VarMachineInfo {
                    func: *func,
                    name: name.clone(),
                    type_id: *type_id,
                    ranges,
                }
            })
            .collect()
    };

    let fn_table_mask = (table_len - 1) as u64;
    let own_records: Box<[KernelFnRecord]> = (0..m.funcs.len())
        .map(|idx| {
            let code_ptr = if !lazy_active || lazy_replayed.get(idx).copied().unwrap_or(false) {
                jit.get_finalized_function(func_ids[idx])
            } else {
                core::ptr::null()
            };
            KernelFnRecord::new(type_ids[idx].0, code_ptr, core::ptr::null())
        })
        .collect();
    let pad_ptr = &KERNEL_PADDING_RECORD as *const KernelFnRecord as *mut KernelFnRecord;
    let default_slots: Box<[AtomicPtr<KernelFnRecord>]> = (0..table_len)
        .map(|idx| {
            let p = own_records.get(idx).map_or(pad_ptr, |r| {
                r as *const KernelFnRecord as *mut KernelFnRecord
            });
            AtomicPtr::new(p)
        })
        .collect();
    let sig_trampolines: Box<[AtomicPtr<u8>]> = sig_tramp_ids
        .iter()
        .enumerate()
        .map(|(si, &tid)| {
            let ptr = if !lazy_active || lazy_replayed_tramps.get(si).copied().unwrap_or(false) {
                jit.get_finalized_function(tid) as *mut u8
            } else {
                core::ptr::null_mut()
            };
            AtomicPtr::new(ptr)
        })
        .collect();
    let func_tramp_sig: Box<[u32]> = func_tramp_sig.into_boxed_slice();
    let call_sym_cap_thunks: Vec<AtomicPtr<u8>> = pic_cap_thunk_ids
        .iter()
        .map(|&id| {
            if lazy_active {
                AtomicPtr::new(core::ptr::null_mut())
            } else {
                AtomicPtr::new(jit.get_finalized_function(id) as *mut u8)
            }
        })
        .collect();
    let initial_data = m
        .data
        .iter()
        .map(|d| KernelInitialData {
            offset: d.offset,
            readonly: d.readonly,
            bytes: d.bytes.clone(),
        })
        .collect();
    let exports: Vec<(String, u32)> = m.exports.iter().map(|e| (e.name.clone(), e.func)).collect();
    let memory_size_log2 = m.memory.as_ref().map(|mem| mem.size_log2);
    let types = m.types.clone();
    let imports = m.imports.clone();
    let impl_exports = m.impl_exports.clone();
    // #2219: §14 child images always enter at function 0,
    // matching `temen_ir::check_spawn_record`, even when other functions export `"main"` / `"_start"`.
    let child_entry_ok = m
        .funcs
        .first()
        .is_some_and(|f| temen_ir::child_entry_ok(&f.params, &f.results));

    let pic_meta = match (pic_unit, pic_info.as_ref()) {
        (Some(u), Some(pi)) => Some(Box::new(KernelPicMeta {
            layout: pi.layout.clone(),
            call_sym_cap_thunks,
            unit_exports: u.exports.clone(),
            data_exports: u.data_exports.clone(),
            raw_data: m.data.clone(),
            raw_tls: m.tls.clone(),
            data_ptrs: m.data_ptrs.clone(),
            data_funcrefs: m.data_funcrefs.clone(),
            data_funcref_slots: m.data_funcref_slots.clone(),
            data_span: temen_ir::unit_data_span(m),
            tls_span: temen_ir::tls_span(m),
            entry_params: m
                .funcs
                .first()
                .map(|f| f.params.clone().into_boxed_slice())
                .unwrap_or_default(),
            entry_results: m
                .funcs
                .first()
                .map(|f| f.results.clone().into_boxed_slice())
                .unwrap_or_default(),
            unit_flags: pic_unit_flags_val,
            unit_digest: [0u8; 32],
            raw_unit_ir: std::sync::Arc::from([]),
        })),
        _ => None,
    };

    let entry_target = std::sync::OnceLock::new();
    if !lazy_active {
        let pre = match (func_tramp_sig.first().copied(), own_records.first()) {
            (Some(tagged), Some(rec)) if (tagged & V128_TRAMP_FLAG) == 0 => {
                let tramp = sig_trampolines[tagged as usize].load(Ordering::Acquire) as *const u8;
                let callee = rec.load_code();
                if !tramp.is_null() && !callee.is_null() {
                    Some(Box::new(UnitInvokeTarget { tramp, callee }))
                } else {
                    None
                }
            }
            _ => None,
        };
        let _ = entry_target.set(pre);
    }

    let (source_module, lazy_source) = match (wire_source, module_input) {
        (
            Some(WireLazySource {
                wire,
                body_spans,
                sym_blob_span,
                sym_ends,
                object,
                ..
            }),
            ModuleInput::OwnedWire(mut stub),
        ) => {
            // `compile_one_guest_func` only reads function signatures, `memory`, `imports`,
            // `types`, and export tables; drop `data` / `tls` in place so large static tables
            // are not retained and `stub.funcs` is moved with zero clone (`#3470`, `#2825`).
            stub.data = Vec::new();
            stub.tls = Vec::new();
            stub.data_ptrs = Vec::new();
            stub.data_funcrefs = Vec::new();
            stub.data_funcref_slots = Vec::new();
            stub.debug_info = None;
            (
                None,
                LazyFuncSource::Wire {
                    wire,
                    body_spans,
                    sym_blob_span,
                    sym_ends,
                    object,
                    stub_module: Arc::from(stub),
                },
            )
        }
        (
            Some(WireLazySource {
                wire,
                body_spans,
                sym_blob_span,
                sym_ends,
                object,
                ..
            }),
            ModuleInput::Borrowed(m, _),
        ) => {
            let stub_module = Arc::new(IrModule {
                data_ptrs: Vec::new(),
                data_funcrefs: Vec::new(),
                data_funcref_slots: Vec::new(),
                tls: Vec::new(),
                funcs: m.funcs.clone(),
                memory: m.memory,
                data: Vec::new(),
                imports: m.imports.clone(),
                exports: m.exports.clone(),
                data_exports: m.data_exports.clone(),
                impl_exports: m.impl_exports.clone(),
                types: m.types.clone(),
                debug_info: None,
            });
            (
                None,
                LazyFuncSource::Wire {
                    wire,
                    body_spans,
                    sym_blob_span,
                    sym_ends,
                    object,
                    stub_module,
                },
            )
        }
        (None, ModuleInput::Borrowed(m, module_arc)) => {
            let source_arc = match module_arc {
                Some(arc) if core::ptr::eq(arc.as_ref(), m) => Arc::clone(arc),
                _ => Arc::new(m.clone()),
            };
            (
                Some(Arc::clone(&source_arc)),
                LazyFuncSource::Ast(source_arc),
            )
        }
        (None, ModuleInput::OwnedWire(m)) => {
            let source_arc = Arc::from(m);
            (
                Some(Arc::clone(&source_arc)),
                LazyFuncSource::Ast(source_arc),
            )
        }
    };
    let module_jit = if lazy_active {
        ModuleJit::Lazy(Box::new(LazyCompileState {
            inner: Mutex::new(LazyCompileInner {
                jit,
                compiled_count: 0,
                compiled_tramps: 0,
                disk_replays: lazy_replayed_count,
                code_bytes: 0,
                cached: lazy_cached,
                dirty: lazy_dirty,
                ctx: cranelift_codegen::Context::new(),
                fb_ctx,
            }),
            source: lazy_source,
            func_ids,
            sig_tramp_ids,
            sig_tramp_keys,
            tramp_sig,
            pic_cap_thunk_ids,
            host,
            bound_mode,
            baked_reserved,
            min_reserved,
            demand_pages,
            freezable,
            has_pic_callees,
            table_len: table_len as u64,
            contracts,
            type_contracts,
            window,
            pic: pic_info,
            pic_call_sigs,
            kept_slot: kept_slot.map(|(d, k)| (d.clone(), k)),
        }))
    } else {
        ModuleJit::Eager(Box::new(jit))
    };

    Ok(CompileUnitResult::Compiled(
        Box::new(CompiledKernelModule {
            _jit: module_jit,
            own_records,
            default_slots,
            fn_table_mask,
            sig_trampolines,
            func_tramp_sig,
            entry_target,
            v128_slot_counts,
            func_arities,
            memory_size_log2,
            min_reserved,
            initial_data,
            exports,
            types,
            imports,
            impl_exports,
            bound_mode,
            src_ranges,
            src_files,
            func_names,
            debug_types,
            var_locs,
            child_entry_ok,
            demand_paged,
            freezable,
            source_module,
            replayed_from_disk: replayed,
            code_bytes,
            emitted_code_range,
            pic_meta,
        }),
        replayed,
    ))
}

/// Compile and validate one Stage 4 PIC `call_sym` capability fallback thunk (`#3192`, `#3478`),
/// shared by both eager compilation and lazy `CompiledKernelModule::ensure_cap_thunk_compiled`.
#[allow(clippy::too_many_arguments)]
fn compile_one_pic_cap_thunk(
    jit: &mut JITModule,
    m: &IrModule,
    pi: &PicLowerInfo,
    imp_idx: u32,
    thunk_id: FuncId,
    host: &HostThunks,
    guest: &crate::validate::Guest<'_>,
    callee: &(dyn Fn(u32) -> Option<crate::validate::Contract> + Sync),
    fb_ctx: &mut FunctionBuilderContext,
) -> Result<crate::validate::CheckedCode<'static>, KernelCompileError> {
    let ft = m
        .import_op_sig(imp_idx, 0)
        .ok_or(KernelCompileError::InvalidTypeRef(imp_idx))?;
    let mut ctx = jit.make_context();
    ctx.func.signature = kernel_sig(&ft.params, &ft.results)?;
    let cap_call_ref = jit.declare_func_in_func(host.cap_call, &mut ctx.func);
    let cap_call_r_ref = jit.declare_func_in_func(host.cap_call_r, &mut ctx.func);
    lower_pic_cap_thunk(
        &ft.params,
        &ft.results,
        pi.layout.import_slot_off(imp_idx),
        cap_call_ref,
        cap_call_r_ref,
        &mut ctx.func,
        fb_ctx,
    )?;
    let sret_n = uses_sret(&ft.results).then_some(ft.results.len() as u32);
    crate::validate::compile_verified(
        jit.isa(),
        &mut ctx,
        thunk_id,
        crate::validate::Entry::Guest(guest),
        callee,
        sret_n,
    )
    .map_err(|e| match e {
        crate::JitError::Rejected(msg) => KernelCompileError::Rejected(msg),
        crate::JitError::Backend(msg) => KernelCompileError::Backend(msg),
        other => KernelCompileError::Backend(format!("{other:?}")),
    })
}

/// Validator contracts for every function declared in `kernel_engine`'s `JITModule` (#3212).
fn kernel_callee_contracts(module: &JITModule) -> Vec<Option<crate::validate::Contract>> {
    kernel_callee_contracts_for(module.declarations(), crate::validate::Arch::HOST)
}

fn kernel_callee_contracts_for(
    decls: &cranelift_module::ModuleDeclarations,
    arch: crate::validate::Arch,
) -> Vec<Option<crate::validate::Contract>> {
    use crate::validate::{ArgTag, Ret};
    const STATUS: ArgTag = ArgTag::StackSlot {
        len: 8,
        write: true,
    };
    const CAP_BUF: ArgTag = ArgTag::StackSlot {
        len: (MAX_CAP_ARGS * 8) as u32,
        write: true,
    };
    const FREEZE_BUF: ArgTag = ArgTag::StackSlot {
        len: FREEZE_BUF_BYTES,
        write: false,
    };
    let mut out = Vec::new();
    if crate::validate::gathers_facts() {
        for (id, decl) in decls.get_functions() {
            let i = id.as_u32() as usize;
            if out.len() <= i {
                out.resize(i + 1, None);
            }
            let mut c = crate::validate::contract_for(arch, &decl.signature);
            if let (Some(c), Some(name)) = (c.as_mut(), decl.name.as_deref()) {
                c.args = match name {
                    n if n.starts_with("kf_") || n.starts_with("kpic_cap_") => &[ArgTag::Vmctx],
                    "krt_fuel_refill"
                    | "krt_freeze_begin_frame"
                    | "krt_futex_wait"
                    | "krt_futex_notify"
                    | "krt_thread_spawn"
                    | "krt_fiber_new"
                    | "krt_fiber_suspend"
                    | "krt_cap_call_r"
                    | "krt_mem_copy"
                    | "krt_mem_fill"
                    | "krt_page_miss"
                    | "krt_lazy_compile" => &[ArgTag::Vmctx],
                    "krt_freeze_frame" => &[ArgTag::Vmctx, ArgTag::Any, ArgTag::Any, FREEZE_BUF],
                    "krt_thread_join" => &[ArgTag::Vmctx, ArgTag::Any, STATUS],
                    "krt_fiber_resume" => {
                        &[ArgTag::Vmctx, ArgTag::Any, ArgTag::Any, ArgTag::Any, STATUS]
                    }
                    "krt_cap_call" => &[ArgTag::Vmctx, CAP_BUF],
                    "krt_setjmp_slot" | "krt_setjmp_leave" | "krt_longjmp" => {
                        &[ArgTag::Vmctx, ArgTag::FramePointer]
                    }
                    "krt_libc_setjmp" => &[ArgTag::JmpBuf],
                    "krt_trap_capture" => &[ArgTag::FramePointer],
                    _ => &[],
                };
                c.safepoint = matches!(
                    name,
                    "krt_fuel_refill"
                        | "krt_trap_capture"
                        | "krt_freeze_begin_frame"
                        | "krt_freeze_frame"
                );
                c.ret = match name {
                    "krt_setjmp_slot" => Ret::JmpBuf,
                    "krt_libc_setjmp" => Ret::Twice,
                    _ => Ret::Unknown,
                };
            }
            out[i] = c;
        }
    }
    out
}

/// Deduplicated structural type hashes, validator call contracts, and per-function own type
/// indices for `Abi::Kernel` indirect dispatch validation (#3212).
struct KernelTypeContracts {
    hashes: Vec<u64>,
    contracts: Vec<Option<crate::validate::Contract>>,
    own: Vec<u32>,
}

/// Maximum register return count before switching to hidden `sret` return-area pointer in param 1
/// (`rsi` on SysV x86-64). Matches `validate::Fact::ReturnArea` and keeps Cranelift's Tail CC
/// target-independent (`#9510`).
const MAX_REG_RESULTS: usize = 4;

#[inline]
fn uses_sret(results: &[ValType]) -> bool {
    results.len() > MAX_REG_RESULTS
}

fn kernel_sig(params: &[ValType], results: &[ValType]) -> Result<Signature, KernelCompileError> {
    if uses_sret(results) && results.contains(&ValType::V128) {
        return Err(KernelCompileError::Unsupported(
            "v128 in a many-result signature",
        ));
    }
    let sret = uses_sret(results);
    kernel_sig_inner(params, (!sret).then_some(results))
}

fn kernel_sig_from_tramp_key(key: &TrampSigKey) -> Result<Signature, KernelCompileError> {
    kernel_sig_inner(&key.params, key.reg_results.as_deref())
}

fn kernel_sig_inner(
    params: &[ValType],
    reg_results: Option<&[ValType]>,
) -> Result<Signature, KernelCompileError> {
    let mut sig = Signature::new(CallConv::Tail);
    sig.params.push(AbiParam::new(I64)); // vmctx (rdi)
    if reg_results.is_none() {
        sig.params.push(AbiParam::new(I64)); // sret return-area ptr (rsi)
    }
    sig.params.push(AbiParam::new(I64)); // register-threaded fuel_rem (#3288)
    for &p in params {
        sig.params.push(AbiParam::new(clif_ty(p)?));
    }
    sig.returns.push(AbiParam::new(I64)); // updated fuel_rem (#3288)
    if let Some(results) = reg_results {
        for &r in results {
            sig.returns.push(AbiParam::new(clif_ty(r)?));
        }
    }
    Ok(sig)
}

/// Compile and validate one canonical C-ABI entry trampoline (`ktramp_sig_{si}`, `#3415`, `#2825`),
/// shared by both eager parallel compilation and lazy `CompiledKernelModule::ensure_trampoline_compiled`
/// (`INVARIANTS.md` #15).
fn compile_one_tramp(
    tid: FuncId,
    key: &TrampSigKey,
    tramp_sig: &Signature,
    callee: &(dyn Fn(u32) -> Option<crate::validate::Contract> + Sync),
    ctx: &mut cranelift_codegen::Context,
    fb_ctx: &mut FunctionBuilderContext,
    isa: &dyn cranelift_codegen::isa::TargetIsa,
) -> Result<crate::validate::CheckedCode<'static>, KernelCompileError> {
    ctx.clear();
    ctx.func.signature = tramp_sig.clone();
    let callee_sig = kernel_sig_from_tramp_key(key)?;
    let sret = key.reg_results.is_none();
    {
        let mut b = FunctionBuilder::new(&mut ctx.func, fb_ctx);
        let entry = b.create_block();
        b.append_block_params_for_function_params(entry);
        b.switch_to_block(entry);
        b.seal_block(entry);
        let args_ptr = b.block_params(entry)[0];
        let res_ptr = b.block_params(entry)[1];
        let callee_ptr = b.block_params(entry)[3];
        let vmctx = b.block_params(entry)[4];

        let fuel_ptr_in = b.ins().load(I64, MemFlags::trusted(), vmctx, OFF_FUEL);
        let fuel_in = b.ins().load(I64, MemFlags::trusted(), fuel_ptr_in, 0);
        let mut call_args = Vec::with_capacity(2 + usize::from(sret) + key.params.len());
        call_args.push(vmctx);
        if sret {
            call_args.push(res_ptr);
        }
        call_args.push(fuel_in);
        let unaligned_notrap = MemFlags::new().with_notrap();
        let mut arg_byte_off: i32 = 0;
        for &pt in &key.params {
            if pt == ValType::V128 {
                let v = b
                    .ins()
                    .load(I8X16, unaligned_notrap, args_ptr, arg_byte_off);
                call_args.push(v);
                arg_byte_off += 16;
            } else {
                let raw = b
                    .ins()
                    .load(I64, MemFlags::trusted(), args_ptr, arg_byte_off);
                let v = decode_slot_val(&mut b, pt, raw);
                call_args.push(v);
                arg_byte_off += 8;
            }
        }
        let sig_ref = b.import_signature(callee_sig);
        let call = b.ins().call_indirect(sig_ref, callee_ptr, &call_args);
        let raw_results: Vec<Value> = b.inst_results(call).to_vec();
        let new_fuel = raw_results[0];
        // Only commit returned `fuel_rem` on normal exit (`new_fuel >= 0`); trapping
        // and freezing exits return sentinel `-1` (#2684) and already flushed exact
        // fuel to `*vmctx.fuel`. Reload `OFF_FUEL` in case a fiber migrated.
        let trapped = b.ins().icmp_imm(IntCC::SignedLessThan, new_fuel, 0);
        let flush_blk = b.create_block();
        let done_blk = b.create_block();
        b.ins().brif(trapped, done_blk, &[], flush_blk, &[]);
        b.switch_to_block(flush_blk);
        let fuel_ptr_out = b.ins().load(I64, MemFlags::trusted(), vmctx, OFF_FUEL);
        b.ins()
            .store(MemFlags::trusted(), new_fuel, fuel_ptr_out, 0);
        if let Some(results) = key.reg_results.as_deref() {
            let mut res_byte_off: i32 = 0;
            for (&rt, &val) in results.iter().zip(raw_results[1..].iter()) {
                if rt == ValType::V128 {
                    b.ins().store(unaligned_notrap, val, res_ptr, res_byte_off);
                    res_byte_off += 16;
                } else {
                    let wide = encode_slot_val(&mut b, rt, val);
                    b.ins()
                        .store(MemFlags::trusted(), wide, res_ptr, res_byte_off);
                    res_byte_off += 8;
                }
            }
        }
        b.ins().jump(done_blk, &[]);
        b.switch_to_block(done_blk);
        b.seal_block(flush_blk);
        b.seal_block(done_blk);
        b.ins().return_(&[]);
        b.finalize();
    }
    crate::validate::compile_verified(isa, ctx, tid, crate::validate::Entry::Host, callee, None)
        .map_err(|e| match e {
            crate::JitError::Rejected(msg) => KernelCompileError::Rejected(msg),
            crate::JitError::Backend(msg) => KernelCompileError::Backend(msg),
            other => KernelCompileError::Backend(format!("{other:?}")),
        })
}

fn encode_slot_val(b: &mut FunctionBuilder, ty: ValType, val: Value) -> Value {
    match ty {
        ValType::I32 | ValType::Cap => b.ins().uextend(I64, val),
        ValType::I64 | ValType::Ref => val,
        ValType::F32 => {
            let bits = b.ins().bitcast(I32, MemFlags::new(), val);
            b.ins().uextend(I64, bits)
        }
        ValType::F64 => b.ins().bitcast(I64, MemFlags::new(), val),
        ValType::V128 => unreachable!("v128 excluded from scalar slots"),
    }
}

fn decode_slot_val(b: &mut FunctionBuilder, ty: ValType, raw: Value) -> Value {
    match ty {
        ValType::I32 | ValType::Cap => b.ins().ireduce(I32, raw),
        ValType::I64 | ValType::Ref => raw,
        ValType::F32 => {
            let lo = b.ins().ireduce(I32, raw);
            b.ins().bitcast(F32, MemFlags::new(), lo)
        }
        ValType::F64 => b.ins().bitcast(F64, MemFlags::new(), raw),
        ValType::V128 => unreachable!("v128 excluded from scalar slots"),
    }
}

/// Read-only equivalent of `JITModule::declare_func_in_func`, safe to call from worker threads
/// holding `&ModuleDeclarations` while lowering functions in parallel.
fn declare_func_in_func_ro(
    decls: &cranelift_module::ModuleDeclarations,
    func_id: FuncId,
    func: &mut cranelift_codegen::ir::Function,
) -> FuncRef {
    let decl = decls.get_function_decl(func_id);
    let signature = func.import_signature(decl.signature.clone());
    let user_name_ref =
        func.declare_imported_user_function(cranelift_codegen::ir::UserExternalName {
            namespace: 0,
            index: func_id.as_u32(),
        });
    let colocated = decl.linkage.is_final();
    func.import_function(cranelift_codegen::ir::ExtFuncData {
        name: cranelift_codegen::ir::ExternalName::user(user_name_ref),
        signature,
        colocated,
        patchable: false,
    })
}

/// Declare only the module functions that `f` directly calls (`Inst::Call` / `Terminator::ReturnCall`),
/// avoiding an O(N^2) declaration blowup on large modules.
fn declare_direct_callees(
    decls: &cranelift_module::ModuleDeclarations,
    f: &Func,
    func_ids: &[FuncId],
    clif_func: &mut cranelift_codegen::ir::Function,
    lazy_self: Option<u32>,
) -> std::collections::HashMap<u32, FuncRef> {
    let mut map = std::collections::HashMap::new();
    let allow = |func: u32| lazy_self.is_none_or(|me| me == func);
    for blk in &f.blocks {
        for inst in f.insts_of(blk) {
            if let Inst::Call { func, .. } = inst {
                if allow(*func) {
                    map.entry(*func).or_insert_with(|| {
                        declare_func_in_func_ro(decls, func_ids[*func as usize], clif_func)
                    });
                }
            }
        }
        if let Terminator::ReturnCall { func, .. } = &blk.term {
            if allow(*func) {
                map.entry(*func).or_insert_with(|| {
                    declare_func_in_func_ro(decls, func_ids[*func as usize], clif_func)
                });
            }
        }
    }
    map
}

fn kernel_type_contracts(
    m: &IrModule,
    func_type_ids: &[TypeId],
) -> Result<KernelTypeContracts, KernelCompileError> {
    kernel_type_contracts_for(m, func_type_ids, crate::validate::Arch::HOST)
}

fn kernel_type_contracts_for(
    m: &IrModule,
    func_type_ids: &[TypeId],
    arch: crate::validate::Arch,
) -> Result<KernelTypeContracts, KernelCompileError> {
    if !crate::validate::gathers_facts() {
        return Ok(KernelTypeContracts {
            hashes: Vec::new(),
            contracts: Vec::new(),
            own: Vec::new(),
        });
    }
    let mut hashes: Vec<u64> = Vec::new();
    let mut index: std::collections::HashMap<u64, u32> = std::collections::HashMap::new();
    let mut contracts: Vec<Option<crate::validate::Contract>> = Vec::new();
    let mut intern =
        |hash: u64, params: &[ValType], results: &[ValType]| -> Result<u32, KernelCompileError> {
            if let Some(&pos) = index.get(&hash) {
                return Ok(pos);
            }
            let sig = kernel_sig(params, results)?;
            let mut c = crate::validate::contract_for(arch, &sig);
            if let Some(c) = c.as_mut() {
                c.args = &[crate::validate::ArgTag::Vmctx];
            }
            let idx = hashes.len() as u32;
            hashes.push(hash);
            index.insert(hash, idx);
            contracts.push(c);
            Ok(idx)
        };
    let mut own = Vec::with_capacity(m.funcs.len());
    for (f, &tid) in m.funcs.iter().zip(func_type_ids) {
        own.push(intern(tid.0, &f.params, &f.results)?);
    }
    for entry in &m.types {
        if let TypeEntry::Func(ft) = entry {
            let _ = intern(TypeId::of_func_type(ft).0, &ft.params, &ft.results)?;
        }
    }
    Ok(KernelTypeContracts {
        hashes,
        contracts,
        own,
    })
}

/// Per-function precomputed register layout and dominator-tree tables for cold-path `TRAP_FREEZE`
/// frame capture (`#3319`). Computed once per function when `freezable == true`.
struct FreezeCtx<'a> {
    func_idx: u32,
    f: &'a Func,
    layout: temen_ir::frame_layout::FuncRegLayout,
    /// Deduplicated sorted flat `ValIdx`s used in a block other than their defining block.
    captures: Vec<u32>,
    /// Number of 64-bit bitset words per block (`captures.len().div_ceil(64)`).
    words: usize,
    /// Exact CFG backward liveness (`#3395`): bit `k` of `live_in[bi]` is set iff `captures[k]`
    /// is read by `bi` or by some block reachable from `bi` before `def_blk[captures[k]]` is
    /// re-entered.
    live_in: Vec<u64>,
    /// Union of `live_in[s]` across all CFG successors `s` of `bi`.
    live_out: Vec<u64>,
}

impl<'a> FreezeCtx<'a> {
    fn new(m: &IrModule, func_idx: u32, f: &'a Func) -> Option<Self> {
        let layout = temen_ir::frame_layout::compute_func_regs(m, f)?;
        let n = f.blocks.len();
        let mut captures: Vec<u32> = Vec::new();
        for (bi, blk) in f.blocks.iter().enumerate() {
            let bi_u32 = bi as u32;
            let mut note = |v: &u32| {
                if let Some(&ab) = layout.val_def_blk.get(*v as usize) {
                    if ab != bi_u32 && (ab as usize) < n {
                        captures.push(*v);
                    }
                }
            };
            for inst in f.insts_of(blk) {
                inst.for_each_operand(&f.vals, &f.cap_calls, &mut note);
            }
            blk.term.for_each_operand(&f.vals, &f.edges, &mut note);
        }
        captures.sort_unstable();
        captures.dedup();
        let words = captures.len().div_ceil(64);
        let mut live_in = vec![0u64; n * words];
        let mut live_out = vec![0u64; n * words];
        if words > 0 {
            let mut use_bits = vec![0u64; n * words];
            let mut def_bits = vec![0u64; n * words];
            for (k, &v) in captures.iter().enumerate() {
                let ab = layout.val_def_blk[v as usize] as usize;
                def_bits[ab * words + (k / 64)] |= 1u64 << (k % 64);
            }
            for (bi, blk) in f.blocks.iter().enumerate() {
                let bi_u32 = bi as u32;
                let row = bi * words;
                let mut note = |v: &u32| {
                    if let Some(&ab) = layout.val_def_blk.get(*v as usize) {
                        if ab != bi_u32 {
                            if let Ok(k) = captures.binary_search(v) {
                                use_bits[row + (k / 64)] |= 1u64 << (k % 64);
                            }
                        }
                    }
                };
                for inst in f.insts_of(blk) {
                    inst.for_each_operand(&f.vals, &f.cap_calls, &mut note);
                }
                blk.term.for_each_operand(&f.vals, &f.edges, &mut note);
            }
            live_in.copy_from_slice(&use_bits);
            loop {
                let mut changed = false;
                for bi in (0..n).rev() {
                    let row = bi * words;
                    let merge_succ = |s: usize, live_in: &[u64], live_out: &mut [u64]| {
                        if s < n {
                            let srow = s * words;
                            for w in 0..words {
                                live_out[row + w] |= live_in[srow + w];
                            }
                        }
                    };
                    match &f.blocks[bi].term {
                        Terminator::Br { target, .. } => {
                            merge_succ(*target as usize, &live_in, &mut live_out);
                        }
                        Terminator::BrIf {
                            then_blk, else_blk, ..
                        } => {
                            merge_succ(*then_blk as usize, &live_in, &mut live_out);
                            merge_succ(*else_blk as usize, &live_in, &mut live_out);
                        }
                        Terminator::BrTable {
                            targets, default, ..
                        } => {
                            for e in f.edges(*targets) {
                                merge_succ(e.0 as usize, &live_in, &mut live_out);
                            }
                            merge_succ(default.0 as usize, &live_in, &mut live_out);
                        }
                        Terminator::Return(_)
                        | Terminator::ReturnCall { .. }
                        | Terminator::ReturnCallIndirect { .. }
                        | Terminator::LongJmp { .. }
                        | Terminator::Unreachable => {}
                    }
                    for w in 0..words {
                        let next = use_bits[row + w] | (live_out[row + w] & !def_bits[row + w]);
                        if next != live_in[row + w] {
                            live_in[row + w] = next;
                            changed = true;
                        }
                    }
                }
                if !changed {
                    break;
                }
            }
        }
        Some(Self {
            func_idx,
            f,
            layout,
            captures,
            words,
            live_in,
            live_out,
        })
    }

    fn strictly_dominates(&self, anc: usize, mut bi: usize) -> bool {
        let n = self.f.blocks.len();
        while bi != 0 {
            let p = self.f.blocks[bi].parent as usize;
            if p >= n || p == bi {
                return false;
            }
            if p == anc {
                return true;
            }
            bi = p;
        }
        false
    }

    fn for_each_live_in(&self, bi: usize, mut cb: impl FnMut(u32)) {
        self.for_each_bit(&self.live_in, bi, &mut cb);
    }

    fn for_each_live_out(&self, bi: usize, mut cb: impl FnMut(u32)) {
        self.for_each_bit(&self.live_out, bi, &mut cb);
    }

    fn for_each_bit(&self, bits: &[u64], bi: usize, cb: &mut impl FnMut(u32)) {
        if self.words == 0 {
            return;
        }
        let row = bi * self.words;
        for w in 0..self.words {
            let mut word = bits[row + w];
            while word != 0 {
                let tz = word.trailing_zeros() as usize;
                let k = w * 64 + tz;
                cb(self.captures[k]);
                word &= word - 1;
            }
        }
    }
}

/// Entry-hoisted value lowered either as a direct CLIF SSA `Value` (`!uses_setjmp` functions in
/// valid D74 dominance order) or as a Cranelift `Variable` (`setjmp` functions whose live state is
/// laundered across `_setjmp`, or fallback when an unverified IR lacks dominance order).
#[derive(Clone, Copy)]
enum SsaVal {
    Val(Value),
    Var(Variable),
}

impl SsaVal {
    #[inline]
    fn read(self, b: &mut FunctionBuilder) -> Value {
        match self {
            SsaVal::Val(v) => v,
            SsaVal::Var(var) => b.use_var(var),
        }
    }

    #[cfg(setjmp_rt)]
    #[inline]
    fn as_var(self) -> Variable {
        match self {
            SsaVal::Var(var) => var,
            SsaVal::Val(_) => unreachable!("setjmp functions always lower with SsaVal::Var"),
        }
    }
}

/// Function-flat SSA value table for cross-block dominance uses and freeze stubs (`#3400`, `#3496`).
///
/// Using direct CLIF `Value`s when `!uses_setjmp` avoids declaring thousands of Cranelift
/// `Variable`s on unsealed blocks, which previously forced Cranelift's SSA builder to thread
/// hundreds of speculative loop-header phi parameters across nested loops and blow past the
/// 16 KiB red-zone stack-frame limit (`validate::x86::RED_ZONE`).
enum BlockVals {
    Ssa(Vec<Value>),
    Vars(Vec<Variable>),
}

impl BlockVals {
    #[inline]
    fn read(&self, slot: usize, b: &mut FunctionBuilder) -> Value {
        match self {
            BlockVals::Ssa(vals) => vals[slot],
            BlockVals::Vars(vars) => b.use_var(vars[slot]),
        }
    }

    #[inline]
    fn define(&mut self, slot: usize, val: Value, b: &mut FunctionBuilder) {
        match self {
            BlockVals::Ssa(vals) => vals[slot] = val,
            BlockVals::Vars(vars) => b.def_var(vars[slot], val),
        }
    }

    #[cfg(setjmp_rt)]
    fn as_vars(&self) -> &[Variable] {
        match self {
            BlockVals::Vars(vars) => vars,
            BlockVals::Ssa(_) => unreachable!("setjmp functions always lower with BlockVals::Vars"),
        }
    }
}

/// Specific IR point where a cold `TRAP_FREEZE` stub captures live values.
#[derive(Clone, Copy)]
enum FreezeSite<'a> {
    /// Function-entry safepoint before `block 0`: captures `(0, 0)` with function params.
    Entry { params: &'a [Value] },
    /// Back-edge safepoint to `target` with `edge_args`: captures `(target, 0)` with `target`'s
    /// block params and dominating ancestor live-ins.
    BackEdge {
        target: u32,
        edge_args: &'a [ValIdx],
        vals: &'a [Value],
        block_vals: &'a BlockVals,
    },
    /// Instruction site `(bi, inst_idx)` inside `lower_inst` or `emit_setjmp`.
    Inst {
        bi: usize,
        inst_idx: usize,
        cur_val: usize,
        include_self_operands: bool,
        vals: &'a [Value],
        block_vals: &'a BlockVals,
    },
}

struct LowerCtx<'a> {
    m: &'a IrModule,
    f: &'a Func,
    func_idx: u32,
    lazy: bool,
    local_funcs: &'a std::collections::HashMap<u32, FuncRef>,
    thunks: &'a LocalThunks,
    bound_mode: BoundMode,
    baked_reserved: u64,
    /// Guaranteed minimum runtime reservation (`1 << size_log2` for non-PIC base modules, `0` for
    /// PIC libraries and guest-JIT units). Enforced fail-closed at entry; bounds `in_window`
    /// elision and D74 `CheckedBases` guard reach under `DynamicVmCtx` (#3285).
    min_reserved: u64,
    unit_id: u32,
    ref_func_slots: Option<&'a [u32]>,
    vmctx: SsaVal,
    sret: Option<SsaVal>,
    results: &'a [ValType],
    mem_base: Option<SsaVal>,
    mem_reserved: Option<SsaVal>,
    mem_guard: SsaVal,
    /// Precomputed loop-invariant `usub_sat(mem_reserved, need - 1)` values in `entry_setup` for
    /// `BoundMode::DynamicVmCtx`, keyed by `need = width + offset`.
    dyn_limits: std::collections::HashMap<u64, SsaVal>,
    /// Register-threaded `FuelCell.remaining`, passed in/out across guest calls (#3288),
    /// decremented inline at IR safepoints, and flushed back to `*vmctx.fuel` only at host
    /// boundaries, `setjmp`, traps, and safepoint slow paths (#3285).
    fuel_rem: Variable,
    /// Shared per-function `[i64; MAX_CAP_ARGS]` marshalling buffer for `krt_cap_call`.
    cap_buf: core::cell::Cell<Option<cranelift_codegen::ir::StackSlot>>,
    /// Shared per-function `[u64; FREEZE_BUF_WORDS]` marshalling buffer for `krt_freeze_frame` (#3458).
    freeze_buf: core::cell::Cell<Option<cranelift_codegen::ir::StackSlot>>,
    /// Maximum `sret` return buffer size in bytes across all calls in this function (`#3400`).
    max_sret_bytes: u32,
    /// Shared per-function `sret` return buffer reused across all `Call`/`CallIndirect`/`CallSym`
    /// sites (`#3400`).
    sret_buf: core::cell::Cell<Option<cranelift_codegen::ir::StackSlot>>,
    /// Shared per-function 8-byte output slot reused across `ThreadJoin` and `ContResume` (`#3400`).
    out_slot_8: core::cell::Cell<Option<cranelift_codegen::ir::StackSlot>>,
    /// §2.2 demand-paged access table: `Some((declared_pages, page_shift, pages_table_val))`.
    demand_page: Option<(u64, u32, SsaVal)>,
    /// True when the function contains `Inst::SetJmp`, so every exit drops this frame's checkpoints.
    #[cfg_attr(not(setjmp_rt), allow(dead_code))]
    setjmp_leave: bool,
    /// `#2877`: in a function that uses `setjmp`/`longjmp`, the variable holding its frame pointer,
    /// read once at entry and laundered across each `setjmp` so every use stays validator-provable.
    #[cfg_attr(not(setjmp_rt), allow(dead_code))]
    fp_var: Option<Variable>,
    /// Stage 4 (`#3192`): PIC GOT layout/index maps when compiling a shared library.
    pic: Option<&'a PicLowerInfo>,
    /// Stage 4 (`#3192`): entry-hoisted `vmctx.got` (`Fact::Got`) when `pic.is_some()`.
    got_var: Option<SsaVal>,
    /// True when `call.dyn` / `return_call.dyn` targets may carry a non-zero `KernelFnRecord.got`
    /// (PIC libraries, or base modules that may dynamically install PIC libraries via `cap_id::JIT`
    /// or `CAP_DYN_TYPE_ID`). Standalone non-PIC modules omit the `rec_got` load and swap branch
    /// completely (`#3413`).
    has_pic_callees: bool,
    /// Phase 3 (`#3319`): cold-path `TRAP_FREEZE` frame capture context (`Some` when `freezable`).
    freeze: Option<FreezeCtx<'a>>,
    trap_blk: core::cell::Cell<Option<ClifBlock>>,
    unwind_blk: ClifBlock,
}

impl LowerCtx<'_> {
    fn get_sret_buf(&self, b: &mut FunctionBuilder) -> cranelift_codegen::ir::StackSlot {
        if let Some(s) = self.sret_buf.get() {
            return s;
        }
        debug_assert!(self.max_sret_bytes > 0);
        let s = b.create_sized_stack_slot(StackSlotData::new(
            StackSlotKind::ExplicitSlot,
            self.max_sret_bytes,
            3,
        ));
        self.sret_buf.set(Some(s));
        s
    }

    fn get_out_slot_8(&self, b: &mut FunctionBuilder) -> cranelift_codegen::ir::StackSlot {
        if let Some(s) = self.out_slot_8.get() {
            return s;
        }
        let s = b.create_sized_stack_slot(StackSlotData::new(StackSlotKind::ExplicitSlot, 8, 3));
        self.out_slot_8.set(Some(s));
        s
    }

    fn get_trap_blk(&self, b: &mut FunctionBuilder) -> ClifBlock {
        if let Some(tb) = self.trap_blk.get() {
            return tb;
        }
        let tb = b.create_block();
        b.append_block_param(tb, I64);
        self.trap_blk.set(Some(tb));
        tb
    }
}

/// Fail-closed check for whether a module's `fn_table` may ever hold a PIC `KernelFnRecord` with
/// `got != 0` (`#3413`). Returns `false` only for standalone base modules (`!is_pic && unit_id == 0`)
/// that cannot invoke `Jit` / `dlopen` / dynamic imports.
fn module_may_have_pic_callees(m: &IrModule, is_pic: bool, unit_id: u32) -> bool {
    if is_pic || unit_id != 0 || !m.imports.is_empty() {
        return true;
    }
    for f in &m.funcs {
        for blk in &f.blocks {
            for inst in f.insts_of(blk) {
                match inst {
                    Inst::CallImport { .. } | Inst::CallImportDyn { .. } | Inst::CallSym { .. } => {
                        return true
                    }
                    Inst::CapCall { idx, .. } => {
                        let c = f.cap_call(*idx);
                        let safe = matches!(
                            c.type_id,
                            temen_ir::CAP_SELF_TYPE_ID
                                | temen_ir::CAP_ATTEST_TYPE_ID
                                | temen_ir::cap_id::STREAM
                                | temen_ir::cap_id::EXIT
                                | temen_ir::cap_id::CLOCK
                                | temen_ir::cap_id::ADDRESS_SPACE
                                | temen_ir::cap_id::SHARED_REGION
                                | temen_ir::cap_id::POST
                                | temen_ir::cap_id::BUDGET
                                | temen_ir::cap_id::FREEZE_AUTHORITY
                                | temen_ir::cap_id::ATTESTER
                        );
                        if !safe {
                            return true;
                        }
                    }
                    _ => {}
                }
            }
        }
    }
    false
}

/// Collect whether `f` has any memory op at all, plus every distinct limit key so `DynamicVmCtx`
/// can hoist `mem_guard = umax(mem_reserved, page_size)` (even when every access overflows
/// `width + offset` and redirects straight to `mem_guard`) and each `excl_limit = usub_sat(mem_reserved, key - 1)`
/// once in `entry_setup` outside all loops.
/// For `offset != 0 && width + offset > page`, `emit_confine` adds `offset` with overflow
/// saturation first and bounds against `width` directly.
fn collect_mem_needs(f: &Func) -> (bool, Vec<u64>) {
    let guard = mem::trailing_guard() as u64;
    let mut has_mem = false;
    let mut needs = Vec::new();
    let mut add_need = |offset: u64, width: u32| {
        if let Some(n) = (width as u64).checked_add(offset) {
            let key = if offset != 0 && n > guard {
                width as u64
            } else {
                n
            };
            if !needs.contains(&key) {
                needs.push(key);
            }
        }
    };
    for blk in &f.blocks {
        for inst in f.insts_of(blk) {
            match inst {
                Inst::Load { op, offset, .. } => {
                    has_mem = true;
                    add_need(*offset, op.info().2);
                }
                Inst::Store { op, offset, .. } => {
                    has_mem = true;
                    add_need(*offset, op.info().2);
                }
                Inst::AtomicLoad { ty, offset, .. }
                | Inst::AtomicStore { ty, offset, .. }
                | Inst::AtomicRmw { ty, offset, .. }
                | Inst::AtomicCmpxchg { ty, offset, .. } => {
                    has_mem = true;
                    add_need(*offset, if *ty == IntTy::I32 { 4 } else { 8 });
                }
                Inst::MemCopy { .. } | Inst::MemFill { .. } => {
                    has_mem = true;
                }
                _ => {}
            }
        }
    }
    (has_mem, needs)
}

/// Exhaustive check for whether `f` can emit any non-safepoint `call` (guest call, host thunk,
/// demand-page miss, tail call, or Cranelift float/SIMD libcall). Pure leaf functions whose only
/// call is the cold `PreserveAll` `krt_safepoint_slow` skip the prologue stack check (#3290).
fn func_needs_stack_check(f: &Func, demand_pages: u64, has_mem: bool) -> bool {
    use temen_ir::{FUnOp, VFloatUnOp};
    if demand_pages > 0 && has_mem {
        return true;
    }
    for blk in &f.blocks {
        match blk.term {
            Terminator::ReturnCall { .. }
            | Terminator::ReturnCallIndirect { .. }
            | Terminator::LongJmp { .. } => return true,
            Terminator::Br { .. }
            | Terminator::BrIf { .. }
            | Terminator::BrTable { .. }
            | Terminator::Return(_)
            | Terminator::Unreachable => {}
        }
        for inst in f.insts_of(blk) {
            let calls = match inst {
                // Pure leaf instructions that never emit a call or Cranelift libcall.
                Inst::ConstI32(_)
                | Inst::ConstI64(_)
                | Inst::ConstF32(_)
                | Inst::ConstF64(_)
                | Inst::ConstV128(_)
                | Inst::RefFunc { .. }
                | Inst::DataSelf { .. }
                | Inst::DataSym { .. }
                | Inst::DataTop
                | Inst::RefSym { .. }
                | Inst::VcpuTlsGet
                | Inst::VcpuTlsSet { .. }
                | Inst::IntBin { .. }
                | Inst::IntBinImm { .. }
                | Inst::IntCmp { .. }
                | Inst::IntCmpImm { .. }
                | Inst::IntUn { .. }
                | Inst::Convert { .. }
                | Inst::Select { .. }
                | Inst::FBin { .. }
                | Inst::FUn {
                    op: FUnOp::Abs | FUnOp::Neg | FUnOp::Sqrt,
                    ..
                }
                | Inst::FCmp { .. }
                | Inst::FToISat { .. }
                | Inst::FToITrap { .. }
                | Inst::IToFConv { .. }
                | Inst::Cast { .. }
                | Inst::WideMul { .. }
                | Inst::WideAddSub { .. }
                | Inst::Load { .. }
                | Inst::Store { .. }
                | Inst::AtomicLoad { .. }
                | Inst::AtomicStore { .. }
                | Inst::AtomicRmw { .. }
                | Inst::AtomicCmpxchg { .. }
                | Inst::AtomicFence { .. }
                | Inst::Splat { .. }
                | Inst::ExtractLane { .. }
                | Inst::ReplaceLane { .. }
                | Inst::VShift { .. }
                | Inst::VBin { .. }
                | Inst::VReduce { .. }
                | Inst::VTernary {
                    op: VTernaryOp::Bitselect,
                    ..
                }
                | Inst::VUn {
                    op:
                        VUnOp::Int(..)
                        | VUnOp::Widen(..)
                        | VUnOp::Convert(..)
                        | VUnOp::Not
                        | VUnOp::Popcnt
                        | VUnOp::ExtAddPairwise { .. }
                        | VUnOp::Float(_, VFloatUnOp::Abs | VFloatUnOp::Neg | VFloatUnOp::Sqrt),
                    ..
                }
                | Inst::Shuffle { .. } => false,
                // Guest calls, host thunks, capability/import ops, concurrency, setjmp, and
                // float/SIMD ops that may lower to a Cranelift libcall on targets without SSE4.1/FMA.
                Inst::Call { .. }
                | Inst::CallIndirect { .. }
                | Inst::CapCall { .. }
                | Inst::CallImport { .. }
                | Inst::CallSym { .. }
                | Inst::CallImportDyn { .. }
                | Inst::ExportHandle { .. }
                | Inst::ImportAttach { .. }
                | Inst::CapSelfTypeId { .. }
                | Inst::CapSelfCovers { .. }
                | Inst::MemCopy { .. }
                | Inst::MemFill { .. }
                | Inst::MemoryWait { .. }
                | Inst::MemoryNotify { .. }
                | Inst::ThreadSpawn { .. }
                | Inst::ThreadJoin { .. }
                | Inst::ContNew { .. }
                | Inst::ContResume { .. }
                | Inst::Suspend { .. }
                | Inst::SetJmp { .. }
                | Inst::Fma { .. }
                | Inst::VTernary {
                    op: VTernaryOp::Fma { .. },
                    ..
                }
                | Inst::FUn {
                    op: FUnOp::Ceil | FUnOp::Floor | FUnOp::Trunc | FUnOp::Nearest,
                    ..
                }
                | Inst::VUn {
                    op:
                        VUnOp::Float(
                            _,
                            VFloatUnOp::Ceil
                            | VFloatUnOp::Floor
                            | VFloatUnOp::Trunc
                            | VFloatUnOp::Nearest,
                        ),
                    ..
                } => true,
            };
            if calls {
                return true;
            }
        }
    }
    false
}

/// Scan `f` for the maximum `sret` return-buffer size in bytes across all calls so `LowerCtx`
/// can allocate one shared `sret_buf` per function (`#3400`).
fn collect_max_sret_bytes(m: &IrModule, f: &Func, is_pic: bool) -> u32 {
    let mut max_results = 0usize;
    for blk in &f.blocks {
        for inst in f.insts_of(blk) {
            let results: Option<&[ValType]> = match inst {
                Inst::Call { func, .. } => {
                    m.funcs.get(*func as usize).map(|c| c.results.as_slice())
                }
                Inst::CallIndirect { ty, .. } => {
                    func_sig(m, *ty).ok().map(|ft| ft.results.as_slice())
                }
                Inst::CallSym { import, .. } if is_pic => {
                    m.import_op_sig(*import, 0).map(|ft| ft.results.as_slice())
                }
                _ => None,
            };
            if let Some(res) = results {
                if uses_sret(res) {
                    max_results = max_results.max(res.len());
                }
            }
        }
    }
    (max_results * 8) as u32
}

/// Compute CFG reachability from block `0` and check whether all reachable blocks satisfy D74
/// dominance-certificate order (`parent < bi`, cross-block operands from strict ancestors, edges
/// targeting blocks whose parent dominates the source). Linear O(N + E) via Euler-tour intervals.
fn compute_reachable_and_dom_ok(
    f: &Func,
    def_blk: &[u32],
) -> (Vec<bool>, bool, Vec<u32>, Vec<u32>) {
    let n = f.blocks.len();
    let mut reachable = vec![false; n];
    if n == 0 {
        return (reachable, true, Vec::new(), Vec::new());
    }
    let mut stack = vec![0usize];
    reachable[0] = true;
    while let Some(bi) = stack.pop() {
        let mut push = |t: u32| {
            let ti = t as usize;
            if ti < n && !reachable[ti] {
                reachable[ti] = true;
                stack.push(ti);
            }
        };
        match &f.blocks[bi].term {
            Terminator::Br { target, .. } => push(*target),
            Terminator::BrIf {
                then_blk, else_blk, ..
            } => {
                push(*then_blk);
                push(*else_blk);
            }
            Terminator::BrTable {
                targets, default, ..
            } => {
                for &(t, _) in f.edges(*targets) {
                    push(t);
                }
                push(default.0);
            }
            Terminator::Return(_)
            | Terminator::ReturnCall { .. }
            | Terminator::ReturnCallIndirect { .. }
            | Terminator::LongJmp { .. }
            | Terminator::Unreachable => {}
        }
    }

    for (bi, blk) in f.blocks.iter().enumerate().skip(1) {
        if !reachable[bi] {
            continue;
        }
        let p = blk.parent as usize;
        if p >= bi || !reachable[p] {
            return (reachable, false, Vec::new(), Vec::new());
        }
    }

    // O(N) Euler-tour numbering over reachable blocks' `parent` tree.
    let mut size = vec![1u32; n];
    let mut pre = vec![0u32; n];
    for bi in (1..n).rev() {
        if reachable[bi] {
            let p = f.blocks[bi].parent as usize;
            size[p] += size[bi];
        }
    }
    let mut cursor = vec![1u32; n];
    for bi in 1..n {
        if reachable[bi] {
            let p = f.blocks[bi].parent as usize;
            pre[bi] = pre[p] + cursor[p];
            cursor[p] += size[bi];
        }
    }
    let is_ancestor = |anc: usize, cur: usize| -> bool {
        pre[anc] <= pre[cur] && pre[cur] < pre[anc] + size[anc]
    };

    for (bi, blk) in f.blocks.iter().enumerate() {
        if !reachable[bi] {
            continue;
        }
        let mut ops_ok = true;
        let mut check_op = |v: &u32| {
            let Some(&ab) = def_blk.get(*v as usize) else {
                ops_ok = false;
                return;
            };
            let abu = ab as usize;
            if abu != bi && (abu >= bi || !reachable[abu] || !is_ancestor(abu, bi)) {
                ops_ok = false;
            }
        };
        for inst in f.insts_of(blk) {
            inst.for_each_operand(&f.vals, &f.cap_calls, &mut check_op);
        }
        blk.term.for_each_operand(&f.vals, &f.edges, &mut check_op);
        if !ops_ok {
            return (reachable, false, Vec::new(), Vec::new());
        }
        let check_edge = |t: u32| -> bool {
            let ti = t as usize;
            if ti == 0 {
                return true;
            }
            if ti >= n || !reachable[ti] {
                return false;
            }
            let tp = f.blocks[ti].parent as usize;
            is_ancestor(tp, bi)
        };
        let edges_ok = match &blk.term {
            Terminator::Br { target, .. } => check_edge(*target),
            Terminator::BrIf {
                then_blk, else_blk, ..
            } => check_edge(*then_blk) && check_edge(*else_blk),
            Terminator::BrTable {
                targets, default, ..
            } => f.edges(*targets).iter().all(|&(t, _)| check_edge(t)) && check_edge(default.0),
            Terminator::Return(_)
            | Terminator::ReturnCall { .. }
            | Terminator::ReturnCallIndirect { .. }
            | Terminator::LongJmp { .. }
            | Terminator::Unreachable => true,
        };
        if !edges_ok {
            return (reachable, false, Vec::new(), Vec::new());
        }
    }
    (reachable, true, pre, size)
}

/// Resolve trivial / loop-invariant block parameters in direct-SSA mode (`#3540`): when every
/// reachable incoming edge to a non-entry block parameter `p` passes either `p` itself (possibly
/// around a cycle of invariant parameters) or the exact same strictly dominating SSA value `src`,
/// `p` is replaced by `src` directly. This drops redundant loop-header block params (eliminating
/// per-iteration spill reloads/restores for invariant loop bounds) and preserves `in_window` /
/// `CheckedBases` provenance across loops and joins.
fn compute_invariant_params<'a>(
    f: &'a Func,
    def_blk: &[u32],
    block_val_starts: &[u32],
    reachable: &[bool],
    pre: &[u32],
    size: &[u32],
    total_vals: usize,
) -> Vec<Option<ValIdx>> {
    #[derive(Clone, Copy, PartialEq, Eq)]
    enum ParamLat {
        Top,
        Same(ValIdx),
        Varying,
    }

    let n = f.blocks.len();
    let mut in_edges: Vec<Vec<&'a [ValIdx]>> = vec![Vec::new(); n];
    for (bi, blk) in f.blocks.iter().enumerate() {
        if !reachable[bi] {
            continue;
        }
        let mut push_edge = |target: u32, args: &'a [ValIdx]| {
            let ti = target as usize;
            if ti > 0 && ti < n && reachable[ti] {
                in_edges[ti].push(args);
            }
        };
        match &blk.term {
            Terminator::Br { target, args } => push_edge(*target, f.vals(*args)),
            Terminator::BrIf {
                then_blk,
                then_args,
                else_blk,
                else_args,
                ..
            } => {
                push_edge(*then_blk, f.vals(*then_args));
                push_edge(*else_blk, f.vals(*else_args));
            }
            Terminator::BrTable {
                targets, default, ..
            } => {
                for &(t, a) in f.edges(*targets) {
                    push_edge(t, f.vals(a));
                }
                push_edge(default.0, f.vals(default.1));
            }
            Terminator::Return(_)
            | Terminator::ReturnCall { .. }
            | Terminator::ReturnCallIndirect { .. }
            | Terminator::LongJmp { .. }
            | Terminator::Unreachable => {}
        }
    }

    let mut lat: Vec<ParamLat> = (0..total_vals)
        .map(|v| ParamLat::Same(v as ValIdx))
        .collect();
    for (bi, blk) in f.blocks.iter().enumerate().skip(1) {
        if !reachable[bi] {
            continue;
        }
        let base = block_val_starts[bi] as usize;
        for j in 0..f.params_of(blk).len() {
            lat[base + j] = ParamLat::Top;
        }
    }

    loop {
        let mut changed = false;
        for (bi, blk) in f.blocks.iter().enumerate().skip(1) {
            if !reachable[bi] {
                continue;
            }
            let base = block_val_starts[bi] as usize;
            let nparams = f.params_of(blk).len();
            let edges = &in_edges[bi];
            for j in 0..nparams {
                let p = base + j;
                if lat[p] == ParamLat::Varying {
                    continue;
                }
                let mut acc = ParamLat::Top;
                for args in edges {
                    let l = args
                        .get(j)
                        .map(|&a| lat[a as usize])
                        .unwrap_or(ParamLat::Varying);
                    acc = match (acc, l) {
                        (ParamLat::Top, x) | (x, ParamLat::Top) => x,
                        (ParamLat::Same(a), ParamLat::Same(b)) if a == b => ParamLat::Same(a),
                        _ => ParamLat::Varying,
                    };
                    if acc == ParamLat::Varying {
                        break;
                    }
                }
                if acc != lat[p] {
                    lat[p] = acc;
                    changed = true;
                }
            }
        }
        if !changed {
            break;
        }
    }

    let mut alias = vec![None; total_vals];
    for (bi, blk) in f.blocks.iter().enumerate().skip(1) {
        if !reachable[bi] {
            continue;
        }
        let base = block_val_starts[bi] as usize;
        for j in 0..f.params_of(blk).len() {
            let p = base + j;
            if let ParamLat::Same(src) = lat[p] {
                let db = def_blk[src as usize] as usize;
                // Strictly dominates `bi` (and `db < bi`, so `vals[src]` / `ubs[src]` are already
                // populated when lowering block `bi`).
                if db < bi && pre[db] <= pre[bi] && pre[bi] < pre[db] + size[db] {
                    alias[p] = Some(src);
                }
            }
        }
    }
    alias
}

type SrcLocsMap = std::collections::HashMap<(u32, u32, u32), u32>;
type VarLabelsMap = std::collections::HashMap<u32, Vec<(u32, u32)>>;

#[allow(clippy::too_many_arguments)]
fn lower_func(
    m: &IrModule,
    func_idx: u32,
    f: &Func,
    local_funcs: &std::collections::HashMap<u32, FuncRef>,
    thunks: &LocalThunks,
    bound_mode: BoundMode,
    baked_reserved: u64,
    min_reserved: u64,
    demand_pages: u64,
    unit_id: u32,
    ref_func_slots: Option<&[u32]>,
    pic: Option<&PicLowerInfo>,
    srclocs: Option<&SrcLocsMap>,
    var_labels: Option<&VarLabelsMap>,
    freezable: bool,
    lazy: bool,
    has_pic_callees: bool,
    clif_func: &mut cranelift_codegen::ir::Function,
    fb_ctx: &mut FunctionBuilderContext,
) -> Result<(), KernelCompileError> {
    let has_setjmp = f.blocks.iter().any(|blk| {
        f.insts_of(blk)
            .iter()
            .any(|i| matches!(i, Inst::SetJmp { .. }))
    });
    let uses_setjmp = f.uses_setjmp();
    if uses_setjmp && !cfg!(setjmp_rt) {
        return Err(KernelCompileError::Unsupported("setjmp"));
    }

    let fn_results: Vec<usize> = m.funcs.iter().map(|ff| ff.results.len()).collect();
    let (def_blk, block_val_starts) = f.def_blocks(&fn_results, &m.imports, &m.types);
    let (reachable, dom_ok, dom_pre, dom_size) = compute_reachable_and_dom_ok(f, &def_blk);
    let use_direct_ssa = !uses_setjmp && dom_ok;

    let sret = uses_sret(&f.results);
    let mut ret_tys: Vec<Type> = Vec::with_capacity(1 + if sret { 0 } else { f.results.len() });
    ret_tys.push(I64); // threaded fuel_rem
    if !sret {
        for &t in &f.results {
            ret_tys.push(clif_ty(t)?);
        }
    }
    let val_types = temen_verify::func_value_types(f, &m.funcs, &m.imports, &m.types);
    let total_vals = val_types.len();
    let param_alias = if use_direct_ssa {
        compute_invariant_params(
            f,
            &def_blk,
            &block_val_starts,
            &reachable,
            &dom_pre,
            &dom_size,
            total_vals,
        )
    } else {
        vec![None; total_vals]
    };
    let (has_mem, raw_mem_needs) = collect_mem_needs(f);
    let (has_dyn_mem, mem_needs) = if bound_mode == BoundMode::DynamicVmCtx && has_mem {
        (true, raw_mem_needs)
    } else {
        (false, Vec::new())
    };
    let max_sret_bytes = collect_max_sret_bytes(m, f, pic.is_some());

    let mut b = FunctionBuilder::new(clif_func, fb_ctx);
    let fuel_rem_var = b.declare_var(I64);
    let fp_var = uses_setjmp.then(|| b.declare_var(I64));

    let bind_entry = |b: &mut FunctionBuilder, val: Value| -> SsaVal {
        if use_direct_ssa {
            SsaVal::Val(val)
        } else {
            let var = b.declare_var(I64);
            b.def_var(var, val);
            SsaVal::Var(var)
        }
    };

    // Pre-create one CLIF block per lowered IR block, plus dedicated unwind block (trap_blk is
    // created lazily on first `emit_jump_trap` so trap-free functions emit no dead block).
    let entry_setup = b.create_block();
    b.append_block_params_for_function_params(entry_setup);

    let mut clif_blocks: Vec<Option<ClifBlock>> = Vec::with_capacity(f.blocks.len());
    for (bi, blk) in f.blocks.iter().enumerate() {
        if use_direct_ssa && !reachable[bi] {
            clif_blocks.push(None);
            continue;
        }
        let cb = b.create_block();
        let base = block_val_starts[bi] as usize;
        for (j, &pt) in f.params_of(blk).iter().enumerate() {
            if param_alias[base + j].is_none() {
                b.append_block_param(cb, clif_ty(pt)?);
            }
        }
        clif_blocks.push(Some(cb));
    }
    let unwind_blk = b.create_block();

    // Entry setup block: bind vmctx, optional sret, and register-threaded fuel_rem, check stack
    // limit before any host call, then load mem_base (when used) and hoist `DynamicVmCtx` limits.
    b.switch_to_block(entry_setup);
    b.seal_block(entry_setup);
    let entry_params: Vec<Value> = b.block_params(entry_setup).to_vec();
    let vmctx_val = entry_params[0];
    let vmctx_ssa = bind_entry(&mut b, vmctx_val);
    let sret_ssa = sret.then(|| bind_entry(&mut b, entry_params[1]));
    let fuel_in = entry_params[if sret { 2 } else { 1 }];

    // Always-on software stack-overflow check (STACK_GUARD.md) for any function that may make a
    // non-safepoint call. Pure leaf functions skip it (#3290): every caller verified `RED_ZONE`
    // margin, `validate::x86` enforces `frame <= RED_ZONE`, and cold `PreserveAll`
    // `krt_safepoint_slow` is I5-exempt. `OFF_STACK_LIMIT` already includes `RED_ZONE`.
    if func_needs_stack_check(f, demand_pages, has_mem) {
        let limit = b
            .ins()
            .load(I64, MemFlags::trusted(), vmctx_val, OFF_STACK_LIMIT);
        let sp = b.ins().get_stack_pointer(I64);
        let ov = b.ins().icmp(IntCC::UnsignedLessThan, sp, limit);
        let stack_ov = b.create_block();
        let stack_ok = b.create_block();
        b.ins().brif(ov, stack_ov, &[], stack_ok, &[]);
        b.switch_to_block(stack_ov);
        b.set_cold_block(stack_ov);
        let fp = b.ins().load(I64, MemFlags::trusted(), vmctx_val, OFF_FUEL);
        b.ins().store(MemFlags::trusted(), fuel_in, fp, 0);
        let tc = b.ins().iconst(I64, Trap::StackOverflow.code());
        b.ins()
            .store(MemFlags::trusted(), tc, vmctx_val, OFF_TRAP_CODE);
        let mut rets: Vec<Value> = ret_tys.iter().map(|&t| zero_val(&mut b, t)).collect();
        rets[0] = b.ins().iconst(I64, -1);
        b.ins().return_(&rets);
        b.switch_to_block(stack_ok);
        b.seal_block(stack_ov);
        b.seal_block(stack_ok);
    }

    b.def_var(fuel_rem_var, fuel_in);
    let mem_base_ssa = has_mem.then(|| {
        let mem_base = b.ins().load(
            I64,
            MemFlags::trusted().with_readonly(),
            vmctx_val,
            OFF_MEM_BASE,
        );
        bind_entry(&mut b, mem_base)
    });
    let got_ssa = pic.is_some().then(|| {
        let got_ptr = b.ins().load(I64, MemFlags::trusted(), vmctx_val, OFF_GOT);
        bind_entry(&mut b, got_ptr)
    });
    if let Some(fv) = fp_var {
        let fp = b.ins().get_frame_pointer(I64);
        b.def_var(fv, fp);
    }
    let demand_page = (demand_pages > 0 && has_mem).then(|| {
        let tbl = b.ins().load(
            I64,
            MemFlags::trusted().with_readonly(),
            vmctx_val,
            OFF_PAGES,
        );
        let pv = bind_entry(&mut b, tbl);
        let shift = (mem::page_size() as u64).trailing_zeros();
        (demand_pages, shift, pv)
    });

    let mut dyn_limits = std::collections::HashMap::with_capacity(mem_needs.len());
    let (mem_reserved_ssa, mem_guard_ssa) = if has_dyn_mem {
        // Marked `readonly` so Cranelift DCE eliminates `OFF_MEM_RESERVED`, `umax`, and any
        // `usub_sat` limit that goes unused when all accesses are elided via `in_window` or
        // handled via `CheckedBases`.
        let mem_reserved = b.ins().load(
            I64,
            MemFlags::trusted().with_readonly(),
            vmctx_val,
            OFF_MEM_RESERVED,
        );
        let mr_ssa = bind_entry(&mut b, mem_reserved);
        // Both `mem_reserved` and `page_size` are powers of two, so the trailing `PROT_NONE` guard
        // offset `round_up(mem_reserved, page_size)` equals `umax(mem_reserved, page_size)`.
        // When `min_reserved` already guarantees a page-aligned reservation `>= page_size` (every
        // standard window; `min_reserved == 0` for PIC libraries and guest-JIT units), `mem_guard`
        // is identically `mem_reserved` — eliding `umax` from the prologue and saving a live
        // register across calls.
        let page = mem::page_size() as u64;
        let mg_ssa = if min_reserved >= page && min_reserved.is_multiple_of(page) {
            mr_ssa
        } else {
            let page_v = b.ins().iconst(I64, page as i64);
            let mem_guard = b.ins().umax(mem_reserved, page_v);
            bind_entry(&mut b, mem_guard)
        };

        for &need in &mem_needs {
            let sub = need - 1;
            let excl = if sub == 0 {
                mem_reserved
            } else {
                let sub_v = b.ins().iconst(I64, sub as i64);
                let zero = b.ins().iconst(I64, 0);
                let ok = b
                    .ins()
                    .icmp(IntCC::UnsignedGreaterThanOrEqual, mem_reserved, sub_v);
                let diff = b.ins().isub(mem_reserved, sub_v);
                b.ins().select(ok, diff, zero)
            };
            dyn_limits.insert(need, bind_entry(&mut b, excl));
        }
        (Some(mr_ssa), mg_ssa)
    } else {
        let page_v = b.ins().iconst(I64, mem::page_size() as i64);
        (None, bind_entry(&mut b, page_v))
    };

    let freeze = if freezable {
        FreezeCtx::new(m, func_idx, f)
    } else {
        None
    };

    let lctx = LowerCtx {
        m,
        f,
        func_idx,
        lazy,
        local_funcs,
        thunks,
        bound_mode,
        baked_reserved,
        min_reserved,
        unit_id,
        ref_func_slots,
        vmctx: vmctx_ssa,
        sret: sret_ssa,
        results: &f.results,
        mem_base: mem_base_ssa,
        mem_reserved: mem_reserved_ssa,
        mem_guard: mem_guard_ssa,
        dyn_limits,
        fuel_rem: fuel_rem_var,
        cap_buf: core::cell::Cell::new(None),
        freeze_buf: core::cell::Cell::new(None),
        max_sret_bytes,
        sret_buf: core::cell::Cell::new(None),
        out_slot_8: core::cell::Cell::new(None),
        demand_page,
        setjmp_leave: has_setjmp,
        fp_var,
        pic,
        got_var: got_ssa,
        has_pic_callees,
        freeze,
        trap_blk: core::cell::Cell::new(None),
        unwind_blk,
    };

    let param_start = if sret_ssa.is_some() { 3 } else { 2 };
    let init_args: Vec<BlockArg> = entry_params[param_start..]
        .iter()
        .copied()
        .map(BlockArg::Value)
        .collect();
    // Charge function-entry IR safepoint (Invariant 9) and jump straight to block 0.
    emit_safepoint_jump(
        &mut b,
        &lctx,
        Some(FreezeSite::Entry {
            params: &entry_params[param_start..],
        }),
        clif_blocks[0].expect("entry block 0 reachable"),
        &init_args,
    );

    // Function-flat SSA value table (`0..total_vals`): direct CLIF `Value`s when `!uses_setjmp`
    // and D74 dominance holds, falling back to Cranelift `Variable`s only when `setjmp`
    // laundering is needed.
    let mut vals: Vec<Value> = vec![Value::from_u32(0); total_vals];
    let mut ubs: Vec<u64> = vec![temen_ir::bounds::UB_TOP; total_vals];
    let mut block_vals = if use_direct_ssa {
        BlockVals::Ssa(vec![Value::from_u32(0); total_vals])
    } else {
        let mut vars: Vec<Variable> = Vec::with_capacity(total_vals);
        for &vt in &val_types {
            vars.push(b.declare_var(clif_ty(vt)?));
        }
        BlockVals::Vars(vars)
    };

    let aligns: Vec<u8> = if lctx.demand_page.is_some() {
        compute_demand_page_aligns(f, m, &fn_results, &block_val_starts, &reachable, total_vals)
    } else {
        Vec::new()
    };
    let mut checked = CheckedBases::new(&lctx, uses_setjmp, f.blocks.len());
    for (bi, blk) in f.blocks.iter().enumerate() {
        let Some(cb) = clif_blocks[bi] else {
            continue;
        };
        b.switch_to_block(cb);
        checked.enter(bi, blk.parent as usize);
        let mut next_slot = block_val_starts[bi] as usize;
        let params: Vec<Value> = b.block_params(cb).to_vec();
        let mut param_cursor = 0usize;
        for _ in 0..f.params_of(blk).len() {
            let (pv, ub) = if let Some(src) = param_alias[next_slot] {
                let s = src as usize;
                (vals[s], ubs[s])
            } else {
                let pv = params[param_cursor];
                param_cursor += 1;
                (pv, temen_ir::bounds::UB_TOP)
            };
            block_vals.define(next_slot, pv, &mut b);
            vals[next_slot] = pv;
            ubs[next_slot] = ub;
            next_slot += 1;
        }
        debug_assert_eq!(param_cursor, params.len());
        // In `setjmp` / `!dom_ok` mode (`BlockVals::Vars`), refresh any cross-block operands read
        // by this block from their Cranelift `Variable` so values laundered across `_setjmp` stay
        // fresh in `vals`.
        if !use_direct_ssa {
            let bi_u32 = bi as u32;
            let mut reload = |v: &u32| {
                let vi = *v as usize;
                if vi < def_blk.len() && def_blk[vi] != bi_u32 {
                    vals[vi] = block_vals.read(vi, &mut b);
                }
            };
            for inst in f.insts_of(blk) {
                inst.for_each_operand(&f.vals, &f.cap_calls, &mut reload);
            }
            blk.term.for_each_operand(&f.vals, &f.edges, &mut reload);
        }

        for (inst_idx, inst) in f.insts_of(blk).iter().enumerate() {
            if let Some(map) = srclocs {
                if let Some(&loc) = map.get(&(func_idx, bi as u32, inst_idx as u32)) {
                    b.set_srcloc(cranelift_codegen::ir::SourceLoc::new(loc));
                }
            }
            if let Inst::SetJmp { buf } = inst {
                checked.forget();
                let r = emit_setjmp(
                    &mut b,
                    &lctx,
                    f,
                    bi,
                    inst_idx,
                    next_slot,
                    &def_blk,
                    *buf,
                    &mut vals,
                    &block_vals,
                )?;
                block_vals.define(next_slot, r, &mut b);
                vals[next_slot] = r;
                ubs[next_slot] = temen_ir::bounds::UB_TOP;
                next_slot += 1;
                continue;
            }
            let produced = lower_inst(
                &mut b,
                &lctx,
                bi,
                inst_idx,
                next_slot,
                inst,
                &vals,
                &ubs,
                &aligns,
                &block_vals,
                &mut checked,
            )?;
            if produced.len() == 1 {
                let v = produced[0];
                // Keep elision strictly within the bounds `validate::x86` / `validate::aarch64`
                // can re-prove from emitted machine code: `ConstI32` and `ExtendI32U` preserve
                // exact constant bounds (which Cranelift folds into `Const` / disp32), while
                // 32-bit ALU writes zero-extend to `Bounded(2^32)` (`Eff::Wr32`), and bitwise
                // `or`/`xor` are unmodeled for upper bounds.
                let ub = match inst {
                    Inst::IntBin { ty: IntTy::I32, .. }
                    | Inst::IntBinImm { ty: IntTy::I32, .. }
                    | Inst::Convert {
                        op: ConvOp::WrapI64,
                        ..
                    } => u64::from(u32::MAX),
                    Inst::IntBin {
                        op: BinOp::Or | BinOp::Xor,
                        ..
                    }
                    | Inst::IntBinImm {
                        op: BinOp::Or | BinOp::Xor,
                        ..
                    } => temen_ir::bounds::UB_TOP,
                    _ => temen_ir::bounds::ub_of(inst, &ubs),
                };
                checked.note(v, inst, &vals);
                block_vals.define(next_slot, v, &mut b);
                vals[next_slot] = v;
                ubs[next_slot] = ub;
                next_slot += 1;
            } else {
                for v in produced {
                    block_vals.define(next_slot, v, &mut b);
                    vals[next_slot] = v;
                    ubs[next_slot] = temen_ir::bounds::UB_TOP;
                    next_slot += 1;
                }
            }
        }

        lower_term(
            &mut b,
            &lctx,
            bi as u32,
            &blk.term,
            &vals,
            &block_vals,
            &clif_blocks,
            &block_val_starts,
            &param_alias,
        )?;
        checked.leave(bi);
    }

    if let Some(map) = var_labels {
        if let Some(points) = map.get(&func_idx) {
            for &(value, label) in points {
                let vi = value as usize;
                if vi < def_blk.len() && clif_blocks[def_blk[vi] as usize].is_some() {
                    b.set_val_label(vals[vi], cranelift_codegen::ir::ValueLabel::from_u32(label));
                }
            }
        }
    }

    // Trap block (only emitted if at least one `emit_jump_trap` created it): flush register-cached
    // fuel, record software trap code in vmctx.trap_code, and unwind. `unwind_blk` does not flush
    // because callers jumping directly there via `emit_check_trap` already flushed before calling
    // the trapping callee.
    if let Some(trap_blk) = lctx.trap_blk.get() {
        b.switch_to_block(trap_blk);
        b.set_cold_block(trap_blk);
        emit_fuel_flush(&mut b, &lctx);
        let code = b.block_params(trap_blk)[0];
        let vm = lctx.vmctx.read(&mut b);
        b.ins().store(MemFlags::trusted(), code, vm, OFF_TRAP_CODE);
        b.ins().jump(unwind_blk, &[]);
    }

    b.switch_to_block(unwind_blk);
    b.set_cold_block(unwind_blk);
    emit_setjmp_leave(&mut b, &lctx);
    let mut rets: Vec<Value> = ret_tys.iter().map(|&t| zero_val(&mut b, t)).collect();
    rets[0] = b.ins().iconst(I64, -1);
    b.ins().return_(&rets);

    b.seal_all_blocks();
    b.finalize();
    Ok(())
}

/// Drop this frame's `setjmp` checkpoints before returning, tail-calling, or unwinding.
fn emit_setjmp_leave(b: &mut FunctionBuilder, lctx: &LowerCtx) {
    #[cfg(setjmp_rt)]
    {
        if lctx.setjmp_leave {
            let vm = lctx.vmctx.read(b);
            let fp = b.use_var(lctx.fp_var.expect("fp_var set when setjmp_leave"));
            b.ins().call(lctx.thunks.setjmp_leave, &[vm, fp]);
        }
    }
    #[cfg(not(setjmp_rt))]
    {
        let _ = (b, lctx);
    }
}

/// Capture the trapping frame chain under `-g` (`krt_trap_capture`, §5 W3) and jump to `trap_blk`.
#[inline]
fn emit_jump_trap(b: &mut FunctionBuilder, lctx: &LowerCtx, tc: Value) {
    if let Some(trapping) = b.current_block() {
        b.set_cold_block(trapping);
    }
    if let Some(cap_fn) = lctx.thunks.trap_capture {
        let fp = b.ins().get_frame_pointer(I64);
        b.ins().call(cap_fn, &[fp]);
    }
    let tb = lctx.get_trap_blk(b);
    b.ins().jump(tb, &[BlockArg::Value(tc)]);
}

/// Emit `Inst::SetJmp` with `#2537`/`#2652` explicit stack-slot laundering of every live IR value
/// and context variable across the inline `_setjmp(slot)` call.
#[allow(clippy::too_many_arguments)]
fn emit_setjmp(
    b: &mut FunctionBuilder,
    lctx: &LowerCtx,
    f: &Func,
    bi: usize,
    inst_idx: usize,
    cur_val: usize,
    def_blk: &[u32],
    buf: ValIdx,
    vals: &mut [Value],
    block_vals: &BlockVals,
) -> Result<Value, KernelCompileError> {
    #[cfg(not(setjmp_rt))]
    {
        let _ = (
            b, lctx, f, bi, inst_idx, cur_val, def_blk, buf, vals, block_vals,
        );
        Err(KernelCompileError::Unsupported("setjmp"))
    }
    #[cfg(setjmp_rt)]
    {
        const STRIDE: usize = 16; // 16-byte aligned so v128 values fit natively.
        let vars = block_vals.as_vars();
        let bufv = vals[buf as usize];
        let blk = &f.blocks[bi];

        // 1. Collect strict ancestors of `bi` so we can launder every defined value (in `bi` or
        //    any strict ancestor of `bi`) that may be read later in `bi` or in any block dominated
        //    by `bi`.
        let mut strict_ancestors = std::collections::BTreeSet::new();
        {
            let mut cur = bi;
            while cur != 0 {
                let p = f.blocks[cur].parent as usize;
                strict_ancestors.insert(p);
                cur = p;
            }
        }
        let mut live_vals = std::collections::BTreeSet::new();
        let mut note_if_defined = |v: &u32| {
            let vi = *v as usize;
            if vi >= def_blk.len() {
                return;
            }
            let db = def_blk[vi] as usize;
            if (db == bi && vi < cur_val) || strict_ancestors.contains(&db) {
                live_vals.insert(vi);
            }
        };
        for inst in &f.insts_of(blk)[inst_idx + 1..] {
            inst.for_each_operand(&f.vals, &f.cap_calls, &mut note_if_defined);
        }
        blk.term
            .for_each_operand(&f.vals, &f.edges, &mut note_if_defined);
        for (other_i, other) in f.blocks.iter().enumerate() {
            if other_i == bi {
                continue;
            }
            // Check if `bi` dominates `other_i`.
            let mut dom = false;
            let mut cur = other_i;
            loop {
                if cur == bi {
                    dom = true;
                    break;
                }
                if cur == 0 {
                    break;
                }
                cur = f.blocks[cur].parent as usize;
            }
            if !dom {
                continue;
            }
            for inst in f.insts_of(other) {
                inst.for_each_operand(&f.vals, &f.cap_calls, &mut note_if_defined);
            }
            other
                .term
                .for_each_operand(&f.vals, &f.edges, &mut note_if_defined);
        }

        // 2. Collect LowerCtx variables (including hoisted `DynamicVmCtx` limits, `sret`, `fp_var`,
        //    and `demand_page` table pointer). `fuel_ptr`/`fuel_rem` are flushed before `_setjmp`
        //    and reloaded fresh after it returns (covering both initial return and `longjmp`).
        let mut ctx_vars = vec![lctx.vmctx.as_var(), lctx.mem_guard.as_var()];
        if let Some(mv) = lctx.mem_base {
            ctx_vars.push(mv.as_var());
        }
        if let Some(mr) = lctx.mem_reserved {
            ctx_vars.push(mr.as_var());
        }
        if let Some(sv) = lctx.sret {
            ctx_vars.push(sv.as_var());
        }
        if let Some(fp) = lctx.fp_var {
            ctx_vars.push(fp);
        }
        if let Some((_, _, pv)) = lctx.demand_page {
            ctx_vars.push(pv.as_var());
        }
        if let Some(gv) = lctx.got_var {
            ctx_vars.push(gv.as_var());
        }
        let mut lim_keys: Vec<u64> = lctx.dyn_limits.keys().copied().collect();
        lim_keys.sort_unstable();
        for k in lim_keys {
            ctx_vars.push(lctx.dyn_limits[&k].as_var());
        }

        let mut val_saved: Vec<(usize, Type, Value)> = Vec::with_capacity(live_vals.len());
        for vi in live_vals {
            let v = b.use_var(vars[vi]);
            val_saved.push((vi, b.func.dfg.value_type(v), v));
        }
        let mut ctx_saved: Vec<(Variable, Type, Value)> = Vec::with_capacity(ctx_vars.len());
        for var in ctx_vars {
            let v = b.use_var(var);
            ctx_saved.push((var, b.func.dfg.value_type(v), v));
        }

        let total = val_saved.len() + ctx_saved.len();
        let slot = b.create_sized_stack_slot(StackSlotData::new(
            StackSlotKind::ExplicitSlot,
            (total * STRIDE) as u32,
            4,
        ));
        let mut k = 0usize;
        for &(_, _, v) in &val_saved {
            b.ins().stack_store(v, slot, (k * STRIDE) as i32);
            k += 1;
        }
        for &(_, _, v) in &ctx_saved {
            b.ins().stack_store(v, slot, (k * STRIDE) as i32);
            k += 1;
        }

        // 3. Flush register-cached fuel, allocate checkpoint slot, and call libc `_setjmp` inline.
        emit_fuel_flush(b, lctx);
        let vm = lctx.vmctx.read(b);
        let fp = b.use_var(lctx.fp_var.expect("fp_var set when uses_setjmp"));
        let c1 = b.ins().call(lctx.thunks.setjmp_slot, &[vm, fp, bufv]);
        let jbuf = b.inst_results(c1)[0];
        let c2 = b.ins().call(lctx.thunks.setjmp, &[jbuf]);
        let r = b.inst_results(c2)[0];

        // 4. Reload all laundered values and redefine SSA Variables before reading vmctx trap.
        let mut k = 0usize;
        for &(vi, ty, _) in &val_saved {
            let v = b.ins().stack_load(ty, slot, (k * STRIDE) as i32);
            vals[vi] = v;
            b.def_var(vars[vi], v);
            k += 1;
        }
        for &(var, ty, _) in &ctx_saved {
            let v = b.ins().stack_load(ty, slot, (k * STRIDE) as i32);
            b.def_var(var, v);
            k += 1;
        }

        emit_check_trap(b, lctx, None);
        emit_fuel_reload(b, lctx);
        Ok(r)
    }
}

fn zero_val(b: &mut FunctionBuilder, ty: Type) -> Value {
    if ty == F32 {
        b.ins().f32const(0.0)
    } else if ty == F64 {
        b.ins().f64const(0.0)
    } else if ty.is_vector() {
        let bytes = vec![0u8; ty.bytes() as usize];
        let zc = b.func.dfg.constants.insert(ConstantData::from(&bytes[..]));
        b.ins().vconst(ty, zc)
    } else {
        b.ins().iconst(ty, 0)
    }
}

/// Emit cold-path `TRAP_FREEZE` capture calls (`krt_freeze_begin_frame` / `krt_freeze_frame`)
/// for `site` (`#3319`). Never rejoins the hot path: caller jumps straight to `lctx.unwind_blk`.
fn emit_freeze_stub(
    b: &mut FunctionBuilder,
    lctx: &LowerCtx,
    fctx: &FreezeCtx,
    site: FreezeSite<'_>,
) {
    let vm = lctx.vmctx.read(b);
    let unit_func_v = if let Some(got_var) = lctx.got_var {
        let got = got_var.read(b);
        let uid = b.ins().load(
            I64,
            MemFlags::trusted(),
            got,
            temen_ir::PicLayout::OFF_UNIT_ID,
        );
        let hi = b.ins().ishl_imm(uid, 32);
        let lo = b.ins().iconst(I64, i64::from(fctx.func_idx));
        b.ins().bor(hi, lo)
    } else {
        let unit_func = (u64::from(lctx.unit_id) << 32) | u64::from(fctx.func_idx);
        b.ins().iconst(I64, unit_func as i64)
    };

    let (block, inst, live): (u32, u32, std::collections::BTreeMap<u32, Value>) = match site {
        FreezeSite::Entry { params } => {
            let mut live = std::collections::BTreeMap::new();
            for (i, &pv) in params.iter().enumerate() {
                if let Some(reg) = fctx.layout.val_reg(i) {
                    live.insert(reg, pv);
                }
            }
            (0, 0, live)
        }
        FreezeSite::BackEdge {
            target,
            edge_args,
            vals,
            block_vals,
        } => {
            let t = target as usize;
            let mut live = std::collections::BTreeMap::new();
            if let Some(base) = fctx.layout.param_base(t) {
                for (k, &arg_idx) in edge_args.iter().enumerate() {
                    live.insert(base + k as u32, vals[arg_idx as usize]);
                }
            }
            fctx.for_each_live_in(t, |v| {
                let anc = fctx.layout.val_def_blk[v as usize] as usize;
                if fctx.strictly_dominates(anc, t) {
                    live.entry(v)
                        .or_insert_with(|| block_vals.read(v as usize, b));
                }
            });
            (target, 0, live)
        }
        FreezeSite::Inst {
            bi,
            inst_idx,
            cur_val,
            include_self_operands,
            vals,
            block_vals,
        } => {
            let blk = &fctx.f.blocks[bi];
            let mut live_local = std::collections::BTreeSet::new();
            let mut note = |v: &u32| {
                let vi = *v as usize;
                if let Some(&db) = fctx.layout.val_def_blk.get(vi) {
                    if (db as usize == bi && vi < cur_val)
                        || fctx.strictly_dominates(db as usize, bi)
                    {
                        live_local.insert(vi);
                    }
                }
            };
            let start = if include_self_operands {
                inst_idx
            } else {
                inst_idx + 1
            };
            for inst in &fctx.f.insts_of(blk)[start..] {
                inst.for_each_operand(&fctx.f.vals, &fctx.f.cap_calls, &mut note);
            }
            blk.term
                .for_each_operand(&fctx.f.vals, &fctx.f.edges, &mut note);
            let mut live = std::collections::BTreeMap::new();
            for vi in live_local {
                live.insert(vi as u32, vals[vi]);
            }
            fctx.for_each_live_out(bi, |v| {
                let vi = v as usize;
                let ab = fctx.layout.val_def_blk[vi] as usize;
                if ab == bi {
                    if vi < cur_val {
                        live.entry(v).or_insert(vals[vi]);
                    }
                } else if fctx.strictly_dominates(ab, bi) {
                    live.entry(v).or_insert_with(|| block_vals.read(vi, b));
                }
            });
            (bi as u32, inst_idx as u32, live)
        }
    };

    let block_inst = (u64::from(block) << 32) | u64::from(inst);
    let block_inst_v = b.ins().iconst(I64, block_inst as i64);

    let mut items: Vec<(u32, u8, Value)> = Vec::with_capacity(live.len());
    for (reg, val) in live {
        let Some(&ty) = fctx.layout.reg_types.get(reg as usize) else {
            continue;
        };
        let tag = match ty {
            ValType::I32 | ValType::Cap => 0u8,
            ValType::I64 | ValType::Ref => 1u8,
            ValType::F32 => 2u8,
            ValType::F64 => 3u8,
            ValType::V128 => 4u8,
        };
        items.push((reg, tag, val));
    }

    if items.is_empty() {
        b.ins().call(
            lctx.thunks.freeze_begin_frame,
            &[vm, unit_func_v, block_inst_v],
        );
        return;
    }

    let slot = match lctx.freeze_buf.get() {
        Some(s) => s,
        None => {
            // 8-byte alignment (`align_shift = 3`) matches `cap_buf` and ensures V128 `stack_store`
            // emits unaligned `movups` at any 8-byte value slot offset.
            let s = b.create_sized_stack_slot(StackSlotData::new(
                StackSlotKind::ExplicitSlot,
                FREEZE_BUF_BYTES,
                3,
            ));
            lctx.freeze_buf.set(Some(s));
            s
        }
    };
    let buf_ptr = b.ins().stack_addr(I64, slot, 0);

    let mut pos = 0usize;
    let mut is_cont = false;
    while pos < items.len() {
        let mut wide = false;
        let mut end = pos;
        let mut val_words = 0usize;
        while end < items.len() {
            let (reg, tag, _) = items[end];
            let need_w = if tag == 4 { 2 } else { 1 };
            let next_wide = wide || reg >= 4096;
            let cap = if next_wide {
                FREEZE_MAX_WIDE_ENTRIES
            } else {
                FREEZE_MAX_COMPACT_ENTRIES
            };
            if (end - pos) >= cap || val_words + need_w > FREEZE_VAL_WORDS {
                break;
            }
            wide = next_wide;
            val_words += need_w;
            end += 1;
        }

        let count = end - pos;
        let mut flags = 0u64;
        if is_cont {
            flags |= FREEZE_FLAG_CONT;
        }
        if wide {
            flags |= FREEZE_FLAG_WIDE;
        }
        let hdr_v = b.ins().iconst(I64, ((flags << 32) | (count as u64)) as i64);
        b.ins().stack_store(hdr_v, slot, 0);

        let chunk = &items[pos..end];
        if wide {
            for (wi, pair) in chunk.chunks(2).enumerate() {
                let mut word = (u64::from(pair[0].0) << 8) | u64::from(pair[0].1);
                if pair.len() == 2 {
                    let hi = (u64::from(pair[1].0) << 8) | u64::from(pair[1].1);
                    word |= hi << 32;
                }
                let tv = b.ins().iconst(I64, word as i64);
                b.ins().stack_store(tv, slot, (8 + wi * 8) as i32);
            }
        } else {
            for (wi, quad) in chunk.chunks(4).enumerate() {
                let mut word = 0u64;
                for (k, &(reg, tag, _)) in quad.iter().enumerate() {
                    let entry = (u64::from(reg) << 4) | u64::from(tag);
                    word |= entry << (k * 16);
                }
                let tv = b.ins().iconst(I64, word as i64);
                b.ins().stack_store(tv, slot, (8 + wi * 8) as i32);
            }
        }

        let mut vw = 0usize;
        for &(_, tag, val) in chunk {
            let off = ((FREEZE_VAL_OFFSET_WORDS + vw) * 8) as i32;
            b.ins().stack_store(val, slot, off);
            vw += if tag == 4 { 2 } else { 1 };
        }

        b.ins().call(
            lctx.thunks.freeze_frame,
            &[vm, unit_func_v, block_inst_v, buf_ptr],
        );
        pos = end;
        is_cont = true;
    }
}

fn emit_check_trap_inner(
    b: &mut FunctionBuilder,
    lctx: &LowerCtx,
    cold_cont: bool,
    site: Option<FreezeSite<'_>>,
) {
    let vm = lctx.vmctx.read(b);
    let code = b.ins().load(I64, MemFlags::trusted(), vm, OFF_TRAP_CODE);
    let cont = b.create_block();
    if cold_cont {
        b.set_cold_block(cont);
    }
    let freeze_pair = lctx.freeze.as_ref().zip(site);
    let cap_fn = lctx.thunks.trap_capture;
    if freeze_pair.is_some() || cap_fn.is_some() {
        let on_trap = b.create_block();
        b.set_cold_block(on_trap);
        b.ins().brif(code, on_trap, &[], cont, &[]);
        b.switch_to_block(on_trap);
        if let Some((fctx, site)) = freeze_pair {
            let is_freeze = b
                .ins()
                .icmp_imm(IntCC::Equal, code, temen_ir::trap_code::FREEZE);
            let freeze_blk = b.create_block();
            b.set_cold_block(freeze_blk);
            let real_trap_blk = if cap_fn.is_some() {
                let blk = b.create_block();
                b.set_cold_block(blk);
                blk
            } else {
                lctx.unwind_blk
            };
            b.ins().brif(is_freeze, freeze_blk, &[], real_trap_blk, &[]);
            b.switch_to_block(freeze_blk);
            emit_freeze_stub(b, lctx, fctx, site);
            b.ins().jump(lctx.unwind_blk, &[]);
            if let Some(cap_fn) = cap_fn {
                b.switch_to_block(real_trap_blk);
                let fp = b.ins().get_frame_pointer(I64);
                b.ins().call(cap_fn, &[fp]);
                b.ins().jump(lctx.unwind_blk, &[]);
            }
        } else if let Some(cap_fn) = cap_fn {
            let fp = b.ins().get_frame_pointer(I64);
            b.ins().call(cap_fn, &[fp]);
            b.ins().jump(lctx.unwind_blk, &[]);
        }
    } else {
        b.ins().brif(code, lctx.unwind_blk, &[], cont, &[]);
    }
    b.switch_to_block(cont);
}

fn emit_check_trap(b: &mut FunctionBuilder, lctx: &LowerCtx, site: Option<FreezeSite<'_>>) {
    emit_check_trap_inner(b, lctx, false, site);
}

/// Like [`emit_check_trap`], marking the continuation block cold so Cranelift keeps the entire
/// slow path (trap check + reload + jump back) out-of-line instead of splitting the hot loop
/// with extra taken jumps (#3285).
fn emit_check_trap_cold(b: &mut FunctionBuilder, lctx: &LowerCtx, site: Option<FreezeSite<'_>>) {
    emit_check_trap_inner(b, lctx, true, site);
}

/// Zero-memory-load post-call trap/freeze check (`#2684`): every guest callee and PIC cap thunk
/// returns `fuel_rem >= 0` (`0..=SAFEPOINT_POLL_STRIDE`) on normal return and sentinel `-1` on
/// any trap or `TRAP_FREEZE` unwind. Only the cold `ret_fuel < 0` block loads `OFF_TRAP_CODE`
/// (and only when `lctx.freeze` is active to distinguish `FREEZE` from an ordinary trap).
fn emit_check_trap_fuel(
    b: &mut FunctionBuilder,
    lctx: &LowerCtx,
    ret_fuel: Value,
    site: Option<FreezeSite<'_>>,
) {
    let trapped = b.ins().icmp_imm(IntCC::SignedLessThan, ret_fuel, 0);
    let cont = b.create_block();
    if let (Some(fctx), Some(site)) = (lctx.freeze.as_ref(), site) {
        let on_trap = b.create_block();
        b.set_cold_block(on_trap);
        b.ins().brif(trapped, on_trap, &[], cont, &[]);
        b.switch_to_block(on_trap);
        let vm = lctx.vmctx.read(b);
        let code = b.ins().load(I64, MemFlags::trusted(), vm, OFF_TRAP_CODE);
        let is_freeze = b
            .ins()
            .icmp_imm(IntCC::Equal, code, temen_ir::trap_code::FREEZE);
        let freeze_blk = b.create_block();
        b.set_cold_block(freeze_blk);
        b.ins()
            .brif(is_freeze, freeze_blk, &[], lctx.unwind_blk, &[]);
        b.switch_to_block(freeze_blk);
        emit_freeze_stub(b, lctx, fctx, site);
        b.ins().jump(lctx.unwind_blk, &[]);
    } else {
        b.ins().brif(trapped, lctx.unwind_blk, &[], cont, &[]);
    }
    b.switch_to_block(cont);
}

/// Flush the register-cached `FuelCell.remaining` back to `*vmctx.fuel`.
#[inline]
fn emit_fuel_flush(b: &mut FunctionBuilder, lctx: &LowerCtx) {
    let vm = lctx.vmctx.read(b);
    let fp = b.ins().load(I64, MemFlags::trusted(), vm, OFF_FUEL);
    let rem = b.use_var(lctx.fuel_rem);
    b.ins().store(MemFlags::trusted(), rem, fp, 0);
}

/// Reload `fuel_rem` from `*vmctx.fuel` after any host call or `setjmp` that may consume fuel,
/// refill fuel, or migrate this fiber onto another carrier.
#[inline]
fn emit_fuel_reload(b: &mut FunctionBuilder, lctx: &LowerCtx) {
    let vm = lctx.vmctx.read(b);
    let fp = b.ins().load(I64, MemFlags::trusted(), vm, OFF_FUEL);
    let rem = b.ins().load(I64, MemFlags::trusted(), fp, 0);
    b.def_var(lctx.fuel_rem, rem);
}

fn emit_safepoint(b: &mut FunctionBuilder, lctx: &LowerCtx, site: Option<FreezeSite<'_>>) {
    emit_safepoint_inner(b, lctx, site, None);
}

fn emit_safepoint_jump(
    b: &mut FunctionBuilder,
    lctx: &LowerCtx,
    site: Option<FreezeSite<'_>>,
    target: ClifBlock,
    args: &[BlockArg],
) {
    emit_safepoint_inner(b, lctx, site, Some((target, args)));
}

fn emit_safepoint_inner(
    b: &mut FunctionBuilder,
    lctx: &LowerCtx,
    site: Option<FreezeSite<'_>>,
    jump_target: Option<(ClifBlock, &[BlockArg])>,
) {
    // Fuel-strided safepoint (#3285): `add r, -1; js slow` (2 instructions, 1 branch, zero memory
    // loads/stores on the hot path). Because `fuel_rem <= SAFEPOINT_POLL_STRIDE` (`<< i64::MAX`),
    // `rem - 1 < 0` (signed) iff `rem == 0`. On underflow, the cold `PreserveAll`
    // `krt_safepoint_slow` trampoline checks `Domain.poll` and refills fuel.
    //
    // When `jump_target` is `Some((target, args))`, both the fast path and the cold refill path
    // branch directly to `target(args)` instead of merging through an intermediate `done` block,
    // avoiding an extra critical-edge split block and redundant `fuel_rem` phi on every loop
    // back-edge (#3540).
    let rem = b.use_var(lctx.fuel_rem);
    let rem1 = b.ins().iadd_imm(rem, -1);
    b.def_var(lctx.fuel_rem, rem1);
    let exhausted = b.ins().icmp_imm(IntCC::SignedLessThan, rem1, 0);
    let slow = b.create_block();
    b.set_cold_block(slow);
    let done = match jump_target {
        Some((target, args)) => {
            b.ins().brif(exhausted, slow, &[], target, args);
            None
        }
        None => {
            let d = b.create_block();
            b.ins().brif(exhausted, slow, &[], d, &[]);
            Some(d)
        }
    };

    b.switch_to_block(slow);
    // `rem == 0`; store `0` so `krt_safepoint_slow` sees the exhausted cell.
    let vm = lctx.vmctx.read(b);
    let fp = b.ins().load(I64, MemFlags::trusted(), vm, OFF_FUEL);
    let zero = b.ins().iconst(I64, 0);
    b.ins().store(MemFlags::trusted(), zero, fp, 0);
    b.ins().call(lctx.thunks.fuel_refill, &[vm]);
    emit_check_trap_cold(b, lctx, site);
    emit_fuel_reload(b, lctx);
    match jump_target {
        Some((target, args)) => {
            b.ins().jump(target, args);
        }
        None => {
            let d = done.unwrap();
            b.ins().jump(d, &[]);
            b.switch_to_block(d);
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ConfineMode {
    /// Bound-proof elision allowed, and non-elided accesses may share a D74 check point
    /// (`Load`, `Store`).
    ElideOrShare,
    /// Bound-proof elision allowed; non-elided accesses emit an exact standalone check
    /// (`V128Load`, `V128Store`, `Atomic*`).
    ElideExact,
}

#[derive(Clone)]
struct CheckPoint {
    root: Value,
    c: i128,
    base: Value,
}

/// D74 check-point sharing (`#2147`, `#3285`): shares one branchless D63 confinement check across
/// accesses derived from the same root pointer within `trailing_guard()` reach, for both
/// `BoundMode::BakedImmediate` and `BoundMode::DynamicVmCtx` (when guaranteed `min_reserved` is a
/// page-aligned multiple `>= page_size` so `mem_guard == mem_reserved` is followed directly by
/// `trailing_guard()` bytes of `PROT_NONE`).
struct CheckedBases {
    reach: i128,
    consts: std::collections::HashMap<Value, i64>,
    roots: std::collections::HashMap<Value, (Value, i128)>,
    points: Vec<CheckPoint>,
    exits: Option<Vec<Vec<CheckPoint>>>,
}

impl CheckedBases {
    fn new(lctx: &LowerCtx, uses_setjmp: bool, nblocks: usize) -> Self {
        let page = mem::page_size() as u64;
        let guaranteed = match lctx.bound_mode {
            BoundMode::BakedImmediate => lctx.baked_reserved,
            BoundMode::DynamicVmCtx => lctx.min_reserved,
        };
        let reach = if guaranteed >= page && guaranteed.is_multiple_of(page) {
            i128::from(mem::trailing_guard() as u64)
        } else {
            0
        };
        CheckedBases {
            reach,
            consts: std::collections::HashMap::new(),
            roots: std::collections::HashMap::new(),
            points: Vec::new(),
            exits: (!uses_setjmp).then(|| vec![Vec::new(); nblocks]),
        }
    }

    fn enter(&mut self, block: usize, parent: usize) {
        self.points = match &self.exits {
            Some(exits) if parent < block => exits[parent].clone(),
            _ => Vec::new(),
        };
    }

    fn leave(&mut self, block: usize) {
        let points = std::mem::take(&mut self.points);
        if let Some(exits) = &mut self.exits {
            exits[block] = points;
        }
    }

    fn forget(&mut self) {
        self.points.clear();
    }

    fn note(&mut self, v: Value, inst: &Inst, vals: &[Value]) {
        if self.reach == 0 {
            return;
        }
        let val = |i: u32| vals.get(i as usize).copied();
        match *inst {
            Inst::ConstI64(k) => {
                self.consts.insert(v, k);
            }
            Inst::IntBin {
                ty: IntTy::I64,
                op: BinOp::Add,
                a,
                b,
            } => {
                let (Some(a), Some(b)) = (val(a), val(b)) else {
                    return;
                };
                if let Some(&k) = self.consts.get(&b) {
                    self.roots.insert(v, self.root_of(a, k));
                } else if let Some(&k) = self.consts.get(&a) {
                    self.roots.insert(v, self.root_of(b, k));
                }
            }
            Inst::IntBin {
                ty: IntTy::I64,
                op: BinOp::Sub,
                a,
                b,
            } => {
                let (Some(a), Some(b)) = (val(a), val(b)) else {
                    return;
                };
                if let Some(&k) = self.consts.get(&b) {
                    self.roots.insert(v, self.root_of(a, -i128::from(k)));
                }
            }
            Inst::IntBinImm {
                ty: IntTy::I64,
                op: BinOp::Add,
                a,
                imm,
            } => {
                if let Some(a) = val(a) {
                    self.roots.insert(v, self.root_of(a, imm));
                }
            }
            Inst::IntBinImm {
                ty: IntTy::I64,
                op: BinOp::Sub,
                a,
                imm,
            } => {
                if let Some(a) = val(a) {
                    self.roots.insert(v, self.root_of(a, -i128::from(imm)));
                }
            }
            Inst::Convert {
                op: ConvOp::ExtendI32U,
                a,
            } => {
                // Repeated zero-extensions of the same i32 SSA value produce the identical u64
                // address, so key them on the i32 source (which can never collide with an i64
                // pointer root) to preserve D74 check-point sharing across unoptimized wasm32
                // or cross-block accesses (#3530).
                if let Some(src) = val(a) {
                    self.roots.insert(v, (src, 0));
                }
            }
            _ => {}
        }
    }

    fn root_of(&self, v: Value, k: impl Into<i128>) -> (Value, i128) {
        let (root, c) = self.roots.get(&v).copied().unwrap_or((v, 0));
        (root, c + k.into())
    }

    fn confine_shared(
        &mut self,
        b: &mut FunctionBuilder,
        lctx: &LowerCtx,
        addr: Value,
        offset: u64,
        width: u32,
    ) -> Option<Value> {
        let span = i128::from(offset) + i128::from(width);
        if span > self.reach {
            return None;
        }
        let (root, c) = self.root_of(addr, 0);
        if let Some(p) = self.points.iter().find(|p| p.root == root) {
            let d = c - p.c;
            if d >= 0 && d + span <= self.reach {
                let total = (d + i128::from(offset)) as i64;
                return Some(if total == 0 {
                    p.base
                } else {
                    b.ins().iadd_imm(p.base, total)
                });
            }
        }
        let base = emit_confine_shared_raw(b, lctx, addr);
        let point = CheckPoint { root, c, base };
        match self.points.iter_mut().find(|p| p.root == root) {
            Some(p) => *p = point,
            None => self.points.push(point),
        }
        Some(if offset == 0 {
            base
        } else {
            b.ins().iadd_imm(base, offset as i64)
        })
    }
}

/// Branchless single-point D63 confinement (`addr < reserved ? mem_base + addr : mem_base + guard`),
/// valid for any access whose span `[0, width)` fits inside `trailing_guard()` on a page-aligned
/// window (`CheckedBases::reach > 0`). Shared by `CheckedBases::confine_shared` and the inline
/// small-span `MemCopy`/`MemFill` fast paths (Invariant 2, Invariant 15).
#[inline]
fn emit_confine_shared_raw(b: &mut FunctionBuilder, lctx: &LowerCtx, addr: Value) -> Value {
    let (reserved, guard) = match lctx.bound_mode {
        BoundMode::BakedImmediate => {
            let r = b.ins().iconst(I64, lctx.baked_reserved as i64);
            (r, r)
        }
        BoundMode::DynamicVmCtx => (
            lctx.mem_reserved
                .expect("mem_reserved when has_dyn_mem")
                .read(b),
            lctx.mem_guard.read(b),
        ),
    };
    let oob = b
        .ins()
        .icmp(IntCC::UnsignedGreaterThanOrEqual, addr, reserved);
    let confined = b.ins().select_spectre_guard(oob, guard, addr);
    let mem_base = lctx
        .mem_base
        .expect("mem_base declared when has_mem")
        .read(b);
    b.ins().iadd(mem_base, confined)
}

/// Maximum byte count for the inline `MemCopy` / `MemFill` fast paths (#3575, porting #2177).
const INLINE_MEM_MAX: u64 = 64;
/// Minimum host page size assumed by the portable single-page fast-path check (`4096 | page_size`
/// on every 4 KiB / 16 KiB / 64 KiB host, keeping `CodeDir` artifacts portable).
const INLINE_PAGE_MIN: u64 = 4096;

/// Overlapping power-of-2 chunk plan `(offset, width)` covering `[0, len)` for `1 <= len <= 64`
/// with at most 4 chunks (`I8X16` / `I64` / `I32` / `I16` / `I8`), never touching outside `[0, len)`.
fn const_mem_chunks(len: u64) -> ([(u64, u32); 4], usize) {
    let mut out = [(0u64, 0u32); 4];
    let mut n = 0usize;
    let w: u64 = if len >= 16 {
        16
    } else if len >= 8 {
        8
    } else if len >= 4 {
        4
    } else if len >= 2 {
        2
    } else {
        1
    };
    let mut off = 0u64;
    while off + w <= len {
        out[n] = (off, w as u32);
        n += 1;
        off += w;
    }
    if off < len {
        out[n] = (len - w, w as u32);
        n += 1;
    }
    (out, n)
}

#[inline]
fn chunk_clif_ty(width: u32) -> Type {
    match width {
        16 => I8X16,
        8 => I64,
        4 => I32,
        2 => I16,
        _ => I8,
    }
}

fn emit_fill_value(b: &mut FunctionBuilder, val: Value, width: u32) -> Value {
    let byte = b.ins().band_imm(val, 0xff);
    match width {
        16 => {
            let b8 = b.ins().ireduce(I8, byte);
            b.ins().splat(I8X16, b8)
        }
        8 => {
            let b64 = b.ins().uextend(I64, byte);
            b.ins().imul_imm(b64, 0x0101_0101_0101_0101u64 as i64)
        }
        4 => b.ins().imul_imm(byte, 0x0101_0101),
        2 => {
            let w16 = b.ins().imul_imm(byte, 0x0101);
            b.ins().ireduce(I16, w16)
        }
        _ => b.ins().ireduce(I8, byte),
    }
}

fn emit_mem_copy_slow(
    b: &mut FunctionBuilder,
    lctx: &LowerCtx,
    dst: Value,
    src: Value,
    len: Value,
    site: Option<FreezeSite<'_>>,
) {
    emit_fuel_flush(b, lctx);
    let vm = lctx.vmctx.read(b);
    b.ins().call(lctx.thunks.mem_copy, &[vm, dst, src, len]);
    emit_check_trap(b, lctx, site);
    emit_fuel_reload(b, lctx);
}

fn emit_mem_fill_slow(
    b: &mut FunctionBuilder,
    lctx: &LowerCtx,
    dst: Value,
    val: Value,
    len: Value,
    site: Option<FreezeSite<'_>>,
) {
    emit_fuel_flush(b, lctx);
    let vm = lctx.vmctx.read(b);
    b.ins().call(lctx.thunks.mem_fill, &[vm, dst, val, len]);
    emit_check_trap(b, lctx, site);
    emit_fuel_reload(b, lctx);
}

/// Inline small constant or single-page dynamic `Inst::MemCopy` through `emit_confine` (#3575).
/// Preserves overlap safety (`memmove`), I21 zero-partial-write semantics across `PROT_READ`/
/// `PROT_NONE` page boundaries (#3004), and self-copy fault behavior.
#[allow(clippy::too_many_arguments)]
fn emit_mem_copy(
    b: &mut FunctionBuilder,
    lctx: &LowerCtx,
    checked: &mut CheckedBases,
    ubs: &[u64],
    vals: &[Value],
    dst_idx: ValIdx,
    src_idx: ValIdx,
    len_idx: ValIdx,
    site: Option<FreezeSite<'_>>,
) {
    let dst = vals[dst_idx as usize];
    let src = vals[src_idx as usize];
    let len = vals[len_idx as usize];
    let const_len = checked.consts.get(&len).copied();
    if const_len == Some(0) {
        return;
    }
    if lctx.demand_page.is_some() || checked.reach == 0 {
        emit_mem_copy_slow(b, lctx, dst, src, len, site);
        return;
    }
    if let Some(n) = const_len.filter(|&k| k > 0 && (k as u64) <= INLINE_MEM_MAX) {
        let n = n as u64;
        let (chunks, count) = const_mem_chunks(n);
        let const_dst_single_page = checked
            .consts
            .get(&dst)
            .is_some_and(|&d| ((d as u64) & (INLINE_PAGE_MIN - 1)) + n <= INLINE_PAGE_MIN);
        let emit_chunks = |b: &mut FunctionBuilder, checked: &mut CheckedBases| {
            let mut loaded = [dst; 4];
            for (i, &(off, w)) in chunks[..count].iter().enumerate() {
                let ps = emit_confine(
                    b,
                    lctx,
                    checked,
                    ubs,
                    vals,
                    src_idx,
                    off,
                    w,
                    ConfineMode::ElideOrShare,
                );
                loaded[i] = b.ins().load(chunk_clif_ty(w), mem_flags(), ps, 0);
            }
            for (i, &(off, w)) in chunks[..count].iter().enumerate() {
                let pd = emit_confine(
                    b,
                    lctx,
                    checked,
                    ubs,
                    vals,
                    dst_idx,
                    off,
                    w,
                    ConfineMode::ElideOrShare,
                );
                b.ins().store(mem_flags(), loaded[i], pd, 0);
            }
        };
        if n == 1 || const_dst_single_page {
            emit_chunks(b, checked);
            return;
        }
        let saved = checked.points.clone();
        let off_in_page = b.ins().band_imm(dst, (INLINE_PAGE_MIN - 1) as i64);
        let crosses = b.ins().icmp_imm(
            IntCC::UnsignedGreaterThan,
            off_in_page,
            (INLINE_PAGE_MIN - n) as i64,
        );
        let fast = b.create_block();
        let slow = b.create_block();
        let done = b.create_block();
        b.set_cold_block(slow);
        b.ins().brif(crosses, slow, &[], fast, &[]);
        b.switch_to_block(fast);
        emit_chunks(b, checked);
        b.ins().jump(done, &[]);
        b.switch_to_block(slow);
        emit_mem_copy_slow(b, lctx, dst, src, len, None);
        b.ins().jump(done, &[]);
        b.switch_to_block(done);
        checked.points = saved;
        return;
    }

    // Dynamic-length (or const > 64 B) single-page fast path (1..=INLINE_PAGE_MIN bytes),
    // handling forward/disjoint copies with an `I8X16` SIMD loop and backward-overlapping copies
    // (`0 < dst - src < len`) with backward `I8X16`/`I64`/`I8` loops (#3583).
    let saved = checked.points.clone();
    let is_zero = b.ins().icmp_imm(IntCC::Equal, len, 0);
    let check_fast = b.create_block();
    let dispatch_dir = b.create_block();
    let fwd_vec = b.create_block();
    let fwd_vec_body = b.create_block();
    let fwd_word = b.create_block();
    let fwd_word_body = b.create_block();
    let fwd_byte = b.create_block();
    let fwd_byte_body = b.create_block();
    let back_dispatch = b.create_block();
    let back_check_word = b.create_block();
    let back_vec = b.create_block();
    let back_vec_body = b.create_block();
    let back_word = b.create_block();
    let back_word_body = b.create_block();
    let back_byte = b.create_block();
    let back_byte_body = b.create_block();
    let slow = b.create_block();
    let done = b.create_block();
    b.set_cold_block(slow);
    b.ins().brif(is_zero, done, &[], check_fast, &[]);

    b.switch_to_block(check_fast);
    let len_ok = b
        .ins()
        .icmp_imm(IntCC::UnsignedLessThanOrEqual, len, INLINE_PAGE_MIN as i64);
    let dst_off = b.ins().band_imm(dst, (INLINE_PAGE_MIN - 1) as i64);
    let dst_end = b.ins().iadd(dst_off, len);
    let dst_ok = b.ins().icmp_imm(
        IntCC::UnsignedLessThanOrEqual,
        dst_end,
        INLINE_PAGE_MIN as i64,
    );
    let src_off = b.ins().band_imm(src, (INLINE_PAGE_MIN - 1) as i64);
    let src_end = b.ins().iadd(src_off, len);
    let src_ok = b.ins().icmp_imm(
        IntCC::UnsignedLessThanOrEqual,
        src_end,
        INLINE_PAGE_MIN as i64,
    );
    let ok1 = b.ins().band(len_ok, dst_ok);
    let fast_ok = b.ins().band(ok1, src_ok);
    b.ins().brif(fast_ok, dispatch_dir, &[], slow, &[]);

    b.switch_to_block(dispatch_dir);
    let diff = b.ins().isub(dst, src);
    let diff_lt_len = b.ins().icmp(IntCC::UnsignedLessThan, diff, len);
    let diff_nz = b.ins().icmp_imm(IntCC::NotEqual, diff, 0);
    let is_back_ovl = b.ins().band(diff_lt_len, diff_nz);
    b.ins().brif(
        is_back_ovl,
        back_dispatch,
        &[],
        fwd_vec,
        &[dst.into(), src.into(), len.into()],
    );

    // Forward / disjoint path: `I8X16` loop -> optional single `I64` -> `I8` tail.
    b.append_block_param(fwd_vec, I64);
    b.append_block_param(fwd_vec, I64);
    b.append_block_param(fwd_vec, I64);
    b.switch_to_block(fwd_vec);
    let v_dst = b.block_params(fwd_vec)[0];
    let v_src = b.block_params(fwd_vec)[1];
    let v_rem = b.block_params(fwd_vec)[2];
    let has_vec = b
        .ins()
        .icmp_imm(IntCC::UnsignedGreaterThanOrEqual, v_rem, 16);
    b.ins().brif(
        has_vec,
        fwd_vec_body,
        &[],
        fwd_word,
        &[v_dst.into(), v_src.into(), v_rem.into()],
    );

    b.switch_to_block(fwd_vec_body);
    let ps = emit_confine_shared_raw(b, lctx, v_src);
    let vec = b.ins().load(I8X16, mem_flags(), ps, 0);
    let pd = emit_confine_shared_raw(b, lctx, v_dst);
    b.ins().store(mem_flags(), vec, pd, 0);
    let nd = b.ins().iadd_imm(v_dst, 16);
    let ns = b.ins().iadd_imm(v_src, 16);
    let nr = b.ins().iadd_imm(v_rem, -16);
    b.ins().jump(fwd_vec, &[nd.into(), ns.into(), nr.into()]);

    b.append_block_param(fwd_word, I64);
    b.append_block_param(fwd_word, I64);
    b.append_block_param(fwd_word, I64);
    b.switch_to_block(fwd_word);
    let w_dst = b.block_params(fwd_word)[0];
    let w_src = b.block_params(fwd_word)[1];
    let w_rem = b.block_params(fwd_word)[2];
    let has_word = b
        .ins()
        .icmp_imm(IntCC::UnsignedGreaterThanOrEqual, w_rem, 8);
    b.ins().brif(
        has_word,
        fwd_word_body,
        &[],
        fwd_byte,
        &[w_dst.into(), w_src.into(), w_rem.into()],
    );

    b.switch_to_block(fwd_word_body);
    let ps = emit_confine_shared_raw(b, lctx, w_src);
    let w = b.ins().load(I64, mem_flags(), ps, 0);
    let pd = emit_confine_shared_raw(b, lctx, w_dst);
    b.ins().store(mem_flags(), w, pd, 0);
    let nd = b.ins().iadd_imm(w_dst, 8);
    let ns = b.ins().iadd_imm(w_src, 8);
    let nr = b.ins().iadd_imm(w_rem, -8);
    b.ins().jump(fwd_byte, &[nd.into(), ns.into(), nr.into()]);

    b.append_block_param(fwd_byte, I64);
    b.append_block_param(fwd_byte, I64);
    b.append_block_param(fwd_byte, I64);
    b.switch_to_block(fwd_byte);
    let b_dst = b.block_params(fwd_byte)[0];
    let b_src = b.block_params(fwd_byte)[1];
    let b_rem = b.block_params(fwd_byte)[2];
    let has_byte = b.ins().icmp_imm(IntCC::NotEqual, b_rem, 0);
    b.ins().brif(has_byte, fwd_byte_body, &[], done, &[]);

    b.switch_to_block(fwd_byte_body);
    let ps = emit_confine_shared_raw(b, lctx, b_src);
    let byte = b.ins().load(I8, mem_flags(), ps, 0);
    let pd = emit_confine_shared_raw(b, lctx, b_dst);
    b.ins().store(mem_flags(), byte, pd, 0);
    let nd = b.ins().iadd_imm(b_dst, 1);
    let ns = b.ins().iadd_imm(b_src, 1);
    let nr = b.ins().iadd_imm(b_rem, -1);
    b.ins().jump(fwd_byte, &[nd.into(), ns.into(), nr.into()]);

    // Backward-overlapping path (`0 < dst - src < len`): stride by 16 if `diff >= 16`, by 8 if
    // `diff >= 8`, else byte-by-byte, indexing via `dst + (rem - step)` so `u64` never wraps.
    b.switch_to_block(back_dispatch);
    let diff_ge_16 = b
        .ins()
        .icmp_imm(IntCC::UnsignedGreaterThanOrEqual, diff, 16);
    b.ins()
        .brif(diff_ge_16, back_vec, &[len.into()], back_check_word, &[]);

    b.switch_to_block(back_check_word);
    let diff_ge_8 = b.ins().icmp_imm(IntCC::UnsignedGreaterThanOrEqual, diff, 8);
    b.ins().brif(
        diff_ge_8,
        back_word,
        &[len.into()],
        back_byte,
        &[len.into()],
    );

    b.append_block_param(back_vec, I64);
    b.switch_to_block(back_vec);
    let bv_rem = b.block_params(back_vec)[0];
    let has_bv = b
        .ins()
        .icmp_imm(IntCC::UnsignedGreaterThanOrEqual, bv_rem, 16);
    b.ins()
        .brif(has_bv, back_vec_body, &[], back_word, &[bv_rem.into()]);

    b.switch_to_block(back_vec_body);
    let bv_off = b.ins().iadd_imm(bv_rem, -16);
    let bv_s = b.ins().iadd(src, bv_off);
    let bv_d = b.ins().iadd(dst, bv_off);
    let ps = emit_confine_shared_raw(b, lctx, bv_s);
    let vec = b.ins().load(I8X16, mem_flags(), ps, 0);
    let pd = emit_confine_shared_raw(b, lctx, bv_d);
    b.ins().store(mem_flags(), vec, pd, 0);
    b.ins().jump(back_vec, &[bv_off.into()]);

    b.append_block_param(back_word, I64);
    b.switch_to_block(back_word);
    let bw_rem = b.block_params(back_word)[0];
    let has_bw = b
        .ins()
        .icmp_imm(IntCC::UnsignedGreaterThanOrEqual, bw_rem, 8);
    b.ins()
        .brif(has_bw, back_word_body, &[], back_byte, &[bw_rem.into()]);

    b.switch_to_block(back_word_body);
    let bw_off = b.ins().iadd_imm(bw_rem, -8);
    let bw_s = b.ins().iadd(src, bw_off);
    let bw_d = b.ins().iadd(dst, bw_off);
    let ps = emit_confine_shared_raw(b, lctx, bw_s);
    let w = b.ins().load(I64, mem_flags(), ps, 0);
    let pd = emit_confine_shared_raw(b, lctx, bw_d);
    b.ins().store(mem_flags(), w, pd, 0);
    b.ins().jump(back_word, &[bw_off.into()]);

    b.append_block_param(back_byte, I64);
    b.switch_to_block(back_byte);
    let bb_rem = b.block_params(back_byte)[0];
    let has_bb = b.ins().icmp_imm(IntCC::NotEqual, bb_rem, 0);
    b.ins().brif(has_bb, back_byte_body, &[], done, &[]);

    b.switch_to_block(back_byte_body);
    let bb_off = b.ins().iadd_imm(bb_rem, -1);
    let bb_s = b.ins().iadd(src, bb_off);
    let bb_d = b.ins().iadd(dst, bb_off);
    let ps = emit_confine_shared_raw(b, lctx, bb_s);
    let byte = b.ins().load(I8, mem_flags(), ps, 0);
    let pd = emit_confine_shared_raw(b, lctx, bb_d);
    b.ins().store(mem_flags(), byte, pd, 0);
    b.ins().jump(back_byte, &[bb_off.into()]);

    b.switch_to_block(slow);
    emit_mem_copy_slow(b, lctx, dst, src, len, None);
    b.ins().jump(done, &[]);

    b.switch_to_block(done);
    checked.points = saved;
}

/// Inline small constant or single-page dynamic `Inst::MemFill` through `emit_confine` (#3575, #3583).
#[allow(clippy::too_many_arguments)]
fn emit_mem_fill(
    b: &mut FunctionBuilder,
    lctx: &LowerCtx,
    checked: &mut CheckedBases,
    ubs: &[u64],
    vals: &[Value],
    dst_idx: ValIdx,
    val_idx: ValIdx,
    len_idx: ValIdx,
    site: Option<FreezeSite<'_>>,
) {
    let dst = vals[dst_idx as usize];
    let val = vals[val_idx as usize];
    let len = vals[len_idx as usize];
    let const_len = checked.consts.get(&len).copied();
    if const_len == Some(0) {
        return;
    }
    if lctx.demand_page.is_some() || checked.reach == 0 {
        emit_mem_fill_slow(b, lctx, dst, val, len, site);
        return;
    }
    if let Some(n) = const_len.filter(|&k| k > 0 && (k as u64) <= INLINE_MEM_MAX) {
        let n = n as u64;
        let (chunks, count) = const_mem_chunks(n);
        let const_dst_single_page = checked
            .consts
            .get(&dst)
            .is_some_and(|&d| ((d as u64) & (INLINE_PAGE_MIN - 1)) + n <= INLINE_PAGE_MIN);
        let emit_chunks = |b: &mut FunctionBuilder, checked: &mut CheckedBases| {
            let fill_v = emit_fill_value(b, val, chunks[0].1);
            for &(off, w) in &chunks[..count] {
                let pd = emit_confine(
                    b,
                    lctx,
                    checked,
                    ubs,
                    vals,
                    dst_idx,
                    off,
                    w,
                    ConfineMode::ElideOrShare,
                );
                b.ins().store(mem_flags(), fill_v, pd, 0);
            }
        };
        if n == 1 || const_dst_single_page {
            emit_chunks(b, checked);
            return;
        }
        let saved = checked.points.clone();
        let off_in_page = b.ins().band_imm(dst, (INLINE_PAGE_MIN - 1) as i64);
        let crosses = b.ins().icmp_imm(
            IntCC::UnsignedGreaterThan,
            off_in_page,
            (INLINE_PAGE_MIN - n) as i64,
        );
        let fast = b.create_block();
        let slow = b.create_block();
        let done = b.create_block();
        b.set_cold_block(slow);
        b.ins().brif(crosses, slow, &[], fast, &[]);
        b.switch_to_block(fast);
        emit_chunks(b, checked);
        b.ins().jump(done, &[]);
        b.switch_to_block(slow);
        emit_mem_fill_slow(b, lctx, dst, val, len, None);
        b.ins().jump(done, &[]);
        b.switch_to_block(done);
        checked.points = saved;
        return;
    }

    // Dynamic-length (or const > 64 B) single-page fast path (1..=INLINE_PAGE_MIN bytes) using
    // an `I8X16` SIMD loop + optional `I64` + `I8` tail (#3583).
    let saved = checked.points.clone();
    let is_zero = b.ins().icmp_imm(IntCC::Equal, len, 0);
    let check_fast = b.create_block();
    let fast_init = b.create_block();
    let fast_vec = b.create_block();
    let vec_body = b.create_block();
    let fast_word = b.create_block();
    let word_body = b.create_block();
    let fast_byte = b.create_block();
    let byte_body = b.create_block();
    let slow = b.create_block();
    let done = b.create_block();
    b.set_cold_block(slow);
    b.ins().brif(is_zero, done, &[], check_fast, &[]);

    b.switch_to_block(check_fast);
    let len_ok = b
        .ins()
        .icmp_imm(IntCC::UnsignedLessThanOrEqual, len, INLINE_PAGE_MIN as i64);
    let dst_off = b.ins().band_imm(dst, (INLINE_PAGE_MIN - 1) as i64);
    let dst_end = b.ins().iadd(dst_off, len);
    let dst_ok = b.ins().icmp_imm(
        IntCC::UnsignedLessThanOrEqual,
        dst_end,
        INLINE_PAGE_MIN as i64,
    );
    let fast_ok = b.ins().band(len_ok, dst_ok);
    b.ins().brif(fast_ok, fast_init, &[], slow, &[]);

    b.switch_to_block(fast_init);
    let fill128 = emit_fill_value(b, val, 16);
    let fill64 = emit_fill_value(b, val, 8);
    let fill8 = b.ins().ireduce(I8, val);
    b.ins().jump(fast_vec, &[dst.into(), len.into()]);

    b.append_block_param(fast_vec, I64);
    b.append_block_param(fast_vec, I64);
    b.switch_to_block(fast_vec);
    let v_dst = b.block_params(fast_vec)[0];
    let v_rem = b.block_params(fast_vec)[1];
    let has_vec = b
        .ins()
        .icmp_imm(IntCC::UnsignedGreaterThanOrEqual, v_rem, 16);
    b.ins().brif(
        has_vec,
        vec_body,
        &[],
        fast_word,
        &[v_dst.into(), v_rem.into()],
    );

    b.switch_to_block(vec_body);
    let pd = emit_confine_shared_raw(b, lctx, v_dst);
    b.ins().store(mem_flags(), fill128, pd, 0);
    let nd = b.ins().iadd_imm(v_dst, 16);
    let nr = b.ins().iadd_imm(v_rem, -16);
    b.ins().jump(fast_vec, &[nd.into(), nr.into()]);

    b.append_block_param(fast_word, I64);
    b.append_block_param(fast_word, I64);
    b.switch_to_block(fast_word);
    let cur_dst = b.block_params(fast_word)[0];
    let rem = b.block_params(fast_word)[1];
    let has_word = b.ins().icmp_imm(IntCC::UnsignedGreaterThanOrEqual, rem, 8);
    b.ins().brif(
        has_word,
        word_body,
        &[],
        fast_byte,
        &[cur_dst.into(), rem.into()],
    );

    b.switch_to_block(word_body);
    let pd = emit_confine_shared_raw(b, lctx, cur_dst);
    b.ins().store(mem_flags(), fill64, pd, 0);
    let nd = b.ins().iadd_imm(cur_dst, 8);
    let nr = b.ins().iadd_imm(rem, -8);
    b.ins().jump(fast_byte, &[nd.into(), nr.into()]);

    b.append_block_param(fast_byte, I64);
    b.append_block_param(fast_byte, I64);
    b.switch_to_block(fast_byte);
    let b_dst = b.block_params(fast_byte)[0];
    let b_rem = b.block_params(fast_byte)[1];
    let has_byte = b.ins().icmp_imm(IntCC::NotEqual, b_rem, 0);
    b.ins().brif(has_byte, byte_body, &[], done, &[]);

    b.switch_to_block(byte_body);
    let pd = emit_confine_shared_raw(b, lctx, b_dst);
    b.ins().store(mem_flags(), fill8, pd, 0);
    let nd = b.ins().iadd_imm(b_dst, 1);
    let nr = b.ins().iadd_imm(b_rem, -1);
    b.ins().jump(fast_byte, &[nd.into(), nr.into()]);

    b.switch_to_block(slow);
    emit_mem_fill_slow(b, lctx, dst, val, len, None);
    b.ins().jump(done, &[]);

    b.switch_to_block(done);
    checked.points = saved;
}

/// Single confinement gate (Invariant 2): `temen_ir::bounds::in_window` elision against the
/// module's guaranteed reservation (`baked_reserved` or `min_reserved`), D74 `CheckedBases`
/// check-point sharing, and branchless spectre-guarded `select_spectre_guard` fallback
/// (supporting both `BakedImmediate` and `DynamicVmCtx`).
#[allow(clippy::too_many_arguments)]
fn emit_confine(
    b: &mut FunctionBuilder,
    lctx: &LowerCtx,
    checked: &mut CheckedBases,
    ubs: &[u64],
    vals: &[Value],
    addr_idx: ValIdx,
    offset: u64,
    width: u32,
    mode: ConfineMode,
) -> Value {
    debug_assert_eq!(ubs.len(), vals.len(), "ubs/vals lockstep");
    let addr = vals[addr_idx as usize];
    let base = lctx
        .mem_base
        .expect("mem_base declared when has_mem")
        .read(b);

    // 1. D36-D38 `in_window` elision: drop bounds check when data-dependency upper bound proves
    //    `[addr + offset, addr + offset + width) ⊆ [0, guaranteed)`. `min_reserved == 0` for PIC
    //    libraries and guest-JIT units, so they never elide.
    let elide_limit = match lctx.bound_mode {
        BoundMode::BakedImmediate => lctx.baked_reserved,
        BoundMode::DynamicVmCtx => lctx.min_reserved,
    };
    if elide_limit > 0
        && temen_ir::bounds::in_window(
            temen_ir::bounds::ub_at(ubs, addr_idx),
            offset,
            width,
            elide_limit,
        )
    {
        let eff = if offset == 0 {
            addr
        } else {
            let off = b.ins().iconst(I64, offset as i64);
            b.ins().iadd(addr, off)
        };
        return b.ins().iadd(base, eff);
    }

    // 2. D74 `CheckedBases` check-point reuse when guaranteed reservation is page-aligned.
    if mode == ConfineMode::ElideOrShare {
        if let Some(ptr) = checked.confine_shared(b, lctx, addr, offset, width) {
            return ptr;
        }
    }

    // 3. Exact standalone branchless spectre-guarded confinement.
    let Some(need) = (width as u64).checked_add(offset) else {
        let guard = match lctx.bound_mode {
            BoundMode::BakedImmediate => {
                let guard_off = lctx.baked_reserved.max(mem::page_size() as u64);
                b.ins().iconst(I64, guard_off as i64)
            }
            BoundMode::DynamicVmCtx => lctx.mem_guard.read(b),
        };
        return b.ins().iadd(base, guard);
    };
    let page = mem::page_size() as u64;
    let guard_size = mem::trailing_guard() as u64;
    let post_offset = offset != 0 && need <= guard_size;

    let ptr = match lctx.bound_mode {
        BoundMode::BakedImmediate => {
            if lctx.baked_reserved == 0 {
                return base;
            }
            let eff = if offset == 0 || post_offset {
                addr
            } else {
                let off = b.ins().iconst(I64, offset as i64);
                b.ins().iadd(addr, off)
            };
            let guard_off = lctx.baked_reserved.max(page);
            let guard = b.ins().iconst(I64, guard_off as i64);
            let oob = match lctx.baked_reserved.checked_sub(need) {
                Some(limit) => {
                    let lim = b.ins().iconst(I64, limit as i64);
                    b.ins().icmp(IntCC::UnsignedGreaterThan, addr, lim)
                }
                None => b.ins().iconst(I8, 1),
            };
            let confined = b.ins().select_spectre_guard(oob, guard, eff);
            b.ins().iadd(base, confined)
        }
        BoundMode::DynamicVmCtx => {
            let guard = lctx.mem_guard.read(b);
            let (check_val, lim_key) = if offset == 0 || post_offset {
                (addr, need)
            } else {
                // Non-zero offset past a single page: saturate `addr + offset` to `u64::MAX` on
                // unsigned wraparound (always `>= excl_lim`), then confine the effective offset
                // against `width` directly so `cmp`/`cmov` test and select the same register and
                // `DynLimit(width - 1)` stays in the validator's small-displacement range.
                let off = b.ins().iconst(I64, offset as i64);
                let sum = b.ins().iadd(addr, off);
                let ovf = b.ins().icmp(IntCC::UnsignedLessThan, sum, addr);
                let sat = b.ins().iconst(I64, -1i64);
                let safe_eff = b.ins().select(ovf, sat, sum);
                (safe_eff, width as u64)
            };
            let excl_lim = lctx.dyn_limits[&lim_key].read(b);
            let oob = b
                .ins()
                .icmp(IntCC::UnsignedGreaterThanOrEqual, check_val, excl_lim);
            let confined = b.ins().select_spectre_guard(oob, guard, check_val);
            b.ins().iadd(base, confined)
        }
    };
    if post_offset {
        b.ins().iadd_imm(ptr, offset as i64)
    } else {
        ptr
    }
}

/// Proven trailing-zero count (`0..=64`) of each flat SSA value, used to elide the second
/// page-table probe in [`emit_kernel_page_check`] when `(addr + offset)` is proven aligned to the
/// access width (`#2494`). Sound greatest fixed point over the finite lattice `[0, 64]`.
fn compute_demand_page_aligns(
    f: &Func,
    m: &IrModule,
    fn_results: &[usize],
    block_val_starts: &[ValIdx],
    reachable: &[bool],
    total_vals: usize,
) -> Vec<u8> {
    let mut aligns = vec![0u8; total_vals];
    // Start reachable non-entry block parameters at lattice top (64) so loop induction variables
    // (e.g. `off = 0; off += 8`) converge to their true alignment instead of staying at 0.
    for (bi, blk) in f.blocks.iter().enumerate() {
        if bi == 0 || !reachable[bi] {
            continue;
        }
        let start = block_val_starts[bi] as usize;
        for pi in 0..blk.params.len() {
            aligns[start + pi] = 64;
        }
    }
    let align_of = |inst: &Inst, aligns: &[u8]| -> u8 {
        let at = |v: ValIdx| aligns.get(v as usize).copied().unwrap_or(0);
        match inst {
            Inst::ConstI32(c) => (*c as u32).trailing_zeros().min(32) as u8,
            Inst::ConstI64(c) => (*c as u64).trailing_zeros() as u8,
            Inst::IntBin { ty, op, a, b } => {
                let cap = if *ty == IntTy::I32 { 32 } else { 64 };
                let aa = at(*a).min(cap);
                let ab = at(*b).min(cap);
                match op {
                    BinOp::Add | BinOp::Sub | BinOp::Or | BinOp::Xor => aa.min(ab),
                    BinOp::And => aa.max(ab),
                    BinOp::Mul => aa.saturating_add(ab).min(cap),
                    _ => 0,
                }
            }
            Inst::IntBinImm { ty, op, a, imm } => {
                let cap = if *ty == IntTy::I32 { 32 } else { 64 };
                let aa = at(*a).min(cap);
                let k = if *ty == IntTy::I32 {
                    (*imm as u32).trailing_zeros().min(32) as u8
                } else {
                    (*imm as u64).trailing_zeros() as u8
                };
                match op {
                    BinOp::Add | BinOp::Sub | BinOp::Or | BinOp::Xor => aa.min(k),
                    BinOp::And => aa.max(k),
                    BinOp::Mul => aa.saturating_add(k).min(cap),
                    BinOp::Shl => {
                        let sh = (*imm as u32) & if *ty == IntTy::I32 { 31 } else { 63 };
                        aa.saturating_add(sh as u8).min(cap)
                    }
                    _ => 0,
                }
            }
            Inst::Convert { op, a } => match op {
                ConvOp::ExtendI32U | ConvOp::ExtendI32S | ConvOp::WrapI64 => at(*a).min(32),
            },
            Inst::Select { a, b, .. } => at(*a).min(at(*b)),
            _ => 0,
        }
    };
    let apply_edge = |target: u32, args: &[ValIdx], aligns: &mut [u8], changed: &mut bool| {
        let t = target as usize;
        if t == 0 || !reachable[t] {
            return;
        }
        let dst_start = block_val_starts[t] as usize;
        for (i, &arg) in args.iter().enumerate() {
            let incoming = aligns.get(arg as usize).copied().unwrap_or(0);
            let slot = dst_start + i;
            if incoming < aligns[slot] {
                aligns[slot] = incoming;
                *changed = true;
            }
        }
    };
    for _ in 0..=64 {
        let mut changed = false;
        for (bi, blk) in f.blocks.iter().enumerate() {
            if !reachable[bi] {
                continue;
            }
            let mut slot = block_val_starts[bi] as usize + blk.params.len();
            for inst in f.insts_of(blk) {
                let n = inst.result_count(fn_results, &m.imports, &m.types);
                if n == 1 {
                    let a = align_of(inst, &aligns);
                    if aligns[slot] != a {
                        aligns[slot] = a;
                        changed = true;
                    }
                }
                slot += n;
            }
            match &blk.term {
                Terminator::Br { target, args } => {
                    apply_edge(*target, f.vals(*args), &mut aligns, &mut changed);
                }
                Terminator::BrIf {
                    then_blk,
                    then_args,
                    else_blk,
                    else_args,
                    ..
                } => {
                    apply_edge(*then_blk, f.vals(*then_args), &mut aligns, &mut changed);
                    apply_edge(*else_blk, f.vals(*else_args), &mut aligns, &mut changed);
                }
                Terminator::BrTable {
                    targets, default, ..
                } => {
                    for &(t_blk, t_args) in f.edges(*targets) {
                        apply_edge(t_blk, f.vals(t_args), &mut aligns, &mut changed);
                    }
                    apply_edge(default.0, f.vals(default.1), &mut aligns, &mut changed);
                }
                _ => {}
            }
        }
        if !changed {
            break;
        }
    }
    aligns
}

#[inline]
fn is_aligned_access(aligns: &[u8], addr: ValIdx, offset: u64, width: u32) -> bool {
    if width <= 1 {
        return true;
    }
    if !width.is_power_of_two() || (offset & (u64::from(width) - 1)) != 0 {
        return false;
    }
    let need = width.trailing_zeros() as u8;
    aligns.get(addr as usize).copied().unwrap_or(0) >= need
}

/// §2.2 demand-paged inline access-table check (`KernelVmCtx.pages`, Invariant 2, `#2494`):
/// branchlessly clamps `off >> shift` against `pages` into the trailing sentinel byte
/// `table[pages] == PAGE_READ | PAGE_WRITE` (eliminating the `in_window` branch), checks
/// `table[(off + len - 1) >> shift]` only when `len > 1 && !single_page`, and calls
/// `krt_page_miss` on the cold miss path. Emits zero instructions when `lctx.demand_page` is `None`.
fn emit_kernel_page_check(
    b: &mut FunctionBuilder,
    lctx: &LowerCtx,
    phys: Value,
    len: u32,
    write: bool,
    single_page: bool,
    site: Option<FreezeSite<'_>>,
) {
    let Some((pages, shift, table_var)) = lctx.demand_page else {
        return;
    };
    let base = lctx
        .mem_base
        .expect("mem_base declared when has_mem")
        .read(b);
    let off = b.ins().isub(phys, base);
    let t = table_var.read(b);
    let sentinel = b.ins().iconst(I64, pages as i64);
    let load_state = |b: &mut FunctionBuilder, at: Value| {
        let index = b.ins().ushr_imm(at, i64::from(shift));
        let in_win = b
            .ins()
            .icmp_imm(IntCC::UnsignedLessThan, index, pages as i64);
        let clamped = b.ins().select(in_win, index, sentinel);
        let byte = b.ins().iadd(t, clamped);
        #[cfg(target_arch = "x86_64")]
        {
            // x86-64 TSO gives every byte load acquire ordering; using a plain `load` instead of
            // `atomic_load` lets Cranelift fuse `[table + clamped]` with `test` and schedule freely.
            b.ins().load(I8, MemFlags::trusted(), byte, 0)
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            // Weakly-ordered targets (e.g. AArch64) need `ldarb` so page bytes written by
            // `supply_page` before its Release store to `table[index]` are visible after this check.
            b.ins().atomic_load(I8, MemFlags::trusted(), byte)
        }
    };
    let mut admits = load_state(b, off);
    if len > 1 && !single_page {
        let last = b.ins().iadd_imm(off, i64::from(len - 1));
        let last = load_state(b, last);
        admits = b.ins().band(admits, last);
    }
    let need = if write {
        temen_ir::PAGE_WRITE
    } else {
        temen_ir::PAGE_READ
    };
    let ok = b.ins().band_imm(admits, i64::from(need));
    let miss = b.create_block();
    let done = b.create_block();
    b.ins().brif(ok, done, &[], miss, &[]);

    b.set_cold_block(miss);
    b.switch_to_block(miss);
    emit_fuel_flush(b, lctx);
    let vm = lctx.vmctx.read(b);
    let len_v = b.ins().iconst(I64, i64::from(len));
    let flags_v = b.ins().iconst(
        I64,
        if write {
            crate::PAGE_MISS_WRITE as i64
        } else {
            0
        },
    );
    b.ins()
        .call(lctx.thunks.page_miss, &[vm, off, len_v, flags_v]);
    emit_check_trap_cold(b, lctx, site);
    emit_fuel_reload(b, lctx);
    b.ins().jump(done, &[]);

    b.switch_to_block(done);
}

fn emit_align_check(
    b: &mut FunctionBuilder,
    lctx: &LowerCtx,
    addr: Value,
    offset: u64,
    width: u32,
) {
    let eff = if offset == 0 {
        addr
    } else {
        b.ins().iadd_imm(addr, offset as i64)
    };
    let rem = b.ins().band_imm(eff, i64::from(width - 1));
    let ok = b.create_block();
    let bad = b.create_block();
    b.ins().brif(rem, bad, &[], ok, &[]);
    b.switch_to_block(bad);
    b.set_cold_block(bad);
    let tc = b.ins().iconst(I64, Trap::MemoryFault.code());
    emit_jump_trap(b, lctx, tc);
    b.switch_to_block(ok);
}

fn lower_int_bin(
    b: &mut FunctionBuilder,
    lctx: &LowerCtx,
    ty: IntTy,
    op: BinOp,
    a: Value,
    rhs: Value,
) -> Value {
    let clif = match ty {
        IntTy::I32 => I32,
        IntTy::I64 => I64,
    };
    match op {
        BinOp::Add => b.ins().iadd(a, rhs),
        BinOp::Sub => b.ins().isub(a, rhs),
        BinOp::Mul => b.ins().imul(a, rhs),
        BinOp::And => b.ins().band(a, rhs),
        BinOp::Or => b.ins().bor(a, rhs),
        BinOp::Xor => b.ins().bxor(a, rhs),
        BinOp::Shl => b.ins().ishl(a, rhs),
        BinOp::ShrS => b.ins().sshr(a, rhs),
        BinOp::ShrU => b.ins().ushr(a, rhs),
        BinOp::Rotl => b.ins().rotl(a, rhs),
        BinOp::Rotr => b.ins().rotr(a, rhs),
        BinOp::DivS | BinOp::DivU | BinOp::RemS | BinOp::RemU => {
            // Check division by zero.
            let is_zero = b.ins().icmp_imm(IntCC::Equal, rhs, 0);
            let dz_blk = b.create_block();
            let nz_blk = b.create_block();
            b.ins().brif(is_zero, dz_blk, &[], nz_blk, &[]);
            b.switch_to_block(dz_blk);
            b.set_cold_block(dz_blk);
            let tc = b.ins().iconst(I64, Trap::DivByZero.code());
            emit_jump_trap(b, lctx, tc);

            b.switch_to_block(nz_blk);
            if matches!(op, BinOp::DivS | BinOp::RemS) {
                let min_v = match ty {
                    IntTy::I32 => b.ins().iconst(I32, i64::from(i32::MIN)),
                    IntTy::I64 => b.ins().iconst(I64, i64::MIN),
                };
                let is_min = b.ins().icmp(IntCC::Equal, a, min_v);
                let is_m1 = b.ins().icmp_imm(IntCC::Equal, rhs, -1);
                let ov = b.ins().band(is_min, is_m1);
                let ov_blk = b.create_block();
                let ok_blk = b.create_block();
                let done_blk = b.create_block();
                b.append_block_param(done_blk, clif);
                b.ins().brif(ov, ov_blk, &[], ok_blk, &[]);

                b.switch_to_block(ov_blk);
                b.set_cold_block(ov_blk);
                if op == BinOp::DivS {
                    let tc = b.ins().iconst(I64, Trap::IntOverflow.code());
                    emit_jump_trap(b, lctx, tc);
                } else {
                    let z = b.ins().iconst(clif, 0);
                    b.ins().jump(done_blk, &[BlockArg::Value(z)]);
                }

                b.switch_to_block(ok_blk);
                let res = if op == BinOp::DivS {
                    b.ins().sdiv(a, rhs)
                } else {
                    b.ins().srem(a, rhs)
                };
                b.ins().jump(done_blk, &[BlockArg::Value(res)]);

                b.switch_to_block(done_blk);
                b.block_params(done_blk)[0]
            } else if op == BinOp::DivU {
                b.ins().udiv(a, rhs)
            } else {
                b.ins().urem(a, rhs)
            }
        }
    }
}

fn int_cc(op: CmpOp) -> IntCC {
    match op {
        CmpOp::Eq => IntCC::Equal,
        CmpOp::Ne => IntCC::NotEqual,
        CmpOp::LtS => IntCC::SignedLessThan,
        CmpOp::LtU => IntCC::UnsignedLessThan,
        CmpOp::LeS => IntCC::SignedLessThanOrEqual,
        CmpOp::LeU => IntCC::UnsignedLessThanOrEqual,
        CmpOp::GtS => IntCC::SignedGreaterThan,
        CmpOp::GtU => IntCC::UnsignedGreaterThan,
        CmpOp::GeS => IntCC::SignedGreaterThanOrEqual,
        CmpOp::GeU => IntCC::UnsignedGreaterThanOrEqual,
    }
}

fn float_cc(op: FCmpOp) -> FloatCC {
    match op {
        FCmpOp::Eq => FloatCC::Equal,
        FCmpOp::Ne => FloatCC::NotEqual,
        FCmpOp::Lt => FloatCC::LessThan,
        FCmpOp::Le => FloatCC::LessThanOrEqual,
        FCmpOp::Gt => FloatCC::GreaterThan,
        FCmpOp::Ge => FloatCC::GreaterThanOrEqual,
    }
}

fn clif_rmw_op(op: AtomicRmwOp) -> ClifRmwOp {
    match op {
        AtomicRmwOp::Add => ClifRmwOp::Add,
        AtomicRmwOp::Sub => ClifRmwOp::Sub,
        AtomicRmwOp::And => ClifRmwOp::And,
        AtomicRmwOp::Or => ClifRmwOp::Or,
        AtomicRmwOp::Xor => ClifRmwOp::Xor,
        AtomicRmwOp::Xchg => ClifRmwOp::Xchg,
    }
}

#[allow(clippy::too_many_arguments)]
fn lower_inst(
    b: &mut FunctionBuilder,
    lctx: &LowerCtx,
    bi: usize,
    inst_idx: usize,
    cur_val: usize,
    inst: &Inst,
    vals: &[Value],
    ubs: &[u64],
    aligns: &[u8],
    block_vals: &BlockVals,
    checked: &mut CheckedBases,
) -> Result<Vec<Value>, KernelCompileError> {
    let v = |idx: ValIdx| vals[idx as usize];
    let site_reexec = FreezeSite::Inst {
        bi,
        inst_idx,
        cur_val,
        include_self_operands: true,
        vals,
        block_vals,
    };
    let site_post = FreezeSite::Inst {
        bi,
        inst_idx,
        cur_val,
        include_self_operands: false,
        vals,
        block_vals,
    };
    let out: Vec<Value> = match inst {
        Inst::ConstI32(c) => vec![b.ins().iconst(I32, i64::from(*c))],
        Inst::ConstI64(c) => vec![b.ins().iconst(I64, *c)],
        Inst::ConstF32(bits) => vec![b.ins().f32const(f32::from_bits(*bits))],
        Inst::ConstF64(bits) => vec![b.ins().f64const(f64::from_bits(*bits))],
        Inst::RefFunc { func } => {
            if let Some(gv) = lctx.got_var {
                let got = gv.read(b);
                let base = b.ins().load(
                    I64,
                    MemFlags::trusted().with_readonly(),
                    got,
                    temen_ir::PicLayout::OFF_REF_FUNC_BASE,
                );
                let base32 = b.ins().ireduce(I32, base);
                let slot = if *func == 0 {
                    base32
                } else {
                    b.ins().iadd_imm(base32, i64::from(*func))
                };
                vec![slot]
            } else {
                let slot = lctx
                    .ref_func_slots
                    .and_then(|slots| slots.get(*func as usize).copied())
                    .unwrap_or(*func);
                vec![b.ins().iconst(I32, i64::from(slot))]
            }
        }
        Inst::DataSelf { offset, tls } => {
            let Some(gv) = lctx.got_var else {
                return Err(KernelCompileError::Unsupported("data.self"));
            };
            let got = gv.read(b);
            let field_off = if *tls {
                temen_ir::PicLayout::OFF_TLS_BASE
            } else {
                temen_ir::PicLayout::OFF_DATA_BASE
            };
            let base = b
                .ins()
                .load(I64, MemFlags::trusted().with_readonly(), got, field_off);
            let addr = if *offset == 0 {
                base
            } else {
                let off_v = b.ins().iconst(I64, *offset as i64);
                b.ins().iadd(base, off_v)
            };
            vec![addr]
        }
        Inst::DataSym { name, addend, tls } => {
            let (Some(gv), Some(pi)) = (lctx.got_var, lctx.pic) else {
                return Err(KernelCompileError::Unsupported("data.sym"));
            };
            let name = core::str::from_utf8(lctx.f.sym(*name))
                .unwrap_or_default()
                .to_string();
            let &idx = pi
                .data_sym_idx
                .get(&(name, *tls))
                .ok_or(KernelCompileError::Unsupported("data.sym"))?;
            let got = gv.read(b);
            let base = b.ins().load(
                I64,
                MemFlags::trusted().with_readonly(),
                got,
                pi.layout.data_sym_off(idx),
            );
            let addr = if *addend == 0 {
                base
            } else {
                let add_v = b.ins().iconst(I64, *addend);
                b.ins().iadd(base, add_v)
            };
            vec![addr]
        }
        Inst::DataTop => {
            let Some(gv) = lctx.got_var else {
                return Err(KernelCompileError::Unsupported("data.top"));
            };
            let got = gv.read(b);
            vec![b.ins().load(
                I64,
                MemFlags::trusted().with_readonly(),
                got,
                temen_ir::PicLayout::OFF_DATA_TOP,
            )]
        }
        Inst::RefSym { name } => {
            let (Some(gv), Some(pi)) = (lctx.got_var, lctx.pic) else {
                return Err(KernelCompileError::Unsupported("ref.sym"));
            };
            let key = core::str::from_utf8(lctx.f.sym(*name)).unwrap_or_default();
            let &idx = pi
                .ref_sym_idx
                .get(key)
                .ok_or(KernelCompileError::Unsupported("ref.sym"))?;
            let got = gv.read(b);
            let slot64 = b.ins().load(
                I64,
                MemFlags::trusted().with_readonly(),
                got,
                pi.layout.ref_sym_off(idx),
            );
            vec![b.ins().ireduce(I32, slot64)]
        }

        Inst::IntBin { ty, op, a, b: rhs } => {
            vec![lower_int_bin(b, lctx, *ty, *op, v(*a), v(*rhs))]
        }
        Inst::IntBinImm { ty, op, a, imm } => {
            let clif = if *ty == IntTy::I32 { I32 } else { I64 };
            let rhs = b.ins().iconst(clif, *imm);
            vec![lower_int_bin(b, lctx, *ty, *op, v(*a), rhs)]
        }
        Inst::IntCmp {
            ty: _,
            op,
            a,
            b: rhs,
        } => {
            let c = b.ins().icmp(int_cc(*op), v(*a), v(*rhs));
            vec![b.ins().uextend(I32, c)]
        }
        Inst::IntCmpImm { ty, op, a, imm } => {
            let clif = if *ty == IntTy::I32 { I32 } else { I64 };
            let rhs = b.ins().iconst(clif, *imm);
            let c = b.ins().icmp(int_cc(*op), v(*a), rhs);
            vec![b.ins().uextend(I32, c)]
        }
        Inst::IntUn { ty, op, a } => {
            let x = v(*a);
            let r = match op {
                IntUnOp::Clz => b.ins().clz(x),
                IntUnOp::Ctz => b.ins().ctz(x),
                IntUnOp::Popcnt => b.ins().popcnt(x),
                IntUnOp::Extend8S => b.ins().ireduce(I8, x),
                IntUnOp::Extend16S => b.ins().ireduce(I16, x),
                IntUnOp::Extend32S => {
                    if *ty == IntTy::I64 {
                        b.ins().ireduce(I32, x)
                    } else {
                        x
                    }
                }
            };
            let clif = if *ty == IntTy::I32 { I32 } else { I64 };
            let r = match op {
                IntUnOp::Extend8S | IntUnOp::Extend16S => b.ins().sextend(clif, r),
                IntUnOp::Extend32S if *ty == IntTy::I64 => b.ins().sextend(I64, r),
                _ => r,
            };
            vec![r]
        }
        Inst::Convert { op, a } => {
            let r = match op {
                ConvOp::WrapI64 => b.ins().ireduce(I32, v(*a)),
                ConvOp::ExtendI32S => b.ins().sextend(I64, v(*a)),
                ConvOp::ExtendI32U => b.ins().uextend(I64, v(*a)),
            };
            vec![r]
        }
        Inst::Select { cond, a, b: bv } => {
            vec![b.ins().select(v(*cond), v(*a), v(*bv))]
        }

        Inst::FBin {
            ty: _,
            op,
            a,
            b: bv,
        } => {
            vec![crate::float_bin(b, *op, v(*a), v(*bv))]
        }
        Inst::FUn { ty: _, op, a } => {
            vec![crate::float_un(b, *op, v(*a))]
        }
        Inst::Fma { ty: _, a, b: bv, c } => {
            vec![b.ins().fma(v(*a), v(*bv), v(*c))]
        }
        Inst::WideMul { signed, a, b: bv } => {
            let x = if *signed {
                b.ins().sextend(I128, v(*a))
            } else {
                b.ins().uextend(I128, v(*a))
            };
            let y = if *signed {
                b.ins().sextend(I128, v(*bv))
            } else {
                b.ins().uextend(I128, v(*bv))
            };
            let prod = b.ins().imul(x, y);
            let (lo, hi) = b.ins().isplit(prod);
            vec![lo, hi]
        }
        Inst::WideAddSub {
            sub,
            a_lo,
            a_hi,
            b_lo,
            b_hi,
        } => {
            let x = b.ins().iconcat(v(*a_lo), v(*a_hi));
            let y = b.ins().iconcat(v(*b_lo), v(*b_hi));
            let r = if *sub {
                b.ins().isub(x, y)
            } else {
                b.ins().iadd(x, y)
            };
            let (lo, hi) = b.ins().isplit(r);
            vec![lo, hi]
        }
        Inst::FCmp {
            ty: _,
            op,
            a,
            b: bv,
        } => {
            let c = b.ins().fcmp(float_cc(*op), v(*a), v(*bv));
            vec![b.ins().uextend(I32, c)]
        }
        Inst::FToISat { op, a } => {
            let (_, to, signed) = op.parts();
            let dst_ty = if to == IntTy::I32 { I32 } else { I64 };
            let r = if signed {
                b.ins().fcvt_to_sint_sat(dst_ty, v(*a))
            } else {
                b.ins().fcvt_to_uint_sat(dst_ty, v(*a))
            };
            vec![r]
        }
        Inst::FToITrap { op, a } => {
            let (from, to, signed) = op.parts();
            let f64_v = if from == FloatTy::F32 {
                b.ins().fpromote(F64, v(*a))
            } else {
                v(*a)
            };
            let is_nan = b.ins().fcmp(FloatCC::NotEqual, f64_v, f64_v);
            let (lo, hi, lo_inclusive) = match (to, signed) {
                (IntTy::I32, true) => (-2_147_483_649.0_f64, 2_147_483_648.0_f64, false),
                (IntTy::I32, false) => (-1.0_f64, 4_294_967_296.0_f64, false),
                (IntTy::I64, true) => (
                    -9_223_372_036_854_775_808.0_f64,
                    9_223_372_036_854_775_808.0_f64,
                    true,
                ),
                (IntTy::I64, false) => (-1.0_f64, 18_446_744_073_709_551_616.0_f64, false),
            };
            let lo_v = b.ins().f64const(lo);
            let hi_v = b.ins().f64const(hi);
            let low_bad = b.ins().fcmp(
                if lo_inclusive {
                    FloatCC::LessThan
                } else {
                    FloatCC::LessThanOrEqual
                },
                f64_v,
                lo_v,
            );
            let high_bad = b.ins().fcmp(FloatCC::GreaterThanOrEqual, f64_v, hi_v);
            let bad1 = b.ins().bor(is_nan, low_bad);
            let bad = b.ins().bor(bad1, high_bad);
            let bad_blk = b.create_block();
            let ok_blk = b.create_block();
            b.ins().brif(bad, bad_blk, &[], ok_blk, &[]);
            b.switch_to_block(bad_blk);
            b.set_cold_block(bad_blk);
            let tc = b.ins().iconst(I64, Trap::BadConversion.code());
            emit_jump_trap(b, lctx, tc);

            b.switch_to_block(ok_blk);
            let dst_ty = if to == IntTy::I32 { I32 } else { I64 };
            let r = if signed {
                b.ins().fcvt_to_sint_sat(dst_ty, f64_v)
            } else {
                b.ins().fcvt_to_uint_sat(dst_ty, f64_v)
            };
            vec![r]
        }
        Inst::IToFConv { op, a } => {
            let (_, to, signed) = op.parts();
            let dst_ty = if to == FloatTy::F32 { F32 } else { F64 };
            let r = if signed {
                b.ins().fcvt_from_sint(dst_ty, v(*a))
            } else {
                b.ins().fcvt_from_uint(dst_ty, v(*a))
            };
            vec![r]
        }
        Inst::Cast { op, a } => {
            let r = match op {
                CastOp::Demote => b.ins().fdemote(F32, v(*a)),
                CastOp::Promote => b.ins().fpromote(F64, v(*a)),
                CastOp::ReinterpI32F32 => b.ins().bitcast(F32, MemFlags::new(), v(*a)),
                CastOp::ReinterpF32I32 => b.ins().bitcast(I32, MemFlags::new(), v(*a)),
                CastOp::ReinterpI64F64 => b.ins().bitcast(F64, MemFlags::new(), v(*a)),
                CastOp::ReinterpF64I64 => b.ins().bitcast(I64, MemFlags::new(), v(*a)),
            };
            vec![r]
        }

        // ---- Linear memory ----
        Inst::Load { op, addr, offset } => {
            let (_, rty, width, signed) = op.info();
            let phys = emit_confine(
                b,
                lctx,
                checked,
                ubs,
                vals,
                *addr,
                *offset,
                width,
                ConfineMode::ElideOrShare,
            );
            let single_page = is_aligned_access(aligns, *addr, *offset, width);
            emit_kernel_page_check(b, lctx, phys, width, false, single_page, Some(site_reexec));
            let res = if matches!(rty, ValType::F32 | ValType::F64 | ValType::V128) {
                b.ins().load(clif_ty(rty)?, mem_flags(), phys, 0)
            } else {
                let load_ty = width_ty(width);
                let raw = b.ins().load(load_ty, mem_flags(), phys, 0);
                let dst_ty = clif_ty(rty)?;
                if load_ty == dst_ty {
                    raw
                } else if signed {
                    b.ins().sextend(dst_ty, raw)
                } else {
                    b.ins().uextend(dst_ty, raw)
                }
            };
            vec![res]
        }
        Inst::Store {
            op,
            addr,
            value,
            offset,
        } => {
            let (_, vty, width) = op.info();
            let phys = emit_confine(
                b,
                lctx,
                checked,
                ubs,
                vals,
                *addr,
                *offset,
                width,
                ConfineMode::ElideOrShare,
            );
            let single_page = is_aligned_access(aligns, *addr, *offset, width);
            emit_kernel_page_check(b, lctx, phys, width, true, single_page, Some(site_reexec));
            if matches!(vty, ValType::F32 | ValType::F64 | ValType::V128) {
                b.ins().store(mem_flags(), v(*value), phys, 0);
            } else {
                let store_ty = width_ty(width);
                let val = if store_ty == clif_ty(vty)? {
                    v(*value)
                } else {
                    b.ins().ireduce(store_ty, v(*value))
                };
                b.ins().store(mem_flags(), val, phys, 0);
            }
            vec![]
        }
        Inst::MemCopy { dst, src, len } => {
            emit_mem_copy(
                b,
                lctx,
                checked,
                ubs,
                vals,
                *dst,
                *src,
                *len,
                lctx.demand_page.is_some().then_some(site_reexec),
            );
            vec![]
        }
        Inst::MemFill { dst, val, len } => {
            emit_mem_fill(
                b,
                lctx,
                checked,
                ubs,
                vals,
                *dst,
                *val,
                *len,
                lctx.demand_page.is_some().then_some(site_reexec),
            );
            vec![]
        }

        // ---- Atomics, futex, TLS ----
        // #3494: `Relaxed` load/store uses naturally-aligned single-copy atomic `load`/`store`
        // (avoiding `xchg` on x86-64 and `LDAR`/`STLR` on ARM64); stronger orderings use
        // Cranelift's `atomic_load`/`atomic_store`.
        Inst::AtomicLoad {
            ty,
            order,
            addr,
            offset,
        } => {
            let width = if *ty == IntTy::I32 { 4 } else { 8 };
            emit_align_check(b, lctx, v(*addr), *offset, width);
            let phys = emit_confine(
                b,
                lctx,
                checked,
                ubs,
                vals,
                *addr,
                *offset,
                width,
                ConfineMode::ElideExact,
            );
            // `emit_align_check` proved `(addr + offset) & (width - 1) == 0`, so the access
            // cannot cross a page boundary.
            emit_kernel_page_check(b, lctx, phys, width, false, true, Some(site_reexec));
            let clif = if *ty == IntTy::I32 { I32 } else { I64 };
            let r = if matches!(order, IrOrdering::Relaxed) {
                b.ins().load(clif, mem_flags(), phys, 0)
            } else {
                b.ins().atomic_load(clif, mem_flags(), phys)
            };
            vec![r]
        }
        Inst::AtomicStore {
            ty,
            order,
            addr,
            value,
            offset,
        } => {
            let width = if *ty == IntTy::I32 { 4 } else { 8 };
            emit_align_check(b, lctx, v(*addr), *offset, width);
            let phys = emit_confine(
                b,
                lctx,
                checked,
                ubs,
                vals,
                *addr,
                *offset,
                width,
                ConfineMode::ElideExact,
            );
            emit_kernel_page_check(b, lctx, phys, width, true, true, Some(site_reexec));
            if matches!(order, IrOrdering::Relaxed) {
                b.ins().store(mem_flags(), v(*value), phys, 0);
            } else {
                b.ins().atomic_store(mem_flags(), v(*value), phys);
            }
            vec![]
        }
        Inst::AtomicRmw {
            ty,
            op,
            order: _,
            addr,
            value,
            offset,
        } => {
            let width = if *ty == IntTy::I32 { 4 } else { 8 };
            emit_align_check(b, lctx, v(*addr), *offset, width);
            let phys = emit_confine(
                b,
                lctx,
                checked,
                ubs,
                vals,
                *addr,
                *offset,
                width,
                ConfineMode::ElideExact,
            );
            emit_kernel_page_check(b, lctx, phys, width, true, true, Some(site_reexec));
            let clif = if *ty == IntTy::I32 { I32 } else { I64 };
            vec![b
                .ins()
                .atomic_rmw(clif, mem_flags(), clif_rmw_op(*op), phys, v(*value))]
        }
        Inst::AtomicCmpxchg {
            ty,
            order: _,
            addr,
            expected,
            replacement,
            offset,
        } => {
            let width = if *ty == IntTy::I32 { 4 } else { 8 };
            emit_align_check(b, lctx, v(*addr), *offset, width);
            let phys = emit_confine(
                b,
                lctx,
                checked,
                ubs,
                vals,
                *addr,
                *offset,
                width,
                ConfineMode::ElideExact,
            );
            emit_kernel_page_check(b, lctx, phys, width, true, true, Some(site_reexec));
            vec![b
                .ins()
                .atomic_cas(mem_flags(), phys, v(*expected), v(*replacement))]
        }
        Inst::AtomicFence { order } => {
            if !matches!(order, IrOrdering::Relaxed) {
                b.ins().fence();
            }
            vec![]
        }
        Inst::MemoryWait {
            ty,
            addr,
            expected,
            timeout,
        } => {
            let width = if *ty == IntTy::I32 { 4 } else { 8 };
            emit_align_check(b, lctx, v(*addr), 0, width);
            emit_fuel_flush(b, lctx);
            let exp64 = if *ty == IntTy::I32 {
                b.ins().uextend(I64, v(*expected))
            } else {
                v(*expected)
            };
            let w64 = b.ins().iconst(I32, i64::from(*ty == IntTy::I64));
            let vm = lctx.vmctx.read(b);
            let call = b.ins().call(
                lctx.thunks.futex_wait,
                &[vm, v(*addr), exp64, w64, v(*timeout)],
            );
            let res = b.inst_results(call)[0];
            emit_check_trap(b, lctx, Some(site_reexec));
            emit_fuel_reload(b, lctx);
            vec![res]
        }
        Inst::MemoryNotify { addr, count } => {
            // Oracle `Mem::confine_for_notify` applies only reservation bounds (no alignment or
            // protection check), enforced in `krt_futex_notify`.
            emit_fuel_flush(b, lctx);
            let vm = lctx.vmctx.read(b);
            let call = b
                .ins()
                .call(lctx.thunks.futex_notify, &[vm, v(*addr), v(*count)]);
            let res = b.inst_results(call)[0];
            emit_check_trap(b, lctx, None);
            emit_fuel_reload(b, lctx);
            vec![res]
        }
        Inst::VcpuTlsGet => {
            let vm = lctx.vmctx.read(b);
            let ptr = b.ins().load(I64, MemFlags::trusted(), vm, OFF_CARRIER_TLS);
            vec![b.ins().load(I64, MemFlags::trusted(), ptr, 0)]
        }
        Inst::VcpuTlsSet { val } => {
            let vm = lctx.vmctx.read(b);
            let ptr = b.ins().load(I64, MemFlags::trusted(), vm, OFF_CARRIER_TLS);
            b.ins().store(MemFlags::trusted(), v(*val), ptr, 0);
            vec![]
        }

        // ---- Threads & fibers ----
        Inst::ThreadSpawn { func, arg0, arg1 } => {
            emit_fuel_flush(b, lctx);
            let vm = lctx.vmctx.read(b);
            let target_v = if let Some(gv) = lctx.got_var {
                let got = gv.read(b);
                let base = b.ins().load(
                    I64,
                    MemFlags::trusted().with_readonly(),
                    got,
                    temen_ir::PicLayout::OFF_REF_FUNC_BASE,
                );
                let slot = if *func == 0 {
                    base
                } else {
                    b.ins().iadd_imm(base, i64::from(*func))
                };
                let lo_mask = b.ins().iconst(I64, 0xffff_ffff_u64 as i64);
                let lo = b.ins().band(slot, lo_mask);
                let hi = b
                    .ins()
                    .iconst(I64, (u64::from(PIC_SLOT_UNIT_ID) << 32) as i64);
                b.ins().bor(hi, lo)
            } else {
                let target = (u64::from(lctx.unit_id) << 32) | u64::from(*func);
                b.ins().iconst(I64, target as i64)
            };
            let call = b.ins().call(
                lctx.thunks.thread_spawn,
                &[vm, target_v, v(*arg0), v(*arg1)],
            );
            let res = b.inst_results(call)[0];
            emit_check_trap(b, lctx, None);
            emit_fuel_reload(b, lctx);
            vec![res]
        }
        Inst::ThreadJoin { handle } => {
            emit_fuel_flush(b, lctx);
            let slot = lctx.get_out_slot_8(b);
            let out_ptr = b.ins().stack_addr(I64, slot, 0);
            let vm = lctx.vmctx.read(b);
            let call = b
                .ins()
                .call(lctx.thunks.thread_join, &[vm, v(*handle), out_ptr]);
            let status = b.inst_results(call)[0];
            emit_check_trap(b, lctx, Some(site_reexec));
            emit_fuel_reload(b, lctx);
            let val = b.ins().stack_load(I64, slot, 0);
            vec![status, val]
        }
        Inst::ContNew { func, arg0 } => {
            emit_fuel_flush(b, lctx);
            let vm = lctx.vmctx.read(b);
            let call = b
                .ins()
                .call(lctx.thunks.fiber_new, &[vm, v(*func), v(*arg0)]);
            let res = b.inst_results(call)[0];
            emit_check_trap(b, lctx, None);
            emit_fuel_reload(b, lctx);
            vec![res]
        }
        Inst::ContResume { k, arg, block } => {
            emit_safepoint(b, lctx, Some(site_reexec));
            emit_fuel_flush(b, lctx);
            let slot = lctx.get_out_slot_8(b);
            let out_ptr = b.ins().stack_addr(I64, slot, 0);
            let vm = lctx.vmctx.read(b);
            let blk_v = b.ins().iconst(I32, i64::from(*block));
            let call = b.ins().call(
                lctx.thunks.fiber_resume,
                &[vm, v(*k), v(*arg), blk_v, out_ptr],
            );
            let status = b.inst_results(call)[0];
            emit_check_trap(b, lctx, Some(site_reexec));
            emit_fuel_reload(b, lctx);
            let val = b.ins().stack_load(I64, slot, 0);
            vec![status, val]
        }
        Inst::Suspend { value } => {
            emit_fuel_flush(b, lctx);
            let vm = lctx.vmctx.read(b);
            let call = b.ins().call(lctx.thunks.fiber_suspend, &[vm, v(*value)]);
            let res = b.inst_results(call)[0];
            emit_check_trap(b, lctx, Some(site_post));
            emit_fuel_reload(b, lctx);
            vec![res]
        }

        // ---- Calls & capabilities ----
        Inst::Call { func, args } => {
            let callee = &lctx.m.funcs[*func as usize];
            let callee_results = &callee.results;
            let sret = uses_sret(callee_results);
            let vm = lctx.vmctx.read(b);
            let args = lctx.f.vals(*args);
            let fuel = b.use_var(lctx.fuel_rem);
            let mut call_args = Vec::with_capacity(2 + usize::from(sret) + args.len());
            call_args.push(vm);
            let sret_slot = if sret {
                let slot = lctx.get_sret_buf(b);
                call_args.push(b.ins().stack_addr(I64, slot, 0));
                Some(slot)
            } else {
                None
            };
            call_args.push(fuel);
            for &a in args.iter() {
                call_args.push(v(a));
            }
            let call = if lctx.lazy && *func != lctx.func_idx {
                let (code_ptr, sig_ref) =
                    emit_lazy_direct_resolve(b, lctx, *func, &callee.params, callee_results)?;
                b.ins().call_indirect(sig_ref, code_ptr, &call_args)
            } else {
                b.ins().call(lctx.local_funcs[func], &call_args)
            };
            let raw: Vec<Value> = b.inst_results(call).to_vec();
            emit_check_trap_fuel(b, lctx, raw[0], Some(site_post));
            b.def_var(lctx.fuel_rem, raw[0]);
            let results: Vec<Value> = if let Some(slot) = sret_slot {
                callee_results
                    .iter()
                    .enumerate()
                    .map(|(i, &rt)| {
                        let raw = b.ins().stack_load(I64, slot, (i * 8) as i32);
                        decode_slot_val(b, rt, raw)
                    })
                    .collect()
            } else {
                raw[1..].to_vec()
            };
            results
        }
        Inst::CallIndirect { ty, idx, args } => {
            let ft = func_sig(lctx.m, *ty)?;
            let args = lctx.f.vals(*args);
            let (code_ptr, rec_got, sig_ref) = emit_indirect_resolve(b, lctx, v(*idx), ft)?;
            let sret = uses_sret(&ft.results);
            let vm = lctx.vmctx.read(b);
            let fuel = b.use_var(lctx.fuel_rem);
            let mut call_args = Vec::with_capacity(2 + usize::from(sret) + args.len());
            call_args.push(vm);
            let sret_slot = if sret {
                let slot = lctx.get_sret_buf(b);
                call_args.push(b.ins().stack_addr(I64, slot, 0));
                Some(slot)
            } else {
                None
            };
            call_args.push(fuel);
            for &a in args.iter() {
                call_args.push(v(a));
            }
            let raw: Vec<Value> = if let Some(rec_got) = rec_got {
                // GOT fast path (#3288): non-PIC callers execute with `vmctx.got == 0` and PIC
                // callers carry their own `got_var`, so same-GOT calls skip `OFF_GOT` writes.
                let need_swap = match lctx.got_var {
                    Some(gv) => {
                        let sg = gv.read(b);
                        b.ins().icmp(IntCC::NotEqual, rec_got, sg)
                    }
                    None => b.ins().icmp_imm(IntCC::NotEqual, rec_got, 0),
                };
                let fast_blk = b.create_block();
                let swap_blk = b.create_block();
                let join_blk = b.create_block();
                b.set_cold_block(swap_blk);
                b.append_block_param(join_blk, I64); // returned fuel_rem
                if !sret {
                    for &rt in &ft.results {
                        b.append_block_param(join_blk, clif_ty(rt)?);
                    }
                }
                b.ins().brif(need_swap, swap_blk, &[], fast_blk, &[]);

                b.switch_to_block(fast_blk);
                let call_fast = b.ins().call_indirect(sig_ref, code_ptr, &call_args);
                let fast_args: Vec<BlockArg> = b
                    .inst_results(call_fast)
                    .iter()
                    .copied()
                    .map(BlockArg::Value)
                    .collect();
                b.ins().jump(join_blk, &fast_args);

                b.switch_to_block(swap_blk);
                let saved_got = match lctx.got_var {
                    Some(gv) => gv.read(b),
                    None => b.ins().load(I64, MemFlags::trusted(), vm, OFF_GOT),
                };
                b.ins().store(MemFlags::trusted(), rec_got, vm, OFF_GOT);
                let call_swap = b.ins().call_indirect(sig_ref, code_ptr, &call_args);
                b.ins().store(MemFlags::trusted(), saved_got, vm, OFF_GOT);
                let swap_args: Vec<BlockArg> = b
                    .inst_results(call_swap)
                    .iter()
                    .copied()
                    .map(BlockArg::Value)
                    .collect();
                b.ins().jump(join_blk, &swap_args);

                b.switch_to_block(join_blk);
                b.block_params(join_blk).to_vec()
            } else {
                // Standalone non-PIC module (#3413): every fn_table slot has `got == 0`.
                let call = b.ins().call_indirect(sig_ref, code_ptr, &call_args);
                b.inst_results(call).to_vec()
            };
            emit_check_trap_fuel(b, lctx, raw[0], Some(site_post));
            b.def_var(lctx.fuel_rem, raw[0]);
            let results: Vec<Value> = if let Some(slot) = sret_slot {
                ft.results
                    .iter()
                    .enumerate()
                    .map(|(i, &rt)| {
                        let raw = b.ins().stack_load(I64, slot, (i * 8) as i32);
                        decode_slot_val(b, rt, raw)
                    })
                    .collect()
            } else {
                raw[1..].to_vec()
            };
            results
        }
        Inst::CapCall { sig, idx } => {
            let c = lctx.f.cap_call(*idx);
            let ft = func_sig(lctx.m, *sig)?;
            let args: Vec<Value> = lctx.f.vals(c.args).iter().map(|&a| v(a)).collect();
            emit_cap_call(
                b,
                lctx,
                v(c.handle),
                c.type_id,
                c.op,
                &args,
                &ft.params,
                &ft.results,
                Some(site_reexec),
            )?
        }
        Inst::CallImport { import, op, args } => {
            let ft = lctx
                .m
                .import_op_sig(*import, *op)
                .ok_or(KernelCompileError::InvalidTypeRef(*import))?;
            let args: Vec<Value> = lctx.f.vals(*args).iter().map(|&a| v(a)).collect();
            let zero = b.ins().iconst(I32, 0);
            if let (Some(gv), Some(pi)) = (lctx.got_var, lctx.pic) {
                let got = gv.read(b);
                let slot64 = b.ins().load(
                    I64,
                    MemFlags::trusted().with_readonly(),
                    got,
                    pi.layout.import_slot_off(*import),
                );
                let slot32 = b.ins().ireduce(I32, slot64);
                let op_v = if *op == 0 {
                    slot32
                } else {
                    let hi = b.ins().iconst(I32, i64::from(*op << 16));
                    b.ins().bor(slot32, hi)
                };
                emit_cap_call_val(
                    b,
                    lctx,
                    zero,
                    CAP_IMPORT_TYPE_ID,
                    op_v,
                    &args,
                    &ft.params,
                    &ft.results,
                    Some(site_reexec),
                )?
            } else {
                emit_cap_call(
                    b,
                    lctx,
                    zero,
                    CAP_IMPORT_TYPE_ID,
                    *import | (*op << 16),
                    &args,
                    &ft.params,
                    &ft.results,
                    Some(site_reexec),
                )?
            }
        }
        Inst::CallSym { import, args, .. } => {
            let ft = lctx
                .m
                .import_op_sig(*import, 0)
                .ok_or(KernelCompileError::InvalidTypeRef(*import))?;
            let arg_ids = lctx.f.vals(*args);
            if let (Some(gv), Some(pi)) = (lctx.got_var, lctx.pic) {
                let &ci = pi
                    .call_sym_idx
                    .get(import)
                    .ok_or(KernelCompileError::InvalidTypeRef(*import))?;
                let off = pi.layout.call_sym_off(ci);
                let my_got = gv.read(b);
                let code_ptr = b
                    .ins()
                    .load(I64, MemFlags::trusted().with_readonly(), my_got, off);
                let callee_got =
                    b.ins()
                        .load(I64, MemFlags::trusted().with_readonly(), my_got, off + 8);
                let sig = kernel_sig(&ft.params, &ft.results)?;
                let sig_ref = b.import_signature(sig);
                let sret = uses_sret(&ft.results);
                let vm = lctx.vmctx.read(b);
                let fuel = b.use_var(lctx.fuel_rem);
                let mut call_args = Vec::with_capacity(2 + usize::from(sret) + arg_ids.len());
                call_args.push(vm);
                let sret_slot = if sret {
                    let slot = lctx.get_sret_buf(b);
                    call_args.push(b.ins().stack_addr(I64, slot, 0));
                    Some(slot)
                } else {
                    None
                };
                call_args.push(fuel);
                for &a in arg_ids.iter() {
                    call_args.push(v(a));
                }
                b.ins().store(MemFlags::trusted(), callee_got, vm, OFF_GOT);
                let call = b.ins().call_indirect(sig_ref, code_ptr, &call_args);
                b.ins().store(MemFlags::trusted(), my_got, vm, OFF_GOT);
                let raw: Vec<Value> = b.inst_results(call).to_vec();
                emit_check_trap_fuel(b, lctx, raw[0], Some(site_post));
                b.def_var(lctx.fuel_rem, raw[0]);
                let results: Vec<Value> = if let Some(slot) = sret_slot {
                    ft.results
                        .iter()
                        .enumerate()
                        .map(|(i, &rt)| {
                            let raw = b.ins().stack_load(I64, slot, (i * 8) as i32);
                            decode_slot_val(b, rt, raw)
                        })
                        .collect()
                } else {
                    raw[1..].to_vec()
                };
                results
            } else {
                let args: Vec<Value> = arg_ids.iter().map(|&a| v(a)).collect();
                let zero = b.ins().iconst(I32, 0);
                emit_cap_call(
                    b,
                    lctx,
                    zero,
                    CAP_IMPORT_TYPE_ID,
                    *import,
                    &args,
                    &ft.params,
                    &ft.results,
                    Some(site_reexec),
                )?
            }
        }
        Inst::CallImportDyn {
            ty,
            op,
            handle,
            args,
        } => {
            let ft = lctx
                .m
                .interface_ops(*ty)
                .and_then(|ops| ops.get(*op as usize).copied())
                .ok_or(KernelCompileError::InvalidTypeRef(*ty))?;
            let args: Vec<Value> = lctx.f.vals(*args).iter().map(|&a| v(a)).collect();
            if let Some(gv) = lctx.got_var {
                let got = gv.read(b);
                let tbase64 = b.ins().load(
                    I64,
                    MemFlags::trusted().with_readonly(),
                    got,
                    temen_ir::PicLayout::OFF_TYPE_BASE,
                );
                let tbase = b.ins().ireduce(I32, tbase64);
                let ty_v = b.ins().iadd_imm(tbase, i64::from(*ty));
                let hi = b.ins().iconst(I32, i64::from(*op << 16));
                let op_v = b.ins().bor(ty_v, hi);
                emit_cap_call_val(
                    b,
                    lctx,
                    v(*handle),
                    CAP_DYN_TYPE_ID,
                    op_v,
                    &args,
                    &ft.params,
                    &ft.results,
                    Some(site_reexec),
                )?
            } else {
                emit_cap_call(
                    b,
                    lctx,
                    v(*handle),
                    CAP_DYN_TYPE_ID,
                    *ty | (*op << 16),
                    &args,
                    &ft.params,
                    &ft.results,
                    Some(site_reexec),
                )?
            }
        }
        Inst::ExportHandle { export } => {
            let zero = b.ins().iconst(I32, 0);
            emit_cap_call(
                b,
                lctx,
                zero,
                CAP_SELF_TYPE_ID,
                8 | (*export << 8),
                &[],
                &[],
                &[ValType::I32],
                Some(site_reexec),
            )?
        }
        Inst::ImportAttach { import, handle } => {
            let zero = b.ins().iconst(I32, 0);
            if let (Some(gv), Some(pi)) = (lctx.got_var, lctx.pic) {
                let got = gv.read(b);
                let slot64 = b.ins().load(
                    I64,
                    MemFlags::trusted().with_readonly(),
                    got,
                    pi.layout.import_slot_off(*import),
                );
                let slot32 = b.ins().ireduce(I32, slot64);
                emit_cap_call_val(
                    b,
                    lctx,
                    zero,
                    CAP_IMPORT_ATTACH_TYPE_ID,
                    slot32,
                    &[v(*handle)],
                    &[ValType::I32],
                    &[ValType::I32],
                    Some(site_reexec),
                )?
            } else {
                emit_cap_call(
                    b,
                    lctx,
                    zero,
                    CAP_IMPORT_ATTACH_TYPE_ID,
                    *import,
                    &[v(*handle)],
                    &[ValType::I32],
                    &[ValType::I32],
                    Some(site_reexec),
                )?
            }
        }
        Inst::CapSelfTypeId { ty } => {
            let zero = b.ins().iconst(I32, 0);
            if let Some(gv) = lctx.got_var {
                let got = gv.read(b);
                let tbase64 = b.ins().load(
                    I64,
                    MemFlags::trusted().with_readonly(),
                    got,
                    temen_ir::PicLayout::OFF_TYPE_BASE,
                );
                let tbase = b.ins().ireduce(I32, tbase64);
                let ty_v = b.ins().iadd_imm(tbase, i64::from(*ty));
                let sh = b.ins().ishl_imm(ty_v, 8);
                let op_v = b.ins().bor_imm(sh, 6);
                emit_cap_call_val(
                    b,
                    lctx,
                    zero,
                    CAP_SELF_TYPE_ID,
                    op_v,
                    &[],
                    &[],
                    &[ValType::I32],
                    Some(site_reexec),
                )?
            } else {
                emit_cap_call(
                    b,
                    lctx,
                    zero,
                    CAP_SELF_TYPE_ID,
                    6 | (*ty << 8),
                    &[],
                    &[],
                    &[ValType::I32],
                    Some(site_reexec),
                )?
            }
        }
        Inst::CapSelfCovers { handle, ty } => {
            let zero = b.ins().iconst(I32, 0);
            if let Some(gv) = lctx.got_var {
                let got = gv.read(b);
                let tbase64 = b.ins().load(
                    I64,
                    MemFlags::trusted().with_readonly(),
                    got,
                    temen_ir::PicLayout::OFF_TYPE_BASE,
                );
                let tbase = b.ins().ireduce(I32, tbase64);
                let ty_v = b.ins().iadd_imm(tbase, i64::from(*ty));
                let sh = b.ins().ishl_imm(ty_v, 8);
                let op_v = b.ins().bor_imm(sh, 7);
                emit_cap_call_val(
                    b,
                    lctx,
                    zero,
                    CAP_SELF_TYPE_ID,
                    op_v,
                    &[v(*handle)],
                    &[ValType::I32],
                    &[ValType::I32],
                    Some(site_reexec),
                )?
            } else {
                emit_cap_call(
                    b,
                    lctx,
                    zero,
                    CAP_SELF_TYPE_ID,
                    7 | (*ty << 8),
                    &[v(*handle)],
                    &[ValType::I32],
                    &[ValType::I32],
                    Some(site_reexec),
                )?
            }
        }

        // ---- §17 SIMD (`v128` — consolidated in v21 / #3491) ----
        Inst::ConstV128(bytes) => {
            let c = b.func.dfg.constants.insert(ConstantData::from(&bytes[..]));
            vec![b.ins().vconst(I8X16, c)]
        }
        Inst::Splat { shape, a } => {
            let s = v(*a);
            let lane = crate::lane_clif(*shape);
            let s = if b.func.dfg.value_type(s) == lane {
                s
            } else if lane == I8 || lane == I16 {
                b.ins().ireduce(lane, s)
            } else {
                s
            };
            let rv = b.ins().splat(crate::vec_ty(*shape), s);
            vec![crate::vcast(b, rv, I8X16)]
        }
        Inst::ExtractLane {
            shape,
            lane,
            signed,
            a,
        } => {
            let xv = crate::vcast(b, v(*a), crate::vec_ty(*shape));
            let raw = b.ins().extractlane(xv, *lane);
            let r = match shape {
                VShape::I8x16 | VShape::I16x8 => {
                    if *signed {
                        b.ins().sextend(I32, raw)
                    } else {
                        b.ins().uextend(I32, raw)
                    }
                }
                _ => raw,
            };
            vec![r]
        }
        Inst::ReplaceLane {
            shape,
            lane,
            a,
            b: rb,
        } => {
            let xv = crate::vcast(b, v(*a), crate::vec_ty(*shape));
            let s = v(*rb);
            let lty = crate::lane_clif(*shape);
            let s = if b.func.dfg.value_type(s) == lty {
                s
            } else if lty == I8 || lty == I16 {
                b.ins().ireduce(lty, s)
            } else {
                s
            };
            let r = b.ins().insertlane(xv, s, *lane);
            vec![crate::vcast(b, r, I8X16)]
        }
        Inst::VShift { shape, op, a, amt } => {
            let ty = crate::vec_ty(*shape);
            let x = crate::vcast(b, v(*a), ty);
            let bits = (shape.lane_bytes() * 8) as i64;
            let sh = b.ins().band_imm(v(*amt), bits - 1);
            let r = match op {
                VShiftOp::Shl => b.ins().ishl(x, sh),
                VShiftOp::ShrU => b.ins().ushr(x, sh),
                VShiftOp::ShrS => b.ins().sshr(x, sh),
            };
            vec![crate::vcast(b, r, I8X16)]
        }
        Inst::VUn { op, a } => {
            let raw = v(*a);
            let r = match op {
                VUnOp::Int(shape, o) => {
                    let x = crate::vcast(b, raw, crate::vec_ty(*shape));
                    let r = match o {
                        VIntUnOp::Abs => b.ins().iabs(x),
                        VIntUnOp::Neg => b.ins().ineg(x),
                    };
                    crate::vcast(b, r, I8X16)
                }
                VUnOp::Float(shape, o) => {
                    let x = crate::vcast(b, raw, crate::vec_ty(*shape));
                    let r = crate::float_un(b, crate::vf_un(*o), x);
                    crate::vcast(b, r, I8X16)
                }
                VUnOp::Widen(shape, o) => {
                    let src_ty =
                        crate::vec_ty(shape.narrower().expect("verifier ensures a narrower shape"));
                    let x = crate::vcast(b, raw, src_ty);
                    let r = match o.parts() {
                        (true, true) => b.ins().swiden_low(x),
                        (false, true) => b.ins().swiden_high(x),
                        (true, false) => b.ins().uwiden_low(x),
                        (false, false) => b.ins().uwiden_high(x),
                    };
                    crate::vcast(b, r, I8X16)
                }
                VUnOp::Convert(o) => {
                    let r = match o {
                        VCvtOp::F32x4ConvertI32x4S => {
                            let x = crate::vcast(b, raw, I32X4);
                            b.ins().fcvt_from_sint(F32X4, x)
                        }
                        VCvtOp::F32x4ConvertI32x4U => {
                            let x = crate::vcast(b, raw, I32X4);
                            b.ins().fcvt_from_uint(F32X4, x)
                        }
                        VCvtOp::I32x4TruncSatF32x4S => {
                            let x = crate::vcast(b, raw, F32X4);
                            b.ins().fcvt_to_sint_sat(I32X4, x)
                        }
                        VCvtOp::I32x4TruncSatF32x4U => {
                            let x = crate::vcast(b, raw, F32X4);
                            b.ins().fcvt_to_uint_sat(I32X4, x)
                        }
                        VCvtOp::F32x4DemoteF64x2Zero => {
                            let x = crate::vcast(b, raw, F64X2);
                            b.ins().fvdemote(x)
                        }
                        VCvtOp::F64x2PromoteLowF32x4 => {
                            let x = crate::vcast(b, raw, F32X4);
                            b.ins().fvpromote_low(x)
                        }
                        VCvtOp::F64x2ConvertLowI32x4S => {
                            let x = crate::vcast(b, raw, I32X4);
                            let w = b.ins().swiden_low(x);
                            b.ins().fcvt_from_sint(F64X2, w)
                        }
                        VCvtOp::F64x2ConvertLowI32x4U => {
                            let x = crate::vcast(b, raw, I32X4);
                            let w = b.ins().uwiden_low(x);
                            b.ins().fcvt_from_uint(F64X2, w)
                        }
                        VCvtOp::I32x4TruncSatF64x2SZero => {
                            let x = crate::vcast(b, raw, F64X2);
                            let conv = b.ins().fcvt_to_sint_sat(I64X2, x);
                            let zc = b
                                .func
                                .dfg
                                .constants
                                .insert(ConstantData::from(&[0u8; 16][..]));
                            let zero = b.ins().vconst(I64X2, zc);
                            b.ins().snarrow(conv, zero)
                        }
                        VCvtOp::I32x4TruncSatF64x2UZero => {
                            let x = crate::vcast(b, raw, F64X2);
                            let conv = b.ins().fcvt_to_uint_sat(I64X2, x);
                            let zc = b
                                .func
                                .dfg
                                .constants
                                .insert(ConstantData::from(&[0u8; 16][..]));
                            let zero = b.ins().vconst(I64X2, zc);
                            b.ins().uunarrow(conv, zero)
                        }
                    };
                    crate::vcast(b, r, I8X16)
                }
                VUnOp::Not => b.ins().bnot(raw),
                VUnOp::Popcnt => b.ins().popcnt(raw),
                VUnOp::ExtAddPairwise { shape, signed } => {
                    let src = crate::vec_ty(
                        shape
                            .narrower()
                            .expect("verifier ensures a narrower source"),
                    );
                    let x = crate::vcast(b, raw, src);
                    let (lo, hi) = if *signed {
                        (b.ins().swiden_low(x), b.ins().swiden_high(x))
                    } else {
                        (b.ins().uwiden_low(x), b.ins().uwiden_high(x))
                    };
                    let r = b.ins().iadd_pairwise(lo, hi);
                    crate::vcast(b, r, I8X16)
                }
            };
            vec![r]
        }
        Inst::VBin { op, a, b: rb } => {
            let ra = v(*a);
            let rbv = v(*rb);
            let r = match op {
                VBinOp::Int(shape, o) => {
                    let ty = crate::vec_ty(*shape);
                    let x = crate::vcast(b, ra, ty);
                    let y = crate::vcast(b, rbv, ty);
                    let r = match o {
                        VIntBinOp::Add => b.ins().iadd(x, y),
                        VIntBinOp::Sub => b.ins().isub(x, y),
                        VIntBinOp::Mul if *shape == VShape::I8x16 => {
                            let (xl, yl) = (b.ins().uwiden_low(x), b.ins().uwiden_low(y));
                            let (xh, yh) = (b.ins().uwiden_high(x), b.ins().uwiden_high(y));
                            let pl = b.ins().imul(xl, yl);
                            let ph = b.ins().imul(xh, yh);
                            let m = b.ins().iconst(I16, 0x00ff);
                            let mask = b.ins().splat(I16X8, m);
                            let pl = b.ins().band(pl, mask);
                            let ph = b.ins().band(ph, mask);
                            b.ins().unarrow(pl, ph)
                        }
                        VIntBinOp::Mul => b.ins().imul(x, y),
                        VIntBinOp::MinS if *shape == VShape::I64x2 => {
                            let m = b.ins().icmp(IntCC::SignedLessThan, x, y);
                            b.ins().bitselect(m, x, y)
                        }
                        VIntBinOp::MinU if *shape == VShape::I64x2 => {
                            let m = b.ins().icmp(IntCC::UnsignedLessThan, x, y);
                            b.ins().bitselect(m, x, y)
                        }
                        VIntBinOp::MaxS if *shape == VShape::I64x2 => {
                            let m = b.ins().icmp(IntCC::SignedGreaterThan, x, y);
                            b.ins().bitselect(m, x, y)
                        }
                        VIntBinOp::MaxU if *shape == VShape::I64x2 => {
                            let m = b.ins().icmp(IntCC::UnsignedGreaterThan, x, y);
                            b.ins().bitselect(m, x, y)
                        }
                        VIntBinOp::MinS => b.ins().smin(x, y),
                        VIntBinOp::MinU => b.ins().umin(x, y),
                        VIntBinOp::MaxS => b.ins().smax(x, y),
                        VIntBinOp::MaxU => b.ins().umax(x, y),
                    };
                    crate::vcast(b, r, I8X16)
                }
                VBinOp::IntCmp(shape, o) => {
                    let ty = crate::vec_ty(*shape);
                    let x = crate::vcast(b, ra, ty);
                    let y = crate::vcast(b, rbv, ty);
                    let cc = match o {
                        VICmpOp::Eq => IntCC::Equal,
                        VICmpOp::Ne => IntCC::NotEqual,
                        VICmpOp::LtS => IntCC::SignedLessThan,
                        VICmpOp::LtU => IntCC::UnsignedLessThan,
                        VICmpOp::GtS => IntCC::SignedGreaterThan,
                        VICmpOp::GtU => IntCC::UnsignedGreaterThan,
                        VICmpOp::LeS => IntCC::SignedLessThanOrEqual,
                        VICmpOp::LeU => IntCC::UnsignedLessThanOrEqual,
                        VICmpOp::GeS => IntCC::SignedGreaterThanOrEqual,
                        VICmpOp::GeU => IntCC::UnsignedGreaterThanOrEqual,
                    };
                    let r = b.ins().icmp(cc, x, y);
                    crate::vcast(b, r, I8X16)
                }
                VBinOp::Float(shape, o) => {
                    let ty = crate::vec_ty(*shape);
                    let x = crate::vcast(b, ra, ty);
                    let y = crate::vcast(b, rbv, ty);
                    let r = crate::float_bin(b, crate::vf_bin(*o), x, y);
                    crate::vcast(b, r, I8X16)
                }
                VBinOp::FloatCmp(shape, o) => {
                    let ty = crate::vec_ty(*shape);
                    let x = crate::vcast(b, ra, ty);
                    let y = crate::vcast(b, rbv, ty);
                    let cc = match o {
                        VFCmpOp::Eq => FloatCC::Equal,
                        VFCmpOp::Ne => FloatCC::NotEqual,
                        VFCmpOp::Lt => FloatCC::LessThan,
                        VFCmpOp::Gt => FloatCC::GreaterThan,
                        VFCmpOp::Le => FloatCC::LessThanOrEqual,
                        VFCmpOp::Ge => FloatCC::GreaterThanOrEqual,
                    };
                    let r = b.ins().fcmp(cc, x, y);
                    crate::vcast(b, r, I8X16)
                }
                VBinOp::Sat(shape, o) => {
                    let ty = crate::vec_ty(*shape);
                    let x = crate::vcast(b, ra, ty);
                    let y = crate::vcast(b, rbv, ty);
                    let r = match o {
                        VSatBinOp::AddS => b.ins().sadd_sat(x, y),
                        VSatBinOp::AddU => b.ins().uadd_sat(x, y),
                        VSatBinOp::SubS => b.ins().ssub_sat(x, y),
                        VSatBinOp::SubU => b.ins().usub_sat(x, y),
                    };
                    crate::vcast(b, r, I8X16)
                }
                VBinOp::Narrow(shape, o) => {
                    let src_ty =
                        crate::vec_ty(shape.wider().expect("verifier ensures a wider source"));
                    let x = crate::vcast(b, ra, src_ty);
                    let y = crate::vcast(b, rbv, src_ty);
                    let r = match o {
                        VNarrowOp::S => b.ins().snarrow(x, y),
                        VNarrowOp::U => b.ins().unarrow(x, y),
                    };
                    crate::vcast(b, r, I8X16)
                }
                VBinOp::PMinMax(shape, o) => {
                    let ty = crate::vec_ty(*shape);
                    let x = crate::vcast(b, ra, ty);
                    let y = crate::vcast(b, rbv, ty);
                    let mask = match o {
                        VPMinMaxOp::Pmin => b.ins().fcmp(FloatCC::LessThan, y, x),
                        VPMinMaxOp::Pmax => b.ins().fcmp(FloatCC::LessThan, x, y),
                    };
                    // Keep `bitselect` at `ty` (`F32X4`/`F64X2`) with `bitcast(ty, fcmp)` so
                    // Cranelift's ISLE matcher folds this into a single `minps`/`maxps`/`minpd`/
                    // `maxpd` instead of emitting `cmpltps` + `pblendvb` (#3529).
                    let m = crate::vcast(b, mask, ty);
                    let r = b.ins().bitselect(m, y, x);
                    crate::vcast(b, r, I8X16)
                }
                VBinOp::Bit(o) => match o {
                    VBitBinOp::And => b.ins().band(ra, rbv),
                    VBitBinOp::Or => b.ins().bor(ra, rbv),
                    VBitBinOp::Xor => b.ins().bxor(ra, rbv),
                    VBitBinOp::AndNot => b.ins().band_not(ra, rbv),
                },
                VBinOp::Swizzle => b.ins().swizzle(ra, rbv),
                VBinOp::Avgr(shape) => {
                    let ty = crate::vec_ty(*shape);
                    let x = crate::vcast(b, ra, ty);
                    let y = crate::vcast(b, rbv, ty);
                    let r = b.ins().avg_round(x, y);
                    crate::vcast(b, r, I8X16)
                }
                VBinOp::Dot => {
                    let x = crate::vcast(b, ra, I16X8);
                    let y = crate::vcast(b, rbv, I16X8);
                    let xl = b.ins().swiden_low(x);
                    let xh = b.ins().swiden_high(x);
                    let yl = b.ins().swiden_low(y);
                    let yh = b.ins().swiden_high(y);
                    let pl = b.ins().imul(xl, yl);
                    let ph = b.ins().imul(xh, yh);
                    let r = b.ins().iadd_pairwise(pl, ph);
                    crate::vcast(b, r, I8X16)
                }
                VBinOp::DotI8 => {
                    let x = crate::vcast(b, ra, I8X16);
                    let y = crate::vcast(b, rbv, I8X16);
                    let xl = b.ins().swiden_low(x);
                    let xh = b.ins().swiden_high(x);
                    let yl = b.ins().swiden_low(y);
                    let yh = b.ins().swiden_high(y);
                    let pl = b.ins().imul(xl, yl);
                    let ph = b.ins().imul(xh, yh);
                    let r = b.ins().iadd_pairwise(pl, ph);
                    crate::vcast(b, r, I8X16)
                }
                VBinOp::ExtMul(shape, o) => {
                    let (low, signed) = o.parts();
                    let src = crate::vec_ty(
                        shape
                            .narrower()
                            .expect("verifier ensures a narrower source"),
                    );
                    let x = crate::vcast(b, ra, src);
                    let y = crate::vcast(b, rbv, src);
                    let (wx, wy) = match (low, signed) {
                        (true, true) => (b.ins().swiden_low(x), b.ins().swiden_low(y)),
                        (false, true) => (b.ins().swiden_high(x), b.ins().swiden_high(y)),
                        (true, false) => (b.ins().uwiden_low(x), b.ins().uwiden_low(y)),
                        (false, false) => (b.ins().uwiden_high(x), b.ins().uwiden_high(y)),
                    };
                    let r = b.ins().imul(wx, wy);
                    crate::vcast(b, r, I8X16)
                }
                VBinOp::Q15MulrSat => {
                    let x = crate::vcast(b, ra, I16X8);
                    let y = crate::vcast(b, rbv, I16X8);
                    let r = b.ins().sqmul_round_sat(x, y);
                    crate::vcast(b, r, I8X16)
                }
            };
            vec![r]
        }
        Inst::VTernary { op, a, b: rb, c } => {
            let r = match op {
                VTernaryOp::Bitselect => b.ins().bitselect(v(*c), v(*a), v(*rb)),
                VTernaryOp::Fma { shape, neg } => {
                    let ty = crate::vec_ty(*shape);
                    let xa = crate::vcast(b, v(*a), ty);
                    let x = if *neg { b.ins().fneg(xa) } else { xa };
                    let y = crate::vcast(b, v(*rb), ty);
                    let z = crate::vcast(b, v(*c), ty);
                    let r = b.ins().fma(x, y, z);
                    crate::vcast(b, r, I8X16)
                }
            };
            vec![r]
        }
        Inst::VReduce { op, a } => {
            let r = match op {
                VReduceOp::AnyTrue => {
                    let t = b.ins().vany_true(v(*a));
                    b.ins().uextend(I32, t)
                }
                VReduceOp::AllTrue(shape) => {
                    let x = crate::vcast(b, v(*a), crate::vec_ty(*shape));
                    let t = b.ins().vall_true(x);
                    b.ins().uextend(I32, t)
                }
                VReduceOp::Bitmask(shape) => {
                    let x = crate::vcast(b, v(*a), crate::vec_ty(*shape));
                    b.ins().vhigh_bits(I32, x)
                }
            };
            vec![r]
        }
        Inst::Shuffle { lanes, a, b: rb } => {
            let imm = b
                .func
                .dfg
                .immediates
                .push(ConstantData::from(&lctx.f.shuffle(*lanes)[..]));
            vec![b.ins().shuffle(v(*a), v(*rb), imm)]
        }

        _ => return Err(KernelCompileError::Unsupported("stage2-op")),
    };
    Ok(out)
}

#[allow(clippy::too_many_arguments)]
fn emit_cap_call(
    b: &mut FunctionBuilder,
    lctx: &LowerCtx,
    handle: Value,
    type_id: u32,
    cap_op: u32,
    args: &[Value],
    param_tys: &[ValType],
    result_tys: &[ValType],
    site: Option<FreezeSite<'_>>,
) -> Result<Vec<Value>, KernelCompileError> {
    let op = b.ins().iconst(I32, i64::from(cap_op));
    emit_cap_call_val(
        b, lctx, handle, type_id, op, args, param_tys, result_tys, site,
    )
}

/// Pack `(handle, nargs, nresults)` into a single 64-bit register argument for `krt_cap_call_r`.
#[inline]
pub const fn pack_cap_handle_counts(handle: i32, nargs: usize, nresults: usize) -> u64 {
    ((handle as u32) as u64) | ((nargs as u64) << 32) | ((nresults as u64) << 40)
}

/// Unpack `(handle, nargs, nresults)` from `krt_cap_call_r`'s `handle_counts` register.
#[inline]
pub const fn unpack_cap_handle_counts(handle_counts: u64) -> (i32, usize, usize) {
    (
        (handle_counts as u32) as i32,
        ((handle_counts >> 32) & 0xff) as usize,
        ((handle_counts >> 40) & 0xff) as usize,
    )
}

/// Pack `(type_id, op)` into a single 64-bit register argument for `krt_cap_call_r`.
#[inline]
pub const fn pack_cap_tid_op(type_id: u32, op: u32) -> u64 {
    (type_id as u64) | ((op as u64) << 32)
}

/// Unpack `(type_id, op)` from `krt_cap_call_r`'s `tid_op` register.
#[inline]
pub const fn unpack_cap_tid_op(tid_op: u64) -> (u32, u32) {
    (tid_op as u32, (tid_op >> 32) as u32)
}

const MAX_FAST_CAP_ARGS: usize = 3;

#[allow(clippy::too_many_arguments)]
fn emit_cap_call_val(
    b: &mut FunctionBuilder,
    lctx: &LowerCtx,
    handle: Value,
    type_id: u32,
    op: Value,
    args: &[Value],
    param_tys: &[ValType],
    result_tys: &[ValType],
    site: Option<FreezeSite<'_>>,
) -> Result<Vec<Value>, KernelCompileError> {
    let nargs = args.len();
    let nresults = result_tys.len();
    if nargs <= MAX_FAST_CAP_ARGS && nresults <= 1 {
        let a0 = if nargs > 0 {
            widen_to_i64(b, param_tys[0], args[0])
        } else {
            b.ins().iconst(I64, 0)
        };
        let a1 = if nargs > 1 {
            widen_to_i64(b, param_tys[1], args[1])
        } else {
            b.ins().iconst(I64, 0)
        };
        let a2 = if nargs > 2 {
            widen_to_i64(b, param_tys[2], args[2])
        } else {
            b.ins().iconst(I64, 0)
        };
        let handle_u64 = b.ins().uextend(I64, handle);
        let counts_hi = ((nargs as u64) << 32) | ((nresults as u64) << 40);
        let counts_c = b.ins().iconst(I64, counts_hi as i64);
        let handle_counts = b.ins().bor(handle_u64, counts_c);
        let op_u64 = b.ins().uextend(I64, op);
        let op_hi = b.ins().ishl_imm(op_u64, 32);
        let tid_c = b.ins().iconst(I64, i64::from(type_id));
        let tid_op = b.ins().bor(op_hi, tid_c);
        emit_fuel_flush(b, lctx);
        let vm = lctx.vmctx.read(b);
        let inst = b.ins().call(
            lctx.thunks.cap_call_r,
            &[vm, handle_counts, tid_op, a0, a1, a2],
        );
        let ret = b.inst_results(inst)[0];
        emit_check_trap(b, lctx, site);
        emit_fuel_reload(b, lctx);
        if nresults == 1 {
            return Ok(vec![narrow_from_i64(b, result_tys[0], ret)?]);
        }
        return Ok(Vec::new());
    }
    let slot = match lctx.cap_buf.get() {
        Some(s) => s,
        None => {
            let s = b.create_sized_stack_slot(StackSlotData::new(
                StackSlotKind::ExplicitSlot,
                (MAX_CAP_ARGS * 8) as u32,
                3,
            ));
            lctx.cap_buf.set(Some(s));
            s
        }
    };
    for (i, (&pt, &arg)) in param_tys.iter().zip(args.iter()).enumerate() {
        let wide = widen_to_i64(b, pt, arg);
        b.ins().stack_store(wide, slot, (i * 8) as i32);
    }
    emit_fuel_flush(b, lctx);
    let buf_ptr = b.ins().stack_addr(I64, slot, 0);
    let vm = lctx.vmctx.read(b);
    let tid = b.ins().iconst(I32, i64::from(type_id));
    let counts_imm = (nargs as u64) | ((nresults as u64) << 32);
    let counts = b.ins().iconst(I64, counts_imm as i64);
    b.ins().call(
        lctx.thunks.cap_call,
        &[vm, buf_ptr, handle, tid, op, counts],
    );
    emit_check_trap(b, lctx, site);
    emit_fuel_reload(b, lctx);
    let mut res = Vec::with_capacity(nresults);
    for (i, &rt) in result_tys.iter().enumerate() {
        let wide = b.ins().stack_load(I64, slot, (i * 8) as i32);
        res.push(narrow_from_i64(b, rt, wide)?);
    }
    Ok(res)
}

/// Emit a tiny `CallConv::Tail` fallback thunk for a PIC library `CallSym` import bound at domain
/// link time to a retained host capability (`CAP_IMPORT_TYPE_ID`). Runs under the caller's own
/// `LibraryGot` (`vmctx.got`) to read the remapped domain import slot and passes the full
/// fail-closed `Entry::Guest(&guest)` validator check.
#[allow(clippy::too_many_arguments)]
fn lower_pic_cap_thunk(
    param_tys: &[ValType],
    result_tys: &[ValType],
    import_slot_got_off: i32,
    cap_call_ref: FuncRef,
    cap_call_r_ref: FuncRef,
    clif_func: &mut cranelift_codegen::ir::Function,
    fb_ctx: &mut FunctionBuilderContext,
) -> Result<(), KernelCompileError> {
    let sret = uses_sret(result_tys);
    let mut ret_tys: Vec<Type> = Vec::with_capacity(1 + if sret { 0 } else { result_tys.len() });
    ret_tys.push(I64); // threaded fuel_rem
    if !sret {
        for &t in result_tys {
            ret_tys.push(clif_ty(t)?);
        }
    }

    let mut b = FunctionBuilder::new(clif_func, fb_ctx);
    let entry = b.create_block();
    b.append_block_params_for_function_params(entry);
    b.switch_to_block(entry);
    b.seal_block(entry);
    let entry_params: Vec<Value> = b.block_params(entry).to_vec();
    let vmctx = entry_params[0];
    let sret_ptr = sret.then(|| entry_params[1]);
    let fuel_in = entry_params[if sret { 2 } else { 1 }];
    let arg_start = if sret { 3 } else { 2 };
    let args = &entry_params[arg_start..];

    // Software stack-overflow check (required before any `call`; `stack_limit` includes RED_ZONE).
    {
        let limit = b
            .ins()
            .load(I64, MemFlags::trusted(), vmctx, OFF_STACK_LIMIT);
        let sp = b.ins().get_stack_pointer(I64);
        let ov = b.ins().icmp(IntCC::UnsignedLessThan, sp, limit);
        let stack_ov = b.create_block();
        let stack_ok = b.create_block();
        b.ins().brif(ov, stack_ov, &[], stack_ok, &[]);
        b.switch_to_block(stack_ov);
        b.set_cold_block(stack_ov);
        let fp = b.ins().load(I64, MemFlags::trusted(), vmctx, OFF_FUEL);
        b.ins().store(MemFlags::trusted(), fuel_in, fp, 0);
        let tc = b.ins().iconst(I64, Trap::StackOverflow.code());
        b.ins().store(MemFlags::trusted(), tc, vmctx, OFF_TRAP_CODE);
        let mut rets: Vec<Value> = ret_tys.iter().map(|&t| zero_val(&mut b, t)).collect();
        rets[0] = b.ins().iconst(I64, -1);
        b.ins().return_(&rets);
        b.switch_to_block(stack_ok);
        b.seal_block(stack_ov);
        b.seal_block(stack_ok);
    }

    let my_got = b.ins().load(I64, MemFlags::trusted(), vmctx, OFF_GOT);
    let slot64 = b.ins().load(
        I64,
        MemFlags::trusted().with_readonly(),
        my_got,
        import_slot_got_off,
    );

    if param_tys.len() <= MAX_FAST_CAP_ARGS && result_tys.len() <= 1 {
        let nargs = param_tys.len();
        let nresults = result_tys.len();
        let a0 = if nargs > 0 {
            widen_to_i64(&mut b, param_tys[0], args[0])
        } else {
            b.ins().iconst(I64, 0)
        };
        let a1 = if nargs > 1 {
            widen_to_i64(&mut b, param_tys[1], args[1])
        } else {
            b.ins().iconst(I64, 0)
        };
        let a2 = if nargs > 2 {
            widen_to_i64(&mut b, param_tys[2], args[2])
        } else {
            b.ins().iconst(I64, 0)
        };
        let handle_counts = b
            .ins()
            .iconst(I64, pack_cap_handle_counts(0, nargs, nresults) as i64);
        let op_hi = b.ins().ishl_imm(slot64, 32);
        let tid_c = b.ins().iconst(I64, i64::from(CAP_IMPORT_TYPE_ID));
        let tid_op = b.ins().bor(op_hi, tid_c);
        let fp_in = b.ins().load(I64, MemFlags::trusted(), vmctx, OFF_FUEL);
        b.ins().store(MemFlags::trusted(), fuel_in, fp_in, 0);
        let inst = b
            .ins()
            .call(cap_call_r_ref, &[vmctx, handle_counts, tid_op, a0, a1, a2]);
        let ret = b.inst_results(inst)[0];
        let fp_out = b.ins().load(I64, MemFlags::trusted(), vmctx, OFF_FUEL);
        let fuel_out = b.ins().load(I64, MemFlags::trusted(), fp_out, 0);
        let trap = b.ins().load(I64, MemFlags::trusted(), vmctx, OFF_TRAP_CODE);
        let neg1 = b.ins().iconst(I64, -1);
        let fuel_ret = b.ins().select(trap, neg1, fuel_out);
        if nresults == 1 {
            let val = narrow_from_i64(&mut b, result_tys[0], ret)?;
            b.ins().return_(&[fuel_ret, val]);
        } else {
            b.ins().return_(&[fuel_ret]);
        }
        b.finalize();
        return Ok(());
    }

    let op = b.ins().ireduce(I32, slot64);
    let slot = b.create_sized_stack_slot(StackSlotData::new(
        StackSlotKind::ExplicitSlot,
        (MAX_CAP_ARGS * 8) as u32,
        3,
    ));
    for (i, (&pt, &arg)) in param_tys.iter().zip(args.iter()).enumerate() {
        let wide = widen_to_i64(&mut b, pt, arg);
        b.ins().stack_store(wide, slot, (i * 8) as i32);
    }
    let fp_in = b.ins().load(I64, MemFlags::trusted(), vmctx, OFF_FUEL);
    b.ins().store(MemFlags::trusted(), fuel_in, fp_in, 0);
    let buf_ptr = b.ins().stack_addr(I64, slot, 0);
    let zero = b.ins().iconst(I32, 0);
    let tid = b.ins().iconst(I32, i64::from(CAP_IMPORT_TYPE_ID));
    let counts_imm = (param_tys.len() as u64) | ((result_tys.len() as u64) << 32);
    let counts = b.ins().iconst(I64, counts_imm as i64);
    b.ins()
        .call(cap_call_ref, &[vmctx, buf_ptr, zero, tid, op, counts]);
    let fp_out = b.ins().load(I64, MemFlags::trusted(), vmctx, OFF_FUEL);
    let fuel_out = b.ins().load(I64, MemFlags::trusted(), fp_out, 0);
    let trap = b.ins().load(I64, MemFlags::trusted(), vmctx, OFF_TRAP_CODE);
    let neg1 = b.ins().iconst(I64, -1);
    let fuel_ret = b.ins().select(trap, neg1, fuel_out);

    if let Some(ptr) = sret_ptr {
        for (i, &rt) in result_tys.iter().enumerate() {
            let wide = b.ins().stack_load(I64, slot, (i * 8) as i32);
            let val = narrow_from_i64(&mut b, rt, wide)?;
            let enc = encode_slot_val(&mut b, rt, val);
            b.ins().store(MemFlags::trusted(), enc, ptr, (i * 8) as i32);
        }
        b.ins().return_(&[fuel_ret]);
    } else {
        let mut res = Vec::with_capacity(1 + result_tys.len());
        res.push(fuel_ret);
        for (i, &rt) in result_tys.iter().enumerate() {
            let wide = b.ins().stack_load(I64, slot, (i * 8) as i32);
            res.push(narrow_from_i64(&mut b, rt, wide)?);
        }
        b.ins().return_(&res);
    }
    b.finalize();
    Ok(())
}

fn widen_to_i64(b: &mut FunctionBuilder, ty: ValType, val: Value) -> Value {
    match ty {
        ValType::I32 | ValType::Cap => b.ins().uextend(I64, val),
        ValType::I64 | ValType::Ref => val,
        ValType::F32 => {
            let bits = b.ins().bitcast(I32, MemFlags::new(), val);
            b.ins().uextend(I64, bits)
        }
        ValType::F64 => b.ins().bitcast(I64, MemFlags::new(), val),
        ValType::V128 => val,
    }
}

fn narrow_from_i64(
    b: &mut FunctionBuilder,
    ty: ValType,
    wide: Value,
) -> Result<Value, KernelCompileError> {
    Ok(match ty {
        ValType::I32 | ValType::Cap => b.ins().ireduce(I32, wide),
        ValType::I64 | ValType::Ref => wide,
        ValType::F32 => {
            let lo = b.ins().ireduce(I32, wide);
            b.ins().bitcast(F32, MemFlags::new(), lo)
        }
        ValType::F64 => b.ins().bitcast(F64, MemFlags::new(), wide),
        ValType::V128 => return Err(KernelCompileError::Unsupported("v128")),
    })
}

/// D76 lazy direct-call resolver (`#3411`, `#3458`):
/// - Base modules (`got_var == None`): reads `own_records[func].code_ptr` via static `fn_table`
///   slot offset (`TableReach::Fixed` -> `Fact::Record(Some(sig))` -> `Fact::FnPtr(sig)` in
///   `validate::x86`), invoking cold `krt_lazy_compile(vmctx, func)` only when `code_ptr == 0`.
/// - Stage 4 PIC libraries (`got_var == Some`): computes `slot = got.ref_func_base + func` and
///   delegates to [`emit_indirect_resolve`], reusing the exact validated dynamic-table + lazy-null
///   path with zero validator changes (INVARIANTS #1, #2, #15).
fn emit_lazy_direct_resolve(
    b: &mut FunctionBuilder,
    lctx: &LowerCtx,
    func: u32,
    params: &[ValType],
    results: &[ValType],
) -> Result<(Value, SigRef), KernelCompileError> {
    let ro = MemFlags::trusted().with_readonly();
    if let Some(gv) = lctx.got_var {
        let got = gv.read(b);
        let base = b
            .ins()
            .load(I64, ro, got, temen_ir::PicLayout::OFF_REF_FUNC_BASE);
        let base32 = b.ins().ireduce(I32, base);
        let slot32 = if func == 0 {
            base32
        } else {
            b.ins().iadd_imm(base32, i64::from(func))
        };
        let ft = FuncType {
            params: params.to_vec(),
            results: results.to_vec(),
        };
        let (code_ptr, _, sig_ref) = emit_indirect_resolve(b, lctx, slot32, &ft)?;
        return Ok((code_ptr, sig_ref));
    }
    let vm = lctx.vmctx.read(b);
    let tbl = b.ins().load(I64, ro, vm, OFF_FN_TABLE);
    let disp = i32::try_from(u64::from(func) * 8)
        .map_err(|_| KernelCompileError::Unsupported("lazy fn_table offset > i32::MAX"))?;
    let rec_ptr = b.ins().load(I64, ro, tbl, disp);
    let code0 = b.ins().load(I64, MemFlags::trusted(), rec_ptr, 8);
    let is_null = b.ins().icmp_imm(IntCC::Equal, code0, 0);
    let compile_blk = b.create_block();
    let ready_blk = b.create_block();
    b.set_cold_block(compile_blk);
    b.append_block_param(ready_blk, I64);
    b.ins().brif(
        is_null,
        compile_blk,
        &[],
        ready_blk,
        &[BlockArg::Value(code0)],
    );

    b.switch_to_block(compile_blk);
    emit_fuel_flush(b, lctx);
    let fidx = b.ins().iconst(I32, i64::from(func));
    b.ins().call(lctx.thunks.lazy_compile, &[vm, fidx]);
    emit_check_trap_cold(b, lctx, None);
    // Reload `tbl -> rec_ptr` fresh on the cold path so `rec_ptr` dies before the call and never
    // adds callee-saved register pressure to the hot path.
    let tbl2 = b.ins().load(I64, ro, vm, OFF_FN_TABLE);
    let rec2 = b.ins().load(I64, ro, tbl2, disp);
    let code1 = b.ins().load(I64, MemFlags::trusted(), rec2, 8);
    b.ins().jump(ready_blk, &[BlockArg::Value(code1)]);

    b.switch_to_block(ready_blk);
    let code_ptr = b.block_params(ready_blk)[0];
    let sig = kernel_sig(params, results)?;
    let sig_ref = b.import_signature(sig);
    Ok((code_ptr, sig_ref))
}

fn emit_indirect_resolve(
    b: &mut FunctionBuilder,
    lctx: &LowerCtx,
    idx: Value,
    ft: &FuncType,
) -> Result<(Value, Option<Value>, SigRef), KernelCompileError> {
    let ro = MemFlags::trusted().with_readonly();
    let vm = lctx.vmctx.read(b);
    let tbl = b.ins().load(I64, ro, vm, OFF_FN_TABLE);
    let mask = b.ins().load(I64, ro, vm, OFF_FN_TABLE_MASK);
    let idx64 = b.ins().uextend(I64, idx);
    let slot = b.ins().band(idx64, mask);
    // `#2680` + Stage 4 `#3192`: each slot holds an `AtomicPtr<KernelFnRecord>` (8 bytes). One
    // load gives an immutable record pointer so `type_id` (+0), `code_ptr` (+8), and `got` (+16)
    // always agree under concurrent `Jit.install` / `Jit.uninstall`.
    let byte_off = b.ins().imul_imm(slot, 8);
    let slot_ptr = b.ins().iadd(tbl, byte_off);
    let rec_ptr = b.ins().load(I64, MemFlags::trusted(), slot_ptr, 0);
    let got_tid = b.ins().load(I64, ro, rec_ptr, 0);
    let want_tid = b.ins().iconst(I64, TypeId::of_func_type(ft).0 as i64);
    let ok = b.ins().icmp(IntCC::Equal, got_tid, want_tid);
    let good_blk = b.create_block();
    let bad_blk = b.create_block();
    b.ins().brif(ok, good_blk, &[], bad_blk, &[]);

    b.switch_to_block(bad_blk);
    b.set_cold_block(bad_blk);
    let tc = b.ins().iconst(I64, Trap::IndirectCallType.code());
    emit_jump_trap(b, lctx, tc);

    b.switch_to_block(good_blk);
    let code_ptr = b.ins().load(I64, MemFlags::trusted(), rec_ptr, 8);
    // `#3463`: §22 guest-JIT units (`unit_id != 0`, compiled eagerly) and Stage 4 PIC libraries
    // share the domain's `KernelFnTable` with lazily compiled base modules / peer PIC libraries,
    // so `call.dyn` / `return_call.dyn` can target a slot whose `code_ptr` is still null.
    let code_ptr = if lctx.lazy || lctx.unit_id != 0 || lctx.pic.is_some() {
        let is_null = b.ins().icmp_imm(IntCC::Equal, code_ptr, 0);
        let compile_blk = b.create_block();
        let ready_blk = b.create_block();
        b.set_cold_block(compile_blk);
        b.append_block_param(ready_blk, I64);
        b.ins().brif(
            is_null,
            compile_blk,
            &[],
            ready_blk,
            &[BlockArg::Value(code_ptr)],
        );

        b.switch_to_block(compile_blk);
        emit_fuel_flush(b, lctx);
        let slot32 = b.ins().ireduce(I32, slot);
        b.ins().call(lctx.thunks.lazy_compile, &[vm, slot32]);
        emit_check_trap_cold(b, lctx, None);
        let reloaded = b.ins().load(I64, MemFlags::trusted(), rec_ptr, 8);
        b.ins().jump(ready_blk, &[BlockArg::Value(reloaded)]);

        b.switch_to_block(ready_blk);
        b.block_params(ready_blk)[0]
    } else {
        code_ptr
    };
    let rec_got = lctx
        .has_pic_callees
        .then(|| b.ins().load(I64, ro, rec_ptr, 16));
    let sig = kernel_sig(&ft.params, &ft.results)?;
    let sig_ref = b.import_signature(sig);
    Ok((code_ptr, rec_got, sig_ref))
}

#[allow(clippy::too_many_arguments)]
fn lower_term(
    b: &mut FunctionBuilder,
    lctx: &LowerCtx,
    cur_blk: u32,
    term: &Terminator,
    vals: &[Value],
    block_vals: &BlockVals,
    clif_blocks: &[Option<ClifBlock>],
    block_val_starts: &[u32],
    param_alias: &[Option<ValIdx>],
) -> Result<(), KernelCompileError> {
    let v = |idx: ValIdx| vals[idx as usize];
    let cb = |idx: u32| clif_blocks[idx as usize].expect("branch target reachable");
    let edge_args = |target: u32, args: &[ValIdx]| -> Vec<BlockArg> {
        let base = block_val_starts[target as usize] as usize;
        args.iter()
            .enumerate()
            .filter(|&(k, _)| param_alias[base + k].is_none())
            .map(|(_, &a)| BlockArg::Value(v(a)))
            .collect()
    };
    match term {
        Terminator::Br { target, args } => {
            let args = lctx.f.vals(*args);
            let ea = edge_args(*target, args);
            if *target <= cur_blk {
                emit_safepoint_jump(
                    b,
                    lctx,
                    Some(FreezeSite::BackEdge {
                        target: *target,
                        edge_args: args,
                        vals,
                        block_vals,
                    }),
                    cb(*target),
                    &ea,
                );
            } else {
                b.ins().jump(cb(*target), &ea);
            }
        }
        Terminator::BrIf {
            cond,
            then_blk,
            then_args,
            else_blk,
            else_args,
        } => {
            let then_args = lctx.f.vals(*then_args);
            let else_args = lctx.f.vals(*else_args);
            let then_back = *then_blk <= cur_blk;
            let else_back = *else_blk <= cur_blk;
            let then_ea = edge_args(*then_blk, then_args);
            let else_ea = edge_args(*else_blk, else_args);
            if !then_back && !else_back {
                b.ins()
                    .brif(v(*cond), cb(*then_blk), &then_ea, cb(*else_blk), &else_ea);
            } else {
                let t_tramp = then_back.then(|| b.create_block());
                let e_tramp = else_back.then(|| b.create_block());
                let (t_dst, t_args): (ClifBlock, &[BlockArg]) = match t_tramp {
                    Some(tb) => (tb, &[]),
                    None => (cb(*then_blk), &then_ea),
                };
                let (e_dst, e_args): (ClifBlock, &[BlockArg]) = match e_tramp {
                    Some(eb) => (eb, &[]),
                    None => (cb(*else_blk), &else_ea),
                };
                b.ins().brif(v(*cond), t_dst, t_args, e_dst, e_args);

                if let Some(tb) = t_tramp {
                    b.switch_to_block(tb);
                    emit_safepoint_jump(
                        b,
                        lctx,
                        Some(FreezeSite::BackEdge {
                            target: *then_blk,
                            edge_args: then_args,
                            vals,
                            block_vals,
                        }),
                        cb(*then_blk),
                        &then_ea,
                    );
                }
                if let Some(eb) = e_tramp {
                    b.switch_to_block(eb);
                    emit_safepoint_jump(
                        b,
                        lctx,
                        Some(FreezeSite::BackEdge {
                            target: *else_blk,
                            edge_args: else_args,
                            vals,
                            block_vals,
                        }),
                        cb(*else_blk),
                        &else_ea,
                    );
                }
            }
        }
        Terminator::BrTable {
            idx,
            targets,
            default,
        } => {
            let target_edges = lctx.f.edges(*targets);
            let def_vals = lctx.f.vals(default.1);
            let emit_edge = |b: &mut FunctionBuilder, t_blk: u32, t_args: temen_ir::ValSpan| {
                let arg_vals = lctx.f.vals(t_args);
                let ea = edge_args(t_blk, arg_vals);
                if t_blk <= cur_blk {
                    emit_safepoint_jump(
                        b,
                        lctx,
                        Some(FreezeSite::BackEdge {
                            target: t_blk,
                            edge_args: arg_vals,
                            vals,
                            block_vals,
                        }),
                        cb(t_blk),
                        &ea,
                    );
                } else {
                    b.ins().jump(cb(t_blk), &ea);
                }
            };
            // Tables with <= 2 distinct non-default indices lower to direct `icmp_imm` + `brif`
            // branches instead of an indirect jump table, avoiding BTB mispredictions and rodata
            // table loads on 2-way switches (e.g. `match peek() { b'+' => .., b'-' => .., _ => .. }`)
            // while keeping 3+ arm tables on Cranelift's jump-table lowering (#3578).
            let mut non_default: [(usize, u32, temen_ir::ValSpan); 2] =
                [(0, 0, temen_ir::ValSpan { start: 0, len: 0 }); 2];
            let mut non_default_len = 0usize;
            let mut small = target_edges.len() <= (i32::MAX as usize);
            if small {
                for (i, &(t_blk, t_args)) in target_edges.iter().enumerate() {
                    if t_blk != default.0 || lctx.f.vals(t_args) != def_vals {
                        if non_default_len < non_default.len() {
                            non_default[non_default_len] = (i, t_blk, t_args);
                            non_default_len += 1;
                        } else {
                            small = false;
                            break;
                        }
                    }
                }
            }
            if small {
                if non_default_len == 0 {
                    emit_edge(b, default.0, default.1);
                } else {
                    let idx_v = v(*idx);
                    let mut tramps = Vec::with_capacity(non_default_len);
                    for &(arm_idx, t_blk, t_args) in &non_default[..non_default_len] {
                        let eq = b.ins().icmp_imm(IntCC::Equal, idx_v, arm_idx as i64);
                        let next_b = b.create_block();
                        if t_blk <= cur_blk {
                            let hit_b = b.create_block();
                            b.ins().brif(eq, hit_b, &[], next_b, &[]);
                            tramps.push((hit_b, t_blk, t_args));
                        } else {
                            let ea = edge_args(t_blk, lctx.f.vals(t_args));
                            b.ins().brif(eq, cb(t_blk), &ea, next_b, &[]);
                        }
                        b.switch_to_block(next_b);
                    }
                    emit_edge(b, default.0, default.1);
                    for (hit_b, t_blk, t_args) in tramps {
                        b.switch_to_block(hit_b);
                        emit_edge(b, t_blk, t_args);
                    }
                }
            } else {
                let mut tramps = Vec::with_capacity(target_edges.len());
                for &(t_blk, t_args) in target_edges {
                    let tb = b.create_block();
                    tramps.push((tb, t_blk, t_args));
                }
                let def_b = b.create_block();
                let def_call = b.func.dfg.block_call(def_b, &[]);
                let entries: Vec<_> = tramps
                    .iter()
                    .map(|&(tb, _, _)| b.func.dfg.block_call(tb, &[]))
                    .collect();
                let jt = JumpTableData::new(def_call, &entries);
                let jt_ref = b.create_jump_table(jt);
                b.ins().br_table(v(*idx), jt_ref);

                for (tb, t_blk, t_args) in tramps {
                    b.switch_to_block(tb);
                    emit_edge(b, t_blk, t_args);
                }
                b.switch_to_block(def_b);
                emit_edge(b, default.0, default.1);
            }
        }
        Terminator::Return(rvals) => {
            let rvals = lctx.f.vals(*rvals);
            emit_setjmp_leave(b, lctx);
            let fuel = b.use_var(lctx.fuel_rem);
            if let Some(sv) = lctx.sret {
                let ptr = sv.read(b);
                for (i, (&rt, &a)) in lctx.results.iter().zip(rvals.iter()).enumerate() {
                    let wide = encode_slot_val(b, rt, v(a));
                    b.ins()
                        .store(MemFlags::trusted(), wide, ptr, (i * 8) as i32);
                }
                b.ins().return_(&[fuel]);
            } else {
                let mut rv = Vec::with_capacity(1 + rvals.len());
                rv.push(fuel);
                for &a in rvals {
                    rv.push(v(a));
                }
                b.ins().return_(&rv);
            }
        }
        Terminator::ReturnCall { func, args } => {
            let args = lctx.f.vals(*args);
            let lazy_target = if lctx.lazy && *func != lctx.func_idx {
                let callee = &lctx.m.funcs[*func as usize];
                Some(emit_lazy_direct_resolve(
                    b,
                    lctx,
                    *func,
                    &callee.params,
                    &callee.results,
                )?)
            } else {
                None
            };
            emit_setjmp_leave(b, lctx);
            let vm = lctx.vmctx.read(b);
            let fuel = b.use_var(lctx.fuel_rem);
            let mut call_args =
                Vec::with_capacity(2 + usize::from(lctx.sret.is_some()) + args.len());
            call_args.push(vm);
            if let Some(sv) = lctx.sret {
                call_args.push(sv.read(b));
            }
            call_args.push(fuel);
            for &a in args {
                call_args.push(v(a));
            }
            if let Some((code_ptr, sig_ref)) = lazy_target {
                b.ins().return_call_indirect(sig_ref, code_ptr, &call_args);
            } else {
                b.ins().return_call(lctx.local_funcs[func], &call_args);
            }
        }
        Terminator::ReturnCallIndirect { ty, idx, args } => {
            let args = lctx.f.vals(*args);
            let ft = func_sig(lctx.m, *ty)?;
            let (code_ptr, rec_got, sig_ref) = emit_indirect_resolve(b, lctx, v(*idx), ft)?;
            emit_setjmp_leave(b, lctx);
            let vm = lctx.vmctx.read(b);
            let fuel = b.use_var(lctx.fuel_rem);
            let mut call_args =
                Vec::with_capacity(2 + usize::from(lctx.sret.is_some()) + args.len());
            call_args.push(vm);
            if let Some(sv) = lctx.sret {
                call_args.push(sv.read(b));
            }
            call_args.push(fuel);
            for &a in args {
                call_args.push(v(a));
            }
            if let Some(rec_got) = rec_got {
                // Same-library tail calls keep O(1) stack via hardware `return_call_indirect`;
                // cross-library tail calls swap & restore `vmctx.got` so intra-library callers never
                // observe a clobbered `vmctx.got`.
                let same_got = match lctx.got_var {
                    Some(gv) => {
                        let sg = gv.read(b);
                        b.ins().icmp(IntCC::Equal, rec_got, sg)
                    }
                    None => b.ins().icmp_imm(IntCC::Equal, rec_got, 0),
                };
                let tail_blk = b.create_block();
                let cross_blk = b.create_block();
                b.set_cold_block(cross_blk);
                b.ins().brif(same_got, tail_blk, &[], cross_blk, &[]);
                b.switch_to_block(tail_blk);
                b.ins().return_call_indirect(sig_ref, code_ptr, &call_args);
                b.switch_to_block(cross_blk);
                let saved_got = match lctx.got_var {
                    Some(gv) => gv.read(b),
                    None => b.ins().load(I64, MemFlags::trusted(), vm, OFF_GOT),
                };
                b.ins().store(MemFlags::trusted(), rec_got, vm, OFF_GOT);
                let call = b.ins().call_indirect(sig_ref, code_ptr, &call_args);
                b.ins().store(MemFlags::trusted(), saved_got, vm, OFF_GOT);
                let rv: Vec<Value> = b.inst_results(call).to_vec();
                b.ins().return_(&rv);
            } else {
                b.ins().return_call_indirect(sig_ref, code_ptr, &call_args);
            }
        }
        Terminator::LongJmp { buf, val } => {
            #[cfg(not(setjmp_rt))]
            {
                let _ = (buf, val);
                return Err(KernelCompileError::Unsupported("setjmp"));
            }
            #[cfg(setjmp_rt)]
            {
                emit_fuel_flush(b, lctx);
                let vm = lctx.vmctx.read(b);
                let fp = b.use_var(lctx.fp_var.expect("fp_var set when uses_setjmp"));
                b.ins()
                    .call(lctx.thunks.longjmp, &[vm, fp, v(*buf), v(*val)]);
                emit_check_trap(b, lctx, None);
                let tc = b.ins().iconst(I64, Trap::Unreachable.code());
                emit_jump_trap(b, lctx, tc);
            }
        }
        Terminator::Unreachable => {
            let tc = b.ins().iconst(I64, Trap::Unreachable.code());
            emit_jump_trap(b, lctx, tc);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Instant;

    struct StubBridge;

    impl KernelBridge for StubBridge {
        fn on_poll(
            &self,
            _flags: u64,
            _upcall_depth: u32,
            _fuel: &mut FuelCell,
        ) -> Result<PollOutcome, Trap> {
            Ok(PollOutcome::Continue)
        }
        fn on_fuel_refill(&self, _fuel: &mut FuelCell) -> Result<(), Trap> {
            Err(Trap::OutOfFuel)
        }
        fn futex_wait(
            &self,
            _addr: u64,
            _expected: i64,
            _width64: bool,
            _timeout_ns: i64,
            _fuel: &mut FuelCell,
        ) -> Result<i32, BridgeErr> {
            Err(Trap::MemoryFault.into())
        }
        fn futex_notify(&self, _addr: u64, _count: u32) -> Result<i32, Trap> {
            Err(Trap::MemoryFault)
        }
        fn thread_spawn(
            &self,
            _unit_id: u32,
            _func_idx: u32,
            _arg0: i64,
            _arg1: i64,
            _fuel: &mut FuelCell,
        ) -> Result<i32, Trap> {
            Err(Trap::ThreadFault)
        }
        fn thread_join(&self, _handle: i32, _fuel: &mut FuelCell) -> Result<(i64, i64), BridgeErr> {
            Err(Trap::ThreadFault.into())
        }
        fn fiber_new(&self, _func_idx: u32, _arg0: i64) -> Result<i64, Trap> {
            Err(Trap::FiberFault)
        }
        fn fiber_resume(
            &self,
            _handle: i64,
            _val: i64,
            _block: bool,
            _fuel: &mut FuelCell,
            _carrier_tls: &mut i64,
        ) -> Result<(i32, i64), BridgeErr> {
            Err(Trap::FiberFault.into())
        }
        fn fiber_suspend(&self, _val: i64) -> Result<i64, BridgeErr> {
            Err(Trap::FiberFault.into())
        }
        fn cap_call(
            &self,
            _handle: i32,
            _type_id: u32,
            _op: u32,
            _args: &[i64],
            _results: &mut [i64],
            _upcall_depth: u32,
            _fuel: &mut FuelCell,
            _carrier_tls: &mut i64,
        ) -> Result<BridgeCapOutcome, Trap> {
            Err(Trap::CapFault)
        }
    }

    fn run_smoke(src: &str, args: &[i64], mode: BoundMode) -> Result<Vec<i64>, Trap> {
        let m = temen_text::parse_module(src).expect("parse");
        temen_verify::verify_module(&m).expect("verify");
        let compiled = compile_kernel_module(&m, mode).expect("compile");
        let mem = match compiled.memory_size_log2 {
            Some(log2) => KernelMemory::try_new(log2, &compiled.initial_data).expect("mem"),
            None => KernelMemory::empty(),
        };
        let poll = AtomicU64::new(0);
        let mut fuel = FuelCell::unlimited();
        let mut tls = 0i64;
        compiled.run_entry(
            0,
            args,
            &mem,
            &poll,
            &mut fuel,
            &mut tls,
            Arc::new(StubBridge),
        )
    }

    #[test]
    fn smoke_both_bound_modes_and_traps() {
        let fib_src = r#"
memory 16
func (i64) -> (i64) {
block 0 (vn: i64) {
  vz = i64.const 0
  vo = i64.const 1
  br 1 (vz, vo, vz)
}
block 1 (va: i64, vb: i64, vi: i64) {
  vlt = i64.lt_s vi vn
  br_if vlt 2 () 3 ()
}
block 2 in 1 () {
  vnext = i64.add va vb
  vone = i64.const 1
  vi1 = i64.add vi vone
  br 1 (vb, vnext, vi1)
}
block 3 in 1 () {
  vp = i64.const 16448
  i64.store vp va
  vr = i64.load vp
  return vr
}
}
"#;
        let oob_src = r#"
memory 8
func (i64) -> (i64) {
block 0 (vp: i64) {
  vr = i64.load vp
  return vr
}
}
"#;
        for mode in [BoundMode::BakedImmediate, BoundMode::DynamicVmCtx] {
            assert_eq!(run_smoke(fib_src, &[10], mode), Ok(vec![55]));
            // Tiny 256-byte window: offset 248 is in-bounds, offset 256 must fault MemoryFault!
            assert_eq!(run_smoke(oob_src, &[248], mode), Ok(vec![0]));
            assert_eq!(run_smoke(oob_src, &[256], mode), Err(Trap::MemoryFault));
        }
    }

    /// Stage 1d (`#3197`, red-team refinement #4): measure `BoundMode::DynamicVmCtx` vs
    /// `BoundMode::BakedImmediate` across 3 memory-intensive kernels:
    /// 1. `sum_i64`: tight sequential load loop (tests LICM hoisting of `mem_reserved`).
    /// 2. `saxpy_f64`: 2 loads + 1 FMA + 1 store per iteration (tests register pressure).
    /// 3. `ptr_chase_calls`: dependent load inside a non-inlined leaf call per iteration
    ///    (tests function-prologue cost of loading `mem_reserved` + `umax(mem_reserved, page)`).
    #[test]
    #[ignore = "benchmark: run explicitly with --release -- --ignored --nocapture"]
    fn bench_bound_mode_baked_vs_dynamic() {
        // 1 MiB window (size_log2 = 20); usable data starts at 16384 (above NULL guard).
        let sum_src = r#"
memory 20
func (i64, i64) -> (i64) {
block 0 (vbase: i64, vn: i64) {
  vz = i64.const 0
  br 1 (vz, vz)
}
block 1 (vi: i64, vacc: i64) {
  vlt = i64.lt_s vi vn
  br_if vlt 2 () 3 ()
}
block 2 in 1 () {
  v3 = i64.const 3
  voff = i64.shl vi v3
  vptr = i64.add vbase voff
  vx = i64.load vptr
  vacc1 = i64.add vacc vx
  v1 = i64.const 1
  vi1 = i64.add vi v1
  br 1 (vi1, vacc1)
}
block 3 in 1 () {
  return vacc
}
}
"#;

        let saxpy_src = r#"
memory 20
func (i64, i64, i64, f64) -> (f64) {
block 0 (vxbase: i64, vybase: i64, vn: i64, va: f64) {
  vz = i64.const 0
  vfz = f64.const 0.0
  br 1 (vz, vfz)
}
block 1 (vi: i64, vsum: f64) {
  vlt = i64.lt_s vi vn
  br_if vlt 2 () 3 ()
}
block 2 in 1 () {
  v3 = i64.const 3
  voff = i64.shl vi v3
  vpx = i64.add vxbase voff
  vpy = i64.add vybase voff
  vx = f64.load vpx
  vy = f64.load vpy
  vnw = f64.fma va vx vy
  f64.store vpy vnw
  vsum1 = f64.add vsum vnw
  v1 = i64.const 1
  vi1 = i64.add vi v1
  br 1 (vi1, vsum1)
}
block 3 in 1 () {
  return vsum
}
}
"#;

        let ptr_chase_src = r#"
memory 20
func (i64, i64) -> (i64) {
block 0 (vcur: i64, vn: i64) {
  vz = i64.const 0
  br 1 (vz, vcur)
}
block 1 (vi: i64, vcur: i64) {
  vlt = i64.lt_s vi vn
  br_if vlt 2 () 3 ()
}
block 2 in 1 () {
  vnxt = call 1 (vcur)
  v1 = i64.const 1
  vi1 = i64.add vi v1
  br 1 (vi1, vnxt)
}
block 3 in 1 () {
  return vcur
}
}
func (i64) -> (i64) {
block 0 (vp: i64) {
  vr = i64.load vp
  return vr
}
}
"#;

        let bench_one = |name: &str,
                         src: &str,
                         init: &dyn Fn(&mut [u8]),
                         args: &[i64],
                         runs: usize| {
            let m = temen_text::parse_module(src).expect("parse");
            temen_verify::verify_module(&m).expect("verify");

            let measure = |mode: BoundMode| -> (Vec<u64>, Vec<i64>) {
                let compiled = compile_kernel_module(&m, mode).expect("compile");
                let mem = KernelMemory::try_new(20, &[]).expect("mem");
                // SAFETY: exclusive setup before running guest code.
                unsafe {
                    let s = core::slice::from_raw_parts_mut(mem.base(), mem.mapped() as usize);
                    init(s);
                }
                let poll = AtomicU64::new(0);
                let mut fuel = FuelCell::unlimited();
                let mut tls = 0i64;
                let bridge: Arc<dyn KernelBridge> = Arc::new(StubBridge);
                // Warmup
                let mut last = compiled
                    .run_entry(
                        0,
                        args,
                        &mem,
                        &poll,
                        &mut fuel,
                        &mut tls,
                        Arc::clone(&bridge),
                    )
                    .expect("warmup");
                let mut samples = Vec::with_capacity(runs);
                for _ in 0..runs {
                    let t0 = Instant::now();
                    last = compiled
                        .run_entry(
                            0,
                            args,
                            &mem,
                            &poll,
                            &mut fuel,
                            &mut tls,
                            Arc::clone(&bridge),
                        )
                        .expect("run");
                    samples.push(t0.elapsed().as_nanos() as u64);
                }
                samples.sort_unstable();
                (samples, last)
            };

            let (b_samples, b_res) = measure(BoundMode::BakedImmediate);
            let (d_samples, d_res) = measure(BoundMode::DynamicVmCtx);
            assert_eq!(
                b_res, d_res,
                "{name}: BakedImmediate vs DynamicVmCtx result mismatch"
            );
            let b_med = b_samples[b_samples.len() / 2];
            let d_med = d_samples[d_samples.len() / 2];
            let ratio = d_med as f64 / b_med as f64;
            let delta_pct = (ratio - 1.0) * 100.0;
            println!(
                "{name:<18} | BakedImmediate median: {b_med:>9} ns | DynamicVmCtx median: {d_med:>9} ns | ratio: {ratio:.4}x ({delta_pct:+.2}%)"
            );
        };

        let base = 16384i64;
        let n_sum = 65_536i64;
        bench_one(
            "sum_i64 (64K)",
            sum_src,
            &|buf| {
                for i in 0..65_536usize {
                    let off = 16384 + i * 8;
                    buf[off..off + 8].copy_from_slice(&((i as i64 * 3 + 1).to_le_bytes()));
                }
            },
            &[base, n_sum],
            41,
        );

        let x_base = 16384i64;
        let y_base = 16384i64 + 32_768 * 8;
        let a_bits = 1.0001f64.to_bits() as i64;
        bench_one(
            "saxpy_f64 (32K)",
            saxpy_src,
            &|buf| {
                for i in 0..32_768usize {
                    let xo = 16384 + i * 8;
                    let yo = 16384 + 32_768 * 8 + i * 8;
                    buf[xo..xo + 8].copy_from_slice(&((i as f64 * 0.25).to_le_bytes()));
                    buf[yo..yo + 8].copy_from_slice(&((i as f64 * 0.5).to_le_bytes()));
                }
            },
            &[x_base, y_base, 32_768, a_bits],
            41,
        );

        // Pointer chase through a pseudo-random permutation of 16384 slots (100K steps).
        bench_one(
            "ptr_chase (100K)",
            ptr_chase_src,
            &|buf| {
                let slots = 16_384usize;
                for i in 0..slots {
                    let next = (i * 4099 + 1) % slots;
                    let off = 16384 + i * 8;
                    let target = (16384 + next * 8) as i64;
                    buf[off..off + 8].copy_from_slice(&target.to_le_bytes());
                }
            },
            &[base, 100_000],
            41,
        );
    }

    #[test]
    fn demand_paged_module_validates_and_compiles() {
        let src = "
memory 17
func 0 (i64) -> (i64) {
block 0 (va: i64) {
  vb = i32.load8_u va
  vw = i64.extend_i32_u vb
  return vw
  }
}
func 1 (i64) -> (i64) {
block 0 (v0: i64) {
  va = i64.const 20000
  vb = i32.load8_u va
  vw = i64.extend_i32_u vb
  return vw
  }
}
";
        let m = temen_text::parse_module(src).expect("parse");
        temen_verify::verify_module(&m).expect("verify");
        let compiled = compile_kernel_module_opts(&m, BoundMode::DynamicVmCtx, true)
            .expect("demand-paged DynamicVmCtx compile must pass validator");
        assert!(compiled.demand_paged);
    }

    #[cfg(unix)]
    #[test]
    fn code_dir_replays_validated_kernel_module() {
        let src = "
memory 17
func 0 (i64) -> (i64) {
block 0 (vx: i64) {
  vr = call 1 (vx)
  return vr
  }
}
func 1 (i64) -> (i64) {
block 0 (va: i64) {
  vp = i64.const 16384
  i64.store vp va
  vl = i64.load vp
  v1 = i64.const 10
  vr = i64.add vl v1
  return vr
  }
}
";
        let m = temen_text::parse_module(src).expect("parse");
        temen_verify::verify_module(&m).expect("verify");
        let dir_path = std::env::temp_dir().join(format!(
            "temen-kernel-codedir-{}-{}",
            std::process::id(),
            crate::module_compiles()
        ));
        let _ = std::fs::remove_dir_all(&dir_path);
        let dir = crate::CodeDir::open(&dir_path).expect("open code dir");

        let (m1, replayed1) = compile_kernel_unit_inner(
            &m,
            BoundMode::DynamicVmCtx,
            0,
            None,
            false,
            Some(&dir),
            None,
            None,
            true,
            None,
            false,
            None,
        )
        .expect("first compile");
        assert!(!replayed1, "first compile must populate CodeDir");

        let (m2, replayed2) = compile_kernel_unit_inner(
            &m,
            BoundMode::DynamicVmCtx,
            0,
            None,
            false,
            Some(&dir),
            None,
            None,
            true,
            None,
            false,
            None,
        )
        .expect("second compile (replay)");
        assert!(
            replayed2,
            "second compile must replay validated bytes from CodeDir"
        );

        let mem1 = KernelMemory::try_new(17, &[]).expect("mem1");
        let mem2 = KernelMemory::try_new(17, &[]).expect("mem2");
        let poll = AtomicU64::new(0);
        let mut fuel1 = FuelCell::metered(100_000);
        let mut fuel2 = FuelCell::metered(100_000);
        let mut tls1 = 0i64;
        let mut tls2 = 0i64;
        let bridge: Arc<dyn KernelBridge> = Arc::new(StubBridge);
        let out1 = m1
            .run_entry(
                0,
                &[32],
                &mem1,
                &poll,
                &mut fuel1,
                &mut tls1,
                Arc::clone(&bridge),
            )
            .expect("run1");
        let out2 = m2
            .run_entry(0, &[32], &mem2, &poll, &mut fuel2, &mut tls2, bridge)
            .expect("run2");
        assert_eq!(out1, vec![42]);
        assert_eq!(out2, vec![42]);

        let _ = std::fs::remove_dir_all(&dir_path);
    }

    #[cfg(unix)]
    #[test]
    fn parallel_compile_and_code_dir_replay_match_on_large_module() {
        const N: usize = 64;
        let mut src = String::from("memory 17\n");
        for i in 0..N {
            if i + 1 == N {
                src.push_str(&format!(
                    "func {i} (i64) -> (i64) {{\nblock 0 (vx: i64) {{\n  vc = i64.const 1\n  vr = i64.add vx vc\n  return vr\n}}\n}}\n"
                ));
            } else if i % 2 == 0 {
                src.push_str(&format!(
                    "func {i} (i64) -> (i64) {{\nblock 0 (vx: i64) {{\n  vc = i64.const 1\n  vn = i64.add vx vc\n  vr = call {} (vn)\n  return vr\n}}\n}}\n",
                    i + 1
                ));
            } else {
                src.push_str(&format!(
                    "func {i} (i64) -> (i64) {{\nblock 0 (vx: i64) {{\n  vc = i64.const 1\n  vn = i64.add vx vc\n  return_call {} (vn)\n}}\n}}\n",
                    i + 1
                ));
            }
        }
        let m = temen_text::parse_module(&src).expect("parse");
        temen_verify::verify_module(&m).expect("verify");
        let dir_path = std::env::temp_dir().join(format!(
            "temen-kernel-par-{}-{}",
            std::process::id(),
            crate::module_compiles()
        ));
        let _ = std::fs::remove_dir_all(&dir_path);
        let dir = crate::CodeDir::open(&dir_path).expect("open code dir");

        let (m1, replayed1) = compile_kernel_unit_inner(
            &m,
            BoundMode::DynamicVmCtx,
            0,
            None,
            false,
            Some(&dir),
            None,
            None,
            true,
            None,
            false,
            None,
        )
        .expect("parallel compile");
        assert!(!replayed1);

        let (m2, replayed2) = compile_kernel_unit_inner(
            &m,
            BoundMode::DynamicVmCtx,
            0,
            None,
            false,
            Some(&dir),
            None,
            None,
            true,
            None,
            false,
            None,
        )
        .expect("parallel replay");
        assert!(replayed2);

        let mem1 = KernelMemory::try_new(17, &[]).expect("mem1");
        let mem2 = KernelMemory::try_new(17, &[]).expect("mem2");
        let poll = AtomicU64::new(0);
        let mut fuel1 = FuelCell::metered(100_000);
        let mut fuel2 = FuelCell::metered(100_000);
        let mut tls1 = 0i64;
        let mut tls2 = 0i64;
        let bridge: Arc<dyn KernelBridge> = Arc::new(StubBridge);
        let out1 = m1
            .run_entry(
                0,
                &[10],
                &mem1,
                &poll,
                &mut fuel1,
                &mut tls1,
                Arc::clone(&bridge),
            )
            .expect("run1");
        let out2 = m2
            .run_entry(0, &[10], &mem2, &poll, &mut fuel2, &mut tls2, bridge)
            .expect("run2");
        assert_eq!(out1, vec![10 + N as i64]);
        assert_eq!(out2, vec![10 + N as i64]);

        let _ = std::fs::remove_dir_all(&dir_path);
    }

    #[test]
    fn min_reserved_fail_closed_memory_fault() {
        let src = r#"
memory 17
func (i64) -> (i64) {
block 0 (vi: i64) {
  vm = i64.const 1023
  vk = i64.and vi vm
  vs = i64.const 8
  vo = i64.mul vk vs
  vb = i64.const 16384
  vp = i64.add vo vb
  v = i64.load vp
  return v
}
}
"#;
        let m = temen_text::parse_module(src).expect("parse");
        temen_verify::verify_module(&m).expect("verify");
        let compiled = compile_kernel_module(&m, BoundMode::DynamicVmCtx).expect("compile");
        assert_eq!(compiled.min_reserved, 1 << 17);

        // Smaller runtime window (`1 << 16 < min_reserved`) must trap `MemoryFault` fail-closed
        // before entering JIT code (protecting `in_window`-elided accesses).
        let small = KernelMemory::try_new(16, &[]).expect("small mem");
        let poll = AtomicU64::new(0);
        let mut fuel = FuelCell::unlimited();
        let mut tls = 0i64;
        assert_eq!(
            compiled.run_entry(
                0,
                &[3],
                &small,
                &poll,
                &mut fuel,
                &mut tls,
                Arc::new(StubBridge)
            ),
            Err(Trap::MemoryFault)
        );

        // Matching window succeeds.
        let ok = KernelMemory::try_new(17, &[]).expect("ok mem");
        assert_eq!(
            compiled.run_entry(
                0,
                &[3],
                &ok,
                &poll,
                &mut fuel,
                &mut tls,
                Arc::new(StubBridge)
            ),
            Ok(vec![0])
        );
    }

    #[test]
    fn safepoint_preserve_all_and_fuel_strided_poll() {
        use std::sync::atomic::AtomicUsize;

        struct PollCountBridge {
            polls: AtomicUsize,
            refills: AtomicUsize,
            kill_on_poll: bool,
        }
        impl KernelBridge for PollCountBridge {
            fn on_poll(
                &self,
                _flags: u64,
                _upcall_depth: u32,
                _fuel: &mut FuelCell,
            ) -> Result<PollOutcome, Trap> {
                self.polls.fetch_add(1, Ordering::Relaxed);
                if self.kill_on_poll {
                    Err(Trap::Killed)
                } else {
                    Ok(PollOutcome::Continue)
                }
            }
            fn on_fuel_refill(&self, fuel: &mut FuelCell) -> Result<(), Trap> {
                self.refills.fetch_add(1, Ordering::Relaxed);
                fuel.remaining = 4096 - 1;
                Ok(())
            }
            fn futex_wait(
                &self,
                _: u64,
                _: i64,
                _: bool,
                _: i64,
                _: &mut FuelCell,
            ) -> Result<i32, BridgeErr> {
                Err(Trap::ThreadFault.into())
            }
            fn futex_notify(&self, _: u64, _: u32) -> Result<i32, Trap> {
                Err(Trap::ThreadFault)
            }
            fn thread_spawn(
                &self,
                _: u32,
                _: u32,
                _: i64,
                _: i64,
                _: &mut FuelCell,
            ) -> Result<i32, Trap> {
                Err(Trap::ThreadFault)
            }
            fn thread_join(&self, _: i32, _: &mut FuelCell) -> Result<(i64, i64), BridgeErr> {
                Err(Trap::ThreadFault.into())
            }
            fn fiber_new(&self, _: u32, _: i64) -> Result<i64, Trap> {
                Err(Trap::FiberFault)
            }
            fn fiber_resume(
                &self,
                _: i64,
                _: i64,
                _: bool,
                _: &mut FuelCell,
                _: &mut i64,
            ) -> Result<(i32, i64), BridgeErr> {
                Err(Trap::FiberFault.into())
            }
            fn fiber_suspend(&self, _: i64) -> Result<i64, BridgeErr> {
                Err(Trap::FiberFault.into())
            }
            fn cap_call(
                &self,
                _: i32,
                _: u32,
                _: u32,
                _: &[i64],
                _: &mut [i64],
                _: u32,
                _: &mut FuelCell,
                _: &mut i64,
            ) -> Result<BridgeCapOutcome, Trap> {
                Err(Trap::CapFault)
            }
        }

        // Loop with live `v128` + `f64` + `i64` values crossing multiple `SAFEPOINT_POLL_STRIDE`
        // boundaries to verify `CallConv::PreserveAll` preserves every XMM/GP register and
        // `banked_fuel` accounting is exact.
        let src = r#"
func (i64) -> (i64) {
block 0 (vn: i64) {
  vz = i64.const 0
  vf = f64.const 0.0
  vv = v128.const 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
  br 1 (vn, vz, vf, vv)
}
block 1 (vn: i64, vi: i64, vf: f64, vv: v128) {
  vdone = i64.ge_s vi vn
  br_if vdone 2 (vf, vv) 3 (vn, vi, vf, vv)
}
block 2 (vf: f64, vv: v128) {
  vl0 = i32x4.extract_lane 0 vv
  vl1 = i32x4.extract_lane 1 vv
  vs = i32.add vl0 vl1
  ve = i64.extend_i32_u vs
  vfi = f64.convert_i64_s ve
  vsum = f64.add vfi vf
  vr = i64.trunc_f64_s vsum
  return vr
}
block 3 (vn: i64, vi: i64, vf: f64, vv: v128) {
  vinc = v128.const 1 0 0 0 2 0 0 0 3 0 0 0 4 0 0 0
  vv1 = i32x4.add vv vinc
  v1f = f64.const 1.0
  vf1 = f64.add vf v1f
  v1 = i64.const 1
  vi1 = i64.add vi v1
  br 1 (vn, vi1, vf1, vv1)
}
}
"#;
        let m = temen_text::parse_module(src).expect("parse");
        temen_verify::verify_module(&m).expect("verify");
        let compiled = compile_kernel_module(&m, BoundMode::DynamicVmCtx).expect("compile");
        let mem = KernelMemory::empty();
        let n: i64 = 40_000;
        // Expected: lane0 = n, lane1 = 2*n, vf = n => total = 4*n.
        let expected = 4 * n;

        // 1. Metered with oversized single cell (> SAFEPOINT_POLL_STRIDE): exercises `banked_fuel`
        //    across multiple `krt_safepoint_slow` calls with zero `on_fuel_refill` calls and
        //    bit-exact remaining fuel (`budget - (n + 1)`).
        let budget = 100_000u64;
        let poll = AtomicU64::new(0);
        let mut fuel = FuelCell::metered(budget);
        let mut tls = 0i64;
        let bridge = Arc::new(PollCountBridge {
            polls: AtomicUsize::new(0),
            refills: AtomicUsize::new(0),
            kill_on_poll: false,
        });
        let out = compiled
            .run_entry(
                0,
                &[n],
                &mem,
                &poll,
                &mut fuel,
                &mut tls,
                Arc::clone(&bridge) as Arc<dyn KernelBridge>,
            )
            .expect("metered run");
        assert_eq!(out, vec![expected]);
        assert_eq!(fuel.remaining, budget - (n as u64 + 1));
        assert_eq!(bridge.refills.load(Ordering::Relaxed), 0);

        // 2. Unmetered across > 2 * SAFEPOINT_POLL_STRIDE iterations preserves XMM/GP + returns
        //    `FuelCell::unlimited()` untouched.
        let mut ufuel = FuelCell::unlimited();
        let out_u = compiled
            .run_entry(
                0,
                &[n],
                &mem,
                &poll,
                &mut ufuel,
                &mut tls,
                Arc::clone(&bridge) as Arc<dyn KernelBridge>,
            )
            .expect("unmetered run");
        assert_eq!(out_u, vec![expected]);
        assert_eq!(ufuel.remaining, u64::MAX);

        // 3. Pre-set `domain_poll != 0` traps immediately at entry even with ample fuel.
        poll.store(1, Ordering::Release);
        let mut kfuel = FuelCell::metered(100_000);
        let kill_bridge = Arc::new(PollCountBridge {
            polls: AtomicUsize::new(0),
            refills: AtomicUsize::new(0),
            kill_on_poll: true,
        });
        assert_eq!(
            compiled.run_entry(
                0,
                &[10],
                &mem,
                &poll,
                &mut kfuel,
                &mut tls,
                Arc::clone(&kill_bridge) as Arc<dyn KernelBridge>,
            ),
            Err(Trap::Killed)
        );
        assert_eq!(kill_bridge.polls.load(Ordering::Relaxed), 1);
    }

    #[test]
    fn hardware_fault_forfeits_unflushed_fuel_slice() {
        // Burns 500 loop iterations in register-cached `fuel_rem`, then triggers a hardware
        // `SIGSEGV` (`Trap::MemoryFault`). Fail-closed Invariant 3: the un-flushed slice must be
        // forfeited (`fuel.remaining == 0`), never refunded as unburned fuel.
        let src = r#"
memory 16
func (i64) -> (i64) {
block 0 (vn: i64) {
  vz = i64.const 0
  br 1 (vn, vz)
}
block 1 (vn: i64, vi: i64) {
  vd = i64.ge_s vi vn
  br_if vd 2 () 3 (vn, vi)
}
block 2 () {
  vbad = i64.const 1048576
  vx = i64.load vbad
  return vx
}
block 3 (vn: i64, vi: i64) {
  v1 = i64.const 1
  vi1 = i64.add vi v1
  br 1 (vn, vi1)
}
}
"#;
        let m = temen_text::parse_module(src).expect("parse");
        temen_verify::verify_module(&m).expect("verify");
        let compiled = compile_kernel_module(&m, BoundMode::DynamicVmCtx).expect("compile");
        let mem = KernelMemory::try_new(16, &[]).expect("mem");
        let poll = AtomicU64::new(0);
        let mut fuel = FuelCell::metered(1_000);
        let mut tls = 0i64;
        assert_eq!(
            compiled.run_entry(
                0,
                &[500],
                &mem,
                &poll,
                &mut fuel,
                &mut tls,
                Arc::new(StubBridge)
            ),
            Err(Trap::MemoryFault)
        );
        assert_eq!(
            fuel.remaining, 0,
            "hardware fault must forfeit un-flushed fuel slice (Invariant 3)"
        );
    }

    #[test]
    fn dynamic_vmctx_in_window_and_checked_bases_roundtrip() {
        // Exercises both `in_window` elision (`(i & 255) * 8 + 16384`) and D74 `CheckedBases`
        // sharing (`vp + 0`, `vp + 8`, `vp + 16`) under `BoundMode::DynamicVmCtx`, verifying both
        // in-bounds results and out-of-bounds `Trap::MemoryFault`.
        let src = r#"
memory 16
func (i64, i64) -> (i64) {
block 0 (vp: i64, vi: i64) {
  vm = i64.const 255
  vk = i64.and vi vm
  vs = i64.const 8
  vo = i64.mul vk vs
  vb = i64.const 16384
  velide = i64.add vo vb
  v10 = i64.const 10
  i64.store velide v10
  ve = i64.load velide
  v20 = i64.const 20
  v30 = i64.const 30
  i64.store vp v20
  vp8 = i64.add vp vs
  i64.store vp8 v30
  va = i64.load vp
  vb2 = i64.load vp8
  vs1 = i64.add ve va
  vs2 = i64.add vs1 vb2
  return vs2
}
}
"#;
        let m = temen_text::parse_module(src).expect("parse");
        temen_verify::verify_module(&m).expect("verify");
        let compiled = compile_kernel_module(&m, BoundMode::DynamicVmCtx).expect("compile");
        let mem = KernelMemory::try_new(16, &[]).expect("mem");
        let poll = AtomicU64::new(0);
        let mut fuel = FuelCell::unlimited();
        let mut tls = 0i64;
        // In-bounds: 10 + 20 + 30 = 60.
        assert_eq!(
            compiled.run_entry(
                0,
                &[20_000, 7],
                &mem,
                &poll,
                &mut fuel,
                &mut tls,
                Arc::new(StubBridge)
            ),
            Ok(vec![60])
        );
        // Out-of-bounds on second shared access (`vp = 65536 - 8 = 65528` fits, `vp + 8 = 65536`
        // lands on trailing `PROT_NONE` guard page and must fault `MemoryFault`).
        assert_eq!(
            compiled.run_entry(
                0,
                &[65528, 7],
                &mem,
                &poll,
                &mut fuel,
                &mut tls,
                Arc::new(StubBridge)
            ),
            Err(Trap::MemoryFault)
        );
    }

    #[test]
    fn checked_bases_shares_across_extend_i32_u_3530() {
        // Two separate `i64.extend_i32_u` of the same `i32` base share a D74 `CheckedBases`
        // check-point, preserve exact in-bounds semantics, trap OOB, and pass `define_checked`.
        let src = r#"
memory 16
func (i32) -> (i64) {
block 0 (vp32: i32) {
  va = i64.extend_i32_u vp32
  v10 = i64.const 10
  i64.store va v10 offset=0
  vb = i64.extend_i32_u vp32
  v20 = i64.const 20
  i64.store vb v20 offset=8
  vc = i64.extend_i32_u vp32
  r0 = i64.load vc offset=0
  r1 = i64.load vc offset=8
  sum = i64.add r0 r1
  return sum
}
}
"#;
        let m = temen_text::parse_module(src).expect("parse");
        temen_verify::verify_module(&m).expect("verify");
        for mode in [BoundMode::BakedImmediate, BoundMode::DynamicVmCtx] {
            let compiled = compile_kernel_module(&m, mode).expect("compile");
            let mem = KernelMemory::try_new(16, &[]).expect("mem");
            let poll = AtomicU64::new(0);
            let mut fuel = FuelCell::unlimited();
            let mut tls = 0i64;
            assert_eq!(
                compiled.run_entry(
                    0,
                    &[20_000],
                    &mem,
                    &poll,
                    &mut fuel,
                    &mut tls,
                    Arc::new(StubBridge)
                ),
                Ok(vec![30])
            );
            // `65528 + 0` fits, `65528 + 8 = 65536` hits the trailing guard page.
            assert_eq!(
                compiled.run_entry(
                    0,
                    &[65528],
                    &mem,
                    &poll,
                    &mut fuel,
                    &mut tls,
                    Arc::new(StubBridge)
                ),
                Err(Trap::MemoryFault)
            );
        }
    }

    #[test]
    fn invariant_block_param_elision_and_const_i32_bounds_3540() {
        // Exercises `compute_invariant_params` + `ConstI32`/`ExtendI32U` exact constant bounds:
        // - `vp64 = i64.const 16384` threaded around a loop elides via `in_window`.
        // - `vp32 = i32.const 16400` threaded around a loop + `i64.extend_i32_u` elides via `in_window`.
        // - `vdyn` (dynamic param) threaded around the same loop still checks bounds & traps OOB.
        // - `ConstI32(-1)` -> `ExtendI32U` (`0xFFFF_FFFF`) is fail-closed and traps `MemoryFault`.
        let src = r#"
memory 16
func (i64, i64) -> (i64) {
block 0 (vn: i64, vdyn: i64) {
  vp64 = i64.const 16384
  vp32 = i32.const 16400
  v0 = i64.const 0
  i64.store vp64 v0 offset=0
  vp32_64 = i64.extend_i32_u vp32
  i64.store vp32_64 v0 offset=0
  i64.store vdyn v0 offset=0
  br 1 (vn, v0, vp64, vp32, vdyn)
}
block 1 (vn: i64, vi: i64, vp64: i64, vp32: i32, vdyn: i64) {
  done = i64.ge_s vi vn
  br_if done 3 (vp64, vp32, vdyn) 2 (vn, vi, vp64, vp32, vdyn)
}
block 2 (vn: i64, vi: i64, vp64: i64, vp32: i32, vdyn: i64) {
  a = i64.load vp64 offset=0
  a1 = i64.add a vi
  i64.store vp64 a1 offset=0
  p32e = i64.extend_i32_u vp32
  b = i64.load p32e offset=0
  b1 = i64.add b a1
  i64.store p32e b1 offset=0
  c = i64.load vdyn offset=0
  v1 = i64.const 1
  c1 = i64.add c v1
  i64.store vdyn c1 offset=0
  vi2 = i64.add vi v1
  br 1 (vn, vi2, vp64, vp32, vdyn)
}
block 3 (vp64: i64, vp32: i32, vdyn: i64) {
  a = i64.load vp64 offset=0
  p32e = i64.extend_i32_u vp32
  b = i64.load p32e offset=0
  c = i64.load vdyn offset=0
  s1 = i64.add a b
  s2 = i64.add s1 c
  return s2
}
}
func () -> (i64) {
block 0 () {
  vneg = i32.const -1
  vbig = i64.extend_i32_u vneg
  vx = i64.load vbig offset=0
  return vx
}
}
"#;
        let m = temen_text::parse_module(src).expect("parse");
        temen_verify::verify_module(&m).expect("verify");
        for mode in [BoundMode::BakedImmediate, BoundMode::DynamicVmCtx] {
            let compiled = compile_kernel_module(&m, mode).expect("compile");
            let mem = KernelMemory::try_new(16, &[]).expect("mem");
            let poll = AtomicU64::new(0);
            let mut tls = 0i64;
            let n = 10i64;
            // a = sum(0..10) = 45, b = sum_{i=0..9} sum(0..=i) = 165, c = 10 -> 220.
            let mut fuel = FuelCell::metered(1_000);
            let out = compiled
                .run_entry(
                    0,
                    &[n, 16416],
                    &mem,
                    &poll,
                    &mut fuel,
                    &mut tls,
                    Arc::new(StubBridge),
                )
                .expect("in-bounds run");
            assert_eq!(out, vec![220]);
            // Exact fuel parity (Invariant 9): 1 entry + n back-edges.
            assert_eq!(fuel.remaining, 1_000 - (n as u64 + 1));
            // OOB dynamic invariant param traps MemoryFault.
            let mut ufuel = FuelCell::unlimited();
            assert_eq!(
                compiled.run_entry(
                    0,
                    &[1, 65536],
                    &mem,
                    &poll,
                    &mut ufuel,
                    &mut tls,
                    Arc::new(StubBridge),
                ),
                Err(Trap::MemoryFault)
            );
            // `ConstI32(-1) -> ExtendI32U` (`0xFFFF_FFFF`) is fail-closed and traps MemoryFault.
            assert_eq!(
                compiled.run_entry(
                    1,
                    &[],
                    &mem,
                    &poll,
                    &mut ufuel,
                    &mut tls,
                    Arc::new(StubBridge),
                ),
                Err(Trap::MemoryFault)
            );
        }
        // Freezable compilation with invariant block params must also validate and run clean.
        let compiled_f = compile_kernel_module_freezable(&m, BoundMode::DynamicVmCtx, true)
            .expect("compile freezable");
        let mem = KernelMemory::try_new(16, &[]).expect("mem");
        let poll = AtomicU64::new(0);
        let mut fuel = FuelCell::metered(1_000);
        let mut tls = 0i64;
        assert_eq!(
            compiled_f.run_entry(
                0,
                &[10, 16416],
                &mem,
                &poll,
                &mut fuel,
                &mut tls,
                Arc::new(StubBridge),
            ),
            Ok(vec![220])
        );
    }

    #[test]
    fn backedge_safepoint_jump_br_brif_brtable_fuel_parity_3540() {
        // Exercises direct-target `emit_safepoint_jump` across all three back-edge terminators
        // (`Br`, `BrIf` with single back-edge arm, and `BrTable` with back-edge + forward exit),
        // crossing `SAFEPOINT_POLL_STRIDE` refills and verifying exact fuel accounting + OutOfFuel.
        let src = r#"
func (i64) -> (i64) {
block 0 (vn: i64) {
  vz = i64.const 0
  br 1 (vn, vz, vz)
}
block 1 (vn: i64, vi: i64, vacc: i64) {
  v1 = i64.const 1
  vi1 = i64.add vi v1
  vacc1 = i64.add vacc vi1
  vmore = i64.lt_s vi1 vn
  br_if vmore 1 (vn, vi1, vacc1) 2 (vacc1)
}
block 2 (vacc: i64) {
  return vacc
}
}
func (i64) -> (i64) {
block 0 (vn: i64) {
  vz = i64.const 0
  br 1 (vn, vz, vz)
}
block 1 (vn: i64, vi: i64, vacc: i64) {
  v1 = i64.const 1
  vi1 = i64.add vi v1
  vacc1 = i64.add vacc vi1
  vdone = i64.ge_s vi1 vn
  br_table vdone [1 (vn, vi1, vacc1)] 2 (vacc1)
}
block 2 (vacc: i64) {
  return vacc
}
}
func (i64) -> (i64) {
block 0 (vn: i64) {
  vz = i64.const 0
  br 1 (vn, vz, vz)
}
block 1 (vn: i64, vi: i64, vacc: i64) {
  v1 = i64.const 1
  vi1 = i64.add vi v1
  vacc1 = i64.add vacc vi1
  vdone = i64.ge_s vi1 vn
  ; 3 distinct non-default arms -> exercises Cranelift's jump-table `br_table` lowering.
  br_table vdone [1 (vn, vi1, vacc1), 3 (vacc1), 4 (vacc1)] 2 (vacc1)
}
block 2 (vacc: i64) {
  return vacc
}
block 3 (vacc: i64) {
  return vacc
}
block 4 (vacc: i64) {
  return vacc
}
}
"#;
        let m = temen_text::parse_module(src).expect("parse");
        temen_verify::verify_module(&m).expect("verify");
        let compiled = compile_kernel_module(&m, BoundMode::DynamicVmCtx).expect("compile");
        let mem = KernelMemory::try_new(16, &[]).expect("mem");
        let poll = AtomicU64::new(0);
        let mut tls = 0i64;
        // Cross multiple `SAFEPOINT_POLL_STRIDE` refills (`40_000` iterations).
        let n = 40_000i64;
        let expected = n * (n + 1) / 2;
        for entry in [0u32, 1u32, 2u32] {
            let budget = 100_000u64;
            let mut fuel = FuelCell::metered(budget);
            let out = compiled
                .run_entry(
                    entry,
                    &[n],
                    &mem,
                    &poll,
                    &mut fuel,
                    &mut tls,
                    Arc::new(StubBridge),
                )
                .expect("metered run");
            assert_eq!(out, vec![expected]);
            // 1 entry safepoint + (n - 1) back-edges taken.
            assert_eq!(fuel.remaining, budget - n as u64);

            // Exhaust fuel mid-loop -> exact `Trap::OutOfFuel`.
            let mut tight = FuelCell::metered(50);
            assert_eq!(
                compiled.run_entry(
                    entry,
                    &[100],
                    &mem,
                    &poll,
                    &mut tight,
                    &mut tls,
                    Arc::new(StubBridge),
                ),
                Err(Trap::OutOfFuel)
            );
            assert_eq!(tight.remaining, 0);
        }
    }

    #[test]
    fn pmin_pmax_edge_cases_and_oracle_parity_3529() {
        // Exercises `f32x4.pmin`, `f32x4.pmax`, `f64x2.pmin`, `f64x2.pmax` across NaN, -0.0/+0.0,
        // and ordered lanes so the Cranelift ISLE `minps`/`maxps`/`minpd`/`maxpd` fold matches
        // `OpOracle` bit-for-bit on both operand orders (#3529).
        let f32_bytes = |xs: [f32; 4]| -> String {
            xs.iter()
                .flat_map(|x| x.to_le_bytes())
                .map(|b| b.to_string())
                .collect::<Vec<_>>()
                .join(" ")
        };
        let f64_bytes = |xs: [f64; 2]| -> String {
            xs.iter()
                .flat_map(|x| x.to_le_bytes())
                .map(|b| b.to_string())
                .collect::<Vec<_>>()
                .join(" ")
        };
        let a32 = f32_bytes([1.5, -0.0, f32::NAN, 4.0]);
        let b32 = f32_bytes([2.5, 0.0, 3.0, f32::NAN]);
        let a64 = f64_bytes([-0.0, f64::NAN]);
        let b64 = f64_bytes([0.0, -2.5]);
        let src = format!(
            r#"
func () -> (i64, i64, i64, i64) {{
block 0 () {{
  va32 = v128.const {a32}
  vb32 = v128.const {b32}
  pmin32 = f32x4.pmin va32 vb32
  pmax32 = f32x4.pmax va32 vb32
  va64 = v128.const {a64}
  vb64 = v128.const {b64}
  pmin64 = f64x2.pmin va64 vb64
  pmax64 = f64x2.pmax va64 vb64
  r0 = i64x2.extract_lane 0 pmin32
  r1 = i64x2.extract_lane 1 pmin32
  r2 = i64x2.extract_lane 0 pmax32
  r3 = i64x2.extract_lane 1 pmax32
  r4 = i64x2.extract_lane 0 pmin64
  r5 = i64x2.extract_lane 1 pmin64
  r6 = i64x2.extract_lane 0 pmax64
  r7 = i64x2.extract_lane 1 pmax64
  o0 = i64.xor r0 r1
  o1 = i64.xor r2 r3
  o2 = i64.xor r4 r5
  o3 = i64.xor r6 r7
  return o0, o1, o2, o3
}}
}}
"#
        );
        let m = temen_text::parse_module(&src).expect("parse");
        temen_verify::verify_module(&m).expect("verify");
        let mut ifuel = u64::MAX;
        let want: Vec<i64> = temen_interp::run(&m, 0, &[], &mut ifuel)
            .expect("interp")
            .into_iter()
            .map(|v| match v {
                temen_interp::Value::I64(x) => x,
                other => panic!("expected i64, got {other:?}"),
            })
            .collect();
        let compiled = compile_kernel_module(&m, BoundMode::BakedImmediate).expect("compile");
        let mem = KernelMemory::try_new(0, &[]).expect("mem");
        let poll = AtomicU64::new(0);
        let mut fuel = FuelCell::unlimited();
        let mut tls = 0i64;
        let got = compiled
            .run_entry(
                0,
                &[],
                &mem,
                &poll,
                &mut fuel,
                &mut tls,
                Arc::new(StubBridge),
            )
            .expect("jit");
        assert_eq!(
            got, want,
            "PMinMax JIT output must match OpOracle bit-exact"
        );
    }

    #[test]
    fn register_threaded_fuel_across_calls_sret_and_traps() {
        let src = r#"
func 0 (i64, i64) -> (i64) {
block 0 (vn: i64, vdiv: i64) {
  vr = call 1 (vn)
  vf = ref.func 2
  vi = call.dyn (i64) -> (i64) vf (vr)
  vs0, vs1, vs2, vs3, vs4 = call 3 (vi)
  va = i64.add vs0 vs1
  vb = i64.add vs2 vs3
  vc = i64.add va vb
  vd = i64.add vc vs4
  vq = call 4 (vd, vdiv)
  return vq
}
}

func 1 (i64) -> (i64) {
block 0 (vn: i64) {
  vz = i64.const 0
  vdone = i64.le_s vn vz
  br_if vdone 1(vn) 2(vn)
}
block 1 (v0: i64) {
  return v0
}
block 2 (vk: i64) {
  v1 = i64.const 1
  vn1 = i64.sub vk v1
  return_call 1 (vn1)
}
}

func 2 (i64) -> (i64) {
block 0 (vx: i64) {
  v7 = i64.const 7
  vr = i64.add vx v7
  return vr
}
}

func 3 (i64) -> (i64, i64, i64, i64, i64) {
block 0 (vx: i64) {
  v1 = i64.const 1
  v2 = i64.const 2
  v3 = i64.const 3
  v4 = i64.const 4
  a1 = i64.add vx v1
  a2 = i64.add vx v2
  a3 = i64.add vx v3
  a4 = i64.add vx v4
  return vx, a1, a2, a3, a4
}
}

func 4 (i64, i64) -> (i64) {
block 0 (va: i64, vb: i64) {
  vq = i64.div_s va vb
  return vq
}
}
"#;
        let m = temen_text::parse_module(src).expect("parse");
        temen_verify::verify_module(&m).expect("verify");
        let compiled = compile_kernel_module(&m, BoundMode::DynamicVmCtx).expect("compile");
        let mem = KernelMemory::empty();
        let poll = AtomicU64::new(0);
        let mut tls = 0i64;

        // 1. Normal completion: entry(1) + 6 tail-recursive calls(6) + call.dyn(1) + sret(1) + div(1) = 10 safepoints.
        let mut fuel = FuelCell::metered(100);
        let res = compiled.run_entry(
            0,
            &[5, 2],
            &mem,
            &poll,
            &mut fuel,
            &mut tls,
            Arc::new(StubBridge),
        );
        // 7 + 8 + 9 + 10 + 11 = 45; 45 / 2 = 22.
        assert_eq!(res, Ok(vec![22]));
        assert_eq!(
            fuel.remaining, 90,
            "exact fuel must be preserved across direct, tail, indirect, and sret calls"
        );

        // 2. Exact boundary: 10 fuel completes with 0 remaining; 9 fuel traps OutOfFuel.
        let mut fuel_exact = FuelCell::metered(10);
        assert_eq!(
            compiled.run_entry(
                0,
                &[5, 2],
                &mem,
                &poll,
                &mut fuel_exact,
                &mut tls,
                Arc::new(StubBridge),
            ),
            Ok(vec![22])
        );
        assert_eq!(fuel_exact.remaining, 0);

        let mut fuel_short = FuelCell::metered(9);
        assert_eq!(
            compiled.run_entry(
                0,
                &[5, 2],
                &mem,
                &poll,
                &mut fuel_short,
                &mut tls,
                Arc::new(StubBridge),
            ),
            Err(Trap::OutOfFuel)
        );
        assert_eq!(fuel_short.remaining, 0);

        // 3. Inline trap inside deep callee (`DivByZero`): trampoline must not overwrite the exact
        //    remaining fuel flushed by `trap_blk` before unwinding.
        let mut fuel_trap = FuelCell::metered(100);
        assert_eq!(
            compiled.run_entry(
                0,
                &[5, 0],
                &mem,
                &poll,
                &mut fuel_trap,
                &mut tls,
                Arc::new(StubBridge),
            ),
            Err(Trap::DivByZero)
        );
        assert_eq!(
            fuel_trap.remaining, 90,
            "trapping callee must flush exact remaining fuel without trampoline clobbering it"
        );
    }

    #[test]
    fn leaf_elides_stack_check_and_recursion_traps_stack_overflow() {
        let src = r#"
func 0 (i64) -> (i64) {
block 0 (vx: i64) {
  vy = call 1 (vx)
  return vy
}
}
func 1 (i64) -> (i64) {
block 0 (vx: i64) {
  v1 = i64.const 1
  vr = i64.add vx v1
  return vr
}
}
func 2 (i64) -> (i64) {
block 0 (vx: i64) {
  v1 = i64.const 1
  vn = i64.add vx v1
  vr = call 2 (vn)
  vz = i64.add vr v1
  return vz
}
}
"#;
        let m = temen_text::parse_module(src).expect("parse");
        temen_verify::verify_module(&m).expect("verify");
        assert!(!func_needs_stack_check(&m.funcs[1], 0, false));
        assert!(func_needs_stack_check(&m.funcs[0], 0, false));
        assert!(func_needs_stack_check(&m.funcs[2], 0, false));

        let compiled = compile_kernel_module(&m, BoundMode::DynamicVmCtx).expect("compile");
        let mem = KernelMemory::empty();
        let poll = AtomicU64::new(0);
        let mut tls = 0i64;
        let mut fuel = FuelCell::unlimited();
        assert_eq!(
            compiled.run_entry(
                0,
                &[41],
                &mem,
                &poll,
                &mut fuel,
                &mut tls,
                Arc::new(StubBridge),
            ),
            Ok(vec![42])
        );
        // Unbounded recursion must still hit `Trap::StackOverflow` cleanly with pre-added RED_ZONE.
        let mut fuel_rec = FuelCell::unlimited();
        assert_eq!(
            compiled.run_entry(
                2,
                &[0],
                &mem,
                &poll,
                &mut fuel_rec,
                &mut tls,
                Arc::new(StubBridge),
            ),
            Err(Trap::StackOverflow)
        );
    }

    #[test]
    fn v128_checked_bases_roundtrip_and_guard_fault() {
        let src = r#"
memory 16
func (i64) -> (i64) {
block 0 (vp: i64) {
  v0 = v128.const 1 0 0 0 2 0 0 0 3 0 0 0 4 0 0 0
  v1 = v128.const 10 0 0 0 20 0 0 0 30 0 0 0 40 0 0 0
  v128.store vp v0 offset=0
  v128.store vp v1 offset=16
  a0 = v128.load vp offset=0
  a1 = v128.load vp offset=16
  s = i32x4.add a0 a1
  l0 = i32x4.extract_lane 0 s
  l1 = i32x4.extract_lane 1 s
  l2 = i32x4.extract_lane 2 s
  l3 = i32x4.extract_lane 3 s
  t0 = i32.add l0 l1
  t1 = i32.add l2 l3
  t2 = i32.add t0 t1
  r = i64.extend_i32_u t2
  return r
}
}
"#;
        let m = temen_text::parse_module(src).expect("parse");
        temen_verify::verify_module(&m).expect("verify");
        let compiled = compile_kernel_module(&m, BoundMode::DynamicVmCtx).expect("compile");
        let mem = KernelMemory::try_new(16, &[]).expect("mem");
        let poll = AtomicU64::new(0);
        let mut fuel = FuelCell::unlimited();
        let mut tls = 0i64;
        // In-bounds: (1+10) + (2+20) + (3+30) + (4+40) = 110.
        assert_eq!(
            compiled.run_entry(
                0,
                &[20_000],
                &mem,
                &poll,
                &mut fuel,
                &mut tls,
                Arc::new(StubBridge),
            ),
            Ok(vec![110])
        );
        // `vp = 65536 - 16 = 65520`: offset=0 fits, offset=16 lands on the trailing `PROT_NONE`
        // guard page and must fault `MemoryFault`.
        assert_eq!(
            compiled.run_entry(
                0,
                &[65520],
                &mem,
                &poll,
                &mut fuel,
                &mut tls,
                Arc::new(StubBridge),
            ),
            Err(Trap::MemoryFault)
        );
    }

    #[test]
    fn cap_call_r_fast_path_trap_fallback_and_poll_delivery() {
        use std::sync::atomic::{AtomicBool, AtomicUsize};

        let src = r#"
memory 16
func (i32, i64, i64, i64) -> (i64) {
block 0 (vh: i32, a0: i64, a1: i64, a2: i64) {
  call.cap 9 0 () -> () vh ()
  r = call.cap 9 1 (i64, i64, i64) -> (i64) vh (a0, a1, a2)
  return r
}
}
func (i32, i64) -> (i64) {
block 0 (vh: i32, a0: i64) {
  r = call.cap 9 2 (i64) -> (i64) vh (a0)
  return r
}
}
func (i32, i64) -> (i64) {
block 0 (vh: i32, a0: i64) {
  r = call.cap 9 3 (i64) -> (i64) vh (a0)
  return r
}
}
func (i32, i64) -> (i64) {
block 0 (vh: i32, a0: i64) {
  r = call.cap 9 4 (i64) -> (i64) vh (a0)
  return r
}
}
func (i32, i64, i64, i64, i64) -> (i64) {
block 0 (vh: i32, a0: i64, a1: i64, a2: i64, a3: i64) {
  r0, r1 = call.cap 9 5 (i64, i64, i64, i64) -> (i64, i64) vh (a0, a1, a2, a3)
  sum = i64.add r0 r1
  return sum
}
}
"#;
        let m = temen_text::parse_module(src).expect("parse");
        temen_verify::verify_module(&m).expect("verify");
        let compiled = compile_kernel_module(&m, BoundMode::DynamicVmCtx).expect("compile");
        let mem = KernelMemory::try_new(16, &[]).expect("mem");

        struct FastCapTestBridge {
            fast_calls: AtomicUsize,
            slow_calls: AtomicUsize,
            polls: AtomicUsize,
            poll_word: Arc<AtomicU64>,
            kill_on_poll: AtomicBool,
            use_fast_dispatch: bool,
        }

        impl KernelBridge for FastCapTestBridge {
            fn on_poll(
                &self,
                _flags: u64,
                _upcall_depth: u32,
                _fuel: &mut FuelCell,
            ) -> Result<PollOutcome, Trap> {
                self.polls.fetch_add(1, Ordering::Relaxed);
                self.poll_word.store(0, Ordering::Release);
                if self.kill_on_poll.load(Ordering::Relaxed) {
                    Err(Trap::Killed)
                } else {
                    Ok(PollOutcome::Continue)
                }
            }
            fn on_fuel_refill(&self, _fuel: &mut FuelCell) -> Result<(), Trap> {
                Ok(())
            }
            fn futex_wait(
                &self,
                _: u64,
                _: i64,
                _: bool,
                _: i64,
                _: &mut FuelCell,
            ) -> Result<i32, BridgeErr> {
                Err(Trap::ThreadFault.into())
            }
            fn futex_notify(&self, _: u64, _: u32) -> Result<i32, Trap> {
                Err(Trap::ThreadFault)
            }
            fn thread_spawn(
                &self,
                _: u32,
                _: u32,
                _: i64,
                _: i64,
                _: &mut FuelCell,
            ) -> Result<i32, Trap> {
                Err(Trap::ThreadFault)
            }
            fn thread_join(&self, _: i32, _: &mut FuelCell) -> Result<(i64, i64), BridgeErr> {
                Err(Trap::ThreadFault.into())
            }
            fn fiber_new(&self, _: u32, _: i64) -> Result<i64, Trap> {
                Err(Trap::FiberFault)
            }
            fn fiber_resume(
                &self,
                _: i64,
                _: i64,
                _: bool,
                _: &mut FuelCell,
                _: &mut i64,
            ) -> Result<(i32, i64), BridgeErr> {
                Err(Trap::FiberFault.into())
            }
            fn fiber_suspend(&self, _: i64) -> Result<i64, BridgeErr> {
                Err(Trap::FiberFault.into())
            }
            fn cap_call(
                &self,
                handle: i32,
                type_id: u32,
                op: u32,
                args: &[i64],
                results: &mut [i64],
                _upcall_depth: u32,
                _fuel: &mut FuelCell,
                _carrier_tls: &mut i64,
            ) -> Result<BridgeCapOutcome, Trap> {
                self.slow_calls.fetch_add(1, Ordering::Relaxed);
                assert_eq!(type_id, 9);
                match op {
                    3 => {
                        results[0] = args[0] + 777 + handle as i64;
                        Ok(BridgeCapOutcome::Ready)
                    }
                    5 => {
                        assert_eq!(args.len(), 4);
                        assert_eq!(results.len(), 2);
                        results[0] = args[0] + args[1];
                        results[1] = args[2] + args[3] + handle as i64;
                        Ok(BridgeCapOutcome::Ready)
                    }
                    other => panic!("unexpected slow cap_call op={other}"),
                }
            }
            fn cap_call_fast(
                &self,
                handle_counts: u64,
                tid_op: u64,
                a0: i64,
                a1: i64,
                a2: i64,
            ) -> FastCapOutcome {
                self.fast_calls.fetch_add(1, Ordering::Relaxed);
                let (handle, nargs, nresults) = unpack_cap_handle_counts(handle_counts);
                let (type_id, op) = unpack_cap_tid_op(tid_op);
                assert_eq!(type_id, 9);
                match op {
                    0 => {
                        assert_eq!((nargs, nresults), (0, 0));
                        FastCapOutcome::Ready(0)
                    }
                    1 => {
                        assert_eq!((nargs, nresults), (3, 1));
                        FastCapOutcome::Ready(a0 + a1 * 10 + a2 * 100 + handle as i64 * 1000)
                    }
                    2 => {
                        if a0 == 42 {
                            FastCapOutcome::trap(Trap::Exit(42))
                        } else {
                            FastCapOutcome::trap(Trap::CapFault)
                        }
                    }
                    3 => FastCapOutcome::Fallback,
                    4 => {
                        // Signal a synchronous post-call poll flag (#3121).
                        self.poll_word.store(1, Ordering::Release);
                        FastCapOutcome::Ready(a0 + 42)
                    }
                    other => panic!("unexpected fast cap_call op={other}"),
                }
            }
            fn fast_dispatch(&self) -> Option<FastBridgeDispatch> {
                self.use_fast_dispatch.then(|| fast_bridge_dispatch(self))
            }
        }

        for use_fast_dispatch in [true, false] {
            let poll = Arc::new(AtomicU64::new(0));
            let bridge = Arc::new(FastCapTestBridge {
                fast_calls: AtomicUsize::new(0),
                slow_calls: AtomicUsize::new(0),
                polls: AtomicUsize::new(0),
                poll_word: Arc::clone(&poll),
                kill_on_poll: AtomicBool::new(false),
                use_fast_dispatch,
            });
            let mut fuel = FuelCell::unlimited();
            let mut tls = 0i64;

            // 1. Fast path: 0-arg/0-result + 3-arg/1-result -> zero slow calls.
            assert_eq!(
                compiled.run_entry(
                    0,
                    &[7, 1, 2, 3],
                    &mem,
                    &poll,
                    &mut fuel,
                    &mut tls,
                    Arc::clone(&bridge) as Arc<dyn KernelBridge>,
                ),
                Ok(vec![7321])
            );
            assert_eq!(bridge.fast_calls.load(Ordering::Relaxed), 2);
            assert_eq!(bridge.slow_calls.load(Ordering::Relaxed), 0);

            // 2. FastCapOutcome::TrapCode traps directly without double-invoking `cap_call`
            // (covering both plain traps and payload-carrying `Trap::Exit(code)`).
            assert_eq!(
                compiled.run_entry(
                    1,
                    &[7, 99],
                    &mem,
                    &poll,
                    &mut fuel,
                    &mut tls,
                    Arc::clone(&bridge) as Arc<dyn KernelBridge>,
                ),
                Err(Trap::CapFault)
            );
            assert_eq!(
                compiled.run_entry(
                    1,
                    &[7, 42],
                    &mem,
                    &poll,
                    &mut fuel,
                    &mut tls,
                    Arc::clone(&bridge) as Arc<dyn KernelBridge>,
                ),
                Err(Trap::Exit(42))
            );
            assert_eq!(bridge.fast_calls.load(Ordering::Relaxed), 4);
            assert_eq!(bridge.slow_calls.load(Ordering::Relaxed), 0);

            // 3. FastCapOutcome::Fallback hands off cleanly to `cap_call`.
            assert_eq!(
                compiled.run_entry(
                    2,
                    &[7, 100],
                    &mem,
                    &poll,
                    &mut fuel,
                    &mut tls,
                    Arc::clone(&bridge) as Arc<dyn KernelBridge>,
                ),
                Ok(vec![884])
            );
            assert_eq!(bridge.fast_calls.load(Ordering::Relaxed), 5);
            assert_eq!(bridge.slow_calls.load(Ordering::Relaxed), 1);

            // 4. #3121 synchronous `domain_poll` delivery after `FastCapOutcome::Ready` (non-trapping).
            assert_eq!(
                compiled.run_entry(
                    3,
                    &[7, 5],
                    &mem,
                    &poll,
                    &mut fuel,
                    &mut tls,
                    Arc::clone(&bridge) as Arc<dyn KernelBridge>,
                ),
                Ok(vec![47])
            );
            assert_eq!(bridge.polls.load(Ordering::Relaxed), 1);
            assert_eq!(bridge.slow_calls.load(Ordering::Relaxed), 1);

            // 5. #3121 synchronous `domain_poll` delivery after `FastCapOutcome::Ready` (trapping).
            bridge.kill_on_poll.store(true, Ordering::Relaxed);
            assert_eq!(
                compiled.run_entry(
                    3,
                    &[7, 5],
                    &mem,
                    &poll,
                    &mut fuel,
                    &mut tls,
                    Arc::clone(&bridge) as Arc<dyn KernelBridge>,
                ),
                Err(Trap::Killed)
            );
            assert_eq!(bridge.polls.load(Ordering::Relaxed), 2);
            bridge.kill_on_poll.store(false, Ordering::Relaxed);

            // 6. 4-arg / 2-result call routes directly to buffer `krt_cap_call` (skips `cap_call_fast`).
            let fast_before = bridge.fast_calls.load(Ordering::Relaxed);
            assert_eq!(
                compiled.run_entry(
                    4,
                    &[7, 10, 20, 30, 40],
                    &mem,
                    &poll,
                    &mut fuel,
                    &mut tls,
                    Arc::clone(&bridge) as Arc<dyn KernelBridge>,
                ),
                Ok(vec![107])
            );
            assert_eq!(bridge.fast_calls.load(Ordering::Relaxed), fast_before);
            assert_eq!(bridge.slow_calls.load(Ordering::Relaxed), 2);
        }

        // 7. `FastBridgeDispatch::slow()` bypasses `cap_call_fast` completely and routes directly
        // to `cap_call` (#3297).
        struct SlowOnlyBridge {
            fast_calls: AtomicUsize,
            slow_calls: AtomicUsize,
        }
        impl KernelBridge for SlowOnlyBridge {
            fn on_poll(&self, _: u64, _: u32, _: &mut FuelCell) -> Result<PollOutcome, Trap> {
                Ok(PollOutcome::Continue)
            }
            fn on_fuel_refill(&self, _: &mut FuelCell) -> Result<(), Trap> {
                Ok(())
            }
            fn futex_wait(
                &self,
                _: u64,
                _: i64,
                _: bool,
                _: i64,
                _: &mut FuelCell,
            ) -> Result<i32, BridgeErr> {
                Err(Trap::ThreadFault.into())
            }
            fn futex_notify(&self, _: u64, _: u32) -> Result<i32, Trap> {
                Err(Trap::ThreadFault)
            }
            fn thread_spawn(
                &self,
                _: u32,
                _: u32,
                _: i64,
                _: i64,
                _: &mut FuelCell,
            ) -> Result<i32, Trap> {
                Err(Trap::ThreadFault)
            }
            fn thread_join(&self, _: i32, _: &mut FuelCell) -> Result<(i64, i64), BridgeErr> {
                Err(Trap::ThreadFault.into())
            }
            fn fiber_new(&self, _: u32, _: i64) -> Result<i64, Trap> {
                Err(Trap::FiberFault)
            }
            fn fiber_resume(
                &self,
                _: i64,
                _: i64,
                _: bool,
                _: &mut FuelCell,
                _: &mut i64,
            ) -> Result<(i32, i64), BridgeErr> {
                Err(Trap::FiberFault.into())
            }
            fn fiber_suspend(&self, _: i64) -> Result<i64, BridgeErr> {
                Err(Trap::FiberFault.into())
            }
            fn cap_call(
                &self,
                handle: i32,
                _type_id: u32,
                op: u32,
                args: &[i64],
                results: &mut [i64],
                _upcall_depth: u32,
                _fuel: &mut FuelCell,
                _carrier_tls: &mut i64,
            ) -> Result<BridgeCapOutcome, Trap> {
                self.slow_calls.fetch_add(1, Ordering::Relaxed);
                if op == 1 {
                    results[0] = args[0] + args[1] * 10 + args[2] * 100 + handle as i64 * 1000;
                }
                Ok(BridgeCapOutcome::Ready)
            }
            fn cap_call_fast(&self, _: u64, _: u64, _: i64, _: i64, _: i64) -> FastCapOutcome {
                self.fast_calls.fetch_add(1, Ordering::Relaxed);
                panic!("FastBridgeDispatch::slow() must never invoke cap_call_fast");
            }
            fn fast_dispatch(&self) -> Option<FastBridgeDispatch> {
                Some(FastBridgeDispatch::slow())
            }
        }
        let poll = AtomicU64::new(0);
        let slow_bridge = Arc::new(SlowOnlyBridge {
            fast_calls: AtomicUsize::new(0),
            slow_calls: AtomicUsize::new(0),
        });
        let mut fuel = FuelCell::unlimited();
        let mut tls = 0i64;
        assert_eq!(
            compiled.run_entry(
                0,
                &[7, 1, 2, 3],
                &mem,
                &poll,
                &mut fuel,
                &mut tls,
                Arc::clone(&slow_bridge) as Arc<dyn KernelBridge>,
            ),
            Ok(vec![7321])
        );
        assert_eq!(slow_bridge.fast_calls.load(Ordering::Relaxed), 0);
        assert_eq!(slow_bridge.slow_calls.load(Ordering::Relaxed), 2);
    }

    #[test]
    fn freeze_trap_captures_canonical_frames() {
        let src = r#"
memory 16
func (i64) -> (i64) {
block 0 (n: i64) {
  r = call 1 (n)
  return r
}
}
func (i64) -> (i64) {
block 0 (n: i64) {
  vh = i32.const 1
  f = f64.convert_i64_s n
  v5 = i32.const 5
  vv = i32x4.splat v5
  z = i64.const 0
  done = i64.eq n z
  br_if done 1 (vh, f, vv) 2 (n, f, vv)
}
block 1 (vh: i32, f: f64, vv: v128) {
  a = i64.const 42
  c = call.cap 100 0 (i64) -> (i64) vh (a)
  fi = i64.trunc_f64_s f
  lane = i32x4.extract_lane 0 vv
  l64 = i64.extend_i32_s lane
  s1 = i64.add c fi
  s2 = i64.add s1 l64
  return s2
}
block 2 (n: i64, f: f64, vv: v128) {
  one = i64.const 1
  nm1 = i64.sub n one
  sub = call 1 (nm1)
  fi = i64.trunc_f64_s f
  lane = i32x4.extract_lane 0 vv
  l64 = i64.extend_i32_s lane
  s1 = i64.add sub fi
  s2 = i64.add s1 l64
  return s2
}
}
"#;
        let m = temen_text::parse_module(src).expect("parse");
        temen_verify::verify_module(&m).expect("verify");
        let compiled = compile_kernel_module_freezable(&m, BoundMode::DynamicVmCtx, true)
            .expect("compile freezable");
        let mem = KernelMemory::try_new(16, &[]).expect("mem");

        struct FreezeOnceBridge;
        impl KernelBridge for FreezeOnceBridge {
            fn on_poll(&self, _: u64, _: u32, _: &mut FuelCell) -> Result<PollOutcome, Trap> {
                Ok(PollOutcome::Freeze)
            }
            fn on_fuel_refill(&self, _: &mut FuelCell) -> Result<(), Trap> {
                Ok(())
            }
            fn futex_wait(
                &self,
                _: u64,
                _: i64,
                _: bool,
                _: i64,
                _: &mut FuelCell,
            ) -> Result<i32, BridgeErr> {
                Err(Trap::ThreadFault.into())
            }
            fn futex_notify(&self, _: u64, _: u32) -> Result<i32, Trap> {
                Err(Trap::ThreadFault)
            }
            fn thread_spawn(
                &self,
                _: u32,
                _: u32,
                _: i64,
                _: i64,
                _: &mut FuelCell,
            ) -> Result<i32, Trap> {
                Err(Trap::ThreadFault)
            }
            fn thread_join(&self, _: i32, _: &mut FuelCell) -> Result<(i64, i64), BridgeErr> {
                Err(Trap::ThreadFault.into())
            }
            fn fiber_new(&self, _: u32, _: i64) -> Result<i64, Trap> {
                Err(Trap::FiberFault)
            }
            fn fiber_resume(
                &self,
                _: i64,
                _: i64,
                _: bool,
                _: &mut FuelCell,
                _: &mut i64,
            ) -> Result<(i32, i64), BridgeErr> {
                Err(Trap::FiberFault.into())
            }
            fn fiber_suspend(&self, _: i64) -> Result<i64, BridgeErr> {
                Err(Trap::FiberFault.into())
            }
            fn cap_call(
                &self,
                _: i32,
                _: u32,
                _: u32,
                args: &[i64],
                _: &mut [i64],
                _: u32,
                _: &mut FuelCell,
                _: &mut i64,
            ) -> Result<BridgeCapOutcome, Trap> {
                Ok(BridgeCapOutcome::Freeze {
                    completed_results: Some(vec![args[0] + 10]),
                })
            }
        }

        let poll = AtomicU64::new(0);
        let mut fuel = FuelCell::unlimited();
        let mut tls = 0i64;
        let outcome = compiled.run_entry_with_table(
            0,
            &[3],
            &mem,
            &poll,
            &mut fuel,
            &mut tls,
            None,
            KernelGotHandle::NULL,
            Arc::new(FreezeOnceBridge),
        );
        let KernelRunOutcome::Frozen(captured) = outcome else {
            panic!("expected KernelRunOutcome::Frozen, got {outcome:?}");
        };
        // Call stack: func 0 -> func 1 (n=3) -> func 1 (n=2) -> func 1 (n=1) -> func 1 (n=0).
        assert_eq!(captured.frames.len(), 5);
        assert_eq!(captured.frames[0].func, 0);
        assert!(captured.frames[1..].iter().all(|fr| fr.func == 1));
        // Finalize with completed cap_call result injected into top frame (inst advances past call.cap).
        let snap = captured
            .into_context_frames_snap(
                temen_snapshot::runtime::ContextFramesKind::Root,
                false,
                None,
                |uid| (uid == 0).then_some(&m),
            )
            .expect("finalize FrameSnap");
        assert_eq!(snap.frames.len(), 5);
        assert_eq!(snap.frames[4].block, 1);
        assert_eq!(snap.frames[4].inst, 2); // advanced past `c = call.cap ...` (inst 1 -> 2)
    }

    #[test]
    fn freeze_ctx_exact_backward_liveness_3395() {
        use temen_ir::{BinOp, Func, Inst, IntTy, Module, Terminator, ValType};
        // Diamond CFG:
        //   b0 (v0: i32) -> defines v1=10, v2=20, v3=30; br_if v0 b1 else b2
        //   b1 (parent 0) -> uses v1; br b3
        //   b2 (parent 0) -> uses v2; br b3
        //   b3 (parent 0) -> returns v3
        let mut f = Func::new(vec![ValType::I32], vec![ValType::I64]);
        let t0 = f.br_if(0, 1, &[], 2, &[]);
        f.push_block(
            0,
            &[ValType::I32],
            &[Inst::ConstI64(10), Inst::ConstI64(20), Inst::ConstI64(30)],
            t0,
        );
        let t1 = f.br(3, &[]);
        f.push_block(
            0,
            &[],
            &[Inst::IntBin {
                ty: IntTy::I64,
                op: BinOp::Add,
                a: 1,
                b: 1,
            }],
            t1,
        );
        let t2 = f.br(3, &[]);
        f.push_block(
            0,
            &[],
            &[Inst::IntBin {
                ty: IntTy::I64,
                op: BinOp::Add,
                a: 2,
                b: 2,
            }],
            t2,
        );
        let r3 = f.push_vals(&[3]);
        f.push_block(0, &[], &[], Terminator::Return(r3));
        let mut m = Module::default();
        m.funcs.push(f);
        let fctx = FreezeCtx::new(&m, 0, &m.funcs[0]).expect("FreezeCtx");

        let collect_in = |bi: usize| {
            let mut v = Vec::new();
            fctx.for_each_live_in(bi, |val| v.push(val));
            v
        };
        let collect_out = |bi: usize| {
            let mut v = Vec::new();
            fctx.for_each_live_out(bi, |val| v.push(val));
            v
        };
        assert_eq!(collect_in(0), vec![]);
        assert_eq!(collect_out(0), vec![1, 2, 3]);
        // Sibling values `v2` and `v1` must NOT leak into the opposite branch.
        assert_eq!(collect_in(1), vec![1, 3]);
        assert_eq!(collect_out(1), vec![3]);
        assert_eq!(collect_in(2), vec![2, 3]);
        assert_eq!(collect_out(2), vec![3]);
        assert_eq!(collect_in(3), vec![3]);
        assert_eq!(collect_out(3), vec![]);
    }

    #[test]
    fn signature_dedup_trampolines_share_entries_and_replay_from_code_dir() {
        // 20 functions across only 2 distinct signatures: `(i64) -> (i64)` and `(i64, i64) -> (i64)`.
        let mut src = String::new();
        for i in 0..10 {
            src.push_str(&format!(
                "func (i64) -> (i64) {{\nblock 0 (v0: i64) {{\n  v1 = i64.const {i}\n  v2 = i64.add v0 v1\n  return v2\n}}\n}}\n"
            ));
        }
        for i in 0..10 {
            src.push_str(&format!(
                "func (i64, i64) -> (i64) {{\nblock 0 (v0: i64, v1: i64) {{\n  v2 = i64.add v0 v1\n  v3 = i64.const {i}\n  v4 = i64.add v2 v3\n  return v4\n}}\n}}\n"
            ));
        }
        let m = temen_text::parse_module(&src).expect("parse");

        let km_plain =
            compile_kernel_module_freezable(&m, BoundMode::DynamicVmCtx, false).expect("compile");
        let unique_plain: std::collections::HashSet<usize> = km_plain
            .sig_trampolines
            .iter()
            .map(|p| p.load(Ordering::Acquire) as usize)
            .collect();
        assert_eq!(
            unique_plain.len(),
            2,
            "20 functions across 2 signatures must share exactly 2 entry trampolines"
        );

        #[cfg(unix)]
        {
            let digest = temen_encode::digest256(&temen_encode::encode_module(&m));
            let path =
                std::env::temp_dir().join(format!("temen-jit-sig-tramps-{}", std::process::id()));
            let _ = std::fs::remove_dir_all(&path);
            let dir = crate::CodeDir::open(&path).expect("open");

            let km1 = compile_kernel_module_cached_with_opts(
                &m,
                BoundMode::DynamicVmCtx,
                false,
                false,
                Some(&dir),
                Some(digest),
            )
            .expect("cold compile");
            assert!(!km1.replayed_from_code_dir());
            let unique_tramps: std::collections::HashSet<usize> = km1
                .sig_trampolines
                .iter()
                .map(|p| p.load(Ordering::Acquire) as usize)
                .collect();
            assert_eq!(
                unique_tramps.len(),
                2,
                "20 functions across 2 signatures must share exactly 2 entry trampolines"
            );

            let km2 = compile_kernel_module_cached_with_opts(
                &m,
                BoundMode::DynamicVmCtx,
                false,
                false,
                Some(&dir),
                Some(digest),
            )
            .expect("cached replay");
            assert!(km2.replayed_from_code_dir());
            let unique_tramps2: std::collections::HashSet<usize> = km2
                .sig_trampolines
                .iter()
                .map(|p| p.load(Ordering::Acquire) as usize)
                .collect();
            assert_eq!(unique_tramps2.len(), 2);

            let mem = KernelMemory::empty();
            let poll = AtomicU64::new(0);
            for km in [&km1, &km2] {
                for i in 0..10u32 {
                    let mut fuel = FuelCell::unlimited();
                    let mut tls = 0i64;
                    let br: Arc<dyn KernelBridge> = Arc::new(StubBridge);
                    let out = km
                        .run_entry(i, &[100], &mem, &poll, &mut fuel, &mut tls, br)
                        .expect("run unary");
                    assert_eq!(out, vec![100 + i64::from(i)]);
                }
                for i in 0..10u32 {
                    let mut fuel = FuelCell::unlimited();
                    let mut tls = 0i64;
                    let br: Arc<dyn KernelBridge> = Arc::new(StubBridge);
                    let out = km
                        .run_entry(10 + i, &[40, 2], &mem, &poll, &mut fuel, &mut tls, br)
                        .expect("run binary");
                    assert_eq!(out, vec![42 + i64::from(i)]);
                }
            }
            let _ = std::fs::remove_dir_all(&path);
        }
    }

    #[test]
    fn fuel_sentinel_propagates_traps_across_nested_calls() {
        // func 0 calls func 1 directly; func 1 calls func 2 indirectly via `call.dyn`; func 2
        // divides by v0 (traps DivByZero when v0 == 0, returns 100/v0 otherwise).
        let src = "\
func (i64) -> (i64) {
block 0 (v0: i64) {
  v1 = call 1(v0)
  v2 = i64.const 1
  v3 = i64.add v1 v2
  return v3
}
}
func (i64) -> (i64) {
block 0 (v0: i64) {
  v1 = ref.func 2
  v2 = call.dyn (i64) -> (i64) v1 (v0)
  return v2
}
}
func (i64) -> (i64) {
block 0 (v0: i64) {
  v1 = i64.const 100
  v2 = i64.div_s v1 v0
  return v2
}
}
";
        let m = temen_text::parse_module(src).expect("parse");
        for freezable in [false, true] {
            let km = compile_kernel_module_freezable(&m, BoundMode::DynamicVmCtx, freezable)
                .expect("compile");
            let mem = KernelMemory::empty();
            let poll = AtomicU64::new(0);

            // Normal return: `100 / 4 + 1 == 26` and metered fuel decrements by 3 function entries.
            let mut fuel = FuelCell::metered(10);
            let mut tls = 0i64;
            let br: Arc<dyn KernelBridge> = Arc::new(StubBridge);
            let out = km
                .run_entry(0, &[4], &mem, &poll, &mut fuel, &mut tls, br)
                .expect("normal return");
            assert_eq!(out, vec![26]);
            assert_eq!(fuel.remaining, 7);

            // Exact zero fuel on return (fuel == 3 for 3 entries) must still succeed cleanly!
            let mut fuel_exact = FuelCell::metered(3);
            let mut tls = 0i64;
            let br: Arc<dyn KernelBridge> = Arc::new(StubBridge);
            let out_exact = km
                .run_entry(0, &[5], &mem, &poll, &mut fuel_exact, &mut tls, br)
                .expect("exact zero fuel return must not trip negative sentinel");
            assert_eq!(out_exact, vec![21]);
            assert_eq!(fuel_exact.remaining, 0);

            // Trap propagation: v0 == 0 traps DivByZero through both CallIndirect and Call.
            let mut fuel_trap = FuelCell::metered(10);
            let mut tls = 0i64;
            let br: Arc<dyn KernelBridge> = Arc::new(StubBridge);
            let err = km
                .run_entry(0, &[0], &mem, &poll, &mut fuel_trap, &mut tls, br)
                .expect_err("div by zero must propagate through sentinel");
            assert_eq!(err, Trap::DivByZero);
            assert_eq!(fuel_trap.remaining, 7);
        }
    }

    #[test]
    fn lazy_compiles_only_called_functions_direct_indirect_and_tail() {
        // func 0: calls func 1 (direct), func 2 (call.dyn), tail-calls func 3 (return_call).
        // func 1: self-recursive countdown (tests direct self-call in lazy mode).
        // func 2: leaf helper called via call.dyn.
        // func 3: tail-call target.
        // func 4, func 5: uncalled (func 5 also has incompatible signature for bad call.dyn test).
        let src = "\
func (i64, i32) -> (i64) {
block 0 (vx: i64, vidx: i32) {
  v1 = call 1(vx)
  v2 = call.dyn (i64) -> (i64) vidx (v1)
  return_call 3(v2)
}
}
func (i64) -> (i64) {
block 0 (vn: i64) {
  vz = i64.const 0
  vdone = i64.le_s vn vz
  br_if vdone 1 () 2 (vn)
}
block 1 () {
  vr = i64.const 0
  return vr
}
block 2 (vk: i64) {
  v1 = i64.const 1
  vdec = i64.sub vk v1
  vsub = call 1(vdec)
  vsum = i64.add vsub vk
  return vsum
}
}
func (i64) -> (i64) {
block 0 (vx: i64) {
  vk = i64.const 2
  vr = i64.mul vx vk
  return vr
}
}
func (i64) -> (i64) {
block 0 (vx: i64) {
  vk = i64.const 7
  vr = i64.add vx vk
  return vr
}
}
func (i64) -> (i64) {
block 0 (vx: i64) {
  vk = i64.const 999
  vr = i64.add vx vk
  return vr
}
}
func (i32) -> (i32) {
block 0 (vx: i32) {
  return vx
}
}
";
        let m = temen_text::parse_module(src).expect("parse");
        temen_verify::verify_module(&m).expect("verify");

        for bound_mode in [BoundMode::DynamicVmCtx, BoundMode::BakedImmediate] {
            for freezable in [false, true] {
                let km = compile_kernel_module_with_opts(
                    &m,
                    KernelCompileOpts {
                        bound_mode,
                        freezable,
                        lazy: true,
                        ..Default::default()
                    },
                )
                .expect("lazy compile");
                assert!(km.is_lazy());
                assert_eq!(km.lazy_compiled_count(), 0);
                for rec in km.own_records.iter() {
                    assert!(rec.load_code().is_null());
                }

                let mem = KernelMemory::empty();
                let poll = AtomicU64::new(0);

                // First call: sum(1..=5)=15 -> *2=30 -> +7=37; compiles only funcs 0, 1, 2, 3.
                let mut fuel = FuelCell::metered(1_000);
                let mut tls = 0i64;
                let br: Arc<dyn KernelBridge> = Arc::new(StubBridge);
                let out = km
                    .run_entry(0, &[5, 2], &mem, &poll, &mut fuel, &mut tls, br)
                    .expect("first lazy run");
                assert_eq!(out, vec![37]);
                assert_eq!(km.lazy_compiled_count(), 4);
                assert!(km.own_records[4].load_code().is_null());
                assert!(km.own_records[5].load_code().is_null());

                // Second call: steady-state hit, zero additional compiles.
                let mut fuel2 = FuelCell::metered(1_000);
                let mut tls2 = 0i64;
                let br2: Arc<dyn KernelBridge> = Arc::new(StubBridge);
                let out2 = km
                    .run_entry(0, &[6, 2], &mem, &poll, &mut fuel2, &mut tls2, br2)
                    .expect("second lazy run");
                assert_eq!(out2, vec![49]);
                assert_eq!(km.lazy_compiled_count(), 4);

                // Wrong signature on call.dyn (func 5 is (i32)->(i32)): must trap without compiling func 5.
                let mut fuel3 = FuelCell::metered(1_000);
                let mut tls3 = 0i64;
                let br3: Arc<dyn KernelBridge> = Arc::new(StubBridge);
                let err = km
                    .run_entry(0, &[3, 5], &mem, &poll, &mut fuel3, &mut tls3, br3)
                    .expect_err("wrong sig must trap");
                assert_eq!(err, Trap::IndirectCallType);
                assert_eq!(km.lazy_compiled_count(), 4);
                assert!(km.own_records[5].load_code().is_null());
            }
        }
    }

    #[cfg(not(loom))]
    #[test]
    fn lazy_concurrent_multi_thread_compilation() {
        const CHAIN: usize = 16;
        let mut src = String::new();
        for i in 0..CHAIN {
            if i + 1 == CHAIN {
                src.push_str(
                    "func (i64) -> (i64) {\nblock 0 (vx: i64) {\n  v1 = i64.const 1\n  vr = i64.add vx v1\n  return vr\n}\n}\n",
                );
            } else {
                src.push_str(&format!(
                    "func (i64) -> (i64) {{\nblock 0 (vx: i64) {{\n  v1 = i64.const 1\n  vn = i64.add vx v1\n  vr = call {}(vn)\n  return vr\n}}\n}}\n",
                    i + 1
                ));
            }
        }
        // Uncalled tail function.
        src.push_str("func (i64) -> (i64) {\nblock 0 (vx: i64) {\n  return vx\n}\n}\n");

        let m = temen_text::parse_module(&src).expect("parse");
        temen_verify::verify_module(&m).expect("verify");
        let km = Arc::new(compile_kernel_module_lazy(&m, BoundMode::DynamicVmCtx).expect("lazy"));
        assert_eq!(km.lazy_compiled_count(), 0);

        let barrier = Arc::new(std::sync::Barrier::new(4));
        let mut handles = Vec::new();
        for t in 0..4i64 {
            let km = Arc::clone(&km);
            let barrier = Arc::clone(&barrier);
            handles.push(std::thread::spawn(move || {
                let mem = KernelMemory::empty();
                let poll = AtomicU64::new(0);
                let mut fuel = FuelCell::metered(10_000);
                let mut tls = 0i64;
                let br: Arc<dyn KernelBridge> = Arc::new(StubBridge);
                barrier.wait();
                let out = km
                    .run_entry(0, &[t * 10], &mem, &poll, &mut fuel, &mut tls, br)
                    .expect("concurrent lazy run");
                assert_eq!(out, vec![t * 10 + CHAIN as i64]);
            }));
        }
        for h in handles {
            h.join().expect("thread join");
        }
        assert_eq!(km.lazy_compiled_count(), CHAIN);
        assert!(km.own_records[CHAIN].load_code().is_null());
    }

    #[cfg(target_pointer_width = "64")]
    #[test]
    fn trailing_guard_64k_and_u32_8gib_elision_validate_and_run() {
        assert!(
            mem::trailing_guard() >= 64 << 10,
            "64-bit trailing guard must cover 64 KiB offsets (#3412)"
        );
        // Wasm32-style module: ExtendI32U addresses with static offsets inside (40_000) and above
        // (100_000) the 64 KiB trailing guard.
        let src = "\
memory 17
func (i32, i64) -> (i64) {
block 0 (vi: i32, vv: i64) {
  va = i64.extend_i32_u vi
  i64.store va vv offset=40000
  v1 = i64.load va offset=40000
  i64.store va v1 offset=100000
  v2 = i64.load va offset=100000
  return v2
}
}
";
        let m = temen_text::parse_module(src).expect("parse");
        temen_verify::verify_module(&m).expect("verify");
        assert!(module_uses_u32_mem_addrs(&m));

        let km = compile_kernel_module_with_opts(
            &m,
            KernelCompileOpts {
                bound_mode: BoundMode::DynamicVmCtx,
                freezable: false,
                min_reserved_log2: Some(GUARDED_U32_RESERVED_LOG2),
                ..Default::default()
            },
        )
        .expect("compile with 8 GiB guarded reservation");
        assert_eq!(km.min_reserved, 1u64 << GUARDED_U32_RESERVED_LOG2);

        let poll = AtomicU64::new(0);
        // Fail-closed: a window with smaller reservation (< 8 GiB) is rejected at entry.
        let small_mem = KernelMemory::try_new(17, &[]).expect("small mem");
        let mut fuel = FuelCell::metered(1_000);
        let mut tls = 0i64;
        let err = km
            .run_entry(
                0,
                &[0, 42],
                &small_mem,
                &poll,
                &mut fuel,
                &mut tls,
                Arc::new(StubBridge),
            )
            .expect_err("must reject undersized reservation");
        assert_eq!(err, Trap::MemoryFault);

        // With 8 GiB reservation: in-bounds access succeeds, OOB access faults via guard page.
        let big_mem =
            KernelMemory::try_new_growable(17, GUARDED_U32_RESERVED_LOG2, &[]).expect("8 GiB");
        let mut fuel = FuelCell::metered(1_000);
        let mut tls = 0i64;
        let out = km
            .run_entry(
                0,
                &[64, 0x1234_5678],
                &big_mem,
                &poll,
                &mut fuel,
                &mut tls,
                Arc::new(StubBridge),
            )
            .expect("in-bounds u32 elided access");
        assert_eq!(out, vec![0x1234_5678]);

        // OOB: 200_000 + 100_000 > 131_072 (1 << 17) must fault into guard region.
        let mut fuel = FuelCell::metered(1_000);
        let mut tls = 0i64;
        let oob = km
            .run_entry(
                0,
                &[200_000, 1],
                &big_mem,
                &poll,
                &mut fuel,
                &mut tls,
                Arc::new(StubBridge),
            )
            .expect_err("OOB u32 elided access must fault");
        assert_eq!(oob, Trap::MemoryFault);
    }

    #[test]
    fn flat_call_dyn_standalone_module_runs_and_traps_on_mismatch() {
        let src = "\
func (i32, i64) -> (i64) {
block 0 (vidx: i32, vx: i64) {
  vr = call.dyn (i64) -> (i64) vidx (vx)
  return vr
}
}
func (i32, i64) -> (i64) {
block 0 (vidx: i32, vx: i64) {
  return_call.dyn (i64) -> (i64) vidx (vx)
}
}
func (i64) -> (i64) {
block 0 (vx: i64) {
  vk = i64.const 11
  vr = i64.add vx vk
  return vr
}
}
";
        let m = temen_text::parse_module(src).expect("parse");
        temen_verify::verify_module(&m).expect("verify");
        assert!(!module_may_have_pic_callees(&m, false, 0));
        assert!(module_may_have_pic_callees(&m, false, 1));
        let km = compile_kernel_module_freezable(&m, BoundMode::DynamicVmCtx, false)
            .expect("compile standalone flat call.dyn");
        let mem = KernelMemory::empty();
        let poll = AtomicU64::new(0);

        for entry in [0u32, 1u32] {
            let mut fuel = FuelCell::metered(1_000);
            let mut tls = 0i64;
            let out = km
                .run_entry(
                    entry,
                    &[2, 31],
                    &mem,
                    &poll,
                    &mut fuel,
                    &mut tls,
                    Arc::new(StubBridge),
                )
                .expect("flat call.dyn");
            assert_eq!(out, vec![42]);

            let mut fuel_bad = FuelCell::metered(1_000);
            let mut tls_bad = 0i64;
            let err = km
                .run_entry(
                    entry,
                    &[0, 31],
                    &mem,
                    &poll,
                    &mut fuel_bad,
                    &mut tls_bad,
                    Arc::new(StubBridge),
                )
                .expect_err("type mismatch must trap");
            assert_eq!(err, Trap::IndirectCallType);
        }
    }

    #[cfg(not(loom))]
    #[test]
    fn wire_backed_lazy_compile_skips_uncalled_ast_and_runs() {
        const TOTAL: usize = 64;
        const LIVE_CHAIN: usize = 6;
        let mut src = String::from("memory 17\n");
        for i in 0..TOTAL {
            if i + 1 < LIVE_CHAIN {
                src.push_str(&format!(
                    "func (i64) -> (i64) {{\nblock 0 (vx: i64) {{\n  vk = i64.const 1\n  vn = i64.add vx vk\n  vr = call {} (vn)\n  return vr\n}}\n}}\n",
                    i + 1
                ));
            } else if i + 1 == LIVE_CHAIN {
                src.push_str(
                    "func (i64) -> (i64) {\nblock 0 (vx: i64) {\n  va = i64.const 65536\n  i64.store va vx\n  vl = i64.load va\n  vk = i64.const 10\n  vr = i64.add vl vk\n  return vr\n}\n}\n",
                );
            } else {
                src.push_str(&format!(
                    "func (i64) -> (i64) {{\nblock 0 (vx: i64) {{\n  vk = i64.const {}\n  vr = i64.add vx vk\n  return vr\n}}\n}}\n",
                    i + 100
                ));
            }
        }
        let m = temen_text::parse_module(&src).expect("parse");
        temen_verify::verify_module(&m).expect("verify");
        let wire: Arc<[u8]> = temen_encode::encode_module(&m).into();

        // Fail-closed: corrupt wire bytes must be rejected before compiling anything.
        let mut bad_wire = wire.to_vec();
        bad_wire.truncate(bad_wire.len() / 2);
        assert!(
            compile_kernel_module_from_wire(
                bad_wire.into(),
                KernelCompileOpts {
                    lazy: true,
                    ..Default::default()
                },
            )
            .is_err(),
            "truncated wire bytes must fail closed"
        );

        let km = compile_kernel_module_from_wire(
            Arc::clone(&wire),
            KernelCompileOpts {
                bound_mode: BoundMode::DynamicVmCtx,
                freezable: false,
                lazy: true,
                ..Default::default()
            },
        )
        .expect("wire-backed lazy compile");
        assert!(
            km.source_module.is_none(),
            "wire-backed compile must not retain full AST"
        );
        assert!(km.is_lazy());
        assert_eq!(km.lazy_compiled_count(), 0);

        let mem = KernelMemory::try_new(17, &[]).expect("mem");
        let poll = AtomicU64::new(0);
        let mut fuel = FuelCell::metered(10_000);
        let mut tls = 0i64;
        let out = km
            .run_entry(
                0,
                &[27],
                &mem,
                &poll,
                &mut fuel,
                &mut tls,
                Arc::new(StubBridge),
            )
            .expect("wire-backed run");
        // 27 + (LIVE_CHAIN - 1) + 10 = 27 + 5 + 10 = 42.
        assert_eq!(out, vec![42]);
        assert_eq!(km.lazy_compiled_count(), LIVE_CHAIN);
        for dead in LIVE_CHAIN..TOTAL {
            assert!(
                km.own_records[dead].load_code().is_null(),
                "dead func {dead} must not be decoded or compiled"
            );
        }
    }

    fn make_aarch64_isa(triple: &str) -> std::sync::Arc<dyn cranelift_codegen::isa::TargetIsa> {
        use cranelift_codegen::settings::{self, Configurable};
        let mut sb = settings::builder();
        sb.set("is_pic", "false").unwrap();
        sb.set("preserve_frame_pointers", "true").unwrap();
        sb.set("opt_level", "speed").unwrap();
        sb.set("enable_probestack", "false").unwrap();
        sb.set("enable_verifier", "true").unwrap();
        let flags = settings::Flags::new(sb);
        let mut isa_b =
            cranelift_codegen::isa::lookup_by_name(triple).expect("arm64 backend enabled");
        if triple.contains("apple") {
            // Match `cranelift-native` on real Apple Silicon hardware (macos-latest).
            for feat in [
                "has_lse",
                "has_pauth",
                "has_fp16",
                "sign_return_address",
                "sign_return_address_with_bkey",
            ] {
                isa_b.enable(feat).unwrap();
            }
        }
        isa_b.finish(flags).expect("valid aarch64 ISA")
    }

    fn check_module_aarch64(
        m: &IrModule,
        isa: &dyn cranelift_codegen::isa::TargetIsa,
        bound_mode: BoundMode,
        demand_paged: bool,
        freezable: bool,
    ) -> Vec<Vec<crate::validate::common::Finding>> {
        check_unit_aarch64(m, false, isa, bound_mode, demand_paged, freezable)
    }

    fn check_unit_aarch64(
        m: &IrModule,
        is_pic: bool,
        isa: &dyn cranelift_codegen::isa::TargetIsa,
        bound_mode: BoundMode,
        demand_paged: bool,
        freezable: bool,
    ) -> Vec<Vec<crate::validate::common::Finding>> {
        capture_unit_aarch64(m, is_pic, isa, bound_mode, demand_paged, freezable, None)
            .into_iter()
            .map(|cap| match cap {
                None => Vec::new(),
                Some(cap) => {
                    let guest = cap.guest();
                    let frame = crate::validate::Frame {
                        stack_args: cap.contract.and_then(|c| c.pops),
                        sret_results: cap.sret_results,
                    };
                    crate::validate::aarch64::check(
                        &cap.code,
                        &cap.relocs,
                        crate::validate::Entry::Guest(&guest),
                        frame,
                    )
                }
            })
            .collect()
    }

    fn capture_unit_aarch64(
        m: &IrModule,
        is_pic: bool,
        isa: &dyn cranelift_codegen::isa::TargetIsa,
        bound_mode: BoundMode,
        demand_paged: bool,
        freezable: bool,
        min_reserved_log2: Option<u8>,
    ) -> Vec<Option<crate::validate::CapturedFn>> {
        use cranelift_module::{ModuleDeclarations, ModuleReloc};
        let c_cc = isa.default_call_conv();
        let mut decls = ModuleDeclarations::default();
        let mut decl_host = |name: &str| -> FuncId {
            let sig =
                kernel_thunk_sig(name, c_cc).unwrap_or_else(|| panic!("unknown thunk {name}"));
            decls
                .declare_function(name, Linkage::Import, &sig)
                .expect("declare host")
                .0
        };
        let host = HostThunks {
            fuel_refill: decl_host("krt_fuel_refill"),
            freeze_begin_frame: decl_host("krt_freeze_begin_frame"),
            freeze_frame: decl_host("krt_freeze_frame"),
            futex_wait: decl_host("krt_futex_wait"),
            futex_notify: decl_host("krt_futex_notify"),
            thread_spawn: decl_host("krt_thread_spawn"),
            thread_join: decl_host("krt_thread_join"),
            fiber_new: decl_host("krt_fiber_new"),
            fiber_resume: decl_host("krt_fiber_resume"),
            fiber_suspend: decl_host("krt_fiber_suspend"),
            cap_call: decl_host("krt_cap_call"),
            cap_call_r: decl_host("krt_cap_call_r"),
            mem_copy: decl_host("krt_mem_copy"),
            mem_fill: decl_host("krt_mem_fill"),
            page_miss: decl_host("krt_page_miss"),
            lazy_compile: decl_host("krt_lazy_compile"),
            #[cfg(setjmp_rt)]
            setjmp_slot: decl_host("krt_setjmp_slot"),
            #[cfg(setjmp_rt)]
            setjmp_leave: decl_host("krt_setjmp_leave"),
            #[cfg(setjmp_rt)]
            longjmp: decl_host("krt_longjmp"),
            #[cfg(setjmp_rt)]
            setjmp: decl_host("krt_libc_setjmp"),
            trap_capture: Some(decl_host("krt_trap_capture")),
        };

        let mut func_ids = Vec::with_capacity(m.funcs.len());
        let mut type_ids = Vec::with_capacity(m.funcs.len());
        for (idx, f) in m.funcs.iter().enumerate() {
            let sig = kernel_sig(&f.params, &f.results).expect("sig");
            let (id, _) = decls
                .declare_function(&format!("kf_{idx}"), Linkage::Local, &sig)
                .expect("declare guest");
            func_ids.push(id);
            type_ids.push(TypeId::of_sig(&f.params, &f.results));
        }

        let baked_reserved: u64 = m
            .memory
            .as_ref()
            .and_then(|mem| 1u64.checked_shl(u32::from(mem.size_log2)))
            .unwrap_or(0);
        let table_len = m.funcs.len().max(1).next_power_of_two();
        let demand_pages: u64 = if demand_paged {
            let page = mem::page_size() as u64;
            m.memory.as_ref().map_or(0, |mc| {
                1u64.checked_shl(u32::from(mc.size_log2))
                    .unwrap_or(0)
                    .div_ceil(page)
            })
        } else {
            0
        };

        let pic_info =
            is_pic.then(|| PicLowerInfo::from_layout(temen_ir::PicLayout::from_module(m)));
        let contracts = kernel_callee_contracts_for(&decls, crate::validate::Arch::Aarch64);
        let callee = |id: u32| contracts.get(id as usize).copied().flatten();
        let type_contracts =
            kernel_type_contracts_for(m, &type_ids, crate::validate::Arch::Aarch64)
                .expect("type contracts");
        let pic_call_sigs: Vec<u32> = if let Some(ref pi) = pic_info {
            pi.layout
                .call_syms
                .iter()
                .map(|&imp_idx| {
                    let ft = m.import_op_sig(imp_idx, 0).expect("pic import sig");
                    let hash = TypeId::of_func_type(ft).0;
                    type_contracts
                        .hashes
                        .iter()
                        .position(|&h| h == hash)
                        .expect("pic sig hash") as u32
                })
                .collect()
        } else {
            Vec::new()
        };
        let min_reserved = if is_pic {
            0
        } else {
            let override_bytes = min_reserved_log2
                .filter(|_| m.memory.is_some())
                .map(|l| 1u64 << l.min(40))
                .unwrap_or(0);
            baked_reserved.max(override_bytes)
        };
        let window = m.memory.as_ref().map(|_| crate::validate::WindowLayout {
            mask: baked_reserved.saturating_sub(1),
            guard_offset: baked_reserved.max(mem::page_size() as u64),
            min_reserved,
            pages: demand_pages,
        });
        let abi = crate::validate::Abi::Kernel {
            dynamic_window: bound_mode == BoundMode::DynamicVmCtx,
        };
        let got_owned = pic_info.as_ref().map(|pi| {
            (
                pi.layout.total_bytes(),
                pi.layout.call_syms_byte_start(),
                pic_call_sigs.clone(),
            )
        });

        let mut ctx = cranelift_codegen::Context::new();
        let mut fb_ctx = FunctionBuilderContext::new();
        let mut ctrl = cranelift_codegen::control::ControlPlane::default();
        let mut captured = Vec::with_capacity(m.funcs.len());

        for (idx, f) in m.funcs.iter().enumerate() {
            ctx.clear();
            ctx.func.signature = kernel_sig(&f.params, &f.results).expect("sig");
            ctx.func.name = cranelift_codegen::ir::UserFuncName::user(0, func_ids[idx].as_u32());
            let local_thunks = LocalThunks {
                fuel_refill: declare_func_in_func_ro(&decls, host.fuel_refill, &mut ctx.func),
                freeze_begin_frame: declare_func_in_func_ro(
                    &decls,
                    host.freeze_begin_frame,
                    &mut ctx.func,
                ),
                freeze_frame: declare_func_in_func_ro(&decls, host.freeze_frame, &mut ctx.func),
                futex_wait: declare_func_in_func_ro(&decls, host.futex_wait, &mut ctx.func),
                futex_notify: declare_func_in_func_ro(&decls, host.futex_notify, &mut ctx.func),
                thread_spawn: declare_func_in_func_ro(&decls, host.thread_spawn, &mut ctx.func),
                thread_join: declare_func_in_func_ro(&decls, host.thread_join, &mut ctx.func),
                fiber_new: declare_func_in_func_ro(&decls, host.fiber_new, &mut ctx.func),
                fiber_resume: declare_func_in_func_ro(&decls, host.fiber_resume, &mut ctx.func),
                fiber_suspend: declare_func_in_func_ro(&decls, host.fiber_suspend, &mut ctx.func),
                cap_call: declare_func_in_func_ro(&decls, host.cap_call, &mut ctx.func),
                cap_call_r: declare_func_in_func_ro(&decls, host.cap_call_r, &mut ctx.func),
                mem_copy: declare_func_in_func_ro(&decls, host.mem_copy, &mut ctx.func),
                mem_fill: declare_func_in_func_ro(&decls, host.mem_fill, &mut ctx.func),
                page_miss: declare_func_in_func_ro(&decls, host.page_miss, &mut ctx.func),
                lazy_compile: declare_func_in_func_ro(&decls, host.lazy_compile, &mut ctx.func),
                #[cfg(setjmp_rt)]
                setjmp_slot: declare_func_in_func_ro(&decls, host.setjmp_slot, &mut ctx.func),
                #[cfg(setjmp_rt)]
                setjmp_leave: declare_func_in_func_ro(&decls, host.setjmp_leave, &mut ctx.func),
                #[cfg(setjmp_rt)]
                longjmp: declare_func_in_func_ro(&decls, host.longjmp, &mut ctx.func),
                #[cfg(setjmp_rt)]
                setjmp: declare_func_in_func_ro(&decls, host.setjmp, &mut ctx.func),
                trap_capture: host
                    .trap_capture
                    .map(|id| declare_func_in_func_ro(&decls, id, &mut ctx.func)),
            };
            let local_funcs = declare_direct_callees(&decls, f, &func_ids, &mut ctx.func, None);
            match lower_func(
                m,
                idx as u32,
                f,
                &local_funcs,
                &local_thunks,
                bound_mode,
                baked_reserved,
                min_reserved,
                demand_pages,
                0,
                None,
                pic_info.as_ref(),
                None,
                None,
                freezable,
                false,
                pic_info.is_some(),
                &mut ctx.func,
                &mut fb_ctx,
            ) {
                Ok(()) => {}
                #[cfg(not(setjmp_rt))]
                Err(KernelCompileError::Unsupported(op))
                    if op.contains("setjmp") || op.contains("longjmp") =>
                {
                    captured.push(None);
                    continue;
                }
                Err(e) => panic!("func {idx}: lower_func failed: {e:?}"),
            }

            ctx.compile(isa, &mut ctrl)
                .unwrap_or_else(|e| panic!("func {idx}: compile failed: {e:?}"));
            let code = ctx.take_compiled_code().expect("compiled code");
            let mod_relocs: Vec<ModuleReloc> = code
                .buffer
                .relocs()
                .iter()
                .map(|r| ModuleReloc::from_mach_reloc(r, &ctx.func, func_ids[idx]))
                .collect();
            let checked_relocs = crate::validate::relocs_for(
                &mod_relocs,
                &callee,
                c_cc,
                crate::validate::Arch::Aarch64,
            );
            captured.push(Some(crate::validate::CapturedFn {
                code: code.code_buffer().to_vec(),
                relocs: checked_relocs,
                sret_results: uses_sret(&f.results).then_some(f.results.len() as u32),
                abi,
                window,
                table: table_len as u64,
                types: type_contracts.contracts.clone(),
                own: type_contracts.own.clone(),
                type_hashes: type_contracts.hashes.clone(),
                contract: callee(func_ids[idx].as_u32()),
                got: got_owned.clone(),
            }));
        }
        captured
    }

    /// #2642 — cross-compile REAL `kernel_engine::lower_func` output (real `.temen` binaries +
    /// kitchen-sink IR covering `call.dyn`, `return_call`, `sret`, `> 8` args, `DynamicVmCtx`,
    /// `BakedImmediate`, `demand_pages`, `freezable`, `setjmp`/`longjmp`, `v128`, `atomic`,
    /// `br_table`, `mem.copy`/`mem.fill`, `cap.call`, and float libcalls) to both
    /// `aarch64-unknown-linux-gnu` AND `aarch64-apple-darwin` and validate every emitted function
    /// through `validate::aarch64::check`.
    #[test]
    fn aarch64_real_kernel_modules_validate_clean() {
        use std::path::PathBuf;

        fn validate_module_aarch64(
            label: &str,
            m: &IrModule,
            isa: &dyn cranelift_codegen::isa::TargetIsa,
            bound_mode: BoundMode,
            demand_paged: bool,
            freezable: bool,
        ) -> usize {
            let per_fn = check_module_aarch64(m, isa, bound_mode, demand_paged, freezable);
            for (idx, findings) in per_fn.iter().enumerate() {
                assert!(
                    findings.is_empty(),
                    "{label} ({}) func {idx} rejected: {findings:?}",
                    isa.triple()
                );
            }
            per_fn.len()
        }

        // 1. Kitchen-sink synthetic IR covering call.dyn, return_call, return_call.dyn, sret,
        //    >8 params, v128 SIMD, float libcalls, atomics, mem.copy/fill, br_table, call.cap.
        let kitchen_sink = r#"
memory 16
func (i64, i64) -> (i64) {
block 0 (va: i64, vb: i64) {
  vc = i64.add va vb
  return vc
}
}
func (i64, i64, i64, i64, i64, i64, i64, i64) -> (i64) {
block 0 (v0: i64, v1: i64, v2: i64, v3: i64, v4: i64, v5: i64, v6: i64, v7: i64) {
  vs0 = i64.add v0 v1
  vs1 = i64.add v2 v3
  vs2 = i64.add v4 v5
  vs3 = i64.add v6 v7
  vs4 = i64.add vs0 vs1
  vs5 = i64.add vs2 vs3
  vs = i64.add vs4 vs5
  return vs
}
}
func (i64) -> (i64, i64, i64, i64, i64, i64) {
block 0 (vx: i64) {
  v1 = i64.const 1
  va = i64.add vx v1
  vb = i64.add va v1
  vc = i64.add vb v1
  vd = i64.add vc v1
  ve = i64.add vd v1
  return vx va vb vc vd ve
}
}
func (i32, i64, f64, i32) -> (i64) {
block 0 (vidx: i32, vaddr: i64, vf: f64, vcap: i32) {
  vf1 = f64.ceil vf
  vf2 = f64.floor vf1
  vf3 = f64.sqrt vf2
  vi = i64.trunc_sat_f64_s vf3
  vref = ref.func 0
  vdyn = call.dyn (i64, i64) -> (i64) vidx (vaddr, vi)
  v0, v1, v2, v3, v4, v5 = call 2 (vdyn)
  vsum = call 1 (v0, v1, v2, v3, v4, v5, vaddr, vdyn)
  vlen = i64.const 16
  vval = i32.const 42
  mem.fill vaddr vval vlen
  vdst = i64.add vaddr vlen
  mem.copy vdst vaddr vlen
  va = i64.atomic.rmw.add vaddr vsum
  vvec = v128.load vaddr offset=0
  vvec2 = i64x2.add vvec vvec
  v128.store vdst vvec2 offset=0
  vcap_res = call.cap 1 0 (i64, i64) -> (i64) vcap (vaddr, va)
  vtot = i64.add va vcap_res
  return vtot
}
}
func (i64, i64) -> (i64) {
block 0 (va: i64, vb: i64) {
  return_call 0 (va, vb)
}
}
func (i64, i64, i64, i64, i64, i64, i64, i64) -> (i64) {
block 0 (v0: i64, v1: i64, v2: i64, v3: i64, v4: i64, v5: i64, v6: i64, v7: i64) {
  return_call 1 (v0, v1, v2, v3, v4, v5, v6, v7)
}
}
func (i32, i64, i64) -> (i64) {
block 0 (vidx: i32, va: i64, vb: i64) {
  return_call.dyn (i64, i64) -> (i64) vidx (va, vb)
}
}
func () -> (i32) {
block 0 () {
  v0 = i32.const 0
  vz = i64.extend_i32_s v0
  vr = i32.load vz offset=0
  return vr
}
}
"#;
        let ks_mod = temen_text::parse_module(kitchen_sink).expect("parse kitchen_sink");
        temen_verify::verify_module(&ks_mod).expect("verify kitchen_sink");

        let isas = [
            make_aarch64_isa("aarch64-unknown-linux-gnu"),
            make_aarch64_isa("aarch64-apple-darwin"),
        ];
        let mut total_funcs = 0usize;
        for isa in &isas {
            total_funcs += validate_module_aarch64(
                "kitchen_sink/baked",
                &ks_mod,
                &**isa,
                BoundMode::BakedImmediate,
                false,
                false,
            );
            total_funcs += validate_module_aarch64(
                "kitchen_sink/dynamic",
                &ks_mod,
                &**isa,
                BoundMode::DynamicVmCtx,
                false,
                false,
            );
            total_funcs += validate_module_aarch64(
                "kitchen_sink/demand_paged",
                &ks_mod,
                &**isa,
                BoundMode::DynamicVmCtx,
                true,
                false,
            );
            total_funcs += validate_module_aarch64(
                "kitchen_sink/freezable",
                &ks_mod,
                &**isa,
                BoundMode::BakedImmediate,
                false,
                true,
            );
            total_funcs += validate_module_aarch64(
                "kitchen_sink/dynamic_freezable",
                &ks_mod,
                &**isa,
                BoundMode::DynamicVmCtx,
                false,
                true,
            );
        }

        // 1b. Regression cases from Apple Silicon CI and 6,000-module `irgen` sweep:
        //     - constant `call.dyn` indices (1 and 255) folding `fn_table_mask`,
        //     - negative-i64 (`>= 2^63` unsigned) constant `atomic.cmpxchg` with offset,
        //     - large-const `store` with offset (Cranelift `(mem_base + off) + mem_guard`),
        //     - `i32.reinterpret_f32` (`umov`) clobbering `x2` before `br_table` + `call.cap`.
        let mut const_dyn = temen_text::parse_module(
            "memory 16\n\
             func (i32, i32) -> (i32) {\n\
             block 0 (v0: i32, v1: i32) {\n\
               v2 = i32.const 1\n\
               v3 = call.dyn (i32, i32) -> (i32) v2 (v0, v1)\n\
               v4 = i32.const 255\n\
               v5 = call.dyn (i32, i32) -> (i32) v4 (v3, v1)\n\
               v6 = i64.const 5584296117915247494\n\
               i64.store16 v6 v6 offset=202\n\
               v7 = i64.const -5999515549034032608\n\
               v8 = i64.const -8\n\
               v9 = i64.and v7 v8\n\
               v10 = i64.atomic.cmpxchg v9 v9 v8 offset=112\n\
               v11 = i64.const 122880\n\
               i64.atomic.store v11 v8 offset=88\n\
               return v5\n\
             }\n\
             }\n\
             func () -> (i64) {\n\
             block 0 () {\n\
               atomic.fence.release\n\
               v0 = f32.const -5.8657293\n\
               br 1(v0)\n\
             }\n\
             block 1 (v0: f32) {\n\
               v1 = i32.reinterpret_f32 v0\n\
               br_table v1 [2(v1), 2(v1)] 2(v1)\n\
             }\n\
             block 2 (v0: i32) {\n\
               v1 = i64.extend_i32_u v0\n\
               v2, v3 = call.cap 97 49 (i64, i32) -> (i32, i64) v0(v1, v0)\n\
               return v1\n\
             }\n\
             }\n",
        )
        .expect("parse const_dyn");
        // Exercise `offset = u64::MAX` (`need` overflow -> `[mem_base, mem_guard]` with width 8 & 16,
        // as in `spec_mem` and `spec_simd`).
        let mut b0_insts = const_dyn.funcs[0]
            .insts_of(&const_dyn.funcs[0].blocks[0])
            .to_vec();
        b0_insts.push(Inst::Load {
            op: temen_ir::LoadOp::I64,
            addr: 11,
            offset: u64::MAX,
        });
        b0_insts.push(Inst::Load {
            op: temen_ir::LoadOp::V128,
            addr: 11,
            offset: u64::MAX,
        });
        let span = const_dyn.funcs[0].push_insts(&b0_insts);
        const_dyn.funcs[0].blocks[0].insts = span;
        temen_verify::verify_module(&const_dyn).expect("verify const_dyn");
        for isa in &isas {
            total_funcs += validate_module_aarch64(
                "const_dyn/dynamic",
                &const_dyn,
                &**isa,
                BoundMode::DynamicVmCtx,
                false,
                true,
            );
        }

        // 2. Real compiled `.temen` binaries from `browser/tests/fixtures/`.
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../..")
            .join("browser/tests/fixtures");
        for fixture in [
            "shell.temen",
            "setjmp_copy.temen",
            "bin_sort.temen",
            "bin_cut.temen",
        ] {
            let path = root.join(fixture);
            let bytes =
                std::fs::read(&path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
            let m = temen_encode::decode_module(&bytes)
                .unwrap_or_else(|e| panic!("decode {fixture}: {e:?}"));
            for isa in &isas {
                total_funcs += validate_module_aarch64(
                    &format!("{fixture}/baked"),
                    &m,
                    &**isa,
                    BoundMode::BakedImmediate,
                    false,
                    false,
                );
                total_funcs += validate_module_aarch64(
                    &format!("{fixture}/dynamic"),
                    &m,
                    &**isa,
                    BoundMode::DynamicVmCtx,
                    false,
                    false,
                );
            }
        }
        // 3. Real production `.temen` compiler/VM assets on `aarch64-apple-darwin`.
        //    In debug builds run `chibicc.temen` (~160 functions) to keep `cargo test` fast;
        //    in release builds validate all 5 giant compiler/VM assets (~2,500+ functions).
        let assets = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../..")
            .join("browser/web/assets");
        let asset_list: &[&str] = if cfg!(debug_assertions) {
            &["chibicc.temen"]
        } else {
            &[
                "chibicc.temen",
                "lua_snapshot.temen",
                "micropython_snapshot.temen",
                "temen-leng.temen",
                "qjs_repl.temen",
            ]
        };
        for asset in asset_list {
            let path = assets.join(asset);
            let bytes =
                std::fs::read(&path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
            let m = temen_encode::decode_module(&bytes)
                .unwrap_or_else(|e| panic!("decode {asset}: {e:?}"));
            total_funcs += validate_module_aarch64(
                &format!("{asset}/dynamic"),
                &m,
                &*isas[1], // aarch64-apple-darwin
                BoundMode::DynamicVmCtx,
                false,
                false,
            );
        }
        // 4. All committed Stage-4 PIC shared-library LinkUnits (`min_reserved = 0` + `GotLayout`).
        let repo_root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
        for rel_path in [
            "browser/web/assets/pg_heap.temeno",
            "browser/web/assets/pg_libc.temeno",
            "crates/temen-runtime/assets/libtemen_alloc.temeno",
            "crates/temen-runtime/assets/libtemen_gc.temeno",
        ] {
            let path = repo_root.join(rel_path);
            let bytes =
                std::fs::read(&path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
            let m = temen_encode::decode_unit(&bytes)
                .unwrap_or_else(|e| panic!("decode {rel_path}: {e:?}"));
            for isa in &isas {
                let per_fn =
                    check_unit_aarch64(&m, true, &**isa, BoundMode::DynamicVmCtx, false, true);
                let mut bad = Vec::new();
                for (fi, findings) in per_fn.iter().enumerate() {
                    if !findings.is_empty() {
                        bad.push(format!("func {fi}: {findings:?}"));
                    }
                }
                assert!(
                    bad.is_empty(),
                    "{rel_path} on {}: AArch64 PIC validator rejected {} / {} functions:\n{}",
                    isa.triple(),
                    bad.len(),
                    per_fn.len(),
                    bad.join("\n")
                );
                total_funcs += per_fn.len();
            }
        }
        assert!(
            total_funcs > 200,
            "expected >200 real aarch64 functions validated, got {total_funcs}"
        );
    }

    /// #2642 — verify AArch64 I5 `RED_ZONE` enforcement on real Cranelift large-frame codegen
    /// (matching `tests/stack_guard_fuzz.rs`): a ~12 KiB frame (`1500` live spill slots) validates
    /// cleanly on both `aarch64-unknown-linux-gnu` and `aarch64-apple-darwin`, while a >16 KiB
    /// frame (`2100` live spill slots) is rejected with `"past the red zone"`.
    #[test]
    fn aarch64_large_frame_red_zone_enforced() {
        fn build_spill_module(n: usize) -> IrModule {
            let mut s =
                String::from("func (i64) -> (i64) {\nblock 0 (v0: i64) {\n  v1 = i64.const 3\n");
            let mut k = 2usize;
            let mut prev = 0usize;
            let mut a = Vec::with_capacity(n);
            for _ in 0..n {
                let t = k;
                s.push_str(&format!("  v{t} = i64.mul v{prev} v1\n"));
                k += 1;
                let ai = k;
                s.push_str(&format!("  v{ai} = i64.add v{t} v0\n"));
                k += 1;
                a.push(ai);
                prev = ai;
            }
            let k5 = k;
            s.push_str(&format!("  v{k5} = i64.const 5\n"));
            k += 1;
            let mut h1 = 0usize;
            for &ai in &a {
                let m = k;
                s.push_str(&format!("  v{m} = i64.mul v{h1} v{k5}\n"));
                k += 1;
                let add = k;
                s.push_str(&format!("  v{add} = i64.add v{m} v{ai}\n"));
                k += 1;
                h1 = add;
            }
            let call = k;
            s.push_str(&format!("  v{call} = call 0 (v{h1})\n"));
            k += 1;
            let k7 = k;
            s.push_str(&format!("  v{k7} = i64.const 7\n"));
            k += 1;
            let mut h2 = call;
            for &ai in &a {
                let m = k;
                s.push_str(&format!("  v{m} = i64.mul v{h2} v{k7}\n"));
                k += 1;
                let add = k;
                s.push_str(&format!("  v{add} = i64.add v{m} v{ai}\n"));
                k += 1;
                h2 = add;
            }
            s.push_str(&format!("  return v{h2}\n}}\n}}\n"));
            temen_text::parse_module(&s).expect("parse spill module")
        }

        for triple in ["aarch64-unknown-linux-gnu", "aarch64-apple-darwin"] {
            let isa = make_aarch64_isa(triple);
            for (n, expect_rejected) in [(1500usize, false), (2100usize, true)] {
                let m = build_spill_module(n);
                let per_fn =
                    check_module_aarch64(&m, &*isa, BoundMode::BakedImmediate, false, false);
                let findings = &per_fn[0];
                if expect_rejected {
                    assert!(
                        findings.iter().any(|f| f.why.contains("past the red zone")),
                        "{triple} N={n}: expected red-zone rejection, got {findings:?}"
                    );
                } else {
                    assert!(
                        findings.is_empty(),
                        "{triple} N={n}: large valid frame (< RED_ZONE) rejected: {findings:?}"
                    );
                }
            }
        }
    }

    #[cfg(all(unix, not(loom)))]
    #[test]
    fn lazy_code_dir_persists_sparse_replays_and_heals_poison() {
        let mut src = String::from("memory 17\n");
        // func 0 -> calls func 1 -> calls func 2 (returns x + 12)
        src.push_str(
            "func (i64) -> (i64) {\nblock 0 (vx: i64) {\n  vr = call 1 (vx)\n  return vr\n}\n}\n",
        );
        src.push_str(
            "func (i64) -> (i64) {\nblock 0 (vx: i64) {\n  vk = i64.const 2\n  vn = i64.add vx vk\n  vr = call 2 (vn)\n  return vr\n}\n}\n",
        );
        src.push_str(
            "func (i64) -> (i64) {\nblock 0 (vx: i64) {\n  vk = i64.const 10\n  vr = i64.add vx vk\n  return vr\n}\n}\n",
        );
        // funcs 3..10: unused on first run; func 5 called on second run.
        for i in 3..10 {
            src.push_str(&format!(
                "func (i64) -> (i64) {{\nblock 0 (vx: i64) {{\n  vk = i64.const {}\n  vr = i64.add vx vk\n  return vr\n}}\n}}\n",
                i * 10
            ));
        }
        let m = temen_text::parse_module(&src).expect("parse");
        temen_verify::verify_module(&m).expect("verify");

        let path =
            std::env::temp_dir().join(format!("temen-jit-lazy-codedir-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&path);
        let dir = crate::CodeDir::open(&path).expect("open CodeDir");

        let compile_lazy = || {
            compile_kernel_module_with_opts(
                &m,
                KernelCompileOpts {
                    bound_mode: BoundMode::DynamicVmCtx,
                    freezable: true,
                    lazy: true,
                    code_dir: Some(&dir),
                    ..Default::default()
                },
            )
            .expect("lazy cached compile")
        };
        let run_fn = |km: &CompiledKernelModule, fidx: u32, arg: i64| -> i64 {
            let mem = KernelMemory::try_new(17, &[]).expect("mem");
            let poll = AtomicU64::new(0);
            let mut fuel = FuelCell::metered(10_000);
            let mut tls = 0i64;
            km.run_entry(
                fidx,
                &[arg],
                &mem,
                &poll,
                &mut fuel,
                &mut tls,
                Arc::new(StubBridge),
            )
            .expect("run")[0]
        };

        // 1. Cold lazy run: compiles ONLY funcs 0, 1, 2 (3 of 10) and flushes sparse entry.
        let km1 = compile_lazy();
        assert!(km1.is_lazy());
        assert!(!km1.replayed_from_code_dir());
        assert_eq!(km1.lazy_compiled_count(), 0);
        assert_eq!(run_fn(&km1, 0, 30), 42);
        assert_eq!(km1.lazy_compiled_count(), 3);
        assert_eq!(km1.lazy_disk_replays(), 0);
        km1.flush_code_dir();
        drop(km1);

        // 2. Warm lazy run: batch-replays all 3 populated funcs in parallel at load time with ONE
        //    finalize and ZERO Cranelift compiles; then calls func 5 (1 new compile) and merges.
        let km2 = compile_lazy();
        assert!(km2.is_lazy());
        assert!(km2.replayed_from_code_dir());
        assert_eq!(km2.lazy_compiled_count(), 0);
        assert_eq!(km2.lazy_disk_replays(), 3);
        assert_eq!(run_fn(&km2, 0, 30), 42);
        assert_eq!(km2.lazy_compiled_count(), 0);
        assert_eq!(km2.lazy_disk_replays(), 3);
        assert_eq!(run_fn(&km2, 5, 7), 57);
        assert_eq!(km2.lazy_compiled_count(), 1);
        assert_eq!(km2.lazy_disk_replays(), 3);
        drop(km2); // Drop flushes merged entry containing funcs {0, 1, 2, 5}.

        // 3. Third warm lazy run replays ALL of {0, 1, 2, 5} from disk with ZERO compiles.
        let km3 = compile_lazy();
        assert!(km3.replayed_from_code_dir());
        assert_eq!(run_fn(&km3, 0, 30), 42);
        assert_eq!(run_fn(&km3, 5, 7), 57);
        assert_eq!(km3.lazy_compiled_count(), 0);
        assert_eq!(km3.lazy_disk_replays(), 4);
        for dead in [3usize, 4, 6, 7, 8, 9] {
            assert!(
                km3.own_records[dead].load_code().is_null(),
                "uncalled func {dead} must never be compiled or validated"
            );
        }
        drop(km3);

        let _ = std::fs::remove_dir_all(&path);
    }

    /// #3459 — Cross-compiled accept-direction mutation test on Linux/x86-64 hosts: compiles real
    /// modules (regular + Stage-4 PIC + `br_table` jump table) for `aarch64-unknown-linux-gnu`
    /// and `aarch64-apple-darwin`, runs all 16 `validate::aarch64::mutants` operators, and
    /// asserts 0 unclean baselines and 0 surviving mutants.
    #[test]
    fn aarch64_mutants_all_rejected() {
        use std::collections::BTreeMap;
        use std::path::PathBuf;

        let repo_root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
        let mut made_total: BTreeMap<&'static str, usize> = BTreeMap::new();
        let mut all_unclean = Vec::new();
        let mut all_survivors = Vec::new();

        // Compact module exercising `br_table` (`JTSequence`), direct calls, indexed 32-bit
        // window loads/stores (`uxtw`), and dynamic/baked D63 confinement.
        let jt_mod = temen_text::parse_module(
            r#"
memory 16
func (i64) -> (i64) {
block 0 (v0: i64) {
  v1 = i64.const 1
  v2 = i64.add v0 v1
  return v2
}
}
func (i64, i64) -> (i64) {
block 0 (v0: i64, v1: i64) {
  v2 = i32.wrap_i64 v0
  br_table v2 [1(v1), 2(v1), 3(v1, v0), 4()] 5()
}
block 1 (v1: i64) {
  v10 = i64.load v1
  v11 = call 0 (v10)
  return v11
}
block 2 (v1: i64) {
  v20 = i32.load v1
  v21 = i64.extend_i32_u v20
  return v21
}
block 3 (v1: i64, v0: i64) {
  i64.store v1 v0
  return v0
}
block 4 () {
  v40 = i64.const 42
  v41 = call 0 (v40)
  return v41
}
block 5 () {
  v50 = i64.const 0
  return v50
}
}
"#,
        )
        .expect("parse jt_mod");

        let sort_bytes =
            std::fs::read(repo_root.join("browser/tests/fixtures/bin_sort.temen")).expect("read");
        let sort_m = temen_encode::decode_module(&sort_bytes).expect("decode bin_sort");
        let pic_bytes =
            std::fs::read(repo_root.join("browser/web/assets/pg_heap.temeno")).expect("read");
        let pic_m = temen_encode::decode_unit(&pic_bytes).expect("decode pg_heap");

        for triple in ["aarch64-unknown-linux-gnu", "aarch64-apple-darwin"] {
            let isa = make_aarch64_isa(triple);
            let mut caps = Vec::new();
            for (mode, res) in [
                (BoundMode::BakedImmediate, None),
                (BoundMode::DynamicVmCtx, None),
                (
                    BoundMode::DynamicVmCtx,
                    Some(temen_ir::default_reserved_log2()),
                ),
            ] {
                caps.extend(
                    capture_unit_aarch64(&jt_mod, false, &*isa, mode, false, false, res)
                        .into_iter()
                        .flatten(),
                );
            }
            // Keep test runtime fast (<3s in debug, <1s in release) by bounding per-function size
            // (1600 bytes covers `sub sp, sp, #imm` frames, `br_table`, D63, calls, and PIC GOT).
            let max_code_bytes = 1600;
            for cap in capture_unit_aarch64(
                &sort_m,
                false,
                &*isa,
                BoundMode::DynamicVmCtx,
                false,
                false,
                None,
            )
            .into_iter()
            .flatten()
            {
                if cap.code.len() <= max_code_bytes {
                    caps.push(cap);
                }
            }
            for cap in capture_unit_aarch64(
                &pic_m,
                true,
                &*isa,
                BoundMode::DynamicVmCtx,
                false,
                true,
                None,
            )
            .into_iter()
            .flatten()
            {
                if cap.code.len() <= max_code_bytes {
                    caps.push(cap);
                }
            }

            let report = crate::validate::aarch64::mutants::run(&caps);
            for (k, v) in report.made {
                *made_total.entry(k).or_default() += v;
            }
            for u in report.unclean {
                all_unclean.push(format!("{triple}: {u}"));
            }
            for s in report.survivors {
                all_survivors.push(format!("{triple}: {s}"));
            }
        }

        for (op, n) in &made_total {
            eprintln!("aarch64 mutant op {op}: {n}");
        }
        assert!(
            all_unclean.is_empty(),
            "aarch64 baselines flagged ({}):\n{}",
            all_unclean.len(),
            all_unclean.join("\n")
        );
        assert!(
            all_survivors.is_empty(),
            "aarch64 validator accepted {} escaping mutant(s):\n{}",
            all_survivors.len(),
            all_survivors.join("\n")
        );
        let total: usize = made_total.values().sum();
        assert!(
            total >= 200,
            "expected >= 200 aarch64 mutants generated across corpus, got {total}"
        );
    }

    /// `#3400`: direct SSA `Value` lowering (`BlockVals::Ssa` + `SsaVal::Val`) prevents Cranelift's
    /// SSA builder from threading hundreds of speculative loop-header phi parameters across deep
    /// dominator chains and nested loops (as produced by `temen-link --opt:speed`), keeping the
    /// emitted stack frame well below `RED_ZONE` (`0x4000`) on both x86-64 and AArch64.
    #[test]
    fn direct_ssa_keeps_deep_nested_loop_captures_under_red_zone_3400() {
        use temen_ir::{Data, LoadOp, Memory};

        // Build a function with 64 chained loop headers (`parent` chain depth ~130) where each
        // block defines values captured by descendants and loads from linear memory. Under the old
        // `Variable`-per-value lowering, Cranelift threaded speculative phis for every ancestor
        // variable across every loop header and blew past `RED_ZONE = 0x4000`.
        const LOOPS: usize = 64;
        let mut func = Func::new(vec![ValType::I64, ValType::I64], vec![ValType::I64]);
        // block 0: params (v0=base: i64, v1=n: i64), defines 8 ancestor values `v2..v9` (derived addrs).
        let mut b0_insts = Vec::new();
        for k in 0..8i64 {
            b0_insts.push(Inst::IntBinImm {
                ty: IntTy::I64,
                op: BinOp::Add,
                a: 0,
                imm: k * 8,
            });
        }
        let b0_term = func.br(1, &[1, 0]);
        func.push_block(0, &[ValType::I64, ValType::I64], &b0_insts, b0_term);
        let mut next_v: u32 = 10; // block 0 defined v0..v9
        for i in 0..LOOPS {
            let hdr = (1 + i * 2) as u32;
            let body = hdr + 1;
            let next_hdr = body + 1;
            let parent = if i == 0 { 0 } else { hdr - 2 };
            let addr_v = 2 + (i as u32 % 8);
            // hdr params: iter_v, acc_v; insts: c0, cmp
            let iter_v = next_v;
            let acc_v = next_v + 1;
            let c0_v = next_v + 2;
            let cmp_v = next_v + 3;
            next_v += 4;
            let c0 = Inst::ConstI64(0);
            let cmp = Inst::IntCmp {
                ty: IntTy::I64,
                op: CmpOp::Eq,
                a: iter_v,
                b: c0_v,
            };
            let hdr_term = if i + 1 == LOOPS {
                func.br_if(cmp_v, next_hdr, &[acc_v], body, &[])
            } else {
                func.br_if(cmp_v, next_hdr, &[1, acc_v], body, &[])
            };
            func.push_block(parent, &[ValType::I64, ValType::I64], &[c0, cmp], hdr_term);
            // body: load, new_acc, new_iter
            let load_v = next_v;
            let new_acc_v = next_v + 1;
            let new_iter_v = next_v + 2;
            next_v += 3;
            let load = Inst::Load {
                op: LoadOp::I64,
                addr: addr_v,
                offset: 0,
            };
            let new_acc = Inst::IntBin {
                ty: IntTy::I64,
                op: BinOp::Add,
                a: acc_v,
                b: load_v,
            };
            let new_iter = Inst::IntBinImm {
                ty: IntTy::I64,
                op: BinOp::Sub,
                a: iter_v,
                imm: 1,
            };
            let body_term = func.br(hdr, &[new_iter_v, new_acc_v]);
            func.push_block(hdr, &[], &[load, new_acc, new_iter], body_term);
        }
        let exit_v = next_v;
        let ret_exit = func.push_vals(&[exit_v]);
        func.push_block(
            (1 + (LOOPS - 1) * 2) as u32,
            &[ValType::I64],
            &[],
            Terminator::Return(ret_exit),
        );

        let mut init = Vec::with_capacity(64);
        for k in 1..=8i64 {
            init.extend_from_slice(&k.to_le_bytes());
        }
        let m = IrModule {
            memory: Some(Memory { size_log2: 16 }),
            data: vec![Data {
                offset: 16384,
                readonly: false,
                bytes: init,
            }],
            funcs: vec![func],
            ..Default::default()
        };
        temen_verify::verify_module(&m).expect("deep nested-loop IR must verify");

        for &freezable in &[false, true] {
            let compiled = compile_kernel_module_with_opts(
                &m,
                KernelCompileOpts {
                    bound_mode: BoundMode::DynamicVmCtx,
                    freezable,
                    ..Default::default()
                },
            )
            .unwrap_or_else(|e| panic!("deep loop module (freezable={freezable}) rejected: {e:?}"));
            let mem = KernelMemory::try_new(16, &compiled.initial_data).expect("mem");
            let poll = AtomicU64::new(0);
            let mut fuel = FuelCell::metered(1_000_000);
            let mut tls = 0i64;
            let out = compiled
                .run_entry(
                    0,
                    &[16384, 2],
                    &mem,
                    &poll,
                    &mut fuel,
                    &mut tls,
                    Arc::new(StubBridge),
                )
                .expect("execute");
            // 64 loops, 2 iterations each; loop i reads `(i % 8) + 1` -> 8*(1+..+8)*2 = 576.
            assert_eq!(out, vec![16384 + 576]);
        }

        let isa = make_aarch64_isa("aarch64-unknown-linux-gnu");
        let per_fn = check_module_aarch64(&m, &*isa, BoundMode::DynamicVmCtx, false, false);
        assert!(
            per_fn[0].is_empty(),
            "aarch64 rejected deep nested-loop module: {:?}",
            per_fn[0]
        );
    }

    /// `#3400`: sharing one per-function `sret_buf` across all `sret` calls (and one `out_slot_8`
    /// across all `ThreadJoin`/`ContResume` sites) keeps functions with hundreds of `sret` calls
    /// well below `RED_ZONE = 0x4000` without aliasing results between sequential calls.
    #[test]
    fn shared_sret_and_out_slots_keep_many_call_sites_under_red_zone_3400() {
        // Callee returns 8 i64s (64 bytes via sret): `(x + 1, x + 2, ..., x + 8)`.
        let callee_results = vec![ValType::I64; 8];
        let mut callee_insts = Vec::new();
        let mut callee_rets = Vec::new();
        for k in 1..=8i64 {
            callee_insts.push(Inst::IntBinImm {
                ty: IntTy::I64,
                op: BinOp::Add,
                a: 0,
                imm: k,
            });
            callee_rets.push(k as u32);
        }
        let mut callee = Func::new(vec![ValType::I64], callee_results);
        let cret = callee.push_vals(&callee_rets);
        callee.push_block(0, &[ValType::I64], &callee_insts, Terminator::Return(cret));

        // Caller makes 320 sequential sret calls (320 * 64 = 20,480 B > 16 KiB RED_ZONE if
        // each call allocated its own stack slot!) threading `acc` into each call so each call's
        // 8 results are consumed immediately rather than sunk to function exit by egraph GVN.
        const CALLS: usize = 320;
        let mut caller = Func::new(vec![ValType::I64], vec![ValType::I64]);
        let mut caller_insts = Vec::new();
        let mut acc = 0u32; // v0 = input
        let mut next = 1u32;
        for _ in 0..CALLS {
            caller_insts.push(caller.call(1, &[acc]));
            let r0 = next;
            next += 8;
            // XOR all 8 results with `acc` so every result is used and values stay bounded.
            for k in 0..8u32 {
                caller_insts.push(Inst::IntBin {
                    ty: IntTy::I64,
                    op: BinOp::Xor,
                    a: acc,
                    b: r0 + k,
                });
                acc = next;
                next += 1;
            }
            // Add 1 so each step advances `acc` deterministically.
            caller_insts.push(Inst::IntBinImm {
                ty: IntTy::I64,
                op: BinOp::Add,
                a: acc,
                imm: 1,
            });
            acc = next;
            next += 1;
        }
        let ret_acc = caller.push_vals(&[acc]);
        caller.push_block(
            0,
            &[ValType::I64],
            &caller_insts,
            Terminator::Return(ret_acc),
        );

        let m = IrModule {
            funcs: vec![caller, callee],
            ..Default::default()
        };
        temen_verify::verify_module(&m).expect("many-sret module must verify");

        let mut expected = 10i64;
        for _ in 0..CALLS {
            let x = expected;
            for k in 1..=8i64 {
                expected ^= x.wrapping_add(k);
            }
            expected = expected.wrapping_add(1);
        }

        for &freezable in &[false, true] {
            let compiled = compile_kernel_module_with_opts(
                &m,
                KernelCompileOpts {
                    bound_mode: BoundMode::DynamicVmCtx,
                    freezable,
                    ..Default::default()
                },
            )
            .unwrap_or_else(|e| {
                panic!("320 sequential sret calls (freezable={freezable}) must stay under RED_ZONE: {e:?}")
            });
            let mem = KernelMemory::empty();
            let poll = AtomicU64::new(0);
            let mut fuel = FuelCell::metered(1_000_000);
            let mut tls = 0i64;
            let out = compiled
                .run_entry(
                    0,
                    &[10],
                    &mem,
                    &poll,
                    &mut fuel,
                    &mut tls,
                    Arc::new(StubBridge),
                )
                .expect("run");
            assert_eq!(out, vec![expected]);
        }

        let isa = make_aarch64_isa("aarch64-unknown-linux-gnu");
        let per_fn = check_module_aarch64(&m, &*isa, BoundMode::DynamicVmCtx, false, true);
        assert!(
            per_fn[0].is_empty(),
            "aarch64 rejected 320-sret caller: {:?}",
            per_fn[0]
        );
    }

    #[test]
    fn lazy_trampolines_compile_on_demand_dedup_canonical_abi_and_share_arc_2825() {
        use temen_ir::{FBinOp, FloatTy, Func, Inst, IntTy, Terminator, ValType};

        let mk = |params: Vec<ValType>, results: Vec<ValType>, insts: &[Inst], ret: &[u32]| {
            let mut f = Func::new(params.clone(), results);
            let r = f.push_vals(ret);
            f.push_block(0, &params, insts, Terminator::Return(r));
            f
        };

        // 8 functions spanning only 5 canonical trampoline ABI classes:
        //   0: (i64) -> (i64)                            [class A]
        //   1: (ref) -> (ref)                            [class A: Ref == I64]
        //   2: (i32) -> (i32)                            [class B]
        //   3: (cap) -> (cap)                            [class B: Cap == I32]
        //   4: (i64) -> (i64, i64, i64, i64, i64)        [class C: sret (> MAX_REG_RESULTS = 4)]
        //   5: (i64) -> (i32, i32, i32, i32, i32, i32)   [class C: sret collapses all >4 shapes]
        //   6: (v128) -> (v128)                          [class D: v128]
        //   7: (f64, f64) -> (f64)                       [class E: initially uncalled]
        let mut m = IrModule::default();
        // f0: (i64) -> (i64): x + 10
        m.funcs.push(mk(
            vec![ValType::I64],
            vec![ValType::I64],
            &[
                Inst::ConstI64(10),
                Inst::IntBin {
                    op: BinOp::Add,
                    ty: IntTy::I64,
                    a: 0,
                    b: 1,
                },
            ],
            &[2],
        ));
        // f1: (ref) -> (ref): identity
        m.funcs
            .push(mk(vec![ValType::Ref], vec![ValType::Ref], &[], &[0]));
        // f2: (i32) -> (i32): x + 1
        m.funcs.push(mk(
            vec![ValType::I32],
            vec![ValType::I32],
            &[
                Inst::ConstI32(1),
                Inst::IntBin {
                    op: BinOp::Add,
                    ty: IntTy::I32,
                    a: 0,
                    b: 1,
                },
            ],
            &[2],
        ));
        // f3: (cap) -> (cap): identity
        m.funcs
            .push(mk(vec![ValType::Cap], vec![ValType::Cap], &[], &[0]));
        // f4: (i64) -> (i64 x 5): (x, x+1, x+2, x+3, x+4)
        m.funcs.push(mk(
            vec![ValType::I64],
            vec![ValType::I64; 5],
            &[
                Inst::ConstI64(1),
                Inst::IntBin {
                    op: BinOp::Add,
                    ty: IntTy::I64,
                    a: 0,
                    b: 1,
                },
                Inst::ConstI64(2),
                Inst::IntBin {
                    op: BinOp::Add,
                    ty: IntTy::I64,
                    a: 0,
                    b: 3,
                },
                Inst::ConstI64(3),
                Inst::IntBin {
                    op: BinOp::Add,
                    ty: IntTy::I64,
                    a: 0,
                    b: 5,
                },
                Inst::ConstI64(4),
                Inst::IntBin {
                    op: BinOp::Add,
                    ty: IntTy::I64,
                    a: 0,
                    b: 7,
                },
            ],
            &[0, 2, 4, 6, 8],
        ));
        // f5: (i64) -> (i32 x 6): (1, 2, 3, 4, 5, 6)
        m.funcs.push(mk(
            vec![ValType::I64],
            vec![ValType::I32; 6],
            &[
                Inst::ConstI32(1),
                Inst::ConstI32(2),
                Inst::ConstI32(3),
                Inst::ConstI32(4),
                Inst::ConstI32(5),
                Inst::ConstI32(6),
            ],
            &[1, 2, 3, 4, 5, 6],
        ));
        // f6: (v128) -> (v128): identity
        m.funcs
            .push(mk(vec![ValType::V128], vec![ValType::V128], &[], &[0]));
        // f7: (f64, f64) -> (f64): a + b
        m.funcs.push(mk(
            vec![ValType::F64, ValType::F64],
            vec![ValType::F64],
            &[Inst::FBin {
                op: FBinOp::Add,
                ty: FloatTy::F64,
                a: 0,
                b: 1,
            }],
            &[2],
        ));
        temen_verify::verify_module(&m).expect("verify");
        let m_arc = Arc::new(m);

        let km = compile_kernel_module_with_opts(
            &m_arc,
            KernelCompileOpts {
                bound_mode: BoundMode::DynamicVmCtx,
                freezable: false,
                lazy: true,
                module_arc: Some(&m_arc),
                ..Default::default()
            },
        )
        .expect("lazy compile");

        // Zero-clone Arc hand-off preserves exact allocation identity.
        assert!(
            Arc::ptr_eq(km.source_module.as_ref().expect("source_module"), &m_arc),
            "module_arc must reuse caller Arc without cloning IrModule"
        );
        // 8 distinct IR signatures collapse to 5 canonical trampoline ABI classes.
        assert_eq!(km.sig_trampoline_count(), 5);
        // Under lazy mode, zero functions and zero trampolines are compiled upfront.
        assert_eq!(km.lazy_compiled_count(), 0);
        assert_eq!(km.lazy_compiled_tramp_count(), 0);

        let mem = KernelMemory::empty();
        let poll = AtomicU64::new(0);
        let run = |km: &CompiledKernelModule, fi: u32, args: &[i64]| -> Result<Vec<i64>, Trap> {
            let mut fuel = FuelCell::unlimited();
            let mut tls = 0i64;
            km.run_entry(
                fi,
                args,
                &mem,
                &poll,
                &mut fuel,
                &mut tls,
                Arc::new(StubBridge),
            )
        };

        // Call f0 -> compiles class A trampoline once; f1 (Ref -> Ref) reuses class A.
        assert_eq!(run(&km, 0, &[32]).expect("f0"), vec![42]);
        assert_eq!(km.lazy_compiled_tramp_count(), 1);
        assert_eq!(run(&km, 1, &[0x1234]).expect("f1"), vec![0x1234]);
        assert_eq!(km.lazy_compiled_tramp_count(), 1);

        // Call f2 and f3 (Cap == I32) -> share class B trampoline.
        assert_eq!(run(&km, 2, &[7]).expect("f2"), vec![8]);
        assert_eq!(km.lazy_compiled_tramp_count(), 2);
        assert_eq!(run(&km, 3, &[99]).expect("f3"), vec![99]);
        assert_eq!(km.lazy_compiled_tramp_count(), 2);

        // Call f4 (5x i64 sret) and f5 (6x i32 sret) -> share single sret class C trampoline.
        assert_eq!(run(&km, 4, &[10]).expect("f4"), vec![10, 11, 12, 13, 14]);
        assert_eq!(km.lazy_compiled_tramp_count(), 3);
        assert_eq!(run(&km, 5, &[0]).expect("f5"), vec![1, 2, 3, 4, 5, 6]);
        assert_eq!(km.lazy_compiled_tramp_count(), 3);

        // Scalar run_entry rejects v128 f6 without compiling its trampoline; raw slots accepts it.
        assert_eq!(run(&km, 6, &[1]), Err(Trap::IndirectCallType));
        assert_eq!(km.lazy_compiled_tramp_count(), 3);
        let mut fuel = FuelCell::unlimited();
        let mut tls = 0i64;
        match km.run_entry_raw_slots(
            6,
            &[0x1122_3344_5566_7788, 0x0102_0304_0506_0708],
            &mem,
            &poll,
            &mut fuel,
            &mut tls,
            None,
            KernelGotHandle::NULL,
            Arc::new(StubBridge),
        ) {
            KernelRunOutcome::Returned(v) => {
                assert_eq!(v, vec![0x1122_3344_5566_7788, 0x0102_0304_0506_0708]);
            }
            other => panic!("expected v128 raw-slot return, got {other:?}"),
        }
        assert_eq!(km.lazy_compiled_tramp_count(), 4);

        // Sparse lazy CodeDir persistence + replay + union merge for trampolines.
        #[cfg(unix)]
        {
            let dir_path = std::env::temp_dir()
                .join(format!("temen-jit-lazy-tramps-2825-{}", std::process::id()));
            let _ = std::fs::remove_dir_all(&dir_path);
            let dir = crate::CodeDir::open(&dir_path).expect("open dir");
            let wire: Arc<[u8]> = Arc::from(temen_encode::encode_module(&m_arc));
            let opts = KernelCompileOpts {
                bound_mode: BoundMode::DynamicVmCtx,
                freezable: false,
                lazy: true,
                code_dir: Some(&dir),
                ..Default::default()
            };

            // Run 1: cold compile; invoke only f0 (class A) and flush.
            let km1 = compile_kernel_module_from_wire(Arc::clone(&wire), opts).expect("km1");
            assert!(!km1.replayed_from_code_dir());
            assert_eq!(km1.lazy_compiled_tramp_count(), 0);
            assert_eq!(run(&km1, 0, &[5]).expect("km1 f0"), vec![15]);
            assert_eq!(km1.lazy_compiled_tramp_count(), 1);
            km1.flush_code_dir();

            // Run 2: replays class A trampoline + f0 with zero Cranelift compiles; invoking f7
            // compiles class E trampoline on demand and merges it on flush.
            let km2 = compile_kernel_module_from_wire(Arc::clone(&wire), opts).expect("km2");
            assert!(km2.replayed_from_code_dir());
            assert_eq!(km2.lazy_compiled_tramp_count(), 0);
            assert_eq!(run(&km2, 0, &[6]).expect("km2 f0"), vec![16]);
            assert_eq!(km2.lazy_compiled_count(), 0);
            assert_eq!(km2.lazy_compiled_tramp_count(), 0);
            let a = 1.5f64.to_bits() as i64;
            let b = 2.25f64.to_bits() as i64;
            let res = run(&km2, 7, &[a, b]).expect("km2 f7");
            assert_eq!(f64::from_bits(res[0] as u64), 3.75);
            assert_eq!(km2.lazy_compiled_tramp_count(), 1);
            km2.flush_code_dir();

            // Run 3: both f0/class A and f7/class E replay cleanly with zero Cranelift compiles.
            let km3 = compile_kernel_module_from_wire(Arc::clone(&wire), opts).expect("km3");
            assert!(km3.replayed_from_code_dir());
            assert_eq!(run(&km3, 0, &[7]).expect("km3 f0"), vec![17]);
            let res3 = run(&km3, 7, &[a, b]).expect("km3 f7");
            assert_eq!(f64::from_bits(res3[0] as u64), 3.75);
            assert_eq!(km3.lazy_compiled_count(), 0);
            assert_eq!(km3.lazy_compiled_tramp_count(), 0);

            let _ = std::fs::remove_dir_all(&dir_path);
        }
    }

    #[test]
    fn inline_mem_copy_and_fill_match_interp_and_validate_aarch64_3575() {
        use temen_ir::{Func, Inst, Memory, Terminator, ValType};

        let mut m = IrModule::default();
        // 64 KiB window (>= 4x 16 KiB pages on macOS and 16x 4 KiB pages on Linux).
        // `[0, null_guard)` is unmapped `PROT_NONE` per Invariant 13 (#1094); RW data lives in
        // `[base_off, win_bytes)`.
        let win_log2: u8 = 16;
        let win_bytes = 1usize << win_log2;
        let page = mem::page_size();
        let base_off = (temen_ir::module_null_guard() as usize).max(page);
        let rw_len = win_bytes - base_off;
        assert!(rw_len >= page * 2, "need at least two RW host pages");
        m.memory = Some(Memory {
            size_log2: win_log2,
        });

        // f0: dynamic MemCopy(dst, src, len)
        {
            let mut f = Func::new(vec![ValType::I64, ValType::I64, ValType::I64], vec![]);
            let r = f.push_vals(&[]);
            f.push_block(
                0,
                &[ValType::I64, ValType::I64, ValType::I64],
                &[Inst::MemCopy {
                    dst: 0,
                    src: 1,
                    len: 2,
                }],
                Terminator::Return(r),
            );
            m.funcs.push(f);
        }
        // f1: dynamic MemFill(dst, val, len)
        {
            let mut f = Func::new(vec![ValType::I64, ValType::I32, ValType::I64], vec![]);
            let r = f.push_vals(&[]);
            f.push_block(
                0,
                &[ValType::I64, ValType::I32, ValType::I64],
                &[Inst::MemFill {
                    dst: 0,
                    val: 1,
                    len: 2,
                }],
                Terminator::Return(r),
            );
            m.funcs.push(f);
        }
        // f2..f67: constant MemCopy(dst, src) for len = 0..=65
        let const_copy_base = m.funcs.len() as u32;
        for len in 0..=65i64 {
            let mut f = Func::new(vec![ValType::I64, ValType::I64], vec![]);
            let r = f.push_vals(&[]);
            f.push_block(
                0,
                &[ValType::I64, ValType::I64],
                &[
                    Inst::ConstI64(len),
                    Inst::MemCopy {
                        dst: 0,
                        src: 1,
                        len: 2,
                    },
                ],
                Terminator::Return(r),
            );
            m.funcs.push(f);
        }
        // f68..f133: constant MemFill(dst, val) for len = 0..=65
        let const_fill_base = m.funcs.len() as u32;
        for len in 0..=65i64 {
            let mut f = Func::new(vec![ValType::I64, ValType::I32], vec![]);
            let r = f.push_vals(&[]);
            f.push_block(
                0,
                &[ValType::I64, ValType::I32],
                &[
                    Inst::ConstI64(len),
                    Inst::MemFill {
                        dst: 0,
                        val: 1,
                        len: 2,
                    },
                ],
                Terminator::Return(r),
            );
            m.funcs.push(f);
        }
        temen_verify::verify_module(&m).expect("verify");

        // Validate cross-compiled AArch64 machine code on both Linux and Apple Silicon triples.
        for triple in ["aarch64-unknown-linux-gnu", "aarch64-apple-darwin"] {
            let isa = make_aarch64_isa(triple);
            for mode in [BoundMode::DynamicVmCtx, BoundMode::BakedImmediate] {
                let per_fn = check_module_aarch64(&m, &*isa, mode, false, true);
                for (fi, errs) in per_fn.iter().enumerate() {
                    assert!(
                        errs.is_empty(),
                        "{triple} rejected fn {fi} under {mode:?}: {errs:?}"
                    );
                }
            }
        }

        let seed_buf = |n: usize| -> Vec<u8> {
            (0..n)
                .map(|i| ((i.wrapping_mul(37)) ^ (i >> 3) ^ 0x5a) as u8)
                .collect()
        };

        for mode in [BoundMode::DynamicVmCtx, BoundMode::BakedImmediate] {
            let km = compile_kernel_module(&m, mode).expect("compile");
            let mem_win = KernelMemory::try_new(win_log2, &[]).expect("alloc mem");
            let poll = AtomicU64::new(0);

            let run_jit = |fi: u32, args: &[i64]| -> Result<(), Trap> {
                let mut fuel = FuelCell::unlimited();
                let mut tls = 0i64;
                km.run_entry(
                    fi,
                    args,
                    &mem_win,
                    &poll,
                    &mut fuel,
                    &mut tls,
                    Arc::new(StubBridge),
                )
                .map(|_| ())
            };
            let reset = |data: &[u8]| {
                // SAFETY: `[base_off, win_bytes)` is committed RW above the null guard.
                unsafe {
                    core::ptr::copy_nonoverlapping(
                        data.as_ptr(),
                        mem_win.base().add(base_off),
                        rw_len,
                    );
                }
            };
            let snap = || -> Vec<u8> {
                let mut out = vec![0u8; rw_len];
                // SAFETY: `[base_off, win_bytes)` is committed RW above the null guard.
                unsafe {
                    core::ptr::copy_nonoverlapping(
                        mem_win.base().add(base_off),
                        out.as_mut_ptr(),
                        rw_len,
                    );
                }
                out
            };

            let init = seed_buf(rw_len);
            let cross = base_off + page;

            // 1. Constant & dynamic MemCopy for len 0..=65, disjoint & overlapping & cross-page.
            for len in 0..=65usize {
                let cases: &[(usize, usize)] = &[
                    (base_off + 128, base_off + 512),
                    (base_off + 129, base_off + 515),
                    (base_off + 256, base_off + 256), // self-copy
                    (base_off + 256 + 1, base_off + 256),
                    (base_off + 256 + 3, base_off + 256),
                    (base_off + 256 + 8, base_off + 256),
                    (base_off + 256 + 13, base_off + 256),
                    (base_off + 256, base_off + 256 + 1),
                    (base_off + 256, base_off + 256 + 7),
                    (base_off + 256, base_off + 256 + 13),
                    (cross - (len / 2).max(1), base_off + 512), // dst crosses host page
                    (base_off + 512, cross - (len / 2).max(1)), // src crosses host page
                ];
                for &(dst, src) in cases {
                    let mut expect = init.clone();
                    expect.copy_within((src - base_off)..(src - base_off + len), dst - base_off);

                    reset(&init);
                    run_jit(const_copy_base + len as u32, &[dst as i64, src as i64])
                        .unwrap_or_else(|e| {
                            panic!("const copy len={len} ({dst},{src}) {mode:?}: {e:?}")
                        });
                    assert_eq!(
                        snap(),
                        expect,
                        "const copy mismatch len={len} dst={dst} src={src} mode={mode:?}"
                    );

                    reset(&init);
                    run_jit(0, &[dst as i64, src as i64, len as i64]).unwrap_or_else(|e| {
                        panic!("dyn copy len={len} ({dst},{src}) {mode:?}: {e:?}")
                    });
                    assert_eq!(
                        snap(),
                        expect,
                        "dyn copy mismatch len={len} dst={dst} src={src} mode={mode:?}"
                    );
                }
            }

            // 2. Constant & dynamic MemFill for len 0..=65, intra-page & cross-page.
            for len in 0..=65usize {
                let fill_byte = ((len * 19 + 7) & 0xff) as u8;
                for &dst in &[base_off + 128, base_off + 131, cross - (len / 2).max(1)] {
                    let mut expect = init.clone();
                    expect[(dst - base_off)..(dst - base_off + len)].fill(fill_byte);

                    reset(&init);
                    run_jit(
                        const_fill_base + len as u32,
                        &[dst as i64, fill_byte as i64],
                    )
                    .unwrap_or_else(|e| panic!("const fill len={len} dst={dst} {mode:?}: {e:?}"));
                    assert_eq!(
                        snap(),
                        expect,
                        "const fill mismatch len={len} dst={dst} mode={mode:?}"
                    );

                    reset(&init);
                    run_jit(1, &[dst as i64, fill_byte as i64, len as i64])
                        .unwrap_or_else(|e| panic!("dyn fill len={len} dst={dst} {mode:?}: {e:?}"));
                    assert_eq!(
                        snap(),
                        expect,
                        "dyn fill mismatch len={len} dst={dst} mode={mode:?}"
                    );
                }
            }

            // 3. Fault atomicity (I21 / #3004): OOB tail & null-guard accesses trap with ZERO writes.
            let valid_rw = (base_off + 64) as i64;
            for len in [1usize, 7, 16, 32, 56, 64, 65] {
                let oob_start = if len == 1 {
                    win_bytes
                } else {
                    win_bytes - len / 2
                };
                // OOB dst (crosses window end): zero partial writes.
                reset(&init);
                assert_eq!(
                    run_jit(const_copy_base + len as u32, &[oob_start as i64, valid_rw]),
                    Err(Trap::MemoryFault)
                );
                assert_eq!(
                    snap(),
                    init,
                    "const copy OOB dst wrote partial bytes (len={len})"
                );

                reset(&init);
                assert_eq!(
                    run_jit(0, &[oob_start as i64, valid_rw, len as i64]),
                    Err(Trap::MemoryFault)
                );
                assert_eq!(
                    snap(),
                    init,
                    "dyn copy OOB dst wrote partial bytes (len={len})"
                );

                // OOB src (crosses window end): zero partial writes to dst.
                reset(&init);
                assert_eq!(
                    run_jit(const_copy_base + len as u32, &[valid_rw, oob_start as i64]),
                    Err(Trap::MemoryFault)
                );
                assert_eq!(
                    snap(),
                    init,
                    "const copy OOB src wrote partial bytes (len={len})"
                );

                reset(&init);
                assert_eq!(
                    run_jit(0, &[valid_rw, oob_start as i64, len as i64]),
                    Err(Trap::MemoryFault)
                );
                assert_eq!(
                    snap(),
                    init,
                    "dyn copy OOB src wrote partial bytes (len={len})"
                );

                // Null-guard src/dst (PROT_NONE): traps with zero partial writes.
                reset(&init);
                assert_eq!(
                    run_jit(const_copy_base + len as u32, &[valid_rw, 64]),
                    Err(Trap::MemoryFault)
                );
                assert_eq!(
                    snap(),
                    init,
                    "const copy null-guard src wrote bytes (len={len})"
                );

                reset(&init);
                assert_eq!(
                    run_jit(0, &[64, valid_rw, len as i64]),
                    Err(Trap::MemoryFault)
                );
                assert_eq!(
                    snap(),
                    init,
                    "dyn copy null-guard dst wrote bytes (len={len})"
                );

                // OOB fill: zero partial writes.
                reset(&init);
                assert_eq!(
                    run_jit(const_fill_base + len as u32, &[oob_start as i64, 0xaa]),
                    Err(Trap::MemoryFault)
                );
                assert_eq!(
                    snap(),
                    init,
                    "const fill OOB dst wrote partial bytes (len={len})"
                );

                reset(&init);
                assert_eq!(
                    run_jit(1, &[oob_start as i64, 0xaa, len as i64]),
                    Err(Trap::MemoryFault)
                );
                assert_eq!(
                    snap(),
                    init,
                    "dyn fill OOB dst wrote partial bytes (len={len})"
                );
            }

            // 4. #3583: Dynamic 65..=4096 B single-page SIMD forward, backward-overlapping (diff
            //    in {1, 3, 7, 8, 12, 15, 16, 24, 37}), forward-overlapping, self-copy, and
            //    cross-page copies/fills.
            let p1 = base_off;
            let p2 = base_off + 4096;
            for len in [65usize, 127, 128, 255, 256, 513, 1024, 2047, 4096] {
                let mut cases = vec![
                    (p2, p1),              // exact single-page disjoint (up to 4096 B)
                    (p1, p1),              // self-copy
                    (cross - len / 2, p1), // cross-page dst
                    (p1, cross - len / 2), // cross-page src
                ];
                if len <= 2048 {
                    for diff in [1usize, 3, 7, 8, 12, 15, 16, 24, 37] {
                        cases.push((p1 + diff, p1)); // backward overlap
                        cases.push((p1, p1 + diff)); // forward overlap
                    }
                }
                for (dst, src) in cases {
                    let mut expect = init.clone();
                    expect.copy_within((src - base_off)..(src - base_off + len), dst - base_off);
                    reset(&init);
                    run_jit(0, &[dst as i64, src as i64, len as i64]).unwrap_or_else(|e| {
                        panic!("dyn copy #3583 len={len} ({dst},{src}) {mode:?}: {e:?}")
                    });
                    assert_eq!(
                        snap(),
                        expect,
                        "dyn copy #3583 mismatch len={len} dst={dst} src={src} mode={mode:?}"
                    );
                }

                let fill_byte = ((len * 13 + 3) & 0xff) as u8;
                for dst in [p1, p2, cross - len / 2] {
                    let mut expect = init.clone();
                    expect[(dst - base_off)..(dst - base_off + len)].fill(fill_byte);
                    reset(&init);
                    run_jit(1, &[dst as i64, fill_byte as i64, len as i64]).unwrap_or_else(|e| {
                        panic!("dyn fill #3583 len={len} dst={dst} {mode:?}: {e:?}")
                    });
                    assert_eq!(
                        snap(),
                        expect,
                        "dyn fill #3583 mismatch len={len} dst={dst} mode={mode:?}"
                    );
                }
            }

            // Self-copy on PROT_NONE null guard must still fault even when dst == src.
            assert_eq!(run_jit(0, &[64, 64, 128]), Err(Trap::MemoryFault));

            // 5. #3583: `KernelMemory::check_bulk_span` lock-free `rw_floor` fast path &
            //    invalidation after `protect_range`.
            assert!(mem_win
                .check_bulk_span(base_off as u64, rw_len as u64, true)
                .is_ok());
            assert!(mem_win.check_bulk_span(0, 64, false).is_err());
            let ro_off = base_off as u64;
            mem_win
                .protect_range(ro_off, page as u64, PageProt::Ro)
                .expect("protect Ro");
            assert!(mem_win.check_bulk_span(ro_off, page as u64, false).is_ok());
            assert!(mem_win.check_bulk_span(ro_off, page as u64, true).is_err());
            assert!(mem_win
                .check_bulk_span(ro_off + page as u64, page as u64, true)
                .is_ok());
        }
    }

    /// `#3048`: Dropping an unstarted or mid-yield parked [`KernelFiber`] (both `try_new` and
    /// `try_new_serve`) must not leak the `Arc<CompiledKernelModule>` or `serve_args` because the
    /// non-unwinding `Fiber::new` closure no longer owns them.
    #[cfg(fiber_rt)]
    #[test]
    fn abandoned_fiber_drops_module_arc_without_leak_3048() {
        use temen_ir::{Func, Inst, Memory, Terminator, ValType};

        struct YieldBridge;
        impl KernelBridge for YieldBridge {
            fn on_poll(&self, _: u64, _: u32, _: &mut FuelCell) -> Result<PollOutcome, Trap> {
                Ok(PollOutcome::Continue)
            }
            fn on_fuel_refill(&self, _: &mut FuelCell) -> Result<(), Trap> {
                Err(Trap::OutOfFuel)
            }
            fn futex_wait(
                &self,
                _: u64,
                _: i64,
                _: bool,
                _: i64,
                _: &mut FuelCell,
            ) -> Result<i32, BridgeErr> {
                Err(Trap::MemoryFault.into())
            }
            fn futex_notify(&self, _: u64, _: u32) -> Result<i32, Trap> {
                Err(Trap::MemoryFault)
            }
            fn thread_spawn(
                &self,
                _: u32,
                _: u32,
                _: i64,
                _: i64,
                _: &mut FuelCell,
            ) -> Result<i32, Trap> {
                Err(Trap::ThreadFault)
            }
            fn thread_join(&self, _: i32, _: &mut FuelCell) -> Result<(i64, i64), BridgeErr> {
                Err(Trap::ThreadFault.into())
            }
            fn fiber_new(&self, _: u32, _: i64) -> Result<i64, Trap> {
                Err(Trap::FiberFault)
            }
            fn fiber_resume(
                &self,
                _: i64,
                _: i64,
                _: bool,
                _: &mut FuelCell,
                _: &mut i64,
            ) -> Result<(i32, i64), BridgeErr> {
                Err(Trap::FiberFault.into())
            }
            fn fiber_suspend(&self, val: i64) -> Result<i64, BridgeErr> {
                suspend_current_fiber(val).ok_or_else(|| Trap::FiberFault.into())
            }
            fn cap_call(
                &self,
                _: i32,
                _: u32,
                _: u32,
                _: &[i64],
                _: &mut [i64],
                _: u32,
                _: &mut FuelCell,
                _: &mut i64,
            ) -> Result<BridgeCapOutcome, Trap> {
                Err(Trap::CapFault)
            }
        }

        let mut m = IrModule {
            memory: Some(Memory { size_log2: 16 }),
            ..Default::default()
        };
        // f0(arg0: i64, first_resume: i64) -> i64: yields `first_resume`, then returns `99`.
        let mut f0 = Func::new(vec![ValType::I64, ValType::I64], vec![ValType::I64]);
        let r = f0.push_vals(&[3]);
        f0.push_block(
            0,
            &[ValType::I64, ValType::I64],
            &[Inst::Suspend { value: 1 }, Inst::ConstI64(99)],
            Terminator::Return(r),
        );
        m.funcs.push(f0);
        // f1(a: i64, b: i64) -> (i64, i64): serve-handler shape for `try_new_serve`.
        let mut f1 = Func::new(
            vec![ValType::I64, ValType::I64],
            vec![ValType::I64, ValType::I64],
        );
        let r1 = f1.push_vals(&[0, 1]);
        f1.push_block(
            0,
            &[ValType::I64, ValType::I64],
            &[],
            Terminator::Return(r1),
        );
        m.funcs.push(f1);
        temen_verify::verify_module(&m).expect("verify");

        let km = Arc::new(compile_kernel_module(&m, BoundMode::DynamicVmCtx).expect("compile"));
        let mem_win = KernelMemory::try_new(16, &[]).expect("alloc mem");
        let poll = AtomicU64::new(0);
        assert_eq!(Arc::strong_count(&km), 1);

        // 1. Unstarted `try_new` fiber dropped immediately.
        {
            let _f = KernelFiber::try_new(
                Arc::clone(&km),
                0,
                10,
                Arc::clone(&mem_win),
                &poll,
                Arc::new(YieldBridge),
            )
            .expect("try_new");
            assert_eq!(Arc::strong_count(&km), 2);
        }
        assert_eq!(
            Arc::strong_count(&km),
            1,
            "unstarted try_new fiber leaked CompiledKernelModule Arc"
        );

        // 2. Resumed-once and parked mid-yield `try_new` fiber dropped without completing.
        {
            let mut f = KernelFiber::try_new(
                Arc::clone(&km),
                0,
                10,
                Arc::clone(&mem_win),
                &poll,
                Arc::new(YieldBridge),
            )
            .expect("try_new");
            let mut fuel = FuelCell::unlimited();
            let mut tls = 0i64;
            let step = f.resume(42, &mut fuel, &mut tls);
            assert!(
                matches!(step, KernelFiberStep::Suspended(42)),
                "expected Suspended(42), got {step:?}"
            );
            assert_eq!(Arc::strong_count(&km), 2);
        }
        assert_eq!(
            Arc::strong_count(&km),
            1,
            "parked mid-yield fiber leaked CompiledKernelModule Arc"
        );

        // 3. Unstarted `try_new_serve` fiber dropped immediately.
        {
            let _f = KernelFiber::try_new_serve(
                Arc::clone(&km),
                1,
                vec![7, 8],
                Arc::clone(&mem_win),
                &poll,
                None,
                Arc::new(YieldBridge),
            )
            .expect("try_new_serve");
            assert_eq!(Arc::strong_count(&km), 2);
        }
        assert_eq!(
            Arc::strong_count(&km),
            1,
            "unstarted try_new_serve fiber leaked CompiledKernelModule Arc"
        );
    }
}
