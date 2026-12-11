//! Compile verified [`temen_ir::Module`] into flat register-window bytecode (`#3187` / `#3195`).
//!
//! ## Register layout
//! Each function gets a flat register window of `num_regs` 128-bit slots (`Reg`). Every block `bi`
//! owns a contiguous slice `[block_base[bi] .. block_base[bi] + n_vals)`:
//! - `0..b.params.len()` hold block parameters (written by incoming branch edges).
//! - Captures `(anc_blk, anc_val)` are resolved **statically** to `block_base[anc_blk] + anc_val`
//!   so entering a nested block copies zero captures at runtime.
//! - Each instruction that produces `k` values appends them sequentially after the block's params.

use temen_ir::{
    AtomicRmwOp, BinOp, CastOp, CmpOp, ConvOp, FBinOp, FCmpOp, FToI, FUnOp, FloatTy, Func,
    FuncType, IToF, ImplExport, Import, Inst, IntTy, IntUnOp, LoadOp, Module,
    Ordering as IrOrdering, StoreOp, Terminator, TypeEntry, VBitBinOp, VCvtOp, VFCmpOp,
    VFloatBinOp, VFloatUnOp, VICmpOp, VIntBinOp, VIntUnOp, VNarrowOp, VPMinMaxOp, VSatBinOp,
    VShape, VShiftOp, VWidenOp, ValIdx, CAP_DYN_TYPE_ID, CAP_IMPORT_ATTACH_TYPE_ID,
    CAP_IMPORT_TYPE_ID, CAP_SELF_TYPE_ID,
};
use temen_kernel::TypeId;

/// Compilation failure (unsupported Stage-2/link-form op or malformed module).
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum CompileError {
    EmptyFunc(u32),
    Unsupported(&'static str),
    InvalidTypeRef(u32),
    TooManyRegs(u32),
}

impl std::fmt::Display for CompileError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            CompileError::EmptyFunc(idx) => write!(f, "function {idx} has no blocks"),
            CompileError::Unsupported(op) => write!(f, "unsupported op in temen-bytecode: {op}"),
            CompileError::InvalidTypeRef(ty) => write!(f, "invalid function type index {ty}"),
            CompileError::TooManyRegs(idx) => {
                write!(f, "function {idx} exceeds u32 register limit")
            }
        }
    }
}

impl std::error::Error for CompileError {}

/// One parallel-safe register move (`dst = src`) on a branch edge.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct RegMove {
    pub dst: u32,
    pub src: u32,
}

/// Sentinel `BcOp::CapCall::handle` value meaning "no explicit handle register" (`handle = 0`).
pub const CAP_NO_HANDLE: u32 = u32::MAX;

/// Out-of-line payload for `BcOp::AtomicCmpxchg` so `BcOp` stays `<= 24` bytes.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct CmpxchgOp {
    pub dst: u32,
    pub ty: IntTy,
    pub addr: u32,
    pub expected: u32,
    pub replacement: u32,
    pub offset: u64,
}

/// One compiled branch edge (target PC, edge moves, and whether it is a taken back-edge for
/// IR-anchored fuel/poll safepoints per Invariant 9).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct BranchEdge {
    pub target_pc: u32,
    pub moves_start: u32,
    pub moves_len: u16,
    pub is_back_edge: bool,
    /// True when executing `moves` sequentially would clobber a later move's `src` (parallel
    /// scratch copy required); false on the overwhelming majority of SSA loop edges.
    pub aliasing: bool,
}

/// Flat bytecode instruction in a [`CompiledFunc`].
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum BcOp {
    // ---- Constants & refs ----
    ConstI32 {
        dst: u32,
        val: i32,
    },
    ConstI64 {
        dst: u32,
        val: i64,
    },
    ConstF32 {
        dst: u32,
        bits: u32,
    },
    ConstF64 {
        dst: u32,
        bits: u64,
    },
    ConstV128 {
        dst: u32,
        idx: u32,
    },
    RefFunc {
        dst: u32,
        func: u32,
    },

    // ---- Scalar integers (hot non-trapping ops specialized to skip nested BinOp switch) ----
    Add32 {
        dst: u32,
        a: u32,
        b: u32,
    },
    Sub32 {
        dst: u32,
        a: u32,
        b: u32,
    },
    Add64 {
        dst: u32,
        a: u32,
        b: u32,
    },
    Sub64 {
        dst: u32,
        a: u32,
        b: u32,
    },
    IntBin32 {
        dst: u32,
        op: BinOp,
        a: u32,
        b: u32,
    },
    IntBin64 {
        dst: u32,
        op: BinOp,
        a: u32,
        b: u32,
    },
    IntBinImm32 {
        dst: u32,
        op: BinOp,
        a: u32,
        imm: i32,
    },
    IntBinImm64 {
        dst: u32,
        op: BinOp,
        a: u32,
        imm: i64,
    },
    IntCmp32 {
        dst: u32,
        op: CmpOp,
        a: u32,
        b: u32,
    },
    IntCmp64 {
        dst: u32,
        op: CmpOp,
        a: u32,
        b: u32,
    },
    IntCmpImm32 {
        dst: u32,
        op: CmpOp,
        a: u32,
        imm: i32,
    },
    IntCmpImm64 {
        dst: u32,
        op: CmpOp,
        a: u32,
        imm: i64,
    },
    IntUn32 {
        dst: u32,
        op: IntUnOp,
        a: u32,
    },
    IntUn64 {
        dst: u32,
        op: IntUnOp,
        a: u32,
    },
    Eqz32 {
        dst: u32,
        a: u32,
    },
    Eqz64 {
        dst: u32,
        a: u32,
    },
    Convert {
        dst: u32,
        op: ConvOp,
        a: u32,
    },
    Select {
        dst: u32,
        cond: u32,
        a: u32,
        b: u32,
    },

    // ---- Scalar floats ----
    FBin32 {
        dst: u32,
        op: FBinOp,
        a: u32,
        b: u32,
    },
    FBin64 {
        dst: u32,
        op: FBinOp,
        a: u32,
        b: u32,
    },
    FUn32 {
        dst: u32,
        op: FUnOp,
        a: u32,
    },
    FUn64 {
        dst: u32,
        op: FUnOp,
        a: u32,
    },
    Fma32 {
        dst: u32,
        a: u32,
        b: u32,
        c: u32,
    },
    Fma64 {
        dst: u32,
        a: u32,
        b: u32,
        c: u32,
    },
    FCmp32 {
        dst: u32,
        op: FCmpOp,
        a: u32,
        b: u32,
    },
    FCmp64 {
        dst: u32,
        op: FCmpOp,
        a: u32,
        b: u32,
    },
    FToISat {
        dst: u32,
        op: FToI,
        a: u32,
    },
    FToITrap {
        dst: u32,
        op: FToI,
        a: u32,
    },
    IToF {
        dst: u32,
        op: IToF,
        a: u32,
    },
    Cast {
        dst: u32,
        op: CastOp,
        a: u32,
    },

    // ---- Linear memory (hot i32/i64 load/store specialized to skip LoadOp/StoreOp match) ----
    Load32 {
        dst: u32,
        addr: u32,
        offset: u64,
    },
    Load64 {
        dst: u32,
        addr: u32,
        offset: u64,
    },
    Store32 {
        addr: u32,
        val: u32,
        offset: u64,
    },
    Store64 {
        addr: u32,
        val: u32,
        offset: u64,
    },
    Load {
        dst: u32,
        op: LoadOp,
        addr: u32,
        offset: u64,
    },
    Store {
        op: StoreOp,
        addr: u32,
        val: u32,
        offset: u64,
    },
    MemCopy {
        dst_addr: u32,
        src_addr: u32,
        len: u32,
    },
    MemMove {
        dst_addr: u32,
        src_addr: u32,
        len: u32,
    },
    MemFill {
        dst_addr: u32,
        val: u32,
        len: u32,
    },

    // ---- Atomics, futex, TLS ----
    AtomicLoad {
        dst: u32,
        ty: IntTy,
        addr: u32,
        offset: u64,
    },
    AtomicStore {
        ty: IntTy,
        addr: u32,
        val: u32,
        offset: u64,
    },
    AtomicRmw {
        dst: u32,
        ty: IntTy,
        op: AtomicRmwOp,
        addr: u32,
        val: u32,
        offset: u64,
    },
    AtomicCmpxchg {
        idx: u32,
    },
    AtomicFence {
        order: IrOrdering,
    },
    MemoryWait {
        dst: u32,
        ty: IntTy,
        addr: u32,
        expected: u32,
        timeout: u32,
    },
    MemoryNotify {
        dst: u32,
        addr: u32,
        count: u32,
    },
    VcpuTlsGet {
        dst: u32,
    },
    VcpuTlsSet {
        val: u32,
    },

    // ---- Threads & fibers ----
    ThreadSpawn {
        dst: u32,
        func: u32,
        arg0: u32,
        arg1: u32,
    },
    ThreadJoin {
        dst: u32,
        handle: u32,
    },
    ContNew {
        dst: u32,
        func: u32,
        arg0: u32,
    },
    ContResume {
        dst: u32,
        k: u32,
        arg: u32,
        block: bool,
    },
    Suspend {
        dst: u32,
        val: u32,
    },

    // ---- Intra-Context setjmp/longjmp ----
    SetJmp {
        dst: u32,
        buf: u32,
    },
    LongJmp {
        buf: u32,
        val: u32,
    },

    // ---- Calls & capability dispatch ----
    Call {
        dst: u32,
        nresults: u8,
        func: u32,
        args_start: u32,
        args_len: u16,
    },
    CallIndirect {
        dst: u32,
        nresults: u8,
        expected_type: TypeId,
        idx: u32,
        args_start: u32,
        args_len: u16,
    },
    CapCall {
        dst: u32,
        nresults: u8,
        type_id: u32,
        op: u32,
        handle: u32,
        args_start: u32,
        args_len: u16,
    },

    // ---- Terminators ----
    Br {
        edge: u32,
    },
    BrIf {
        cond: u32,
        then_edge: u32,
        else_edge: u32,
    },
    BrTable {
        idx: u32,
        edges_start: u32,
        edges_len: u32,
        default_edge: u32,
    },
    Return {
        vals_start: u32,
        vals_len: u16,
    },
    ReturnCall {
        func: u32,
        args_start: u32,
        args_len: u16,
    },
    ReturnCallIndirect {
        expected_type: TypeId,
        idx: u32,
        args_start: u32,
        args_len: u16,
    },
    Unreachable,

    // ---- Core SIMD ----
    V128Load {
        dst: u32,
        addr: u32,
        offset: u64,
    },
    V128Store {
        addr: u32,
        val: u32,
        offset: u64,
    },
    Splat {
        dst: u32,
        shape: VShape,
        a: u32,
    },
    ExtractLane {
        dst: u32,
        shape: VShape,
        lane: u8,
        signed: bool,
        a: u32,
    },
    ReplaceLane {
        dst: u32,
        shape: VShape,
        lane: u8,
        a: u32,
        val: u32,
    },
    VIntBin {
        dst: u32,
        shape: VShape,
        op: VIntBinOp,
        a: u32,
        b: u32,
    },
    VFloatBin {
        dst: u32,
        shape: VShape,
        op: VFloatBinOp,
        a: u32,
        b: u32,
    },
    VBitBin {
        dst: u32,
        op: VBitBinOp,
        a: u32,
        b: u32,
    },
    VNot {
        dst: u32,
        a: u32,
    },
    Bitselect {
        dst: u32,
        a: u32,
        b: u32,
        mask: u32,
    },
    Shuffle {
        dst: u32,
        lanes_idx: u32,
        a: u32,
        b: u32,
    },
    Swizzle {
        dst: u32,
        a: u32,
        b: u32,
    },
    // ---- Extended SIMD ----
    VIntCmp {
        dst: u32,
        shape: VShape,
        op: VICmpOp,
        a: u32,
        b: u32,
    },
    VFloatCmp {
        dst: u32,
        shape: VShape,
        op: VFCmpOp,
        a: u32,
        b: u32,
    },
    VShift {
        dst: u32,
        shape: VShape,
        op: VShiftOp,
        a: u32,
        amt: u32,
    },
    VIntUn {
        dst: u32,
        shape: VShape,
        op: VIntUnOp,
        a: u32,
    },
    VSatBin {
        dst: u32,
        shape: VShape,
        op: VSatBinOp,
        a: u32,
        b: u32,
    },
    VWiden {
        dst: u32,
        shape: VShape,
        op: VWidenOp,
        a: u32,
    },
    VNarrow {
        dst: u32,
        shape: VShape,
        op: VNarrowOp,
        a: u32,
        b: u32,
    },
    VConvert {
        dst: u32,
        op: VCvtOp,
        a: u32,
    },
    VPMinMax {
        dst: u32,
        shape: VShape,
        op: VPMinMaxOp,
        a: u32,
        b: u32,
    },
    VPopcnt {
        dst: u32,
        a: u32,
    },
    VAvgr {
        dst: u32,
        shape: VShape,
        a: u32,
        b: u32,
    },
    VDot {
        dst: u32,
        a: u32,
        b: u32,
    },
    VDotI8 {
        dst: u32,
        a: u32,
        b: u32,
    },
    VExtMul {
        dst: u32,
        shape: VShape,
        op: VWidenOp,
        a: u32,
        b: u32,
    },
    VExtAddPairwise {
        dst: u32,
        shape: VShape,
        signed: bool,
        a: u32,
    },
    VQ15MulrSat {
        dst: u32,
        a: u32,
        b: u32,
    },
    VFma {
        dst: u32,
        shape: VShape,
        neg: bool,
        a: u32,
        b: u32,
        c: u32,
    },
    VAnyTrue {
        dst: u32,
        a: u32,
    },
    VAllTrue {
        dst: u32,
        shape: VShape,
        a: u32,
    },
    VBitmask {
        dst: u32,
        shape: VShape,
        a: u32,
    },
    VFloatUn {
        dst: u32,
        shape: VShape,
        op: VFloatUnOp,
        a: u32,
    },
    /// Read the active context's durable shadow-region base (`Inst::DurableShadowBase`, `#3203`).
    DurableShadowBase {
        dst: u32,
    },
    // ---- Stage 4 PIC shared-library ops (`#3192`, all <= 16 bytes — zero `BcOp` size growth) ----
    PicDataSelf {
        dst: u32,
        offset: u64,
        tls: bool,
    },
    PicDataSym {
        dst: u32,
        sym_idx: u32,
        addend: i64,
    },
    PicDataTop {
        dst: u32,
    },
    PicRefFunc {
        dst: u32,
        func: u32,
    },
    PicRefSym {
        dst: u32,
        sym_idx: u32,
    },
    PicCallSym {
        dst: u32,
        sym_idx: u32,
        args_start: u32,
        args_len: u16,
        nresults: u8,
    },
    PicThreadSpawn {
        dst: u32,
        func: u32,
        arg0: u32,
        arg1: u32,
    },
}

const _: () = assert!(core::mem::size_of::<BcOp>() <= 24);

/// One compiled function in [`Code`].
#[derive(Clone, Debug)]
pub struct CompiledFunc {
    pub num_params: u16,
    pub num_results: u8,
    pub result_types: Vec<temen_ir::ValType>,
    pub num_regs: u32,
    pub type_id: TypeId,
    pub ops: Vec<BcOp>,
    pub edges: Vec<BranchEdge>,
    pub moves: Vec<RegMove>,
    pub arg_regs: Vec<u32>,
    /// Out-of-line 16-byte constants/shuffle masks indexed by `BcOp::ConstV128` / `BcOp::Shuffle`.
    pub v128_pool: Vec<[u8; 16]>,
    /// Out-of-line `AtomicCmpxchg` payloads indexed by `BcOp::AtomicCmpxchg`.
    pub cmpxchg_ops: Vec<CmpxchgOp>,
    /// 1:1 with `ops`: `(block, inst)` IR location for every bytecode PC (`inst == block.insts.len()`
    /// for terminators), used by the debugger and trap backtraces (`#3203`).
    pub pc_to_ir: Vec<(u32, u32)>,
    /// Per-block SSA `ValIdx -> reg` map retained for `debug.var` (`Ssa`, `SsaList`, `WindowVia`).
    pub val_regs: Vec<Vec<u32>>,
    /// Per-block SSA `ValIdx -> defining inst + 1` (`0` for block params and captures, `ii + 1`
    /// for results of instruction `ii`) so debugger reads return `None` before the defining
    /// instruction has executed.
    pub val_def_inst: Vec<Vec<u32>>,
}

/// Initial static data segment copied into a fresh domain window.
#[derive(Clone, Debug)]
pub struct InitialData {
    pub offset: u64,
    pub readonly: bool,
    pub bytes: Vec<u8>,
}

/// Stage 4 compile-once PIC shared-library metadata attached to [`Code`] (`#3192`).
#[derive(Clone, Debug)]
pub struct BcPicMeta {
    pub layout: temen_ir::PicLayout,
    pub unit_exports: Vec<(String, u32)>,
    pub data_exports: Vec<temen_ir::DataExport>,
    pub raw_data: Vec<temen_ir::Data>,
    pub raw_tls: Vec<temen_ir::Data>,
    pub data_ptrs: Vec<temen_ir::DataPtr>,
    pub data_funcrefs: Vec<temen_ir::DataFuncref>,
    pub data_funcref_slots: Vec<u64>,
    pub data_span: u64,
    pub tls_span: u64,
    pub entry_params: Box<[temen_ir::ValType]>,
    pub entry_results: Box<[temen_ir::ValType]>,
    pub unit_flags: u8,
}

/// Compiled, immutable module artifact for `Engine::Bytecode`.
#[derive(Clone, Debug)]
pub struct Code {
    pub funcs: Vec<CompiledFunc>,
    pub func_type_ids: Vec<TypeId>,
    pub fn_table_mask: u32,
    pub memory_size_log2: Option<u8>,
    /// Declared durable shadow arena (`Memory.shadow`), if any.
    pub shadow: Option<temen_ir::durable_abi::ShadowArena>,
    /// True if the module carries durable unwind instrumentation (`Inst::DurableShadowBase`).
    pub durable_instrumented: bool,
    /// Optional module debug info (`Module.debug_info`) for `IrPc` / `debug.var` inspection.
    pub debug_info: Option<std::sync::Arc<temen_ir::DebugInfo>>,
    pub initial_data: Vec<InitialData>,
    pub exports: Vec<(String, u32)>,
    pub types: Vec<TypeEntry>,
    pub imports: Vec<Import>,
    pub impl_exports: Vec<ImplExport>,
    /// Durable tainted function signatures populated by `temen-runtime` for durable modules.
    pub tainted_sigs: Vec<FuncType>,
    /// True if the module's child entry function satisfies `temen_ir::child_entry_ok`.
    pub child_entry_ok: bool,
    /// Original verified IR module for base modules (`ref_func_slots.is_none()`), matching
    /// `CompiledKernelModule::source_module` so wasm-JIT leaf/module offers and demand paging
    /// can inspect the module without re-plumbing every embedder.
    pub source_module: Option<std::sync::Arc<Module>>,
    /// Stage 4 PIC shared-library metadata (`Some` iff compiled via [`compile_library`]).
    pub pic_meta: Option<Box<BcPicMeta>>,
    /// Cold per-function register types (`1:1` with `funcs`, each `0..num_regs`), stored
    /// out-of-line from [`CompiledFunc`] so hot dispatch stride and layout are unchanged.
    /// Used only by host-captured `FrameSnap` capture & untrusted thaw validation (`#3318`, `#3034`).
    pub func_reg_types: Vec<Vec<temen_ir::ValType>>,
}

impl Code {
    /// Look up an exported function index by name.
    pub fn export_func(&self, name: &str) -> Option<u32> {
        self.exports
            .iter()
            .find(|(n, _)| n == name)
            .map(|(_, idx)| *idx)
    }

    /// Resolve an indirect function-table index with §3c power-of-two masking and canonical
    /// 64-bit structural [`TypeId`] check.
    #[inline]
    pub fn resolve_indirect(&self, idx: i32, expected: TypeId) -> Option<u32> {
        if self.funcs.is_empty() {
            return None;
        }
        let slot = (idx as u32) & self.fn_table_mask;
        let &got = self.func_type_ids.get(slot as usize)?;
        (got == expected).then_some(slot)
    }
}

fn func_sig(m: &Module, ty: u32) -> Result<&FuncType, CompileError> {
    match m.types.get(ty as usize) {
        Some(TypeEntry::Func(ft)) => Ok(ft),
        _ => Err(CompileError::InvalidTypeRef(ty)),
    }
}

struct BcPicIndex {
    layout: temen_ir::PicLayout,
    data_sym_idx: std::collections::HashMap<(String, bool), u32>,
    ref_sym_idx: std::collections::HashMap<String, u32>,
    call_sym_idx: std::collections::HashMap<u32, u32>,
}

impl BcPicIndex {
    fn from_layout(layout: temen_ir::PicLayout) -> Self {
        let data_sym_idx = layout
            .data_syms
            .iter()
            .enumerate()
            .map(|(i, k)| (k.clone(), i as u32))
            .collect();
        let ref_sym_idx = layout
            .ref_syms
            .iter()
            .enumerate()
            .map(|(i, k)| (k.clone(), i as u32))
            .collect();
        let call_sym_idx = layout
            .call_syms
            .iter()
            .enumerate()
            .map(|(i, &imp)| (imp, i as u32))
            .collect();
        Self {
            layout,
            data_sym_idx,
            ref_sym_idx,
            call_sym_idx,
        }
    }
}

/// Compile a verified [`Module`] into [`Code`].
pub fn compile_module(m: &Module) -> Result<Code, CompileError> {
    compile_module_inner(m, None, None)
}

/// Compile a verified [`Module`] or §22 guest-JIT unit into [`Code`].
///
/// When `ref_func_slots` is `Some`, `Inst::RefFunc { func }` lowers to `ref_func_slots[func]`
/// (the unit's reserved slots in the domain's dispatch table, DESIGN.md §22 "Unit-own funcrefs").
pub fn compile_module_with_ref_slots(
    m: &Module,
    ref_func_slots: Option<&[u32]>,
) -> Result<Code, CompileError> {
    compile_module_inner(m, ref_func_slots, None)
}

/// Compile a verified object-dialect [`temen_ir::LinkUnit`] **once** into a position-independent
/// [`Code`] artifact for Stage 4 shared libraries (`#3192`).
pub fn compile_library(unit: &temen_ir::LinkUnit) -> Result<Code, CompileError> {
    compile_module_inner(&unit.module, None, Some(unit))
}

fn compile_module_inner(
    m: &Module,
    ref_func_slots: Option<&[u32]>,
    pic_unit: Option<&temen_ir::LinkUnit>,
) -> Result<Code, CompileError> {
    let pic_index = pic_unit.map(|_| BcPicIndex::from_layout(temen_ir::PicLayout::from_module(m)));
    let func_results: Vec<u8> = m.funcs.iter().map(|f| f.results.len() as u8).collect();
    let func_type_ids: Vec<TypeId> = m
        .funcs
        .iter()
        .map(|f| TypeId::of_sig(&f.params, &f.results))
        .collect();
    let mut funcs = Vec::with_capacity(m.funcs.len());
    let mut func_reg_types = Vec::with_capacity(m.funcs.len());
    for (idx, f) in m.funcs.iter().enumerate() {
        let (cf, rtypes) = compile_func(
            m,
            idx as u32,
            f,
            &func_results,
            func_type_ids[idx],
            ref_func_slots,
            pic_index.as_ref(),
        )?;
        funcs.push(cf);
        func_reg_types.push(rtypes);
    }
    let fn_table_mask = (m.funcs.len().max(1).next_power_of_two() - 1) as u32;
    let initial_data = m
        .data
        .iter()
        .map(|d| InitialData {
            offset: d.offset,
            readonly: d.readonly,
            bytes: d.bytes.clone(),
        })
        .collect();
    let exports: Vec<(String, u32)> = m.exports.iter().map(|e| (e.name.clone(), e.func)).collect();
    // #2219: §14 child images always enter at function 0 (`temen_ir::check_spawn_record`),
    // even when other functions carry non-zero `"main"` / `"_start"` exports.
    let child_entry_ok = m
        .funcs
        .first()
        .is_some_and(|f| temen_ir::child_entry_ok(&f.params, &f.results));

    let durable_instrumented = temen_ir::module_is_durable(m);
    let pic_meta = match (pic_unit, pic_index) {
        (Some(u), Some(pi)) => Some(Box::new(BcPicMeta {
            layout: pi.layout,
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
            unit_flags: temen_ir::pic_unit_flags(m),
        })),
        _ => None,
    };

    Ok(Code {
        funcs,
        func_type_ids,
        fn_table_mask,
        memory_size_log2: m.memory.as_ref().map(|mem| mem.size_log2),
        shadow: m.memory.as_ref().and_then(|mem| mem.shadow),
        durable_instrumented,
        debug_info: m.debug_info.clone().map(std::sync::Arc::new),
        initial_data,
        exports,
        types: m.types.clone(),
        imports: m.imports.clone(),
        impl_exports: m.impl_exports.clone(),
        tainted_sigs: Vec::new(),
        child_entry_ok,
        source_module: (ref_func_slots.is_none() && pic_unit.is_none())
            .then(|| std::sync::Arc::new(m.clone())),
        pic_meta,
        func_reg_types,
    })
}

fn push_inst_result_types(
    m: &Module,
    inst: &Inst,
    cur_regs: &[u32],
    reg_types: &mut Vec<temen_ir::ValType>,
) -> Result<u32, CompileError> {
    use temen_ir::ValType;
    let before = reg_types.len();
    match inst {
        Inst::Store { .. }
        | Inst::MemCopy { .. }
        | Inst::MemMove { .. }
        | Inst::MemFill { .. }
        | Inst::AtomicStore { .. }
        | Inst::AtomicFence { .. }
        | Inst::VcpuTlsSet { .. }
        | Inst::LongJmp { .. }
        | Inst::V128Store { .. } => {}
        Inst::ConstI32(_)
        | Inst::IntCmp { .. }
        | Inst::IntCmpImm { .. }
        | Inst::Eqz { .. }
        | Inst::FCmp { .. }
        | Inst::RefFunc { .. }
        | Inst::RefSym { .. }
        | Inst::ExportHandle { .. }
        | Inst::ImportAttach { .. }
        | Inst::CapSelfTypeId { .. }
        | Inst::CapSelfCovers { .. }
        | Inst::SetJmp { .. }
        | Inst::ThreadSpawn { .. }
        | Inst::MemoryWait { .. }
        | Inst::MemoryNotify { .. }
        | Inst::VAnyTrue { .. }
        | Inst::VAllTrue { .. }
        | Inst::VBitmask { .. } => reg_types.push(ValType::I32),
        Inst::ConstI64(_)
        | Inst::DataSym(_)
        | Inst::DataSelf { .. }
        | Inst::DataTop
        | Inst::VcpuTlsGet
        | Inst::DurableShadowBase
        | Inst::ContNew { .. }
        | Inst::Suspend { .. } => reg_types.push(ValType::I64),
        Inst::ConstF32(_) => reg_types.push(ValType::F32),
        Inst::ConstF64(_) => reg_types.push(ValType::F64),
        Inst::IntBin { ty, .. }
        | Inst::IntBinImm { ty, .. }
        | Inst::IntUn { ty, .. }
        | Inst::AtomicLoad { ty, .. }
        | Inst::AtomicRmw { ty, .. }
        | Inst::AtomicCmpxchg { ty, .. } => reg_types.push(ty.val()),
        Inst::FBin { ty, .. } | Inst::FUn { ty, .. } | Inst::Fma { ty, .. } => {
            reg_types.push(ty.val());
        }
        Inst::Convert { op, .. } => reg_types.push(op.sig().2),
        Inst::Cast { op, .. } => reg_types.push(op.sig().2),
        Inst::FToISat { op, .. } | Inst::FToITrap { op, .. } => reg_types.push(op.parts().1.val()),
        Inst::IToFConv { op, .. } => reg_types.push(op.parts().1.val()),
        Inst::Load { op, .. } => reg_types.push(op.info().1),
        Inst::Select { a, .. } => {
            let reg = cur_regs
                .get(*a as usize)
                .copied()
                .ok_or(CompileError::Unsupported("select operand out of range"))?;
            let ty = reg_types
                .get(reg as usize)
                .copied()
                .ok_or(CompileError::Unsupported("select reg type out of range"))?;
            reg_types.push(ty);
        }
        Inst::ExtractLane { shape, .. } => reg_types.push(shape.lane_val()),
        Inst::ConstV128(_)
        | Inst::V128Load { .. }
        | Inst::Splat { .. }
        | Inst::ReplaceLane { .. }
        | Inst::VIntBin { .. }
        | Inst::VIntCmp { .. }
        | Inst::VFloatCmp { .. }
        | Inst::VShift { .. }
        | Inst::VIntUn { .. }
        | Inst::VSatBin { .. }
        | Inst::VWiden { .. }
        | Inst::VNarrow { .. }
        | Inst::VConvert { .. }
        | Inst::VPMinMax { .. }
        | Inst::VPopcnt { .. }
        | Inst::VAvgr { .. }
        | Inst::VDot { .. }
        | Inst::VDotI8 { .. }
        | Inst::VExtMul { .. }
        | Inst::VExtAddPairwise { .. }
        | Inst::VQ15MulrSat { .. }
        | Inst::VFma { .. }
        | Inst::VFloatBin { .. }
        | Inst::VFloatUn { .. }
        | Inst::VBitBin { .. }
        | Inst::VNot { .. }
        | Inst::Bitselect { .. }
        | Inst::Shuffle { .. }
        | Inst::Swizzle { .. } => reg_types.push(ValType::V128),
        Inst::Call { func, .. } => {
            if let Some(callee) = m.funcs.get(*func as usize) {
                reg_types.extend_from_slice(&callee.results);
            }
        }
        Inst::CallIndirect(c) => reg_types.extend_from_slice(&func_sig(m, c.ty)?.results),
        Inst::CapCall(c) => reg_types.extend_from_slice(&func_sig(m, c.sig)?.results),
        Inst::CallImport(c) => {
            let sig = m
                .import_op_sig(c.import, c.op)
                .ok_or(CompileError::InvalidTypeRef(c.import))?;
            reg_types.extend_from_slice(&sig.results);
        }
        Inst::CallSym(c) => {
            let sig = m
                .import_op_sig(c.import, 0)
                .ok_or(CompileError::InvalidTypeRef(c.import))?;
            reg_types.extend_from_slice(&sig.results);
        }
        Inst::CallImportDyn(c) => {
            let sig = m
                .interface_ops(c.ty)
                .and_then(|v| v.get(c.op as usize).copied())
                .ok_or(CompileError::InvalidTypeRef(c.ty))?;
            reg_types.extend_from_slice(&sig.results);
        }
        Inst::ContResume { .. } => {
            reg_types.push(ValType::I32);
            reg_types.push(ValType::I64);
        }
        Inst::ThreadJoin { .. } => {
            reg_types.push(ValType::I64);
            reg_types.push(ValType::I64);
        }
    }
    Ok((reg_types.len() - before) as u32)
}

fn inst_result_count(m: &Module, inst: &Inst, func_results: &[u8]) -> Result<u32, CompileError> {
    Ok(match inst {
        Inst::Store { .. }
        | Inst::MemCopy { .. }
        | Inst::MemMove { .. }
        | Inst::MemFill { .. }
        | Inst::AtomicStore { .. }
        | Inst::AtomicFence { .. }
        | Inst::VcpuTlsSet { .. }
        | Inst::LongJmp { .. }
        | Inst::V128Store { .. } => 0,
        Inst::Call { func, .. } => u32::from(*func_results.get(*func as usize).unwrap_or(&0)),
        Inst::CallIndirect(c) => func_sig(m, c.ty)?.results.len() as u32,
        Inst::CapCall(c) => func_sig(m, c.sig)?.results.len() as u32,
        Inst::CallImport(c) => m
            .import_op_sig(c.import, c.op)
            .ok_or(CompileError::InvalidTypeRef(c.import))?
            .results
            .len() as u32,
        Inst::CallSym(c) => m
            .import_op_sig(c.import, 0)
            .ok_or(CompileError::InvalidTypeRef(c.import))?
            .results
            .len() as u32,
        Inst::CallImportDyn(c) => m
            .interface_ops(c.ty)
            .and_then(|v| v.get(c.op as usize).copied())
            .ok_or(CompileError::InvalidTypeRef(c.ty))?
            .results
            .len() as u32,
        Inst::ContResume { .. } | Inst::ThreadJoin { .. } => 2,
        _ => 1,
    })
}

fn compile_func(
    m: &Module,
    func_idx: u32,
    f: &Func,
    func_results: &[u8],
    type_id: TypeId,
    ref_func_slots: Option<&[u32]>,
    pic_index: Option<&BcPicIndex>,
) -> Result<(CompiledFunc, Vec<temen_ir::ValType>), CompileError> {
    if f.blocks.is_empty() {
        return Err(CompileError::EmptyFunc(func_idx));
    }

    // Pass 1: assign a flat register index and verified `ValType` to every block-local ValIdx.
    // Captures alias the ancestor's register directly (zero runtime copies).
    let mut val_regs: Vec<Vec<u32>> = Vec::with_capacity(f.blocks.len());
    let mut val_def_inst: Vec<Vec<u32>> = Vec::with_capacity(f.blocks.len());
    let mut param_bases: Vec<u32> = Vec::with_capacity(f.blocks.len());
    let mut reg_types: Vec<temen_ir::ValType> = Vec::new();
    let mut next_reg: u32 = 0;

    for b in &f.blocks {
        let cap = b.params.len() + b.captures.len() + b.insts.len();
        let mut regs = Vec::with_capacity(cap);
        let mut defs = Vec::with_capacity(cap);
        param_bases.push(next_reg);
        for &pty in &b.params {
            regs.push(next_reg);
            defs.push(0);
            reg_types.push(pty);
            next_reg = next_reg
                .checked_add(1)
                .ok_or(CompileError::TooManyRegs(func_idx))?;
        }
        for &(anc_blk, anc_val) in &b.captures {
            let r = val_regs[anc_blk as usize][anc_val as usize];
            regs.push(r);
            defs.push(0);
        }
        for (ii, inst) in b.insts.iter().enumerate() {
            let n = push_inst_result_types(m, inst, &regs, &mut reg_types)?;
            let def_after = (ii as u32).saturating_add(1);
            for _ in 0..n {
                regs.push(next_reg);
                defs.push(def_after);
                next_reg = next_reg
                    .checked_add(1)
                    .ok_or(CompileError::TooManyRegs(func_idx))?;
            }
        }
        val_regs.push(regs);
        val_def_inst.push(defs);
    }
    debug_assert_eq!(reg_types.len(), next_reg as usize);

    // Pass 2: emit instructions per block, recording each block's starting PC and pending
    // branch edge targets to patch in Pass 3.
    let mut ops: Vec<BcOp> = Vec::new();
    let mut pc_to_ir: Vec<(u32, u32)> = Vec::new();
    let mut edges: Vec<BranchEdge> = Vec::new();
    let mut edge_targets: Vec<u32> = Vec::new();
    let mut moves: Vec<RegMove> = Vec::new();
    let mut arg_regs: Vec<u32> = Vec::new();
    let mut v128_pool: Vec<[u8; 16]> = Vec::new();
    let mut cmpxchg_ops: Vec<CmpxchgOp> = Vec::new();
    let mut block_pcs: Vec<u32> = Vec::with_capacity(f.blocks.len());

    let push_args = |arg_regs: &mut Vec<u32>, map: &[u32], args: &[ValIdx]| -> (u32, u16) {
        let start = arg_regs.len() as u32;
        for &v in args {
            arg_regs.push(map[v as usize]);
        }
        (start, args.len() as u16)
    };

    let push_edge = |edges: &mut Vec<BranchEdge>,
                     edge_targets: &mut Vec<u32>,
                     moves: &mut Vec<RegMove>,
                     cur_blk: u32,
                     cur_map: &[u32],
                     target_blk: u32,
                     args: &[ValIdx]|
     -> u32 {
        let moves_start = moves.len() as u32;
        let dst_base = param_bases[target_blk as usize];
        for (i, &v) in args.iter().enumerate() {
            let dst = dst_base + i as u32;
            let src = cur_map[v as usize];
            if dst != src {
                moves.push(RegMove { dst, src });
            }
        }
        let edge_moves = &mut moves[moves_start as usize..];
        // For a 2-move acyclic chain (r0 <- r1, r1 <- r2), swapping eliminates aliasing.
        if edge_moves.len() == 2
            && edge_moves[0].dst == edge_moves[1].src
            && edge_moves[1].dst != edge_moves[0].src
        {
            edge_moves.swap(0, 1);
        }
        let mut aliasing = false;
        for i in 0..edge_moves.len() {
            let d = edge_moves[i].dst;
            if edge_moves[i + 1..].iter().any(|later| later.src == d) {
                aliasing = true;
                break;
            }
        }
        let moves_len = edge_moves.len() as u16;
        let edge_idx = edges.len() as u32;
        edges.push(BranchEdge {
            target_pc: 0, // patched in Pass 3
            moves_start,
            moves_len,
            is_back_edge: target_blk <= cur_blk,
            aliasing,
        });
        edge_targets.push(target_blk);
        edge_idx
    };

    for (bi, b) in f.blocks.iter().enumerate() {
        block_pcs.push(ops.len() as u32);
        let map = &val_regs[bi];
        let mut cursor = b.params.len() + b.captures.len();
        let r = |v: ValIdx| map[v as usize];

        for (ii, inst) in b.insts.iter().enumerate() {
            let nres = inst_result_count(m, inst, func_results)?;
            let dst = if nres > 0 { map[cursor] } else { 0 };
            cursor += nres as usize;

            let bc = match inst {
                Inst::ConstI32(val) => BcOp::ConstI32 { dst, val: *val },
                Inst::ConstI64(val) => BcOp::ConstI64 { dst, val: *val },
                Inst::ConstF32(bits) => BcOp::ConstF32 { dst, bits: *bits },
                Inst::ConstF64(bits) => BcOp::ConstF64 { dst, bits: *bits },
                Inst::ConstV128(bytes) => {
                    let idx = v128_pool.len() as u32;
                    v128_pool.push(*bytes);
                    BcOp::ConstV128 { dst, idx }
                }
                Inst::RefFunc { func } => {
                    if pic_index.is_some() {
                        BcOp::PicRefFunc { dst, func: *func }
                    } else {
                        let slot = ref_func_slots
                            .and_then(|slots| slots.get(*func as usize).copied())
                            .unwrap_or(*func);
                        BcOp::RefFunc { dst, func: slot }
                    }
                }

                Inst::IntBin {
                    ty: IntTy::I32,
                    op: BinOp::Add,
                    a,
                    b,
                } => BcOp::Add32 {
                    dst,
                    a: r(*a),
                    b: r(*b),
                },
                Inst::IntBin {
                    ty: IntTy::I32,
                    op: BinOp::Sub,
                    a,
                    b,
                } => BcOp::Sub32 {
                    dst,
                    a: r(*a),
                    b: r(*b),
                },
                Inst::IntBin {
                    ty: IntTy::I32,
                    op,
                    a,
                    b,
                } => BcOp::IntBin32 {
                    dst,
                    op: *op,
                    a: r(*a),
                    b: r(*b),
                },
                Inst::IntBin {
                    ty: IntTy::I64,
                    op: BinOp::Add,
                    a,
                    b,
                } => BcOp::Add64 {
                    dst,
                    a: r(*a),
                    b: r(*b),
                },
                Inst::IntBin {
                    ty: IntTy::I64,
                    op: BinOp::Sub,
                    a,
                    b,
                } => BcOp::Sub64 {
                    dst,
                    a: r(*a),
                    b: r(*b),
                },
                Inst::IntBin {
                    ty: IntTy::I64,
                    op,
                    a,
                    b,
                } => BcOp::IntBin64 {
                    dst,
                    op: *op,
                    a: r(*a),
                    b: r(*b),
                },
                Inst::IntBinImm {
                    ty: IntTy::I32,
                    op,
                    a,
                    imm,
                } => BcOp::IntBinImm32 {
                    dst,
                    op: *op,
                    a: r(*a),
                    imm: *imm as i32,
                },
                Inst::IntBinImm {
                    ty: IntTy::I64,
                    op,
                    a,
                    imm,
                } => BcOp::IntBinImm64 {
                    dst,
                    op: *op,
                    a: r(*a),
                    imm: *imm,
                },
                Inst::IntCmp {
                    ty: IntTy::I32,
                    op,
                    a,
                    b,
                } => BcOp::IntCmp32 {
                    dst,
                    op: *op,
                    a: r(*a),
                    b: r(*b),
                },
                Inst::IntCmp {
                    ty: IntTy::I64,
                    op,
                    a,
                    b,
                } => BcOp::IntCmp64 {
                    dst,
                    op: *op,
                    a: r(*a),
                    b: r(*b),
                },
                Inst::IntCmpImm {
                    ty: IntTy::I32,
                    op,
                    a,
                    imm,
                } => BcOp::IntCmpImm32 {
                    dst,
                    op: *op,
                    a: r(*a),
                    imm: *imm as i32,
                },
                Inst::IntCmpImm {
                    ty: IntTy::I64,
                    op,
                    a,
                    imm,
                } => BcOp::IntCmpImm64 {
                    dst,
                    op: *op,
                    a: r(*a),
                    imm: *imm,
                },
                Inst::IntUn {
                    ty: IntTy::I32,
                    op,
                    a,
                } => BcOp::IntUn32 {
                    dst,
                    op: *op,
                    a: r(*a),
                },
                Inst::IntUn {
                    ty: IntTy::I64,
                    op,
                    a,
                } => BcOp::IntUn64 {
                    dst,
                    op: *op,
                    a: r(*a),
                },
                Inst::Eqz { ty: IntTy::I32, a } => BcOp::Eqz32 { dst, a: r(*a) },
                Inst::Eqz { ty: IntTy::I64, a } => BcOp::Eqz64 { dst, a: r(*a) },
                Inst::Convert { op, a } => BcOp::Convert {
                    dst,
                    op: *op,
                    a: r(*a),
                },
                Inst::Select { cond, a, b } => BcOp::Select {
                    dst,
                    cond: r(*cond),
                    a: r(*a),
                    b: r(*b),
                },

                Inst::FBin {
                    ty: FloatTy::F32,
                    op,
                    a,
                    b,
                } => BcOp::FBin32 {
                    dst,
                    op: *op,
                    a: r(*a),
                    b: r(*b),
                },
                Inst::FBin {
                    ty: FloatTy::F64,
                    op,
                    a,
                    b,
                } => BcOp::FBin64 {
                    dst,
                    op: *op,
                    a: r(*a),
                    b: r(*b),
                },
                Inst::FUn {
                    ty: FloatTy::F32,
                    op,
                    a,
                } => BcOp::FUn32 {
                    dst,
                    op: *op,
                    a: r(*a),
                },
                Inst::FUn {
                    ty: FloatTy::F64,
                    op,
                    a,
                } => BcOp::FUn64 {
                    dst,
                    op: *op,
                    a: r(*a),
                },
                Inst::Fma {
                    ty: FloatTy::F32,
                    a,
                    b,
                    c,
                } => BcOp::Fma32 {
                    dst,
                    a: r(*a),
                    b: r(*b),
                    c: r(*c),
                },
                Inst::Fma {
                    ty: FloatTy::F64,
                    a,
                    b,
                    c,
                } => BcOp::Fma64 {
                    dst,
                    a: r(*a),
                    b: r(*b),
                    c: r(*c),
                },
                Inst::FCmp {
                    ty: FloatTy::F32,
                    op,
                    a,
                    b,
                } => BcOp::FCmp32 {
                    dst,
                    op: *op,
                    a: r(*a),
                    b: r(*b),
                },
                Inst::FCmp {
                    ty: FloatTy::F64,
                    op,
                    a,
                    b,
                } => BcOp::FCmp64 {
                    dst,
                    op: *op,
                    a: r(*a),
                    b: r(*b),
                },
                Inst::FToISat { op, a } => BcOp::FToISat {
                    dst,
                    op: *op,
                    a: r(*a),
                },
                Inst::FToITrap { op, a } => BcOp::FToITrap {
                    dst,
                    op: *op,
                    a: r(*a),
                },
                Inst::IToFConv { op, a } => BcOp::IToF {
                    dst,
                    op: *op,
                    a: r(*a),
                },
                Inst::Cast { op, a } => BcOp::Cast {
                    dst,
                    op: *op,
                    a: r(*a),
                },

                Inst::Load {
                    op: LoadOp::I32,
                    addr,
                    offset,
                } => BcOp::Load32 {
                    dst,
                    addr: r(*addr),
                    offset: *offset,
                },
                Inst::Load {
                    op: LoadOp::I64,
                    addr,
                    offset,
                } => BcOp::Load64 {
                    dst,
                    addr: r(*addr),
                    offset: *offset,
                },
                Inst::Load { op, addr, offset } => BcOp::Load {
                    dst,
                    op: *op,
                    addr: r(*addr),
                    offset: *offset,
                },
                Inst::Store {
                    op: StoreOp::I32,
                    addr,
                    value,
                    offset,
                } => BcOp::Store32 {
                    addr: r(*addr),
                    val: r(*value),
                    offset: *offset,
                },
                Inst::Store {
                    op: StoreOp::I64,
                    addr,
                    value,
                    offset,
                } => BcOp::Store64 {
                    addr: r(*addr),
                    val: r(*value),
                    offset: *offset,
                },
                Inst::Store {
                    op,
                    addr,
                    value,
                    offset,
                } => BcOp::Store {
                    op: *op,
                    addr: r(*addr),
                    val: r(*value),
                    offset: *offset,
                },
                Inst::MemCopy { dst: d, src, len } => BcOp::MemCopy {
                    dst_addr: r(*d),
                    src_addr: r(*src),
                    len: r(*len),
                },
                Inst::MemMove { dst: d, src, len } => BcOp::MemMove {
                    dst_addr: r(*d),
                    src_addr: r(*src),
                    len: r(*len),
                },
                Inst::MemFill { dst: d, val, len } => BcOp::MemFill {
                    dst_addr: r(*d),
                    val: r(*val),
                    len: r(*len),
                },

                Inst::AtomicLoad { ty, addr, offset } => BcOp::AtomicLoad {
                    dst,
                    ty: *ty,
                    addr: r(*addr),
                    offset: *offset,
                },
                Inst::AtomicStore {
                    ty,
                    addr,
                    value,
                    offset,
                } => BcOp::AtomicStore {
                    ty: *ty,
                    addr: r(*addr),
                    val: r(*value),
                    offset: *offset,
                },
                Inst::AtomicRmw {
                    ty,
                    op,
                    addr,
                    value,
                    offset,
                } => BcOp::AtomicRmw {
                    dst,
                    ty: *ty,
                    op: *op,
                    addr: r(*addr),
                    val: r(*value),
                    offset: *offset,
                },
                Inst::AtomicCmpxchg {
                    ty,
                    addr,
                    expected,
                    replacement,
                    offset,
                } => {
                    let idx = cmpxchg_ops.len() as u32;
                    cmpxchg_ops.push(CmpxchgOp {
                        dst,
                        ty: *ty,
                        addr: r(*addr),
                        expected: r(*expected),
                        replacement: r(*replacement),
                        offset: *offset,
                    });
                    BcOp::AtomicCmpxchg { idx }
                }
                Inst::AtomicFence { order } => BcOp::AtomicFence { order: *order },
                Inst::MemoryWait {
                    ty,
                    addr,
                    expected,
                    timeout,
                } => BcOp::MemoryWait {
                    dst,
                    ty: *ty,
                    addr: r(*addr),
                    expected: r(*expected),
                    timeout: r(*timeout),
                },
                Inst::MemoryNotify { addr, count } => BcOp::MemoryNotify {
                    dst,
                    addr: r(*addr),
                    count: r(*count),
                },
                Inst::VcpuTlsGet => BcOp::VcpuTlsGet { dst },
                Inst::VcpuTlsSet { val } => BcOp::VcpuTlsSet { val: r(*val) },

                Inst::ThreadSpawn { func, arg0, arg1 } => {
                    if pic_index.is_some() {
                        BcOp::PicThreadSpawn {
                            dst,
                            func: *func,
                            arg0: r(*arg0),
                            arg1: r(*arg1),
                        }
                    } else {
                        BcOp::ThreadSpawn {
                            dst,
                            func: *func,
                            arg0: r(*arg0),
                            arg1: r(*arg1),
                        }
                    }
                }
                Inst::ThreadJoin { handle } => BcOp::ThreadJoin {
                    dst,
                    handle: r(*handle),
                },
                Inst::ContNew { func, arg0 } => BcOp::ContNew {
                    dst,
                    func: r(*func),
                    arg0: r(*arg0),
                },
                Inst::ContResume { k, arg, block } => BcOp::ContResume {
                    dst,
                    k: r(*k),
                    arg: r(*arg),
                    block: *block,
                },
                Inst::Suspend { value } => BcOp::Suspend {
                    dst,
                    val: r(*value),
                },
                Inst::SetJmp { buf } => BcOp::SetJmp { dst, buf: r(*buf) },
                Inst::LongJmp { buf, val } => BcOp::LongJmp {
                    buf: r(*buf),
                    val: r(*val),
                },

                Inst::Call { func, args } => {
                    let (args_start, args_len) = push_args(&mut arg_regs, map, args);
                    BcOp::Call {
                        dst,
                        nresults: nres as u8,
                        func: *func,
                        args_start,
                        args_len,
                    }
                }
                Inst::CallIndirect(c) => {
                    let ft = func_sig(m, c.ty)?;
                    let (args_start, args_len) = push_args(&mut arg_regs, map, &c.args);
                    BcOp::CallIndirect {
                        dst,
                        nresults: ft.results.len() as u8,
                        expected_type: TypeId::of_func_type(ft),
                        idx: r(c.idx),
                        args_start,
                        args_len,
                    }
                }
                Inst::CapCall(c) => {
                    let ft = func_sig(m, c.sig)?;
                    let (args_start, args_len) = push_args(&mut arg_regs, map, &c.args);
                    BcOp::CapCall {
                        dst,
                        nresults: ft.results.len() as u8,
                        type_id: c.type_id,
                        op: c.op,
                        handle: r(c.handle),
                        args_start,
                        args_len,
                    }
                }

                // Core SIMD
                Inst::V128Load { addr, offset } => BcOp::V128Load {
                    dst,
                    addr: r(*addr),
                    offset: *offset,
                },
                Inst::V128Store {
                    addr,
                    value,
                    offset,
                } => BcOp::V128Store {
                    addr: r(*addr),
                    val: r(*value),
                    offset: *offset,
                },
                Inst::Splat { shape, a } => BcOp::Splat {
                    dst,
                    shape: *shape,
                    a: r(*a),
                },
                Inst::ExtractLane {
                    shape,
                    lane,
                    signed,
                    a,
                } => BcOp::ExtractLane {
                    dst,
                    shape: *shape,
                    lane: *lane,
                    signed: *signed,
                    a: r(*a),
                },
                Inst::ReplaceLane { shape, lane, a, b } => BcOp::ReplaceLane {
                    dst,
                    shape: *shape,
                    lane: *lane,
                    a: r(*a),
                    val: r(*b),
                },
                Inst::VIntBin { shape, op, a, b } => BcOp::VIntBin {
                    dst,
                    shape: *shape,
                    op: *op,
                    a: r(*a),
                    b: r(*b),
                },
                Inst::VFloatBin { shape, op, a, b } => BcOp::VFloatBin {
                    dst,
                    shape: *shape,
                    op: *op,
                    a: r(*a),
                    b: r(*b),
                },
                Inst::VBitBin { op, a, b } => BcOp::VBitBin {
                    dst,
                    op: *op,
                    a: r(*a),
                    b: r(*b),
                },
                Inst::VNot { a } => BcOp::VNot { dst, a: r(*a) },
                Inst::Bitselect { a, b, mask } => BcOp::Bitselect {
                    dst,
                    a: r(*a),
                    b: r(*b),
                    mask: r(*mask),
                },
                Inst::Shuffle { lanes, a, b } => {
                    let lanes_idx = v128_pool.len() as u32;
                    v128_pool.push(**lanes);
                    BcOp::Shuffle {
                        dst,
                        lanes_idx,
                        a: r(*a),
                        b: r(*b),
                    }
                }
                Inst::Swizzle { a, b } => BcOp::Swizzle {
                    dst,
                    a: r(*a),
                    b: r(*b),
                },
                // Extended SIMD
                Inst::VIntCmp { shape, op, a, b } => BcOp::VIntCmp {
                    dst,
                    shape: *shape,
                    op: *op,
                    a: r(*a),
                    b: r(*b),
                },
                Inst::VFloatCmp { shape, op, a, b } => BcOp::VFloatCmp {
                    dst,
                    shape: *shape,
                    op: *op,
                    a: r(*a),
                    b: r(*b),
                },
                Inst::VShift { shape, op, a, amt } => BcOp::VShift {
                    dst,
                    shape: *shape,
                    op: *op,
                    a: r(*a),
                    amt: r(*amt),
                },
                Inst::VIntUn { shape, op, a } => BcOp::VIntUn {
                    dst,
                    shape: *shape,
                    op: *op,
                    a: r(*a),
                },
                Inst::VSatBin { shape, op, a, b } => BcOp::VSatBin {
                    dst,
                    shape: *shape,
                    op: *op,
                    a: r(*a),
                    b: r(*b),
                },
                Inst::VWiden { shape, op, a } => BcOp::VWiden {
                    dst,
                    shape: *shape,
                    op: *op,
                    a: r(*a),
                },
                Inst::VNarrow { shape, op, a, b } => BcOp::VNarrow {
                    dst,
                    shape: *shape,
                    op: *op,
                    a: r(*a),
                    b: r(*b),
                },
                Inst::VConvert { op, a } => BcOp::VConvert {
                    dst,
                    op: *op,
                    a: r(*a),
                },
                Inst::VPMinMax { shape, op, a, b } => BcOp::VPMinMax {
                    dst,
                    shape: *shape,
                    op: *op,
                    a: r(*a),
                    b: r(*b),
                },
                Inst::VPopcnt { a } => BcOp::VPopcnt { dst, a: r(*a) },
                Inst::VAvgr { shape, a, b } => BcOp::VAvgr {
                    dst,
                    shape: *shape,
                    a: r(*a),
                    b: r(*b),
                },
                Inst::VDot { a, b } => BcOp::VDot {
                    dst,
                    a: r(*a),
                    b: r(*b),
                },
                Inst::VDotI8 { a, b } => BcOp::VDotI8 {
                    dst,
                    a: r(*a),
                    b: r(*b),
                },
                Inst::VExtMul { shape, op, a, b } => BcOp::VExtMul {
                    dst,
                    shape: *shape,
                    op: *op,
                    a: r(*a),
                    b: r(*b),
                },
                Inst::VExtAddPairwise { shape, signed, a } => BcOp::VExtAddPairwise {
                    dst,
                    shape: *shape,
                    signed: *signed,
                    a: r(*a),
                },
                Inst::VQ15MulrSat { a, b } => BcOp::VQ15MulrSat {
                    dst,
                    a: r(*a),
                    b: r(*b),
                },
                Inst::VFma {
                    shape,
                    neg,
                    a,
                    b,
                    c,
                } => BcOp::VFma {
                    dst,
                    shape: *shape,
                    neg: *neg,
                    a: r(*a),
                    b: r(*b),
                    c: r(*c),
                },
                Inst::VAnyTrue { a } => BcOp::VAnyTrue { dst, a: r(*a) },
                Inst::VAllTrue { shape, a } => BcOp::VAllTrue {
                    dst,
                    shape: *shape,
                    a: r(*a),
                },
                Inst::VBitmask { shape, a } => BcOp::VBitmask {
                    dst,
                    shape: *shape,
                    a: r(*a),
                },
                Inst::VFloatUn { shape, op, a } => BcOp::VFloatUn {
                    dst,
                    shape: *shape,
                    op: *op,
                    a: r(*a),
                },

                // Import and reflection ops (Stage 2b, #3201) — lower directly to `BcOp::CapCall`
                // using `temen_ir`'s canonical wire packings (matching `temen-jit` and `temen-interp`).
                Inst::CallImport(c) => {
                    let ft = m
                        .import_op_sig(c.import, c.op)
                        .ok_or(CompileError::InvalidTypeRef(c.import))?;
                    let args_start = arg_regs.len() as u32;
                    for &a in &c.args {
                        arg_regs.push(r(a));
                    }
                    BcOp::CapCall {
                        dst,
                        nresults: ft.results.len() as u8,
                        type_id: CAP_IMPORT_TYPE_ID,
                        op: c.import | (c.op << 16),
                        handle: CAP_NO_HANDLE,
                        args_start,
                        args_len: c.args.len() as u16,
                    }
                }
                Inst::CallSym(c) => {
                    let ft = m
                        .import_op_sig(c.import, 0)
                        .ok_or(CompileError::InvalidTypeRef(c.import))?;
                    let args_start = arg_regs.len() as u32;
                    for &a in &c.args {
                        arg_regs.push(r(a));
                    }
                    if let Some(pi) = pic_index {
                        let &sym_idx = pi
                            .call_sym_idx
                            .get(&c.import)
                            .ok_or(CompileError::InvalidTypeRef(c.import))?;
                        BcOp::PicCallSym {
                            dst,
                            sym_idx,
                            args_start,
                            args_len: c.args.len() as u16,
                            nresults: ft.results.len() as u8,
                        }
                    } else {
                        BcOp::CapCall {
                            dst,
                            nresults: ft.results.len() as u8,
                            type_id: CAP_IMPORT_TYPE_ID,
                            op: c.import,
                            handle: CAP_NO_HANDLE,
                            args_start,
                            args_len: c.args.len() as u16,
                        }
                    }
                }
                Inst::CallImportDyn(c) => {
                    let ft = m
                        .interface_ops(c.ty)
                        .and_then(|v| v.get(c.op as usize).copied())
                        .ok_or(CompileError::InvalidTypeRef(c.ty))?;
                    let args_start = arg_regs.len() as u32;
                    for &a in &c.args {
                        arg_regs.push(r(a));
                    }
                    BcOp::CapCall {
                        dst,
                        nresults: ft.results.len() as u8,
                        type_id: CAP_DYN_TYPE_ID,
                        op: c.ty | (c.op << 16),
                        handle: r(c.handle),
                        args_start,
                        args_len: c.args.len() as u16,
                    }
                }
                Inst::ExportHandle { export } => BcOp::CapCall {
                    dst,
                    nresults: 1,
                    type_id: CAP_SELF_TYPE_ID,
                    op: 8 | (*export << 8),
                    handle: CAP_NO_HANDLE,
                    args_start: 0,
                    args_len: 0,
                },
                Inst::ImportAttach { import, handle } => {
                    let args_start = arg_regs.len() as u32;
                    arg_regs.push(r(*handle));
                    BcOp::CapCall {
                        dst,
                        nresults: 1,
                        type_id: CAP_IMPORT_ATTACH_TYPE_ID,
                        op: *import,
                        handle: CAP_NO_HANDLE,
                        args_start,
                        args_len: 1,
                    }
                }
                Inst::CapSelfTypeId { ty } => BcOp::CapCall {
                    dst,
                    nresults: 1,
                    type_id: CAP_SELF_TYPE_ID,
                    op: 6 | (*ty << 8),
                    handle: CAP_NO_HANDLE,
                    args_start: 0,
                    args_len: 0,
                },
                Inst::CapSelfCovers { handle, ty } => {
                    let args_start = arg_regs.len() as u32;
                    arg_regs.push(r(*handle));
                    BcOp::CapCall {
                        dst,
                        nresults: 1,
                        type_id: CAP_SELF_TYPE_ID,
                        op: 7 | (*ty << 8),
                        handle: CAP_NO_HANDLE,
                        args_start,
                        args_len: 1,
                    }
                }

                // Link-form ops (lowered via GOT for PIC libraries; fail-closed otherwise).
                Inst::DataSelf { offset, tls } => {
                    if pic_index.is_some() {
                        BcOp::PicDataSelf {
                            dst,
                            offset: *offset,
                            tls: *tls,
                        }
                    } else {
                        return Err(CompileError::Unsupported("link-form op"));
                    }
                }
                Inst::DataSym(d) => {
                    let Some(pi) = pic_index else {
                        return Err(CompileError::Unsupported("link-form op"));
                    };
                    let name = core::str::from_utf8(&d.name)
                        .unwrap_or_default()
                        .to_string();
                    let &sym_idx = pi
                        .data_sym_idx
                        .get(&(name, d.tls))
                        .ok_or(CompileError::Unsupported("data.sym"))?;
                    BcOp::PicDataSym {
                        dst,
                        sym_idx,
                        addend: d.addend,
                    }
                }
                Inst::DataTop => {
                    if pic_index.is_some() {
                        BcOp::PicDataTop { dst }
                    } else {
                        return Err(CompileError::Unsupported("link-form op"));
                    }
                }
                Inst::RefSym { name } => {
                    let Some(pi) = pic_index else {
                        return Err(CompileError::Unsupported("link-form op"));
                    };
                    let key = core::str::from_utf8(name).unwrap_or_default();
                    let &sym_idx = pi
                        .ref_sym_idx
                        .get(key)
                        .ok_or(CompileError::Unsupported("ref.sym"))?;
                    BcOp::PicRefSym { dst, sym_idx }
                }
                Inst::DurableShadowBase => BcOp::DurableShadowBase { dst },
            };
            ops.push(bc);
            pc_to_ir.push((bi as u32, ii as u32));
        }

        if m.memory.as_ref().and_then(|mem| mem.shadow).is_some()
            && matches!(
                &b.term,
                Terminator::Br { .. } | Terminator::BrIf { .. } | Terminator::BrTable { .. }
            )
        {
            ops.push(BcOp::DurableShadowBase { dst: u32::MAX });
            pc_to_ir.push((bi as u32, b.insts.len() as u32));
        }

        let term = match &b.term {
            Terminator::Br { target, args } => {
                let edge = push_edge(
                    &mut edges,
                    &mut edge_targets,
                    &mut moves,
                    bi as u32,
                    map,
                    *target,
                    args,
                );
                BcOp::Br { edge }
            }
            Terminator::BrIf {
                cond,
                then_blk,
                then_args,
                else_blk,
                else_args,
            } => {
                let then_edge = push_edge(
                    &mut edges,
                    &mut edge_targets,
                    &mut moves,
                    bi as u32,
                    map,
                    *then_blk,
                    then_args,
                );
                let else_edge = push_edge(
                    &mut edges,
                    &mut edge_targets,
                    &mut moves,
                    bi as u32,
                    map,
                    *else_blk,
                    else_args,
                );
                BcOp::BrIf {
                    cond: r(*cond),
                    then_edge,
                    else_edge,
                }
            }
            Terminator::BrTable {
                idx,
                targets,
                default,
            } => {
                let edges_start = edges.len() as u32;
                for (t_blk, t_args) in targets {
                    push_edge(
                        &mut edges,
                        &mut edge_targets,
                        &mut moves,
                        bi as u32,
                        map,
                        *t_blk,
                        t_args,
                    );
                }
                let default_edge = push_edge(
                    &mut edges,
                    &mut edge_targets,
                    &mut moves,
                    bi as u32,
                    map,
                    default.0,
                    &default.1,
                );
                BcOp::BrTable {
                    idx: r(*idx),
                    edges_start,
                    edges_len: targets.len() as u32,
                    default_edge,
                }
            }
            Terminator::Return(vals) => {
                let (vals_start, vals_len) = push_args(&mut arg_regs, map, vals);
                BcOp::Return {
                    vals_start,
                    vals_len,
                }
            }
            Terminator::ReturnCall { func, args } => {
                let (args_start, args_len) = push_args(&mut arg_regs, map, args);
                BcOp::ReturnCall {
                    func: *func,
                    args_start,
                    args_len,
                }
            }
            Terminator::ReturnCallIndirect { ty, idx, args } => {
                let ft = func_sig(m, *ty)?;
                let (args_start, args_len) = push_args(&mut arg_regs, map, args);
                BcOp::ReturnCallIndirect {
                    expected_type: TypeId::of_func_type(ft),
                    idx: r(*idx),
                    args_start,
                    args_len,
                }
            }
            Terminator::Unreachable => BcOp::Unreachable,
        };
        ops.push(term);
        pc_to_ir.push((bi as u32, b.insts.len() as u32));
    }

    // Pass 3: patch branch target PCs now that every block's PC is known.
    for (edge, target_blk) in edges.iter_mut().zip(edge_targets.iter()) {
        edge.target_pc = block_pcs[*target_blk as usize];
    }

    Ok((
        CompiledFunc {
            num_params: f.params.len() as u16,
            num_results: f.results.len() as u8,
            result_types: f.results.clone(),
            num_regs: next_reg,
            type_id,
            ops,
            edges,
            moves,
            arg_regs,
            v128_pool,
            cmpxchg_ops,
            pc_to_ir,
            val_regs,
            val_def_inst,
        },
        reg_types,
    ))
}
