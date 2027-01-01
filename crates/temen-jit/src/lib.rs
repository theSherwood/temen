//! Reference Cranelift JIT backend for Temen (`DESIGN.md` §4, §5, §16, §17).
//!
//! All production execution runs through [`kernel_engine::CompiledKernelModule`] driven by
//! `temen-runtime` (`Engine::Cranelift`). This crate provides:
//! - [`kernel_engine`]: Cranelift lowering, confinement masking, machine-code validation,
//!   hardware guard-paged [`mem::GuestWindow`]s, and migratable [`kernel_engine::KernelFiber`]s.
//! - [`validate`]: Fail-closed x86-64 machine-code validator (escape-TCB).
//! - [`mem`]: Virtual-memory PAL (Unix `mmap`/`sigaction`, Windows `VirtualAlloc2`/VEH) and
//!   recoverable host loads ([`try_load_in`]).
//! - [`code_dir`]: Content-addressed on-disk compiled-code cache with validator-gated replay.
//! - [`dwarf`] / [`gdb`]: DWARF section synthesis and GDB JIT registration.
//! - [`CompiledModule`] / [`compile`] / [`compile_and_run`]: Lean single-module wrapper over
//!   [`kernel_engine::CompiledKernelModule`] for leaf compute tests and benchmarks.

#![allow(clippy::too_many_arguments)]
#![cfg_attr(loom, allow(dead_code))]

mod code_dir;
mod code_ranges;
pub mod dwarf;
pub mod gdb;
#[cfg(not(loom))]
pub mod kernel_engine;
pub mod mem;
pub mod validate;

pub use code_dir::CodeDir;
#[cfg(unix)]
pub use mem::walk_trap_frame_chain;
pub use mem::{try_load_in, Window};
#[cfg(windows)]
pub use mem::{win_commit_rw, win_protect};
#[cfg(all(
    feature = "validator-mutants",
    any(target_arch = "x86_64", target_arch = "aarch64"),
    not(loom)
))]
#[doc(hidden)]
pub use validate::common::MutantsReport as ValidatorMutants;

use cranelift_codegen::ir::condcodes::FloatCC;
use cranelift_codegen::ir::types::{
    F32, F32X4, F64, F64X2, I16, I16X8, I32, I32X4, I64, I64X2, I8, I8X16,
};
use cranelift_codegen::ir::{Endianness, InstBuilder, MemFlags, Type, Value};
use cranelift_frontend::FunctionBuilder;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use temen_ir::{
    FBinOp, FUnOp, Func, Inst, Module as IrModule, Terminator, TypeEntry, VFloatBinOp, VFloatUnOp,
    VShape, ValType,
};

/// Maximum guest window `size_log2` supported by the JIT (2 GiB backed prefix).
pub const MAX_JIT_WINDOW_LOG2: u8 = 31;

/// Durable snapshot page granularity (must match `temen-snapshot` / `temen-interp`).
pub const DURABLE_SNAPSHOT_PAGE: usize = 4096;

/// Trap-cell code a host thunk stores for an `Exit` (exit code in the high 32 bits).
pub const EXIT_CODE: u32 = temen_ir::trap_code::EXIT as u32;

/// Trap-cell code a host thunk stores to unwind the run on the host's behalf (`execve`).
pub const HOST_UNWIND_CODE: u32 = temen_ir::trap_code::HOST_UNWIND as u32;

/// Demand-paged miss flag: the access is a write (requires write permission).
pub const PAGE_MISS_WRITE: u64 = 1;

/// Demand-paged miss flag: the miss is unrecoverable (trap `MemoryFault`).
pub const PAGE_MISS_FATAL: u64 = 2;

/// Whether the native fiber stack-switch substrate (`temen-fiber`) is supported on this target.
pub const fn fiber_supported() -> bool {
    cfg!(fiber_rt)
}

/// Process-wide counter of fresh Cranelift module compiles (not replayed from a [`CodeDir`]).
static MODULE_COMPILES: AtomicU64 = AtomicU64::new(0);

#[cfg_attr(loom, allow(dead_code))]
pub(crate) fn record_module_compile() {
    MODULE_COMPILES.fetch_add(1, Ordering::Relaxed);
}

/// Number of modules compiled via Cranelift in this process (excluding [`CodeDir`] cache hits).
pub fn module_compiles() -> u64 {
    MODULE_COMPILES.load(Ordering::Relaxed)
}

/// Why the JIT could not compile (or run) a module.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum JitError {
    /// An instruction, terminator, or feature the JIT declines.
    Unsupported(&'static str),
    /// Structurally invalid IR (a verified module never hits this; defensive only).
    Malformed,
    /// Cranelift rejected the generated CLIF or failed to compile it.
    Backend(String),
    /// The fail-closed machine-code validator (#2536) rejected the emitted bytes.
    Rejected(String),
}

/// What a JIT run produced: result slots, a trap, a clean `Exit`, or a host unwind.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum JitOutcome {
    Returned(Vec<i64>),
    Trapped(TrapKind),
    /// Guest invoked the `Exit` capability with this code.
    Exited(i32),
    /// Host unwound the run on its behalf (e.g. `execve`).
    HostUnwound,
}

/// Trap kinds the JIT can raise, numbered by [`temen_ir::trap_code`].
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(u32)]
pub enum TrapKind {
    DivByZero = temen_ir::trap_code::DIV_BY_ZERO as u32,
    IntOverflow = temen_ir::trap_code::INT_OVERFLOW as u32,
    BadConversion = temen_ir::trap_code::BAD_CONVERSION as u32,
    Unreachable = temen_ir::trap_code::UNREACHABLE as u32,
    IndirectCallType = temen_ir::trap_code::INDIRECT_CALL_TYPE as u32,
    CapFault = temen_ir::trap_code::CAP_FAULT as u32,
    MemoryFault = temen_ir::trap_code::MEMORY_FAULT as u32,
    FiberFault = temen_ir::trap_code::FIBER_FAULT as u32,
    ThreadFault = temen_ir::trap_code::THREAD_FAULT as u32,
    OutOfFuel = temen_ir::trap_code::OUT_OF_FUEL as u32,
    /// Trap code 12 (`temen_ir::trap_code::MALFORMED`), matching `temen_kernel::Trap::Malformed`
    /// and `temen_interp::Trap::Malformed` (#3087).
    Malformed = temen_ir::trap_code::MALFORMED as u32,
    StackOverflow = temen_ir::trap_code::STACK_OVERFLOW as u32,
}

impl TrapKind {
    /// Decode a trap wire code into a [`TrapKind`].
    pub fn from_code(c: u32) -> Option<TrapKind> {
        use temen_ir::trap_code as t;
        Some(match c as i64 {
            t::DIV_BY_ZERO => TrapKind::DivByZero,
            t::INT_OVERFLOW => TrapKind::IntOverflow,
            t::BAD_CONVERSION => TrapKind::BadConversion,
            t::UNREACHABLE => TrapKind::Unreachable,
            t::INDIRECT_CALL_TYPE => TrapKind::IndirectCallType,
            t::CAP_FAULT => TrapKind::CapFault,
            t::MEMORY_FAULT => TrapKind::MemoryFault,
            t::FIBER_FAULT => TrapKind::FiberFault,
            t::THREAD_FAULT => TrapKind::ThreadFault,
            t::OUT_OF_FUEL => TrapKind::OutOfFuel,
            t::MALFORMED => TrapKind::Malformed,
            t::STACK_OVERFLOW => TrapKind::StackOverflow,
            _ => return None,
        })
    }

    /// This kind's trap wire code ([`temen_ir::trap_code`]).
    pub fn code(self) -> i64 {
        self as u32 as i64
    }
}

/// Async freeze handle shared between a running durable domain (`temen-runtime`) and a controller
/// thread. Calling [`Self::request_freeze`] waits until the run publishes its trigger callback,
/// fires it once, and wakes any parked workers; retiring the controller after the run ends makes
/// later requests no-ops.
pub struct FreezeController {
    /// `0` = not published yet; `CALLBACK_READY` = live callback; `STORING` = firing;
    /// `LANDED` = fired; `RETIRED` = run ended.
    state: AtomicUsize,
    trigger: Mutex<Option<Arc<dyn Fn() + Send + Sync>>>,
    published: Condvar,
}

const CALLBACK_READY: usize = 1;
const STORING: usize = 2;
const LANDED: usize = 3;
const RETIRED: usize = 4;

impl FreezeController {
    /// Create a fresh controller shareable between a run and a controller thread.
    pub fn new() -> Arc<Self> {
        Arc::new(FreezeController {
            state: AtomicUsize::new(0),
            trigger: Mutex::new(None),
            published: Condvar::new(),
        })
    }

    /// Request a freeze: wait until the run publishes its trigger callback (or retires), then
    /// fire it once. A no-op if the run already ended or another request got there first.
    pub fn request_freeze(&self) {
        loop {
            match self.state.load(Ordering::Acquire) {
                0 => {
                    let g = self.trigger.lock().unwrap_or_else(|e| e.into_inner());
                    if self.state.load(Ordering::Acquire) == 0 {
                        drop(self.published.wait(g));
                    }
                }
                STORING | LANDED | RETIRED => return,
                CALLBACK_READY => {
                    if self
                        .state
                        .compare_exchange(
                            CALLBACK_READY,
                            STORING,
                            Ordering::AcqRel,
                            Ordering::Acquire,
                        )
                        .is_err()
                    {
                        continue;
                    }
                    let cb = self
                        .trigger
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .clone();
                    if let Some(cb) = cb {
                        cb();
                    }
                    self.state.store(LANDED, Ordering::Release);
                    return;
                }
                _ => return,
            }
        }
    }

    /// Run-side (`temen-runtime`): publish an async freeze callback (`DomainControl::trigger_freeze`),
    /// or retire immediately (`None`) when the running module declares no durable shadow arena.
    pub fn publish_callback(&self, trigger: Option<Arc<dyn Fn() + Send + Sync>>) {
        let mut slot = self.trigger.lock().unwrap_or_else(|e| e.into_inner());
        let next = match trigger {
            Some(cb) => {
                *slot = Some(cb);
                CALLBACK_READY
            }
            None => RETIRED,
        };
        self.state.store(next, Ordering::Release);
        self.published.notify_all();
    }

    /// Run-side (`temen-runtime`): retire a published callback once the run ends.
    /// Waits out any in-flight trigger call and returns `true` if a freeze request landed.
    pub fn retire_callback(&self) -> bool {
        let landed = loop {
            let cur = self.state.load(Ordering::Acquire);
            if cur == STORING {
                std::hint::spin_loop();
                continue;
            }
            if self
                .state
                .compare_exchange(cur, RETIRED, Ordering::AcqRel, Ordering::Acquire)
                .is_ok()
            {
                break cur == LANDED;
            }
        };
        *self.trigger.lock().unwrap_or_else(|e| e.into_inner()) = None;
        self.published.notify_all();
        landed
    }
}

/// Machine-address → source range in finalized JIT code (W5 JIT/DWARF).
#[derive(Clone, Copy, Debug)]
pub struct SrcRange {
    pub lo: u64,
    pub hi: u64,
    pub func: u32,
    pub file: u32,
    pub line: u32,
    pub col: u32,
}

/// A symbolized JIT code address.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct JitFrameLoc {
    pub func: u32,
    pub func_name: Option<String>,
    pub file: String,
    pub line: u32,
    pub col: u32,
}

/// One machine location of a source variable (DWARF location list entry).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VarMachineLoc {
    Reg(u16),
    CfaOffset(i64),
}

/// One `[lo, hi)` absolute machine-code range over which a source variable lives in [`VarMachineLoc`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VarRange {
    pub lo: u64,
    pub hi: u64,
    pub loc: VarMachineLoc,
}

/// A source variable's machine-location list in finalized JIT code.
#[derive(Clone, Debug)]
pub struct VarMachineInfo {
    pub func: u32,
    pub name: String,
    pub type_id: Option<u32>,
    pub ranges: Vec<VarRange>,
}

/// Symbolize a captured trap stack: innermost faulting `pc` directly, callers at `ret - 1`,
/// stopping at the first non-guest address and collapsing adjacent duplicates.
#[cfg_attr(loom, allow(dead_code))]
pub(crate) fn symbolize_capture(
    pc: usize,
    rets: &[usize],
    sym: impl Fn(usize) -> Option<JitFrameLoc>,
) -> Vec<JitFrameLoc> {
    let mut frames: Vec<JitFrameLoc> = Vec::new();
    if let Some(loc) = sym(pc) {
        frames.push(loc);
    }
    for &ret in rets {
        match sym(ret.wrapping_sub(1)) {
            Some(loc) => {
                if frames.last() != Some(&loc) {
                    frames.push(loc);
                }
            }
            None => break,
        }
    }
    frames
}

/// Whether the JIT admits `m` (every function is lowerable, window fits `MAX_JIT_WINDOW_LOG2`,
/// and `setjmp` is not combined with fibers/threads/served interfaces).
pub fn admits(m: &IrModule) -> bool {
    supported(m).is_ok()
}

fn supported(m: &IrModule) -> Result<(), JitError> {
    for f in &m.funcs {
        ensure_supported(f, &m.types)?;
    }
    if m.memory
        .is_some_and(|mc| mc.size_log2 > MAX_JIT_WINDOW_LOG2)
    {
        return Err(JitError::Unsupported(
            "window too large for the reference JIT",
        ));
    }
    let uses_setjmp = m.funcs.iter().any(Func::uses_setjmp);
    if uses_setjmp {
        let beside = |f: &Func| f.uses_fibers() || f.uses_threads() || f.uses_futex();
        if !m.impl_exports.is_empty() || m.funcs.iter().any(beside) {
            return Err(JitError::Unsupported(
                "setjmp/longjmp combined with fibers, threads or a served interface is not supported on the JIT yet",
            ));
        }
    }
    Ok(())
}

fn sig_of(types: &[TypeEntry], idx: u32) -> &temen_ir::FuncType {
    match &types[idx as usize] {
        TypeEntry::Func(ft) => ft,
        _ => unreachable!("verifier guarantees func type index"),
    }
}

fn ensure_supported(f: &Func, type_section: &[TypeEntry]) -> Result<(), JitError> {
    let check_v128_sig = |tys: &[ValType]| {
        if tys.len() > 2 && tys.contains(&ValType::V128) {
            return Err(JitError::Unsupported("v128 in a many-result signature"));
        }
        Ok(())
    };
    check_v128_sig(&f.results)?;
    for blk in &f.blocks {
        match &blk.term {
            Terminator::ReturnCallIndirect { ty, .. } => {
                check_v128_sig(&sig_of(type_section, *ty).results)?;
            }
            Terminator::LongJmp { .. } if !cfg!(setjmp_rt) => {
                return Err(JitError::Unsupported("setjmp/longjmp"));
            }
            _ => {}
        }
        for inst in f.insts_of(blk) {
            if let Inst::CallIndirect { ty, .. } = inst {
                check_v128_sig(&sig_of(type_section, *ty).results)?;
            }
            match inst {
                Inst::ContNew { .. }
                | Inst::ContResume { .. }
                | Inst::Suspend { .. }
                | Inst::ThreadSpawn { .. }
                | Inst::ThreadJoin { .. }
                | Inst::MemoryWait { .. }
                | Inst::MemoryNotify { .. }
                    if !cfg!(fiber_rt) =>
                {
                    return Err(JitError::Unsupported("fiber/thread instruction"));
                }
                Inst::SetJmp { .. } if !cfg!(setjmp_rt) => {
                    return Err(JitError::Unsupported("setjmp/longjmp"));
                }
                _ => {}
            }
        }
    }
    Ok(())
}

// ======================= Cranelift shared lowering helpers =====================================

#[cfg_attr(loom, allow(dead_code))]
pub(crate) fn vec_ty(shape: VShape) -> Type {
    match shape {
        VShape::I8x16 => I8X16,
        VShape::I16x8 => I16X8,
        VShape::I32x4 => I32X4,
        VShape::I64x2 => I64X2,
        VShape::F32x4 => F32X4,
        VShape::F64x2 => F64X2,
    }
}

#[cfg_attr(loom, allow(dead_code))]
pub(crate) fn lane_clif(shape: VShape) -> Type {
    match shape {
        VShape::I8x16 => I8,
        VShape::I16x8 => I16,
        VShape::I32x4 => I32,
        VShape::I64x2 => I64,
        VShape::F32x4 => F32,
        VShape::F64x2 => F64,
    }
}

#[cfg_attr(loom, allow(dead_code))]
pub(crate) fn vcast(b: &mut FunctionBuilder, v: Value, to: Type) -> Value {
    if b.func.dfg.value_type(v) == to {
        return v;
    }
    let mut mf = MemFlags::new();
    mf.set_endianness(Endianness::Little);
    b.ins().bitcast(to, mf, v)
}

#[cfg_attr(loom, allow(dead_code))]
pub(crate) fn vf_bin(op: VFloatBinOp) -> FBinOp {
    match op {
        VFloatBinOp::Add => FBinOp::Add,
        VFloatBinOp::Sub => FBinOp::Sub,
        VFloatBinOp::Mul => FBinOp::Mul,
        VFloatBinOp::Div => FBinOp::Div,
        VFloatBinOp::Min => FBinOp::Min,
        VFloatBinOp::Max => FBinOp::Max,
    }
}

#[cfg_attr(loom, allow(dead_code))]
pub(crate) fn vf_un(op: VFloatUnOp) -> FUnOp {
    match op {
        VFloatUnOp::Abs => FUnOp::Abs,
        VFloatUnOp::Neg => FUnOp::Neg,
        VFloatUnOp::Sqrt => FUnOp::Sqrt,
        VFloatUnOp::Ceil => FUnOp::Ceil,
        VFloatUnOp::Floor => FUnOp::Floor,
        VFloatUnOp::Trunc => FUnOp::Trunc,
        VFloatUnOp::Nearest => FUnOp::Nearest,
    }
}

#[cfg_attr(loom, allow(dead_code))]
pub(crate) fn float_bin(b: &mut FunctionBuilder, op: FBinOp, x: Value, y: Value) -> Value {
    match op {
        FBinOp::Add => b.ins().fadd(x, y),
        FBinOp::Sub => b.ins().fsub(x, y),
        FBinOp::Mul => b.ins().fmul(x, y),
        FBinOp::Div => b.ins().fdiv(x, y),
        FBinOp::Min => {
            let r = b.ins().fmin(x, y);
            canonicalize_nan(b, r)
        }
        FBinOp::Max => {
            let r = b.ins().fmax(x, y);
            canonicalize_nan(b, r)
        }
        FBinOp::Copysign => b.ins().fcopysign(x, y),
    }
}

#[cfg_attr(loom, allow(dead_code))]
fn canonicalize_nan(b: &mut FunctionBuilder, r: Value) -> Value {
    let ty = b.func.dfg.value_type(r);
    let is_nan = b.ins().fcmp(FloatCC::Unordered, r, r);
    if ty.is_vector() {
        let (ity, bits): (Type, i64) = if ty.lane_type() == F32 {
            (I32X4, 0x7FC0_0000)
        } else {
            (I64X2, 0x7FF8_0000_0000_0000u64 as i64)
        };
        let canon_lane = b.ins().iconst(ity.lane_type(), bits);
        let canon = b.ins().splat(ity, canon_lane);
        let ri = vcast(b, r, ity);
        let sel = b.ins().bitselect(is_nan, canon, ri);
        vcast(b, sel, ty)
    } else {
        let canon = if ty == F32 {
            b.ins().f32const(f32::from_bits(0x7FC0_0000))
        } else {
            b.ins().f64const(f64::from_bits(0x7FF8_0000_0000_0000))
        };
        b.ins().select(is_nan, canon, r)
    }
}

#[cfg_attr(loom, allow(dead_code))]
pub(crate) fn float_un(b: &mut FunctionBuilder, op: FUnOp, x: Value) -> Value {
    match op {
        FUnOp::Abs => b.ins().fabs(x),
        FUnOp::Neg => b.ins().fneg(x),
        FUnOp::Sqrt => b.ins().sqrt(x),
        FUnOp::Ceil => b.ins().ceil(x),
        FUnOp::Floor => b.ins().floor(x),
        FUnOp::Trunc => b.ins().trunc(x),
        FUnOp::Nearest => b.ins().nearest(x),
    }
}

#[cfg_attr(loom, allow(dead_code))]
pub(crate) fn libcalls() -> [(&'static str, *const u8); 14] {
    use core::ffi::{c_int, c_void};
    extern "C" {
        fn memcpy(dst: *mut c_void, src: *const c_void, n: usize) -> *mut c_void;
        fn memmove(dst: *mut c_void, src: *const c_void, n: usize) -> *mut c_void;
        fn memset(dst: *mut c_void, c: c_int, n: usize) -> *mut c_void;
        fn memcmp(a: *const c_void, b: *const c_void, n: usize) -> c_int;
        fn ceilf(x: f32) -> f32;
        fn ceil(x: f64) -> f64;
        fn floorf(x: f32) -> f32;
        fn floor(x: f64) -> f64;
        fn truncf(x: f32) -> f32;
        fn trunc(x: f64) -> f64;
        fn nearbyintf(x: f32) -> f32;
        fn nearbyint(x: f64) -> f64;
        fn fmaf(a: f32, b: f32, c: f32) -> f32;
        fn fma(a: f64, b: f64, c: f64) -> f64;
    }
    [
        ("memcpy", memcpy as *const u8),
        ("memmove", memmove as *const u8),
        ("memset", memset as *const u8),
        ("memcmp", memcmp as *const u8),
        ("ceilf", ceilf as *const u8),
        ("ceil", ceil as *const u8),
        ("floorf", floorf as *const u8),
        ("floor", floor as *const u8),
        ("truncf", truncf as *const u8),
        ("trunc", trunc as *const u8),
        ("nearbyintf", nearbyintf as *const u8),
        ("nearbyint", nearbyint as *const u8),
        ("fmaf", fmaf as *const u8),
        ("fma", fma as *const u8),
    ]
}

/// Cranelift optimization level for [`KernelCompileOpts`] (`#3581` / `#3417` Slice 0).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum JitOptLevel {
    /// Cranelift `opt_level = "speed"` (the production default).
    #[default]
    Speed,
    /// Cranelift `opt_level = "none"` (fastalloc / unoptimized lowering, for startup-time
    /// comparison and `#3417` Slice 0).
    None,
}

/// Optional per-phase compile-time accumulators for [`KernelCompileOpts`] (`#3581`).
///
/// Parallel worker phases (`lower_ns`, `cranelift_ns`, `validate_ns`) sum CPU nanoseconds across
/// worker threads; wall time is measured by the caller around `compile_kernel_module_with_opts`.
#[derive(Debug, Default)]
pub struct CompilePhaseTimings {
    pub lower_ns: std::sync::atomic::AtomicU64,
    pub cranelift_ns: std::sync::atomic::AtomicU64,
    pub validate_ns: std::sync::atomic::AtomicU64,
    pub define_ns: std::sync::atomic::AtomicU64,
    pub trampoline_ns: std::sync::atomic::AtomicU64,
    pub finalize_ns: std::sync::atomic::AtomicU64,
    pub code_bytes: std::sync::atomic::AtomicU64,
    pub func_count: std::sync::atomic::AtomicU64,
}

#[cfg_attr(loom, allow(dead_code))]
fn build_jit_isa(opt_level: &str) -> Result<cranelift_codegen::isa::OwnedTargetIsa, String> {
    use cranelift_codegen::settings::{self, Configurable};
    let mut flags = settings::builder();
    let _ = flags.set("is_pic", "false");
    let _ = flags.set("preserve_frame_pointers", "true");
    let _ = flags.set("opt_level", opt_level);
    let _ = flags.set("enable_probestack", "false");
    let per_pass = cfg!(any(debug_assertions, fuzzing));
    let _ = flags.set("enable_verifier", if per_pass { "true" } else { "false" });
    cranelift_native::builder()
        .map_err(|e| e.to_string())?
        .finish(settings::Flags::new(flags))
        .map_err(|e| e.to_string())
}

#[cfg_attr(loom, allow(dead_code))]
pub(crate) fn jit_isa_for(
    opt_level: JitOptLevel,
) -> Result<cranelift_codegen::isa::OwnedTargetIsa, JitError> {
    static CACHED_SPEED: std::sync::OnceLock<
        Result<cranelift_codegen::isa::OwnedTargetIsa, String>,
    > = std::sync::OnceLock::new();
    static CACHED_NONE: std::sync::OnceLock<
        Result<cranelift_codegen::isa::OwnedTargetIsa, String>,
    > = std::sync::OnceLock::new();
    let res = match opt_level {
        JitOptLevel::Speed => CACHED_SPEED.get_or_init(|| build_jit_isa("speed")),
        JitOptLevel::None => CACHED_NONE.get_or_init(|| build_jit_isa("none")),
    };
    match res {
        Ok(isa) => Ok(Arc::clone(isa)),
        Err(msg) => Err(JitError::Backend(msg.clone())),
    }
}

#[cfg_attr(loom, allow(dead_code))]
pub(crate) fn jit_isa() -> Result<cranelift_codegen::isa::OwnedTargetIsa, JitError> {
    jit_isa_for(JitOptLevel::Speed)
}

/// Evaluate `work(i, &mut worker_state)` for `i in 0..n` across available CPU cores when
/// `n >= 16`, returning results in deterministic `0..n` order. Stops workers promptly on the
/// first `Err` and resumes panics cleanly on the calling thread.
#[cfg_attr(loom, allow(dead_code))]
pub(crate) fn par_try_map<S, T: Send, E: Send>(
    n: usize,
    init: impl Fn() -> S + Sync,
    work: impl Fn(usize, &mut S) -> Result<T, E> + Sync,
) -> Result<Vec<T>, E> {
    let workers = if n >= 16 {
        std::thread::available_parallelism()
            .map_or(1, |p| p.get())
            .clamp(1, n)
    } else {
        1
    };
    if workers == 1 {
        let mut state = init();
        let mut out = Vec::with_capacity(n);
        for i in 0..n {
            out.push(work(i, &mut state)?);
        }
        return Ok(out);
    }
    use core::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    let next = AtomicUsize::new(0);
    let failed = AtomicBool::new(false);
    let shards: Vec<Result<Vec<(usize, T)>, E>> = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..workers)
            .map(|_| {
                scope.spawn(|| {
                    let mut state = init();
                    let mut local = Vec::new();
                    loop {
                        if failed.load(Ordering::Relaxed) {
                            break;
                        }
                        let i = next.fetch_add(1, Ordering::Relaxed);
                        if i >= n {
                            break;
                        }
                        match work(i, &mut state) {
                            Ok(val) => local.push((i, val)),
                            Err(e) => {
                                failed.store(true, Ordering::Relaxed);
                                return Err(e);
                            }
                        }
                    }
                    Ok(local)
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|h| match h.join() {
                Ok(res) => res,
                Err(p) => std::panic::resume_unwind(p),
            })
            .collect()
    });
    let mut slots: Vec<Option<T>> = (0..n).map(|_| None).collect();
    for shard in shards {
        for (i, val) in shard? {
            slots[i] = Some(val);
        }
    }
    Ok(slots
        .into_iter()
        .map(|s| s.expect("par_try_map populated all indices"))
        .collect())
}

#[cfg(any(unix, windows))]
#[cfg_attr(loom, allow(dead_code))]
pub(crate) fn trap_capture_addr() -> Option<*const ()> {
    extern "C" {
        fn temen_capture_explicit_trap(fp: usize);
    }
    Some(temen_capture_explicit_trap as unsafe extern "C" fn(usize) as *const ())
}

#[cfg(not(any(unix, windows)))]
#[cfg_attr(loom, allow(dead_code))]
pub(crate) fn trap_capture_addr() -> Option<*const ()> {
    None
}

// ======================= Software stack-limit helper ===========================================

pub(crate) mod stack_check {
    /// Headroom (bytes) the prologue stack-limit check reserves below the limit.
    #[cfg_attr(loom, allow(dead_code))]
    pub(crate) const RED_ZONE: u64 = 1 << 14; // 16 KiB

    /// Stack limit for guest code entered on the calling OS thread's own stack (low bound + 25%
    /// host headroom), or `0` if `sp` is not on the thread's stack.
    #[cfg_attr(loom, allow(dead_code))]
    pub(crate) extern "C" fn thread_limit() -> u64 {
        thread_local! {
            static BOUNDS: std::cell::Cell<Option<(u64, u64)>> = const { std::cell::Cell::new(None) };
        }
        let (low, high) = BOUNDS.with(|b| {
            b.get().unwrap_or_else(|| {
                let v = stack_bounds();
                b.set(Some(v));
                v
            })
        });
        let sp = stack_pointer();
        if low != 0 && sp > low && sp <= high {
            return low + (high - low) / 4;
        }
        0
    }

    /// Read the current machine stack pointer directly from the SP register.
    #[inline(always)]
    #[cfg_attr(loom, allow(dead_code))]
    pub(crate) fn stack_pointer() -> u64 {
        let sp: u64;
        #[cfg(target_arch = "x86_64")]
        // SAFETY: reads the stack pointer register; touches no memory.
        unsafe {
            core::arch::asm!("mov {}, rsp", out(reg) sp, options(nomem, nostack, preserves_flags));
        }
        #[cfg(target_arch = "aarch64")]
        // SAFETY: reads the stack pointer register; touches no memory.
        unsafe {
            core::arch::asm!("mov {}, sp", out(reg) sp, options(nomem, nostack, preserves_flags));
        }
        #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
        {
            let here = 0u8;
            sp = core::hint::black_box(&here as *const u8 as u64);
        }
        sp
    }

    #[cfg(any(target_os = "linux", target_os = "android"))]
    #[cfg_attr(loom, allow(dead_code))]
    fn stack_bounds() -> (u64, u64) {
        // SAFETY: `attr` is initialised by `pthread_getattr_np` and destroyed once.
        unsafe {
            let mut attr = std::mem::zeroed::<libc::pthread_attr_t>();
            if libc::pthread_getattr_np(libc::pthread_self(), &mut attr) != 0 {
                return (0, 0);
            }
            let (mut addr, mut size) = (std::ptr::null_mut(), 0usize);
            let ok = libc::pthread_attr_getstack(&attr, &mut addr, &mut size) == 0;
            libc::pthread_attr_destroy(&mut attr);
            if !ok {
                return (0, 0);
            }
            (addr as u64, addr as u64 + size as u64)
        }
    }

    #[cfg(target_os = "macos")]
    #[cfg_attr(loom, allow(dead_code))]
    fn stack_bounds() -> (u64, u64) {
        // SAFETY: both calls only read the calling thread's own descriptor.
        unsafe {
            let this = libc::pthread_self();
            let high = libc::pthread_get_stackaddr_np(this) as u64;
            let size = libc::pthread_get_stacksize_np(this) as u64;
            (high - size, high)
        }
    }

    #[cfg(windows)]
    #[cfg_attr(loom, allow(dead_code))]
    fn stack_bounds() -> (u64, u64) {
        let (mut low, mut high) = (0usize, 0usize);
        // SAFETY: writes the calling thread's stack bounds into the two locals.
        unsafe {
            windows_sys::Win32::System::Threading::GetCurrentThreadStackLimits(&mut low, &mut high)
        };
        (low as u64, high as u64)
    }

    #[cfg(not(any(
        target_os = "linux",
        target_os = "android",
        target_os = "macos",
        windows
    )))]
    #[cfg_attr(loom, allow(dead_code))]
    fn stack_bounds() -> (u64, u64) {
        (0, 0)
    }
}

// ======================= Validator mutation harness (#2799) ====================================

/// #2799 — the machine-code validator's accept-direction mutation test: compile `m` through
/// [`kernel_engine::compile_kernel_module`] with capture armed, rewrite each accepted function
/// where a rewrite must make the validator reject it, and report the outcome.
#[cfg(all(
    feature = "validator-mutants",
    any(target_arch = "x86_64", target_arch = "aarch64"),
    not(loom)
))]
#[doc(hidden)]
pub fn validator_mutants(m: &IrModule) -> Result<ValidatorMutants, JitError> {
    validate::arm_capture();
    let compiled = compile(m, 0);
    let caps = validate::take_capture();
    compiled?;
    #[cfg(target_arch = "x86_64")]
    return Ok(validate::x86::mutants::run(&caps));
    #[cfg(target_arch = "aarch64")]
    return Ok(validate::aarch64::mutants::run(&caps));
}

// ======================= Lean leaf compute wrapper over kernel_engine ==========================

#[cfg(not(loom))]
mod leaf {
    use super::*;
    use crate::kernel_engine::{
        BoundMode, BridgeCapOutcome, CompiledKernelModule, KernelBridge, KernelCompileError,
        KernelFiber, KernelFiberStep, KernelInitialData, KernelMemory,
    };
    use std::sync::{OnceLock, Weak};
    use temen_ir::FuncIdx;
    use temen_kernel::{FuelCell, Trap};

    const MAX_LEAF_FIBERS: usize = 16_384;
    const LEAF_FIBER_GEN_SHIFT: u32 = 24;
    const LEAF_FIBER_SLOT_MASK: u64 = (1u64 << LEAF_FIBER_GEN_SHIFT) - 1;
    const LEAF_FIBER_GEN_MASK: u64 = 0xffff_ffff;

    enum LeafFiberSlot {
        Ready(Option<KernelFiber>),
        Running,
        Finished,
    }

    struct LeafFiberEntry {
        gen: u64,
        state: LeafFiberSlot,
    }

    #[derive(Default)]
    struct LeafFiberTable {
        entries: Vec<LeafFiberEntry>,
        free_slots: Vec<usize>,
    }

    /// Minimal single-threaded [`KernelBridge`] for leaf compute tests and benchmarks (empty
    /// powerbox, single-threaded [`KernelFiber`] support, trap backtrace capture).
    pub(crate) struct LeafBridge {
        compiled: Option<Arc<CompiledKernelModule>>,
        mem: Option<Arc<KernelMemory>>,
        poll: Arc<AtomicU64>,
        self_ref: OnceLock<Weak<LeafBridge>>,
        fibers: Mutex<LeafFiberTable>,
        trap_bt: Mutex<Vec<JitFrameLoc>>,
        trap_fiber: Mutex<Option<i64>>,
    }

    impl Default for LeafBridge {
        fn default() -> Self {
            Self {
                compiled: None,
                mem: None,
                poll: Arc::new(AtomicU64::new(0)),
                self_ref: OnceLock::new(),
                fibers: Mutex::new(LeafFiberTable::default()),
                trap_bt: Mutex::new(Vec::new()),
                trap_fiber: Mutex::new(None),
            }
        }
    }

    impl LeafBridge {
        fn new(
            compiled: Arc<CompiledKernelModule>,
            mem: Arc<KernelMemory>,
            poll: Arc<AtomicU64>,
        ) -> Arc<Self> {
            let b = Arc::new(Self {
                compiled: Some(compiled),
                mem: Some(mem),
                poll,
                self_ref: OnceLock::new(),
                fibers: Mutex::new(LeafFiberTable::default()),
                trap_bt: Mutex::new(Vec::new()),
                trap_fiber: Mutex::new(None),
            });
            let _ = b.self_ref.set(Arc::downgrade(&b));
            b
        }

        fn take_backtrace(&self) -> Vec<JitFrameLoc> {
            std::mem::take(&mut *self.trap_bt.lock().unwrap_or_else(|e| e.into_inner()))
        }

        fn take_trap_fiber(&self) -> Option<i64> {
            self.trap_fiber
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .take()
        }

        fn capture_parked_backtraces(&self) -> Vec<(i64, Vec<JitFrameLoc>)> {
            let Some(compiled) = &self.compiled else {
                return Vec::new();
            };
            if compiled.src_ranges().is_empty() {
                return Vec::new();
            }
            let fibers = self.fibers.lock().unwrap_or_else(|e| e.into_inner());
            let mut out = Vec::new();
            for (idx, entry) in fibers.entries.iter().enumerate() {
                if let LeafFiberSlot::Ready(Some(kf)) = &entry.state {
                    if let Some(stack) = kf.parked_stack_slice() {
                        let mut frames: Vec<JitFrameLoc> = Vec::new();
                        for w in stack.chunks_exact(8) {
                            let pc = u64::from_le_bytes(w.try_into().unwrap()) as usize;
                            if let Some(loc) = compiled.symbolize(pc) {
                                if frames.last() != Some(&loc) {
                                    frames.push(loc);
                                }
                            }
                        }
                        if !frames.is_empty() {
                            let handle = (((entry.gen & LEAF_FIBER_GEN_MASK)
                                << LEAF_FIBER_GEN_SHIFT)
                                | (idx as u64)) as i64;
                            out.push((handle, frames));
                        }
                    }
                }
            }
            out
        }
    }

    impl KernelBridge for LeafBridge {
        fn on_poll(
            &self,
            flags: u64,
            _upcall_depth: u32,
            _fuel: &mut FuelCell,
        ) -> Result<crate::kernel_engine::PollOutcome, Trap> {
            if flags != 0 {
                return Err(Trap::OutOfFuel);
            }
            Ok(crate::kernel_engine::PollOutcome::Continue)
        }

        fn record_trap_backtrace(&self, frames: Vec<JitFrameLoc>) {
            *self.trap_bt.lock().unwrap_or_else(|e| e.into_inner()) = frames;
        }

        fn record_trap_fiber(&self, fiber: i64) {
            let mut tf = self.trap_fiber.lock().unwrap_or_else(|e| e.into_inner());
            if tf.is_none() {
                *tf = Some(fiber);
            }
        }

        fn on_fuel_refill(&self, _fuel: &mut FuelCell) -> Result<(), Trap> {
            Err(Trap::OutOfFuel)
        }

        fn futex_wait(
            &self,
            addr: u64,
            expected: i64,
            width64: bool,
            timeout_ns: i64,
            _fuel: &mut FuelCell,
        ) -> Result<i32, crate::kernel_engine::BridgeErr> {
            let Some(mem) = &self.mem else {
                return Err(Trap::MemoryFault.into());
            };
            let Some(cur) = mem.atomic_load(addr, width64) else {
                return Err(Trap::MemoryFault.into());
            };
            let matches = if width64 {
                cur == expected as u64
            } else {
                (cur as u32) == (expected as u32)
            };
            if !matches {
                return Ok(1); // not-equal
            }
            if timeout_ns == 0 {
                return Ok(2); // timed out immediately
            }
            // Single-threaded leaf run with no other vCPU to wake it -> deadlock fault.
            Err(Trap::ThreadFault.into())
        }

        fn futex_notify(&self, addr: u64, _count: u32) -> Result<i32, Trap> {
            let Some(mem) = &self.mem else {
                return Err(Trap::MemoryFault);
            };
            // Verify alignment & bounds (4-byte futex word).
            if mem.atomic_load(addr, false).is_none() {
                return Err(Trap::MemoryFault);
            }
            Ok(0)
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

        fn thread_join(
            &self,
            _handle: i32,
            _fuel: &mut FuelCell,
        ) -> Result<(i64, i64), crate::kernel_engine::BridgeErr> {
            Err(Trap::ThreadFault.into())
        }

        fn fiber_new(&self, func_idx: u32, arg0: i64) -> Result<i64, Trap> {
            let (Some(compiled), Some(mem)) = (&self.compiled, &self.mem) else {
                return Err(Trap::FiberFault);
            };
            let Some(weak) = self.self_ref.get() else {
                return Err(Trap::FiberFault);
            };
            let Some(bridge) = weak.upgrade() else {
                return Err(Trap::FiberFault);
            };
            let slot_idx = ((func_idx as u64) & compiled.fn_table_mask) as u32;
            let mut kfiber = KernelFiber::try_new(
                Arc::clone(compiled),
                slot_idx,
                arg0,
                Arc::clone(mem),
                &self.poll,
                bridge,
            )
            .ok();
            let mut fibers = self.fibers.lock().unwrap_or_else(|e| e.into_inner());
            let (idx, gen) = if let Some(idx) = fibers.free_slots.pop() {
                let entry = &mut fibers.entries[idx];
                (idx, entry.gen)
            } else {
                if fibers.entries.len() >= MAX_LEAF_FIBERS {
                    return Err(Trap::FiberFault);
                }
                let idx = fibers.entries.len();
                fibers.entries.push(LeafFiberEntry {
                    gen: 0,
                    state: LeafFiberSlot::Finished,
                });
                (idx, 0)
            };
            let handle =
                (((gen & LEAF_FIBER_GEN_MASK) << LEAF_FIBER_GEN_SHIFT) | (idx as u64)) as i64;
            if let Some(ref mut f) = kfiber {
                f.set_guest_handle(handle);
            }
            fibers.entries[idx].state = LeafFiberSlot::Ready(kfiber);
            Ok(handle)
        }

        fn fiber_resume(
            &self,
            handle: i64,
            val: i64,
            _block: bool,
            fuel: &mut FuelCell,
            carrier_tls: &mut i64,
        ) -> Result<(i32, i64), crate::kernel_engine::BridgeErr> {
            let raw = handle as u64;
            let idx = (raw & LEAF_FIBER_SLOT_MASK) as usize;
            let req_gen = (raw >> LEAF_FIBER_GEN_SHIFT) & LEAF_FIBER_GEN_MASK;
            let kfiber = {
                let mut fibers = self.fibers.lock().unwrap_or_else(|e| e.into_inner());
                let Some(entry) = fibers.entries.get_mut(idx) else {
                    return Err(Trap::FiberFault.into());
                };
                let cur_gen = entry.gen & LEAF_FIBER_GEN_MASK;
                if req_gen != cur_gen {
                    if req_gen < entry.gen {
                        return Ok((temen_kernel::ERRNO_EBADF, 0));
                    }
                    return Err(Trap::FiberFault.into());
                }
                match std::mem::replace(&mut entry.state, LeafFiberSlot::Running) {
                    LeafFiberSlot::Ready(Some(f)) => f,
                    LeafFiberSlot::Ready(None) => {
                        entry.state = LeafFiberSlot::Finished;
                        entry.gen += 1;
                        fibers.free_slots.push(idx);
                        return Err(Trap::FiberFault.into());
                    }
                    other => {
                        entry.state = other;
                        return Err(Trap::FiberFault.into());
                    }
                }
            };
            let (maybe_fiber, step) = kfiber.resume_owned(val, fuel, carrier_tls);
            let mut fibers = self.fibers.lock().unwrap_or_else(|e| e.into_inner());
            let LeafFiberTable {
                entries,
                free_slots,
            } = &mut *fibers;
            let entry = &mut entries[idx];
            match step {
                KernelFiberStep::Suspended(v) => {
                    entry.state = match maybe_fiber {
                        Some(f) => LeafFiberSlot::Ready(Some(f)),
                        None => {
                            entry.gen += 1;
                            free_slots.push(idx);
                            LeafFiberSlot::Finished
                        }
                    };
                    Ok((0, v))
                }
                KernelFiberStep::Complete(v) => {
                    entry.state = LeafFiberSlot::Finished;
                    entry.gen += 1;
                    free_slots.push(idx);
                    Ok((1, v))
                }
                KernelFiberStep::Parked => {
                    entry.state = match maybe_fiber {
                        Some(f) => LeafFiberSlot::Ready(Some(f)),
                        None => {
                            entry.gen += 1;
                            free_slots.push(idx);
                            LeafFiberSlot::Finished
                        }
                    };
                    Ok((3, 0))
                }
                KernelFiberStep::Trapped(t) => {
                    entry.state = LeafFiberSlot::Finished;
                    entry.gen += 1;
                    free_slots.push(idx);
                    let mut tf = self.trap_fiber.lock().unwrap_or_else(|e| e.into_inner());
                    if tf.is_none() {
                        *tf = Some(handle);
                    }
                    Err(t.into())
                }
                KernelFiberStep::Frozen(_) => {
                    entry.state = LeafFiberSlot::Finished;
                    entry.gen += 1;
                    free_slots.push(idx);
                    Err(crate::kernel_engine::BridgeErr::Freeze)
                }
            }
        }

        fn fiber_suspend(&self, val: i64) -> Result<i64, crate::kernel_engine::BridgeErr> {
            crate::kernel_engine::suspend_current_fiber(val).ok_or_else(|| Trap::FiberFault.into())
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

    pub(crate) fn map_compile_err(e: KernelCompileError) -> JitError {
        match e {
            KernelCompileError::Unsupported(s) => JitError::Unsupported(s),
            KernelCompileError::InvalidTypeRef(_) => JitError::Malformed,
            KernelCompileError::Rejected(s) => JitError::Rejected(s),
            KernelCompileError::Backend(s) => JitError::Backend(s),
        }
    }

    fn map_trap(t: Trap) -> TrapKind {
        TrapKind::from_code(t.code() as u32).unwrap_or(TrapKind::Malformed)
    }

    /// Reusable compiled single-module JIT artifact backed by [`CompiledKernelModule`].
    pub struct CompiledModule {
        compiled: Arc<CompiledKernelModule>,
        entry: FuncIdx,
        n_params: usize,
        mem_size_log2: Option<u8>,
        reserved_log2: u8,
        initial_data: Vec<KernelInitialData>,
        last_trap_bt: Vec<JitFrameLoc>,
        last_trap_fiber: Option<i64>,
        keep_parked_backtraces: bool,
        parked_backtraces: Vec<(i64, Vec<JitFrameLoc>)>,
    }

    impl CompiledModule {
        /// Compile `m` for entry function `func` with reservation `reserved_log2`.
        pub fn compile_with_reserved(
            m: &IrModule,
            func: FuncIdx,
            reserved_log2: u8,
        ) -> Result<Self, JitError> {
            supported(m)?;
            let Some(entry_fn) = m.funcs.get(func as usize) else {
                return Err(JitError::Malformed);
            };
            let n_params = entry_fn.params.len();
            let mem_size_log2 = m.memory.map(|mc| mc.size_log2);
            let min_reserved_log2 = mem_size_log2.map(|sz| reserved_log2.max(sz));
            let compiled = Arc::new(
                crate::kernel_engine::compile_kernel_module_with_opts(
                    m,
                    crate::kernel_engine::KernelCompileOpts {
                        bound_mode: BoundMode::DynamicVmCtx,
                        freezable: false,
                        min_reserved_log2,
                        ..Default::default()
                    },
                )
                .map_err(map_compile_err)?,
            );
            let initial_data = m
                .data
                .iter()
                .map(|d| KernelInitialData {
                    offset: d.offset,
                    bytes: d.bytes.clone(),
                    readonly: d.readonly,
                })
                .collect();
            Ok(Self {
                compiled,
                entry: func,
                n_params,
                mem_size_log2,
                reserved_log2,
                initial_data,
                last_trap_bt: Vec::new(),
                last_trap_fiber: None,
                keep_parked_backtraces: false,
                parked_backtraces: Vec::new(),
            })
        }

        /// Opt in to capturing parked fibers' backtraces at the end of each [`Self::run`].
        pub fn keep_parked_backtraces(&mut self, keep: bool) {
            self.keep_parked_backtraces = keep;
        }

        /// Backtrace captured for parked fiber `handle` at the end of the last [`Self::run`]
        /// (when [`Self::keep_parked_backtraces`] was enabled). Ignores top-byte guest tags.
        pub fn fiber_backtrace(&self, handle: i64) -> Vec<JitFrameLoc> {
            let masked = (handle as u64) & 0x00ff_ffff_ffff_ffff;
            self.parked_backtraces
                .iter()
                .find(|(h, _)| ((*h as u64) & 0x00ff_ffff_ffff_ffff) == masked)
                .map(|(_, frames)| frames.clone())
                .unwrap_or_default()
        }

        /// Trapping fiber attribution from the most recent [`Self::run`]: `Some(handle)` if a
        /// fiber trapped, `Some(-1)` if the root trapped, `None` on normal return.
        pub fn last_trap_fiber(&self) -> Option<i64> {
            self.last_trap_fiber
        }

        /// Run the compiled entry function with `args`, optional `init_mem`, and optional
        /// post-run memory capture (`Some(0)` skips capture; `None` captures the backed prefix).
        pub fn run(
            &mut self,
            args: &[i64],
            init_mem: Option<&[u8]>,
            snapshot_cap: Option<usize>,
        ) -> Result<(JitOutcome, Vec<u8>), JitError> {
            if args.len() < self.n_params {
                return Err(JitError::Malformed);
            }
            self.last_trap_bt.clear();
            self.last_trap_fiber = None;
            self.parked_backtraces.clear();
            let mem = match self.mem_size_log2 {
                Some(size_log2) => {
                    let res_log2 = self.reserved_log2.max(size_log2);
                    let data: Vec<KernelInitialData> = match init_mem {
                        Some(bytes) => {
                            let cap = 1usize << size_log2;
                            let n = bytes.len().min(cap);
                            let mut v = Vec::with_capacity(1 + self.initial_data.len());
                            v.push(KernelInitialData {
                                offset: 0,
                                bytes: bytes[..n].to_vec(),
                                readonly: false,
                            });
                            v.extend(self.initial_data.iter().cloned());
                            v
                        }
                        None => self.initial_data.clone(),
                    };
                    let Some(km) = KernelMemory::try_new_growable(size_log2, res_log2, &data)
                    else {
                        return Ok((JitOutcome::Trapped(TrapKind::ThreadFault), Vec::new()));
                    };
                    km
                }
                None => KernelMemory::empty(),
            };
            let poll = Arc::new(AtomicU64::new(0));
            let mut fuel = FuelCell::unlimited();
            let mut carrier_tls = 0i64;
            let bridge = LeafBridge::new(
                Arc::clone(&self.compiled),
                Arc::clone(&mem),
                Arc::clone(&poll),
            );
            let res = self.compiled.run_entry(
                self.entry,
                &args[..self.n_params],
                &mem,
                &poll,
                &mut fuel,
                &mut carrier_tls,
                Arc::clone(&bridge) as Arc<dyn KernelBridge>,
            );
            self.last_trap_bt = bridge.take_backtrace();
            if self.keep_parked_backtraces {
                self.parked_backtraces = bridge.capture_parked_backtraces();
            }
            let outcome = match res {
                Ok(results) => {
                    self.last_trap_fiber = None;
                    JitOutcome::Returned(results)
                }
                Err(t) => {
                    self.last_trap_fiber = Some(bridge.take_trap_fiber().unwrap_or(-1));
                    JitOutcome::Trapped(map_trap(t))
                }
            };
            let captured = match snapshot_cap {
                None => Vec::new(),
                Some(0) => mem.snapshot_low().unwrap_or_default(),
                Some(limit) => {
                    let mut bytes = mem.snapshot_low().unwrap_or_default();
                    bytes.truncate(limit);
                    bytes
                }
            };
            Ok((outcome, captured))
        }

        /// Total emitted machine-code bytes (guest functions + trampolines).
        pub fn code_byte_count(&self) -> usize {
            self.compiled.code_bytes()
        }

        /// Source-location ranges collected when compiled with `-g` debug info.
        pub fn src_ranges(&self) -> &[SrcRange] {
            self.compiled.src_ranges()
        }

        /// Per-source-variable machine-location lists.
        pub fn var_locations(&self) -> &[VarMachineInfo] {
            self.compiled.var_locations()
        }

        /// Synthesized DWARF `.debug_line` section. Empty without `-g`.
        pub fn debug_line_section(&self) -> Vec<u8> {
            self.compiled.debug_line_section()
        }

        /// Synthesized DWARF `(.debug_info, .debug_abbrev)`. Empty without `-g`.
        pub fn debug_info_sections(&self) -> (Vec<u8>, Vec<u8>) {
            self.compiled.debug_info_sections()
        }

        /// Synthesized DWARF `.debug_loc` location lists. Empty without `-g`.
        pub fn debug_loc_section(&self) -> Vec<u8> {
            self.compiled.debug_loc_section()
        }

        /// Synthesized DWARF `.debug_frame` CFI section. Empty without `-g`.
        pub fn debug_frame_section(&self) -> Vec<u8> {
            self.compiled.debug_frame_section()
        }

        /// Symbolize a machine PC into source coordinates.
        pub fn symbolize(&self, pc: usize) -> Option<JitFrameLoc> {
            self.compiled.symbolize(pc)
        }

        /// Symbolize a captured trap stack into guest source frames.
        pub fn trap_backtrace(&self, pc: usize, rets: &[usize]) -> Vec<JitFrameLoc> {
            self.compiled.trap_backtrace(pc, rets)
        }

        /// Captured trap backtrace from the most recent [`Self::run`].
        pub fn last_trap_backtrace(&self) -> &[JitFrameLoc] {
            &self.last_trap_bt
        }

        /// Synthesize an in-memory ELF64 object containing DWARF sections for GDB/LLDB.
        pub fn elf_object(&self) -> Vec<u8> {
            self.compiled.elf_object()
        }

        /// Register this module's JIT code + DWARF with GDB/LLDB via the GDB JIT interface.
        pub fn register_with_gdb(&self) -> Option<gdb::GdbRegistration> {
            self.compiled.register_with_gdb()
        }

        /// Underlying [`CompiledKernelModule`] handle.
        pub fn kernel_module(&self) -> &Arc<CompiledKernelModule> {
            &self.compiled
        }

        #[cfg(all(test, any(target_os = "linux", target_os = "android"), not(loom)))]
        pub(crate) fn window_sizes(&self) -> (usize, usize) {
            match self.mem_size_log2 {
                Some(s) => (1usize << s, 1usize << self.reserved_log2.max(s)),
                None => (0, 0),
            }
        }
    }

    /// Compile `func` of `m` to a reusable [`CompiledModule`] with an empty powerbox.
    pub fn compile(m: &IrModule, func: FuncIdx) -> Result<CompiledModule, JitError> {
        CompiledModule::compile_with_reserved(m, func, temen_ir::default_reserved_log2())
    }

    /// Compile `m` and run `func` on `args` with an empty powerbox.
    pub fn compile_and_run(
        m: &IrModule,
        func: FuncIdx,
        args: &[i64],
    ) -> Result<JitOutcome, JitError> {
        let mut cm = compile(m, func)?;
        let (outcome, _) = cm.run(args, None, None)?;
        Ok(outcome)
    }

    /// Compile `m`, run `func` on `args`, and capture the guest window's backed prefix.
    /// When `init_mem` is non-empty it seeds the window before the run; when empty, `m.data` seeds it.
    pub fn compile_and_run_capture(
        m: &IrModule,
        func: FuncIdx,
        args: &[i64],
        init_mem: &[u8],
    ) -> Result<(JitOutcome, Vec<u8>), JitError> {
        compile_and_run_capture_reserved(m, func, args, init_mem, temen_ir::default_reserved_log2())
    }

    /// Like [`compile_and_run_capture`], with an explicit virtual reservation `reserved_log2`.
    pub fn compile_and_run_capture_reserved(
        m: &IrModule,
        func: FuncIdx,
        args: &[i64],
        init_mem: &[u8],
        reserved_log2: u8,
    ) -> Result<(JitOutcome, Vec<u8>), JitError> {
        let mut cm = CompiledModule::compile_with_reserved(m, func, reserved_log2)?;
        let seed = (!init_mem.is_empty()).then_some(init_mem);
        cm.run(args, seed, Some(0))
    }
}

#[cfg(all(test, unix, target_arch = "x86_64", not(loom)))]
pub(crate) use leaf::LeafBridge;
#[cfg(not(loom))]
pub use leaf::{
    compile, compile_and_run, compile_and_run_capture, compile_and_run_capture_reserved,
    CompiledModule,
};

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicBool;

    #[test]
    fn freeze_controller_fires_once_and_retires() {
        let fc = FreezeController::new();
        let fired = Arc::new(AtomicBool::new(false));
        let f2 = Arc::clone(&fired);
        fc.publish_callback(Some(Arc::new(move || {
            f2.store(true, Ordering::Release);
        })));
        fc.request_freeze();
        assert!(fired.load(Ordering::Acquire));
        fc.request_freeze(); // second request is a no-op
        assert!(fc.retire_callback());
    }

    #[test]
    fn freeze_controller_none_retires_immediately() {
        let fc = FreezeController::new();
        fc.publish_callback(None);
        fc.request_freeze();
        assert!(!fc.retire_callback());
    }

    #[test]
    fn symbolizes_pc_directly_callers_at_ret_minus_one_and_stops_at_host() {
        let loc = |func: u32, line: u32| JitFrameLoc {
            func,
            func_name: None,
            file: "f.c".into(),
            line,
            col: 0,
        };
        let sym = |a: usize| match a {
            0x100 => Some(loc(2, 5)),
            0x199 => Some(loc(1, 10)),
            0x299 => Some(loc(0, 20)),
            _ => None,
        };
        let frames = symbolize_capture(0x100, &[0x19a, 0x29a, 0x999, 0x100], sym);
        assert_eq!(frames, vec![loc(2, 5), loc(1, 10), loc(0, 20)]);
    }

    #[cfg(not(loom))]
    #[test]
    fn compile_and_run_capture_overlays_module_data_over_init_mem() {
        let src = r#"memory 17
data 20480 "\x01\x00\x00\x00"
func () -> (i64) {
block 0 () {
  p_seed = i64.const 16384
  v_seed = i64.load p_seed
  p_fn = i64.const 20480
  fn_idx = i32.load p_fn
  v_call = call.dyn (i64) -> (i64) fn_idx (v_seed)
  return v_call
  }
}
func (i64) -> (i64) {
block 0 (x: i64) {
  k = i64.const 5
  r = i64.add x k
  return r
  }
}
"#;
        let m = temen_text::parse_module(src).expect("parse");
        temen_verify::verify_module(&m).expect("verify");
        let mut seed = vec![0u8; 1 << 17];
        seed[16384..16392].copy_from_slice(&37i64.to_le_bytes());
        let (out, mem) = compile_and_run_capture(&m, 0, &[], &seed).expect("jit");
        assert_eq!(out, JitOutcome::Returned(vec![42]));
        assert_eq!(&mem[16384..16392], &37i64.to_le_bytes());
        assert_eq!(&mem[20480..20484], &1i32.to_le_bytes());
    }
}
