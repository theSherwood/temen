//! Stateless pure-IR reference interpreter (**OpOracle**) — the differential oracle for
//! `temen-bytecode`, `temen-jit`, `temen-wasm-jit`, and `temen-opt` (`DESIGN.md` §18, `#3191`).
//!
//! It implements the IR's total pure-op semantics directly (§3b: every op produces a defined value
//! or a defined trap — no UB): scalar integer/float arithmetic (with `libm` FMA), §17 SIMD lane
//! ops, flat confined linear memory with `temen-mask` bounds, read-only data segments, and the
//! unconditional NULL guard, direct/indirect/tail calls, dominator block captures, `setjmp`/`longjmp`,
//! and IR-anchored fuel metering.
//!
//! Host capabilities, fibers, threads, and durable freeze/thaw live exclusively in `temen-runtime`
//! (`#3191` / `#3236`): reaching any host/concurrency op here fails closed with its defined trap
//! (`CapFault` / `FiberFault` / `ThreadFault`) rather than panicking.
//!
//! Robustness: assumes a *verified* module, but must never panic even on an unverified one (safe
//! to drive from fuzzers). Any structural surprise yields `Trap::Malformed`.
#![forbid(unsafe_code)]

mod ops;

use std::cell::Cell;
use std::collections::{BTreeSet, HashMap};

use temen_ir::{
    default_reserved_log2, AtomicRmwOp, BlockIdx, ConvOp, Data, FloatTy, Func, FuncIdx, FuncType,
    Inst, IntTy, LoadOp, Module, StoreOp, Terminator, TypeEntry, TypeId, ValIdx, ValType,
};
use temen_mask::Window;

pub use temen_ir::Value;

use crate::ops::{
    atomic_decode, atomic_rmw_apply, atomic_width, bin32, bin64, cast, cmp32, cmp64, decode_loaded,
    fbin32, fbin64, fcmp32, fcmp64, fto_i, fun32, fun64, i_to_f, intun32, intun64, simd_all_true,
    simd_avgr, simd_bitmask, simd_bitselect, simd_convert, simd_dot, simd_dot_i8,
    simd_extadd_pairwise, simd_extmul, simd_extract, simd_fma, simd_narrow, simd_pminmax,
    simd_q15mulr, simd_replace, simd_shuffle, simd_splat, simd_swizzle, simd_vbit_bin,
    simd_vfloat_bin, simd_vfloat_cmp, simd_vfloat_un, simd_vint_bin, simd_vint_cmp, simd_vint_un,
    simd_vsat_bin, simd_vshift, simd_widen, store_bits, trunc_trap, width_mask,
};

/// Default large fuel budget used by differential harnesses when testing pure execution.
pub const DEFAULT_FUEL: u64 = 1 << 40;

/// Maximum nested `call` depth before the oracle traps with [`Trap::StackOverflow`].
const MAX_CALL_DEPTH: usize = 2048;

/// Chunk size (4 KiB) for lazy sparse memory backing. Independent of the host protection page size.
const CHUNK_SIZE: u64 = 4096;

/// `memory.wait` status codes (§12): value != expected (`1`), timed out (`2`).
const WAIT_NOT_EQUAL: i32 = 1;
const WAIT_TIMED_OUT: i32 = 2;

/// Raw untyped SSA value slot: scalars sit in `lo` (with `i32` sign-extended to match the ABI slot
/// convention), `v128` spans `lo` (bytes 0..8) and `hi` (bytes 8..16).
#[derive(Clone, Copy, PartialEq, Debug, Default)]
pub(crate) struct Reg {
    lo: u64,
    hi: u64,
}

impl Reg {
    #[inline]
    pub(crate) fn from_i32(x: i32) -> Reg {
        Reg {
            lo: x as i64 as u64,
            hi: 0,
        }
    }
    #[inline]
    pub(crate) fn from_i64(x: i64) -> Reg {
        Reg {
            lo: x as u64,
            hi: 0,
        }
    }
    #[inline]
    pub(crate) fn from_f32(x: f32) -> Reg {
        Reg {
            lo: x.to_bits() as u64,
            hi: 0,
        }
    }
    #[inline]
    pub(crate) fn from_f64(x: f64) -> Reg {
        Reg {
            lo: x.to_bits(),
            hi: 0,
        }
    }
    #[inline]
    pub(crate) fn from_v128(b: [u8; 16]) -> Reg {
        Reg {
            lo: u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]),
            hi: u64::from_le_bytes([b[8], b[9], b[10], b[11], b[12], b[13], b[14], b[15]]),
        }
    }
    #[inline]
    pub(crate) fn i32(self) -> i32 {
        self.lo as i32
    }
    #[inline]
    pub(crate) fn i64(self) -> i64 {
        self.lo as i64
    }
    #[inline]
    pub(crate) fn f32(self) -> f32 {
        f32::from_bits(self.lo as u32)
    }
    #[inline]
    pub(crate) fn f64(self) -> f64 {
        f64::from_bits(self.lo)
    }
    #[inline]
    pub(crate) fn v128(self) -> [u8; 16] {
        let lo = self.lo.to_le_bytes();
        let hi = self.hi.to_le_bytes();
        [
            lo[0], lo[1], lo[2], lo[3], lo[4], lo[5], lo[6], lo[7], hi[0], hi[1], hi[2], hi[3],
            hi[4], hi[5], hi[6], hi[7],
        ]
    }
    #[inline]
    fn from_value(v: Value) -> Reg {
        match v {
            Value::I32(x) => Reg::from_i32(x),
            Value::I64(x) => Reg::from_i64(x),
            Value::F32(x) => Reg::from_f32(x),
            Value::F64(x) => Reg::from_f64(x),
            Value::V128(b) => Reg::from_v128(b),
            Value::Ref(x) => Reg { lo: x, hi: 0 },
        }
    }
    #[inline]
    fn to_value(self, ty: ValType) -> Value {
        match ty {
            ValType::I32 => Value::I32(self.i32()),
            ValType::I64 => Value::I64(self.i64()),
            ValType::F32 => Value::F32(self.f32()),
            ValType::F64 => Value::F64(self.f64()),
            ValType::V128 => Value::V128(self.v128()),
            ValType::Ref => Value::Ref(self.lo),
            ValType::Cap => Value::I32(self.i32()),
        }
    }
}

/// Reasons execution stopped without producing results.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Trap {
    /// Ran out of fuel at an IR safepoint.
    OutOfFuel,
    /// Integer division or remainder by zero (§3b).
    DivByZero,
    /// Signed `div_s` of `INT_MIN / -1` (§3b).
    IntOverflow,
    /// Memory access outside `[null_guard, mapped)`, misaligned atomic, or store to RO page (§4/§5).
    MemoryFault,
    /// Call recursion exceeded [`MAX_CALL_DEPTH`].
    StackOverflow,
    /// `call.dyn` selected an empty table slot or mismatched signature (§3c).
    IndirectCallType,
    /// Reached an `unreachable` terminator (§3b).
    Unreachable,
    /// Trapping float-to-int conversion saw NaN or an out-of-range value (§3b).
    BadConversion,
    /// Capability operation invoked against the stateless oracle's empty powerbox (§3c).
    CapFault,
    /// Guest invoked the `Exit` capability with the given exit code (§3e).
    Exit(i32),
    /// Fiber operation invoked in the stateless oracle (§12).
    FiberFault,
    /// Thread or indefinite-wait operation invoked in the stateless oracle (§12).
    ThreadFault,
    /// Structurally invalid in a way a verified module never is (defensive only).
    Malformed,
}

impl Trap {
    /// Stable diagnostic name for the trap kind.
    pub fn name(&self) -> &'static str {
        match self {
            Trap::OutOfFuel => "OutOfFuel",
            Trap::DivByZero => "DivByZero",
            Trap::IntOverflow => "IntOverflow",
            Trap::MemoryFault => "MemoryFault",
            Trap::StackOverflow => "StackOverflow",
            Trap::IndirectCallType => "IndirectCallType",
            Trap::Unreachable => "Unreachable",
            Trap::BadConversion => "BadConversion",
            Trap::CapFault => "CapFault",
            Trap::Exit(_) => "Exit",
            Trap::FiberFault => "FiberFault",
            Trap::ThreadFault => "ThreadFault",
            Trap::Malformed => "Malformed",
        }
    }

    /// Canonical wire code ([`temen_ir::trap_code`]) shared with `temen-jit` and `temen-kernel`.
    pub fn code(self) -> i64 {
        use temen_ir::trap_code as c;
        match self {
            Trap::DivByZero => c::DIV_BY_ZERO,
            Trap::IntOverflow => c::INT_OVERFLOW,
            Trap::BadConversion => c::BAD_CONVERSION,
            Trap::Unreachable => c::UNREACHABLE,
            Trap::IndirectCallType => c::INDIRECT_CALL_TYPE,
            Trap::CapFault => c::CAP_FAULT,
            Trap::Exit(k) => c::exit(k),
            Trap::MemoryFault => c::MEMORY_FAULT,
            Trap::FiberFault => c::FIBER_FAULT,
            Trap::ThreadFault => c::THREAD_FAULT,
            Trap::OutOfFuel => c::OUT_OF_FUEL,
            Trap::Malformed => c::MALFORMED,
            Trap::StackOverflow => c::STACK_OVERFLOW,
        }
    }

    /// Decode a wire code produced by [`Self::code`].
    pub fn from_code(code: i64) -> Option<Trap> {
        use temen_ir::trap_code as c;
        Some(match code & 0xffff_ffff {
            c::DIV_BY_ZERO => Trap::DivByZero,
            c::INT_OVERFLOW => Trap::IntOverflow,
            c::BAD_CONVERSION => Trap::BadConversion,
            c::UNREACHABLE => Trap::Unreachable,
            c::INDIRECT_CALL_TYPE => Trap::IndirectCallType,
            c::CAP_FAULT => Trap::CapFault,
            c::EXIT => Trap::Exit((code >> 32) as i32),
            c::MEMORY_FAULT => Trap::MemoryFault,
            c::FIBER_FAULT => Trap::FiberFault,
            c::THREAD_FAULT => Trap::ThreadFault,
            c::OUT_OF_FUEL => Trap::OutOfFuel,
            c::MALFORMED => Trap::Malformed,
            c::STACK_OVERFLOW => Trap::StackOverflow,
            _ => return None,
        })
        .filter(|t| t.code() == code)
    }
}

/// The `-g` source name of `func` in `m.debug_info`, if present.
pub fn func_name(m: &Module, func: FuncIdx) -> Option<&str> {
    m.debug_info
        .as_ref()?
        .func_names
        .iter()
        .find(|f| f.func == func)
        .map(|f| f.name.as_str())
}

thread_local! {
    static LAST_CAPTURE_FAULT: Cell<Option<u64>> = const { Cell::new(None) };
}

/// The window-relative faulting address of the most recent [`run`] / [`run_capture`] /
/// [`run_capture_reserved`] call on this thread, or `None` if it did not fault on an address
/// (including misaligned atomics).
pub fn last_capture_fault_addr() -> Option<u64> {
    LAST_CAPTURE_FAULT.with(Cell::get)
}

/// Run `func` with `args`, burning IR-anchored safepoint fuel from `*fuel`.
pub fn run(m: &Module, func: FuncIdx, args: &[Value], fuel: &mut u64) -> Result<Vec<Value>, Trap> {
    if m.funcs.get(func as usize).is_none() {
        LAST_CAPTURE_FAULT.with(|c| c.set(None));
        return Err(Trap::Malformed);
    }
    let mut mem = OracleMem::root(m, default_reserved_log2(), &[]);
    let res = eval_module(m, func, args, fuel, &mut mem);
    let fault = mem.as_ref().and_then(|mm| mm.fault_addr.get());
    LAST_CAPTURE_FAULT.with(|c| c.set(fault));
    res
}

/// Like [`run`], but seed the window's low bytes with `init_mem` and return the final window
/// contents (up to `init_mem.len()` bytes, clamped to the declared window) alongside the result.
pub fn run_capture(
    m: &Module,
    func: FuncIdx,
    args: &[Value],
    fuel: &mut u64,
    init_mem: &[u8],
) -> (Result<Vec<Value>, Trap>, Vec<u8>) {
    run_capture_reserved(m, func, args, fuel, init_mem, default_reserved_log2())
}

/// Like [`run_capture`], with an explicit `reserved_log2` reservation domain (raised to at least
/// `size_log2`; `0` means fully mapped).
pub fn run_capture_reserved(
    m: &Module,
    func: FuncIdx,
    args: &[Value],
    fuel: &mut u64,
    init_mem: &[u8],
    reserved_log2: u8,
) -> (Result<Vec<Value>, Trap>, Vec<u8>) {
    if m.funcs.get(func as usize).is_none() {
        LAST_CAPTURE_FAULT.with(|c| c.set(None));
        return (Err(Trap::Malformed), Vec::new());
    }
    let mut mem = OracleMem::root(m, reserved_log2, init_mem);
    let res = eval_module(m, func, args, fuel, &mut mem);
    let fault = mem.as_ref().and_then(|mm| mm.fault_addr.get());
    LAST_CAPTURE_FAULT.with(|c| c.set(fault));
    let snap = mem
        .as_ref()
        .map(|mm| mm.snapshot(init_mem.len() as u64))
        .unwrap_or_default();
    (res, snap)
}

/// Host page size for RO and NULL-guard protection granularity parity with native `mprotect`.
fn host_page_size() -> u64 {
    #[cfg(target_family = "wasm")]
    {
        4096
    }
    #[cfg(not(target_family = "wasm"))]
    match page_size::get() as u64 {
        0 => 4096,
        p => p,
    }
}

/// Stateless, lazy-paged, pure-safe linear memory for one oracle run.
struct OracleMem {
    window: Window,
    page: u64,
    null_guard: u64,
    ro_pages: BTreeSet<u64>,
    chunks: HashMap<u64, Box<[u8; CHUNK_SIZE as usize]>>,
    fault_addr: Cell<Option<u64>>,
}

impl OracleMem {
    fn root(m: &Module, reserved_log2: u8, seed: &[u8]) -> Option<Self> {
        let mc = m.memory?;
        let reserved_log2 = reserved_log2.max(mc.size_log2);
        let window = Window::with_mapped(reserved_log2, 1u64 << mc.size_log2.min(63));
        let page = host_page_size();
        let guard = temen_ir::module_null_guard();
        let null_guard = if guard != 0 && guard.is_multiple_of(page) && guard <= window.mapped() {
            guard
        } else {
            0
        };
        let mut mem = Self {
            window,
            page,
            null_guard,
            ro_pages: BTreeSet::new(),
            chunks: HashMap::new(),
            fault_addr: Cell::new(None),
        };
        mem.seed(seed);
        mem.init_data(&m.data);
        Some(mem)
    }

    fn seed(&mut self, init: &[u8]) {
        let n = (init.len() as u64).min(self.window.mapped()) as usize;
        self.write_raw_slice(0, &init[..n]);
    }

    fn init_data(&mut self, data: &[Data]) {
        for d in data {
            self.write_raw_slice(d.offset, &d.bytes);
            if d.readonly && !d.bytes.is_empty() {
                let first = d.offset;
                let last = first + d.bytes.len() as u64 - 1;
                for p in (first / self.page)..=(last / self.page) {
                    self.ro_pages.insert(p);
                }
            }
        }
    }

    fn write_raw_slice(&mut self, mut off: u64, mut src: &[u8]) {
        while !src.is_empty() {
            let chunk_idx = off / CHUNK_SIZE;
            let in_chunk = (off % CHUNK_SIZE) as usize;
            let take = src.len().min(CHUNK_SIZE as usize - in_chunk);
            let piece = &src[..take];
            if piece.iter().any(|&b| b != 0) || self.chunks.contains_key(&chunk_idx) {
                let chunk = self
                    .chunks
                    .entry(chunk_idx)
                    .or_insert_with(|| Box::new([0u8; CHUNK_SIZE as usize]));
                chunk[in_chunk..in_chunk + take].copy_from_slice(piece);
            }
            off += take as u64;
            src = &src[take..];
        }
    }

    #[inline]
    fn byte(&self, off: u64) -> u8 {
        let chunk_idx = off / CHUNK_SIZE;
        self.chunks
            .get(&chunk_idx)
            .map_or(0, |c| c[(off % CHUNK_SIZE) as usize])
    }

    #[inline]
    fn set_byte(&mut self, off: u64, v: u8) {
        let chunk_idx = off / CHUNK_SIZE;
        if v == 0 && !self.chunks.contains_key(&chunk_idx) {
            return;
        }
        let chunk = self
            .chunks
            .entry(chunk_idx)
            .or_insert_with(|| Box::new([0u8; CHUNK_SIZE as usize]));
        chunk[(off % CHUNK_SIZE) as usize] = v;
    }

    fn read_le(&self, base: u64, width: u32) -> u64 {
        let mut raw = 0u64;
        for k in 0..width {
            raw |= (self.byte(base + k as u64) as u64) << (8 * k);
        }
        raw
    }

    fn write_le(&mut self, base: u64, width: u32, bits: u64) {
        for k in 0..width {
            self.set_byte(base + k as u64, (bits >> (8 * k)) as u8);
        }
    }

    fn confine_checked(&self, addr: u64, offset: u64, width: u32) -> Result<u64, Trap> {
        self.fault_addr.set(None);
        self.window
            .checked_reserved(addr, offset, width)
            .ok_or_else(|| {
                self.fault_addr.set(Some(addr.wrapping_add(offset)));
                Trap::MemoryFault
            })
    }

    fn confine_span(&self, addr: u64, len: u64) -> Result<u64, Trap> {
        self.fault_addr.set(None);
        self.window.span_checked(addr, len).ok_or_else(|| {
            self.fault_addr.set(Some(addr));
            Trap::MemoryFault
        })
    }

    fn check_align(&self, base: u64, width: u32) -> Result<(), Trap> {
        if base.is_multiple_of(width as u64) {
            Ok(())
        } else {
            Err(Trap::MemoryFault)
        }
    }

    fn check_prot(&self, base: u64, width: u32, write: bool) -> Result<(), Trap> {
        self.check_prot_span(base, width as u64, write)
    }

    fn check_prot_span(&self, base: u64, len: u64, write: bool) -> Result<(), Trap> {
        let last = base + (len - 1);
        for p in (base / self.page)..=(last / self.page) {
            let p_start = p * self.page;
            if p_start < self.null_guard || p_start >= self.window.mapped() {
                self.fault_addr.set(Some(base));
                return Err(Trap::MemoryFault);
            }
            if write && self.ro_pages.contains(&p) {
                self.fault_addr.set(Some(base));
                return Err(Trap::MemoryFault);
            }
        }
        Ok(())
    }

    fn load(&self, addr: u64, offset: u64, op: LoadOp) -> Result<Value, Trap> {
        let (_, rty, width, signed) = op.info();
        let base = self.confine_checked(addr, offset, width)?;
        self.check_prot(base, width, false)?;
        let raw = self.read_le(base, width);
        Ok(decode_loaded(rty, width, signed, raw))
    }

    fn store(&mut self, addr: u64, offset: u64, op: StoreOp, v: Value) -> Result<(), Trap> {
        let (_, _, width) = op.info();
        let base = self.confine_checked(addr, offset, width)?;
        self.check_prot(base, width, true)?;
        self.write_le(base, width, store_bits(v));
        Ok(())
    }

    fn load_v128(&self, addr: u64, offset: u64) -> Result<Value, Trap> {
        let base = self.confine_checked(addr, offset, 16)?;
        self.check_prot(base, 16, false)?;
        let mut b = [0u8; 16];
        for (k, slot) in b.iter_mut().enumerate() {
            *slot = self.byte(base + k as u64);
        }
        Ok(Value::V128(b))
    }

    fn store_v128(&mut self, addr: u64, offset: u64, b: [u8; 16]) -> Result<(), Trap> {
        let base = self.confine_checked(addr, offset, 16)?;
        self.check_prot(base, 16, true)?;
        for (k, byte) in b.iter().enumerate() {
            self.set_byte(base + k as u64, *byte);
        }
        Ok(())
    }

    fn mem_copy(&mut self, dst: u64, src: u64, len: u64) -> Result<(), Trap> {
        if len == 0 {
            return Ok(());
        }
        let sbase = self.confine_span(src, len)?;
        let dbase = self.confine_span(dst, len)?;
        self.check_prot_span(sbase, len, false)?;
        self.check_prot_span(dbase, len, true)?;
        let buf: Vec<u8> = (0..len).map(|k| self.byte(sbase + k)).collect();
        for (k, b) in buf.into_iter().enumerate() {
            self.set_byte(dbase + k as u64, b);
        }
        Ok(())
    }

    fn mem_fill(&mut self, dst: u64, val: u8, len: u64) -> Result<(), Trap> {
        if len == 0 {
            return Ok(());
        }
        let base = self.confine_span(dst, len)?;
        self.check_prot_span(base, len, true)?;
        for k in 0..len {
            self.set_byte(base + k, val);
        }
        Ok(())
    }

    fn atomic_load(&self, addr: u64, offset: u64, ty: IntTy) -> Result<Value, Trap> {
        let width = atomic_width(ty);
        let base = self.confine_checked(addr, offset, width)?;
        self.check_align(base, width)?;
        self.check_prot(base, width, false)?;
        Ok(atomic_decode(ty, self.read_le(base, width)))
    }

    fn atomic_store(&mut self, addr: u64, offset: u64, ty: IntTy, v: Value) -> Result<(), Trap> {
        let width = atomic_width(ty);
        let base = self.confine_checked(addr, offset, width)?;
        self.check_align(base, width)?;
        self.check_prot(base, width, true)?;
        self.write_le(base, width, store_bits(v));
        Ok(())
    }

    fn atomic_rmw(
        &mut self,
        addr: u64,
        offset: u64,
        ty: IntTy,
        op: AtomicRmwOp,
        v: Value,
    ) -> Result<Value, Trap> {
        let width = atomic_width(ty);
        let base = self.confine_checked(addr, offset, width)?;
        self.check_align(base, width)?;
        self.check_prot(base, width, true)?;
        let old = self.read_le(base, width);
        let new = atomic_rmw_apply(ty, op, old, store_bits(v));
        self.write_le(base, width, new);
        Ok(atomic_decode(ty, old))
    }

    fn atomic_cmpxchg(
        &mut self,
        addr: u64,
        offset: u64,
        ty: IntTy,
        expected: Value,
        replacement: Value,
    ) -> Result<Value, Trap> {
        let width = atomic_width(ty);
        let base = self.confine_checked(addr, offset, width)?;
        self.check_align(base, width)?;
        self.check_prot(base, width, true)?;
        let old = self.read_le(base, width);
        let want = store_bits(expected) & width_mask(width);
        if old == want {
            self.write_le(base, width, store_bits(replacement));
        }
        Ok(atomic_decode(ty, old))
    }

    fn snapshot(&self, n: u64) -> Vec<u8> {
        let len = n.min(self.window.mapped()) as usize;
        let mut out = vec![0u8; len];
        for (&chunk_idx, chunk) in &self.chunks {
            let start = (chunk_idx * CHUNK_SIZE) as usize;
            if start >= len {
                continue;
            }
            let copy = (len - start).min(CHUNK_SIZE as usize);
            out[start..start + copy].copy_from_slice(&chunk[..copy]);
        }
        out
    }
}

/// SSA value storage for one active frame, preserving dominator ancestor values for block captures.
#[derive(Clone, Default)]
struct Vals {
    cur: Vec<Reg>,
    above: Vec<Reg>,
    chain: Vec<(usize, usize)>,
}

impl Vals {
    #[inline]
    fn push(&mut self, r: Reg) {
        self.cur.push(r);
    }

    #[inline]
    fn extend_from_slice(&mut self, rs: &[Reg]) {
        self.cur.extend_from_slice(rs);
    }

    fn clear_for_reuse(&mut self) {
        self.cur.clear();
        self.above.clear();
        self.chain.clear();
    }

    #[inline]
    fn enter(
        &mut self,
        from: usize,
        target: usize,
        to: &temen_ir::Block,
        args: &mut Vec<Reg>,
    ) -> Result<(), Trap> {
        let parent = to.parent as usize;
        if target == 0 || parent == from || !self.chain.is_empty() {
            self.climb(from, target, parent);
        }
        std::mem::swap(&mut self.cur, args);
        if to.captures.is_empty() {
            Ok(())
        } else {
            self.capture(&to.captures)
        }
    }

    #[inline(never)]
    fn climb(&mut self, from: usize, target: usize, parent: usize) {
        if target == 0 {
            self.above.clear();
            self.chain.clear();
        } else if parent == from {
            if from != 0 {
                self.chain.push((from, self.above.len()));
            }
            self.above.extend_from_slice(&self.cur);
        } else {
            while let Some(&(_, start)) = self.chain.last().filter(|&&(b, _)| b > parent) {
                self.above.truncate(start);
                self.chain.pop();
            }
        }
    }

    #[inline(never)]
    fn capture(&mut self, captures: &[(BlockIdx, ValIdx)]) -> Result<(), Trap> {
        for &(a, v) in captures {
            let x = self.ancestor(a as usize, v)?;
            self.cur.push(x);
        }
        Ok(())
    }

    fn ancestor(&self, a: usize, v: ValIdx) -> Result<Reg, Trap> {
        let at = match a {
            0 => None,
            _ => Some(
                self.chain
                    .binary_search_by_key(&a, |&(b, _)| b)
                    .map_err(|_| Trap::Malformed)?,
            ),
        };
        let start = at.map_or(0, |i| self.chain[i].1);
        let end = self
            .chain
            .get(at.map_or(0, |i| i + 1))
            .map_or(self.above.len(), |&(_, s)| s);
        get(self.above.get(start..end).ok_or(Trap::Malformed)?, v)
    }
}

impl std::ops::Deref for Vals {
    type Target = [Reg];
    #[inline]
    fn deref(&self) -> &[Reg] {
        &self.cur
    }
}

impl std::ops::DerefMut for Vals {
    #[inline]
    fn deref_mut(&mut self) -> &mut [Reg] {
        &mut self.cur
    }
}

impl From<Vec<Reg>> for Vals {
    fn from(cur: Vec<Reg>) -> Vals {
        Vals {
            cur,
            above: Vec::new(),
            chain: Vec::new(),
        }
    }
}

#[derive(Clone)]
struct SetJmpPoint {
    token: u64,
    block: usize,
    inst: usize,
    vals: Vals,
    result_idx: usize,
}

struct Frame {
    func: FuncIdx,
    block: usize,
    inst: usize,
    vals: Vals,
    setjmps: Vec<SetJmpPoint>,
}

impl Frame {
    fn new(func: FuncIdx, vals: Vals) -> Self {
        Self {
            func,
            block: 0,
            inst: 0,
            vals,
            setjmps: Vec::new(),
        }
    }
}

#[inline]
fn burn_fuel(fuel: &mut u64) -> Result<(), Trap> {
    if *fuel == 0 {
        return Err(Trap::OutOfFuel);
    }
    *fuel -= 1;
    Ok(())
}

#[inline]
fn get(vals: &[Reg], v: ValIdx) -> Result<Reg, Trap> {
    vals.get(v as usize).copied().ok_or(Trap::Malformed)
}

#[inline]
fn get_i32(vals: &[Reg], v: ValIdx) -> Result<i32, Trap> {
    Ok(get(vals, v)?.i32())
}

#[inline]
fn get_i64(vals: &[Reg], v: ValIdx) -> Result<i64, Trap> {
    Ok(get(vals, v)?.i64())
}

#[inline]
fn get_f32(vals: &[Reg], v: ValIdx) -> Result<f32, Trap> {
    Ok(get(vals, v)?.f32())
}

#[inline]
fn get_f64(vals: &[Reg], v: ValIdx) -> Result<f64, Trap> {
    Ok(get(vals, v)?.f64())
}

fn collect_into(out: &mut Vec<Reg>, vals: &[Reg], idxs: &[ValIdx]) -> Result<(), Trap> {
    out.clear();
    out.reserve(idxs.len());
    for &i in idxs {
        out.push(get(vals, i)?);
    }
    Ok(())
}

fn branch(
    f: &mut Frame,
    blocks: &[temen_ir::Block],
    target: usize,
    args: &[ValIdx],
    buf: &mut Vec<Reg>,
) -> Result<(), Trap> {
    collect_into(buf, &f.vals, args)?;
    let to = blocks.get(target).ok_or(Trap::Malformed)?;
    f.vals.enter(f.block, target, to, buf)?;
    f.block = target;
    f.inst = 0;
    Ok(())
}

fn callee_vals(spare: &mut Vec<Vals>, vals: &[Reg], args: &[ValIdx]) -> Result<Vals, Trap> {
    let mut callee = spare.pop().unwrap_or_default();
    callee.clear_for_reuse();
    collect_into(&mut callee.cur, vals, args)?;
    Ok(callee)
}

fn recycle(spare: &mut Vec<Vals>, mut v: Vals) {
    if spare.len() < 8 {
        v.clear_for_reuse();
        spare.push(v);
    }
}

fn call_sig(types: &[TypeEntry], ty: TypeId) -> Result<&FuncType, Trap> {
    match types.get(ty as usize) {
        Some(TypeEntry::Func(ft)) => Ok(ft),
        _ => Err(Trap::Malformed),
    }
}

fn dispatch_indirect(
    funcs: &[Func],
    table_mask: usize,
    idx: i32,
    sig: &FuncType,
) -> Result<FuncIdx, Trap> {
    let slot = (idx as u32 as usize) & table_mask;
    let f = funcs.get(slot).ok_or(Trap::IndirectCallType)?;
    if f.params == sig.params && f.results == sig.results {
        Ok(slot as FuncIdx)
    } else {
        Err(Trap::IndirectCallType)
    }
}

fn eval_module(
    m: &Module,
    entry: FuncIdx,
    args: &[Value],
    fuel: &mut u64,
    mem: &mut Option<OracleMem>,
) -> Result<Vec<Value>, Trap> {
    burn_fuel(fuel)?;
    let funcs = &m.funcs;
    let types = &m.types;
    let table_mask = funcs.len().max(1).next_power_of_two() - 1;
    let shadow_root_base = m
        .memory
        .and_then(|mc| mc.shadow)
        .map_or(0, |s| s.region_base(0)) as i64;

    let entry_vals: Vec<Reg> = args.iter().copied().map(Reg::from_value).collect();
    let mut frames: Vec<Frame> = vec![Frame::new(entry, entry_vals.into())];
    let mut spare: Vec<Vals> = Vec::new();
    let mut edge_buf: Vec<Reg> = Vec::new();
    let mut ret_buf: Vec<Reg> = Vec::new();
    let mut tls: i64 = 0;
    let mut next_setjmp_token: u64 = 1;

    'frames: loop {
        let top = frames.len() - 1;
        let func = funcs
            .get(frames[top].func as usize)
            .ok_or(Trap::Malformed)?;
        let block = func.blocks.get(frames[top].block).ok_or(Trap::Malformed)?;

        while frames[top].inst < block.insts.len() {
            let idx = frames[top].inst;
            frames[top].inst = idx + 1;
            let inst = &block.insts[idx];

            match inst {
                Inst::Call { func: callee, args } => {
                    burn_fuel(fuel)?;
                    if funcs.get(*callee as usize).is_none() {
                        return Err(Trap::Malformed);
                    }
                    let argv = callee_vals(&mut spare, &frames[top].vals, args)?;
                    if frames.len() > MAX_CALL_DEPTH {
                        return Err(Trap::StackOverflow);
                    }
                    frames.push(Frame::new(*callee, argv));
                    continue 'frames;
                }
                Inst::CallIndirect(c) => {
                    burn_fuel(fuel)?;
                    let sig = call_sig(types, c.ty)?;
                    let callee = dispatch_indirect(
                        funcs,
                        table_mask,
                        get_i32(&frames[top].vals, c.idx)?,
                        sig,
                    )?;
                    let argv = callee_vals(&mut spare, &frames[top].vals, &c.args)?;
                    if frames.len() > MAX_CALL_DEPTH {
                        return Err(Trap::StackOverflow);
                    }
                    frames.push(Frame::new(callee, argv));
                    continue 'frames;
                }
                Inst::VcpuTlsGet => {
                    frames[top].vals.push(Reg::from_i64(tls));
                }
                Inst::VcpuTlsSet { val } => {
                    tls = get_i64(&frames[top].vals, *val)?;
                }
                Inst::DurableShadowBase => {
                    frames[top].vals.push(Reg::from_i64(shadow_root_base));
                }
                Inst::SetJmp { buf } => {
                    let buf_addr = get_i64(&frames[top].vals, *buf)? as u64;
                    let token = next_setjmp_token;
                    next_setjmp_token = next_setjmp_token.wrapping_add(1);
                    mem.as_mut().ok_or(Trap::Malformed)?.store(
                        buf_addr,
                        0,
                        StoreOp::I64,
                        Value::I64(token as i64),
                    )?;
                    let result_idx = frames[top].vals.len();
                    let mut snap = frames[top].vals.clone();
                    snap.push(Reg::from_i32(0));
                    let point = SetJmpPoint {
                        token,
                        block: frames[top].block,
                        inst: frames[top].inst,
                        vals: snap,
                        result_idx,
                    };
                    frames[top].setjmps.push(point);
                    frames[top].vals.push(Reg::from_i32(0));
                }
                Inst::LongJmp { buf, val } => {
                    let buf_addr = get_i64(&frames[top].vals, *buf)? as u64;
                    let v = get_i32(&frames[top].vals, *val)?;
                    let resume = if v == 0 { 1 } else { v };
                    let token =
                        match mem
                            .as_ref()
                            .ok_or(Trap::Malformed)?
                            .load(buf_addr, 0, LoadOp::I64)?
                        {
                            Value::I64(t) => t as u64,
                            _ => return Err(Trap::Malformed),
                        };
                    let (at, point) = frames
                        .iter()
                        .enumerate()
                        .rev()
                        .find_map(|(k, f)| {
                            f.setjmps
                                .iter()
                                .find(|p| p.token == token)
                                .map(|p| (k, p.clone()))
                        })
                        .ok_or(Trap::Malformed)?;
                    frames.truncate(at + 1);
                    let f = &mut frames[at];
                    f.block = point.block;
                    f.inst = point.inst;
                    f.vals = point.vals;
                    f.vals[point.result_idx] = Reg::from_i32(resume);
                    continue 'frames;
                }
                Inst::MemoryNotify { addr, .. } => {
                    let a = get_i64(&frames[top].vals, *addr)? as u64;
                    let mm = mem.as_ref().ok_or(Trap::Malformed)?;
                    mm.confine_checked(a, 0, 1)?;
                    frames[top].vals.push(Reg::from_i32(0));
                }
                Inst::MemoryWait {
                    ty,
                    addr,
                    expected,
                    timeout,
                } => {
                    let width = atomic_width(*ty);
                    let a = get_i64(&frames[top].vals, *addr)? as u64;
                    let exp = get(&frames[top].vals, *expected)?.lo & width_mask(width);
                    let to_ns = get_i64(&frames[top].vals, *timeout)?;
                    let mm = mem.as_ref().ok_or(Trap::Malformed)?;
                    let base = mm.confine_checked(a, 0, width)?;
                    mm.check_align(base, width)?;
                    mm.check_prot(base, width, false)?;
                    let cur = mm.read_le(base, width);
                    if cur != exp {
                        frames[top].vals.push(Reg::from_i32(WAIT_NOT_EQUAL));
                    } else if to_ns >= 0 {
                        frames[top].vals.push(Reg::from_i32(WAIT_TIMED_OUT));
                    } else {
                        return Err(Trap::ThreadFault);
                    }
                }
                Inst::CapCall(_) | Inst::CapSelfTypeId { .. } | Inst::CapSelfCovers { .. } => {
                    return Err(Trap::CapFault);
                }
                Inst::ContNew { .. } | Inst::ContResume { .. } | Inst::Suspend { .. } => {
                    return Err(Trap::FiberFault);
                }
                Inst::ThreadSpawn { .. } | Inst::ThreadJoin { .. } => {
                    return Err(Trap::ThreadFault);
                }
                _ => {
                    if let Some(v) = eval_inst(inst, &frames[top].vals, mem)? {
                        frames[top].vals.push(v);
                    }
                }
            }
        }

        match &block.term {
            Terminator::Br { target, args } => {
                if (*target as usize) <= frames[top].block {
                    burn_fuel(fuel)?;
                }
                branch(
                    &mut frames[top],
                    &func.blocks,
                    *target as usize,
                    args,
                    &mut edge_buf,
                )?;
            }
            Terminator::BrIf {
                cond,
                then_blk,
                then_args,
                else_blk,
                else_args,
            } => {
                let (target, edge_args) = if get_i32(&frames[top].vals, *cond)? != 0 {
                    (*then_blk, then_args)
                } else {
                    (*else_blk, else_args)
                };
                if (target as usize) <= frames[top].block {
                    burn_fuel(fuel)?;
                }
                branch(
                    &mut frames[top],
                    &func.blocks,
                    target as usize,
                    edge_args,
                    &mut edge_buf,
                )?;
            }
            Terminator::BrTable {
                idx,
                targets,
                default,
            } => {
                let i = get_i32(&frames[top].vals, *idx)? as u32 as usize;
                let (target, edge_args) = targets.get(i).unwrap_or(default);
                if (*target as usize) <= frames[top].block {
                    burn_fuel(fuel)?;
                }
                branch(
                    &mut frames[top],
                    &func.blocks,
                    *target as usize,
                    edge_args,
                    &mut edge_buf,
                )?;
            }
            Terminator::Return(out) => {
                collect_into(&mut ret_buf, &frames[top].vals, out)?;
                let popped = frames.pop();
                if let Some(caller) = frames.last_mut() {
                    caller.vals.extend_from_slice(&ret_buf);
                    if let Some(p) = popped {
                        recycle(&mut spare, p.vals);
                    }
                } else {
                    let results = match popped.as_ref().and_then(|p| funcs.get(p.func as usize)) {
                        Some(f) => ret_buf
                            .iter()
                            .zip(&f.results)
                            .map(|(s, ty)| s.to_value(*ty))
                            .collect(),
                        None => ret_buf.iter().map(|s| s.to_value(ValType::I64)).collect(),
                    };
                    return Ok(results);
                }
            }
            Terminator::Unreachable => return Err(Trap::Unreachable),
            Terminator::ReturnCall { func: callee, args } => {
                burn_fuel(fuel)?;
                if funcs.get(*callee as usize).is_none() {
                    return Err(Trap::Malformed);
                }
                let argv = callee_vals(&mut spare, &frames[top].vals, args)?;
                let old = std::mem::replace(&mut frames[top], Frame::new(*callee, argv));
                recycle(&mut spare, old.vals);
            }
            Terminator::ReturnCallIndirect { ty, idx, args } => {
                burn_fuel(fuel)?;
                let sig = call_sig(types, *ty)?;
                let callee =
                    dispatch_indirect(funcs, table_mask, get_i32(&frames[top].vals, *idx)?, sig)?;
                let argv = callee_vals(&mut spare, &frames[top].vals, args)?;
                let old = std::mem::replace(&mut frames[top], Frame::new(callee, argv));
                recycle(&mut spare, old.vals);
            }
        }
    }
}

fn eval_inst(inst: &Inst, vals: &[Reg], mem: &mut Option<OracleMem>) -> Result<Option<Reg>, Trap> {
    let v = match inst {
        Inst::Store {
            op,
            addr,
            value,
            offset,
            ..
        } => {
            let m = mem.as_mut().ok_or(Trap::Malformed)?;
            let a = get_i64(vals, *addr)? as u64;
            m.store(a, *offset, *op, Value::I64(get(vals, *value)?.i64()))?;
            return Ok(None);
        }
        Inst::MemCopy { dst, src, len } | Inst::MemMove { dst, src, len } => {
            let m = mem.as_mut().ok_or(Trap::Malformed)?;
            let d = get_i64(vals, *dst)? as u64;
            let s = get_i64(vals, *src)? as u64;
            let n = get_i64(vals, *len)? as u64;
            m.mem_copy(d, s, n)?;
            return Ok(None);
        }
        Inst::MemFill { dst, val, len } => {
            let m = mem.as_mut().ok_or(Trap::Malformed)?;
            let d = get_i64(vals, *dst)? as u64;
            let v = get(vals, *val)?.i32() as u8;
            let n = get_i64(vals, *len)? as u64;
            m.mem_fill(d, v, n)?;
            return Ok(None);
        }
        Inst::AtomicStore {
            ty,
            addr,
            value,
            offset,
            ..
        } => {
            let m = mem.as_mut().ok_or(Trap::Malformed)?;
            let a = get_i64(vals, *addr)? as u64;
            m.atomic_store(a, *offset, *ty, Value::I64(get(vals, *value)?.i64()))?;
            return Ok(None);
        }
        Inst::V128Store {
            addr,
            value,
            offset,
            ..
        } => {
            let m = mem.as_mut().ok_or(Trap::Malformed)?;
            let a = get_i64(vals, *addr)? as u64;
            m.store_v128(a, *offset, get(vals, *value)?.v128())?;
            return Ok(None);
        }
        Inst::ConstI32(c) => Reg::from_i32(*c),
        Inst::ConstI64(c) => Reg::from_i64(*c),
        Inst::CallImport(_)
        | Inst::CallImportDyn(_)
        | Inst::CallSym(_)
        | Inst::DataSym(_)
        | Inst::DataSelf { .. }
        | Inst::DataTop
        | Inst::RefSym { .. }
        | Inst::ExportHandle { .. }
        | Inst::ImportAttach { .. }
        | Inst::CapSelfTypeId { .. }
        | Inst::CapSelfCovers { .. }
        | Inst::VcpuTlsGet
        | Inst::VcpuTlsSet { .. }
        | Inst::DurableShadowBase => return Err(Trap::Malformed),
        Inst::IntBin { ty, op, a, b } => match ty {
            IntTy::I32 => Reg::from_i32(bin32(*op, get_i32(vals, *a)?, get_i32(vals, *b)?)?),
            IntTy::I64 => Reg::from_i64(bin64(*op, get_i64(vals, *a)?, get_i64(vals, *b)?)?),
        },
        Inst::IntCmp { ty, op, a, b } => {
            let r = match ty {
                IntTy::I32 => cmp32(*op, get_i32(vals, *a)?, get_i32(vals, *b)?),
                IntTy::I64 => cmp64(*op, get_i64(vals, *a)?, get_i64(vals, *b)?),
            };
            Reg::from_i32(r as i32)
        }
        Inst::IntBinImm { ty, op, a, imm } => match ty {
            IntTy::I32 => Reg::from_i32(bin32(*op, get_i32(vals, *a)?, *imm as i32)?),
            IntTy::I64 => Reg::from_i64(bin64(*op, get_i64(vals, *a)?, *imm)?),
        },
        Inst::IntCmpImm { ty, op, a, imm } => {
            let r = match ty {
                IntTy::I32 => cmp32(*op, get_i32(vals, *a)?, *imm as i32),
                IntTy::I64 => cmp64(*op, get_i64(vals, *a)?, *imm),
            };
            Reg::from_i32(r as i32)
        }
        Inst::IntUn { ty, op, a } => match ty {
            IntTy::I32 => Reg::from_i32(intun32(*op, get_i32(vals, *a)?)),
            IntTy::I64 => Reg::from_i64(intun64(*op, get_i64(vals, *a)?)),
        },
        Inst::Eqz { ty, a } => {
            let r = match ty {
                IntTy::I32 => get_i32(vals, *a)? == 0,
                IntTy::I64 => get_i64(vals, *a)? == 0,
            };
            Reg::from_i32(r as i32)
        }
        Inst::Convert { op, a } => match op {
            ConvOp::ExtendI32S => Reg::from_i64(get_i32(vals, *a)? as i64),
            ConvOp::ExtendI32U => Reg::from_i64(get_i32(vals, *a)? as u32 as i64),
            ConvOp::WrapI64 => Reg::from_i32(get_i64(vals, *a)? as i32),
        },
        Inst::Select { cond, a, b } => {
            if get_i32(vals, *cond)? != 0 {
                get(vals, *a)?
            } else {
                get(vals, *b)?
            }
        }
        Inst::ConstF32(bits) => Reg::from_f32(f32::from_bits(*bits)),
        Inst::ConstF64(bits) => Reg::from_f64(f64::from_bits(*bits)),
        Inst::FBin { ty, op, a, b } => match ty {
            FloatTy::F32 => Reg::from_f32(fbin32(*op, get_f32(vals, *a)?, get_f32(vals, *b)?)),
            FloatTy::F64 => Reg::from_f64(fbin64(*op, get_f64(vals, *a)?, get_f64(vals, *b)?)),
        },
        Inst::FUn { ty, op, a } => match ty {
            FloatTy::F32 => Reg::from_f32(fun32(*op, get_f32(vals, *a)?)),
            FloatTy::F64 => Reg::from_f64(fun64(*op, get_f64(vals, *a)?)),
        },
        Inst::Fma { ty, a, b, c } => match ty {
            FloatTy::F32 => {
                let (x, y, z) = (get_f32(vals, *a)?, get_f32(vals, *b)?, get_f32(vals, *c)?);
                Reg::from_f32(libm::fmaf(x, y, z))
            }
            FloatTy::F64 => {
                let (x, y, z) = (get_f64(vals, *a)?, get_f64(vals, *b)?, get_f64(vals, *c)?);
                Reg::from_f64(libm::fma(x, y, z))
            }
        },
        Inst::FCmp { ty, op, a, b } => {
            let r = match ty {
                FloatTy::F32 => fcmp32(*op, get_f32(vals, *a)?, get_f32(vals, *b)?),
                FloatTy::F64 => fcmp64(*op, get_f64(vals, *a)?, get_f64(vals, *b)?),
            };
            Reg::from_i32(r as i32)
        }
        Inst::FToISat { op, a } => fto_i(*op, get(vals, *a)?),
        Inst::FToITrap { op, a } => trunc_trap(*op, get(vals, *a)?)?,
        Inst::IToFConv { op, a } => i_to_f(*op, get(vals, *a)?),
        Inst::Cast { op, a } => cast(*op, get(vals, *a)?),
        Inst::RefFunc { func } => Reg::from_i32(*func as i32),
        Inst::Load {
            op, addr, offset, ..
        } => {
            let m = mem.as_ref().ok_or(Trap::Malformed)?;
            let a = get_i64(vals, *addr)? as u64;
            Reg::from_value(m.load(a, *offset, *op)?)
        }
        Inst::AtomicLoad {
            ty, addr, offset, ..
        } => {
            let m = mem.as_ref().ok_or(Trap::Malformed)?;
            let a = get_i64(vals, *addr)? as u64;
            Reg::from_value(m.atomic_load(a, *offset, *ty)?)
        }
        Inst::AtomicRmw {
            ty,
            op,
            addr,
            value,
            offset,
            ..
        } => {
            let m = mem.as_mut().ok_or(Trap::Malformed)?;
            let a = get_i64(vals, *addr)? as u64;
            let v = Value::I64(get(vals, *value)?.i64());
            Reg::from_value(m.atomic_rmw(a, *offset, *ty, *op, v)?)
        }
        Inst::AtomicCmpxchg {
            ty,
            addr,
            expected,
            replacement,
            offset,
            ..
        } => {
            let m = mem.as_mut().ok_or(Trap::Malformed)?;
            let a = get_i64(vals, *addr)? as u64;
            let exp = Value::I64(get(vals, *expected)?.i64());
            let rep = Value::I64(get(vals, *replacement)?.i64());
            Reg::from_value(m.atomic_cmpxchg(a, *offset, *ty, exp, rep)?)
        }
        Inst::AtomicFence { order } => {
            use std::sync::atomic::{fence, Ordering as O};
            match order {
                temen_ir::Ordering::Relaxed => {}
                temen_ir::Ordering::Acquire => fence(O::Acquire),
                temen_ir::Ordering::Release => fence(O::Release),
                temen_ir::Ordering::AcqRel => fence(O::AcqRel),
                temen_ir::Ordering::SeqCst => fence(O::SeqCst),
            }
            return Ok(None);
        }
        Inst::ConstV128(b) => Reg::from_v128(*b),
        Inst::V128Load { addr, offset, .. } => {
            let m = mem.as_ref().ok_or(Trap::Malformed)?;
            let a = get_i64(vals, *addr)? as u64;
            Reg::from_value(m.load_v128(a, *offset)?)
        }
        Inst::Splat { shape, a } => Reg::from_v128(simd_splat(*shape, get(vals, *a)?.lo)),
        Inst::ExtractLane {
            shape,
            lane,
            signed,
            a,
        } => simd_extract(*shape, *lane, *signed, get(vals, *a)?.v128()),
        Inst::ReplaceLane { shape, lane, a, b } => Reg::from_v128(simd_replace(
            *shape,
            *lane,
            get(vals, *a)?.v128(),
            get(vals, *b)?.lo,
        )),
        Inst::VIntBin { shape, op, a, b } => Reg::from_v128(simd_vint_bin(
            *shape,
            *op,
            get(vals, *a)?.v128(),
            get(vals, *b)?.v128(),
        )),
        Inst::VIntCmp { shape, op, a, b } => Reg::from_v128(simd_vint_cmp(
            *shape,
            *op,
            get(vals, *a)?.v128(),
            get(vals, *b)?.v128(),
        )),
        Inst::VFloatCmp { shape, op, a, b } => Reg::from_v128(simd_vfloat_cmp(
            *shape,
            *op,
            get(vals, *a)?.v128(),
            get(vals, *b)?.v128(),
        )),
        Inst::VShift { shape, op, a, amt } => Reg::from_v128(simd_vshift(
            *shape,
            *op,
            get(vals, *a)?.v128(),
            get_i32(vals, *amt)? as u32,
        )),
        Inst::VIntUn { shape, op, a } => {
            Reg::from_v128(simd_vint_un(*shape, *op, get(vals, *a)?.v128()))
        }
        Inst::VSatBin { shape, op, a, b } => Reg::from_v128(simd_vsat_bin(
            *shape,
            *op,
            get(vals, *a)?.v128(),
            get(vals, *b)?.v128(),
        )),
        Inst::VWiden { shape, op, a } => {
            Reg::from_v128(simd_widen(*shape, *op, get(vals, *a)?.v128()))
        }
        Inst::VNarrow { shape, op, a, b } => Reg::from_v128(simd_narrow(
            *shape,
            *op,
            get(vals, *a)?.v128(),
            get(vals, *b)?.v128(),
        )),
        Inst::VConvert { op, a } => Reg::from_v128(simd_convert(*op, get(vals, *a)?.v128())),
        Inst::VPMinMax { shape, op, a, b } => Reg::from_v128(simd_pminmax(
            *shape,
            *op,
            get(vals, *a)?.v128(),
            get(vals, *b)?.v128(),
        )),
        Inst::VPopcnt { a } => {
            let v = get(vals, *a)?.v128();
            let mut o = [0u8; 16];
            for i in 0..16 {
                o[i] = v[i].count_ones() as u8;
            }
            Reg::from_v128(o)
        }
        Inst::VAvgr { shape, a, b } => Reg::from_v128(simd_avgr(
            *shape,
            get(vals, *a)?.v128(),
            get(vals, *b)?.v128(),
        )),
        Inst::VDot { a, b } => {
            Reg::from_v128(simd_dot(get(vals, *a)?.v128(), get(vals, *b)?.v128()))
        }
        Inst::VDotI8 { a, b } => {
            Reg::from_v128(simd_dot_i8(get(vals, *a)?.v128(), get(vals, *b)?.v128()))
        }
        Inst::VExtMul { shape, op, a, b } => Reg::from_v128(simd_extmul(
            *shape,
            *op,
            get(vals, *a)?.v128(),
            get(vals, *b)?.v128(),
        )),
        Inst::VExtAddPairwise { shape, signed, a } => {
            Reg::from_v128(simd_extadd_pairwise(*shape, *signed, get(vals, *a)?.v128()))
        }
        Inst::VQ15MulrSat { a, b } => {
            Reg::from_v128(simd_q15mulr(get(vals, *a)?.v128(), get(vals, *b)?.v128()))
        }
        Inst::VFma {
            shape,
            neg,
            a,
            b,
            c,
        } => Reg::from_v128(simd_fma(
            *shape,
            *neg,
            get(vals, *a)?.v128(),
            get(vals, *b)?.v128(),
            get(vals, *c)?.v128(),
        )),
        Inst::VAnyTrue { a } => {
            Reg::from_i32((get(vals, *a)?.v128().iter().any(|&b| b != 0)) as i32)
        }
        Inst::VAllTrue { shape, a } => Reg::from_i32(simd_all_true(*shape, get(vals, *a)?.v128())),
        Inst::VBitmask { shape, a } => Reg::from_i32(simd_bitmask(*shape, get(vals, *a)?.v128())),
        Inst::VFloatBin { shape, op, a, b } => Reg::from_v128(simd_vfloat_bin(
            *shape,
            *op,
            get(vals, *a)?.v128(),
            get(vals, *b)?.v128(),
        )),
        Inst::VFloatUn { shape, op, a } => {
            Reg::from_v128(simd_vfloat_un(*shape, *op, get(vals, *a)?.v128()))
        }
        Inst::VBitBin { op, a, b } => Reg::from_v128(simd_vbit_bin(
            *op,
            get(vals, *a)?.v128(),
            get(vals, *b)?.v128(),
        )),
        Inst::VNot { a } => {
            let x = get(vals, *a)?.v128();
            let mut o = [0u8; 16];
            for i in 0..16 {
                o[i] = !x[i];
            }
            Reg::from_v128(o)
        }
        Inst::Bitselect { a, b, mask } => Reg::from_v128(simd_bitselect(
            get(vals, *a)?.v128(),
            get(vals, *b)?.v128(),
            get(vals, *mask)?.v128(),
        )),
        Inst::Shuffle { lanes, a, b } => Reg::from_v128(simd_shuffle(
            lanes,
            get(vals, *a)?.v128(),
            get(vals, *b)?.v128(),
        )),
        Inst::Swizzle { a, b } => {
            Reg::from_v128(simd_swizzle(get(vals, *a)?.v128(), get(vals, *b)?.v128()))
        }
        Inst::Call { .. }
        | Inst::CallIndirect(_)
        | Inst::CapCall(_)
        | Inst::ContNew { .. }
        | Inst::ContResume { .. }
        | Inst::Suspend { .. }
        | Inst::SetJmp { .. }
        | Inst::LongJmp { .. }
        | Inst::ThreadSpawn { .. }
        | Inst::ThreadJoin { .. }
        | Inst::MemoryWait { .. }
        | Inst::MemoryNotify { .. } => return Ok(None),
    };
    Ok(Some(v))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(src: &str) -> Module {
        let m = temen_text::parse_module(src).expect("parse");
        temen_verify::verify_module(&m).expect("verify");
        m
    }

    #[test]
    fn every_trap_round_trips_through_its_code_and_nothing_else_decodes() {
        let all = [
            Trap::OutOfFuel,
            Trap::DivByZero,
            Trap::IntOverflow,
            Trap::MemoryFault,
            Trap::StackOverflow,
            Trap::IndirectCallType,
            Trap::Unreachable,
            Trap::BadConversion,
            Trap::CapFault,
            Trap::Exit(0),
            Trap::Exit(-2),
            Trap::Exit(i32::MAX),
            Trap::FiberFault,
            Trap::ThreadFault,
            Trap::Malformed,
        ];
        for t in all {
            assert_eq!(Trap::from_code(t.code()), Some(t), "{t:?}");
        }
        for bad in [0, 14, 1 | (1 << 32), -1] {
            assert_eq!(Trap::from_code(bad), None, "{bad:#x} is no trap's code");
        }
    }

    #[test]
    fn pure_loop_and_fuel_safepoints() {
        let m = parse(
            r#"
            func (i64) -> (i64) {
              block 0 (n: i64) {
                z = i64.const 0
                br 1(n, z)
              }
              block 1 (i: i64, acc: i64) {
                done = i64.eqz i
                br_if done 2(acc) 3(i, acc)
              }
              block 2 (res: i64) {
                return res
              }
              block 3 (i: i64, acc: i64) {
                one = i64.const 1
                ni = i64.sub i one
                nacc = i64.add acc i
                br 1(ni, nacc)
              }
            }
            "#,
        );
        // Entry = 1, 10 back-edges = 10 -> total 11 fuel units.
        let mut fuel = 11;
        assert_eq!(
            run(&m, 0, &[Value::I64(10)], &mut fuel),
            Ok(vec![Value::I64(55)])
        );
        assert_eq!(fuel, 0);

        let mut short = 10;
        assert_eq!(
            run(&m, 0, &[Value::I64(10)], &mut short),
            Err(Trap::OutOfFuel)
        );
    }

    #[test]
    fn null_guard_and_fault_address_reporting() {
        let m = parse(
            r#"
            memory 17
            func (i64) -> (i64) {
              block 0 (a: i64) {
                v = i64.load a offset=40
                return v
              }
            }
            func (i64) -> (i64) {
              block 0 (a: i64) {
                v = i64.atomic.load a
                return v
              }
            }
            "#,
        );
        let mut fuel = 1000;
        let (r, _) = run_capture(&m, 0, &[Value::I64(16)], &mut fuel, &[0u8; 64]);
        assert_eq!(r, Err(Trap::MemoryFault));
        assert_eq!(last_capture_fault_addr(), Some(56));

        // Misaligned atomic reports no fault address.
        let mut fuel = 1000;
        let (r, _) = run_capture(&m, 1, &[Value::I64(16385)], &mut fuel, &[0u8; 64]);
        assert_eq!(r, Err(Trap::MemoryFault));
        assert_eq!(last_capture_fault_addr(), None);

        // Above the guard succeeds and clears last_capture_fault_addr.
        let mut fuel = 1000;
        let (r, _) = run_capture(&m, 0, &[Value::I64(16384)], &mut fuel, &[0u8; 64]);
        assert_eq!(r, Ok(vec![Value::I64(0)]));
        assert_eq!(last_capture_fault_addr(), None);
    }

    #[test]
    fn fail_closed_on_host_and_concurrency_ops() {
        let cap_mod = parse(
            r#"
            func (i32) -> (i64) {
              block 0 (h: i32) {
                r = call.cap 1 0 () -> (i64) h ()
                return r
              }
            }
            "#,
        );
        let mut fuel = 100;
        assert_eq!(
            run(&cap_mod, 0, &[Value::I32(0)], &mut fuel),
            Err(Trap::CapFault)
        );

        let fiber_mod = parse(
            r#"
            func () -> (i64) {
              block 0 () {
                z = i64.const 0
                r = suspend z
                return r
              }
            }
            "#,
        );
        let mut fuel = 100;
        assert_eq!(run(&fiber_mod, 0, &[], &mut fuel), Err(Trap::FiberFault));
    }
}
