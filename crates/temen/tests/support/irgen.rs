//! Structured generator of **verifier-valid** IR modules, shared by the stable-CI
//! differential test (`jit_fuzz.rs`) and the libFuzzer `diff` target. It builds
//! well-typed, defined-before-use, **terminating** modules *by construction*:
//!
//! - operands are drawn from a typed value pool (block params + earlier results), with a
//!   fresh constant synthesized when no value of the needed type exists — so every op is
//!   type-correct and references only already-defined values;
//! - block-branch / return arguments are generated to match the target's exact param
//!   types;
//! - the call graph uses **forward-only calls** (a DAG), and most functions use forward-only
//!   CFG edges; the exception is [`gen_loop_func`], which emits one **counted loop** whose
//!   `i32` counter strictly increments to a small bound — so every generated module still
//!   **halts by construction** (a bounded number of iterations, no JIT fuel needed).
//!   `call.dyn` likewise only ever dispatches *forward* (or type-mismatch-traps).
//!
//! Therefore any interpreter-vs-JIT divergence on a generated module is a real backend
//! bug, not malformed input. Constant values are biased toward boundary cases (0, ±1,
//! INT_MIN/MAX, NaN, ±inf) so div-by-zero, overflow, and bad-conversion traps are hit.

#![allow(dead_code)] // each includer (test / fuzz target) uses a subset

use temen_ir::*;

/// Entropy source: consume the libFuzzer input first (for coverage-guided exploration),
/// then fall back to a deterministic xorshift PRNG (so the stable test is reproducible
/// from a seed with no input bytes).
pub struct Gen {
    data: Vec<u8>,
    pos: usize,
    rng: u64,
    /// Whether to synthesize `call.cap`s (arms 18/19). The Cranelift differential grants a Memory
    /// capability and exercises the success/CapFault paths, so it leaves this `true`; the **wasm-JIT**
    /// differential disables it ([`Gen::without_caps`]) because that tier refuses `call.cap`/page-op
    /// modules (`Unsupported`), and a shared generator that peppered them everywhere would make almost
    /// every memory module unemittable — starving the escape-oracle. Off ⇒ arms 18/19 re-roll.
    emit_caps: bool,
    /// #922: the current module's interned type section, built as call sites are generated
    /// (`intern_sig`). Reset at the top of [`gen_module`]; drained into `Module::types`.
    cur_types: Vec<TypeEntry>,
}

impl Gen {
    /// Intern `ft` into the current module's type section (#922), returning its index. Idempotent,
    /// so id-equality coincides with structural equality — what a call variant's type index needs.
    fn intern_sig(&mut self, ft: FuncType) -> u32 {
        if let Some(i) = self
            .cur_types
            .iter()
            .position(|e| matches!(e, TypeEntry::Func(f) if *f == ft))
        {
            return i as u32;
        }
        self.cur_types.push(TypeEntry::Func(ft));
        (self.cur_types.len() - 1) as u32
    }
}

impl Gen {
    pub fn from_bytes(data: &[u8]) -> Gen {
        let mut seed = 0x9e3779b97f4a7c15u64 ^ (data.len() as u64).wrapping_mul(0x100000001b3);
        for &b in data.iter().take(16) {
            seed = seed.wrapping_mul(31).wrapping_add(b as u64);
        }
        Gen {
            data: data.to_vec(),
            pos: 0,
            rng: seed | 1,
            emit_caps: true,
            cur_types: Vec::new(),
        }
    }
    pub fn from_seed(seed: u64) -> Gen {
        Gen {
            data: Vec::new(),
            pos: 0,
            rng: seed | 1,
            emit_caps: true,
            cur_types: Vec::new(),
        }
    }
    /// Suppress `call.cap` generation (for the wasm-JIT differential — see the field's note).
    pub fn without_caps(mut self) -> Gen {
        self.emit_caps = false;
        self
    }
    fn raw(&mut self) -> u64 {
        let mut x = self.rng;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.rng = x;
        x.wrapping_mul(0x2545F4914F6CDD1D)
    }
    fn byte(&mut self) -> u8 {
        if self.pos < self.data.len() {
            let b = self.data[self.pos];
            self.pos += 1;
            b
        } else {
            (self.raw() & 0xff) as u8
        }
    }
    fn u32v(&mut self) -> u32 {
        let mut v = 0u32;
        for _ in 0..4 {
            v = (v << 8) | self.byte() as u32;
        }
        v
    }
    fn u64v(&mut self) -> u64 {
        ((self.u32v() as u64) << 32) | self.u32v() as u64
    }
    /// A value in `0..n` (0 if `n == 0`).
    fn below(&mut self, n: u32) -> u32 {
        if n == 0 {
            0
        } else {
            self.u32v() % n
        }
    }
    pub fn boolean(&mut self) -> bool {
        self.byte() & 1 == 1
    }

    fn valtype(&mut self) -> ValType {
        match self.below(4) {
            0 => ValType::I32,
            1 => ValType::I64,
            2 => ValType::F32,
            _ => ValType::F64,
        }
    }
    fn inttype(&mut self) -> IntTy {
        if self.boolean() {
            IntTy::I64
        } else {
            IntTy::I32
        }
    }
    fn floattype(&mut self) -> FloatTy {
        if self.boolean() {
            FloatTy::F64
        } else {
            FloatTy::F32
        }
    }
    /// Any of the six §17 lane shapes.
    fn vshape(&mut self) -> VShape {
        VShape::ALL[self.below(6) as usize]
    }
    /// An integer lane shape (`i8x16`/`i16x8`/`i32x4`/`i64x2`).
    fn vshape_int(&mut self) -> VShape {
        [VShape::I8x16, VShape::I16x8, VShape::I32x4, VShape::I64x2][self.below(4) as usize]
    }
    /// Pick one of the given memory orderings (§12). Callers pass only the orderings valid for the
    /// op, so the generated module always verifies.
    fn order_from(&mut self, opts: &[Ordering]) -> Ordering {
        opts[self.below(opts.len() as u32) as usize]
    }
    fn i32c(&mut self) -> i32 {
        match self.below(8) {
            0 => 0,
            1 => 1,
            2 => -1,
            3 => i32::MIN,
            4 => i32::MAX,
            _ => self.u32v() as i32,
        }
    }
    fn i64c(&mut self) -> i64 {
        match self.below(8) {
            0 => 0,
            1 => 1,
            2 => -1,
            3 => i64::MIN,
            4 => i64::MAX,
            _ => self.u64v() as i64,
        }
    }
    fn f32bits(&mut self) -> u32 {
        match self.below(8) {
            0 => 0,
            1 => 0x3f80_0000, // 1.0
            2 => 0xbf80_0000, // -1.0
            3 => 0x7fc0_0000, // NaN
            4 => 0x7f80_0000, // +inf
            5 => 0xff80_0000, // -inf
            _ => self.u32v(),
        }
    }
    fn f64bits(&mut self) -> u64 {
        match self.below(8) {
            0 => 0,
            1 => 0x3ff0_0000_0000_0000, // 1.0
            2 => 0xbff0_0000_0000_0000, // -1.0
            3 => 0x7ff8_0000_0000_0000, // NaN
            4 => 0x7ff0_0000_0000_0000, // +inf
            5 => 0xfff0_0000_0000_0000, // -inf
            _ => self.u64v(),
        }
    }
    /// 16 random bytes for a `v128.const` (§17). Built from two `u64v` draws so the lane
    /// patterns are varied across the whole vector.
    fn v128bytes(&mut self) -> [u8; 16] {
        let mut b = [0u8; 16];
        b[..8].copy_from_slice(&self.u64v().to_le_bytes());
        b[8..].copy_from_slice(&self.u64v().to_le_bytes());
        b
    }
}

/// Per-block builder: the typed value pool, the instruction list, and the next SSA index.
struct BB<'g> {
    g: &'g mut Gen,
    insts: Vec<Inst>,
    pool: Vec<(ValIdx, ValType)>,
    nv: u32,
}

impl<'g> BB<'g> {
    fn new(g: &'g mut Gen, params: &[ValType]) -> BB<'g> {
        BB {
            pool: params
                .iter()
                .enumerate()
                .map(|(i, &t)| (i as u32, t))
                .collect(),
            nv: params.len() as u32,
            insts: Vec::new(),
            g,
        }
    }
    fn push(&mut self, inst: Inst, ty: ValType) -> ValIdx {
        let idx = self.nv;
        self.nv += 1;
        self.insts.push(inst);
        self.pool.push((idx, ty));
        idx
    }
    fn push0(&mut self, inst: Inst) {
        self.insts.push(inst);
    }
    fn push_multi(&mut self, inst: Inst, results: &[ValType]) {
        self.insts.push(inst);
        for &t in results {
            let idx = self.nv;
            self.nv += 1;
            self.pool.push((idx, t));
        }
    }
    /// A value of type `ty`: a random one from the pool, or a fresh constant.
    fn want(&mut self, ty: ValType) -> ValIdx {
        let cands: Vec<u32> = self
            .pool
            .iter()
            .filter(|(_, t)| *t == ty)
            .map(|(i, _)| *i)
            .collect();
        if !cands.is_empty() {
            return cands[self.g.below(cands.len() as u32) as usize];
        }
        let inst = match ty {
            ValType::I32 => Inst::ConstI32(self.g.i32c()),
            ValType::I64 => Inst::ConstI64(self.g.i64c()),
            ValType::F32 => Inst::ConstF32(self.g.f32bits()),
            ValType::F64 => Inst::ConstF64(self.g.f64bits()),
            ValType::V128 => Inst::ConstV128(self.g.v128bytes()),
            // The generator never produces `ref`-typed values (it's an temen GC reservation, not in
            // `valtype()`); there is no const-ref instruction to synthesize one.
            ValType::Ref | ValType::Cap => {
                unreachable!("irgen does not generate ref/cap-typed values")
            }
        };
        self.push(inst, ty)
    }
    fn edge_args(&mut self, params: &[ValType]) -> Vec<ValIdx> {
        params.iter().map(|&t| self.want(t)).collect()
    }
    fn pick_fwd(&mut self, bi: usize, nblocks: usize) -> usize {
        bi + 1 + self.g.below((nblocks - bi - 1) as u32) as usize
    }
}

const CONVS: [ConvOp; 3] = [ConvOp::ExtendI32S, ConvOp::ExtendI32U, ConvOp::WrapI64];

/// An immediate of type `ty` ([`Inst::IntBinImm`]): one of the boundary constants, an `i32` one
/// sign-extended as the IR holds it.
fn gen_imm(bb: &mut BB, ty: IntTy) -> i64 {
    match ty {
        IntTy::I32 => i64::from(bb.g.i32c()),
        IntTy::I64 => bb.g.i64c(),
    }
}

/// Append one random instruction to `bb`, valid in this context.
fn gen_inst(bb: &mut BB, fi: usize, sigs: &[(Vec<ValType>, Vec<ValType>)], has_mem: bool) {
    let nfuncs = sigs.len();
    let can_call = fi + 1 < nfuncs;
    loop {
        match bb.g.below(29) {
            0 => {
                let ty = bb.g.inttype();
                let op = BinOp::from_index(bb.g.below(15) as u8).unwrap();
                let a = bb.want(ty.val());
                let b = bb.want(ty.val());
                bb.push(Inst::IntBin { ty, op, a, b }, ty.val());
            }
            1 => {
                let ty = bb.g.inttype();
                let op = CmpOp::from_index(bb.g.below(10) as u8).unwrap();
                let a = bb.want(ty.val());
                let b = bb.want(ty.val());
                bb.push(Inst::IntCmp { ty, op, a, b }, ValType::I32);
            }
            2 => {
                let ty = bb.g.inttype();
                let op = IntUnOp::from_index(bb.g.below(6) as u8).unwrap();
                let a = bb.want(ty.val());
                bb.push(Inst::IntUn { ty, op, a }, ty.val());
            }
            3 => {
                let ty = bb.g.inttype();
                let a = bb.want(ty.val());
                bb.push(
                    Inst::IntCmpImm {
                        ty,
                        op: CmpOp::Eq,
                        a,
                        imm: 0,
                    },
                    ValType::I32,
                );
            }
            4 => {
                let op = CONVS[bb.g.below(3) as usize];
                let (_, from, to) = op.sig();
                let a = bb.want(from);
                bb.push(Inst::Convert { op, a }, to);
            }
            5 => {
                let ty = bb.g.valtype();
                let cond = bb.want(ValType::I32);
                let a = bb.want(ty);
                let b = bb.want(ty);
                bb.push(Inst::Select { cond, a, b }, ty);
            }
            6 => {
                let ty = bb.g.floattype();
                let op = FBinOp::from_index(bb.g.below(7) as u8).unwrap();
                let a = bb.want(ty.val());
                let b = bb.want(ty.val());
                bb.push(Inst::FBin { ty, op, a, b }, ty.val());
            }
            7 => {
                let ty = bb.g.floattype();
                let op = FUnOp::from_index(bb.g.below(7) as u8).unwrap();
                let a = bb.want(ty.val());
                bb.push(Inst::FUn { ty, op, a }, ty.val());
            }
            8 => {
                let ty = bb.g.floattype();
                let op = FCmpOp::from_index(bb.g.below(6) as u8).unwrap();
                let a = bb.want(ty.val());
                let b = bb.want(ty.val());
                bb.push(Inst::FCmp { ty, op, a, b }, ValType::I32);
            }
            9 => {
                let op = FToI::from_index(bb.g.below(8) as u8).unwrap();
                let (from, to, _) = op.parts();
                let a = bb.want(from.val());
                if bb.g.boolean() {
                    bb.push(Inst::FToISat { op, a }, to.val());
                } else {
                    bb.push(Inst::FToITrap { op, a }, to.val());
                }
            }
            10 => {
                let op = IToF::from_index(bb.g.below(8) as u8).unwrap();
                let (from, to, _) = op.parts();
                let a = bb.want(from.val());
                bb.push(Inst::IToFConv { op, a }, to.val());
            }
            11 => {
                let op = CastOp::ALL[bb.g.below(6) as usize];
                let (_, from, to) = op.sig();
                let a = bb.want(from);
                bb.push(Inst::Cast { op, a }, to);
            }
            // 12/13 were PtrAdd/PtrCast (retired in the wire rev #900); those draws now re-roll
            // via the `_ => continue` arm below.
            14 if has_mem => {
                let op = LoadOp::from_index(bb.g.below(14) as u8).unwrap();
                let (_, rty, _, _) = op.info();
                let addr = bb.want(ValType::I64);
                let offset = bb.g.below(256) as u64;
                bb.push(Inst::Load { op, addr, offset }, rty);
            }
            15 if has_mem => {
                let op = StoreOp::from_index(bb.g.below(9) as u8).unwrap();
                let (_, vty, _) = op.info();
                let addr = bb.want(ValType::I64);
                let value = bb.want(vty);
                let offset = bb.g.below(256) as u64;
                bb.push0(Inst::Store {
                    op,
                    addr,
                    value,
                    offset,
                });
            }
            16 if can_call => {
                let j = fi + 1 + bb.g.below((nfuncs - fi - 1) as u32) as usize;
                let (cp, cr) = (sigs[j].0.clone(), sigs[j].1.clone());
                let args: Vec<ValIdx> = cp.iter().map(|&t| bb.want(t)).collect();
                bb.push_multi(
                    Inst::Call {
                        func: j as u32,
                        args: args.into(),
                    },
                    &cr,
                );
            }
            17 => {
                // call.dyn — two terminating flavors:
                if can_call && bb.g.boolean() {
                    // (a) success: a const index into a *forward* function with its exact
                    // signature ⇒ the type check passes and a forward (DAG) call runs.
                    let j = fi + 1 + bb.g.below((nfuncs - fi - 1) as u32) as usize;
                    let ty = FuncType {
                        params: sigs[j].0.clone(),
                        results: sigs[j].1.clone(),
                    };
                    let idx = bb.push(Inst::ConstI32(j as i32), ValType::I32);
                    let args: Vec<ValIdx> = ty.params.iter().map(|&t| bb.want(t)).collect();
                    let results = ty.results.clone();
                    let ty = bb.g.intern_sig(ty); // #922: interned type index
                    bb.push_multi(
                        Inst::CallIndirect(Box::new(temen_ir::CallIndirect {
                            ty,
                            idx,
                            args: args.into(),
                        })),
                        &results,
                    );
                } else {
                    // (b) inert: a 4-param signature no generated function has (they take
                    // ≤ 3), so *any* index type-mismatches ⇒ a guaranteed IndirectCallType
                    // trap, never a dispatch — exercising I2 ("a forged index is inert")
                    // with an arbitrary index and no risk of non-termination.
                    let ty = FuncType {
                        params: vec![ValType::I32; 4],
                        results: vec![],
                    };
                    let idx = bb.want(ValType::I32);
                    let args: Vec<ValIdx> = (0..4).map(|_| bb.want(ValType::I32)).collect();
                    let ty = bb.g.intern_sig(ty); // #922: interned type index
                    bb.push0(Inst::CallIndirect(Box::new(temen_ir::CallIndirect {
                        ty,
                        idx,
                        args: args.into(),
                    })));
                }
            }
            18 if bb.g.emit_caps => {
                // call.cap with an *ungranted* handle. The fuzzer grants no capabilities, so
                // the handle resolves to nothing in the host-owned table and the call is
                // **inert** — it traps `CapFault` on both backends (interp: empty `Host`; JIT:
                // `empty_cap_thunk`), so they agree under the both-trap rule. This is the I2
                // check for capabilities (§3c: "a forged handle is inert — never host memory or
                // arbitrary code") and the first *generative* exercise of the JIT's call.cap
                // lowering (handle marshalling + thunk ABI + trap plumbing). The signature is
                // int-typed so the (dead, post-trap) result values keep the pool float-free.
                // NB: only the fault path is covered — the *success* path needs a deterministic
                // mock powerbox granted identically to both backends (future work, see HANDOFF).
                let params: Vec<ValType> =
                    (0..bb.g.below(4)).map(|_| bb.g.inttype().val()).collect();
                let results: Vec<ValType> =
                    (0..bb.g.below(3)).map(|_| bb.g.inttype().val()).collect();
                let handle = bb.want(ValType::I32);
                let args: Vec<ValIdx> = params.iter().map(|&t| bb.want(t)).collect();
                let (type_id, op) = (bb.g.below(256), bb.g.below(256));
                let sig = bb.g.intern_sig(FuncType {
                    params,
                    results: results.clone(),
                }); // #922: interned type index
                bb.push_multi(
                    Inst::CapCall(Box::new(temen_ir::CapCall {
                        type_id,
                        op,
                        sig,
                        handle,
                        args: args.into(),
                    })),
                    &results,
                );
            }
            19 if has_mem && bb.g.emit_caps => {
                // A *valid* Memory `call.cap` (§3e) on the granted handle: `map`/`unmap`/`protect`
                // one whole page, page-aligned, so it takes the **success** path on both backends
                // (interp page-map + JIT real `mprotect`/`VirtualProtect`) — exercising call.cap
                // result marshalling and the cap's window effects interleaved with the generated CFG,
                // under the escape-oracle. The page index spans **0..47** (up to 192 KiB): in the
                // fully-mapped pass only 0..15 are in-range (the 64 KiB prefix; 16.. ⇒ EINVAL on both),
                // while in the sparse pass 16..47 **grow into the reserved tail** — the §1a growth
                // path, now byte-compared because the `_with_host` snapshot covers the low 256 KiB
                // (`SNAP_CAP`), tail included. A later access to a grown/`unmap`ed/`protect`ed page
                // then faults or reads identically on both.
                let handle = bb.push(Inst::ConstI32(MEMORY_HANDLE), ValType::I32);
                let page = bb.g.below(48);
                let off = bb.push(Inst::ConstI64((page * 4096) as i64), ValType::I64);
                let len = bb.push(Inst::ConstI64(4096), ValType::I64);
                let results = vec![ValType::I64];
                let op = bb.g.below(4); // 0 = map, 1 = unmap, 2 = protect, 3 = page_size
                if op == 3 {
                    // page_size() -> i64: a pure query — no args, no window effect — so both
                    // backends report the same host page and it always agrees. Exercises the
                    // 0-arg / 1-result call.cap marshalling for the whole-window AddressSpace cap.
                    let sig = bb.g.intern_sig(FuncType {
                        params: vec![],
                        results: results.clone(),
                    }); // #922: interned type index
                    bb.push_multi(
                        Inst::CapCall(Box::new(temen_ir::CapCall {
                            type_id: 5,
                            op,
                            sig,
                            handle,
                            args: vec![].into(),
                        })),
                        &results,
                    );
                } else if op == 1 {
                    let sig = bb.g.intern_sig(FuncType {
                        params: vec![ValType::I64, ValType::I64],
                        results: results.clone(),
                    }); // #922: interned type index
                    bb.push_multi(
                        Inst::CapCall(Box::new(temen_ir::CapCall {
                            type_id: 5,
                            op,
                            sig,
                            handle,
                            args: vec![off, len].into(),
                        })),
                        &results,
                    );
                } else {
                    // map / protect take a prot arg; READ-only (1) or READ|WRITE (3).
                    let prot_val = if bb.g.boolean() { 3 } else { 1 };
                    let prot = bb.push(Inst::ConstI32(prot_val), ValType::I32);
                    let sig = bb.g.intern_sig(FuncType {
                        params: vec![ValType::I64, ValType::I64, ValType::I32],
                        results: results.clone(),
                    }); // #922: interned type index
                    bb.push_multi(
                        Inst::CapCall(Box::new(temen_ir::CapCall {
                            type_id: 5,
                            op,
                            sig,
                            handle,
                            args: vec![off, len, prot].into(),
                        })),
                        &results,
                    );
                }
            }
            // §12 atomics — naturally-aligned (else they would just trap; aligning exercises the
            // real atomic path, and in the sparse pass an in-tail aligned address still trap-agrees).
            20 if has_mem => {
                let ty = bb.g.inttype();
                let order =
                    bb.g.order_from(&[Ordering::Relaxed, Ordering::Acquire, Ordering::SeqCst]);
                let addr = atomic_addr(bb, ty);
                let offset = aligned_offset(bb, ty);
                bb.push(
                    Inst::AtomicLoad {
                        ty,
                        order,
                        addr,
                        offset,
                    },
                    ty.val(),
                );
            }
            21 if has_mem => {
                let ty = bb.g.inttype();
                let order =
                    bb.g.order_from(&[Ordering::Relaxed, Ordering::Release, Ordering::SeqCst]);
                let addr = atomic_addr(bb, ty);
                let value = bb.want(ty.val());
                let offset = aligned_offset(bb, ty);
                bb.push0(Inst::AtomicStore {
                    ty,
                    order,
                    addr,
                    value,
                    offset,
                });
            }
            22 if has_mem => {
                let ty = bb.g.inttype();
                let order = bb.g.order_from(&Ordering::ALL);
                let addr = atomic_addr(bb, ty);
                let offset = aligned_offset(bb, ty);
                if bb.g.boolean() {
                    let op = AtomicRmwOp::from_index(bb.g.below(6) as u8).unwrap();
                    let value = bb.want(ty.val());
                    bb.push(
                        Inst::AtomicRmw {
                            ty,
                            op,
                            order,
                            addr,
                            value,
                            offset,
                        },
                        ty.val(),
                    );
                } else {
                    let expected = bb.want(ty.val());
                    let replacement = bb.want(ty.val());
                    bb.push(
                        Inst::AtomicCmpxchg {
                            ty,
                            order,
                            addr,
                            expected,
                            replacement,
                            offset,
                        },
                        ty.val(),
                    );
                }
            }
            23 => {
                // A standalone fence needs no memory. (Both backends emit a seq-cst barrier.)
                let order = bb.g.order_from(&Ordering::ALL);
                bb.push0(Inst::AtomicFence { order });
            }
            24 => {
                // `ref.func k` — a funcref (an i32 function index, §3c) for *any* function. Both
                // backends lower it to the same constant (`iconst.i32 k`), so it pins RefFunc on the
                // JIT, which once had a lowering gap that surfaced only via the C tests, not this
                // fuzzer (HANDOFF §2). The result flows as a plain i32 value; `call.dyn` mints
                // its **own** forward `ConstI32` index (arm 17) and never reads the pool, so a
                // RefFunc value can't become a backward call target — the halting-by-construction
                // forward-only call DAG is untouched.
                let k = bb.g.below(nfuncs as u32);
                bb.push(Inst::RefFunc { func: k as FuncIdx }, ValType::I32);
            }
            // §17 SIMD (D58): every v128 op, so they ride the interp↔JIT differential. Vector
            // arithmetic is register-only (no escape surface); a v128.load/store is the 16-byte
            // bounds-checked access exercising `temen-mask`'s wider width under the oracle.
            25 => gen_simd(bb, has_mem),
            26 if has_mem => {
                // Bulk memory (`mem.copy`/`mem.fill`, D62/#3491): `mem.copy` is overlap-safe
                // (`memmove` semantics), so arbitrary pool `dst`/`src` values are always valid.
                let dst = bb.want(ValType::I64);
                let n = bb.g.below(1024) as i64;
                let len = bb.push(Inst::ConstI64(n), ValType::I64);
                if bb.g.below(2) == 0 {
                    let src = bb.want(ValType::I64);
                    bb.push0(Inst::MemCopy { dst, src, len });
                } else {
                    let val = bb.want(ValType::I32);
                    bb.push0(Inst::MemFill { dst, val, len });
                }
            }
            // The immediate forms (#2585), over the generator's boundary constants: `a op imm`
            // for every op, a division by a 0 or -1 immediate included.
            27 => {
                let ty = bb.g.inttype();
                let op = BinOp::from_index(bb.g.below(15) as u8).unwrap();
                let a = bb.want(ty.val());
                let imm = gen_imm(bb, ty);
                bb.push(Inst::IntBinImm { ty, op, a, imm }, ty.val());
            }
            28 => {
                let ty = bb.g.inttype();
                let op = CmpOp::from_index(bb.g.below(10) as u8).unwrap();
                let a = bb.want(ty.val());
                let imm = gen_imm(bb, ty);
                bb.push(Inst::IntCmpImm { ty, op, a, imm }, ValType::I32);
            }
            _ => continue, // a mem/call kind that isn't available here — re-roll
        }
        break;
    }
}

/// Append one random §17 SIMD instruction (D58). Operands are drawn from the pool via `want`,
/// which materializes a `v128.const`/scalar const when none exists, so the result always verifies.
///
/// **Deliberately excluded: the *computed*-float ops `VBinOp::Float`/`VUnOp::Float`.** They can
/// synthesize a NaN whose payload isn't pinned across backends; read back through an integer
/// `extract_lane` that payload would leak into an *exactly*-compared scalar result (the value
/// oracle is NaN-insensitive only for float-typed results). Splat/extract/replace of an *input*
/// float just move identical bits, so they stay. Float-lane arithmetic is differential-tested under
/// NaN control in `simd.rs`, matching the §17/D58 "value differential is NaN-insensitive per lane"
/// note.
fn gen_simd(bb: &mut BB, has_mem: bool) {
    match bb.g.below(14) {
        0 => {
            let bytes = bb.g.v128bytes();
            bb.push(Inst::ConstV128(bytes), ValType::V128);
        }
        1 => {
            let shape = bb.g.vshape();
            let a = bb.want(shape.lane_val());
            bb.push(Inst::Splat { shape, a }, ValType::V128);
        }
        2 => {
            let shape = bb.g.vshape();
            let lane = bb.g.below(shape.lanes() as u32) as u8;
            let signed = bb.g.boolean();
            let a = bb.want(ValType::V128);
            bb.push(
                Inst::ExtractLane {
                    shape,
                    lane,
                    signed,
                    a,
                },
                shape.lane_val(),
            );
        }
        3 => {
            let shape = bb.g.vshape();
            let lane = bb.g.below(shape.lanes() as u32) as u8;
            let a = bb.want(ValType::V128);
            let b = bb.want(shape.lane_val());
            bb.push(Inst::ReplaceLane { shape, lane, a, b }, ValType::V128);
        }
        4 => {
            // Lane-wise integer add/sub/mul/min/max — every (shape, op) is Cranelift-lowered now
            // (`i8x16.mul` via widen→multiply→pack; `i64x2` min/max via compare+bitselect), so the
            // full VIntBinOp set rides the differential.
            let shape = bb.g.vshape_int();
            let op = VIntBinOp::ALL[bb.g.below(7) as usize];
            let a = bb.want(ValType::V128);
            let b = bb.want(ValType::V128);
            bb.push(
                Inst::VBin {
                    op: VBinOp::Int(shape, op),
                    a,
                    b,
                },
                ValType::V128,
            );
        }
        5 => {
            let op = VBitBinOp::ALL[bb.g.below(4) as usize];
            let a = bb.want(ValType::V128);
            let b = bb.want(ValType::V128);
            bb.push(
                Inst::VBin {
                    op: VBinOp::Bit(op),
                    a,
                    b,
                },
                ValType::V128,
            );
        }
        6 => {
            let a = bb.want(ValType::V128);
            bb.push(Inst::VUn { op: VUnOp::Not, a }, ValType::V128);
        }
        7 => {
            let a = bb.want(ValType::V128);
            let b = bb.want(ValType::V128);
            let c = bb.want(ValType::V128);
            bb.push(
                Inst::VTernary {
                    op: VTernaryOp::Bitselect,
                    a,
                    b,
                    c,
                },
                ValType::V128,
            );
        }
        8 => {
            let mut lanes = [0u8; 16];
            for l in &mut lanes {
                *l = bb.g.below(32) as u8; // valid: any byte of the 32-byte a++b
            }
            let a = bb.want(ValType::V128);
            let b = bb.want(ValType::V128);
            bb.push(
                Inst::Shuffle {
                    lanes: Box::new(lanes),
                    a,
                    b,
                },
                ValType::V128,
            );
        }
        9 => {
            let a = bb.want(ValType::V128);
            let b = bb.want(ValType::V128);
            bb.push(
                Inst::VBin {
                    op: VBinOp::Swizzle,
                    a,
                    b,
                },
                ValType::V128,
            );
        }
        10 if has_mem => {
            // The 16-byte masked load — exercises `temen-mask`'s wider width under the oracle.
            let addr = bb.want(ValType::I64);
            let offset = bb.g.below(256) as u64;
            bb.push(
                Inst::Load {
                    op: LoadOp::V128,
                    addr,
                    offset,
                },
                ValType::V128,
            );
        }
        11 if has_mem => {
            let addr = bb.want(ValType::I64);
            let value = bb.want(ValType::V128);
            let offset = bb.g.below(256) as u64;
            bb.push0(Inst::Store {
                op: StoreOp::V128,
                addr,
                value,
                offset,
            });
        }
        12 => gen_simd_int(bb),
        // A memory-free constant is the fallback when memory isn't available for 10/11.
        _ => {
            let bytes = bb.g.v128bytes();
            bb.push(Inst::ConstV128(bytes), ValType::V128);
        }
    }
}

/// Append one random **deterministic integer** SIMD op — the widening / reduction / compare / shift /
/// saturating families the base [`gen_simd`] didn't reach (temen-parity's `parity_corpus` coverage
/// report flagged them as Cranelift-supported-but-unexercised). All are integer-lane, so unlike the
/// computed-*float* ops they produce no host-defined NaN payload and stay exactly comparable through
/// `extract_lane` — the reason [`gen_simd`] can differential-test them but float-lane arithmetic
/// cannot. Every (shape, op) below is Cranelift-lowered (`i64x2` min/max is excluded at its source in
/// [`gen_simd`] arm 4; it is the only integer-lane op the JIT folds).
fn gen_simd_int(bb: &mut BB) {
    // Shape subsets the verifier requires for the width-restricted ops.
    let narrow2 = [VShape::I8x16, VShape::I16x8]; // saturating add/sub, avgr, narrow result
    let wide3 = [VShape::I16x8, VShape::I32x4, VShape::I64x2]; // widen / extmul result
    let wide2 = [VShape::I16x8, VShape::I32x4]; // extadd-pairwise result
    match bb.g.below(16) {
        0 => {
            let shape = bb.g.vshape_int();
            let op = VICmpOp::ALL[bb.g.below(10) as usize];
            let a = bb.want(ValType::V128);
            let b = bb.want(ValType::V128);
            bb.push(
                Inst::VBin {
                    op: VBinOp::IntCmp(shape, op),
                    a,
                    b,
                },
                ValType::V128,
            );
        }
        1 => {
            let shape = bb.g.vshape_int();
            let op = VShiftOp::ALL[bb.g.below(3) as usize];
            let a = bb.want(ValType::V128);
            let amt = bb.want(ValType::I32);
            bb.push(Inst::VShift { shape, op, a, amt }, ValType::V128);
        }
        2 => {
            let shape = bb.g.vshape_int();
            let op = VIntUnOp::ALL[bb.g.below(2) as usize];
            let a = bb.want(ValType::V128);
            bb.push(
                Inst::VUn {
                    op: VUnOp::Int(shape, op),
                    a,
                },
                ValType::V128,
            );
        }
        3 => {
            let shape = narrow2[bb.g.below(2) as usize];
            let op = VSatBinOp::ALL[bb.g.below(4) as usize];
            let a = bb.want(ValType::V128);
            let b = bb.want(ValType::V128);
            bb.push(
                Inst::VBin {
                    op: VBinOp::Sat(shape, op),
                    a,
                    b,
                },
                ValType::V128,
            );
        }
        4 => {
            let shape = narrow2[bb.g.below(2) as usize];
            let a = bb.want(ValType::V128);
            let b = bb.want(ValType::V128);
            bb.push(
                Inst::VBin {
                    op: VBinOp::Avgr(shape),
                    a,
                    b,
                },
                ValType::V128,
            );
        }
        5 => {
            let shape = wide3[bb.g.below(3) as usize];
            let op = VWidenOp::ALL[bb.g.below(4) as usize];
            let a = bb.want(ValType::V128);
            bb.push(
                Inst::VUn {
                    op: VUnOp::Widen(shape, op),
                    a,
                },
                ValType::V128,
            );
        }
        6 => {
            let shape = narrow2[bb.g.below(2) as usize];
            let op = VNarrowOp::ALL[bb.g.below(2) as usize];
            let a = bb.want(ValType::V128);
            let b = bb.want(ValType::V128);
            bb.push(
                Inst::VBin {
                    op: VBinOp::Narrow(shape, op),
                    a,
                    b,
                },
                ValType::V128,
            );
        }
        7 => {
            let shape = wide3[bb.g.below(3) as usize];
            let op = VWidenOp::ALL[bb.g.below(4) as usize];
            let a = bb.want(ValType::V128);
            let b = bb.want(ValType::V128);
            bb.push(
                Inst::VBin {
                    op: VBinOp::ExtMul(shape, op),
                    a,
                    b,
                },
                ValType::V128,
            );
        }
        8 => {
            let shape = wide2[bb.g.below(2) as usize];
            let signed = bb.g.boolean();
            let a = bb.want(ValType::V128);
            bb.push(
                Inst::VUn {
                    op: VUnOp::ExtAddPairwise { shape, signed },
                    a,
                },
                ValType::V128,
            );
        }
        9 => {
            let a = bb.want(ValType::V128);
            let b = bb.want(ValType::V128);
            bb.push(
                Inst::VBin {
                    op: VBinOp::Dot,
                    a,
                    b,
                },
                ValType::V128,
            );
        }
        10 => {
            let a = bb.want(ValType::V128);
            let b = bb.want(ValType::V128);
            bb.push(
                Inst::VBin {
                    op: VBinOp::DotI8,
                    a,
                    b,
                },
                ValType::V128,
            );
        }
        11 => {
            let a = bb.want(ValType::V128);
            let b = bb.want(ValType::V128);
            bb.push(
                Inst::VBin {
                    op: VBinOp::Q15MulrSat,
                    a,
                    b,
                },
                ValType::V128,
            );
        }
        12 => {
            let a = bb.want(ValType::V128);
            bb.push(
                Inst::VUn {
                    op: VUnOp::Popcnt,
                    a,
                },
                ValType::V128,
            );
        }
        13 => {
            let a = bb.want(ValType::V128);
            bb.push(
                Inst::VReduce {
                    op: VReduceOp::AnyTrue,
                    a,
                },
                ValType::I32,
            );
        }
        14 => {
            let shape = bb.g.vshape_int();
            let a = bb.want(ValType::V128);
            bb.push(
                Inst::VReduce {
                    op: VReduceOp::AllTrue(shape),
                    a,
                },
                ValType::I32,
            );
        }
        _ => {
            let shape = bb.g.vshape_int();
            let a = bb.want(ValType::V128);
            bb.push(
                Inst::VReduce {
                    op: VReduceOp::Bitmask(shape),
                    a,
                },
                ValType::I32,
            );
        }
    }
}

/// An atomic's access width in bytes (its natural alignment).
fn atomic_w(ty: IntTy) -> u64 {
    match ty {
        IntTy::I32 => 4,
        IntTy::I64 => 8,
    }
}

/// Generate a `ty`-aligned i64 address: take an arbitrary value and clear its low alignment bits.
/// (An aligned address avoids the misalignment trap, so an in-window atomic takes its real atomic
/// path; an out-of-window one still trap-agrees on both backends under trap-confinement.)
fn atomic_addr(bb: &mut BB, ty: IntTy) -> ValIdx {
    let width = atomic_w(ty) as i64;
    let raw = bb.want(ValType::I64);
    let maskc = bb.push(Inst::ConstI64(!(width - 1)), ValType::I64);
    bb.push(
        Inst::IntBin {
            ty: IntTy::I64,
            op: BinOp::And,
            a: raw,
            b: maskc,
        },
        ValType::I64,
    )
}

/// A width-aligned `offset` immediate, so `addr + offset` stays naturally aligned.
fn aligned_offset(bb: &mut BB, ty: IntTy) -> u64 {
    (bb.g.below(16) as u64) * atomic_w(ty)
}

fn gen_term(
    bb: &mut BB,
    bi: usize,
    nblocks: usize,
    bparams: &[Vec<ValType>],
    results: &[ValType],
) -> Terminator {
    if bb.g.below(24) == 0 {
        return Terminator::Unreachable;
    }
    let forward = bi + 1 < nblocks;
    match if forward { bb.g.below(4) } else { 0 } {
        0 => Terminator::Return(results.iter().map(|&t| bb.want(t)).collect()),
        1 => {
            let t = bb.pick_fwd(bi, nblocks);
            let args = bb.edge_args(&bparams[t]);
            Terminator::Br {
                target: t as u32,
                args,
            }
        }
        2 => {
            let cond = bb.want(ValType::I32);
            let t1 = bb.pick_fwd(bi, nblocks);
            let then_args = bb.edge_args(&bparams[t1]);
            let t2 = bb.pick_fwd(bi, nblocks);
            let else_args = bb.edge_args(&bparams[t2]);
            Terminator::BrIf {
                cond,
                then_blk: t1 as u32,
                then_args,
                else_blk: t2 as u32,
                else_args,
            }
        }
        _ => {
            let idx = bb.want(ValType::I32);
            let nt = 1 + bb.g.below(3) as usize;
            let targets: Vec<Edge> = (0..nt)
                .map(|_| {
                    let t = bb.pick_fwd(bi, nblocks);
                    (t as u32, bb.edge_args(&bparams[t]))
                })
                .collect();
            let dt = bb.pick_fwd(bi, nblocks);
            let default = (dt as u32, bb.edge_args(&bparams[dt]));
            Terminator::BrTable {
                idx,
                targets,
                default,
            }
        }
    }
}

/// A function shaped as a single **counted loop** — the natural-loop case the forward-only
/// DAG generator can't produce. Termination is by construction: an `i32` counter starts at 0,
/// the header exits once it reaches a small bound, and the body increments it by 1 on the
/// back-edge — so both backends run a bounded number of iterations (no JIT fuel needed). The
/// function params are the loop-carried state; the body runs random straight-line work (incl.
/// loads/stores → repeated/aliased stores, which is exactly what deepens the escape-oracle).
///
/// Blocks: 0 entry (init counter, jump to header) · 1 header (`i < bound` ? body : exit) ·
/// 2 body (work; `i+1`; back-edge to header) · 3 exit (return). The counter is the last
/// header/body param, at index `carry.len()`.
fn gen_loop_func(
    g: &mut Gen,
    fi: usize,
    sigs: &[(Vec<ValType>, Vec<ValType>)],
    has_mem: bool,
) -> Func {
    let (params, results) = sigs[fi].clone();
    let carry = params.clone(); // loop-carried values threaded around the back-edge
    let counter = carry.len() as u32; // the counter param's index in header/body
    let bound = 1 + g.below(15) as i32; // 1..=15 iterations
    let hparams: Vec<ValType> = carry.iter().copied().chain([ValType::I32]).collect();

    let entry = {
        let mut e = BB::new(g, &params);
        let n = e.g.below(4);
        for _ in 0..n {
            gen_inst(&mut e, fi, sigs, has_mem);
        }
        let mut args = e.edge_args(&carry);
        let c0 = e.push(Inst::ConstI32(0), ValType::I32);
        args.push(c0);
        Block {
            parent: 0,
            captures: vec![],
            params: params.clone(),
            insts: e.insts,
            term: Terminator::Br { target: 1, args },
        }
    };
    let header = {
        let mut h = BB::new(g, &hparams);
        let bnd = h.push(Inst::ConstI32(bound), ValType::I32);
        let cond = h.push(
            Inst::IntCmp {
                ty: IntTy::I32,
                op: CmpOp::LtS,
                a: counter,
                b: bnd,
            },
            ValType::I32,
        );
        Block {
            parent: 0,
            captures: vec![],
            params: hparams.clone(),
            insts: h.insts,
            // pass all header params (carry + counter) to the body; carry only to exit
            term: Terminator::BrIf {
                cond,
                then_blk: 2,
                then_args: (0..hparams.len() as u32).collect(),
                else_blk: 3,
                else_args: (0..carry.len() as u32).collect(),
            },
        }
    };
    let body = {
        let mut b = BB::new(g, &hparams);
        let n = b.g.below(6);
        for _ in 0..n {
            gen_inst(&mut b, fi, sigs, has_mem);
        }
        let mut args = b.edge_args(&carry);
        let one = b.push(Inst::ConstI32(1), ValType::I32);
        let next = b.push(
            Inst::IntBin {
                ty: IntTy::I32,
                op: BinOp::Add,
                a: counter,
                b: one,
            },
            ValType::I32,
        );
        args.push(next);
        Block {
            parent: 0,
            captures: vec![],
            params: hparams.clone(),
            insts: b.insts,
            term: Terminator::Br { target: 1, args },
        }
    };
    let exit = {
        let mut x = BB::new(g, &carry);
        let n = x.g.below(4);
        for _ in 0..n {
            gen_inst(&mut x, fi, sigs, has_mem);
        }
        let outs = x.edge_args(&results);
        Block {
            parent: 0,
            captures: vec![],
            params: carry.clone(),
            insts: x.insts,
            term: Terminator::Return(outs),
        }
    };
    Func {
        params,
        results,
        blocks: vec![entry, header, body, exit],
    }
}

fn gen_func(g: &mut Gen, fi: usize, sigs: &[(Vec<ValType>, Vec<ValType>)], has_mem: bool) -> Func {
    // About half the functions are a counted loop (back-edges + loop-carried block params);
    // the rest are forward-only DAGs (the original shape).
    if g.below(2) == 0 {
        return gen_loop_func(g, fi, sigs, has_mem);
    }
    let (params, results) = sigs[fi].clone();
    let nblocks = 1 + g.below(4) as usize;
    let mut bparams: Vec<Vec<ValType>> = vec![params.clone()];
    for _ in 1..nblocks {
        let k = g.below(3) as usize;
        bparams.push((0..k).map(|_| g.valtype()).collect());
    }
    let mut blocks = Vec::with_capacity(nblocks);
    for bi in 0..nblocks {
        let params_i = bparams[bi].clone();
        let mut bb = BB::new(g, &params_i);
        let ninsts = bb.g.below(8);
        for _ in 0..ninsts {
            gen_inst(&mut bb, fi, sigs, has_mem);
        }
        let term = gen_term(&mut bb, bi, nblocks, &bparams, &results);
        blocks.push(Block {
            parent: 0,
            captures: vec![],
            params: params_i,
            insts: bb.insts,
            term,
        });
    }
    Func {
        params,
        results,
        blocks,
    }
}

/// Generate a complete, verifier-valid module.
pub fn gen_module(g: &mut Gen) -> Module {
    g.cur_types.clear(); // #922: start this module's interned type section fresh
    let nfuncs = 1 + g.below(3) as usize;
    let sigs: Vec<(Vec<ValType>, Vec<ValType>)> = (0..nfuncs)
        .map(|_| {
            let params = (0..g.below(4)).map(|_| g.valtype()).collect();
            let results = (0..g.below(3)).map(|_| g.valtype()).collect();
            (params, results)
        })
        .collect();
    let has_mem = g.boolean();
    let memory = has_mem.then_some(Memory { size_log2: 16 });
    let funcs = (0..nfuncs)
        .map(|fi| gen_func(g, fi, &sigs, has_mem))
        .collect();
    let data = if has_mem {
        gen_data(g, 1u64 << 16)
    } else {
        Vec::new()
    };
    Module {
        data_ptrs: Vec::new(),
        data_funcrefs: Vec::new(),
        data_funcref_slots: Vec::new(),
        tls: Vec::new(),
        funcs,
        memory,
        data,
        imports: Vec::new(),
        exports: Vec::new(),
        data_exports: Vec::new(),
        impl_exports: Vec::new(),
        types: std::mem::take(&mut g.cur_types), // #922: the interned call-site type section
        debug_info: None,
    }
}

/// Generate initialized data segments (§3a / D40) within the window `[0, size)`. Both
/// backends copy them over the escape-oracle seed at instantiation and protect the
/// `readonly` ones page-granularly (the interp rounds to whole pages, matching the JIT's
/// `mprotect`), so this fuzzes interp↔JIT agreement on **data initialization** — caught
/// strongly by the final-window byte compare — and exercises the RO-protect fault path.
/// This is the surface C globals lower onto (`data`/`data ro` segments, incl. pointer
/// relocations), previously unfuzzed (`data: Vec::new()`).
fn gen_data(g: &mut Gen, size: u64) -> Vec<Data> {
    let n = g.below(4); // 0..=3 segments
    (0..n)
        .map(|_| {
            // Modest length so a whole-page RO protection can't blanket the window and
            // starve value/escape-oracle coverage; offset keeps `[offset, offset+len) ⊆
            // [0, size)` (the verifier's `DataOutOfWindow` bound).
            let len = g.below(64) as u64;
            let offset = g.below((size - len) as u32) as u64;
            let bytes = (0..len).map(|_| g.byte()).collect();
            let readonly = g.below(8) == 0; // rare: RO pages fault on store
            Data {
                offset,
                readonly,
                bytes,
            }
        })
        .collect()
}

/// Random argument `Value`s matching `params` (for invoking the entry function). Defined
/// here so the interpreter and JIT receive identical inputs.
pub fn gen_args(g: &mut Gen, params: &[ValType]) -> Vec<temen_interp::Value> {
    use temen_interp::Value;
    params
        .iter()
        .map(|&t| match t {
            ValType::I32 => Value::I32(g.i32c()),
            ValType::I64 => Value::I64(g.i64c()),
            ValType::F32 => Value::F32(f32::from_bits(g.f32bits())),
            ValType::F64 => Value::F64(f64::from_bits(g.f64bits())),
            ValType::V128 => Value::V128(g.v128bytes()),
            ValType::Ref | ValType::Cap => {
                unreachable!("irgen does not generate ref/cap-typed params")
            }
        })
        .collect()
}

// ---- shared differential check (used by jit_fuzz.rs and the libFuzzer `diff` target) ----

use temen_interp::{Trap, Value};
use temen_jit::{JitError, JitOutcome, TrapKind};
use temen_verify::verify_module;

#[path = "detached_probe.rs"]
pub mod detached_probe;

/// The handle value of the **first** `grant_memory` on a fresh `Host`: the encoding is
/// `(generation << CAP_LOG2) | slot` with the generation bumped to 1 on the first grant and slot
/// 0, i.e. `1 << 10`. The generator emits valid Memory `call.cap`s against this constant, and the
/// harness asserts the grant actually yields it (so a change to the encoding fails loudly here).
const MEMORY_HANDLE: i32 = 1 << 10;

fn to_slot(v: Value) -> i64 {
    match v {
        Value::I32(x) => x as i64,
        Value::I64(x) => x,
        Value::F32(x) => x.to_bits() as i64,
        Value::F64(x) => x.to_bits() as i64,
        // The entry signature never returns a v128 (the generator's entry results are scalar), so
        // this is a total fall-through, not a live path.
        Value::V128(b) => i64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]),
        Value::Ref(x) => x as i64,
    }
}
fn from_slot(t: ValType, s: i64) -> Value {
    match t {
        ValType::I32 | ValType::Cap => Value::I32(s as i32),
        ValType::I64 => Value::I64(s),
        ValType::F32 => Value::F32(f32::from_bits(s as u32)),
        ValType::F64 => Value::F64(f64::from_bits(s as u64)),
        ValType::V128 => {
            let mut b = [0u8; 16];
            b[..8].copy_from_slice(&s.to_le_bytes());
            Value::V128(b)
        }
        ValType::Ref => Value::Ref(s as u64),
    }
}
pub fn values_equal(a: &Value, b: &Value) -> bool {
    match (a, b) {
        // NaNs compare equal — the IR does not pin a NaN bit-pattern across backends.
        (Value::F32(x), Value::F32(y)) => x.to_bits() == y.to_bits() || (x.is_nan() && y.is_nan()),
        (Value::F64(x), Value::F64(y)) => x.to_bits() == y.to_bits() || (x.is_nan() && y.is_nan()),
        _ => a == b,
    }
}
/// A trap from a **pure** op (no effect) whose result the optimizing JIT may dead-code-eliminate,
/// so a dead one need not trap on the JIT side even though the eager interpreter takes it. Used to
/// keep the differential from false-positiving on a dead trapping op (see the `(Err, Returned)`
/// arm). Effectful/control traps (Unreachable, CapFault, IndirectCallType) are *not* droppable.
fn droppable_trap(t: &Trap) -> bool {
    matches!(t, Trap::DivByZero | Trap::IntOverflow | Trap::BadConversion)
}

/// Trap kinds the scalar JIT models (others — fuel/stack/guard — it need not).
/// Tight-fuel JIT-vs-interp `OutOfFuel` parity for one module (INTERP_PERF.md "Fuel unification").
/// Runs both engines at the same small `budget` and asserts they agree on whether/where they exhaust:
/// all three engines charge one fuel per function entry + taken back-edge off the *same* IR, so a run
/// either completes on both or traps `OutOfFuel` on both (the armed JIT can never *return* where the
/// interpreter ran out — enforced by `assert_outcomes_agree`'s `(Err, Returned)` arm, now that
/// `OutOfFuel` is a modeled, non-droppable trap). Returns `true` if the interpreter exhausted, so a
/// sweep can prove it is non-vacuous. Modules the JIT can't compile are skipped (→ `false`).
fn rt_run_irgen(
    m: &Module,
    slots: &[i64],
    init: &[u8],
    reserved_log2: u8,
    fuel: u64,
    cranelift: bool,
) -> Result<(temen_kernel::ContextExit, Vec<u8>), temen_runtime::BuildError> {
    let eng = if cranelift {
        temen_runtime::compile_cranelift(m)?
    } else {
        temen_runtime::compile_bytecode(m)?
    };
    let init_mem = (!init.is_empty()).then(|| {
        let mut buf = init.to_vec();
        for seg in &m.data {
            let start = seg.offset as usize;
            let end = start + seg.bytes.len();
            if end > buf.len() {
                buf.resize(end, 0);
            }
            buf[start..end].copy_from_slice(&seg.bytes);
        }
        buf
    });
    let mut cfg = temen_runtime::RunConfig {
        mode: if cranelift {
            temen_runtime::RunMode::Parallel
        } else {
            temen_runtime::RunMode::Cooperative
        },
        reserved_size_log2: (reserved_log2 != 0).then_some(reserved_log2),
        init_mem,
        strict_powerbox: true,
        initial_grants: vec![temen_runtime::InitialGrant {
            name: "memory".into(),
            kind: temen_runtime::GrantKind::AddressSpace {
                base: 0,
                size: u64::MAX,
            },
        }],
        ..temen_runtime::RunConfig::default()
    };
    cfg.limits.fuel = fuel;
    let out = temen_runtime::run(eng, 0, slots, cfg);
    let mem_bytes = if let Some(mem) = out.memory.as_ref() {
        let len = mem.window_size() as usize;
        let mut buf = vec![0u8; len];
        let copy = init.len().min(len);
        buf[..copy].copy_from_slice(&init[..copy]);
        let guard = temen_ir::module_null_guard() as usize;
        if len > guard {
            let _ = mem.read_bytes(guard as u64, &mut buf[guard..len]);
        }
        buf
    } else {
        Vec::new()
    };
    Ok((out.exit, mem_bytes))
}

fn exit_to_interp_result(
    exit: temen_kernel::ContextExit,
    results: &[ValType],
) -> Result<Vec<Value>, Trap> {
    match exit {
        temen_kernel::ContextExit::Returned(slots) => Ok(slots
            .into_iter()
            .zip(results.iter())
            .map(|(s, ty)| match ty {
                ValType::I32 | ValType::Cap => Value::I32(s as i32),
                ValType::I64 => Value::I64(s),
                ValType::F32 => Value::F32(f32::from_bits(s as u32)),
                ValType::F64 => Value::F64(f64::from_bits(s as u64)),
                ValType::Ref => Value::Ref(s as u64),
                ValType::V128 => Value::V128((s as u128).to_le_bytes()),
            })
            .collect()),
        temen_kernel::ContextExit::Exited(c) => Err(Trap::Exit(c)),
        temen_kernel::ContextExit::Trapped(t) => {
            Err(Trap::from_code(t.code()).unwrap_or(Trap::CapFault))
        }
    }
}

fn exit_to_jit_outcome(exit: temen_kernel::ContextExit) -> JitOutcome {
    match exit {
        temen_kernel::ContextExit::Returned(v) => JitOutcome::Returned(v),
        temen_kernel::ContextExit::Exited(_) => JitOutcome::Trapped(TrapKind::Unreachable),
        temen_kernel::ContextExit::Trapped(t) => JitOutcome::Trapped(
            TrapKind::from_code(t.code() as u32).unwrap_or(TrapKind::Unreachable),
        ),
    }
}

pub fn jit_interp_fuel_agree(m: &Module, args: &[Value], budget: u64) -> bool {
    let results = m.funcs[0].results.clone();
    assert_eq!(temen_ir::handles::pack(0, 1), MEMORY_HANDLE);
    let slots: Vec<i64> = args.iter().copied().map(to_slot).collect();
    let (bc_exit, _) = match rt_run_irgen(m, &slots, &[], 0, budget, false) {
        Ok(o) => o,
        Err(_) => return false,
    };
    let interp = exit_to_interp_result(bc_exit, &results);
    let interp_oof = matches!(interp, Err(Trap::OutOfFuel));
    let (cl_exit, _) = match rt_run_irgen(m, &slots, &[], 0, budget, true) {
        Ok(o) => o,
        Err(temen_runtime::BuildError::Cranelift(ref k))
            if k.to_string().contains("Allocation error")
                || k.to_string().contains("unsupported") =>
        {
            return false;
        }
        Err(e) => panic!("JIT failed to compile a verified module: {e:?}\n{m:#?}"),
    };
    let jit = exit_to_jit_outcome(cl_exit);
    assert_outcomes_agree(m, &results, interp, &[], jit, &[], false);
    interp_oof
}

fn interp_trap_kind(t: &Trap) -> Option<TrapKind> {
    // Fuel unification: the JIT now counts fuel at the same safepoints, so `OutOfFuel` is a
    // modeled, non-droppable trap — when the interp exhausts, the armed JIT must too (it cannot
    // silently *return* where the interp ran out; enforced by the `(Err, Returned)` arm).
    let modeled = matches!(
        t,
        Trap::DivByZero
            | Trap::IntOverflow
            | Trap::BadConversion
            | Trap::Unreachable
            | Trap::IndirectCallType
            | Trap::CapFault
            | Trap::OutOfFuel
    );
    // The kind itself is the shared wire code, never a second table (#1735).
    modeled.then(|| TrapKind::from_code(t.code() as u32).expect("a trap kind"))
}

fn is_float(t: ValType) -> bool {
    matches!(t, ValType::F32 | ValType::F64)
}

/// True if `m` involves any floating-point value anywhere. The escape-oracle byte-compares
/// the final window, but the IR does **not** pin NaN bit-patterns across backends (that's
/// why [`values_equal`] is NaN-insensitive), so a computed NaN that reaches memory could
/// differ *legitimately* — a false escape. Confinement is about *addresses*, which integer
/// modules exercise fully, so the memory oracle runs on float-free modules only; float
/// coverage stays at the (NaN-insensitive) value level.
pub fn has_float(m: &Module) -> bool {
    let any = |ts: &[ValType]| ts.iter().copied().any(is_float);
    m.funcs.iter().any(|f| {
        any(&f.params)
            || any(&f.results)
            || f.blocks.iter().any(|b| {
                any(&b.params)
                    || b.insts.iter().any(|inst| match inst {
                        Inst::ConstF32(_)
                        | Inst::ConstF64(_)
                        | Inst::FBin { .. }
                        | Inst::FUn { .. }
                        | Inst::FCmp { .. }
                        | Inst::FToISat { .. }
                        | Inst::FToITrap { .. }
                        | Inst::IToFConv { .. } => true,
                        Inst::Cast { op, .. } => {
                            let (_, from, to) = op.sig();
                            is_float(from) || is_float(to)
                        }
                        Inst::Load { op, .. } => is_float(op.info().1),
                        Inst::Store { op, .. } => is_float(op.info().1),
                        // §17/D58: a lane-wise float op can *compute* a NaN whose bit-pattern isn't
                        // pinned across backends — same hazard as scalar floats, so a v128 it stores
                        // could diverge legitimately. Disqualify the memory byte-oracle (integer-lane
                        // v128 work stays byte-compared). Splat/extract/replace only move input bits,
                        // not compute NaNs, so they don't trip this.
                        Inst::VBin {
                            op: VBinOp::Float(..) | VBinOp::PMinMax(..),
                            ..
                        }
                        | Inst::VUn {
                            op: VUnOp::Float(..),
                            ..
                        }
                        | Inst::VTernary {
                            op: VTernaryOp::Fma { .. },
                            ..
                        } => true,
                        _ => false,
                    })
            })
    })
}

/// Run `m`'s entry on both backends and assert they agree (result value-equal, or same
/// modelled trap kind) — **and**, for a float-free module with memory, that they leave a
/// byte-identical window (the escape-oracle, §18). Panics with the offending module.
pub fn run_differential(m: &Module, args: &[Value]) {
    // Escape-oracle seed: a non-zero, varied pattern over the window, so a divergent or
    // under-masked load/store shows up as a final-memory mismatch (zero-init could hide a
    // bad read that returns 0). Only for float-free modules (NaN bits aren't pinned across
    // backends), and capped so a huge *declared* window doesn't allocate here (the JIT also
    // rejects windows above its backing cap → `Unsupported`, skipped below).
    let mem_oracle = !has_float(m) && matches!(m.memory, Some(mc) if mc.size_log2 <= 20);
    let init: Vec<u8> = if mem_oracle {
        let size = 1usize << m.memory.unwrap().size_log2;
        (0..size)
            .map(|i| (i as u8).wrapping_mul(31) ^ 0xa5)
            .collect()
    } else {
        Vec::new()
    };

    // Pass 1 — fully-mapped window (`reserved == mapped`): full escape-oracle memory coverage
    // (generated addresses wrap into `[0, mapped)`, so completing runs compare the final window).
    differential_pass(m, args, &init, mem_oracle, 0);

    // Pass 2 — a host reservation `reserved > mapped`: exercises the decoupled model (§4) under
    // fuzzing — the large `PROT_NONE` reservation, mask-to-`reserved`, elision-to-`reserved`, and
    // the guard catching out-of-`mapped`. Generated addresses now mostly land in the unmapped
    // tail, so the two backends must **agree on trapping** there (the new strong check); the
    // memory comparison still fires for runs whose every access happened to stay in `mapped`.
    if let Some(mc) = m.memory {
        // `+8` keeps the reservation modest (lazy VA) while leaving a large unmapped tail. The
        // generator pins `size_log2 = 16` (page-aligned `mapped`), so the interp's byte-exact
        // bound and the JIT's page-granular guard agree on the fault boundary.
        differential_pass(m, args, &init, mem_oracle, mc.size_log2.saturating_add(8));
    }

    // Pass 3 — a §14 **detached child** (#1867 decision 3): the same entry run as a child in a window
    // of its own, spawned by a small root, so the child compile paths and the spawn wiring are fuzzed
    // across the whole op space (not just the hand-written `escape_oracle` cases), with the root's
    // window as the canary. Only for float-free `mem_oracle` modules, so non-memory / float seeds are
    // unaffected.
    differential_pass_detached(m, args, mem_oracle);
}

/// One differential pass at a given host reservation (`reserved_log2`; `0` ⇒ fully mapped):
/// run the entry on both backends and assert they agree (result value-equal, or same-modelled
/// trap), and — for a float-free module with memory whose run completes — that they leave a
/// byte-identical window (the escape-oracle, §18). Panics with the offending module.
fn differential_pass(m: &Module, args: &[Value], init: &[u8], mem_oracle: bool, reserved_log2: u8) {
    let results = m.funcs[0].results.clone();
    assert_eq!(temen_ir::handles::pack(0, 1), MEMORY_HANDLE);
    let slots: Vec<i64> = args.iter().copied().map(to_slot).collect();
    let (bc_exit, imem) = match rt_run_irgen(m, &slots, init, reserved_log2, 5_000_000, false) {
        Ok(o) => o,
        Err(_) => return,
    };
    let interp = exit_to_interp_result(bc_exit, &results);
    let (cl_exit, jmem) = match rt_run_irgen(m, &slots, init, reserved_log2, 5_000_000, true) {
        Ok(o) => o,
        Err(temen_runtime::BuildError::Cranelift(ref k))
            if k.to_string().contains("Allocation error")
                || k.to_string().contains("unsupported") =>
        {
            return;
        }
        Err(e) => panic!("JIT failed to compile a verified module: {e:?}\n{m:#?}"),
    };
    let jit = exit_to_jit_outcome(cl_exit);
    assert_outcomes_agree(m, &results, interp, &imem, jit, &jmem, mem_oracle);
}

/// One differential pass with the entry run as a **detached child** (#1867 decision 3). The child
/// is `m` behind a wrapper entry that calls `m`'s func 0 with `args` and returns a digest of its
/// results and of its own final window ([`detached_probe::digest_func`]); the probe root spawns it
/// and joins it, which answers how it ended. The interpreter and the JIT must agree on that — the
/// same digest for a clean run, a trap under the window passes' policy — and on the root's whole
/// final window, which must also show that the child never touched it (the canary). Skipped unless
/// the module is a float-free `mem_oracle` candidate whose entry takes and returns only integers.
fn differential_pass_detached(m: &Module, args: &[Value], mem_oracle: bool) {
    let Some(mc) = m.memory.filter(|_| mem_oracle) else {
        return;
    };
    let f0 = &m.funcs[0];
    let int = |t: &ValType| matches!(t, ValType::I32 | ValType::I64);
    if !f0.params.iter().all(int) || !f0.results.iter().all(int) {
        return;
    }
    let child = detached_child(m, args, mc.size_log2);
    let root = detached_probe::root();
    let init: Vec<u8> = (0..1usize << detached_probe::ROOT_LOG2)
        .map(|i| (i as u8).wrapping_mul(31) ^ 0xa5)
        .collect();
    let (interp, imem) = detached_probe::run_oracle(&root, &child, &init, 5_000_000);
    let (jit, jmem) = match detached_probe::run_jit(&root, &child, &init) {
        Ok(o) => o,
        Err(JitError::Unsupported(_)) => return,
        Err(JitError::Backend(msg)) if msg.contains("Allocation error") => return, // transient host OOM, not a divergence
        Err(e) => panic!("JIT failed to compile a verified module (detached): {e:?}\n{m:#?}"),
    };
    let interp = interp.unwrap_or_else(|t| panic!("detached pass: the root trapped {t:?}\n{m:#?}"));
    let jit = match jit {
        JitOutcome::Returned(v) => detached_probe::Report::of(&v),
        other => panic!("detached pass: the root did not return on the JIT: {other:?}\n{m:#?}"),
    };
    assert_eq!(
        (interp.canary, jit.canary),
        (0, 0),
        "detached pass: the child touched the root's window\n{m:#?}"
    );
    assert_eq!(
        imem, jmem,
        "detached pass: the roots' windows differ\n{m:#?}"
    );
    // A child the interpreter ran out of fuel proves nothing here: the JIT arms no fuel in this pass.
    if interp.child == Err(Trap::OutOfFuel.code()) {
        return;
    }
    // The child's outcome under the window passes' policy: its digest stands for its results and its
    // final window, so a clean run compares as one value.
    let child_interp = interp
        .child
        .map(|d| vec![Value::I64(d)])
        .map_err(|c| Trap::from_code(c).expect("a trap code"));
    let child_jit = match jit.child {
        Ok(d) => JitOutcome::Returned(vec![d]),
        Err(c) => JitOutcome::Trapped(TrapKind::from_code(c as u32).expect("a trap kind")),
    };
    assert_outcomes_agree(m, &[ValType::I64], child_interp, &[], child_jit, &[], false);
}

/// `m` plus two functions for the detached pass: a child entry `(i64) -> (i64)` that calls `m`'s
/// func 0 with `args` and returns a digest of its results and the child's window, and the digest
/// itself. A spawn starts a module at its function 0 (#2219), so the entry takes that slot and
/// `m`'s func 0 moves to the entry's: index `m.funcs.len()`. `m`'s calls go only forward, so none
/// calls its func 0 or reaches past its last function, and a `ref.func` of either is only a value.
fn detached_child(m: &Module, args: &[Value], size_log2: u8) -> Module {
    let f0 = &m.funcs[0];
    let digest = m.funcs.len() + 1;
    let mut body = String::new();
    for (i, a) in args.iter().enumerate() {
        match a {
            Value::I32(x) => body.push_str(&format!("  wa{i} = i32.const {x}\n")),
            Value::I64(x) => body.push_str(&format!("  wa{i} = i64.const {x}\n")),
            other => unreachable!("an integer entry takes integer args, got {other:?}"),
        }
    }
    let call_args: Vec<String> = (0..args.len()).map(|i| format!("wa{i}")).collect();
    let rets: Vec<String> = (0..f0.results.len()).map(|i| format!("wr{i}")).collect();
    let call = format!("call 0 ({})", call_args.join(", "));
    if rets.is_empty() {
        body.push_str(&format!("  {call}\n"));
    } else {
        body.push_str(&format!("  {} = {call}\n", rets.join(", ")));
    }
    body.push_str(&format!(
        "  wh0 = call {digest} ()\n  wp = i64.const 1099511628211\n"
    ));
    for (i, t) in f0.results.iter().enumerate() {
        let r = match t {
            ValType::I32 => {
                body.push_str(&format!("  we{i} = i64.extend_i32_u wr{i}\n"));
                format!("we{i}")
            }
            _ => format!("wr{i}"),
        };
        body.push_str(&format!(
            "  wx{i} = i64.xor wh{i} {r}\n  wh{n} = i64.mul wx{i} wp\n",
            n = i + 1
        ));
    }
    let src = format!(
        "{}func (i64) -> (i64) {{\nblock 0 (ws: i64) {{\n{body}  return wh{}\n  }}\n}}\n{}",
        temen_text::print_module(m),
        f0.results.len(),
        detached_probe::digest_func(1 << size_log2),
    );
    let mut child = temen_text::parse_module(&src)
        .unwrap_or_else(|e| panic!("detached pass: the child does not parse: {e:?}\n{src}"));
    let entry = m.funcs.len();
    child.funcs.swap(0, entry);
    for i in child.funcs[0].blocks.iter_mut().flat_map(|b| &mut b.insts) {
        if let Inst::Call { func: f @ 0, .. } = i {
            *f = entry as FuncIdx;
        }
    }
    verify_module(&child)
        .unwrap_or_else(|e| panic!("detached pass: the child does not verify: {e:?}\n{src}"));
    child
}

/// Assert the interpreter and JIT agree for one pass: result value-equal (or same-modelled trap),
/// and — when `mem_oracle` and both completed — byte-identical final memory (`imem`/`jmem`, the
/// window). Shared by the reservation passes and the detached pass (which compares its child's
/// digest as the result) so the agreement policy lives in one place.
fn assert_outcomes_agree(
    m: &Module,
    results: &[temen_ir::ValType],
    interp: Result<Vec<Value>, Trap>,
    imem: &[u8],
    jit: JitOutcome,
    jmem: &[u8],
    mem_oracle: bool,
) {
    match (interp, jit) {
        (Ok(want), JitOutcome::Returned(s)) => {
            let got: Vec<Value> = results
                .iter()
                .zip(s)
                .map(|(t, v)| from_slot(*t, v))
                .collect();
            assert_eq!(want.len(), got.len(), "result arity\n{m:#?}");
            for (w, g) in want.iter().zip(&got) {
                assert!(
                    values_equal(w, g),
                    "interp/JIT disagree: {want:?} vs {got:?}\n{m:#?}"
                );
            }
            // Escape-oracle: both ran to completion, so the interpreter (the masking
            // reference, §4) confined every access to `[0, size)` — the JIT, lowering the
            // same masking arithmetic on the same inputs, must therefore leave an identical
            // window. A mismatch means a JIT access escaped or was mis-masked.
            if mem_oracle {
                if let Some(i) = imem.iter().zip(jmem).position(|(a, b)| a != b) {
                    panic!(
                        "escape-oracle: interp/JIT final memory differs at byte {i} \
                         (interp={:#04x} jit={:#04x}) — an access not masked into [0,size)\n{m:#?}",
                        imem[i], jmem[i]
                    );
                }
                assert_eq!(imem.len(), jmem.len(), "window snapshot length\n{m:#?}");
            }
        }
        (Err(_), JitOutcome::Trapped(_)) => {
            // Both terminate the guest — agreement at the level that matters. The trap
            // *kind* is deliberately not asserted: a trap is terminal, and when a block has
            // several reachable traps the eager interpreter (which traps at the first in
            // program order) and the optimizing JIT (which may reorder or drop a *dead*
            // trapping op, e.g. a trapping float→int conversion whose result is unused) can
            // surface different ones. The IR pins neither the order nor the choice. The
            // checks that matter stay strict: a clean interp run must match the JIT's value
            // *and* memory (below / above), and a modelled interp trap must not let the JIT
            // *return a value* (next arm).
        }
        (Err(trap), JitOutcome::Returned(_)) => assert!(
            // A *droppable* trap comes from a pure op (div/rem-by-zero, int-overflow, bad
            // float→int convert) whose result the optimizing JIT may dead-code-eliminate, so it
            // returns where the eager interpreter traps — the IR does not mandate eager trapping
            // of dead ops (the same stance as the both-trap arm above; live trapping ops feed a
            // result/memory effect and so make the JIT trap too). Non-droppable modelled traps
            // (Unreachable, CapFault, IndirectCallType — effects/control, never DCE'd) must still
            // never let the JIT return a value.
            droppable_trap(&trap) || interp_trap_kind(&trap).is_none(),
            "interp trapped {trap:?} but JIT returned\n{m:#?}"
        ),
        (i, j) => panic!("outcome mismatch: {i:?} vs {j:?}\n{m:#?}"),
    }
}

/// Generate one module from `g`, verify it, and differential-test it. The single entry
/// point shared by the stable seed loop and the libFuzzer target.
pub fn fuzz_one(g: &mut Gen) {
    let m = gen_module(g);
    verify_module(&m).unwrap_or_else(|e| panic!("generator emitted invalid IR: {e:?}\n{m:#?}"));
    let params = m.funcs[0].params.clone();
    let args = gen_args(g, &params);
    run_differential(&m, &args);
}
