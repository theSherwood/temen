//! Generative property for the freeze/thaw transform (DURABILITY.md §7/§12.6, R11).
//!
//! Shared between the stable `cargo test` (`tests/durable_fuzz.rs`) and the libFuzzer
//! targets (`fuzz/fuzz_targets/durable.rs`, `durable_fiber.rs`), mirroring `irgen`. Two
//! generators, each emitting **in-scope** durable modules so the properties exercise a real
//! input space instead of the arbitrary-IR generator (which the transform would reject):
//!
//!   * [`gen_module`] / [`fuzz_one`] — call-chain modules (leaf `call.cap` / propagated `Call`,
//!     1..=4 frames, multi-point, multi-block);
//!   * [`gen_fiber_module`] / [`fuzz_fiber_one`] — root+fiber modules (§12.8 Phase 3.1): a root
//!     resuming one fiber that `suspend`s 1..=3 times, values live across each suspend.
//!
//! Each module is checked for two properties:
//!   1. **inert in NORMAL** — the instrumented module run in `NORMAL` state produces
//!      the same result as the original, un-instrumented module;
//!   2. **round-trip** — freeze → thaw equals the uninterrupted run on a *fresh* host (a buggy
//!      re-issue of the `call.cap` / `cont.resume` instead of reloading/redelivering would diverge).

#![allow(dead_code)] // not every helper is used by both includers

use std::sync::{
    atomic::{AtomicI64, AtomicU32, Ordering},
    Arc, Mutex,
};
use temen_ir::{
    BinOp, Block, CastOp, CmpOp, ConvOp, FToI, Func, FuncType, IToF, Inst, IntTy, Memory, Module,
    Terminator, TypeEntry, VShape, ValType,
};
use temen_kernel::{
    CapOutcome, ContextExit, ContextId, DomainControl, DomainId, GuestMem, Limits, Trap,
};
use temen_runtime::{
    compile_bytecode, module_digest, run, thaw_with_args, CapHandler, GrantKind, InitialGrant,
    RunConfig, RunMode, RunOutput,
};
use temen_snapshot::runtime::decode_runtime_artifact;

pub struct FreezeClockCap {
    pub ctl: Mutex<Option<DomainControl>>,
    clock: AtomicI64,
    calls: AtomicU32,
    freeze_on_call: Option<u32>,
}

impl FreezeClockCap {
    pub fn new(start_ns: i64, freeze_on_call: Option<u32>) -> Arc<Self> {
        Arc::new(Self {
            ctl: Mutex::new(None),
            clock: AtomicI64::new(start_ns),
            calls: AtomicU32::new(0),
            freeze_on_call,
        })
    }

    pub fn current_clock_ns(&self) -> i64 {
        self.clock.load(Ordering::Acquire)
    }
}

impl CapHandler for FreezeClockCap {
    fn call(
        &self,
        _domain: DomainId,
        _ctx: ContextId,
        _handle: i32,
        _type_id: u32,
        _op: u32,
        _args: &[i64],
        _mem: Option<&dyn GuestMem>,
    ) -> CapOutcome {
        let idx = self.calls.fetch_add(1, Ordering::AcqRel);
        let tick = self.clock.fetch_add(1, Ordering::AcqRel);
        if self.freeze_on_call == Some(idx) {
            if let Some(ref ctl) = *self.ctl.lock().unwrap() {
                ctl.trigger_freeze();
            }
        }
        CapOutcome::Ready(vec![tick])
    }
}

fn dg_exit(exit: &ContextExit) -> Result<Vec<i64>, Trap> {
    match exit {
        ContextExit::Returned(v) => Ok(v.clone()),
        ContextExit::Trapped(t) => Err(*t),
        ContextExit::Exited(c) => Err(Trap::Exit(*c)),
    }
}

fn dg_run(
    m: &Module,
    digest: [u8; 32],
    clock_ns: i64,
    freeze_on_call: Option<u32>,
    freeze_from_start: bool,
) -> (Result<Vec<i64>, Trap>, i64, RunOutput) {
    let cap = FreezeClockCap::new(clock_ns, freeze_on_call);
    let cap_cb = Arc::clone(&cap);
    let clk = i64::from(temen_ir::handles::pack(0, 1));
    let cfg = RunConfig {
        mode: RunMode::Cooperative,
        limits: Limits {
            fuel: 1_000_000,
            ..Limits::default()
        },
        caps: Arc::clone(&cap) as Arc<dyn CapHandler>,
        initial_grants: vec![InitialGrant {
            name: "clock".to_string(),
            kind: GrantKind::Host {
                type_id: temen_ir::cap_id::CLOCK,
                inner_handle: 0,
            },
        }],
        module_digest: Some(digest),
        on_domain_created: Some(Arc::new(move |id, ctl| {
            if id == DomainId(0) {
                *cap_cb.ctl.lock().unwrap() = Some(ctl.clone());
                if freeze_from_start {
                    ctl.trigger_freeze();
                }
            }
        })),
        ..RunConfig::default()
    };
    let engine = compile_bytecode(m).expect("compile_bytecode");
    let out = run(engine, 0, &[clk], cfg);
    let res = dg_exit(&out.exit);
    let clock_after = cap.current_clock_ns();
    (res, clock_after, out)
}

fn dg_thaw(m: &Module, digest: [u8; 32], clock_ns: i64, snap: &[u8]) -> Result<Vec<i64>, Trap> {
    let cap = FreezeClockCap::new(clock_ns, None);
    let clk = i64::from(temen_ir::handles::pack(0, 1));
    let cfg = RunConfig {
        mode: RunMode::Cooperative,
        limits: Limits {
            fuel: 1_000_000,
            ..Limits::default()
        },
        caps: cap as Arc<dyn CapHandler>,
        initial_grants: vec![InitialGrant {
            name: "clock".to_string(),
            kind: GrantKind::Host {
                type_id: temen_ir::cap_id::CLOCK,
                inner_handle: 0,
            },
        }],
        ..RunConfig::default()
    };
    let engine = compile_bytecode(m).expect("compile_bytecode");
    let out = thaw_with_args(engine, digest, 0, &[clk], snap, cfg).expect("thaw_with_args");
    dg_exit(&out.exit)
}

/// The one call signature every generated durable suspend site uses: `(i32) -> (i64)` (the clock
/// arg in, the accumulated i64 out). #922 interns it as the module type section's single entry, so
/// each `call.cap`/`call.dyn` carries the type index 0.
fn durgen_type_section() -> Vec<TypeEntry> {
    vec![TypeEntry::Func(FuncType {
        params: vec![ValType::I32],
        results: vec![ValType::I64],
    })]
}

// 128 KiB: the durable region needs `TEST_ARENA.end` (64 KiB), and a smaller window keeps the
// per-run commit footprint modest — the JIT commits a window per compile, and on a memory-tight
// Windows CI runner the cumulative commit of many compiles can hit the limit (os error 1455).
pub const SIZE_LOG2: u8 = 17;
pub const WINDOW: usize = 1 << SIZE_LOG2;

// Clock capability (type_id 2, op 0): `(i32) -> (i64)`, deterministic per host.
const CLOCK_TYPE_ID: u32 = 2;
const CLOCK_OP: u32 = 0;

/// A tiny xorshift-backed generator: consumes input bytes when available, falls back
/// to the PRNG when exhausted (same shape as `irgen::Gen`).
pub struct Gen {
    data: Vec<u8>,
    pos: usize,
    rng: u64,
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
        }
    }
    pub fn from_seed(seed: u64) -> Gen {
        Gen {
            data: Vec::new(),
            pos: 0,
            rng: seed | 1,
        }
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
    pub fn u64v(&mut self) -> u64 {
        let mut v = 0u64;
        for _ in 0..8 {
            v = (v << 8) | self.byte() as u64;
        }
        v
    }
    /// A value in `0..n` (0 if `n == 0`).
    fn below(&mut self, n: u32) -> u32 {
        if n == 0 {
            0
        } else {
            (self.u64v() % n as u64) as u32
        }
    }
}

/// A total i64 binary op (no `div`/`rem` → never traps), so a generated program always
/// runs to completion and the equivalence comparison is meaningful.
fn total_binop(g: &mut Gen) -> BinOp {
    match g.below(9) {
        0 => BinOp::Add,
        1 => BinOp::Sub,
        2 => BinOp::Mul,
        3 => BinOp::And,
        4 => BinOp::Or,
        5 => BinOp::Xor,
        6 => BinOp::Shl,
        7 => BinOp::ShrS,
        _ => BinOp::ShrU,
    }
}

/// What a generated function suspends on.
enum Suspend {
    /// Leaf: `npoints` sequential `call.cap`s to the clock (the deepest frame). `npoints`
    /// > 1 gives a single function multiple resume points (multi-arm `br_table`).
    Cap { npoints: u32 },
    /// Propagated: a single `call` to function `callee` (a deeper may-suspend function).
    Call(u32),
    /// Propagated **indirect** (R8): a `call.dyn` to `callee` through the natural table
    /// (slot i = func i). Every generated function is `(i32) -> (i64)`, so the signature-taint
    /// rule marks the site may-suspend, and the reloaded index re-selects the same instrumented
    /// callee on thaw. Exercises the indirect re-issue path (interp + cross-backend).
    Indirect(u32),
}

/// Append a few i64 consts / total binops to `insts`, tracking value indices in
/// `i64_vals` / `next`. Used for both the prefix and the inter-/post-suspend suffixes.
fn gen_straightline(
    g: &mut Gen,
    insts: &mut Vec<Inst>,
    i64_vals: &mut Vec<u32>,
    next: &mut u32,
    acc: u32,
) {
    for _ in 0..g.below(4) {
        let b = if i64_vals.len() < 2 || g.below(2) == 0 {
            insts.push(Inst::ConstI64(g.u64v() as i64));
            let c = *next;
            *next += 1;
            i64_vals.push(c);
            c
        } else {
            let x = i64_vals[g.below(i64_vals.len() as u32) as usize];
            // #1300 Phase 2: a third of the operands first take a conversion round trip, so the
            // shadow frame spills/reloads converted scalars (i32 / f64 intermediates) too.
            if g.below(3) == 0 {
                conv_roundtrip(g, insts, next, x)
            } else {
                x
            }
        };
        insts.push(Inst::IntBin {
            ty: IntTy::I64,
            op: total_binop(g),
            a: acc,
            b,
        });
        let r = *next;
        *next += 1;
        i64_vals.push(r);
    }
}

/// #1300 Phase 2 (item 3): a **total, trap-free** conversion chain over the i64 `x` that yields an
/// i64 again — wrap + extend, reinterpret through f64 and back, or int→float + saturating
/// float→int — so a generated prefix exercises every conversion family the transform now types
/// without ever trapping (the equivalence property needs the program to run to completion).
fn conv_roundtrip(g: &mut Gen, insts: &mut Vec<Inst>, next: &mut u32, x: u32) -> u32 {
    let mid = *next;
    *next += 1;
    let out = *next;
    *next += 1;
    match g.below(3) {
        0 => {
            insts.push(Inst::Convert {
                op: ConvOp::WrapI64,
                a: x,
            });
            insts.push(Inst::Convert {
                op: if g.below(2) == 0 {
                    ConvOp::ExtendI32S
                } else {
                    ConvOp::ExtendI32U
                },
                a: mid,
            });
        }
        1 => {
            insts.push(Inst::Cast {
                op: CastOp::ReinterpI64F64,
                a: x,
            });
            insts.push(Inst::Cast {
                op: CastOp::ReinterpF64I64,
                a: mid,
            });
        }
        _ => {
            insts.push(Inst::IToFConv {
                op: IToF::I64F64S,
                a: x,
            });
            insts.push(Inst::FToISat {
                op: FToI::F64I64S,
                a: mid,
            });
        }
    }
    out
}

/// Append the suspend op(s) + their folding/suffix to `insts`, given the handle at value
/// index 0 and a starting accumulator `acc`. Returns the final accumulator. Each op's i64
/// result is folded into `acc`, so every saved/reloaded value is exercised.
fn emit_suspend_body(
    g: &mut Gen,
    suspend: &Suspend,
    insts: &mut Vec<Inst>,
    i64_vals: &mut Vec<u32>,
    next: &mut u32,
    mut acc: u32,
) -> u32 {
    match *suspend {
        Suspend::Cap { npoints } => {
            for _ in 0..npoints {
                // #1300 Phase 2 (v128 half): a third of the points keep a **vector** live across the
                // suspend — `i64x2.splat acc` before the call, a lane extracted after it and folded
                // in — so the shadow frame spills/reloads a 16-byte slot on every backend.
                let vec_across = if g.below(3) == 0 {
                    insts.push(Inst::Splat {
                        shape: VShape::I64x2,
                        a: acc,
                    });
                    let v = *next;
                    *next += 1;
                    Some(v)
                } else {
                    None
                };
                insts.push(Inst::ConstI32(g.u64v() as i32)); // the i32 clock arg
                let arg = *next;
                *next += 1;
                insts.push(Inst::CapCall(Box::new(temen_ir::CapCall {
                    type_id: CLOCK_TYPE_ID,
                    op: CLOCK_OP,
                    sig: 0, // #922: interned (i32)->(i64) at type-section index 0
                    handle: 0,
                    args: vec![arg].into(),
                })));
                let cap_result = *next;
                *next += 1;
                i64_vals.push(cap_result);
                insts.push(Inst::IntBin {
                    ty: IntTy::I64,
                    op: total_binop(g),
                    a: acc,
                    b: cap_result,
                });
                acc = *next;
                *next += 1;
                i64_vals.push(acc);
                if let Some(v) = vec_across {
                    insts.push(Inst::ExtractLane {
                        shape: VShape::I64x2,
                        lane: g.below(2) as u8,
                        signed: false,
                        a: v,
                    });
                    let lane = *next;
                    *next += 1;
                    insts.push(Inst::IntBin {
                        ty: IntTy::I64,
                        op: BinOp::Xor,
                        a: acc,
                        b: lane,
                    });
                    acc = *next;
                    *next += 1;
                    i64_vals.push(acc);
                }
                gen_straightline(g, insts, i64_vals, next, acc);
                acc = *i64_vals.last().unwrap();
            }
        }
        Suspend::Call(callee) => {
            insts.push(Inst::Call {
                func: callee,
                args: vec![0].into(),
            }); // pass the handle down
            let call_result = *next;
            *next += 1;
            i64_vals.push(call_result);
            insts.push(Inst::IntBin {
                ty: IntTy::I64,
                op: total_binop(g),
                a: acc,
                b: call_result,
            });
            acc = *next;
            *next += 1;
            i64_vals.push(acc);
            gen_straightline(g, insts, i64_vals, next, acc);
            acc = *i64_vals.last().unwrap();
        }
        Suspend::Indirect(callee) => {
            insts.push(Inst::ConstI32(callee as i32)); // funcref: natural table slot = func index
            let idx = *next;
            *next += 1;
            insts.push(Inst::CallIndirect(Box::new(temen_ir::CallIndirect {
                ty: 0, // #922: interned (i32)->(i64) at type-section index 0
                idx,
                args: vec![0].into(), // pass the handle down
            })));
            let call_result = *next;
            *next += 1;
            i64_vals.push(call_result);
            insts.push(Inst::IntBin {
                ty: IntTy::I64,
                op: total_binop(g),
                a: acc,
                b: call_result,
            });
            acc = *next;
            *next += 1;
            i64_vals.push(acc);
            gen_straightline(g, insts, i64_vals, next, acc);
            acc = *i64_vals.last().unwrap();
        }
    }
    acc
}

/// Build one `func (i32) -> (i64)`. The single param `v0` is the clock handle, threaded as
/// the call/`call.cap` argument. When `split`, the prefix lands in the entry block and the
/// suspend body in a *non-entry* block (reached by an unconditional branch carrying the
/// handle + accumulator as block params) — exercising the multi-block transform: the live
/// values cross as branch args and must be spilled/reloaded, not recovered from the entry.
fn gen_func(g: &mut Gen, suspend: Suspend, split: bool) -> Func {
    if !split {
        let mut insts: Vec<Inst> = Vec::new();
        let mut i64_vals: Vec<u32> = Vec::new();
        let mut next: u32 = 1; // v0 is the i32 handle param
        insts.push(Inst::ConstI64(g.u64v() as i64)); // seed the accumulator
        let mut acc = 1;
        next += 1;
        i64_vals.push(acc);
        gen_straightline(g, &mut insts, &mut i64_vals, &mut next, acc);
        acc = *i64_vals.last().unwrap();
        acc = emit_suspend_body(g, &suspend, &mut insts, &mut i64_vals, &mut next, acc);
        return Func {
            params: vec![ValType::I32],
            results: vec![ValType::I64],
            blocks: vec![Block {
                parent: 0,
                captures: vec![],
                params: vec![ValType::I32],
                insts,
                term: Terminator::Return(vec![acc]),
            }],
        };
    }

    // Entry block: prefix → accumulator, then branch to block1 carrying [handle, acc].
    let mut b0: Vec<Inst> = Vec::new();
    let mut i64_vals = vec![1u32];
    let mut next = 2u32; // v0 = handle param, v1 = the seed const below
    b0.push(Inst::ConstI64(g.u64v() as i64));
    let mut acc = 1u32;
    gen_straightline(g, &mut b0, &mut i64_vals, &mut next, acc);
    acc = *i64_vals.last().unwrap();
    let entry = Block {
        parent: 0,
        captures: vec![],
        params: vec![ValType::I32],
        insts: b0,
        term: Terminator::Br {
            target: 1,
            args: vec![0, acc],
        },
    };

    // block1(handle: i32, acc: i64): the suspend body, then return. Value indices restart:
    // v0 = handle, v1 = acc.
    let mut b1: Vec<Inst> = Vec::new();
    let mut i64_vals = vec![1u32];
    let mut next = 2u32;
    let acc1 = emit_suspend_body(g, &suspend, &mut b1, &mut i64_vals, &mut next, 1);
    let body = Block {
        parent: 0,
        captures: vec![],
        params: vec![ValType::I32, ValType::I64],
        insts: b1,
        term: Terminator::Return(vec![acc1]),
    };

    Func {
        params: vec![ValType::I32],
        results: vec![ValType::I64],
        blocks: vec![entry, body],
    }
}

/// Build an in-scope durable module: a call chain `func0 → func1 → … → leaf`, of a
/// randomized depth `1..=4`. Every wrapper propagates the suspend through a `call`; only
/// the deepest function holds the `call.cap`(s) — `1..=3` of them, so the leaf exercises
/// multiple resume points. At depth 1 / one point this is the original single-frame shape.
pub fn gen_module(g: &mut Gen) -> Module {
    let depth = 1 + g.below(4); // 1..=4 stacked frames
    let leaf_points = 1 + g.below(3); // 1..=3 resume points in the leaf
    let funcs: Vec<Func> = (0..depth)
        .map(|i| {
            let suspend = if i == depth - 1 {
                Suspend::Cap {
                    npoints: leaf_points,
                }
            } else if g.below(2) == 0 {
                Suspend::Call(i + 1)
            } else {
                // R8: dispatch this link through the natural table instead of a direct call, so
                // chains mix direct and indirect propagated frames.
                Suspend::Indirect(i + 1)
            };
            // ~half the functions split their body across two blocks, so the suspend op
            // lands in a non-entry block (multi-block segmentation + branch remapping).
            let split = g.below(2) == 0;
            gen_func(g, suspend, split)
        })
        .collect();

    Module {
        data_ptrs: Vec::new(),
        data_funcrefs: Vec::new(),
        data_funcref_slots: Vec::new(),
        tls: Vec::new(),
        funcs,
        memory: Some(Memory {
            size_log2: SIZE_LOG2,
        }),
        data: Vec::new(),
        imports: Vec::new(),
        exports: Vec::new(),
        data_exports: Vec::new(),
        impl_exports: Vec::new(),
        types: durgen_type_section(),
        debug_info: None,
    }
}

/// Build an in-scope module with a **poll-free loop ahead of the `call.cap`** — exercising the
/// Phase-4 Slice A loop-header back-edge poll (`SuspendKind::LoopHeader`). `block1` is a loop header
/// (a back-edge target) whose body is pure compute (consts + total binops + an `i+1 < trip`
/// counter), so the only freeze site inside it is the inserted header poll; the `call.cap` lands in
/// `block2` *after* the loop, so a freeze-from-start lands on the header poll first. The handle is a
/// loop-carried block param (an `i32` spilled/reloaded across the header), so this also covers
/// mixed-type header-param spilling. Oracle: `seed (op step)×trip`, then folded with the clock.
pub fn gen_loop_module(g: &mut Gen) -> Module {
    let trip = 1 + g.below(8) as i64; // 1..=8 bounded iterations (poll-free, always terminates)
    let seed = g.u64v() as i64;
    let step = g.u64v() as i64;
    let body_op = total_binop(g);
    let fold_op = total_binop(g);
    let clock_arg = g.u64v() as i32;

    // block0(v0: i32 handle): seed the accumulator + counter, enter the loop carrying the handle.
    let b0 = Block {
        parent: 0,
        captures: vec![],
        params: vec![ValType::I32],
        insts: vec![
            Inst::ConstI64(seed), // v1 = acc
            Inst::ConstI64(0),    // v2 = i
        ],
        term: Terminator::Br {
            target: 1,
            args: vec![0, 1, 2], // [handle, acc, i]
        },
    };

    // block1(v0: i32, v1: i64 acc, v2: i64 i): poll-free body; back-edge to self or exit.
    let b1 = Block {
        parent: 0,
        captures: vec![],
        params: vec![ValType::I32, ValType::I64, ValType::I64],
        insts: vec![
            Inst::ConstI64(step), // v3
            Inst::IntBin {
                ty: IntTy::I64,
                op: body_op,
                a: 1,
                b: 3,
            }, // v4 = acc `op` step
            Inst::ConstI64(1),    // v5
            Inst::IntBin {
                ty: IntTy::I64,
                op: BinOp::Add,
                a: 2,
                b: 5,
            }, // v6 = i + 1
            Inst::ConstI64(trip), // v7
            Inst::IntCmp {
                ty: IntTy::I64,
                op: CmpOp::LtS,
                a: 6,
                b: 7,
            }, // v8 = (i+1) < trip
        ],
        term: Terminator::BrIf {
            cond: 8,
            then_blk: 1,
            then_args: vec![0, 4, 6], // continue: [handle, acc', i']
            else_blk: 2,
            else_args: vec![0, 4], // exit: [handle, acc']
        },
    };

    // block2(v0: i32 handle, v1: i64 acc): the `call.cap` after the loop, folded into the result.
    let b2 = Block {
        parent: 0,
        captures: vec![],
        params: vec![ValType::I32, ValType::I64],
        insts: vec![
            Inst::ConstI32(clock_arg), // v2 = the i32 clock arg
            Inst::CapCall(Box::new(temen_ir::CapCall {
                type_id: CLOCK_TYPE_ID,
                op: CLOCK_OP,
                sig: 0,    // #922: interned (i32)->(i64) at type-section index 0
                handle: 0, // v0
                args: vec![2].into(),
            })), // v3 = clock
            Inst::IntBin {
                ty: IntTy::I64,
                op: fold_op,
                a: 1,
                b: 3,
            }, // v4 = acc `op` clock
        ],
        term: Terminator::Return(vec![4]),
    };

    Module {
        data_ptrs: Vec::new(),
        data_funcrefs: Vec::new(),
        data_funcref_slots: Vec::new(),
        tls: Vec::new(),
        funcs: vec![Func {
            params: vec![ValType::I32],
            results: vec![ValType::I64],
            blocks: vec![b0, b1, b2],
        }],
        memory: Some(Memory {
            size_log2: SIZE_LOG2,
        }),
        data: Vec::new(),
        imports: Vec::new(),
        exports: Vec::new(),
        data_exports: Vec::new(),
        impl_exports: Vec::new(),
        types: durgen_type_section(),
        debug_info: None,
    }
}

// ---- Fiber generator + freeze/thaw property ----
//
// A fiber'd module: a root taking `(clk: i32) -> (i64)` that creates one fiber and resumes it
// `S+1` times, calling the clock cap once immediately after resume #1 while the fiber is parked
// so `FreezeClockCap` triggers a mid-run freeze with a live parked fiber.

/// The fiber `(i64 sp, i64 arg) -> (i64)`: suspend `S` times, folding `arg` in each round (so it is
/// live across all of them), then return.
fn gen_fiber_func(g: &mut Gen, suspends: u32) -> Func {
    let arg = 1u32; // v1 — kept live to the end
    let mut insts: Vec<Inst> = Vec::new();
    let mut next = 2u32; // v0 = sp, v1 = arg
    insts.push(Inst::ConstI64(g.u64v() as i64));
    let c0 = next;
    next += 1;
    insts.push(Inst::IntBin {
        ty: IntTy::I64,
        op: total_binop(g),
        a: c0,
        b: arg,
    });
    let mut acc = next;
    next += 1;
    for _ in 0..suspends {
        insts.push(Inst::Suspend { value: acc });
        let r = next; // the next resume's delivered value
        next += 1;
        insts.push(Inst::IntBin {
            ty: IntTy::I64,
            op: total_binop(g),
            a: r,
            b: arg, // re-use `arg` → it stays live across this suspend
        });
        acc = next;
        next += 1;
    }
    insts.push(Inst::ConstI64(g.u64v() as i64));
    let cf = next;
    next += 1;
    insts.push(Inst::IntBin {
        ty: IntTy::I64,
        op: total_binop(g),
        a: acc,
        b: cf,
    });
    let ret = next;
    Func {
        params: vec![ValType::I64, ValType::I64],
        results: vec![ValType::I64],
        blocks: vec![Block {
            parent: 0,
            captures: vec![],
            params: vec![ValType::I64, ValType::I64],
            insts,
            term: Terminator::Return(vec![ret]),
        }],
    }
}

/// The root `(i32) -> (i64)`: create fiber (func 1), resume it `S+1` times threading the handle,
/// issue a clock `call.cap` immediately after resume #1 while the fiber is parked, and fold every
/// delivered value plus the clock result.
fn gen_fiber_root(g: &mut Gen, suspends: u32) -> Func {
    let clk = 0u32; // v0 = clock handle
    let resumes = suspends + 1;
    let mut insts: Vec<Inst> = Vec::new();
    let mut next = 1u32;
    insts.push(Inst::RefFunc { func: 1 });
    let vf = next;
    next += 1;
    insts.push(Inst::ConstI64(4096));
    let vsp = next;
    next += 1;
    insts.push(Inst::ContNew {
        func: vf,
        arg0: vsp,
    });
    let k = next;
    next += 1;
    let mut vals: Vec<u32> = Vec::new();
    for i in 0..resumes {
        insts.push(Inst::ConstI64(g.u64v() as i64));
        let a = next;
        next += 1;
        insts.push(Inst::ContResume {
            k,
            arg: a,
            block: false,
        });
        next += 1; // status (i32)
        let val = next; // delivered value (i64)
        next += 1;
        vals.push(val);
        if i == 0 {
            // Fiber is now parked after its first suspend: call clock to trigger freeze.
            insts.push(Inst::ConstI32(0));
            let arg0 = next;
            next += 1;
            insts.push(Inst::CapCall(Box::new(temen_ir::CapCall {
                type_id: CLOCK_TYPE_ID,
                op: CLOCK_OP,
                sig: 0,
                handle: clk,
                args: vec![arg0].into(),
            })));
            vals.push(next);
            next += 1;
        }
    }
    let mut acc = vals[0];
    for &v in &vals[1..] {
        insts.push(Inst::IntBin {
            ty: IntTy::I64,
            op: total_binop(g),
            a: acc,
            b: v,
        });
        acc = next;
        next += 1;
    }
    Func {
        params: vec![ValType::I32],
        results: vec![ValType::I64],
        blocks: vec![Block {
            parent: 0,
            captures: vec![],
            params: vec![ValType::I32],
            insts,
            term: Terminator::Return(vec![acc]),
        }],
    }
}

/// A fiber'd module: `[root, fiber]`, fiber suspends `1..=3` times.
pub fn gen_fiber_module(g: &mut Gen) -> Module {
    let suspends = 1 + g.below(3); // 1..=3
    Module {
        data_ptrs: Vec::new(),
        data_funcrefs: Vec::new(),
        data_funcref_slots: Vec::new(),
        tls: Vec::new(),
        funcs: vec![gen_fiber_root(g, suspends), gen_fiber_func(g, suspends)],
        memory: Some(Memory {
            size_log2: SIZE_LOG2,
        }),
        data: Vec::new(),
        imports: Vec::new(),
        exports: Vec::new(),
        data_exports: Vec::new(),
        impl_exports: Vec::new(),
        types: durgen_type_section(),
        debug_info: None,
    }
}

/// Single-fiber canonical `FrameSnap` freeze/thaw property: freeze while the fiber is parked,
/// assert the snapshot encodes 1 live fiber, and verify thawing reproduces the uninterrupted run.
pub fn fuzz_fiber_one(g: &mut Gen) {
    let m = gen_fiber_module(g);
    let clock_v = g.u64v() as i64;
    temen_verify::verify_module(&m).expect("generated fiber IR must verify");
    let digest = module_digest(&m);

    // (1) Uninterrupted baseline.
    let (r_base, _, _) = dg_run(&m, digest, clock_v, None, false);
    let base = r_base.expect("generated fiber programs are trap-free");

    // (2) Freeze while the fiber is parked (clock call #0 after resume #1).
    let (r_freeze, clock_after, out) = dg_run(&m, digest, clock_v, Some(0), false);
    assert!(r_freeze.is_ok(), "freeze returns cleanly, not a trap");
    let snap = out.snapshot.expect("freeze snapshot");
    let art = decode_runtime_artifact(&snap).expect("decode fiber snapshot");
    assert_eq!(art.fibers.len(), 1, "the single parked fiber was captured");

    // (3) Thaw on a fresh runtime with continued clock: must equal the uninterrupted run.
    let r_thaw = dg_thaw(&m, digest, clock_after, &snap);
    assert_eq!(
        r_thaw,
        Ok(base),
        "thawed fiber run must equal the uninterrupted run"
    );
}

// ---- Recycling churn generator + freeze/thaw property ----
//
// A fiber'd module that **recycles a slot before freezing**: the root creates + finishes
// `throwaways` (1..=3) fibers — each reuses the lowest free slot (slot 0) and returns without
// suspending, bumping that slot's generation — so the *next* `cont.new` lands the real fiber B in
// slot 0 at generation `throwaways`. Immediately after B's first suspend, the root calls the clock
// cap, triggering a freeze with recycled (generation > 0) fiber B parked in slot 0.

/// A generated recycling-churn module plus the expected generation of the parked fiber.
pub struct RecycleModule {
    pub module: Module,
    /// B's slot generation at the freeze (== `throwaways`): slot 0 was recycled that many times.
    pub generation: u64,
}

/// The root for a recycling-churn module `(i32) -> (i64)`: create+finish `throwaways` fibers
/// (func 2), then create + resume the real fiber B (func 1) `suspends + 1` times, calling the
/// clock cap right after resume #1 while B is parked in recycled slot 0.
fn gen_recycle_root(g: &mut Gen, throwaways: u32, suspends: u32) -> Func {
    let clk = 0u32; // v0 = clock handle
    let mut insts: Vec<Inst> = Vec::new();
    let mut next = 1u32;
    insts.push(Inst::RefFunc { func: 2 }); // A: finishes immediately (recycles its slot)
    let v_fa = next;
    next += 1;
    insts.push(Inst::RefFunc { func: 1 }); // B: the real fiber
    let v_fb = next;
    next += 1;
    insts.push(Inst::ConstI64(4096));
    let v_sp = next;
    next += 1;

    let mut vals: Vec<u32> = Vec::new();
    // Throwaway cycles: each creates A in the lowest free slot (slot 0) and resumes it once; A
    // returns without suspending, so the slot frees and its generation bumps before the next cycle.
    for _ in 0..throwaways {
        insts.push(Inst::ContNew {
            func: v_fa,
            arg0: v_sp,
        });
        let k = next;
        next += 1;
        insts.push(Inst::ConstI64(g.u64v() as i64));
        let a = next;
        next += 1;
        insts.push(Inst::ContResume {
            k,
            arg: a,
            block: false,
        });
        next += 1; // status (i32)
        let val = next; // delivered value (A's return)
        next += 1;
        vals.push(val);
    }
    // The real fiber B reuses slot 0 at generation `throwaways`; resume it `suspends + 1` times.
    insts.push(Inst::ContNew {
        func: v_fb,
        arg0: v_sp,
    });
    let kb = next;
    next += 1;
    for i in 0..(suspends + 1) {
        insts.push(Inst::ConstI64(g.u64v() as i64));
        let a = next;
        next += 1;
        insts.push(Inst::ContResume {
            k: kb,
            arg: a,
            block: false,
        });
        next += 1; // status (i32)
        let val = next; // delivered value (i64)
        next += 1;
        vals.push(val);
        if i == 0 {
            // B is now parked in recycled slot 0 at generation `throwaways`.
            insts.push(Inst::ConstI32(0));
            let arg0 = next;
            next += 1;
            insts.push(Inst::CapCall(Box::new(temen_ir::CapCall {
                type_id: CLOCK_TYPE_ID,
                op: CLOCK_OP,
                sig: 0,
                handle: clk,
                args: vec![arg0].into(),
            })));
            vals.push(next);
            next += 1;
        }
    }
    // Sum every delivered value (kept live across all the resumes).
    let mut acc = vals[0];
    for &v in &vals[1..] {
        insts.push(Inst::IntBin {
            ty: IntTy::I64,
            op: total_binop(g),
            a: acc,
            b: v,
        });
        acc = next;
        next += 1;
    }
    Func {
        params: vec![ValType::I32],
        results: vec![ValType::I64],
        blocks: vec![Block {
            parent: 0,
            captures: vec![],
            params: vec![ValType::I32],
            insts,
            term: Terminator::Return(vec![acc]),
        }],
    }
}

/// A recycling-churn module `[root, fiberB, fiberA]` (B suspends `1..=3` times; the slot is
/// recycled `1..=3` times first), with the expected generation of B.
pub fn gen_recycle_fiber_module(g: &mut Gen) -> RecycleModule {
    let throwaways = 1 + g.below(3); // 1..=3 recycle cycles → B lands at generation `throwaways`
    let suspends = 1 + g.below(3); // 1..=3 (B's suspend count)
    let root = gen_recycle_root(g, throwaways, suspends);
    let fiber_b = gen_fiber_func(g, suspends); // func 1
    let fiber_a = gen_fiber_func(g, 0); // func 2: zero suspends ⇒ finishes immediately
    RecycleModule {
        module: Module {
            data_ptrs: Vec::new(),
            data_funcrefs: Vec::new(),
            data_funcref_slots: Vec::new(),
            tls: Vec::new(),
            funcs: vec![root, fiber_b, fiber_a],
            memory: Some(Memory {
                size_log2: SIZE_LOG2,
            }),
            data: Vec::new(),
            imports: Vec::new(),
            exports: Vec::new(),
            data_exports: Vec::new(),
            impl_exports: Vec::new(),
            types: durgen_type_section(),
            debug_info: None,
        },
        generation: throwaways as u64,
    }
}

/// The recycling freeze/thaw property: a slot is recycled to generation `throwaways`, the real
/// fiber reuses it, a mid-run freeze captures that recycled (generation > 0) parked fiber in the
/// canonical snapshot, and thawing reproduces the uninterrupted run.
pub fn fuzz_recycle_fiber_one(g: &mut Gen) {
    let RecycleModule {
        module: m,
        generation,
    } = gen_recycle_fiber_module(g);
    let clock_v = g.u64v() as i64;
    temen_verify::verify_module(&m).expect("generated recycling IR must verify");
    let digest = module_digest(&m);

    // (1) Uninterrupted baseline.
    let (r_base, _, _) = dg_run(&m, digest, clock_v, None, false);
    let base = r_base.expect("generated recycling programs are trap-free");

    // (2) Freeze mid-run while recycled fiber B is parked in slot 0.
    let (r_freeze, clock_after, out) = dg_run(&m, digest, clock_v, Some(0), false);
    assert!(r_freeze.is_ok(), "freeze returns cleanly, not a trap");
    let snap = out.snapshot.expect("freeze snapshot");
    let art = decode_runtime_artifact(&snap).expect("decode recycle snapshot");
    assert_eq!(art.fibers.len(), 1, "the recycled fiber B was captured");
    assert_eq!(
        (art.fibers[0].slot, art.fibers[0].gen),
        (0, generation as u32),
        "B = recycled slot 0 at the bumped generation"
    );

    // (3) Thaw on a fresh runtime with continued clock: equals baseline.
    let r_thaw = dg_thaw(&m, digest, clock_after, &snap);
    assert_eq!(
        r_thaw,
        Ok(base),
        "thawed recycled-fiber run must equal the uninterrupted run"
    );
}

/// `gen_module` call-chain round-trip property.
pub fn fuzz_one(g: &mut Gen) {
    let m = gen_module(g);
    let clock_v = g.u64v() as i64;
    check_roundtrip(&m, clock_v, false);
}

/// `gen_loop_module` poll-free-loop round-trip property: freeze-from-start lands on the
/// back-edge poll, and thaw re-enters the loop body.
pub fn fuzz_loop_one(g: &mut Gen) {
    let m = gen_loop_module(g);
    let clock_v = g.u64v() as i64;
    check_roundtrip(&m, clock_v, true);
}

/// Shared freeze/thaw round-trip property over an un-instrumented module: freeze captures a
/// canonical `FrameSnap` artifact, and thaw on a continued-clock host equals the uninterrupted run.
fn check_roundtrip(m: &Module, clock_v: i64, freeze_from_start: bool) {
    temen_verify::verify_module(m).expect("generated IR must verify");
    let digest = module_digest(m);
    let freeze_on_call = if freeze_from_start { None } else { Some(0) };

    // (1) Uninterrupted baseline.
    let (r_base, _, _) = dg_run(m, digest, clock_v, None, false);
    let base = r_base.expect("generated programs are trap-free");

    // (2) Freeze.
    let (r_freeze, clock_after, out) =
        dg_run(m, digest, clock_v, freeze_on_call, freeze_from_start);
    assert!(r_freeze.is_ok(), "freeze returns cleanly, not a trap");
    let snap = out.snapshot.expect("freeze snapshot");
    let art = decode_runtime_artifact(&snap).expect("decode snapshot");
    assert!(art.has_frames(), "snapshot carries canonical FrameSnap");

    // (3) Thaw on a fresh host whose clock continues from the freeze.
    let r_thaw = dg_thaw(m, digest, clock_after, &snap);
    assert_eq!(
        r_thaw,
        Ok(base),
        "thawed run must equal the uninterrupted run"
    );
}
