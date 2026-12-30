//! The **op catalog**: the full mnemonic fan-out (`i32.add`, `f64.sqrt`, `i8x16.add`, …), each
//! paired with a minimal verifiable [`Module`] that exercises it. One enumeration serves both the
//! rendered matrix ([`super::render_markdown`]) and the conformance pin (`tests/conformance.rs`), so
//! the row set and the tested set can never drift apart.
//!
//! Mnemonics are formed from `temen-ir`'s own sub-op vocabulary (`.name()`/`.prefix()`/`.sig()`), the
//! same source the text printer uses — so a renamed op renames its catalog row automatically.
//!
//! **Granularity note.** Rows fan out over the *semantic* immediates (type prefix, sub-op, lane
//! shape). The memory-access `align` hint and the load/store/rmw/cmpxchg atomic `Ordering` (both
//! write-only — every backend executed seq-cst regardless; DESIGN §12) left the wire at the wire
//! rev, so there is nothing left to collapse for them. `AtomicFence` keeps its `Ordering`, but it
//! is not fanned out (all orderings share support/result).

use temen_ir::*;

/// What a catalogued row classifies — an instruction or a block terminator.
#[derive(Clone, Debug)]
pub enum Focus {
    Inst(Inst),
    Term(Terminator),
}

/// One catalogued op: its mnemonic, family, the [`Focus`] the matrix classifies, and a minimal
/// verifiable module exercising it (entry = function [`Op::entry`]).
#[derive(Clone, Debug)]
pub struct Op {
    pub mnemonic: String,
    pub family: &'static str,
    pub focus: Focus,
    /// `(type_id, op)` when `focus` is `Focus::Inst(Inst::CapCall { .. })` (carried separately
    /// because `Inst::CapCall` indexes `Func::cap_calls` and placeholder rows carry an empty
    /// module).
    pub cap_call: Option<(u32, u32)>,
    pub module: Module,
    pub entry: FuncIdx,
    /// `Some(reason)` ⇒ the conformance test does not auto-synthesize a backend check for this op —
    /// its support is target-conditional (fibers/threads/`setjmp` need the x86-64-unix substrate) or
    /// needs host wiring the differential harnesses already exercise (cap/import/export ops). The row
    /// still appears in the matrix with its manifest classification; only the end-to-end pin is
    /// skipped. Kept explicit and visible so the coverage gap is auditable, never silent.
    pub conf_skip: Option<&'static str>,
}

impl Op {
    /// The four-backend classification for this row (from the manifest).
    pub fn cells(&self) -> [super::Cell; 4] {
        match (&self.focus, self.cap_call) {
            (Focus::Inst(Inst::CapCall { .. }), Some((type_id, op))) => {
                super::parity_capcall(type_id, op)
            }
            (Focus::Inst(i), _) => super::parity(i),
            (Focus::Term(t), _) => super::parity_term(t),
        }
    }
}

// ---- minimal-module builders --------------------------------------------------------------------

const MEM: Memory = Memory { size_log2: 16 };

fn func_ret(params: Vec<ValType>, results: Vec<ValType>, insts: &[Inst], ret: &[ValIdx]) -> Func {
    let mut f = Func::new(params.clone(), results);
    let term = f.ret(ret);
    f.push_block(0, &params, insts, term);
    f
}

fn func_term(
    params: Vec<ValType>,
    results: Vec<ValType>,
    insts: &[Inst],
    term: Terminator,
) -> Func {
    let mut f = Func::new(params.clone(), results);
    f.push_block(0, &params, insts, term);
    f
}

fn module1(f: Func, memory: bool) -> Module {
    let mut m = Module {
        funcs: vec![f],
        memory: memory.then_some(MEM),
        ..Module::default()
    };
    m.shift_blocks_to_flat();
    m
}

/// A self-contained unit: block params feed `inst`'s operands (which reference `v0..`), and the op's
/// results (if any) are returned. `memory` declares a window for memory/atomic ops.
fn unit(operands: &[ValType], inst: Inst, results: &[ValType], memory: bool) -> Module {
    let n = operands.len() as ValIdx;
    let ret: Vec<ValIdx> = (0..results.len() as ValIdx).map(|k| n + k).collect();
    module1(
        func_ret(operands.to_vec(), results.to_vec(), &[inst], &ret),
        memory,
    )
}

// ---- mnemonic helpers ---------------------------------------------------------------------------

fn widen_suffix(op: VWidenOp) -> &'static str {
    match op {
        VWidenOp::LowS => "low_s",
        VWidenOp::LowU => "low_u",
        VWidenOp::HighS => "high_s",
        VWidenOp::HighU => "high_u",
    }
}

// ---- the catalog --------------------------------------------------------------------------------

/// Build the full catalog. Order is family-grouped, matching the rendered matrix's sections.
pub fn catalog() -> Vec<Op> {
    let mut ops = Vec::new();
    scalar_int(&mut ops);
    scalar_float(&mut ops);
    conversions(&mut ops);
    memory(&mut ops);
    atomics(&mut ops);
    simd(&mut ops);
    control_and_calls(&mut ops);
    caps_and_reflection(&mut ops);
    process(&mut ops);
    fibers_threads(&mut ops);
    terminators(&mut ops);
    ops
}

fn push(ops: &mut Vec<Op>, mnemonic: String, family: &'static str, inst: Inst, module: Module) {
    ops.push(Op {
        mnemonic,
        family,
        focus: Focus::Inst(inst),
        cap_call: None,
        module,
        entry: 0,
        conf_skip: None,
    });
}

fn push_skip(
    ops: &mut Vec<Op>,
    mnemonic: String,
    family: &'static str,
    inst: Inst,
    module: Module,
    reason: &'static str,
) {
    ops.push(Op {
        mnemonic,
        family,
        focus: Focus::Inst(inst),
        cap_call: None,
        module,
        entry: 0,
        conf_skip: Some(reason),
    });
}

fn scalar_int(ops: &mut Vec<Op>) {
    const FAM: &str = "scalar integer";
    for ty in [IntTy::I32, IntTy::I64] {
        let t = ty.val();
        push(
            ops,
            format!("{}.const", ty.prefix()),
            FAM,
            if ty == IntTy::I32 {
                Inst::ConstI32(0)
            } else {
                Inst::ConstI64(0)
            },
            unit(
                &[],
                if ty == IntTy::I32 {
                    Inst::ConstI32(0)
                } else {
                    Inst::ConstI64(0)
                },
                &[t],
                false,
            ),
        );
        for op in BinOp::ALL {
            let i = Inst::IntBin { ty, op, a: 0, b: 1 };
            push(
                ops,
                format!("{}.{}", ty.prefix(), op.name()),
                FAM,
                i,
                unit(&[t, t], i, &[t], false),
            );
        }
        for op in CmpOp::ALL {
            let i = Inst::IntCmp { ty, op, a: 0, b: 1 };
            push(
                ops,
                format!("{}.{}", ty.prefix(), op.name()),
                FAM,
                i,
                unit(&[t, t], i, &[ValType::I32], false),
            );
        }
        // The immediate forms (#2585): the right operand is a constant the op carries. 3 divides
        // without trapping.
        for op in BinOp::ALL {
            let i = Inst::IntBinImm {
                ty,
                op,
                a: 0,
                imm: 3,
            };
            push(
                ops,
                format!("{}.{} imm", ty.prefix(), op.name()),
                FAM,
                i,
                unit(&[t], i, &[t], false),
            );
        }
        for op in CmpOp::ALL {
            let i = Inst::IntCmpImm {
                ty,
                op,
                a: 0,
                imm: 3,
            };
            push(
                ops,
                format!("{}.{} imm", ty.prefix(), op.name()),
                FAM,
                i,
                unit(&[t], i, &[ValType::I32], false),
            );
        }
        for op in IntUnOp::ALL {
            let i = Inst::IntUn { ty, op, a: 0 };
            push(
                ops,
                format!("{}.{}", ty.prefix(), op.name()),
                FAM,
                i,
                unit(&[t], i, &[t], false),
            );
        }
    }
    // Scalar 64×64→128 wide integer arithmetic (#3528).
    for (name, signed) in [("i64.mul_wide_u", false), ("i64.mul_wide_s", true)] {
        let i = Inst::WideMul { signed, a: 0, b: 1 };
        push(
            ops,
            name.into(),
            FAM,
            i,
            unit(
                &[ValType::I64, ValType::I64],
                i,
                &[ValType::I64, ValType::I64],
                false,
            ),
        );
    }
    for (name, sub) in [("i64.add128", false), ("i64.sub128", true)] {
        let i = Inst::WideAddSub {
            sub,
            a_lo: 0,
            a_hi: 1,
            b_lo: 2,
            b_hi: 3,
        };
        push(
            ops,
            name.into(),
            FAM,
            i,
            unit(
                &[ValType::I64, ValType::I64, ValType::I64, ValType::I64],
                i,
                &[ValType::I64, ValType::I64],
                false,
            ),
        );
    }
    // Select is type-generic; enumerate the representative i32 form (support is shape-agnostic).
    let sel = Inst::Select {
        cond: 0,
        a: 1,
        b: 2,
    };
    push(
        ops,
        "select".into(),
        FAM,
        sel,
        unit(
            &[ValType::I32, ValType::I32, ValType::I32],
            sel,
            &[ValType::I32],
            false,
        ),
    );
}

fn scalar_float(ops: &mut Vec<Op>) {
    const FAM: &str = "scalar float";
    for ty in [FloatTy::F32, FloatTy::F64] {
        let t = ty.val();
        push(
            ops,
            format!("{}.const", ty.prefix()),
            FAM,
            if ty == FloatTy::F32 {
                Inst::ConstF32(0)
            } else {
                Inst::ConstF64(0)
            },
            unit(
                &[],
                if ty == FloatTy::F32 {
                    Inst::ConstF32(0)
                } else {
                    Inst::ConstF64(0)
                },
                &[t],
                false,
            ),
        );
        for op in FBinOp::ALL {
            let i = Inst::FBin { ty, op, a: 0, b: 1 };
            push(
                ops,
                format!("{}.{}", ty.prefix(), op.name()),
                FAM,
                i,
                unit(&[t, t], i, &[t], false),
            );
        }
        for op in FUnOp::ALL {
            let i = Inst::FUn { ty, op, a: 0 };
            push(
                ops,
                format!("{}.{}", ty.prefix(), op.name()),
                FAM,
                i,
                unit(&[t], i, &[t], false),
            );
        }
        for op in FCmpOp::ALL {
            let i = Inst::FCmp { ty, op, a: 0, b: 1 };
            push(
                ops,
                format!("{}.{}", ty.prefix(), op.name()),
                FAM,
                i,
                unit(&[t, t], i, &[ValType::I32], false),
            );
        }
        let fma = Inst::Fma {
            ty,
            a: 0,
            b: 1,
            c: 2,
        };
        push(
            ops,
            format!("{}.fma", ty.prefix()),
            FAM,
            fma,
            unit(&[t, t, t], fma, &[t], false),
        );
    }
}

fn conversions(ops: &mut Vec<Op>) {
    const FAM: &str = "conversions";
    for op in [ConvOp::ExtendI32S, ConvOp::ExtendI32U, ConvOp::WrapI64] {
        let (name, src, dst) = op.sig();
        let i = Inst::Convert { op, a: 0 };
        push(ops, name.into(), FAM, i, unit(&[src], i, &[dst], false));
    }
    for op in FToI::ALL {
        let (fty, ity, _) = op.parts();
        let sat = Inst::FToISat { op, a: 0 };
        push(
            ops,
            op.name().into(),
            FAM,
            sat,
            unit(&[fty.val()], sat, &[ity.val()], false),
        );
        let trap = Inst::FToITrap { op, a: 0 };
        push(
            ops,
            op.trap_name().into(),
            FAM,
            trap,
            unit(&[fty.val()], trap, &[ity.val()], false),
        );
    }
    for op in IToF::ALL {
        let (ity, fty, _) = op.parts();
        let i = Inst::IToFConv { op, a: 0 };
        push(
            ops,
            op.name().into(),
            FAM,
            i,
            unit(&[ity.val()], i, &[fty.val()], false),
        );
    }
    for op in CastOp::ALL {
        let (name, src, dst) = op.sig();
        let i = Inst::Cast { op, a: 0 };
        push(ops, name.into(), FAM, i, unit(&[src], i, &[dst], false));
    }
}

fn memory(ops: &mut Vec<Op>) {
    const FAM: &str = "memory";
    for op in LoadOp::ALL {
        if matches!(op, LoadOp::V128) {
            continue;
        }
        let (name, res, _, _) = op.info();
        let i = Inst::Load {
            op,
            addr: 0,
            offset: 0,
        };
        push(
            ops,
            name.into(),
            FAM,
            i,
            unit(&[ValType::I64], i, &[res], true),
        );
    }
    for op in StoreOp::ALL {
        if matches!(op, StoreOp::V128) {
            continue;
        }
        let (name, val, _) = op.info();
        let i = Inst::Store {
            op,
            addr: 0,
            value: 1,
            offset: 0,
        };
        push(
            ops,
            name.into(),
            FAM,
            i,
            unit(&[ValType::I64, val], i, &[], true),
        );
    }
    let i64 = ValType::I64;
    let copy = Inst::MemCopy {
        dst: 0,
        src: 1,
        len: 2,
    };
    push(
        ops,
        "mem.copy".into(),
        FAM,
        copy,
        unit(&[i64, i64, i64], copy, &[], true),
    );
    // `mem.fill`'s fill byte (`val`) is an i32, not i64.
    let fill = Inst::MemFill {
        dst: 0,
        val: 1,
        len: 2,
    };
    push(
        ops,
        "mem.fill".into(),
        FAM,
        fill,
        unit(&[i64, ValType::I32, i64], fill, &[], true),
    );
}

fn atomics(ops: &mut Vec<Op>) {
    const FAM: &str = "atomics";
    for ty in [IntTy::I32, IntTy::I64] {
        let t = ty.val();
        let load = Inst::AtomicLoad {
            ty,
            order: Ordering::SeqCst,
            addr: 0,
            offset: 0,
        };
        push(
            ops,
            format!("{}.atomic.load", ty.prefix()),
            FAM,
            load,
            unit(&[ValType::I64], load, &[t], true),
        );
        let store = Inst::AtomicStore {
            ty,
            order: Ordering::SeqCst,
            addr: 0,
            value: 1,
            offset: 0,
        };
        push(
            ops,
            format!("{}.atomic.store", ty.prefix()),
            FAM,
            store,
            unit(&[ValType::I64, t], store, &[], true),
        );
        for op in AtomicRmwOp::ALL {
            let i = Inst::AtomicRmw {
                ty,
                op,
                order: Ordering::SeqCst,
                addr: 0,
                value: 1,
                offset: 0,
            };
            push(
                ops,
                format!("{}.atomic.rmw.{}", ty.prefix(), op.name()),
                FAM,
                i,
                unit(&[ValType::I64, t], i, &[t], true),
            );
        }
        let cx = Inst::AtomicCmpxchg {
            ty,
            order: Ordering::SeqCst,
            addr: 0,
            expected: 1,
            replacement: 2,
            offset: 0,
        };
        push(
            ops,
            format!("{}.atomic.cmpxchg", ty.prefix()),
            FAM,
            cx,
            unit(&[ValType::I64, t, t], cx, &[t], true),
        );
    }
    let fence = Inst::AtomicFence {
        order: Ordering::SeqCst,
    };
    push(
        ops,
        "atomic.fence".into(),
        FAM,
        fence,
        unit(&[], fence, &[], false),
    );
    // Futex ops are concurrency (target-conditional on Cranelift, leaf-declined on wasm) — skip the pin.
    let wait = Inst::MemoryWait {
        ty: IntTy::I32,
        addr: 0,
        expected: 1,
        timeout: 2,
    };
    push_skip(
        ops,
        "i32.atomic.wait".into(),
        FAM,
        wait,
        unit(
            &[ValType::I64, ValType::I32, ValType::I64],
            wait,
            &[ValType::I32],
            true,
        ),
        "concurrency: target-conditional / leaf-declined",
    );
    let notify = Inst::MemoryNotify { addr: 0, count: 1 };
    push_skip(
        ops,
        "atomic.notify".into(),
        FAM,
        notify,
        unit(&[ValType::I64, ValType::I32], notify, &[ValType::I32], true),
        "concurrency: target-conditional / leaf-declined",
    );
}

fn simd(ops: &mut Vec<Op>) {
    const FAM: &str = "simd v128";
    let v = ValType::V128;
    let ints = [VShape::I8x16, VShape::I16x8, VShape::I32x4, VShape::I64x2];
    let floats = [VShape::F32x4, VShape::F64x2];

    push(
        ops,
        "v128.const".into(),
        FAM,
        Inst::ConstV128([0; 16]),
        unit(&[], Inst::ConstV128([0; 16]), &[v], false),
    );
    let ld = Inst::Load {
        op: LoadOp::V128,
        addr: 0,
        offset: 0,
    };
    push(
        ops,
        "v128.load".into(),
        FAM,
        ld,
        unit(&[ValType::I64], ld, &[v], true),
    );
    let st = Inst::Store {
        op: StoreOp::V128,
        addr: 0,
        value: 1,
        offset: 0,
    };
    push(
        ops,
        "v128.store".into(),
        FAM,
        st,
        unit(&[ValType::I64, v], st, &[], true),
    );

    for shape in VShape::ALL {
        let lane = shape.lane_val();
        let sp = Inst::Splat { shape, a: 0 };
        push(
            ops,
            format!("{}.splat", shape.name()),
            FAM,
            sp,
            unit(&[lane], sp, &[v], false),
        );
        let narrow = matches!(shape, VShape::I8x16 | VShape::I16x8);
        let ex = Inst::ExtractLane {
            shape,
            lane: 0,
            signed: narrow,
            a: 0,
        };
        push(
            ops,
            format!("{}.extract_lane", shape.name()),
            FAM,
            ex,
            unit(&[v], ex, &[lane], false),
        );
        let rl = Inst::ReplaceLane {
            shape,
            lane: 0,
            a: 0,
            b: 1,
        };
        push(
            ops,
            format!("{}.replace_lane", shape.name()),
            FAM,
            rl,
            unit(&[v, lane], rl, &[v], false),
        );
    }
    for shape in ints {
        for op in VIntBinOp::ALL {
            let i = Inst::VBin {
                op: VBinOp::Int(shape, op),
                a: 0,
                b: 1,
            };
            push(
                ops,
                format!("{}.{}", shape.name(), op.name()),
                FAM,
                i,
                unit(&[v, v], i, &[v], false),
            );
        }
        for op in VICmpOp::ALL {
            let i = Inst::VBin {
                op: VBinOp::IntCmp(shape, op),
                a: 0,
                b: 1,
            };
            push(
                ops,
                format!("{}.{}", shape.name(), op.name()),
                FAM,
                i,
                unit(&[v, v], i, &[v], false),
            );
        }
        let sh_amt = ValType::I32;
        for op in VShiftOp::ALL {
            let i = Inst::VShift {
                shape,
                op,
                a: 0,
                amt: 1,
            };
            push(
                ops,
                format!("{}.{}", shape.name(), op.name()),
                FAM,
                i,
                unit(&[v, sh_amt], i, &[v], false),
            );
        }
        for op in VIntUnOp::ALL {
            let i = Inst::VUn {
                op: VUnOp::Int(shape, op),
                a: 0,
            };
            push(
                ops,
                format!("{}.{}", shape.name(), op.name()),
                FAM,
                i,
                unit(&[v], i, &[v], false),
            );
        }
        let at = Inst::VReduce {
            op: VReduceOp::AllTrue(shape),
            a: 0,
        };
        push(
            ops,
            format!("{}.all_true", shape.name()),
            FAM,
            at,
            unit(&[v], at, &[ValType::I32], false),
        );
        let bm = Inst::VReduce {
            op: VReduceOp::Bitmask(shape),
            a: 0,
        };
        push(
            ops,
            format!("{}.bitmask", shape.name()),
            FAM,
            bm,
            unit(&[v], bm, &[ValType::I32], false),
        );
    }
    // Saturating add/sub: i8x16/i16x8 only.
    for shape in [VShape::I8x16, VShape::I16x8] {
        for op in VSatBinOp::ALL {
            let i = Inst::VBin {
                op: VBinOp::Sat(shape, op),
                a: 0,
                b: 1,
            };
            push(
                ops,
                format!("{}.{}", shape.name(), op.name()),
                FAM,
                i,
                unit(&[v, v], i, &[v], false),
            );
        }
        let avgr = Inst::VBin {
            op: VBinOp::Avgr(shape),
            a: 0,
            b: 1,
        };
        push(
            ops,
            format!("{}.avgr_u", shape.name()),
            FAM,
            avgr,
            unit(&[v, v], avgr, &[v], false),
        );
    }
    // Widen: result shapes i16x8/i32x4/i64x2.
    for shape in [VShape::I16x8, VShape::I32x4, VShape::I64x2] {
        for op in VWidenOp::ALL {
            let i = Inst::VUn {
                op: VUnOp::Widen(shape, op),
                a: 0,
            };
            push(
                ops,
                format!("{}.{}", shape.name(), op.name()),
                FAM,
                i,
                unit(&[v], i, &[v], false),
            );
            let em = Inst::VBin {
                op: VBinOp::ExtMul(shape, op),
                a: 0,
                b: 1,
            };
            push(
                ops,
                format!("{}.extmul_{}", shape.name(), widen_suffix(op)),
                FAM,
                em,
                unit(&[v, v], em, &[v], false),
            );
        }
    }
    // Narrow: result shapes i8x16/i16x8.
    for shape in [VShape::I8x16, VShape::I16x8] {
        for op in VNarrowOp::ALL {
            let i = Inst::VBin {
                op: VBinOp::Narrow(shape, op),
                a: 0,
                b: 1,
            };
            push(
                ops,
                format!("{}.{}", shape.name(), op.name()),
                FAM,
                i,
                unit(&[v, v], i, &[v], false),
            );
        }
    }
    // Ext-add-pairwise: result shapes i16x8/i32x4.
    for shape in [VShape::I16x8, VShape::I32x4] {
        for signed in [true, false] {
            let i = Inst::VUn {
                op: VUnOp::ExtAddPairwise { shape, signed },
                a: 0,
            };
            push(
                ops,
                format!(
                    "{}.extadd_pairwise_{}",
                    shape.name(),
                    if signed { "s" } else { "u" }
                ),
                FAM,
                i,
                unit(&[v], i, &[v], false),
            );
        }
    }
    for op in VCvtOp::ALL {
        let i = Inst::VUn {
            op: VUnOp::Convert(op),
            a: 0,
        };
        push(ops, op.name().into(), FAM, i, unit(&[v], i, &[v], false));
    }
    for shape in floats {
        for op in VFloatBinOp::ALL {
            let i = Inst::VBin {
                op: VBinOp::Float(shape, op),
                a: 0,
                b: 1,
            };
            push(
                ops,
                format!("{}.{}", shape.name(), op.name()),
                FAM,
                i,
                unit(&[v, v], i, &[v], false),
            );
        }
        for op in VFloatUnOp::ALL {
            let i = Inst::VUn {
                op: VUnOp::Float(shape, op),
                a: 0,
            };
            push(
                ops,
                format!("{}.{}", shape.name(), op.name()),
                FAM,
                i,
                unit(&[v], i, &[v], false),
            );
        }
        for op in VFCmpOp::ALL {
            let i = Inst::VBin {
                op: VBinOp::FloatCmp(shape, op),
                a: 0,
                b: 1,
            };
            push(
                ops,
                format!("{}.{}", shape.name(), op.name()),
                FAM,
                i,
                unit(&[v, v], i, &[v], false),
            );
        }
        for op in VPMinMaxOp::ALL {
            let i = Inst::VBin {
                op: VBinOp::PMinMax(shape, op),
                a: 0,
                b: 1,
            };
            push(
                ops,
                format!("{}.{}", shape.name(), op.name()),
                FAM,
                i,
                unit(&[v, v], i, &[v], false),
            );
        }
        for neg in [false, true] {
            let i = Inst::VTernary {
                op: VTernaryOp::Fma { shape, neg },
                a: 0,
                b: 1,
                c: 2,
            };
            push(
                ops,
                format!(
                    "{}.{}",
                    shape.name(),
                    if neg { "relaxed_nmadd" } else { "relaxed_madd" }
                ),
                FAM,
                i,
                unit(&[v, v, v], i, &[v], false),
            );
        }
    }
    for op in VBitBinOp::ALL {
        let i = Inst::VBin {
            op: VBinOp::Bit(op),
            a: 0,
            b: 1,
        };
        push(
            ops,
            format!("v128.{}", op.name()),
            FAM,
            i,
            unit(&[v, v], i, &[v], false),
        );
    }
    for (name, i) in [
        (
            "v128.not",
            Inst::VUn {
                op: VUnOp::Not,
                a: 0,
            },
        ),
        (
            "v128.any_true",
            Inst::VReduce {
                op: VReduceOp::AnyTrue,
                a: 0,
            },
        ),
        (
            "i8x16.popcnt",
            Inst::VUn {
                op: VUnOp::Popcnt,
                a: 0,
            },
        ),
    ] {
        let res = if name == "v128.any_true" {
            ValType::I32
        } else {
            v
        };
        push(ops, name.into(), FAM, i, unit(&[v], i, &[res], false));
    }
    let bs = Inst::VTernary {
        op: VTernaryOp::Bitselect,
        a: 0,
        b: 1,
        c: 2,
    };
    push(
        ops,
        "v128.bitselect".into(),
        FAM,
        bs,
        unit(&[v, v, v], bs, &[v], false),
    );
    let dot = Inst::VBin {
        op: VBinOp::Dot,
        a: 0,
        b: 1,
    };
    push(
        ops,
        "i32x4.dot_i16x8_s".into(),
        FAM,
        dot,
        unit(&[v, v], dot, &[v], false),
    );
    let dot8 = Inst::VBin {
        op: VBinOp::DotI8,
        a: 0,
        b: 1,
    };
    push(
        ops,
        "i16x8.dot_i8x16_s".into(),
        FAM,
        dot8,
        unit(&[v, v], dot8, &[v], false),
    );
    let q15 = Inst::VBin {
        op: VBinOp::Q15MulrSat,
        a: 0,
        b: 1,
    };
    push(
        ops,
        "i16x8.q15mulr_sat_s".into(),
        FAM,
        q15,
        unit(&[v, v], q15, &[v], false),
    );
    let mut shuf_fn = Func::new(vec![v, v], vec![v]);
    let shuf = shuf_fn.shuffle_inst([0; 16], 0, 1);
    let shuf_ret = shuf_fn.ret(&[2]);
    shuf_fn.push_block(0, &[v, v], &[shuf], shuf_ret);
    push(
        ops,
        "i8x16.shuffle".into(),
        FAM,
        shuf,
        module1(shuf_fn, false),
    );
    let swz = Inst::VBin {
        op: VBinOp::Swizzle,
        a: 0,
        b: 1,
    };
    push(
        ops,
        "i8x16.swizzle".into(),
        FAM,
        swz,
        unit(&[v, v], swz, &[v], false),
    );
}

fn control_and_calls(ops: &mut Vec<Op>) {
    const FAM: &str = "calls & control";
    // ref.func: a funcref is a plain i32 (the function index).
    let rf = Inst::RefFunc { func: 0 };
    push(
        ops,
        "ref.func".into(),
        FAM,
        rf,
        unit(&[], rf, &[ValType::I32], false),
    );
    // Direct call: func0 calls func1 (a `() -> ()` nop).
    let nop = func_ret(vec![], vec![], &[], &[]);
    let call_inst = Inst::Call {
        func: 1,
        args: ValSpan::EMPTY,
    };
    let caller = func_ret(vec![], vec![], &[call_inst], &[]);
    ops.push(Op {
        mnemonic: "call".into(),
        family: FAM,
        focus: Focus::Inst(call_inst),
        cap_call: None,
        module: Module {
            funcs: vec![caller, nop.clone()],
            ..Module::default()
        },
        entry: 0,
        conf_skip: None,
    });
    // call.dyn through the function table (idx is an i32; targets funcs[idx]).
    let ci = Inst::CallIndirect {
        ty: 0, /* #922: interned type index */
        idx: 0,
        args: ValSpan::EMPTY,
    };
    let ci_caller = func_ret(vec![], vec![], &[Inst::ConstI32(1), ci], &[]);
    ops.push(Op {
        mnemonic: "call.dyn".into(),
        family: FAM,
        focus: Focus::Inst(ci),
        cap_call: None,
        module: Module {
            funcs: vec![ci_caller, nop],
            // #922: the interned type section — `call.dyn`'s `ty: 0` resolves here.
            types: vec![TypeEntry::Func(FuncType::default())],
            ..Module::default()
        },
        entry: 0,
        conf_skip: None,
    });
}

fn caps_and_reflection(ops: &mut Vec<Op>) {
    const FAM: &str = "capabilities & reflection";
    let skip = "host cap/import wiring — covered by the differential harnesses, not auto-synth";
    // Cap-call family: build a verifiable module, but skip the end-to-end pin (needs host wiring).
    let mut cc_fn = Func::new(vec![], vec![]);
    let cc = cc_fn.cap_call_inst(1, 0, 0, 1, &[]);
    let cc_ret = cc_fn.ret(&[]);
    cc_fn.push_block(0, &[], &[Inst::ConstI32(0), cc], cc_ret);
    let mut cc_mod = module1(cc_fn, false);
    // #922: the interned type section — `call.cap`'s `sig: 0` resolves here.
    cc_mod.types = vec![TypeEntry::Func(FuncType::default())];
    ops.push(Op {
        mnemonic: "call.cap".into(),
        family: FAM,
        focus: Focus::Inst(cc),
        cap_call: Some((1, 0)),
        module: cc_mod,
        entry: 0,
        conf_skip: Some(skip),
    });
    // Reflection intrinsics. `self.count`/`get`/`resolve`/`label`/`attest` are no longer distinct
    // ops — they are `call.cap CAP_SELF op N`, covered by the generic `call.cap` parity row.
    let tls_get = Inst::VcpuTlsGet;
    push(
        ops,
        "vcpu.tls.get".into(),
        FAM,
        tls_get,
        unit(&[], tls_get, &[ValType::I64], false),
    );
    let tls_set = Inst::VcpuTlsSet { val: 0 };
    push(
        ops,
        "vcpu.tls.set".into(),
        FAM,
        tls_set,
        unit(&[ValType::I64], tls_set, &[], false),
    );
    for (name, inst) in [
        ("export.handle", Inst::ExportHandle { export: 0 }),
        (
            "import.attach",
            Inst::ImportAttach {
                import: 0,
                handle: 0,
            },
        ),
        ("self.type_id", Inst::CapSelfTypeId { ty: 0 }),
        ("self.covers", Inst::CapSelfCovers { handle: 0, ty: 0 }),
        (
            "call.import",
            Inst::CallImport {
                import: 0,
                op: 0,
                args: ValSpan::EMPTY,
            },
        ),
        (
            "call.import.dyn",
            Inst::CallImportDyn {
                ty: 0,
                op: 0,
                handle: 0,
                args: ValSpan::EMPTY,
            },
        ),
        (
            "call.sym",
            Inst::CallSym {
                import: 0,
                handle: 0,
                args: ValSpan::EMPTY,
            },
        ),
    ] {
        // Listed for the matrix; module is a placeholder (never compiled — conf_skip).
        push_skip(ops, name.into(), FAM, inst, Module::default(), skip);
    }
}

fn process(ops: &mut Vec<Op>) {
    const FAM: &str = "process, serve & fork";
    // Every op here is a `call.cap` sub-op that needs scheduler + host wiring (a live child, a serve
    // point, a parked caller) to run — so the end-to-end pin is skipped, exactly like the `call.cap`
    // and import/export rows. Their support is instead exercised by the fork/serve differential
    // harnesses (`clone_caller.rs`, `svc_serve_loop.rs`, `c_fork.rs`, `fork_manager.rs`); this
    // section makes their **classification** visible in the matrix, where a single `call.cap` row
    // used to hide the fork gap. `Op::cells()` classifies each by `(type_id, op)`.
    let skip = "process/serve substrate — scheduler + host wiring; exercised by the fork/serve \
                differential harnesses, not auto-synth";
    let self_ty = temen_ir::CAP_SELF_TYPE_ID;
    let inst = crate::capcall::INSTANTIATOR;
    for (name, type_id, op) in [
        // §14 executor children — the process-spawn nouns (`0..=6`, `#3263`).
        ("spawn", inst, 0u32),
        ("join", inst, 1),
        ("poll", inst, 2),
        ("detach", inst, 3),
        ("kill", inst, 4),
        ("child_offer", inst, 5),
        ("grant", inst, 6),
        ("freeze_child", inst, 7),
        ("thaw_child", inst, 8),
        ("pause_child", inst, 9),
        // §3.6 service point + the FORK.md self-namespace ops.
        ("svc.wait", self_ty, crate::capcall::SVC_WAIT),
        ("clone_caller", self_ty, crate::capcall::CLONE_CALLER),
        ("reap", self_ty, crate::capcall::REAP),
        ("fuel.remaining", self_ty, crate::capcall::FUEL_REMAINING),
        ("exec_module", self_ty, crate::capcall::EXEC),
        ("parallelism", self_ty, crate::capcall::PARALLELISM),
    ] {
        ops.push(Op {
            mnemonic: name.into(),
            family: FAM,
            focus: Focus::Inst(Inst::CapCall { sig: 0, idx: 0 }),
            cap_call: Some((type_id, op)),
            module: Module::default(),
            entry: 0,
            conf_skip: Some(skip),
        });
    }
}

fn fibers_threads(ops: &mut Vec<Op>) {
    const FAM: &str = "fibers, threads & non-local control";
    let skip = "target-conditional (needs x86-64-unix stack-switch / setjmp substrate)";
    for (name, inst) in [
        ("cont.new", Inst::ContNew { func: 0, arg0: 1 }),
        (
            "cont.resume",
            Inst::ContResume {
                k: 0,
                arg: 1,
                block: false,
            },
        ),
        // I48 advisory blocking resume (`block: true`): same parity shape as `cont.resume`; the
        // idling backends park while the bytecode debug scheduler takes the FIBER_PARKED
        // downgrade (DESIGN §12).
        (
            "cont.resume.block",
            Inst::ContResume {
                k: 0,
                arg: 1,
                block: true,
            },
        ),
        ("suspend", Inst::Suspend { value: 0 }),
        (
            "thread.spawn",
            Inst::ThreadSpawn {
                func: 1,
                arg0: 0,
                arg1: 0,
            },
        ),
        ("thread.join", Inst::ThreadJoin { handle: 0 }),
        ("setjmp", Inst::SetJmp { buf: 0 }),
    ] {
        push_skip(ops, name.into(), FAM, inst, Module::default(), skip);
    }
    ops.push(Op {
        mnemonic: "longjmp".into(),
        family: FAM,
        focus: Focus::Term(Terminator::LongJmp { buf: 0, val: 1 }),
        cap_call: None,
        module: Module::default(),
        entry: 0,
        conf_skip: Some(skip),
    });
}

fn terminators(ops: &mut Vec<Op>) {
    const FAM: &str = "terminators";
    // return
    let ret_fn = func_ret(vec![ValType::I32], vec![ValType::I32], &[], &[0]);
    let ret_focus = ret_fn.blocks[0].term;
    ops.push(Op {
        mnemonic: "return".into(),
        family: FAM,
        focus: Focus::Term(ret_focus),
        cap_call: None,
        module: module1(ret_fn, false),
        entry: 0,
        conf_skip: None,
    });
    // unreachable
    ops.push(Op {
        mnemonic: "unreachable".into(),
        family: FAM,
        focus: Focus::Term(Terminator::Unreachable),
        cap_call: None,
        module: module1(
            func_term(vec![], vec![], &[], Terminator::Unreachable),
            false,
        ),
        entry: 0,
        conf_skip: None,
    });
    // br: block0 -> block1
    let mut br_fn = Func::new(vec![ValType::I32], vec![ValType::I32]);
    let br_t0 = br_fn.br(1, &[0]);
    br_fn.push_block(0, &[ValType::I32], &[], br_t0);
    let br_t1 = br_fn.ret(&[0]);
    br_fn.push_block(0, &[ValType::I32], &[], br_t1);
    ops.push(Op {
        mnemonic: "br".into(),
        family: FAM,
        focus: Focus::Term(br_t0),
        cap_call: None,
        module: module1(br_fn, false),
        entry: 0,
        conf_skip: None,
    });
    // br_if
    let mut brif_fn = Func::new(vec![ValType::I32], vec![ValType::I32]);
    let brif_t0 = brif_fn.br_if(0, 1, &[], 2, &[]);
    brif_fn.push_block(0, &[ValType::I32], &[], brif_t0);
    let brif_t1 = brif_fn.ret(&[0]);
    brif_fn.push_block(0, &[], &[Inst::ConstI32(1)], brif_t1);
    let brif_t2 = brif_fn.ret(&[0]);
    brif_fn.push_block(0, &[], &[Inst::ConstI32(0)], brif_t2);
    ops.push(Op {
        mnemonic: "br_if".into(),
        family: FAM,
        focus: Focus::Term(brif_t0),
        cap_call: None,
        module: module1(brif_fn, false),
        entry: 0,
        conf_skip: None,
    });
    // br_table
    let mut brt_fn = Func::new(vec![ValType::I32], vec![ValType::I32]);
    let brt_t0 = brt_fn.br_table(0, &[(1, &[])], (2, &[]));
    brt_fn.push_block(0, &[ValType::I32], &[], brt_t0);
    let brt_t1 = brt_fn.ret(&[0]);
    brt_fn.push_block(0, &[], &[Inst::ConstI32(1)], brt_t1);
    let brt_t2 = brt_fn.ret(&[0]);
    brt_fn.push_block(0, &[], &[Inst::ConstI32(0)], brt_t2);
    ops.push(Op {
        mnemonic: "br_table".into(),
        family: FAM,
        focus: Focus::Term(brt_t0),
        cap_call: None,
        module: module1(brt_fn, false),
        entry: 0,
        conf_skip: None,
    });
    // return_call: func0 tail-calls func1 (both `() -> ()`).
    let rc_target = func_ret(vec![], vec![], &[], &[]);
    let mut rc_caller = Func::new(vec![], vec![]);
    let rc_term = rc_caller.return_call(1, &[]);
    rc_caller.push_block(0, &[], &[], rc_term);
    ops.push(Op {
        mnemonic: "return_call".into(),
        family: FAM,
        focus: Focus::Term(rc_term),
        cap_call: None,
        module: Module {
            funcs: vec![rc_caller, rc_target.clone()],
            ..Module::default()
        },
        entry: 0,
        conf_skip: None,
    });
    // return_call.dyn
    let mut rci_caller = Func::new(vec![], vec![]);
    let rci_term = rci_caller.return_call_indirect(0, 0, &[]);
    rci_caller.push_block(0, &[], &[Inst::ConstI32(1)], rci_term);
    ops.push(Op {
        mnemonic: "return_call.dyn".into(),
        family: FAM,
        focus: Focus::Term(rci_term),
        cap_call: None,
        module: Module {
            funcs: vec![rci_caller, rc_target],
            // #922: the interned type section — `return_call.dyn`'s `ty: 0` resolves here.
            types: vec![TypeEntry::Func(FuncType::default())],
            ..Module::default()
        },
        entry: 0,
        conf_skip: None,
    });
}
