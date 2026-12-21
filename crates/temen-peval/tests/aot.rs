//! Ahead-of-time pipeline proof. `temen-peval` is a pure host-side `Module -> Module` transform, so
//! it is usable entirely as a build step: specialize an interpreter against a fixed program,
//! re-verify, serialize the residual to bytes (the shippable artifact), then later load it back
//! and run or JIT-compile it — with zero specialization cost at run time. This test exercises that
//! whole chain and asserts every stage agrees with the source interpreter:
//!
//!   specialize -> verify -> encode_module -> decode_module -> verify
//!              -> {interpret loaded residual, JIT-compile loaded residual}

use temen_encode::{decode_module, encode_module};
use temen_interp::Value;
use temen_ir::{BinOp, Data, Func, Inst, IntTy, LoadOp, Memory, Module, Terminator, ValType};
use temen_jit::JitOutcome;
use temen_peval::{specialize, SpecArg};
use temen_verify::verify_module;

// A minimal accumulator bytecode (9 bytes/instruction: opcode + little-endian i64 immediate),
// the same shape as the Stage-1 demo: acc starts 0; HALT returns it.
const HALT: u8 = 0;
const SETI: u8 = 1; // acc = imm
const ADDI: u8 = 2; // acc += imm
const ADDIN: u8 = 3; // acc += input
const MULI: u8 = 4; // acc *= imm

fn encode_program(program: &[(u8, i64)]) -> Vec<u8> {
    let mut bytes = Vec::new();
    for &(op, imm) in program {
        bytes.push(op);
        bytes.extend_from_slice(&imm.to_le_bytes());
    }
    bytes
}

/// `interp(input: i64) -> i64` with the program in a readonly data segment and a `br_table`
/// dispatch loop — a real interpreter for the specializer to compile away.
fn build_interpreter(program: &[(u8, i64)]) -> Module {
    let i64t = || ValType::I64;
    let add = |a, b| Inst::IntBin {
        ty: IntTy::I64,
        op: BinOp::Add,
        a,
        b,
    };
    let load = |op, addr, offset| Inst::Load { op, addr, offset };

    let mut f = Func::new(vec![i64t()], vec![i64t()]);
    // entry (block 0)
    let t0 = f.br(1, &[1, 2, 0]);
    f.push_block(
        0,
        &[i64t()],                               // 0: input
        &[Inst::ConstI64(0), Inst::ConstI64(0)], // 1: acc, 2: pc
        t0,
    );
    // header (block 1)
    let e_halt = (2, f.push_vals(&[0]));
    let e_seti = (3, f.push_vals(&[0, 1, 6, 2]));
    let e_addi = (4, f.push_vals(&[0, 1, 6, 2]));
    let e_addin = (5, f.push_vals(&[0, 1, 6, 2]));
    let e_muli = (6, f.push_vals(&[0, 1, 6, 2]));
    let targets = f.push_edges(&[e_halt, e_seti, e_addi, e_addin, e_muli]);
    let default = (2, f.push_vals(&[0]));
    f.push_block(
        0,
        &[i64t(), i64t(), i64t()], // acc, pc, input
        &[
            Inst::ConstI64(16384), // 3: base (program window above the #1094 NULL guard)
            add(3, 1),             // 4: addr = base + pc
            load(LoadOp::I32_8U, 4, 0), // 5: op
            load(LoadOp::I64, 4, 1), // 6: imm
        ],
        Terminator::BrTable {
            idx: 5,
            targets,
            default,
        },
    );
    // halt (block 2)
    let t2 = f.ret(&[0]);
    f.push_block(0, &[i64t()], &[], t2);
    // seti (block 3)
    let t3 = f.br(1, &[2, 5, 3]); // header(imm, npc, input)
    f.push_block(
        0,
        &[i64t(), i64t(), i64t(), i64t()],
        &[Inst::ConstI64(9), add(1, 4)],
        t3,
    );
    // pc += 9 then loop; new accumulator is at `nacc_idx`.
    let push_step = |f: &mut Func, mut insts: Vec<Inst>, nacc_idx: u32| {
        insts.push(Inst::ConstI64(9));
        insts.push(add(1, nacc_idx + 1)); // npc = pc + 9
        let term = f.br(1, &[nacc_idx, nacc_idx + 2, 3]);
        f.push_block(0, &[i64t(), i64t(), i64t(), i64t()], &insts, term);
    };
    push_step(&mut f, vec![add(0, 2)], 4); // addi: acc + imm
    push_step(&mut f, vec![add(0, 3)], 4); // addin: acc + input
    push_step(
        &mut f,
        vec![Inst::IntBin {
            ty: IntTy::I64,
            op: BinOp::Mul,
            a: 0,
            b: 2,
        }],
        4,
    );

    crate::flat(Module {
        funcs: vec![f],
        memory: Some(Memory { size_log2: 16 }),
        data: vec![Data {
            offset: 16384, // above the #1094 NULL guard
            readonly: true,
            bytes: encode_program(program),
        }],
        ..Default::default()
    })
}

fn interp_run(m: &Module, input: i64) -> i64 {
    let mut fuel = 10_000_000u64;
    match temen_interp::run(m, 0, &[Value::I64(input)], &mut fuel) {
        Ok(vals) => match vals.as_slice() {
            [Value::I64(v)] => *v,
            other => panic!("unexpected interpreter result: {other:?}"),
        },
        Err(t) => panic!("interpreter trapped: {t:?}"),
    }
}

fn jit_run(m: &Module, input: i64) -> i64 {
    match temen_jit::compile_and_run(m, 0, &[input]) {
        Ok(JitOutcome::Returned(vals)) => match vals.as_slice() {
            [v] => *v,
            other => panic!("unexpected jit result: {other:?}"),
        },
        other => panic!("unexpected jit outcome: {other:?}"),
    }
}

#[test]
fn aot_specialize_serialize_and_jit_roundtrip() {
    // acc = ((10 + 5) + input) * 3
    let program = [(SETI, 10), (ADDI, 5), (ADDIN, 0), (MULI, 3), (HALT, 0)];
    let interp = build_interpreter(&program);
    verify_module(&interp).expect("interpreter verifies");

    // --- the AOT build step (host-side, no runtime) ---
    let residual = specialize(&interp, 0, &[SpecArg::Dynamic]).expect("specializes");
    verify_module(&residual).expect("residual verifies");

    // Serialize the residual to a shippable artifact, then load it back.
    let artifact: Vec<u8> = encode_module(&residual);
    let loaded = decode_module(&artifact).expect("artifact decodes");
    assert_eq!(loaded, residual, "encode/decode round trip is byte-perfect");
    verify_module(&loaded).expect("loaded artifact re-verifies");

    // --- run time: the loaded residual matches the interpreter on both backends ---
    for input in [0i64, 1, 2, -5, 100, 12345, i64::MIN] {
        let expect = (15i64.wrapping_add(input)).wrapping_mul(3);
        assert_eq!(
            interp_run(&interp, input),
            expect,
            "source interp, input {input}"
        );
        assert_eq!(
            interp_run(&loaded, input),
            expect,
            "loaded residual (interpreter), input {input}"
        );
        assert_eq!(
            jit_run(&loaded, input),
            expect,
            "loaded residual (JIT), input {input}"
        );
    }
}
