//! SPEC.md suite 1 — per-op semantic vectors. For every op row in the executable spec
//! (`temen-spec`), run its boundary-value input vectors on both native Bytecode (`temen-runtime`)
//! and the Cranelift JIT (`temen-jit`) and assert each matches the spec's `eval` expectation
//! (value bit-exact, or the same trap kind).
//!
//! NaN policy (§3b): NaN bit patterns are host-defined in default mode, so a NaN
//! expectation asserts "is a NaN" only; everything else compares bit-exact.

use temen_jit::{compile, CompiledModule, JitOutcome, TrapKind};
use temen_kernel::{ContextExit, Limits, Trap};
use temen_runtime::{compile_bytecode, run, Engine, RunConfig};
use temen_spec::{all_rows, module_for, vectors_for, OpRow, Shape, SpecTrap, SpecVal};

/// The trampoline ABI: one i64 slot per arg, floats as raw bits (zero-extended for f32).
fn to_slot(v: SpecVal) -> i64 {
    match v {
        SpecVal::I32(x) => x as i64,
        SpecVal::I64(x) => x,
        SpecVal::F32(b) => b as i64,
        SpecVal::F64(b) => b as i64,
        SpecVal::V128(_) => unreachable!("no scalar row takes a v128"),
    }
}

fn kernel_trap(t: SpecTrap) -> Trap {
    match t {
        SpecTrap::DivByZero => Trap::DivByZero,
        SpecTrap::IntOverflow => Trap::IntOverflow,
        SpecTrap::BadConversion => Trap::BadConversion,
        SpecTrap::MemoryFault => Trap::MemoryFault,
    }
}

fn jit_trap(t: SpecTrap) -> TrapKind {
    TrapKind::from_code(kernel_trap(t).code() as u32).expect("a trap kind")
}

/// Decode a result slot at the row's result type.
fn slot_matches(expected: SpecVal, slot: i64) -> bool {
    match expected {
        SpecVal::I32(e) => e == slot as i32,
        SpecVal::I64(e) => e == slot,
        SpecVal::F32(e) => {
            e == slot as u32 || (f32::from_bits(e).is_nan() && f32::from_bits(slot as u32).is_nan())
        }
        SpecVal::F64(e) => {
            e == slot as u64 || (f64::from_bits(e).is_nan() && f64::from_bits(slot as u64).is_nan())
        }
        SpecVal::V128(_) => unreachable!("no scalar row yields a v128"),
    }
}

/// One vector on both engines against the spec expectation.
fn check_vector(
    row: &OpRow,
    m: &temen_ir::Module,
    bc_eng: &Engine,
    cm: &mut CompiledModule,
    vector: &[SpecVal],
) {
    let expected = (row.eval)(vector);
    let ctx = |backend: &str, got: &dyn std::fmt::Debug| {
        format!(
            "spec divergence [{backend}] op={} vector={vector:?}\n expected={expected:?}\n got={got:?}\n module:\n{}",
            row.id,
            temen::text::print_module(m)
        )
    };
    let params = match row.shape {
        Shape::Operands => vector,
        Shape::Immediate => &[][..],
        Shape::OperandsImmediate(_) => &vector[..row.operands.len()],
    };
    let slots: Vec<i64> = params.iter().copied().map(to_slot).collect();

    // Native Bytecode interpreter via `temen-runtime`.
    let cfg = RunConfig {
        limits: Limits {
            fuel: 10_000,
            ..Limits::default()
        },
        ..RunConfig::default()
    };
    let bc = run(bc_eng.clone(), 0, &slots, cfg);
    let ok = match (&expected, &bc.exit) {
        (Ok(es), ContextExit::Returned(rs)) => {
            rs.len() == es.len() && es.iter().zip(rs).all(|(e, r)| slot_matches(*e, *r))
        }
        (Err(t), ContextExit::Trapped(tr)) => *tr == kernel_trap(*t),
        _ => false,
    };
    assert!(ok, "{}", ctx("bytecode", &bc.exit));

    // Cranelift JIT.
    let (out, _mem) = cm
        .run(&slots, None, None)
        .unwrap_or_else(|e| panic!("{}", ctx("jit", &e)));
    let ok = match (&expected, &out) {
        (Ok(es), JitOutcome::Returned(rs)) => {
            rs.len() == es.len() && es.iter().zip(rs).all(|(e, r)| slot_matches(*e, *r))
        }
        (Err(t), JitOutcome::Trapped(k)) => *k == jit_trap(*t),
        _ => false,
    };
    assert!(ok, "{}", ctx("jit", &out));
}

#[test]
fn spec_vectors_match_all_backends() {
    let mut vectors_run = 0usize;
    for row in all_rows() {
        match row.shape {
            Shape::Operands => {
                let m = module_for(&row, &[]);
                temen::verify::verify_module(&m)
                    .unwrap_or_else(|e| panic!("spec module for {} fails verify: {e:?}", row.id));
                let bc_eng = compile_bytecode(&m).unwrap_or_else(|e| {
                    panic!("spec module for {} fails bytecode compile: {e:?}", row.id)
                });
                let mut cm = compile(&m, 0).unwrap_or_else(|e| {
                    panic!("spec module for {} fails JIT compile: {e:?}", row.id)
                });
                for vector in vectors_for(&row) {
                    check_vector(&row, &m, &bc_eng, &mut cm, &vector);
                    vectors_run += 1;
                }
            }
            Shape::Immediate => {
                for vector in vectors_for(&row) {
                    let m = module_for(&row, &vector);
                    temen::verify::verify_module(&m).unwrap_or_else(|e| {
                        panic!("spec module for {} fails verify: {e:?}", row.id)
                    });
                    let bc_eng = compile_bytecode(&m).unwrap_or_else(|e| {
                        panic!("spec module for {} fails bytecode compile: {e:?}", row.id)
                    });
                    let mut cm = compile(&m, 0).unwrap_or_else(|e| {
                        panic!("spec module for {} fails JIT compile: {e:?}", row.id)
                    });
                    check_vector(&row, &m, &bc_eng, &mut cm, &vector);
                    vectors_run += 1;
                }
            }
            Shape::OperandsImmediate(_) => {
                let mut vectors = vectors_for(&row);
                vectors.sort_by_key(|v| format!("{:?}", v.last()));
                for group in vectors.chunk_by(|x, y| x.last() == y.last()) {
                    let m = module_for(&row, &group[0]);
                    temen::verify::verify_module(&m).unwrap_or_else(|e| {
                        panic!("spec module for {} fails verify: {e:?}", row.id)
                    });
                    let bc_eng = compile_bytecode(&m).unwrap_or_else(|e| {
                        panic!("spec module for {} fails bytecode compile: {e:?}", row.id)
                    });
                    let mut cm = compile(&m, 0).unwrap_or_else(|e| {
                        panic!("spec module for {} fails JIT compile: {e:?}", row.id)
                    });
                    for vector in group {
                        check_vector(&row, &m, &bc_eng, &mut cm, vector);
                        vectors_run += 1;
                    }
                }
            }
        }
    }
    assert!(
        vectors_run > 30_000,
        "suspiciously few spec vectors ran: {vectors_run}"
    );
}
