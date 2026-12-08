//! Differential testing: the Cranelift JIT vs the reference interpreter (`DESIGN.md`
//! §18, invariants I1/I4). For every supported program and input, the JIT's result
//! must equal the interpreter oracle's. This is the methodology the whole
//! escape-freedom argument leans on, so it is wired up alongside the very first JIT
//! slice and grows with the lowering.

#[path = "../../temen-runtime/tests/support/rec.rs"]
mod rec;

use temen_interp::{run, Trap, Value};
use temen_ir::ValType;
use temen_jit::{compile_and_run, JitError, JitOutcome, TrapKind};
use temen_text::parse_module;
use temen_verify::verify_module;

/// Marshal a `Value` into its `i64` calling-convention slot (§ JIT calling
/// convention). Floats travel as their bit pattern in the low bits.
fn to_slot(v: Value) -> i64 {
    match v {
        Value::I32(x) => x as i64,
        Value::I64(x) => x,
        Value::F32(x) => x.to_bits() as i64,
        Value::F64(x) => x.to_bits() as i64,
        // v128 doesn't fit an i64 slot; the SIMD diff tests observe vectors via scalar
        // `extract_lane`. Total arm for completeness (low 8 bytes).
        Value::V128(b) => i64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]),
        Value::Ref(x) => x as i64,
    }
}

/// Decode a result slot back to a `Value` given the declared result type.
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

/// Assert the JIT and the interpreter agree on `src(args)` for every input row.
fn assert_jit_matches_interp(src: &str, inputs: &[Vec<Value>]) {
    assert_jit_matches_interp_at(src, 0, inputs);
}

/// Bit-exact equality, except any two NaNs of the same width are considered equal:
/// IEEE NaN payloads are non-deterministic across backends (Cranelift vs the
/// interpreter), and we do not yet enforce canonical-NaN. `-0.0` and `+0.0` still
/// differ (their bits differ), as they must.
fn values_equal(a: &Value, b: &Value) -> bool {
    match (a, b) {
        (Value::F32(x), Value::F32(y)) => x.to_bits() == y.to_bits() || (x.is_nan() && y.is_nan()),
        (Value::F64(x), Value::F64(y)) => x.to_bits() == y.to_bits() || (x.is_nan() && y.is_nan()),
        _ => a == b,
    }
}

fn i32s(xs: &[i32]) -> Vec<Value> {
    xs.iter().map(|x| Value::I32(*x)).collect()
}

/// §3a/D40 read-only data segment: the runtime copies the bytes in and maps the segment RO at
/// instantiation, so a guest **store** to it faults (detect-and-kill) while a **load** reads the
/// initialized byte — identically on the interpreter (page-protection map) and the JIT (real
/// `mprotect`, fault caught by the guard).
#[cfg(unix)]
#[test]
fn data_readonly_segment_write_faults_load_reads() {
    // memory 13 = 8 KiB (2 pages); a RO segment starts at page 1 (offset 4096).
    let store = "data ro 4096 \"\\xab\\xcd\"\nmemory 13\n\
        func () -> (i32) {\nblock 0 () {\n  v0 = i64.const 4096\n  v1 = i32.const 1\n  \
        i32.store8 v0 v1\n  v2 = i32.const 0\n  return v2\n  }\n}\n";
    let m = parse_module(store).expect("parse");
    verify_module(&m).expect("verify");
    let mut fuel = 100_000u64;
    assert_eq!(
        run(&m, 0, &[], &mut fuel),
        Err(Trap::MemoryFault),
        "interp: store to RO data must fault"
    );
    assert!(
        matches!(
            compile_and_run(&m, 0, &[]).expect("jit"),
            JitOutcome::Trapped(TrapKind::MemoryFault)
        ),
        "jit: store to RO data must detect-and-kill"
    );

    // A load of the same RO byte succeeds and reads the initialized value (0xab) on both.
    let load = "data ro 4096 \"\\xab\\xcd\"\nmemory 13\n\
        func () -> (i32) {\nblock 0 () {\n  v0 = i64.const 4096\n  v1 = i32.load8_u v0\n  return v1\n  }\n}\n";
    let m = parse_module(load).expect("parse");
    verify_module(&m).expect("verify");
    let mut fuel = 100_000u64;
    assert_eq!(run(&m, 0, &[], &mut fuel), Ok(vec![Value::I32(0xab)]));
    assert!(matches!(
        compile_and_run(&m, 0, &[]).expect("jit"),
        JitOutcome::Returned(ref s) if s == &[0xab]
    ));
}

#[test]
fn jit_matches_interp_add() {
    let src = r#"
func (i32, i32) -> (i32) {
block 0 (v0: i32, v1: i32) {
  v2 = i32.add v0 v1
  return v2
  }
}
"#;
    assert_jit_matches_interp(
        src,
        &[
            i32s(&[2, 3]),
            i32s(&[-1, 1]),
            i32s(&[i32::MAX, 1]), // wraps to i32::MIN — must match the interp
            i32s(&[-5, -7]),
        ],
    );
}

#[test]
fn jit_matches_interp_arith_with_select() {
    // (v0 < v1) ? 100 : (v0 - v1)^2 — sub, mul, lt_s, select, const.
    let src = r#"
func (i32, i32) -> (i32) {
block 0 (v0: i32, v1: i32) {
  v2 = i32.sub v0 v1
  v3 = i32.mul v2 v2
  v4 = i32.lt_s v0 v1
  v5 = i32.const 100
  v6 = select v4 v5 v3
  return v6
  }
}
"#;
    assert_jit_matches_interp(
        src,
        &[
            i32s(&[1, 9]),
            i32s(&[9, 1]),
            i32s(&[5, 5]),
            i32s(&[-3, -10]),
        ],
    );
}

#[test]
fn jit_matches_interp_bitwise_and_shifts() {
    // Exercise and/or/xor/shl/shr_u/shr_s/rotl, incl. shift-count masking semantics.
    let src = r#"
func (i32, i32) -> (i32) {
block 0 (v0: i32, v1: i32) {
  v2 = i32.and v0 v1
  v3 = i32.or v0 v1
  v4 = i32.xor v2 v3
  v5 = i32.shl v4 v1
  v6 = i32.shr_u v5 v1
  v7 = i32.shr_s v6 v1
  v8 = i32.rotl v7 v1
  return v8
  }
}
"#;
    assert_jit_matches_interp(
        src,
        &[
            i32s(&[0x1234_5678u32 as i32, 3]),
            i32s(&[-1, 31]),
            i32s(&[-1, 33]), // shift count must be masked mod 32
            i32s(&[0xFF00FF00u32 as i32, 7]),
        ],
    );
}

#[test]
fn jit_matches_interp_comparisons_and_eqz() {
    let src = r#"
func (i32, i32) -> (i32) {
block 0 (v0: i32, v1: i32) {
  v2 = i32.lt_u v0 v1
  v3 = i32.ge_s v0 v1
  v4 = i32.eqz v2
  v5 = i32.add v3 v4
  return v5
  }
}
"#;
    assert_jit_matches_interp(
        src,
        &[i32s(&[1, 2]), i32s(&[-1, 1]), i32s(&[5, 5]), i32s(&[0, 0])],
    );
}

#[test]
fn jit_matches_interp_i64_ops() {
    let src = r#"
func (i64, i64) -> (i64) {
block 0 (v0: i64, v1: i64) {
  v2 = i64.mul v0 v1
  v3 = i64.sub v2 v1
  return v3
  }
}
"#;
    assert_jit_matches_interp(
        src,
        &[
            vec![Value::I64(1_000_000), Value::I64(1_000_000)],
            vec![Value::I64(-3), Value::I64(7)],
            vec![Value::I64(i64::MAX), Value::I64(2)], // overflow wraps
        ],
    );
}

#[test]
fn jit_matches_interp_sign_extend_ops() {
    // `extendN_s` sign-extends the low N bits of an iN value (same width in and out).
    // The interpreter has always had these; this pins the JIT lowering (ireduce→sextend,
    // with extend32_s on i32 the identity) against it. i32 first.
    let src32 = r#"
func (i32) -> (i32) {
block 0 (v0: i32) {
  v1 = i32.extend8_s v0
  v2 = i32.extend16_s v0
  v3 = i32.extend32_s v0
  v4 = i32.add v1 v2
  v5 = i32.add v4 v3
  return v5
  }
}
"#;
    assert_jit_matches_interp(
        src32,
        &[
            i32s(&[0x0000_00ff]), // low byte 0xff → -1 (extend8), 0x00ff (extend16)
            i32s(&[0x0000_7f80]), // bit7 set in the byte, bit15 clear in the halfword
            i32s(&[0x1234_5678]),
            i32s(&[-1]),
            i32s(&[0]),
            i32s(&[i32::MIN]),
        ],
    );

    // i64 — extend32_s is a genuine narrowing here (low 32 bits, sign-extended to 64).
    let src64 = r#"
func (i64) -> (i64) {
block 0 (v0: i64) {
  v1 = i64.extend8_s v0
  v2 = i64.extend16_s v0
  v3 = i64.extend32_s v0
  v4 = i64.add v1 v2
  v5 = i64.add v4 v3
  return v5
  }
}
"#;
    assert_jit_matches_interp(
        src64,
        &[
            vec![Value::I64(0x0000_0000_0000_00ff)],
            vec![Value::I64(0x0000_0000_8000_0080)], // bit7, bit31 both set
            vec![Value::I64(0x1234_5678_9abc_def0u64 as i64)],
            vec![Value::I64(-1)],
            vec![Value::I64(0)],
            vec![Value::I64(i64::MIN)],
        ],
    );
}

#[test]
fn jit_matches_interp_loop_with_back_edge() {
    // sum = 1 + 2 + ... + n via a back-edge loop with block parameters — exercises
    // br / br_if and multi-block SSA lowering.
    let src = r#"
func (i32) -> (i32) {
block 0 (v0: i32) {
  v1 = i32.const 0
  br 1(v0, v1)
}
block 1 (v2: i32, v3: i32) {
  v4 = i32.add v3 v2
  v5 = i32.const -1
  v6 = i32.add v2 v5
  br_if v6 1(v6, v4) 2(v4)
}
block 2 (v7: i32) {
  return v7
  }
}
"#;
    let inputs: Vec<Vec<Value>> = [1, 2, 5, 10, 100, 1000]
        .iter()
        .map(|n| i32s(&[*n]))
        .collect();
    assert_jit_matches_interp(src, &inputs);
}

#[test]
fn jit_matches_interp_mem_store_load_roundtrip() {
    // Store an i64 at the given address, read it back — exercises the §4 masking
    // lowering (mem_base + ((addr+offset) & mask)) against the interpreter.
    let src = r#"
memory 16

func (i64, i64) -> (i64) {
block 0 (v0: i64, v1: i64) {
  i64.store v0 v1
  v2 = i64.load v0
  return v2
  }
}
"#;
    assert_jit_matches_interp(
        src,
        &[
            vec![Value::I64(0), Value::I64(0x0123_4567_89AB_CDEF)],
            vec![Value::I64(64), Value::I64(-1)],
            vec![Value::I64(65528), Value::I64(42)], // last aligned 8-byte slot (2^16-8)
        ],
    );
}

// ---- §12 atomics: interp (reference) == JIT (hardware atomics) ----

#[test]
fn jit_matches_interp_atomic_rmw() {
    // Each RMW op at i32 and i64: seed mem[8], rmw it with the arg, return old + new — pinning both
    // the returned *old* value and the stored *new* value against the interpreter.
    let mk_i32 = (|x: i64| Value::I32(x as i32)) as fn(i64) -> Value;
    let mk_i64 = (|x: i64| Value::I64(x)) as fn(i64) -> Value;
    for (ty, mk) in [("i32", mk_i32), ("i64", mk_i64)] {
        for op in ["add", "sub", "and", "or", "xor", "xchg"] {
            let src = format!(
                "memory 16\n\
                 func ({ty}, {ty}) -> ({ty}) {{\n\
                 block 0 (v0: {ty}, v1: {ty}) {{\n\
                 \x20 v2 = i64.const 8\n\
                 \x20 {ty}.atomic.store v2 v0\n\
                 \x20 v3 = {ty}.atomic.rmw.{op} v2 v1\n\
                 \x20 v4 = {ty}.atomic.load v2\n\
                 \x20 v5 = {ty}.add v3 v4\n\
                 \x20 return v5\n\
                   }}\n\
                 }}\n"
            );
            assert_jit_matches_interp(
                &src,
                &[
                    vec![mk(0x12), mk(0x34)],
                    vec![mk(-1), mk(7)],
                    vec![mk(0x0F0F_0F0F), mk(0x00FF_00FF)],
                ],
            );
        }
    }
}

#[test]
fn jit_matches_interp_atomic_cmpxchg() {
    // Compare-exchange: on a match the replacement is stored; on a mismatch memory is unchanged;
    // either way the *old* value is returned. Return old + new to pin both.
    let src = "memory 16\n\
        func (i64, i64, i64) -> (i64) {\n\
        block 0 (v0: i64, v1: i64, v2: i64) {\n\
        \x20 v3 = i64.const 16\n\
        \x20 i64.atomic.store v3 v0\n\
        \x20 v4 = i64.atomic.cmpxchg v3 v1 v2\n\
        \x20 v5 = i64.atomic.load v3\n\
        \x20 v6 = i64.add v4 v5\n\
        \x20 return v6\n\
          }\n\
        }\n";
    assert_jit_matches_interp(
        src,
        &[
            vec![Value::I64(5), Value::I64(5), Value::I64(99)], // match → writes 99
            vec![Value::I64(5), Value::I64(6), Value::I64(99)], // mismatch → unchanged
            vec![Value::I64(-1), Value::I64(-1), Value::I64(0)],
        ],
    );
}

#[test]
fn jit_matches_interp_atomic_aliases_plain_memory() {
    // Atomics and plain loads/stores are the *same* linear memory: an atomic store is seen by a
    // plain load, and an atomic load sees a plain store.
    let src = "memory 16\n\
        func (i64) -> (i64) {\n\
        block 0 (v0: i64) {\n\
        \x20 v1 = i64.const 24\n\
        \x20 i64.atomic.store v1 v0\n\
        \x20 v2 = i64.load v1\n\
        \x20 i64.store v1 v2\n\
        \x20 v3 = i64.atomic.load v1\n\
        \x20 return v3\n\
          }\n\
        }\n";
    assert_jit_matches_interp(src, &[vec![Value::I64(0xDEAD_BEEF)], vec![Value::I64(-5)]]);
}

#[test]
fn jit_atomic_unaligned_traps_both() {
    // A misaligned atomic effective address traps (MemoryFault) identically on both backends — the
    // §12 natural-alignment requirement (offset 4 is 4- but not 8-aligned ⇒ an i64 atomic traps).
    // The JIT trap is the software alignment guard (not the hardware guard page), so it is portable.
    let src = "memory 16\n\
        func () -> (i64) {\n\
        block 0 () {\n\
        \x20 v0 = i64.const 4\n\
        \x20 v1 = i64.const 1\n\
        \x20 v2 = i64.atomic.rmw.add v0 v1\n\
        \x20 return v2\n\
          }\n\
        }\n";
    let m = parse_module(src).expect("parse");
    verify_module(&m).expect("verify");
    let mut fuel = 100_000u64;
    assert_eq!(
        run(&m, 0, &[], &mut fuel),
        Err(Trap::MemoryFault),
        "interp: unaligned atomic must trap"
    );
    assert!(
        matches!(
            compile_and_run(&m, 0, &[]).expect("jit"),
            JitOutcome::Trapped(TrapKind::MemoryFault)
        ),
        "jit: unaligned atomic must detect-and-kill"
    );
}

#[test]
fn jit_matches_interp_orderings_and_fence() {
    // The C11 ordering suffixes and `atomic.fence` lower on the JIT (all seq-cst, a sound
    // strengthening) and match the interpreter exactly — release-store 5, acquire-load it, fence,
    // relaxed rmw +3, then read 8; returns 5 + 8 = 13.
    let src = r#"
memory 16
func () -> (i64) {
block 0 () {
  v0 = i64.const 0
  v1 = i64.const 5
  i64.atomic.store v0 v1
  v2 = i64.atomic.load v0
  atomic.fence
  atomic.fence.acquire
  v3 = i64.const 3
  v4 = i64.atomic.rmw.add v0 v3
  v5 = i64.atomic.load v0
  v6 = i64.add v2 v5
  return v6
  }
}
"#;
    assert_jit_matches_interp(src, &[vec![]]);
}

#[test]
fn jit_matches_interp_mem_narrow_store_load() {
    // store8 keeps the low byte; load8_u zero-extends, load8_s sign-extends.
    let src = r#"
memory 16

func (i64, i32) -> (i32) {
block 0 (v0: i64, v1: i32) {
  i32.store8 v0 v1
  v2 = i32.load8_u v0
  v3 = i32.load8_s v0
  v4 = i32.add v2 v3
  return v4
  }
}
"#;
    assert_jit_matches_interp(
        src,
        &[
            vec![Value::I64(0), Value::I32(0x1FF)], // truncates to 0xFF
            vec![Value::I64(10), Value::I32(0x80)], // 128: u=128, s=-128
            vec![Value::I64(7), Value::I32(0x41)],  // 'A'
        ],
    );
}

#[test]
fn jit_matches_interp_mem_masking_aliases_out_of_window() {
    // I1: an out-of-window address must alias back via the mask, identically in the
    // JIT and the interpreter. Store at offset 8, read at (2^16 + 8) — same cell.
    let src = r#"
memory 16

func (i64) -> (i64) {
block 0 (v0: i64) {
  v1 = i64.const 8
  i64.store v1 v0
  v2 = i64.const 65544
  v3 = i64.load v2
  return v3
  }
}
"#;
    assert_jit_matches_interp(src, &[vec![Value::I64(0xDEAD_BEEF)], vec![Value::I64(-99)]]);
}

// ---- br_table, trapping ops, unreachable ----

#[test]
fn jit_matches_interp_br_table() {
    let src = r#"
func (i32) -> (i32) {
block 0 (v0: i32) {
  br_table v0 [1(), 2(), 3()] 4()
}
block 1 () {
  v1 = i32.const 10
  return v1
}
block 2 () {
  v2 = i32.const 20
  return v2
}
block 3 () {
  v3 = i32.const 30
  return v3
}
block 4 () {
  v4 = i32.const 99
  return v4
  }
}
"#;
    assert_jit_matches_interp(
        src,
        &[
            i32s(&[0]),
            i32s(&[1]),
            i32s(&[2]),
            i32s(&[3]),  // out of range -> default
            i32s(&[-1]), // huge unsigned -> default
        ],
    );
}

#[test]
fn jit_matches_interp_br_table_with_args() {
    let src = r#"
func (i32, i32) -> (i32) {
block 0 (v0: i32, v1: i32) {
  br_table v0 [1(v1), 2(v1)] 3(v1)
}
block 1 (v2: i32) {
  v3 = i32.const 1
  v4 = i32.add v2 v3
  return v4
}
block 2 (v5: i32) {
  v6 = i32.const 2
  v7 = i32.add v5 v6
  return v7
}
block 3 (v8: i32) {
  return v8
  }
}
"#;
    assert_jit_matches_interp(src, &[i32s(&[0, 100]), i32s(&[1, 100]), i32s(&[9, 100])]);
}

#[test]
fn jit_matches_interp_div_rem_signed() {
    let src = r#"
func (i32, i32) -> (i32) {
block 0 (v0: i32, v1: i32) {
  v2 = i32.div_s v0 v1
  v3 = i32.rem_s v0 v1
  v4 = i32.add v2 v3
  return v4
  }
}
"#;
    assert_jit_matches_interp(
        src,
        &[
            i32s(&[7, 3]),
            i32s(&[-7, 3]),
            i32s(&[7, -3]),
            i32s(&[100, 7]),
            i32s(&[10, 0]),        // div/rem by zero -> interp traps -> skipped
            i32s(&[i32::MIN, -1]), // div_s overflow -> interp traps -> skipped
        ],
    );
}

#[test]
fn jit_matches_interp_rem_s_int_min_neg_one() {
    // i32.rem_s INT_MIN, -1 = 0 with NO trap (wasm special case). This input is *not*
    // skipped, so the JIT must lower srem to give 0 (not a hardware overflow trap).
    let src = r#"
func (i32, i32) -> (i32) {
block 0 (v0: i32, v1: i32) {
  v2 = i32.rem_s v0 v1
  return v2
  }
}
"#;
    assert_jit_matches_interp(src, &[i32s(&[i32::MIN, -1]), i32s(&[7, 3]), i32s(&[-7, 3])]);
}

#[test]
fn jit_matches_interp_div_rem_unsigned() {
    let src = r#"
func (i32, i32) -> (i32) {
block 0 (v0: i32, v1: i32) {
  v2 = i32.div_u v0 v1
  v3 = i32.rem_u v0 v1
  v4 = i32.add v2 v3
  return v4
  }
}
"#;
    assert_jit_matches_interp(
        src,
        &[i32s(&[100, 7]), i32s(&[-1, 3]), i32s(&[5, 0])], // /0 skipped
    );
}

#[test]
fn jit_matches_interp_trapping_trunc() {
    let src = r#"
func (f64) -> (i32) {
block 0 (v0: f64) {
  v1 = i32.trunc_f64_s v0
  return v1
  }
}
"#;
    assert_jit_matches_interp(
        src,
        &[
            f64s(&[3.9]),
            f64s(&[-3.9]),
            f64s(&[100.0]),
            f64s(&[f64::NAN]), // traps -> skipped
            f64s(&[1e18]),     // out of range -> traps -> skipped
        ],
    );
}

#[test]
fn jit_matches_interp_unreachable_in_untaken_branch() {
    // The JIT compiles the `unreachable` block (a trap) but must not execute it when
    // the branch is not taken. v0 != 0 -> returns 5; v0 == 0 -> interp traps -> skipped.
    let src = r#"
func (i32) -> (i32) {
block 0 (v0: i32) {
  br_if v0 1() 2()
}
block 1 () {
  v1 = i32.const 5
  return v1
}
block 2 () {
  unreachable
  }
}
"#;
    assert_jit_matches_interp(src, &[i32s(&[1]), i32s(&[42]), i32s(&[0])]);
}

#[test]
fn jit_matches_interp_no_args_const() {
    let src = r#"
func () -> (i32) {
block 0 () {
  v0 = i32.const 42
  return v0
  }
}
"#;
    assert_jit_matches_interp(src, &[vec![]]);
}

// ---- floats + conversions ----

fn f64s(xs: &[f64]) -> Vec<Value> {
    xs.iter().map(|x| Value::F64(*x)).collect()
}

#[test]
fn jit_matches_interp_f64_arith() {
    let src = r#"
func (f64, f64) -> (f64) {
block 0 (v0: f64, v1: f64) {
  v2 = f64.add v0 v1
  v3 = f64.mul v2 v0
  v4 = f64.sub v3 v1
  v5 = f64.div v4 v0
  return v5
  }
}
"#;
    assert_jit_matches_interp(
        src,
        &[
            f64s(&[3.0, 4.0]),
            f64s(&[-1.5, 2.25]),
            f64s(&[1.0, 0.0]), // division by zero -> +inf
            f64s(&[f64::INFINITY, 1.0]),
            f64s(&[f64::NAN, 2.0]), // NaN propagation
        ],
    );
}

#[test]
fn jit_matches_interp_f32_unary_and_minmax() {
    let src = r#"
func (f32, f32) -> (f32) {
block 0 (v0: f32, v1: f32) {
  v2 = f32.abs v0
  v3 = f32.neg v1
  v4 = f32.min v2 v3
  v5 = f32.max v4 v1
  v6 = f32.sqrt v5
  v7 = f32.ceil v6
  v8 = f32.copysign v7 v1
  return v8
  }
}
"#;
    let f32s = |a: f32, b: f32| vec![Value::F32(a), Value::F32(b)];
    assert_jit_matches_interp(
        src,
        &[
            f32s(4.0, -9.0),
            f32s(-2.5, 3.5),
            f32s(0.0, -0.0), // signed-zero handling in min/max/copysign
            f32s(f32::NAN, 1.0),
            f32s(2.0, f32::INFINITY),
        ],
    );
}

#[test]
fn jit_matches_interp_float_compares() {
    let src = r#"
func (f64, f64) -> (i32) {
block 0 (v0: f64, v1: f64) {
  v2 = f64.lt v0 v1
  v3 = f64.ge v0 v1
  v4 = f64.ne v0 v1
  v5 = i32.add v2 v3
  v6 = i32.add v5 v4
  return v6
  }
}
"#;
    assert_jit_matches_interp(
        src,
        &[
            f64s(&[1.0, 2.0]),
            f64s(&[2.0, 2.0]),
            f64s(&[f64::NAN, 1.0]), // NaN: lt/ge false, ne true (unordered)
            f64s(&[-0.0, 0.0]),     // equal
        ],
    );
}

#[test]
fn jit_matches_interp_int_extend_wrap() {
    let src = r#"
func (i32, i64) -> (i64) {
block 0 (v0: i32, v1: i64) {
  v2 = i64.extend_i32_s v0
  v3 = i64.extend_i32_u v0
  v4 = i32.wrap_i64 v1
  v5 = i64.extend_i32_s v4
  v6 = i64.add v2 v3
  v7 = i64.add v6 v5
  return v7
  }
}
"#;
    assert_jit_matches_interp(
        src,
        &[
            vec![Value::I32(-1), Value::I64(0x1_0000_0007)],
            vec![Value::I32(i32::MIN), Value::I64(-1)],
            vec![Value::I32(123456), Value::I64(0xDEAD_BEEF_CAFE)],
        ],
    );
}

#[test]
fn jit_matches_interp_int_float_conversions() {
    // i32 -> f64 (signed/unsigned), back via saturating trunc; reinterpret too.
    let src = r#"
func (i32, f64) -> (i64) {
block 0 (v0: i32, v1: f64) {
  v2 = f64.convert_i32_s v0
  v3 = f64.convert_i32_u v0
  v4 = f64.add v2 v3
  v5 = f64.add v4 v1
  v6 = i64.trunc_sat_f64_s v5
  v7 = i64.reinterpret_f64 v5
  v8 = i64.add v6 v7
  return v8
  }
}
"#;
    assert_jit_matches_interp(
        src,
        &[
            vec![Value::I32(-1), Value::F64(0.5)],
            vec![Value::I32(1000), Value::F64(-3.5)],
            vec![Value::I32(i32::MIN), Value::F64(1e18)], // saturates on trunc
            vec![Value::I32(7), Value::F64(f64::NAN)],    // trunc_sat NaN -> 0
        ],
    );
}

// ---- calls ----

/// The JIT trap kind an interpreter `Trap` should correspond to, or `None` for traps this harness
/// does not assert (memory-guard fault, stack). `OutOfFuel` *is* now modeled by the JIT (counted fuel,
/// INTERP_PERF.md "Fuel unification"), but this differential runs unarmed (no fuel budget) as a
/// correctness/miscompile oracle, so its runs never exhaust — cross-engine `OutOfFuel` parity is
/// asserted where it is actually exercised, in `jit_fuzz` (`jit_matches_interp_under_tight_fuel`) and
/// `jit_fuel`. Leaving it unmapped here is therefore correct: an unarmed run cannot produce it.
fn interp_trap_kind(t: &Trap) -> Option<TrapKind> {
    let asserted = matches!(
        t,
        Trap::DivByZero
            | Trap::IntOverflow
            | Trap::BadConversion
            | Trap::Unreachable
            | Trap::IndirectCallType
            | Trap::CapFault
    );
    // The kind itself is the shared wire code, never a second table (#1735).
    asserted.then(|| TrapKind::from_code(t.code() as u32).expect("a trap kind"))
}

/// Run the differential check against function index `idx` (not just 0): the JIT and
/// interpreter must agree on the result **and on whether/why they trap** (§18).
fn assert_jit_matches_interp_at(src: &str, idx: u32, inputs: &[Vec<Value>]) {
    let m = parse_module(src).expect("parse");
    verify_module(&m).expect("verify");
    let results_ty = m.funcs[idx as usize].results.clone();
    for args in inputs {
        let mut fuel = 10_000_000u64;
        let interp = run(&m, idx, args, &mut fuel);

        let slots: Vec<i64> = args.iter().copied().map(to_slot).collect();
        let outcome = match compile_and_run(&m, idx, &slots) {
            Ok(o) => o,
            Err(JitError::Unsupported(_)) => return, // op not lowered yet — skip module
            Err(JitError::Backend(msg)) if msg.contains("Allocation error") => return, // transient host OOM (Windows commit limit), not a divergence
            Err(e) => panic!("JIT failed to compile {src:?}: {e:?}"),
        };

        compare_outcome(interp, outcome, &results_ty, src, args);
    }
}

/// §12 fibers are **platform-gated** in the JIT: where the `temen-fiber` stack-switch substrate exists
/// the JIT lowers `cont.*` to its host fiber runtime (the happy path is covered by the interp↔JIT
/// differential in `jit_fibers.rs`); everywhere else it must cleanly **bail** `Unsupported` so the
/// differential harness skips fiber modules rather than mis-compiling them. The expectation is the JIT's
/// own `fiber_supported()` (the `fiber_rt` cfg) — the single source of truth, not a re-derived target set.
#[test]
fn jit_fiber_support_is_platform_gated() {
    let supported = temen_jit::fiber_supported();
    let srcs = [
        // cont.new + cont.resume
        "func () -> (i64) {\n\
         block 0 () {\n\
         \x20 v0 = ref.func 1\n\
         \x20 v1 = i64.const 4096\n\
         \x20 v2 = cont.new v0 v1\n\
         \x20 v3 = i64.const 0\n\
         \x20 v4, v5 = cont.resume v2 v3\n\
         \x20 return v5\n\
           }\n\
         }\n\
         func (i64, i64) -> (i64) {\nblock 0 (v0: i64, v1: i64) {\n  return v1\n  }\n}\n",
        // suspend
        "func (i64, i64) -> (i64) {\n\
         block 0 (v0: i64, v1: i64) {\n\
         \x20 v2 = suspend v1\n\
         \x20 return v2\n\
           }\n\
         }\n",
    ];
    for src in srcs {
        let m = parse_module(src).expect("parse");
        verify_module(&m).expect("verify");
        let bailed = matches!(compile_and_run(&m, 0, &[0]), Err(JitError::Unsupported(_)));
        assert_eq!(
            bailed, !supported,
            "fiber lowering gating mismatch (supported={supported}): {src:?}"
        );
    }
}

/// Assert a single interpreter result and JIT outcome agree (value-equal, or the same
/// trap kind / exit code; traps the JIT doesn't model are not asserted).
fn compare_outcome(
    interp: Result<Vec<Value>, Trap>,
    outcome: JitOutcome,
    results_ty: &[ValType],
    src: &str,
    args: &[Value],
) {
    match (interp, outcome) {
        (Ok(want), JitOutcome::Returned(got_slots)) => {
            let got: Vec<Value> = results_ty
                .iter()
                .zip(got_slots)
                .map(|(t, s)| from_slot(*t, s))
                .collect();
            assert_eq!(want.len(), got.len(), "result arity mismatch on {src:?}");
            for (w, g) in want.iter().zip(&got) {
                assert!(
                    values_equal(w, g),
                    "interp/JIT disagree on {src:?} for {args:?}: {want:?} vs {got:?}"
                );
            }
        }
        (Err(trap), JitOutcome::Trapped(kind)) => {
            // A trap the JIT models must match in kind; one it doesn't model (e.g.
            // memory-guard fault) is fine either way.
            if let Some(want) = interp_trap_kind(&trap) {
                assert_eq!(
                    kind, want,
                    "JIT trapped {kind:?} but interp trapped {trap:?} on {src:?} for {args:?}"
                );
            }
        }
        (Err(trap), JitOutcome::Returned(_)) => {
            // OK only if it's a trap the JIT doesn't model (e.g. memory-guard fault).
            assert!(
                interp_trap_kind(&trap).is_none(),
                "interp trapped {trap:?} but JIT returned on {src:?} for {args:?}"
            );
        }
        (Err(Trap::Exit(want)), JitOutcome::Exited(got)) => {
            assert_eq!(want, got, "exit code mismatch on {src:?} for {args:?}");
        }
        (interp, outcome) => {
            panic!("interp/JIT outcome mismatch on {src:?} for {args:?}: {interp:?} vs {outcome:?}")
        }
    }
}

#[test]
fn jit_matches_interp_direct_call() {
    // f1 = square; f0 calls f1 twice and sums — exercises direct call + mem_base
    // threading (no memory here, but the ABI still passes it).
    let src = r#"
func (i32, i32) -> (i32) {
block 0 (v0: i32, v1: i32) {
  v2 = call 1 (v0)
  v3 = call 1 (v1)
  v4 = i32.add v2 v3
  return v4
  }
}

func (i32) -> (i32) {
block 0 (v0: i32) {
  v1 = i32.mul v0 v0
  return v1
  }
}
"#;
    assert_jit_matches_interp_at(src, 0, &[i32s(&[3, 4]), i32s(&[-2, 5]), i32s(&[0, 0])]);
}

#[test]
fn jit_matches_interp_call_through_memory() {
    // The callee writes to the window; the caller reads it back — confirms mem_base
    // is threaded so both frames address the same window.
    let src = r#"
memory 16

func (i64, i64) -> (i64) {
block 0 (v0: i64, v1: i64) {
  v2 = call 1 (v0, v1)
  v3 = i64.load v0
  return v3
  }
}

func (i64, i64) -> (i64) {
block 0 (v0: i64, v1: i64) {
  i64.store v0 v1
  v2 = i64.const 0
  return v2
  }
}
"#;
    assert_jit_matches_interp_at(
        src,
        0,
        &[
            vec![Value::I64(16), Value::I64(0xCAFE)],
            vec![Value::I64(128), Value::I64(-7)],
        ],
    );
}

// f1 = +10, f2 = *2, both (i32)->(i32); f0 dispatches indirectly. Index masks into the
// power-of-two-padded table: 1->f1, 2->f2, 0->f0 (type mismatch -> trap), 3->padding.
const INDIRECT: &str = r#"
func (i32, i32) -> (i32) {
block 0 (v0: i32, v1: i32) {
  v2 = call.dyn (i32) -> (i32) v0 (v1)
  return v2
  }
}

func (i32) -> (i32) {
block 0 (v0: i32) {
  v1 = i32.const 10
  v2 = i32.add v0 v1
  return v2
  }
}

func (i32) -> (i32) {
block 0 (v0: i32) {
  v1 = i32.const 2
  v2 = i32.mul v0 v1
  return v2
  }
}
"#;

#[test]
fn jit_matches_interp_call_indirect() {
    assert_jit_matches_interp_at(
        INDIRECT,
        0,
        &[
            i32s(&[1, 5]),  // -> f1(5) = 15
            i32s(&[2, 5]),  // -> f2(5) = 10
            i32s(&[1, -3]), // -> f1(-3) = 7
            i32s(&[0, 5]),  // wrong type (f0) -> interp traps -> skipped
            i32s(&[3, 5]),  // padding slot -> interp traps -> skipped
        ],
    );
}

#[test]
fn jit_matches_interp_ref_func_indirect() {
    // `ref.func 2` materializes the index of f2 (*2); dispatch through it.
    let src = r#"
func (i32) -> (i32) {
block 0 (v0: i32) {
  v1 = ref.func 2
  v2 = call.dyn (i32) -> (i32) v1 (v0)
  return v2
  }
}

func (i32) -> (i32) {
block 0 (v0: i32) {
  v1 = i32.const 10
  v2 = i32.add v0 v1
  return v2
  }
}

func (i32) -> (i32) {
block 0 (v0: i32) {
  v1 = i32.const 2
  v2 = i32.mul v0 v1
  return v2
  }
}
"#;
    assert_jit_matches_interp_at(src, 0, &[i32s(&[5]), i32s(&[-4]), i32s(&[0])]);
}

#[test]
fn jit_matches_interp_return_call_indirect() {
    let src = r#"
func (i32, i32) -> (i32) {
block 0 (v0: i32, v1: i32) {
  return_call.dyn (i32) -> (i32) v0 (v1)
  }
}

func (i32) -> (i32) {
block 0 (v0: i32) {
  v1 = i32.const 10
  v2 = i32.add v0 v1
  return v2
  }
}

func (i32) -> (i32) {
block 0 (v0: i32) {
  v1 = i32.const 2
  v2 = i32.mul v0 v1
  return v2
  }
}
"#;
    assert_jit_matches_interp_at(src, 0, &[i32s(&[1, 5]), i32s(&[2, 5]), i32s(&[0, 5])]);
}

#[test]
fn jit_matches_interp_return_call_tail_recursion() {
    // Tail-recursive factorial accumulator f(n, acc) = n==0 ? acc : f(n-1, acc*n) via
    // `return_call` — must run in O(1) native stack and agree with the interpreter.
    // Values flow between blocks only through block parameters (block-local SSA).
    let src = r#"
func (i32, i32) -> (i32) {
block 0 (v0: i32, v1: i32) {
  v2 = i32.eqz v0
  br_if v2 1(v1) 2(v0, v1)
}
block 1 (v3: i32) {
  return v3
}
block 2 (v4: i32, v5: i32) {
  v6 = i32.mul v5 v4
  v7 = i32.const -1
  v8 = i32.add v4 v7
  return_call 0(v8, v6)
  }
}
"#;
    assert_jit_matches_interp_at(
        src,
        0,
        &[
            vec![Value::I32(1), Value::I32(1)],
            vec![Value::I32(5), Value::I32(1)],
            vec![Value::I32(10), Value::I32(1)],
        ],
    );
}

#[test]
fn jit_matches_interp_float_mem_roundtrip() {
    let src = r#"
memory 16

func (i64, f64) -> (f64) {
block 0 (v0: i64, v1: f64) {
  f64.store v0 v1
  v2 = f64.load v0
  return v2
  }
}
"#;
    assert_jit_matches_interp(
        src,
        &[
            vec![Value::I64(0), Value::F64(123.456)],
            vec![Value::I64(32), Value::F64(-2.5)],
            vec![Value::I64(65528), Value::F64(f64::INFINITY)],
        ],
    );
}

/// Escape-oracle over the **§1a growth path**, deterministic and cross-platform: grow a *reserved-
/// tail* page (above the backed prefix) via the Memory cap, store a known marker into it, and assert
/// both backends leave a byte-identical window whose tail page actually holds the marker. The
/// `_with_host` capture now snapshots the low 256 KiB (`SNAP_CAP`), tail included, so a grown page
/// that the JIT mis-grew / mis-masked / failed to commit-for-snapshot would diverge here. Unlike the
/// random `gen_memory_program` (whose completing runs rarely leave non-zero *tail* content — so its
/// tail comparison is largely vacuous), this pins the path non-vacuously, on unix **and** windows
/// (the JIT + Memory cap exist on both). `OFF` is a multiple of 16 KiB, so the single mapped page is
/// page-aligned on 4 KiB and 16 KiB hosts alike.
fn rt_capture_mem(out: &temen_runtime::RunOutput, len: usize) -> Vec<u8> {
    let mut buf = vec![0u8; len];
    if let Some(mem) = out.memory.as_ref() {
        let guard = temen_ir::module_null_guard() as usize;
        let page = (temen_runtime::host_page_size() as usize).max(4096);
        let cap = (mem.window_size() as usize).min(len);
        let mut off = guard;
        while off < cap {
            let chunk = page.min(cap - off);
            let mut tmp = vec![0u8; chunk];
            if mem.read_bytes(off as u64, &mut tmp).is_ok() {
                buf[off..off + chunk].copy_from_slice(&tmp);
            }
            off += chunk;
        }
    }
    buf
}

fn rt_run_cap_pair(
    m: &temen_ir::Module,
    args: &[i64],
    mut mk_cfg: impl FnMut(temen_runtime::RunMode) -> temen_runtime::RunConfig,
) -> (temen_runtime::RunOutput, temen_runtime::RunOutput) {
    let bc_eng = temen_runtime::compile_bytecode(m).expect("bytecode compiles");
    let bc = temen_runtime::run(bc_eng, 0, args, mk_cfg(temen_runtime::RunMode::Cooperative));
    let cl_eng = temen_runtime::compile_cranelift(m).expect("cranelift compiles");
    let cl = temen_runtime::run(cl_eng, 0, args, mk_cfg(temen_runtime::RunMode::Parallel));
    (bc, cl)
}

#[cfg(any(unix, windows))]
#[test]
fn jit_cap_memory_escape_oracle_grown_tail() {
    const OFF: u64 = 80 * 1024; // 81920 = 5 * 16 KiB: in the tail (prefix is 64 KiB), page-aligned
    const MARKER: i64 = 0x0123_4567_89ab_cdefu64 as i64;
    let src = format!(
        "memory 16\n\
         func (i32) -> (i64) {{\n\
         block 0 (v0: i32) {{\n\
         \x20 v1 = i64.const {OFF}\n\
         \x20 v2 = i64.const 4096\n\
         \x20 v3 = i32.const 3\n\
         \x20 v4 = call.cap 3 0 (i64, i64, i32) -> (i64) v0 (v1, v2, v3)\n\
         \x20 v5 = i64.const {OFF}\n\
         \x20 v6 = i64.const {MARKER}\n\
         \x20 i64.store v5 v6\n\
         \x20 v7 = i64.load v5\n\
         \x20 return v7\n\
           }}\n\
         }}\n"
    );
    let m = parse_module(&src).expect("parse");
    verify_module(&m).expect("verify");

    let mh = i64::from(temen_ir::handles::pack(0, 1));
    let (bc, cl) = rt_run_cap_pair(&m, &[mh], |mode| temen_runtime::RunConfig {
        mode,
        reserved_size_log2: Some(18),
        initial_grants: vec![temen_runtime::InitialGrant {
            name: "memory".into(),
            kind: temen_runtime::GrantKind::AddressSpace {
                base: 0,
                size: u64::MAX,
            },
        }],
        ..temen_runtime::RunConfig::default()
    });
    assert_eq!(bc.exit, temen_kernel::ContextExit::Returned(vec![MARKER]));
    assert_eq!(cl.exit, temen_kernel::ContextExit::Returned(vec![MARKER]));
    let mut b_tail = [0u8; 8];
    let mut c_tail = [0u8; 8];
    bc.memory
        .as_ref()
        .expect("bc mem")
        .read_bytes(OFF, &mut b_tail)
        .expect("bc tail read");
    cl.memory
        .as_ref()
        .expect("cl mem")
        .read_bytes(OFF, &mut c_tail)
        .expect("cl tail read");
    assert_eq!(b_tail, MARKER.to_le_bytes());
    assert_eq!(c_tail, MARKER.to_le_bytes());
}

#[cfg(any(unix, windows))]
#[test]
fn jit_cap_shared_region_aliases_differential() {
    const MARKER: i64 = 0x0123_4567_89ab_cdefu64 as i64;
    let src = format!(
        "memory 18\n\
         func (i32) -> (i64) {{\n\
         block 0 (v0: i32) {{\n\
         \x20 v1 = call.cap 4 3 () -> (i64) v0 ()\n\
         \x20 v2 = i64.const 0\n\
         \x20 vwa = i64.const 65536\n\
         \x20 vwb = i64.add vwa v1\n\
         \x20 v3 = i32.const 3\n\
         \x20 v4 = call.cap 4 0 (i64, i64, i64, i32) -> (i64) v0 (vwa, v2, v1, v3)\n\
         \x20 v5 = call.cap 4 0 (i64, i64, i64, i32) -> (i64) v0 (vwb, v2, v1, v3)\n\
         \x20 v6 = i64.const {MARKER}\n\
         \x20 i64.store vwa v6\n\
         \x20 v7 = i64.load vwb\n\
         \x20 return v7\n\
           }}\n\
         }}\n"
    );
    let m = parse_module(&src).expect("parse");
    verify_module(&m).expect("verify");

    let region_len = 1usize << 16;
    let rh = i64::from(temen_ir::handles::pack(0, 1));
    let (bc, cl) = rt_run_cap_pair(&m, &[rh], |mode| {
        let reg = temen_runtime::RuntimeSharedRegion::try_new_embedder(
            region_len as u64,
            1,
            temen_kernel::MemSpaceId(1),
            true,
        )
        .expect("shared region");
        temen_runtime::RunConfig {
            mode,
            initial_grants: vec![temen_runtime::InitialGrant {
                name: "reg".into(),
                kind: temen_runtime::GrantKind::SharedRegion(reg),
            }],
            ..temen_runtime::RunConfig::default()
        }
    });
    assert_eq!(bc.exit, temen_kernel::ContextExit::Returned(vec![MARKER]));
    assert_eq!(cl.exit, temen_kernel::ContextExit::Returned(vec![MARKER]));
    let bmem = rt_capture_mem(&bc, 1 << 18);
    let cmem = rt_capture_mem(&cl, 1 << 18);
    assert_eq!(
        bmem, cmem,
        "bytecode/cranelift shared-region windows diverge"
    );
    assert_eq!(
        &bmem[65536..65544],
        &MARKER.to_le_bytes(),
        "the marker must be present at window offset 65536 (non-vacuous)"
    );
}

#[cfg(any(unix, windows))]
#[test]
fn jit_cap_ending_an_alias_leaves_the_region_alone_differential() {
    const MARKER: i64 = 0x0123_4567_89ab_cdefu64 as i64;
    const EEXIST: i64 = -17;
    let src = format!(
        "memory 18\n\
         func (i32, i32) -> (i64, i64, i64, i64, i64, i64, i64) {{\n\
         block 0 (vr: i32, vm: i32) {{\n\
         \x20 vg = call.cap 4 3 () -> (i64) vr ()\n\
         \x20 v0 = i64.const 0\n\
         \x20 vrw = i32.const 3\n\
         \x20 vnone = i32.const 0\n\
         \x20 va = i64.const 65536\n\
         \x20 vb = i64.add va vg\n\
         \x20 m1 = call.cap 4 0 (i64, i64, i64, i32) -> (i64) vr (va, v0, vg, vrw)\n\
         \x20 m2 = call.cap 4 0 (i64, i64, i64, i32) -> (i64) vr (vb, v0, vg, vrw)\n\
         \x20 vk = i64.const {MARKER}\n\
         \x20 i64.store va vk\n\
         \x20 m3 = call.cap 3 0 (i64, i64, i32) -> (i64) vm (va, vg, vrw)\n\
         \x20 r1 = i64.load va\n\
         \x20 vx = i64.const 17\n\
         \x20 i64.store va vx\n\
         \x20 r2 = i64.load vb\n\
         \x20 m5 = call.cap 3 2 (i64, i64, i32) -> (i64) vm (va, vg, vnone)\n\
         \x20 m6 = call.cap 3 0 (i64, i64, i32) -> (i64) vm (va, vg, vrw)\n\
         \x20 vy = i64.const 34\n\
         \x20 i64.store va vy\n\
         \x20 r3 = i64.load vb\n\
         \x20 m7 = call.cap 4 0 (i64, i64, i64, i32) -> (i64) vr (va, v0, vg, vrw)\n\
         \x20 vk2 = i64.const 51\n\
         \x20 i64.store va vk2\n\
         \x20 m8 = call.cap 3 1 (i64, i64) -> (i64) vm (va, vg)\n\
         \x20 r4 = i64.load vb\n\
         \x20 m9 = call.cap 4 0 (i64, i64, i64, i32) -> (i64) vr (va, v0, vg, vrw)\n\
         \x20 vk3 = i64.const 68\n\
         \x20 i64.store va vk3\n\
         \x20 m10 = call.cap 4 1 (i64, i64) -> (i64) vr (va, vg)\n\
         \x20 r5 = i64.load vb\n\
         \x20 return m3 r1 r2 r3 r4 r5 m6\n\
           }}\n\
         }}\n"
    );
    let m = parse_module(&src).expect("parse");
    verify_module(&m).expect("verify");

    let region_len = 1usize << 16;
    let args = [
        i64::from(temen_ir::handles::pack(0, 1)),
        i64::from(temen_ir::handles::pack(1, 1)),
    ];
    let (bc, cl) = rt_run_cap_pair(&m, &args, |mode| {
        let reg = temen_runtime::RuntimeSharedRegion::try_new_embedder(
            region_len as u64,
            1,
            temen_kernel::MemSpaceId(1),
            true,
        )
        .expect("shared region");
        temen_runtime::RunConfig {
            mode,
            initial_grants: vec![
                temen_runtime::InitialGrant {
                    name: "reg".into(),
                    kind: temen_runtime::GrantKind::SharedRegion(reg),
                },
                temen_runtime::InitialGrant {
                    name: "memory".into(),
                    kind: temen_runtime::GrantKind::AddressSpace {
                        base: 0,
                        size: u64::MAX,
                    },
                },
            ],
            ..temen_runtime::RunConfig::default()
        }
    });
    let want = vec![EEXIST, MARKER, 17, 17, 51, 68, 0];
    assert_eq!(bc.exit, temen_kernel::ContextExit::Returned(want.clone()));
    assert_eq!(cl.exit, temen_kernel::ContextExit::Returned(want));
    assert_eq!(rt_capture_mem(&bc, 1 << 18), rt_capture_mem(&cl, 1 << 18));
}

#[cfg(any(unix, windows))]
#[test]
fn jit_cap_host_write_into_readonly_data_is_refused_differential() {
    const EFAULT: i64 = -14;
    const RO: u64 = 65536;
    let src = format!(
        "data ro {RO} \"\\xab\\xcd\"\n\
         memory 17\n\
         func (i32) -> (i64, i64) {{\n\
         block 0 (v0: i32) {{\n\
         \x20 v1 = i64.const {RO}\n\
         \x20 v2 = i64.const 2\n\
         \x20 v3 = call.cap 0 0 (i64, i64) -> (i64) v0 (v1, v2)\n\
         \x20 v4 = i64.load8_u v1\n\
         \x20 return v3 v4\n\
           }}\n\
         }}\n"
    );
    let m = parse_module(&src).expect("parse");
    verify_module(&m).expect("verify");

    let sh = i64::from(temen_ir::handles::pack(0, 1));
    let (bc, cl) = rt_run_cap_pair(&m, &[sh], |mode| temen_runtime::RunConfig {
        mode,
        reserved_size_log2: Some(18),
        caps: temen_runtime::StdPowerbox::new(b"xy".to_vec()),
        initial_grants: vec![temen_runtime::InitialGrant {
            name: "stdin".into(),
            kind: temen_runtime::GrantKind::Host {
                type_id: temen_ir::cap_id::STREAM,
                inner_handle: temen_runtime::STD_HANDLE_STDIN,
            },
        }],
        ..temen_runtime::RunConfig::default()
    });
    let want = vec![EFAULT, 0xab];
    assert_eq!(bc.exit, temen_kernel::ContextExit::Returned(want.clone()));
    assert_eq!(cl.exit, temen_kernel::ContextExit::Returned(want));
}

#[cfg(any(unix, windows))]
#[test]
fn jit_cap_maps_refuses_the_same_page_op_differential() {
    const ENOMEM: i64 = -12;
    let src = "data ro 983040 \"\\xab\"\n\
         memory 20\n\
         func (i32) -> (i64, i64, i64, i64, i64, i64) {\n\
         block 0 (vm: i32) {\n\
         \x20 vp = call.cap 3 3 () -> (i64) vm ()\n\
         \x20 vr = i32.const 1\n\
         \x20 vrw = i32.const 3\n\
         \x20 a1 = i64.const 65536\n\
         \x20 a2 = i64.const 131072\n\
         \x20 a3 = i64.const 196608\n\
         \x20 a4 = i64.const 262144\n\
         \x20 r1 = call.cap 3 2 (i64, i64, i32) -> (i64) vm (a1, vp, vr)\n\
         \x20 r2 = call.cap 3 2 (i64, i64, i32) -> (i64) vm (a2, vp, vr)\n\
         \x20 r3 = call.cap 3 2 (i64, i64, i32) -> (i64) vm (a3, vp, vr)\n\
         \x20 r4 = call.cap 3 2 (i64, i64, i32) -> (i64) vm (a4, vp, vr)\n\
         \x20 r5 = call.cap 3 2 (i64, i64, i32) -> (i64) vm (a1, vp, vrw)\n\
         \x20 r6 = call.cap 3 2 (i64, i64, i32) -> (i64) vm (a4, vp, vr)\n\
         \x20 return r1 r2 r3 r4 r5 r6\n\
           }\n\
         }\n";
    let m = parse_module(src).expect("parse");
    verify_module(&m).expect("verify");

    // Initial window has 4 protection runs (NULL guard, RW prefix, RO data page, RW suffix);
    // allow 3 interior RO splits (+2 runs each) so the 4th split hits -ENOMEM.
    let maps = 4 + 3 * 2;
    let mh = i64::from(temen_ir::handles::pack(0, 1));
    let (bc, cl) = rt_run_cap_pair(&m, &[mh], |mode| temen_runtime::RunConfig {
        mode,
        reserved_size_log2: Some(21),
        max_mappings: Some(maps),
        initial_grants: vec![temen_runtime::InitialGrant {
            name: "memory".into(),
            kind: temen_runtime::GrantKind::AddressSpace {
                base: 0,
                size: u64::MAX,
            },
        }],
        ..temen_runtime::RunConfig::default()
    });
    let want = vec![0, 0, 0, ENOMEM, 0, 0];
    assert_eq!(bc.exit, temen_kernel::ContextExit::Returned(want.clone()));
    assert_eq!(cl.exit, temen_kernel::ContextExit::Returned(want));
}

// ---- call.cap: the JIT dispatches through a host thunk to the interpreter's Host ----
//
// This module's broad Memory-cap differential is still unix-gated; the cross-platform `_with_host`
// capture path (incl. the windows `VirtualProtect` Memory cap) is covered by `jit_fuzz` and by
// `jit_cap_memory_escape_oracle_grown_tail` above. Re-gating the whole module to windows is a
// follow-up. Gated as a module so windows CI still compiles + runs the rest of the suite.
#[cfg(unix)]
mod cap {
    use super::*;
    use std::sync::atomic::{AtomicI64, Ordering};
    use std::sync::Arc;
    use temen_ir::{cap_id, handles};
    use temen_kernel::{ContextExit, Trap as KernelTrap};
    use temen_runtime::{
        compile_bytecode, compile_cranelift, run as rt_run, GrantKind, InitialGrant, RunConfig,
        RunMode, StdPowerbox, STD_HANDLE_CLOCK, STD_HANDLE_EXIT, STD_HANDLE_STDOUT,
    };
    use temen_text::parse_module;
    use temen_verify::verify_module;

    struct StepClock(AtomicI64);
    impl temen_runtime::CapHandler for StepClock {
        fn call(
            &self,
            _d: temen_kernel::DomainId,
            _c: temen_kernel::ContextId,
            _h: i32,
            type_id: u32,
            op: u32,
            _args: &[i64],
            _mem: Option<&dyn temen_kernel::GuestMem>,
        ) -> temen_kernel::CapOutcome {
            if type_id == cap_id::CLOCK && op == 0 {
                temen_kernel::CapOutcome::Ready(vec![self.0.fetch_add(1, Ordering::Relaxed)])
            } else {
                temen_kernel::CapOutcome::Trap(KernelTrap::CapFault)
            }
        }
    }

    fn assert_cap_agrees(
        src: &str,
        args: &[i64],
        mut mk_cfg: impl FnMut(RunMode) -> (RunConfig, Option<Arc<StdPowerbox>>),
    ) -> (ContextExit, Vec<u8>) {
        let m = parse_module(src).expect("parse");
        verify_module(&m).expect("verify");

        let (bc_cfg, bc_pb) = mk_cfg(RunMode::Cooperative);
        let bc = rt_run(compile_bytecode(&m).expect("bc"), 0, args, bc_cfg);
        let (cl_cfg, cl_pb) = mk_cfg(RunMode::Parallel);
        let cl = rt_run(compile_cranelift(&m).expect("cl"), 0, args, cl_cfg);

        assert_eq!(bc.exit, cl.exit, "bytecode vs cranelift exit on {src:?}");
        let bc_out = bc_pb.as_ref().map_or_else(Vec::new, |p| p.stdout());
        let cl_out = cl_pb.as_ref().map_or_else(Vec::new, |p| p.stdout());
        assert_eq!(bc_out, cl_out, "stdout differs on {src:?}");
        (cl.exit, cl_out)
    }

    fn mem_cfg(
        mode: RunMode,
        reserved: Option<u8>,
        init: Option<Vec<u8>>,
    ) -> (RunConfig, Option<Arc<StdPowerbox>>) {
        let mut cfg = RunConfig {
            mode,
            reserved_size_log2: reserved,
            init_mem: init,
            strict_powerbox: true,
            initial_grants: vec![InitialGrant {
                name: "memory".into(),
                kind: GrantKind::AddressSpace {
                    base: 0,
                    size: u64::MAX,
                },
            }],
            ..RunConfig::default()
        };
        cfg.limits.fuel = 10_000_000;
        (cfg, None)
    }

    #[test]
    fn jit_cap_clock_now() {
        let src = r#"
func (i32) -> (i64) {
block 0 (v0: i32) {
  v1 = i32.const 0
  v2 = call.cap 2 0 (i32) -> (i64) v0 (v1)
  return v2
  }
}
"#;
        let ch = i64::from(handles::pack(0, 1));
        assert_cap_agrees(src, &[ch], |mode| {
            let cfg = RunConfig {
                mode,
                strict_powerbox: true,
                caps: Arc::new(StepClock(AtomicI64::new(0))),
                initial_grants: vec![InitialGrant {
                    name: "clock".into(),
                    kind: GrantKind::Host {
                        type_id: cap_id::CLOCK,
                        inner_handle: STD_HANDLE_CLOCK,
                    },
                }],
                ..RunConfig::default()
            };
            (cfg, None)
        });
    }

    #[test]
    fn jit_cap_stream_write_captures_output() {
        let src = r#"
memory 16

func (i32) -> (i64) {
block 0 (v0: i32) {
  v1 = i64.const 16384
  v2 = i32.const 72
  i32.store8 v1 v2
  v3 = i64.const 16385
  v4 = i32.const 105
  i32.store8 v3 v4
  v5 = i64.const 16384
  v6 = i64.const 2
  v7 = call.cap 0 1 (i64, i64) -> (i64) v0 (v5, v6)
  return v7
  }
}
"#;
        let oh = i64::from(handles::pack(0, 1));
        let (_, stdout) = assert_cap_agrees(src, &[oh], |mode| {
            let pb = StdPowerbox::new(Vec::new());
            let cfg = RunConfig {
                mode,
                strict_powerbox: true,
                caps: pb.clone(),
                initial_grants: vec![InitialGrant {
                    name: "stdout".into(),
                    kind: GrantKind::Host {
                        type_id: cap_id::STREAM,
                        inner_handle: STD_HANDLE_STDOUT,
                    },
                }],
                ..RunConfig::default()
            };
            (cfg, Some(pb))
        });
        assert_eq!(stdout, b"Hi", "JIT captured the written bytes");
    }

    #[test]
    fn jit_cap_exit_propagates_code() {
        let src = r#"
func (i32) -> () {
block 0 (v0: i32) {
  v1 = i32.const 7
  call.cap 1 0 (i32) -> () v0 (v1)
  unreachable
  }
}
"#;
        let eh = i64::from(handles::pack(0, 1));
        let (exit, _) = assert_cap_agrees(src, &[eh], |mode| {
            let pb = StdPowerbox::new(Vec::new());
            let mut cfg = RunConfig {
                mode,
                strict_powerbox: true,
                caps: pb.clone(),
                initial_grants: vec![InitialGrant {
                    name: "exit".into(),
                    kind: GrantKind::Host {
                        type_id: cap_id::EXIT,
                        inner_handle: STD_HANDLE_EXIT,
                    },
                }],
                ..RunConfig::default()
            };
            pb.attach_domain_control(&mut cfg);
            (cfg, Some(pb))
        });
        assert_eq!(exit, ContextExit::Exited(7));
    }

    #[cfg(unix)]
    #[test]
    fn jit_cap_memory_protect_read_only_faults_store() {
        let src = r#"
memory 16

func (i32) -> (i32) {
block 0 (v0: i32) {
  v1 = i64.const 16384
  v2 = i64.const 4096
  v3 = i32.const 1
  v4 = call.cap 3 2 (i64, i64, i32) -> (i64) v0 (v1, v2, v3)
  v5 = i64.const 16384
  v6 = i32.const 123
  i32.store8 v5 v6
  v7 = i32.const 0
  return v7
  }
}
"#;
        let mh = i64::from(handles::pack(0, 1));
        let (exit, _) = assert_cap_agrees(src, &[mh], |mode| {
            mem_cfg(mode, Some(temen_ir::default_reserved_log2()), None)
        });
        assert_eq!(exit, ContextExit::Trapped(KernelTrap::MemoryFault));
    }

    #[cfg(unix)]
    #[test]
    fn jit_trap_in_callee_propagates_through_caller() {
        let src = r#"
memory 16

func (i32) -> (i32) {
block 0 (v0: i32) {
  v1 = call 1(v0)
  v2 = call.cap 3 3 () -> (i64) v0 ()
  return v1
  }
}

func (i32) -> (i32) {
block 0 (v0: i32) {
  v1 = call.cap 99 0 () -> (i64) v0 ()
  v2 = i32.wrap_i64 v1
  return v2
  }
}
"#;
        let mh = i64::from(handles::pack(0, 1));
        let (exit, _) = assert_cap_agrees(src, &[mh], |mode| {
            mem_cfg(mode, Some(temen_ir::default_reserved_log2()), None)
        });
        assert_eq!(exit, ContextExit::Trapped(KernelTrap::CapFault));
    }

    #[cfg(unix)]
    fn gen_memory_program(seed: u64) -> String {
        let mut state = seed;
        let mut next = move || {
            state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = state;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        };
        let mut body = String::new();
        let mut nv = 1u32;
        let mut fresh = |body: &mut String, line: String| {
            let v = nv;
            nv += 1;
            body.push_str(&format!("  v{v} = {line}\n"));
            v
        };
        const PAGES: u64 = 32;
        const SPAN: u64 = PAGES * 4096;
        const GUARD_PAGES: u64 = 4;
        const GUARD: u64 = GUARD_PAGES * 4096;
        let acc0 = fresh(&mut body, "i64.const 0".into());
        let mut acc = acc0;
        let nops = 3 + next() % 8;
        for _ in 0..nops {
            match next() % 5 {
                0 | 1 => {
                    let page = GUARD_PAGES + next() % (PAGES - GUARD_PAGES);
                    let prot = [0i32, 1, 3][(next() % 3) as usize];
                    let off = fresh(&mut body, format!("i64.const {}", page * 4096));
                    let len = fresh(&mut body, "i64.const 4096".into());
                    let pr = fresh(&mut body, format!("i32.const {prot}"));
                    fresh(
                        &mut body,
                        format!("call.cap 3 2 (i64, i64, i32) -> (i64) v0 (v{off}, v{len}, v{pr})"),
                    );
                }
                2 => {
                    let page = GUARD_PAGES + next() % (PAGES - GUARD_PAGES);
                    let off = fresh(&mut body, format!("i64.const {}", page * 4096));
                    let len = fresh(&mut body, "i64.const 4096".into());
                    fresh(
                        &mut body,
                        format!("call.cap 3 1 (i64, i64) -> (i64) v0 (v{off}, v{len})"),
                    );
                }
                3 => {
                    let page = GUARD_PAGES + next() % (PAGES - GUARD_PAGES);
                    let prot = [1i32, 3][(next() % 2) as usize];
                    let off = fresh(&mut body, format!("i64.const {}", page * 4096));
                    let len = fresh(&mut body, "i64.const 4096".into());
                    let pr = fresh(&mut body, format!("i32.const {prot}"));
                    fresh(
                        &mut body,
                        format!("call.cap 3 0 (i64, i64, i32) -> (i64) v0 (v{off}, v{len}, v{pr})"),
                    );
                }
                4 => {
                    let addr = (GUARD + next() % (SPAN - GUARD)) & !7;
                    let val = next() as i64;
                    let a = fresh(&mut body, format!("i64.const {addr}"));
                    let v = fresh(&mut body, format!("i64.const {val}"));
                    body.push_str(&format!("  i64.store v{a} v{v}\n"));
                }
                _ => {
                    let addr = (GUARD + next() % (SPAN - GUARD)) & !7;
                    let a = fresh(&mut body, format!("i64.const {addr}"));
                    let ld = fresh(&mut body, format!("i64.load v{a}"));
                    acc = fresh(&mut body, format!("i64.add v{acc} v{ld}"));
                }
            }
        }
        format!("memory 16\nfunc (i32) -> (i64) {{\nblock 0 (v0: i32) {{\n{body}  return v{acc}\n  }}\n}}\n")
    }

    #[cfg(unix)]
    #[test]
    fn jit_cap_memory_protect_map_unmap_differential() {
        let mh = i64::from(handles::pack(0, 1));
        for seed in 0..400u64 {
            let src = gen_memory_program(seed);
            assert_cap_agrees(&src, &[mh], |mode| {
                mem_cfg(mode, Some(temen_ir::default_reserved_log2()), None)
            });
        }
    }

    #[cfg(unix)]
    #[test]
    fn jit_cap_memory_growth_round_trips() {
        let grow_and_read = r#"
memory 16
func (i32) -> (i64) {
block 0 (v0: i32) {
  v1 = i64.const 1048576
  v2 = i64.const 4096
  v3 = i32.const 3
  v4 = call.cap 3 0 (i64, i64, i32) -> (i64) v0 (v1, v2, v3)
  v5 = i64.const 1048576
  v6 = i64.const 43981
  i64.store v5 v6
  v7 = i64.load v5
  return v7
  }
}
"#;
        let mh = i64::from(handles::pack(0, 1));
        let (exit, _) = assert_cap_agrees(grow_and_read, &[mh], |mode| {
            mem_cfg(mode, Some(temen_ir::default_reserved_log2()), None)
        });
        assert_eq!(exit, ContextExit::Returned(vec![43981]));

        let grow_then_unmap = r#"
memory 16
func (i32) -> (i64) {
block 0 (v0: i32) {
  v1 = i64.const 1048576
  v2 = i64.const 4096
  v3 = i32.const 3
  v4 = call.cap 3 0 (i64, i64, i32) -> (i64) v0 (v1, v2, v3)
  v5 = call.cap 3 1 (i64, i64) -> (i64) v0 (v1, v2)
  v6 = i64.load v1
  return v6
  }
}
"#;
        let (exit2, _) = assert_cap_agrees(grow_then_unmap, &[mh], |mode| {
            mem_cfg(mode, Some(temen_ir::default_reserved_log2()), None)
        });
        assert_eq!(exit2, ContextExit::Trapped(KernelTrap::MemoryFault));
    }

    #[cfg(unix)]
    #[test]
    fn jit_cap_memory_escape_oracle_differential() {
        let mh = i64::from(handles::pack(0, 1));
        for seed in 0..200u64 {
            let src = gen_memory_program(seed);
            let m =
                parse_module(&src).unwrap_or_else(|e| panic!("parse seed {seed}: {e:?}\n{src}"));
            verify_module(&m).unwrap_or_else(|e| panic!("verify seed {seed}: {e:?}\n{src}"));
            let init: Vec<u8> = (0..1usize << 16)
                .map(|i| (i as u8).wrapping_mul(31) ^ 0xa5)
                .collect();
            let reserved = temen_ir::default_reserved_log2();
            let (bc, cl) = rt_run_cap_pair(&m, &[mh], |mode| {
                mem_cfg(mode, Some(reserved), Some(init.clone())).0
            });
            assert_eq!(bc.exit, cl.exit, "seed {seed}");
            let bmem = rt_capture_mem(&bc, 1 << 18);
            let cmem = rt_capture_mem(&cl, 1 << 18);
            if let Some(i) = bmem.iter().zip(&cmem).position(|(a, b)| a != b) {
                panic!(
                    "escape-oracle: bytecode/cranelift final window differ at byte {i} \
                     (bc={:#04x} cl={:#04x}) on seed {seed}\n{src}",
                    bmem[i], cmem[i]
                );
            }
        }
    }

    #[test]
    fn jit_cap_forged_handle_is_capfault() {
        let src = r#"
func (i32) -> (i64) {
block 0 (v0: i32) {
  v1 = i32.const 0
  v2 = call.cap 2 0 (i32) -> (i64) v0 (v1)
  return v2
  }
}
"#;
        let (exit, _) = assert_cap_agrees(src, &[0x7fff], |mode| {
            (
                RunConfig {
                    mode,
                    strict_powerbox: true,
                    ..RunConfig::default()
                },
                None,
            )
        });
        assert_eq!(exit, ContextExit::Trapped(KernelTrap::CapFault));

        let sh = i64::from(handles::pack(0, 1));
        let (exit2, _) = assert_cap_agrees(src, &[sh], |mode| {
            let pb = StdPowerbox::new(Vec::new());
            (
                RunConfig {
                    mode,
                    strict_powerbox: true,
                    caps: pb.clone(),
                    initial_grants: vec![InitialGrant {
                        name: "stdout".into(),
                        kind: GrantKind::Host {
                            type_id: cap_id::STREAM,
                            inner_handle: STD_HANDLE_STDOUT,
                        },
                    }],
                    ..RunConfig::default()
                },
                Some(pb),
            )
        });
        assert_eq!(exit2, ContextExit::Trapped(KernelTrap::CapFault));
    }
}

/// Production `call.cap` dispatch parity (Clock / Blocking / I2 forged-handle check) between
/// Bytecode and Cranelift on native `temen-runtime`.
#[cfg(unix)]
mod fast_cap_prod {
    use std::sync::atomic::{AtomicI64, Ordering};
    use std::sync::Arc;
    use temen_ir::{cap_id, handles};
    use temen_kernel::{ContextExit, Trap as KernelTrap};
    use temen_runtime::{
        compile_bytecode, compile_cranelift, run as rt_run, GrantKind, InitialGrant, RunConfig,
        RunMode, STD_HANDLE_CLOCK,
    };
    use temen_text::parse_module;
    use temen_verify::verify_module;

    struct StepClock(AtomicI64);
    impl temen_runtime::CapHandler for StepClock {
        fn call(
            &self,
            _d: temen_kernel::DomainId,
            _c: temen_kernel::ContextId,
            _h: i32,
            type_id: u32,
            op: u32,
            _args: &[i64],
            _mem: Option<&dyn temen_kernel::GuestMem>,
        ) -> temen_kernel::CapOutcome {
            if type_id == cap_id::CLOCK && op == 0 {
                temen_kernel::CapOutcome::Ready(vec![self.0.fetch_add(1, Ordering::Relaxed)])
            } else {
                temen_kernel::CapOutcome::Trap(KernelTrap::CapFault)
            }
        }
    }

    struct MixCap;
    impl temen_runtime::CapHandler for MixCap {
        fn call(
            &self,
            _d: temen_kernel::DomainId,
            _c: temen_kernel::ContextId,
            _h: i32,
            type_id: u32,
            op: u32,
            args: &[i64],
            _mem: Option<&dyn temen_kernel::GuestMem>,
        ) -> temen_kernel::CapOutcome {
            if type_id == 100 && op == 0 {
                let a = args.first().copied().unwrap_or(0);
                let out = a
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                temen_kernel::CapOutcome::Ready(vec![out])
            } else {
                temen_kernel::CapOutcome::Trap(KernelTrap::CapFault)
            }
        }
    }

    fn assert_all_agree(ir: &str, mut mk_cfg: impl FnMut(RunMode) -> RunConfig) -> i64 {
        let m = parse_module(ir).expect("parse");
        verify_module(&m).expect("verify");
        let h = i64::from(handles::pack(0, 1));
        let bc = rt_run(
            compile_bytecode(&m).expect("bc"),
            0,
            &[h],
            mk_cfg(RunMode::Cooperative),
        );
        let cl = rt_run(
            compile_cranelift(&m).expect("cl"),
            0,
            &[h],
            mk_cfg(RunMode::Parallel),
        );
        assert_eq!(bc.exit, cl.exit, "bytecode vs cranelift");
        match cl.exit {
            ContextExit::Returned(v) => v[0],
            o => panic!("expected return, got {o:?}"),
        }
    }

    #[test]
    fn clock_now_fast_matches_generic_and_interp() {
        let ir = "\
func (i32) -> (i64) {
block 0 (v0: i32) {
  v1 = i64.const 0
  v2 = i64.const 0
  br 1(v0, v1, v2)
}
block 1 (v3: i32, v4: i64, v5: i64) {
  v6 = i64.const 8
  v7 = i64.lt_s v5 v6
  br_if v7 2(v3, v4, v5) 3(v4)
}
block 2 (v8: i32, v9: i64, v10: i64) {
  v11 = call.cap 2 0 () -> (i64) v8()
  v12 = i64.add v9 v11
  v13 = i64.const 1
  v14 = i64.add v10 v13
  br 1(v8, v12, v14)
}
block 3 (v15: i64) {
  return v15
  }
}
";
        let got = assert_all_agree(ir, |mode| RunConfig {
            mode,
            strict_powerbox: true,
            caps: Arc::new(StepClock(AtomicI64::new(0))),
            initial_grants: vec![InitialGrant {
                name: "clock".into(),
                kind: GrantKind::Host {
                    type_id: cap_id::CLOCK,
                    inner_handle: STD_HANDLE_CLOCK,
                },
            }],
            ..RunConfig::default()
        });
        assert_eq!(got, 28);
    }

    #[test]
    fn host_mix_cap_matches_generic_and_interp() {
        let ir = "\
func (i32) -> (i64) {
block 0 (v0: i32) {
  v1 = i64.const 0
  v2 = i64.const 0
  br 1(v0, v1, v2)
}
block 1 (v3: i32, v4: i64, v5: i64) {
  v6 = i64.const 8
  v7 = i64.lt_s v5 v6
  br_if v7 2(v3, v4, v5) 3(v4)
}
block 2 (v8: i32, v9: i64, v10: i64) {
  v11 = call.cap 100 0 (i64) -> (i64) v8(v10)
  v12 = i64.add v9 v11
  v13 = i64.const 1
  v14 = i64.add v10 v13
  br 1(v8, v12, v14)
}
block 3 (v15: i64) {
  return v15
  }
}
";
        let want: i64 = (0..8i64)
            .map(|a| {
                a.wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407)
            })
            .fold(0i64, |s, x| s.wrapping_add(x));
        let got = assert_all_agree(ir, |mode| RunConfig {
            mode,
            strict_powerbox: true,
            caps: Arc::new(MixCap),
            initial_grants: vec![InitialGrant {
                name: "mix".into(),
                kind: GrantKind::Host {
                    type_id: 100,
                    inner_handle: 0,
                },
            }],
            ..RunConfig::default()
        });
        assert_eq!(got, want);
    }

    #[test]
    fn forged_handle_is_inert_on_fast_path() {
        let ir = "\
func (i32) -> (i64) {
block 0 (v0: i32) {
  v1 = call.cap 2 0 () -> (i64) v0()
  return v1
  }
}
";
        let m = parse_module(ir).expect("parse");
        verify_module(&m).expect("verify");
        let forged = 0x4242_4242i64;
        let out = rt_run(
            compile_cranelift(&m).expect("cl"),
            0,
            &[forged],
            RunConfig {
                mode: RunMode::Parallel,
                strict_powerbox: true,
                ..RunConfig::default()
            },
        );
        assert!(
            matches!(out.exit, ContextExit::Trapped(_)),
            "forged handle must trap (I2), got {:?}",
            out.exit
        );
    }
}

/// Directed differential for **NaN canonicalization in `min`/`max`** (finding M1). The reference
/// interpreter forces a canonical quiet NaN (`0x7FC0_0000` / `0x7FF8_..`) on any NaN min/max input;
/// Cranelift's `fmin`/`fmax` otherwise *propagate* the input NaN's payload and sign. That difference is
/// invisible to result comparison (`values_equal` treats NaNs as equal) but would diverge the
/// byte-exact escape-oracle memory window the moment a guest stores a min/max result — so here we
/// assert the two backends produce the **bit-identical** canonical NaN (not the NaN-tolerant compare).
#[test]
fn min_max_canonicalize_nan_bit_exactly() {
    const CANON32: u32 = 0x7FC0_0000;
    const CANON64: u64 = 0x7FF8_0000_0000_0000;
    // Assorted NaN bit patterns: signaling, payload-carrying, sign-bit-set — all must canonicalize.
    let nans32: [u32; 4] = [0x7F80_0001, 0x7FC1_2345, 0xFFC0_0000, 0xFF80_0001];
    let nans64: [u64; 4] = [
        0x7FF0_0000_0000_0001,
        0x7FF8_0000_0DEF_0000,
        0xFFF8_0000_0000_0000,
        0xFFF0_0000_0000_0001,
    ];
    let one32 = 1.0f32.to_bits();
    let one64 = 1.0f64.to_bits();

    for op in ["min", "max"] {
        // ---- scalar f32 ----
        let src = format!(
            "func (f32, f32) -> (f32) {{\nblock 0 (v0: f32, v1: f32) {{\n  v2 = f32.{op} v0 v1\n  return v2\n  }}\n}}\n"
        );
        let m = parse_module(&src).unwrap();
        verify_module(&m).unwrap();
        for &na in &nans32 {
            for (a, bb) in [(na, one32), (one32, na), (na, na)] {
                let mut fuel = 100_000u64;
                let iv = run(
                    &m,
                    0,
                    &[
                        Value::F32(f32::from_bits(a)),
                        Value::F32(f32::from_bits(bb)),
                    ],
                    &mut fuel,
                )
                .unwrap();
                let ibits = match iv[0] {
                    Value::F32(x) => x.to_bits(),
                    _ => unreachable!(),
                };
                let jbits = match compile_and_run(&m, 0, &[a as i64, bb as i64]).unwrap() {
                    JitOutcome::Returned(s) => s[0] as u32,
                    o => panic!("jit: {o:?}"),
                };
                assert_eq!(
                    ibits, jbits,
                    "f32.{op}({a:#x},{bb:#x}): interp vs jit NaN bits"
                );
                assert_eq!(ibits, CANON32, "f32.{op} must yield the canonical NaN");
            }
        }
        // ---- scalar f64 ----
        let src = format!(
            "func (f64, f64) -> (f64) {{\nblock 0 (v0: f64, v1: f64) {{\n  v2 = f64.{op} v0 v1\n  return v2\n  }}\n}}\n"
        );
        let m = parse_module(&src).unwrap();
        verify_module(&m).unwrap();
        for &na in &nans64 {
            for (a, bb) in [(na, one64), (one64, na), (na, na)] {
                let mut fuel = 100_000u64;
                let iv = run(
                    &m,
                    0,
                    &[
                        Value::F64(f64::from_bits(a)),
                        Value::F64(f64::from_bits(bb)),
                    ],
                    &mut fuel,
                )
                .unwrap();
                let ibits = match iv[0] {
                    Value::F64(x) => x.to_bits(),
                    _ => unreachable!(),
                };
                let jbits = match compile_and_run(&m, 0, &[a as i64, bb as i64]).unwrap() {
                    JitOutcome::Returned(s) => s[0] as u64,
                    o => panic!("jit: {o:?}"),
                };
                assert_eq!(
                    ibits, jbits,
                    "f64.{op}({a:#x},{bb:#x}): interp vs jit NaN bits"
                );
                assert_eq!(ibits, CANON64, "f64.{op} must yield the canonical NaN");
            }
        }
    }

    // ---- v128 lane (the same canonicalization must apply per-lane) ----
    // Lane 0 of the constant is the payload NaN 0x7FC12345 (LE bytes 45 23 C1 7F); min/max against a
    // 1.0 splat must canonicalize that lane on both backends. Observe lane 0 as f32.
    for op in ["min", "max"] {
        let src = format!(
            "func () -> (f32) {{\nblock 0 () {{\n  \
             v0 = v128.const 69 35 193 127 0 0 128 63 0 0 128 63 0 0 128 63\n  \
             v1 = f32.const 1.0\n  \
             v2 = f32x4.splat v1\n  \
             v3 = f32x4.{op} v0 v2\n  \
             v4 = f32x4.extract_lane 0 v3\n  \
             return v4\n  }}\n}}\n"
        );
        let m = parse_module(&src).unwrap();
        verify_module(&m).unwrap();
        let mut fuel = 100_000u64;
        let ibits = match run(&m, 0, &[], &mut fuel).unwrap()[0] {
            Value::F32(x) => x.to_bits(),
            _ => unreachable!(),
        };
        let jbits = match compile_and_run(&m, 0, &[]).unwrap() {
            JitOutcome::Returned(s) => s[0] as u32,
            o => panic!("jit: {o:?}"),
        };
        assert_eq!(ibits, jbits, "f32x4.{op} lane 0: interp vs jit NaN bits");
        assert_eq!(ibits, CANON32, "f32x4.{op} must canonicalize the NaN lane");
    }
}

/// #826 — the §14 record read admits a **grown tail page**: the parent `map`-grows a reserved-tail
/// page, writes its spawn record there, and spawns/joins a child from it. Pre-#826 the JIT's record
/// read was bounded by the compile-time `mapped`, so the read was rejected (`MemoryFault`) where the
/// interpreter's live page map admits it — a tier-parity divergence for a §14 guest that heap-grows
/// before spawning. The record spawns func 1's child image (#2219) in its declared window, paid from
/// the `Budget`; the child returns 5.
#[cfg(any(unix, windows))]
#[test]
fn jit_instantiate_rec_reads_the_record_from_a_grown_tail_page() {
    if !temen_jit::fiber_supported() {
        return; // the JIT nesting runtime needs a stack-switch-capable target
    }

    const REC: u64 = 80 * 1024; // 5 * 16 KiB — in the reserved tail (prefix 64 KiB), page-aligned
                                // The record's words as stores: the page is grown at run time, so no data segment can hold it.
    let words: String = temen_ir::SpawnRec::default()
        .encode()
        .chunks(8)
        .enumerate()
        .map(|(k, w)| {
            let w = i64::from_le_bytes(w.try_into().expect("8-byte word"));
            format!(
                "  vw{k} = i64.const {w}\n  va{k} = i64.const {a}\n  i64.store va{k} vw{k}\n",
                a = REC + 8 * k as u64
            )
        })
        .collect();
    let src = format!(
        "memory 16\n\
         func (i32, i32, i32, i32) -> (i64) {{\n\
         block 0 (v0: i32, v1: i32, v2: i32, v3: i32) {{\n\
         \x20 vg0 = i64.const {REC}\n\
         \x20 vg1 = i64.const 4096\n\
         \x20 vg2 = i32.const 3\n\
         \x20 vg3 = call.cap 3 0 (i64, i64, i32) -> (i64) v0 (vg0, vg1, vg2)\n\
         {words}\
         \x20 vra = i64.const {REC}\n\
         \x20 i32.store vra v2 offset={module_at}\n\
         \x20 i32.store vra v3 offset={budget_at}\n\
         \x20 vch = call.cap 6 0 (i64) -> (i32) v1 (vra)\n\
         \x20 vj_st, vj = call.cap 6 1 (i32) -> (i64, i64) v1 (vch)\n\
         \x20 return vj\n\
           }}\n\
         }}\n\
         func (i64) -> (i64) {{\n\
         block 0 (v0: i64) {{\n\
         \x20 v5 = i64.const 5\n\
         \x20 return v5\n\
           }}\n\
         }}\n",
        module_at = temen_ir::SpawnRec::MODULE_AT,
        budget_at = temen_ir::SpawnRec::BUDGET_AT,
    );
    let m = parse_module(&src).expect("parse");
    verify_module(&m).expect("verify");
    let child = temen_ir::child_image_at(&m, 1).expect("child image");

    let handles = [
        i64::from(temen_ir::handles::pack(0, 1)),
        i64::from(temen_ir::handles::pack(1, 1)),
        i64::from(temen_ir::handles::pack(2, 1)),
        i64::from(temen_ir::handles::pack(3, 1)),
    ];
    let (bc, cl) = rt_run_cap_pair(&m, &handles, |mode| {
        let child_eng = match mode {
            temen_runtime::RunMode::Cooperative => {
                temen_runtime::compile_bytecode(&child).expect("child bytecode")
            }
            temen_runtime::RunMode::Parallel => {
                temen_runtime::compile_cranelift(&child).expect("child cranelift")
            }
        };
        temen_runtime::RunConfig {
            mode,
            reserved_size_log2: Some(18),
            initial_grants: vec![
                temen_runtime::InitialGrant {
                    name: "memory".into(),
                    kind: temen_runtime::GrantKind::AddressSpace {
                        base: 0,
                        size: u64::MAX,
                    },
                },
                temen_runtime::InitialGrant {
                    name: "instantiator".into(),
                    kind: temen_runtime::GrantKind::Instantiator,
                },
                temen_runtime::InitialGrant {
                    name: "child".into(),
                    kind: temen_runtime::GrantKind::Module(child_eng),
                },
                temen_runtime::InitialGrant {
                    name: "budget".into(),
                    kind: temen_runtime::GrantKind::BudgetLimits(temen_kernel::Limits {
                        mem: 1 << 20,
                        ..temen_kernel::Limits::default()
                    }),
                },
            ],
            ..temen_runtime::RunConfig::default()
        }
    });

    // Both tiers spawned from the grown-tail record and joined the child's 5.
    assert_eq!(
        bc.exit,
        temen_kernel::ContextExit::Returned(vec![5]),
        "bytecode must spawn from the grown-tail record"
    );
    assert_eq!(
        cl.exit,
        temen_kernel::ContextExit::Returned(vec![5]),
        "cranelift must spawn from the grown-tail record (#826)"
    );
    assert_eq!(
        rt_capture_mem(&bc, 1 << 18),
        rt_capture_mem(&cl, 1 << 18),
        "final windows must agree"
    );
}
