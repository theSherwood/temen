//! Shared spec-differential fuzz drivers (SPEC.md) — the coverage-guided counterpart to
//! the deterministic spec suites. Two independent drivers, each reachable from a nightly
//! libFuzzer target (`fuzz/fuzz_targets/spec_{ops,verify}.rs`) and mirrored on stable by
//! `crates/temen/tests/spec_fuzz_smoke.rs`, exactly as `irgen.rs` is shared by `diff`/`jit_fuzz`:
//!
//! - [`ops_one`]: pick a scalar/float spec row, feed it **coverage-guided random** operand
//!   values, and assert all three backends (tree-walk interp, bytecode interp, JIT) match the
//!   spec's `eval` — the unbounded exploration the fixed boundary lattice (`spec_vectors`)
//!   can't reach.
//! - [`verify_one`]: generate a verifier-valid module (`irgen`), apply a random structural
//!   mutation, and assert `temen-verify` and the reference verifier (`temen_spec::verify`) agree
//!   on accept/reject — the coverage-guided version of `spec_verify`'s `irgen` sweep.
//!
//! A crash in either is a real finding: a backend diverging from the spec definition, or the
//! two verifiers disagreeing (an accept-direction verifier bug).

#![allow(dead_code)] // each includer (fuzz target / smoke test) uses one driver

#[path = "irgen.rs"]
pub mod irgen;

use temen_interp::{run, Trap, Value};
use temen_jit::{compile, JitOutcome, TrapKind};
use temen_spec::{all_rows, module_for, OpRow, Shape, SpecTrap, SpecVal};

// ---------------------------------------------------------------------------------------------
// Entropy: a tiny byte cursor over the libFuzzer input, falling back to a deterministic xorshift
// once the bytes run out (so a short input still exercises a full vector, and a seed reproduces).
// ---------------------------------------------------------------------------------------------

struct Reader<'a> {
    data: &'a [u8],
    pos: usize,
    rng: u64,
}

impl<'a> Reader<'a> {
    fn new(data: &'a [u8]) -> Reader<'a> {
        let mut seed =
            0x9e37_79b9_7f4a_7c15u64 ^ (data.len() as u64).wrapping_mul(0x0100_0000_01b3);
        for &b in data.iter().take(8) {
            seed = seed.wrapping_mul(31).wrapping_add(b as u64);
        }
        Reader {
            data,
            pos: 0,
            rng: seed | 1,
        }
    }
    fn byte(&mut self) -> u8 {
        if self.pos < self.data.len() {
            let b = self.data[self.pos];
            self.pos += 1;
            b
        } else {
            let mut x = self.rng;
            x ^= x >> 12;
            x ^= x << 25;
            x ^= x >> 27;
            self.rng = x;
            (x.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 33) as u8
        }
    }
    fn u32(&mut self) -> u32 {
        let mut v = 0u32;
        for _ in 0..4 {
            v = (v << 8) | self.byte() as u32;
        }
        v
    }
    fn u64(&mut self) -> u64 {
        ((self.u32() as u64) << 32) | self.u32() as u64
    }
    fn below(&mut self, n: usize) -> usize {
        if n == 0 {
            0
        } else {
            (self.u32() as usize) % n
        }
    }
    fn out_of_input(&self) -> bool {
        self.pos >= self.data.len()
    }
}

// ---------------------------------------------------------------------------------------------
// Driver A — per-op semantics vs the spec `eval`, on all three backends.
// ---------------------------------------------------------------------------------------------

fn read_val(r: &mut Reader, t: temen_ir::ValType) -> SpecVal {
    use temen_ir::ValType as V;
    match t {
        V::I32 => SpecVal::I32(r.u32() as i32),
        V::I64 => SpecVal::I64(r.u64() as i64),
        V::F32 => SpecVal::F32(r.u32()),
        V::F64 => SpecVal::F64(r.u64()),
        // `all_rows()` (scalar + float value ops) never takes a v128/ref/cap operand.
        V::V128 | V::Ref | V::Cap => unreachable!("ops driver row took a {t:?} operand"),
    }
}

// The ops driver runs only `all_rows()` (scalar + float value ops), so a `V128` value never
// reaches these — it exists on `SpecVal` for the SIMD slice, which this driver does not cover.
fn to_value(v: SpecVal) -> Value {
    match v {
        SpecVal::I32(x) => Value::I32(x),
        SpecVal::I64(x) => Value::I64(x),
        SpecVal::F32(b) => Value::F32(f32::from_bits(b)),
        SpecVal::F64(b) => Value::F64(f64::from_bits(b)),
        SpecVal::V128(_) => unreachable!("ops driver is scalar/float only"),
    }
}
fn to_slot(v: SpecVal) -> i64 {
    match v {
        SpecVal::I32(x) => x as i64,
        SpecVal::I64(x) => x,
        SpecVal::F32(b) => b as i64,
        SpecVal::F64(b) => b as i64,
        SpecVal::V128(_) => unreachable!("ops driver is scalar/float only"),
    }
}
fn interp_trap(t: SpecTrap) -> Trap {
    match t {
        SpecTrap::DivByZero => Trap::DivByZero,
        SpecTrap::IntOverflow => Trap::IntOverflow,
        SpecTrap::BadConversion => Trap::BadConversion,
        SpecTrap::MemoryFault => Trap::MemoryFault,
    }
}
fn jit_trap(t: SpecTrap) -> TrapKind {
    // The same trap on the shared wire code (#1735), not a second table.
    TrapKind::from_code(interp_trap(t).code() as u32).expect("a trap kind")
}
/// Bit-exact, except a NaN expectation accepts any NaN (§3b: NaN bits unpinned).
fn value_matches(e: SpecVal, g: &Value) -> bool {
    match (e, g) {
        (SpecVal::I32(e), Value::I32(g)) => e == *g,
        (SpecVal::I64(e), Value::I64(g)) => e == *g,
        (SpecVal::F32(e), Value::F32(g)) => {
            e == g.to_bits() || (f32::from_bits(e).is_nan() && g.is_nan())
        }
        (SpecVal::F64(e), Value::F64(g)) => {
            e == g.to_bits() || (f64::from_bits(e).is_nan() && g.is_nan())
        }
        _ => false,
    }
}
fn slot_matches(e: SpecVal, slot: i64) -> bool {
    match e {
        SpecVal::I32(e) => e == slot as i32,
        SpecVal::I64(e) => e == slot,
        SpecVal::F32(e) => {
            e == slot as u32 || (f32::from_bits(e).is_nan() && f32::from_bits(slot as u32).is_nan())
        }
        SpecVal::F64(e) => {
            e == slot as u64 || (f64::from_bits(e).is_nan() && f64::from_bits(slot as u64).is_nan())
        }
        SpecVal::V128(_) => unreachable!("ops driver is scalar/float only"),
    }
}

fn check_one(
    row: &OpRow,
    m: &temen_ir::Module,
    cm: &mut temen_jit::CompiledModule,
    vector: &[SpecVal],
) {
    let expected = (row.eval)(vector);
    let ctx = |backend: &str| {
        format!(
            "spec-fuzz divergence [{backend}] op={} vector={vector:?} expected={expected:?}",
            row.id
        )
    };
    let params = match row.shape {
        Shape::Operands => vector,
        Shape::Immediate => &[][..],
        Shape::OperandsImmediate(_) => &vector[..row.operands.len()],
    };
    let args: Vec<Value> = params.iter().copied().map(to_value).collect();

    let mut fuel = 10_000u64;
    let ir = run(m, 0, &args, &mut fuel);
    let ok = match (&expected, &ir) {
        (Ok(es), Ok(vs)) => {
            vs.len() == es.len() && es.iter().zip(vs).all(|(e, v)| value_matches(*e, v))
        }
        (Err(t), Err(tr)) => *tr == interp_trap(*t),
        _ => false,
    };
    assert!(ok, "{} got={ir:?}", ctx("interp"));

    let slots: Vec<i64> = params.iter().copied().map(to_slot).collect();
    if let Ok(bc_out) = temen::runtime::run_module(m, 0, &slots, {
        let mut cfg = temen::runtime::RunConfig::default();
        cfg.limits.fuel = 10_000;
        cfg
    }) {
        let ok = match (&expected, &bc_out.exit) {
            (Ok(es), temen::kernel::ContextExit::Returned(rs)) => {
                rs.len() == es.len() && es.iter().zip(rs).all(|(e, r)| slot_matches(*e, *r))
            }
            (Err(t), temen::kernel::ContextExit::Trapped(tr)) => {
                tr.code() == interp_trap(*t).code()
            }
            _ => false,
        };
        assert!(ok, "{} got={:?}", ctx("bytecode"), bc_out.exit);
    }

    if let Ok((out, _)) = cm.run(&slots, None, None) {
        let ok = match (&expected, &out) {
            (Ok(es), JitOutcome::Returned(rs)) => {
                rs.len() == es.len() && es.iter().zip(rs).all(|(e, r)| slot_matches(*e, *r))
            }
            (Err(t), JitOutcome::Trapped(k)) => *k == jit_trap(*t),
            _ => false,
        };
        assert!(ok, "{} got={out:?}", ctx("jit"));
    }
}

/// Driver A: one fuzz input drives one op row over several random vectors (compile the JIT
/// module once, amortized). A divergence from the spec `eval` on any backend panics.
pub fn ops_one(data: &[u8]) {
    let rows = all_rows();
    let mut r = Reader::new(data);
    let row = &rows[r.below(rows.len())];

    // `Immediate` rows (consts) bake the input, and `OperandsImmediate` rows their last, so each
    // vector is its own module; `Operands` rows compile once and run every vector.
    match row.shape {
        Shape::Immediate | Shape::OperandsImmediate(_) => {
            for _ in 0..8 {
                let v: Vec<SpecVal> = row.inputs().iter().map(|&t| read_val(&mut r, t)).collect();
                let m = module_for(row, &v);
                if let Ok(mut cm) = compile(&m, 0) {
                    check_one(row, &m, &mut cm, &v);
                }
                if r.out_of_input() {
                    break;
                }
            }
        }
        Shape::Operands => {
            let m = module_for(row, &[]);
            let Ok(mut cm) = compile(&m, 0) else { return };
            for _ in 0..16 {
                let v: Vec<SpecVal> = row.operands.iter().map(|&t| read_val(&mut r, t)).collect();
                check_one(row, &m, &mut cm, &v);
                if r.out_of_input() {
                    break;
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Driver B — verifier accept/reject agreement between temen-verify and the reference verifier.
// ---------------------------------------------------------------------------------------------

use irgen::Gen;
use temen_ir::{Inst, Module, Terminator, ValType};

/// How many kinds of mutation [`mutate`] has.
pub const MUTATIONS: u64 = 12;

/// A deterministic structural mutation of a verifier-valid module, of kind `kind % MUTATIONS`.
/// A mutation may leave the module valid — the assertion is *agreement*, not rejection. Shared by
/// [`verify_one`] and `spec_verify`'s sweep.
pub fn mutate(m: &mut Module, kind: u64) {
    // The non-entry blocks, and the captures, of every function: the dominance certificate's
    // mutations (#2454) pick from these.
    let blocks = |m: &mut Module| -> Vec<(usize, usize)> {
        let mut v = Vec::new();
        for (fi, f) in m.funcs.iter().enumerate() {
            for bi in 1..f.blocks.len() {
                v.push((fi, bi));
            }
        }
        v
    };
    match kind % MUTATIONS {
        // Retarget the first unconditional branch far out of range.
        0 => {
            for f in &mut m.funcs {
                for b in &mut f.blocks {
                    if let Terminator::Br { target, .. } = &mut b.term {
                        *target = 999;
                        return;
                    }
                }
            }
        }
        // Empty the first return's argument list.
        1 => {
            for f in &mut m.funcs {
                for b in &mut f.blocks {
                    if let Terminator::Return(vals) = &mut b.term {
                        if !vals.is_empty() {
                            *vals = temen_ir::ValSpan::EMPTY;
                            return;
                        }
                    }
                }
            }
        }
        // Rotate the first block parameter's type (leaves the func signature alone,
        // so this usually trips the entry rule or an operand type).
        2 => {
            for f in &mut m.funcs {
                for b in &f.blocks {
                    if let Some(p) = b.params.slice_mut(&mut f.types).first_mut() {
                        *p = match *p {
                            ValType::I32 => ValType::I64,
                            ValType::I64 => ValType::F32,
                            ValType::F32 => ValType::F64,
                            ValType::F64 => ValType::V128,
                            ValType::V128 => ValType::Ref,
                            ValType::Ref | ValType::Cap => ValType::I32,
                        };
                        return;
                    }
                }
            }
        }
        // Drop the memory declaration (any load/store must then be rejected).
        3 => m.memory = None,
        // Grow the entry function's result arity.
        4 => {
            if let Some(f) = m.funcs.first_mut() {
                f.results.push(ValType::I32);
            }
        }
        // Prepend a const to a nonempty block: shifts the value numbering under every
        // later operand index.
        5 => {
            for f in &mut m.funcs {
                for bi in 0..f.blocks.len() {
                    if !f.blocks[bi].insts.is_empty() {
                        let mut insts = Vec::with_capacity(f.blocks[bi].insts.len() + 1);
                        insts.push(Inst::ConstI32(0));
                        insts.extend_from_slice(f.block_insts(bi));
                        f.replace_block_insts(bi, &insts);
                        return;
                    }
                }
            }
        }
        // A block's parent made itself (not earlier).
        6 => {
            if let Some(&(fi, bi)) = blocks(m).last() {
                m.funcs[fi].blocks[bi].parent = bi as u32;
            }
        }
        // A block's parent moved to the block just before it (rule 1 may fail).
        7 => {
            if let Some(&(fi, bi)) = blocks(m).last() {
                m.funcs[fi].blocks[bi].parent = bi as u32 - 1;
            }
        }
        // Point an operand in a non-entry block to a value in block `bi - 1` (rule 2 may fail).
        8 => {
            if let Some(&(fi, bi)) = blocks(m).last() {
                let fn_results: Vec<usize> = m.funcs.iter().map(|f| f.results.len()).collect();
                let starts = m.funcs[fi].block_val_starts(&fn_results, &m.imports, &m.types);
                let prev_v = starts[bi - 1];
                let f = &mut m.funcs[fi];
                let inst_span = f.blocks[bi].insts;
                let mut done = false;
                for inst in inst_span.slice_mut(&mut f.insts) {
                    inst.for_each_operand_mut(&mut f.vals, &mut f.cap_calls, &mut |v| {
                        if !done {
                            *v = prev_v;
                            done = true;
                        }
                    });
                }
                if !done {
                    f.blocks[bi]
                        .term
                        .for_each_operand_mut(&mut f.vals, &f.edges, &mut |v| {
                            if !done {
                                *v = prev_v;
                                done = true;
                            }
                        });
                }
            }
        }
        // Increment the first operand in a non-entry block (out of range or wrong type/dom).
        9 => {
            if let Some(&(fi, bi)) = blocks(m).first() {
                let f = &mut m.funcs[fi];
                let inst_span = f.blocks[bi].insts;
                let mut done = false;
                for inst in inst_span.slice_mut(&mut f.insts) {
                    inst.for_each_operand_mut(&mut f.vals, &mut f.cap_calls, &mut |v| {
                        if !done {
                            *v = v.saturating_add(1);
                            done = true;
                        }
                    });
                }
                if !done {
                    f.blocks[bi]
                        .term
                        .for_each_operand_mut(&mut f.vals, &f.edges, &mut |v| {
                            if !done {
                                *v = v.saturating_add(1);
                                done = true;
                            }
                        });
                }
            }
        }
        // Entry block parent set non-zero.
        10 => {
            if let Some(f) = m.funcs.first_mut() {
                f.blocks[0].parent = 1;
            }
        }
        // Point an operand in a non-entry block past the end of the function (out of range).
        11 => {
            if let Some(&(fi, bi)) = blocks(m).first() {
                let f = &mut m.funcs[fi];
                let inst_span = f.blocks[bi].insts;
                let mut done = false;
                for inst in inst_span.slice_mut(&mut f.insts) {
                    inst.for_each_operand_mut(&mut f.vals, &mut f.cap_calls, &mut |v| {
                        if !done {
                            *v = 9999;
                            done = true;
                        }
                    });
                }
                if !done {
                    f.blocks[bi]
                        .term
                        .for_each_operand_mut(&mut f.vals, &f.edges, &mut |v| {
                            if !done {
                                *v = 9999;
                                done = true;
                            }
                        });
                }
            }
        }
        _ => unreachable!(),
    }
}

/// Driver B: an `irgen` module (verifier-valid by construction) must be accepted by BOTH
/// verifiers; a random mutation of it must leave the two in accept/reject agreement. A
/// disagreement panics — the accept-direction gap the reference verifier exists to close.
pub fn verify_one(data: &[u8]) {
    let mut g = Gen::from_bytes(data);
    let mut m = irgen::gen_module(&mut g);
    // Half the inputs are raised into dominance form (#2454), so the mutations reach parents and
    // cross-block SSA uses.
    let mut r = Reader::new(data);
    if r.u64() % 2 == 1 {
        m.raise();
    }

    // The generator's output is valid by construction: both verifiers must accept it.
    let prod_ok = temen::verify::verify_module(&m).is_ok();
    let ref_ok = temen_spec::verify::verify(&m).is_ok();
    assert!(
        prod_ok && ref_ok,
        "irgen module rejected: production={prod_ok} reference={ref_ok}\n{}",
        temen::text::print_module(&m)
    );

    // Mutate and require agreement (a mutation may leave it valid — that's fine).
    let mut mm = m.clone();
    mutate(&mut mm, r.u64());
    let prod = temen::verify::verify_module(&mm).is_ok();
    // Bodies checked on threads give the answer an in-order pass gives, error and all (#2596).
    assert_eq!(
        temen::verify::verify_module_on(&mm, 4),
        temen::verify::verify_module_on(&mm, 1),
        "threaded verification disagrees with in-order\n{}",
        temen::text::print_module(&mm)
    );
    let refv = temen_spec::verify::verify(&mm).is_ok();
    assert_eq!(
        prod,
        refv,
        "verifier disagreement: production={prod} reference={refv}\n{}",
        temen::text::print_module(&mm)
    );
}
