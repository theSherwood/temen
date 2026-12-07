//! Generative concurrent oracle (§12/§18) — drive Cooperative Bytecode (across varied preemption
//! quanta), Parallel Bytecode, and Cranelift from a structured **program generator**, not just a
//! handful of hand-written modules.
//!
//! Each generated program spawns N worker threads. Worker `t` performs `iters_t` iterations of
//! `i64.atomic.rmw.add cell_t, amount_t` on one of a few shared cells. Atomic RMW-add is
//! linearizable, and integer addition is commutative and associative, so the final contents of every
//! cell are a pure function of the *multiset* of adds — independent of how the threads interleave.
//! `main` then folds the cells into a single `i64` checksum, weighting cell `c` by `c+1`:
//!
//!   expected = Σ_t (cell_t + 1) · amount_t · iters_t

use temen_kernel::{ContextExit, Limits};
use temen_runtime::{compile_bytecode, compile_cranelift, run, Engine, RunConfig, RunMode};
use temen_text::parse_module;
use temen_verify::verify_module;

/// Reproducible xorshift PRNG (same family as the `irgen` generator), seeded per program.
struct Rng(u64);
impl Rng {
    fn new(seed: u64) -> Rng {
        Rng(seed ^ 0x9e3779b97f4a7c15 | 1)
    }
    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    /// A value in `lo..=hi`.
    fn range(&mut self, lo: u64, hi: u64) -> u64 {
        lo + self.next() % (hi - lo + 1)
    }
}

/// One worker's script: do `iters` atomic adds of `amount` to shared `cell`.
struct Worker {
    cell: u64,
    amount: u64,
    iters: u64,
}

struct Program {
    text: String,
    /// Σ_t (cell_t + 1) · amount_t · iters_t — the interleaving-invariant checksum `main` returns.
    expected: i64,
}

fn gen_program(seed: u64) -> Program {
    let mut r = Rng::new(seed);
    let cells = r.range(1, 4);
    let n = r.range(2, 6);
    let workers: Vec<Worker> = (0..n)
        .map(|_| Worker {
            cell: r.range(0, cells - 1),
            amount: r.range(1, 8),
            iters: r.range(1, 150),
        })
        .collect();

    let expected: i64 = workers
        .iter()
        .map(|w| ((w.cell + 1) * w.amount * w.iters) as i64)
        .sum();

    let mut main = String::from("func () -> (i64) {\nblock 0 () {\n  vsp = i64.const 0\n");
    for (t, w) in workers.iter().enumerate() {
        let arg = (w.cell << 32) | (w.amount << 16) | w.iters;
        main.push_str(&format!("  varg{t} = i64.const {arg}\n"));
        main.push_str(&format!("  vh{t} = thread.spawn 1 vsp varg{t}\n"));
    }
    for t in 0..workers.len() {
        main.push_str(&format!("  vj{t}_st, vj{t} = thread.join vh{t}\n"));
    }
    main.push_str("  vacc0 = i64.const 0\n");
    for c in 0..cells {
        // Shared cells live above the #1094 NULL guard: base 16384 + cell*8.
        let addr = 16384 + c * 8;
        let w = c + 1;
        main.push_str(&format!("  vaddr{c} = i64.const {addr}\n"));
        main.push_str(&format!("  vld{c} = i64.atomic.load vaddr{c}\n"));
        main.push_str(&format!("  vwt{c} = i64.const {w}\n"));
        main.push_str(&format!("  vm{c} = i64.mul vld{c} vwt{c}\n"));
        main.push_str(&format!("  vacc{} = i64.add vacc{c} vm{c}\n", c + 1));
    }
    main.push_str(&format!("  return vacc{cells}\n  }}\n}}\n"));

    let worker = r#"func (i64, i64) -> (i64) {
block 0 (vsp: i64, varg: i64) {
  c32 = i64.const 32
  hi = i64.shr_u varg c32
  mask = i64.const 65535
  cell = i64.and hi mask
  c16 = i64.const 16
  mid = i64.shr_u varg c16
  amount = i64.and mid mask
  iters = i64.and varg mask
  eight = i64.const 8
  offc = i64.mul cell eight
  base = i64.const 16384
  off = i64.add offc base
  zero = i64.const 0
  br 1(zero, off, amount, iters)
}
block 1 (i: i64, off1: i64, amount1: i64, iters1: i64) {
  cmp = i64.lt_u i iters1
  br_if cmp 2(i, off1, amount1, iters1) 3()
}
block 2 (i2: i64, off2: i64, amount2: i64, iters2: i64) {
  rmw = i64.atomic.rmw.add off2 amount2
  one = i64.const 1
  inext = i64.add i2 one
  br 1(inext, off2, amount2, iters2)
}
block 3 () {
  ret = i64.const 0
  return ret
  }
}
"#;

    let text = format!("memory 16\n{main}{worker}");
    Program { text, expected }
}

fn run_one(eng: Engine, mode: RunMode, quantum: u32) -> i64 {
    let cfg = RunConfig {
        mode,
        quantum,
        limits: Limits {
            fuel: 50_000_000,
            ..Limits::default()
        },
        ..RunConfig::default()
    };
    match run(eng, 0, &[], cfg).exit {
        ContextExit::Returned(v) if v.len() == 1 => v[0],
        other => panic!("unexpected exit {other:?}"),
    }
}

/// Generate many programs; check each against its computed checksum across Cooperative Bytecode
/// (varied preemption quanta), Parallel Bytecode, and Cranelift.
#[test]
fn generated_commutative_programs_match_oracle() {
    const PROGRAMS: u64 = 128;
    const QUANTA: &[u32] = &[1, 3, 7, 17, 64];
    const JIT_PROGRAMS: u64 = 24;

    for pseed in 0..PROGRAMS {
        let prog = gen_program(pseed);
        let m = parse_module(&prog.text)
            .unwrap_or_else(|e| panic!("parse (program seed {pseed}): {e:?}\n{}", prog.text));
        verify_module(&m)
            .unwrap_or_else(|e| panic!("verify (program seed {pseed}): {e:?}\n{}", prog.text));
        let bc = compile_bytecode(&m).expect("compile bytecode");

        // Deterministic cooperative sweeps across varied preemption quanta.
        for &q in QUANTA {
            let got = run_one(bc.clone(), RunMode::Cooperative, q);
            assert_eq!(
                got, prog.expected,
                "coop mismatch: program seed {pseed}, quantum {q}\n{}",
                prog.text
            );
        }

        // Real parallel OS-thread Carriers: TSan-clean stress.
        for run_i in 0..2 {
            let got = run_one(bc.clone(), RunMode::Parallel, 4096);
            assert_eq!(
                got, prog.expected,
                "parallel bytecode mismatch: program seed {pseed}, run #{run_i}\n{}",
                prog.text
            );
        }

        // Cranelift JIT on a deterministic prefix of generated programs.
        if pseed < JIT_PROGRAMS && temen_jit::fiber_supported() {
            let jit = compile_cranelift(&m).expect("compile cranelift");
            let got = run_one(jit, RunMode::Parallel, 4096);
            assert_eq!(
                got, prog.expected,
                "cranelift mismatch: program seed {pseed}\n{}",
                prog.text
            );
        }
    }
}

/// Cooperative Bytecode scheduling at a fixed quantum is deterministic and reproducible.
#[test]
fn generated_programs_are_reproducible() {
    for pseed in [0u64, 1, 17, 99, 200] {
        let prog = gen_program(pseed);
        let m = parse_module(&prog.text).expect("parse");
        verify_module(&m).expect("verify");
        let bc = compile_bytecode(&m).expect("compile bytecode");
        for quantum in [1u32, 5, 41] {
            let a = run_one(bc.clone(), RunMode::Cooperative, quantum);
            let b = run_one(bc.clone(), RunMode::Cooperative, quantum);
            assert_eq!(a, b, "program {pseed} / quantum {quantum} not reproducible");
        }
    }
}
