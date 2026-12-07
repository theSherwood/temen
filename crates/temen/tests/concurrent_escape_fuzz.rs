//! **Generative** concurrent escape-oracle (`DESIGN.md` §4/§12/§18) — the broad-coverage version of
//! the hand-written cases in `concurrent_escape.rs`.
//!
//! Generates interleaving-invariant concurrent programs (commutative `atomic.rmw.add` to shared
//! cells at `16384 + cell*8`, above the #1094 NULL guard) and runs each on both Bytecode and
//! Cranelift JIT via native `temen-runtime`, byte-comparing their final windows and asserting
//! every cell holds its exact expected sum with nothing outside `[16384, 16384 + cells*8)`
//! touched.
#![cfg(any(
    all(unix, target_arch = "x86_64"),
    all(unix, target_arch = "aarch64"),
    all(windows, target_arch = "x86_64")
))]

use temen_kernel::ContextExit;
use temen_runtime::{compile_bytecode, compile_cranelift, run, RunConfig, RunMode};

const WINDOW: u64 = 1 << 16; // `memory 16` ⇒ 64 KiB, fully mapped (reserved == mapped).
const GUARD: u64 = 16384;

/// Reproducible xorshift PRNG (same family as `irgen`/`concurrent_fuzz`).
struct Rng(u64);
impl Rng {
    fn new(seed: u64) -> Rng {
        Rng(seed ^ 0x9e37_79b9_7f4a_7c15 | 1)
    }
    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    fn range(&mut self, lo: u64, hi: u64) -> u64 {
        lo + self.next() % (hi - lo + 1)
    }
}

struct Worker {
    cell: u64,
    amount: u64,
    iters: u64,
}

struct Program {
    text: String,
    /// `expected[c]` = final value of cell `c`, which must land confined at window offset `16384 + c*8`.
    expected: Vec<u64>,
}

fn gen_program(seed: u64) -> Program {
    let mut r = Rng::new(seed);
    let cells = r.range(1, 4);
    let n = r.range(2, 6);
    let base = GUARD;

    let workers: Vec<Worker> = (0..n)
        .map(|_| Worker {
            cell: r.range(0, cells - 1),
            amount: r.range(1, 8),
            iters: r.range(1, 150),
        })
        .collect();

    let mut expected = vec![0u64; cells as usize];
    for w in &workers {
        expected[w.cell as usize] += w.amount * w.iters;
    }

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
        let addr = base + c * 8;
        let wt = c + 1;
        main.push_str(&format!("  vaddr{c} = i64.const {addr}\n"));
        main.push_str(&format!("  vld{c} = i64.atomic.load vaddr{c}\n"));
        main.push_str(&format!("  vwt{c} = i64.const {wt}\n"));
        main.push_str(&format!("  vm{c} = i64.mul vld{c} vwt{c}\n"));
        main.push_str(&format!("  vacc{} = i64.add vacc{c} vm{c}\n", c + 1));
    }
    main.push_str(&format!("  return vacc{cells}\n  }}\n}}\n"));

    let worker = format!(
        r#"func (i64, i64) -> (i64) {{
block 0 (vsp: i64, varg: i64) {{
  c32 = i64.const 32
  hi = i64.shr_u varg c32
  mask = i64.const 65535
  cell = i64.and hi mask
  c16 = i64.const 16
  mid = i64.shr_u varg c16
  amount = i64.and mid mask
  iters = i64.and varg mask
  eight = i64.const 8
  coff = i64.mul cell eight
  base = i64.const {base}
  off = i64.add base coff
  zero = i64.const 0
  br 1(zero, off, amount, iters)
}}
block 1 (i: i64, off1: i64, amount1: i64, iters1: i64) {{
  cmp = i64.lt_u i iters1
  br_if cmp 2(i, off1, amount1, iters1) 3()
}}
block 2 (i2: i64, off2: i64, amount2: i64, iters2: i64) {{
  rmw = i64.atomic.rmw.add off2 amount2
  one = i64.const 1
  inext = i64.add i2 one
  br 1(inext, off2, amount2, iters2)
}}
block 3 () {{
  ret = i64.const 0
  return ret
  }}
}}
"#
    );

    Program {
        text: format!("memory 16\n{main}{worker}"),
        expected,
    }
}

#[test]
fn generated_concurrent_programs_confine_in_window_atomics() {
    let programs: u64 = if cfg!(windows) { 40 } else { 150 };

    for pseed in 0..programs {
        let prog = gen_program(pseed);
        let m = temen::text::parse_module(&prog.text)
            .unwrap_or_else(|e| panic!("parse (seed {pseed}): {e:?}\n{}", prog.text));
        temen::verify::verify_module(&m)
            .unwrap_or_else(|e| panic!("verify (seed {pseed}): {e:?}\n{}", prog.text));

        let bc_out = run(
            compile_bytecode(&m).expect("compile bytecode"),
            0,
            &[],
            RunConfig {
                mode: RunMode::Cooperative,
                ..RunConfig::default()
            },
        );
        let jit_out = run(
            compile_cranelift(&m)
                .unwrap_or_else(|e| panic!("jit compile (seed {pseed}): {e:?}\n{}", prog.text)),
            0,
            &[],
            RunConfig {
                mode: RunMode::Parallel,
                ..RunConfig::default()
            },
        );

        assert!(
            matches!(bc_out.exit, ContextExit::Returned(_)),
            "bytecode trapped (seed {pseed}): {:?}\n{}",
            bc_out.exit,
            prog.text
        );
        assert_eq!(
            jit_out.exit, bc_out.exit,
            "jit/bytecode results diverge (seed {pseed})\n{}",
            prog.text
        );

        let bmem = bc_out
            .memory
            .as_ref()
            .expect("bytecode memory")
            .read_vec(GUARD, WINDOW - GUARD)
            .expect("read bytecode window above guard");
        let jmem = jit_out
            .memory
            .as_ref()
            .expect("jit memory")
            .read_vec(GUARD, WINDOW - GUARD)
            .expect("read jit window above guard");
        assert_eq!(
            bmem, jmem,
            "concurrent escape-oracle: bytecode/JIT windows diverge (seed {pseed})\n{}",
            prog.text
        );

        for (c, &want) in prog.expected.iter().enumerate() {
            let slot = c * 8;
            let got = u64::from_le_bytes(bmem[slot..slot + 8].try_into().unwrap());
            assert_eq!(
                got,
                want,
                "cell {c} did not confine to slot {} with the expected sum (seed {pseed})\n{}",
                GUARD as usize + slot,
                prog.text
            );
        }
        let cells_end = prog.expected.len() * 8;
        assert!(
            bmem[cells_end..].iter().all(|&b| b == 0),
            "a concurrent access landed outside the confined cells (seed {pseed})\n{}",
            prog.text
        );
    }
}
