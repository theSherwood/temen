//! **Durability overhead.** Quantifies the steady-state poll tax and freeze/thaw wall time on
//! `temen-runtime`'s bytecode engine.
//!
//! Run: cargo run --release --example durable_overhead -p temen-durable

use std::hint::black_box;
use std::time::Instant;

use temen_durable::{
    arm_freeze_after_backedges, begin_thaw, init_durable_window, read_state, transform_module,
    STATE_UNWINDING,
};
use temen_ir::{Memory, Module};
use temen_kernel::Limits;
use temen_runtime::{compile_bytecode, run, RunConfig, RunMode, RunOutput};

const TEST_ARENA: temen_ir::durable_abi::ShadowArena =
    temen_ir::durable_abi::ShadowArena::new(16448, 65536);

const SIZE_LOG2: u8 = 18;
const WINDOW: usize = 1 << SIZE_LOG2;
const SMALL: i64 = 1_000;
const LARGE: i64 = 2_000_000;

const KERNELS: &[(&str, &str)] = &[
    (
        "tight",
        r#"
func (i64) -> (i64) {
block 0 (v0: i64) {
  v1 = i64.const 0
  br 1(v1, v1, v0)
}
block 1 (v2: i64, v3: i64, v4: i64) {
  v5 = i64.const 1
  v6 = i64.add v3 v5
  v7 = i64.add v2 v5
  v8 = i64.lt_s v7 v4
  br_if v8 1(v7, v6, v4) 2(v6)
}
block 2 (v9: i64) {
  return v9
  }
}
"#,
    ),
    (
        "lcg",
        r#"
func (i64) -> (i64) {
block 0 (v0: i64) {
  v1 = i64.const 0
  br 1(v1, v1, v0)
}
block 1 (v2: i64, v3: i64, v4: i64) {
  v5 = i64.const 1103515245
  v6 = i64.mul v3 v5
  v7 = i64.const 12345
  v8 = i64.add v6 v7
  v9 = i64.const 1
  v10 = i64.add v2 v9
  v11 = i64.lt_s v10 v4
  br_if v11 1(v10, v8, v4) 2(v8)
}
block 2 (v12: i64) {
  return v12
  }
}
"#,
    ),
];

fn parse(src: &str) -> Module {
    let mut m = temen_text::parse_module(src).expect("parse");
    m.memory = Some(Memory {
        size_log2: SIZE_LOG2,
        shadow: Some(TEST_ARENA),
    });
    m
}

fn capture_window(out: &RunOutput, len: usize) -> Vec<u8> {
    let mut buf = vec![0u8; len];
    if let Some(ref mem) = out.memory {
        let page = mem.page_size().max(4096) as usize;
        let total = len.min(mem.window_size() as usize);
        let mut off = 0usize;
        while off < total {
            let chunk = (total - off).min(page);
            let _ = mem.read_bytes(off as u64, &mut buf[off..off + chunk]);
            off += chunk;
        }
    }
    buf
}

fn run_cfg(win: Option<Vec<u8>>, durable: bool) -> RunConfig {
    RunConfig {
        mode: RunMode::Cooperative,
        limits: Limits {
            fuel: u64::MAX,
            ..Limits::default()
        },
        reserved_size_log2: Some(SIZE_LOG2),
        init_mem: win,
        durable_run: Some(durable),
        ..RunConfig::default()
    }
}

fn best(reps: usize, mut f: impl FnMut()) -> f64 {
    f();
    let mut b = f64::MAX;
    for _ in 0..reps {
        let t = Instant::now();
        f();
        b = b.min(t.elapsed().as_nanos() as f64);
    }
    b
}

fn per_iter(mut run_n: impl FnMut(i64)) -> f64 {
    let mut m = |n: i64| best(9, || run_n(n));
    (m(LARGE) - m(SMALL)) / (LARGE - SMALL) as f64
}

fn main() {
    println!(
        "{:<8} {:>12} {:>12} {:>12} {:>9}",
        "kernel", "plain(ns)", "durable(ns)", "tax(ns)", "tax%"
    );
    for &(name, src) in KERNELS {
        let orig = parse(src);
        temen_verify::verify_module(&orig).expect("verify original");
        let dur = transform_module(&orig).expect("transform");
        temen_verify::verify_module(&dur).expect("verify durable");
        let orig_eng = compile_bytecode(&orig).expect("compile orig");
        let dur_eng = compile_bytecode(&dur).expect("compile dur");

        let plain = per_iter(|n| {
            let out = run(orig_eng.clone(), 0, &[n], run_cfg(None, false));
            black_box(&out.exit);
        });
        let durable = per_iter(|n| {
            let win = init_durable_window(WINDOW, TEST_ARENA);
            let out = run(dur_eng.clone(), 0, &[n], run_cfg(Some(win), true));
            black_box(&out.exit);
        });
        let tax = durable - plain;
        println!(
            "{name:<8} {plain:>12.3} {durable:>12.3} {tax:>12.3} {:>8.1}%",
            100.0 * tax / plain
        );
    }

    let orig = parse(KERNELS[1].1);
    let dur = transform_module(&orig).expect("transform");
    let dur_eng = compile_bytecode(&dur).expect("compile dur");
    let n = LARGE;
    let half = n / 2;

    let mut probe = init_durable_window(WINDOW, TEST_ARENA);
    arm_freeze_after_backedges(&mut probe, TEST_ARENA, half);
    let out = run(dur_eng.clone(), 0, &[n], run_cfg(Some(probe), true));
    let snap = capture_window(&out, WINDOW);
    let froze = read_state(&snap, TEST_ARENA) == STATE_UNWINDING;

    let freeze = best(15, || {
        let mut win = init_durable_window(WINDOW, TEST_ARENA);
        arm_freeze_after_backedges(&mut win, TEST_ARENA, half);
        let out = run(dur_eng.clone(), 0, &[n], run_cfg(Some(win), true));
        black_box(&out.exit);
    });

    let thaw = best(15, || {
        let mut img = snap.clone();
        begin_thaw(&mut img, TEST_ARENA, 0);
        let out = run(dur_eng.clone(), 0, &[n], run_cfg(Some(img), true));
        black_box(&out.exit);
    });

    println!(
        "\nfreeze / thaw (lcg, n={n}, checkpoint at the n/2 back-edge):{}\n  \
         freeze (run to n/2 + unwind + spill) : {:>9.1} µs\n  \
         thaw   (restore + rewind + run to n) : {:>9.1} µs\n  \
         snapshot window image                : {} KiB serialized",
        if froze {
            ""
        } else {
            "  [warn: probe did not observe UNWINDING]"
        },
        freeze / 1e3,
        thaw / 1e3,
        WINDOW / 1024,
    );
}
