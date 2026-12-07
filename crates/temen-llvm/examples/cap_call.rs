//! **Capability-call (host-boundary) overhead.** `call.cap` is how a guest reaches the host — every
//! I/O, clock, spawn, and the durable safepoint story flows through it — yet it's invisible in the
//! compute benchmarks. This driver measures the per-`call.cap` cost across the three engines by
//! timing a loop whose body is a single `call.cap` to the cheapest host capability (the clock read),
//! minus an identical loop with no `call.cap` (so only the host-boundary crossing remains).
//!
//! The clock cap is serviced the same way each engine reaches the host: the tree-walker and bytecode
//! engine dispatch through the in-process `Host`; the JIT is timed twice — through the generic
//! `temen_run::cap_thunk` (§9 trampoline: marshalling + indirect dispatch) and through the §9/D45
//! devirtualized **fast resolver** that `run_powerbox` wires by default for known caps. Comparing the
//! two isolates what the fast path buys: with `Host::fast_clock_now` (the ISSUES.md I12 allocation-free
//! inline read) the fast path is ~9× cheaper than generic for `Clock.now()`. (The *whole* win only
//! shows when the `call.cap` matches the resolver's claimed arity — the clock is **0-arg**, so the
//! call below passes no args; a stray arg silently falls back to the generic path.)
//!
//! Run: cd crates/temen-llvm && cargo run --release --example cap_call

use std::hint::black_box;
use std::time::Instant;

use temen_interp::{Host, Value};
use temen_ir::{cap_id, handles, Module};
use temen_runtime::{
    compile_bytecode, compile_cranelift, run, GrantKind, InitialGrant, RunConfig, RunMode,
    StdPowerbox, STD_HANDLE_CLOCK,
};

// `(i32 clk, i32 n) -> i64`: loop `n` times, each calling `Clock.now()` (type_id 2, op 0, **0 args** —
// the real signature, so the §9/D45 fast resolver `(CLOCK,0,0,1)` actually engages) and folding the
// result. The clock handle and `n` are threaded as block params (cross-block values must be).
const CAPCALL_SRC: &str = r#"
func (i32, i32) -> (i64) {
block 0 (v0: i32, v1: i32) {
  v2 = i64.const 0
  v3 = i32.const 0
  br 1(v3, v2, v0, v1)
}
block 1 (v4: i32, v5: i64, v6: i32, v7: i32) {
  v8 = call.cap 2 0 () -> (i64) v6 ()
  v9 = i64.add v5 v8
  v10 = i32.const 1
  v11 = i32.add v4 v10
  v12 = i32.lt_s v11 v7
  br_if v12 1(v11, v9, v6, v7) 2(v9)
}
block 2 (v13: i64) {
  return v13
  }
}
"#;

// The same loop with the `call.cap` replaced by one loop-carried `i64.add` (acc = acc+acc) — an
// equally cheap, fold-resistant body — so subtracting its per-iter leaves just the host-boundary cost.
const BASELINE_SRC: &str = r#"
func (i32) -> (i64) {
block 0 (v0: i32) {
  v1 = i64.const 1
  v2 = i32.const 0
  br 1(v2, v1, v0)
}
block 1 (v3: i32, v4: i64, v5: i32) {
  v6 = i64.add v4 v4
  v7 = i32.const 1
  v8 = i32.add v3 v7
  v9 = i32.lt_s v8 v5
  br_if v9 1(v8, v6, v5) 2(v6)
}
block 2 (v10: i64) {
  return v10
  }
}
"#;

const SMALL: i32 = 1_000;
const LARGE: i32 = 2_000_000;

fn parse(src: &str) -> Module {
    let m = temen_text::parse_module(src).expect("parse");
    temen_verify::verify_module(&m).expect("verify");
    m
}

/// Per-iteration ns via the two-point `(T(LARGE) − T(SMALL)) / Δn` min-of-reps fit.
fn per_iter(mut run_n: impl FnMut(i32)) -> f64 {
    let mut m = |n: i32| {
        run_n(n);
        let mut best = f64::MAX;
        for _ in 0..9 {
            let t = Instant::now();
            run_n(n);
            best = best.min(t.elapsed().as_nanos() as f64);
        }
        best
    };
    (m(LARGE) - m(SMALL)) / (LARGE - SMALL) as f64
}

/// Time a module that takes `(clk, n)` (cap version) or `(n)` (baseline) on all engines.
fn time_engines(m: &Module, has_cap: bool) -> (f64, f64, f64) {
    let args_iv = |clk: i32, n: i32| -> Vec<Value> {
        if has_cap {
            vec![Value::I32(clk), Value::I32(n)]
        } else {
            vec![Value::I32(n)]
        }
    };
    let rt_clk = handles::pack(0, 1) as i32;
    let args_i64 = |n: i32| -> Vec<i64> {
        if has_cap {
            vec![rt_clk as i64, n as i64]
        } else {
            vec![n as i64]
        }
    };
    let make_cfg = |mode: RunMode| {
        let pb = StdPowerbox::new(Vec::new());
        let mut cfg = RunConfig {
            mode,
            initial_grants: vec![InitialGrant {
                name: "clock".into(),
                kind: GrantKind::Host {
                    type_id: cap_id::CLOCK,
                    inner_handle: STD_HANDLE_CLOCK,
                },
            }],
            ..RunConfig::default()
        };
        pb.configure_run(&mut cfg);
        cfg
    };

    let tw = per_iter(|n| {
        let mut host = Host::new();
        let clk = host.grant_clock();
        let mut fuel = u64::MAX;
        let r = temen_interp::run_with_host(m, 0, &args_iv(clk, n), &mut fuel, &mut host);
        black_box(&r);
    });
    let bc_eng = compile_bytecode(m).expect("compile bytecode");
    let bc = per_iter(|n| {
        let r = run(
            bc_eng.clone(),
            0,
            &args_i64(n),
            make_cfg(RunMode::Cooperative),
        );
        black_box(&r.exit);
    });
    let jit_eng = compile_cranelift(m).expect("compile cranelift");
    let jit = per_iter(|n| {
        let r = run(
            jit_eng.clone(),
            0,
            &args_i64(n),
            make_cfg(RunMode::Parallel),
        );
        black_box(&r.exit);
    });
    (tw, bc, jit)
}

fn main() {
    let cap = parse(CAPCALL_SRC);
    let base = parse(BASELINE_SRC);

    let (tw_c, bc_c, jit_c) = time_engines(&cap, true);
    let (tw_b, bc_b, jit_b) = time_engines(&base, false);

    println!(
        "{:<14} {:>12} {:>12} {:>14} {:>14}",
        "engine", "cap loop", "baseline", "call.cap cost", "vs baseline"
    );
    println!(
        "{:<14} {:>12} {:>12} {:>14} {:>14}",
        "", "(ns/iter)", "(ns/iter)", "(ns/call)", ""
    );
    for (name, c, b) in [
        ("tree-walk", tw_c, tw_b),
        ("bytecode", bc_c, bc_b),
        ("jit", jit_c, jit_b),
    ] {
        let cost = c - b;
        println!(
            "{name:<14} {c:>12.2} {b:>12.2} {cost:>14.2} {:>13.1}x",
            c / b.max(0.001)
        );
    }
    println!(
        "\n(call.cap cost = cap-loop per-iter − a no-cap loop of the same shape, so it isolates the\n \
         host-boundary crossing on each engine.)"
    );
}
