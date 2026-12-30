//! **Confinement-cost perf harness** — a cross-engine table on confinement-dense kernels, the
//! reliable/tracked instrument for the "close the gap to Wasmtime" work (DESIGN.md §1a).
//!
//! Motivation: the embench differential (`crates/temen-llvm/examples/embench.rs`) shows the gap on
//! array/memory-dense kernels (matmult/edn/picojpeg), but it needs an external Embench checkout and
//! is single-pass in CI — too noisy to tell a real 1.1× from a 1.3×. This driver is **self-contained**
//! (kernels vendored under `bench/confine/kernels/`) and **best-of-N**, so it runs locally and in CI
//! and gives stable per-kernel ratios. The headline is **temen-jit ÷ Wasmtime-w64** (the tracked
//! baseline gate); the other columns mirror embench's cross-engine set.
//!
//! Columns (each engine as ×native, like embench):
//!   native   `clang -O2 -march=native` — the oracle, self-timed (per-iter ns via large/small subtraction)
//!   temen-jit  production LLVM on-ramp (`clang -O2 -emit-llvm` → `temen_llvm` → `temen_jit`), in-process
//!   temen-bc   the bytecode interpreter (`temen_interp::bytecode`), in-process — the same IR, tree-executed
//!   tw/w64   `clang --target=wasm64` → `temen_wasm::transpile` → `temen_jit` (Wasm on-ramp, same wasm64 bytes as wt/w64)
//!   v8/w32   `clang --target=wasm32` on V8 (Node), self-timed via `bench/embench/wasm/run.mjs`
//!   v8/w64   `clang --target=wasm64` (memory64) on V8 (Node)
//!   wt/w32   `clang --target=wasm32` on in-process Wasmtime (Cranelift)
//!   wt/w64   `clang --target=wasm64` (memory64) on in-process Wasmtime — the same widths + backend as
//!            temen-jit, so **temen÷wt64** is the honest Cranelift-vs-Cranelift, same-LP64-widths comparison.
//!
//! Every lane isolates per-iteration compute by the large/small-`n` subtraction `(t(large) − t(small))
//! / Δn`, taken as the **min over reps** (the noise floor), and every engine's `run(small)` is
//! cross-checked against native before timing, so a miscompile is never benchmarked. The interpreter
//! is ~600× slower, so its `large` is **calibrated down** to a bounded per-run budget (its per-iter is
//! n-independent, so a smaller delta measures the same rate). Missing tools (no `node`, no wasm32
//! target) just leave that column blank.
//!
//! Run from `bench/`:
//!   cargo run --release --bin confine                    # human table
//!   cargo run --release --bin confine -- --only x25519,blake2b  # filter kernels
//!   cargo run --release --bin confine -- --csv           # machine-readable: kernel,temen_ns,wt64_ns,ratio
//!   cargo run --release --bin confine -- --save baseline # write bench/confine/baseline.txt
//!   cargo run --release --bin confine -- --check baseline --tol 0.15   # exit 1 if temen÷wt64 regressed >tol

use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use temen_runtime::{compile_bytecode, run, RunConfig};
use wasmtime::{Config, Engine, Instance, Module, Store, Val};

const REPS: u32 = 25;
/// The bytecode interpreter is ~600× native; cap each of its timed runs to roughly this many seconds
/// (its per-iter is n-independent, so the calibrated-down delta measures the same rate). Fewer reps
/// too — it is deterministic, so the min converges fast.
const BC_TARGET_S: f64 = 0.3;
const BC_REPS: u32 = 5;

/// (name, small-n, large-n). `large` sized so the large run is a few ms; matmul is O(N³)/iter so it
/// needs a far smaller count than the light streaming kernels.
const KERNELS: &[(&str, i64, i64)] = &[
    ("matmul", 100, 20_000),
    ("matmul_eb", 100, 20_000),
    ("edn", 100, 40_000),
    ("fir", 1_000, 12_000_000),
    ("bytes", 1_000, 12_000_000),
    // Real libsodium C crypto primitives (#3541): end-to-end C -> LLVM/Wasm -> Temen pipeline.
    ("chacha20_poly1305", 5, 2_000),
    ("x25519", 2, 200),
    ("blake2b", 5, 4_000),
    ("argon2_fill", 10, 10_000),
];

fn confine_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("confine")
}
fn kernels_dir() -> PathBuf {
    confine_dir().join("kernels")
}
fn temp_path(tag: &str, ext: &str) -> PathBuf {
    static SEQ: AtomicU64 = AtomicU64::new(0);
    let seq = SEQ.fetch_add(1, Ordering::Relaxed);
    std::env::temp_dir().join(format!(
        "confine_{}_{}_{tag}.{ext}",
        std::process::id(),
        seq
    ))
}

/// Min-over-reps per-iteration ns, isolated by the large/small subtraction.
fn per_iter(small: i64, large: i64, reps: u32, mut run: impl FnMut(i64) -> i64) -> f64 {
    let mut best = |n: i64| -> f64 {
        run(n); // warm up
        let mut b = f64::MAX;
        for _ in 0..reps {
            let t = Instant::now();
            let r = run(n);
            b = b.min(t.elapsed().as_nanos() as f64);
            std::hint::black_box(r);
        }
        b
    };
    (best(large) - best(small)) / (large - small) as f64
}

/// Native `clang -O2 -march=native` oracle: compile `kernel.c` + the self-timing driver, run it, and
/// parse `(per_iter_ns, run(small))`.
fn native_lane(cfile: &Path, small: i64, large: i64) -> Option<(f64, i64)> {
    let exe = temp_path("native", "exe");
    let ok = Command::new("clang")
        .args(["-O2", "-march=native"])
        .arg(cfile)
        .arg(confine_dir().join("native_main.c"))
        .args(["-lm", "-o"])
        .arg(&exe)
        .status()
        .map(|s| s.success())
        .unwrap_or(false);
    if !ok {
        return None;
    }
    let out = Command::new(&exe)
        .args([small.to_string(), large.to_string(), REPS.to_string()])
        .output()
        .ok()?;
    let _ = std::fs::remove_file(&exe);
    if !out.status.success() {
        return None;
    }
    parse_ns_chk(&out.stdout)
}

/// Compile `kernel.c` to LP64 bitcode, translate, and JIT it (compiled once, reused). Returns a
/// `run(n)` runner plus `run(small)` — the caller times it. The two headline lanes (temen-jit, wt/w64)
/// return runners rather than self-timing so the caller can time them **back-to-back**, keeping the
/// tracked `temen÷wt64` ratio off the perturbation of the slow informational lanes (native/interp/v8).
fn temenjit_runner(cfile: &Path, small: i64) -> Option<(impl FnMut(i64) -> i64, i64)> {
    let (module, sp, e) = translate(cfile)?;
    let mut cm = temen_jit::compile(&module, e).ok()?;
    let mut runner = move |n: i64| -> i64 {
        match cm.run(&[sp, n], None, None).expect("temen-jit run") {
            (temen_jit::JitOutcome::Returned(v), _) => v[0],
            (other, _) => panic!("temen-jit did not return: {other:?}"),
        }
    };
    let want = runner(small);
    Some((runner, want))
}

/// Time `run(n)` on the bytecode interpreter (the same IR, tree-executed). `large` is calibrated down
/// to `BC_TARGET_S` (the interp's per-iter is n-independent), so this stays bounded despite being
/// ~600× native. Returns `(per_iter_ns, run(small))`.
fn temenc_lane(cfile: &Path, small: i64, large: i64) -> Option<(f64, i64)> {
    let (module, sp, e) = translate(cfile)?;
    let eng = compile_bytecode(&module).expect("bytecode compiles");
    let runner = move |n: i64| -> i64 {
        let out = run(eng.clone(), e, &[sp, n], RunConfig::default());
        match temen_runtime::exit_values(&out.exit) {
            Some(&[v]) => v,
            _ => panic!("bytecode did not return i64: {:?}", out.exit),
        }
    };
    let want = runner(small);
    // Calibrate: measure the per-iter rate off a cheap probe, then pick the largest delta whose run
    // stays within the time budget (capped at the kernel's real `large`).
    let t0 = Instant::now();
    runner(small);
    let base = t0.elapsed().as_secs_f64();
    let probe = small + (large - small).min(small.max(1) * 4);
    let t1 = Instant::now();
    runner(probe);
    let dt = t1.elapsed().as_secs_f64();
    let per_extra = ((dt - base) / (probe - small).max(1) as f64).max(1e-12);
    let extra = (BC_TARGET_S / per_extra) as i64;
    let large_bc = (small + extra.max(1)).min(large);
    Some((per_iter(small, large_bc, BC_REPS, runner), want))
}

/// Build `kernel.c` to a wasm module at the given target (`wasm32`/`wasm64`), matching the embench
/// build's `-msimd128 -mbulk-memory` (so the wasm side auto-vectorizes to `v128` and `memcpy`/`memset`
/// lower to `memory.copy`/`fill`, not undefined libc symbols).
///
/// SIMD caveat: enabling `-msimd128` is the honest, embench-matching posture (both sides get their
/// frontend's SIMD), but it does NOT make vectorizable kernels a clean codegen comparison. The temen-jit
/// lane consumes **host** LP64 bitcode (x86 SSE2 baseline) while this lane targets **wasm simd128** —
/// different SIMD ISAs (e.g. wasm has `i64x2.mul`, x86-128 doesn't), so LLVM vectorizes each
/// differently. A vectorizable kernel's ratio can swing ±40% on this flag alone (matmul: 0.93x without
/// → 1.4x with), reflecting frontend vectorization + ISA, not just backend codegen. The clean signal
/// is the **scalar** kernels (bytes ≈ parity) and kernels whose ratio is stable across the flag (edn).
/// Returns the module path.
fn build_wasm(cfile: &Path, target: &str) -> Option<PathBuf> {
    let wasm = temp_path(target, "wasm");
    let ok = Command::new("clang")
        .args([
            &format!("--target={target}"),
            "-O2",
            "-msimd128",
            "-mbulk-memory",
            "-nostdlib",
            "-Wl,--no-entry",
            "-Wl,--export=run",
            "-Wl,--global-base=16384",
            "-Wl,--gc-sections",
        ])
        .arg(cfile)
        .arg("-o")
        .arg(&wasm)
        .stderr(std::process::Stdio::null())
        .status()
        .map(|s| s.success())
        .unwrap_or(false);
    ok.then_some(wasm)
}

/// Transpile a prebuilt `wasm64` module through `temen-wasm` and JIT it on `temen-jit`. Exercises
/// the full C → Wasm → Temen IR → Cranelift JIT path on the exact same wasm64 bytes as `wt/w64`.
fn temenwasm_runner(wasm: &Path, small: i64) -> Option<(impl FnMut(i64) -> i64, i64)> {
    let bytes = std::fs::read(wasm).ok()?;
    let t = temen_wasm::transpile(&bytes).ok()?;
    let entry = t.exports.iter().find(|(n, _)| n == "run")?.1;
    let mut cm = temen_jit::compile(&t.module, entry).ok()?;
    let mut runner = move |n: i64| -> i64 {
        match cm.run(&[n], None, None).expect("temen-wasm run") {
            (temen_jit::JitOutcome::Returned(v), _) => v[0],
            (other, _) => panic!("temen-wasm did not return: {other:?}"),
        }
    };
    let want = runner(small);
    Some((runner, want))
}

/// Instantiate a prebuilt wasm module on Wasmtime (Cranelift, default Spectre mitigation on). Returns
/// a `run(n)` runner plus `run(small)`; the caller times it.
fn wt_runner(wasm: &Path, w64: bool, small: i64) -> Option<(impl FnMut(i64) -> i64, i64)> {
    let mut cfg = Config::new();
    cfg.wasm_memory64(w64);
    let engine = Engine::new(&cfg).ok()?;
    let module = Module::from_file(&engine, wasm).ok()?;
    let mut store = Store::new(&engine, ());
    let inst = Instance::new(&mut store, &module, &[]).ok()?;
    let f = inst.get_func(&mut store, "run")?;
    let mut out = [Val::I64(0)];
    // wasm32 (`long` = i32) exports `run(i32)->i32`; wasm64 (memory64, LP64) exports `run(i64)->i64`.
    let mut runner = move |n: i64| -> i64 {
        let arg = if w64 { Val::I64(n) } else { Val::I32(n as i32) };
        f.call(&mut store, &[arg], &mut out).expect("wt run");
        match out[0] {
            Val::I64(x) => x,
            Val::I32(x) => x as i64,
            _ => panic!("unexpected wt return"),
        }
    };
    let want = runner(small);
    Some((runner, want))
}

/// Run a prebuilt wasm module on V8 (Node) via `bench/embench/wasm/run.mjs` (self-timed, same
/// subtraction methodology). `None` if `node` is missing/errors. Returns `(per_iter_ns, run(small))`.
fn v8_lane(run_mjs: &Path, wasm: &Path, small: i64, large: i64) -> Option<(f64, i64)> {
    let out = Command::new("node")
        .arg(run_mjs)
        .arg(wasm)
        .args([small.to_string(), large.to_string(), small.to_string()])
        .stderr(std::process::Stdio::null())
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    parse_ns_chk(&out.stdout)
}

/// Compile `kernel.c` to LP64 bitcode and translate to Temen IR; return `(module, entry_sp, run idx)`.
///
/// On-ramp target: `-march=x86-64-v3 -mprefer-vector-width=128`. The temen-jit on-ramp consumes *host*
/// bitcode, so unlike wasm (capped at the portable simd128 op set) it can target the real CPU's richer
/// 128-bit SIMD. `x86-64-v3` (AVX2 — universal on x86 since ~2013) gives LLVM ops simd128 has but the
/// SSE2 baseline lacks (`i32x4.mul`, wider widening muls, …); `-mprefer-vector-width=128` keeps LLVM at
/// 128-bit so Cranelift (no YMM/ZMM regclass, D58) never has to split a 256-bit vector. Together this
/// flips the vectorizable-kernel gap to parity-or-faster than Wasmtime-w64 (matmul 1.42x→0.89x), at
/// +0 escape-TCB (more `v128` ops are value-only; the verifier re-checks). See DESIGN.md D64.
fn translate(cfile: &Path) -> Option<(temen_ir::Module, i64, u32)> {
    let bc = temp_path("llvm", "ll");
    let ok = Command::new("clang")
        .args([
            "-O2",
            "-march=x86-64-v3",
            "-mprefer-vector-width=128",
            "-emit-llvm",
            "-S",
        ])
        .arg(cfile)
        .arg("-o")
        .arg(&bc)
        .status()
        .map(|s| s.success())
        .unwrap_or(false);
    if !ok {
        return None;
    }
    let t = temen_llvm::translate_ll_path(&bc).ok()?;
    let _ = std::fs::remove_file(&bc);
    let sp = t.entry_sp as i64;
    let e = t.exports.iter().find(|(n, _)| n == "run")?.1;
    Some((t.module, sp, e))
}

fn parse_ns_chk(stdout: &[u8]) -> Option<(f64, i64)> {
    let s = String::from_utf8_lossy(stdout);
    let mut it = s.lines();
    let ns = it.next()?.trim().parse::<f64>().ok()?;
    let chk = it.next()?.trim().parse::<i64>().ok()?;
    Some((ns, chk))
}

/// One kernel's row: native ns + every engine's per-iter ns (`None` = lane unavailable).
struct Row {
    name: String,
    native: Option<f64>,
    temenjit: Option<f64>,
    temenc: Option<f64>,
    tw_64: Option<f64>,
    v8_32: Option<f64>,
    v8_64: Option<f64>,
    wt_32: Option<f64>,
    wt_64: Option<f64>,
    temen_over_wt64: Option<f64>, // the tracked headline ratio
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let csv = args.iter().any(|a| a == "--csv");
    let save = args
        .iter()
        .position(|a| a == "--save")
        .map(|i| args[i + 1].clone());
    let check = args
        .iter()
        .position(|a| a == "--check")
        .map(|i| args[i + 1].clone());
    let only: Option<Vec<String>> = args
        .iter()
        .position(|a| a == "--only")
        .map(|i| args[i + 1].split(',').map(|s| s.to_string()).collect());
    let tol: f64 = args
        .iter()
        .position(|a| a == "--tol")
        .map(|i| args[i + 1].parse().unwrap())
        .unwrap_or(0.15);
    let quiet = csv || save.is_some() || check.is_some();

    let dir = kernels_dir();
    let run_mjs = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("embench/wasm/run.mjs");
    let have_node = Command::new("node")
        .arg("--version")
        .output()
        .map(|o| o.status.success())
        .unwrap_or(false)
        && run_mjs.exists();

    let mut rows: Vec<Row> = Vec::new();

    if !quiet {
        println!(
            "{:<18} {:>11} {:>9} {:>8} {:>8} {:>8} {:>8} {:>8} {:>8} {:>10}   correctness",
            "kernel",
            "native(ns)",
            "temen-jit",
            "temen-bc",
            "tw/w64",
            "v8/w32",
            "v8/w64",
            "wt/w32",
            "wt/w64",
            "temen÷wt64"
        );
    }
    for &(name, small, large) in KERNELS {
        if let Some(ref filter) = only {
            if !filter.iter().any(|f| f == name) {
                continue;
            }
        }
        let cfile = dir.join(format!("{name}.c"));
        // Build/compile every artifact first (nothing timed yet). The temen-jit lane is mandatory (the
        // whole point); everything else is best-effort.
        let Some((mut temen_run, temen_want)) = temenjit_runner(&cfile, small) else {
            eprintln!("note: {name}: temen-jit lane unavailable (clang/on-ramp) — skipped");
            continue;
        };
        let wasm32 = build_wasm(&cfile, "wasm32");
        let wasm64 = build_wasm(&cfile, "wasm64");
        let wt64 = wasm64.as_deref().and_then(|w| wt_runner(w, true, small));
        let tw64 = wasm64.as_deref().and_then(|w| temenwasm_runner(w, small));

        // Headline timing block: temen-jit and wt/w64 **back-to-back**, so the tracked `temen÷wt64` ratio
        // is measured under one consistent machine state (not straddling the slow native/interp/v8
        // lanes). Everything below this is informational.
        let temen_ns = per_iter(small, large, REPS, &mut temen_run);
        let wt_64 = wt64.map(|(mut r, c)| (per_iter(small, large, REPS, &mut r), c));
        let temen_over_wt64 = wt_64.map(|(ns, _)| temen_ns / ns);

        // Informational lanes (timed after the headline; native subprocess + interp are slow).
        let tw_64 = tw64.map(|(mut r, c)| (per_iter(small, large, REPS, &mut r), c));
        let native = native_lane(&cfile, small, large);
        let native_chk = native.map(|(_, c)| c);
        let temenc = temenc_lane(&cfile, small, large);
        let wt_32 = wasm32
            .as_deref()
            .and_then(|w| wt_runner(w, false, small))
            .map(|(mut r, c)| (per_iter(small, large, REPS, &mut r), c));
        let v8_32 = (have_node)
            .then(|| {
                wasm32
                    .as_deref()
                    .and_then(|w| v8_lane(&run_mjs, w, small, large))
            })
            .flatten();
        let v8_64 = (have_node)
            .then(|| {
                wasm64
                    .as_deref()
                    .and_then(|w| v8_lane(&run_mjs, w, small, large))
            })
            .flatten();
        for w in [wasm32, wasm64].into_iter().flatten() {
            let _ = std::fs::remove_file(w);
        }

        // Correctness: every available *64-bit* engine must agree with the oracle on `run(small)`.
        // Native is the oracle when present, else temen-jit. The w32 lanes run at 32-bit `long` (ILP32)
        // — a *different program* whose checksum legitimately differs when a kernel's result overflows
        // 32 bits (embench §header), so they are informational-only and never gate.
        let oracle = native_chk.unwrap_or(temen_want);
        let mut bad: Vec<String> = Vec::new();
        let mut chk = |label: &str, w: Option<i64>| {
            if let Some(v) = w {
                if v != oracle {
                    bad.push(format!("{label}={v}"));
                }
            }
        };
        chk("temen-jit", Some(temen_want));
        chk("temen-bc", temenc.map(|(_, c)| c));
        chk("tw/w64", tw_64.map(|(_, c)| c));
        chk("v8/w64", v8_64.map(|(_, c)| c));
        chk("wt/w64", wt_64.map(|(_, c)| c));
        assert!(
            bad.is_empty(),
            "{name}: MISCOMPILE — oracle(run({small}))={oracle}, disagree: {}",
            bad.join(" ")
        );

        let row = Row {
            name: name.to_string(),
            native: native.map(|(ns, _)| ns),
            temenjit: Some(temen_ns),
            temenc: temenc.map(|(ns, _)| ns),
            tw_64: tw_64.map(|(ns, _)| ns),
            v8_32: v8_32.map(|(ns, _)| ns),
            v8_64: v8_64.map(|(ns, _)| ns),
            wt_32: wt_32.map(|(ns, _)| ns),
            wt_64: wt_64.map(|(ns, _)| ns),
            temen_over_wt64,
        };
        if !quiet {
            // Engine columns as ×native (like embench); "—" when the lane or native is unavailable.
            let rel = |x: Option<f64>| match (x, row.native) {
                (Some(v), Some(n)) => format!("{:.2}x", v / n),
                _ => "—".to_string(),
            };
            let nat = row.native.map_or("—".to_string(), |n| format!("{n:.1}"));
            let hl = row
                .temen_over_wt64
                .map_or("—".to_string(), |r| format!("{r:.3}x"));
            println!(
                "{:<18} {nat:>11} {:>9} {:>8} {:>8} {:>8} {:>8} {:>8} {:>8} {hl:>10}   OK",
                row.name,
                rel(row.temenjit),
                rel(row.temenc),
                rel(row.tw_64),
                rel(row.v8_32),
                rel(row.v8_64),
                rel(row.wt_32),
                rel(row.wt_64),
            );
        }
        rows.push(row);
    }

    if csv {
        // kernel,native_ns,temenjit_ns,temenc_ns,v8w32_ns,v8w64_ns,wtw32_ns,wtw64_ns,temen_over_wt64,tww64_ns
        let f = |x: Option<f64>| x.map_or("".to_string(), |v| format!("{v:.4}"));
        println!("kernel,native,temenjit,temenc,v8w32,v8w64,wtw32,wtw64,temen_over_wt64,tww64");
        for r in &rows {
            println!(
                "{},{},{},{},{},{},{},{},{},{}",
                r.name,
                f(r.native),
                f(r.temenjit),
                f(r.temenc),
                f(r.v8_32),
                f(r.v8_64),
                f(r.wt_32),
                f(r.wt_64),
                f(r.temen_over_wt64),
                f(r.tw_64),
            );
        }
    }
    if let Some(path) = save {
        let body: String = rows
            .iter()
            .filter_map(|r| r.temen_over_wt64.map(|x| format!("{} {x:.4}\n", r.name)))
            .collect();
        std::fs::write(&path, body).expect("write baseline");
        eprintln!("wrote {} kernel ratios to {path}", rows.len());
    }
    if let Some(path) = check {
        let base = std::fs::read_to_string(&path).expect("read baseline");
        let mut regressed = false;
        for line in base.lines() {
            let mut it = line.split_whitespace();
            let (Some(kn), Some(bv)) = (it.next(), it.next()) else {
                continue;
            };
            let bratio: f64 = bv.parse().unwrap();
            let Some(now) = rows
                .iter()
                .find(|r| r.name == kn)
                .and_then(|r| r.temen_over_wt64)
            else {
                eprintln!("note: {kn} not measured this run");
                continue;
            };
            let grew = now / bratio - 1.0;
            let flag = if grew > tol {
                regressed = true;
                "REGRESSED"
            } else {
                "ok"
            };
            eprintln!(
                "{kn:<18} baseline {bratio:.3}x  now {now:.3}x  ({:+.1}%) {flag}",
                grew * 100.0
            );
        }
        if regressed {
            eprintln!(
                "confine: a temen÷wt64 ratio grew by more than {:.0}%",
                tol * 100.0
            );
            std::process::exit(1);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Verify all 4 real libsodium C crypto kernels (#3541) compile end-to-end through
    /// `clang -> temen-llvm -> temen-jit` and `temen-bc` (plus `temen-wasm` & Wasmtime when
    /// `wasm-ld` is installed), match native C bit-for-bit, and reproduce known RFC test vectors
    /// on iteration 1 (`chacha20_poly1305` RFC 8439, `x25519` RFC 7748 §5.2, `blake2b` RFC 7693).
    #[test]
    fn libsodium_kernels_end_to_end_parity_and_rfc_vectors() {
        let have_clang = Command::new("clang")
            .arg("--version")
            .output()
            .map(|o| o.status.success())
            .unwrap_or(false);
        if !have_clang {
            eprintln!("skipping libsodium_kernels_end_to_end_parity_and_rfc_vectors: no clang");
            return;
        }

        // (kernel, small_n, expected run(1) from independent RFC implementation)
        let cases: &[(&str, i64, Option<i64>)] = &[
            ("chacha20_poly1305", 3, Some(5_819_442_799_565_936_001)),
            ("x25519", 2, Some(2_489_289_850_949_594_791)),
            ("blake2b", 3, Some(8_154_795_478_183_683_489)),
            ("argon2_fill", 3, None),
        ];

        let dir = kernels_dir();
        for &(name, small, rfc_iter1) in cases {
            let cfile = dir.join(format!("{name}.c"));
            let (_, native_chk) = native_lane(&cfile, small, small + 1)
                .unwrap_or_else(|| panic!("{name}: native clang lane failed"));
            let bc = temp_path(name, "ll");
            let ok = Command::new("clang")
                .args([
                    "-O2",
                    "-march=x86-64-v3",
                    "-mprefer-vector-width=128",
                    "-emit-llvm",
                    "-S",
                ])
                .arg(&cfile)
                .arg("-o")
                .arg(&bc)
                .status()
                .map(|s| s.success())
                .unwrap_or(false);
            assert!(ok, "{name}: clang -emit-llvm failed");
            let tr = temen_llvm::translate_ll_path(&bc)
                .unwrap_or_else(|e| panic!("{name}: temen_llvm::translate_ll_path failed: {e:?}"));
            let _ = std::fs::remove_file(&bc);
            let entry = tr
                .exports
                .iter()
                .find(|(n, _)| n == "run")
                .unwrap_or_else(|| panic!("{name}: missing run export"))
                .1;
            let mut cm = temen_jit::compile(&tr.module, entry)
                .unwrap_or_else(|e| panic!("{name}: temen_jit::compile failed: {e:?}"));
            let sp = tr.entry_sp as i64;
            let mut jit_run = move |n: i64| -> i64 {
                match cm.run(&[sp, n], None, None).expect("temen-jit run") {
                    (temen_jit::JitOutcome::Returned(v), _) => v[0],
                    (other, _) => panic!("temen-jit did not return: {other:?}"),
                }
            };
            let jit_chk = jit_run(small);
            assert_eq!(
                jit_chk, native_chk,
                "{name}: temen-jit run({small}) mismatch vs native"
            );

            let iter1_jit = jit_run(1);
            if let Some(want_rfc) = rfc_iter1 {
                assert_eq!(
                    iter1_jit, want_rfc,
                    "{name}: run(1) diverged from RFC reference vector"
                );
            }

            // Bytecode interpreter parity on run(1).
            let eng = compile_bytecode(&tr.module).expect("bytecode compile");
            let out = run(eng, entry, &[sp, 1], RunConfig::default());
            let bc_chk = match temen_runtime::exit_values(&out.exit) {
                Some(&[v]) => v,
                other => panic!("{name}: bytecode did not return i64: {other:?}"),
            };
            assert_eq!(bc_chk, iter1_jit, "{name}: temen-bc run(1) mismatch");

            // If wasm-ld is installed, verify C -> wasm64 -> temen-wasm -> temen-jit and Wasmtime.
            if let Some(wasm64) = build_wasm(&cfile, "wasm64") {
                let (_, wt_chk) = wt_runner(&wasm64, true, small)
                    .unwrap_or_else(|| panic!("{name}: wt/w64 lane failed"));
                assert_eq!(wt_chk, native_chk, "{name}: wt/w64 run({small}) mismatch");
                let (_, tw_chk) = temenwasm_runner(&wasm64, small)
                    .unwrap_or_else(|| panic!("{name}: tw/w64 (temen-wasm) lane failed"));
                assert_eq!(tw_chk, native_chk, "{name}: tw/w64 run({small}) mismatch");
                let _ = std::fs::remove_file(&wasm64);
            }
        }
    }
}
