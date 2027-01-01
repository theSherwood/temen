//! **Compile-time phase breakdown benchmark (`#3581` / `#3417` Slice 0).**
//!
//! Measures per-phase wall and CPU time across real committed `.temen` modules:
//! - `decode` (`temen_encode::decode_module`)
//! - `verify` (`temen_verify::verify_module`)
//! - `bytecode` (`temen_bytecode::compile_module`)
//! - `jit(speed)` & `jit(none)` (`temen_jit::compile_kernel_module_with_opts` with
//!   `CompilePhaseTimings`), breaking down `lower`, `cranelift`, `validate.rs`, `define`,
//!   `trampolines`, and `finalize`, plus emitted `code_bytes` and throughput (`MB/s`).
//!
//! Run from `bench/`:
//!   cargo run --release --bin compile_phases
//!   cargo run --release --bin compile_phases -- path/to/mod.temen ...

use std::path::{Path, PathBuf};
use std::sync::atomic::Ordering;
use std::time::Instant;

use temen_jit::kernel_engine::{compile_kernel_module_with_opts, BoundMode, KernelCompileOpts};
use temen_jit::{CompilePhaseTimings, JitOptLevel};

const DEFAULT_ASSETS: &[(&str, &str)] = &[
    ("uxn", "browser/web/assets/uxn.temen"),
    ("linux_rv64", "browser/web/assets/linux_rv64.temen"),
    ("chibicc", "browser/web/assets/chibicc.temen"),
    ("lua_snapshot", "browser/web/assets/lua_snapshot.temen"),
    ("temen-leng", "browser/web/assets/temen-leng.temen"),
];

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("bench/ has repo parent")
        .to_path_buf()
}

fn ms(ns: u64) -> f64 {
    ns as f64 / 1e6
}

fn bench_jit(m: &temen_ir::Module, opt_level: JitOptLevel) -> (f64, CompilePhaseTimings) {
    let timings = CompilePhaseTimings::default();
    let t0 = Instant::now();
    let _compiled = compile_kernel_module_with_opts(
        m,
        KernelCompileOpts {
            bound_mode: BoundMode::DynamicVmCtx,
            opt_level,
            phase_timings: Some(&timings),
            ..Default::default()
        },
    )
    .expect("JIT compile succeeds");
    let wall_ms = t0.elapsed().as_secs_f64() * 1e3;
    (wall_ms, timings)
}

fn run_one(name: &str, path: &Path) {
    let bytes = std::fs::read(path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
    let wire_kb = bytes.len() as f64 / 1024.0;

    let t_dec = Instant::now();
    let m = temen_encode::decode_module(&bytes)
        .unwrap_or_else(|e| panic!("decode {}: {e:?}", path.display()));
    let dec_ms = t_dec.elapsed().as_secs_f64() * 1e3;

    let t_ver = Instant::now();
    temen_verify::verify_module(&m).unwrap_or_else(|e| panic!("verify {}: {e:?}", path.display()));
    let ver_ms = t_ver.elapsed().as_secs_f64() * 1e3;

    let t_bc = Instant::now();
    let _bc = temen_bytecode::compile_module(&m)
        .unwrap_or_else(|e| panic!("bytecode {}: {e:?}", path.display()));
    let bc_ms = t_bc.elapsed().as_secs_f64() * 1e3;

    // Warm up Cranelift ISA + trampolines once on first module before reporting.
    let (speed_wall, speed_pt) = bench_jit(&m, JitOptLevel::Speed);
    let (none_wall, none_pt) = bench_jit(&m, JitOptLevel::None);

    let speed_code = speed_pt.code_bytes.load(Ordering::Relaxed);
    let none_code = none_pt.code_bytes.load(Ordering::Relaxed);

    let speed_lower = ms(speed_pt.lower_ns.load(Ordering::Relaxed));
    let speed_cl = ms(speed_pt.cranelift_ns.load(Ordering::Relaxed));
    let speed_val = ms(speed_pt.validate_ns.load(Ordering::Relaxed));
    let speed_def = ms(speed_pt.define_ns.load(Ordering::Relaxed));
    let speed_tr = ms(speed_pt.trampoline_ns.load(Ordering::Relaxed));
    let speed_fin = ms(speed_pt.finalize_ns.load(Ordering::Relaxed));
    let speed_cpu_sum = speed_lower + speed_cl + speed_val;
    let val_share = if speed_cpu_sum > 0.0 {
        100.0 * speed_val / speed_cpu_sum
    } else {
        0.0
    };
    let speed_mbs = (bytes.len() as f64 / (1024.0 * 1024.0)) / (speed_wall / 1e3);

    let none_cl = ms(none_pt.cranelift_ns.load(Ordering::Relaxed));
    let none_val = ms(none_pt.validate_ns.load(Ordering::Relaxed));
    let none_speedup = if none_wall > 0.0 {
        speed_wall / none_wall
    } else {
        0.0
    };

    println!(
        "{:<14} {:>6.0}K {:>5} | dec {:>5.1} ver {:>5.1} bc {:>5.1} | \
         speed {:>6.1}ms ({:>4.1} MB/s, {:>5.0}K code) \
         [cpu: lower {:>5.1} cl {:>6.1} val {:>5.1} ({:>4.1}%) | def {:>4.1} tr {:>4.1} fin {:>4.1}] | \
         none {:>6.1}ms ({:>4.2}x, {:>5.0}K code, cl {:>5.1} val {:>5.1})",
        name,
        wire_kb,
        m.funcs.len(),
        dec_ms,
        ver_ms,
        bc_ms,
        speed_wall,
        speed_mbs,
        speed_code as f64 / 1024.0,
        speed_lower,
        speed_cl,
        speed_val,
        val_share,
        speed_def,
        speed_tr,
        speed_fin,
        none_wall,
        none_speedup,
        none_code as f64 / 1024.0,
        none_cl,
        none_val,
    );
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let root = repo_root();

    // Prime ISA caches (Speed + None) and preserve-all trampolines with a tiny module so cold
    // one-time process init does not skew the first asset row.
    let warmup = temen_text::parse_module(
        "func () -> (i64) { block 0 () { v0 = i64.const 0\n return v0 } }",
    )
    .expect("warmup parses");
    temen_verify::verify_module(&warmup).expect("warmup verifies");
    let _ = bench_jit(&warmup, JitOptLevel::Speed);
    let _ = bench_jit(&warmup, JitOptLevel::None);

    let targets: Vec<(String, PathBuf)> = if args.is_empty() {
        DEFAULT_ASSETS
            .iter()
            .map(|(n, rel)| ((*n).to_string(), root.join(rel)))
            .filter(|(_, p)| p.exists())
            .collect()
    } else {
        args.into_iter()
            .map(|s| {
                let p = PathBuf::from(&s);
                let name = p
                    .file_stem()
                    .map(|st| st.to_string_lossy().into_owned())
                    .unwrap_or(s);
                (name, p)
            })
            .collect()
    };

    println!(
        "compile-time phase breakdown (times in ms; parallel worker phases report summed CPU ms across {} threads)\n",
        std::thread::available_parallelism().map_or(1, |p| p.get())
    );
    for (name, path) in targets {
        run_one(&name, &path);
    }
}
