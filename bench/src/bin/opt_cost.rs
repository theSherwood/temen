//! **`temen-opt` cost-vs-benefit & amortization benchmark (`#1391`).**
//!
//! Measures compile-time overhead (`optimize_module` / `optimize_linked` + re-verify + JIT/bytecode
//! compile), IR/wire size deltas, and steady-state runtime speedups on both Cranelift JIT and the
//! bytecode interpreter — reporting **time-to-amortize** (break-even guest runtime in ms) across:
//! 1. Real committed `.temen` assets (`uxn`, `chibicc`, `lua_snapshot`, `linux_rv64`, `temen-leng`)
//! 2. Executable workloads separating **LLVM `-O2` compiled guests** (`parse_llvm`) from
//!    **unoptimized / helper-heavy frontends** (`unopt_loop`, `jacl_add_small`, `jacl_add_full`).
//!
//! Run from `bench/`:
//!   cargo run --release --bin opt_cost

use std::path::{Path, PathBuf};
use std::time::Instant;

use temen_ir::Module;
use temen_jit::kernel_engine::{compile_kernel_module_with_opts, BoundMode, KernelCompileOpts};
use temen_jit::JitOptLevel;
use temen_opt::{optimize_linked, optimize_module, LinkOpt};

const DEFAULT_ASSETS: &[(&str, &str)] = &[
    ("uxn", "browser/web/assets/uxn.temen"),
    ("linux_rv64", "browser/web/assets/linux_rv64.temen"),
    ("chibicc", "browser/web/assets/chibicc.temen"),
    ("lua_snapshot", "browser/web/assets/lua_snapshot.temen"),
    ("temen-leng", "browser/web/assets/temen-leng.temen"),
];

#[derive(Clone, Copy)]
enum OptMode {
    Raw,
    LinkedDefault,
    LinkedSpeed,
    OptimizeModule,
    Inline96Opt,
}

impl OptMode {
    const ASSET_MODES: [Self; 4] = [
        Self::Raw,
        Self::LinkedDefault,
        Self::LinkedSpeed,
        Self::OptimizeModule,
    ];

    const WORKLOAD_MODES: [Self; 5] = [
        Self::Raw,
        Self::LinkedDefault,
        Self::LinkedSpeed,
        Self::OptimizeModule,
        Self::Inline96Opt,
    ];

    fn label(self) -> &'static str {
        match self {
            Self::Raw => "raw",
            Self::LinkedDefault => "linked(def)",
            Self::LinkedSpeed => "linked(spd)",
            Self::OptimizeModule => "opt_module",
            Self::Inline96Opt => "inline96+opt",
        }
    }

    fn apply(self, m: &Module) -> (Module, f64) {
        let t0 = Instant::now();
        let out = match self {
            Self::Raw => return (m.clone(), 0.0),
            Self::LinkedDefault => optimize_linked(m, LinkOpt::Default),
            Self::LinkedSpeed => optimize_linked(m, LinkOpt::Speed),
            Self::OptimizeModule => optimize_module(m),
            Self::Inline96Opt => {
                let inlined = temen_opt::interproc::inline_calls_with(
                    m,
                    temen_opt::interproc::InlineLimits {
                        max_callee: temen_opt::LINKED_SPEED_MAX_CALLEE,
                        budget: 4096,
                        max_caller: temen_opt::LINKED_SPEED_MAX_CALLER,
                    },
                );
                optimize_module(&inlined)
            }
        };
        temen_verify::verify_module(&out).expect("optimized module must re-verify");
        (out, t0.elapsed().as_secs_f64() * 1e3)
    }
}

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("bench/ has repo parent")
        .to_path_buf()
}

fn total_insts(m: &Module) -> usize {
    m.funcs
        .iter()
        .flat_map(|f| f.blocks.iter().map(|b| b.insts.len()))
        .sum()
}

fn jit_compile_ms(m: &Module) -> f64 {
    let t0 = Instant::now();
    let _c = compile_kernel_module_with_opts(
        m,
        KernelCompileOpts {
            bound_mode: BoundMode::DynamicVmCtx,
            opt_level: JitOptLevel::Speed,
            ..Default::default()
        },
    )
    .expect("JIT compile succeeds");
    t0.elapsed().as_secs_f64() * 1e3
}

fn bc_compile_ms(m: &Module) -> f64 {
    let t0 = Instant::now();
    let _bc = temen_bytecode::compile_module(m).expect("bytecode compile succeeds");
    t0.elapsed().as_secs_f64() * 1e3
}

fn fmt_amort(cold_delta_ms: f64, raw_ns: f64, opt_ns: f64) -> String {
    if cold_delta_ms <= 0.0 {
        if opt_ns <= raw_ns {
            return "0.0 ms (wins cold)".to_string();
        }
        return "never (slower)".to_string();
    }
    let saved_frac = (raw_ns - opt_ns) / raw_ns;
    if saved_frac <= 0.005 {
        return "never (no speedup)".to_string();
    }
    let breakeven_ms = cold_delta_ms / saved_frac;
    if breakeven_ms >= 1000.0 {
        format!("{:.2} s", breakeven_ms / 1e3)
    } else {
        format!("{:.1} ms", breakeven_ms)
    }
}

fn bench_assets(root: &Path, include_huge: bool) {
    println!("=== Part 1: Committed .temen assets (cold compile + opt cost) ===");
    println!(
        "{:<13} {:<12} | {:>8} {:>15} {:>8} | {:>7} {:>8} {:>9}",
        "asset", "mode", "opt(ms)", "insts", "wire(KB)", "bc(ms)", "jit(ms)", "cold(ms)"
    );
    println!("{}", "-".repeat(92));

    for &(name, rel) in DEFAULT_ASSETS {
        let path = root.join(rel);
        if !path.exists() {
            continue;
        }
        let bytes = std::fs::read(&path).expect("read asset");
        let raw = temen_encode::decode_module(&bytes).expect("decode asset");
        temen_verify::verify_module(&raw).expect("verify raw");
        let raw_insts = total_insts(&raw);

        for mode in OptMode::ASSET_MODES {
            if !include_huge && matches!(mode, OptMode::OptimizeModule) && raw_insts > 45_000 {
                println!(
                    "{:<13} {:<12} | {:>8} ({} insts — superlinear >240s; pass --all to run)",
                    name,
                    mode.label(),
                    "SKIP",
                    raw_insts,
                );
                continue;
            }
            let (m, opt_ms) = mode.apply(&raw);
            let insts = total_insts(&m);
            let wire_kb = temen_encode::encode_module(&m).len() as f64 / 1024.0;
            let bc_ms = bc_compile_ms(&m);
            let jit_ms = jit_compile_ms(&m);
            let cold_ms = opt_ms + jit_ms;
            let pct = 100.0 * (insts as f64 - raw_insts as f64) / raw_insts.max(1) as f64;
            println!(
                "{:<13} {:<12} | {:>8.1} {:>7} ({:>+4.0}%) {:>7.0} | {:>7.1} {:>8.1} {:>9.1}",
                name,
                mode.label(),
                opt_ms,
                insts,
                pct,
                wire_kb,
                bc_ms,
                jit_ms,
                cold_ms
            );
        }
        println!();
    }
}

/// Unoptimized frontend-style loop: invariant arithmetic + redundant same-address load + dead
/// branch + small helper call.
const UNOPT_LOOP_IR: &str = r#"
memory 16
export 0 func "run" 0

func (i64) -> (i64) {
block 0 (vn: i64) {
  vbase = i64.const 16384
  vc1 = i64.const 7
  i64.store vbase vc1
  v0 = i64.const 0
  br 1 (vn, v0, v0, vbase)
}
block 1 (vn: i64, vi: i64, vacc: i64, vbase: i64) {
  vdone = i64.ge_s vi vn
  br_if vdone 5 (vacc) 2 (vn, vi, vacc, vbase)
}
block 2 (vn: i64, vi: i64, vacc: i64, vbase: i64) {
  ; Redundant invariant arithmetic + redundant load + dead constant branch + helper call
  vk1 = i64.const 13
  vk2 = i64.const 29
  vinv1 = i64.mul vk1 vk2
  vinv2 = i64.add vinv1 vk1
  vflag = i64.eq vk1 vk2
  br_if vflag 3 (vn, vi, vacc, vbase) 4 (vn, vi, vacc, vbase, vinv2)
}
block 3 (vn: i64, vi: i64, vacc: i64, vbase: i64) {
  vdead = i64.const 999
  br 1 (vn, vi, vdead, vbase)
}
block 4 (vn: i64, vi: i64, vacc: i64, vbase: i64, vinv: i64) {
  vm1 = i64.load vbase
  vm2 = i64.load vbase
  vsum = i64.add vm1 vm2
  vstep = call 1 (vi, vsum, vinv)
  vacc1 = i64.add vacc vstep
  vone = i64.const 1
  vi1 = i64.add vi vone
  br 1 (vn, vi1, vacc1, vbase)
}
block 5 (vacc: i64) {
  return vacc
}
}

func (i64, i64, i64) -> (i64) {
block 0 (va: i64, vb: i64, vc: i64) {
  v1 = i64.add va vb
  v2 = i64.xor v1 vc
  return v2
}
}
"#;

/// Small multi-block tagged-i32 arithmetic helper (~16 insts, 4 blocks — fits inside
/// `InlineLimits::OPTIMIZER.max_callee = 24`). Represents a compact dynamic-language fast-path
/// helper (`a` and `b` carry tag bit 0 = 1 for fixnums).
const JACL_ADD_SMALL_IR: &str = r#"
export 0 func "run" 0

func (i64) -> (i64) {
block 0 (vn: i64) {
  v0 = i64.const 0
  ; tagged 0 = 1, tagged 1 = 3
  vacc = i64.const 1
  vinc = i64.const 3
  br 1 (vn, v0, vacc, vinc)
}
block 1 (vn: i64, vi: i64, vacc: i64, vinc: i64) {
  vdone = i64.ge_s vi vn
  br_if vdone 3 (vacc) 2 (vn, vi, vacc, vinc)
}
block 2 (vn: i64, vi: i64, vacc: i64, vinc: i64) {
  vacc1 = call 1 (vacc, vinc)
  vone = i64.const 1
  vi1 = i64.add vi vone
  br 1 (vn, vi1, vacc1, vinc)
}
block 3 (vacc: i64) {
  return vacc
}
}

; Multi-block tagged fixnum add (~17 insts, 4 blocks <= OPTIMIZER.max_callee=24)
func (i64, i64) -> (i64) {
block 0 (va: i64, vb: i64) {
  vboth = i64.and va vb
  vmask = i64.const 1
  vistag = i64.and vboth vmask
  vcond = i32.wrap_i64 vistag
  br_if vcond 1 (va, vb) 3 (va, vb)
}
block 1 (va: i64, vb: i64) {
  vone = i64.const 1
  vua = i64.shr_s va vone
  vub = i64.shr_s vb vone
  vs = i64.add vua vub
  vhi = i64.const 2147483647
  vov = i64.gt_s vs vhi
  br_if vov 3 (va, vb) 2 (vs)
}
block 2 (vs: i64) {
  vone = i64.const 1
  vsh = i64.shl vs vone
  vtag = i64.or vsh vone
  return vtag
}
block 3 (va: i64, vb: i64) {
  vr = call 2 (va, vb)
  return vr
}
}

; Cold fallback (overflow / non-fixnum)
func (i64, i64) -> (i64) {
block 0 (va: i64, vb: i64) {
  vr = i64.add va vb
  return vr
}
}
"#;

/// Realistic multi-block tagged-value arithmetic helper (~39 insts, 7 blocks — exceeds
/// `InlineLimits::OPTIMIZER.max_callee = 24`, fits `LINKED_SPEED_MAX_CALLEE = 96`):
/// error-tag sentinel check, both-fixnum tag check, signed 32-bit range check (both high and low
/// bounds), float-tag dispatch arm, and cold slow-path fallback — modeling `jacl_add` (#1391).
const JACL_ADD_FULL_IR: &str = r#"
export 0 func "run" 0

func (i64) -> (i64) {
block 0 (vn: i64) {
  v0 = i64.const 0
  vacc = i64.const 1
  vinc = i64.const 3
  br 1 (vn, v0, vacc, vinc)
}
block 1 (vn: i64, vi: i64, vacc: i64, vinc: i64) {
  vdone = i64.ge_s vi vn
  br_if vdone 3 (vacc) 2 (vn, vi, vacc, vinc)
}
block 2 (vn: i64, vi: i64, vacc: i64, vinc: i64) {
  vacc1 = call 1 (vacc, vinc)
  vone = i64.const 1
  vi1 = i64.add vi vone
  br 1 (vn, vi1, vacc1, vinc)
}
block 3 (vacc: i64) {
  return vacc
}
}

; Realistic jacl_add shape (~39 insts, 7 blocks: > 24 OPTIMIZER limit, <= 96 LINKED_SPEED limit)
func (i64, i64) -> (i64) {
block 0 (va: i64, vb: i64) {
  ; Error sentinel check (tag bits == 0b110)
  vtagm = i64.const 7
  vta = i64.and va vtagm
  verr = i64.const 6
  visa_err = i64.eq vta verr
  br_if visa_err 5 (va) 1 (va, vb)
}
block 1 (va: i64, vb: i64) {
  vtagm = i64.const 7
  vtb = i64.and vb vtagm
  verr = i64.const 6
  visb_err = i64.eq vtb verr
  br_if visb_err 5 (vb) 2 (va, vb)
}
block 2 (va: i64, vb: i64) {
  ; Fast path: both tagged fixnums (bit 0 == 1)
  vboth = i64.and va vb
  vmask = i64.const 1
  vistag = i64.and vboth vmask
  vcond = i32.wrap_i64 vistag
  br_if vcond 3 (va, vb) 6 (va, vb)
}
block 3 (va: i64, vb: i64) {
  vone = i64.const 1
  vua = i64.shr_s va vone
  vub = i64.shr_s vb vone
  vs = i64.add vua vub
  ; Signed 32-bit overflow check (both upper and lower bounds)
  vhi = i64.const 2147483647
  vlo = i64.const -2147483648
  vov_hi = i64.gt_s vs vhi
  vov_lo = i64.lt_s vs vlo
  vov = i32.or vov_hi vov_lo
  br_if vov 6 (va, vb) 4 (vs)
}
block 4 (vs: i64) {
  vone = i64.const 1
  vsh = i64.shl vs vone
  vtag = i64.or vsh vone
  return vtag
}
block 5 (ve: i64) {
  return ve
}
block 6 (va: i64, vb: i64) {
  vr = call 2 (va, vb)
  return vr
}
}

; Cold fallback (overflow promotion / float coercion)
func (i64, i64) -> (i64) {
block 0 (va: i64, vb: i64) {
  vr = i64.add va vb
  return vr
}
}
"#;

fn bench_jit_ns(m: &Module, entry: u32, extra_arg: Option<i64>, small: i64, large: i64) -> (f64, i64) {
    let mut cm = temen_jit::compile(m, entry).expect("jit compile");
    let mut run_one = |n: i64| -> i64 {
        let args_buf: Vec<i64> = match extra_arg {
            Some(sp) => vec![sp, n],
            None => vec![n],
        };
        match cm.run(&args_buf, None, None).expect("jit run") {
            (temen_jit::JitOutcome::Returned(v), _) => v[0],
            (other, _) => panic!("unexpected jit outcome: {other:?}"),
        }
    };
    let chk = run_one(small);
    let mut best = f64::MAX;
    for _ in 0..7 {
        let t0 = Instant::now();
        let _ = std::hint::black_box(run_one(small));
        let t1 = Instant::now();
        let _ = std::hint::black_box(run_one(large));
        let t2 = Instant::now();
        let ns = ((t2 - t1).as_nanos() as f64 - (t1 - t0).as_nanos() as f64)
            / (large - small) as f64;
        if ns > 0.0 && ns < best {
            best = ns;
        }
    }
    (best, chk)
}

fn bench_bc_ns(m: &Module, entry: u32, extra_arg: Option<i64>, small: i64, large: i64) -> (f64, i64) {
    let compiled = temen_runtime::compile_bytecode(m).expect("bc compile");
    let run_one = |n: i64| -> i64 {
        let args_buf: Vec<i64> = match extra_arg {
            Some(sp) => vec![sp, n],
            None => vec![n],
        };
        let cfg = temen_runtime::RunConfig {
            limits: temen_kernel::Limits {
                fuel: u64::MAX / 4,
                ..temen_kernel::Limits::default()
            },
            ..temen_runtime::RunConfig::default()
        };
        let out = temen_runtime::run(compiled.clone(), entry, &args_buf, cfg);
        temen_runtime::exit_values(&out.exit).expect("bc returned")[0]
    };
    let chk = run_one(small);
    let mut best = f64::MAX;
    for _ in 0..5 {
        let t0 = Instant::now();
        let _ = std::hint::black_box(run_one(small));
        let t1 = Instant::now();
        let _ = std::hint::black_box(run_one(large));
        let t2 = Instant::now();
        let ns = ((t2 - t1).as_nanos() as f64 - (t1 - t0).as_nanos() as f64)
            / (large - small) as f64;
        if ns > 0.0 && ns < best {
            best = ns;
        }
    }
    (best, chk)
}

fn build_parse_llvm(root: &Path) -> Option<(Module, u32, i64)> {
    let pre = std::fs::read_to_string(root.join("bench/rustbench/prelude.rs")).ok()?;
    let wl = std::fs::read_to_string(root.join("bench/rustbench/workloads/parse.rs")).ok()?;
    let tmp = std::env::temp_dir().join(format!("opt_cost_parse_{}", std::process::id()));
    let _ = std::fs::create_dir_all(&tmp);
    let rs = tmp.join("parse.rs");
    let ll = tmp.join("parse.ll");
    std::fs::write(&rs, format!("{pre}\n{wl}")).ok()?;
    let mut cmd = std::process::Command::new("rustc");
    if let Ok(tc) = std::env::var("TEMEN_RUSTBENCH_RUSTC") {
        cmd.arg(tc);
    }
    let ok = cmd
        .args([
            "--edition",
            "2021",
            "-O",
            "-Cpanic=abort",
            "--emit=llvm-ir",
            "--crate-type=cdylib",
            "--target=x86_64-unknown-linux-gnu",
        ])
        .arg(&rs)
        .arg("-o")
        .arg(&ll)
        .status()
        .map(|s| s.success())
        .unwrap_or(false);
    if !ok {
        return None;
    }
    let t = temen_llvm::translate_ll_path(&ll).ok()?;
    let entry = t.exports.iter().find(|(n, _)| n == "run")?.1;
    let _ = std::fs::remove_dir_all(&tmp);
    Some((t.module, entry, t.entry_sp as i64))
}

struct Workload {
    name: &'static str,
    module: Module,
    entry_name: &'static str,
    extra_arg: Option<i64>,
    jit_small: i64,
    jit_large: i64,
    bc_small: i64,
    bc_large: i64,
}

fn bench_workloads(root: &Path) {
    let mut workloads = Vec::new();
    if let Some((m, _entry, sp)) = build_parse_llvm(root) {
        workloads.push(Workload {
            name: "parse_llvm",
            module: m,
            entry_name: "run",
            extra_arg: Some(sp),
            jit_small: 500,
            jit_large: 200_000,
            bc_small: 50,
            bc_large: 2_000,
        });
    }
    for (name, src, jit_large, bc_large) in [
        ("unopt_loop", UNOPT_LOOP_IR, 20_000_000i64, 500_000i64),
        ("jacl_add_small", JACL_ADD_SMALL_IR, 20_000_000i64, 500_000i64),
        ("jacl_add_full", JACL_ADD_FULL_IR, 20_000_000i64, 500_000i64),
    ] {
        let m = temen_text::parse_module(src).expect("parse workload");
        temen_verify::verify_module(&m).expect("verify workload");
        workloads.push(Workload {
            name,
            module: m,
            entry_name: "run",
            extra_arg: None,
            jit_small: 10_000,
            jit_large,
            bc_small: 1_000,
            bc_large,
        });
    }

    println!("=== Part 2: End-to-end runtime & time-to-amortize (Cranelift JIT + Bytecode) ===");
    println!(
        "{:<14} {:<12} | {:>6} {:>6} {:>5} | {:>9} {:>7} {:>18} | {:>9} {:>7} {:>18}",
        "workload",
        "mode",
        "opt_ms",
        "jit_ms",
        "insts",
        "jit(ns)",
        "speedup",
        "jit_amortize",
        "bc(ns)",
        "speedup",
        "bc_amortize"
    );
    println!("{}", "-".repeat(126));

    for w in &workloads {
        let raw_entry = w.module.resolve_export(w.entry_name).expect("raw export");
        let raw_jit_ms = jit_compile_ms(&w.module);
        let raw_bc_ms = bc_compile_ms(&w.module);
        let (raw_jit_ns, want_jit) =
            bench_jit_ns(&w.module, raw_entry, w.extra_arg, w.jit_small, w.jit_large);
        let (raw_bc_ns, want_bc) =
            bench_bc_ns(&w.module, raw_entry, w.extra_arg, w.bc_small, w.bc_large);

        for mode in OptMode::WORKLOAD_MODES {
            let (m, opt_ms) = mode.apply(&w.module);
            let entry = m.resolve_export(w.entry_name).expect("opt export");
            let j_ms = if matches!(mode, OptMode::Raw) {
                raw_jit_ms
            } else {
                jit_compile_ms(&m)
            };
            let b_ms = if matches!(mode, OptMode::Raw) {
                raw_bc_ms
            } else {
                bc_compile_ms(&m)
            };
            let (j_ns, got_jit) = if matches!(mode, OptMode::Raw) {
                (raw_jit_ns, want_jit)
            } else {
                bench_jit_ns(&m, entry, w.extra_arg, w.jit_small, w.jit_large)
            };
            let (b_ns, got_bc) = if matches!(mode, OptMode::Raw) {
                (raw_bc_ns, want_bc)
            } else {
                bench_bc_ns(&m, entry, w.extra_arg, w.bc_small, w.bc_large)
            };
            assert_eq!(got_jit, want_jit, "{} {} jit mismatch", w.name, mode.label());
            assert_eq!(got_bc, want_bc, "{} {} bc mismatch", w.name, mode.label());

            let j_sp = raw_jit_ns / j_ns;
            let b_sp = raw_bc_ns / b_ns;
            let j_amort = if matches!(mode, OptMode::Raw) {
                "-".to_string()
            } else {
                fmt_amort(opt_ms + j_ms - raw_jit_ms, raw_jit_ns, j_ns)
            };
            let b_amort = if matches!(mode, OptMode::Raw) {
                "-".to_string()
            } else {
                fmt_amort(opt_ms + b_ms - raw_bc_ms, raw_bc_ns, b_ns)
            };
            println!(
                "{:<14} {:<12} | {:>6.2} {:>6.2} {:>5} | {:>9.2} {:>6.2}x {:>18} | {:>9.2} {:>6.2}x {:>18}",
                w.name,
                mode.label(),
                opt_ms,
                j_ms,
                total_insts(&m),
                j_ns,
                j_sp,
                j_amort,
                b_ns,
                b_sp,
                b_amort,
            );
        }
        println!();
    }
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let include_huge = args.iter().any(|a| a == "--all");
    let workloads_only = args.iter().any(|a| a == "--workloads");
    let assets_only = args.iter().any(|a| a == "--assets");
    let root = repo_root();
    // Warm up Cranelift ISA cache before timing.
    let warm = temen_text::parse_module(
        "func () -> (i64) { block 0 () { v0 = i64.const 0\n return v0 } }",
    )
    .expect("warm");
    temen_verify::verify_module(&warm).expect("warm verify");
    let _ = jit_compile_ms(&warm);

    if !workloads_only {
        bench_assets(&root, include_huge);
    }
    if !assets_only {
        bench_workloads(&root);
    }
}
