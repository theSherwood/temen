//! Native twin of `browser/web/main.js`'s `x2` + `inst*` multi-Worker corpus suite (#3191).
//!
//! Runs the exact `.temenc` binaries emitted by `gencorpus` through `temen_runtime::ParallelRun`
//! with a custom `ParallelPlatform` (`spawn` + `now_ns`) so regressions in parallel threads,
//! fibers, timed waits (`fiber_park_timed_wait` / `fiber_park_poll_loop`), deadlocks, §14
//! detached/nested/paged/threaded children, §22 guest-JIT (`jit_install`, `jit_invoke`, `jit_rt`,
//! `jit_b2`), and on-ramp I/O are caught locally in seconds rather than waiting on Playwright CI.

use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock};
use std::time::Instant;

use temen_kernel::{ContextExit, Limits, Trap};
use temen_runtime::{
    compile_bytecode, GrantKind, InitialGrant, JitDurableMode, JitGrantConfig, ParallelPlatform,
    ParallelRun, ParallelStep, ParallelTier, ProgramEmit, RunConfig, RunDoor, RunOutput,
    StdPowerbox, TierUpConfig, STD_HANDLE_EXIT, STD_HANDLE_STDERR, STD_HANDLE_STDIN,
    STD_HANDLE_STDOUT,
};

const DEFAULT_FUEL: u64 = 1 << 40;
const PAR_JIT_TABLE_LOG2: u8 = 4;

const JIT_SERVICE: &str = r#"memory 16
func (i32, i32) -> (i32) {
block 0 (v0: i32, v1: i32) {
  v2 = i32.mul v0 v1
  v3 = i32.const 100
  v4 = i32.add v2 v3
  return v4
  }
}
"#;

const JIT_SERVICE_FLOAT: &str = r#"memory 16
func (f64, f64) -> (f64) {
block 0 (v0: f64, v1: f64) {
  v2 = f64.mul v0 v1
  v3 = f64.const 100.0
  v4 = f64.add v2 v3
  return v4
  }
}
"#;

fn corpus_dir() -> &'static Path {
    static DIR: OnceLock<PathBuf> = OnceLock::new();
    DIR.get_or_init(|| {
        let dir = std::env::temp_dir().join(format!("temen_x2_corpus_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("mkdir temp corpus dir");
        let status = Command::new(env!("CARGO_BIN_EXE_gencorpus"))
            .current_dir(&dir)
            .status()
            .expect("run gencorpus");
        assert!(status.success(), "gencorpus failed: {status}");
        dir.join("corpus")
    })
}

fn load_module(name: &str) -> temen_ir::Module {
    let bytes = load_bytes(name);
    temen_encode::decode_module(&bytes).unwrap_or_else(|e| panic!("decode {name}: {e:?}"))
}

fn load_bytes(name: &str) -> Vec<u8> {
    let path = corpus_dir().join(format!("{name}.temenc"));
    std::fs::read(&path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()))
}

fn x2_platform() -> ParallelPlatform {
    fn clock_ns() -> u64 {
        static ORIGIN: OnceLock<Instant> = OnceLock::new();
        let origin = ORIGIN.get_or_init(Instant::now);
        origin.elapsed().as_nanos().min(u64::MAX as u128) as u64
    }
    ParallelPlatform {
        spawn: |start, _window| {
            std::thread::Builder::new()
                .spawn(start)
                .map(|_| ())
                .map_err(|_| ())
        },
        now_ns: clock_ns,
    }
}

fn base_cfg() -> RunConfig {
    RunConfig {
        limits: Limits {
            fuel: DEFAULT_FUEL,
            mem: temen_browser::DEFAULT_MEM_GRANT,
            ..Limits::default()
        },
        reserved_size_log2: Some(temen_ir::default_reserved_log2()),
        parallel_platform: Some(x2_platform()),
        run_door: Some(Arc::new(RunDoor::new())),
        workers: Some(4),
        ..RunConfig::default()
    }
}

fn run_parallel(m: &temen_ir::Module, args: &[i64], cfg: RunConfig) -> RunOutput {
    let eng = compile_bytecode(m).expect("compile_bytecode");
    let mut run = ParallelRun::new(eng, 0, args, cfg, false).expect("ParallelRun::new");
    match run.step() {
        ParallelStep::Done(out) => *out,
        _ => panic!("inline ParallelRun must finish in one step"),
    }
}

fn onramp_cfg(m: &temen_ir::Module) -> (RunConfig, Arc<StdPowerbox>) {
    let pb = StdPowerbox::new(Vec::new());
    let mut cfg = base_cfg();
    cfg.caps = Arc::clone(&pb) as Arc<dyn temen_runtime::CapHandler>;
    cfg.initial_grants = vec![
        InitialGrant {
            name: "stdout".to_string(),
            kind: GrantKind::Host {
                type_id: temen_ir::cap_id::STREAM,
                inner_handle: STD_HANDLE_STDOUT,
            },
        },
        InitialGrant {
            name: "stdin".to_string(),
            kind: GrantKind::Host {
                type_id: temen_ir::cap_id::STREAM,
                inner_handle: STD_HANDLE_STDIN,
            },
        },
        InitialGrant {
            name: "exit".to_string(),
            kind: GrantKind::Host {
                type_id: temen_ir::cap_id::EXIT,
                inner_handle: STD_HANDLE_EXIT,
            },
        },
        InitialGrant {
            name: "memory".to_string(),
            kind: GrantKind::AddressSpace {
                base: 0,
                size: u64::MAX,
            },
        },
        InitialGrant {
            name: "addrspace".to_string(),
            kind: GrantKind::AddressSpace {
                base: 0,
                size: u64::MAX,
            },
        },
    ];
    if m.imports.iter().any(|im| im.name == "stderr") {
        cfg.initial_grants.push(InitialGrant {
            name: "stderr".to_string(),
            kind: GrantKind::Host {
                type_id: temen_ir::cap_id::STREAM,
                inner_handle: STD_HANDLE_STDERR,
            },
        });
    }
    pb.attach_domain_control(&mut cfg);
    (cfg, pb)
}

fn inst_cfg(
    root: &temen_ir::Module,
    unit: Option<&temen_ir::Module>,
    minter_quota: u64,
    outline: bool,
) -> (RunConfig, Vec<i64>) {
    let mut cfg = base_cfg();
    let mut args = Vec::new();
    let inst = temen_ir::handles::pack(0, 1);
    cfg.initial_grants.push(InitialGrant {
        name: "instantiator".to_string(),
        kind: GrantKind::Instantiator,
    });
    args.push(i64::from(inst));
    if let Some(u) = unit {
        let mut u = u.clone();
        if outline {
            temen_wasm_jit::outline_cap_calls(&mut u);
        }
        let h = temen_ir::handles::pack(cfg.initial_grants.len() as u32, 1);
        cfg.initial_grants.push(InitialGrant {
            name: "module".to_string(),
            kind: GrantKind::Module(compile_bytecode(&u).expect("compile unit")),
        });
        args.push(i64::from(h));
    }
    if minter_quota > 0 {
        let h = temen_ir::handles::pack(cfg.initial_grants.len() as u32, 1);
        cfg.initial_grants.push(InitialGrant {
            name: "budget".to_string(),
            kind: GrantKind::BudgetLimits(Limits {
                mem: minter_quota,
                ..Limits::default()
            }),
        });
        args.push(i64::from(h));
    }
    if let Some(Ok(child_mod)) = temen_ir::child_image(root) {
        if let Ok(child_eng) = compile_bytecode(&child_mod) {
            cfg.initial_grants.push(InitialGrant {
                name: "child".to_string(),
                kind: GrantKind::Module(child_eng),
            });
        }
    }
    (cfg, args)
}

fn jit_service_cfg(service_src: &str, codegen: bool) -> (RunConfig, Vec<i64>) {
    let service_m = temen_text::parse_module(service_src).expect("parse service");
    let service = temen_encode::encode_module(&service_m);
    let empty_symtab = temen_encode::encode_symbol_table(&temen_ir::SymbolTable::default());
    temen_runtime::validate_and_link_unit(
        &service,
        Some(16),
        &empty_symtab,
        false,
        JitDurableMode::Strict,
        &[],
    )
    .expect("validate service");
    let mut cfg = base_cfg();
    cfg.initial_grants = vec![
        InitialGrant {
            name: "jit".to_string(),
            kind: GrantKind::Jit(JitGrantConfig::new(PAR_JIT_TABLE_LOG2)),
        },
        InitialGrant {
            name: "code".to_string(),
            kind: GrantKind::JitCode {
                jit_name: "jit".to_string(),
                blob: service,
                symtab: None,
            },
        },
    ];
    cfg.jit_table_log2 = PAR_JIT_TABLE_LOG2;
    if codegen {
        cfg.jit_wasm_emitter = Some(Arc::new(
            |m0: &temen_ir::Module, ref_slots: Option<&[u32]>| {
                temen_wasm_jit::compile_module_b2_with_ref_slots(
                    m0,
                    true,
                    PAR_JIT_TABLE_LOG2 as u32,
                    ref_slots,
                )
                .ok()
                .map(Arc::from)
            },
        ));
    }
    (
        cfg,
        vec![
            i64::from(temen_ir::handles::pack(0, 1)),
            i64::from(temen_ir::handles::pack(1, 1)),
        ],
    )
}

#[test]
fn x2_corpus_threads_io_onramp_fibers_deadlock_and_live_caller() {
    // 1. threads -> 4000
    let out = run_parallel(&load_module("threads"), &[], base_cfg());
    assert_eq!(out.exit, ContextExit::Returned(vec![4000]), "threads");

    // 2. threads_jit_install -> 1136
    let (cfg, args) = jit_service_cfg(JIT_SERVICE, false);
    let out = run_parallel(&load_module("threads_jit_install"), &args, cfg);
    assert_eq!(
        out.exit,
        ContextExit::Returned(vec![1136]),
        "threads_jit_install"
    );

    // 3. threads_io -> 8, stdout = "tick\n" * 8
    {
        let pb = StdPowerbox::new(Vec::new());
        let mut cfg = base_cfg();
        cfg.caps = Arc::clone(&pb) as Arc<dyn temen_runtime::CapHandler>;
        cfg.initial_grants = vec![InitialGrant {
            name: "stdout".to_string(),
            kind: GrantKind::Host {
                type_id: temen_ir::cap_id::STREAM,
                inner_handle: STD_HANDLE_STDOUT,
            },
        }];
        pb.attach_domain_control(&mut cfg);
        let h_out = i64::from(temen_ir::handles::pack(0, 1));
        let out = run_parallel(&load_module("threads_io"), &[h_out], cfg);
        assert_eq!(out.exit, ContextExit::Returned(vec![8]), "threads_io");
        assert_eq!(
            String::from_utf8(pb.stdout()).unwrap(),
            "tick\n".repeat(8),
            "threads_io stdout"
        );
    }

    // 4. threads_onramp -> exit 7, letters "abcd", total 8060
    {
        let m = load_module("threads_onramp");
        let (cfg, pb) = onramp_cfg(&m);
        let out = run_parallel(&m, &[], cfg);
        assert_eq!(out.exit, ContextExit::Exited(7), "threads_onramp exit");
        let ob = pb.stdout();
        assert_eq!(ob.len(), 12, "threads_onramp stdout len");
        let mut letters: Vec<u8> = ob[..4].to_vec();
        letters.sort();
        assert_eq!(&letters, b"abcd", "threads_onramp letters");
        let total = i64::from_le_bytes(ob[4..12].try_into().unwrap());
        assert_eq!(total, 8060, "threads_onramp total");
    }

    // 5. threads_fibers -> 13
    let out = run_parallel(&load_module("threads_fibers"), &[], base_cfg());
    assert_eq!(out.exit, ContextExit::Returned(vec![13]), "threads_fibers");

    // 6. threads_child_trap -> DivByZero
    let out = run_parallel(&load_module("threads_child_trap"), &[], base_cfg());
    assert_eq!(
        out.exit,
        ContextExit::Trapped(Trap::DivByZero),
        "threads_child_trap"
    );

    // 7-11. All 5 M:N fiber park fixtures (exercising ParallelPlatform::now_ns deadlines!)
    for (name, want) in [
        ("fiber_park_futex", 331100i64),
        ("fiber_park_then_migrate", 3110),
        ("fiber_park_not_equal", 30101),
        ("fiber_park_timed_wait", 30102),
        ("fiber_park_poll_loop", 2),
    ] {
        let out = run_parallel(&load_module(name), &[], base_cfg());
        assert_eq!(out.exit, ContextExit::Returned(vec![want]), "{name}");
    }

    // 12. join_a_forever_waiter -> ThreadFault deadlock
    let out = run_parallel(&load_module("join_a_forever_waiter"), &[], base_cfg());
    assert_eq!(
        out.exit,
        ContextExit::Trapped(Trap::ThreadFault),
        "join_a_forever_waiter"
    );

    // 13. live_caller + live_caller_child -> 142
    {
        let root = load_module("live_caller");
        let child = load_module("live_caller_child");
        let (cfg, args) = inst_cfg(&root, Some(&child), 1 << 20, false);
        let out = run_parallel(&root, &args, cfg);
        assert_eq!(out.exit, ContextExit::Returned(vec![142]), "live_caller");
    }

    // 14. threads_paged & threads_paged_trap (interpreted)
    {
        let m = load_module("threads_paged");
        let (cfg, _pb) = onramp_cfg(&m);
        let out = run_parallel(&m, &[], cfg);
        assert_eq!(out.exit, ContextExit::Returned(vec![35]), "threads_paged");

        let m_trap = load_module("threads_paged_trap");
        let (cfg_trap, _pb) = onramp_cfg(&m_trap);
        let out_trap = run_parallel(&m_trap, &[], cfg_trap);
        assert_eq!(
            out_trap.exit,
            ContextExit::Trapped(Trap::MemoryFault),
            "threads_paged_trap"
        );
        assert_eq!(out_trap.fault_addr, Some(65536), "threads_paged_trap addr");
    }
}

#[test]
fn x2_corpus_jit_invoke_rt_b2_and_inst_suites() {
    // §22 host-compiled i32 & f64 invoke
    {
        let (cfg, args) = jit_service_cfg(JIT_SERVICE, false);
        let out = run_parallel(&load_module("threads_jit_invoke"), &args, cfg);
        assert_eq!(
            out.exit,
            ContextExit::Returned(vec![1136]),
            "threads_jit_invoke i32"
        );

        let (cfg, args) = jit_service_cfg(JIT_SERVICE_FLOAT, false);
        let out = run_parallel(&load_module("threads_jit_invoke_f64"), &args, cfg);
        assert_eq!(
            out.exit,
            ContextExit::Returned(vec![1136]),
            "threads_jit_invoke f64"
        );
    }

    // §22 jit_rt & jit_b2 (staged via init_mem at 0x6000 / 0x7000, matching par.js!)
    {
        let rt_unit = load_bytes("jit_rt_unit");
        let b2_unit = load_bytes("jit_b2_unit");
        let mut seed_rt = vec![0u8; 0x6000 + rt_unit.len()];
        seed_rt[0x6000..0x6000 + rt_unit.len()].copy_from_slice(&rt_unit);

        let mut cfg = base_cfg();
        cfg.initial_grants = vec![InitialGrant {
            name: "jit".to_string(),
            kind: GrantKind::Jit(JitGrantConfig::new(PAR_JIT_TABLE_LOG2)),
        }];
        cfg.jit_table_log2 = PAR_JIT_TABLE_LOG2;
        cfg.init_mem = Some(seed_rt.clone());
        let jit = i64::from(temen_ir::handles::pack(0, 1));
        let out = run_parallel(&load_module("jit_rt"), &[jit], cfg);
        assert_eq!(out.exit, ContextExit::Returned(vec![56]), "jit_rt");

        let mut seed_b2 = vec![0u8; 0x7000 + b2_unit.len()];
        seed_b2[0x6000..0x6000 + rt_unit.len()].copy_from_slice(&rt_unit);
        seed_b2[0x7000..0x7000 + b2_unit.len()].copy_from_slice(&b2_unit);
        let mut cfg = base_cfg();
        cfg.initial_grants = vec![InitialGrant {
            name: "jit".to_string(),
            kind: GrantKind::Jit(JitGrantConfig::new(PAR_JIT_TABLE_LOG2)),
        }];
        cfg.jit_table_log2 = PAR_JIT_TABLE_LOG2;
        cfg.init_mem = Some(seed_b2);
        let out = run_parallel(&load_module("jit_b2"), &[jit], cfg);
        assert_eq!(out.exit, ContextExit::Returned(vec![56]), "jit_b2");
    }

    // §14 instcodegen / instnested / instpaged / instthreads (interpreted)
    {
        let det = load_module("threads_inst_detached");
        let unit = load_module("threads_inst_unit");
        let (cfg, args) = inst_cfg(&det, Some(&unit), 8 * 65536, false);
        let out = run_parallel(&det, &args, cfg);
        assert_eq!(out.exit, ContextExit::Returned(vec![600]), "inst_detached");

        let det_one = load_module("threads_inst_detached_one");
        let grow = load_module("threads_inst_unit_grow");
        let (cfg, args) = inst_cfg(&det_one, Some(&grow), 4 * 65536, false);
        let out = run_parallel(&det_one, &args, cfg);
        assert_eq!(
            out.exit,
            ContextExit::Returned(vec![4242]),
            "inst_unit_grow"
        );

        let nested = load_module("threads_inst_nested");
        let nested_unit = load_module("threads_inst_nested_detached_unit");
        let (cfg, args) = inst_cfg(&nested, Some(&nested_unit), 16 * 65536, false);
        let out = run_parallel(&nested, &args, cfg);
        assert_eq!(out.exit, ContextExit::Returned(vec![672]), "inst_nested");

        let paged_unit = load_module("threads_inst_paged_unit");
        let (cfg, args) = inst_cfg(&det, Some(&paged_unit), 8 * 65536, false);
        let out = run_parallel(&det, &args, cfg);
        assert_eq!(out.exit, ContextExit::Returned(vec![60072]), "inst_paged");

        let paged_trap = load_module("threads_inst_paged_trap_unit");
        let (cfg, args) = inst_cfg(&det, Some(&paged_trap), 8 * 65536, false);
        let out = run_parallel(&det, &args, cfg);
        assert!(
            matches!(out.exit, ContextExit::Trapped(_)),
            "inst_paged_trap should trap, got {:?}",
            out.exit
        );

        let threads_unit = load_module("threads_inst_threads_unit");
        let (cfg, args) = inst_cfg(&det, Some(&threads_unit), 8 * 65536, false);
        let out = run_parallel(&det, &args, cfg);
        assert_eq!(out.exit, ContextExit::Returned(vec![568]), "inst_threads");
    }
}

#[test]
fn x2_corpus_fork_join_in_a_call_propagates_tierup_from_bounce() {
    // Pins the exact bug where `fork_join_in_a_call` spawns 4 threads from inside a bounce of
    // emitted `func 1`: all 5 regions (1 spawner + 4 spawned entries) must invoke `ParallelTier::run`.
    let m = load_module("fork_join_in_a_call");
    let hits = Arc::new(AtomicUsize::new(0));
    let hits_cb = Arc::clone(&hits);
    let tier = ParallelTier {
        config: TierUpConfig {
            root_fallback: None,
            root: ProgramEmit {
                eligible: Arc::from([false, true, true]),
                page_checked: false,
                hot: temen_runtime::Hotness {
                    per_call: 0,
                    window: 0,
                },
            },
            leaf: None,
            modules: None,
        },
        spill_words: 0,
        run: Arc::new(move |call| {
            hits_cb.fetch_add(1, Ordering::Relaxed);
            match call.target {
                temen_runtime::EmittedTarget::Region { module: 0, func } => {
                    let mut io = [0i64; 8];
                    io[..call.argv.len()].copy_from_slice(call.argv);
                    // Bounce straight back to the same function on the interpreter (simulating
                    // emitted code bouncing out for thread.spawn / atomic.wait / thread.join).
                    let n = call.bounce(func, &mut io, 0)?;
                    call.results = io[..n].to_vec();
                    Ok(())
                }
                _ => Err(Trap::Malformed),
            }
        }),
    };
    let mut cfg = base_cfg();
    let page = temen_mem::host_page_size();
    cfg.external_region = Some(Arc::new(
        temen_mem::Region::owned_zeroed(1 << 16, page).expect("flat region"),
    ));
    cfg.parallel_tier = Some(tier);
    let out = run_parallel(&m, &[], cfg);
    assert_eq!(out.exit, ContextExit::Returned(vec![1001500]));
    assert_eq!(
        hits.load(Ordering::Relaxed),
        5,
        "spawner + 4 spawned threads must all enter ParallelTier::run"
    );
}

#[test]
fn x2_corpus_tierup_and_jit_codegen_emitted_counts() {
    let page = temen_mem::host_page_size();
    let make_child_tier = |hits: Arc<AtomicUsize>, want_paged: bool| -> ParallelTier {
        ParallelTier {
            config: TierUpConfig {
                root_fallback: None,
                root: ProgramEmit::default(),
                leaf: None,
                modules: Some(Arc::new(move |offer| {
                    let mut m = offer.image.clone();
                    temen_wasm_jit::outline_cap_calls(&mut m);
                    let eligible: Vec<bool> = vec![true; m.funcs.len()];
                    Some(ProgramEmit {
                        eligible: Arc::from(eligible),
                        page_checked: want_paged,
                        hot: temen_runtime::Hotness {
                            per_call: 0,
                            window: 0,
                        },
                    })
                })),
            },
            spill_words: 0,
            run: Arc::new(move |call| {
                hits.fetch_add(1, Ordering::Relaxed);
                if want_paged {
                    assert!(
                        call.pagestate().is_some(),
                        "paged child emit must expose pagestate table"
                    );
                }
                match call.target {
                    temen_runtime::EmittedTarget::Region { func, .. } => {
                        let mut io = [0i64; temen_wasm_jit::XCALL_MAX_SLOTS];
                        io[..call.argv.len()].copy_from_slice(call.argv);
                        let n = call.bounce(func, &mut io, 0)?;
                        call.results = io[..n].to_vec();
                        Ok(())
                    }
                    _ => Err(Trap::Malformed),
                }
            }),
        }
    };

    // 1. instcodegen: 8 detached children emit
    {
        let hits = Arc::new(AtomicUsize::new(0));
        let det = load_module("threads_inst_detached");
        let unit = load_module("threads_inst_unit");
        let (mut cfg, args) = inst_cfg(&det, Some(&unit), 8 * 65536, true);
        cfg.external_region = Some(Arc::new(
            temen_mem::Region::owned_zeroed(1 << 20, page).unwrap(),
        ));
        cfg.parallel_tier = Some(make_child_tier(Arc::clone(&hits), false));
        let out = run_parallel(&det, &args, cfg);
        assert_eq!(out.exit, ContextExit::Returned(vec![600]));
        assert_eq!(hits.load(Ordering::Relaxed), 8, "instcodegen tierups");
    }

    // 2. instnested: 8 children + 8 grandchildren = 16 emits
    {
        let hits = Arc::new(AtomicUsize::new(0));
        let nested = load_module("threads_inst_nested");
        let nested_unit = load_module("threads_inst_nested_detached_unit");
        let (mut cfg, args) = inst_cfg(&nested, Some(&nested_unit), 16 * 65536, true);
        cfg.external_region = Some(Arc::new(
            temen_mem::Region::owned_zeroed(1 << 20, page).unwrap(),
        ));
        cfg.parallel_tier = Some(make_child_tier(Arc::clone(&hits), false));
        let out = run_parallel(&nested, &args, cfg);
        assert_eq!(out.exit, ContextExit::Returned(vec![672]));
        assert_eq!(hits.load(Ordering::Relaxed), 16, "instnested tierups");
    }

    // 3. instpaged: 8 page-checked children emit
    {
        let hits = Arc::new(AtomicUsize::new(0));
        let det = load_module("threads_inst_detached");
        let paged_unit = load_module("threads_inst_paged_unit");
        let (mut cfg, args) = inst_cfg(&det, Some(&paged_unit), 8 * 65536, true);
        cfg.external_region = Some(Arc::new(
            temen_mem::Region::owned_zeroed(1 << 20, page).unwrap(),
        ));
        cfg.parallel_tier = Some(make_child_tier(Arc::clone(&hits), true));
        let out = run_parallel(&det, &args, cfg);
        assert_eq!(out.exit, ContextExit::Returned(vec![60072]));
        assert_eq!(hits.load(Ordering::Relaxed), 8, "instpaged tierups");
    }

    // 4. instthreads: 8 detached child entries AND their 8 spawned child threads all emit (#2443)
    {
        let hits = Arc::new(AtomicUsize::new(0));
        let det = load_module("threads_inst_detached");
        let threads_unit = load_module("threads_inst_threads_unit");
        let (mut cfg, args) = inst_cfg(&det, Some(&threads_unit), 8 * 65536, true);
        cfg.external_region = Some(Arc::new(
            temen_mem::Region::owned_zeroed(1 << 20, page).unwrap(),
        ));
        cfg.parallel_tier = Some(make_child_tier(Arc::clone(&hits), false));
        let out = run_parallel(&det, &args, cfg);
        assert_eq!(out.exit, ContextExit::Returned(vec![568]));
        assert_eq!(
            hits.load(Ordering::Relaxed),
            16,
            "instthreads must emit 8 child roots + 8 child threads (#2443)"
        );
    }

    // 5. §22 host-compiled unit codegen (i32 & f64) emits wasm and invokes EmittedTarget::Unit
    {
        let hits = Arc::new(AtomicUsize::new(0));
        let hits_cb = Arc::clone(&hits);
        let (mut cfg, args) = jit_service_cfg(JIT_SERVICE, true);
        cfg.external_region = Some(Arc::new(
            temen_mem::Region::owned_zeroed(1 << 16, page).unwrap(),
        ));
        cfg.parallel_tier = Some(ParallelTier {
            config: TierUpConfig::default(),
            spill_words: 0,
            run: Arc::new(move |call| {
                hits_cb.fetch_add(1, Ordering::Relaxed);
                match call.target {
                    temen_runtime::EmittedTarget::Unit {
                        wasm,
                        params,
                        results,
                        ..
                    } => {
                        assert!(!wasm.is_empty(), "emitted unit wasm must be non-empty");
                        assert_eq!(params, &[temen_ir::ValType::I32, temen_ir::ValType::I32]);
                        assert_eq!(results, &[temen_ir::ValType::I32]);
                        let a = call.argv[0] as i32;
                        let b = call.argv[1] as i32;
                        call.results = vec![i64::from(a.wrapping_mul(b).wrapping_add(100))];
                        Ok(())
                    }
                    _ => Err(Trap::Malformed),
                }
            }),
        });
        let out = run_parallel(&load_module("threads_jit_invoke"), &args, cfg);
        assert_eq!(out.exit, ContextExit::Returned(vec![1136]));
        assert_eq!(hits.load(Ordering::Relaxed), 8, "jit_invoke i32 unit calls");
    }

    {
        let hits = Arc::new(AtomicUsize::new(0));
        let hits_cb = Arc::clone(&hits);
        let (mut cfg, args) = jit_service_cfg(JIT_SERVICE_FLOAT, true);
        cfg.external_region = Some(Arc::new(
            temen_mem::Region::owned_zeroed(1 << 16, page).unwrap(),
        ));
        cfg.parallel_tier = Some(ParallelTier {
            config: TierUpConfig::default(),
            spill_words: 0,
            run: Arc::new(move |call| {
                hits_cb.fetch_add(1, Ordering::Relaxed);
                match call.target {
                    temen_runtime::EmittedTarget::Unit {
                        wasm,
                        params,
                        results,
                        ..
                    } => {
                        assert!(!wasm.is_empty(), "emitted f64 unit wasm must be non-empty");
                        assert_eq!(params, &[temen_ir::ValType::F64, temen_ir::ValType::F64]);
                        assert_eq!(results, &[temen_ir::ValType::F64]);
                        let a = f64::from_bits(call.argv[0] as u64);
                        let b = f64::from_bits(call.argv[1] as u64);
                        call.results = vec![(a * b + 100.0).to_bits() as i64];
                        Ok(())
                    }
                    _ => Err(Trap::Malformed),
                }
            }),
        });
        let out = run_parallel(&load_module("threads_jit_invoke_f64"), &args, cfg);
        assert_eq!(out.exit, ContextExit::Returned(vec![1136]));
        assert_eq!(hits.load(Ordering::Relaxed), 8, "jit_invoke f64 unit calls");
    }
}

/// #2527: `ParallelRun` must surface diagnostic refusal notes in `RunOutput::notes` (which
/// `temen_x2_run` publishes into the process-wide browser notes slot so the page can read them
/// via `temen_notes_len`/`temen_notes_ptr`).
#[test]
fn x2_parallel_run_captures_refusal_notes() {
    let child = temen_text::parse_module(
        r#"
memory 16
import 0 "missing_cap" () -> (i64)
func (i64) -> (i64) {
block 0 (v0: i64) {
  v1 = call.import 0 ()
  return v1
}
}
"#,
    )
    .expect("parse child");
    let root = temen_text::parse_module(
        r#"
memory 17
data ro 40960 "instantiator"
data ro 40976 "budget"
data ro 40984 "child_missing"
func () -> (i64) {
block 0 () {
  vip = i64.const 40960
  vil = i64.const 12
  vinst = self.resolve vip vil
  vbp = i64.const 40976
  vbl = i64.const 6
  vb = self.resolve vbp vbl
  vcp = i64.const 40984
  vcl = i64.const 13
  vc = self.resolve vcp vcl
  vrec = i64.const 34816
  vw0 = i64.const -4294967296
  i64.store vrec vw0
  i32.store vrec vc offset=8
  i32.store vrec vb offset=12
  vw6 = i64.const 4294967295
  i64.store vrec vw6 offset=48
  vh = call.cap 6 0 (i64) -> (i32) vinst (vrec)
  vr = i64.extend_i32_s vh
  return vr
}
}
"#,
    )
    .expect("parse root");
    temen_verify::verify_module(&child).expect("verify child");
    temen_verify::verify_module(&root).expect("verify root");
    let mut cfg = base_cfg();
    cfg.initial_grants = vec![
        InitialGrant {
            name: "instantiator".into(),
            kind: GrantKind::Instantiator,
        },
        InitialGrant {
            name: "budget".into(),
            kind: GrantKind::Budget(temen_kernel::BudgetId::ROOT),
        },
        InitialGrant {
            name: "child_missing".into(),
            kind: GrantKind::Module(compile_bytecode(&child).expect("compile child")),
        },
    ];
    let out = run_parallel(&root, &[], cfg);
    assert!(
        matches!(out.exit, ContextExit::Returned(ref v) if v.len() == 1 && v[0] < 0),
        "spawn with unsatisfied import must return negative errno, got {:?}",
        out.exit
    );
    assert!(
        out.notes.iter().any(|n| n.contains("missing_cap")),
        "ParallelRun must capture refusal note naming `missing_cap`, got {:?}",
        out.notes
    );
}
