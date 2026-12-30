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
    compile_bytecode, GrantKind, InitialGrant, JitGrantConfig, ParallelPlatform, ParallelRun,
    ParallelStep, ParallelTier, ProgramEmit, RunConfig, RunDoor, RunOutput, StdPowerbox,
    TierUpConfig, STD_HANDLE_EXIT, STD_HANDLE_STDERR, STD_HANDLE_STDIN, STD_HANDLE_STDOUT,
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
    temen_runtime::validate_and_link_unit(&service, Some(16), &empty_symtab)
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
                parks: false,
                hot: temen_runtime::Hotness {
                    per_call: 0,
                    window: 0,
                },
            },
            leaf: None,
            modules: None,
            linked: None,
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
                        parks: false,
                        hot: temen_runtime::Hotness {
                            per_call: 0,
                            window: 0,
                        },
                    })
                })),
                linked: None,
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
  vrec = i64.const 49152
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

/// #1651: With `cont.new`/`cont.resume`/`cont.resume.block` outlined in `outline_cap_calls`,
/// Executor 2 emits the fiber-hosting scheduler itself (`emitted[1] == true`) even in a module
/// with threads and futexes, and runs BOTH non-blocking `cont.resume` (observing `FIBER_PARKED`)
/// and blocking `cont.resume.block` (blocking inside the bounce until a sibling thread notifies).
/// Inside the fiber, a pure helper tiers up while a futex-waiting helper safely stays interpreted.
#[test]
fn x2_outlined_fiber_scheduler_with_futex_park_and_blocking_resume() {
    let src = r#"
memory 16
; func 0: root invokes scheduler func 1
func () -> (i64) {
block 0 () {
  vx = i64.const 10
  vr = call 1 (vx)
  return vr
}
}
; func 1: fiber scheduler — spawns waker thread, creates fiber, drives it with both
; non-blocking `cont.resume` (yields suspended value, then parks on futex -> status 3) and
; `cont.resume.block` (blocks until waker stores 1 and notifies).
func (i64) -> (i64) {
block 0 (varg: i64) {
  vf = ref.func 2
  vsp = i64.const 0
  vk = cont.new vf vsp
  ; First resume: fiber calls pure helper (func 4) and suspends varg * 3 (= 30).
  vs1, vv1 = cont.resume vk varg
  ; Second resume (non-blocking): fiber calls futex-waiting helper (func 5) on addr 16384 (== 0),
  ; returning (FIBER_PARKED=3, 0).
  vs2, vv2 = cont.resume vk varg
  ; Spawn waker thread (func 3) which sets [16384]=1 and atomic.notify's it.
  vz = i64.const 0
  vt = thread.spawn 3 vz vz
  ; Blocking resume: blocks until fiber wakes from futex and returns (status=1, vv3=vv1+7).
  vs3, vv3 = cont.resume.block vk vv1
  vj0, vj1 = thread.join vt
  ; Pack observable proof: vs1(0)*100000 + vs2(3)*10000 + vs3(1)*1000 + vv1(30) + vv3(37) + vj1(5)
  vk1 = i64.const 100000
  vk2 = i64.const 10000
  vk3 = i64.const 1000
  vs1e = i64.extend_i32_s vs1
  vs2e = i64.extend_i32_s vs2
  vs3e = i64.extend_i32_s vs3
  va = i64.mul vs1e vk1
  vb = i64.mul vs2e vk2
  vc = i64.mul vs3e vk3
  vd = i64.add va vb
  ve = i64.add vd vc
  vf2 = i64.add ve vv1
  vg = i64.add vf2 vv3
  vh = i64.add vg vj1
  return vh
}
}
; func 2: suspending fiber body (calls pure helper func 4, suspends, then calls futex helper func 5)
func (i64, i64) -> (i64) {
block 0 (vsp: i64, varg: i64) {
  vp = call 4 (varg)
  vres = suspend vp
  vw = call 5 ()
  vk7 = i64.const 7
  vr = i64.add vres vk7
  return vr
}
}
; func 3: waker thread — stores 1 to [16384] and notifies 1 waiter, returns 5
func (i64, i64) -> (i64) {
block 0 (va: i64, vb: i64) {
  vaddr = i64.const 16384
  vone = i32.const 1
  i32.atomic.store vaddr vone
  vn = atomic.notify vaddr vone
  vret = i64.const 5
  return vret
}
}
; func 4: pure helper called from inside the fiber (safe to tier up inside GuestFiber)
func (i64) -> (i64) {
block 0 (v0: i64) {
  vk3 = i64.const 3
  vr = i64.mul v0 vk3
  return vr
}
}
; func 5: futex-waiting helper called from inside the fiber (must decline tier-up inside GuestFiber)
func () -> (i64) {
block 0 () {
  vaddr = i64.const 16384
  vexp = i32.const 0
  vto = i64.const -1
  vst = i32.atomic.wait vaddr vexp vto
  vr = i64.extend_i32_s vst
  return vr
}
}
"#;
    let m = temen_text::parse_module(src).expect("parse");
    temen_verify::verify_module(&m).expect("verify");

    // Oracle (no tier-up).
    let oracle = run_parallel(&m, &[], base_cfg());
    assert_eq!(
        oracle.exit,
        ContextExit::Returned(vec![31_052]),
        "oracle: 0*100000 + 3*10000 + 1*1000 + 30 + 17 + 5 = 31052"
    );

    // Outlined + ParallelTier (`host.parks = true`).
    let mut om = m.clone();
    temen_wasm_jit::outline_cap_calls(&mut om);
    let (_, emitted) = temen_wasm_jit::compile_module_tierup_b2(
        &om,
        true,
        10,
        temen_wasm_jit::BounceHost {
            parks: true,
            ..Default::default()
        },
    )
    .expect("B2 parks emit");
    assert!(
        emitted[1],
        "fiber scheduler (func 1) must emit: {emitted:?}"
    );
    assert!(
        !emitted[2],
        "suspending fiber (func 2) must stay interpreted"
    );
    assert!(emitted[4], "pure helper (func 4) must emit");
    assert!(
        emitted[5],
        "futex helper (func 5) emits for non-fiber callers"
    );

    let hits = Arc::new(AtomicUsize::new(0));
    let hits_cb = Arc::clone(&hits);
    let page = temen_mem::host_page_size();
    let mut cfg = base_cfg();
    cfg.external_region = Some(Arc::new(
        temen_mem::Region::owned_zeroed(1 << 16, page).unwrap(),
    ));
    cfg.parallel_tier = Some(ParallelTier {
        config: TierUpConfig {
            root_fallback: None,
            root: ProgramEmit {
                eligible: Arc::from(emitted),
                page_checked: false,
                parks: false,
                hot: temen_runtime::Hotness {
                    per_call: 0,
                    window: 0,
                },
            },
            leaf: None,
            modules: None,
            linked: None,
        },
        spill_words: 0,
        run: Arc::new(move |call| {
            hits_cb.fetch_add(1, Ordering::Relaxed);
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
    });
    let out = run_parallel(&om, &[], cfg);
    assert_eq!(
        out.exit, oracle.exit,
        "emitted fiber scheduler matches oracle"
    );
    assert!(
        hits.load(Ordering::Relaxed) >= 2,
        "scheduler (func 1) + pure helper (func 4) must enter ParallelTier::run"
    );
}

/// #2317: Warm sessions on Executor 2 — warmup runs once, captures `[0, live)` + page protections
/// (including a read-only data page), and back-to-back threaded `eval_run` invocations restore into
/// fresh flat windows on `ParallelRun` + `ParallelTier` with exact fresh-per-Run isolation and
/// parity with the cooperative warm oracle.
#[test]
fn x2_warm_session_threaded_eval_and_isolation() {
    // Use 128 KiB window (`memory 17`) with `data ro 40960` and RW scratch at `49152` (distinct
    // 16 KiB pages so macOS Apple Silicon 16 KiB host pages don't overlap RO + RW!).
    let src = r#"
memory 17
data ro 40960 "\x2a\x00\x00\x00\x00\x00\x00\x00"
; func 0: warmup(sp) — writes warm state 1000 into RW cell [49152]
func (i64) -> (i64) {
block 0 (vsp: i64) {
  va = i64.const 49152
  vv = i64.const 1000
  i64.store va vv
  vz = i64.const 0
  return vz
}
}
; func 1: eval_run(sp) — reads RO [40960] (42), mutates [49152] (+= 7), spawns 2 threads that
; each atomically add 100 to [49152], joins both, returns final [49152] + RO (= 1249).
func (i64) -> (i64) {
block 0 (vsp: i64) {
  va = i64.const 49152
  vk7 = i64.const 7
  vcur = i64.load va
  vnxt = i64.add vcur vk7
  i64.store va vnxt
  vz = i64.const 0
  vt1 = thread.spawn 2 va vz
  vt2 = thread.spawn 2 va vz
  vs1, vr1 = thread.join vt1
  vs2, vr2 = thread.join vt2
  vfinal = i64.load va
  vro_addr = i64.const 40960
  vro = i64.load vro_addr
  vsum = i64.add vfinal vro
  return vsum
}
}
; func 2: worker thread — atomically adds 100 to [addr] via helper func 3
func (i64, i64) -> (i64) {
block 0 (vaddr: i64, vunused: i64) {
  vdelta = call 3 ()
  vold = i64.atomic.rmw.add vaddr vdelta
  return vold
}
}
; func 3: pure leaf helper (tiers up on ParallelTier)
func () -> (i64) {
block 0 () {
  vk = i64.const 100
  return vk
}
}
export 0 func "warmup" 0
export 1 func "eval_run" 1
"#;
    let m = temen_text::parse_module(src).expect("parse warm module");
    temen_verify::verify_module(&m).expect("verify warm module");
    let warmup_fn = m.resolve_export("warmup").expect("warmup export");
    let eval_fn = m.resolve_export("eval_run").expect("eval_run export");
    assert_eq!((warmup_fn, eval_fn), (0, 1));
    let eng = compile_bytecode(&m).expect("compile warm");
    let page = temen_mem::host_page_size();
    let win = 1u64 << 17;

    // 1. Run `warmup` once on CoopPump and capture warm image + page-state map.
    let warmup_back = Arc::new(temen_mem::Region::owned_zeroed(win, page).unwrap());
    let mut wcfg = RunConfig {
        external_region: Some(Arc::clone(&warmup_back)),
        external_region_seed: true,
        reserved_size_log2: Some(17),
        ..base_cfg()
    };
    wcfg.mode = temen_runtime::RunMode::Cooperative;
    let mut wpump =
        temen_runtime::CoopPump::new(eng.clone(), warmup_fn, &[0], wcfg).expect("warmup open");
    assert!(matches!(
        wpump.run_clockless(),
        temen_runtime::PumpStep::Done(out) if out.exit == ContextExit::Returned(vec![0])
    ));
    let prots = wpump.mem_map_info().expect("prots").3;
    drop(wpump);
    let mut warm_bytes = vec![0u8; win as usize];
    warmup_back.read_into(0, &mut warm_bytes);

    // 2. Run `eval_run` twice back-to-back on Executor 2 (`ParallelRun` + `ParallelTier`),
    // verifying fresh-per-Run isolation (run 1's mutations do NOT leak into run 2).
    let mut om = m.clone();
    temen_wasm_jit::outline_cap_calls(&mut om);
    let oeng = compile_bytecode(&om).expect("compile outlined warm");
    let (_, emitted) = temen_wasm_jit::compile_module_tierup_b2(
        &om,
        true,
        10,
        temen_wasm_jit::BounceHost {
            parks: true,
            ..Default::default()
        },
    )
    .expect("B2 warm");
    for run_idx in 0..2 {
        let hits = Arc::new(AtomicUsize::new(0));
        let hits_cb = Arc::clone(&hits);
        let run_back = Arc::new(temen_mem::Region::owned_zeroed(win, page).unwrap());
        run_back.write_from(0, &warm_bytes);
        let mut cfg = base_cfg();
        cfg.external_region = Some(run_back);
        cfg.external_region_seed = false;
        cfg.external_region_page_map = Some(prots.clone());
        cfg.parallel_tier = Some(ParallelTier {
            config: TierUpConfig {
                root_fallback: None,
                root: ProgramEmit {
                    eligible: Arc::from(emitted.clone()),
                    page_checked: true,
                    parks: false,
                    hot: temen_runtime::Hotness {
                        per_call: 0,
                        window: 0,
                    },
                },
                leaf: None,
                modules: None,
                linked: None,
            },
            spill_words: 0,
            run: Arc::new(move |call| {
                hits_cb.fetch_add(1, Ordering::Relaxed);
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
        });
        let mut run =
            ParallelRun::new(oeng.clone(), eval_fn, &[0], cfg, false).expect("x2 warm open");
        let out = match run.step() {
            ParallelStep::Done(out) => *out,
            _ => panic!("expected ParallelStep::Done"),
        };
        assert_eq!(
            out.exit,
            ContextExit::Returned(vec![1249]),
            "warm x2 run #{run_idx} must see fresh snapshot (1000 + 7 + 2*100 + 42 = 1249)"
        );
        assert!(
            hits.load(Ordering::Relaxed) >= 2,
            "warm x2 run #{run_idx} must tier up worker calls"
        );
    }
}

/// #2376: POSIX process trees (`pipe` + `fork` + `dup2` + `execve` + `waitpid`) run on Executor 2
/// (`ParallelRun`) with `ParallelTier` and a `child_window` factory (exercising
/// `BytecodeMem::clone_snapshot_into` in `fork` and `child_window` in `execve`), matching the
/// cooperative pump oracle.
#[test]
fn x2_posix_fork_execve_pipe_waitpid_with_child_window() {
    let child_src = r#"
memory 16
data ro 49152 "hi-x2\n"
data ro 49168 "posix"
func () -> () {
block 0 () {
  vp = i64.const 49168
  vl = i64.const 5
  vpx = self.resolve vp vl
  vfd = i64.const 1
  vbuf = i64.const 49152
  vlen = i64.const 6
  vw = call.cap 268435456 0 (i64, i64, i64) -> (i64) vpx (vfd, vbuf, vlen)
  vcode = i64.const 0
  call.cap 268435456 4 (i64) -> () vpx (vcode)
  return
}
}
"#;
    let parent_src = r#"
memory 16
data ro 49152 "/bin/child\x00"
data ro 49168 "done\n"
import 0 "fork" () -> (i64)
import 1 "execve" (i64, i64, i64) -> (i64)
import 2 "write" (i64, i64, i64) -> (i64)
import 3 "waitpid" (i64, i64, i64) -> (i64)
import 4 "_exit" (i64) -> ()
export 0 func "_start" 0
func () -> () {
block 0 () {
  vpid = call.import 0 ()
  vz = i64.const 0
  vis_child = i64.eq vpid vz
  br_if vis_child 1 () 2 (vpid)
}
block 1 () {
  ; Child: execve("/bin/child") which writes "hi-x2\n" to fd 1 and exits 0
  vpath = i64.const 49152
  vempty = i64.const 40960
  ve = call.import 1 (vpath, vempty, vempty)
  vfail = i64.const 99
  call.import 4 (vfail)
  return
}
block 2 (vpid: i64) {
  ; Parent: waitpid for child, then write "done\n" to stdout and exit 0
  vst = i64.const 40960
  vz = i64.const 0
  vwp = call.import 3 (vpid, vst, vz)
  vone = i64.const 1
  vbuf = i64.const 49168
  vlen = i64.const 5
  vw = call.import 2 (vone, vbuf, vlen)
  call.import 4 (vz)
  return
}
}
"#;
    let mut child_m = temen_text::parse_module(child_src).expect("parse child");
    temen_verify::verify_module(&child_m).expect("verify child");
    temen_wasm_jit::outline_cap_calls(&mut child_m);
    let child_eng = compile_bytecode(&child_m).expect("compile child");

    let mut parent_m = temen_text::parse_module(parent_src).expect("parse parent");
    temen_verify::verify_module(&parent_m).expect("verify parent");
    temen_wasm_jit::outline_cap_calls(&mut parent_m);
    let parent_eng = compile_bytecode(&parent_m).expect("compile parent");

    let build_posix_cfg = |m: &temen_ir::Module, child_eng: &temen_runtime::Engine| {
        let win = 1u64 << 16;
        let posix = temen_posix::Posix::new_runtime(win - 4096, win, Vec::new());
        let handle = temen_ir::handles::pack(0, 1);
        posix.register_executable("/bin/child", handle, 16);
        let rules: Vec<Option<temen_runtime::ImportSlotRule>> = m
            .imports
            .iter()
            .map(|im| {
                temen_posix::resolve(&im.name).map(|rc| temen_runtime::ImportSlotRule::NamedOp {
                    grant_name: "posix".to_string(),
                    op: rc.op,
                })
            })
            .collect();
        let mut cfg = base_cfg();
        cfg.initial_grants = vec![InitialGrant {
            name: String::new(),
            kind: GrantKind::Module(child_eng.clone()),
        }];
        cfg.import_slot_rules = rules;
        posix.configure_run(&mut cfg);
        (cfg, posix)
    };

    // 1. Cooperative oracle.
    let (mut coop_cfg, coop_posix) = build_posix_cfg(&parent_m, &child_eng);
    coop_cfg.mode = temen_runtime::RunMode::Cooperative;
    let mut pump = temen_runtime::CoopPump::new(parent_eng.clone(), 0, &[], coop_cfg).unwrap();
    let coop_out = match pump.run_clockless() {
        temen_runtime::PumpStep::Done(out) => out,
        _ => panic!("expected coop Done"),
    };
    assert_eq!(coop_out.exit, ContextExit::Trapped(Trap::Exit(0)));
    assert_eq!(coop_posix.stdout(), b"hi-x2\ndone\n");

    // 2. Executor 2 (`ParallelRun`) + `child_window` factory + `ParallelTier` leaf & module emitters
    //    with `module_digest` pre-set on root (pinning that `execve` computes a fresh digest and
    //    assigns a distinct `mod_id` instead of colliding with root `mod_id = 0`, #2376).
    let (mut par_cfg, par_posix) = build_posix_cfg(&parent_m, &child_eng);
    par_cfg.module_digest = Some(temen_runtime::module_digest(&parent_m));
    let child_wins = Arc::new(AtomicUsize::new(0));
    let cw_cb = Arc::clone(&child_wins);
    let page = temen_mem::host_page_size();
    par_cfg.child_window = Some(Arc::new(move |sz_log2| {
        cw_cb.fetch_add(1, Ordering::Relaxed);
        temen_mem::Region::owned_zeroed(1u64 << sz_log2, page).map(Arc::new)
    }));
    par_cfg.external_region = Some(Arc::new(
        temen_mem::Region::owned_zeroed(1 << 16, page).unwrap(),
    ));
    let leaf_hits = Arc::new(AtomicUsize::new(0));
    let lh_cb = Arc::clone(&leaf_hits);
    let leaf_mod_ids = Arc::new(std::sync::Mutex::new(Vec::<u32>::new()));
    let lm_cb = Arc::clone(&leaf_mod_ids);
    par_cfg.parallel_tier = Some(ParallelTier {
        config: TierUpConfig {
            root_fallback: None,
            root: ProgramEmit::default(),
            leaf: Some(Arc::new(|_| true)),
            modules: Some(Arc::new(|o| {
                let host = temen_wasm_jit::BounceHost {
                    parks: true,
                    non_bounceable_imports: temen_posix::NON_BOUNCEABLE_IMPORTS,
                    ..Default::default()
                };
                let (_, emit) =
                    temen_wasm_jit::compile_module_tierup_live(o.image, true, None, host).ok()?;
                emit.contains(&true).then(|| ProgramEmit {
                    eligible: emit.into(),
                    page_checked: false,
                    parks: false,
                    hot: temen_runtime::Hotness {
                        per_call: 0,
                        window: 0,
                    },
                })
            })),
            linked: None,
        },
        spill_words: 0,
        run: Arc::new(move |call| {
            if call.is_leaf {
                lh_cb.fetch_add(1, Ordering::Relaxed);
            }
            match call.target {
                temen_runtime::EmittedTarget::Region { module, func } => {
                    if call.is_leaf {
                        lm_cb.lock().unwrap().push(module);
                    }
                    let mut io = [0i64; temen_wasm_jit::XCALL_MAX_SLOTS];
                    io[..call.argv.len()].copy_from_slice(call.argv);
                    let n = call.bounce(func, &mut io, 0)?;
                    call.results = io[..n].to_vec();
                    Ok(())
                }
                _ => Err(Trap::Malformed),
            }
        }),
    });
    let mut prun = ParallelRun::new(parent_eng, 0, &[], par_cfg, false).expect("x2 posix open");
    let par_out = match prun.step() {
        ParallelStep::Done(out) => *out,
        _ => panic!("expected ParallelStep::Done for x2 posix"),
    };
    assert_eq!(
        par_out.exit,
        ContextExit::Trapped(Trap::Exit(0)),
        "x2 posix exit 0"
    );
    assert_eq!(
        par_posix.stdout(),
        coop_posix.stdout(),
        "x2 posix stdout must match cooperative oracle"
    );
    assert!(
        child_wins.load(Ordering::Relaxed) >= 2,
        "child_window must mint separate windows for both fork and execve (got {})",
        child_wins.load(Ordering::Relaxed)
    );
    assert!(
        leaf_hits.load(Ordering::Relaxed) >= 1,
        "exec'd POSIX leaf process must tier up on ParallelTier"
    );
    let mods = leaf_mod_ids.lock().unwrap();
    assert!(
        mods.iter().all(|&id| id != 0),
        "exec'd POSIX leaf must receive a distinct non-root module id (got {mods:?})"
    );
}

/// #2376: the committed `temen-posix` shell (`shell.temen` + `__stage` ring pipeline + `primes` +
/// `upper`) runs on Executor 2 (`ParallelRun` + `posix_shell_build`) and produces byte-identical
/// stdout to `posix_shell_exec_with` (Invariant #9).
#[test]
fn x2_shell_pipeline_and_external_cmds_match_oracle() {
    let load_fixture = |name: &str| {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures")
            .join(format!("{name}.temen"));
        let bytes = std::fs::read(&path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
        temen_encode::decode_module(&bytes).unwrap_or_else(|e| panic!("decode {name}: {e:?}"))
    };
    let shell_m = load_fixture("shell");
    let stage_m = load_fixture("stage_runner");
    let primes_m = load_fixture("primes");
    let upper_m = load_fixture("upper");
    let script = b"echo hello\nprimes 10\necho shout it | upper\necho b > f\necho a >> f\necho b >> f\ncat f | sort | uniq\n";
    let cmds: Vec<(&str, &temen_ir::Module)> = vec![
        ("__stage", &stage_m),
        ("primes", &primes_m),
        ("upper", &upper_m),
    ];

    let oracle = temen_browser::posix_shell_exec_with(&shell_m, script, &cmds);
    assert_eq!(oracle.status, 0, "shell oracle status");
    let want = b"hello\n2\n3\n5\n7\nSHOUT IT\na\nb\n";
    assert_eq!(oracle.stdout, want, "shell oracle stdout");

    let mut stage_o = stage_m.clone();
    let mut primes_o = primes_m.clone();
    let mut upper_o = upper_m.clone();
    temen_wasm_jit::outline_cap_calls(&mut stage_o);
    temen_wasm_jit::outline_cap_calls(&mut primes_o);
    temen_wasm_jit::outline_cap_calls(&mut upper_o);
    let par_cmds: Vec<(&str, &temen_ir::Module)> = vec![
        ("__stage", &stage_o),
        ("primes", &primes_o),
        ("upper", &upper_o),
    ];
    let (mut par_cfg, par_posix) = temen_browser::posix_shell_build(&shell_m, script, &par_cmds);
    par_cfg.mode = temen_runtime::RunMode::Parallel;
    par_cfg.parallel_platform = Some(x2_platform());
    let page = temen_mem::host_page_size();
    par_cfg.child_window = Some(Arc::new(move |sz_log2| {
        temen_mem::Region::owned_zeroed(1u64 << sz_log2, page).map(Arc::new)
    }));
    let shell_eng = compile_bytecode(&shell_m).expect("compile shell");
    let mut run = ParallelRun::new(shell_eng, 0, &[], par_cfg, false).expect("x2 shell open");
    let out = match run.step() {
        ParallelStep::Done(out) => *out,
        _ => panic!("expected ParallelStep::Done for x2 shell"),
    };
    assert!(
        matches!(out.exit, ContextExit::Returned(_) | ContextExit::Exited(0)),
        "x2 shell exit: {:?}",
        out.exit
    );
    assert_eq!(
        par_posix.stdout(),
        oracle.stdout,
        "x2 shell stdout must match cooperative oracle byte-for-byte"
    );
}

/// #2592: Executor 2 shares `BytecodeMem::live_pagestate` directly across all carrier threads of a
/// domain so a `vm_unmap` or `vm_protect(RO)` performed by Thread A is visible immediately in
/// Thread B's already-entered paged emitted call WITHOUT Thread B bouncing first.
#[test]
fn x2_live_pagestate_visible_across_threads_without_bounce() {
    let page = temen_mem::host_page_size();
    let target_off = 65536u64;
    let target_pg = (target_off / page) as usize;
    // Root thread spawns worker (func 1), waits until worker signals ready at offset 16384, calls
    // `AddressSpace::unmap(target_off, page)` (op 1) OR `protect(target_off, page, Ro)` (op 2),
    // flips go=1 at offset 16392, and joins the worker.
    let make_src = |op: u32, extra_arg: Option<i64>| -> String {
        let cap_call = match extra_arg {
            None => format!(
                "  voff = i64.const {target_off}\n  vlen = i64.const {page}\n  \
                 vr = call.cap 3 {op} (i64, i64) -> (i64) vas (voff, vlen)"
            ),
            Some(prot) => format!(
                "  voff = i64.const {target_off}\n  vlen = i64.const {page}\n  \
                 vpr = i32.const {prot}\n  \
                 vr = call.cap 3 {op} (i64, i64, i32) -> (i64) vas (voff, vlen, vpr)"
            ),
        };
        format!(
            r#"memory 17
func (i32) -> (i64) {{
block 0 (vas: i32) {{
  vz = i64.const 0
  vt = thread.spawn 1 vz vz
  br 1(vas, vt)
}}
block 1 (vas1: i32, vt1: i32) {{
  va = i64.const 16384
  vrdy = i32.atomic.load va
  vz1 = i32.const 0
  vok = i32.ne vrdy vz1
  br_if vok 2(vas1, vt1) 1(vas1, vt1)
}}
block 2 (vas2: i32, vt2: i32) {{
  vas = i32.add vas2 vas2
  vas_zero = i32.sub vas vas2
  ; use vas2 directly
  br 3(vas2, vt2)
}}
block 3 (vas: i32, vt3: i32) {{
{cap_call}
  vgo = i64.const 16392
  vone = i32.const 1
  i32.atomic.store vgo vone
  vst, vres = thread.join vt3
  return vst
}}
}}
func (i64, i64) -> (i64) {{
block 0 (vsp: i64, varg: i64) {{
  vok = call 2 ()
  return vok
}}
}}
func () -> (i64) {{
block 0 () {{
  v0 = i64.const 0
  return v0
}}
}}
"#
        )
    };

    for (label, op, prot, want_flags) in [
        ("unmap", 1u32, None, 0u32),
        ("protect_ro", 2u32, Some(1i64), 1u32),
    ] {
        let src = make_src(op, prot);
        let m = temen_text::parse_module(&src).expect("parse #2592 module");
        temen_verify::verify_module(&m).expect("verify #2592 module");

        let mut cfg = base_cfg();
        let as_h = temen_ir::handles::pack(0, 1);
        cfg.initial_grants.push(InitialGrant {
            name: "addrspace".to_string(),
            kind: GrantKind::AddressSpace {
                base: 0,
                size: u64::MAX,
            },
        });
        let seen_before = Arc::new(std::sync::atomic::AtomicU32::new(u32::MAX));
        let seen_after = Arc::new(std::sync::atomic::AtomicU32::new(u32::MAX));
        let ver_before = Arc::new(std::sync::atomic::AtomicU64::new(0));
        let ver_after = Arc::new(std::sync::atomic::AtomicU64::new(0));
        let sb = Arc::clone(&seen_before);
        let sa = Arc::clone(&seen_after);
        let vb = Arc::clone(&ver_before);
        let va = Arc::clone(&ver_after);
        cfg.parallel_tier = Some(ParallelTier {
            config: TierUpConfig {
                root: ProgramEmit {
                    eligible: Arc::from([false, false, true]),
                    page_checked: true,
                    parks: false,
                    hot: temen_runtime::Hotness::default(),
                },
                ..TierUpConfig::default()
            },
            spill_words: 0,
            run: Arc::new(move |call| {
                // Capture the live SoftMMU u32 PTE pointer ONCE on entry and NEVER bounce.
                let (ps_ptr, ps_len) = call.pagestate().expect("paged call must have pagestate");
                assert!(target_pg * 4 < ps_len);
                let pte_slot =
                    unsafe { &*(ps_ptr.cast::<std::sync::atomic::AtomicU32>().add(target_pg)) };
                let before = pte_slot.load(Ordering::Acquire);
                sb.store(before & 3, Ordering::Release);
                vb.store(call.pagestate_version(), Ordering::Release);

                // Signal ready=1 at 16384 in shared window memory, then wait for go=1 at 16392.
                let ready =
                    unsafe { &*(call.win.add(16384) as *const std::sync::atomic::AtomicI32) };
                let go = unsafe { &*(call.win.add(16392) as *const std::sync::atomic::AtomicI32) };
                ready.store(1, Ordering::Release);
                while go.load(Ordering::Acquire) == 0 {
                    std::thread::yield_now();
                }

                // Read the SAME SoftMMU PTE pointer without bouncing!
                let after = pte_slot.load(Ordering::Acquire);
                sa.store(after & 3, Ordering::Release);
                va.store(call.pagestate_version(), Ordering::Release);
                // Emitted SoftMMU store check: only flags == 3 (RW) admits writes.
                if (after & 3) != 3 {
                    return Err(Trap::MemoryFault);
                }
                call.results = vec![0];
                Ok(())
            }),
        });

        let out = run_parallel(&m, &[i64::from(as_h)], cfg);
        assert_eq!(
            seen_before.load(Ordering::Acquire),
            3,
            "{label}: target page must start Rw (flags=3)"
        );
        assert_eq!(
            seen_after.load(Ordering::Acquire),
            want_flags,
            "{label}: sibling emitted thread must observe new SoftMMU PTE flags ({want_flags}) immediately without bouncing"
        );
        assert!(
            ver_after.load(Ordering::Acquire) > ver_before.load(Ordering::Acquire),
            "{label}: pagestate_version must advance for foreign windowTier stamp refresh"
        );
        // Thread B trapped `MemoryFault` (code 8) which is fatal to the domain (Invariant #6) or
        // observed as `MemoryFault`.
        assert_eq!(
            out.exit,
            ContextExit::Trapped(Trap::MemoryFault),
            "{label}: sibling emitted write to protected/unmapped page must trap MemoryFault"
        );
    }
}

/// #2231: `i64.atomic.wait` compares all 64 bits — matching low 32 bits with differing high 32
/// bits must immediately return `1` (not-equal) rather than parking/hanging as a 32-bit wait.
#[test]
fn x2_i64_atomic_wait_compares_all_64_bits() {
    let src = r#"memory 16
func () -> (i64) {
block 0 () {
  va = i64.const 16384
  ; Store (1 << 32) | 42 = 4294967338 at 16384.
  vval = i64.const 4294967338
  i64.atomic.store va vval
  ; Wait expecting 42 (identical low 32 bits, different high 32 bits) with infinite timeout (-1).
  ; Must return 1 (not-equal) immediately!
  vexp = i64.const 42
  vinf = i64.const -1
  vr1 = i64.atomic.wait va vexp vinf
  ; Wait expecting the full 64-bit value with a 1 ms timeout: must return 2 (timed-out).
  vto = i64.const 1000000
  vr2 = i64.atomic.wait va vval vto
  v10 = i32.const 10
  va1 = i32.mul vr1 v10
  vsum = i32.add va1 vr2
  vout = i64.extend_i32_u vsum
  return vout
}
}
"#;
    let m = temen_text::parse_module(src).expect("parse #2231 module");
    temen_verify::verify_module(&m).expect("verify #2231 module");
    let eng = compile_bytecode(&m).expect("compile #2231 module");

    // Cooperative oracle: 1 * 10 + 2 = 12.
    let coop = temen_runtime::run(eng, 0, &[], RunConfig::default());
    assert_eq!(coop.exit, ContextExit::Returned(vec![12]));

    // Executor 2 ParallelRun: exact same 12 (never hangs or settles ThreadFault).
    let par = run_parallel(&m, &[], base_cfg());
    assert_eq!(par.exit, ContextExit::Returned(vec![12]));
}

/// #2396: emitted §14 detached children preserve exact trap codes (`Unreachable`, `DivByZero`,
/// `MemoryFault`) on the parent's `Instantiator::join` — matching the interpreter oracle.
#[test]
fn x2_emitted_detached_child_trap_codes_match_oracle() {
    let parent_src = r#"memory 16
data 20480 "\x10\x00\x00\x00\xff\xff\xff\xff\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\xff\xff\xff\xff\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00"
func (i32, i32, i32) -> (i64) {
block 0 (vinst: i32, vmod: i32, vbud: i32) {
  rm = i64.const 20488
  i32.store rm vmod
  rb = i64.const 20492
  i32.store rb vbud
  vrp = i64.const 20480
  vh = call.cap 6 0 (i64) -> (i32) vinst (vrp)
  vs, vr = call.cap 6 1 (i32) -> (i64, i64) vinst (vh)
  return vs
}
}
"#;
    let parent = temen_text::parse_module(parent_src).expect("parse parent");
    temen_verify::verify_module(&parent).expect("verify parent");

    let cases = [
        (
            "unreachable",
            r#"memory 16
func () -> (i64) {
block 0 () {
  unreachable
}
}
"#,
            temen_ir::trap_code::UNREACHABLE,
        ),
        (
            "div_by_zero",
            r#"memory 16
func () -> (i64) {
block 0 () {
  va = i64.const 10
  vb = i64.const 0
  vr = i64.div_s va vb
  return vr
}
}
"#,
            temen_ir::trap_code::DIV_BY_ZERO,
        ),
        (
            "memory_fault",
            r#"memory 16
func () -> (i64) {
block 0 () {
  va = i64.const 0
  vr = i64.load va
  return vr
}
}
"#,
            temen_ir::trap_code::MEMORY_FAULT,
        ),
    ];

    for (name, child_src, want_code) in cases {
        let child = temen_text::parse_module(child_src).expect("parse child");
        temen_verify::verify_module(&child).expect("verify child");

        // Verify the emitted wasm actually calls `env.trap(TRAP_UNREACHABLE)` for `unreachable`
        // (and compiles cleanly for all three cases).
        let art =
            temen_wasm_jit::compile_jit(&child, temen_wasm_jit::Shape::Batch { entry: 0 }, false)
                .expect("compile child to wasm");
        if name == "unreachable" {
            // `i32.const 4 (0x41 0x04); call 0 (0x10 0x00); unreachable (0x00)`
            assert!(
                art.wasm.windows(5).any(|w| w == [0x41, 0x04, 0x10, 0x00, 0x00]),
                "Terminator::Unreachable must emit env.trap(TRAP_UNREACHABLE) before OP_UNREACHABLE"
            );
        }

        // Interpreter oracle.
        let (cfg_interp, args_interp) = inst_cfg(&parent, Some(&child), 1 << 20, false);
        let out_interp = run_parallel(&parent, &args_interp, cfg_interp);
        assert_eq!(
            out_interp.exit,
            ContextExit::Returned(vec![want_code]),
            "{name}: interpreter parent join must observe trap code {want_code}"
        );

        // Executor 2 with emitted detached child module reporting exact trap code via `Trap::from_code`.
        let (mut cfg_jit, args_jit) = inst_cfg(&parent, Some(&child), 1 << 20, false);
        let page = temen_mem::host_page_size();
        cfg_jit.child_window = Some(Arc::new(move |sz_log2| {
            temen_mem::Region::owned_zeroed(1u64 << sz_log2, page).map(Arc::new)
        }));
        let expected_trap = Trap::from_code(want_code).expect("valid trap code");
        let tier_hits = Arc::new(AtomicUsize::new(0));
        let hits = Arc::clone(&tier_hits);
        cfg_jit.parallel_tier = Some(ParallelTier {
            config: TierUpConfig {
                leaf: Some(Arc::new(|offer| offer.module > 0)),
                modules: Some(Arc::new(|offer| {
                    Some(ProgramEmit {
                        eligible: Arc::from(vec![true; offer.image.funcs.len()]),
                        page_checked: false,
                        parks: false,
                        hot: temen_runtime::Hotness {
                            per_call: 0,
                            window: 0,
                        },
                    })
                })),
                ..TierUpConfig::default()
            },
            spill_words: 0,
            run: Arc::new(move |_call| {
                hits.fetch_add(1, Ordering::Relaxed);
                Err(expected_trap)
            }),
        });
        let out_jit = run_parallel(&parent, &args_jit, cfg_jit);
        assert!(
            tier_hits.load(Ordering::Relaxed) >= 1,
            "{name}: child must have tiered up"
        );
        assert_eq!(
            out_jit.exit,
            ContextExit::Returned(vec![want_code]),
            "{name}: emitted child parent join must observe exact trap code {want_code}"
        );
    }
}

/// #2576: `RunConfig::wall_clock` honors real elapsed time for cooperative timed waits while
/// preserving `RunConfig::virtual_clock` precedence for zero-sleep deterministic tests.
#[test]
fn coop_wall_clock_honors_real_timeout_and_virtual_clock_overrides() {
    fn monotonic_ns() -> u64 {
        static ORIGIN: OnceLock<Instant> = OnceLock::new();
        let origin = ORIGIN.get_or_init(Instant::now);
        origin.elapsed().as_nanos().min(u64::MAX as u128) as u64
    }

    // Wait 35 ms on an unnotified futex word; returns 2 (timed-out).
    let src = r#"memory 16
func () -> (i64) {
block 0 () {
  va = i64.const 16384
  vexp = i32.const 0
  vto = i64.const 35000000
  vst = i32.atomic.wait va vexp vto
  vr = i64.extend_i32_u vst
  return vr
}
}
"#;
    let m = temen_text::parse_module(src).expect("parse #2576 module");
    temen_verify::verify_module(&m).expect("verify #2576 module");
    let eng = compile_bytecode(&m).expect("compile #2576 module");

    // With wall_clock installed (no virtual_clock): genuinely sleeps ~35 ms.
    let t0 = Instant::now();
    let out = temen_runtime::run(
        eng.clone(),
        0,
        &[],
        RunConfig {
            wall_clock: Some(monotonic_ns),
            ..RunConfig::default()
        },
    );
    let elapsed_ms = t0.elapsed().as_millis();
    assert_eq!(out.exit, ContextExit::Returned(vec![2]));
    assert!(
        elapsed_ms >= 25,
        "cooperative timed wait with wall_clock must wait real time (got {elapsed_ms}ms)"
    );

    // With VirtualClock also installed: VirtualClock takes precedence (no wall sleep).
    let vc = temen_runtime::VirtualClock::new(0);
    let t1 = Instant::now();
    let out_vc = temen_runtime::run(
        eng,
        0,
        &[],
        RunConfig {
            virtual_clock: Some(Arc::clone(&vc)),
            wall_clock: Some(monotonic_ns),
            ..RunConfig::default()
        },
    );
    assert_eq!(out_vc.exit, ContextExit::Returned(vec![2]));
    assert_eq!(vc.now_ns(), 35_000_000);
    assert!(
        t1.elapsed().as_millis() < 25,
        "VirtualClock must still override wall_clock without wall sleep"
    );
}

/// #3482: Outlined `MemoryNotify` bounce wrappers execute via `run_parallel_bounce`'s
/// zero-allocation fast-path: returns 0 when uncontended, wakes a parked thread cleanly, and
/// fails closed with `MemoryFault` on unmapped addresses.
#[test]
fn parallel_bounce_memory_notify_fast_path_wakes_and_confines() {
    let src = r#"
memory 16
func () -> (i64) {
block 0 () {
  vr = call 2()
  return vr
}
}
func (i64, i64) -> (i64) {
block 0 (va: i64, vb: i64) {
  vflag = i64.const 16388
  vone = i32.const 1
  i32.atomic.store vflag vone
  vaddr = i64.const 16384
  vzero = i32.const 0
  vinf = i64.const -1
  vst = i32.atomic.wait vaddr vzero vinf
  v42 = i64.const 42
  vste = i64.extend_i32_s vst
  vret = i64.add v42 vste
  return vret
}
}
func () -> (i64) {
block 0 () {
  vaddr = i64.const 16384
  vone = i32.const 1
  ; Outlined `atomic.notify` wrapper and `thread.spawn`/`thread.join` wrappers.
  vn0 = atomic.notify vaddr vone
  vz = i64.const 0
  vt = thread.spawn 1 vz vz
  br 1(vn0, vt)
}
block 1 (vn0: i32, vt: i32) {
  vflag = i64.const 16388
  vr = i32.atomic.load vflag
  vzero = i32.const 0
  vnot_ready = i32.eq vr vzero
  br_if vnot_ready 1(vn0, vt) 2(vn0, vt)
}
block 2 (vn0: i32, vt: i32) {
  vaddr = i64.const 16384
  vone = i32.const 1
  i32.atomic.store vaddr vone
  vn1 = atomic.notify vaddr vone
  vj_st, vj_val = thread.join vt
  v0 = i64.extend_i32_s vn0
  v1 = i64.extend_i32_s vn1
  va = i64.add v0 v1
  vc = i64.add va vj_val
  return vc
}
}
"#;
    let mut m = temen_text::parse_module(src).expect("parse");
    temen_verify::verify_module(&m).expect("verify");
    temen_wasm_jit::outline_cap_calls(&mut m);
    // Find the outlined `MemoryNotify` wrapper function index.
    let notify_wrapper = m
        .funcs
        .iter()
        .position(|f| {
            f.blocks.len() == 1
                && matches!(
                    f.insts_of(&f.blocks[0]),
                    [temen_ir::Inst::MemoryNotify { .. }]
                )
        })
        .expect("outlined MemoryNotify wrapper") as u32;
    let (_, emitted) = temen_wasm_jit::compile_module_tierup_b2(
        &m,
        true,
        10,
        temen_wasm_jit::BounceHost {
            parks: true,
            ..Default::default()
        },
    )
    .expect("B2 emit");
    assert!(
        emitted[1] && emitted[2],
        "thread & worker functions emit: {emitted:?}"
    );

    let checked_fast_path = Arc::new(AtomicUsize::new(0));
    let checked_cb = Arc::clone(&checked_fast_path);
    let page = temen_mem::host_page_size();
    let mut cfg = base_cfg();
    cfg.external_region = Some(Arc::new(
        temen_mem::Region::owned_zeroed(1 << 16, page).unwrap(),
    ));
    cfg.parallel_tier = Some(ParallelTier {
        config: TierUpConfig {
            root_fallback: None,
            root: ProgramEmit {
                eligible: Arc::from(emitted),
                page_checked: false,
                parks: false,
                hot: temen_runtime::Hotness {
                    per_call: 0,
                    window: 0,
                },
            },
            leaf: None,
            modules: None,
            linked: None,
        },
        spill_words: 0,
        run: Arc::new(move |call| match call.target {
            temen_runtime::EmittedTarget::Region { func, .. } => {
                if func == 2 {
                    // Exercise the zero-alloc MemoryNotify fast-path directly:
                    // 1) Uncontended valid address returns 0.
                    let mut io_ok = [16400i64, 1, 0, 0, 0, 0, 0, 0];
                    let n = call.bounce(notify_wrapper, &mut io_ok, 0)?;
                    assert_eq!((n, io_ok[0]), (1, 0), "uncontended notify must return 0");
                    // 2) Address past the virtual reservation fails closed with MemoryFault.
                    let mut io_bad = [
                        (1u64 << temen_ir::default_reserved_log2()) as i64,
                        1,
                        0,
                        0,
                        0,
                        0,
                        0,
                        0,
                    ];
                    assert_eq!(
                        call.bounce(notify_wrapper, &mut io_bad, 0),
                        Err(Trap::MemoryFault),
                        "out-of-reservation notify must trap MemoryFault"
                    );
                    checked_cb.fetch_add(1, Ordering::Relaxed);
                }
                let mut io = [0i64; temen_wasm_jit::XCALL_MAX_SLOTS];
                io[..call.argv.len()].copy_from_slice(call.argv);
                let n = call.bounce(func, &mut io, 0)?;
                call.results = io[..n].to_vec();
                Ok(())
            }
            _ => Err(Trap::Malformed),
        }),
    });
    let out = run_parallel(&m, &[], cfg);
    // Either waiter parked and was woken (vn1=1, vst=0 -> 1+42=43) or saw store before parking
    // (vn1=0, vst=1 -> 0+43=43) — exact invariant sum is always 43!
    assert_eq!(out.exit, ContextExit::Returned(vec![43]));
    assert!(checked_fast_path.load(Ordering::Relaxed) >= 1);
}

/// `#1997` + `#2280`: Executor 2 (`ParallelRun` + `EmittedCall`) honors `BudgetTree` fuel ceilings
/// across slices (`draw_fuel`/`refill_fuel`/`refund_fuel`), blocks cleanly while `SIGSTOP`-paused
/// (`set_paused(true)` -> `set_paused(false)`), and aborts spinning emitted loops promptly on
/// `SIGKILL` (`kill()`).
#[test]
fn x2_emitted_budget_fuel_and_pause_kill_1997_2280() {
    use std::sync::atomic::AtomicBool;
    use std::time::Duration;

    // Subtest A (#1997): tight loop of 1000 iterations on emitted wasm-JIT via `wasmi` inside
    // `ParallelTier`. Budget of 300 fuel traps `OutOfFuel`; budget of 5000 fuel completes cleanly.
    let loop_src = r#"memory 16
func () -> (i64) {
block 0 () {
  vn = i64.const 1000
  vr = call 1 (vn)
  return vr
  }
}
func (i64) -> (i64) {
block 0 (vn: i64) {
  vz = i64.const 0
  br 1 (vn, vz, vz)
  }
block 1 (vn1: i64, vi: i64, vacc: i64) {
  vdone = i64.ge_u vi vn1
  br_if vdone 3 (vacc) 2 (vn1, vi, vacc)
  }
block 2 (vn2: i64, vi2: i64, vacc2: i64) {
  v1 = i64.const 1
  vnext = i64.add vi2 v1
  va2 = i64.add vacc2 vnext
  br 1 (vn2, vnext, va2)
  }
block 3 (vout: i64) {
  return vout
  }
}
"#;
    let m = temen_text::parse_module(loop_src).expect("parse loop");
    temen_verify::verify_module(&m).expect("verify loop");
    let page_log2 = temen_mem::host_page_size().trailing_zeros() as u8;
    let (wasm, eligible) = temen_wasm_jit::compile_module_tierup_b2_paged(
        &m,
        false,
        4,
        page_log2,
        temen_wasm_jit::BounceHost::default(),
    )
    .expect("emit loop");
    assert!(eligible[1]);

    let run_x2_loop = |fuel: u64, slice_cap: u64| -> (ContextExit, usize) {
        let wasm = Arc::new(wasm.clone());
        let refills = Arc::new(AtomicUsize::new(0));
        let refills_cb = Arc::clone(&refills);
        let page = temen_mem::host_page_size();
        let mut cfg = base_cfg();
        cfg.limits.fuel = fuel;
        cfg.external_region = Some(Arc::new(
            temen_mem::Region::owned_zeroed(1 << 16, page).unwrap(),
        ));
        cfg.parallel_tier = Some(ParallelTier {
            config: TierUpConfig {
                root_fallback: None,
                root: ProgramEmit {
                    eligible: eligible.clone().into(),
                    page_checked: false,
                    parks: false,
                    hot: temen_runtime::Hotness {
                        per_call: 0,
                        window: 0,
                    },
                },
                leaf: None,
                modules: None,
                linked: None,
            },
            spill_words: 0,
            run: Arc::new(move |call| {
                let temen_runtime::EmittedTarget::Region { func, .. } = call.target else {
                    return Err(Trap::Malformed);
                };
                struct X2Host {
                    call: *mut temen_runtime::EmittedCall<'static>,
                    fg: Option<wasmi::Global>,
                    slice_cap: u64,
                    trap: Option<Trap>,
                    refills: Arc<AtomicUsize>,
                }
                let engine = wasmi::Engine::default();
                let module = wasmi::Module::new(&engine, &*wasm).unwrap();
                let call_ptr: *mut temen_runtime::EmittedCall<'static> =
                    unsafe { std::mem::transmute(call as *mut temen_runtime::EmittedCall<'_>) };
                let mut store = wasmi::Store::new(
                    &engine,
                    X2Host {
                        call: call_ptr,
                        fg: None,
                        slice_cap,
                        trap: None,
                        refills: Arc::clone(&refills_cb),
                    },
                );
                let mem = wasmi::Memory::new(&mut store, wasmi::MemoryType::new(16, None)).unwrap();
                let tbl = wasmi::Table::new(
                    &mut store,
                    wasmi::TableType::new(wasmi::core::ValType::FuncRef, 16, None),
                    wasmi::Val::FuncRef(wasmi::FuncRef::null()),
                )
                .unwrap();
                let mut linker = wasmi::Linker::<X2Host>::new(&engine);
                linker.define("env", "memory", mem).unwrap();
                linker
                    .define("env", "__indirect_function_table", tbl)
                    .unwrap();
                linker
                    .func_wrap(
                        "env",
                        "trap",
                        |mut c: wasmi::Caller<'_, X2Host>, code: i32| {
                            if code == 11 {
                                let cap = c.data().slice_cap;
                                let fg = c.data().fg.unwrap();
                                let call = unsafe { &mut *c.data().call };
                                match call.refill_fuel(cap, 0) {
                                    Ok(Some(more)) => {
                                        c.data().refills.fetch_add(1, Ordering::Relaxed);
                                        fg.set(&mut c, wasmi::Val::I64(more as i64)).unwrap();
                                        return;
                                    }
                                    Ok(None) => {
                                        c.data_mut().trap = Some(Trap::OutOfFuel);
                                        return;
                                    }
                                    Err(t) => {
                                        c.data_mut().trap = Some(t);
                                        return;
                                    }
                                }
                            }
                            c.data_mut().trap = Trap::from_code(i64::from(code));
                        },
                    )
                    .unwrap();
                linker
                    .func_wrap(
                        "env",
                        "call_interp",
                        |_: i32, _: i32| -> Result<(), wasmi::Error> {
                            Err(wasmi::Error::new("unexpected bounce"))
                        },
                    )
                    .unwrap();
                let inst = linker
                    .instantiate(&mut store, &module)
                    .unwrap()
                    .start(&mut store)
                    .unwrap();
                let fg = inst.get_global(&store, "fuel").unwrap();
                store.data_mut().fg = Some(fg);
                let drawn = unsafe { &mut *call_ptr }.draw_fuel(slice_cap)? as i64;
                fg.set(&mut store, wasmi::Val::I64(drawn)).unwrap();
                let f = inst.get_func(&store, &format!("f{func}")).unwrap();
                let mut args = vec![wasmi::Val::I32(0), wasmi::Val::I32(0)];
                for &a in unsafe { &*call_ptr }.argv {
                    args.push(wasmi::Val::I64(a));
                }
                let mut res = vec![wasmi::Val::I64(0)];
                let r = f.call(&mut store, &args, &mut res);
                let rem = fg.get(&store).i64().unwrap_or(0);
                if rem > 0 {
                    unsafe { &mut *call_ptr }.refund_fuel(rem as u64);
                }
                match r {
                    Ok(()) => {
                        unsafe { &mut *call_ptr }.results =
                            res.into_iter().map(|v| v.i64().unwrap()).collect();
                        Ok(())
                    }
                    Err(_) => Err(store.data().trap.unwrap_or(Trap::OutOfFuel)),
                }
            }),
        });
        let out = run_parallel(&m, &[], cfg);
        (out.exit, refills.load(Ordering::Relaxed))
    };

    let (exit_low, refills_low) = run_x2_loop(300, 64);
    assert_eq!(
        exit_low,
        ContextExit::Trapped(Trap::OutOfFuel),
        "emitted parallel loop must respect BudgetTree fuel ceiling"
    );
    assert!(refills_low >= 1, "must have refilled across 64-unit slices");

    let (exit_ok, refills_ok) = run_x2_loop(5000, 64);
    assert_eq!(exit_ok, ContextExit::Returned(vec![500_500]));
    assert!(refills_ok >= 10);

    // Subtest B (#2280): infinite-loop emitted leaf on parallel carrier pauses cleanly on
    // `set_paused(true)`, resumes on `set_paused(false)`, and aborts cleanly on `kill()`.
    let spin_src = r#"memory 16
func () -> (i64) {
block 0 () {
  vz = i64.const 0
  br 1 (vz)
  }
block 1 (v: i64) {
  v1 = i64.const 1
  vn = i64.add v v1
  br 1 (vn)
  }
}
"#;
    let sm = temen_text::parse_module(spin_src).expect("parse spin");
    temen_verify::verify_module(&sm).expect("verify spin");
    let seng = compile_bytecode(&sm).expect("compile spin");
    let slices = Arc::new(AtomicUsize::new(0));
    let slices_cb = Arc::clone(&slices);
    let entered = Arc::new(AtomicBool::new(false));
    let entered_cb = Arc::clone(&entered);
    let page = temen_mem::host_page_size();
    let mut cfg = base_cfg();
    cfg.external_region = Some(Arc::new(
        temen_mem::Region::owned_zeroed(1 << 16, page).unwrap(),
    ));
    cfg.parallel_tier = Some(ParallelTier {
        config: TierUpConfig {
            root_fallback: None,
            root: ProgramEmit::default(),
            leaf: Some(Arc::new(|_| true)),
            modules: None,
            linked: None,
        },
        spill_words: 0,
        run: Arc::new(move |call| {
            entered_cb.store(true, Ordering::Release);
            let _ = call.draw_fuel(64)?;
            loop {
                slices_cb.fetch_add(1, Ordering::Release);
                match call.refill_fuel(64, 0)? {
                    Some(_) => {}
                    None => return Err(Trap::OutOfFuel),
                }
            }
        }),
    });
    let mut run = ParallelRun::new(seng, 0, &[], cfg, true).expect("parallel spin");
    let ctl = run.domain_ctl();
    let deadline = Instant::now() + Duration::from_secs(5);
    while !entered.load(Ordering::Acquire) || slices.load(Ordering::Acquire) < 2 {
        assert!(Instant::now() < deadline, "spin leaf failed to start");
        std::thread::yield_now();
    }
    // SIGSTOP: pause the spinning leaf and confirm slices stop advancing.
    ctl.set_paused(true);
    std::thread::sleep(Duration::from_millis(20));
    let paused_count = slices.load(Ordering::Acquire);
    std::thread::sleep(Duration::from_millis(30));
    assert_eq!(
        slices.load(Ordering::Acquire),
        paused_count,
        "paused parallel emitted leaf must stay blocked inside refill_fuel"
    );
    // SIGCONT: unpause and confirm slices resume advancing.
    ctl.set_paused(false);
    let resume_deadline = Instant::now() + Duration::from_secs(5);
    while slices.load(Ordering::Acquire) <= paused_count {
        assert!(
            Instant::now() < resume_deadline,
            "leaf did not resume after SIGCONT"
        );
        std::thread::yield_now();
    }
    // SIGKILL: kill the spinning leaf and verify ParallelRun finishes with Trap::Killed.
    ctl.kill();
    let out = loop {
        match run.step() {
            ParallelStep::Done(out) => break out,
            ParallelStep::Idle => run.wait(),
            ParallelStep::Paused => {}
            ParallelStep::CapPark { .. } => panic!("unexpected CapPark"),
        }
    };
    assert_eq!(out.exit, ContextExit::Trapped(Trap::Killed));
}
