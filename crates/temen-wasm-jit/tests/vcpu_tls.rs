//! Differential and cross-tier runtime tests for `vcpu.tls.get` / `vcpu.tls.set` in `temen-wasm-jit` (#1773).

use std::sync::{Arc, OnceLock};
use std::time::Instant;

use temen_interp::Value;
use temen_ir::Module;
use temen_kernel::ContextExit;
use temen_mem::Region;
use temen_runtime::{
    compile_bytecode, Hotness, ParallelPlatform, ParallelRun, ParallelStep, ParallelTier,
    ProgramEmit, RunConfig, TierUpConfig,
};
use temen_wasm_jit::{compile_module, compile_module_tierup, ENV_CELL_BYTES, ENV_TLS_OFF};
use wasmi::{Caller, Engine, Func, Linker, Memory, MemoryType, Module as WModule, Store, Val};

const ENV_PTR: u32 = 1024;
const WIN_BASE: u32 = 65536;

fn parse(src: &str) -> Module {
    let m = temen_text::parse_module(src).expect("parse IR");
    temen_verify::verify_module(&m).expect("verify IR");
    m
}

fn run_wasm_standalone(wasm: &[u8], entry: &str, args: &[i64], initial_tls: i64) -> (i64, i64) {
    let engine = Engine::default();
    let module = WModule::new(&engine, wasm).expect("valid wasm");
    let mut store = Store::new(&engine, ());
    let mem = Memory::new(&mut store, MemoryType::new(4, None)).expect("memory");
    mem.write(&mut store, ENV_PTR as usize, &i64::MAX.to_le_bytes())
        .unwrap();
    mem.write(
        &mut store,
        ENV_PTR as usize + ENV_TLS_OFF,
        &initial_tls.to_le_bytes(),
    )
    .unwrap();

    let mut linker = Linker::new(&engine);
    linker.define("env", "memory", mem).unwrap();
    linker
        .define(
            "env",
            "trap",
            Func::wrap(&mut store, |code: i32| -> Result<(), wasmi::Error> {
                Err(wasmi::Error::new(format!("trap {code}")))
            }),
        )
        .unwrap();
    linker
        .define(
            "env",
            "call_interp",
            Func::wrap(
                &mut store,
                |_target: i32, _args: i32| -> Result<(), wasmi::Error> {
                    Err(wasmi::Error::new("unexpected bounce"))
                },
            ),
        )
        .unwrap();

    let inst = linker
        .instantiate(&mut store, &module)
        .unwrap()
        .start(&mut store)
        .unwrap();
    let f = inst.get_func(&store, entry).expect("entry");
    let mut params = vec![Val::I32(WIN_BASE as i32), Val::I32(ENV_PTR as i32)];
    params.extend(args.iter().map(|&v| Val::I64(v)));
    let mut res = [Val::I64(0)];
    f.call(&mut store, &params, &mut res).expect("call ok");
    let mut tls_bytes = [0u8; 8];
    mem.read(&store, ENV_PTR as usize + ENV_TLS_OFF, &mut tls_bytes)
        .unwrap();
    let ret = match res[0] {
        Val::I64(v) => v,
        _ => panic!("expected i64 result"),
    };
    (ret, i64::from_le_bytes(tls_bytes))
}

#[test]
fn vcpu_tls_get_set_matches_oracle_across_calls() {
    assert!(ENV_PTR as usize + ENV_CELL_BYTES < WIN_BASE as usize);
    let m = parse(
        r#"
memory 16
func (i64) -> (i64) {
block 0 (vx: i64) {
  v0 = vcpu.tls.get
  v1 = i64.add v0 vx
  vcpu.tls.set v1
  v2 = call 1 ()
  v3 = vcpu.tls.get
  v4 = i64.xor v2 v3
  return v4
}
}
func () -> (i64) {
block 0 () {
  v0 = vcpu.tls.get
  v1 = i64.const 1234605616436508552
  v2 = i64.add v0 v1
  vcpu.tls.set v2
  return v0
}
}
"#,
    );
    let wasm = compile_module(&m).expect("wasm-jit compiles vcpu.tls");
    for x in [0i64, 1, -42, 0x7fff_ffff_ffff_ffff, i64::MIN] {
        let mut fuel = u64::MAX;
        let oracle = match temen_interp::run(&m, 0, &[Value::I64(x)], &mut fuel) {
            Ok(vals) => match vals[0] {
                Value::I64(v) => v,
                other => panic!("unexpected oracle value: {other:?}"),
            },
            Err(t) => panic!("unexpected oracle trap: {t:?}"),
        };
        let (got, final_tls) = run_wasm_standalone(&wasm, "f0", &[x], 0);
        assert_eq!(got, oracle, "mismatch for x={x}");
        assert_eq!(final_tls, x.wrapping_add(0x1122334455667788));
    }
}

fn test_parallel_platform() -> ParallelPlatform {
    fn clock_ns() -> u64 {
        static ORIGIN: OnceLock<Instant> = OnceLock::new();
        ORIGIN
            .get_or_init(Instant::now)
            .elapsed()
            .as_nanos()
            .min(u64::MAX as u128) as u64
    }
    ParallelPlatform {
        spawn: |f, _| {
            std::thread::Builder::new()
                .spawn(f)
                .map(|_| ())
                .map_err(|_| ())
        },
        now_ns: clock_ns,
    }
}

#[test]
fn vcpu_tls_isolated_per_thread_and_synced_across_bounces() {
    // f0: spawns 2 threads running f1 with seeds 100 and 200, sets root TLS to 777, joins both,
    // verifies root TLS stayed 777, and returns root_tls + t1_res + t2_res.
    // f1 (interpreter thread entry): sets initial TLS = seed, calls f2 (emitted), reads TLS after
    // f2 returns, returns emitted_ret + final_tls.
    // f2 (emitted): reads TLS, adds 5, sets TLS, bounces to f3 (interpreter-only via memory.notify
    // or thread_spawn-free helper marked ineligible), reads updated TLS, adds 1000, sets TLS,
    // returns TLS.
    // f3 (interpreter): reads TLS, multiplies by 3, adds 7, sets TLS, returns old TLS.
    let m = parse(
        r#"
memory 16
func () -> (i64) {
block 0 () {
  vr = i64.const 777
  vcpu.tls.set vr
  vs1 = i64.const 100
  vs2 = i64.const 200
  vz = i64.const 0
  t1 = thread.spawn 1 vz vs1
  t2 = thread.spawn 1 vz vs2
  st1, r1 = thread.join t1
  st2, r2 = thread.join t2
  vr2 = vcpu.tls.get
  s1 = i64.add r1 r2
  s2 = i64.add s1 vr2
  return s2
}
}
func (i64, i64) -> (i64) {
block 0 (vsp: i64, vseed: i64) {
  vcpu.tls.set vseed
  ve = call 2 ()
  vt = vcpu.tls.get
  vr = i64.add ve vt
  return vr
}
}
func () -> (i64) {
block 0 () {
  v0 = vcpu.tls.get
  v5 = i64.const 5
  v1 = i64.add v0 v5
  vcpu.tls.set v1
  vb = call 3 ()
  v2 = vcpu.tls.get
  vk = i64.const 1000
  v3 = i64.add v2 vk
  vcpu.tls.set v3
  v4 = i64.add v3 vb
  return v4
}
}
func () -> (i64) {
block 0 () {
  v0 = vcpu.tls.get
  v3 = i64.const 3
  v7 = i64.const 7
  v1 = i64.mul v0 v3
  v2 = i64.add v1 v7
  vcpu.tls.set v2
  return v0
}
}
"#,
    );
    // Compile tierup wasm (f2 and f3 are in subset; we mark ONLY f2 eligible so f2->f3 bounces!).
    let (wasm, emit) = compile_module_tierup(&m, false).expect("compile_module_tierup");
    assert!(emit[2], "f2 using vcpu.tls must be in wasm-JIT subset");
    let wasm = Arc::new(wasm);

    // Baseline: pure interpreter parallel run.
    let base_cfg = RunConfig {
        external_region: Some(Arc::new(
            Region::owned_zeroed(1 << 16, temen_mem::host_page_size()).unwrap(),
        )),
        parallel_platform: Some(test_parallel_platform()),
        ..RunConfig::default()
    };
    let mut base_run =
        ParallelRun::new(compile_bytecode(&m).unwrap(), 0, &[], base_cfg, false).unwrap();
    let expected = match base_run.step() {
        ParallelStep::Done(out) => out.exit,
        _ => panic!("expected Done"),
    };
    // Hand-check:
    // t1: seed=100 -> f2 sets 105 -> f3 returns 105 & sets 322 -> f2 sets 1322 & returns 1322+105=1427 -> f1 returns 1427+1322=2749
    // t2: seed=200 -> f2 sets 205 -> f3 returns 205 & sets 622 -> f2 sets 1622 & returns 1622+205=1827 -> f1 returns 1827+1622=3449
    // root: 2749 + 3449 + 777 = 6975
    assert_eq!(expected, ContextExit::Returned(vec![6975]));

    // Emitted run: f2 runs on wasmi, bouncing into f3 on the interpreter, with TLS synced!
    let wasm_cb = Arc::clone(&wasm);
    let tier = ParallelTier {
        config: TierUpConfig {
            root: ProgramEmit {
                eligible: Arc::from([false, false, true, false]),
                page_checked: false,
                parks: false,
                hot: Hotness {
                    per_call: 0,
                    window: 0,
                },
            },
            root_fallback: None,
            leaf: None,
            modules: None,
            linked: None,
        },
        spill_words: 0,
        run: Arc::new(move |call| {
            let engine = Engine::default();
            let module = WModule::new(&engine, &*wasm_cb).expect("valid wasm");
            let call_ptr: usize = (call as *mut temen_runtime::EmittedCall<'_>) as usize;
            let mut store = Store::new(&engine, (call_ptr, Option::<Memory>::None));
            let mem = Memory::new(&mut store, MemoryType::new(4, None)).unwrap();
            store.data_mut().1 = Some(mem);
            mem.write(&mut store, ENV_PTR as usize, &i64::MAX.to_le_bytes())
                .unwrap();
            mem.write(
                &mut store,
                ENV_PTR as usize + ENV_TLS_OFF,
                &call.tls.to_le_bytes(),
            )
            .unwrap();
            let mut linker = Linker::new(&engine);
            linker.define("env", "memory", mem).unwrap();
            linker
                .define(
                    "env",
                    "trap",
                    Func::wrap(&mut store, |code: i32| -> Result<(), wasmi::Error> {
                        Err(wasmi::Error::new(format!("trap {code}")))
                    }),
                )
                .unwrap();
            linker
                .define(
                    "env",
                    "call_interp",
                    Func::wrap(
                        &mut store,
                        |mut c: Caller<'_, (usize, Option<Memory>)>,
                         target: i32,
                         args_ptr: i32|
                         -> Result<(), wasmi::Error> {
                            let (ptr, mem) = *c.data();
                            let mem = mem.unwrap();
                            let mut tls_bytes = [0u8; 8];
                            mem.read(&c, ENV_PTR as usize + ENV_TLS_OFF, &mut tls_bytes)
                                .unwrap();
                            let mut raw = [0u8; 64];
                            mem.read(&c, args_ptr as usize, &mut raw).unwrap();
                            let mut io = [0i64; 8];
                            for i in 0..8 {
                                io[i] =
                                    i64::from_le_bytes(raw[i * 8..(i + 1) * 8].try_into().unwrap());
                            }
                            // SAFETY: `call` is live on this stack frame for the duration of `f.call`.
                            let call =
                                unsafe { &mut *(ptr as *mut temen_runtime::EmittedCall<'_>) };
                            call.tls = i64::from_le_bytes(tls_bytes);
                            let n = call
                                .bounce(target as u32, &mut io, 0)
                                .map_err(|t| wasmi::Error::new(format!("{t:?}")))?;
                            for i in 0..n {
                                raw[i * 8..(i + 1) * 8].copy_from_slice(&io[i].to_le_bytes());
                            }
                            mem.write(&mut c, args_ptr as usize, &raw).unwrap();
                            mem.write(
                                &mut c,
                                ENV_PTR as usize + ENV_TLS_OFF,
                                &call.tls.to_le_bytes(),
                            )
                            .unwrap();
                            Ok(())
                        },
                    ),
                )
                .unwrap();
            let inst = linker
                .instantiate(&mut store, &module)
                .unwrap()
                .start(&mut store)
                .unwrap();
            let func_idx = match call.target {
                temen_runtime::EmittedTarget::Region { func, .. } => func,
                _ => panic!("expected Region"),
            };
            let f = inst.get_func(&store, &format!("f{func_idx}")).unwrap();
            let mut results = [Val::I64(0)];
            f.call(
                &mut store,
                &[Val::I32(WIN_BASE as i32), Val::I32(ENV_PTR as i32)],
                &mut results,
            )
            .expect("emitted f2 ok");
            let mut tls_bytes = [0u8; 8];
            mem.read(&store, ENV_PTR as usize + ENV_TLS_OFF, &mut tls_bytes)
                .unwrap();
            call.tls = i64::from_le_bytes(tls_bytes);
            call.results = vec![match results[0] {
                Val::I64(v) => v,
                _ => panic!("expected i64"),
            }];
            Ok(())
        }),
    };
    let cfg = RunConfig {
        external_region: Some(Arc::new(
            Region::owned_zeroed(1 << 16, temen_mem::host_page_size()).unwrap(),
        )),
        parallel_platform: Some(test_parallel_platform()),
        parallel_tier: Some(tier),
        ..RunConfig::default()
    };
    let mut run = ParallelRun::new(compile_bytecode(&m).unwrap(), 0, &[], cfg, false).unwrap();
    let got = match run.step() {
        ParallelStep::Done(out) => out.exit,
        _ => panic!("expected Done"),
    };
    assert_eq!(got, expected);
}
