//! Stage 2e (`#3204`): Embedder foundations in `temen-runtime`:
//! - `StdPowerbox` (stdin/stdout/stderr/exit/clock/memory) + `CapRouter` composition
//! - Persistent multi-call `DomainSession` (Bytecode & Cranelift)
//! - Embedder-pumped `CoopPump` (`PumpStep::Idle`, external wake, `pass_time`)
//! - `RunConfig::{init_mem, args_blob, memory_size_log2, external_region, deadline}`

use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::Arc;
#[cfg(not(target_family = "wasm"))]
use std::time::Duration;

use temen_kernel::{
    CapOutcome, ContextExit, ContextId, DomainId, GuestMem, Trap, WaitKey, WaitableId, WakeReason,
};
use temen_mem::Region;
use temen_runtime::{
    compile_bytecode, run, CapHandler, CapRouter, CoopPump, DomainSession, Engine, PumpStep,
    RunConfig, RunMode, StdPowerbox,
};

fn parse(src: &str) -> temen_ir::Module {
    let m = temen_text::parse_module(src).expect("parse IR");
    temen_verify::verify_module(&m).expect("verify IR");
    m
}

fn engines(m: &temen_ir::Module) -> Vec<(&'static str, RunMode, Engine)> {
    #[allow(unused_mut)]
    let mut v = vec![(
        "bc-coop",
        RunMode::Cooperative,
        compile_bytecode(m).expect("compile bc"),
    )];
    #[cfg(not(target_family = "wasm"))]
    v.push((
        "bc-par",
        RunMode::Parallel,
        compile_bytecode(m).expect("compile bc par"),
    ));
    #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
    v.push((
        "cranelift",
        RunMode::Parallel,
        temen_runtime::compile_cranelift(m).expect("compile clif"),
    ));
    v
}

#[test]
fn std_powerbox_stream_clock_exit_and_cap_router_composition() {
    // Module resolves stdin/stdout/clock/exit via `self.resolve`, reads stdin, writes stdout,
    // reads fixed clock, calls a custom routed cap (type 900 op 0), and exits with code 42!
    let mut m = parse(
        r#"
memory 16
func () -> (i64) {
block 0 () {
  vh0 = i32.const 0
  ; resolve "stdin" -> h_in
  vp_in = i64.const 16384
  vl_in = i64.const 5
  vh_in = call.cap 4294967295 2 (i64, i64) -> (i32) vh0 (vp_in, vl_in)
  ; resolve "stdout" -> h_out
  vp_out = i64.const 16392
  vl_out = i64.const 6
  vh_out = call.cap 4294967295 2 (i64, i64) -> (i32) vh0 (vp_out, vl_out)
  ; resolve "clock" -> h_clk
  vp_clk = i64.const 16400
  vl_clk = i64.const 5
  vh_clk = call.cap 4294967295 2 (i64, i64) -> (i32) vh0 (vp_clk, vl_clk)
  ; resolve "exit" -> h_exit
  vp_ex = i64.const 16408
  vl_ex = i64.const 4
  vh_ex = call.cap 4294967295 2 (i64, i64) -> (i32) vh0 (vp_ex, vl_ex)

  ; read 5 bytes from stdin into 32768 and echo to stdout
  vbuf = i64.const 32768
  v5 = i64.const 5
  vn = call.cap 0 0 (i64, i64) -> (i64) vh_in (vbuf, v5)
  vw = call.cap 0 1 (i64, i64) -> (i64) vh_out (vbuf, vn)

  ; read clock (pinned to 12345) + custom cap type 900 op 0 (returns 7)
  vz = i64.const 0
  vnow = call.cap 2 0 (i64) -> (i64) vh_clk (vz)
  vcustom = call.cap 900 0 () -> (i64) vh0 ()
  vsum = i64.add vnow vcustom
  vp_res = i64.const 32800
  i64.store vp_res vsum

  ; exit(42)
  v42 = i64.const 42
  call.cap 1 0 (i64) -> () vh_ex (v42)
  return vsum
}
}
"#,
    );
    m.data.push(temen_ir::Data {
        offset: 16384,
        readonly: true,
        bytes: b"stdin".to_vec(),
    });
    m.data.push(temen_ir::Data {
        offset: 16392,
        readonly: true,
        bytes: b"stdout".to_vec(),
    });
    m.data.push(temen_ir::Data {
        offset: 16400,
        readonly: true,
        bytes: b"clock".to_vec(),
    });
    m.data.push(temen_ir::Data {
        offset: 16408,
        readonly: true,
        bytes: b"exit".to_vec(),
    });

    struct CustomCap;
    impl CapHandler for CustomCap {
        fn call(
            &self,
            _domain: DomainId,
            _ctx: ContextId,
            _handle: i32,
            type_id: u32,
            op: u32,
            _args: &[i64],
            _mem: Option<&dyn GuestMem>,
        ) -> CapOutcome {
            if type_id == 900 && op == 0 {
                CapOutcome::Ready(vec![7])
            } else {
                CapOutcome::Trap(Trap::CapFault)
            }
        }
    }

    for (label, mode, eng) in engines(&m) {
        let pb = StdPowerbox::new(b"hello".to_vec());
        pb.set_fixed_clock_ns(12_345);
        let tee_bytes = Arc::new(AtomicU32::new(0));
        let tee_clone = Arc::clone(&tee_bytes);
        pb.set_stdout_tee(move |chunk| {
            tee_clone.fetch_add(chunk.len() as u32, Ordering::AcqRel);
        });

        let mut router = CapRouter::new();
        router.route_type(900, Arc::new(CustomCap));
        let mut cfg = RunConfig {
            mode,
            caps: Arc::new(router),
            ..RunConfig::default()
        };
        pb.configure_run(&mut cfg);
        let out = run(eng, 0, &[], cfg);
        assert_eq!(out.exit, ContextExit::Exited(42), "{label}");
        assert_eq!(pb.exit_code(), Some(42), "{label}");
        assert_eq!(pb.stdout(), b"hello", "{label}");
        assert_eq!(tee_bytes.load(Ordering::Acquire), 5, "{label}");
        let mem = out.memory.expect("memory");
        let mut raw = [0u8; 8];
        mem.read_bytes(32800, &mut raw).expect("read result");
        assert_eq!(i64::from_le_bytes(raw), 12_352, "{label}");
    }
}

#[test]
fn domain_session_persists_state_across_export_calls_and_args_blob() {
    // `_start` initializes [32768] = 100 and reads first 4 bytes of `args_blob` at module_args_base.
    // `add_to_acc(delta)` increments [32768] persistently across repeated calls!
    let args_base = temen_ir::module_args_base();
    let m = parse(&format!(
        r#"
memory 16
export 0 func "_start" 0
export 1 func "add_to_acc" 1
func () -> (i64) {{
block 0 () {{
  vp = i64.const 32768
  v100 = i64.const 100
  vab = i64.const {args_base}
  vargc32 = i32.load vab
  vargc = i64.extend_i32_u vargc32
  vinit = i64.add v100 vargc
  i64.store vp vinit
  return vinit
}}
}}
func (i64) -> (i64) {{
block 0 (delta: i64) {{
  vp = i64.const 32768
  vcur = i64.load vp
  vnext = i64.add vcur delta
  i64.store vp vnext
  return vnext
}}
}}
"#
    ));

    let mut args_blob = Vec::new();
    args_blob.extend_from_slice(&3u32.to_le_bytes()); // argc = 3
    args_blob.extend_from_slice(&0u32.to_le_bytes());

    for (label, mode, eng) in engines(&m) {
        let cfg = RunConfig {
            mode,
            args_blob: Some(args_blob.clone()),
            ..RunConfig::default()
        };
        let mut sess = DomainSession::new(eng, cfg).expect("create session");
        let r0 = sess.call_export("_start", &[]).expect("call _start");
        assert_eq!(r0.exit, ContextExit::Returned(vec![103]), "{label}");
        let r1 = sess.call_export("add_to_acc", &[7]).expect("call 1");
        assert_eq!(r1.exit, ContextExit::Returned(vec![110]), "{label}");
        let r2 = sess.call_export("add_to_acc", &[32]).expect("call 2");
        assert_eq!(r2.exit, ContextExit::Returned(vec![142]), "{label}");
    }
}

#[test]
fn coop_pump_idle_external_wake_pass_time_and_external_region() {
    // Guest calls cap type 901 op 0 which parks on WaitableId(9010) until host marks ready + wakes,
    // then calls `i32.atomic.wait` with a 10s timeout which `pass_time(10_000_000_000)` fires!
    let m = parse(
        r#"
memory 16
func () -> (i64) {
block 0 () {
  vh0 = i32.const 0
  v1 = call.cap 901 0 () -> (i64) vh0 ()
  vp = i64.const 32768
  vz = i32.const 0
  vto = i64.const 10000000000
  vwait = i32.atomic.wait vp vz vto
  vwait64 = i64.extend_i32_s vwait
  vout = i64.add v1 vwait64
  return vout
}
}
"#,
    );

    struct GateCap {
        ready: Arc<AtomicU32>,
    }
    impl CapHandler for GateCap {
        fn call(
            &self,
            _domain: DomainId,
            _ctx: ContextId,
            _handle: i32,
            _type_id: u32,
            _op: u32,
            _args: &[i64],
            _mem: Option<&dyn GuestMem>,
        ) -> CapOutcome {
            if self.ready.load(Ordering::Acquire) != 0 {
                CapOutcome::Ready(vec![50])
            } else {
                CapOutcome::Park {
                    key: WaitKey::Object(WaitableId(9010)),
                    deadline: None,
                    interruptible: true,
                }
            }
        }
        fn still_waiting(&self, _key: WaitKey) -> bool {
            self.ready.load(Ordering::Acquire) == 0
        }
    }

    // Mount an external `temen_mem::Region` directly (mirroring `browser/` `Region::Foreign`).
    let ext_region = Arc::new(Region::new(65536, 4096));
    let ready = Arc::new(AtomicU32::new(0));
    let cfg = RunConfig {
        caps: Arc::new(GateCap {
            ready: Arc::clone(&ready),
        }),
        external_region: Some(Arc::clone(&ext_region)),
        ..RunConfig::default()
    };
    let mut pump =
        CoopPump::new(compile_bytecode(&m).expect("compile"), 0, &[], cfg).expect("pump");

    // 1. First pump parks on custom cap -> returns Idle with no timer.
    match pump.pump() {
        PumpStep::Idle { next_deadline_ns } => assert!(next_deadline_ns.is_none()),
        PumpStep::Done(o) => panic!("expected Idle, got Done({:?})", o.exit),
        _ => panic!("unexpected PumpStep"),
    }

    // 2. Host satisfies cap and wakes -> guest proceeds to 10s futex wait -> returns Idle with timer!
    ready.store(1, Ordering::Release);
    pump.waits()
        .notify_all(WaitKey::Object(WaitableId(9010)), WakeReason::Ready);
    match pump.pump() {
        PumpStep::Idle { next_deadline_ns } => {
            assert!(next_deadline_ns.is_some(), "expected finite futex deadline");
        }
        PumpStep::Done(o) => panic!("expected Idle on futex timeout, got Done({:?})", o.exit),
        _ => panic!("unexpected PumpStep"),
    }

    // 3. Host advances virtual time by 10s -> futex times out (WAIT_TIMED_OUT = 2) -> 50 + 2 = 52!
    pump.pass_time(10_000_000_000);
    match pump.pump() {
        PumpStep::Done(out) => assert_eq!(out.exit, ContextExit::Returned(vec![52])),
        _ => panic!("expected Done after pass_time"),
    }
}

#[cfg(not(target_family = "wasm"))]
#[test]
fn run_config_deadline_kills_infinite_loop() {
    let m = parse(
        r#"
memory 16
func () -> (i64) {
block 0 () {
  br 1 ()
}
block 1 () {
  br 1 ()
}
}
"#,
    );
    for (label, mode, eng) in engines(&m) {
        let cfg = RunConfig {
            mode,
            deadline: Some(Duration::from_millis(25)),
            ..RunConfig::default()
        };
        let out = run(eng, 0, &[], cfg);
        assert_eq!(out.exit, ContextExit::Trapped(Trap::Killed), "{label}");
    }
}

#[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
#[test]
fn cranelift_coop_pump_cap_park_stdin_idle_and_freeze_thaw_2561() {
    let h_cap = temen_ir::handles::pack(0, 1);
    let h_in = temen_ir::handles::pack(1, 1);
    let hp_tid = temen_ir::cap_id::GUEST_IMPL_BASE;
    let m = parse(&format!(
        r#"
memory 16
func () -> (i64) {{
block 0 () {{
  vh_cap = i32.const {h_cap}
  varg = i64.const 100
  vc = call.cap {hp_tid} 0 (i64) -> (i64) vh_cap (varg)
  vh_in = i32.const {h_in}
  vbuf = i64.const 32768
  vlen = i64.const 4
  vn = call.cap 0 0 (i64, i64) -> (i64) vh_in (vbuf, vlen)
  vword = i64.load vbuf
  vmask = i64.const 255
  vbyte = i64.and vword vmask
  vsum1 = i64.add vc vn
  vsum = i64.add vsum1 vbyte
  return vsum
}}
}}
"#
    ));

    let make_cfg = |pb: &Arc<StdPowerbox>, hub: &Arc<temen_runtime::DeclaredCapHub>| {
        let mut router = CapRouter::new();
        router.route_handle(temen_ir::cap_id::GUEST_IMPL_BASE, 100, hub.handler("ask"));
        router.route_type(
            temen_ir::cap_id::STREAM,
            Arc::clone(pb) as Arc<dyn CapHandler>,
        );
        RunConfig {
            caps: Arc::new(router),
            initial_grants: vec![
                temen_runtime::InitialGrant {
                    name: "ask".to_string(),
                    kind: temen_runtime::GrantKind::Host {
                        type_id: temen_ir::cap_id::GUEST_IMPL_BASE,
                        inner_handle: 100,
                    },
                },
                temen_runtime::InitialGrant {
                    name: "stdin".to_string(),
                    kind: temen_runtime::GrantKind::Host {
                        type_id: temen_ir::cap_id::STREAM,
                        inner_handle: temen_runtime::STD_HANDLE_STDIN,
                    },
                },
            ],
            declared_caps: Some(Arc::clone(hub)),
            ..RunConfig::default()
        }
    };

    // 1. Live Cranelift CoopPump: CapPark -> answer -> Idle (blocking stdin) -> provide_stdin -> Done.
    let pb = StdPowerbox::new(Vec::new());
    pb.set_stdin_blocking(true);
    let hub = temen_runtime::DeclaredCapHub::new();
    let eng = temen_runtime::compile_cranelift(&m).expect("compile clif");
    let mut pump = CoopPump::new(eng, 0, &[], make_cfg(&pb, &hub)).expect("clif CoopPump");
    match pump.pump() {
        PumpStep::CapPark { id } => {
            let req = hub.get(id).expect("parked request");
            assert_eq!(req.name, "ask");
            assert_eq!(req.args, vec![100]);
            assert!(hub.provide_cap(id, 300, Some(&pump.waits())));
        }
        _ => panic!("expected CapPark on Cranelift CoopPump"),
    }
    match pump.pump() {
        PumpStep::Idle { next_deadline_ns } => assert!(next_deadline_ns.is_none()),
        _ => panic!("expected Idle on blocking stdin"),
    }
    // `capture_artifact` fails closed in parallel_held mode (directed to `freeze_now`).
    assert!(pump.capture_artifact().is_err());
    pb.provide_stdin(b"A", Some(&pump.waits()));
    pb.end_stdin(Some(&pump.waits()));
    match pump.pump() {
        PumpStep::Done(out) => {
            // 300 (cap) + 1 (stdin bytes read) + 65 ('A') = 366.
            assert_eq!(out.exit, ContextExit::Returned(vec![366]));
        }
        _ => panic!("expected Done after stdin feed"),
    }

    // 2. Freeze a Cranelift CoopPump while parked at Idle on blocking stdin, then thaw on both
    //    Bytecode and Cranelift with stdin supplied.
    let pb2 = StdPowerbox::new(Vec::new());
    pb2.set_stdin_blocking(true);
    let hub2 = temen_runtime::DeclaredCapHub::new();
    let eng2 = temen_runtime::compile_cranelift(&m).expect("compile clif");
    let digest = temen_runtime::module_digest(&m);
    let mut pump2 = CoopPump::new(eng2, 0, &[], make_cfg(&pb2, &hub2)).expect("clif CoopPump 2");
    match pump2.pump() {
        PumpStep::CapPark { id } => {
            let _ = hub2.get(id).expect("parked request");
            assert!(hub2.provide_cap(id, 400, Some(&pump2.waits())));
        }
        _ => panic!("expected CapPark"),
    }
    match pump2.pump() {
        PumpStep::Idle { .. } => {}
        _ => panic!("expected Idle before freeze_now"),
    }
    let snap = pump2.freeze_now().expect("Cranelift CoopPump::freeze_now");

    for (label, mode, thaw_eng) in engines(&m) {
        let thaw_pb = StdPowerbox::new(b"B".to_vec());
        let thaw_hub = temen_runtime::DeclaredCapHub::new();
        let mut thaw_cfg = make_cfg(&thaw_pb, &thaw_hub);
        thaw_cfg.mode = mode;
        let out = temen_runtime::thaw(thaw_eng, digest, 0, &snap, thaw_cfg)
            .expect("thaw Cranelift CoopPump snapshot");
        // 400 (cap) + 1 (stdin len) + 66 ('B') = 467.
        assert_eq!(out.exit, ContextExit::Returned(vec![467]), "{label}");
    }
}

#[cfg(not(target_family = "wasm"))]
#[test]
fn domain_session_begin_pump_parallel_and_cranelift_preserves_heap_and_cap_park_2662() {
    let h_cap = temen_ir::handles::pack(0, 1);
    let h_as = temen_ir::handles::pack(1, 1);
    let hp_tid = temen_ir::cap_id::GUEST_IMPL_BASE;
    let as_tid = temen_ir::cap_id::ADDRESS_SPACE;
    let m = parse(&format!(
        r#"
memory 16
export 0 func "grow_and_seed" 0
export 1 func "ask_and_add" 1
export 2 func "read_acc" 2
func (i64) -> (i64) {{
block 0 (seed: i64) {{
  vh_as = i32.const {h_as}
  v_off = i64.const 65536
  v_len = i64.const 65536
  v_prot = i64.const 3
  v_rc = call.cap {as_tid} 0 (i64, i64, i64) -> (i64) vh_as (v_off, v_len, v_prot)
  i64.store v_off seed
  return v_rc
}}
}}
func (i64) -> (i64) {{
block 0 (arg: i64) {{
  vh_cap = i32.const {h_cap}
  v_resp = call.cap {hp_tid} 0 (i64) -> (i64) vh_cap (arg)
  vp = i64.const 65536
  v_cur = i64.load vp
  v_next = i64.add v_cur v_resp
  i64.store vp v_next
  return v_next
}}
}}
func () -> (i64) {{
block 0 () {{
  vp = i64.const 65536
  v_cur = i64.load vp
  return v_cur
}}
}}
"#
    ));

    for (label, mode, eng) in engines(&m) {
        let hub = temen_runtime::DeclaredCapHub::new();
        let mut router = CapRouter::new();
        router.route_handle(temen_ir::cap_id::GUEST_IMPL_BASE, 100, hub.handler("ask"));
        let cfg = RunConfig {
            mode,
            caps: Arc::new(router),
            initial_grants: vec![
                temen_runtime::InitialGrant {
                    name: "ask".to_string(),
                    kind: temen_runtime::GrantKind::Host {
                        type_id: temen_ir::cap_id::GUEST_IMPL_BASE,
                        inner_handle: 100,
                    },
                },
                temen_runtime::InitialGrant {
                    name: "mem".to_string(),
                    kind: temen_runtime::GrantKind::AddressSpace {
                        base: 0,
                        size: 1 << 20,
                    },
                },
            ],
            declared_caps: Some(Arc::clone(&hub)),
            memory_size_log2: Some(20),
            ..RunConfig::default()
        };
        let mut sess = DomainSession::new(eng, cfg).expect("create DomainSession");

        // Frame 0: `begin_pump` maps [65536, 131072) via AddressSpace and writes seed = 100.
        let mut p0 = sess
            .begin_pump(0, &[100], Default::default())
            .expect("begin_pump frame 0");
        match p0.pump() {
            PumpStep::Done(out) => {
                assert_eq!(out.exit, ContextExit::Returned(vec![0]), "{label}");
            }
            _ => panic!("{label}: expected Done for frame 0"),
        }
        drop(p0);

        // Frame 1: `begin_pump` parks on DeclaredCapHub (`CapPark`), embedder answers +23,
        // guest updates grown heap [65536] from 100 -> 123.
        let mut p1 = sess
            .begin_pump(1, &[7], Default::default())
            .expect("begin_pump frame 1");
        match p1.pump() {
            PumpStep::CapPark { id } => {
                let req = hub.get(id).expect("parked request");
                assert_eq!(req.args, vec![7], "{label}");
                assert!(hub.provide_cap(id, 23, Some(&p1.waits())));
            }
            _ => panic!("{label}: expected CapPark for frame 1"),
        }
        match p1.pump() {
            PumpStep::Done(out) => {
                assert_eq!(out.exit, ContextExit::Returned(vec![123]), "{label}");
            }
            _ => panic!("{label}: expected Done for frame 1"),
        }
        drop(p1);

        // Frame 2: one-shot `call_export` observes the grown heap persisted across pumped frames!
        let r2 = sess
            .call_export("read_acc", &[])
            .expect("call_export frame 2");
        assert_eq!(r2.exit, ContextExit::Returned(vec![123]), "{label}");
    }
}
