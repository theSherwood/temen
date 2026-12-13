//! #2518 & #3319 — **a window smaller than one NULL guard is natively durable.**
//!
//! With canonical `FrameSnap` (#3319), zero runtime-private words live in guest memory, so an
//! 8 KiB (`memory 13`) window freezes and thaws cleanly on every engine with zero shadow arena
//! and zero bytes of guest memory touched by the runtime.

use std::sync::{
    atomic::{AtomicBool, Ordering},
    mpsc, Arc, Mutex,
};
use std::time::Duration;
use temen_ir::{cap_id, handles, Module};
use temen_kernel::{CapOutcome, ContextExit, ContextId, DomainControl, DomainId, GuestMem};
use temen_runtime::{
    compile_bytecode, compile_cranelift, decode_runtime_artifact, module_digest,
    run as run_runtime, thaw_with_args, CapHandler, GrantKind, InitialGrant, RunConfig, RunMode,
    StdPowerbox, STD_HANDLE_CLOCK,
};

const SIZE_LOG2: u8 = 13;
const WINDOW: usize = 1 << SIZE_LOG2;
const RESERVED_LOG2: u8 = 16;

#[derive(Clone, Copy, Debug)]
enum EngineKind {
    Bytecode,
    Cranelift,
}
const ENGINES: [EngineKind; 2] = [EngineKind::Bytecode, EngineKind::Cranelift];

struct FreezeOnClock {
    inner: Arc<StdPowerbox>,
    ctl: Mutex<Option<DomainControl>>,
    freeze: AtomicBool,
}

impl CapHandler for FreezeOnClock {
    fn call(
        &self,
        domain: DomainId,
        ctx: ContextId,
        handle: i32,
        type_id: u32,
        op: u32,
        args: &[i64],
        mem: Option<&dyn GuestMem>,
    ) -> CapOutcome {
        if type_id == cap_id::CLOCK && self.freeze.swap(false, Ordering::AcqRel) {
            if let Some(ref ctl) = *self.ctl.lock().unwrap() {
                ctl.trigger_freeze();
            }
        }
        self.inner.call(domain, ctx, handle, type_id, op, args, mem)
    }

    fn call_ex(
        &self,
        domain: DomainId,
        ctx: ContextId,
        handle: i32,
        type_id: u32,
        op: u32,
        args: &[i64],
        mem: Option<&dyn GuestMem>,
    ) -> temen_runtime::CapResult {
        if type_id == cap_id::CLOCK && self.freeze.swap(false, Ordering::AcqRel) {
            if let Some(ref ctl) = *self.ctl.lock().unwrap() {
                ctl.trigger_freeze();
            }
        }
        self.inner
            .call_ex(domain, ctx, handle, type_id, op, args, mem)
    }
}

fn clock_cfg(
    e: EngineKind,
    clock_start: i64,
    win: Option<Vec<u8>>,
    digest: Option<[u8; 32]>,
    freeze_on_clock: bool,
) -> RunConfig {
    let inner = StdPowerbox::new(Vec::new());
    inner.set_stepping_clock_ns(clock_start, 1);
    let pb = Arc::new(FreezeOnClock {
        inner,
        ctl: Mutex::new(None),
        freeze: AtomicBool::new(freeze_on_clock),
    });
    let pb_cb = Arc::clone(&pb);
    RunConfig {
        mode: match e {
            EngineKind::Bytecode => RunMode::Cooperative,
            EngineKind::Cranelift => RunMode::Parallel,
        },
        reserved_size_log2: Some(RESERVED_LOG2),
        init_mem: win,
        module_digest: digest,
        caps: pb,
        on_domain_created: Some(Arc::new(move |id, ctl| {
            if id == DomainId(0) {
                *pb_cb.ctl.lock().unwrap() = Some(ctl);
            }
        })),
        initial_grants: vec![InitialGrant {
            name: "clock".into(),
            kind: GrantKind::Host {
                type_id: cap_id::CLOCK,
                inner_handle: STD_HANDLE_CLOCK,
            },
        }],
        ..RunConfig::default()
    }
}

fn compile_for(e: EngineKind, m: &Module) -> temen_runtime::Engine {
    match e {
        EngineKind::Bytecode => compile_bytecode(m).expect("compile bytecode"),
        EngineKind::Cranelift => compile_cranelift(m).expect("compile cranelift"),
    }
}

fn run_one(
    e: EngineKind,
    m: &Module,
    clock_start: i64,
    win: Vec<u8>,
    digest: Option<[u8; 32]>,
    freeze_on_clock: bool,
) -> (Option<i64>, Vec<u8>, Option<Vec<u8>>) {
    let clk = handles::pack(0, 1) as i32 as i64;
    let out = run_runtime(
        compile_for(e, m),
        0,
        &[clk],
        clock_cfg(e, clock_start, Some(win), digest, freeze_on_clock),
    );
    let val = match out.exit {
        ContextExit::Returned(v) => v.first().copied(),
        other => panic!("{e:?}: unexpected exit {other:?}"),
    };
    let left = out
        .memory
        .as_ref()
        .expect("memory")
        .read_vec(0, WINDOW as u64)
        .expect("read 8 KiB window");
    (val, left, out.snapshot)
}

const NO_ARENA: &str = "memory 13
func (i32) -> (i64) {
block 0 (v0: i32) {
  vlo = i64.const 0
  vhi = i64.const 8184
  va = i64.const 5
  vb = i64.const 2
  i64.store vlo va
  i64.store vhi vb
  vx = i64.load vlo
  vy = i64.load vhi
  vr = i64.add vx vy
  return vr
  }
}
";

#[test]
fn a_module_without_an_arena_runs_under_a_durable_host_on_every_engine() {
    let m = temen_text::parse_module(NO_ARENA).expect("parse");
    temen_verify::verify_module(&m).expect("verify");
    for e in ENGINES {
        let (r, left, _) = run_one(e, &m, 0, vec![0u8; WINDOW], None, false);
        assert_eq!(r, Some(7), "{e:?}");
        assert_eq!(left.len(), WINDOW, "{e:?}");
        assert!(
            left[8..8184].iter().all(|&b| b == 0),
            "{e:?}: the run wrote only the guest's two words"
        );
    }
}

const NO_ARENA_LOOP: &str = "memory 13
func (i32) -> (i64) {
block 0 (v0: i32) {
  vz = i64.const 0
  br 1(vz)
  }
block 1 (vi: i64) {
  vone = i64.const 1
  vi2 = i64.add vi vone
  vlim = i64.const 2000000
  vmore = i64.ne vi2 vlim
  br_if vmore 1(vi2) 2(vi2)
  }
block 2 (vn: i64) {
  return vn
  }
}
";

#[test]
fn a_freeze_request_to_an_8k_loop_touches_zero_guest_bytes_and_thaws_cleanly() {
    let m = temen_text::parse_module(NO_ARENA_LOOP).expect("parse");
    temen_verify::verify_module(&m).expect("verify");
    for e in ENGINES {
        let (ctl_tx, ctl_rx) = mpsc::channel::<DomainControl>();
        let (done_tx, done_rx) = mpsc::channel();
        let req = std::thread::spawn(move || {
            if let Ok(ctl) = ctl_rx.recv_timeout(Duration::from_secs(30)) {
                ctl.request_freeze();
            }
            let _ = done_tx.send(());
        });
        let mut cfg = clock_cfg(e, 0, Some(vec![0u8; WINDOW]), None, false);
        cfg.on_domain_created = Some(Arc::new(move |_, ctl| {
            let _ = ctl_tx.send(ctl);
        }));
        let out = run_runtime(compile_for(e, &m), 0, &[0], cfg);
        let left = out
            .memory
            .as_ref()
            .expect("memory")
            .read_vec(0, WINDOW as u64)
            .expect("read window");
        assert!(left.iter().all(|&b| b == 0), "{e:?}: nothing was stored");
        if let Some(ref snap) = out.snapshot {
            let thawed = thaw_with_args(
                compile_for(e, &m),
                module_digest(&m),
                0,
                &[0],
                snap,
                clock_cfg(e, 0, None, None, false),
            )
            .expect("thaw un-instrumented FrameSnap");
            assert_eq!(
                thawed.exit,
                ContextExit::Returned(vec![2_000_000]),
                "{e:?}: thawed un-instrumented loop must finish cleanly"
            );
        } else {
            assert_eq!(
                out.exit,
                ContextExit::Returned(vec![2_000_000]),
                "{e:?}: expected clean completion or FrameSnap freeze"
            );
        }
        done_rx
            .recv_timeout(Duration::from_secs(60))
            .expect("freeze request thread completes");
        req.join().unwrap();
    }
}

const TWO_READS: &str = "memory 13
func (i32) -> (i64) {
block 0 (v0: i32) {
  va = i64.const 8
  vk = i64.const 42
  i64.store va vk
  v1 = call.cap 2 0 () -> (i64) v0 ()
  v2 = call.cap 2 0 () -> (i64) v0 ()
  v3 = i64.load va
  vm = i64.const 1000000
  v4 = i64.mul v3 vm
  vt = i64.const 1000
  v5 = i64.mul v1 vt
  v6 = i64.add v4 v5
  v7 = i64.add v6 v2
  return v7
  }
}
";

#[test]
fn an_8k_window_freezes_and_thaws_across_every_engine() {
    let m = temen_text::parse_module(TWO_READS).expect("parse");
    temen_verify::verify_module(&m).expect("verify");
    let digest = module_digest(&m);
    let fresh = vec![0u8; WINDOW];
    for e in ENGINES {
        assert_eq!(
            run_one(e, &m, 5, fresh.clone(), Some(digest), false).0,
            Some(42_005_006),
            "{e:?}"
        );
    }

    let mut artifacts = Vec::new();
    for e in ENGINES {
        let (_, snap, art) = run_one(e, &m, 5, fresh.clone(), Some(digest), true);
        assert_eq!(snap[8..16], 42i64.to_le_bytes(), "{e:?}: guest memory rode");
        assert!(
            snap[0..8].iter().all(|&b| b == 0) && snap[16..].iter().all(|&b| b == 0),
            "{e:?}: zero runtime-private words written into 8 KiB guest window"
        );
        let art = art.expect("snapshot captured");
        let dec = decode_runtime_artifact(&art).expect("decode 8 KiB artifact");
        assert!(dec.has_frames());
        artifacts.push((e, art));
    }

    let clk = handles::pack(0, 1) as i32 as i64;
    for (src, art) in &artifacts {
        for dst in ENGINES {
            // The clock goes on from where the freeze left it: one read was taken.
            let cfg = clock_cfg(dst, 6, None, Some(digest), false);
            let thawed = thaw_with_args(compile_for(dst, &m), digest, 0, &[clk], art, cfg)
                .expect("thaw restores and resumes");
            assert_eq!(
                thawed.exit,
                ContextExit::Returned(vec![42_005_006]),
                "{src:?} -> {dst:?}: the thaw reloads the frozen read"
            );
        }
    }
}
