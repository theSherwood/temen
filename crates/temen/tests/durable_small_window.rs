//! #2518 — **a window smaller than one NULL guard is durable.** The freeze word, the quiesce flag and
//! the two arm countdowns live in context 0's region header, inside the arena the module declares
//! (INVARIANTS.md #16), not at an offset the substrate fixes. So an 8 KiB window that declares an arena
//! freezes and thaws on every engine. A module that declares none has no control words: a durable
//! host runs it, and no engine reads or writes a word for it.

use std::sync::{mpsc, Arc};
use std::time::Duration;
use temen_durable::{
    init_durable_window, read_state, read_thaw_state, transform_module_assume_confined,
    write_state, STATE_NORMAL, STATE_UNWINDING,
};
use temen_ir::durable_abi::ShadowArena;
use temen_ir::{cap_id, handles, Module};
use temen_kernel::{ContextExit, DomainControl};
use temen_runtime::{
    compile_bytecode, compile_cranelift, module_digest, run as run_runtime, thaw_with_args,
    GrantKind, InitialGrant, RunConfig, RunMode, StdPowerbox, STD_HANDLE_CLOCK,
};

const SIZE_LOG2: u8 = 13;
const WINDOW: usize = 1 << SIZE_LOG2;
/// The reservation: past the window, so the old read at `mem_base + 16384` would have faulted on
/// every host rather than reading whatever the process had mapped there.
const RESERVED_LOG2: u8 = 16;
/// The top half of the window; the guest keeps the bottom half.
const ARENA: ShadowArena = ShadowArena::new(4096, 8192);

#[derive(Clone, Copy, Debug)]
enum EngineKind {
    Bytecode,
    Cranelift,
}
const ENGINES: [EngineKind; 2] = [EngineKind::Bytecode, EngineKind::Cranelift];

fn clock_cfg(
    e: EngineKind,
    clock_start: i64,
    win: Option<Vec<u8>>,
    digest: Option<[u8; 32]>,
) -> RunConfig {
    let pb = StdPowerbox::new(Vec::new());
    pb.set_stepping_clock_ns(clock_start, 1);
    RunConfig {
        mode: match e {
            EngineKind::Bytecode => RunMode::Cooperative,
            EngineKind::Cranelift => RunMode::Parallel,
        },
        reserved_size_log2: Some(RESERVED_LOG2),
        init_mem: win,
        module_digest: digest,
        caps: pb,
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
) -> (i64, Vec<u8>, Option<Vec<u8>>) {
    let clk = handles::pack(0, 1) as i32 as i64;
    let out = run_runtime(
        compile_for(e, m),
        0,
        &[clk],
        clock_cfg(e, clock_start, Some(win), digest),
    );
    let val = match out.exit {
        ContextExit::Returned(v) => v[0],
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

/// A module with nothing to instrument, so no arena: it stores to the first and last words of its
/// window, which has no NULL guard below 16 KiB, and returns their sum.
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
        let (r, left, _) = run_one(e, &m, 0, vec![0u8; WINDOW], None);
        assert_eq!(r, 7, "{e:?}");
        assert_eq!(left.len(), WINDOW, "{e:?}");
        assert!(
            left[8..8184].iter().all(|&b| b == 0),
            "{e:?}: the run wrote only the guest's two words"
        );
    }
}

/// As [`NO_ARENA`], but it loops long enough for a controller thread to reach it.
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

/// A freeze request reaches a run whose window has no freeze word. The request stores nowhere in
/// the guest window, and the run finishes as if it had not been asked.
#[test]
fn a_freeze_request_to_a_run_without_an_arena_lands_nowhere() {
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
        let mut cfg = clock_cfg(e, 0, Some(vec![0u8; WINDOW]), None);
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
            // Phase 2 (#3318): un-instrumented Bytecode freezes via host-captured `TAG_FRAMES`
            // without touching a single byte of the guest window, and thaws cleanly to completion.
            let thawed = temen_runtime::thaw_with_args(
                compile_for(e, &m),
                temen_runtime::module_digest(&m),
                0,
                &[0],
                snap,
                clock_cfg(e, 0, None, None),
            )
            .expect("thaw un-instrumented FrameSnap");
            assert_eq!(
                thawed.exit,
                ContextExit::Returned(vec![2_000_000]),
                "{e:?}: thawed un-instrumented loop must finish cleanly"
            );
        } else {
            assert!(
                matches!(
                    out.exit,
                    ContextExit::Returned(ref v) if v == &[2_000_000]
                ) || out.exit == ContextExit::Trapped(temen_kernel::Trap::OutOfFuel),
                "{e:?}: expected clean completion, FrameSnap freeze, or OutOfFuel refusal, got {:?}",
                out.exit
            );
        }
        done_rx
            .recv_timeout(Duration::from_secs(60))
            .expect("freeze request thread completes");
        req.join().unwrap();
    }
}

/// Stores `42` in guest memory, then reads the clock twice; the first read is live across the second.
/// Answers `42·10⁶ + first·10³ + second`.
const TWO_READS: &str = "memory 13 shadow 4096 8192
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

/// An 8 KiB window declaring the arena `[4096, 8192)` freezes at its first clock read on each engine
/// to one byte-identical artifact, which thaws on each engine to the uninterrupted answer: the frozen
/// read reloads rather than re-issues.
#[test]
fn an_8k_window_freezes_and_thaws_across_every_engine() {
    let m = temen_text::parse_module(TWO_READS).expect("parse");
    let inst = transform_module_assume_confined(&m).expect("the arena fits the window");
    temen_verify::verify_module(&inst).expect("verify");
    let digest = module_digest(&inst);
    let fresh = init_durable_window(WINDOW, ARENA);
    for e in ENGINES {
        assert_eq!(
            run_one(e, &inst, 5, fresh.clone(), Some(digest)).0,
            42_005_006,
            "{e:?}"
        );
    }

    let mut frozen = fresh.clone();
    write_state(&mut frozen, ARENA, STATE_UNWINDING);
    let mut artifacts = Vec::new();
    for e in ENGINES {
        let (_, snap, art) = run_one(e, &inst, 5, frozen.clone(), Some(digest));
        assert_eq!(read_state(&snap, ARENA), STATE_UNWINDING, "{e:?}");
        assert_eq!(snap[8..16], 42i64.to_le_bytes(), "{e:?}: guest memory rode");
        let art = art.expect("snapshot captured");
        artifacts.push((e, art));
    }
    assert_eq!(
        artifacts[0].1, artifacts[1].1,
        "bytecode and Cranelift produce byte-identical 8 KiB freeze artifacts"
    );

    let clk = handles::pack(0, 1) as i32 as i64;
    for e in ENGINES {
        // The clock goes on from where the freeze left it: one read was taken.
        let cfg = clock_cfg(e, 6, None, Some(digest));
        let thawed = thaw_with_args(
            compile_for(e, &inst),
            digest,
            0,
            &[clk],
            &artifacts[0].1,
            cfg,
        )
        .expect("thaw restores and resumes");
        assert_eq!(
            thawed.exit,
            ContextExit::Returned(vec![42_005_006]),
            "{e:?}: the thaw reloads the frozen read"
        );
        let left = thawed
            .memory
            .as_ref()
            .expect("memory")
            .read_vec(0, WINDOW as u64)
            .expect("read thawed window");
        assert_eq!(read_state(&left, ARENA), STATE_NORMAL, "{e:?}");
        assert_eq!(read_thaw_state(&left, ARENA, 0), STATE_NORMAL, "{e:?}");
    }
}
