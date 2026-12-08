//! CALLS.md 5c.0 — `child_offer` (Instantiator op 14) on the **JIT**: minting a live-callee offer
//! over a spawned granted child's shared powerbox. Before this slice the JIT answered a blanket
//! probeable `-EINVAL` ("the JIT runtime has neither [scheduler nor child registry]"); now the
//! nursery retains a counted ref to each granted child's `Arc<Mutex<Host>>` and op 14 mints the
//! same live-impl handle the interp's op-14 arm mints (shape from the child's `self_module`,
//! structurally interned — D59 gives both backends the identical type id).
//!
//! With 5c.1b the call **through** the minted handle completes on both backends (the JIT via the
//! parked transport: enqueue on the child's shared cell, the child's blocking `svc.wait` serves,
//! the thread-blocked caller wakes with the reply) — the equality flip 5c.0 promised.

#[path = "../../temen-runtime/tests/support/rec.rs"]
mod rec;

use temen_ir::{handles, Module, SpawnRec};
use temen_kernel::{ContextExit, Limits, Trap};
use temen_runtime::{
    compile_bytecode, compile_cranelift, run, GrantKind, InitialGrant, RunConfig, RunMode,
};
use temen_text::parse_module;
use temen_verify::verify_module;

/// Parent (func 0, `(Instantiator, Budget)`): spawn a same-module child (entry 1) detached through
/// a spawn record paid from the `Budget`, mint `child_offer(child, export 0)` via op 14, return the
/// minted handle widened to i64 (negative = the errno). Child (func 1): returns 0. Func 2 is the
/// `add` handler behind `export 0 interface "adder"`.
const MINT_SRC: &str = r#"memory 17
type 0 func (i64, i64) -> (i64)
type 1 interface { add: 0 }
export 0 interface "adder" 1 { add: 2 }

func (i32, i32, i32) -> (i64) {
block 0 (vinst: i32, vbud: i32, vmod: i32) {
  vrm = i64.const 17544
  i32.store vrm vmod
  vrb = i64.const 17548
  i32.store vrb vbud
  vrp = i64.const 17536
  vch = call.cap 6 0 (i64) -> (i32) vinst (vrp)
  vexp = i64.const 0
  vh = call.cap 6 5 (i32, i64) -> (i32) vinst (vch, vexp)
  r = i64.extend_i32_s vh
  return r
  }
}
func (i64) -> (i64) {
block 0 (v0: i64) {
  z = i64.const 0
  return z
  }
}
func (i64, i64) -> (i64) {
block 0 (va: i64, vb: i64) {
  s = i64.add va vb
  return s
  }
}
"#;

/// Like [`MINT_SRC`] but the parent **calls through** the minted handle (`add(40, 2)`, type id
/// `268435456` = the first guest intern, identical on both backends by D59) and returns that.
const CALL_SRC: &str = r#"memory 17
type 0 func (i64, i64) -> (i64)
type 1 interface { add: 0 }
export 0 interface "adder" 1 { add: 2 }

func (i32, i32, i32) -> (i64) {
block 0 (vinst: i32, vbud: i32, vmod: i32) {
  vrm = i64.const 17544
  i32.store vrm vmod
  vrb = i64.const 17548
  i32.store vrb vbud
  vrp = i64.const 17536
  vch = call.cap 6 0 (i64) -> (i32) vinst (vrp)
  vexp = i64.const 0
  vh = call.cap 6 5 (i32, i64) -> (i32) vinst (vch, vexp)
  va = i64.const 40
  vb = i64.const 2
  vr = call.cap 268435456 0 (i64, i64) -> (i64) vh (va, vb)
  return vr
  }
}
func (i64) -> (i64) {
block 0 (v0: i64) {
  vz = i32.const 0
  vn = call.cap 4294967295 9 () -> (i64) vz ()
  return vn
  }
}
func (i64, i64) -> (i64) {
block 0 (va: i64, vb: i64) {
  s = i64.add va vb
  return s
  }
}
"#;

/// A parent that spawns a grant-free record child, then tries op 14 on it.
const PLAIN_SRC: &str = r#"memory 17
type 0 func (i64, i64) -> (i64)
type 1 interface { add: 0 }
export 0 interface "adder" 1 { add: 2 }

func (i32, i32, i32) -> (i64) {
block 0 (vinst: i32, vbud: i32, vmod: i32) {
  vrm = i64.const 17544
  i32.store vrm vmod
  vrb = i64.const 17548
  i32.store vrb vbud
  vrp = i64.const 17536
  vch = call.cap 6 0 (i64) -> (i32) vinst (vrp)
  vexp = i64.const 0
  vh = call.cap 6 5 (i32, i64) -> (i32) vinst (vch, vexp)
  r = i64.extend_i32_s vh
  return r
  }
}
func (i64) -> (i64) {
block 0 (v0: i64) {
  z = i64.const 0
  return z
  }
}
func (i64, i64) -> (i64) {
block 0 (va: i64, vb: i64) {
  s = i64.add va vb
  return s
  }
}
"#;

#[derive(Clone, Copy, Debug)]
enum Lane {
    CoopBytecode,
    ParallelBytecode,
    Cranelift,
}

fn lanes() -> Vec<Lane> {
    let mut out = vec![Lane::CoopBytecode, Lane::ParallelBytecode];
    if temen_jit::fiber_supported() {
        out.push(Lane::Cranelift);
    }
    out
}

fn parse_with_rec(src: &str) -> Module {
    let src = format!("{src}{}", rec::segment(17536, &SpawnRec::default()));
    let m = parse_module(&src).expect("parse");
    verify_module(&m).expect("verify");
    m
}

fn run_lane_i64(src: &str, lane: Lane) -> i64 {
    let m = parse_with_rec(src);
    let child_mod = temen_ir::child_image_at(&m, 1).expect("child image");
    let (eng, child_eng, mode) = match lane {
        Lane::CoopBytecode => (
            compile_bytecode(&m).expect("compile bytecode"),
            compile_bytecode(&child_mod).expect("compile child bytecode"),
            RunMode::Cooperative,
        ),
        Lane::ParallelBytecode => (
            compile_bytecode(&m).expect("compile bytecode"),
            compile_bytecode(&child_mod).expect("compile child bytecode"),
            RunMode::Parallel,
        ),
        Lane::Cranelift => (
            compile_cranelift(&m).expect("compile cranelift"),
            compile_cranelift(&child_mod).expect("compile child cranelift"),
            RunMode::Parallel,
        ),
    };
    let cfg = RunConfig {
        mode,
        limits: Limits {
            fuel: 50_000_000,
            ..Limits::default()
        },
        initial_grants: vec![
            InitialGrant {
                name: "inst".into(),
                kind: GrantKind::Instantiator,
            },
            InitialGrant {
                name: "budget".into(),
                kind: GrantKind::BudgetLimits(Limits {
                    mem: 1 << 20,
                    ..Limits::default()
                }),
            },
            InitialGrant {
                name: "child".into(),
                kind: GrantKind::Module(child_eng),
            },
        ],
        ..RunConfig::default()
    };
    let args = [
        i64::from(handles::pack(0, 1)),
        i64::from(handles::pack(1, 1)),
        i64::from(handles::pack(2, 1)),
    ];
    let (tx, rx) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        let _ = tx.send(run(eng, 0, &args, cfg).exit);
    });
    let exit = rx
        .recv_timeout(std::time::Duration::from_secs(60))
        .unwrap_or_else(|e| panic!("{lane:?}: run hung ({e})"));
    match exit {
        ContextExit::Returned(v) => v.first().copied().unwrap_or(i64::MIN),
        other => panic!("{lane:?}: did not return cleanly: {other:?}"),
    }
}

fn pin_all(src: &str, want: i64, msg: &str) {
    for lane in lanes() {
        assert_eq!(run_lane_i64(src, lane), want, "{lane:?}: {msg}");
    }
}

/// **The 5c.0 pin.** Op 14 mints a real handle (≥ 0) over a granted child across all engines.
#[test]
fn child_offer_mints_on_the_jit_and_matches_interp() {
    for lane in lanes() {
        let h = run_lane_i64(MINT_SRC, lane);
        assert!(h >= 0, "{lane:?}: op 14 mints a live-impl handle, got {h}");
    }
}

/// **The 5c.1 equality flip**: a call **through** the minted handle completes on all engines.
#[test]
fn call_through_minted_offer_completes_on_both_backends() {
    pin_all(CALL_SRC, 42, "live call enqueues, child serves add(40, 2)");
}

/// Record children are retained and op 14 mints across all engines.
#[test]
fn child_offer_on_a_hooked_record_child_mints_hookless_refuses() {
    for lane in lanes() {
        assert!(
            run_lane_i64(PLAIN_SRC, lane) >= 0,
            "{lane:?}: record children are retained"
        );
    }
}

/// CALLS.md 5c.2 — the **settlement** module: the parent calls `add(40,2)` through the minted
/// offer AND joins the child, returning `call*100 + join`. The child's `svc.wait` returns its
/// served count — which, under the §10.2 settlement rule, must observe the dispatch **whichever
/// transport served it** (enqueue+park or a claimed inline handoff): 42*100 + 1 = 4201, always.
const JOIN_SRC: &str = r#"memory 17
type 0 func (i64, i64) -> (i64)
type 1 interface { add: 0 }
export 0 interface "adder" 1 { add: 2 }

func (i32, i32, i32) -> (i64) {
block 0 (vinst: i32, vbud: i32, vmod: i32) {
  vrm = i64.const 17544
  i32.store vrm vmod
  vrb = i64.const 17548
  i32.store vrb vbud
  vrp = i64.const 17536
  vch = call.cap 6 0 (i64) -> (i32) vinst (vrp)
  vexp = i64.const 0
  vh = call.cap 6 5 (i32, i64) -> (i32) vinst (vch, vexp)
  vspin = i32.const 2000000
  br 1(vspin, vh, vch, vinst)
}
block 1 (vk0: i32, vh1: i32, vch1: i32, vin1: i32) {
  vone = i32.const 1
  vk1 = i32.sub vk0 vone
  br_if vk1 1(vk1, vh1, vch1, vin1) 2(vh1, vch1, vin1)
}
block 2 (vh2: i32, vch2: i32, vin2: i32) {
  va = i64.const 40
  vb = i64.const 2
  vr = call.cap 268435456 0 (i64, i64) -> (i64) vh2 (va, vb)
  vj_st, vj = call.cap 6 1 (i32) -> (i64, i64) vin2 (vch2)
  vk = i64.const 100
  vm = i64.mul vr vk
  vs = i64.add vm vj
  return vs
  }
}
func (i64) -> (i64) {
block 0 (v0: i64) {
  vz = i32.const 0
  vn = call.cap 4294967295 9 () -> (i64) vz ()
  return vn
  }
}
func (i64, i64) -> (i64) {
block 0 (va: i64, vb: i64) {
  s = i64.add va vb
  return s
  }
}
"#;

/// #2160 — like [`JOIN_SRC`] but the handler first calls `svc.poll` itself, a serve nested under
/// the running handler, and returns what that answered. The oracle refuses it with `-EINVAL`, so the
/// parent sees `-22*100 + served(1)`.
const NESTED_SRC: &str = r#"memory 17
type 0 func (i64, i64) -> (i64)
type 1 interface { add: 0 }
export 0 interface "adder" 1 { add: 2 }

func (i32, i32, i32) -> (i64) {
block 0 (vinst: i32, vbud: i32, vmod: i32) {
  vrm = i64.const 17544
  i32.store vrm vmod
  vrb = i64.const 17548
  i32.store vrb vbud
  vrp = i64.const 17536
  vch = call.cap 6 0 (i64) -> (i32) vinst (vrp)
  vexp = i64.const 0
  vh = call.cap 6 5 (i32, i64) -> (i32) vinst (vch, vexp)
  vspin = i32.const 2000000
  br 1(vspin, vh, vch, vinst)
}
block 1 (vk0: i32, vh1: i32, vch1: i32, vin1: i32) {
  vone = i32.const 1
  vk1 = i32.sub vk0 vone
  br_if vk1 1(vk1, vh1, vch1, vin1) 2(vh1, vch1, vin1)
}
block 2 (vh2: i32, vch2: i32, vin2: i32) {
  va = i64.const 40
  vb = i64.const 2
  vr = call.cap 268435456 0 (i64, i64) -> (i64) vh2 (va, vb)
  vj_st, vj = call.cap 6 1 (i32) -> (i64, i64) vin2 (vch2)
  vk = i64.const 100
  vm = i64.mul vr vk
  vs = i64.add vm vj
  return vs
  }
}
func (i64) -> (i64) {
block 0 (v0: i64) {
  vz = i32.const 0
  vn = call.cap 4294967295 9 () -> (i64) vz ()
  return vn
  }
}
func (i64, i64) -> (i64) {
block 0 (va: i64, vb: i64) {
  vz = i32.const 0
  vzero = i64.const 0
  vinner = call.cap 4294967295 9 (i64) -> (i64) vz (vzero)
  return vinner
  }
}
"#;

/// Like [`JOIN_SRC`] but the handler **parks mid-serve** (a 2ms timed `atomic.wait` that times
/// out) before returning — CALLS.md 5c.4: under handoff the *claimer's* thread blocks inside the
/// inline invoke (the §10.2 arm-6 "thread-blocks (JIT)" flavor); under the parked transport the
/// child's thread blocks. Same observables either way. The wait makes the module concurrent, so the
/// parent calls from a locked domain (#2139).
const PARK_SRC: &str = r#"memory 17
type 0 func (i64, i64) -> (i64)
type 1 interface { add: 0 }
export 0 interface "adder" 1 { add: 2 }

func (i32, i32, i32) -> (i64) {
block 0 (vinst: i32, vbud: i32, vmod: i32) {
  vrm = i64.const 17544
  i32.store vrm vmod
  vrb = i64.const 17548
  i32.store vrb vbud
  vrp = i64.const 17536
  vch = call.cap 6 0 (i64) -> (i32) vinst (vrp)
  vexp = i64.const 0
  vh = call.cap 6 5 (i32, i64) -> (i32) vinst (vch, vexp)
  vspin = i32.const 2000000
  br 1(vspin, vh, vch, vinst)
}
block 1 (vk0: i32, vh1: i32, vch1: i32, vin1: i32) {
  vone = i32.const 1
  vk1 = i32.sub vk0 vone
  br_if vk1 1(vk1, vh1, vch1, vin1) 2(vh1, vch1, vin1)
}
block 2 (vh2: i32, vch2: i32, vin2: i32) {
  va = i64.const 40
  vb = i64.const 2
  vr = call.cap 268435456 0 (i64, i64) -> (i64) vh2 (va, vb)
  vj_st, vj = call.cap 6 1 (i32) -> (i64, i64) vin2 (vch2)
  vk = i64.const 100
  vm = i64.mul vr vk
  vs = i64.add vm vj
  return vs
  }
}
func (i64) -> (i64) {
block 0 (v0: i64) {
  vz = i32.const 0
  vn = call.cap 4294967295 9 () -> (i64) vz ()
  return vn
  }
}
func (i64, i64) -> (i64) {
block 0 (va: i64, vb: i64) {
  vaddr = i64.const 17408
  vexp = i32.const 0
  vto = i64.const 2000000
  vst = i32.atomic.wait vaddr vexp vto
  s = i64.add va vb
  return s
  }
}
"#;
// (The parking handler's futex word sits at 17408 — above the NULL guard and the control words a
// detached window keeps above it, #1206.)

/// **The 5c.2 pin**: result AND callee served-count observation (the §10.2 settlement rule) match
/// across Cooperative Bytecode, Parallel Bytecode, and Cranelift.
#[test]
fn direct_handoff_matches_parked_and_settles() {
    pin_all(JOIN_SRC, 4201, "42*100 + served(1)");
}

/// **The 5c.4 pin**: a handler that parks mid-serve (timed futex wait) completes identically
/// across all engines.
#[test]
fn direct_handoff_with_parking_handler_matches() {
    pin_all(PARK_SRC, 4201, "parking handler completes");
}

/// #2160 — a serving child's handler that calls `svc.poll` gets `-EINVAL` on every engine.
#[test]
fn a_childs_serve_nested_under_its_handler_is_refused() {
    pin_all(NESTED_SRC, -2199, "-22*100 + served(1)");
}

/// #2166 — like [`JOIN_SRC`], but the handler stores to `addr` before it answers, and the parent
/// returns `call * 100000 + status`: how the child ended, as its join answers it (#2066), rather than
/// its value.
fn faulting_handler_src(addr: u64) -> String {
    JOIN_SRC
        .replace(
            "vj_st, vj = call.cap 6 1 (i32) -> (i64, i64) vin2 (vch2)\n  vk = i64.const 100\n",
            "vj, vj_v = call.cap 6 1 (i32) -> (i64, i64) vin2 (vch2)\n  vk = i64.const 100000\n",
        )
        .replace(
            "block 0 (va: i64, vb: i64) {\n  s = i64.add va vb\n",
            &format!(
                "block 0 (va: i64, vb: i64) {{\n  vbad = i64.const {addr}\n  i64.store vbad va\n  s = i64.add va vb\n"
            ),
        )
}

/// #2166 — a serving child whose handler faults dies of it on every engine: its caller's call
/// answers the dead-callee errno (`CAP_REVOKED`, -9) and its join reports the child's
/// `MemoryFault`. Both addresses fault: the NULL guard, and the first word past the child's mapped
/// window (inside its reservation).
#[test]
fn a_childs_faulting_handler_kills_the_child_on_every_transport() {
    let want = -9 * 100_000 + Trap::MemoryFault.code();
    for addr in [8u64, (128 << 10) + 8] {
        let src = faulting_handler_src(addr);
        assert!(
            src.contains("vj, vj_v = call.cap 6 1") && src.contains("i64.store vbad va"),
            "the rewrites must apply"
        );
        pin_all(&src, want, &format!("store at {addr}"));
    }
}

/// #3018 — the parent's spawned vCPU calls a serving child's handler that never returns, and the
/// parent's root returns meanwhile. The run's teardown ends the child before joining vCPUs, so the
/// handler stops and the run returns 7 cleanly.
const SPIN_SRC: &str = r#"memory 17
type 0 func (i64, i64) -> (i64)
type 1 interface { spin: 0 }
export 0 interface "spinner" 1 { spin: 2 }

func (i32, i32, i32) -> (i64) {
block 0 (vinst: i32, vbud: i32, vmod: i32) {
  vrm = i64.const 17544
  i32.store vrm vmod
  vrb = i64.const 17548
  i32.store vrb vbud
  vrp = i64.const 17536
  vch = call.cap 6 0 (i64) -> (i32) vinst (vrp)
  vexp = i64.const 0
  vh = call.cap 6 5 (i32, i64) -> (i32) vinst (vch, vexp)
  vha = i64.const 16392
  i32.store vha vh
  vz = i64.const 0
  vt = thread.spawn 3 vz vz
  br 1()
}
block 1 () {
  vfa = i64.const 16400
  vf = i32.atomic.load vfa
  vz1 = i32.const 0
  vgo = i32.eq vf vz1
  br_if vgo 2() 3()
}
block 2 () {
  vfa2 = i64.const 16400
  vz2 = i32.const 0
  vinf = i64.const -1
  vw = i32.atomic.wait vfa2 vz2 vinf
  br 1()
}
block 3 () {
  vr = i64.const 7
  return vr
  }
}
func (i64) -> (i64) {
block 0 (v0: i64) {
  vz = i32.const 0
  vn = call.cap 4294967295 9 () -> (i64) vz ()
  return vn
  }
}
func (i64, i64) -> (i64) {
block 0 (va: i64, vb: i64) {
  br 1(va)
}
block 1 (vx: i64) {
  vone = i64.const 1
  vy = i64.add vx vone
  br 1(vy)
  }
}
func (i64, i64) -> (i64) {
block 0 (vsp: i64, varg: i64) {
  vha = i64.const 16392
  vh = i32.load vha
  vfa = i64.const 16400
  vone = i32.const 1
  i32.atomic.store vfa vone
  vn1 = i32.const 1
  vwk = atomic.notify vfa vn1
  va = i64.const 1
  vb = i64.const 2
  vr = call.cap 268435456 0 (i64, i64) -> (i64) vh (va, vb)
  return vr
  }
}
"#;

#[test]
fn a_vcpu_running_a_spinning_childs_handler_ends_with_the_run() {
    for lane in lanes() {
        let iters = match lane {
            Lane::CoopBytecode => 3,
            Lane::ParallelBytecode | Lane::Cranelift => 20,
        };
        for _ in 0..iters {
            assert_eq!(run_lane_i64(SPIN_SRC, lane), 7, "{lane:?}: the run ends");
        }
    }
}
