//! §10.2 direct handoff + `#2852` deferred wake parity tests and compile-free throughput probe
//! (`#2490`, `#2852`, `#3169`).
//!
//! Run the compile-free marginal-latency probe in release mode:
//! `cargo test -p temen-runtime --release --test direct_handoff -- --ignored --nocapture`

#[path = "support/rec.rs"]
mod rec;

use std::time::Instant;

use temen_ir::{Module, SpawnRec};
use temen_kernel::{ContextExit, Limits};
use temen_runtime::{
    compile_bytecode, compile_cranelift, run, Engine, GrantKind, InitialGrant, RunConfig, RunMode,
};

fn parse(src: &str) -> Module {
    let m = temen_text::parse_module(src).expect("parse IR");
    temen_verify::verify_module(&m).expect("verify IR");
    m
}

#[derive(Clone, Copy, Debug)]
enum Lane {
    BytecodeCoop,
    BytecodeParallel,
    Cranelift,
}

const LANES: [Lane; 3] = [Lane::BytecodeCoop, Lane::BytecodeParallel, Lane::Cranelift];

fn compile_for(lane: Lane, m: &Module) -> Engine {
    match lane {
        Lane::BytecodeCoop | Lane::BytecodeParallel => compile_bytecode(m).expect("compile bc"),
        Lane::Cranelift => compile_cranelift(m).expect("compile cranelift"),
    }
}

fn run_with_child(
    lane: Lane,
    root_eng: &Engine,
    child_eng: &Engine,
    child_limits: Limits,
    handoff: bool,
) -> Vec<i64> {
    let mode = match lane {
        Lane::BytecodeCoop => RunMode::Cooperative,
        Lane::BytecodeParallel | Lane::Cranelift => RunMode::Parallel,
    };
    let cfg = RunConfig {
        mode,
        handoff,
        initial_grants: vec![
            InitialGrant {
                name: "vm".to_string(),
                kind: GrantKind::Instantiator,
            },
            InitialGrant {
                name: "budget".to_string(),
                kind: GrantKind::BudgetLimits(child_limits),
            },
            InitialGrant {
                name: "child".to_string(),
                kind: GrantKind::Module(child_eng.clone()),
            },
        ],
        ..RunConfig::default()
    };
    let out = run(root_eng.clone(), 0, &[], cfg);
    match out.exit {
        ContextExit::Returned(vals) => vals,
        other => panic!("{lane:?} handoff={handoff}: unexpected exit {other:?}"),
    }
}

/// Parent spawns a detached child server and calls `add(i, 1)` `n` times, then joins the child
/// and returns `(sum << 16) | served_count`.
fn parent_to_child_src(n: u64) -> String {
    format!(
        "\
memory 17
data 16384 \"vm\"
data 16400 \"budget\"
data 16416 \"child\"
type 0 func (i64, i64) -> (i64)
type 1 interface {{ add: 0 }}
export 0 interface \"adder\" 1 {{ add: 2 }}

func 0 () -> (i64) {{
block 0 () {{
  vp = i64.const 16384
  vl = i64.const 2
  vh = self.resolve vp vl
  vbp = i64.const 16400
  vbl = i64.const 6
  vb = self.resolve vbp vbl
  vcp = i64.const 16416
  vcl = i64.const 5
  vcm = self.resolve vcp vcl
  q0m = i64.const 17544
  i32.store q0m vcm
  q0b = i64.const 17548
  i32.store q0b vb
  q0a0 = i64.const 17536
  vch = call.cap 6 0 (i64) -> (i32) vh (q0a0)
  vexp = i64.const 0
  voffer = call.cap 6 5 (i32, i64) -> (i32) vh (vch, vexp)
  vi0 = i64.const 0
  vacc0 = i64.const 0
  br 1(vh, vch, voffer, vi0, vacc0)
}}
block 1 (vh1: i32, vch1: i32, voffer1: i32, vi: i64, vacc: i64) {{
  vone = i64.const 1
  vr = call.cap 268435456 0 (i64, i64) -> (i64) voffer1 (vi, vone)
  vacc2 = i64.add vacc vr
  vi2 = i64.add vi vone
  vn = i64.const {n}
  vcmp = i64.lt_s vi2 vn
  br_if vcmp 1(vh1, vch1, voffer1, vi2, vacc2) 2(vh1, vch1, vacc2)
}}
block 2 (vh2: i32, vch2: i32, vaccf: i64) {{
  vj_st, vj = call.cap 6 1 (i32) -> (i64, i64) vh2 (vch2)
  vsh = i64.const 16
  vhi = i64.shl vaccf vsh
  vres = i64.or vhi vj
  return vres
  }}
}}

func 1 (i64) -> (i64) {{
block 0 (v0: i64) {{
  vc0 = i64.const 0
  br 1(vc0)
}}
block 1 (vc: i64) {{
  vz = i32.const 0
  vs = svc.wait vz
  vc2 = i64.add vc vs
  vn = i64.const {n}
  vcmp = i64.lt_s vc2 vn
  br_if vcmp 1(vc2) 2(vc2)
}}
block 2 (vcf: i64) {{
  return vcf
  }}
}}

func 2 (i64, i64) -> (i64) {{
block 0 (va: i64, vb: i64) {{
  vs = i64.add va vb
  return vs
  }}
}}
{rec}",
        rec = rec::segment(17536, &SpawnRec::default()),
    )
}

/// #2490 / #2852: Parent->child direct handoff across `HANDOFF_WAKE_BOUND` (1024) matches queued
/// transport identically on Cooperative Bytecode, Parallel Bytecode, and Cranelift.
#[test]
fn parent_to_child_handoff_across_wake_bound_matches_queued() {
    let n = 2_500u64;
    let m = parse(&parent_to_child_src(n));
    let child = temen_ir::child_image_at(&m, 1).expect("child image");
    let expected_sum = (n * (n + 1) / 2) as i64;
    let want = (expected_sum << 16) | (n as i64);

    let limits = Limits {
        mem: 1 << 20,
        tasks: 8,
        ..Limits::default()
    };
    for lane in LANES {
        let root_eng = compile_for(lane, &m);
        let child_eng = compile_for(lane, &child);
        for handoff in [true, false] {
            let got = run_with_child(lane, &root_eng, &child_eng, limits, handoff);
            assert_eq!(got, vec![want], "{lane:?} handoff={handoff}");
        }
    }
}

/// #2852: Deferred wake MUST flush when the caller calls `Instantiator.poll(child)` in a busy
/// loop after a single call (`1 < HANDOFF_WAKE_BOUND`) without ever parking.
#[test]
fn deferred_wake_flushes_on_nonblocking_child_poll() {
    let src = format!(
        "\
memory 17
data 16384 \"vm\"
data 16400 \"budget\"
data 16416 \"child\"
type 0 func (i64, i64) -> (i64)
type 1 interface {{ add: 0 }}
export 0 interface \"adder\" 1 {{ add: 2 }}

func 0 () -> (i64) {{
block 0 () {{
  vp = i64.const 16384
  vl = i64.const 2
  vh = self.resolve vp vl
  vbp = i64.const 16400
  vbl = i64.const 6
  vb = self.resolve vbp vbl
  vcp = i64.const 16416
  vcl = i64.const 5
  vcm = self.resolve vcp vcl
  q0m = i64.const 17544
  i32.store q0m vcm
  q0b = i64.const 17548
  i32.store q0b vb
  q0a0 = i64.const 17536
  vch = call.cap 6 0 (i64) -> (i32) vh (q0a0)
  vexp = i64.const 0
  voffer = call.cap 6 5 (i32, i64) -> (i32) vh (vch, vexp)
  va = i64.const 40
  vb2 = i64.const 2
  vr = call.cap 268435456 0 (i64, i64) -> (i64) voffer (va, vb2)
  br 1(vh, vch, vr)
}}
block 1 (vh1: i32, vch1: i32, vr1: i64) {{
  vst = call.cap 6 2 (i32) -> (i64) vh1 (vch1)
  vzero = i64.const 0
  vrunning = i64.eq vst vzero
  br_if vrunning 1(vh1, vch1, vr1) 2(vh1, vch1, vr1)
}}
block 2 (vh2: i32, vch2: i32, vr2: i64) {{
  vj_st, vj = call.cap 6 1 (i32) -> (i64, i64) vh2 (vch2)
  vk = i64.const 100
  vm = i64.mul vr2 vk
  vs = i64.add vm vj
  return vs
  }}
}}

func 1 (i64) -> (i64) {{
block 0 (v0: i64) {{
  vz = i32.const 0
  vn = svc.wait vz
  return vn
  }}
}}

func 2 (i64, i64) -> (i64) {{
block 0 (va: i64, vb: i64) {{
  vs = i64.add va vb
  return vs
  }}
}}
{rec}",
        rec = rec::segment(17536, &SpawnRec::default()),
    );
    let m = parse(&src);
    let child = temen_ir::child_image_at(&m, 1).expect("child image");
    let limits = Limits {
        mem: 1 << 20,
        tasks: 8,
        ..Limits::default()
    };
    for lane in LANES {
        let root_eng = compile_for(lane, &m);
        let child_eng = compile_for(lane, &child);
        for handoff in [true, false] {
            let got = run_with_child(lane, &root_eng, &child_eng, limits, handoff);
            assert_eq!(got, vec![4201], "{lane:?} handoff={handoff}");
        }
    }
}

/// #2742 + #2852: Direct handoff preserves the serving vCPU's `vcpu.tls` independently from the
/// caller's `vcpu.tls`.
///
/// Server initializes `vcpu.tls = 5` and parks in `svc.wait` until 3 requests are served.
/// Caller initializes its own `vcpu.tls = 999` and invokes `bump(10)` 3 times (handler reads
/// `vcpu.tls`, adds 10, writes back, returns old value -> 5, 15, 25 -> sum 45).
/// Afterwards caller checks its own `vcpu.tls` is still `999`, and server returns `vcpu.tls` (`35`).
#[test]
fn direct_handoff_preserves_server_and_caller_vcpu_tls() {
    let src = format!(
        "\
memory 17
data 16384 \"vm\"
data 16400 \"budget\"
data 16416 \"child\"
type 0 func (i64) -> (i64)
type 1 interface {{ bump: 0 }}
export 0 interface \"tls\" 1 {{ bump: 2 }}

func 0 () -> (i64) {{
block 0 () {{
  vctls = i64.const 999
  vcpu.tls.set vctls
  vp = i64.const 16384
  vl = i64.const 2
  vh = self.resolve vp vl
  vbp = i64.const 16400
  vbl = i64.const 6
  vb = self.resolve vbp vbl
  vcp = i64.const 16416
  vcl = i64.const 5
  vcm = self.resolve vcp vcl
  q0m = i64.const 17544
  i32.store q0m vcm
  q0b = i64.const 17548
  i32.store q0b vb
  q0a0 = i64.const 17536
  vch = call.cap 6 0 (i64) -> (i32) vh (q0a0)
  vexp = i64.const 0
  voffer = call.cap 6 5 (i32, i64) -> (i32) vh (vch, vexp)
  vd = i64.const 10
  vr0 = call.cap 268435456 0 (i64) -> (i64) voffer (vd)
  vr1 = call.cap 268435456 0 (i64) -> (i64) voffer (vd)
  vr2 = call.cap 268435456 0 (i64) -> (i64) voffer (vd)
  vs01 = i64.add vr0 vr1
  vsum = i64.add vs01 vr2
  vmy = vcpu.tls.get
  vj_st, vj = call.cap 6 1 (i32) -> (i64, i64) vh (vch)
  vk1 = i64.const 1000000
  vk2 = i64.const 1000
  vp1 = i64.mul vmy vk1
  vp2 = i64.mul vsum vk2
  vp12 = i64.add vp1 vp2
  vres = i64.add vp12 vj
  return vres
  }}
}}

func 1 (i64) -> (i64) {{
block 0 (v0: i64) {{
  vfive = i64.const 5
  vcpu.tls.set vfive
  vc0 = i64.const 0
  br 1(vc0)
}}
block 1 (vc: i64) {{
  vz = i32.const 0
  vs = svc.wait vz
  vc2 = i64.add vc vs
  vthree = i64.const 3
  vcmp = i64.lt_s vc2 vthree
  br_if vcmp 1(vc2) 2()
}}
block 2 () {{
  vt = vcpu.tls.get
  return vt
  }}
}}

func 2 (i64) -> (i64) {{
block 0 (vd: i64) {{
  vold = vcpu.tls.get
  vnew = i64.add vold vd
  vcpu.tls.set vnew
  return vold
  }}
}}
{rec}",
        rec = rec::segment(17536, &SpawnRec::default()),
    );
    let m = parse(&src);
    let child = temen_ir::child_image_at(&m, 1).expect("child image");
    let limits = Limits {
        mem: 1 << 20,
        tasks: 8,
        ..Limits::default()
    };
    let want = 999 * 1_000_000 + 45 * 1_000 + 35;
    for lane in LANES {
        let root_eng = compile_for(lane, &m);
        let child_eng = compile_for(lane, &child);
        for handoff in [true, false] {
            let got = run_with_child(lane, &root_eng, &child_eng, limits, handoff);
            assert_eq!(got, vec![want], "{lane:?} handoff={handoff}");
        }
    }
}

/// #2490: Child->parent live offer calls take direct handoff into the parent's parked `svc.wait`
/// and match queued transport identically across all lanes.
#[test]
fn child_to_parent_handoff_matches_queued() {
    let n = 128u64;
    let src = format!(
        "\
memory 17
data 16384 \"vm\"
data 16400 \"budget\"
data 16416 \"child\"
data 16432 \"srv\"
type 0 func (i64, i64) -> (i64)
type 1 interface {{ add: 0 }}
export 0 interface \"adder\" 1 {{ add: 2 }}

func 0 () -> (i64) {{
block 0 () {{
  vp = i64.const 16384
  vl = i64.const 2
  vh = self.resolve vp vl
  vbp = i64.const 16400
  vbl = i64.const 6
  vb = self.resolve vbp vbl
  vcp = i64.const 16416
  vcl = i64.const 5
  vcm = self.resolve vcp vcl
  q0m = i64.const 17544
  i32.store q0m vcm
  q0b = i64.const 17548
  i32.store q0b vb
  vrec = i64.const 17472
  vname = i32.const 16432
  i32.store vrec vname
  vlen = i32.const 3
  i32.store vrec vlen offset=4
  vtag = i32.const {live_tag}
  i32.store vrec vtag offset=8
  vzero32 = i32.const 0
  i32.store vrec vzero32 offset=12
  q0a0 = i64.const 17536
  vch = call.cap 6 0 (i64) -> (i32) vh (q0a0)
  vc0 = i64.const 0
  br 1(vh, vch, vc0)
}}
block 1 (vh1: i32, vch1: i32, vc: i64) {{
  vz = i32.const 0
  vs = svc.wait vz
  vc2 = i64.add vc vs
  vn = i64.const {n}
  vcmp = i64.lt_s vc2 vn
  br_if vcmp 1(vh1, vch1, vc2) 2(vh1, vch1, vc2)
}}
block 2 (vh2: i32, vch2: i32, vcf: i64) {{
  vj_st, vj = call.cap 6 1 (i32) -> (i64, i64) vh2 (vch2)
  vk = i64.const 1000
  vm = i64.mul vj vk
  vres = i64.add vm vcf
  return vres
  }}
}}

func 1 (i64) -> (i64) {{
block 0 (v0: i64) {{
  vp = i64.const 16432
  vl = i64.const 3
  vsrv = self.resolve vp vl
  vi0 = i64.const 0
  vacc0 = i64.const 0
  br 1(vsrv, vi0, vacc0)
}}
block 1 (vsrv1: i32, vi: i64, vacc: i64) {{
  vone = i64.const 1
  vr = call.cap 268435456 0 (i64, i64) -> (i64) vsrv1 (vi, vone)
  vacc2 = i64.add vacc vr
  vi2 = i64.add vi vone
  vn = i64.const {n}
  vcmp = i64.lt_s vi2 vn
  br_if vcmp 1(vsrv1, vi2, vacc2) 2(vacc2)
}}
block 2 (vaccf: i64) {{
  return vaccf
  }}
}}

func 2 (i64, i64) -> (i64) {{
block 0 (va: i64, vb: i64) {{
  vs = i64.add va vb
  return vs
  }}
}}
{rec}",
        live_tag = temen_ir::GRANT_SERVE_LIVE_TAG as i32,
        rec = rec::segment(
            17536,
            &SpawnRec {
                grants_ptr: 17472,
                grants_n: 1,
                ..SpawnRec::default()
            }
        ),
    );
    let m = parse(&src);
    let child = temen_ir::child_image_at(&m, 1).expect("child image");
    let limits = Limits {
        mem: 1 << 20,
        tasks: 8,
        ..Limits::default()
    };
    let expected_sum = (n * (n + 1) / 2) as i64;
    let want = expected_sum * 1000 + (n as i64);
    for lane in LANES {
        let root_eng = compile_for(lane, &m);
        let child_eng = compile_for(lane, &child);
        for handoff in [true, false] {
            let got = run_with_child(lane, &root_eng, &child_eng, limits, handoff);
            assert_eq!(got, vec![want], "{lane:?} handoff={handoff}");
        }
    }
}

/// #2490: Child demand-page faults take direct handoff into the parent pager's parked `svc.wait`
/// and match queued transport identically across all lanes.
#[test]
fn child_demand_paging_handoff_matches_queued() {
    // Stride by 16 KiB so each iteration faults a distinct OS page on both 4 KiB (Linux/Windows)
    // and 16 KiB (Apple Silicon macOS) hosts.
    let pages = 8u64;
    let src = format!(
        "\
memory 19
data 16384 \"vm\"
data 16400 \"budget\"
data 16416 \"child\"
type 0 func (i64) -> (i64)
type 1 interface {{ page: 0 }}
export 0 interface \"pager\" 1 {{ page: 2 }}

func 0 () -> (i64) {{
block 0 () {{
  vp = i64.const 16384
  vl = i64.const 2
  vh = self.resolve vp vl
  vbp = i64.const 16400
  vbl = i64.const 6
  vb = self.resolve vbp vbl
  vcp = i64.const 16416
  vcl = i64.const 5
  vcm = self.resolve vcp vcl
  q0m = i64.const 17544
  i32.store q0m vcm
  q0b = i64.const 17548
  i32.store q0b vb
  q0a0 = i64.const 17536
  vch = call.cap 6 0 (i64) -> (i32) vh (q0a0)
  vc0 = i64.const 0
  br 1(vh, vch, vc0)
}}
block 1 (vh1: i32, vch1: i32, vc: i64) {{
  vz = i32.const 0
  vs = svc.wait vz
  vc2 = i64.add vc vs
  vn = i64.const {pages}
  vcmp = i64.lt_s vc2 vn
  br_if vcmp 1(vh1, vch1, vc2) 2(vh1, vch1, vc2)
}}
block 2 (vh2: i32, vch2: i32, vcf: i64) {{
  vj_st, vj = call.cap 6 1 (i32) -> (i64, i64) vh2 (vch2)
  vk = i64.const 1000
  vm = i64.mul vj vk
  vres = i64.add vm vcf
  return vres
  }}
}}

func 1 (i64) -> (i64) {{
block 0 (v0: i64) {{
  vi0 = i64.const 0
  vacc0 = i64.const 0
  br 1(vi0, vacc0)
}}
block 1 (vi: i64, vacc: i64) {{
  vbase = i64.const 16384
  vpg = i64.const 16384
  voff = i64.mul vi vpg
  vaddr = i64.add vbase voff
  vval = i64.load vaddr
  vacc2 = i64.add vacc vval
  vone = i64.const 1
  vi2 = i64.add vi vone
  vn = i64.const {pages}
  vcmp = i64.lt_s vi2 vn
  br_if vcmp 1(vi2, vacc2) 2(vacc2)
}}
block 2 (vaccf: i64) {{
  return vaccf
  }}
}}

func 2 (i64) -> (i64) {{
block 0 (vaddr: i64) {{
  vbuf = i64.const 262144
  vpg = i64.const 16384
  vpnum = i64.div_u vaddr vpg
  i64.store vbuf vpnum
  return vbuf
  }}
}}
{rec}",
        rec = rec::segment(
            17536,
            &SpawnRec {
                pager: 0,
                ..SpawnRec::default()
            }
        ),
    );
    let m = parse(&src);
    let child = temen_ir::child_image_at(&m, 1).expect("child image");
    let limits = Limits {
        mem: 1 << 22,
        tasks: 8,
        ..Limits::default()
    };
    // Child reads 16 KiB-aligned slots 1..=8 (16384..=131072): sum = 36.
    let expected_sum: i64 = (1..=(pages as i64)).sum();
    let want = expected_sum * 1000 + (pages as i64);
    for lane in LANES {
        let root_eng = compile_for(lane, &m);
        let child_eng = compile_for(lane, &child);
        for handoff in [true, false] {
            let got = run_with_child(lane, &root_eng, &child_eng, limits, handoff);
            assert_eq!(got, vec![want], "{lane:?} handoff={handoff}");
        }
    }
}

/// Invariant 3 & 9: Direct handoff burns the *callee's* fuel budget, not the caller's. A server
/// with a tiny fuel budget runs out of fuel mid-handler -> server domain ends (`OutOfFuel`),
/// caller receives `CAP_REVOKED` (`-EBADF`), and caller finishes normally under both `handoff: true`
/// and `handoff: false`.
#[test]
fn direct_handoff_burns_callee_fuel_and_isolates_caller() {
    let src = format!(
        "\
memory 17
data 16384 \"vm\"
data 16400 \"budget\"
data 16416 \"child\"
type 0 func (i64) -> (i64)
type 1 interface {{ spin: 0 }}
export 0 interface \"spinner\" 1 {{ spin: 2 }}

func 0 () -> (i64) {{
block 0 () {{
  vp = i64.const 16384
  vl = i64.const 2
  vh = self.resolve vp vl
  vbp = i64.const 16400
  vbl = i64.const 6
  vb = self.resolve vbp vbl
  vcp = i64.const 16416
  vcl = i64.const 5
  vcm = self.resolve vcp vcl
  q0m = i64.const 17544
  i32.store q0m vcm
  q0b = i64.const 17548
  i32.store q0b vb
  q0a0 = i64.const 17536
  vch = call.cap 6 0 (i64) -> (i32) vh (q0a0)
  vexp = i64.const 0
  voffer = call.cap 6 5 (i32, i64) -> (i32) vh (vch, vexp)
  vn = i64.const 50000
  vr = call.cap 268435456 0 (i64) -> (i64) voffer (vn)
  vj_st, vj = call.cap 6 1 (i32) -> (i64, i64) vh (vch)
  vk = i64.const 1000
  vm = i64.mul vr vk
  vres = i64.add vm vj_st
  return vres
  }}
}}

func 1 (i64) -> (i64) {{
block 0 (v0: i64) {{
  vz = i32.const 0
  vn = svc.wait vz
  return vn
  }}
}}

func 2 (i64) -> (i64) {{
block 0 (vn: i64) {{
  br 1(vn)
}}
block 1 (vk: i64) {{
  vone = i64.const 1
  vk2 = i64.sub vk vone
  vzero = i64.const 0
  vmore = i64.gt_s vk2 vzero
  br_if vmore 1(vk2) 2(vk2)
}}
block 2 (vr: i64) {{
  return vr
  }}
}}
{rec}",
        rec = rec::segment(17536, &SpawnRec::default()),
    );
    let m = parse(&src);
    let child = temen_ir::child_image_at(&m, 1).expect("child image");
    let limits = Limits {
        fuel: 5_000,
        mem: 1 << 20,
        tasks: 8,
        ..Limits::default()
    };
    for lane in LANES {
        let root_eng = compile_for(lane, &m);
        let child_eng = compile_for(lane, &child);
        let on = run_with_child(lane, &root_eng, &child_eng, limits, true);
        let off = run_with_child(lane, &root_eng, &child_eng, limits, false);
        // Caller received CAP_REVOKED (-EBADF = -9) and child exited with trap status (> 0).
        assert_eq!(on, off, "{lane:?}: handoff-on must match handoff-off");
        assert!(
            on[0] < 0,
            "{lane:?}: expected negative CAP_REVOKED encoding, got {on:?}"
        );
    }
}

/// Compile-free marginal-latency probe (`#2490`, `#2852`, `#3169`): compiles root & child ONCE,
/// then measures `N=20_000` live-offer round-trips for both `handoff: true` and `handoff: false`
/// across Bytecode Coop, Bytecode Parallel, and Cranelift.
#[test]
#[ignore = "perf probe — run in release with --ignored --nocapture"]
fn handoff_vs_queued_probe() {
    let n = 20_000u64;
    let m = parse(&parent_to_child_src(n));
    let child = temen_ir::child_image_at(&m, 1).expect("child image");
    let expected_sum = (n * (n + 1) / 2) as i64;
    let want = (expected_sum << 16) | (n as i64);
    let limits = Limits {
        mem: 1 << 20,
        tasks: 8,
        ..Limits::default()
    };

    println!("\ncompile-free live-offer probe — {n} requests (pre-compiled once):");
    for lane in LANES {
        let root_eng = compile_for(lane, &m);
        let child_eng = compile_for(lane, &child);
        for handoff in [true, false] {
            let got = run_with_child(lane, &root_eng, &child_eng, limits, handoff);
            assert_eq!(got, vec![want]);
            let mut best = f64::INFINITY;
            for _ in 0..3 {
                let t = Instant::now();
                let got = run_with_child(lane, &root_eng, &child_eng, limits, handoff);
                let elapsed = t.elapsed().as_nanos() as f64;
                assert_eq!(got, vec![want]);
                best = best.min(elapsed);
            }
            println!(
                "  {lane:?} handoff={handoff:<5}: {:.0} ns/req  (total {:.2} ms)",
                best / n as f64,
                best / 1e6,
            );
        }
    }
}
