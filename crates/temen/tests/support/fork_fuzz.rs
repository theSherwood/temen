//! Shared fork **differential** harness (FORK.md §9 / OPS_PARITY.md `clone_caller`/`reap`).
//!
//! Native fork runs on `temen-runtime` across both schedulers (`RunMode::Cooperative` and
//! `RunMode::Parallel`). This harness builds the `SRC_TWIN` fork topology with **fuzz-chosen
//! reply / reaped-status values** and asserts the cooperative and parallel schedulers agree on
//! the observable result — the return value plus the *sorted* shared-stdout multiset (and match
//! the expected return-twice semantics). Order-independence is deliberate: fork's post-return twin
//! ordering is unspecified (INVARIANTS.md #6 "post-teardown sibling effects are unspecified"), so
//! only the multiset is a semantic fact.
//!
//! Driven by the `fork_diff` libFuzzer target and a stable seed-sweep test (`fork_fuzz.rs`).
#![allow(dead_code)]

#[path = "../../../temen-runtime/tests/support/rec.rs"]
mod rec;

use std::sync::Arc;
use temen_ir::{cap_id, handles, SpawnRec};
use temen_kernel::{ContextExit, Limits};
use temen_runtime::{
    compile_bytecode, run, GrantKind, InitialGrant, RunConfig, RunMode, StdPowerbox,
    STD_HANDLE_STDOUT,
};

/// The `SRC_TWIN` topology with the two reply constants tokenized: a manager spawns a server + a
/// guest, the guest `fork()`s (`clone_caller(__RO__, __RT__)`), the twin runs over a private window +
/// duplicated powerbox, both copies write their reply to the shared stdout, and the parent `wait`s
/// the twin (`reap`). Returns the original's reply (`__RO__`).
const TEMPLATE: &str = r#"
memory 18
type 0 func (i64) -> (i64)
type 1 interface { fork: 0, wait: 0 }
export 0 interface "svc" 1 { fork: 2, wait: 3 }
data 16684 "svc"
data 16694 "o"
func (i32, i32, i32, i32, i32) -> (i64) {
block 0 (v0: i32, vout: i32, vbud: i32, vsm: i32, vcm: i32) {
  qsm = i64.const 17544
  i32.store qsm vsm
  q1b = i64.const 17548
  i32.store q1b vbud
  q1p = i64.const 17536
  vs = call.cap 6 17 (i64) -> (i32) v0 (q1p)
  vz0 = i64.const 0
  vcap = call.cap 6 14 (i32, i64) -> (i32) v0 (vs, vz0)
  va0 = i64.const 16640
  vnp = i32.const 16684
  i32.store va0 vnp
  va1 = i64.const 16644
  vnl = i32.const 3
  i32.store va1 vnl
  va2 = i64.const 16648
  i32.store va2 vcap
  va3 = i64.const 16656
  vnp2 = i32.const 16694
  i32.store va3 vnp2
  va4 = i64.const 16660
  vnl2 = i32.const 1
  i32.store va4 vnl2
  va5 = i64.const 16664
  i32.store va5 vout
  qcm = i64.const 17672
  i32.store qcm vcm
  q2b = i64.const 17676
  i32.store q2b vbud
  q2p = i64.const 17664
  vc = call.cap 6 17 (i64) -> (i32) v0 (q2p)
  vjc_st, vjc = call.cap 6 1 (i32) -> (i64, i64) v0 (vc)
  return vjc
  }
}
func (i64) -> (i64) {
block 0 (v0: i64) {
  br 1()
  }
block 1 () {
  vz = i32.const 0
  vn = call.cap 4294967295 10 () -> (i64) vz ()
  br 1()
  }
}
func (i64) -> (i64) {
block 0 (vx: i64) {
  vz = i32.const 0
  vro = i64.const __RO__
  vrt = i64.const __RT__
  vt = call.cap 4294967295 11 (i64, i64) -> (i64) vz (vro, vrt)
  return vt
  }
}
func (i64) -> (i64) {
block 0 (vpid: i64) {
  vz = i32.const 0
  vt = call.cap 4294967295 12 (i64) -> (i64) vz (vpid)
  return vt
  }
}
func (i64) -> (i64) {
block 0 (v0: i64) {
  vp0 = i64.const 16684
  vl3 = i64.const 3
  vhsvc = self.resolve vp0 vl3
  vp8 = i64.const 16694
  vl1 = i64.const 1
  vho = self.resolve vp8 vl1
  br 1(vhsvc, vho)
  }
block 1 (vhsvc: i32, vho: i32) {
  varg = i64.const 7
  vr = call.cap 268435456 0 (i64) -> (i64) vhsvc (varg)
  v200 = i64.const __RT__
  vistwin = i64.eq vr v200
  br_if vistwin 4(vr, vho) 2(vr, vhsvc, vho)
  }
block 2 (vr: i64, vhsvc: i32, vho: i32) {
  vpid3 = i64.const 3
  vstatus = call.cap 268435456 1 (i64) -> (i64) vhsvc (vpid3)
  veagain = i64.const -11
  viseagain = i64.eq vstatus veagain
  br_if viseagain 2(vr, vhsvc, vho) 3(vr, vstatus, vhsvc, vho)
  }
block 3 (vr: i64, vstatus: i64, vhsvc: i32, vho: i32) {
  vechild = i64.const -10
  visechild = i64.eq vstatus vechild
  br_if visechild 1(vhsvc, vho) 4(vr, vho)
  }
block 4 (vr: i64, vho: i32) {
  vp16 = i64.const 17408
  i64.store vp16 vr
  vlen = i64.const 8
  vw = call.cap 0 1 (i64, i64) -> (i64) vho (vp16, vlen)
  return vr
  }
}
"#;

/// Two **distinct** reply values, kept clear of the reap sentinels (`-EAGAIN` = -11, `-ECHILD` = -10)
/// the caller's retry/detection logic keys on — otherwise the *guest's* control flow (not the fork
/// substrate) would diverge, which is not what this differential is testing. The twin is detected by
/// `reply == __RT__`, so `__RO__ != __RT__` is required.
fn params(data: &[u8]) -> (i64, i64) {
    let rd = |o: usize| {
        let mut b = [0u8; 8];
        for (i, slot) in b.iter_mut().enumerate() {
            *slot = data.get(o + i).copied().unwrap_or(0);
        }
        i64::from_le_bytes(b)
    };
    let ro = rd(0);
    let mut rt = rd(8);
    while rt == ro || rt == -10 || rt == -11 {
        rt = rt.wrapping_add(1);
    }
    (ro, rt)
}

fn build(ro: i64, rt: i64) -> Option<Arc<temen_ir::Module>> {
    // The spawn records, both detached and paid from the root's budget: S at 17536, and C at 17664,
    // granted `"svc"` and `"o"` by the list at 16640. Each runs a child image of the program
    // (#2219): S of func 1, C of func 4, the root's last two arguments.
    let caller = SpawnRec {
        grants_ptr: 16640,
        grants_n: 2,
        ..SpawnRec::default()
    };
    let src = TEMPLATE
        .replace("__RO__", &ro.to_string())
        .replace("__RT__", &rt.to_string())
        + &rec::segment(17536, &SpawnRec::default())
        + &rec::segment(17664, &caller);
    let m = temen_text::parse_module(&src).ok()?;
    temen_verify::verify_module(&m).ok()?;
    Some(Arc::new(m))
}

fn sorted_i64(bytes: &[u8]) -> Vec<i64> {
    let mut v: Vec<i64> = bytes
        .chunks_exact(8)
        .map(|c| i64::from_le_bytes(c.try_into().unwrap()))
        .collect();
    v.sort_unstable();
    v
}

/// A run's observable: its exit outcome plus the sorted shared-stdout multiset.
type Observed = (ContextExit, Vec<i64>);

fn observe(m: &Arc<temen_ir::Module>, mode: RunMode) -> Observed {
    let std_pb = StdPowerbox::new(Vec::new());
    let eng_root = compile_bytecode(m).expect("compile root");
    let eng_s = compile_bytecode(&temen_ir::child_image_at(m, 1).expect("server child image"))
        .expect("compile server child");
    let eng_c = compile_bytecode(&temen_ir::child_image_at(m, 4).expect("caller child image"))
        .expect("compile caller child");

    let initial_grants = vec![
        InitialGrant {
            name: "inst".into(),
            kind: GrantKind::Instantiator,
        },
        InitialGrant {
            name: "stdout".into(),
            kind: GrantKind::Host {
                type_id: cap_id::STREAM,
                inner_handle: STD_HANDLE_STDOUT,
            },
        },
        InitialGrant {
            name: "budget".into(),
            kind: GrantKind::BudgetLimits(Limits {
                mem: 64 << 20,
                ..Limits::default()
            }),
        },
        InitialGrant {
            name: "mod_s".into(),
            kind: GrantKind::Module(eng_s),
        },
        InitialGrant {
            name: "mod_c".into(),
            kind: GrantKind::Module(eng_c),
        },
    ];
    let args: Vec<i64> = (0..5)
        .map(|slot| i64::from(handles::pack(slot as u32, 1)))
        .collect();
    let cfg = RunConfig {
        mode,
        limits: Limits {
            fuel: 40_000_000,
            ..Limits::default()
        },
        caps: Arc::clone(&std_pb) as _,
        initial_grants,
        ..RunConfig::default()
    };
    let out = run(eng_root, 0, &args, cfg);
    (out.exit, sorted_i64(&std_pb.stdout()))
}

/// One differential iteration: build the fork topology for the fuzz-chosen replies, run it on
/// `RunMode::Cooperative` and `RunMode::Parallel`, and assert they agree (and match the expected
/// observable).
pub fn fuzz_one(data: &[u8]) {
    let (ro, rt) = params(data);
    let Some(m) = build(ro, rt) else { return };

    let (coop_res, coop_out) = observe(&m, RunMode::Cooperative);
    let (par_res, par_out) = observe(&m, RunMode::Parallel);

    assert_eq!(
        coop_res, par_res,
        "fork result diverged (replies {ro}/{rt}): cooperative {coop_res:?} vs parallel {par_res:?}"
    );
    assert_eq!(
        coop_out, par_out,
        "fork stdout diverged (replies {ro}/{rt})"
    );

    // Sanity (catches a both-schedulers-wrong regression): the original resumed past `fork()` with
    // `reply_orig`, and both replies reached the shared sink — return-twice.
    assert_eq!(
        coop_res,
        ContextExit::Returned(vec![ro]),
        "the original resumes with reply_orig ({ro})"
    );
    let mut want = [ro, rt];
    want.sort_unstable();
    assert_eq!(
        coop_out,
        want.to_vec(),
        "both copies wrote their reply ({ro}/{rt})"
    );
}
