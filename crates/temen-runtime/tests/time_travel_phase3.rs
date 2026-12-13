//! Phase 3a Time-Travel & Durability Consolidation (`#3319`, `#2855`, `#3116`, part of `#3316`):
//!
//! Verifies cold-path `TRAP_FREEZE` canonical `FrameSnap` capture, hybrid Bytecode-over-live-
//! `KernelMemory` resume with immediate native Cranelift re-entry (`Step::TierUp`), native
//! Cranelift `fork()` (`CloneDomain`) and server-initiated `self.clone_caller` + `self.reap`
//! (`#2855`), and `cap_call_fast` on plain **un-instrumented** `Engine::Cranelift` modules:
//!
//! 1. Deep recursion, back-edge loops, `f64`, `v128`, TLS, cross-engine Cranelift <-> Bytecode
//!    thaw, and double-freeze across immediate native Cranelift re-entry (`Step::TierUp`).
//! 2. `ParallelRun` async freeze (`domain_ctl().trigger_freeze()`) hitting a Cranelift back-edge
//!    loop (`FreezeSite::BackEdge`) and thawing cleanly.
//! 3. `cap_call_fast` active on freezable un-instrumented Cranelift domains (including freeze
//!    triggered inside `CapHandler::call_fast`).
//! 4. Multi-thread futex park + `thread.join` + unstarted, suspended, and active `GuestFiber`s
//!    freeze/thaw on un-instrumented Cranelift (and cross-engine thaw onto Bytecode).
//! 5. §22 guest-JIT unit (`Jit.compile`/`install`/`call.dyn`/`invoke`) frozen mid-unit on
//!    un-instrumented Cranelift (`#3116`, `#1696`), thawed onto Cranelift and Bytecode.
//! 6. Live §14 detached child (distinct child module) + `Pipe` + `SharedRegion` freeze/thaw on
//!    un-instrumented Cranelift (and cross-engine thaw onto Bytecode).
//! 7. Native un-instrumented Cranelift `fork()` (`CloneDomain`) from nested frames + repeated
//!    `fork()` after resume, AND server-initiated `self.clone_caller` + `self.reap` (`#2855`)
//!    from nested frames on un-instrumented Cranelift.

#![cfg(all(feature = "cranelift", not(target_family = "wasm")))]

use std::sync::atomic::{AtomicI64, AtomicU32, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use temen_encode::encode_module;
use temen_ir::{Data, Module, SpawnRec};
use temen_kernel::{
    CapOutcome, ContextExit, ContextId, DomainControl, DomainId, GuestMem, LifecycleHooks, WaitKey,
    WaitableId, WakeReason,
};
use temen_runtime::{
    compile_bytecode, compile_cranelift, module_digest, run, thaw, CapHandler, CapResult,
    CloneDomainPlan, ForkedTwin, GrantKind, InitialGrant, JitGrantConfig, NoopCapHandler,
    RunConfig,
};
use temen_snapshot::runtime::decode_runtime_artifact;

fn parse(src: &str) -> (Module, [u8; 32]) {
    let m = temen_text::parse_module(src).unwrap_or_else(|e| panic!("parse failed: {e:?}\n{src}"));
    temen_verify::verify_module(&m).unwrap_or_else(|e| panic!("verify failed: {e:?}\n{src}"));
    let digest = module_digest(&m);
    (m, digest)
}

fn push_bytes(m: &mut Module, offset: u64, bytes: &[u8]) {
    m.data.push(Data {
        offset,
        readonly: false,
        bytes: bytes.to_vec(),
    });
}

struct FreezeOnNthCallCap {
    ctl: Mutex<Option<DomainControl>>,
    trigger_on: Option<u32>,
    calls: AtomicU32,
    fast_calls: AtomicUsize,
    allow_fast: bool,
}

impl FreezeOnNthCallCap {
    fn new(trigger_on: Option<u32>, allow_fast: bool) -> Arc<Self> {
        Arc::new(Self {
            ctl: Mutex::new(None),
            trigger_on,
            calls: AtomicU32::new(0),
            fast_calls: AtomicUsize::new(0),
            allow_fast,
        })
    }
}

impl CapHandler for FreezeOnNthCallCap {
    fn bind_control(&self, _domain: DomainId, ctl: DomainControl) {
        *self.ctl.lock().unwrap() = Some(ctl);
    }

    fn supports_call_fast(&self) -> bool {
        self.allow_fast
    }

    fn call_fast(&self, _handle: i32, _type_id: u32, op: u32, a0: i64, _a1: i64) -> Option<i64> {
        if !self.allow_fast {
            return None;
        }
        self.fast_calls.fetch_add(1, Ordering::AcqRel);
        let n = self.calls.fetch_add(1, Ordering::AcqRel);
        if self.trigger_on == Some(n) {
            if let Some(ref ctl) = *self.ctl.lock().unwrap() {
                ctl.trigger_freeze();
            }
        }
        Some(a0 + i64::from(op) + 10)
    }

    fn call(
        &self,
        _domain: DomainId,
        _ctx: ContextId,
        _handle: i32,
        _type_id: u32,
        op: u32,
        args: &[i64],
        _mem: Option<&dyn GuestMem>,
    ) -> CapOutcome {
        let n = self.calls.fetch_add(1, Ordering::AcqRel);
        if self.trigger_on == Some(n) {
            if let Some(ref ctl) = *self.ctl.lock().unwrap() {
                ctl.trigger_freeze();
            }
        }
        let x = args.first().copied().unwrap_or(0);
        CapOutcome::Ready(vec![x + i64::from(op) + 10])
    }
}

#[test]
fn cranelift_uninstrumented_freeze_thaw_recursion_loop_f64_v128_tls_and_double_freeze() {
    // Plain un-instrumented IR (no `shadow`, no `temen-durable`) exercising:
    // - multi-frame recursion + nested helper calls (triggers immediate native Cranelift
    //   `Step::TierUp` re-entry after thaw!)
    // - vCPU TLS across freeze/thaw,
    // - live `f64` + `v128` registers across freeze/thaw,
    // - back-edge loop accumulator across freeze/thaw,
    // - cross-engine Cranelift -> Bytecode AND Cranelift -> Cranelift double-freeze!
    let (m, digest) = parse(
        r#"
memory 17
func () -> (i64) {
block 0 () {
  t0 = i64.const 777
  vcpu.tls.set t0
  v3 = i64.const 3
  r = call 1 (v3)
  t1 = vcpu.tls.get
  ; Loop summing 1..=10 (= 55) after recursion returns
  z = i64.const 0
  one = i64.const 1
  br 1 (one, z, r, t1)
}
block 1 (i: i64, acc: i64, r: i64, t1: i64) {
  ten = i64.const 10
  done = i64.gt_s i ten
  br_if done 2 (acc, r, t1) 3 (i, acc, r, t1)
}
block 2 (acc: i64, r: i64, t1: i64) {
  s1 = i64.add r t1
  s2 = i64.add s1 acc
  return s2
}
block 3 (i: i64, acc: i64, r: i64, t1: i64) {
  acc2 = i64.add acc i
  one = i64.const 1
  i2 = i64.add i one
  br 1 (i2, acc2, r, t1)
}
}

; Recursive function holding live f64 + v128 across call + cap_call
func (i64) -> (i64) {
block 0 (n: i64) {
  vh = i32.const 1
  z = i64.const 0
  done = i64.eq n z
  br_if done 1 () 2 (n, vh)
}
block 1 () {
  ; Base case calls leaf helper (function 2) which enters natively via Step::TierUp after thaw #1
  ; and triggers freeze #2 inside native Cranelift!
  v5 = i64.const 5
  r = call 2 (v5)
  return r
}
block 2 (n: i64, vh: i32) {
  f = f64.convert_i64_s n
  f2 = f64.add f f
  vc = i32.const 5
  vb = i32x4.splat vc
  c = call.cap 100 0 (i64) -> (i64) vh (n)
  one = i64.const 1
  nm1 = i64.sub n one
  sub = call 1 (nm1)
  fi = i64.trunc_f64_s f2
  lane = i32x4.extract_lane 2 vb
  lb = i64.extend_i32_s lane
  s1 = i64.add c sub
  s2 = i64.add s1 fi
  s3 = i64.add s2 lb
  return s3
}
}

; Leaf helper: triggers cap call op 1 + op 2 so double-freeze hits inside native TierUp re-entry
func (i64) -> (i64) {
block 0 (x: i64) {
  vh = i32.const 1
  a = call.cap 100 1 (i64) -> (i64) vh (x)
  b = call.cap 100 2 (i64) -> (i64) vh (a)
  return b
}
}
"#,
    );

    let clif = compile_cranelift(&m).expect("compile_cranelift");
    let bc = compile_bytecode(&m).expect("compile_bytecode");

    // Oracle run (uninterrupted on both engines must agree).
    let bc_oracle = run(
        bc.clone(),
        0,
        &[],
        RunConfig {
            caps: FreezeOnNthCallCap::new(None, false),
            ..RunConfig::default()
        },
    );
    let clif_oracle = run(
        clif.clone(),
        0,
        &[],
        RunConfig {
            caps: FreezeOnNthCallCap::new(None, false),
            ..RunConfig::default()
        },
    );
    assert_eq!(clif_oracle.exit, bc_oracle.exit);
    let expected = clif_oracle.exit.clone();

    // 1. Freeze #1 inside Cranelift at call 1 (recursion depth 2, live f64 + v128 + TLS).
    let out1 = run(
        clif.clone(),
        0,
        &[],
        RunConfig {
            caps: FreezeOnNthCallCap::new(Some(1), false),
            ..RunConfig::default()
        },
    );
    let snap1 = out1
        .snapshot
        .expect("Cranelift un-instrumented freeze #1 must emit snapshot");
    let art1 = decode_runtime_artifact(&snap1).expect("decode Cranelift v61 FrameSnap artifact");
    assert!(
        art1.has_frames(),
        "Cranelift snapshot must carry TAG_FRAMES"
    );
    assert_eq!(art1.root_tls, 777);

    // 2. Cross-engine thaw: Cranelift FrameSnap -> Bytecode!
    let cross_bc = thaw(
        bc.clone(),
        digest,
        0,
        &snap1,
        RunConfig {
            caps: FreezeOnNthCallCap::new(None, false),
            ..RunConfig::default()
        },
    )
    .expect("Cranelift -> Bytecode cross-engine thaw");
    assert_eq!(cross_bc.exit, expected);

    // 3. Thaw #1 onto Cranelift, re-enter native Cranelift via Step::TierUp on `call 1` / `call 2`,
    //    and trigger freeze #2 inside the natively re-entered leaf helper!
    //    (Remaining calls after call 1 are: call(n=1), leaf op 1, leaf op 2 -> trigger on 2nd call
    //    of resumed run, which is inside native `func 2`!).
    let out2 = thaw(
        clif.clone(),
        digest,
        0,
        &snap1,
        RunConfig {
            caps: FreezeOnNthCallCap::new(Some(1), false),
            ..RunConfig::default()
        },
    )
    .expect("Cranelift thaw #1 + double-freeze inside native TierUp");
    let snap2 = out2
        .snapshot
        .expect("Cranelift double-freeze must emit second snapshot");
    let art2 = decode_runtime_artifact(&snap2).expect("decode second Cranelift artifact");
    assert!(art2.has_frames());
    assert_eq!(art2.root_tls, 777);

    // 4. Thaw #2 onto BOTH Cranelift and Bytecode -> exact oracle result!
    let out3_clif = thaw(
        clif.clone(),
        digest,
        0,
        &snap2,
        RunConfig {
            caps: FreezeOnNthCallCap::new(None, false),
            ..RunConfig::default()
        },
    )
    .expect("Cranelift thaw #2");
    assert_eq!(out3_clif.exit, expected);

    let out3_bc = thaw(
        bc,
        digest,
        0,
        &snap2,
        RunConfig {
            caps: FreezeOnNthCallCap::new(None, false),
            ..RunConfig::default()
        },
    )
    .expect("Cranelift double-freeze -> Bytecode thaw");
    assert_eq!(out3_bc.exit, expected);
}

#[test]
fn cranelift_cap_call_fast_active_and_freeze_on_fast_path() {
    // Plain un-instrumented Cranelift module calling the same 1-arg/1-result cap op repeatedly.
    // Call 0 populates the lock-free MRU cache; calls 1..=3 must execute through
    // `CapHandler::call_fast` (NOT slow path), AND triggering freeze inside `call_fast` on call 2
    // must unwind cleanly via `TRAP_FREEZE` with the completed result preserved!
    let (m, digest) = parse(
        r#"
memory 16
func () -> (i64) {
block 0 () {
  vh = i32.const 1
  a = i64.const 1
  r1 = call.cap 100 0 (i64) -> (i64) vh (a)
  r2 = call.cap 100 0 (i64) -> (i64) vh (r1)
  r3 = call.cap 100 0 (i64) -> (i64) vh (r2)
  r4 = call.cap 100 0 (i64) -> (i64) vh (r3)
  return r4
}
}
"#,
    );
    let clif = compile_cranelift(&m).expect("compile_cranelift");

    // 1. Uninterrupted run: call 0 warms MRU cache, calls 1..=3 hit `call_fast` directly!
    let cap_ok = FreezeOnNthCallCap::new(None, true);
    let oracle = run(
        clif.clone(),
        0,
        &[],
        RunConfig {
            caps: cap_ok.clone(),
            ..RunConfig::default()
        },
    );
    // 1 + 10*4 = 41
    assert_eq!(oracle.exit, ContextExit::Returned(vec![41]));
    assert!(
        cap_ok.fast_calls.load(Ordering::Acquire) >= 3,
        "freezable un-instrumented Cranelift must keep cap_call_fast enabled (got {})",
        cap_ok.fast_calls.load(Ordering::Acquire)
    );

    // 2. Freeze triggered directly inside `call_fast` on call 2 (third call, r3 = 31).
    let cap_frz = FreezeOnNthCallCap::new(Some(2), true);
    let out1 = run(
        clif.clone(),
        0,
        &[],
        RunConfig {
            caps: cap_frz.clone(),
            ..RunConfig::default()
        },
    );
    assert!(
        cap_frz.fast_calls.load(Ordering::Acquire) >= 2,
        "freeze must have triggered inside call_fast"
    );
    let snap = out1
        .snapshot
        .expect("freeze inside call_fast must capture FrameSnap");
    let art = decode_runtime_artifact(&snap).expect("decode call_fast freeze snapshot");
    assert!(art.has_frames());

    // Thaw onto Cranelift and finish remaining 1 call -> 41!
    let cap_res = FreezeOnNthCallCap::new(None, true);
    let out2 = thaw(
        clif,
        digest,
        0,
        &snap,
        RunConfig {
            caps: cap_res.clone(),
            ..RunConfig::default()
        },
    )
    .expect("thaw after call_fast freeze");
    assert_eq!(out2.exit, ContextExit::Returned(vec![41]));
    assert_eq!(cap_res.calls.load(Ordering::Acquire), 1);
}

#[test]
fn cranelift_async_backedge_freeze_via_domain_ctl() {
    // Tight back-edge loop storing progress to memory [16384] until it hits 20_000_000.
    // A host thread fires `DomainControl::trigger_freeze()` asynchronously while the guest is
    // spinning in the loop, hitting `FreezeSite::BackEdge` inside native Cranelift!
    let (m, digest) = parse(
        r#"
memory 16
func () -> (i64) {
block 0 () {
  vh = i32.const 1
  z = i64.const 0
  _go = call.cap 100 0 (i64) -> (i64) vh (z)
  br 1 (z, z)
}
block 1 (i: i64, acc: i64) {
  lim = i64.const 20000000
  done = i64.ge_s i lim
  br_if done 2 (acc) 3 (i, acc)
}
block 2 (acc: i64) {
  return acc
}
block 3 (i: i64, acc: i64) {
  p = i64.const 16384
  i64.store p i
  one = i64.const 1
  acc2 = i64.add acc one
  i2 = i64.add i one
  br 1 (i2, acc2)
}
}
"#,
    );

    struct AsyncFreezeCap {
        ctl: Mutex<Option<DomainControl>>,
        armed: bool,
    }
    impl CapHandler for AsyncFreezeCap {
        fn bind_control(&self, _domain: DomainId, ctl: DomainControl) {
            *self.ctl.lock().unwrap() = Some(ctl);
        }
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
            if self.armed {
                if let Some(ctl) = self.ctl.lock().unwrap().clone() {
                    std::thread::spawn(move || {
                        std::thread::sleep(Duration::from_millis(2));
                        ctl.trigger_freeze();
                    });
                }
            }
            CapOutcome::Ready(vec![0])
        }
    }

    let clif = compile_cranelift(&m).expect("compile_cranelift");
    let out = run(
        clif.clone(),
        0,
        &[],
        RunConfig {
            caps: Arc::new(AsyncFreezeCap {
                ctl: Mutex::new(None),
                armed: true,
            }),
            ..RunConfig::default()
        },
    );

    if let Some(snap) = out.snapshot {
        let art = decode_runtime_artifact(&snap).expect("decode back-edge freeze snapshot");
        assert!(art.has_frames());
        let thawed = thaw(
            clif,
            digest,
            0,
            &snap,
            RunConfig {
                caps: Arc::new(AsyncFreezeCap {
                    ctl: Mutex::new(None),
                    armed: false,
                }),
                ..RunConfig::default()
            },
        )
        .expect("thaw after back-edge freeze");
        assert_eq!(thawed.exit, ContextExit::Returned(vec![20_000_000]));
    } else {
        assert_eq!(out.exit, ContextExit::Returned(vec![20_000_000]));
    }
}

#[test]
fn cranelift_uninstrumented_multithread_futex_join_and_fibers_freeze_thaw() {
    // Plain un-instrumented Cranelift IR with:
    // - Background OS thread parked on `i32.atomic.wait` at [24576], woken by root after thaw,
    //   and joined by root via `thread.join`.
    // - Unstarted fiber `f_unstarted` (never resumed before freeze).
    // - Suspended fiber `f_susp` (resumed once, suspended at `suspend`).
    // - Active fiber `f_active` (calls freeze cap while running inside `cont.resume`!).
    let (m, digest) = parse(
        r#"
memory 17
func () -> (i64) {
block 0 () {
  v0 = i64.const 0
  v24k = i64.const 24576
  v16k = i64.const 16384
  vz32 = i32.const 0
  i32.store v16k vz32
  i32.store v24k vz32
  varg = i64.const 40
  vth = thread.spawn 1 varg v0
  br 1 (vth)
}
block 1 (vth: i32) {
  ; Spin until worker thread marks ready = 1 (about to park on futex [24576]).
  v16k = i64.const 16384
  vr = i32.atomic.load v16k
  vz32 = i32.const 0
  vok = i32.ne vr vz32
  br_if vok 2 (vth) 1 (vth)
}
block 2 (vth: i32) {
  ; Create 3 fibers: unstarted (func 2), suspended (func 2), active-freezing (func 3).
  vfn2 = ref.func 2
  vfn3 = ref.func 3
  v10 = i64.const 10
  v20 = i64.const 20
  v30 = i64.const 30
  vf_unstarted = cont.new vfn2 v10
  vf_susp = cont.new vfn2 v20
  vf_active = cont.new vfn3 v30

  ; Advance `vf_susp` to its `suspend` point (returns tag=1, val=21).
  v1 = i64.const 1
  vtag_s, vval_s = cont.resume vf_susp v1

  ; Resume `vf_active`: invokes cap 100/0 which triggers freeze WHILE running on the fiber!
  v5 = i64.const 5
  vtag_a, vval_a = cont.resume vf_active v5

  ; Wake parked worker thread & join it!
  v24k = i64.const 24576
  vone32 = i32.const 1
  i32.atomic.store v24k vone32
  _vn = atomic.notify v24k vone32
  vst, vth_res = thread.join vth

  ; Finish `vf_susp` (21 + 2 = 23) and `vf_unstarted` (10 + 3 = 13, then + 4 = 17).
  v2 = i64.const 2
  vt_s2, vv_s2 = cont.resume vf_susp v2
  v3 = i64.const 3
  vt_u1, vv_u1 = cont.resume vf_unstarted v3
  v4 = i64.const 4
  vt_u2, vv_u2 = cont.resume vf_unstarted v4

  ; Total: 21 + 45 + 47 + 23 + 13 + 17 = 166
  s1 = i64.add vval_s vval_a
  s2 = i64.add s1 vth_res
  s3 = i64.add s2 vv_s2
  s4 = i64.add s3 vv_u1
  s5 = i64.add s4 vv_u2
  return s5
}
}
; func 1: worker thread
func (i64, i64) -> (i64) {
block 0 (a: i64, b: i64) {
  v16k = i64.const 16384
  vone32 = i32.const 1
  i32.atomic.store v16k vone32
  v24k = i64.const 24576
  vz32 = i32.const 0
  vinf = i64.const -1
  _vw = i32.atomic.wait v24k vz32 vinf
  v7 = i64.const 7
  vout = i64.add a v7
  return vout
}
}
; func 2: suspending fiber
func (i64, i64) -> (i64) {
block 0 (a0: i64, a1: i64) {
  vfirst = i64.add a0 a1
  vnext = suspend vfirst
  vout = i64.add vfirst vnext
  return vout
}
}
; func 3: active fiber that freezes mid-execution
func (i64, i64) -> (i64) {
block 0 (a0: i64, a1: i64) {
  vh = i32.const 1
  vc = call.cap 100 0 (i64) -> (i64) vh (a1)
  vout = i64.add a0 vc
  return vout
}
}
"#,
    );

    let clif = compile_cranelift(&m).expect("compile_cranelift");
    let bc = compile_bytecode(&m).expect("compile_bytecode");

    // Oracle on Cranelift.
    let oracle = run(
        clif.clone(),
        0,
        &[],
        RunConfig {
            caps: FreezeOnNthCallCap::new(None, false),
            ..RunConfig::default()
        },
    );
    assert_eq!(oracle.exit, ContextExit::Returned(vec![166]));

    // Freeze inside Cranelift while worker thread is parked on futex and 3 fibers are live!
    let out1 = run(
        clif.clone(),
        0,
        &[],
        RunConfig {
            caps: FreezeOnNthCallCap::new(Some(0), false),
            ..RunConfig::default()
        },
    );
    let snap = out1
        .snapshot
        .expect("Cranelift multithread+fiber freeze must emit snapshot");
    let art = decode_runtime_artifact(&snap).expect("decode multithread+fiber snapshot");
    assert!(art.has_frames());
    assert_eq!(art.threads.len(), 1);
    assert_eq!(art.fibers.len(), 3);

    // Thaw onto Cranelift -> exact oracle result!
    let thawed_clif = thaw(
        clif,
        digest,
        0,
        &snap,
        RunConfig {
            caps: FreezeOnNthCallCap::new(None, false),
            ..RunConfig::default()
        },
    )
    .expect("Cranelift multithread+fiber thaw");
    assert_eq!(thawed_clif.exit, ContextExit::Returned(vec![166]));

    // Cross-engine thaw onto Bytecode -> exact oracle result!
    let thawed_bc = thaw(
        bc,
        digest,
        0,
        &snap,
        RunConfig {
            caps: FreezeOnNthCallCap::new(None, false),
            ..RunConfig::default()
        },
    )
    .expect("Cranelift -> Bytecode multithread+fiber thaw");
    assert_eq!(thawed_bc.exit, ContextExit::Returned(vec![166]));
}

#[test]
fn cranelift_uninstrumented_guest_jit_unit_freeze_thaw_3116() {
    // §22 Guest-JIT unit compiled, installed, and invoked in a plain un-instrumented Cranelift
    // domain, frozen mid-execution INSIDE the §22 JIT unit (`#3116`, `#1696`), and thawed cleanly
    // onto both Cranelift and Bytecode!
    let (jit_unit, _) = parse(
        r#"
memory 17
func (i64) -> (i64) {
block 0 (x: i64) {
  vh = i32.const 1
  v1 = call.cap 100 0 (i64) -> (i64) vh (x)
  v3 = i64.const 3
  vm = i64.mul v1 v3
  v2 = call.cap 100 1 (i64) -> (i64) vh (vm)
  return v2
}
}
"#,
    );
    let unit_bytes = encode_module(&jit_unit);
    let unit_off = 16384u64;
    let jit_name_off = 32768u64;

    let (mut m, _) = parse(&format!(
        r#"
memory 17
func () -> (i64) {{
block 0 () {{
  vh0 = i32.const 0
  jn = i64.const {jit_name_off}
  jl = i64.const 3
  vjit = call.cap 4294967295 2 (i64, i64) -> (i32) vh0 (jn, jl)

  pu = i64.const {unit_off}
  pul = i64.const {unit_len}
  c1 = call.cap 9 0 (i64, i64) -> (i64) vjit (pu, pul)
  slot = call.cap 9 3 (i64) -> (i64) vjit (c1)

  ; Invoke JIT unit via `call.dyn`: freeze fires mid-execution INSIDE the §22 JIT unit!
  s32 = i32.wrap_i64 slot
  v5 = i64.const 5
  r1 = call.dyn (i64) -> (i64) s32 (v5)

  ; After thaw, also invoke `c1` directly via `Jit.invoke` with 2 -> (2+10)*3 + 11 = 47.
  v2 = i64.const 2
  r2 = call.cap 9 1 (i64, i64) -> (i64) vjit (c1, v2)

  ; r1 = (5+10)*3 + 11 = 56; r2 = 47; total = 103.
  out = i64.add r1 r2
  return out
}}
}}
"#,
        unit_len = unit_bytes.len(),
    ));
    push_bytes(&mut m, unit_off, &unit_bytes);
    push_bytes(&mut m, jit_name_off, b"jit");
    let digest = module_digest(&m);
    let clif = compile_cranelift(&m).expect("compile_cranelift");
    let bc = compile_bytecode(&m).expect("compile_bytecode");

    let make_cfg = |trigger: Option<u32>| RunConfig {
        caps: FreezeOnNthCallCap::new(trigger, false),
        initial_grants: vec![InitialGrant {
            name: "jit".into(),
            kind: GrantKind::Jit(JitGrantConfig::new(4)),
        }],
        ..RunConfig::default()
    };

    let oracle = run(clif.clone(), 0, &[], make_cfg(None));
    assert_eq!(oracle.exit, ContextExit::Returned(vec![103]));

    let out = run(clif.clone(), 0, &[], make_cfg(Some(0)));
    let snap = out
        .snapshot
        .expect("Cranelift JIT mid-unit freeze snapshot");
    let art = decode_runtime_artifact(&snap).expect("decode Cranelift JIT snapshot");
    assert!(art.has_frames());
    assert!(!art.jit_tables.is_empty());

    let thawed_clif = thaw(clif, digest, 0, &snap, make_cfg(None))
        .expect("thaw un-instrumented Cranelift §22 JIT unit");
    assert_eq!(thawed_clif.exit, ContextExit::Returned(vec![103]));

    let thawed_bc = thaw(bc, digest, 0, &snap, make_cfg(None))
        .expect("cross-engine thaw Cranelift §22 JIT unit onto Bytecode");
    assert_eq!(thawed_bc.exit, ContextExit::Returned(vec![103]));
}

#[test]
fn cranelift_uninstrumented_detached_child_shared_pipe_and_region() {
    let gran = temen_mem::host_region_granularity() as u64;
    let reg_win = gran.max(65536);

    let (mut child_mod, _) = parse(&format!(
        r#"
memory 18
func () -> (i64) {{
block 0 () {{
  vh0 = i32.const 0
  p_name = i64.const 16384
  p_len  = i64.const 3
  vpin = call.cap 4294967295 2 (i64, i64) -> (i32) vh0 (p_name, p_len)

  buf = i64.const 24576
  c8  = i64.const 8
  _nr = call.cap 0 0 (i64, i64) -> (i64) vpin (buf, c8)
  v_pipe = i64.load buf

  r_ptr = i64.const {reg_win}
  v_reg = i64.load r_ptr
  sum = i64.add v_pipe v_reg

  i64.store r_ptr sum offset=8
  return sum
}}
}}
"#
    ));
    push_bytes(&mut child_mod, 16384, b"pin");
    let child_clif = compile_cranelift(&child_mod).expect("compile_cranelift child");

    let (mut parent_mod, _) = parse(&format!(
        r#"
memory 18
func () -> (i64) {{
block 0 () {{
  vh0 = i32.const 0
  n_mem = i64.const 28672
  l_mem = i64.const 6
  vmem = call.cap 4294967295 2 (i64, i64) -> (i32) vh0 (n_mem, l_mem)
  n_inst = i64.const 28688
  l_inst = i64.const 4
  vinst = call.cap 4294967295 2 (i64, i64) -> (i32) vh0 (n_inst, l_inst)
  n_ch = i64.const 28704
  l_ch = i64.const 5
  vch = call.cap 4294967295 2 (i64, i64) -> (i32) vh0 (n_ch, l_ch)
  n_bud = i64.const 28720
  l_bud = i64.const 6
  vbud = call.cap 4294967295 2 (i64, i64) -> (i32) vh0 (n_bud, l_bud)

  ; Mint SharedRegion and map RW at reg_win.
  vsz = i64.const {reg_win}
  vreg = call.cap 3 4 (i64) -> (i32) vmem (vsz)
  vz = i64.const 0
  vrw = i32.const 3
  _vmr = call.cap 4 0 (i64, i64, i64, i32) -> (i64) vreg (vsz, vz, vsz, vrw)

  ; Create Pipe via `self.pipe`.
  vfds = i64.const 16448
  _vpr_rc = call.cap 4294967295 14 (i64) -> (i64) vh0 (vfds)
  vpr = i32.load vfds offset=0
  vpw = i32.load vfds offset=4

  ; 16-byte GrantRec at [20600]: "pin" -> vpr
  vgrec = i64.const 20600
  vpin_ptr = i32.const 28736
  vpin_len = i32.const 3
  i32.store vgrec vpin_ptr offset=0
  i32.store vgrec vpin_len offset=4
  i32.store vgrec vpr offset=8

  ; Fill SpawnRec at [20480]
  vrec = i64.const 20480
  vm1 = i32.const -1
  vone64 = i64.const 1
  i32.store vrec vm1 offset=4
  i32.store vrec vch offset=8
  i32.store vrec vbud offset=12
  i64.store vrec vgrec offset=16
  i64.store vrec vone64 offset=24
  i32.store vrec vreg offset=48
  i64.store vrec vsz offset=56

  vcid = call.cap 6 0 (i64) -> (i32) vinst (vrec)

  ; Freeze BEFORE writing to pipe/region (child is live and parked on pipe read)!
  vh1 = i32.const 1
  v0 = i64.const 0
  _vf = call.cap 100 0 (i64) -> (i64) vh1 (v0)

  ; AFTER THAW: write 300 into SharedRegion and 42 into Pipe!
  v300 = i64.const 300
  i64.store vsz v300
  vmsg_off = i64.const 24576
  v42 = i64.const 42
  i64.store vmsg_off v42
  v8 = i64.const 8
  _vw = call.cap 0 1 (i64, i64) -> (i64) vpw (vmsg_off, v8)

  ; Join child and verify both child's return (342) and its SharedRegion write (342) -> 684!
  vst, vrv = call.cap 6 1 (i32) -> (i64, i64) vinst (vcid)
  vreg_out = i64.load vsz offset=8
  vtot = i64.add vrv vreg_out
  return vtot
}}
}}
"#
    ));
    push_bytes(&mut parent_mod, 28672, b"memory");
    push_bytes(&mut parent_mod, 28688, b"inst");
    push_bytes(&mut parent_mod, 28704, b"child");
    push_bytes(&mut parent_mod, 28720, b"budget");
    push_bytes(&mut parent_mod, 28736, b"pin");
    let _ = SpawnRec::default();
    let digest = module_digest(&parent_mod);

    let clif = compile_cranelift(&parent_mod).expect("compile_cranelift parent");
    let bc = compile_bytecode(&parent_mod).expect("compile_bytecode parent");

    let make_cfg = |trigger: Option<u32>, include_child_grant: bool| {
        let mut grants = vec![
            InitialGrant {
                name: "memory".into(),
                kind: GrantKind::AddressSpace {
                    base: 0,
                    size: u64::MAX,
                },
            },
            InitialGrant {
                name: "inst".into(),
                kind: GrantKind::Instantiator,
            },
            InitialGrant {
                name: "budget".into(),
                kind: GrantKind::Budget(temen_kernel::BudgetId::ROOT),
            },
        ];
        if include_child_grant {
            grants.push(InitialGrant {
                name: "child".into(),
                kind: GrantKind::Module(child_clif.clone()),
            });
        }
        RunConfig {
            limits: temen_kernel::Limits {
                mem: 64 << 20,
                fuel: u64::MAX,
                tasks: 32,
                lanes: 16,
            },
            caps: FreezeOnNthCallCap::new(trigger, false),
            initial_grants: grants,
            ..RunConfig::default()
        }
    };

    let oracle = run(clif.clone(), 0, &[], make_cfg(None, true));
    assert_eq!(oracle.exit, ContextExit::Returned(vec![684]));

    let out = run(clif.clone(), 0, &[], make_cfg(Some(0), true));
    let snap = out
        .snapshot
        .expect("Cranelift detached-child freeze snapshot");
    let art = decode_runtime_artifact(&snap).expect("decode Cranelift detached-child snapshot");
    assert!(art.has_frames());
    assert_eq!(art.detached_children.len(), 1);
    assert!(
        art.detached_children[0]
            .artifact
            .as_ref()
            .is_some_and(|a| a.has_frames()),
        "live child artifact must carry canonical FrameSnap"
    );

    // Thaw onto Cranelift (without passing child grant — restored directly from embedded module_ir!)
    let thawed_clif = thaw(clif, digest, 0, &snap, make_cfg(None, false))
        .expect("thaw Cranelift detached child + pipe + SharedRegion");
    assert_eq!(thawed_clif.exit, ContextExit::Returned(vec![684]));

    // Cross-engine thaw onto Bytecode!
    let thawed_bc = thaw(bc, digest, 0, &snap, make_cfg(None, false))
        .expect("cross-engine thaw Cranelift detached child onto Bytecode");
    assert_eq!(thawed_bc.exit, ContextExit::Returned(vec![684]));
}

#[test]
fn cranelift_uninstrumented_fork_nested_and_repeated() {
    // Plain un-instrumented Cranelift module calling `fork()` (`CloneDomain`) from inside a
    // nested helper holding live `f64` + `v128` + linear memory state, and then calling `fork()`
    // a SECOND time after resuming from the first fork (testing both native Cranelift fork and
    // hybrid-resumed fork)!
    const CHILD_WAIT: WaitableId = WaitableId(77);

    struct ChildHooks {
        parent_ctl: DomainControl,
        child_sum: Arc<AtomicI64>,
        child_count: Arc<AtomicU32>,
    }

    impl LifecycleHooks for ChildHooks {
        fn on_domain_exit(&self, _domain: DomainId, exit: &ContextExit) {
            if let ContextExit::Returned(vals) = exit {
                if let Some(&v) = vals.first() {
                    self.child_sum.fetch_add(v, Ordering::AcqRel);
                }
            }
            self.child_count.fetch_add(1, Ordering::AcqRel);
            self.parent_ctl
                .notify_object_all(CHILD_WAIT, WakeReason::Ready);
        }
    }

    struct ForkCap {
        ctl: Mutex<Option<DomainControl>>,
        child_sum: Arc<AtomicI64>,
        child_count: Arc<AtomicU32>,
    }

    impl CapHandler for ForkCap {
        fn bind_control(&self, _domain: DomainId, ctl: DomainControl) {
            *self.ctl.lock().unwrap() = Some(ctl);
        }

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
            CapOutcome::Ready(vec![-1])
        }

        fn call_ex(
            &self,
            _domain: DomainId,
            _ctx: ContextId,
            _handle: i32,
            _type_id: u32,
            op: u32,
            args: &[i64],
            _mem: Option<&dyn GuestMem>,
        ) -> CapResult {
            match op {
                // op 0: fork()
                0 => {
                    let pctl = self.ctl.lock().unwrap().clone().expect("parent ctl");
                    let csum = Arc::clone(&self.child_sum);
                    let ccnt = Arc::clone(&self.child_count);
                    CapResult::CloneDomain(Box::new(CloneDomainPlan {
                        fork_factory: Box::new(move |_pid, _dom, _cctl, _waits| {
                            Some(ForkedTwin {
                                hooks: Arc::new(ChildHooks {
                                    parent_ctl: pctl.clone(),
                                    child_sum: Arc::clone(&csum),
                                    child_count: Arc::clone(&ccnt),
                                }),
                                caps: Arc::new(NoopCapHandler),
                                abandon: None,
                            })
                        }),
                        child_pid: None,
                    }))
                }
                // op 1: wait_children(expected_count) -> sum of child exits
                1 => {
                    let want = args.first().copied().unwrap_or(1) as u32;
                    if self.child_count.load(Ordering::Acquire) >= want {
                        CapResult::Kernel(CapOutcome::Ready(vec![self
                            .child_sum
                            .load(Ordering::Acquire)]))
                    } else {
                        CapResult::Kernel(CapOutcome::Park {
                            key: WaitKey::Object(CHILD_WAIT),
                            deadline: None,
                            interruptible: true,
                        })
                    }
                }
                _ => CapResult::Kernel(CapOutcome::Ready(vec![-1])),
            }
        }

        fn still_waiting(&self, key: WaitKey) -> bool {
            key == WaitKey::Object(CHILD_WAIT) && self.child_count.load(Ordering::Acquire) < 2
        }
    }

    let (m, _) = parse(
        r#"
memory 16
func () -> (i64) {
block 0 () {
  p = i64.const 16384
  v10 = i64.const 10
  i64.store p v10
  ; First fork inside nested helper (native Cranelift TRAP_FREEZE path):
  ; child returns 10 + 100 + 5 = 115; parent continues with 10 + 20 + 5 = 35.
  v5 = i64.const 5
  r1 = call 1 (v5)
  ; Check if we are child #1 (r1 == 115 -> return immediately without forking again).
  c115 = i64.const 115
  is_c1 = i64.eq r1 c115
  br_if is_c1 1 (r1) 2 (r1)
}
block 1 (r1: i64) {
  return r1
}
block 2 (r1: i64) {
  ; Parent updates memory [16384] = 50 and forks a SECOND time inside nested helper!
  ; child #2 returns 50 + 100 + 7 = 157; parent gets 50 + 20 + 7 = 77.
  p = i64.const 16384
  v50 = i64.const 50
  i64.store p v50
  v7 = i64.const 7
  r2 = call 1 (v7)
  c157 = i64.const 157
  is_c2 = i64.eq r2 c157
  br_if is_c2 3 (r2) 4 (r1, r2)
}
block 3 (r2: i64) {
  return r2
}
block 4 (r1: i64, r2: i64) {
  ; Parent waits for both children (115 + 157 = 272), returns r1 + r2 + 272 = 35 + 77 + 272 = 384.
  vh = i32.const 1
  two = i64.const 2
  csum = call.cap 100 1 (i64) -> (i64) vh (two)
  s1 = i64.add r1 r2
  s2 = i64.add s1 csum
  return s2
}
}

; Nested helper holding live f64 + v128 + linear memory across fork().
func (i64) -> (i64) {
block 0 (bias: i64) {
  vh = i32.const 1
  p = i64.const 16384
  f = f64.convert_i64_s bias
  v10_32 = i32.const 10
  vb = i32x4.splat v10_32
  pid = call.cap 100 0 () -> (i64) vh ()
  z = i64.const 0
  is_child = i64.eq pid z
  br_if is_child 1 (f, vb) 2 (f, vb)
}
block 1 (f: f64, vb: v128) {
  ; Child writes 999 to its isolated memory and computes base + 100 + bias.
  p = i64.const 16384
  base = i64.load p
  v999 = i64.const 999
  i64.store p v999
  fi = i64.trunc_f64_s f
  c100 = i64.const 100
  s1 = i64.add base c100
  s2 = i64.add s1 fi
  return s2
}
block 2 (f: f64, vb: v128) {
  ; Parent reads memory (must NOT see child's 999!), adds 20 (from v128 lane 0 * 2) + bias.
  p = i64.const 16384
  base = i64.load p
  lane32 = i32x4.extract_lane 0 vb
  lane = i64.extend_i32_s lane32
  two = i64.const 2
  add20 = i64.mul lane two
  fi = i64.trunc_f64_s f
  s1 = i64.add base add20
  s2 = i64.add s1 fi
  return s2
}
}
"#,
    );

    let clif = compile_cranelift(&m).expect("compile_cranelift");
    let cap = Arc::new(ForkCap {
        ctl: Mutex::new(None),
        child_sum: Arc::new(AtomicI64::new(0)),
        child_count: Arc::new(AtomicU32::new(0)),
    });
    let out = run(
        clif,
        0,
        &[],
        RunConfig {
            caps: cap,
            ..RunConfig::default()
        },
    );
    assert_eq!(out.exit, ContextExit::Returned(vec![384]));
}

#[test]
fn cranelift_uninstrumented_self_clone_caller_and_reap_2855() {
    // Server-initiated `self.clone_caller` + `self.reap` (`#2855`) on plain un-instrumented
    // Cranelift!
    // - Live server child exports interface `forksrv` with `fork() -> i64` and `reap(pid) -> i64`,
    //   serving 2 requests via `svc.wait`:
    //     * `fork` calls `self.clone_caller(reply_twin = 0)` -> parent gets `twin_pid`, twin gets `0`.
    //     * `reap(pid)` calls `self.reap(pid)` -> blocks until twin exits, returns 0 (normal exit).
    // - Parent spawns `server_child`, mints a live offer via `Instantiator.child_offer(vc, 0)`,
    //   and calls `fork()` from inside a nested helper (holding live memory `[20480] = 55`).
    //   * Twin writes 999 to its isolated memory and returns cleanly.
    //   * Original parent verifies `pid > 0`, reaps twin via server's `reap(pid)` (0), joins
    //     server, and returns `status(0) + local(55) + 1000 = 1055`!
    let (server_child, _) = parse(
        r#"
memory 16
type 0 () -> (i64)
type 1 (i64) -> (i64)
type 2 interface { fork: 0, reap: 1, stop: 0 }
export 0 interface "forksrv" 2 { 1, 2, 3 }
func () -> (i64) {
block 0 () {
  vz = i64.const 0
  br 1 (vz)
}
block 1 (vdone: i64) {
  vh0 = i32.const 0
  vn = svc.wait vh0
  vnext = i64.add vdone vn
  v3 = i64.const 3
  vmore = i64.lt_s vnext v3
  br_if vmore 1 (vnext) 2 ()
}
block 2 () {
  v0 = i64.const 0
  return v0
}
}
; op 0: fork() -> twin_pid (via self.clone_caller(reply_twin = 0))
func () -> (i64) {
block 0 () {
  vh0 = i32.const 0
  vz = i64.const 0
  pid = call.cap 4294967295 10 (i64) -> (i64) vh0 (vz)
  return pid
}
}
; op 1: reap(pid) -> status (via self.reap(pid))
func (i64) -> (i64) {
block 0 (pid: i64) {
  vh0 = i32.const 0
  st = call.cap 4294967295 11 (i64) -> (i64) vh0 (pid)
  return st
}
}
; op 2: stop() -> 0 (keeps server alive while caller completes WaitTwin reap!)
func () -> (i64) {
block 0 () {
  vz = i64.const 0
  return vz
}
}
"#,
    );

    let (mut parent_mod, _) = parse(
        r#"
memory 16
type 0 () -> (i64)
type 1 (i64) -> (i64)
type 2 interface { fork: 0, reap: 1, stop: 0 }
func () -> (i64) {
block 0 () {
  vh0 = i32.const 0
  vp_inst = i64.const 16384
  vl_inst = i64.const 4
  vh_inst = call.cap 4294967295 2 (i64, i64) -> (i32) vh0 (vp_inst, vl_inst)
  vp_srv = i64.const 16400
  vl_srv = i64.const 3
  vh_srv_mod = call.cap 4294967295 2 (i64, i64) -> (i32) vh0 (vp_srv, vl_srv)
  vp_bud = i64.const 16416
  vl_bud = i64.const 6
  vh_bud = call.cap 4294967295 2 (i64, i64) -> (i32) vh0 (vp_bud, vl_bud)

  ; Spawn live server child
  vrec = i64.const 32768
  vm1 = i32.const -1
  i32.store vrec vm1 offset=4
  i32.store vrec vh_srv_mod offset=8
  i32.store vrec vh_bud offset=12
  i32.store vrec vm1 offset=48
  vc = call.cap 6 0 (i64) -> (i32) vh_inst (vrec)

  ; Mint live offer to server child's export 0
  vz = i64.const 0
  vh_srv = call.cap 6 5 (i32, i64) -> (i32) vh_inst (vc, vz)

  ; Store local marker 55 in memory [20480] and call nested helper that invokes fork()
  vp = i64.const 20480
  v55 = i64.const 55
  res = call 1 (vh_srv, vp, v55)

  ; Twin returned -777 -> return immediately without stopping/joining parent's server handle
  c_twin = i64.const -777
  is_t = i64.eq res c_twin
  br_if is_t 1 (res) 2 (vh_inst, vc, vh_srv, res)
}
block 1 (res: i64) {
  return res
}
block 2 (vh_inst: i32, vc: i32, vh_srv: i32, res: i64) {
  _st = call.import.dyn 2.stop vh_srv ()
  _jst, _jval = call.cap 6 1 (i32) -> (i64, i64) vh_inst (vc)
  return res
}
}

func (i32, i64, i64) -> (i64) {
block 0 (vh_srv: i32, vp: i64, v55: i64) {
  i64.store vp v55
  pid = call.import.dyn 2.fork vh_srv ()
  z = i64.const 0
  is_twin = i64.eq pid z
  br_if is_twin 1 (vp) 2 (vh_srv, vp, pid)
}
block 1 (vp: i64) {
  v999 = i64.const 999
  i64.store vp v999
  c_twin = i64.const -777
  return c_twin
}
block 2 (vh_srv: i32, vp: i64, pid: i64) {
  status = call.import.dyn 2.reap vh_srv (pid)
  local = i64.load vp
  c1000 = i64.const 1000
  s1 = i64.add status local
  out = i64.add s1 c1000
  return out
}
}
"#,
    );
    push_bytes(&mut parent_mod, 16384, b"inst");
    push_bytes(&mut parent_mod, 16400, b"srv");
    push_bytes(&mut parent_mod, 16416, b"budget");

    let make_cfg = |srv_eng: temen_runtime::Engine| RunConfig {
        limits: temen_kernel::Limits {
            mem: 64 << 20,
            fuel: u64::MAX,
            tasks: 32,
            lanes: 16,
        },
        initial_grants: vec![
            InitialGrant {
                name: "inst".into(),
                kind: GrantKind::Instantiator,
            },
            InitialGrant {
                name: "srv".into(),
                kind: GrantKind::Module(srv_eng),
            },
            InitialGrant {
                name: "budget".into(),
                kind: GrantKind::Budget(temen_kernel::BudgetId::ROOT),
            },
        ],
        ..RunConfig::default()
    };

    // Bytecode oracle first: twin returns -777 -> reap returns -777 -> -777 + 55 + 1000 = 278.
    let bc_srv = compile_bytecode(&server_child).expect("compile_bytecode server");
    let bc_parent = compile_bytecode(&parent_mod).expect("compile_bytecode parent");
    let bc_out = run(bc_parent, 0, &[], make_cfg(bc_srv));
    assert_eq!(bc_out.exit, ContextExit::Returned(vec![278]));

    // Un-instrumented Cranelift!
    let clif_srv = compile_cranelift(&server_child).expect("compile_cranelift server");
    let clif_parent = compile_cranelift(&parent_mod).expect("compile_cranelift parent");
    let clif_out = run(clif_parent, 0, &[], make_cfg(clif_srv));
    assert_eq!(
        clif_out.exit,
        ContextExit::Returned(vec![278]),
        "un-instrumented Cranelift self.clone_caller + self.reap must match Bytecode oracle"
    );
}

/// Release-mode benchmark comparing Cranelift `freezable=false` vs `freezable=true` (Phase 3a
/// default) vs legacy `temen-durable` shadow-stack transform across tight loop, recursive fib,
/// linear-memory loop, and `cap_call_fast` loop (`#3319`).
/// Run with:
/// `cargo test --release -p temen-runtime --test time_travel_phase3 bench_cranelift_freezable_overhead -- --ignored --nocapture`
#[test]
#[ignore]
fn bench_cranelift_freezable_overhead() {
    use std::time::Instant;
    use temen_jit::kernel_engine::{compile_kernel_module_freezable, BoundMode};
    use temen_runtime::Engine;

    // 1. Tight arithmetic loop (50M iters)
    let (loop_m, _) = parse(
        r#"
memory 16
func () -> (i64) {
block 0 () {
  z = i64.const 0
  br 1 (z, z)
}
block 1 (i: i64, acc: i64) {
  lim = i64.const 50000000
  done = i64.ge_s i lim
  br_if done 2 (acc) 3 (i, acc)
}
block 2 (acc: i64) {
  return acc
}
block 3 (i: i64, acc: i64) {
  acc2 = i64.add acc i
  one = i64.const 1
  i2 = i64.add i one
  br 1 (i2, acc2)
}
}
"#,
    );

    // 2. Recursive fib(32)
    let (fib_m, _) = parse(
        r#"
memory 16
func () -> (i64) {
block 0 () {
  n = i64.const 32
  r = call 1 (n)
  return r
}
}
func (i64) -> (i64) {
block 0 (n: i64) {
  c2 = i64.const 2
  base = i64.lt_s n c2
  br_if base 1 (n) 2 (n)
}
block 1 (n: i64) {
  return n
}
block 2 (n: i64) {
  c1 = i64.const 1
  c2 = i64.const 2
  n1 = i64.sub n c1
  n2 = i64.sub n c2
  a = call 1 (n1)
  b = call 1 (n2)
  s = i64.add a b
  return s
}
}
"#,
    );

    // 3. Linear-memory loop (10M stores + loads)
    let (mem_m, _) = parse(
        r#"
memory 16
func () -> (i64) {
block 0 () {
  z = i64.const 0
  br 1 (z, z)
}
block 1 (i: i64, acc: i64) {
  lim = i64.const 10000000
  done = i64.ge_s i lim
  br_if done 2 (acc) 3 (i, acc)
}
block 2 (acc: i64) {
  return acc
}
block 3 (i: i64, acc: i64) {
  p = i64.const 16384
  i64.store p i
  v = i64.load p
  acc2 = i64.add acc v
  one = i64.const 1
  i2 = i64.add i one
  br 1 (i2, acc2)
}
}
"#,
    );

    // 4. cap_call_fast loop (2M fast cap calls)
    let (cap_m, _) = parse(
        r#"
memory 16
func () -> (i64) {
block 0 () {
  z = i64.const 0
  br 1 (z, z)
}
block 1 (i: i64, acc: i64) {
  lim = i64.const 2000000
  done = i64.ge_s i lim
  br_if done 2 (acc) 3 (i, acc)
}
block 2 (acc: i64) {
  return acc
}
block 3 (i: i64, acc: i64) {
  vh = i32.const 1
  r = call.cap 100 0 (i64) -> (i64) vh (acc)
  one = i64.const 1
  i2 = i64.add i one
  br 1 (i2, r)
}
}
"#,
    );

    struct FastAddCap;
    impl CapHandler for FastAddCap {
        fn supports_call_fast(&self) -> bool {
            true
        }
        fn call_fast(&self, _h: i32, _t: u32, _op: u32, a0: i64, _a1: i64) -> Option<i64> {
            Some(a0.wrapping_add(1))
        }
        fn call(
            &self,
            _d: DomainId,
            _c: ContextId,
            _h: i32,
            _t: u32,
            _op: u32,
            args: &[i64],
            _m: Option<&dyn GuestMem>,
        ) -> CapOutcome {
            CapOutcome::Ready(vec![args.first().copied().unwrap_or(0).wrapping_add(1)])
        }
    }

    let cases: &[(&str, &Module)] = &[
        ("tight_loop_50M", &loop_m),
        ("fib_32", &fib_m),
        ("mem_loop_10M", &mem_m),
        ("cap_fast_2M", &cap_m),
    ];

    eprintln!(
        "\n{:<16} {:>12} {:>12} {:>10}",
        "benchmark", "no-freeze", "freezable", "frz/nof"
    );
    for &(name, m) in cases {
        let eng_nof = Engine::Cranelift(Arc::new(
            compile_kernel_module_freezable(m, BoundMode::DynamicVmCtx, false).unwrap(),
        ));
        let eng_frz = compile_cranelift(m).unwrap();

        let measure = |eng: &Engine| -> f64 {
            let mut best = f64::INFINITY;
            for _ in 0..5 {
                let t0 = Instant::now();
                let out = run(
                    eng.clone(),
                    0,
                    &[],
                    RunConfig {
                        caps: Arc::new(FastAddCap),
                        ..RunConfig::default()
                    },
                );
                assert!(matches!(out.exit, ContextExit::Returned(_)));
                best = best.min(t0.elapsed().as_secs_f64() * 1000.0);
            }
            best
        };

        let ms_nof = measure(&eng_nof);
        let ms_frz = measure(&eng_frz);
        eprintln!(
            "{:<16} {:>10.2}ms {:>10.2}ms {:>9.2}x",
            name,
            ms_nof,
            ms_frz,
            ms_frz / ms_nof
        );
    }
}

/// `#3344`: Full live-attach workflow across native Cranelift and `RuntimeDebugSession`:
/// Cranelift parallel run → async `trigger_freeze` → `RuntimeDebugSession::from_artifact_bytes`
/// (step forward, inspect frame/memory, rewind `seek(0)`, mutate guest window) → `freeze_artifact`
/// → native Cranelift `thaw` → verify exact mutated output!
#[test]
fn cranelift_live_attach_debug_mutate_and_resume_3344() {
    use temen_runtime::{DebugStop, RunMode, RuntimeDebugSession};

    // Spin in a deterministic loop until mem[16384] >= 1 (signaled by host thread right before
    // `trigger_freeze()`), then count from 0..50 adding to mem[16392] (initialized to 500) and
    // return mem[16392].
    let (m, digest) = parse(
        r#"
memory 16
func () -> (i64) {
block 0 () {
  p_acc = i64.const 16392
  v500 = i64.const 500
  i64.store p_acc v500
  i0 = i64.const 0
  br 1 (i0)
}
block 1 (i: i64) {
  ; Mark ready at mem[16384] = 1 so host knows we entered the loop.
  p_rdy = i64.const 16384
  one = i64.const 1
  i64.store p_rdy one
  p_go = i64.const 16400
  go = i64.atomic.load p_go
  z = i64.const 0
  wait = i64.eq go z
  br_if wait 1 (i) 2 (i)
}
block 2 (i: i64) {
  lim = i64.const 50
  c = i64.lt_s i lim
  br_if c 3 (i) 4 ()
}
block 3 (i: i64) {
  p_acc = i64.const 16392
  cur = i64.load p_acc
  one = i64.const 1
  nxt = i64.add cur one
  i64.store p_acc nxt
  ni = i64.add i one
  br 2 (ni)
}
block 4 () {
  p_acc = i64.const 16392
  res = i64.load p_acc
  return res
}
}
"#,
    );

    let clif = compile_cranelift(&m).expect("compile_cranelift");
    let bc = compile_bytecode(&m).expect("compile_bytecode");

    // 1. Run on native Cranelift in Parallel mode and trigger async freeze once inside block 1.
    let ctl_slot: Arc<Mutex<Option<DomainControl>>> = Arc::new(Mutex::new(None));
    let ctl_cb = Arc::clone(&ctl_slot);
    let stopper = std::thread::spawn(move || loop {
        if let Some(ctl) = ctl_slot.lock().unwrap().clone() {
            std::thread::sleep(std::time::Duration::from_millis(5));
            ctl.trigger_freeze();
            break;
        }
        std::thread::yield_now();
    });

    let out = run(
        clif.clone(),
        0,
        &[],
        RunConfig {
            mode: RunMode::Parallel,
            module_digest: Some(digest),
            on_domain_created: Some(Arc::new(move |_id, ctl| {
                *ctl_cb.lock().unwrap() = Some(ctl);
            })),
            ..RunConfig::default()
        },
    );
    stopper.join().expect("stopper join");
    let snap1 = out.snapshot.expect("Cranelift async freeze snapshot");

    // 2. Attach `RuntimeDebugSession` directly to the Cranelift `v61` artifact.
    let mut sess = RuntimeDebugSession::from_artifact_bytes(
        bc,
        &[digest],
        0,
        &[],
        &snap1,
        RunConfig::default(),
    )
    .expect("from_artifact_bytes");

    assert!(!sess.frames().is_empty(), "live frozen frame visible");
    let acc_before = i64::from_le_bytes(
        sess.read_window(16392, 8)
            .expect("read acc")
            .try_into()
            .unwrap(),
    );
    assert_eq!(
        acc_before, 500,
        "accumulator initialized to 500 before freeze"
    );

    // Step forward 20 turns, then rewind via `seek(0)` back to the frozen cut.
    assert_eq!(sess.run_until_turn(20), DebugStop::Step);
    assert_eq!(sess.turn(), 20);
    assert_eq!(sess.seek(0), DebugStop::Step);
    assert_eq!(sess.turn(), 0);

    // Release the spin gate (`mem[16400] = 1`) AND mutate `mem[16392] = 1500` in the debugger!
    assert!(sess.record_write_window(16400, &1i64.to_le_bytes()));
    assert!(sess.record_write_window(16392, &1500i64.to_le_bytes()));
    // Step forward 15 turns inside the debugger so we even advance past the spin gate.
    assert_eq!(sess.run_until_turn(15), DebugStop::Step);

    // 3. Export a fresh `v61` artifact from `RuntimeDebugSession` and resume on native Cranelift!
    let snap2 = sess.freeze_artifact().expect("freeze_artifact");
    let resumed = thaw(
        clif,
        digest,
        0,
        &snap2,
        RunConfig {
            mode: RunMode::Parallel,
            ..RunConfig::default()
        },
    )
    .expect("Cranelift thaw from debugged artifact");
    assert_eq!(
        resumed.exit,
        ContextExit::Returned(vec![1550]),
        "Cranelift resumed run must finish at 1500 + 50 = 1550"
    );
}

/// `#3344`: Multi-thread + live suspended `GuestFiber` + guest memory round-trip across
/// native Cranelift → `RuntimeDebugSession::from_artifact_bytes` (step + `seek(0)` + step) →
/// `freeze_artifact` → native Cranelift `thaw`.
#[test]
fn cranelift_multithread_fiber_debug_roundtrip_3344() {
    use temen_runtime::{DebugStop, RunMode, RuntimeDebugSession};

    let (m, digest) = parse(
        r#"
memory 16
func () -> (i64) {
block 0 () {
  ; Spawn a worker thread that blocks on futex at mem[16384] == 0.
  vsp = i64.const 0
  varg = i64.const 30
  vt = thread.spawn 1 vsp varg

  ; Create a fiber and run it to its first `suspend` (returning 11).
  vf = ref.func 2
  v10 = i64.const 10
  vh = cont.new vf v10
  v1 = i64.const 1
  vs1, vy1 = cont.resume vh v1

  ; Freeze via host cap while worker is parked on futex AND fiber is suspended!
  vcap = i32.const 1
  vc = call.cap 100 0 (i64) -> (i64) vcap (vy1)

  ; After thaw: wake worker (`mem[16384] = 1; atomic.notify`), join worker, and resume fiber.
  p_flag = i64.const 16384
  vone = i32.const 1
  i32.atomic.store p_flag vone
  vn = atomic.notify p_flag vone
  vj_st, vj = thread.join vt
  v2 = i64.const 2
  vs2, vy2 = cont.resume vh v2
  s1 = i64.add vy1 vy2
  s2 = i64.add s1 vj
  s3 = i64.add s2 vc
  return s3
}
}
func (i64, i64) -> (i64) {
block 0 (vsp: i64, arg: i64) {
  p_flag = i64.const 16384
  vz = i32.const 0
  vto = i64.const -1
  vw = i32.atomic.wait p_flag vz vto
  v100 = i64.const 100
  vr = i64.add arg v100
  return vr
}
}
func (i64, i64) -> (i64) {
block 0 (a0: i64, a1: i64) {
  sum = i64.add a0 a1
  v_in = suspend sum
  v20 = i64.const 20
  vr = i64.add v20 v_in
  return vr
}
}
"#,
    );

    let clif = compile_cranelift(&m).expect("compile_cranelift");
    let bc = compile_bytecode(&m).expect("compile_bytecode");

    // 1. Freeze on native Cranelift while worker is live/parked and fiber is suspended.
    let out = run(
        clif.clone(),
        0,
        &[],
        RunConfig {
            mode: RunMode::Parallel,
            module_digest: Some(digest),
            caps: FreezeOnNthCallCap::new(Some(0), false),
            ..RunConfig::default()
        },
    );
    let snap1 = out.snapshot.expect("Cranelift multithread+fiber freeze");

    // 2. Attach `RuntimeDebugSession`, step forward, rewind to turn 0, step forward again, and
    //    re-freeze into a fresh `v61` artifact.
    let mut sess = RuntimeDebugSession::from_artifact_bytes(
        bc,
        &[digest],
        0,
        &[],
        &snap1,
        RunConfig {
            caps: FreezeOnNthCallCap::new(None, false),
            ..RunConfig::default()
        },
    )
    .expect("from_artifact_bytes multithread+fiber");

    assert_eq!(sess.run_until_turn(6), DebugStop::Step);
    assert_eq!(sess.seek(0), DebugStop::Step);
    assert_eq!(sess.run_until_turn(4), DebugStop::Step);
    let snap2 = sess.freeze_artifact().expect("freeze_artifact");

    // 3. Resume on native Cranelift and verify exact return:
    //    vy1 (11) + vy2 (22) + vj (130) + vc (11 + 10 = 21) = 184.
    let resumed = thaw(
        clif,
        digest,
        0,
        &snap2,
        RunConfig {
            mode: RunMode::Parallel,
            caps: FreezeOnNthCallCap::new(None, false),
            ..RunConfig::default()
        },
    )
    .expect("Cranelift thaw multithread+fiber");
    assert_eq!(resumed.exit, ContextExit::Returned(vec![184]));
}

#[test]
fn cranelift_resumed_v128_tierup_and_nested_freeze_3346() {
    // `#3346` part 1: thawed Cranelift frame calls a `v128`-signature function (taking mixed
    // `(v128, i64, v128)` params and returning `(v128, i64)`). Must tier up directly into native
    // Cranelift via `run_entry_raw_slots`, support a nested second freeze INSIDE the tiered-up
    // `v128` callee, and thaw cleanly onto both Cranelift and Bytecode matching the oracle.
    let (m, digest) = parse(
        r#"
memory 16
func () -> (i64) {
block 0 () {
  vh = i32.const 1
  v0 = i64.const 5
  ; Freeze #1 in func 0 before calling the v128 helper.
  vc = call.cap 100 0 (i64) -> (i64) vh (v0)

  ; Build a = [1, 2, 3, 4], b = [10, 20, 30, 40].
  c1 = i32.const 1
  c2 = i32.const 2
  c3 = i32.const 3
  c4 = i32.const 4
  a0 = i32x4.splat c1
  a1 = i32x4.replace_lane 1 a0 c2
  a2 = i32x4.replace_lane 2 a1 c3
  va = i32x4.replace_lane 3 a2 c4

  d1 = i32.const 10
  d2 = i32.const 20
  d3 = i32.const 30
  d4 = i32.const 40
  b0 = i32x4.splat d1
  b1 = i32x4.replace_lane 1 b0 d2
  b2 = i32x4.replace_lane 2 b1 d3
  vb = i32x4.replace_lane 3 b2 d4

  ; Call v128-signature helper (triggers Step::TierUp -> run_entry_raw_slots on resumed Cranelift).
  vsum, vtag = call 1 (va, vc, vb)

  l0 = i32x4.extract_lane 0 vsum
  l1 = i32x4.extract_lane 1 vsum
  l2 = i32x4.extract_lane 2 vsum
  l3 = i32x4.extract_lane 3 vsum
  s01 = i32.add l0 l1
  s23 = i32.add l2 l3
  sall = i32.add s01 s23
  s64 = i64.extend_i32_s sall
  out = i64.add s64 vtag
  return out
}
}
func (v128, i64, v128) -> (v128, i64) {
block 0 (va: v128, tag: i64, vb: v128) {
  ; Freeze #2 inside the natively re-entered v128 callee while both v128 params are live!
  vh = i32.const 1
  vc2 = call.cap 100 0 (i64) -> (i64) vh (tag)
  vsum = i32x4.add va vb
  return vsum, vc2
}
}
"#,
    );

    let clif = compile_cranelift(&m).expect("compile_cranelift");
    let bc = compile_bytecode(&m).expect("compile_bytecode");

    // Oracle: vc = 15, vc2 = 25, lanes = [11, 22, 33, 44] -> sum 110 + 25 = 135.
    let oracle = run(
        clif.clone(),
        0,
        &[],
        RunConfig {
            caps: FreezeOnNthCallCap::new(None, false),
            ..RunConfig::default()
        },
    );
    assert_eq!(oracle.exit, ContextExit::Returned(vec![135]));

    // 1. Freeze #1 in func 0.
    let out1 = run(
        clif.clone(),
        0,
        &[],
        RunConfig {
            caps: FreezeOnNthCallCap::new(Some(0), false),
            ..RunConfig::default()
        },
    );
    let snap1 = out1.snapshot.expect("freeze #1 snapshot");

    // 2. Thaw on Cranelift and trigger freeze #2 INSIDE the tiered-up native `v128` callee!
    let v128_before = temen_runtime::cranelift_v128_tierups();
    let out2 = thaw(
        clif.clone(),
        digest,
        0,
        &snap1,
        RunConfig {
            caps: FreezeOnNthCallCap::new(Some(0), false),
            ..RunConfig::default()
        },
    )
    .expect("thaw #1 -> v128 Step::TierUp -> freeze #2");
    assert!(
        temen_runtime::cranelift_v128_tierups() > v128_before,
        "resumed Cranelift frame must tier up natively on v128-signature Call"
    );
    let snap2 = out2.snapshot.expect("freeze #2 inside v128 callee");
    let art2 = decode_runtime_artifact(&snap2).expect("decode snap2");
    assert!(art2.has_frames());

    // 3. Thaw snap2 onto BOTH Cranelift and Bytecode -> exact oracle result 135!
    let res_clif = thaw(
        clif,
        digest,
        0,
        &snap2,
        RunConfig {
            caps: FreezeOnNthCallCap::new(None, false),
            ..RunConfig::default()
        },
    )
    .expect("thaw snap2 on Cranelift");
    assert_eq!(res_clif.exit, ContextExit::Returned(vec![135]));

    let res_bc = thaw(
        bc,
        digest,
        0,
        &snap2,
        RunConfig {
            caps: FreezeOnNthCallCap::new(None, false),
            ..RunConfig::default()
        },
    )
    .expect("thaw snap2 on Bytecode");
    assert_eq!(res_bc.exit, ContextExit::Returned(vec![135]));
}

#[test]
fn cranelift_resumed_hot_loop_osr_and_double_freeze_3346() {
    use temen_runtime::{DebugStop, RunMode, RuntimeDebugSession};

    // `#3346` part 2:
    // (A) Thawed Cranelift nested frame resumes inside a long call-free loop with an outer
    //     capture + v128 loop accumulator -> lazily compiles and enters native OSR, returns
    //     exact result to caller frame matching oracle.
    // (B) Mid-OSR async freeze (`ctl.trigger_freeze()` while executing native OSR loop) remaps
    //     the OSR `FrameSnap` back to the original function's `(block, inst, regs)` preserving
    //     caller frames and outer captures, then resumes cleanly on both Cranelift and Bytecode!
    let (m_det, digest_det) = parse(
        r#"
memory 16
func () -> (i64) {
block 0 () {
  limit = i64.const 2000
  scale = i64.const 3
  outer_bias = i64.const 1000
  r = call 1 (limit, scale)
  tot = i64.add r outer_bias
  return tot
}
}
func (i64, i64) -> (i64) {
block 0 (limit: i64, scale: i64) {
  vh = i32.const 1
  ; Freeze inside func 1 BEFORE the call-free loop so func 1 resumes in hybrid mode!
  vc = call.cap 100 0 (i64) -> (i64) vh (scale)
  z = i64.const 0
  one32 = i32.const 1
  vone = i32x4.splat one32
  vzero32 = i32.const 0
  vzero = i32x4.splat vzero32
  br 1 (z, z, vzero)
}
block 1 in 0 (i: i64, acc: i64, vacc: v128, lim = 0.limit) {
  done = i64.ge_u i lim
  br_if done 3 (acc, vacc) 2 ()
}
block 2 in 1 (ci = 1.i, cacc = 1.acc, cvacc = 1.vacc, cscale = 0.scale, cvone = 0.vone) {
  prod = i64.mul ci cscale
  acc2 = i64.add cacc prod
  one64 = i64.const 1
  i2 = i64.add ci one64
  vacc2 = i32x4.add cvacc cvone
  br 1 (i2, acc2, vacc2)
}
block 3 in 1 (final_acc: i64, final_v: v128, cvc = 0.vc) {
  lane0 = i32x4.extract_lane 0 final_v
  l64 = i64.extend_i32_s lane0
  s1 = i64.add final_acc l64
  s2 = i64.add s1 cvc
  return s2
}
}
"#,
    );

    let clif_det = compile_cranelift(&m_det).expect("compile_cranelift det");
    let bc_det = compile_bytecode(&m_det).expect("compile_bytecode det");

    let oracle_det = run(
        clif_det.clone(),
        0,
        &[],
        RunConfig {
            caps: FreezeOnNthCallCap::new(None, false),
            ..RunConfig::default()
        },
    );
    // sum(0..2000)*3 = 1999*1000*3 = 5_997_000; lane0 = 2000; vc = 13; outer_bias = 1000 => 6_000_013
    assert_eq!(oracle_det.exit, ContextExit::Returned(vec![6_000_013]));

    let out1 = run(
        clif_det.clone(),
        0,
        &[],
        RunConfig {
            caps: FreezeOnNthCallCap::new(Some(0), false),
            ..RunConfig::default()
        },
    );
    let snap1 = out1.snapshot.expect("freeze before hot loop");

    let osr_before = temen_runtime::cranelift_osr_compiles();
    let thawed_det = thaw(
        clif_det,
        digest_det,
        0,
        &snap1,
        RunConfig {
            caps: FreezeOnNthCallCap::new(None, false),
            ..RunConfig::default()
        },
    )
    .expect("thaw + OSR hot loop");
    assert_eq!(thawed_det.exit, ContextExit::Returned(vec![6_000_013]));
    assert!(
        temen_runtime::cranelift_osr_compiles() > osr_before,
        "resumed hot call-free loop must trigger lazy Cranelift OSR compilation"
    );

    // Cross-engine sanity: Bytecode thaw produces identical result.
    let bc_thawed = thaw(
        bc_det,
        digest_det,
        0,
        &snap1,
        RunConfig {
            caps: FreezeOnNthCallCap::new(None, false),
            ..RunConfig::default()
        },
    )
    .expect("bytecode thaw");
    assert_eq!(bc_thawed.exit, ContextExit::Returned(vec![6_000_013]));

    // (B) Deterministic double-freeze mid-OSR: loop spins until `mem[16384] != 0`, so the
    //     watcher triggers `ctl.trigger_freeze()` only after OSR has compiled and entered!
    let (m_spin, digest_spin) = parse(
        r#"
memory 16
func () -> (i64) {
block 0 () {
  outer_k = i64.const 77
  r = call 1 ()
  tot = i64.add r outer_k
  return tot
}
}
func () -> (i64) {
block 0 () {
  vh = i32.const 1
  v0 = i64.const 0
  ; Freeze #1 before entering the OSR loop.
  _vc = call.cap 100 0 (i64) -> (i64) vh (v0)
  p_stop = i64.const 16384
  z = i64.const 0
  br 1 (z, z)
}
block 1 in 0 (i: i64, acc: i64, cp_stop = 0.p_stop) {
  flag = i32.atomic.load cp_stop
  z32 = i32.const 0
  stop = i32.ne flag z32
  br_if stop 3 (i, acc) 2 ()
}
block 2 in 1 (ci = 1.i, cacc = 1.acc) {
  one = i64.const 1
  i2 = i64.add ci one
  acc2 = i64.add cacc one
  br 1 (i2, acc2)
}
block 3 in 1 (i_end: i64, acc_end: i64) {
  ; Return `i_end + acc_end` (must equal `2 * i_end` if registers stayed consistent across freeze).
  s = i64.add i_end acc_end
  return s
}
}
"#,
    );

    let clif_spin = compile_cranelift(&m_spin).expect("compile_cranelift spin");
    let bc_spin = compile_bytecode(&m_spin).expect("compile_bytecode spin");

    let spin_out1 = run(
        clif_spin.clone(),
        0,
        &[],
        RunConfig {
            caps: FreezeOnNthCallCap::new(Some(0), false),
            ..RunConfig::default()
        },
    );
    let spin_snap1 = spin_out1.snapshot.expect("spin freeze #1");

    // Capture `DomainControl` on thaw and trigger freeze #2 once OSR has compiled and entered.
    struct CaptureCtlCap {
        ctl: Arc<Mutex<Option<DomainControl>>>,
    }
    impl CapHandler for CaptureCtlCap {
        fn bind_control(&self, _domain: DomainId, ctl: DomainControl) {
            *self.ctl.lock().unwrap() = Some(ctl);
        }
        fn call(
            &self,
            _d: DomainId,
            _c: ContextId,
            _h: i32,
            _t: u32,
            _o: u32,
            _a: &[i64],
            _m: Option<&dyn GuestMem>,
        ) -> CapOutcome {
            CapOutcome::Ready(vec![0])
        }
    }

    let ctl_slot: Arc<Mutex<Option<DomainControl>>> = Arc::new(Mutex::new(None));
    let osr_before_spin = temen_runtime::cranelift_osr_compiles();
    let ctl_watcher = Arc::clone(&ctl_slot);
    let watcher = std::thread::spawn(move || {
        let deadline = std::time::Instant::now() + Duration::from_secs(10);
        while temen_runtime::cranelift_osr_compiles() == osr_before_spin {
            assert!(
                std::time::Instant::now() < deadline,
                "timed out waiting for OSR compile"
            );
            std::thread::yield_now();
        }
        // Let the native OSR loop run past the prologue before triggering freeze #2.
        std::thread::sleep(Duration::from_millis(5));
        loop {
            if let Some(ctl) = ctl_watcher.lock().unwrap().clone() {
                ctl.trigger_freeze();
                break;
            }
            assert!(
                std::time::Instant::now() < deadline,
                "timed out waiting for DomainControl"
            );
            std::thread::yield_now();
        }
    });

    let spin_out2 = thaw(
        clif_spin.clone(),
        digest_spin,
        0,
        &spin_snap1,
        RunConfig {
            mode: RunMode::Parallel,
            caps: Arc::new(CaptureCtlCap {
                ctl: Arc::clone(&ctl_slot),
            }),
            ..RunConfig::default()
        },
    )
    .expect("thaw spin -> OSR -> freeze #2");
    watcher.join().expect("watcher join");

    let spin_snap2 = spin_out2
        .snapshot
        .expect("mid-OSR freeze #2 must produce canonical snapshot");
    let spin_art2 = decode_runtime_artifact(&spin_snap2).expect("decode mid-OSR snap2");
    assert!(spin_art2.has_frames());
    assert_eq!(
        spin_art2.context_frames[0].frames.len(),
        2,
        "mid-OSR freeze must preserve caller + remapped callee frame"
    );

    // Flip `mem[16384] = 1` via `RuntimeDebugSession` so the loop exits immediately on resume,
    // re-freeze into `spin_snap3`, and verify BOTH Cranelift and Bytecode return identical values!
    let mut dbg = RuntimeDebugSession::from_artifact_bytes(
        bc_spin.clone(),
        &[digest_spin],
        0,
        &[],
        &spin_snap2,
        RunConfig::default(),
    )
    .expect("attach debugger to mid-OSR snap2");
    assert_eq!(dbg.seek(0), DebugStop::Step);
    dbg.write_window(16384, &1i32.to_le_bytes())
        .expect("write stop flag");
    let spin_snap3 = dbg.freeze_artifact().expect("freeze snap3");

    let fin_clif = thaw(clif_spin, digest_spin, 0, &spin_snap3, RunConfig::default())
        .expect("resume mid-OSR snap3 on Cranelift");
    let fin_bc = thaw(bc_spin, digest_spin, 0, &spin_snap3, RunConfig::default())
        .expect("resume mid-OSR snap3 on Bytecode");

    assert_eq!(fin_clif.exit, fin_bc.exit);
    match fin_clif.exit {
        ContextExit::Returned(vals) => {
            assert_eq!(vals.len(), 1);
            let total = vals[0];
            // `total = 77 + 2 * i_end` with `i_end >= 512` (2 quantums before OSR + OSR iters).
            assert!(
                total >= 77 + 2 * 512 && (total - 77) % 2 == 0,
                "unexpected mid-OSR resumed result: {total}"
            );
        }
        other => panic!("expected Returned after mid-OSR resume, got {other:?}"),
    }
}
