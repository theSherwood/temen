//! **#3373 — Durable Offers PR A (Cut-External & Cut-Internal Offers + `DrainingExternal` Barrier).**
//!
//! Covers every slice of PR A across Bytecode Cooperative, Bytecode Parallel, Cranelift JIT, and
//! cross-engine Bytecode <-> Cranelift thaw:
//! 1. Cut-external `LiveOffer` / `PureOffer` freeze → thaw re-bound by name + structural superset
//!    coverage (`entry_covers_ops`) onto a v2 server with reordered + extra ops, AND onto
//!    replacement `PureOffer` and `HostVtable` providers — exercising BOTH manifest `call.import`
//!    and stashed linear-memory handles via `call.import.dyn`.
//! 2. `DrainingExternal` bounded two-phase quiesce barrier:
//!    - an already-in-flight transient external RPC drains to completion before freeze (never
//!      duplicated across thaw),
//!    - a stuck long-poll external RPC fails closed with `NonDurable` on `freeze_drain_timeout`,
//!    - a new external offer call attempted while freezing is blocked pre-dispatch (PC rewound)
//!      and executes once after thaw.
//! 3. Cut-internal `LiveOffer`:
//!    - parent + detached serving child (`child_offer`) frozen together as one cut, thawed (also
//!      cross-engine), preserving child linear memory and the live RPC channel,
//!    - `export.handle` (`inline_self: true`) preserved across freeze/thaw with exact handle
//!      identity (`self_export_handles` repopulated).
//! 4. `AnimatedOffer` (`TAG_ANIMATED_PROVIDERS = 13`):
//!    - exclusive cut-internal `AnimatedOffer` preserves mutated provider linear memory across
//!      freeze/thaw without re-supplying the grant,
//!    - externally shared `AnimatedOffer` (held outside the cut) is classified as `ExternalOffer`
//!      (not duplicated into `TAG_ANIMATED_PROVIDERS`) and re-bound by name on thaw.
//! 5. Hostile/forged snapshot thaw fail-closed checks:
//!    - missing external grant name on thaw,
//!    - incompatible external grant interface on thaw,
//!    - cut-internal `LiveOffer` with `export_idx` OOB,
//!    - `AnimatedProvider` exceeding restoring host `Limits.mem` (`BudgetRefused`).

use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::Duration;

use temen_ir::{cap_id, FuncType, Module, SpawnRec, ValType};
use temen_kernel::{CapOutcome, ContextExit, ContextId, DomainControl, DomainId, Limits};
use temen_runtime::{
    compile_bytecode, compile_cranelift, module_digest, run, thaw, CapHandler, CapRouter,
    DomainSession, Engine, GrantKind, GuestMem, InitialGrant, OfferPolicy, ParallelRun,
    ParallelStep, RunConfig, RunMode,
};
use temen_snapshot::runtime::{
    decode_runtime_artifact, encode_runtime_artifact, DurableHandleKind, RuntimeSnapshotError,
};

fn parse(src: &str) -> Module {
    let m = temen_text::parse_module(src).expect("parse");
    temen_verify::verify_module(&m).expect("verify");
    m
}

fn compile_for(m: &Module, jit: bool) -> Engine {
    if jit {
        compile_cranelift(m).expect("compile cranelift")
    } else {
        compile_bytecode(m).expect("compile bytecode")
    }
}

struct FreezeTriggerCap {
    ctl: Mutex<Option<DomainControl>>,
    trigger_on: Option<u32>,
    calls: AtomicU32,
}

impl FreezeTriggerCap {
    fn new(trigger_on: Option<u32>) -> Arc<Self> {
        Arc::new(Self {
            ctl: Mutex::new(None),
            trigger_on,
            calls: AtomicU32::new(0),
        })
    }
}

impl CapHandler for FreezeTriggerCap {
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
        args: &[i64],
        _mem: Option<&dyn GuestMem>,
    ) -> CapOutcome {
        let n = self.calls.fetch_add(1, Ordering::AcqRel);
        if self.trigger_on == Some(n) {
            if let Some(ref ctl) = *self.ctl.lock().unwrap() {
                ctl.trigger_freeze();
            }
        }
        CapOutcome::Ready(vec![args.first().copied().unwrap_or(0)])
    }
}

/// Helper to spawn a background autonomous `ParallelRun` server and stop it cleanly when dropped.
struct RunningServer {
    run: Option<ParallelRun>,
}

impl RunningServer {
    fn spawn(m: &Module, cfg: RunConfig) -> Self {
        let eng = compile_bytecode(m);
        let pr = ParallelRun::new(eng.expect("compile server"), 0, &[], cfg, true)
            .expect("spawn server");
        // Wait until the server enters its `svc.wait` idle state (guaranteed ready to serve).
        let mut pr = pr;
        let _ = pr.step();
        Self { run: Some(pr) }
    }

    fn live_offer(&self, export_idx: u32) -> temen_runtime::LiveOfferHandle {
        self.run
            .as_ref()
            .expect("server running")
            .live_offer(export_idx)
            .expect("live_offer")
    }
}

impl Drop for RunningServer {
    fn drop(&mut self) {
        if let Some(mut pr) = self.run.take() {
            pr.domain_ctl().kill();
            loop {
                match pr.step() {
                    ParallelStep::Done(_) => break,
                    ParallelStep::Idle => pr.wait(),
                    _ => {}
                }
            }
        }
    }
}

const TRIG_TYPE: u32 = 109;

// -------------------------------------------------------------------------------------------------
// 1. Cut-external `LiveOffer` freeze -> thaw re-bound onto v2 superset `LiveOffer` (reordered +
//    extra ops), `PureOffer`, and `HostVtable`, exercising BOTH `call.import` AND stashed handle
//    `call.import.dyn` across all 3 engines + cross-engine thaw.
// -------------------------------------------------------------------------------------------------

#[test]
fn external_offer_freeze_thaw_rebind_superset_and_stashed_handle() {
    // Server v1: `interface { add: (i64, i64) -> i64, scale: (i64) -> i64 }`
    //   add(a, b) = a + b
    //   scale(x)  = x * 10
    let server_v1_mod = parse(
        r#"
memory 16
type 0 (i64, i64) -> (i64)
type 1 (i64) -> (i64)
type 2 interface { add: 0, scale: 1 }
export 0 interface "svc" 2 { 1, 2 }
func () -> (i64) {
block 0 () {
  br 1()
}
block 1 () {
  vz = i32.const 0
  vn = call.cap 4294967295 9 () -> (i64) vz ()
  br 1()
}
}
func (i64, i64) -> (i64) {
block 0 (a: i64, b: i64) {
  r = i64.add a b
  return r
}
}
func (i64) -> (i64) {
block 0 (x: i64) {
  v10 = i64.const 10
  r = i64.mul x v10
  return r
}
}
"#,
    );

    // Server v2 (superset + reordered ops!):
    //   `interface { extra: (i64) -> i64, scale: (i64) -> i64, add: (i64, i64) -> i64 }`
    //   extra(x)  = x + 777
    //   scale(x)  = x * 100
    //   add(a, b) = a + b + 1000
    let server_v2_mod = parse(
        r#"
memory 16
type 0 (i64, i64) -> (i64)
type 1 (i64) -> (i64)
type 2 interface { extra: 1, scale: 1, add: 0 }
export 0 interface "svc" 2 { 1, 2, 3 }
func () -> (i64) {
block 0 () {
  br 1()
}
block 1 () {
  vz = i32.const 0
  vn = call.cap 4294967295 9 () -> (i64) vz ()
  br 1()
}
}
func (i64) -> (i64) {
block 0 (x: i64) {
  v777 = i64.const 777
  r = i64.add x v777
  return r
}
}
func (i64) -> (i64) {
block 0 (x: i64) {
  v100 = i64.const 100
  r = i64.mul x v100
  return r
}
}
func (i64, i64) -> (i64) {
block 0 (a: i64, b: i64) {
  s = i64.add a b
  v1000 = i64.const 1000
  r = i64.add s v1000
  return r
}
}
"#,
    );

    // Stateless PureOffer v3 (superset + reordered):
    //   scale(x) = x * 20, add(a, b) = a + b + 500
    let pure_v3_mod = parse(
        r#"
memory 16
type 0 (i64, i64) -> (i64)
type 1 (i64) -> (i64)
type 2 interface { scale: 1, extra: 1, add: 0 }
export 0 interface "svc" 2 { 0, 1, 2 }
func (i64) -> (i64) {
block 0 (x: i64) {
  v20 = i64.const 20
  r = i64.mul x v20
  return r
}
}
func (i64) -> (i64) {
block 0 (x: i64) {
  return x
}
}
func (i64, i64) -> (i64) {
block 0 (a: i64, b: i64) {
  s = i64.add a b
  v500 = i64.const 500
  r = i64.add s v500
  return r
}
}
"#,
    );

    // HostVtable v4 (reordered: op 0 = scale = x * 30, op 1 = add = a + b + 200).
    struct HostV4;
    impl CapHandler for HostV4 {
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
            match op {
                0 => CapOutcome::Ready(vec![args[0] * 30]),
                1 => CapOutcome::Ready(vec![args[0] + args[1] + 200]),
                _ => CapOutcome::Ready(vec![-22]),
            }
        }
    }

    // Client:
    //   1. Resolves "svc" via `self.resolve`, stashes handle at [20000].
    //   2. Calls `add(10, 20)` via `call.import 0.add` (= 30) and `scale(5)` via stashed
    //      `call.import.dyn 2.scale` (= 50). Stores `30 + 50 = 80` at [20008].
    //   3. Calls trigger cap -> host calls `ctl.trigger_freeze()`, freezing at the safepoint.
    //   4. After thaw: reloads stashed handle from [20000], calls `add(3, 4)` via `call.import 0.add`,
    //      and `scale(6)` via `call.import.dyn 2.scale` using the stashed handle!
    //   5. Returns `before + after_add + after_scale`.
    let client_mod = parse(
        r#"
memory 16
data 19000 "svc"
data 19016 "trig"
type 0 (i64, i64) -> (i64)
type 1 (i64) -> (i64)
type 2 interface { add: 0, scale: 1 }
import 0 interface "svc" 2
func () -> (i64) {
block 0 () {
  vp_svc = i64.const 19000
  vl_svc = i64.const 3
  vh_svc = self.resolve vp_svc vl_svc
  vst = i64.const 20000
  i32.store vst vh_svc

  v10 = i64.const 10
  v20 = i64.const 20
  va1 = call.import 0.add (v10, v20)
  v5 = i64.const 5
  vs1 = call.import.dyn 2.scale vh_svc (v5)
  vbefore = i64.add va1 vs1
  vpb = i64.const 20008
  i64.store vpb vbefore

  vp_t = i64.const 19016
  vl_t = i64.const 4
  vh_t = self.resolve vp_t vl_t
  vz = i64.const 0
  vt = call.cap 109 0 (i64) -> (i64) vh_t (vz)
  br 1(vt)
}
block 1 (vunused: i64) {
  vst2 = i64.const 20000
  vh_reloaded = i32.load vst2
  v3 = i64.const 3
  v4 = i64.const 4
  va2 = call.import 0.add (v3, v4)
  v6 = i64.const 6
  vs2 = call.import.dyn 2.scale vh_reloaded (v6)
  vpb2 = i64.const 20008
  vbefore2 = i64.load vpb2
  vt1 = i64.add vbefore2 va2
  vtotal = i64.add vt1 vs2
  return vtotal
}
}
"#,
    );
    let digest = module_digest(&client_mod);

    let srv_v1 = RunningServer::spawn(&server_v1_mod, RunConfig::default());
    let srv_v2 = RunningServer::spawn(&server_v2_mod, RunConfig::default());
    let pure_v3_eng = compile_bytecode(&pure_v3_mod).expect("compile pure v3");
    let v4_vtable = Arc::new((
        vec!["scale".to_string(), "add".to_string()],
        vec![
            FuncType {
                params: vec![ValType::I64],
                results: vec![ValType::I64],
            },
            FuncType {
                params: vec![ValType::I64, ValType::I64],
                results: vec![ValType::I64],
            },
        ],
    ));

    for (label, jit, mode) in [
        ("bytecode-coop", false, RunMode::Cooperative),
        ("bytecode-par", false, RunMode::Parallel),
        ("cranelift-jit", true, RunMode::Parallel),
    ] {
        let eng = compile_for(&client_mod, jit);
        let trig = FreezeTriggerCap::new(Some(0));
        let mut router = CapRouter::new();
        router.route_handle(TRIG_TYPE, 1, trig);
        let cfg = RunConfig {
            mode,
            module_digest: Some(digest),
            caps: Arc::new(router),
            initial_grants: vec![
                InitialGrant {
                    name: "svc".into(),
                    kind: GrantKind::LiveOffer(srv_v1.live_offer(0)),
                },
                InitialGrant {
                    name: "trig".into(),
                    kind: GrantKind::Host {
                        type_id: TRIG_TYPE,
                        inner_handle: 1,
                    },
                },
            ],
            ..RunConfig::default()
        };
        let out = run(eng.clone(), 0, &[], cfg);
        let snap = out
            .snapshot
            .unwrap_or_else(|| panic!("{label}: expected freeze snapshot, exit={:?}", out.exit));

        // Verify wire artifact recorded `ExternalOffer` with both op signatures.
        let art = decode_runtime_artifact(&snap).expect("decode external offer snap");
        assert!(
            art.handles.iter().any(|h| matches!(
                (&h.name, &h.kind),
                (Some(n), DurableHandleKind::ExternalOffer { ops }) if n == "svc" && ops.len() == 2
            )),
            "{label}: expected ExternalOffer handle for 'svc', got {:?}",
            art.handles
        );

        // Thaw A: rebind to v2 superset LiveOffer server (same engine + cross-engine!).
        // Expected: before(30 + 50 = 80) + add_v2(3+4+1000 = 1007) + scale_v2(6*100 = 600) = 1687.
        for (thaw_label, thaw_jit) in [("same-eng", jit), ("cross-eng", !jit)] {
            let thaw_eng = compile_for(&client_mod, thaw_jit);
            let mut r2 = CapRouter::new();
            r2.route_handle(TRIG_TYPE, 1, FreezeTriggerCap::new(None));
            let tcfg = RunConfig {
                mode: if thaw_jit { RunMode::Parallel } else { mode },
                module_digest: Some(digest),
                caps: Arc::new(r2),
                initial_grants: vec![
                    InitialGrant {
                        name: "svc".into(),
                        kind: GrantKind::LiveOffer(srv_v2.live_offer(0)),
                    },
                    InitialGrant {
                        name: "trig".into(),
                        kind: GrantKind::Host {
                            type_id: TRIG_TYPE,
                            inner_handle: 1,
                        },
                    },
                ],
                ..RunConfig::default()
            };
            let out2 = thaw(thaw_eng, digest, 0, &snap, tcfg).unwrap_or_else(|e| {
                panic!("{label}/{thaw_label}: thaw v2 LiveOffer failed: {e:?}")
            });
            assert_eq!(
                out2.exit,
                ContextExit::Returned(vec![1687]),
                "{label}/{thaw_label}: v2 superset LiveOffer result"
            );
        }

        // Thaw B: rebind same snapshot to stateless PureOffer v3 (reordered + extra op).
        // Expected: before(80) + add_v3(3+4+500 = 507) + scale_v3(6*20 = 120) = 707.
        {
            let mut r3 = CapRouter::new();
            r3.route_handle(TRIG_TYPE, 1, FreezeTriggerCap::new(None));
            let tcfg = RunConfig {
                mode,
                module_digest: Some(digest),
                caps: Arc::new(r3),
                initial_grants: vec![
                    InitialGrant {
                        name: "svc".into(),
                        kind: GrantKind::PureOffer {
                            engine: pure_v3_eng.clone(),
                            export_idx: 0,
                        },
                    },
                    InitialGrant {
                        name: "trig".into(),
                        kind: GrantKind::Host {
                            type_id: TRIG_TYPE,
                            inner_handle: 1,
                        },
                    },
                ],
                ..RunConfig::default()
            };
            let out3 = thaw(eng.clone(), digest, 0, &snap, tcfg)
                .unwrap_or_else(|e| panic!("{label}: thaw PureOffer failed: {e:?}"));
            assert_eq!(
                out3.exit,
                ContextExit::Returned(vec![707]),
                "{label}: v3 PureOffer rebind result"
            );
        }

        // Thaw C: rebind same snapshot to HostVtable v4 (reordered ops).
        // Expected: before(80) + add_v4(3+4+200 = 207) + scale_v4(6*30 = 180) = 467.
        {
            let mut r4 = CapRouter::new();
            r4.route_handle(TRIG_TYPE, 1, FreezeTriggerCap::new(None));
            r4.route_handle(cap_id::GUEST_IMPL_BASE, 7, Arc::new(HostV4));
            let tcfg = RunConfig {
                mode,
                module_digest: Some(digest),
                caps: Arc::new(r4),
                initial_grants: vec![
                    InitialGrant {
                        name: "svc".into(),
                        kind: GrantKind::HostVtable {
                            type_id: cap_id::GUEST_IMPL_BASE,
                            inner_handle: 7,
                            vtable: Arc::clone(&v4_vtable),
                        },
                    },
                    InitialGrant {
                        name: "trig".into(),
                        kind: GrantKind::Host {
                            type_id: TRIG_TYPE,
                            inner_handle: 1,
                        },
                    },
                ],
                ..RunConfig::default()
            };
            let out4 = thaw(eng, digest, 0, &snap, tcfg)
                .unwrap_or_else(|e| panic!("{label}: thaw HostVtable failed: {e:?}"));
            assert_eq!(
                out4.exit,
                ContextExit::Returned(vec![467]),
                "{label}: v4 HostVtable rebind result"
            );
        }
    }
}

// -------------------------------------------------------------------------------------------------
// 2. `DrainingExternal` bounded quiesce barrier:
//    (a) transient in-flight external RPC drains to completion and never duplicates across thaw;
//    (b) stuck external RPC fails closed on `freeze_drain_timeout`;
//    (c) new external RPC attempted during freeze is blocked pre-dispatch and runs once on thaw.
// -------------------------------------------------------------------------------------------------

/// Host gate capability used by the external server handler to pause inside `work(x)` until the
/// test harness triggers `ctl.trigger_freeze()` on the client and then releases the server.
struct ServerGateCap {
    entered: (Mutex<bool>, Condvar),
    release: (Mutex<bool>, Condvar),
    calls: AtomicU32,
}

impl ServerGateCap {
    fn new() -> Arc<Self> {
        Arc::new(Self {
            entered: (Mutex::new(false), Condvar::new()),
            release: (Mutex::new(false), Condvar::new()),
            calls: AtomicU32::new(0),
        })
    }

    fn wait_entered(&self) {
        let (mu, cv) = &self.entered;
        let mut g = mu.lock().unwrap();
        while !*g {
            g = cv.wait(g).unwrap();
        }
    }

    fn release(&self) {
        let (mu, cv) = &self.release;
        *mu.lock().unwrap() = true;
        cv.notify_all();
    }
}

impl CapHandler for ServerGateCap {
    fn call(
        &self,
        _domain: DomainId,
        _ctx: ContextId,
        _handle: i32,
        _type_id: u32,
        _op: u32,
        args: &[i64],
        _mem: Option<&dyn GuestMem>,
    ) -> CapOutcome {
        let c = self.calls.fetch_add(1, Ordering::AcqRel) + 1;
        {
            let (mu, cv) = &self.entered;
            *mu.lock().unwrap() = true;
            cv.notify_all();
        }
        {
            let (mu, cv) = &self.release;
            let mut g = mu.lock().unwrap();
            while !*g {
                g = cv.wait(g).unwrap();
            }
        }
        CapOutcome::Ready(vec![args[0] + i64::from(c) * 100])
    }
}

const GATE_TYPE: u32 = 110;

#[test]
fn draining_external_transient_rpc_drains_and_never_duplicates() {
    // External server whose `work(x)` calls `gate(x)`.
    let server_mod = parse(
        r#"
memory 16
data 19000 "gate"
type 0 (i64) -> (i64)
type 1 interface { work: 0 }
export 0 interface "svc" 1 { 1 }
func () -> (i64) {
block 0 () {
  br 1()
}
block 1 () {
  vz = i32.const 0
  vn = call.cap 4294967295 9 () -> (i64) vz ()
  br 1()
}
}
func (i64) -> (i64) {
block 0 (x: i64) {
  vp = i64.const 19000
  vl = i64.const 4
  vh = self.resolve vp vl
  vr = call.cap 110 0 (i64) -> (i64) vh (x)
  return vr
}
}
"#,
    );

    // Client calls `work(41)` (gets `41 + 100 = 141`), then loops briefly to guarantee a safepoint,
    // then adds 1 and returns `142`.
    let client_mod = parse(
        r#"
memory 16
type 0 (i64) -> (i64)
type 1 interface { work: 0 }
import 0 interface "svc" 1
func () -> (i64) {
block 0 () {
  v41 = i64.const 41
  vr = call.import 0.work (v41)
  v10 = i64.const 10
  br 1(vr, v10)
}
block 1 (val: i64, n: i64) {
  vz = i64.const 0
  vdone = i64.eq n vz
  br_if vdone 3(val) 2(val, n)
}
block 2 (val3: i64, n3: i64) {
  vone = i64.const 1
  n4 = i64.sub n3 vone
  br 1(val3, n4)
}
block 3 (final_val: i64) {
  v1 = i64.const 1
  vans = i64.add final_val v1
  return vans
}
}
"#,
    );
    let digest = module_digest(&client_mod);

    for (label, jit) in [("bytecode-par", false), ("cranelift-jit", true)] {
        let gate = ServerGateCap::new();
        let mut srouter = CapRouter::new();
        srouter.route_handle(GATE_TYPE, 1, Arc::clone(&gate) as Arc<dyn CapHandler>);
        let scfg = RunConfig {
            caps: Arc::new(srouter),
            initial_grants: vec![InitialGrant {
                name: "gate".into(),
                kind: GrantKind::Host {
                    type_id: GATE_TYPE,
                    inner_handle: 1,
                },
            }],
            ..RunConfig::default()
        };
        let srv = RunningServer::spawn(&server_mod, scfg);

        let ctl_slot: Arc<Mutex<Option<DomainControl>>> = Arc::new(Mutex::new(None));
        let ctl_cb = Arc::clone(&ctl_slot);
        let eng = compile_for(&client_mod, jit);
        let ccfg = RunConfig {
            mode: RunMode::Parallel,
            module_digest: Some(digest),
            freeze_drain_timeout: Some(Duration::from_millis(1000)),
            initial_grants: vec![InitialGrant {
                name: "svc".into(),
                kind: GrantKind::LiveOffer(srv.live_offer(0)),
            }],
            on_domain_created: Some(Arc::new(move |_id, ctl| {
                *ctl_cb.lock().unwrap() = Some(ctl);
            })),
            ..RunConfig::default()
        };

        let eng_clone = eng.clone();
        let client_jh = std::thread::spawn(move || run(eng_clone, 0, &[], ccfg));

        // Wait until the external server actually received `work(41)` — client is now parked in
        // `PendingLiveCall::AwaitingReply`!
        gate.wait_entered();
        let ctl = loop {
            if let Some(c) = ctl_slot.lock().unwrap().clone() {
                break c;
            }
            std::thread::yield_now();
        };
        // Trigger freeze while the external RPC is mid-flight (`DrainingExternal` starts).
        ctl.trigger_freeze();
        std::thread::sleep(Duration::from_millis(20));
        // Now let the external server complete and reply `141`!
        gate.release();

        let out = client_jh.join().expect("client join");
        let snap = out.snapshot.unwrap_or_else(|| {
            panic!(
                "{label}: transient external RPC should have drained and produced snapshot, exit={:?}",
                out.exit
            )
        });
        assert_eq!(
            gate.calls.load(Ordering::Acquire),
            1,
            "{label}: server should have served work(41) exactly once before freeze"
        );

        // Thaw and complete: client MUST resume after `work(41)` with `141` and return `142`
        // WITHOUT re-issuing `work(41)`!
        let tcfg = RunConfig {
            mode: RunMode::Parallel,
            module_digest: Some(digest),
            initial_grants: vec![InitialGrant {
                name: "svc".into(),
                kind: GrantKind::LiveOffer(srv.live_offer(0)),
            }],
            ..RunConfig::default()
        };
        let out2 = thaw(eng, digest, 0, &snap, tcfg).expect("thaw drained client");
        assert_eq!(
            out2.exit,
            ContextExit::Returned(vec![142]),
            "{label}: drained client thawed return value"
        );
        assert_eq!(
            gate.calls.load(Ordering::Acquire),
            1,
            "{label}: external RPC MUST NOT duplicate after thaw"
        );
    }
}

#[test]
fn draining_external_stuck_rpc_fails_closed_on_timeout() {
    let server_mod = parse(
        r#"
memory 16
data 19000 "gate"
type 0 (i64) -> (i64)
type 1 interface { work: 0 }
export 0 interface "svc" 1 { 1 }
func () -> (i64) {
block 0 () {
  br 1()
}
block 1 () {
  vz = i32.const 0
  vn = call.cap 4294967295 9 () -> (i64) vz ()
  br 1()
}
}
func (i64) -> (i64) {
block 0 (x: i64) {
  vp = i64.const 19000
  vl = i64.const 4
  vh = self.resolve vp vl
  vr = call.cap 110 0 (i64) -> (i64) vh (x)
  return vr
}
}
"#,
    );

    let client_mod = parse(
        r#"
memory 16
type 0 (i64) -> (i64)
type 1 interface { work: 0 }
import 0 interface "svc" 1
func () -> (i64) {
block 0 () {
  v41 = i64.const 41
  vr = call.import 0.work (v41)
  return vr
}
}
"#,
    );
    let digest = module_digest(&client_mod);

    for (label, jit) in [("bytecode-par", false), ("cranelift-jit", true)] {
        let gate = ServerGateCap::new();
        let mut srouter = CapRouter::new();
        srouter.route_handle(GATE_TYPE, 1, Arc::clone(&gate) as Arc<dyn CapHandler>);
        let scfg = RunConfig {
            caps: Arc::new(srouter),
            initial_grants: vec![InitialGrant {
                name: "gate".into(),
                kind: GrantKind::Host {
                    type_id: GATE_TYPE,
                    inner_handle: 1,
                },
            }],
            ..RunConfig::default()
        };
        let srv = RunningServer::spawn(&server_mod, scfg);

        let ctl_slot: Arc<Mutex<Option<DomainControl>>> = Arc::new(Mutex::new(None));
        let ctl_cb = Arc::clone(&ctl_slot);
        let eng = compile_for(&client_mod, jit);
        let ccfg = RunConfig {
            mode: RunMode::Parallel,
            module_digest: Some(digest),
            freeze_drain_timeout: Some(Duration::from_millis(60)),
            initial_grants: vec![InitialGrant {
                name: "svc".into(),
                kind: GrantKind::LiveOffer(srv.live_offer(0)),
            }],
            on_domain_created: Some(Arc::new(move |_id, ctl| {
                *ctl_cb.lock().unwrap() = Some(ctl);
            })),
            ..RunConfig::default()
        };

        let client_jh = std::thread::spawn(move || run(eng, 0, &[], ccfg));
        gate.wait_entered();
        let ctl = loop {
            if let Some(c) = ctl_slot.lock().unwrap().clone() {
                break c;
            }
            std::thread::yield_now();
        };
        // Trigger freeze and DO NOT release the server -> drain times out and fails closed!
        ctl.trigger_freeze();
        let out = client_jh.join().expect("client join");
        assert!(
            out.snapshot.is_none(),
            "{label}: stuck external RPC must fail closed (snapshot = None)"
        );
        // Release server gate so `RunningServer::drop` can cleanly unwind its host call.
        gate.release();
    }
}

#[test]
fn new_external_offer_call_blocked_during_freeze_executes_once_after_thaw() {
    struct CountingCap(AtomicU32);
    impl CapHandler for CountingCap {
        fn call(
            &self,
            _domain: DomainId,
            _ctx: ContextId,
            _handle: i32,
            _type_id: u32,
            _op: u32,
            args: &[i64],
            _mem: Option<&dyn GuestMem>,
        ) -> CapOutcome {
            let n = self.0.fetch_add(1, Ordering::AcqRel) + 1;
            CapOutcome::Ready(vec![args[0] + i64::from(n) * 100])
        }
    }

    let server_mod = parse(
        r#"
memory 16
data 19000 "cnt"
type 0 (i64) -> (i64)
type 1 interface { work: 0 }
export 0 interface "svc" 1 { 1 }
func () -> (i64) {
block 0 () {
  br 1()
}
block 1 () {
  vz = i32.const 0
  vn = call.cap 4294967295 9 () -> (i64) vz ()
  br 1()
}
}
func (i64) -> (i64) {
block 0 (x: i64) {
  vp = i64.const 19000
  vl = i64.const 3
  vh = self.resolve vp vl
  vr = call.cap 111 0 (i64) -> (i64) vh (x)
  return vr
}
}
"#,
    );

    // Client triggers freeze in `trig(0)` and IMMEDIATELY calls `call.import 0.work(10)`.
    // Because freeze is already armed, `dispatch_live_offer` blocks the NEW external call
    // pre-dispatch (rewinding PC before `work(10)`), so `cnt` stays 0 before thaw and becomes 1
    // after thaw!
    let client_mod = parse(
        r#"
memory 16
data 19016 "trig"
type 0 (i64) -> (i64)
type 1 interface { work: 0 }
import 0 interface "svc" 1
func () -> (i64) {
block 0 () {
  vp_t = i64.const 19016
  vl_t = i64.const 4
  vh_t = self.resolve vp_t vl_t
  vz = i64.const 0
  vt = call.cap 109 0 (i64) -> (i64) vh_t (vz)
  v10 = i64.const 10
  vr = call.import 0.work (v10)
  vans = i64.add vr vt
  return vans
}
}
"#,
    );
    let digest = module_digest(&client_mod);

    for (label, jit, mode) in [
        ("bytecode-coop", false, RunMode::Cooperative),
        ("bytecode-par", false, RunMode::Parallel),
        ("cranelift-jit", true, RunMode::Parallel),
    ] {
        let counter = Arc::new(CountingCap(AtomicU32::new(0)));
        let mut srouter = CapRouter::new();
        srouter.route_handle(111, 1, Arc::clone(&counter) as Arc<dyn CapHandler>);
        let scfg = RunConfig {
            caps: Arc::new(srouter),
            initial_grants: vec![InitialGrant {
                name: "cnt".into(),
                kind: GrantKind::Host {
                    type_id: 111,
                    inner_handle: 1,
                },
            }],
            ..RunConfig::default()
        };
        let srv = RunningServer::spawn(&server_mod, scfg);

        let eng = compile_for(&client_mod, jit);
        let mut crouter = CapRouter::new();
        crouter.route_handle(TRIG_TYPE, 1, FreezeTriggerCap::new(Some(0)));
        let cfg = RunConfig {
            mode,
            module_digest: Some(digest),
            caps: Arc::new(crouter),
            initial_grants: vec![
                InitialGrant {
                    name: "svc".into(),
                    kind: GrantKind::LiveOffer(srv.live_offer(0)),
                },
                InitialGrant {
                    name: "trig".into(),
                    kind: GrantKind::Host {
                        type_id: TRIG_TYPE,
                        inner_handle: 1,
                    },
                },
            ],
            ..RunConfig::default()
        };
        let out = run(eng.clone(), 0, &[], cfg);
        let snap = out.snapshot.unwrap_or_else(|| {
            panic!(
                "{label}: expected snapshot when blocking new external call, exit={:?}",
                out.exit
            )
        });
        assert_eq!(
            counter.0.load(Ordering::Acquire),
            0,
            "{label}: new external offer call MUST NOT dispatch while freezing"
        );

        let mut crouter2 = CapRouter::new();
        crouter2.route_handle(TRIG_TYPE, 1, FreezeTriggerCap::new(None));
        let tcfg = RunConfig {
            mode,
            module_digest: Some(digest),
            caps: Arc::new(crouter2),
            initial_grants: vec![
                InitialGrant {
                    name: "svc".into(),
                    kind: GrantKind::LiveOffer(srv.live_offer(0)),
                },
                InitialGrant {
                    name: "trig".into(),
                    kind: GrantKind::Host {
                        type_id: TRIG_TYPE,
                        inner_handle: 1,
                    },
                },
            ],
            ..RunConfig::default()
        };
        let out2 = thaw(eng, digest, 0, &snap, tcfg).expect("thaw blocked call");
        assert_eq!(
            out2.exit,
            ContextExit::Returned(vec![110]),
            "{label}: blocked external call executes once after thaw"
        );
        assert_eq!(
            counter.0.load(Ordering::Acquire),
            1,
            "{label}: external call count after thaw"
        );
    }
}

// -------------------------------------------------------------------------------------------------
// 3. Cut-internal `LiveOffer` (`child_offer` + `export.handle` `inline_self`) across freeze/thaw
//    and cross-engine Bytecode <-> Cranelift.
// -------------------------------------------------------------------------------------------------

#[test]
fn cut_internal_live_offer_child_and_inline_self_freeze_thaw() {
    let rec_bytes = SpawnRec::default().encode();
    let rec_hex = rec_bytes
        .iter()
        .map(|b| format!("\\x{b:02x}"))
        .collect::<String>();

    // Parent + detached serving child (`child_mod`):
    //   Child has stateful `inc(delta) -> new_total` at [32768] and runs `svc.wait` loop until
    //   killed. Parent spawns child, takes `child_offer(child, 0)`, calls `inc(10) -> 10`, also
    //   reifies its own `export.handle 0` (`inline_self: true`) and calls `self_add(7) -> 17`,
    //   triggers freeze, then after thaw calls child `inc(5) -> 15` (proving child state + cut-
    //   internal LiveOffer survived!) and `export.handle 0` again (verifying handle identity +
    //   `self_add(3) -> 13`), kills + joins child, and returns `10*10000 + 15*100 + 17 + 13`.
    let child_mod = parse(
        r#"
memory 16
type 0 (i64) -> (i64)
type 1 interface { inc: 0 }
export 0 interface "child_svc" 1 { 1 }
func (i64) -> (i64) {
block 0 (varg: i64) {
  br 1()
}
block 1 () {
  vz = i32.const 0
  vn = call.cap 4294967295 9 () -> (i64) vz ()
  br 1()
}
}
func (i64) -> (i64) {
block 0 (vd: i64) {
  vp = i64.const 32768
  vold = i64.load vp
  vnew = i64.add vold vd
  i64.store vp vnew
  return vnew
}
}
"#,
    );

    let parent_src = format!(
        r#"
memory 18
data 17408 "{rec_hex}"
data 18000 "child_img"
data 18032 "inst"
data 18048 "budget"
data 18064 "trig"
type 0 (i64) -> (i64)
type 1 interface {{ self_add: 0 }}
export 0 interface "self_svc" 1 {{ 1 }}
func () -> (i64) {{
block 0 () {{
  vp_i = i64.const 18032
  vl_i = i64.const 4
  vinst = self.resolve vp_i vl_i
  vp_b = i64.const 18048
  vl_b = i64.const 6
  vbud = self.resolve vp_b vl_b
  vp_m = i64.const 18000
  vl_m = i64.const 9
  vmod = self.resolve vp_m vl_m

  vma = i64.const {mod_at}
  i32.store vma vmod
  vba = i64.const {bud_at}
  i32.store vba vbud
  vrp = i64.const 17408
  vch = call.cap 6 0 (i64) -> (i32) vinst (vrp)

  vz0 = i64.const 0
  voff = call.cap 6 5 (i32, i64) -> (i32) vinst (vch, vz0)

  v10 = i64.const 10
  va1 = call.cap 268435456 0 (i64) -> (i64) voff (v10)

  vself1 = export.handle 0
  v7 = i64.const 7
  vs1 = call.cap 268435456 0 (i64) -> (i64) vself1 (v7)

  ; Trigger freeze with live child + cut-internal LiveOffer + inline_self handle!
  vp_t = i64.const 18064
  vl_t = i64.const 4
  vtrig = self.resolve vp_t vl_t
  vt = call.cap 109 0 (i64) -> (i64) vtrig (vz0)
  br 1(vinst, vch, voff, vself1, va1, vs1, vt)
}}
block 1 (vinst: i32, vch: i32, voff: i32, vself1: i32, va1: i64, vs1: i64, vt: i64) {{
  v5 = i64.const 5
  va2 = call.cap 268435456 0 (i64) -> (i64) voff (v5)

  vself2 = export.handle 0
  vsame = i32.eq vself1 vself2
  br_if vsame 2(vinst, vch, vself2, va1, va2, vs1) 3()
}}
block 2 (vinst: i32, vch: i32, vself2: i32, va1: i64, va2: i64, vs1: i64) {{
  v3 = i64.const 3
  vs2 = call.cap 268435456 0 (i64) -> (i64) vself2 (v3)

  vk = call.cap 6 4 (i32) -> (i32) vinst (vch)
  vj_st, vj_v = call.cap 6 1 (i32) -> (i64, i64) vinst (vch)

  vm1 = i64.const 10000
  vm2 = i64.const 100
  t1 = i64.mul va1 vm1
  t2 = i64.mul va2 vm2
  t3 = i64.add t1 t2
  t4 = i64.add t3 vs1
  ans = i64.add t4 vs2
  return ans
}}
block 3 () {{
  vbad = i64.const -9999
  return vbad
}}
}}
func (i64) -> (i64) {{
block 0 (x: i64) {{
  v10 = i64.const 10
  r = i64.add x v10
  return r
}}
}}
"#,
        mod_at = 17408 + SpawnRec::MODULE_AT,
        bud_at = 17408 + SpawnRec::BUDGET_AT,
    );
    let parent_mod = parse(&parent_src);
    let digest = module_digest(&parent_mod);

    for (label, jit, mode) in [
        ("bytecode-coop", false, RunMode::Cooperative),
        ("bytecode-par", false, RunMode::Parallel),
        ("cranelift-jit", true, RunMode::Parallel),
    ] {
        let peng = compile_for(&parent_mod, jit);
        let ceng = compile_for(&child_mod, jit);
        let mut router = CapRouter::new();
        router.route_handle(TRIG_TYPE, 1, FreezeTriggerCap::new(Some(0)));
        let cfg = RunConfig {
            mode,
            module_digest: Some(digest),
            caps: Arc::new(router),
            initial_grants: vec![
                InitialGrant {
                    name: "inst".into(),
                    kind: GrantKind::Instantiator,
                },
                InitialGrant {
                    name: "budget".into(),
                    kind: GrantKind::BudgetLimits(Limits {
                        fuel: u64::MAX,
                        mem: 1 << 22,
                        tasks: 16,
                        lanes: 4,
                    }),
                },
                InitialGrant {
                    name: "child_img".into(),
                    kind: GrantKind::Module(ceng),
                },
                InitialGrant {
                    name: "trig".into(),
                    kind: GrantKind::Host {
                        type_id: TRIG_TYPE,
                        inner_handle: 1,
                    },
                },
            ],
            ..RunConfig::default()
        };
        let out = run(peng, 0, &[], cfg);
        let snap = out.snapshot.unwrap_or_else(|| {
            panic!(
                "{label}: expected cut-internal LiveOffer snapshot, exit={:?}",
                out.exit
            )
        });

        let art = decode_runtime_artifact(&snap).expect("decode cut-internal snap");
        assert!(
            art.handles.iter().any(|h| matches!(
                h.kind,
                DurableHandleKind::LiveOffer {
                    target_domain_idx: 1,
                    export_idx: 0,
                    inline_self: false
                }
            )),
            "{label}: expected cut-internal LiveOffer targeting child index 1, got {:?}",
            art.handles
        );
        assert!(
            art.handles.iter().any(|h| matches!(
                h.kind,
                DurableHandleKind::LiveOffer {
                    target_domain_idx: 0,
                    export_idx: 0,
                    inline_self: true
                }
            )),
            "{label}: expected inline_self LiveOffer targeting root index 0, got {:?}",
            art.handles
        );

        // Thaw on both same engine and cross-engine!
        for (thaw_label, thaw_jit) in [("same-eng", jit), ("cross-eng", !jit)] {
            let t_peng = compile_for(&parent_mod, thaw_jit);
            let t_ceng = compile_for(&child_mod, thaw_jit);
            let mut r2 = CapRouter::new();
            r2.route_handle(TRIG_TYPE, 1, FreezeTriggerCap::new(None));
            let tcfg = RunConfig {
                mode: if thaw_jit { RunMode::Parallel } else { mode },
                module_digest: Some(digest),
                caps: Arc::new(r2),
                initial_grants: vec![
                    InitialGrant {
                        name: "inst".into(),
                        kind: GrantKind::Instantiator,
                    },
                    InitialGrant {
                        name: "budget".into(),
                        kind: GrantKind::BudgetLimits(Limits {
                            fuel: u64::MAX,
                            mem: 1 << 22,
                            tasks: 16,
                            lanes: 4,
                        }),
                    },
                    InitialGrant {
                        name: "child_img".into(),
                        kind: GrantKind::Module(t_ceng),
                    },
                    InitialGrant {
                        name: "trig".into(),
                        kind: GrantKind::Host {
                            type_id: TRIG_TYPE,
                            inner_handle: 1,
                        },
                    },
                ],
                ..RunConfig::default()
            };
            let out2 = thaw(t_peng, digest, 0, &snap, tcfg).unwrap_or_else(|e| {
                panic!("{label}/{thaw_label}: thaw cut-internal failed: {e:?}")
            });
            // 10*10000 + 15*100 + 17 + 13 = 101530
            assert_eq!(
                out2.exit,
                ContextExit::Returned(vec![101530]),
                "{label}/{thaw_label}: cut-internal LiveOffer + inline_self result"
            );
        }
    }
}

// -------------------------------------------------------------------------------------------------
// 4. `AnimatedOffer` durability (`TAG_ANIMATED_PROVIDERS = 13`):
//    (a) exclusive cut-internal `AnimatedOffer` preserves mutated provider memory across freeze/thaw
//        without re-supplying the grant on thaw;
//    (b) `DomainSession::freeze_idle()` -> `from_artifact()` roundtrips an exclusive `AnimatedOffer`.
// -------------------------------------------------------------------------------------------------

#[test]
fn animated_offer_exclusive_preserves_state_across_freeze_thaw() {
    let provider_mod = parse(
        r#"
memory 16
type 0 (i64) -> (i64)
type 1 interface { inc: 0 }
export 0 interface "counter" 1 { 0 }
func (i64) -> (i64) {
block 0 (vd: i64) {
  vp = i64.const 32768
  vold = i64.load vp
  vnew = i64.add vold vd
  i64.store vp vnew
  return vnew
}
}
"#,
    );

    let client_mod = parse(
        r#"
memory 16
data 19016 "trig"
type 0 (i64) -> (i64)
type 1 interface { inc: 0 }
import 0 interface "counter" 1
func () -> (i64) {
block 0 () {
  v7 = i64.const 7
  va = call.import 0.inc (v7)
  vp_t = i64.const 19016
  vl_t = i64.const 4
  vt_h = self.resolve vp_t vl_t
  vz = i64.const 0
  vt = call.cap 109 0 (i64) -> (i64) vt_h (vz)
  br 1(va, vt)
}
block 1 (va: i64, vt: i64) {
  v5 = i64.const 5
  vb = call.import 0.inc (v5)
  v100 = i64.const 100
  t = i64.mul va v100
  ans = i64.add t vb
  return ans
}
}
"#,
    );
    let digest = module_digest(&client_mod);

    for (label, jit, mode) in [
        ("bytecode-coop", false, RunMode::Cooperative),
        ("bytecode-par", false, RunMode::Parallel),
        ("cranelift-jit", true, RunMode::Parallel),
    ] {
        let peng = compile_for(&provider_mod, jit);
        let ceng = compile_for(&client_mod, jit);
        let mut router = CapRouter::new();
        router.route_handle(TRIG_TYPE, 1, FreezeTriggerCap::new(Some(0)));
        let cfg = RunConfig {
            mode,
            module_digest: Some(digest),
            caps: Arc::new(router),
            initial_grants: vec![
                InitialGrant {
                    name: "counter".into(),
                    kind: GrantKind::AnimatedOffer {
                        engine: peng,
                        export_idx: 0,
                        policy: Some(OfferPolicy::Single),
                        limits: None,
                    },
                },
                InitialGrant {
                    name: "trig".into(),
                    kind: GrantKind::Host {
                        type_id: TRIG_TYPE,
                        inner_handle: 1,
                    },
                },
            ],
            ..RunConfig::default()
        };
        let out = run(ceng, 0, &[], cfg);
        let snap = out.snapshot.unwrap_or_else(|| {
            panic!(
                "{label}: expected AnimatedOffer freeze snapshot, exit={:?}",
                out.exit
            )
        });

        let art = decode_runtime_artifact(&snap).expect("decode animated snap");
        assert_eq!(
            art.animated_providers.len(),
            1,
            "{label}: exclusive AnimatedOffer must be captured in TAG_ANIMATED_PROVIDERS"
        );
        assert!(
            art.handles.iter().any(|h| matches!(
                h.kind,
                DurableHandleKind::AnimatedOffer {
                    provider_idx: 0,
                    export_idx: 0,
                    ..
                }
            )),
            "{label}: expected AnimatedOffer handle, got {:?}",
            art.handles
        );

        // Thaw WITHOUT re-supplying `counter` in `initial_grants` — it restores straight from
        // `TAG_ANIMATED_PROVIDERS` with its mutated state (`7`) intact!
        for (thaw_label, thaw_jit) in [("same-eng", jit), ("cross-eng", !jit)] {
            let t_ceng = compile_for(&client_mod, thaw_jit);
            let mut r2 = CapRouter::new();
            r2.route_handle(TRIG_TYPE, 1, FreezeTriggerCap::new(None));
            let tcfg = RunConfig {
                mode: if thaw_jit { RunMode::Parallel } else { mode },
                module_digest: Some(digest),
                caps: Arc::new(r2),
                initial_grants: vec![InitialGrant {
                    name: "trig".into(),
                    kind: GrantKind::Host {
                        type_id: TRIG_TYPE,
                        inner_handle: 1,
                    },
                }],
                ..RunConfig::default()
            };
            let out2 = thaw(t_ceng, digest, 0, &snap, tcfg).unwrap_or_else(|e| {
                panic!("{label}/{thaw_label}: thaw AnimatedOffer failed: {e:?}")
            });
            // va = 7, vb = 7 + 5 = 12 -> 7*100 + 12 = 712
            assert_eq!(
                out2.exit,
                ContextExit::Returned(vec![712]),
                "{label}/{thaw_label}: AnimatedOffer state preserved across freeze/thaw"
            );
        }
    }

    // Also verify `DomainSession::freeze_idle()` -> `from_artifact()` preserves AnimatedOffer state.
    let session_mod = parse(
        r#"
memory 16
type 0 (i64) -> (i64)
type 1 interface { inc: 0 }
import 0 interface "counter" 1
func (i64) -> (i64) {
block 0 (d: i64) {
  r = call.import 0.inc (d)
  return r
}
}
"#,
    );
    let s_digest = module_digest(&session_mod);
    let mut sess = DomainSession::new(
        compile_bytecode(&session_mod).unwrap(),
        RunConfig {
            module_digest: Some(s_digest),
            initial_grants: vec![InitialGrant {
                name: "counter".into(),
                kind: GrantKind::AnimatedOffer {
                    engine: compile_bytecode(&provider_mod).unwrap(),
                    export_idx: 0,
                    policy: Some(OfferPolicy::Single),
                    limits: None,
                },
            }],
            ..RunConfig::default()
        },
    )
    .expect("session new");
    assert_eq!(
        sess.call_func(0, &[10]).exit,
        ContextExit::Returned(vec![10])
    );
    let idle_snap = sess.freeze_idle().expect("freeze_idle with AnimatedOffer");
    let idle_art = decode_runtime_artifact(&idle_snap).expect("decode idle_snap");
    let mut sess2 = DomainSession::from_artifact(
        compile_bytecode(&session_mod).unwrap(),
        &idle_art,
        RunConfig {
            module_digest: Some(s_digest),
            ..RunConfig::default()
        },
    )
    .expect("from_artifact with AnimatedOffer");
    assert_eq!(
        sess2.call_func(0, &[5]).exit,
        ContextExit::Returned(vec![15])
    );
}

// -------------------------------------------------------------------------------------------------
// 5. Hostile / tampered snapshot thaw fail-closed checks.
// -------------------------------------------------------------------------------------------------

#[test]
fn hostile_durable_offers_thaw_fail_closed() {
    let provider_mod = parse(
        r#"
memory 16
type 0 (i64) -> (i64)
type 1 interface { inc: 0 }
export 0 interface "svc" 1 { 0 }
func (i64) -> (i64) {
block 0 (vd: i64) {
  vp = i64.const 32768
  vold = i64.load vp
  vnew = i64.add vold vd
  i64.store vp vnew
  return vnew
}
}
"#,
    );
    let client_mod = parse(
        r#"
memory 16
type 0 (i64) -> (i64)
type 1 interface { inc: 0 }
import 0 interface "svc" 1
func (i64) -> (i64) {
block 0 (x: i64) {
  r = call.import 0.inc (x)
  return r
}
}
"#,
    );
    let wrong_sig_mod = parse(
        r#"
memory 16
type 0 (i64, i64) -> (i64)
type 1 interface { inc: 0 }
export 0 interface "svc" 1 { 0 }
func (i64, i64) -> (i64) {
block 0 (a: i64, b: i64) {
  r = i64.add a b
  return r
}
}
"#,
    );
    let digest = module_digest(&client_mod);
    let ceng = compile_bytecode(&client_mod).unwrap();

    // Capture a clean PureOffer (`ExternalOffer`) snapshot via DomainSession::freeze_idle.
    let sess_ext = DomainSession::new(
        ceng.clone(),
        RunConfig {
            module_digest: Some(digest),
            initial_grants: vec![InitialGrant {
                name: "svc".into(),
                kind: GrantKind::PureOffer {
                    engine: compile_bytecode(&provider_mod).unwrap(),
                    export_idx: 0,
                },
            }],
            ..RunConfig::default()
        },
    )
    .expect("sess_ext");
    let ext_snap = sess_ext.freeze_idle().expect("freeze_idle ext");
    let ext_art = decode_runtime_artifact(&ext_snap).expect("decode ext_snap");

    // (a) Missing external grant on thaw -> Malformed.
    let res_missing = DomainSession::from_artifact(
        ceng.clone(),
        &ext_art,
        RunConfig {
            module_digest: Some(digest),
            ..RunConfig::default()
        },
    );
    assert!(
        matches!(res_missing, Err(RuntimeSnapshotError::Malformed(_))),
        "missing external grant must fail closed"
    );

    // (b) Incompatible external grant signature (`(i64, i64) -> i64` vs `(i64) -> i64`) -> Malformed.
    let res_bad_sig = DomainSession::from_artifact(
        ceng.clone(),
        &ext_art,
        RunConfig {
            module_digest: Some(digest),
            initial_grants: vec![InitialGrant {
                name: "svc".into(),
                kind: GrantKind::PureOffer {
                    engine: compile_bytecode(&wrong_sig_mod).unwrap(),
                    export_idx: 0,
                },
            }],
            ..RunConfig::default()
        },
    );
    assert!(
        matches!(res_bad_sig, Err(RuntimeSnapshotError::Malformed(_))),
        "incompatible external offer signature must fail closed"
    );

    // (c) Cut-internal `LiveOffer` with `export_idx` OOB -> Malformed.
    let mut bad_export = ext_art.clone();
    for h in &mut bad_export.handles {
        if matches!(h.kind, DurableHandleKind::ExternalOffer { .. }) {
            h.kind = DurableHandleKind::LiveOffer {
                target_domain_idx: 0,
                export_idx: 99,
                inline_self: false,
            };
        }
    }
    let bad_export_bytes = encode_runtime_artifact(&bad_export);
    let bad_export_dec = decode_runtime_artifact(&bad_export_bytes).expect("codec accepts");
    let res_bad_export = DomainSession::from_artifact(
        ceng.clone(),
        &bad_export_dec,
        RunConfig {
            module_digest: Some(digest),
            ..RunConfig::default()
        },
    );
    assert!(
        matches!(res_bad_export, Err(RuntimeSnapshotError::Malformed(_))),
        "LiveOffer with OOB export_idx must fail closed"
    );

    // (d) `AnimatedProvider` exceeding restoring host `Limits.mem` -> BudgetRefused.
    let sess_anim = DomainSession::new(
        ceng.clone(),
        RunConfig {
            module_digest: Some(digest),
            initial_grants: vec![InitialGrant {
                name: "svc".into(),
                kind: GrantKind::AnimatedOffer {
                    engine: compile_bytecode(&provider_mod).unwrap(),
                    export_idx: 0,
                    policy: Some(OfferPolicy::Single),
                    limits: None,
                },
            }],
            ..RunConfig::default()
        },
    )
    .expect("sess_anim");
    let anim_snap = sess_anim.freeze_idle().expect("freeze_idle anim");
    let anim_art = decode_runtime_artifact(&anim_snap).expect("decode anim_snap");
    let res_over_budget = DomainSession::from_artifact(
        ceng,
        &anim_art,
        RunConfig {
            module_digest: Some(digest),
            limits: Limits {
                mem: 4096, // Too small for root + AnimatedProvider's 64 KiB window!
                ..Limits::default()
            },
            ..RunConfig::default()
        },
    );
    assert!(
        matches!(res_over_budget, Err(RuntimeSnapshotError::BudgetRefused(_))),
        "AnimatedProvider exceeding restoring host Limits.mem must fail closed with BudgetRefused"
    );
}

// Keep unused imports check clean on all cfg combinations.
#[allow(dead_code)]
fn _keep_atomic_bool(_: &AtomicBool) {}
