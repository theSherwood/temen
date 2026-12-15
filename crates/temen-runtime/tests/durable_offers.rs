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
                    kind: GrantKind::PassiveOffer {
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
                "{label}: expected PassiveOffer freeze snapshot, exit={:?}",
                out.exit
            )
        });

        let art = decode_runtime_artifact(&snap).expect("decode passive snap");
        assert_eq!(
            art.passive_domains.len(),
            1,
            "{label}: exclusive passive LiveOffer must be captured in TAG_PASSIVE_DOMAINS"
        );
        assert!(
            art.handles.iter().any(|h| matches!(
                h.kind,
                DurableHandleKind::LiveOffer {
                    target_domain_idx: 1,
                    export_idx: 0,
                    inline_self: false,
                }
            )),
            "{label}: expected unified LiveOffer handle targeting passive domain 1, got {:?}",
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
                kind: GrantKind::PassiveOffer {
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
    let idle_snap = sess.freeze_idle().expect("freeze_idle with PassiveOffer");
    let idle_art = decode_runtime_artifact(&idle_snap).expect("decode idle_snap");
    assert_eq!(
        idle_art.passive_domains.len(),
        1,
        "idle_art.handles={:?}",
        idle_art.handles
    );
    let mut sess2 = DomainSession::from_artifact(
        compile_bytecode(&session_mod).unwrap(),
        &idle_art,
        RunConfig {
            module_digest: Some(s_digest),
            ..RunConfig::default()
        },
    )
    .expect("from_artifact with PassiveOffer");
    assert_eq!(
        sess2.call_func(0, &[5]).exit,
        ContextExit::Returned(vec![15])
    );
    // Double-freeze: restored passive domain must remain cut-internal exclusive (`#3375`).
    let idle_snap2 = sess2
        .freeze_idle()
        .expect("double freeze_idle with PassiveOffer");
    let idle_art2 = decode_runtime_artifact(&idle_snap2).expect("decode idle_snap2");
    assert_eq!(idle_art2.passive_domains.len(), 1);
    let mut sess3 = DomainSession::from_artifact(
        compile_bytecode(&session_mod).unwrap(),
        &idle_art2,
        RunConfig {
            module_digest: Some(s_digest),
            ..RunConfig::default()
        },
    )
    .expect("second from_artifact with PassiveOffer");
    assert_eq!(
        sess3.call_func(0, &[7]).exit,
        ContextExit::Returned(vec![22])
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
                kind: GrantKind::PassiveOffer {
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

// -------------------------------------------------------------------------------------------------
// 6. #3374 PR B — Mid-call cut-internal `LiveOffer` RPC freeze/thaw (active parked ServeHandler,
//    re-linked caller `PendingLiveCall`, zero duplicate RPCs, cross-engine Bytecode <-> Cranelift).
// -------------------------------------------------------------------------------------------------

#[test]
fn inflight_cut_internal_live_offer_rpc_freeze_thaw_cross_engine() {
    // Child domain maps granted `region` at 65536 (64 KiB, portable across 4 KiB & 16 KiB hosts),
    // signals `region[0] = 1` (ready), then loops on `svc.wait`.
    // Exported op `slow_add(x: i64) -> i64`:
    //   - atomically increments call counter at `region[16]` (proving zero duplicate RPCs!)
    //   - stores `1` at `region[4]` and notifies `region[4]` (proving ServeHandler is active!)
    //   - waits on `i32.atomic.wait(region[8], 0, -1)` (parks mid-ServeHandler!)
    //   - once woken post-thaw, returns `i64(region[8]) + x`.
    let child_mod = parse(
        r#"
memory 18
data 18000 "region"
type 0 (i64) -> (i64)
type 1 interface { slow_add: 0 }
export 0 interface "work" 1 { 1 }
func (i64) -> (i64) {
block 0 (varg: i64) {
  vp = i64.const 18000
  vl = i64.const 6
  vreg = self.resolve vp vl
  v64k = i64.const 65536
  vz64 = i64.const 0
  vrw = i32.const 3
  vm = call.cap 4 0 (i64, i64, i64, i32) -> (i64) vreg (v64k, vz64, v64k, vrw)
  v1 = i32.const 1
  i32.atomic.store v64k v1
  vn0 = atomic.notify v64k v1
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
  vcnt_addr = i64.const 65552
  v1 = i32.const 1
  vold = i32.atomic.rmw.add vcnt_addr v1
  ventered_addr = i64.const 65540
  i32.atomic.store ventered_addr v1
  vn1 = atomic.notify ventered_addr v1
  br 1(x)
}
block 1 (x: i64) {
  vgate_addr = i64.const 65544
  vg = i32.atomic.load vgate_addr
  vz32 = i32.const 0
  vis0 = i32.eq vg vz32
  br_if vis0 2(x) 3(x, vg)
}
block 2 (x: i64) {
  vgate_addr = i64.const 65544
  vz32 = i32.const 0
  vinf = i64.const -1
  vw = i32.atomic.wait vgate_addr vz32 vinf
  br 1(x)
}
block 3 (x: i64, vg: i32) {
  vg64 = i64.extend_i32_s vg
  r = i64.add x vg64
  return r
}
}
"#,
    );

    // Parent creates 64 KiB SharedRegion, maps it at 65536, spawns child with grant "region",
    // acquires `child_offer(ch, 0)`, spawns thread T1 calling `slow_add(100)`, waits until child's
    // ServeHandler sets `region[4] == 1`, triggers freeze, then post-thaw writes `42` to
    // `region[8]` + notifies, joins T1 (expects 142), checks `region[16] == 1` (single execution),
    // kills/joins child, and returns `142 * 10 + counter = 1421`.
    let parent_mod = parse(
        r#"
memory 18
data 18000 "child_img"
data 18032 "inst"
data 18048 "budget"
data 18064 "addrspace"
data 18080 "region"
data 18096 "trig"
func () -> (i64) {
block 0 () {
  vp_i = i64.const 18032
  vl_i = i64.const 4
  vinst = self.resolve vp_i vl_i
  vp_b = i64.const 18048
  vl_b = i64.const 6
  vbud = self.resolve vp_b vl_b
  vp_m = i64.const 18000
  vl_m = i64.const 9
  vmod = self.resolve vp_m vl_m
  vp_a = i64.const 18064
  vl_a = i64.const 9
  vas = self.resolve vp_a vl_a

  v64k = i64.const 65536
  vz64 = i64.const 0
  vrw = i32.const 3
  vreg = call.cap 3 4 (i64) -> (i32) vas (v64k)
  vm = call.cap 4 0 (i64, i64, i64, i32) -> (i64) vreg (v64k, vz64, v64k, vrw)

  ; GrantEntry at 20000: name="region" (18080, len 6), handle=vreg
  vg = i64.const 20000
  vrn = i32.const 18080
  vrl = i32.const 6
  i32.store vg vrn offset=0
  i32.store vg vrl offset=4
  i32.store vg vreg offset=8

  ; SpawnRec at 20480
  vr = i64.const 20480
  vz32 = i32.const 0
  vm1 = i32.const -1
  vgn = i32.const 1
  vg32 = i32.const 20000
  i32.store vr vz32 offset=0
  i32.store vr vm1 offset=4
  i32.store vr vmod offset=8
  i32.store vr vbud offset=12
  i32.store vr vg32 offset=16
  i32.store vr vz32 offset=20
  i32.store vr vgn offset=24
  i32.store vr vz32 offset=28
  i32.store vr vm1 offset=48
  vch = call.cap 6 0 (i64) -> (i32) vinst (vr)
  voff = call.cap 6 5 (i32, i64) -> (i32) vinst (vch, vz64)
  voff64 = i64.extend_i32_u voff
  v100 = i64.const 100
  vth = thread.spawn 1 voff64 v100
  br 1(vinst, vch, vth)
}
block 1 (vinst: i32, vch: i32, vth: i32) {
  ; Wait until child's ServeHandler has entered `slow_add` (`region[4] == 1`).
  ventered_addr = i64.const 65540
  ve = i32.atomic.load ventered_addr
  vz32 = i32.const 0
  vis0 = i32.eq ve vz32
  br_if vis0 2(vinst, vch, vth) 3(vinst, vch, vth)
}
block 2 (vinst: i32, vch: i32, vth: i32) {
  ventered_addr = i64.const 65540
  vz32 = i32.const 0
  vinf = i64.const -1
  vw = i32.atomic.wait ventered_addr vz32 vinf
  br 1(vinst, vch, vth)
}
block 3 (vinst: i32, vch: i32, vth: i32) {
  ; Freeze the entire cut while T1 is parked in `PendingLiveCall::AwaitingReply` AND child's
  ; `ServeHandler` is parked inside `i32.atomic.wait`!
  vp_t = i64.const 18096
  vl_t = i64.const 4
  vtrig = self.resolve vp_t vl_t
  vz64 = i64.const 0
  vt = call.cap 109 0 (i64) -> (i64) vtrig (vz64)
  br 4(vinst, vch, vth, vt)
}
block 4 (vinst: i32, vch: i32, vth: i32, vt: i64) {
  ; Post-thaw: unblock child's `ServeHandler` by storing `42` into `region[8]` + notifying!
  vgate_addr = i64.const 65544
  v42 = i32.const 42
  v1 = i32.const 1
  i32.atomic.store vgate_addr v42
  vn = atomic.notify vgate_addr v1

  vjs, vres = thread.join vth
  vk = call.cap 6 4 (i32) -> (i32) vinst (vch)
  vcs, vcv = call.cap 6 1 (i32) -> (i64, i64) vinst (vch)

  vcnt_addr = i64.const 65552
  vcnt32 = i32.atomic.load vcnt_addr
  vcnt = i64.extend_i32_s vcnt32
  v10 = i64.const 10
  t1 = i64.mul vres v10
  ans = i64.add t1 vcnt
  return ans
}
}
func (i64, i64) -> (i64) {
block 0 (voff64: i64, x: i64) {
  voff = i32.wrap_i64 voff64
  vr = call.cap 268435456 0 (i64) -> (i64) voff (x)
  return vr
}
}
"#,
    );
    let digest = module_digest(&parent_mod);

    for (label, freeze_jit, freeze_mode, thaw_jit, thaw_mode) in [
        (
            "bc-coop->bc-coop",
            false,
            RunMode::Cooperative,
            false,
            RunMode::Cooperative,
        ),
        (
            "bc-par->bc-par",
            false,
            RunMode::Parallel,
            false,
            RunMode::Parallel,
        ),
        (
            "clif->clif",
            true,
            RunMode::Parallel,
            true,
            RunMode::Parallel,
        ),
        (
            "bc-par->clif",
            false,
            RunMode::Parallel,
            true,
            RunMode::Parallel,
        ),
        (
            "clif->bc-par",
            true,
            RunMode::Parallel,
            false,
            RunMode::Parallel,
        ),
    ] {
        let peng = compile_for(&parent_mod, freeze_jit);
        let ceng = compile_for(&child_mod, freeze_jit);
        let mut router = CapRouter::new();
        router.route_handle(TRIG_TYPE, 1, FreezeTriggerCap::new(Some(0)));
        let cfg = RunConfig {
            mode: freeze_mode,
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
                    name: "addrspace".into(),
                    kind: GrantKind::AddressSpace {
                        base: 0,
                        size: u64::MAX,
                    },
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
                "{label}: mid-call cut-internal LiveOffer freeze failed, exit={:?}",
                out.exit
            )
        });
        let art = decode_runtime_artifact(&snap).expect("decode v63 mid-call snapshot");
        assert_eq!(
            art.pending_calls.len(),
            1,
            "{label}: root must capture 1 PendingLiveCallSnap for parked worker thread"
        );
        let ch_art = art.detached_children[0]
            .artifact
            .as_ref()
            .expect("live child artifact");
        assert_eq!(
            ch_art.serve_handlers.len(),
            1,
            "{label}: child must capture 1 active ServeHandlerSnap"
        );
        assert_eq!(ch_art.serve_handlers[0].caller_domain_idx, Some(0));
        assert!(!ch_art.serve_handlers[0].replied);

        // Thaw on target engine/mode and verify exact reply + zero duplicate RPCs!
        let thaw_peng = compile_for(&parent_mod, thaw_jit);
        let mut trouter = CapRouter::new();
        trouter.route_handle(TRIG_TYPE, 1, FreezeTriggerCap::new(None));
        let tcfg = RunConfig {
            mode: thaw_mode,
            module_digest: Some(digest),
            caps: Arc::new(trouter),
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
                    name: "addrspace".into(),
                    kind: GrantKind::AddressSpace {
                        base: 0,
                        size: u64::MAX,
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
        let out2 = thaw(thaw_peng, digest, 0, &snap, tcfg)
            .unwrap_or_else(|e| panic!("{label}: thaw failed: {e:?}"));
        assert_eq!(
            out2.exit,
            ContextExit::Returned(vec![1421]),
            "{label}: mid-call RPC must reply 142 with call_count == 1 (1421)"
        );
    }
}

// -------------------------------------------------------------------------------------------------
// 7. #3374 PR B — Queued unread `ServeQueue` requests in strict FIFO order + armed cut-internal
//    `self.svc_notify` doorbell surviving freeze/thaw and firing again post-thaw.
// -------------------------------------------------------------------------------------------------

#[test]
fn queued_unread_serve_requests_and_svc_notify_doorbell_survive_freeze_thaw() {
    // Child maps `region` at 65536, mints Post at offset 0 (badge=16 -> badge@65536, seq@65544),
    // registers `self.svc_notify(post)`, sets `region[32] = 1` (armed) and notifies, then waits on
    // `region[36] == 0` BEFORE ever calling `svc.wait` — guaranteeing queued RPCs remain unread
    // at freeze time! Once `region[36] != 0` post-thaw, child enters `svc.wait` and processes
    // queued requests in FIFO order, recording `acc = acc * 100 + arg` into `region[40]`.
    let child_mod = parse(
        r#"
memory 18
data 18000 "region"
type 0 (i64) -> (i64)
type 1 interface { record: 0 }
export 0 interface "log" 1 { 1 }
func (i64) -> (i64) {
block 0 (varg: i64) {
  vp = i64.const 18000
  vl = i64.const 6
  vreg = self.resolve vp vl
  v64k = i64.const 65536
  vz64 = i64.const 0
  vrw = i32.const 3
  vm = call.cap 4 0 (i64, i64, i64, i32) -> (i64) vreg (v64k, vz64, v64k, vrw)
  vbadge = i64.const 16
  vpost = call.cap 4 5 (i64, i64) -> (i32) vreg (vz64, vbadge)
  vh0 = i32.const 0
  vok = call.cap 4294967295 16 (i32) -> (i32) vh0 (vpost)
  varmed_addr = i64.const 65568
  v1 = i32.const 1
  i32.atomic.store varmed_addr v1
  vn0 = atomic.notify varmed_addr v1
  br 1()
}
block 1 () {
  vgo_addr = i64.const 65572
  vg = i32.atomic.load vgo_addr
  vz32 = i32.const 0
  vis0 = i32.eq vg vz32
  br_if vis0 2() 3()
}
block 2 () {
  vgo_addr = i64.const 65572
  vz32 = i32.const 0
  vinf = i64.const -1
  vw = i32.atomic.wait vgo_addr vz32 vinf
  br 1()
}
block 3 () {
  vz = i32.const 0
  vn = call.cap 4294967295 9 () -> (i64) vz ()
  br 3()
}
}
func (i64) -> (i64) {
block 0 (x: i64) {
  vacc_addr = i64.const 65576
  vold = i64.load vacc_addr
  v100 = i64.const 100
  t1 = i64.mul vold v100
  vnew = i64.add t1 x
  i64.store vacc_addr vnew
  return x
}
}
"#,
    );

    // Parent:
    // 1. Waits for child `armed` (`region[32] == 1`).
    // 2. Spawns T1 -> `record(11)` and waits for `svc_notify` `seq` (`region[8]`) >= 1.
    // 3. Spawns T2 -> `record(22)` and waits for `svc_notify` `seq` (`region[8]`) >= 2.
    //    (Both requests are now guaranteed unread in `child.serve.queue` in strict FIFO `[11, 22]`!)
    // 4. Triggers freeze!
    // 5. Post-thaw: wakes child (`region[36] = 1`), joins T1 (11) & T2 (22), sends a 3rd call
    //    `record(33)` to verify restored `svc_notify` fires again (`seq >= 3`), checks FIFO log
    //    `region[40] == 112233`, and returns `log * 10 + (seq >= 3 ? 1 : 0) = 1122331`.
    let parent_mod = parse(
        r#"
memory 18
data 18000 "child_img"
data 18032 "inst"
data 18048 "budget"
data 18064 "addrspace"
data 18080 "region"
data 18096 "trig"
func () -> (i64) {
block 0 () {
  vp_i = i64.const 18032
  vl_i = i64.const 4
  vinst = self.resolve vp_i vl_i
  vp_b = i64.const 18048
  vl_b = i64.const 6
  vbud = self.resolve vp_b vl_b
  vp_m = i64.const 18000
  vl_m = i64.const 9
  vmod = self.resolve vp_m vl_m
  vp_a = i64.const 18064
  vl_a = i64.const 9
  vas = self.resolve vp_a vl_a

  v64k = i64.const 65536
  vz64 = i64.const 0
  vrw = i32.const 3
  vreg = call.cap 3 4 (i64) -> (i32) vas (v64k)
  vm = call.cap 4 0 (i64, i64, i64, i32) -> (i64) vreg (v64k, vz64, v64k, vrw)

  vg = i64.const 20000
  vrn = i32.const 18080
  vrl = i32.const 6
  i32.store vg vrn offset=0
  i32.store vg vrl offset=4
  i32.store vg vreg offset=8

  vr = i64.const 20480
  vz32 = i32.const 0
  vm1 = i32.const -1
  vgn = i32.const 1
  vg32 = i32.const 20000
  i32.store vr vz32 offset=0
  i32.store vr vm1 offset=4
  i32.store vr vmod offset=8
  i32.store vr vbud offset=12
  i32.store vr vg32 offset=16
  i32.store vr vz32 offset=20
  i32.store vr vgn offset=24
  i32.store vr vz32 offset=28
  i32.store vr vm1 offset=48
  vch = call.cap 6 0 (i64) -> (i32) vinst (vr)
  voff = call.cap 6 5 (i32, i64) -> (i32) vinst (vch, vz64)
  br 1(vinst, vch, voff)
}
block 1 (vinst: i32, vch: i32, voff: i32) {
  varmed_addr = i64.const 65568
  va = i32.atomic.load varmed_addr
  vz32 = i32.const 0
  vis0 = i32.eq va vz32
  br_if vis0 2(vinst, vch, voff) 3(vinst, vch, voff)
}
block 2 (vinst: i32, vch: i32, voff: i32) {
  varmed_addr = i64.const 65568
  vz32 = i32.const 0
  vinf = i64.const -1
  vw = i32.atomic.wait varmed_addr vz32 vinf
  br 1(vinst, vch, voff)
}
block 3 (vinst: i32, vch: i32, voff: i32) {
  voff64 = i64.extend_i32_u voff
  v11 = i64.const 11
  vth1 = thread.spawn 1 voff64 v11
  br 4(vinst, vch, voff, vth1)
}
block 4 (vinst: i32, vch: i32, voff: i32, vth1: i32) {
  ; Wait until `svc_notify` seq (`region[8]`) >= 1.
  vseq_addr = i64.const 65544
  vseq = i32.atomic.load vseq_addr
  v1 = i32.const 1
  vlt = i32.lt_s vseq v1
  br_if vlt 5(vinst, vch, voff, vth1, vseq) 6(vinst, vch, voff, vth1)
}
block 5 (vinst: i32, vch: i32, voff: i32, vth1: i32, vseq: i32) {
  vseq_addr = i64.const 65544
  vinf = i64.const -1
  vw = i32.atomic.wait vseq_addr vseq vinf
  br 4(vinst, vch, voff, vth1)
}
block 6 (vinst: i32, vch: i32, voff: i32, vth1: i32) {
  voff64 = i64.extend_i32_u voff
  v22 = i64.const 22
  vth2 = thread.spawn 1 voff64 v22
  br 7(vinst, vch, voff, vth1, vth2)
}
block 7 (vinst: i32, vch: i32, voff: i32, vth1: i32, vth2: i32) {
  ; Wait until `svc_notify` seq (`region[8]`) >= 2.
  vseq_addr = i64.const 65544
  vseq = i32.atomic.load vseq_addr
  v2 = i32.const 2
  vlt = i32.lt_s vseq v2
  br_if vlt 8(vinst, vch, voff, vth1, vth2, vseq) 9(vinst, vch, voff, vth1, vth2)
}
block 8 (vinst: i32, vch: i32, voff: i32, vth1: i32, vth2: i32, vseq: i32) {
  vseq_addr = i64.const 65544
  vinf = i64.const -1
  vw = i32.atomic.wait vseq_addr vseq vinf
  br 7(vinst, vch, voff, vth1, vth2)
}
block 9 (vinst: i32, vch: i32, voff: i32, vth1: i32, vth2: i32) {
  ; Freeze with 2 unread FIFO requests in `child.serve` AND armed `svc_notify` doorbell!
  vp_t = i64.const 18096
  vl_t = i64.const 4
  vtrig = self.resolve vp_t vl_t
  vz64 = i64.const 0
  vt = call.cap 109 0 (i64) -> (i64) vtrig (vz64)
  br 10(vinst, vch, voff, vth1, vth2, vt)
}
block 10 (vinst: i32, vch: i32, voff: i32, vth1: i32, vth2: i32, vt: i64) {
  ; Post-thaw: release child into `svc.wait`!
  vgo_addr = i64.const 65572
  v1 = i32.const 1
  i32.atomic.store vgo_addr v1
  vn = atomic.notify vgo_addr v1

  vj1s, vr1 = thread.join vth1
  vj2s, vr2 = thread.join vth2

  ; Make a 3rd post-thaw call to verify restored `self.svc_notify` doorbell still fires!
  v33 = i64.const 33
  vr3 = call.cap 268435456 0 (i64) -> (i64) voff (v33)

  vseq_addr = i64.const 65544
  vseq_after = i32.atomic.load vseq_addr
  v3 = i32.const 3
  vdoorbell_ok = i32.ge_s vseq_after v3
  vdb64 = i64.extend_i32_u vdoorbell_ok

  vk = call.cap 6 4 (i32) -> (i32) vinst (vch)
  vcs, vcv = call.cap 6 1 (i32) -> (i64, i64) vinst (vch)

  ; Verify replies (11 + 22 + 33 == 66) AND FIFO log (112233) AND doorbell fired!
  vsum12 = i64.add vr1 vr2
  vsum = i64.add vsum12 vr3
  v66 = i64.const 66
  vsum_ok = i64.eq vsum v66
  br_if vsum_ok 11(vdb64) 12()
}
block 11 (vdb64: i64) {
  vacc_addr = i64.const 65576
  vlog = i64.load vacc_addr
  v10 = i64.const 10
  t1 = i64.mul vlog v10
  ans = i64.add t1 vdb64
  return ans
}
block 12 () {
  vbad = i64.const -9999
  return vbad
}
}
func (i64, i64) -> (i64) {
block 0 (voff64: i64, x: i64) {
  voff = i32.wrap_i64 voff64
  vr = call.cap 268435456 0 (i64) -> (i64) voff (x)
  return vr
}
}
"#,
    );
    let digest = module_digest(&parent_mod);

    for (label, freeze_jit, freeze_mode, thaw_jit, thaw_mode) in [
        (
            "bc-coop->bc-coop",
            false,
            RunMode::Cooperative,
            false,
            RunMode::Cooperative,
        ),
        (
            "bc-par->bc-par",
            false,
            RunMode::Parallel,
            false,
            RunMode::Parallel,
        ),
        (
            "clif->clif",
            true,
            RunMode::Parallel,
            true,
            RunMode::Parallel,
        ),
        (
            "bc-par->clif",
            false,
            RunMode::Parallel,
            true,
            RunMode::Parallel,
        ),
        (
            "clif->bc-par",
            true,
            RunMode::Parallel,
            false,
            RunMode::Parallel,
        ),
    ] {
        let peng = compile_for(&parent_mod, freeze_jit);
        let ceng = compile_for(&child_mod, freeze_jit);
        let mut router = CapRouter::new();
        router.route_handle(TRIG_TYPE, 1, FreezeTriggerCap::new(Some(0)));
        let cfg = RunConfig {
            mode: freeze_mode,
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
                    name: "addrspace".into(),
                    kind: GrantKind::AddressSpace {
                        base: 0,
                        size: u64::MAX,
                    },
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
                "{label}: queued ServeQueue + svc_notify freeze failed, exit={:?}",
                out.exit
            )
        });
        let art = decode_runtime_artifact(&snap).expect("decode v63 queued snapshot");
        assert_eq!(
            art.pending_calls.len(),
            2,
            "{label}: 2 pending caller links"
        );
        let ch_art = art.detached_children[0]
            .artifact
            .as_ref()
            .expect("live child artifact");
        assert!(
            ch_art.svc_notify.is_some(),
            "{label}: child must preserve armed cut-internal svc_notify"
        );
        assert_eq!(
            ch_art.pending_svc_reqs.len(),
            2,
            "{label}: 2 unread FIFO reqs"
        );
        assert_eq!(ch_art.pending_svc_reqs[0].args, vec![11]);
        assert_eq!(ch_art.pending_svc_reqs[1].args, vec![22]);

        let thaw_peng = compile_for(&parent_mod, thaw_jit);
        let mut trouter = CapRouter::new();
        trouter.route_handle(TRIG_TYPE, 1, FreezeTriggerCap::new(None));
        let tcfg = RunConfig {
            mode: thaw_mode,
            module_digest: Some(digest),
            caps: Arc::new(trouter),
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
                    name: "addrspace".into(),
                    kind: GrantKind::AddressSpace {
                        base: 0,
                        size: u64::MAX,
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
        let out2 = thaw(thaw_peng, digest, 0, &snap, tcfg)
            .unwrap_or_else(|e| panic!("{label}: thaw failed: {e:?}"));
        assert_eq!(
            out2.exit,
            ContextExit::Returned(vec![1122331]),
            "{label}: queued RPCs must run in FIFO [11, 22, 33] and restored svc_notify must fire"
        );
    }
}

// -------------------------------------------------------------------------------------------------
// 8. #3374 PR B — External-region `self.svc_notify` fails closed (`NonDurable`).
// -------------------------------------------------------------------------------------------------

#[test]
fn svc_notify_external_region_fails_closed_nondurable() {
    let m = parse(
        r#"
memory 18
data 18000 "ext_reg"
data 18016 "trig"
func () -> (i64) {
block 0 () {
  vp_r = i64.const 18000
  vl_r = i64.const 7
  vreg = self.resolve vp_r vl_r
  vz64 = i64.const 0
  vbadge = i64.const 1
  vpost = call.cap 4 5 (i64, i64) -> (i32) vreg (vz64, vbadge)
  vh0 = i32.const 0
  vok = call.cap 4294967295 16 (i32) -> (i32) vh0 (vpost)
  vp_t = i64.const 18016
  vl_t = i64.const 4
  vtrig = self.resolve vp_t vl_t
  vt = call.cap 109 0 (i64) -> (i64) vtrig (vz64)
  return vt
}
}
"#,
    );
    let digest = module_digest(&m);
    let rt = temen_runtime::Runtime::new(temen_kernel::Limits::default(), RunMode::Cooperative);
    let ext_region = rt
        .alloc_shared_region(65536, false)
        .expect("external shared region");
    let hold_ext = Arc::clone(&ext_region);
    let mut router = CapRouter::new();
    router.route_handle(TRIG_TYPE, 1, FreezeTriggerCap::new(Some(0)));
    let cfg = RunConfig {
        module_digest: Some(digest),
        caps: Arc::new(router),
        initial_grants: vec![
            InitialGrant {
                name: "ext_reg".into(),
                kind: GrantKind::SharedRegion(ext_region),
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
    let out = run(compile_bytecode(&m).unwrap(), 0, &[], cfg);
    assert!(
        out.snapshot.is_none(),
        "svc_notify backed by an external SharedRegion must fail closed"
    );
    drop(hold_ext);
}

// -------------------------------------------------------------------------------------------------
// 9. #3374 PR B — Mid-call parked cut-internal `AnimatedOffer` (`PendingAnimatedCall`) survives
//    freeze/thaw and completes cleanly post-thaw (plus external shared `AnimatedOffer` fails closed).
// -------------------------------------------------------------------------------------------------

#[test]
fn mid_call_parked_animated_offer_freeze_thaw() {
    // Provider exports:
    //   wait_and_inc(delta: i64) -> i64:
    //     increments counter@32768, sets entered@32776 = 1 + notifies, waits on gate@32784 == 0,
    //     then returns gate + delta.
    //   wait_entered() -> i64: waits until entered@32776 != 0.
    //   signal_wake(val: i64) -> i64: stores val into gate@32784 + notifies, returns counter@32768.
    let provider_mod = parse(
        r#"
memory 16
type 0 (i64) -> (i64)
type 1 () -> (i64)
type 2 interface { wait_and_inc: 0, wait_entered: 1, signal_wake: 0 }
export 0 interface "anim" 2 { 0, 1, 2 }
func (i64) -> (i64) {
block 0 (delta: i64) {
  vcnt_addr = i64.const 32768
  v1 = i32.const 1
  vold = i32.atomic.rmw.add vcnt_addr v1
  ventered_addr = i64.const 32776
  i32.atomic.store ventered_addr v1
  vn0 = atomic.notify ventered_addr v1
  br 1(delta)
}
block 1 (delta: i64) {
  vgate_addr = i64.const 32784
  vg = i32.atomic.load vgate_addr
  vz32 = i32.const 0
  vis0 = i32.eq vg vz32
  br_if vis0 2(delta) 3(delta, vg)
}
block 2 (delta: i64) {
  vgate_addr = i64.const 32784
  vz32 = i32.const 0
  vinf = i64.const -1
  vw = i32.atomic.wait vgate_addr vz32 vinf
  br 1(delta)
}
block 3 (delta: i64, vg: i32) {
  vg64 = i64.extend_i32_s vg
  r = i64.add delta vg64
  return r
}
}
func () -> (i64) {
block 0 () {
  ventered_addr = i64.const 32776
  ve = i32.atomic.load ventered_addr
  vz32 = i32.const 0
  vis0 = i32.eq ve vz32
  br_if vis0 1() 2()
}
block 1 () {
  ventered_addr = i64.const 32776
  vz32 = i32.const 0
  vinf = i64.const -1
  vw = i32.atomic.wait ventered_addr vz32 vinf
  br 0()
}
block 2 () {
  v1 = i64.const 1
  return v1
}
}
func (i64) -> (i64) {
block 0 (val: i64) {
  vgate_addr = i64.const 32784
  v32 = i32.wrap_i64 val
  v1 = i32.const 1
  i32.atomic.store vgate_addr v32
  vn = atomic.notify vgate_addr v1
  vcnt_addr = i64.const 32768
  vcnt = i32.atomic.load vcnt_addr
  vcnt64 = i64.extend_i32_s vcnt
  return vcnt64
}
}
"#,
    );

    let caller_mod = parse(
        r#"
memory 16
data 18000 "trig"
type 0 (i64) -> (i64)
type 1 () -> (i64)
type 2 interface { wait_and_inc: 0, wait_entered: 1, signal_wake: 0 }
import 0 interface "anim" 2
func () -> (i64) {
block 0 () {
  v100 = i64.const 100
  vz64 = i64.const 0
  vth = thread.spawn 1 v100 vz64
  br 1(vth)
}
block 1 (vth: i32) {
  ; Wait until T1 has entered `anim.wait_and_inc` and parked on `gate`.
  ; `OfferPolicy::Single` returns `-EAGAIN` if T1 is momentarily running before its futex wait.
  ve = call.import 0.wait_entered ()
  v1 = i64.const 1
  vok = i64.eq ve v1
  br_if vok 2(vth) 1(vth)
}
block 2 (vth: i32) {
  ; Freeze while T1 is parked mid-call inside `AnimatedOffer`!
  vz64 = i64.const 0
  vp_t = i64.const 18000
  vl_t = i64.const 4
  vtrig = self.resolve vp_t vl_t
  vt = call.cap 109 0 (i64) -> (i64) vtrig (vz64)
  br 3(vth, vt)
}
block 3 (vth: i32, vt: i64) {
  ; Post-thaw: wake T1 inside the restored `AnimatedProvider`!
  ; Retry on `-EAGAIN` in case T1 is momentarily re-entering `wait_and_inc` on thaw.
  v42 = i64.const 42
  vcnt = call.import 0.signal_wake (v42)
  vz64 = i64.const 0
  vok = i64.gt_s vcnt vz64
  br_if vok 4(vth, vcnt) 3(vth, vt)
}
block 4 (vth: i32, vcnt: i64) {
  vjs, vres = thread.join vth
  v10 = i64.const 10
  t1 = i64.mul vres v10
  ans = i64.add t1 vcnt
  return ans
}
}
func (i64, i64) -> (i64) {
block 0 (delta: i64, unused: i64) {
  ; Retry on `-EAGAIN` if Root is momentarily inside `wait_entered` on `OfferPolicy::Single`.
  r = call.import 0.wait_and_inc (delta)
  vz = i64.const 0
  vok = i64.gt_s r vz
  br_if vok 1(r) 0(delta, unused)
}
block 1 (r: i64) {
  return r
}
}
"#,
    );
    let digest = module_digest(&caller_mod);

    for (label, freeze_jit, freeze_mode, thaw_jit, thaw_mode) in [
        (
            "bc-coop->bc-coop",
            false,
            RunMode::Cooperative,
            false,
            RunMode::Cooperative,
        ),
        (
            "bc-par->bc-par",
            false,
            RunMode::Parallel,
            false,
            RunMode::Parallel,
        ),
        (
            "bc-par->clif",
            false,
            RunMode::Parallel,
            true,
            RunMode::Parallel,
        ),
        (
            "clif->clif",
            true,
            RunMode::Parallel,
            true,
            RunMode::Parallel,
        ),
        (
            "clif->bc-par",
            true,
            RunMode::Parallel,
            false,
            RunMode::Parallel,
        ),
    ] {
        let mut router = CapRouter::new();
        router.route_handle(TRIG_TYPE, 1, FreezeTriggerCap::new(Some(0)));
        let cfg = RunConfig {
            mode: freeze_mode,
            module_digest: Some(digest),
            caps: Arc::new(router),
            initial_grants: vec![
                InitialGrant {
                    name: "anim".into(),
                    kind: GrantKind::PassiveOffer {
                        engine: compile_bytecode(&provider_mod).unwrap(),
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
        let out = run(compile_for(&caller_mod, freeze_jit), 0, &[], cfg);
        let snap = out.snapshot.unwrap_or_else(|| {
            panic!(
                "{label}: mid-call PassiveOffer freeze failed, exit={:?}",
                out.exit
            )
        });
        let art = decode_runtime_artifact(&snap).expect("decode v65 pending_passive snapshot");
        assert_eq!(art.passive_domains.len(), 1);
        assert_eq!(
            art.pending_passive.len(),
            1,
            "{label}: must capture 1 PendingPassiveCallSnap"
        );
        assert_eq!(
            art.pending_passive[0].target_domain_idx, 1,
            "{label}: pending_passive must target unified passive domain idx 1"
        );

        let thaw_eng = compile_for(&caller_mod, thaw_jit);
        let mut trouter = CapRouter::new();
        trouter.route_handle(TRIG_TYPE, 1, FreezeTriggerCap::new(None));
        let tcfg = RunConfig {
            mode: thaw_mode,
            module_digest: Some(digest),
            caps: Arc::new(trouter),
            initial_grants: vec![InitialGrant {
                name: "trig".into(),
                kind: GrantKind::Host {
                    type_id: TRIG_TYPE,
                    inner_handle: 1,
                },
            }],
            ..RunConfig::default()
        };
        let out2 = thaw(thaw_eng, digest, 0, &snap, tcfg)
            .unwrap_or_else(|e| panic!("{label}: thaw failed: {e:?}"));
        assert_eq!(
            out2.exit,
            ContextExit::Returned(vec![1421]),
            "{label}: mid-call PassiveOffer must resume and return 142 with call_count == 1 (1421)"
        );
    }
}

// -------------------------------------------------------------------------------------------------
// 10. #3374 PR B — Hostile v65 snapshot thaw fail-closed checks (dangling call_id, OOB
//     caller_domain_idx, duplicate call_id, sealed svc_notify, tampered pending_passive frame).
// -------------------------------------------------------------------------------------------------

#[test]
fn hostile_v63_inflight_rpc_and_svc_notify_thaw_fail_closed() {
    let provider_mod = parse(
        r#"
memory 16
type 0 (i64) -> (i64)
type 1 () -> (i64)
type 2 interface { wait_and_inc: 0, wait_entered: 1, signal_wake: 0 }
export 0 interface "anim" 2 { 0, 1, 2 }
func (i64) -> (i64) {
block 0 (delta: i64) {
  v1 = i32.const 1
  ventered_addr = i64.const 32776
  i32.atomic.store ventered_addr v1
  vn0 = atomic.notify ventered_addr v1
  vgate_addr = i64.const 32784
  vz32 = i32.const 0
  vinf = i64.const -1
  vw = i32.atomic.wait vgate_addr vz32 vinf
  return delta
}
}
func () -> (i64) {
block 0 () {
  ventered_addr = i64.const 32776
  ve = i32.atomic.load ventered_addr
  vz32 = i32.const 0
  vis0 = i32.eq ve vz32
  br_if vis0 1() 2()
}
block 1 () {
  ventered_addr = i64.const 32776
  vz32 = i32.const 0
  vinf = i64.const -1
  vw = i32.atomic.wait ventered_addr vz32 vinf
  br 0()
}
block 2 () {
  v1 = i64.const 1
  return v1
}
}
func (i64) -> (i64) {
block 0 (val: i64) {
  return val
}
}
"#,
    );
    let caller_mod = parse(
        r#"
memory 16
data 18000 "trig"
type 0 (i64) -> (i64)
type 1 () -> (i64)
type 2 interface { wait_and_inc: 0, wait_entered: 1, signal_wake: 0 }
import 0 interface "anim" 2
func () -> (i64) {
block 0 () {
  v1 = i64.const 1
  vz64 = i64.const 0
  vth = thread.spawn 1 v1 vz64
  ve = call.import 0.wait_entered ()
  vp_t = i64.const 18000
  vl_t = i64.const 4
  vtrig = self.resolve vp_t vl_t
  vt = call.cap 109 0 (i64) -> (i64) vtrig (vz64)
  vjs, vres = thread.join vth
  return vres
}
}
func (i64, i64) -> (i64) {
block 0 (delta: i64, unused: i64) {
  r = call.import 0.wait_and_inc (delta)
  return r
}
}
"#,
    );
    let digest = module_digest(&caller_mod);
    let mut router = CapRouter::new();
    router.route_handle(TRIG_TYPE, 1, FreezeTriggerCap::new(Some(0)));
    let cfg = RunConfig {
        mode: RunMode::Cooperative,
        module_digest: Some(digest),
        caps: Arc::new(router),
        initial_grants: vec![
            InitialGrant {
                name: "anim".into(),
                kind: GrantKind::PassiveOffer {
                    engine: compile_bytecode(&provider_mod).unwrap(),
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
    let snap = run(compile_bytecode(&caller_mod).unwrap(), 0, &[], cfg)
        .snapshot
        .expect("capture pending_passive seed");
    let base_art = decode_runtime_artifact(&snap).expect("decode seed");
    assert_eq!(base_art.pending_passive.len(), 1);

    // Tamper `pending_passive[0].frames.frames[0].block` out of bounds -> thaw MUST fail closed!
    let mut bad_pa_frame = base_art;
    bad_pa_frame.pending_passive[0].frames.frames[0].block = 999;
    let bad_bytes = encode_runtime_artifact(&bad_pa_frame);
    let mut trouter = CapRouter::new();
    trouter.route_handle(TRIG_TYPE, 1, FreezeTriggerCap::new(None));
    let res = thaw(
        compile_bytecode(&caller_mod).unwrap(),
        digest,
        0,
        &bad_bytes,
        RunConfig {
            module_digest: Some(digest),
            caps: Arc::new(trouter),
            initial_grants: vec![InitialGrant {
                name: "trig".into(),
                kind: GrantKind::Host {
                    type_id: TRIG_TYPE,
                    inner_handle: 1,
                },
            }],
            ..RunConfig::default()
        },
    );
    assert!(
        matches!(res, Err(RuntimeSnapshotError::Malformed(_))),
        "tampered pending_passive callee block must fail closed on thaw"
    );
}

// -------------------------------------------------------------------------------------------------
// 11. #1681 — Permanently revoked offers (dead unnamed child_offer, dead named external LiveOffer,
//     and poisoned AnimatedOffer) survive freeze/thaw and double-freeze as `RevokedOffer`,
//     always returning `-EBADF` without resurrecting dead capabilities (Invariant #5).
// -------------------------------------------------------------------------------------------------

#[test]
fn revoked_live_offer_and_poisoned_animated_offer_survive_freeze_thaw() {
    // 1. Unnamed `child_offer` whose child was killed before freeze, plus double-freeze.
    let child_mod = parse(
        r#"
memory 16
type 0 (i64) -> (i64)
type 1 interface { echo: 0 }
export 0 interface "svc" 1 { 1 }
func () -> (i64) {
block 0 () {
  vz = i32.const 0
  vzero = i64.const 0
  vn = call.cap 4294967295 9 (i64) -> (i64) vz (vzero)
  return vn
}
}
func (i64) -> (i64) {
block 0 (x: i64) {
  return x
}
}
"#,
    );
    let rec_hex = SpawnRec::default()
        .encode()
        .iter()
        .map(|b| format!("\\x{b:02x}"))
        .collect::<String>();
    let parent_src = format!(
        r#"
memory 18
data 17408 "{rec_hex}"
data 18000 "inst"
data 18016 "child"
data 18032 "bud"
data 18048 "trig"
type 0 (i64) -> (i64)
type 1 interface {{ echo: 0 }}
func () -> (i64) {{
block 0 () {{
  vp_i = i64.const 18000
  vl_i = i64.const 4
  vinst = self.resolve vp_i vl_i
  vp_c = i64.const 18016
  vl_c = i64.const 5
  vcmod = self.resolve vp_c vl_c
  vp_b = i64.const 18032
  vl_b = i64.const 3
  vbud = self.resolve vp_b vl_b
  qm = i64.const {mod_at}
  i32.store qm vcmod
  qb = i64.const {bud_at}
  i32.store qb vbud
  qrec = i64.const 17408
  vchild = call.cap 6 0 (i64) -> (i32) vinst (qrec)
  vz64 = i64.const 0
  ; Mint unnamed `child_offer`, then kill + join child so the LiveOffer is permanently revoked.
  voffer = call.cap 6 5 (i32, i64) -> (i32) vinst (vchild, vz64)
  vk = call.cap 6 4 (i32) -> (i32) vinst (vchild)
  vj_st, vj_v = call.cap 6 1 (i32) -> (i64, i64) vinst (vchild)
  ; First freeze while holding the dead unnamed LiveOffer.
  vp_t = i64.const 18048
  vl_t = i64.const 4
  vtrig = self.resolve vp_t vl_t
  vt1 = call.cap 109 0 (i64) -> (i64) vtrig (vz64)
  ; Second freeze (tests RevokedOffer -> RevokedOffer roundtrip).
  vt2 = call.cap 109 0 (i64) -> (i64) vtrig (vz64)
  ; Call the revoked offer after thaw -> must return -EBADF (-9).
  v42 = i64.const 42
  vr = call.cap 268435456 0 (i64) -> (i64) voffer (v42)
  return vr
}}
}}
"#,
        mod_at = 17408 + SpawnRec::MODULE_AT,
        bud_at = 17408 + SpawnRec::BUDGET_AT,
    );
    let parent_mod = parse(&parent_src);
    let parent_digest = module_digest(&parent_mod);
    let child_eng = compile_bytecode(&child_mod).unwrap();

    let mut r1 = CapRouter::new();
    r1.route_handle(TRIG_TYPE, 1, FreezeTriggerCap::new(Some(0)));
    let out1 = run(
        compile_bytecode(&parent_mod).unwrap(),
        0,
        &[],
        RunConfig {
            module_digest: Some(parent_digest),
            caps: Arc::new(r1),
            initial_grants: vec![
                InitialGrant {
                    name: "inst".into(),
                    kind: GrantKind::Instantiator,
                },
                InitialGrant {
                    name: "child".into(),
                    kind: GrantKind::Module(child_eng.clone()),
                },
                InitialGrant {
                    name: "bud".into(),
                    kind: GrantKind::BudgetLimits(temen_kernel::Limits {
                        mem: 8 << 20,
                        tasks: 8,
                        lanes: 2,
                        ..temen_kernel::Limits::default()
                    }),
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
        },
    );
    let snap1 = out1.snapshot.unwrap_or_else(|| {
        panic!(
            "freeze holding dead unnamed child_offer must succeed: exit={:?} notes={:?}",
            out1.exit, out1.notes
        )
    });
    let art1 = decode_runtime_artifact(&snap1).expect("decode snap1");
    assert!(
        art1.handles.iter().any(|h| matches!(
            h.kind,
            temen_snapshot::runtime::DurableHandleKind::RevokedOffer { .. }
        )),
        "dead child_offer must serialize as DurableHandleKind::RevokedOffer"
    );

    // Thaw #1 -> hits second freeze (verifies RevokedOffer re-captures cleanly).
    let mut r2 = CapRouter::new();
    r2.route_handle(TRIG_TYPE, 1, FreezeTriggerCap::new(Some(0)));
    let out2 = thaw(
        compile_bytecode(&parent_mod).unwrap(),
        parent_digest,
        0,
        &snap1,
        RunConfig {
            module_digest: Some(parent_digest),
            caps: Arc::new(r2),
            initial_grants: vec![
                InitialGrant {
                    name: "inst".into(),
                    kind: GrantKind::Instantiator,
                },
                InitialGrant {
                    name: "child".into(),
                    kind: GrantKind::Module(child_eng.clone()),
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
        },
    )
    .expect("thaw #1");
    let snap2 = out2
        .snapshot
        .expect("double-freeze holding RevokedOffer must succeed");

    // Thaw #2 (on Cranelift if available) -> calling revoked handle must return -EBADF (-9).
    let mut r3 = CapRouter::new();
    r3.route_handle(TRIG_TYPE, 1, FreezeTriggerCap::new(None));
    let out3 = thaw(
        compile_for(&parent_mod, true),
        parent_digest,
        0,
        &snap2,
        RunConfig {
            mode: RunMode::Parallel,
            module_digest: Some(parent_digest),
            caps: Arc::new(r3),
            initial_grants: vec![
                InitialGrant {
                    name: "inst".into(),
                    kind: GrantKind::Instantiator,
                },
                InitialGrant {
                    name: "child".into(),
                    kind: GrantKind::Module(child_eng),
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
        },
    )
    .expect("thaw #2");
    assert_eq!(
        out3.exit,
        ContextExit::Returned(vec![-9]),
        "revoked child_offer must return -EBADF (-9) after double freeze/thaw"
    );

    // 2. Poisoned AnimatedOffer stays permanently revoked across freeze/thaw (even if host
    //    passes a fresh live provider under the same name on thaw — never resurrects dead caps!).
    let trap_provider = parse(
        r#"
memory 16
type 0 (i64) -> (i64)
type 1 interface { boom: 0 }
export 0 interface "boom" 1 { 0 }
func (i64) -> (i64) {
block 0 (x: i64) {
  vz = i64.const 0
  vd = i64.div_s x vz
  return vd
}
}
"#,
    );
    let ok_provider = parse(
        r#"
memory 16
type 0 (i64) -> (i64)
type 1 interface { boom: 0 }
export 0 interface "boom" 1 { 0 }
func (i64) -> (i64) {
  block 0 (x: i64) {
    v1 = i64.const 100
    r = i64.add x v1
    return r
  }
}
"#,
    );
    let anim_caller = parse(
        r#"
memory 16
data 18000 "trig"
type 0 (i64) -> (i64)
type 1 interface { boom: 0 }
import 0 interface "svc" 1
func () -> (i64) {
block 0 () {
  v7 = i64.const 7
  vfirst = call.import 0.boom (v7)
  vp_t = i64.const 18000
  vl_t = i64.const 4
  vtrig = self.resolve vp_t vl_t
  vz = i64.const 0
  vt = call.cap 109 0 (i64) -> (i64) vtrig (vz)
  vsecond = call.import 0.boom (v7)
  vsum = i64.add vfirst vsecond
  return vsum
}
}
"#,
    );
    let anim_digest = module_digest(&anim_caller);
    let mut ar1 = CapRouter::new();
    ar1.route_handle(TRIG_TYPE, 1, FreezeTriggerCap::new(Some(0)));
    let aout1 = run(
        compile_bytecode(&anim_caller).unwrap(),
        0,
        &[],
        RunConfig {
            module_digest: Some(anim_digest),
            caps: Arc::new(ar1),
            initial_grants: vec![
                InitialGrant {
                    name: "svc".into(),
                    kind: GrantKind::PassiveOffer {
                        engine: compile_bytecode(&trap_provider).unwrap(),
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
        },
    );
    let asnap = aout1
        .snapshot
        .expect("freeze holding poisoned PassiveOffer must succeed");
    let aart = decode_runtime_artifact(&asnap).expect("decode poisoned passive snap");
    assert!(
        aart.passive_domains.is_empty(),
        "poisoned passive LiveOffer must serialize as RevokedOffer without dead passive domain state"
    );
    let mut ar2 = CapRouter::new();
    ar2.route_handle(TRIG_TYPE, 1, FreezeTriggerCap::new(None));
    let aout2 = thaw(
        compile_bytecode(&anim_caller).unwrap(),
        anim_digest,
        0,
        &asnap,
        RunConfig {
            module_digest: Some(anim_digest),
            caps: Arc::new(ar2),
            initial_grants: vec![
                // Even if the restoring host offers a fresh live "svc", the previously poisoned
                // handle must stay permanently revoked (-EBADF, Invariant #5).
                InitialGrant {
                    name: "svc".into(),
                    kind: GrantKind::PureOffer {
                        engine: compile_bytecode(&ok_provider).unwrap(),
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
        },
    )
    .expect("thaw poisoned animated offer");
    assert_eq!(
        aout2.exit,
        ContextExit::Returned(vec![-18]),
        "poisoned AnimatedOffer must return -EBADF (-9) before and after thaw (-18 total), never resurrecting"
    );
}

/// `#3391`: `DomainSession::capture_checkpoint` / `restore_checkpoint` inside `CheckpointLadder`
/// rewinds both root memory and stateful passive `LiveOffer` domains together, stores only `Weak`
/// refs to passive domains so `freeze_idle()` still succeeds while checkpoints sit in the ladder,
/// and shares `CapHandler::check_durable` fail-closed semantics with `freeze_idle()`.
#[test]
fn session_checkpoint_ladder_rewinds_passive_offer_and_allows_freeze_idle() {
    use temen_runtime::{CapHandler, CheckpointLadder, SessionCheckpoint};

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
    let session_mod = parse(
        r#"
memory 16
type 0 (i64) -> (i64)
type 1 interface { inc: 0 }
import 0 interface "svc" 1
export 0 func "step" 0
func (i64) -> (i64) {
block 0 (x: i64) {
  vp = i64.const 32768
  vlocal = i64.load vp
  vlocal2 = i64.add vlocal x
  i64.store vp vlocal2
  vsvc = call.import 0.inc (x)
  vsum = i64.add vlocal2 vsvc
  return vsum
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
                name: "svc".into(),
                kind: GrantKind::PassiveOffer {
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

    let mut ladder: CheckpointLadder<SessionCheckpoint> = CheckpointLadder::new(1, 8, 0);
    // Tick 0: root=0, svc=0
    ladder.take(0, sess.capture_checkpoint().expect("cp 0"));
    assert_eq!(
        sess.call_func(0, &[10]).exit,
        ContextExit::Returned(vec![20])
    );
    // Tick 1: root=10, svc=10
    ladder.take(1, sess.capture_checkpoint().expect("cp 1"));
    assert_eq!(
        sess.call_func(0, &[5]).exit,
        ContextExit::Returned(vec![30])
    );
    // Tick 2: root=15, svc=15
    ladder.take(2, sess.capture_checkpoint().expect("cp 2"));
    assert_eq!(
        sess.call_func(0, &[7]).exit,
        ContextExit::Returned(vec![44])
    );

    // Holding checkpoints in the ladder must NOT inflate passive-domain Arc strong_counts or
    // block `freeze_idle()`.
    let snap = sess
        .freeze_idle()
        .expect("freeze_idle succeeds while checkpoints sit in the ladder");
    let art = decode_runtime_artifact(&snap).expect("decode artifact");
    assert_eq!(art.passive_domains.len(), 1);

    // Rewind to tick 1: both root memory (10) and passive offer memory (10) rewind together.
    let (at, cp1) = ladder.nearest_at_or_before(1).expect("rung 1");
    assert_eq!(at, 1);
    sess.restore_checkpoint(cp1).expect("restore cp 1");
    assert_eq!(
        sess.call_func(0, &[5]).exit,
        ContextExit::Returned(vec![30]),
        "rewound session replays tick 1 -> 2 identically across root + passive LiveOffer"
    );

    // Rewind to tick 0: both reset cleanly to 0.
    let (at0, cp0) = ladder.nearest_at_or_before(0).expect("rung 0");
    assert_eq!(at0, 0);
    sess.restore_checkpoint(cp0).expect("restore cp 0");
    assert_eq!(
        sess.call_func(0, &[1]).exit,
        ContextExit::Returned(vec![2]),
        "rewound session replays from tick 0 cleanly"
    );

    // Non-durable CapHandler refuses both `capture_checkpoint()` and `freeze_idle()` identically.
    struct NonDurableCap;
    impl CapHandler for NonDurableCap {
        fn call(
            &self,
            _domain: temen_kernel::DomainId,
            _ctx: temen_kernel::ContextId,
            _handle: i32,
            _type_id: u32,
            _op: u32,
            _args: &[i64],
            _mem: Option<&dyn temen_kernel::GuestMem>,
        ) -> temen_kernel::CapOutcome {
            temen_kernel::CapOutcome::Ready(vec![0])
        }
        fn check_durable(&self) -> Result<(), &'static str> {
            Err("webgpu")
        }
    }
    let nondurable_mod = parse(
        r#"
memory 16
export 0 func "step" 0
func () -> (i64) {
block 0 () {
  v0 = i64.const 0
  return v0
}
}
"#,
    );
    let nd_sess = DomainSession::new(
        compile_bytecode(&nondurable_mod).unwrap(),
        RunConfig {
            module_digest: Some(module_digest(&nondurable_mod)),
            caps: Arc::new(NonDurableCap),
            ..RunConfig::default()
        },
    )
    .expect("nd session");
    assert!(matches!(
        nd_sess.capture_checkpoint(),
        Err(RuntimeSnapshotError::NonDurable("webgpu"))
    ));
    assert!(matches!(
        nd_sess.freeze_idle(),
        Err(RuntimeSnapshotError::NonDurable("webgpu"))
    ));
}

/// `#3424`: `DomainSession::capture_checkpoint` / `restore_checkpoint` recursively snapshots and
/// rewinds `SharedRegion` byte images and `PipeState` buffers referenced anywhere in the live
/// subtree, without inflating `Arc::strong_count` for `freeze_idle()`.
#[test]
fn domain_session_checkpoint_rewinds_shared_region_and_pipe_subtree() {
    use temen_kernel::SharedBacking;

    // Root writes a byte into its `pw` pipe end on every call and bumps a counter in its own mem.
    let root_mod = parse(
        r#"
memory 16
data 20480 "pw"
data 20496 "pr"
export 0 func "push" 0
export 1 func "drain" 1
func (i64) -> (i64) {
block 0 (val: i64) {
  addr = i64.const 20512
  i64.store addr val
  np = i64.const 20480
  nl = i64.const 2
  hpw = self.resolve np nl
  one = i64.const 1
  n = call.cap 0 1 (i64, i64) -> (i64) hpw (addr, one)
  return n
}
}
func () -> (i64) {
block 0 () {
  np = i64.const 20496
  nl = i64.const 2
  hpr = self.resolve np nl
  buf = i64.const 20520
  cap = i64.const 8
  n = call.cap 0 0 (i64, i64) -> (i64) hpr (buf, cap)
  return n
}
}
"#,
    );

    let region = temen_runtime::RuntimeSharedRegion::from_bytes(
        &vec![0u8; 4096],
        99,
        temen_kernel::MemSpaceId(99),
        false,
    )
    .expect("mint region");

    let mut sess = DomainSession::new(
        compile_bytecode(&root_mod).unwrap(),
        RunConfig {
            module_digest: Some(module_digest(&root_mod)),
            observe_domains: true,
            initial_grants: vec![
                InitialGrant {
                    name: "shared".into(),
                    kind: GrantKind::SharedRegion(Arc::clone(&region)),
                },
                InitialGrant {
                    name: "pw".into(),
                    kind: GrantKind::PipeEnd {
                        pipe_group: 7,
                        is_write: true,
                        cap: 64,
                    },
                },
                InitialGrant {
                    name: "pr".into(),
                    kind: GrantKind::PipeEnd {
                        pipe_group: 7,
                        is_write: false,
                        cap: 64,
                    },
                },
            ],
            ..RunConfig::default()
        },
    )
    .expect("session new");

    // Tick 0: region[0] = 0x11, pipe has 1 byte ('A').
    region.write_from(0, &[0x11]);
    assert_eq!(
        sess.call_func(0, &[i64::from(b'A')]).exit,
        ContextExit::Returned(vec![1])
    );
    let cp0 = sess.capture_checkpoint().expect("cp0");
    assert!(
        cp0.held_bytes() > 4096,
        "held_bytes must include SharedRegion and Pipe buffer: {}",
        cp0.held_bytes()
    );

    // Tick 1: mutate SharedRegion to 0x22 and push 2 more bytes ('B', 'C') into the pipe.
    region.write_from(0, &[0x22]);
    assert_eq!(
        sess.call_func(0, &[i64::from(b'B')]).exit,
        ContextExit::Returned(vec![1])
    );
    assert_eq!(
        sess.call_func(0, &[i64::from(b'C')]).exit,
        ContextExit::Returned(vec![1])
    );
    let mut byte = [0u8; 1];
    region.read_into(0, &mut byte);
    assert_eq!(byte[0], 0x22);

    // Rewind to tick 0: SharedRegion must revert to 0x11 and pipe must hold exactly 1 byte ('A').
    sess.restore_checkpoint(&cp0).expect("restore cp0");
    region.read_into(0, &mut byte);
    assert_eq!(
        byte[0], 0x11,
        "SharedRegion byte must rewind to tick 0 value"
    );
    assert_eq!(
        sess.call_func(1, &[]).exit,
        ContextExit::Returned(vec![1]),
        "Pipe buffer must rewind to exactly the 1 byte present at tick 0"
    );
}

// Keep unused imports check clean on all cfg combinations.
#[allow(dead_code)]
fn _keep_atomic_bool(_: &AtomicBool) {}
