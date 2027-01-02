//! Integration tests for browser wasm-JIT tier-up, §22 `JitInvoke`, `DeclaredCapHub` `CapPark`,
//! slice-bounded `pump_for`, suspending-leaf `bounce`/`Resume`, and `BytecodeMem` page-map
//! introspection on `temen-runtime::CoopPump` (`#3191` Stage 3b-2b PR 2b-4a).

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;

use temen_ir::{cap_id, ValType};
use temen_kernel::{ContextExit, Trap};
use temen_runtime::{
    compile_bytecode, CapRouter, CoopPump, DeclaredCapHub, Footprint, GrantKind, Hotness,
    InitialGrant, ProgramEmit, PumpStep, RunConfig, StdPowerbox, TierUpConfig,
};

fn parse(src: &str) -> temen_ir::Module {
    let m = temen_text::parse_module(src).expect("parse module");
    temen_verify::verify_module(&m).expect("verify module");
    m
}

/// Flat-addressable window on every target (Unix, Windows, wasm), matching what browser tier-up
/// provides (`Region::owned_zeroed` with `host_page_size()`).
fn flat_region(size: u64) -> Arc<temen_mem::Region> {
    Arc::new(temen_mem::Region::owned_zeroed(size, temen_mem::host_page_size()).expect("flat"))
}

#[test]
fn region_tierup_direct_and_indirect() {
    let m = parse(
        r#"
func (i64) -> (i64) {
block 0 (v0: i64) {
  v1 = call 1 (v0)
  v2 = ref.func 1
  v3 = call.dyn (i64) -> (i64) v2 (v1)
  return v3
}
}
func (i64) -> (i64) {
block 0 (v0: i64) {
  v1 = i64.const 10
  v2 = i64.add v0 v1
  return v2
}
}
"#,
    );
    let eng = compile_bytecode(&m).expect("compile");
    let tierup = TierUpConfig {
        root_fallback: None,
        root: ProgramEmit {
            eligible: Arc::from([false, true]),
            page_checked: false,
            parks: false,
            hot: Hotness::default(),
        },
        leaf: None,
        modules: None,
        linked: None,
    };
    let mut pump =
        CoopPump::new_with_tierup(eng, 0, &[5], RunConfig::default(), tierup).expect("pump");
    let mut hits = Vec::new();
    let out = loop {
        match pump.pump() {
            PumpStep::TierUp {
                module,
                func,
                argv,
                mapped,
                memory,
            } => {
                assert_eq!(module, 0);
                assert_eq!(func, 1);
                assert_eq!(mapped, 0);
                assert!(memory.is_none());
                assert!(pump.pending_task().is_some());
                hits.push(argv[0]);
                // Emulated emitted wasm computes arg + 100 (distinct from interpreter's + 10)
                // to prove the emitted tier actually ran both direct and indirect calls.
                pump.deliver_tierup(&[argv[0] + 100]);
            }
            PumpStep::Done(out) => break out,
            other => panic!("unexpected PumpStep: {:?}", std::mem::discriminant(&other)),
        }
    };
    assert_eq!(hits, vec![5, 105]);
    assert_eq!(out.exit, ContextExit::Returned(vec![205]));
    assert!(pump.pending_task().is_none());
}

#[test]
fn hotness_throttling_cools_and_rewarms() {
    // f0 calls f1(arg) 6 times: first 2 tier up with low work (1 < per_call=10) -> cools;
    // next 2 run interpreted with loop work >= 10 -> rewarms; final 2 tier up again!
    let m = parse(
        r#"
func () -> (i64) {
block 0 () {
  v0 = i64.const 0
  v1 = i64.const 0
  br 1(v0, v1)
}
block 1 (vi: i64, vacc: i64) {
  v2 = i64.const 6
  v3 = i64.lt_s vi v2
  br_if v3 2(vi, vacc) 3(vacc)
}
block 2 (vi: i64, vacc: i64) {
  v4 = i64.const 12
  v5 = call 1 (v4)
  v6 = i64.add vacc v5
  v7 = i64.const 1
  v8 = i64.add vi v7
  br 1(v8, v6)
}
block 3 (vacc: i64) {
  return vacc
}
}
func (i64) -> (i64) {
block 0 (vn: i64) {
  v0 = i64.const 0
  br 1(v0, vn)
}
block 1 (vi: i64, vn: i64) {
  v1 = i64.lt_s vi vn
  br_if v1 2(vi, vn) 3(vi)
}
block 2 (vi: i64, vn: i64) {
  v2 = i64.const 1
  v3 = i64.add vi v2
  br 1(v3, vn)
}
block 3 (vret: i64) {
  return vret
}
}
"#,
    );
    let eng = compile_bytecode(&m).expect("compile");
    let tierup = TierUpConfig {
        root_fallback: None,
        root: ProgramEmit {
            eligible: Arc::from([false, true]),
            page_checked: false,
            parks: false,
            hot: Hotness {
                per_call: 10,
                window: 2,
            },
        },
        leaf: None,
        modules: None,
        linked: None,
    };
    let mut pump =
        CoopPump::new_with_tierup(eng, 0, &[], RunConfig::default(), tierup).expect("pump");
    let mut tierup_count = 0usize;
    let out = loop {
        match pump.pump() {
            PumpStep::TierUp { func, argv, .. } => {
                assert_eq!(func, 1);
                tierup_count += 1;
                // First 2 crossings report low work (1) to cool f1; after re-warming, report high work.
                pump.set_emitted_work(if tierup_count <= 2 { 1 } else { 20 });
                pump.deliver_tierup(&[argv[0]]);
            }
            PumpStep::Done(out) => break out,
            _ => panic!("unexpected step"),
        }
    };
    // Calls 1 & 2 tier up (cold after 2); calls 3 & 4 run interpreted and rewarm; calls 5 & 6 tier up.
    assert_eq!(tierup_count, 4);
    assert_eq!(out.exit, ContextExit::Returned(vec![72]));
}

#[test]
fn tierup_declines_on_ro_data_unless_page_checked() {
    let m = parse(
        r#"
memory 16
data ro 16384 "\x2a\x00\x00\x00\x00\x00\x00\x00"
func () -> (i64) {
block 0 () {
  v0 = call 1 ()
  return v0
}
}
func () -> (i64) {
block 0 () {
  v0 = i64.const 16384
  v1 = i64.load v0
  return v1
}
}
"#,
    );

    // 1. Without page_checked: RO data page makes scalar_extent() == None -> declines to interp.
    let mut pump_unpaged = CoopPump::new_with_tierup(
        compile_bytecode(&m).expect("compile"),
        0,
        &[],
        RunConfig {
            external_region: Some(flat_region(1 << 16)),
            ..RunConfig::default()
        },
        TierUpConfig {
            root_fallback: None,
            root: ProgramEmit {
                eligible: Arc::from([false, true]),
                page_checked: false,
                parks: false,
                hot: Hotness::default(),
            },
            leaf: None,
            modules: None,
            linked: None,
        },
    )
    .expect("pump_unpaged");
    assert!(pump_unpaged.window_scalar_extent().is_none());
    let mut unpaged_hits = 0usize;
    let out = loop {
        match pump_unpaged.pump() {
            PumpStep::TierUp { .. } => {
                unpaged_hits += 1;
                pump_unpaged.deliver_tierup(&[0]);
            }
            PumpStep::Done(out) => break out,
            _ => panic!("unexpected step"),
        }
    };
    assert_eq!(unpaged_hits, 0, "unpaged tier-up must decline on RO data");
    assert_eq!(out.exit, ContextExit::Returned(vec![42]));

    // 2. With page_checked: surfaces TierUp with reserved_size and exact mem_map_info().
    let mut pump_paged = CoopPump::new_with_tierup(
        compile_bytecode(&m).expect("compile"),
        0,
        &[],
        RunConfig {
            external_region: Some(flat_region(1 << 16)),
            ..RunConfig::default()
        },
        TierUpConfig {
            root_fallback: None,
            root: ProgramEmit {
                eligible: Arc::from([false, true]),
                page_checked: true,
                parks: false,
                hot: Hotness::default(),
            },
            leaf: None,
            modules: None,
            linked: None,
        },
    )
    .expect("pump_paged");
    let mut paged_hits = 0usize;
    let out = loop {
        match pump_paged.pump() {
            PumpStep::TierUp { func, mapped, .. } => {
                assert_eq!(func, 1);
                assert_eq!(mapped, 1 << 16);
                let (page, initial, reserved, entries) =
                    pump_paged.mem_map_info().expect("mem_map_info");
                assert_eq!(page, temen_mem::host_page_size());
                assert_eq!(initial, 1 << 16);
                assert_eq!(reserved, 1 << 16);
                // Page at 16384 must be Ro (kind == 0).
                assert!(
                    entries.contains(&(16384, 0)),
                    "expected Ro entry at 16384: {entries:?}"
                );
                paged_hits += 1;
                let mut io = [0i64; 4];
                let n = pump_paged
                    .bounce(1, &mut io, None)
                    .expect("bounce ok")
                    .expect("sync bounce");
                assert_eq!(n, 1);
                pump_paged.deliver_tierup(&io[..n]);
            }
            PumpStep::Done(out) => break out,
            _ => panic!("unexpected step"),
        }
    };
    assert_eq!(paged_hits, 1);
    assert_eq!(out.exit, ContextExit::Returned(vec![42]));
}

#[test]
fn leaf_tierup_bounce_parks_on_declared_cap_and_resumes() {
    let m = parse(
        r#"
import 0 "ask" (i64) -> (i64)
func (i64) -> (i64) {
block 0 (v0: i64) {
  v1 = call 1 (v0)
  return v1
}
}
func (i64) -> (i64) {
block 0 (v0: i64) {
  v1 = call.import 0 (v0)
  v2 = i64.const 100
  v3 = i64.add v1 v2
  return v3
}
}
"#,
    );
    let hub = DeclaredCapHub::new();
    let mut router = CapRouter::new();
    router.route_handle(cap_id::GUEST_IMPL_BASE, 10, hub.handler("ask"));
    let cfg = RunConfig {
        caps: Arc::new(router),
        initial_grants: vec![InitialGrant {
            name: "ask".into(),
            kind: GrantKind::Host {
                type_id: cap_id::GUEST_IMPL_BASE,
                inner_handle: 10,
            },
        }],
        declared_caps: Some(Arc::clone(&hub)),
        ..RunConfig::default()
    };

    let saw_offer = Arc::new(AtomicBool::new(false));
    let saw_offer_cb = Arc::clone(&saw_offer);
    let tierup = TierUpConfig {
        root_fallback: None,
        root: ProgramEmit::default(),
        leaf: Some(Arc::new(move |offer| {
            assert_eq!(offer.module, 0);
            assert_eq!(offer.entry, 0);
            assert!(!offer.paged);
            assert!(
                offer.parks,
                "DeclaredCapHub import must classify leaf as parks=true"
            );
            saw_offer_cb.store(true, Ordering::Release);
            true
        })),
        modules: None,
        linked: None,
    };

    let mut pump =
        CoopPump::new_with_tierup(compile_bytecode(&m).expect("compile"), 0, &[7], cfg, tierup)
            .expect("pump");
    assert!(saw_offer.load(Ordering::Acquire));

    // 1. First pump surfaces whole-process leaf TierUp at entry func 0.
    match pump.pump() {
        PumpStep::TierUp {
            module, func, argv, ..
        } => {
            assert_eq!(module, 0);
            assert_eq!(func, 0);
            assert_eq!(&*argv, &[7]);
        }
        _ => panic!("expected leaf TierUp"),
    }

    // 2. Emitted leaf bounces into func 1 which calls declared cap "ask" and parks -> Ok(None).
    let mut io = [7i64, 0, 0, 0];
    assert_eq!(pump.bounce(1, &mut io, None).expect("bounce park"), None);

    // 3. Next pump surfaces CapPark { id } for the parked host capability.
    let cap_id_req = match pump.pump() {
        PumpStep::CapPark { id } => id,
        _ => panic!("expected CapPark"),
    };
    let req = hub.get(cap_id_req).expect("request recorded");
    assert_eq!(req.name, "ask");
    assert_eq!(req.args, vec![7]);

    // 4. Host completes the capability with 42 -> next pump resumes the suspended leaf bounce!
    assert!(hub.provide_cap(cap_id_req, 42, Some(&pump.waits())));
    let resumed = match pump.pump() {
        PumpStep::Resume { results } => results,
        _ => panic!("expected Resume after provide_cap"),
    };
    assert_eq!(&*resumed, &[142]);

    // 5. Emitted leaf finishes and delivers final result.
    pump.deliver_tierup(&[resumed[0] + 1]);
    match pump.pump() {
        PumpStep::Done(out) => assert_eq!(out.exit, ContextExit::Returned(vec![143])),
        _ => panic!("expected Done"),
    }
}

#[test]
fn jit_invoke_wasm_and_slot_introspection() {
    // §22 unit: `func (i64) -> (i64) { return arg + 7 }` with memory 16 matching parent.
    let unit_mod = parse(
        r#"
memory 16
func (i64) -> (i64) {
block 0 (v0: i64) {
  v1 = i64.const 7
  v2 = i64.add v0 v1
  return v2
}
}
"#,
    );
    let unit_bytes = temen_encode::encode_module(&unit_mod);
    let unit_len = unit_bytes.len();
    let host_src = format!(
        r#"
memory 16
import 0 "vm_jit_compile" (i64, i64) -> (i64)
import 1 "vm_jit_install" (i64) -> (i64)
import 2 "vm_jit_invoke2" (i64, i64) -> (i64)
import 3 "vm_jit_release" (i64) -> (i64)
func () -> (i64) {{
block 0 () {{
  v1 = i64.const 20480
  v2 = i64.const {unit_len}
  v3 = call.import 0 (v1, v2)
  v4 = call.import 1 (v3)
  v5 = i64.const 35
  v6 = call.import 2 (v3, v5)
  v7 = call.import 3 (v3)
  v4_32 = i32.wrap_i64 v4
  v8 = call.dyn (i64) -> (i64) v4_32 (v6)
  return v8
}}
}}
"#
    );
    let mut host_mod = parse(&host_src);
    host_mod.data.push(temen_ir::Data {
        offset: 20480,
        readonly: false,
        bytes: unit_bytes,
    });

    let fake_wasm: Arc<[u8]> = Arc::from(&b"\0asm\x01\x00\x00\x00"[..]);
    let emit_count = Arc::new(AtomicUsize::new(0));
    let emit_count_cb = Arc::clone(&emit_count);
    let fake_wasm_cb = Arc::clone(&fake_wasm);

    let mut cfg = RunConfig {
        external_region: Some(flat_region(1 << 16)),
        jit_wasm_emitter: Some(Arc::new(move |_m, _ref_slots, _geom| {
            emit_count_cb.fetch_add(1, Ordering::AcqRel);
            Some(Arc::clone(&fake_wasm_cb))
        })),
        ..RunConfig::default()
    }
    .with_jit(4);
    let pb = StdPowerbox::new(Vec::new());
    pb.configure_run(&mut cfg);

    let mut pump =
        CoopPump::new(compile_bytecode(&host_mod).expect("compile"), 0, &[], cfg).expect("pump");
    assert_eq!(pump.jit_table_log2(), 4);
    let gen0 = pump.table_gen();

    let mut saw_invoke = false;
    let out = loop {
        match pump.pump() {
            PumpStep::JitInvoke {
                code,
                wasm,
                argv,
                params,
                results,
                mapped,
                memory,
            } => {
                saw_invoke = true;
                assert!(code >= 1);
                assert_eq!(&*wasm, &*fake_wasm);
                assert_eq!(&*argv, &[35]);
                assert_eq!(&*params, &[ValType::I64]);
                assert_eq!(&*results, &[ValType::I64]);
                assert_eq!(mapped, 1 << 16);
                assert!(memory.is_none());
                // Install already happened before invoke -> table_gen moved and slot 1 holds unit 1!
                assert!(pump.table_gen() > gen0);
                let (dom_id, unit_id) = pump.slot_unit(1).expect("installed slot 1");
                assert_eq!(dom_id, 0);
                assert_eq!(unit_id, code as u32);
                assert_eq!(pump.jit_unit_wasm(unit_id).as_deref(), Some(&*fake_wasm));
                let (ep, er) = pump.jit_unit_sig(unit_id).expect("unit sig");
                assert_eq!(&*ep, &[ValType::I64]);
                assert_eq!(&*er, &[ValType::I64]);
                // Bounce into installed slot 1 directly from emitted JIT frame!
                let mut io = [10i64, 0];
                let n = pump
                    .bounce(1, &mut io, None)
                    .expect("bounce installed unit")
                    .expect("sync");
                assert_eq!(n, 1);
                assert_eq!(io[0], 17);
                // Return 35 + 100 = 135 from emulated wasm invoke.
                pump.deliver_jit_invoke_vals(&[135]);
            }
            PumpStep::Done(out) => break out,
            _ => panic!("unexpected step"),
        }
    };
    assert!(saw_invoke);
    assert_eq!(emit_count.load(Ordering::Acquire), 1);
    // After `Jit.release`, `call.dyn` still called installed slot 1 (135 + 7 = 142)!
    assert_eq!(out.exit, ContextExit::Returned(vec![142]));
    // Unit metadata stays inspectable via slot_unit even after handle release!
    assert!(pump.slot_unit(1).is_some());
}

#[test]
fn pump_for_slice_budget_pauses_and_resumes() {
    let m = parse(
        r#"
func (i64) -> (i64) {
block 0 (vn: i64) {
  v0 = i64.const 0
  br 1(v0, vn)
}
block 1 (vi: i64, vn: i64) {
  v1 = i64.lt_s vi vn
  br_if v1 2(vi, vn) 3(vi)
}
block 2 (vi: i64, vn: i64) {
  v2 = i64.const 1
  v3 = i64.add vi v2
  br 1(v3, vn)
}
block 3 (vret: i64) {
  return vret
}
}
"#,
    );
    let mut pump = CoopPump::new(
        compile_bytecode(&m).expect("compile"),
        0,
        &[200],
        RunConfig::default(),
    )
    .expect("pump");
    let mut pauses = 0usize;
    let out = loop {
        match pump.pump_for(15) {
            PumpStep::Paused => pauses += 1,
            PumpStep::Done(out) => break out,
            _ => panic!("unexpected step"),
        }
    };
    assert!(pauses >= 5, "expected multiple Paused slices, got {pauses}");
    assert_eq!(out.exit, ContextExit::Returned(vec![200]));
}

#[test]
fn external_region_no_seed_page_map_and_footprint() {
    let m = parse(
        r#"
memory 16
data 16384 "\x11\x22\x33\x44"
func () -> (i64) {
block 0 () {
  v0 = i64.const 16384
  v1 = i64.load v0
  return v1
}
}
"#,
    );
    let region = flat_region(1 << 16);
    // Pre-write sentinel value 0xAABB_CCDD into the external region; with seed=false it must stay!
    region.write_from(16384, &0xAABB_CCDDu64.to_le_bytes());
    let cfg = RunConfig {
        external_region: Some(Arc::clone(&region)),
        external_region_seed: false,
        external_region_page_map: Some(vec![(16384, 0)]), // mark page 16384 Ro
        ..RunConfig::default()
    };
    let mut pump =
        CoopPump::new(compile_bytecode(&m).expect("compile"), 0, &[], cfg).expect("pump");
    assert_eq!(
        pump.footprint(),
        Footprint {
            windows: 1,
            units: 1,
        }
    );
    let (page, initial, reserved, entries) = pump.mem_map_info().expect("map_info");
    assert_eq!(page, temen_mem::host_page_size());
    assert_eq!(initial, 1 << 16);
    assert_eq!(reserved, 1 << 16);
    assert!(entries.contains(&(16384, 0)));
    assert_eq!(
        pump.read_window(16384, 8),
        Some(0xAABB_CCDDu64.to_le_bytes().to_vec())
    );
    let active_reg = pump.active_region().expect("active_region");
    assert_eq!(active_reg.len(), 1 << 16);
    pump.record_fault_addr(0x1234);
    match pump.pump() {
        PumpStep::Done(out) => {
            assert_eq!(out.exit, ContextExit::Returned(vec![0xAABB_CCDD]));
            assert_eq!(out.fault_addr, Some(0x1234));
        }
        _ => panic!("expected Done"),
    }
}

#[test]
fn deliver_tierup_trap_ends_domain_cleanly() {
    let m = parse(
        r#"
func () -> (i64) {
block 0 () {
  v0 = call 1 ()
  return v0
}
}
func () -> (i64) {
block 0 () {
  v0 = i64.const 1
  return v0
}
}
"#,
    );
    let mut pump = CoopPump::new_with_tierup(
        compile_bytecode(&m).expect("compile"),
        0,
        &[],
        RunConfig::default(),
        TierUpConfig {
            root_fallback: None,
            root: ProgramEmit {
                eligible: Arc::from([false, true]),
                page_checked: false,
                parks: false,
                hot: Hotness::default(),
            },
            leaf: None,
            modules: None,
            linked: None,
        },
    )
    .expect("pump");
    assert!(matches!(pump.pump(), PumpStep::TierUp { func: 1, .. }));
    pump.deliver_tierup_trap(Trap::DivByZero);
    match pump.pump() {
        PumpStep::Done(out) => assert_eq!(out.exit, ContextExit::Trapped(Trap::DivByZero)),
        _ => panic!("expected Done(Trapped(DivByZero))"),
    }
}

/// Regression for `#2901`: calling `pump()` or `pump_for()` while a `TierUp` handoff has not been
/// answered via `deliver_tierup*` must fail closed with `Trap::Malformed` instead of continuing
/// without the parked task or returning a spurious `Idle`/`ThreadFault`.
#[test]
fn pump_while_tierup_pending_fails_closed() {
    let m = parse(
        r#"
func () -> (i64) {
block 0 () {
  v0 = i64.const 7
  v1 = call 1 (v0)
  return v1
}
}
func (i64) -> (i64) {
block 0 (x: i64) {
  return x
}
}
"#,
    );
    let mut pump = CoopPump::new_with_tierup(
        compile_bytecode(&m).expect("compile"),
        0,
        &[],
        RunConfig::default(),
        TierUpConfig {
            root_fallback: None,
            root: ProgramEmit {
                eligible: Arc::from([false, true]),
                page_checked: false,
                parks: false,
                hot: Hotness::default(),
            },
            leaf: None,
            modules: None,
            linked: None,
        },
    )
    .expect("pump");
    assert!(matches!(pump.pump(), PumpStep::TierUp { func: 1, .. }));
    match pump.pump() {
        PumpStep::Done(out) => assert_eq!(out.exit, ContextExit::Trapped(Trap::Malformed)),
        _ => panic!("expected Done(Trapped(Malformed))"),
    }
}

/// Regression for the `Parallel for` nim-card hang (`#3191`): a spawned POSIX process
/// (`CapResult::SpawnProcess`, as opposed to a §14 detached child domain) whose root entry returns
/// while a background daemon thread is still parked (e.g. `std/parfor`'s worker pool) must tear
/// down immediately and fire `LifecycleHooks::on_domain_end` so the parent waiting on it wakes
/// instead of deadlocking forever.
#[test]
fn spawn_process_root_return_tears_down_daemon_thread() {
    use temen_kernel::{
        CapOutcome, DomainId, GuestMem, LifecycleHooks, WaitIndex, WaitKey, WaitableId, WakeReason,
    };
    use temen_runtime::{
        CapHandler, CapResult, Engine, ExecImageSource, ForkedTwin, NoopCapHandler,
        ReplaceImagePlan, SpawnProcessPlan,
    };

    // Child process: spawns a daemon thread that parks forever on futex.wait(0, 0, -1), then
    // returns 0 from its root entry without joining the daemon.
    let child_mod = parse(
        r#"
memory 16
func () -> (i64) {
block 0 () {
  varg = i64.const 0
  vsp = i64.const 4096
  vt = thread.spawn 1 varg vsp
  vr = i64.const 0
  return vr
}
}
func (i64, i64) -> (i64) {
block 0 (va: i64, vb: i64) {
  vaddr = i64.const 16384
  vexp = i32.const 0
  vto = i64.const -1
  vw = i32.atomic.wait vaddr vexp vto
  vr = i64.const 0
  return vr
}
}
"#,
    );
    let child_eng = compile_bytecode(&child_mod).expect("compile child");

    // Parent process: calls cap op 1 (spawns child) then op 2 (waits for child's on_domain_end).
    let parent_mod = parse(
        r#"
func () -> (i64) {
block 0 () {
  vh = i32.const 1
  v0 = call.cap 100 1 () -> (i64) vh ()
  v1 = call.cap 100 2 () -> (i64) vh ()
  return v1
}
}
"#,
    );

    struct ChildHooks {
        ended: Arc<AtomicBool>,
        waitable: WaitableId,
        waits: Arc<WaitIndex>,
    }
    impl LifecycleHooks for ChildHooks {
        fn on_domain_exit(&self, _domain: DomainId, _exit: &ContextExit) {
            self.ended.store(true, Ordering::Release);
            self.waits
                .notify_all(WaitKey::Object(self.waitable), WakeReason::Ready);
        }
    }

    struct SpawnWaitCap {
        child_eng: Engine,
        ended: Arc<AtomicBool>,
        waitable: WaitableId,
    }
    impl CapHandler for SpawnWaitCap {
        fn call(
            &self,
            _domain: DomainId,
            _ctx: temen_kernel::ContextId,
            _handle: i32,
            _type_id: u32,
            _op: u32,
            _args: &[i64],
            _mem: Option<&dyn GuestMem>,
        ) -> CapOutcome {
            CapOutcome::Ready(vec![0])
        }

        fn call_ex(
            &self,
            _domain: DomainId,
            _ctx: temen_kernel::ContextId,
            _handle: i32,
            _type_id: u32,
            op: u32,
            _args: &[i64],
            _mem: Option<&dyn GuestMem>,
        ) -> CapResult {
            match op {
                1 => {
                    let ended = Arc::clone(&self.ended);
                    let waitable = self.waitable;
                    CapResult::SpawnProcess(Box::new(SpawnProcessPlan {
                        child_pid: Some(2),
                        fork_factory: Box::new(move |_pid, _did, _ctl, waits: Arc<WaitIndex>| {
                            Some(ForkedTwin {
                                hooks: Arc::new(ChildHooks {
                                    ended,
                                    waitable,
                                    waits,
                                }),
                                caps: Arc::new(NoopCapHandler),
                                abandon: None,
                            })
                        }),
                        image: ReplaceImagePlan {
                            source: ExecImageSource::Compiled(self.child_eng.clone()),
                            args_blob: None,
                            keep_handles: None,
                            named_grants: None,
                            on_commit: Box::new(|_| {}),
                            on_rollback: None,
                        },
                    }))
                }
                2 => {
                    if self.ended.load(Ordering::Acquire) {
                        CapResult::Kernel(CapOutcome::Ready(vec![42]))
                    } else {
                        CapResult::Kernel(CapOutcome::Park {
                            key: WaitKey::Object(self.waitable),
                            deadline: None,
                            interruptible: true,
                        })
                    }
                }
                _ => CapResult::Kernel(CapOutcome::Ready(vec![0])),
            }
        }

        fn still_waiting(&self, key: WaitKey) -> bool {
            key == WaitKey::Object(self.waitable) && !self.ended.load(Ordering::Acquire)
        }
    }

    let ended = Arc::new(AtomicBool::new(false));
    let cap = Arc::new(SpawnWaitCap {
        child_eng,
        ended: Arc::clone(&ended),
        waitable: WaitableId(99_001),
    });
    let cfg = RunConfig {
        initial_grants: vec![InitialGrant {
            name: "proc".to_string(),
            kind: GrantKind::Host {
                type_id: 100,
                inner_handle: 1,
            },
        }],
        caps: cap,
        ..RunConfig::default()
    };
    let mut pump =
        CoopPump::new(compile_bytecode(&parent_mod).expect("compile"), 0, &[], cfg).expect("pump");
    match pump.run_clockless() {
        PumpStep::Done(out) => {
            assert_eq!(out.exit, ContextExit::Returned(vec![42]));
            assert!(ended.load(Ordering::Acquire));
        }
        other => panic!(
            "expected Done(Returned([42])), got {:?}",
            std::mem::discriminant(&other)
        ),
    }
}

/// Regression pin for interactive `bash -i` `^C` over `CoopPump::pump()`: when a parked child
/// (`cat` blocked on stdin) is killed via `DomainControl::kill()` while its parent (`bash`) is
/// parked on `waitpid`, `drain_coop_queues` finishes the child and the child's exit hook notifies
/// the parent's `chld_waitable`. A single `CoopPump::pump()` MUST re-drain and run the woken
/// parent instead of returning `PumpStep::Idle` prematurely while the parent's slot is ready.
#[test]
fn coop_pump_wakes_waiting_parent_when_parked_child_is_killed() {
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::Mutex;
    use temen_kernel::{
        CapOutcome, ContextExit, DomainControl, DomainId, GuestMem, LifecycleHooks, WaitIndex,
        WaitKey, WaitableId, WakeReason,
    };
    use temen_runtime::{
        CapHandler, CapResult, CoopPump, Engine, ExecImageSource, ForkedTwin, GrantKind,
        InitialGrant, PumpStep, ReplaceImagePlan, SpawnProcessPlan,
    };

    let child_mod = parse(
        r#"
func () -> (i64) {
block 0 () {
  vh = i32.const 1
  v0 = call.cap 100 3 () -> (i64) vh ()
  return v0
}
}
"#,
    );
    let child_eng = compile_bytecode(&child_mod).expect("compile child");

    let parent_mod = parse(
        r#"
func () -> (i64) {
block 0 () {
  vh = i32.const 1
  v0 = call.cap 100 1 () -> (i64) vh ()
  v1 = call.cap 100 2 () -> (i64) vh ()
  return v1
}
}
"#,
    );

    struct ChildHooks {
        ended: Arc<AtomicBool>,
        parent_waitable: WaitableId,
        waits: Arc<WaitIndex>,
    }
    impl LifecycleHooks for ChildHooks {
        fn on_domain_exit(&self, _domain: DomainId, _exit: &ContextExit) {
            self.ended.store(true, Ordering::Release);
            self.waits
                .notify_all(WaitKey::Object(self.parent_waitable), WakeReason::Ready);
        }
    }

    struct ParkChildCap {
        child_waitable: WaitableId,
    }
    impl CapHandler for ParkChildCap {
        fn call(
            &self,
            _domain: DomainId,
            _ctx: temen_kernel::ContextId,
            _handle: i32,
            _type_id: u32,
            _op: u32,
            _args: &[i64],
            _mem: Option<&dyn GuestMem>,
        ) -> CapOutcome {
            CapOutcome::Park {
                key: WaitKey::Object(self.child_waitable),
                deadline: None,
                interruptible: true,
            }
        }
        fn still_waiting(&self, _key: WaitKey) -> bool {
            true
        }
    }

    struct ParentCap {
        child_eng: Engine,
        ended: Arc<AtomicBool>,
        child_ctl: Arc<Mutex<Option<DomainControl>>>,
        parent_waitable: WaitableId,
        child_waitable: WaitableId,
    }
    impl CapHandler for ParentCap {
        fn call(
            &self,
            _domain: DomainId,
            _ctx: temen_kernel::ContextId,
            _handle: i32,
            _type_id: u32,
            _op: u32,
            _args: &[i64],
            _mem: Option<&dyn GuestMem>,
        ) -> CapOutcome {
            CapOutcome::Ready(vec![0])
        }
        fn call_ex(
            &self,
            _domain: DomainId,
            _ctx: temen_kernel::ContextId,
            _handle: i32,
            _type_id: u32,
            op: u32,
            _args: &[i64],
            _mem: Option<&dyn GuestMem>,
        ) -> CapResult {
            match op {
                1 => {
                    let ended = Arc::clone(&self.ended);
                    let child_ctl = Arc::clone(&self.child_ctl);
                    let parent_waitable = self.parent_waitable;
                    let child_waitable = self.child_waitable;
                    CapResult::SpawnProcess(Box::new(SpawnProcessPlan {
                        child_pid: Some(2),
                        fork_factory: Box::new(move |_pid, _did, ctl, waits: Arc<WaitIndex>| {
                            *child_ctl.lock().unwrap() = Some(ctl);
                            Some(ForkedTwin {
                                hooks: Arc::new(ChildHooks {
                                    ended,
                                    parent_waitable,
                                    waits,
                                }),
                                caps: Arc::new(ParkChildCap { child_waitable }),
                                abandon: None,
                            })
                        }),
                        image: ReplaceImagePlan {
                            source: ExecImageSource::Compiled(self.child_eng.clone()),
                            args_blob: None,
                            keep_handles: None,
                            named_grants: None,
                            on_commit: Box::new(|_| {}),
                            on_rollback: None,
                        },
                    }))
                }
                2 => {
                    if self.ended.load(Ordering::Acquire) {
                        CapResult::Kernel(CapOutcome::Ready(vec![130]))
                    } else {
                        CapResult::Kernel(CapOutcome::Park {
                            key: WaitKey::Object(self.parent_waitable),
                            deadline: None,
                            interruptible: true,
                        })
                    }
                }
                _ => CapResult::Kernel(CapOutcome::Ready(vec![0])),
            }
        }
        fn still_waiting(&self, key: WaitKey) -> bool {
            key == WaitKey::Object(self.parent_waitable) && !self.ended.load(Ordering::Acquire)
        }
    }

    let ended = Arc::new(AtomicBool::new(false));
    let child_ctl = Arc::new(Mutex::new(None));
    let cap = Arc::new(ParentCap {
        child_eng,
        ended: Arc::clone(&ended),
        child_ctl: Arc::clone(&child_ctl),
        parent_waitable: WaitableId(99_101),
        child_waitable: WaitableId(99_102),
    });
    let cfg = RunConfig {
        initial_grants: vec![InitialGrant {
            name: "proc".to_string(),
            kind: GrantKind::Host {
                type_id: 100,
                inner_handle: 1,
            },
        }],
        caps: cap,
        ..RunConfig::default()
    };
    let mut pump =
        CoopPump::new(compile_bytecode(&parent_mod).expect("compile"), 0, &[], cfg).expect("pump");

    // 1. Both parent (waitpid) and child (read) park -> Idle.
    assert!(matches!(
        pump.pump(),
        PumpStep::Idle {
            next_deadline_ns: None
        }
    ));

    // 2. Kill the parked child (like ^C / SIGINT -> kill_pid -> DomainControl::kill).
    child_ctl
        .lock()
        .unwrap()
        .as_ref()
        .expect("child_ctl captured")
        .kill();

    // 3. One single pump() MUST reap the killed child, wake the parent, and run parent to Done(130).
    match pump.pump() {
        PumpStep::Done(out) => {
            assert_eq!(out.exit, ContextExit::Returned(vec![130]));
            assert!(ended.load(Ordering::Acquire));
        }
        other => panic!(
            "expected Done(Returned([130])) on first pump after child kill, got {:?}",
            std::mem::discriminant(&other)
        ),
    }
}

fn test_parallel_platform() -> temen_runtime::ParallelPlatform {
    use std::sync::OnceLock;
    use std::time::Instant;
    fn clock_ns() -> u64 {
        static ORIGIN: OnceLock<Instant> = OnceLock::new();
        let origin = ORIGIN.get_or_init(Instant::now);
        origin.elapsed().as_nanos().min(u64::MAX as u128) as u64
    }
    temen_runtime::ParallelPlatform {
        spawn: |start, _window| {
            std::thread::Builder::new()
                .spawn(start)
                .map(|_| ())
                .map_err(|_| ())
        },
        now_ns: clock_ns,
    }
}

#[test]
fn parallel_run_inline_custom_platform_threads_and_workers() {
    let self_tid = temen_ir::CAP_SELF_TYPE_ID;
    let m = parse(&format!(
        r#"
memory 16
func () -> (i64) {{
block 0 () {{
  v0 = i64.const 10
  v1 = i64.const 20
  t1 = thread.spawn 1 v0 v1
  v2 = i64.const 30
  v3 = i64.const 40
  t2 = thread.spawn 1 v2 v3
  s1, r1 = thread.join t1
  s2, r2 = thread.join t2
  vh = i32.const 0
  vw = call.cap {self_tid} 15 () -> (i64) vh ()
  vsum1 = i64.add r1 r2
  vsum = i64.add vsum1 vw
  return vsum
}}
}}
func (i64, i64) -> (i64) {{
block 0 (va: i64, vb: i64) {{
  vc = i64.add va vb
  return vc
}}
}}
"#
    ));
    let cfg = RunConfig {
        parallel_platform: Some(test_parallel_platform()),
        workers: Some(7),
        ..RunConfig::default()
    };
    let mut run =
        temen_runtime::ParallelRun::new(compile_bytecode(&m).expect("compile"), 0, &[], cfg, false)
            .expect("ParallelRun");
    match run.step() {
        temen_runtime::ParallelStep::Done(out) => {
            assert_eq!(out.exit, ContextExit::Returned(vec![107]));
        }
        _ => panic!("expected Done"),
    }
}

#[test]
fn parallel_run_pump_cap_park_stdin_and_idle() {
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
  vbuf = i64.const 20000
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
    let pb = temen_runtime::StdPowerbox::new(Vec::new());
    pb.set_stdin_blocking(true);
    let hub = temen_runtime::DeclaredCapHub::new();
    let door = Arc::new(temen_runtime::RunDoor::new());
    let mut router = temen_runtime::CapRouter::new();
    router.route_handle(temen_ir::cap_id::GUEST_IMPL_BASE, 100, hub.handler("ask"));
    router.route_type(
        temen_ir::cap_id::STREAM,
        Arc::clone(&pb) as Arc<dyn temen_runtime::CapHandler>,
    );
    let cfg = RunConfig {
        caps: Arc::new(router),
        initial_grants: vec![
            InitialGrant {
                name: "ask".to_string(),
                kind: GrantKind::Host {
                    type_id: temen_ir::cap_id::GUEST_IMPL_BASE,
                    inner_handle: 100,
                },
            },
            InitialGrant {
                name: "stdin".to_string(),
                kind: GrantKind::Host {
                    type_id: temen_ir::cap_id::STREAM,
                    inner_handle: temen_runtime::STD_HANDLE_STDIN,
                },
            },
        ],
        declared_caps: Some(Arc::clone(&hub)),
        parallel_platform: Some(test_parallel_platform()),
        run_door: Some(Arc::clone(&door)),
        ..RunConfig::default()
    };
    let mut run =
        temen_runtime::ParallelRun::new(compile_bytecode(&m).expect("compile"), 0, &[], cfg, true)
            .expect("ParallelRun");

    let mut answered = false;
    let mut fed = false;
    let out = loop {
        match run.step() {
            temen_runtime::ParallelStep::CapPark { id } => {
                let req = hub.get(id).expect("pending req");
                assert_eq!(req.name, "ask");
                assert_eq!(req.args, vec![100]);
                assert!(hub.provide_cap(id, 500, Some(run.waits())));
                answered = true;
            }
            temen_runtime::ParallelStep::Idle => {
                assert!(answered, "should answer cap before idling on stdin");
                if !fed {
                    pb.provide_stdin(b"A", Some(run.waits()));
                    pb.end_stdin(Some(run.waits()));
                    // `door.wake()` uses non-blocking `try_lock` (wasm32 main-thread safe) and can
                    // briefly return `false` if the woken guest is already inside `set_finished` (#3311).
                    let woke = (0..10_000).any(|_| {
                        if door.wake() {
                            true
                        } else {
                            std::thread::yield_now();
                            false
                        }
                    });
                    assert!(woke, "door.wake() remained contended after 10_000 yields");
                    fed = true;
                }
                run.wait();
            }
            temen_runtime::ParallelStep::Paused => {}
            temen_runtime::ParallelStep::Done(out) => break out,
        }
    };
    assert!(answered && fed);
    // 500 (cap) + 1 (stdin bytes read) + 65 ('A') = 566
    assert_eq!(out.exit, ContextExit::Returned(vec![566]));
}

#[test]
fn parallel_run_door_stop_terminates_emitted_call() {
    let m = parse(
        r#"
memory 16
func () -> (i64) {
block 0 () {
  v0 = i64.const 1
  vr = call 1(v0)
  return vr
}
}
func (i64) -> (i64) {
block 0 (vx: i64) {
  return vx
}
}
"#,
    );
    let door = Arc::new(temen_runtime::RunDoor::new());
    let started = Arc::new(AtomicBool::new(false));
    let started_cb = Arc::clone(&started);
    let tier = temen_runtime::ParallelTier {
        config: TierUpConfig {
            root_fallback: None,
            root: ProgramEmit {
                eligible: Arc::from([false, true]),
                page_checked: false,
                parks: false,
                hot: Hotness {
                    per_call: 0,
                    window: 0,
                },
            },
            leaf: None,
            modules: None,
            linked: None,
        },
        spill_words: 0,
        run: Arc::new(move |call| {
            started_cb.store(true, Ordering::Release);
            while call.end.load(Ordering::Acquire) == 0 {
                std::thread::yield_now();
            }
            Err(temen_kernel::Trap::OutOfFuel)
        }),
    };
    let door_bg = Arc::clone(&door);
    let started_bg = Arc::clone(&started);
    let stopper = std::thread::spawn(move || {
        while !started_bg.load(Ordering::Acquire) {
            std::thread::yield_now();
        }
        while !door_bg.stop() {
            std::thread::yield_now();
        }
    });
    let cfg = RunConfig {
        external_region: Some(flat_region(1 << 16)),
        parallel_platform: Some(test_parallel_platform()),
        parallel_tier: Some(tier),
        run_door: Some(Arc::clone(&door)),
        ..RunConfig::default()
    };
    let mut run =
        temen_runtime::ParallelRun::new(compile_bytecode(&m).expect("compile"), 0, &[], cfg, false)
            .expect("ParallelRun");
    match run.step() {
        temen_runtime::ParallelStep::Done(out) => {
            assert_eq!(
                out.exit,
                ContextExit::Trapped(temen_kernel::Trap::OutOfFuel)
            );
        }
        _ => panic!("expected Done(OutOfFuel)"),
    }
    stopper.join().unwrap();
}

#[test]
fn parallel_run_tierup_region_bounce_and_fault_addr() {
    let m = parse(
        r#"
memory 16
func () -> (i64) {
block 0 () {
  v0 = i64.const 10
  vr = call 1(v0)
  return vr
}
}
func (i64) -> (i64) {
block 0 (vx: i64) {
  vr = call 2(vx)
  return vr
}
}
func (i64) -> (i64) {
block 0 (vx: i64) {
  vk = i64.const 32
  vs = i64.add vx vk
  return vs
}
}
"#,
    );
    let tier = temen_runtime::ParallelTier {
        config: TierUpConfig {
            root_fallback: None,
            root: ProgramEmit {
                eligible: Arc::from([false, true, false]),
                page_checked: false,
                parks: false,
                hot: Hotness {
                    per_call: 0,
                    window: 0,
                },
            },
            leaf: None,
            modules: None,
            linked: None,
        },
        spill_words: 16,
        run: Arc::new(|call| {
            assert!(call.spill().is_some());
            match call.target {
                temen_runtime::EmittedTarget::Region { module: 0, func: 1 } => {
                    let mut io = [0i64; 8];
                    io[0] = call.argv[0];
                    let n = call.bounce(2, &mut io, 0)?;
                    assert_eq!(n, 1);
                    call.results = vec![io[0] + 5];
                    call.work = 10;
                    Ok(())
                }
                _ => Err(temen_kernel::Trap::Malformed),
            }
        }),
    };
    let cfg = RunConfig {
        external_region: Some(flat_region(1 << 16)),
        parallel_platform: Some(test_parallel_platform()),
        parallel_tier: Some(tier),
        ..RunConfig::default()
    };
    let mut run =
        temen_runtime::ParallelRun::new(compile_bytecode(&m).expect("compile"), 0, &[], cfg, false)
            .expect("ParallelRun");
    match run.step() {
        temen_runtime::ParallelStep::Done(out) => {
            // 10 + 32 (bounced f2) + 5 (emitted f1) = 47
            assert_eq!(out.exit, ContextExit::Returned(vec![47]));
        }
        _ => panic!("expected Done"),
    }
}

#[test]
fn parallel_run_root_return_stops_emitted_spinner_thread() {
    let m = parse(
        r#"
memory 16
func () -> (i64) {
block 0 () {
  v0 = i64.const 0
  t1 = thread.spawn 1 v0 v0
  vaddr = i64.const 20000
  br 1(vaddr)
}
block 1 (p: i64) {
  vflag = i32.load p
  vzero = i32.const 0
  vready = i32.ne vflag vzero
  br_if vready 3() 2(p)
}
block 2 (p2: i64) {
  vexp = i32.const 0
  vto = i64.const -1
  vst = i32.atomic.wait p2 vexp vto
  br 1(p2)
}
block 3 () {
  v42 = i64.const 42
  return v42
}
}
func (i64, i64) -> (i64) {
block 0 (vsp: i64, vx: i64) {
  vr = call 2(vx)
  return vr
}
}
func (i64) -> (i64) {
block 0 (vx: i64) {
  return vx
}
}
func () -> () {
block 0 () {
  vaddr = i64.const 20000
  vone = i32.const 1
  i32.store vaddr vone
  vn = atomic.notify vaddr vone
  return
}
}
"#,
    );
    let entered = Arc::new(AtomicBool::new(false));
    let entered_cb = Arc::clone(&entered);
    let tier = temen_runtime::ParallelTier {
        config: TierUpConfig {
            root_fallback: None,
            root: ProgramEmit {
                eligible: Arc::from([false, false, true, false]),
                page_checked: false,
                parks: false,
                hot: Hotness {
                    per_call: 0,
                    window: 0,
                },
            },
            leaf: None,
            modules: None,
            linked: None,
        },
        spill_words: 0,
        run: Arc::new(move |call| {
            entered_cb.store(true, Ordering::Release);
            let mut io = [0i64; 4];
            let _ = call.bounce(3, &mut io, 0)?;
            while call.end.load(Ordering::Acquire) == 0 {
                std::thread::yield_now();
            }
            Err(temen_kernel::Trap::OutOfFuel)
        }),
    };
    let cfg = RunConfig {
        external_region: Some(flat_region(1 << 16)),
        parallel_platform: Some(test_parallel_platform()),
        parallel_tier: Some(tier),
        ..RunConfig::default()
    };
    let mut run =
        temen_runtime::ParallelRun::new(compile_bytecode(&m).expect("compile"), 0, &[], cfg, false)
            .expect("ParallelRun");
    match run.step() {
        temen_runtime::ParallelStep::Done(out) => {
            assert_eq!(out.exit, ContextExit::Returned(vec![42]));
            assert!(
                entered.load(Ordering::Acquire),
                "spinner thread must have entered emitted tier"
            );
        }
        _ => panic!("expected Done"),
    }
}

/// Regression for `#2591`: a page-checked Executor 2 `EmittedCall` whose bounce maps pages past
/// entry coverage must refresh both its page-state table and its reported coverage (`call.mapped`
/// and `call.mapped_now()`).
#[test]
fn parallel_run_paged_bounce_updates_pagestate_coverage() {
    let m = parse(
        r#"
memory 16
data 32768 "addrspace"
func () -> (i64) {
block 0 () {
  vr = call 1 ()
  return vr
}
}
func () -> (i64) {
block 0 () {
  vr = call 2 ()
  return vr
}
}
func () -> (i64) {
block 0 () {
  vh0 = i32.const 0
  vp = i64.const 32768
  vl = i64.const 9
  vas = call.cap 4294967295 2 (i64, i64) -> (i32) vh0 (vp, vl)
  voff = i64.const 65536
  vlen = i64.const 65536
  vrw = i32.const 3
  vrc = call.cap 3 0 (i64, i64, i32) -> (i64) vas (voff, vlen, vrw)
  return vrc
}
}
"#,
    );
    let tier = temen_runtime::ParallelTier {
        config: TierUpConfig {
            root_fallback: None,
            root: ProgramEmit {
                eligible: Arc::from([false, true, false]),
                page_checked: true,
                parks: false,
                hot: Hotness {
                    per_call: 0,
                    window: 0,
                },
            },
            leaf: None,
            modules: None,
            linked: None,
        },
        spill_words: 0,
        run: Arc::new(|call| {
            let before_mapped = call.mapped;
            let before_now = call.mapped_now();
            assert_eq!(before_mapped, before_now);
            let (_, before_ps_len) = call.pagestate().expect("paged call has pagestate table");
            assert!(before_mapped <= 65536);

            let mut io = [0i64; 4];
            let n = call.bounce(2, &mut io, 0)?;
            assert_eq!(n, 1);
            assert_eq!(io[0], 0, "vm_map must succeed");

            let after_mapped = call.mapped;
            let after_now = call.mapped_now();
            let (_, after_ps_len) = call.pagestate().expect("paged call has pagestate table");
            assert_eq!(after_mapped, after_now);
            assert!(
                after_now >= 131_072,
                "post-bounce coverage must include the newly mapped page (before={before_now}, after={after_now})"
            );
            assert!(
                after_ps_len > before_ps_len,
                "page-state table must grow after vm_map bounce (before={before_ps_len}, after={after_ps_len})"
            );
            call.results = vec![after_now as i64];
            Ok(())
        }),
    };
    let cfg = RunConfig {
        external_region: Some(flat_region(1 << 18)),
        reserved_size_log2: Some(18),
        initial_grants: vec![temen_runtime::InitialGrant {
            name: "addrspace".to_string(),
            kind: temen_runtime::GrantKind::AddressSpace {
                base: 0,
                size: 1 << 18,
            },
        }],
        parallel_platform: Some(test_parallel_platform()),
        parallel_tier: Some(tier),
        ..RunConfig::default()
    };
    let mut run =
        temen_runtime::ParallelRun::new(compile_bytecode(&m).expect("compile"), 0, &[], cfg, false)
            .expect("ParallelRun");
    match run.step() {
        temen_runtime::ParallelStep::Done(out) => match out.exit {
            ContextExit::Returned(vals) => {
                assert_eq!(vals.len(), 1);
                assert!(vals[0] >= 131_072, "unexpected coverage: {:?}", vals);
            }
            other => panic!("expected Returned, got {other:?}"),
        },
        _ => panic!("expected Done"),
    }
}

/// Regression for `#2589`: `TierUpConfig::root_fallback` must NOT be invoked when `leaf` accepts
/// the root, and MUST be invoked once (and populate root region tier-up) when `leaf` declines.
#[test]
fn parallel_run_root_fallback_skipped_when_leaf_accepts_and_runs_when_declined() {
    let m = parse(
        r#"
memory 16
func () -> (i64) {
block 0 () {
  v0 = call 1 ()
  return v0
}
}
func () -> (i64) {
block 0 () {
  v1 = i64.const 99
  return v1
}
}
"#,
    );
    // Case 1: leaf accepts root -> root_fallback must never run.
    let fallback_calls = Arc::new(AtomicUsize::new(0));
    let fb1 = Arc::clone(&fallback_calls);
    let leaf_hits = Arc::new(AtomicUsize::new(0));
    let lh1 = Arc::clone(&leaf_hits);
    let tier_leaf = temen_runtime::ParallelTier {
        config: TierUpConfig {
            root: ProgramEmit::default(),
            root_fallback: Some(Arc::new(move |_| {
                fb1.fetch_add(1, Ordering::Relaxed);
                None
            })),
            leaf: Some(Arc::new(|_| true)),
            modules: None,
            linked: None,
        },
        spill_words: 0,
        run: Arc::new(move |call| {
            lh1.fetch_add(1, Ordering::Relaxed);
            call.results = vec![99];
            Ok(())
        }),
    };
    let cfg1 = RunConfig {
        external_region: Some(flat_region(1 << 16)),
        parallel_platform: Some(test_parallel_platform()),
        parallel_tier: Some(tier_leaf),
        ..RunConfig::default()
    };
    let mut run1 = temen_runtime::ParallelRun::new(
        compile_bytecode(&m).expect("compile"),
        0,
        &[],
        cfg1,
        false,
    )
    .expect("ParallelRun");
    match run1.step() {
        temen_runtime::ParallelStep::Done(out) => {
            assert_eq!(out.exit, ContextExit::Returned(vec![99]));
        }
        _ => panic!("expected Done"),
    }
    assert_eq!(leaf_hits.load(Ordering::Relaxed), 1);
    assert_eq!(
        fallback_calls.load(Ordering::Relaxed),
        0,
        "root_fallback must not run when leaf accepts root"
    );

    // Case 2: leaf declines root -> root_fallback runs once and its ProgramEmit tiers up func 1.
    let fallback_calls2 = Arc::new(AtomicUsize::new(0));
    let fb2 = Arc::clone(&fallback_calls2);
    let region_hits = Arc::new(AtomicUsize::new(0));
    let rh2 = Arc::clone(&region_hits);
    let tier_regions = temen_runtime::ParallelTier {
        config: TierUpConfig {
            root: ProgramEmit::default(),
            root_fallback: Some(Arc::new(move |_| {
                fb2.fetch_add(1, Ordering::Relaxed);
                Some(ProgramEmit {
                    eligible: Arc::from([false, true]),
                    page_checked: false,
                    parks: false,
                    hot: Hotness {
                        per_call: 0,
                        window: 0,
                    },
                })
            })),
            leaf: Some(Arc::new(|_| false)),
            modules: None,
            linked: None,
        },
        spill_words: 0,
        run: Arc::new(move |call| {
            rh2.fetch_add(1, Ordering::Relaxed);
            assert!(matches!(
                call.target,
                temen_runtime::EmittedTarget::Region { module: 0, func: 1 }
            ));
            call.results = vec![99];
            Ok(())
        }),
    };
    let cfg2 = RunConfig {
        external_region: Some(flat_region(1 << 16)),
        parallel_platform: Some(test_parallel_platform()),
        parallel_tier: Some(tier_regions),
        ..RunConfig::default()
    };
    let mut run2 = temen_runtime::ParallelRun::new(
        compile_bytecode(&m).expect("compile"),
        0,
        &[],
        cfg2,
        false,
    )
    .expect("ParallelRun");
    match run2.step() {
        temen_runtime::ParallelStep::Done(out) => {
            assert_eq!(out.exit, ContextExit::Returned(vec![99]));
        }
        _ => panic!("expected Done"),
    }
    assert_eq!(fallback_calls2.load(Ordering::Relaxed), 1);
    assert_eq!(region_hits.load(Ordering::Relaxed), 1);
}

#[test]
fn bounce_slots_reports_exact_param_and_result_counts() {
    // f0 calls f1 (eligible, 1->1), f2 (0->0), f3 (3->2), verifying both CoopPump::bounce_slots
    // and EmittedCall::bounce_slots report exact (in_slots, out_slots) (#2688).
    let m = parse(
        r#"
memory 16
func () -> (i64) {
block 0 () {
  v0 = i64.const 7
  v1 = call 1 (v0)
  return v1
}
}
func (i64) -> (i64) {
block 0 (vx: i64) {
  call 2 ()
  va, vb = call 3 (vx, vx, vx)
  vr = i64.add va vb
  return vr
}
}
func () -> () {
block 0 () {
  return
}
}
func (i64, i64, i64) -> (i64, i64) {
block 0 (a: i64, b: i64, c: i64) {
  s = i64.add a b
  return s, c
}
}
"#,
    );

    // 1. CoopPump::bounce_slots
    let eng = compile_bytecode(&m).expect("compile");
    let tierup = TierUpConfig {
        root_fallback: None,
        root: ProgramEmit {
            eligible: Arc::from([false, true, false, false]),
            page_checked: false,
            parks: false,
            hot: Hotness::default(),
        },
        leaf: None,
        modules: None,
        linked: None,
    };
    let mut pump = CoopPump::new_with_tierup(
        eng,
        0,
        &[],
        RunConfig {
            external_region: Some(flat_region(1 << 16)),
            ..RunConfig::default()
        },
        tierup,
    )
    .expect("pump");
    assert_eq!(pump.bounce_slots(1), None, "no pending tier-up yet");
    let mut checked_coop = false;
    loop {
        match pump.pump() {
            PumpStep::TierUp { func, argv, .. } => {
                assert_eq!(func, 1);
                assert_eq!(pump.bounce_slots(0), Some((0, 1)));
                assert_eq!(pump.bounce_slots(1), Some((1, 1)));
                assert_eq!(pump.bounce_slots(2), Some((0, 0)));
                assert_eq!(pump.bounce_slots(3), Some((3, 2)));
                let mut io = [argv[0], argv[0], argv[0], 0];
                let n = pump.bounce(3, &mut io, None).expect("bounce f3");
                assert_eq!(n, Some(2));
                pump.deliver_tierup(&[io[0] + io[1]]);
                checked_coop = true;
            }
            PumpStep::Done(out) => {
                assert_eq!(out.exit, ContextExit::Returned(vec![21]));
                break;
            }
            other => panic!("unexpected step: {:?}", std::mem::discriminant(&other)),
        }
    }
    assert!(checked_coop);

    // 2. EmittedCall::bounce_slots on ParallelRun
    let checked_par = Arc::new(AtomicBool::new(false));
    let cp = Arc::clone(&checked_par);
    let tier = temen_runtime::ParallelTier {
        config: TierUpConfig {
            root: ProgramEmit {
                eligible: Arc::from([false, true, false, false]),
                page_checked: false,
                parks: false,
                hot: Hotness::default(),
            },
            root_fallback: None,
            leaf: None,
            modules: None,
            linked: None,
        },
        spill_words: 0,
        run: Arc::new(move |call| {
            assert_eq!(call.bounce_slots(2), Some((0, 0)));
            assert_eq!(call.bounce_slots(3), Some((3, 2)));
            let mut io = [call.argv[0], call.argv[0], call.argv[0]];
            let n = call.bounce(3, &mut io, 0)?;
            assert_eq!(n, 2);
            call.results = vec![io[0] + io[1]];
            cp.store(true, Ordering::Relaxed);
            Ok(())
        }),
    };
    let mut par = temen_runtime::ParallelRun::new(
        compile_bytecode(&m).expect("compile"),
        0,
        &[],
        RunConfig {
            external_region: Some(flat_region(1 << 16)),
            parallel_platform: Some(test_parallel_platform()),
            parallel_tier: Some(tier),
            ..RunConfig::default()
        },
        false,
    )
    .expect("ParallelRun");
    match par.step() {
        temen_runtime::ParallelStep::Done(out) => {
            assert_eq!(out.exit, ContextExit::Returned(vec![21]));
        }
        _ => panic!("expected Done"),
    }
    assert!(checked_par.load(Ordering::Relaxed));
}

#[test]
fn parallel_tierup_detached_child_threads_allocate_distinct_context_slots() {
    use std::collections::HashMap;
    use std::sync::{Barrier, Mutex, OnceLock};

    // Mock `Region::Foreign` backing store so the test exercises real `foreign_id() == Some(id)`
    // context-slot allocation on native without requiring wasm32+atomics.
    static BACKINGS: OnceLock<Mutex<HashMap<u32, Arc<temen_mem::Region>>>> = OnceLock::new();
    static NEXT_ID: AtomicUsize = AtomicUsize::new(1);

    fn table() -> &'static Mutex<HashMap<u32, Arc<temen_mem::Region>>> {
        BACKINGS.get_or_init(|| Mutex::new(HashMap::new()))
    }
    fn with_reg<R>(id: u32, f: impl FnOnce(&temen_mem::Region) -> R) -> R {
        let reg = Arc::clone(table().lock().unwrap().get(&id).expect("foreign id"));
        f(&reg)
    }
    unsafe extern "C" fn f_read(id: u32, off: u64, dst: *mut u8, len: usize) {
        let out = unsafe { std::slice::from_raw_parts_mut(dst, len) };
        with_reg(id, |r| r.read_into(off, out));
    }
    unsafe extern "C" fn f_write(id: u32, off: u64, src: *const u8, len: usize) {
        let data = unsafe { std::slice::from_raw_parts(src, len) };
        with_reg(id, |r| r.write_from(off, data));
    }
    extern "C" fn f_load(id: u32, off: u64, width: u32) -> u64 {
        with_reg(id, |r| r.read_word(off, width))
    }
    extern "C" fn f_store(id: u32, off: u64, width: u32, val: u64) {
        with_reg(id, |r| r.write_word(off, width, val));
    }
    extern "C" fn f_fill(id: u32, off: u64, len: u64, b: u8) {
        with_reg(id, |r| r.fill(off, len, b));
    }
    extern "C" fn f_copy_within(id: u32, dst: u64, src: u64, len: u64) {
        with_reg(id, |r| r.copy_within(dst, src, len));
    }
    extern "C" fn f_atomic(id: u32, kind: u32, off: u64, width: u32, a: u64, b: u64) -> u64 {
        with_reg(id, |r| match kind {
            temen_mem::FOREIGN_ATOMIC_LOAD => r.atomic_load(off, width),
            temen_mem::FOREIGN_ATOMIC_STORE => {
                r.atomic_store(off, width, a);
                0
            }
            temen_mem::FOREIGN_ATOMIC_CMPXCHG => r.atomic_cmpxchg(off, width, a, b),
            2 => r.atomic_rmw(off, width, temen_mem::RmwOp::Add, a),
            3 => r.atomic_rmw(off, width, temen_mem::RmwOp::Sub, a),
            4 => r.atomic_rmw(off, width, temen_mem::RmwOp::And, a),
            5 => r.atomic_rmw(off, width, temen_mem::RmwOp::Or, a),
            6 => r.atomic_rmw(off, width, temen_mem::RmwOp::Xor, a),
            7 => r.atomic_rmw(off, width, temen_mem::RmwOp::Xchg, a),
            _ => panic!("unexpected atomic kind {kind}"),
        })
    }
    extern "C" fn f_grow(_id: u32, _len: u64) -> u32 {
        0
    }
    extern "C" fn f_release(id: u32, _dirty_len: u64) {
        table().lock().unwrap().remove(&id);
    }

    fn mint_foreign(size_log2: u8) -> Option<Arc<temen_mem::Region>> {
        let len = 1u64 << size_log2;
        let id = NEXT_ID.fetch_add(1, Ordering::Relaxed) as u32;
        let backing = flat_region(len);
        table().lock().unwrap().insert(id, backing);
        let ops = temen_mem::ForeignOps {
            read: f_read,
            write: f_write,
            load: f_load,
            store: f_store,
            fill: f_fill,
            copy_within: f_copy_within,
            atomic: f_atomic,
            grow: f_grow,
            release: f_release,
        };
        Some(Arc::new(temen_mem::Region::foreign(id, len, ops)))
    }

    // Detached child spawns 3 concurrent threads (t1, t2, t3), joins them, then spawns a 4th (t4)
    // to verify slot reuse after release.
    let child = parse(
        r#"
memory 16
func (i64) -> (i64) {
block 0 (varg: i64) {
  vz = i64.const 0
  v1 = i64.const 10
  v2 = i64.const 20
  v3 = i64.const 30
  t1 = thread.spawn 1 vz v1
  t2 = thread.spawn 1 vz v2
  t3 = thread.spawn 1 vz v3
  _s1, r1 = thread.join t1
  _s2, r2 = thread.join t2
  _s3, r3 = thread.join t3
  v4 = i64.const 40
  t4 = thread.spawn 2 vz v4
  _s4, r4 = thread.join t4
  a = i64.add r1 r2
  b = i64.add r3 r4
  c = i64.add a b
  return c
}
}
func (i64, i64) -> (i64) {
block 0 (vsp: i64, vx: i64) {
  vk = i64.const 1
  vr = i64.add vx vk
  return vr
}
}
func (i64, i64) -> (i64) {
block 0 (vsp: i64, vx: i64) {
  vk = i64.const 2
  vr = i64.add vx vk
  return vr
}
}
"#,
    );
    let child_eng = compile_bytecode(&child).expect("compile child");
    let root = parse(
        r#"
memory 17
data ro 40960 "instantiator"
data ro 40976 "budget"
data ro 40984 "worker"
func () -> (i64) {
block 0 () {
  vip = i64.const 40960
  vil = i64.const 12
  vinst = self.resolve vip vil
  vbp = i64.const 40976
  vbl = i64.const 6
  vb = self.resolve vbp vbl
  vwp = i64.const 40984
  vwl = i64.const 6
  vw = self.resolve vwp vwl
  vrec = i64.const 49152
  vw0 = i64.const -4294967296
  i64.store vrec vw0
  i32.store vrec vw offset=8
  i32.store vrec vb offset=12
  vw6 = i64.const 4294967295
  i64.store vrec vw6 offset=48
  vh = call.cap 6 0 (i64) -> (i32) vinst (vrec)
  _st, vj = call.cap 6 1 (i32) -> (i64, i64) vinst (vh)
  return vj
}
}
"#,
    );

    // Case 1: child_window_contexts = 4 (slot 0 for child root, slots 1..4 for 3 concurrent threads).
    let barrier = Arc::new(Barrier::new(3));
    let wave1_slots = Arc::new(Mutex::new(Vec::<u32>::new()));
    let wave2_slots = Arc::new(Mutex::new(Vec::<u32>::new()));
    let b_cb = Arc::clone(&barrier);
    let w1 = Arc::clone(&wave1_slots);
    let w2 = Arc::clone(&wave2_slots);

    let tier = temen_runtime::ParallelTier {
        config: TierUpConfig {
            root: ProgramEmit::default(),
            root_fallback: None,
            leaf: None,
            modules: Some(Arc::new(|_| {
                // Child f0 stays interpreted (spawns threads), child f1 and f2 are eligible!
                Some(ProgramEmit {
                    eligible: Arc::from([false, true, true]),
                    page_checked: false,
                    parks: false,
                    hot: Hotness {
                        per_call: 0,
                        window: 0,
                    },
                })
            })),
            linked: None,
        },
        spill_words: 0,
        run: Arc::new(move |call| {
            assert!(
                call.memory.is_some(),
                "child thread must observe foreign memory id"
            );
            match &call.target {
                temen_runtime::EmittedTarget::Region { module: 1, func: 1 } => {
                    assert!(
                        (1..4).contains(&call.context_slot),
                        "expected slot in 1..4, got {}",
                        call.context_slot
                    );
                    w1.lock().unwrap().push(call.context_slot);
                    // Synchronize all 3 threads while alive so all 3 must hold distinct slots!
                    b_cb.wait();
                    call.results = vec![call.argv[1] + 1];
                    Ok(())
                }
                temen_runtime::EmittedTarget::Region { module: 1, func: 2 } => {
                    assert!(
                        (1..4).contains(&call.context_slot),
                        "reused slot must be in 1..4, got {}",
                        call.context_slot
                    );
                    w2.lock().unwrap().push(call.context_slot);
                    call.results = vec![call.argv[1] + 2];
                    Ok(())
                }
                other => panic!(
                    "unexpected emitted target: {:?}",
                    std::mem::discriminant(other)
                ),
            }
        }),
    };

    let cfg = RunConfig {
        external_region: Some(flat_region(1 << 17)),
        child_window: Some(Arc::new(mint_foreign)),
        child_window_contexts: 4,
        parallel_platform: Some(test_parallel_platform()),
        parallel_tier: Some(tier),
        initial_grants: vec![
            InitialGrant {
                name: "instantiator".into(),
                kind: GrantKind::Instantiator,
            },
            InitialGrant {
                name: "budget".into(),
                kind: GrantKind::Budget(temen_kernel::BudgetId::ROOT),
            },
            InitialGrant {
                name: "worker".into(),
                kind: GrantKind::Module(child_eng.clone()),
            },
        ],
        ..RunConfig::default()
    };
    let mut par = temen_runtime::ParallelRun::new(
        compile_bytecode(&root).expect("compile"),
        0,
        &[],
        cfg,
        false,
    )
    .expect("ParallelRun");
    match par.step() {
        temen_runtime::ParallelStep::Done(out) => {
            // (10+1) + (20+1) + (30+1) + (40+2) = 105
            assert_eq!(out.exit, ContextExit::Returned(vec![105]));
        }
        _ => panic!("expected Done"),
    }
    let mut s1 = wave1_slots.lock().unwrap().clone();
    s1.sort();
    assert_eq!(
        s1,
        vec![1, 2, 3],
        "all 3 concurrent child threads must claim distinct slots 1, 2, 3"
    );
    let s2 = wave2_slots.lock().unwrap().clone();
    assert_eq!(
        s2.len(),
        1,
        "4th thread after join must reuse a released slot"
    );
    assert!((1..4).contains(&s2[0]));

    // Case 2: slot exhaustion (child_window_contexts = 2 -> only slot 1 exists for child threads;
    // any concurrent overflow thread cleanly falls back to interpreter without trapping).
    let seen_exhaust = Arc::new(Mutex::new(Vec::<u32>::new()));
    let se = Arc::clone(&seen_exhaust);
    let tier2 = temen_runtime::ParallelTier {
        config: TierUpConfig {
            root: ProgramEmit::default(),
            root_fallback: None,
            leaf: None,
            modules: Some(Arc::new(|_| {
                Some(ProgramEmit {
                    eligible: Arc::from([false, true, true]),
                    page_checked: false,
                    parks: false,
                    hot: Hotness {
                        per_call: 0,
                        window: 0,
                    },
                })
            })),
            linked: None,
        },
        spill_words: 0,
        run: Arc::new(move |call| {
            assert_eq!(call.context_slot, 1, "only slot 1 exists when contexts=2");
            se.lock().unwrap().push(call.context_slot);
            let delta = match call.target {
                temen_runtime::EmittedTarget::Region { func: 1, .. } => 1,
                _ => 2,
            };
            call.results = vec![call.argv[1] + delta];
            Ok(())
        }),
    };
    let cfg2 = RunConfig {
        external_region: Some(flat_region(1 << 17)),
        child_window: Some(Arc::new(mint_foreign)),
        child_window_contexts: 2,
        parallel_platform: Some(test_parallel_platform()),
        parallel_tier: Some(tier2),
        initial_grants: vec![
            InitialGrant {
                name: "instantiator".into(),
                kind: GrantKind::Instantiator,
            },
            InitialGrant {
                name: "budget".into(),
                kind: GrantKind::Budget(temen_kernel::BudgetId::ROOT),
            },
            InitialGrant {
                name: "worker".into(),
                kind: GrantKind::Module(child_eng),
            },
        ],
        ..RunConfig::default()
    };
    let mut par2 = temen_runtime::ParallelRun::new(
        compile_bytecode(&root).expect("compile"),
        0,
        &[],
        cfg2,
        false,
    )
    .expect("ParallelRun");
    match par2.step() {
        temen_runtime::ParallelStep::Done(out) => {
            assert_eq!(
                out.exit,
                ContextExit::Returned(vec![105]),
                "overflow threads must fall back to interpreter with exact parity"
            );
        }
        _ => panic!("expected Done"),
    }
    assert!(
        !seen_exhaust.lock().unwrap().is_empty(),
        "at least one thread must run emitted on slot 1"
    );
}

/// #3017 — synchronous built-in caps (`BUDGET` ops 0..=3, `CLOCK`, `EXIT`, `CODE`/`MODULE`) answer
/// in dispatch and never park. Verify both inline `call.cap` and bound-import forms are accepted by
/// `offer_leaf` with `parks = false` on both `CoopPump` and `ParallelRun`, and match the bytecode
/// interpreter oracle identically (Invariant #9).
#[test]
fn leaf_rule_admits_sync_builtins_and_matches_oracle() {
    // 1. Inline `call.cap` on `BUDGET` (op 1 = read fuel), `CLOCK` (op 0 = now_ns), and `CODE`
    //    (op 0 = func_count).
    let inline_src = r#"
memory 16
func (i64, i64, i64) -> (i64) {
block 0 (vb: i64, vc: i64, vm: i64) {
  vbh = i32.wrap_i64 vb
  vch = i32.wrap_i64 vc
  vmh = i32.wrap_i64 vm
  vfield = i64.const 0
  vfuel = call.cap 10 1 (i64) -> (i64) vbh (vfield)
  vnow = call.cap 2 0 () -> (i64) vch ()
  vnf = call.cap 8 0 () -> (i64) vmh ()
  va = i64.gt_s vfuel vfield
  vok1 = i64.extend_i32_u va
  vb2 = i64.ge_s vnow vfield
  vok2 = i64.extend_i32_u vb2
  vsum = i64.add vok1 vok2
  vres = i64.add vsum vnf
  return vres
}
}
"#;
    let helper =
        parse("memory 16\nfunc () -> (i64) {\nblock 0 () {\n  v = i64.const 1\n  return v\n}\n}\n");
    let helper_eng = compile_bytecode(&helper).expect("compile helper");

    let m = parse(inline_src);
    let eng = compile_bytecode(&m).expect("compile inline_src");

    struct SyncClockCap;
    impl temen_runtime::CapHandler for SyncClockCap {
        fn call(
            &self,
            _domain: temen_kernel::DomainId,
            _ctx: temen_kernel::ContextId,
            _handle: i32,
            type_id: u32,
            op: u32,
            _args: &[i64],
            _mem: Option<&dyn temen_runtime::GuestMem>,
        ) -> temen_kernel::CapOutcome {
            if type_id == temen_ir::cap_id::CLOCK && op == 0 {
                temen_kernel::CapOutcome::Ready(vec![12345])
            } else {
                temen_kernel::CapOutcome::Trap(Trap::CapFault)
            }
        }
    }

    let make_cfg = |eng_mod: temen_runtime::Engine| {
        let mut cfg = RunConfig {
            external_region: Some(flat_region(1 << 16)),
            caps: Arc::new(SyncClockCap),
            initial_grants: vec![
                InitialGrant {
                    name: "budget".into(),
                    kind: GrantKind::BudgetLimits(temen_kernel::Limits {
                        fuel: 1_000_000,
                        ..temen_kernel::Limits::default()
                    }),
                },
                InitialGrant {
                    name: "clock".into(),
                    kind: GrantKind::Host {
                        type_id: temen_ir::cap_id::CLOCK,
                        inner_handle: 0,
                    },
                },
                InitialGrant {
                    name: "code".into(),
                    kind: GrantKind::Module(eng_mod),
                },
            ],
            ..RunConfig::default()
        };
        cfg.limits.fuel = 1_000_000;
        cfg
    };

    let h_budget = i64::from(temen_ir::handles::pack(0, 1));
    let h_clock = i64::from(temen_ir::handles::pack(1, 1));
    let h_code = i64::from(temen_ir::handles::pack(2, 1));
    let args = [h_budget, h_clock, h_code];

    // Oracle (no tier-up).
    let oracle_out = match CoopPump::new(eng.clone(), 0, &args, make_cfg(helper_eng.clone()))
        .expect("oracle open")
        .run_clockless()
    {
        PumpStep::Done(out) => out,
        _ => panic!("expected oracle Done"),
    };
    assert_eq!(oracle_out.exit, ContextExit::Returned(vec![18]));

    // CoopPump leaf tier: must accept with `parks == false` and match oracle.
    let coop_seen = Arc::new(std::sync::Mutex::new(Vec::<bool>::new()));
    let cs = Arc::clone(&coop_seen);
    let tierup = TierUpConfig {
        root: ProgramEmit::default(),
        root_fallback: None,
        leaf: Some(Arc::new(move |o| {
            cs.lock().unwrap().push(o.parks);
            true
        })),
        modules: None,
        linked: None,
    };
    let mut pump =
        CoopPump::new_with_tierup(eng.clone(), 0, &args, make_cfg(helper_eng.clone()), tierup)
            .expect("coop leaf open");
    let coop_out = loop {
        match pump.run_clockless() {
            PumpStep::TierUp { func, argv, .. } => {
                let mut io = [0i64; 8];
                io[..argv.len()].copy_from_slice(&argv);
                let n = pump.bounce(func, &mut io, None).expect("bounce").unwrap();
                pump.deliver_tierup(&io[..n]);
            }
            PumpStep::Done(out) => break out,
            _ => panic!("unexpected coop step"),
        }
    };
    assert_eq!(coop_out.exit, oracle_out.exit);
    assert_eq!(
        *coop_seen.lock().unwrap(),
        vec![false],
        "inline BUDGET/CLOCK/CODE must be offered as non-parking leaf on CoopPump"
    );

    // 2. Bound-import form for `BUDGET` (op 1), `CLOCK` (op 0), and `CODE` (op 0).
    let import_src = r#"
memory 16
import 0 "budget_read" (i64) -> (i64)
import 1 "clock_now" () -> (i64)
import 2 "code_funcs" () -> (i64)
func () -> (i64) {
block 0 () {
  vfield = i64.const 0
  vfuel = call.import 0 (vfield)
  vnow = call.import 1 ()
  vnf = call.import 2 ()
  va = i64.gt_s vfuel vfield
  vok1 = i64.extend_i32_u va
  vb2 = i64.ge_s vnow vfield
  vok2 = i64.extend_i32_u vb2
  vsum = i64.add vok1 vok2
  vres = i64.add vsum vnf
  return vres
}
}
"#;
    let mi = parse(import_src);
    let eng_i = compile_bytecode(&mi).expect("compile import_src");
    let make_imp_cfg = || {
        let mut cfg = make_cfg(helper_eng.clone());
        cfg.import_slot_rules = vec![
            Some(temen_runtime::ImportSlotRule::NamedOp {
                grant_name: "budget".into(),
                op: 1,
            }),
            Some(temen_runtime::ImportSlotRule::NamedOp {
                grant_name: "clock".into(),
                op: 0,
            }),
            Some(temen_runtime::ImportSlotRule::NamedOp {
                grant_name: "code".into(),
                op: 0,
            }),
        ];
        cfg
    };
    let par_seen = Arc::new(std::sync::Mutex::new(Vec::<bool>::new()));
    let ps = Arc::clone(&par_seen);
    let mut par_cfg = make_imp_cfg();
    par_cfg.parallel_tier = Some(temen_runtime::ParallelTier {
        config: TierUpConfig {
            root: ProgramEmit::default(),
            root_fallback: None,
            leaf: Some(Arc::new(move |o| {
                ps.lock().unwrap().push(o.parks);
                true
            })),
            modules: None,
            linked: None,
        },
        spill_words: 0,
        run: Arc::new(|call| match call.target {
            temen_runtime::EmittedTarget::Region { func, .. } => {
                let mut io = [0i64; 8];
                io[..call.argv.len()].copy_from_slice(call.argv);
                let n = call.bounce(func, &mut io, 0)?;
                call.results = io[..n].to_vec();
                Ok(())
            }
            _ => Err(Trap::Malformed),
        }),
    });
    let mut prun = temen_runtime::ParallelRun::new(eng_i, 0, &[], par_cfg, false).expect("par");
    match prun.step() {
        temen_runtime::ParallelStep::Done(out) => {
            assert_eq!(out.exit, oracle_out.exit);
        }
        _ => panic!("expected ParallelStep::Done"),
    }
    assert_eq!(
        *par_seen.lock().unwrap(),
        vec![false],
        "bound-import BUDGET/CLOCK/CODE must be offered as non-parking leaf on ParallelRun"
    );
}

/// Regression for `#2412`: a cap-free child module whose parent grants it a `Jit` capability has a
/// dispatch table sized `max(npow2(n), 1 << jit_table_log2)`, larger than the `npow2(n)` local
/// table a granted module's emit masks `call.dyn` against. Both `CoopPump` and `ParallelRun` must
/// decline tier-up (`leaf` and `modules`) for that child so out-of-range `call.dyn` traps
/// `IndirectCallType` (join status 5) identically to the oracle, while the same child spawned
/// without a `Jit` grant still tiers up and wraps onto its local table (matching the oracle).
#[test]
fn child_with_jit_grant_declines_local_table_tierup_for_call_dyn_parity() {
    // 4-function child: f0 does `call.dyn 7` (wraps to slot 3 on a 4-slot table -> 305;
    // hits empty slot 7 on a 1024-slot table -> IndirectCallType trap, join status 5).
    let child = parse(
        r#"
memory 16
func () -> (i64) {
block 0 () {
  vidx = i32.const 7
  vr = call.dyn () -> (i64) vidx ()
  return vr
}
}
func () -> (i64) {
block 0 () {
  v = i64.const 301
  return v
}
}
func () -> (i64) {
block 0 () {
  v = i64.const 302
  return v
}
}
func () -> (i64) {
block 0 () {
  v = i64.const 305
  return v
}
}
"#,
    );
    let child_eng = compile_bytecode(&child).expect("compile child");

    // Root: spawns "worker" (with or without forwarding "jit" depending on arg `grant_jit != 0`),
    // joins it, and returns `status * 1000 + value`.
    let root = parse(
        r#"
memory 16
data 40960 "instantiator"
data 40976 "budget"
data 40984 "worker"
data 40992 "jit"
func (i64) -> (i64) {
block 0 (vgrant: i64) {
  vip = i64.const 40960
  vil = i64.const 12
  vinst = self.resolve vip vil
  vbp = i64.const 40976
  vbl = i64.const 6
  vb = self.resolve vbp vbl
  vwp = i64.const 40984
  vwl = i64.const 6
  vw = self.resolve vwp vwl
  vrec = i64.const 49152
  vw0 = i64.const -4294967296
  i64.store vrec vw0
  i32.store vrec vw offset=8
  i32.store vrec vb offset=12
  vw6 = i64.const 4294967295
  i64.store vrec vw6 offset=48
  vz = i64.const 0
  vdo = i64.ne vgrant vz
  br_if vdo 1(vinst, vrec) 2(vinst, vrec)
}
block 1 (vinst1: i32, vrec1: i64) {
  vjp = i64.const 40992
  vjl = i64.const 3
  vj = self.resolve vjp vjl
  vg = i64.const 50000
  voff = i32.const 40992
  vlen = i32.const 3
  i32.store vg voff offset=0
  i32.store vg vlen offset=4
  i32.store vg vj offset=8
  vone = i64.const 1
  i64.store vrec1 vg offset=16
  i64.store vrec1 vone offset=24
  br 2(vinst1, vrec1)
}
block 2 (vinst2: i32, vrec2: i64) {
  vh = call.cap 6 0 (i64) -> (i32) vinst2 (vrec2)
  vst, vval = call.cap 6 1 (i32) -> (i64, i64) vinst2 (vh)
  vk = i64.const 1000
  vhi = i64.mul vst vk
  vres = i64.add vhi vval
  return vres
}
}
"#,
    );
    let root_eng = compile_bytecode(&root).expect("compile root");

    let make_cfg = || RunConfig {
        external_region: Some(flat_region(1 << 16)),
        child_window: Some(Arc::new(|sz| Some(flat_region(1 << sz)))),
        initial_grants: vec![
            InitialGrant {
                name: "instantiator".into(),
                kind: GrantKind::Instantiator,
            },
            InitialGrant {
                name: "budget".into(),
                kind: GrantKind::Budget(temen_kernel::BudgetId::ROOT),
            },
            InitialGrant {
                name: "worker".into(),
                kind: GrantKind::Module(child_eng.clone()),
            },
            InitialGrant {
                name: "jit".into(),
                kind: GrantKind::Jit(temen_runtime::JitGrantConfig::new(10)),
            },
        ],
        ..RunConfig::default()
    };

    // 1. Oracle (no tier-up): without jit -> status 0, value 305 (305);
    //    with jit -> status 5 (IndirectCallType), value 0 (5000).
    let oracle_no_jit = match CoopPump::new(root_eng.clone(), 0, &[0], make_cfg())
        .expect("oracle no jit")
        .run_clockless()
    {
        PumpStep::Done(out) => out.exit,
        _ => panic!("expected Done"),
    };
    assert_eq!(oracle_no_jit, ContextExit::Returned(vec![305]));

    let oracle_with_jit = match CoopPump::new(root_eng.clone(), 0, &[1], make_cfg())
        .expect("oracle with jit")
        .run_clockless()
    {
        PumpStep::Done(out) => out.exit,
        _ => panic!("expected Done"),
    };
    assert_eq!(oracle_with_jit, ContextExit::Returned(vec![5000]));

    // 2. CoopPump with both `leaf` and `modules` emitters:
    //    - without jit: child IS offered (leaf accepts it, returns local-table wrap 305).
    //    - with jit: child is NOT offered to `leaf` or `modules`, runs interpreted -> 5000!
    for (grant_jit, want_exit, expect_offered) in [
        (0i64, oracle_no_jit.clone(), true),
        (1i64, oracle_with_jit.clone(), false),
    ] {
        let leaf_offers = Arc::new(AtomicUsize::new(0));
        let mod_offers = Arc::new(AtomicUsize::new(0));
        let lo = Arc::clone(&leaf_offers);
        let mo = Arc::clone(&mod_offers);
        let tierup = TierUpConfig {
            root: ProgramEmit::default(),
            root_fallback: None,
            leaf: Some(Arc::new(move |o| {
                if o.module == 0 {
                    return false; // keep root interpreted
                }
                lo.fetch_add(1, Ordering::Relaxed);
                true
            })),
            modules: Some(Arc::new(move |o| {
                if o.module == 0 {
                    return None;
                }
                mo.fetch_add(1, Ordering::Relaxed);
                Some(ProgramEmit {
                    eligible: Arc::from([true, false, false, false]),
                    page_checked: false,
                    parks: false,
                    hot: Hotness {
                        per_call: 0,
                        window: 0,
                    },
                })
            })),
            linked: None,
        };
        let mut pump =
            CoopPump::new_with_tierup(root_eng.clone(), 0, &[grant_jit], make_cfg(), tierup)
                .expect("coop open");
        let got = loop {
            match pump.run_clockless() {
                PumpStep::TierUp { .. } => {
                    // Emitted local-table f0 wraps `call.dyn 7` -> slot 3 -> 305.
                    pump.deliver_tierup(&[305]);
                }
                PumpStep::Done(out) => break out.exit,
                _ => panic!("unexpected coop step"),
            }
        };
        assert_eq!(got, want_exit, "CoopPump grant_jit={grant_jit}");
        assert_eq!(
            leaf_offers.load(Ordering::Relaxed) > 0,
            expect_offered,
            "CoopPump leaf offer for grant_jit={grant_jit}"
        );
        if !expect_offered {
            assert_eq!(
                mod_offers.load(Ordering::Relaxed),
                0,
                "CoopPump modules offer must be skipped when child holds Jit"
            );
        }
    }

    // 3. ParallelRun with both `leaf` and `modules` emitters: same parity & gating!
    for (grant_jit, want_exit, expect_offered) in
        [(0i64, oracle_no_jit, true), (1i64, oracle_with_jit, false)]
    {
        let leaf_offers = Arc::new(AtomicUsize::new(0));
        let mod_offers = Arc::new(AtomicUsize::new(0));
        let lo = Arc::clone(&leaf_offers);
        let mo = Arc::clone(&mod_offers);
        let mut cfg = make_cfg();
        cfg.parallel_platform = Some(test_parallel_platform());
        cfg.parallel_tier = Some(temen_runtime::ParallelTier {
            config: TierUpConfig {
                root: ProgramEmit::default(),
                root_fallback: None,
                leaf: Some(Arc::new(move |o| {
                    if o.module == 0 {
                        return false;
                    }
                    lo.fetch_add(1, Ordering::Relaxed);
                    true
                })),
                modules: Some(Arc::new(move |o| {
                    if o.module == 0 {
                        return None;
                    }
                    mo.fetch_add(1, Ordering::Relaxed);
                    Some(ProgramEmit {
                        eligible: Arc::from([true, false, false, false]),
                        page_checked: false,
                        parks: false,
                        hot: Hotness {
                            per_call: 0,
                            window: 0,
                        },
                    })
                })),
                linked: None,
            },
            spill_words: 0,
            run: Arc::new(|call| {
                // Emitted local-table f0 wraps `call.dyn 7` -> slot 3 -> 305.
                call.results = vec![305];
                Ok(())
            }),
        });
        let mut par =
            temen_runtime::ParallelRun::new(root_eng.clone(), 0, &[grant_jit], cfg, false)
                .expect("ParallelRun open");
        let got = match par.step() {
            temen_runtime::ParallelStep::Done(out) => out.exit,
            _ => panic!("expected ParallelStep::Done"),
        };
        assert_eq!(got, want_exit, "ParallelRun grant_jit={grant_jit}");
        assert_eq!(
            mod_offers.load(Ordering::Relaxed) > 0,
            expect_offered,
            "ParallelRun modules offer for grant_jit={grant_jit}"
        );
        if !expect_offered {
            assert_eq!(
                leaf_offers.load(Ordering::Relaxed),
                0,
                "ParallelRun leaf offer must be skipped when child holds Jit"
            );
        }
    }
}

#[test]
fn coop_pump_freeze_preempts_infinite_loop_and_declines_tierup_3343() {
    use temen_snapshot::runtime::decode_runtime_artifact;

    // A module with an infinite call-free loop inside a callee function (`func 1`).
    // Without `#3343`'s freeze/durability tier-up guards, a `CoopPump` with `TierUpConfig` would
    // hand `func 1` (or the whole leaf) off to wasm-JIT where `PollFlags::FREEZE` cannot preempt
    // mid-loop.
    // Omit `memory` (unused by this loop) so `tierup_extent` returns `Some(0)` on every OS,
    // including Windows where `Region::new` uses non-`one_span` `Sparse` backing.
    let src = r#"
func () -> (i64) {
block 0 () {
  r = call 1 ()
  return r
}
}
func () -> (i64) {
block 0 () {
  z = i64.const 0
  br 1 (z)
}
block 1 (i: i64) {
  one = i64.const 1
  next = i64.add i one
  br 1 (next)
}
}
"#;
    let m = parse(src);
    let eng = compile_bytecode(&m).expect("compile_bytecode");

    let make_tierup = || TierUpConfig {
        root: ProgramEmit {
            eligible: Arc::from([true, true]),
            page_checked: false,
            parks: false,
            hot: Hotness {
                per_call: 0,
                window: 0,
            },
        },
        root_fallback: None,
        leaf: Some(Arc::new(|_| true)),
        modules: None,
        linked: None,
    };

    // Part A: Explicitly durable domain (`durable_run: Some(true)`) must never enter wasm-JIT
    // (`TierUp`), so `pump_for` yields at backedges and `trigger_freeze()` preempts the infinite
    // loop cleanly!
    let mut dur_cfg = RunConfig {
        durable_run: Some(true),
        initial_grants: vec![InitialGrant {
            name: "freeze".into(),
            kind: GrantKind::FreezeAuthority,
        }],
        ..RunConfig::default()
    };
    dur_cfg.limits.fuel = u64::MAX;
    let mut dur_pump =
        CoopPump::new_with_tierup(eng.clone(), 0, &[], dur_cfg, make_tierup()).expect("open");
    match dur_pump.pump_for(32) {
        PumpStep::Paused => {}
        _ => panic!("durable CoopPump must pause on Bytecode without TierUp"),
    }
    dur_pump.domain_ctl().trigger_freeze();
    match dur_pump.pump_for(64) {
        PumpStep::Done(out) => {
            let snap = out
                .snapshot
                .expect("durable CoopPump infinite loop must freeze cleanly");
            let art = decode_runtime_artifact(&snap).expect("decode frozen snapshot");
            assert!(art.has_frames());
            assert_eq!(art.context_frames[0].frames.len(), 2);
        }
        _ => panic!("expected PumpStep::Done with snapshot after freeze"),
    }

    // Part B: Even on a non-`durable_run` domain with `leaf` + `root` tier-up armed, calling
    // `domain_ctl().trigger_freeze()` before `pump_for` must decline `pending_leaf` and
    // `Step::TierUp` fail-closed and capture canonical `FrameSnap` immediately!
    let mut host_cfg = RunConfig::default();
    host_cfg.limits.fuel = u64::MAX;
    let mut host_pump =
        CoopPump::new_with_tierup(eng.clone(), 0, &[], host_cfg, make_tierup()).expect("open host");
    host_pump.domain_ctl().trigger_freeze();
    match host_pump.pump_for(64) {
        PumpStep::Done(out) => {
            let snap = out
                .snapshot
                .expect("host-triggered freeze must decline pending_leaf/TierUp and snapshot");
            let art = decode_runtime_artifact(&snap).expect("decode host frozen snapshot");
            assert!(art.has_frames());
        }
        _ => panic!("expected immediate freeze without TierUp"),
    }

    // Part C: A domain granted `FreezeAuthority` with `durable_run: None` (such as browser
    // `spawns_detached` playground guests) still gets normal wasm-JIT tier-up when no freeze has
    // been triggered.
    let mut normal_cfg = RunConfig {
        initial_grants: vec![InitialGrant {
            name: "freeze".into(),
            kind: GrantKind::FreezeAuthority,
        }],
        ..RunConfig::default()
    };
    normal_cfg.limits.fuel = u64::MAX;
    let mut normal_pump =
        CoopPump::new_with_tierup(eng, 0, &[], normal_cfg, make_tierup()).expect("open normal");
    match normal_pump.pump_for(64) {
        PumpStep::TierUp { .. } => {}
        _ => panic!("non-durable_run FreezeAuthority domain must preserve wasm-JIT TierUp"),
    }
}

/// #3557 — Stage 4 compile-once PIC `ParallelRun::new_linked` with:
/// - a compile-once PIC library (`bump_counter` with private `data.self` + `scale3`),
/// - a PIC root spawning both a real thread (`thread.spawn`) and a detached PIC child
///   (`GrantKind::LinkedProgram`) sharing the library with isolated mutable data,
/// - `TierUpConfig::linked` firing with distinct `mod_id`s for root (`0`) and child (`> 0`),
/// - `PIC_IMPORT_BOUNCE_TAG` synchronous retained-import bounce inside `run_parallel_bounce`.
#[test]
fn parallel_run_linked_pic_root_child_threads_and_import_bounce_3557() {
    use std::sync::Mutex;
    use temen_ir::LinkUnit;
    use temen_runtime::{
        compile_library_bytecode, link_libraries, LinkedProgram, ParallelRun, ParallelStep,
    };
    const PIC_IMPORT_BOUNCE_TAG: u32 = 0x8000_0000;

    let make_unit = |src: &str| -> LinkUnit {
        let m = temen_text::parse_module(src).expect("parse unit");
        let exports = m.exports.iter().map(|e| (e.name.clone(), e.func)).collect();
        let data_exports = m.data_exports.clone();
        LinkUnit {
            module: m,
            exports,
            data_exports,
        }
    };

    let lib_src = r#"
memory 18
data 65536 "\x05\x00\x00\x00\x00\x00\x00\x00"
export 0 func "bump_counter" 0
export 1 func "scale3" 1
func (i64) -> (i64) {
block 0 (vdelta: i64) {
  vp = data.self 65536
  vold = i64.load vp
  vnew = i64.add vold vdelta
  i64.store vp vnew
  return vnew
}
}
func (i64) -> (i64) {
block 0 (vx: i64) {
  v3 = i64.const 3
  vr = i64.mul vx v3
  return vr
}
}
"#;
    let child_src = r#"
memory 18
type 0 func (i64) -> (i64)
import 0 func "bump_counter" 0
export 0 func "_start" 0
func () -> (i64) {
block 0 () {
  vd = i32.const 0
  v20 = i64.const 20
  vr = call.sym 0 vd (v20)
  return vr
}
}
"#;
    let root_src = r#"
memory 18
data 65536 "instantiator"
data 65568 "budget"
data 65600 "child"
type 0 func (i64) -> (i64)
type 1 func (i64, i64) -> (i64)
import 0 func "bump_counter" 0
import 1 func "scale3" 0
import 2 func "host_add" 1
export 0 func "_start" 0
func () -> (i64) {
block 0 () {
  ; Spawn a root thread calling func 1 (which calls `scale3(10)` -> 30).
  va10 = i64.const 10
  vsp = i64.const 0
  vt = thread.spawn 1 va10 vsp
  vts, vthr = thread.join vt
  ; Bump root's private counter (5 + 4 = 9) and add 100 via retained host import -> 109.
  vd = i32.const 0
  v4 = i64.const 4
  vb = call.sym 0 vd (v4)
  v100 = i64.const 100
  vha = call.import 2 (vb, v100)
  ; Spawn detached PIC child (`child`) via `self.resolve` + `Instantiator.spawn`.
  vip = data.self 65536
  vin = i64.const 12
  vinst = self.resolve vip vin
  vbp = data.self 65568
  vbn = i64.const 6
  vbud = self.resolve vbp vbn
  vcp = data.self 65600
  vcn = i64.const 5
  vmod = self.resolve vcp vcn
  vrec = data.self 65792
  vz32 = i32.const 0
  vneg1 = i32.const -1
  vz64 = i64.const 0
  i32.store vrec vz32 offset=0
  i32.store vrec vneg1 offset=4
  i32.store vrec vmod offset=8
  i32.store vrec vbud offset=12
  i64.store vrec vz64 offset=16
  i64.store vrec vz64 offset=24
  i64.store vrec vz64 offset=32
  i64.store vrec vz64 offset=40
  i32.store vrec vneg1 offset=48
  i32.store vrec vz32 offset=52
  i64.store vrec vz64 offset=56
  vch = call.cap 6 0 (i64) -> (i32) vinst (vrec)
  vst, vchild = call.cap 6 1 (i32) -> (i64, i64) vinst (vch)
  ; Sum: 109 + 30 + 25 = 164.
  vs1 = i64.add vha vthr
  vs2 = i64.add vs1 vchild
  return vs2
}
}
func (i64, i64) -> (i64) {
block 0 (vx: i64, _vsp: i64) {
  vd = i32.const 0
  vr = call.sym 1 vd (vx)
  return vr
}
}
"#;

    let lib = compile_library_bytecode(&make_unit(lib_src)).expect("compile lib");
    let child_u = compile_library_bytecode(&make_unit(child_src)).expect("compile child");
    let root_u = compile_library_bytecode(&make_unit(root_src)).expect("compile root");
    let child_prog =
        Arc::new(link_libraries(&[lib.clone(), child_u], Some("_start")).expect("link child"));
    let root_prog: LinkedProgram =
        link_libraries(&[lib, root_u], Some("_start")).expect("link root");

    let make_cfg = |tier: Option<temen_runtime::ParallelTier>| -> RunConfig {
        struct AddCap;
        impl temen_runtime::CapHandler for AddCap {
            fn call(
                &self,
                _domain: temen_kernel::DomainId,
                _ctx: temen_kernel::ContextId,
                _handle: i32,
                type_id: u32,
                op: u32,
                args: &[i64],
                _mem: Option<&dyn temen_runtime::GuestMem>,
            ) -> temen_kernel::CapOutcome {
                if type_id == 0x7000_0001 && op == 0 && args.len() == 2 {
                    temen_kernel::CapOutcome::Ready(vec![args[0].wrapping_add(args[1])])
                } else {
                    temen_kernel::CapOutcome::Trap(Trap::CapFault)
                }
            }
        }
        RunConfig {
            external_region: Some(flat_region(1 << 18)),
            child_window: Some(Arc::new(|sz| Some(flat_region(1u64 << sz)))),
            parallel_platform: Some(test_parallel_platform()),
            parallel_tier: tier,
            caps: Arc::new(AddCap),
            initial_grants: vec![
                InitialGrant {
                    name: "instantiator".into(),
                    kind: GrantKind::Instantiator,
                },
                InitialGrant {
                    name: "budget".into(),
                    kind: GrantKind::Budget(temen_kernel::BudgetId::ROOT),
                },
                InitialGrant {
                    name: "child".into(),
                    kind: GrantKind::LinkedProgram(Arc::clone(&child_prog)),
                },
                InitialGrant {
                    name: "host_add".into(),
                    kind: GrantKind::Host {
                        type_id: 0x7000_0001,
                        inner_handle: 0,
                    },
                },
            ],
            ..RunConfig::default()
        }
    };

    // 1. Oracle run (interpreter only).
    let mut oracle = ParallelRun::new_linked(&root_prog, &[], make_cfg(None), false)
        .expect("oracle ParallelRun::new_linked");
    let oracle_exit = match oracle.step() {
        ParallelStep::Done(out) => out.exit,
        _ => panic!("expected oracle Done"),
    };
    assert_eq!(oracle_exit, ContextExit::Returned(vec![164]));

    // 2. Tiered run with `TierUpConfig::linked` armed on root + detached PIC child.
    let offered_mods = Arc::new(Mutex::new(Vec::<u32>::new()));
    let host_add_slot = Arc::new(std::sync::atomic::AtomicU32::new(u32::MAX));
    let scale3_slot = Arc::new(std::sync::atomic::AtomicU32::new(u32::MAX));
    let child_bump_slot = Arc::new(std::sync::atomic::AtomicU32::new(u32::MAX));
    let seen_calls = Arc::new(Mutex::new(Vec::<(u32, u32)>::new()));
    let import_bounce_ok = Arc::new(std::sync::atomic::AtomicBool::new(false));

    let om = Arc::clone(&offered_mods);
    let has = Arc::clone(&host_add_slot);
    let s3s = Arc::clone(&scale3_slot);
    let cbs = Arc::clone(&child_bump_slot);
    let sc = Arc::clone(&seen_calls);
    let ibo = Arc::clone(&import_bounce_ok);

    let has2 = Arc::clone(&host_add_slot);
    let s3s2 = Arc::clone(&scale3_slot);
    let cbs2 = Arc::clone(&child_bump_slot);
    let tier = temen_runtime::ParallelTier {
        config: TierUpConfig {
            root: ProgramEmit::default(),
            root_fallback: None,
            leaf: None,
            modules: None,
            linked: Some(Arc::new(move |offer: &temen_runtime::LinkedOffer| {
                om.lock().unwrap().push(offer.module);
                let gots = offer.fn_table.linked_gots();
                // Library 0 is `lib_src` (`bump_counter` at fbase+0, `scale3` at fbase+1).
                let fbase0 = gots[0].ref_func_base;
                let n = offer.fn_table.len();
                let mut elig = vec![false; n];
                if offer.module == 0 {
                    // Find retained `host_add` domain import slot.
                    for (idx, imp) in offer.merged_imports.iter().enumerate() {
                        if imp.name == "host_add" {
                            has.store(idx as u32, Ordering::Release);
                        }
                    }
                    let slot = fbase0 + 1; // `scale3`
                    s3s.store(slot, Ordering::Release);
                    elig[slot as usize] = true;
                } else {
                    let slot = fbase0; // `bump_counter` in child
                    cbs.store(slot, Ordering::Release);
                    elig[slot as usize] = true;
                }
                Some(ProgramEmit {
                    eligible: Arc::from(elig),
                    page_checked: false,
                    parks: false,
                    hot: Hotness {
                        per_call: 0,
                        window: 0,
                    },
                })
            })),
        },
        spill_words: 0,
        run: Arc::new(move |call| {
            let (module, func) = match call.target {
                temen_runtime::EmittedTarget::Region { module, func } => (module, func),
                _ => panic!("unexpected Unit target"),
            };
            sc.lock().unwrap().push((module, func));
            if module == 0 && func == s3s2.load(Ordering::Acquire) {
                // Exercise `PIC_IMPORT_BOUNCE_TAG` synchronously from a Worker thread bounce!
                let slot = has2.load(Ordering::Acquire);
                assert_ne!(slot, u32::MAX, "host_add import slot must be discovered");
                let mut io = [0i64; 16];
                io[0] = 17;
                io[1] = 25;
                call.bounce(PIC_IMPORT_BOUNCE_TAG | slot, &mut io, 0)?;
                assert_eq!(io[0], 42, "PIC_IMPORT_BOUNCE_TAG must invoke host_add");
                ibo.store(true, Ordering::Release);
                // Return `scale3(argv[0]) = argv[0] * 3`.
                call.results = vec![call.argv[0] * 3];
                Ok(())
            } else if module > 0 && func == cbs2.load(Ordering::Acquire) {
                // Child's `bump_counter(delta)`: verify isolated private counter (5 + delta).
                call.results = vec![5 + call.argv[0]];
                Ok(())
            } else {
                panic!("unexpected tier-up target ({module}, {func})");
            }
        }),
    };

    let mut par = ParallelRun::new_linked(&root_prog, &[], make_cfg(Some(tier)), false)
        .expect("tiered ParallelRun::new_linked");
    let tiered_exit = match par.step() {
        ParallelStep::Done(out) => out.exit,
        _ => panic!("expected tiered Done"),
    };
    assert_eq!(
        tiered_exit, oracle_exit,
        "tiered PIC ParallelRun must match oracle bit for bit"
    );
    let mods = offered_mods.lock().unwrap().clone();
    assert!(
        mods.contains(&0),
        "root PIC domain must be offered as mod_id 0"
    );
    assert!(
        mods.iter().any(|&m| m > 0),
        "detached PIC child must be offered with distinct mod_id > 0: {mods:?}"
    );
    let calls = seen_calls.lock().unwrap().clone();
    assert!(
        calls.iter().any(|&(m, _)| m == 0),
        "root thread must tier up on PIC mod_id 0: {calls:?}"
    );
    assert!(
        calls.iter().any(|&(m, _)| m > 0),
        "detached PIC child must tier up on PIC mod_id > 0: {calls:?}"
    );
    assert!(
        import_bounce_ok.load(Ordering::Acquire),
        "PIC_IMPORT_BOUNCE_TAG must dispatch retained host import synchronously on ParallelRun"
    );
}

/// Regression for `#3558`: `run_parallel_bounce` must preserve `parked_serves` across
/// `svc.wait(0)` bounces from an emitted server loop, and must leave the outer `serve_stack`
/// untouched when an active emitted `ServeHandler` bounces into a helper so the helper's normal
/// return resumes the emitted handler instead of popping the active serve request.
#[test]
fn parallel_run_bounce_preserves_parked_serves_and_active_serve_stack_3558() {
    let server_child = parse(
        r#"
memory 18
type 0 (i64) -> (i64)
type 1 interface { slow: 0, fast: 0 }
export 0 interface "work" 1 { 3, 4 }
func () -> (i64) {
block 0 () {
  vr = call 1 ()
  return vr
}
}
; func 1: server loop (tiered up on Executor 2). Polls `svc.wait(0)` via func 2; once `slow`
; parks on futex word 16388 (signalled by flag 16384 == 1), wakes it via func 5 and polls again.
func () -> (i64) {
block 0 () {
  vz = i64.const 0
  br 1 (vz, vz)
}
block 1 (vserved: i64, vwoken: i64) {
  v2 = i64.const 2
  vmore = i64.lt_s vserved v2
  br_if vmore 2 (vserved, vwoken) 5 (vserved)
}
block 2 (vs2: i64, vw2: i64) {
  vn = call 2 ()
  vnext = i64.add vs2 vn
  vz = i64.const 0
  vneed = i64.eq vw2 vz
  br_if vneed 3 (vnext) 4 (vnext, vw2)
}
block 3 (vs3: i64) {
  vw = call 5 ()
  br 4 (vs3, vw)
}
block 4 (vs4: i64, vw4: i64) {
  br 1 (vs4, vw4)
}
block 5 (vret: i64) {
  return vret
}
}
; func 2: non-blocking `svc.wait(0)` wrapper.
func () -> (i64) {
block 0 () {
  vh0 = i32.const 0
  vz = i64.const 0
  vn = svc.wait vh0 (vz)
  return vn
}
}
; func 3: `slow(x)` serve handler (bytecode). Marks 16384=1, parks on futex 16388 (expecting 0)
; into `parked_serves`, and once resumed returns `x + 100`.
func (i64) -> (i64) {
block 0 (vx: i64) {
  vpflag = i64.const 16384
  vpfut = i64.const 16388
  vone = i32.const 1
  vz32 = i32.const 0
  vto = i64.const -1
  i32.store vpflag vone
  vw = i32.atomic.wait vpfut vz32 vto
  v100 = i64.const 100
  vr = i64.add vx v100
  return vr
}
}
; func 4: `fast(x)` serve handler (bytecode entry -> calls tiered `fast_body` func 7).
func (i64) -> (i64) {
block 0 (vx: i64) {
  vr = call 7 (vx)
  return vr
}
}
; func 5: if `slow` marked 16384=1, write 16388=1 and notify futex 16388, returning 1; else 0.
func () -> (i64) {
block 0 () {
  vpflag = i64.const 16384
  vf = i32.load vpflag
  vone = i32.const 1
  vset = i32.eq vf vone
  br_if vset 1 () 2 ()
}
block 1 () {
  vpfut = i64.const 16388
  vone = i32.const 1
  i32.store vpfut vone
  vn = atomic.notify vpfut vone
  vr1 = i64.const 1
  return vr1
}
block 2 () {
  vr0 = i64.const 0
  return vr0
}
}
; func 6: helper `x * 2` (bytecode).
func (i64) -> (i64) {
block 0 (vx: i64) {
  v2 = i64.const 2
  vr = i64.mul vx v2
  return vr
}
}
; func 7: `fast_body(x)` (tiered up on Executor 2 inside an active `ServeHandler`). Bounces into
; bytecode helper func 6 (`x * 2`) and returns `(x * 2) + 7`.
func (i64) -> (i64) {
block 0 (vx: i64) {
  vd = call 6 (vx)
  v7 = i64.const 7
  vr = i64.add vd v7
  return vr
}
}
"#,
    );

    let parent = parse(
        r#"
memory 18
type 0 (i64) -> (i64)
type 1 interface { slow: 0, fast: 0 }
data 32768 "inst"
data 32784 "srv"
data 32800 "budget"
func () -> (i64) {
block 0 () {
  vh0 = i32.const 0
  vpi = i64.const 32768
  vli = i64.const 4
  vinst = call.cap 4294967295 2 (i64, i64) -> (i32) vh0 (vpi, vli)
  vps = i64.const 32784
  vls = i64.const 3
  vsrv = call.cap 4294967295 2 (i64, i64) -> (i32) vh0 (vps, vls)
  vpb = i64.const 32800
  vlb = i64.const 6
  vbud = call.cap 4294967295 2 (i64, i64) -> (i32) vh0 (vpb, vlb)

  vr = i64.const 36864
  vz32 = i32.const 0
  vmx = i32.const -1
  i32.store vr vz32 offset=0
  i32.store vr vmx offset=4
  i32.store vr vsrv offset=8
  i32.store vr vbud offset=12
  i32.store vr vmx offset=48
  vch = call.cap 6 0 (i64) -> (i32) vinst (vr)

  vz64 = i64.const 0
  voff = call.cap 6 5 (i32, i64) -> (i32) vinst (vch, vz64)

  v23 = i64.const 23
  vr1 = call.import.dyn 1.slow voff (v23)
  v10 = i64.const 10
  vr2 = call.import.dyn 1.fast voff (v10)

  vst, vjoin = call.cap 6 1 (i32) -> (i64, i64) vinst (vch)
  v1000 = i64.const 1000
  vt = i64.mul vr1 v1000
  vs = i64.add vt vr2
  v1000000 = i64.const 1000000
  vj = i64.mul vjoin v1000000
  vout = i64.add vj vs
  return vout
}
}
"#,
    );

    let srv_bc = compile_bytecode(&server_child).expect("compile server_child");
    let parent_bc = compile_bytecode(&parent).expect("compile parent");

    let make_cfg = |tier: Option<temen_runtime::ParallelTier>| RunConfig {
        external_region: Some(flat_region(1 << 18)),
        child_window: Some(Arc::new(|sz| Some(flat_region(1u64 << sz)))),
        parallel_platform: Some(test_parallel_platform()),
        parallel_tier: tier,
        initial_grants: vec![
            InitialGrant {
                name: "inst".into(),
                kind: GrantKind::Instantiator,
            },
            InitialGrant {
                name: "budget".into(),
                kind: GrantKind::Budget(temen_kernel::BudgetId::ROOT),
            },
            InitialGrant {
                name: "srv".into(),
                kind: GrantKind::Module(srv_bc.clone()),
            },
        ],
        ..RunConfig::default()
    };

    // 1. Oracle run (interpreter only): join=2, slow(23)=123, fast(10)=27 -> 2_123_027.
    let mut oracle =
        temen_runtime::ParallelRun::new(parent_bc.clone(), 0, &[], make_cfg(None), false)
            .expect("oracle ParallelRun");
    let oracle_exit = match oracle.step() {
        temen_runtime::ParallelStep::Done(out) => out.exit,
        _ => panic!("expected oracle Done"),
    };
    assert_eq!(oracle_exit, ContextExit::Returned(vec![2_123_027]));

    // 2. Tiered Executor 2 run: tier up BOTH server loop (func 1) and `fast_body` (func 7, called
    //    inside the `fast` serve handler) on the detached child module (`module > 0`).
    let loop_hits = Arc::new(AtomicUsize::new(0));
    let fast_hits = Arc::new(AtomicUsize::new(0));
    let lh = Arc::clone(&loop_hits);
    let fh = Arc::clone(&fast_hits);
    let tier = temen_runtime::ParallelTier {
        config: TierUpConfig {
            root: ProgramEmit::default(),
            root_fallback: None,
            leaf: None,
            modules: Some(Arc::new(|offer| {
                // `server_child` has 8 functions; tier up func 1 (server loop) and func 7 (`fast_body`).
                if offer.image.funcs.len() == 8 {
                    Some(ProgramEmit {
                        eligible: Arc::from([false, true, false, false, false, false, false, true]),
                        page_checked: false,
                        parks: false,
                        hot: Hotness {
                            per_call: 0,
                            window: 0,
                        },
                    })
                } else {
                    None
                }
            })),
            linked: None,
        },
        spill_words: 0,
        run: Arc::new(move |call| {
            let func = match call.target {
                temen_runtime::EmittedTarget::Region { module, func } if module > 0 => func,
                _ => panic!("unexpected tier-up target"),
            };
            match func {
                1 => {
                    lh.fetch_add(1, Ordering::Relaxed);
                    let mut served = 0i64;
                    let mut woken = false;
                    let mut io = [0i64; 4];
                    while served < 2 {
                        let n = call.bounce(2, &mut io, 0)?;
                        assert_eq!(n, 1);
                        served += io[0];
                        if !woken {
                            let nw = call.bounce(5, &mut io, 0)?;
                            assert_eq!(nw, 1);
                            if io[0] == 1 {
                                woken = true;
                            }
                        }
                        if served < 2 {
                            std::thread::yield_now();
                        }
                    }
                    call.results = vec![served];
                    Ok(())
                }
                7 => {
                    fh.fetch_add(1, Ordering::Relaxed);
                    let mut io = [0i64; 4];
                    io[0] = call.argv[0];
                    let n = call.bounce(6, &mut io, 0)?;
                    assert_eq!(n, 1);
                    call.results = vec![io[0] + 7];
                    Ok(())
                }
                other => panic!("unexpected tiered func {other}"),
            }
        }),
    };

    let mut par = temen_runtime::ParallelRun::new(parent_bc, 0, &[], make_cfg(Some(tier)), false)
        .expect("tiered ParallelRun");
    let tiered_exit = match par.step() {
        temen_runtime::ParallelStep::Done(out) => out.exit,
        _ => panic!("expected tiered Done"),
    };
    assert_eq!(
        tiered_exit, oracle_exit,
        "tiered ParallelRun with parked serves and emitted serve handler must match oracle"
    );
    assert_eq!(
        loop_hits.load(Ordering::Relaxed),
        1,
        "server loop func 1 must run in emitted tier"
    );
    assert_eq!(
        fast_hits.load(Ordering::Relaxed),
        1,
        "fast_body func 7 inside active serve handler must run in emitted tier"
    );
}
