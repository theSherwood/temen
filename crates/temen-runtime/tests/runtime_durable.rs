//! Stage 2d (`#3203`): Uniform `temen-durable` freeze/thaw, `PageMap` snapshot/restore (`#2628`),
//! uniform `ServeHandler` durable slots & `-EAGAIN` (`#2804`), multi-context/budget/resource
//! persistence (`#2533`), Cranelift durable `fork()`, and Cranelift DWARF/GDB registration.

use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{Arc, Mutex};

use temen_durable::{transform_module_assume_confined, ShadowArena};
use temen_kernel::{
    CapOutcome, ContextExit, ContextId, DomainControl, DomainId, GuestMem, Limits, PageProt,
};
#[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
use temen_kernel::{NoopLifecycleHooks, WaitIndex};
use temen_runtime::{
    compile_bytecode, module_digest, run, thaw, CapHandler, Engine, RunConfig, RunMode,
    RuntimeSnapshotError,
};
#[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
use temen_runtime::{CapResult, CloneDomainPlan, ForkedTwin};
use temen_snapshot::runtime::{
    decode_runtime_artifact, encode_runtime_artifact, PipeSnap, RegionSnap,
};

fn parse_durable(src: &str) -> (temen_ir::Module, [u8; 32]) {
    let m = temen_text::parse_module(src).expect("parse IR");
    temen_verify::verify_module(&m).expect("verify raw IR");
    let inst = transform_module_assume_confined(&m).expect("durable transform");
    temen_verify::verify_module(&inst).expect("verify durable IR");
    let digest = module_digest(&inst);
    (inst, digest)
}

fn compile_engine(m: &temen_ir::Module, cranelift: bool) -> Engine {
    if cranelift {
        #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
        {
            return temen_runtime::compile_cranelift(m).expect("compile cranelift");
        }
        #[cfg(not(all(feature = "cranelift", not(target_family = "wasm"))))]
        unreachable!("cranelift unavailable on this target");
    }
    compile_bytecode(m).expect("compile bytecode")
}

fn all_modes() -> Vec<(&'static str, RunMode, bool)> {
    #[allow(unused_mut)]
    let mut v = vec![("bc-coop", RunMode::Cooperative, false)];
    #[cfg(not(target_family = "wasm"))]
    v.push(("bc-par", RunMode::Parallel, false));
    #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
    v.push(("cranelift", RunMode::Parallel, true));
    v
}

struct FreezeOnFirstCallCap {
    ctl: Mutex<Option<DomainControl>>,
    freeze_on_call: AtomicBool,
    calls: AtomicU32,
}

impl FreezeOnFirstCallCap {
    fn new(freeze_on_call: bool) -> Arc<Self> {
        Arc::new(Self {
            ctl: Mutex::new(None),
            freeze_on_call: AtomicBool::new(freeze_on_call),
            calls: AtomicU32::new(0),
        })
    }
}

impl CapHandler for FreezeOnFirstCallCap {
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
        if n == 0 && self.freeze_on_call.swap(false, Ordering::AcqRel) {
            if let Some(ref ctl) = *self.ctl.lock().unwrap() {
                ctl.trigger_freeze();
            }
        }
        let x = args.first().copied().unwrap_or(0);
        CapOutcome::Ready(vec![x + i64::from(op) + 10])
    }
}

#[test]
fn durable_freeze_thaw_basic_and_cross_engine() {
    // Two-frame call chain: func 0 calls func 1(100), which invokes cap op 0 and op 1 while
    // holding live SSA values across the freeze point.
    // Expected result: (100 + 0 + 10) + (200 + 1 + 10) + 1000 = 110 + 211 + 1000 = 1321.
    let (m, digest) = parse_durable(
        r#"
memory 17 shadow 32768 65536
func () -> (i64) {
block 0 () {
  v100 = i64.const 100
  vr = call 1 (v100)
  v1000 = i64.const 1000
  vsum = i64.add vr v1000
  return vsum
}
}
func (i64) -> (i64) {
block 0 (x: i64) {
  vh = i32.const 1
  va = call.cap 100 0 (i64) -> (i64) vh (x)
  v200 = i64.const 200
  vb = call.cap 100 1 (i64) -> (i64) vh (v200)
  vsum = i64.add va vb
  return vsum
}
}
"#,
    );

    let mut frozen_artifacts: Vec<(&'static str, Vec<u8>)> = Vec::new();

    for (label, mode, clif) in all_modes() {
        let cap = FreezeOnFirstCallCap::new(true);
        let cap_for_cb = Arc::clone(&cap);
        let cfg = RunConfig {
            mode,
            module_digest: Some(digest),
            caps: cap,
            on_domain_created: Some(Arc::new(move |_id, ctl| {
                *cap_for_cb.ctl.lock().unwrap() = Some(ctl);
            })),
            ..RunConfig::default()
        };
        let out = run(compile_engine(&m, clif), 0, &[], cfg);
        let snap = out
            .snapshot
            .unwrap_or_else(|| panic!("{label}: expected freeze snapshot"));
        let art = decode_runtime_artifact(&snap).expect("decode canonical v56 artifact");
        assert_eq!(art.module_digest, digest, "{label}: digest preserved");
        assert!(art.shadow.is_some(), "{label}: ShadowArena preserved");
        frozen_artifacts.push((label, snap));
    }

    // Thaw every frozen artifact onto EVERY engine (same-engine AND cross-engine Bytecode <-> Cranelift!).
    for (src_label, snap) in &frozen_artifacts {
        for (dst_label, mode, clif) in all_modes() {
            let cap = FreezeOnFirstCallCap::new(false);
            let cfg = RunConfig {
                mode,
                caps: cap,
                ..RunConfig::default()
            };
            let thawed = thaw(compile_engine(&m, clif), digest, 0, snap, cfg)
                .unwrap_or_else(|e| panic!("thaw {src_label} -> {dst_label} failed: {e}"));
            assert_eq!(
                thawed.exit,
                ContextExit::Returned(vec![1321]),
                "{src_label} -> {dst_label}: thawed result mismatch"
            );
            assert!(
                thawed.snapshot.is_none(),
                "{src_label} -> {dst_label}: completed thaw should not emit snapshot"
            );
        }

        // Digest mismatch fails closed.
        let bad_digest = [0xAAu8; 32];
        let err = thaw(
            compile_engine(&m, false),
            bad_digest,
            0,
            snap,
            RunConfig::default(),
        )
        .err()
        .expect("wrong digest must fail closed");
        assert_eq!(err, RuntimeSnapshotError::DigestMismatch);
    }
}

struct PageMapSetupCap {
    ctl: Mutex<Option<DomainControl>>,
    freeze_now: AtomicBool,
    check_after_thaw: bool,
}

impl CapHandler for PageMapSetupCap {
    fn call(
        &self,
        _domain: DomainId,
        _ctx: ContextId,
        _handle: i32,
        _type_id: u32,
        op: u32,
        _args: &[i64],
        mem: Option<&dyn GuestMem>,
    ) -> CapOutcome {
        let mem = mem.expect("guest memory present");
        if op == 0 && self.freeze_now.swap(false, Ordering::AcqRel) {
            // Grow from 128 KiB -> 256 KiB (0x40000) and write into the grown region (0x20000).
            mem.grow(262_144).expect("grow to 256 KiB");
            mem.write_bytes(0x20000, b"GROWN_OK").expect("write grown");
            // 16 KiB-aligned RO page [0x10000, 0x14000) (safe on both 4 KiB Linux/Win and 16 KiB macOS).
            mem.write_bytes(0x10000, b"READONLY")
                .expect("write before RO");
            mem.protect(0x10000, 0x4000, PageProt::Ro)
                .expect("protect RO");
            // 16 KiB-aligned Unmapped hole [0x14000, 0x18000).
            mem.protect(0x14000, 0x4000, PageProt::None)
                .expect("protect None");
            if let Some(ref ctl) = *self.ctl.lock().unwrap() {
                ctl.trigger_freeze();
            }
            return CapOutcome::Ready(vec![1]);
        }
        if op == 1 && self.check_after_thaw {
            // Verify grown window extent & contents.
            assert_eq!(mem.window_size(), 262_144, "grown extent restored");
            let mut buf = [0u8; 8];
            mem.read_bytes(0x20000, &mut buf).expect("read grown");
            assert_eq!(&buf, b"GROWN_OK");
            // Verify RO page contents AND write rejection.
            mem.read_bytes(0x10000, &mut buf).expect("read RO");
            assert_eq!(&buf, b"READONLY");
            assert!(
                mem.write_bytes(0x10000, b"NO").is_err(),
                "RO page must reject writes after thaw"
            );
            // Verify Unmapped page rejects reads.
            assert!(
                mem.read_bytes(0x14000, &mut buf).is_err(),
                "Unmapped page must reject reads after thaw"
            );
            return CapOutcome::Ready(vec![77]);
        }
        CapOutcome::Ready(vec![0])
    }
}

#[test]
fn durable_pagemap_grown_ro_unmapped_and_backed_2628() {
    let (m, digest) = parse_durable(
        r#"
memory 17 shadow 32768 65536
func () -> (i64) {
block 0 () {
  vh = i32.const 1
  v0 = call.cap 101 0 () -> (i64) vh ()
  v1 = call.cap 101 1 () -> (i64) vh ()
  vsum = i64.add v0 v1
  return vsum
}
}
"#,
    );

    for (src_label, src_mode, src_clif) in all_modes() {
        let setup = Arc::new(PageMapSetupCap {
            ctl: Mutex::new(None),
            freeze_now: AtomicBool::new(true),
            check_after_thaw: false,
        });
        let setup_cb = Arc::clone(&setup);
        let cfg = RunConfig {
            mode: src_mode,
            reserved_size_log2: Some(18), // 256 KiB reservation so grow(256 KiB) fits
            module_digest: Some(digest),
            caps: setup,
            on_domain_created: Some(Arc::new(move |_id, ctl| {
                *setup_cb.ctl.lock().unwrap() = Some(ctl);
            })),
            ..RunConfig::default()
        };
        let out = run(compile_engine(&m, src_clif), 0, &[], cfg);
        let mut art = decode_runtime_artifact(
            out.snapshot
                .as_deref()
                .expect("expected snapshot after PageMap freeze"),
        )
        .expect("decode v56 artifact");
        assert_eq!(art.mapped_bytes, 262_144, "{src_label}: mapped_bytes");

        // Also inject a 64 KiB cut `SharedRegion` + `Backed` run at 0x30000 (pages 48..64,
        // 64 KiB-aligned for Linux 4K, macOS 16K, and Windows 64K `MapViewOfFile3` granularity)
        // to verify live Backed region restoration on thaw (`#2628` / `#2533`).
        let mut reg_bytes = vec![0u8; 65_536];
        reg_bytes[..9].copy_from_slice(b"BACKED_OK");
        art.regions.push(RegionSnap {
            id: 7,
            bytes: reg_bytes,
            sealed_write: false,
        });
        art.pages.retain(|p| !(48..64).contains(&p.page_idx));
        for i in 0..16u64 {
            art.pages.push(temen_snapshot::runtime::PageSnap {
                page_idx: 48 + i,
                state: temen_snapshot::runtime::PageSnapState::Backed {
                    region_idx: 0,
                    offset: i * 4096,
                    writable: true,
                },
            });
        }
        art.pages.sort_by_key(|p| p.page_idx);
        let bytes = encode_runtime_artifact(&art);

        // Thaw on every target engine (including cross-engine)!
        for (dst_label, dst_mode, dst_clif) in all_modes() {
            let check = Arc::new(PageMapSetupCap {
                ctl: Mutex::new(None),
                freeze_now: AtomicBool::new(false),
                check_after_thaw: true,
            });
            let cfg = RunConfig {
                mode: dst_mode,
                reserved_size_log2: Some(18),
                caps: check,
                ..RunConfig::default()
            };
            let thawed = thaw(compile_engine(&m, dst_clif), digest, 0, &bytes, cfg)
                .unwrap_or_else(|e| panic!("{src_label} -> {dst_label}: {e}"));
            assert_eq!(
                thawed.exit,
                ContextExit::Returned(vec![78]),
                "{src_label} -> {dst_label}: PageMap thaw check"
            );
            let mem = thawed.memory.expect("thawed memory");
            let mut backed_buf = [0u8; 9];
            mem.read_bytes(48 * 4096, &mut backed_buf)
                .expect("read backed page");
            assert_eq!(&backed_buf, b"BACKED_OK", "{src_label} -> {dst_label}");
        }
    }
}

#[test]
fn durable_serve_handler_uniform_slot_reentrant_and_eagain_2804() {
    // Bounded 2-slot shadow arena: [32768, 40960) with default stride 4096 => 2 slots total
    // (slot 0 = Root, slot 1 = 1 active ServeHandler).
    // Calling self-offer depth=1 uses slot 1 and returns cleanly (reusable across multiple calls!).
    // Calling self-offer depth=2 tries to allocate a 3rd slot -> returns `-EAGAIN` (-11) cleanly!
    let (m, _digest) = parse_durable(
        r#"
memory 17 shadow 32768 40960
type 0 (i64) -> (i64)
type 1 interface { reenter: 0 }
export 0 interface "self_reenter" 1 { 1 }
func () -> (i64) {
block 0 () {
  voffer = export.handle 0
  v1 = i64.const 1
  vr1 = call.import.dyn 1.reenter voffer (v1)
  vr2 = call.import.dyn 1.reenter voffer (v1)
  v2 = i64.const 2
  vr3 = call.import.dyn 1.reenter voffer (v2)
  vs1 = i64.add vr1 vr2
  vs2 = i64.add vs1 vr3
  return vs2
}
}
func (i64) -> (i64) {
block 0 (depth: i64) {
  v1 = i64.const 1
  vdone = i64.le_s depth v1
  br_if vdone 1 () 2 (depth)
}
block 1 () {
  v100 = i64.const 100
  return v100
}
block 2 (depth: i64) {
  voffer = export.handle 0
  v1 = i64.const 1
  vnext = i64.sub depth v1
  vr = call.import.dyn 1.reenter voffer (vnext)
  return vr
}
}
"#,
    );

    // Verify our declared ShadowArena really has exactly 2 slots.
    let sh = m.memory.as_ref().unwrap().shadow.unwrap();
    assert_eq!(sh.contexts(), 2);

    // Expected: vr1 = 100, vr2 = 100 (slot 1 freed & reused!), vr3 = -11 (-EAGAIN on 3rd slot!)
    // Total = 100 + 100 - 11 = 189.
    for (label, mode, clif) in all_modes() {
        let cfg = RunConfig {
            mode,
            ..RunConfig::default()
        };
        let out = run(compile_engine(&m, clif), 0, &[], cfg);
        assert_eq!(
            out.exit,
            ContextExit::Returned(vec![189]),
            "{label}: uniform ServeHandler slot reuse + bounded -EAGAIN (#2804)"
        );
    }
}

#[test]
fn durable_fibers_threads_budgets_and_untrusted_ceiling_2533() {
    // Root spawns a GuestFiber (`func 1`), resumes it once (gets yield 11), triggers freeze via
    // host cap while the fiber is suspended, thaws on every engine, resumes the SAME fiber handle
    // spilled in slot 0 (gets final return 22), and returns 11 + 22 + 21 = 54!
    let (m, digest) = parse_durable(
        r#"
memory 17 shadow 32768 65536
func () -> (i64) {
block 0 () {
  vf = ref.func 1
  v10 = i64.const 10
  vh = cont.new vf v10
  v1 = i64.const 1
  vs1, vy1 = cont.resume vh v1
  vcap = i32.const 1
  vc = call.cap 102 0 (i64) -> (i64) vcap (vy1)
  v2 = i64.const 2
  vs2, vy2 = cont.resume vh v2
  vsum1 = i64.add vy1 vy2
  vsum2 = i64.add vsum1 vc
  return vsum2
}
}
func (i64, i64) -> (i64) {
block 0 (a0: i64, a1: i64) {
  vfirst = i64.add a0 a1
  vnext = suspend vfirst
  v20 = i64.const 20
  vfin = i64.add v20 vnext
  return vfin
}
}
"#,
    );

    // Freeze on Bytecode Cooperative and Cranelift, then thaw on all engines!
    for (src_label, src_mode, src_clif) in all_modes() {
        let cap = FreezeOnFirstCallCap::new(true);
        let cap_cb = Arc::clone(&cap);
        let cfg = RunConfig {
            mode: src_mode,
            limits: Limits {
                mem: 2 * 1024 * 1024,
                fuel: 1_000_000,
                tasks: 16,
                lanes: 4,
            },
            module_digest: Some(digest),
            caps: cap,
            on_domain_created: Some(Arc::new(move |_id, ctl| {
                *cap_cb.ctl.lock().unwrap() = Some(ctl);
            })),
            ..RunConfig::default()
        };
        let out = run(compile_engine(&m, src_clif), 0, &[], cfg);
        let snap = out
            .snapshot
            .unwrap_or_else(|| panic!("{src_label}: expected fiber freeze snapshot"));
        let mut art = decode_runtime_artifact(&snap).expect("decode v56 fiber artifact");
        assert_eq!(art.fibers.len(), 1, "{src_label}: captured 1 live fiber");
        assert!(
            !art.budgets.is_empty(),
            "{src_label}: captured 3-dim BudgetTree"
        );

        // Add cut-internal pipe buffer (`#2533`) and verify codec preserves it.
        art.pipes.push(PipeSnap {
            id: 42,
            cap: 4096,
            buffered: b"in-flight-pipe".to_vec(),
            read_closed: false,
            write_closed: false,
        });
        let snap_with_pipe = encode_runtime_artifact(&art);
        let decoded = decode_runtime_artifact(&snap_with_pipe).expect("re-decode with pipe");
        assert_eq!(decoded.pipes.len(), 1);
        assert_eq!(decoded.pipes[0].buffered, b"in-flight-pipe");

        // Invariant 3 (`#3100`): untrusted snapshot claiming a higher memory ceiling than the
        // host grants MUST be refused on thaw!
        let mut forged = art.clone();
        forged.budgets[0].mem_cap = 16 * 1024 * 1024;
        let forged_bytes = encode_runtime_artifact(&forged);
        let refused = thaw(
            compile_engine(&m, false),
            digest,
            0,
            &forged_bytes,
            RunConfig {
                limits: Limits {
                    mem: 2 * 1024 * 1024,
                    fuel: 1_000_000,
                    tasks: 16,
                    lanes: 4,
                },
                ..RunConfig::default()
            },
        )
        .err()
        .expect("forged budget ceiling must be refused");
        assert!(
            matches!(refused, RuntimeSnapshotError::BudgetRefused(_)),
            "{src_label}: expected BudgetRefused, got {refused:?}"
        );

        // Legitimate thaw succeeds on every engine (including cross-engine)!
        // Expected: vy1 = 10 + 1 = 11; vc = 11 + 0 + 10 = 21; vy2 = 20 + 2 = 22; total = 11 + 22 + 21 = 54.
        for (dst_label, dst_mode, dst_clif) in all_modes() {
            let cap = FreezeOnFirstCallCap::new(false);
            let cfg = RunConfig {
                mode: dst_mode,
                limits: Limits {
                    mem: 2 * 1024 * 1024,
                    fuel: 1_000_000,
                    tasks: 16,
                    lanes: 4,
                },
                caps: cap,
                ..RunConfig::default()
            };
            let thawed = thaw(
                compile_engine(&m, dst_clif),
                digest,
                0,
                &snap_with_pipe,
                cfg,
            )
            .unwrap_or_else(|e| panic!("{src_label} -> {dst_label}: {e}"));
            assert_eq!(
                thawed.exit,
                ContextExit::Returned(vec![54]),
                "{src_label} -> {dst_label}: thawed fiber result mismatch"
            );
        }
    }
}

#[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
#[test]
fn cranelift_durable_fork_and_dwarf_gdb_registration() {
    // 1. Cranelift durable `fork()` (`#3203`):
    //    - Writes 123 to [81920] (outside shadow arena [32768, 65536)).
    //    - Calls cap op 0 -> `CapResult::CloneDomain`!
    //    - Child (returns 0): writes 999 to [81920], signals completion via cap op 1(999), returns 0.
    //    - Parent (returns pid > 0): waits for child via cap op 2, reads [81920] (still 123!), returns 123 + pid.
    let (m, _digest) = parse_durable(
        r#"
memory 17 shadow 32768 65536
func () -> (i64) {
block 0 () {
  vp = i64.const 81920
  v123 = i64.const 123
  i64.store vp v123
  vh = i32.const 1
  vpid = call.cap 200 0 () -> (i64) vh ()
  v0 = i64.const 0
  vis_child = i64.eq vpid v0
  br_if vis_child 1 () 2 (vpid)
}
block 1 () {
  vp = i64.const 81920
  v999 = i64.const 999
  i64.store vp v999
  vgot = i64.load vp
  vh = i32.const 1
  vr = call.cap 200 1 (i64) -> (i64) vh (vgot)
  return vr
}
block 2 (vpid: i64) {
  vh = i32.const 1
  vw = call.cap 200 2 () -> (i64) vh ()
  vp = i64.const 81920
  vpriv = i64.load vp
  vsum = i64.add vpriv vpid
  return vsum
}
}
"#,
    );

    struct ForkTestCap {
        child_observed: Arc<AtomicU32>,
        waits: Arc<Mutex<Option<Arc<WaitIndex>>>>,
    }

    impl CapHandler for ForkTestCap {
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
            if op == 1 {
                let v = args.first().copied().unwrap_or(0) as u32;
                self.child_observed.store(v, Ordering::Release);
                if let Some(ref w) = *self.waits.lock().unwrap() {
                    w.notify_all(
                        temen_kernel::WaitKey::Object(temen_kernel::WaitableId(20001)),
                        temen_kernel::WakeReason::Ready,
                    );
                }
                return CapOutcome::Ready(vec![0]);
            }
            if op == 2 {
                if self.child_observed.load(Ordering::Acquire) != 0 {
                    return CapOutcome::Ready(vec![0]);
                }
                return CapOutcome::Park {
                    key: temen_kernel::WaitKey::Object(temen_kernel::WaitableId(20001)),
                    deadline: None,
                    interruptible: true,
                };
            }
            CapOutcome::Ready(vec![0])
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
        ) -> CapResult {
            if op == 0 {
                let child_obs = Arc::clone(&self.child_observed);
                let waits_slot = Arc::clone(&self.waits);
                return CapResult::CloneDomain(Box::new(CloneDomainPlan {
                    child_pid: Some(7),
                    fork_factory: Box::new(move |_pid, _did, _ctl, waits: Arc<WaitIndex>| {
                        *waits_slot.lock().unwrap() = Some(waits);
                        Some(ForkedTwin {
                            hooks: Arc::new(NoopLifecycleHooks),
                            caps: Arc::new(ForkTestCap {
                                child_observed: child_obs,
                                waits: waits_slot,
                            }),
                            abandon: None,
                        })
                    }),
                }));
            }
            CapResult::Kernel(self.call(domain, ctx, handle, type_id, op, args, mem))
        }
    }

    let child_obs = Arc::new(AtomicU32::new(0));
    let waits = Arc::new(Mutex::new(None));
    let cfg = RunConfig {
        mode: RunMode::Parallel,
        caps: Arc::new(ForkTestCap {
            child_observed: Arc::clone(&child_obs),
            waits,
        }),
        ..RunConfig::default()
    };
    let out = run(compile_engine(&m, true), 0, &[], cfg);
    assert_eq!(
        out.exit,
        ContextExit::Returned(vec![130]),
        "Cranelift durable fork: parent saw private 123 + child_pid 7 = 130"
    );
    assert_eq!(
        child_obs.load(Ordering::Acquire),
        999,
        "Cranelift durable fork: child ran independently and wrote 999"
    );

    // 2. Cranelift DWARF + GDB JIT registration (`#3203`):
    let mut dbg_mod = temen_text::parse_module(
        r#"
memory 16
func (i64) -> (i64) {
block 0 (x: i64) {
  v1 = i64.const 1
  v2 = i64.add x v1
  return v2
}
}
"#,
    )
    .expect("parse dbg module");
    let mut di = temen_ir::DebugInfo::default();
    di.files.push("demo.nim".to_string());
    di.locs.push(temen_ir::Loc {
        func: 0,
        block: 0,
        inst: 0,
        file: 0,
        line: 10,
        col: 3,
    });
    di.locs.push(temen_ir::Loc {
        func: 0,
        block: 0,
        inst: 1,
        file: 0,
        line: 11,
        col: 3,
    });
    dbg_mod.debug_info = Some(di);
    temen_verify::verify_module(&dbg_mod).expect("verify dbg module");

    let eng = compile_engine(&dbg_mod, true);
    let elf = eng.elf_object();
    assert!(elf.len() > 64, "ELF64 object must be non-empty");
    assert_eq!(&elf[..4], b"\x7fELF", "valid ELF64 magic");
    let elf_str = String::from_utf8_lossy(&elf);
    assert!(elf_str.contains(".debug_info"), "ELF contains .debug_info");
    assert!(elf_str.contains(".debug_line"), "ELF contains .debug_line");
    assert!(
        elf_str.contains(".debug_frame"),
        "ELF contains .debug_frame"
    );
    assert!(elf_str.contains(".symtab"), "ELF contains .symtab");

    let reg = eng
        .register_with_gdb()
        .expect("register_with_gdb returns guard");
    drop(reg);
}

#[test]
fn durable_parked_thread_freeze_thaw_and_join_2533() {
    // Root spawns a worker thread (`func 1(100, 0)`):
    // - Worker stores `1` to `[81920]` (signaling ready), notifies `[81920]`, then parks on
    //   `atomic.wait [81924] == 0`.
    // - Root waits until `[81920] != 0`, triggers freeze via host cap (freezing BOTH Root in
    //   slot 0 and the parked worker thread in slot 1!), then on thaw stores `77` to `[81924]`,
    //   notifies `[81924]`, and joins the worker thread.
    // - Worker reads `[81924]` (77), returns `100 + 77 = 177`!
    // - Root returns `worker_ret (177) + cap_res (10) = 187`.
    let (m, digest) = parse_durable(
        r#"
memory 17 shadow 32768 65536
func () -> (i64) {
block 0 () {
  v100 = i64.const 100
  v0 = i64.const 0
  vth = thread.spawn 1 v100 v0
  vready = i64.const 81920
  v0_32 = i32.const 0
  vm1 = i64.const -1
  vw = i32.atomic.wait vready v0_32 vm1
  vcap = i32.const 1
  vc = call.cap 103 0 (i64) -> (i64) vcap (v0)
  vgo = i64.const 81924
  v77 = i32.const 77
  i32.atomic.store vgo v77
  v1 = i32.const 1
  vn = atomic.notify vgo v1
  vst, vtr = thread.join vth
  vsum = i64.add vtr vc
  return vsum
}
}
func (i64, i64) -> (i64) {
block 0 (va: i64, vb: i64) {
  vready = i64.const 81920
  v1 = i32.const 1
  i32.atomic.store vready v1
  vn = atomic.notify vready v1
  vgo = i64.const 81924
  v0_32 = i32.const 0
  vm1 = i64.const -1
  vw = i32.atomic.wait vgo v0_32 vm1
  vval32 = i32.atomic.load vgo
  vval = i64.extend_i32_u vval32
  vout = i64.add va vval
  return vout
}
}
"#,
    );

    for (src_label, src_mode, src_clif) in all_modes() {
        let cap = FreezeOnFirstCallCap::new(true);
        let cap_cb = Arc::clone(&cap);
        let cfg = RunConfig {
            mode: src_mode,
            module_digest: Some(digest),
            caps: cap,
            on_domain_created: Some(Arc::new(move |_id, ctl| {
                *cap_cb.ctl.lock().unwrap() = Some(ctl);
            })),
            ..RunConfig::default()
        };
        let out = run(compile_engine(&m, src_clif), 0, &[], cfg);
        let snap = out
            .snapshot
            .unwrap_or_else(|| panic!("{src_label}: expected thread freeze snapshot"));
        let art = decode_runtime_artifact(&snap).expect("decode v56 thread artifact");
        assert_eq!(
            art.threads.len(),
            1,
            "{src_label}: captured 1 live parked thread"
        );

        for (dst_label, dst_mode, dst_clif) in all_modes() {
            let cap = FreezeOnFirstCallCap::new(false);
            let cfg = RunConfig {
                mode: dst_mode,
                caps: cap,
                ..RunConfig::default()
            };
            let thawed = thaw(compile_engine(&m, dst_clif), digest, 0, &snap, cfg)
                .unwrap_or_else(|e| panic!("{src_label} -> {dst_label}: {e}"));
            assert_eq!(
                thawed.exit,
                ContextExit::Returned(vec![187]),
                "{src_label} -> {dst_label}: thawed parked thread + join mismatch"
            );
        }
    }
}

#[test]
fn shadow_arena_geometry_sanity() {
    let sh = ShadowArena {
        base: 32768,
        end: 65536,
        stride: 8192,
    };
    assert_eq!(sh.contexts(), 4);
}

/// #2940 — guest linear memory writes to the shadow `freeze_word` cannot spoof a durable freeze
/// (even when followed by an innocent host `CapHandler` call), and overwriting `freeze_word` back
/// to `STATE_NORMAL` after a host-authorized freeze cannot undo the latched freeze verdict.
#[test]
fn durable_guest_cannot_spoof_freeze_or_clear_real_freeze_2940() {
    let (m, digest) = parse_durable(
        r#"
memory 17 shadow 32768 65536
func (i64, i64) -> (i64) {
block 0 (vfw: i64, vmode: i64) {
  vz = i64.eqz vmode
  br_if vz 1(vfw) 2(vfw)
}
block 1 (vfw: i64) {
  vone = i32.const 1
  i32.store vfw vone
  vh = i32.const 1
  vx = i64.const 5
  vc = call.cap 100 0 (i64) -> (i64) vh (vx)
  return vc
}
block 2 (vfw: i64) {
  vh = i32.const 1
  vx = i64.const 5
  vc = call.cap 100 0 (i64) -> (i64) vh (vx)
  vzero = i32.const 0
  i32.store vfw vzero
  return vc
}
}
"#,
    );
    let fw_off = m
        .memory
        .as_ref()
        .and_then(|d| d.shadow)
        .expect("durable shadow arena")
        .freeze_word()
        .expect("freeze word") as i64;

    // Part A: rogue guest writes STATE_UNWINDING (1) with NO host freeze authorized.
    for (label, mode, clif) in all_modes() {
        let cap = FreezeOnFirstCallCap::new(false);
        let cfg = RunConfig {
            mode,
            module_digest: Some(digest),
            caps: cap,
            ..RunConfig::default()
        };
        let out = run(compile_engine(&m, clif), 0, &[fw_off, 0], cfg);
        assert!(
            out.snapshot.is_none(),
            "{label}: guest write to freeze_word must not spoof a host freeze snapshot (#2940)"
        );
        assert!(
            matches!(out.exit, ContextExit::Returned(_)),
            "{label}: expected normal completion, got {:?}",
            out.exit
        );
    }

    // Part B: host triggers a genuine freeze, and a concurrent writer clears freeze_word back to
    // STATE_NORMAL (0) before root finishes unwinding: the latched host verdict still captures.
    for (label, mode, clif) in all_modes() {
        let cap = FreezeOnFirstCallCap::new(true);
        let cap_cb = Arc::clone(&cap);
        let cfg = RunConfig {
            mode,
            module_digest: Some(digest),
            caps: cap,
            on_domain_created: Some(Arc::new(move |_id, ctl| {
                *cap_cb.ctl.lock().unwrap() = Some(ctl);
            })),
            ..RunConfig::default()
        };
        let out = run(compile_engine(&m, clif), 0, &[fw_off, 1], cfg);
        assert!(
            out.snapshot.is_some(),
            "{label}: host-authorized freeze must remain latched even if freeze_word is cleared (#2940)"
        );
    }
}

/// #3038 — under Cranelift freeze teardown, a concurrent sibling thread that spawns a grandchild
/// while `STATE_UNWINDING` is active pushes to `deferred_freeze_threads` and unwinds without
/// draining it; the teardown fixpoint loop must drain and capture that grandchild so thaw joins
/// both threads cleanly.
#[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
#[test]
fn durable_concurrent_grandchild_spawn_during_cranelift_freeze_3038() {
    let fw_off = ShadowArena::new(32768, 98304)
        .freeze_word()
        .expect("freeze word");
    let src = format!(
        r#"
memory 18 shadow 32768 98304
func () -> (i64) {{
block 0 () {{
  vfw = i64.const {fw_off}
  vz = i64.const 0
  vth = thread.spawn 1 vfw vz
  vready = i64.const 102400
  v0_32 = i32.const 0
  vm1 = i64.const -1
  vw = i32.atomic.wait vready v0_32 vm1
  vh = i32.const 1
  vc = call.cap 100 0 (i64) -> (i64) vh (vz)
  vst, vtr = thread.join vth
  vsum = i64.add vtr vc
  return vsum
}}
}}
func (i64, i64) -> (i64) {{
block 0 (vfw: i64, vunused: i64) {{
  vready = i64.const 102400
  v1 = i32.const 1
  i32.atomic.store vready v1
  vn = atomic.notify vready v1
  call 3 (vfw)
  v333 = i64.const 333
  vz = i64.const 0
  vg = thread.spawn 2 v333 vz
  vh = i32.const 1
  vc1 = call.cap 100 2 (i64) -> (i64) vh (vz)
  vgst, vgv = thread.join vg
  vout = i64.add vgv vc1
  return vout
}}
}}
func (i64, i64) -> (i64) {{
block 0 (va: i64, vb: i64) {{
  vh = i32.const 1
  vc2 = call.cap 100 1 (i64) -> (i64) vh (va)
  return vc2
}}
}}
func (i64) -> () {{
block 0 (vfw: i64) {{
  br 1(vfw)
}}
block 1 (vfw: i64) {{
  vs = i32.atomic.load vfw
  vone = i32.const 1
  vis = i32.eq vs vone
  br_if vis 2() 1(vfw)
}}
block 2 () {{
  return
}}
}}
"#
    );
    let (m, digest) = parse_durable(&src);

    let cap = FreezeOnFirstCallCap::new(true);
    let cap_cb = Arc::clone(&cap);
    let cfg = RunConfig {
        mode: RunMode::Parallel,
        module_digest: Some(digest),
        caps: cap,
        on_domain_created: Some(Arc::new(move |_id, ctl| {
            *cap_cb.ctl.lock().unwrap() = Some(ctl);
        })),
        ..RunConfig::default()
    };
    let out = run(compile_engine(&m, true), 0, &[], cfg);
    let snap = out.snapshot.expect("expected Cranelift freeze snapshot");
    let art = decode_runtime_artifact(&snap).expect("decode artifact");
    assert_eq!(
        art.threads.len(),
        2,
        "#3038: both child thread and its concurrent unwinding grandchild must be captured"
    );

    // Thaw onto both Cranelift and Bytecode:
    // - grandchild returns vc2 = 333 + 1 + 10 = 344
    // - child returns vgv (344) + vc1 (0 + 2 + 10 = 12) = 356
    // - root returns vtr (356) + vc (0 + 0 + 10 = 10) = 366.
    for (dst_label, dst_mode, dst_clif) in all_modes() {
        let cap = FreezeOnFirstCallCap::new(false);
        let cfg = RunConfig {
            mode: dst_mode,
            caps: cap,
            ..RunConfig::default()
        };
        let thawed = thaw(compile_engine(&m, dst_clif), digest, 0, &snap, cfg)
            .unwrap_or_else(|e| panic!("thaw -> {dst_label}: {e}"));
        assert_eq!(
            thawed.exit,
            ContextExit::Returned(vec![366]),
            "#3038: thawed grandchild + child join mismatch on {dst_label}"
        );
    }
}

/// #3055 — a completed, unjoined child thread survives freeze -> thaw -> freeze -> thaw without
/// losing its exit value to `-EBADF`.
#[test]
fn durable_completed_unjoined_thread_survives_double_freeze_3055() {
    let (m, digest) = parse_durable(
        r#"
memory 17 shadow 32768 65536
func () -> (i64) {
block 0 () {
  v77 = i64.const 77
  vz = i64.const 0
  vth = thread.spawn 1 v77 vz
  vdone = i64.const 102400
  v0_32 = i32.const 0
  vm1 = i64.const -1
  vw = i32.atomic.wait vdone v0_32 vm1
  vh = i32.const 1
  vc1 = call.cap 100 0 (i64) -> (i64) vh (vz)
  vc2 = call.cap 100 1 (i64) -> (i64) vh (vz)
  vst, vtr = thread.join vth
  vsum1 = i64.add vtr vc1
  vsum2 = i64.add vsum1 vc2
  return vsum2
}
}
func (i64, i64) -> (i64) {
block 0 (va: i64, vb: i64) {
  vdone = i64.const 102400
  v1 = i32.const 1
  i32.atomic.store vdone v1
  vn = atomic.notify vdone v1
  return va
}
}
"#,
    );

    for (label, mode, clif) in all_modes() {
        // Freeze #1 at cap op 0.
        let cap1 = FreezeOnFirstCallCap::new(true);
        let cap1_cb = Arc::clone(&cap1);
        let cfg1 = RunConfig {
            mode,
            module_digest: Some(digest),
            caps: cap1,
            on_domain_created: Some(Arc::new(move |_id, ctl| {
                *cap1_cb.ctl.lock().unwrap() = Some(ctl);
            })),
            ..RunConfig::default()
        };
        let out1 = run(compile_engine(&m, clif), 0, &[], cfg1);
        let snap1 = out1
            .snapshot
            .unwrap_or_else(|| panic!("{label}: expected freeze #1 snapshot"));

        // Thaw #1 and immediately freeze #2 at cap op 1 BEFORE `thread.join`.
        let cap2 = FreezeOnFirstCallCap::new(true);
        let cap2_cb = Arc::clone(&cap2);
        let cfg2 = RunConfig {
            mode,
            module_digest: Some(digest),
            caps: cap2,
            on_domain_created: Some(Arc::new(move |_id, ctl| {
                *cap2_cb.ctl.lock().unwrap() = Some(ctl);
            })),
            ..RunConfig::default()
        };
        let out2 = thaw(compile_engine(&m, clif), digest, 0, &snap1, cfg2)
            .unwrap_or_else(|e| panic!("{label}: thaw #1 failed: {e}"));
        let snap2 = out2
            .snapshot
            .unwrap_or_else(|| panic!("{label}: expected freeze #2 snapshot"));
        let art2 = decode_runtime_artifact(&snap2).expect("decode artifact #2");
        assert_eq!(
            art2.threads.len(),
            1,
            "{label}: completed unjoined thread must still be recorded in freeze #2 (#3055)"
        );
        assert!(
            art2.threads[0].completed.is_some(),
            "{label}: thread should be completed before freeze #2 (#3055)"
        );

        // Thaw #2 and verify `thread.join` returns 77 (+ vc1=10 + vc2=11 = 98).
        let cap3 = FreezeOnFirstCallCap::new(false);
        let cfg3 = RunConfig {
            mode,
            caps: cap3,
            ..RunConfig::default()
        };
        let out3 = thaw(compile_engine(&m, clif), digest, 0, &snap2, cfg3)
            .unwrap_or_else(|e| panic!("{label}: thaw #2 failed: {e}"));
        assert_eq!(
            out3.exit,
            ContextExit::Returned(vec![98]),
            "{label}: completed unjoined thread must survive double freeze (#3055)"
        );
    }
}

/// #3101 — in a durable run with an 11-context shadow arena (1 root + 10 fiber slots), creating
/// 10 live fibers succeeds, creating the 11th live fiber traps `Trap::FiberFault` on every engine,
/// and finishing one fiber frees its slot for reuse.
#[test]
fn durable_eleventh_live_fiber_faults_and_reuse_matches_all_engines_3101() {
    // 11 contexts * DEFAULT_SHADOW_STRIDE (4096) = 45056 bytes: [32768, 77824).
    let (m, _digest) = parse_durable(
        r#"
memory 17 shadow 32768 77824
func (i64, i64) -> (i64) {
block 0 (vn: i64, vrecycle: i64) {
  vz = i64.const 0
  vlast = i64.const 0
  br 1(vz, vn, vrecycle, vlast)
}
block 1 (vi: i64, vn: i64, vrecycle: i64, vlast: i64) {
  vdone = i64.ge_u vi vn
  br_if vdone 3(vi, vrecycle, vlast) 2(vi, vn, vrecycle)
}
block 2 (vi: i64, vn: i64, vrecycle: i64) {
  vf = ref.func 1
  vsp = i64.const 114688
  vk = cont.new vf vsp
  vone = i64.const 1
  vj = i64.add vi vone
  br 1(vj, vn, vrecycle, vk)
}
block 3 (vcount: i64, vrecycle: i64, vlast: i64) {
  vno = i64.eqz vrecycle
  br_if vno 5(vcount) 4(vcount, vlast)
}
block 4 (vcount: i64, vlast: i64) {
  vz = i64.const 0
  vs, vv = cont.resume vlast vz
  vf = ref.func 1
  vsp = i64.const 114688
  vk2 = cont.new vf vsp
  vone = i64.const 1
  vtot = i64.add vcount vone
  br 5(vtot)
}
block 5 (vr: i64) {
  return vr
}
}
func (i64, i64) -> (i64) {
block 0 (vsp: i64, varg: i64) {
  v42 = i64.const 42
  return v42
}
}
"#,
    );
    assert_eq!(
        m.memory.as_ref().and_then(|d| d.shadow).unwrap().contexts(),
        11
    );

    for (label, mode, clif) in all_modes() {
        let out10 = run(
            compile_engine(&m, clif),
            0,
            &[10, 0],
            RunConfig {
                mode,
                ..RunConfig::default()
            },
        );
        assert_eq!(
            out10.exit,
            ContextExit::Returned(vec![10]),
            "{label}: 10 live fibers fit in 11-context arena"
        );

        let out11 = run(
            compile_engine(&m, clif),
            0,
            &[11, 0],
            RunConfig {
                mode,
                ..RunConfig::default()
            },
        );
        assert_eq!(
            out11.exit,
            ContextExit::Trapped(temen_kernel::Trap::FiberFault),
            "{label}: 11th live fiber must trap FiberFault (#3101)"
        );

        let out_reuse = run(
            compile_engine(&m, clif),
            0,
            &[10, 1],
            RunConfig {
                mode,
                ..RunConfig::default()
            },
        );
        assert_eq!(
            out_reuse.exit,
            ContextExit::Returned(vec![11]),
            "{label}: finishing 1 of 10 live fibers frees its durable slot for an 11th"
        );
    }
}
