//! Stage 3b-0: Comprehensive end-to-end tests for runtime capabilities in `temen-runtime`:
//! - `AddressSpace` (ops `0..=5`, `sub` attenuation, `vm_map`/`vm_unmap`/`vm_protect`/`vm_page_size`
//!   auto-binding, `ShadowArena` fencing, `-EEXIST` over `SharedRegion`, zero-fill on remap, budget)
//! - `SharedRegion` / `RegionPost` (ops `0..=6` + `5, 7`, live aliasing, canonical `futex_key`,
//!   `SpawnRec.region`/`child_off` pre-mapping across domains)
//! - `FreezeAuthority` + `Attestation` (`CAP_SELF` op 4) + durable detached-spawn admission
//!   (`-ENOEXEC` / `-EPERM` / admitted)
//! - `CAP_SELF` parity (`provenance` op 5, `pipe` op 16, `schema` op 18, op 1 OOB -> `Malformed`,
//!   op 7 dead/forged -> `-EBADF`)
//! - `Blocking` (op 0 offload thread, `GuestFiber` `FIBER_PARKED`, freeze-landed `STATE_UNWINDING`
//!   -> `Trap::ThreadFault`, and non-durable snapshot refusal)
//! - Durable `SharedRegion` live re-aliasing across engines (Bytecode <-> Cranelift), handle
//!   persistence (`AddressSpace`/`FreezeAuthority`/`SharedRegion`/`PipeEnd`), R4 cut-closure, and
//!   thaw budget ceiling refusal (`#3100`).

use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{Arc, Mutex};

use temen_ir::{errno, Data, Module, SpawnRec};
use temen_kernel::{
    CapOutcome, ContextExit, ContextId, DomainControl, DomainId, GuestMem, Limits, Trap,
};
use temen_runtime::{
    compile_bytecode, module_digest, run, run_module, thaw, CapHandler, CapRouter, Engine,
    GrantKind, InitialGrant, RunConfig, RunMode, Runtime, RuntimeSnapshotError,
};

#[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
use temen_runtime::{compile_cranelift, run_cranelift};

fn parse(src: &str) -> Module {
    let m = temen_text::parse_module(src).unwrap_or_else(|e| panic!("parse failed: {e:?}\n{src}"));
    temen_verify::verify_module(&m).unwrap_or_else(|e| panic!("verify failed: {e:?}\n{src}"));
    m
}

fn parse_durable(src: &str) -> (Module, [u8; 32]) {
    let m = parse(src);
    let digest = module_digest(&m);
    (m, digest)
}

fn push_str(m: &mut Module, offset: u64, s: &[u8]) {
    m.data.push(Data {
        offset,
        readonly: false,
        bytes: s.to_vec(),
    });
}

fn read_i64(out: &temen_runtime::RunOutput, addr: u64) -> i64 {
    let mem = out.memory.as_ref().expect("run has guest memory");
    let mut b = [0u8; 8];
    mem.read_bytes(addr, &mut b)
        .expect("read_i64 from guest mem");
    i64::from_le_bytes(b)
}

fn read_bytes(out: &temen_runtime::RunOutput, addr: u64, len: usize) -> Vec<u8> {
    let mem = out.memory.as_ref().expect("run has guest memory");
    let mut b = vec![0u8; len];
    mem.read_bytes(addr, &mut b)
        .expect("read_bytes from guest mem");
    b
}

fn compile_for(m: &Module, cranelift: bool) -> Engine {
    if cranelift {
        #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
        {
            return compile_cranelift(m).expect("compile cranelift");
        }
        #[cfg(not(all(feature = "cranelift", not(target_family = "wasm"))))]
        unreachable!("cranelift unavailable on this target");
    }
    compile_bytecode(m).expect("compile bytecode")
}

fn run_all_engines(
    m: &Module,
    args: &[i64],
    make_cfg: impl Fn(RunMode, bool) -> RunConfig,
    check: impl Fn(&str, &temen_runtime::RunOutput),
) {
    let bc = compile_bytecode(m).expect("compile bytecode");
    for mode in [RunMode::Cooperative, RunMode::Parallel] {
        let out = run(bc.clone(), 0, args, make_cfg(mode, false));
        check(&format!("Bytecode({mode:?})"), &out);
    }
    #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
    {
        let out =
            run_cranelift(m, 0, args, make_cfg(RunMode::Parallel, true)).expect("run cranelift");
        check("Cranelift", &out);
    }
}

struct FreezeOnCallCap {
    ctl: Mutex<Option<DomainControl>>,
    armed: AtomicBool,
    calls: AtomicU32,
}

impl FreezeOnCallCap {
    fn new(armed: bool) -> Arc<Self> {
        Arc::new(Self {
            ctl: Mutex::new(None),
            armed: AtomicBool::new(armed),
            calls: AtomicU32::new(0),
        })
    }
}

impl CapHandler for FreezeOnCallCap {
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
        let n = self.calls.fetch_add(1, Ordering::AcqRel);
        if n == 0 && self.armed.swap(false, Ordering::AcqRel) {
            if let Some(ref ctl) = *self.ctl.lock().unwrap() {
                ctl.trigger_freeze();
            }
        }
        CapOutcome::Ready(vec![0])
    }
}

// -----------------------------------------------------------------------------
// 1. AddressSpace ops 0..=5, vm_* import auto-binding, sub attenuation,
//    ShadowArena fencing, -EEXIST over SharedRegion, zero-fill on remap, budget.
// -----------------------------------------------------------------------------

#[test]
fn address_space_ops_sub_shadow_fencing_eexist_and_budget_refund() {
    let mut m = parse(
        r#"
memory 18
import 0 "vm_map" (i64, i64, i32) -> (i64)
import 1 "vm_unmap" (i64, i64) -> (i64)
import 2 "vm_protect" (i64, i64, i32) -> (i64)
import 3 "vm_page_size" () -> (i64)

func () -> (i64) {
block 0 () {
  vh0 = i32.const 0
  vp_mem = i64.const 28672
  vl_mem = i64.const 6
  vmh = call.cap 4294967295 2 (i64, i64) -> (i32) vh0 (vp_mem, vl_mem)

  ; 1) page_size via cap op 3 and vm_page_size import must agree and be >= 4096
  vps_cap = call.cap 3 3 () -> (i64) vmh ()
  vps_imp = call.import 3 ()

  ; 2) vm_map(262144, 65536, RW) -> write 0x12345678 -> vm_unmap -> vm_map -> read 0 (zero-filled)
  vg = i64.const 262144
  v64k = i64.const 65536
  vrw = i32.const 3
  vr_map1 = call.import 0 (vg, v64k, vrw)
  vmagic = i64.const 305419896
  i64.store vg vmagic
  vread1 = i64.load vg
  vr_unmap = call.import 1 (vg, v64k)
  vr_map2 = call.import 0 (vg, v64k, vrw)
  vread2 = i64.load vg
  vro = i32.const 1
  vr_prot = call.import 2 (vg, v64k, vro)
  vread_ro = i64.load vg

  ; 3) create_region(65536) -> map SharedRegion at 524288 -> AddressSpace.map over it returns -EEXIST (-17)
  vz = i64.const 0
  vreg = call.cap 3 4 (i64) -> (i32) vmh (v64k)
  vsr_off = i64.const 524288
  vr_srmap = call.cap 4 0 (i64, i64, i64, i32) -> (i64) vreg (vsr_off, vz, v64k, vrw)
  vr_eexist = call.cap 3 0 (i64, i64, i32) -> (i64) vmh (vsr_off, v64k, vrw)
  ; Unmap and close region (op 4) -> refund budget so a second create_region(65536) succeeds
  vr_srunmap = call.cap 4 1 (i64, i64) -> (i64) vreg (vsr_off, v64k)
  vr_srclose = call.cap 4 4 () -> (i64) vreg ()
  vreg2 = call.cap 3 4 (i64) -> (i32) vmh (v64k)
  vr_srclose2 = call.cap 4 4 () -> (i64) vreg2 ()

  ; Write results at 16384 for inspection
  vo = i64.const 16384
  i64.store vo vps_cap offset=0
  i64.store vo vps_imp offset=8
  i64.store vo vr_map1 offset=16
  i64.store vo vread1 offset=24
  i64.store vo vr_unmap offset=32
  i64.store vo vr_map2 offset=40
  i64.store vo vread2 offset=48
  i64.store vo vr_prot offset=56
  i64.store vo vread_ro offset=64
  i64.store vo vr_srmap offset=104
  i64.store vo vr_eexist offset=112
  i64.store vo vr_srunmap offset=120
  i64.store vo vr_srclose offset=128
  vreg2_64 = i64.extend_i32_s vreg2
  i64.store vo vreg2_64 offset=136
  i64.store vo vr_srclose2 offset=144
  return vreg2_64
}
}
"#,
    );
    push_str(&mut m, 28672, b"memory");

    run_all_engines(
        &m,
        &[],
        |mode, _clif| RunConfig {
            mode,
            reserved_size_log2: Some(20), // 1 MiB reservation for growth + regions
            limits: Limits {
                // Only enough room for one 64 KiB region at a time on top of root window growth
                mem: 2 * 1024 * 1024,
                ..Limits::default()
            },
            initial_grants: vec![InitialGrant {
                name: "memory".into(),
                kind: GrantKind::AddressSpace {
                    base: 0,
                    size: u64::MAX,
                },
            }],
            ..RunConfig::default()
        },
        |label, out| {
            let ContextExit::Returned(ref vals) = out.exit else {
                panic!("{label}: unexpected exit {:?}", out.exit);
            };
            assert!(
                vals[0] >= 0,
                "{label}: second create_region handle should succeed"
            );
            let read = |off: u64| read_i64(out, 16384 + off);
            assert_eq!(read(0), read(8), "{label}: cap page_size == vm_page_size");
            assert!(read(0) >= 4096, "{label}: page_size >= 4096");
            assert_eq!(read(16), 0, "{label}: vm_map 1");
            assert_eq!(read(24), 0x1234_5678, "{label}: store/load in grown page");
            assert_eq!(read(32), 0, "{label}: vm_unmap");
            assert_eq!(read(40), 0, "{label}: vm_map 2");
            assert_eq!(read(48), 0, "{label}: zero-filled on remap");
            assert_eq!(read(56), 0, "{label}: vm_protect RO");
            assert_eq!(read(64), 0, "{label}: read RO page");
            assert_eq!(read(104), 0, "{label}: SharedRegion.map");
            assert_eq!(
                read(112),
                errno::EEXIST,
                "{label}: AddressSpace.map over SharedRegion -> -EEXIST"
            );
            assert_eq!(read(120), 0, "{label}: SharedRegion.unmap");
            assert_eq!(read(128), 0, "{label}: SharedRegion.close");
            assert!(read(136) >= 0, "{label}: second create_region handle");
            assert_eq!(read(144), 0, "{label}: second SharedRegion.close");
        },
    );

    // Budget enforcement: create_region exceeding Limits.mem returns -ENOMEM.
    let mut tiny = parse(
        r#"
memory 16
func () -> (i64) {
block 0 () {
  vh0 = i32.const 0
  vp = i64.const 28672
  vl = i64.const 6
  vmh = call.cap 4294967295 2 (i64, i64) -> (i32) vh0 (vp, vl)
  vbig = i64.const 262144
  vr = call.cap 3 4 (i64) -> (i32) vmh (vbig)
  vr64 = i64.extend_i32_s vr
  return vr64
}
}
"#,
    );
    push_str(&mut tiny, 28672, b"memory");
    let out = run_module(
        &tiny,
        0,
        &[],
        RunConfig {
            limits: Limits {
                mem: 65536,
                ..Limits::default()
            },
            initial_grants: vec![InitialGrant {
                name: "memory".into(),
                kind: GrantKind::AddressSpace {
                    base: 0,
                    size: u64::MAX,
                },
            }],
            ..RunConfig::default()
        },
    )
    .expect("run budget test");
    assert_eq!(
        out.exit,
        ContextExit::Returned(vec![errno::ENOMEM]),
        "create_region past Limits.mem must return -ENOMEM"
    );
}

// -----------------------------------------------------------------------------
// 2. SharedRegion aliasing, sub, protect, RegionPost, and canonical futex_key.
// -----------------------------------------------------------------------------

#[test]
fn shared_region_aliasing_canonical_futex_and_region_post() {
    // Main creates a 128 KiB SharedRegion, maps [0, 64 KiB) at win_a = 65536 and win_b = 131072,
    // writes through win_a and reads through win_b, creates a RegionPost and notifies it,
    // creates a sub-region [65536, 131072), spawns worker thread which writes 1 at win_b and
    // calls atomic.notify(win_b, 1) while main does i32.atomic.wait(win_a, 0, -1).
    let mut m = parse(
        r#"
memory 19
func () -> (i64) {
block 0 () {
  vh0 = i32.const 0
  vp = i64.const 28672
  vl = i64.const 6
  vmh = call.cap 4294967295 2 (i64, i64) -> (i32) vh0 (vp, vl)

  v128k = i64.const 131072
  v64k = i64.const 65536
  vreg = call.cap 3 4 (i64) -> (i32) vmh (v128k)
  vsz = call.cap 4 2 () -> (i64) vreg ()

  vwa = i64.const 65536
  vwb = i64.const 131072
  vz = i64.const 0
  vrw = i32.const 3
  vm1 = call.cap 4 0 (i64, i64, i64, i32) -> (i64) vreg (vwa, vz, v64k, vrw)
  vm2 = call.cap 4 0 (i64, i64, i64, i32) -> (i64) vreg (vwb, vz, v64k, vrw)

  ; Aliasing check at +8 bytes
  vwa8 = i64.const 65544
  vwb8 = i64.const 131080
  vpat = i64.const 987654321
  i64.store vwa8 vpat
  valias = i64.load vwb8

  ; RegionPost: create post(off=64, badge=0x55), signal() -> ORs badge at [win_a+64], increments seq at [win_a+72], then close (op 5)
  vpoff = i64.const 64
  vbadge = i64.const 85
  vpost = call.cap 4 5 (i64, i64) -> (i32) vreg (vpoff, vbadge)
  vpsig = call.cap 5 0 () -> (i64) vpost ()
  vpcls = call.cap 5 1 () -> (i64) vpost ()
  vseen_badge = i64.load vwa offset=64
  vseen_seq = i32.load vwa offset=72
  vseen_seq64 = i64.extend_i32_s vseen_seq

  ; SharedRegion.page_size (op 3) >= 4096, and close while still mapped returns -EBUSY (-16)
  vgran = call.cap 4 3 () -> (i64) vreg ()
  vbusy = call.cap 4 4 () -> (i64) vreg ()

  ; Canonical futex across two aliased virtual addresses (win_a vs win_b):
  ; Worker sets [win_b] = 1 and notifies win_b; main waits on [win_a] == 0.
  vth = thread.spawn 1 vwb vz
  vz32 = i32.const 0
  vinf = i64.const -1
  vw_res = i32.atomic.wait vwa vz32 vinf
  vfinal = i32.atomic.load vwa
  vjs, vjv = thread.join vth

  vo = i64.const 16384
  i64.store vo vsz offset=0
  i64.store vo vm1 offset=8
  i64.store vo vm2 offset=16
  i64.store vo valias offset=24
  i64.store vo vpsig offset=32
  i64.store vo vpcls offset=40
  i64.store vo vseen_badge offset=48
  i64.store vo vseen_seq64 offset=56
  i64.store vo vgran offset=64
  i64.store vo vbusy offset=72
  vfinal64 = i64.extend_i32_s vfinal
  i64.store vo vfinal64 offset=80
  return valias
}
}
func (i64, i64) -> (i64) {
block 0 (vwb: i64, vunused: i64) {
  v1 = i32.const 1
  i32.atomic.store vwb v1
  vn = atomic.notify vwb v1
  vz = i64.const 0
  return vz
}
}
"#,
    );
    push_str(&mut m, 28672, b"memory");

    run_all_engines(
        &m,
        &[],
        |mode, _clif| RunConfig {
            mode,
            initial_grants: vec![InitialGrant {
                name: "memory".into(),
                kind: GrantKind::AddressSpace {
                    base: 0,
                    size: u64::MAX,
                },
            }],
            ..RunConfig::default()
        },
        |label, out| {
            assert_eq!(
                out.exit,
                ContextExit::Returned(vec![987_654_321]),
                "{label}: unexpected exit"
            );
            let read = |off: u64| read_i64(out, 16384 + off);
            assert_eq!(read(0), 131_072, "{label}: region size");
            assert_eq!(read(8), 0, "{label}: map 1");
            assert_eq!(read(16), 0, "{label}: map 2");
            assert_eq!(read(24), 987_654_321, "{label}: live aliasing");
            assert_eq!(read(32), 0, "{label}: post signal");
            assert_eq!(read(40), 0, "{label}: post close");
            assert_eq!(read(48), 85, "{label}: post ORed badge");
            assert_eq!(read(56), 1, "{label}: post incremented seq");
            assert!(read(64) >= 4096, "{label}: region granularity >= 4096");
            assert_eq!(
                read(72),
                errno::EBUSY,
                "{label}: close while mapped -> -EBUSY"
            );
            assert_eq!(read(80), 1, "{label}: canonical futex across aliased pages");
        },
    );
}

// -----------------------------------------------------------------------------
// 3. SpawnRec pre-mapped SharedRegion + FreezeAuthority + CAP_SELF Attestation.
// -----------------------------------------------------------------------------

#[test]
fn spawn_rec_premap_shared_region_and_freeze_authority_attest() {
    // Child module: reads [65536] (pre-mapped SharedRegion), adds 1000, writes back to [65536],
    // also calls CAP_SELF op 4 (attest) and stores it at [65544], then returns attest.
    let child_plain = parse(
        r#"
memory 18
func () -> (i64) {
block 0 () {
  vh0 = i32.const 0
  vatt = call.cap 4294967294 0 () -> (i32) vh0 ()
  vp = i64.const 65536
  vv = i64.load vp
  v1000 = i64.const 1000
  vsum = i64.add vv v1000
  i64.store vp vsum
  vatt64 = i64.extend_i32_s vatt
  i64.store vp vatt64 offset=8
  return vatt64
}
}
"#,
    );
    let (child_durable, _) = parse_durable(
        r#"
memory 18
func () -> (i64) {
block 0 () {
  vh0 = i32.const 0
  vatt = call.cap 4294967294 0 () -> (i32) vh0 ()
  vp = i64.const 65536
  vv = i64.load vp
  v1000 = i64.const 1000
  vsum = i64.add vv v1000
  i64.store vp vsum
  vatt64 = i64.extend_i32_s vatt
  i64.store vp vatt64 offset=8
  return vatt64
}
}
"#,
    );

    // Non-durable parent spawns plain child with pre-mapped SharedRegion at child_off = 65536.
    let mut parent = parse(
        r#"
memory 18
func () -> (i64) {
block 0 () {
  vh0 = i32.const 0
  vp_m = i64.const 28672
  vl_m = i64.const 6
  vmh = call.cap 4294967295 2 (i64, i64) -> (i32) vh0 (vp_m, vl_m)
  vp_i = i64.const 28688
  vl_i = i64.const 4
  vih = call.cap 4294967295 2 (i64, i64) -> (i32) vh0 (vp_i, vl_i)
  vp_c = i64.const 28704
  vl_c = i64.const 5
  vch = call.cap 4294967295 2 (i64, i64) -> (i32) vh0 (vp_c, vl_c)
  vp_b = i64.const 28720
  vl_b = i64.const 6
  vbh = call.cap 4294967295 2 (i64, i64) -> (i32) vh0 (vp_b, vl_b)

  ; Create 64 KiB SharedRegion, map at 65536 in parent, write 42
  v64k = i64.const 65536
  vreg = call.cap 3 4 (i64) -> (i32) vmh (v64k)
  vz = i64.const 0
  vrw = i32.const 3
  vrm = call.cap 4 0 (i64, i64, i64, i32) -> (i64) vreg (v64k, vz, v64k, vrw)
  v42 = i64.const 42
  i64.store v64k v42

  ; Fill SpawnRec at 16384: pager=-1, modh=vch, budget=vbh, region=vreg, child_off=65536
  vrec = i64.const 16384
  vm1 = i32.const -1
  i32.store vrec vm1 offset=4
  i32.store vrec vch offset=8
  i32.store vrec vbh offset=12
  i32.store vrec vreg offset=48
  i64.store vrec v64k offset=56

  vcid = call.cap 6 0 (i64) -> (i32) vih (vrec)
  vst, vrv = call.cap 6 1 (i32) -> (i64, i64) vih (vcid)

  ; Read back parent's mapped SharedRegion — child mutated [65536] to 1042!
  vseen = i64.load v64k
  vchild_att = i64.load v64k offset=8
  vparent_att = call.cap 4294967294 0 () -> (i32) vh0 ()
  vparent_att64 = i64.extend_i32_s vparent_att

  vo = i64.const 24576
  i64.store vo vst offset=0
  i64.store vo vrv offset=8
  i64.store vo vseen offset=16
  i64.store vo vchild_att offset=24
  i64.store vo vparent_att64 offset=32
  return vseen
}
}
"#,
    );
    push_str(&mut parent, 28672, b"memory");
    push_str(&mut parent, 28688, b"inst");
    push_str(&mut parent, 28704, b"child");
    push_str(&mut parent, 28720, b"budget");
    let _ = SpawnRec::default();

    run_all_engines(
        &parent,
        &[],
        |mode, clif| RunConfig {
            mode,
            initial_grants: vec![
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
                    name: "child".into(),
                    kind: GrantKind::Module(compile_for(&child_plain, clif)),
                },
                InitialGrant {
                    name: "budget".into(),
                    kind: GrantKind::Budget(temen_kernel::BudgetId::ROOT),
                },
            ],
            ..RunConfig::default()
        },
        |label, out| {
            assert_eq!(
                out.exit,
                ContextExit::Returned(vec![1042]),
                "{label}: parent should observe child's store in pre-mapped SharedRegion"
            );
            let read = |off: u64| read_i64(out, 24576 + off);
            assert_eq!(read(0), 0, "{label}: child join status == 0");
            assert_eq!(read(16), 1042, "{label}: child mutated SharedRegion");
            assert_eq!(read(24), read(8), "{label}: child attest matches return");
            // Non-durable parent without FreezeAuthority -> child freeze_exposed (bit 9) == 0.
            assert_eq!(
                (read(24) >> 9) & 1,
                0,
                "{label}: non-durable child freeze_exposed should be 0"
            );
        },
    );

    // Durable parent detached-spawn admission matrix (Invariant 14 R1):
    // 1) Spawning non-durable child -> -ENOEXEC
    // 2) Spawning durable child WITHOUT FreezeAuthority -> -EPERM
    // 3) Spawning durable child WITH FreezeAuthority -> admitted, child attest.freeze_exposed == 1
    let mut dur_parent = parse(
        r#"
memory 18
func () -> (i64) {
block 0 () {
  vh0 = i32.const 0
  vp_i = i64.const 28672
  vl_i = i64.const 4
  vih = call.cap 4294967295 2 (i64, i64) -> (i32) vh0 (vp_i, vl_i)
  vp_p = i64.const 28688
  vl_p = i64.const 5
  vph = call.cap 4294967295 2 (i64, i64) -> (i32) vh0 (vp_p, vl_p)
  vp_d = i64.const 28704
  vl_d = i64.const 7
  vdh = call.cap 4294967295 2 (i64, i64) -> (i32) vh0 (vp_d, vl_d)
  vp_b = i64.const 28720
  vl_b = i64.const 6
  vbh = call.cap 4294967295 2 (i64, i64) -> (i32) vh0 (vp_b, vl_b)

  vrec = i64.const 16384
  vm1 = i32.const -1
  i32.store vrec vm1 offset=4
  i32.store vrec vph offset=8
  i32.store vrec vbh offset=12
  i32.store vrec vm1 offset=48
  vr_plain = call.cap 6 0 (i64) -> (i32) vih (vrec)

  i32.store vrec vdh offset=8
  vr_dur = call.cap 6 0 (i64) -> (i32) vih (vrec)

  vo = i64.const 24576
  vp64 = i64.extend_i32_s vr_plain
  vd64 = i64.extend_i32_s vr_dur
  i64.store vo vp64 offset=0
  i64.store vo vd64 offset=8

  vz = i32.const 0
  vok = i32.ge_s vr_dur vz
  br_if vok 1 () 2 ()
}
block 1 () {
  vst, vatt = call.cap 6 1 (i32) -> (i64, i64) vih (vr_dur)
  i64.store vo vatt offset=16
  return vatt
}
block 2 () {
  return vd64
}
}
"#,
    );
    push_str(&mut dur_parent, 28672, b"inst");
    push_str(&mut dur_parent, 28688, b"plain");
    push_str(&mut dur_parent, 28704, b"durable");
    push_str(&mut dur_parent, 28720, b"budget");

    // Case A: durable parent WITHOUT FreezeAuthority -> plain = -ENOEXEC, durable = -EPERM
    run_all_engines(
        &dur_parent,
        &[],
        |mode, clif| RunConfig {
            mode,
            durable_run: Some(true),
            initial_grants: vec![
                InitialGrant {
                    name: "inst".into(),
                    kind: GrantKind::Instantiator,
                },
                InitialGrant {
                    name: "plain".into(),
                    kind: GrantKind::NonDurableModule(compile_for(&child_plain, clif)),
                },
                InitialGrant {
                    name: "durable".into(),
                    kind: GrantKind::Module(compile_for(&child_durable, clif)),
                },
                InitialGrant {
                    name: "budget".into(),
                    kind: GrantKind::Budget(temen_kernel::BudgetId::ROOT),
                },
            ],
            ..RunConfig::default()
        },
        |label, out| {
            assert_eq!(
                out.exit,
                ContextExit::Returned(vec![errno::EPERM]),
                "{label}: durable parent without FreezeAuthority must get -EPERM"
            );
            assert_eq!(
                read_i64(out, 24576),
                errno::ENOEXEC,
                "{label}: durable parent spawning non-durable child must get -ENOEXEC"
            );
        },
    );

    // Case B: durable parent WITH FreezeAuthority -> plain = -ENOEXEC, durable succeeds with freeze_exposed == 1
    run_all_engines(
        &dur_parent,
        &[],
        |mode, clif| RunConfig {
            mode,
            durable_run: Some(true),
            initial_grants: vec![
                InitialGrant {
                    name: "inst".into(),
                    kind: GrantKind::Instantiator,
                },
                InitialGrant {
                    name: "freeze".into(),
                    kind: GrantKind::FreezeAuthority,
                },
                InitialGrant {
                    name: "plain".into(),
                    kind: GrantKind::NonDurableModule(compile_for(&child_plain, clif)),
                },
                InitialGrant {
                    name: "durable".into(),
                    kind: GrantKind::Module(compile_for(&child_durable, clif)),
                },
                InitialGrant {
                    name: "budget".into(),
                    kind: GrantKind::Budget(temen_kernel::BudgetId::ROOT),
                },
            ],
            ..RunConfig::default()
        },
        |label, out| {
            let ContextExit::Returned(ref vals) = out.exit else {
                panic!("{label}: expected return, got {:?}", out.exit);
            };
            assert_eq!(
                (vals[0] >> 9) & 1,
                1,
                "{label}: durable child spawned under FreezeAuthority must attest freeze_exposed == 1 (got {:#x})",
                vals[0]
            );
        },
    );
}

// -----------------------------------------------------------------------------
// 4. CAP_SELF parity: provenance (op 5), pipe (op 16), schema (op 18),
//    op 7 dead/forged -> -EBADF, op 1 OOB -> Trap::Malformed.
// -----------------------------------------------------------------------------

#[test]
fn cap_self_pipe_provenance_schema_and_oracle_parity() {
    let mut m = parse(
        r#"
memory 16
type 0 func (i64) -> (i64)
type 1 interface { op0: 0 }

func () -> (i64) {
block 0 () {
  vh0 = i32.const 0
  vp_m = i64.const 28672
  vl_m = i64.const 6
  vmh = call.cap 4294967295 2 (i64, i64) -> (i32) vh0 (vp_m, vl_m)

  ; 1) attest.is_trusted (CAP_ATTEST op 1): host-granted "memory" handle -> 1
  vprov = call.cap 4294967294 1 (i32, i64, i64) -> (i32) vh0 (vmh, vp_m, vl_m)

  ; 2) pipe (op 14): self.pipe(fds_ptr) -> 0, writes (r_end:i32, w_end:i32) at [16448..16456]
  vfds = i64.const 16448
  vpr = call.cap 4294967295 14 (i64) -> (i32) vh0 (vfds)
  vr_end = i32.load vfds offset=0
  vw_end = i32.load vfds offset=4
  vp_msg = i64.const 28688
  v5 = i64.const 5
  vwn = call.cap 0 1 (i64, i64) -> (i64) vw_end (vp_msg, v5)
  vbuf = i64.const 16384
  v16 = i64.const 16
  vrn = call.cap 0 0 (i64, i64) -> (i64) vr_end (vbuf, v16)
  vwcls = call.cap 0 2 () -> (i64) vw_end ()
  veof = call.cap 0 0 (i64, i64) -> (i64) vr_end (vbuf, v16)

  ; 3) self.covers (op 7) on forged handle 9999 -> -EBADF (-9)
  vbad = i32.const 9999
  vebadf = self.covers vbad 1

  ; 4) op 5 (schema) for interned type_id of type 1 into [20480..20480+256]
  vtid = self.type_id 1
  vsc_buf = i64.const 20480
  v256 = i64.const 256
  vsc_len = call.cap 4294967295 5 (i32, i64, i64) -> (i32) vh0 (vtid, vsc_buf, v256)

  vo = i64.const 24576
  vprov64 = i64.extend_i32_s vprov
  vebadf64 = i64.extend_i32_s vebadf
  vsc64 = i64.extend_i32_s vsc_len
  i64.store vo vprov64 offset=0
  i64.store vo vwn offset=8
  i64.store vo vrn offset=16
  i64.store vo vwcls offset=24
  i64.store vo veof offset=32
  i64.store vo vebadf64 offset=40
  i64.store vo vsc64 offset=48
  return vrn
}
}
"#,
    );
    push_str(&mut m, 28672, b"memory");
    push_str(&mut m, 28688, b"temen");

    run_all_engines(
        &m,
        &[],
        |mode, _clif| RunConfig {
            mode,
            initial_grants: vec![InitialGrant {
                name: "memory".into(),
                kind: GrantKind::AddressSpace {
                    base: 0,
                    size: u64::MAX,
                },
            }],
            ..RunConfig::default()
        },
        |label, out| {
            assert_eq!(out.exit, ContextExit::Returned(vec![5]), "{label}");
            assert_eq!(read_bytes(out, 16384, 5), b"temen", "{label}: pipe payload");
            let read = |off: u64| read_i64(out, 24576 + off);
            assert_eq!(
                read(0),
                1,
                "{label}: host grant is_trusted(\"memory\") == 1"
            );
            assert_eq!(read(8), 5, "{label}: pipe write len");
            assert_eq!(read(16), 5, "{label}: pipe read len");
            assert_eq!(read(24), 0, "{label}: pipe close");
            assert_eq!(read(32), 0, "{label}: pipe EOF");
            assert_eq!(
                read(40),
                errno::EBADF,
                "{label}: op 7 forged handle -> -EBADF"
            );
            assert!(read(48) > 0, "{label}: schema bytes written > 0");
        },
    );

    // CAP_SELF op 1 OOB index -> Trap::Malformed
    let oob = parse(
        r#"
memory 16
func () -> (i64) {
block 0 () {
  vh0 = i32.const 0
  vbig = i32.const 999
  vr = call.cap 4294967295 1 (i32) -> (i32) vh0 (vbig)
  vr64 = i64.extend_i32_s vr
  return vr64
}
}
"#,
    );
    run_all_engines(
        &oob,
        &[],
        |mode, _clif| RunConfig {
            mode,
            ..RunConfig::default()
        },
        |label, out| {
            assert_eq!(
                out.exit,
                ContextExit::Trapped(Trap::Malformed),
                "{label}: CAP_SELF op 1 OOB must trap Malformed"
            );
        },
    );
}

// (Section 5: `Blocking` capability retired in #3263; attestation & trust-delegation tests live
// in `crates/temen-runtime/tests/attestation.rs`.)

// -----------------------------------------------------------------------------
// 6. Durable SharedRegion live re-alias across engines, handle persistence,
//    R4 cut-closure, and thaw budget ceiling refusal (#3100).
// -----------------------------------------------------------------------------

#[test]
fn durable_shared_region_live_realias_cross_engine_thaw_and_r4_closure() {
    // Program:
    // 1. Resolves "memory" and "freeze", mints a 64 KiB SharedRegion, maps it RW at BOTH
    //    win_a (131072) and win_b (196608), writes 0x1111 at win_a.
    // 2. Calls trigger cap (type 100 op 0) which invokes `ctl.trigger_freeze()`.
    // 3. After thaw, writes 0x2222 (8738) at win_a and reads from win_b (proving live aliasing
    //    via `map_region`, NOT independent page copies!), and re-resolves "freeze" to verify
    //    restored `FreezeAuthority` handle (+100 bonus -> 8838).
    let mut dur = parse(
        r#"
memory 18
func () -> (i64) {
block 0 () {
  vh0 = i32.const 0
  vp_m = i64.const 28672
  vl_m = i64.const 6
  vmh = call.cap 4294967295 2 (i64, i64) -> (i32) vh0 (vp_m, vl_m)
  vp_t = i64.const 28688
  vl_t = i64.const 4
  vth = call.cap 4294967295 2 (i64, i64) -> (i32) vh0 (vp_t, vl_t)

  v64k = i64.const 65536
  vreg = call.cap 3 4 (i64) -> (i32) vmh (v64k)
  vwa = i64.const 131072
  vwb = i64.const 196608
  vz = i64.const 0
  vrw = i32.const 3
  vm1 = call.cap 4 0 (i64, i64, i64, i32) -> (i64) vreg (vwa, vz, v64k, vrw)
  vm2 = call.cap 4 0 (i64, i64, i64, i32) -> (i64) vreg (vwb, vz, v64k, vrw)
  v1111 = i64.const 4369
  i64.store vwa v1111

  ; Freeze checkpoint!
  vtrig = call.cap 100 0 () -> (i64) vth ()

  ; Post-thaw: mutate win_a -> must be visible at win_b!
  v2222 = i64.const 8738
  i64.store vwa v2222
  vseen = i64.load vwb

  ; Verify restored FreezeAuthority handle under "freeze"
  vp_f = i64.const 28704
  vl_f = i64.const 6
  vfh = call.cap 4294967295 2 (i64, i64) -> (i32) vh0 (vp_f, vl_f)
  vz32 = i32.const 0
  vhas = i32.ge_s vfh vz32
  v100 = i64.const 100
  v0 = i64.const 0
  vbonus = select vhas v100 v0
  vans = i64.add vseen vbonus
  return vans
}
}
"#,
    );
    push_str(&mut dur, 28672, b"memory");
    push_str(&mut dur, 28688, b"trig");
    push_str(&mut dur, 28704, b"freeze");
    temen_verify::verify_module(&dur).expect("verify durable");
    let digest = module_digest(&dur);

    let make_freeze_cfg = |mode: RunMode, extra_grants: Vec<InitialGrant>| {
        let cap = FreezeOnCallCap::new(true);
        let cap_ctl = Arc::clone(&cap);
        let mut router = CapRouter::new();
        router.route_type(100, cap);
        let mut grants = vec![
            InitialGrant {
                name: "memory".into(),
                kind: GrantKind::AddressSpace {
                    base: 0,
                    size: u64::MAX,
                },
            },
            InitialGrant {
                name: "trig".into(),
                kind: GrantKind::Host {
                    type_id: 100,
                    inner_handle: 1,
                },
            },
            InitialGrant {
                name: "freeze".into(),
                kind: GrantKind::FreezeAuthority,
            },
        ];
        grants.extend(extra_grants);
        RunConfig {
            mode,
            module_digest: Some(digest),
            caps: Arc::new(router),
            on_domain_created: Some(Arc::new(move |_id, ctl| {
                *cap_ctl.ctl.lock().unwrap() = Some(ctl);
            })),
            initial_grants: grants,
            ..RunConfig::default()
        }
    };

    let make_thaw_cfg = |mode: RunMode| {
        let mut router = CapRouter::new();
        router.route_type(100, FreezeOnCallCap::new(false));
        RunConfig {
            mode,
            caps: Arc::new(router),
            ..RunConfig::default()
        }
    };

    // Freeze on Bytecode -> Thaw on Bytecode
    let bc_eng: Engine = compile_bytecode(&dur).expect("compile bc");
    let frozen_bc = run(
        bc_eng.clone(),
        0,
        &[],
        make_freeze_cfg(RunMode::Cooperative, vec![]),
    );
    let snap_bc = frozen_bc
        .snapshot
        .expect("Bytecode freeze must capture SharedRegion + handles");

    let thawed_bc = thaw(
        bc_eng,
        digest,
        0,
        &snap_bc,
        make_thaw_cfg(RunMode::Cooperative),
    )
    .expect("thaw on bc");
    assert_eq!(
        thawed_bc.exit,
        ContextExit::Returned(vec![8838]),
        "Bytecode -> Bytecode live re-alias failed"
    );

    #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
    {
        let clif_eng = compile_cranelift(&dur).expect("compile cranelift");

        // Cross-engine: Freeze on Bytecode -> Thaw on Cranelift!
        let thawed_clif = thaw(
            clif_eng.clone(),
            digest,
            0,
            &snap_bc,
            make_thaw_cfg(RunMode::Parallel),
        )
        .expect("thaw bc snapshot on cranelift");
        assert_eq!(
            thawed_clif.exit,
            ContextExit::Returned(vec![8838]),
            "Bytecode -> Cranelift live re-alias failed"
        );

        // Cross-engine: Freeze on Cranelift -> Thaw on Bytecode!
        let frozen_clif = run(clif_eng, 0, &[], make_freeze_cfg(RunMode::Parallel, vec![]));
        let snap_clif = frozen_clif
            .snapshot
            .expect("Cranelift freeze must capture SharedRegion + handles");
        let thawed_back = thaw(
            compile_bytecode(&dur).expect("bc"),
            digest,
            0,
            &snap_clif,
            make_thaw_cfg(RunMode::Cooperative),
        )
        .expect("thaw cranelift snapshot on bc");
        assert_eq!(
            thawed_back.exit,
            ContextExit::Returned(vec![8838]),
            "Cranelift -> Bytecode live re-alias failed"
        );
    }

    // R4 HolderOutsideCut: if host holds an external `Arc<RuntimeSharedRegion>` clone outside
    // the cut, freeze must fail closed (snapshot == None).
    let rt = Runtime::new(Limits::default(), RunMode::Cooperative);
    let ext_reg = rt
        .alloc_shared_region(65536, false)
        .expect("alloc embedder shared region");
    let hold_ext = Arc::clone(&ext_reg);
    let out_ext = run_module(
        &dur,
        0,
        &[],
        make_freeze_cfg(
            RunMode::Cooperative,
            vec![InitialGrant {
                name: "ext".into(),
                kind: GrantKind::SharedRegion(ext_reg),
            }],
        ),
    )
    .expect("run with external holder");
    assert!(
        out_ext.snapshot.is_none(),
        "R4 cut-closure must refuse snapshot when SharedRegion has an external Arc holder"
    );
    drop(hold_ext);

    // Budget ceiling check on thaw (#3100): refusing region bytes exceeding host Limits.mem.
    let tiny_res = thaw(
        compile_bytecode(&dur).expect("bc"),
        digest,
        0,
        &snap_bc,
        RunConfig {
            limits: Limits {
                mem: 4096, // smaller than the 64 KiB SharedRegion
                ..Limits::default()
            },
            ..make_thaw_cfg(RunMode::Cooperative)
        },
    );
    assert!(
        matches!(tiny_res, Err(RuntimeSnapshotError::BudgetRefused(_))),
        "thaw must refuse regions exceeding host Limits.mem: got {:?}",
        tiny_res.err()
    );
}

#[test]
fn code_cache_deduplicates_root_and_module_loader_compiles() {
    let child_mod = parse(
        r#"
memory 16
func (i64) -> (i64) {
block 0 (x: i64) {
  v1 = i64.const 10
  v2 = i64.add x v1
  return v2
}
}
"#,
    );
    let child_bytes = temen_encode::encode_module(&child_mod);
    let len = child_bytes.len();

    let mut parent = parse(&format!(
        r#"
memory 16
data 32768 "module_loader"
func () -> (i64) {{
block 0 () {{
  vh_self = i32.const 0
  vp = i64.const 32768
  vn = i64.const 13
  vml64 = call.cap 4294967295 2 (i64, i64) -> (i64) vh_self (vp, vn)
  vml = i32.wrap_i64 vml64
  vbuf = i64.const 40960
  vlen = i64.const {len}
  vm1 = call.cap 7 0 (i64, i64) -> (i64) vml (vbuf, vlen)
  vm2 = call.cap 7 0 (i64, i64) -> (i64) vml (vbuf, vlen)
  vok = i64.add vm1 vm2
  return vok
}}
}}
"#
    ));
    push_str(&mut parent, 40960, &child_bytes);

    // Bytecode cache: root + ModuleLoader child compiled strictly once across two runs.
    let cache = Arc::new(temen_runtime::CodeCache::new());
    let bc1 = cache.get_or_compile_bytecode(&parent).expect("bc1");
    let bc2 = cache.get_or_compile_bytecode(&parent).expect("bc2");
    assert_eq!(cache.compiled(), 1);
    for eng in [bc1, bc2] {
        let out = run(
            eng,
            0,
            &[],
            RunConfig {
                code_cache: Some(Arc::clone(&cache)),
                initial_grants: vec![InitialGrant {
                    name: "module_loader".into(),
                    kind: GrantKind::ModuleLoader,
                }],
                ..RunConfig::default()
            },
        );
        match out.exit {
            ContextExit::Returned(v) => assert!(v[0] > 0, "expected valid handles, got {v:?}"),
            other => panic!("unexpected exit: {other:?}"),
        }
    }
    assert_eq!(
        cache.compiled(),
        2,
        "bytecode cache should hold root + deduplicated child"
    );

    #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
    {
        let before = temen_jit::module_compiles();
        let jit1 = cache.get_or_compile_cranelift(&parent).expect("jit1");
        let jit2 = cache.get_or_compile_cranelift(&parent).expect("jit2");
        assert_eq!(
            cache.compiled(),
            3,
            "second get_or_compile_cranelift must hit cache"
        );
        assert!(
            temen_jit::module_compiles() > before,
            "Cranelift compile must record in module_compiles"
        );
        for eng in [jit1, jit2] {
            let out = run(
                eng,
                0,
                &[],
                RunConfig {
                    mode: RunMode::Parallel,
                    code_cache: Some(Arc::clone(&cache)),
                    initial_grants: vec![InitialGrant {
                        name: "module_loader".into(),
                        kind: GrantKind::ModuleLoader,
                    }],
                    ..RunConfig::default()
                },
            );
            match out.exit {
                ContextExit::Returned(v) => assert!(v[0] > 0, "expected valid handles, got {v:?}"),
                other => panic!("unexpected exit: {other:?}"),
            }
        }
        assert!(
            temen_jit::module_compiles() - before >= 2,
            "root + ModuleLoader child compiles must record in module_compiles"
        );
        assert_eq!(
            cache.compiled(),
            4,
            "root + ModuleLoader child compiled strictly once on Cranelift (2 bytecode + 2 cranelift entries)"
        );
    }
}

// -----------------------------------------------------------------------------
// 8. Invariant 8: ValType::Cap boundary translation across LiveOffer args & replies.
// -----------------------------------------------------------------------------

#[test]
fn live_offer_translates_valtype_cap_handles_both_ways_and_traps_forged() {
    // Server child exports `vault { take: (i64) -> (i64, cap), give: (cap) -> (i64) }`.
    // `take(size)` allocates a `SharedRegion` in the server's powerbox and returns it as `cap`;
    // `give(reg)` maps the `cap` argument at 65536 in the server's window, reads an `i64`, and
    // returns it. Both handles cross domain boundaries and must be translated (Invariant 8).
    let server_child = parse(
        r#"
memory 18
type 0 (i64) -> (i64, cap)
type 1 (cap) -> (i64)
type 2 interface { take: 0, give: 1 }
export 0 interface "vault" 2 { 1, 2 }
data 32768 "addrspace"
func () -> (i64) {
block 0 () {
  vz = i64.const 0
  br 1 (vz)
}
block 1 (vdone: i64) {
  v2 = i64.const 2
  vmore = i64.lt_s vdone v2
  br_if vmore 2 (vdone) 3 ()
}
block 2 (vdone2: i64) {
  vh0 = i32.const 0
  vn = svc.wait vh0
  vz0 = i64.const 0
  vpos = i64.gt_s vn vz0
  vnext = i64.add vdone2 vn
  br_if vpos 1 (vnext) 3 ()
}
block 3 () {
  vz = i64.const 0
  return vz
}
}
func (i64) -> (i64, cap) {
block 0 (vsz: i64) {
  vh0 = i32.const 0
  vp = i64.const 32768
  vl = i64.const 9
  vas = call.cap 4294967295 2 (i64, i64) -> (i32) vh0 (vp, vl)
  vreg = call.cap 3 4 (i64) -> (i32) vas (vsz)
  vz = i64.const 0
  return vz vreg
}
}
func (cap) -> (i64) {
block 0 (vreg: cap) {
  v64k = i64.const 65536
  vz = i64.const 0
  vrw = i32.const 3
  vmap = call.cap 4 0 (i64, i64, i64, i32) -> (i64) vreg (v64k, vz, v64k, vrw)
  vval = i64.load v64k
  vun = call.cap 4 1 (i64, i64) -> (i64) vreg (v64k, v64k)
  return vval
}
}
"#,
    );

    // Parent spawns `server_child`, calls `take(65536)`, maps the translated `SharedRegion` at
    // 65536, writes 0x1234_5678, unmaps it, passes the handle back to `give`, joins child, and
    // returns what the server read.
    let parent_ok = parse(
        r#"
memory 18
type 0 (i64) -> (i64, cap)
type 1 (cap) -> (i64)
type 2 interface { take: 0, give: 1 }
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

  ; SpawnRec at 36864: size_log2=0, pager=u32::MAX, modh=vsrv, budget=vbud, grants=0, args=0, region=-1
  vr = i64.const 36864
  vz32 = i32.const 0
  vmx = i32.const -1
  i32.store vr vz32 offset=0
  i32.store vr vmx offset=4
  i32.store vr vsrv offset=8
  i32.store vr vbud offset=12
  i32.store vr vmx offset=48
  vch = call.cap 6 0 (i64) -> (i32) vinst (vr)

  ; Acquire LiveOffer for export 0 of server_child
  vz64 = i64.const 0
  voff = call.cap 6 5 (i32, i64) -> (i32) vinst (vch, vz64)

  ; Call take(65536) -> (status, cap)
  v64k = i64.const 65536
  vst, vreg = call.import.dyn 2.take voff (v64k)

  ; Map translated SharedRegion in parent, write sentinel 0x12345678, unmap
  vrw = i32.const 3
  vm = call.cap 4 0 (i64, i64, i64, i32) -> (i64) vreg (v64k, vz64, v64k, vrw)
  vs = i64.const 305419896
  i64.store v64k vs
  vu = call.cap 4 1 (i64, i64) -> (i64) vreg (v64k, v64k)

  ; Pass handle back to server via give(cap) -> i64
  vread = call.import.dyn 2.give voff (vreg)
  vjst, vjval = call.cap 6 1 (i32) -> (i64, i64) vinst (vch)
  return vread
}
}
"#,
    );

    // Forged handle passed to `give(cap)` must fail closed with `Trap::CapFault`.
    let parent_forged = parse(
        r#"
memory 18
type 0 (i64) -> (i64, cap)
type 1 (cap) -> (i64)
type 2 interface { take: 0, give: 1 }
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
  vbad = i32.const 999999
  vread = call.import.dyn 2.give voff (vbad)
  return vread
}
}
"#,
    );

    run_all_engines(
        &parent_ok,
        &[],
        |mode, is_jit| RunConfig {
            mode,
            initial_grants: vec![
                InitialGrant {
                    name: "inst".into(),
                    kind: GrantKind::Instantiator,
                },
                InitialGrant {
                    name: "srv".into(),
                    kind: GrantKind::Module(compile_for(&server_child, is_jit)),
                },
                InitialGrant {
                    name: "budget".into(),
                    kind: GrantKind::Budget(temen_kernel::BudgetId::ROOT),
                },
            ],
            ..RunConfig::default()
        },
        |label, out| {
            assert_eq!(
                out.exit,
                ContextExit::Returned(vec![0x1234_5678]),
                "{label}: LiveOffer ValType::Cap round-trip must translate handles in both directions"
            );
        },
    );

    run_all_engines(
        &parent_forged,
        &[],
        |mode, is_jit| RunConfig {
            mode,
            initial_grants: vec![
                InitialGrant {
                    name: "inst".into(),
                    kind: GrantKind::Instantiator,
                },
                InitialGrant {
                    name: "srv".into(),
                    kind: GrantKind::Module(compile_for(&server_child, is_jit)),
                },
                InitialGrant {
                    name: "budget".into(),
                    kind: GrantKind::Budget(temen_kernel::BudgetId::ROOT),
                },
            ],
            ..RunConfig::default()
        },
        |label, out| {
            assert_eq!(
                out.exit,
                ContextExit::Trapped(Trap::CapFault),
                "{label}: forged ValType::Cap handle across LiveOffer must fail closed with CapFault"
            );
        },
    );
}

#[test]
fn translate_cap_slots_cap_none_regrant_guard_and_atomic_emfile() {
    // #3269:
    // 1. `CAP_NONE (-1)` passes through `ValType::Cap` args & results without trapping.
    // 2. Non-regrantable capabilities (`AddressSpace`, `Instantiator`, `Budget`) fail closed with
    //    `Trap::CapFault` via `can_regrant_kind` (Invariant 3 / Invariant 15).
    // 3. Multi-slot translation into a nearly-full powerbox checks capacity atomically and returns
    //    `-EMFILE` (`-24`) without partial insertions (or traps `CapFault` when first result is
    //    non-integer, Invariant 8).
    let server_child = parse(
        r#"
memory 18
type 0 (i64, cap) -> (i64, cap)
type 1 () -> (i64, cap, cap)
type 2 () -> (cap)
type 3 interface { maybe: 0, pair: 1, bare: 2 }
export 0 interface "vault" 3 { 1, 2, 3 }
data 32768 "addrspace"
func () -> (i64) {
block 0 () {
  vz = i64.const 0
  br 1 (vz)
}
block 1 (vdone: i64) {
  vh0 = i32.const 0
  vn = svc.wait vh0
  vz0 = i64.const 0
  vpos = i64.gt_s vn vz0
  vnext = i64.add vdone vn
  br_if vpos 1 (vnext) 2 ()
}
block 2 () {
  vz = i64.const 0
  return vz
}
}
func (i64, cap) -> (i64, cap) {
block 0 (vcode: i64, vcap: cap) {
  ; Return `(vcode + (vcap == -1 ? 100 : 200), vcap)` — echoes `-1` or live handle back.
  vm1 = i32.const -1
  vis_none = i32.eq vcap vm1
  v100 = i64.const 100
  v200 = i64.const 200
  vdelta = select vis_none v100 v200
  vout = i64.add vcode vdelta
  return vout vcap
}
}
func () -> (i64, cap, cap) {
block 0 () {
  vh0 = i32.const 0
  vp = i64.const 32768
  vl = i64.const 9
  vas = call.cap 4294967295 2 (i64, i64) -> (i32) vh0 (vp, vl)
  v64k = i64.const 65536
  vr1 = call.cap 3 4 (i64) -> (i32) vas (v64k)
  vr2 = call.cap 3 4 (i64) -> (i32) vas (v64k)
  vz = i64.const 0
  return vz vr1 vr2
}
}
func () -> (cap) {
block 0 () {
  vh0 = i32.const 0
  vp = i64.const 32768
  vl = i64.const 9
  vas = call.cap 4294967295 2 (i64, i64) -> (i32) vh0 (vp, vl)
  v64k = i64.const 65536
  vr = call.cap 3 4 (i64) -> (i32) vas (v64k)
  return vr
}
}
"#,
    );

    // Case 1: CAP_NONE (-1) passes through both ways; then atomic `-EMFILE` on `pair()` when only
    // 1 slot remains free in parent's powerbox, leaving that 1 slot still free afterward!
    let parent_none_and_emfile = parse(
        r#"
memory 18
type 0 (i64, cap) -> (i64, cap)
type 1 () -> (i64, cap, cap)
type 2 () -> (cap)
type 3 interface { maybe: 0, pair: 1, bare: 2 }
data 32768 "inst"
data 32784 "srv"
data 32800 "budget"
data 32816 "addrspace"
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
  vpa = i64.const 32816
  vla = i64.const 9
  vas = call.cap 4294967295 2 (i64, i64) -> (i32) vh0 (vpa, vla)

  vr = i64.const 36864
  vz32 = i32.const 0
  vm1 = i32.const -1
  i32.store vr vz32 offset=0
  i32.store vr vm1 offset=4
  i32.store vr vsrv offset=8
  i32.store vr vbud offset=12
  i32.store vr vm1 offset=48
  vch = call.cap 6 0 (i64) -> (i32) vinst (vr)

  vz64 = i64.const 0
  voff = call.cap 6 5 (i32, i64) -> (i32) vinst (vch, vz64)

  ; 1. Pass CAP_NONE (-1) to `maybe(-2, -1)` -> expect `(-2 + 100 = 98, -1)`
  vm2 = i64.const -2
  vr_code, vr_cap = call.import.dyn 3.maybe voff (vm2, vm1)
  v98 = i64.const 98
  vok1 = i64.eq vr_code v98
  vok2 = i32.eq vr_cap vm1
  vok12 = i32.and vok1 vok2
  br_if vok12 1 (vas, vinst, vch, voff) 6 ()
}
block 1 (vas1: i32, vinst1: i32, vch1: i32, voff1: i32) {
  ; 2. Allocate 1 SharedRegion, then saturate parent powerbox with Post handles until `-EMFILE`.
  v64k = i64.const 65536
  vreg = call.cap 3 4 (i64) -> (i32) vas1 (v64k)
  vm1_init = i32.const -1
  br 2 (vreg, vm1_init, vinst1, vch1, voff1)
}
block 2 (vreg2: i32, vlast: i32, vinst2: i32, vch2: i32, voff2: i32) {
  vz = i64.const 0
  v1 = i64.const 1
  vp = call.cap 4 5 (i64, i64) -> (i32) vreg2 (vz, v1)
  vz32 = i32.const 0
  vok = i32.ge_s vp vz32
  br_if vok 2 (vreg2, vp, vinst2, vch2, voff2) 3 (vreg2, vlast, vinst2, vch2, voff2)
}
block 3 (vreg3: i32, vlast_ok: i32, vinst3: i32, vch3: i32, voff3: i32) {
  ; Close exactly ONE Post handle so `free_slots == 1`, then call `pair()` needing 2 slots.
  vcls = call.cap 5 1 () -> (i64) vlast_ok ()
  vst, vc1, vc2 = call.import.dyn 3.pair voff3 ()
  ; Expect `-EMFILE` (-24) and atomic zero partial grants: minting 1 Post must still succeed!
  vemfile = i64.const -24
  vis_emfile = i64.eq vst vemfile
  br_if vis_emfile 4 (vreg3, vinst3, vch3) 6 ()
}
block 4 (vreg4: i32, vinst4: i32, vch4: i32) {
  vz = i64.const 0
  v1 = i64.const 1
  vp_check = call.cap 4 5 (i64, i64) -> (i32) vreg4 (vz, v1)
  vz32 = i32.const 0
  vstill_free = i32.ge_s vp_check vz32
  br_if vstill_free 5 (vinst4, vch4) 6 ()
}
block 5 (vinst5: i32, vch5: i32) {
  vkill = call.cap 6 4 (i32) -> (i32) vinst5 (vch5)
  vjst, vjval = call.cap 6 1 (i32) -> (i64, i64) vinst5 (vch5)
  vok_ret = i64.const 42
  return vok_ret
}
block 6 () {
  vbad = i64.const -1
  return vbad
}
}
"#,
    );

    run_all_engines(
        &parent_none_and_emfile,
        &[],
        |mode, is_jit| RunConfig {
            mode,
            initial_grants: vec![
                InitialGrant {
                    name: "inst".into(),
                    kind: GrantKind::Instantiator,
                },
                InitialGrant {
                    name: "srv".into(),
                    kind: GrantKind::Module(compile_for(&server_child, is_jit)),
                },
                InitialGrant {
                    name: "budget".into(),
                    kind: GrantKind::Budget(temen_kernel::BudgetId::ROOT),
                },
                InitialGrant {
                    name: "addrspace".into(),
                    kind: GrantKind::AddressSpace {
                        base: 0,
                        size: u64::MAX,
                    },
                },
            ],
            ..RunConfig::default()
        },
        |label, out| {
            assert_eq!(
                out.exit,
                ContextExit::Returned(vec![42]),
                "{label}: CAP_NONE pass-through + atomic -EMFILE on multi-slot translation must hold"
            );
        },
    );

    // Case 2: Non-regrantable capabilities (`AddressSpace`, `Instantiator`, `Budget`) must trap
    // `CapFault` when passed across `ValType::Cap` (Invariant 3 / `can_regrant_kind`).
    for cap_name in ["addrspace", "inst", "budget"] {
        let cap_len = cap_name.len();
        let parent_non_regrant = parse(&format!(
            r#"
memory 18
type 0 (i64, cap) -> (i64, cap)
type 1 () -> (i64, cap, cap)
type 2 () -> (cap)
type 3 interface {{ maybe: 0, pair: 1, bare: 2 }}
data 32768 "inst"
data 32784 "srv"
data 32800 "budget"
data 32816 "{cap_name}"
func () -> (i64) {{
block 0 () {{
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
  vpt = i64.const 32816
  vlt = i64.const {cap_len}
  vtarget = call.cap 4294967295 2 (i64, i64) -> (i32) vh0 (vpt, vlt)

  vr = i64.const 36864
  vz32 = i32.const 0
  vm1 = i32.const -1
  i32.store vr vz32 offset=0
  i32.store vr vm1 offset=4
  i32.store vr vsrv offset=8
  i32.store vr vbud offset=12
  i32.store vr vm1 offset=48
  vch = call.cap 6 0 (i64) -> (i32) vinst (vr)

  vz64 = i64.const 0
  voff = call.cap 6 5 (i32, i64) -> (i32) vinst (vch, vz64)
  vr_code, vr_cap = call.import.dyn 3.maybe voff (vz64, vtarget)
  return vr_code
}}
}}
"#
        ));
        run_all_engines(
            &parent_non_regrant,
            &[],
            |mode, is_jit| RunConfig {
                mode,
                initial_grants: vec![
                    InitialGrant {
                        name: "inst".into(),
                        kind: GrantKind::Instantiator,
                    },
                    InitialGrant {
                        name: "srv".into(),
                        kind: GrantKind::Module(compile_for(&server_child, is_jit)),
                    },
                    InitialGrant {
                        name: "budget".into(),
                        kind: GrantKind::Budget(temen_kernel::BudgetId::ROOT),
                    },
                    InitialGrant {
                        name: "addrspace".into(),
                        kind: GrantKind::AddressSpace {
                            base: 0,
                            size: u64::MAX,
                        },
                    },
                ],
                ..RunConfig::default()
            },
            |label, out| {
                assert_eq!(
                    out.exit,
                    ContextExit::Trapped(Trap::CapFault),
                    "{label}: non-regrantable cap `{cap_name}` must trap CapFault across ValType::Cap"
                );
            },
        );
    }

    // Case 3: Table exhaustion on an op with NO integer first result (`bare: () -> (cap)`) traps
    // `CapFault` per Invariant 8.
    let parent_bare_emfile = parse(
        r#"
memory 18
type 0 (i64, cap) -> (i64, cap)
type 1 () -> (i64, cap, cap)
type 2 () -> (cap)
type 3 interface { maybe: 0, pair: 1, bare: 2 }
data 32768 "inst"
data 32784 "srv"
data 32800 "budget"
data 32816 "addrspace"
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
  vpa = i64.const 32816
  vla = i64.const 9
  vas = call.cap 4294967295 2 (i64, i64) -> (i32) vh0 (vpa, vla)

  vr = i64.const 36864
  vz32 = i32.const 0
  vm1 = i32.const -1
  i32.store vr vz32 offset=0
  i32.store vr vm1 offset=4
  i32.store vr vsrv offset=8
  i32.store vr vbud offset=12
  i32.store vr vm1 offset=48
  vch = call.cap 6 0 (i64) -> (i32) vinst (vr)
  vz64 = i64.const 0
  voff = call.cap 6 5 (i32, i64) -> (i32) vinst (vch, vz64)

  v64k = i64.const 65536
  vreg = call.cap 3 4 (i64) -> (i32) vas (v64k)
  br 1 (vreg, voff)
}
block 1 (vreg1: i32, voff1: i32) {
  vz = i64.const 0
  v1 = i64.const 1
  vp = call.cap 4 5 (i64, i64) -> (i32) vreg1 (vz, v1)
  vz32 = i32.const 0
  vok = i32.ge_s vp vz32
  br_if vok 1 (vreg1, voff1) 2 (voff1)
}
block 2 (voff2: i32) {
  ; Powerbox completely full (0 free slots); `bare() -> (cap)` has no int first result -> CapFault.
  vc = call.import.dyn 3.bare voff2 ()
  vc64 = i64.extend_i32_s vc
  return vc64
}
}
"#,
    );
    run_all_engines(
        &parent_bare_emfile,
        &[],
        |mode, is_jit| RunConfig {
            mode,
            initial_grants: vec![
                InitialGrant {
                    name: "inst".into(),
                    kind: GrantKind::Instantiator,
                },
                InitialGrant {
                    name: "srv".into(),
                    kind: GrantKind::Module(compile_for(&server_child, is_jit)),
                },
                InitialGrant {
                    name: "budget".into(),
                    kind: GrantKind::Budget(temen_kernel::BudgetId::ROOT),
                },
                InitialGrant {
                    name: "addrspace".into(),
                    kind: GrantKind::AddressSpace {
                        base: 0,
                        size: u64::MAX,
                    },
                },
            ],
            ..RunConfig::default()
        },
        |label, out| {
            assert_eq!(
                out.exit,
                ContextExit::Trapped(Trap::CapFault),
                "{label}: table exhaustion on non-int-first op must trap CapFault"
            );
        },
    );
}

#[test]
fn svc_notify_composes_serve_queue_with_post_doorbell() {
    // #3270: single-threaded parent registers a `cap_id::POST` doorbell via `self.svc_notify`,
    // spawns a child granted a live offer to parent's `math` export, and multiplexes incoming
    // calls via `i32.atomic.wait` on the Post seq word + non-blocking `svc.wait(0)`.
    let client_child = parse(
        r#"
memory 18
type 0 (i64, i64) -> (i64)
type 1 interface { add: 0 }
import 0 interface "math" 1
func () -> (i64) {
block 0 () {
  v10 = i64.const 10
  v20 = i64.const 20
  va = call.import 0.add (v10, v20)
  v12 = i64.const 12
  vz = i64.const 0
  vb = call.import 0.add (v12, vz)
  vr = i64.add va vb
  return vr
}
}
"#,
    );

    let parent_server = parse(
        r#"
memory 18
type 0 (i64, i64) -> (i64)
type 1 interface { add: 0 }
export 0 interface "math" 1 { 1 }
data 32768 "inst"
data 32784 "cli"
data 32800 "budget"
data 32816 "addrspace"
data 32832 "math"
func () -> (i64) {
block 0 () {
  vh0 = i32.const 0
  vpi = i64.const 32768
  vli = i64.const 4
  vinst = call.cap 4294967295 2 (i64, i64) -> (i32) vh0 (vpi, vli)
  vpc = i64.const 32784
  vlc = i64.const 3
  vcli = call.cap 4294967295 2 (i64, i64) -> (i32) vh0 (vpc, vlc)
  vpb = i64.const 32800
  vlb = i64.const 6
  vbud = call.cap 4294967295 2 (i64, i64) -> (i32) vh0 (vpb, vlb)
  vpa = i64.const 32816
  vla = i64.const 9
  vas = call.cap 4294967295 2 (i64, i64) -> (i32) vh0 (vpa, vla)

  ; Create & map SharedRegion at 65536; mint Post at offset 0 with badge 0x10 (16).
  v64k = i64.const 65536
  vz64 = i64.const 0
  vrw = i32.const 3
  vreg = call.cap 3 4 (i64) -> (i32) vas (v64k)
  vm = call.cap 4 0 (i64, i64, i64, i32) -> (i64) vreg (v64k, vz64, v64k, vrw)
  vbadge = i64.const 16
  vpost = call.cap 4 5 (i64, i64) -> (i32) vreg (vz64, vbadge)

  ; Register doorbell on ServeQueue: `self.svc_notify(vpost)` (self_op::SVC_NOTIFY = 16).
  vreg_ok = call.cap 4294967295 16 (i32) -> (i32) vh0 (vpost)
  vz32 = i32.const 0
  vok0 = i32.eq vreg_ok vz32
  br_if vok0 1 (vinst, vcli, vbud, vpost) 8 ()
}
block 1 (vinst1: i32, vcli1: i32, vbud1: i32, vpost1: i32) {
  ; Grant record at 36000: name="math" (32832, len 4), handle = GRANT_SERVE_LIVE_TAG | 0 (0x80000000 = -2147483648)
  vg = i64.const 36000
  vmn = i32.const 32832
  vml = i32.const 4
  vlive = i32.const -2147483648
  i32.store vg vmn offset=0
  i32.store vg vml offset=4
  i32.store vg vlive offset=8

  ; SpawnRec at 36864: modh=vcli1, budget=vbud1, grants=(36000, 1), region=-1
  vr = i64.const 36864
  vz32 = i32.const 0
  vm1 = i32.const -1
  vgn = i32.const 1
  vg32 = i32.const 36000
  i32.store vr vz32 offset=0
  i32.store vr vm1 offset=4
  i32.store vr vcli1 offset=8
  i32.store vr vbud1 offset=12
  i32.store vr vg32 offset=16
  i32.store vr vz32 offset=20
  i32.store vr vgn offset=24
  i32.store vr vz32 offset=28
  i32.store vr vm1 offset=48
  vch = call.cap 6 0 (i64) -> (i32) vinst1 (vr)
  vz64 = i64.const 0
  br 2 (vinst1, vch, vpost1, vz64)
}
block 2 (vinst2: i32, vch2: i32, vpost2: i32, vserved: i64) {
  ; Single-threaded Post + svc.wait(0) event loop until 2 calls are served.
  v2 = i64.const 2
  vdone = i64.ge_s vserved v2
  br_if vdone 5 (vinst2, vch2, vpost2) 3 (vinst2, vch2, vpost2, vserved)
}
block 3 (vinst3: i32, vch3: i32, vpost3: i32, vserved3: i64) {
  vseq_addr = i64.const 65544
  vseq = i32.atomic.load vseq_addr
  vh0 = i32.const 0
  vz64 = i64.const 0
  vn = svc.wait vh0 (vz64)
  vnext = i64.add vserved3 vn
  vgot = i64.gt_s vn vz64
  br_if vgot 2 (vinst3, vch3, vpost3, vnext) 4 (vinst3, vch3, vpost3, vnext, vseq)
}
block 4 (vinst4: i32, vch4: i32, vpost4: i32, vserved4: i64, vseq4: i32) {
  vseq_addr = i64.const 65544
  vinf = i64.const -1
  vw = i32.atomic.wait vseq_addr vseq4 vinf
  br 2 (vinst4, vch4, vpost4, vserved4)
}
block 5 (vinst5: i32, vch5: i32, vpost5: i32) {
  ; Verify badge 0x10 was stamped in the Post control block, clear notifier (-1), and verify spent Post returns -EBADF.
  vbits_addr = i64.const 65536
  vbits = i64.load vbits_addr
  v16 = i64.const 16
  vmasked = i64.and vbits v16
  vhas_badge = i64.eq vmasked v16
  br_if vhas_badge 6 (vinst5, vch5, vpost5) 8 ()
}
block 6 (vinst6: i32, vch6: i32, vpost6: i32) {
  vh0 = i32.const 0
  vm1 = i32.const -1
  vclr = call.cap 4294967295 16 (i32) -> (i32) vh0 (vm1)
  vcls = call.cap 5 1 () -> (i64) vpost6 ()
  vspent = call.cap 4294967295 16 (i32) -> (i32) vh0 (vpost6)
  vebadf = i32.const -9
  vis_ebadf = i32.eq vspent vebadf
  br_if vis_ebadf 7 (vinst6, vch6) 8 ()
}
block 7 (vinst7: i32, vch7: i32) {
  vjst, vjval = call.cap 6 1 (i32) -> (i64, i64) vinst7 (vch7)
  return vjval
}
block 8 () {
  vbad = i64.const -1
  return vbad
}
}
func (i64, i64) -> (i64) {
block 0 (va: i64, vb: i64) {
  vr = i64.add va vb
  return vr
}
}
"#,
    );

    run_all_engines(
        &parent_server,
        &[],
        |mode, is_jit| RunConfig {
            mode,
            initial_grants: vec![
                InitialGrant {
                    name: "inst".into(),
                    kind: GrantKind::Instantiator,
                },
                InitialGrant {
                    name: "cli".into(),
                    kind: GrantKind::Module(compile_for(&client_child, is_jit)),
                },
                InitialGrant {
                    name: "budget".into(),
                    kind: GrantKind::Budget(temen_kernel::BudgetId::ROOT),
                },
                InitialGrant {
                    name: "addrspace".into(),
                    kind: GrantKind::AddressSpace {
                        base: 0,
                        size: u64::MAX,
                    },
                },
            ],
            ..RunConfig::default()
        },
        |label, out| {
            assert_eq!(
                out.exit,
                ContextExit::Returned(vec![42]),
                "{label}: self.svc_notify + Post wait + svc.wait(0) must serve all calls and return 42"
            );
        },
    );

    // Negative check: passing a non-Post live capability (`addrspace`) to `self.svc_notify` traps `CapFault`.
    let bad_type = parse(
        r#"
memory 18
data 32768 "addrspace"
func () -> (i64) {
block 0 () {
  vh0 = i32.const 0
  vp = i64.const 32768
  vl = i64.const 9
  vas = call.cap 4294967295 2 (i64, i64) -> (i32) vh0 (vp, vl)
  vr = call.cap 4294967295 16 (i32) -> (i32) vh0 (vas)
  vr64 = i64.extend_i32_s vr
  return vr64
}
}
"#,
    );
    run_all_engines(
        &bad_type,
        &[],
        |mode, _is_jit| RunConfig {
            mode,
            initial_grants: vec![InitialGrant {
                name: "addrspace".into(),
                kind: GrantKind::AddressSpace {
                    base: 0,
                    size: u64::MAX,
                },
            }],
            ..RunConfig::default()
        },
        |label, out| {
            assert_eq!(
                out.exit,
                ContextExit::Trapped(Trap::CapFault),
                "{label}: self.svc_notify with non-Post handle must trap CapFault"
            );
        },
    );
}

#[test]
fn shared_region_readonly_attenuation_and_seal_write() {
    // #3272:
    // Part 1: RO attenuation (`op 6`), `-EACCES` on RO map(RW) / post / seal_write, anti-escalation
    //         on `AddressSpace.protect(RW)`, monotonic RO re-grant to §14 child.
    // Part 2: `seal_write()` (`op 7`, `F_SEAL_WRITE`) returns `-EBUSY` while RW map or live Post
    //         exists, succeeds once released, is idempotent, and blocks future RW maps & Posts on
    //         all handles while allowing RO reads.
    let child_ro = parse(
        r#"
memory 20
data 32768 "ro"
func () -> (i64) {
block 0 () {
  vh0 = i32.const 0
  vp = i64.const 32768
  vl = i64.const 2
  vro = call.cap 4294967295 2 (i64, i64) -> (i32) vh0 (vp, vl)
  vwin = i64.const 131072
  vz = i64.const 0
  v64k = i64.const 65536
  vrw = i32.const 3
  vro_prot = i32.const 1
  ; Child must NOT be able to map an attenuated RO handle as RW (-EACCES = -13).
  vbad = call.cap 4 0 (i64, i64, i64, i32) -> (i64) vro (vwin, vz, v64k, vrw)
  ; Child CAN map it RO and read the published value (4242).
  vok = call.cap 4 0 (i64, i64, i64, i32) -> (i64) vro (vwin, vz, v64k, vro_prot)
  vval = i64.load vwin
  ; Return vval * 100 - vbad + vok (expected: 4242 * 100 - (-13) + 0 = 424213)
  v100 = i64.const 100
  vm = i64.mul vval v100
  vd = i64.sub vm vbad
  vr = i64.add vd vok
  return vr
}
}
"#,
    );

    let parent_main = parse(
        r#"
memory 20
data 32768 "addrspace"
data 32784 "inst"
data 32800 "child"
data 32816 "budget"
data 32832 "ro"
func () -> (i64) {
block 0 () {
  vh0 = i32.const 0
  vpa = i64.const 32768
  vla = i64.const 9
  vas = call.cap 4294967295 2 (i64, i64) -> (i32) vh0 (vpa, vla)
  vpi = i64.const 32784
  vli = i64.const 4
  vinst = call.cap 4294967295 2 (i64, i64) -> (i32) vh0 (vpi, vli)
  vpc = i64.const 32800
  vlc = i64.const 5
  vch_mod = call.cap 4294967295 2 (i64, i64) -> (i32) vh0 (vpc, vlc)
  vpb = i64.const 32816
  vlb = i64.const 6
  vbud = call.cap 4294967295 2 (i64, i64) -> (i32) vh0 (vpb, vlb)

  v64k = i64.const 65536
  vz = i64.const 0
  vwin_rw = i64.const 131072
  vwin_ro = i64.const 196608
  vrw = i32.const 3
  vro_p = i32.const 1

  ; Mint region, map RW at win_rw, write 4242.
  vreg = call.cap 3 4 (i64) -> (i32) vas (v64k)
  vm1 = call.cap 4 0 (i64, i64, i64, i32) -> (i64) vreg (vwin_rw, vz, v64k, vrw)
  v4242 = i64.const 4242
  i64.store vwin_rw v4242

  ; Attenuate to RO via op 6 (`readonly`).
  vro64 = call.cap 4 6 () -> (i64) vreg ()
  vro = i32.wrap_i64 vro64

  ; RO handle refuses map(RW), post, and seal_write with -EACCES (-13).
  ve_map_rw = call.cap 4 0 (i64, i64, i64, i32) -> (i64) vro (vwin_ro, vz, v64k, vrw)
  v1 = i64.const 1
  ve_post = call.cap 4 5 (i64, i64) -> (i64) vro (vz, v1)
  ve_seal = call.cap 4 7 () -> (i64) vro ()

  ; RO handle maps RO at win_ro; AddressSpace.protect(win_ro, 64k, RW) must refuse with -EACCES (-13).
  vm_ro = call.cap 4 0 (i64, i64, i64, i32) -> (i64) vro (vwin_ro, vz, v64k, vro_p)
  ve_prot = call.cap 3 2 (i64, i64, i32) -> (i64) vas (vwin_ro, v64k, vrw)

  ; Re-grant attenuated RO handle to a child and join it (must return 424213).
  vg = i64.const 36000
  vz32 = i32.const 0
  vn0 = i32.const 32832
  vl0 = i32.const 2
  i32.store vg vn0 offset=0
  i32.store vg vl0 offset=4
  i32.store vg vro offset=8
  i32.store vg vz32 offset=12

  vr = i64.const 36864
  vm1_32 = i32.const -1
  vg32 = i32.const 36000
  vgn1 = i32.const 1
  i32.store vr vz32 offset=0
  i32.store vr vm1_32 offset=4
  i32.store vr vch_mod offset=8
  i32.store vr vbud offset=12
  i32.store vr vg32 offset=16
  i32.store vr vz32 offset=20
  i32.store vr vgn1 offset=24
  i32.store vr vz32 offset=28
  i32.store vr vm1_32 offset=48
  vch = call.cap 6 0 (i64) -> (i32) vinst (vr)
  vjst, vch_ret = call.cap 6 1 (i32) -> (i64, i64) vinst (vch)

  ; Part 2: `seal_write()` returns -EBUSY (-16) while win_rw is still mapped RW.
  vbusy_map = call.cap 4 7 () -> (i64) vreg ()
  ; Unmap win_rw, mint a live Post at off=64 -> `seal_write()` STILL returns -EBUSY (-16).
  vu_rw = call.cap 4 1 (i64, i64) -> (i64) vreg (vwin_rw, v64k)
  v64 = i64.const 64
  vpost64 = call.cap 4 5 (i64, i64) -> (i64) vreg (v64, v1)
  vpost = i32.wrap_i64 vpost64
  vbusy_post = call.cap 4 7 () -> (i64) vreg ()
  ; Close Post -> now `seal_write()` succeeds (0) even while win_ro is still mapped RO!
  vcls_p = call.cap 5 1 () -> (i64) vpost ()
  vseal1 = call.cap 4 7 () -> (i64) vreg ()
  ; Idempotent second seal_write() returns 0.
  vseal2 = call.cap 4 7 () -> (i64) vreg ()
  ; Original RW handle can no longer map RW (-13) or mint Post (-13), but CAN map RO and read 4242.
  vpost_sealed_map = call.cap 4 0 (i64, i64, i64, i32) -> (i64) vreg (vwin_rw, vz, v64k, vrw)
  vpost_sealed_p = call.cap 4 5 (i64, i64) -> (i64) vreg (v64, v1)
  vm_ro2 = call.cap 4 0 (i64, i64, i64, i32) -> (i64) vreg (vwin_rw, vz, v64k, vro_p)
  vread2 = i64.load vwin_rw

  ; Verify all error codes exactly:
  ; sum of errnos = (-13)*6 + (-16)*2 = -78 - 32 = -110
  ; ok ops = vm1 + vm_ro + vu_rw + vcls_p + vseal1 + vseal2 + vm_ro2 = 0
  ; final = vch_ret (424213) + vread2 (4242) + sum_errnos (-110) + ok_ops (0) = 428345
  vs1 = i64.add ve_map_rw ve_post
  vs2 = i64.add vs1 ve_seal
  vs3 = i64.add vs2 ve_prot
  vs4 = i64.add vs3 vbusy_map
  vs5 = i64.add vs4 vbusy_post
  vs6 = i64.add vs5 vpost_sealed_map
  vs7 = i64.add vs6 vpost_sealed_p

  vo1 = i64.add vm1 vm_ro
  vo2 = i64.add vo1 vu_rw
  vo3 = i64.add vo2 vcls_p
  vo4 = i64.add vo3 vseal1
  vo5 = i64.add vo4 vseal2
  vo6 = i64.add vo5 vm_ro2

  vt1 = i64.add vch_ret vread2
  vt2 = i64.add vt1 vs7
  vt3 = i64.add vt2 vo6
  return vt3
}
}
"#,
    );

    run_all_engines(
        &parent_main,
        &[],
        |mode, is_jit| RunConfig {
            mode,
            initial_grants: vec![
                InitialGrant {
                    name: "addrspace".into(),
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
                    name: "child".into(),
                    kind: GrantKind::Module(compile_for(&child_ro, is_jit)),
                },
                InitialGrant {
                    name: "budget".into(),
                    kind: GrantKind::Budget(temen_kernel::BudgetId::ROOT),
                },
            ],
            ..RunConfig::default()
        },
        |label, out| {
            assert_eq!(
                out.exit,
                ContextExit::Returned(vec![428_345]),
                "{label}: SharedRegion readonly + seal_write checks failed"
            );
        },
    );

    // Part 3: Writing into a read-only SharedRegion mapping traps `Trap::MemoryFault` on all engines.
    let write_trap_mod = parse(
        r#"
memory 20
data 32768 "addrspace"
func () -> (i64) {
block 0 () {
  vh0 = i32.const 0
  vpa = i64.const 32768
  vla = i64.const 9
  vas = call.cap 4294967295 2 (i64, i64) -> (i32) vh0 (vpa, vla)
  v64k = i64.const 65536
  vz = i64.const 0
  vwin = i64.const 131072
  vro_p = i32.const 1
  vreg = call.cap 3 4 (i64) -> (i32) vas (v64k)
  vro64 = call.cap 4 6 () -> (i64) vreg ()
  vro = i32.wrap_i64 vro64
  vm = call.cap 4 0 (i64, i64, i64, i32) -> (i64) vro (vwin, vz, v64k, vro_p)
  v99 = i64.const 99
  i64.store vwin v99
  return vm
}
}
"#,
    );
    run_all_engines(
        &write_trap_mod,
        &[],
        |mode, _is_jit| RunConfig {
            mode,
            initial_grants: vec![InitialGrant {
                name: "addrspace".into(),
                kind: GrantKind::AddressSpace {
                    base: 0,
                    size: u64::MAX,
                },
            }],
            ..RunConfig::default()
        },
        |label, out| {
            assert_eq!(
                out.exit,
                ContextExit::Trapped(Trap::MemoryFault),
                "{label}: store to RO SharedRegion mapping must trap MemoryFault"
            );
        },
    );

    // Part 4: Cross-engine durable freeze/thaw preserves both `sealed_write` and RO handle attenuation.
    let dur = parse(
        r#"
memory 20
type 0 () -> (i64)
type 1 interface { checkpoint: 0 }
import 0 interface "host_snap" 1
data 32768 "addrspace"
func () -> (i64) {
block 0 () {
  vh0 = i32.const 0
  vpa = i64.const 32768
  vla = i64.const 9
  vas = call.cap 4294967295 2 (i64, i64) -> (i32) vh0 (vpa, vla)
  v64k = i64.const 65536
  vz = i64.const 0
  vwin1 = i64.const 131072
  vwin2 = i64.const 196608
  vrw = i32.const 3
  vro_p = i32.const 1

  ; Region A: write 777, unmap RW, seal_write(), remap RO at win1.
  vreg_a = call.cap 3 4 (i64) -> (i32) vas (v64k)
  vm_a1 = call.cap 4 0 (i64, i64, i64, i32) -> (i64) vreg_a (vwin1, vz, v64k, vrw)
  v777 = i64.const 777
  i64.store vwin1 v777
  vu_a = call.cap 4 1 (i64, i64) -> (i64) vreg_a (vwin1, v64k)
  vs_a = call.cap 4 7 () -> (i64) vreg_a ()
  vm_a_ro = call.cap 4 0 (i64, i64, i64, i32) -> (i64) vreg_a (vwin1, vz, v64k, vro_p)

  ; Region B: keep unsealed, mint attenuated RO handle `vro_b`.
  vreg_b = call.cap 3 4 (i64) -> (i32) vas (v64k)
  vro_b64 = call.cap 4 6 () -> (i64) vreg_b ()
  vro_b = i32.wrap_i64 vro_b64

  ; Freeze here!
  vchk = call.import 0.checkpoint ()

  ; After thaw:
  ; 1. Region A is STILL sealed: RW map on `vreg_a` returns -EACCES (-13); RO read at win1 is 777.
  ve_a = call.cap 4 0 (i64, i64, i64, i32) -> (i64) vreg_a (vwin2, vz, v64k, vrw)
  vval_a = i64.load vwin1
  ; 2. `vro_b` is STILL attenuated RO: RW map returns -EACCES (-13), while `vreg_b` RW map succeeds (0)!
  ve_b_ro = call.cap 4 0 (i64, i64, i64, i32) -> (i64) vro_b (vwin2, vz, v64k, vrw)
  vok_b_rw = call.cap 4 0 (i64, i64, i64, i32) -> (i64) vreg_b (vwin2, vz, v64k, vrw)

  ; Expected: 777 - (-13) - (-13) + 0 = 803
  vt1 = i64.sub vval_a ve_a
  vt2 = i64.sub vt1 ve_b_ro
  vt3 = i64.add vt2 vok_b_rw
  return vt3
}
}
"#,
    );
    let digest = module_digest(&dur);
    let make_freeze_cfg = |mode: RunMode| {
        let cap = FreezeOnCallCap::new(true);
        let cap_ctl = Arc::clone(&cap);
        let mut router = CapRouter::new();
        router.route_type(100, cap);
        RunConfig {
            mode,
            caps: Arc::new(router),
            on_domain_created: Some(Arc::new(move |_id, ctl| {
                *cap_ctl.ctl.lock().unwrap() = Some(ctl);
            })),
            initial_grants: vec![
                InitialGrant {
                    name: "host_snap".into(),
                    kind: GrantKind::Host {
                        type_id: 100,
                        inner_handle: 0,
                    },
                },
                InitialGrant {
                    name: "addrspace".into(),
                    kind: GrantKind::AddressSpace {
                        base: 0,
                        size: u64::MAX,
                    },
                },
            ],
            ..RunConfig::default()
        }
    };
    let make_thaw_cfg = |mode: RunMode| {
        let mut router = CapRouter::new();
        router.route_type(100, FreezeOnCallCap::new(false));
        RunConfig {
            mode,
            caps: Arc::new(router),
            initial_grants: vec![InitialGrant {
                name: "host_snap".into(),
                kind: GrantKind::Host {
                    type_id: 100,
                    inner_handle: 0,
                },
            }],
            ..RunConfig::default()
        }
    };

    let bc_eng = compile_bytecode(&dur).expect("compile bc");
    let snap_bc = run(
        bc_eng.clone(),
        0,
        &[],
        make_freeze_cfg(RunMode::Cooperative),
    )
    .snapshot
    .expect("bc freeze snapshot");
    let thawed_bc = thaw(
        bc_eng.clone(),
        digest,
        0,
        &snap_bc,
        make_thaw_cfg(RunMode::Cooperative),
    )
    .expect("thaw bc->bc");
    assert_eq!(thawed_bc.exit, ContextExit::Returned(vec![803]));

    #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
    {
        let clif_eng = compile_cranelift(&dur).expect("compile clif");
        let thawed_clif = thaw(
            clif_eng.clone(),
            digest,
            0,
            &snap_bc,
            make_thaw_cfg(RunMode::Parallel),
        )
        .expect("thaw bc->clif");
        assert_eq!(thawed_clif.exit, ContextExit::Returned(vec![803]));

        let snap_clif = run(clif_eng, 0, &[], make_freeze_cfg(RunMode::Parallel))
            .snapshot
            .expect("clif freeze snapshot");
        let thawed_back = thaw(
            bc_eng,
            digest,
            0,
            &snap_clif,
            make_thaw_cfg(RunMode::Cooperative),
        )
        .expect("thaw clif->bc");
        assert_eq!(thawed_back.exit, ContextExit::Returned(vec![803]));
    }
}

// -----------------------------------------------------------------------------
// 13. Fused data-plane ring doorbells: SharedRegion op 8 (`notify_and_wait`)
//     and RegionPost op 2 (`signal_and_wait`) (#3312).
// -----------------------------------------------------------------------------

#[test]
fn shared_region_fused_notify_and_wait_ping_pong_and_errors() {
    // SharedRegion layout (mapped at win = 65536):
    //   off 0  : bell_a (i32) — written by worker, waited on by main
    //   off 64 : bell_b (i32) — written by main, waited on by worker
    //   off 128: payload (i64) — incremented by both sides on each turn
    //
    // Main runs 250 ping-pong rounds with worker via `SharedRegion op 8`:
    //   call.cap 4 8 (notify_off: i64, wake_count: i64, wait_off: i64, expected: i64, timeout_ns: i64) -> (i64)
    // Also checks fail-closed `-EINVAL` on unaligned / OOB offsets and `timeout_ns == 0`
    // (`WAIT_TIMED_OUT` vs `WAIT_NOT_EQUAL`).
    let mut m = parse(
        r#"
memory 19
func () -> (i64) {
block 0 () {
  vh0 = i32.const 0
  vp = i64.const 28672
  vl = i64.const 6
  vmh = call.cap 4294967295 2 (i64, i64) -> (i32) vh0 (vp, vl)

  v64k = i64.const 65536
  vreg = call.cap 3 4 (i64) -> (i32) vmh (v64k)
  vz = i64.const 0
  vrw = i32.const 3
  vm1 = call.cap 4 0 (i64, i64, i64, i32) -> (i64) vreg (v64k, vz, v64k, vrw)

  ; Error checks: unaligned notify_off (2), unaligned wait_off (6), OOB offset (65536) -> -EINVAL (-22)
  v1 = i64.const 1
  v2 = i64.const 2
  v6 = i64.const 6
  v64 = i64.const 64
  ve_unalign_n = call.cap 4 8 (i64, i64, i64, i64, i64) -> (i64) vreg (v2, v1, vz, vz, vz)
  ve_unalign_w = call.cap 4 8 (i64, i64, i64, i64, i64) -> (i64) vreg (vz, v1, v6, vz, vz)
  ve_oob = call.cap 4 8 (i64, i64, i64, i64, i64) -> (i64) vreg (vz, v1, v64k, vz, vz)

  ; timeout_ns == 0: bell_a == 0 -> WAIT_TIMED_OUT (2); expected 7 != 0 -> WAIT_NOT_EQUAL (1)
  v7 = i64.const 7
  vt_eq = call.cap 4 8 (i64, i64, i64, i64, i64) -> (i64) vreg (v64, vz, vz, vz, vz)
  vt_ne = call.cap 4 8 (i64, i64, i64, i64, i64) -> (i64) vreg (v64, vz, vz, v7, vz)

  vo = i64.const 16384
  i64.store vo ve_unalign_n offset=0
  i64.store vo ve_unalign_w offset=8
  i64.store vo ve_oob offset=16
  i64.store vo vt_eq offset=24
  i64.store vo vt_ne offset=32

  ; Spawn worker thread passing (vreg as i64, v64k)
  vreg64 = i64.extend_i32_u vreg
  vth = thread.spawn 1 vreg64 v64k
  br 1 (vz)
}
block 1 (vi: i64) {
  vrounds = i64.const 250
  vdone = i64.ge_u vi vrounds
  br_if vdone 5 () 2 (vi)
}
block 2 (vi: i64) {
  v1 = i64.const 1
  vpay_addr = i64.const 65664
  vb_addr = i64.const 65600
  vnext = i64.add vi v1
  vcur = i64.atomic.load vpay_addr
  vpnext = i64.add vcur v1
  i64.atomic.store vpay_addr vpnext
  vnext32 = i32.wrap_i64 vnext
  i32.atomic.store vb_addr vnext32
  br 3 (vi)
}
block 3 (vexp: i64) {
  va_addr = i64.const 65536
  vgot = i32.atomic.load va_addr
  vgot64 = i64.extend_i32_u vgot
  vready = i64.ne vgot64 vexp
  br_if vready 4 (vexp) 6 (vexp)
}
block 4 (vexp: i64) {
  v1 = i64.const 1
  vnext_i = i64.add vexp v1
  br 1 (vnext_i)
}
block 5 () {
  vjs, vjv = thread.join vth
  vpay_addr = i64.const 65664
  vfinal = i64.atomic.load vpay_addr
  vo = i64.const 16384
  i64.store vo vfinal offset=40
  return vfinal
}
block 6 (vexp: i64) {
  vz = i64.const 0
  v1 = i64.const 1
  v64 = i64.const 64
  vinf = i64.const -1
  vw = call.cap 4 8 (i64, i64, i64, i64, i64) -> (i64) vreg (v64, v1, vz, vexp, vinf)
  br 3 (vexp)
}
}
func (i64, i64) -> (i64) {
block 0 (vreg64: i64, vbase: i64) {
  vreg = i32.wrap_i64 vreg64
  vz = i64.const 0
  br 1 (vz)
}
block 1 (vi: i64) {
  vrounds = i64.const 250
  vdone = i64.ge_u vi vrounds
  br_if vdone 6 () 2 (vi)
}
block 2 (vexp: i64) {
  v64 = i64.const 64
  vb_addr = i64.add vbase v64
  vgot = i32.atomic.load vb_addr
  vgot64 = i64.extend_i32_u vgot
  vready = i64.ne vgot64 vexp
  br_if vready 4 (vexp) 3 (vexp)
}
block 3 (vexp: i64) {
  vz = i64.const 0
  v64 = i64.const 64
  vinf = i64.const -1
  vw = call.cap 4 8 (i64, i64, i64, i64, i64) -> (i64) vreg (vz, vz, v64, vexp, vinf)
  br 2 (vexp)
}
block 4 (vi: i64) {
  v1 = i64.const 1
  v128 = i64.const 128
  vrounds = i64.const 250
  vpay_addr = i64.add vbase v128
  vnext = i64.add vi v1
  vcur = i64.atomic.load vpay_addr
  vpnext = i64.add vcur v1
  i64.atomic.store vpay_addr vpnext
  vnext32 = i32.wrap_i64 vnext
  i32.atomic.store vbase vnext32
  vlast = i64.ge_u vnext vrounds
  br_if vlast 5 (vnext) 7 (vnext)
}
block 5 (vnext: i64) {
  vz = i64.const 0
  v1 = i64.const 1
  v64 = i64.const 64
  vw_last = call.cap 4 8 (i64, i64, i64, i64, i64) -> (i64) vreg (vz, v1, v64, vnext, vz)
  br 1 (vnext)
}
block 6 () {
  vrounds = i64.const 250
  return vrounds
}
block 7 (vnext: i64) {
  vz = i64.const 0
  v1 = i64.const 1
  v64 = i64.const 64
  vinf = i64.const -1
  vw2 = call.cap 4 8 (i64, i64, i64, i64, i64) -> (i64) vreg (vz, v1, v64, vnext, vinf)
  br 1 (vnext)
}
}
"#,
    );
    push_str(&mut m, 28672, b"memory");

    run_all_engines(
        &m,
        &[],
        |mode, _clif| RunConfig {
            mode,
            initial_grants: vec![InitialGrant {
                name: "memory".into(),
                kind: GrantKind::AddressSpace {
                    base: 0,
                    size: u64::MAX,
                },
            }],
            ..RunConfig::default()
        },
        |label, out| {
            assert_eq!(
                out.exit,
                ContextExit::Returned(vec![500]),
                "{label}: 250 ping-pong rounds (2 increments/round) must sum to 500"
            );
            let read = |off: u64| read_i64(out, 16384 + off);
            assert_eq!(
                read(0),
                temen_ir::errno::EINVAL,
                "{label}: unaligned notify_off"
            );
            assert_eq!(
                read(8),
                temen_ir::errno::EINVAL,
                "{label}: unaligned wait_off"
            );
            assert_eq!(read(16), temen_ir::errno::EINVAL, "{label}: OOB offset");
            assert_eq!(
                read(24),
                i64::from(temen_kernel::WAIT_TIMED_OUT),
                "{label}: timeout=0 eq"
            );
            assert_eq!(
                read(32),
                i64::from(temen_kernel::WAIT_NOT_EQUAL),
                "{label}: timeout=0 ne"
            );
            assert_eq!(read(40), 500, "{label}: final payload");
        },
    );
}

#[test]
fn region_post_fused_signal_and_wait_ping_pong_and_fail_closed() {
    // SharedRegion mapped at win = 65536:
    //   off 0  : main's RegionPost block (badge u64 at +0, seq u32 at +8 -> addr 65544)
    //   off 64 : worker's RegionPost block (badge u64 at +64, seq u32 at +72 -> addr 65608)
    //
    // 1. Fail-closed checks BEFORE signalling:
    //    - misaligned wait_addr (65545) -> -EINVAL (-22), worker badge & seq stay 0
    //    - unmapped wait_addr (524288)  -> -EFAULT (-14), worker badge & seq stay 0
    // 2. 100-round ping-pong using `RegionPost op 2` (`signal_and_wait(wait_addr, expected, -1)`):
    //    - Main signals `post_to_worker` (badge 0x05) and waits on `main_seq` (addr 65544) == i
    //    - Worker waits on `worker_seq` (addr 65608) == i, then signals `post_to_main` (badge 0x0A)
    //      and waits on `worker_seq == i + 1` in a single crossing.
    let mut m = parse(
        r#"
memory 19
func () -> (i64) {
block 0 () {
  vh0 = i32.const 0
  vp = i64.const 28672
  vl = i64.const 6
  vmh = call.cap 4294967295 2 (i64, i64) -> (i32) vh0 (vp, vl)

  v64k = i64.const 65536
  vreg = call.cap 3 4 (i64) -> (i32) vmh (v64k)
  vz = i64.const 0
  vrw = i32.const 3
  vm1 = call.cap 4 0 (i64, i64, i64, i32) -> (i64) vreg (v64k, vz, v64k, vrw)

  ; Mint two RegionPost handles: post_to_main (off 0, badge 0x0A) and post_to_worker (off 64, badge 0x05)
  v64 = i64.const 64
  vb_main = i64.const 10
  vb_work = i64.const 5
  vpost_m = call.cap 4 5 (i64, i64) -> (i32) vreg (vz, vb_main)
  vpost_w = call.cap 4 5 (i64, i64) -> (i32) vreg (v64, vb_work)

  ; Fail-closed checks on post_w BEFORE any signal: badge & seq at off 64/72 must stay 0!
  vbad_align = i64.const 65545
  vbad_unmap = i64.const 524288
  ve_align = call.cap 5 2 (i64, i64, i64) -> (i64) vpost_w (vbad_align, vz, vz)
  ve_fault = call.cap 5 2 (i64, i64, i64) -> (i64) vpost_w (vbad_unmap, vz, vz)
  vbadge_before = i64.load v64k offset=64
  vseq_before = i32.load v64k offset=72
  vseq_before64 = i64.extend_i32_u vseq_before

  vo = i64.const 16384
  i64.store vo ve_align offset=0
  i64.store vo ve_fault offset=8
  i64.store vo vbadge_before offset=16
  i64.store vo vseq_before64 offset=24

  ; Spawn worker with (vpost_m as i64, worker_seq_addr = 65608)
  vpost_m64 = i64.extend_i32_u vpost_m
  vwseq_addr = i64.const 65608
  vth = thread.spawn 1 vpost_m64 vwseq_addr
  br 1 (vz)
}
block 1 (vi: i64) {
  vrounds = i64.const 100
  vdone = i64.ge_u vi vrounds
  br_if vdone 5 () 2 (vi)
}
block 2 (vi: i64) {
  vmseq_addr = i64.const 65544
  vinf = i64.const -1
  vw = call.cap 5 2 (i64, i64, i64) -> (i64) vpost_w (vmseq_addr, vi, vinf)
  br 3 (vi)
}
block 3 (vexp: i64) {
  vmseq_addr = i64.const 65544
  vgot = i32.atomic.load vmseq_addr
  vgot64 = i64.extend_i32_u vgot
  vok = i64.ne vgot64 vexp
  br_if vok 4 (vexp) 6 (vexp)
}
block 4 (vexp: i64) {
  v1 = i64.const 1
  vnext = i64.add vexp v1
  br 1 (vnext)
}
block 5 () {
  vjs, vjv = thread.join vth
  v64k = i64.const 65536
  vm_badge = i64.load v64k offset=0
  vm_seq = i32.load v64k offset=8
  vm_seq64 = i64.extend_i32_u vm_seq
  vw_badge = i64.load v64k offset=64
  vw_seq = i32.load v64k offset=72
  vw_seq64 = i64.extend_i32_u vw_seq

  vo = i64.const 16384
  i64.store vo vm_badge offset=32
  i64.store vo vm_seq64 offset=40
  i64.store vo vw_badge offset=48
  i64.store vo vw_seq64 offset=56
  return vm_seq64
}
block 6 (vexp: i64) {
  vmseq_addr = i64.const 65544
  vinf = i64.const -1
  vexp32 = i32.wrap_i64 vexp
  vrw2 = i32.atomic.wait vmseq_addr vexp32 vinf
  br 3 (vexp)
}
}
func (i64, i64) -> (i64) {
block 0 (vpost_m64: i64, vwseq_addr: i64) {
  vpost_m = i32.wrap_i64 vpost_m64
  vz = i64.const 0
  br 1 (vz)
}
block 1 (vi: i64) {
  vrounds = i64.const 100
  vdone = i64.ge_u vi vrounds
  br_if vdone 6 () 2 (vi)
}
block 2 (vexp: i64) {
  vgot = i32.atomic.load vwseq_addr
  vgot64 = i64.extend_i32_u vgot
  vok = i64.ne vgot64 vexp
  br_if vok 4 (vexp) 3 (vexp)
}
block 3 (vexp: i64) {
  vinf = i64.const -1
  vexp32 = i32.wrap_i64 vexp
  vw = i32.atomic.wait vwseq_addr vexp32 vinf
  br 2 (vexp)
}
block 4 (vi: i64) {
  v1 = i64.const 1
  vrounds = i64.const 100
  vnext = i64.add vi v1
  vlast = i64.ge_u vnext vrounds
  br_if vlast 5 (vnext) 7 (vnext)
}
block 5 (vnext: i64) {
  vsig = call.cap 5 0 () -> (i64) vpost_m ()
  br 1 (vnext)
}
block 6 () {
  vrounds = i64.const 100
  return vrounds
}
block 7 (vnext: i64) {
  vinf = i64.const -1
  vw2 = call.cap 5 2 (i64, i64, i64) -> (i64) vpost_m (vwseq_addr, vnext, vinf)
  br 1 (vnext)
}
}
"#,
    );
    push_str(&mut m, 28672, b"memory");

    run_all_engines(
        &m,
        &[],
        |mode, _clif| RunConfig {
            mode,
            initial_grants: vec![InitialGrant {
                name: "memory".into(),
                kind: GrantKind::AddressSpace {
                    base: 0,
                    size: u64::MAX,
                },
            }],
            ..RunConfig::default()
        },
        |label, out| {
            assert_eq!(
                out.exit,
                ContextExit::Returned(vec![100]),
                "{label}: 100 ping-pong RegionPost rounds"
            );
            let read = |off: u64| read_i64(out, 16384 + off);
            assert_eq!(
                read(0),
                temen_ir::errno::EINVAL,
                "{label}: misaligned wait_addr"
            );
            assert_eq!(
                read(8),
                temen_ir::errno::EFAULT,
                "{label}: unmapped wait_addr"
            );
            assert_eq!(
                read(16),
                0,
                "{label}: failed signal_and_wait must not OR badge"
            );
            assert_eq!(
                read(24),
                0,
                "{label}: failed signal_and_wait must not bump seq"
            );
            assert_eq!(read(32), 10, "{label}: main badge");
            assert_eq!(read(40), 100, "{label}: main seq");
            assert_eq!(read(48), 5, "{label}: worker badge");
            assert_eq!(read(56), 100, "{label}: worker seq");
        },
    );
}

/// Reproducible ring-doorbell ping-pong micro-benchmark (`#3312`) comparing:
/// - **separate**: `atomic.notify` followed by `i32.atomic.wait` (2 crossings/turn)
/// - **fused**: `SharedRegion op 8` (`notify_and_wait`) (1 crossing/turn + single queue lock)
///
/// Run with:
/// `cargo test -p temen-runtime --release --test runtime_caps bench_fused_vs_separate_ring_ping_pong -- --ignored --nocapture`
#[test]
#[ignore]
fn bench_fused_vs_separate_ring_ping_pong() {
    use std::time::Instant;
    const ROUNDS: i64 = 2_000;

    let build_mod = |fused: bool| {
        let main_wait_blk = if fused {
            r#"block 6 (vexp: i64) {
  vz = i64.const 0
  v1 = i64.const 1
  v64 = i64.const 64
  vinf = i64.const -1
  vw = call.cap 4 8 (i64, i64, i64, i64, i64) -> (i64) vreg (v64, v1, vz, vexp, vinf)
  br 3 (vexp)
}"#
        } else {
            r#"block 6 (vexp: i64) {
  v1_32 = i32.const 1
  vb_addr = i64.const 65600
  va_addr = i64.const 65536
  vinf = i64.const -1
  vn = atomic.notify vb_addr v1_32
  vexp32 = i32.wrap_i64 vexp
  vw = i32.atomic.wait va_addr vexp32 vinf
  br 3 (vexp)
}"#
        };
        let worker_wait_blk = if fused {
            r#"block 7 (vnext: i64) {
  vz = i64.const 0
  v1 = i64.const 1
  v64 = i64.const 64
  vinf = i64.const -1
  vw2 = call.cap 4 8 (i64, i64, i64, i64, i64) -> (i64) vreg (vz, v1, v64, vnext, vinf)
  br 1 (vnext)
}"#
        } else {
            r#"block 7 (vnext: i64) {
  v1_32 = i32.const 1
  v64 = i64.const 64
  vb_addr = i64.add vbase v64
  vinf = i64.const -1
  vn = atomic.notify vbase v1_32
  vnext32 = i32.wrap_i64 vnext
  vw2 = i32.atomic.wait vb_addr vnext32 vinf
  br 1 (vnext)
}"#
        };
        let mut m = parse(&format!(
            r#"
memory 19
func () -> (i64) {{
block 0 () {{
  vh0 = i32.const 0
  vp = i64.const 28672
  vl = i64.const 6
  vmh = call.cap 4294967295 2 (i64, i64) -> (i32) vh0 (vp, vl)
  v64k = i64.const 65536
  vreg = call.cap 3 4 (i64) -> (i32) vmh (v64k)
  vz = i64.const 0
  vrw = i32.const 3
  vm1 = call.cap 4 0 (i64, i64, i64, i32) -> (i64) vreg (v64k, vz, v64k, vrw)
  vreg64 = i64.extend_i32_u vreg
  vth = thread.spawn 1 vreg64 v64k
  br 1 (vz)
}}
block 1 (vi: i64) {{
  vrounds = i64.const {ROUNDS}
  vdone = i64.ge_u vi vrounds
  br_if vdone 5 () 2 (vi)
}}
block 2 (vi: i64) {{
  v1 = i64.const 1
  vb_addr = i64.const 65600
  vnext = i64.add vi v1
  vnext32 = i32.wrap_i64 vnext
  i32.atomic.store vb_addr vnext32
  br 3 (vi)
}}
block 3 (vexp: i64) {{
  va_addr = i64.const 65536
  vgot = i32.atomic.load va_addr
  vgot64 = i64.extend_i32_u vgot
  vready = i64.ne vgot64 vexp
  br_if vready 4 (vexp) 6 (vexp)
}}
block 4 (vexp: i64) {{
  v1 = i64.const 1
  vnext_i = i64.add vexp v1
  br 1 (vnext_i)
}}
block 5 () {{
  vjs, vjv = thread.join vth
  return vjv
}}
{main_wait_blk}
}}
func (i64, i64) -> (i64) {{
block 0 (vreg64: i64, vbase: i64) {{
  vreg = i32.wrap_i64 vreg64
  vz = i64.const 0
  br 1 (vz)
}}
block 1 (vi: i64) {{
  vrounds = i64.const {ROUNDS}
  vdone = i64.ge_u vi vrounds
  br_if vdone 6 () 2 (vi)
}}
block 2 (vexp: i64) {{
  v64 = i64.const 64
  vb_addr = i64.add vbase v64
  vgot = i32.atomic.load vb_addr
  vgot64 = i64.extend_i32_u vgot
  vready = i64.ne vgot64 vexp
  br_if vready 4 (vexp) 3 (vexp)
}}
block 3 (vexp: i64) {{
  v64 = i64.const 64
  vb_addr = i64.add vbase v64
  vinf = i64.const -1
  vexp32 = i32.wrap_i64 vexp
  vw = i32.atomic.wait vb_addr vexp32 vinf
  br 2 (vexp)
}}
block 4 (vi: i64) {{
  v1 = i64.const 1
  vrounds = i64.const {ROUNDS}
  vnext = i64.add vi v1
  vnext32 = i32.wrap_i64 vnext
  i32.atomic.store vbase vnext32
  vlast = i64.ge_u vnext vrounds
  br_if vlast 5 (vnext) 7 (vnext)
}}
block 5 (vnext: i64) {{
  v1_32 = i32.const 1
  vn = atomic.notify vbase v1_32
  br 1 (vnext)
}}
block 6 () {{
  vrounds = i64.const {ROUNDS}
  return vrounds
}}
{worker_wait_blk}
}}
"#
        ));
        push_str(&mut m, 28672, b"memory");
        m
    };

    let sep_mod = build_mod(false);
    let fused_mod = build_mod(true);
    for (tag, mode) in [
        ("bc-coop", RunMode::Cooperative),
        ("bc-par", RunMode::Parallel),
    ] {
        let sep_eng = compile_bytecode(&sep_mod).unwrap();
        let fused_eng = compile_bytecode(&fused_mod).unwrap();
        let mk_cfg = || RunConfig {
            mode,
            initial_grants: vec![InitialGrant {
                name: "memory".into(),
                kind: GrantKind::AddressSpace {
                    base: 0,
                    size: u64::MAX,
                },
            }],
            ..RunConfig::default()
        };
        let t0 = Instant::now();
        let o_sep = run(sep_eng, 0, &[], mk_cfg());
        let dt_sep = t0.elapsed();
        assert_eq!(o_sep.exit, ContextExit::Returned(vec![ROUNDS]));

        let t1 = Instant::now();
        let o_fused = run(fused_eng, 0, &[], mk_cfg());
        let dt_fused = t1.elapsed();
        assert_eq!(o_fused.exit, ContextExit::Returned(vec![ROUNDS]));

        println!(
            "{tag}: separate={:.2} us/rt  fused={:.2} us/rt  ratio={:.2}x",
            dt_sep.as_secs_f64() * 1e6 / ROUNDS as f64,
            dt_fused.as_secs_f64() * 1e6 / ROUNDS as f64,
            dt_sep.as_secs_f64() / dt_fused.as_secs_f64()
        );
    }
}

// =================================================================================================
// #3443 & #3444: AddressSpace::map_any, PROT_NONE reservations, PROT_EXCL,
// SharedRegion::map_any(..., repeat), and durable TAG_VA_RESERVATIONS freeze/thaw
// =================================================================================================

#[test]
fn address_space_map_any_align_holes_excl_and_attenuated() {
    // Exercises:
    // 1. `map_any(ps, 0, RW)` picks low-address free VA above initial 64 KiB window and works R/W.
    // 2. `map_any(ps, 256 KiB, RW)` honors power-of-two alignment (256 KiB).
    // 3. `vm_map(a1, ps, RW | PROT_EXCL)` returns `-EEXIST` over an already-mapped page.
    // 4. `vm_unmap(a1, ps)` + `map_any(ps, 0, RW)` deterministically reuses the freed hole `a1`.
    // 5. `AddressSpace.sub` constrains `map_any` inside `[sub_base, sub_base + 2*ps)` and returns
    //    `-ENOMEM` once exhausted.
    let mut m = parse(
        r#"
memory 16
func () -> (i64) {
block 0 () {
  vn = i64.const 28672
  vl = i64.const 6
  vas = self.resolve vn vl
  vsn = i64.const 28688
  vsl = i64.const 6
  vsub = self.resolve vsn vsl

  vps = call.cap 3 3 () -> (i64) vas ()
  v0 = i64.const 0
  vrw = i32.const 3
  vexcl = i32.const 19

  va1 = call.cap 3 5 (i64, i64, i32) -> (i64) vas (vps, v0, vrw)
  vval = i64.const 1311768467463790320
  i64.store va1 vval
  vgot1 = i64.load va1

  valign = i64.const 262144
  va2 = call.cap 3 5 (i64, i64, i32) -> (i64) vas (vps, valign, vrw)
  vmask = i64.const 262143
  vrem = i64.and va2 vmask

  vdup = call.cap 3 0 (i64, i64, i32) -> (i64) vas (va1, vps, vexcl)

  vu = call.cap 3 1 (i64, i64) -> (i64) vas (va1, vps)
  va3 = call.cap 3 5 (i64, i64, i32) -> (i64) vas (vps, v0, vrw)

  vs1 = call.cap 3 5 (i64, i64, i32) -> (i64) vsub (vps, v0, vrw)
  vs2 = call.cap 3 5 (i64, i64, i32) -> (i64) vsub (vps, v0, vrw)
  vs3 = call.cap 3 5 (i64, i64, i32) -> (i64) vsub (vps, v0, vrw)

  vout = i64.const 32768
  i64.store vout va1
  vout8 = i64.const 32776
  i64.store vout8 vgot1
  vout16 = i64.const 32784
  i64.store vout16 va2
  vout24 = i64.const 32792
  i64.store vout24 vrem
  vout32 = i64.const 32800
  i64.store vout32 vdup
  vout40 = i64.const 32808
  i64.store vout40 vu
  vout48 = i64.const 32816
  i64.store vout48 va3
  vout56 = i64.const 32824
  i64.store vout56 vs1
  vout64 = i64.const 32832
  i64.store vout64 vs2
  vout72 = i64.const 32840
  i64.store vout72 vs3
  return vps
}
}
"#,
    );
    push_str(&mut m, 28672, b"memory");
    push_str(&mut m, 28688, b"submem");

    let sub_sz = 2 * temen_mem::host_page_size();
    run_all_engines(
        &m,
        &[],
        |mode, _| RunConfig {
            mode,
            reserved_size_log2: Some(24),
            initial_grants: vec![
                InitialGrant {
                    name: "memory".into(),
                    kind: GrantKind::AddressSpace {
                        base: 0,
                        size: u64::MAX,
                    },
                },
                InitialGrant {
                    name: "submem".into(),
                    kind: GrantKind::AddressSpace {
                        base: 4_194_304,
                        size: sub_sz,
                    },
                },
            ],
            ..RunConfig::default()
        },
        |tag, out| {
            let ContextExit::Returned(vals) = &out.exit else {
                panic!("{tag}: expected Returned, got {:?}", out.exit);
            };
            let ps = vals[0];
            assert!(ps >= 4096 && (ps & (ps - 1)) == 0, "{tag}: bad ps={ps}");
            let a1 = read_i64(out, 32768);
            let got1 = read_i64(out, 32776);
            let a2 = read_i64(out, 32784);
            let rem = read_i64(out, 32792);
            let dup = read_i64(out, 32800);
            let u = read_i64(out, 32808);
            let a3 = read_i64(out, 32816);
            let s1 = read_i64(out, 32824);
            let s2 = read_i64(out, 32832);
            let s3 = read_i64(out, 32840);
            assert_eq!(a1, 65536, "{tag}: first map_any should land at initial end");
            assert_eq!(got1, 1_311_768_467_463_790_320, "{tag}: r/w data");
            assert_eq!(rem, 0, "{tag}: 256 KiB alignment violated (a2={a2:#x})");
            assert!(a2 >= 262_144, "{tag}: aligned VA a2={a2:#x}");
            assert_eq!(dup, errno::EEXIST, "{tag}: PROT_EXCL must return -EEXIST");
            assert_eq!(u, 0, "{tag}: unmap must succeed");
            assert_eq!(a3, a1, "{tag}: map_any must deterministically reuse hole");
            assert_eq!(
                s1, 0,
                "{tag}: attenuated sub map_any returns sub-relative 0"
            );
            assert_eq!(s2, ps, "{tag}: attenuated sub second map_any returns +ps");
            assert_eq!(
                s3,
                errno::ENOMEM,
                "{tag}: attenuated sub exhaustion -> -ENOMEM"
            );
        },
    );
}

#[test]
fn address_space_prot_none_reservation_lazy_commit_and_budget() {
    // Tight memory budget: declared 64 KiB + 128 KiB tail headroom (total 192 KiB).
    // 1. Reserve 1 MiB PROT_NONE via `map_any` -> MUST succeed at zero Budget.mem cost!
    // 2. `map_any(ps, 0, RW)` -> MUST NOT collide with [res, res + 1 MiB) (placed after it).
    // 3. `vm_map(res, ps, RW | PROT_EXCL)` -> MUST fail with `-EEXIST` (reservation holds VA).
    // 4. `vm_protect(res, ps, RW)` -> lazily commits 1 page inside reservation (below `mapped`!),
    //    stores/loads cleanly, and charges Budget.mem.
    // 5. `vm_protect(res, ps, 0)` -> refunds Budget.mem while KEEPING the VA reservation intact
    //    (a subsequent `map_any(ps, 0, RW)` still avoids `[res, res + 1 MiB)`!).
    // 6. `vm_unmap(res, 1 MiB)` -> releases VA reservation so `map_any(ps, 0, RW)` can reuse `res`.
    let mut m = parse(
        r#"
memory 16
func () -> (i64) {
block 0 () {
  vn = i64.const 28672
  vl = i64.const 6
  vas = self.resolve vn vl

  vps = call.cap 3 3 () -> (i64) vas ()
  v0 = i64.const 0
  vnone = i32.const 0
  vrw = i32.const 3
  vexcl = i32.const 19
  v1m = i64.const 1048576
  v64k = i64.const 65536

  vres = call.cap 3 5 (i64, i64, i32) -> (i64) vas (v1m, v64k, vnone)

  vother = call.cap 3 5 (i64, i64, i32) -> (i64) vas (vps, v0, vrw)

  vex = call.cap 3 0 (i64, i64, i32) -> (i64) vas (vres, vps, vexcl)

  vp1 = call.cap 3 2 (i64, i64, i32) -> (i64) vas (vres, vps, vrw)
  vmagic = i64.const 1311768465159500612
  i64.store vres vmagic
  vread = i64.load vres

  vp2 = call.cap 3 2 (i64, i64, i32) -> (i64) vas (vres, vps, vnone)
  vafter_decommit = call.cap 3 5 (i64, i64, i32) -> (i64) vas (vps, v0, vrw)

  vu = call.cap 3 1 (i64, i64) -> (i64) vas (vres, v1m)
  vreused = call.cap 3 5 (i64, i64, i32) -> (i64) vas (vps, v0, vrw)

  vout0 = i64.const 32768
  i64.store vout0 vres
  vout1 = i64.const 32776
  i64.store vout1 vother
  vout2 = i64.const 32784
  i64.store vout2 vex
  vout3 = i64.const 32792
  i64.store vout3 vp1
  vout4 = i64.const 32800
  i64.store vout4 vread
  vout5 = i64.const 32808
  i64.store vout5 vp2
  vout6 = i64.const 32816
  i64.store vout6 vafter_decommit
  vout7 = i64.const 32824
  i64.store vout7 vu
  vout8 = i64.const 32832
  i64.store vout8 vreused
  return vps
}
}
"#,
    );
    push_str(&mut m, 28672, b"memory");

    let tight_mem = 65536 + 3 * temen_mem::host_page_size().max(65536);
    run_all_engines(
        &m,
        &[],
        |mode, _| RunConfig {
            mode,
            reserved_size_log2: Some(24),
            limits: Limits {
                mem: tight_mem,
                ..Limits::default()
            },
            initial_grants: vec![InitialGrant {
                name: "memory".into(),
                kind: GrantKind::AddressSpace {
                    base: 0,
                    size: u64::MAX,
                },
            }],
            ..RunConfig::default()
        },
        |tag, out| {
            let ContextExit::Returned(_) = &out.exit else {
                panic!("{tag}: expected Returned, got {:?}", out.exit);
            };
            let res = read_i64(out, 32768);
            let other = read_i64(out, 32776);
            let ex = read_i64(out, 32784);
            let p1 = read_i64(out, 32792);
            let read = read_i64(out, 32800);
            let p2 = read_i64(out, 32808);
            let after_decommit = read_i64(out, 32816);
            let u = read_i64(out, 32824);
            let reused = read_i64(out, 32832);
            assert_eq!(res, 65536, "{tag}: 1 MiB reservation at 64 KiB");
            assert!(
                other >= res + 1_048_576,
                "{tag}: other ({other:#x}) must not collide with reservation [{res:#x}, {:#x})",
                res + 1_048_576
            );
            assert_eq!(
                ex,
                errno::EEXIST,
                "{tag}: PROT_EXCL on reservation -> -EEXIST"
            );
            assert_eq!(p1, 0, "{tag}: lazy vm_protect commit inside reservation");
            assert_eq!(read, 1_311_768_465_159_500_612, "{tag}: committed page r/w");
            assert_eq!(p2, 0, "{tag}: decommit vm_protect(None)");
            assert!(
                after_decommit >= res + 1_048_576,
                "{tag}: decommit keeps VA reservation (got {after_decommit:#x})"
            );
            assert_eq!(u, 0, "{tag}: vm_unmap full reservation");
            assert_eq!(reused, res, "{tag}: after vm_unmap, map_any reuses res VA");
        },
    );
}

#[test]
fn shared_region_map_any_single_and_mirrored_circular_queue() {
    // Exercises `SharedRegion.map_any(region_off, len, prot, repeat)` (op 9):
    // - `repeat = 1`: maps region at kernel-chosen VA.
    // - `repeat = 2`: maps two adjacent mirrored aliases `[ring, ring + sz)` and
    //   `[ring + sz, ring + 2*sz)` for a zero-copy circular queue.
    // - An 8-byte write straddling `ring + sz - 4` wraps seamlessly into `ring + 0`, and
    //   an 8-byte load from `ring + sz - 4` reads back the exact 64-bit value!
    // - A subsequent `map_any` does not collide with either half of `[ring, ring + 2*sz)`.
    // - Invalid `repeat` (0 or 17) returns `-EINVAL`.
    let mut m = parse(
        r#"
memory 16
func () -> (i64) {
block 0 () {
  vn = i64.const 28672
  vl = i64.const 6
  vas = self.resolve vn vl

  v64k = i64.const 65536
  vreg = call.cap 3 4 (i64) -> (i32) vas (v64k)
  vgran = call.cap 4 3 () -> (i64) vreg ()
  v0 = i64.const 0
  vrw = i32.const 3
  vrep1 = i32.const 1
  vrep2 = i32.const 2
  vrep0 = i32.const 0
  vrep17 = i32.const 17

  vbad0 = call.cap 4 9 (i64, i64, i32, i32) -> (i64) vreg (v0, vgran, vrw, vrep0)
  vbad17 = call.cap 4 9 (i64, i64, i32, i32) -> (i64) vreg (v0, vgran, vrw, vrep17)

  vsingle = call.cap 4 9 (i64, i64, i32, i32) -> (i64) vreg (v0, vgran, vrw, vrep1)

  vring = call.cap 4 9 (i64, i64, i32, i32) -> (i64) vreg (v0, vgran, vrw, vrep2)

  v4 = i64.const 4
  vstraddle = i64.add vring vgran
  vstraddle2 = i64.sub vstraddle v4
  vpat = i64.const 1234605616436508552
  i64.store vstraddle2 vpat

  vback = i64.load vstraddle2
  vwrap_hi = i32.load vring
  vsingle_hi = i32.load vsingle

  vps = call.cap 3 3 () -> (i64) vas ()
  vnext = call.cap 3 5 (i64, i64, i32) -> (i64) vas (vps, v0, vrw)

  vout0 = i64.const 32768
  i64.store vout0 vgran
  vout1 = i64.const 32776
  i64.store vout1 vbad0
  vout2 = i64.const 32784
  i64.store vout2 vbad17
  vout3 = i64.const 32792
  i64.store vout3 vsingle
  vout4 = i64.const 32800
  i64.store vout4 vring
  vout5 = i64.const 32808
  i64.store vout5 vback
  vout6 = i64.const 32816
  vwrap_hi64 = i64.extend_i32_u vwrap_hi
  i64.store vout6 vwrap_hi64
  vout7 = i64.const 32824
  vsingle_hi64 = i64.extend_i32_u vsingle_hi
  i64.store vout7 vsingle_hi64
  vout8 = i64.const 32832
  i64.store vout8 vnext
  return v0
}
}
"#,
    );
    push_str(&mut m, 28672, b"memory");

    run_all_engines(
        &m,
        &[],
        |mode, _| RunConfig {
            mode,
            reserved_size_log2: Some(24),
            initial_grants: vec![InitialGrant {
                name: "memory".into(),
                kind: GrantKind::AddressSpace {
                    base: 0,
                    size: u64::MAX,
                },
            }],
            ..RunConfig::default()
        },
        |tag, out| {
            let ContextExit::Returned(_) = &out.exit else {
                panic!("{tag}: expected Returned, got {:?}", out.exit);
            };
            let gran = read_i64(out, 32768);
            let bad0 = read_i64(out, 32776);
            let bad17 = read_i64(out, 32784);
            let single = read_i64(out, 32792);
            let ring = read_i64(out, 32800);
            let back = read_i64(out, 32808);
            let wrap_hi = read_i64(out, 32816);
            let single_hi = read_i64(out, 32824);
            let next = read_i64(out, 32832);
            assert_eq!(bad0, errno::EINVAL, "{tag}: repeat=0 -> -EINVAL");
            assert_eq!(bad17, errno::EINVAL, "{tag}: repeat=17 -> -EINVAL");
            assert!(single >= 65536, "{tag}: single={single:#x}");
            assert!(
                ring >= single + gran,
                "{tag}: ring={ring:#x} vs single={single:#x}"
            );
            assert_eq!(back, 0x1122_3344_5566_7788, "{tag}: straddling 8-byte read");
            assert_eq!(
                wrap_hi, 0x1122_3344,
                "{tag}: wrapped high 4 bytes at ring+0"
            );
            assert_eq!(
                single_hi, 0x1122_3344,
                "{tag}: live alias visible in single mapping"
            );
            assert!(
                next >= ring + 2 * gran || next < ring,
                "{tag}: next ({next:#x}) must not collide with mirrored ring [{ring:#x}, {:#x})",
                ring + 2 * gran
            );
        },
    );
}

#[test]
fn durable_va_reservations_survive_freeze_thaw_and_external_region_refuses() {
    // 1. Guest reserves 512 KiB PROT_NONE via `map_any`, commits its first page via `vm_protect`,
    //    writes a sentinel, triggers freeze via cap 100 op 0, and after thaw:
    //    - calls `map_any(ps, 0, RW)` -> MUST NOT collide with [res, res + 512 KiB)!
    //    - calls `vm_protect(res + ps, ps, RW)` -> commits second page inside thawed reservation!
    //    - verifies sentinel survived and returns 1 if all invariants hold.
    let (mut dur, _digest) = parse_durable(
        r#"
memory 16
func () -> (i64) {
block 0 () {
  vn = i64.const 28672
  vl = i64.const 6
  vas = self.resolve vn vl
  vfn = i64.const 28688
  vfl = i64.const 6
  vfrz = self.resolve vfn vfl

  vps = call.cap 3 3 () -> (i64) vas ()
  v0 = i64.const 0
  vnone = i32.const 0
  vrw = i32.const 3
  v512k = i64.const 524288
  v64k = i64.const 65536

  vres = call.cap 3 5 (i64, i64, i32) -> (i64) vas (v512k, v64k, vnone)
  vp0 = call.cap 3 2 (i64, i64, i32) -> (i64) vas (vres, vps, vrw)
  vsent = i64.const 72623859790382856
  i64.store vres vsent

  vtick = call.cap 100 0 (i64) -> (i64) vfrz (vp0)

  vpost = call.cap 3 5 (i64, i64, i32) -> (i64) vas (vps, v0, vrw)

  vres1 = i64.add vres vps
  vp1 = call.cap 3 2 (i64, i64, i32) -> (i64) vas (vres1, vps, vrw)
  vsent2 = i64.const 723685415025709073
  i64.store vres1 vsent2
  vgot0 = i64.load vres
  vgot1 = i64.load vres1

  vout0 = i64.const 32768
  i64.store vout0 vres
  vout1 = i64.const 32776
  i64.store vout1 vpost
  vout2 = i64.const 32784
  i64.store vout2 vp1
  vout3 = i64.const 32792
  i64.store vout3 vgot0
  vout4 = i64.const 32800
  i64.store vout4 vgot1
  return vtick
}
}
"#,
    );
    push_str(&mut dur, 28672, b"memory");
    push_str(&mut dur, 28688, b"freeze");
    let digest = module_digest(&dur);

    let freeze_on = |cranelift: bool| -> Vec<u8> {
        let cap = FreezeOnCallCap::new(true);
        let cap_for_hook = Arc::clone(&cap);
        let mut router = CapRouter::new();
        router.route_type(100, cap);
        let out = run(
            compile_for(&dur, cranelift),
            0,
            &[],
            RunConfig {
                mode: if cranelift {
                    RunMode::Parallel
                } else {
                    RunMode::Cooperative
                },
                reserved_size_log2: Some(24),
                module_digest: Some(digest),
                caps: Arc::new(router),
                initial_grants: vec![
                    InitialGrant {
                        name: "memory".into(),
                        kind: GrantKind::AddressSpace {
                            base: 0,
                            size: u64::MAX,
                        },
                    },
                    InitialGrant {
                        name: "freeze".into(),
                        kind: GrantKind::Host {
                            type_id: 100,
                            inner_handle: 1,
                        },
                    },
                    InitialGrant {
                        name: "freeze_auth".into(),
                        kind: GrantKind::FreezeAuthority,
                    },
                ],
                on_domain_created: Some(Arc::new(move |_id, ctl| {
                    *cap_for_hook.ctl.lock().unwrap() = Some(ctl);
                })),
                ..RunConfig::default()
            },
        );
        out.snapshot.expect("expected snapshot bytes")
    };

    let mut snaps = vec![("bc", freeze_on(false))];
    #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
    snaps.push(("cr", freeze_on(true)));

    for (src_tag, snap) in &snaps {
        let art =
            temen_snapshot::runtime::decode_runtime_artifact(snap).expect("decode v66 artifact");
        assert_eq!(
            art.va_reservations.len(),
            1,
            "{src_tag}: snapshot must record the 512 KiB PROT_NONE reservation"
        );
        assert_eq!(art.va_reservations[0].len, 524_288);

        let targets: Vec<(&str, bool)> = {
            #[allow(unused_mut)]
            let mut v = vec![("bc", false)];
            #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
            v.push(("cr", true));
            v
        };
        for (dst_tag, dst_cr) in targets {
            let mut router = CapRouter::new();
            router.route_type(100, FreezeOnCallCap::new(false));
            let out = thaw(
                compile_for(&dur, dst_cr),
                digest,
                0,
                snap,
                RunConfig {
                    mode: if dst_cr {
                        RunMode::Parallel
                    } else {
                        RunMode::Cooperative
                    },
                    caps: Arc::new(router),
                    ..RunConfig::default()
                },
            )
            .expect("thaw v66 va_reservations");
            let ContextExit::Returned(_) = out.exit else {
                panic!(
                    "{src_tag}->{dst_tag}: expected Returned, got {:?}",
                    out.exit
                );
            };
            let res = read_i64(&out, 32768);
            let post = read_i64(&out, 32776);
            let p1 = read_i64(&out, 32784);
            let got0 = read_i64(&out, 32792);
            let got1 = read_i64(&out, 32800);
            assert!(
                post >= res + 524_288,
                "{src_tag}->{dst_tag}: post-thaw map_any ({post:#x}) collided with thawed reservation [{res:#x}, {:#x})",
                res + 524_288
            );
            assert_eq!(
                p1, 0,
                "{src_tag}->{dst_tag}: post-thaw commit in reservation"
            );
            assert_eq!(
                got0, 72_623_859_790_382_856,
                "{src_tag}->{dst_tag}: pre-freeze bytes"
            );
            assert_eq!(
                got1, 723_685_415_025_709_073,
                "{src_tag}->{dst_tag}: post-thaw bytes"
            );
        }
    }

    // 2. External `SharedBacking` with `outside_writers = true` mapped via `SharedRegion.map_any`
    //    must fail closed on freeze (`snapshot == None`).
    let mut ext_mod = parse(
        r#"
memory 16
func () -> (i64) {
block 0 () {
  vn = i64.const 28672
  vl = i64.const 3
  vreg = self.resolve vn vl
  vfn = i64.const 28688
  vfl = i64.const 6
  vfrz = self.resolve vfn vfl

  v0 = i64.const 0
  vgran = call.cap 4 3 () -> (i64) vreg ()
  vrw = i32.const 3
  vrep1 = i32.const 1
  va = call.cap 4 9 (i64, i64, i32, i32) -> (i64) vreg (v0, vgran, vrw, vrep1)
  vtick = call.cap 100 0 (i64) -> (i64) vfrz (va)
  return vtick
}
}
"#,
    );
    push_str(&mut ext_mod, 28672, b"ext");
    push_str(&mut ext_mod, 28688, b"freeze");
    let ext_digest = module_digest(&ext_mod);
    let rt = Runtime::new(Limits::default(), RunMode::Cooperative);
    let ext_reg = rt
        .alloc_shared_region(65536, true) // outside_writers = true!
        .expect("alloc outside_writers shared region");
    let cap = FreezeOnCallCap::new(true);
    let cap_hook = Arc::clone(&cap);
    let mut router = CapRouter::new();
    router.route_type(100, cap);
    let out_ext = run_module(
        &ext_mod,
        0,
        &[],
        RunConfig {
            mode: RunMode::Cooperative,
            reserved_size_log2: Some(24),
            module_digest: Some(ext_digest),
            caps: Arc::new(router),
            initial_grants: vec![
                InitialGrant {
                    name: "ext".into(),
                    kind: GrantKind::SharedRegion(ext_reg),
                },
                InitialGrant {
                    name: "freeze".into(),
                    kind: GrantKind::Host {
                        type_id: 100,
                        inner_handle: 1,
                    },
                },
                InitialGrant {
                    name: "freeze_auth".into(),
                    kind: GrantKind::FreezeAuthority,
                },
            ],
            on_domain_created: Some(Arc::new(move |_id, ctl| {
                *cap_hook.ctl.lock().unwrap() = Some(ctl);
            })),
            ..RunConfig::default()
        },
    )
    .expect("run with external outside_writers SharedRegion");
    assert!(
        out_ext.snapshot.is_none(),
        "freeze must fail closed when SharedRegion mapped via map_any has outside_writers == true"
    );
}

/// `#2555`: `self.exec_module` (op 13) replaces the running image natively on both Bytecode
/// (Cooperative & Parallel) and Cranelift via unified `temen-runtime` `ReplaceImage` + `HostUnwind`,
/// and returns `-ENOENT` cleanly without unwinding on an invalid module handle.
#[test]
fn exec_module_native_on_cranelift_and_bytecode_2555() {
    let target = parse(
        r#"
memory 16
func () -> (i64) {
block 0 () {
  v = i64.const 42
  return v
}
}
"#,
    );
    let mut caller = parse(
        r#"
memory 16
func () -> (i64) {
block 0 () {
  vp = i64.const 28672
  vl = i64.const 6
  vh = self.resolve vp vl
  vh64 = i64.extend_i32_s vh
  vz = i64.const 0
  v16 = i64.const 16
  v0 = i32.const 0
  ; First test an invalid handle (-99) returns -ENOENT without unwinding.
  vbad = i64.const -99
  verr = call.cap 4294967295 13 (i64, i64, i64, i64, i64) -> (i64) v0 (vbad, vz, vz, vz, v16)
  venoent = i64.const -2
  vok = i64.eq verr venoent
  br_if vok 1() 2()
}
block 1 () {
  vr = call.cap 4294967295 13 (i64, i64, i64, i64, i64) -> (i64) v0 (vh64, vz, vz, vz, v16)
  return vr
}
block 2 () {
  vfail = i64.const -999
  return vfail
}
}
"#,
    );
    push_str(&mut caller, 28672, b"target");

    run_all_engines(
        &caller,
        &[],
        |mode, clif| RunConfig {
            mode,
            initial_grants: vec![InitialGrant {
                name: "target".into(),
                kind: GrantKind::Module(compile_for(&target, clif)),
            }],
            ..RunConfig::default()
        },
        |tag, out| {
            assert_eq!(
                out.exit,
                ContextExit::Returned(vec![42]),
                "{tag}: self.exec_module must return 42 from replaced image"
            );
        },
    );
}

/// `#1682`: `ModuleLoader` and modules minted via `ModuleLoader.from_bytes` survive Freeze/Thaw
/// (including cross-engine Bytecode <-> Cranelift thaw), while failing closed when the restoring
/// host withholds `ModuleLoader` / matching `GrantKind::Module` authority (INVARIANTS #3).
#[test]
fn module_loader_and_loaded_modules_durable_freeze_thaw_1682() {
    let child_mod = parse(
        r#"
memory 16
func () -> (i64) {
block 0 () {
  v = i64.const 42
  return v
}
}
"#,
    );
    let child_bytes = temen_encode::encode_module(&child_mod);
    let child_len = child_bytes.len() as u64;

    let mut parent = parse(&format!(
        r#"
memory 16
func () -> (i64) {{
block 0 () {{
  vpl = i64.const 28672
  vll = i64.const 6
  vldr = self.resolve vpl vll

  vpi = i64.const 28688
  vli = i64.const 4
  vinst = self.resolve vpi vli

  vpf = i64.const 28704
  vlf = i64.const 6
  vfrz = self.resolve vpf vlf

  vpb = i64.const 28720
  vlb = i64.const 6
  vbud = self.resolve vpb vlb

  vir = i64.const 32768
  vir_len = i64.const {child_len}
  ; Mint a module BEFORE freeze using ModuleLoader.from_bytes (cap 7, op 0).
  vmod1 = call.cap 7 0 (i64, i64) -> (i32) vldr (vir, vir_len)

  ; Trigger freeze while holding both ModuleLoader (`vldr`) and minted module (`vmod1`).
  _tick = call.cap 100 0 () -> (i64) vfrz ()

  ; After thaw: spawn & join child 1 from pre-freeze minted handle `vmod1`.
  vrec = i64.const 49152
  vrec_mod = i64.const 49160
  vrec_bud = i64.const 49164
  i32.store vrec_bud vbud
  i32.store vrec_mod vmod1
  vc1 = call.cap 6 0 (i64) -> (i32) vinst (vrec)
  vs1, vv1 = call.cap 6 1 (i32) -> (i64, i64) vinst (vc1)

  ; After thaw: use restored ModuleLoader `vldr` to mint a second module and spawn & join it.
  vmod2 = call.cap 7 0 (i64, i64) -> (i32) vldr (vir, vir_len)
  i32.store vrec_mod vmod2
  vc2 = call.cap 6 0 (i64) -> (i32) vinst (vrec)
  vs2, vv2 = call.cap 6 1 (i32) -> (i64, i64) vinst (vc2)

  vsum = i64.add vv1 vv2
  vbad = i64.or vs1 vs2
  vres = i64.add vsum vbad
  return vres
}}
}}
"#
    ));
    push_str(&mut parent, 28672, b"loader");
    push_str(&mut parent, 28688, b"inst");
    push_str(&mut parent, 28704, b"freeze");
    push_str(&mut parent, 28720, b"budget");
    // Keep RO `child_bytes` ([32768, 49152)) and RW `SpawnRec` ([49152, 65536)) on distinct
    // 16 KiB pages so Apple Silicon hosts never mprotect the writable SpawnRec read-only.
    parent.data.push(Data {
        offset: 32768,
        readonly: true,
        bytes: child_bytes.clone(),
    });
    parent.data.push(Data {
        offset: 49152,
        readonly: false,
        bytes: SpawnRec {
            size_log2: 16,
            pager: u32::MAX,
            modh: 0,
            budget: 0,
            grants_ptr: 0,
            grants_n: 0,
            args: (0, 0),
            region: -1,
            child_off: 0,
        }
        .encode(),
    });
    let parent_digest = module_digest(&parent);

    let make_cfg = |mode: RunMode, with_loader: bool, arm_freeze: bool| {
        let cap = FreezeOnCallCap::new(arm_freeze);
        let cap_hook = Arc::clone(&cap);
        let mut router = CapRouter::new();
        router.route_type(100, cap);
        let mut grants = vec![
            InitialGrant {
                name: "inst".into(),
                kind: GrantKind::Instantiator,
            },
            InitialGrant {
                name: "budget".into(),
                kind: GrantKind::Budget(temen_kernel::BudgetId::ROOT),
            },
            InitialGrant {
                name: "freeze".into(),
                kind: GrantKind::Host {
                    type_id: 100,
                    inner_handle: 1,
                },
            },
            InitialGrant {
                name: "freeze_auth".into(),
                kind: GrantKind::FreezeAuthority,
            },
        ];
        if with_loader {
            grants.push(InitialGrant {
                name: "loader".into(),
                kind: GrantKind::ModuleLoader,
            });
        }
        RunConfig {
            mode,
            module_digest: Some(parent_digest),
            caps: Arc::new(router),
            initial_grants: grants,
            on_domain_created: if arm_freeze {
                Some(Arc::new(move |_id, ctl| {
                    *cap_hook.ctl.lock().unwrap() = Some(ctl);
                }))
            } else {
                None
            },
            ..RunConfig::default()
        }
    };

    // 1. Freeze on Bytecode -> thaw on Bytecode (and Cranelift) with ModuleLoader re-granted.
    let out_bc = run(
        compile_bytecode(&parent).expect("compile bc"),
        0,
        &[],
        make_cfg(RunMode::Cooperative, true, true),
    );
    let snap_bc = out_bc
        .snapshot
        .expect("domain holding ModuleLoader + minted module must freeze cleanly");

    let thawed_bc = thaw(
        compile_bytecode(&parent).expect("compile bc"),
        parent_digest,
        0,
        &snap_bc,
        make_cfg(RunMode::Cooperative, true, false),
    )
    .expect("thaw with ModuleLoader on Bytecode");
    assert_eq!(
        thawed_bc.exit,
        ContextExit::Returned(vec![84]),
        "Bytecode -> Bytecode thaw must use both pre-freeze minted module and restored loader"
    );

    // Authority check (INVARIANTS #3): withholding ModuleLoader on thaw must fail closed.
    let refused = thaw(
        compile_bytecode(&parent).expect("compile bc"),
        parent_digest,
        0,
        &snap_bc,
        make_cfg(RunMode::Cooperative, false, false),
    );
    assert!(
        refused.is_err(),
        "thaw without GrantKind::ModuleLoader must fail closed"
    );

    #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
    {
        let thawed_cross = thaw(
            compile_cranelift(&parent).expect("compile clif"),
            parent_digest,
            0,
            &snap_bc,
            make_cfg(RunMode::Parallel, true, false),
        )
        .expect("Bytecode -> Cranelift cross-engine thaw with ModuleLoader");
        assert_eq!(
            thawed_cross.exit,
            ContextExit::Returned(vec![84]),
            "Bytecode -> Cranelift thaw must recompile minted module and keep loader live"
        );

        let out_clif = run(
            compile_cranelift(&parent).expect("compile clif"),
            0,
            &[],
            make_cfg(RunMode::Parallel, true, true),
        );
        let snap_clif = out_clif
            .snapshot
            .expect("Cranelift domain holding ModuleLoader + minted module must freeze");
        let thawed_clif = thaw(
            compile_cranelift(&parent).expect("compile clif"),
            parent_digest,
            0,
            &snap_clif,
            make_cfg(RunMode::Parallel, true, false),
        )
        .expect("Cranelift -> Cranelift thaw with ModuleLoader");
        assert_eq!(
            thawed_clif.exit,
            ContextExit::Returned(vec![84]),
            "Cranelift -> Cranelift thaw must succeed"
        );
    }

    // 2. Host-granted `GrantKind::Module` (without `ModuleLoader`): re-resolves by digest on thaw
    //    and fails closed with `DigestMismatch` when withheld.
    let mut host_mod_parent = parse(
        r#"
memory 16
func () -> (i64) {
block 0 () {
  vpm = i64.const 28672
  vlm = i64.const 5
  vmod = self.resolve vpm vlm

  vpi = i64.const 28688
  vli = i64.const 4
  vinst = self.resolve vpi vli

  vpf = i64.const 28704
  vlf = i64.const 6
  vfrz = self.resolve vpf vlf

  vpb = i64.const 28720
  vlb = i64.const 6
  vbud = self.resolve vpb vlb

  _tick = call.cap 100 0 () -> (i64) vfrz ()

  vrec = i64.const 40960
  vrec_mod = i64.const 40968
  vrec_bud = i64.const 40972
  i32.store vrec_bud vbud
  i32.store vrec_mod vmod
  vc = call.cap 6 0 (i64) -> (i32) vinst (vrec)
  vs, vv = call.cap 6 1 (i32) -> (i64, i64) vinst (vc)
  vres = i64.add vv vs
  return vres
}
}
"#,
    );
    push_str(&mut host_mod_parent, 28672, b"child");
    push_str(&mut host_mod_parent, 28688, b"inst");
    push_str(&mut host_mod_parent, 28704, b"freeze");
    push_str(&mut host_mod_parent, 28720, b"budget");
    host_mod_parent.data.push(Data {
        offset: 40960,
        readonly: false,
        bytes: SpawnRec {
            size_log2: 16,
            pager: u32::MAX,
            modh: 0,
            budget: 0,
            grants_ptr: 0,
            grants_n: 0,
            args: (0, 0),
            region: -1,
            child_off: 0,
        }
        .encode(),
    });
    let hmp_digest = module_digest(&host_mod_parent);
    let make_hm_cfg = |with_child: bool, arm_freeze: bool| {
        let cap = FreezeOnCallCap::new(arm_freeze);
        let cap_hook = Arc::clone(&cap);
        let mut router = CapRouter::new();
        router.route_type(100, cap);
        let mut grants = vec![
            InitialGrant {
                name: "inst".into(),
                kind: GrantKind::Instantiator,
            },
            InitialGrant {
                name: "budget".into(),
                kind: GrantKind::Budget(temen_kernel::BudgetId::ROOT),
            },
            InitialGrant {
                name: "freeze".into(),
                kind: GrantKind::Host {
                    type_id: 100,
                    inner_handle: 1,
                },
            },
            InitialGrant {
                name: "freeze_auth".into(),
                kind: GrantKind::FreezeAuthority,
            },
        ];
        if with_child {
            grants.push(InitialGrant {
                name: "child".into(),
                kind: GrantKind::Module(compile_bytecode(&child_mod).expect("child bc")),
            });
        }
        RunConfig {
            mode: RunMode::Cooperative,
            module_digest: Some(hmp_digest),
            caps: Arc::new(router),
            initial_grants: grants,
            on_domain_created: if arm_freeze {
                Some(Arc::new(move |_id, ctl| {
                    *cap_hook.ctl.lock().unwrap() = Some(ctl);
                }))
            } else {
                None
            },
            ..RunConfig::default()
        }
    };
    let hm_snap = run(
        compile_bytecode(&host_mod_parent).expect("compile hmp"),
        0,
        &[],
        make_hm_cfg(true, true),
    )
    .snapshot
    .expect("host-granted Module must freeze");
    let hm_thaw = thaw(
        compile_bytecode(&host_mod_parent).expect("compile hmp"),
        hmp_digest,
        0,
        &hm_snap,
        make_hm_cfg(true, false),
    )
    .expect("thaw with matching GrantKind::Module");
    assert_eq!(hm_thaw.exit, ContextExit::Returned(vec![42]));
    let hm_withheld = thaw(
        compile_bytecode(&host_mod_parent).expect("compile hmp"),
        hmp_digest,
        0,
        &hm_snap,
        make_hm_cfg(false, false),
    )
    .expect("withholding an unused host Module grant attenuates cleanly");
    assert_eq!(
        hm_withheld.exit,
        ContextExit::Trapped(Trap::CapFault),
        "using a withheld host GrantKind::Module after thaw must trap CapFault"
    );
}

#[test]
fn manifest_op_arity_rejects_c_abi_vm_map_1524() {
    // 4-param C-ABI `vm_map(addr, len, prot, flags)` does NOT match canonical 3-param
    // `AddressSpace::map(addr, len, prot)` and must NOT auto-bind (#1524).
    let bad = parse(
        r#"
memory 18
import 0 "vm_map" (i64, i64, i32, i32) -> (i64)
func () -> (i64) {
block 0 () {
  va = i64.const 262144
  vl = i64.const 65536
  vp = i32.const 3
  vf = i32.const 0
  vr = call.import 0 (va, vl, vp, vf)
  return vr
}
}
"#,
    );
    let make_cfg = |mode: RunMode, _clif: bool| RunConfig {
        mode,
        reserved_size_log2: Some(20),
        initial_grants: vec![InitialGrant {
            name: "memory".into(),
            kind: GrantKind::AddressSpace {
                base: 0,
                size: u64::MAX,
            },
        }],
        ..RunConfig::default()
    };
    run_all_engines(&bad, &[], make_cfg, |label, out| {
        assert_eq!(
            out.exit,
            ContextExit::Trapped(Trap::CapFault),
            "{label}: 4-param C-ABI vm_map must refuse auto-bind and trap CapFault"
        );
    });

    // Canonical 3-param `vm_map(addr, len, prot)` MUST bind and succeed.
    let good = parse(
        r#"
memory 18
import 0 "vm_map" (i64, i64, i32) -> (i64)
func () -> (i64) {
block 0 () {
  va = i64.const 262144
  vl = i64.const 65536
  vp = i32.const 3
  vr = call.import 0 (va, vl, vp)
  return vr
}
}
"#,
    );
    run_all_engines(&good, &[], make_cfg, |label, out| {
        assert_eq!(
            out.exit,
            ContextExit::Returned(vec![0]),
            "{label}: canonical 3-param vm_map must auto-bind and succeed"
        );
    });
}

#[cfg(unix)]
#[test]
fn file_backed_shared_region_truncation_traps_without_sigbus_3005() {
    use std::io::Write;
    use temen_kernel::MemSpaceId;
    use temen_mem::SharedMem;
    use temen_runtime::RuntimeSharedRegion;

    struct TruncateCap {
        file: Mutex<std::fs::File>,
    }
    impl CapHandler for TruncateCap {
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
            let f = self.file.lock().unwrap();
            f.set_len(0).expect("truncate backing file to 0");
            CapOutcome::Ready(vec![0])
        }
    }

    let mut m = parse(
        r#"
memory 18
func () -> (i64) {
block 0 () {
  vpr = i64.const 28672
  vlr = i64.const 3
  vreg = self.resolve vpr vlr

  vpt = i64.const 28688
  vlt = i64.const 5
  vtrunc = self.resolve vpt vlt

  voff = i64.const 262144
  vz = i64.const 0
  vlen = i64.const 65536
  vrw = i32.const 3
  _mr = call.cap 4 0 (i64, i64, i64, i32) -> (i64) vreg (voff, vz, vlen, vrw)

  ; Initial load reads the written byte (0x42) before truncation.
  vbefore = i64.load voff
  vsave = i64.const 16384
  i64.store vsave vbefore

  ; Host truncates backing file to 0 bytes; subsequent load must trap MemoryFault (no SIGBUS).
  _tr = call.cap 200 0 () -> (i64) vtrunc ()
  vafter = i64.load voff
  return vafter
}
}
"#,
    );
    push_str(&mut m, 28672, b"reg");
    push_str(&mut m, 28688, b"trunc");

    let run_one = |label: &str, mode: RunMode, cranelift: bool| {
        let mut path = std::env::temp_dir();
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        path.push(format!(
            "temen_3005_{}_{}_{}.bin",
            std::process::id(),
            label.replace(['(', ')', ' '], "_"),
            nanos
        ));
        let mut file = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(true)
            .open(&path)
            .expect("create temp backing file");
        let mut page = vec![0u8; 65536];
        page[0] = 0x42;
        file.write_all(&page).expect("seed backing page");
        file.sync_all().expect("sync backing file");

        let shm = SharedMem::try_from_file(&file, 65536).expect("SharedMem::try_from_file");
        let region = RuntimeSharedRegion::from_shared_mem(shm, 0x3005, MemSpaceId(0x3005), true);

        let mut router = CapRouter::new();
        router.route_type(
            200,
            Arc::new(TruncateCap {
                file: Mutex::new(file),
            }),
        );

        let cfg = RunConfig {
            mode,
            reserved_size_log2: Some(20),
            caps: Arc::new(router),
            initial_grants: vec![
                InitialGrant {
                    name: "reg".into(),
                    kind: GrantKind::SharedRegion(region),
                },
                InitialGrant {
                    name: "trunc".into(),
                    kind: GrantKind::Host {
                        type_id: 200,
                        inner_handle: 1,
                    },
                },
            ],
            ..RunConfig::default()
        };
        let eng = compile_for(&m, cranelift);
        let out = run(eng, 0, &[], cfg);
        let _ = std::fs::remove_file(&path);

        assert_eq!(
            read_i64(&out, 16384),
            0x42,
            "{label}: guest must read initial byte before truncation"
        );
        assert_eq!(
            out.exit,
            ContextExit::Trapped(Trap::MemoryFault),
            "{label}: guest load after file truncation must trap MemoryFault without host SIGBUS"
        );
        // Host-side GuestMem::read_bytes on the truncated mapped page must also fail cleanly.
        let mem = out.memory.as_ref().expect("guest memory");
        let mut buf = [0u8; 8];
        assert_eq!(
            mem.read_bytes(262144, &mut buf),
            Err(Trap::MemoryFault),
            "{label}: host read_bytes on truncated file-backed region must return MemoryFault"
        );
    };

    run_one("BytecodeCoop", RunMode::Cooperative, false);
    run_one("BytecodePar", RunMode::Parallel, false);
    #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
    run_one("Cranelift", RunMode::Parallel, true);
}

#[test]
fn address_space_map_any_2048_scaling_3525() {
    // 2,048 sequential AddressSpace::map_any calls (alternating 1-page RO and RW so runs don't
    // coalesce) must stay O(log R) and keep `page_run_count() == page_runs().len()`.
    let mut m = parse(
        r#"
memory 18
func () -> (i64) {
block 0 () {
  vp = i64.const 28672
  vl = i64.const 6
  vmh = self.resolve vp vl
  vpg = call.cap 3 3 () -> (i64) vmh ()
  vi0 = i64.const 0
  vsum0 = i64.const 0
  br 1 (vi0, vsum0)
}
block 1 (vi: i64, vsum: i64) {
  vn = i64.const 2048
  vdone = i64.ge_u vi vn
  br_if vdone 3 (vsum) 2 (vi, vsum)
}
block 2 (vi2: i64, vsum2: i64) {
  vone = i64.const 1
  vbit = i64.and vi2 vone
  ; Alternate RO (1) and RW (3) to stress run splitting & ProtTable tracking.
  vprot64 = i64.add vone vbit
  vprot64b = i64.add vprot64 vbit
  vprot = i32.wrap_i64 vprot64b
  vflags = i32.const 0
  vaddr = call.cap 3 5 (i64, i64, i32, i32) -> (i64) vmh (vpg, vpg, vprot, vflags)
  vok = i64.ge_s vaddr vone
  vok64 = i64.extend_i32_u vok
  vnext_sum = i64.add vsum2 vok64
  vnext_i = i64.add vi2 vone
  br 1 (vnext_i, vnext_sum)
}
block 3 (vres: i64) {
  return vres
}
}
"#,
    );
    push_str(&mut m, 28672, b"memory");

    let t0 = std::time::Instant::now();
    run_all_engines(
        &m,
        &[],
        |mode, _clif| RunConfig {
            mode,
            reserved_size_log2: Some(26), // 64 MiB reservation (fits 2,048 * 16 KiB on Apple Silicon)
            limits: Limits {
                mem: 128 * 1024 * 1024,
                fuel: 50_000_000,
                ..Limits::default()
            },
            initial_grants: vec![InitialGrant {
                name: "memory".into(),
                kind: GrantKind::AddressSpace {
                    base: 0,
                    size: u64::MAX,
                },
            }],
            ..RunConfig::default()
        },
        |label, out| {
            assert_eq!(
                out.exit,
                ContextExit::Returned(vec![2048]),
                "{label}: all 2048 map_any calls must succeed"
            );
            let mem = out.memory.as_ref().expect("guest memory");
            let runs = mem.page_runs();
            assert_eq!(
                mem.page_run_count(),
                runs.len() as u64,
                "{label}: O(1) page_run_count must match page_runs().len()"
            );
            assert!(
                runs.len() >= 2048,
                "{label}: expected >= 2048 alternating RO/RW runs, got {}",
                runs.len()
            );
        },
    );
    let _ = t0.elapsed();
}

#[test]
fn budget_tree_reclaims_across_sequential_children_2391() {
    use temen_runtime::DomainSession;

    let child = parse(
        r#"
memory 16
func () -> (i64) {
block 0 () {
  v = i64.const 7
  return v
}
}
"#,
    );

    let mut parent = parse(
        r#"
memory 16
func () -> (i64) {
block 0 () {
  vpm = i64.const 28672
  vlm = i64.const 5
  vmod = self.resolve vpm vlm

  vpi = i64.const 28688
  vli = i64.const 4
  vinst = self.resolve vpi vli

  vpb = i64.const 28704
  vlb = i64.const 6
  vbud = self.resolve vpb vlb

  vrec_mod = i64.const 40968
  i32.store vrec_mod vmod

  vi0 = i64.const 0
  vsum0 = i64.const 0
  br 1 (vi0, vsum0)
}
block 1 (vi: i64, vsum: i64) {
  vn = i64.const 200
  vdone = i64.ge_u vi vn
  br_if vdone 3 (vsum) 2 (vi, vsum)
}
block 2 (vi2: i64, vsum2: i64) {
  ; Budget.split(fuel=1_000_000, mem=1_048_576, tasks=4) -> child_budget
  vfuel = i64.const 1000000
  vmem = i64.const 1048576
  vtasks = i64.const 4
  vcb = call.cap 10 0 (i64, i64, i64) -> (i32) vbud (vfuel, vmem, vtasks)

  vrec = i64.const 40960
  vrec_bud = i64.const 40972
  i32.store vrec_bud vcb

  vc = call.cap 6 0 (i64) -> (i32) vinst (vrec)
  _st, vv = call.cap 6 1 (i32) -> (i64, i64) vinst (vc)
  ; Close child budget handle; slot must be reclaimed immediately.
  _cl = call.cap 10 3 () -> (i64) vcb ()

  vone = i64.const 1
  vnext_i = i64.add vi2 vone
  vnext_sum = i64.add vsum2 vv
  br 1 (vnext_i, vnext_sum)
}
block 3 (vres: i64) {
  return vres
}
}
"#,
    );
    push_str(&mut parent, 28672, b"child");
    push_str(&mut parent, 28688, b"inst");
    push_str(&mut parent, 28704, b"budget");
    parent.data.push(Data {
        offset: 40960,
        readonly: false,
        bytes: SpawnRec {
            size_log2: 16,
            pager: u32::MAX,
            modh: 0,
            budget: 0,
            grants_ptr: 0,
            grants_n: 0,
            args: (0, 0),
            region: -1,
            child_off: 0,
        }
        .encode(),
    });

    let run_one = |label: &str, mode: RunMode, cranelift: bool| {
        let cfg = RunConfig {
            mode,
            limits: Limits {
                mem: 64 * 1024 * 1024,
                fuel: 100_000_000,
                tasks: 32,
                ..Limits::default()
            },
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
                    name: "child".into(),
                    kind: GrantKind::Module(compile_for(&child, cranelift)),
                },
            ],
            ..RunConfig::default()
        };
        let mut session =
            DomainSession::new(compile_for(&parent, cranelift), cfg).expect("session");
        let out = session.call_func(0, &[]);
        assert_eq!(
            out.exit,
            ContextExit::Returned(vec![200 * 7]),
            "{label}: 200 sequential split/spawn/join/close cycles must return 1400"
        );
        assert_eq!(
            session.budgets().live_node_count(),
            1,
            "{label}: only root BudgetTree node should remain live after 200 cycles"
        );
        assert!(
            session.budgets().slot_capacity() <= 8,
            "{label}: BudgetTree slot_capacity must stay O(1) across 200 sequential cycles, got {}",
            session.budgets().slot_capacity()
        );
    };

    run_one("BytecodeCoop", RunMode::Cooperative, false);
    run_one("BytecodePar", RunMode::Parallel, false);
    #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
    run_one("Cranelift", RunMode::Parallel, true);
}

#[test]
fn fiber_notify_and_ready_pop_multiplex_across_engines() {
    // #2497: Single-thread scheduler multiplexes 3 parked guest fibers (including handle 0!)
    // over one `SharedRegion` `Post` doorbell via `self.fiber_notify` (op 17) and
    // `self.fiber_ready_pop` (op 18), woken out-of-order by a sibling thread.
    let module = parse(
        r#"
memory 18
data 32800 "addrspace"
func () -> (i64) {
block 0 () {
  vh0 = i32.const 0
  vpa = i64.const 32800
  vla = i64.const 9
  vas = call.cap 4294967295 2 (i64, i64) -> (i32) vh0 (vpa, vla)

  ; Empty ready queue must return -1 (distinct from valid handle 0 = (slot=0, gen=0)).
  vempty = call.cap 4294967295 18 () -> (i64) vh0 ()
  vm1 = i64.const -1
  vok_empty = i64.eq vempty vm1
  ve1 = i64.const -101
  br_if vok_empty 1 (vas) 9 (ve1)
}
block 1 (vas1: i32) {
  vh0 = i32.const 0
  v64k = i64.const 65536
  vz64 = i64.const 0
  vrw = i32.const 3
  vreg = call.cap 3 4 (i64) -> (i32) vas1 (v64k)
  vm = call.cap 4 0 (i64, i64, i64, i32) -> (i64) vreg (v64k, vz64, v64k, vrw)
  vbadge = i64.const 32
  vpost = call.cap 4 5 (i64, i64) -> (i32) vreg (vz64, vbadge)

  ; Arm fiber_notify doorbell: `self.fiber_notify(vpost)` (self_op::FIBER_NOTIFY = 17).
  varm = call.cap 4294967295 17 (i32) -> (i32) vh0 (vpost)
  vz32 = i32.const 0
  vok_arm = i32.eq varm vz32
  ve2 = i64.const -102
  br_if vok_arm 2 (vpost) 9 (ve2)
}
block 2 (vpost2: i32) {
  ; Spawn 3 fibers (slots 0, 1, 2 -> first handle is 0!) and resume each once so all 3 park.
  vfref = ref.func 1
  va0 = i64.const 0
  va1 = i64.const 1
  va2 = i64.const 2
  vf0 = cont.new vfref va0
  vf1 = cont.new vfref va1
  vf2 = cont.new vfref va2
  vz64 = i64.const 0
  vt0, vr0 = cont.resume vf0 vz64
  vt1, vr1 = cont.resume vf1 vz64
  vt2, vr2 = cont.resume vf2 vz64
  vparked = i32.const 3
  vp0 = i32.eq vt0 vparked
  vp1 = i32.eq vt1 vparked
  vp2 = i32.eq vt2 vparked
  vp01 = i32.and vp0 vp1
  vpall = i32.and vp01 vp2
  ; Also assert handle 0 was actually issued for vf0.
  vh_is_zero = i64.eq vf0 vz64
  vok_all = i32.and vpall vh_is_zero
  ve3 = i64.const -103
  br_if vok_all 3 (vpost2) 9 (ve3)
}
block 3 (vpost3: i32) {
  ; Spawn helper thread (func 2) that wakes fibers out-of-order: 2, 0, 1.
  vz64 = i64.const 0
  vth = thread.spawn 2 vz64 vz64
  br 4 (vpost3, vth, vz64, vz64)
}
block 4 (vpost4: i32, vth4: i32, vdone_n: i64, vsum: i64) {
  v3 = i64.const 3
  vall = i64.ge_s vdone_n v3
  br_if vall 7 (vpost4, vth4, vsum) 5 (vpost4, vth4, vdone_n, vsum)
}
block 5 (vpost5: i32, vth5: i32, vdone5: i64, vsum5: i64) {
  ; Read Post seq before draining ready queue (standard lost-wakeup-free pattern).
  vseq_addr = i64.const 65544
  vseq = i32.atomic.load vseq_addr
  vh0 = i32.const 0
  vfh = call.cap 4294967295 18 () -> (i64) vh0 ()
  vz64 = i64.const 0
  vhas = i64.ge_s vfh vz64
  br_if vhas 6 (vpost5, vth5, vdone5, vsum5, vfh) 8 (vpost5, vth5, vdone5, vsum5, vseq)
}
block 6 (vpost6: i32, vth6: i32, vdone6: i64, vsum6: i64, vfh6: i64) {
  vz64 = i64.const 0
  vret_tag = i32.const 1
  vtag, vval = cont.resume vfh6 vz64
  vis_done = i32.eq vtag vret_tag
  vone = i64.const 1
  vadd_n = select vis_done vone vz64
  vadd_v = select vis_done vval vz64
  vdone_next = i64.add vdone6 vadd_n
  vsum_next = i64.add vsum6 vadd_v
  br 4 (vpost6, vth6, vdone_next, vsum_next)
}
block 7 (vpost7: i32, vth7: i32, vsum7: i64) {
  vj_st, vj = thread.join vth7
  ; Verify badge 0x20 was stamped in Post control block at 65536.
  vbits_addr = i64.const 65536
  vbits = i64.load vbits_addr
  v32 = i64.const 32
  vmasked = i64.and vbits v32
  vhas_badge = i64.eq vmasked v32
  ; Clear notifier with -1, close Post, verify spent Post returns -EBADF (-9).
  vh0 = i32.const 0
  vm1_32 = i32.const -1
  vclr = call.cap 4294967295 17 (i32) -> (i32) vh0 (vm1_32)
  vcls = call.cap 5 1 () -> (i64) vpost7 ()
  vspent = call.cap 4294967295 17 (i32) -> (i32) vh0 (vpost7)
  vebadf = i32.const -9
  vis_ebadf = i32.eq vspent vebadf
  vok = i32.and vhas_badge vis_ebadf
  vbad = i64.const -104
  vres = select vok vsum7 vbad
  return vres
}
block 8 (vpost8: i32, vth8: i32, vdone8: i64, vsum8: i64, vseq8: i32) {
  vseq_addr = i64.const 65544
  vinf = i64.const -1
  vw = i32.atomic.wait vseq_addr vseq8 vinf
  br 4 (vpost8, vth8, vdone8, vsum8)
}
block 9 (verr: i64) {
  return verr
}
}

; Fiber body: arg0 = index k in {0, 1, 2}. Parks on futex word 32768 + k*4 until non-zero,
; then returns (k+1)*10 + loaded_word.
func (i64, i64) -> (i64) {
block 0 (vk: i64, vres_arg: i64) {
  v4 = i64.const 4
  voff = i64.mul vk v4
  vbase = i64.const 32768
  vaddr = i64.add vbase voff
  br 1 (vk, vaddr)
}
block 1 (vk1: i64, vaddr1: i64) {
  vcur = i32.atomic.load vaddr1
  vz32 = i32.const 0
  vzero = i32.eq vcur vz32
  br_if vzero 2 (vk1, vaddr1) 3 (vk1, vcur)
}
block 2 (vk2: i64, vaddr2: i64) {
  vz32 = i32.const 0
  vinf = i64.const -1
  vw = i32.atomic.wait vaddr2 vz32 vinf
  br 1 (vk2, vaddr2)
}
block 3 (vk3: i64, vval3: i32) {
  vone = i64.const 1
  vk1 = i64.add vk3 vone
  vten = i64.const 10
  vpart = i64.mul vk1 vten
  vw64 = i64.extend_i32_u vval3
  vout = i64.add vpart vw64
  return vout
}
}

; Helper thread: wakes fiber 2 (300), fiber 0 (100), fiber 1 (200).
func (i64, i64) -> (i64) {
block 0 (varg: i64, varg1: i64) {
  va2 = i64.const 32776
  vv2 = i32.const 300
  vone = i32.const 1
  i32.atomic.store va2 vv2
  vn2 = atomic.notify va2 vone

  va0 = i64.const 32768
  vv0 = i32.const 100
  i32.atomic.store va0 vv0
  vn0 = atomic.notify va0 vone

  va1 = i64.const 32772
  vv1 = i32.const 200
  i32.atomic.store va1 vv1
  vn1 = atomic.notify va1 vone

  vz = i64.const 0
  return vz
}
}
"#,
    );

    let mk_cfg = |mode: RunMode| RunConfig {
        mode,
        initial_grants: vec![InitialGrant {
            name: "addrspace".into(),
            kind: GrantKind::AddressSpace {
                base: 0,
                size: u64::MAX,
            },
        }],
        ..RunConfig::default()
    };

    run_all_engines(
        &module,
        &[],
        |mode, _is_jit| mk_cfg(mode),
        |label, out| {
            assert_eq!(
                out.exit,
                ContextExit::Returned(vec![660]),
                "{label}: self.fiber_notify + self.fiber_ready_pop must multiplex all 3 fibers (incl. handle 0) and return 660"
            );
        },
    );

    // Also verify inside a HeldDomain (`DomainSession::call_func`).
    for cranelift in {
        #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
        {
            vec![false, true]
        }
        #[cfg(not(all(feature = "cranelift", not(target_family = "wasm"))))]
        {
            vec![false]
        }
    } {
        let mut session = temen_runtime::DomainSession::new(
            compile_for(&module, cranelift),
            mk_cfg(RunMode::Parallel),
        )
        .expect("held session");
        let out = session.call_func(0, &[]);
        assert_eq!(
            out.exit,
            ContextExit::Returned(vec![660]),
            "Held(cranelift={cranelift}): fiber_notify + fiber_ready_pop must return 660"
        );
    }

    // Negative check: passing a non-Post capability (`addrspace`) to `self.fiber_notify` traps `CapFault`.
    let bad_type = parse(
        r#"
memory 18
data 32768 "addrspace"
func () -> (i64) {
block 0 () {
  vh0 = i32.const 0
  vp = i64.const 32768
  vl = i64.const 9
  vas = call.cap 4294967295 2 (i64, i64) -> (i32) vh0 (vp, vl)
  vr = call.cap 4294967295 17 (i32) -> (i32) vh0 (vas)
  vr64 = i64.extend_i32_s vr
  return vr64
}
}
"#,
    );
    run_all_engines(
        &bad_type,
        &[],
        |mode, _is_jit| mk_cfg(mode),
        |label, out| {
            assert_eq!(
                out.exit,
                ContextExit::Trapped(Trap::CapFault),
                "{label}: non-Post handle in self.fiber_notify must trap CapFault"
            );
        },
    );
}

#[test]
fn fiber_notify_durable_freeze_thaw_cross_engine() {
    // #2497 Durability (Invariant 14): freeze while `self.fiber_notify(post)` is armed on a
    // cut-internal `SharedRegion` and 2 fibers are parked on futexes; thaw across Bytecode and
    // Cranelift, verify `TAG_FIBER_NOTIFY` survives, thawed parked fibers populate `ready_fibers`
    // and ring the restored doorbell on thaw (without any extra `memory.notify`!), and both
    // fibers complete cleanly after their futex words open.
    let module = parse(
        r#"
memory 18
data 32800 "addrspace"
data 32816 "trig"
func () -> (i64) {
block 0 () {
  vh0 = i32.const 0
  vpa = i64.const 32800
  vla = i64.const 9
  vas = call.cap 4294967295 2 (i64, i64) -> (i32) vh0 (vpa, vla)
  vpt = i64.const 32816
  vlt = i64.const 4
  vtrig = call.cap 4294967295 2 (i64, i64) -> (i32) vh0 (vpt, vlt)

  v64k = i64.const 65536
  vz64 = i64.const 0
  vrw = i32.const 3
  vreg = call.cap 3 4 (i64) -> (i32) vas (v64k)
  vm = call.cap 4 0 (i64, i64, i64, i32) -> (i64) vreg (v64k, vz64, v64k, vrw)
  vbadge = i64.const 64
  vpost = call.cap 4 5 (i64, i64) -> (i32) vreg (vz64, vbadge)
  varm = call.cap 4294967295 17 (i32) -> (i32) vh0 (vpost)

  ; Spawn 2 fibers and resume both so they park on futexes 32768 and 32772.
  vfref = ref.func 1
  va0 = i64.const 0
  va1 = i64.const 1
  vf0 = cont.new vfref va0
  vf1 = cont.new vfref va1
  vt0, vr0 = cont.resume vf0 vz64
  vt1, vr1 = cont.resume vf1 vz64

  ; Trigger freeze while `fiber_notify` is armed and both fibers are parked.
  vfz = call.cap 100 0 () -> (i64) vtrig ()

  ; Post-thaw: open the futex words (NO `memory.notify`!) — thawed parked fibers MUST already
  ; be in `ready_fibers` and must have stamped badge 0x40 on the restored `Post` doorbell!
  vw0 = i64.const 32768
  vv7 = i32.const 7
  i32.atomic.store vw0 vv7
  vw1 = i64.const 32772
  vv35 = i32.const 35
  i32.atomic.store vw1 vv35

  vbits_addr = i64.const 65536
  vbits = i64.load vbits_addr
  v64 = i64.const 64
  vmasked = i64.and vbits v64
  vhas_badge = i64.eq vmasked v64
  br_if vhas_badge 1 (vz64, vz64) 5 ()
}
block 1 (vdone_n: i64, vsum: i64) {
  v2 = i64.const 2
  vall = i64.ge_s vdone_n v2
  br_if vall 4 (vsum) 2 (vdone_n, vsum)
}
block 2 (vdone2: i64, vsum2: i64) {
  vh0 = i32.const 0
  vfh = call.cap 4294967295 18 () -> (i64) vh0 ()
  vz64 = i64.const 0
  vhas = i64.ge_s vfh vz64
  br_if vhas 3 (vdone2, vsum2, vfh) 6 (vdone2)
}
block 3 (vdone3: i64, vsum3: i64, vfh3: i64) {
  vz64 = i64.const 0
  vret_tag = i32.const 1
  vtag, vval = cont.resume vfh3 vz64
  vis_done = i32.eq vtag vret_tag
  vone = i64.const 1
  vadd_n = select vis_done vone vz64
  vadd_v = select vis_done vval vz64
  vdone_next = i64.add vdone3 vadd_n
  vsum_next = i64.add vsum3 vadd_v
  br 1 (vdone_next, vsum_next)
}
block 4 (vsum4: i64) {
  return vsum4
}
block 5 () {
  vbad = i64.const -10
  return vbad
}
block 6 (vd6: i64) {
  vm20 = i64.const -20
  vbad = i64.sub vm20 vd6
  return vbad
}
}

func (i64, i64) -> (i64) {
block 0 (vk: i64, vres_arg: i64) {
  v4 = i64.const 4
  voff = i64.mul vk v4
  vbase = i64.const 32768
  vaddr = i64.add vbase voff
  br 1 (vaddr)
}
block 1 (vaddr1: i64) {
  vcur = i32.atomic.load vaddr1
  vz32 = i32.const 0
  vzero = i32.eq vcur vz32
  br_if vzero 2 (vaddr1) 3 (vcur)
}
block 2 (vaddr2: i64) {
  vz32 = i32.const 0
  vinf = i64.const -1
  vw = i32.atomic.wait vaddr2 vz32 vinf
  br 1 (vaddr2)
}
block 3 (vval3: i32) {
  vw64 = i64.extend_i32_u vval3
  return vw64
}
}
"#,
    );

    let digest = module_digest(&module);
    let make_freeze_cfg = |mode: RunMode| {
        let cap = FreezeOnCallCap::new(true);
        let cap_ctl = Arc::clone(&cap);
        let mut router = CapRouter::new();
        router.route_type(100, cap);
        RunConfig {
            mode,
            module_digest: Some(digest),
            caps: Arc::new(router),
            on_domain_created: Some(Arc::new(move |_id, ctl| {
                *cap_ctl.ctl.lock().unwrap() = Some(ctl);
            })),
            initial_grants: vec![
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
                        type_id: 100,
                        inner_handle: 1,
                    },
                },
            ],
            ..RunConfig::default()
        }
    };
    let make_thaw_cfg = |mode: RunMode| {
        let mut router = CapRouter::new();
        router.route_type(100, FreezeOnCallCap::new(false));
        RunConfig {
            mode,
            caps: Arc::new(router),
            ..RunConfig::default()
        }
    };

    let bc_eng = compile_bytecode(&module).expect("compile bc");
    let frozen_bc = run(
        bc_eng.clone(),
        0,
        &[],
        make_freeze_cfg(RunMode::Cooperative),
    );
    let snap_bc = frozen_bc
        .snapshot
        .expect("freeze with armed cut-internal fiber_notify must succeed (R4)");
    let art = temen_snapshot::runtime::decode_runtime_artifact(&snap_bc).expect("decode");
    assert!(
        art.fiber_notify.is_some(),
        "TAG_FIBER_NOTIFY must be captured in RuntimeArtifact"
    );
    assert_eq!(
        art.fibers.len(),
        2,
        "expected 2 fibers in snapshot, got {:?} (frames={:?})",
        art.fibers,
        art.context_frames
            .iter()
            .map(|c| (c.kind, c.pending_resume, c.frames.len()))
            .collect::<Vec<_>>()
    );

    let thawed_bc = thaw(
        bc_eng.clone(),
        digest,
        0,
        &snap_bc,
        make_thaw_cfg(RunMode::Cooperative),
    )
    .expect("thaw bc -> bc");
    assert_eq!(
        thawed_bc.exit,
        ContextExit::Returned(vec![42]),
        "Bytecode -> Bytecode thaw must re-derive ready_fibers, ring restored doorbell, and return 42 (fibers={:?}, frames={:?})",
        art.fibers,
        art.context_frames
            .iter()
            .map(|c| (
                c.kind,
                c.pending_resume,
                c.frames.iter().map(|f| (f.func, f.block, f.inst)).collect::<Vec<_>>()
            ))
            .collect::<Vec<_>>()
    );

    #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
    {
        let clif_eng = compile_cranelift(&module).expect("compile cranelift");
        let thawed_clif = thaw(
            clif_eng.clone(),
            digest,
            0,
            &snap_bc,
            make_thaw_cfg(RunMode::Parallel),
        )
        .expect("thaw bc -> cranelift");
        assert_eq!(
            thawed_clif.exit,
            ContextExit::Returned(vec![42]),
            "Bytecode -> Cranelift thaw must re-derive ready_fibers, ring restored doorbell, and return 42"
        );

        let frozen_clif = run(clif_eng, 0, &[], make_freeze_cfg(RunMode::Parallel));
        let snap_clif = frozen_clif
            .snapshot
            .expect("Cranelift freeze with armed cut-internal fiber_notify must succeed");
        let thawed_back = thaw(
            bc_eng,
            digest,
            0,
            &snap_clif,
            make_thaw_cfg(RunMode::Cooperative),
        )
        .expect("thaw cranelift -> bc");
        assert_eq!(
            thawed_back.exit,
            ContextExit::Returned(vec![42]),
            "Cranelift -> Bytecode thaw must re-derive ready_fibers, ring restored doorbell, and return 42"
        );
    }
}

/// `#2489`: durable demand-paged §14 child freeze & thaw across Bytecode and Cranelift (including
/// cross-engine Bytecode <-> Cranelift thaw):
/// - Child faults page at `20000` before freeze -> parent pager supplies byte `77`.
/// - Child signals `sync_word = 1` in pre-mapped `SharedRegion` (`65536`) and parks on
///   `i32.atomic.wait 65536 1 -1` (zero in-flight page faults!).
/// - Parent serves the 1st fault, waits for `sync_word == 1`, then invokes `FreezeOnCallCap`!
/// - Snapshot carries `TAG_DEMAND_PAGER` on the nested child artifact.
/// - After thaw (BC->BC, BC->Clif, Clif->Clif, Clif->BC): parent sets `sync_word = 2`, notifies
///   the child, loops `svc.wait` until `0`, joins the child, and returns `child_val + serves * 1_000_000`.
/// - Child re-reads `20000` (must NOT re-fault!) and faults a new unsupplied page `49152` ->
///   re-linked parent pager supplies byte `85`.
/// - Exact result `2_777_785` proves 2 serves total (1 pre-freeze + 1 post-thaw), preserved
///   pre-freeze supplied page, and re-linked pager across same-engine and cross-engine thaw.
#[test]
fn durable_demand_paging_freeze_and_cross_engine_thaw() {
    let child_mod = parse(
        r#"
memory 17
func () -> (i64) {
block 0 () {
  vp1 = i64.const 20000
  vb1 = i32.load8_u vp1
  vb1_64 = i64.extend_i32_u vb1

  vsync = i64.const 65536
  vone32 = i32.const 1
  i32.atomic.store vsync vone32
  vmn = atomic.notify vsync vone32
  br 1 (vb1_64)
}
block 1 (vb1_64: i64) {
  vsync = i64.const 65536
  vcur = i32.atomic.load vsync
  vtwo32 = i32.const 2
  vgo = i32.eq vcur vtwo32
  br_if vgo 3 (vb1_64) 2 (vb1_64)
}
block 2 (vb1_64: i64) {
  vsync = i64.const 65536
  vone32 = i32.const 1
  vinf = i64.const -1
  vw = i32.atomic.wait vsync vone32 vinf
  br 1 (vb1_64)
}
block 3 (vb1_64: i64) {
  vp1 = i64.const 20000
  vb1_again = i32.load8_u vp1
  vb1_again64 = i64.extend_i32_u vb1_again

  vp2 = i64.const 49152
  vb2 = i32.load8_u vp2
  vb2_64 = i64.extend_i32_u vb2

  vk10000 = i64.const 10000
  vk100 = i64.const 100
  vt1 = i64.mul vb1_64 vk10000
  vt2 = i64.mul vb1_again64 vk100
  vt3 = i64.add vt1 vt2
  vres = i64.add vt3 vb2_64
  return vres
}
}
"#,
    );

    let mut parent_mod = parse(
        r#"
memory 19
type 0 func (i64) -> (i64)
type 1 interface { page: 0 }
export 0 interface "pager" 1 { page: 1 }

func () -> (i64) {
block 0 () {
  vh0 = i32.const 0
  ; Resolve "instantiator" (12), "budget" (6), "child" (5), "memory" (6), "trig" (4)
  vinst_p = i64.const 16384
  vinst_l = i64.const 12
  vinst = call.cap 4294967295 2 (i64, i64) -> (i32) vh0 (vinst_p, vinst_l)

  vbud_p = i64.const 16400
  vbud_l = i64.const 6
  vbud = call.cap 4294967295 2 (i64, i64) -> (i32) vh0 (vbud_p, vbud_l)

  vchm_p = i64.const 16416
  vchm_l = i64.const 5
  vchm = call.cap 4294967295 2 (i64, i64) -> (i32) vh0 (vchm_p, vchm_l)

  vmem_p = i64.const 16432
  vmem_l = i64.const 6
  vmem = call.cap 4294967295 2 (i64, i64) -> (i32) vh0 (vmem_p, vmem_l)

  vtrig_p = i64.const 16448
  vtrig_l = i64.const 4
  vtrig = call.cap 4294967295 2 (i64, i64) -> (i32) vh0 (vtrig_p, vtrig_l)

  ; Mint a 64 KiB SharedRegion and map it into parent at 131072
  v64k = i64.const 65536
  vreg = call.cap 3 4 (i64) -> (i32) vmem (v64k)
  v128k = i64.const 131072
  vz64 = i64.const 0
  vrw = i32.const 3
  vm = call.cap 4 0 (i64, i64, i64, i32) -> (i64) vreg (v128k, vz64, v64k, vrw)

  ; Write 64-byte SpawnRec at 16640:
  ;   +0  size_log2 = 0, +4 pager = 0
  ;   +8  modh = vchm,   +12 budget = vbud
  ;   +16..+48 = 0
  ;   +48 region = vreg, +52 pad = 0
  ;   +56 child_off = 65536
  vrec = i64.const 16640
  vz32 = i32.const 0
  i32.store vrec vz32 offset=0
  i32.store vrec vz32 offset=4
  i32.store vrec vchm offset=8
  i32.store vrec vbud offset=12
  i64.store vrec vz64 offset=16
  i64.store vrec vz64 offset=24
  i64.store vrec vz64 offset=32
  i64.store vrec vz64 offset=40
  i32.store vrec vreg offset=48
  i32.store vrec vz32 offset=52
  i64.store vrec v64k offset=56

  vch = call.cap 6 0 (i64) -> (i32) vinst (vrec)
  vneg = i32.lt_s vch vz32
  br_if vneg 6 (vch) 1 ()
}
block 1 () {
  ; Serve the child's first page fault (page at 20000)
  vz32 = i32.const 0
  vs1 = svc.wait vz32
  vzero64 = i64.const 0
  vdied = i64.eq vs1 vzero64
  br_if vdied 6 (vz32) 2 (vs1)
}
block 2 (vs_pre: i64) {
  ; Wait until child writes sync_word == 1 (confirming it got page 1 and has no in-flight fault)
  v128k = i64.const 131072
  vcur = i32.atomic.load v128k
  vone32 = i32.const 1
  vready = i32.eq vcur vone32
  br_if vready 3 (vs_pre) 7 (vs_pre)
}
block 3 (vs_pre: i64) {
  ; Child has finished page 1 and is parked on sync_word == 1 (no in-flight page fault).
  ; Trigger host freeze! On thaw, this cap returns 0.
  vfz = call.cap 100 0 () -> (i64) vtrig ()

  ; Post-thaw: release child with sync_word = 2
  v128k = i64.const 131072
  vtwo32 = i32.const 2
  i32.atomic.store v128k vtwo32
  vone32 = i32.const 1
  vn = atomic.notify v128k vone32
  br 4 (vs_pre)
}
block 4 (vs_tot: i64) {
  vz32 = i32.const 0
  vs = svc.wait vz32
  vs_next = i64.add vs_tot vs
  vzero64 = i64.const 0
  vdone = i64.eq vs vzero64
  br_if vdone 5 (vs_next) 4 (vs_next)
}
block 5 (vs_fin: i64) {
  vj_st, vj_val = call.cap 6 1 (i32) -> (i64, i64) vinst (vch)
  vmil = i64.const 1000000
  vscaled = i64.mul vs_fin vmil
  vres = i64.add vj_val vscaled
  return vres
}
block 6 (verr: i32) {
  verr64 = i64.extend_i32_s verr
  vm100 = i64.const -1000
  vout = i64.add vm100 verr64
  return vout
}
block 7 (vs_pre: i64) {
  v128k = i64.const 131072
  vz32 = i32.const 0
  vinf = i64.const -1
  vw = i32.atomic.wait v128k vz32 vinf
  br 2 (vs_pre)
}
}

func (i64) -> (i64) {
block 0 (vaddr: i64) {
  ; Pager export: supply byte 77 for pages < 32768 and byte 85 for pages >= 32768.
  ; Copy source lives at 262144 + page_base so distinct pages never overlap.
  vbase_off = i64.const 262144
  vsrc = i64.add vaddr vbase_off
  v32k = i64.const 32768
  vhi = i64.ge_u vaddr v32k
  vb77 = i32.const 77
  vb85 = i32.const 85
  vb = select vhi vb85 vb77
  i32.store8 vsrc vb
  return vsrc
}
}
"#,
    );
    parent_mod.data.push(Data {
        offset: 16384,
        bytes: b"instantiator\0\0\0\0budget\0\0\0\0\0\0\0\0\0\0child\0\0\0\0\0\0\0\0\0\0\0memory\0\0\0\0\0\0\0\0\0\0trig".to_vec(),
        readonly: false,
    });

    let parent_digest = module_digest(&parent_mod);
    let make_freeze_cfg = |mode: RunMode, child_eng: Engine| {
        let cap = FreezeOnCallCap::new(true);
        let cap_ctl = Arc::clone(&cap);
        let mut router = CapRouter::new();
        router.route_type(100, cap);
        RunConfig {
            mode,
            durable_run: Some(true),
            module_digest: Some(parent_digest),
            on_domain_created: Some(Arc::new(move |_id, ctl| {
                *cap_ctl.ctl.lock().unwrap() = Some(ctl);
            })),
            initial_grants: vec![
                InitialGrant {
                    name: "instantiator".into(),
                    kind: GrantKind::Instantiator,
                },
                InitialGrant {
                    name: "budget".into(),
                    kind: GrantKind::OwnBudget,
                },
                InitialGrant {
                    name: "memory".into(),
                    kind: GrantKind::AddressSpace {
                        base: 0,
                        size: u64::MAX,
                    },
                },
                InitialGrant {
                    name: "freeze_auth".into(),
                    kind: GrantKind::FreezeAuthority,
                },
                InitialGrant {
                    name: "child".into(),
                    kind: GrantKind::Module(child_eng),
                },
                InitialGrant {
                    name: "trig".into(),
                    kind: GrantKind::Host {
                        type_id: 100,
                        inner_handle: 1,
                    },
                },
            ],
            caps: Arc::new(router),
            ..RunConfig::default()
        }
    };
    let make_thaw_cfg = |mode: RunMode| {
        let mut router = CapRouter::new();
        router.route_type(100, FreezeOnCallCap::new(false));
        RunConfig {
            mode,
            durable_run: Some(true),
            module_digest: Some(parent_digest),
            initial_grants: vec![
                InitialGrant {
                    name: "instantiator".into(),
                    kind: GrantKind::Instantiator,
                },
                InitialGrant {
                    name: "trig".into(),
                    kind: GrantKind::Host {
                        type_id: 100,
                        inner_handle: 1,
                    },
                },
            ],
            caps: Arc::new(router),
            ..RunConfig::default()
        }
    };

    let bc_eng = compile_bytecode(&parent_mod).expect("compile bc");
    let bc_child = compile_bytecode(&child_mod).expect("compile bc child");
    let frozen_bc = run(
        bc_eng.clone(),
        0,
        &[],
        make_freeze_cfg(RunMode::Cooperative, bc_child),
    );
    let snap_bc = frozen_bc.snapshot.unwrap_or_else(|| {
        panic!(
            "Bytecode freeze of durable demand-paged child must succeed (exit={:?}, notes={:?})",
            frozen_bc.exit, frozen_bc.notes
        )
    });
    let art_bc = temen_snapshot::runtime::decode_runtime_artifact(&snap_bc).expect("decode bc");
    assert_eq!(art_bc.detached_children.len(), 1);
    let ch_art_bc = art_bc.detached_children[0]
        .artifact
        .as_ref()
        .expect("live child artifact");
    assert!(
        ch_art_bc.demand_pager.is_some(),
        "child artifact must record TAG_DEMAND_PAGER"
    );

    let thawed_bc = thaw(
        bc_eng.clone(),
        parent_digest,
        0,
        &snap_bc,
        make_thaw_cfg(RunMode::Cooperative),
    )
    .expect("thaw bc -> bc");
    assert_eq!(
        thawed_bc.exit,
        ContextExit::Returned(vec![2_777_785]),
        "Bytecode -> Bytecode durable demand-paging thaw must complete with 2 serves"
    );

    #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
    {
        let clif_eng = compile_cranelift(&parent_mod).expect("compile cranelift");
        let clif_child = compile_cranelift(&child_mod).expect("compile cranelift child");

        // Cross-engine: Bytecode -> Cranelift
        let thawed_bc_to_clif = thaw(
            clif_eng.clone(),
            parent_digest,
            0,
            &snap_bc,
            make_thaw_cfg(RunMode::Parallel),
        )
        .expect("thaw bc -> cranelift");
        assert_eq!(
            thawed_bc_to_clif.exit,
            ContextExit::Returned(vec![2_777_785]),
            "Bytecode -> Cranelift durable demand-paging thaw must complete with 2 serves"
        );

        // Same-engine: Cranelift -> Cranelift
        let frozen_clif = run(
            clif_eng.clone(),
            0,
            &[],
            make_freeze_cfg(RunMode::Parallel, clif_child),
        );
        let snap_clif = frozen_clif
            .snapshot
            .expect("Cranelift freeze of durable demand-paged child must succeed");
        let art_clif =
            temen_snapshot::runtime::decode_runtime_artifact(&snap_clif).expect("decode clif");
        assert!(
            art_clif.detached_children[0]
                .artifact
                .as_ref()
                .expect("live child")
                .demand_pager
                .is_some(),
            "Cranelift child artifact must record TAG_DEMAND_PAGER"
        );

        let thawed_clif_to_clif = thaw(
            clif_eng,
            parent_digest,
            0,
            &snap_clif,
            make_thaw_cfg(RunMode::Parallel),
        )
        .expect("thaw cranelift -> cranelift");
        assert_eq!(
            thawed_clif_to_clif.exit,
            ContextExit::Returned(vec![2_777_785]),
            "Cranelift -> Cranelift durable demand-paging thaw must complete with 2 serves"
        );

        // Cross-engine: Cranelift -> Bytecode
        let thawed_clif_to_bc = thaw(
            bc_eng,
            parent_digest,
            0,
            &snap_clif,
            make_thaw_cfg(RunMode::Cooperative),
        )
        .expect("thaw cranelift -> bc");
        assert_eq!(
            thawed_clif_to_bc.exit,
            ContextExit::Returned(vec![2_777_785]),
            "Cranelift -> Bytecode durable demand-paging thaw must complete with 2 serves"
        );
    }
}

/// `#2489` / `#2455`: freezing while a demand-paged child has an in-flight/queued page fault in
/// its parent's `ServeQueue` must fail closed (`NonDurable` — no snapshot emitted) on both
/// Bytecode and Cranelift. Uses `self.svc_notify` so the test waits deterministically for the
/// fault to land in `ServeQueue` with zero sleeps.
#[test]
fn durable_demand_paging_in_flight_fault_refuses_freeze() {
    let child_mod = parse(
        r#"
memory 17
func () -> (i64) {
block 0 () {
  vp1 = i64.const 20000
  vb1 = i32.load8_u vp1
  vb1_64 = i64.extend_i32_u vb1
  return vb1_64
}
}
"#,
    );

    let mut parent_mod = parse(
        r#"
memory 19
type 0 func (i64) -> (i64)
type 1 interface { page: 0 }
export 0 interface "pager" 1 { page: 1 }

func () -> (i64) {
block 0 () {
  vh0 = i32.const 0
  vinst_p = i64.const 16384
  vinst_l = i64.const 12
  vinst = call.cap 4294967295 2 (i64, i64) -> (i32) vh0 (vinst_p, vinst_l)

  vbud_p = i64.const 16400
  vbud_l = i64.const 6
  vbud = call.cap 4294967295 2 (i64, i64) -> (i32) vh0 (vbud_p, vbud_l)

  vchm_p = i64.const 16416
  vchm_l = i64.const 5
  vchm = call.cap 4294967295 2 (i64, i64) -> (i32) vh0 (vchm_p, vchm_l)

  vmem_p = i64.const 16432
  vmem_l = i64.const 6
  vmem = call.cap 4294967295 2 (i64, i64) -> (i32) vh0 (vmem_p, vmem_l)

  vtrig_p = i64.const 16448
  vtrig_l = i64.const 4
  vtrig = call.cap 4294967295 2 (i64, i64) -> (i32) vh0 (vtrig_p, vtrig_l)

  ; Arm `self.svc_notify` on a SharedRegion Post so we wake the instant child's PageSink queues!
  v64k = i64.const 65536
  vreg = call.cap 3 4 (i64) -> (i32) vmem (v64k)
  v128k = i64.const 131072
  vz64 = i64.const 0
  vrw = i32.const 3
  vm = call.cap 4 0 (i64, i64, i64, i32) -> (i64) vreg (v128k, vz64, v64k, vrw)
  vbadge = i64.const 1
  vpost = call.cap 4 5 (i64, i64) -> (i32) vreg (vz64, vbadge)
  varm = call.cap 4294967295 16 (i32) -> (i64) vh0 (vpost)

  vrec = i64.const 16640
  vz32 = i32.const 0
  vm1 = i32.const -1
  i32.store vrec vz32 offset=0
  i32.store vrec vz32 offset=4
  i32.store vrec vchm offset=8
  i32.store vrec vbud offset=12
  i64.store vrec vz64 offset=16
  i64.store vrec vz64 offset=24
  i64.store vrec vz64 offset=32
  i64.store vrec vz64 offset=40
  i32.store vrec vm1 offset=48
  i32.store vrec vz32 offset=52
  i64.store vrec vz64 offset=56

  vch = call.cap 6 0 (i64) -> (i32) vinst (vrec)
  br 1 ()
}
block 1 () {
  ; Wait until `svc_notify` Post seq word at 131072 + 8 becomes nonzero (child fault queued!)
  vseq_addr = i64.const 131080
  vseq = i32.atomic.load vseq_addr
  vz32 = i32.const 0
  vgot = i32.ne vseq vz32
  br_if vgot 3 () 2 ()
}
block 2 () {
  vseq_addr = i64.const 131080
  vz32 = i32.const 0
  vinf = i64.const -1
  vw = i32.atomic.wait vseq_addr vz32 vinf
  br 1 ()
}
block 3 () {
  ; Child's PageSink is now guaranteed queued in our ServeQueue; attempt freeze!
  vfz = call.cap 100 0 () -> (i64) vtrig ()
  return vfz
}
}

func (i64) -> (i64) {
block 0 (vaddr: i64) {
  vbase_off = i64.const 262144
  vsrc = i64.add vaddr vbase_off
  return vsrc
}
}
"#,
    );
    parent_mod.data.push(Data {
        offset: 16384,
        bytes: b"instantiator\0\0\0\0budget\0\0\0\0\0\0\0\0\0\0child\0\0\0\0\0\0\0\0\0\0\0memory\0\0\0\0\0\0\0\0\0\0trig".to_vec(),
        readonly: false,
    });

    let parent_digest = module_digest(&parent_mod);
    let make_cfg = |mode: RunMode, child_eng: Engine| {
        let cap = FreezeOnCallCap::new(true);
        let cap_ctl = Arc::clone(&cap);
        let mut router = CapRouter::new();
        router.route_type(100, cap);
        RunConfig {
            mode,
            durable_run: Some(true),
            module_digest: Some(parent_digest),
            on_domain_created: Some(Arc::new(move |_id, ctl| {
                *cap_ctl.ctl.lock().unwrap() = Some(ctl);
            })),
            initial_grants: vec![
                InitialGrant {
                    name: "instantiator".into(),
                    kind: GrantKind::Instantiator,
                },
                InitialGrant {
                    name: "budget".into(),
                    kind: GrantKind::OwnBudget,
                },
                InitialGrant {
                    name: "memory".into(),
                    kind: GrantKind::AddressSpace {
                        base: 0,
                        size: u64::MAX,
                    },
                },
                InitialGrant {
                    name: "freeze_auth".into(),
                    kind: GrantKind::FreezeAuthority,
                },
                InitialGrant {
                    name: "child".into(),
                    kind: GrantKind::Module(child_eng),
                },
                InitialGrant {
                    name: "trig".into(),
                    kind: GrantKind::Host {
                        type_id: 100,
                        inner_handle: 1,
                    },
                },
            ],
            caps: Arc::new(router),
            ..RunConfig::default()
        }
    };

    let bc_eng = compile_bytecode(&parent_mod).expect("compile bc");
    let bc_child = compile_bytecode(&child_mod).expect("compile bc child");
    let out_bc = run(bc_eng, 0, &[], make_cfg(RunMode::Cooperative, bc_child));
    assert_ne!(
        out_bc.exit,
        ContextExit::Trapped(Trap::CapFault),
        "Bytecode: test must reach freeze rather than CapFault"
    );
    assert!(
        out_bc.snapshot.is_none(),
        "Bytecode: freeze with queued demand-pager PageSink must fail closed (#2455)"
    );

    #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
    {
        let clif_eng = compile_cranelift(&parent_mod).expect("compile cranelift");
        let clif_child = compile_cranelift(&child_mod).expect("compile cranelift child");
        let out_clif = run(clif_eng, 0, &[], make_cfg(RunMode::Parallel, clif_child));
        assert_ne!(
            out_clif.exit,
            ContextExit::Trapped(Trap::CapFault),
            "Cranelift: test must reach freeze rather than CapFault"
        );
        assert!(
            out_clif.snapshot.is_none(),
            "Cranelift: freeze with queued demand-pager PageSink must fail closed (#2455)"
        );
    }
}

#[test]
fn tight_fuel_budget_child_spawn_refunds_unburned_batch_3012() {
    // `#3012`: under a shared fuel budget smaller than `FUEL_BATCH` (4096), spawning a detached
    // child on `RunMode::Parallel` / `Engine::Cranelift` must refund the parent's unburned batch
    // back into `BudgetTree` before launching the child so it does not trap `OutOfFuel`.
    let child = parse(
        r#"
memory 16
func () -> (i64) {
block 0 () {
  v = i64.const 42
  return v
}
}
"#,
    );
    let n_inst = 16384u64;
    let n_kid = 16400u64;
    let n_bud = 16416u64;
    let rec_off = 20480u64;
    let mut parent = parse(&format!(
        r#"
memory 16
func () -> (i64) {{
block 0 () {{
  vh0 = i32.const 0
  p0 = i64.const {n_inst}
  l0 = i64.const 4
  vinst = call.cap 4294967295 2 (i64, i64) -> (i32) vh0 (p0, l0)

  p1 = i64.const {n_kid}
  l1 = i64.const 3
  vkid = call.cap 4294967295 2 (i64, i64) -> (i32) vh0 (p1, l1)

  p2 = i64.const {n_bud}
  l2 = i64.const 6
  vbud = call.cap 4294967295 2 (i64, i64) -> (i32) vh0 (p2, l2)

  rec = i64.const {rec_off}
  i32.store rec vkid offset={mod_at}
  i32.store rec vbud offset={bud_at}
  ch = call.cap 6 0 (i64) -> (i64) vinst (rec)
  _st, rv = call.cap 6 1 (i64) -> (i64, i64) vinst (ch)
  return rv
}}
}}
"#,
        mod_at = SpawnRec::MODULE_AT,
        bud_at = SpawnRec::BUDGET_AT,
    ));
    push_str(&mut parent, n_inst, b"inst");
    push_str(&mut parent, n_kid, b"kid");
    push_str(&mut parent, n_bud, b"budget");
    let rec = SpawnRec {
        modh: 0,
        budget: 0,
        size_log2: 0,
        grants_ptr: 0,
        grants_n: 0,
        args: (0, 0),
        pager: u32::MAX,
        region: -1,
        child_off: 0,
    };
    push_str(&mut parent, rec_off, &rec.encode());

    let mut modes: Vec<(&str, RunMode, bool)> = vec![
        ("bc-coop", RunMode::Cooperative, false),
        ("bc-par", RunMode::Parallel, false),
    ];
    #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
    modes.push(("cranelift", RunMode::Parallel, true));

    for (tag, mode, clif) in modes {
        let cfg = RunConfig {
            mode,
            limits: Limits {
                // Strictly below `FUEL_BATCH` (4096) so parent draws the entire fuel budget on entry.
                fuel: 2_000,
                ..Limits::default()
            },
            initial_grants: vec![
                InitialGrant {
                    name: "inst".into(),
                    kind: GrantKind::Instantiator,
                },
                InitialGrant {
                    name: "kid".into(),
                    kind: GrantKind::Module(compile_for(&child, clif)),
                },
                InitialGrant {
                    name: "budget".into(),
                    kind: GrantKind::Budget(temen_kernel::BudgetId::ROOT),
                },
            ],
            ..RunConfig::default()
        };
        let out = run(compile_for(&parent, clif), 0, &[], cfg);
        assert_eq!(
            out.exit,
            ContextExit::Returned(vec![42]),
            "{tag}: child spawn under tight shared fuel (< FUEL_BATCH) must succeed"
        );
    }
}

#[test]
fn detached_child_default_exit_cap_join_poll_and_parent_override_2755() {
    // `#2755`:
    // 1. A detached child importing `exit` spawns cleanly even when the parent grants NO `"exit"`,
    //    `Code.unbound` reports 0 missing imports, calling `exit(7)` terminates the child (and any
    //    spinning sibling thread), `Instantiator.poll` returns 1, and `Instantiator.join` returns
    //    `(0, 7)`.
    // 2. An explicit parent `"exit"` grant overrides the default `DomainExit`.
    // 3. `GRANT_EMPTY` for `"exit"` suppresses the default so spawn returns `-ENOENT`.
    let exit_child = parse(
        r#"
memory 16
import 0 "exit" (i32) -> ()
func () -> (i64) {
block 0 () {
  ; Spawn a spinning sibling thread to verify `DomainExit` terminates all threads in the child.
  varg = i64.const 0
  _th = thread.spawn 1 varg varg
  vc = i32.const 7
  call.import 0 (vc)
  v99 = i64.const 99
  return v99
}
}
func (i64, i64) -> (i64) {
block 0 (x: i64, _y: i64) {
  br 1 (x)
}
block 1 (v: i64) {
  k1 = i64.const 1
  vn = i64.add v k1
  br 1 (vn)
}
}
"#,
    );

    struct OverrideExitCap {
        seen: AtomicU32,
    }
    impl CapHandler for OverrideExitCap {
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
            self.seen
                .store(args.first().copied().unwrap_or(0) as u32, Ordering::Release);
            // Return without exiting so the child falls through and returns 99!
            CapOutcome::Ready(Vec::new())
        }
    }

    let n_inst = 16384u64;
    let n_kid = 16400u64;
    let n_bud = 16416u64;
    let n_exit = 16432u64;
    let rec_default = 20480u64;
    let rec_override = 20736u64;
    let gr_override = 20992u64;
    let rec_empty = 21248u64;
    let gr_empty = 21504u64;
    let buf_off = 22016u64;

    let mut parent = parse(&format!(
        r#"
memory 16
func () -> (i64) {{
block 0 () {{
  vh0 = i32.const 0
  p0 = i64.const {n_inst}
  l0 = i64.const 4
  vinst = call.cap 4294967295 2 (i64, i64) -> (i32) vh0 (p0, l0)

  p1 = i64.const {n_kid}
  l1 = i64.const 3
  vkid = call.cap 4294967295 2 (i64, i64) -> (i32) vh0 (p1, l1)

  p2 = i64.const {n_bud}
  l2 = i64.const 6
  vbud = call.cap 4294967295 2 (i64, i64) -> (i32) vh0 (p2, l2)

  p3 = i64.const {n_exit}
  l3 = i64.const 4
  vexit = call.cap 4294967295 2 (i64, i64) -> (i32) vh0 (p3, l3)

  ; 0. `Code.unbound` with zero grants must report 0 (default `"exit"` satisfies `import "exit"`).
  vz64 = i64.const 0
  vbuf = i64.const {buf_off}
  vbcap = i64.const 64
  vunb = call.cap 8 1 (i64, i64, i64, i64) -> (i64) vkid (vz64, vz64, vbuf, vbcap)

  ; 1. Spawn with NO `"exit"` grant -> child calls `exit(7)` -> poll == 1, join == (0, 7).
  r0 = i64.const {rec_default}
  i32.store r0 vkid offset={mod_at}
  i32.store r0 vbud offset={bud_at}
  c0 = call.cap 6 0 (i64) -> (i64) vinst (r0)
  br 1 (vinst, vkid, vbud, vexit, vunb, c0)
}}
block 1 (vinst: i32, vkid: i32, vbud: i32, vexit: i32, vunb: i64, c0: i64) {{
  ; Spin-poll until `poll(c0) != 0` to verify `poll` reports 1 (clean completion) for `Exited(7)`.
  pol = call.cap 6 2 (i64) -> (i64) vinst (c0)
  vz = i64.const 0
  done = i64.ne pol vz
  br_if done 2 (vinst, vkid, vbud, vexit, vunb, c0, pol) 1 (vinst, vkid, vbud, vexit, vunb, c0)
}}
block 2 (vinst: i32, vkid: i32, vbud: i32, vexit: i32, vunb: i64, c0: i64, pol: i64) {{
  st0, rv0 = call.cap 6 1 (i64) -> (i64, i64) vinst (c0)

  ; 2. Spawn with explicit parent `"exit"` override -> custom cap returns without ending -> child returns 99.
  r1 = i64.const {rec_override}
  i32.store r1 vkid offset={mod_at}
  i32.store r1 vbud offset={bud_at}
  g1 = i64.const {gr_override}
  i32.store g1 vexit offset=8
  c1 = call.cap 6 0 (i64) -> (i64) vinst (r1)
  st1, rv1 = call.cap 6 1 (i64) -> (i64, i64) vinst (c1)

  ; 3. Spawn with `GRANT_EMPTY` for `"exit"` -> suppresses default `DomainExit` so child's
  ;    `call.import 0` traps `CapFault` (join returns `(CAP_FAULT, 0)`).
  r2 = i64.const {rec_empty}
  i32.store r2 vkid offset={mod_at}
  i32.store r2 vbud offset={bud_at}
  c2 = call.cap 6 0 (i64) -> (i64) vinst (r2)
  st2, rc2 = call.cap 6 1 (i64) -> (i64, i64) vinst (c2)

  ; Pack checks into one deterministic result:
  ; `vunb == 0` (+100000), `pol == 1` (+10000), `st0 == 0` (+1000), `rv0` (7),
  ; `st1 == 0 && rv1 == 99` (+200), `st2 == CAP_FAULT && rc2 == 0` (+3000000) -> 3_111_207.
  vz = i64.const 0
  k1 = i64.const 1
  k99 = i64.const 99
  vcf = i64.const {cap_fault}
  e_unb = i64.eq vunb vz
  b_unb = i64.extend_i32_u e_unb
  e_pol = i64.eq pol k1
  b_pol = i64.extend_i32_u e_pol
  e_st0 = i64.eq st0 vz
  b_st0 = i64.extend_i32_u e_st0
  e_ov1 = i64.eq st1 vz
  b_ov1 = i64.extend_i32_u e_ov1
  e_ov2 = i64.eq rv1 k99
  b_ov2 = i64.extend_i32_u e_ov2
  b_ov = i64.and b_ov1 b_ov2
  e_em1 = i64.eq st2 vcf
  b_em1 = i64.extend_i32_u e_em1
  e_em2 = i64.eq rc2 vz
  b_em2 = i64.extend_i32_u e_em2
  b_emp = i64.and b_em1 b_em2

  k200 = i64.const 200
  k1000 = i64.const 1000
  k10000 = i64.const 10000
  k100000 = i64.const 100000
  k3000000 = i64.const 3000000
  m1 = i64.mul b_ov k200
  acc1 = i64.add rv0 m1
  m2 = i64.mul b_st0 k1000
  acc2 = i64.add acc1 m2
  m3 = i64.mul b_pol k10000
  acc3 = i64.add acc2 m3
  m4 = i64.mul b_unb k100000
  acc4 = i64.add acc3 m4
  m5 = i64.mul b_emp k3000000
  acc5 = i64.add acc4 m5
  return acc5
}}
}}
"#,
        mod_at = SpawnRec::MODULE_AT,
        bud_at = SpawnRec::BUDGET_AT,
        cap_fault = temen_ir::trap_code::CAP_FAULT,
    ));
    push_str(&mut parent, n_inst, b"inst");
    push_str(&mut parent, n_kid, b"kid");
    push_str(&mut parent, n_bud, b"budget");
    push_str(&mut parent, n_exit, b"exit");
    let mk_rec = |grants_ptr: u64, grants_n: u64| {
        SpawnRec {
            modh: 0,
            budget: 0,
            size_log2: 0,
            grants_ptr,
            grants_n,
            args: (0, 0),
            pager: u32::MAX,
            region: -1,
            child_off: 0,
        }
        .encode()
    };
    push_str(&mut parent, rec_default, &mk_rec(0, 0));
    push_str(&mut parent, rec_override, &mk_rec(gr_override, 1));
    let mut g_ov = [0u8; 16];
    g_ov[0..4].copy_from_slice(&(n_exit as u32).to_le_bytes());
    g_ov[4..8].copy_from_slice(&4u32.to_le_bytes());
    push_str(&mut parent, gr_override, &g_ov);
    push_str(&mut parent, rec_empty, &mk_rec(gr_empty, 1));
    let mut g_em = [0u8; 16];
    g_em[0..4].copy_from_slice(&(n_exit as u32).to_le_bytes());
    g_em[4..8].copy_from_slice(&4u32.to_le_bytes());
    g_em[8..12].copy_from_slice(&temen_ir::GRANT_EMPTY.to_le_bytes());
    push_str(&mut parent, gr_empty, &g_em);

    let mut modes: Vec<(&str, RunMode, bool)> = vec![
        ("bc-coop", RunMode::Cooperative, false),
        ("bc-par", RunMode::Parallel, false),
    ];
    #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
    modes.push(("cranelift", RunMode::Parallel, true));

    for (tag, mode, clif) in modes {
        let ov = Arc::new(OverrideExitCap {
            seen: AtomicU32::new(0),
        });
        let cfg = RunConfig {
            mode,
            caps: Arc::clone(&ov) as Arc<dyn CapHandler>,
            initial_grants: vec![
                InitialGrant {
                    name: "inst".into(),
                    kind: GrantKind::Instantiator,
                },
                InitialGrant {
                    name: "kid".into(),
                    kind: GrantKind::Module(compile_for(&exit_child, clif)),
                },
                InitialGrant {
                    name: "budget".into(),
                    kind: GrantKind::Budget(temen_kernel::BudgetId::ROOT),
                },
                InitialGrant {
                    name: "exit".into(),
                    kind: GrantKind::Host {
                        type_id: temen_ir::cap_id::EXIT,
                        inner_handle: 0,
                    },
                },
            ],
            ..RunConfig::default()
        };
        let out = run(compile_for(&parent, clif), 0, &[], cfg);
        assert_eq!(
            out.exit,
            ContextExit::Returned(vec![3_111_207]),
            "{tag}: expected default DomainExit join=(0,7), poll=1, override=99, GRANT_EMPTY=-ENOENT"
        );
        assert_eq!(
            ov.seen.load(Ordering::Acquire),
            7,
            "{tag}: parent override exit cap should have received exit code 7"
        );
    }
}

#[test]
fn child_memory_fault_addr_does_not_leak_to_parent_2395() {
    // `#2395`: a faulting detached child's `fault_addr` must stay strictly per-domain and never
    // leak into the parent's `RunOutput.fault_addr` when the parent returns cleanly or traps with
    // a non-memory trap (`DivByZero`).
    let fault_child = parse(
        r#"
memory 16
func () -> (i64) {
block 0 () {
  ; OOB load at 0x20000 in 64 KiB window -> MemoryFault with non-zero fault_addr.
  p = i64.const 131072
  v = i64.load p
  return v
}
}
"#,
    );
    let make_parent = |trap_div_zero: bool| {
        let n_inst = 16384u64;
        let n_kid = 16400u64;
        let n_bud = 16416u64;
        let rec_off = 20480u64;
        let tail = if trap_div_zero {
            "  va = i64.const 10\n  vb = i64.const 0\n  vc = i64.div_s va vb\n  return vc"
        } else {
            "  v42 = i64.const 42\n  return v42"
        };
        let mut parent = parse(&format!(
            r#"
memory 16
func () -> (i64) {{
block 0 () {{
  vh0 = i32.const 0
  p0 = i64.const {n_inst}
  l0 = i64.const 4
  vinst = call.cap 4294967295 2 (i64, i64) -> (i32) vh0 (p0, l0)
  p1 = i64.const {n_kid}
  l1 = i64.const 3
  vkid = call.cap 4294967295 2 (i64, i64) -> (i32) vh0 (p1, l1)
  p2 = i64.const {n_bud}
  l2 = i64.const 6
  vbud = call.cap 4294967295 2 (i64, i64) -> (i32) vh0 (p2, l2)

  rec = i64.const {rec_off}
  i32.store rec vkid offset={mod_at}
  i32.store rec vbud offset={bud_at}
  ch = call.cap 6 0 (i64) -> (i64) vinst (rec)
  _st, _code = call.cap 6 1 (i64) -> (i64, i64) vinst (ch)
{tail}
}}
}}
"#,
            mod_at = SpawnRec::MODULE_AT,
            bud_at = SpawnRec::BUDGET_AT,
        ));
        push_str(&mut parent, n_inst, b"inst");
        push_str(&mut parent, n_kid, b"kid");
        push_str(&mut parent, n_bud, b"budget");
        let rec = SpawnRec {
            modh: 0,
            budget: 0,
            size_log2: 0,
            grants_ptr: 0,
            grants_n: 0,
            args: (0, 0),
            pager: u32::MAX,
            region: -1,
            child_off: 0,
        };
        push_str(&mut parent, rec_off, &rec.encode());
        parent
    };
    let parent_clean = make_parent(false);
    let parent_div0 = make_parent(true);

    let mut modes: Vec<(&str, RunMode, bool)> = vec![
        ("bc-coop", RunMode::Cooperative, false),
        ("bc-par", RunMode::Parallel, false),
    ];
    #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
    modes.push(("cranelift", RunMode::Parallel, true));

    for (tag, mode, clif) in modes {
        let mk_cfg = || RunConfig {
            mode,
            initial_grants: vec![
                InitialGrant {
                    name: "inst".into(),
                    kind: GrantKind::Instantiator,
                },
                InitialGrant {
                    name: "kid".into(),
                    kind: GrantKind::Module(compile_for(&fault_child, clif)),
                },
                InitialGrant {
                    name: "budget".into(),
                    kind: GrantKind::Budget(temen_kernel::BudgetId::ROOT),
                },
            ],
            ..RunConfig::default()
        };
        let out_clean = run(compile_for(&parent_clean, clif), 0, &[], mk_cfg());
        assert_eq!(out_clean.exit, ContextExit::Returned(vec![42]), "{tag}");
        assert_eq!(
            out_clean.fault_addr, None,
            "{tag}: child MemoryFault address must not leak into clean parent RunOutput.fault_addr"
        );

        let out_div0 = run(compile_for(&parent_div0, clif), 0, &[], mk_cfg());
        assert_eq!(
            out_div0.exit,
            ContextExit::Trapped(Trap::DivByZero),
            "{tag}"
        );
        assert_eq!(
            out_div0.fault_addr, None,
            "{tag}: child MemoryFault address must not leak into parent DivByZero RunOutput.fault_addr"
        );
    }
}

#[test]
fn coop_inline_self_offer_page_fault_supplies_demand_page_2472() {
    // `#2472`: in `RunMode::Cooperative` (as well as Parallel / Cranelift), a demand-paged child
    // that faults inside an inline bytecode handler (`export.handle` -> `resume_inline_bytecode`)
    // must invoke its pager and resume with the supplied page rather than trapping `MemoryFault`.
    let child = parse(
        r#"
memory 16
type 0 func () -> (i64)
type 1 interface { read_paged: 0 }
export 0 interface "svc" 1 { read_paged: 1 }

func () -> (i64) {
block 0 () {
  ; Invoke our own export inline (`export.handle 0` -> `resume_inline_bytecode`).
  vh = export.handle 0
  vr = call.cap 268435456 0 () -> (i64) vh ()
  return vr
}
}

func () -> (i64) {
block 0 () {
  ; Fault on unmapped demand page containing offset 20000; pager supplies byte 77.
  vp = i64.const 20000
  vb = i32.load8_u vp
  vr = i64.extend_i32_u vb
  return vr
}
}
"#,
    );
    let n_inst = 16384u64;
    let n_kid = 16400u64;
    let n_bud = 16416u64;
    let rec_off = 20480u64;
    let mut parent = parse(&format!(
        r#"
memory 19
type 0 func (i64) -> (i64)
type 1 interface {{ page: 0 }}
export 0 interface "pager" 1 {{ page: 1 }}

func () -> (i64) {{
block 0 () {{
  vh0 = i32.const 0
  p0 = i64.const {n_inst}
  l0 = i64.const 4
  vinst = call.cap 4294967295 2 (i64, i64) -> (i32) vh0 (p0, l0)
  p1 = i64.const {n_kid}
  l1 = i64.const 3
  vkid = call.cap 4294967295 2 (i64, i64) -> (i32) vh0 (p1, l1)
  p2 = i64.const {n_bud}
  l2 = i64.const 6
  vbud = call.cap 4294967295 2 (i64, i64) -> (i32) vh0 (p2, l2)

  rec = i64.const {rec_off}
  i32.store rec vkid offset={mod_at}
  i32.store rec vbud offset={bud_at}
  ch = call.cap 6 0 (i64) -> (i64) vinst (rec)
  br 1 (vinst, ch)
}}
block 1 (vinst: i32, ch: i64) {{
  ; Serve demand faults until child exits (svc.wait returns 0 when all demand children end).
  vz32 = i32.const 0
  vs = svc.wait vz32
  vz64 = i64.const 0
  done = i64.eq vs vz64
  br_if done 2 (vinst, ch) 1 (vinst, ch)
}}
block 2 (vinst: i32, ch: i64) {{
  _st, rv = call.cap 6 1 (i64) -> (i64, i64) vinst (ch)
  return rv
}}
}}

func (i64) -> (i64) {{
block 0 (vaddr: i64) {{
  vbase = i64.const 262144
  vsrc = i64.add vaddr vbase
  v77 = i32.const 77
  i32.store8 vsrc v77
  return vsrc
}}
}}
"#,
        mod_at = SpawnRec::MODULE_AT,
        bud_at = SpawnRec::BUDGET_AT,
    ));
    push_str(&mut parent, n_inst, b"inst");
    push_str(&mut parent, n_kid, b"kid");
    push_str(&mut parent, n_bud, b"budget");
    let rec = SpawnRec {
        modh: 0,
        budget: 0,
        size_log2: 0,
        grants_ptr: 0,
        grants_n: 0,
        args: (0, 0),
        pager: 0, // export 0 ("pager")
        region: -1,
        child_off: 0,
    };
    push_str(&mut parent, rec_off, &rec.encode());

    let mut modes: Vec<(&str, RunMode, bool)> = vec![
        ("bc-coop", RunMode::Cooperative, false),
        ("bc-par", RunMode::Parallel, false),
    ];
    #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
    modes.push(("cranelift", RunMode::Parallel, true));

    for (tag, mode, clif) in modes {
        let cfg = RunConfig {
            mode,
            initial_grants: vec![
                InitialGrant {
                    name: "inst".into(),
                    kind: GrantKind::Instantiator,
                },
                InitialGrant {
                    name: "kid".into(),
                    kind: GrantKind::Module(compile_for(&child, clif)),
                },
                InitialGrant {
                    name: "budget".into(),
                    kind: GrantKind::Budget(temen_kernel::BudgetId::ROOT),
                },
            ],
            ..RunConfig::default()
        };
        let out = run(compile_for(&parent, clif), 0, &[], cfg);
        assert_eq!(
            out.exit,
            ContextExit::Returned(vec![77]),
            "{tag}: demand-paged inline export.handle call must supply page and return 77"
        );
    }
}
