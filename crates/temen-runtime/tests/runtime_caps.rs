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
use std::time::Duration;

use temen_durable::transform_module_assume_confined;
use temen_ir::{errno, Data, Module, SpawnRec};
use temen_kernel::{
    CapOutcome, ContextExit, ContextId, DomainControl, DomainId, GuestMem, Limits, Trap,
};
use temen_runtime::{
    compile_bytecode, module_digest, run, run_module, thaw, BlockingState, CapHandler, CapRouter,
    Engine, GrantKind, InitialGrant, RunConfig, RunMode, Runtime, RuntimeSnapshotError,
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
    let inst = transform_module_assume_confined(&m).expect("durable transform");
    temen_verify::verify_module(&inst).expect("verify durable IR");
    let digest = module_digest(&inst);
    (inst, digest)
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
memory 18 shadow 32768 65536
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
  vps_cap = call.cap 5 3 () -> (i64) vmh ()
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

  ; 3) ShadowArena fencing: shadow is [32768, 65536), so protect/unmap over 32768 (16 KiB, aligned on 4K & 16K hosts) -> -EINVAL (-22)
  vshad = i64.const 32768
  v16k = i64.const 16384
  vr_shad_prot = call.cap 5 2 (i64, i64, i32) -> (i64) vmh (vshad, v16k, vro)
  vr_shad_unmap = call.cap 5 1 (i64, i64) -> (i64) vmh (vshad, v16k)

  ; 4) sub(393216, 16) attenuation (64 KiB sub-space): mapping at relative off=0 succeeds, off=65536 -> -EINVAL (-22)
  vsub_base = i64.const 393216
  v16_log2 = i64.const 16
  vsub = call.cap 5 4 (i64, i64) -> (i32) vmh (vsub_base, v16_log2)
  vz = i64.const 0
  vr_sub_ok = call.cap 5 0 (i64, i64, i32) -> (i64) vsub (vz, v64k, vrw)
  vr_sub_deny = call.cap 5 0 (i64, i64, i32) -> (i64) vsub (v64k, v64k, vrw)

  ; 5) create_region(65536) -> map SharedRegion at 524288 -> AddressSpace.map over it returns -EEXIST (-17)
  vreg = call.cap 5 5 (i64) -> (i32) vmh (v64k)
  vsr_off = i64.const 524288
  vr_srmap = call.cap 4 0 (i64, i64, i64, i32) -> (i64) vreg (vsr_off, vz, v64k, vrw)
  vr_eexist = call.cap 5 0 (i64, i64, i32) -> (i64) vmh (vsr_off, v64k, vrw)
  ; Unmap and close region (op 5) -> refund budget so a second create_region(65536) succeeds
  vr_srunmap = call.cap 4 1 (i64, i64) -> (i64) vreg (vsr_off, v64k)
  vr_srclose = call.cap 4 5 () -> (i64) vreg ()
  vreg2 = call.cap 5 5 (i64) -> (i32) vmh (v64k)
  vr_srclose2 = call.cap 4 5 () -> (i64) vreg2 ()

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
  i64.store vo vr_shad_prot offset=72
  i64.store vo vr_shad_unmap offset=80
  i64.store vo vr_sub_ok offset=88
  i64.store vo vr_sub_deny offset=96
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
            assert_eq!(
                read(72),
                errno::EINVAL,
                "{label}: protect over ShadowArena -> -EINVAL"
            );
            assert_eq!(
                read(80),
                errno::EINVAL,
                "{label}: unmap over ShadowArena -> -EINVAL"
            );
            assert_eq!(read(88), 0, "{label}: sub map in range");
            assert_eq!(
                read(96),
                errno::EINVAL,
                "{label}: sub map outside range -> -EINVAL"
            );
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
  vr = call.cap 5 5 (i64) -> (i32) vmh (vbig)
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
  vreg = call.cap 5 5 (i64) -> (i32) vmh (v128k)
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
  vpost = call.cap 4 6 (i64, i64) -> (i32) vreg (vpoff, vbadge)
  vpsig = call.cap 4 7 () -> (i64) vpost ()
  vpcls = call.cap 4 5 () -> (i64) vpost ()
  vseen_badge = i64.load vwa offset=64
  vseen_seq = i32.load vwa offset=72
  vseen_seq64 = i64.extend_i32_s vseen_seq

  ; SharedRegion.page_size (op 3) >= 4096, and close while still mapped returns -EBUSY (-16)
  vgran = call.cap 4 3 () -> (i64) vreg ()
  vbusy = call.cap 4 5 () -> (i64) vreg ()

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
  vatt = call.cap 4294967295 4 () -> (i32) vh0 ()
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
memory 18 shadow 16384 32768
func () -> (i64) {
block 0 () {
  vh0 = i32.const 0
  vatt = call.cap 4294967295 4 () -> (i32) vh0 ()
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
  vreg = call.cap 5 5 (i64) -> (i32) vmh (v64k)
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

  vcid = call.cap 6 17 (i64) -> (i32) vih (vrec)
  vst, vrv = call.cap 6 1 (i32) -> (i64, i64) vih (vcid)

  ; Read back parent's mapped SharedRegion — child mutated [65536] to 1042!
  vseen = i64.load v64k
  vchild_att = i64.load v64k offset=8
  vparent_att = call.cap 4294967295 4 () -> (i32) vh0 ()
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
    let mut dur_parent_raw = parse(
        r#"
memory 18 shadow 32768 65536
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
  vr_plain = call.cap 6 17 (i64) -> (i32) vih (vrec)

  i32.store vrec vdh offset=8
  vr_dur = call.cap 6 17 (i64) -> (i32) vih (vrec)

  vo = i64.const 24576
  vp64 = i64.extend_i32_s vr_plain
  vd64 = i64.extend_i32_s vr_dur
  i64.store vo vp64 offset=0
  i64.store vo vd64 offset=8

  vz = i32.const 0
  vok = i32.ge_s vr_dur vz
  br_if vok 1 () 2 ()
}
block 1 (vih = 0.vih, vr_dur = 0.vr_dur, vo = 0.vo) {
  vst, vatt = call.cap 6 1 (i32) -> (i64, i64) vih (vr_dur)
  i64.store vo vatt offset=16
  return vatt
}
block 2 (vd64 = 0.vd64) {
  return vd64
}
}
"#,
    );
    push_str(&mut dur_parent_raw, 28672, b"inst");
    push_str(&mut dur_parent_raw, 28688, b"plain");
    push_str(&mut dur_parent_raw, 28704, b"durable");
    push_str(&mut dur_parent_raw, 28720, b"budget");
    let dur_parent =
        transform_module_assume_confined(&dur_parent_raw).expect("instrument dur_parent");

    // Case A: durable parent WITHOUT FreezeAuthority -> plain = -ENOEXEC, durable = -EPERM
    run_all_engines(
        &dur_parent,
        &[],
        |mode, clif| RunConfig {
            mode,
            initial_grants: vec![
                InitialGrant {
                    name: "inst".into(),
                    kind: GrantKind::Instantiator,
                },
                InitialGrant {
                    name: "plain".into(),
                    kind: GrantKind::Module(compile_for(&child_plain, clif)),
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
                    kind: GrantKind::Module(compile_for(&child_plain, clif)),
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

  ; 1) provenance (op 5): host-granted handle -> 0
  vprov = call.cap 4294967295 5 (i32) -> (i32) vh0 (vmh)

  ; 2) pipe (op 16): self.pipe(fds_ptr) -> 0, writes (r_end:i32, w_end:i32) at [16448..16456]
  vfds = i64.const 16448
  vpr = call.cap 4294967295 16 (i64) -> (i32) vh0 (vfds)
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

  ; 4) op 18 (schema) for interned type_id of type 1 into [20480..20480+256]
  vtid = self.type_id 1
  vsc_buf = i64.const 20480
  v256 = i64.const 256
  vsc_len = call.cap 4294967295 18 (i32, i64, i64) -> (i32) vh0 (vtid, vsc_buf, v256)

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
            assert_eq!(read(0), 0, "{label}: host grant provenance == 0");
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

// -----------------------------------------------------------------------------
// 5. Blocking cap: offload thread, GuestFiber FIBER_PARKED, freeze-landed
//    STATE_UNWINDING -> Trap::ThreadFault, and non-durable snapshot refusal.
// -----------------------------------------------------------------------------

#[test]
fn blocking_cap_offload_fiber_park_and_freeze_refusal() {
    // 1) Normal blocking call + GuestFiber calling Blocking.work (yields FIBER_PARKED=3 on
    //    `cont.resume`, then finishes on `cont.resume.block`).
    // Knuth LCG(seed=1, iters=1): 1 * 6364136223846793005 + 1442695040888963407
    let expected_lcg: i64 = 1u64
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1_442_695_040_888_963_407) as i64;

    let mut m = parse(
        r#"
memory 16
func () -> (i64) {
block 0 () {
  vh0 = i32.const 0
  vp = i64.const 28672
  vl = i64.const 3
  vbh = call.cap 4294967295 2 (i64, i64) -> (i32) vh0 (vp, vl)

  ; Direct Blocking.work(seed=1, iters=1)
  v1 = i64.const 1
  vr1 = call.cap 10 0 (i64, i64) -> (i64) vbh (v1, v1)

  ; Inside GuestFiber: resume non-blocking -> FIBER_PARKED (3), then cont.resume.block -> FIBER_DONE (1)
  vf = ref.func 1
  vbh64 = i64.extend_i32_s vbh
  vk = cont.new vf vbh64
  vz = i64.const 0
  vs1, vv1 = cont.resume vk vz
  vs2, vv2 = cont.resume.block vk vz

  vo = i64.const 16384
  vs1_64 = i64.extend_i32_s vs1
  vs2_64 = i64.extend_i32_s vs2
  i64.store vo vr1 offset=0
  i64.store vo vs1_64 offset=8
  i64.store vo vs2_64 offset=16
  i64.store vo vv2 offset=24
  return vv2
}
}
func (i64, i64) -> (i64) {
block 0 (vbh64: i64, vunused: i64) {
  vbh = i32.wrap_i64 vbh64
  v1 = i64.const 1
  vr = call.cap 10 0 (i64, i64) -> (i64) vbh (v1, v1)
  return vr
}
}
"#,
    );
    push_str(&mut m, 28672, b"blk");

    run_all_engines(
        &m,
        &[],
        |mode, _clif| RunConfig {
            mode,
            initial_grants: vec![InitialGrant {
                name: "blk".into(),
                kind: GrantKind::Blocking(BlockingState::new(Duration::from_millis(25))),
            }],
            ..RunConfig::default()
        },
        |label, out| {
            assert_eq!(
                out.exit,
                ContextExit::Returned(vec![expected_lcg]),
                "{label}: Blocking.work LCG result mismatch"
            );
            let read = |off: u64| read_i64(out, 16384 + off);
            assert_eq!(read(0), expected_lcg, "{label}: direct call result");
            assert_eq!(read(8), 3, "{label}: fiber must yield FIBER_PARKED (3)");
            assert_eq!(read(16), 1, "{label}: fiber resume.block -> FIBER_DONE (1)");
            assert_eq!(read(24), expected_lcg, "{label}: fiber LCG result");
        },
    );

    // 2) Durable module holding a live `Blocking` handle: triggering freeze must refuse snapshot
    //    fail-closed (`out.snapshot.is_none()`), and triggering freeze while a Blocking call is
    //    active must end with `Trap::ThreadFault` (STATE_UNWINDING).
    let (dur_blk, _) = parse_durable(
        r#"
memory 17 shadow 32768 65536
func () -> (i64) {
block 0 () {
  vh1 = i32.const 1
  v0 = call.cap 100 0 () -> (i64) vh1 ()
  v1 = i64.const 1
  vsum = i64.add v0 v1
  return vsum
}
}
"#,
    );
    for (label, mode) in [
        ("Bytecode(Coop)", RunMode::Cooperative),
        ("Bytecode(Parallel)", RunMode::Parallel),
    ] {
        let cap = FreezeOnCallCap::new(true);
        let cap_ctl = Arc::clone(&cap);
        let mut router = CapRouter::new();
        router.route_type(100, cap);
        let out = run_module(
            &dur_blk,
            0,
            &[],
            RunConfig {
                mode,
                caps: Arc::new(router),
                on_domain_created: Some(Arc::new(move |_id, ctl| {
                    *cap_ctl.ctl.lock().unwrap() = Some(ctl);
                })),
                initial_grants: vec![
                    InitialGrant {
                        name: "trig".into(),
                        kind: GrantKind::Host {
                            type_id: 100,
                            inner_handle: 1,
                        },
                    },
                    InitialGrant {
                        name: "blk".into(),
                        kind: GrantKind::Blocking(BlockingState::new(Duration::ZERO)),
                    },
                ],
                ..RunConfig::default()
            },
        )
        .expect("run durable with Blocking handle");
        assert!(
            out.snapshot.is_none(),
            "{label}: live Blocking handle must refuse durable snapshot capture"
        );
    }

    // 3) Deterministic §12.8 4A.7 freeze-landed gate: `FreezeOnCallCap` sets `STATE_UNWINDING`
    //    and the immediately following `Blocking.work` call (before any freeze-poll safepoint)
    //    must fail closed with `Trap::ThreadFault` across all 3 engines (zero timing sensitivity).
    let mut unwind_mod = parse(
        r#"
memory 17 shadow 32768 65536
func () -> (i64) {
block 0 () {
  vh0 = i32.const 0
  vp_t = i64.const 28672
  vl_t = i64.const 4
  vth = call.cap 4294967295 2 (i64, i64) -> (i32) vh0 (vp_t, vl_t)
  vp_b = i64.const 28688
  vl_b = i64.const 3
  vbh = call.cap 4294967295 2 (i64, i64) -> (i32) vh0 (vp_b, vl_b)
  ; Arm STATE_UNWINDING synchronously in the shadow header
  vtrig = call.cap 100 0 () -> (i64) vth ()
  ; Immediately enter Blocking.work in the same block -> must trap ThreadFault
  v1 = i64.const 1
  vr = call.cap 10 0 (i64, i64) -> (i64) vbh (v1, v1)
  return vr
}
}
"#,
    );
    push_str(&mut unwind_mod, 28672, b"trig");
    push_str(&mut unwind_mod, 28688, b"blk");
    run_all_engines(
        &unwind_mod,
        &[],
        |mode, _clif| {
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
                        name: "trig".into(),
                        kind: GrantKind::Host {
                            type_id: 100,
                            inner_handle: 1,
                        },
                    },
                    InitialGrant {
                        name: "blk".into(),
                        kind: GrantKind::Blocking(BlockingState::new(Duration::from_millis(1))),
                    },
                ],
                ..RunConfig::default()
            }
        },
        |label, out| {
            assert_eq!(
                out.exit,
                ContextExit::Trapped(Trap::ThreadFault),
                "{label}: Blocking.work landing in STATE_UNWINDING must trap ThreadFault"
            );
            assert!(
                out.snapshot.is_none(),
                "{label}: trapped STATE_UNWINDING run must emit no snapshot"
            );
        },
    );
}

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
    let mut raw = parse(
        r#"
memory 18 shadow 32768 65536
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
  vreg = call.cap 5 5 (i64) -> (i32) vmh (v64k)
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
    push_str(&mut raw, 28672, b"memory");
    push_str(&mut raw, 28688, b"trig");
    push_str(&mut raw, 28704, b"freeze");
    let dur = transform_module_assume_confined(&raw).expect("instrument durable shared region");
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
  vreg = call.cap 5 5 (i64) -> (i32) vas (vsz)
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
  vch = call.cap 6 17 (i64) -> (i32) vinst (vr)

  ; Acquire LiveOffer for export 0 of server_child
  vz64 = i64.const 0
  voff = call.cap 6 14 (i32, i64) -> (i32) vinst (vch, vz64)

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
  vch = call.cap 6 17 (i64) -> (i32) vinst (vr)

  vz64 = i64.const 0
  voff = call.cap 6 14 (i32, i64) -> (i32) vinst (vch, vz64)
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
