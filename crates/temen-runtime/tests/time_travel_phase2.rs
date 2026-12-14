//! Phase 2 Time-Travel & Persistence Consolidation (`#3318`, closing `#2659`, `#2541`, `#2658`,
//! `#1696`, advancing `#3098`, part of `#3316`):
//!
//! Verifies host-captured canonical `FrameSnap` (`TAG_FRAMES`, v60) freeze/thaw on plain
//! **un-instrumented** `Engine::Bytecode` modules across:
//! 1. Deep recursion, loops, `f32`/`f64`/`v128`, `setjmp`/`longjmp`, vCPU TLS, and double-freeze
//!    in both `RunMode::Cooperative` and `RunMode::Parallel`.
//! 2. Multi-thread futex park + unstarted, suspended (`consumed = true`), and mid-execution live
//!    `GuestFiber`s.
//! 3. §22 Guest-JIT units (`Jit.compile`/`install`/`invoke`/`call.dyn`) without durable
//!    instrumentation (`#1696`).
//! 4. Live §14 detached child running a **distinct child module** (`module_ir`) sharing a `Pipe`
//!    and a `SharedRegion` with its parent across freeze/thaw (`#3098`).
//! 5. All five runtime drivers: `run()`, `CoopPump` (`#2659`), `ParallelRun` (`#2541`),
//!    `DomainSession` (`freeze_idle` + `from_artifact` + mid-call freeze), and
//!    `RuntimeDebugSession` (`freeze_artifact` <-> `thaw` and `run` freeze -> `from_artifact`,
//!    `#2658`).
//! 6. `TAG_HOST_CAPS` capture/restore round-trip and fail-closed validation before guest resume.
//! 7. Untrusted `TAG_FRAMES` & nested `module_ir` tamper rejection (`#3034`).

use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{Arc, Mutex};

use temen_encode::encode_module;
use temen_ir::{Data, Module, SpawnRec};
use temen_kernel::{CapOutcome, ContextExit, ContextId, DomainControl, DomainId, GuestMem, Limits};
use temen_runtime::debug::{DebugStop, RuntimeDebugSession};
use temen_runtime::{
    compile_bytecode, module_digest, run, thaw, CapHandler, CoopPump, DomainSession, GrantKind,
    InitialGrant, JitGrantConfig, ParallelRun, ParallelStep, PumpStep, RunConfig, RunMode,
    RuntimeSnapshotError,
};
use temen_snapshot::runtime::{
    decode_runtime_artifact, encode_runtime_artifact, ContextFramesKind, DetachedChildSnap,
    FrameVal, SetJmpSnap,
};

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
}

impl FreezeOnNthCallCap {
    fn new(trigger_on: Option<u32>) -> Arc<Self> {
        Arc::new(Self {
            ctl: Mutex::new(None),
            trigger_on,
            calls: AtomicU32::new(0),
        })
    }
}

impl CapHandler for FreezeOnNthCallCap {
    fn bind_control(&self, _domain: DomainId, ctl: DomainControl) {
        *self.ctl.lock().unwrap() = Some(ctl);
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
fn uninstrumented_bytecode_freeze_thaw_coop_parallel_and_double_freeze() {
    // Plain un-instrumented IR (no `shadow`, no `temen-durable` transform!) exercising:
    // - multi-frame recursion,
    // - vCPU TLS across freeze/thaw,
    // - live f64 + v128 registers across freeze/thaw,
    // - setjmp/longjmp across freeze/thaw,
    // - double freeze (`freeze -> thaw -> freeze -> thaw`).
    let (m, digest) = parse(
        r#"
memory 17
func () -> (i64) {
block 0 () {
  vtls = i64.const 777
  vcpu.tls.set vtls
  vbuf = i64.const 20480
  vrc = setjmp vbuf
  vz = i32.const 0
  vis0 = i32.eq vrc vz
  br_if vis0 1 () 2 (vrc)
}
block 1 () {
  v3 = i64.const 3
  vrec = call 1 (v3)
  ; Unreachable if longjmp fired inside func 1.
  return vrec
}
block 2 (jval: i32) {
  vj64 = i64.extend_i32_s jval
  vtls2 = vcpu.tls.get
  vsum = i64.add vj64 vtls2
  return vsum
}
}
func (i64) -> (i64) {
block 0 (n: i64) {
  vh = i32.const 1
  ; Hold live f64 and v128 across call.cap freeze boundary!
  vf = f64.const 2.5
  vc = i32.const 5
  vv = i32x4.splat vc
  vcap = call.cap 100 0 (i64) -> (i64) vh (n)
  vlane = i32x4.extract_lane 2 vv
  vl64 = i64.extend_i32_s vlane
  vfi = i64.trunc_f64_s vf
  vbase = i64.add vcap vl64
  vtot = i64.add vbase vfi
  vz = i64.const 0
  vdone = i64.le_s n vz
  br_if vdone 1 (vh, vtot) 2 (n, vtot)
}
block 1 (h1: i32, tot1: i64) {
  ; Trigger a second cap call at leaf before longjmp(20480, tot1)
  vcap2 = call.cap 100 1 (i64) -> (i64) h1 (tot1)
  vbuf = i64.const 20480
  v32 = i32.wrap_i64 vcap2
  longjmp vbuf v32
  unreachable
}
block 2 (n2: i64, tot2: i64) {
  v1 = i64.const 1
  vn1 = i64.sub n2 v1
  vsub = call 1 (vn1)
  vout = i64.add tot2 vsub
  return vout
}
}
"#,
    );
    let eng = compile_bytecode(&m).unwrap();

    // Oracle run (no freeze):
    // n=3 -> 2 -> 1 -> 0 (leaf): vcap = 0 + 0 + 10 = 10; vtot = 10 + 5 + 2 = 17;
    // vcap2 = 17 + 1 + 10 = 28 -> longjmp(28) -> block 2: 28 + tls(777) = 805.
    let oracle = run(
        eng.clone(),
        0,
        &[],
        RunConfig {
            caps: FreezeOnNthCallCap::new(None),
            ..RunConfig::default()
        },
    );
    assert_eq!(oracle.exit, ContextExit::Returned(vec![805]));

    for mode in [RunMode::Cooperative, RunMode::Parallel] {
        // Freeze #1 at call 1 (mid-recursion, n=2), with setjmp frame & live f64/v128/TLS!
        let cap1 = FreezeOnNthCallCap::new(Some(1));
        let out1 = run(
            eng.clone(),
            0,
            &[],
            RunConfig {
                mode,
                caps: cap1,
                ..RunConfig::default()
            },
        );
        let snap1 = out1
            .snapshot
            .expect("first un-instrumented freeze must emit snapshot");
        let art1 = decode_runtime_artifact(&snap1).expect("decode v61 FrameSnap artifact");
        assert!(art1.has_frames(), "{mode:?}: must carry TAG_FRAMES");
        assert_eq!(art1.root_tls, 777);

        // Cross-engine Bytecode -> Cranelift FrameSnap thaw (#3319).
        // (Cranelift does not support `setjmp` on Windows; the non-setjmp loop test below also
        // asserts this unconditionally on all native targets.)
        #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
        if let Ok(clif) = temen_runtime::compile_cranelift(&m) {
            let clif_out = thaw(
                clif,
                digest,
                0,
                &snap1,
                RunConfig {
                    caps: FreezeOnNthCallCap::new(None),
                    ..RunConfig::default()
                },
            )
            .expect("Bytecode -> Cranelift FrameSnap thaw");
            assert_eq!(clif_out.exit, ContextExit::Returned(vec![805]));
        }

        // Thaw #1 and freeze AGAIN at leaf cap call (call 2 in resumed run)!
        let cap2 = FreezeOnNthCallCap::new(Some(2));
        let out2 = thaw(
            eng.clone(),
            digest,
            0,
            &snap1,
            RunConfig {
                mode,
                caps: cap2,
                ..RunConfig::default()
            },
        )
        .expect("first thaw");
        let snap2 = out2
            .snapshot
            .expect("second un-instrumented freeze must emit snapshot");
        let art2 = decode_runtime_artifact(&snap2).expect("decode second v60 artifact");
        assert!(art2.has_frames());

        // Thaw #2 and run to completion!
        let out3 = thaw(
            eng.clone(),
            digest,
            0,
            &snap2,
            RunConfig {
                mode,
                caps: FreezeOnNthCallCap::new(None),
                ..RunConfig::default()
            },
        )
        .expect("second thaw");
        assert_eq!(
            out3.exit,
            ContextExit::Returned(vec![805]),
            "{mode:?}: double freeze/thaw must match oracle"
        );
    }
}

#[test]
fn uninstrumented_multithread_futex_and_fibers_freeze_thaw() {
    // Plain un-instrumented IR with:
    // - Thread parked on `i32.atomic.wait` at [24576], woken by root after thaw.
    // - Unstarted fiber `f_unstarted` (never resumed before freeze).
    // - Suspended fiber `f_susp` (resumed once, suspended at `suspend`).
    // - Active fiber `f_active` (calls freeze cap while running inside `cont.resume`!).
    let (m, digest) = parse(
        r#"
memory 17
; func 0: root
func () -> (i64) {
block 0 () {
  v0 = i64.const 0
  v24k = i64.const 24576
  vz32 = i32.const 0
  i32.store v24k vz32
  ; Spawn worker thread (func 1) that parks on futex [24576] == 0.
  varg = i64.const 40
  vth = thread.spawn 1 varg v0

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

  ; Resume `vf_active`: it invokes cap 100/0 which triggers freeze WHILE running on the fiber!
  ; After thaw, `cont.resume` re-executes and finishes the fiber (returns tag=0, val=30+15=45).
  v5 = i64.const 5
  vtag_a, vval_a = cont.resume vf_active v5

  ; Now wake the parked worker thread (writes 1 to [24576] and notifies), then join it!
  vone32 = i32.const 1
  i32.store v24k vone32
  vone_w = i32.const 1
  vn = atomic.notify v24k vone_w
  vst, vth_res = thread.join vth

  ; Finish `vf_susp` (resumed with 2 -> 21 + 2 = 23) and `vf_unstarted` (10 + 3 = 13, then + 4 = 17).
  v2 = i64.const 2
  vt_s2, vv_s2 = cont.resume vf_susp v2
  v3 = i64.const 3
  vt_u1, vv_u1 = cont.resume vf_unstarted v3
  v4 = i64.const 4
  vt_u2, vv_u2 = cont.resume vf_unstarted v4

  ; Total: vval_s(21) + vval_a(45) + vth_res(47) + vv_s2(23) + vv_u1(13) + vv_u2(17) = 166
  s1 = i64.add vval_s vval_a
  s2 = i64.add s1 vth_res
  s3 = i64.add s2 vv_s2
  s4 = i64.add s3 vv_u1
  s5 = i64.add s4 vv_u2
  return s5
}
}
; func 1: thread entry (i64, i64) -> (i64)
func (i64, i64) -> (i64) {
block 0 (a: i64, b: i64) {
  v24k = i64.const 24576
  vz32 = i32.const 0
  vinf = i64.const -1
  vw = i32.atomic.wait v24k vz32 vinf
  v7 = i64.const 7
  vout = i64.add a v7
  return vout
}
}
; func 2: suspending fiber (i64, i64) -> (i64)
func (i64, i64) -> (i64) {
block 0 (a0: i64, a1: i64) {
  vfirst = i64.add a0 a1
  vnext = suspend vfirst
  vout = i64.add vfirst vnext
  return vout
}
}
; func 3: fiber that freezes mid-execution (i64, i64) -> (i64)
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
    let eng = compile_bytecode(&m).unwrap();

    let oracle = run(
        eng.clone(),
        0,
        &[],
        RunConfig {
            caps: FreezeOnNthCallCap::new(None),
            ..RunConfig::default()
        },
    );
    assert_eq!(oracle.exit, ContextExit::Returned(vec![166]));

    for mode in [RunMode::Cooperative, RunMode::Parallel] {
        let out = run(
            eng.clone(),
            0,
            &[],
            RunConfig {
                mode,
                caps: FreezeOnNthCallCap::new(Some(0)),
                ..RunConfig::default()
            },
        );
        let snap = out.snapshot.expect("multithread+fiber freeze snapshot");
        let art = decode_runtime_artifact(&snap).expect("decode");
        assert!(art.has_frames());
        assert_eq!(art.fibers.len(), 3, "{mode:?}: all 3 fibers captured");

        let thawed = thaw(
            eng.clone(),
            digest,
            0,
            &snap,
            RunConfig {
                mode,
                caps: FreezeOnNthCallCap::new(None),
                ..RunConfig::default()
            },
        )
        .expect("thaw multithread+fiber");
        assert_eq!(
            thawed.exit,
            ContextExit::Returned(vec![166]),
            "{mode:?}: thawed multithread+fiber result"
        );
    }
}

#[test]
fn uninstrumented_guest_jit_unit_freeze_thaw_1696() {
    // §22 Guest-JIT unit compiled, installed, and invoked in a plain un-instrumented Bytecode
    // domain, frozen while holding live `JitCode` + installed dispatch slot AND mid-call inside
    // the JIT unit, then thawed cleanly (`#1696`).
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
    let eng = compile_bytecode(&m).unwrap();

    let make_cfg = |mode: RunMode, trigger: Option<u32>| RunConfig {
        mode,
        caps: FreezeOnNthCallCap::new(trigger),
        initial_grants: vec![InitialGrant {
            name: "jit".into(),
            kind: GrantKind::Jit(JitGrantConfig::new(4)),
        }],
        ..RunConfig::default()
    };

    let oracle = run(eng.clone(), 0, &[], make_cfg(RunMode::Cooperative, None));
    assert_eq!(oracle.exit, ContextExit::Returned(vec![103]));

    for mode in [RunMode::Cooperative, RunMode::Parallel] {
        let out = run(eng.clone(), 0, &[], make_cfg(mode, Some(0)));
        let snap = out.snapshot.expect("JIT mid-unit freeze snapshot");
        let art = decode_runtime_artifact(&snap).expect("decode JIT snapshot");
        assert!(art.has_frames());
        assert!(!art.jit_tables.is_empty());

        let thawed = thaw(eng.clone(), digest, 0, &snap, make_cfg(mode, None))
            .expect("thaw un-instrumented JIT unit");
        assert_eq!(
            thawed.exit,
            ContextExit::Returned(vec![103]),
            "{mode:?}: thawed §22 JIT unit must match oracle"
        );
    }
}

#[test]
fn live_detached_child_distinct_module_shared_pipe_and_region_3098() {
    // Distinct child module: reads an 8-byte i64 from starter pipe `p_read` (arg 0), adds the
    // value stored in pre-mapped SharedRegion at [65536], writes the result back to [65536 + 8],
    // and returns it!
    let gran = temen_mem::host_region_granularity() as u64;
    let reg_win = gran.max(65536);

    let (mut child_mod, _) = parse(&format!(
        r#"
memory 18
func () -> (i64) {{
block 0 () {{
  vh0 = i32.const 0
  vp_name = i64.const 28672
  vp_len = i64.const 3
  p_read = call.cap 4294967295 2 (i64, i64) -> (i32) vh0 (vp_name, vp_len)
  vbuf = i64.const 20480
  v8 = i64.const 8
  vn = call.cap 0 0 (i64, i64) -> (i64) p_read (vbuf, v8)
  vmsg = i64.load vbuf
  vreg = i64.const {reg_win}
  vshared = i64.load vreg
  vsum = i64.add vmsg vshared
  i64.store vreg vsum offset=8
  return vsum
}}
}}
"#
    ));
    push_bytes(&mut child_mod, 28672, b"pin");
    let child_eng = compile_bytecode(&child_mod).unwrap();

    // Parent: allocates a SharedRegion, maps it at `reg_win`, creates a Pipe via `self.pipe`,
    // spawns the distinct child granting `"pin"` = pipe read end and pre-mapped `SharedRegion`,
    // triggers a freeze while the child is blocked reading the pipe, and AFTER THAW writes `300`
    // to the SharedRegion and `42` to the pipe, joins the child, and checks both the child's
    // return and its write to [reg_win + 8]!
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

  ; Mint SharedRegion (AddressSpace cap_id 3, op 4) and map at `reg_win` (prot RW = 3).
  vsz = i64.const {reg_win}
  vreg = call.cap 3 4 (i64) -> (i32) vmem (vsz)
  vz = i64.const 0
  vrw = i32.const 3
  vmr = call.cap 4 0 (i64, i64, i64, i32) -> (i64) vreg (vsz, vz, vsz, vrw)

  ; Create Pipe via `self.pipe` (cap_id 4294967295, op 14): writes (r_end: i32, w_end: i32) at [16448].
  vfds = i64.const 16448
  vpr_rc = call.cap 4294967295 14 (i64) -> (i64) vh0 (vfds)
  vpr = i32.load vfds offset=0
  vpw = i32.load vfds offset=4

  ; Build 16-byte GrantRec at [20600]: [name_ptr: u32 = 28736 ("pin"), name_len: u32 = 3, handle: i32 = vpr, pad: 0]
  vgrec = i64.const 20600
  vpin_ptr = i32.const 28736
  vpin_len = i32.const 3
  i32.store vgrec vpin_ptr offset=0
  i32.store vgrec vpin_len offset=4
  i32.store vgrec vpr offset=8

  ; Fill SpawnRec at [20480]:
  ;   offset 4: pager = -1
  ;   offset 8: modh = vch
  ;   offset 12: budget = vbud
  ;   offset 16: grants_ptr = 20600
  ;   offset 24: grants_n = 1
  ;   offset 48: region = vreg
  ;   offset 56: child_off = reg_win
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

  ; Freeze BEFORE writing to pipe/region (child is live and parked/running on `p_read`)!
  vh1 = i32.const 1
  v0 = i64.const 0
  vf = call.cap 100 0 (i64) -> (i64) vh1 (v0)

  ; AFTER THAW: write 300 into SharedRegion and 42 into Pipe!
  v300 = i64.const 300
  i64.store vsz v300
  vmsg_off = i64.const 24576
  v42 = i64.const 42
  i64.store vmsg_off v42
  v8 = i64.const 8
  vw = call.cap 0 1 (i64, i64) -> (i64) vpw (vmsg_off, v8)

  ; Join child and verify both child's return (342) and its SharedRegion write (342)!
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
    let parent_digest = module_digest(&parent_mod);
    let parent_eng = compile_bytecode(&parent_mod).unwrap();

    let make_cfg = |mode: RunMode, trigger: Option<u32>, include_child_grant: bool| {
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
                kind: GrantKind::Module(child_eng.clone()),
            });
        }
        RunConfig {
            mode,
            limits: Limits {
                mem: 64 << 20,
                fuel: u64::MAX,
                tasks: 32,
                lanes: 16,
            },
            caps: FreezeOnNthCallCap::new(trigger),
            initial_grants: grants,
            ..RunConfig::default()
        }
    };

    for mode in [RunMode::Cooperative, RunMode::Parallel] {
        let out = run(parent_eng.clone(), 0, &[], make_cfg(mode, Some(0), true));
        let snap = out.snapshot.unwrap_or_else(|| {
            panic!(
                "{mode:?}: missing parent+child freeze snapshot (exit={:?}, notes={:?})",
                out.exit, out.notes
            )
        });
        let art = decode_runtime_artifact(&snap).expect("decode parent+child snapshot");
        assert!(art.has_frames());
        assert_eq!(art.detached_children.len(), 1);
        assert!(
            art.detached_children[0].artifact.is_some(),
            "{mode:?}: live child artifact captured"
        );
        assert!(
            art.detached_children[0].module_ir.is_some(),
            "{mode:?}: distinct child module_ir embedded"
        );

        // Thaw WITHOUT re-passing `GrantKind::Module(child_eng)`: thaw must decode, verify,
        // digest-check, and compile `ch.module_ir`, re-wire the shared Pipe + SharedRegion,
        // and resume both parent and live child!
        let thawed = thaw(
            parent_eng.clone(),
            parent_digest,
            0,
            &snap,
            make_cfg(mode, None, false),
        )
        .expect("thaw live parent+child cut");
        assert_eq!(
            thawed.exit,
            ContextExit::Returned(vec![684]),
            "{mode:?}: parent + live child must observe shared Pipe + SharedRegion (342 + 342)"
        );
    }
}

#[test]
fn all_five_drivers_freeze_and_thaw() {
    // Counting loop: sums 1..=200 = 20_100, writing intermediate sum to [16384].
    let (m, digest) = parse(
        r#"
memory 17
export 0 func "inc" 1
func () -> (i64) {
block 0 () {
  v0 = i64.const 0
  v1 = i64.const 1
  br 1 (v1, v0)
}
block 1 (i: i64, acc: i64) {
  v200 = i64.const 200
  vgt = i64.gt_s i v200
  br_if vgt 2 (acc) 3 (i, acc)
}
block 2 (final_acc: i64) {
  vaddr = i64.const 16384
  i64.store vaddr final_acc
  return final_acc
}
block 3 (i3: i64, acc3: i64) {
  vnext_acc = i64.add acc3 i3
  vone = i64.const 1
  vnext_i = i64.add i3 vone
  br 1 (vnext_i, vnext_acc)
}
}
func (i64) -> (i64) {
block 0 (delta: i64) {
  vaddr = i64.const 16384
  vcur = i64.load vaddr
  vnew = i64.add vcur delta
  i64.store vaddr vnew
  return vnew
}
}
"#,
    );
    let eng = compile_bytecode(&m).unwrap();

    // 1. CoopPump::freeze_now() at PumpStep::Paused (`#2659`).
    {
        let mut pump = CoopPump::new(
            eng.clone(),
            0,
            &[],
            RunConfig {
                quantum: 8,
                ..RunConfig::default()
            },
        )
        .unwrap();
        let step = pump.pump_for(32);
        assert!(matches!(step, PumpStep::Paused));
        let snap = pump.freeze_now().expect("CoopPump::freeze_now");
        // Cross-engine CoopPump (Bytecode) -> Cranelift FrameSnap thaw (#3319).
        #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
        {
            let clif = temen_runtime::compile_cranelift(&m).unwrap();
            let clif_out =
                thaw(clif, digest, 0, &snap, RunConfig::default()).expect("Cranelift thaw");
            assert_eq!(clif_out.exit, ContextExit::Returned(vec![20_100]));
        }
        let thawed = thaw(eng.clone(), digest, 0, &snap, RunConfig::default()).unwrap();
        assert_eq!(thawed.exit, ContextExit::Returned(vec![20_100]));
    }

    // 2. CoopPump via `domain_ctl().trigger_freeze()` (`#2659`).
    {
        let mut pump = CoopPump::new(
            eng.clone(),
            0,
            &[],
            RunConfig {
                quantum: 8,
                ..RunConfig::default()
            },
        )
        .unwrap();
        assert!(matches!(pump.pump_for(16), PumpStep::Paused));
        pump.domain_ctl().trigger_freeze();
        let out = match pump.pump() {
            PumpStep::Done(o) => o,
            _ => panic!("expected PumpStep::Done on triggered freeze"),
        };
        let snap = out.snapshot.expect("CoopPump triggered freeze snapshot");
        let thawed = thaw(eng.clone(), digest, 0, &snap, RunConfig::default()).unwrap();
        assert_eq!(thawed.exit, ContextExit::Returned(vec![20_100]));
    }

    // 3. ParallelRun::trigger_freeze() (`#2541`).
    {
        let (spin_mod, spin_digest) = parse(
            r#"
memory 17
func () -> (i64) {
block 0 () {
  v0 = i64.const 0
  v1 = i64.const 1
  br 1 (v1, v0)
}
block 1 (i: i64, acc: i64) {
  v500k = i64.const 500000
  vgt = i64.gt_s i v500k
  br_if vgt 2 (acc) 3 (i, acc)
}
block 2 (final_acc: i64) {
  return final_acc
}
block 3 (i3: i64, acc3: i64) {
  vnext_acc = i64.add acc3 i3
  vone = i64.const 1
  vnext_i = i64.add i3 vone
  br 1 (vnext_i, vnext_acc)
}
}
"#,
        );
        let spin_eng = compile_bytecode(&spin_mod).unwrap();
        let mut prun = ParallelRun::new(
            spin_eng.clone(),
            0,
            &[],
            RunConfig {
                quantum: 32,
                ..RunConfig::default()
            },
            true,
        )
        .unwrap();
        prun.trigger_freeze();
        let out = loop {
            match prun.step() {
                ParallelStep::Done(o) => break *o,
                ParallelStep::Idle => prun.wait(),
                ParallelStep::Paused | ParallelStep::CapPark { .. } => {}
            }
        };
        let expected = 500_000i64 * 500_001 / 2;
        if let Some(snap) = out.snapshot {
            let thawed = thaw(spin_eng, spin_digest, 0, &snap, RunConfig::default()).unwrap();
            assert_eq!(thawed.exit, ContextExit::Returned(vec![expected]));
        } else {
            // If the loop completed before `trigger_freeze` was observed, it must still return the exact answer.
            assert_eq!(out.exit, ContextExit::Returned(vec![expected]));
        }
    }

    // 4. DomainSession: `freeze_idle()` -> `DomainSession::from_artifact()` AND mid-call freeze.
    {
        let mut sess = DomainSession::new(eng.clone(), RunConfig::default()).unwrap();
        assert_eq!(
            sess.call_export("inc", &[10]).unwrap().exit,
            ContextExit::Returned(vec![10])
        );
        assert_eq!(
            sess.call_export("inc", &[25]).unwrap().exit,
            ContextExit::Returned(vec![35])
        );
        let idle_snap = sess.freeze_idle().expect("DomainSession::freeze_idle");
        let idle_art = decode_runtime_artifact(&idle_snap).expect("decode idle snapshot");
        let mut restored =
            DomainSession::from_artifact(eng.clone(), &idle_art, RunConfig::default())
                .expect("DomainSession::from_artifact");
        assert_eq!(
            restored.call_export("inc", &[7]).unwrap().exit,
            ContextExit::Returned(vec![42])
        );
        // Original session remained unmutated and usable!
        assert_eq!(
            sess.call_export("inc", &[1]).unwrap().exit,
            ContextExit::Returned(vec![36])
        );

        // Mid-call freeze inside DomainSession (Cooperative & Parallel):
        let (cap_mod, cap_digest) = parse(
            r#"
memory 17
func () -> (i64) {
block 0 () {
  vh = i32.const 1
  v5 = i64.const 5
  va = call.cap 100 0 (i64) -> (i64) vh (v5)
  v7 = i64.const 7
  vb = call.cap 100 1 (i64) -> (i64) vh (v7)
  vsum = i64.add va vb
  return vsum
}
}
"#,
        );
        let cap_eng = compile_bytecode(&cap_mod).unwrap();
        for mode in [RunMode::Cooperative, RunMode::Parallel] {
            let mut ds = DomainSession::new(
                cap_eng.clone(),
                RunConfig {
                    mode,
                    caps: FreezeOnNthCallCap::new(Some(0)),
                    ..RunConfig::default()
                },
            )
            .unwrap();
            let out = ds.call_func(0, &[]);
            let snap = out.snapshot.expect("DomainSession mid-call freeze");
            let thawed = thaw(
                cap_eng.clone(),
                cap_digest,
                0,
                &snap,
                RunConfig {
                    mode,
                    caps: FreezeOnNthCallCap::new(None),
                    ..RunConfig::default()
                },
            )
            .unwrap();
            // va = 5+0+10 = 15, vb = 7+1+10 = 18 -> 33
            assert_eq!(thawed.exit, ContextExit::Returned(vec![33]));
        }
    }

    // 5. RuntimeDebugSession (`#2658`):
    //    (a) DebugSession -> freeze_artifact() (non-destructive!) -> thaw()
    //    (b) CoopPump freeze -> RuntimeDebugSession::from_artifact() -> step + step_back + continue!
    {
        let mut dbg = RuntimeDebugSession::new(eng.clone(), 0, &[], RunConfig::default()).unwrap();
        for _ in 0..40 {
            assert_eq!(dbg.step_in(), DebugStop::Step);
        }
        let turn_at_freeze = dbg.turn();
        let dbg_snap = dbg
            .freeze_artifact()
            .expect("RuntimeDebugSession::freeze_artifact");

        // Debug session can still step forward and backward after non-destructive freeze!
        assert_eq!(dbg.step_in(), DebugStop::Step);
        assert_eq!(dbg.turn(), turn_at_freeze + 1);
        assert_eq!(dbg.step_back(), DebugStop::Step);
        assert_eq!(dbg.turn(), turn_at_freeze);

        // Thawing the debug session's snapshot finishes with the exact oracle answer!
        let thawed = thaw(eng.clone(), digest, 0, &dbg_snap, RunConfig::default()).unwrap();
        assert_eq!(thawed.exit, ContextExit::Returned(vec![20_100]));

        // Reverse direction: load frozen artifact into a fresh RuntimeDebugSession!
        let art = decode_runtime_artifact(&dbg_snap).unwrap();
        let mut dbg2 =
            RuntimeDebugSession::from_artifact(eng.clone(), 0, &[], &art, RunConfig::default())
                .expect("RuntimeDebugSession::from_artifact");
        assert_eq!(dbg2.turn(), 0);
        for _ in 0..10 {
            assert_eq!(dbg2.step_in(), DebugStop::Step);
        }
        assert_eq!(dbg2.turn(), 10);
        // Time-travel back to thawed anchor (turn 0)!
        assert_eq!(dbg2.seek(0), DebugStop::Step);
        assert_eq!(dbg2.turn(), 0);
        // Continue to completion!
        assert_eq!(
            dbg2.run_until_stop(),
            DebugStop::Exited(ContextExit::Returned(vec![20_100]))
        );
    }
}

struct StatefulHostCap {
    ctl: Mutex<Option<DomainControl>>,
    freeze_on_first: AtomicBool,
    counter: AtomicU32,
}

impl StatefulHostCap {
    fn new(freeze_on_first: bool, initial: u32) -> Arc<Self> {
        Arc::new(Self {
            ctl: Mutex::new(None),
            freeze_on_first: AtomicBool::new(freeze_on_first),
            counter: AtomicU32::new(initial),
        })
    }
}

impl CapHandler for StatefulHostCap {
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
        let v = self.counter.fetch_add(1, Ordering::AcqRel) + 1;
        if self.freeze_on_first.swap(false, Ordering::AcqRel) {
            if let Some(ref ctl) = *self.ctl.lock().unwrap() {
                ctl.trigger_freeze();
            }
        }
        CapOutcome::Ready(vec![i64::from(v)])
    }

    fn snapshot_host_caps(&self) -> Vec<(String, Vec<u8>)> {
        vec![(
            "demo.counter".to_string(),
            self.counter.load(Ordering::Acquire).to_le_bytes().to_vec(),
        )]
    }

    fn restore_host_caps(&self, caps: &[(String, Vec<u8>)]) -> Result<(), &'static str> {
        for (name, blob) in caps {
            if name == "demo.counter" {
                let arr: [u8; 4] = blob
                    .as_slice()
                    .try_into()
                    .map_err(|_| "bad demo.counter state length")?;
                self.counter
                    .store(u32::from_le_bytes(arr), Ordering::Release);
            }
        }
        Ok(())
    }
}

#[test]
fn host_caps_roundtrip_and_fail_closed() {
    let (m, digest) = parse(
        r#"
memory 17
func () -> (i64) {
block 0 () {
  vh = i32.const 1
  va = call.cap 100 0 () -> (i64) vh ()
  vb = call.cap 100 0 () -> (i64) vh ()
  vc = call.cap 100 0 () -> (i64) vh ()
  s1 = i64.add va vb
  s2 = i64.add s1 vc
  return s2
}
}
"#,
    );
    let eng = compile_bytecode(&m).unwrap();

    // Start at counter=10: va=11 (freezes!), then after thaw vb=12, vc=13 -> 11+12+13 = 36!
    let out = run(
        eng.clone(),
        0,
        &[],
        RunConfig {
            caps: StatefulHostCap::new(true, 10),
            ..RunConfig::default()
        },
    );
    let snap = out.snapshot.expect("host_caps freeze snapshot");
    let art = decode_runtime_artifact(&snap).expect("decode");
    assert_eq!(
        art.host_caps,
        vec![("demo.counter".to_string(), 11u32.to_le_bytes().to_vec())]
    );

    // Thaw with a fresh StatefulHostCap initialized at 0: restore_host_caps must restore 11!
    let restored_cap = StatefulHostCap::new(false, 0);
    let thawed = thaw(
        eng.clone(),
        digest,
        0,
        &snap,
        RunConfig {
            caps: restored_cap,
            ..RunConfig::default()
        },
    )
    .expect("thaw with host_caps");
    assert_eq!(thawed.exit, ContextExit::Returned(vec![36]));

    // Tampered TAG_HOST_CAPS blob (wrong length) must fail closed BEFORE running guest code!
    let mut bad_art = art.clone();
    bad_art.host_caps = vec![("demo.counter".to_string(), vec![0xFF, 0xFE])];
    let bad_bytes = encode_runtime_artifact(&bad_art);
    let bad_cap = StatefulHostCap::new(false, 0);
    assert!(matches!(
        thaw(
            eng,
            digest,
            0,
            &bad_bytes,
            RunConfig {
                caps: bad_cap,
                ..RunConfig::default()
            }
        ),
        Err(RuntimeSnapshotError::Malformed(_))
    ));
}

#[test]
fn untrusted_framesnap_tamper_and_child_ir_verification_3034() {
    let (m, digest) = parse(
        r#"
memory 17
func () -> (i64) {
block 0 () {
  v1 = i64.const 41
  vr = call 1 (v1)
  return vr
}
}
func (i64) -> (i64) {
block 0 (x: i64) {
  vh = i32.const 1
  vc = call.cap 100 0 (i64) -> (i64) vh (x)
  return vc
}
}
"#,
    );
    let eng = compile_bytecode(&m).unwrap();
    let out = run(
        eng.clone(),
        0,
        &[],
        RunConfig {
            caps: FreezeOnNthCallCap::new(Some(0)),
            ..RunConfig::default()
        },
    );
    let snap = out.snapshot.expect("baseline freeze");
    let base = decode_runtime_artifact(&snap).expect("decode baseline");
    assert!(base.has_frames());

    let assert_rejected = |label: &str, mutated: temen_snapshot::runtime::RuntimeArtifact| {
        let bytes = encode_runtime_artifact(&mutated);
        let res = thaw(
            eng.clone(),
            digest,
            0,
            &bytes,
            RunConfig {
                caps: FreezeOnNthCallCap::new(None),
                ..RunConfig::default()
            },
        );
        assert!(
            res.is_err(),
            "{label}: tampered TAG_FRAMES artifact must fail closed, got Ok"
        );
    };

    // 1. Forged out-of-bounds block PC.
    {
        let mut bad = base.clone();
        bad.context_frames[0].frames[0].block = 999;
        assert_rejected("OOB block PC", bad);
    }

    // 2. Forged out-of-bounds instruction PC.
    {
        let mut bad = base.clone();
        bad.context_frames[0].frames[0].inst = 999;
        assert_rejected("OOB inst PC", bad);
    }

    // 3. Register type mismatch (swap I64 reg with V128).
    {
        let mut bad = base.clone();
        if let Some((_, val)) = bad.context_frames[0].frames[0].values.first_mut() {
            *val = FrameVal::V128([0xAA; 16]);
        }
        assert_rejected("register ValType mismatch", bad);
    }

    // 4. Out-of-bounds register index.
    {
        let mut bad = base.clone();
        bad.context_frames[0].frames[0]
            .values
            .push((50_000, FrameVal::I64(0)));
        assert_rejected("OOB register index", bad);
    }

    // 5. Forged `pending_resume = true` on root (non-fiber, non-Suspend).
    {
        let mut bad = base.clone();
        bad.context_frames[0].pending_resume = true;
        assert_rejected("forged pending_resume on root", bad);
    }

    // 6. Forged SetJmpSnap pointing at non-SetJmp instruction.
    {
        let mut bad = base.clone();
        bad.context_frames[0].setjmps.push(SetJmpSnap {
            token: 1,
            frame_depth: 1,
            block: 0,
            inst: 0,
            saved_values: Vec::new(),
        });
        assert_rejected("forged SetJmpSnap PC", bad);
    }

    // 7. Untrusted nested child `module_ir` with invalid IR bytes fails closed.
    {
        let mut bad = base.clone();
        let mut child_art = base.clone();
        child_art
            .context_frames
            .retain(|c| c.kind == ContextFramesKind::Root);
        bad.detached_children.push(DetachedChildSnap {
            child_handle: 1,
            budget_id: 0,
            entry_func: 0,
            completed: None,
            artifact: Some(Box::new(child_art)),
            module_ir: Some(b"not-valid-temen-ir".to_vec()),
        });
        assert_rejected("malformed child module_ir", bad);
    }
}

#[path = "support/thaw_fuzz.rs"]
mod thaw_fuzz;

/// `#3342`: Structure-aware `FrameSnap` / `ContextFramesSnap` trust-boundary assertions across
/// `Engine::Bytecode`, `Engine::Cranelift`, and `RuntimeDebugSession::from_artifact`, plus
/// deterministic regression seeds driving `thaw_fuzz::fuzz_thaw_one`.
#[test]
fn structure_aware_framesnap_fuzz_regression_seeds_3342() {
    use temen_runtime::RuntimeDebugSession;
    use temen_snapshot::runtime::{
        ContextFramesKind, ContextFramesSnap, FrameSnap, FrameVal, SetJmpSnap,
    };

    let (m, digest) = parse(
        r#"
memory 16
func () -> (i64) {
block 0 () {
  vh = i32.const 1
  v7 = i64.const 7
  va = call.cap 100 0 (i64) -> (i64) vh (v7)
  return va
}
}
"#,
    );
    let bc_eng = compile_bytecode(&m).unwrap();
    #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
    let clif_eng = temen_runtime::compile_cranelift(&m).unwrap();

    let out = run(
        bc_eng.clone(),
        0,
        &[],
        RunConfig {
            caps: FreezeOnNthCallCap::new(Some(0)),
            ..RunConfig::default()
        },
    );
    let snap = out.snapshot.expect("baseline freeze");
    let base = decode_runtime_artifact(&snap).expect("decode baseline");

    let assert_rejected_all_engines =
        |label: &str, mutated: temen_snapshot::runtime::RuntimeArtifact| {
            let bytes = encode_runtime_artifact(&mutated);
            // 1. Bytecode thaw
            let bc_res = thaw(
                bc_eng.clone(),
                digest,
                0,
                &bytes,
                RunConfig {
                    caps: FreezeOnNthCallCap::new(None),
                    ..RunConfig::default()
                },
            );
            assert!(
                bc_res.is_err(),
                "{label}: Bytecode thaw must reject tampered artifact"
            );

            // 2. Cranelift thaw
            #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
            {
                let clif_res = thaw(
                    clif_eng.clone(),
                    digest,
                    0,
                    &bytes,
                    RunConfig {
                        mode: RunMode::Parallel,
                        caps: FreezeOnNthCallCap::new(None),
                        ..RunConfig::default()
                    },
                );
                assert!(
                    clif_res.is_err(),
                    "{label}: Cranelift thaw must reject tampered artifact"
                );
            }

            // 3. RuntimeDebugSession::from_artifact (direct struct, bypassing wire decoder)
            let dbg_res = RuntimeDebugSession::from_artifact(
                bc_eng.clone(),
                0,
                &[],
                &mutated,
                RunConfig {
                    caps: FreezeOnNthCallCap::new(None),
                    ..RunConfig::default()
                },
            );
            assert!(
                dbg_res.is_err(),
                "{label}: RuntimeDebugSession::from_artifact must reject tampered artifact"
            );
        };

    // Out-of-range unit_id
    {
        let mut bad = base.clone();
        bad.context_frames[0].frames[0].unit_id = 42;
        assert_rejected_all_engines("OOB unit_id", bad);
    }
    // Out-of-range func
    {
        let mut bad = base.clone();
        bad.context_frames[0].frames[0].func = 99;
        assert_rejected_all_engines("OOB func", bad);
    }
    // Non-ascending register indices (struct-level APIs bypass canonicalizing encoder)
    {
        let mut bad = base.clone();
        bad.context_frames[0].frames[0].values = vec![(1, FrameVal::I64(1)), (0, FrameVal::I32(1))];
        assert!(
            temen_runtime::thaw_artifact(
                bc_eng.clone(),
                0,
                &[],
                bad.clone(),
                RunConfig {
                    caps: FreezeOnNthCallCap::new(None),
                    ..RunConfig::default()
                },
            )
            .is_err(),
            "thaw_artifact must reject non-ascending reg indices"
        );
        assert!(
            RuntimeDebugSession::from_artifact(
                bc_eng.clone(),
                0,
                &[],
                &bad,
                RunConfig {
                    caps: FreezeOnNthCallCap::new(None),
                    ..RunConfig::default()
                },
            )
            .is_err(),
            "from_artifact must reject non-ascending reg indices"
        );
    }
    // Wrong SSA register ValType over wire + struct
    {
        let mut bad = base.clone();
        bad.context_frames[0].frames[0].values = vec![(0, FrameVal::F64(42))];
        assert_rejected_all_engines("mismatched SSA ValType", bad);
    }
    // Forged zero-token SetJmpSnap
    {
        let mut bad = base.clone();
        bad.context_frames[0].setjmps.push(SetJmpSnap {
            token: 0,
            frame_depth: 1,
            block: 0,
            inst: 0,
            saved_values: vec![],
        });
        assert_rejected_all_engines("zero setjmp token", bad);
    }
    // Upcall depth exceeding MAX_SIG_HANDLER_NEST (16)
    {
        let mut bad = base.clone();
        let base_frame = bad.context_frames[0].frames[0].clone();
        bad.context_frames[0].frames = vec![base_frame; 20];
        bad.context_frames[0].upcall_depths = (2..=18).collect();
        assert_rejected_all_engines("upcall_depths > MAX_SIG_HANDLER_NEST", bad);
    }
    // Duplicate ContextFramesKind::Root
    {
        let mut bad = base.clone();
        let dup = bad.context_frames[0].clone();
        bad.context_frames.push(dup);
        assert_rejected_all_engines("duplicate Root ContextFramesKind", bad);
    }
    // Orphaned ContextFramesKind::Thread(999)
    {
        let mut bad = base.clone();
        bad.context_frames.push(ContextFramesSnap {
            kind: ContextFramesKind::Thread(999),
            frames: bad.context_frames[0].frames.clone(),
            setjmps: vec![],
            next_setjmp_token: 1,
            upcall_depths: vec![],
            pending_resume: false,
            entry_pending_safepoint: false,
            is_fiber: false,
        });
        assert_rejected_all_engines("orphaned Thread ContextFramesKind", bad);
    }
    // Orphaned ContextFramesKind::Fiber(7)
    {
        let mut bad = base.clone();
        bad.context_frames.push(ContextFramesSnap {
            kind: ContextFramesKind::Fiber(7),
            frames: bad.context_frames[0].frames.clone(),
            setjmps: vec![],
            next_setjmp_token: 1,
            upcall_depths: vec![],
            pending_resume: false,
            entry_pending_safepoint: false,
            is_fiber: true,
        });
        assert_rejected_all_engines("orphaned Fiber ContextFramesKind", bad);
    }
    // Mismatched is_fiber flag on Root
    {
        let mut bad = base.clone();
        bad.context_frames[0].is_fiber = true;
        assert_rejected_all_engines("mismatched is_fiber on Root", bad);
    }
    // Excessive frame stack depth (> DEFAULT_MAX_CALL_DEPTH = 1024)
    {
        let mut bad = base.clone();
        let f0 = bad.context_frames[0].frames[0].clone();
        bad.context_frames[0].frames = vec![f0; 1030];
        assert_rejected_all_engines("excessive frame depth", bad);
    }
    // Bottom frame carrying FRAME_JIT_INVOKE
    {
        let mut bad = base.clone();
        bad.context_frames[0].frames[0].invoke_flags = 0x01;
        assert_rejected_all_engines("bottom frame FRAME_JIT_INVOKE", bad);
    }
    // Non-call caller frame beneath a callee frame
    {
        let mut bad = base.clone();
        bad.context_frames[0].frames.push(FrameSnap {
            unit_id: 0,
            func: 0,
            block: 0,
            inst: 0,
            invoke_flags: 0,
            values: vec![],
        });
        assert_rejected_all_engines("callee pushed on non-call caller op", bad);
    }

    // Drive deterministic regression seeds across every `mutate_frames` op (0..12), every seed
    // corpus (fiber, serve, guest-JIT), and all three targets (Bytecode, Cranelift, DebugSession).
    #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
    let clif_fn: Option<fn(&temen_ir::Module) -> temen_runtime::Engine> =
        Some(|m| temen_runtime::compile_cranelift(m).expect("compile clif seed"));
    #[cfg(not(all(feature = "cranelift", not(target_family = "wasm"))))]
    let clif_fn: Option<fn(&temen_ir::Module) -> temen_runtime::Engine> = None;

    for corpus_sel in 1u8..=3u8 {
        for target_flags in [0x48u8, 0x4Cu8, 0x68u8] {
            // 0x48 = Bytecode + mutate_frames, 0x4C = Cranelift + mutate_frames,
            // 0x68 = RuntimeDebugSession + mutate_frames
            let sel = corpus_sel | target_flags | 0x10;
            for op in 0u8..12u8 {
                for sub in 0u8..4u8 {
                    let seed = [sel, op, sub, op.wrapping_mul(3).wrapping_add(1)];
                    thaw_fuzz::fuzz_thaw_one(&seed, clif_fn);
                }
            }
        }
    }
}

/// `#3361`: `CoopPump::capture_artifact` captures a canonical `v61` `FrameSnap` artifact
/// non-destructively at a cooperative yield boundary, leaving the live pump runnable to
/// completion while a thawed `CoopPump::from_artifact` reproduces the exact same result.
#[test]
fn coop_pump_capture_artifact_is_nondestructive_and_roundtrips_via_from_artifact() {
    let (m, _digest) = parse(
        r#"
        memory 16
        func () -> (i64) {
        block 0 () {
          zero = i64.const 0
          one = i64.const 1
          limit = i64.const 200
          br 1(zero, zero, one, limit)
        }
        block 1 (i: i64, acc: i64, one: i64, limit: i64) {
          done = i64.ge_s i limit
          br_if done 3(acc) 2(i, acc, one, limit)
        }
        block 2 (i: i64, acc: i64, one: i64, limit: i64) {
          acc2 = i64.add acc i
          i2 = i64.add i one
          br 1(i2, acc2, one, limit)
        }
        block 3 (res: i64) {
          return res
        }
        }
        "#,
    );
    let eng = compile_bytecode(&m).expect("compile");

    let mut live = temen_runtime::CoopPump::new(eng.clone(), 0, &[], RunConfig::default())
        .expect("CoopPump::new");
    // Advance one slice so the pump pauses mid-loop at a cooperative yield boundary.
    match live.pump_for(40) {
        temen_runtime::PumpStep::Paused => {}
        _ => panic!("expected Paused after first slice"),
    }

    // Non-destructive capture: must produce valid v61 bytes while `live` keeps running.
    let art = live
        .capture_artifact()
        .expect("capture_artifact at yield boundary");
    let snap = decode_runtime_artifact(&art).expect("decode captured v61 artifact");
    assert!(
        !snap.context_frames.is_empty(),
        "captured artifact must carry live FrameSnap frames"
    );

    // Drive the original live pump to completion.
    let live_out = match live.pump() {
        temen_runtime::PumpStep::Done(out) => out,
        _ => panic!("expected live pump Done"),
    };
    assert_eq!(live_out.exit, ContextExit::Returned(vec![19900]));

    // Thaw a fresh CoopPump from the captured artifact and drive it to completion.
    let mut thawed = temen_runtime::CoopPump::from_artifact(
        eng,
        0,
        &[],
        &snap,
        RunConfig::default(),
        temen_runtime::TierUpConfig::default(),
    )
    .expect("CoopPump::from_artifact");
    let thawed_out = match thawed.pump() {
        temen_runtime::PumpStep::Done(out) => out,
        _ => panic!("expected thawed pump Done"),
    };
    assert_eq!(
        thawed_out.exit, live_out.exit,
        "thawed CoopPump must match live pump completion"
    );
}
