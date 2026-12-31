//! End-to-end tests for `Instantiator` ops 7/8/9 (`freeze_child`, `thaw_child`, `pause_child`)
//! and `REVOKE_EXTERNAL_REGIONS` (`#3548`) across `Engine::Bytecode` (Cooperative & Parallel)
//! and `Engine::Cranelift`.

use std::sync::atomic::{AtomicI64, Ordering};
use std::sync::{Arc, Mutex};

use temen_ir::{errno, instantiator_freeze_flags as ff, Module, SpawnRefusal};
use temen_kernel::{CapOutcome, ContextExit, ContextId, DomainId, GuestMem, Limits, Trap};
use temen_runtime::{
    artifact_digest, compile_bytecode, decode_runtime_artifact, decode_runtime_artifact_or_delta,
    materialize_artifact_chain, module_digest, run, CapHandler, Engine, GrantKind, InitialGrant,
    RunConfig, RunMode, RunOutput,
};

#[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
use temen_runtime::compile_cranelift;

const TEST_HOST_CAP: u32 = 1000;

fn parse_mod(src: &str) -> Module {
    let m = temen_text::parse_module(src).unwrap_or_else(|e| panic!("parse failed: {e:?}\n{src}"));
    temen_verify::verify_module(&m).unwrap_or_else(|e| panic!("verify failed: {e:?}\n{src}"));
    m
}

fn push_str(m: &mut Module, offset: u64, bytes: &[u8]) {
    m.data.push(temen_ir::Data {
        offset,
        readonly: false,
        bytes: bytes.to_vec(),
    });
}

fn compile_for(m: &Module, clif: bool) -> Engine {
    if clif {
        #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
        {
            compile_cranelift(m).expect("compile_cranelift")
        }
        #[cfg(not(all(feature = "cranelift", not(target_family = "wasm"))))]
        unreachable!()
    } else {
        compile_bytecode(m).expect("compile_bytecode")
    }
}

fn read_i64(out: &RunOutput, addr: u64) -> i64 {
    let mut b = [0u8; 8];
    out.memory
        .as_ref()
        .expect("guest memory")
        .read_bytes(addr, &mut b)
        .expect("read_i64");
    i64::from_le_bytes(b)
}

fn run_all_engines(
    parent: &Module,
    make_cfg: impl Fn(RunMode, bool) -> RunConfig,
    check: impl Fn(&str, &RunOutput),
) {
    let mut variants: Vec<(&str, RunMode, bool)> = vec![
        ("bytecode/coop", RunMode::Cooperative, false),
        ("bytecode/par", RunMode::Parallel, false),
    ];
    #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
    variants.push(("cranelift/par", RunMode::Parallel, true));

    for (label, mode, clif) in variants {
        let eng = compile_for(parent, clif);
        let cfg = make_cfg(mode, clif);
        let out = run(eng, 0, &[], cfg);
        check(label, &out);
    }
}

/// Minimal deterministic host coordinator for parent/child freeze-thaw tests.
///
/// Operations on `TEST_HOST_CAP` (`1000`):
/// - `op 0: set_signal(val) -> 0`
/// - `op 1: get_signal() -> i64`
/// - `op 2: set_gate(val) -> 0`
/// - `op 3: get_gate() -> i64`
/// - `op 4: sha256(ptr, len, out_ptr) -> 0`
/// - `op 5: record_artifact(slot, ptr, len) -> 0`
/// - `op 6: materialize(base_slot, delta_slot, out_ptr, out_cap) -> len | -errno`
/// - `op 7: bump_ticks() -> i64`
/// - `op 8: get_ticks() -> i64`
struct TestCoord {
    signal: AtomicI64,
    gate: AtomicI64,
    ticks: AtomicI64,
    artifacts: Mutex<Vec<Vec<u8>>>,
}

impl TestCoord {
    fn new() -> Arc<Self> {
        Arc::new(Self {
            signal: AtomicI64::new(0),
            gate: AtomicI64::new(0),
            ticks: AtomicI64::new(0),
            artifacts: Mutex::new(Vec::new()),
        })
    }

    fn stored_artifacts(&self) -> Vec<Vec<u8>> {
        self.artifacts.lock().unwrap().clone()
    }
}

impl CapHandler for TestCoord {
    fn call(
        &self,
        _domain: DomainId,
        _ctx: ContextId,
        _handle: i32,
        type_id: u32,
        op: u32,
        args: &[i64],
        mem: Option<&dyn GuestMem>,
    ) -> CapOutcome {
        if type_id != TEST_HOST_CAP {
            return CapOutcome::Trap(Trap::CapFault);
        }
        match op {
            0 => {
                self.signal.store(args[0], Ordering::Release);
                CapOutcome::Ready(vec![0])
            }
            1 => CapOutcome::Ready(vec![self.signal.load(Ordering::Acquire)]),
            2 => {
                self.gate.store(args[0], Ordering::Release);
                CapOutcome::Ready(vec![0])
            }
            3 => CapOutcome::Ready(vec![self.gate.load(Ordering::Acquire)]),
            4 => {
                let Some(mem) = mem else {
                    return CapOutcome::Trap(Trap::MemoryFault);
                };
                let ptr = args[0] as u64;
                let len = args[1] as usize;
                let out_ptr = args[2] as u64;
                let mut buf = vec![0u8; len];
                if mem.read_bytes(ptr, &mut buf).is_err() {
                    return CapOutcome::Trap(Trap::MemoryFault);
                }
                let dig = artifact_digest(&buf);
                if mem.write_bytes(out_ptr, &dig).is_err() {
                    return CapOutcome::Trap(Trap::MemoryFault);
                }
                CapOutcome::Ready(vec![0])
            }
            5 => {
                let Some(mem) = mem else {
                    return CapOutcome::Trap(Trap::MemoryFault);
                };
                let slot = args[0] as usize;
                let ptr = args[1] as u64;
                let len = args[2] as usize;
                let mut buf = vec![0u8; len];
                if mem.read_bytes(ptr, &mut buf).is_err() {
                    return CapOutcome::Trap(Trap::MemoryFault);
                }
                let mut guard = self.artifacts.lock().unwrap();
                if guard.len() <= slot {
                    guard.resize_with(slot + 1, Vec::new);
                }
                guard[slot] = buf;
                CapOutcome::Ready(vec![0])
            }
            6 => {
                let Some(mem) = mem else {
                    return CapOutcome::Trap(Trap::MemoryFault);
                };
                let base_slot = args[0] as usize;
                let delta_slot = args[1] as usize;
                let out_ptr = args[2] as u64;
                let out_cap = args[3] as usize;
                let (base, delta) = {
                    let guard = self.artifacts.lock().unwrap();
                    (guard[base_slot].clone(), guard[delta_slot].clone())
                };
                let chain: Vec<&[u8]> = vec![base.as_slice(), delta.as_slice()];
                let Ok(mat) = materialize_artifact_chain(&chain) else {
                    return CapOutcome::Ready(vec![errno::EINVAL]);
                };
                let encoded = temen_runtime::encode_runtime_artifact(&mat);
                if encoded.len() > out_cap {
                    return CapOutcome::Ready(vec![errno::ENOSPC]);
                }
                if mem.write_bytes(out_ptr, &encoded).is_err() {
                    return CapOutcome::Trap(Trap::MemoryFault);
                }
                CapOutcome::Ready(vec![encoded.len() as i64])
            }
            7 => {
                let prev = self.ticks.fetch_add(1, Ordering::AcqRel);
                CapOutcome::Ready(vec![prev + 1])
            }
            8 => CapOutcome::Ready(vec![self.ticks.load(Ordering::Acquire)]),
            _ => CapOutcome::Trap(Trap::CapFault),
        }
    }
}

/// Child module: waits until gate >= 1 while keeping a private counter at [16384] = 10;
/// signals 1 before waiting; once gate >= 1, adds 10 to [16384] (making 20) and returns it.
fn child_two_phase() -> Module {
    let mut m = parse_mod(
        r#"
memory 18
func () -> (i64) {
block 0 () {
  vh0 = i32.const 0
  vp = i64.const 28672
  vl = i64.const 5
  vcoord = call.cap 4294967295 2 (i64, i64) -> (i32) vh0 (vp, vl)
  vslot = i64.const 16384
  v10 = i64.const 10
  i64.store vslot v10
  v1 = i64.const 1
  vs = call.cap 1000 0 (i64) -> (i64) vcoord (v1)
  br 1 ()
}
block 1 () {
  vg = call.cap 1000 3 () -> (i64) vcoord ()
  v1b = i64.const 1
  vok = i64.ge_s vg v1b
  br_if vok 2 () 1 ()
}
block 2 () {
  vcur = i64.load vslot
  vadd = i64.const 10
  vfin = i64.add vcur vadd
  i64.store vslot vfin
  return vfin
}
}
"#,
    );
    push_str(&mut m, 28672, b"coord");
    m
}

/// 1. Without `FREEZE_AUTHORITY`, ops 7 (`freeze_child`), 8 (`thaw_child`), and 9 (`pause_child`)
///    all fail closed with `-EACCES`.
#[test]
fn ops_7_8_9_require_freeze_authority() {
    let child = child_two_phase();
    let mut parent = parse_mod(
        r#"
memory 18
func () -> (i64) {
block 0 () {
  vh0 = i32.const 0
  vp_i = i64.const 28672
  vl_i = i64.const 4
  vih = call.cap 4294967295 2 (i64, i64) -> (i32) vh0 (vp_i, vl_i)
  vp_c = i64.const 28688
  vl_c = i64.const 5
  vch = call.cap 4294967295 2 (i64, i64) -> (i32) vh0 (vp_c, vl_c)
  vp_b = i64.const 28704
  vl_b = i64.const 6
  vbh = call.cap 4294967295 2 (i64, i64) -> (i32) vh0 (vp_b, vl_b)
  vp_h = i64.const 28720
  vl_h = i64.const 5
  vcoord = call.cap 4294967295 2 (i64, i64) -> (i32) vh0 (vp_h, vl_h)

  ; Grant record at 17408: { name_off=28720, name_len=5, handle=vcoord, flags=0 }
  vg = i64.const 17408
  vgn = i32.const 28720
  vgl = i32.const 5
  vz32 = i32.const 0
  i32.store vg vgn offset=0
  i32.store vg vgl offset=4
  i32.store vg vcoord offset=8
  i32.store vg vz32 offset=12

  ; SpawnRec at 16384
  vrec = i64.const 16384
  vm1 = i32.const -1
  v1_32 = i32.const 1
  i32.store vrec vm1 offset=4
  i32.store vrec vch offset=8
  i32.store vrec vbh offset=12
  i64.store vrec vg offset=16
  i32.store vrec v1_32 offset=24
  i32.store vrec vm1 offset=48

  vcid = call.cap 6 0 (i64) -> (i32) vih (vrec)

  ; Attempt op 7 (freeze_child), op 8 (thaw_child), op 9 (pause_child) without FreezeAuthority.
  vflags = i64.const 1
  vz64 = i64.const 0
  vbuf = i64.const 65536
  vcap = i64.const 65536
  vr7 = call.cap 6 7 (i32, i64, i64, i32, i64, i64) -> (i64) vih (vcid, vflags, vz64, vm1, vbuf, vcap)
  vr8 = call.cap 6 8 (i64, i32, i64, i64) -> (i32) vih (vrec, vm1, vbuf, vcap)
  vr9 = call.cap 6 9 (i32, i32) -> (i32) vih (vcid, v1_32)

  ; Release child gate and join so run exits cleanly.
  v1_64 = i64.const 1
  v_ign = call.cap 1000 2 (i64) -> (i64) vcoord (v1_64)
  vst, vrv = call.cap 6 1 (i32) -> (i64, i64) vih (vcid)

  vo = i64.const 24576
  vr8_64 = i64.extend_i32_s vr8
  vr9_64 = i64.extend_i32_s vr9
  i64.store vo vr7 offset=0
  i64.store vo vr8_64 offset=8
  i64.store vo vr9_64 offset=16
  i64.store vo vrv offset=24
  return vrv
}
}
"#,
    );
    push_str(&mut parent, 28672, b"inst");
    push_str(&mut parent, 28688, b"child");
    push_str(&mut parent, 28704, b"budget");
    push_str(&mut parent, 28720, b"coord");

    run_all_engines(
        &parent,
        |mode, clif| {
            let coord = TestCoord::new();
            RunConfig {
                mode,
                caps: coord,
                initial_grants: vec![
                    InitialGrant {
                        name: "inst".into(),
                        kind: GrantKind::Instantiator,
                    },
                    InitialGrant {
                        name: "child".into(),
                        kind: GrantKind::Module(compile_for(&child, clif)),
                    },
                    InitialGrant {
                        name: "budget".into(),
                        kind: GrantKind::OwnBudget,
                    },
                    InitialGrant {
                        name: "coord".into(),
                        kind: GrantKind::Host {
                            type_id: TEST_HOST_CAP,
                            inner_handle: 0,
                        },
                    },
                ],
                ..RunConfig::default()
            }
        },
        |label, out| {
            assert_eq!(out.exit, ContextExit::Returned(vec![20]), "{label}");
            assert_eq!(
                read_i64(out, 24576),
                errno::EACCES,
                "{label}: op 7 denied without FreezeAuthority"
            );
            assert_eq!(
                read_i64(out, 24584),
                errno::EACCES,
                "{label}: op 8 denied without FreezeAuthority"
            );
            assert_eq!(
                read_i64(out, 24592),
                errno::EACCES,
                "{label}: op 9 denied without FreezeAuthority"
            );
        },
    );
}

/// 2. `freeze_child(STOP)` captures a mid-execution child, `-ENOSPC` retries return exact cached
///    artifact bytes, `thaw_child` resumes the child from its exact frozen frame + memory, and
///    refuses wrong module digest (`-ENOEXEC`) and over-budget thaws (`SpawnRefusal::Budget`).
#[test]
fn freeze_child_stop_enospc_retry_and_thaw_child_roundtrip() {
    let child = child_two_phase();
    let other_child = parse_mod(
        r#"
memory 18
func () -> (i64) {
block 0 () {
  v = i64.const 99
  return v
}
}
"#,
    );
    let child_digest = module_digest(&child);

    let mut parent = parse_mod(
        r#"
memory 20
func () -> (i64) {
block 0 () {
  vh0 = i32.const 0
  vp_i = i64.const 28672
  vl_i = i64.const 4
  vih = call.cap 4294967295 2 (i64, i64) -> (i32) vh0 (vp_i, vl_i)
  vp_c = i64.const 28688
  vl_c = i64.const 5
  vch = call.cap 4294967295 2 (i64, i64) -> (i32) vh0 (vp_c, vl_c)
  vp_o = i64.const 28704
  vl_o = i64.const 5
  voh = call.cap 4294967295 2 (i64, i64) -> (i32) vh0 (vp_o, vl_o)
  vp_b = i64.const 28720
  vl_b = i64.const 6
  vbh = call.cap 4294967295 2 (i64, i64) -> (i32) vh0 (vp_b, vl_b)
  vp_t = i64.const 28736
  vl_t = i64.const 4
  vth = call.cap 4294967295 2 (i64, i64) -> (i32) vh0 (vp_t, vl_t)
  vp_h = i64.const 28752
  vl_h = i64.const 5
  vcoord = call.cap 4294967295 2 (i64, i64) -> (i32) vh0 (vp_h, vl_h)

  vg = i64.const 17408
  vgn = i32.const 28752
  vgl = i32.const 5
  vz32 = i32.const 0
  i32.store vg vgn offset=0
  i32.store vg vgl offset=4
  i32.store vg vcoord offset=8
  i32.store vg vz32 offset=12

  vrec = i64.const 16384
  vm1 = i32.const -1
  v1_32 = i32.const 1
  i32.store vrec vm1 offset=4
  i32.store vrec vch offset=8
  i32.store vrec vbh offset=12
  i64.store vrec vg offset=16
  i32.store vrec v1_32 offset=24
  i32.store vrec vm1 offset=48

  vcid = call.cap 6 0 (i64) -> (i32) vih (vrec)
  br 1 ()
}
block 1 () {
  ; Wait until child reaches phase 1 (signal == 1).
  vsig = call.cap 1000 1 () -> (i64) vcoord ()
  v1_64 = i64.const 1
  vrdy = i64.ge_s vsig v1_64
  br_if vrdy 2 () 1 ()
}
block 2 () {
  ; First try STOP with tiny out_cap=16 -> must return -ENOSPC and keep child cached.
  vstop = i64.const 1
  vz64 = i64.const 0
  vbuf = i64.const 131072
  vtiny = i64.const 16
  vsmall = call.cap 6 7 (i32, i64, i64, i32, i64, i64) -> (i64) vih (vcid, vstop, vz64, vm1, vbuf, vtiny)

  ; Retry STOP with full buffer (512 KiB) -> succeeds and terminates child.
  vcap = i64.const 524288
  vlen = call.cap 6 7 (i32, i64, i64, i32, i64, i64) -> (i64) vih (vcid, vstop, vz64, vm1, vbuf, vcap)
  v_rec0 = call.cap 1000 5 (i64, i64, i64) -> (i64) vcoord (vz64, vbuf, vlen)

  ; Thaw with wrong module handle -> must fail closed with SpawnRefusal::Module (-ENOEXEC).
  i32.store vrec voh offset=8
  vbad_mod = call.cap 6 8 (i64, i32, i64, i64) -> (i32) vih (vrec, vm1, vbuf, vlen)

  ; Thaw with tiny memory budget -> must fail closed with SpawnRefusal::Budget.
  i32.store vrec vch offset=8
  i32.store vrec vth offset=12
  vbad_bud = call.cap 6 8 (i64, i32, i64, i64) -> (i32) vih (vrec, vm1, vbuf, vlen)

  ; Restore valid budget & thaw child.
  i32.store vrec vbh offset=12
  vthaw = call.cap 6 8 (i64, i32, i64, i64) -> (i32) vih (vrec, vm1, vbuf, vlen)

  vo = i64.const 24576
  vbad_mod64 = i64.extend_i32_s vbad_mod
  vbad_bud64 = i64.extend_i32_s vbad_bud
  vthaw64 = i64.extend_i32_s vthaw
  i64.store vo vsmall offset=0
  i64.store vo vlen offset=8
  i64.store vo vbad_mod64 offset=16
  i64.store vo vbad_bud64 offset=24
  i64.store vo vthaw64 offset=32

  ; Release gate=1 so thawed child resumes from block 1 -> block 2 and returns 20.
  v1b = i64.const 1
  v_g = call.cap 1000 2 (i64) -> (i64) vcoord (v1b)
  vst, vrv = call.cap 6 1 (i32) -> (i64, i64) vih (vthaw)

  i64.store vo vst offset=40
  i64.store vo vrv offset=48
  return vrv
}
}
"#,
    );
    push_str(&mut parent, 28672, b"inst");
    push_str(&mut parent, 28688, b"child");
    push_str(&mut parent, 28704, b"other");
    push_str(&mut parent, 28720, b"budget");
    push_str(&mut parent, 28736, b"tiny");
    push_str(&mut parent, 28752, b"coord");

    let coords: Mutex<Vec<(String, Arc<TestCoord>)>> = Mutex::new(Vec::new());
    run_all_engines(
        &parent,
        |mode, clif| {
            let coord = TestCoord::new();
            coords
                .lock()
                .unwrap()
                .push((format!("{mode:?}/{clif}"), Arc::clone(&coord)));
            RunConfig {
                mode,
                caps: coord,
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
                        name: "child".into(),
                        kind: GrantKind::Module(compile_for(&child, clif)),
                    },
                    InitialGrant {
                        name: "other".into(),
                        kind: GrantKind::Module(compile_for(&other_child, clif)),
                    },
                    InitialGrant {
                        name: "budget".into(),
                        kind: GrantKind::OwnBudget,
                    },
                    InitialGrant {
                        name: "tiny".into(),
                        kind: GrantKind::BudgetLimits(Limits {
                            mem: 4096, // far smaller than child's 256 KiB window
                            fuel: u64::MAX,
                            tasks: 8,
                            lanes: u32::MAX,
                        }),
                    },
                    InitialGrant {
                        name: "coord".into(),
                        kind: GrantKind::Host {
                            type_id: TEST_HOST_CAP,
                            inner_handle: 0,
                        },
                    },
                ],
                ..RunConfig::default()
            }
        },
        |label, out| {
            assert_eq!(
                out.exit,
                ContextExit::Returned(vec![20]),
                "{label}: vsmall={} vlen={} vbad_mod={} vbad_bud={} vthaw={} notes={:?}",
                read_i64(out, 24576),
                read_i64(out, 24584),
                read_i64(out, 24592),
                read_i64(out, 24600),
                read_i64(out, 24608),
                out.notes,
            );
            assert_eq!(
                read_i64(out, 24576),
                errno::ENOSPC,
                "{label}: tiny buffer must return -ENOSPC"
            );
            assert!(
                read_i64(out, 24584) > 0,
                "{label}: retry freeze_child must succeed"
            );
            assert_eq!(
                read_i64(out, 24592),
                SpawnRefusal::Module.errno(),
                "{label}: wrong module digest must fail closed"
            );
            assert_eq!(
                read_i64(out, 24600),
                SpawnRefusal::Room.errno(),
                "{label}: over-budget thaw must fail closed"
            );
            assert!(
                read_i64(out, 24608) >= 0,
                "{label}: valid thaw_child handle"
            );
            assert_eq!(read_i64(out, 24616), 0, "{label}: thawed child join status");
            assert_eq!(read_i64(out, 24624), 20, "{label}: thawed child return val");
        },
    );

    for (tag, coord) in coords.into_inner().unwrap() {
        let arts = coord.stored_artifacts();
        assert_eq!(arts.len(), 1, "{tag}: expected 1 captured artifact");
        let decoded = decode_runtime_artifact(&arts[0]).expect("decode canonical v66 artifact");
        assert_eq!(decoded.module_digest, child_digest, "{tag}: digest match");
        assert!(decoded.delta_base.is_none(), "{tag}: full snapshot");
    }
}

/// 3. `LIVE_CHECKPOINT` + `DELTA` chain + live timeline fork:
///    Child steps through 3 phases (100 -> 200 -> 300). Parent takes a live full checkpoint at
///    phase 1 (child keeps running!), tests wrong delta digest (`-ENOENT`), takes a live `DELTA`
///    checkpoint at phase 2, lets the live child finish with `300`, and ALSO materializes
///    `base + delta` and calls `thaw_child` to fork a second child that ALSO finishes with `300`!
#[test]
fn live_checkpoint_delta_chain_and_fork() {
    let mut child = parse_mod(
        r#"
memory 18
func () -> (i64) {
block 0 () {
  vh0 = i32.const 0
  vp = i64.const 28672
  vl = i64.const 5
  vcoord = call.cap 4294967295 2 (i64, i64) -> (i32) vh0 (vp, vl)
  vslot = i64.const 16384
  v100 = i64.const 100
  i64.store vslot v100
  v1 = i64.const 1
  v_s1 = call.cap 1000 0 (i64) -> (i64) vcoord (v1)
  br 1 ()
}
block 1 () {
  vg = call.cap 1000 3 () -> (i64) vcoord ()
  v1b = i64.const 1
  vok = i64.ge_s vg v1b
  br_if vok 2 () 1 ()
}
block 2 () {
  vcur = i64.load vslot
  vadd = i64.const 100
  v200 = i64.add vcur vadd
  i64.store vslot v200
  v2 = i64.const 2
  v_s2 = call.cap 1000 0 (i64) -> (i64) vcoord (v2)
  br 3 ()
}
block 3 () {
  vg2 = call.cap 1000 3 () -> (i64) vcoord ()
  v2b = i64.const 2
  vok2 = i64.ge_s vg2 v2b
  br_if vok2 4 () 3 ()
}
block 4 () {
  vcur2 = i64.load vslot
  vadd2 = i64.const 100
  v300 = i64.add vcur2 vadd2
  i64.store vslot v300
  return v300
}
}
"#,
    );
    push_str(&mut child, 28672, b"coord");

    let mut parent = parse_mod(
        r#"
memory 21
func () -> (i64) {
block 0 () {
  vh0 = i32.const 0
  vp_i = i64.const 28672
  vl_i = i64.const 4
  vih = call.cap 4294967295 2 (i64, i64) -> (i32) vh0 (vp_i, vl_i)
  vp_c = i64.const 28688
  vl_c = i64.const 5
  vch = call.cap 4294967295 2 (i64, i64) -> (i32) vh0 (vp_c, vl_c)
  vp_b = i64.const 28704
  vl_b = i64.const 6
  vbh = call.cap 4294967295 2 (i64, i64) -> (i32) vh0 (vp_b, vl_b)
  vp_h = i64.const 28720
  vl_h = i64.const 5
  vcoord = call.cap 4294967295 2 (i64, i64) -> (i32) vh0 (vp_h, vl_h)

  vg = i64.const 17408
  vgn = i32.const 28720
  vgl = i32.const 5
  vz32 = i32.const 0
  i32.store vg vgn offset=0
  i32.store vg vgl offset=4
  i32.store vg vcoord offset=8
  i32.store vg vz32 offset=12

  vrec = i64.const 16384
  vm1 = i32.const -1
  v1_32 = i32.const 1
  i32.store vrec vm1 offset=4
  i32.store vrec vch offset=8
  i32.store vrec vbh offset=12
  i64.store vrec vg offset=16
  i32.store vrec v1_32 offset=24
  i32.store vrec vm1 offset=48

  vcid = call.cap 6 0 (i64) -> (i32) vih (vrec)
  vz64 = i64.const 0
  vcap = i64.const 524288
  vdig = i64.const 20480
  vo = i64.const 24576
  br 1 ()
}
block 1 () {
  vsig = call.cap 1000 1 () -> (i64) vcoord ()
  v1_64 = i64.const 1
  vrdy = i64.ge_s vsig v1_64
  br_if vrdy 2 () 1 ()
}
block 2 () {
  ; Live full checkpoint at phase 1 (flags = 0 -> LIVE_CHECKPOINT).
  vbuf0 = i64.const 131072
  vlen0 = call.cap 6 7 (i32, i64, i64, i32, i64, i64) -> (i64) vih (vcid, vz64, vz64, vm1, vbuf0, vcap)
  i64.store vo vlen0 offset=0
  v_s0 = call.cap 1000 5 (i64, i64, i64) -> (i64) vcoord (vz64, vbuf0, vlen0)

  ; Compute SHA-256 of art0 into [20480..20512].
  v_h0 = call.cap 1000 4 (i64, i64, i64) -> (i64) vcoord (vbuf0, vlen0, vdig)

  ; Advance child to phase 2 (gate = 1).
  v1g = i64.const 1
  v_g1 = call.cap 1000 2 (i64) -> (i64) vcoord (v1g)
  br 3 ()
}
block 3 () {
  vsig2 = call.cap 1000 1 () -> (i64) vcoord ()
  v2_64 = i64.const 2
  vrdy2 = i64.ge_s vsig2 v2_64
  br_if vrdy2 4 () 3 ()
}
block 4 () {
  ; Wrong base digest at [20544] (all zeros) + DELTA flag -> must return -ENOENT and keep child alive.
  vbad_dig = i64.const 20544
  vdelta_f = i64.const 2
  vbuf1 = i64.const 655360
  vbad_d = call.cap 6 7 (i32, i64, i64, i32, i64, i64) -> (i64) vih (vcid, vdelta_f, vbad_dig, vm1, vbuf1, vcap)

  ; Valid DELTA live checkpoint against vdig -> smaller than full keyframe, child stays live!
  vlen1 = call.cap 6 7 (i32, i64, i64, i32, i64, i64) -> (i64) vih (vcid, vdelta_f, vdig, vm1, vbuf1, vcap)
  v1_slot = i64.const 1
  v_s1 = call.cap 1000 5 (i64, i64, i64) -> (i64) vcoord (v1_slot, vbuf1, vlen1)

  ; Let original live child finish (gate = 2) and join it -> must return 300!
  v2g = i64.const 2
  v_g2 = call.cap 1000 2 (i64) -> (i64) vcoord (v2g)
  vst_live, vrv_live = call.cap 6 1 (i32) -> (i64, i64) vih (vcid)

  ; Materialize (art0 + delta1) into [1179648..+524288] and thaw a forked child!
  vmat_buf = i64.const 1179648
  vmat_len = call.cap 1000 6 (i64, i64, i64, i64) -> (i64) vcoord (vz64, v1_slot, vmat_buf, vcap)
  vfork = call.cap 6 8 (i64, i32, i64, i64) -> (i32) vih (vrec, vm1, vmat_buf, vmat_len)
  vst_fork, vrv_fork = call.cap 6 1 (i32) -> (i64, i64) vih (vfork)

  i64.store vo vbad_d offset=8
  i64.store vo vlen1 offset=16
  i64.store vo vrv_live offset=24
  i64.store vo vrv_fork offset=32
  vsum = i64.add vrv_live vrv_fork
  return vsum
}
}
"#,
    );
    push_str(&mut parent, 28672, b"inst");
    push_str(&mut parent, 28688, b"child");
    push_str(&mut parent, 28704, b"budget");
    push_str(&mut parent, 28720, b"coord");

    let coords: Mutex<Vec<(String, Arc<TestCoord>)>> = Mutex::new(Vec::new());
    run_all_engines(
        &parent,
        |mode, clif| {
            let coord = TestCoord::new();
            coords
                .lock()
                .unwrap()
                .push((format!("{mode:?}/{clif}"), Arc::clone(&coord)));
            RunConfig {
                mode,
                caps: coord,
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
                        name: "child".into(),
                        kind: GrantKind::Module(compile_for(&child, clif)),
                    },
                    InitialGrant {
                        name: "budget".into(),
                        kind: GrantKind::OwnBudget,
                    },
                    InitialGrant {
                        name: "coord".into(),
                        kind: GrantKind::Host {
                            type_id: TEST_HOST_CAP,
                            inner_handle: 0,
                        },
                    },
                ],
                ..RunConfig::default()
            }
        },
        |label, out| {
            assert_eq!(out.exit, ContextExit::Returned(vec![600]), "{label}");
            let len0 = read_i64(out, 24576);
            let bad_d = read_i64(out, 24584);
            let len1 = read_i64(out, 24592);
            let rv_live = read_i64(out, 24600);
            let rv_fork = read_i64(out, 24608);
            assert!(len0 > 0, "{label}: art0 len");
            assert_eq!(bad_d, errno::ENOENT, "{label}: bad delta base -> -ENOENT");
            assert!(len1 > 0, "{label}: delta1 len");
            assert_eq!(rv_live, 300, "{label}: original live child completed");
            assert_eq!(rv_fork, 300, "{label}: forked child completed");
        },
    );

    for (tag, coord) in coords.into_inner().unwrap() {
        let arts = coord.stored_artifacts();
        assert_eq!(arts.len(), 2, "{tag}: expected base + delta");
        let full = decode_runtime_artifact(&arts[0]).expect("decode base");
        assert!(full.delta_base.is_none());
        let delta = decode_runtime_artifact_or_delta(&arts[1]).expect("decode delta");
        let db = delta.delta_base.expect("delta must carry TAG_DELTA_BASE");
        assert_eq!(db.parent_digest, artifact_digest(&arts[0]));
        assert_eq!(db.chain_depth, 1);
    }
}

/// 4. `REVOKE_EXTERNAL_REGIONS`:
///    Child holds a parent-owned `SharedRegion` ("fb") mapped at 65536.
///    - Freezing WITHOUT `REVOKE_EXTERNAL_REGIONS` fails closed with `-EACCES`.
///    - Freezing WITH `STOP | REVOKE_EXTERNAL_REGIONS` succeeds.
///    - On `thaw_child`, the old `"fb"` handle is spent (`-EBADF` on `SharedRegion.len` / `map`)
///      and the mapped VA range is `Unmapped` (no silent live VA re-aliasing).
#[test]
fn revoke_external_regions_spends_handle_and_unmaps_va() {
    let mut child = parse_mod(
        r#"
memory 18
func () -> (i64) {
block 0 () {
  vh0 = i32.const 0
  vp_h = i64.const 28672
  vl_h = i64.const 5
  vcoord = call.cap 4294967295 2 (i64, i64) -> (i32) vh0 (vp_h, vl_h)
  vp_r = i64.const 28688
  vl_r = i64.const 2
  vfb = call.cap 4294967295 2 (i64, i64) -> (i32) vh0 (vp_r, vl_r)

  ; Map external SharedRegion at 65536 and write marker 0x1234.
  v64k = i64.const 65536
  vz = i64.const 0
  vrw = i32.const 3
  vmap = call.cap 4 0 (i64, i64, i64, i32) -> (i64) vfb (v64k, vz, v64k, vrw)
  vm = i64.const 4660
  i64.store v64k vm

  ; Signal parent we mapped and wrote to external region, then wait on gate >= 1.
  v1 = i64.const 1
  v_s = call.cap 1000 0 (i64) -> (i64) vcoord (v1)
  br 1 ()
}
block 1 () {
  vg = call.cap 1000 3 () -> (i64) vcoord ()
  v1b = i64.const 1
  vok = i64.ge_s vg v1b
  br_if vok 2 () 1 ()
}
block 2 () {
  ; After thaw with REVOKE_EXTERNAL_REGIONS, calling map on the old handle must return -EBADF!
  v_retry = call.cap 4 0 (i64, i64, i64, i32) -> (i64) vfb (v64k, vz, v64k, vrw)
  return v_retry
}
}
"#,
    );
    push_str(&mut child, 28672, b"coord");
    push_str(&mut child, 28688, b"fb");

    let stop_and_revoke = ff::STOP | ff::REVOKE_EXTERNAL_REGIONS;
    let mut parent = parse_mod(&format!(
        r#"
memory 20
func () -> (i64) {{
block 0 () {{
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
  vp_h = i64.const 28736
  vl_h = i64.const 5
  vcoord = call.cap 4294967295 2 (i64, i64) -> (i32) vh0 (vp_h, vl_h)

  ; Mint a parent-owned 64 KiB SharedRegion (kept alive in parent -> external to child cut).
  v64k = i64.const 65536
  vreg = call.cap 3 4 (i64) -> (i32) vmh (v64k)

  ; Grant list at 17408: [0] = "coord" -> vcoord, [1] = "fb" -> vreg
  vg = i64.const 17408
  vgn0 = i32.const 28736
  vgl0 = i32.const 5
  vz32 = i32.const 0
  i32.store vg vgn0 offset=0
  i32.store vg vgl0 offset=4
  i32.store vg vcoord offset=8
  i32.store vg vz32 offset=12

  vgn1 = i32.const 28752
  vgl1 = i32.const 2
  i32.store vg vgn1 offset=16
  i32.store vg vgl1 offset=20
  i32.store vg vreg offset=24
  i32.store vg vz32 offset=28

  ; SpawnRec at 16384 (2 grants for spawn)
  vrec = i64.const 16384
  vm1 = i32.const -1
  v2_32 = i32.const 2
  i32.store vrec vm1 offset=4
  i32.store vrec vch offset=8
  i32.store vrec vbh offset=12
  i64.store vrec vg offset=16
  i32.store vrec v2_32 offset=24
  i32.store vrec vm1 offset=48

  vcid = call.cap 6 0 (i64) -> (i32) vih (vrec)
  br 1 ()
}}
block 1 () {{
  vsig = call.cap 1000 1 () -> (i64) vcoord ()
  v1_64 = i64.const 1
  vrdy = i64.ge_s vsig v1_64
  br_if vrdy 2 () 1 ()
}}
block 2 () {{
  ; Freeze WITHOUT REVOKE_EXTERNAL_REGIONS -> must fail closed with -EACCES, child stays alive!
  vstop = i64.const 1
  vz64 = i64.const 0
  vbuf = i64.const 131072
  vcap = i64.const 524288
  vrefused = call.cap 6 7 (i32, i64, i64, i32, i64, i64) -> (i64) vih (vcid, vstop, vz64, vm1, vbuf, vcap)

  ; Freeze WITH STOP | REVOKE_EXTERNAL_REGIONS -> succeeds!
  vrev = i64.const {stop_and_revoke}
  vlen = call.cap 6 7 (i32, i64, i64, i32, i64, i64) -> (i64) vih (vcid, vrev, vz64, vm1, vbuf, vcap)
  v_rec0 = call.cap 1000 5 (i64, i64, i64) -> (i64) vcoord (vz64, vbuf, vlen)

  ; Thaw child with only "coord" grant (grants_n = 1).
  v1_32 = i32.const 1
  i32.store vrec v1_32 offset=24
  vthaw = call.cap 6 8 (i64, i32, i64, i64) -> (i32) vih (vrec, vm1, vbuf, vlen)

  v1g = i64.const 1
  v_g = call.cap 1000 2 (i64) -> (i64) vcoord (v1g)
  vst, vrv = call.cap 6 1 (i32) -> (i64, i64) vih (vthaw)

  vo = i64.const 24576
  i64.store vo vrefused offset=0
  i64.store vo vlen offset=8
  i64.store vo vrv offset=16
  return vrv
}}
}}
"#
    ));
    push_str(&mut parent, 28672, b"memory");
    push_str(&mut parent, 28688, b"inst");
    push_str(&mut parent, 28704, b"child");
    push_str(&mut parent, 28720, b"budget");
    push_str(&mut parent, 28736, b"coord");
    push_str(&mut parent, 28752, b"fb");

    let coords: Mutex<Vec<(String, Arc<TestCoord>)>> = Mutex::new(Vec::new());
    run_all_engines(
        &parent,
        |mode, clif| {
            let coord = TestCoord::new();
            coords
                .lock()
                .unwrap()
                .push((format!("{mode:?}/{clif}"), Arc::clone(&coord)));
            RunConfig {
                mode,
                caps: coord,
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
                        name: "freeze".into(),
                        kind: GrantKind::FreezeAuthority,
                    },
                    InitialGrant {
                        name: "child".into(),
                        kind: GrantKind::Module(compile_for(&child, clif)),
                    },
                    InitialGrant {
                        name: "budget".into(),
                        kind: GrantKind::OwnBudget,
                    },
                    InitialGrant {
                        name: "coord".into(),
                        kind: GrantKind::Host {
                            type_id: TEST_HOST_CAP,
                            inner_handle: 0,
                        },
                    },
                ],
                ..RunConfig::default()
            }
        },
        |label, out| {
            assert_eq!(
                out.exit,
                ContextExit::Returned(vec![errno::EBADF]),
                "{label}: thawed child must observe -EBADF on revoked external SharedRegion handle"
            );
            assert_eq!(
                read_i64(out, 24576),
                errno::EACCES,
                "{label}: freeze without REVOKE_EXTERNAL_REGIONS must fail closed"
            );
            assert!(
                read_i64(out, 24584) > 0,
                "{label}: freeze with REVOKE_EXTERNAL_REGIONS must succeed"
            );
            assert_eq!(
                read_i64(out, 24592),
                errno::EBADF,
                "{label}: old SharedRegion handle is spent after thaw"
            );
        },
    );

    // Inspect captured artifacts directly: no regions captured, and VA page 16 (65536 / 4096) is Unmapped!
    for (tag, coord) in coords.into_inner().unwrap() {
        let arts = coord.stored_artifacts();
        assert_eq!(arts.len(), 1, "{tag}");
        let art = decode_runtime_artifact(&arts[0]).expect("decode revoked artifact");
        assert!(
            art.regions.is_empty(),
            "{tag}: revoked external SharedRegion must not be embedded in artifact"
        );
        let pg16 = art.pages.iter().find(|p| p.page_idx == 16);
        assert!(
            matches!(
                pg16.map(|p| &p.state),
                Some(temen_snapshot::runtime::PageSnapState::Unmapped)
            ),
            "{tag}: revoked external SharedRegion VA page 16 must be Unmapped (got {pg16:?})"
        );
    }
}

/// 5. `pause_child(child_h, 1)` pauses a running child (allowing a `LIVE_CHECKPOINT` while paused
///    without unpausing it), and `pause_child(child_h, 0)` resumes it to completion.
#[test]
fn pause_child_pauses_checkpoints_and_resumes() {
    let mut child = parse_mod(
        r#"
memory 18
func () -> (i64) {
block 0 () {
  vh0 = i32.const 0
  vp = i64.const 28672
  vl = i64.const 5
  vcoord = call.cap 4294967295 2 (i64, i64) -> (i32) vh0 (vp, vl)
  br 1 ()
}
block 1 () {
  vt = call.cap 1000 7 () -> (i64) vcoord ()
  vg = call.cap 1000 3 () -> (i64) vcoord ()
  v1 = i64.const 1
  vdone = i64.ge_s vg v1
  br_if vdone 2 () 1 ()
}
block 2 () {
  vt2 = call.cap 1000 8 () -> (i64) vcoord ()
  return vt2
}
}
"#,
    );
    push_str(&mut child, 28672, b"coord");

    let mut parent = parse_mod(
        r#"
memory 20
func () -> (i64) {
block 0 () {
  vh0 = i32.const 0
  vp_i = i64.const 28672
  vl_i = i64.const 4
  vih = call.cap 4294967295 2 (i64, i64) -> (i32) vh0 (vp_i, vl_i)
  vp_c = i64.const 28688
  vl_c = i64.const 5
  vch = call.cap 4294967295 2 (i64, i64) -> (i32) vh0 (vp_c, vl_c)
  vp_b = i64.const 28704
  vl_b = i64.const 6
  vbh = call.cap 4294967295 2 (i64, i64) -> (i32) vh0 (vp_b, vl_b)
  vp_h = i64.const 28720
  vl_h = i64.const 5
  vcoord = call.cap 4294967295 2 (i64, i64) -> (i32) vh0 (vp_h, vl_h)

  vg = i64.const 17408
  vgn = i32.const 28720
  vgl = i32.const 5
  vz32 = i32.const 0
  i32.store vg vgn offset=0
  i32.store vg vgl offset=4
  i32.store vg vcoord offset=8
  i32.store vg vz32 offset=12

  vrec = i64.const 16384
  vm1 = i32.const -1
  v1_32 = i32.const 1
  i32.store vrec vm1 offset=4
  i32.store vrec vch offset=8
  i32.store vrec vbh offset=12
  i64.store vrec vg offset=16
  i32.store vrec v1_32 offset=24
  i32.store vrec vm1 offset=48

  vcid = call.cap 6 0 (i64) -> (i32) vih (vrec)
  br 1 ()
}
block 1 () {
  ; Wait until child has ticked at least once.
  vt = call.cap 1000 8 () -> (i64) vcoord ()
  v1_64 = i64.const 1
  vrdy = i64.ge_s vt v1_64
  br_if vrdy 2 () 1 ()
}
block 2 () {
  ; Pause child.
  vp1 = call.cap 6 9 (i32, i32) -> (i32) vih (vcid, v1_32)

  ; Take a LIVE_CHECKPOINT while paused (must succeed AND leave child paused).
  vz64 = i64.const 0
  vbuf = i64.const 131072
  vcap = i64.const 524288
  vlen = call.cap 6 7 (i32, i64, i64, i32, i64, i64) -> (i64) vih (vcid, vz64, vz64, vm1, vbuf, vcap)

  ; Unpause child, release gate=1, and join!
  vp0 = call.cap 6 9 (i32, i32) -> (i32) vih (vcid, vz32)
  v1g = i64.const 1
  v_g = call.cap 1000 2 (i64) -> (i64) vcoord (v1g)
  vst, vrv = call.cap 6 1 (i32) -> (i64, i64) vih (vcid)

  vo = i64.const 24576
  vp1_64 = i64.extend_i32_s vp1
  vp0_64 = i64.extend_i32_s vp0
  i64.store vo vp1_64 offset=0
  i64.store vo vlen offset=8
  i64.store vo vp0_64 offset=16
  i64.store vo vst offset=24
  return vrv
}
}
"#,
    );
    push_str(&mut parent, 28672, b"inst");
    push_str(&mut parent, 28688, b"child");
    push_str(&mut parent, 28704, b"budget");
    push_str(&mut parent, 28720, b"coord");

    run_all_engines(
        &parent,
        |mode, clif| RunConfig {
            mode,
            caps: TestCoord::new(),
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
                    name: "child".into(),
                    kind: GrantKind::Module(compile_for(&child, clif)),
                },
                InitialGrant {
                    name: "budget".into(),
                    kind: GrantKind::OwnBudget,
                },
                InitialGrant {
                    name: "coord".into(),
                    kind: GrantKind::Host {
                        type_id: TEST_HOST_CAP,
                        inner_handle: 0,
                    },
                },
            ],
            ..RunConfig::default()
        },
        |label, out| {
            assert_eq!(read_i64(out, 24576), 0, "{label}: pause_child(1) == 0");
            assert!(
                read_i64(out, 24584) > 0,
                "{label}: live checkpoint while paused succeeded"
            );
            assert_eq!(read_i64(out, 24592), 0, "{label}: pause_child(0) == 0");
            assert_eq!(read_i64(out, 24600), 0, "{label}: join status == 0");
            match &out.exit {
                ContextExit::Returned(v) if v.len() == 1 && v[0] >= 1 => {}
                other => panic!("{label}: unexpected exit {other:?}"),
            }
        },
    );
}

/// 6. `freeze_child` writing into a `SharedRegion` (`out_region_h >= 0`), `thaw_child` reading
///    from that `SharedRegion` (`artifact_region_h >= 0`), and verifying that accessing a revoked
///    external `SharedRegion`'s old VA page after thaw traps `Trap::MemoryFault` (zero silent VA
///    re-aliasing).
#[test]
fn shared_region_io_and_revoked_va_traps_memory_fault() {
    let mut child = parse_mod(
        r#"
memory 18
func () -> (i64) {
block 0 () {
  vh0 = i32.const 0
  vp_h = i64.const 28672
  vl_h = i64.const 5
  vcoord = call.cap 4294967295 2 (i64, i64) -> (i32) vh0 (vp_h, vl_h)
  vp_r = i64.const 28688
  vl_r = i64.const 2
  vfb = call.cap 4294967295 2 (i64, i64) -> (i32) vh0 (vp_r, vl_r)

  v64k = i64.const 65536
  vz = i64.const 0
  vrw = i32.const 3
  vmap = call.cap 4 0 (i64, i64, i64, i32) -> (i64) vfb (v64k, vz, v64k, vrw)
  vm = i64.const 9876
  i64.store v64k vm
  v1 = i64.const 1
  v_s = call.cap 1000 0 (i64) -> (i64) vcoord (v1)
  br 1 ()
}
block 1 () {
  vg = call.cap 1000 3 () -> (i64) vcoord ()
  v1b = i64.const 1
  vok = i64.ge_s vg v1b
  br_if vok 2 () 1 ()
}
block 2 () {
  ; Accessing old VA 65536 after thaw with REVOKE_EXTERNAL_REGIONS must trap MemoryFault!
  vbad = i64.load v64k
  return vbad
}
}
"#,
    );
    push_str(&mut child, 28672, b"coord");
    push_str(&mut child, 28688, b"fb");

    let stop_and_revoke = ff::STOP | ff::REVOKE_EXTERNAL_REGIONS;
    let mut parent = parse_mod(&format!(
        r#"
memory 19
func () -> (i64) {{
block 0 () {{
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
  vp_h = i64.const 28736
  vl_h = i64.const 5
  vcoord = call.cap 4294967295 2 (i64, i64) -> (i32) vh0 (vp_h, vl_h)

  ; External framebuffer region (64 KiB) + artifact transport SharedRegion (512 KiB).
  v64k = i64.const 65536
  vfb_reg = call.cap 3 4 (i64) -> (i32) vmh (v64k)
  v512k = i64.const 524288
  vart_reg = call.cap 3 4 (i64) -> (i32) vmh (v512k)

  vg = i64.const 17408
  vgn0 = i32.const 28736
  vgl0 = i32.const 5
  vz32 = i32.const 0
  i32.store vg vgn0 offset=0
  i32.store vg vgl0 offset=4
  i32.store vg vcoord offset=8
  i32.store vg vz32 offset=12

  vgn1 = i32.const 28752
  vgl1 = i32.const 2
  i32.store vg vgn1 offset=16
  i32.store vg vgl1 offset=20
  i32.store vg vfb_reg offset=24
  i32.store vg vz32 offset=28

  vrec = i64.const 16384
  vm1 = i32.const -1
  v2_32 = i32.const 2
  i32.store vrec vm1 offset=4
  i32.store vrec vch offset=8
  i32.store vrec vbh offset=12
  i64.store vrec vg offset=16
  i32.store vrec v2_32 offset=24
  i32.store vrec vm1 offset=48

  vcid = call.cap 6 0 (i64) -> (i32) vih (vrec)
  br 1 ()
}}
block 1 () {{
  vsig = call.cap 1000 1 () -> (i64) vcoord ()
  v1_64 = i64.const 1
  vrdy = i64.ge_s vsig v1_64
  br_if vrdy 2 () 1 ()
}}
block 2 () {{
  ; Freeze directly into vart_reg at offset 4096.
  vrev = i64.const {stop_and_revoke}
  vz64 = i64.const 0
  voff = i64.const 4096
  vcap = i64.const 520192
  vlen = call.cap 6 7 (i32, i64, i64, i32, i64, i64) -> (i64) vih (vcid, vrev, vz64, vart_reg, voff, vcap)

  ; Thaw directly from vart_reg at offset 4096 (only granting "coord").
  v1_32 = i32.const 1
  i32.store vrec v1_32 offset=24
  vthaw = call.cap 6 8 (i64, i32, i64, i64) -> (i32) vih (vrec, vart_reg, voff, vlen)

  v1g = i64.const 1
  v_g = call.cap 1000 2 (i64) -> (i64) vcoord (v1g)
  vst, vrv = call.cap 6 1 (i32) -> (i64, i64) vih (vthaw)

  vo = i64.const 24576
  i64.store vo vlen offset=0
  i64.store vo vst offset=8
  i64.store vo vrv offset=16
  return vst
}}
}}
"#
    ));
    push_str(&mut parent, 28672, b"memory");
    push_str(&mut parent, 28688, b"inst");
    push_str(&mut parent, 28704, b"child");
    push_str(&mut parent, 28720, b"budget");
    push_str(&mut parent, 28736, b"coord");
    push_str(&mut parent, 28752, b"fb");

    run_all_engines(
        &parent,
        |mode, clif| RunConfig {
            mode,
            caps: TestCoord::new(),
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
                    name: "freeze".into(),
                    kind: GrantKind::FreezeAuthority,
                },
                InitialGrant {
                    name: "child".into(),
                    kind: GrantKind::Module(compile_for(&child, clif)),
                },
                InitialGrant {
                    name: "budget".into(),
                    kind: GrantKind::OwnBudget,
                },
                InitialGrant {
                    name: "coord".into(),
                    kind: GrantKind::Host {
                        type_id: TEST_HOST_CAP,
                        inner_handle: 0,
                    },
                },
            ],
            ..RunConfig::default()
        },
        |label, out| {
            // Child trapped MemoryFault on unmapped old VA -> join status == 8 (`Trap::MemoryFault`)!
            assert!(
                read_i64(out, 24576) > 0,
                "{label}: freeze into SharedRegion succeeded"
            );
            assert_eq!(
                out.exit,
                ContextExit::Returned(vec![8]),
                "{label}: thawed child must trap MemoryFault (join status 8) when touching unmapped external VA"
            );
        },
    );
}

/// 7. Regression for cut-external `memory.wait32` under `REVOKE_EXTERNAL_REGIONS`:
///    Child maps a parent-owned `SharedRegion` (`"ring"`), signals `"coord"`, and parks in
///    `memory.wait32` on the mapped external page. Parent freezes with `STOP | REVOKE_EXTERNAL_REGIONS`
///    and thaws with a fresh `"ring"` containing `777`. Across Bytecode Cooperative, Bytecode
///    Parallel, and Cranelift JIT, the thawed child must wake with spurious `WAIT_OK (0)` instead
///    of rewinding to re-execute `memory.wait32` on the unmapped VA, observe `-EBADF` on the old
///    handle, re-resolve `"ring"`, map the fresh region, and return `777`.
#[test]
fn revoke_external_region_spurious_wakes_parked_futex_all_engines() {
    let mut child = parse_mod(
        r#"
memory 18
func () -> (i64) {
block 0 () {
  vh0 = i32.const 0
  vp_c = i64.const 28672
  vl_c = i64.const 5
  vcoord = call.cap 4294967295 2 (i64, i64) -> (i32) vh0 (vp_c, vl_c)
  vp_r = i64.const 28688
  vl_r = i64.const 4
  vring = call.cap 4294967295 2 (i64, i64) -> (i32) vh0 (vp_r, vl_r)

  ; Map external ring at guest VA 131072 (65536 bytes, RW).
  vva = i64.const 131072
  vz = i64.const 0
  vpg = i64.const 65536
  vrw = i32.const 3
  v_m = call.cap 4 0 (i64, i64, i64, i32) -> (i64) vring (vva, vz, vpg, vrw)

  ; Park on ring[0] == 0 with infinite timeout (-1); re-park on spurious wake while `vring` is live.
  v1 = i32.const 1
  vz32 = i32.const 0
  vinf = i64.const -1
  br 1 (v1)
}
block 1 (viter: i32) {
  ; Signal parent via shared memory directly before i32.atomic.wait (no safepoint in between!).
  i32.store vva viter offset=16
  vw = i32.atomic.wait vva vz32 vinf
  vsz = call.cap 4 2 () -> (i64) vring ()
  vrev = i64.lt_s vsz vz
  vnext = i32.add viter v1
  br_if vrev 2 (vw, vsz) 1 (vnext)
}
block 2 (vw: i32, vsz: i64) {
  ; After thaw, `vw` must be WAIT_OK (0) and the old handle's size op must return -EBADF (-9).
  vring2 = call.cap 4294967295 2 (i64, i64) -> (i32) vh0 (vp_r, vl_r)
  v_m2 = call.cap 4 0 (i64, i64, i64, i32) -> (i64) vring2 (vva, vz, vpg, vrw)
  vval = i64.load vva offset=8
  vw64 = i64.extend_i32_s vw
  v1000 = i64.const 1000
  v100 = i64.const 100
  vt1 = i64.mul vw64 v1000
  vt2 = i64.mul vsz v100
  vt3 = i64.add vt1 vt2
  vout = i64.add vt3 vval
  return vout
}
}
"#,
    );
    push_str(&mut child, 28672, b"coord");
    push_str(&mut child, 28688, b"ring");

    let live_revoke = temen_ir::instantiator_freeze_flags::REVOKE_EXTERNAL_REGIONS;
    let stop_and_revoke = temen_ir::instantiator_freeze_flags::STOP
        | temen_ir::instantiator_freeze_flags::REVOKE_EXTERNAL_REGIONS;

    let mut parent = parse_mod(&format!(
        r#"
memory 22
func () -> (i64) {{
block 0 () {{
  vh0 = i32.const 0
  vp_m = i64.const 28672
  vl_m = i64.const 6
  vmem = call.cap 4294967295 2 (i64, i64) -> (i32) vh0 (vp_m, vl_m)
  vp_i = i64.const 28688
  vl_i = i64.const 4
  vih = call.cap 4294967295 2 (i64, i64) -> (i32) vh0 (vp_i, vl_i)
  vp_c = i64.const 28704
  vl_c = i64.const 5
  vch = call.cap 4294967295 2 (i64, i64) -> (i32) vh0 (vp_c, vl_c)
  vp_b = i64.const 28720
  vl_b = i64.const 6
  vbh = call.cap 4294967295 2 (i64, i64) -> (i32) vh0 (vp_b, vl_b)
  vp_h = i64.const 28736
  vl_h = i64.const 5
  vcoord = call.cap 4294967295 2 (i64, i64) -> (i32) vh0 (vp_h, vl_h)

  ; Create ring_a (64 KiB), ring_b (64 KiB), and artifact region (512 KiB).
  v64k = i64.const 65536
  v512k = i64.const 524288
  vr1 = call.cap 3 4 (i64) -> (i32) vmem (v64k)
  vr2 = call.cap 3 4 (i64) -> (i32) vmem (v64k)
  vart = call.cap 3 4 (i64) -> (i32) vmem (v512k)

  ; Map ring_a at VA 196608 (to observe child ready counter) and ring_b at VA 131072 (value 777).
  vva1 = i64.const 196608
  vva = i64.const 131072
  vz = i64.const 0
  vrw = i32.const 3
  v_ma = call.cap 4 0 (i64, i64, i64, i32) -> (i64) vr1 (vva1, vz, v64k, vrw)
  v_mb = call.cap 4 0 (i64, i64, i64, i32) -> (i64) vr2 (vva, vz, v64k, vrw)
  v777 = i64.const 777
  i64.store vva v777 offset=8

  ; Grants: "coord" + "ring" -> vr1.
  vg = i64.const 17408
  vgn0 = i32.const 28736
  vgl0 = i32.const 5
  vz32 = i32.const 0
  i32.store vg vgn0 offset=0
  i32.store vg vgl0 offset=4
  i32.store vg vcoord offset=8
  i32.store vg vz32 offset=12
  vgn1 = i32.const 28752
  vgl1 = i32.const 4
  i32.store vg vgn1 offset=16
  i32.store vg vgl1 offset=20
  i32.store vg vr1 offset=24
  i32.store vg vz32 offset=28

  vrec = i64.const 16384
  vm1 = i32.const -1
  v2_32 = i32.const 2
  i32.store vrec vm1 offset=4
  i32.store vrec vch offset=8
  i32.store vrec vbh offset=12
  i64.store vrec vg offset=16
  i32.store vrec v2_32 offset=24
  i32.store vrec vm1 offset=48

  vcid = call.cap 6 0 (i64) -> (i32) vih (vrec)
  vz64 = i64.const 0
  vbuf_p = i64.const 786432
  vo = i64.const 24576
  br 1 ()
}}
block 1 () {{
  vsig = i32.load vva1 offset=16
  v1_32a = i32.const 1
  vrdy = i32.ge_s vsig v1_32a
  v_y1 = call.cap 1000 1 () -> (i64) vcoord ()
  br_if vrdy 2 () 1 ()
}}
block 2 () {{
  ; First pause child while parked in atomic.wait32 on vr1, then take a live
  ; REVOKE_EXTERNAL_REGIONS checkpoint while paused and unpause.
  v1_32 = i32.const 1
  v0_32 = i32.const 0
  v_p1 = call.cap 6 9 (i32, i32) -> (i64) vih (vcid, v1_32)
  vlive_f = i64.const {live_revoke}
  vlen_p = call.cap 6 7 (i32, i64, i64, i32, i64, i64) -> (i64) vih (vcid, vlive_f, vz64, vm1, vbuf_p, v512k)
  i64.store vo vlen_p offset=24
  v_p0 = call.cap 6 9 (i32, i32) -> (i64) vih (vcid, v0_32)
  br 3 ()
}}
block 3 () {{
  vsig2 = i32.load vva1 offset=16
  v2_32a = i32.const 2
  vrdy2 = i32.ge_s vsig2 v2_32a
  v_y2 = call.cap 1000 1 () -> (i64) vcoord ()
  br_if vrdy2 4 () 3 ()
}}
block 4 () {{
  ; Freeze child (STOP + REVOKE_EXTERNAL_REGIONS) into parent mem 262144 for inspection.
  vflags = i64.const {stop_and_revoke}
  vbuf = i64.const 262144
  vlen = call.cap 6 7 (i32, i64, i64, i32, i64, i64) -> (i64) vih (vcid, vflags, vz64, vm1, vbuf, v512k)
  v_rec0 = call.cap 1000 5 (i64, i64, i64) -> (i64) vcoord (vz64, vbuf, vlen)

  ; Swap "ring" grant to vr2 and thaw BOTH the paused-live snapshot and the STOP snapshot.
  i32.store vg vr2 offset=24
  vlen_p2 = i64.load vo offset=24
  vthaw_p = call.cap 6 8 (i64, i32, i64, i64) -> (i32) vih (vrec, vm1, vbuf_p, vlen_p2)
  vst_p, vrv_p = call.cap 6 1 (i32) -> (i64, i64) vih (vthaw_p)
  vthaw = call.cap 6 8 (i64, i32, i64, i64) -> (i32) vih (vrec, vm1, vbuf, vlen)
  vst, vrv = call.cap 6 1 (i32) -> (i64, i64) vih (vthaw)

  i64.store vo vlen offset=0
  i64.store vo vst offset=8
  i64.store vo vrv offset=16
  i64.store vo vst_p offset=32
  i64.store vo vrv_p offset=40
  vsum = i64.add vrv vrv_p
  return vsum
}}
}}
"#
    ));
    push_str(&mut parent, 28672, b"memory");
    push_str(&mut parent, 28688, b"inst");
    push_str(&mut parent, 28704, b"child");
    push_str(&mut parent, 28720, b"budget");
    push_str(&mut parent, 28736, b"coord");
    push_str(&mut parent, 28752, b"ring");

    let coords: Mutex<Vec<(String, Arc<TestCoord>)>> = Mutex::new(Vec::new());
    run_all_engines(
        &parent,
        |mode, clif| {
            let coord = TestCoord::new();
            coords
                .lock()
                .unwrap()
                .push((format!("{mode:?}/{clif}"), Arc::clone(&coord)));
            RunConfig {
                mode,
                caps: coord,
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
                        name: "freeze".into(),
                        kind: GrantKind::FreezeAuthority,
                    },
                    InitialGrant {
                        name: "child".into(),
                        kind: GrantKind::Module(compile_for(&child, clif)),
                    },
                    InitialGrant {
                        name: "budget".into(),
                        kind: GrantKind::OwnBudget,
                    },
                    InitialGrant {
                        name: "coord".into(),
                        kind: GrantKind::Host {
                            type_id: TEST_HOST_CAP,
                            inner_handle: 0,
                        },
                    },
                ],
                ..RunConfig::default()
            }
        },
        |label, out| {
            let arts = coords.lock().unwrap().last().unwrap().1.stored_artifacts();
            let art = decode_runtime_artifact(&arts[0]).expect("decode");
            // Expected per thawed child: vw = 0 (WAIT_OK), vsz = -9 (-EBADF), vval = 777 -> -123.
            assert!(
                read_i64(out, 24576) > 0 && read_i64(out, 24600) > 0,
                "{label}: freeze_child succeeded (exit={:?}, vlen={}, vst={}, vrv={}, vlen_p={}, vst_p={}, vrv_p={}, notes={:?})",
                out.exit,
                read_i64(out, 24576),
                read_i64(out, 24584),
                read_i64(out, 24592),
                read_i64(out, 24600),
                read_i64(out, 24608),
                read_i64(out, 24616),
                out.notes,
            );
            assert_eq!(
                (read_i64(out, 24584), read_i64(out, 24608)),
                (0, 0),
                "{label}: both thawed children must return cleanly (join status 0, not MemoryFault); frames={:?}",
                art.context_frames,
            );
            assert_eq!(
                out.exit,
                ContextExit::Returned(vec![-246]),
                "{label}: expected -246 (-123 + -123); regions={} handles={:?} frames={:?}",
                art.regions.len(),
                art.handles,
                art.context_frames,
            );
        },
    );
}
