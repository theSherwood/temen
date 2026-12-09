//! Shared fuzz engine for untrusted `FORMAT_VERSION = 56` thaw artifacts (`#3034` Slice 3).
//!
//! Driven both by the libFuzzer target (`fuzz/fuzz_targets/thaw_artifact.rs`) and by the
//! deterministic seeded test in `crates/temen-runtime/tests/thaw_trust_boundary.rs`.
//!
//! Exercises four coverage regimes against tight host ceilings (`mem = 2 MiB`, `fuel = 20_000`,
//! `tasks = 8`, `lanes = 2`):
//! 0. Raw arbitrary bytes -> `decode_runtime_artifact` (canonical re-encode invariant) -> `thaw`.
//! 1. Mutated real frozen fiber + pipe + region + budget artifact (Bytecode & Cranelift).
//! 2. Mutated real frozen parked-`ServeHandler` artifact (`#3034` Slice 3 requirement).
//! 3. Mutated real frozen §22 guest-JIT (`TAG_JIT`) artifact with & without host `JitGrantConfig`.

use std::sync::{Arc, Mutex, OnceLock};

use temen_durable::transform_module_assume_confined;
use temen_ir::durable_abi::ShadowArena;
use temen_ir::{Data, Module};
use temen_kernel::{CapOutcome, ContextId, DomainControl, DomainId, GuestMem, Limits};
use temen_runtime::{
    compile_bytecode, module_digest, run, thaw, CapHandler, CapRouter, Engine, GrantKind,
    InitialGrant, InitialSvcRequest, JitDurableMode, JitGrantConfig, RunConfig, RunMode,
};
use temen_snapshot::runtime::{
    decode_runtime_artifact, encode_runtime_artifact, DurableHandleKind, DurableHandleSnap,
    PageSnapState, PipeSnap, RegionSnap, RuntimeArtifact, ThreadSnap,
};

struct FreezeOnceCap {
    fire: bool,
    fired: std::sync::atomic::AtomicBool,
    ctl: Mutex<Option<DomainControl>>,
}

impl FreezeOnceCap {
    fn new(fire: bool) -> Arc<Self> {
        Arc::new(Self {
            fire,
            fired: std::sync::atomic::AtomicBool::new(false),
            ctl: Mutex::new(None),
        })
    }
}

impl CapHandler for FreezeOnceCap {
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
        if self.fire && !self.fired.swap(true, std::sync::atomic::Ordering::AcqRel) {
            if let Some(ref ctl) = *self.ctl.lock().unwrap_or_else(|e| e.into_inner()) {
                ctl.trigger_freeze();
            }
        }
        CapOutcome::Ready(vec![args.first().copied().unwrap_or(0)])
    }
}

struct SeedCorpus {
    fiber_mod: Module,
    fiber_digest: [u8; 32],
    fiber_art: RuntimeArtifact,
    fiber_bytes: Vec<u8>,
    serve_mod: Module,
    serve_digest: [u8; 32],
    serve_art: RuntimeArtifact,
    serve_bytes: Vec<u8>,
    jit_mod: Module,
    jit_digest: [u8; 32],
    jit_art: RuntimeArtifact,
    jit_bytes: Vec<u8>,
}

fn parse_durable(src: &str) -> (Module, [u8; 32]) {
    let raw = temen_text::parse_module(src).expect("parse seed module");
    temen_verify::verify_module(&raw).expect("verify seed module");
    let inst = transform_module_assume_confined(&raw).expect("transform seed module");
    temen_verify::verify_module(&inst).expect("verify transformed seed module");
    let digest = module_digest(&inst);
    (inst, digest)
}

fn build_seed_corpus() -> SeedCorpus {
    // 1. Fiber + pipe + region + budget seed.
    let (fiber_mod, fiber_digest) = parse_durable(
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
  vsum = i64.add vy1 vy2
  vout = i64.add vsum vc
  return vout
}
}
func (i64, i64) -> (i64) {
block 0 (a0: i64, a1: i64) {
  vf = i64.add a0 a1
  vn = suspend vf
  v20 = i64.const 20
  vr = i64.add v20 vn
  return vr
}
}
"#,
    );
    let cap = FreezeOnceCap::new(true);
    let cap_cb = Arc::clone(&cap);
    let mut cfg = RunConfig {
        mode: RunMode::Cooperative,
        limits: Limits {
            mem: 2 * 1024 * 1024,
            fuel: 200_000,
            tasks: 8,
            lanes: 2,
        },
        module_digest: Some(fiber_digest),
        caps: cap,
        on_domain_created: Some(Arc::new(move |_id, ctl| {
            *cap_cb.ctl.lock().unwrap_or_else(|e| e.into_inner()) = Some(ctl);
        })),
        ..RunConfig::default()
    };
    cfg.reserved_size_log2 = Some(18);
    let out = run(compile_bytecode(&fiber_mod).expect("bc"), 0, &[], cfg);
    let mut fiber_art = decode_runtime_artifact(out.snapshot.as_ref().expect("fiber snap"))
        .expect("decode fiber seed");
    fiber_art.regions.push(RegionSnap {
        id: 1,
        bytes: vec![0x42; 4096],
        sealed_write: false,
    });
    fiber_art.pipes.push(PipeSnap {
        id: 1,
        cap: 4096,
        buffered: b"seed".to_vec(),
        read_closed: false,
        write_closed: false,
    });
    let fiber_bytes = encode_runtime_artifact(&fiber_art);

    // 2. Parked ServeHandler seed (#3034 Slice 3: handler parks via freeze-triggering host cap).
    let (serve_mod, serve_digest) = parse_durable(
        r#"
memory 17 shadow 32768 65536
type 0 func (i64) -> (i64)
type 1 interface { bump: 0 }
export 0 interface "counter" 1 { bump: 1 }

func () -> (i64) {
block 0 () {
  vz = i32.const 0
  vt = i64.const 0
  vn = call.cap 4294967295 9 (i64) -> (i64) vz (vt)
  return vn
}
}

func (i64) -> (i64) {
block 0 (vx: i64) {
  vcap = i32.const 1
  vc = call.cap 102 0 (i64) -> (i64) vcap (vx)
  vone = i64.const 1
  vr = i64.add vc vone
  return vr
}
}
"#,
    );
    let scap = FreezeOnceCap::new(true);
    let scap_cb = Arc::clone(&scap);
    let mut srouter = CapRouter::new();
    srouter.route_type(102, scap);
    let mut scfg = RunConfig {
        mode: RunMode::Cooperative,
        limits: Limits {
            mem: 2 * 1024 * 1024,
            fuel: 200_000,
            tasks: 8,
            lanes: 2,
        },
        module_digest: Some(serve_digest),
        caps: Arc::new(srouter),
        initial_grants: vec![InitialGrant {
            name: "trig".into(),
            kind: GrantKind::Host {
                type_id: 102,
                inner_handle: 1,
            },
        }],
        initial_svc_requests: vec![InitialSvcRequest {
            export_idx: 0,
            op: 0,
            args: vec![41],
            reply_slot: Arc::new(Mutex::new(None)),
        }],
        on_domain_created: Some(Arc::new(move |_id, ctl| {
            *scap_cb.ctl.lock().unwrap_or_else(|e| e.into_inner()) = Some(ctl);
        })),
        ..RunConfig::default()
    };
    scfg.reserved_size_log2 = Some(18);
    let sout = run(
        compile_bytecode(&serve_mod).expect("bc serve"),
        0,
        &[],
        scfg,
    );
    let serve_bytes = sout.snapshot.expect("serve handler freeze snap");
    let serve_art = decode_runtime_artifact(&serve_bytes).expect("decode serve seed");
    assert!(
        !serve_art.serve_handlers.is_empty(),
        "serve seed must carry a live ServeHandlerSnap"
    );

    // 3. Guest-JIT (`TAG_JIT`) seed.
    let unit_mod = temen_text::parse_module(
        r#"
memory 17
func (i64) -> (i64) {
block 0 (x: i64) {
  v7 = i64.const 7
  r = i64.add x v7
  return r
}
}
"#,
    )
    .expect("parse unit");
    temen_verify::verify_module(&unit_mod).expect("verify unit");
    let unit_bytes = temen_encode::encode_module(&unit_mod);
    let jit_name_off = 17000u64;
    let unit_off = 17200u64;
    let (mut jit_mod, _) = parse_durable(&format!(
        r#"
memory 17 shadow 65536 98304
func () -> (i64) {{
block 0 () {{
  vh0 = i32.const 0
  jn = i64.const {jit_name_off}
  jl = i64.const 3
  vjit = call.cap 4294967295 2 (i64, i64) -> (i32) vh0 (jn, jl)
  pu = i64.const {unit_off}
  pl = i64.const {unit_len}
  vcode = call.cap 9 0 (i64, i64) -> (i64) vjit (pu, pl)
  vslot = call.cap 9 3 (i64) -> (i64) vjit (vcode)
  s32 = i32.wrap_i64 vslot
  vcap = i32.const 1
  v0 = i64.const 0
  vf = call.cap 102 0 (i64) -> (i64) vcap (v0)
  v35 = i64.const 35
  vr = call.dyn (i64) -> (i64) s32 (v35)
  vout = i64.add vr vf
  return vout
}}
}}
"#,
        unit_len = unit_bytes.len()
    ));
    jit_mod.data.push(Data {
        offset: jit_name_off,
        bytes: b"jit".to_vec(),
        readonly: false,
    });
    jit_mod.data.push(Data {
        offset: unit_off,
        bytes: unit_bytes,
        readonly: false,
    });
    let jit_digest = module_digest(&jit_mod);
    let jcap = FreezeOnceCap::new(true);
    let jcap_cb = Arc::clone(&jcap);
    let mut jcfg = RunConfig {
        mode: RunMode::Cooperative,
        limits: Limits {
            mem: 2 * 1024 * 1024,
            fuel: 200_000,
            tasks: 8,
            lanes: 2,
        },
        module_digest: Some(jit_digest),
        caps: jcap,
        on_domain_created: Some(Arc::new(move |_id, ctl| {
            *jcap_cb.ctl.lock().unwrap_or_else(|e| e.into_inner()) = Some(ctl);
        })),
        ..RunConfig::default()
    }
    .with_jit_config(
        JitGrantConfig::new(6)
            .with_durable_mode(JitDurableMode::AssumeConfined)
            .with_quota(3, 1 << 20),
    );
    jcfg.reserved_size_log2 = Some(18);
    let jout = run(compile_bytecode(&jit_mod).expect("bc jit"), 0, &[], jcfg);
    let jit_bytes = jout.snapshot.expect("jit freeze snap");
    let jit_art = decode_runtime_artifact(&jit_bytes).expect("decode jit seed");

    SeedCorpus {
        fiber_mod,
        fiber_digest,
        fiber_art,
        fiber_bytes,
        serve_mod,
        serve_digest,
        serve_art,
        serve_bytes,
        jit_mod,
        jit_digest,
        jit_art,
        jit_bytes,
    }
}

fn corpus() -> &'static SeedCorpus {
    static CORPUS: OnceLock<SeedCorpus> = OnceLock::new();
    CORPUS.get_or_init(build_seed_corpus)
}

fn tight_thaw_cfg(
    mode: RunMode,
    caps: Arc<dyn CapHandler>,
    with_jit: Option<JitGrantConfig>,
    with_trig: bool,
) -> RunConfig {
    let mut cfg = RunConfig {
        mode,
        limits: Limits {
            mem: 2 * 1024 * 1024,
            fuel: 20_000,
            tasks: 8,
            lanes: 2,
        },
        caps,
        ..RunConfig::default()
    };
    cfg.reserved_size_log2 = Some(18);
    if with_trig {
        cfg.initial_grants.push(InitialGrant {
            name: "trig".into(),
            kind: GrantKind::Host {
                type_id: 102,
                inner_handle: 1,
            },
        });
    }
    if let Some(j) = with_jit {
        cfg = cfg.with_jit_config(j);
    }
    cfg
}

fn mutate_bytes(seed: &[u8], ops: &[u8]) -> Vec<u8> {
    let mut buf = seed.to_vec();
    if buf.is_empty() {
        return buf;
    }
    let mut i = 0;
    while i + 2 < ops.len() && i < 24 {
        let kind = ops[i] % 5;
        let idx = ((u16::from(ops[i + 1]) << 8) | u16::from(ops[i + 2])) as usize % buf.len();
        let val = ops.get(i + 3).copied().unwrap_or(0xFF);
        match kind {
            0 => buf[idx] ^= val.max(1),
            1 => buf[idx] = val,
            2 => {
                if buf.len() > 16 {
                    buf.truncate(idx.max(12));
                }
            }
            3 => buf.insert(idx, val),
            _ => {
                if buf.len() > 16 {
                    buf.remove(idx);
                }
            }
        }
        i += 4;
    }
    buf
}

fn mutate_artifact(art: &mut RuntimeArtifact, ops: &[u8]) {
    if ops.is_empty() {
        return;
    }
    let kind = ops[0] % 14;
    let v = u64::from(ops.get(1).copied().unwrap_or(1));
    match kind {
        0 => art.reserved_log2 = (ops.get(1).copied().unwrap_or(56)) % 64,
        1 => art.mapped_bytes = art.mapped_bytes.wrapping_add(v << 12),
        2 => art.root_sp = art.root_sp.wrapping_add((v as i8 as i64 * 8) as u64),
        3 => {
            art.shadow = if v & 1 == 0 {
                None
            } else {
                Some(ShadowArena::new(0, 4096))
            }
        }
        4 => {
            if let Some(b) = art.budgets.first_mut() {
                match v % 3 {
                    0 => b.mem_cap = b.mem_cap.saturating_mul(16),
                    1 => b.mem_used = 0,
                    _ => b.spawn_cap = 0,
                }
            }
        }
        5 => {
            if let Some(f) = art.fibers.first_mut() {
                match v % 5 {
                    0 => f.slot = u32::MAX,
                    1 => f.durable_slot = (v as u32) % 8,
                    2 => f.entry_func = (v as u32) % 16,
                    3 => f.sp = f.sp.wrapping_add(v * 64),
                    _ => f.consumed = !f.consumed,
                }
            }
        }
        6 => {
            if let Some(h) = art.serve_handlers.first_mut() {
                match v % 4 {
                    0 => h.func_idx = (v as u32) % 16,
                    1 => h.durable_slot = (v as u32) % 8,
                    2 => h.sp = h.sp.wrapping_add(v * 64),
                    _ => h.ticket = v,
                }
            }
        }
        7 => {
            if let Some(p) = art.pipes.first_mut() {
                if v & 1 == 0 {
                    p.cap = u32::MAX;
                } else {
                    p.cap = 1;
                    p.buffered = vec![0xAA; 16];
                }
            }
        }
        8 => {
            if let Some(pg) = art.pages.first_mut() {
                if let PageSnapState::ReadWrite(Some(ref mut bytes)) = pg.state {
                    let off = (v as usize * 17) % bytes.len();
                    bytes[off] ^= 0xFF;
                }
            }
        }
        9 => {
            if let Some(jt) = art.jit_tables.first_mut() {
                match v % 4 {
                    0 => art.jit_table_log2 = 20,
                    1 => jt.units_left = u32::MAX,
                    2 => jt.durable_mode = (v as u8) % 4,
                    _ => {
                        if let Some(u) = jt.units.first_mut() {
                            if !u.unit_ir.is_empty() {
                                let i = (v as usize) % u.unit_ir.len();
                                u.unit_ir[i] ^= 0x55;
                            }
                        }
                    }
                }
            }
        }
        10 => art.attestation = (v as i32).wrapping_mul(0x12345),
        11 => {
            art.threads.push(ThreadSnap {
                ctx_id: v as u32,
                entry_func: (v as u32) % 8,
                arg: 0,
                arg1: 0,
                durable_slot: ((v as u32) % 6) + 1,
                sp: art.root_sp,
                tls: 0,
                completed: None,
            });
        }
        12 => {
            // Tamper a shadow-page byte directly if any shadow page is present.
            for pg in &mut art.pages {
                if let PageSnapState::ReadWrite(Some(ref mut bytes)) = pg.state {
                    if bytes.len() >= 16 {
                        let off = (v as usize * 8) % (bytes.len() - 8);
                        bytes[off..off + 8].copy_from_slice(&0xDEAD_BEEFu64.to_le_bytes());
                    }
                }
            }
        }
        _ => {
            art.handles.push(DurableHandleSnap {
                handle: (v as i32) & 0x7FFF,
                name: None,
                kind: DurableHandleKind::Budget {
                    budget_id: (v as u32) % 16,
                },
            });
        }
    }
}

/// Drive one fuzz input across the thaw trust boundary. Never panics, never OOMs, never hangs.
pub fn fuzz_thaw_one(data: &[u8], compile_clif: Option<fn(&Module) -> Engine>) {
    if data.is_empty() {
        return;
    }
    let c = corpus();
    let selector = data[0];
    let body = &data[1..];
    let use_cranelift = (selector & 0x04) != 0 && compile_clif.is_some();

    let run_thaw = |m: &Module,
                    digest: [u8; 32],
                    bytes: &[u8],
                    with_jit: Option<JitGrantConfig>,
                    with_trig: bool| {
        let cap: Arc<dyn CapHandler> = if with_trig {
            let mut router = CapRouter::new();
            router.route_type(102, FreezeOnceCap::new(false));
            Arc::new(router)
        } else {
            FreezeOnceCap::new(false)
        };
        let eng: Engine = if let (true, Some(clif_fn)) = (use_cranelift, compile_clif) {
            clif_fn(m)
        } else {
            compile_bytecode(m).expect("compile bc seed")
        };
        let mode = if use_cranelift {
            RunMode::Parallel
        } else {
            RunMode::Cooperative
        };
        let cfg = tight_thaw_cfg(mode, cap, with_jit, with_trig);
        let _ = thaw(eng, digest, 0, bytes, cfg);
    };

    match selector & 0x03 {
        0 => {
            // Raw untrusted bytes: test decoder fail-closed + canonical re-encode invariant.
            if let Ok(art) = decode_runtime_artifact(body) {
                let re = encode_runtime_artifact(&art);
                assert_eq!(
                    re, body,
                    "accepted raw snapshot must re-encode byte-identically"
                );
                run_thaw(&c.fiber_mod, [0u8; 32], body, None, false);
            }
        }
        1 => {
            // Mutated fiber + pipe + region + budget artifact (wire or structured).
            let bytes = if selector & 0x08 == 0 {
                mutate_bytes(&c.fiber_bytes, body)
            } else {
                let mut art = c.fiber_art.clone();
                mutate_artifact(&mut art, body);
                encode_runtime_artifact(&art)
            };
            run_thaw(&c.fiber_mod, c.fiber_digest, &bytes, None, false);
        }
        2 => {
            // Mutated parked ServeHandler artifact (#3034 Slice 3).
            let bytes = if selector & 0x08 == 0 {
                mutate_bytes(&c.serve_bytes, body)
            } else {
                let mut art = c.serve_art.clone();
                mutate_artifact(&mut art, body);
                encode_runtime_artifact(&art)
            };
            run_thaw(&c.serve_mod, c.serve_digest, &bytes, None, true);
        }
        _ => {
            // Mutated guest-JIT (`TAG_JIT`) artifact with or without host Jit grant.
            let bytes = if selector & 0x08 == 0 {
                mutate_bytes(&c.jit_bytes, body)
            } else {
                let mut art = c.jit_art.clone();
                mutate_artifact(&mut art, body);
                encode_runtime_artifact(&art)
            };
            let grant = if selector & 0x10 != 0 {
                Some(
                    JitGrantConfig::new(6)
                        .with_durable_mode(JitDurableMode::AssumeConfined)
                        .with_quota(3, 1 << 20),
                )
            } else {
                None
            };
            run_thaw(&c.jit_mod, c.jit_digest, &bytes, grant, false);
        }
    }
}
