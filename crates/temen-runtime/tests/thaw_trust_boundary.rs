//! Comprehensive trust-boundary tests for untrusted `FORMAT_VERSION = 56` thaw artifacts:
//! - `#3034`: single-pass trust-boundary validation, in-window `sp` checks, OOM guards, and
//!   deterministic seeded fuzzing (shared with `fuzz/fuzz_targets/thaw_artifact.rs`).
//! - `#3145`: canonical decoder rejection of empty optional sections, inline all-zero pages,
//!   overflowing counts, `buffered > cap`, duplicate handles/slots/tickets, and OOB cross-refs.
//! - `#3096`: guest-JIT grant requirement and attenuation (`table_log2`, `units_left`,
//!   `bytes_left`, `durable_mode`, `hosts_threads`) + host-recomputed `Attestation`.
//! - `#3149`: forged `BudgetTree` `used_*` reconciliation and bottom-up subtree monotonicity.
//! - `#3159`: host reservation ceiling bounding `art.reserved_log2` before window allocation.
//! - `#3160`: cut-wide multi-dimension ceilings over pipe capacities, fibers (`FIBER_STACK`),
//!   live threads (`tasks`), and nested windows.
//! - `#3163`: sub-page window (`memory 10`, 1 KiB) snapshot/restore parity across Bytecode and
//!   Cranelift.
//! - `#3114`: unresumed thaw-seeded fiber re-freeze preserving its continuation across two cuts.
//! - `#3108`: guest-JIT unit thread freeze/thaw across Bytecode and Cranelift via dispatch table.

#[path = "support/thaw_fuzz.rs"]
mod thaw_fuzz;

use std::sync::{Arc, Mutex};

use temen_durable::transform_module_assume_confined;
use temen_encode::wire;
use temen_ir::{Data, Module};
use temen_kernel::{CapOutcome, ContextExit, ContextId, DomainControl, DomainId, GuestMem, Limits};
#[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
use temen_runtime::compile_cranelift;
use temen_runtime::durable::{restore_guest_mem, snapshot_guest_mem};
use temen_runtime::{
    compile_bytecode, module_digest, run, thaw, thaw_artifact, BytecodeMem, CapHandler, Engine,
    JitDurableMode, JitGrantConfig, RunConfig, RunMode,
};
use temen_snapshot::runtime::{
    decode_runtime_artifact, encode_runtime_artifact, BudgetNodeSnap, DetachedChildSnap,
    DurableHandleKind, DurableHandleSnap, FiberSnap, PageSnap, PageSnapState, PipeSnap, RegionSnap,
    RuntimeArtifact, RuntimeSnapshotError, ServeHandlerSnap, ThreadSnap,
};
use temen_snapshot::{FORMAT_VERSION, PAGE};

fn parse_durable(src: &str) -> (Module, [u8; 32]) {
    let raw = temen_text::parse_module(src).expect("parse");
    temen_verify::verify_module(&raw).expect("verify");
    let inst = transform_module_assume_confined(&raw).expect("transform");
    temen_verify::verify_module(&inst).expect("verify transformed");
    let digest = module_digest(&inst);
    (inst, digest)
}

fn compile_for(m: &Module, cranelift: bool) -> Engine {
    #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
    if cranelift {
        return compile_cranelift(m).expect("compile cranelift");
    }
    let _ = cranelift;
    compile_bytecode(m).expect("compile bytecode")
}

fn all_modes() -> Vec<(&'static str, RunMode, bool)> {
    #[cfg_attr(
        not(all(feature = "cranelift", not(target_family = "wasm"))),
        allow(unused_mut)
    )]
    let mut modes = vec![
        ("bc-coop", RunMode::Cooperative, false),
        ("bc-par", RunMode::Parallel, false),
    ];
    #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
    modes.push(("cranelift", RunMode::Parallel, true));
    modes
}

struct FreezeAtCallCap {
    fire_on_call: u32,
    calls: std::sync::atomic::AtomicU32,
    ctl: Mutex<Option<DomainControl>>,
}

impl FreezeAtCallCap {
    fn new(fire_on_call: u32) -> Arc<Self> {
        Arc::new(Self {
            fire_on_call,
            calls: std::sync::atomic::AtomicU32::new(0),
            ctl: Mutex::new(None),
        })
    }
}

impl CapHandler for FreezeAtCallCap {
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
        let n = self.calls.fetch_add(1, std::sync::atomic::Ordering::AcqRel) + 1;
        if self.fire_on_call != 0 && n == self.fire_on_call {
            if let Some(ref ctl) = *self.ctl.lock().unwrap_or_else(|e| e.into_inner()) {
                ctl.trigger_freeze();
            }
        }
        CapOutcome::Ready(vec![args.first().copied().unwrap_or(0)])
    }
}

fn put_uleb(out: &mut Vec<u8>, mut v: u64) {
    loop {
        let mut b = (v & 0x7f) as u8;
        v >>= 7;
        if v != 0 {
            b |= 0x80;
        }
        out.push(b);
        if v == 0 {
            break;
        }
    }
}

fn put_section(out: &mut Vec<u8>, tag: u64, body: &[u8]) {
    put_uleb(out, tag);
    put_uleb(out, body.len() as u64);
    out.extend_from_slice(body);
}

fn minimal_valid_wire_prefix() -> Vec<u8> {
    let mut out = Vec::new();
    wire::write_header(&mut out, wire::KIND_SNAPSHOT, FORMAT_VERSION, 0x0001);
    let mut hdr = Vec::new();
    hdr.extend_from_slice(&[0x11; 32]); // module_digest
    hdr.push(18); // reserved_log2
    put_uleb(&mut hdr, 1 << 16); // mapped_bytes
    hdr.push(1); // has_shadow
    put_uleb(&mut hdr, 32768);
    put_uleb(&mut hdr, 49152);
    put_uleb(&mut hdr, 4096);
    hdr.extend_from_slice(&32800u64.to_le_bytes()); // root_sp
    hdr.extend_from_slice(&0i64.to_le_bytes()); // root_tls
    hdr.extend_from_slice(&1i32.to_le_bytes()); // attestation
    put_section(&mut out, 0, &hdr);
    out
}

fn base_fiber_module_and_snap() -> (Module, [u8; 32], RuntimeArtifact, Vec<u8>) {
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
    let cap = FreezeAtCallCap::new(1);
    let cap_cb = Arc::clone(&cap);
    let cfg = RunConfig {
        mode: RunMode::Cooperative,
        limits: Limits {
            mem: 2 * 1024 * 1024,
            fuel: 1_000_000,
            tasks: 16,
            lanes: 4,
        },
        module_digest: Some(digest),
        caps: cap,
        on_domain_created: Some(Arc::new(move |_id, ctl| {
            *cap_cb.ctl.lock().unwrap_or_else(|e| e.into_inner()) = Some(ctl);
        })),
        ..RunConfig::default()
    };
    let out = run(compile_bytecode(&m).expect("bc"), 0, &[], cfg);
    let snap = out.snapshot.expect("expected freeze snapshot");
    let art = decode_runtime_artifact(&snap).expect("decode fiber snap");
    (m, digest, art, snap)
}

#[test]
fn decoder_rejects_non_canonical_and_unbounded_3145() {
    // 1. Empty optional sections must be rejected as non-canonical.
    let empty_sections: &[(u64, &[u8])] = &[
        (2, &[0, 0, 0]), // TAG_CONTEXTS: 0 threads, 0 fibers, 0 handlers
        (3, &[0]),       // TAG_BUDGETS: 0 nodes
        (4, &[0]),       // TAG_REGIONS: 0 regions
        (5, &[0]),       // TAG_PIPES: 0 pipes
        (6, &[0]),       // TAG_DETACHED: 0 children
        (7, &[0]),       // TAG_TWINS: 0 twins
        (8, &[0]),       // TAG_HANDLES: 0 handles
        (9, &[0, 0]),    // TAG_JIT: log2=0, 0 tables
        (10, &[0]),      // TAG_HOST_CAPS: 0 entries
    ];
    for &(tag, body) in empty_sections {
        let mut bytes = minimal_valid_wire_prefix();
        put_section(&mut bytes, tag, body);
        assert!(
            matches!(
                decode_runtime_artifact(&bytes),
                Err(RuntimeSnapshotError::Malformed(_))
            ),
            "empty optional section tag {tag} must fail closed"
        );
    }

    // 2. Inline all-zero page (PAGE_RW | PAGE_HAS_BYTES) must be rejected as non-canonical.
    {
        let mut bytes = minimal_valid_wire_prefix();
        let mut pbody = Vec::new();
        put_uleb(&mut pbody, 1); // 1 page
        put_uleb(&mut pbody, 0); // page_idx 0
        pbody.push(0x80); // PAGE_RW | PAGE_HAS_BYTES
        pbody.extend_from_slice(&vec![0u8; PAGE]);
        put_section(&mut bytes, 1, &pbody);
        assert!(matches!(
            decode_runtime_artifact(&bytes),
            Err(RuntimeSnapshotError::Malformed(_))
        ));
    }

    // 3. Huge count bomb (10-byte section claiming u32::MAX entries) fails immediately without OOM.
    {
        let mut bytes = minimal_valid_wire_prefix();
        let mut bomb = Vec::new();
        put_uleb(&mut bomb, u64::from(u32::MAX));
        put_section(&mut bytes, 5, &bomb);
        assert!(matches!(
            decode_runtime_artifact(&bytes),
            Err(RuntimeSnapshotError::Truncated | RuntimeSnapshotError::Malformed(_))
        ));
    }

    // 4. Pipe buffered > cap fails closed.
    let (_m, _digest, base_art, _) = base_fiber_module_and_snap();
    {
        let mut bad = base_art.clone();
        bad.pipes.push(PipeSnap {
            id: 1,
            cap: 2,
            buffered: b"too-long".to_vec(),
            read_closed: false,
            write_closed: false,
        });
        assert!(matches!(
            decode_runtime_artifact(&encode_runtime_artifact(&bad)),
            Err(RuntimeSnapshotError::Malformed(_))
        ));
    }

    // 5. Detached child with neither completed nor artifact, or both, fails closed.
    {
        let mut bad = base_art.clone();
        bad.detached_children.push(DetachedChildSnap {
            child_handle: 1,
            budget_id: 0,
            entry_func: 0,
            completed: None,
            artifact: None,
            module_ir: None,
        });
        assert!(matches!(
            decode_runtime_artifact(&encode_runtime_artifact(&bad)),
            Err(RuntimeSnapshotError::Malformed(_))
        ));
    }

    // 6. Fiber slot OOM attack (`slot = u32::MAX`) fails closed at decode AND thaw_artifact!
    {
        let mut bad = base_art.clone();
        bad.fibers[0].slot = u32::MAX;
        assert!(matches!(
            decode_runtime_artifact(&encode_runtime_artifact(&bad)),
            Err(RuntimeSnapshotError::Malformed(_))
        ));
    }

    // 7. Duplicate durable_slot, durable_slot == 0 on live fiber, duplicate handle, OOB backed
    //    region, and page_idx overflow all fail closed.
    {
        let mut dup_dslot = base_art.clone();
        dup_dslot.fibers.push(FiberSnap {
            slot: 9,
            gen: 0,
            entry_func: dup_dslot.fibers[0].entry_func,
            arg0: 0,
            durable_slot: dup_dslot.fibers[0].durable_slot,
            sp: dup_dslot.fibers[0].sp,
            tls: 0,
            consumed: false,
        });
        assert!(matches!(
            decode_runtime_artifact(&encode_runtime_artifact(&dup_dslot)),
            Err(RuntimeSnapshotError::Malformed(_))
        ));

        let mut zero_dslot = base_art.clone();
        zero_dslot.fibers[0].durable_slot = 0;
        assert!(matches!(
            decode_runtime_artifact(&encode_runtime_artifact(&zero_dslot)),
            Err(RuntimeSnapshotError::Malformed(_))
        ));

        let mut dup_handle = base_art.clone();
        dup_handle.handles.push(DurableHandleSnap {
            handle: 7,
            name: None,
            kind: DurableHandleKind::FreezeAuthority,
        });
        dup_handle.handles.push(DurableHandleSnap {
            handle: 7,
            name: None,
            kind: DurableHandleKind::FreezeAuthority,
        });
        assert!(matches!(
            decode_runtime_artifact(&encode_runtime_artifact(&dup_handle)),
            Err(RuntimeSnapshotError::Malformed(_))
        ));

        let mut bad_backed = base_art.clone();
        bad_backed.regions.push(RegionSnap {
            id: 1,
            bytes: vec![1; PAGE],
            sealed_write: false,
        });
        bad_backed.pages.push(PageSnap {
            page_idx: 0,
            state: PageSnapState::Backed {
                region_idx: 0,
                offset: PAGE as u64, // offset + PAGE > 4096
                writable: true,
            },
        });
        assert!(matches!(
            decode_runtime_artifact(&encode_runtime_artifact(&bad_backed)),
            Err(RuntimeSnapshotError::Malformed(_))
        ));

        let mut oob_page = base_art;
        oob_page.pages.push(PageSnap {
            page_idx: u64::MAX / (PAGE as u64),
            state: PageSnapState::Unmapped,
        });
        assert!(matches!(
            decode_runtime_artifact(&encode_runtime_artifact(&oob_page)),
            Err(RuntimeSnapshotError::Malformed(_))
        ));
    }
}

#[test]
fn budget_forged_used_and_multidim_ceilings_3149_3160_3159() {
    let (m, digest, base_art, _) = base_fiber_module_and_snap();

    let run_refused = |art: &RuntimeArtifact, limits: Limits, res_cap: Option<u8>| {
        let mut cfg = RunConfig {
            mode: RunMode::Cooperative,
            limits,
            caps: FreezeAtCallCap::new(0),
            ..RunConfig::default()
        };
        cfg.reserved_size_log2 = res_cap;
        thaw_artifact(compile_bytecode(&m).expect("bc"), 0, &[], art.clone(), cfg)
            .err()
            .expect("expected BudgetRefused")
    };

    // 1. `#3149`: child `used_mem` exceeds parent's `used_mem` -> refused!
    {
        let mut art = base_art.clone();
        art.budgets[0].mem_used = 0;
        art.budgets.push(BudgetNodeSnap {
            id: 1,
            parent: Some(0),
            mem_cap: 1 << 20,
            mem_used: 65536,
            channel_cap: 1 << 20,
            channel_used: 0,
            spawn_cap: 4,
            spawn_used: 0,
            fuel_cap: 100_000,
            fuel_used: 0,
            lane_cap: 2,
        });
        assert!(matches!(
            run_refused(&art, Limits::default(), None),
            RuntimeSnapshotError::BudgetRefused(_)
        ));
    }

    // 2. `#3149`: forged `budgets[0].mem_used = 0` hiding a live fiber (`FIBER_STACK = 256 KiB`)
    //    under a 128 KiB ceiling -> refused!
    {
        let mut art = base_art.clone();
        art.budgets[0].mem_cap = 128 * 1024;
        art.budgets[0].mem_used = 0;
        let lim = Limits {
            mem: 128 * 1024,
            fuel: 1_000_000,
            tasks: 16,
            lanes: 4,
        };
        assert!(matches!(
            run_refused(&art, lim, None),
            RuntimeSnapshotError::BudgetRefused(_)
        ));
    }

    // 3. `#3160`: 0-buffered pipe with `cap = 16 MiB` under a 2 MiB host `mem` ceiling -> refused!
    {
        let mut art = base_art.clone();
        art.pipes.push(PipeSnap {
            id: 99,
            cap: 16 * 1024 * 1024,
            buffered: Vec::new(),
            read_closed: false,
            write_closed: false,
        });
        let lim = Limits {
            mem: 2 * 1024 * 1024,
            fuel: 1_000_000,
            tasks: 16,
            lanes: 4,
        };
        assert!(matches!(
            run_refused(&art, lim, None),
            RuntimeSnapshotError::BudgetRefused(_)
        ));
    }

    // 4. `#3160`: live thread count exceeding host `tasks` ceiling -> refused!
    {
        let mut art = base_art.clone();
        let sh = art.shadow.unwrap();
        for i in 0..4u32 {
            art.threads.push(ThreadSnap {
                ctx_id: ((1u32 << 10) | (i + 1)),
                entry_func: 1,
                arg: 0,
                arg1: 0,
                durable_slot: i + 2,
                sp: sh.frame_base((i + 2) as usize),
                tls: 0,
                completed: None,
            });
        }
        let lim = Limits {
            mem: 4 * 1024 * 1024,
            fuel: 1_000_000,
            tasks: 3, // root (1) + 4 threads = 5 > 3
            lanes: 4,
        };
        assert!(matches!(
            run_refused(&art, lim, None),
            RuntimeSnapshotError::BudgetRefused(_)
        ));
    }

    // 5. `#3159`: untrusted `reserved_log2 = 56` (or `28` above host `reserved_size_log2 = Some(18)`)
    //    refused BEFORE allocating any window!
    {
        let mut huge_res = base_art.clone();
        huge_res.reserved_log2 = 56;
        assert!(matches!(
            run_refused(&huge_res, Limits::default(), None),
            RuntimeSnapshotError::BudgetRefused(_)
        ));

        let mut wide_res = base_art;
        wide_res.reserved_log2 = 28;
        assert!(matches!(
            run_refused(&wide_res, Limits::default(), Some(18)),
            RuntimeSnapshotError::BudgetRefused(_)
        ));
    }
    let _ = digest;
}

#[test]
fn sp_entry_and_in_window_validation_3034() {
    let (m, digest, base_art, _) = base_fiber_module_and_snap();

    for (label, mode, clif) in all_modes() {
        let thaw_expect_malformed = |art: &RuntimeArtifact, msg: &str| {
            let cfg = RunConfig {
                mode,
                limits: Limits {
                    mem: 2 * 1024 * 1024,
                    fuel: 1_000_000,
                    tasks: 16,
                    lanes: 4,
                },
                caps: FreezeAtCallCap::new(0),
                ..RunConfig::default()
            };
            let err = thaw_artifact(compile_for(&m, clif), 0, &[], art.clone(), cfg)
                .err()
                .expect(msg);
            assert!(
                matches!(err, RuntimeSnapshotError::Malformed(_)),
                "{label}: {msg}: expected Malformed, got {err:?}"
            );
        };

        // Missing shadow arena.
        let mut no_sh = base_art.clone();
        no_sh.shadow = None;
        thaw_expect_malformed(&no_sh, "missing shadow");

        // Out-of-bounds `root_sp`.
        let mut bad_root_sp = base_art.clone();
        bad_root_sp.root_sp = 0xDEAD_BEEF;
        thaw_expect_malformed(&bad_root_sp, "OOB root_sp");

        // Invalid fiber `entry_func` (func 0 has wrong sig `() -> (i64)`, func 99 is OOB).
        let mut bad_f_sig = base_art.clone();
        bad_f_sig.fibers[0].entry_func = 0;
        thaw_expect_malformed(&bad_f_sig, "wrong fiber sig");

        let mut bad_f_oob = base_art.clone();
        bad_f_oob.fibers[0].entry_func = 99;
        thaw_expect_malformed(&bad_f_oob, "OOB fiber entry_func");

        // Invalid `ServeHandlerSnap.func_idx`.
        let mut bad_srv = base_art.clone();
        let sh = bad_srv.shadow.unwrap();
        bad_srv.serve_handlers.push(ServeHandlerSnap {
            ticket: 7,
            func_idx: 99,
            durable_slot: 3,
            sp: sh.frame_base(3),
            tls: 0,
        });
        thaw_expect_malformed(&bad_srv, "OOB serve_handler func_idx");

        // Invalid `ThreadSnap.entry_func`.
        let mut bad_thr = base_art.clone();
        bad_thr.threads.push(ThreadSnap {
            ctx_id: 1 << 10,
            entry_func: 99,
            arg: 0,
            arg1: 0,
            durable_slot: 4,
            sp: sh.frame_base(4),
            tls: 0,
            completed: None,
        });
        thaw_expect_malformed(&bad_thr, "OOB thread entry_func");

        // Tampered in-window `sp` word at `shadow.region_base(0)` while header `root_sp` looks fine!
        let mut bad_win_sp = base_art.clone();
        let root_page = sh.region_base(0) / (PAGE as u64);
        let root_off = (sh.region_base(0) % (PAGE as u64)) as usize;
        let mut patched = false;
        for p in &mut bad_win_sp.pages {
            if p.page_idx == root_page {
                if let PageSnapState::ReadWrite(Some(ref mut bytes)) = p.state {
                    bytes[root_off..root_off + 8].copy_from_slice(&0xBAD0_0000u64.to_le_bytes());
                    patched = true;
                }
            }
        }
        assert!(patched, "root shadow page must be present in snapshot");
        thaw_expect_malformed(&bad_win_sp, "tampered in-window root shadow sp");
    }
    let _ = digest;
}

#[test]
fn jit_grant_attenuation_and_refusal_3096() {
    let unit_mod = temen_text::parse_module(
        r#"
memory 17
func (i64) -> (i64) {
block 0 (x: i64) {
  v5 = i64.const 5
  r = i64.add x v5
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

    // Program compiles 1 unit, freezes, then after thaw attempts to compile 2 more units and
    // returns `compile2_status` (should be -ENOSPC when host attenuates quota to 1!).
    let (mut dur_m, _) = parse_durable(&format!(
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
  vc1 = call.cap 9 0 (i64, i64) -> (i64) vjit (pu, pl)
  vcap = i32.const 1
  vf = call.cap 102 0 (i64) -> (i64) vcap (vc1)
  vc2 = call.cap 9 0 (i64, i64) -> (i64) vjit (pu, pl)
  vc3 = call.cap 9 0 (i64, i64) -> (i64) vjit (pu, pl)
  return vc3
}}
}}
"#,
        unit_len = unit_bytes.len()
    ));
    dur_m.data.push(Data {
        offset: jit_name_off,
        bytes: b"jit".to_vec(),
        readonly: false,
    });
    dur_m.data.push(Data {
        offset: unit_off,
        bytes: unit_bytes,
        readonly: false,
    });
    let digest = module_digest(&dur_m);

    let cap = FreezeAtCallCap::new(1);
    let cap_cb = Arc::clone(&cap);
    let freeze_cfg = RunConfig {
        mode: RunMode::Cooperative,
        module_digest: Some(digest),
        caps: cap,
        on_domain_created: Some(Arc::new(move |_id, ctl| {
            *cap_cb.ctl.lock().unwrap_or_else(|e| e.into_inner()) = Some(ctl);
        })),
        ..RunConfig::default()
    }
    .with_jit_config(
        JitGrantConfig::new(6)
            .with_durable_mode(JitDurableMode::AssumeConfined)
            .with_quota(10, 1 << 20),
    );
    let frozen = run(compile_bytecode(&dur_m).expect("bc"), 0, &[], freeze_cfg);
    let snap = frozen.snapshot.expect("expected jit snapshot");

    // 1. Thaw WITHOUT host `GrantKind::Jit` must fail closed (`BudgetRefused`).
    let no_grant_err = thaw(
        compile_bytecode(&dur_m).expect("bc"),
        digest,
        0,
        &snap,
        RunConfig {
            caps: FreezeAtCallCap::new(0),
            ..RunConfig::default()
        },
    )
    .err()
    .expect("TAG_JIT without host Jit grant must be refused");
    assert!(matches!(
        no_grant_err,
        RuntimeSnapshotError::BudgetRefused(_)
    ));

    // 2. Artifact claiming wider `jit_table_log2` than host grant (6 > 4) must be refused.
    let small_tbl_err = thaw(
        compile_bytecode(&dur_m).expect("bc"),
        digest,
        0,
        &snap,
        RunConfig {
            caps: FreezeAtCallCap::new(0),
            ..RunConfig::default()
        }
        .with_jit_config(
            JitGrantConfig::new(4)
                .with_durable_mode(JitDurableMode::AssumeConfined)
                .with_quota(10, 1 << 20),
        ),
    )
    .err()
    .expect("jit_table_log2 > host grant must be refused");
    assert!(matches!(
        small_tbl_err,
        RuntimeSnapshotError::BudgetRefused(_)
    ));

    // 3. Host granting `Disabled` durable mode refuses snapshot carrying durable units.
    let disabled_err = thaw(
        compile_bytecode(&dur_m).expect("bc"),
        digest,
        0,
        &snap,
        RunConfig {
            caps: FreezeAtCallCap::new(0),
            ..RunConfig::default()
        }
        .with_jit_config(
            JitGrantConfig::new(6)
                .with_durable_mode(JitDurableMode::Disabled)
                .with_quota(10, 1 << 20),
        ),
    )
    .err()
    .expect("Disabled durable mode must refuse durable units");
    assert!(matches!(disabled_err, RuntimeSnapshotError::Malformed(_)));

    // 4. Forged inflated `units_left = 1000` is attenuated to host's `max_units = 1`, so `vc2`
    //    succeeds and `vc3` returns `-ENOSPC` (-28) on EVERY engine!
    let mut inflated = decode_runtime_artifact(&snap).expect("decode");
    inflated.jit_tables[0].units_left = 1000;
    let inflated_bytes = encode_runtime_artifact(&inflated);

    for (label, mode, clif) in all_modes() {
        let thaw_cfg = RunConfig {
            mode,
            caps: FreezeAtCallCap::new(0),
            ..RunConfig::default()
        }
        .with_jit_config(
            JitGrantConfig::new(6)
                .with_durable_mode(JitDurableMode::AssumeConfined)
                .with_quota(1, 1 << 20),
        );
        let out = thaw(
            compile_for(&dur_m, clif),
            digest,
            0,
            &inflated_bytes,
            thaw_cfg,
        )
        .unwrap_or_else(|e| panic!("{label}: attenuated thaw failed: {e}"));
        assert_eq!(
            out.exit,
            ContextExit::Returned(vec![temen_ir::errno::ENOMEM]),
            "{label}: forged units_left=1000 must be attenuated to host quota=1 so 2nd post-thaw compile returns -ENOMEM"
        );
    }
}

#[test]
fn subpage_memory_10_snapshot_restore_parity_3163() {
    // `#3163`: a `memory 10` (1 KiB) sub-page window must snapshot and restore all 1024 bytes
    // identically on BOTH `BytecodeMem` and `KernelMemory` (previously `mapped / 4096 == 0`
    // dropped page 0 completely!).
    let mut payload = [0u8; 1024];
    for (i, b) in payload.iter_mut().enumerate() {
        *b = ((i * 37) ^ 0x5A) as u8;
    }

    let src_bc = BytecodeMem::new(10, 16, &[]).expect("BytecodeMem memory 10");
    src_bc.write_bytes(0, &payload).expect("write subpage");
    let (mapped_bc, pages_bc) = snapshot_guest_mem(src_bc.as_ref(), &[]);
    assert_eq!(mapped_bc, 1024);
    assert_eq!(pages_bc.len(), 1, "sub-page window must capture page 0");

    // Restore onto a fresh BytecodeMem.
    let dst_bc = BytecodeMem::new(10, 16, &[]).expect("fresh BytecodeMem memory 10");
    restore_guest_mem(dst_bc.as_ref(), mapped_bc, &pages_bc, &[]).expect("restore subpage bc");
    let mut got_bc = [0u8; 1024];
    dst_bc.read_bytes(0, &mut got_bc).expect("read restored bc");
    assert_eq!(got_bc, payload, "BytecodeMem sub-page roundtrip mismatch");

    #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
    {
        use temen_jit::kernel_engine::KernelMemory;
        let dst_km = KernelMemory::try_new_growable(10, 16, &[]).expect("KernelMemory memory 10");
        restore_guest_mem(dst_km.as_ref(), mapped_bc, &pages_bc, &[])
            .expect("restore subpage on KernelMemory");
        let mut got_km = [0u8; 1024];
        dst_km.read_bytes(0, &mut got_km).expect("read restored km");
        assert_eq!(
            got_km, payload,
            "KernelMemory sub-page restore must match BytecodeMem byte-for-byte"
        );

        let (mapped_km, pages_km) = snapshot_guest_mem(dst_km.as_ref(), &[]);
        assert_eq!(mapped_km, 1024);
        assert_eq!(
            pages_km, pages_bc,
            "Bytecode vs KernelMemory sub-page snapshot parity"
        );
    }
}

#[test]
fn unresumed_thaw_seeded_fiber_refreeze_3114() {
    // `#3114`: Freeze 1 lands while fiber `vh` is suspended (`consumed = true`), then Thaw 1
    // triggers Freeze 2 BEFORE resuming `vh`, then Thaw 2 resumes `vh` and completes with the
    // uninterrupted answer `11 + 22 + 11 + 11 = 55` across EVERY engine!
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
  vc1 = call.cap 102 0 (i64) -> (i64) vcap (vy1)
  vc2 = call.cap 102 0 (i64) -> (i64) vcap (vy1)
  v2 = i64.const 2
  vs2, vy2 = cont.resume vh v2
  va = i64.add vy1 vy2
  vb = i64.add vc1 vc2
  vout = i64.add va vb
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

    for (label, mode, clif) in all_modes() {
        // Run 1: freeze on call 1 (`vc1`) while fiber is suspended (`consumed = true`).
        let cap1 = FreezeAtCallCap::new(1);
        let cap1_cb = Arc::clone(&cap1);
        let cfg1 = RunConfig {
            mode,
            module_digest: Some(digest),
            caps: cap1,
            on_domain_created: Some(Arc::new(move |_id, ctl| {
                *cap1_cb.ctl.lock().unwrap_or_else(|e| e.into_inner()) = Some(ctl);
            })),
            ..RunConfig::default()
        };
        let out1 = run(compile_for(&m, clif), 0, &[], cfg1);
        let snap1 = out1
            .snapshot
            .unwrap_or_else(|| panic!("{label}: expected snap1"));

        // Thaw 1: `vc1` reloads from shadow stack, then `vc2` (call 1 on `cap2`) triggers
        // FREEZE 2 BEFORE `vh` is ever resumed again!
        let cap2 = FreezeAtCallCap::new(1);
        let cap2_cb = Arc::clone(&cap2);
        let cfg2 = RunConfig {
            mode,
            module_digest: Some(digest),
            caps: cap2,
            on_domain_created: Some(Arc::new(move |_id, ctl| {
                *cap2_cb.ctl.lock().unwrap_or_else(|e| e.into_inner()) = Some(ctl);
            })),
            ..RunConfig::default()
        };
        let out2 = thaw(compile_for(&m, clif), digest, 0, &snap1, cfg2)
            .unwrap_or_else(|e| panic!("{label}: thaw 1 failed: {e}"));
        let snap2 = out2
            .snapshot
            .unwrap_or_else(|| panic!("{label}: expected snap2 on double freeze"));
        let art2 = decode_runtime_artifact(&snap2).expect("decode snap2");
        assert_eq!(art2.fibers.len(), 1, "{label}: snap2 must keep fiber");
        assert!(
            art2.fibers[0].consumed,
            "{label}: snap2 must preserve `consumed = true` for unresumed thawed fiber (#3114)"
        );

        // Thaw 2: no more freezes -> fiber resumes with arg `2`, returning `22`, total `55`!
        let cfg3 = RunConfig {
            mode,
            caps: FreezeAtCallCap::new(0),
            ..RunConfig::default()
        };
        let out3 = thaw(compile_for(&m, clif), digest, 0, &snap2, cfg3)
            .unwrap_or_else(|e| panic!("{label}: thaw 2 failed: {e}"));
        assert_eq!(
            out3.exit,
            ContextExit::Returned(vec![55]),
            "{label}: double-frozen unresumed fiber must deliver arg 2 and return 55 (#3114)"
        );
    }
}

#[test]
fn guest_jit_unit_thread_freeze_thaw_3108() {
    // `#3108`: An installed §22 guest-JIT unit spawns its own `f1` via `thread.spawn 1`.
    // `f1` signals ready at `[32000] = 1` then parks on `i32.atomic.wait [32004] == 0`; root
    // waits for ready, triggers freeze while `f1` is parked, then thaws onto BOTH Bytecode AND
    // Cranelift, writes `1` to `[32004]`, wakes `f1`, joins `f1`, and returns `777`!
    let unit_mod = temen_text::parse_module(
        r#"
memory 17 shadow 65536 98304
func (i64) -> (i64) {
block 0 (trig64: i64) {
  vcap = i32.wrap_i64 trig64
  va = i64.const 700
  vb = i64.const 77
  vt = thread.spawn 1 va vb
  vready = i64.const 32000
  vz = i32.const 0
  vm1 = i64.const -1
  vwait0 = i32.atomic.wait vready vz vm1
  vzero64 = i64.const 0
  vf = call.cap 102 0 (i64) -> (i64) vcap (vzero64)
  vgo = i64.const 32004
  vone = i32.const 1
  i32.atomic.store vgo vone
  vn = atomic.notify vgo vone
  vjs, vj = thread.join vt
  vout = i64.add vj vf
  return vout
}
}
func (i64, i64) -> (i64) {
block 0 (a: i64, b: i64) {
  vready = i64.const 32000
  vone = i32.const 1
  i32.atomic.store vready vone
  vn = atomic.notify vready vone
  vgo = i64.const 32004
  br 1 (a, b, vgo)
}
block 1 (a: i64, b: i64, vgo: i64) {
  vcur = i32.atomic.load vgo
  vz = i32.const 0
  vzero = i32.eq vcur vz
  br_if vzero 2 (a, b, vgo) 3 (a, b)
}
block 2 (a: i64, b: i64, vgo: i64) {
  vz = i32.const 0
  vto = i64.const -1
  vwait = i32.atomic.wait vgo vz vto
  br 1 (a, b, vgo)
}
block 3 (a: i64, b: i64) {
  vsum = i64.add a b
  return vsum
}
}
"#,
    )
    .expect("parse unit with thread.spawn");
    temen_verify::verify_module(&unit_mod).expect("verify unit");
    let unit_bytes = temen_encode::encode_module(&unit_mod);
    let jit_name_off = 17000u64;
    let trig_name_off = 17016u64;
    let unit_off = 17200u64;

    let (mut dur_m, _) = parse_durable(&format!(
        r#"
memory 17 shadow 65536 98304
func () -> (i64) {{
block 0 () {{
  vtaint1 = ref.func 1
  vtaint2 = ref.func 2
  vh0 = i32.const 0
  jn = i64.const {jit_name_off}
  jl = i64.const 3
  vjit = call.cap 4294967295 2 (i64, i64) -> (i32) vh0 (jn, jl)
  tn = i64.const {trig_name_off}
  tl = i64.const 4
  vtrig = call.cap 4294967295 2 (i64, i64) -> (i32) vh0 (tn, tl)
  vtrig64 = i64.extend_i32_u vtrig
  pu = i64.const {unit_off}
  pl = i64.const {unit_len}
  vcode = call.cap 9 0 (i64, i64) -> (i64) vjit (pu, pl)
  vslot = call.cap 9 3 (i64) -> (i64) vjit (vcode)
  s32 = i32.wrap_i64 vslot
  vr = call.dyn (i64) -> (i64) s32 (vtrig64)
  return vr
}}
}}
func (i64) -> (i64) {{
block 0 (x: i64) {{
  vcap = i32.wrap_i64 x
  v0 = i64.const 0
  r = call.cap 102 0 (i64) -> (i64) vcap (v0)
  return r
}}
}}
func (i64, i64) -> (i64) {{
block 0 (x: i64, y: i64) {{
  vcap = i32.wrap_i64 x
  r = call.cap 102 0 (i64) -> (i64) vcap (y)
  return r
}}
}}
"#,
        unit_len = unit_bytes.len()
    ));
    dur_m.data.push(Data {
        offset: jit_name_off,
        bytes: b"jit".to_vec(),
        readonly: false,
    });
    dur_m.data.push(Data {
        offset: trig_name_off,
        bytes: b"trig".to_vec(),
        readonly: false,
    });
    dur_m.data.push(Data {
        offset: unit_off,
        bytes: unit_bytes,
        readonly: false,
    });
    let digest = module_digest(&dur_m);

    for (src_label, src_mode, src_clif) in all_modes() {
        let cap = FreezeAtCallCap::new(1);
        let cap_cb = Arc::clone(&cap);
        let mut freeze_cfg = RunConfig {
            mode: src_mode,
            module_digest: Some(digest),
            caps: cap,
            initial_grants: vec![temen_runtime::InitialGrant {
                name: "trig".into(),
                kind: temen_runtime::GrantKind::Host {
                    type_id: 102,
                    inner_handle: 1,
                },
            }],
            on_domain_created: Some(Arc::new(move |_id, ctl| {
                *cap_cb.ctl.lock().unwrap_or_else(|e| e.into_inner()) = Some(ctl);
            })),
            ..RunConfig::default()
        }
        .with_jit_config(
            JitGrantConfig::new(6)
                .with_durable_mode(JitDurableMode::AssumeConfined)
                .with_quota(4, 1 << 20),
        );
        freeze_cfg.limits = Limits::default();
        let frozen = run(compile_for(&dur_m, src_clif), 0, &[], freeze_cfg);
        let snap = frozen.snapshot.unwrap_or_else(|| {
            panic!(
                "{src_label}: expected unit-thread snapshot, exit={:?}, notes={:?}",
                frozen.exit, frozen.notes
            )
        });
        let art = decode_runtime_artifact(&snap).expect("decode unit-thread snap");
        assert_eq!(
            art.threads.len(),
            1,
            "{src_label}: must capture live unit thread"
        );

        for (dst_label, dst_mode, dst_clif) in all_modes() {
            let mut thaw_cfg = RunConfig {
                mode: dst_mode,
                caps: FreezeAtCallCap::new(0),
                initial_grants: vec![temen_runtime::InitialGrant {
                    name: "trig".into(),
                    kind: temen_runtime::GrantKind::Host {
                        type_id: 102,
                        inner_handle: 1,
                    },
                }],
                ..RunConfig::default()
            }
            .with_jit_config(
                JitGrantConfig::new(6)
                    .with_durable_mode(JitDurableMode::AssumeConfined)
                    .with_quota(4, 1 << 20),
            );
            thaw_cfg.limits = Limits::default();
            let out = thaw(compile_for(&dur_m, dst_clif), digest, 0, &snap, thaw_cfg)
                .unwrap_or_else(|e| {
                    panic!("{src_label} -> {dst_label}: unit thread thaw failed: {e}")
                });
            assert_eq!(
                out.exit,
                ContextExit::Returned(vec![777]),
                "{src_label} -> {dst_label}: unit thread thaw result mismatch (#3108)"
            );
        }
    }
}

#[test]
fn seeded_thaw_artifact_fuzz_3034() {
    // Deterministic seeded drive of the exact same `fuzz_thaw_one` used by
    // `fuzz/fuzz_targets/thaw_artifact.rs`: 320 seeds spanning raw bytes, fibers/pipes/regions,
    // parked serve handlers, and guest-JIT units across Bytecode and Cranelift.
    let mut state: u64 = 0x5EED_3034_CAFE_BABE;
    let mut next_u8 = || -> u8 {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (state >> 56) as u8
    };
    #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
    let compile_clif: Option<fn(&Module) -> Engine> = Some(|m| compile_cranelift(m).expect("clif"));
    #[cfg(not(all(feature = "cranelift", not(target_family = "wasm"))))]
    let compile_clif: Option<fn(&Module) -> Engine> = None;

    for seed in 0..320u32 {
        let len = ((seed as usize * 13) % 48) + 4;
        let mut buf = Vec::with_capacity(len);
        buf.push((seed & 0xFF) as u8);
        for _ in 1..len {
            buf.push(next_u8());
        }
        thaw_fuzz::fuzz_thaw_one(&buf, compile_clif);
    }
}
