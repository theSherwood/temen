//! #816 Slice C oracle (invariant 14, **durability axis**, cross-host leg): a durability-instrumented
//! guest that **`vm_map`-grows** its window past its declared size, **freezes mid-run** at a clock
//! unwind point, is serialized through the §12 runtime snapshot codec, **restored on a fresh
//! runtime**, and **resumes to completion** — with the grown-page content surviving the whole
//! freeze→serialize→restore→thaw cross-host round-trip on both Bytecode and Cranelift.
//!
//! Freeze point: the guest self-flips the state word to `UNWINDING` just before the **clock** call,
//! so the grow + marker store complete first and the unwind lands at the clock. The grow (`vm_map`)
//! is an earlier resume point, so on thaw the growth is **not** re-issued — the grown pages can only
//! be present because they rode the snapshot artifact.

use temen_durable::{init_durable_window, transform_module_assume_confined};
use temen_ir::{cap_id, handles, Memory, Module};
use temen_kernel::ContextExit;
use temen_runtime::{
    compile_bytecode, compile_cranelift, decode_runtime_artifact, module_digest, run,
    thaw_with_args, GrantKind, InitialGrant, RunConfig, RunMode, StdPowerbox, STD_HANDLE_CLOCK,
};
use temen_snapshot::runtime::PageSnapState;
use temen_snapshot::PAGE;

/// The arena every durable test module declares: the pre-#1503 fixed placement `[guard+64, 1<<16)`.
const TEST_ARENA: temen_ir::durable_abi::ShadowArena =
    temen_ir::durable_abi::ShadowArena::new(16448, 65536);

const SIZE_LOG2: u8 = 17; // 128 KiB declared window (64 KiB durable reserve + guest-usable above it)
const RESERVED_LOG2: u8 = 20; // 1 MiB mask domain the guest grows within
const WINDOW: usize = 1 << SIZE_LOG2;
const GROW_OFF: u64 = 1 << SIZE_LOG2; // grow starts exactly at the declared window's end (128 KiB)
const GROW_LEN: u64 = 64 * 1024; // [128 KiB, 192 KiB) — the grown tail, above the declared window
const MARK_ADDR: u64 = GROW_OFF + 3 * PAGE as u64 + 7; // a byte inside a grown page
const MARK_VAL: i64 = 77;
const FREEZE_CLOCK: i64 = 42; // captured at freeze; replayed (not re-issued) on thaw
const THAW_CLOCK: i64 = 9999; // deliberately different — a re-issue instead of a replay would show it

struct FreezeOnClock {
    inner: std::sync::Arc<StdPowerbox>,
    ctl: std::sync::Mutex<Option<temen_kernel::DomainControl>>,
    freeze: std::sync::atomic::AtomicBool,
}

impl temen_runtime::CapHandler for FreezeOnClock {
    fn call(
        &self,
        domain: temen_kernel::DomainId,
        ctx: temen_kernel::ContextId,
        handle: i32,
        type_id: u32,
        op: u32,
        args: &[i64],
        mem: Option<&dyn temen_kernel::GuestMem>,
    ) -> temen_kernel::CapOutcome {
        if type_id == cap_id::CLOCK && self.freeze.swap(false, std::sync::atomic::Ordering::AcqRel)
        {
            if let Some(ref ctl) = *self.ctl.lock().unwrap() {
                ctl.trigger_freeze();
            }
        }
        self.inner.call(domain, ctx, handle, type_id, op, args, mem)
    }

    fn call_ex(
        &self,
        domain: temen_kernel::DomainId,
        ctx: temen_kernel::ContextId,
        handle: i32,
        type_id: u32,
        op: u32,
        args: &[i64],
        mem: Option<&dyn temen_kernel::GuestMem>,
    ) -> temen_runtime::CapResult {
        if type_id == cap_id::CLOCK && self.freeze.swap(false, std::sync::atomic::Ordering::AcqRel)
        {
            if let Some(ref ctl) = *self.ctl.lock().unwrap() {
                ctl.trigger_freeze();
            }
        }
        self.inner
            .call_ex(domain, ctx, handle, type_id, op, args, mem)
    }
}

fn guest_src() -> String {
    format!(
        "func (i32, i32) -> (i64) {{\n\
block 0 (v0: i32, v1: i32) {{\n\
  voff = i64.const {grow_off}\n\
  vlen = i64.const {grow_len}\n\
  vprot = i32.const 3\n\
  vg = call.cap 3 0 (i64, i64, i32) -> (i64) v0 (voff, vlen, vprot)\n\
  vaddr = i64.const {mark_addr}\n\
  vmark = i64.const {mark_val}\n\
  i64.store vaddr vmark\n\
  vz = i32.const 0\n\
  vc = call.cap 2 0 (i32) -> (i64) v1 (vz)\n\
  vld = i64.load vaddr\n\
  vsum = i64.add vc vld\n\
  return vsum\n\
  }}\n\
}}\n",
        grow_off = GROW_OFF,
        grow_len = GROW_LEN,
        mark_addr = MARK_ADDR,
        mark_val = MARK_VAL,
    )
}

fn instrument() -> Module {
    let mut m = temen_text::parse_module(&guest_src()).expect("parse");
    m.memory = Some(Memory {
        size_log2: SIZE_LOG2,
        shadow: Some(TEST_ARENA),
    });
    let inst = transform_module_assume_confined(&m).expect("confined transform");
    temen_verify::verify_module(&inst).expect("instrumented IR must verify");
    inst
}

#[test]
fn a_grown_durable_guest_survives_freeze_serialize_restore_resume() {
    let freezable = instrument();
    let digest = module_digest(&freezable);

    // Grant Clock at slot 0 (re-provided by embedder on thaw) and AddressSpace at slot 1 (restored
    // from `art.handles` on thaw without re-granting).
    let clk_h = handles::pack(0, 1) as i32 as i64;
    let space_h = handles::pack(1, 1) as i32 as i64;
    let args = [space_h, clk_h];

    let make_fresh_cfg = |mode: RunMode, clock_v: i64, dig: Option<[u8; 32]>, freeze: bool| {
        let inner = StdPowerbox::new(Vec::new());
        inner.set_stepping_clock_ns(clock_v, 1);
        let pb = std::sync::Arc::new(FreezeOnClock {
            inner,
            ctl: std::sync::Mutex::new(None),
            freeze: std::sync::atomic::AtomicBool::new(freeze),
        });
        let pb_cb = std::sync::Arc::clone(&pb);
        RunConfig {
            mode,
            reserved_size_log2: Some(RESERVED_LOG2),
            init_mem: Some(init_durable_window(WINDOW, TEST_ARENA)),
            module_digest: dig,
            caps: pb,
            on_domain_created: Some(std::sync::Arc::new(move |_id, ctl| {
                *pb_cb.ctl.lock().unwrap() = Some(ctl);
            })),
            initial_grants: vec![
                InitialGrant {
                    name: "clock".into(),
                    kind: GrantKind::Host {
                        type_id: cap_id::CLOCK,
                        inner_handle: STD_HANDLE_CLOCK,
                    },
                },
                InitialGrant {
                    name: "memory".into(),
                    kind: GrantKind::AddressSpace {
                        base: 0,
                        size: u64::MAX,
                    },
                },
            ],
            ..RunConfig::default()
        }
    };

    let bc_freezable = compile_bytecode(&freezable).expect("bytecode freezable");
    let jit_freezable = compile_cranelift(&freezable).expect("cranelift freezable");

    // Baseline: the uninterrupted oracle run. 42 + grown-page marker 77 = 119.
    for (label, eng, mode) in [
        ("bytecode", bc_freezable.clone(), RunMode::Cooperative),
        ("cranelift", jit_freezable.clone(), RunMode::Parallel),
    ] {
        let out = run(
            eng,
            0,
            &args,
            make_fresh_cfg(mode, FREEZE_CLOCK, None, false),
        );
        assert_eq!(
            out.exit,
            ContextExit::Returned(vec![119]),
            "{label}: 42 + grown-page marker 77"
        );
    }

    let mark_page_idx = MARK_ADDR / PAGE as u64;
    assert!(
        (mark_page_idx as usize) >= WINDOW / PAGE,
        "marker is in the grown tail"
    );

    // Phase 1 — freeze mid-run on both engines and inspect the serialized grown artifact.
    for (from_label, from_eng, from_mode) in [
        ("bytecode", bc_freezable.clone(), RunMode::Cooperative),
        ("cranelift", jit_freezable.clone(), RunMode::Parallel),
    ] {
        let out = run(
            from_eng,
            0,
            &args,
            make_fresh_cfg(from_mode, FREEZE_CLOCK, Some(digest), true),
        );
        assert!(
            matches!(out.exit, ContextExit::Returned(_)),
            "{from_label}: freeze run does not trap, got {:?}",
            out.exit
        );
        let art_bytes = out
            .snapshot
            .expect("freeze grown durable domain to canonical snapshot");
        let art = decode_runtime_artifact(&art_bytes).expect("decode grown snapshot");
        assert_eq!(
            art.reserved_log2, RESERVED_LOG2,
            "{from_label}: the mask domain survives the codec"
        );
        let grown_page = art
            .pages
            .iter()
            .find(|p| p.page_idx == mark_page_idx)
            .expect("the grown page was captured");
        match &grown_page.state {
            PageSnapState::ReadWrite(Some(bytes)) => {
                assert_eq!(
                    bytes[MARK_ADDR as usize % PAGE],
                    MARK_VAL.to_le_bytes()[0],
                    "{from_label}: marker captured in the grown page at freeze"
                );
            }
            other => panic!("{from_label}: expected grown page Rw with bytes, got {other:?}"),
        }

        // Phase 2 — cross-thaw onto BOTH Bytecode and Cranelift with a DIFFERENT clock value:
        // a correct replay reproduces 42 + 77 = 119; a re-issue would consume THAW_CLOCK (9999).
        for (to_label, to_eng, to_mode) in [
            ("bytecode", bc_freezable.clone(), RunMode::Cooperative),
            ("cranelift", jit_freezable.clone(), RunMode::Parallel),
        ] {
            let pb = StdPowerbox::new(Vec::new());
            pb.set_stepping_clock_ns(THAW_CLOCK, 1);
            let thaw_cfg = RunConfig {
                mode: to_mode,
                reserved_size_log2: Some(RESERVED_LOG2),
                module_digest: Some(digest),
                caps: pb,
                // Only host-side Clock is re-supplied; AddressSpace is restored from `art.handles`.
                initial_grants: vec![InitialGrant {
                    name: "clock".into(),
                    kind: GrantKind::Host {
                        type_id: cap_id::CLOCK,
                        inner_handle: STD_HANDLE_CLOCK,
                    },
                }],
                ..RunConfig::default()
            };
            let thawed = thaw_with_args(to_eng, digest, 0, &args, &art_bytes, thaw_cfg)
                .expect("resume restores grown pages and completes");
            assert_eq!(
                thawed.exit,
                ContextExit::Returned(vec![119]),
                "{from_label} -> {to_label}: clock replayed (42, not 9999) + grown-page marker 77 reloaded"
            );
        }
    }
}
