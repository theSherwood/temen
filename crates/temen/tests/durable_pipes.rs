//! #1680 — **pipes inside the cut ride a freeze** (DURABILITY §4, "the cut and its boundary").
//!
//! A pipe whose every end is held inside the frozen domain tree is plain data: a byte FIFO and its
//! open-end counts. Until #1680 any live pipe end made a domain unfreezable.
//!
//! The root holds both ends (the host grants it a pipe): it writes `"hi"` through the write end, runs
//! a loop the freeze lands in, then reads two bytes from the read end. The cut falls with the bytes
//! in the pipe, so the artifact must carry the FIFO and both ends, and the thaw reads the bytes the
//! frozen run wrote.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use temen_durable::{init_durable_window, transform_module_assume_confined};
use temen_ir::{handles, Module};
use temen_kernel::{CapOutcome, ContextExit, ContextId, DomainControl, DomainId, GuestMem};
use temen_runtime::{
    compile_bytecode, compile_cranelift, decode_runtime_artifact, module_digest, run,
    thaw_with_args, CapHandler, DurableHandleKind, GrantKind, InitialGrant, RunConfig, RunMode,
};
use temen_snapshot::runtime::encode_runtime_artifact;

const SIZE_LOG2: u8 = 18;
const WINDOW: usize = 1 << SIZE_LOG2;
const TEST_ARENA: temen_ir::durable_abi::ShadowArena =
    temen_ir::durable_abi::ShadowArena::new(16448, 65536);

/// The root `(read_end, write_end)`: write `"hi"` through the write end, invoke a host cap where
/// the freeze lands, count to 10 on a back-edge, then read 2 bytes from the read end into 70200
/// and return `n·65536 + byte0·256 + byte1`.
const SRC: &str = "memory 18 shadow 16448 65536
func (i32, i32) -> (i64) {
block 0 (vread: i32, vwrite: i32) {
  a0 = i64.const 70000
  ch = i32.const 104
  i32.store8 a0 ch
  a1 = i64.const 70001
  ci = i32.const 105
  i32.store8 a1 ci
  vlen = i64.const 2
  vw = call.cap 0 1 (i64, i64) -> (i64) vwrite (a0, vlen)
  vcap = i32.const 99
  vtick = call.cap 100 0 () -> (i64) vcap ()
  vi0 = i64.const 0
  br 1(vread, vi0)
}
block 1 (vr1: i32, vi: i64) {
  vone = i64.const 1
  vi2 = i64.add vi vone
  vlim = i64.const 10
  vmore = i64.lt_u vi2 vlim
  br_if vmore 1(vr1, vi2) 2(vr1)
}
block 2 (vr2: i32) {
  vbuf = i64.const 70200
  vlen2 = i64.const 2
  vrd = call.cap 0 0 (i64, i64) -> (i64) vr2 (vbuf, vlen2)
  vb0 = i32.load8_u vbuf
  vbuf1 = i64.const 70201
  vb1 = i32.load8_u vbuf1
  k256 = i32.const 256
  k65536 = i32.const 65536
  vrdi = i32.wrap_i64 vrd
  t0 = i32.mul vrdi k65536
  t1 = i32.mul vb0 k256
  t2 = i32.add t0 t1
  t3 = i32.add t2 vb1
  vresult = i64.extend_i32_u t3
  return vresult
  }
}
";

/// `2·65536 + 'h'·256 + 'i'`: the root read both bytes it wrote.
const READ_HI: i64 = 2 * 65536 + 104 * 256 + 105;

struct FreezeOnTick {
    ctl: Mutex<Option<DomainControl>>,
    freeze: AtomicBool,
}

impl CapHandler for FreezeOnTick {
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
        if self.freeze.swap(false, Ordering::AcqRel) {
            if let Some(ref ctl) = *self.ctl.lock().unwrap() {
                ctl.trigger_freeze();
            }
        }
        CapOutcome::Ready(vec![0])
    }
}

fn instrumented() -> Module {
    let m = temen_text::parse_module(SRC).expect("parse");
    let inst = transform_module_assume_confined(&m).expect("transform");
    temen_verify::verify_module(&inst).expect("verify");
    inst
}

fn pipe_cfg(mode: RunMode, digest: [u8; 32], win: Vec<u8>, freeze: bool) -> RunConfig {
    let cap = Arc::new(FreezeOnTick {
        ctl: Mutex::new(None),
        freeze: AtomicBool::new(freeze),
    });
    let cap_cb = Arc::clone(&cap);
    RunConfig {
        mode,
        reserved_size_log2: Some(SIZE_LOG2),
        init_mem: Some(win),
        module_digest: Some(digest),
        caps: cap,
        on_domain_created: Some(Arc::new(move |_id, ctl| {
            *cap_cb.ctl.lock().unwrap() = Some(ctl);
        })),
        initial_grants: vec![
            InitialGrant {
                name: "pr".into(),
                kind: GrantKind::PipeEnd {
                    pipe_group: 1,
                    is_write: false,
                    cap: 0,
                },
            },
            InitialGrant {
                name: "pw".into(),
                kind: GrantKind::PipeEnd {
                    pipe_group: 1,
                    is_write: true,
                    cap: 0,
                },
            },
        ],
        ..RunConfig::default()
    }
}

/// **Freeze a root holding a pipe with bytes in it, through the runtime snapshot codec.** The
/// artifact carries the pipe (the `"hi"` written before the cut) and both its ends; a canonical
/// re-encode is byte-identical; and thawing on both Bytecode and Cranelift reads the bytes,
/// reproducing the uninterrupted run.
#[test]
fn a_pipe_with_bytes_in_it_rides_the_codec() {
    let m = instrumented();
    let digest = module_digest(&m);
    let args = [
        handles::pack(0, 1) as i32 as i64,
        handles::pack(1, 1) as i32 as i64,
    ];
    let bc = compile_bytecode(&m).expect("compile bytecode");
    let jit = compile_cranelift(&m).expect("compile cranelift");

    // Control: uninterrupted run on both engines.
    for (label, eng, mode) in [
        ("bytecode", bc.clone(), RunMode::Cooperative),
        ("cranelift", jit.clone(), RunMode::Parallel),
    ] {
        let out = run(
            eng,
            0,
            &args,
            pipe_cfg(mode, digest, init_durable_window(WINDOW, TEST_ARENA), false),
        );
        assert_eq!(
            out.exit,
            ContextExit::Returned(vec![READ_HI]),
            "{label}: uninterrupted run"
        );
        assert!(
            out.snapshot.is_none(),
            "{label}: uninterrupted has no snapshot"
        );
    }

    // Freeze on both engines (host-triggered after writing "hi") and cross-thaw onto both engines.
    let mut artifacts = Vec::new();
    for (from_label, eng, mode) in [
        ("bytecode", bc.clone(), RunMode::Cooperative),
        ("cranelift", jit.clone(), RunMode::Parallel),
    ] {
        let win = init_durable_window(WINDOW, TEST_ARENA);
        let out = run(eng, 0, &args, pipe_cfg(mode, digest, win, true));
        assert!(
            matches!(out.exit, ContextExit::Returned(_)),
            "{from_label}: freeze unwinds cleanly, got {:?}",
            out.exit
        );
        let artifact = out
            .snapshot
            .unwrap_or_else(|| panic!("{from_label}: expected pipe freeze snapshot"));
        let decoded = decode_runtime_artifact(&artifact).expect("decode artifact");
        assert_eq!(decoded.pipes.len(), 1, "{from_label}: one pipe in the cut");
        assert_eq!(
            decoded.pipes[0].buffered, b"hi",
            "{from_label}: buffered pipe bytes ride the artifact"
        );
        let ends = decoded
            .handles
            .iter()
            .filter(|h| matches!(h.kind, DurableHandleKind::PipeEnd { .. }))
            .count();
        assert_eq!(
            ends, 2,
            "{from_label}: both pipe ends ride the root's table"
        );
        assert_eq!(
            encode_runtime_artifact(&decoded),
            artifact,
            "{from_label}: canonical re-encode is byte-identical"
        );

        for (to_label, to_eng, to_mode) in [
            ("bytecode", bc.clone(), RunMode::Cooperative),
            ("cranelift", jit.clone(), RunMode::Parallel),
        ] {
            let thaw_cfg = RunConfig {
                mode: to_mode,
                reserved_size_log2: Some(SIZE_LOG2),
                module_digest: Some(digest),
                caps: Arc::new(FreezeOnTick {
                    ctl: Mutex::new(None),
                    freeze: AtomicBool::new(false),
                }),
                ..RunConfig::default()
            };
            let thawed = thaw_with_args(to_eng, digest, 0, &args, &artifact, thaw_cfg)
                .expect("thaw restores the pipe and resumes");
            assert_eq!(
                thawed.exit,
                ContextExit::Returned(vec![READ_HI]),
                "{from_label} -> {to_label}: the thaw reads the bytes written before the cut"
            );
        }
        artifacts.push(artifact);
    }
    assert_eq!(
        artifacts[0], artifacts[1],
        "bytecode and Cranelift produce byte-identical pipe freeze artifacts"
    );
}
