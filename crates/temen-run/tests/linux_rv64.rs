//! Native Cranelift JIT & Bytecode verification of `browser/web/assets/linux_rv64.temen`
//! (`#3549`): boots the RV64GC Sv39 graphical guest, verifies `virtio-gpu` framebuffer presentation
//! on both engines, freezes a canonical `v66` snapshot via `DomainSession::freeze_idle`, and thaws
//! it on `Engine::Bytecode` with bit-identical post-thaw continuation.

use std::sync::{Arc, Mutex};

use temen_ir::cap_id;
use temen_kernel::{CapOutcome, ContextExit, ContextId, DomainId};
use temen_runtime::{
    compile_bytecode, compile_cranelift, CapHandler, DomainSession, GrantKind, GuestMem,
    InitialGrant, RunConfig, RunMode, StdPowerbox, STD_HANDLE_EXIT, STD_HANDLE_STDERR,
    STD_HANDLE_STDIN, STD_HANDLE_STDOUT,
};

const HANDLE_DISPLAY: i32 = 100;
const HANDLE_KEYBOARD: i32 = 101;
const HANDLE_MOUSE: i32 = 102;
const HANDLE_FS: i32 = 103;
const HANDLE_CLOCK: i32 = 104;
const TYPE_DISPLAY: u32 = cap_id::GUEST_IMPL_BASE;
const TYPE_INPUT: u32 = cap_id::GUEST_IMPL_BASE;
const TYPE_FS: u32 = cap_id::GUEST_IMPL_BASE;

type FrameLog = Arc<Mutex<Vec<(u32, u32, Vec<u8>)>>>;

struct Rv64CapBridge {
    pb: Arc<StdPowerbox>,
    frames: FrameLog,
}

impl CapHandler for Rv64CapBridge {
    fn call(
        &self,
        domain: DomainId,
        ctx: ContextId,
        handle: i32,
        type_id: u32,
        op: u32,
        args: &[i64],
        mem: Option<&dyn GuestMem>,
    ) -> CapOutcome {
        match handle {
            HANDLE_DISPLAY => {
                if op == 0 && args.len() >= 3 {
                    let ptr = args[0] as u64;
                    let w = args[1] as u32;
                    let h = args[2] as u32;
                    let len = (w as u64).saturating_mul(h as u64).saturating_mul(4);
                    if let Some(m) = mem {
                        if let Ok(buf) = m.read_vec(ptr, len) {
                            self.frames.lock().unwrap().push((w, h, buf));
                            return CapOutcome::Ready(vec![0]);
                        }
                    }
                }
                CapOutcome::Ready(vec![-1])
            }
            HANDLE_CLOCK => CapOutcome::Ready(vec![1_750_000_000_000_000_000]),
            HANDLE_KEYBOARD | HANDLE_MOUSE | HANDLE_FS => CapOutcome::Ready(vec![-1]),
            _ => self.pb.call(domain, ctx, handle, type_id, op, args, mem),
        }
    }
}

fn make_cfg(frames: FrameLog) -> (RunConfig, Arc<StdPowerbox>) {
    let pb = StdPowerbox::new(Vec::new());
    pb.set_stepping_clock_ns(1_750_000_000_000_000_000, 1_000);
    let bridge = Arc::new(Rv64CapBridge {
        pb: Arc::clone(&pb),
        frames,
    });
    let mut cfg = RunConfig {
        mode: RunMode::Cooperative,
        reserved_size_log2: Some(temen_ir::DEFAULT_RESERVED_LOG2),
        caps: bridge,
        ..RunConfig::default()
    };
    cfg.limits.fuel = 200_000_000;
    cfg.limits.mem = 256 * 1024 * 1024;
    cfg.initial_grants = vec![
        InitialGrant {
            name: "stdout".into(),
            kind: GrantKind::Host {
                type_id: cap_id::STREAM,
                inner_handle: STD_HANDLE_STDOUT,
            },
        },
        InitialGrant {
            name: "stdin".into(),
            kind: GrantKind::Host {
                type_id: cap_id::STREAM,
                inner_handle: STD_HANDLE_STDIN,
            },
        },
        InitialGrant {
            name: "stderr".into(),
            kind: GrantKind::Host {
                type_id: cap_id::STREAM,
                inner_handle: STD_HANDLE_STDERR,
            },
        },
        InitialGrant {
            name: "exit".into(),
            kind: GrantKind::Host {
                type_id: cap_id::EXIT,
                inner_handle: STD_HANDLE_EXIT,
            },
        },
        InitialGrant {
            name: "clock".into(),
            kind: GrantKind::Host {
                type_id: cap_id::GUEST_IMPL_BASE,
                inner_handle: HANDLE_CLOCK,
            },
        },
        InitialGrant {
            name: "display".into(),
            kind: GrantKind::Host {
                type_id: TYPE_DISPLAY,
                inner_handle: HANDLE_DISPLAY,
            },
        },
        InitialGrant {
            name: "keyboard".into(),
            kind: GrantKind::Host {
                type_id: TYPE_INPUT,
                inner_handle: HANDLE_KEYBOARD,
            },
        },
        InitialGrant {
            name: "mouse".into(),
            kind: GrantKind::Host {
                type_id: TYPE_INPUT,
                inner_handle: HANDLE_MOUSE,
            },
        },
        InitialGrant {
            name: "fs".into(),
            kind: GrantKind::Host {
                type_id: TYPE_FS,
                inner_handle: HANDLE_FS,
            },
        },
        InitialGrant {
            name: "memory".into(),
            kind: GrantKind::AddressSpace {
                base: 0,
                size: u64::MAX,
            },
        },
        InitialGrant {
            name: "addrspace".into(),
            kind: GrantKind::AddressSpace {
                base: 0,
                size: u64::MAX,
            },
        },
    ];
    (cfg, pb)
}

#[test]
fn linux_rv64_runs_and_freezes_v66_identically_on_cranelift_and_bytecode() {
    let raw = include_bytes!("../../../browser/web/assets/linux_rv64.temen");
    let module = temen_encode::decode_module(raw).expect("decode linux_rv64.temen");
    let entry_sp = temen_ir::powerbox_entry_sp(&module) as i64;

    // 1. Run on Cranelift JIT: boot (`_start` -> `main`), step tick 1, freeze canonical v66!
    let frames_jit = Arc::new(Mutex::new(Vec::new()));
    let (cfg_jit, pb_jit) = make_cfg(Arc::clone(&frames_jit));
    let eng_jit = compile_cranelift(&module).expect("compile cranelift");
    let mut sess_jit = DomainSession::new(eng_jit, cfg_jit).expect("new cranelift session");

    let boot_out = sess_jit.call_func(0, &[]);
    assert!(
        matches!(boot_out.exit, ContextExit::Returned(_)),
        "expected clean _start boot, got {:?}",
        boot_out.exit
    );
    assert!(
        String::from_utf8_lossy(&pb_jit.stdout()).contains("TEMEN-RV64-SV39"),
        "expected RV64 Sv39 boot banner on Cranelift"
    );

    let tick1 = sess_jit
        .call_export("tick", &[entry_sp])
        .expect("tick 1 on cranelift");
    assert!(
        matches!(tick1.exit, ContextExit::Returned(ref v) if v.as_slice() == [0]),
        "tick 1 exit: {:?}",
        tick1.exit
    );
    assert!(
        !frames_jit.lock().unwrap().is_empty(),
        "virtio-gpu presented frames on Cranelift"
    );

    // Freeze canonical v66 snapshot from Cranelift JIT!
    let snap = sess_jit
        .freeze_idle()
        .expect("canonical v66 freeze from Cranelift");

    // Step tick 2 on live Cranelift session.
    frames_jit.lock().unwrap().clear();
    let tick2 = sess_jit
        .call_export("tick", &[entry_sp])
        .expect("tick 2 on cranelift");
    assert!(matches!(tick2.exit, ContextExit::Returned(ref v) if v.as_slice() == [0]));
    let jit_next_frame = frames_jit
        .lock()
        .unwrap()
        .last()
        .expect("frame after tick 2")
        .clone();
    assert_eq!((jit_next_frame.0, jit_next_frame.1), (160, 120));

    // 2. Thaw the Cranelift-frozen v66 snapshot onto Bytecode engine -> prove bit-exact mobility!
    let art = temen_snapshot::runtime::decode_runtime_artifact(&snap).expect("decode v66 artifact");
    let frames_bc = Arc::new(Mutex::new(Vec::new()));
    let (cfg_bc, _) = make_cfg(Arc::clone(&frames_bc));
    let eng_bc = compile_bytecode(&module).expect("compile bytecode");
    let mut sess_bc =
        DomainSession::from_artifact(eng_bc, &art, cfg_bc).expect("thaw Cranelift v66 on Bytecode");
    let tick2_bc = sess_bc
        .call_export("tick", &[entry_sp])
        .expect("tick 2 on thawed bytecode");
    assert!(matches!(tick2_bc.exit, ContextExit::Returned(ref v) if v.as_slice() == [0]));
    let bc_next_frame = frames_bc
        .lock()
        .unwrap()
        .last()
        .expect("frame after thawed bytecode tick")
        .clone();
    assert_eq!(
        jit_next_frame, bc_next_frame,
        "Cranelift-frozen linux_rv64 v66 snapshot thawed on Bytecode produced bit-identical virtio-gpu pixels"
    );
}
