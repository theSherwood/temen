//! #1826 — a host call that would block parks and runs again on **every** run, not only in a
//! process tree: a pipe read waits for a sibling's write, a pipe write for a sibling's drain. A
//! park nothing could ever end is the deadlock verdict, `ThreadFault`: a blocking stdin read with
//! nothing able to feed it traps `ThreadFault`.
#![cfg(any(
    all(unix, target_arch = "x86_64"),
    all(unix, target_arch = "aarch64"),
    all(windows, target_arch = "x86_64")
))]

use std::sync::Arc;

use temen_ir::{cap_id, handles};
use temen_kernel::{ContextExit, Trap};
use temen_runtime::{
    compile_bytecode, compile_cranelift, run, CapHandler, GrantKind, InitialGrant, RunConfig,
    RunMode, StdPowerbox, STD_HANDLE_STDIN,
};

fn run_pipe(src: &str, cranelift: bool, mode: RunMode) -> ContextExit {
    let m = temen_text::parse_module(src).expect("parse");
    temen_verify::verify_module(&m).expect("verify");
    let engine = if cranelift {
        compile_cranelift(&m).expect("compile cranelift")
    } else {
        compile_bytecode(&m).expect("compile bytecode")
    };
    let w = handles::pack(0, 1) as i32 as i64;
    let r = handles::pack(1, 1) as i32 as i64;
    let cfg = RunConfig {
        mode,
        initial_grants: vec![
            InitialGrant {
                name: "w".into(),
                kind: GrantKind::PipeEnd {
                    pipe_group: 1,
                    is_write: true,
                    cap: 0,
                },
            },
            InitialGrant {
                name: "r".into(),
                kind: GrantKind::PipeEnd {
                    pipe_group: 1,
                    is_write: false,
                    cap: 0,
                },
            },
        ],
        ..RunConfig::default()
    };
    run(engine, 0, &[r, w], cfg).exit
}

/// The sibling every pipe case spawns: it spins long enough that the root reaches its park first,
/// then does the case's op with the pipe end it was handed, and returns 7.
fn with_sibling(root: &str, sibling_op: &str) -> String {
    format!(
        r#"
memory 17
func (i32, i32) -> (i64) {{
block 0 (vr: i32, vw: i32) {{
{root}
  }}
}}
func (i64, i64) -> (i64) {{
block 0 (vsp: i64, varg: i64) {{
  vi0 = i64.const 0
  br 1(varg, vi0)
}}
block 1 (va: i64, vi: i64) {{
  vone = i64.const 1
  vi2 = i64.add vi vone
  vlim = i64.const 2000000
  vmore = i64.ne vi2 vlim
  br_if vmore 1(va, vi2) 2(va)
}}
block 2 (vend: i64) {{
  vh = i32.wrap_i64 vend
{sibling_op}
  vr = i64.const 7
  return vr
  }}
}}
"#
    )
}

/// A pipe read of an empty pipe whose write end a spinning sibling holds: it waits for the write,
/// `1000·1 + 'x' + 7`.
#[test]
fn a_pipe_read_waits_for_a_siblings_write() {
    let src = with_sibling(
        "  vz = i64.const 0
  vw64 = i64.extend_i32_u vw
  vt = thread.spawn 1 vz vw64
  vbuf = i64.const 66100
  vlen = i64.const 1
  vn = call.cap 0 0 (i64, i64) -> (i64) vr (vbuf, vlen)
  vj_st, vj = thread.join vt
  vk = i64.const 1000
  vnk = i64.mul vn vk
  vb = i32.load8_u vbuf
  vb64 = i64.extend_i32_u vb
  vs = i64.add vnk vb64
  vres = i64.add vs vj
  return vres",
        "  vbuf = i64.const 66200
  vx = i32.const 120
  i32.store8 vbuf vx
  vlen = i64.const 1
  vn = call.cap 0 1 (i64, i64) -> (i64) vh (vbuf, vlen)",
    );
    let want = ContextExit::Returned(vec![1000 + i64::from(b'x') + 7]);
    assert_eq!(run_pipe(&src, false, RunMode::Cooperative), want, "bc coop");
    assert_eq!(run_pipe(&src, false, RunMode::Parallel), want, "bc par");
    assert_eq!(run_pipe(&src, true, RunMode::Parallel), want, "jit");
}

/// A pipe write to a full pipe (its capacity is the guest's whole 64 KiB) whose read end a spinning
/// sibling drains: it waits for the drain, `1000·1 + 7`, the second write's count.
#[test]
fn a_pipe_write_waits_for_a_siblings_drain() {
    let src = with_sibling(
        "  vz = i64.const 0
  vr64 = i64.extend_i32_u vr
  vt = thread.spawn 1 vz vr64
  vbuf = i64.const 65536
  vcap = i64.const 65536
  vfill = call.cap 0 1 (i64, i64) -> (i64) vw (vbuf, vcap)
  vone = i64.const 1
  vn = call.cap 0 1 (i64, i64) -> (i64) vw (vbuf, vone)
  vj_st, vj = thread.join vt
  vk = i64.const 1000
  vnk = i64.mul vn vk
  vres = i64.add vnk vj
  return vres",
        "  vbuf = i64.const 65536
  vcap = i64.const 65536
  vn = call.cap 0 0 (i64, i64) -> (i64) vh (vbuf, vcap)",
    );
    let want = ContextExit::Returned(vec![1007]);
    assert_eq!(run_pipe(&src, false, RunMode::Cooperative), want, "bc coop");
    assert_eq!(run_pipe(&src, false, RunMode::Parallel), want, "bc par");
    assert_eq!(run_pipe(&src, true, RunMode::Parallel), want, "jit");
}

/// A blocking stdin read with no input and no external wake: the park can never end, so the
/// runtime settles with `ThreadFault`.
#[test]
fn a_blocking_stdin_read_nothing_can_feed_is_a_deadlock_on_the_jit() {
    let m = temen_text::parse_module(
        r#"
memory 17
func (i32) -> (i64) {
block 0 (vin: i32) {
  vbuf = i64.const 66100
  vlen = i64.const 1
  vn = call.cap 0 0 (i64, i64) -> (i64) vin (vbuf, vlen)
  return vn
  }
}
"#,
    )
    .expect("parse");
    let vin = handles::pack(0, 1) as i32 as i64;
    for (label, cranelift, mode) in [
        ("bc coop", false, RunMode::Cooperative),
        ("bc par", false, RunMode::Parallel),
        ("jit", true, RunMode::Parallel),
    ] {
        let pb = StdPowerbox::new(Vec::new());
        pb.set_stdin_blocking(true);
        let engine = if cranelift {
            compile_cranelift(&m).expect("compile cranelift")
        } else {
            compile_bytecode(&m).expect("compile bytecode")
        };
        let cfg = RunConfig {
            mode,
            caps: Arc::clone(&pb) as Arc<dyn CapHandler>,
            initial_grants: vec![InitialGrant {
                name: "stdin".into(),
                kind: GrantKind::Host {
                    type_id: cap_id::STREAM,
                    inner_handle: STD_HANDLE_STDIN,
                },
            }],
            ..RunConfig::default()
        };
        assert_eq!(
            run(engine, 0, &[vin], cfg).exit,
            ContextExit::Trapped(Trap::ThreadFault),
            "{label}"
        );
    }
}
