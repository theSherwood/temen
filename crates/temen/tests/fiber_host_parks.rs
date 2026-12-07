//! #1952 — a pipe or stdin op that must wait parks **the calling fiber**, on every engine: its
//! resumer gets `FIBER_PARKED` and runs on, and the wake re-admits the fiber, whose op re-executes.
//! Each case is one vCPU: the root resumes a fiber that parks, then does what ends the park (or not)
//! itself — which only works if the park took the fiber alone.
#![cfg(any(
    all(unix, target_arch = "x86_64"),
    all(unix, target_arch = "aarch64"),
    all(windows, target_arch = "x86_64")
))]

use std::time::Duration;
use temen_ir::{cap_id, handles};
use temen_kernel::ContextExit;
use temen_runtime::{
    compile_bytecode, compile_cranelift, run as run_runtime, GrantKind, InitialGrant, RunConfig,
    RunMode, StdPowerbox, STD_HANDLE_STDIN,
};

const SIZE_LOG2: u8 = 17;
/// `cont.resume`'s status for a fiber that parked, and for one that returned.
const PARKED: i64 = 3;
const RETURNED: i64 = 1;

#[derive(Clone, Copy, Debug)]
enum Engine {
    /// Bytecode engine's cooperative Carrier.
    Bytecode,
    /// Bytecode engine's OS-thread-parallel Carriers.
    BytecodeParallel,
    /// Cranelift JIT engine.
    Jit,
}

#[derive(Clone, Copy)]
enum Setup {
    Pipe,
    BlockingStdin,
}

/// Run `src` on `engine` with `setup`, failing (not hanging) after 20 s.
fn run(engine: Engine, src: &str, setup: Setup) -> ContextExit {
    let m = temen_text::parse_module(src).expect("parse");
    temen_verify::verify_module(&m).expect("verify");
    let (tx, rx) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        let mode = match engine {
            Engine::Bytecode => RunMode::Cooperative,
            Engine::BytecodeParallel | Engine::Jit => RunMode::Parallel,
        };
        let (cfg, args) = match setup {
            Setup::Pipe => {
                let cfg = RunConfig {
                    mode,
                    reserved_size_log2: Some(SIZE_LOG2),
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
                };
                let args = vec![
                    handles::pack(0, 1) as i32 as i64,
                    handles::pack(1, 1) as i32 as i64,
                ];
                (cfg, args)
            }
            Setup::BlockingStdin => {
                let pb = StdPowerbox::new(Vec::new());
                pb.set_stdin_blocking(true);
                let cfg = RunConfig {
                    mode,
                    reserved_size_log2: Some(SIZE_LOG2),
                    caps: pb,
                    initial_grants: vec![InitialGrant {
                        name: "stdin".into(),
                        kind: GrantKind::Host {
                            type_id: cap_id::STREAM,
                            inner_handle: STD_HANDLE_STDIN,
                        },
                    }],
                    ..RunConfig::default()
                };
                let args = vec![handles::pack(0, 1) as i32 as i64, 0];
                (cfg, args)
            }
        };
        let eng = match engine {
            Engine::Bytecode | Engine::BytecodeParallel => {
                compile_bytecode(&m).expect("compile bytecode")
            }
            Engine::Jit => compile_cranelift(&m).expect("compile cranelift"),
        };
        let out = run_runtime(eng, 0, &args, cfg);
        let _ = tx.send(out.exit);
    });
    rx.recv_timeout(Duration::from_secs(20))
        .unwrap_or_else(|_| panic!("{engine:?}: the run completes"))
}

/// Every engine answers `want`.
fn check(src: &str, setup: Setup, want: i64) {
    let want = ContextExit::Returned(vec![want]);
    let got: Vec<(Engine, ContextExit)> = [Engine::Bytecode, Engine::BytecodeParallel, Engine::Jit]
        .into_iter()
        .map(|e| (e, run(e, src, setup)))
        .collect();
    assert!(
        got.iter().all(|(_, a)| *a == want),
        "want {want:?} on every engine; got {got:?}"
    );
}

/// The root's shape: resume the fiber (func 1) with `arg`, which parks it; do `between`; resume it
/// again and answer `first status · 100000 + second status · 10000 + the fiber's result`.
fn root_resumes_twice(arg: &str, between: &str, fiber: &str) -> String {
    format!(
        r#"
memory 17
func (i32, i32) -> (i64) {{
block 0 (vr: i32, vw: i32) {{
  vf = ref.func 1
  vsp = i64.const 4096
  vk = cont.new vf vsp
  va = i64.extend_i32_u {arg}
  vs1, vx1 = cont.resume vk va
{between}
  vz = i64.const 0
  vs2, vx2 = cont.resume vk vz
  vs164 = i64.extend_i32_u vs1
  vs264 = i64.extend_i32_u vs2
  vc1 = i64.const 100000
  vc2 = i64.const 10000
  vp1 = i64.mul vs164 vc1
  vp2 = i64.mul vs264 vc2
  vp = i64.add vp1 vp2
  vres = i64.add vp vx2
  return vres
  }}
}}
func (i64, i64) -> (i64) {{
block 0 (v0: i64, v1: i64) {{
  vh = i32.wrap_i64 v1
{fiber}
  }}
}}
"#
    )
}

/// A fiber reads an empty pipe and parks; its root writes `x` and resumes it: the fiber's read
/// re-executes and returns the byte, `1000·1 + 'x'`.
#[test]
fn a_fibers_pipe_read_parks_the_fiber() {
    let src = root_resumes_twice(
        "vr",
        "  vbuf = i64.const 66200
  vx = i32.const 120
  i32.store8 vbuf vx
  vlen = i64.const 1
  vn = call.cap 0 1 (i64, i64) -> (i64) vw (vbuf, vlen)",
        "  vbuf = i64.const 66100
  vlen = i64.const 1
  vn = call.cap 0 0 (i64, i64) -> (i64) vh (vbuf, vlen)
  vk = i64.const 1000
  vnk = i64.mul vn vk
  vb = i32.load8_u vbuf
  vb64 = i64.extend_i32_u vb
  vr = i64.add vnk vb64
  return vr",
    );
    check(
        &src,
        Setup::Pipe,
        PARKED * 100_000 + RETURNED * 10_000 + 1000 + i64::from(b'x'),
    );
}

/// A fiber fills the pipe (its capacity is the guest's whole 64 KiB), writes one more byte and
/// parks; its root drains the pipe and resumes it: the write re-executes, `1000·1`.
#[test]
fn a_fibers_pipe_write_parks_the_fiber() {
    let src = root_resumes_twice(
        "vw",
        "  vbuf = i64.const 65536
  vcap = i64.const 65536
  vn = call.cap 0 0 (i64, i64) -> (i64) vr (vbuf, vcap)",
        "  vbuf = i64.const 65536
  vcap = i64.const 65536
  vfill = call.cap 0 1 (i64, i64) -> (i64) vh (vbuf, vcap)
  vone = i64.const 1
  vn = call.cap 0 1 (i64, i64) -> (i64) vh (vbuf, vone)
  vk = i64.const 1000
  vr = i64.mul vn vk
  return vr",
    );
    check(
        &src,
        Setup::Pipe,
        PARKED * 100_000 + RETURNED * 10_000 + 1000,
    );
}

/// A fiber reads a blocking stdin with nothing to read and parks; its root, which nothing blocks,
/// finishes the run without it: `first status · 100 + 42`.
#[test]
fn a_fibers_stdin_read_parks_only_the_fiber() {
    let src = r#"
memory 17
func (i32, i32) -> (i64) {
block 0 (vin: i32, vunused: i32) {
  vf = ref.func 1
  vsp = i64.const 4096
  vk = cont.new vf vsp
  va = i64.extend_i32_u vin
  vs1, vx1 = cont.resume vk va
  vs164 = i64.extend_i32_u vs1
  vc = i64.const 100
  vp = i64.mul vs164 vc
  v42 = i64.const 42
  vres = i64.add vp v42
  return vres
  }
}
func (i64, i64) -> (i64) {
block 0 (v0: i64, v1: i64) {
  vh = i32.wrap_i64 v1
  vbuf = i64.const 66100
  vlen = i64.const 1
  vn = call.cap 0 0 (i64, i64) -> (i64) vh (vbuf, vlen)
  return vn
  }
}
"#;
    check(src, Setup::BlockingStdin, PARKED * 100 + 42);
}

/// The same fiber pipe read on a **threaded** run: the root resumes its fiber, which parks on the
/// empty pipe, then signals a sibling vCPU through a futex (so the write lands after the park,
/// whatever the interleaving), joins it once it has written `x`, and resumes the fiber,
/// `… + 1000·1 + 'x' + 7`.
#[test]
fn a_fibers_pipe_read_parks_the_fiber_on_a_threaded_run() {
    let src = r#"
memory 17
func (i32, i32) -> (i64) {
block 0 (vr: i32, vw: i32) {
  vz = i64.const 0
  vw64 = i64.extend_i32_u vw
  vt = thread.spawn 2 vz vw64
  vf = ref.func 1
  vsp = i64.const 4096
  vk = cont.new vf vsp
  va = i64.extend_i32_u vr
  vs1, vx1 = cont.resume vk va
  vflag = i64.const 66300
  vone = i32.const 1
  i32.atomic.store vflag vone
  vwoke = atomic.notify vflag vone
  vj_st, vj = thread.join vt
  vs2, vx2 = cont.resume vk vz
  vs164 = i64.extend_i32_u vs1
  vs264 = i64.extend_i32_u vs2
  vc1 = i64.const 100000
  vc2 = i64.const 10000
  vp1 = i64.mul vs164 vc1
  vp2 = i64.mul vs264 vc2
  vp = i64.add vp1 vp2
  vq = i64.add vp vx2
  vres = i64.add vq vj
  return vres
  }
}
func (i64, i64) -> (i64) {
block 0 (v0: i64, v1: i64) {
  vh = i32.wrap_i64 v1
  vbuf = i64.const 66100
  vlen = i64.const 1
  vn = call.cap 0 0 (i64, i64) -> (i64) vh (vbuf, vlen)
  vk = i64.const 1000
  vnk = i64.mul vn vk
  vb = i32.load8_u vbuf
  vb64 = i64.extend_i32_u vb
  vr = i64.add vnk vb64
  return vr
  }
}
func (i64, i64) -> (i64) {
block 0 (vsp: i64, varg: i64) {
  vh = i32.wrap_i64 varg
  vflag = i64.const 66300
  vzero = i32.const 0
  vinf = i64.const -1
  vst = i32.atomic.wait vflag vzero vinf
  vbuf = i64.const 66200
  vx = i32.const 120
  i32.store8 vbuf vx
  vlen = i64.const 1
  vn = call.cap 0 1 (i64, i64) -> (i64) vh (vbuf, vlen)
  vr = i64.const 7
  return vr
  }
}
"#;
    let want = ContextExit::Returned(vec![
        PARKED * 100_000 + RETURNED * 10_000 + 1000 + i64::from(b'x') + 7,
    ]);
    for e in [Engine::Bytecode, Engine::BytecodeParallel, Engine::Jit] {
        assert_eq!(run(e, src, Setup::Pipe), want, "{e:?}");
    }
}
