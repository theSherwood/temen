//! Stage 2c (`#3202`): End-to-end `temen-posix` tests running directly on `temen-runtime`
//! (`LifecycleHooks` + `DomainControl` + `WaitIndex` + `CapHandler::call_ex` — zero `SignalSource`)
//! across `Engine::Bytecode` (Cooperative & Parallel) and `Engine::Cranelift`.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use temen_kernel::{ContextExit, Trap};
use temen_posix::Posix;
use temen_runtime::{compile_bytecode, run, Engine, RunConfig, RunMode};

fn parse(src: &str) -> temen_ir::Module {
    let m = temen_text::parse_module(src).expect("parse IR");
    temen_verify::verify_module(&m).expect("verify IR");
    m
}

fn compile_engine(m: &temen_ir::Module, cranelift: bool) -> Engine {
    if cranelift {
        #[cfg(not(target_arch = "wasm32"))]
        {
            return temen_runtime::compile_cranelift(m).expect("compile cranelift");
        }
        #[cfg(target_arch = "wasm32")]
        unreachable!("cranelift unavailable on wasm32");
    }
    compile_bytecode(m).expect("compile bytecode")
}

fn all_modes() -> Vec<(&'static str, RunMode, bool)> {
    #[allow(unused_mut)]
    let mut v = vec![
        ("bc-coop", RunMode::Cooperative, false),
        ("bc-par", RunMode::Parallel, false),
    ];
    #[cfg(not(target_arch = "wasm32"))]
    v.push(("cranelift", RunMode::Parallel, true));
    v
}

#[test]
fn runtime_posix_pspawn_execve_brk_rebase_and_waitpid() {
    // Worker executable (`/bin/worker`, 64 KiB window):
    //   - Uses `__px_*` named imports bound automatically via `GrantKind::HostVtable` across
    //     both `pspawn` and `execve`!
    //   - Checks `malloc(64)` lands in the rebased top quarter [49152, 65536).
    //   - Writes `<cwd>:<arg1>\n` to fd 1 and exits 42.
    let worker = parse(
        r#"
memory 16
type 0 (i64, i64, i64) -> (i64)
type 1 (i64) -> (i64)
type 2 (i64, i64) -> (i64)
type 3 (i64) -> ()
type 4 (i64, i64, i64) -> (i64)
type 5 () -> (i64)
import 0 func "__px_write" 0
import 1 func "__px_malloc" 1
import 2 func "__px_getcwd" 2
import 3 func "__px_exit" 3
import 4 func "__px_argv" 4
import 5 func "__px_argc" 5
func () -> (i64) {
block 0 () {
  v64 = i64.const 64
  vheap = call.import 1 (v64)
  vmin = i64.const 49152
  vok = i64.ge_u vheap vmin
  br_if vok 1 (vheap) 4 ()
}
block 1 (vheap: i64) {
  v32 = i64.const 32
  vcwd_ptr = call.import 2 (vheap, v32)
  v0 = i64.const 0
  br 2 (vheap, v0)
}
block 2 (vheap: i64, vlen: i64) {
  vp = i64.add vheap vlen
  vb = i32.load8_u vp
  vz = i32.const 0
  vdone = i32.eq vb vz
  v1 = i64.const 1
  vn = i64.add vlen v1
  br_if vdone 3 (vheap, vlen) 2 (vheap, vn)
}
block 3 (vheap: i64, vcwd_len: i64) {
  vfd1 = i64.const 1
  v32 = i64.const 32
  vw1 = call.import 0 (vfd1, vheap, vcwd_len)
  vpcolon = i64.const 32768
  vcolon = i32.const 58
  i32.store8 vpcolon vcolon
  v1 = i64.const 1
  vw2 = call.import 0 (vfd1, vpcolon, v1)
  varg_len = call.import 4 (v1, vheap, v32)
  vw3 = call.import 0 (vfd1, vheap, varg_len)
  vnl = i32.const 10
  i32.store8 vpcolon vnl
  vw4 = call.import 0 (vfd1, vpcolon, v1)
  v42 = i64.const 42
  call.import 3 (v42)
  return v42
}
block 4 () {
  v99 = i64.const 99
  call.import 3 (v99)
  return v99
}
}
"#,
    );

    let mut parent = parse(
        r#"
memory 17
type 0 (i64) -> (i64)
type 1 (i64, i64, i64, i64) -> (i64)
type 2 (i64, i64, i64) -> (i64)
type 3 (i64) -> ()
import 0 func "__px_pspawn" 0
import 1 func "__px_wait4" 1
import 2 func "__px_execve" 2
import 3 func "__px_exit" 3
func () -> (i64) {
block 0 () {
  vreq = i64.const 49152
  vpath = i64.const 32768
  vargv1 = i64.const 49216
  venvp = i64.const 49248
  vacts = i64.const 49280
  v1 = i64.const 1
  v0 = i64.const 0
  vs_worker = i64.const 32784
  vs_spawned = i64.const 32800
  i64.store vargv1 vs_worker offset=0
  i64.store vargv1 vs_spawned offset=8
  i64.store vargv1 v0 offset=16
  i64.store venvp v0 offset=0
  vchdir = i64.const 3
  vs_sub = i64.const 32816
  i64.store vacts vchdir offset=0
  i64.store vacts v0 offset=8
  i64.store vacts v0 offset=16
  i64.store vacts vs_sub offset=24
  i64.store vreq vpath offset=0
  i64.store vreq vargv1 offset=8
  i64.store vreq venvp offset=16
  i64.store vreq vacts offset=24
  i64.store vreq v1 offset=32
  vpid = call.import 0 (vreq)
  vm1 = i64.const -1
  vst_ptr = i64.const 49344
  vw = call.import 1 (vm1, vst_ptr, v0, v0)
  vst = i32.load vst_ptr
  vexp_st = i32.const 10752
  vst_ok = i32.eq vst vexp_st
  br_if vst_ok 1 () 3 ()
}
block 1 () {
  vs_miss = i64.const 32832
  vargv1 = i64.const 49216
  venvp = i64.const 49248
  verr = call.import 2 (vs_miss, vargv1, venvp)
  v_enoent = i64.const -2
  verr_ok = i64.eq verr v_enoent
  br_if verr_ok 2 () 3 ()
}
block 2 () {
  vpath = i64.const 32768
  vargv2 = i64.const 49408
  venvp = i64.const 49248
  vs_worker = i64.const 32784
  vs_execd = i64.const 32848
  v0 = i64.const 0
  i64.store vargv2 vs_worker offset=0
  i64.store vargv2 vs_execd offset=8
  i64.store vargv2 v0 offset=16
  vdead = call.import 2 (vpath, vargv2, venvp)
  return vdead
}
block 3 () {
  v88 = i64.const 88
  call.import 3 (v88)
  return v88
}
}
"#,
    );
    parent.data.push(temen_ir::Data {
        offset: 32768,
        readonly: true,
        bytes: b"/bin/worker\0".to_vec(),
    });
    parent.data.push(temen_ir::Data {
        offset: 32784,
        readonly: true,
        bytes: b"worker\0".to_vec(),
    });
    parent.data.push(temen_ir::Data {
        offset: 32800,
        readonly: true,
        bytes: b"spawned\0".to_vec(),
    });
    parent.data.push(temen_ir::Data {
        offset: 32816,
        readonly: true,
        bytes: b"/sub\0".to_vec(),
    });
    parent.data.push(temen_ir::Data {
        offset: 32832,
        readonly: true,
        bytes: b"/missing\0".to_vec(),
    });
    parent.data.push(temen_ir::Data {
        offset: 32848,
        readonly: true,
        bytes: b"execd\0".to_vec(),
    });

    for (label, mode, clif) in all_modes() {
        let posix = Posix::new_runtime(65536, 131072, Vec::new());
        posix.register_runtime_executable("/bin/worker", compile_engine(&worker, clif));
        let mut cfg = RunConfig {
            mode,
            ..RunConfig::default()
        };
        posix.configure_run(&mut cfg);
        let out = run(compile_engine(&parent, clif), 0, &[], cfg);
        assert_eq!(out.exit, ContextExit::Trapped(Trap::Exit(42)), "{label}");
        assert_eq!(
            String::from_utf8(posix.stdout()).unwrap(),
            "/sub:spawned\n/:execd\n",
            "{label}: pspawn + chdir + wait4 + execve stdout mismatch"
        );
    }
}

#[test]
fn runtime_posix_fork_exec_and_waitpid() {
    let mut child_bin = parse(
        r#"
memory 16
type 0 (i64, i64, i64) -> (i64)
type 1 (i64) -> ()
import 0 func "__px_write" 0
import 1 func "__px_exit" 1
func () -> (i64) {
block 0 () {
  vfd1 = i64.const 1
  vp = i64.const 32768
  vlen = i64.const 6
  vw = call.import 0 (vfd1, vp, vlen)
  v7 = i64.const 7
  call.import 1 (v7)
  return v7
}
}
"#,
    );
    child_bin.data.push(temen_ir::Data {
        offset: 32768,
        readonly: true,
        bytes: b"CHILD\n".to_vec(),
    });

    let mut parent = parse(
        r#"
memory 17
type 0 () -> (i64)
type 1 (i64, i64, i64) -> (i64)
type 2 (i64) -> ()
type 3 (i64) -> (i64)
import 0 func "__px_fork" 3
import 1 func "__px_execve" 1
import 2 func "__px_waitpid" 1
import 3 func "__px_write" 1
import 4 func "__px_getppid" 0
import 5 func "__px_exit" 2
func () -> (i64) {
block 0 () {
  vp = i64.const 49152
  v123 = i64.const 123
  i64.store vp v123
  v0 = i64.const 0
  vpid = call.import 0 (v0)
  vis_child = i64.eq vpid v0
  br_if vis_child 1 () 4 (vpid)
}
block 1 () {
  vppid = call.import 4 ()
  v1 = i64.const 1
  vok = i64.eq vppid v1
  br_if vok 2 () 3 ()
}
block 2 () {
  vp = i64.const 49152
  v0 = i64.const 0
  v999 = i64.const 999
  i64.store vp v999
  vpath = i64.const 32768
  vargv = i64.const 49216
  venvp = i64.const 49248
  i64.store vargv vpath offset=0
  i64.store vargv v0 offset=8
  i64.store venvp v0 offset=0
  vr = call.import 1 (vpath, vargv, venvp)
  return vr
}
block 3 () {
  v91 = i64.const 91
  call.import 5 (v91)
  return v91
}
block 4 (vpid: i64) {
  v0 = i64.const 0
  vis_err = i64.lt_s vpid v0
  br_if vis_err 5 (vpid) 6 (vpid)
}
block 5 (vpid: i64) {
  return vpid
}
block 6 (vpid: i64) {
  v0 = i64.const 0
  vp = i64.const 49152
  vst_ptr = i64.const 49280
  vw = call.import 2 (vpid, vst_ptr, v0)
  vst = i32.load vst_ptr
  vpriv = i64.load vp
  vst64 = i64.extend_i32_u vst
  vsum = i64.add vpriv vst64
  vfd1 = i64.const 1
  vpmsg = i64.const 32784
  vlen = i64.const 7
  vwr = call.import 3 (vfd1, vpmsg, vlen)
  return vsum
}
}
"#,
    );
    parent.data.push(temen_ir::Data {
        offset: 32768,
        readonly: true,
        bytes: b"/bin/child\0".to_vec(),
    });
    parent.data.push(temen_ir::Data {
        offset: 32784,
        readonly: true,
        bytes: b"PARENT\n".to_vec(),
    });

    for (label, mode, clif) in all_modes() {
        let posix = Posix::new_runtime(65536, 131072, Vec::new());
        posix.register_runtime_executable("/bin/child", compile_engine(&child_bin, clif));
        let mut cfg = RunConfig {
            mode,
            ..RunConfig::default()
        };
        posix.configure_run(&mut cfg);
        let out = run(compile_engine(&parent, clif), 0, &[], cfg);
        if clif {
            assert_eq!(
                out.exit,
                ContextExit::Returned(vec![temen_ir::errno::ENOSYS]),
                "{label}: Cranelift fork returns -ENOSYS until Stage 2d"
            );
        } else {
            // 123 + (7 << 8) = 1915
            assert_eq!(out.exit, ContextExit::Returned(vec![1915]), "{label}");
            assert_eq!(
                String::from_utf8(posix.stdout()).unwrap(),
                "CHILD\nPARENT\n",
                "{label}: fork + execve + waitpid output"
            );
        }
    }
}

#[test]
fn runtime_posix_job_control_sigstop_sigcont_wuntraced_wcontinued_and_sigterm() {
    let mut child_bin = parse(
        r#"
memory 16
type 0 (i64, i64) -> (i64)
type 1 (i64, i64, i64) -> (i64)
import 0 func "__px_kill" 0
import 1 func "__px_write" 1
func () -> (i64) {
block 0 () {
  v0 = i64.const 0
  vsigstop = i64.const 19
  vk = call.import 0 (v0, vsigstop)
  br 1 (v0)
}
block 1 (vi: i64) {
  v1 = i64.const 1
  vlim = i64.const 4
  vn = i64.add vi v1
  vc = i64.lt_s vn vlim
  br_if vc 1 (vn) 2 ()
}
block 2 () {
  vfd1 = i64.const 1
  vp = i64.const 32768
  v5 = i64.const 5
  vw = call.import 1 (vfd1, vp, v5)
  br 3 ()
}
block 3 () {
  br 3 ()
}
}
"#,
    );
    child_bin.data.push(temen_ir::Data {
        offset: 32768,
        readonly: true,
        bytes: b"CONT\n".to_vec(),
    });

    let mut parent = parse(
        r#"
memory 17
type 0 (i64) -> (i64)
type 1 (i64, i64, i64) -> (i64)
type 2 (i64, i64) -> (i64)
import 0 func "__px_pspawn" 0
import 1 func "__px_waitpid" 1
import 2 func "__px_kill" 2
func () -> (i64) {
block 0 () {
  vreq = i64.const 49152
  vpath = i64.const 32768
  vargv = i64.const 49216
  venvp = i64.const 49248
  v0 = i64.const 0
  i64.store vargv vpath offset=0
  i64.store vargv v0 offset=8
  i64.store venvp v0 offset=0
  i64.store vreq vpath offset=0
  i64.store vreq vargv offset=8
  i64.store vreq venvp offset=16
  i64.store vreq v0 offset=24
  i64.store vreq v0 offset=32
  vpid = call.import 0 (vreq)

  vm1 = i64.const -1
  vst1_ptr = i64.const 49280
  vwuntraced = i64.const 2
  vw1 = call.import 1 (vm1, vst1_ptr, vwuntraced)
  vst1 = i32.load vst1_ptr

  vsigcont = i64.const 18
  vk1 = call.import 2 (vpid, vsigcont)
  vst2_ptr = i64.const 49288
  vwcont = i64.const 8
  vw2 = call.import 1 (vpid, vst2_ptr, vwcont)
  vst2 = i32.load vst2_ptr

  vsigterm = i64.const 15
  vk2 = call.import 2 (vpid, vsigterm)
  vst3_ptr = i64.const 49296
  vw3 = call.import 1 (vpid, vst3_ptr, v0)
  vst3 = i32.load vst3_ptr

  a = i64.extend_i32_u vst1
  b = i64.extend_i32_u vst2
  c = i64.extend_i32_u vst3
  s1 = i64.add a b
  s2 = i64.add s1 c
  return s2
}
}
"#,
    );
    parent.data.push(temen_ir::Data {
        offset: 32768,
        readonly: true,
        bytes: b"/bin/job\0".to_vec(),
    });

    for (label, mode, clif) in all_modes() {
        let posix = Posix::new_runtime(65536, 131072, Vec::new());
        posix.register_runtime_executable("/bin/job", compile_engine(&child_bin, clif));
        let mut cfg = RunConfig {
            mode,
            ..RunConfig::default()
        };
        posix.configure_run(&mut cfg);
        let out = run(compile_engine(&parent, clif), 0, &[], cfg);
        assert_eq!(
            out.exit,
            ContextExit::Returned(vec![70541]),
            "{label}: WUNTRACED(4991) + WCONTINUED(65535) + WIFSIGNALED(SIGTERM=15)"
        );
    }
}

#[test]
fn runtime_posix_interactive_terminal_ctrl_c_longjmp_and_stopped_reader_1171() {
    let mut term_guest = parse(
        r#"
memory 17
type 0 (i64, i64) -> (i64)
type 1 (i64, i64, i64) -> (i64)
import 0 func "__px_sigaltstack" 0
import 1 func "__px_signal" 0
import 2 func "__px_read" 1
import 3 func "__px_write" 1
func () -> (i64) {
block 0 () {
  vsp = i64.const 57344
  vsz = i64.const 4096
  vsa = call.import 0 (vsp, vsz)
  vsigint = i64.const 2
  vf2 = i64.const 2
  vsig = call.import 1 (vsigint, vf2)
  vjb = i64.const 49152
  vsj = setjmp vjb
  vz = i32.const 0
  vis0 = i32.eq vsj vz
  br_if vis0 1 () 2 (vsj)
}
block 1 () {
  vfd1 = i64.const 1
  vpr = i64.const 32768
  v1 = i64.const 1
  vwr = call.import 3 (vfd1, vpr, v1)
  vfd0 = i64.const 0
  vbuf = i64.const 49408
  v64 = i64.const 64
  vdead = call.import 2 (vfd0, vbuf, v64)
  vneg = i32.const -1
  br 2 (vneg)
}
block 2 (vland: i32) {
  vfd1 = i64.const 1
  v1 = i64.const 1
  vpc = i64.const 32776
  vwc = call.import 3 (vfd1, vpc, v1)
  vfd0b = i64.const 0
  vbufb = i64.const 49408
  v64b = i64.const 64
  vn = call.import 2 (vfd0b, vbufb, v64b)
  vwline = call.import 3 (vfd1, vbufb, vn)
  vland64 = i64.extend_i32_s vland
  vsum = i64.add vland64 vn
  return vsum
}
}
func () -> () {
block 0 () {
  return
}
}
func (i64, i32) -> () {
block 0 (vsp: i64, vsig: i32) {
  vjb = i64.const 49152
  v55 = i32.const 55
  longjmp vjb v55
  unreachable
}
}
"#,
    );
    term_guest.data.push(temen_ir::Data {
        offset: 32768,
        readonly: true,
        bytes: b"R".to_vec(),
    });
    term_guest.data.push(temen_ir::Data {
        offset: 32776,
        readonly: true,
        bytes: b"C".to_vec(),
    });

    for (label, mode, clif) in all_modes() {
        #[cfg(all(not(unix), not(target_arch = "wasm32")))]
        if clif {
            assert!(
                temen_runtime::compile_cranelift(&term_guest).is_err(),
                "{label}: non-unix Cranelift should fail closed on setjmp"
            );
            continue;
        }
        let posix = Posix::new_runtime(65536, 131072, Vec::new());
        posix.enable_terminal_runtime();
        let posix_feeder = posix.clone();
        let done = Arc::new(AtomicBool::new(false));
        let done_feeder = Arc::clone(&done);

        // Deterministic handshake driver: wait for guest "R", feed ^C, wait for "C", feed "hi\n".
        let feeder = std::thread::spawn(move || {
            while !done_feeder.load(Ordering::Acquire) {
                if posix_feeder.stdout().contains(&b'R') {
                    break;
                }
                std::thread::yield_now();
            }
            posix_feeder.feed_terminal(b"\x03");
            while !done_feeder.load(Ordering::Acquire) {
                if posix_feeder.stdout().contains(&b'C') {
                    break;
                }
                std::thread::yield_now();
            }
            posix_feeder.feed_terminal(b"hi\n");
        });

        let mut cfg = RunConfig {
            mode,
            ..RunConfig::default()
        };
        posix.configure_run(&mut cfg);
        let out = run(compile_engine(&term_guest, clif), 0, &[], cfg);
        done.store(true, Ordering::Release);
        feeder.join().unwrap();

        // 55 (longjmp val) + 3 ("hi\n") = 58
        assert_eq!(out.exit, ContextExit::Returned(vec![58]), "{label}");
        let stdout = String::from_utf8(posix.stdout()).unwrap();
        assert!(
            stdout.ends_with("hi\n"),
            "{label}: expected echoed/printed 'hi\\n', got {stdout:?}"
        );
    }

    // Part B (#1171): Stopped reader withholding — a stopped child parked on `read(0)` MUST NOT
    // steal terminal input deposited while stopped; the running parent reads it cleanly instead!
    let mut reader_child = parse(
        r#"
memory 17
type 0 (i64, i64, i64) -> (i64)
import 0 func "__px_read" 0
import 1 func "__px_write" 0
import 2 func "__px_open" 0
func () -> (i64) {
block 0 () {
  ; Signal parent via /ready, then immediately park in read(0).
  vpr = i64.const 32768
  v6 = i64.const 6
  vocreat = i64.const 65
  vfd_r = call.import 2 (vpr, v6, vocreat)
  vfd0 = i64.const 0
  vbuf = i64.const 49152
  v64 = i64.const 64
  vn = call.import 0 (vfd0, vbuf, v64)
  ; If we ever stole bytes, write "STOLE" so parent/test fails!
  vfd1 = i64.const 1
  vpst = i64.const 32776
  v5 = i64.const 5
  vw2 = call.import 1 (vfd1, vpst, v5)
  return vn
}
}
"#,
    );
    reader_child.data.push(temen_ir::Data {
        offset: 32768,
        readonly: true,
        bytes: b"/ready".to_vec(),
    });
    reader_child.data.push(temen_ir::Data {
        offset: 32776,
        readonly: true,
        bytes: b"STOLE".to_vec(),
    });

    let mut parent_1171 = parse(
        r#"
memory 17
type 0 (i64) -> (i64)
type 1 (i64, i64) -> (i64)
type 2 (i64, i64, i64) -> (i64)
import 0 func "__px_pspawn" 0
import 1 func "__px_kill" 1
import 2 func "__px_waitpid" 2
import 3 func "__px_read" 2
import 4 func "__px_write" 2
import 5 func "__px_open" 2
func () -> (i64) {
block 0 () {
  vreq = i64.const 49152
  vpath = i64.const 32768
  vargv = i64.const 49216
  venvp = i64.const 49248
  v0 = i64.const 0
  i64.store vargv vpath offset=0
  i64.store vargv v0 offset=8
  i64.store venvp v0 offset=0
  i64.store vreq vpath offset=0
  i64.store vreq vargv offset=8
  i64.store vreq venvp offset=16
  i64.store vreq v0 offset=24
  i64.store vreq v0 offset=32
  vpid = call.import 0 (vreq)
  br 1 (vpid)
}
block 1 (vpid: i64) {
  ; Wait until child has created /ready (so in Coop it is already parked in read(0)).
  vpr = i64.const 32792
  v6 = i64.const 6
  v0 = i64.const 0
  vfd = call.import 5 (vpr, v6, v0)
  vok = i64.ge_s vfd v0
  br_if vok 2 (vpid) 1 (vpid)
}
block 2 (vpid: i64) {
  ; Stop child, wait for WUNTRACED, then write "S" so host feeds "ok\n", then parent reads it!
  v0 = i64.const 0
  vsigstop = i64.const 19
  vk1 = call.import 1 (vpid, vsigstop)
  vst_ptr = i64.const 49280
  vwuntraced = i64.const 2
  vw1 = call.import 2 (vpid, vst_ptr, vwuntraced)
  vfd1 = i64.const 1
  vps = i64.const 32784
  v1 = i64.const 1
  vws = call.import 4 (vfd1, vps, v1)
  ; Parent reads "ok\n" from terminal (must NOT be stolen by stopped child!)
  vfd0 = i64.const 0
  vbuf = i64.const 49344
  v64 = i64.const 64
  vn = call.import 3 (vfd0, vbuf, v64)
  ; Cleanly kill stopped child with SIGKILL and reap
  vsigkill = i64.const 9
  vk2 = call.import 1 (vpid, vsigkill)
  vw2 = call.import 2 (vpid, vst_ptr, v0)
  return vn
}
}
"#,
    );
    parent_1171.data.push(temen_ir::Data {
        offset: 32768,
        readonly: true,
        bytes: b"/bin/reader\0".to_vec(),
    });
    parent_1171.data.push(temen_ir::Data {
        offset: 32784,
        readonly: true,
        bytes: b"S".to_vec(),
    });
    parent_1171.data.push(temen_ir::Data {
        offset: 32792,
        readonly: true,
        bytes: b"/ready".to_vec(),
    });

    for (label, mode, clif) in all_modes() {
        let posix = Posix::new_runtime(65536, 131072, Vec::new());
        posix.enable_terminal_runtime();
        posix.register_runtime_executable("/bin/reader", compile_engine(&reader_child, clif));
        let posix_feeder = posix.clone();
        let done = Arc::new(AtomicBool::new(false));
        let done_feeder = Arc::clone(&done);

        let feeder = std::thread::spawn(move || {
            while !done_feeder.load(Ordering::Acquire) {
                if posix_feeder.stdout().contains(&b'S') {
                    break;
                }
                std::thread::yield_now();
            }
            posix_feeder.feed_terminal(b"ok\n");
        });

        let mut cfg = RunConfig {
            mode,
            ..RunConfig::default()
        };
        posix.configure_run(&mut cfg);
        let out = run(compile_engine(&parent_1171, clif), 0, &[], cfg);
        done.store(true, Ordering::Release);
        feeder.join().unwrap();

        assert_eq!(
            out.exit,
            ContextExit::Returned(vec![3]),
            "{label}: parent read 'ok\\n' (3 bytes)"
        );
        let stdout = String::from_utf8(posix.stdout()).unwrap();
        assert!(
            !stdout.contains("STOLE"),
            "{label}: stopped child must NOT steal terminal input! stdout={stdout:?}"
        );
    }
}

/// Stage 2d (`#3203`): Cranelift durable `fork()` + `execve()` + `waitpid()` end-to-end on
/// `temen-posix` (`temen-durable` unwind + leaf-reply injection + rewind).
#[cfg(not(target_arch = "wasm32"))]
#[test]
fn runtime_posix_durable_cranelift_fork_exec_waitpid() {
    let mut child_bin = parse(
        r#"
memory 16
type 0 (i64, i64, i64) -> (i64)
type 1 (i64) -> ()
import 0 func "__px_write" 0
import 1 func "__px_exit" 1
func () -> (i64) {
block 0 () {
  vfd1 = i64.const 1
  vp = i64.const 32768
  vlen = i64.const 6
  vw = call.import 0 (vfd1, vp, vlen)
  v7 = i64.const 7
  call.import 1 (v7)
  return v7
}
}
"#,
    );
    child_bin.data.push(temen_ir::Data {
        offset: 32768,
        readonly: true,
        bytes: b"CHILD\n".to_vec(),
    });

    // Parent declares a shadow arena (`[32768, 49152)`), keeping static data at `65536` and
    // private scratch at `81920` cleanly outside the shadow arena!
    let mut parent = parse(
        r#"
memory 17 shadow 32768 49152
type 0 () -> (i64)
type 1 (i64, i64, i64) -> (i64)
type 2 (i64) -> ()
type 3 (i64) -> (i64)
import 0 func "__px_fork" 3
import 1 func "__px_execve" 1
import 2 func "__px_waitpid" 1
import 3 func "__px_write" 1
import 4 func "__px_getppid" 0
import 5 func "__px_exit" 2
func () -> (i64) {
block 0 () {
  vp = i64.const 81920
  v123 = i64.const 123
  i64.store vp v123
  v0 = i64.const 0
  vpid = call.import 0 (v0)
  vis_child = i64.eq vpid v0
  br_if vis_child 1 () 4 (vpid)
}
block 1 () {
  vppid = call.import 4 ()
  v1 = i64.const 1
  vok = i64.eq vppid v1
  br_if vok 2 () 3 ()
}
block 2 () {
  vp = i64.const 81920
  v0 = i64.const 0
  v999 = i64.const 999
  i64.store vp v999
  vpath = i64.const 65536
  vargv = i64.const 81984
  venvp = i64.const 82016
  i64.store vargv vpath offset=0
  i64.store vargv v0 offset=8
  i64.store venvp v0 offset=0
  vr = call.import 1 (vpath, vargv, venvp)
  return vr
}
block 3 () {
  v91 = i64.const 91
  call.import 5 (v91)
  return v91
}
block 4 (vpid: i64) {
  v0 = i64.const 0
  vp = i64.const 81920
  vst_ptr = i64.const 82048
  vw = call.import 2 (vpid, vst_ptr, v0)
  vst = i32.load vst_ptr
  vpriv = i64.load vp
  vst64 = i64.extend_i32_u vst
  vsum = i64.add vpriv vst64
  vfd1 = i64.const 1
  vpmsg = i64.const 65552
  vlen = i64.const 7
  vwr = call.import 3 (vfd1, vpmsg, vlen)
  return vsum
}
}
"#,
    );
    parent.data.push(temen_ir::Data {
        offset: 65536,
        readonly: true,
        bytes: b"/bin/child\0".to_vec(),
    });
    parent.data.push(temen_ir::Data {
        offset: 65552,
        readonly: true,
        bytes: b"PARENT\n".to_vec(),
    });
    let durable_parent =
        temen_durable::transform_module_assume_confined(&parent).expect("durable transform");
    temen_verify::verify_module(&durable_parent).expect("verify durable parent");

    let posix = Posix::new_runtime(98304, 131072, Vec::new());
    posix.register_runtime_executable("/bin/child", compile_engine(&child_bin, true));
    let mut cfg = RunConfig {
        mode: RunMode::Parallel,
        ..RunConfig::default()
    };
    posix.configure_run(&mut cfg);
    let out = run(compile_engine(&durable_parent, true), 0, &[], cfg);
    // 123 + (7 << 8) = 1915
    assert_eq!(out.exit, ContextExit::Returned(vec![1915]));
    assert_eq!(
        String::from_utf8(posix.stdout()).unwrap(),
        "CHILD\nPARENT\n",
        "Cranelift durable fork + execve + waitpid output"
    );
}

/// Stage 2d (`#3203`, closing `#2554`): run POSIX `pipe()` + `fork()` + `waitpid()` live inside
/// `RuntimeDebugSession` — zero `Declined` traps!
#[test]
fn runtime_posix_debug_session_fork_pipe_waitpid_2554() {
    let mut prog = parse(
        r#"
memory 17
type 0 (i64) -> (i64)
type 1 (i64, i64, i64) -> (i64)
type 2 (i64) -> ()
import 0 func "__px_pipe" 0
import 1 func "__px_fork" 0
import 2 func "__px_write" 1
import 3 func "__px_read" 1
import 4 func "__px_close" 0
import 5 func "__px_waitpid" 1
import 6 func "__px_exit" 2
func () -> (i64) {
block 0 () {
  vfds = i64.const 49152
  vp_res = call.import 0 (vfds)
  vrfd32 = i32.load vfds offset=0
  vwfd32 = i32.load vfds offset=4
  vrfd = i64.extend_i32_s vrfd32
  vwfd = i64.extend_i32_s vwfd32
  v0 = i64.const 0
  vpid = call.import 1 (v0)
  vis_child = i64.eq vpid v0
  br_if vis_child 1 (vrfd, vwfd) 2 (vpid, vrfd, vwfd)
}
block 1 (vrfd: i64, vwfd: i64) {
  vc1 = call.import 4 (vrfd)
  vmsg = i64.const 32768
  v4 = i64.const 4
  vw = call.import 2 (vwfd, vmsg, v4)
  vc2 = call.import 4 (vwfd)
  v0 = i64.const 0
  call.import 6 (v0)
  return v0
}
block 2 (vpid: i64, vrfd: i64, vwfd: i64) {
  vc1 = call.import 4 (vwfd)
  vst = i64.const 49280
  v0 = i64.const 0
  vw = call.import 5 (vpid, vst, v0)
  vbuf = i64.const 49200
  v16 = i64.const 16
  vn = call.import 3 (vrfd, vbuf, v16)
  vfd1 = i64.const 1
  vw_out = call.import 2 (vfd1, vbuf, vn)
  vc2 = call.import 4 (vrfd)
  return vn
}
}
"#,
    );
    prog.data.push(temen_ir::Data {
        offset: 32768,
        readonly: true,
        bytes: b"PIPE".to_vec(),
    });

    let posix = Posix::new_runtime(65536, 131072, Vec::new());
    let mut cfg = RunConfig {
        mode: RunMode::Cooperative,
        ..RunConfig::default()
    };
    posix.configure_run(&mut cfg);
    let mut dbg = temen_runtime::RuntimeDebugSession::new(
        compile_bytecode(&prog).expect("compile"),
        0,
        &[],
        cfg,
    )
    .expect("debug session");

    assert_eq!(
        dbg.run_until_stop(),
        temen_runtime::DebugStop::Exited(ContextExit::Returned(vec![4])),
        "RuntimeDebugSession ran POSIX pipe + fork + waitpid live (#2554)"
    );
    assert_eq!(String::from_utf8(posix.stdout()).unwrap(), "PIPE");
}
