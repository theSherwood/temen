//! PROCESS.md §4 / S4 — a **host-served pipe**: `GrantKind::PipeEnd` mints one FIFO and grants both
//! ends as `Stream`-typed handles (a pipe end *is* a stream — read/write/close). Bytes written to the
//! write end are drained, FIFO order, by the read end. The personality's intra-domain byte IPC (a shell
//! wiring `cmd1 | cmd2` hands each side one end).

use temen_ir::handles;
use temen_kernel::ContextExit;
use temen_runtime::{
    compile_bytecode, compile_cranelift, run, GrantKind, InitialGrant, RunConfig, RunMode,
};
use temen_text::parse_module;
use temen_verify::verify_module;

fn run_on(src: &str, cranelift: bool, mode: RunMode) -> ContextExit {
    let m = parse_module(src).expect("parse");
    verify_module(&m).expect("verify");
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
    run(engine, 0, &[w, r], cfg).exit
}

fn both(src: &str) -> (ContextExit, ContextExit, ContextExit) {
    (
        run_on(src, false, RunMode::Cooperative),
        run_on(src, false, RunMode::Parallel),
        run_on(src, true, RunMode::Parallel),
    )
}

/// func 0 `(write_end, read_end)`: write `"hi"` to the write end, read 2 bytes back from the read end,
/// then encode `read_count * 65536 + byte0 * 256 + byte1`. `'h'=104`, `'i'=105`, count `2` →
/// `2*65536 + 104*256 + 105` = `157801` — proving the bytes flowed through the FIFO in order.
const WRITE_THEN_READ: &str = "memory 17\n\
func (i32, i32) -> (i64) {\n\
block 0 (vw: i32, vr: i32) {\n\
  a0 = i64.const 16384\n\
  ch = i32.const 104\n\
  i32.store8 a0 ch\n\
  a1 = i64.const 16385\n\
  ci = i32.const 105\n\
  i32.store8 a1 ci\n\
  vlen = i64.const 2\n\
  vn = call.cap 0 1 (i64, i64) -> (i64) vw (a0, vlen)\n\
  a16 = i64.const 16400\n\
  vread = call.cap 0 0 (i64, i64) -> (i64) vr (a16, vlen)\n\
  vb0 = i32.load8_u a16\n\
  a17 = i64.const 16401\n\
  vb1 = i32.load8_u a17\n\
  k256 = i32.const 256\n\
  k65536 = i32.const 65536\n\
  vrd = i32.wrap_i64 vread\n\
  t0 = i32.mul vrd k65536\n\
  t1 = i32.mul vb0 k256\n\
  t2 = i32.add t0 t1\n\
  t3 = i32.add t2 vb1\n\
  vresult = i64.extend_i32_u t3\n\
  return vresult\n\
  }\n\
}\n";

/// func 0 `(write_end, read_end)`: **close the write end** (op 2 → writer count 0, so the pipe is at
/// EOF), read from the now-writerless pipe (empty ⇒ `0`), then try to **write to the read end** (wrong
/// direction → `-EINVAL` = `-22`). Encode `empty_read * 1000 + (0 - bad_write)` = `0*1000 + 22` = `22`.
const EMPTY_AND_WRONG_DIRECTION: &str = "memory 17\n\
func (i32, i32) -> (i64) {\n\
block 0 (vw: i32, vr: i32) {\n\
  vcl = call.cap 0 2 () -> (i64) vw ()\n\
  a0 = i64.const 16384\n\
  vlen = i64.const 4\n\
  vempty = call.cap 0 0 (i64, i64) -> (i64) vr (a0, vlen)\n\
  vbad = call.cap 0 1 (i64, i64) -> (i64) vr (a0, vlen)\n\
  vzero = i64.const 0\n\
  vd = i64.sub vzero vbad\n\
  k1000 = i64.const 1000\n\
  vt = i64.mul vempty k1000\n\
  vsum = i64.add vt vd\n\
  return vsum\n\
  }\n\
}\n";

#[test]
fn write_then_read_flows_through_fifo_on_both() {
    let (bc, bp, jit) = both(WRITE_THEN_READ);
    let want = ContextExit::Returned(vec![157_801]);
    assert_eq!(bc, want, "bytecode coop: read 2 bytes 'h','i'");
    assert_eq!(bp, want, "bytecode parallel");
    assert_eq!(jit, want, "jit: pipe read must match bytecode");
}

#[test]
fn empty_read_and_wrong_direction_on_both() {
    let (bc, bp, jit) = both(EMPTY_AND_WRONG_DIRECTION);
    let want = ContextExit::Returned(vec![22]);
    assert_eq!(
        bc, want,
        "bytecode coop: empty read is 0; writing the read end is -EINVAL"
    );
    assert_eq!(bp, want, "bytecode parallel");
    assert_eq!(jit, want, "jit: must match bytecode");
}

/// func 0 `(write_end, read_end)`: spawn a thread that returns at once and join it, then write `x` to
/// the write end and read it back. A thread shares its domain's powerbox, and so its pipe ends: its
/// exit closes nothing (#1917). Encode `written * 1000 + read` = `1001`.
const THREAD_EXIT_KEEPS_THE_ENDS: &str = "memory 17\n\
func (i32, i32) -> (i64) {\n\
block 0 (vw: i32, vr: i32) {\n\
  vz = i64.const 0\n\
  vt = thread.spawn 1 vz vz\n\
  vj_st, vj = thread.join vt\n\
  a0 = i64.const 16384\n\
  cx = i32.const 120\n\
  i32.store8 a0 cx\n\
  vlen = i64.const 1\n\
  vn = call.cap 0 1 (i64, i64) -> (i64) vw (a0, vlen)\n\
  a1 = i64.const 16400\n\
  vread = call.cap 0 0 (i64, i64) -> (i64) vr (a1, vlen)\n\
  k1000 = i64.const 1000\n\
  vt1 = i64.mul vn k1000\n\
  vsum = i64.add vt1 vread\n\
  return vsum\n\
  }\n\
}\n\
func (i64, i64) -> (i64) {\n\
block 0 (vsp: i64, varg: i64) {\n\
  vr = i64.const 0\n\
  return vr\n\
  }\n\
}\n";

/// #1917 — a thread finishing leaves its domain's pipe ends open: only the domain ending releases
/// them.
#[test]
fn a_finishing_thread_leaves_its_domains_pipe_ends_open() {
    let (bc, bp, jit) = both(THREAD_EXIT_KEEPS_THE_ENDS);
    let want = ContextExit::Returned(vec![1001]);
    assert_eq!(bc, want, "bytecode coop");
    assert_eq!(bp, want, "bytecode parallel");
    assert_eq!(jit, want, "jit");
}
