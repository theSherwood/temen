//! §7 capability **reflection** (`self.count` / `self.get` / `self.label`): an always-available,
//! read-only intrinsic by which a guest discovers the capabilities its host granted *this* domain —
//! the live handle-table entries as `(handle, type_id)`. It confers no authority (the guest already
//! holds every handle it sees), so it is ambient and safe (DESIGN.md §7). These run on **both**
//! engines (Bytecode and Cranelift) through `temen-runtime`'s shared `CAP_SELF_TYPE_ID` dispatch.

use std::sync::Arc;
use temen_ir::{cap_id, handles};
use temen_kernel::ContextExit;
use temen_runtime::{
    compile_bytecode, compile_cranelift, run as run_runtime, GrantKind, InitialGrant, RunConfig,
    RunMode, StdPowerbox, STD_HANDLE_EXIT, STD_HANDLE_STDIN, STD_HANDLE_STDOUT,
};
use temen_text::parse_module;
use temen_verify::verify_module;

/// Grant the standard 3-handle powerbox (stdout, stdin, exit) in order; the handle values are the
/// entry's arguments.
fn grant3_cfg(mode: RunMode) -> (RunConfig, [i64; 3], Arc<StdPowerbox>) {
    let pb = StdPowerbox::new(Vec::new());
    let cfg = RunConfig {
        mode,
        caps: pb.clone(),
        initial_grants: vec![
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
                name: "exit".into(),
                kind: GrantKind::Host {
                    type_id: cap_id::EXIT,
                    inner_handle: STD_HANDLE_EXIT,
                },
            },
        ],
        ..RunConfig::default()
    };
    let args = [0u32, 1, 2].map(|s| handles::pack(s, 1) as i32 as i64);
    (cfg, args, pb)
}

/// Parse + verify, round-trip the text form, then run entry 0 on **both** engines with the 3-handle
/// powerbox; assert they agree and return the results.
fn run(src: &str) -> Vec<i64> {
    let m = parse_module(src).expect("parse");
    verify_module(&m).expect("verify");
    assert_eq!(
        parse_module(&temen_text::print_module(&m)).expect("reparse"),
        m,
        "self.* must round-trip through the text form"
    );

    let (bc_cfg, bc_args, _) = grant3_cfg(RunMode::Cooperative);
    let bc = match run_runtime(
        compile_bytecode(&m).expect("compile bytecode"),
        0,
        &bc_args,
        bc_cfg,
    )
    .exit
    {
        ContextExit::Returned(v) => v,
        other => panic!("bytecode did not return: {other:?}"),
    };

    let (jit_cfg, jit_args, _) = grant3_cfg(RunMode::Parallel);
    let jit = match run_runtime(
        compile_cranelift(&m).expect("compile cranelift"),
        0,
        &jit_args,
        jit_cfg,
    )
    .exit
    {
        ContextExit::Returned(v) => v,
        other => panic!("cranelift did not return: {other:?}"),
    };
    assert_eq!(bc, jit, "bytecode and Cranelift must agree on self.*");
    bc
}

/// `self.count` reports exactly the number of capabilities the host granted this domain.
#[test]
fn count_reflects_the_granted_powerbox() {
    let src = "func (i32, i32, i32) -> (i32) {\n\
               block 0 (v0: i32, v1: i32, v2: i32) {\n\
               \x20 v3 = self.count\n\
               \x20 return v3\n\
                 }\n\
               }\n";
    assert_eq!(run(src), vec![3], "three handles were granted");
}

/// `self.get(i)` yields the i-th held capability's `(handle, type_id)`. Entry 2 (the 3rd grant)
/// is Exit, so its `type_id` is `cap_id::EXIT == 1`.
#[test]
fn get_reports_the_interface_type_id() {
    let src = "func (i32, i32, i32) -> (i32) {\n\
               block 0 (v0: i32, v1: i32, v2: i32) {\n\
               \x20 v3 = i32.const 2\n\
               \x20 v4, v5 = self.get v3\n\
               \x20 return v5\n\
                 }\n\
               }\n";
    assert_eq!(run(src), vec![1], "entry 2 is Exit (type_id 1)");
}

/// The *handle* `self.get` returns is the very handle the host granted — so a guest can use what
/// it discovers. Entry 2's handle must equal `v2` (the exit handle); the program returns their
/// difference, so a passing run is `0`.
#[test]
fn get_returns_the_usable_granted_handle() {
    let src = "func (i32, i32, i32) -> (i32) {\n\
               block 0 (v0: i32, v1: i32, v2: i32) {\n\
               \x20 v3 = i32.const 2\n\
               \x20 v4, v5 = self.get v3\n\
               \x20 v6 = i32.sub v4 v2\n\
               \x20 return v6\n\
                 }\n\
               }\n";
    assert_eq!(
        run(src),
        vec![0],
        "the discovered handle equals the granted one"
    );
}

/// An out-of-range index is fail-closed on **both** engines (the guest bounds it by the count).
#[test]
fn get_out_of_range_traps() {
    let src = "func (i32, i32, i32) -> (i32) {\n\
               block 0 (v0: i32, v1: i32, v2: i32) {\n\
               \x20 v3 = i32.const 99\n\
               \x20 v4, v5 = self.get v3\n\
               \x20 return v5\n\
                 }\n\
               }\n";
    let m = parse_module(src).expect("parse");
    verify_module(&m).expect("verify");

    let (bc_cfg, bc_args, _) = grant3_cfg(RunMode::Cooperative);
    let bc = run_runtime(
        compile_bytecode(&m).expect("compile bytecode"),
        0,
        &bc_args,
        bc_cfg,
    )
    .exit;
    assert!(
        matches!(bc, ContextExit::Trapped(_)),
        "out-of-range self.get must fail closed (bytecode), got {bc:?}"
    );

    let (jit_cfg, jit_args, _) = grant3_cfg(RunMode::Parallel);
    let jit = run_runtime(
        compile_cranelift(&m).expect("compile cranelift"),
        0,
        &jit_args,
        jit_cfg,
    )
    .exit;
    assert!(
        matches!(jit, ContextExit::Trapped(_)),
        "out-of-range self.get must trap on the JIT too, got {jit:?}"
    );
    assert_eq!(bc, jit, "trap kinds must match across engines");
}

/// The reflection intrinsics survive the binary form (`temen-encode`) — opcodes 0x7A/0x7B/0x7E
/// (`count`/`get`/`resolve`) round-trip, through text and binary.
#[test]
fn binary_round_trip() {
    let src = "memory 15\n\
               func (i32) -> (i32) {\n\
               block 0 (v0: i32) {\n\
               \x20 v1 = self.count\n\
               \x20 v2 = i32.const 0\n\
               \x20 v3, v4 = self.get v2\n\
               \x20 v5 = i64.const 0\n\
               \x20 v6 = i64.const 4\n\
               \x20 v7 = self.resolve v5 v6\n\
               \x20 v8 = self.label v3 v5 v6\n\
               \x20 return v1\n\
                 }\n\
               }\n";
    let m = parse_module(src).expect("parse");
    // Text print → re-parse is identity (covers `self.resolve`'s grammar).
    assert_eq!(
        parse_module(&temen_text::print_module(&m)).expect("reparse"),
        m,
        "self.* must round-trip through the text form"
    );
    let bytes = temen_encode::encode_module(&m);
    let back = temen_encode::decode_module(&bytes).expect("decode");
    assert_eq!(back, m, "self.* must round-trip through the binary form");
}

/// `self.label` is the reverse of the name directory: a labeled handle yields its UTF-8 label
/// bytes, while a forged handle fails cleanly with `-ENOENT` — on both engines.
#[test]
fn cap_label_round_trips_and_misses() {
    let src = "memory 16\n\
               func (i32, i32, i32) -> (i32, i32) {\n\
               block 0 (v0: i32, v1: i32, v2: i32) {\n\
               \x20 ptr = i64.const 16384\n\
               \x20 cap = i64.const 16\n\
               \x20 n_ok = self.label v0 ptr cap\n\
               \x20 bad = i32.const 99999\n\
               \x20 n_miss = self.label bad ptr cap\n\
               \x20 return n_ok, n_miss\n\
                 }\n\
               }\n";
    let m = parse_module(src).expect("parse");
    verify_module(&m).expect("verify");

    for (label, eng, mode) in [
        (
            "bytecode",
            compile_bytecode(&m).expect("bytecode"),
            RunMode::Cooperative,
        ),
        (
            "cranelift",
            compile_cranelift(&m).expect("cranelift"),
            RunMode::Parallel,
        ),
    ] {
        let (cfg, args, _) = grant3_cfg(mode);
        let out = run_runtime(eng, 0, &args, cfg);
        assert_eq!(
            out.exit,
            ContextExit::Returned(vec![6, 0]),
            "{label}: labeled stdout returns 6, unknown handle returns 0"
        );
        let bytes = out
            .memory
            .as_ref()
            .expect("memory")
            .read_vec(16384, 6)
            .expect("read label");
        assert_eq!(bytes, b"stdout", "{label}: label bytes match");
    }
}

/// The capstone: a guest **discovers a capability it holds and uses it** at runtime, with no
/// compile-time knowledge of which handle it is — on **both** engines. It reflects entry 0, confirms
/// it's a `Stream` (`type_id == 0`), and writes "hi" through the *discovered* handle; the bytes
/// reaching each powerbox's stdout prove the discovered handle is a usable capability.
#[test]
fn discover_then_use_a_granted_capability() {
    let src = "memory 16\n\
               data 16384 \"hi\"\n\
               func (i32, i32, i32) -> (i32) {\n\
               block 0 (v0: i32, v1: i32, v2: i32) {\n\
               \x20 v3 = i32.const 0\n\
               \x20 v4, v5 = self.get v3\n\
               \x20 v6 = i64.const 16384\n\
               \x20 v7 = i64.const 2\n\
               \x20 v8 = call.cap 0 1 (i64, i64) -> (i64) v4(v6, v7)\n\
               \x20 return v5\n\
                 }\n\
               }\n";
    let m = parse_module(src).expect("parse");
    verify_module(&m).expect("verify");

    let (bc_cfg, bc_args, bc_pb) = grant3_cfg(RunMode::Cooperative);
    let bc = run_runtime(
        compile_bytecode(&m).expect("compile bytecode"),
        0,
        &bc_args,
        bc_cfg,
    )
    .exit;
    assert_eq!(
        bc,
        ContextExit::Returned(vec![0]),
        "entry 0 reflects as a Stream (bytecode)"
    );
    assert_eq!(
        bc_pb.stdout(),
        b"hi",
        "wrote through the discovered handle (bytecode)"
    );

    let (jit_cfg, jit_args, jit_pb) = grant3_cfg(RunMode::Parallel);
    let jit = run_runtime(
        compile_cranelift(&m).expect("compile cranelift"),
        0,
        &jit_args,
        jit_cfg,
    )
    .exit;
    assert_eq!(
        jit,
        ContextExit::Returned(vec![0]),
        "entry 0 reflects as a Stream (JIT)"
    );
    assert_eq!(
        jit_pb.stdout(),
        b"hi",
        "wrote through the discovered handle (JIT)"
    );
}
