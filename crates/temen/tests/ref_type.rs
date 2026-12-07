//! `ValType::Ref` — the opaque 64-bit GC forward-compat reservation (GC.md §6).
//!
//! `ref` is reserved now so a future *precise* GC can name pointer-typed slots without a binary
//! format break. Today there is no instruction that *produces* a `ref` literal, but a `ref` value
//! can still flow as a param/result/block-arg, where it is operationally an opaque `i64`. These
//! tests pin that the type is genuinely wired end-to-end — text + binary round-trip and an
//! identity function that threads a `ref` through and returns it, bit-identically on Bytecode + JIT.

use temen_encode::{decode_module, encode_module};
use temen_jit::{compile_and_run, JitOutcome};
use temen_kernel::ContextExit;
use temen_runtime::{compile_bytecode, compile_cranelift, run, RunConfig, RunMode};
use temen_text::{parse_module, print_module};
use temen_verify::verify_module;

/// `func (ref) -> (ref) { return v0 }` — the minimal program in which a `ref` value exists.
const IDENTITY: &str = "func (ref) -> (ref) {\n\
    block 0 (v0: ref) {\n\
    \x20 return v0\n\
      }\n\
    }\n";

#[test]
fn ref_type_text_and_binary_round_trip() {
    let m = parse_module(IDENTITY).expect("parse ref module");
    verify_module(&m).expect("verify ref module");
    // Text is 1:1 with the IR (§3a): print → parse is the identity.
    assert_eq!(
        parse_module(&print_module(&m)),
        Ok(m.clone()),
        "text round-trip changed the ref module"
    );
    // Binary encode → decode is the identity (the new T_REF tag survives the wire).
    assert_eq!(
        decode_module(&encode_module(&m)),
        Ok(m.clone()),
        "binary round-trip changed the ref module"
    );
    // The type spells as `ref` in the text form.
    assert!(
        print_module(&m).contains("ref"),
        "the ref type must print as `ref`"
    );
}

#[test]
fn ref_value_threads_through_identically_on_interp_and_jit() {
    let m = parse_module(IDENTITY).expect("parse");
    verify_module(&m).expect("verify");

    // A `ref` is an opaque 64-bit word; thread an arbitrary bit-pattern through the identity fn.
    let bits: i64 = 0xDEAD_BEEF_0BAD_F00Du64 as i64;

    let bc = run(
        compile_bytecode(&m).expect("compile bytecode"),
        0,
        &[bits],
        RunConfig::default(),
    )
    .exit;
    assert_eq!(
        bc,
        ContextExit::Returned(vec![bits]),
        "bytecode must return the ref unchanged (opaque i64-width)"
    );

    let cl = run(
        compile_cranelift(&m).expect("compile cranelift"),
        0,
        &[bits],
        RunConfig {
            mode: RunMode::Parallel,
            ..RunConfig::default()
        },
    )
    .exit;
    assert_eq!(
        cl,
        ContextExit::Returned(vec![bits]),
        "cranelift runtime must return the ref unchanged"
    );

    match compile_and_run(&m, 0, &[bits]).expect("jit compile/run") {
        JitOutcome::Returned(slots) => assert_eq!(
            slots,
            vec![bits],
            "the JIT must return the ref slot unchanged (ref lowers as i64)"
        ),
        other => panic!("jit did not return: {other:?}"),
    }
}
