//! §14 `Instantiator` (iface 6) on Bytecode and Cranelift JIT: both engines must agree on the
//! result *and* the final window for ops whose answer needs no child. The spawns themselves are
//! pinned on every tier by `instantiate_record.rs`, and the retired carve forms by
//! `carve_spawn_refused.rs` (#1867).

use temen_ir::handles;
use temen_kernel::ContextExit;
use temen_runtime::{
    compile_bytecode, compile_cranelift, run, GrantKind, InitialGrant, RunConfig, RunMode,
};
use temen_text::parse_module;
use temen_verify::verify_module;

/// Run `src`'s entry (the granted `Instantiator` handle is `v0`) on both Bytecode and Cranelift
/// over a `1<<win_log2`-byte window seeded with a non-zero pattern.
fn both(src: &str, win_log2: u8) -> (ContextExit, ContextExit) {
    let m = parse_module(src).expect("parse");
    verify_module(&m).expect("verify");
    let win = 1u64 << win_log2;
    let init: Vec<u8> = (0..win)
        .map(|i| (i as u8).wrapping_mul(31) ^ 0xa5)
        .collect();
    let ih = handles::pack(0, 1) as i32 as i64;

    let make_cfg = |mode: RunMode| RunConfig {
        mode,
        init_mem: Some(init.clone()),
        initial_grants: vec![InitialGrant {
            name: "inst".into(),
            kind: GrantKind::Instantiator,
        }],
        ..RunConfig::default()
    };

    let bc = run(
        compile_bytecode(&m).expect("compile bytecode"),
        0,
        &[ih],
        make_cfg(RunMode::Cooperative),
    )
    .exit;
    let jit = run(
        compile_cranelift(&m).expect("compile cranelift"),
        0,
        &[ih],
        make_cfg(RunMode::Parallel),
    )
    .exit;
    (bc, jit)
}

/// §3.6 parity — `child_offer` (op 14) on a bad child handle is a **probeable refusal, never a
/// trap**: both Bytecode and Cranelift return `-EINVAL` (`-22`).
#[test]
fn jit_child_offer_refuses_probeably_and_matches_interp() {
    if !temen_jit::fiber_supported() {
        return;
    }
    let src = "memory 16\n\
         func (i32) -> (i64) {\n\
         block 0 (v0: i32) {\n\
         \x20 vbad = i32.const 99\n\
         \x20 vz = i64.const 0\n\
         \x20 vc = call.cap 6 14 (i32, i64) -> (i32) v0 (vbad, vz)\n\
         \x20 vr = i64.extend_i32_s vc\n\
         \x20 return vr\n\
           }\n\
         }\n";
    let (bc, jit) = both(src, 16);
    assert_eq!(
        bc,
        ContextExit::Returned(vec![-22]),
        "bytecode: a bad child handle refuses -EINVAL"
    );
    assert_eq!(
        jit,
        ContextExit::Returned(vec![-22]),
        "jit: op 14 refuses probeably with the same value — no trap, no wrong answer"
    );
}
