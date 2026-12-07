//! #2360 — **a handle closed before a freeze stays closed after the thaw**, across every runtime
//! engine (Cooperative Bytecode, Parallel Bytecode, and Cranelift) and cross-engine thaws.
//!
//! A closed slot keeps its generation counter (D37): a later use of the handle answers `-EBADF`
//! (`handle_revoked`), and only a generation the slot never issued traps as a forgery. A v56
//! durable freeze carries every slot's counter, so the thawed table tells the two apart as the
//! frozen one did.

use temen_durable::{init_durable_window, transform_module_assume_confined};
use temen_ir::{cap_id, handles, Module};
use temen_kernel::ContextExit;
use temen_runtime::module_digest;
use temen_runtime::{
    compile_bytecode, compile_cranelift, run, thaw, Engine, GrantKind, InitialGrant, RunConfig,
    RunMode, StdPowerbox, STD_HANDLE_CLOCK, STD_HANDLE_STDOUT,
};

const SIZE_LOG2: u8 = 18;
const WINDOW: usize = 1 << SIZE_LOG2;
const TEST_ARENA: temen_ir::durable_abi::ShadowArena =
    temen_ir::durable_abi::ShadowArena::new(16448, 65536);
/// `-EBADF`, what a use of a closed handle answers.
const EBADF: i64 = -9;

/// func 0 `() -> (i64)`. With `FLIP` it stores `UNWINDING` into the freeze word just before the
/// clock read, so the freeze lands there.
const SRC: &str = "memory 18 shadow 16448 65536
func () -> (i64) {
block 0 () {
  vout = i32.const OUT_H
  vclk = i32.const CLK_H
  vcl = call.cap 0 2 () -> (i64) vout ()
FLIP
  vz = i32.const 0
  vt = call.cap 2 0 (i32) -> (i64) vclk (vz)
  vbuf = i64.const 70000
  vlen = i64.const 0
  vw = call.cap 0 1 (i64, i64) -> (i64) vout (vbuf, vlen)
  return vw
  }
}
";

fn instrumented(flip: bool) -> (Module, [u8; 32]) {
    let flip = if flip {
        let word = TEST_ARENA.freeze_word().expect("the arena holds the word");
        format!("  vsa = i64.const {word}\n  vsu = i32.const 1\n  i32.store vsa vsu")
    } else {
        String::new()
    };
    let src = SRC
        .replace("OUT_H", &handles::pack(0, 1).to_string())
        .replace("CLK_H", &handles::pack(1, 1).to_string())
        .replace("FLIP", &flip);
    let m = temen_text::parse_module(&src).expect("parse");
    let inst = transform_module_assume_confined(&m).expect("transform");
    temen_verify::verify_module(&inst).expect("verify");
    let digest = module_digest(&inst);
    (inst, digest)
}

fn compile_engine(m: &Module, cranelift: bool) -> Engine {
    if cranelift {
        compile_cranelift(m).expect("compile cranelift")
    } else {
        compile_bytecode(m).expect("compile bytecode")
    }
}

fn make_cfg(mode: RunMode, digest: [u8; 32], init_mem: Option<Vec<u8>>) -> RunConfig {
    let pb = StdPowerbox::new(Vec::new());
    let mut cfg = RunConfig {
        mode,
        init_mem,
        module_digest: Some(digest),
        strict_powerbox: true,
        caps: pb,
        initial_grants: vec![
            InitialGrant {
                name: "stdout".into(),
                kind: GrantKind::Host {
                    type_id: cap_id::STREAM,
                    inner_handle: STD_HANDLE_STDOUT,
                },
            },
            InitialGrant {
                name: "clock".into(),
                kind: GrantKind::Host {
                    type_id: cap_id::CLOCK,
                    inner_handle: STD_HANDLE_CLOCK,
                },
            },
        ],
        ..RunConfig::default()
    };
    cfg.limits.fuel = 50_000_000;
    cfg
}

/// **Each engine's freeze thaws on each engine to `-EBADF`.**
#[test]
fn a_handle_closed_before_the_freeze_answers_ebadf_after_the_thaw() {
    let lanes = [
        ("bytecode-coop", RunMode::Cooperative, false),
        ("bytecode-parallel", RunMode::Parallel, false),
        ("cranelift", RunMode::Parallel, true),
    ];
    let (plain, plain_digest) = instrumented(false);
    let (flip_m, flip_digest) = instrumented(true);
    let window = init_durable_window(WINDOW, TEST_ARENA);

    for (src_name, src_mode, src_cl) in lanes {
        let base = run(
            compile_engine(&plain, src_cl),
            0,
            &[],
            make_cfg(src_mode, plain_digest, Some(window.clone())),
        );
        assert_eq!(
            base.exit,
            ContextExit::Returned(vec![EBADF]),
            "{src_name}: uninterrupted run"
        );

        let frozen = run(
            compile_engine(&flip_m, src_cl),
            0,
            &[],
            make_cfg(src_mode, flip_digest, Some(window.clone())),
        );
        let snap = frozen
            .snapshot
            .unwrap_or_else(|| panic!("{src_name}: expected freeze snapshot"));
        assert_eq!(
            frozen.powerbox.slot_generations,
            vec![1, 1],
            "{src_name}: closed slot 0 keeps its generation counter"
        );
        assert_eq!(
            frozen.powerbox.live_slots,
            vec![1],
            "{src_name}: only slot 1 (clock) remains live"
        );

        for (dst_name, dst_mode, dst_cl) in lanes {
            let mut thaw_cfg = RunConfig {
                mode: dst_mode,
                module_digest: Some(flip_digest),
                strict_powerbox: true,
                caps: StdPowerbox::new(Vec::new()),
                initial_slot_generations: frozen.powerbox.slot_generations.clone(),
                initial_grant_slots: vec![1],
                initial_grants: vec![InitialGrant {
                    name: "clock".into(),
                    kind: GrantKind::Host {
                        type_id: cap_id::CLOCK,
                        inner_handle: STD_HANDLE_CLOCK,
                    },
                }],
                ..RunConfig::default()
            };
            thaw_cfg.limits.fuel = 50_000_000;
            let thawed = thaw(
                compile_engine(&flip_m, dst_cl),
                flip_digest,
                0,
                &snap,
                thaw_cfg,
            )
            .unwrap_or_else(|e| panic!("{src_name} -> {dst_name}: thaw failed: {e}"));
            assert_eq!(
                thawed.exit,
                ContextExit::Returned(vec![EBADF]),
                "{src_name} -> {dst_name}: the closed handle is still closed, not a forgery"
            );
            assert!(
                thawed.snapshot.is_none(),
                "{src_name} -> {dst_name}: completed thaw should not emit snapshot"
            );
        }
    }
}
