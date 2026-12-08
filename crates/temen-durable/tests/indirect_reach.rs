//! #1768 — how a transform reads a `call.dyn` ([`IndirectReach`]).

#[path = "support/rt.rs"]
mod rt;

use rt::TestHost;
use temen_durable::{
    init_durable_window, transform, write_state, IndirectReach, TransformOpts, BARRIER_SP,
    STATE_UNWINDING,
};
use temen_ir::durable_abi::ShadowArena;
use temen_ir::{Inst, Memory, Module, Terminator};
use temen_kernel::Trap;

const TEST_ARENA: ShadowArena = ShadowArena::new(16448, 65536);
const SIZE_LOG2: u8 = 18;
const WINDOW: usize = 1 << SIZE_LOG2;

const SRC: &str = r#"
export 0 func "entry" 0
func (i32, i32) -> (i64) {
block 0 (v0: i32, v1: i32) {
  v2 = call 1 (v0)
  v3 = call.dyn (i32) -> (i64) v1 (v0)
  v4 = i64.add v2 v3
  return v4
  }
}
func (i32) -> (i64) {
block 0 (v0: i32) {
  v1 = call.cap 2 0 () -> (i64) v0 ()
  v2 = i64.const 16448
  v3 = i64.load v2
  return v3
  }
}
func (i32) -> (i64) {
block 0 (v0: i32) {
  v1 = i64.const 7
  return v1
  }
}
"#;

fn module(src: &str) -> Module {
    let mut m = temen_text::parse_module(src).expect("parse");
    m.memory = Some(Memory {
        size_log2: SIZE_LOG2,
        shadow: Some(TEST_ARENA),
    });
    m
}

fn is_site(i: &Inst) -> bool {
    matches!(
        i,
        Inst::CapCall(c) if c.type_id == temen_ir::cap_id::CLOCK && c.op == 0
    )
}

fn is_barrier_over(f: &temen_ir::Func, body: u32) -> bool {
    f.blocks.len() == 1
        && f.blocks[0]
            .insts
            .iter()
            .any(|i| matches!(i, Inst::Call { func, .. } if *func == body))
        && matches!(f.blocks[0].term, Terminator::Return(_))
}

fn run(m: &Module, func: u32, slot: i32) -> i64 {
    let mut host = TestHost::new();
    host.set_clock_ns(1000);
    let clk = host.grant_clock();
    let (r, window, _) = host.run_capture(
        m,
        func,
        &[i64::from(clk), i64::from(slot)],
        1_000_000,
        &init_durable_window(WINDOW, TEST_ARENA),
        SIZE_LOG2,
    );
    let sp = TEST_ARENA.region_base(0) as usize;
    assert_eq!(
        window[sp..sp + 8],
        TEST_ARENA.frame_base(0).to_le_bytes(),
        "every barrier restored the shadow stack it found"
    );
    r.expect("runs").remove(0)
}

#[test]
fn a_fork_instruments_no_call_dyn_that_only_a_forged_index_takes_to_a_site() {
    let m = module(SRC);
    let fork = transform(&m, &TransformOpts::fork(&is_site)).expect("transform");
    temen_verify::verify_module(&fork.module).expect("verify");

    assert_eq!(fork.body, vec![3, 4, 2]);
    assert!(is_barrier_over(&fork.module.funcs[0], 3));
    assert!(is_barrier_over(&fork.module.funcs[1], 4));
    assert_eq!(fork.module.exports[0].func, 3, "a host enters the body");
    assert_eq!(fork.module.funcs[2], m.funcs[2], "`pure` never suspends");
    let calls_site_body = fork.module.funcs[3]
        .blocks
        .iter()
        .flat_map(|b| &b.insts)
        .any(|i| matches!(i, Inst::Call { func: 4, .. }));
    assert!(calls_site_body, "`entry`'s body calls `site`'s body");

    let freeze_reading = TransformOpts {
        indirect: IndirectReach::Signature,
        ..TransformOpts::fork(&is_site)
    };
    let by_sig = transform(&m, &freeze_reading).expect("transform");
    assert_eq!(by_sig.body, vec![0, 1, 2]);
    assert_eq!(by_sig.module.funcs.len(), 3);
    assert!(
        by_sig.module.funcs[0].blocks.len() > fork.module.funcs[3].blocks.len(),
        "the by-signature reading instruments the `call.dyn` too"
    );
}

#[test]
fn a_barrier_computes_what_its_body_computes_and_holds_the_shadow_stack_occupied() {
    let fork = transform(&module(SRC), &TransformOpts::fork(&is_site)).expect("transform");
    let empty = TEST_ARENA.frame_base(0) as i64;
    let entry = fork.body[0];
    assert_eq!(run(&fork.module, entry, 2), empty + 7);
    assert_eq!(run(&fork.module, entry, 1), empty + BARRIER_SP as i64);
    assert_eq!(run(&fork.module, 0, 2), BARRIER_SP as i64 + 7);
}

#[test]
fn a_taken_address_makes_its_signature_a_suspend_point_and_needs_no_barrier() {
    let src = SRC.replace(
        "  v3 = call.dyn (i32) -> (i64) v1 (v0)",
        "  v5 = ref.func 1\n  v3 = call.dyn (i32) -> (i64) v5 (v0)",
    );
    let m = module(&src);
    let fork = transform(&m, &TransformOpts::fork(&is_site)).expect("transform");
    temen_verify::verify_module(&fork.module).expect("verify");
    assert_eq!(fork.body, vec![3, 1, 2]);
    assert!(is_barrier_over(&fork.module.funcs[0], 3));
    let empty = TEST_ARENA.frame_base(0) as i64;
    assert_eq!(run(&fork.module, fork.body[0], 0), 2 * empty);
}

#[test]
fn an_index_the_data_image_holds_is_taken_like_a_ref_func() {
    let mut m = module(SRC);
    m.data = vec![temen_ir::Data {
        offset: 70000,
        readonly: true,
        bytes: 1u32.to_le_bytes().to_vec(),
    }];
    m.data_funcref_slots = vec![70000];
    let fork = transform(&m, &TransformOpts::fork(&is_site)).expect("transform");
    temen_verify::verify_module(&fork.module).expect("verify");
    assert_eq!(
        fork.body,
        vec![3, 1, 2],
        "as when `entry` takes `site`'s address"
    );
    assert!(is_barrier_over(&fork.module.funcs[0], 3));
    let empty = TEST_ARENA.frame_base(0) as i64;
    assert_eq!(run(&fork.module, fork.body[0], 1), 2 * empty);
}

#[test]
fn a_freeze_that_reaches_a_barrier_traps_rather_than_writes() {
    const SMALL_LOG2: u8 = 13;
    let arena = ShadowArena::new(4096, 8192);
    let mut m = temen_text::parse_module(&SRC.replace("16448", "4096")).expect("parse");
    m.memory = Some(Memory {
        size_log2: SMALL_LOG2,
        shadow: Some(arena),
    });
    let fork = transform(&m, &TransformOpts::fork(&is_site)).expect("transform");
    temen_verify::verify_module(&fork.module).expect("verify");
    assert!(is_barrier_over(&fork.module.funcs[1], fork.body[1]));

    let mut win = init_durable_window(1 << SMALL_LOG2, arena);
    write_state(&mut win, arena, STATE_UNWINDING);
    let mut host = TestHost::new();
    let clk = host.grant_clock();
    let (r, left, _) = host.run_capture(
        &fork.module,
        1,
        &[i64::from(clk)],
        1_000_000,
        &win,
        SMALL_LOG2,
    );
    assert_eq!(r, Err(Trap::Unreachable), "the unwind check traps");
    assert!(
        left[..arena.base as usize].iter().all(|&b| b == 0),
        "no frame landed in the guest's memory"
    );
}
