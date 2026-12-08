//! #2113 — the JIT's **compile-once** entries meter the default fuel, as the per-call ones do.
//!
//! [`PowerboxProgram`] and [`JitSession`] compile their code once and run it many times, so their
//! code charges a fuel cell that outlives each run: every run re-arms it from that run's own node,
//! which [`Host::begin_activation`] grants [`DEFAULT_FUEL`], and hands back what it did not burn. A
//! guest reads its fuel with `fuel.remaining` (self op 13): `i64::MAX` when its code meters nothing,
//! else what is left of the activation's grant.

use temen_ir::Module;
use temen_kernel::DEFAULT_FUEL;
use temen_run::{run_powerbox, Outcome, PowerboxProgram, Value};
use temen_text::parse_module;
use temen_verify::verify_module;

/// `_start` returns what `fuel.remaining` reads at its entry.
const FUEL_READBACK: &str = "\
memory 16
export 0 func \"_start\" 0
func () -> (i64) {
block 0 () {
  vz = i32.const 0
  vr = call.cap 4294967295 12 () -> (i64) vz ()
  return vr
  }
}
";

fn load(src: &str) -> Module {
    let m = parse_module(src).expect("parse");
    verify_module(&m).expect("verify");
    m
}

fn readback(outcome: &Outcome) -> i64 {
    match outcome {
        Outcome::Returned(v) => match v.as_slice() {
            [Value::I64(r)] => *r,
            other => panic!("one i64, not {other:?}"),
        },
        other => panic!("a return, not {other:?}"),
    }
}

/// A [`PowerboxProgram`] run reads the default grant, less what it has burned, exactly as the same
/// program run once through [`run_powerbox`] does — and every run starts from a fresh grant.
#[test]
fn a_powerbox_program_meters_the_default_fuel_on_every_run() {
    let m = load(FUEL_READBACK);
    let once = readback(&run_powerbox(&m, b"").expect("run_powerbox").outcome);
    assert!(
        once > 0 && once <= DEFAULT_FUEL as i64,
        "the one-shot run meters the default fuel: {once}"
    );
    let mut prog = PowerboxProgram::compile(m).expect("compile");
    for run in 0..3 {
        let r = readback(&prog.run(b"").expect("run").outcome);
        assert_eq!(
            r, once,
            "run {run}: the cached code meters as the one-shot code does"
        );
    }
}

/// Each [`DomainSession`] prompt is an activation with the default grant, and a compacted module
/// charges the same cell, so a prompt after `compact_jit()` reads what one before it did.
#[test]
fn a_jit_session_meters_the_default_fuel_across_prompts_and_compaction() {
    use temen_ir::DEFAULT_RESERVED_LOG2;
    use temen_kernel::{ContextExit, Limits};
    use temen_runtime::{
        compile_cranelift, DomainSession, GrantKind, InitialGrant, JitGrantConfig, RunConfig,
        RunMode,
    };

    let base = load(FUEL_READBACK);
    let eng = compile_cranelift(&base).expect("compile");
    let cfg = RunConfig {
        mode: RunMode::Parallel,
        reserved_size_log2: Some(DEFAULT_RESERVED_LOG2),
        limits: Limits {
            fuel: DEFAULT_FUEL,
            ..Limits::default()
        },
        initial_grants: vec![InitialGrant {
            name: "jit".into(),
            kind: GrantKind::Jit(JitGrantConfig::new(0)),
        }],
        ..RunConfig::default()
    };
    let mut session = DomainSession::new(eng, cfg).expect("session");
    let prompt = |s: &mut DomainSession| {
        s.reset_prompt_activation(DEFAULT_FUEL, false);
        match s.call_func(0, &[]).exit {
            ContextExit::Returned(v) => v[0],
            other => panic!("a return, not {other:?}"),
        }
    };
    let first = prompt(&mut session);
    assert!(
        first > 0 && first <= DEFAULT_FUEL as i64,
        "a prompt meters the default fuel: {first}"
    );
    assert_eq!(prompt(&mut session), first, "the next prompt starts afresh");
    let _ = session.compact_jit();
    assert_eq!(
        prompt(&mut session),
        first,
        "the compacted code charges the same cell"
    );
}

/// `func 0 (mode, h)`: mode 0 makes a fiber, resumes it once (it suspends) and answers its handle;
/// mode 1 resumes `h`, making nothing, and answers what the resume did.
const LEAVES_A_FIBER: &str = "\
memory 16
func (i64, i64) -> (i64) {
block 0 (vm: i64, vh: i64) {
  vz = i64.const 0
  vis0 = i64.eq vm vz
  br_if vis0 1() 2(vh)
}
block 1 () {
  v0 = ref.func 1
  v1 = i64.const 4096
  v2 = cont.new v0 v1
  v3 = i64.const 10
  v4, v5 = cont.resume v2 v3
  return v2
}
block 2 (vh2: i64) {
  v7 = i64.const 7
  v8, v9 = cont.resume vh2 v7
  return v9
  }
}
func (i64, i64) -> (i64) {
block 0 (a: i64, b: i64) {
  x = suspend b
  c = i64.const 100
  r = i64.add x c
  return r
  }
}
";

/// #3020 — a session prompt reset with `clear_fibers = true` discards fibers left suspended by an
/// earlier prompt: trying to resume that handle traps `FiberFault`, as a fresh run does.
#[test]
fn a_jit_session_prompt_cannot_resume_an_earlier_prompts_fiber() {
    use temen_ir::DEFAULT_RESERVED_LOG2;
    use temen_kernel::{ContextExit, Trap};
    use temen_runtime::{
        compile_cranelift, DomainSession, GrantKind, InitialGrant, JitGrantConfig, RunConfig,
        RunMode,
    };

    let base = load(LEAVES_A_FIBER);
    let eng = compile_cranelift(&base).expect("compile");
    let cfg = RunConfig {
        mode: RunMode::Parallel,
        reserved_size_log2: Some(DEFAULT_RESERVED_LOG2),
        initial_grants: vec![InitialGrant {
            name: "jit".into(),
            kind: GrantKind::Jit(JitGrantConfig::new(0)),
        }],
        ..RunConfig::default()
    };
    let mut session = DomainSession::new(eng, cfg).expect("session");
    session.reset_prompt_activation(DEFAULT_FUEL, true);
    let ContextExit::Returned(v) = session.call_func(0, &[0, 0]).exit else {
        panic!("prompt 1 returns its fiber's handle")
    };
    session.reset_prompt_activation(DEFAULT_FUEL, true);
    let out = session.call_func(0, &[1, v[0]]).exit;
    assert_eq!(
        out,
        ContextExit::Trapped(Trap::FiberFault),
        "prompt 2 resumed prompt 1's fiber: {out:?}"
    );
    let bc_out =
        temen_runtime::run_module(&base, 0, &[1, v[0]], temen_runtime::RunConfig::default())
            .expect("bytecode compiles a fiber module");
    assert_eq!(
        bc_out.exit,
        ContextExit::Trapped(Trap::FiberFault),
        "the bytecode engine: {:?}",
        bc_out.exit
    );
}
