//! §5 W3 / §23-D57 — **multi-vCPU trap-origin attribution**. A trap on a `thread.spawn`ed worker
//! vCPU propagates to its `thread.join`er — so a naive backtrace would name the *join site*, not
//! where the guest actually trapped. Both Bytecode and Cranelift record the worker's origin frame
//! on the run-scoped `DomainWorld`, so `RunOutput::trap_backtrace` names the worker's faulting
//! line identically across engines.

#![cfg(any(all(unix, target_arch = "x86_64"), all(unix, target_arch = "aarch64")))]

use temen_kernel::{ContextExit, Trap};
use temen_runtime::{compile_bytecode, compile_cranelift, run, RunConfig, RunMode};
use temen_text::parse_module;

/// Root spawns worker `func1(sp, arg)` and joins it; the worker divides by zero. The join propagates
/// the trap to the root — but the **origin** is the worker's div at line 70, not the root's join at
/// line 30.
const WORKER_DIV0: &str = "func () -> (i64) {\n\
    block 0 () {\n\
    \x20 v0 = i64.const 4096\n\
    \x20 v1 = i64.const 0\n\
    \x20 v2 = thread.spawn 1 v0 v1\n\
    \x20 v3_st, v3 = thread.join v2\n\
    \x20 return v3\n\
      }\n\
    }\n\
    func (i64, i64) -> (i64) {\n\
    block 0 (v0: i64, v1: i64) {\n\
    \x20 v2 = i64.const 0\n\
    \x20 v3 = i64.div_s v1 v2\n\
    \x20 return v3\n\
      }\n\
    }\n\
    debug.file 0 \"t.c\"\n\
    debug.fname 0 \"root\"\n\
    debug.fname 1 \"worker\"\n\
    debug.loc 0 0 1 0 30 3\n\
    debug.loc 1 0 1 0 70 3\n";

#[test]
fn bytecode_names_the_worker_origin_not_the_join_site() {
    let m = parse_module(WORKER_DIV0).expect("parse");
    temen_verify::verify_module(&m).expect("verify");
    for mode in [RunMode::Cooperative, RunMode::Parallel] {
        let out = run(
            compile_bytecode(&m).expect("compile bytecode"),
            0,
            &[],
            RunConfig {
                mode,
                ..RunConfig::default()
            },
        );
        assert_eq!(out.exit, ContextExit::Trapped(Trap::DivByZero), "{mode:?}");
        let top = out
            .trap_backtrace
            .first()
            .unwrap_or_else(|| panic!("{mode:?}: missing trap backtrace"));
        assert_eq!(
            (top.func, top.func_name.as_deref(), top.file.as_str(), top.line),
            (1, Some("worker"), "t.c", 70),
            "{mode:?}: the origin is the worker's div (func 1, line 70), not the root's join (line 30)"
        );
    }
}

#[test]
fn bytecode_and_jit_agree_on_the_worker_trap_origin() {
    let m = parse_module(WORKER_DIV0).expect("parse");
    temen_verify::verify_module(&m).expect("verify");

    let bc = run(
        compile_bytecode(&m).expect("compile bytecode"),
        0,
        &[],
        RunConfig {
            mode: RunMode::Parallel,
            ..RunConfig::default()
        },
    );
    let jit = run(
        compile_cranelift(&m).expect("compile cranelift"),
        0,
        &[],
        RunConfig {
            mode: RunMode::Parallel,
            ..RunConfig::default()
        },
    );
    assert_eq!(bc.exit, ContextExit::Trapped(Trap::DivByZero));
    assert_eq!(jit.exit, ContextExit::Trapped(Trap::DivByZero));

    let bc_top = bc.trap_backtrace.first().expect("bytecode innermost frame");
    let jit_top = jit.trap_backtrace.first().expect("JIT innermost frame");
    assert_eq!(
        (
            bc_top.func,
            bc_top.func_name.as_deref(),
            bc_top.file.as_str(),
            bc_top.line,
        ),
        (1, Some("worker"), "t.c", 70),
    );
    assert_eq!(
        (
            jit_top.func,
            jit_top.func_name.as_deref(),
            jit_top.file.as_str(),
            jit_top.line,
        ),
        (1, Some("worker"), "t.c", 70),
        "JIT trap backtrace must name the worker origin (worker at t.c:70), got: {:?}",
        jit.trap_backtrace
    );
}
