//! §5 W3 / §23-D57 — **per-fiber trap attribution** on the JIT. When a JIT'd guest traps, the engine
//! already symbolizes a source backtrace ([`CompiledModule::last_trap_backtrace`]); this also records
//! *which fiber* was running at the trap instant ([`CompiledModule::last_trap_fiber`]). The fiber
//! identity is captured at the trap (the fiber runtime publishes the running fiber into the trap-capture
//! TLS across the resume seam), so it is correct even under §23-D57 work-stealing migration, where a
//! fiber may resume on a different vCPU thread than it last suspended on — the thread no longer
//! identifies the fiber, but the published handle does.
//!
//! Also cross-checks Bytecode and Cranelift runtime `RunOutput::trap_backtrace` on each trapping
//! module to ensure both engines symbolize the exact faulting source line.

#![cfg(any(all(unix, target_arch = "x86_64"), all(unix, target_arch = "aarch64")))]

use temen_ir::DEFAULT_RESERVED_LOG2;
use temen_jit::{CompiledModule, JitOutcome, TrapKind};
use temen_kernel::{ContextExit, Trap};
use temen_runtime::{compile_bytecode, compile_cranelift, run, RunConfig, RunMode};
use temen_text::parse_module;

fn parse_and_verify(src: &str) -> temen_ir::Module {
    let m = parse_module(src).expect("parse");
    temen_verify::verify_module(&m).expect("verify");
    m
}

fn compile(src: &str) -> CompiledModule {
    let m = parse_and_verify(src);
    CompiledModule::compile_with_reserved(&m, 0, DEFAULT_RESERVED_LOG2).expect("jit compiles")
}

/// Assert `temen-runtime` Bytecode and Cranelift both trap `DivByZero` at `expected_line`.
fn check_runtime_backtrace(src: &str, expected_line: u32) {
    let m = parse_and_verify(src);
    for (label, eng, mode) in [
        (
            "bytecode",
            compile_bytecode(&m).expect("compile bytecode"),
            RunMode::Cooperative,
        ),
        (
            "cranelift",
            compile_cranelift(&m).expect("compile cranelift"),
            RunMode::Parallel,
        ),
    ] {
        let out = run(
            eng,
            0,
            &[],
            RunConfig {
                mode,
                ..RunConfig::default()
            },
        );
        assert_eq!(
            out.exit,
            ContextExit::Trapped(Trap::DivByZero),
            "{label}: expected DivByZero"
        );
        assert!(
            out.trap_backtrace.iter().any(|f| f.line == expected_line),
            "{label}: backtrace should name line {expected_line}: {:?}",
            out.trap_backtrace
        );
    }
}

/// Root creates a fiber (`cont.new` → the first fiber: slot 0, generation 0 → **handle 0**) and resumes
/// it; the fiber divides by zero. The run traps `DivByZero`, the backtrace names the fiber's div line,
/// and the trap is attributed to **fiber 0** — not the root.
const FIBER_DIV0: &str = "func () -> (i32, i64) {\n\
    block 0 () {\n\
    \x20 v0 = ref.func 1\n\
    \x20 v1 = i64.const 4096\n\
    \x20 v2 = cont.new v0 v1\n\
    \x20 v3 = i64.const 7\n\
    \x20 v4, v5 = cont.resume v2 v3\n\
    \x20 return v4 v5\n\
      }\n\
    }\n\
    func (i64, i64) -> (i64) {\n\
    block 0 (v0: i64, v1: i64) {\n\
    \x20 v2 = i64.const 0\n\
    \x20 v3 = i64.div_s v1 v2\n\
    \x20 return v3\n\
      }\n\
    }\n\
    debug.file 0 \"fib.c\"\n\
    debug.fname 1 \"divz\"\n\
    debug.loc 1 0 1 0 30 3\n";

#[test]
fn trap_in_a_resumed_fiber_is_attributed_to_that_fiber() {
    let mut cm = compile(FIBER_DIV0);
    let (outcome, _) = cm.run(&[], None, None).expect("run");
    assert!(
        matches!(outcome, JitOutcome::Trapped(TrapKind::DivByZero)),
        "the fiber's div-by-zero must trap DivByZero, got {outcome:?}"
    );
    assert_eq!(
        cm.last_trap_fiber(),
        Some(0),
        "the trap originated in the first fiber (handle 0), not the root"
    );
    let bt = cm.last_trap_backtrace();
    assert!(
        bt.iter().any(|f| f.line == 30),
        "backtrace should name the fiber's div line (30): {bt:?}"
    );
    check_runtime_backtrace(FIBER_DIV0, 30);
}

/// **Nested resume**: root → fiber A (handle 0) → fiber B (handle 1), and B divides by zero. The
/// running-fiber publication is save/restore-bracketed across each resume, so the innermost running
/// fiber (B) is attributed — pinning the stack discipline that a single-fiber test can't reach.
const NESTED_DIV0: &str = "func () -> (i64) {\n\
    block 0 () {\n\
    \x20 v0 = ref.func 1\n\
    \x20 v1 = i64.const 4096\n\
    \x20 v2 = cont.new v0 v1\n\
    \x20 v3 = i64.const 1\n\
    \x20 v4, v5 = cont.resume v2 v3\n\
    \x20 return v5\n\
      }\n\
    }\n\
    func (i64, i64) -> (i64) {\n\
    block 0 (v0: i64, v1: i64) {\n\
    \x20 v2 = ref.func 2\n\
    \x20 v3 = i64.const 8192\n\
    \x20 v4 = cont.new v2 v3\n\
    \x20 v5 = i64.const 1\n\
    \x20 v6, v7 = cont.resume v4 v5\n\
    \x20 return v7\n\
      }\n\
    }\n\
    func (i64, i64) -> (i64) {\n\
    block 0 (v0: i64, v1: i64) {\n\
    \x20 v2 = i64.const 0\n\
    \x20 v3 = i64.div_s v1 v2\n\
    \x20 return v3\n\
      }\n\
    }\n\
    debug.file 0 \"nest.c\"\n\
    debug.fname 2 \"inner\"\n\
    debug.loc 2 0 1 0 50 3\n";

#[test]
fn nested_resume_attributes_the_innermost_fiber() {
    let mut cm = compile(NESTED_DIV0);
    let (outcome, _) = cm.run(&[], None, None).expect("run");
    assert!(matches!(outcome, JitOutcome::Trapped(TrapKind::DivByZero)));
    assert_eq!(
        cm.last_trap_fiber(),
        Some(1),
        "the innermost (second) fiber is handle 1"
    );
    check_runtime_backtrace(NESTED_DIV0, 50);
}

/// A trap in the **root** computation (no fiber running) is attributed to the root sentinel `-1`.
const ROOT_DIV0: &str = "func () -> (i64) {\n\
    block 0 () {\n\
    \x20 v0 = i64.const 5\n\
    \x20 v1 = i64.const 0\n\
    \x20 v2 = i64.div_s v0 v1\n\
    \x20 return v2\n\
      }\n\
    }\n\
    debug.file 0 \"root.c\"\n\
    debug.fname 0 \"root\"\n\
    debug.loc 0 0 2 0 7 3\n";

#[test]
fn trap_in_the_root_is_attributed_to_no_fiber() {
    let mut cm = compile(ROOT_DIV0);
    let (outcome, _) = cm.run(&[], None, None).expect("run");
    assert!(matches!(outcome, JitOutcome::Trapped(TrapKind::DivByZero)));
    assert_eq!(
        cm.last_trap_fiber(),
        Some(-1),
        "a root trap is not attributed to any fiber"
    );
    check_runtime_backtrace(ROOT_DIV0, 7);
}

/// After the fiber traps and is attributed, a subsequent **clean** run clears the attribution — the
/// fiber handle is per-run, never stale.
const CLEAN: &str = "func () -> (i64) {\n\
    block 0 () {\n\
    \x20 v0 = i64.const 42\n\
    \x20 return v0\n\
      }\n\
    }\n";

#[test]
fn a_clean_run_clears_the_trap_fiber() {
    let mut cm = compile(CLEAN);
    let (outcome, _) = cm.run(&[], None, None).expect("run");
    assert!(matches!(outcome, JitOutcome::Returned(_)));
    assert_eq!(
        cm.last_trap_fiber(),
        None,
        "a clean run leaves no trap-fiber attribution"
    );
}

/// `#3161`: a guest fiber's `i32.atomic.wait` on a refused address — unaligned (`16401`, emitted
/// pre-thunk check), NULL guard (`0`, thunk-raised), and past the window (`65536`, thunk-raised)
/// — must report the same `MemoryFault`, source line (`90`), and trapping fiber (`Some(0)`) on
/// both `CompiledModule` and `temen-runtime` (Bytecode vs Cranelift).
fn fiber_atomic_wait_module(addr: u64) -> String {
    format!(
        "memory 16\n\
        func () -> (i64) {{\n\
        block 0 () {{\n\
          v0 = ref.func 1\n\
          v1 = i64.const {addr}\n\
          v2 = cont.new v0 v1\n\
          v3 = i64.const 0\n\
          v4, v5 = cont.resume v2 v3\n\
          return v5\n\
        }}\n\
        }}\n\
        func (i64, i64) -> (i64) {{\n\
        block 0 (v0: i64, v1: i64) {{\n\
          v2 = i32.const 0\n\
          v3 = i64.const 0\n\
          v4 = i32.atomic.wait v0 v2 v3\n\
          return v3\n\
        }}\n\
        }}\n\
        debug.file 0 \"wait.c\"\n\
        debug.fname 0 \"root\"\n\
        debug.fname 1 \"waiter\"\n\
        debug.loc 1 0 2 0 90 5\n"
    )
}

#[test]
fn thunk_raised_fiber_wait_traps_report_backtrace_and_fiber() {
    for (label, addr) in [
        ("unaligned", 16401u64),
        ("null-guard", 0u64),
        ("past-window", 65536u64),
    ] {
        let src = fiber_atomic_wait_module(addr);

        let mut cm = compile(&src);
        let (outcome, _) = cm.run(&[], None, None).expect("run");
        assert!(
            matches!(outcome, JitOutcome::Trapped(TrapKind::MemoryFault)),
            "{label} (CompiledModule): expected MemoryFault, got {outcome:?}"
        );
        assert_eq!(
            cm.last_trap_fiber(),
            Some(0),
            "{label} (CompiledModule): expected fiber 0"
        );
        let bt = cm.last_trap_backtrace();
        assert!(
            bt.iter().any(|f| f.func == 1 && f.line == 90),
            "{label} (CompiledModule): expected frame (func 1, line 90), got {bt:?}"
        );

        let m = parse_and_verify(&src);
        for (eng_label, eng, mode) in [
            (
                "bytecode",
                compile_bytecode(&m).expect("compile bytecode"),
                RunMode::Cooperative,
            ),
            (
                "cranelift",
                compile_cranelift(&m).expect("compile cranelift"),
                RunMode::Parallel,
            ),
        ] {
            let out = run(
                eng,
                0,
                &[],
                RunConfig {
                    mode,
                    ..RunConfig::default()
                },
            );
            assert_eq!(
                out.exit,
                ContextExit::Trapped(Trap::MemoryFault),
                "{label} ({eng_label}): expected MemoryFault"
            );
            assert_eq!(
                out.trap_fiber,
                Some(0),
                "{label} ({eng_label}): expected trap_fiber Some(0)"
            );
            assert!(
                out.trap_backtrace
                    .iter()
                    .any(|f| f.func == 1 && f.line == 90),
                "{label} ({eng_label}): expected frame (func 1, line 90), got {:?}",
                out.trap_backtrace
            );
        }
    }
}

/// `#3161`: thunk-raised `i32.atomic.wait` trap in root (no fiber) reports backtrace and no fiber.
#[test]
fn thunk_raised_root_wait_traps_report_backtrace_and_no_fiber() {
    for (label, addr) in [("null-guard", 0u64), ("past-window", 65536u64)] {
        let src = format!(
            "memory 16\n\
            func () -> (i64) {{\n\
            block 0 () {{\n\
              v0 = i64.const {addr}\n\
              v1 = i32.const 0\n\
              v2 = i64.const 0\n\
              v3 = i32.atomic.wait v0 v1 v2\n\
              return v2\n\
            }}\n\
            }}\n\
            debug.file 0 \"root_wait.c\"\n\
            debug.fname 0 \"root\"\n\
            debug.loc 0 0 3 0 42 5\n"
        );
        let mut cm = compile(&src);
        let (outcome, _) = cm.run(&[], None, None).expect("run");
        assert!(matches!(
            outcome,
            JitOutcome::Trapped(TrapKind::MemoryFault)
        ));
        assert_eq!(cm.last_trap_fiber(), Some(-1), "{label}: root sentinel -1");
        assert!(
            cm.last_trap_backtrace()
                .iter()
                .any(|f| f.func == 0 && f.line == 42),
            "{label}: expected frame (func 0, line 42), got {:?}",
            cm.last_trap_backtrace()
        );

        let m = parse_and_verify(&src);
        for (eng_label, eng, mode) in [
            (
                "bytecode",
                compile_bytecode(&m).expect("compile bytecode"),
                RunMode::Cooperative,
            ),
            (
                "cranelift",
                compile_cranelift(&m).expect("compile cranelift"),
                RunMode::Parallel,
            ),
        ] {
            let out = run(
                eng,
                0,
                &[],
                RunConfig {
                    mode,
                    ..RunConfig::default()
                },
            );
            assert_eq!(out.exit, ContextExit::Trapped(Trap::MemoryFault));
            assert_eq!(
                out.trap_fiber, None,
                "{label} ({eng_label}): root has no fiber"
            );
            assert!(
                out.trap_backtrace
                    .iter()
                    .any(|f| f.func == 0 && f.line == 42),
                "{label} ({eng_label}): expected frame (func 0, line 42), got {:?}",
                out.trap_backtrace
            );
        }
    }
}

/// Hardware guard-page `SIGSEGV` inside a resumed fiber also attributes the trap to that fiber.
#[test]
fn hardware_mem_fault_in_fiber_attributes_to_that_fiber() {
    let src = "memory 16\n\
        func () -> (i64) {\n\
        block 0 () {\n\
          v0 = ref.func 1\n\
          v1 = i64.const 0\n\
          v2 = cont.new v0 v1\n\
          v3 = i64.const 0\n\
          v4, v5 = cont.resume v2 v3\n\
          return v5\n\
        }\n\
        }\n\
        func (i64, i64) -> (i64) {\n\
        block 0 (v0: i64, v1: i64) {\n\
          v2 = i64.load v0\n\
          return v2\n\
        }\n\
        }\n\
        debug.file 0 \"segv.c\"\n\
        debug.fname 1 \"faulty\"\n\
        debug.loc 1 0 0 0 77 3\n";
    let mut cm = compile(src);
    let (outcome, _) = cm.run(&[], None, None).expect("run");
    assert!(matches!(
        outcome,
        JitOutcome::Trapped(TrapKind::MemoryFault)
    ));
    assert_eq!(cm.last_trap_fiber(), Some(0));
    assert!(
        cm.last_trap_backtrace()
            .iter()
            .any(|f| f.func == 1 && f.line == 77),
        "expected frame (func 1, line 77), got {:?}",
        cm.last_trap_backtrace()
    );

    let m = parse_and_verify(src);
    for (eng_label, eng, mode) in [
        (
            "bytecode",
            compile_bytecode(&m).expect("compile bytecode"),
            RunMode::Cooperative,
        ),
        (
            "cranelift",
            compile_cranelift(&m).expect("compile cranelift"),
            RunMode::Parallel,
        ),
    ] {
        let out = run(
            eng,
            0,
            &[],
            RunConfig {
                mode,
                ..RunConfig::default()
            },
        );
        assert_eq!(out.exit, ContextExit::Trapped(Trap::MemoryFault));
        assert_eq!(out.trap_fiber, Some(0), "{eng_label}: expected fiber 0");
        assert!(
            out.trap_backtrace
                .iter()
                .any(|f| f.func == 1 && f.line == 77),
            "{eng_label}: expected frame (func 1, line 77), got {:?}",
            out.trap_backtrace
        );
    }
}
