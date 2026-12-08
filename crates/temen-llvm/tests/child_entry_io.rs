//! **#1011 slice 3c (2b) — a §14 child-entry phase does real I/O through a re-granted cap.** A compiler
//! phase spawned as a child must reach its `stdout`/`fs` — which arrive as **manifest imports** bound at
//! spawn to the child's re-granted named caps (`Host::bind_child_manifest`). This proves that binding
//! for an on-ramp child-entry module: a real Rust guest compiled `--child-entry` that calls `write(1,
//! …)` is spawned (`temen_run::conductor`, its own window) with `stdout` re-granted, and its bytes land in the
//! parent's stdout — the exact hand-off a JIT'd `nifler` uses to reach its `fs`. It runs on the
//! tree-walk oracle and every bytecode driver ([`drivers::ALL`]): each binds the child manifest at the
//! one admission they share.

#![cfg(target_os = "linux")]

use temen_ir::{cap_id, handles};
use temen_kernel::{ContextExit, Limits};
use temen_runtime::{
    compile_bytecode, run, GrantKind, InitialGrant, RunConfig, RunMode, StdPowerbox,
    STD_HANDLE_STDOUT,
};

// A Rust guest that writes "hi" to fd 1. `write` lowers to a `Stream` manifest import, which (a) forces
// a synthesized powerbox `_start` and (b) must bind to the re-granted `stdout` at spawn. Compiled
// `--child-entry`, its `_start` is the §14 child ABI.
const GUEST: &str = r##"
#![no_std]
#![allow(internal_features)]
#[panic_handler]
fn ph(_: &core::panic::PanicInfo) -> ! { loop {} }
#[no_mangle]
pub extern "C" fn rust_eh_personality() {}
extern "C" {
    fn write(fd: i64, buf: *const u8, n: i64) -> i64;
}
static MSG: [u8; 2] = *b"hi";
#[no_mangle]
pub extern "C" fn main() -> i32 {
    unsafe { write(1, MSG.as_ptr(), 2); }
    0
}
"##;

fn emit_ll(src: &std::path::Path, ll: &std::path::Path) -> bool {
    std::process::Command::new("rustc")
        .args([
            "--edition",
            "2021",
            "-O",
            "-Cpanic=abort",
            "--emit=llvm-ir",
            "--crate-type=cdylib",
        ])
        .arg(src)
        .arg("-o")
        .arg(ll)
        .status()
        .map(|s| s.success())
        .unwrap_or(false)
}

#[test]
fn child_entry_writes_through_a_regranted_stdout() {
    let dir = std::env::temp_dir().join(format!("ce_io_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let src = dir.join("g.rs");
    let ll = dir.join("g.ll");
    std::fs::write(&src, GUEST).unwrap();
    if !emit_ll(&src, &ll) {
        eprintln!("note: skipping (rustc unavailable)");
        return;
    }

    let opts = temen_llvm::TranslateOptions {
        child_entry: true,
        ..Default::default()
    };
    let child = temen_llvm::translate_ll_path_with_options(&ll, opts)
        .expect("translate child-entry")
        .module;
    temen_verify::verify_module(&child).expect("child verifies");

    // The parent spawns the child re-granting the `stdout` handle under that name.
    let parent = temen_run::conductor(&["stdout"], &[]);
    let parent_eng = compile_bytecode(&parent).expect("compile conductor");
    let child_eng = compile_bytecode(&child).expect("compile child");
    let args = [
        i64::from(handles::pack(1, 1)),
        i64::from(handles::pack(2, 1)),
        i64::from(handles::pack(3, 1)),
        i64::from(handles::pack(0, 1)),
    ];
    for mode in [RunMode::Cooperative, RunMode::Parallel] {
        let std_pb = StdPowerbox::new(Vec::new());
        let mut cfg = RunConfig {
            mode,
            initial_grants: vec![
                InitialGrant {
                    name: "stdout".into(),
                    kind: GrantKind::Host {
                        type_id: cap_id::STREAM,
                        inner_handle: STD_HANDLE_STDOUT,
                    },
                },
                InitialGrant {
                    name: "inst".into(),
                    kind: GrantKind::Instantiator,
                },
                InitialGrant {
                    name: "child".into(),
                    kind: GrantKind::Module(child_eng.clone()),
                },
                InitialGrant {
                    name: "budget".into(),
                    kind: GrantKind::BudgetLimits(Limits::default()),
                },
            ],
            ..RunConfig::default()
        };
        std_pb.configure_run(&mut cfg);
        let out = run(parent_eng.clone(), 0, &args, cfg);
        assert_eq!(
            out.exit,
            ContextExit::Returned(vec![0, 0]),
            "{mode:?}: child status 0 joined back"
        );
        assert_eq!(
            std_pb.stdout(),
            b"hi",
            "{mode:?}: the child-entry guest's write bound to the re-granted stdout and reached the \
             parent's stdout"
        );
    }
}
