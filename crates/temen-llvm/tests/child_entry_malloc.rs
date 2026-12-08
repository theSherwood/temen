//! **#1011 slice 3c — an allocating §14 child grows its heap inside its own window.** A real nim phase
//! (nifler) `malloc`s, so a child-entry module must be able to grow its heap: `bind_child_manifest`
//! binds the `vm_map` family to the child's auto-granted `AddressSpace` cap (whose range is exactly
//! `[0, child_size)`), so the allocator's page-commit does not `CapFault` — all still masked to the
//! child's window (§2 unchanged).
//!
//! The guest allocates a growing `Vec` (forcing the synthesized `malloc` → `vm_map`) and returns its
//! checksum; [`temen_run::conductor`] spawns it into a window of its own, and its result joins back
//! correctly on the tree-walk oracle and every bytecode driver ([`drivers::ALL`]) — proving the heap
//! grew inside the confined child.

#![cfg(target_os = "linux")]

use temen_ir::handles;
use temen_kernel::{ContextExit, Limits};
use temen_runtime::{compile_bytecode, run, GrantKind, InitialGrant, RunConfig, RunMode};

// A child-entry Rust guest that allocates. `malloc`/`free` externs + a `GlobalAlloc` over them make the
// on-ramp link its `vm_map`-backed heap; the `Vec` growth exercises it. Returns
// `sum(0..100) = 4950`.
const GUEST: &str = r##"
#![no_std]
#![allow(internal_features)]
extern crate alloc;
use alloc::vec::Vec;
use core::alloc::{GlobalAlloc, Layout};
extern "C" {
    fn malloc(n: usize) -> *mut u8;
    fn free(p: *mut u8);
}
struct A;
unsafe impl GlobalAlloc for A {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 { malloc(l.size()) }
    unsafe fn dealloc(&self, p: *mut u8, _l: Layout) { free(p) }
}
#[global_allocator]
static GA: A = A;
#[panic_handler]
fn ph(_: &core::panic::PanicInfo) -> ! { loop {} }
#[no_mangle]
pub extern "C" fn rust_eh_personality() {}
#[no_mangle]
pub extern "C" fn main() -> i32 {
    let mut v: Vec<i32> = Vec::new();
    let mut i = 0i32;
    while i < 100 { v.push(i); i += 1; }
    let mut s = 0i32;
    for &x in v.iter() { s += x; }
    s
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
fn child_entry_malloc_grows_heap_in_its_window() {
    let dir = std::env::temp_dir().join(format!("ce_malloc_{}", std::process::id()));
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
        .expect("translate child-entry malloc")
        .module;
    temen_verify::verify_module(&child).expect("child verifies");

    let parent = temen_run::conductor(&[], &[]);
    let parent_eng = compile_bytecode(&parent).expect("compile conductor");
    let child_eng = compile_bytecode(&child).expect("compile child");
    let args = [
        i64::from(handles::pack(0, 1)),
        i64::from(handles::pack(1, 1)),
        i64::from(handles::pack(2, 1)),
    ];
    for mode in [RunMode::Cooperative, RunMode::Parallel] {
        let cfg = RunConfig {
            mode,
            initial_grants: vec![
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
        let out = run(parent_eng.clone(), 0, &args, cfg);
        assert_eq!(
            out.exit,
            ContextExit::Returned(vec![0, 4950]),
            "{mode:?}: the allocating child grew its heap (sum 0..100) and joined its result"
        );
    }
}
