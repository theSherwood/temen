//! **Minimal repro / bring-up: a manifest-import child on the JIT.** `child_entry_io` proves a
//! child-entry `write("hi")` guest binds its `write` import to a re-granted `stdout` on the tree-walk
//! oracle and every bytecode driver. This is the **JIT** case — the smallest real phase child (one
//! `Stream` manifest import, no `malloc`, no `fs`), spawned by `temen_run::conductor` and run through
//! the granted-spawn hooks — isolating the `call.import`-in-a-JIT-child dispatch that the full `nifler`
//! child of the since-retired LLVM route tripped a `CapFault` on. Gated to Linux + `rustc`.

#![cfg(target_os = "linux")]

use temen_ir::{cap_id, handles};
use temen_kernel::{ContextExit, Limits};
use temen_runtime::{
    compile_cranelift, run, GrantKind, InitialGrant, RunConfig, RunMode, StdPowerbox,
    STD_HANDLE_STDOUT,
};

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

// A child that `malloc`s (forcing the synthesized allocator's `vm_map` against the child's auto-granted
// AddressSpace) — the feature the write-only guest lacks and `nifler` has. Writes through the pointer,
// returns the byte, so a correct run returns 42.
const GUEST_MALLOC: &str = r##"
#![no_std]
#![allow(internal_features)]
#[panic_handler]
fn ph(_: &core::panic::PanicInfo) -> ! { loop {} }
#[no_mangle]
pub extern "C" fn rust_eh_personality() {}
extern "C" {
    fn malloc(n: usize) -> *mut u8;
}
#[no_mangle]
pub extern "C" fn main() -> i32 {
    let p = unsafe { malloc(4096) };
    if p.is_null() { return -1; }
    unsafe {
        *p = 42;
        core::ptr::read_volatile(p) as i32
    }
}
"##;

#[test]
fn child_entry_write_binds_stdout_on_the_jit() {
    let dir = std::env::temp_dir().join(format!("ce_io_jit_{}", std::process::id()));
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
    let parent = temen_run::conductor(&["stdout"], &[]);

    let pb = StdPowerbox::new(Vec::new());
    let child_eng = compile_cranelift(&child).expect("compile child");
    let parent_eng = compile_cranelift(&parent).expect("compile parent");
    let mut cfg = RunConfig {
        mode: RunMode::Parallel,
        reserved_size_log2: Some(temen_ir::DEFAULT_RESERVED_LOG2),
        initial_grants: vec![
            InitialGrant {
                name: "instantiator".into(),
                kind: GrantKind::Instantiator,
            },
            InitialGrant {
                name: "child".into(),
                kind: GrantKind::Module(child_eng),
            },
            InitialGrant {
                name: "budget".into(),
                kind: GrantKind::BudgetLimits(Limits {
                    mem: 1 << 24,
                    fuel: u64::MAX,
                    tasks: u64::MAX,
                    lanes: u32::MAX,
                }),
            },
            InitialGrant {
                name: "stdout".into(),
                kind: GrantKind::Host {
                    type_id: cap_id::STREAM,
                    inner_handle: STD_HANDLE_STDOUT,
                },
            },
        ],
        ..RunConfig::default()
    };
    pb.configure_run(&mut cfg);
    let args = [
        handles::pack(0, 1) as i32 as i64,
        handles::pack(1, 1) as i32 as i64,
        handles::pack(2, 1) as i32 as i64,
        handles::pack(3, 1) as i32 as i64,
    ];
    let out = run(parent_eng, 0, &args, cfg);
    // The conductor answers `(status, value)`, as the join did (#2066).
    let status = match out.exit {
        ContextExit::Returned(ref v) if v.len() == 2 && v[0] == 0 => v[1],
        ref o => panic!("the child did not return on the jit: {o:?}"),
    };
    assert_eq!(
        status, 0,
        "child status 0 joined back on the JIT: {status:?}"
    );
    assert_eq!(
        pb.stdout().as_slice(),
        b"hi",
        "the child-entry write bound to the re-granted stdout on the JIT"
    );
}

#[test]
fn child_entry_malloc_binds_vm_map_on_the_jit() {
    let dir = std::env::temp_dir().join(format!("ce_malloc_jit_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let src = dir.join("g.rs");
    let ll = dir.join("g.ll");
    std::fs::write(&src, GUEST_MALLOC).unwrap();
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
    // The child's heap grows past its declared window into the window's reserved tail through
    // `vm_map`, bound to its auto-granted AddressSpace — so the grant list is empty.
    let parent = temen_run::conductor(&[], &[]);

    let child_eng = compile_cranelift(&child).expect("compile child");
    let parent_eng = compile_cranelift(&parent).expect("compile parent");
    let cfg = RunConfig {
        mode: RunMode::Parallel,
        reserved_size_log2: Some(temen_ir::DEFAULT_RESERVED_LOG2),
        initial_grants: vec![
            InitialGrant {
                name: "instantiator".into(),
                kind: GrantKind::Instantiator,
            },
            InitialGrant {
                name: "child".into(),
                kind: GrantKind::Module(child_eng),
            },
            InitialGrant {
                name: "budget".into(),
                kind: GrantKind::BudgetLimits(Limits {
                    mem: 1 << 24,
                    fuel: u64::MAX,
                    tasks: u64::MAX,
                    lanes: u32::MAX,
                }),
            },
        ],
        ..RunConfig::default()
    };
    let args = [
        handles::pack(0, 1) as i32 as i64,
        handles::pack(1, 1) as i32 as i64,
        handles::pack(2, 1) as i32 as i64,
    ];
    let out = run(parent_eng, 0, &args, cfg);
    // The conductor answers `(status, value)`, as the join did (#2066).
    let status = match out.exit {
        ContextExit::Returned(ref v) if v.len() == 2 && v[0] == 0 => v[1],
        ref o => panic!("the child did not return on the jit: {o:?}"),
    };
    assert_eq!(
        status, 42,
        "the child-entry malloc bound vm_map to its AddressSpace on the JIT"
    );
}
