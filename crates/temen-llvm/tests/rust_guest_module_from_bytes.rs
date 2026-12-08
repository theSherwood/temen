//! **#1025 — run-in-guest: a Rust guest mints a module from its own bytes, then spawns it.**
//!
//! The endgame of moving the nim compiler driver *into* the sandbox is that the driver runs the program
//! it produced. `rust_guest_op13` proved a Rust-on-Temen guest can spawn a child — but the child
//! there is a module the **host** granted (`grant_module` + `__vm_cap_resolve("child")`). A driver that
//! *linked* its program (slice 3c step 12, in-guest) holds it as **bytes in its own memory**, not a
//! host grant. This proves the primitive that bridges the two: `__vm_module_from_bytes` (the
//! `ModuleLoader` capability, iface 7) has the host decode+verify the guest's bytes into a `Module`
//! handle the guest then spawns exactly like a host-granted one.
//!
//! It is `rust_guest_op13` with one line changed in spirit: instead of resolving a host-granted child
//! module by name, the guest calls `from_bytes` over the child's encoded module (embedded in the guest's
//! own data segment — where a linker's output would live) and spawns *that* handle. Same counter child,
//! same grant list and spawn (the shared `vm_spawn`), same join, and — crucially — run on **both engines** (invariant 9/14: the
//! primitive lands identically on the tree-walker and the Cranelift JIT). A correct run returns `1` and
//! the re-granted `fs` counter ticks once, on each engine.
//!
//! Gated to Linux + a present `rustc` (like the other on-ramp guest tests); skips cleanly otherwise.

#![cfg(target_os = "linux")]

use std::sync::{Arc, Mutex};
use temen_ir::cap_id;
use temen_kernel::{CapOutcome, ContextExit, ContextId, DomainId, GuestMem, Limits};
use temen_runtime::{
    compile_bytecode, compile_cranelift, run, CapHandler, GrantKind, InitialGrant, RunConfig,
    RunMode,
};

// The child (identical to `rust_guest_op13`'s): its `Instantiator` arrives as `v0` (unused). It seeds
// the name `"fs"` (`0x7366` little-endian) into its own window, resolves it, and calls the granted
// `HOST_PROC` counter (type 13, op 0) — post-increment `1`. Its window is its declared `memory 17`.
const CHILD: &str = r#"memory 17
func (i64) -> (i64) {
block 0 (v0: i64) {
  vname = i64.const 29542
  vzero = i64.const 16384
  i64.store vzero vname
  vp0 = i64.const 16384
  vl2 = i64.const 2
  vh = self.resolve vp0 vl2
  vr = call.cap 268435456 0 (i64) -> (i64) vh (vp0)
  return vr
  }
}
"#;

/// Build the Rust guest source with `child_bytes` embedded as a `static` array — the child's encoded
/// module, where an in-guest linker would leave its output. The guest resolves
/// `inst`/`loader`/`budget`/`fs` by name, mints the child module via `__vm_module_from_bytes` over that
/// static, spawns it with `{"fs"}` re-granted (the shared `vm_spawn`, appended), and returns
/// `join(child)`.
fn guest_src(child_bytes: &[u8]) -> String {
    let mut bytes_lit = String::new();
    for (i, b) in child_bytes.iter().enumerate() {
        if i % 16 == 0 {
            bytes_lit.push_str("\n    ");
        }
        bytes_lit.push_str(&format!("{b},"));
    }
    format!(
        r##"
#![no_std]
#![allow(internal_features)]

#[panic_handler]
fn ph(_: &core::panic::PanicInfo) -> ! {{
    loop {{}}
}}
#[no_mangle]
pub extern "C" fn rust_eh_personality() {{}}

// The child module's encoded bytes — the linker's output a real driver would hold in memory.
static CHILD_BYTES: [u8; {n}] = [{bytes_lit}
];

extern "C" {{
    fn __vm_cap_resolve(name: *const u8, len: i64) -> i32;
    fn __vm_module_from_bytes(loader: i32, ptr: i64, len: i64) -> i64;
    fn __vm_join(inst: i32, child: i64, status: *mut i64) -> i64;
}}

#[no_mangle]
pub extern "C" fn run() -> i64 {{
    unsafe {{
        let inst = __vm_cap_resolve(b"inst".as_ptr(), 4);
        let loader = __vm_cap_resolve(b"loader".as_ptr(), 6);
        let budget = __vm_cap_resolve(b"budget".as_ptr(), 6);
        let fs = __vm_cap_resolve(b"fs".as_ptr(), 2);
        if inst < 0 || loader < 0 || budget < 0 || fs < 0 {{
            return -1;
        }}
        // Promote the guest's own bytes to a spawnable module handle — the run-in-guest primitive.
        let mh = __vm_module_from_bytes(
            loader,
            CHILD_BYTES.as_ptr() as i64,
            CHILD_BYTES.len() as i64,
        );
        if mh < 0 {{
            return -2;
        }}
        let child = vm_spawn(inst, budget, mh as i32, &[(b"fs", fs)], &[]);
        let mut st = 0i64;
        let r = __vm_join(inst, child, &mut st);
        if st != 0 {{
            return -st; // the child ended in a trap: its wire code, negated (#2066)
        }}
        r
    }}
}}
{vm_spawn}"##,
        n = child_bytes.len(),
        bytes_lit = bytes_lit,
        vm_spawn = include_str!("support/guest_vm_spawn.rs"),
    )
}

/// The granted `"fs"` shape: a re-grantable counter capability so a call from inside the confined
/// child is observable here.
struct CounterCap {
    counter: Arc<Mutex<i64>>,
}

impl CapHandler for CounterCap {
    fn call(
        &self,
        _domain: DomainId,
        _ctx: ContextId,
        _handle: i32,
        type_id: u32,
        _op: u32,
        _args: &[i64],
        _mem: Option<&dyn GuestMem>,
    ) -> CapOutcome {
        if type_id != cap_id::GUEST_IMPL_BASE {
            return CapOutcome::Ready(vec![temen_ir::errno::ENOSYS]);
        }
        let mut c = self.counter.lock().unwrap();
        *c += 1;
        CapOutcome::Ready(vec![*c])
    }
}

/// `rustc --emit=llvm-ir` the guest to a textual `.ll` (single-crate `no_std`). False if `rustc` is
/// absent or codegen fails.
fn rustc_emit_ll(src_path: &std::path::Path, ll_path: &std::path::Path) -> bool {
    std::process::Command::new("rustc")
        .args([
            "--edition",
            "2021",
            "-O",
            "-Cpanic=abort",
            "--emit=llvm-ir",
            "--crate-type=cdylib",
        ])
        .arg(src_path)
        .arg("-o")
        .arg(ll_path)
        .status()
        .map(|s| s.success())
        .unwrap_or(false)
}

fn parse_child() -> temen_ir::Module {
    let m = temen_text::parse_module(CHILD).expect("parse child");
    temen_verify::verify_module(&m).expect("verify child");
    m
}

/// Run on native `temen-runtime` (`Engine::Bytecode` or `Engine::Cranelift`): returns `(result, counter)`.
fn run_engine(m: &temen_ir::Module, entry: u32, sp: i64, cranelift: bool) -> (i64, i64) {
    let counter = Arc::new(Mutex::new(0i64));
    let eng = if cranelift {
        compile_cranelift(m).expect("compile cranelift")
    } else {
        compile_bytecode(m).expect("compile bytecode")
    };
    let cfg = RunConfig {
        mode: if cranelift {
            RunMode::Parallel
        } else {
            RunMode::Cooperative
        },
        caps: Arc::new(CounterCap {
            counter: Arc::clone(&counter),
        }),
        initial_grants: vec![
            InitialGrant {
                name: "inst".into(),
                kind: GrantKind::Instantiator,
            },
            InitialGrant {
                name: "loader".into(),
                kind: GrantKind::ModuleLoader,
            },
            InitialGrant {
                name: "budget".into(),
                kind: GrantKind::BudgetLimits(Limits {
                    mem: 1 << 17,
                    fuel: u64::MAX,
                    tasks: u64::MAX,
                    lanes: u32::MAX,
                }),
            },
            InitialGrant {
                name: "fs".into(),
                kind: GrantKind::Host {
                    type_id: cap_id::GUEST_IMPL_BASE,
                    inner_handle: 0,
                },
            },
        ],
        ..RunConfig::default()
    };
    let out = run(eng, entry, &[sp], cfg);
    let val = match out.exit {
        ContextExit::Returned(ref v) => v.first().copied().unwrap_or(0),
        ContextExit::Exited(c) => c as i64,
        ref o => panic!("engine (cranelift={cranelift}) ended abnormally: {o:?}"),
    };
    let cval = *counter.lock().unwrap();
    (val, cval)
}

#[test]
fn rust_guest_mints_module_from_bytes_then_spawns_it() {
    // The child encoded exactly as an in-guest linker would emit it — the bytes the guest holds.
    let child = parse_child();
    let child_bytes = temen_encode::encode_module(&child);

    let dir = std::env::temp_dir().join(format!("rust_guest_mfb_{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("create work dir");
    let src = dir.join("guest.rs");
    let ll = dir.join("guest.ll");
    std::fs::write(&src, guest_src(&child_bytes)).expect("write guest source");

    if !rustc_emit_ll(&src, &ll) {
        eprintln!("note: skipping (rustc --emit=llvm-ir unavailable or failed)");
        return;
    }

    let t = temen_llvm::translate_ll_path(&ll).expect("temen-llvm translates the Rust guest");
    temen_verify::verify_module(&t.module).expect("the translated guest verifies");
    let entry = t
        .exports
        .iter()
        .find(|(n, _)| n == "run")
        .expect("guest exports `run`")
        .1;
    let sp = t.entry_sp as i64;
    let (bo, bc) = run_engine(&t.module, entry, sp, false);
    let (jo, jc) = run_engine(&t.module, entry, sp, true);

    assert_eq!(
        bo, 1,
        "bytecode: the guest minted the child from its bytes, spawned it, and joined its result (1)"
    );
    assert_eq!(
        jo, 1,
        "jit: same from_bytes -> spawn, same joined result (1)"
    );
    assert_eq!(
        bo, jo,
        "§9 the guest's from_bytes+spawn run agrees on both engines"
    );
    assert_eq!(
        (bc, jc),
        (1, 1),
        "the re-granted `fs` ran once inside the child minted from bytes, on each engine"
    );
}
