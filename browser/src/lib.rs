//! Temen **bytecode interpreter as a wasm guest** — the browser entry point (see `BROWSER.md`).
//!
//! Exports for a wasm host (browser / any runtime):
//!   * [`run_guest`] — a self-contained, no-import smoke probe (an embedded compute kernel), used by
//!     the wasm32 anchors in `run.mjs`.
//!   * [`temen_alloc`]/[`temen_dealloc`] — the host allocates a buffer in linear memory (no fixed cap),
//!     writes an **encoded Temen IR module** (the `temen-encode` binary form) into it, and frees it
//!     after the run.
//!   * [`temen_run`] — the production shape: `temen_run(ptr, len, arg)` decodes the module at
//!     `[ptr, len)`, runs function 0 on the **bytecode engine** with a **deny-all `Host`**
//!     (compute-only), and returns its first `i64` result. **Fail-closed:** a module the engine
//!     can't compile yields `STATUS_UNSUPPORTED` rather than any tree-walker fallback.
//!   * [`temen_run_pb`] — the **powerbox**: streams/clock/exit, I/O marshalled through allocations.
//!   * [`jspb`] — a powerbox whose capabilities the **JS embedder** defines: named grants bound to
//!     real wasm imports, so a host function supplies each capability's semantics.
//!
//! Status of the last run is read separately via [`temen_status`] (a single `i64` return can't
//! disambiguate an error from a guest result of the same value).

// Every `#[no_mangle] extern "C"` export here is a wasm-host FFI boundary that, by construction,
// dereferences host-provided pointers (module bytes, the shared window, vCPU handles); each documents
// its host contract in a `SAFETY:` note. That is exactly the pattern `not_unsafe_ptr_arg_deref` warns
// about, so allow it crate-wide for these boundary functions.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::alloc::Layout;

/// Default per-run fuel budget (`2^40` steps, matching `temen-runtime` / browser convention).
const DEFAULT_FUEL: u64 = 1 << 40;

mod nimony;
pub use nimony::{module_suffix, nim_build, NimBuild};
pub mod plan;
// The `webgpu` capability over the page's `navigator.gpu` (#2665). Wasm-only: native builds (the Rust
// reactor tests) have no page, so the cap is simply not granted there.
#[cfg(target_arch = "wasm32")]
mod webgpu;

// A powerbox whose capabilities are **defined in JS** (`temen_jspb_*`): the page names them, the
// module's import manifest binds them, one wasm import services every call. Built on both targets —
// natively the JS side is a test hook, so the binding path is testable off-browser (`tests/jspb.rs`).
/// The JS ↔ Rust export ABI as data (#1414) — host-side tooling, kept out of the cdylib.
#[cfg(not(target_arch = "wasm32"))]
pub mod exports_abi;
pub mod jspb;

// ---- self-contained smoke probe (no host imports) --------------------------------------------

/// In-wasm roundtrip probe: parse → **encode** → **decode** → run, entirely inside the sandbox, so
/// the production `temen-encode` decode path (which `temen_run` relies on) is exercised on whatever
/// target this is built for — incl. wasm64 via `wasmtime --invoke run_roundtrip`. Returns the ALU
/// result for `arg = 1` (`1442695040888963407`), or `i64::MIN` on any failure.
#[no_mangle]
pub extern "C" fn run_roundtrip() -> i64 {
    let Ok(m) = temen_text::parse_module(ALU) else {
        return i64::MIN;
    };
    let bytes = temen_encode::encode_module(&m);
    let Ok(m2) = temen_encode::decode_module(&bytes) else {
        return i64::MIN;
    };
    match run_exec(&m2, &[1]) {
        (STATUS_OK, x) => x,
        _ => i64::MIN,
    }
}

/// The §ROI-spike "alu" hash recurrence: loops `n` times mixing an LCG, returns the accumulator.
const ALU: &str = r#"
func (i64) -> (i64) {
block 0 (v0: i64) {
  v1 = i64.const 0
  v2 = i64.const 0
  br 1(v0, v1, v2)
}
block 1 (v3: i64, v4: i64, v5: i64) {
  v6 = i64.lt_s v5 v3
  br_if v6 2(v3, v4, v5) 3(v4)
}
block 2 (v7: i64, v8: i64, v9: i64) {
  v10 = i64.const 6364136223846793005
  v11 = i64.mul v8 v10
  v12 = i64.const 1442695040888963407
  v13 = i64.add v11 v12
  v14 = i64.add v13 v9
  v15 = i64.const 1
  v16 = i64.add v9 v15
  br 1(v7, v14, v16)
}
block 3 (v17: i64) {
  return v17
  }
}
"#;

/// Parse the embedded guest, run it on `temen-runtime` with arg `n`, return its i64 result.
/// `i64::MIN` is the in-band failure sentinel (parse/compile/trap).
#[no_mangle]
pub extern "C" fn run_guest(n: i64) -> i64 {
    let Ok(m) = temen_text::parse_module(ALU) else {
        return i64::MIN;
    };
    match run_exec(&m, &[n]) {
        (STATUS_OK, x) => x,
        _ => i64::MIN,
    }
}

/// A self-contained **concurrency** smoke probe: 8 vCPUs each `atomic.rmw.add` a shared counter
/// 500× on `temen-runtime`'s cooperative scheduler, returning `4000` on every interleaving.
/// No host imports — usable via `wasmtime --invoke run_threads` to exercise the scheduler on wasm64.
/// Keeps its counter (`16384`) and handle table (`16400..`) above the `#1094` NULL guard.
const THREADS: &str = r#"
memory 16
func () -> (i64) {
block 0 () {
  v0 = i64.const 0
  br 1(v0)
}
block 1 (v1: i64) {
  v2 = i64.const 8
  v3 = i64.lt_u v1 v2
  br_if v3 2(v1) 3()
}
block 2 (v4: i64) {
  v5 = i64.const 500
  v6 = thread.spawn 1 v5 v5
  v7 = i64.const 4
  v8 = i64.mul v4 v7
  v9 = i64.const 16400
  v10 = i64.add v9 v8
  i32.store v10 v6
  v11 = i64.const 1
  v12 = i64.add v4 v11
  br 1(v12)
}
block 3 () {
  v13 = i64.const 0
  br 4(v13)
}
block 4 (v14: i64) {
  v15 = i64.const 8
  v16 = i64.lt_u v14 v15
  br_if v16 5(v14) 6()
}
block 5 (v17: i64) {
  v18 = i64.const 4
  v19 = i64.mul v17 v18
  v20 = i64.const 16400
  v21 = i64.add v20 v19
  v22 = i32.load v21
  v23_st, v23 = thread.join v22
  v24 = i64.const 1
  v25 = i64.add v17 v24
  br 4(v25)
}
block 6 () {
  v26 = i64.const 16384
  v27 = i64.atomic.load v26
  return v27
  }
}
func (i64, i64) -> (i64) {
block 0 (vsp: i64, v0: i64) {
  br 1(v0)
}
block 1 (v1: i64) {
  v2 = i64.const 0
  v3 = i64.eq v1 v2
  br_if v3 3() 2(v1)
}
block 2 (v4: i64) {
  v5 = i64.const 16384
  v6 = i64.const 1
  v7 = i64.atomic.rmw.add v5 v6
  v8 = i64.const -1
  v9 = i64.add v4 v8
  br 1(v9)
}
block 3 () {
  v10 = i64.const 0
  return v10
  }
}
"#;

/// Run the embedded concurrency probe; returns `4000`, or `i64::MIN` on any failure.
#[no_mangle]
pub extern "C" fn run_threads() -> i64 {
    let Ok(m) = temen_text::parse_module(THREADS) else {
        return i64::MIN;
    };
    match run_exec(&m, &[]) {
        (STATUS_OK, x) => x,
        _ => i64::MIN,
    }
}

/// A self-contained **fork** smoke probe (FORK.md §9 / OPS_PARITY.md `clone_caller`/`reap`): the
/// `SRC_TWIN` topology — a manager spawns a server + a guest, the guest `fork()`s (explicit-mode
/// `clone_caller(100, 200)`), the twin runs over a **private window** (`Mem::fork_private`) +
/// **duplicated powerbox** (`Host::fork_powerbox`), and the parent `wait`s it (`reap`). Confirms the
/// **browser fork story**: fork rides the portable bytecode cooperative `drive` (the path this crate
/// runs every multi-domain guest on), over primitives already exercised on wasm32 — the wasm-JIT
/// tier-up is orthogonal (a compute accelerator; cap/serve/fork ops leaf-fold to the interp). Returns `100` (the original's reply) **iff** both replies (`100` + `200`) reached the
/// shared stdout — i.e. the twin genuinely ran; `i64::MIN` on any failure. The three are three
/// programs (#2219): the manager spawns the server and the guest — modules the host grants it — through
/// op-17 records (#1864), each at its function 0 in a **detached 2^18 window of its own** paid from
/// the `Budget` arg, so each starts with its own data segments — the guest reads its "svc"/"o" names
/// there, and every scratch cell sits above the #1094 NULL guard.
const FORK_MANAGER: &str = r#"
memory 18
data 16684 "svc"
data 16694 "o"
; manager (inst, stdout, budget, server, guest): spawn the server, offer its "svc" to the guest with
; our stdout as "o", and return the guest's status
func (i32, i32, i32, i32, i32) -> (i64) {
block 0 (v0: i32, vout: i32, vbud: i32, vsrv: i32, vgst: i32) {
  ; the op-17 record for the server at 17600: size_log2 18 | no pager, the server module | budget,
  ; no grants, no args, region -1 (none); the rest is zero
  q1a0 = i64.const 17600
  q1v0 = i64.const -4294967278
  i64.store q1a0 q1v0
  q1a1 = i64.const 17608
  i32.store q1a1 vsrv
  q1a1b = i64.const 17612
  i32.store q1a1b vbud
  q1a6 = i64.const 17648
  vnone = i32.const -1
  i32.store q1a6 vnone
  vs = call.cap 6 0 (i64) -> (i32) v0 (q1a0)
  vz0 = i64.const 0
  vcap = call.cap 6 5 (i32, i64) -> (i32) v0 (vs, vz0)
  va0 = i64.const 16640
  vnp = i32.const 16684
  i32.store va0 vnp
  va1 = i64.const 16644
  vnl = i32.const 3
  i32.store va1 vnl
  va2 = i64.const 16648
  i32.store va2 vcap
  va3 = i64.const 16656
  vnp2 = i32.const 16694
  i32.store va3 vnp2
  va4 = i64.const 16660
  vnl2 = i32.const 1
  i32.store va4 vnl2
  va5 = i64.const 16664
  i32.store va5 vout
  ; the guest's record at 17696: the guest module, the two grants above, otherwise as the server's
  q2a0 = i64.const 17696
  i64.store q2a0 q1v0
  q2a1 = i64.const 17704
  i32.store q2a1 vgst
  q2a1b = i64.const 17708
  i32.store q2a1b vbud
  q2a2 = i64.const 17712
  q2v2 = i64.const 16640
  i64.store q2a2 q2v2
  q2a3 = i64.const 17720
  q2v3 = i64.const 2
  i64.store q2a3 q2v3
  q2a6 = i64.const 17744
  i32.store q2a6 vnone
  vc = call.cap 6 0 (i64) -> (i32) v0 (q2a0)
  vjc_st, vjc = call.cap 6 1 (i32) -> (i64, i64) v0 (vc)
  return vjc
  }
}
"#;

/// [`FORK_MANAGER`]'s server: serves `"svc"` — `fork` clones its caller, `wait` reaps the twin.
const FORK_SERVER: &str = r#"
memory 18
type 0 func (i64) -> (i64)
type 1 interface { fork: 0, wait: 0 }
export 0 interface "svc" 1 { fork: 1, wait: 2 }
func (i64) -> (i64) {
block 0 (v0: i64) {
  br 1()
  }
block 1 () {
  vz = i32.const 0
  vn = call.cap 4294967295 9 () -> (i64) vz ()
  br 1()
  }
}
func (i64) -> (i64) {
block 0 (vx: i64) {
  vz = i32.const 0
  vro = i64.const 100
  vrt = i64.const 200
  vt = call.cap 4294967295 10 (i64, i64) -> (i64) vz (vro, vrt)
  return vt
  }
}
func (i64) -> (i64) {
block 0 (vpid: i64) {
  vz = i32.const 0
  vt = call.cap 4294967295 11 (i64) -> (i64) vz (vpid)
  return vt
  }
}
"#;

/// [`FORK_MANAGER`]'s guest: forks through `"svc"`, and each copy writes its reply to `"o"`.
const FORK_GUEST: &str = r#"
memory 18
data 16684 "svc"
data 16694 "o"
func (i64) -> (i64) {
block 0 (v0: i64) {
  vp0 = i64.const 16684
  vl3 = i64.const 3
  vhsvc = self.resolve vp0 vl3
  vp8 = i64.const 16694
  vl1 = i64.const 1
  vho = self.resolve vp8 vl1
  br 1(vhsvc, vho)
  }
block 1 (vhsvc: i32, vho: i32) {
  varg = i64.const 7
  vr = call.cap 268435456 0 (i64) -> (i64) vhsvc (varg)
  v200 = i64.const 200
  vistwin = i64.eq vr v200
  br_if vistwin 4(vr, vho) 2(vr, vhsvc, vho)
  }
block 2 (vr: i64, vhsvc: i32, vho: i32) {
  vpid3 = i64.const 3
  vstatus = call.cap 268435456 1 (i64) -> (i64) vhsvc (vpid3)
  veagain = i64.const -11
  viseagain = i64.eq vstatus veagain
  br_if viseagain 2(vr, vhsvc, vho) 3(vr, vstatus, vhsvc, vho)
  }
block 3 (vr: i64, vstatus: i64, vhsvc: i32, vho: i32) {
  vechild = i64.const -10
  visechild = i64.eq vstatus vechild
  br_if visechild 1(vhsvc, vho) 4(vr, vho)
  }
block 4 (vr: i64, vho: i32) {
  vp16 = i64.const 16704
  i64.store vp16 vr
  vlen = i64.const 8
  vw = call.cap 0 1 (i64, i64) -> (i64) vho (vp16, vlen)
  return vr
  }
}
"#;

/// Run the embedded fork probe on the browser build; returns `100` (both copies wrote their reply to
/// the shared stdout — the twin genuinely ran), or `i64::MIN` on any failure. `wasmtime --invoke
/// run_fork` exercises the fork substrate on wasm.
#[no_mangle]
pub extern "C" fn run_fork() -> i64 {
    let parse = |src| temen_text::parse_module(src).ok();
    let (Some(m), Some(server), Some(guest)) =
        (parse(FORK_MANAGER), parse(FORK_SERVER), parse(FORK_GUEST))
    else {
        return i64::MIN;
    };
    let (Ok(eng), Ok(server_eng), Ok(guest_eng)) = (
        temen_runtime::compile_bytecode(&m),
        temen_runtime::compile_bytecode(&server),
        temen_runtime::compile_bytecode(&guest),
    ) else {
        return i64::MIN;
    };
    let pb = temen_runtime::StdPowerbox::new(Vec::new());
    let mut cfg = temen_runtime::RunConfig {
        caps: std::sync::Arc::clone(&pb) as std::sync::Arc<dyn temen_runtime::CapHandler>,
        initial_grants: vec![
            temen_runtime::InitialGrant {
                name: "instantiator".to_string(),
                kind: temen_runtime::GrantKind::Instantiator,
            },
            temen_runtime::InitialGrant {
                name: "stdout".to_string(),
                kind: temen_runtime::GrantKind::Host {
                    type_id: temen_ir::cap_id::STREAM,
                    inner_handle: temen_runtime::STD_HANDLE_STDOUT,
                },
            },
            // The server's and the guest's windows, and the twin's copy of the guest's (#2106).
            temen_runtime::InitialGrant {
                name: "budget".to_string(),
                kind: temen_runtime::GrantKind::BudgetLimits(temen_kernel::Limits {
                    mem: 3 << 18,
                    ..temen_kernel::Limits::default()
                }),
            },
            temen_runtime::InitialGrant {
                name: "server".to_string(),
                kind: temen_runtime::GrantKind::Module(server_eng),
            },
            temen_runtime::InitialGrant {
                name: "guest".to_string(),
                kind: temen_runtime::GrantKind::Module(guest_eng),
            },
        ],
        ..run_config(40_000_000)
    };
    pb.attach_domain_control(&mut cfg);
    let args: [i64; 5] = core::array::from_fn(|i| i64::from(temen_ir::handles::pack(i as u32, 1)));
    let out = temen_runtime::run(eng, 0, &args, cfg);
    let r = match out.exit {
        temen_kernel::ContextExit::Returned(vals) => match vals.first() {
            Some(&x) => x,
            None => return i64::MIN,
        },
        _ => return i64::MIN,
    };
    // The original resumed past the fork with reply_orig (100), and the shared sink carries BOTH
    // replies — proof the twin ran over its private window + duplicated powerbox.
    let bytes = pb.take_stdout();
    let mut vals: Vec<i64> = bytes
        .chunks_exact(8)
        .map(|c| i64::from_le_bytes(c.try_into().unwrap_or([0; 8])))
        .collect();
    vals.sort_unstable();
    if r == 100 && vals == [100, 200] {
        100
    } else {
        i64::MIN
    }
}

// ---- production entry: run an encoded guest module -------------------------------------------

/// `temen_run` completed and returned a guest `i64`.
pub const STATUS_OK: i32 = 0;
/// The bytes at the scratch buffer were not a well-formed encoded module.
pub const STATUS_DECODE_ERR: i32 = 1;
/// Fail-closed: the bytecode engine doesn't drive some op the module uses (no tree-walker fallback).
pub const STATUS_UNSUPPORTED: i32 = 2;
/// The guest trapped (masking/confinement violation, fuel exhaustion, explicit trap, …).
pub const STATUS_TRAP: i32 = 3;
/// The guest returned a result the entry cannot report: not a single `i64` for the compute entries,
/// not an integer for a program run ([`PbOutcome::ended`]).
pub const STATUS_BAD_RESULT: i32 = 4;

/// Most recent status (a `STATUS_*` code), read via [`temen_status`] after any run entry.
static mut LAST_STATUS: i32 = STATUS_OK;

// ---- linear-memory allocator: the host manages I/O buffers of arbitrary size ------------------
//
// Replaces the old fixed scratch buffers. The host calls [`temen_alloc`] to reserve `len` bytes in
// *this module's* linear memory (the Rust allocator grows it as needed — no 1 MiB cap), writes the
// encoded module / stdin there, passes the `(ptr, len)` to a run entry, then [`temen_dealloc`]s it.
// Allocations are plain bytes (alignment 1), so `dealloc` only needs the same `len`.

/// Allocate `len` bytes (alignment 1) in linear memory; returns the pointer (null for `len == 0` or
/// on allocation failure). Pair every non-null result with a [`temen_dealloc`] of the same `len`.
#[no_mangle]
pub extern "C" fn temen_alloc(len: usize) -> *mut u8 {
    match Layout::from_size_align(len, 1) {
        Ok(layout) if len != 0 => unsafe { std::alloc::alloc(layout) },
        _ => core::ptr::null_mut(),
    }
}

/// Borrow a host-filled buffer as a slice, tolerating the `(null, 0)` an empty [`temen_alloc`] hands
/// back — `from_raw_parts` is UB on a null base even for a zero length, and an FFI argument that is
/// legitimately empty (a reactor with no `fs` file) hits exactly that.
///
/// # Safety
/// `[ptr, len)` must be a live allocation the host filled, valid for the duration of the call.
unsafe fn host_slice<'a>(ptr: *const u8, len: usize) -> &'a [u8] {
    if ptr.is_null() || len == 0 {
        &[]
    } else {
        // SAFETY: the caller guarantees the range is a live allocation it just filled.
        unsafe { core::slice::from_raw_parts(ptr, len) }
    }
}

/// Free a [`temen_alloc`]ation — `ptr`/`len` must match the original request. No-op for a null `ptr`
/// or `len == 0`. (Do **not** call this on the `temen_stdout_ptr`/`temen_stderr_ptr` buffers: those are
/// cdylib-managed, reclaimed on the next [`temen_run_pb`].)
#[no_mangle]
pub extern "C" fn temen_dealloc(ptr: *mut u8, len: usize) {
    if ptr.is_null() || len == 0 {
        return;
    }
    if let Ok(layout) = Layout::from_size_align(len, 1) {
        unsafe { std::alloc::dealloc(ptr, layout) };
    }
}

/// `1` on a 64-bit (`wasm64`/`memory64`) build, `0` on `wasm32` — so a host harness knows whether
/// the pointer/length ABI values are `i64` (BigInt) or `i32`.
#[no_mangle]
pub extern "C" fn temen_abi_is64() -> i32 {
    (core::mem::size_of::<usize>() == 8) as i32
}

/// Status of the most recent run entry (one of the `STATUS_*` codes).
#[no_mangle]
pub extern "C" fn temen_status() -> i32 {
    // SAFETY: single-threaded wasm; plain `i32` read.
    unsafe { LAST_STATUS }
}

/// Execute function 0 of `m` on `temen_runtime` (`Engine::Bytecode`, `RunMode::Cooperative`)
/// with `args` and a deny-all capability set, returning `(status, value)` matching the
/// [`temen_run`] / [`temen_run0`] ABI. Shared by the wasm entry points and native `gencorpus`.
pub fn run_exec(m: &temen_ir::Module, args: &[i64]) -> (i32, i64) {
    let Ok(eng) = temen_runtime::compile_bytecode(m) else {
        return (STATUS_UNSUPPORTED, 0);
    };
    let cfg = run_config(DEFAULT_FUEL);
    let out = temen_runtime::run(eng, 0, args, cfg);
    match out.exit {
        temen_kernel::ContextExit::Returned(vals) => {
            if matches!(
                m.funcs.first().and_then(|f| f.results.first()),
                Some(temen_ir::ValType::I64)
            ) && !vals.is_empty()
            {
                (STATUS_OK, vals[0])
            } else {
                (STATUS_BAD_RESULT, 0)
            }
        }
        temen_kernel::ContextExit::Trapped(_) | temen_kernel::ContextExit::Exited(_) => {
            (STATUS_TRAP, 0)
        }
    }
}

/// Decode the `len` bytes at `ptr` as an Temen IR module, run function 0 on `temen_runtime` with
/// `args` and a deny-all `Host`, and return its first `i64` result (`0` on any non-`OK` status —
/// read [`temen_status`] to disambiguate). Sets [`LAST_STATUS`]. Shared by [`temen_run`]/[`temen_run0`].
fn run_at(ptr: *const u8, len: usize, args: &[i64]) -> i64 {
    let set = |s: i32| unsafe { LAST_STATUS = s };
    // SAFETY: the host guarantees `[ptr, ptr+len)` is a live `temen_alloc`ation it just filled.
    let bytes = unsafe { core::slice::from_raw_parts(ptr, len) };
    let m = match temen_encode::decode_module(bytes) {
        Ok(m) => m,
        Err(_) => {
            set(STATUS_DECODE_ERR);
            return 0;
        }
    };
    let (status, val) = run_exec(&m, args);
    set(status);
    val
}

/// Run the encoded module at `[ptr, ptr+len)` passing a single `i64` argument (the common shape).
#[no_mangle]
pub extern "C" fn temen_run(ptr: *const u8, len: usize, arg: i64) -> i64 {
    run_at(ptr, len, &[arg])
}

/// Run the encoded module at `[ptr, ptr+len)` with **no** arguments — e.g. the `() -> (i64)` thread
/// kernels that spawn/join cooperatively on the engine's `drive`.
#[no_mangle]
pub extern "C" fn temen_run0(ptr: *const u8, len: usize) -> i64 {
    run_at(ptr, len, &[])
}

/// `verify_module` rejected the decoded module ([`temen_prep_bench`]).
pub const STATUS_VERIFY_ERR: i32 = 6;

/// **Benchmark entry: the safe module-load path a browser must run before it can execute a guest.**
/// Decode the module at `[ptr, ptr+len)`, `verify_module` it (the escape-freedom TCB gate — never
/// skippable, however trusted the producer), and `bytecode::compile_module` it (the interpreter's
/// per-module cold cost). Sets [`temen_status`]; returns the function count (`0` on any error). The host
/// times this call to measure the **module-prep tax inside the wasm sandbox** — decode + verify +
/// compile of a *pre-translated, pre-resolved* `.temen` — the wasm counterpart to the native
/// `prep_temen` example. This is the one-time cost a fast-loading demo pays per page load (translation
/// is done at build time); its ratio to the native example is the sandbox tax on loading (see
/// `BOOTSPEED.md`). No powerbox run happens here. Driven by `browser/bench_prep.mjs`.
#[no_mangle]
pub extern "C" fn temen_prep_bench(ptr: *const u8, len: usize) -> i64 {
    let set = |s: i32| unsafe { LAST_STATUS = s };
    // SAFETY: the host guarantees `[ptr, ptr+len)` is a live `temen_alloc`ation it just filled.
    let bytes = unsafe { core::slice::from_raw_parts(ptr, len) };
    let m = match temen_encode::decode_module(bytes) {
        Ok(m) => m,
        Err(_) => {
            set(STATUS_DECODE_ERR);
            return 0;
        }
    };
    match temen_runtime::compile_bytecode(&m) {
        Ok(_) => {}
        Err(temen_runtime::BuildError::Verify(_)) => {
            set(STATUS_VERIFY_ERR);
            return 0;
        }
        Err(_) => {
            set(STATUS_UNSUPPORTED);
            return 0;
        }
    }
    set(STATUS_OK);
    m.funcs.len() as i64
}

/// **Benchmark entry: run an arbitrary kernel function under the LLVM-frontend ABI.** Decode the
/// module at `[mod_ptr, mod_len)`, run function `func` on the bytecode engine with the frontend's
/// `(sp, n)` calling convention — `(sp, n)` for a ≥2-param entry, `(n)` for a 1-param one — under a
/// deny-all `Host`, and return its first result widened to `i64` (`0` on any non-`OK` status; read
/// [`temen_status`]). Each argument is coerced to its declared `ValType` so a 32-bit `n` param (the
/// `cross_engine` kernels) and a 64-bit one (the `embench` kernels, `long n`) both run correctly.
///
/// This is the seam the cross-engine benchmark uses to time the **bytecode engine running inside
/// wasm** (`crates/temen-llvm/examples/cross_engine.rs`'s `temen-bytecode-wasm` row, driven via
/// `browser/bench.mjs`) on the *same* LLVM-frontend IR the native `temen-bytecode` row runs — isolating
/// the cost of the wasm sandbox over the interpreter. `temen_run`/`temen_run0` only reach function 0 with
/// a fixed arity, so a dedicated entry is needed to drive a kernel exported at an arbitrary index.
#[no_mangle]
pub extern "C" fn temen_run_bench(
    mod_ptr: *const u8,
    mod_len: usize,
    func: u32,
    sp: i64,
    n: i64,
) -> i64 {
    let set = |s: i32| unsafe { LAST_STATUS = s };
    // SAFETY: the host guarantees `[mod_ptr, mod_len)` is a live `temen_alloc`ation it just filled.
    let bytes = unsafe { core::slice::from_raw_parts(mod_ptr, mod_len) };
    let m = match temen_encode::decode_module(bytes) {
        Ok(m) => m,
        Err(_) => {
            set(STATUS_DECODE_ERR);
            return 0;
        }
    };
    let Some(f) = m.funcs.get(func as usize) else {
        set(STATUS_UNSUPPORTED);
        return 0;
    };
    // Frontend ABI: the entry is `func(sp, n)`; a 1-param entry (e.g. a hand-written text kernel)
    // takes just `n`. Coerce each value to the declared param type (i32 vs i64 `n`); pad any extra
    // params with 0 of their type.
    let supplied: &[i64] = if f.params.len() >= 2 { &[sp, n] } else { &[n] };
    let raw_args: Vec<i64> = f
        .params
        .iter()
        .enumerate()
        .map(|(i, ty)| {
            let raw = supplied.get(i).copied().unwrap_or(0);
            match ty {
                temen_ir::ValType::I32 => (raw as i32) as i64,
                _ => raw,
            }
        })
        .collect();
    let Ok(eng) = temen_runtime::compile_bytecode(&m) else {
        set(STATUS_UNSUPPORTED);
        return 0;
    };
    let cfg = run_config(DEFAULT_FUEL);
    let out = temen_runtime::run(eng, func, &raw_args, cfg);
    match out.exit {
        temen_kernel::ContextExit::Returned(vals) => match (f.results.first(), vals.first()) {
            (Some(temen_ir::ValType::I64), Some(&x)) => {
                set(STATUS_OK);
                x
            }
            (Some(temen_ir::ValType::I32), Some(&x)) => {
                set(STATUS_OK);
                (x as i32) as i64
            }
            _ => {
                set(STATUS_BAD_RESULT);
                0
            }
        },
        temen_kernel::ContextExit::Trapped(_) | temen_kernel::ContextExit::Exited(_) => {
            set(STATUS_TRAP);
            0
        }
    }
}

// ---- shared-memory window: run the engine over a caller-owned region of *this* linear memory ----
//
// THREADS.md step 4. `temen_run` runs over a window the engine backs internally; `temen_run_shared` runs
// over a window the **host** carves out of this module's linear memory (`[win_ptr, win_size)`, via
// `temen_alloc`). Built as a wasm threads module (shared memory + `+atomics`), that linear memory is
// the host's `SharedArrayBuffer`, so the window lives in shared memory — the substrate the parallel
// mode's per-vCPU Workers will all execute over. Today still cooperative (one thread); the only
// change from `temen_run` is *where the guest window lives*. Stateless (no `static mut`), so two
// Workers running it over **disjoint** windows don't race on engine ABI globals.

/// Decode the module at `[mod_ptr, mod_len)` and run function 0 over the guest window
/// `[win_ptr, win_ptr+win_size)` of this module's linear memory (a `Region::shared`; `win_size` must
/// cover the module's `memory` size). Returns the guest's `i64` result, or `i64::MIN` on
/// decode/unsupported/trap/non-`i64`. The host reads the guest's memory effects directly from the
/// window region afterward.
#[no_mangle]
pub extern "C" fn temen_run_shared(
    mod_ptr: *const u8,
    mod_len: usize,
    win_ptr: *mut u8,
    win_size: usize,
    arg: i64,
) -> i64 {
    // SAFETY: the host guarantees `[mod_ptr, mod_len)` is a live `temen_alloc`ation it just filled.
    let bytes = unsafe { host_slice(mod_ptr, mod_len) };
    let Ok(m) = temen_encode::decode_module(bytes) else {
        return i64::MIN;
    };
    let Ok(eng) = temen_runtime::compile_bytecode(&m) else {
        return i64::MIN;
    };
    // SAFETY: the host guarantees `[win_ptr, win_size)` is a live `temen_alloc`ed region of this linear
    // memory used solely as this guest window for the call. The `unsafe` borrow lives here in the
    // embedder; the engine stays `#![forbid(unsafe_code)]` and just takes the `Arc<Region>`.
    let back = std::sync::Arc::new(unsafe { temen_mem::Region::shared(win_ptr, win_size as u64) });
    let arity = m.funcs.first().map_or(0, |f| f.params.len());
    let args: &[i64] = if arity >= 1 { &[arg] } else { &[] };
    let cfg = temen_runtime::RunConfig {
        external_region: Some(back),
        ..run_config(DEFAULT_FUEL)
    };
    let out = temen_runtime::run(eng, 0, args, cfg);
    match out.exit {
        temen_kernel::ContextExit::Returned(vals) => {
            match (
                m.funcs.first().and_then(|f| f.results.first()),
                vals.first(),
            ) {
                (Some(temen_ir::ValType::I64), Some(&x)) => x,
                (Some(temen_ir::ValType::I32), Some(&x)) => (x as i32) as i64,
                _ => i64::MIN,
            }
        }
        temen_kernel::ContextExit::Trapped(_) | temen_kernel::ContextExit::Exited(_) => i64::MIN,
    }
}

// ==== A parallel run's recipe: what the page publishes before the run =============================
//
// A parallel run is executor 2 across Web Workers ([`temen_x2_open`], #1414 B6): the root's Worker
// opens and pumps it, each thread of the run on a Worker of its own, all over the one shared linear
// memory. Before the run the page publishes its recipe here: the powerbox the root is granted
// (`temen_par_powerbox*`) and how many Workers can run at once. A recipe is leaked into the shared
// memory and its pointer published in a `static`, which every Worker's instance reads alike.

/// Allocate `len` bytes **16-aligned** (so windows and the cells Workers touch with `Atomics` are
/// naturally aligned for the engine's hardware atomics, which `temen_alloc`'s align-1 does not
/// guarantee). Leaked for the run (the parallel demo never frees; the process exits). Null on `len==0`.
#[no_mangle]
pub extern "C" fn temen_par_alloc(len: usize) -> *mut u8 {
    match Layout::from_size_align(len, 16) {
        Ok(layout) if len != 0 => unsafe { std::alloc::alloc_zeroed(layout) },
        _ => core::ptr::null_mut(),
    }
}

/// Temen scalar `ValType` → the Worker's marshalling type code (`0` = i32, `1` = i64, `2` = f32, `3` =
/// f64). `None` for `v128` (the Worker has no lane marshalling — such a unit stays on the interp).
fn scalar_type_code(t: temen_ir::ValType) -> Option<u8> {
    match t {
        temen_ir::ValType::I32 => Some(0),
        temen_ir::ValType::I64 => Some(1),
        temen_ir::ValType::F32 => Some(2),
        temen_ir::ValType::F64 => Some(3),
        _ => None,
    }
}

/// #2251 — how many of a run's threads run at once, each on a Worker of its own: the page's core count (`navigator.hardwareConcurrency`), set by [`temen_par_set_workers`] before
/// the run. `0` until the page sets it, which leaves each host's default (1 on wasm).
#[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
static PAR_WORKERS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// #2251 — the page tells the run how many Workers can run at once, what a guest's
/// `self.parallelism` answers (bounded by its lane cap). `navigator.hardwareConcurrency`; call it
/// before starting the run. Linear memory is shared, so every Worker's engine sees it.
#[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
#[no_mangle]
pub extern "C" fn temen_par_set_workers(n: usize) {
    PAR_WORKERS.store(n, std::sync::atomic::Ordering::Release);
}

// ---- Executor-2 run recipe (#2912) --------------------------------------------------------------
// A single `Mutex<Option<Arc<ParRecipe>>>` replaces the four leaked `AtomicUsize` pointers and
// `PAR_JIT_CODEGEN`. One-hot is enforced by construction (publishing replaces the slot), and old
// recipes drop as soon as no in-flight run holds a cloned `Arc` (zero `&'static` leaks).

/// Live `ParRecipe` allocation count, compiled in tests to verify republishing drops old recipes.
#[cfg(test)]
static PAR_RECIPE_LIVE: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Drop guard tracking live [`ParRecipe`] instances in tests (`#2912`).
#[cfg(any(test, all(target_arch = "wasm32", target_feature = "atomics")))]
struct ParRecipeGuard;

#[cfg(any(test, all(target_arch = "wasm32", target_feature = "atomics")))]
impl ParRecipeGuard {
    fn new() -> Self {
        #[cfg(test)]
        PAR_RECIPE_LIVE.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        Self
    }
}

#[cfg(any(test, all(target_arch = "wasm32", target_feature = "atomics")))]
impl Drop for ParRecipeGuard {
    fn drop(&mut self) {
        #[cfg(test)]
        PAR_RECIPE_LIVE.fetch_sub(1, std::sync::atomic::Ordering::Relaxed);
    }
}

/// The shared §22 powerbox: a host-compiled unit staged for `(jit, code)`.
#[cfg(any(test, all(target_arch = "wasm32", target_feature = "atomics")))]
#[cfg_attr(
    not(all(target_arch = "wasm32", target_feature = "atomics")),
    allow(dead_code)
)]
struct ParPowerbox {
    service: Vec<u8>,
    codegen: std::sync::atomic::AtomicBool,
}

/// The §14 run recipe: `Instantiator` authority + an optional `Module` grant + an optional `Budget`
/// (#1286: `minter_quota > 0` bytes of detached-window admission).
#[cfg(any(test, all(target_arch = "wasm32", target_feature = "atomics")))]
#[cfg_attr(
    not(all(target_arch = "wasm32", target_feature = "atomics")),
    allow(dead_code)
)]
struct ParInstCfg {
    module: Option<temen_ir::Module>,
    minter_quota: u64,
}

/// The shared I/O powerbox recipe: the prebuilt [`temen_runtime::RunConfig`] (taken once by
/// [`temen_x2_open`]), plus the live [`temen_runtime::StdPowerbox`], optional `DeclaredCapHub`,
/// `vm_fs`, framebuffer cell, and entry arg handle.
#[cfg(any(test, all(target_arch = "wasm32", target_feature = "atomics")))]
#[cfg_attr(
    not(all(target_arch = "wasm32", target_feature = "atomics")),
    allow(dead_code)
)]
struct ParIoCfg {
    cfg: std::sync::Mutex<Option<temen_runtime::RunConfig>>,
    pb: std::sync::Arc<temen_runtime::StdPowerbox>,
    hub: Option<std::sync::Arc<temen_runtime::DeclaredCapHub>>,
    vm_fs: Option<temen_fs::MemFsHandle>,
    /// The `Stream(Out)` handle — the root's single entry arg. `None` for the **on-ramp** recipe
    /// ([`temen_par_powerbox_onramp`]): its entry is the paramless manifest `_start`.
    out: Option<i32>,
    /// The last frame the guest presented through `display` (the on-ramp recipe's), for the run's
    /// report as the pump's carries it.
    frame: std::sync::Arc<std::sync::Mutex<Option<Frame>>>,
    /// The host-answered caps the on-ramp recipe declares (#1414 5b-2), which the page answers.
    caps: Vec<String>,
    /// Whether the page feeds the run's stdin as it runs (#1414 5b-2): a read of empty stdin then
    /// waits for more (`StdPowerbox::set_stdin_blocking`), until the page ends it.
    fed_later: bool,
}

/// #2317 — Warm-session recipe for Executor 2: carries the open warm session's cached program,
/// `eval_run` entry, snapshot bytes/page-map, and its on-ramp I/O powerbox so `temen_x2_open`
/// restores a fresh window per run over the shared parallel driver (Invariant #15).
#[cfg(any(test, all(target_arch = "wasm32", target_feature = "atomics")))]
#[cfg_attr(
    not(all(target_arch = "wasm32", target_feature = "atomics")),
    allow(dead_code)
)]
struct ParWarmCfg {
    prog: std::sync::Arc<CachedProgram>,
    io: std::sync::Arc<ParIoCfg>,
    eval_fn: temen_ir::FuncIdx,
    entry_sp: u64,
    warm_bytes: Vec<u8>,
    warm_prots: Vec<(u64, u8)>,
}

/// #2376 — POSIX-session recipe for Executor 2: carries the built POSIX `RunConfig` and shared
/// `Posix` personality so `temen_x2_open` runs POSIX process trees (`fork`/`execve`/`waitpid`,
/// pipes, threads, memfs) over the shared parallel driver (Invariant #15).
#[cfg(any(test, all(target_arch = "wasm32", target_feature = "atomics")))]
#[cfg_attr(
    not(all(target_arch = "wasm32", target_feature = "atomics")),
    allow(dead_code)
)]
struct ParPosixCfg {
    cfg: std::sync::Mutex<Option<temen_runtime::RunConfig>>,
    posix: temen_posix::Posix,
    /// Pre-prepared nimony driver (`PreparedTool`) + toolchain token when published by
    /// [`nimony::temen_par_powerbox_nim`].
    #[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
    nim: Option<(nimony::PreparedTool, u32)>,
}

/// Publish a nimony POSIX session recipe for Executor 2 (`#2376`, called by
/// [`nimony::temen_par_powerbox_nim`]).
#[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
pub(crate) fn publish_par_nim_recipe(
    cfg: temen_runtime::RunConfig,
    posix: temen_posix::Posix,
    driver: nimony::PreparedTool,
    token: u32,
) {
    set_par_recipe(Some(ParRecipeKind::Posix(std::sync::Arc::new(
        ParPosixCfg {
            cfg: std::sync::Mutex::new(Some(cfg)),
            posix,
            nim: Some((driver, token)),
        },
    ))));
}

/// One-hot executor-2 run recipe (`#2912`).
#[cfg(any(test, all(target_arch = "wasm32", target_feature = "atomics")))]
#[cfg_attr(
    not(all(target_arch = "wasm32", target_feature = "atomics")),
    allow(dead_code)
)]
enum ParRecipeKind {
    Pb(ParPowerbox),
    Inst(Box<ParInstCfg>),
    Io(std::sync::Arc<ParIoCfg>),
    Warm(std::sync::Arc<ParWarmCfg>),
    Posix(std::sync::Arc<ParPosixCfg>),
    JitRt {
        codegen: std::sync::atomic::AtomicBool,
    },
}

#[cfg(any(test, all(target_arch = "wasm32", target_feature = "atomics")))]
struct ParRecipe {
    kind: ParRecipeKind,
    _guard: ParRecipeGuard,
}

#[cfg(any(test, all(target_arch = "wasm32", target_feature = "atomics")))]
impl ParRecipe {
    fn new(kind: ParRecipeKind) -> std::sync::Arc<Self> {
        std::sync::Arc::new(Self {
            kind,
            _guard: ParRecipeGuard::new(),
        })
    }
}

/// The single published executor-2 run recipe, shared across Workers via shared linear memory.
#[cfg(any(test, all(target_arch = "wasm32", target_feature = "atomics")))]
static PAR_RECIPE: std::sync::Mutex<Option<std::sync::Arc<ParRecipe>>> =
    std::sync::Mutex::new(None);

#[cfg(any(test, all(target_arch = "wasm32", target_feature = "atomics")))]
fn set_par_recipe(recipe: Option<ParRecipeKind>) {
    *PAR_RECIPE.lock().unwrap_or_else(|e| e.into_inner()) = recipe.map(ParRecipe::new);
}

#[cfg(any(test, all(target_arch = "wasm32", target_feature = "atomics")))]
#[cfg_attr(not(test), allow(dead_code))]
fn par_recipe_io() -> Option<std::sync::Arc<ParIoCfg>> {
    let guard = PAR_RECIPE.lock().unwrap_or_else(|e| e.into_inner());
    match guard.as_deref().map(|r| &r.kind) {
        Some(ParRecipeKind::Io(io)) => Some(std::sync::Arc::clone(io)),
        Some(ParRecipeKind::Warm(w)) => Some(std::sync::Arc::clone(&w.io)),
        _ => None,
    }
}

#[cfg(any(test, all(target_arch = "wasm32", target_feature = "atomics")))]
#[cfg_attr(
    not(all(target_arch = "wasm32", target_feature = "atomics")),
    allow(dead_code)
)]
fn par_recipe_stdout() -> Option<Vec<u8>> {
    let guard = PAR_RECIPE.lock().unwrap_or_else(|e| e.into_inner());
    match guard.as_deref().map(|r| &r.kind) {
        Some(ParRecipeKind::Io(io)) => Some(io.pb.stdout()),
        Some(ParRecipeKind::Warm(w)) => Some(w.io.pb.stdout()),
        Some(ParRecipeKind::Posix(p)) => Some(p.posix.stdout()),
        _ => None,
    }
}

#[cfg(any(test, all(target_arch = "wasm32", target_feature = "atomics")))]
#[cfg_attr(
    not(all(target_arch = "wasm32", target_feature = "atomics")),
    allow(dead_code)
)]
fn par_recipe_stderr() -> Option<Vec<u8>> {
    let guard = PAR_RECIPE.lock().unwrap_or_else(|e| e.into_inner());
    match guard.as_deref().map(|r| &r.kind) {
        Some(ParRecipeKind::Io(io)) => Some(io.pb.stderr()),
        Some(ParRecipeKind::Warm(w)) => Some(w.io.pb.stderr()),
        Some(ParRecipeKind::Posix(p)) => Some(p.posix.stderr()),
        _ => None,
    }
}

/// Take a `Pb` recipe once or clone any other active recipe for [`temen_x2_open`].
#[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
fn take_or_clone_par_recipe() -> Option<std::sync::Arc<ParRecipe>> {
    let mut guard = PAR_RECIPE.lock().unwrap_or_else(|e| e.into_inner());
    if matches!(
        guard.as_deref().map(|r| &r.kind),
        Some(ParRecipeKind::Pb(_))
    ) {
        guard.take()
    } else {
        guard.clone()
    }
}

/// `2^4 = 16` dispatch-table slots — the `Jit` table reservation of the §22 powerboxes, so a guest
/// `install` lands in range (mirrors [`jit_exec`]).
#[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
const PAR_JIT_TABLE_LOG2: u8 = 4;

/// `2^10 = 1024` dispatch-table slots for the on-ramp `Jit` grant — matches temen-run's
/// `CLI_JIT_TABLE_LOG2`. A self-hosted guest (the JACL compiler) binds a staged unit's `Slot` imports
/// to its own functions by index, so the table must cover the host program's function count (~800).
/// This is the **minimum**: a guest with more functions needs a bigger table (see
/// [`tierup_table_log2`]).
const ONRAMP_JIT_TABLE_LOG2: u8 = 10;

/// The B2 shared dispatch-table log2 for a guest with `n_funcs` functions (#1009 Mechanism 1): at
/// least [`ONRAMP_JIT_TABLE_LOG2`], but grown so `1 << log2` covers every function — exactly the
/// size the runtime's dispatch table takes (`max(1 << log2, n.next_power_of_two())`). A **fixed**
/// `1 << ONRAMP_JIT_TABLE_LOG2` under-sized the emitted table for a guest with more than 1024
/// functions (QuickJS 1185, SQLite 1445, Tcl 2669), so a high-index `call.dyn` masked `idx & 1023`
/// in the emitted leaf but `idx & (2*n-1)` on the interpreter — a wrong slot (→ "null function /
/// signature mismatch", or a wrong-but-typed function). Threaded through the emit, the engine table,
/// the slot mirror, the unit emitter, and the driver accessor so all four agree on `1 << log2`.
fn tierup_table_log2(n_funcs: usize) -> u8 {
    let ceil = (n_funcs.max(1) as u64).next_power_of_two().trailing_zeros() as u8;
    ONRAMP_JIT_TABLE_LOG2.max(ceil)
}

/// Shared publish path for [`temen_par_powerbox`] and [`temen_par_powerbox_jit_codegen`]: decode
/// `guest` to validate its memory size against `service_src`, encode `service_src`, and publish it
/// as the next run's staged §22 unit recipe.
#[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
fn par_publish_jit_service(
    guest_ptr: *const u8,
    guest_len: usize,
    service_src: &str,
    codegen: bool,
) -> i32 {
    // SAFETY: the host guarantees `[guest_ptr, guest_len)` is a live allocation it just filled.
    let bytes = unsafe { core::slice::from_raw_parts(guest_ptr, guest_len) };
    let Ok(m) = temen_encode::decode_module(bytes) else {
        return 0;
    };
    let Ok(service_m) = temen_text::parse_module(service_src) else {
        return 0;
    };
    let service = temen_encode::encode_module(&service_m);
    let empty_symtab = temen_encode::encode_symbol_table(&temen_ir::SymbolTable::default());
    if temen_runtime::validate_and_link_unit(
        &service,
        m.memory.map(|mc| mc.size_log2),
        &empty_symtab,
        false,
        temen_runtime::JitDurableMode::Strict,
        &[],
    )
    .is_err()
    {
        return 0;
    }
    set_par_recipe(Some(ParRecipeKind::Pb(ParPowerbox {
        service,
        codegen: std::sync::atomic::AtomicBool::new(codegen),
    })));
    1
}

/// Build the **shared powerbox** for a §22-JIT run: grant the `Jit` cap (16-slot table) and stage
/// [`JIT_SERVICE`] into it, then publish the recipe for every Worker. `guest`'s declared memory
/// sizes the domain (the validator's memory-match precondition). Returns `1` on success, `0` on
/// decode / parse / validate failure. Call **once** (on the main thread) before the run.
#[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
#[no_mangle]
pub extern "C" fn temen_par_powerbox(guest_ptr: *const u8, guest_len: usize) -> i32 {
    par_publish_jit_service(guest_ptr, guest_len, JIT_SERVICE, false)
}

/// A **float** §22 unit for the real-codegen proof: `fservice(a, b) = a*b + 100.0`, all `f64` — so
/// the Worker marshals args from the slot bits to JS `Number`s and the `f64` result back to its bits
/// (the ABI generalization to floats). `fservice(6.0, 7.0) = 142.0`.
#[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
const JIT_SERVICE_FLOAT: &str = r#"memory 16
func (f64, f64) -> (f64) {
block 0 (v0: f64, v1: f64) {
  v2 = f64.mul v0 v1
  v3 = f64.const 100.0
  v4 = f64.add v2 v3
  return v4
  }
}
"#;

/// Which §22 unit the codegen powerbox host-compiles + emits: `0` = the i32 [`JIT_SERVICE`] (the
/// default, matching the interp `#jit` item), `1` = the f64 [`JIT_SERVICE_FLOAT`]. The JS host sets
/// this (via [`temen_par_jit_codegen_service`]) before the run to exercise int vs float marshalling.
#[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
static PAR_JIT_SERVICE: std::sync::atomic::AtomicI32 = std::sync::atomic::AtomicI32::new(0);

/// Select the unit [`temen_par_powerbox_jit_codegen`] host-compiles for the next run (`0` = i32
/// service, `1` = f64 service).
#[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
#[no_mangle]
pub extern "C" fn temen_par_jit_codegen_service(kind: i32) {
    PAR_JIT_SERVICE.store(kind, std::sync::atomic::Ordering::Release);
}

#[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
fn codegen_service_src() -> &'static str {
    if PAR_JIT_SERVICE.load(std::sync::atomic::Ordering::Acquire) == 1 {
        JIT_SERVICE_FLOAT
    } else {
        JIT_SERVICE
    }
}

/// Toggle codegen mode on the current §22 powerbox (`on != 0` ⇒ `Jit.invoke` runs on emitted wasm;
/// `0` ⇒ the interpreter services it in-Rust). Lets a host run the **same** guest + unit both ways
/// for a differential (the emitted region must match the interpreter). Set by
/// [`temen_par_powerbox_jit_codegen`]; a host that wants the interpreter path flips it off.
#[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
#[no_mangle]
pub extern "C" fn temen_par_jit_set_codegen(on: i32) {
    let guard = PAR_RECIPE.lock().unwrap_or_else(|e| e.into_inner());
    match guard.as_deref().map(|r| &r.kind) {
        Some(ParRecipeKind::Pb(pb)) => {
            pb.codegen
                .store(on != 0, std::sync::atomic::Ordering::Release);
        }
        Some(ParRecipeKind::JitRt { codegen }) => {
            codegen.store(on != 0, std::sync::atomic::Ordering::Release);
        }
        _ => {}
    }
}

/// Build the **shared powerbox** for a §22 **real-codegen** run: like [`temen_par_powerbox`] but the
/// host-compiled unit is the scalar service selected by [`codegen_service_src`] (i32 [`JIT_SERVICE`]
/// or f64 [`JIT_SERVICE_FLOAT`]), and codegen mode is on, so a guest's `Jit.invoke` runs it on
/// emitted wasm. Returns `1`, or `0` on a decode, parse or validate failure. Call **once** (on the
/// main thread) before the run.
#[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
#[no_mangle]
pub extern "C" fn temen_par_powerbox_jit_codegen(guest_ptr: *const u8, guest_len: usize) -> i32 {
    par_publish_jit_service(guest_ptr, guest_len, codegen_service_src(), true)
}

// ---- §14 instantiate: the root's recipe (THREADS.md 4c-domain §14-D2) ----------------------------

/// Publish the §14 run recipe: the root gets an `Instantiator`; a non-empty `[mod_ptr, mod_len)` is
/// decoded as the **granted module** it spawns (`0` len ⇒ no grant); a non-zero `minter_quota` grants
/// the root a `Budget` of that many bytes of `mem` (#1286 — the admission for a detached spawn; its
/// handle follows the module's in the root's args). Returns `1`, or `0` on a bad module. Call once
/// (on the main thread) before the run.
#[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
#[no_mangle]
pub extern "C" fn temen_par_powerbox_inst(
    mod_ptr: *const u8,
    mod_len: usize,
    minter_quota: u64,
) -> i32 {
    let module = if mod_len == 0 {
        None
    } else {
        // SAFETY: the host guarantees `[mod_ptr, mod_len)` is a live allocation it just filled.
        let bytes = unsafe { core::slice::from_raw_parts(mod_ptr, mod_len) };
        match temen_encode::decode_module(bytes) {
            Ok(m) => Some(m),
            Err(_) => return 0,
        }
    };
    set_par_recipe(Some(ParRecipeKind::Inst(Box::new(ParInstCfg {
        module,
        minter_quota,
    }))));
    1
}

/// The §14 recipe's root [`temen_runtime::RunConfig`] for a run of `module`: an `Instantiator`,
/// the granted module and a `Budget` when the recipe has them, and the root's args (their handles,
/// in that order). A run whose children tier up through their module's emit (`outline`, #1414 ED-2)
/// grants that module outlined, as the run's own program is, so a child's spawn, join and wait sit
/// in wrappers its emitted entry bounces to (#2443).
#[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
fn par_inst_powerbox(
    cfg: &ParInstCfg,
    module: &temen_ir::Module,
    outline: bool,
) -> (temen_runtime::RunConfig, Vec<i64>) {
    let mut run_cfg = run_config(DEFAULT_FUEL);
    let mut args = Vec::new();
    let inst = temen_ir::handles::pack(run_cfg.initial_grants.len() as u32, 1);
    run_cfg.initial_grants.push(temen_runtime::InitialGrant {
        name: "instantiator".to_string(),
        kind: temen_runtime::GrantKind::Instantiator,
    });
    args.push(i64::from(inst));
    if let Some(m) = &cfg.module {
        let mut m = m.clone();
        if outline {
            temen_wasm_jit::outline_cap_calls(&mut m);
        }
        if let Ok(eng) = temen_runtime::compile_bytecode(&m) {
            let h = temen_ir::handles::pack(run_cfg.initial_grants.len() as u32, 1);
            run_cfg.initial_grants.push(temen_runtime::InitialGrant {
                name: "module".to_string(),
                kind: temen_runtime::GrantKind::Module(eng),
            });
            args.push(i64::from(h));
        }
    }
    if cfg.minter_quota > 0 {
        let h = temen_ir::handles::pack(run_cfg.initial_grants.len() as u32, 1);
        run_cfg.initial_grants.push(temen_runtime::InitialGrant {
            name: "budget".to_string(),
            kind: temen_runtime::GrantKind::BudgetLimits(temen_kernel::Limits {
                mem: cfg.minter_quota,
                ..temen_kernel::Limits::default()
            }),
        });
        args.push(i64::from(h));
    }
    // #2219: a root that spawns copies of itself finds its child image as `"child"`, as under the
    // reference powerboxes. Granted after the positional handles, so they keep their values.
    if let Some(Ok(child_mod)) = temen_ir::child_image(module) {
        if let Ok(child_eng) = temen_runtime::compile_bytecode(&child_mod) {
            run_cfg.initial_grants.push(temen_runtime::InitialGrant {
                name: "child".to_string(),
                kind: temen_runtime::GrantKind::Module(child_eng),
            });
        }
    }
    (run_cfg, args)
}

// ---- 4d: host I/O across Workers — the run's shared powerbox ------------------------------------

/// Publish the run's **shared I/O powerbox**: a fresh [`temen_runtime::StdPowerbox`] granted a
/// `Stream(Out)` at slot 0. The root is seeded with `[out_handle]`; read the accumulated stdout
/// back after the run via [`temen_par_stdout_len`] + [`temen_par_stdout_ptr`]. Call once (on the
/// main thread) before the run; last-published run recipe wins.
#[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
#[no_mangle]
pub extern "C" fn temen_par_powerbox_io() -> i32 {
    let pb = temen_runtime::StdPowerbox::new(Vec::new());
    attach_browser_stream_tees(&pb);
    let mut cfg = run_config(DEFAULT_FUEL);
    cfg.caps = std::sync::Arc::clone(&pb) as std::sync::Arc<dyn temen_runtime::CapHandler>;
    cfg.initial_grants = vec![temen_runtime::InitialGrant {
        name: "stdout".to_string(),
        kind: temen_runtime::GrantKind::Host {
            type_id: temen_ir::cap_id::STREAM,
            inner_handle: temen_runtime::STD_HANDLE_STDOUT,
        },
    }];
    pb.attach_domain_control(&mut cfg);
    let out = temen_ir::handles::pack(0, 1);
    set_par_recipe(Some(ParRecipeKind::Io(std::sync::Arc::new(ParIoCfg {
        cfg: std::sync::Mutex::new(Some(cfg)),
        pb,
        hub: None,
        vm_fs: None,
        out: Some(out),
        frame: Default::default(),
        caps: Vec::new(),
        fed_later: false,
    }))));
    1
}

/// Publish the **on-ramp powerbox** as the run's shared I/O powerbox (#152): the same grants a
/// single-threaded on-ramp run gets ([`grant_onramp_caps_runtime`] — the §3e prefix, the by-name
/// caps, the manifest import bindings), shared across every Worker of the run. So a `.temen` off
/// the on-ramp toolchain whose runtime `thread.spawn`s (JACL's worker pool, a pthreads C program)
/// runs each thread on its own Worker instead of multiplexing them on one. `stdin`
/// (`[stdin_ptr, stdin_len)`, null/empty ⇒ none) is seeded as the on-ramp run seeds it. Read the
/// streams back after the run via [`temen_par_stdout_len`] / [`temen_par_stderr_len`]; an `exit`
/// ends the run with its code ([`temen_exit_code`]).
///
/// #1414 5b-2: `[caps_ptr, caps_len)` names the host-answered caps the page answers, as
/// [`temen_coop_open`]'s do: a call to one is told to the Worker that pumps the run
/// ([`COOP_RUN_CAP_PARK`]), and the page answers it ([`temen_x2_answer`]). With `fed_later` set, the
/// page feeds stdin as the run goes ([`temen_x2_feed`]): a read of empty stdin waits for more, and
/// the run idles on it ([`COOP_RUN_IDLE`]) until the page feeds it or ends it
/// ([`temen_x2_feed_end`]). A JS host may leave the trailing three out (they read as zero).
///
/// What the page staged for the next open ([`Staged`]) is granted here too. A JS capability (#2579)
/// is answered inside the call, by its function on the page: the calling task's Worker sends the
/// call there and waits inside it (`web/worker.js`'s `js_cap_call`), and the page answers over the
/// task's window (`web/par.js`).
///
/// Returns `1`, or `0` — nothing published — for undecodable bytes or cap names, or a module the
/// on-ramp refuses ([`onramp_check`]) or whose required imports its powerbox does not grant (#2579,
/// its notes published). Call on the main thread before the run, like [`temen_par_powerbox_io`].
#[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
#[no_mangle]
pub extern "C" fn temen_par_powerbox_onramp(
    guest_ptr: *const u8,
    guest_len: usize,
    stdin_ptr: *const u8,
    stdin_len: usize,
    caps_ptr: *const u8,
    caps_len: usize,
    fed_later: i32,
) -> i32 {
    // SAFETY: the host guarantees both ranges are live allocations it just filled.
    let bytes = unsafe { core::slice::from_raw_parts(guest_ptr, guest_len) };
    let stdin: &[u8] = if stdin_ptr.is_null() || stdin_len == 0 {
        &[]
    } else {
        unsafe { core::slice::from_raw_parts(stdin_ptr, stdin_len) }
    };
    let (Ok(m), Some(caps)) = (
        temen_encode::decode_module(bytes),
        host_cap_names(caps_ptr, caps_len),
    ) else {
        return 0;
    };
    if onramp_check(&m).is_err() {
        return 0;
    }
    let Ok(eng) = temen_runtime::compile_bytecode(&m) else {
        return 0;
    };
    let staged = take_staged();
    let hub = temen_runtime::DeclaredCapHub::new();
    let Ok(mut rt) = grant_onramp_caps_runtime(&m, &eng, stdin, None, Some((&caps, &hub)), &staged)
    else {
        return 0;
    };
    rt.pb.set_stdin_blocking(fed_later != 0);
    let env = run_env();
    if !env.is_empty() {
        let refs: Vec<&[u8]> = env.iter().map(Vec::as_slice).collect();
        rt.cfg.args_blob = Some(temen_ir::write_args_blob(&[], &refs));
    }
    let frame = rt.caps.frame;
    set_par_recipe(Some(ParRecipeKind::Io(std::sync::Arc::new(ParIoCfg {
        cfg: std::sync::Mutex::new(Some(rt.cfg)),
        pb: rt.pb,
        hub: Some(hub),
        vm_fs: rt.vm_fs,
        out: None,
        frame,
        caps,
        fed_later: fed_later != 0,
    }))));
    1
}

/// #2317 — Publish a **warm-session** recipe for Executor 2 over the currently open
/// [`WARM_SESSION`] (opened via [`temen_warm_open`]): grants the on-ramp powerbox with `stdin`,
/// declared host-answered `caps`, `fed_later`, and staged capabilities, and snapshots the warm
/// image + page-map so [`temen_x2_open`] restores a fresh window per run and drives `eval_run` on
/// the shared parallel driver (Invariant #15). Returns `1`, or `0` if no warm session is open or
/// grants fail.
#[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
#[no_mangle]
pub extern "C" fn temen_par_powerbox_warm(
    stdin_ptr: *const u8,
    stdin_len: usize,
    caps_ptr: *const u8,
    caps_len: usize,
    fed_later: i32,
) -> i32 {
    let stdin: &[u8] = if stdin_ptr.is_null() || stdin_len == 0 {
        &[]
    } else {
        // SAFETY: the host guarantees `[stdin_ptr, stdin_len)` is a live allocation it just filled.
        unsafe { core::slice::from_raw_parts(stdin_ptr, stdin_len) }
    };
    let Some(caps) = host_cap_names(caps_ptr, caps_len) else {
        return 0;
    };
    let (prog, eval_fn, entry_sp, warm_bytes, warm_prots) = {
        let guard = WARM_SESSION.lock().unwrap_or_else(|e| e.into_inner());
        let Some(s) = guard.as_ref() else {
            return 0;
        };
        (
            std::sync::Arc::clone(&s.prog),
            s.eval_fn,
            s.entry_sp,
            s.warm.bytes.clone(),
            s.warm.prots.clone(),
        )
    };
    if onramp_check(&prog.module).is_err() {
        return 0;
    }
    let Some(eng) = prog.engine() else {
        return 0;
    };
    let staged = take_staged();
    let hub = temen_runtime::DeclaredCapHub::new();
    let Ok(mut rt) = grant_onramp_caps_runtime(
        &prog.module,
        &eng,
        stdin,
        None,
        Some((&caps, &hub)),
        &staged,
    ) else {
        return 0;
    };
    rt.pb.set_stdin_blocking(fed_later != 0);
    let env = run_env();
    if !env.is_empty() {
        let refs: Vec<&[u8]> = env.iter().map(Vec::as_slice).collect();
        rt.cfg.args_blob = Some(temen_ir::write_args_blob(&[], &refs));
    }
    let frame = rt.caps.frame;
    let io = std::sync::Arc::new(ParIoCfg {
        cfg: std::sync::Mutex::new(Some(rt.cfg)),
        pb: rt.pb,
        hub: Some(hub),
        vm_fs: rt.vm_fs,
        out: None,
        frame,
        caps,
        fed_later: fed_later != 0,
    });
    set_par_recipe(Some(ParRecipeKind::Warm(std::sync::Arc::new(ParWarmCfg {
        prog,
        io,
        eval_fn,
        entry_sp,
        warm_bytes,
        warm_prots,
    }))));
    1
}

/// #2376 — Publish a **POSIX-session** recipe for Executor 2 over `[guest_ptr, guest_len)`:
/// decodes the guest, parses NUL-separated `argv` (defaulting to `["prog"]`), reads environment
/// entries from [`temen_set_run_env`] (defaulting to `PATH=/bin`, `HOME=/` when unset), seeds
/// `stdin`, optional `/bin` executables (`bins`, [`parse_shell_cmds`] format — outlined so exec'd
/// child processes also tier up on their Workers), and optional memfs files (`files`,
/// [`blob_entries`] format), and publishes the shared [`temen_posix::Posix`] personality +
/// `RunConfig` for [`temen_x2_open`] (Invariant #15). Read stdout/stderr back via
/// [`temen_par_stdout_len`] / [`temen_par_stderr_len`]. Returns `1`, or `0` on decode/import error.
#[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn temen_par_powerbox_posix(
    guest_ptr: *const u8,
    guest_len: usize,
    argv_ptr: *const u8,
    argv_len: usize,
    stdin_ptr: *const u8,
    stdin_len: usize,
    bins_ptr: *const u8,
    bins_len: usize,
    files_ptr: *const u8,
    files_len: usize,
) -> i32 {
    let slice = |p: *const u8, n: usize| -> &[u8] {
        if p.is_null() || n == 0 {
            &[]
        } else {
            // SAFETY: the host guarantees `[p, n)` is a live allocation it just filled.
            unsafe { core::slice::from_raw_parts(p, n) }
        }
    };
    let bytes = slice(guest_ptr, guest_len);
    let Ok(prog) = cached_program(bytes) else {
        return 0;
    };
    let Some(eng) = prog.engine() else {
        return 0;
    };
    let argv_raw = slice(argv_ptr, argv_len);
    let mut argv: Vec<&[u8]> = argv_raw
        .split(|&b| b == 0)
        .filter(|s| !s.is_empty())
        .collect();
    if argv.is_empty() {
        argv.push(b"prog");
    }
    let stdin = slice(stdin_ptr, stdin_len);
    let env_owned = run_env();
    let mut env_pairs: Vec<(&str, &str)> = env_owned
        .iter()
        .filter_map(|e| std::str::from_utf8(e).ok()?.split_once('='))
        .collect();
    if !env_pairs.iter().any(|(k, _)| *k == "PATH") {
        env_pairs.push(("PATH", "/bin"));
    }
    if !env_pairs.iter().any(|(k, _)| *k == "HOME") {
        env_pairs.push(("HOME", "/"));
    }
    let owned_cmds = parse_shell_cmds(slice(bins_ptr, bins_len));
    let mut compiled_cmds: Vec<(temen_runtime::Engine, String)> =
        Vec::with_capacity(owned_cmds.len());
    for (name, mut cm) in owned_cmds {
        // Outlining preserves exact interpreted semantics and lets exec'd commands tier up on x2.
        temen_wasm_jit::outline_cap_calls(&mut cm);
        if let Ok(ce) = temen_runtime::compile_bytecode(&cm) {
            compiled_cmds.push((ce, name));
        }
    }
    let commands: Vec<(temen_runtime::Engine, Vec<&str>)> = compiled_cmds
        .iter()
        .map(|(ce, name)| (ce.clone(), vec![name.as_str()]))
        .collect();
    let Some((cfg, posix)) = posix_runtime_build(
        &prog.module,
        &eng,
        &argv,
        &env_pairs,
        stdin,
        &commands,
        false,
        false,
    ) else {
        return 0;
    };
    for (path, data) in blob_entries(slice(files_ptr, files_len)) {
        posix.write_file_if_changed(path, data);
    }
    set_par_recipe(Some(ParRecipeKind::Posix(std::sync::Arc::new(
        ParPosixCfg {
            cfg: std::sync::Mutex::new(Some(cfg)),
            posix,
            nim: None,
        },
    ))));
    1
}

/// #2376 — Publish a **`temen-posix` shell** recipe for Executor 2 over `[guest_ptr, guest_len)`:
/// shares [`posix_shell_build`] with [`temen_run_shell`] (Invariant #15) so the shell's PATH
/// registry (`__stage` ring-filter runner, `primes`, `upper`, …) runs its §14 detached pipeline
/// stages and external commands concurrently across real Web Workers. Read stdout/stderr back via
/// [`temen_par_stdout_len`] / [`temen_par_stderr_len`]. Returns `1`, or `0` on decode error.
#[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
#[no_mangle]
pub extern "C" fn temen_par_powerbox_shell(
    guest_ptr: *const u8,
    guest_len: usize,
    stdin_ptr: *const u8,
    stdin_len: usize,
    cmds_ptr: *const u8,
    cmds_len: usize,
) -> i32 {
    let slice = |p: *const u8, n: usize| -> &[u8] {
        if p.is_null() || n == 0 {
            &[]
        } else {
            // SAFETY: the host guarantees `[p, n)` is a live allocation it just filled.
            unsafe { core::slice::from_raw_parts(p, n) }
        }
    };
    let bytes = slice(guest_ptr, guest_len);
    let Ok(prog) = cached_program(bytes) else {
        return 0;
    };
    let stdin = slice(stdin_ptr, stdin_len);
    let mut owned = parse_shell_cmds(slice(cmds_ptr, cmds_len));
    for (_, cm) in &mut owned {
        temen_wasm_jit::outline_cap_calls(cm);
    }
    let cmds: Vec<(&str, &temen_ir::Module)> = owned.iter().map(|(n, m)| (n.as_str(), m)).collect();
    let (cfg, posix) = posix_shell_build(&prog.module, stdin, &cmds);
    set_par_recipe(Some(ParRecipeKind::Posix(std::sync::Arc::new(
        ParPosixCfg {
            cfg: std::sync::Mutex::new(Some(cfg)),
            posix,
            nim: None,
        },
    ))));
    1
}

/// Clear the published run recipe — the next run is **plain** (compute-only, no powerbox). The
/// recipes are last-published-wins for back-to-back runs of *different* kinds; a plain run after a
/// powerbox run (the playground can run modes in any order) needs this explicit "none" publish, or
/// the stale recipe would seed the new root with args its entry doesn't take.
#[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
#[no_mangle]
pub extern "C" fn temen_par_powerbox_none() {
    set_par_recipe(None);
}

// ---- §22 runtime `Jit.compile` on the wasm tier --------------------------------------------------

/// Publish the runtime-`Jit.compile` powerbox: grants `Jit` (`PAR_JIT_TABLE_LOG2` dispatch-table
/// slots) at slot 0; the root is seeded `[jit]`. The guest builds an IR blob, `compile`s it, and
/// `invoke`s it. Codegen on by default (flip with [`temen_par_jit_set_codegen`] to run the
/// interpreter path for a differential). Call once (on the main thread) before the run; last-published
/// wins. Returns `1`, or `0` on a bad guest module.
#[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
#[no_mangle]
pub extern "C" fn temen_par_powerbox_jit_runtime(guest_ptr: *const u8, guest_len: usize) -> i32 {
    // SAFETY: the host guarantees `[guest_ptr, guest_len)` is a live allocation it just filled.
    let bytes = unsafe { core::slice::from_raw_parts(guest_ptr, guest_len) };
    if temen_encode::decode_module(bytes).is_err() {
        return 0;
    }
    set_par_recipe(Some(ParRecipeKind::JitRt {
        codegen: std::sync::atomic::AtomicBool::new(true),
    }));
    1
}

/// Pointer / length of the accumulated stdout in the run's shared I/O, on-ramp, warm, or POSIX
/// powerbox. Call `len` **first** — it snapshots the buffer under the powerbox lock into a stable
/// stash `ptr` then reads — after the run completes: mid-run output streams through `stream_chunk`
/// (#1414 S5a). `0` when no output-capturing recipe was published.
#[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
#[no_mangle]
pub extern "C" fn temen_par_stdout_len() -> usize {
    let Some(bytes) = par_recipe_stdout() else {
        return 0;
    };
    // SAFETY: the stash slot is only touched from the main thread (the JS host reads results after
    // the run), matching the `temen_run_pb` accessors' single-reader contract.
    unsafe { stash(&mut *core::ptr::addr_of_mut!(PAR_OUT), bytes) };
    unsafe { (*core::ptr::addr_of!(PAR_OUT)).1 }
}
#[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
#[no_mangle]
pub extern "C" fn temen_par_stdout_ptr() -> *const u8 {
    // SAFETY: as above — main-thread single-reader stash.
    unsafe { (*core::ptr::addr_of!(PAR_OUT)).0 }
}
/// The stashed 4d stdout snapshot (`temen_par_stdout_len` fills it; `_ptr` reads it).
#[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
static mut PAR_OUT: (*mut u8, usize) = (core::ptr::null_mut(), 0);

/// [`temen_par_stdout_len`]'s stderr twin — the shared powerbox's stderr, as [`onramp_exec`] returns it.
#[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
#[no_mangle]
pub extern "C" fn temen_par_stderr_len() -> usize {
    let Some(bytes) = par_recipe_stderr() else {
        return 0;
    };
    // SAFETY: as `temen_par_stdout_len` — main-thread single-reader stash.
    unsafe { stash(&mut *core::ptr::addr_of_mut!(PAR_ERR), bytes) };
    unsafe { (*core::ptr::addr_of!(PAR_ERR)).1 }
}
#[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
#[no_mangle]
pub extern "C" fn temen_par_stderr_ptr() -> *const u8 {
    // SAFETY: as above — main-thread single-reader stash.
    unsafe { (*core::ptr::addr_of!(PAR_ERR)).0 }
}
/// The stashed stderr snapshot (`temen_par_stderr_len` fills it; `_ptr` reads it).
#[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
static mut PAR_ERR: (*mut u8, usize) = (core::ptr::null_mut(), 0);

// ---- I22 diagnostics: capture a Rust panic's location+message ----------------------------------
// `panic = "abort"` lowers a Rust panic to a wasm `unreachable`, which reaches the JS host as a bare
// `[pageerror] unreachable` with no location — the exact signature of the Jul 12 nightly `real-browser`
// flake (ISSUES.md I22). A `unreachable` trap unwinds to the host but leaves the instance's memory
// intact, so a panic hook can stash the message here and worker.js reads it back AFTER the trap via
// the accessors below. No new wasm import needed (the threads build instantiates
// with only `env.memory`). Alloc-free in the hook (formats into a stack buffer); the one heap alloc is
// the `Box`ed closure at install, once.
const PAR_PANIC_CAP: usize = 512;
static mut PAR_PANIC_BUF: [u8; PAR_PANIC_CAP] = [0; PAR_PANIC_CAP];
static PAR_PANIC_LEN: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
#[cfg(target_arch = "wasm32")]
static PAR_PANIC_ONCE: std::sync::Once = std::sync::Once::new();

/// Install the panic-capture hook once per shared-memory image. wasm-only: on native this is a no-op
/// so the default hook (backtraces, `#[should_panic]` test output) is untouched.
fn par_install_panic_capture() {
    #[cfg(target_arch = "wasm32")]
    PAR_PANIC_ONCE.call_once(|| {
        std::panic::set_hook(Box::new(|info| {
            use std::io::Write;
            let mut buf = [0u8; PAR_PANIC_CAP];
            let mut cur = std::io::Cursor::new(&mut buf[..]);
            let _ = write!(cur, "{info}"); // Display = "panicked at FILE:LINE:COL:\nMESSAGE"; truncates on overflow
            let n = cur.position() as usize;
            // SAFETY: fixed static buffer. A concurrent double-panic may interleave bytes, but we only
            // need one legible message; publish `len` last (Release) so a reader sees a written prefix.
            unsafe {
                core::ptr::copy_nonoverlapping(
                    buf.as_ptr(),
                    core::ptr::addr_of_mut!(PAR_PANIC_BUF) as *mut u8,
                    n,
                );
            }
            PAR_PANIC_LEN.store(n, std::sync::atomic::Ordering::Release);
        }));
    });
}

/// Pointer to the captured-panic buffer (read `temen_par_last_panic_len` bytes). Valid after any trap.
#[no_mangle]
pub extern "C" fn temen_par_last_panic_ptr() -> *const u8 {
    core::ptr::addr_of!(PAR_PANIC_BUF) as *const u8
}
/// Length of the last captured panic message (0 = none captured this image).
#[no_mangle]
pub extern "C" fn temen_par_last_panic_len() -> usize {
    PAR_PANIC_LEN.load(std::sync::atomic::Ordering::Acquire)
}

// ---- #1414 B6: the parallel driver across Workers --------------------------------------------------
// `temen_runtime::ParallelRun` runs a guest whole, in-Rust, from one call, given a way to start a
// thread and read a clock (`ParallelPlatform`). Here a thread is a Web Worker the page starts,
// running a boxed closure out of the one shared memory, and the clock is the page's. The page never
// blocks, so the run itself starts on a Worker too. A thread runs its own task's tier-ups on its
// Worker's instance of the run's tier-up module (#1414 B6-3).

// The imports the parallel driver's platform needs (`X2_PLATFORM`). (Plain `//`: rustdoc rejects
// `///` on an extern block.)
// - `x2_spawn(start, mem)`: ask the page to start a Worker that runs `temen_x2_thread(start)`. `mem`
//   is the foreign memory the thread's window lives in (a detached child's own, [`child_window`]),
//   or -1: the page hands it to the Worker, which registers it under the same id before it runs the
//   thread. 0 when the request is posted; nonzero when this agent cannot start Workers.
// - `x2_now_ms()`: milliseconds since the epoch, below a millisecond, on a clock every Worker reads
//   alike (`performance.timeOrigin + performance.now()`).
// - `x2_tierup(module, func, argv, argc, win, mapped, over, out, mem)`: run `f{func}(win, env,
//   ...argv)` of program `module`'s emit on this Worker's emitted tier, with `"mapped"` set, and write
//   its results at `out`. Returns how many, or `-(1 + code)` when it trapped with `code`. The emitted
//   code's fuel checks look at the end word at `over`, and once it is set the next one ends the call
//   ([`temen_runtime::EmittedCall::end`]). With `mem` -1 the program is the run's own
//   ([`temen_x2_wasm_ptr`]), over the engine's memory at `win`. Otherwise `mem` is a detached child's
//   memory, which the Worker registered, and the program a granted module ([`temen_x2_program_len`]):
//   the window starts past the child's header and the call's context is in it (#1414 ED-2).
// - `x2_invoke(code, wasm, wasm_len, types, nparams, nresults, argv, win, mapped, over, out)`: as
//   `x2_tierup`, for the entry `f0` of the §22 unit the guest invoked with code handle `code`, whose
//   emitted module is `[wasm, wasm + wasm_len)`. The unit's parameter and then result types are the
//   bytes at `types` ([`scalar_type_code`]): the argument and result slots carry them.
#[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
#[link(wasm_import_module = "temen_host")]
extern "C" {
    fn x2_spawn(start: *mut core::ffi::c_void, mem: i32, hand_off: i32) -> i32;
    fn x2_now_ms() -> f64;
    fn x2_tierup(
        module: u32,
        func: u32,
        argv: *const i64,
        argc: u32,
        win: u32,
        mapped: u64,
        over: u32,
        out: *mut i64,
        mem: i32,
        work: *mut u64,
    ) -> i32;
    fn x2_invoke(
        code: i32,
        wasm: *const u8,
        wasm_len: u32,
        types: *const u8,
        nparams: u32,
        nresults: u32,
        argv: *const i64,
        win: u32,
        mapped: u64,
        over: u32,
        out: *mut i64,
    ) -> i32;
}

/// The run's tier-up module, which each Worker instantiates when it first runs emitted code. Empty
/// when no function of the run tiers up.
#[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
static X2_WASM: std::sync::Mutex<Option<std::sync::Arc<[u8]>>> = std::sync::Mutex::new(None);

/// The granted modules the run's children tier up into (#1414 ED-2), by program index: what the
/// tier's module emitter emitted for them ([`module_emitter`]).
#[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
static X2_PROGRAMS: std::sync::Mutex<Option<Programs>> = std::sync::Mutex::new(None);

/// The leaf images the run runs whole (#1414 5c), by program index: what the tier's leaf emitter
/// emitted for them ([`leaf_emitter`]). The run's root is program 0, and an image a process execs
/// or spawns has its own. A program a child also runs as a granted module has its module emit in
/// [`X2_PROGRAMS`]: a leaf runs over the engine's memory, a child over its own.
#[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
static X2_LEAVES: std::sync::Mutex<Option<Programs>> = std::sync::Mutex::new(None);

/// Program `module`'s emit in `programs` ([`X2_PROGRAMS`] or [`X2_LEAVES`]), for the Worker to copy
/// ([`temen_x2_bytes_ptr`]): its length, `0` when the run emitted none for it.
#[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
fn x2_emit_len(programs: &std::sync::Mutex<Option<Programs>>, module: u32) -> usize {
    let programs = programs.lock().unwrap_or_else(|e| e.into_inner()).clone();
    let wasm = programs.and_then(|p| {
        let p = p.lock().unwrap_or_else(|e| e.into_inner());
        p.get(&module).cloned().flatten().map(|e| e.wasm)
    });
    x2_keep(wasm)
}

/// Program `module`'s module emit ([`X2_PROGRAMS`]), for the Worker to copy
/// ([`temen_x2_bytes_ptr`]): its length, `0` when the run emitted none for it.
#[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
#[no_mangle]
pub extern "C" fn temen_x2_program_len(module: u32) -> usize {
    x2_emit_len(&X2_PROGRAMS, module)
}

/// #1414 5c: program `module`'s leaf image ([`X2_LEAVES`]), for the Worker to copy
/// ([`temen_x2_bytes_ptr`]): its length, `0` when the run runs none for it. A tier-up over the
/// engine's memory runs its program's leaf when there is one; otherwise its program is the run's
/// own, whose region emit it runs.
#[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
#[no_mangle]
pub extern "C" fn temen_x2_leaf_len(module: u32) -> usize {
    let is_leaf = X2_CALL.with(|c| {
        c.get().is_none_or(|p| {
            // SAFETY: `p` is the live `EmittedCall` installed by `x2_run` on this thread.
            unsafe { (*p).is_leaf }
        })
    });
    if !is_leaf {
        return 0;
    }
    x2_emit_len(&X2_LEAVES, module)
}

/// The run's tier-up module ([`X2_WASM`]): its bytes.
#[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
#[no_mangle]
pub extern "C" fn temen_x2_wasm_ptr() -> *const u8 {
    let wasm = X2_WASM.lock().unwrap_or_else(|e| e.into_inner());
    wasm.as_deref().map_or(core::ptr::null(), <[u8]>::as_ptr)
}

/// The run's tier-up module ([`X2_WASM`]): its length.
#[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
#[no_mangle]
pub extern "C" fn temen_x2_wasm_len() -> usize {
    let wasm = X2_WASM.lock().unwrap_or_else(|e| e.into_inner());
    wasm.as_deref().map_or(0, <[u8]>::len)
}

/// The run's program's signatures: its dispatch table's natural prefix, whose slots a Worker fills
/// with the tier-up module's `f{i}`, or a bounce shim for a function it does not take
/// ([`temen_x2_shim_len`]).
#[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
static X2_SIGS: std::sync::Mutex<Vec<(Vec<temen_ir::ValType>, Vec<temen_ir::ValType>)>> =
    std::sync::Mutex::new(Vec::new());

/// The `log2` size of the run's dispatch table: the `WebAssembly.Table` each Worker fills.
#[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
static X2_TABLE_LOG2: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// The emitted call running on this thread ([`x2_run`]), its lifetime erased while it runs.
#[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
type X2Call = *mut temen_runtime::EmittedCall<'static>;

#[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
thread_local! {
    /// The emitted call running on this thread: what its code's calls back into the engine reach.
    static X2_CALL: std::cell::Cell<Option<X2Call>> = const { std::cell::Cell::new(None) };
    /// The trap the last bounce ended in, which the emitted code unwinds over.
    static X2_BOUNCE_TRAP: std::cell::Cell<Option<temen_kernel::Trap>> =
        const { std::cell::Cell::new(None) };
    /// The bytes the last [`temen_x2_slot_wasm_len`] or [`temen_x2_shim_len`] fetched
    /// ([`temen_x2_bytes_ptr`]).
    static X2_BYTES: std::cell::RefCell<Option<std::sync::Arc<[u8]>>> =
        const { std::cell::RefCell::new(None) };
}

/// Run one call on this thread's emitted tier ([`temen_runtime::ParallelTier::run`]): a tier-up
/// through `x2_tierup`, or a §22 invoke through `x2_invoke`. The emitted code's calls back into the
/// engine (`temen_x2_*`) reach the call while it runs. A trap in a bounce is the call's, else the
/// emitted code's own.
#[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
fn x2_run(call: &mut temen_runtime::EmittedCall<'_>) -> Result<(), temen_kernel::Trap> {
    // Enough for any result list the i64-slot transport carries.
    let mut out = [0i64; temen_wasm_jit::XCALL_MAX_SLOTS];
    let (argv, argc) = (call.argv.as_ptr(), call.argv.len() as u32);
    let (win, mapped) = (call.win as usize as u32, call.mapped);
    let over = call.end.as_ptr() as usize as u32;
    let mem = call.memory.map_or(-1, |id| id as i32);
    let unit = match call.target {
        temen_runtime::EmittedTarget::Region { module, func } => Err((module, func)),
        // A Worker runs a unit over the engine's memory: executor 2's root, whose units these are,
        // has its window there (#1414 5d).
        temen_runtime::EmittedTarget::Unit { .. } if call.memory.is_some() => {
            return Err(temen_kernel::Trap::Malformed)
        }
        temen_runtime::EmittedTarget::Unit {
            code,
            wasm,
            params,
            results,
        } => {
            // The rules surface only a unit whose types the i64 slots carry.
            let types: Option<Vec<u8>> = params
                .iter()
                .chain(results)
                .map(|t| scalar_type_code(*t))
                .collect();
            let types = types.ok_or(temen_kernel::Trap::Malformed)?;
            Ok((
                code,
                std::sync::Arc::clone(wasm),
                types,
                params.len() as u32,
                results.len() as u32,
            ))
        }
    };
    let ptr: *mut temen_runtime::EmittedCall<'_> = call;
    // SAFETY: only the lifetime is erased, and the pointer is taken back below, before `call` is
    // used again.
    let ptr: X2Call = unsafe { std::mem::transmute(ptr) };
    let outer = X2_CALL.with(|c| c.replace(Some(ptr)));
    X2_BOUNCE_TRAP.with(|t| t.set(None));
    // #2474: the fuel the emitted code burns, which the Worker counts.
    let mut work = 0u64;
    // SAFETY: `argv`, `out`, `work`, the unit's bytes and types are live for the call; `win` and
    // `over` are this run's.
    let n = unsafe {
        match &unit {
            Err((module, func)) => x2_tierup(
                *module,
                *func,
                argv,
                argc,
                win,
                mapped,
                over,
                out.as_mut_ptr(),
                mem,
                &mut work,
            ),
            Ok((code, wasm, types, nparams, nresults)) => x2_invoke(
                *code,
                wasm.as_ptr(),
                wasm.len() as u32,
                types.as_ptr(),
                *nparams,
                *nresults,
                argv,
                win,
                mapped,
                over,
                out.as_mut_ptr(),
            ),
        }
    };
    X2_CALL.with(|c| c.set(outer));
    if n < 0 {
        let bounced = X2_BOUNCE_TRAP.with(|t| t.take());
        return Err(bounced.unwrap_or_else(|| emitted_kernel_trap(-(n + 1))));
    }
    call.results = out[..n as usize].to_vec();
    call.work = work;
    Ok(())
}

/// `f` on the emitted call running on this thread; `None` when there is none.
#[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
fn x2_call<R>(f: impl FnOnce(&mut temen_runtime::EmittedCall<'static>) -> R) -> Option<R> {
    let call = X2_CALL.with(|c| c.get())?;
    // SAFETY: set by `x2_run` for the call running on this thread, which outlives its callbacks.
    Some(f(unsafe { &mut *call }))
}

/// Keep `bytes` for the Worker to copy ([`temen_x2_bytes_ptr`]) and return their length (`0` for
/// none).
#[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
fn x2_keep(bytes: Option<std::sync::Arc<[u8]>>) -> usize {
    X2_BYTES.with(|b| {
        let len = bytes.as_ref().map_or(0, |w| w.len());
        *b.borrow_mut() = bytes;
        len
    })
}

/// The emitted code's call back into the interpreter (`env.call_interp`): function `target`, with
/// its arguments at `args_ptr` (the call scratch, `XCALL_MAX_SLOTS` i64s) and its results written
/// back there, over the running call's task. `spill_len` is how many words the emitted frames beneath
/// it pushed to the thread's spill stack ([`temen_x2_spill_ptr`]). `0` on success; `1` when it
/// trapped.
#[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
#[no_mangle]
pub extern "C" fn temen_x2_call_interp(target: u32, args_ptr: *mut u8, spill_len: usize) -> i32 {
    // SAFETY: the emitted code passes its env cell's call scratch, `XCALL_MAX_SLOTS` i64s wide.
    let io = unsafe {
        core::slice::from_raw_parts_mut(args_ptr as *mut i64, temen_wasm_jit::XCALL_MAX_SLOTS)
    };
    match x2_call(|c| c.bounce(target, io, spill_len)) {
        Some(Ok(_)) => 0,
        Some(Err(t)) => {
            X2_BOUNCE_TRAP.with(|c| c.set(Some(t)));
            1
        }
        None => 1,
    }
}

/// #2688 — parameter and result slot counts for Executor 2 bounce `target`, packed as
/// `(in_slots << 16) | out_slots` so `windowTier` copies only the live scratch prefix instead of
/// all `XCALL_MAX_SLOTS * 8` bytes both ways. Falls back to `XCALL_MAX_SLOTS` when unknown.
#[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
#[no_mangle]
pub extern "C" fn temen_x2_bounce_slots(target: u32) -> u32 {
    pack_bounce_slots(x2_call(|c| c.bounce_slots(target)).flatten())
}

/// #2275 — where a memory fault in the running call's emitted code faulted: the address its guard
/// left in the env cell at [`temen_wasmjit_fault_off`], window-relative (`-1` there means none). The
/// Worker hands it over before the call returns its trap, and the task's window records it
/// ([`temen_runtime::EmittedCall::fault`]), so the run reports it as it reports an interpreted fault.
#[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
#[no_mangle]
pub extern "C" fn temen_x2_deliver_fault_addr(addr: i64) {
    x2_call(|c| c.fault = u64::try_from(addr).ok());
}

/// #1773 — read the active vCPU's `vcpu.tls` word for the running Executor 2 emitted call.
#[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
#[no_mangle]
pub extern "C" fn temen_x2_tls() -> i64 {
    x2_call(|c| c.tls).unwrap_or(0)
}

/// #1773 — write back the active vCPU's `vcpu.tls` word from the env cell (`temen_wasmjit_tls_off`).
#[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
#[no_mangle]
pub extern "C" fn temen_x2_set_tls(val: i64) {
    x2_call(|c| c.tls = val);
}

/// #2443 — execution context slot within a detached child's foreign window header (`0` for root,
/// `1..DETACHED_CONTEXTS` for concurrent emitted child threads).
#[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
#[no_mangle]
pub extern "C" fn temen_x2_context_slot() -> u32 {
    x2_call(|c| c.context_slot).unwrap_or(0)
}

/// The `log2` size of the run's dispatch table ([`X2_TABLE_LOG2`]).
#[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
#[no_mangle]
pub extern "C" fn temen_x2_table_log2() -> u32 {
    X2_TABLE_LOG2.load(std::sync::atomic::Ordering::Relaxed) as u32
}

/// How many functions the run's program has: its dispatch table's natural prefix ([`X2_SIGS`]).
#[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
#[no_mangle]
pub extern "C" fn temen_x2_nfuncs() -> usize {
    X2_SIGS.lock().unwrap_or_else(|e| e.into_inner()).len()
}

/// The generation of the running call's dispatch table ([`temen_runtime::EmittedCall::table_gen`]):
/// a Worker rebuilds its table only when this moved.
#[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
#[no_mangle]
pub extern "C" fn temen_x2_table_gen() -> u32 {
    x2_call(|c| c.table_gen()).unwrap_or(0)
}

/// The `(domain, unit)` installed or `ref.func`-reserved at `slot` of the running call's dispatch
/// table, packed `domain << 32 | unit` (`-1` for none): the key a Worker caches the slot's emitted
/// unit by.
#[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
#[no_mangle]
pub extern "C" fn temen_x2_slot_unit(slot: u32) -> i64 {
    x2_call(|c| c.slot_unit(slot))
        .flatten()
        .map_or(-1, |(d, u)| ((d as i64) << 32) | u as i64)
}

/// Function index (`f{i}`) within the §22 unit occupying `slot` (`0` for entry or none; `#2326`).
#[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
#[no_mangle]
pub extern "C" fn temen_x2_slot_func(slot: u32) -> u32 {
    x2_call(|c| c.slot_unit_func(slot))
        .flatten()
        .map_or(0, |(_, _, fi)| fi)
}

/// The emitted wasm of the unit installed at `slot` of the running call's dispatch table: its
/// length (`0` for an empty slot or a unit that stays on the interpreter), the bytes at
/// [`temen_x2_bytes_ptr`].
#[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
#[no_mangle]
pub extern "C" fn temen_x2_slot_wasm_len(slot: u32) -> usize {
    x2_keep(x2_call(|c| c.slot_unit(slot).and_then(|u| c.unit_wasm(u))).flatten())
}

/// The bounce shim for `slot` of the running call's dispatch table: a one-function module (export
/// `"t"`, [`temen_wasm_jit::emit_slot_trampoline`]) with the slot's function's signature, which
/// bounces to `env.call_interp(slot, …)`. Its length (`0` for an empty slot or a signature the
/// slots cannot carry), the bytes at [`temen_x2_bytes_ptr`].
#[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
#[no_mangle]
pub extern "C" fn temen_x2_shim_len(slot: u32) -> usize {
    let natural = X2_SIGS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get(slot as usize)
        .cloned();
    let sig = natural.or_else(|| {
        x2_call(|c| {
            c.slot_unit_func(slot)
                .and_then(|(d, u, fi)| c.unit_func_sig((d, u), fi))
        })
        .flatten()
        .map(|(p, r)| (p.into_vec(), r.into_vec()))
    });
    let shim = sig.and_then(|(params, results)| {
        temen_wasm_jit::emit_slot_trampoline(&params, &results, slot, true).ok()
    });
    x2_keep(shim.map(Into::into))
}

/// The bytes the last [`temen_x2_slot_wasm_len`] or [`temen_x2_shim_len`] fetched.
#[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
#[no_mangle]
pub extern "C" fn temen_x2_bytes_ptr() -> *const u8 {
    X2_BYTES.with(|b| {
        b.borrow()
            .as_ref()
            .map_or(core::ptr::null(), |w| w.as_ptr())
    })
}

/// The running call's window's committed extent now ([`temen_runtime::EmittedCall::mapped_now`]):
/// what a Worker gives its instances' `"mapped"` after a bounce.
#[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
#[no_mangle]
pub extern "C" fn temen_x2_mapped_now() -> u64 {
    x2_call(|c| c.mapped_now()).unwrap_or(0)
}

/// Whether the running call is page-checked ([`temen_runtime::EmittedCall::pagestate`]): 1 or 0.
#[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
#[no_mangle]
pub extern "C" fn temen_x2_paged() -> i32 {
    x2_call(|c| c.pagestate().is_some() as i32).unwrap_or(0)
}

/// The base of the running thread's spill stack ([`temen_runtime::EmittedCall::spill`]), which lives
/// as long as the thread: null when its tier does not spill.
#[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
#[no_mangle]
pub extern "C" fn temen_x2_spill_ptr() -> *mut u64 {
    x2_call(|c| c.spill().map(|(base, _)| base))
        .flatten()
        .unwrap_or(core::ptr::null_mut())
}

/// The size of the running thread's spill stack in bytes ([`temen_runtime::EmittedCall::spill`]):
/// `0` when its tier does not spill.
#[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
#[no_mangle]
pub extern "C" fn temen_x2_spill_bytes() -> usize {
    x2_call(|c| c.spill().map_or(0, |(_, words)| words * 8)).unwrap_or(0)
}

/// The running call's page-state table ([`temen_runtime::EmittedCall::pagestate`]): what a Worker
/// gives its instances' `"pagestate"` at the call and after each bounce. Null when the call is not
/// page-checked.
#[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
#[no_mangle]
pub extern "C" fn temen_x2_pagestate_ptr() -> *const u8 {
    x2_call(|c| c.pagestate().map(|(base, _)| base))
        .flatten()
        .unwrap_or(core::ptr::null())
}

/// The length of the running call's page-state table ([`temen_x2_pagestate_ptr`]), which a Worker
/// copies into a detached child's header (#1414 ED-2): `0` when the call is not page-checked.
#[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
#[no_mangle]
pub extern "C" fn temen_x2_pagestate_len() -> usize {
    x2_call(|c| c.pagestate().map_or(0, |(_, len)| len)).unwrap_or(0)
}

/// The parallel driver's [`temen_runtime::ParallelPlatform`] in a browser: each thread a Worker,
/// and the page's clock.
#[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
const X2_PLATFORM: temen_runtime::ParallelPlatform = temen_runtime::ParallelPlatform {
    spawn: |f, window| {
        let start = Box::into_raw(Box::new(f));
        let (mem, hand_off) = window.map_or((-1, 0), |w| (w.id as i32, i32::from(w.hand_off)));
        // SAFETY: on success the page hands `start` to exactly one Worker, which takes it back.
        if unsafe { x2_spawn(start.cast(), mem, hand_off) } == 0 {
            return Ok(());
        }
        // SAFETY: no Worker will run it, so it is still ours.
        drop(unsafe { Box::from_raw(start) });
        Err(())
    },
    // SAFETY: a pure import.
    now_ns: || (unsafe { x2_now_ms() } * 1e6) as u64,
};

/// A browser run's `mem` grant when its embedder sets none (#1414 D5): 512 MiB. A window's memory is
/// made to hold it ([`root_window`], [`child_window`]), and V8 reserves a shared memory's maximum as
/// address space, which a page has a few GiB of.
pub const DEFAULT_MEM_GRANT: u64 = 512 << 20;
static MEM_GRANT: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(DEFAULT_MEM_GRANT);

/// Set the `mem` grant of the runs opened after this (#1414 D5): `bytes`, or with 0 the default
/// ([`DEFAULT_MEM_GRANT`]). It bounds what a run's guest maps, its windows and its children's
/// included, and each window's memory is made to hold it.
#[no_mangle]
pub extern "C" fn temen_set_mem_grant(bytes: u64) {
    let bytes = if bytes == 0 { DEFAULT_MEM_GRANT } else { bytes };
    MEM_GRANT.store(bytes, std::sync::atomic::Ordering::Relaxed);
}

/// The `mem` grant of a run opened now ([`temen_set_mem_grant`]).
fn mem_grant() -> u64 {
    MEM_GRANT.load(std::sync::atomic::Ordering::Relaxed)
}

/// A browser run's base [`temen_runtime::RunConfig`]: cooperative mode, the embedder's `mem` grant
/// ([`temen_set_mem_grant`]), and on the threads build each detached child's window in a
/// `WebAssembly.Memory` of its own ([`child_window`], `#1414 5d`). Every browser run starts from
/// one, so none can leave its children's windows in the engine's memory, or run past its grant, by
/// omission.
pub(crate) fn run_config(fuel: u64) -> temen_runtime::RunConfig {
    temen_runtime::RunConfig {
        limits: temen_kernel::Limits {
            fuel,
            mem: mem_grant(),
            ..temen_kernel::Limits::default()
        },
        mode: temen_runtime::RunMode::Cooperative,
        #[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
        child_window: Some(std::sync::Arc::new(child_window)),
        #[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
        child_window_contexts: DETACHED_CONTEXTS,
        ..temen_runtime::RunConfig::default()
    }
}

/// A detached child's window in a browser, on either executor (#1414 B6-3c, 5d, #2443): a
/// `WebAssembly.Memory` of its own ([`WindowHeader`] with [`DETACHED_CONTEXTS`] contexts so a
/// child's spawned threads can run emitted alongside its root, then the window, growable to the
/// run's grant), minted in the spawner's agent. On the parallel driver it is handed to each Worker
/// that runs one of the child's threads ([`x2_spawn`]'s `mem`). `None` when the agent cannot make
/// one: a page holds so many memories, and an agent that adopted no engine instance makes none.
#[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
fn child_window(size_log2: u8) -> Option<std::sync::Arc<temen_mem::Region>> {
    let size = 1u64 << size_log2;
    let maximum = mem_grant().max(size);
    let header = WindowHeader::with_contexts(maximum, DETACHED_CONTEXTS, false);
    foreign_mem::mint(&header, size, maximum).map(std::sync::Arc::new)
}

/// A pump root's window (#1414 5d), `initial` bytes to start with: on the threads build a
/// `WebAssembly.Memory` of its own ([`WindowHeader`], with a spill stack for a collecting guest's
/// emitted frames, then the window, growable to the run's grant), so the run's growth never grows
/// the engine's memory, and its memory goes back once the run ends. `None` when the agent cannot
/// make one, or the window cannot fit one: the open fails cleanly. The plain build has no memories
/// of its own, so its root's window grows in the engine's memory, as everywhere natively.
pub(crate) fn root_window(initial: u64) -> Option<std::sync::Arc<temen_mem::Region>> {
    #[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
    {
        let maximum = mem_grant().max(initial);
        let header = WindowHeader::new(maximum, true);
        foreign_mem::mint(&header, initial, maximum).map(std::sync::Arc::new)
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "atomics")))]
    {
        temen_mem::Region::growable(initial, temen_mem::host_page_size()).map(std::sync::Arc::new)
    }
}

/// Run the parallel-driver thread the page started this Worker for: `start` is what `x2_spawn`
/// passed it. The Worker is the thread's alone, and closes once the thread returns.
#[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
#[no_mangle]
pub extern "C" fn temen_x2_thread(start: *mut temen_runtime::ThreadStart) {
    // I22: a panic on this thread names its FILE:LINE.
    par_install_panic_capture();
    // SAFETY: `start` came from `X2_PLATFORM.spawn`, and the page handed it to this Worker alone.
    let f = unsafe { Box::from_raw(start) };
    f()
}

/// Open the guest at `[guest_ptr, guest_len)` on the parallel driver from this Worker, for it to pump
/// ([`temen_x2_run`]), each of the run's threads on a Worker of its own. It runs under the published
/// recipe's powerbox: the shared I/O or on-ramp host ([`temen_par_powerbox_io`],
/// [`temen_par_powerbox_onramp`]), the §14 root's ([`temen_par_powerbox_inst`]), the §22 host with
/// its compiled unit ([`temen_par_powerbox`], [`temen_par_powerbox_jit_codegen`]) or the one that
/// compiles the guest's own units ([`temen_par_powerbox_jit_runtime`]), or none
/// ([`temen_par_powerbox_none`]). `[seed_ptr, seed_len)` is written into the window from offset 0
/// (skipping the null guard) before execution: the unit blobs a runtime-compile guest reads.
///
/// With `tierup` set, a module-0 task's calls to the functions the coop driver's region emit takes
/// ([`coop_emit_for`], when [`temen_coop_set_hotness`] says) run on it, each on its thread's
/// Worker, and the run is of the module that emit outlined. A root the leaf emitter takes
/// ([`leaf_emitter`]) runs whole from its entry instead, as the pump's root leaf does (#1414 5c).
/// With §22 codegen on ([`temen_par_jit_set_codegen`]), a guest's `Jit.invoke` of a unit with
/// emitted wasm runs it there too, its `call.dyn`s reaching the run's dispatch table through each
/// Worker's mirror of it. The emitted code addresses the root's window as one span, so then the
/// window is a flat one of the declared size or `win_size`, whichever is larger, rounded up to a
/// power of two, and it cannot grow past that; otherwise it is the driver's own, which grows on
/// demand.
///
/// Returns `0` once the run is open. Otherwise the run's report is published, as at a run's end
/// ([`temen_x2_run`]), and the status returned.
#[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
#[no_mangle]
pub extern "C" fn temen_x2_open(
    guest_ptr: *const u8,
    guest_len: usize,
    win_size: usize,
    tierup: i32,
    seed_ptr: *const u8,
    seed_len: usize,
) -> i32 {
    use std::sync::atomic::Ordering;
    par_install_panic_capture();
    // SAFETY: only this Worker reaches the run, and the run before it is over.
    unsafe { *core::ptr::addr_of_mut!(X2_RUN) = None };
    set_last_notes(Vec::new());
    let recipe = take_or_clone_par_recipe();
    let is_posix = matches!(
        recipe.as_deref().map(|r| &r.kind),
        Some(ParRecipeKind::Posix(_))
    );
    let (prog_opt, entry_fn, warm_min_log2, nim_driver) = match recipe.as_deref().map(|r| &r.kind) {
        Some(ParRecipeKind::Warm(w)) => {
            let declared = w.prog.module.memory.map_or(0, |mc| 1u64 << mc.size_log2);
            let mapped = w
                .warm_prots
                .iter()
                .filter(|&&(_, kind)| kind == 0 || kind == 1)
                .map(|&(off, _)| off.saturating_add(temen_mem::host_page_size()))
                .max()
                .unwrap_or(0);
            let min_bytes = (w.warm_bytes.len() as u64).max(mapped).max(declared);
            let min_log2 = min_bytes.max(1).next_power_of_two().trailing_zeros() as u8;
            (
                Some(std::sync::Arc::clone(&w.prog)),
                w.eval_fn,
                min_log2,
                None,
            )
        }
        Some(ParRecipeKind::Posix(p)) if p.nim.is_some() => {
            let (driver, _) = p.nim.as_ref().unwrap();
            (None, 0, 0, Some(driver.clone()))
        }
        _ => {
            // SAFETY: the host guarantees `[guest_ptr, guest_len)` is a live allocation it just filled.
            let bytes = unsafe { host_slice(guest_ptr, guest_len) };
            let prog = match cached_program(bytes) {
                Ok(p) => p,
                Err(status) => return PbOutcome::refused(status).report(),
            };
            (Some(prog), 0, 0, None)
        }
    };
    let declared_mem = nim_driver
        .as_ref()
        .and_then(|d| d.module().memory)
        .or_else(|| prog_opt.as_ref().and_then(|p| p.module.memory));
    // Emitted code addresses the window as one flat span masked to `1 << win_log2`, so a run with an
    // emitted tier gets a flat window of at least that size: the declared size, warm snapshot extent,
    // or `win_size`, whichever is largest, rounded up to a power of two.
    let win_log2 = declared_mem
        .map_or(0, |mc| mc.size_log2)
        .max(warm_min_log2)
        .max(win_size.next_power_of_two().trailing_zeros() as u8);
    // #2589: With `tierup`, outline cap calls once (`prog.outlined()`) so leaf and region tiers
    // share the same function numbering, but defer region wasm emission to `TierUpConfig::root_fallback`
    // so a root accepted as a whole leaf never pays for a region emit it will not use.
    // POSIX roots (nimony, bash, shell) skip `root_fallback` (matching `nim_open`): leaf-eligible
    // roots like nimony run whole as a leaf, while non-leaf roots interpret and tier up their children.
    let can_emit_root = !is_posix
        && tierup != 0
        && prog_opt
            .as_ref()
            .is_some_and(|p| p.module.memory.is_some() && onramp_check(&p.module).is_ok());
    let (m, eng, digest) = if let Some(ref driver) = nim_driver {
        let Some(eng) = driver.engine() else {
            return PbOutcome::refused(STATUS_UNSUPPORTED).report();
        };
        (std::sync::Arc::clone(driver.module()), eng, driver.digest())
    } else {
        let prog = prog_opt.as_ref().expect("non-nim recipe has CachedProgram");
        let outline_for_tierup =
            can_emit_root || (is_posix && tierup != 0 && prog.module.memory.is_some());
        if outline_for_tierup {
            let m = prog.outlined();
            let Some(eng) = prog.outlined_engine() else {
                return PbOutcome::refused(STATUS_UNSUPPORTED).report();
            };
            (m, eng, prog.outlined_digest())
        } else {
            let Some(eng) = prog.engine() else {
                return PbOutcome::refused(STATUS_UNSUPPORTED).report();
            };
            (std::sync::Arc::clone(&prog.module), eng, prog.digest)
        }
    };
    // A §22 recipe whose units run on emitted wasm: codegen asked for, and a unit to run.
    let mut codegen = false;
    let mut io: Option<std::sync::Arc<ParIoCfg>> = None;
    let mut nim_done: Option<(temen_posix::Posix, u32)> = None;
    let (mut cfg, args) = match recipe.as_deref().map(|r| &r.kind) {
        Some(ParRecipeKind::Io(io_cfg)) => {
            io = Some(std::sync::Arc::clone(io_cfg));
            let cfg = io_cfg
                .cfg
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .take()
                .unwrap_or_else(|| run_config(DEFAULT_FUEL));
            let args = match io_cfg.out {
                Some(out) => vec![i64::from(out)],
                // An import-free on-ramp module (e.g. `gradient`) may take a data-stack param;
                // zero-seed missing entry params per `onramp_check` (matches `onramp_run`).
                None => vec![0i64; m.funcs.first().map_or(0, |f| f.params.len())],
            };
            (cfg, args)
        }
        Some(ParRecipeKind::Warm(warm_cfg)) => {
            io = Some(std::sync::Arc::clone(&warm_cfg.io));
            let mut cfg = warm_cfg
                .io
                .cfg
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .take()
                .unwrap_or_else(|| run_config(DEFAULT_FUEL));
            // #2317: Fresh-per-Run isolation on Executor 2 — restore the warm snapshot bytes and
            // page-state map into a dedicated flat window for this Run (never mutating WARM_SESSION).
            let page = temen_mem::host_page_size();
            let Some(flat) = temen_mem::Region::owned_zeroed(1u64 << win_log2, page) else {
                return PbOutcome::refused(STATUS_UNSUPPORTED).report();
            };
            flat.write_from(0, &warm_cfg.warm_bytes);
            warm_restore_run_config(
                &mut cfg,
                std::sync::Arc::new(flat),
                warm_cfg.warm_prots.clone(),
            );
            (cfg, vec![warm_cfg.entry_sp as i64])
        }
        Some(ParRecipeKind::Posix(posix_cfg)) => {
            if let Some((_, token)) = posix_cfg.nim {
                nim_done = Some((posix_cfg.posix.clone(), token));
            }
            let cfg = posix_cfg
                .cfg
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .take()
                .unwrap_or_else(|| run_config(DEFAULT_FUEL));
            (cfg, Vec::new())
        }
        Some(ParRecipeKind::Inst(inst_cfg)) => par_inst_powerbox(inst_cfg, &m, tierup != 0),
        Some(ParRecipeKind::JitRt { codegen: cg }) => {
            codegen = cg.load(Ordering::Acquire);
            let mut cfg = run_config(DEFAULT_FUEL);
            cfg.initial_grants = vec![temen_runtime::InitialGrant {
                name: "jit".to_string(),
                kind: temen_runtime::GrantKind::Jit(temen_runtime::JitGrantConfig::new(
                    PAR_JIT_TABLE_LOG2,
                )),
            }];
            if seed_len > 0 {
                // SAFETY: the host guarantees `[seed_ptr, seed_len)` is a live allocation it just filled.
                cfg.init_mem = Some(unsafe { host_slice(seed_ptr, seed_len) }.to_vec());
            }
            let jit = temen_ir::handles::pack(0, 1);
            (cfg, vec![i64::from(jit)])
        }
        Some(ParRecipeKind::Pb(pb)) => {
            codegen = pb.codegen.load(Ordering::Acquire);
            let mut cfg = run_config(DEFAULT_FUEL);
            cfg.initial_grants = vec![
                temen_runtime::InitialGrant {
                    name: "jit".to_string(),
                    kind: temen_runtime::GrantKind::Jit(temen_runtime::JitGrantConfig::new(
                        PAR_JIT_TABLE_LOG2,
                    )),
                },
                temen_runtime::InitialGrant {
                    name: "code".to_string(),
                    kind: temen_runtime::GrantKind::JitCode {
                        jit_name: "jit".to_string(),
                        blob: pb.service.clone(),
                        symtab: None,
                    },
                },
            ];
            let jit = temen_ir::handles::pack(0, 1);
            let code = temen_ir::handles::pack(1, 1);
            (cfg, vec![i64::from(jit), i64::from(code)])
        }
        None => (run_config(DEFAULT_FUEL), Vec::new()),
    };
    cfg.module_digest = Some(digest);
    if cfg.reserved_size_log2.is_none() {
        cfg.reserved_size_log2 = Some(temen_ir::default_reserved_log2());
    }
    // Whatever the recipe, the page can stop the run or wake the Worker that pumps it
    // ([`temen_x2_stop`], [`temen_x2_wake`]).
    cfg.run_door = Some(std::sync::Arc::clone(x2_door()));
    cfg.parallel_platform = Some(X2_PLATFORM);
    // #2251: a guest's `self.parallelism` answers the page's core count: each of the run's threads
    // gets a Worker of its own.
    if let n @ 1.. = PAR_WORKERS.load(Ordering::Acquire) {
        cfg.workers = Some(n);
    }
    // §22 units run emitted when codegen asks and the run's table can fill every slot their
    // `call.dyn`s may reach, as on the coop driver.
    let shimmable = all_shimmable(&m);
    let codegen = codegen && shimmable;
    // With `tierup`, a detached child tiers up through its granted module's emit, over its own
    // memory, whether or not the run's own program has regions (#1414 ED-2).
    if tierup != 0 || codegen {
        if cfg.external_region.is_none() {
            if is_posix {
                // #2376: POSIX roots (nimony, bash, shell) grow via `vm_map` past their declared
                // memory size; mint a growable foreign `WebAssembly.Memory` (with `DETACHED_CONTEXTS`
                // contexts) instead of a fixed-size buffer in engine memory.
                let Some(win) = child_window(win_log2) else {
                    if let Some((posix, token)) = nim_done.take() {
                        let _ = nimony::finish(nimony::NimSession::new(posix, token));
                    }
                    return PbOutcome::refused(STATUS_UNSUPPORTED).report();
                };
                cfg.external_region = Some(win);
            } else {
                let page = temen_mem::host_page_size();
                let Some(flat) = temen_mem::Region::owned_zeroed(1u64 << win_log2, page) else {
                    return PbOutcome::refused(STATUS_UNSUPPORTED).report();
                };
                cfg.external_region = Some(std::sync::Arc::new(flat));
            }
        }
        let table_log2 = if can_emit_root && shimmable {
            let t = tierup_table_log2(m.funcs.len());
            if t <= temen_ir::MAX_TABLE_LOG2 {
                t
            } else {
                0
            }
        } else {
            0
        };
        let grant_table_log2 = cfg
            .initial_grants
            .iter()
            .filter_map(|g| match &g.kind {
                temen_runtime::GrantKind::Jit(jc) => Some(jc.table_log2),
                _ => None,
            })
            .max()
            .unwrap_or(0);
        // A B2 emit masks `call.dyn` by its table's size, so the run's dispatch table is that size.
        let effective_table_log2 = table_log2.max(grant_table_log2).max(cfg.jit_table_log2);
        cfg.jit_table_log2 = effective_table_log2;
        // The units emit as the coop driver's do, over this run's window and table, or none does
        // and every invoke interprets.
        if codegen {
            cfg.jit_wasm_emitter = Some(runtime_unit_emitter(true, win_log2, effective_table_log2));
        } else {
            cfg.jit_wasm_emitter = None;
        }
        *X2_WASM.lock().unwrap_or_else(|e| e.into_inner()) = Some(std::sync::Arc::from([]));
        *X2_SIGS.lock().unwrap_or_else(|e| e.into_inner()) = m
            .funcs
            .iter()
            .map(|f| (f.params.clone(), f.results.clone()))
            .collect();
        X2_TABLE_LOG2.store(effective_table_log2, Ordering::Relaxed);
        let programs = (tierup != 0).then(Programs::default);
        let leaves = (tierup != 0).then(Programs::default);
        *X2_PROGRAMS.lock().unwrap_or_else(|e| e.into_inner()) = programs.clone();
        *X2_LEAVES.lock().unwrap_or_else(|e| e.into_inner()) = leaves.clone();
        // #2589: Emit root regions lazily only if the leaf emitter declines the root.
        let root_fallback: Option<temen_runtime::ModuleEmitter> =
            if let (true, Some(prog)) = (can_emit_root, prog_opt.as_ref()) {
                let prog = std::sync::Arc::clone(prog);
                Some(
                    std::sync::Arc::new(move |_: &temen_runtime::ModuleOffer<'_>| {
                        let e = coop_emit_for_cached(&prog, true, win_log2, true).ok()?;
                        *X2_WASM.lock().unwrap_or_else(|e| e.into_inner()) =
                            Some(std::sync::Arc::clone(&e.wasm));
                        Some(e.program_emit())
                    }) as temen_runtime::ModuleEmitter,
                )
            } else {
                None
            };
        cfg.parallel_tier = Some(temen_runtime::ParallelTier {
            config: temen_runtime::TierUpConfig {
                root: temen_runtime::ProgramEmit::default(),
                root_fallback,
                // A leaf's thread holds its emitted frames while a call in them waits, so it may
                // take one that parks (#1414 5c).
                leaf: leaves.map(|p| leaf_emitter(p, true, true)),
                modules: programs.map(|p| module_emitter(p, true, true)),
            },
            // Region emits currently keep `spill = false`; reserve 0 spill words.
            spill_words: 0,
            run: std::sync::Arc::new(x2_run),
        });
    }
    let ret_ty = m
        .funcs
        .get(entry_fn as usize)
        .and_then(|f| f.results.first().copied());
    // The page hears of the run's events only when it has a part in it: answering a declared
    // host-answered call, or feeding stdin later. Otherwise the root runs on this Worker to the end:
    // another Worker would cost the run about 11 ms.
    let pump = io
        .as_deref()
        .is_some_and(|io| io.fed_later || !io.caps.is_empty());
    match temen_runtime::ParallelRun::new(eng, entry_fn, &args, cfg, pump) {
        Ok(run) => {
            // SAFETY: only this Worker reaches the run.
            unsafe {
                *core::ptr::addr_of_mut!(X2_RUN) = Some(X2Run {
                    run,
                    io,
                    nim_done,
                    ret_ty,
                })
            };
            0
        }
        Err(t) => {
            if let Some((posix, token)) = nim_done.take() {
                let _ = nimony::finish(nimony::NimSession::new(posix, token));
            }
            PbOutcome {
                trap: Some(t),
                ..PbOutcome::refused(STATUS_TRAP)
            }
            .report()
        }
    }
}

/// #1414 5b-2: the run on executor 2 its Worker pumps, from [`temen_x2_open`] to its end in
/// [`temen_x2_run`]: one at a time, reached only from the Worker that opened it.
#[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
struct X2Run {
    run: temen_runtime::ParallelRun,
    /// The I/O powerbox recipe (when this run is an I/O or on-ramp run).
    io: Option<std::sync::Arc<ParIoCfg>>,
    /// When this run is a nimony build (`temen_par_powerbox_nim`), its `Posix` + toolchain token
    /// saved back into `TOOLCHAIN.dir` when the run ends (`#2099`, `#2376`).
    nim_done: Option<(temen_posix::Posix, u32)>,
    /// Expected entry function return type (for `PbOutcome` conversion).
    ret_ty: Option<temen_ir::ValType>,
}

#[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
impl Drop for X2Run {
    fn drop(&mut self) {
        if let Some((posix, token)) = self.nim_done.take() {
            let _ = nimony::finish(nimony::NimSession::new(posix, token));
        }
    }
}

#[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
static mut X2_RUN: Option<X2Run> = None;

#[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
impl X2Run {
    /// Take what the page left since the last pump, in the order it left it: answers to the calls
    /// it was told of, each through its `DeclaredCapHub`, and input for the run's stdin.
    fn take_inbox(&mut self) {
        let words = X2_INBOX.take();
        let mut words = words.into_iter();
        while let Some(tag) = words.next() {
            match tag {
                X2_ANSWER => {
                    let (Some(id), Some(value)) = (words.next(), words.next()) else {
                        return;
                    };
                    if let Some(ref io) = self.io {
                        if let Some(ref hub) = io.hub {
                            hub.provide_cap(id, value as i64, Some(self.run.waits()));
                        }
                    }
                }
                X2_INPUT => {
                    let Some(len) = words.next() else { return };
                    let bytes: Vec<u8> = words
                        .by_ref()
                        .take((len as usize).div_ceil(8))
                        .flat_map(u64::to_le_bytes)
                        .take(len as usize)
                        .collect();
                    if let Some(ref io) = self.io {
                        io.pb.provide_stdin(&bytes, Some(self.run.waits()));
                    }
                }
                X2_INPUT_END => {
                    if let Some(ref io) = self.io {
                        io.pb.end_stdin(Some(self.run.waits()));
                    }
                }
                // Only this crate's exports put words here.
                _ => return,
            }
        }
    }
}

/// #1414 5b-2: pump the run [`temen_x2_open`] opened, on its Worker, to its next event. What the page
/// left for the run is taken first ([`temen_x2_answer`], [`temen_x2_feed`]), and again each time the
/// page wakes the Worker for more ([`temen_x2_wake`]). Returns one of the pump's event codes:
/// - [`COOP_RUN_CAP_PARK`]: a task called a declared host-answered cap. Read the request
///   ([`temen_coop_cap_len`]/[`temen_coop_cap_ptr`]): the page answers it ([`temen_x2_answer`])
///   while the Worker pumps on.
/// - [`COOP_RUN_IDLE`]: no task can run until the page acts, by answering or feeding. Wait for it
///   ([`temen_x2_wait`]), then pump again.
/// - [`COOP_RUN_DONE`] or [`COOP_RUN_TRAP`]: the run is over. Its report is published as every
///   browser run's is (#1414 S4-1): [`temen_status`], [`temen_run_value`], [`temen_exit_code`],
///   [`temen_trap_ptr`], and a memory fault's address (#2275), which the driver records from the
///   first fault of any of the run's threads, interpreted or emitted. Its output stays in the
///   powerbox for [`temen_par_stdout_len`] to read.
#[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
#[no_mangle]
pub extern "C" fn temen_x2_run() -> i32 {
    // SAFETY: only the Worker that opened the run reaches it.
    let Some(s) = (unsafe { (*core::ptr::addr_of_mut!(X2_RUN)).as_mut() }) else {
        PbOutcome::refused(STATUS_UNSUPPORTED).publish();
        return COOP_RUN_TRAP;
    };
    let ev = loop {
        s.take_inbox();
        match s.run.step() {
            // The page woke the Worker to take what it left.
            temen_runtime::ParallelStep::Paused => {}
            ev => break ev,
        }
    };
    let mut ran = match ev {
        temen_runtime::ParallelStep::CapPark { id } => {
            let words =
                s.io.as_deref()
                    .and_then(|io| {
                        io.hub
                            .as_ref()
                            .and_then(|hub| cap_park_words_runtime(&io.caps, hub, id))
                    })
                    .unwrap_or_default();
            // SAFETY: the read-back slot is this Worker's while it pumps the run.
            unsafe { *core::ptr::addr_of_mut!(CAP_REQUEST) = words };
            return COOP_RUN_CAP_PARK;
        }
        temen_runtime::ParallelStep::Idle => return COOP_RUN_IDLE,
        temen_runtime::ParallelStep::Done(out) => *out,
        temen_runtime::ParallelStep::Paused => unreachable!("handled in loop above"),
    };
    // SAFETY: as above; the run is over, so it goes (Drop saves `nim_done` back into `TOOLCHAIN`).
    let Some(mut x2) = (unsafe { (*core::ptr::addr_of_mut!(X2_RUN)).take() }) else {
        unreachable!("the run pumped above")
    };
    let io = x2.io.take();
    let ret_ty = x2.ret_ty;
    drop(x2);
    // #2527: publish the run's notes into the process-wide browser slot so the page reads them via
    // `temen_notes_len`/`temen_notes_ptr` after the run's end message, as it does for pump runs.
    set_last_notes(std::mem::take(&mut ran.notes));
    // The files the run ended with, read as the pump's are ([`temen_coop_fs_image`]).
    let fs = io
        .as_deref()
        .and_then(|io| io.vm_fs.as_ref().map(|h| h.image()))
        .unwrap_or_default();
    let framebuffer = io
        .as_deref()
        .and_then(|io| io.frame.lock().unwrap_or_else(|e| e.into_inner()).take());
    let exit_code = io.as_deref().and_then(|io| io.pb.exit_code());
    // SAFETY: the page reads the image back only after the run's end message, as it does the
    // report's slots.
    unsafe { stash(&mut *core::ptr::addr_of_mut!(FS_IMAGE), fs) };
    let mut out = PbOutcome::from_runtime_ret(ret_ty, ran, Vec::new(), Vec::new(), exit_code);
    out.framebuffer = framebuffer;
    match out.report() {
        STATUS_OK | STATUS_EXIT => COOP_RUN_DONE,
        _ => COOP_RUN_TRAP,
    }
}

/// #1414 5b-2: wait, on the run's Worker, for the run to change after [`COOP_RUN_IDLE`]: an answer
/// or input its page left and woke it for ([`temen_x2_wake`]), a call a task files, a stop, or its
/// end. Then pump again ([`temen_x2_run`]).
#[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
#[no_mangle]
pub extern "C" fn temen_x2_wait() {
    // SAFETY: only the Worker that opened the run reaches it.
    if let Some(s) = unsafe { (*core::ptr::addr_of!(X2_RUN)).as_ref() } {
        s.run.wait();
    }
}

/// The door every run on executor 2 takes ([`temen_x2_stop`], [`temen_x2_wake`]): one at a time
/// runs, so one serves.
#[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
fn x2_door() -> &'static std::sync::Arc<temen_runtime::RunDoor> {
    static DOOR: std::sync::OnceLock<std::sync::Arc<temen_runtime::RunDoor>> =
        std::sync::OnceLock::new();
    DOOR.get_or_init(Default::default)
}

/// #1414 S5a: stop the run on executor 2 (`ask` nonzero), or set up for the next run (`ask` zero:
/// the page calls it as it sets one up, while none is live). Setting up withdraws a stop and a wake,
/// and drops what the page left for an earlier run ([`temen_x2_answer`], [`temen_x2_feed`]), so the
/// page may feed the next run before its Worker opens it. Asking never blocks, so the page calls it
/// on its main thread: `1` once the run has been told, or holds none; `0` when its lock was busy, and
/// the page asks again. A stopped run ends as one whose fuel ran out, its threads leaving at their
/// next look, and its Workers close as after any run, so the engine stays usable.
#[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
#[no_mangle]
pub extern "C" fn temen_x2_stop(ask: i32) -> i32 {
    let door = x2_door();
    if ask == 0 {
        door.reset();
        X2_INBOX.clear();
        return 1;
    }
    i32::from(door.stop())
}

/// #1414 5b-2: wake the Worker that pumps the run on executor 2, to take what the page left for it
/// ([`temen_x2_answer`], [`temen_x2_feed`]). It never blocks, so the page calls it on its main
/// thread: `1` once the Worker has been rung, or no run is live; `0` when a lock was busy, and the
/// page asks again.
#[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
#[no_mangle]
pub extern "C" fn temen_x2_wake() -> i32 {
    i32::from(x2_door().wake())
}

/// What the page leaves for the run its Worker pumps (#1414 5b-2), in the order it left it: answers
/// to the host-answered calls it was told of, input for the run's stdin, and that input's end. The
/// page's main thread cannot wait on a lock, so it writes here with atomics alone, and the Worker
/// takes what it finds before each pump ([`temen_x2_run`]): a ring of words with one writer, the
/// page, and one reader, the Worker. A message is a tag and its words: [`X2_ANSWER`], the call's
/// id and its answer; [`X2_INPUT`], the byte count and the bytes, eight to a word; [`X2_INPUT_END`].
#[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
struct X2Inbox {
    words: [std::sync::atomic::AtomicU64; X2_INBOX_WORDS],
    /// How many words the page has put, and how many the Worker has taken, each counted on from
    /// the last. Only the page moves `put`, and only the Worker `took`, but for the page's
    /// [`clear`](Self::clear) while no run is live.
    put: std::sync::atomic::AtomicU32,
    took: std::sync::atomic::AtomicU32,
}

#[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
const X2_INBOX_WORDS: usize = 8192;
#[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
const X2_ANSWER: u64 = 1;
#[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
const X2_INPUT: u64 = 2;
#[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
const X2_INPUT_END: u64 = 3;

#[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
static X2_INBOX: X2Inbox = X2Inbox {
    words: [const { std::sync::atomic::AtomicU64::new(0) }; X2_INBOX_WORDS],
    put: std::sync::atomic::AtomicU32::new(0),
    took: std::sync::atomic::AtomicU32::new(0),
};

#[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
impl X2Inbox {
    /// The page's side: put a message of `len` words, word `i` being `word(i)`, if it fits whole.
    /// Whether it did. It takes no lock and allocates nothing: the page's main thread calls it.
    fn put(&self, len: usize, word: impl Fn(usize) -> u64) -> bool {
        use std::sync::atomic::Ordering;
        let put = self.put.load(Ordering::Relaxed);
        let free = X2_INBOX_WORDS - put.wrapping_sub(self.took.load(Ordering::Acquire)) as usize;
        if len > free {
            return false;
        }
        for i in 0..len {
            self.words[put.wrapping_add(i as u32) as usize % X2_INBOX_WORDS]
                .store(word(i), Ordering::Relaxed);
        }
        self.put
            .store(put.wrapping_add(len as u32), Ordering::Release);
        true
    }

    /// The Worker's side: take every word the page has put since the last take.
    fn take(&self) -> Vec<u64> {
        use std::sync::atomic::Ordering;
        let took = self.took.load(Ordering::Relaxed);
        let put = self.put.load(Ordering::Acquire);
        let words = (0..put.wrapping_sub(took))
            .map(|i| {
                self.words[took.wrapping_add(i) as usize % X2_INBOX_WORDS].load(Ordering::Relaxed)
            })
            .collect();
        self.took.store(put, Ordering::Release);
        words
    }

    /// Drop what the page left for an earlier run: the page's side, as it sets up the next run and
    /// none takes words.
    fn clear(&self) {
        use std::sync::atomic::Ordering;
        self.took
            .store(self.put.load(Ordering::Relaxed), Ordering::Release);
    }
}

/// #1414 5b-2: leave `value` as the answer to host-answered call `id` (a [`COOP_RUN_CAP_PARK`] the
/// page was told of), for the run's Worker to take once the page wakes it ([`temen_x2_wake`]). It
/// never blocks, so the page calls it on its main thread: `1` once left; `0` while what the page left
/// before fills the inbox, and the page wakes the Worker and asks again.
#[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
#[no_mangle]
pub extern "C" fn temen_x2_answer(id: u64, value: i64) -> i32 {
    let msg = [X2_ANSWER, id, value as u64];
    i32::from(X2_INBOX.put(msg.len(), |i| msg[i]))
}

/// The page's own bytes for input it feeds ([`temen_x2_feed`]): only its main thread writes them.
#[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
static mut X2_FEED: [u8; X2_FEED_BYTES] = [0; X2_FEED_BYTES];
#[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
const X2_FEED_BYTES: usize = 4096;

/// #1414 5b-2: where the page writes up to [`temen_x2_feed_cap`] bytes of input before it feeds them
/// ([`temen_x2_feed`]).
#[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
#[no_mangle]
pub extern "C" fn temen_x2_feed_ptr() -> *mut u8 {
    core::ptr::addr_of_mut!(X2_FEED).cast()
}

/// #1414 5b-2: how many bytes [`temen_x2_feed_ptr`] holds.
#[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
#[no_mangle]
pub extern "C" fn temen_x2_feed_cap() -> usize {
    X2_FEED_BYTES
}

/// #1414 5b-2: leave the first `len` bytes at [`temen_x2_feed_ptr`] as input to the run's stdin,
/// for its Worker to take once the page wakes it ([`temen_x2_wake`]). A read the input arrives for
/// goes on. It never blocks, so the page calls it on its main thread: `1` once left; `0` while what
/// the page left before fills the inbox, and the page wakes the Worker and asks again, or for a `len`
/// past [`temen_x2_feed_cap`].
#[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
#[no_mangle]
pub extern "C" fn temen_x2_feed(len: usize) -> i32 {
    // SAFETY: only the page's main thread reaches these bytes.
    let Some(bytes) = (unsafe { (*core::ptr::addr_of!(X2_FEED)).get(..len) }) else {
        return 0;
    };
    let word = |i: usize| match i {
        0 => X2_INPUT,
        1 => len as u64,
        _ => {
            let mut w = [0u8; 8];
            let c = &bytes[(i - 2) * 8..bytes.len().min((i - 1) * 8)];
            w[..c.len()].copy_from_slice(c);
            u64::from_le_bytes(w)
        }
    };
    i32::from(X2_INBOX.put(2 + len.div_ceil(8), word))
}

/// #1414 5b-2: end the run's stdin, after any input left before, for its Worker to take once the
/// page wakes it ([`temen_x2_wake`]): a read of empty stdin then sees its end. It never blocks: `1`
/// once left; `0` while what the page left before fills the inbox, and the page wakes the Worker and
/// asks again.
#[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
#[no_mangle]
pub extern "C" fn temen_x2_feed_end() -> i32 {
    i32::from(X2_INBOX.put(1, |_| X2_INPUT_END))
}

// ---- host powerbox: console + clock, marshalled through host-allocated memory ----------------
//
// Beyond compute-only: grant the guest a real capability set (stdin/stdout/stderr streams, a
// monotonic clock, and exit). The `Host` powerbox is already self-contained and **deterministic** —
// stream writes accumulate in `Host::stdout`/`stderr`, `read` draws from `Host::stdin`, and
// `Clock.now` is a strictly-increasing counter — so no wasm host *imports* are needed: I/O crosses
// the boundary the same way the module does, through `temen_alloc`ed memory. The host writes stdin to
// an allocation it passes in; the captured streams come back as cdylib-managed allocations the host
// reads (via the `*_ptr`/`*_len` exports) before the next call. The cdylib stays import-free.

/// The guest called `Exit.exit(code)` (a non-error trap); read the code via [`temen_exit_code`].
pub const STATUS_EXIT: i32 = 5;

/// A captured RGBA framebuffer a guest presented through the `display` capability: `width`×`height`
/// pixels, `rgba` exactly `width*height*4` bytes (R,G,B,A per pixel, row-major, top row first — the
/// `<canvas>` `ImageData` layout, so the browser blits it with a single `putImageData`). This is the
/// foundation of the graphical demos (the framebuffer output path Doom rides).
pub struct Frame {
    pub width: u32,
    pub height: u32,
    pub rgba: Vec<u8>,
}

/// Outcome of a [`powerbox_exec`] run: the status (a `STATUS_*` code), the `i64`-widened return value
/// (when `STATUS_OK`), the exit code (when `STATUS_EXIT`), the bytes the guest wrote to its stdout /
/// stderr streams, and the last framebuffer it presented via the `display` capability (`None` if it
/// presented none — the common case; only the graphical on-ramp guests use it).
pub struct PbOutcome {
    pub status: i32,
    pub value: i64,
    pub exit_code: i32,
    pub stdout: Vec<u8>,
    pub stderr: Vec<u8>,
    pub framebuffer: Option<Frame>,
    /// The trap the run ended in, when it ended in one (`STATUS_TRAP`; `None` for a clean finish or an
    /// `exit`). Carried so an embedder can tell a segfault from any other crash (#1714).
    pub trap: Option<temen_kernel::Trap>,
    /// For a `MemoryFault`, the window-relative faulting address (a NULL deref is `0`).
    pub fault_addr: Option<u64>,
}

impl PbOutcome {
    /// A run that never started (a decode, verify or setup failure): its `status` and nothing else.
    fn refused(status: i32) -> PbOutcome {
        PbOutcome {
            status,
            value: 0,
            exit_code: 0,
            stdout: Vec::new(),
            stderr: Vec::new(),
            framebuffer: None,
            trap: None,
            fault_addr: None,
        }
    }

    /// Convert a [`temen_runtime::RunOutput`] + captured streams/exit code into [`PbOutcome`]
    /// (shared across all `temen-runtime`-backed browser runners — Invariant 15).
    fn from_runtime(
        m: Option<&temen_ir::Module>,
        out: temen_runtime::RunOutput,
        stdout: Vec<u8>,
        stderr: Vec<u8>,
        exit_code: Option<i32>,
    ) -> PbOutcome {
        let ret_ty = m.and_then(|m| m.funcs.first().and_then(|f| f.results.first().copied()));
        Self::from_runtime_ret(ret_ty, out, stdout, stderr, exit_code)
    }

    /// Like [`from_runtime`](Self::from_runtime), with an explicit expected entry return type.
    fn from_runtime_ret(
        ret_ty: Option<temen_ir::ValType>,
        out: temen_runtime::RunOutput,
        stdout: Vec<u8>,
        stderr: Vec<u8>,
        exit_code: Option<i32>,
    ) -> PbOutcome {
        let mut res = PbOutcome {
            stdout,
            stderr,
            ..PbOutcome::refused(STATUS_OK)
        };
        match out.exit {
            temen_kernel::ContextExit::Returned(vals) => match (ret_ty, vals.first()) {
                (None, Some(&x)) => res.value = x,
                (None, None) => {}
                (Some(temen_ir::ValType::I64), Some(&x)) => res.value = x,
                (Some(temen_ir::ValType::I32), Some(&x)) => res.value = i64::from(x as i32),
                _ => res.status = STATUS_BAD_RESULT,
            },
            temen_kernel::ContextExit::Exited(code) => {
                res.status = STATUS_EXIT;
                res.exit_code = code;
            }
            temen_kernel::ContextExit::Trapped(temen_kernel::Trap::Exit(code)) => {
                res.status = STATUS_EXIT;
                res.exit_code = code;
            }
            temen_kernel::ContextExit::Trapped(temen_kernel::Trap::Killed)
                if exit_code.is_some() =>
            {
                res.status = STATUS_EXIT;
                res.exit_code = exit_code.unwrap_or(0);
            }
            temen_kernel::ContextExit::Trapped(t) => {
                res.status = STATUS_TRAP;
                if matches!(t, temen_kernel::Trap::MemoryFault) {
                    res.fault_addr = out.fault_addr;
                }
                res.trap = Some(match t {
                    temen_kernel::Trap::Killed => temen_kernel::Trap::OutOfFuel,
                    other => other,
                });
            }
        }
        res
    }

    /// [`publish`](Self::publish) the outcome, and return its status.
    fn report(self) -> i32 {
        let status = self.status;
        self.publish();
        status
    }

    /// Hand the report to the page (#1414 S4-1): `temen_status`, the stdout and stderr captures,
    /// `temen_exit_code`, `temen_run_value`, the trap's name, the fault address and the framebuffer.
    /// Every slot is written, so nothing an earlier run left is read as this run's. Returns the
    /// run's value.
    fn publish(self) -> i64 {
        let (fb, fb_w, fb_h) = self
            .framebuffer
            .map_or((Vec::new(), 0, 0), |f| (f.rgba, f.width, f.height));
        // SAFETY: single-threaded wasm; the slots are read back only through the export accessors.
        unsafe {
            LAST_STATUS = self.status;
            stash(&mut *core::ptr::addr_of_mut!(OUT), self.stdout);
            stash(&mut *core::ptr::addr_of_mut!(ERR), self.stderr);
            stash(&mut *core::ptr::addr_of_mut!(FB), fb);
            FB_W = fb_w;
            FB_H = fb_h;
            EXIT_CODE = self.exit_code;
            RUN_VALUE = self.value;
            LAST_TRAP = self.trap.map_or("", temen_kernel::Trap::name);
            FAULT_ADDR = self.fault_addr.map_or(-1, |a| a as i64);
        }
        self.value
    }
}

/// Extract `(STATUS_*, i64-widened value)` from a `temen_runtime::RunOutput` for entry func 0.
fn runtime_eval_i64(m: &temen_ir::Module, out: &temen_runtime::RunOutput) -> (i32, i64) {
    match &out.exit {
        temen_kernel::ContextExit::Returned(vals) => {
            match (
                m.funcs.first().and_then(|f| f.results.first()),
                vals.first(),
            ) {
                (Some(temen_ir::ValType::I64), Some(&x)) => (STATUS_OK, x),
                (Some(temen_ir::ValType::I32), Some(&x)) => (STATUS_OK, i64::from(x as i32)),
                _ => (STATUS_BAD_RESULT, 0),
            }
        }
        temen_kernel::ContextExit::Trapped(_) | temen_kernel::ContextExit::Exited(_) => {
            (STATUS_TRAP, 0)
        }
    }
}

/// Read up to `want_len` bytes of mapped guest memory from `mem` (zero-filling unmapped/guard pages).
fn capture_guest_window(mem: Option<&dyn temen_kernel::GuestMem>, want_len: usize) -> Vec<u8> {
    let Some(mem) = mem else {
        return Vec::new();
    };
    if want_len == 0 {
        return Vec::new();
    }
    let len = want_len.min(mem.window_size() as usize);
    let mut buf = vec![0u8; len];
    for run in mem.page_runs() {
        if run.prot == temen_kernel::PageProt::None {
            continue;
        }
        let start = run.start as usize;
        if start >= len {
            continue;
        }
        let end = (run.start.saturating_add(run.len) as usize).min(len);
        if end > start {
            let _ = mem.read_bytes(start as u64, &mut buf[start..end]);
        }
    }
    buf
}

/// The canonical names of the browser powerbox's capabilities, in grant order — the vocabulary a
/// powerbox guest resolves against via `self.resolve` (F7) / labels via `self.label` (F9). The
/// browser ABI grants `(stdout, stdin, exit, stderr, clock)` by arity (its set differs from `temen-run`'s
/// fixed §3e prefix after slot 3, since the capabilities differ), so the names follow that order.
const POWERBOX_CAP_NAMES: [&str; 5] = ["stdout", "stdin", "exit", "stderr", "clock"];

/// Run `m`'s function 0 under the **browser powerbox**, seeding `stdin` and capturing the streams.
///
/// Capabilities are granted by the entry's **arity** (so `hello.temt`'s 3-handle `(out, in, exit)`
/// shape works unchanged), in this order — the browser embedder's ABI:
///
/// | param # | capability        | `call.cap` type_id |
/// |---------|-------------------|--------------------|
/// | 1       | `Stream(Out)`     | 0 (op 1 = write)   |
/// | 2       | `Stream(In)`      | 0 (op 0 = read)    |
/// | 3       | `Exit`            | 1 (op 0 = exit)    |
/// | 4       | `Stream(Err)`     | 0 (op 1 = write)   |
/// | 5       | `Clock`           | 2 (op 0 = now)     |
///
/// Shared verbatim by the wasm [`temen_run_pb`] export and the native `gencorpus` ground truth, so the
/// differential compares the *same* logic on both builds.
pub fn powerbox_exec(m: &temen_ir::Module, stdin: &[u8]) -> PbOutcome {
    let Ok(eng) = temen_runtime::compile_bytecode(m) else {
        return PbOutcome::refused(STATUS_UNSUPPORTED);
    };
    let arity = m.funcs.first().map_or(0, |f| f.params.len()).min(5);
    let pb = temen_runtime::StdPowerbox::new(stdin.to_vec());
    pb.set_stepping_clock_ns(0, 1);
    let spec: [(&str, u32, i32); 5] = [
        (
            POWERBOX_CAP_NAMES[0],
            temen_ir::cap_id::STREAM,
            temen_runtime::STD_HANDLE_STDOUT,
        ),
        (
            POWERBOX_CAP_NAMES[1],
            temen_ir::cap_id::STREAM,
            temen_runtime::STD_HANDLE_STDIN,
        ),
        (
            POWERBOX_CAP_NAMES[2],
            temen_ir::cap_id::EXIT,
            temen_runtime::STD_HANDLE_EXIT,
        ),
        (
            POWERBOX_CAP_NAMES[3],
            temen_ir::cap_id::STREAM,
            temen_runtime::STD_HANDLE_STDERR,
        ),
        (
            POWERBOX_CAP_NAMES[4],
            temen_ir::cap_id::CLOCK,
            temen_runtime::STD_HANDLE_CLOCK,
        ),
    ];
    let initial_grants: Vec<temen_runtime::InitialGrant> = spec[..arity]
        .iter()
        .map(
            |&(name, type_id, inner_handle)| temen_runtime::InitialGrant {
                name: name.to_string(),
                kind: temen_runtime::GrantKind::Host {
                    type_id,
                    inner_handle,
                },
            },
        )
        .collect();
    let args: Vec<i64> = (0..arity)
        .map(|i| i64::from(temen_ir::handles::pack(i as u32, 1)))
        .collect();
    let mut cfg = temen_runtime::RunConfig {
        caps: std::sync::Arc::clone(&pb) as std::sync::Arc<dyn temen_runtime::CapHandler>,
        initial_grants,
        ..run_config(DEFAULT_FUEL)
    };
    pb.attach_domain_control(&mut cfg);
    let out = temen_runtime::run(eng, 0, &args, cfg);
    PbOutcome::from_runtime(
        Some(m),
        out,
        pb.take_stdout(),
        pb.take_stderr(),
        pb.exit_code(),
    )
}

/// The handle set [`grant_onramp_caps`] *would* grant for `m`, for answering
/// The on-ramp powerbox's initial-grant shape for [`temen_module_imports`] (`temen_runtime::probe_module_imports`).
///
/// Mirrors `grant_onramp_caps_runtime`: the §3e prefix (`stdout`, `stdin`, `exit`, `addrspace`) +
/// `vm_fs` are always present for probing, `jit` only when the guest declares a `vm_jit_*` import
/// (least authority), and `stderr` only when the guest declares a `stderr` import.
fn onramp_probe_grants(m: &temen_ir::Module) -> Vec<temen_runtime::InitialGrant> {
    let win = m.memory.map_or(0, |mc| 1u64 << mc.size_log2);
    let mut grants = vec![
        temen_runtime::InitialGrant {
            name: "stdout".to_string(),
            kind: temen_runtime::GrantKind::Host {
                type_id: temen_ir::cap_id::STREAM,
                inner_handle: temen_runtime::STD_HANDLE_STDOUT,
            },
        },
        temen_runtime::InitialGrant {
            name: "stdin".to_string(),
            kind: temen_runtime::GrantKind::Host {
                type_id: temen_ir::cap_id::STREAM,
                inner_handle: temen_runtime::STD_HANDLE_STDIN,
            },
        },
        temen_runtime::InitialGrant {
            name: "exit".to_string(),
            kind: temen_runtime::GrantKind::Host {
                type_id: temen_ir::cap_id::EXIT,
                inner_handle: temen_runtime::STD_HANDLE_EXIT,
            },
        },
        temen_runtime::InitialGrant {
            name: "addrspace".to_string(),
            kind: temen_runtime::GrantKind::AddressSpace { base: 0, size: win },
        },
        temen_runtime::InitialGrant {
            name: "vm_fs".to_string(),
            kind: temen_runtime::GrantKind::Host {
                type_id: temen_ir::cap_id::GUEST_IMPL_BASE,
                inner_handle: ONRAMP_CAP_VM_FS,
            },
        },
    ];
    if m.imports.iter().any(|im| im.name.starts_with("vm_jit_")) {
        grants.push(temen_runtime::InitialGrant {
            name: "jit".to_string(),
            kind: temen_runtime::GrantKind::Jit(
                temen_runtime::JitGrantConfig::new(ONRAMP_JIT_TABLE_LOG2)
                    .with_durable_mode(temen_runtime::JitDurableMode::AssumeConfined),
            ),
        });
    }
    if m.imports.iter().any(|im| im.name == "stderr") {
        grants.push(temen_runtime::InitialGrant {
            name: "stderr".to_string(),
            kind: temen_runtime::GrantKind::Host {
                type_id: temen_ir::cap_id::STREAM,
                inner_handle: temen_runtime::STD_HANDLE_STDERR,
            },
        });
    }
    grants
}

/// Gate an on-ramp module (IMPORTS.md phase 4): the runtime never rewrites. A module that declares
/// imports must carry the **powerbox entry shape** — a paramless func 0 exported as `_start`
/// (`temen-run`'s `is_named_powerbox_entry`) — so its manifest slots can bind at instantiation
/// ([`grant_onramp_caps`] installs the bindings; `call.import` dispatches through them). An
/// import-bearing module without that shape **fails closed** (the pre-manifest `resolve_imports`
/// rewrite died with phase 4). An import-free module passes as-is: its entry runs with no args
/// (missing params zero-seed, the `Session` convention) and reaches capabilities only by name via
/// `self.resolve`.
pub(crate) fn onramp_check(m: &temen_ir::Module) -> Result<(), ()> {
    // An import-free module passes as-is; an import-bearing one must carry the shared powerbox
    // entry shape (#912) so its manifest slots can bind.
    if m.imports.is_empty() || temen_ir::is_named_powerbox_entry(m) {
        Ok(())
    } else {
        Err(())
    }
}

/// A shared **keyboard event queue** (the `keyboard` capability's backing): the host pushes packed
/// key events, the guest drains them via `__vm_cap_resolve("keyboard")` + `poll`. `Arc<Mutex<…>>` so
/// the cap's `HostProc` closure and the host/reactor driver share one queue. Packed event layout:
/// `(pressed << 16) | (keycode & 0xffff)` — `pressed` is 1 (down) / 0 (up); `poll` returns `-1` when
/// empty (the doomgeneric `DG_GetKey` shape: pump until empty each frame).
type KeyQueue = std::sync::Arc<std::sync::Mutex<std::collections::VecDeque<i32>>>;

/// A shared **mouse event queue** (the `mouse` capability's backing) — the keyboard queue's twin, for
/// the Uxn Varvara Mouse device. Packed event layout (an `i64`, always `>= 0`): `(kind << 32) |
/// payload`. kind 0 = pointer: `payload = (buttons << 24) | (x << 12) | y` — `buttons` bit 0 left,
/// bit 1 middle, bit 2 right; `x`/`y` 12-bit pixel coordinates in the presented frame. kind 1 = wheel:
/// `payload = ((dx & 0xffff) << 16) | (dy & 0xffff)`, signed 16-bit deltas. `poll` returns `-1` when
/// empty.
type MouseQueue = std::sync::Arc<std::sync::Mutex<std::collections::VecDeque<i64>>>;

/// The `fs` capability's per-`open` byte cursors, shared between the capability closure and whoever
/// granted it. Shared (rather than owned by the closure) because it is **host-side guest state**: a
/// reactor moment must capture and restore it alongside the window, or a rewound guest reads its file
/// from a cursor the moment never had. See [`Moment`].
type FsCursors = std::sync::Arc<std::sync::Mutex<Vec<u64>>>;

/// The host-side halves of the on-ramp powerbox's **stateful** capabilities, handed back to whoever
/// granted them: the presented-frame cell (`display`), the input queues (`keyboard`/`mouse`), and the
/// `fs` server's cursors. A reactor holds these next to its window because together they are its whole
/// state — the window image carries the guest's memory, and this carries the rest.
///
/// Every field is an `Arc` or fixed at open, so a clone *shares* the cells rather than copying them —
/// which is what lets the state hooks and a thaw registrar close over the same capabilities the
/// reactor is holding.
#[derive(Clone)]
struct OnrampCaps {
    frame: std::sync::Arc<std::sync::Mutex<Option<Frame>>>,
    keys: KeyQueue,
    mouse: MouseQueue,
    /// The served file and its per-`open` cursors — `Some` iff a file was served. The bytes are
    /// `Arc`ed because every handler this mints closes over them, and a thaw mints a second one.
    fs: Option<(String, std::sync::Arc<Vec<u8>>, FsCursors)>,
    /// Whether the page had a GPU when the reactor opened, which `webgpu` is served only with. A freeze
    /// refuses `webgpu` ([`cap_state`](Self::cap_state)), so a reactor that has no GPU to use must not
    /// hold it, or nothing the page opens could be saved.
    #[cfg(target_arch = "wasm32")]
    gpu: bool,
}

impl OnrampCaps {
    /// The cells a reactor's capabilities read and write, with `fs` serving one read-only file.
    fn new(fs: Option<(String, Vec<u8>)>) -> OnrampCaps {
        OnrampCaps {
            frame: std::sync::Arc::new(std::sync::Mutex::new(None)),
            keys: std::sync::Arc::new(std::sync::Mutex::new(std::collections::VecDeque::new())),
            mouse: std::sync::Arc::new(std::sync::Mutex::new(std::collections::VecDeque::new())),
            fs: fs.map(|(name, data)| {
                (
                    name,
                    std::sync::Arc::new(data),
                    std::sync::Arc::new(std::sync::Mutex::new(Vec::new())),
                )
            }),
            #[cfg(target_arch = "wasm32")]
            gpu: webgpu::available(),
        }
    }

    /// Whether the `webgpu` capability is active (wasm32 + page GPU only).
    fn has_gpu(&self) -> bool {
        #[cfg(target_arch = "wasm32")]
        {
            self.gpu
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            false
        }
    }

    /// Take the frame the last `tick` presented through `display` (`None` if it presented none).
    fn take_frame(&self) -> Option<Frame> {
        self.frame.lock().unwrap().take()
    }

    /// Enqueue a key event for the guest to `poll` through the `keyboard` capability next frame.
    /// `pressed` is 1 (down) / 0 (up); `keycode` is the platform key id (e.g. a JS `keyCode`).
    fn push_key(&self, keycode: i32, pressed: i32) {
        self.keys
            .lock()
            .unwrap()
            .push_back(((pressed & 1) << 16) | (keycode & 0xffff));
    }

    /// Enqueue a mouse event for the guest to `poll` through the `mouse` capability next frame:
    /// `kind` 0 = pointer, 1 = wheel; `payload` per [`MouseQueue`] (taken as an unsigned 32-bit word).
    fn push_mouse(&self, kind: i32, payload: i32) {
        self.mouse
            .lock()
            .unwrap()
            .push_back(((kind as i64 & 1) << 32) | (payload as u32 as i64));
    }

    /// `name`'s guest-observable state, as the provider that owns it chooses to serialize it — see
    /// the note above [`encode_events`] for what each capability declares and why `display` declares
    /// nothing. The one definition; [`cap_state`](Self::cap_state) hands it to the host and a thaw's
    /// registrar re-seeds through it.
    fn get_state(&self, name: &str) -> Option<Vec<u8>> {
        match name {
            "keyboard" => Some(encode_events(&self.keys.lock().unwrap())),
            "mouse" => Some(encode_events(&self.mouse.lock().unwrap())),
            "fs" => self.fs.as_ref().map(|(_, _, c)| {
                c.lock()
                    .unwrap()
                    .iter()
                    .flat_map(|v| v.to_le_bytes())
                    .collect()
            }),
            _ => None,
        }
    }

    /// Put a [`get_state`](Self::get_state) back into the cells — the read half's exact inverse.
    /// Bytes may come from an artifact, so every decode tolerates a short or ragged input rather than
    /// panicking: a truncated queue restores the events it can.
    fn set_state(&self, name: &str, bytes: &[u8]) {
        match name {
            "keyboard" => {
                *self.keys.lock().unwrap() =
                    decode_events(bytes).into_iter().map(|v| v as i32).collect()
            }
            "mouse" => *self.mouse.lock().unwrap() = decode_events(bytes).into_iter().collect(),
            "fs" => {
                if let Some((_, _, c)) = self.fs.as_ref() {
                    *c.lock().unwrap() = bytes
                        .chunks_exact(8)
                        .map(|w| u64::from_le_bytes(w.try_into().unwrap()))
                        .collect();
                }
            }
            _ => {}
        }
    }

    /// Every capability this powerbox can serve, **in grant order**.
    const NAMES: [&'static str; 5] = ["display", "keyboard", "mouse", "webgpu", "fs"];

    /// Grant all active on-ramp graphical/fs capabilities onto a `temen-runtime` [`CapRouter`]
    /// and `initial_grants` list (same names and semantics as [`Self::grant`]).
    fn grant_runtime(
        &self,
        router: &mut temen_runtime::CapRouter,
        grants: &mut Vec<temen_runtime::InitialGrant>,
    ) {
        let handler: std::sync::Arc<dyn temen_runtime::CapHandler> =
            std::sync::Arc::new(OnrampCapsRuntimeHandler {
                caps: self.clone(),
                #[cfg(target_arch = "wasm32")]
                gpu: self
                    .gpu
                    .then(|| std::sync::Mutex::new(temen_gpu::Gpu::new(webgpu::Js::new()))),
            });
        for name in Self::NAMES {
            let inner_handle = match name {
                "display" => ONRAMP_CAP_DISPLAY,
                "keyboard" => ONRAMP_CAP_KEYBOARD,
                "mouse" => ONRAMP_CAP_MOUSE,
                #[cfg(target_arch = "wasm32")]
                "webgpu" if self.gpu => ONRAMP_CAP_WEBGPU,
                "fs" if self.fs.is_some() => ONRAMP_CAP_FS,
                _ => continue,
            };
            router.route_handle(
                temen_ir::cap_id::GUEST_IMPL_BASE,
                inner_handle,
                std::sync::Arc::clone(&handler),
            );
            grants.push(temen_runtime::InitialGrant {
                name: name.to_string(),
                kind: temen_runtime::GrantKind::Host {
                    type_id: temen_ir::cap_id::GUEST_IMPL_BASE,
                    inner_handle,
                },
            });
        }
    }
}

const ONRAMP_CAP_DISPLAY: i32 = 100;
const ONRAMP_CAP_KEYBOARD: i32 = 101;
const ONRAMP_CAP_MOUSE: i32 = 102;
#[cfg(target_arch = "wasm32")]
const ONRAMP_CAP_WEBGPU: i32 = 103;
const ONRAMP_CAP_FS: i32 = 104;
const ONRAMP_CAP_VM_FS: i32 = 200;

struct OnrampCapsRuntimeHandler {
    caps: OnrampCaps,
    #[cfg(target_arch = "wasm32")]
    gpu: Option<std::sync::Mutex<temen_gpu::Gpu<webgpu::Js>>>,
}

impl temen_runtime::CapHandler for OnrampCapsRuntimeHandler {
    fn call(
        &self,
        _domain: temen_kernel::DomainId,
        _ctx: temen_kernel::ContextId,
        handle: i32,
        _type_id: u32,
        op: u32,
        args: &[i64],
        mem: Option<&dyn temen_kernel::GuestMem>,
    ) -> temen_kernel::CapOutcome {
        let res = match handle {
            ONRAMP_CAP_DISPLAY => {
                if op != 0 {
                    -1
                } else {
                    let ptr = args.first().copied().unwrap_or(0);
                    let w = args.get(1).copied().unwrap_or(0);
                    let h = args.get(2).copied().unwrap_or(0);
                    if !(1..=8192).contains(&w) || !(1..=8192).contains(&h) {
                        -1
                    } else {
                        let n = (w as usize) * (h as usize) * 4;
                        let mut rgba = vec![0u8; n];
                        match mem.and_then(|m| m.read_bytes(ptr as u64, &mut rgba).ok()) {
                            Some(()) => {
                                *self.caps.frame.lock().unwrap() = Some(Frame {
                                    width: w as u32,
                                    height: h as u32,
                                    rgba,
                                });
                                0
                            }
                            None => -1,
                        }
                    }
                }
            }
            ONRAMP_CAP_KEYBOARD => {
                if op != 0 {
                    -1
                } else {
                    self.caps
                        .keys
                        .lock()
                        .unwrap()
                        .pop_front()
                        .map_or(-1, |e| e as i64)
                }
            }
            ONRAMP_CAP_MOUSE => {
                if op != 0 {
                    -1
                } else {
                    self.caps.mouse.lock().unwrap().pop_front().unwrap_or(-1)
                }
            }
            #[cfg(target_arch = "wasm32")]
            ONRAMP_CAP_WEBGPU => match self.gpu.as_ref() {
                Some(gpu) => {
                    let mut gpu = gpu.lock().unwrap();
                    match mem {
                        Some(m) => gpu.call(op, args, Some(&mut webgpu::KernelWindow(m))),
                        None => gpu.call(op, args, None),
                    }
                }
                None => -1,
            },
            ONRAMP_CAP_FS => match self.caps.fs.as_ref() {
                Some((name, data, cursors)) => {
                    let mut cursors = cursors.lock().unwrap();
                    match op {
                        0 => {
                            let len = args.get(1).copied().unwrap_or(0).max(0) as usize;
                            let mut requested = vec![0u8; len];
                            let ok = mem.is_some_and(|m| {
                                m.read_bytes(args[0] as u64, &mut requested).is_ok()
                            });
                            if ok && String::from_utf8_lossy(&requested).contains(name.as_str()) {
                                cursors.push(0);
                                (cursors.len() - 1) as i64
                            } else {
                                -2
                            }
                        }
                        1 => {
                            let (buf, want) = (args[1] as u64, args[2] as u64);
                            let Some(&cur) = cursors.get(args[0] as usize) else {
                                return temen_kernel::CapOutcome::Ready(vec![-1]);
                            };
                            let end = (cur + want).min(data.len() as u64);
                            if end > cur {
                                if let Some(mem) = mem {
                                    let _ = mem.write_bytes(buf, &data[cur as usize..end as usize]);
                                }
                            }
                            cursors[args[0] as usize] = end;
                            (end - cur) as i64
                        }
                        3 => {
                            let (whence, off) = (args[1], args[2]);
                            let Some(cur) = cursors.get(args[0] as usize).copied() else {
                                return temen_kernel::CapOutcome::Ready(vec![-1]);
                            };
                            let base = match whence {
                                1 => cur as i64,
                                2 => data.len() as i64,
                                _ => 0,
                            };
                            cursors[args[0] as usize] = (base + off).max(0) as u64;
                            cursors[args[0] as usize] as i64
                        }
                        2 => args.get(2).copied().unwrap_or(0),
                        _ => 0,
                    }
                }
                None => -1,
            },
            _ => return temen_kernel::CapOutcome::Trap(temen_kernel::Trap::CapFault),
        };
        temen_kernel::CapOutcome::Ready(vec![res])
    }
}

/// Wire the browser's live stdout/stderr stream tee (`stream_chunk` / `STREAM_SINK`) onto a
/// `temen-runtime::StdPowerbox`.
fn attach_browser_stream_tees(pb: &temen_runtime::StdPowerbox) {
    let seq = std::sync::Arc::new(std::sync::atomic::AtomicU32::new(0));
    let emit = |fd: u32, seq: &std::sync::atomic::AtomicU32, b: &[u8]| {
        let s = seq
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed)
            .wrapping_add(1);
        #[cfg(target_arch = "wasm32")]
        // SAFETY: the import reads `[ptr, ptr+len)` of linear memory during the call only.
        unsafe {
            stream_chunk(fd, s, b.as_ptr(), b.len());
        }
        #[cfg(not(target_arch = "wasm32"))]
        STREAM_SINK.with(|sink| {
            if let Some(f) = sink.borrow_mut().as_mut() {
                f(fd, s, b);
            }
        });
    };
    let s1 = std::sync::Arc::clone(&seq);
    pb.set_stdout_tee(move |b| emit(1, &s1, b));
    let s2 = seq;
    pb.set_stderr_tee(move |b| emit(2, &s2, b));
}

/// Pump a `temen-runtime::CoopPump` firing any virtual timer deadlines immediately until all
/// remaining tasks are parked on external I/O (stdin/terminal) or the root finishes.
fn pump_clockless(pump: &mut temen_runtime::CoopPump) -> temen_runtime::PumpStep {
    pump.run_clockless()
}

// The capability-side half of a moment is **each capability's own state**, declared once by the
// provider that owns it (its `CapState`) and read two ways: an in-session
// rewind puts it straight back into the live handler, and a freeze writes it into the artifact's
// named-capability section (#1455). Before that pairing existed, a moment hand-rolled its own idea of
// "the cap state" — which would have become a second, drifting definition the moment a reactor could
// also be frozen.
//
// What each capability declares, and why:
//   * `keyboard` / `mouse` — the **undrained** queue. Input the host has accepted but the guest has
//     not polled yet; a rewind that dropped it would replay a different input stream than it recorded.
//   * `fs` — the per-`open` cursors. An `fs` read is a `seek` then a `read` on these, so a guest
//     restored without them resumes with its open file silently rewound.
//   * `display` — nothing. The presented frame is *output*: no guest reads it back, so it is no part
//     of putting the guest back where it was. (A driver that restores and runs no frames still needs a
//     picture to draw; `web/play.js` caches one beside each keyframe. Capturing it here would instead
//     cost a framebuffer copy on every frame, armed or not — the always-on observation cost
//     INVARIANTS #9(b) exists to refuse.)

/// Serialize a queue of `i64`-packed events (the `keyboard`/`mouse` state form): little-endian, in
/// queue order. Paired with [`decode_events`].
fn encode_events<T: Copy + Into<i64>>(q: &std::collections::VecDeque<T>) -> Vec<u8> {
    q.iter().flat_map(|&e| e.into().to_le_bytes()).collect()
}

/// Rebuild an event queue from [`encode_events`]. A trailing partial word is ignored — the bytes come
/// from an artifact, so a truncated one restores the events it can rather than panicking.
fn decode_events(bytes: &[u8]) -> Vec<i64> {
    bytes
        .chunks_exact(8)
        .map(|c| i64::from_le_bytes(c.try_into().unwrap()))
        .collect()
}

// The moment / timeline types live in `temen_runtime::moment` (#1457 item 6): one ladder has to be
// reachable by every reactor there is — these two and a native driver — or
// the ones that cannot reach it grow their own, which is how a behaviour ends up with two
// implementations (INVARIANTS #15; the page had exactly that before this). Re-exported here so the
// cdylib's consumers and the reactor tests keep one name for them.
pub use temen_runtime::moment::{
    Moment, MomentReactor, ReactorInput, ReactorTimeline, Refusal, SteppableReactor,
};

// The capability-side half of a moment is **each capability's own state**, declared once by the
// provider that owns it and read two ways: an in-session rewind puts it straight back into the live
// handler, and a freeze writes it into the artifact's named-capability section (#1455).

impl SteppableReactor for OnrampReactor {
    fn step(&mut self) -> i32 {
        let (status, _stdout) = self.frame();
        status
    }
}

impl MomentReactor for OnrampReactor {
    fn push_key(&self, keycode: i32, pressed: i32) {
        OnrampReactor::push_key(self, keycode, pressed);
    }
    fn push_mouse(&self, kind: i32, payload: i32) {
        OnrampReactor::push_mouse(self, kind, payload);
    }
    fn moment(&self) -> Result<Moment, Refusal> {
        OnrampReactor::moment(self)
    }
    fn restore(&mut self, m: &Moment) -> bool {
        OnrampReactor::restore(self, m)
    }
}

/// #816/#1234: whether [`grant_onramp_caps_runtime`] grants the `"instantiator"` capability.
/// Default `true` (parity with `temen-run`'s powerbox). Cleared via
/// [`temen_onramp_set_grant_instantiator`].
static ONRAMP_GRANT_INSTANTIATOR: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(true);

/// #816: opt subsequent on-ramp opens (plain, coop, JIT alike — every path through
/// [`grant_onramp_caps_runtime`]) in or out of the `"instantiator"` grant. A test/embedder knob,
/// exactly like [`temen_coop_set_hotness`]; the playground leaves it at its default.
#[no_mangle]
pub extern "C" fn temen_onramp_set_grant_instantiator(on: i32) {
    ONRAMP_GRANT_INSTANTIATOR.store(on != 0, std::sync::atomic::Ordering::Relaxed);
}

/// The on-ramp capabilities a card can be re-granted as a §14 child (#1720), by the names the
/// powerbox registers them under. The rest stay with the root: `memory`/`addrspace`/`instantiator` are
/// minted fresh for the child over its own window (a parent's names coordinates the child cannot use).
const ONRAMP_NESTED_CAPS: [&str; 11] = [
    "stdout", "stdin", "stderr", "exit", "display", "keyboard", "mouse", "webgpu", "fs", "vm_fs",
    "jit",
];

const ONRAMP_CAP_DECLARED_BASE: i32 = 1000;

/// Configured `temen-runtime` on-ramp powerbox bundle returned by [`grant_onramp_caps_runtime`].
struct OnrampRuntime {
    cfg: temen_runtime::RunConfig,
    pb: std::sync::Arc<temen_runtime::StdPowerbox>,
    caps: OnrampCaps,
    vm_fs: Option<temen_fs::MemFsHandle>,
}

/// Build a `temen-runtime` [`RunConfig`] for the on-ramp powerbox: the §3e prefix
/// (`stdout`, `stdin`, `exit`, `memory`/`addrspace`, conditional `stderr`), conditional §22 `jit`,
/// conditional `vm_fs`, graphical/fs [`OnrampCaps`], conditional `instantiator`/`budget`/`child`,
/// optional host-completed declared caps (`DeclaredCapHub`), staged JS caps, and staged child
/// modules. Pre-validates manifest imports via [`temen_runtime::validate_imports`] and publishes
/// `last_notes` on refusal.
fn grant_onramp_caps_runtime(
    m: &temen_ir::Module,
    eng: &temen_runtime::Engine,
    stdin: &[u8],
    fs: Option<(String, Vec<u8>)>,
    declared: Option<(&[String], &std::sync::Arc<temen_runtime::DeclaredCapHub>)>,
    staged: &Staged,
) -> Result<OnrampRuntime, i32> {
    let pb = temen_runtime::StdPowerbox::new(stdin.to_vec());
    attach_browser_stream_tees(&pb);
    let mut router = temen_runtime::CapRouter::new();
    router
        .with_fallback(std::sync::Arc::clone(&pb) as std::sync::Arc<dyn temen_runtime::CapHandler>);

    let win = m.memory.map_or(0, |mc| 1u64 << mc.size_log2);
    let mut grants: Vec<temen_runtime::InitialGrant> = vec![
        temen_runtime::InitialGrant {
            name: "stdout".to_string(),
            kind: temen_runtime::GrantKind::Host {
                type_id: temen_ir::cap_id::STREAM,
                inner_handle: temen_runtime::STD_HANDLE_STDOUT,
            },
        },
        temen_runtime::InitialGrant {
            name: "stdin".to_string(),
            kind: temen_runtime::GrantKind::Host {
                type_id: temen_ir::cap_id::STREAM,
                inner_handle: temen_runtime::STD_HANDLE_STDIN,
            },
        },
        temen_runtime::InitialGrant {
            name: "exit".to_string(),
            kind: temen_runtime::GrantKind::Host {
                type_id: temen_ir::cap_id::EXIT,
                inner_handle: temen_runtime::STD_HANDLE_EXIT,
            },
        },
        temen_runtime::InitialGrant {
            name: "memory".to_string(),
            kind: temen_runtime::GrantKind::AddressSpace {
                base: 0,
                size: u64::MAX,
            },
        },
        temen_runtime::InitialGrant {
            name: "addrspace".to_string(),
            kind: temen_runtime::GrantKind::AddressSpace {
                base: 0,
                size: u64::MAX,
            },
        },
    ];
    let grant_aliases: Vec<(String, String)> = Vec::new();

    if m.imports.iter().any(|im| im.name == "stderr") {
        grants.push(temen_runtime::InitialGrant {
            name: "stderr".to_string(),
            kind: temen_runtime::GrantKind::Host {
                type_id: temen_ir::cap_id::STREAM,
                inner_handle: temen_runtime::STD_HANDLE_STDERR,
            },
        });
    }
    if m.imports.iter().any(|im| im.name.starts_with("vm_jit_")) {
        grants.push(temen_runtime::InitialGrant {
            name: "jit".to_string(),
            kind: temen_runtime::GrantKind::Jit(
                temen_runtime::JitGrantConfig::new(ONRAMP_JIT_TABLE_LOG2)
                    .with_durable_mode(temen_runtime::JitDurableMode::AssumeConfined),
            ),
        });
    }
    let vm_fs = if m.imports.iter().any(|im| im.name == "vm_fs") {
        let memfs = temen_fs::MemFsHandle::new(false);
        router.route_handle(
            temen_ir::cap_id::GUEST_IMPL_BASE,
            ONRAMP_CAP_VM_FS,
            temen_fs::vm_fs_cap_handler(&memfs),
        );
        grants.push(temen_runtime::InitialGrant {
            name: "vm_fs".to_string(),
            kind: temen_runtime::GrantKind::Host {
                type_id: temen_ir::cap_id::GUEST_IMPL_BASE,
                inner_handle: ONRAMP_CAP_VM_FS,
            },
        });
        Some(memfs)
    } else {
        None
    };

    let caps = OnrampCaps::new(fs);
    caps.grant_runtime(&mut router, &mut grants);

    if ONRAMP_GRANT_INSTANTIATOR.load(std::sync::atomic::Ordering::Relaxed) {
        grants.push(temen_runtime::InitialGrant {
            name: "instantiator".to_string(),
            kind: temen_runtime::GrantKind::Instantiator,
        });
        let mut has_budget = false;
        if let Some([fuel, mem, spawn]) = staged.budget {
            has_budget = true;
            grants.push(temen_runtime::InitialGrant {
                name: "budget".to_string(),
                kind: temen_runtime::GrantKind::BudgetLimits(temen_kernel::Limits {
                    fuel: if fuel < 0 { u64::MAX } else { fuel as u64 },
                    mem: if mem < 0 { u64::MAX } else { mem as u64 },
                    tasks: if spawn < 0 { u64::MAX } else { spawn as u64 },
                    ..temen_kernel::Limits::default()
                }),
            });
        }
        if temen_ir::spawns_detached(m) {
            if !has_budget {
                grants.push(temen_runtime::InitialGrant {
                    name: "budget".to_string(),
                    kind: temen_runtime::GrantKind::BudgetLimits(temen_kernel::Limits {
                        mem: win,
                        ..temen_kernel::Limits::default()
                    }),
                });
            }
            if m.memory.and_then(|mc| mc.shadow).is_some() {
                grants.push(temen_runtime::InitialGrant {
                    name: "freeze_authority".to_string(),
                    kind: temen_runtime::GrantKind::FreezeAuthority,
                });
            }
            if let Some(Ok(child_mod)) = temen_ir::child_image(m) {
                if let Ok(child_eng) = temen_runtime::compile_bytecode(&child_mod) {
                    grants.push(temen_runtime::InitialGrant {
                        name: "child".to_string(),
                        kind: temen_runtime::GrantKind::Module(child_eng),
                    });
                }
            }
        }
    }

    let declared_caps = if let Some((names, hub)) = declared {
        for (i, name) in names.iter().enumerate() {
            let inner_handle = ONRAMP_CAP_DECLARED_BASE + i as i32;
            router.route_handle(
                temen_ir::cap_id::GUEST_IMPL_BASE,
                inner_handle,
                hub.handler(name.clone()),
            );
            grants.push(temen_runtime::InitialGrant {
                name: name.clone(),
                kind: temen_runtime::GrantKind::Host {
                    type_id: temen_ir::cap_id::GUEST_IMPL_BASE,
                    inner_handle,
                },
            });
        }
        Some(std::sync::Arc::clone(hub))
    } else {
        None
    };

    jspb::grant_js_caps_runtime(&staged.js, &mut router, &mut grants);

    for (name, child) in &staged.children {
        if let Ok(child_eng) = temen_runtime::compile_bytecode(child) {
            grants.push(temen_runtime::InitialGrant {
                name: name.clone(),
                kind: temen_runtime::GrantKind::Module(child_eng),
            });
        }
    }

    let mut cfg = temen_runtime::RunConfig {
        caps: std::sync::Arc::new(router),
        initial_grants: grants,
        grant_aliases,
        reserved_size_log2: m
            .memory
            .map(|mc| temen_ir::window_reserved_log2(mc.size_log2)),
        declared_caps,
        ..run_config(DEFAULT_FUEL)
    };
    pb.attach_domain_control(&mut cfg);

    if let Err(missing) = temen_runtime::validate_imports(eng, &cfg) {
        set_last_notes(vec![format!(
            "refused the run: no grant satisfies its import `{missing}`"
        )]);
        return Err(STATUS_UNSUPPORTED);
    }
    Ok(OnrampRuntime {
        cfg,
        pb,
        caps,
        vm_fs,
    })
}

/// Run `m`'s function 0 under the **on-ramp powerbox** — the ABI `temen-llvm`'s synthesized `_start`
/// expects, so a `.temen` straight off `temen-llvm-translate` (Lua, SQLite, …) runs unchanged. This is
/// the twin of [`powerbox_exec`] with the fixed §3e `VM_CAP_*` grant prefix instead of the browser
/// corpus's `(…, stderr, clock)` set: [`grant_onramp_caps_runtime`] grants `stdout, stdin, exit, memory,
/// addrspace` (mirroring `temen-run`'s `grant_powerbox_prefix`) and registers each under its name, and
/// the by-name `_start` resolves what it needs via `self.resolve`.
///
/// The entry is the phase-4 powerbox shape ([`onramp_check`]): a paramless `_start` whose manifest
/// imports bind at instantiation, taking **no** handle arguments — the positional (slot-order
/// handle-args) entry form died in phase 4 and an import-bearing module without the manifest entry
/// shape is fail-closed (`STATUS_UNSUPPORTED`). The `fs` capability (SQLite Phase B, Lua
/// `files.lua`) is a `host_proc` resolved by name — a Stage-1 follow-on, not part of this prefix.
pub fn onramp_exec(m: &temen_ir::Module, stdin: &[u8]) -> PbOutcome {
    onramp_exec_with_env(m, stdin, &[])
}

/// The §3e environment (`KEY=VALUE` entries) every on-ramp run the FFI starts is given —
/// [`temen_run_onramp`], the link-and-run entries, and the parallel Worker
/// driver's [`temen_par_powerbox_onramp`] — set by [`temen_set_run_env`]. Empty (the default) seeds
/// nothing, so a run is byte-identical to one with no environment. This is how a language runtime is
/// handed per-run configuration by its embedder (#1777; JACL's worker-pool size, jacl #152). The Rust
/// entries take the environment as a parameter instead, so native callers share no hidden state.
static RUN_ENV: std::sync::Mutex<Vec<Vec<u8>>> = std::sync::Mutex::new(Vec::new());

fn run_env() -> Vec<Vec<u8>> {
    RUN_ENV.lock().map(|e| e.clone()).unwrap_or_default()
}

/// Set the environment of every later on-ramp run (see [`RUN_ENV`]): `[ptr, len)` holds `KEY=VALUE`
/// entries, each NUL-terminated, back to back; an empty range clears it. Returns `0`, or `-1` — and
/// the environment is left unchanged — when an entry is unterminated or has no `=`, or the §3e blob
/// would not fit the args region.
#[no_mangle]
pub extern "C" fn temen_set_run_env(ptr: *const u8, len: usize) -> i32 {
    let bytes: &[u8] = if ptr.is_null() || len == 0 {
        &[]
    } else {
        // SAFETY: the host guarantees `[ptr, len)` is a live allocation it just filled.
        unsafe { core::slice::from_raw_parts(ptr, len) }
    };
    let env: Vec<Vec<u8>> = match bytes.split_last() {
        None => Vec::new(),
        Some((0, entries)) => entries.split(|&b| b == 0).map(<[u8]>::to_vec).collect(),
        Some(_) => return -1, // the last entry is unterminated
    };
    if env.iter().any(|e| !e.contains(&b'='))
        || onramp_env_init(&env).len() as u64 > temen_ir::module_args_end()
    {
        return -1;
    }
    match RUN_ENV.lock() {
        Ok(mut g) => {
            *g = env;
            0
        }
        Err(_) => -1,
    }
}

/// The window prefix that gives an on-ramp run its environment: zeros up to `module_args_base()`, then
/// the §3e blob (`argc = 0`: an on-ramp `_start` takes no argv). Empty for no environment.
fn onramp_env_init(env: &[Vec<u8>]) -> Vec<u8> {
    if env.is_empty() {
        return Vec::new();
    }
    let refs: Vec<&[u8]> = env.iter().map(Vec::as_slice).collect();
    args_init_mem_raw(&temen_ir::write_args_blob(&[], &refs))
}

/// [`onramp_exec`] with an environment: `env` (`KEY=VALUE` entries; empty for none) is seeded as the
/// §3e blob a `getenv` or a language runtime reads.
pub fn onramp_exec_with_env(m: &temen_ir::Module, stdin: &[u8], env: &[Vec<u8>]) -> PbOutcome {
    onramp_run(m, stdin, env, true)
}

/// [`onramp_exec`] at the **root** position — the oracle for a tier that still runs a card at the root
/// (the cooperative/warm drivers), until that tier nests too (#1720). A guest that finds its
/// capabilities by name runs identically either way; one that hardcodes the §3e prefix's handle
/// numbers (a driver fixture) only at the root.
pub fn onramp_exec_root(m: &temen_ir::Module, stdin: &[u8]) -> PbOutcome {
    onramp_run(m, stdin, &[], false)
}

/// The on-ramp run behind [`onramp_exec_with_env`] and [`onramp_exec_root`]: `nested` runs `m` as a
/// one-node plan's child where it can be one, else at the root.
fn onramp_run(m: &temen_ir::Module, stdin: &[u8], env: &[Vec<u8>], nested: bool) -> PbOutcome {
    set_last_notes(Vec::new());
    if onramp_check(m).is_err() {
        return PbOutcome::refused(STATUS_UNSUPPORTED);
    }
    let Ok(eng) = temen_runtime::compile_bytecode(m) else {
        return PbOutcome::refused(STATUS_UNSUPPORTED);
    };
    let staged = take_staged();
    let OnrampRuntime {
        mut cfg, pb, caps, ..
    } = match grant_onramp_caps_runtime(m, &eng, stdin, None, None, &staged) {
        Ok(ok) => ok,
        Err(status) => return PbOutcome::refused(status),
    };
    // #1720: run nested as a one-node [`plan::Plan`] child where eligible (powerbox `_start` with
    // a memory window and no detached spawn).
    let can_nest = nested
        && m.memory.is_some()
        && m.funcs
            .first()
            .is_some_and(|e| temen_ir::child_entry_ok(&e.params, &e.results))
        && !temen_ir::spawns_detached(m);
    let mut out = if can_nest {
        let window = m.memory.as_ref().unwrap().size_log2;
        let mut crossing: Vec<&str> = Vec::new();
        crossing.extend(ONRAMP_NESTED_CAPS);
        crossing.extend(staged.js.iter().map(String::as_str));
        let mut names: Vec<&str> = Vec::new();
        let mut handles: Vec<i32> = Vec::new();
        for name in crossing {
            if let Some(slot) = cfg.initial_grants.iter().position(|g| g.name == name) {
                names.push(name);
                handles.push(temen_ir::handles::pack(slot as u32, 1));
            }
        }
        let mut plan = plan::Plan::single(window, &[], &names);
        plan.nodes[0].env = env.to_vec();
        let Some(root_src) = plan.root_src().ok() else {
            return PbOutcome::refused(STATUS_UNSUPPORTED);
        };
        let Ok(root_mod) = temen_text::parse_module(&root_src) else {
            return PbOutcome::refused(STATUS_UNSUPPORTED);
        };
        let Ok(root_eng) = temen_runtime::compile_bytecode(&root_mod) else {
            return PbOutcome::refused(STATUS_UNSUPPORTED);
        };
        let args = plan.root_grants_and_args(&mut cfg, &[eng], &handles);
        let mut out = temen_runtime::run(root_eng, 0, &args, cfg);
        out.exit = plan::outcome(out.exit);
        out
    } else {
        if !env.is_empty() {
            let refs: Vec<&[u8]> = env.iter().map(Vec::as_slice).collect();
            cfg.args_blob = Some(temen_ir::write_args_blob(&[], &refs));
        }
        let entry_args = vec![0i64; m.funcs.first().map_or(0, |f| f.params.len())];
        temen_runtime::run(eng, 0, &entry_args, cfg)
    };
    set_last_notes(std::mem::take(&mut out.notes));
    let framebuffer = caps.frame.lock().unwrap().take();
    // Preserve any fault address captured inside the nested child when the root returned it via join.
    if matches!(
        out.exit,
        temen_kernel::ContextExit::Trapped(temen_kernel::Trap::MemoryFault)
    ) && out.fault_addr.is_none()
    {
        out.fault_addr = Some(0);
    }
    PbOutcome {
        framebuffer,
        ..PbOutcome::from_runtime(
            Some(m),
            out,
            pb.take_stdout(),
            pb.take_stderr(),
            pb.exit_code(),
        )
    }
}

/// On-ramp powerbox **with the §22 `Jit` capability granted** — for the self-hosted JACL
/// compiler-guest (`jacl_compiler.temen`), which expands macros in-guest by compiling each macro body
/// with `vm_jit_compile_linked` and running it with `vm_jit_invoke2`. This now delegates to
/// [`onramp_exec`], which grants the `Jit` cap conditionally (any guest importing `vm_jit_*`).
pub fn onramp_jit_exec(m: &temen_ir::Module, stdin: &[u8]) -> PbOutcome {
    onramp_exec(m, stdin)
}

/// Run `m`'s function 0 under the **POSIX personality** (POSIX.md / STAGE1.md) on `temen-runtime`:
/// binds manifest imports (`read`/`write`/`open`/… or `__px_*`) to the POSIX personality by name
/// and fails closed (`STATUS_UNSUPPORTED`) on any non-POSIX required import.
pub fn onramp_posix_exec(m: &temen_ir::Module, stdin: &[u8]) -> PbOutcome {
    if onramp_check(m).is_err() {
        return PbOutcome::refused(STATUS_UNSUPPORTED);
    }
    let Ok(eng) = temen_runtime::compile_bytecode(m) else {
        return PbOutcome::refused(STATUS_UNSUPPORTED);
    };
    let win = m.memory.map_or(0, |mc| 1u64 << mc.size_log2);
    let heap_base = win.saturating_sub(64 << 10);
    let posix = temen_posix::Posix::new_runtime(heap_base, win, stdin.to_vec());
    let mut rules = Vec::with_capacity(m.imports.len());
    for im in &m.imports {
        let resolved =
            temen_posix::resolve(&im.name).or_else(|| temen_posix::resolve_import(&im.name));
        if let Some(rc) = resolved {
            rules.push(Some(temen_runtime::ImportSlotRule::NamedOp {
                grant_name: "posix".to_string(),
                op: rc.op,
            }));
        } else if im.mode == temen_ir::ImportMode::Required {
            return PbOutcome::refused(STATUS_UNSUPPORTED);
        } else {
            rules.push(None);
        }
    }
    let mut cfg = temen_runtime::RunConfig {
        import_slot_rules: rules,
        ..run_config(DEFAULT_FUEL)
    };
    posix.configure_run(&mut cfg);
    let out = temen_runtime::run(eng, 0, &[], cfg);
    PbOutcome::from_runtime(Some(m), out, posix.stdout(), posix.stderr(), None)
}

/// Run the **real GNU bash** binary (#802 / #1080) in the browser: the whole-program bash module the
/// `demos/bash` on-ramp produces, on the bytecode engine, under the POSIX personality — the playground
/// twin of `demos/bash`'s native `bash_probe`/capstone. `argv` is the command line (e.g. `["bash",
/// "-c", "echo hi"]`); `stdin` seeds the personality's `read(0, …)`.
///
/// bash is unlike the bespoke `temen-posix` shell ([`onramp_posix_exec`]) in three ways this entry
/// handles:
///   1. **argv, not stdin.** bash's synthesized `_start` parses `argc`/`argv` from the powerbox args
///      buffer — so the `{argc,envc}`-prefixed blob is seeded at [`temen_ir::module_args_base`] via
///      `init_mem` (the browser twin of `temen-run`'s `build_args_blob`; the `pg_setup` shape).
///   2. **bash brings its own `malloc`.** Its single manifest import is `vm_map` (`AddressSpace` op 0);
///      the personality is granted heap `0,0` (serves *no* heap — the `bash_probe` "heap 0,0"), and
///      `vm_map` binds to a growable [`Host::grant_memory`] cap so `malloc` grows into the reserved
///      tail. Hence the **reserved-window** engine ([`bytecode::compile_and_run_capture_reserved_with_host`]).
///   3. **the personality is reached by name.** bash has no POSIX manifest imports — its shim band 0
///      resolves the personality through `__vm_cap_resolve("posix")`, so the grant is registered under
///      the name `"posix"` (the `run_with_caps(&[("posix", …)])` name), and it owns bash's fd 1/2 —
///      its captured stdout/stderr is the run's output.
///
/// The `.temen` module itself is a **build-at-deploy asset** (GPLv3 — never vendored; see #1080), so
/// this entry takes the decoded module the caller loaded; there is no committed bash fixture.
pub fn bash_exec(m: &temen_ir::Module, argv: &[&[u8]], stdin: &[u8]) -> PbOutcome {
    bash_exec_with(m, argv, stdin, &[])
}

/// As [`bash_exec`], plus a **`/bin` registry** of external commands `(path, module)` — each granted as
/// a `Module` and registered as a filesystem executable so `fork → execve("/bin/<cmd>")` resolves to a
/// separate compiled child (the `bash_probe` `BASH_PROBE_BIN` shape; coreutils staging is #1080 slice
/// 2). With none registered, an external command reports `not found` and the shell keeps going.
pub fn bash_exec_with(
    m: &temen_ir::Module,
    argv: &[&[u8]],
    stdin: &[u8],
    bins: &[(&str, &temen_ir::Module)],
) -> PbOutcome {
    let Ok(eng) = temen_runtime::compile_bytecode(m) else {
        return PbOutcome::refused(STATUS_UNSUPPORTED);
    };
    let commands: Vec<(temen_runtime::Engine, Vec<&str>)> = bins
        .iter()
        .filter_map(|&(path, cm)| {
            temen_runtime::compile_bytecode(cm)
                .ok()
                .map(|e| (e, vec![path]))
        })
        .collect();
    bash_run_over_engine(m, eng, argv, stdin, &commands)
}

/// #1145 — the **mask domain** (`1 << N` bytes) a browser bash window runs in. `bash.temen` declares a
/// 2 MiB window and grows its heap only a little past it (observed ~2.06 MiB), and coreutil twins are
/// smaller — so a bounded reservation, unlike the 128 GiB [`temen_ir::DEFAULT_RESERVED_LOG2`], lets the
/// engine back the window cleanly on wasm while keeping 32 MiB of headroom.
const BASH_RESERVED_LOG2: u8 = 25;

/// #1144 — the run + outcome mapping of [`bash_exec_with`] over an **already-compiled** (cached)
/// `temen-runtime::Engine`: shared by uncached `bash_exec_with` and cross-Run-cached `temen_run_bash`.
fn bash_run_over_engine(
    m: &temen_ir::Module,
    eng: temen_runtime::Engine,
    argv: &[&[u8]],
    stdin: &[u8],
    commands: &[(temen_runtime::Engine, Vec<&str>)],
) -> PbOutcome {
    let env = bash_env(false);
    let Some((cfg, posix)) =
        posix_runtime_build(m, &eng, argv, &env, stdin, commands, false, false)
    else {
        return PbOutcome::refused(STATUS_UNSUPPORTED);
    };
    let out = temen_runtime::run(eng, 0, &[], cfg);
    PbOutcome::from_runtime(Some(m), out, posix.stdout(), posix.stderr(), None)
}

/// #1144 — a cross-Run **program cache** slot: the decoded, verified `Module` + its cached
/// `temen-runtime::Engine` (and legacy `Arc<Compiled>` / outlined pair for wasm-JIT tier-up),
/// keyed by a cheap content hash of the module bytes ([`module_key`]).
struct ProgramCache {
    key: u64,
    /// Decoded, verified module shared across runs.
    module: std::sync::Arc<temen_ir::Module>,
    /// Cached `temen-runtime` bytecode [`Engine`], compiled on the first runtime run.
    rt_engine: std::sync::OnceLock<Option<temen_runtime::Engine>>,
    /// Its root on the pump (#1414 S4-3b): the module with its cap calls outlined — the one module both
    /// tiers number functions in — and that module's compiled [`Engine`], made on the first emitted run.
    outlined: std::sync::OnceLock<Option<Outlined>>,
}

/// A module with its cap calls outlined, and its compiled `temen-runtime` [`Engine`].
type Outlined = (std::sync::Arc<temen_ir::Module>, temen_runtime::Engine);
static mut BASH_PROGRAM: Option<ProgramCache> = None;
static mut CHIBICC_PROGRAM: Option<ProgramCache> = None;

/// A cheap content key for module bytes: FNV-1a over the length plus the first and last 4 KiB.
/// Distinct committed `.temen` assets differ in length or head/tail, so this keys a cache without
/// hashing the whole module on every Run; a rebuilt asset changes the key.
fn module_key(bytes: &[u8]) -> u64 {
    let mut h = 0xcbf29ce4_84222325u64;
    let mut mix = |b: u8| h = (h ^ b as u64).wrapping_mul(0x1000_0001b3);
    for &b in &(bytes.len() as u64).to_le_bytes() {
        mix(b);
    }
    let n = bytes.len();
    let head = &bytes[..n.min(4096)];
    let tail = &bytes[n.saturating_sub(4096)..];
    for &b in head.iter().chain(tail) {
        mix(b);
    }
    h
}

/// Decode and verify `bytes` into `slot` ([`ProgramCache`]), or reuse what the slot holds when the
/// content key matches. Fails with the status the uncached path would set: a module that doesn't
/// decode ([`STATUS_DECODE_ERR`]) or doesn't verify ([`STATUS_VERIFY_ERR`]); the slot keeps what it
/// held. Returns a borrow of the static slot (valid until the next miss refills it — single-threaded,
/// one Run at a time).
fn cached_module(
    slot: &'static mut Option<ProgramCache>,
    bytes: &[u8],
) -> Result<&'static ProgramCache, i32> {
    let key = module_key(bytes);
    if slot.as_ref().map(|c| c.key) != Some(key) {
        let m = temen_encode::decode_module(bytes).map_err(|_| STATUS_DECODE_ERR)?;
        temen_verify::verify_module(&m).map_err(|_| STATUS_VERIFY_ERR)?;
        *slot = Some(ProgramCache {
            key,
            module: std::sync::Arc::new(m),
            rt_engine: std::sync::OnceLock::new(),
            outlined: std::sync::OnceLock::new(),
        });
    }
    slot.as_ref().ok_or(STATUS_UNSUPPORTED)
}

/// [`cached_module`] and its `temen-runtime` bytecode [`Engine`], compiled on first use.
fn cached_rt_program(
    slot: &'static mut Option<ProgramCache>,
    bytes: &[u8],
) -> Result<(&'static temen_ir::Module, temen_runtime::Engine), i32> {
    let c = cached_module(slot, bytes)?;
    let eng = c
        .rt_engine
        .get_or_init(|| temen_runtime::compile_bytecode(&c.module).ok())
        .clone()
        .ok_or(STATUS_UNSUPPORTED)?;
    Ok((&*c.module, eng))
}

/// #1414 S4-3b — open a pump run of `c`'s program over the memfs `image` with `argv`, its root offered
/// whole as a leaf (over a shared memory when `shared`, as [`temen_coop_open`]'s): the emitted twin of
/// [`onramp_fs_run`], whose powerbox it builds ([`pg_runtime_setup`]). The slot keeps the outlined
/// module and its compiled [`Engine`], and the leaf's emit is kept by its digest (#2087), so a later
/// Run builds only the powerbox, the window and the schedule. Returns `0`, else a negative `STATUS_*`
/// (also in [`LAST_STATUS`]): [`STATUS_UNSUPPORTED`] when the emitter declines the root, and the page
/// then compiles on the interpreter.
fn coop_open_fs(c: &'static ProgramCache, image: &[u8], argv: &[&[u8]], shared: bool) -> i32 {
    let set = |s: i32| unsafe { LAST_STATUS = s };
    temen_coop_close();
    let outlined = c.outlined.get_or_init(|| {
        let mut m = temen_ir::Module::clone(&c.module);
        temen_wasm_jit::outline_cap_calls(&mut m);
        let eng = temen_runtime::compile_bytecode(&m).ok()?;
        Some((std::sync::Arc::new(m), eng))
    });
    let Some((m, eng)) = outlined else {
        set(STATUS_UNSUPPORTED);
        return -STATUS_UNSUPPORTED;
    };
    let (mut cfg, pb, fs) = match pg_runtime_setup(m, eng, image, argv, &[]) {
        Ok(setup) => setup,
        Err(status) => {
            set(status);
            return -status;
        }
    };
    // A growable window, as `temen_coop_open`'s (#1312): a `vm_map` grows it past its first size, in
    // a memory of its own where the agent can make one ([`root_window`]).
    let declared = m.memory.map_or(0, |mc| mc.size_log2);
    let Some(back) = root_window(1u64 << JIT_RUN_WIN_LOG2.max(declared)) else {
        set(STATUS_UNSUPPORTED);
        return -STATUS_UNSUPPORTED;
    };
    cfg.limits.fuel = u64::MAX;
    cfg.reserved_size_log2 = Some(temen_ir::DEFAULT_RESERVED_LOG2);
    cfg.external_region = Some(back.clone());
    let leaves = Programs::default();
    let tierup = temen_runtime::TierUpConfig {
        root_fallback: None,
        root: temen_runtime::ProgramEmit::default(),
        leaf: Some(leaf_emitter(leaves.clone(), false, shared)),
        modules: Some(module_emitter(leaves.clone(), shared, false)),
    };
    let run = temen_runtime::CoopPump::new_with_tierup(eng.clone(), 0, &[], cfg, tierup);
    let leaf = leaves
        .lock()
        .is_ok_and(|l| matches!(l.get(&0), Some(Some(_))));
    match run {
        Ok(run) if leaf => {
            install_coop_session(CoopTierupRun {
                owner: Owner::Own(Some(back)),
                pb: Some(pb),
                vm_fs: Some(fs),
                programs: leaves,
                shared,
                ..CoopTierupRun::over(run)
            });
            set(STATUS_OK);
            0
        }
        Ok(_) => {
            set(STATUS_UNSUPPORTED);
            -STATUS_UNSUPPORTED
        }
        Err(_) => {
            set(STATUS_TRAP);
            -STATUS_TRAP
        }
    }
}

/// The bash card's [`cached_rt_program`] slot.
fn cached_bash_engine(
    bytes: &[u8],
) -> Result<(&'static temen_ir::Module, temen_runtime::Engine), i32> {
    // SAFETY: single-threaded wasm; the slot is touched only here and only while no run borrows it.
    cached_rt_program(
        unsafe { &mut *core::ptr::addr_of_mut!(BASH_PROGRAM) },
        bytes,
    )
}

/// The chibicc slot, which the C card and the self-host card share on both tiers: decoded and
/// verified once ([`cached_module`]), its `temen-runtime` engine compiled on first run.
fn chibicc_slot() -> &'static mut Option<ProgramCache> {
    // SAFETY: single-threaded wasm; the slot is touched only by the chibicc entries, one at a time,
    // and only while no run borrows it.
    unsafe { &mut *core::ptr::addr_of_mut!(CHIBICC_PROGRAM) }
}

/// Build a `temen-runtime` [`RunConfig`] for a POSIX process (bash one-shot, interactive session,
/// and coop suspend/resume session — Invariant 15). Validates manifest imports via
/// [`temen_runtime::validate_imports`] and publishes `last_notes` on refusal.
#[allow(clippy::too_many_arguments)]
fn posix_runtime_build(
    m: &temen_ir::Module,
    eng: &temen_runtime::Engine,
    argv: &[&[u8]],
    env: &[(&str, &str)],
    stdin: &[u8],
    commands: &[(temen_runtime::Engine, Vec<&str>)],
    interactive: bool,
    loader: bool,
) -> Option<(temen_runtime::RunConfig, temen_posix::Posix)> {
    if onramp_check(m).is_err() {
        return None;
    }
    let uses_vm_map = m.imports.is_empty() || m.imports.iter().any(|im| im.name == "vm_map");
    let (heap_base, heap_end) = if uses_vm_map {
        (0, 0)
    } else {
        let win = m.memory.map_or(0, |mc| 1u64 << mc.size_log2);
        (win.saturating_sub(64 << 10), win)
    };
    let posix = temen_posix::Posix::new_runtime(heap_base, heap_end, stdin.to_vec());
    if interactive {
        posix.enable_terminal_runtime();
    }
    for &(name, value) in env {
        posix.set_env(name, value);
    }
    let env_strs: Vec<String> = env.iter().map(|(k, v)| format!("{k}={v}")).collect();
    let env_slices: Vec<&[u8]> = env_strs.iter().map(|e| e.as_bytes()).collect();
    let args_blob = temen_ir::write_args_blob(argv, &env_slices);

    let mut initial_grants = vec![temen_runtime::InitialGrant {
        name: "memory".to_string(),
        kind: temen_runtime::GrantKind::AddressSpace {
            base: 0,
            size: u64::MAX,
        },
    }];
    if loader {
        initial_grants.push(temen_runtime::InitialGrant {
            name: "loader".to_string(),
            kind: temen_runtime::GrantKind::ModuleLoader,
        });
    }
    // Grant each executable module once in `initial_grants` and register its packed handle so both
    // `OP_EXEC_RESOLVE` + `CAP_SELF` op 14 (`exec_module`, used by GNU bash's `posix_libc/exec.c`)
    // and direct `OP_EXECVE` resolve the same handle (Invariant 15).
    for (cmd_eng, paths) in commands {
        let slot = initial_grants.len() as u32;
        let handle = temen_ir::handles::pack(slot, 1);
        let win_log2 = cmd_eng.memory_size_log2().unwrap_or(0);
        initial_grants.push(temen_runtime::InitialGrant {
            name: String::new(),
            kind: temen_runtime::GrantKind::Module(cmd_eng.clone()),
        });
        for path in paths {
            posix.register_executable(path, handle, win_log2);
        }
    }
    // Bind POSIX manifest imports (`read`/`write`/`open`/… or `__px_*`) when present, leaving
    // non-POSIX imports (`vm_map`, `loader`, …) as `None` so `validate_imports` binds them against
    // `initial_grants` (Invariant 15).
    let import_slot_rules: Vec<Option<temen_runtime::ImportSlotRule>> = if m.imports.is_empty() {
        Vec::new()
    } else {
        m.imports
            .iter()
            .map(|im| {
                temen_posix::resolve(&im.name)
                    .or_else(|| temen_posix::resolve_import(&im.name))
                    .map(|rc| temen_runtime::ImportSlotRule::NamedOp {
                        grant_name: "posix".to_string(),
                        op: rc.op,
                    })
            })
            .collect()
    };
    let mut cfg = temen_runtime::RunConfig {
        initial_grants,
        grant_aliases: vec![("addrspace".to_string(), "memory".to_string())],
        import_slot_rules,
        reserved_size_log2: Some(BASH_RESERVED_LOG2),
        args_blob: Some(args_blob),
        ..run_config(DEFAULT_FUEL)
    };
    posix.configure_run(&mut cfg);
    if let Err(missing) = temen_runtime::validate_imports(eng, &cfg) {
        set_last_notes(vec![format!(
            "refused the run: no grant satisfies its import `{missing}`"
        )]);
        return None;
    }
    Some((cfg, posix))
}

/// bash's environment: `PATH=/bin` resolves an external command (`seq` → `/bin/seq`) for fork →
/// execve, `HOME=/` is the conventional minimum (the `bash_probe` env). An interactive session adds
/// its prompt (bash prints PS1 on fd 2 between commands) and the #1496 terminal description:
/// readline runs its real redisplay against the personality's fixed termcap entry (80×24, no
/// auto-margin — the CSI subset the playground pane renders).
fn bash_env(interactive: bool) -> Vec<(&'static str, &'static str)> {
    let mut env = vec![("PATH", "/bin"), ("HOME", "/")];
    if interactive {
        env.extend([
            ("PS1", "$ "),
            ("TERM", temen_posix::TERM_NAME),
            ("TERMCAP", temen_posix::TERMCAP_ENTRY),
        ]);
    }
    env
}

/// Run the **`temen-posix` shell** (STAGE1.md; `crates/temen/tests/c_shell.rs`) — a real command
/// interpreter compiled by chibicc onto the personality — with `stdin` as the script. This is the
/// playground's shell card: the same module bytes the differential test runs, executed in the browser.
///
/// Runs on the **bytecode** engine ([`bytecode::compile_and_run_with_host`]) — the browser's
/// single-threaded, wasm-safe interpreter tier. (The tree-walk `drive` uses OS worker threads + a wall
/// clock, neither of which exists under `wasm32-unknown-unknown`, so it can't run in the browser.) The
/// shell *statically* carries `Instantiator`/`SharedRegion` call.cap calls (its external-command / ring
/// paths), but the sequential Stage-0 surface never **executes** them — with no commands registered,
/// `exec_lookup` misses and pipelines fall back to the in-window memfs — so the module runs cleanly;
/// only the *reserved-window* bytecode entry statically refuses such modules, and this plain entry does
/// not. Cross-checked against the tree-walk/JIT oracle by `crates/temen/tests/c_shell.rs`'s bytecode arm.
///
/// Grants match the differential's setup and order so the shell's `cap.self` reflection discovers the
/// same interfaces: a forwardable `stdout` `Stream`, an `Instantiator` + `AddressSpace` over the whole
/// window (inert this slice — see above), and the POSIX personality itself (its captured stdout is the
/// shell's output). The personality heap is the top 64 KiB (the shell never `malloc`s).
pub fn posix_shell_exec(m: &temen_ir::Module, stdin: &[u8]) -> PbOutcome {
    posix_shell_exec_with(m, stdin, &[])
}

/// As [`posix_shell_exec`], plus a **PATH registry** of external commands `(name, module)` — each
/// granted as a `Module` and registered so an unknown command name in the script is `exec`'d as a
/// separate compiled child (op 13, STAGE1.md §5) instead of `<cmd>: not found`. Registering the
/// `__stage` ring-filter runner here is what makes `cat f | sort | uniq`-style pipelines take the
/// **concurrent ring path** (op 11 + `SharedRegion` + futex) rather than sequential memfs staging.
/// Grant order + the shared-stdout unification mirror `c_shell.rs`'s `setup` exactly, so a run here
/// discovers the same handles as the byte-checked differential and its output (shell builtins + child
/// stages) lands in one captured stdout.
struct ShellStreamCap {
    posix: temen_posix::Posix,
    in_fifo: std::sync::Arc<std::sync::Mutex<std::collections::VecDeque<u8>>>,
}

impl temen_runtime::CapHandler for ShellStreamCap {
    fn call(
        &self,
        _domain: temen_kernel::DomainId,
        _ctx: temen_kernel::ContextId,
        handle: i32,
        _type_id: u32,
        op: u32,
        args: &[i64],
        mem: Option<&dyn temen_kernel::GuestMem>,
    ) -> temen_kernel::CapOutcome {
        match (handle, op) {
            (1, 1) => {
                let Some(m) = mem else {
                    return temen_kernel::CapOutcome::Ready(vec![temen_ir::errno::EFAULT]);
                };
                let ptr = args.first().copied().unwrap_or(0) as u64;
                let len = args.get(1).copied().unwrap_or(0).max(0) as usize;
                let mut buf = vec![0u8; len];
                if len > 0 && m.read_bytes(ptr, &mut buf).is_err() {
                    return temen_kernel::CapOutcome::Ready(vec![temen_ir::errno::EFAULT]);
                }
                self.posix.push_stdout(&buf);
                temen_kernel::CapOutcome::Ready(vec![len as i64])
            }
            (2, 0) => {
                let Some(m) = mem else {
                    return temen_kernel::CapOutcome::Ready(vec![temen_ir::errno::EFAULT]);
                };
                let ptr = args.first().copied().unwrap_or(0) as u64;
                let cap = args.get(1).copied().unwrap_or(0).max(0) as usize;
                let mut fifo = self.in_fifo.lock().unwrap_or_else(|e| e.into_inner());
                let n = cap.min(fifo.len());
                let chunk: Vec<u8> = fifo.drain(..n).collect();
                drop(fifo);
                if !chunk.is_empty() && m.write_bytes(ptr, &chunk).is_err() {
                    return temen_kernel::CapOutcome::Ready(vec![temen_ir::errno::EFAULT]);
                }
                temen_kernel::CapOutcome::Ready(vec![n as i64])
            }
            (_, 2) => temen_kernel::CapOutcome::Ready(vec![0]),
            _ => temen_kernel::CapOutcome::Trap(temen_kernel::Trap::CapFault),
        }
    }
}

/// Build the shared `(RunConfig, Posix)` for the `temen-posix` shell (`STAGE1.md`, `#2376`),
/// used by both [`posix_shell_exec_with`] / [`temen_run_shell`] and [`temen_par_powerbox_shell`]
/// (Invariant #15).
pub fn posix_shell_build(
    m: &temen_ir::Module,
    stdin: &[u8],
    cmds: &[(&str, &temen_ir::Module)],
) -> (temen_runtime::RunConfig, temen_posix::Posix) {
    let win = m.memory.map_or(0, |mc| 1u64 << mc.size_log2);
    let in_fifo = std::sync::Arc::new(std::sync::Mutex::new(std::collections::VecDeque::new()));
    // Grant order mirrors `c_shell.rs`'s `setup`: stdout Stream (0), stdin Stream (1),
    // Instantiator (2), AddressSpace (3), Budget (4), command Modules (5..), then POSIX personality.
    let mut initial_grants = vec![
        temen_runtime::InitialGrant {
            name: "stdout".to_string(),
            kind: temen_runtime::GrantKind::Host {
                type_id: temen_ir::cap_id::STREAM,
                inner_handle: 1,
            },
        },
        temen_runtime::InitialGrant {
            name: "stdin".to_string(),
            kind: temen_runtime::GrantKind::Host {
                type_id: temen_ir::cap_id::STREAM,
                inner_handle: 2,
            },
        },
        temen_runtime::InitialGrant {
            name: "instantiator".to_string(),
            kind: temen_runtime::GrantKind::Instantiator,
        },
        temen_runtime::InitialGrant {
            name: "addrspace".to_string(),
            kind: temen_runtime::GrantKind::AddressSpace { base: 0, size: win },
        },
        temen_runtime::InitialGrant {
            name: "budget".to_string(),
            kind: temen_runtime::GrantKind::BudgetLimits(temen_kernel::Limits {
                mem: 4 << 20,
                ..temen_kernel::Limits::default()
            }),
        },
    ];
    let out_h = temen_ir::handles::pack(0, 1);
    let in_h = temen_ir::handles::pack(1, 1);
    let mut cmd_handles: Vec<(&str, i32, u8)> = Vec::with_capacity(cmds.len());
    for (n, cm) in cmds {
        if let Ok(cmd_eng) = temen_runtime::compile_bytecode(cm) {
            let slot = initial_grants.len() as u32;
            initial_grants.push(temen_runtime::InitialGrant {
                name: String::new(),
                kind: temen_runtime::GrantKind::Module(cmd_eng),
            });
            cmd_handles.push((
                *n,
                temen_ir::handles::pack(slot, 1),
                cm.memory.map_or(0, |mm| mm.size_log2),
            ));
        }
    }
    let heap_base = win.saturating_sub(64 << 10);
    let posix = temen_posix::Posix::new_runtime(heap_base, win, stdin.to_vec());
    let stream_cap: std::sync::Arc<dyn temen_runtime::CapHandler> =
        std::sync::Arc::new(ShellStreamCap {
            posix: posix.clone(),
            in_fifo: std::sync::Arc::clone(&in_fifo),
        });
    posix.set_exec_stdout(out_h);
    posix.set_exec_stdin(in_h, in_fifo);
    for (n, h, wl) in &cmd_handles {
        posix.register_command(n, *h, *wl);
    }
    let mut cfg = temen_runtime::RunConfig {
        caps: stream_cap,
        initial_grants,
        ..run_config(200_000_000)
    };
    posix.configure_run(&mut cfg);
    (cfg, posix)
}

pub fn posix_shell_exec_with(
    m: &temen_ir::Module,
    stdin: &[u8],
    cmds: &[(&str, &temen_ir::Module)],
) -> PbOutcome {
    let Ok(eng) = temen_runtime::compile_bytecode(m) else {
        return PbOutcome::refused(STATUS_UNSUPPORTED);
    };
    let (cfg, posix) = posix_shell_build(m, stdin, cmds);
    let out = temen_runtime::run(eng, 0, &[], cfg);
    PbOutcome::from_runtime(Some(m), out, posix.stdout(), posix.stderr(), None)
}

/// Build the §3e powerbox args blob — `{ argc:u32-LE, envc:u32-LE }` then packed NUL-terminated
/// strings — for seeding at `POWERBOX_ARGS_BASE` (the browser twin of `temen-run`'s `build_args_blob`,
/// no env). The on-ramp `_start` parses it into `argc`/`argv`.
pub(crate) fn pg_args_blob(argv: &[&[u8]]) -> Vec<u8> {
    // The shared powerbox args-buffer layout (#912); the Postgres on-ramp passes no environment.
    temen_ir::write_args_blob(argv, &[])
}

/// The window prefix that seeds an args blob where a `_start` reads it (a spawn record's args
/// payload, #1286, and an on-ramp run's environment, [`onramp_env_init`]): zeros up to
/// `module_args_base()`, then the blob verbatim. An empty payload seeds nothing.
pub(crate) fn args_init_mem_raw(blob: &[u8]) -> Vec<u8> {
    if blob.is_empty() {
        return Vec::new();
    }
    let base = temen_ir::module_args_base() as usize;
    let mut init_mem = vec![0u8; base + blob.len()];
    init_mem[base..].copy_from_slice(blob);
    init_mem
}

/// Shared `temen-runtime` Postgres / chibicc-the-guest powerbox setup (used by one-shot
/// [`onramp_fs_run`] / [`pg_exec`] and persistent [`PgSession`] — Invariant 15).
fn pg_runtime_setup(
    m: &temen_ir::Module,
    eng: &temen_runtime::Engine,
    image: &[u8],
    argv: &[&[u8]],
    stdin: &[u8],
) -> Result<
    (
        temen_runtime::RunConfig,
        std::sync::Arc<temen_runtime::StdPowerbox>,
        temen_fs::MemFsHandle,
    ),
    i32,
> {
    onramp_check(m).map_err(|_| STATUS_UNSUPPORTED)?;
    let (files, dirs) = temen_fs::decode_image(image).map_err(|_| STATUS_DECODE_ERR)?;
    let fs_handle = temen_fs::MemFsHandle::seeded(&files, &dirs);
    let pb = temen_runtime::StdPowerbox::new(stdin.to_vec());
    let mut router = temen_runtime::CapRouter::new();
    router
        .with_fallback(std::sync::Arc::clone(&pb) as std::sync::Arc<dyn temen_runtime::CapHandler>);
    router.route_handle(
        temen_ir::cap_id::GUEST_IMPL_BASE,
        ONRAMP_CAP_FS,
        fs_handle.cap_handler(),
    );
    let mut initial_grants = vec![
        temen_runtime::InitialGrant {
            name: "stdout".to_string(),
            kind: temen_runtime::GrantKind::Host {
                type_id: temen_ir::cap_id::STREAM,
                inner_handle: temen_runtime::STD_HANDLE_STDOUT,
            },
        },
        temen_runtime::InitialGrant {
            name: "stdin".to_string(),
            kind: temen_runtime::GrantKind::Host {
                type_id: temen_ir::cap_id::STREAM,
                inner_handle: temen_runtime::STD_HANDLE_STDIN,
            },
        },
        temen_runtime::InitialGrant {
            name: "exit".to_string(),
            kind: temen_runtime::GrantKind::Host {
                type_id: temen_ir::cap_id::EXIT,
                inner_handle: temen_runtime::STD_HANDLE_EXIT,
            },
        },
        temen_runtime::InitialGrant {
            name: "memory".to_string(),
            kind: temen_runtime::GrantKind::AddressSpace {
                base: 0,
                size: u64::MAX,
            },
        },
        temen_runtime::InitialGrant {
            name: "fs".to_string(),
            kind: temen_runtime::GrantKind::Host {
                type_id: temen_ir::cap_id::GUEST_IMPL_BASE,
                inner_handle: ONRAMP_CAP_FS,
            },
        },
    ];
    if m.imports.iter().any(|im| im.name == "stderr") {
        initial_grants.push(temen_runtime::InitialGrant {
            name: "stderr".to_string(),
            kind: temen_runtime::GrantKind::Host {
                type_id: temen_ir::cap_id::STREAM,
                inner_handle: temen_runtime::STD_HANDLE_STDERR,
            },
        });
    }
    if m.imports.iter().any(|im| im.name == "vm_fs") {
        router.route_handle(
            temen_ir::cap_id::GUEST_IMPL_BASE,
            ONRAMP_CAP_VM_FS,
            temen_fs::vm_fs_cap_handler(&fs_handle),
        );
        initial_grants.push(temen_runtime::InitialGrant {
            name: "vm_fs".to_string(),
            kind: temen_runtime::GrantKind::Host {
                type_id: temen_ir::cap_id::GUEST_IMPL_BASE,
                inner_handle: ONRAMP_CAP_VM_FS,
            },
        });
    }
    let mut cfg = temen_runtime::RunConfig {
        caps: std::sync::Arc::new(router),
        initial_grants,
        grant_aliases: vec![("addrspace".to_string(), "memory".to_string())],
        reserved_size_log2: Some(temen_ir::DEFAULT_RESERVED_LOG2),
        args_blob: Some(pg_args_blob(argv)),
        ..run_config(DEFAULT_FUEL)
    };
    pb.attach_domain_control(&mut cfg);
    if let Err(missing) = temen_runtime::validate_imports(eng, &cfg) {
        set_last_notes(vec![format!(
            "refused the run: no grant satisfies its import `{missing}`"
        )]);
        return Err(STATUS_UNSUPPORTED);
    }
    Ok((cfg, pb, fs_handle))
}

/// Run **PostgreSQL `--single`** in the wasm sandbox: mount the data-image `image` on the `fs` cap
/// (`temen_fs::MemFsHandle::seeded` — a real in-memory filesystem, no host fs), seed the `--single`
/// argv, and run the module's `_start` on `temen-runtime` (Postgres grows its heap through the
/// `memory` cap into the reserved tail). `stdin` is the SQL script; the backend's output comes back
/// on the captured `stdout`.
pub fn pg_exec(m: &temen_ir::Module, image: &[u8], stdin: &[u8]) -> PbOutcome {
    onramp_fs_exec(m, image, &PG_SINGLE_ARGV, stdin)
}

/// The Postgres `--single` argv (a slashed `argv[0]` so `find_my_exec` resolves).
const PG_SINGLE_ARGV: [&[u8]; 5] = [b"./postgres", b"--single", b"-D", b".", b"postgres"];

/// Generic on-ramp run with a seeded multi-file `fs` cap + caller-supplied `argv` — the shape
/// [`pg_exec`] (Postgres) and [`temen_run_onramp_fs`] (chibicc-the-guest) share. Mounts the memfs
/// `image` on the `fs` cap, seeds `argv` at `POWERBOX_ARGS_BASE`, feeds `stdin`, and runs `_start`
/// on `temen-runtime`.
pub fn onramp_fs_exec(
    m: &temen_ir::Module,
    image: &[u8],
    argv: &[&[u8]],
    stdin: &[u8],
) -> PbOutcome {
    onramp_fs_run(m, None, image, argv, stdin)
}

/// [`onramp_fs_exec`] over `m`'s already-compiled `temen-runtime::Engine` (from [`cached_rt_program`]),
/// or compiling it here when `eng` is `None`.
fn onramp_fs_run(
    m: &temen_ir::Module,
    eng: Option<temen_runtime::Engine>,
    image: &[u8],
    argv: &[&[u8]],
    stdin: &[u8],
) -> PbOutcome {
    let eng = match eng {
        Some(e) => e,
        None => match temen_runtime::compile_bytecode(m) {
            Ok(e) => e,
            Err(_) => return PbOutcome::refused(STATUS_UNSUPPORTED),
        },
    };
    let (cfg, pb, _fs) = match pg_runtime_setup(m, &eng, image, argv, stdin) {
        Ok(setup) => setup,
        Err(status) => return PbOutcome::refused(status),
    };
    let out = temen_runtime::run(eng, 0, &[], cfg);
    PbOutcome::from_runtime(
        Some(m),
        out,
        pb.take_stdout(),
        pb.take_stderr(),
        pb.exit_code(),
    )
}

/// **Boot Postgres in wasm.** Decode + verify the module at `[mod_ptr, mod_len)`, mount the data image
/// at `[img_ptr, img_len)` on the `fs` cap, feed the SQL at `[stdin_ptr, stdin_len)`, and run. Sets
/// [`temen_status`]/[`temen_exit_code`]; the backend's output is read back via `temen_stdout_ptr`/`_len`.
/// Returns the guest's `i64` result (`0` on any non-`OK`/`EXIT`). Driven by `browser/bench_pg.mjs`.
#[no_mangle]
pub extern "C" fn temen_run_pg(
    mod_ptr: *const u8,
    mod_len: usize,
    img_ptr: *const u8,
    img_len: usize,
    stdin_ptr: *const u8,
    stdin_len: usize,
) -> i64 {
    // SAFETY: the host guarantees each range is a live `temen_alloc`ation it just filled.
    let bytes = unsafe { core::slice::from_raw_parts(mod_ptr, mod_len) };
    let image = unsafe { core::slice::from_raw_parts(img_ptr, img_len) };
    let stdin: &[u8] = if stdin_ptr.is_null() || stdin_len == 0 {
        &[]
    } else {
        unsafe { core::slice::from_raw_parts(stdin_ptr, stdin_len) }
    };
    let m = match temen_encode::decode_module(bytes) {
        Ok(m) => m,
        Err(_) => return PbOutcome::refused(STATUS_DECODE_ERR).publish(),
    };
    if temen_verify::verify_module(&m).is_err() {
        return PbOutcome::refused(STATUS_VERIFY_ERR).publish();
    }
    pg_exec(&m, image, stdin).publish()
}

/// The built-in playground libc headers, seeded under `/include` for the C-compiler card (SELFHOST_C.md
/// §7). They are guest C — `printf`/`puts`/… format over the powerbox's ambient `write`, `str*`/`ctype`
/// are pure — whose bodies are prebuilt into the libc unit (`web/assets/pg_libc.temeno`, #1392); the heap
/// they declare (`malloc`/`free`/…) is the heap unit's (`web/assets/pg_heap.temeno`, #2172). A program
/// links both. Source: `browser/playground-include/`.
pub fn playground_include_files() -> Vec<(String, Vec<u8>)> {
    const HEADERS: &[(&str, &str)] = &[
        // The Temen capability surface for C (SharedRegion, the guest JIT, by-name handles) — the
        // frontend's own header, seeded verbatim so a card can `#include <temen.h>`.
        (
            "include/temen.h",
            include_str!("../../frontend/chibicc/include/temen.h"),
        ),
        (
            "include/stdio.h",
            include_str!("../playground-include/stdio.h"),
        ),
        // #1509: the §14 spawn helper (`vm_spawn`/`vm_join`/`vm_cap_of`) as `<temen/spawn.h>` — the
        // tree's `posix_libc/spawn.c` verbatim (one source), for the attenuation card.
        (
            "include/temen/spawn.h",
            include_str!("../../crates/temen-run/demos/posix_libc/spawn.c"),
        ),
        (
            "include/__pg_decls_only.h",
            include_str!("../playground-include/__pg_decls_only.h"),
        ),
        (
            "include/__pg_linkage.h",
            include_str!("../playground-include/__pg_linkage.h"),
        ),
        (
            "include/__pg_stdio_impl.h",
            include_str!("../playground-include/__pg_stdio_impl.h"),
        ),
        (
            "include/__pg_stdlib_impl.h",
            include_str!("../playground-include/__pg_stdlib_impl.h"),
        ),
        (
            "include/__pg_string_impl.h",
            include_str!("../playground-include/__pg_string_impl.h"),
        ),
        (
            "include/__pg_math_impl.h",
            include_str!("../playground-include/__pg_math_impl.h"),
        ),
        (
            "include/string.h",
            include_str!("../playground-include/string.h"),
        ),
        (
            "include/stdlib.h",
            include_str!("../playground-include/stdlib.h"),
        ),
        (
            "include/stdarg.h",
            include_str!("../playground-include/stdarg.h"),
        ),
        (
            "include/ctype.h",
            include_str!("../playground-include/ctype.h"),
        ),
        (
            "include/stdbool.h",
            include_str!("../playground-include/stdbool.h"),
        ),
        (
            "include/stdint.h",
            include_str!("../playground-include/stdint.h"),
        ),
        (
            "include/stddef.h",
            include_str!("../playground-include/stddef.h"),
        ),
        (
            "include/limits.h",
            include_str!("../playground-include/limits.h"),
        ),
        (
            "include/errno.h",
            include_str!("../playground-include/errno.h"),
        ),
        (
            "include/assert.h",
            include_str!("../playground-include/assert.h"),
        ),
        (
            "include/math.h",
            include_str!("../playground-include/math.h"),
        ),
        (
            "include/xmmintrin.h",
            include_str!("../playground-include/xmmintrin.h"),
        ),
        // The §12 threading layer (INTERACTIVE_EMBEDDING.md slice 9): pthreads + POSIX semaphores
        // over the VM's futex/atomics builtins. Seeded from the *frontend's* bundled copies —
        // one source of truth, since the guest chibicc lowers the same `__vm_*` builtins the
        // native frontend does.
        (
            "include/pthread.h",
            include_str!("../../frontend/chibicc/include/pthread.h"),
        ),
        (
            "include/semaphore.h",
            include_str!("../../frontend/chibicc/include/semaphore.h"),
        ),
        // C11 atomics (INTERACTIVE_EMBEDDING.md): the playground's own `<stdatomic.h>` maps the
        // atomic ops to the **real** VM atomic builtins (not plain `*p += v` like the frontend's
        // display header), so a lock-free `atomic_fetch_add` counter stays correct under any
        // interleaving — the "atomic counter survives chaos mode" lesson.
        (
            "include/stdatomic.h",
            include_str!("../playground-include/stdatomic.h"),
        ),
        // The system-header surface chibicc's *own* sources #include (SELFHOST_C.md §7, stage-2). Most
        // are thin stubs — the sandbox has no processes/globbing/wall-clock — present so `chibicc.h`
        // parses; `<time.h>` returns a fixed 1970 epoch (for the `__DATE__`/`__TIME__` macros), and the
        // fs syscalls (`open`/`read` in `<unistd.h>`) match `<stdio.h>`'s `fopen`/`fread`.
        (
            "include/stdnoreturn.h",
            include_str!("../playground-include/stdnoreturn.h"),
        ),
        (
            "include/strings.h",
            include_str!("../playground-include/strings.h"),
        ),
        (
            "include/glob.h",
            include_str!("../playground-include/glob.h"),
        ),
        (
            "include/libgen.h",
            include_str!("../playground-include/libgen.h"),
        ),
        (
            "include/unistd.h",
            include_str!("../playground-include/unistd.h"),
        ),
        // The `open` flags for the fs-cap syscalls `unistd.h` declares. Absent until c_interpret#28
        // cluster F: a program doing `#include <fcntl.h>` failed at the preprocessor, which read as a
        // capability gap and was a missing header.
        (
            "include/fcntl.h",
            include_str!("../playground-include/fcntl.h"),
        ),
        (
            "include/time.h",
            include_str!("../playground-include/time.h"),
        ),
        (
            "include/sys/stat.h",
            include_str!("../playground-include/sys/stat.h"),
        ),
        (
            "include/sys/types.h",
            include_str!("../playground-include/sys/types.h"),
        ),
        (
            "include/sys/wait.h",
            include_str!("../playground-include/sys/wait.h"),
        ),
        // Memory mapping (`mmap`/`munmap`): anonymous mappings come from the heap, file mappings
        // copy through the `vm_fs` memfs.
        (
            "include/sys/mman.h",
            include_str!("../playground-include/sys/mman.h"),
        ),
    ];
    HEADERS
        .iter()
        .map(|(k, v)| ((*k).to_string(), v.as_bytes().to_vec()))
        .collect()
}

/// The **libc unit's** translation unit (#1392): one source file that instantiates the seeded
/// headers' bodies, compiled once with `--emit-object` into a linkable unit a program unit links
/// against. The bodies are on by default, so this TU needs no flag; a *program* unit adds
/// [`PG_DECLS_ONLY_ARGV`] and sees prototypes only, which is what makes its compile ~12x cheaper.
pub fn playground_libc_tu() -> &'static str {
    include_str!("../playground-include/__pg_libc.c")
}

/// The chibicc flags that compile a *program* unit against libc **declarations only** (#1392) — it
/// force-includes the seeded `__pg_decls_only.h`, which defines `__PG_LIBC_DECLS_ONLY` before any
/// header is read. A header rather than a `-D`: the committed `chibicc.temen` asset predates `-D`.
pub const PG_DECLS_ONLY_ARGV: &[&[u8]] = &[b"-include", b"__pg_decls_only.h"];

/// `flags` bit 0 on the chibicc card entries ([`temen_run_onramp_fs`], [`temen_coop_open_fs`]):
/// emit chibicc's `-g` **debug section**. Off by default — the `debug.*` waist is ~a third of the
/// emitted IR, so a clean run compiles far less; set it only when the user opts into source-level
/// debugging (the DAP panel maps C `file:line`/locals through it).
pub const CHIBICC_DEBUG_INFO: i32 = 1;

/// `flags` bit 1 on the chibicc card entries: compile a **program unit** (#1392) rather than a whole
/// program — `--emit-object` against libc *declarations only* ([`PG_DECLS_ONLY_ARGV`]), to be linked
/// against the prebuilt libc and heap units (`web/assets/pg_libc.temeno`, `pg_heap.temeno`, resident
/// via [`temen_link_lib_open`]). The user's compile drops ~12x because it no longer carries the seeded
/// libc's bodies; the host then runs it with [`temen_link_run_libs`] or steps it with
/// [`temen_link_text_libs`] instead of `temen_parse`-ing the emitted text directly.
pub const CHIBICC_PROGRAM_UNIT: i32 = 2;

/// The chibicc card's argv (shared by the bytecode [`temen_run_onramp_fs`] and the JIT
/// [`temen_coop_open_fs`]), selected by `flags` — [`CHIBICC_DEBUG_INFO`] and
/// [`CHIBICC_PROGRAM_UNIT`].
///
/// `--data-page 65536`: the compiled program runs in the browser (64 KiB wasm host page), so its
/// read-only globals must not share a host page with writable data (D40). It stays on for a program
/// unit too — the linker page-aligns each unit's data, so the alignment survives the link.
fn chibicc_card_argv(flags: i32) -> Vec<&'static [u8]> {
    let mut argv: Vec<&'static [u8]> = vec![b"chibicc", b"--data-page", b"65536"];
    if flags & CHIBICC_PROGRAM_UNIT != 0 {
        argv.push(b"--emit-object");
        argv.extend_from_slice(PG_DECLS_ONLY_ARGV);
    }
    if flags & CHIBICC_DEBUG_INFO != 0 {
        argv.push(b"-g");
    }
    argv.push(b"/in.c");
    argv
}

/// The **self-host** card's argv (SELFHOST_C.md §5): compile one of chibicc's *own* cc1 TUs to a
/// linkable **object** unit (`--emit-object`, `cc -c`), reading the TU + its full system-header closure
/// from the seeded memfs. Mirrors `guest_emit_object` in `crates/temen/tests/c_link.rs` — relative `-I`s
/// (the fs cap refuses absolute paths), the self-host prelude force-included (chibicc's parser can't
/// ingest modern glibc's ISO-C23 `strtoul`/… redirects), output to stdout (no out arg). `tu` is the
/// memfs-relative input path (e.g. `frontend/chibicc/hashmap.c`). Borrows `tu`; caller keeps it alive.
fn chibicc_selfhost_argv(tu: &[u8], debug_info: bool) -> Vec<&[u8]> {
    // No `--data-page`: an emit-object *unit* is relinked (the linker page-aligns each unit's data, D40),
    // so the object stays canonical — byte-identical to the proven native path (`c_link.rs`, which passes
    // no data-page), which is what the CI gate diffs against.
    let mut argv: Vec<&[u8]> = vec![
        b"chibicc",
        b"--emit-object",
        b"-include",
        b"crates/temen-run/demos/chibicc_selfhost/selfhost_prelude.h",
        b"-Ifrontend/chibicc",
        b"-Ifrontend/chibicc/include",
        b"-Iusr/include/x86_64-linux-gnu",
        b"-Iusr/include",
    ];
    if debug_info {
        argv.push(b"-g");
    }
    argv.push(tu);
    argv
}

/// Assemble the chibicc card's memfs image: the user's source `src` at `in.c`, the built-in playground
/// libc headers under `include/` ([`playground_include_files`]), plus any caller headers from the
/// optional `encode_image` blob at `[img_ptr, img_len)` (which win on a key clash). Shared by the
/// bytecode and JIT card entries so both seed an identical filesystem. `Err(STATUS_DECODE_ERR)` if the
/// caller image doesn't decode.
fn chibicc_card_image(img_ptr: *const u8, img_len: usize, src: &[u8]) -> Result<Vec<u8>, i32> {
    // The guest maps the absolute `/in.c`/`/include/*` back to these cap-relative keys (`in.c`,
    // `include/…`); chibicc's fixed `/include` search path resolves the headers.
    let (mut files, mut dirs) = if img_len == 0 {
        (Vec::new(), Vec::new())
    } else {
        // SAFETY: the host guarantees `[img_ptr, img_len)` is a live allocation it just filled.
        let image = unsafe { core::slice::from_raw_parts(img_ptr, img_len) };
        temen_fs::decode_image(image).map_err(|_| STATUS_DECODE_ERR)?
    };
    // Seed the built-in playground libc headers under `/include` so a compiled program can
    // `#include <stdio.h>` etc. — a caller-supplied image (same key) takes precedence.
    for (key, bytes) in playground_include_files() {
        if !files.iter().any(|(k, _)| *k == key) {
            files.push((key, bytes));
        }
    }
    if !dirs.iter().any(|d| d == "include") {
        dirs.push("include".to_string());
    }
    // The seeded headers include `sys/*.h` (the stage-2 system-header stubs) and `temen/spawn.h`, so
    // register both subdirectories.
    for sub in ["include/sys", "include/temen"] {
        if !dirs.iter().any(|d| d == sub) {
            dirs.push(sub.to_string());
        }
    }
    // Split the editor buffer into a **multi-file** project: the compile targets `/in.c` (the text
    // before the first marker), and each `//// file: NAME` marker seeds a sibling file the entry can
    // `#include "NAME"` (chibicc resolves quote-includes against the source's own directory, `/`). No
    // marker ⇒ the whole buffer is `/in.c`, exactly as before. Any `NAME` with a `/` seeds under that
    // directory (its parent dirs are registered so the memfs can hold it).
    for (key, bytes) in split_multifile_source(src) {
        if let Some((dir, _)) = key.rsplit_once('/') {
            // Register every ancestor directory of a nested file (e.g. `a/b/c.h` → `a`, `a/b`).
            let mut acc = String::new();
            for seg in dir.split('/') {
                if !acc.is_empty() {
                    acc.push('/');
                }
                acc.push_str(seg);
                if !dirs.contains(&acc) {
                    dirs.push(acc.clone());
                }
            }
        }
        // A seeded file wins over any same-key caller-image entry (the editor is the source of truth).
        files.retain(|(k, _)| *k != key);
        files.push((key, bytes));
    }
    Ok(temen_fs::encode_image(&files, &dirs))
}

/// Split a card editor buffer into memfs files on `//// file: NAME` marker lines. The text before the
/// first marker is the entry (`in.c`); each marker begins a new file `NAME` (a leading `/` is trimmed;
/// a `NAME` with slashes nests). No marker ⇒ a single `in.c` (the whole buffer). Used by both the
/// bytecode and JIT card entries so multi-file behaves identically across tiers.
pub fn split_multifile_source(src: &[u8]) -> Vec<(String, Vec<u8>)> {
    // A line is a marker iff, ignoring leading whitespace, it is `////` followed by (optional space)
    // `file:` (case-insensitive) then a non-empty filename.
    fn marker_name(line: &str) -> Option<String> {
        let rest = line.trim_start().strip_prefix("////")?.trim_start();
        // Case-insensitive `file:` prefix.
        let after = rest.get(..5).filter(|p| p.eq_ignore_ascii_case("file:"))?;
        let _ = after;
        let name = rest[5..].trim().trim_start_matches('/').trim();
        if name.is_empty() {
            None
        } else {
            Some(name.to_string())
        }
    }

    let text = String::from_utf8_lossy(src);
    let mut files: Vec<(String, Vec<u8>)> = Vec::new();
    let mut cur_name = "in.c".to_string();
    let mut cur = String::new();
    for line in text.split_inclusive('\n') {
        if let Some(name) = marker_name(line.trim_end_matches('\n')) {
            files.push((cur_name, cur.into_bytes()));
            cur_name = name;
            cur = String::new();
        } else {
            cur.push_str(line);
        }
    }
    files.push((cur_name, cur.into_bytes()));
    files
}

/// **Run chibicc-the-guest to compile a C source** — the playground C-compiler demo (SELFHOST_C.md
/// §7 step 5). Decode + verify the compiler module at `[mod_ptr, mod_len)`, build an in-memory `fs`
/// mounting the user's source at `in.c` (the guest opens `/in.c`), the built-in playground libc
/// headers under `include/` ([`playground_include_files`] — `<stdio.h>` etc.), plus, if `img_len > 0`,
/// any caller headers from the `encode_image` blob at `[img_ptr, img_len)` (which win on a key clash).
/// Seeds `argv = ["chibicc", "/in.c"]` and runs (`flags` selects it — [`CHIBICC_DEBUG_INFO`] for `-g`,
/// [`CHIBICC_PROGRAM_UNIT`] for a linkable unit against libc declarations only). The emitted TEMEN-IR
/// **text** comes back on `temen_stdout_ptr`/`_len`, ready to hand to [`temen_parse`] → a runnable
/// module, or — for a program unit — to [`temen_link_run_libs`] / [`temen_link_text_libs`] against the
/// resident prebuilt libc and heap units. The seeded headers are
/// guest C compiled in on `#include`, so a `printf` program prints (over the powerbox's ambient
/// `write`) instead of trapping on an unresolved call. Sets [`temen_status`]/[`temen_exit_code`]; returns
/// the guest's `i64` result (`0` on any non-`OK`/`EXIT`).
#[no_mangle]
pub extern "C" fn temen_run_onramp_fs(
    mod_ptr: *const u8,
    mod_len: usize,
    img_ptr: *const u8,
    img_len: usize,
    src_ptr: *const u8,
    src_len: usize,
    flags: i32,
) -> i64 {
    // SAFETY: the host guarantees each range is a live `temen_alloc`ation it just filled.
    let bytes = unsafe { core::slice::from_raw_parts(mod_ptr, mod_len) };
    let src = unsafe { core::slice::from_raw_parts(src_ptr, src_len) };
    // #1144 — the compiler is the same `chibicc.temen` every Run: decode, verify and compile it once.
    let (m, eng) = match cached_rt_program(chibicc_slot(), bytes) {
        Ok(p) => p,
        Err(status) => return PbOutcome::refused(status).publish(),
    };
    let image = match chibicc_card_image(img_ptr, img_len, src) {
        Ok(image) => image,
        Err(status) => return PbOutcome::refused(status).publish(),
    };
    let argv = chibicc_card_argv(flags);
    onramp_fs_run(m, Some(eng), &image, &argv, &[]).publish()
}

/// **Self-host card — bytecode tier** (SELFHOST_C.md §7 step 5, the capstone). Run `chibicc.temen` in
/// `--emit-object` mode over one of chibicc's *own* cc1 TUs, seeded from `[img_ptr, img_len)` — the
/// committed closure image (`chibicc_selfhost.img`: the TU sources + their glibc header closure +
/// `selfhost_prelude.h`) — and emit that TU's linkable **object** unit as TEMEN-IR **text** on
/// `temen_stdout_ptr`/`_len`. `[tu_ptr, tu_len)` is the memfs-relative TU path. Unlike
/// [`temen_run_onramp_fs`] (which merges the playground libc + seeds `/in.c`), the image is passed
/// **raw** — the self-host closure is self-contained. The wasm-JIT twin is
/// [`temen_coop_open_selfhost_fs`]. Sets [`temen_status`]/[`temen_exit_code`]; returns the guest result.
#[no_mangle]
pub extern "C" fn temen_selfhost_emit_object_fs(
    mod_ptr: *const u8,
    mod_len: usize,
    img_ptr: *const u8,
    img_len: usize,
    tu_ptr: *const u8,
    tu_len: usize,
    debug_info: i32,
) -> i64 {
    // SAFETY: the host guarantees each range is a live `temen_alloc`ation it just filled.
    let bytes = unsafe { core::slice::from_raw_parts(mod_ptr, mod_len) };
    let image = unsafe { core::slice::from_raw_parts(img_ptr, img_len) };
    let tu = unsafe { core::slice::from_raw_parts(tu_ptr, tu_len) };
    // The C card's compiler slot (#1144): one decode, verify and compile across the card's TUs.
    let (m, eng) = match cached_rt_program(chibicc_slot(), bytes) {
        Ok(p) => p,
        Err(status) => return PbOutcome::refused(status).publish(),
    };
    let argv = chibicc_selfhost_argv(tu, debug_info != 0);
    onramp_fs_run(m, Some(eng), image, &argv, &[]).publish()
}

// ==== persistent interactive Postgres session (the browser console) ===============================
// `temen_run_pg` boots a *fresh* backend per call, runs the SQL to EOF, and lets it exit — every query
// pays the multi-second boot and loses all state. A `PgSession` keeps ONE backend alive on
// `temen-runtime::CoopPump`: boot to the `backend>` prompt once, then each query pushes SQL onto the
// blocking `StdPowerbox` stdin and resumes until it parks at the next read.

/// A live single-user Postgres backend suspended at a stdin read. Tracks how much of the backend's
/// cumulative stdout has already been handed back, so each query returns only its delta.
struct PgSession {
    run: temen_runtime::CoopPump,
    pb: std::sync::Arc<temen_runtime::StdPowerbox>,
    /// Bytes of the run's cumulative stdout already returned (delta cursor).
    stdout_pos: usize,
    /// The backend exited or trapped — no further queries are possible.
    ended: bool,
    /// Live handle onto the session's `mem_fs` data dir, so [`temen_pg_snapshot`] can serialize the
    /// current database (tables, WAL, catalogs) back out for the host to persist across reloads.
    fs_snap: temen_fs::MemFsHandle,
}

/// The one live session (single-threaded wasm ⇒ a plain static). `None` until [`temen_pg_open`].
static mut PG_SESSION: Option<PgSession> = None;

/// Drop the live session, if any.
fn pg_close_session() {
    // SAFETY: single-threaded wasm; exclusive access to the session static.
    unsafe { *core::ptr::addr_of_mut!(PG_SESSION) = None };
}

/// Publish a session call's report ([`PbOutcome::publish`]): `0` when the backend is ready for the
/// next query, else the negative status.
fn pg_report(out: PbOutcome) -> i32 {
    let status = out.report();
    if status == STATUS_OK {
        0
    } else {
        -status
    }
}

/// Run the backend to its next stop and report it. Parked at a stdin read, ready for the next query,
/// is [`STATUS_OK`]. Anything else ends the session; a backend that returns has exited, as one that
/// calls `exit` has (#2288), so an ended session never reads as ready.
fn pg_pump(s: &mut PgSession) -> i32 {
    let ev = pump_clockless(&mut s.run);
    let all_stdout = s.pb.stdout();
    let stdout = all_stdout.get(s.stdout_pos..).unwrap_or(&[]).to_vec();
    s.stdout_pos = all_stdout.len();
    match ev {
        temen_runtime::PumpStep::Done(out) => {
            s.ended = true;
            let mut pb_out =
                PbOutcome::from_runtime(None, out, stdout, Vec::new(), s.pb.exit_code());
            if pb_out.status == STATUS_OK {
                pb_out.status = STATUS_EXIT;
            }
            pg_report(pb_out)
        }
        _ => pg_report(PbOutcome {
            stdout,
            ..PbOutcome::refused(STATUS_OK)
        }),
    }
}

/// **Open a persistent Postgres session.** Decode + verify the module at `[mod_ptr, mod_len)`, mount the
/// data image at `[img_ptr, img_len)` on the `fs` cap, and boot `postgres --single` to its `backend>`
/// prompt — leaving it **suspended at the first stdin read** (blocking stdin) rather than running to
/// exit. Replaces any prior session. Sets [`temen_status`]; the banner + prompt land in `temen_stdout_*`.
/// Returns `0` on a ready backend, else the negative `STATUS_*`. Drive with [`temen_pg_query`], end with
/// [`temen_pg_close`].
#[no_mangle]
pub extern "C" fn temen_pg_open(
    mod_ptr: *const u8,
    mod_len: usize,
    img_ptr: *const u8,
    img_len: usize,
) -> i32 {
    pg_close_session(); // a fresh open supersedes any live session
    let refuse = |status: i32| pg_report(PbOutcome::refused(status));
    // SAFETY: the host guarantees each range is a live `temen_alloc`ation it just filled.
    let bytes = unsafe { core::slice::from_raw_parts(mod_ptr, mod_len) };
    let image = unsafe { core::slice::from_raw_parts(img_ptr, img_len) };
    let Ok(m) = temen_encode::decode_module(bytes) else {
        return refuse(STATUS_DECODE_ERR);
    };
    if temen_verify::verify_module(&m).is_err() {
        return refuse(STATUS_VERIFY_ERR);
    }
    let Ok(eng) = temen_runtime::compile_bytecode(&m) else {
        return refuse(STATUS_UNSUPPORTED);
    };
    let (cfg, pb, fs_snap) = match pg_runtime_setup(&m, &eng, image, &PG_SINGLE_ARGV, &[]) {
        Ok(setup) => setup,
        Err(status) => return refuse(status),
    };
    pb.set_stdin_blocking(true); // the read at the prompt parks instead of returning EOF
    let run = match temen_runtime::CoopPump::new(eng, 0, &[], cfg) {
        Ok(run) => run,
        Err(t) => {
            return pg_report(PbOutcome {
                status: STATUS_TRAP,
                trap: Some(t),
                ..PbOutcome::refused(STATUS_TRAP)
            })
        }
    };
    let mut session = PgSession {
        run,
        pb,
        stdout_pos: 0,
        ended: false,
        fs_snap,
    };
    // Boot to the first stdin park: the banner and the prompt.
    let rc = pg_pump(&mut session);
    // SAFETY: single-threaded wasm; exclusive access to the session static.
    unsafe { *core::ptr::addr_of_mut!(PG_SESSION) = Some(session) };
    rc
}

/// **Run one query on the open session.** Push the SQL at `[sql_ptr, sql_len)` (a trailing newline is
/// added if absent, so `--single` executes it) onto the backend's stdin and resume until it parks at the
/// next prompt. Sets [`temen_status`]; the query's output (result rows + the next `backend>`) lands in
/// `temen_stdout_*` as a **delta** (just this query's bytes). Returns `0` on a ready backend, else the
/// negative `STATUS_*` (incl. [`STATUS_UNSUPPORTED`] if no session is open or it already ended).
#[no_mangle]
pub extern "C" fn temen_pg_query(sql_ptr: *const u8, sql_len: usize) -> i32 {
    // SAFETY: single-threaded wasm; exclusive access to the session static.
    let session = unsafe { (*core::ptr::addr_of_mut!(PG_SESSION)).as_mut() };
    let Some(session) = session.filter(|s| !s.ended) else {
        return pg_report(PbOutcome::refused(STATUS_UNSUPPORTED));
    };
    // SAFETY: the host guarantees `[sql_ptr, sql_len)` is a live `temen_alloc`ation it just filled.
    let sql: &[u8] = if sql_ptr.is_null() || sql_len == 0 {
        &[]
    } else {
        unsafe { core::slice::from_raw_parts(sql_ptr, sql_len) }
    };
    let waits = session.run.waits();
    if sql.last() == Some(&b'\n') {
        session.pb.provide_stdin(sql, Some(&waits));
    } else {
        let mut line = Vec::with_capacity(sql.len() + 1);
        line.extend_from_slice(sql);
        line.push(b'\n'); // flush the statement to `--single`'s line reader
        session.pb.provide_stdin(&line, Some(&waits));
    }
    pg_pump(session)
}

/// **Snapshot the open session's database** to a shippable data image. Serializes the live `mem_fs`
/// data dir — every file the backend has written (heap tables, indexes, WAL, catalogs) — into the same
/// [`temen_fs::encode_image`] blob [`temen_pg_open`] mounts, so the host can persist it (e.g. IndexedDB) and
/// reopen from it on the next visit: Postgres runs its normal startup recovery over the snapshot and all
/// committed state comes back. Best taken while the backend is parked at its prompt (between queries),
/// when the fs is quiescent — the natural resting state of an idle session. The bytes land in a
/// cdylib-managed allocation exposed by `temen_pg_snapshot_ptr`/`_len`, valid until the next snapshot (do
/// **not** `temen_dealloc` it). Sets [`temen_status`]; returns `0` on success, `-STATUS_UNSUPPORTED` if no
/// session is open.
#[no_mangle]
pub extern "C" fn temen_pg_snapshot() -> i32 {
    let set = |s: i32| unsafe { LAST_STATUS = s };
    // SAFETY: single-threaded wasm; exclusive access to the session static. A snapshot only reads the
    // fs handle, so an `ended` (exited/trapped) session is still serializable — its data dir holds the
    // final committed state, which recovery replays like any crash-consistent image.
    let Some(session) = (unsafe { (*core::ptr::addr_of!(PG_SESSION)).as_ref() }) else {
        set(STATUS_UNSUPPORTED);
        return -STATUS_UNSUPPORTED;
    };
    let image = session.fs_snap.image();
    // SAFETY: single-threaded wasm; read back only via the `temen_pg_snapshot_*` accessors.
    unsafe { stash(&mut *core::ptr::addr_of_mut!(PG_SNAP), image) };
    set(STATUS_OK);
    0
}

/// Close the open Postgres session (drop the backend + reclaim its program). Idempotent; a no-op when
/// none is open. The next [`temen_pg_open`] starts a fresh backend.
#[no_mangle]
pub extern "C" fn temen_pg_close() {
    pg_close_session();
}

/// A live per-frame **reactor** over an on-ramp guest — the interactive/graphical run model (the path
/// Doom rides), the browser twin of `temen-run`'s reactor `Session`. Instantiate once: run `_start`
/// (func 0) to stash the granted handles and run the C initializer, then call the guest's exported
/// `tick` once per host-driven frame. The guest's window — globals, BSS and the `vm_map`-grown heap —
/// stays live between frames, and so does the powerbox. Each `tick` presents a frame through the
/// `display` capability (captured into `frame`) and drains input through the `keyboard` and `mouse`
/// capabilities (fed by the host).
///
/// Every call into the guest is a resumable **pump run** (#1414 S4-4): the run the emitted tier's
/// driver pumps, over the reactor's live window, which the run borrows and hands back when it ends.
/// A frame is interpreted, or offered whole to the emitted tier ([`begin_frame`](Self::begin_frame)):
/// the tier is a parameter of the frame, so both tiers run one guest and share its moments and
/// save-states.
pub struct OnrampReactor {
    /// The module both tiers run: the guest with its inline capability calls hoisted into wrapper
    /// functions (`outline_cap_calls`), so a hot `tick` that calls `display` once a frame still emits.
    /// Outlining only appends functions, so `_start` and `tick` keep their indices.
    module: temen_ir::Module,
    /// Persistent `temen-runtime` domain session over `back`, kept live across frames.
    session: temen_runtime::DomainSession,
    /// That flat growable backing, which emitted code addresses (#1414 S4-4).
    back: std::sync::Arc<temen_mem::Region>,
    /// Captured stdout/stderr/streams powerbox kept across frames.
    pb: std::sync::Arc<temen_runtime::StdPowerbox>,
    /// The reactor calling convention's data-stack base (`powerbox_entry_sp`), passed to each `tick`.
    entry_sp: u64,
    tick: temen_ir::FuncIdx,
    /// The stateful host capabilities this reactor granted — the half of its state that is not the
    /// window (see [`OnrampCaps`]).
    caps: OnrampCaps,
    /// Optional `vm_fs` handle when the reactor imports `vm_fs`.
    vm_fs: Option<temen_fs::MemFsHandle>,
    /// The `Debug` string of the last frame's trap (diagnostic; `None` until a `tick` traps).
    last_trap: Option<String>,
}

/// `m` with its inline capability calls outlined: the module a reactor runs on both tiers.
fn reactor_module(m: &temen_ir::Module) -> temen_ir::Module {
    let mut module = m.clone();
    temen_wasm_jit::outline_cap_calls(&mut module);
    module
}

impl OnrampReactor {
    /// Open a reactor over `m`: grant the powerbox (prefix + `display`/`keyboard`), bind its
    /// manifest import slots, and run the entry once (init) over a **live** window kept for the
    /// per-frame `tick` calls. `Err(status)` if an import-bearing module lacks the manifest entry
    /// shape (fail-closed, IMPORTS.md phase 4), there is no exported `tick`, the module is outside
    /// the engine's subset, or the entry traps.
    pub fn open(m: &temen_ir::Module) -> Result<OnrampReactor, i32> {
        Self::open_inner(m, None)
    }

    /// Like [`open`](Self::open) but also grant an `fs` capability serving one read-only file `data`
    /// under the name `name` (matched as a substring of the guest's `open` path, like the native
    /// `doom_diff` differential). This is the WAD read path: Doom's `_start` (`doomgeneric_Create`)
    /// reads its IWAD through the `fs` cap during init, so the file must be served before `_start`
    /// runs — which this does, since [`grant_onramp_caps_runtime`] grants it ahead of `_start`.
    pub fn open_with_fs(
        m: &temen_ir::Module,
        name: String,
        data: Vec<u8>,
    ) -> Result<OnrampReactor, i32> {
        Self::open_inner(m, Some((name, data)))
    }

    fn build_session(
        m: &temen_ir::Module,
        fs: Option<(String, Vec<u8>)>,
        min_len: u64,
        seed_data: bool,
    ) -> Result<OnrampReactor, i32> {
        onramp_check(m).map_err(|_| STATUS_UNSUPPORTED)?;
        let module = reactor_module(m);
        let tick = module.resolve_export("tick").ok_or(STATUS_UNSUPPORTED)?;
        let entry_sp = temen_ir::powerbox_entry_sp(&module);
        let eng = temen_runtime::compile_bytecode(&module).map_err(|_| STATUS_UNSUPPORTED)?;
        let OnrampRuntime {
            mut cfg,
            pb,
            caps,
            vm_fs,
        } = grant_onramp_caps_runtime(&module, &eng, &[], fs, None, &take_staged())?;
        let declared = module.memory.map_or(0, |mc| 1u64 << mc.size_log2);
        let page = temen_mem::host_page_size();
        let back = root_window(declared.max(min_len).max(page)).ok_or(STATUS_UNSUPPORTED)?;
        cfg.external_region = Some(back.clone());
        cfg.external_region_seed = seed_data;
        cfg.reserved_size_log2 = Some(temen_ir::DEFAULT_RESERVED_LOG2);
        let session =
            temen_runtime::DomainSession::new(eng, cfg).map_err(|_| STATUS_UNSUPPORTED)?;
        Ok(OnrampReactor {
            module,
            session,
            back,
            pb,
            entry_sp,
            tick,
            caps,
            vm_fs,
            last_trap: None,
        })
    }

    fn open_inner(
        m: &temen_ir::Module,
        fs: Option<(String, Vec<u8>)>,
    ) -> Result<OnrampReactor, i32> {
        let mut r = Self::build_session(m, fs, 0, true)?;
        // Run the entry (func 0) once on the live window to run the C initializer. A synthesized
        // `_start` takes nothing; an entry-less reactor's `main` takes its data stack pointer.
        let sp = [r.entry_sp as i64];
        let takes_sp = r.module.funcs.first().is_some_and(|f| !f.params.is_empty());
        r.call(0, if takes_sp { &sp } else { &[] })
            .map_err(|_| STATUS_TRAP)?;
        Ok(r)
    }

    /// Capture canonical named host-capability state blobs (`keyboard`, `mouse`, `fs`, `vm_fs`).
    fn capture_host_caps(&self) -> Vec<(String, Vec<u8>)> {
        let mut out = Vec::new();
        for name in OnrampCaps::NAMES {
            if let Some(bytes) = self.caps.get_state(name) {
                out.push((name.to_string(), bytes));
            }
        }
        if let Some(ref vm_fs) = self.vm_fs {
            out.push(("vm_fs".to_string(), vm_fs.capture_state()));
        }
        out
    }

    /// Restore named host-capability state blobs captured by [`Self::capture_host_caps`].
    fn restore_host_caps(&self, host_caps: &[(String, Vec<u8>)]) {
        for (name, bytes) in host_caps {
            if name == "vm_fs" {
                if let Some(ref vm_fs) = self.vm_fs {
                    let _ = vm_fs.restore_state(bytes);
                }
            } else {
                self.caps.set_state(name, bytes);
            }
        }
    }

    /// Freeze this reactor into a **§12 artifact** — a save-state (#1458): the window image and its
    /// sparse page map, plus each named capability's own state (#1455).
    pub fn freeze(
        &self,
        module: &temen_ir::Module,
    ) -> Result<Vec<u8>, temen_runtime::RuntimeSnapshotError> {
        if self.caps.has_gpu() {
            return Err(temen_runtime::RuntimeSnapshotError::NonDurable("webgpu"));
        }
        let Some(mem) = self.session.bytecode_mem() else {
            return Err(temen_runtime::RuntimeSnapshotError::Malformed(
                "reactor has no window",
            ));
        };
        let (mapped_bytes, pages) = temen_runtime::durable::snapshot_guest_mem(mem.as_ref(), &[]);
        if pages.iter().any(|p| {
            matches!(
                p.state,
                temen_snapshot::runtime::PageSnapState::Backed { .. }
            )
        }) {
            return Err(temen_runtime::RuntimeSnapshotError::NonDurable(
                "backed region alias",
            ));
        }
        let art = temen_runtime::RuntimeArtifact {
            module_digest: temen_runtime::module_digest(module),
            reserved_log2: self.session.reserved_log2(),
            mapped_bytes,
            shadow: None,
            root_sp: 0,
            root_tls: 0,
            attestation: 1,
            pages,
            threads: Vec::new(),
            fibers: Vec::new(),
            serve_handlers: Vec::new(),
            budgets: Vec::new(),
            regions: Vec::new(),
            pipes: Vec::new(),
            detached_children: Vec::new(),
            twins: Vec::new(),
            handles: Vec::new(),
            jit_table_log2: 0,
            jit_tables: Vec::new(),
            host_caps: self.capture_host_caps(),
            context_frames: Vec::new(),
        };
        Ok(temen_snapshot::runtime::encode_runtime_artifact(&art))
    }

    /// Rebuild a reactor from a [`freeze`](Self::freeze) artifact: the guest resumes at the frame it
    /// was frozen on without re-running `_start`.
    pub fn thaw(
        artifact: &[u8],
        m: &temen_ir::Module,
        fs: Option<(String, Vec<u8>)>,
    ) -> Result<OnrampReactor, i32> {
        let art = temen_snapshot::runtime::decode_runtime_artifact(artifact)
            .map_err(|_| STATUS_UNSUPPORTED)?;
        if art.module_digest != temen_runtime::module_digest(m) {
            return Err(STATUS_UNSUPPORTED);
        }
        let r = Self::build_session(m, fs, art.mapped_bytes, false)?;
        let Some(mem) = r.session.bytecode_mem() else {
            return Err(STATUS_UNSUPPORTED);
        };
        temen_runtime::durable::restore_guest_mem(
            mem.as_ref(),
            art.mapped_bytes,
            &art.pages,
            &art.regions,
        )
        .map_err(|_| STATUS_UNSUPPORTED)?;
        r.restore_host_caps(&art.host_caps);
        Ok(r)
    }

    /// One call into the guest — `_start` at open, `tick` each frame — as a pump run over the live
    /// window, driven here to its end.
    fn call(
        &mut self,
        func: temen_ir::FuncIdx,
        args: &[i64],
    ) -> Result<Vec<i64>, temen_kernel::Trap> {
        let mut run =
            self.session
                .begin_pump(func, args, temen_runtime::TierUpConfig::default())?;
        match run.run_clockless() {
            temen_runtime::PumpStep::Done(out) => match out.exit {
                temen_kernel::ContextExit::Returned(vals) => Ok(vals),
                temen_kernel::ContextExit::Exited(code) => Err(temen_kernel::Trap::Exit(code)),
                temen_kernel::ContextExit::Trapped(t) => Err(t),
            },
            temen_runtime::PumpStep::CapPark { .. } => Err(temen_kernel::Trap::CapFault),
            _ => Err(temen_kernel::Trap::ThreadFault),
        }
    }

    /// Start a frame for an embedder to pump: `tick` as a pump run over the live window, which
    /// [`end_frame`](Self::end_frame) finalizes when the run ends.
    fn begin_frame(
        &mut self,
        emit: Option<bool>,
    ) -> Result<(temen_runtime::CoopPump, Programs), temen_kernel::Trap> {
        let programs = Programs::default();
        let tierup = match emit {
            Some(shared) => temen_runtime::TierUpConfig {
                root_fallback: None,
                root: temen_runtime::ProgramEmit::default(),
                leaf: Some(leaf_emitter(programs.clone(), false, shared)),
                modules: Some(module_emitter(programs.clone(), shared, false)),
            },
            None => temen_runtime::TierUpConfig::default(),
        };
        let args = [self.entry_sp as i64];
        let run = self.session.begin_pump(self.tick, &args, tierup)?;
        Ok((run, programs))
    }

    /// Record diagnostic trap info when the frame [`begin_frame`](Self::begin_frame) started ends.
    fn end_frame(&mut self, trap: Option<&temen_kernel::Trap>) {
        if let Some(t) = trap {
            self.last_trap = Some(format!("{t:?}"));
        }
    }

    /// Run one frame: call the guest's `tick` on the **live** window (all prior-frame state — globals,
    /// BSS, heap — intact), returning `(status, stdout)`: what the guest wrote since the last frame
    /// (the first frame's carries `_start`'s). `STATUS_OK` = keep going; `STATUS_EXIT` = the guest
    /// called `Exit`; `STATUS_TRAP` = a trap. The presented frame (if any) is read via
    /// [`take_frame`](Self::take_frame).
    pub fn frame(&mut self) -> (i32, Vec<u8>) {
        let status = match self.call(self.tick, &[self.entry_sp as i64]) {
            Ok(_) => STATUS_OK,
            Err(temen_kernel::Trap::Exit(_)) => STATUS_EXIT,
            Err(t) => {
                self.last_trap = Some(format!("{t:?}"));
                STATUS_TRAP
            }
        };
        let stdout = self.pb.take_stdout();
        (status, stdout)
    }

    /// The `Debug` string of the last frame's trap (diagnostic), or `""` if none.
    pub fn last_trap(&self) -> &str {
        self.last_trap.as_deref().unwrap_or("")
    }

    /// Take the frame the last `tick` presented through `display` (`None` if it presented none).
    pub fn take_frame(&self) -> Option<Frame> {
        self.caps.take_frame()
    }

    /// Enqueue a key event for the guest to `poll` through the `keyboard` capability next frame.
    /// `pressed` is 1 (down) / 0 (up); `keycode` is the platform key id (e.g. a JS `keyCode`).
    pub fn push_key(&self, keycode: i32, pressed: i32) {
        self.caps.push_key(keycode, pressed);
    }

    /// Enqueue a mouse event for the guest to `poll` through the `mouse` capability next frame:
    /// `kind` 0 = pointer, 1 = wheel; `payload` per [`MouseQueue`] (taken as an unsigned 32-bit word).
    pub fn push_mouse(&self, kind: i32, payload: i32) {
        self.caps.push_mouse(kind, payload);
    }

    /// Capture a [`Moment`] — this reactor's whole state at the current frame boundary, so a
    /// later [`restore`](Self::restore) puts the guest back here.
    pub fn moment(&self) -> Result<Moment, Refusal> {
        if self.caps.has_gpu() {
            return Err(Refusal::HostProc);
        }
        let mem = self.session.bytecode_mem().ok_or(Refusal::NoWindow)?;
        Moment::capture_mem(
            mem.as_ref(),
            Some(self.pb.snapshot_streams()),
            self.capture_host_caps(),
        )
    }

    /// Put the guest back at `moment`: the window image and the capability state are reinstated, so the
    /// next [`frame`](Self::frame) runs as the frame that followed the one the moment was taken at.
    /// `false` if this reactor has no window to restore into (a memory-less module).
    pub fn restore(&mut self, moment: &Moment) -> bool {
        let Some(mem) = self.session.bytecode_mem() else {
            return false;
        };
        if !moment.restore_mem(mem.as_ref()) {
            return false;
        }
        if let Some(streams) = moment.streams() {
            self.pb.restore_streams(streams);
        }
        self.restore_host_caps(moment.host_caps());
        true
    }
}

/// Outcome of a [`capture_exec`] run: the status, the `i64`-widened return value (when `STATUS_OK`),
/// and the **final window image** — the first `init.len()` bytes of the guest's memory after the run.
pub struct CapOutcome {
    pub status: i32,
    pub value: i64,
    pub snapshot: Vec<u8>,
}

/// Run `m`'s function 0 over a window seeded with `init` (deny-all `Host`), and capture the final
/// window image. This is the "host hands in a buffer, the guest transforms it in place, the host
/// reads it back" shape: [`bytecode::compile_and_run_capture`] snapshots the first `init.len()`
/// bytes of memory after the run. Shared verbatim by the wasm [`temen_run_capture`] export and the
/// native `gencorpus` ground truth, so the differential compares identical logic.
pub fn capture_exec(m: &temen_ir::Module, init: &[u8], arg: i64) -> CapOutcome {
    let Ok(eng) = temen_runtime::compile_bytecode(m) else {
        return CapOutcome {
            status: STATUS_UNSUPPORTED,
            value: 0,
            snapshot: Vec::new(),
        };
    };
    let cfg = temen_runtime::RunConfig {
        init_mem: (!init.is_empty()).then(|| init.to_vec()),
        ..run_config(DEFAULT_FUEL)
    };
    let out = temen_runtime::run(eng, 0, &[arg], cfg);
    let snapshot = capture_guest_window(out.memory.as_deref(), init.len());
    let (status, value) = runtime_eval_i64(m, &out);
    CapOutcome {
        status,
        value,
        snapshot,
    }
}

/// Run `m`'s function 0 with an `Instantiator` (iface 6) granted over `[0, 128 KiB)` — the §14
/// **nested-child** seam: function 0 may spawn detached children paid from the 1 MiB `"budget"` it
/// resolves by name, each in a fresh window of its own on the cooperative executor, and `join` them;
/// §14 coroutines use the same `Instantiator`. Each function `m` exports is granted as a child image
/// under its export's name (#2219), which a spawn names. Returns `(status, i64-widened value)`. Shared
/// by the wasm [`temen_run_nested`] export and the native `gencorpus` ground truth.
pub fn instantiate_exec(m: &temen_ir::Module) -> (i32, i64) {
    let Ok(eng) = temen_runtime::compile_bytecode(m) else {
        return (STATUS_UNSUPPORTED, 0);
    };
    let mut initial_grants = vec![
        temen_runtime::InitialGrant {
            name: "instantiator".to_string(),
            kind: temen_runtime::GrantKind::Instantiator,
        },
        temen_runtime::InitialGrant {
            name: "budget".to_string(),
            kind: temen_runtime::GrantKind::BudgetLimits(temen_kernel::Limits {
                mem: 1 << 20,
                ..temen_kernel::Limits::default()
            }),
        },
    ];
    for e in &m.exports {
        if let Ok(image) = temen_ir::child_image_at(m, e.func) {
            if let Ok(child_eng) = temen_runtime::compile_bytecode(&image) {
                initial_grants.push(temen_runtime::InitialGrant {
                    name: e.name.clone(),
                    kind: temen_runtime::GrantKind::Module(child_eng),
                });
            }
        }
    }
    let cfg = temen_runtime::RunConfig {
        initial_grants,
        ..run_config(5_000_000)
    };
    let inst = i64::from(temen_ir::handles::pack(0, 1));
    let out = temen_runtime::run(eng, 0, &[inst], cfg);
    runtime_eval_i64(m, &out)
}

/// Captured stdout / stderr of the most recent run ([`PbOutcome::publish`]), as cdylib-managed
/// allocations `(ptr, len)`. Each is a leaked boxed slice (exact length, alignment 1) freed when the
/// next run replaces it — so the host reads it via the `*_ptr`/`*_len` exports *before* the next call
/// and never frees it itself.
static mut OUT: (*mut u8, usize) = (core::ptr::null_mut(), 0);
static mut ERR: (*mut u8, usize) = (core::ptr::null_mut(), 0);
static mut EXIT_CODE: i32 = 0;
/// The most recent run's trap name ([`temen_trap_ptr`]); empty when it did not trap.
static mut LAST_TRAP: &str = "";
/// The most recent run's faulting address ([`temen_fault_addr`]); `-1` when none.
static mut FAULT_ADDR: i64 = -1;
/// The value the guest's top-level function returned on the most recent run (the `value` its
/// [`PbOutcome`] publishes, on the interpreter or the emitted tier). Read via [`temen_run_value`] so
/// every tier surfaces the same result for a *returned* run — the parity the interpreter oracle
/// defines (INVARIANT 9).
static mut RUN_VALUE: i64 = 0;
/// Captured data image of the most recent [`temen_pg_snapshot`] (same cdylib-managed lifetime as `OUT`:
/// a leaked boxed slice, valid until the next snapshot; read via `temen_pg_snapshot_ptr`/`_len`).
static mut PG_SNAP: (*mut u8, usize) = (core::ptr::null_mut(), 0);
/// Captured final window image of the most recent [`temen_run_capture`] (same cdylib-managed lifetime
/// as `OUT`/`ERR`: valid until the next `temen_run_capture`).
static mut SNAP: (*mut u8, usize) = (core::ptr::null_mut(), 0);
/// The §12 save-state artifact of the most recent [`temen_onramp_freeze`] (same cdylib-managed
/// lifetime as `OUT`: valid until the next freeze; read via `temen_onramp_artifact_ptr`/`_len`).
static mut ARTIFACT: (*mut u8, usize) = (core::ptr::null_mut(), 0);
/// Captured framebuffer (RGBA) the most recent run's guest presented via the `display` capability,
/// plus its dimensions. `(null, 0)` / `0`×`0` when the guest presented no frame. Same cdylib-managed
/// lifetime as `OUT` (valid until the next run; the host reads it via the `temen_framebuffer_*` exports
/// and never frees it).
static mut FB: (*mut u8, usize) = (core::ptr::null_mut(), 0);
static mut FB_W: u32 = 0;
static mut FB_H: u32 = 0;

/// Replace the capture in `slot` with `data`, freeing the previous allocation. Empty `data` stores
/// `(null, 0)`. The stored allocation is a boxed slice — exactly `len` bytes, alignment 1 — so it is
/// freed with the matching `Layout`.
fn stash(slot: &mut (*mut u8, usize), data: Vec<u8>) {
    let (old_ptr, old_len) = *slot;
    if !old_ptr.is_null() && old_len != 0 {
        if let Ok(layout) = Layout::from_size_align(old_len, 1) {
            unsafe { std::alloc::dealloc(old_ptr, layout) };
        }
    }
    *slot = if data.is_empty() {
        (core::ptr::null_mut(), 0)
    } else {
        let boxed = data.into_boxed_slice(); // shrink-to-fit: capacity == len, alignment 1
        let len = boxed.len();
        (Box::into_raw(boxed) as *mut u8, len)
    };
}

// ---- Per-function call profiler FFI (opt-in `callprof` feature; tier-up break-even measurement) ---
// Not present in a shipped build. Arm with `temen_callprof_reset(n_funcs)`, run a guest via
// `temen_run_onramp`, then `temen_callprof_dump()` and read the buffer (LE `u64` per function).
#[cfg(feature = "callprof")]
static mut CALLPROF: (*mut u8, usize) = (core::ptr::null_mut(), 0);
#[cfg(feature = "callprof")]
#[no_mangle]
pub extern "C" fn temen_callprof_reset(n: usize) {
    temen_runtime::callprof_reset(n);
}
#[cfg(feature = "callprof")]
#[no_mangle]
pub extern "C" fn temen_callprof_dump() {
    let counts = temen_runtime::callprof_snapshot();
    let mut bytes = Vec::with_capacity(counts.len() * 8);
    for c in counts {
        bytes.extend_from_slice(&c.to_le_bytes());
    }
    unsafe { stash(&mut *core::ptr::addr_of_mut!(CALLPROF), bytes) };
}
#[cfg(feature = "callprof")]
#[no_mangle]
pub extern "C" fn temen_callprof_ptr() -> *const u8 {
    unsafe { (*core::ptr::addr_of!(CALLPROF)).0 }
}
#[cfg(feature = "callprof")]
#[no_mangle]
pub extern "C" fn temen_callprof_len() -> usize {
    unsafe { (*core::ptr::addr_of!(CALLPROF)).1 }
}

/// Decode the module at `[mod_ptr, mod_len)` and run function 0 under the **powerbox** (see
/// [`powerbox_exec`]): grant streams/clock/exit, seed stdin from `[stdin_ptr, stdin_len)` (a null /
/// zero-length range ⇒ empty stdin), capture the streams + exit code, and return the guest's `i64`
/// result (`0` on any non-`OK`/`EXIT` status). Read [`temen_status`] / [`temen_exit_code`] /
/// `temen_stdout_ptr`+`temen_stdout_len` / `temen_stderr_ptr`+`temen_stderr_len` afterward. Sets
/// [`LAST_STATUS`].
#[no_mangle]
pub extern "C" fn temen_run_pb(
    mod_ptr: *const u8,
    mod_len: usize,
    stdin_ptr: *const u8,
    stdin_len: usize,
) -> i64 {
    // SAFETY: the host guarantees both ranges are live `temen_alloc`ations it just filled.
    let bytes = unsafe { core::slice::from_raw_parts(mod_ptr, mod_len) };
    let stdin: &[u8] = if stdin_ptr.is_null() || stdin_len == 0 {
        &[]
    } else {
        unsafe { core::slice::from_raw_parts(stdin_ptr, stdin_len) }
    };
    let m = match temen_encode::decode_module(bytes) {
        Ok(m) => m,
        Err(_) => return PbOutcome::refused(STATUS_DECODE_ERR).publish(),
    };
    powerbox_exec(&m, stdin).publish()
}

/// Decode the module at `[mod_ptr, mod_len)` and run function 0 under the **on-ramp powerbox** (see
/// [`onramp_exec`]) — the ABI a `.temen` off `temen-llvm-translate` expects, so real C/C++ guests (Lua,
/// SQLite) run unchanged. Same capture/accessor contract as [`temen_run_pb`]: seed stdin from
/// `[stdin_ptr, stdin_len)` (null / zero-length ⇒ empty), read the streams via
/// `temen_stdout_ptr`+`temen_stdout_len` / `temen_stderr_ptr`+`temen_stderr_len`, the exit code via
/// [`temen_exit_code`], and the status via [`temen_status`]. Returns the guest's `i64` result. The
/// captures share `OUT`/`ERR`/`EXIT_CODE` with `temen_run_pb` — read them before the next call either
/// export makes. Its output also streams to the page as the guest writes it ([`stream_tee`]).
#[no_mangle]
pub extern "C" fn temen_run_onramp(
    mod_ptr: *const u8,
    mod_len: usize,
    stdin_ptr: *const u8,
    stdin_len: usize,
) -> i64 {
    // SAFETY: the host guarantees both ranges are live `temen_alloc`ations it just filled.
    let bytes = unsafe { core::slice::from_raw_parts(mod_ptr, mod_len) };
    let stdin: &[u8] = if stdin_ptr.is_null() || stdin_len == 0 {
        &[]
    } else {
        unsafe { core::slice::from_raw_parts(stdin_ptr, stdin_len) }
    };
    let m = match temen_encode::decode_module(bytes) {
        Ok(m) => m,
        Err(_) => return PbOutcome::refused(STATUS_DECODE_ERR).publish(),
    };
    onramp_exec_with_env(&m, stdin, &run_env()).publish()
}

// The **live host import** for streamed output: the embedder's `temen_host.stream_chunk` — called once
// per write to a run's stdout (`fd` 1) or stderr (`fd` 2), with the chunk's `[ptr, ptr+len)` in linear
// memory, so the page shows it as the guest produces it. `seq` numbers a run's chunks from 1 in the
// order its buffers hold them, for an embedder that hears them from several Workers (#1414 S5a).
// Wasm-only (like the `webgpu` imports); native builds have no such import. (Plain `//`: rustdoc rejects `///`
// on an extern block.)
#[cfg(target_arch = "wasm32")]
#[link(wasm_import_module = "temen_host")]
extern "C" {
    fn stream_chunk(fd: u32, seq: u32, ptr: *const u8, len: usize);
}

/// What a native build hands each chunk to in place of the wasm build's `stream_chunk` import:
/// `(fd, seq, bytes)`, for a test to hear a run's output as the guest writes it ([`set_stream_sink`]).
#[cfg(not(target_arch = "wasm32"))]
pub type StreamSink = Box<dyn FnMut(u32, u32, &[u8])>;

#[cfg(not(target_arch = "wasm32"))]
thread_local! {
    static STREAM_SINK: std::cell::RefCell<Option<StreamSink>> = const { std::cell::RefCell::new(None) };
}

/// Install this thread's [`StreamSink`], or with `None` remove it: a native build's twin of a page
/// setting `globalThis.__temen_stream_chunk`. It hears the writes made on this thread, which for a
/// pump run is every write, since the pump runs on its caller's thread.
#[cfg(not(target_arch = "wasm32"))]
pub fn set_stream_sink(sink: Option<StreamSink>) {
    STREAM_SINK.with(|s| *s.borrow_mut() = sink);
}

// ===== warm-runtime snapshot: init once, restore-per-Run for a two-phase on-ramp guest ============
//
// WASM_AOT.md § "warm-runtime snapshot". A language on-ramp (QuickJS…) rebuilds its whole runtime on
// every Run; for a trivial program that fixed init dominates the wall clock. This session runs the
// guest's `warmup` export **once** (init runtime+context into statics), snapshots the post-init guest
// image, then restores that image before each `eval_run` — so every Run evaluates the user's code over
// a warm runtime it did not have to rebuild. Fresh-per-Run isolation holds: each Run restores the SAME
// program-independent image into the window (no guest state crosses Runs).

/// The mapped-window log2 the warm session runs the guest under, overriding the module's declared size
/// so the on-ramp heap stays inside the mapped region. 2^26 = 64 MiB.
const WARM_MAPPED_LOG2: u8 = 26;

/// Captured program-independent warm image: live prefix `[0, brk)` + sparse page-state entries.
struct WarmImage {
    bytes: Vec<u8>,
    prots: Vec<(u64, u8)>,
}

/// A live warm-runtime snapshot session over an owned window: the compiled [`Engine`], the warm
/// image, and the window it restores into. Held in a `Mutex` ([`WARM_SESSION`]) so both the
/// cooperative pump and Executor 2 ([`temen_par_powerbox_warm`], `#2317`) can snapshot it safely.
struct WarmSession {
    /// Cached program handle shared with Executor 2 (`CachedProgram` caches outlined IR & engine).
    #[cfg_attr(
        not(all(target_arch = "wasm32", target_feature = "atomics")),
        allow(dead_code)
    )]
    prog: std::sync::Arc<CachedProgram>,
    engine: temen_runtime::Engine,
    /// The module — re-granted onto a fresh powerbox per eval so deterministic handles match the
    /// snapshot's window-relative state.
    module: temen_ir::Module,
    /// The powerbox data-stack base (`powerbox_entry_sp`), passed as each entry's `sp` arg.
    entry_sp: u64,
    eval_fn: temen_ir::FuncIdx,
    /// The session's window: a **growable** region (#1312) opening at `1 << WARM_MAPPED_LOG2`.
    back: std::sync::Arc<temen_mem::Region>,
    /// The program-independent warm image — `[0, brk)` bytes + warmup's explicit page-state map.
    warm: WarmImage,
    /// High-water of bytes any prior eval may have dirtied (≥ the image length).
    dirty_end: usize,
    /// #964: the module's NULL guard (`0` = legacy layout).
    scratch: u64,
    /// #816 item 4 — the cached **warm-coop** artifact for the emitted tier (#1414 S4-3c).
    coop: Option<Box<WarmCoop>>,
}

/// Apply the shared warm-image restore contract to `cfg` (Invariant #15, `#2317`): bind the
/// already-seeded backing `region` without re-seeding module data segments, re-establish warmup's
/// captured page-state map (`prots`), and reserve `DEFAULT_RESERVED_LOG2`.
fn warm_restore_run_config(
    cfg: &mut temen_runtime::RunConfig,
    region: std::sync::Arc<temen_mem::Region>,
    prots: Vec<(u64, u8)>,
) {
    cfg.external_region = Some(region);
    cfg.external_region_seed = false;
    cfg.external_region_page_map = Some(prots);
    cfg.reserved_size_log2 = Some(temen_ir::DEFAULT_RESERVED_LOG2);
}

impl WarmSession {
    /// Restore the warm image and zero the tail any prior eval grew the heap into, so this Run sees
    /// byte-identical warm state (fresh-per-Run isolation).
    fn restore_warm_window(&self) {
        let image = &self.warm.bytes;
        self.back.write_from(0, image);
        let end = self.dirty_end.max(image.len());
        self.back
            .zero(image.len() as u64, (end - image.len()) as u64);
    }

    /// Raise [`dirty_end`](Self::dirty_end) over what the eval that just ended may have written.
    fn note_eval(&mut self, committed_end: u64) {
        let win = self.win() as usize;
        let brk = warm_read_brk(&self.back, self.scratch);
        self.dirty_end = self
            .dirty_end
            .max(brk.min(win))
            .max(committed_end.min(win as u64) as usize);
    }

    /// The window's byte length right now.
    fn win(&self) -> u64 {
        self.back.len()
    }
}

/// The per-session warm-coop cache (see [`WarmSession::coop`]): the **outlined** module and its
/// compiled `temen-runtime::Engine`, compiled once, so a per-eval [`temen_warm_coop_prepare`] is
/// build-window + schedule, never a recompile.
struct WarmCoop {
    m: temen_ir::Module,
    engine: temen_runtime::Engine,
    shared: bool,
    mode: i32,
    leaf_declined: bool,
    regions: Option<std::sync::Arc<CoopEmit>>,
}

/// The one live warm session (`Mutex` so Executor 2 Workers and main thread coordinate safely).
/// `None` until [`temen_warm_open`].
static WARM_SESSION: std::sync::Mutex<Option<WarmSession>> = std::sync::Mutex::new(None);

/// Read the on-ramp guest heap bump pointer (`POWERBOX_HEAP_BRK`, shifted one guard up on the #964
/// marked layout — pass the module's `scratch` base) from a window.
fn warm_read_brk(win: &temen_mem::Region, scratch: u64) -> usize {
    win.read_word(scratch + temen_ir::POWERBOX_HEAP_BRK, 8) as usize
}

/// #1734 — the end of the highest page a run left committed (`Rw`, kind 1) in `entries`, a
/// `map_info` page map: how far past its brk an eval may have written.
fn committed_end(entries: &[(u64, u8)]) -> u64 {
    entries
        .iter()
        .filter(|&&(_, kind)| kind == 1)
        .map(|&(off, _)| off.saturating_add(temen_mem::host_page_size()))
        .max()
        .unwrap_or(0)
}

/// Open a warm session over the two-phase driver module at `[mod_ptr, mod_len)`: run `warmup` once and
/// keep its post-init guest image for [`temen_warm_eval`]. Returns the live-image byte length on success
/// (≥ 0), or `-1` with [`temen_status`] set. Closes any prior session first.
#[no_mangle]
pub extern "C" fn temen_warm_open(mod_ptr: *const u8, mod_len: usize) -> i64 {
    let set = |s: i32| unsafe { LAST_STATUS = s };
    temen_warm_close();
    // SAFETY: the host guarantees `[mod_ptr, mod_len)` is a live `temen_alloc`ation it just filled.
    let bytes = unsafe { core::slice::from_raw_parts(mod_ptr, mod_len) };
    let prog = match cached_program(bytes) {
        Ok(p) => p,
        Err(status) => {
            set(status);
            return -1;
        }
    };
    let m = (*prog.module).clone();
    let Some(mc) = m.memory else {
        set(STATUS_UNSUPPORTED);
        return -1;
    };
    let declared_log2 = mc.size_log2;
    if declared_log2 > WARM_MAPPED_LOG2 {
        set(STATUS_UNSUPPORTED);
        return -1;
    }
    let heap_base = 1u64 << declared_log2;
    let (Some(warmup_fn), Some(eval_fn)) =
        (m.resolve_export("warmup"), m.resolve_export("eval_run"))
    else {
        set(STATUS_UNSUPPORTED);
        return -1;
    };
    let entry_sp = temen_ir::powerbox_entry_sp(&m);
    let win = 1u64 << WARM_MAPPED_LOG2;
    let Ok(engine) = temen_runtime::compile_bytecode(&m) else {
        set(STATUS_UNSUPPORTED);
        return -1;
    };
    let Some(back) = root_window(win) else {
        set(STATUS_TRAP);
        return -1;
    };
    let scratch = temen_ir::module_null_guard();
    back.write_word(scratch + temen_ir::POWERBOX_HEAP_BRK, 8, heap_base);
    back.write_word(scratch + temen_ir::POWERBOX_HEAP_TOP, 8, heap_base);
    let OnrampRuntime { mut cfg, .. } =
        match grant_onramp_caps_runtime(&m, &engine, &[], None, None, &take_staged()) {
            Ok(rt) => rt,
            Err(status) => {
                set(status);
                return -1;
            }
        };
    // The reservation is clamped to the backing (#816): a `map` past `win` fails with `-EINVAL`.
    cfg.reserved_size_log2 = Some(WARM_MAPPED_LOG2);
    cfg.external_region = Some(back.clone());
    cfg.external_region_seed = true;
    let Ok(mut pump) =
        temen_runtime::CoopPump::new(engine.clone(), warmup_fn, &[entry_sp as i64], cfg)
    else {
        set(STATUS_TRAP);
        return -1;
    };
    let ok = match pump.run_clockless() {
        temen_runtime::PumpStep::Done(out) => matches!(
            out.exit,
            temen_kernel::ContextExit::Returned(_)
                | temen_kernel::ContextExit::Exited(_)
                | temen_kernel::ContextExit::Trapped(temen_kernel::Trap::Exit(_))
        ),
        _ => false,
    };
    let prots = pump.mem_map_info().map(|(_, _, _, entries)| entries);
    drop(pump);
    // Fail closed on a warmup that trapped OR aliased a §13 region page (`kind == 3`).
    let prots = match (ok, prots) {
        (true, Some(entries)) if !entries.iter().any(|&(_, kind)| kind == 3) => entries,
        _ => {
            drop(back);
            set(STATUS_TRAP);
            return -1;
        }
    };
    let live = warm_read_brk(&back, scratch).min(win as usize);
    let mut image = vec![0; live];
    back.read_into(0, &mut image);
    let dirty_end = live.max(committed_end(&prots).min(win) as usize);
    let warm = WarmImage {
        bytes: image,
        prots,
    };
    *WARM_SESSION.lock().unwrap_or_else(|e| e.into_inner()) = Some(WarmSession {
        prog,
        engine,
        module: m,
        entry_sp,
        eval_fn,
        back,
        warm,
        dirty_end,
        scratch,
        coop: None,
    });
    set(STATUS_OK);
    live as i64
}

/// Evaluate `[stdin_ptr, stdin_len)` (the user's source) over the warm session: restore the snapshot
/// into the window, run `eval_run`, and stage its stdout/stderr/exit into the shared capture slots.
#[no_mangle]
pub extern "C" fn temen_warm_eval(stdin_ptr: *const u8, stdin_len: usize) -> i64 {
    let set = |s: i32| unsafe { LAST_STATUS = s };
    let mut guard = WARM_SESSION.lock().unwrap_or_else(|e| e.into_inner());
    let Some(s) = guard.as_mut() else {
        set(STATUS_UNSUPPORTED);
        return -1;
    };
    let stdin: &[u8] = if stdin_ptr.is_null() || stdin_len == 0 {
        &[]
    } else {
        // SAFETY: the host guarantees `[stdin_ptr, stdin_len)` is a live `temen_alloc`ation it filled.
        unsafe { core::slice::from_raw_parts(stdin_ptr, stdin_len) }
    };
    s.restore_warm_window();
    let OnrampRuntime {
        mut cfg, pb, caps, ..
    } = match grant_onramp_caps_runtime(&s.module, &s.engine, stdin, None, None, &take_staged()) {
        Ok(rt) => rt,
        Err(status) => {
            set(status);
            return -1;
        }
    };
    warm_restore_run_config(&mut cfg, s.back.clone(), s.warm.prots.clone());
    let Ok(mut pump) =
        temen_runtime::CoopPump::new(s.engine.clone(), s.eval_fn, &[s.entry_sp as i64], cfg)
    else {
        set(STATUS_TRAP);
        return -1;
    };
    let out = match pump.run_clockless() {
        temen_runtime::PumpStep::Done(out) => out,
        _ => {
            drop(pump);
            set(STATUS_TRAP);
            return -1;
        }
    };
    let eval_pages = pump.mem_map_info().map(|(_, _, _, entries)| entries);
    drop(pump);
    s.note_eval(committed_end(eval_pages.as_deref().unwrap_or(&[])));
    let ret_ty = s
        .module
        .funcs
        .get(s.eval_fn as usize)
        .and_then(|f| f.results.first().copied());
    let mut pb_out = PbOutcome::from_runtime_ret(
        ret_ty,
        out,
        pb.take_stdout(),
        pb.take_stderr(),
        pb.exit_code(),
    );
    pb_out.framebuffer = caps.take_frame();
    pb_out.publish()
}

/// Tear down the warm session (free its window), if any. Idempotent; the next [`temen_warm_open`] starts
/// a fresh one.
#[no_mangle]
pub extern "C" fn temen_warm_close() {
    let taken = WARM_SESSION
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .take();
    if let Some(s) = taken {
        // SAFETY: single-threaded coop slot; close any warm coop run before dropping its window.
        unsafe {
            if (*core::ptr::addr_of!(COOP_RUN))
                .as_ref()
                .is_some_and(|c| c.owner.is_warm())
            {
                close_coop_session();
            }
        }
        drop(s);
    }
}

// ===== warm-coop: the warm session's emitted tier (#816 item 4, #1414 S4-3c) ======================

/// Outline and compile the open warm session's module for the cooperative tier-up drive, and cache
/// it. Idempotent — a second call reuses the cache (`0`).
#[no_mangle]
pub extern "C" fn temen_warm_coop_open(shared: i32, mode: i32) -> i32 {
    let set = |s: i32| unsafe { LAST_STATUS = s };
    let mut guard = WARM_SESSION.lock().unwrap_or_else(|e| e.into_inner());
    let Some(s) = guard.as_mut() else {
        set(STATUS_UNSUPPORTED);
        return -STATUS_UNSUPPORTED;
    };
    if s.coop.is_some() {
        set(STATUS_OK);
        return 0;
    }
    if onramp_check(&s.module).is_err() || s.module.memory.is_none() {
        set(STATUS_UNSUPPORTED);
        return -STATUS_UNSUPPORTED;
    }
    let mut m = s.module.clone();
    temen_wasm_jit::outline_cap_calls(&mut m);
    let Ok(engine) = temen_runtime::compile_bytecode(&m) else {
        set(STATUS_UNSUPPORTED);
        return -STATUS_UNSUPPORTED;
    };
    s.coop = Some(Box::new(WarmCoop {
        m,
        engine,
        shared: shared != 0,
        mode,
        leaf_declined: false,
        regions: None,
    }));
    set(STATUS_OK);
    0
}

/// Restore the warm image and arm a fresh cooperative tier-up run of `eval_run` over it (seeding
/// stdin from `[stdin_ptr, stdin_len)`), replacing any open coop session.
#[no_mangle]
pub extern "C" fn temen_warm_coop_prepare(stdin_ptr: *const u8, stdin_len: usize) -> i32 {
    let set = |s: i32| unsafe { LAST_STATUS = s };
    close_coop_session();
    let prepared: Result<CoopTierupRun, i32> = (|| {
        let mut guard = WARM_SESSION.lock().unwrap_or_else(|e| e.into_inner());
        let Some(s) = guard.as_mut() else {
            return Err(STATUS_UNSUPPORTED);
        };
        if s.coop.is_none() {
            return Err(STATUS_UNSUPPORTED);
        }
        s.restore_warm_window();
        let stdin = if stdin_ptr.is_null() || stdin_len == 0 {
            Vec::new()
        } else {
            // SAFETY: the host guarantees `[stdin_ptr, stdin_len)` is a live `temen_alloc`ation it filled.
            unsafe { core::slice::from_raw_parts(stdin_ptr, stdin_len) }.to_vec()
        };
        let wc = s.coop.as_deref_mut().expect("checked above");
        let args = [s.entry_sp as i64];
        let ret_ty =
            wc.m.funcs
                .get(s.eval_fn as usize)
                .and_then(|f| f.results.first().copied());
        let staged = take_staged();
        let rt_for =
            |m: &temen_ir::Module, eng: &temen_runtime::Engine| match grant_onramp_caps_runtime(
                m, eng, &stdin, None, None, &staged,
            ) {
                Ok(mut rt) => {
                    warm_restore_run_config(&mut rt.cfg, s.back.clone(), s.warm.prots.clone());
                    #[cfg(not(all(target_arch = "wasm32", target_feature = "atomics")))]
                    {
                        rt.cfg.child_window =
                            Some(std::sync::Arc::new(|sz| root_window(1u64 << sz)));
                    }
                    Ok(rt)
                }
                Err(status) => Err(status),
            };
        // #1414 S4-3c: offer `eval_run` whole first, as `temen_coop_open` offers a cold root.
        let leaf = wc.mode & (COOP_LEAF_ROOT | COOP_LEAF_SUSPENDS);
        if leaf != COOP_LEAF_OFF && !wc.leaf_declined {
            let leaves = Programs::default();
            let tierup = temen_runtime::TierUpConfig {
                root_fallback: None,
                root: temen_runtime::ProgramEmit::default(),
                leaf: Some(leaf_emitter(
                    leaves.clone(),
                    leaf & COOP_LEAF_SUSPENDS != 0,
                    wc.shared,
                )),
                modules: Some(module_emitter(leaves.clone(), wc.shared, false)),
            };
            let rt = rt_for(&wc.m, &wc.engine)?;
            match temen_runtime::CoopPump::new_with_tierup(
                wc.engine.clone(),
                s.eval_fn,
                &args,
                rt.cfg,
                tierup,
            ) {
                Ok(run)
                    if leaves
                        .lock()
                        .is_ok_and(|l| matches!(l.get(&0), Some(Some(_)))) =>
                {
                    return Ok(CoopTierupRun {
                        owner: Owner::Warm(s.back.clone()),
                        pb: Some(rt.pb),
                        vm_fs: rt.vm_fs,
                        programs: leaves,
                        shared: wc.shared,
                        frame: rt.caps.frame,
                        entry_ret_ty: ret_ty,
                        ..CoopTierupRun::over(run)
                    });
                }
                Err(_) => return Err(STATUS_TRAP),
                Ok(_) => wc.leaf_declined = true,
            }
        }
        if wc.regions.is_none() {
            wc.regions = Some(coop_emit_for(
                &s.module,
                wc.shared,
                WARM_MAPPED_LOG2,
                false,
            )?);
        }
        let r = wc.regions.as_ref().expect("emitted above");
        let mut rt = rt_for(&wc.m, &wc.engine)?;
        if r.all_shimmable {
            rt.cfg.jit_table_log2 = r.table_log2;
        }
        if r.jit_importer && r.all_shimmable {
            rt.cfg.jit_wasm_emitter = Some(runtime_unit_emitter(
                wc.shared,
                WARM_MAPPED_LOG2,
                r.table_log2,
            ));
        }
        let programs = Programs::default();
        let tierup = temen_runtime::TierUpConfig {
            root_fallback: None,
            root: r.program_emit(),
            leaf: None,
            modules: Some(module_emitter(programs.clone(), wc.shared, false)),
        };
        let run = temen_runtime::CoopPump::new_with_tierup(
            wc.engine.clone(),
            s.eval_fn,
            &args,
            rt.cfg,
            tierup,
        )
        .map_err(|_| STATUS_TRAP)?;
        Ok(CoopTierupRun {
            owner: Owner::Warm(s.back.clone()),
            pb: Some(rt.pb),
            vm_fs: rt.vm_fs,
            programs,
            shared: wc.shared,
            emitted_wasm: std::sync::Arc::clone(&r.wasm),
            sigs: wc
                .m
                .funcs
                .iter()
                .map(|f| (f.params.clone(), f.results.clone()))
                .collect(),
            frame: rt.caps.frame,
            entry_ret_ty: ret_ty,
            paged: r.paged,
            spill: spill_region(r.spill),
            ..CoopTierupRun::over(run)
        })
    })();
    match prepared {
        Ok(session) => {
            install_coop_session(session);
            set(STATUS_OK);
            0
        }
        Err(status) => {
            set(status);
            -status
        }
    }
}

/// Decode the module at `[mod_ptr, mod_len)` and run function 0 under the **POSIX personality** (see
/// [`onramp_posix_exec`]) — the entry the real `temen-posix` shell runs through in the playground. Same
/// capture/accessor contract as [`temen_run_onramp`]: seed stdin from `[stdin_ptr, stdin_len)`, read the
/// captured streams via `temen_stdout_ptr`+`temen_stdout_len` / `temen_stderr_ptr`+`temen_stderr_len`, the
/// exit code via [`temen_exit_code`], and the status via [`temen_status`]. Returns the guest's `i64`
/// result. Shares the `OUT`/`ERR`/`EXIT_CODE` capture slots with `temen_run_onramp` — read them before
/// the next call either export makes.
#[no_mangle]
pub extern "C" fn temen_run_onramp_posix(
    mod_ptr: *const u8,
    mod_len: usize,
    stdin_ptr: *const u8,
    stdin_len: usize,
) -> i64 {
    // SAFETY: the host guarantees both ranges are live `temen_alloc`ations it just filled.
    let bytes = unsafe { core::slice::from_raw_parts(mod_ptr, mod_len) };
    let stdin: &[u8] = if stdin_ptr.is_null() || stdin_len == 0 {
        &[]
    } else {
        unsafe { core::slice::from_raw_parts(stdin_ptr, stdin_len) }
    };
    let m = match temen_encode::decode_module(bytes) {
        Ok(m) => m,
        Err(_) => return PbOutcome::refused(STATUS_DECODE_ERR).publish(),
    };
    onramp_posix_exec(&m, stdin).publish()
}

/// A **registry blob** of `entries` ([`blob_entries`] reads one): the framing a host uses to hand
/// the cdylib a whole set in one buffer, and that a prebuilt set (the nim library, #958) ships in.
pub fn registry_blob(entries: &[(&str, &[u8])]) -> Vec<u8> {
    let len = |n: usize| (n as u32).to_le_bytes();
    let mut out = len(entries.len()).to_vec();
    for (name, bytes) in entries {
        out.extend(len(name.len()));
        out.extend(name.as_bytes());
        out.extend(len(bytes.len()));
        out.extend(*bytes);
    }
    out
}

/// The entries of a **registry blob** a host builds: all integers little-endian, a `u32` entry
/// count, then per entry a `u32` name length + that many UTF-8 name bytes + a `u32` length + that
/// many bytes. One buffer carries a whole set (a shell's commands, a tree's files) through one pair
/// of arguments. Defensive: reading stops at the first entry that is truncated or not UTF-8, rather
/// than trapping.
pub fn blob_entries(bytes: &[u8]) -> Vec<(&str, &[u8])> {
    let rd_u32 = |at: usize| -> Option<usize> {
        bytes
            .get(at..at + 4)
            .map(|s| u32::from_le_bytes([s[0], s[1], s[2], s[3]]) as usize)
    };
    let mut out = Vec::new();
    let Some(count) = rd_u32(0) else {
        return out;
    };
    let mut off = 4usize;
    for _ in 0..count {
        let Some(nlen) = rd_u32(off) else { break };
        let Some(name) = bytes.get(off + 4..off + 4 + nlen) else {
            break;
        };
        let Ok(name) = core::str::from_utf8(name) else {
            break;
        };
        off += 4 + nlen;
        let Some(len) = rd_u32(off) else { break };
        let Some(body) = bytes.get(off + 4..off + 4 + len) else {
            break;
        };
        off += 4 + len;
        out.push((name, body));
    }
    out
}

/// Parse the shell's **PATH-registry blob** ([`blob_entries`]) into `(name, module)` pairs. It bundles
/// the `__stage` ring-filter runner and every external command (`primes`, …) into one buffer so
/// `temen_run_shell` takes a single extra arg. An entry whose module fails to decode is dropped
/// rather than trapping — the shell still runs, just without the affected command.
fn parse_shell_cmds(bytes: &[u8]) -> Vec<(String, temen_ir::Module)> {
    blob_entries(bytes)
        .into_iter()
        .filter_map(|(name, b)| Some((name.to_string(), temen_encode::decode_module(b).ok()?)))
        .collect()
}

/// Decode the module at `[mod_ptr, mod_len)` and run it as the **`temen-posix` shell** (see
/// [`posix_shell_exec`]) with `[stdin_ptr, stdin_len)` as the script — the playground's shell card.
/// `[cmds_ptr, cmds_len)`, when non-empty, is the **PATH-registry blob** ([`parse_shell_cmds`]): the
/// `__stage` ring-filter runner (so `cat f | sort | uniq` takes the **concurrent ring path** — op 11 +
/// `SharedRegion` + futex) and any **external commands** (`primes N`, …) the shell `exec`s as op-13
/// §14 children. Pass `cmds_len = 0` to run bare (memfs pipelines, no external commands). Same
/// capture/accessor contract as [`temen_run_onramp`]: read the captured stdout via `temen_stdout_ptr`+
/// `temen_stdout_len`, the exit code via [`temen_exit_code`], the status via [`temen_status`]. Returns the
/// guest's `i64` result. Shares the `OUT`/`ERR`/`EXIT_CODE` capture slots with the other run exports —
/// read them before the next call.
#[no_mangle]
pub extern "C" fn temen_run_shell(
    mod_ptr: *const u8,
    mod_len: usize,
    stdin_ptr: *const u8,
    stdin_len: usize,
    cmds_ptr: *const u8,
    cmds_len: usize,
) -> i64 {
    // SAFETY: the host guarantees both ranges are live `temen_alloc`ations it just filled.
    let bytes = unsafe { core::slice::from_raw_parts(mod_ptr, mod_len) };
    let stdin: &[u8] = if stdin_ptr.is_null() || stdin_len == 0 {
        &[]
    } else {
        unsafe { core::slice::from_raw_parts(stdin_ptr, stdin_len) }
    };
    let m = match temen_encode::decode_module(bytes) {
        Ok(m) => m,
        Err(_) => return PbOutcome::refused(STATUS_DECODE_ERR).publish(),
    };
    // The PATH registry (`__stage` + external commands). A truncated/undecodable blob is non-fatal:
    // `parse_shell_cmds` drops the bad entries and the shell runs with whatever registered.
    let owned = if cmds_ptr.is_null() || cmds_len == 0 {
        Vec::new()
    } else {
        let cb = unsafe { core::slice::from_raw_parts(cmds_ptr, cmds_len) };
        parse_shell_cmds(cb)
    };
    let cmds: Vec<(&str, &temen_ir::Module)> = owned.iter().map(|(n, m)| (n.as_str(), m)).collect();
    posix_shell_exec_with(&m, stdin, &cmds).publish()
}

/// Decode the module at `[mod_ptr, mod_len)` and run it as **real GNU bash** (see [`bash_exec_with`]) —
/// the playground's bash card (#1080). `[cmd_ptr, cmd_len)` is the script, run as
/// `bash -c '<script>'` (multi-line scripts are fine — `-c` takes newlines); `[stdin_ptr, stdin_len)`
/// seeds the personality's `read(0, …)`. `[bins_ptr, bins_len)`, when non-empty, is the **`/bin`
/// registry blob** in the same layout [`parse_shell_cmds`] reads (u32 count, then per entry u32
/// name-length + UTF-8 name + u32 module-length + encoded-module bytes), with full paths as names
/// (`/bin/echo`, …): each module is granted and registered as a filesystem executable, so bash's
/// `fork → execve("/bin/echo")` resolves to a separate compiled child (the #1080 image-replace on the
/// bytecode cooperative engine). Each command's declared window rides in its own module (no per-entry
/// size field). Same capture/accessor contract as [`temen_run_shell`]: stdout via `temen_stdout_ptr`+
/// `temen_stdout_len`, stderr via `temen_stderr_*`, the exit code via `temen_exit_code`, the status via
/// `temen_status` (0 = OK, 5 = clean `exit`). Returns the guest's `i64` result.
#[no_mangle]
pub extern "C" fn temen_run_bash(
    mod_ptr: *const u8,
    mod_len: usize,
    cmd_ptr: *const u8,
    cmd_len: usize,
    stdin_ptr: *const u8,
    stdin_len: usize,
    bins_ptr: *const u8,
    bins_len: usize,
) -> i64 {
    let slice = |p: *const u8, n: usize| -> &'static [u8] {
        if p.is_null() || n == 0 {
            &[]
        } else {
            // SAFETY: the host guarantees the range is a live `temen_alloc`ation it just filled.
            unsafe { core::slice::from_raw_parts(p, n) }
        }
    };
    // #1144 — decode+verify+compile the ~2.2 MB bash module once and reuse across Runs (the card
    // re-sends the same bytes every Run). A miss (first Run, or a rebuilt asset) fills the slot; hits
    // are free.
    let (m, eng) = match cached_bash_engine(slice(mod_ptr, mod_len)) {
        Ok(p) => p,
        Err(status) => return PbOutcome::refused(status).publish(),
    };
    let cmd = slice(cmd_ptr, cmd_len);
    let stdin = slice(stdin_ptr, stdin_len);
    // The /bin registry. A truncated/undecodable blob is non-fatal (`parse_shell_cmds` drops the bad
    // entries): bash runs, and an unresolvable command reports `not found` — the same degradation as
    // the shell card. Each command's window log2 comes from its own decoded module.
    let owned = parse_shell_cmds(slice(bins_ptr, bins_len));
    let commands: Vec<(temen_runtime::Engine, Vec<&str>)> = owned
        .iter()
        .filter_map(|(n, cm)| {
            temen_runtime::compile_bytecode(cm)
                .ok()
                .map(|e| (e, vec![n.as_str()]))
        })
        .collect();
    bash_run_over_engine(m, eng, &[b"bash", b"-c", cmd], stdin, &commands).publish()
}

/// #1122 — the live interactive bash session's control block, shared between the **session
/// Worker** (which blocks inside [`temen_bash_session`] for the whole session) and the **control
/// Worker** (which calls [`temen_bash_feed`]/[`temen_bash_drain`]/[`temen_bash_exited`] from its
/// own instantiation of this module over the same shared linear memory — statics live in that
/// memory, so both see this cell). A `Mutex`, never a `RefCell`: the two Workers are real wasm
/// threads.
struct BashSession {
    posix: temen_posix::Posix,
    /// How much of the personality's accumulated stdout/stderr the control Worker has drained.
    out_off: usize,
    err_off: usize,
    /// How much of the **interleaved terminal transcript** (`kind` 2 — prompt, echo, and output in
    /// arrival order, what a terminal shows; readline's echo rides fd 2, so the two-stream view
    /// reorders it against command output) has been drained.
    tx_off: usize,
    /// `None` while the session runs; the exit code once it finished.
    exit: Option<i32>,
}
static BASH_SESSION: std::sync::Mutex<Option<BashSession>> = std::sync::Mutex::new(None);
/// #1122 — **type-ahead**: keystrokes fed before the session Worker has published its session
/// (the two Workers start concurrently, so the race is real) queue here and flush into the
/// terminal the moment [`temen_bash_session`] publishes — exactly a real terminal's type-ahead.
static BASH_TYPEAHEAD: std::sync::Mutex<Vec<u8>> = std::sync::Mutex::new(Vec::new());

/// #1122 route (b) — run **interactive `bash -i`** to completion on `temen-runtime` (Cooperative
/// mode), over the #797 controlling terminal, with `external_wake` armed.
#[no_mangle]
pub extern "C" fn temen_bash_session(
    mod_ptr: *const u8,
    mod_len: usize,
    bins_ptr: *const u8,
    bins_len: usize,
) -> i32 {
    par_install_panic_capture(); // I22: a mid-session engine panic self-identifies (FILE:LINE) not a bare `unreachable`
    let slice = |p: *const u8, n: usize| -> &'static [u8] {
        if p.is_null() || n == 0 {
            &[]
        } else {
            // SAFETY: the host guarantees the range is a live `temen_alloc`ation it just filled.
            unsafe { core::slice::from_raw_parts(p, n) }
        }
    };
    // #1144 — reuse the decoded+compiled bash program across sessions (same cache as `temen_run_bash`).
    let Ok((m, eng)) = cached_bash_engine(slice(mod_ptr, mod_len)) else {
        return -1;
    };
    let owned = parse_shell_cmds(slice(bins_ptr, bins_len));
    let commands: Vec<(temen_runtime::Engine, Vec<&str>)> = owned
        .iter()
        .filter_map(|(n, cm)| {
            temen_runtime::compile_bytecode(cm)
                .ok()
                .map(|e| (e, vec![n.as_str()]))
        })
        .collect();
    let env = bash_env(true);
    let Some((cfg, posix)) = posix_runtime_build(
        m,
        &eng,
        &[b"bash", b"-i"],
        &env,
        &[],
        &commands,
        true,
        false,
    ) else {
        return -1;
    };
    // The card's pane is a TERMINAL: arm the interleaved transcript so `temen_bash_drain(2)` hands it
    // prompt, echo, and output in arrival order (the #802 rung-3 sink).
    posix.enable_transcript();
    // Publish the session BEFORE entering the run: from here the control Worker's feed/drain reach
    // the live personality. (The session lock is never held while the engine runs or feeds.)
    *BASH_SESSION.lock().unwrap_or_else(|e| e.into_inner()) = Some(BashSession {
        posix: posix.clone(),
        out_off: 0,
        err_off: 0,
        tx_off: 0,
        exit: None,
    });
    // Flush the type-ahead: keystrokes that raced this Worker's startup queued in
    // [`BASH_TYPEAHEAD`] — deposit them into the (already enabled) terminal now, so bash's first
    // read finds them, exactly like typing ahead of a slow shell.
    let ahead = std::mem::take(&mut *BASH_TYPEAHEAD.lock().unwrap_or_else(|e| e.into_inner()));
    if !ahead.is_empty() {
        posix.feed_terminal(&ahead);
    }
    let out = temen_runtime::run(eng, 0, &[], cfg);
    let code = match out.exit {
        temen_kernel::ContextExit::Returned(_) => 0,
        temen_kernel::ContextExit::Exited(c)
        | temen_kernel::ContextExit::Trapped(temen_kernel::Trap::Exit(c)) => c,
        temen_kernel::ContextExit::Trapped(_) => -2,
    };
    if let Some(s) = BASH_SESSION
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_mut()
    {
        s.exit = Some(code);
    }
    code
}

/// #1122 — deliver keystrokes into the live session's terminal (the #797 feed-time line
/// discipline: canonical editing, echo, `^C`/`^D` handling). Called by the control Worker; a call
/// with no live session is a no-op.
#[no_mangle]
pub extern "C" fn temen_bash_feed(ptr: *const u8, len: usize) {
    let bytes = if ptr.is_null() || len == 0 {
        return;
    } else {
        // SAFETY: the host guarantees the range is a live allocation it just filled.
        unsafe { core::slice::from_raw_parts(ptr, len) }
    };
    // Clone the Posix handle out and RELEASE the session lock before feeding: `feed_terminal`
    // takes the personality's world locks, which the running session also takes — feeding under
    // the session lock would couple the two lock orders for no benefit.
    let px = BASH_SESSION
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .map(|s| s.posix.clone());
    match px {
        Some(px) => px.feed_terminal(bytes),
        // No session published yet (the session Worker is still starting): queue as type-ahead —
        // [`temen_bash_session`] flushes it the moment the terminal is live. Dropping these bytes
        // would eat the user's (or the E2E's) first line.
        None => BASH_TYPEAHEAD
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .extend_from_slice(bytes),
    }
}

/// #1122 — drain the session's NEW output bytes (`kind` 0 = the personality's stdout, 1 = stderr
/// — bash's prompt lands on stderr, 2 = the **interleaved terminal transcript**: fd 1 + fd 2 + the
/// line discipline's echo in arrival order, the stream a terminal pane should render) into
/// `[buf, cap)`; returns how many bytes were copied and advances that kind's drain offset. `0` =
/// nothing new (or no live session).
#[no_mangle]
pub extern "C" fn temen_bash_drain(kind: i32, buf: *mut u8, cap: usize) -> usize {
    if buf.is_null() || cap == 0 {
        return 0;
    }
    let mut g = BASH_SESSION.lock().unwrap_or_else(|e| e.into_inner());
    let Some(s) = g.as_mut() else { return 0 };
    let (bytes, off) = match kind {
        0 => (s.posix.stdout(), &mut s.out_off),
        1 => (s.posix.stderr(), &mut s.err_off),
        _ => (s.posix.transcript(), &mut s.tx_off),
    };
    let fresh = &bytes[(*off).min(bytes.len())..];
    let n = fresh.len().min(cap);
    // SAFETY: the host guarantees `[buf, cap)` is a live allocation owned by the caller.
    unsafe { core::ptr::copy_nonoverlapping(fresh.as_ptr(), buf, n) };
    *off += n;
    n
}

/// #1122 — the session's state: `-1` while it runs (or before one started), else its exit code.
#[no_mangle]
pub extern "C" fn temen_bash_exited() -> i32 {
    BASH_SESSION
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .and_then(|s| s.exit)
        .unwrap_or(-1)
}

// === #1122 route (a) — the cooperative SUSPEND/RESUME bash session =============================
// The interactive card's other driver: no session Worker blocked on a doorbell, no cross-Worker
// wake — the run is a resumable [`temen_runtime::CoopPump`] this thread PUMPS.

struct BashCoopSession {
    run: temen_runtime::CoopPump,
    posix: temen_posix::Posix,
    /// How much of the interleaved terminal transcript the embedder has drained.
    tx_off: usize,
    /// `None` while the session runs; the exit code once it finished (`-2` = engine trap).
    exit: Option<i32>,
}
static mut BASH_COOP: Option<BashCoopSession> = None;

/// `temen_bash_coop_pump` results.
pub const BASH_COOP_IDLE: i32 = 0;
pub const BASH_COOP_DONE: i32 = 1;
pub const BASH_COOP_TRAP: i32 = 2;

/// Open an interactive `bash -i` session on the suspend/resume driver over `[mod_ptr, mod_len)` (the
/// same cached decode+compile as `temen_bash_session`) with the `/bin` registry blob
/// `[bins_ptr, bins_len)`. Returns `0`, or `-1` for a module that doesn't decode / isn't bash-shaped,
/// `-2` if scheduling trapped. Idempotent: closes any prior session. Nothing runs yet — call
/// `temen_bash_coop_pump` to reach the first prompt.
#[no_mangle]
pub extern "C" fn temen_bash_coop_open(
    mod_ptr: *const u8,
    mod_len: usize,
    bins_ptr: *const u8,
    bins_len: usize,
) -> i32 {
    par_install_panic_capture();
    temen_bash_coop_close();
    let slice = |p: *const u8, n: usize| -> &'static [u8] {
        if p.is_null() || n == 0 {
            &[]
        } else {
            // SAFETY: the host guarantees the range is a live `temen_alloc`ation it just filled.
            unsafe { core::slice::from_raw_parts(p, n) }
        }
    };
    let Ok((m, eng)) = cached_bash_engine(slice(mod_ptr, mod_len)) else {
        return -1;
    };
    let owned = parse_shell_cmds(slice(bins_ptr, bins_len));
    let commands: Vec<(temen_runtime::Engine, Vec<&str>)> = owned
        .iter()
        .filter_map(|(n, cm)| {
            temen_runtime::compile_bytecode(cm)
                .ok()
                .map(|e| (e, vec![n.as_str()]))
        })
        .collect();
    let env = bash_env(true);
    let Some((cfg, posix)) = posix_runtime_build(
        m,
        &eng,
        &[b"bash", b"-i"],
        &env,
        &[],
        &commands,
        true,
        false,
    ) else {
        return -1;
    };
    posix.enable_transcript();
    let run = match temen_runtime::CoopPump::new(eng, 0, &[], cfg) {
        Ok(r) => r,
        Err(_) => return -2,
    };
    // SAFETY: single-threaded access to the session statics (one Worker owns this driver).
    unsafe {
        *core::ptr::addr_of_mut!(BASH_COOP) = Some(BashCoopSession {
            run,
            posix,
            tx_off: 0,
            exit: None,
        });
    }
    0
}

/// Pump the session: run until every task is parked on terminal input (`BASH_COOP_IDLE` — feed and
/// pump again), the shell exited (`BASH_COOP_DONE` — read the code with `temen_bash_coop_exit`), or
/// the engine trapped (`BASH_COOP_TRAP`). `-1` with no live session.
#[no_mangle]
pub extern "C" fn temen_bash_coop_pump() -> i32 {
    // SAFETY: single-threaded access to the session statics.
    let Some(s) = (unsafe { (*core::ptr::addr_of_mut!(BASH_COOP)).as_mut() }) else {
        return -1;
    };
    if s.exit.is_some() {
        return BASH_COOP_DONE;
    }
    match pump_clockless(&mut s.run) {
        temen_runtime::PumpStep::Done(out) => match out.exit {
            temen_kernel::ContextExit::Returned(_) => {
                s.exit = Some(0);
                BASH_COOP_DONE
            }
            temen_kernel::ContextExit::Exited(code)
            | temen_kernel::ContextExit::Trapped(temen_kernel::Trap::Exit(code)) => {
                s.exit = Some(code);
                BASH_COOP_DONE
            }
            temen_kernel::ContextExit::Trapped(_) => {
                s.exit = Some(-2);
                BASH_COOP_TRAP
            }
        },
        _ => BASH_COOP_IDLE,
    }
}

/// Deliver keystrokes into the session's terminal (the #797 feed-time line discipline: canonical
/// editing, echo, `^C`/`^D`/`^Z`). Does not pump — call `temen_bash_coop_pump` after. A call with no
/// live session is a no-op.
#[no_mangle]
pub extern "C" fn temen_bash_coop_feed(ptr: *const u8, len: usize) {
    if ptr.is_null() || len == 0 {
        return;
    }
    // SAFETY: the host guarantees the range is a live allocation it just filled.
    let bytes = unsafe { core::slice::from_raw_parts(ptr, len) };
    // SAFETY: single-threaded access to the session statics.
    if let Some(s) = unsafe { (*core::ptr::addr_of_mut!(BASH_COOP)).as_ref() } {
        s.posix.feed_terminal(bytes);
    }
}

/// Drain the session's NEW interleaved terminal transcript bytes (prompt, echo, output in arrival
/// order) into `[buf, cap)`; returns how many were copied. `0` = nothing new (or no live session).
#[no_mangle]
pub extern "C" fn temen_bash_coop_drain(buf: *mut u8, cap: usize) -> usize {
    if buf.is_null() || cap == 0 {
        return 0;
    }
    // SAFETY: single-threaded access to the session statics.
    let Some(s) = (unsafe { (*core::ptr::addr_of_mut!(BASH_COOP)).as_mut() }) else {
        return 0;
    };
    let bytes = s.posix.transcript();
    let fresh = &bytes[s.tx_off.min(bytes.len())..];
    let n = fresh.len().min(cap);
    // SAFETY: the host guarantees `[buf, cap)` is a live allocation owned by the caller.
    unsafe { core::ptr::copy_nonoverlapping(fresh.as_ptr(), buf, n) };
    s.tx_off += n;
    n
}

/// The session's exit code once `temen_bash_coop_pump` returned `BASH_COOP_DONE`; `-1` while it runs
/// (or with no session).
#[no_mangle]
pub extern "C" fn temen_bash_coop_exit() -> i32 {
    // SAFETY: single-threaded access to the session statics.
    unsafe { (*core::ptr::addr_of_mut!(BASH_COOP)).as_ref() }
        .and_then(|s| s.exit)
        .unwrap_or(-1)
}

/// Tear the session down (idempotent).
#[no_mangle]
pub extern "C" fn temen_bash_coop_close() {
    // SAFETY: single-threaded access to the session statics.
    unsafe {
        *core::ptr::addr_of_mut!(BASH_COOP) = None;
    }
}

/// **In-browser link + run of a frontend-emitted program** (docs/TEMEN_BROWSER_PLAN.md option (b)):
/// the live-editing path, language-agnostic. Given a **program** unit and a **library** unit —
/// each either TEMEN-IR **text** or a **binary object** (`.temeno` bytes, the v9 object dialect;
/// told apart by the `Temen\0` magic, so the two params mix freely) — and the name of the export
/// to run, this loads both, links them (`link_with_manifest`), wraps the named entry in a
/// powerbox `_start` (`synth_manifest_start`), verifies, and runs it through the same on-ramp
/// powerbox as [`temen_run_onramp`] — so freshly-emitted source runs without a native link/encode
/// step. Results are read back through the same accessors (`temen_stdout_ptr`/`_len`,
/// `temen_status`, `temen_exit_code`).
///
/// This is the generic browser counterpart to the native link path: **nothing here is specific to
/// any source language.** A program's own-data addresses ride in its module text as `data.self
/// <offset>` instructions (resolved to the program unit's assigned window base by the linker), so no
/// separate relocation buffer is passed — the self-describing link forms replaced the old
/// `(func, block, inst)` reloc table. A frontend's own wire format (what it names its entry export,
/// which blob is its runtime) stays entirely on the caller's side.
///
/// The program is linked as unit 1 (its func 0 exported under `entry_name`) against the library as
/// unit 0 (re-exporting the library's own inline exports), so the program's calls into the library
/// resolve by name.
///
/// Decodes the library on **every** call. A host that runs many programs against one unchanging
/// library (a language playground) should open it once with [`temen_link_lib_open`] and run through
/// [`temen_link_run_lib`] on its handle instead (#1373) — same link, same result accessors, minus the
/// per-run decode.
#[no_mangle]
pub extern "C" fn temen_link_run(
    prog_ptr: *const u8,
    prog_len: usize,
    lib_ptr: *const u8,
    lib_len: usize,
    entry_ptr: *const u8,
    entry_len: usize,
    stdin_ptr: *const u8,
    stdin_len: usize,
) -> i64 {
    let lib = match link_load_unit(link_slice(lib_ptr, lib_len)) {
        Ok(m) => m,
        Err(e) => {
            link_failed(LinkFailure::decode(format!("the library {e}")));
            return 0;
        }
    };
    let lib_exports = link_lib_exports(&lib);
    let unit = temen_ir::LinkUnitRef {
        module: &lib,
        exports: &lib_exports,
        data_exports: &lib.data_exports,
        live: None,
    };
    link_run_stash(
        prog_ptr,
        prog_len,
        entry_ptr,
        entry_len,
        stdin_ptr,
        stdin_len,
        |program, entry| link_program(unit, program, entry),
    )
}

/// The **resident link libraries** (#1373): decoded library units [`temen_link_lib_open`] keeps
/// between [`temen_link_run_lib`] calls, so a host linking many programs against one (or a few)
/// runtimes pays each library's decode once instead of on every run (measured ~35% of the browser's
/// per-run link floor). Handle-addressed so a frontend with two runtimes — jacl's `jaclrt` for
/// programs and `jaclrt_staging` for macro bodies — keeps both resident instead of thrashing one slot.
struct LinkLib {
    module: temen_ir::Module,
    /// The library's inline exports as link symbols (`name → local funcidx`), computed once.
    exports: Vec<(String, temen_ir::FuncIdx)>,
}

static mut LINK_LIBS: Vec<Option<LinkLib>> = Vec::new();

/// #1373 / #2168 — what the engine keeps for one list of resident libraries a host links programs
/// against ([`temen_link_lib_open`] handles, in linking order): the libraries **laid out once**
/// ([`temen_ir::link_base`]), so a run copies only what its program reaches ([`base_live`]).
/// Built on the list's first link, dropped when a library in it closes.
struct LinkSet {
    handles: Vec<i32>,
    /// The base and its exports, or `None` when the libraries can't be laid out on their own: each
    /// program then links against the libraries themselves.
    base: Option<(temen_ir::Module, Vec<(String, temen_ir::FuncIdx)>)>,
}

static mut LINK_SETS: Vec<LinkSet> = Vec::new();

/// How many handle lists keep a [`LinkSet`] — jacl links against two resident runtimes in turn. The
/// oldest goes when a new list would pass this.
const LINK_SETS_MAX: usize = 4;

/// Decode a **library** unit (text or binary, sniffed like [`temen_link_run`]'s params) and keep it
/// resident for [`temen_link_run_lib`]. Returns its handle (`>= 0`; the lowest free slot) or `-1` on a
/// decode failure ([`STATUS_DECODE_ERR`] in [`temen_status`], nothing resident). The bytes are copied
/// out (decoded), so the host may `temen_dealloc` them right after this returns.
///
/// A resident library is linked *into* the program being debugged, never debugged as one, so its
/// module-scoped globals are implementation internals: their debug vars are dropped here (#1806).
/// Otherwise every frame's Locals and the shared-state `globals` list would carry them beside the
/// program's own (a playground libc's `__pg_std`, `__pg_rng`, …). The library's line table and its
/// functions' locals stay, so a step into it still shows where it is — and every one of its files is
/// marked library code (`lib_files`, #2341), so a debugger shows its frames as library frames and
/// steps past them under just-my-code. `link` carries the mark into every program linked against it.
#[no_mangle]
pub extern "C" fn temen_link_lib_open(lib_ptr: *const u8, lib_len: usize) -> i32 {
    let set = |s: i32| unsafe { LAST_STATUS = s };
    let mut module = match link_load_unit(link_slice(lib_ptr, lib_len)) {
        Ok(m) => m,
        Err(e) => {
            link_failed(LinkFailure::decode(format!("the library {e}")));
            return -1;
        }
    };
    make_resident(&mut module);
    let exports = link_lib_exports(&module);
    // SAFETY: single-threaded wasm; exclusive access to the resident table.
    let libs = unsafe { &mut *core::ptr::addr_of_mut!(LINK_LIBS) };
    let lib = Some(LinkLib { module, exports });
    let h = match libs.iter().position(Option::is_none) {
        Some(i) => {
            libs[i] = lib;
            i
        }
        None => {
            libs.push(lib);
            libs.len() - 1
        }
    };
    set(STATUS_OK);
    h as i32
}

/// What a library unit becomes as it goes resident ([`temen_link_lib_open`]): its module-scoped
/// globals' debug vars dropped (#1806), and every one of its files marked library code (#2341).
pub fn make_resident(module: &mut temen_ir::Module) {
    if let Some(debug) = module.debug_info.as_mut() {
        debug.vars.retain(|v| v.func != temen_ir::GLOBAL_SCOPE);
        debug.lib_files = (0..debug.files.len() as u32).collect();
    }
}

/// Drop the resident library `handle` ([`temen_link_lib_open`]). Unknown / already-closed handles are
/// a no-op.
#[no_mangle]
pub extern "C" fn temen_link_lib_close(handle: i32) {
    // SAFETY: single-threaded wasm; exclusive access to the resident table.
    let libs = unsafe { &mut *core::ptr::addr_of_mut!(LINK_LIBS) };
    if let Some(slot) = usize::try_from(handle).ok().and_then(|h| libs.get_mut(h)) {
        *slot = None;
    }
    // A handle is reused for the next library opened, so nothing laid out from this one may outlive it.
    // SAFETY: single-threaded wasm; exclusive access to the link sets.
    let sets = unsafe { &mut *core::ptr::addr_of_mut!(LINK_SETS) };
    sets.retain(|set| !set.handles.contains(&handle));
}

/// [`temen_link_run`] against the **resident** library `handle` ([`temen_link_lib_open`]): load only
/// the program unit, link it as unit 1 against the resident unit 0, synthesize `_start`, verify, run —
/// the same pipeline and result accessors as [`temen_link_run`], minus the library decode. An unknown
/// or closed handle: [`STATUS_UNSUPPORTED`] and `0`.
#[no_mangle]
pub extern "C" fn temen_link_run_lib(
    handle: i32,
    prog_ptr: *const u8,
    prog_len: usize,
    entry_ptr: *const u8,
    entry_len: usize,
    stdin_ptr: *const u8,
    stdin_len: usize,
) -> i64 {
    link_run_handles(
        &[handle],
        prog_ptr,
        prog_len,
        entry_ptr,
        entry_len,
        stdin_ptr,
        stdin_len,
    )
}

fn link_slice(p: *const u8, n: usize) -> &'static [u8] {
    if p.is_null() || n == 0 {
        &[]
    } else {
        // SAFETY: the host passes a live `temen_alloc`ation of `n` bytes.
        unsafe { core::slice::from_raw_parts(p, n) }
    }
}

/// A unit is binary iff it opens with the container magic (`Temen\0`) — text IR can't start with a
/// NUL, so the sniff is unambiguous. Binary rides `decode_unit` (the object dialect; a resolved
/// runnable module is a degenerate unit and loads fine), text rides the parser. The error says why the
/// bytes don't load, for a link entry to report (#2297).
fn link_load_unit(bytes: &[u8]) -> Result<temen_ir::Module, String> {
    if temen_encode::wire::is_module_blob(bytes) {
        temen_encode::decode_unit(bytes).map_err(|e| format!("does not decode: {e:?}"))
    } else {
        let text = core::str::from_utf8(bytes)
            .map_err(|_| "is neither an encoded unit nor UTF-8 text".to_string())?;
        temen_text::parse_module(text).map_err(|e| format!("does not parse: {e}"))
    }
}

/// Why a link entry failed: the `STATUS_*` it reports in [`temen_status`], and the reason, which the
/// entry leaves on the stderr slot ([`temen_stderr_ptr`]/[`temen_stderr_len`]) — "multiple definition
/// of `strlen`" where the status alone says only that the link was refused (#2297).
#[derive(Debug)]
pub struct LinkFailure {
    pub status: i32,
    pub message: String,
}

impl LinkFailure {
    fn unsupported(message: impl Into<String>) -> Self {
        LinkFailure {
            status: STATUS_UNSUPPORTED,
            message: message.into(),
        }
    }

    fn decode(message: impl Into<String>) -> Self {
        LinkFailure {
            status: STATUS_DECODE_ERR,
            message: message.into(),
        }
    }

    /// The report of a run the link never started: its status, and why on stderr.
    fn report(self) -> PbOutcome {
        PbOutcome {
            stderr: self.message.into_bytes(),
            ..PbOutcome::refused(self.status)
        }
    }
}

/// Report a failed link entry: its status in [`temen_status`], its reason on the stderr slot, and
/// nothing of an earlier run. Returns the status, for the entry to hand back in its own convention.
fn link_failed(f: LinkFailure) -> i32 {
    let status = f.status;
    f.report().publish();
    status
}

fn link_lib_exports(lib: &temen_ir::Module) -> Vec<(String, temen_ir::FuncIdx)> {
    lib.exports
        .iter()
        .map(|e| (e.name.clone(), e.func))
        .collect()
}

/// **Link a program against a library and hand back the linked program's IR text** (#1392) — the
/// *debugger* path, the twin of [`temen_link_run`]'s run path. A host that wants to **step** a
/// separately-compiled program passes this text to its DAP session (`programText`): the linker now
/// merges both units' debug info, and the text waist carries it, so stepping and variable
/// inspection work across the link. Read the text back through [`temen_stdout_ptr`] /
/// [`temen_stdout_len`]; returns 0 on success, else a negative `STATUS_*` (also in [`LAST_STATUS`]).
///
/// This is what makes the seeded libc worth moving into a prebuilt unit: compiling the user's TU
/// against declarations alone is ~12x faster than compiling the libc bodies into it, and that win
/// now reaches debug sessions and not just release runs.
#[no_mangle]
pub extern "C" fn temen_link_text(
    prog_ptr: *const u8,
    prog_len: usize,
    lib_ptr: *const u8,
    lib_len: usize,
    entry_ptr: *const u8,
    entry_len: usize,
) -> i32 {
    let Ok(entry) = core::str::from_utf8(link_slice(entry_ptr, entry_len)) else {
        return -link_failed(LinkFailure::decode("the entry name is not UTF-8"));
    };
    let lib = match link_load_unit(link_slice(lib_ptr, lib_len)) {
        Ok(m) => m,
        Err(e) => return -link_failed(LinkFailure::decode(format!("the library {e}"))),
    };
    let program = match link_load_unit(link_slice(prog_ptr, prog_len)) {
        Ok(m) => m,
        Err(e) => return -link_failed(LinkFailure::decode(format!("the program unit {e}"))),
    };
    let lib_exports = link_lib_exports(&lib);
    let unit = temen_ir::LinkUnitRef {
        module: &lib,
        exports: &lib_exports,
        data_exports: &lib.data_exports,
        live: None,
    };
    match link_program(unit, &program, entry) {
        Ok(m) => {
            let text = temen_text::print_module(&m);
            // SAFETY: single-threaded wasm; the slot is read back only via the export accessors.
            unsafe {
                stash(&mut *core::ptr::addr_of_mut!(OUT), text.into_bytes());
                LAST_STATUS = STATUS_OK;
            }
            0
        }
        Err(f) => -link_failed(f),
    }
}

/// [`temen_link_text`] against the **resident** library `handle` ([`temen_link_lib_open`]) — the
/// debugger's twin of [`temen_link_run_lib`], and the shape the chibicc card wants (#1392): open the
/// prebuilt libc unit once, then each compile hands only the user's small program unit here and gets the
/// linked program's IR text (with both units' merged debug info) for its DAP session. Same accessors
/// and return convention as [`temen_link_text`]; an unknown or closed handle is
/// [`STATUS_UNSUPPORTED`].
#[no_mangle]
pub extern "C" fn temen_link_text_lib(
    handle: i32,
    prog_ptr: *const u8,
    prog_len: usize,
    entry_ptr: *const u8,
    entry_len: usize,
) -> i32 {
    link_lib_stash(&[handle], prog_ptr, prog_len, entry_ptr, entry_len, |m| {
        temen_text::print_module(m).into_bytes()
    })
}

/// Resolve a host-passed list of resident-library handles to borrowed link units (#1408). `None` if
/// any handle is unknown or closed — fail-closed, so a stale handle can never silently link against
/// whatever now occupies that slot.
fn resident_units(handles: &[i32]) -> Option<Vec<temen_ir::LinkUnitRef<'static>>> {
    // SAFETY: single-threaded wasm; the resident libraries are read (never mutated) for the link, and
    // the table lives for the instance (a `static mut`).
    let libs = unsafe { &*core::ptr::addr_of!(LINK_LIBS) };
    let mut out = Vec::with_capacity(handles.len());
    for &h in handles {
        let lib = usize::try_from(h)
            .ok()
            .and_then(|i| libs.get(i))
            .and_then(Option::as_ref)?;
        out.push(temen_ir::LinkUnitRef {
            module: &lib.module,
            exports: &lib.exports,
            data_exports: &lib.module.data_exports,
            live: None,
        });
    }
    Some(out)
}

/// The handle list a `*_libs` entry was handed: `count` `i32`s at `ptr`. An empty list is legal — a
/// program with no libraries links fine — and so is a null pointer with count 0.
fn handle_slice(ptr: *const i32, count: usize) -> &'static [i32] {
    if ptr.is_null() || count == 0 {
        &[]
    } else {
        // SAFETY: the host passes a live `temen_alloc`ation of `count` i32s it just filled.
        unsafe { core::slice::from_raw_parts(ptr, count) }
    }
}

/// [`temen_link_run_lib`] against **several** resident libraries (#1408): `handles` is `handles_len`
/// `i32`s in linking order, the program linked last. [`temen_link_lib_open`] could always keep many
/// libraries resident, but the single-handle entries could only ever link one — the case #1373
/// anticipated (a frontend with a program runtime *and* a macro-staging runtime), and the case a host
/// wants for a prebuilt libc alongside a prebuilt graphics unit. Same accessors and return convention
/// as [`temen_link_run_lib`]; an unknown or closed handle anywhere in the list declines the whole call
/// ([`STATUS_UNSUPPORTED`]).
#[no_mangle]
pub extern "C" fn temen_link_run_libs(
    handles_ptr: *const i32,
    handles_len: usize,
    prog_ptr: *const u8,
    prog_len: usize,
    entry_ptr: *const u8,
    entry_len: usize,
    stdin_ptr: *const u8,
    stdin_len: usize,
) -> i64 {
    link_run_handles(
        handle_slice(handles_ptr, handles_len),
        prog_ptr,
        prog_len,
        entry_ptr,
        entry_len,
        stdin_ptr,
        stdin_len,
    )
}

/// [`temen_link_text_lib`] against several resident libraries (#1408) — see [`temen_link_run_libs`]
/// for the handle list.
#[no_mangle]
pub extern "C" fn temen_link_text_libs(
    handles_ptr: *const i32,
    handles_len: usize,
    prog_ptr: *const u8,
    prog_len: usize,
    entry_ptr: *const u8,
    entry_len: usize,
) -> i32 {
    link_lib_stash(
        handle_slice(handles_ptr, handles_len),
        prog_ptr,
        prog_len,
        entry_ptr,
        entry_len,
        |m| temen_text::print_module(m).into_bytes(),
    )
}

/// [`temen_link_encode_lib`] against several resident libraries (#1408) — see
/// [`temen_link_run_libs`] for the handle list.
#[no_mangle]
pub extern "C" fn temen_link_encode_libs(
    handles_ptr: *const i32,
    handles_len: usize,
    prog_ptr: *const u8,
    prog_len: usize,
    entry_ptr: *const u8,
    entry_len: usize,
) -> i32 {
    link_lib_stash(
        handle_slice(handles_ptr, handles_len),
        prog_ptr,
        prog_len,
        entry_ptr,
        entry_len,
        temen_encode::encode_module,
    )
}

/// What an embedder grants the next on-ramp open on its thread beyond the on-ramp powerbox
/// ([`grant_onramp_caps`]). The open takes it ([`take_staged`]), so it serves that run alone.
#[derive(Default)]
struct Staged {
    /// #2219, #2579 — modules, each granted as a `Module` under its name: a card's
    /// `//// child: NAME.c` programs ([`temen_link_child_libs`]), or an embedder's child images
    /// ([`temen_onramp_stage_module`]).
    children: Vec<(String, temen_ir::Module)>,
    /// #2579 — the `"budget"` a spawn pays from, as `[fuel, mem, spawn]` ceilings
    /// ([`temen_onramp_stage_budget`]). Without one, a guest that spawns detached gets one window
    /// of `mem` ([`Host::grant_detached_spawn_caps`]).
    budget: Option<[i64; 3]>,
    /// #2579 — JS capabilities, answered inside the call ([`temen_onramp_stage_js_cap`]); slot `i`
    /// is the `i`-th.
    js: Vec<String>,
}

thread_local! {
    static STAGED: std::cell::RefCell<Staged> = std::cell::RefCell::new(Staged::default());
}

/// Take what is staged for this open, leaving nothing for the next.
fn take_staged() -> Staged {
    STAGED.with(|s| std::mem::take(&mut *s.borrow_mut()))
}

/// Hold `module` for the next on-ramp run on this thread, which grants it as a `Module` named `name`
/// (#2219): how a card's `//// child: NAME.c` program reaches its parent. Public so a native test
/// stages a card's child as the page does.
pub fn stage_child_program(name: &str, module: temen_ir::Module) {
    STAGED.with(|s| s.borrow_mut().children.push((name.to_string(), module)));
}

/// #2579 — stage the encoded module at `[mod_ptr, mod_len)` for the next on-ramp open on this
/// thread, which grants it as a `Module` named `[name_ptr, name_len)`: a child image the guest spawns
/// by name, as a native host's `grant_module` + `register_cap_name` give it. Returns `0`, or a
/// negative `STATUS_*` for a name that is not UTF-8 or a module that does not decode or verify.
#[no_mangle]
pub extern "C" fn temen_onramp_stage_module(
    name_ptr: *const u8,
    name_len: usize,
    mod_ptr: *const u8,
    mod_len: usize,
) -> i32 {
    let Ok(name) = core::str::from_utf8(link_slice(name_ptr, name_len)) else {
        return -STATUS_DECODE_ERR;
    };
    let Ok(m) = temen_encode::decode_module(link_slice(mod_ptr, mod_len)) else {
        return -STATUS_DECODE_ERR;
    };
    // A host grants only modules the verifier passed (`Host::grant_module`).
    if temen_verify::verify_module(&m).is_err() {
        return -STATUS_VERIFY_ERR;
    }
    stage_child_program(name, m);
    0
}

/// #2579 — stage the `"budget"` the next on-ramp open on this thread grants: a node with these
/// `fuel`, `mem` and `spawn` ceilings (`-1` = none of its own, [`Host::grant_budget`]), which a
/// guest's spawn pays from. It replaces the one window of `mem` a detached spawner gets by default.
#[no_mangle]
pub extern "C" fn temen_onramp_stage_budget(fuel: i64, mem: i64, spawn: i64) {
    STAGED.with(|s| s.borrow_mut().budget = Some([fuel, mem, spawn]));
}

/// #2579 — stage the JS capability `[name_ptr, name_len)` (UTF-8) for the next on-ramp open on this
/// thread, and return its **slot**: the key the page's `js_cap_call(slot, op, args, n, mem)`
/// dispatches on (the coop driver's `onCap`). It is answered inside the call, with the calling
/// guest's window through [`jspb::temen_jspb_read`] / [`jspb::temen_jspb_write`], and re-granted to
/// a child or fork twin like any forkable host capability. `-1` for an empty or non-UTF-8 name, or
/// one already staged. On executor 2 ([`temen_par_powerbox_onramp`]) the calling task's Worker sends
/// the call to the page and waits inside it.
#[no_mangle]
pub extern "C" fn temen_onramp_stage_js_cap(name_ptr: *const u8, name_len: usize) -> i32 {
    let Ok(name) = core::str::from_utf8(link_slice(name_ptr, name_len)) else {
        return -1;
    };
    STAGED.with(|s| {
        let js = &mut s.borrow_mut().js;
        if name.is_empty() || js.iter().any(|n| n == name) {
            return -1;
        }
        js.push(name.to_string());
        (js.len() - 1) as i32
    })
}

#[cfg(target_arch = "wasm32")]
/// #2219 / #2527 — the host notes the last run finished with: process-wide on wasm32 so notes
/// published on Executor 2's root Worker are visible when the page calls [`temen_notes_len`].
static LAST_NOTES: std::sync::Mutex<Vec<String>> = std::sync::Mutex::new(Vec::new());

#[cfg(not(target_arch = "wasm32"))]
thread_local! {
    /// #2219 — the host notes the last on-ramp run on this thread finished with
    /// ([`Host::take_notes`]): a spawn refused for the import nothing satisfied, or a `_child` its host
    /// could not image. Per-thread natively so parallel tests stay isolated.
    static LAST_NOTES: std::cell::RefCell<Vec<String>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// The notes the last on-ramp run finished with, one per refusal.
pub fn last_notes() -> Vec<String> {
    #[cfg(target_arch = "wasm32")]
    {
        LAST_NOTES.lock().unwrap_or_else(|e| e.into_inner()).clone()
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        LAST_NOTES.with(|n| n.borrow().clone())
    }
}

fn set_last_notes(notes: Vec<String>) {
    #[cfg(target_arch = "wasm32")]
    {
        *LAST_NOTES.lock().unwrap_or_else(|e| e.into_inner()) = notes;
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        LAST_NOTES.with(|n| *n.borrow_mut() = notes);
    }
}

/// Length of the last run's notes, one per line. Call it first: it stashes them for
/// [`temen_notes_ptr`].
#[no_mangle]
pub extern "C" fn temen_notes_len() -> usize {
    let bytes = last_notes().join("\n").into_bytes();
    // SAFETY: single-threaded wasm; the slot is read back only via the accessors.
    unsafe {
        stash(&mut *core::ptr::addr_of_mut!(NOTES), bytes);
        (*core::ptr::addr_of!(NOTES)).1
    }
}

/// Pointer to the notes [`temen_notes_len`] stashed (cdylib-managed; do not `temen_dealloc` it).
#[no_mangle]
pub extern "C" fn temen_notes_ptr() -> *const u8 {
    // SAFETY: as [`temen_notes_len`]. Return a non-null dangling pointer when empty so callers
    // passing `(ptr, 0)` to `slice::from_raw_parts` never violate Rust's non-null precondition.
    let p = unsafe { (*core::ptr::addr_of!(NOTES)).0 };
    if p.is_null() {
        core::ptr::NonNull::dangling().as_ptr()
    } else {
        p
    }
}

static mut NOTES: (*mut u8, usize) = (core::ptr::null_mut(), 0);

/// Drop what is staged for the next on-ramp open ([`Staged`]), for a run that stops before it opens.
#[no_mangle]
pub extern "C" fn temen_onramp_stage_clear() {
    take_staged();
}

/// Link a card's `//// child: NAME.c` program unit against the resident libraries (see
/// [`temen_link_run_libs`] for the handle list) as a §14 child ([`link_child_program_multi`],
/// entering at `main`), and stage it under `[name_ptr, name_len)` for the next run
/// ([`stage_child_program`]). Returns 0, else a negative `STATUS_*`.
#[no_mangle]
pub extern "C" fn temen_link_child_libs(
    handles_ptr: *const i32,
    handles_len: usize,
    prog_ptr: *const u8,
    prog_len: usize,
    name_ptr: *const u8,
    name_len: usize,
) -> i32 {
    let Ok(name) = core::str::from_utf8(link_slice(name_ptr, name_len)) else {
        return -link_failed(LinkFailure::decode("the child's name is not UTF-8"));
    };
    let program = match link_load_unit(link_slice(prog_ptr, prog_len)) {
        Ok(m) => m,
        Err(e) => return -link_failed(LinkFailure::decode(format!("the program unit {e}"))),
    };
    match resident_link(
        handle_slice(handles_ptr, handles_len),
        &program,
        "main",
        true,
    ) {
        Ok(m) => {
            stage_child_program(name, m);
            unsafe { LAST_STATUS = STATUS_OK };
            0
        }
        Err(f) => -link_failed(f),
    }
}

/// Report what a module **declares as host capabilities**, and which of them the on-ramp powerbox can
/// serve. `[ptr, len)` is a module in either form [`link_load_unit`] accepts — an encoded blob or
/// Temen text — so a host can ask this of a program it has just linked without re-encoding it.
///
/// An embedder needs two answers before it launches: *what do I grant*, and *can the release runner
/// run this at all*. Both live in [`temen_ir::Module::imports`]; [`temen_ir::Inst::CallSym`] and
/// [`temen_ir::Inst::CallImport`] carry only an **index** into that table, so there is no name
/// anywhere in the instruction stream to read. A host that instead scrapes emitted IR text for a name
/// gets a *different answer on a linked module than on a whole-program one*, with no error — the
/// regression c_interpret#26 describes. This is the query that makes that unnecessary.
///
/// Returns `1` and stashes one line per declared import, in declaration order, `served\tname`:
///
/// ```text
/// 1\tvm_fs
/// 1\twrite
/// 0\tfb_poll
/// ```
///
/// `1` = the on-ramp powerbox binds this import: the one binder's rule
/// ([`temen_runtime::probe_module_imports`], #1524), asked of each import over the grants the
/// launch would make, so the answer cannot drift from what happens at launch. Asking the *name
/// table* instead would be wrong, and concretely so: `default_cap_resolver("stderr")` resolves (it
/// is `Stream` write, like `write`), but the on-ramp grants a `stderr` handle only to a module that
/// imports it, and an import shaped unlike its capability's op binds nowhere. `vm_fs` is the one
/// name outside the powerbox ABI: [`grant_onramp_caps_runtime`] grants a private memfs for it (#1323).
///
/// `0` = the **embedder** must serve it — a named host-answered cap (#1366), which it declares at
/// the open, or the launch is refused (#2579). So "what do I grant" is the whole list, and "the
/// release runner can run this as-is" is *every line begins with `1`*. An import-free module stashes
/// nothing and still returns `1` — the empty list is a true answer, not a failure.
///
/// Returns `0` and **clears** the stash if the bytes don't load ([`STATUS_DECODE_ERR`]), or if any
/// import name contains a tab or newline ([`STATUS_UNSUPPORTED`]) — a refusal never leaves the previous
/// module's report readable, so a host that skips the return code reads an empty list rather than
/// granting against the wrong program. The name check matters for the same reason: the report gates
/// *what the host grants*, so a module carrying the name `"a\n1\tinstantiator"` must not be able to
/// forge a line and talk an embedder into granting a capability it never declared. No real capability
/// name contains either byte, so refusing is free and fails closed.
///
/// Read the stash via [`temen_module_imports_ptr`] + [`temen_module_imports_len`] before the next
/// call. It has its own slot, so querying never clobbers a link's stashed text on
/// [`temen_stdout_ptr`] — the host can read the two in either order.
#[no_mangle]
pub extern "C" fn temen_module_imports(ptr: *const u8, len: usize) -> i32 {
    let set = |s: i32| unsafe { LAST_STATUS = s };
    // Every refusal clears the slot. A host that reads the report without checking the return code
    // must not be handed the *previous* module's answer and grant against it.
    let refuse = |s: i32| {
        // SAFETY: single-threaded wasm; the slot is read back only via the export accessors.
        unsafe { stash(&mut *core::ptr::addr_of_mut!(IMPORTS), Vec::new()) };
        set(s);
        0
    };
    let Ok(m) = link_load_unit(link_slice(ptr, len)) else {
        return refuse(STATUS_DECODE_ERR);
    };
    if m.imports
        .iter()
        .any(|im| im.name.contains('\t') || im.name.contains('\n'))
    {
        return refuse(STATUS_UNSUPPORTED);
    }
    let mut cfg = run_config(0);
    cfg.initial_grants = onramp_probe_grants(&m);
    let served = temen_runtime::probe_module_imports(&m, &cfg);
    let mut out = Vec::new();
    for (im, is_served) in m.imports.iter().zip(served) {
        out.push(if is_served { b'1' } else { b'0' });
        out.push(b'\t');
        out.extend_from_slice(im.name.as_bytes());
        out.push(b'\n');
    }
    // SAFETY: single-threaded wasm; the slot is read back only via the export accessors.
    unsafe { stash(&mut *core::ptr::addr_of_mut!(IMPORTS), out) };
    set(STATUS_OK);
    1
}

/// Pointer / length of the most recent [`temen_module_imports`] report (cdylib-managed, like `PARSE`;
/// do not `temen_dealloc` it).
#[no_mangle]
pub extern "C" fn temen_module_imports_ptr() -> *const u8 {
    unsafe { (*core::ptr::addr_of!(IMPORTS)).0 }
}
#[no_mangle]
pub extern "C" fn temen_module_imports_len() -> usize {
    unsafe { (*core::ptr::addr_of!(IMPORTS)).1 }
}
/// The stashed [`temen_module_imports`] report. Its own slot so the query never clobbers a link's
/// stashed module text on `OUT`.
static mut IMPORTS: (*mut u8, usize) = (core::ptr::null_mut(), 0);

/// The shared body of the link-and-stash entries: resolve the handles, load the program unit, link,
/// and stash `render`'s bytes on [`temen_stdout_ptr`]/[`temen_stdout_len`]. `0` on success, else a
/// negative `STATUS_*`.
fn link_lib_stash(
    handles: &[i32],
    prog_ptr: *const u8,
    prog_len: usize,
    entry_ptr: *const u8,
    entry_len: usize,
    render: impl FnOnce(&temen_ir::Module) -> Vec<u8>,
) -> i32 {
    let Ok(entry) = core::str::from_utf8(link_slice(entry_ptr, entry_len)) else {
        return -link_failed(LinkFailure::decode("the entry name is not UTF-8"));
    };
    let program = match link_load_unit(link_slice(prog_ptr, prog_len)) {
        Ok(m) => m,
        Err(e) => return -link_failed(LinkFailure::decode(format!("the program unit {e}"))),
    };
    match resident_link(handles, &program, entry, false) {
        Ok(m) => {
            let bytes = render(&m);
            // SAFETY: single-threaded wasm; the slot is read back only via the export accessors.
            unsafe {
                stash(&mut *core::ptr::addr_of_mut!(OUT), bytes);
                LAST_STATUS = STATUS_OK;
            }
            0
        }
        Err(f) => -link_failed(f),
    }
}

/// [`temen_link_text_lib`]'s **binary** twin: link the program unit against the resident library
/// `handle` and stash the linked module's `temen-encode` bytes (`temen_stdout_ptr`/`_len`), ready to run
/// on either tier — `temen_run`/`moduleInterp` or the wasm-JIT. This is what the chibicc card uses
/// (#1392): pass 1 compiles the user's TU to a program unit, this links it against the prebuilt libc
/// unit, and the existing run passes are unchanged — no IR text round trip for the ~350 KB of linked
/// libc the text waist would otherwise print and reparse. Returns 0, else a negative `STATUS_*`
/// ([`STATUS_UNSUPPORTED`] for an unknown or closed handle).
#[no_mangle]
pub extern "C" fn temen_link_encode_lib(
    handle: i32,
    prog_ptr: *const u8,
    prog_len: usize,
    entry_ptr: *const u8,
    entry_len: usize,
) -> i32 {
    link_lib_stash(
        &[handle],
        prog_ptr,
        prog_len,
        entry_ptr,
        entry_len,
        temen_encode::encode_module,
    )
}

/// Link `program` (unit 1) against `lib` (unit 0), take `entry` as the program's entry, wrap it in
/// the powerbox `_start` and verify — everything [`temen_link_run`] does *except* running. Public so
/// a host can hand the linked program to a debugger instead (#1392): the module's IR text
/// ([`temen_text::print_module`]) carries the debug info the linker now merges across units.
///
/// The program's entry is resolved through the unit's **own** export table rather than assumed to be
/// func 0. A chibicc `--emit-object` TU exports `main` *and* its own whole-program `_start`
/// bootstrap, and that bootstrap sits at func 0 — so the func-0 assumption picked it, whose
/// paramless signature then failed `synth_manifest_start`'s "entry takes one i64" rule. That stale
/// `_start` is dropped, too: a *linked* program's entry is the caller's choice, so a unit's own
/// bootstrap export is meaningless after linking and would collide with the `_start` synthesized
/// here. A unit that exports nothing under `entry` keeps the original convention (func 0).
pub fn link_program(
    lib: temen_ir::LinkUnitRef<'_>,
    program: &temen_ir::Module,
    entry: &str,
) -> Result<temen_ir::Module, LinkFailure> {
    link_program_multi(&[lib], program, entry)
}

/// The public manifest entry name. A frontend's program unit exports its own bootstrap under this
/// name; [`link_program_multi`] moves it aside so the synthesized manifest `_start` can take it.
const PROG_START_ALIAS: &str = "_start";
/// Where a program unit's own bootstrap goes (#1536). Private by convention, not by mechanism: it
/// stays exported so the linked module can still be entered there, and it is what
/// [`link_program_multi`] resolves as the entry funcidx.
const PROG_START_PRIVATE: &str = "__temen_prog_start";

/// [`link_program`] against **several** libraries at once (#1408) — the units are laid out in the
/// order given, with the program last, so a later library may resolve against an earlier one. One
/// library is the common case and has its own name above.
pub fn link_program_multi(
    libs: &[temen_ir::LinkUnitRef<'_>],
    program: &temen_ir::Module,
    entry: &str,
) -> Result<temen_ir::Module, LinkFailure> {
    link_program_as(libs, program, entry, false)
}

/// [`link_program_multi`] for a program that runs as a §14 **child** (#2219): the same link, wrapped
/// in the child-entry bootstrap ([`temen_ir::synth_manifest_child_start`]) — it takes the starter
/// capability, seeds the heap words, runs the program's own `_start`, and returns `main`'s value as
/// the status its parent `join`s. A playground card's `//// child: NAME.c` program is linked so.
pub fn link_child_program_multi(
    libs: &[temen_ir::LinkUnitRef<'_>],
    program: &temen_ir::Module,
    entry: &str,
) -> Result<temen_ir::Module, LinkFailure> {
    link_program_as(libs, program, entry, true)
}

/// The link behind [`link_program_multi`] and [`link_child_program_multi`]: `child` picks the
/// bootstrap. Every link entry goes through here, so this is where a failure gets its reason (#2297).
fn link_program_as(
    libs: &[temen_ir::LinkUnitRef<'_>],
    program: &temen_ir::Module,
    entry: &str,
    child: bool,
) -> Result<temen_ir::Module, LinkFailure> {
    let mut prog_exports = link_lib_exports(program);
    // **Enter at the program unit's own `_start`, not at `main`** (#1536). The frontend's bootstrap is
    // the only thing that knows how to call *this* `main`: chibicc threads a data-stack pointer as an
    // implicit leading argument, so `int main(void)` is `(i64) -> (i32)` but `int main()` is
    // `(i64, i64) -> (i32)` and `int main(int, char **)` is `(i64, i32, i64) -> (i32)`, and for the
    // last one `_start` parses `argc`/`argv` out of the §3e args buffer (`emit_start` in
    // `codegen_ir.c`). Entering at `main` and synthesizing a call to it only ever worked for
    // `main(void)`: the other two were rejected outright by `synth_manifest_start`, which is to say
    // the whole separate-compilation path was closed to the `main` spelling nearly every program uses.
    //
    // It is *renamed* rather than kept, because the public `_start` belongs to the manifest bootstrap
    // `synth_manifest_start` prepends — which is also what #1392 slice 2 was avoiding when it dropped
    // this export instead. Renaming keeps that collision impossible while keeping the body.
    let has_prog_start = prog_exports.iter().any(|(n, _)| n == PROG_START_ALIAS);
    for (n, _) in prog_exports.iter_mut() {
        if n == PROG_START_ALIAS {
            *n = PROG_START_PRIVATE.to_string();
        }
    }
    if !prog_exports.iter().any(|(n, _)| n == entry) {
        prog_exports.push((entry.to_string(), 0));
    }
    let mut units: Vec<temen_ir::LinkUnitRef<'_>> = libs.to_vec();
    units.push(temen_ir::LinkUnitRef {
        module: program,
        exports: &prog_exports,
        data_exports: &program.data_exports,
        live: None,
    });
    let mut linked = temen_ir::link_with_manifest_ref(&units)
        .map_err(|e| LinkFailure::unsupported(e.to_string()))?;
    // The frontend bootstrap when the program unit had one, else `entry` itself — a hand-written unit
    // with no `_start` still gets the old behaviour, a synthesized call to its entry.
    let boot = if has_prog_start {
        PROG_START_PRIVATE
    } else {
        entry
    };
    let entry_idx = linked
        .resolve_export(boot)
        .ok_or_else(|| LinkFailure::unsupported(format!("no `{boot}` to enter")))?;
    // A *library* unit's bootstrap is not this program's entry, and `synth_manifest_start` refuses a
    // module that already exports `_start`.
    linked.exports.retain(|e| e.name != PROG_START_ALIAS);
    // **Drop what nothing reaches** (#1407). The link merges whole modules, so a program that calls
    // `printf` also carries the prebuilt libc's `<string.h>` and the whole series-based libm — dead
    // weight every launch pays to verify and bytecode-compile.
    //
    // The library's exports have to go first, or there is nothing to collect: `link` publishes *every*
    // unit's exports in the merged table, so all 119 libc names would be roots. They existed to
    // *resolve* the program's calls, and that is done — a linked executable does not re-export its
    // libc. What stays is the program unit's own surface (`prog_exports`, which includes `entry`),
    // exactly what a host can still address by name afterwards. A function a unit's static
    // initializer points at is a root too: the linker records every funcidx it bakes into the data
    // image (#1830).
    linked
        .exports
        .retain(|e| prog_exports.iter().any(|(n, _)| *n == e.name));
    // One root: the bootstrap. `entry` (`main`) is reachable *through* it — that is the whole point
    // of entering there — so it needs no separate root, and anything neither reaches is genuinely
    // dead.
    let _ = temen_ir::stub_unreachable_funcs(&mut linked, &[entry_idx]);
    // ...and then the manifest rows those emptied bodies were the only users of (#1629). The linker
    // publishes every unit's imports, so linking the prebuilt graphics unit made *every* program
    // declare `fb_present`/`fb_poll` — capabilities it has no path to. It must run after the DCE (a
    // dead body still names its imports until it is emptied) and before `synth_manifest_start`,
    // which reads the table this reports.
    let _ = temen_ir::prune_unused_imports(&mut linked);
    let module = if child {
        temen_ir::synth_manifest_child_start(linked, entry_idx, true)
    } else {
        temen_ir::synth_manifest_start(linked, entry_idx, true)
    }
    .map_err(|e| LinkFailure::unsupported(format!("cannot enter the program: {e}")))?;
    // Verify before handing it on: a program that references an undefined proc links to an
    // unresolvable manifest import / out-of-range target, which would otherwise fault deep in the
    // engine. Reject it cleanly so a typo can't take down the playground's wasm instance.
    if let Err(e) = temen_verify::verify_module(&module) {
        return Err(LinkFailure::unsupported(format!(
            "the linked program does not verify: {e:?}"
        )));
    }
    Ok(module)
}

/// [`link_program`] + run, over two already-decoded units — the native core the browser FFI and the
/// native tests share.
pub fn link_run_units(
    lib: &temen_ir::Module,
    program: &temen_ir::Module,
    entry: &str,
    stdin: &[u8],
) -> PbOutcome {
    let lib_exports = link_lib_exports(lib);
    let unit = temen_ir::LinkUnitRef {
        module: lib,
        exports: &lib_exports,
        data_exports: &lib.data_exports,
        live: None,
    };
    match link_program(unit, program, entry) {
        Ok(m) => onramp_exec(&m, stdin),
        Err(f) => f.report(),
    }
}

/// The shared half of the link-and-run entries: load the program unit, `link` it — which also says
/// what compile memo its run uses — synthesize the powerbox `_start` around `entry_name`, verify, run,
/// and stash the outcome in the result slots. Returns the entry's value (`0` on any failure, with
/// [`LAST_STATUS`] saying which).
#[allow(clippy::too_many_arguments)] // the FFI's three ranges, plus how to link
fn link_run_stash(
    prog_ptr: *const u8,
    prog_len: usize,
    entry_ptr: *const u8,
    entry_len: usize,
    stdin_ptr: *const u8,
    stdin_len: usize,
    link: impl FnOnce(&temen_ir::Module, &str) -> Result<temen_ir::Module, LinkFailure>,
) -> i64 {
    let Ok(entry_name) = core::str::from_utf8(link_slice(entry_ptr, entry_len)) else {
        link_failed(LinkFailure::decode("the entry name is not UTF-8"));
        return 0;
    };
    let stdin = link_slice(stdin_ptr, stdin_len);
    let program = match link_load_unit(link_slice(prog_ptr, prog_len)) {
        Ok(m) => m,
        Err(e) => {
            link_failed(LinkFailure::decode(format!("the program unit {e}")));
            return 0;
        }
    };
    let module = match link(&program, entry_name) {
        Ok(linked) => linked,
        Err(f) => {
            link_failed(f);
            return 0;
        }
    };

    onramp_run(&module, stdin, &run_env(), true).publish()
}

/// [`link_run_stash`] against the resident libraries `handles` ([`resident_link`]) — what
/// [`temen_link_run_lib`] and [`temen_link_run_libs`] run.
fn link_run_handles(
    handles: &[i32],
    prog_ptr: *const u8,
    prog_len: usize,
    entry_ptr: *const u8,
    entry_len: usize,
    stdin_ptr: *const u8,
    stdin_len: usize,
) -> i64 {
    link_run_stash(
        prog_ptr,
        prog_len,
        entry_ptr,
        entry_len,
        stdin_ptr,
        stdin_len,
        |program, entry| resident_link(handles, program, entry, false),
    )
}

/// The [`LinkSet`] for `handles`, built on its first use: the libraries laid out together when they
/// can be ([`temen_ir::link_base`]). `None` if a handle is unknown or closed.
fn link_set(handles: &[i32]) -> Option<&'static LinkSet> {
    // SAFETY: single-threaded wasm; the sets are mutated only here and by `temen_link_lib_close`, and
    // no reference into them outlives the link it serves.
    let sets = unsafe { &mut *core::ptr::addr_of_mut!(LINK_SETS) };
    if let Some(i) = sets.iter().position(|set| set.handles == handles) {
        return sets.get(i);
    }
    let units = resident_units(handles)?;
    let base = temen_ir::link_base(&units).map(|m| {
        let exports = link_lib_exports(&m);
        (m, exports)
    });
    if sets.len() == LINK_SETS_MAX {
        sets.remove(0);
    }
    sets.push(LinkSet {
        handles: handles.to_vec(),
        base,
    });
    sets.last()
}

/// Link `program` against the resident libraries `handles` ([`link_program_multi`]) — against their
/// laid-out base when there is one, copying only what the program reaches ([`base_live`]).
/// [`STATUS_UNSUPPORTED`] for an unknown or closed handle (fail-closed: a stale handle never links
/// against what now occupies its slot), or a link that fails.
fn resident_link(
    handles: &[i32],
    program: &temen_ir::Module,
    entry: &str,
    child: bool,
) -> Result<temen_ir::Module, LinkFailure> {
    let closed =
        || LinkFailure::unsupported(format!("a library handle in {handles:?} is not open"));
    let set = link_set(handles).ok_or_else(closed)?;
    match &set.base {
        Some((base, exports)) => {
            let live = base_live(base, exports, program);
            let unit = temen_ir::LinkUnitRef {
                module: base,
                exports,
                data_exports: &base.data_exports,
                live: Some(&live),
            };
            link_program_as(&[unit], program, entry, child)
        }
        None => {
            let units = resident_units(handles).ok_or_else(closed)?;
            link_program_as(&units, program, entry, child)
        }
    }
}

/// Which of a laid-out base's functions `program` can reach (#1373): what the base's data image and
/// offers name — live in any program, as [`temen_ir::stub_unreachable_funcs`] roots them — and the
/// exports the program calls, points its data at, or takes the address of in code (`ref.sym`,
/// #2203), closed over the base's own calls. The base's exports are no roots of their own:
/// [`link_program_multi`] drops a library's exports before it collects, so what only they name is
/// stubbed either way, and the link need not copy it.
fn base_live(
    base: &temen_ir::Module,
    exports: &[(String, temen_ir::FuncIdx)],
    program: &temen_ir::Module,
) -> Vec<bool> {
    let export = |name: &str| exports.iter().find(|(n, _)| n == name).map(|&(_, f)| f);
    let ref_syms = program
        .funcs
        .iter()
        .flat_map(|f| &f.blocks)
        .flat_map(|b| &b.insts)
        .filter_map(|i| match i {
            temen_ir::Inst::RefSym { name } => core::str::from_utf8(name).ok(),
            _ => None,
        });
    let roots = temen_ir::data_funcref_targets(base)
        .into_iter()
        .flatten()
        .chain(base.impl_exports.iter().flat_map(|e| e.ops.iter().copied()))
        .chain(program.imports.iter().filter_map(|i| export(&i.name)))
        .chain(program.data_funcrefs.iter().filter_map(|r| export(&r.name)))
        .chain(ref_syms.filter_map(export));
    temen_ir::reachable_funcs(base, roots).unwrap_or_else(|_| vec![true; base.funcs.len()])
}

/// Pointer / length of the RGBA framebuffer the most recent [`temen_run_onramp`] guest presented via
/// the `display` capability (`(null, 0)` if none). `temen_framebuffer_width`/`_height` give its
/// dimensions; `len` is `width*height*4`. Valid until the next `temen_run_onramp`; do not `temen_dealloc`.
#[no_mangle]
pub extern "C" fn temen_framebuffer_ptr() -> *const u8 {
    unsafe { (*core::ptr::addr_of!(FB)).0 }
}
#[no_mangle]
pub extern "C" fn temen_framebuffer_len() -> usize {
    unsafe { (*core::ptr::addr_of!(FB)).1 }
}
#[no_mangle]
pub extern "C" fn temen_framebuffer_width() -> u32 {
    unsafe { FB_W }
}
#[no_mangle]
pub extern "C" fn temen_framebuffer_height() -> u32 {
    unsafe { FB_H }
}

/// The live per-frame [`OnrampReactor`] (interactive/graphical guests: bounce, eventually Doom).
/// `None` until [`temen_onramp_open`]; single-threaded wasm, so a plain static is sound.
static mut REACTOR: Option<OnrampReactor> = None;

/// Make `r` the open reactor, or close it with `None`. A frame of the reactor it replaces that is
/// still in flight goes first: its run holds that reactor's window and powerbox, and its end would
/// hand them to whichever reactor is open then.
fn set_reactor(r: Option<OnrampReactor>) {
    // SAFETY: single-threaded wasm; exclusive access to the session and reactor statics.
    unsafe {
        if (*core::ptr::addr_of!(COOP_RUN))
            .as_ref()
            .is_some_and(|s| s.owner.is_reactor())
        {
            close_coop_session();
        }
        *core::ptr::addr_of_mut!(REACTOR) = r;
    }
}

/// Open a per-frame **reactor** over the on-ramp module at `[mod_ptr, mod_len)` (an interactive guest
/// exporting `tick`): decode, grant the powerbox, run `_start`. Returns `0` on success, else a
/// negative `STATUS_*`; also sets [`LAST_STATUS`]. Replaces any prior reactor. Start each frame with
/// [`temen_onramp_frame_begin`] and pump it (`web/reactor.js`), feed input with [`temen_onramp_key`],
/// and read each frame via the `temen_framebuffer_*` exports; close with [`temen_onramp_close`].
#[no_mangle]
pub extern "C" fn temen_onramp_open(mod_ptr: *const u8, mod_len: usize) -> i32 {
    let set = |s: i32| unsafe { LAST_STATUS = s };
    // SAFETY: the host guarantees `[mod_ptr, mod_len)` is a live `temen_alloc`ation it just filled.
    let bytes = unsafe { core::slice::from_raw_parts(mod_ptr, mod_len) };
    let m = match temen_encode::decode_module(bytes) {
        Ok(m) => m,
        Err(_) => {
            set(STATUS_DECODE_ERR);
            return -STATUS_DECODE_ERR;
        }
    };
    match OnrampReactor::open(&m) {
        Ok(r) => {
            set_reactor(Some(r));
            set(STATUS_OK);
            0
        }
        Err(status) => {
            set(status);
            -status
        }
    }
}

/// Like [`temen_onramp_open`] but also grant an `fs` capability serving one read-only file — the bytes
/// at `[data_ptr, data_len)` under the name at `[name_ptr, name_len)` (the WAD read path Doom needs:
/// its `_start` reads the IWAD through `fs`). The host `temen_alloc`s and fills both buffers before the
/// call and frees them after (the file bytes are copied into the reactor's `fs` server). Returns `0`
/// on success, else a negative `STATUS_*`; also sets [`LAST_STATUS`]. Replaces any prior reactor.
#[no_mangle]
pub extern "C" fn temen_onramp_open_fs(
    mod_ptr: *const u8,
    mod_len: usize,
    name_ptr: *const u8,
    name_len: usize,
    data_ptr: *const u8,
    data_len: usize,
) -> i32 {
    let set = |s: i32| unsafe { LAST_STATUS = s };
    // SAFETY: the host guarantees each `[ptr, len)` is a live `temen_alloc`ation it just filled.
    let bytes = unsafe { core::slice::from_raw_parts(mod_ptr, mod_len) };
    let name = unsafe { core::slice::from_raw_parts(name_ptr, name_len) };
    let data = unsafe { core::slice::from_raw_parts(data_ptr, data_len) };
    let m = match temen_encode::decode_module(bytes) {
        Ok(m) => m,
        Err(_) => {
            set(STATUS_DECODE_ERR);
            return -STATUS_DECODE_ERR;
        }
    };
    let name = String::from_utf8_lossy(name).into_owned();
    match OnrampReactor::open_with_fs(&m, name, data.to_vec()) {
        Ok(r) => {
            set_reactor(Some(r));
            set(STATUS_OK);
            0
        }
        Err(status) => {
            set(status);
            -status
        }
    }
}

/// Start the open reactor's next frame (#1414 S4-4): a pump run of the guest's `tick` over its live
/// window, which the caller pumps to its end with the `temen_coop_*` session — `driveCoopTierupRun`
/// in the browser. With `jit`, `tick` is offered whole to the emitted tier over a `shared` memory or
/// not; a `tick` the emitter declines runs interpreted, as every frame without `jit` does. When the
/// run ends, the frame's status (`0` = keep going, [`STATUS_EXIT`] = the guest exited, else a trap)
/// is [`temen_status`], the frame it presented is in the `temen_framebuffer_*` slots and what it
/// wrote in `temen_stdout_*`, as after any run, and the reactor has its window and powerbox back.
/// Returns `0` with the run armed, else a negative `STATUS_*`: no reactor is open, or a frame of it
/// could not start.
#[no_mangle]
pub extern "C" fn temen_onramp_frame_begin(jit: i32, shared: i32) -> i32 {
    let set = |s: i32| unsafe { LAST_STATUS = s };
    close_coop_session();
    // SAFETY: single-threaded wasm; exclusive access to the reactor for this call.
    let Some(reactor) = (unsafe { (*core::ptr::addr_of_mut!(REACTOR)).as_mut() }) else {
        set(STATUS_UNSUPPORTED);
        return -STATUS_UNSUPPORTED;
    };
    match reactor.begin_frame((jit != 0).then_some(shared != 0)) {
        Ok((run, programs)) => {
            install_coop_session(CoopTierupRun {
                owner: Owner::Reactor(reactor.back.clone()),
                pb: Some(std::sync::Arc::clone(&reactor.pb)),
                vm_fs: reactor.vm_fs.clone(),
                programs,
                shared: shared != 0,
                frame: reactor.caps.frame.clone(),
                ..CoopTierupRun::over(run)
            });
            set(STATUS_OK);
            0
        }
        Err(t) => {
            reactor.last_trap = Some(format!("{t:?}"));
            set(STATUS_TRAP);
            -STATUS_TRAP
        }
    }
}

/// Enqueue a key event for the open reactor's guest to `poll` next frame (`pressed`: 1 = down,
/// 0 = up; `keycode`: the platform key id, e.g. a JS `keyCode`). No-op if no reactor is open.
#[no_mangle]
pub extern "C" fn temen_onramp_key(keycode: i32, pressed: i32) {
    // SAFETY: single-threaded wasm; shared read of the reactor's key queue.
    if let Some(reactor) = unsafe { (*core::ptr::addr_of!(REACTOR)).as_ref() } {
        reactor.push_key(keycode, pressed);
    }
}

/// Enqueue a mouse event for the open reactor's guest to `poll` next frame (`kind` 0 = pointer, 1 =
/// wheel; `payload` per [`MouseQueue`]). No-op if no reactor is open.
#[no_mangle]
pub extern "C" fn temen_onramp_mouse(kind: i32, payload: i32) {
    // SAFETY: single-threaded wasm; shared read of the reactor's mouse queue.
    if let Some(reactor) = unsafe { (*core::ptr::addr_of!(REACTOR)).as_ref() } {
        reactor.push_mouse(kind, payload);
    }
}

/// Close the open reactor, freeing its instance. Idempotent.
#[no_mangle]
pub extern "C" fn temen_onramp_close() {
    set_reactor(None);
}

// ---- reactor moments: the keyframe store behind the page's scrub bar (#1457) ---------------------
//
// A [`Moment`] is a whole window image (16 MiB for the Doom reactor), so it stays **here**, in
// the engine's own memory: the page holds an `i32` slot and never sees the bytes. Copying an image
// across the FFI to hold it in JS would double the cost of every keyframe for nothing.
//
// Policy — how often to lay one down, how many to keep, what to do with them — is deliberately *not*
// here. The page drives the frame loop and sees every input event, so it owns the ladder (keyframe
// stride, ring size, eviction) and the input tape; this side ships the mechanism: take, restore, free.
// That split is why the same four exports serve a scrub bar, a save-state, and a branch.

/// The live moment slots (single-threaded wasm ⇒ a plain static). A freed slot is `None` and is
/// reused by the next take, so a ladder that evicts as it goes does not grow this vector.
static mut MOMENTS: Vec<Option<Moment>> = Vec::new();

/// Store `moment` in a free slot (or a fresh one) and return its index; `-1` if there was nothing to
/// capture — no reactor open, or a window that cannot be faithfully imaged.
fn moment_store(moment: Option<Moment>) -> i32 {
    let Some(moment) = moment else { return -1 };
    // SAFETY: single-threaded wasm; the slot table is touched only by these accessors.
    let slots = unsafe { &mut *core::ptr::addr_of_mut!(MOMENTS) };
    let slot = match slots.iter().position(|s| s.is_none()) {
        Some(i) => i,
        None => {
            slots.push(None);
            slots.len() - 1
        }
    };
    slots[slot] = Some(moment);
    slot as i32
}

/// Run `f` against the moment in `slot`. `-1` for an empty or out-of-range slot, else `f`'s verdict as
/// `0` (applied) / `-1` (refused) — a restore refuses rather than half-applying (INVARIANTS #9c).
fn moment_with(slot: i32, f: impl FnOnce(&Moment) -> bool) -> i32 {
    // SAFETY: single-threaded wasm; shared read of the slot table for this call.
    let slots = unsafe { &*core::ptr::addr_of!(MOMENTS) };
    let Some(m) = usize::try_from(slot)
        .ok()
        .and_then(|i| slots.get(i))
        .and_then(|s| s.as_ref())
    else {
        return -1;
    };
    if f(m) {
        0
    } else {
        -1
    }
}

/// Capture a **moment** of the open reactor — the window image plus the host-side
/// capability state at this frame boundary — and return the slot holding it, or `-1` if there is no
/// open reactor (or its window cannot be imaged). Restore it with [`temen_onramp_moment_restore`];
/// release it with [`temen_onramp_moment_free`].
#[no_mangle]
pub extern "C" fn temen_onramp_moment_take() -> i32 {
    // SAFETY: single-threaded wasm; shared read of the reactor.
    let m = unsafe { (*core::ptr::addr_of!(REACTOR)).as_ref() }.and_then(|r| r.moment().ok());
    moment_store(m)
}

/// Put the open reactor back at the moment in `slot`, so its next frame runs as the frame that
/// followed it, on either tier. `0` on success; `-1` if the slot is empty or no reactor is open.
/// The moment stays in its slot — a ladder seeks back to the same keyframe repeatedly.
#[no_mangle]
pub extern "C" fn temen_onramp_moment_restore(slot: i32) -> i32 {
    moment_with(slot, |m| {
        // SAFETY: single-threaded wasm; exclusive access to the reactor for this call.
        match unsafe { (*core::ptr::addr_of_mut!(REACTOR)).as_mut() } {
            Some(r) => r.restore(m),
            None => false,
        }
    })
}

/// The window-image size of the moment in `slot`, or `0` for an empty slot — what holding it costs,
/// so the page can size its keyframe ring against a memory budget rather than a guessed frame count.
#[no_mangle]
pub extern "C" fn temen_onramp_moment_bytes(slot: i32) -> usize {
    // SAFETY: single-threaded wasm; shared read of the slot table.
    let slots = unsafe { &*core::ptr::addr_of!(MOMENTS) };
    usize::try_from(slot)
        .ok()
        .and_then(|i| slots.get(i))
        .and_then(|s| s.as_ref())
        .map_or(0, |m| m.byte_len())
}

/// Release the moment in `slot`, freeing its window image for reuse. Idempotent; an out-of-range slot
/// is ignored. Both tiers' moments live in the one table, so this frees either.
#[no_mangle]
pub extern "C" fn temen_onramp_moment_free(slot: i32) {
    // SAFETY: single-threaded wasm; exclusive access to the slot table for this call.
    let slots = unsafe { &mut *core::ptr::addr_of_mut!(MOMENTS) };
    if let Some(s) = usize::try_from(slot).ok().and_then(|i| slots.get_mut(i)) {
        *s = None;
    }
}

/// Release **every** held moment (the page calls this when a reactor closes — the moments belong to
/// that guest's window and mean nothing to the next one). Keeps the slot vector for reuse.
#[no_mangle]
pub extern "C" fn temen_onramp_moment_clear() {
    // SAFETY: single-threaded wasm; exclusive access to the slot table for this call.
    let slots = unsafe { &mut *core::ptr::addr_of_mut!(MOMENTS) };
    for s in slots.iter_mut() {
        *s = None;
    }
}

// ---- the reactor timeline: one ladder, driven from the page (#1457 items 3-5) -------------------
//
// The page used to carry its own keyframe ladder and input tape in JS, because when the save-state
// FFI landed the engine shipped only take/restore/free. It is one ladder now, in `temen-runtime`,
// because a second one is a second thing to keep correct and the two had already drifted apart on
// eviction policy and on whether the start of a run stays reachable (INVARIANTS #15, #13).
//
// What stayed on the page is what is genuinely the page's: the frame loop, the DOM, and the cached
// picture beside each rung (the presented frame is *output* — no guest reads it back, so it is no part
// of a moment; but a scrub landing exactly on a rung runs no frames, so something has to repaint).
//
// Only the **split** form is exported. The page runs a tick as a pump run its JS driver drives
// ([`temen_onramp_frame_begin`], then `driveCoopTierupRun`), on the emitted tier with `tick` in JS,
// and the run's end stashes the framebuffer for the page to read. So the timeline brackets that frame
// rather than replacing it: `begin_tick`, the page's frame, `end_tick`.

/// The live timeline, or `None` when nothing is being recorded (single-threaded wasm ⇒ a plain
/// static, like `REACTOR` beside it).
static mut TIMELINE: Option<ReactorTimeline> = None;

/// The open reactor, as the recording surface a timeline needs. This is `dyn MomentReactor` and not
/// `dyn SteppableReactor` on purpose: a frame is a run the page pumps, maybe on the emitted tier, so
/// the only operations this hands out are capture, restore and feed.
fn live_reactor() -> Option<&'static mut dyn MomentReactor> {
    // SAFETY: single-threaded wasm; exclusive access to the reactor static for this call.
    unsafe {
        (*core::ptr::addr_of_mut!(REACTOR))
            .as_mut()
            .map(|r| r as &mut dyn MomentReactor)
    }
}

/// Run `f` against the live timeline and reactor, or return `-1` if either is missing.
fn with_timeline(f: impl FnOnce(&mut ReactorTimeline, &mut dyn MomentReactor) -> i32) -> i32 {
    // SAFETY: single-threaded wasm; exclusive access to the timeline for this call.
    let Some(t) = (unsafe { (*core::ptr::addr_of_mut!(TIMELINE)).as_mut() }) else {
        return -1;
    };
    match live_reactor() {
        Some(r) => f(t, r),
        None => -1,
    }
}

/// Start recording the open reactor from tick 0.
///
/// `stride` is how often a keyframe is taken, `ring` how many are held, and `budget_bytes` a ceiling
/// on their total size — a rung costs a window image, which is a few KiB for `bounce` and 16 MiB for
/// Doom, so a count alone is not a memory bound. `0` for `budget_bytes` means no ceiling. Tick 0 is
/// pinned inside the ring, so the start of a run stays reachable however long it goes on.
#[no_mangle]
pub extern "C" fn temen_onramp_timeline_open(stride: i32, ring: i32, budget_bytes: i32) -> i32 {
    let t = ReactorTimeline::new(
        stride.max(1) as usize,
        ring.max(1) as usize,
        budget_bytes.max(0) as usize,
    );
    // SAFETY: single-threaded wasm; exclusive access to the timeline for this call.
    unsafe { *core::ptr::addr_of_mut!(TIMELINE) = Some(t) };
    0
}

/// Stop recording and release every held keyframe. The page calls this when a reactor closes — the
/// rungs are images of *that* guest's window and mean nothing to the next one.
#[no_mangle]
pub extern "C" fn temen_onramp_timeline_close() {
    // SAFETY: single-threaded wasm; exclusive access to the timeline for this call.
    unsafe { *core::ptr::addr_of_mut!(TIMELINE) = None };
}

/// Offer a key event for the next tick — taped, then handed to the guest when that tick opens.
/// Offered while parked in the past this **branches**: the recorded future is dropped, because the
/// run is about to go somewhere else. `-1` if nothing is being recorded.
#[no_mangle]
pub extern "C" fn temen_onramp_timeline_key(keycode: i32, pressed: i32) -> i32 {
    // SAFETY: single-threaded wasm; exclusive access to the timeline for this call.
    match unsafe { (*core::ptr::addr_of_mut!(TIMELINE)).as_mut() } {
        Some(t) => {
            t.push_key(keycode, pressed);
            0
        }
        None => -1,
    }
}

/// Offer a pointer event for the next tick, branching as [`temen_onramp_timeline_key`] does.
#[no_mangle]
pub extern "C" fn temen_onramp_timeline_mouse(kind: i32, payload: i32) -> i32 {
    // SAFETY: single-threaded wasm; exclusive access to the timeline for this call.
    match unsafe { (*core::ptr::addr_of_mut!(TIMELINE)).as_mut() } {
        Some(t) => {
            t.push_mouse(kind, payload);
            0
        }
        None => -1,
    }
}

/// Open the tick at the current position: take a keyframe if one is due, and hand the guest this
/// tick's input — the input pushed since the last frame at the live end (recording it), or the input
/// recorded for this tick when replaying. The caller then runs its own tick and calls
/// [`temen_onramp_timeline_end_tick`]. `-1` if there is no timeline or no open reactor.
#[no_mangle]
pub extern "C" fn temen_onramp_timeline_begin_tick() -> i32 {
    with_timeline(|t, r| {
        t.begin_tick(r);
        0
    })
}

/// Close the tick the caller just ran, advancing the recorded position.
#[no_mangle]
pub extern "C" fn temen_onramp_timeline_end_tick() {
    // SAFETY: single-threaded wasm; exclusive access to the timeline for this call.
    if let Some(t) = unsafe { (*core::ptr::addr_of_mut!(TIMELINE)).as_mut() } {
        t.end_tick();
    }
}

/// Reposition to the nearest keyframe at or before `target`, without replaying the tail. The caller
/// then runs ticks (`begin_tick` / its own tick / `end_tick`) until [`temen_onramp_timeline_tick`]
/// reaches `target`. Seeking *forward* from where the reactor stands needs no rewind and succeeds
/// having done nothing, so the caller simply runs the frames it crosses.
///
/// `-1` for a position past the recording, or if the reactor refuses the restore — a seek refuses
/// rather than landing somewhere approximate (INVARIANTS #9c).
#[no_mangle]
pub extern "C" fn temen_onramp_timeline_seek_begin(target: i32) -> i32 {
    let Ok(target) = usize::try_from(target) else {
        return -1;
    };
    with_timeline(|t, r| if t.seek_begin(r, target) { 0 } else { -1 })
}

/// Abandon the recorded future from the current position: drop the tape past it and every keyframe
/// beyond it. New input does this on its own (a differently-steered run *has* diverged); this is the
/// same act asked for outright, which is what the page's "Resume" button means — play on from this
/// frame, the ones after it are gone.
#[no_mangle]
pub extern "C" fn temen_onramp_timeline_truncate() -> i32 {
    // SAFETY: single-threaded wasm; exclusive access to the timeline for this call.
    match unsafe { (*core::ptr::addr_of_mut!(TIMELINE)).as_mut() } {
        Some(t) => {
            t.truncate();
            0
        }
        None => -1,
    }
}

/// How many ticks carry recorded input, and…
#[no_mangle]
pub extern "C" fn temen_onramp_timeline_taped_count() -> i32 {
    // SAFETY: single-threaded wasm; shared read of the timeline.
    unsafe { (*core::ptr::addr_of!(TIMELINE)).as_ref() }.map_or(0, |t| t.taped_ticks().len() as i32)
}

/// …which tick the `i`th of them is, ascending (`-1` past the end) — where the driver actually did
/// something, so a scrub track can mark it. The engine holds the tape, so this is the one source for
/// it rather than the page keeping a shadow copy that a branch would leave stale.
#[no_mangle]
pub extern "C" fn temen_onramp_timeline_taped_at(i: i32) -> i32 {
    // SAFETY: single-threaded wasm; shared read of the timeline.
    unsafe { (*core::ptr::addr_of!(TIMELINE)).as_ref() }
        .and_then(|t| {
            usize::try_from(i)
                .ok()
                .and_then(|i| t.taped_ticks().get(i).copied())
        })
        .map_or(-1, |t| t as i32)
}

/// Where the reactor stands: frames presented so far, so the next tick produces frame `tick`.
#[no_mangle]
pub extern "C" fn temen_onramp_timeline_tick() -> i32 {
    // SAFETY: single-threaded wasm; shared read of the timeline.
    unsafe { (*core::ptr::addr_of!(TIMELINE)).as_ref() }.map_or(-1, |t| t.tick() as i32)
}

/// How far the recording goes — the highest tick a seek can reach.
#[no_mangle]
pub extern "C" fn temen_onramp_timeline_len() -> i32 {
    // SAFETY: single-threaded wasm; shared read of the timeline.
    unsafe { (*core::ptr::addr_of!(TIMELINE)).as_ref() }.map_or(-1, |t| t.len() as i32)
}

/// Total bytes the ladder is holding, so a page can show (or cap) what a scrub bar costs.
#[no_mangle]
pub extern "C" fn temen_onramp_timeline_held_bytes() -> usize {
    // SAFETY: single-threaded wasm; shared read of the timeline.
    unsafe { (*core::ptr::addr_of!(TIMELINE)).as_ref() }.map_or(0, |t| t.held_bytes())
}

/// How many keyframes the ladder holds, and…
#[no_mangle]
pub extern "C" fn temen_onramp_timeline_keyframe_count() -> i32 {
    // SAFETY: single-threaded wasm; shared read of the timeline.
    unsafe { (*core::ptr::addr_of!(TIMELINE)).as_ref() }
        .map_or(0, |t| t.keyframe_ticks().len() as i32)
}

/// …the tick of the `i`th of them, ascending (`-1` past the end). Two calls rather than a buffer
/// because a ladder holds a handful of rungs and the page reads them only to draw the scrub track.
#[no_mangle]
pub extern "C" fn temen_onramp_timeline_keyframe_at(i: i32) -> i32 {
    // SAFETY: single-threaded wasm; shared read of the timeline.
    unsafe { (*core::ptr::addr_of!(TIMELINE)).as_ref() }
        .and_then(|t| {
            usize::try_from(i)
                .ok()
                .and_then(|i| t.keyframe_ticks().get(i).copied())
        })
        .map_or(-1, |t| t as i32)
}

// ---- reactor save-states: freeze / thaw across the FFI (#1458) -----------------------------------
//
// A **moment** above and a **save-state** here are the same instant of the same guest, read two ways.
// The moment stays in engine memory because the page only ever hands it back to the engine; a
// save-state has to *leave* — into IndexedDB, onto a disk — so it crosses the FFI as a §12 artifact,
// the one container the durability codec already speaks (INVARIANTS #13).
//
// Both exports take the module bytes, exactly as `temen_onramp_open` does, because the artifact binds
// the module's digest: freezing needs it to write the binding, thawing needs it to check the binding
// *and* to rebuild the program. That is what makes a save-state refuse to open one guest's memory
// under another's code rather than restoring a fiction (INVARIANTS #9c).

/// Freeze the open reactor into a §12 save-state artifact and return its length (`0` on
/// failure, with [`temen_status`] set). `[mod_ptr, mod_len)` must be the module the reactor was opened
/// over. The bytes land in a cdylib-managed allocation exposed by `temen_onramp_artifact_ptr`/`_len`,
/// valid until the next freeze (do **not** `temen_dealloc` it).
///
/// Freezing is safe at a frame boundary and only there — which is where the page ever calls it, since
/// the frame's run has ended. There is no guest stack to serialize at that point, so the
/// artifact is the window image plus each capability's own state, and nothing else.
#[no_mangle]
pub extern "C" fn temen_onramp_freeze(mod_ptr: *const u8, mod_len: usize) -> usize {
    let set = |s: i32| unsafe { LAST_STATUS = s };
    // SAFETY: the host guarantees `[mod_ptr, mod_len)` is a live `temen_alloc`ation it just filled.
    let bytes = unsafe { core::slice::from_raw_parts(mod_ptr, mod_len) };
    let Ok(m) = temen_encode::decode_module(bytes) else {
        set(STATUS_DECODE_ERR);
        return 0;
    };
    // SAFETY: single-threaded wasm; shared read of the reactor for this call.
    let Some(reactor) = (unsafe { (*core::ptr::addr_of!(REACTOR)).as_ref() }) else {
        set(STATUS_UNSUPPORTED);
        return 0;
    };
    let artifact = match reactor.freeze(&m) {
        Ok(a) => a,
        Err(e) => {
            // Say *which* refusal: a `FreezeError` names the non-durable handle or the bad geometry,
            // and "status 2" does not. The page logs it beside the failed save.
            // SAFETY: single-threaded wasm; read back only via the `temen_stdout_*` accessors.
            unsafe {
                stash(
                    &mut *core::ptr::addr_of_mut!(OUT),
                    format!("{e:?}").into_bytes(),
                )
            };
            set(STATUS_UNSUPPORTED);
            return 0;
        }
    };
    let len = artifact.len();
    // SAFETY: single-threaded wasm; read back only via the `temen_onramp_artifact_*` accessors.
    unsafe { stash(&mut *core::ptr::addr_of_mut!(ARTIFACT), artifact) };
    set(STATUS_OK);
    len
}

/// Pointer / length of the artifact from the most recent [`temen_onramp_freeze`] (valid until the next
/// freeze; cdylib-managed — do not free).
#[no_mangle]
pub extern "C" fn temen_onramp_artifact_ptr() -> *const u8 {
    unsafe { (*core::ptr::addr_of!(ARTIFACT)).0 }
}
#[no_mangle]
pub extern "C" fn temen_onramp_artifact_len() -> usize {
    unsafe { (*core::ptr::addr_of!(ARTIFACT)).1 }
}

/// Open a reactor from a [`temen_onramp_freeze`] artifact instead of from `_start`: the guest comes
/// back at the frame it was frozen on, and its next frame, on either tier, is the frame that would
/// have come next. Returns `0` on success, else a negative `STATUS_*`; also sets [`temen_status`].
/// Replaces any prior reactor (and, like an open, leaves the caller to clear held moments).
///
/// `[art_ptr, art_len)` is the artifact, `[mod_ptr, mod_len)` the module it was frozen over — a
/// different module refuses. `[name_ptr, name_len)` / `[data_ptr, data_len)` re-serve the file the
/// guest had open through its `fs` capability (the same WAD); pass `name_len == 0` for a guest that
/// granted no `fs`. Capabilities are re-granted **by name** by this host, never carried in the
/// artifact (INVARIANTS #3) — so a save-state is data, not authority.
#[allow(clippy::too_many_arguments)] // an FFI ABI: artifact + module + packed (ptr,len) pairs
#[no_mangle]
pub extern "C" fn temen_onramp_thaw(
    art_ptr: *const u8,
    art_len: usize,
    mod_ptr: *const u8,
    mod_len: usize,
    name_ptr: *const u8,
    name_len: usize,
    data_ptr: *const u8,
    data_len: usize,
) -> i32 {
    let set = |s: i32| unsafe { LAST_STATUS = s };
    // SAFETY: the host guarantees each `[ptr, len)` is a live `temen_alloc`ation it just filled.
    let artifact = unsafe { host_slice(art_ptr, art_len) };
    let bytes = unsafe { host_slice(mod_ptr, mod_len) };
    let m = match temen_encode::decode_module(bytes) {
        Ok(m) => m,
        Err(_) => {
            set(STATUS_DECODE_ERR);
            return -STATUS_DECODE_ERR;
        }
    };
    let fs = if name_len == 0 {
        None
    } else {
        // SAFETY: as above — the host filled both buffers before the call.
        let name = unsafe { host_slice(name_ptr, name_len) };
        let data = unsafe { host_slice(data_ptr, data_len) };
        Some((String::from_utf8_lossy(name).into_owned(), data.to_vec()))
    };
    match OnrampReactor::thaw(artifact, &m, fs) {
        Ok(r) => {
            set_reactor(Some(r));
            set(STATUS_OK);
            0
        }
        Err(status) => {
            set(status);
            -status
        }
    }
}

/// Diagnostic: stash the open reactor's last-trap `Debug` string into [`OUT`] and return its length
/// (`0` if no reactor / no trap). Read the bytes via [`temen_stdout_ptr`]. Lets the page surface *why* a
/// reactor `tick` trapped (the `Trap` variant), not just the `STATUS_TRAP` code.
#[no_mangle]
pub extern "C" fn temen_onramp_trap_len() -> usize {
    // SAFETY: single-threaded wasm; shared read of the reactor.
    let s = unsafe { (*core::ptr::addr_of!(REACTOR)).as_ref() }.map_or("", |r| r.last_trap());
    let bytes = s.as_bytes().to_vec();
    let len = bytes.len();
    // SAFETY: single-threaded wasm; the stash is read back only via `temen_stdout_ptr`.
    unsafe { stash(&mut *core::ptr::addr_of_mut!(OUT), bytes) };
    len
}

// ---- cross-tier `env.call_interp` slot ABI (shared by the three servicers below) ------------------
//
// The emitter (temen-wasm-jit `emit_slot_store` / `emit_slot_load`) packs each cross-tier arg/result
// into the env scratch at a **running slot offset** computed from the callee's signature: scalars
// (`i32` widened, `f32` low 4 bytes, `i64`/`f64` whole) take one 8-byte slot, a `v128` takes two
// (16 raw little-endian bytes, #749). These helpers are the host end of that single encoding, so
// all three `*_call_interp` servicers decode/encode identically. Only `ref`/`cap` values are
// unmarshallable (excluded by `marshallable_sig`; a servicer fails closed if one appears).

/// Running byte offsets of each value of a signature side in the scratch (params and results each
/// start at 0 — result slots overlay arg slots). Mirrors the emitter's `slot_off`.
fn slot_offs(types: &[temen_ir::ValType]) -> Vec<usize> {
    let mut offs = Vec::with_capacity(types.len());
    let mut off = 0usize;
    for t in types {
        offs.push(off);
        off += if *t == temen_ir::ValType::V128 { 16 } else { 8 };
    }
    offs
}

#[cfg(test)]
#[derive(Debug)]
enum SlotVal {
    I32(i32),
    I64(i64),
    F32(f32),
    F64(f64),
    V128([u8; 16]),
}

/// Decode the scratch value at `args_ptr + off` to a [`SlotVal`] of the callee's param type.
///
/// SAFETY: the caller guarantees `args_ptr + off` addresses the full slot(s) of `ty` (8 bytes, 16
/// for `v128`) inside the env scratch.
#[cfg(test)]
unsafe fn read_slot_value(ty: temen_ir::ValType, args_ptr: *const u8, off: usize) -> SlotVal {
    let raw8 = || -> u64 {
        let mut b = [0u8; 8];
        unsafe { core::ptr::copy_nonoverlapping(args_ptr.add(off), b.as_mut_ptr(), 8) };
        u64::from_le_bytes(b)
    };
    match ty {
        temen_ir::ValType::I32 => SlotVal::I32(raw8() as i32),
        temen_ir::ValType::I64 => SlotVal::I64(raw8() as i64),
        temen_ir::ValType::F32 => SlotVal::F32(f32::from_bits(raw8() as u32)),
        temen_ir::ValType::F64 => SlotVal::F64(f64::from_bits(raw8())),
        temen_ir::ValType::V128 => {
            let mut b = [0u8; 16];
            unsafe { core::ptr::copy_nonoverlapping(args_ptr.add(off), b.as_mut_ptr(), 16) };
            SlotVal::V128(b)
        }
        _ => SlotVal::I64(raw8() as i64), // ref/cap never reach a cross-tier leaf; decode defensively
    }
}

/// Encode a cross-tier result [`SlotVal`] into its slot(s) at `args_ptr + off`.
///
/// SAFETY: the caller guarantees `args_ptr + off` addresses the full slot(s) of `v`'s type (8
/// bytes, 16 for `v128`) inside the env scratch.
#[cfg(test)]
unsafe fn write_slot_value(v: &SlotVal, args_ptr: *mut u8, off: usize) -> bool {
    let put8 = |raw: u64| {
        let b = raw.to_le_bytes();
        unsafe { core::ptr::copy_nonoverlapping(b.as_ptr(), args_ptr.add(off), 8) };
    };
    match v {
        SlotVal::I32(x) => put8(*x as u32 as u64),
        SlotVal::I64(x) => put8(*x as u64),
        SlotVal::F32(x) => put8(x.to_bits() as u64),
        SlotVal::F64(x) => put8(x.to_bits()),
        SlotVal::V128(b) => unsafe {
            core::ptr::copy_nonoverlapping(b.as_ptr(), args_ptr.add(off), 16)
        },
    }
    true
}

#[cfg(test)]
mod xcall_slot_tests {
    use super::*;

    /// The two-slot `v128` scratch layout (#749): running offsets skip 16 bytes past a `v128`, and
    /// every marshallable value round-trips write→read bit-exactly at its offset — the host half of
    /// the encoding the emitter's `slot_off`/`emit_slot_store`/`emit_slot_load` produce (the wasmi
    /// differential in temen-wasm-jit `cross_tier.rs` pins the emitter half against this same layout).
    #[test]
    fn v128_two_slot_layout_round_trips() {
        use temen_ir::ValType;
        let sig = [
            ValType::V128,
            ValType::I64,
            ValType::F32,
            ValType::V128,
            ValType::I32,
        ];
        assert_eq!(slot_offs(&sig), vec![0, 16, 24, 32, 48]);

        let vals = [
            SlotVal::V128(*b"0123456789abcdef"),
            SlotVal::I64(-7),
            SlotVal::F32(1.5),
            SlotVal::V128([0xAA; 16]),
            SlotVal::I32(-1),
        ];
        let mut scratch = [0u8; 56];
        let p = scratch.as_mut_ptr();
        for (v, off) in vals.iter().zip(slot_offs(&sig)) {
            // SAFETY: `scratch` covers the signature's full 56-byte slot span.
            assert!(unsafe { write_slot_value(v, p, off) });
        }
        for ((ty, v), off) in sig.iter().zip(&vals).zip(slot_offs(&sig)) {
            // SAFETY: same span as above.
            let got = unsafe { read_slot_value(*ty, p, off) };
            assert_eq!(format!("{got:?}"), format!("{v:?}"), "round-trip at {off}");
        }
    }

    /// #1009 Mechanism 1: the emitted B2 dispatch table's size (`1 << tierup_table_log2(n)`) must
    /// equal the interpreter's `bytecode::SharedSlots` size (`max(1 << ONRAMP_JIT_TABLE_LOG2,
    /// n.next_power_of_two())`) for **every** guest — the two tiers mask `call.dyn` against the
    /// same slot count, so a high-index dispatch reaches the same function on both. A fixed
    /// `1 << ONRAMP_JIT_TABLE_LOG2` under-sized the emitted table for the >1024-function cards
    /// (QuickJS 1185, SQLite 1445, Tcl 2669), so the emitted leaf wrapped a wrong slot.
    #[test]
    fn tierup_table_matches_the_interpreter_shared_slots_size() {
        let floor = 1usize << ONRAMP_JIT_TABLE_LOG2;
        // The interpreter's `SharedSlots::new` sizing, reproduced (the shared-table contract).
        let shared_slots = |n: usize| floor.max(n.next_power_of_two()).max(1);
        // Representative counts: the card function counts plus the boundary and the degenerate case.
        for n in [1usize, 693, 1024, 1025, 1185, 1445, 2669, 4096] {
            assert_eq!(
                1usize << tierup_table_log2(n),
                shared_slots(n),
                "emitted table vs interpreter table for n={n} functions"
            );
        }
        // Below the floor the table stays at the minimum; above it, it grows to cover every func.
        assert_eq!(
            tierup_table_log2(1),
            ONRAMP_JIT_TABLE_LOG2,
            "floor holds for tiny guests"
        );
        assert!(
            1usize << tierup_table_log2(1445) >= 1445,
            "the table covers every function of a >1024-func guest"
        );
    }
}

/// A pump run's first window log2 — 32 MiB. Its backing grows on `vm_map` (#1312), so this is only
/// where the window starts.
const JIT_RUN_WIN_LOG2: u8 = 25;

/// **The chibicc card's compile on the emitted tier** (#1414 S4-3b): [`temen_run_onramp_fs`]'s compile
/// — the same memfs and argv — run on the pump, chibicc's root whole as a leaf. Drive it with the
/// `temen_coop_*` pump (`driveCoopTierupRun`); the emitted IR comes back on `temen_stdout_*` at its end.
/// `shared` as [`temen_coop_open`]'s. Returns `0`, else a negative `STATUS_*` (also in [`LAST_STATUS`])
/// — [`STATUS_UNSUPPORTED`] when the emitter declines chibicc's root (the page then compiles with
/// [`temen_run_onramp_fs`]).
#[no_mangle]
#[allow(clippy::too_many_arguments)] // the card's inputs, plus the memory flag every coop open takes
pub extern "C" fn temen_coop_open_fs(
    mod_ptr: *const u8,
    mod_len: usize,
    img_ptr: *const u8,
    img_len: usize,
    src_ptr: *const u8,
    src_len: usize,
    flags: i32,
    shared: i32,
) -> i32 {
    let set = |s: i32| unsafe { LAST_STATUS = s };
    // SAFETY: the host guarantees each range is a live `temen_alloc`ation it just filled.
    let bytes = unsafe { core::slice::from_raw_parts(mod_ptr, mod_len) };
    let src = unsafe { core::slice::from_raw_parts(src_ptr, src_len) };
    // #1144 — the compiler is the same `chibicc.temen` every Run: decode and verify it once.
    let image = cached_module(chibicc_slot(), bytes)
        .and_then(|c| Ok((c, chibicc_card_image(img_ptr, img_len, src)?)));
    match image {
        Ok((c, image)) => coop_open_fs(c, &image, &chibicc_card_argv(flags), shared != 0),
        Err(status) => {
            set(status);
            -status
        }
    }
}

/// **The self-host card's compile on the emitted tier** (#1414 S4-3b): [`temen_selfhost_emit_object_fs`]'s
/// compile of one of chibicc's own cc1 TUs — the same raw closure image and `--emit-object` argv — run on
/// the pump, chibicc's root whole as a leaf. The window grows as the compile needs, the giant TUs
/// included. Driven, and refused, as [`temen_coop_open_fs`] is, and `shared` is its.
#[no_mangle]
#[allow(clippy::too_many_arguments)] // as `temen_coop_open_fs`
pub extern "C" fn temen_coop_open_selfhost_fs(
    mod_ptr: *const u8,
    mod_len: usize,
    img_ptr: *const u8,
    img_len: usize,
    tu_ptr: *const u8,
    tu_len: usize,
    debug_info: i32,
    shared: i32,
) -> i32 {
    let set = |s: i32| unsafe { LAST_STATUS = s };
    // SAFETY: the host guarantees each range is a live `temen_alloc`ation it just filled.
    let bytes = unsafe { core::slice::from_raw_parts(mod_ptr, mod_len) };
    let image = unsafe { core::slice::from_raw_parts(img_ptr, img_len) };
    let tu = unsafe { core::slice::from_raw_parts(tu_ptr, tu_len) };
    // The C card's compiler slot (#1144): one decode and verify across the card's TUs.
    match cached_module(chibicc_slot(), bytes) {
        Ok(c) => coop_open_fs(
            c,
            image,
            &chibicc_selfhost_argv(tu, debug_info != 0),
            shared != 0,
        ),
        Err(status) => {
            set(status);
            -status
        }
    }
}

/// Pointer / length of the captured stdout from the most recent [`temen_run_pb`] (valid until the next
/// `temen_run_pb`; do not `temen_dealloc` it).
#[no_mangle]
pub extern "C" fn temen_stdout_ptr() -> *const u8 {
    unsafe { (*core::ptr::addr_of!(OUT)).0 }
}
#[no_mangle]
pub extern "C" fn temen_stdout_len() -> usize {
    unsafe { (*core::ptr::addr_of!(OUT)).1 }
}
/// Pointer / length of the data image from the most recent [`temen_pg_snapshot`] (valid until the next
/// snapshot; do not `temen_dealloc` it).
#[no_mangle]
pub extern "C" fn temen_pg_snapshot_ptr() -> *const u8 {
    unsafe { (*core::ptr::addr_of!(PG_SNAP)).0 }
}
#[no_mangle]
pub extern "C" fn temen_pg_snapshot_len() -> usize {
    unsafe { (*core::ptr::addr_of!(PG_SNAP)).1 }
}
/// Pointer / length of the captured stderr from the most recent [`temen_run_pb`] (same lifetime rule).
#[no_mangle]
pub extern "C" fn temen_stderr_ptr() -> *const u8 {
    unsafe { (*core::ptr::addr_of!(ERR)).0 }
}
#[no_mangle]
pub extern "C" fn temen_stderr_len() -> usize {
    unsafe { (*core::ptr::addr_of!(ERR)).1 }
}
/// Exit code from the most recent run (valid when [`temen_status`] is [`STATUS_EXIT`]).
#[no_mangle]
pub extern "C" fn temen_exit_code() -> i32 {
    unsafe { EXIT_CODE }
}

/// #1714 — the trap the most recent run ended in, by name (`Trap::name`: `"MemoryFault"`,
/// `"DivByZero"`, …), or empty when it did not trap. [`temen_status`] says only `STATUS_TRAP`; this
/// is what lets an embedder report a segfault as a segfault rather than a generic crash. The bytes
/// are static — valid for the life of the module.
#[no_mangle]
pub extern "C" fn temen_trap_ptr() -> *const u8 {
    unsafe { core::ptr::addr_of!(LAST_TRAP).read() }.as_ptr()
}
#[no_mangle]
pub extern "C" fn temen_trap_len() -> usize {
    unsafe { core::ptr::addr_of!(LAST_TRAP).read() }.len()
}
/// #1714 — for a `MemoryFault`, the window-relative faulting address of the most recent run (a NULL
/// dereference is `0`); `-1` when the run did not fault on an address.
#[no_mangle]
pub extern "C" fn temen_fault_addr() -> i64 {
    unsafe { FAULT_ADDR }
}

/// The value the guest's top-level function returned on the most recent run (valid when
/// [`temen_status`] is [`STATUS_OK`]; `0` after an exit or trap). This is the same result
/// `temen_run_onramp` returns on the interpreter, so the page shows an identical value on every tier
/// for a returned program (INVARIANT 9).
#[no_mangle]
pub extern "C" fn temen_run_value() -> i64 {
    unsafe { RUN_VALUE }
}

/// Decode the module at `[mod_ptr, mod_len)` and run function 0 (single `i64` `arg`, deny-all
/// `Host`) over a window **seeded** with `[init_ptr, init_len)`, then capture the final window image
/// (see [`capture_exec`]). Returns the guest's `i64` result; sets [`LAST_STATUS`]. The captured image
/// (the first `init_len` bytes of memory after the run) is read via [`temen_snapshot_ptr`] /
/// [`temen_snapshot_len`] and is cdylib-managed (valid until the next call; do not `temen_dealloc` it).
#[no_mangle]
pub extern "C" fn temen_run_capture(
    mod_ptr: *const u8,
    mod_len: usize,
    init_ptr: *const u8,
    init_len: usize,
    arg: i64,
) -> i64 {
    let set = |s: i32| unsafe { LAST_STATUS = s };
    // SAFETY: the host guarantees both ranges are live `temen_alloc`ations it just filled.
    let bytes = unsafe { core::slice::from_raw_parts(mod_ptr, mod_len) };
    let init: &[u8] = if init_ptr.is_null() || init_len == 0 {
        &[]
    } else {
        unsafe { core::slice::from_raw_parts(init_ptr, init_len) }
    };
    let m = match temen_encode::decode_module(bytes) {
        Ok(m) => m,
        Err(_) => {
            set(STATUS_DECODE_ERR);
            return 0;
        }
    };
    let out = capture_exec(&m, init, arg);
    set(out.status);
    // SAFETY: single-threaded wasm; the slot is read back only via the export accessors.
    unsafe { stash(&mut *core::ptr::addr_of_mut!(SNAP), out.snapshot) };
    out.value
}

/// Pointer / length of the captured final window image from the most recent [`temen_run_capture`].
#[no_mangle]
pub extern "C" fn temen_snapshot_ptr() -> *const u8 {
    unsafe { (*core::ptr::addr_of!(SNAP)).0 }
}
#[no_mangle]
pub extern "C" fn temen_snapshot_len() -> usize {
    unsafe { (*core::ptr::addr_of!(SNAP)).1 }
}

// ---- playground: in-browser TEMEN-text front end (parse → verify → encode) ------------------------

/// Compile the **Temen text** at `[src_ptr, src_len)` (UTF-8) into the `temen-encode` binary form the
/// `temen_run*` / `temen_par_*` entries consume: parse (`temen-text`) → verify (`temen-verify`) → encode.
/// Returns `1` and stashes the encoded module bytes, or `0` and stashes a UTF-8 error message
/// (which stage failed and why). Read the stash via [`temen_parse_ptr`] + [`temen_parse_len`] before
/// the next call — this is the playground's front end, so rejects must come back as *messages*,
/// not statuses.
#[no_mangle]
pub extern "C" fn temen_parse(src_ptr: *const u8, src_len: usize) -> i32 {
    let bytes: &[u8] = if src_ptr.is_null() || src_len == 0 {
        &[]
    } else {
        // SAFETY: the host guarantees `[src_ptr, src_len)` is a live allocation it just filled.
        unsafe { core::slice::from_raw_parts(src_ptr, src_len) }
    };
    // SAFETY: single-threaded main-thread use; the slot is read back only via the accessors below.
    let put = |ok: i32, data: Vec<u8>| -> i32 {
        unsafe { stash(&mut *core::ptr::addr_of_mut!(PARSE), data) };
        ok
    };
    let src = match core::str::from_utf8(bytes) {
        Ok(s) => s,
        Err(e) => return put(0, format!("source is not UTF-8: {e}").into_bytes()),
    };
    let m = match temen_text::parse_module(src) {
        Ok(m) => m,
        // `ParseError`'s Display already carries the "parse error: " prefix.
        Err(e) => return put(0, format!("{e}").into_bytes()),
    };
    if let Err(e) = temen_verify::verify_module(&m) {
        return put(0, format!("verify error: {e:?}").into_bytes());
    }
    put(1, temen_encode::encode_module(&m))
}

/// Pointer / length of the most recent [`temen_parse`] output (module bytes on `1`, error text on `0`).
#[no_mangle]
pub extern "C" fn temen_parse_ptr() -> *const u8 {
    unsafe { (*core::ptr::addr_of!(PARSE)).0 }
}
#[no_mangle]
pub extern "C" fn temen_parse_len() -> usize {
    unsafe { (*core::ptr::addr_of!(PARSE)).1 }
}
/// The stashed [`temen_parse`] output (same cdylib-managed lifetime as `OUT`/`ERR`).
static mut PARSE: (*mut u8, usize) = (core::ptr::null_mut(), 0);

// ---- Debug Adapter Protocol (DEBUGGING.md) — the debugger, over the bytecode engine --------------
// The playground drives the same `temen-dap` server the CLI/editor use, but selecting the **bytecode**
// backend (`"engine":"bytecode"` in `launch`) so it debugs the engine that actually ships, never the
// tree-walker (which stays the differential oracle). The wire is trivial: JS sends a DAP request JSON,
// the cdylib parses it, calls the pure `DapServer::handle`, and stashes the reply (a JSON array of one
// response + any events) for the JS to read back — the same request→messages logic the `dap.rs` tests
// drive, minus the `Content-Length` framing (`run_stdio`, unused in wasm).

/// The live DAP session's server (single-threaded, main-thread only, like every stash here).
static mut DAP_SERVER: Option<temen_dap::DapServer> = None;
/// The stashed reply of the most recent [`temen_dap_request`] (cdylib-managed, like `PARSE`).
static mut DAP_OUT: (*mut u8, usize) = (core::ptr::null_mut(), 0);

/// Start a fresh debug session (drop any prior server). Call before the `initialize` request so each
/// session begins clean.
#[no_mangle]
pub extern "C" fn temen_dap_reset() -> i32 {
    // SAFETY: single-threaded main-thread state, like `PARSE`/`OUT`.
    unsafe {
        *core::ptr::addr_of_mut!(DAP_SERVER) = Some(temen_dap::DapServer::new());
    }
    0
}

/// Feed one DAP request (a JSON object at `[ptr, len)`) to the session server and stash the JSON array
/// of reply messages (`[response, event…]`) for [`temen_dap_response_ptr`] + [`temen_dap_response_len`].
/// Returns `0`, or `-1` if the request isn't valid UTF-8 / JSON. Lazily creates the server if
/// [`temen_dap_reset`] wasn't called first.
#[no_mangle]
pub extern "C" fn temen_dap_request(ptr: *const u8, len: usize) -> i32 {
    // SAFETY: the host guarantees `[ptr, len)` is a live allocation it just filled.
    let bytes: &[u8] = unsafe { host_slice(ptr, len) };
    // SAFETY: single-reader stash on the main thread, like the `temen_parse` accessors.
    let put = |data: Vec<u8>| unsafe { stash(&mut *core::ptr::addr_of_mut!(DAP_OUT), data) };
    let text = match core::str::from_utf8(bytes) {
        Ok(s) => s,
        Err(_) => {
            put(Vec::new());
            return -1;
        }
    };
    let req = match temen_dap::parse(text) {
        Some(j) => j,
        None => {
            put(Vec::new());
            return -1;
        }
    };
    // SAFETY: single-threaded; the server is only ever touched from the main thread.
    let server = unsafe {
        let slot = &mut *core::ptr::addr_of_mut!(DAP_SERVER);
        if slot.is_none() {
            *slot = Some(temen_dap::DapServer::new());
        }
        slot.as_mut().unwrap()
    };
    // A top-level JSON **array** batches requests (INTERACTIVE_EMBEDDING.md, the step+reads
    // bundle): each element is handled in order and the reply messages concatenate into the one
    // reply array — a step + N state reads in a single FFI crossing. A single object stays the
    // one-request pump; the reply shape is identical either way (`web/dap.js` already consumes an
    // array and filters by `type`).
    let reply = match &req {
        temen_dap::Json::Arr(reqs) => {
            let mut msgs = Vec::new();
            for r in reqs {
                msgs.extend(server.handle(r));
            }
            temen_dap::Json::Arr(msgs)
        }
        _ => temen_dap::Json::Arr(server.handle(&req)),
    }
    .to_string()
    .into_bytes();
    put(reply);
    0
}

/// Pointer / length of the most recent [`temen_dap_request`] reply (a JSON array of DAP messages).
#[no_mangle]
pub extern "C" fn temen_dap_response_ptr() -> *const u8 {
    unsafe { (*core::ptr::addr_of!(DAP_OUT)).0 }
}
#[no_mangle]
pub extern "C" fn temen_dap_response_len() -> usize {
    unsafe { (*core::ptr::addr_of!(DAP_OUT)).1 }
}

// ---- W3 in the browser: run-mode memory profiling (INTERACTIVE_EMBEDDING.md slice 4) -------------
// The debug tier feeds the host-side models through the access sink (`temen-dap`); a **non-debug**
// profiling run uses the W3 instrumentation pass instead: rewrite the module so every memory op
// announces itself on a host-fn capability — the `temen-run` `with_mem_hooks` twin, reproduced here
// because the cdylib depends on neither `temen-run` nor its OS-bound PAL (`temen-opt` is pure IR and
// wasm-clean) — feed the same `MemModel`, and stash its stats JSON. The rewrite never meets a
// debugger: run-mode entries inspect nothing, so the inserted ops are invisible by construction.

/// The stashed stats JSON of the most recent [`temen_mem_profile`] run.
static mut MEMPROF: (*mut u8, usize) = (core::ptr::null_mut(), 0);

/// The `temen-run` `decode_mem_event` twin (the op/arg layout is owned by
/// `temen_opt::instrument::mem_hook_op`). Drift between the twins is pinned by
/// `browser/tests/mem_profile.rs`, which compares this hook-fed model against a sink-fed one on
/// the same guest, stats-for-stats.
fn decode_mem_event(op: u32, args: &[i64]) -> Option<temen_runtime::debug::MemEvent> {
    use temen_opt::instrument::mem_hook_op as k;
    use temen_runtime::debug::MemEvent as E;
    let a = |i: usize| args.get(i).copied().map(|v| v as u64);
    Some(match (op, args.len()) {
        (k::LOAD, 2) => E::Load {
            addr: a(0)?,
            width: args[1] as u8,
        },
        (k::STORE, 2) => E::Store {
            addr: a(0)?,
            width: args[1] as u8,
        },
        (k::ATOMIC_LOAD, 2) => E::AtomicLoad {
            addr: a(0)?,
            width: args[1] as u8,
        },
        (k::ATOMIC_STORE, 2) => E::AtomicStore {
            addr: a(0)?,
            width: args[1] as u8,
        },
        (k::ATOMIC_RMW, 2) => E::AtomicRmw {
            addr: a(0)?,
            width: args[1] as u8,
        },
        (k::ATOMIC_CMPXCHG, 2) => E::AtomicCmpxchg {
            addr: a(0)?,
            width: args[1] as u8,
        },
        (k::COPY, 3) => E::Copy {
            dst: a(0)?,
            src: a(1)?,
            len: a(2)?,
        },
        (k::FILL, 2) => E::Fill {
            dst: a(0)?,
            len: a(1)?,
        },
        _ => return None,
    })
}

/// Profile `[ptr, len)`'s module (function 0, deny-all plus the hook grant — a compute guest):
/// instrument with the W3 pass, re-verify (fail-closed like every rewrite), run on the bytecode
/// engine feeding a [`temen_dap::models::MemModel`] (geometry from the args; `0` = the teaching
/// default), and stash the stats JSON for [`temen_mem_profile_stats_ptr`]. Returns `0` on a clean
/// run, `1` on a guest trap (stats still stashed — the final event is the attempted faulting
/// access), `-1` undecodable, `-2` manifest-carrying (fail-closed: the hook grant would occupy
/// import slot 0 — IMPORTS.md §2.1, the `temen-run` rule), `-3` failed re-verification, `-4`
/// outside the bytecode subset.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn temen_mem_profile(
    ptr: *const u8,
    len: usize,
    l1_sets: u32,
    l1_ways: u32,
    l1_line: u32,
    l2_sets: u32,
    l2_ways: u32,
    l2_line: u32,
    page_size: u32,
) -> i32 {
    use std::sync::{Arc, Mutex};
    let put = |data: Vec<u8>| unsafe { stash(&mut *core::ptr::addr_of_mut!(MEMPROF), data) };
    // SAFETY: the host guarantees `[ptr, len)` is a live allocation it just filled.
    let bytes: &[u8] = unsafe { core::slice::from_raw_parts(ptr, len) };
    let Ok(m) = temen_encode::decode_module(bytes) else {
        put(Vec::new());
        return -1;
    };
    if !m.imports.is_empty() {
        put(Vec::new());
        return -2;
    }
    // Slot 0 of a fresh `temen-runtime` Powerbox deterministically receives handle `pack(0, 1)`.
    let handle = temen_ir::handles::pack(0, 1);
    let spec = temen_opt::instrument::MemHookSpec {
        type_id: temen_ir::cap_id::GUEST_IMPL_BASE,
        handle,
    };
    let (im, _stats) = temen_opt::instrument::instrument_mem_hooks(&m, spec);
    if let Err(e) = temen_verify::verify_module(&im) {
        put(format!("{e:?}").into_bytes()); // the error text, for diagnostics
        return -3;
    }
    let d = temen_dap::models::MemModelCfg::default();
    let dim = |v: u32, def: u64| if v == 0 { def } else { v as u64 };
    let cfg = temen_dap::models::MemModelCfg {
        l1: temen_dap::models::CacheCfg {
            sets: dim(l1_sets, d.l1.sets),
            ways: if l1_ways == 0 {
                d.l1.ways
            } else {
                l1_ways as usize
            },
            line: dim(l1_line, d.l1.line),
        },
        l2: temen_dap::models::CacheCfg {
            sets: dim(l2_sets, d.l2.sets),
            ways: if l2_ways == 0 {
                d.l2.ways
            } else {
                l2_ways as usize
            },
            line: dim(l2_line, d.l2.line),
        },
        page_size: dim(page_size, d.page_size),
    };
    let model = Arc::new(Mutex::new(temen_dap::models::MemModel::new(cfg)));
    model
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .set_snapshots(false); // run-mode: forward-only clock, no seeks

    struct MemHookCap {
        model: Arc<Mutex<temen_dap::models::MemModel>>,
        clock: std::sync::atomic::AtomicU64,
    }
    impl temen_runtime::CapHandler for MemHookCap {
        fn call(
            &self,
            _domain: temen_kernel::DomainId,
            _ctx: temen_kernel::ContextId,
            _handle: i32,
            _type_id: u32,
            op: u32,
            args: &[i64],
            _mem: Option<&dyn temen_kernel::GuestMem>,
        ) -> temen_kernel::CapOutcome {
            if let Some(ev) = decode_mem_event(op, args) {
                let n = self
                    .clock
                    .fetch_add(1, std::sync::atomic::Ordering::Relaxed)
                    + 1;
                self.model
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .observe(n, 0, ev);
            }
            temen_kernel::CapOutcome::Ready(Vec::new())
        }
    }

    let Ok(eng) = temen_runtime::compile_bytecode(&im) else {
        put(Vec::new());
        return -4;
    };
    let mut run_cfg = temen_runtime::RunConfig {
        caps: Arc::new(MemHookCap {
            model: Arc::clone(&model),
            clock: std::sync::atomic::AtomicU64::new(0),
        }),
        initial_grants: vec![temen_runtime::InitialGrant {
            name: "mem_hook".to_string(),
            kind: temen_runtime::GrantKind::Host {
                type_id: temen_ir::cap_id::GUEST_IMPL_BASE,
                inner_handle: 0,
            },
        }],
        ..run_config(u64::MAX)
    };
    if let Some(mc) = im.memory {
        if let Some(declared) = 1u64.checked_shl(u32::from(mc.size_log2)) {
            run_cfg.limits.mem = run_cfg.limits.mem.max(declared);
        }
    }
    let out = temen_runtime::run(eng, 0, &[], run_cfg);
    let status = match out.exit {
        temen_kernel::ContextExit::Returned(_) => 0,
        temen_kernel::ContextExit::Trapped(_) | temen_kernel::ContextExit::Exited(_) => 1,
    };
    let json = model
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .stats_json()
        .to_string();
    put(json.into_bytes());
    status
}

/// Pointer / length of the most recent [`temen_mem_profile`] stats JSON.
#[no_mangle]
pub extern "C" fn temen_mem_profile_stats_ptr() -> *const u8 {
    unsafe { (*core::ptr::addr_of!(MEMPROF)).0 }
}
#[no_mangle]
pub extern "C" fn temen_mem_profile_stats_len() -> usize {
    unsafe { (*core::ptr::addr_of!(MEMPROF)).1 }
}

// ---- wasm-JIT tier (BROWSER.md § "wasm-JIT tier"), slice 2: emit + expose to the JS host ---------

/// Trap codes the emitted wasm delivers through its `env.trap` import — re-exported from the
/// emitter so the JS linker names them without hard-coding. `f{i}` calls `env.trap(code)` then
/// `unreachable`; because the JS host calls the emitted function **directly** (not via this
/// cdylib), that `unreachable` surfaces as a catchable `RuntimeError` at the JS boundary — the host
/// reads the code it recorded to classify the trap (exactly the slice-1 differential model).
pub const WASMJIT_TRAP_OUT_OF_FUEL: i32 = temen_wasm_jit::TRAP_OUT_OF_FUEL;
pub const WASMJIT_TRAP_MEMORY_FAULT: i32 = temen_wasm_jit::TRAP_MEMORY_FAULT;

/// Compile the encoded Temen module at `[mod_ptr, mod_len)` to a **WebAssembly module** (the wasm-JIT
/// tier). Returns `1` and stashes the emitted wasm bytes when the whole module is JIT-eligible (its
/// every function is in the emitter's v1 subset), or `0` when it is not — the fail-closed signal for
/// the host to keep running the module on the bytecode interpreter (`temen_run`). Read the bytes via
/// [`temen_wasmjit_ptr`] + [`temen_wasmjit_len`] before the next call.
///
/// The emitted module imports `env.memory` + `env.trap`; the host instantiates it against **this
/// cdylib's own linear memory** (its exported `memory`) so an `temen_alloc`ed window/`env` cell is
/// addressable in both, then calls the exported `f{i}(win, env, ...args)` directly. `size_log2` of
/// the module's declared memory bakes the guard bound into the emitted confinement, so the host
/// need only size the window ≥ `1 << size_log2`.
#[no_mangle]
pub extern "C" fn temen_wasmjit_compile(mod_ptr: *const u8, mod_len: usize) -> i32 {
    // The browser default: entry func 0, shared memory (`shared = 1`) — the emitted module links
    // against this cdylib's shared linear memory (the threads build). See [`temen_wasmjit_compile_full`].
    temen_wasmjit_compile_full(mod_ptr, mod_len, 0, 1)
}

/// [`temen_wasmjit_compile`] with the JIT entry and memory-shared flag exposed. `entry` is the Temen
/// function the host will call (the emitted export is `f{entry}`; the cross-engine bench runs an
/// arbitrary kernel, not always func 0). `shared` selects the `env.memory` import's shared flag —
/// `1` for the browser threads build (shared memory), `0` for a plain cdylib (the bench, whose
/// exported memory is non-shared); it must match the memory the host links against.
#[no_mangle]
pub extern "C" fn temen_wasmjit_compile_full(
    mod_ptr: *const u8,
    mod_len: usize,
    entry: u32,
    shared: i32,
) -> i32 {
    let bytes: &[u8] = if mod_ptr.is_null() || mod_len == 0 {
        &[]
    } else {
        // SAFETY: the host guarantees `[mod_ptr, mod_len)` is a live allocation it just filled.
        unsafe { core::slice::from_raw_parts(mod_ptr, mod_len) }
    };
    let Ok(m) = temen_encode::decode_module(bytes) else {
        return 0;
    };
    // This FFI services cross-tier leaves on a *throwaway* window ([`temen_wasmjit_call_interp`], via
    // `bytecode::compile_and_run` with no window), so it can only accept guests whose cross-tier
    // callees are memory-free leaves — the `mixed_ok` condition. `compile_jit`'s wasm-driven path can
    // *also* emit reactor guests with memory/cap-touching cross-tier callees over a *shared* window,
    // which this callback can't service — so gate on `mixed_ok` first and fail closed otherwise. For a
    // `mixed_ok` guest the emitted wasm is byte-identical to the old `compile_module_mixed_entry`
    // (reactor's cross-tier set collapses to exactly the memory-free leaves). Emits `f{entry}`; a
    // fully-in-subset guest is the special case with no leaves.
    if !temen_wasm_jit::analyze_from(&m, entry).mixed_ok {
        return 0;
    }
    match temen_wasm_jit::compile_jit(&m, temen_wasm_jit::Shape::Batch { entry }, shared != 0) {
        Ok(temen_wasm_jit::Artifact {
            wasm,
            drive: temen_wasm_jit::DriveMode::WasmDriven { .. },
            ..
        }) => {
            // SAFETY: single-reader stash on the main thread, like the `temen_parse` accessors.
            unsafe { stash(&mut *core::ptr::addr_of_mut!(WASMJIT), wasm) };
            // Keep the decoded module for the cross-tier callback (it runs an interp leaf).
            unsafe { *core::ptr::addr_of_mut!(WASMJIT_MOD) = Some(m) };
            1
        }
        _ => 0,
    }
}

/// Emit a **§22 Model B2** unit: like [`temen_wasmjit_compile`] but the module *imports* one shared
/// `env.__indirect_function_table` (sized `1 << table_log2` = the `Jit` grant's reservation) instead
/// of declaring a private one, and populates no slots — the JS host owns the shared
/// `WebAssembly.Table`, writing each unit's `f0` funcref into its slot on `install` (`table.set`) and
/// nulling it on `uninstall`. So an installed unit is a funcref another instance's `call.dyn`
/// reaches through the one shared table (`temen_wasm_jit::compile_module_b2`; the native differential is
/// `crates/temen-wasm-jit/tests/b2_install.rs`). Emitted bytes are stashed exactly like
/// [`temen_wasmjit_compile`] (read via [`temen_wasmjit_ptr`]/[`temen_wasmjit_len`]); `0` if the module is
/// outside the emitter subset. `shared` matches the linked memory's shared flag as in
/// [`temen_wasmjit_compile_full`].
#[no_mangle]
pub extern "C" fn temen_wasmjit_compile_b2(
    mod_ptr: *const u8,
    mod_len: usize,
    table_log2: u32,
    shared: i32,
) -> i32 {
    let bytes: &[u8] = if mod_ptr.is_null() || mod_len == 0 {
        &[]
    } else {
        // SAFETY: the host guarantees `[mod_ptr, mod_len)` is a live allocation it just filled.
        unsafe { core::slice::from_raw_parts(mod_ptr, mod_len) }
    };
    let Ok(m) = temen_encode::decode_module(bytes) else {
        return 0;
    };
    match temen_wasm_jit::compile_module_b2(&m, shared != 0, table_log2) {
        Ok(wasm) => {
            // SAFETY: single-reader stash on the main thread, like the `temen_parse` accessors.
            unsafe { stash(&mut *core::ptr::addr_of_mut!(WASMJIT), wasm) };
            // Keep the decoded module for `temen_wasmjit_init_window` (its data segments) + call_interp.
            unsafe { *core::ptr::addr_of_mut!(WASMJIT_MOD) = Some(m) };
            1
        }
        Err(_) => 0,
    }
}

/// Pointer / length of the most recent [`temen_wasmjit_compile`] output (emitted wasm bytes).
#[no_mangle]
pub extern "C" fn temen_wasmjit_ptr() -> *const u8 {
    unsafe { (*core::ptr::addr_of!(WASMJIT)).0 }
}
#[no_mangle]
pub extern "C" fn temen_wasmjit_len() -> usize {
    unsafe { (*core::ptr::addr_of!(WASMJIT)).1 }
}
/// The stashed emitted-wasm bytes (same cdylib-managed lifetime as `OUT`/`ERR`).
static mut WASMJIT: (*mut u8, usize) = (core::ptr::null_mut(), 0);
/// The decoded module of the most recent [`temen_wasmjit_compile`], for [`temen_wasmjit_call_interp`].
static mut WASMJIT_MOD: Option<temen_ir::Module> = None;

/// Bytes the host must allocate for the `env` cell — the fuel counter plus the cross-tier scratch
/// (`env.call_interp` marshals its i64 arg/result slots there). The JS linker sizes the `env`
/// allocation with this.
#[no_mangle]
pub extern "C" fn temen_wasmjit_env_bytes() -> usize {
    temen_wasm_jit::ENV_CELL_BYTES
}

/// #1414 5d: bytes of the env cell's call scratch, from the `argsPtr` an emitted `env.call_interp`
/// passes: the slots a bounce reads its arguments from and writes its results to. A host whose env
/// cell is in a window's own memory copies them through the engine's memory around the bounce.
#[no_mangle]
pub extern "C" fn temen_wasmjit_call_scratch_bytes() -> usize {
    temen_wasm_jit::XCALL_MAX_SLOTS * 8
}

/// #2126: byte offset of the env cell's fault address (`i64`), which an emitted `MemoryFault` guard
/// writes before it traps ([`temen_coop_deliver_fault_addr`]).
#[no_mangle]
pub extern "C" fn temen_wasmjit_fault_off() -> usize {
    temen_wasm_jit::ENV_FAULT_OFF
}

/// #1773: byte offset of the env cell's `vcpu.tls` word (`i64`, 8-aligned), synced across
/// emitted entry, bounces, resumes, and returns/traps.
#[no_mangle]
pub extern "C" fn temen_wasmjit_tls_off() -> usize {
    temen_wasm_jit::ENV_TLS_OFF
}

/// #1627: byte offset of the env cell's spill cursor (`i32`); the region's end follows at `+ 4`.
#[no_mangle]
pub extern "C" fn temen_wasmjit_spill_sp_off() -> usize {
    temen_wasm_jit::ENV_SPILL_SP_OFF
}

/// Materialize the most recent [`temen_wasmjit_compile`] module's **data segments** into the window at
/// `[win_ptr, win_ptr + win_size)` — the emitted code only loads/stores, so the host must lay the
/// module's initialized data into the window before running `f{entry}` (exactly what the
/// interpreter's window init does). Writes each `data.bytes` at `data.offset`, clamped to the
/// window. Call once, after allocating the window, before the first run.
#[no_mangle]
pub extern "C" fn temen_wasmjit_init_window(win_ptr: *mut u8, win_size: usize) {
    // SAFETY: set by the preceding `temen_wasmjit_compile`; single-threaded page use.
    let Some(m) = (unsafe { (*core::ptr::addr_of!(WASMJIT_MOD)).as_ref() }) else {
        return;
    };
    for seg in &m.data {
        let off = seg.offset as usize;
        let end = off.saturating_add(seg.bytes.len());
        if end > win_size {
            continue; // a segment past the window is the host's error; skip rather than corrupt
        }
        // SAFETY: `[win_ptr, win_ptr+win_size)` is a live host allocation; `[off, end) ⊆ window`.
        unsafe {
            core::ptr::copy_nonoverlapping(seg.bytes.as_ptr(), win_ptr.add(off), seg.bytes.len());
        }
    }
}

/// Service one cross-tier call (BROWSER.md § "wasm-JIT tier", slice 3c). The emitted mixed-tier
/// module calls this (via its `env.call_interp` import, relayed by the JS host) when JITted code
/// reaches an **interp leaf**: `func` is the Temen function index, `args_ptr` points at its i64 arg
/// slots in linear memory. Runs the leaf on the **bytecode interpreter** (the leaf is memory-free by
/// construction — see the emitter's `interp_leaf`), writes its i64 result slots back over the same
/// `args_ptr`, and returns `0`; on a trap returns `1` so the JS host throws (unwinding the emitted
/// wasm to the top-level `f0` caller — the slice-1/2 trap model).
#[no_mangle]
pub extern "C" fn temen_wasmjit_call_interp(func: u32, args_ptr: *mut u8) -> i32 {
    // SAFETY: `WASMJIT_MOD` is set by the preceding `temen_wasmjit_compile`; single-threaded page use.
    let Some(m) = (unsafe { (*core::ptr::addr_of!(WASMJIT_MOD)).as_ref() }) else {
        return 1;
    };
    let Some(callee) = m.funcs.get(func as usize) else {
        return 1;
    };
    let is_scalar = |t: &temen_ir::ValType| {
        matches!(
            t,
            temen_ir::ValType::I32
                | temen_ir::ValType::I64
                | temen_ir::ValType::F32
                | temen_ir::ValType::F64
        )
    };
    if !callee.params.iter().all(is_scalar) || !callee.results.iter().all(is_scalar) {
        return 1;
    }
    let nresults = callee.results.len();
    let args: Vec<i64> = slot_offs(&callee.params)
        .into_iter()
        .map(|o| {
            let mut b = [0u8; 8];
            // SAFETY: host guarantees `args_ptr` addresses the full slot span inside env scratch.
            unsafe { core::ptr::copy_nonoverlapping(args_ptr.add(o), b.as_mut_ptr(), 8) };
            i64::from_le_bytes(b)
        })
        .collect();
    let Ok(eng) = temen_runtime::compile_bytecode(m) else {
        return 1;
    };
    let out = temen_runtime::run(eng, func, &args, run_config(u64::MAX));
    match out.exit {
        temen_kernel::ContextExit::Returned(vals) if vals.len() == nresults => {
            for (v, o) in vals.iter().zip(slot_offs(&callee.results)) {
                let b = (*v as u64).to_le_bytes();
                // SAFETY: `args_ptr + o` is within the env scratch (result slots overlay args).
                unsafe { core::ptr::copy_nonoverlapping(b.as_ptr(), args_ptr.add(o), 8) };
            }
            0
        }
        _ => 1, // trap, unsupported, or arity mismatch → the host throws
    }
}

/// Run `m`'s function 0 under a deterministic **3-cap powerbox** — `Stream(Out)` (type 0), `Exit`
/// (type 1), and a host-fn (type 13), granted in that order — so the §7 reflection ops
/// `self.count` / `self.get` see a fixed, known capability table. Passes `arg` only if the
/// entry takes one. Returns `(status, i64-widened value)`. Shared by [`temen_run_reflect`] and
/// `gencorpus`.
pub fn reflect_exec(m: &temen_ir::Module, arg: i64) -> (i32, i64) {
    let Ok(eng) = temen_runtime::compile_bytecode(m) else {
        return (STATUS_UNSUPPORTED, 0);
    };
    struct NoopHostProc;
    impl temen_runtime::CapHandler for NoopHostProc {
        fn call(
            &self,
            _domain: temen_kernel::DomainId,
            _ctx: temen_kernel::ContextId,
            _handle: i32,
            _type_id: u32,
            _op: u32,
            _args: &[i64],
            _mem: Option<&dyn temen_kernel::GuestMem>,
        ) -> temen_kernel::CapOutcome {
            temen_kernel::CapOutcome::Ready(vec![0])
        }
    }
    let pb = temen_runtime::StdPowerbox::new(Vec::new());
    let mut router = temen_runtime::CapRouter::new();
    let pb_arc: std::sync::Arc<dyn temen_runtime::CapHandler> =
        std::sync::Arc::clone(&pb) as std::sync::Arc<dyn temen_runtime::CapHandler>;
    router.route_type(temen_ir::cap_id::STREAM, std::sync::Arc::clone(&pb_arc));
    router.route_type(temen_ir::cap_id::EXIT, pb_arc);
    router.route_type(
        temen_ir::cap_id::GUEST_IMPL_BASE,
        std::sync::Arc::new(NoopHostProc),
    );
    let mut cfg = temen_runtime::RunConfig {
        caps: std::sync::Arc::new(router),
        initial_grants: vec![
            temen_runtime::InitialGrant {
                name: "stdout".to_string(),
                kind: temen_runtime::GrantKind::Host {
                    type_id: temen_ir::cap_id::STREAM,
                    inner_handle: temen_runtime::STD_HANDLE_STDOUT,
                },
            },
            temen_runtime::InitialGrant {
                name: "exit".to_string(),
                kind: temen_runtime::GrantKind::Host {
                    type_id: temen_ir::cap_id::EXIT,
                    inner_handle: temen_runtime::STD_HANDLE_EXIT,
                },
            },
            temen_runtime::InitialGrant {
                name: "host_proc".to_string(),
                kind: temen_runtime::GrantKind::Host {
                    type_id: temen_ir::cap_id::GUEST_IMPL_BASE,
                    inner_handle: 0,
                },
            },
        ],
        ..run_config(1_000_000)
    };
    pb.attach_domain_control(&mut cfg);
    let arity = m.funcs.first().map_or(0, |f| f.params.len());
    let args: Vec<i64> = if arity >= 1 {
        vec![i64::from(arg as i32)]
    } else {
        Vec::new()
    };
    let out = temen_runtime::run(eng, 0, &args, cfg);
    runtime_eval_i64(m, &out)
}

/// A unit the guest-JIT path installs and calls: `service(a, b) = a*b + 100`. Host-compiled (the
/// bytecode entry builds memory from the module, so no in-guest blob seeding is needed).
const JIT_SERVICE: &str = r#"memory 16
func (i32, i32) -> (i32) {
block 0 (v0: i32, v1: i32) {
  v2 = i32.mul v0 v1
  v3 = i32.const 100
  v4 = i32.add v2 v3
  return v4
  }
}
"#;

/// Run `m`'s function 0 with a **`Jit`** cap (iface 11) and a host-compiled [`JIT_SERVICE`] unit:
/// the guest receives `(jit_handle, code_handle, a, b)`, `install`s the unit into its dispatch table
/// (op 3), then `call.dyn`s it — guest-driven code loading, **interpreted** (the bytecode engine
/// lowers the submitted unit to bytecode; no native backend). `a=6, b=7`. Returns `(status, value)`.
pub fn jit_exec(m: &temen_ir::Module) -> (i32, i64) {
    let service = match temen_text::parse_module(JIT_SERVICE) {
        Ok(s) => temen_encode::encode_module(&s),
        Err(_) => return (STATUS_BAD_RESULT, 0),
    };
    let Ok(eng) = temen_runtime::compile_bytecode(m) else {
        return (STATUS_UNSUPPORTED, 0);
    };
    let cfg = temen_runtime::RunConfig {
        initial_grants: vec![
            temen_runtime::InitialGrant {
                name: "jit".to_string(),
                kind: temen_runtime::GrantKind::Jit(temen_runtime::JitGrantConfig::new(4)),
            },
            temen_runtime::InitialGrant {
                name: "code".to_string(),
                kind: temen_runtime::GrantKind::JitCode {
                    jit_name: "jit".to_string(),
                    blob: service,
                    symtab: None,
                },
            },
        ],
        ..run_config(50_000_000)
    };
    let jit = i64::from(temen_ir::handles::pack(0, 1));
    let code = i64::from(temen_ir::handles::pack(1, 1));
    let out = temen_runtime::run(eng, 0, &[jit, code, 6, 7], cfg);
    runtime_eval_i64(m, &out)
}

/// A separately-compiled unit with a **named import** `"clock"`, resolved by `compile_linked`'s
/// symbol table to a host capability — a plugin reaching a host service by name. `clock.now` first
/// reads `0`, so the unit returns `0 + 777 = 777` once linked. (Declares `memory 16` to satisfy the
/// memory-match precondition against the parent window.)
const DL_UNIT: &str = r#"memory 16
func (i32) -> (i64) {
block 0 (v0: i32) {
  v1 = call.sym "clock" () -> (i64) v0 ()
  v2 = i64.const 777
  v3 = i64.add v1 v2
  return v3
  }
}
"#;

/// Run `m`'s function 0 with a `Jit` cap, a `Clock` cap, and a host-`compile_linked` [`DL_UNIT`]:
/// **dynamic linking** — the unit's named import `"clock"` is bound (via the symbol table) to the
/// `Clock` capability `(type_id 2, op 0)` before verify, lowering `call.sym "clock"` to a real
/// `call.cap 2 0`. The guest receives `(jit, code, clock)`, installs the unit and `call.dyn`s it
/// passing the clock handle → `777`. With `link == false` the symbol table is empty, so the import is
/// unresolved and `compile_linked` fails closed (`STATUS_TRAP`). Returns `(status, value)`.
pub fn dynlink_exec(m: &temen_ir::Module, link: bool) -> (i32, i64) {
    let unit = match temen_text::parse_module(DL_UNIT) {
        Ok(u) => temen_encode::encode_module(&u),
        Err(_) => return (STATUS_BAD_RESULT, 0),
    };
    let Ok(eng) = temen_runtime::compile_bytecode(m) else {
        return (STATUS_UNSUPPORTED, 0);
    };
    // Bind "clock" → the Clock cap (iface 2, op 0) iff linking; otherwise an empty table (fail-closed).
    let mut table = temen_ir::SymbolTable::default();
    if link {
        let clock = temen_ir::ResolvedCap { type_id: 2, op: 0 };
        table
            .funcs
            .insert("clock".into(), temen_ir::Resolved::Cap(clock));
    }
    let symtab = temen_encode::encode_symbol_table(&table);
    let pb = temen_runtime::StdPowerbox::new(Vec::new());
    pb.set_stepping_clock_ns(0, 1);
    let mut cfg = temen_runtime::RunConfig {
        caps: std::sync::Arc::clone(&pb) as std::sync::Arc<dyn temen_runtime::CapHandler>,
        initial_grants: vec![
            temen_runtime::InitialGrant {
                name: "jit".to_string(),
                kind: temen_runtime::GrantKind::Jit(temen_runtime::JitGrantConfig::new(4)),
            },
            temen_runtime::InitialGrant {
                name: "clock".to_string(),
                kind: temen_runtime::GrantKind::Host {
                    type_id: temen_ir::cap_id::CLOCK,
                    inner_handle: temen_runtime::STD_HANDLE_CLOCK,
                },
            },
            temen_runtime::InitialGrant {
                name: "code".to_string(),
                kind: temen_runtime::GrantKind::JitCode {
                    jit_name: "jit".to_string(),
                    blob: unit,
                    symtab: Some(symtab),
                },
            },
        ],
        ..run_config(50_000_000)
    };
    pb.attach_domain_control(&mut cfg);
    let jit = i64::from(temen_ir::handles::pack(0, 1));
    let clock = i64::from(temen_ir::handles::pack(1, 1));
    let code = i64::from(temen_ir::handles::pack(2, 1));
    let out = temen_runtime::run(eng, 0, &[jit, code, clock], cfg);
    runtime_eval_i64(m, &out)
}

/// Decode the module at `[mod_ptr, mod_len)` and run function 0 with a dynamically-**linked** unit
/// (see [`dynlink_exec`]); `link != 0` binds the unit's `"clock"` import, `0` leaves it unresolved
/// (fail-closed). Returns the guest's `i64` result; sets [`LAST_STATUS`].
#[no_mangle]
pub extern "C" fn temen_run_dynlink(mod_ptr: *const u8, mod_len: usize, link: i32) -> i64 {
    let set = |s: i32| unsafe { LAST_STATUS = s };
    // SAFETY: the host guarantees `[mod_ptr, mod_len)` is a live `temen_alloc`ation it just filled.
    let bytes = unsafe { core::slice::from_raw_parts(mod_ptr, mod_len) };
    let m = match temen_encode::decode_module(bytes) {
        Ok(m) => m,
        Err(_) => {
            set(STATUS_DECODE_ERR);
            return 0;
        }
    };
    let (status, value) = dynlink_exec(&m, link != 0);
    set(status);
    value
}

/// Decode the module at `[mod_ptr, mod_len)` and run function 0 under the **guest-JIT** powerbox (see
/// [`jit_exec`]). Returns the guest's `i64` result; sets [`LAST_STATUS`].
#[no_mangle]
pub extern "C" fn temen_run_jit(mod_ptr: *const u8, mod_len: usize) -> i64 {
    let set = |s: i32| unsafe { LAST_STATUS = s };
    // SAFETY: the host guarantees `[mod_ptr, mod_len)` is a live `temen_alloc`ation it just filled.
    let bytes = unsafe { core::slice::from_raw_parts(mod_ptr, mod_len) };
    let m = match temen_encode::decode_module(bytes) {
        Ok(m) => m,
        Err(_) => {
            set(STATUS_DECODE_ERR);
            return 0;
        }
    };
    let (status, value) = jit_exec(&m);
    set(status);
    value
}

/// Run an **already-instrumented** (durability-transformed) module's function 0 over a durable
/// `window` (its low bytes carry the state word `NORMAL`/`UNWINDING`/`REWINDING` + the shadow region),
/// with a `Clock` cap seeded to `clock_v`. Single-vCPU / single-fiber freeze/thaw is *driven by the
/// transform's emitted IR* (DURABILITY.md §2) — the engine just runs it. Returns `(status, value,
/// final-window snapshot, clock_after)`. Shared by [`temen_run_durable`] and `gencorpus`.
pub fn durable_run(
    inst: &temen_ir::Module,
    window: &[u8],
    clock_v: i64,
) -> (i32, i64, Vec<u8>, i64) {
    let Ok(eng) = temen_runtime::compile_bytecode(inst) else {
        return (STATUS_UNSUPPORTED, 0, Vec::new(), clock_v);
    };
    let pb = temen_runtime::StdPowerbox::new(Vec::new());
    pb.set_stepping_clock_ns(clock_v, 1);
    let mut cfg = temen_runtime::RunConfig {
        reserved_size_log2: Some(17),
        init_mem: (!window.is_empty()).then(|| window.to_vec()),
        caps: std::sync::Arc::clone(&pb) as std::sync::Arc<dyn temen_runtime::CapHandler>,
        initial_grants: vec![temen_runtime::InitialGrant {
            name: "clock".to_string(),
            kind: temen_runtime::GrantKind::Host {
                type_id: temen_ir::cap_id::CLOCK,
                inner_handle: temen_runtime::STD_HANDLE_CLOCK,
            },
        }],
        ..run_config(1_000_000)
    };
    pb.attach_domain_control(&mut cfg);
    let clk = i64::from(temen_ir::handles::pack(0, 1));
    let out = temen_runtime::run(eng, 0, &[clk], cfg);
    let snap = capture_guest_window(out.memory.as_deref(), window.len());
    let (status, value) = runtime_eval_i64(inst, &out);
    (status, value, snap, pb.current_clock_ns())
}

/// Decode the **instrumented** module at `[mod_ptr, mod_len)`, run function 0 over the durable window
/// at `[init_ptr, init_len)` (the state word lives in those bytes) with the clock seeded to `clock`
/// (see [`durable_run`]). The final window image is captured to the snapshot slot
/// (`temen_snapshot_ptr`/`temen_snapshot_len`). Returns the guest's `i64` result; sets [`LAST_STATUS`].
#[no_mangle]
pub extern "C" fn temen_run_durable(
    mod_ptr: *const u8,
    mod_len: usize,
    init_ptr: *const u8,
    init_len: usize,
    clock: i64,
) -> i64 {
    let set = |s: i32| unsafe { LAST_STATUS = s };
    // SAFETY: the host guarantees both ranges are live `temen_alloc`ations it just filled.
    let bytes = unsafe { core::slice::from_raw_parts(mod_ptr, mod_len) };
    let window = unsafe { core::slice::from_raw_parts(init_ptr, init_len) };
    let m = match temen_encode::decode_module(bytes) {
        Ok(m) => m,
        Err(_) => {
            set(STATUS_DECODE_ERR);
            return 0;
        }
    };
    let (status, value, snap, _clk) = durable_run(&m, window, clock);
    set(status);
    // SAFETY: single-threaded wasm; read back only via the snapshot accessors.
    unsafe { stash(&mut *core::ptr::addr_of_mut!(SNAP), snap) };
    value
}

/// The §12 durable-snapshot artifact slot (#816 Slice C) — cdylib-managed bytes read via
/// [`temen_durable_art_ptr`]/[`temen_durable_art_len`], valid until the next [`temen_durable_freeze`].
static mut DURABLE_ART: (*mut u8, usize) = (core::ptr::null_mut(), 0);

/// #816 Slice C — the browser **"persist a grown durable guest across a reload"** consumer, freeze
/// half. Decode the **raw** guest module at `[mod_ptr, mod_len)`, instrument it for freeze/thaw
/// ([`temen_durable::transform_module_assume_confined`] — deterministic, so the thaw side reproduces
/// the same digest), and run func 0 over a fresh durable window at the grown reservation
/// `reserved_log2`, granting a durable `AddressSpace` + `Clock` (clock seeded to `clock`). The guest
/// arms its own freeze (stores `UNWINDING` into the state word at a suspend point, the `multipoint.rs`
/// device), so the run **unwinds**; the captured grown window image + per-page protections + handle
/// table are serialized through the §12 codec ([`temen_snapshot::freeze_with_prots`]) into the
/// artifact slot (`temen_durable_art_ptr`/`_len`) for the caller to persist (e.g. to IndexedDB).
/// Returns and sets [`LAST_STATUS`]: `STATUS_OK` on a clean freeze, `STATUS_VERIFY_ERR` if the
/// instrumented IR fails to verify, `STATUS_TRAP` if the guest trapped, `STATUS_BAD_RESULT` if it ran
/// to completion instead of freezing, `STATUS_UNSUPPORTED` if the transform or the codec refused
/// (e.g. a non-durable handle or a §13 backed alias). FFI of the native oracle
/// `crates/temen/tests/durable_grown_snapshot_resume.rs`.
#[no_mangle]
pub extern "C" fn temen_durable_freeze(
    mod_ptr: *const u8,
    mod_len: usize,
    clock: i64,
    reserved_log2: i32,
) -> i32 {
    let set = |s: i32| unsafe { LAST_STATUS = s };
    // SAFETY: the host guarantees the range is a live `temen_alloc`ation it just filled.
    let bytes = unsafe { core::slice::from_raw_parts(mod_ptr, mod_len) };
    let raw = match temen_encode::decode_module(bytes) {
        Ok(m) => m,
        Err(_) => {
            set(STATUS_DECODE_ERR);
            return STATUS_DECODE_ERR;
        }
    };
    let m = match temen_durable::transform_module_assume_confined(&raw) {
        Ok(m) => m,
        Err(_) => {
            set(STATUS_UNSUPPORTED);
            return STATUS_UNSUPPORTED;
        }
    };
    if temen_verify::verify_module(&m).is_err() {
        set(STATUS_VERIFY_ERR);
        return STATUS_VERIFY_ERR;
    }
    let size_log2 = match m.memory.as_ref() {
        Some(mc) if mc.shadow.is_some() => mc.size_log2,
        _ => {
            set(STATUS_UNSUPPORTED);
            return STATUS_UNSUPPORTED;
        }
    };
    if reserved_log2 < i32::from(size_log2) || reserved_log2 > 32 {
        set(STATUS_UNSUPPORTED);
        return STATUS_UNSUPPORTED;
    }
    let Ok(eng) = temen_runtime::compile_bytecode(&m) else {
        set(STATUS_UNSUPPORTED);
        return STATUS_UNSUPPORTED;
    };
    struct FreezeOnClock {
        inner: std::sync::Arc<temen_runtime::StdPowerbox>,
        ctl: std::sync::Mutex<Option<temen_kernel::DomainControl>>,
        freeze: core::sync::atomic::AtomicBool,
    }
    impl temen_runtime::CapHandler for FreezeOnClock {
        fn call(
            &self,
            domain: temen_kernel::DomainId,
            ctx: temen_kernel::ContextId,
            handle: i32,
            type_id: u32,
            op: u32,
            args: &[i64],
            mem: Option<&dyn temen_kernel::GuestMem>,
        ) -> temen_kernel::CapOutcome {
            if type_id == temen_ir::cap_id::CLOCK
                && self
                    .freeze
                    .swap(false, core::sync::atomic::Ordering::AcqRel)
            {
                if let Some(ref ctl) = *self.ctl.lock().unwrap_or_else(|e| e.into_inner()) {
                    ctl.trigger_freeze();
                }
            }
            self.inner.call(domain, ctx, handle, type_id, op, args, mem)
        }
        fn call_ex(
            &self,
            domain: temen_kernel::DomainId,
            ctx: temen_kernel::ContextId,
            handle: i32,
            type_id: u32,
            op: u32,
            args: &[i64],
            mem: Option<&dyn temen_kernel::GuestMem>,
        ) -> temen_runtime::CapResult {
            if type_id == temen_ir::cap_id::CLOCK
                && self
                    .freeze
                    .swap(false, core::sync::atomic::Ordering::AcqRel)
            {
                if let Some(ref ctl) = *self.ctl.lock().unwrap_or_else(|e| e.into_inner()) {
                    ctl.trigger_freeze();
                }
            }
            self.inner
                .call_ex(domain, ctx, handle, type_id, op, args, mem)
        }
    }
    let inner = temen_runtime::StdPowerbox::new(Vec::new());
    inner.set_fixed_clock_ns(clock.max(0));
    let pb = std::sync::Arc::new(FreezeOnClock {
        inner,
        ctl: std::sync::Mutex::new(None),
        freeze: core::sync::atomic::AtomicBool::new(true),
    });
    let pb_cb = std::sync::Arc::clone(&pb);
    // Slot 0 = Clock (re-supplied by the thaw host), slot 1 = AddressSpace (restored at its pinned
    // slot from the durable snapshot artifact). Pass `(space_h, clk_h)` matching the guest entry.
    let clk_h = temen_ir::handles::pack(0, 1);
    let space_h = temen_ir::handles::pack(1, 1);
    let mut cfg = run_config(50_000_000);
    cfg.caps = pb;
    cfg.on_domain_created = Some(std::sync::Arc::new(move |_id, ctl| {
        *pb_cb.ctl.lock().unwrap_or_else(|e| e.into_inner()) = Some(ctl);
    }));
    cfg.reserved_size_log2 = Some(reserved_log2 as u8);
    cfg.module_digest = Some(temen_runtime::module_digest(&m));
    cfg.initial_grants = vec![
        temen_runtime::InitialGrant {
            name: "clock".to_string(),
            kind: temen_runtime::GrantKind::Host {
                type_id: temen_ir::cap_id::CLOCK,
                inner_handle: temen_runtime::STD_HANDLE_CLOCK,
            },
        },
        temen_runtime::InitialGrant {
            name: String::new(),
            kind: temen_runtime::GrantKind::AddressSpace {
                base: 0,
                size: u64::MAX,
            },
        },
    ];
    let out = temen_runtime::run(eng, 0, &[i64::from(space_h), i64::from(clk_h)], cfg);
    if !matches!(out.exit, temen_kernel::ContextExit::Returned(_)) {
        set(STATUS_TRAP);
        return STATUS_TRAP;
    }
    match out.snapshot {
        Some(art) => {
            // SAFETY: single-threaded wasm; read back only via the artifact accessors.
            unsafe { stash(&mut *core::ptr::addr_of_mut!(DURABLE_ART), art) };
            set(STATUS_OK);
            STATUS_OK
        }
        None => {
            // Ran to completion (or otherwise didn't unwind) — nothing to persist.
            set(STATUS_BAD_RESULT);
            STATUS_BAD_RESULT
        }
    }
}

#[no_mangle]
pub extern "C" fn temen_durable_art_ptr() -> *const u8 {
    // SAFETY: single-threaded wasm; the slot is only mutated by `temen_durable_freeze`.
    unsafe { DURABLE_ART.0 }
}

#[no_mangle]
pub extern "C" fn temen_durable_art_len() -> usize {
    // SAFETY: single-threaded wasm; the slot is only mutated by `temen_durable_freeze`.
    unsafe { DURABLE_ART.1 }
}

/// #816 Slice C — the reload consumer's thaw half. Decode the durability-instrumented module, restore
/// the §12 snapshot artifact at `[art_ptr, art_len)` (e.g. loaded back from IndexedDB) on a **fresh**
/// `temen-runtime` via [`temen_runtime::thaw_with_args`] — rebuilding the grown window image, its
/// per-page protection map, and the durable handle table — then resume func 0 to completion. `clock`
/// seeds the resumed host (a correct thaw REPLAYS the captured call result, so `clock` only affects
/// *new* clock reads past the resume point). Returns the guest's `i64` result and sets [`LAST_STATUS`]
/// (`STATUS_OK`, `STATUS_TRAP`, `STATUS_BAD_RESULT`, or `STATUS_UNSUPPORTED` / `STATUS_DECODE_ERR`).
#[no_mangle]
pub extern "C" fn temen_durable_thaw_resume(
    mod_ptr: *const u8,
    mod_len: usize,
    art_ptr: *const u8,
    art_len: usize,
    clock: i64,
) -> i64 {
    let set = |s: i32| unsafe { LAST_STATUS = s };
    // SAFETY: the host guarantees both ranges are live `temen_alloc`ations it just filled.
    let bytes = unsafe { core::slice::from_raw_parts(mod_ptr, mod_len) };
    let art = unsafe { core::slice::from_raw_parts(art_ptr, art_len) };
    let raw = match temen_encode::decode_module(bytes) {
        Ok(m) => m,
        Err(_) => {
            set(STATUS_DECODE_ERR);
            return 0;
        }
    };
    // The snapshot artifact binds the instrumented module's digest, so the thaw must instrument the same
    // raw module the same way (`transform_module_assume_confined` is deterministic — matching digest).
    let m = match temen_durable::transform_module_assume_confined(&raw) {
        Ok(m) => m,
        Err(_) => {
            set(STATUS_UNSUPPORTED);
            return 0;
        }
    };
    let Ok(eng) = temen_runtime::compile_bytecode(&m) else {
        set(STATUS_UNSUPPORTED);
        return 0;
    };
    let pb = temen_runtime::StdPowerbox::new(Vec::new());
    pb.set_fixed_clock_ns(clock.max(0));
    let clk_h = temen_ir::handles::pack(0, 1);
    let space_h = temen_ir::handles::pack(1, 1);
    let mut cfg = run_config(50_000_000);
    cfg.caps = pb;
    cfg.initial_grants = vec![temen_runtime::InitialGrant {
        name: "clock".to_string(),
        kind: temen_runtime::GrantKind::Host {
            type_id: temen_ir::cap_id::CLOCK,
            inner_handle: temen_runtime::STD_HANDLE_CLOCK,
        },
    }];
    match temen_runtime::thaw_with_args(
        eng,
        temen_runtime::module_digest(&m),
        0,
        &[i64::from(space_h), i64::from(clk_h)],
        art,
        cfg,
    ) {
        Ok(out) => match out.exit {
            temen_kernel::ContextExit::Returned(vals) => match vals.first() {
                Some(&x) => {
                    set(STATUS_OK);
                    x
                }
                None => {
                    set(STATUS_BAD_RESULT);
                    0
                }
            },
            _ => {
                set(STATUS_TRAP);
                0
            }
        },
        Err(_) => {
            set(STATUS_UNSUPPORTED);
            0
        }
    }
}

/// Run `m`'s function 0 with a host-granted **`SharedRegion`** (iface 4, 64 KiB) as its sole cap —
/// the §13 host-backed memory object a guest `map`s into its window (op 0), aliasing the same backing
/// at multiple offsets (the magic-ring-buffer primitive); op 2 `len`, op 3 `page_size`. Returns
/// `(status, i64-widened value)`. Shared by [`temen_run_region`] and `gencorpus`.
pub fn region_exec(m: &temen_ir::Module) -> (i32, i64) {
    let Ok(eng) = temen_runtime::compile_bytecode(m) else {
        return (STATUS_UNSUPPORTED, 0);
    };
    let Ok(region) = temen_runtime::RuntimeSharedRegion::from_bytes(
        &vec![0u8; 1 << 16],
        1,
        temen_kernel::MemSpaceId(1u64 << 48),
        false,
    ) else {
        return (STATUS_TRAP, 0);
    };
    let cfg = temen_runtime::RunConfig {
        initial_grants: vec![temen_runtime::InitialGrant {
            name: "region".to_string(),
            kind: temen_runtime::GrantKind::SharedRegion(region),
        }],
        ..run_config(5_000_000)
    };
    let h = i64::from(temen_ir::handles::pack(0, 1));
    let out = temen_runtime::run(eng, 0, &[h], cfg);
    runtime_eval_i64(m, &out)
}

/// Decode the module at `[mod_ptr, mod_len)` and run function 0 with a `SharedRegion` cap (see
/// [`region_exec`]). Returns the guest's `i64` result; sets [`LAST_STATUS`].
#[no_mangle]
pub extern "C" fn temen_run_region(mod_ptr: *const u8, mod_len: usize) -> i64 {
    let set = |s: i32| unsafe { LAST_STATUS = s };
    // SAFETY: the host guarantees `[mod_ptr, mod_len)` is a live `temen_alloc`ation it just filled.
    let bytes = unsafe { core::slice::from_raw_parts(mod_ptr, mod_len) };
    let m = match temen_encode::decode_module(bytes) {
        Ok(m) => m,
        Err(_) => {
            set(STATUS_DECODE_ERR);
            return 0;
        }
    };
    let (status, value) = region_exec(&m);
    set(status);
    value
}

/// Decode the module at `[mod_ptr, mod_len)` and run function 0 under a fixed 3-cap powerbox, so §7
/// reflection (`self.count`/`get`) is deterministic (see [`reflect_exec`]). Returns the guest's
/// `i64` result; sets [`LAST_STATUS`].
#[no_mangle]
pub extern "C" fn temen_run_reflect(mod_ptr: *const u8, mod_len: usize, arg: i64) -> i64 {
    let set = |s: i32| unsafe { LAST_STATUS = s };
    // SAFETY: the host guarantees `[mod_ptr, mod_len)` is a live `temen_alloc`ation it just filled.
    let bytes = unsafe { core::slice::from_raw_parts(mod_ptr, mod_len) };
    let m = match temen_encode::decode_module(bytes) {
        Ok(m) => m,
        Err(_) => {
            set(STATUS_DECODE_ERR);
            return 0;
        }
    };
    let (status, value) = reflect_exec(&m, arg);
    set(status);
    value
}

/// Decode the module at `[mod_ptr, mod_len)` and run function 0 under the **nested-child** powerbox
/// (an `Instantiator` and a `"budget"`; see [`instantiate_exec`]): function 0 may spawn detached child
/// guests and `join` them. Returns the guest's `i64` result; sets
/// [`LAST_STATUS`].
#[no_mangle]
pub extern "C" fn temen_run_nested(mod_ptr: *const u8, mod_len: usize) -> i64 {
    let set = |s: i32| unsafe { LAST_STATUS = s };
    // SAFETY: the host guarantees `[mod_ptr, mod_len)` is a live `temen_alloc`ation it just filled.
    let bytes = unsafe { core::slice::from_raw_parts(mod_ptr, mod_len) };
    let m = match temen_encode::decode_module(bytes) {
        Ok(m) => m,
        Err(_) => {
            set(STATUS_DECODE_ERR);
            return 0;
        }
    };
    let (status, value) = instantiate_exec(&m);
    set(status);
    value
}

/// Self-contained powerbox probe (no host buffers, so usable via `wasmtime --invoke run_powerbox`):
/// run a greeting guest that writes 17 bytes to stdout, then an `exit(42)` guest, and return `17`
/// iff both the captured stdout length **and** the exit code are correct on this target — i.e. the
/// stream-write/capture and exit-trap paths work on wasm64. Returns `-1` on any mismatch.
#[no_mangle]
pub extern "C" fn run_powerbox() -> i64 {
    const HELLO: &str = r#"
memory 16
data 16384 "hello, powerbox!\n"
func (i32, i32, i32) -> (i32) {
block 0 (v0: i32, v1: i32, v2: i32) {
  v3 = i64.const 16384
  v4 = i64.const 17
  v5 = call.cap 0 1 (i64, i64) -> (i64) v0(v3, v4)
  v6 = i32.const 0
  return v6
  }
}
"#;
    const EXIT: &str = r#"
func (i32, i32, i32) -> (i32) {
block 0 (v0: i32, v1: i32, v2: i32) {
  v3 = i32.const 42
  call.cap 1 0 (i32) -> () v2(v3)
  v4 = i32.const 0
  return v4
  }
}
"#;
    let (Ok(hm), Ok(em)) = (
        temen_text::parse_module(HELLO),
        temen_text::parse_module(EXIT),
    ) else {
        return -1;
    };
    let h = powerbox_exec(&hm, &[]);
    let e = powerbox_exec(&em, &[]);
    if h.status == STATUS_OK
        && h.stdout == b"hello, powerbox!\n"
        && e.status == STATUS_EXIT
        && e.exit_code == 42
    {
        h.stdout.len() as i64
    } else {
        -1
    }
}

/// Self-contained capture probe (seeds its own window, so usable via `wasmtime --invoke run_capture`):
/// run an in-place "add `arg` to each i64 word" guest over a 16-word buffer above the 16 KiB NULL
/// guard whose first word is `1000`, with `arg = 7`, and return that word of the **captured final
/// image** — `1007` iff seeding, the in-place writes, and the snapshot all work on this target.
/// Returns `-1` on any mismatch.
#[no_mangle]
pub extern "C" fn run_capture() -> i64 {
    const BASE: usize = 16384;
    const ADDK: &str = r#"
memory 16
func (i64) -> (i64) {
block 0 (v0: i64) {
  v1 = i64.const 16384
  br 1(v0, v1)
}
block 1 (v2: i64, v3: i64) {
  v4 = i64.const 16512
  v5 = i64.lt_u v3 v4
  br_if v5 2(v2, v3) 3()
}
block 2 (v6: i64, v7: i64) {
  v8 = i64.load v7
  v9 = i64.add v8 v6
  i64.store v7 v9
  v10 = i64.const 8
  v11 = i64.add v7 v10
  br 1(v6, v11)
}
block 3 () {
  v12 = i64.const 16384
  v13 = i64.load v12
  return v13
  }
}
"#;
    let Ok(m) = temen_text::parse_module(ADDK) else {
        return -1;
    };
    // Seed 16 i64 words above the 16 KiB NULL guard: word 0 = 1000, the rest 0.
    let mut init = vec![0u8; BASE + 128];
    init[BASE..BASE + 8].copy_from_slice(&1000i64.to_le_bytes());
    let out = capture_exec(&m, &init, 7);
    if out.status != STATUS_OK || out.snapshot.len() != BASE + 128 {
        return -1;
    }
    // Word 0 at BASE of the captured image should be 1000 + 7 = 1007.
    i64::from_le_bytes(out.snapshot[BASE..BASE + 8].try_into().unwrap())
}

/// Self-contained SIMD probe (`wasmtime --invoke run_simd`): splat 21 into an `i64x2`, add lanewise,
/// extract lane 0 → `42`. Returns `-1` on any mismatch.
#[no_mangle]
pub extern "C" fn run_simd() -> i64 {
    const S: &str = r#"
func (i64) -> (i64) {
block 0 (v0: i64) {
  v1 = i64x2.splat v0
  v2 = i64x2.add v1 v1
  v3 = i64x2.extract_lane 0 v2
  return v3
  }
}
"#;
    let Ok(m) = temen_text::parse_module(S) else {
        return -1;
    };
    match run_exec(&m, &[21]) {
        (STATUS_OK, x) => x,
        _ => -1,
    }
}

/// Self-contained durability probe (`wasmtime --invoke run_durable`): instrument a single-fiber
/// program that reads the clock twice (each an unwind point), run it NORMAL over a fresh durable
/// window with the clock seeded to 1000 → `1000 + 1001 = 2001`. Proves the freeze/thaw transform's
/// emitted IR runs on this target. Returns `-1` on any mismatch.
#[no_mangle]
pub extern "C" fn run_durable() -> i64 {
    const SRC: &str = r#"memory 17 shadow 16448 65536
func (i32) -> (i64) {
block 0 (v0: i32) {
  v1 = call.cap 2 0 () -> (i64) v0 ()
  v2 = call.cap 2 0 () -> (i64) v0 ()
  v3 = i64.add v1 v2
  return v3
  }
}
"#;
    let Ok(m) = temen_text::parse_module(SRC) else {
        return -1;
    };
    let Ok(inst) = temen_durable::transform_module(&m) else {
        return -1;
    };
    let Some(arena) = inst.memory.and_then(|mc| mc.shadow) else {
        return -1;
    };
    let mut win = temen_durable::init_durable_window(1 << 17, arena);
    temen_durable::write_state(&mut win, arena, temen_durable::STATE_NORMAL);
    match durable_run(&inst, &win, 1000) {
        (STATUS_OK, v, _, _) => v,
        _ => -1,
    }
}

/// Self-contained dynamic-linking probe (`wasmtime --invoke run_dynlink`): a unit's named import
/// `"clock"` is resolved by `compile_linked`'s symbol table to the Clock cap; the guest installs and
/// calls it → `clock.now (0) + 777 = 777`. Returns `-1` on any mismatch.
#[no_mangle]
pub extern "C" fn run_dynlink() -> i64 {
    const G: &str = r#"memory 16
func (i32, i32, i32) -> (i64) {
block 0 (v0: i32, v1: i32, v2: i32) {
  v3 = i64.extend_i32_u v1
  v4 = call.cap 9 3 (i64) -> (i64) v0 (v3)
  v5 = i32.wrap_i64 v4
  v6 = call.dyn (i32) -> (i64) v5 (v2)
  return v6
  }
}
"#;
    let Ok(m) = temen_text::parse_module(G) else {
        return -1;
    };
    match dynlink_exec(&m, true) {
        (STATUS_OK, v) => v,
        _ => -1,
    }
}

/// Self-contained guest-JIT probe (`wasmtime --invoke run_jit`): a guest installs a host-compiled
/// unit (`a*b+100`) into its dispatch table and `call.dyn`s it with `(6, 7)` → `142`. Proves
/// guest-driven code loading (validated + interpreted, no native backend) works. `-1` on mismatch.
#[no_mangle]
pub extern "C" fn run_jit() -> i64 {
    const G: &str = r#"memory 16
func (i32, i32, i32, i32) -> (i32) {
block 0 (v0: i32, v1: i32, v2: i32, v3: i32) {
  v4 = i64.extend_i32_u v1
  v5 = call.cap 9 3 (i64) -> (i64) v0 (v4)
  v6 = i32.wrap_i64 v5
  v7 = call.dyn (i32, i32) -> (i32) v6 (v2, v3)
  return v7
  }
}
"#;
    let Ok(m) = temen_text::parse_module(G) else {
        return -1;
    };
    match jit_exec(&m) {
        (STATUS_OK, v) => v,
        _ => -1,
    }
}

/// Self-contained SharedRegion probe (`wasmtime --invoke run_region`): map a host region at two
/// window offsets, store a marker through one and load it through the other → `0x0123456789abcdef`
/// (`81985529216486895`) iff the mappings alias the same backing. Returns `-1` on any mismatch.
#[no_mangle]
pub extern "C" fn run_region() -> i64 {
    const R: &str = r#"memory 18
func (i32) -> (i64) {
block 0 (v0: i32) {
  v1 = call.cap 4 3 () -> (i64) v0 ()
  v2 = call.cap 4 2 () -> (i64) v0 ()
  v3 = i64.const 0
  v4 = i32.const 3
  v5 = i64.add v2 v2
  v6 = call.cap 4 0 (i64, i64, i64, i32) -> (i64) v0 (v2, v3, v1, v4)
  v7 = call.cap 4 0 (i64, i64, i64, i32) -> (i64) v0 (v5, v3, v1, v4)
  v8 = i64.const 81985529216486895
  i64.store v2 v8
  v9 = i64.load v5
  return v9
  }
}
"#;
    let Ok(m) = temen_text::parse_module(R) else {
        return -1;
    };
    match region_exec(&m) {
        (STATUS_OK, v) => v,
        _ => -1,
    }
}

/// Self-contained reflection probe (`wasmtime --invoke run_reflect`): under the fixed 3-cap powerbox,
/// `self.count` reports `3`. Returns `-1` on any mismatch.
#[no_mangle]
pub extern "C" fn run_reflect() -> i64 {
    const R: &str = r#"
func () -> (i32) {
block 0 () {
  v0 = self.count
  return v0
  }
}
"#;
    let Ok(m) = temen_text::parse_module(R) else {
        return -1;
    };
    match reflect_exec(&m, 0) {
        (STATUS_OK, v) => v,
        _ => -1,
    }
}

/// Self-contained tail-call probe (`wasmtime --invoke run_tailcall`): a tail-recursive factorial via
/// `return_call` (O(1) window reuse) returns `5! = 120`. Returns `-1` on any mismatch.
#[no_mangle]
pub extern "C" fn run_tailcall() -> i64 {
    const T: &str = r#"
func (i64) -> (i64) {
block 0 (v0: i64) {
  v1 = i64.const 1
  return_call 1(v0, v1)
  }
}
func (i64, i64) -> (i64) {
block 0 (v0: i64, v1: i64) {
  v2 = i64.const 1
  v3 = i64.lt_s v0 v2
  br_if v3 1(v1) 2(v0, v1)
}
block 1 (v4: i64) {
  return v4
}
block 2 (v5: i64, v6: i64) {
  v7 = i64.mul v6 v5
  v8 = i64.const -1
  v9 = i64.add v5 v8
  return_call 1(v9, v7)
  }
}
"#;
    let Ok(m) = temen_text::parse_module(T) else {
        return -1;
    };
    match run_exec(&m, &[5]) {
        (STATUS_OK, x) => x,
        _ => -1,
    }
}

/// Self-contained fiber probe (`wasmtime --invoke run_fiber`): a §12 continuation (`cont.new`/
/// `cont.resume`) runs to completion, resumed with 7 and returning `7 + 100`. Returns `107` iff
/// cooperative continuation switching works on this target, else `-1`.
#[no_mangle]
pub extern "C" fn run_fiber() -> i64 {
    const FIB: &str = r#"
func () -> (i64) {
block 0 () {
  v0 = ref.func 1
  v1 = i64.const 0
  v2 = cont.new v0 v1
  v3 = i64.const 7
  v4, v5 = cont.resume v2 v3
  return v5
  }
}
func (i64, i64) -> (i64) {
block 0 (vsp: i64, varg: i64) {
  v0 = i64.const 100
  v1 = i64.add varg v0
  return v1
  }
}
"#;
    let Ok(m) = temen_text::parse_module(FIB) else {
        return -1;
    };
    match run_exec(&m, &[]) {
        (STATUS_OK, x) => x,
        _ => -1,
    }
}

/// Self-contained scalar-float probe (`wasmtime --invoke run_float`): reinterpret the f64 bits of
/// `4.0`, take `sqrt(|·|)`, and return the result's i64 bits — `4611686018427387904` (the bits of
/// `2.0`) iff f64 reinterpret/abs/sqrt round-trip bit-exactly on this target, else `-1`.
#[no_mangle]
pub extern "C" fn run_float() -> i64 {
    const SQRT: &str = r#"
func (i64) -> (i64) {
block 0 (v0: i64) {
  v1 = f64.reinterpret_i64 v0
  v2 = f64.abs v1
  v3 = f64.sqrt v2
  v4 = i64.reinterpret_f64 v3
  return v4
  }
}
"#;
    let Ok(m) = temen_text::parse_module(SQRT) else {
        return -1;
    };
    // arg = bits(4.0) = 0x4010000000000000; sqrt(4.0) = 2.0 = bits 0x4000000000000000.
    let arg = 0x4010000000000000u64 as i64;
    match run_exec(&m, &[arg]) {
        (STATUS_OK, x) => x,
        _ => -1,
    }
}

// ===== cooperative tier-up hotness & §22 unit emitter ===========================================

/// #2474 — when a coop run's calls tier up ([`bytecode::Hotness`]): a crossing into emitted code costs
/// about 2 µs whatever the callee does (#1026), so only a call doing enough work repays it. Every
/// emit an open makes reads it ([`coop_emit_for`], [`emit_module`]). [`temen_coop_set_hotness`] sets
/// it, so the harness can exercise the emitted **mechanism** with tiny guests (`0, 0`: every
/// eligible call) apart from this **policy**, and `bench_tierup_cards.mjs` can sweep it in one
/// build.
static COOP_HOTNESS: std::sync::Mutex<temen_runtime::Hotness> = std::sync::Mutex::new(COOP_HOT);

/// The production [`COOP_HOTNESS`], calibrated with `bench_tierup_cards.mjs`, #2443's fork-join pair
/// and the loop helper (#2474).
const COOP_HOT: temen_runtime::Hotness = temen_runtime::Hotness {
    per_call: 16,
    window: 8,
};

/// [`COOP_HOTNESS`] now.
fn coop_hotness() -> temen_runtime::Hotness {
    *COOP_HOTNESS.lock().unwrap_or_else(|e| e.into_inner())
}

/// Build a `temen-runtime::JitWasmEmitter` for a `vm_jit_*`-importing guest (#835/#846): emits a
/// validated unit whole-module in Model B2 shape against `(shared, win_log2, table_log2)`.
fn runtime_unit_emitter(
    shared: bool,
    win_log2: u8,
    table_log2: u8,
) -> temen_runtime::JitWasmEmitter {
    std::sync::Arc::new(move |m0: &temen_ir::Module, ref_slots: Option<&[u32]>| {
        let mut m = m0.clone();
        if let Some(mc) = m.memory.as_mut() {
            mc.size_log2 = mc.size_log2.max(win_log2);
        }
        temen_wasm_jit::compile_module_b2_with_ref_slots(&m, shared, table_log2 as u32, ref_slots)
            .ok()
            .map(std::sync::Arc::from)
    })
}

/// #1822 — decode an emitted wasm `env.trap(code)` into `temen_kernel::Trap`.
fn emitted_kernel_trap(code: i32) -> temen_kernel::Trap {
    temen_kernel::Trap::from_code(i64::from(code)).unwrap_or(temen_kernel::Trap::Unreachable)
}

// ============================================================================================
// The **cooperative** tier-up driver (`temen_coop_*`) — backed by `temen_runtime::CoopPump`.
// ============================================================================================

// ---- #1953/#1954: declared host-completed caps, and what a run's host reads back -------------------

/// #1953/#1954: the request a [`COOP_RUN_CAP_PARK`] reports — `[id, cap
/// index, op, args…]` (see [`cap_park_words_runtime`]). Empty when no run is parked.
static mut CAP_REQUEST: Vec<i64> = Vec::new();
/// #2557: the timer the last [`COOP_RUN_IDLE`] reported, in ns, or `-1` for none.
static mut IDLE_TIMER: i64 = -1;
/// #1953/#1954: the bytes the last [`temen_coop_read`] copied out of the window.
static mut WINDOW_READ: (*mut u8, usize) = (core::ptr::null_mut(), 0);
/// The `vm_fs` files of the tier-up session's run as an fs-image blob ([`temen_coop_fs_image`]).
static mut FS_IMAGE: (*mut u8, usize) = (core::ptr::null_mut(), 0);

/// #1953/#1954: the host-completed cap names an open takes at `[ptr, len)` — UTF-8, separated by
/// `\n` (empty for none). `None` for invalid UTF-8.
fn host_cap_names(ptr: *const u8, len: usize) -> Option<Vec<String>> {
    if ptr.is_null() || len == 0 {
        return Some(Vec::new());
    }
    // SAFETY: the host guarantees the range is a live `temen_alloc`ation it just filled.
    let raw = unsafe { core::slice::from_raw_parts(ptr, len) };
    let text = core::str::from_utf8(raw).ok()?;
    Some(
        text.split('\n')
            .filter(|n| !n.is_empty())
            .map(str::to_string)
            .collect(),
    )
}

/// #1953/#1954: the words a cap park reports for completion `id` — `[id, cap index (into `caps`),
/// op, args…]` — from [`temen_runtime::DeclaredCapHub`].
fn cap_park_words_runtime(
    caps: &[String],
    hub: &temen_runtime::DeclaredCapHub,
    id: u64,
) -> Option<Vec<i64>> {
    let req = hub.get(id)?;
    let index = caps.iter().position(|n| *n == req.name).unwrap_or(0) as i64;
    let mut words = vec![id as i64, index, i64::from(req.op)];
    words.extend(&req.args);
    Some(words)
}

/// Cooperative-driver event codes (returned by [`temen_coop_run`]).
pub const COOP_RUN_DONE: i32 = 0;
pub const COOP_RUN_TIERUP: i32 = 1;
pub const COOP_RUN_TRAP: i32 = 2;
pub const COOP_RUN_JIT_INVOKE: i32 = 3;
pub const COOP_RUN_RESUME: i32 = 4;
pub const COOP_RUN_PAUSED: i32 = 5;
pub const COOP_RUN_CAP_PARK: i32 = 6;
pub const COOP_RUN_IDLE: i32 = 7;

/// Who owns the cooperative session's backing window and what ends it (`#2910`).
enum Owner {
    /// Standalone coop run owning its window backing (or memoryless when `None`).
    Own(Option<std::sync::Arc<temen_mem::Region>>),
    /// Borrowed from `WARM_SESSION` (`temen_warm_coop_prepare`).
    Warm(std::sync::Arc<temen_mem::Region>),
    /// Borrowed from `REACTOR` (`temen_onramp_frame_begin`).
    Reactor(std::sync::Arc<temen_mem::Region>),
    /// Nimony build session (`nimony.rs`).
    Nim(Option<nimony::NimSession>),
}

impl Owner {
    fn region(&self) -> Option<&std::sync::Arc<temen_mem::Region>> {
        match self {
            Owner::Own(r) => r.as_ref(),
            Owner::Warm(r) | Owner::Reactor(r) => Some(r),
            Owner::Nim(_) => None,
        }
    }

    fn is_warm(&self) -> bool {
        matches!(self, Owner::Warm(_))
    }

    fn is_reactor(&self) -> bool {
        matches!(self, Owner::Reactor(_))
    }

    fn take_nim(&mut self) -> Option<nimony::NimSession> {
        match self {
            Owner::Nim(n) => n.take(),
            _ => None,
        }
    }
}

/// The active host-serviced emitted event (`#2910`): carries its own `module` and operands so
/// `event_paged()` and cross-tier bounces never read stale fields from an earlier event.
enum Pending {
    TierUp {
        module: u32,
        func: u32,
        argv: Vec<i64>,
        mapped: u64,
        memory: Option<u32>,
    },
    Resume {
        module: u32,
        results: Vec<i64>,
        mapped: u64,
    },
    JitInvoke {
        code: i32,
        wasm: std::sync::Arc<[u8]>,
        argv: Vec<i64>,
        param_types: Vec<u8>,
        result_types: Vec<u8>,
        mapped: u64,
        memory: Option<u32>,
    },
}

impl Pending {
    fn set_mapped(&mut self, new_mapped: u64) {
        match self {
            Pending::TierUp { mapped, .. }
            | Pending::Resume { mapped, .. }
            | Pending::JitInvoke { mapped, .. } => *mapped = new_mapped,
        }
    }

    fn mapped(&self) -> u64 {
        match self {
            Pending::TierUp { mapped, .. }
            | Pending::Resume { mapped, .. }
            | Pending::JitInvoke { mapped, .. } => *mapped,
        }
    }

    fn argv(&self) -> &[i64] {
        match self {
            Pending::TierUp { argv, .. } | Pending::JitInvoke { argv, .. } => argv,
            Pending::Resume { results, .. } => results,
        }
    }

    fn memory(&self) -> Option<u32> {
        match self {
            Pending::TierUp { memory, .. } | Pending::JitInvoke { memory, .. } => *memory,
            Pending::Resume { .. } => None,
        }
    }
}

/// The live cooperative tier-up session — `temen_runtime::CoopPump` plus the host-facing
/// operand/capture state.
struct CoopTierupRun {
    run: temen_runtime::CoopPump,
    owner: Owner,
    /// Captured stdout/stderr/exit powerbox (`None` for nimony builds, which use `nim.posix`).
    pb: Option<std::sync::Arc<temen_runtime::StdPowerbox>>,
    /// Live `vm_fs` handle for [`temen_coop_fs_image`].
    vm_fs: Option<temen_fs::MemFsHandle>,
    /// #1896/#1954/#2248 — the programs this run emitted besides its own region emit, by program.
    programs: Programs,
    /// #2910: the active emitted event (TIERUP / RESUME / JIT_INVOKE), if any.
    pending: Option<Pending>,
    /// #1954: the host-completed cap names declared at open, in order.
    caps: Vec<String>,
    /// #1954: hub for declared host-completed async capability calls.
    hub: Option<std::sync::Arc<temen_runtime::DeclaredCapHub>>,
    /// #2912: whether this run's emitted modules/trampolines import shared memory.
    shared: bool,
    /// True once `finish_owner` has finalized owner state (DONE/TRAP or abandonment).
    finalized: bool,
    emitted_wasm: std::sync::Arc<[u8]>,
    sigs: Vec<(Vec<temen_ir::ValType>, Vec<temen_ir::ValType>)>,
    shim_wasm: Vec<u8>,
    jit_wasm_by_handle: Option<std::sync::Arc<[u8]>>,
    pending_bounce_trap: Option<temen_kernel::Trap>,
    jit_fault: Option<u64>,
    entry_ret_ty: Option<temen_ir::ValType>,
    value: i64,
    frame: std::sync::Arc<std::sync::Mutex<Option<Frame>>>,
    paged: bool,
    pagestate: Vec<u8>,
    pagestate_version: u64,
    pagestate_env: u32,
    pagestate_cover: u64,
    pagestate_stamp: u32,
    spill: Vec<u64>,
}

/// #2087 — what a program a run emitted is: its image's content digest and how it was emitted.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct EmitKey {
    digest: [u8; 32],
    entry: u32,
    leaf: bool,
    parks: bool,
    paged: bool,
    shared: bool,
}

const EMIT_KEY_LEN: usize = 37;

impl EmitKey {
    /// The digest, the entry (LE), then a byte of flags.
    fn bytes(&self) -> [u8; EMIT_KEY_LEN] {
        let mut b = [0; EMIT_KEY_LEN];
        b[..32].copy_from_slice(&self.digest);
        b[32..36].copy_from_slice(&self.entry.to_le_bytes());
        b[36] = self.parks as u8
            | (self.paged as u8) << 1
            | (self.shared as u8) << 2
            | (self.leaf as u8) << 3;
        b
    }
}

/// A program the run emitted: its wasm, and its key.
#[derive(Clone)]
pub(crate) struct Emitted {
    wasm: std::sync::Arc<[u8]>,
    key: EmitKey,
}

/// The programs a run emitted besides its own region emit, by program index.
pub(crate) type Programs =
    std::sync::Arc<std::sync::Mutex<std::collections::HashMap<u32, Option<Emitted>>>>;

type EmittedMap = std::collections::HashMap<EmitKey, Option<std::sync::Arc<[u8]>>>;

/// #2087 — emitted leaf images across sessions, by key.
#[derive(Default)]
struct EmittedCache {
    used: EmittedMap,
    last: EmittedMap,
}

impl EmittedCache {
    fn rotate(&mut self) {
        self.last = std::mem::take(&mut self.used);
    }

    fn get(
        &mut self,
        key: EmitKey,
        emit: impl FnOnce() -> Option<std::sync::Arc<[u8]>>,
    ) -> Option<std::sync::Arc<[u8]>> {
        if let Some(wasm) = self.used.get(&key) {
            return wasm.clone();
        }
        let wasm = self.last.remove(&key).unwrap_or_else(emit);
        self.used.insert(key, wasm.clone());
        wasm
    }
}

static EMITTED: std::sync::Mutex<Option<EmittedCache>> = std::sync::Mutex::new(None);

fn emitted() -> std::sync::MutexGuard<'static, Option<EmittedCache>> {
    EMITTED.lock().unwrap_or_else(|e| e.into_inner())
}

static EMITS: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

/// #1896/#1954 — a session's leaf emitter: emit an image whole, wasm-driven from its entry.
pub(crate) fn leaf_emitter(
    leaves: Programs,
    suspends: bool,
    shared: bool,
) -> temen_runtime::LeafEmitter {
    emitted().get_or_insert_with(Default::default).rotate();
    std::sync::Arc::new(move |o: &temen_runtime::LeafOffer| {
        if o.parks && !suspends {
            return false;
        }
        let Ok(mut leaves) = leaves.lock() else {
            return false;
        };
        let leaf = leaves.entry(o.module as u32).or_insert_with(|| {
            let key = EmitKey {
                digest: o.digest,
                entry: o.entry,
                leaf: true,
                parks: o.parks,
                paged: o.paged,
                shared,
            };
            let wasm = emitted()
                .get_or_insert_with(Default::default)
                .get(key, || emit_leaf(o, shared))?;
            Some(Emitted { wasm, key })
        });
        leaf.as_ref().is_some_and(|e| e.key.leaf)
    })
}

/// Emit `o` whole from its entry, wasm-driven, or decline it.
fn emit_leaf(o: &temen_runtime::LeafOffer, shared: bool) -> Option<std::sync::Arc<[u8]>> {
    // Both JS drivers (`coop-driver.js` and `worker.js`) call leaf entries over the i64-slot
    // transport (`BigInt` args / `BigInt(res)` results), whereas `compile_jit` emits `f{entry}`
    // with its native IR signature — decline entries with non-i64 params or non-integer results
    // so V8 never throws `TypeError`/`RangeError` across the JS↔wasm boundary.
    let entry_fn = o.image.funcs.get(o.entry as usize)?;
    if entry_fn.params.iter().any(|&t| t != temen_ir::ValType::I64)
        || entry_fn
            .results
            .iter()
            .any(|&t| !matches!(t, temen_ir::ValType::I64 | temen_ir::ValType::I32))
    {
        return None;
    }
    EMITS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let shape = match o.parks {
        true => temen_wasm_jit::Shape::Leaf { entry: o.entry },
        false => temen_wasm_jit::Shape::Batch { entry: o.entry },
    };
    let a = match o.paged {
        true => {
            let page_log2 = temen_mem::host_page_size().trailing_zeros() as u8;
            temen_wasm_jit::compile_jit_page_checked(o.image, shape, shared, page_log2)
        }
        false => temen_wasm_jit::compile_jit(o.image, shape, shared),
    }
    .ok()?;
    let temen_wasm_jit::DriveMode::WasmDriven { .. } = a.drive else {
        return None;
    };
    Some(a.wasm.into())
}

impl CoopTierupRun {
    /// #2557: whether the page owes the answer to a call it was told of.
    fn owes(&self) -> bool {
        self.hub.as_ref().is_some_and(|h| h.has_pending())
    }

    fn over(run: temen_runtime::CoopPump) -> Self {
        CoopTierupRun {
            run,
            owner: Owner::Own(None),
            pb: None,
            vm_fs: None,
            programs: Programs::default(),
            pending: None,
            caps: Vec::new(),
            hub: None,
            shared: false,
            finalized: false,
            emitted_wasm: std::sync::Arc::from([]),
            sigs: Vec::new(),
            shim_wasm: Vec::new(),
            jit_wasm_by_handle: None,
            pending_bounce_trap: None,
            jit_fault: None,
            entry_ret_ty: None,
            value: 0,
            frame: std::sync::Arc::new(std::sync::Mutex::new(None)),
            paged: false,
            pagestate: Vec::new(),
            pagestate_version: u64::MAX,
            pagestate_env: u32::MAX,
            pagestate_cover: 0,
            pagestate_stamp: 0,
            spill: Vec::new(),
        }
    }

    /// #1896 — a nimony build's session over `run`: its personality and the leaves its emitter fills.
    fn nim(run: temen_runtime::CoopPump, nim: nimony::NimSession, programs: Programs) -> Self {
        CoopTierupRun {
            owner: Owner::Nim(Some(nim)),
            programs,
            shared: true,
            ..CoopTierupRun::over(run)
        }
    }

    fn program(&self, module: u32) -> Option<Emitted> {
        self.programs.lock().ok()?.get(&module).cloned().flatten()
    }

    /// #2910: page-checked mode of the active pending event (never stale across event transitions).
    fn event_paged(&self) -> bool {
        match &self.pending {
            Some(Pending::TierUp { module, .. } | Pending::Resume { module, .. }) => {
                self.program(*module).map_or(self.paged, |p| p.key.paged)
            }
            Some(Pending::JitInvoke { .. }) => self.paged,
            None => self.program(0).map_or(self.paged, |p| p.key.paged),
        }
    }

    /// #1009 paged tier-up: refresh the page-state table iff the pending window's page map changed.
    fn sync_pagestate(&mut self) {
        let env = self.run.active_domain_id();
        let ver = self.run.mem_map_version();
        if ver != self.pagestate_version || env != self.pagestate_env {
            let info = self.run.mem_map_info().unwrap_or((1, 0, 0, Vec::new()));
            let backed = self.run.active_region().map_or(0, |r| r.len());
            let (table, cover) = temen_runtime::build_pagestate_table(&info, backed);
            self.pagestate = table;
            self.pagestate_cover = cover;
            self.pagestate_version = ver;
            self.pagestate_env = env;
            self.pagestate_stamp =
                PAGESTATE_BUILDS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        if let Some(p) = self.pending.as_mut() {
            p.set_mapped(self.pagestate_cover);
        }
    }

    /// Finalize owner-specific state once (on clean DONE/TRAP or mid-run abandonment; `#2910`).
    fn finish_owner(&mut self, trap_for_reactor: Option<&temen_kernel::Trap>) {
        if self.finalized {
            return;
        }
        self.finalized = true;
        match &self.owner {
            Owner::Warm(_) => {
                if let Some(ws) = WARM_SESSION
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .as_mut()
                {
                    let info = self.run.mem_map_info();
                    ws.note_eval(info.map_or(0, |(_, _, _, entries)| committed_end(&entries)));
                }
            }
            Owner::Reactor(_) => {
                // SAFETY: single-threaded wasm; `set_reactor` closes any live reactor frame first.
                if let Some(r) = unsafe { (*core::ptr::addr_of_mut!(REACTOR)).as_mut() } {
                    r.end_frame(trap_for_reactor);
                }
            }
            Owner::Own(_) | Owner::Nim(_) => {}
        }
    }
}

static mut COOP_RUN: Option<CoopTierupRun> = None;

/// Install `s` as the active cooperative session, closing any previous session cleanly (`#2910`).
pub(crate) fn install_coop_session(s: CoopTierupRun) {
    close_coop_session();
    // SAFETY: single-threaded wasm; exclusive access to the coop session slot.
    unsafe { *core::ptr::addr_of_mut!(COOP_RUN) = Some(s) };
}

/// End the active cooperative session, finalizing owner state if abandoned mid-run (`#2910`).
fn close_coop_session() {
    // SAFETY: single-threaded wasm; take, finalize if abandoned, and drop the session.
    let old = unsafe { (*core::ptr::addr_of_mut!(COOP_RUN)).take() };
    if let Some(mut s) = old {
        s.finish_owner(Some(&temen_kernel::Trap::Killed));
        drop(s);
    }
    unsafe { (*core::ptr::addr_of_mut!(CAP_REQUEST)).clear() };
}

static PAGESTATE_BUILDS: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(1);

/// Host policy (#1384): override the emitter's per-function size cap.
#[no_mangle]
pub extern "C" fn temen_coop_set_emit_cap(bytes: usize) {
    temen_wasm_jit::set_max_est_emitted_fn_bytes(bytes);
}

/// #2474 — set when the calls of subsequent opens' runs tier up ([`COOP_HOTNESS`]).
#[no_mangle]
pub extern "C" fn temen_coop_set_hotness(per_call: u32, window: u32) {
    *COOP_HOTNESS.lock().unwrap_or_else(|e| e.into_inner()) = temen_runtime::Hotness {
        per_call: per_call.into(),
        window,
    };
}

/// #2474 — the work the pending TIERUP's emitted call did: call before [`temen_coop_deliver`].
#[no_mangle]
pub extern "C" fn temen_coop_set_emitted_work(work: u64) {
    // SAFETY: single-threaded wasm; exclusive access to the session for this call.
    if let Some(s) = unsafe { (*core::ptr::addr_of_mut!(COOP_RUN)).as_mut() } {
        s.run.set_emitted_work(work);
    }
}

/// #2474 — restore the production [`COOP_HOTNESS`] after [`temen_coop_set_hotness`].
#[no_mangle]
pub extern "C" fn temen_coop_reset_hotness() {
    *COOP_HOTNESS.lock().unwrap_or_else(|e| e.into_inner()) = COOP_HOT;
}

/// The cooperative tier-up **emit decision** for a guest module.
struct CoopEmit {
    m: std::sync::Arc<temen_ir::Module>,
    wasm: std::sync::Arc<[u8]>,
    eligible: std::sync::Arc<[bool]>,
    paged: bool,
    all_shimmable: bool,
    table_log2: u8,
    jit_importer: bool,
    spill: bool,
}

impl CoopEmit {
    fn program_emit(&self) -> temen_runtime::ProgramEmit {
        program_emit(std::sync::Arc::clone(&self.eligible), self.paged)
    }
}

struct CachedProgram {
    digest: [u8; 32],
    len: usize,
    module: std::sync::Arc<temen_ir::Module>,
    engine: std::sync::OnceLock<Option<temen_runtime::Engine>>,
    outlined: std::sync::OnceLock<std::sync::Arc<temen_ir::Module>>,
    outlined_digest: std::sync::OnceLock<[u8; 32]>,
    outlined_engine: std::sync::OnceLock<Option<temen_runtime::Engine>>,
}

impl CachedProgram {
    fn engine(&self) -> Option<temen_runtime::Engine> {
        self.engine
            .get_or_init(|| {
                PROGRAM_COMPILES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                temen_runtime::compile_bytecode(&self.module).ok()
            })
            .clone()
    }

    fn outlined(&self) -> std::sync::Arc<temen_ir::Module> {
        std::sync::Arc::clone(self.outlined.get_or_init(|| {
            let mut m = (*self.module).clone();
            temen_wasm_jit::outline_cap_calls(&mut m);
            std::sync::Arc::new(m)
        }))
    }

    fn outlined_digest(&self) -> [u8; 32] {
        *self
            .outlined_digest
            .get_or_init(|| temen_runtime::module_digest(&self.outlined()))
    }

    fn outlined_engine(&self) -> Option<temen_runtime::Engine> {
        self.outlined_engine
            .get_or_init(|| {
                let m = self.outlined();
                PROGRAM_COMPILES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                temen_runtime::compile_bytecode(&m).ok()
            })
            .clone()
    }
}

/// #2508: 1-entry cache of the most recently opened `.temen` program (decoded IR, outlined IR,
/// bytecode `Engine`, and digests) so repeat Runs skip decode, re-encode, outline, and compile.
static LAST_PROGRAM: std::sync::Mutex<Option<std::sync::Arc<CachedProgram>>> =
    std::sync::Mutex::new(None);
static PROGRAM_DECODES: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
static PROGRAM_COMPILES: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

fn cached_program(bytes: &[u8]) -> Result<std::sync::Arc<CachedProgram>, i32> {
    let digest = temen_encode::digest256(bytes);
    let len = bytes.len();
    {
        let last = LAST_PROGRAM.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(p) = last.as_ref().filter(|p| p.digest == digest && p.len == len) {
            return Ok(std::sync::Arc::clone(p));
        }
    }
    let m = temen_encode::decode_module(bytes).map_err(|_| STATUS_DECODE_ERR)?;
    PROGRAM_DECODES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let prog = std::sync::Arc::new(CachedProgram {
        digest,
        len,
        module: std::sync::Arc::new(m),
        engine: std::sync::OnceLock::new(),
        outlined: std::sync::OnceLock::new(),
        outlined_digest: std::sync::OnceLock::new(),
        outlined_engine: std::sync::OnceLock::new(),
    });
    let mut last = LAST_PROGRAM.lock().unwrap_or_else(|e| e.into_inner());
    *last = Some(std::sync::Arc::clone(&prog));
    Ok(prog)
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct RegionKey {
    digest: [u8; 32],
    shared: bool,
    win_log2: u8,
    parks: bool,
    cap: usize,
}

type LastRegions = Option<(RegionKey, Result<std::sync::Arc<CoopEmit>, i32>)>;

static LAST_REGIONS: std::sync::Mutex<LastRegions> = std::sync::Mutex::new(None);

static REGION_EMITS: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

fn all_shimmable(m: &temen_ir::Module) -> bool {
    let scalar = |t: &temen_ir::ValType| {
        matches!(
            t,
            temen_ir::ValType::I32
                | temen_ir::ValType::I64
                | temen_ir::ValType::F32
                | temen_ir::ValType::F64
        )
    };
    let max_slots = temen_wasm_jit::XCALL_MAX_SLOTS;
    m.funcs.iter().all(|f| {
        f.params.iter().all(scalar)
            && f.results.iter().all(scalar)
            && f.params.len().max(f.results.len()) <= max_slots
    })
}

fn coop_emit_for(
    m0: &temen_ir::Module,
    shared: bool,
    win_log2: u8,
    parks: bool,
) -> Result<std::sync::Arc<CoopEmit>, i32> {
    coop_emit_with_digest(
        temen_runtime::module_digest(m0),
        m0,
        None,
        shared,
        win_log2,
        parks,
    )
}

fn coop_emit_for_cached(
    prog: &CachedProgram,
    shared: bool,
    win_log2: u8,
    parks: bool,
) -> Result<std::sync::Arc<CoopEmit>, i32> {
    coop_emit_with_digest(
        prog.digest,
        &prog.module,
        Some(prog),
        shared,
        win_log2,
        parks,
    )
}

fn coop_emit_with_digest(
    digest: [u8; 32],
    m0: &temen_ir::Module,
    cached: Option<&CachedProgram>,
    shared: bool,
    win_log2: u8,
    parks: bool,
) -> Result<std::sync::Arc<CoopEmit>, i32> {
    let key = RegionKey {
        digest,
        shared,
        win_log2,
        parks,
        cap: temen_wasm_jit::max_est_emitted_fn_bytes(),
    };
    let mut last = LAST_REGIONS.lock().unwrap_or_else(|e| e.into_inner());
    if let Some((_, e)) = last.as_ref().filter(|(k, _)| *k == key) {
        return e.clone();
    }
    *last = None;
    REGION_EMITS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let e = emit_regions(m0, cached, shared, win_log2, parks).map(std::sync::Arc::new);
    *last = Some((key, e.clone()));
    e
}

fn emit_regions(
    m0: &temen_ir::Module,
    cached: Option<&CachedProgram>,
    shared: bool,
    win_log2: u8,
    parks: bool,
) -> Result<CoopEmit, i32> {
    if onramp_check(m0).is_err() || m0.memory.is_none() {
        return Err(STATUS_UNSUPPORTED);
    }
    let m = match cached {
        Some(p) => p.outlined(),
        None => {
            let mut m = m0.clone();
            temen_wasm_jit::outline_cap_calls(&mut m);
            std::sync::Arc::new(m)
        }
    };
    let mut emit_m = (*m).clone();
    if let Some(mc) = emit_m.memory.as_mut() {
        mc.size_log2 = win_log2;
    }
    let all_shimmable = all_shimmable(&m);
    let table_log2 = tierup_table_log2(m.funcs.len());
    if table_log2 > temen_ir::MAX_TABLE_LOG2 {
        return Err(STATUS_UNSUPPORTED);
    }
    let paged = m.data.iter().any(|d| d.readonly && !d.bytes.is_empty())
        || temen_wasm_jit::module_uses_addr_space_page_ops(&m);
    let spill = false;
    let uses_instantiator = m.funcs.iter().any(|f| {
        f.blocks.iter().flat_map(|b| &b.insts).any(|i| {
            matches!(
                i,
                temen_ir::Inst::CapCall(c) if c.type_id == temen_ir::cap_id::INSTANTIATOR
            )
        })
    });
    let sync_only_ifaces = m.impl_exports.is_empty() && !uses_instantiator;
    let host = temen_wasm_jit::BounceHost {
        spill,
        parks,
        sync_only_ifaces,
    };
    let page_log2 = temen_mem::host_page_size().trailing_zeros() as u8;
    let emitted_res = if paged && all_shimmable {
        temen_wasm_jit::compile_module_tierup_b2_paged(
            &emit_m,
            shared,
            table_log2 as u32,
            page_log2,
            host,
        )
    } else if paged {
        temen_wasm_jit::compile_module_tierup_paged(&emit_m, shared, page_log2)
    } else if all_shimmable {
        temen_wasm_jit::compile_module_tierup_b2(&emit_m, shared, table_log2 as u32, host)
    } else {
        temen_wasm_jit::compile_module_tierup(&emit_m, shared)
    };
    let Ok((wasm, emit)) = emitted_res else {
        return Err(STATUS_UNSUPPORTED);
    };
    let eligible = tierup_eligible(&emit_m, &emit);
    let jit_importer = m.imports.iter().any(|im| im.name.starts_with("vm_jit_"));
    if !eligible.contains(&true) && !jit_importer {
        return Err(STATUS_UNSUPPORTED);
    }
    Ok(CoopEmit {
        m,
        wasm: wasm.into(),
        eligible: eligible.into(),
        paged,
        all_shimmable,
        table_log2,
        jit_importer,
        spill,
    })
}

fn tierup_eligible(m: &temen_ir::Module, emit: &[bool]) -> Vec<bool> {
    let all_i64 = |ts: &[temen_ir::ValType]| ts.iter().all(|t| *t == temen_ir::ValType::I64);
    m.funcs
        .iter()
        .zip(emit)
        .map(|(f, &e)| e && all_i64(&f.params) && all_i64(&f.results))
        .collect()
}

fn program_emit(eligible: std::sync::Arc<[bool]>, paged: bool) -> temen_runtime::ProgramEmit {
    temen_runtime::ProgramEmit {
        eligible,
        page_checked: paged,
        hot: coop_hotness(),
    }
}

/// #2248 — a session's emitter for the granted modules its children run.
pub(crate) fn module_emitter(
    programs: Programs,
    shared: bool,
    parks: bool,
) -> temen_runtime::ModuleEmitter {
    std::sync::Arc::new(move |o: &temen_runtime::ModuleOffer| {
        let (wasm, emit) = emit_module(o.image, shared, parks)?;
        let key = EmitKey {
            digest: o.digest,
            entry: 0,
            leaf: false,
            parks,
            paged: emit.page_checked,
            shared,
        };
        let mut programs = programs.lock().ok()?;
        programs.insert(o.module, Some(Emitted { wasm, key }));
        Some(emit)
    })
}

fn emit_module(
    m: &temen_ir::Module,
    shared: bool,
    parks: bool,
) -> Option<(std::sync::Arc<[u8]>, temen_runtime::ProgramEmit)> {
    m.memory?;
    let paged =
        m.data.iter().any(|d| d.readonly) || temen_wasm_jit::module_uses_addr_space_page_ops(m);
    let page_log2 = temen_mem::host_page_size().trailing_zeros() as u8;
    let page_log2 = paged.then_some(page_log2);
    let (wasm, emit) =
        temen_wasm_jit::compile_module_tierup_live(m, shared, page_log2, parks).ok()?;
    let eligible = tierup_eligible(m, &emit);
    eligible
        .contains(&true)
        .then(|| (wasm.into(), program_emit(eligible.into(), paged)))
}

/// `temen_coop_open`'s `leaf`: no root leaf — the run tiers up regions of its own emit only.
pub const COOP_LEAF_OFF: i32 = 0;
/// `temen_coop_open`'s `mode` (#1954): run the whole root program as one emitted leaf when it can
/// never park, so it never comes back to the interpreter.
pub const COOP_LEAF_ROOT: i32 = 1;
/// `temen_coop_open`'s `mode` (#1954): as [`COOP_LEAF_ROOT`], and also when the root can park in a
/// call its host suspends the emitted frames at (JSPI): a stream call, or a declared cap.
pub const COOP_LEAF_SUSPENDS: i32 = 2;
/// `temen_coop_open`'s `mode` flag (#1954): emit no regions. A root that does not run as a leaf runs
/// interpreted — the whole on-ramp run, pumped a slice at a time — and nothing to emit is no reason
/// to refuse. Combines with a leaf mode.
pub const COOP_NO_REGIONS: i32 = 4;

/// Open a cooperative tier-up run over the guest module `[mod_ptr, mod_len)` (stdin optional,
/// `shared` = SharedArrayBuffer memory). Returns `0`/`STATUS_OK` on success, a negative `STATUS_*`
/// on refusal (decode error, an op outside the engine subset, nothing for the emitted tier to run,
/// or a window the host allocator refused). Idempotent open: closes any prior run first.
///
/// #1312: the run window opens at `max(JIT_RUN_WIN_LOG2, declared)` but is **growable** and
/// reserved at the oracle's `DEFAULT_RESERVED_LOG2`, so a guest allocator's `vm_map` past the
/// declared window commits real memory instead of `-EINVAL`ing. Growing reallocates and can move
/// the window, so the driver must re-read [`temen_coop_win_ptr`] / [`temen_coop_tierup_win_ptr`]
/// after every bounce and publish the base to each emitted instance's `"win"` global.
///
/// #1954: `[caps_ptr, caps_len)` names the **host-completed caps** the embedder services, UTF-8
/// separated by `\n` (empty for none); a call to one parks the run ([`COOP_RUN_CAP_PARK`]) until
/// [`temen_coop_deliver_cap`] answers it. `mode` is a leaf mode ([`COOP_LEAF_OFF`],
/// [`COOP_LEAF_ROOT`], [`COOP_LEAF_SUSPENDS`]), optionally with [`COOP_NO_REGIONS`]. A leaf mode
/// offers the root program to run whole as an emitted leaf: when the emitter takes it, the TIERUP
/// of program `0` is the leaf's ([`temen_coop_program_wasm_ptr`]) and the run has no region emit;
/// when it doesn't, the run is the region run it would have been — or, with [`COOP_NO_REGIONS`],
/// the interpreted run (whose window opens at the declared size: nothing emitted masks against it).
/// A JS host may leave the trailing three out (they read as zero).
#[no_mangle]
#[allow(clippy::too_many_arguments)] // the FFI open takes each input as a (ptr, len) pair
pub extern "C" fn temen_coop_open(
    mod_ptr: *const u8,
    mod_len: usize,
    stdin_ptr: *const u8,
    stdin_len: usize,
    shared: i32,
    caps_ptr: *const u8,
    caps_len: usize,
    mode: i32,
) -> i32 {
    let set = |s: i32| unsafe { LAST_STATUS = s };
    let leaf = mode & (COOP_LEAF_ROOT | COOP_LEAF_SUSPENDS);
    let regions = mode & COOP_NO_REGIONS == 0;
    temen_coop_close();
    // SAFETY: the host guarantees `[mod_ptr, mod_len)` is a live `temen_alloc`ation it just filled.
    let bytes = unsafe { core::slice::from_raw_parts(mod_ptr, mod_len) };
    let (Ok(prog), Some(caps)) = (cached_program(bytes), host_cap_names(caps_ptr, caps_len)) else {
        set(STATUS_DECODE_ERR);
        return -STATUS_DECODE_ERR;
    };
    let m0 = &prog.module;
    // Emitted code needs a window; an interpreted run does not.
    let emits = m0.memory.is_some();
    if onramp_check(m0).is_err() || (regions && !emits) {
        set(STATUS_UNSUPPORTED);
        return -STATUS_UNSUPPORTED;
    }
    let declared = m0.memory.map_or(0, |mc| mc.size_log2);
    let win_log2 = match regions || leaf != COOP_LEAF_OFF {
        true => JIT_RUN_WIN_LOG2.max(declared),
        false => declared,
    };
    // #1312/#2668: only emitted tiers need a flat growable window (`root_window`); an interpreter-
    // only run (`COOP_NO_REGIONS` with no accepted leaf) leaves `external_region = None` so
    // `CoopPump` uses `Region::Sparse` (#1724) and commits only pages the guest actually touches.
    let mut flat_back: Option<std::sync::Arc<temen_mem::Region>> = None;
    let mut ensure_flat_back = || -> Option<std::sync::Arc<temen_mem::Region>> {
        if let Some(ref b) = flat_back {
            return Some(std::sync::Arc::clone(b));
        }
        let b = root_window(1u64 << win_log2)?;
        flat_back = Some(std::sync::Arc::clone(&b));
        Some(b)
    };
    let stdin = if stdin_ptr.is_null() || stdin_len == 0 {
        Vec::new()
    } else {
        // SAFETY: the host guarantees the stdin range is a live `temen_alloc`ation it just filled.
        unsafe { core::slice::from_raw_parts(stdin_ptr, stdin_len) }.to_vec()
    };
    let hub = temen_runtime::DeclaredCapHub::new();
    // The on-ramp powerbox and environment the plain run gives `m` — the release session's. What
    // the page staged is taken once: a declined leaf's powerbox is granted again for the run after.
    let init = onramp_env_init(&run_env());
    let staged = take_staged();
    // `None` once compile or the powerbox refused `m` (#2579), its status set.
    let rt_for = |m: &temen_ir::Module,
                  eng: Option<temen_runtime::Engine>|
     -> Option<(temen_runtime::Engine, OnrampRuntime)> {
        let Some(eng) = eng else {
            set(STATUS_UNSUPPORTED);
            return None;
        };
        match grant_onramp_caps_runtime(m, &eng, &stdin, None, Some((&caps, &hub)), &staged) {
            Ok(rt) => Some((eng, rt)),
            Err(status) => {
                set(status);
                None
            }
        }
    };
    // `CoopPump` owns its `DomainWorld`; emitted runs pass their flat `back` with the **oracle's**
    // reservation (#1312) while interpreter-only runs pass `None` (`Region::Sparse`, #2668).
    let open_run = |eng: temen_runtime::Engine,
                    mut cfg: temen_runtime::RunConfig,
                    digest: [u8; 32],
                    tierup: temen_runtime::TierUpConfig,
                    back: Option<std::sync::Arc<temen_mem::Region>>| {
        cfg.module_digest = Some(digest);
        cfg.limits.fuel = u64::MAX;
        cfg.reserved_size_log2 = Some(temen_ir::DEFAULT_RESERVED_LOG2);
        if emits {
            cfg.external_region = back;
        }
        if !init.is_empty() {
            cfg.init_mem = Some(init.clone());
        }
        #[cfg(not(all(target_arch = "wasm32", target_feature = "atomics")))]
        if tierup.leaf.is_some() || tierup.modules.is_some() {
            cfg.child_window = Some(std::sync::Arc::new(|sz| root_window(1u64 << sz)));
        }
        let entry_args = vec![0i64; m0.funcs.first().map_or(0, |f| f.params.len())];
        temen_runtime::CoopPump::new_with_tierup(eng, 0, &entry_args, cfg, tierup)
    };
    let install = |s: CoopTierupRun| {
        install_coop_session(s);
        set(STATUS_OK);
        0
    };
    // #1954: offer the root first. When the emitter takes it, the whole program runs emitted and a
    // region emit would never run — so there is none. The run is over the outlined module (#889), as
    // the region run's is: a root's inline `call.import`/`call.cap` sites become plain calls to
    // appended wrappers, which the emitted root reaches by bouncing to the interpreter — the one
    // module both tiers number functions in.
    if leaf != COOP_LEAF_OFF && emits {
        let Some(back) = ensure_flat_back() else {
            set(STATUS_UNSUPPORTED);
            return -STATUS_UNSUPPORTED;
        };
        let m = prog.outlined();
        let leaves = Programs::default();
        let tierup = temen_runtime::TierUpConfig {
            root: temen_runtime::ProgramEmit::default(),
            root_fallback: None,
            leaf: Some(leaf_emitter(
                leaves.clone(),
                leaf & COOP_LEAF_SUSPENDS != 0,
                shared != 0,
            )),
            modules: Some(module_emitter(leaves.clone(), shared != 0, false)),
        };
        let Some((eng, rt)) = rt_for(&m, prog.outlined_engine()) else {
            return -STATUS_UNSUPPORTED;
        };
        let entry_ret_ty = m.funcs.first().and_then(|f| f.results.first().copied());
        match open_run(
            eng,
            rt.cfg,
            prog.outlined_digest(),
            tierup,
            Some(back.clone()),
        ) {
            Ok(run)
                if leaves
                    .lock()
                    .is_ok_and(|l| matches!(l.get(&0), Some(Some(_)))) =>
            {
                return install(CoopTierupRun {
                    owner: Owner::Own(Some(back)),
                    pb: Some(rt.pb),
                    vm_fs: rt.vm_fs,
                    programs: leaves,
                    caps: caps.clone(),
                    hub: Some(hub.clone()),
                    shared: shared != 0,
                    entry_ret_ty,
                    frame: rt.caps.frame,
                    ..CoopTierupRun::over(run)
                });
            }
            Err(_) => {
                set(STATUS_TRAP);
                return -STATUS_TRAP;
            }
            // Not taken: the run below, over a fresh powerbox.
            Ok(_) => hub.clear_pending(),
        }
    }
    // #1954/#2668: no regions — the interpreted run, over `CoopPump`'s lazy `Region::Sparse`
    // backing (dropping any flat buffer allocated for a declined leaf attempt above).
    if !regions {
        drop(flat_back);
        let Some((eng, rt)) = rt_for(m0, prog.engine()) else {
            return -STATUS_UNSUPPORTED;
        };
        let entry_ret_ty = m0.funcs.first().and_then(|f| f.results.first().copied());
        return match open_run(
            eng,
            rt.cfg,
            prog.digest,
            temen_runtime::TierUpConfig::default(),
            None,
        ) {
            Ok(run) => install(CoopTierupRun {
                owner: Owner::Own(None),
                pb: Some(rt.pb),
                vm_fs: rt.vm_fs,
                caps: caps.clone(),
                hub: Some(hub.clone()),
                shared: shared != 0,
                entry_ret_ty,
                frame: rt.caps.frame,
                ..CoopTierupRun::over(run)
            }),
            Err(_) => {
                set(STATUS_TRAP);
                -STATUS_TRAP
            }
        };
    }
    let Some(back) = ensure_flat_back() else {
        set(STATUS_UNSUPPORTED);
        return -STATUS_UNSUPPORTED;
    };
    let e = match coop_emit_for_cached(&prog, shared != 0, win_log2, false) {
        Ok(e) => e,
        Err(status) => {
            set(status);
            return -status;
        }
    };
    let Some((eng, mut rt)) = rt_for(&e.m, prog.outlined_engine()) else {
        return -STATUS_UNSUPPORTED;
    };
    // #926 slice 2f: a B2 main module masks `call.dyn` against `1 << table_log2` (#1009 M1: the
    // guest's effective size), so the engine's dispatch table must be the same size — a natural-size
    // table would number install slots and wrap wild indices differently (#846/#880).
    if e.all_shimmable {
        rt.cfg.jit_table_log2 = rt.cfg.jit_table_log2.max(e.table_log2);
    }
    // #926 slice 2e/2f: arm the §22 unit wasm-emitter for a `vm_jit_*` importer so its runtime-compiled
    // units run emitted (the pump then surfaces a `PumpStep::JitInvoke` when a unit has emitted wasm;
    // an interpreter-only unit falls back to the inline service). Gated on `all_shimmable` like the
    // shared-table emit — a unit emits B2 (`runtime_unit_emitter`), so its `call.dyn`
    // dispatch depends on the driver table covering every interpreter-resident slot with a shim; a
    // non-shimmable guest's units run interpreted instead (fail-closed).
    if e.jit_importer && e.all_shimmable {
        rt.cfg.jit_wasm_emitter = Some(runtime_unit_emitter(shared != 0, win_log2, e.table_log2));
    }
    // #2248: the granted modules this run's children run are emitted as it meets them.
    let programs = Programs::default();
    let tierup = temen_runtime::TierUpConfig {
        root: e.program_emit(),
        root_fallback: None,
        leaf: None,
        modules: Some(module_emitter(programs.clone(), shared != 0, false)),
    };
    let entry_ret_ty = e.m.funcs.first().and_then(|f| f.results.first().copied());
    let run = match open_run(
        eng,
        rt.cfg,
        prog.outlined_digest(),
        tierup,
        Some(back.clone()),
    ) {
        Ok(r) => r,
        Err(_) => {
            set(STATUS_TRAP);
            return -STATUS_TRAP;
        }
    };
    install(CoopTierupRun {
        owner: Owner::Own(Some(back)),
        pb: Some(rt.pb),
        vm_fs: rt.vm_fs,
        programs,
        caps: caps.clone(),
        hub: Some(hub.clone()),
        shared: shared != 0,
        emitted_wasm: std::sync::Arc::clone(&e.wasm),
        sigs: e
            .m
            .funcs
            .iter()
            .map(|f| (f.params.clone(), f.results.clone()))
            .collect(),
        entry_ret_ty,
        frame: rt.caps.frame,
        // #1009 paged: the vCPUs skip the scalar decline — the per-event page-state table carries
        // the fidelity `scalar_extent` cannot, as on the pump.
        paged: e.paged,
        spill: spill_region(e.spill),
        ..CoopTierupRun::over(run)
    })
}

/// Pump the cooperative run to its next host event: `COOP_RUN_TIERUP` (read the operands via the
/// getters, run the emitted `f{func}`, then [`temen_coop_deliver`]/[`temen_coop_deliver_trap`]) or
/// `COOP_RUN_DONE`/`COOP_RUN_TRAP` (the run ended — result + stdout/stderr/framebuffer are captured
/// into the shared accessor slots). All concurrency is multiplexed inside the pump.
#[no_mangle]
pub extern "C" fn temen_coop_run() -> i32 {
    coop_pump(None)
}

/// #1954: [`temen_coop_run`] for at most about `budget` interpreted ops — [`COOP_RUN_PAUSED`] when the
/// slice is spent. Emitted code is not counted: a leaf runs until it returns or parks. The output
/// streams as the run makes it, and the stdout/stderr slots hold all of it at the end, sliced or not.
#[no_mangle]
pub extern "C" fn temen_coop_run_for(budget: u64) -> i32 {
    coop_pump(Some(budget))
}

fn coop_pump(budget: Option<u64>) -> i32 {
    // SAFETY: single-threaded wasm; exclusive access to the session for this call.
    let Some(s) = (unsafe { (*core::ptr::addr_of_mut!(COOP_RUN)).as_mut() }) else {
        unsafe { LAST_STATUS = STATUS_UNSUPPORTED };
        return COOP_RUN_TRAP;
    };
    let ev = match budget {
        Some(ops) => s.run.pump_for(ops),
        None => s.run.pump(),
    };
    let (mut run_out, ev) = match ev {
        temen_runtime::PumpStep::TierUp {
            module,
            func,
            argv,
            mapped,
            memory,
        } => {
            s.pending = Some(Pending::TierUp {
                module,
                func,
                argv: argv.into_vec(),
                mapped,
                memory,
            });
            if s.event_paged() {
                s.sync_pagestate();
            }
            return COOP_RUN_TIERUP;
        }
        temen_runtime::PumpStep::Resume { results } => {
            let module = s.run.pending_module().unwrap_or(0);
            let mapped = s.run.window_scalar_extent().unwrap_or(0);
            s.pending = Some(Pending::Resume {
                module,
                results: results.into_vec(),
                mapped,
            });
            // The rest of the call may have grown the window or mutated page prots: refresh as
            // after a bounce (`#2910`: reads this Resume event's own leaf `module`).
            if s.event_paged() {
                s.sync_pagestate();
            }
            return COOP_RUN_RESUME;
        }
        temen_runtime::PumpStep::JitInvoke {
            code,
            wasm,
            argv,
            params,
            results,
            mapped,
            memory,
        } => {
            // The unit is emittable + all-scalar (the pump gated surfacing on it), so every type
            // maps to a scalar code; the host marshals the i64 slots by these.
            let codes = |ts: &[temen_ir::ValType]| {
                ts.iter()
                    .map(|t| scalar_type_code(*t).unwrap_or(0))
                    .collect::<Vec<u8>>()
            };
            s.pending = Some(Pending::JitInvoke {
                code,
                wasm,
                argv: argv.into_vec(),
                param_types: codes(&params),
                result_types: codes(&results),
                mapped,
                memory,
            });
            // #1334/#2910: a paged run refreshes its page-state table here exactly as at a TIERUP
            // (reading `event_paged()` which is `s.paged` for `Pending::JitInvoke`).
            if s.event_paged() {
                s.sync_pagestate();
            }
            return COOP_RUN_JIT_INVOKE;
        }
        temen_runtime::PumpStep::Done(out) => {
            s.pending = None;
            let ev = match &out.exit {
                temen_kernel::ContextExit::Returned(_)
                | temen_kernel::ContextExit::Exited(_)
                | temen_kernel::ContextExit::Trapped(temen_kernel::Trap::Exit(_)) => COOP_RUN_DONE,
                temen_kernel::ContextExit::Trapped(temen_kernel::Trap::Killed)
                    if s.pb.as_ref().and_then(|pb| pb.exit_code()).is_some() =>
                {
                    COOP_RUN_DONE
                }
                temen_kernel::ContextExit::Trapped(_) => COOP_RUN_TRAP,
            };
            (out, ev)
        }
        temen_runtime::PumpStep::Paused => {
            s.pending = None;
            return COOP_RUN_PAUSED;
        }
        temen_runtime::PumpStep::CapPark { id } => {
            s.pending = None;
            let words = s
                .hub
                .as_deref()
                .and_then(|h| cap_park_words_runtime(&s.caps, h, id))
                .unwrap_or_default();
            // SAFETY: single-threaded access to the read-back slot.
            unsafe { *core::ptr::addr_of_mut!(CAP_REQUEST) = words };
            return COOP_RUN_CAP_PARK;
        }
        // #2557: the page's answer to a call it owes, or the run's next timer, wakes the run.
        temen_runtime::PumpStep::Idle { next_deadline_ns }
            if next_deadline_ns.is_some() || s.owes() =>
        {
            s.pending = None;
            let timer = next_deadline_ns.map_or(-1, |ns| i64::try_from(ns).unwrap_or(i64::MAX));
            // SAFETY: single-threaded access to the read-back slot.
            unsafe { *core::ptr::addr_of_mut!(IDLE_TIMER) = timer };
            return COOP_RUN_IDLE;
        }
        // Nothing can wake the run: fail closed rather than spin.
        temen_runtime::PumpStep::Idle { .. } => {
            s.pending = None;
            (
                temen_runtime::RunOutput {
                    exit: temen_kernel::ContextExit::Trapped(temen_kernel::Trap::ThreadFault),
                    fuel_used: 0,
                    memory: None,
                    snapshot: None,
                    trap_backtrace: Vec::new(),
                    fault_addr: None,
                    notes: Vec::new(),
                    twin_traps: Vec::new(),
                    vcpus_spawned: 0,
                    result_types: Vec::new(),
                    jit_tables: Box::new([]),
                    powerbox: Box::new(temen_runtime::PowerboxSummary::default()),
                    freeze_harvest: None,
                },
                COOP_RUN_TRAP,
            )
        }
    };
    // The files the run ended with, for an embedder's file view after it closes the session.
    let fs = s.vm_fs.as_ref().map(|h| h.image()).unwrap_or_default();
    set_last_notes(std::mem::take(&mut run_out.notes));
    // #1896: a nimony build's output is its personality's, and its memfs outlives the run for
    // `temen_nim_file` to read.
    let (stdout, stderr) = match s.owner.take_nim() {
        Some(nim) => nimony::finish(nim),
        None => match s.pb.as_ref() {
            Some(pb) => (pb.take_stdout(), pb.take_stderr()),
            None => (Vec::new(), Vec::new()),
        },
    };
    let trap_for_reactor = match &run_out.exit {
        temen_kernel::ContextExit::Trapped(t)
            if !matches!(t, temen_kernel::Trap::Exit(_))
                && !(matches!(t, temen_kernel::Trap::Killed)
                    && s.pb.as_ref().and_then(|pb| pb.exit_code()).is_some()) =>
        {
            Some(*t)
        }
        _ => None,
    };
    let mut out = PbOutcome {
        framebuffer: s.frame.lock().unwrap().take(),
        ..PbOutcome::from_runtime_ret(
            s.entry_ret_ty,
            run_out,
            stdout,
            stderr,
            s.pb.as_ref().and_then(|pb| pb.exit_code()),
        )
    };
    // A fault in emitted code left its address with the session (#2126).
    if matches!(out.trap, Some(temen_kernel::Trap::MemoryFault)) {
        out.fault_addr = out.fault_addr.or(s.jit_fault);
    }
    // #816 item 4 / #1414 S4-4 / #2910: finalize warm high-water or reactor frame outcome once.
    s.finish_owner(trap_for_reactor.as_ref());
    s.value = out.publish();
    // SAFETY: single-threaded wasm; the image is read back only via the export accessors.
    unsafe { stash(&mut *core::ptr::addr_of_mut!(FS_IMAGE), fs) };
    ev
}

/// #1954: the length, in `i64` words, of the request the last [`COOP_RUN_CAP_PARK`] reported (`0`
/// when none): `[completion id, cap index (into the names given at open), op, the guest's args…]`.
#[no_mangle]
pub extern "C" fn temen_coop_cap_len() -> usize {
    // SAFETY: single-threaded wasm.
    unsafe { (*core::ptr::addr_of!(CAP_REQUEST)).len() }
}
/// Pointer to the request words [`temen_coop_cap_len`] counts.
#[no_mangle]
pub extern "C" fn temen_coop_cap_ptr() -> *const i64 {
    // SAFETY: single-threaded wasm.
    unsafe { (*core::ptr::addr_of!(CAP_REQUEST)).as_ptr() }
}

/// #1954: answer the host-answered cap call `id` the run filed: `value` is the call's result.
/// Returns `1`, or `0` if no call is outstanding on `id` (or no session is open). Then pump again —
/// a leaf whose call parked comes back as [`COOP_RUN_RESUME`].
#[no_mangle]
pub extern "C" fn temen_coop_deliver_cap(id: u64, value: i64) -> i32 {
    // SAFETY: single-threaded access to the session statics.
    let Some(s) = (unsafe { (*core::ptr::addr_of_mut!(COOP_RUN)).as_mut() }) else {
        return 0;
    };
    let Some(hub) = s.hub.as_ref() else {
        return 0;
    };
    if !hub.provide_cap(id, value, Some(&s.run.waits())) {
        return 0;
    }
    // SAFETY: as above.
    unsafe { (*core::ptr::addr_of_mut!(CAP_REQUEST)).clear() };
    1
}

/// #2557: the time, in ns, to the run's next timer the last [`COOP_RUN_IDLE`] reported, or `-1`
/// when no wait has a deadline.
#[no_mangle]
pub extern "C" fn temen_coop_idle_timer() -> i64 {
    // SAFETY: single-threaded wasm.
    unsafe { *core::ptr::addr_of!(IDLE_TIMER) }
}

/// #2557: `ns` of the page's time has passed since the run went [`COOP_RUN_IDLE`]: the run's waits
/// that time reaches time out at the next pump ([`temen_runtime::CoopPump::pass_time`]). Nothing
/// with no session open.
#[no_mangle]
pub extern "C" fn temen_coop_pass_time(ns: u64) {
    // SAFETY: single-threaded access to the session statics.
    if let Some(s) = unsafe { (*core::ptr::addr_of_mut!(COOP_RUN)).as_mut() } {
        s.run.pass_time(ns);
    }
}

/// #1954: copy `len` bytes of the run's root window at `addr` (bounded: an out-of-window range copies
/// nothing) — e.g. the pixels a parked `present` call names. Returns the length copied (`len`, or
/// `0`); the bytes are at [`temen_coop_read_ptr`] until the next call.
#[no_mangle]
pub extern "C" fn temen_coop_read(addr: u64, len: usize) -> usize {
    // SAFETY: single-threaded access to the session statics and the read-back slot.
    let bytes = unsafe { (*core::ptr::addr_of!(COOP_RUN)).as_ref() }
        .and_then(|s| s.run.read_window(addr, len))
        .unwrap_or_default();
    let n = bytes.len();
    unsafe { stash(&mut *core::ptr::addr_of_mut!(WINDOW_READ), bytes) };
    n
}
/// Pointer to the bytes the last [`temen_coop_read`] copied.
#[no_mangle]
pub extern "C" fn temen_coop_read_ptr() -> *const u8 {
    // SAFETY: single-threaded wasm.
    unsafe { (*core::ptr::addr_of!(WINDOW_READ)).0 }
}

/// #1954: the run's `vm_fs` files as a Temen fs-image blob ([`temen_fs::encode_image`], the DAP
/// `fsImage` format): the open run's now, or, once it has ended, the files it ended with. Returns the
/// length; the bytes are at [`temen_coop_fs_ptr`] until the next call or the next run's end. Empty
/// (`0`) before any run has ended or been opened.
#[no_mangle]
pub extern "C" fn temen_coop_fs_image() -> usize {
    // SAFETY: single-threaded access to the session statics and the read-back slot.
    unsafe {
        if let Some(s) = (*core::ptr::addr_of_mut!(COOP_RUN)).as_mut() {
            stash(
                &mut *core::ptr::addr_of_mut!(FS_IMAGE),
                s.vm_fs.as_ref().map(|h| h.image()).unwrap_or_default(),
            );
        }
        (*core::ptr::addr_of!(FS_IMAGE)).1
    }
}
/// Pointer to the blob the last [`temen_coop_fs_image`] returned the length of.
#[no_mangle]
pub extern "C" fn temen_coop_fs_ptr() -> *const u8 {
    // SAFETY: single-threaded wasm.
    unsafe { (*core::ptr::addr_of!(FS_IMAGE)).0 }
}

/// #1896: the task the pending TIERUP or RESUME is for, or `-1`. A driver that suspends a leaf's
/// frames where a call parks keys them by it.
#[no_mangle]
pub extern "C" fn temen_coop_task() -> i32 {
    unsafe { (*core::ptr::addr_of!(COOP_RUN)).as_ref() }
        .and_then(|s| s.run.pending_task())
        .map_or(-1, |t| t as i32)
}

/// #1896: the program the pending TIERUP's `func` is in — one the run emitted on its own
/// ([`temen_coop_program_wasm_ptr`]: a leaf image, a nimony build's exec'd process or program `0`,
/// a root program run whole, #1954; or a granted module a child runs, #2248), else `0`, this run's
/// own region emit ([`temen_coop_wasm_ptr`]). A driver tells them apart by
/// [`temen_coop_program_wasm_len`], and a leaf by [`temen_coop_program_leaf`].
#[no_mangle]
pub extern "C" fn temen_coop_module() -> u32 {
    unsafe { (*core::ptr::addr_of!(COOP_RUN)).as_ref() }.map_or(0, |s| match &s.pending {
        Some(Pending::TierUp { module, .. } | Pending::Resume { module, .. }) => *module,
        _ => 0,
    })
}

/// #1414 5d — the memory the pending TIERUP's or JIT_INVOKE's window is in, by the id its agent
/// registered it under (`web/foreign-mem.js`): a root's own ([`root_window`]) or a detached child's
/// ([`child_window`]), where the window starts past its header ([`WindowHeader`]). `-1`: the
/// engine's memory, at [`temen_coop_tierup_win_ptr`].
#[no_mangle]
pub extern "C" fn temen_coop_tierup_mem() -> i32 {
    unsafe { (*core::ptr::addr_of!(COOP_RUN)).as_ref() }
        .and_then(|s| s.pending.as_ref()?.memory())
        .map_or(-1, |id| id as i32)
}

/// #1414 5d — whether the pending event is the run's root domain's (its root task's, or a thread's
/// of it), whose emitted code calls through the run's shared dispatch table, rather than a child's,
/// whose granted module dispatches through a table of its own.
#[no_mangle]
pub extern "C" fn temen_coop_tierup_root() -> i32 {
    unsafe { (*core::ptr::addr_of!(COOP_RUN)).as_ref() }
        .map_or(0, |s| i32::from(s.run.is_active_root()))
}

/// #1896: the emitted wasm of program `module`, a leaf image or a granted module (`null` when the
/// run emitted none for it). The bytes live as long as the session.
#[no_mangle]
pub extern "C" fn temen_coop_program_wasm_ptr(module: u32) -> *const u8 {
    unsafe { (*core::ptr::addr_of!(COOP_RUN)).as_ref() }
        .and_then(|s| s.program(module))
        .map_or(core::ptr::null(), |p| p.wasm.as_ptr())
}

/// #1896: the byte length of [`temen_coop_program_wasm_ptr`]'s wasm.
#[no_mangle]
pub extern "C" fn temen_coop_program_wasm_len(module: u32) -> usize {
    unsafe { (*core::ptr::addr_of!(COOP_RUN)).as_ref() }
        .and_then(|s| s.program(module))
        .map_or(0, |p| p.wasm.len())
}

/// #2248: whether program `module` is a leaf image (`1`), run whole from its entry and suspended
/// where a call in it parks, rather than a granted module, whose functions its children tier up
/// into as the run's own (`0`, also when the run emitted none for it).
#[no_mangle]
pub extern "C" fn temen_coop_program_leaf(module: u32) -> i32 {
    unsafe { (*core::ptr::addr_of!(COOP_RUN)).as_ref() }
        .and_then(|s| s.program(module))
        .is_some_and(|p| p.key.leaf) as i32
}

/// The key [`temen_coop_program_key`] read last.
static mut PROGRAM_KEY: [u8; EMIT_KEY_LEN] = [0; EMIT_KEY_LEN];

/// #2087: program `module`'s key ([`EmitKey`]): its length, `0` when the run emitted none for it.
/// The bytes are at [`temen_coop_program_key_ptr`] until the next call. Equal keys are equal
/// emitted wasm, so a driver keys its compiled module by it, and a later build finds that without
/// reading or hashing the image's bytes.
#[no_mangle]
pub extern "C" fn temen_coop_program_key(module: u32) -> usize {
    let key = unsafe { (*core::ptr::addr_of!(COOP_RUN)).as_ref() }
        .and_then(|s| s.program(module))
        .map(|p| p.key.bytes());
    // SAFETY: single-threaded wasm; the slot is written only here.
    unsafe { *core::ptr::addr_of_mut!(PROGRAM_KEY) = key.unwrap_or([0; EMIT_KEY_LEN]) };
    key.map_or(0, |_| EMIT_KEY_LEN)
}

/// #2087: where [`temen_coop_program_key`] put the key.
#[no_mangle]
pub extern "C" fn temen_coop_program_key_ptr() -> *const u8 {
    core::ptr::addr_of!(PROGRAM_KEY) as *const u8
}

/// #2087: how many leaf images this engine has emitted rather than reused: what a driver's tests count
/// to see a later build reuse them.
#[no_mangle]
pub extern "C" fn temen_coop_leaf_emits() -> u32 {
    EMITS.load(std::sync::atomic::Ordering::Relaxed)
}

/// #2503: how many region emits ([`coop_emit_for`]) this engine has made rather than reused: what a
/// driver's tests count to see a Run of the same program reuse its emit.
#[no_mangle]
pub extern "C" fn temen_coop_region_emits() -> u32 {
    REGION_EMITS.load(std::sync::atomic::Ordering::Relaxed)
}

#[cfg(test)]
mod emitted_cache_tests {
    use super::*;

    fn key(n: u8) -> EmitKey {
        EmitKey {
            digest: [n; 32],
            entry: 0,
            leaf: true,
            parks: false,
            paged: false,
            shared: true,
        }
    }

    /// #2087 — an image is emitted once while each session uses it or the one before did, and again
    /// once a session has gone by without it. A declined image is remembered as declined.
    #[test]
    fn an_image_is_emitted_once_while_sessions_use_it() {
        let mut c = EmittedCache::default();
        let emits = std::cell::Cell::new(0);
        let get = |c: &mut EmittedCache, k: EmitKey, made: bool| {
            c.get(k, || {
                emits.set(emits.get() + 1);
                made.then(|| std::sync::Arc::from(&b"wasm"[..]))
            })
        };
        assert!(get(&mut c, key(1), true).is_some());
        assert!(get(&mut c, key(1), true).is_some());
        assert_eq!(emits.get(), 1, "emitted once in its session");
        c.rotate();
        assert!(get(&mut c, key(1), true).is_some());
        assert_eq!(emits.get(), 1, "the next session reuses it");
        c.rotate();
        c.rotate();
        assert!(get(&mut c, key(1), true).is_some());
        assert_eq!(emits.get(), 2, "a session that did not use it dropped it");
        assert!(get(&mut c, key(2), false).is_none());
        assert!(get(&mut c, key(2), false).is_none());
        assert_eq!(emits.get(), 3, "a declined image is declined once");
        assert!(get(&mut c, key(1), true).is_some());
        assert_eq!(emits.get(), 3, "keys apart");
    }

    /// #2912: republishing executor-2 recipes in a loop is strictly one-hot and drops superseded
    /// recipes (zero leaks), while an active run holding a cloned `Arc` keeps its recipe alive
    /// until the run finishes.
    #[test]
    fn par_recipe_republish_is_one_hot_and_drops_old_recipes() {
        set_par_recipe(None);
        assert_eq!(
            PAR_RECIPE_LIVE.load(std::sync::atomic::Ordering::Relaxed),
            0
        );
        for i in 0..100u64 {
            set_par_recipe(Some(ParRecipeKind::Inst(Box::new(ParInstCfg {
                module: None,
                minter_quota: i,
            }))));
            assert_eq!(
                PAR_RECIPE_LIVE.load(std::sync::atomic::Ordering::Relaxed),
                1
            );
            assert!(par_recipe_io().is_none(), "Inst replaces any Io recipe");

            let pb = temen_runtime::StdPowerbox::new(Vec::new());
            set_par_recipe(Some(ParRecipeKind::Io(std::sync::Arc::new(ParIoCfg {
                cfg: std::sync::Mutex::new(None),
                pb,
                hub: None,
                vm_fs: None,
                out: Some(1),
                frame: Default::default(),
                caps: Vec::new(),
                fed_later: false,
            }))));
            assert_eq!(
                PAR_RECIPE_LIVE.load(std::sync::atomic::Ordering::Relaxed),
                1
            );
            let held = par_recipe_io().expect("Io recipe is active");

            set_par_recipe(Some(ParRecipeKind::Pb(ParPowerbox {
                service: vec![1, 2, 3],
                codegen: std::sync::atomic::AtomicBool::new(true),
            })));
            assert_eq!(
                PAR_RECIPE_LIVE.load(std::sync::atomic::Ordering::Relaxed),
                1
            );
            assert!(par_recipe_io().is_none(), "Pb clears Io");
            assert_eq!(held.out, Some(1), "held Io Arc survives republish");
            drop(held);

            set_par_recipe(Some(ParRecipeKind::JitRt {
                codegen: std::sync::atomic::AtomicBool::new(true),
            }));
            assert_eq!(
                PAR_RECIPE_LIVE.load(std::sync::atomic::Ordering::Relaxed),
                1
            );

            set_par_recipe(None);
            assert_eq!(
                PAR_RECIPE_LIVE.load(std::sync::atomic::Ordering::Relaxed),
                0
            );
        }
        // An in-flight run holding an Arc<ParRecipe> keeps it alive across a republish, then drops.
        set_par_recipe(Some(ParRecipeKind::JitRt {
            codegen: std::sync::atomic::AtomicBool::new(false),
        }));
        let active = PAR_RECIPE
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
            .expect("active");
        set_par_recipe(Some(ParRecipeKind::Inst(Box::new(ParInstCfg {
            module: None,
            minter_quota: 0,
        }))));
        assert_eq!(
            PAR_RECIPE_LIVE.load(std::sync::atomic::Ordering::Relaxed),
            2
        );
        drop(active);
        assert_eq!(
            PAR_RECIPE_LIVE.load(std::sync::atomic::Ordering::Relaxed),
            1
        );
        set_par_recipe(None);
        assert_eq!(
            PAR_RECIPE_LIVE.load(std::sync::atomic::Ordering::Relaxed),
            0
        );
    }

    /// #2912: two runs' `runtime_unit_emitter` closures capture their own `(shared, win_log2,
    /// table_log2)` with zero shared global atomics, so units emit with each run's own table size.
    #[test]
    fn runtime_unit_emitters_carry_per_run_table_log2() {
        let unit_src = r#"memory 16
func (i32, i64) -> (i64) {
block 0 (vf: i32, vx: i64) {
  vr = call.dyn (i64) -> (i64) vf (vx)
  return vr
  }
}
"#;
        let unit = temen_text::parse_module(unit_src).expect("parse unit");
        temen_verify::verify_module(&unit).expect("verify unit");
        let emit_10 = runtime_unit_emitter(false, 16, 10);
        let emit_12 = runtime_unit_emitter(false, 16, 12);
        let wasm_10 = emit_10(&unit, None).expect("emit table_log2=10");
        let wasm_12 = emit_12(&unit, None).expect("emit table_log2=12");
        assert_ne!(
            wasm_10.as_ref(),
            wasm_12.as_ref(),
            "different table_log2 must emit different table masks/imports"
        );
        // Re-emitting with emit_10 after emit_12 must stay byte-identical (no global contamination).
        let wasm_10_again = emit_10(&unit, None).expect("re-emit table_log2=10");
        assert_eq!(
            wasm_10.as_ref(),
            wasm_10_again.as_ref(),
            "earlier run's emitter must not be contaminated by a later run's table_log2"
        );
    }

    /// #2910: `event_paged()` reads the active `Pending` event's own module, so an intervening
    /// unpaged `TierUp` cannot corrupt a subsequent paged `Resume` or paged-root `JitInvoke`.
    #[test]
    fn pending_event_paged_tracks_each_event_module() {
        let src = "memory 16\nfunc () -> (i64) {\nblock 0 () {\n  vz = i64.const 0\n  return vz\n  }\n}\n";
        let m = temen_text::parse_module(src).expect("parse");
        let eng = temen_runtime::compile_bytecode(&m).expect("compile");
        let run = temen_runtime::CoopPump::new(eng, 0, &[], temen_runtime::RunConfig::default())
            .expect("pump");
        let programs: Programs = Default::default();
        {
            let mut map = programs.lock().unwrap();
            map.insert(
                0,
                Some(Emitted {
                    wasm: std::sync::Arc::from(&[][..]),
                    key: EmitKey {
                        paged: true,
                        ..key(1)
                    },
                }),
            );
            map.insert(
                1,
                Some(Emitted {
                    wasm: std::sync::Arc::from(&[][..]),
                    key: EmitKey {
                        paged: false,
                        ..key(2)
                    },
                }),
            );
        }
        let mut s = CoopTierupRun {
            programs,
            paged: true,
            ..CoopTierupRun::over(run)
        };
        assert!(s.event_paged(), "initial root module 0 is paged");
        s.pending = Some(Pending::TierUp {
            module: 1,
            func: 0,
            argv: Vec::new(),
            mapped: 0,
            memory: None,
        });
        assert!(!s.event_paged(), "unpaged child module 1 TierUp is unpaged");
        s.pending = Some(Pending::Resume {
            module: 0,
            results: Vec::new(),
            mapped: 0,
        });
        assert!(
            s.event_paged(),
            "resuming paged module 0 after unpaged module 1 TierUp must be paged"
        );
        s.pending = Some(Pending::TierUp {
            module: 1,
            func: 0,
            argv: Vec::new(),
            mapped: 0,
            memory: None,
        });
        assert!(!s.event_paged());
        s.pending = Some(Pending::JitInvoke {
            code: 0,
            wasm: std::sync::Arc::from(&[][..]),
            argv: Vec::new(),
            param_types: Vec::new(),
            result_types: Vec::new(),
            mapped: 0,
            memory: None,
        });
        assert!(
            s.event_paged(),
            "JitInvoke on paged root after unpaged module 1 TierUp must be paged"
        );
    }
}

/// The pending TIERUP's function index.
#[no_mangle]
pub extern "C" fn temen_coop_func() -> i32 {
    unsafe { (*core::ptr::addr_of!(COOP_RUN)).as_ref() }.map_or(0, |s| match &s.pending {
        Some(Pending::TierUp { func, .. }) => *func as i32,
        _ => 0,
    })
}

/// The pending TIERUP's committed extent — the value for the emitted `"mapped"` global (#717). On a
/// **paged** run (#1009) this is the pending TIERUP's page-state table coverage.
#[no_mangle]
pub extern "C" fn temen_coop_mapped() -> i64 {
    unsafe { (*core::ptr::addr_of!(COOP_RUN)).as_ref() }
        .and_then(|s| s.pending.as_ref())
        .map_or(0, |p| p.mapped() as i64)
}

/// #1009: whether this coop run's emitted module is **paged** — the driver must write the emitted
/// `"pagestate"` global to [`temen_coop_pagestate_ptr`] before each TIERUP call (the pump's
/// `"mapped"` write). `0` on an unpaged run.
#[no_mangle]
pub extern "C" fn temen_coop_paged() -> i32 {
    unsafe { (*core::ptr::addr_of!(COOP_RUN)).as_ref() }.map_or(0, |s| s.event_paged() as i32)
}

/// #1009 paged: the pending TIERUP's page-state table base (its bytes live in this module's linear
/// memory — the browser writes this pointer straight to the `"pagestate"` global; the wasmi
/// differential copies them into its own memory). Meaningful only when [`temen_coop_paged`] is set.
#[no_mangle]
pub extern "C" fn temen_coop_pagestate_ptr() -> *const u8 {
    unsafe { (*core::ptr::addr_of!(COOP_RUN)).as_ref() }
        .map_or(core::ptr::null(), |s| s.pagestate.as_ptr())
}

/// #1009 paged: byte length of the pending TIERUP's page-state table (`0` on an unpaged run).
#[no_mangle]
pub extern "C" fn temen_coop_pagestate_len() -> usize {
    unsafe { (*core::ptr::addr_of!(COOP_RUN)).as_ref() }.map_or(0, |s| s.pagestate.len())
}

/// #1414 5d: which page-state table [`temen_coop_pagestate_ptr`] holds. It changes whenever the
/// table is rebuilt, so a driver that copies the table into a window's own memory copies it again
/// only then.
#[no_mangle]
pub extern "C" fn temen_coop_pagestate_stamp() -> u32 {
    unsafe { (*core::ptr::addr_of!(COOP_RUN)).as_ref() }.map_or(0, |s| s.pagestate_stamp)
}

/// #1009: the root's dispatch-table generation, which moves with every §22 install and uninstall
/// into it. The driver rebuilds its `WebAssembly.Table` only when this moves.
#[no_mangle]
pub extern "C" fn temen_coop_table_gen() -> u32 {
    unsafe { (*core::ptr::addr_of!(COOP_RUN)).as_ref() }.map_or(0, |s| s.run.table_gen())
}

/// The pending TIERUP's marshalled i64 args (base pointer; valid until the next event).
#[no_mangle]
pub extern "C" fn temen_coop_argv_ptr() -> *const i64 {
    unsafe { (*core::ptr::addr_of!(COOP_RUN)).as_ref() }
        .and_then(|s| s.pending.as_ref())
        .map_or(core::ptr::null(), |p| p.argv().as_ptr())
}

/// Number of pending TIERUP args (see [`temen_coop_argv_ptr`]).
#[no_mangle]
pub extern "C" fn temen_coop_argv_len() -> usize {
    unsafe { (*core::ptr::addr_of!(COOP_RUN)).as_ref() }
        .and_then(|s| s.pending.as_ref())
        .map_or(0, |p| p.argv().len())
}

/// The emitted tier-up module's bytes (compile + instantiate against this module's memory).
#[no_mangle]
pub extern "C" fn temen_coop_wasm_ptr() -> *const u8 {
    unsafe { (*core::ptr::addr_of!(COOP_RUN)).as_ref() }
        .map_or(core::ptr::null(), |s| s.emitted_wasm.as_ptr())
}

#[no_mangle]
pub extern "C" fn temen_coop_wasm_len() -> usize {
    unsafe { (*core::ptr::addr_of!(COOP_RUN)).as_ref() }.map_or(0, |s| s.emitted_wasm.len())
}

/// The run window's base address in this module's linear memory (the emitted `f{i}`s' `win` arg);
/// null when the window is in a memory of its own ([`temen_coop_tierup_mem`]).
///
/// #1312: read this **fresh** every time it is needed. A `vm_map` grow reallocates the growable
/// backing, so the base can differ from one call to the next; a host that cached it would address
/// freed memory (the emitted tier gets the fresh base through the `"win"` global).
#[no_mangle]
pub extern "C" fn temen_coop_win_ptr() -> *const u8 {
    unsafe { (*core::ptr::addr_of!(COOP_RUN)).as_ref() }
        .and_then(|s| s.owner.region()?.raw_base())
        .map_or(core::ptr::null(), |p| p as *const u8)
}

/// The run window's byte length — the initial `1 << win_log2`, plus whatever the guest has
/// `vm_map`-grown since (#1312). Like the base, re-read it rather than caching it.
#[no_mangle]
pub extern "C" fn temen_coop_win_len() -> usize {
    unsafe { (*core::ptr::addr_of!(COOP_RUN)).as_ref() }
        .and_then(|s| s.owner.region())
        .map_or(0, |b| b.len() as usize)
}

/// #816 env-routed tier-up: the **pending event's** window base — the emitted `f{i}`s' `win` arg
/// for the tier-up / JIT_INVOKE currently being serviced. For a root-env task this equals
/// [`temen_coop_win_ptr`]; for a §14 child it is the base of the child's own window, so the emitted
/// accesses land exactly where the interpreter's do.
/// Read it **per event** (the JS driver's per-call `win`), never cached across events. Falls back
/// to the root window if no round-trip is pending (defensive; the driver only reads it inside one).
#[no_mangle]
pub extern "C" fn temen_coop_tierup_win_ptr() -> *const u8 {
    unsafe { (*core::ptr::addr_of!(COOP_RUN)).as_ref() }.map_or(core::ptr::null(), |s| {
        s.run
            .active_region()
            .and_then(|r| r.raw_base())
            .map_or_else(|| temen_coop_win_ptr(), |p| p as *const u8)
    })
}

/// #816: the pending event's window byte length (the span [`temen_coop_tierup_win_ptr`] addresses —
/// a child's own window for a child's event, the run window otherwise).
#[no_mangle]
pub extern "C" fn temen_coop_tierup_win_len() -> usize {
    unsafe { (*core::ptr::addr_of!(COOP_RUN)).as_ref() }.map_or(0, |s| {
        s.run
            .active_region()
            .map_or_else(|| temen_coop_win_len(), |r| r.len() as usize)
    })
}

/// The guest's top-level result once [`COOP_RUN_DONE`] is reached.
#[no_mangle]
pub extern "C" fn temen_coop_value() -> i64 {
    unsafe { (*core::ptr::addr_of!(COOP_RUN)).as_ref() }.map_or(0, |s| s.value)
}

/// Deliver the emitted `f{func}`'s i64 result slots for the pending TIERUP, resuming the paused task.
#[no_mangle]
pub extern "C" fn temen_coop_deliver(rptr: *const i64, n: usize) {
    // SAFETY: single-threaded wasm; `[rptr, n)` is a live `temen_alloc`ation the host just filled.
    if let Some(s) = unsafe { (*core::ptr::addr_of_mut!(COOP_RUN)).as_mut() } {
        let vals = if rptr.is_null() || n == 0 {
            &[][..]
        } else {
            unsafe { core::slice::from_raw_parts(rptr, n) }
        };
        s.pending = None;
        s.run.deliver_tierup(vals);
    }
}

/// Deliver a trap from the emitted `f{func}` for the pending TIERUP. A bounce callback's staged trap
/// (see [`temen_coop_call_interp`]) is delivered in preference, so a callback's `exit` ends the run as
/// `STATUS_EXIT` exactly as the interpreted call would; otherwise `code` names it (see
/// [`emitted_kernel_trap`]).
#[no_mangle]
pub extern "C" fn temen_coop_deliver_trap(code: i32) {
    // SAFETY: single-threaded wasm; exclusive access to the session.
    if let Some(s) = unsafe { (*core::ptr::addr_of_mut!(COOP_RUN)).as_mut() } {
        let t = s
            .pending_bounce_trap
            .take()
            .unwrap_or_else(|| emitted_kernel_trap(code));
        s.pending = None;
        s.run.deliver_tierup_trap(t);
    }
}

// ---- #926 slice 2e: pending JIT_INVOKE operands (the §22 runtime-unit half of the coop pump) ----

/// The pending JIT_INVOKE unit's code handle (the JS host's instance-cache key).
#[no_mangle]
pub extern "C" fn temen_coop_jit_code() -> i32 {
    unsafe { (*core::ptr::addr_of!(COOP_RUN)).as_ref() }.map_or(0, |s| match &s.pending {
        Some(Pending::JitInvoke { code, .. }) => *code,
        _ => 0,
    })
}

/// The pending JIT_INVOKE unit's emitted wasm bytes (compile + instantiate its `f0`).
#[no_mangle]
pub extern "C" fn temen_coop_jit_wasm_ptr() -> *const u8 {
    unsafe { (*core::ptr::addr_of!(COOP_RUN)).as_ref() }.map_or(core::ptr::null(), |s| {
        match &s.pending {
            Some(Pending::JitInvoke { wasm, .. }) => wasm.as_ptr(),
            _ => core::ptr::null(),
        }
    })
}

#[no_mangle]
pub extern "C" fn temen_coop_jit_wasm_len() -> usize {
    unsafe { (*core::ptr::addr_of!(COOP_RUN)).as_ref() }.map_or(0, |s| match &s.pending {
        Some(Pending::JitInvoke { wasm, .. }) => wasm.len(),
        _ => 0,
    })
}

/// The pending JIT_INVOKE's per-arg scalar type codes (length is [`temen_coop_argv_len`], as the args).
#[no_mangle]
pub extern "C" fn temen_coop_jit_param_types_ptr() -> *const u8 {
    unsafe { (*core::ptr::addr_of!(COOP_RUN)).as_ref() }.map_or(core::ptr::null(), |s| {
        match &s.pending {
            Some(Pending::JitInvoke { param_types, .. }) => param_types.as_ptr(),
            _ => core::ptr::null(),
        }
    })
}

/// The pending JIT_INVOKE's per-result scalar type codes (marshal the emitted `f0`'s returns by these).
#[no_mangle]
pub extern "C" fn temen_coop_jit_result_types_ptr() -> *const u8 {
    unsafe { (*core::ptr::addr_of!(COOP_RUN)).as_ref() }.map_or(core::ptr::null(), |s| {
        match &s.pending {
            Some(Pending::JitInvoke { result_types, .. }) => result_types.as_ptr(),
            _ => core::ptr::null(),
        }
    })
}

#[no_mangle]
pub extern "C" fn temen_coop_jit_result_types_len() -> usize {
    unsafe { (*core::ptr::addr_of!(COOP_RUN)).as_ref() }.map_or(0, |s| match &s.pending {
        Some(Pending::JitInvoke { result_types, .. }) => result_types.len(),
        _ => 0,
    })
}

/// Deliver the emitted unit `f0`'s i64 result slots for the pending JIT_INVOKE, resuming the task.
#[no_mangle]
pub extern "C" fn temen_coop_deliver_jit(rptr: *const i64, n: usize) {
    // SAFETY: single-threaded wasm; `[rptr, n)` is a live `temen_alloc`ation the host just filled.
    if let Some(s) = unsafe { (*core::ptr::addr_of_mut!(COOP_RUN)).as_mut() } {
        let vals = if rptr.is_null() || n == 0 {
            &[][..]
        } else {
            unsafe { core::slice::from_raw_parts(rptr, n) }
        };
        s.pending = None;
        s.run.deliver_jit_invoke_vals(vals);
    }
}

/// #2126 — the faulting address of the `MemoryFault` emitted code is about to deliver (its guard
/// stores it in the env cell at [`temen_wasmjit_fault_off`]; `-1` there means none). The driver calls
/// this before [`temen_coop_deliver_trap`] / [`temen_coop_deliver_jit_trap`], so the run reports a
/// segfault's address as the interpreter does (`temen_fault_addr`). The first fault recorded wins,
/// as in the scheduler.
#[no_mangle]
pub extern "C" fn temen_coop_deliver_fault_addr(addr: i64) {
    // SAFETY: single-threaded wasm; exclusive access to the session.
    if let Some(s) = unsafe { (*core::ptr::addr_of_mut!(COOP_RUN)).as_mut() } {
        if addr >= 0 {
            if s.jit_fault.is_none() {
                s.jit_fault = Some(addr as u64);
            }
            s.run.record_fault_addr(addr as u64);
        }
    }
}

/// #1773 — read the active vCPU's `vcpu.tls` word for the pending cooperative emitted call.
#[no_mangle]
pub extern "C" fn temen_coop_tls() -> i64 {
    // SAFETY: single-threaded wasm; read-only access to the session.
    unsafe { (*core::ptr::addr_of!(COOP_RUN)).as_ref() }.map_or(0, |s| s.run.active_tls())
}

/// #1773 — write back the active vCPU's `vcpu.tls` word from the env cell (`temen_wasmjit_tls_off`).
#[no_mangle]
pub extern "C" fn temen_coop_set_tls(val: i64) {
    // SAFETY: single-threaded wasm; exclusive access to the session.
    if let Some(s) = unsafe { (*core::ptr::addr_of_mut!(COOP_RUN)).as_mut() } {
        s.run.set_active_tls(val);
    }
}

/// Deliver a trap from the emitted unit for the pending JIT_INVOKE (a bounce callback's staged trap in
/// preference, so a callback's `exit` ends the run as `STATUS_EXIT` exactly as interpreted; otherwise
/// `code` names it — see [`emitted_kernel_trap`]).
#[no_mangle]
pub extern "C" fn temen_coop_deliver_jit_trap(code: i32) {
    // SAFETY: single-threaded wasm; exclusive access to the session.
    if let Some(s) = unsafe { (*core::ptr::addr_of_mut!(COOP_RUN)).as_mut() } {
        let t = s
            .pending_bounce_trap
            .take()
            .unwrap_or_else(|| emitted_kernel_trap(code));
        s.pending = None;
        s.run.deliver_jit_invoke_trap(t);
    }
}

/// The emitted tier-up region's cross-tier `env.call_interp(target, args_ptr)`: bounce into the
/// interp-resident leaf `target` over the **tiering-up task's** window/powerbox (routed by
/// [`temen_runtime::CoopPump::bounce`]). `args_ptr` is the env scratch (i64 slots, args→results in
/// place). Returns `0` on success, `1` on a callback trap (staged for [`temen_coop_deliver_trap`]),
/// `2` when the call parked (#1896, a leaf whose host suspends): the host suspends the leaf's frames
/// and runs on, and [`COOP_RUN_RESUME`] brings the call's results.
///
/// #1627: `spill_len` is how many words the emitted frames beneath this bounce have pushed — the
/// driver reads the env cell's cursor and passes `(cursor - base) / 8` of [`temen_coop_spill_ptr`]'s
/// region — and a `gc.roots` in the bounce scans them. Ignored for a run that does not spill, whose
/// bounces keep refusing `gc.roots`.
#[no_mangle]
pub extern "C" fn temen_coop_call_interp(target: u32, args_ptr: *mut u8, spill_len: usize) -> i32 {
    let Some(s) = (unsafe { (*core::ptr::addr_of_mut!(COOP_RUN)).as_mut() }) else {
        return 1;
    };
    // The cross-tier call scratch width (the call region only — #1120 Slice 3 added a separate group-edge
    // region after it; a `call_interp` bounce marshals within the call scratch).
    let max_slots = temen_wasm_jit::XCALL_MAX_SLOTS;
    // SAFETY: the host passes the env scratch, at least `max_slots` i64s wide.
    let io = unsafe { core::slice::from_raw_parts_mut(args_ptr as *mut i64, max_slots) };
    // A length past the region is no cursor this run's code produced: refuse `gc.roots` (fail
    // closed) rather than scan a truncated view.
    let spill = (!s.spill.is_empty())
        .then(|| s.spill.get(..spill_len))
        .flatten();
    match s.run.bounce(target, io, spill) {
        Ok(None) => 2,
        Ok(Some(_)) => {
            // #1009 paged: a bounced callback may have grown the window mid-invoke — refresh the
            // page-state table (version-guarded) so the post-bounce emitted access admits the growth
            // (the paged twin of the #717 scalar fan-out).
            if s.event_paged() {
                s.sync_pagestate();
            }
            0
        }
        Err(t) => {
            s.pending_bounce_trap = Some(t);
            1
        }
    }
}

/// Pack `(in_slots, out_slots)` into `(in_slots << 16) | out_slots`, clamping/defaulting to
/// `XCALL_MAX_SLOTS` when unknown (`#2688`).
fn pack_bounce_slots(slots: Option<(u32, u32)>) -> u32 {
    let max = temen_wasm_jit::XCALL_MAX_SLOTS as u32;
    let (ins, outs) = slots.unwrap_or((max, max));
    (ins.min(max) << 16) | outs.min(max)
}

/// #2688 — parameter and result slot counts for cooperative bounce `target`, packed as
/// `(in_slots << 16) | out_slots` so `windowTier` copies only the live scratch prefix instead of
/// all `XCALL_MAX_SLOTS * 8` bytes both ways. Falls back to `XCALL_MAX_SLOTS` when unknown.
#[no_mangle]
pub extern "C" fn temen_coop_bounce_slots(target: u32) -> u32 {
    let slots = unsafe { (*core::ptr::addr_of!(COOP_RUN)).as_ref() }
        .and_then(|s| s.run.bounce_slots(target));
    pack_bounce_slots(slots)
}

/// #1627: a spilling run's spill stack, in bytes. 1 MiB is 128 Ki live words across every emitted
/// frame at once; a deeper stack traps `TRAP_SPILL_OVERFLOW` and the run declines to the interpreter
/// like any other emitted trap.
const COOP_SPILL_BYTES: usize = 1 << 20;

fn spill_region(spill: bool) -> Vec<u64> {
    if spill {
        vec![0; COOP_SPILL_BYTES / 8]
    } else {
        Vec::new()
    }
}

/// #1627: the size of this run's spill stack in bytes — `0` unless its emit spills. Before each
/// emitted entry (TIERUP or JIT_INVOKE) the driver points the env cell's cursor pair
/// ([`temen_wasmjit_spill_sp_off`]) at `[base, base + bytes)` of [`temen_coop_spill_ptr`]. Every such
/// entry is outermost: a bounce drives the interpreter and never surfaces an event.
#[no_mangle]
pub extern "C" fn temen_coop_spill_bytes() -> usize {
    unsafe { (*core::ptr::addr_of!(COOP_RUN)).as_ref() }.map_or(0, |s| s.spill.len() * 8)
}

/// #1627: the base of this run's spill stack (null unless it spills). Owned by the run; freed at
/// [`temen_coop_close`].
#[no_mangle]
pub extern "C" fn temen_coop_spill_ptr() -> *mut u64 {
    unsafe { (*core::ptr::addr_of_mut!(COOP_RUN)).as_mut() }.map_or(core::ptr::null_mut(), |s| {
        if s.spill.is_empty() {
            core::ptr::null_mut()
        } else {
            s.spill.as_mut_ptr()
        }
    })
}

/// The run window's committed scalar extent right now — the #717 value the host re-syncs to every
/// emitted instance's `"mapped"` global after a [`temen_coop_call_interp`] bounce.
#[no_mangle]
pub extern "C" fn temen_coop_mapped_now() -> i64 {
    unsafe { (*core::ptr::addr_of!(COOP_RUN)).as_ref() }
        .and_then(|s| s.run.window_scalar_extent())
        .unwrap_or(0) as i64
}

// ---- #926 slice 2f: the B2 driver-table accessors — the set the JS host rebuilds its shared
// `WebAssembly.Table` from at each event boundary. ----

/// The dispatch-table size (log2) the coop run's shared table is built with — the JS host sizes its
/// `WebAssembly.Table` to `1 << this` (the emitted `call.dyn` mask). `0` (a 1-slot table) for a
/// non-shimmable guest, which emits in local-table mode and never dispatches through the shared table.
#[no_mangle]
pub extern "C" fn temen_coop_table_log2() -> u32 {
    unsafe { (*core::ptr::addr_of!(COOP_RUN)).as_ref() }
        .map_or(0, |s| s.run.jit_table_log2() as u32)
}

/// The guest program's function count — the dispatch table's **natural prefix** (`slot i < nfuncs`
/// dispatches program function `i`; slots at or past it hold installed §22 units or trap empty).
#[no_mangle]
pub extern "C" fn temen_coop_nfuncs() -> usize {
    unsafe { (*core::ptr::addr_of!(COOP_RUN)).as_ref() }.map_or(0, |s| s.sigs.len())
}

/// Emitted-wasm length for **any** compiled unit by code handle (`0` if none — the unit is
/// interpreter-only), so the JS host can instantiate an *installed* slot's unit it hasn't itself
/// invoked. The bytes (via [`temen_coop_jit_wasm_by_handle_ptr`]) stay valid until the next call.
#[no_mangle]
pub extern "C" fn temen_coop_jit_wasm_by_handle_len(code: i32) -> usize {
    // SAFETY: single-threaded wasm; exclusive access to the session.
    let Some(s) = (unsafe { (*core::ptr::addr_of_mut!(COOP_RUN)).as_mut() }) else {
        return 0;
    };
    s.jit_wasm_by_handle = s.run.jit_code_wasm(code);
    s.jit_wasm_by_handle.as_ref().map_or(0, |w| w.len())
}

/// Pointer to the emitted wasm the last [`temen_coop_jit_wasm_by_handle_len`] /
/// [`temen_coop_jit_wasm_by_slot_len`] resolved.
#[no_mangle]
pub extern "C" fn temen_coop_jit_wasm_by_handle_ptr() -> *const u8 {
    unsafe { (*core::ptr::addr_of!(COOP_RUN)).as_ref() }.map_or(core::ptr::null(), |s| {
        s.jit_wasm_by_handle
            .as_ref()
            .map_or(core::ptr::null(), |w| w.as_ptr())
    })
}

/// #1233 — the `(domain, unit)` identity installed or `ref.func`-reserved at dispatch-table
/// `slot`, packed `domain << 32 | unit` (`-1` empty/natural): the key the host caches a slot's
/// emitted unit by, and fetches its wasm through ([`temen_coop_jit_wasm_by_slot_len`]). Unlike the
/// code handle it survives the guest's `Jit.release` of that handle — the ordinary compile →
/// install → release pattern leaves the unit installed with no live handle.
#[no_mangle]
pub extern "C" fn temen_coop_slot_unit(slot: u32) -> i64 {
    unsafe { (*core::ptr::addr_of!(COOP_RUN)).as_ref() }.map_or(-1, |s| {
        s.run
            .slot_unit(slot)
            .map_or(-1, |(d, u)| ((d as i64) << 32) | u as i64)
    })
}

/// Function index (`f{i}`) within the §22 unit occupying dispatch-table `slot` (`0` for entry or
/// empty/natural; `#2326`).
#[no_mangle]
pub extern "C" fn temen_coop_slot_func(slot: u32) -> u32 {
    unsafe { (*core::ptr::addr_of!(COOP_RUN)).as_ref() }
        .and_then(|s| s.run.slot_unit_func(slot))
        .map_or(0, |(_, _, fi)| fi)
}

/// Emitted-wasm length for the unit installed at dispatch-table `slot` (`0` if the slot is empty or
/// the unit is interpreter-only) — the table rebuild's fetch, resolved through the run's dispatch
/// table rather than the guest's (revocable) code handle, so a released-after-install unit still
/// rebuilds (#1233). Bytes via [`temen_coop_jit_wasm_by_handle_ptr`] (the shared buffer), valid
/// until the next call of either accessor.
#[no_mangle]
pub extern "C" fn temen_coop_jit_wasm_by_slot_len(slot: u32) -> usize {
    // SAFETY: single-threaded wasm; exclusive access to the session.
    let Some(s) = (unsafe { (*core::ptr::addr_of_mut!(COOP_RUN)).as_mut() }) else {
        return 0;
    };
    s.jit_wasm_by_handle = s
        .run
        .slot_unit(slot)
        .and_then(|(_, cu)| s.run.jit_unit_wasm(cu));
    s.jit_wasm_by_handle.as_ref().map_or(0, |w| w.len())
}

/// Generate the **bounce-shim module** for dispatch-table `slot` — a standalone one-function wasm
/// module (`export "t"`, [`temen_wasm_jit::emit_slot_trampoline`]) with the slot occupant's env-prepended
/// signature, whose body bounces to [`temen_coop_call_interp`] with `slot` baked in. The JS host
/// `table.set`s its instance's `"t"` into the slot, so an emitted `call.dyn` to an
/// interpreter-resident target lands on the live-state bounce. Returns the module's byte length
/// (`0` = no shim: empty slot, or a signature the transport can't carry — the open-time `all_shimmable`
/// gate makes the latter unreachable for a run whose units emit). Bytes via [`temen_coop_shim_ptr`],
/// valid until the next call.
#[no_mangle]
pub extern "C" fn temen_coop_shim_wasm(slot: u32) -> usize {
    // SAFETY: single-threaded wasm; exclusive access to the session.
    let Some(s) = (unsafe { (*core::ptr::addr_of_mut!(COOP_RUN)).as_mut() }) else {
        return 0;
    };
    let sig = if (slot as usize) < s.sigs.len() {
        Some(s.sigs[slot as usize].clone())
    } else {
        // #1339/#2326: resolve the occupant `(unit, func_idx)` through the table, never the §22
        // code handle — the guest's `release` right after `install` would otherwise leave an
        // installed interpreter-only unit with no shim, i.e. a null slot that traps `call.dyn`.
        s.run
            .slot_unit_func(slot)
            .and_then(|(_, cu, fi)| s.run.jit_unit_func_sig(cu, fi))
            .map(|(p, r)| (p.into_vec(), r.into_vec()))
    };
    let Some((params, results)) = sig else {
        s.shim_wasm.clear();
        return 0;
    };
    match temen_wasm_jit::emit_slot_trampoline(&params, &results, slot, s.shared) {
        Ok(w) => {
            s.shim_wasm = w;
            s.shim_wasm.len()
        }
        Err(_) => {
            s.shim_wasm.clear();
            0
        }
    }
}

/// Pointer to the shim module the last [`temen_coop_shim_wasm`] generated.
#[no_mangle]
pub extern "C" fn temen_coop_shim_ptr() -> *const u8 {
    unsafe { (*core::ptr::addr_of!(COOP_RUN)).as_ref() }
        .map_or(core::ptr::null(), |s| s.shim_wasm.as_ptr())
}

/// Close the open cooperative run, freeing its window. Idempotent. `CoopPump` owns everything it
/// borrows (no leaked program), so dropping the session frees it all (finalizing an abandoned
/// reactor or warm session first; `#2910`).
#[no_mangle]
pub extern "C" fn temen_coop_close() {
    close_coop_session();
}

// ===== Region::Foreign host seam (#1284, DETACHED_JIT.md §3.3) ====================================
// A detached child's window on the wasm-JIT tier is its own `WebAssembly.Memory`, which this cdylib
// cannot address (its pointers are offsets into ITS one linear memory). `temen_mem::Region::Foreign`
// reaches such a memory through a `ForeignOps` table, and here each memory's table is its own: every
// field is a function of a small accessor instance over that memory, which `web/foreign-mem.js` puts
// at `slot0 + id * FOREIGN_SLOTS` + the field's place in the function table of each engine instance its
// agent adopted, telling it `slot0` (`temen_foreign_slots`). So an access is one wasm call, from
// `Region` straight into the accessor; no JavaScript runs on any access (#1414 5d). Only minting a
// memory needs JavaScript (`foreign_mint`), and so does giving it back (`foreign_release`). Threads
// build only (the plain build has no Workers and no detached children, and stays import-free for
// its Node harnesses).
#[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
mod foreign_mem {
    /// Set where the foreign memories' slots start in this instance's table (`slot0`).
    #[no_mangle]
    pub extern "C" fn temen_foreign_slots(slot0: u32) -> u32 {
        temen_mem::wasm_foreign::register_slots(slot0)
    }

    /// A fresh foreign memory id, for `registerForeign` in `web/foreign-mem.js`.
    #[no_mangle]
    pub extern "C" fn temen_foreign_next_id() -> u32 {
        temen_mem::wasm_foreign::next_id()
    }

    /// Mint a window memory in this agent (#1286, #1414 5d) through the audited
    /// `temen_mem::wasm_foreign` seam (F3 / #3191).
    pub fn mint(
        header: &super::WindowHeader,
        initial: u64,
        maximum: u64,
    ) -> Option<temen_mem::Region> {
        let desc = header.desc();
        temen_mem::wasm_foreign::mint_window(&desc, u64::from(header.base), initial, maximum)
    }

    /// The `read` slot where the agent has no multi-memory: a span out of foreign memory `id`,
    /// through its 8-byte and 1-byte loads.
    ///
    /// # Safety
    /// `dst` is valid for `len` bytes of writes (`ForeignOps::read`).
    #[no_mangle]
    pub unsafe extern "C" fn temen_foreign_read_words(id: u32, off: u64, dst: *mut u8, len: usize) {
        // SAFETY: the caller's contract (`ForeignOps::read`).
        let out = unsafe { core::slice::from_raw_parts_mut(dst, len) };
        temen_mem::wasm_foreign::read_words(id, off, out);
    }

    /// The `write` slot where the agent has no multi-memory: a span into foreign memory `id`,
    /// through its 8-byte and 1-byte stores.
    ///
    /// # Safety
    /// `src` is valid for `len` bytes of reads (`ForeignOps::write`).
    #[no_mangle]
    pub unsafe extern "C" fn temen_foreign_write_words(
        id: u32,
        off: u64,
        src: *const u8,
        len: usize,
    ) {
        // SAFETY: the caller's contract (`ForeignOps::write`).
        let data = unsafe { core::slice::from_raw_parts(src, len) };
        temen_mem::wasm_foreign::write_words(id, off, data);
    }
}

/// The header of a window's own memory (#1285, #1414 5d), a root's or a detached child's: what lies
/// below the window, out of the guest's reach (spans are bounded by `"mapped"` before `win` is
/// added), sized when the memory is made and fixed after, so the window never moves on
/// `memory.grow`. The memory starts with this descriptor ([`Self::desc`]), from which any agent
/// holding the memory reads its layout (`headerOf` in `web/foreign-mem.js`):
/// - `contexts` contexts, from `context0`, `stride` bytes apart, one per task that can run emitted
///   code over the window at once. Each holds an env cell and its call scratch
///   (`temen_wasmjit_env_bytes`), the page-state table a page-checked emit reads (`table_bytes`
///   at `table_off` from the context's start: one byte per page of the window's maximum), and the
///   spill stack a spilling emit pushes to (`spill_bytes` at `spill_off`).
/// - The window, from `base`, a multiple of the wasm page.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WindowHeader {
    pub base: u32,
    pub contexts: u32,
    pub context0: u32,
    pub stride: u32,
    pub table_off: u32,
    pub table_bytes: u32,
    pub spill_off: u32,
    pub spill_bytes: u32,
}

/// Emitted-tier execution contexts reserved in a detached child's foreign window header (`#2443`):
/// slot `0` is the child's root task, and slots `1..DETACHED_CONTEXTS` serve concurrent spawned
/// child threads (any further concurrent threads run interpreted).
pub const DETACHED_CONTEXTS: u32 = 8;

/// The bytes at a window memory's start that hold its [`WindowHeader`]'s descriptor.
pub const HEADER_DESC_BYTES: u64 = 64;
/// The bytes of a context's env cell and its call scratch, the table after them.
const CONTEXT_ENV_BYTES: u64 = 4096;
const _: () = assert!(temen_wasm_jit::ENV_CELL_BYTES as u64 <= CONTEXT_ENV_BYTES);
use temen_mem::wasm_foreign::{WASM32_MAX, WASM_PAGE};

impl WindowHeader {
    /// The header of a window that grows to at most `maximum` bytes, with one context and a spill
    /// stack in it when `spill`.
    pub fn new(maximum: u64, spill: bool) -> WindowHeader {
        Self::with_contexts(maximum, 1, spill)
    }

    /// The header of a window that grows to at most `maximum` bytes, with `contexts` (`>= 1`)
    /// independent emitted-tier contexts (each with its own env cell, call scratch, page-state
    /// table, and optional spill stack, `#2443`).
    pub fn with_contexts(maximum: u64, contexts: u32, spill: bool) -> WindowHeader {
        let page = temen_mem::host_page_size();
        let table = maximum.min(WASM32_MAX).div_ceil(page).next_multiple_of(8);
        let spill = if spill { COOP_SPILL_BYTES as u64 } else { 0 };
        let contexts = u64::from(contexts.max(1));
        let context0 = HEADER_DESC_BYTES;
        let stride = CONTEXT_ENV_BYTES + table + spill;
        let base = (context0 + contexts * stride).next_multiple_of(WASM_PAGE);
        // A table covers at most 4 GiB, so no field passes a few MiB.
        let w = |v: u64| v as u32;
        WindowHeader {
            base: w(base),
            contexts: w(contexts),
            context0: w(context0),
            stride: w(stride),
            table_off: w(CONTEXT_ENV_BYTES),
            table_bytes: w(table),
            spill_off: w(CONTEXT_ENV_BYTES + table),
            spill_bytes: w(spill),
        }
    }

    /// The descriptor the memory starts with: the fields as little-endian `u32`s, in order.
    pub fn desc(&self) -> [u8; HEADER_DESC_BYTES as usize] {
        let mut d = [0; HEADER_DESC_BYTES as usize];
        let fields = [
            self.base,
            self.contexts,
            self.context0,
            self.stride,
            self.table_off,
            self.table_bytes,
            self.spill_off,
            self.spill_bytes,
        ];
        for (at, v) in d.chunks_exact_mut(4).zip(fields) {
            at.copy_from_slice(&v.to_le_bytes());
        }
        d
    }
}

/// A `Region::Foreign` over the page-registered memory `id` with `len` addressable bytes, which leaves
/// the memory registered when it drops ([`temen_mem::wasm_foreign::foreign_region`]).
#[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
pub fn foreign_region(id: u32, len: u64) -> temen_mem::Region {
    temen_mem::wasm_foreign::foreign_region(id, len)
}

/// **Self-test** of the Foreign seam over a real second `WebAssembly.Memory`: `temen_mem::differential`
/// — `ops` seeded random operations (mixed atomics, words, bytes, bulk zero/fill/overlapping copy,
/// out-of-range) — the proxied region vs the safe `Paged` reference. Returns 0 when every op and the
/// final images agree; otherwise 1 with the first divergence in the stdout stash (`temen_stdout_ptr`).
/// The browser-side twin of `differential_foreign_vs_paged_fuzz` (mock ops).
#[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
#[no_mangle]
pub extern "C" fn temen_foreign_selftest(id: u32, size: u32, ops: u32) -> u32 {
    let page = 4096u64;
    let a = foreign_region(id, size as u64);
    let b = temen_mem::Region::paged(size as u64, page);
    match temen_mem::differential(
        &a,
        &b,
        size as u64,
        page,
        ops as usize,
        0x1284_c0ff_ee00_0001,
    ) {
        Ok(()) => 0,
        Err(msg) => {
            unsafe { stash(&mut *core::ptr::addr_of_mut!(OUT), msg.into_bytes()) };
            1
        }
    }
}

/// Write one 32-bit word into foreign memory `id` at `off` — the page checks it landed in the CHILD
/// memory (and nowhere in this one): the isolation half of the seam.
#[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
#[no_mangle]
pub extern "C" fn temen_foreign_poke(id: u32, off: u32, val: u32) {
    foreign_region(id, off as u64 + 4).write_word(off as u64, 4, val as u64);
}

/// **Per-access cost probe** for the decline-path gate (#1284): `iters` seeded accesses, returning a
/// checksum the page compares across backings. `kind` 0/1 = one `write_word` + one `read_word` (8-byte,
/// aligned — the bytecode interpreter's path) over a flat `Owned` buffer / the Foreign memory `id`;
/// 2/3 = one `set_byte` + one `byte` (the tree-walker's path) over the same two; 4/5 = one 8-byte
/// atomic fetch-add; 6/7 = one 64-byte `write_from` + one `read_into`. The page times each.
#[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
#[no_mangle]
pub extern "C" fn temen_foreign_bench(id: u32, size: u32, kind: u32, iters: u32) -> u64 {
    let size = size as u64;
    let region = if kind & 1 == 0 {
        temen_mem::Region::owned_zeroed(size, 4096).expect("bench region allocation")
    } else {
        foreign_region(id, size)
    };
    // Both backings start from an all-zero image so the seeded stream yields the same checksum (the
    // Foreign memory persists across calls; the Owned buffer is fresh).
    region.zero(0, size);
    let mut s = 0x9e37_79b9_7f4a_7c15u64 ^ u64::from(kind >> 1);
    let mut sum = 0u64;
    for _ in 0..iters {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        let off = (s % (size / 8)) * 8;
        if kind < 2 {
            region.write_word(off, 8, s);
            sum = sum.wrapping_add(region.read_word((off + 64) % size, 8));
        } else if kind < 4 {
            region.set_byte(off, s as u8);
            sum = sum.wrapping_add(u64::from(region.byte((off + 64) % size)));
        } else if kind < 6 {
            sum = sum.wrapping_add(region.atomic_rmw(off, 8, temen_mem::RmwOp::Add, s));
        } else {
            let at = off % (size - 128);
            let mut span = [s as u8; 64];
            region.write_from(at, &span);
            region.read_into(at + 64, &mut span);
            sum = sum.wrapping_add(u64::from(span[7]));
        }
    }
    sum
}

#[cfg(test)]
mod root_leaf_onramp_tests {
    //! #1954 — a real on-ramp **C program** runs as an emitted root leaf: compiled by the shipped
    //! chibicc and granted the on-ramp powerbox plus a declared host-completed cap, it is offered to
    //! the leaf emitter at its entry (it parks only on that cap), and run that way — served as the
    //! browser host's stand-in serves a leaf, by bouncing its entry — it ends exactly as it does
    //! interpreted. Its imports are the ones every such program makes (`stream_write`, `exit`,
    //! `vm_map`, `vm_fs`), and it calls `self.resolve` inline to find the cap.
    use super::*;
    use std::sync::{Arc, Mutex};

    const SRC: &str = r#"#include <stdio.h>
long __vm_resolve(const char *name, long len);
__attribute__((temen_cap)) extern long ping(int h, long x);
int main(void) {
  int hp = (int)__vm_resolve("ping", 4);
  long s = 0;
  for (long i = 0; i < 5; i++) s += ping(hp, i);
  printf("s %ld\n", s);
  return (int)s;
}
"#;

    /// Compile `src` as a program unit and link the playground's heap unit after it, as the card does
    /// (#2172): the headers only declare `malloc`/`realloc`, and `printf`'s stream writer can `realloc`.
    fn compile(src: &str) -> Option<temen_ir::Module> {
        let asset = |name: &str| {
            std::fs::read(format!("{}/web/assets/{name}", env!("CARGO_MANIFEST_DIR"))).ok()
        };
        let chibicc =
            temen_encode::decode_module(&asset("chibicc.temen")?).expect("decode chibicc.temen");
        let heap =
            temen_encode::decode_unit(&asset("pg_heap.temeno")?).expect("decode pg_heap.temeno");
        let mut files = playground_include_files();
        files.push(("in.c".to_string(), src.as_bytes().to_vec()));
        let image = temen_fs::encode_image(&files, &["include".to_string()]);
        let argv: [&[u8]; 6] = [
            b"chibicc",
            b"--data-page",
            b"65536",
            b"--emit-object",
            b"-g",
            b"/in.c",
        ];
        let out = onramp_fs_exec(&chibicc, &image, &argv, b"");
        let ir = String::from_utf8(out.stdout).expect("IR utf8");
        let prog = temen_text::parse_module(&ir).expect("parse IR");
        let exports: Vec<_> = heap
            .exports
            .iter()
            .map(|e| (e.name.clone(), e.func))
            .collect();
        let unit = temen_ir::LinkUnitRef {
            module: &heap,
            exports: &exports,
            data_exports: &heap.data_exports,
            live: None,
        };
        Some(link_program_multi(&[unit], &prog, "main").expect("link the heap unit"))
    }

    /// How a run ended: its exit, its stdout, the parks it surfaced, its tier-ups and resumes.
    type Ran = (temen_kernel::ContextExit, Vec<u8>, usize, usize, usize);

    fn run(m: &temen_ir::Module, leaf: Option<temen_runtime::LeafEmitter>) -> Ran {
        let eng = temen_runtime::compile_bytecode(m).expect("in subset");
        let hub = temen_runtime::DeclaredCapHub::new();
        let caps = vec!["ping".to_string()];
        let mut rt =
            grant_onramp_caps_runtime(m, &eng, &[], None, Some((&caps, &hub)), &Staged::default())
                .expect("the powerbox binds the program");
        let tierup = leaf
            .map(|leaf| temen_runtime::TierUpConfig {
                root_fallback: None,
                root: temen_runtime::ProgramEmit::default(),
                leaf: Some(leaf),
                modules: None,
            })
            .unwrap_or_default();
        // 16 MiB: room for the libc's heap, and within the cap every platform backs flat.
        let win_log2 = m.memory.expect("a window").size_log2;
        let reserved = win_log2.max(24);
        rt.cfg.limits.fuel = u64::MAX;
        rt.cfg.reserved_size_log2 = Some(reserved);
        rt.cfg.external_region = root_window(1u64 << win_log2);
        let mut run =
            temen_runtime::CoopPump::new_with_tierup(eng, 0, &[], rt.cfg, tierup).expect("starts");
        let (mut parks, mut tierups, mut resumes) = (0, 0, 0);
        let end = loop {
            match run.pump() {
                temen_runtime::PumpStep::TierUp { func, argv, .. } => {
                    tierups += 1;
                    let mut io = argv.to_vec();
                    io.resize(io.len().max(1), 0);
                    match run.bounce(func, &mut io, None) {
                        Ok(Some(n)) => run.deliver_tierup(&io[..n]),
                        Ok(None) => {}
                        Err(t) => run.deliver_tierup_trap(t),
                    }
                }
                temen_runtime::PumpStep::Resume { results } => {
                    resumes += 1;
                    run.deliver_tierup(&results);
                }
                temen_runtime::PumpStep::CapPark { id } => {
                    parks += 1;
                    let req = hub.get(id).expect("filed");
                    assert!(hub.provide_cap(id, 2 * req.args[0] + 1, Some(&run.waits())));
                }
                temen_runtime::PumpStep::Done(out) => break out.exit,
                _ => panic!("unexpected coop event"),
            }
        };
        let stdout = rt.pb.take_stdout();
        (end, stdout, parks, tierups, resumes)
    }

    #[test]
    fn a_c_program_runs_as_an_emitted_root_leaf_and_parks_on_its_declared_cap() {
        let Some(m) = compile(SRC) else {
            eprintln!("SKIP: browser/web/assets/chibicc.temen absent");
            return;
        };
        let (end, stdout, parks, tierups, resumes) = run(&m, None);
        // 1 + 3 + 5 + 7 + 9 = 25, returned from main.
        assert_eq!(
            end,
            temen_kernel::ContextExit::Returned(vec![25]),
            "interpreted"
        );
        assert_eq!(String::from_utf8_lossy(&stdout), "s 25\n");
        assert_eq!((parks, tierups, resumes), (5, 0, 0));

        let offers = Arc::new(Mutex::new(Vec::new()));
        let seen = Arc::clone(&offers);
        let leaf: temen_runtime::LeafEmitter = Arc::new(move |o: &temen_runtime::LeafOffer| {
            seen.lock().unwrap().push((o.module, o.parks));
            true
        });
        let leafed = run(&m, Some(leaf));
        assert_eq!(
            offers.lock().unwrap().clone(),
            vec![(0, true)],
            "the root, parking"
        );
        assert_eq!(
            leafed,
            (end, stdout, 5, 1, 1),
            "one tier-up at the entry; five parks in it; one resume; the same ending"
        );
    }

    /// Serializes `--lib` tests that drive the process-global `COOP_RUN` FFI session.
    static FFI_LOCK: Mutex<()> = Mutex::new(());

    /// Regression for `#2508`: opening the same `.temen` program on repeat `temen_coop_open` calls
    /// reuses the cached decode, outline, bytecode `Engine`, and region emit without re-decoding or
    /// re-compiling, and opening a different program replaces the 1-entry cache.
    #[test]
    fn coop_open_caches_decode_outline_and_bytecode_compile() {
        use std::sync::atomic::Ordering;
        let _guard = FFI_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let m1 = temen_text::parse_module(
            r#"
memory 16
func () -> (i64) {
block 0 () {
  v0 = i64.const 7
  return v0
}
}
"#,
        )
        .expect("parse m1");
        let b1 = temen_encode::encode_module(&m1);
        let m2 = temen_text::parse_module(
            r#"
memory 16
func () -> (i64) {
block 0 () {
  v0 = i64.const 8
  return v0
}
}
"#,
        )
        .expect("parse m2");
        let b2 = temen_encode::encode_module(&m2);

        // Warm once with b1 so we measure a clean hit on the second open.
        assert_eq!(
            temen_coop_open(
                b1.as_ptr(),
                b1.len(),
                core::ptr::null(),
                0,
                0,
                core::ptr::null(),
                0,
                COOP_LEAF_OFF
            ),
            0
        );
        let d1 = PROGRAM_DECODES.load(Ordering::Relaxed);
        let c1 = PROGRAM_COMPILES.load(Ordering::Relaxed);
        let r1 = REGION_EMITS.load(Ordering::Relaxed);

        // Second open of identical bytes: 0 decodes, 0 compiles, 0 region emits.
        assert_eq!(
            temen_coop_open(
                b1.as_ptr(),
                b1.len(),
                core::ptr::null(),
                0,
                0,
                core::ptr::null(),
                0,
                COOP_LEAF_OFF
            ),
            0
        );
        assert_eq!(
            PROGRAM_DECODES.load(Ordering::Relaxed),
            d1,
            "repeat open must not re-decode"
        );
        assert_eq!(
            PROGRAM_COMPILES.load(Ordering::Relaxed),
            c1,
            "repeat open must not re-compile"
        );
        assert_eq!(
            REGION_EMITS.load(Ordering::Relaxed),
            r1,
            "repeat open must not re-emit regions"
        );

        // Opening a different program misses and replaces the 1-entry cache.
        assert_eq!(
            temen_coop_open(
                b2.as_ptr(),
                b2.len(),
                core::ptr::null(),
                0,
                0,
                core::ptr::null(),
                0,
                COOP_LEAF_OFF
            ),
            0
        );
        assert_eq!(PROGRAM_DECODES.load(Ordering::Relaxed), d1 + 1);
        assert_eq!(PROGRAM_COMPILES.load(Ordering::Relaxed), c1 + 1);
        assert_eq!(REGION_EMITS.load(Ordering::Relaxed), r1 + 1);
        temen_coop_close();
    }

    /// Regression for `#2668`: an interpreter-only cooperative run (`COOP_NO_REGIONS`, no leaf)
    /// must not allocate a flat `root_window` buffer; it lets `CoopPump` back the window lazily
    /// (`Region::Sparse` on wasm32, lazy `mmap` natively) so a high `vm_map` (e.g. 384 MiB inside
    /// the 512 MiB reservation, as unir's store vats do) touches only its mapped pages and remains
    /// readable through `temen_coop_read`.
    #[test]
    fn coop_no_regions_uses_sparse_window_for_high_vm_map() {
        let _guard = FFI_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let src = r#"
memory 16
import 0 "vm_map" (i64, i64, i32) -> (i64)
export 0 func "_start" 0
func () -> (i64) {
block 0 () {
  voff = i64.const 402653184
  vlen = i64.const 65536
  vrw = i32.const 3
  vrc = call.import 0 (voff, vlen, vrw)
  vz = i64.const 0
  vok = i64.eq vrc vz
  br_if vok 1(voff) 2(vrc)
}
block 1 (vp: i64) {
  vs = i64.const 1234605616436508552
  i64.store vp vs
  vr = i64.load vp
  return vr
}
block 2 (verr: i64) {
  return verr
}
}
"#;
        let m = temen_text::parse_module(src).expect("parse high vm_map module");
        temen_verify::verify_module(&m).expect("verify high vm_map module");
        let bytes = temen_encode::encode_module(&m);
        let opened = temen_coop_open(
            bytes.as_ptr(),
            bytes.len(),
            core::ptr::null(),
            0,
            0,
            core::ptr::null(),
            0,
            COOP_NO_REGIONS,
        );
        assert_eq!(opened, 0, "COOP_NO_REGIONS open must succeed");
        assert!(
            temen_coop_win_ptr().is_null(),
            "interpreter-only coop run must not allocate a flat root_window"
        );
        assert_eq!(
            temen_coop_win_len(),
            0,
            "interpreter-only coop run has no flat window length"
        );
        assert_eq!(temen_coop_run(), COOP_RUN_DONE);
        let want: i64 = 0x1122_3344_5566_7788;
        assert_eq!(temen_coop_value(), want);
        let n = temen_coop_read(0x1800_0000, 8);
        assert_eq!(n, 8, "temen_coop_read must read high sparse vm_map offset");
        // SAFETY: `temen_coop_read` just populated 8 bytes at `temen_coop_read_ptr()`.
        let got = unsafe { core::slice::from_raw_parts(temen_coop_read_ptr(), 8) };
        assert_eq!(got, &want.to_le_bytes());
        temen_coop_close();
    }
}
