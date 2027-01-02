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
#![cfg_attr(
    all(target_arch = "wasm32", target_feature = "atomics"),
    feature(stdarch_wasm_atomic_wait)
)]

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
pub mod compat_runner;
mod dap;
/// The JS ↔ Rust export ABI as data (#1414) — host-side tooling, kept out of the cdylib.
#[cfg(not(target_arch = "wasm32"))]
pub mod exports_abi;
mod foreign;
pub mod jspb;
mod mem_profile;
pub use dap::*;
pub use foreign::*;
pub use mem_profile::*;
mod par_driver;
mod probes;
pub use par_driver::*;
pub use probes::*;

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
    crate::par_driver::stash_run_report(out.domain_tree.as_deref());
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

/// Free a 16-aligned buffer returned by [`temen_par_alloc`] of the exact same `len` (`#3499`).
/// Null or zero `len` is a no-op.
#[no_mangle]
pub extern "C" fn temen_par_dealloc(ptr: *mut u8, len: usize) {
    if ptr.is_null() || len == 0 {
        return;
    }
    if let Ok(layout) = Layout::from_size_align(len, 16) {
        // SAFETY: caller pairs every non-null `temen_par_alloc(len)` with `temen_par_dealloc(ptr, len)`.
        unsafe { std::alloc::dealloc(ptr, layout) };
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
        crate::par_driver::stash_run_report(out.domain_tree.as_deref());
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
        temen_fs::MemFsHandle::new(false).initial_grant("fs"),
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

/// The host-side halves of the on-ramp powerbox's **stateful** capabilities, handed back to whoever
/// granted them: the presented-frame cell (`display`), the input queues (`keyboard`/`mouse`), and the
/// `temen-fs` store (`fs`, backed by a zero-copy immutable base layer `#1719`). A reactor holds
/// these next to its window because together they are its whole state — the window image carries
/// the guest's memory, and this carries the rest.
///
/// Every field is an `Arc` or fixed at open, so a clone *shares* the cells rather than copying them —
/// which is what lets the state hooks and a thaw registrar close over the same capabilities the
/// reactor is holding.
#[derive(Clone)]
pub(crate) struct OnrampCaps {
    frame: std::sync::Arc<std::sync::Mutex<Option<Frame>>>,
    keys: KeyQueue,
    mouse: MouseQueue,
    /// `#1719`: unified `temen-fs` store backed by a zero-copy immutable base file (e.g. DOOM WAD,
    /// Uxn ROM, Uxntal source). Its `capture_state` omits the immutable base bytes and captures
    /// only open cursors and copy-on-write overlay changes.
    fs: Option<temen_fs::MemFsHandle>,
    /// Whether the page had a GPU when the reactor opened, which `webgpu` is served only with. A freeze
    /// refuses `webgpu` ([`cap_state`](Self::cap_state)), so a reactor that has no GPU to use must not
    /// hold it, or nothing the page opens could be saved.
    #[cfg(target_arch = "wasm32")]
    gpu: bool,
}

impl OnrampCaps {
    /// The cells a reactor's capabilities read and write, with `fs` serving one read-only base file
    /// through `temen-fs` (`#1719`).
    pub(crate) fn new(fs: Option<(String, Vec<u8>)>) -> OnrampCaps {
        Self::with_fs_handle(fs.map(|(name, data)| {
            temen_fs::MemFsHandle::with_base_file(name, std::sync::Arc::from(data))
        }))
    }

    pub(crate) fn with_fs_handle(fs: Option<temen_fs::MemFsHandle>) -> OnrampCaps {
        OnrampCaps {
            frame: std::sync::Arc::new(std::sync::Mutex::new(None)),
            keys: std::sync::Arc::new(std::sync::Mutex::new(std::collections::VecDeque::new())),
            mouse: std::sync::Arc::new(std::sync::Mutex::new(std::collections::VecDeque::new())),
            fs,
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
    pub(crate) fn take_frame(&self) -> Option<Frame> {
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
    /// nothing.
    pub(crate) fn get_state(&self, name: &str) -> Option<Vec<u8>> {
        match name {
            "keyboard" => Some(encode_events(&self.keys.lock().unwrap())),
            "mouse" => Some(encode_events(&self.mouse.lock().unwrap())),
            "fs" => self.fs.as_ref().map(|h| h.capture_state()),
            _ => None,
        }
    }

    /// Put a [`get_state`](Self::get_state) back into the cells — the read half's exact inverse.
    pub(crate) fn set_state(&self, name: &str, bytes: &[u8]) {
        match name {
            "keyboard" => {
                *self.keys.lock().unwrap() =
                    decode_events(bytes).into_iter().map(|v| v as i32).collect()
            }
            "mouse" => *self.mouse.lock().unwrap() = decode_events(bytes).into_iter().collect(),
            "fs" => {
                if let Some(h) = self.fs.as_ref() {
                    let _ = h.restore_state(bytes);
                }
            }
            _ => {}
        }
    }

    /// Every capability this powerbox can serve, **in grant order**.
    pub(crate) const NAMES: [&'static str; 5] = ["display", "keyboard", "mouse", "webgpu", "fs"];

    /// Grant all active on-ramp graphical/fs capabilities onto a `temen-runtime` [`CapRouter`]
    /// and `initial_grants` list. `fs` routes directly to `temen-fs` (`#1719`).
    pub(crate) fn grant_runtime(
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
                #[cfg(target_arch = "wasm32")]
                ctls: std::sync::Mutex::new(std::collections::HashMap::new()),
                #[cfg(target_arch = "wasm32")]
                default_ctl: std::sync::Mutex::new(None),
            });
        for name in Self::NAMES {
            if name == "fs" {
                if let Some(fs) = self.fs.as_ref() {
                    grants.push(fs.initial_grant("fs"));
                }
                continue;
            }
            let (inner_handle, route_handler) = match name {
                "display" => (ONRAMP_CAP_DISPLAY, std::sync::Arc::clone(&handler)),
                "keyboard" => (ONRAMP_CAP_KEYBOARD, std::sync::Arc::clone(&handler)),
                "mouse" => (ONRAMP_CAP_MOUSE, std::sync::Arc::clone(&handler)),
                #[cfg(target_arch = "wasm32")]
                "webgpu" if self.gpu => (ONRAMP_CAP_WEBGPU, std::sync::Arc::clone(&handler)),
                _ => continue,
            };
            router.route_handle(
                temen_ir::cap_id::GUEST_IMPL_BASE,
                inner_handle,
                route_handler,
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

/// Distinct waitable namespace for browser WebGPU `op::WAIT` parking (`#2838`).
#[cfg(target_arch = "wasm32")]
const BROWSER_WEBGPU_WAITABLE_BASE: u64 = 1u64 << 51;
#[cfg(target_arch = "wasm32")]
const BROWSER_WEBGPU_WAITABLE_LIMIT: u64 = 1u64 << 52;
#[cfg(target_arch = "wasm32")]
static NEXT_BROWSER_WEBGPU_WAITABLE: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(BROWSER_WEBGPU_WAITABLE_BASE);

#[cfg(target_arch = "wasm32")]
struct BrowserWebGpuWaiter {
    domain: temen_kernel::DomainId,
    waitable: temen_kernel::WaitableId,
    ctl: temen_kernel::DomainControl,
}

#[cfg(target_arch = "wasm32")]
fn webgpu_waiters(
) -> &'static std::sync::Mutex<std::collections::HashMap<(u32, u32), BrowserWebGpuWaiter>> {
    static WAITERS: std::sync::OnceLock<
        std::sync::Mutex<std::collections::HashMap<(u32, u32), BrowserWebGpuWaiter>>,
    > = std::sync::OnceLock::new();
    WAITERS.get_or_init(|| std::sync::Mutex::new(std::collections::HashMap::new()))
}

#[cfg(target_arch = "wasm32")]
fn has_pending_webgpu_waiters() -> bool {
    !webgpu_waiters()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .is_empty()
}

/// #2838: invoked by `web/webgpu.js` (via `coop-driver.js`) when a pending `mapAsync` readback
/// resolves, rejects, or its buffer is destroyed, waking any context parked in WebGPU `op::WAIT`.
#[cfg(target_arch = "wasm32")]
#[no_mangle]
pub extern "C" fn temen_webgpu_notify_readback(session: u32, buffer: u32) {
    let waiter = webgpu_waiters()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .remove(&(session, buffer));
    if let Some(w) = waiter {
        w.ctl
            .notify_object_all(w.waitable, temen_kernel::WakeReason::Ready);
    }
}

struct OnrampCapsRuntimeHandler {
    caps: OnrampCaps,
    #[cfg(target_arch = "wasm32")]
    gpu: Option<std::sync::Mutex<temen_gpu::Gpu<webgpu::Js>>>,
    #[cfg(target_arch = "wasm32")]
    ctls: std::sync::Mutex<
        std::collections::HashMap<temen_kernel::DomainId, temen_kernel::DomainControl>,
    >,
    #[cfg(target_arch = "wasm32")]
    default_ctl: std::sync::Mutex<Option<temen_kernel::DomainControl>>,
}

#[cfg(target_arch = "wasm32")]
impl Drop for OnrampCapsRuntimeHandler {
    fn drop(&mut self) {
        if let Some(gpu) = &self.gpu {
            let sid = gpu
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .backend
                .session_id();
            webgpu_waiters()
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .retain(|&(s, _), _| s != sid);
        }
    }
}

#[cfg(target_arch = "wasm32")]
impl OnrampCapsRuntimeHandler {
    fn ctl_for(&self, domain: temen_kernel::DomainId) -> Option<temen_kernel::DomainControl> {
        if let Some(c) = self
            .ctls
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(&domain)
            .cloned()
        {
            return Some(c);
        }
        self.default_ctl
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }

    fn webgpu_wait_readback(
        &self,
        domain: temen_kernel::DomainId,
        args: &[i64],
    ) -> temen_kernel::CapOutcome {
        let Some(gpu_mtx) = self.gpu.as_ref() else {
            return temen_kernel::CapOutcome::Ready(vec![-1]);
        };
        let raw_buf = args.first().copied().unwrap_or(-1);
        if !(0..=u32::MAX as i64).contains(&raw_buf) {
            return temen_kernel::CapOutcome::Ready(vec![temen_gpu::errno::EINVAL]);
        }
        let buf = raw_buf as u32;
        let sid = gpu_mtx
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .backend
            .session_id();
        // Register the waiter *before* polling `readback_status` (`#3558`): when `webgpu-worker.js`
        // runs concurrently on another Worker, `mapAsync` may resolve and invoke
        // `temen_webgpu_notify_readback` between `readback_status` and parking. Registering first
        // (and releasing `webgpu_waiters()` before the synchronous RPC so the WebGPU Worker can
        // never deadlock on `webgpu_waiters()`) guarantees either `readback_status` already observes
        // the completed bytes or `temen_webgpu_notify_readback` finds and removes our entry (which
        // `still_waiting` checks under `WaitIndex`'s lock).
        let Some(ctl) = self.ctl_for(domain) else {
            let status = gpu_mtx
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .backend
                .readback_status(buf);
            if status >= 0 {
                return temen_kernel::CapOutcome::Ready(vec![0]);
            }
            if status != -11 {
                return temen_kernel::CapOutcome::Ready(vec![temen_gpu::errno::ENOENT]);
            }
            return temen_kernel::CapOutcome::Ready(vec![temen_gpu::errno::EAGAIN]);
        };
        let waitable = {
            let mut map = webgpu_waiters().lock().unwrap_or_else(|e| e.into_inner());
            map.entry((sid, buf))
                .or_insert_with(|| {
                    let id = NEXT_BROWSER_WEBGPU_WAITABLE
                        .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    BrowserWebGpuWaiter {
                        domain,
                        waitable: temen_kernel::WaitableId(id),
                        ctl,
                    }
                })
                .waitable
        };
        let status = gpu_mtx
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .backend
            .readback_status(buf);
        if status >= 0 {
            webgpu_waiters()
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .remove(&(sid, buf));
            return temen_kernel::CapOutcome::Ready(vec![0]);
        }
        if status != -11 {
            webgpu_waiters()
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .remove(&(sid, buf));
            return temen_kernel::CapOutcome::Ready(vec![temen_gpu::errno::ENOENT]);
        }
        temen_kernel::CapOutcome::Park {
            key: temen_kernel::WaitKey::Object(waitable),
            deadline: None,
            interruptible: true,
        }
    }
}

impl temen_runtime::CapHandler for OnrampCapsRuntimeHandler {
    fn call(
        &self,
        #[allow(unused_variables)] domain: temen_kernel::DomainId,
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
            ONRAMP_CAP_WEBGPU => {
                if op == temen_gpu::op::WAIT {
                    return self.webgpu_wait_readback(domain, args);
                }
                match self.gpu.as_ref() {
                    Some(gpu) => {
                        let mut gpu = gpu.lock().unwrap();
                        match mem {
                            Some(m) => gpu.call(op, args, Some(&mut webgpu::KernelWindow(m))),
                            None => gpu.call(op, args, None),
                        }
                    }
                    None => -1,
                }
            }
            _ => return temen_kernel::CapOutcome::Trap(temen_kernel::Trap::CapFault),
        };
        temen_kernel::CapOutcome::Ready(vec![res])
    }

    #[cfg(target_arch = "wasm32")]
    fn bind_control(&self, domain: temen_kernel::DomainId, ctl: temen_kernel::DomainControl) {
        self.ctls
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(domain, ctl.clone());
        let mut def = self.default_ctl.lock().unwrap_or_else(|e| e.into_inner());
        if def.is_none() {
            *def = Some(ctl);
        }
    }

    #[cfg(target_arch = "wasm32")]
    fn still_waiting(&self, key: temen_kernel::WaitKey) -> bool {
        let temen_kernel::WaitKey::Object(wid) = key else {
            return true;
        };
        if !(BROWSER_WEBGPU_WAITABLE_BASE..BROWSER_WEBGPU_WAITABLE_LIMIT).contains(&wid.0) {
            return true;
        }
        webgpu_waiters()
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .values()
            .any(|w| w.waitable == wid)
    }

    #[cfg(target_arch = "wasm32")]
    fn has_in_flight_for_domain(&self, domain: temen_kernel::DomainId) -> bool {
        webgpu_waiters()
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .values()
            .any(|w| w.domain == domain)
    }

    fn handler_parks(&self, handle: i32, _type_id: u32) -> temen_runtime::OpParks {
        #[cfg(target_arch = "wasm32")]
        if handle == ONRAMP_CAP_WEBGPU && self.gpu.is_some() {
            return temen_runtime::OpParks::OnHost;
        }
        #[cfg(not(target_arch = "wasm32"))]
        let _ = handle;
        temen_runtime::OpParks::Never
    }

    fn check_durable(&self) -> Result<(), &'static str> {
        if self.caps.has_gpu() {
            Err("webgpu")
        } else {
            Ok(())
        }
    }

    fn snapshot_host_caps(&self) -> Vec<(String, Vec<u8>)> {
        let mut out = Vec::new();
        for name in ["keyboard", "mouse"] {
            if let Some(bytes) = self.caps.get_state(name) {
                out.push((name.to_string(), bytes));
            }
        }
        out
    }

    fn restore_host_caps(&self, caps: &[(String, Vec<u8>)]) -> Result<(), &'static str> {
        for (name, bytes) in caps {
            if name == "keyboard" || name == "mouse" {
                self.caps.set_state(name, bytes);
            } else if name == "fs" && self.caps.fs.is_none() {
                return Err("artifact requires fs base file");
            }
        }
        Ok(())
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

/// Canonical frame-boundary checkpoint for an interactive [`OnrampSession`] (`#3391`).
///
/// Pairs `temen_runtime::SessionCheckpoint` (4 KiB page-deduped `PageImage` + unified
/// `CapHandler::snapshot_host_caps` + fuel + passive `LiveOffer` domains) with captured
/// stdout/stderr stream state, implementing [`temen_runtime::LadderRung`] so browser scrubbing
/// shares the exact same [`temen_runtime::CheckpointLadder`] as `RuntimeDebugSession`.
#[derive(Clone)]
pub struct OnrampCheckpoint {
    session: temen_runtime::SessionCheckpoint,
    streams: temen_runtime::StdStreamSnapshot,
}

impl OnrampCheckpoint {
    /// Standalone heap payload bytes held by this checkpoint's `PageImage`s.
    pub fn held_bytes(&self) -> usize {
        self.session.held_bytes()
    }

    /// Mapped root window byte extent `[0, mapped_bytes)` captured by this checkpoint.
    pub fn mapped_bytes(&self) -> u64 {
        self.session.mapped_bytes()
    }
}

impl temen_runtime::LadderRung for OnrampCheckpoint {
    fn share_with(&mut self, below: &Self) {
        self.session.share_with(&below.session);
    }

    fn unique_bytes_beyond(&self, below: Option<&Self>) -> usize {
        self.session.unique_bytes_beyond(below.map(|b| &b.session))
    }
}

/// One frame's worth of browser keyboard/pointer input recorded on a [`FrameTimeline`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FrameInput {
    Key { keycode: i32, pressed: i32 },
    Mouse { kind: i32, payload: i32 },
}

/// Frame-boundary input tape + unified [`temen_runtime::CheckpointLadder<OnrampCheckpoint>`] for
/// 60 FPS interactive playground scrubbing (`#1457`, `#3391`).
pub struct FrameTimeline {
    tick: usize,
    tape: Vec<Vec<FrameInput>>,
    pending: Vec<FrameInput>,
    ladder: temen_runtime::CheckpointLadder<OnrampCheckpoint>,
}

impl FrameTimeline {
    pub fn new(stride: usize, ring: usize, budget: usize) -> FrameTimeline {
        FrameTimeline {
            tick: 0,
            tape: Vec::new(),
            pending: Vec::new(),
            ladder: temen_runtime::CheckpointLadder::new(stride as u64, ring.max(1), budget),
        }
    }

    pub fn tick(&self) -> usize {
        self.tick
    }

    pub fn len(&self) -> usize {
        self.tape.len()
    }

    pub fn is_empty(&self) -> bool {
        self.tape.is_empty()
    }

    pub fn keyframe_ticks(&self) -> Vec<usize> {
        self.ladder
            .coords()
            .into_iter()
            .map(|c| c as usize)
            .collect()
    }

    pub fn held_bytes(&self) -> usize {
        self.ladder.held_bytes()
    }

    pub fn taped_ticks(&self) -> Vec<usize> {
        self.tape
            .iter()
            .enumerate()
            .filter(|(_, evs)| !evs.is_empty())
            .map(|(t, _)| t)
            .collect()
    }

    pub fn push_key(&mut self, keycode: i32, pressed: i32) {
        self.offer(FrameInput::Key { keycode, pressed });
    }

    pub fn push_mouse(&mut self, kind: i32, payload: i32) {
        self.offer(FrameInput::Mouse { kind, payload });
    }

    fn offer(&mut self, ev: FrameInput) {
        self.truncate();
        self.pending.push(ev);
    }

    pub fn truncate(&mut self) {
        if self.tick >= self.tape.len() {
            return;
        }
        self.tape.truncate(self.tick);
        self.ladder.truncate_after(self.tick as u64);
    }

    pub fn begin_tick(&mut self, s: &mut OnrampSession) {
        let coord = self.tick as u64;
        if self.ladder.is_due(coord) {
            if let Ok(cp) = s.checkpoint() {
                self.ladder.take(coord, cp);
            }
        }
        if self.tick == self.tape.len() {
            self.tape.push(std::mem::take(&mut self.pending));
        }
        for &ev in &self.tape[self.tick] {
            match ev {
                FrameInput::Key { keycode, pressed } => s.push_key(keycode, pressed),
                FrameInput::Mouse { kind, payload } => s.push_mouse(kind, payload),
            }
        }
    }

    pub fn end_tick(&mut self) {
        self.tick += 1;
    }

    pub fn frame(&mut self, s: &mut OnrampSession) -> i32 {
        self.begin_tick(s);
        let (status, _stdout) = s.frame();
        self.end_tick();
        status
    }

    pub fn seek_begin(&mut self, s: &mut OnrampSession, target: usize) -> bool {
        if target > self.tape.len() {
            return false;
        }
        self.pending.clear();
        if target >= self.tick {
            return true;
        }
        let Some((at, cp)) = self.ladder.nearest_at_or_before(target as u64) else {
            return false;
        };
        if !s.restore_checkpoint(cp) {
            return false;
        }
        self.tick = at as usize;
        true
    }

    pub fn seek(&mut self, s: &mut OnrampSession, target: usize) -> bool {
        if !self.seek_begin(s, target) {
            return false;
        }
        while self.tick < target {
            self.frame(s);
        }
        true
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
const ONRAMP_NESTED_CAPS: [&str; 10] = [
    "stdout", "stdin", "stderr", "exit", "display", "keyboard", "mouse", "webgpu", "fs", "jit",
];

const ONRAMP_CAP_DECLARED_BASE: i32 = 1000;

/// Configured `temen-runtime` on-ramp powerbox bundle returned by [`grant_onramp_caps_runtime`].
struct OnrampRuntime {
    cfg: temen_runtime::RunConfig,
    pb: std::sync::Arc<temen_runtime::StdPowerbox>,
    caps: OnrampCaps,
    fs: Option<temen_fs::MemFsHandle>,
}

/// Root executable shape for [`grant_onramp_caps_runtime_target`] (Invariant 15: one powerbox
/// grant path shared by standalone verified modules and Stage 4 PIC [`temen_runtime::LinkedProgram`]
/// roots, `#3515`).
enum RootTarget<'a> {
    Standalone(&'a temen_ir::Module, &'a temen_runtime::Engine),
    Linked(&'a temen_runtime::LinkedProgram),
}

/// Build a `temen-runtime` [`RunConfig`] for the on-ramp powerbox: the §3e prefix
/// (`stdout`, `stdin`, `exit`, `memory`/`addrspace`, conditional `stderr`), conditional §22 `jit`,
/// conditional `vm_fs`, graphical/fs [`OnrampCaps`], conditional `instantiator`/`budget`/`child`,
/// optional host-completed declared caps (`DeclaredCapHub`), staged JS caps, and staged child
/// modules (standalone or Stage 4 PIC [`temen_runtime::LinkedProgram`]). Pre-validates manifest
/// imports via [`temen_runtime::validate_imports`] / [`temen_runtime::validate_linked_imports`]
/// and publishes `last_notes` on refusal.
fn grant_onramp_caps_runtime(
    m: &temen_ir::Module,
    eng: &temen_runtime::Engine,
    stdin: &[u8],
    fs: Option<(String, Vec<u8>)>,
    declared: Option<(&[String], &std::sync::Arc<temen_runtime::DeclaredCapHub>)>,
    staged: &Staged,
) -> Result<OnrampRuntime, i32> {
    grant_onramp_caps_runtime_target(RootTarget::Standalone(m, eng), stdin, fs, declared, staged)
}

fn grant_onramp_caps_runtime_target(
    target: RootTarget<'_>,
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

    let (mem_log2, imports, spawns_detached, embedded_child) = match target {
        RootTarget::Standalone(m, _) => (
            m.memory.map(|mc| mc.size_log2),
            m.imports.as_slice(),
            temen_ir::spawns_detached(m),
            temen_ir::child_image(m),
        ),
        RootTarget::Linked(prog) => (
            prog.memory_size_log2(),
            prog.merged_imports(),
            prog.merged_imports()
                .iter()
                .any(|im| im.name == "instantiator")
                || !staged.children.is_empty()
                || !staged.linked_children.is_empty(),
            None,
        ),
    };
    let eff_log2 = match (mem_log2, staged.memory_size_log2) {
        (Some(d), Some(o)) => Some(d.max(o)),
        (d, o) => d.or(o),
    };
    let win = eff_log2.map_or(0, |l| 1u64 << l);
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

    if imports.iter().any(|im| im.name == "stderr") {
        grants.push(temen_runtime::InitialGrant {
            name: "stderr".to_string(),
            kind: temen_runtime::GrantKind::Host {
                type_id: temen_ir::cap_id::STREAM,
                inner_handle: temen_runtime::STD_HANDLE_STDERR,
            },
        });
    }
    if imports.iter().any(|im| im.name.starts_with("vm_jit_")) {
        grants.push(temen_runtime::InitialGrant {
            name: "jit".to_string(),
            kind: temen_runtime::GrantKind::Jit(
                temen_runtime::JitGrantConfig::new(ONRAMP_JIT_TABLE_LOG2)
                    .with_durable_mode(temen_runtime::JitDurableMode::AssumeConfined),
            ),
        });
    }
    let fs_handle = match fs {
        Some((name, data)) => Some(temen_fs::MemFsHandle::with_base_file(
            name,
            std::sync::Arc::from(data),
        )),
        None if imports.iter().any(|im| im.name == "fs")
            && !staged.js.iter().any(|(n, _)| n == "fs") =>
        {
            Some(temen_fs::MemFsHandle::new(false))
        }
        None => None,
    };
    let caps = OnrampCaps::with_fs_handle(fs_handle.clone());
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
        if spawns_detached {
            if !has_budget {
                let child_mem = win.saturating_add(if fs_handle.is_some() {
                    temen_fs::FS_MSG_REGION_SIZE
                } else {
                    0
                });
                grants.push(temen_runtime::InitialGrant {
                    name: "budget".to_string(),
                    kind: temen_runtime::GrantKind::BudgetLimits(temen_kernel::Limits {
                        mem: child_mem,
                        ..temen_kernel::Limits::default()
                    }),
                });
            }
            grants.push(temen_runtime::InitialGrant {
                name: "freeze_authority".to_string(),
                kind: temen_runtime::GrantKind::FreezeAuthority,
            });
            if let Some(Ok(child_mod)) = embedded_child {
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

    for (name, child, verified, digest) in &staged.children {
        let eng = if *verified {
            temen_runtime::compile_bytecode_verified_arc(std::sync::Arc::clone(child), *digest).ok()
        } else {
            temen_runtime::compile_bytecode(child).ok()
        };
        if let Some(child_eng) = eng {
            grants.push(temen_runtime::InitialGrant {
                name: name.clone(),
                kind: temen_runtime::GrantKind::Module(child_eng),
            });
        }
    }
    for (name, prog) in &staged.linked_children {
        grants.push(temen_runtime::InitialGrant {
            name: name.clone(),
            kind: temen_runtime::GrantKind::LinkedProgram(std::sync::Arc::clone(prog)),
        });
    }
    // Mirror `temen-run`'s unconditional `stderr` and `jit` grants for orchestrator roots that
    // stage child modules (e.g. a system runner forwarding `stderr` to a child vat whose libc
    // imports it, or forwarding `jit` to a Stage 4 PIC child vat invoking `Jit.compile_linked`
    // such as embedded JACL REPL/config vats; `#3515` Slice 2), placed after the standard grants
    // so single-module handle indices and import probes stay unchanged.
    if !staged.children.is_empty() || !staged.linked_children.is_empty() {
        if !grants.iter().any(|g| g.name == "stderr") {
            grants.push(temen_runtime::InitialGrant {
                name: "stderr".to_string(),
                kind: temen_runtime::GrantKind::Host {
                    type_id: temen_ir::cap_id::STREAM,
                    inner_handle: temen_runtime::STD_HANDLE_STDERR,
                },
            });
        }
        if !grants.iter().any(|g| g.name == "jit") {
            grants.push(temen_runtime::InitialGrant {
                name: "jit".to_string(),
                kind: temen_runtime::GrantKind::Jit(
                    temen_runtime::JitGrantConfig::new(ONRAMP_JIT_TABLE_LOG2)
                        .with_durable_mode(temen_runtime::JitDurableMode::AssumeConfined),
                ),
            });
        }
    }

    let mut cfg = temen_runtime::RunConfig {
        caps: std::sync::Arc::new(router),
        initial_grants: grants,
        grant_aliases,
        reserved_size_log2: mem_log2.map(temen_ir::window_reserved_log2),
        declared_caps,
        ..run_config(DEFAULT_FUEL)
    };
    pb.attach_domain_control(&mut cfg);

    let import_check = match target {
        RootTarget::Standalone(_, eng) => temen_runtime::validate_imports(eng, &cfg),
        RootTarget::Linked(prog) => temen_runtime::validate_linked_imports(prog, &cfg),
    };
    if let Err(missing) = import_check {
        set_last_notes(vec![format!(
            "refused the run: no grant satisfies its import `{missing}`"
        )]);
        return Err(STATUS_UNSUPPORTED);
    }
    Ok(OnrampRuntime {
        cfg,
        pb,
        caps,
        fs: fs_handle,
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
    onramp_run_with_engine(m, eng, stdin, env, nested)
}

fn onramp_run_with_engine(
    m: &temen_ir::Module,
    eng: temen_runtime::Engine,
    stdin: &[u8],
    env: &[Vec<u8>],
    nested: bool,
) -> PbOutcome {
    set_last_notes(Vec::new());
    if onramp_check(m).is_err() {
        return PbOutcome::refused(STATUS_UNSUPPORTED);
    }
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
        crossing.extend(staged.js.iter().map(|(n, _)| n.as_str()));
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
        let Ok(root_eng) = plan::build_root_engine(&plan) else {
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
        modules: Some(module_emitter(
            leaves.clone(),
            ModuleEmitPolicy::coop(shared, false),
        )),
        linked: None,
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
                fs: Some(fs),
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
    let uses_vm_map = m.imports.is_empty()
        || m.imports
            .iter()
            .any(|im| im.name == "vm_map" || im.name == "vm_map_any");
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
        fs_handle.initial_grant("fs"),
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
    let mut cfg = temen_runtime::RunConfig {
        caps: std::sync::Arc::clone(&pb) as std::sync::Arc<dyn temen_runtime::CapHandler>,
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
            "include/temen_msg.h",
            include_str!("../playground-include/temen_msg.h"),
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
    /// Earliest pending relative timer deadline in nanoseconds when `pg_pump` yielded
    /// [`PG_TIMER`], else `None`.
    idle_timer_ns: Option<u64>,
    /// The backend exited or trapped — no further queries are possible.
    ended: bool,
    /// Live handle onto the session's `mem_fs` data dir, so [`temen_pg_snapshot`] can serialize the
    /// current database (tables, WAL, catalogs) back out for the host to persist across reloads.
    fs_snap: temen_fs::MemFsHandle,
}

/// Positive return code from [`temen_pg_open`], [`temen_pg_query`], or [`temen_pg_resume`]
/// indicating the backend is parked on a finite timer (`#2575`). Read the deadline via
/// [`temen_pg_idle_timer`], sleep in real time, call [`temen_pg_pass_time`], then
/// [`temen_pg_resume`].
pub const PG_TIMER: i32 = 1;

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
/// is `0` (`STATUS_OK`). Parked on a finite timer is [`PG_TIMER`] (`1`, `#2575`). Anything else
/// ends the session; a backend that returns has exited, as one that calls `exit` has (#2288), so
/// an ended session never reads as ready.
fn pg_pump(s: &mut PgSession) -> i32 {
    s.idle_timer_ns = None;
    let ev = s.run.pump();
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
        temen_runtime::PumpStep::Idle {
            next_deadline_ns: Some(ns),
        } => {
            s.idle_timer_ns = Some(ns);
            let _ = pg_report(PbOutcome {
                stdout,
                ..PbOutcome::refused(STATUS_OK)
            });
            PG_TIMER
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
/// Returns `0` on a ready backend, [`PG_TIMER`] (`1`) if parked on a timer, else the negative
/// `STATUS_*`. Drive with [`temen_pg_query`], end with [`temen_pg_close`].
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
        idle_timer_ns: None,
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
/// `temen_stdout_*` as a **delta** (just this query's bytes). Returns `0` on a ready backend,
/// [`PG_TIMER`] (`1`) if parked on a timer, else the negative `STATUS_*` (incl.
/// [`STATUS_UNSUPPORTED`] if no session is open or it already ended).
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

/// Relative wait deadline in nanoseconds after [`temen_pg_open`], [`temen_pg_query`], or
/// [`temen_pg_resume`] returned [`PG_TIMER`], or `-1` when no timer is pending (`#2575`).
#[no_mangle]
pub extern "C" fn temen_pg_idle_timer() -> i64 {
    // SAFETY: single-threaded wasm; shared read of the session static.
    unsafe { (*core::ptr::addr_of!(PG_SESSION)).as_ref() }
        .and_then(|s| s.idle_timer_ns)
        .map_or(-1, |ns| ns.min(i64::MAX as u64) as i64)
}

/// Advance the Postgres session's virtual clock by `ns` nanoseconds after sleeping out a
/// [`PG_TIMER`] wait (`#2575`).
#[no_mangle]
pub extern "C" fn temen_pg_pass_time(ns: u64) {
    // SAFETY: single-threaded wasm; exclusive access to the session static.
    if let Some(s) = unsafe { (*core::ptr::addr_of_mut!(PG_SESSION)).as_mut() } {
        s.idle_timer_ns = None;
        s.run.pass_time(ns);
    }
}

/// Resume pumping the Postgres session after [`temen_pg_pass_time`] (`#2575`), returning `0` on
/// prompt ready, [`PG_TIMER`] (`1`) on another timer, or negative `STATUS_*`.
#[no_mangle]
pub extern "C" fn temen_pg_resume() -> i32 {
    // SAFETY: single-threaded wasm; exclusive access to the session static.
    let session = unsafe { (*core::ptr::addr_of_mut!(PG_SESSION)).as_mut() };
    let Some(session) = session.filter(|s| !s.ended) else {
        return pg_report(PbOutcome::refused(STATUS_UNSUPPORTED));
    };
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
pub struct OnrampSession {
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
    /// The session calling convention's data-stack base (`powerbox_entry_sp`), passed to each `tick`.
    entry_sp: u64,
    tick: temen_ir::FuncIdx,
    /// The stateful host capabilities this session granted — the half of its state that is not the
    /// window (see [`OnrampCaps`]).
    caps: OnrampCaps,
    /// Optional `fs` handle when the session mounts `fs`.
    fs: Option<temen_fs::MemFsHandle>,
    /// The `Debug` string of the last frame's trap (diagnostic; `None` until a `tick` traps).
    last_trap: Option<String>,
}

/// `m` with its inline capability calls outlined: the module an interactive session runs on both tiers.
fn session_module(m: &temen_ir::Module) -> temen_ir::Module {
    let mut module = m.clone();
    temen_wasm_jit::outline_cap_calls(&mut module);
    module
}

impl OnrampSession {
    /// Open an interactive session over `m`: grant the powerbox (prefix + `display`/`keyboard`),
    /// bind its manifest import slots, and run the entry once (init) over a **live** window kept
    /// for per-frame `tick` calls. `Err(status)` if an import-bearing module lacks the manifest
    /// entry shape (fail-closed, IMPORTS.md phase 4), there is no exported `tick`, the module is
    /// outside the engine's subset, or the entry traps.
    pub fn open(m: &temen_ir::Module) -> Result<OnrampSession, i32> {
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
    ) -> Result<OnrampSession, i32> {
        Self::open_inner(m, Some((name, data)))
    }

    fn build_session(
        m: &temen_ir::Module,
        fs: Option<(String, Vec<u8>)>,
        min_len: u64,
        seed_data: bool,
    ) -> Result<OnrampSession, i32> {
        onramp_check(m).map_err(|_| STATUS_UNSUPPORTED)?;
        let module = session_module(m);
        let tick = module.resolve_export("tick").ok_or(STATUS_UNSUPPORTED)?;
        let entry_sp = temen_ir::powerbox_entry_sp(&module);
        let eng = temen_runtime::compile_bytecode(&module).map_err(|_| STATUS_UNSUPPORTED)?;
        let OnrampRuntime {
            mut cfg,
            pb,
            caps,
            fs,
        } = grant_onramp_caps_runtime(&module, &eng, &[], fs, None, &take_staged())?;
        let declared = module.memory.map_or(0, |mc| 1u64 << mc.size_log2);
        let page = temen_mem::host_page_size();
        let back = root_window(declared.max(min_len).max(page)).ok_or(STATUS_UNSUPPORTED)?;
        cfg.external_region = Some(back.clone());
        cfg.external_region_seed = seed_data;
        cfg.reserved_size_log2 = Some(temen_ir::DEFAULT_RESERVED_LOG2);
        cfg.module_digest = Some(temen_runtime::module_digest(m));
        let session =
            temen_runtime::DomainSession::new(eng, cfg).map_err(|_| STATUS_UNSUPPORTED)?;
        Ok(OnrampSession {
            module,
            session,
            back,
            pb,
            entry_sp,
            tick,
            caps,
            fs,
            last_trap: None,
        })
    }

    fn open_inner(
        m: &temen_ir::Module,
        fs: Option<(String, Vec<u8>)>,
    ) -> Result<OnrampSession, i32> {
        let mut r = Self::build_session(m, fs, 0, true)?;
        // Run the entry (func 0) once on the live window to run the C initializer. A synthesized
        // `_start` takes nothing; an entry-less session's `main` takes its data stack pointer.
        let sp = [r.entry_sp as i64];
        let takes_sp = r.module.funcs.first().is_some_and(|f| !f.params.is_empty());
        r.call(0, if takes_sp { &sp } else { &[] })
            .map_err(|_| STATUS_TRAP)?;
        Ok(r)
    }

    /// Freeze this session into a canonical **§12 artifact** — a save-state (`#1458`, `#3361`,
    /// `#3391`): delegates directly to [`temen_runtime::DomainSession::freeze_idle`], which checks
    /// `CapHandler::check_durable` (refusing WebGPU) and captures guest memory, page protections,
    /// powerbox handles, budgets, §22 JIT tables, and `TAG_HOST_CAPS` (`keyboard`, `mouse`, `fs`
    /// overlay cursors, `vm_fs`).
    pub fn freeze(
        &self,
        module: &temen_ir::Module,
    ) -> Result<Vec<u8>, temen_runtime::RuntimeSnapshotError> {
        let _ = module; // module_digest is pinned on `DomainSession` at open/thaw.
        self.session.freeze_idle()
    }

    /// Rebuild a session from a [`freeze`](Self::freeze) artifact via canonical
    /// [`temen_runtime::DomainSession::from_artifact`] (`#3361`, Invariant #15): the guest resumes
    /// at the frame it was frozen on without re-running `_start`, with its flat `root_window`
    /// mounted for emitted `wasm-JIT` frames and all host-capability states restored automatically.
    pub fn thaw(
        artifact: &[u8],
        m: &temen_ir::Module,
        fs: Option<(String, Vec<u8>)>,
    ) -> Result<OnrampSession, i32> {
        onramp_check(m).map_err(|_| STATUS_UNSUPPORTED)?;
        let art = temen_snapshot::runtime::decode_runtime_artifact(artifact)
            .map_err(|_| STATUS_UNSUPPORTED)?;
        let want_digest = temen_runtime::module_digest(m);
        if art.module_digest != want_digest {
            return Err(STATUS_UNSUPPORTED);
        }
        let module = session_module(m);
        let tick = module.resolve_export("tick").ok_or(STATUS_UNSUPPORTED)?;
        let entry_sp = temen_ir::powerbox_entry_sp(&module);
        let eng = temen_runtime::compile_bytecode(&module).map_err(|_| STATUS_UNSUPPORTED)?;
        let OnrampRuntime {
            mut cfg,
            pb,
            caps,
            fs,
        } = grant_onramp_caps_runtime(&module, &eng, &[], fs, None, &take_staged())?;
        let declared = module.memory.map_or(0, |mc| 1u64 << mc.size_log2);
        let page = temen_mem::host_page_size();
        let back =
            root_window(declared.max(art.mapped_bytes).max(page)).ok_or(STATUS_UNSUPPORTED)?;
        cfg.external_region = Some(back.clone());
        cfg.external_region_seed = false;
        cfg.reserved_size_log2 = Some(temen_ir::DEFAULT_RESERVED_LOG2);
        cfg.module_digest = Some(want_digest);
        let session = temen_runtime::DomainSession::from_artifact(eng, &art, cfg)
            .map_err(|_| STATUS_UNSUPPORTED)?;
        Ok(OnrampSession {
            module,
            session,
            back,
            pb,
            entry_sp,
            tick,
            caps,
            fs,
            last_trap: None,
        })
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
                modules: Some(module_emitter(
                    programs.clone(),
                    ModuleEmitPolicy::coop(shared, false),
                )),
                linked: None,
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

    /// Capture an [`OnrampCheckpoint`] at the current idle frame boundary via
    /// [`temen_runtime::DomainSession::capture_checkpoint`] (`#3391`), sharing the same
    /// `CapHandler::{check_durable, snapshot_host_caps}` contract as [`Self::freeze`].
    pub fn checkpoint(&self) -> Result<OnrampCheckpoint, temen_runtime::RuntimeSnapshotError> {
        Ok(OnrampCheckpoint {
            session: self.session.capture_checkpoint()?,
            streams: self.pb.snapshot_streams(),
        })
    }

    /// Rewind this session in-place to `cp` via
    /// [`temen_runtime::DomainSession::restore_checkpoint`], restoring guest memory, host
    /// capability states, fuel, passive `LiveOffer` domains, and captured streams.
    pub fn restore_checkpoint(&mut self, cp: &OnrampCheckpoint) -> bool {
        if self.session.restore_checkpoint(&cp.session).is_err() {
            return false;
        }
        self.pb.restore_streams(&cp.streams);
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

/// Stash `data` into the main `OUT` slot (readable via `temen_stdout_ptr`/`_len`).
pub(crate) fn stash_out(data: Vec<u8>) {
    // SAFETY: single-reader browser stash, matching `temen_run_onramp` / `temen_compat_run_all`.
    unsafe { stash(&mut *core::ptr::addr_of_mut!(OUT), data) };
}

/// Stash `data` into the main `ERR` slot (readable via `temen_stderr_ptr`/`_len`).
pub(crate) fn stash_err(data: Vec<u8>) {
    // SAFETY: single-reader browser stash.
    unsafe { stash(&mut *core::ptr::addr_of_mut!(ERR), data) };
}

/// Record the last execution status (`STATUS_*`) readable via `temen_status`.
pub(crate) fn set_last_status(status: i32) {
    // SAFETY: single-threaded browser wasm.
    unsafe { LAST_STATUS = status };
}

/// Record the last guest exit code readable via `temen_exit_code`.
pub(crate) fn set_last_exit_code(code: i32) {
    // SAFETY: single-threaded browser wasm.
    unsafe { EXIT_CODE = code };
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
    let prog = match cached_program(bytes) {
        Ok(p) => p,
        Err(status) => return PbOutcome::refused(status).publish(),
    };
    let Some(eng) = prog.engine() else {
        return PbOutcome::refused(STATUS_UNSUPPORTED).publish();
    };
    onramp_run_with_engine(&prog.module, eng, stdin, &run_env(), true).publish()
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
    m: std::sync::Arc<temen_ir::Module>,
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
    let m = s.prog.outlined();
    let Some(engine) = s.prog.outlined_engine() else {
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
        let digest = s.prog.outlined_digest();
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
                    rt.cfg.module_digest = Some(digest);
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
                modules: Some(module_emitter(
                    leaves.clone(),
                    ModuleEmitPolicy::coop(wc.shared, false),
                )),
                linked: None,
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
                        fs: rt.fs,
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
            modules: Some(module_emitter(
                programs.clone(),
                ModuleEmitPolicy::coop(wc.shared, false),
            )),
            linked: None,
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
            fs: rt.fs,
            programs,
            shared: wc.shared,
            emitted_wasm: std::sync::Arc::clone(&r.wasm),
            eligible: std::sync::Arc::clone(&r.eligible),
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

// === #1122 / #3362 — the cooperative SUSPEND/RESUME bash session ================================
// Single private-memory Worker driver: no session Worker blocked on a doorbell, no 40 ms control
// poll (#2765), no shared-memory allocator coupling (#2246). The run is a resumable
// [`temen_runtime::CoopPump`] that yields `BASH_COOP_IDLE` at the prompt and `BASH_COOP_TIMER`
// when parked on a timed wait (#2575), so the Worker sleeps in real wall-clock time via
// `setTimeout` and calls [`temen_bash_coop_pass_time`] before pumping again.

struct BashCoopSession {
    run: temen_runtime::CoopPump,
    posix: temen_posix::Posix,
    /// How much of the interleaved terminal transcript the embedder has drained.
    tx_off: usize,
    /// Earliest pending relative timer deadline in nanoseconds when the last pump yielded
    /// [`BASH_COOP_TIMER`], else `None`.
    idle_timer_ns: Option<u64>,
    /// `None` while the session runs; the exit code once it finished (`-2` = engine trap).
    exit: Option<i32>,
}
static mut BASH_COOP: Option<BashCoopSession> = None;

/// `temen_bash_coop_pump` results.
pub const BASH_COOP_IDLE: i32 = 0;
pub const BASH_COOP_DONE: i32 = 1;
pub const BASH_COOP_TRAP: i32 = 2;
/// All tasks are parked and at least one carries a finite timeout (`temen_bash_coop_idle_timer`).
pub const BASH_COOP_TIMER: i32 = 3;

/// Open an interactive `bash -i` session on the suspend/resume driver over `[mod_ptr, mod_len)`
/// with the `/bin` registry blob `[bins_ptr, bins_len)`. Returns `0`, or `-1` for a module that
/// doesn't decode / isn't bash-shaped, `-2` if scheduling trapped. Idempotent: closes any prior
/// session. Nothing runs yet — call `temen_bash_coop_pump` to reach the first prompt.
#[no_mangle]
pub extern "C" fn temen_bash_coop_open(
    mod_ptr: *const u8,
    mod_len: usize,
    bins_ptr: *const u8,
    bins_len: usize,
) -> i32 {
    par_install_panic_capture();
    bash_coop_close();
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
            idle_timer_ns: None,
            exit: None,
        });
    }
    0
}

/// Pump the session: run until every task is parked on terminal input (`BASH_COOP_IDLE`), parked
/// with a finite timer deadline (`BASH_COOP_TIMER` — read [`temen_bash_coop_idle_timer`], sleep,
/// then call [`temen_bash_coop_pass_time`] and pump again, `#2575`), the shell exited
/// (`BASH_COOP_DONE` — read [`temen_bash_coop_exit`]), or the engine trapped (`BASH_COOP_TRAP`).
/// Returns `-1` with no live session.
#[no_mangle]
pub extern "C" fn temen_bash_coop_pump() -> i32 {
    // SAFETY: single-threaded access to the session statics.
    let Some(s) = (unsafe { (*core::ptr::addr_of_mut!(BASH_COOP)).as_mut() }) else {
        return -1;
    };
    if s.exit.is_some() {
        return BASH_COOP_DONE;
    }
    s.idle_timer_ns = None;
    match s.run.pump() {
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
        temen_runtime::PumpStep::Idle {
            next_deadline_ns: Some(ns),
        } => {
            s.idle_timer_ns = Some(ns);
            BASH_COOP_TIMER
        }
        _ => BASH_COOP_IDLE,
    }
}

/// Relative wait deadline in nanoseconds after `temen_bash_coop_pump` returned
/// [`BASH_COOP_TIMER`], or `-1` when no timer is pending (`#2575`).
#[no_mangle]
pub extern "C" fn temen_bash_coop_idle_timer() -> i64 {
    // SAFETY: single-threaded access to the session statics.
    unsafe { (*core::ptr::addr_of!(BASH_COOP)).as_ref() }
        .and_then(|s| s.idle_timer_ns)
        .map_or(-1, |ns| ns.min(i64::MAX as u64) as i64)
}

/// Advance the bash session's virtual clock by `ns` nanoseconds after sleeping out a
/// [`BASH_COOP_TIMER`] wait (`#2575`), waking any timed waits whose deadline elapsed.
#[no_mangle]
pub extern "C" fn temen_bash_coop_pass_time(ns: u64) {
    // SAFETY: single-threaded access to the session statics.
    if let Some(s) = unsafe { (*core::ptr::addr_of_mut!(BASH_COOP)).as_mut() } {
        s.idle_timer_ns = None;
        s.run.pass_time(ns);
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
fn bash_coop_close() {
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

/// Link a program unit against the **resident** library `handle` ([`temen_link_lib_open`]) and
/// stash the linked program's IR text (`temen_stdout_ptr`/`_len`) with both units' merged debug
/// info (#1392). Returns 0 on success, else a negative `STATUS_*` ([`STATUS_UNSUPPORTED`] for an
/// unknown or closed handle).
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

/// Link a program unit against several resident libraries (#1408) and stash the linked module's
/// `temen-encode` bytes (`temen_stdout_ptr`/`_len`) — see [`temen_link_run_libs`] for the handle
/// list.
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

type StagedChild = (
    String,
    std::sync::Arc<temen_ir::Module>,
    bool,
    Option<[u8; 32]>,
);

/// What an embedder grants the next on-ramp open on its thread beyond the on-ramp powerbox
/// ([`grant_onramp_caps`]). The open takes it ([`take_staged`]), so it serves that run alone.
#[derive(Default)]
struct Staged {
    /// #2219, #2579 — modules, each granted as a `Module` under its name: a card's
    /// `//// child: NAME.c` programs ([`temen_link_child_libs`]), or an embedder's child images
    /// ([`temen_onramp_stage_module`]).
    children: Vec<StagedChild>,
    /// #3515 — compile-once Stage 4 PIC shared libraries (`.temeno` units staged via
    /// [`temen_onramp_stage_pic_lib`]), dynamically linked into PIC root and child modules.
    pic_libs: Vec<temen_runtime::CompiledLibrary>,
    /// #3515 — Stage 4 PIC child programs dynamically linked against [`Self::pic_libs`],
    /// granted via [`temen_runtime::GrantKind::LinkedProgram`].
    linked_children: Vec<(String, std::sync::Arc<temen_runtime::LinkedProgram>)>,
    /// #2579 — the `"budget"` a spawn pays from, as `[fuel, mem, spawn]` ceilings
    /// ([`temen_onramp_stage_budget`]). Without one, a guest that spawns detached gets one window
    /// of `mem` ([`Host::grant_detached_spawn_caps`]).
    budget: Option<[i64; 3]>,
    /// #2579 / #3593 — JS capabilities, answered inside the call ([`temen_onramp_stage_js_cap`] /
    /// [`temen_onramp_stage_js_cap_msg`]); slot `i` is the `i`-th, with optional `<slot>.msg`
    /// `SharedRegion` size in bytes (`0` = plain `GuestMem`-backed JS capability).
    js: Vec<(String, u64)>,
    /// #3515 — optional virtual window size override (`RunConfig::memory_size_log2`), staged via
    /// [`temen_onramp_stage_memory_log2`] for root guests that map shared regions above their
    /// declared `memory` size (zero eager allocation on `Region::Sparse`).
    memory_size_log2: Option<u8>,
}

/// `#3589`: domain-separated content digest for an `outline_cap_calls`-transformed module derived
/// directly from its raw wire digest (`~1.5 ms` BLAKE3 on wire bytes instead of `~140 ms`
/// re-encoding the decoded `Module` AST). Safe because `outline_cap_calls` is deterministic per
/// build and [`temen_wasm_cache_version`] invalidates persistent caches across builds.
fn outlined_wire_digest(wire_digest: [u8; 32]) -> [u8; 32] {
    let mut buf = [0u8; 50];
    buf[..18].copy_from_slice(b"temen-outlined-v1\0");
    buf[18..].copy_from_slice(&wire_digest);
    temen_encode::digest256(&buf)
}

thread_local! {
    static STAGED: std::cell::RefCell<Staged> = std::cell::RefCell::new(Staged::default());
    /// #3515 — compile-once cache of Stage 4 PIC `.temeno` libraries keyed by BLAKE3 wire digest,
    /// so shared libraries decode and compile to bytecode once across child vats and repeat opens.
    static PIC_LIB_CACHE: std::cell::RefCell<
        std::collections::HashMap<[u8; 32], temen_runtime::CompiledLibrary>,
    > = std::cell::RefCell::new(std::collections::HashMap::new());
}

/// Compile a Stage 4 PIC wire unit (`.temeno` or PIC `.temen`) to bytecode once, caching by
/// wire digest (`#3515`).
fn compile_pic_lib_cached(bytes: &[u8]) -> Result<temen_runtime::CompiledLibrary, i32> {
    let digest = temen_encode::digest256(bytes);
    if let Some(cached) = PIC_LIB_CACHE.with(|c| c.borrow().get(&digest).cloned()) {
        return Ok(cached);
    }
    let compiled = temen_runtime::compile_library_from_wire_bytecode(std::sync::Arc::from(bytes))
        .map_err(|e| match e {
        temen_runtime::BuildError::Decode(_) => STATUS_DECODE_ERR,
        _ => STATUS_VERIFY_ERR,
    })?;
    PIC_LIB_CACHE.with(|c| {
        c.borrow_mut().insert(digest, compiled.clone());
    });
    Ok(compiled)
}

/// Dynamically link a Stage 4 PIC program unit against the transitive subset of `available`
/// compile-once libraries that satisfy its symbol dependencies (`#3515`).
/// When `entry_by_name` is true (root open), resolves `_start` if exported and otherwise enters
/// `(lib 0, func 0)`; when false (staged §14 child), enters `(lib 0, func 0)` directly.
fn select_and_link_pic(
    prog_bytes: &[u8],
    available: &[temen_runtime::CompiledLibrary],
    entry_by_name: bool,
) -> Result<temen_runtime::LinkedProgram, i32> {
    let prog_lib = compile_pic_lib_cached(prog_bytes)?;
    let (mut provided, mut pending) = prog_lib.symbol_summary();
    pending.retain(|s| !provided.contains(s));

    let summaries: Vec<_> = available.iter().map(|l| l.symbol_summary()).collect();
    let mut picked = vec![false; available.len()];
    let mut selected = vec![prog_lib];
    loop {
        let mut progress = false;
        for (i, (exports, needed)) in summaries.iter().enumerate() {
            if picked[i] {
                continue;
            }
            if pending.iter().any(|sym| exports.contains(sym)) {
                picked[i] = true;
                selected.push(available[i].clone());
                for sym in exports {
                    provided.insert(sym.clone());
                }
                for sym in needed {
                    if !provided.contains(sym) {
                        pending.insert(sym.clone());
                    }
                }
                pending.retain(|s| !provided.contains(s));
                progress = true;
            }
        }
        if !progress || pending.is_empty() {
            break;
        }
    }
    let entry_sym = if entry_by_name {
        selected[0].export_func("_start").map(|_| "_start")
    } else {
        None
    };
    temen_runtime::link_libraries(&selected, entry_sym).map_err(|_| STATUS_VERIFY_ERR)
}

/// Take what is staged for this open, leaving nothing for the next.
fn take_staged() -> Staged {
    STAGED.with(|s| std::mem::take(&mut *s.borrow_mut()))
}

/// Hold `module` for the next on-ramp run on this thread, which grants it as a `Module` named `name`
/// (#2219): how a card's `//// child: NAME.c` program reaches its parent. Public so a native test
/// stages a card's child as the page does.
pub fn stage_child_program(name: &str, module: temen_ir::Module) {
    STAGED.with(|s| {
        s.borrow_mut()
            .children
            .push((name.to_string(), std::sync::Arc::new(module), false, None))
    });
}

/// #3515 — stage a compile-once Stage 4 PIC shared library (`.temeno` wire bytes at
/// `[wire_ptr, wire_len)`) for the next on-ramp open on this thread. Libraries are cached by wire
/// digest so shared `.temeno` units compile once across all PIC root and child modules in a run.
/// Stage libraries before calling [`temen_onramp_stage_module`] or [`temen_coop_open`].
/// Returns `0`, or a negative `STATUS_*` on decode/verify error.
#[no_mangle]
pub extern "C" fn temen_onramp_stage_pic_lib(wire_ptr: *const u8, wire_len: usize) -> i32 {
    let bytes = link_slice(wire_ptr, wire_len);
    match compile_pic_lib_cached(bytes) {
        Ok(lib) => {
            STAGED.with(|s| s.borrow_mut().pic_libs.push(lib));
            0
        }
        Err(status) => -status,
    }
}

fn module_needs_pic_lib(m: &temen_ir::Module, pic_libs: &[temen_runtime::CompiledLibrary]) -> bool {
    !pic_libs.is_empty()
        && m.imports.iter().any(|im| {
            matches!(im.shape, temen_ir::ImportShape::Func(_))
                && pic_libs.iter().any(|l| l.export_func(&im.name).is_some())
        })
}

/// #2579, #3515 — stage the encoded module at `[mod_ptr, mod_len)` for the next on-ramp open on
/// this thread, which grants it as a `Module` (or Stage 4 PIC `LinkedProgram` when it is an object
/// unit or links against libraries staged via [`temen_onramp_stage_pic_lib`]) named
/// `[name_ptr, name_len)`: a child image the guest spawns by name, as a native host's
/// `grant_module` / `grant_linked_program` + `register_cap_name` give it. Returns `0`, or a
/// negative `STATUS_*` for a name that is not UTF-8 or a module that does not decode, verify, or
/// link.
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
    let bytes = link_slice(mod_ptr, mod_len);
    let pic_libs = STAGED.with(|s| s.borrow().pic_libs.clone());
    if !temen_encode::is_object_wire(bytes) {
        if let Ok(mut m) = temen_encode::decode_module(bytes) {
            if !module_needs_pic_lib(&m, &pic_libs) && temen_verify::verify_module(&m).is_ok() {
                // #889 / #3534: outline inline cap/import/scheduler ops into tiny bounceable
                // wrappers so a child's hot server/event loop stays emitted on the wasm-JIT tier
                // (matching root modules).
                temen_wasm_jit::outline_cap_calls(&mut m);
                let digest = if temen_ir::uses_freeze(&m) {
                    temen_runtime::module_digest(&m)
                } else {
                    outlined_wire_digest(temen_encode::digest256(bytes))
                };
                STAGED.with(|s| {
                    s.borrow_mut().children.push((
                        name.to_string(),
                        std::sync::Arc::new(m),
                        true,
                        Some(digest),
                    ));
                });
                return 0;
            }
        } else if pic_libs.is_empty() {
            return -STATUS_DECODE_ERR;
        }
    }
    match select_and_link_pic(bytes, &pic_libs, false) {
        Ok(linked) => {
            STAGED.with(|s| {
                s.borrow_mut()
                    .linked_children
                    .push((name.to_string(), std::sync::Arc::new(linked)));
            });
            0
        }
        Err(status) => -status,
    }
}

/// #2579 — stage the `"budget"` the next on-ramp open on this thread grants: a node with these
/// `fuel`, `mem` and `spawn` ceilings (`-1` = none of its own, [`Host::grant_budget`]), which a
/// guest's spawn pays from. It replaces the one window of `mem` a detached spawner gets by default.
#[no_mangle]
pub extern "C" fn temen_onramp_stage_budget(fuel: i64, mem: i64, spawn: i64) {
    STAGED.with(|s| s.borrow_mut().budget = Some([fuel, mem, spawn]));
}

/// #3515 — stage an optional virtual window size override (`RunConfig::memory_size_log2`) for the
/// next cooperative on-ramp open on this thread. `log2 <= 0` clears the override; `1..=48` raises
/// the root window ceiling to at least `1 << log2` (zero eager allocation under `COOP_NO_REGIONS`
/// / `Region::Sparse`). Returns `0` on success or `-1` if out of range.
#[no_mangle]
pub extern "C" fn temen_onramp_stage_memory_log2(log2: i32) -> i32 {
    if log2 <= 0 {
        STAGED.with(|s| s.borrow_mut().memory_size_log2 = None);
        return 0;
    }
    if log2 > 48 {
        return -1;
    }
    STAGED.with(|s| s.borrow_mut().memory_size_log2 = Some(log2 as u8));
    0
}

fn stage_js_cap_inner(name_ptr: *const u8, name_len: usize, msg_size: u64) -> i32 {
    let Ok(name) = core::str::from_utf8(link_slice(name_ptr, name_len)) else {
        return -1;
    };
    STAGED.with(|s| {
        let js = &mut s.borrow_mut().js;
        if name.is_empty() || js.iter().any(|(n, _)| n == name) {
            return -1;
        }
        js.push((name.to_string(), msg_size));
        (js.len() - 1) as i32
    })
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
    stage_js_cap_inner(name_ptr, name_len, 0)
}

/// #3593 — like [`temen_onramp_stage_js_cap`], but installs a Universal B (`#2962`, `#3570`)
/// capability paired with a writable `<name>.msg` `SharedRegion` of `msg_size` bytes (must be a
/// non-zero multiple of 4096). Inside `js_cap_call`, [`jspb::temen_jspb_read`] and
/// [`jspb::temen_jspb_write`] access that `<name>.msg` region (bounds-checked, never touching
/// `GuestMem`), and re-grants to child domains or fork twins automatically mint isolated per-child
/// `<name>.msg` regions. Returns the slot index or `-1` on invalid arguments / duplicate name.
#[no_mangle]
pub extern "C" fn temen_onramp_stage_js_cap_msg(
    name_ptr: *const u8,
    name_len: usize,
    msg_size: u32,
) -> i32 {
    if msg_size == 0 || !msg_size.is_multiple_of(4096) {
        return -1;
    }
    stage_js_cap_inner(name_ptr, name_len, u64::from(msg_size))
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
    let ref_syms = program.funcs.iter().flat_map(|f| {
        f.iter_insts().filter_map(move |i| match i {
            temen_ir::Inst::RefSym { name } => core::str::from_utf8(f.sym(*name)).ok(),
            _ => None,
        })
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

/// Publish a freshly presented `display` frame into the exported `FB`/`FB_W`/`FB_H` slots.
pub(crate) fn publish_framebuffer(frame: Frame) {
    // SAFETY: single-threaded browser wasm; read back only through `temen_framebuffer_*`.
    unsafe {
        stash(&mut *core::ptr::addr_of_mut!(FB), frame.rgba);
        FB_W = frame.width;
        FB_H = frame.height;
    }
}

/// Clear the exported framebuffer dimensions before a DAP request so the caller can tell whether
/// that step/continue presented a new `display` frame.
pub(crate) fn clear_framebuffer() {
    // SAFETY: single-threaded browser wasm.
    unsafe {
        FB_W = 0;
        FB_H = 0;
    }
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

/// The live per-frame [`OnrampSession`] (interactive/graphical guests: bounce, Doom, Uxn, WebGPU).
/// `None` until [`temen_onramp_open`]; single-threaded wasm, so a plain static is sound.
static mut SESSION: Option<OnrampSession> = None;

/// Make `s` the open session, or close it with `None`. A frame of the session it replaces that is
/// still in flight goes first: its run holds that session's window and powerbox, and its end would
/// hand them to whichever session is open then.
fn set_session(s: Option<OnrampSession>) {
    // SAFETY: single-threaded wasm; exclusive access to the coop and session statics.
    unsafe {
        if (*core::ptr::addr_of!(COOP_RUN))
            .as_ref()
            .is_some_and(|c| c.owner.is_reactor())
        {
            close_coop_session();
        }
        *core::ptr::addr_of_mut!(SESSION) = s;
    }
}

/// Open a per-frame interactive [`OnrampSession`] over the module at `[mod_ptr, mod_len)` (an
/// interactive guest exporting `tick`): decode, grant the powerbox, run `_start`. Returns `0` on
/// success, else a negative `STATUS_*`; also sets [`LAST_STATUS`]. Replaces any prior session.
/// Start each frame with [`temen_onramp_frame_begin`] and pump it (`web/session.js`), feed input
/// with [`temen_onramp_key`], and read each frame via `temen_framebuffer_*`; close with
/// [`temen_onramp_close`].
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
    match OnrampSession::open(&m) {
        Ok(r) => {
            set_session(Some(r));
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
/// call and frees them after (the file bytes are copied into the session's `fs` server). Returns `0`
/// on success, else a negative `STATUS_*`; also sets [`LAST_STATUS`]. Replaces any prior session.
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
    match OnrampSession::open_with_fs(&m, name, data.to_vec()) {
        Ok(r) => {
            set_session(Some(r));
            set(STATUS_OK);
            0
        }
        Err(status) => {
            set(status);
            -status
        }
    }
}

/// Start the open session's next frame (#1414 S4-4): a pump run of the guest's `tick` over its live
/// window, which the caller pumps to its end with the `temen_coop_*` session — `driveCoopTierupRun`
/// in the browser. With `jit`, `tick` is offered whole to the emitted tier over a `shared` memory or
/// not; a `tick` the emitter declines runs interpreted, as every frame without `jit` does. When the
/// run ends, the frame's status (`0` = keep going, [`STATUS_EXIT`] = the guest exited, else a trap)
/// is [`temen_status`], the frame it presented is in the `temen_framebuffer_*` slots and what it
/// wrote in `temen_stdout_*`, as after any run, and the session has its window and powerbox back.
/// Returns `0` with the run armed, else a negative `STATUS_*`: no session is open, or a frame of it
/// could not start.
#[no_mangle]
pub extern "C" fn temen_onramp_frame_begin(jit: i32, shared: i32) -> i32 {
    let set = |s: i32| unsafe { LAST_STATUS = s };
    close_coop_session();
    // SAFETY: single-threaded wasm; exclusive access to the session for this call.
    let Some(session) = (unsafe { (*core::ptr::addr_of_mut!(SESSION)).as_mut() }) else {
        set(STATUS_UNSUPPORTED);
        return -STATUS_UNSUPPORTED;
    };
    match session.begin_frame((jit != 0).then_some(shared != 0)) {
        Ok((run, programs)) => {
            install_coop_session(CoopTierupRun {
                owner: Owner::Reactor(session.back.clone()),
                pb: Some(std::sync::Arc::clone(&session.pb)),
                fs: session.fs.clone(),
                programs,
                shared: shared != 0,
                frame: session.caps.frame.clone(),
                ..CoopTierupRun::over(run)
            });
            set(STATUS_OK);
            0
        }
        Err(t) => {
            session.last_trap = Some(format!("{t:?}"));
            set(STATUS_TRAP);
            -STATUS_TRAP
        }
    }
}

/// Enqueue a key event for the open session's guest to `poll` next frame (`pressed`: 1 = down,
/// 0 = up; `keycode`: the platform key id, e.g. a JS `keyCode`). No-op if no session is open.
#[no_mangle]
pub extern "C" fn temen_onramp_key(keycode: i32, pressed: i32) {
    // SAFETY: single-threaded wasm; shared read of the session's key queue.
    if let Some(session) = unsafe { (*core::ptr::addr_of!(SESSION)).as_ref() } {
        session.push_key(keycode, pressed);
    }
}

/// Enqueue a mouse event for the open session's guest to `poll` next frame (`kind` 0 = pointer, 1 =
/// wheel; `payload` per [`MouseQueue`]). No-op if no session is open.
#[no_mangle]
pub extern "C" fn temen_onramp_mouse(kind: i32, payload: i32) {
    // SAFETY: single-threaded wasm; shared read of the session's mouse queue.
    if let Some(session) = unsafe { (*core::ptr::addr_of!(SESSION)).as_ref() } {
        session.push_mouse(kind, payload);
    }
}

/// Close the open session, freeing its instance. Idempotent.
#[no_mangle]
pub extern "C" fn temen_onramp_close() {
    set_session(None);
}

// ---- frame-boundary timeline: unified `CheckpointLadder<OnrampCheckpoint>` (`#1457`, `#3391`) ----

/// The live frame timeline, or `None` when nothing is being recorded (single-threaded wasm ⇒ a
/// plain static, like `SESSION` beside it).
static mut TIMELINE: Option<FrameTimeline> = None;

/// Run `f` against the live timeline and session, or return `-1` if either is missing.
fn with_timeline(f: impl FnOnce(&mut FrameTimeline, &mut OnrampSession) -> i32) -> i32 {
    // SAFETY: single-threaded wasm; exclusive access to the timeline and session for this call.
    let Some(t) = (unsafe { (*core::ptr::addr_of_mut!(TIMELINE)).as_mut() }) else {
        return -1;
    };
    match unsafe { (*core::ptr::addr_of_mut!(SESSION)).as_mut() } {
        Some(s) => f(t, s),
        None => -1,
    }
}

/// Start recording the open session from tick 0.
///
/// `stride` is how often a keyframe is taken, `ring` how many are held, and `budget_bytes` a ceiling
/// on their total size — a rung costs a window image, which is a few KiB for `bounce` and 16 MiB for
/// Doom, so a count alone is not a memory bound. `0` for `budget_bytes` means no ceiling. Tick 0 is
/// pinned inside the ring, so the start of a run stays reachable however long it goes on.
#[no_mangle]
pub extern "C" fn temen_onramp_timeline_open(stride: i32, ring: i32, budget_bytes: i32) -> i32 {
    let t = FrameTimeline::new(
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
    // SAFETY: single-threaded wasm; shared read of the session for this call.
    let Some(session) = (unsafe { (*core::ptr::addr_of!(SESSION)).as_ref() }) else {
        set(STATUS_UNSUPPORTED);
        return 0;
    };
    let artifact = match session.freeze(&m) {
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

/// Pointer to the artifact from the most recent [`temen_onramp_freeze`] (which returns its length;
/// valid until the next freeze; cdylib-managed — do not free).
#[no_mangle]
pub extern "C" fn temen_onramp_artifact_ptr() -> *const u8 {
    unsafe { (*core::ptr::addr_of!(ARTIFACT)).0 }
}

/// Open a session from a [`temen_onramp_freeze`] artifact instead of from `_start`: the guest comes
/// back at the frame it was frozen on, and its next frame, on either tier, is the frame that would
/// have come next. Returns `0` on success, else a negative `STATUS_*`; also sets [`temen_status`].
/// Replaces any prior session.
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
    match OnrampSession::thaw(artifact, &m, fs) {
        Ok(r) => {
            set_session(Some(r));
            set(STATUS_OK);
            0
        }
        Err(status) => {
            set(status);
            -status
        }
    }
}

/// Diagnostic: stash the open session's last-trap `Debug` string into [`OUT`] and return its length
/// (`0` if no session / no trap). Read the bytes via [`temen_stdout_ptr`]. Lets the page surface *why* a
/// frame `tick` trapped (the `Trap` variant), not just the `STATUS_TRAP` code.
#[no_mangle]
pub extern "C" fn temen_onramp_trap_len() -> usize {
    // SAFETY: single-threaded wasm; shared read of the session.
    let s = unsafe { (*core::ptr::addr_of!(SESSION)).as_ref() }.map_or("", |r| r.last_trap());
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
fn parse_and_encode(src_ptr: *const u8, src_len: usize, as_unit: bool) -> i32 {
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
    if as_unit {
        if let Err(e) = temen_verify::verify_link_unit_module(&m) {
            return put(0, format!("verify error: {e:?}").into_bytes());
        }
        put(1, temen_encode::encode_unit(&m))
    } else {
        if let Err(e) = temen_verify::verify_module(&m) {
            return put(0, format!("verify error: {e:?}").into_bytes());
        }
        put(1, temen_encode::encode_module(&m))
    }
}

#[no_mangle]
pub extern "C" fn temen_parse(src_ptr: *const u8, src_len: usize) -> i32 {
    parse_and_encode(src_ptr, src_len, false)
}

/// Like [`temen_parse`], but verifies and encodes a Stage 4 PIC object-dialect link unit
/// (`.temeno`) that may contain unlinked `data.self` / `call.sym` instructions (`#3515`).
#[no_mangle]
pub extern "C" fn temen_parse_unit(src_ptr: *const u8, src_len: usize) -> i32 {
    parse_and_encode(src_ptr, src_len, true)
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

// DAP (`temen_dap_*`) and W3 memory profiling (`temen_mem_profile*`) live in `src/dap.rs` and
// `src/mem_profile.rs` (#3361).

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

/// #3547: byte offset of the env cell's cooperative freeze state word (`i32`: `0=none, 1=unwinding, 2=overflow`).
#[no_mangle]
pub extern "C" fn temen_wasmjit_freeze_state_off() -> usize {
    temen_wasm_jit::ENV_FREEZE_STATE_OFF
}

/// #3547: byte offset of the env cell's cooperative freeze buffer cursor (`i32` byte offset in linear memory).
#[no_mangle]
pub extern "C" fn temen_wasmjit_freeze_cur_off() -> usize {
    temen_wasm_jit::ENV_FREEZE_CUR_OFF
}

/// #3547: byte offset of the env cell's cooperative freeze buffer end (`i32` byte offset in linear memory).
#[no_mangle]
pub extern "C" fn temen_wasmjit_freeze_end_off() -> usize {
    temen_wasm_jit::ENV_FREEZE_END_OFF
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
    let m = match temen_encode::decode_module(bytes) {
        Ok(m) => m,
        Err(_) => {
            set(STATUS_DECODE_ERR);
            return STATUS_DECODE_ERR;
        }
    };
    if temen_verify::verify_module(&m).is_err() {
        set(STATUS_VERIFY_ERR);
        return STATUS_VERIFY_ERR;
    }
    let size_log2 = match m.memory.as_ref() {
        Some(mc) => mc.size_log2,
        None => {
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
    let m = match temen_encode::decode_module(bytes) {
        Ok(m) => m,
        Err(_) => {
            set(STATUS_DECODE_ERR);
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

/// Build a `temen-runtime::JitWasmEmitter` for a `vm_jit_*`-importing guest (#835/#846/#1296):
/// emits a validated unit whole-module in Model B2 shape against the invoking domain's
/// `(win_log2, table_log2)` (falling back to the root defaults when `None`).
fn runtime_unit_emitter(
    shared: bool,
    win_log2: u8,
    table_log2: u8,
) -> temen_runtime::JitWasmEmitter {
    std::sync::Arc::new(
        move |m0: &temen_ir::Module,
              ref_slots: Option<&[u32]>,
              geom: temen_runtime::JitEmitGeometry| {
            let eff_win = geom.win_log2.unwrap_or(win_log2);
            let eff_table = geom.table_log2.filter(|&l| l > 0).unwrap_or(table_log2);
            let mut m = m0.clone();
            if let Some(mc) = m.memory.as_mut() {
                mc.size_log2 = mc.size_log2.max(eff_win);
            }
            temen_wasm_jit::compile_module_b2_with_ref_slots(
                &m,
                shared,
                eff_table as u32,
                ref_slots,
            )
            .ok()
            .map(std::sync::Arc::from)
        },
    )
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
    /// Borrowed from `SESSION` (`temen_onramp_frame_begin`).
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
        param_types: Vec<u8>,
        result_types: Vec<u8>,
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

/// One instantiated Stage 4 PIC library inside a [`LinkedProgramEmit`] (`#3515` Slice 2).
pub(crate) struct LinkedPicLibInst {
    key: EmitKey,
    lib: std::sync::Arc<temen_wasm_jit::PicWasmLib>,
    got: Box<[u64]>,
    fbase: u32,
    nfuncs: u32,
}

/// Emitted Stage 4 PIC linked program bundle for one cooperative `module` index (`#3515` Slice 2):
/// per-library compile-once PIC wasm + per-domain linear-memory GOTs + batched B2 bounce shims.
pub(crate) struct LinkedProgramEmit {
    table_size: u32,
    libs: Vec<LinkedPicLibInst>,
    shims_wasm: std::sync::Arc<[u8]>,
    /// Per global dispatch slot `0..total_funcs`: `(param_type_codes, result_type_codes)` using
    /// `scalar_type_code` (`0=i32, 1=i64, 2=f32, 3=f64`).
    slot_types: Vec<(Vec<u8>, Vec<u8>)>,
    parks: bool,
}

/// Stage 4 PIC linked programs emitted during a cooperative session, keyed by `module` index.
pub(crate) type LinkedPrograms = std::sync::Arc<
    std::sync::Mutex<std::collections::HashMap<u32, std::sync::Arc<LinkedProgramEmit>>>,
>;

/// The live cooperative tier-up session — `temen_runtime::CoopPump` plus the host-facing
/// operand/capture state.
struct CoopTierupRun {
    run: temen_runtime::CoopPump,
    owner: Owner,
    /// Captured stdout/stderr/exit powerbox (`None` for nimony builds, which use `nim.posix`).
    pb: Option<std::sync::Arc<temen_runtime::StdPowerbox>>,
    /// Live `fs` handle for [`temen_coop_fs_image`].
    fs: Option<temen_fs::MemFsHandle>,
    /// #1896/#1954/#2248 — the programs this run emitted besides its own region emit, by program.
    programs: Programs,
    /// #3515 Slice 2 — Stage 4 PIC linked programs emitted by this run, by program index.
    linked_programs: LinkedPrograms,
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
    eligible: std::sync::Arc<[bool]>,
    sigs: Vec<(Vec<temen_ir::ValType>, Vec<temen_ir::ValType>)>,
    shim_wasm: Vec<u8>,
    shims_bundle: Vec<u8>,
    jit_wasm_by_handle: Option<std::sync::Arc<[u8]>>,
    pending_bounce_trap: Option<temen_kernel::Trap>,
    jit_fault: Option<u64>,
    entry_ret_ty: Option<temen_ir::ValType>,
    value: i64,
    frame: std::sync::Arc<std::sync::Mutex<Option<Frame>>>,
    paged: bool,
    pagestate_ptr: *const u8,
    pagestate_len: usize,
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

type SlotTypes = std::sync::Arc<[(Vec<u8>, Vec<u8>)]>;

/// A program the run emitted: its wasm, its key, and optional per-function scalar type codes
/// (`0=i32, 1=i64, 2=f32, 3=f64`) when non-`i64` scalar signatures are eligible (`#3534`).
#[derive(Clone)]
pub(crate) struct Emitted {
    wasm: std::sync::Arc<[u8]>,
    key: EmitKey,
    slot_types: Option<SlotTypes>,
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
            // #3446: every emitted wasm leaf uses the unified SoftMMU PTE table.
            let key = EmitKey {
                digest: o.digest,
                entry: o.entry,
                leaf: true,
                parks: o.parks,
                paged: true,
                shared,
            };
            let wasm = emitted()
                .get_or_insert_with(Default::default)
                .get(key, || {
                    let mut gate_key = [0u8; 35];
                    gate_key[0] = 3;
                    gate_key[1..33].copy_from_slice(&o.digest);
                    gate_key[33] = u8::from(shared);
                    gate_key[34] = (o.entry & 0xff) as u8;
                    let _emit_guard = acquire_emit_gate(gate_key);
                    emit_leaf(o, shared)
                })?;
            Some(Emitted {
                wasm,
                key,
                slot_types: None,
            })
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
    let shape = match o.parks {
        true => temen_wasm_jit::Shape::Leaf { entry: o.entry },
        false => temen_wasm_jit::Shape::Batch { entry: o.entry },
    };
    if !temen_wasm_jit::can_drive_wasm(o.image, shape) {
        return None;
    }
    EMITS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let page_log2 = temen_mem::host_page_size().trailing_zeros() as u8;
    let (wasm, _emitted) =
        temen_wasm_jit::compile_module_reactor_paged(o.image, o.entry, shared, page_log2).ok()?;
    Some(wasm.into())
}

impl CoopTierupRun {
    /// #2557 / #2838: whether the page owes the answer to a declared cap call or a pending WebGPU
    /// `mapAsync` readback.
    fn owes(&self) -> bool {
        let declared = self.hub.as_ref().is_some_and(|h| h.has_pending());
        #[cfg(target_arch = "wasm32")]
        let webgpu = has_pending_webgpu_waiters();
        #[cfg(not(target_arch = "wasm32"))]
        let webgpu = false;
        declared || webgpu
    }

    fn over(run: temen_runtime::CoopPump) -> Self {
        CoopTierupRun {
            run,
            owner: Owner::Own(None),
            pb: None,
            fs: None,
            programs: Programs::default(),
            linked_programs: LinkedPrograms::default(),
            pending: None,
            caps: Vec::new(),
            hub: None,
            shared: false,
            finalized: false,
            emitted_wasm: std::sync::Arc::from([]),
            eligible: std::sync::Arc::from([]),
            sigs: Vec::new(),
            shim_wasm: Vec::new(),
            shims_bundle: Vec::new(),
            jit_wasm_by_handle: None,
            pending_bounce_trap: None,
            jit_fault: None,
            entry_ret_ty: None,
            value: 0,
            frame: std::sync::Arc::new(std::sync::Mutex::new(None)),
            paged: false,
            pagestate_ptr: core::ptr::null(),
            pagestate_len: 0,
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

    fn linked_program(&self, module: u32) -> Option<std::sync::Arc<LinkedProgramEmit>> {
        self.linked_programs.lock().ok()?.get(&module).cloned()
    }

    /// #2910: page-checked mode of the active pending event (never stale across event transitions).
    fn event_paged(&self) -> bool {
        match &self.pending {
            Some(Pending::TierUp { module, .. } | Pending::Resume { module, .. }) => {
                if self.linked_program(*module).is_some() {
                    return true;
                }
                self.program(*module).map_or(self.paged, |p| p.key.paged)
            }
            Some(Pending::JitInvoke { .. }) => self.paged,
            None => {
                self.linked_program(0).is_some()
                    || self.program(0).map_or(self.paged, |p| p.key.paged)
            }
        }
    }

    /// #1009 / #3446 / #3499: refresh the SoftMMU `u32` PTE table iff the pending window's page map
    /// changed, reading `BytecodeMem::live_pagestate()` directly (O(1) in-place table, zero rebuild).
    fn sync_pagestate(&mut self) {
        let env = self.run.active_domain_id();
        let ver = self.run.mem_map_version();
        if ver != self.pagestate_version || env != self.pagestate_env {
            let (ptr, len, cover) =
                self.run
                    .mem_live_pagestate()
                    .unwrap_or((core::ptr::null(), 0, 0));
            self.pagestate_ptr = ptr;
            self.pagestate_len = len;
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
                // SAFETY: single-threaded wasm; `set_session` closes any live session frame first.
                if let Some(r) = unsafe { (*core::ptr::addr_of_mut!(SESSION)).as_mut() } {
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
        program_emit(std::sync::Arc::clone(&self.eligible), self.paged, false)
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
        *self.outlined_digest.get_or_init(|| {
            if temen_ir::uses_freeze(&self.module) {
                temen_runtime::module_digest(&self.outlined())
            } else {
                outlined_wire_digest(self.digest)
            }
        })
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
    freezable: bool,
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
    freezable: bool,
) -> Result<std::sync::Arc<CoopEmit>, i32> {
    coop_emit_with_digest(
        temen_runtime::module_digest(m0),
        m0,
        None,
        shared,
        win_log2,
        parks,
        freezable,
    )
}

fn coop_emit_for_cached(
    prog: &CachedProgram,
    shared: bool,
    win_log2: u8,
    parks: bool,
    freezable: bool,
) -> Result<std::sync::Arc<CoopEmit>, i32> {
    coop_emit_with_digest(
        prog.digest,
        &prog.module,
        Some(prog),
        shared,
        win_log2,
        parks,
        freezable,
    )
}

/// Bounded per-key emit gate (`#3589`): serializes cold Rust wasm-JIT emissions (`MAX_CONCURRENT_EMITS = 1`)
/// so concurrent Executor 2 Workers neither stack transient IR-decode/emit arenas inside shared
/// `wasm32` linear memory nor thrash `dlmalloc`'s single global lock, while still releasing the
/// gate before V8's native background `WebAssembly.compile` runs.
const MAX_CONCURRENT_EMITS: usize = 1;

struct EmitGate {
    in_flight: std::sync::Mutex<Vec<[u8; 35]>>,
    cv: std::sync::Condvar,
}

static EMIT_GATE: EmitGate = EmitGate {
    in_flight: std::sync::Mutex::new(Vec::new()),
    cv: std::sync::Condvar::new(),
};

struct EmitGateGuard([u8; 35]);

impl Drop for EmitGateGuard {
    fn drop(&mut self) {
        let mut g = EMIT_GATE
            .in_flight
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if let Some(pos) = g.iter().position(|k| *k == self.0) {
            g.swap_remove(pos);
        }
        EMIT_GATE.cv.notify_all();
    }
}

fn acquire_emit_gate(key: [u8; 35]) -> EmitGateGuard {
    let mut g = EMIT_GATE
        .in_flight
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    while g.contains(&key) || g.len() >= MAX_CONCURRENT_EMITS {
        g = EMIT_GATE.cv.wait(g).unwrap_or_else(|e| e.into_inner());
    }
    g.push(key);
    EmitGateGuard(key)
}

fn coop_emit_with_digest(
    digest: [u8; 32],
    m0: &temen_ir::Module,
    cached: Option<&CachedProgram>,
    shared: bool,
    win_log2: u8,
    parks: bool,
    freezable: bool,
) -> Result<std::sync::Arc<CoopEmit>, i32> {
    let key = RegionKey {
        digest,
        shared,
        win_log2,
        parks,
        freezable,
        cap: temen_wasm_jit::max_est_emitted_fn_bytes(),
    };
    {
        let last = LAST_REGIONS.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((_, e)) = last.as_ref().filter(|(k, _)| *k == key) {
            return e.clone();
        }
    }
    let mut gate_key = [0u8; 35];
    gate_key[0] = 4;
    gate_key[1..33].copy_from_slice(&digest);
    gate_key[33] = u8::from(shared) | (u8::from(parks) << 1) | (u8::from(freezable) << 2);
    gate_key[34] = win_log2;
    let _emit_guard = acquire_emit_gate(gate_key);
    {
        let mut last = LAST_REGIONS.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((_, e)) = last.as_ref().filter(|(k, _)| *k == key) {
            return e.clone();
        }
        *last = None;
    }
    REGION_EMITS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let e = emit_regions(m0, cached, shared, win_log2, parks, freezable).map(std::sync::Arc::new);
    let mut last = LAST_REGIONS.lock().unwrap_or_else(|e| e.into_inner());
    *last = Some((key, e.clone()));
    e
}

fn emit_regions(
    m0: &temen_ir::Module,
    cached: Option<&CachedProgram>,
    shared: bool,
    win_log2: u8,
    parks: bool,
    freezable: bool,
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
    // #3446: unified SoftMMU lowering — every emitted module consults the 1-level `u32` PTE table.
    let paged = true;
    let spill = false;
    let uses_instantiator = m.funcs.iter().any(|f| {
        f.iter_insts().any(|i| {
            matches!(
                i,
                temen_ir::Inst::CapCall { idx, .. }
                    if f.cap_call(*idx).type_id == temen_ir::cap_id::INSTANTIATOR
            )
        })
    });
    let sync_only_ifaces = m.impl_exports.is_empty() && !uses_instantiator;
    let host = temen_wasm_jit::BounceHost {
        spill,
        parks,
        sync_only_ifaces,
        freezable,
        non_bounceable_imports: temen_posix::NON_BOUNCEABLE_IMPORTS,
    };
    let page_log2 = temen_mem::host_page_size().trailing_zeros() as u8;
    let emitted_res = if all_shimmable {
        temen_wasm_jit::compile_module_tierup_b2_paged(
            &emit_m,
            shared,
            table_log2 as u32,
            page_log2,
            host,
        )
    } else {
        temen_wasm_jit::compile_module_tierup_paged(&emit_m, shared, page_log2)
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

fn program_emit(
    eligible: std::sync::Arc<[bool]>,
    paged: bool,
    parks: bool,
) -> temen_runtime::ProgramEmit {
    temen_runtime::ProgramEmit {
        eligible,
        page_checked: paged,
        parks,
        hot: coop_hotness(),
    }
}

fn is_scalar_val_ty(t: temen_ir::ValType) -> bool {
    matches!(
        t,
        temen_ir::ValType::I32
            | temen_ir::ValType::I64
            | temen_ir::ValType::F32
            | temen_ir::ValType::F64
    )
}

fn tierup_eligible_scalar(m: &temen_ir::Module, emit: &[bool]) -> Vec<bool> {
    m.funcs
        .iter()
        .zip(emit)
        .map(|(f, &e)| {
            e && f.params.iter().copied().all(is_scalar_val_ty)
                && f.results.iter().copied().all(is_scalar_val_ty)
        })
        .collect()
}

/// Tier-up emission policy for [`module_emitter`].
///
/// Parameterizes the two browser drivers on the same emitter (`INVARIANTS.md` #15):
/// both `coop` (`coop-driver.js`) and `parallel` (`worker.js` `x2_tierup`) marshal
/// `i32`/`i64`/`f32`/`f64` via `slot_types` (`#3557`) and preserve serve state across bounces
/// (`sync_only_ifaces = parks`, `#3558`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct ModuleEmitPolicy {
    pub shared: bool,
    pub parks: bool,
    pub sync_only_ifaces: bool,
    /// Emit `#3547` cooperative freeze-unwind stubs (`BounceHost::freezable`). Enabled only when
    /// the session can actually trigger a freeze (e.g. durable run, `FreezeAuthority` import, or
    /// `Instantiator::freeze_child`), avoiding cold unwind-stub codegen bloat and ~50 MiB compile
    /// peaks on non-freezing sessions.
    pub freezable: bool,
}

impl ModuleEmitPolicy {
    pub(crate) const fn coop(shared: bool, parks: bool) -> Self {
        Self {
            shared,
            parks,
            sync_only_ifaces: parks,
            freezable: false,
        }
    }

    pub(crate) const fn with_freezable(mut self, freezable: bool) -> Self {
        self.freezable = freezable;
        self
    }

    pub(crate) const fn to_bits(self) -> u8 {
        (self.shared as u8)
            | ((self.parks as u8) << 1)
            | ((self.sync_only_ifaces as u8) << 2)
            | ((self.freezable as u8) << 3)
    }

    pub(crate) const fn from_bits(bits: u8) -> Option<Self> {
        if (bits & !0x0f) != 0 {
            return None;
        }
        Some(Self {
            shared: (bits & 1) != 0,
            parks: (bits & 2) != 0,
            sync_only_ifaces: (bits & 4) != 0,
            freezable: (bits & 8) != 0,
        })
    }

    #[cfg(any(test, all(target_arch = "wasm32", target_feature = "atomics")))]
    pub(crate) const fn parallel() -> Self {
        Self::coop(true, true)
    }
}

struct CachedModuleEmit {
    wasm: std::sync::Arc<[u8]>,
    eligible: std::sync::Arc<[bool]>,
    slot_types: Option<SlotTypes>,
    paged: bool,
}

const MOD_META_MAGIC: [u8; 4] = *b"TMOD";
const MOD_META_VERSION: u32 = 1;

impl CachedModuleEmit {
    fn encode_meta(&self) -> Vec<u8> {
        let n = self.eligible.len();
        let mut out = Vec::with_capacity(16 + n.div_ceil(8) + 64);
        out.extend_from_slice(&MOD_META_MAGIC);
        out.extend_from_slice(&MOD_META_VERSION.to_le_bytes());
        out.push(u8::from(self.paged));
        out.push(u8::from(self.slot_types.is_some()));
        out.extend_from_slice(&(n as u32).to_le_bytes());
        let mut byte = 0u8;
        for (i, &b) in self.eligible.iter().enumerate() {
            if b {
                byte |= 1 << (i & 7);
            }
            if (i & 7) == 7 {
                out.push(byte);
                byte = 0;
            }
        }
        if (n & 7) != 0 {
            out.push(byte);
        }
        if let Some(ref st) = self.slot_types {
            out.extend_from_slice(&(st.len() as u32).to_le_bytes());
            for (params, results) in st.iter() {
                out.extend_from_slice(&(params.len() as u32).to_le_bytes());
                out.extend_from_slice(params);
                out.extend_from_slice(&(results.len() as u32).to_le_bytes());
                out.extend_from_slice(results);
            }
        }
        out
    }

    fn decode_meta(meta: &[u8], wasm: std::sync::Arc<[u8]>) -> Option<Self> {
        if meta.len() < 14 || meta[..4] != MOD_META_MAGIC {
            return None;
        }
        let ver = u32::from_le_bytes(meta[4..8].try_into().ok()?);
        if ver != MOD_META_VERSION {
            return None;
        }
        if meta[8] > 1 || meta[9] > 1 {
            return None;
        }
        let paged = meta[8] != 0;
        let has_st = meta[9] != 0;
        let n = u32::from_le_bytes(meta[10..14].try_into().ok()?) as usize;
        let nbytes = n.div_ceil(8);
        let mut pos = 14usize;
        if meta.len() < pos.checked_add(nbytes)? {
            return None;
        }
        let mut eligible = Vec::with_capacity(n);
        for i in 0..n {
            eligible.push((meta[pos + (i >> 3)] & (1 << (i & 7))) != 0);
        }
        pos += nbytes;
        let slot_types = if has_st {
            if meta.len() < pos + 4 {
                return None;
            }
            let st_len = u32::from_le_bytes(meta[pos..pos + 4].try_into().ok()?) as usize;
            pos += 4;
            if st_len != n {
                return None;
            }
            let mut v = Vec::with_capacity(st_len);
            for _ in 0..st_len {
                if meta.len() < pos + 4 {
                    return None;
                }
                let np = u32::from_le_bytes(meta[pos..pos + 4].try_into().ok()?) as usize;
                pos += 4;
                if meta.len() < pos.checked_add(np)? {
                    return None;
                }
                let params = meta[pos..pos + np].to_vec();
                pos += np;
                if meta.len() < pos + 4 {
                    return None;
                }
                let nr = u32::from_le_bytes(meta[pos..pos + 4].try_into().ok()?) as usize;
                pos += 4;
                if meta.len() < pos.checked_add(nr)? {
                    return None;
                }
                let results = meta[pos..pos + nr].to_vec();
                pos += nr;
                v.push((params, results));
            }
            Some(std::sync::Arc::<[(Vec<u8>, Vec<u8>)]>::from(v))
        } else {
            None
        };
        if pos != meta.len() {
            return None;
        }
        Some(Self {
            wasm,
            eligible: eligible.into(),
            slot_types,
            paged,
        })
    }
}

/// Zero-copy handle to emitted wasm bytes queued in [`EMIT_CACHE_OUTBOX`] (`#3589`).
enum EmitCacheWasm {
    Slice(std::sync::Arc<[u8]>),
    Pic(std::sync::Arc<temen_wasm_jit::PicWasmLib>),
}

impl EmitCacheWasm {
    fn as_slice(&self) -> &[u8] {
        match self {
            Self::Slice(b) => b,
            Self::Pic(p) => &p.wasm,
        }
    }
}

/// Persistent emitted-wasm cache entry queued for JS/IndexedDB persistence on cache miss (`#3589`).
struct EmitCacheOutboxEntry {
    kind: u8,
    key: [u8; 35],
    emit_key: [u8; EMIT_KEY_LEN],
    meta: Vec<u8>,
    wasm: EmitCacheWasm,
}

static EMIT_CACHE_ENABLED: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);
static EMIT_CACHE_OUTBOX: std::sync::Mutex<Vec<EmitCacheOutboxEntry>> =
    std::sync::Mutex::new(Vec::new());

thread_local! {
    static CACHE_STAGED_KEYS: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
    static CACHE_POPPED: std::cell::RefCell<Option<EmitCacheOutboxEntry>> = const { std::cell::RefCell::new(None) };
}

fn push_emit_cache_miss(
    kind: u8,
    key: [u8; 35],
    emit_key: [u8; EMIT_KEY_LEN],
    meta: Vec<u8>,
    wasm: EmitCacheWasm,
) {
    if !EMIT_CACHE_ENABLED.load(std::sync::atomic::Ordering::Relaxed) {
        return;
    }
    let mut outbox = EMIT_CACHE_OUTBOX.lock().unwrap_or_else(|e| e.into_inner());
    if !outbox.iter().any(|e| e.key == key) {
        outbox.push(EmitCacheOutboxEntry {
            kind,
            key,
            emit_key,
            meta,
            wasm,
        });
    }
}

/// `#3589`: build-coupled version tag for persistent browser emitted-wasm caches (IndexedDB).
/// Automatically invalidates cached wasm bytes when wire format, PIC codec, or emit ABI changes.
#[no_mangle]
pub extern "C" fn temen_wasm_cache_version() -> u32 {
    0x3589_0001u32
        ^ (temen_encode::WIRE_VERSION as u32)
        ^ (temen_wasm_jit::PIC_META_CODEC_VERSION << 8)
        ^ (MOD_META_VERSION << 16)
}

/// `#3589`: enable (`on != 0`) or disable recording newly emitted wasm modules/PIC libs into the
/// outbox for asynchronous IndexedDB persistence. Disabled by default so tests stay hermetic.
#[no_mangle]
pub extern "C" fn temen_wasm_cache_enable(on: i32) {
    EMIT_CACHE_ENABLED.store(on != 0, std::sync::atomic::Ordering::Relaxed);
    if on == 0 {
        EMIT_CACHE_OUTBOX
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clear();
    }
}

/// `#3589`: compute the packed 72-byte cache-lookup records
/// `[kind: u8, digest: [u8; 32], flags: u8, page_log2: u8, emit_key: [u8; 37]]`
/// for all currently staged child modules and Stage 4 PIC libraries on this thread.
/// Call after `temen_onramp_stage_pic_lib` / `temen_onramp_stage_module` and before
/// `temen_par_powerbox_onramp` / `temen_coop_open`.
#[no_mangle]
pub extern "C" fn temen_wasm_cache_staged_keys_len(shared: i32, parks: i32) -> usize {
    let shared_b = shared != 0;
    let parks_b = parks != 0;
    let page_log2 = temen_mem::host_page_size().trailing_zeros() as u8;
    let policy = ModuleEmitPolicy::coop(shared_b, parks_b);
    let mut buf = Vec::new();
    let mut seen_pic: std::collections::HashSet<[u8; 32]> = std::collections::HashSet::new();
    STAGED.with(|s| {
        let st = s.borrow();
        for (_, child, _, cached_digest) in &st.children {
            if child.memory.is_none() {
                continue;
            }
            let digest = cached_digest.unwrap_or_else(|| temen_runtime::module_digest(child));
            let mut m_policy = policy;
            if temen_ir::uses_freeze(child) {
                m_policy = m_policy.with_freezable(true);
            }
            let ek = EmitKey {
                digest,
                entry: 0,
                leaf: false,
                parks: m_policy.parks,
                paged: true,
                shared: m_policy.shared,
            }
            .bytes();
            buf.push(1u8);
            buf.extend_from_slice(&digest);
            buf.push(m_policy.to_bits());
            buf.push(page_log2);
            buf.extend_from_slice(&ek);
        }
        let mut push_pic_code = |code: &temen_runtime::BytecodeCode| {
            let Some(pm) = code.pic_meta.as_ref() else {
                return;
            };
            if !seen_pic.insert(pm.unit_digest) {
                return;
            }
            let ek = EmitKey {
                digest: pm.unit_digest,
                entry: u32::from(page_log2),
                leaf: false,
                parks: false,
                paged: true,
                shared: shared_b,
            }
            .bytes();
            buf.push(2u8);
            buf.extend_from_slice(&pm.unit_digest);
            buf.push(u8::from(shared_b));
            buf.push(page_log2);
            buf.extend_from_slice(&ek);
        };
        for (_, lp) in &st.linked_children {
            if let Some(libs) = lp.bytecode_libs() {
                for code in libs {
                    push_pic_code(code);
                }
            }
        }
    });
    let len = buf.len();
    CACHE_STAGED_KEYS.with(|slot| *slot.borrow_mut() = buf);
    len
}

#[no_mangle]
pub extern "C" fn temen_wasm_cache_staged_keys_ptr() -> *const u8 {
    CACHE_STAGED_KEYS.with(|slot| slot.borrow().as_ptr())
}

/// `#3589`: seed [`MODULE_WASM_CACHE`] with a previously persisted emitted module (`1` = seeded,
/// `0` = rejected).
#[no_mangle]
pub extern "C" fn temen_wasm_cache_seed_module(
    digest_ptr: *const u8,
    policy_bits: u32,
    page_log2: u32,
    wasm_ptr: *const u8,
    wasm_len: usize,
    meta_ptr: *const u8,
    meta_len: usize,
) -> i32 {
    if digest_ptr.is_null() || wasm_ptr.is_null() || meta_ptr.is_null() || wasm_len == 0 {
        return 0;
    }
    let Some(policy) = ModuleEmitPolicy::from_bits(policy_bits as u8) else {
        return 0;
    };
    let digest_slice = link_slice(digest_ptr, 32);
    let Ok(digest): Result<[u8; 32], _> = digest_slice.try_into() else {
        return 0;
    };
    let wasm: std::sync::Arc<[u8]> = std::sync::Arc::from(link_slice(wasm_ptr, wasm_len));
    let meta = link_slice(meta_ptr, meta_len);
    let Some(entry) = CachedModuleEmit::decode_meta(meta, wasm) else {
        return 0;
    };
    let cache_key = (digest, policy, page_log2 as u8);
    let mut guard = MODULE_WASM_CACHE.lock().unwrap_or_else(|e| e.into_inner());
    guard
        .get_or_insert_with(Default::default)
        .insert(cache_key, std::sync::Arc::new(entry));
    1
}

/// `#3589`: seed [`PIC_WASM_CACHE`] with a previously persisted Stage 4 PIC library (`1` = seeded,
/// `0` = rejected).
#[no_mangle]
pub extern "C" fn temen_wasm_cache_seed_pic(
    digest_ptr: *const u8,
    shared: i32,
    page_log2: u32,
    wasm_ptr: *const u8,
    wasm_len: usize,
    meta_ptr: *const u8,
    meta_len: usize,
) -> i32 {
    if digest_ptr.is_null() || wasm_ptr.is_null() || meta_ptr.is_null() || wasm_len == 0 {
        return 0;
    }
    let digest_slice = link_slice(digest_ptr, 32);
    let Ok(digest): Result<[u8; 32], _> = digest_slice.try_into() else {
        return 0;
    };
    let wasm = link_slice(wasm_ptr, wasm_len).to_vec();
    let meta = link_slice(meta_ptr, meta_len);
    let Some(lib) = temen_wasm_jit::PicWasmLib::decode_meta(meta, wasm) else {
        return 0;
    };
    let key = (digest, shared != 0, page_log2 as u8);
    let mut guard = PIC_WASM_CACHE.lock().unwrap_or_else(|e| e.into_inner());
    guard
        .get_or_insert_with(Default::default)
        .insert(key, std::sync::Arc::new(lib));
    1
}

/// `#3589`: pop the next newly emitted cache entry from the outbox into this thread's scratch slot.
/// Uses `try_lock` so the browser main thread never blocks on `Atomics.wait` while Workers run.
/// Returns `1` (module), `2` (PIC library), or `0` (empty or momentarily contended).
#[no_mangle]
pub extern "C" fn temen_wasm_cache_take_next() -> i32 {
    let next = match EMIT_CACHE_OUTBOX.try_lock() {
        Ok(mut outbox) if !outbox.is_empty() => Some(outbox.remove(0)),
        _ => None,
    };
    let kind = next.as_ref().map_or(0, |e| i32::from(e.kind));
    CACHE_POPPED.with(|slot| *slot.borrow_mut() = next);
    kind
}

/// `#3589`: drop this thread's popped outbox entry after JS finishes copying it.
#[no_mangle]
pub extern "C" fn temen_wasm_cache_clear_entry() {
    CACHE_POPPED.with(|slot| *slot.borrow_mut() = None);
}

#[no_mangle]
pub extern "C" fn temen_wasm_cache_entry_key_ptr() -> *const u8 {
    CACHE_POPPED.with(|s| {
        s.borrow()
            .as_ref()
            .map_or(core::ptr::null(), |e| e.key.as_ptr())
    })
}

#[no_mangle]
pub extern "C" fn temen_wasm_cache_entry_key_len() -> usize {
    CACHE_POPPED.with(|s| s.borrow().as_ref().map_or(0, |e| e.key.len()))
}

#[no_mangle]
pub extern "C" fn temen_wasm_cache_entry_emit_key_ptr() -> *const u8 {
    CACHE_POPPED.with(|s| {
        s.borrow()
            .as_ref()
            .map_or(core::ptr::null(), |e| e.emit_key.as_ptr())
    })
}

#[no_mangle]
pub extern "C" fn temen_wasm_cache_entry_meta_ptr() -> *const u8 {
    CACHE_POPPED.with(|s| {
        s.borrow()
            .as_ref()
            .map_or(core::ptr::null(), |e| e.meta.as_ptr())
    })
}

#[no_mangle]
pub extern "C" fn temen_wasm_cache_entry_meta_len() -> usize {
    CACHE_POPPED.with(|s| s.borrow().as_ref().map_or(0, |e| e.meta.len()))
}

#[no_mangle]
pub extern "C" fn temen_wasm_cache_entry_wasm_ptr() -> *const u8 {
    CACHE_POPPED.with(|s| {
        s.borrow()
            .as_ref()
            .map_or(core::ptr::null(), |e| e.wasm.as_slice().as_ptr())
    })
}

#[no_mangle]
pub extern "C" fn temen_wasm_cache_entry_wasm_len() -> usize {
    CACHE_POPPED.with(|s| s.borrow().as_ref().map_or(0, |e| e.wasm.as_slice().len()))
}

type ModuleWasmCacheMap =
    std::collections::HashMap<([u8; 32], ModuleEmitPolicy, u8), std::sync::Arc<CachedModuleEmit>>;

static MODULE_WASM_CACHE: std::sync::Mutex<Option<ModuleWasmCacheMap>> =
    std::sync::Mutex::new(None);

/// #2248 / #3534 — a session's emitter for the granted modules its children run. Caches compiled
/// wasm by `(digest, policy, page_log2)` so multiple vats instantiated from the same binary
/// (e.g. store + compositor) compile once and share the `Arc<[u8]>`.
pub(crate) fn module_emitter(
    programs: Programs,
    policy: ModuleEmitPolicy,
) -> temen_runtime::ModuleEmitter {
    std::sync::Arc::new(move |o: &temen_runtime::ModuleOffer| {
        let cached = emit_module_cached(o.digest, o.image, policy)?;
        let key = EmitKey {
            digest: o.digest,
            entry: 0,
            leaf: false,
            parks: policy.parks,
            paged: cached.paged,
            shared: policy.shared,
        };
        let mut programs = programs.lock().ok()?;
        programs.insert(
            o.module,
            Some(Emitted {
                wasm: std::sync::Arc::clone(&cached.wasm),
                key,
                slot_types: cached.slot_types.clone(),
            }),
        );
        Some(program_emit(
            std::sync::Arc::clone(&cached.eligible),
            cached.paged,
            policy.parks,
        ))
    })
}

fn emit_module_cached(
    digest: [u8; 32],
    m: &temen_ir::Module,
    policy: ModuleEmitPolicy,
) -> Option<std::sync::Arc<CachedModuleEmit>> {
    m.memory?;
    let page_log2 = temen_mem::host_page_size().trailing_zeros() as u8;
    let cache_key = (digest, policy, page_log2);
    {
        let guard = MODULE_WASM_CACHE.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(hit) = guard.as_ref().and_then(|c| c.get(&cache_key)) {
            return Some(std::sync::Arc::clone(hit));
        }
    }
    let mut gate_key = [0u8; 35];
    gate_key[0] = 1;
    gate_key[1..33].copy_from_slice(&digest);
    gate_key[33] = policy.to_bits();
    gate_key[34] = page_log2;
    let _emit_guard = acquire_emit_gate(gate_key);
    {
        let guard = MODULE_WASM_CACHE.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(hit) = guard.as_ref().and_then(|c| c.get(&cache_key)) {
            return Some(std::sync::Arc::clone(hit));
        }
    }
    let paged = true;
    let host = temen_wasm_jit::BounceHost {
        parks: policy.parks,
        sync_only_ifaces: policy.sync_only_ifaces,
        freezable: policy.freezable,
        non_bounceable_imports: temen_posix::NON_BOUNCEABLE_IMPORTS,
        ..temen_wasm_jit::BounceHost::default()
    };
    let (wasm, emit) =
        temen_wasm_jit::compile_module_tierup_live(m, policy.shared, Some(page_log2), host).ok()?;
    let eligible = tierup_eligible_scalar(m, &emit);
    if !eligible.contains(&true) {
        return None;
    }
    let has_non_i64 = m.funcs.iter().zip(&eligible).any(|(f, &e)| {
        e && (f.params.iter().any(|t| *t != temen_ir::ValType::I64)
            || f.results.iter().any(|t| *t != temen_ir::ValType::I64))
    });
    let slot_types = has_non_i64.then(|| {
        let v: Vec<(Vec<u8>, Vec<u8>)> = m
            .funcs
            .iter()
            .zip(&eligible)
            .map(|(f, &e)| {
                if !e
                    || (f.params.iter().all(|t| *t == temen_ir::ValType::I64)
                        && f.results.iter().all(|t| *t == temen_ir::ValType::I64))
                {
                    (Vec::new(), Vec::new())
                } else {
                    (
                        f.params
                            .iter()
                            .filter_map(|t| scalar_type_code(*t))
                            .collect(),
                        f.results
                            .iter()
                            .filter_map(|t| scalar_type_code(*t))
                            .collect(),
                    )
                }
            })
            .collect();
        std::sync::Arc::<[(Vec<u8>, Vec<u8>)]>::from(v)
    });
    let entry = std::sync::Arc::new(CachedModuleEmit {
        wasm: wasm.into(),
        eligible: eligible.into(),
        slot_types,
        paged,
    });
    if EMIT_CACHE_ENABLED.load(std::sync::atomic::Ordering::Relaxed) {
        let ek = EmitKey {
            digest,
            entry: 0,
            leaf: false,
            parks: policy.parks,
            paged,
            shared: policy.shared,
        }
        .bytes();
        push_emit_cache_miss(
            1,
            gate_key,
            ek,
            entry.encode_meta(),
            EmitCacheWasm::Slice(std::sync::Arc::clone(&entry.wasm)),
        );
    }
    let mut guard = MODULE_WASM_CACHE.lock().unwrap_or_else(|e| e.into_inner());
    guard
        .get_or_insert_with(Default::default)
        .insert(cache_key, std::sync::Arc::clone(&entry));
    Some(entry)
}

type PicWasmCacheMap =
    std::collections::HashMap<([u8; 32], bool, u8), std::sync::Arc<temen_wasm_jit::PicWasmLib>>;

static PIC_WASM_CACHE: std::sync::Mutex<Option<PicWasmCacheMap>> = std::sync::Mutex::new(None);

fn compile_pic_lib_wasm_cached(
    code: &temen_runtime::BytecodeCode,
    shared: bool,
    page_log2: u8,
) -> Option<([u8; 32], std::sync::Arc<temen_wasm_jit::PicWasmLib>)> {
    let pm = code.pic_meta.as_ref()?;
    let key = (pm.unit_digest, shared, page_log2);
    {
        let guard = PIC_WASM_CACHE.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(hit) = guard.as_ref().and_then(|m| m.get(&key)) {
            return Some((pm.unit_digest, std::sync::Arc::clone(hit)));
        }
    }
    let mut gate_key = [0u8; 35];
    gate_key[0] = 2;
    gate_key[1..33].copy_from_slice(&pm.unit_digest);
    gate_key[33] = u8::from(shared);
    gate_key[34] = page_log2;
    let _emit_guard = acquire_emit_gate(gate_key);
    {
        let guard = PIC_WASM_CACHE.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(hit) = guard.as_ref().and_then(|m| m.get(&key)) {
            return Some((pm.unit_digest, std::sync::Arc::clone(hit)));
        }
    }
    let m = temen_encode::decode_unit(&pm.raw_unit_ir).ok()?;
    let compiled = std::sync::Arc::new(
        temen_wasm_jit::compile_library_wasm(
            &m,
            shared,
            page_log2,
            temen_posix::NON_BOUNCEABLE_IMPORTS,
        )
        .ok()?,
    );
    if EMIT_CACHE_ENABLED.load(std::sync::atomic::Ordering::Relaxed) {
        let ek = EmitKey {
            digest: pm.unit_digest,
            entry: u32::from(page_log2),
            leaf: false,
            parks: false,
            paged: true,
            shared,
        }
        .bytes();
        push_emit_cache_miss(
            2,
            gate_key,
            ek,
            compiled.encode_meta(),
            EmitCacheWasm::Pic(std::sync::Arc::clone(&compiled)),
        );
    }
    let mut guard = PIC_WASM_CACHE.lock().unwrap_or_else(|e| e.into_inner());
    guard
        .get_or_insert_with(Default::default)
        .insert(key, std::sync::Arc::clone(&compiled));
    Some((pm.unit_digest, compiled))
}

/// `#3515` Slice 2 — a session's emitter for Stage 4 compile-once PIC `LinkedProgram` domains
/// (roots and §14 children). Each library `.temeno` compiles to position-independent wasm **once**
/// in [`PIC_WASM_CACHE`] and is instantiated per-domain with its own linear-memory GOT and shared
/// `WebAssembly.Table`.
pub(crate) fn linked_emitter(
    linked_programs: LinkedPrograms,
    shared: bool,
    parks: bool,
) -> temen_runtime::LinkedEmitter {
    std::sync::Arc::new(move |o: &temen_runtime::LinkedOffer| {
        let page_log2 = temen_mem::host_page_size().trailing_zeros() as u8;
        let codes = o.fn_table.linked_codes();
        let gots = o.fn_table.linked_gots();
        if codes.is_empty() || codes.len() != gots.len() {
            return None;
        }
        // Compile largest libraries first so the peak transient `decode_unit` allocation runs
        // before smaller libraries' emitted wasm sits in linear memory, letting later decodes
        // reuse the freed slab instead of growing `WebAssembly.Memory` high-water mark.
        let mut order: Vec<usize> = (0..codes.len()).collect();
        order.sort_by_key(|&i| {
            std::cmp::Reverse(
                codes[i]
                    .pic_meta
                    .as_ref()
                    .map_or(0, |pm| pm.raw_unit_ir.len()),
            )
        });
        let mut compiled_slots: Vec<
            Option<([u8; 32], std::sync::Arc<temen_wasm_jit::PicWasmLib>)>,
        > = vec![None; codes.len()];
        for i in order {
            compiled_slots[i] = Some(compile_pic_lib_wasm_cached(&codes[i], shared, page_log2)?);
        }
        let compiled_libs: Vec<([u8; 32], std::sync::Arc<temen_wasm_jit::PicWasmLib>)> =
            compiled_slots.into_iter().map(Option::unwrap).collect();
        let mut import_sigs: std::collections::HashMap<u32, temen_ir::FuncType> =
            std::collections::HashMap::new();
        for (idx, imp) in o.merged_imports.iter().enumerate() {
            if let temen_ir::ImportShape::Func(ty_idx) = imp.shape {
                if let Some(temen_ir::TypeEntry::Func(ft)) = o.merged_types.get(ty_idx as usize) {
                    import_sigs.insert(idx as u32, ft.clone());
                }
            }
        }
        let mut call_targets: Vec<Vec<temen_wasm_jit::PicGotCallTarget>> =
            Vec::with_capacity(gots.len());
        for got in gots {
            let targets = got
                .call_syms
                .iter()
                .map(|c| match *c {
                    temen_runtime::BytecodeGotCall::LibFunc { lib_idx, func_idx } => {
                        temen_wasm_jit::PicGotCallTarget::LibFunc {
                            lib_idx: lib_idx as usize,
                            func_idx,
                        }
                    }
                    temen_runtime::BytecodeGotCall::Import { domain_import_slot } => {
                        let name_ok = o
                            .merged_imports
                            .get(domain_import_slot as usize)
                            .is_some_and(|imp| {
                                !temen_posix::NON_BOUNCEABLE_IMPORTS.contains(&imp.name.as_str())
                            });
                        let sync_ok = o
                            .import_sync
                            .get(domain_import_slot as usize)
                            .copied()
                            .unwrap_or(false);
                        temen_wasm_jit::PicGotCallTarget::Import {
                            domain_import_slot,
                            bounceable: name_ok && sync_ok,
                        }
                    }
                })
                .collect();
            call_targets.push(targets);
        }
        let lib_inputs: Vec<(
            &temen_wasm_jit::PicWasmLib,
            u32,
            &[temen_wasm_jit::PicGotCallTarget],
        )> = compiled_libs
            .iter()
            .enumerate()
            .map(|(i, (_, lib))| {
                (
                    lib.as_ref(),
                    gots[i].ref_func_base,
                    call_targets[i].as_slice(),
                )
            })
            .collect();
        let guest_table_size = o.fn_table.len() as u32;
        let elig = temen_wasm_jit::compute_linked_pic_eligibility(
            &lib_inputs,
            &import_sigs,
            guest_table_size,
            o.holds_jit,
            parks,
        );
        if !elig.eligible.contains(&true) {
            return None;
        }
        let table_mask = guest_table_size.saturating_sub(1);
        let total_table_size = guest_table_size + elig.import_bounce_slots.len() as u32;

        // Build per-library linear-memory GOT words (`[data_base, tls_base, data_top, ref_func_base,
        // table_mask, data_syms..., ref_syms..., call_syms...]`).
        let mut lib_insts: Vec<LinkedPicLibInst> = Vec::with_capacity(codes.len());
        for (i, ((digest, lib), got)) in compiled_libs.iter().zip(gots.iter()).enumerate() {
            let mut words: Vec<u64> =
                Vec::with_capacity(temen_wasm_jit::pic_got_word_count(&lib.layout));
            words.push(got.data_base);
            words.push(got.tls_base);
            words.push(got.data_top);
            words.push(u64::from(got.ref_func_base));
            words.push(u64::from(table_mask));
            words.extend_from_slice(&got.data_syms);
            words.extend(got.ref_syms.iter().map(|&s| u64::from(s)));
            for &c in &got.call_syms {
                let slot = match c {
                    temen_runtime::BytecodeGotCall::LibFunc { lib_idx, func_idx } => gots
                        .get(lib_idx as usize)
                        .map_or(u32::MAX, |tg| tg.ref_func_base.wrapping_add(func_idx)),
                    temen_runtime::BytecodeGotCall::Import { domain_import_slot } => elig
                        .import_slot_map
                        .get(&domain_import_slot)
                        .copied()
                        .unwrap_or(u32::MAX),
                };
                words.push(u64::from(slot));
            }
            let key = EmitKey {
                digest: *digest,
                entry: u32::from(page_log2),
                leaf: false,
                parks: false,
                paged: true,
                shared,
            };
            lib_insts.push(LinkedPicLibInst {
                key,
                lib: std::sync::Arc::clone(lib),
                got: words.into_boxed_slice(),
                fbase: gots[i].ref_func_base,
                nfuncs: lib.emitted.len() as u32,
            });
        }

        // Emit ONE batched B2 bounce-shim module for all unemitted bounceable library functions
        // plus any bounceable retained domain imports (placed at `>= guest_table_size`).
        let mut shim_entries: Vec<(u32, u32, &[temen_ir::ValType], &[temen_ir::ValType])> =
            Vec::with_capacity(elig.func_bounce_slots.len() + elig.import_bounce_slots.len());
        for &slot in &elig.func_bounce_slots {
            let sig = &elig.sigs[slot as usize];
            shim_entries.push((slot, slot, &sig.params, &sig.results));
        }
        for (table_slot, domain_import_slot, sig) in &elig.import_bounce_slots {
            shim_entries.push((
                *table_slot,
                temen_wasm_jit::PIC_IMPORT_BOUNCE_BASE | *domain_import_slot,
                &sig.params,
                &sig.results,
            ));
        }
        let shims_wasm: std::sync::Arc<[u8]> = if shim_entries.is_empty() {
            std::sync::Arc::from([])
        } else {
            temen_wasm_jit::emit_named_trampoline_bundle(&shim_entries, shared)
                .ok()?
                .into()
        };

        let slot_types: Vec<(Vec<u8>, Vec<u8>)> = elig
            .sigs
            .iter()
            .map(|ft| {
                let p = ft
                    .params
                    .iter()
                    .map(|t| scalar_type_code(*t).unwrap_or(1))
                    .collect();
                let r = ft
                    .results
                    .iter()
                    .map(|t| scalar_type_code(*t).unwrap_or(1))
                    .collect();
                (p, r)
            })
            .collect();

        let mut map = linked_programs.lock().ok()?;
        map.insert(
            o.module,
            std::sync::Arc::new(LinkedProgramEmit {
                table_size: total_table_size,
                libs: lib_insts,
                shims_wasm,
                slot_types,
                parks,
            }),
        );
        Some(program_emit(elig.eligible.into(), true, parks))
    })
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
/// `temen_coop_open`'s `mode` flag (`#3515` Slice 2): enable wasm-JIT tier-up for spawned §14 child
/// domains (monolithic and Stage 4 PIC linked programs) even when combined with [`COOP_NO_REGIONS`]
/// so an interpreted sparse-window orchestrator root can accelerate its graphical/compute children.
pub const COOP_CHILD_TIERUP: i32 = 8;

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
    let suspends = mode & COOP_LEAF_SUSPENDS != 0;
    let regions = mode & COOP_NO_REGIONS == 0;
    let child_tierup = mode & COOP_CHILD_TIERUP != 0;
    // `COOP_LEAF_SUSPENDS` paired with `COOP_NO_REGIONS | COOP_CHILD_TIERUP` (without
    // `COOP_LEAF_ROOT`) enables JSPI parking bounces on spawned children without forcing a flat
    // root-leaf allocation. Every other combination keeps its historical root-leaf semantics.
    let leaf = if (mode & COOP_LEAF_ROOT != 0) || (suspends && !(child_tierup && !regions)) {
        mode & (COOP_LEAF_ROOT | COOP_LEAF_SUSPENDS)
    } else {
        COOP_LEAF_OFF
    };
    temen_coop_close();
    // SAFETY: the host guarantees `[mod_ptr, mod_len)` is a live `temen_alloc`ation it just filled.
    let bytes = unsafe { core::slice::from_raw_parts(mod_ptr, mod_len) };
    let Some(caps) = host_cap_names(caps_ptr, caps_len) else {
        set(STATUS_DECODE_ERR);
        return -STATUS_DECODE_ERR;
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

    // #3515: Stage 4 PIC root executable (`.temeno` / object-dialect `.temen` linked dynamically
    // against compile-once libraries staged via `temen_onramp_stage_pic_lib`). With regions or
    // `COOP_CHILD_TIERUP` enabled, wires `linked_emitter` + sparse `root_window` (`Region::sparse_paged`
    // on `wasm32`) for compile-once PIC wasm-JIT tier-up (Slice 2); with `COOP_NO_REGIONS` alone,
    // runs interpreter-only over lazy `Region::Sparse` (Slice 1).
    let prog = match (!temen_encode::is_object_wire(bytes))
        .then(|| cached_program(bytes))
        .transpose()
    {
        Ok(Some(p)) if !module_needs_pic_lib(&p.module, &staged.pic_libs) => p,
        Ok(_) | Err(_) if temen_encode::is_object_wire(bytes) || !staged.pic_libs.is_empty() => {
            let linked = match select_and_link_pic(bytes, &staged.pic_libs, true) {
                Ok(l) => l,
                Err(status) => {
                    set(status);
                    return -status;
                }
            };
            let mut rt = match grant_onramp_caps_runtime_target(
                RootTarget::Linked(&linked),
                &stdin,
                None,
                Some((&caps, &hub)),
                &staged,
            ) {
                Ok(rt) => rt,
                Err(status) => {
                    set(status);
                    return -status;
                }
            };
            let session_freezable = linked
                .merged_imports()
                .iter()
                .any(|im| im.name == "freeze_authority")
                || staged
                    .children
                    .iter()
                    .any(|(_, m, _, _)| temen_ir::uses_freeze(m))
                || staged.linked_children.iter().any(|(_, l)| {
                    l.merged_imports()
                        .iter()
                        .any(|im| im.name == "freeze_authority")
                });
            rt.cfg.module_digest = Some(linked.digest());
            rt.cfg.limits.fuel = u64::MAX;
            rt.cfg.wasm_freeze_unwind = session_freezable;
            rt.cfg.reserved_size_log2 = Some(temen_ir::DEFAULT_RESERVED_LOG2);
            let declared = linked.memory_size_log2().unwrap_or(0);
            if let Some(l) = staged.memory_size_log2 {
                rt.cfg.memory_size_log2 = Some(l.max(declared));
            }
            if !init.is_empty() {
                rt.cfg.init_mem = Some(init);
            }
            let (nparams, entry_ret_ty) = linked.entry_arity().unwrap_or((0, None));
            let entry_args = vec![0i64; nparams];
            if regions || child_tierup {
                let programs = Programs::default();
                let linked_programs = LinkedPrograms::default();
                let back = if regions && linked.memory_size_log2().is_some() {
                    let win_log2 = JIT_RUN_WIN_LOG2.max(declared);
                    let Some(b) = root_window(1u64 << win_log2) else {
                        set(STATUS_UNSUPPORTED);
                        return -STATUS_UNSUPPORTED;
                    };
                    rt.cfg.external_region = Some(std::sync::Arc::clone(&b));
                    Some(b)
                } else {
                    None
                };
                rt.cfg.child_window = Some(std::sync::Arc::new(|sz| root_window(1u64 << sz)));
                let tierup = temen_runtime::TierUpConfig {
                    root: temen_runtime::ProgramEmit::default(),
                    root_fallback: None,
                    leaf: None,
                    modules: Some(module_emitter(
                        programs.clone(),
                        ModuleEmitPolicy::coop(shared != 0, suspends)
                            .with_freezable(session_freezable),
                    )),
                    linked: Some(linked_emitter(
                        linked_programs.clone(),
                        shared != 0,
                        suspends,
                    )),
                };
                return match temen_runtime::CoopPump::new_linked_with_tierup(
                    &linked,
                    &entry_args,
                    rt.cfg,
                    tierup,
                ) {
                    Ok(run) => {
                        install_coop_session(CoopTierupRun {
                            owner: Owner::Own(back),
                            pb: Some(rt.pb),
                            fs: rt.fs,
                            programs,
                            linked_programs,
                            caps,
                            hub: Some(hub),
                            shared: shared != 0,
                            entry_ret_ty,
                            frame: rt.caps.frame,
                            ..CoopTierupRun::over(run)
                        });
                        set(STATUS_OK);
                        0
                    }
                    Err(_) => {
                        set(STATUS_TRAP);
                        -STATUS_TRAP
                    }
                };
            }
            return match temen_runtime::CoopPump::new_linked(&linked, &entry_args, rt.cfg) {
                Ok(run) => {
                    install_coop_session(CoopTierupRun {
                        owner: Owner::Own(None),
                        pb: Some(rt.pb),
                        fs: rt.fs,
                        caps,
                        hub: Some(hub),
                        shared: shared != 0,
                        entry_ret_ty,
                        frame: rt.caps.frame,
                        ..CoopTierupRun::over(run)
                    });
                    set(STATUS_OK);
                    0
                }
                Err(_) => {
                    set(STATUS_TRAP);
                    -STATUS_TRAP
                }
            };
        }
        _ => {
            set(STATUS_DECODE_ERR);
            return -STATUS_DECODE_ERR;
        }
    };
    let m0 = &prog.module;
    let session_freezable = temen_ir::uses_freeze(m0)
        || staged
            .children
            .iter()
            .any(|(_, m, _, _)| temen_ir::uses_freeze(m))
        || staged.linked_children.iter().any(|(_, l)| {
            l.merged_imports()
                .iter()
                .any(|im| im.name == "freeze_authority")
        });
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
        cfg.wasm_freeze_unwind = session_freezable;
        cfg.reserved_size_log2 = Some(temen_ir::DEFAULT_RESERVED_LOG2);
        if let Some(l) = staged.memory_size_log2 {
            cfg.memory_size_log2 = Some(l.max(declared));
        }
        if emits {
            cfg.external_region = back;
        }
        if !init.is_empty() {
            cfg.init_mem = Some(init.clone());
        }
        #[cfg(not(all(target_arch = "wasm32", target_feature = "atomics")))]
        if tierup.leaf.is_some() || tierup.modules.is_some() || tierup.linked.is_some() {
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
        let linked_programs = LinkedPrograms::default();
        let tierup = temen_runtime::TierUpConfig {
            root: temen_runtime::ProgramEmit::default(),
            root_fallback: None,
            leaf: Some(leaf_emitter(
                leaves.clone(),
                leaf & COOP_LEAF_SUSPENDS != 0,
                shared != 0,
            )),
            modules: Some(module_emitter(
                leaves.clone(),
                ModuleEmitPolicy::coop(shared != 0, suspends).with_freezable(session_freezable),
            )),
            linked: Some(linked_emitter(
                linked_programs.clone(),
                shared != 0,
                suspends,
            )),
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
                    fs: rt.fs,
                    programs: leaves,
                    linked_programs,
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
    // backing (dropping any flat buffer allocated for a declined leaf attempt above). With
    // `COOP_CHILD_TIERUP` (`#3515` Slice 2), spawned §14 children still get `modules` + `linked`
    // wasm-JIT tier-up over sparse `root_window`s while the root stays interpreted.
    if !regions {
        drop(flat_back);
        let Some((eng, rt)) = rt_for(m0, prog.engine()) else {
            return -STATUS_UNSUPPORTED;
        };
        let entry_ret_ty = m0.funcs.first().and_then(|f| f.results.first().copied());
        let programs = Programs::default();
        let linked_programs = LinkedPrograms::default();
        let tierup = if child_tierup {
            temen_runtime::TierUpConfig {
                root: temen_runtime::ProgramEmit::default(),
                root_fallback: None,
                leaf: None,
                modules: Some(module_emitter(
                    programs.clone(),
                    ModuleEmitPolicy::coop(shared != 0, suspends).with_freezable(session_freezable),
                )),
                linked: Some(linked_emitter(
                    linked_programs.clone(),
                    shared != 0,
                    suspends,
                )),
            }
        } else {
            temen_runtime::TierUpConfig::default()
        };
        return match open_run(eng, rt.cfg, prog.digest, tierup, None) {
            Ok(run) => install(CoopTierupRun {
                owner: Owner::Own(None),
                pb: Some(rt.pb),
                fs: rt.fs,
                programs,
                linked_programs,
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
    let e = match coop_emit_for_cached(&prog, shared != 0, win_log2, false, session_freezable) {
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
    let linked_programs = LinkedPrograms::default();
    let tierup = temen_runtime::TierUpConfig {
        root: e.program_emit(),
        root_fallback: None,
        leaf: None,
        modules: Some(module_emitter(
            programs.clone(),
            ModuleEmitPolicy::coop(shared != 0, suspends).with_freezable(session_freezable),
        )),
        linked: Some(linked_emitter(
            linked_programs.clone(),
            shared != 0,
            suspends,
        )),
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
        fs: rt.fs,
        programs,
        linked_programs,
        caps: caps.clone(),
        hub: Some(hub.clone()),
        shared: shared != 0,
        emitted_wasm: std::sync::Arc::clone(&e.wasm),
        eligible: std::sync::Arc::clone(&e.eligible),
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
            let (param_types, result_types) = s
                .linked_program(module)
                .and_then(|lp| lp.slot_types.get(func as usize).cloned())
                .or_else(|| {
                    s.programs.lock().ok().and_then(|ps| {
                        ps.get(&module)
                            .and_then(|o| o.as_ref())
                            .and_then(|e| e.slot_types.as_ref())
                            .and_then(|st| st.get(func as usize).cloned())
                    })
                })
                .unwrap_or_default();
            s.pending = Some(Pending::TierUp {
                module,
                func,
                argv: argv.into_vec(),
                param_types,
                result_types,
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
                    trap_fiber: None,
                    fault_addr: None,
                    notes: Vec::new(),
                    twin_traps: Vec::new(),
                    vcpus_spawned: 0,
                    result_types: Vec::new(),
                    jit_tables: Box::new([]),
                    powerbox: Box::new(temen_runtime::PowerboxSummary::default()),
                    domain_tree: None,
                },
                COOP_RUN_TRAP,
            )
        }
    };
    // The files the run ended with, for an embedder's file view after it closes the session.
    let fs = s.fs.as_ref().map(|h| h.image()).unwrap_or_default();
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
                s.fs.as_ref().map(|h| h.image()).unwrap_or_default(),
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
    unsafe { (*core::ptr::addr_of!(COOP_RUN)).as_ref() }.is_some_and(|s| {
        s.program(module).is_some_and(|p| p.key.leaf || p.key.parks)
            || s.linked_program(module).is_some_and(|lp| lp.parks)
    }) as i32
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

/// `#3515` Slice 2: number of Stage 4 compile-once PIC libraries in linked program `module` (`0` when
/// `module` is not a Stage 4 PIC linked program).
#[no_mangle]
pub extern "C" fn temen_coop_program_pic_count(module: u32) -> u32 {
    unsafe { (*core::ptr::addr_of!(COOP_RUN)).as_ref() }
        .and_then(|s| s.linked_program(module))
        .map_or(0, |lp| lp.libs.len() as u32)
}

/// `#3515` Slice 2: total `WebAssembly.Table` size (guest power-of-two table + synthetic
/// host-import bounce slots) for Stage 4 PIC linked program `module`.
#[no_mangle]
pub extern "C" fn temen_coop_program_pic_table_size(module: u32) -> u32 {
    unsafe { (*core::ptr::addr_of!(COOP_RUN)).as_ref() }
        .and_then(|s| s.linked_program(module))
        .map_or(0, |lp| lp.table_size)
}

/// `#3515` Slice 2: content-addressed compile-once cache key for library `lib` of Stage 4 PIC
/// linked program `module` (written to [`temen_coop_program_key_ptr`], returns byte length or `0`).
#[no_mangle]
pub extern "C" fn temen_coop_program_pic_lib_key(module: u32, lib: u32) -> usize {
    let key = unsafe { (*core::ptr::addr_of!(COOP_RUN)).as_ref() }
        .and_then(|s| s.linked_program(module))
        .and_then(|lp| lp.libs.get(lib as usize).map(|l| l.key.bytes()));
    // SAFETY: single-threaded wasm; the slot is written only here and in `temen_coop_program_key`.
    unsafe { *core::ptr::addr_of_mut!(PROGRAM_KEY) = key.unwrap_or([0; EMIT_KEY_LEN]) };
    key.map_or(0, |_| EMIT_KEY_LEN)
}

/// `#3515` Slice 2: emitted PIC wasm byte pointer for library `lib` of Stage 4 PIC linked program
/// `module`.
#[no_mangle]
pub extern "C" fn temen_coop_program_pic_lib_wasm_ptr(module: u32, lib: u32) -> *const u8 {
    unsafe { (*core::ptr::addr_of!(COOP_RUN)).as_ref() }
        .and_then(|s| s.linked_program(module))
        .and_then(|lp| lp.libs.get(lib as usize).map(|l| l.lib.wasm.as_ptr()))
        .unwrap_or(core::ptr::null())
}

/// `#3515` Slice 2: byte length of [`temen_coop_program_pic_lib_wasm_ptr`].
#[no_mangle]
pub extern "C" fn temen_coop_program_pic_lib_wasm_len(module: u32, lib: u32) -> usize {
    unsafe { (*core::ptr::addr_of!(COOP_RUN)).as_ref() }
        .and_then(|s| s.linked_program(module))
        .and_then(|lp| lp.libs.get(lib as usize).map(|l| l.lib.wasm.len()))
        .unwrap_or(0)
}

/// `#3515` Slice 2: engine linear-memory byte pointer to library `lib`'s per-domain GOT table
/// (written into the library instance's exported `"got"` global).
#[no_mangle]
pub extern "C" fn temen_coop_program_pic_lib_got_ptr(module: u32, lib: u32) -> *const u8 {
    unsafe { (*core::ptr::addr_of!(COOP_RUN)).as_ref() }
        .and_then(|s| s.linked_program(module))
        .and_then(|lp| {
            lp.libs
                .get(lib as usize)
                .map(|l| l.got.as_ptr() as *const u8)
        })
        .unwrap_or(core::ptr::null())
}

/// `#3515` Slice 2: starting global `WebAssembly.Table` slot (`ref_func_base`) for library `lib`.
#[no_mangle]
pub extern "C" fn temen_coop_program_pic_lib_fbase(module: u32, lib: u32) -> u32 {
    unsafe { (*core::ptr::addr_of!(COOP_RUN)).as_ref() }
        .and_then(|s| s.linked_program(module))
        .and_then(|lp| lp.libs.get(lib as usize).map(|l| l.fbase))
        .unwrap_or(0)
}

/// `#3515` Slice 2: local function count for library `lib` of Stage 4 PIC linked program `module`.
#[no_mangle]
pub extern "C" fn temen_coop_program_pic_lib_nfuncs(module: u32, lib: u32) -> u32 {
    unsafe { (*core::ptr::addr_of!(COOP_RUN)).as_ref() }
        .and_then(|s| s.linked_program(module))
        .and_then(|lp| lp.libs.get(lib as usize).map(|l| l.nfuncs))
        .unwrap_or(0)
}

/// `#3515` Slice 2: batched B2 bounce-shim wasm bytes (for unemitted library functions and
/// bounceable retained domain imports) for Stage 4 PIC linked program `module`.
#[no_mangle]
pub extern "C" fn temen_coop_program_pic_shims_ptr(module: u32) -> *const u8 {
    unsafe { (*core::ptr::addr_of!(COOP_RUN)).as_ref() }
        .and_then(|s| s.linked_program(module))
        .map_or(core::ptr::null(), |lp| lp.shims_wasm.as_ptr())
}

/// `#3515` Slice 2: byte length of [`temen_coop_program_pic_shims_ptr`].
#[no_mangle]
pub extern "C" fn temen_coop_program_pic_shims_len(module: u32) -> usize {
    unsafe { (*core::ptr::addr_of!(COOP_RUN)).as_ref() }
        .and_then(|s| s.linked_program(module))
        .map_or(0, |lp| lp.shims_wasm.len())
}

/// `#3515` Slice 2: per-arg scalar type codes (`0=i32, 1=i64, 2=f32, 3=f64`) for the pending
/// `COOP_RUN_TIERUP` when marshalling non-`i64` scalar signatures (null on legacy all-`i64`
/// tier-up modules).
#[no_mangle]
pub extern "C" fn temen_coop_tierup_param_types_ptr() -> *const u8 {
    unsafe { (*core::ptr::addr_of!(COOP_RUN)).as_ref() }.map_or(core::ptr::null(), |s| {
        match &s.pending {
            Some(Pending::TierUp { param_types, .. }) if !param_types.is_empty() => {
                param_types.as_ptr()
            }
            _ => core::ptr::null(),
        }
    })
}

/// `#3515` Slice 2: per-result scalar type codes for the pending `COOP_RUN_TIERUP` (null on legacy
/// all-`i64` tier-up modules).
#[no_mangle]
pub extern "C" fn temen_coop_tierup_result_types_ptr() -> *const u8 {
    unsafe { (*core::ptr::addr_of!(COOP_RUN)).as_ref() }.map_or(core::ptr::null(), |s| {
        match &s.pending {
            Some(Pending::TierUp { result_types, .. }) if !result_types.is_empty() => {
                result_types.as_ptr()
            }
            _ => core::ptr::null(),
        }
    })
}

/// `#3515` Slice 2: length of [`temen_coop_tierup_result_types_ptr`] (`0` on legacy all-`i64`
/// tier-up modules or void functions).
#[no_mangle]
pub extern "C" fn temen_coop_tierup_result_types_len() -> usize {
    unsafe { (*core::ptr::addr_of!(COOP_RUN)).as_ref() }.map_or(0, |s| match &s.pending {
        Some(Pending::TierUp { result_types, .. }) => result_types.len(),
        _ => 0,
    })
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
        let root_geom = temen_runtime::JitEmitGeometry::default();
        let wasm_10 = emit_10(&unit, None, root_geom).expect("emit table_log2=10");
        let wasm_12 = emit_12(&unit, None, root_geom).expect("emit table_log2=12");
        assert_ne!(
            wasm_10.as_ref(),
            wasm_12.as_ref(),
            "different table_log2 must emit different table masks/imports"
        );
        // Re-emitting with emit_10 after emit_12 must stay byte-identical (no global contamination).
        let wasm_10_again = emit_10(&unit, None, root_geom).expect("re-emit table_log2=10");
        assert_eq!(
            wasm_10.as_ref(),
            wasm_10_again.as_ref(),
            "earlier run's emitter must not be contaminated by a later run's table_log2"
        );
        // `#1296`: passing a child domain's own `(win_log2, table_log2)` overrides the root's.
        let child_geom = temen_runtime::JitEmitGeometry {
            win_log2: Some(16),
            table_log2: Some(12),
        };
        let wasm_child = emit_10(&unit, None, child_geom).expect("emit child table_log2=12");
        assert_eq!(
            wasm_child.as_ref(),
            wasm_12.as_ref(),
            "child JitEmitGeometry must override root emitter geometry"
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
                    slot_types: None,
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
                    slot_types: None,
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
            param_types: Vec::new(),
            result_types: Vec::new(),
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
            param_types: Vec::new(),
            result_types: Vec::new(),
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

    /// `#3589`: `ModuleEmitPolicy` bitfield and `CachedModuleEmit` metadata codec round-trip
    /// losslessly and fail closed on unknown bits, bad magic/version, truncation, or trailing bytes.
    #[test]
    fn emit_cache_module_meta_codec_round_trips_and_fails_closed() {
        for bits in 0u8..16 {
            let p = ModuleEmitPolicy::from_bits(bits).expect("valid policy bits");
            assert_eq!(p.to_bits(), bits);
        }
        assert!(ModuleEmitPolicy::from_bits(16).is_none());
        assert!(ModuleEmitPolicy::from_bits(0xff).is_none());

        let orig = CachedModuleEmit {
            wasm: std::sync::Arc::from(&b"\0asm\x01\0\0\0"[..]),
            eligible: std::sync::Arc::from(
                &[true, false, true, true, false, false, true, false, true][..],
            ),
            slot_types: Some(std::sync::Arc::from(vec![
                (vec![0, 1], vec![1]),
                (vec![], vec![]),
                (vec![2, 3], vec![0]),
                (vec![1], vec![2]),
                (vec![], vec![]),
                (vec![], vec![]),
                (vec![0], vec![0]),
                (vec![], vec![]),
                (vec![1, 1], vec![3]),
            ])),
            paged: true,
        };
        let encoded = orig.encode_meta();
        let decoded = CachedModuleEmit::decode_meta(&encoded, std::sync::Arc::clone(&orig.wasm))
            .expect("decode");
        assert_eq!(decoded.paged, orig.paged);
        assert_eq!(&*decoded.eligible, &*orig.eligible);
        assert_eq!(decoded.slot_types.as_deref(), orig.slot_types.as_deref());

        // Without slot_types.
        let no_st = CachedModuleEmit {
            wasm: std::sync::Arc::from(&b"\0asm"[..]),
            eligible: std::sync::Arc::from(&[false, true][..]),
            slot_types: None,
            paged: false,
        };
        let enc_no_st = no_st.encode_meta();
        let dec_no_st =
            CachedModuleEmit::decode_meta(&enc_no_st, std::sync::Arc::clone(&no_st.wasm))
                .expect("decode");
        assert!(!dec_no_st.paged);
        assert!(dec_no_st.slot_types.is_none());
        assert_eq!(&*dec_no_st.eligible, &[false, true]);

        // Fail-closed negatives: bad magic, bad version, non-boolean flag, truncated, trailing byte.
        let mut bad_magic = encoded.clone();
        bad_magic[0] ^= 0xff;
        assert!(CachedModuleEmit::decode_meta(&bad_magic, std::sync::Arc::from(&[][..])).is_none());
        let mut bad_ver = encoded.clone();
        bad_ver[4] ^= 1;
        assert!(CachedModuleEmit::decode_meta(&bad_ver, std::sync::Arc::from(&[][..])).is_none());
        let mut bad_flag = encoded.clone();
        bad_flag[8] = 2;
        assert!(CachedModuleEmit::decode_meta(&bad_flag, std::sync::Arc::from(&[][..])).is_none());
        assert!(CachedModuleEmit::decode_meta(
            &encoded[..encoded.len() - 1],
            std::sync::Arc::from(&[][..])
        )
        .is_none());
        let mut trailing = encoded.clone();
        trailing.push(0);
        assert!(CachedModuleEmit::decode_meta(&trailing, std::sync::Arc::from(&[][..])).is_none());
    }

    /// `#3589`: `outlined_wire_digest` is deterministic and domain-separated from the raw wire digest.
    #[test]
    fn outlined_wire_digest_is_deterministic_and_domain_separated() {
        let raw = temen_encode::digest256(b"example-module-wire");
        let d1 = outlined_wire_digest(raw);
        let d2 = outlined_wire_digest(raw);
        assert_eq!(d1, d2);
        assert_ne!(d1, raw);
        assert_ne!(d1, outlined_wire_digest(temen_encode::digest256(b"other")));
    }

    /// `#3589`: `temen_wasm_cache_seed_module` populates `MODULE_WASM_CACHE` and rejects malformed
    /// metadata; `temen_wasm_cache_version` is non-zero and deterministic.
    #[test]
    fn wasm_cache_seed_module_ffi_validates_and_populates() {
        let v1 = temen_wasm_cache_version();
        assert_ne!(v1, 0);
        assert_eq!(v1, temen_wasm_cache_version());

        let digest = temen_encode::digest256(b"seed-module-test-3589");
        let wasm = b"\0asm\x01\0\0\0";
        let policy = ModuleEmitPolicy::parallel();
        let entry = CachedModuleEmit {
            wasm: std::sync::Arc::from(&wasm[..]),
            eligible: std::sync::Arc::from(&[true][..]),
            slot_types: None,
            paged: true,
        };
        let meta = entry.encode_meta();
        let ok = temen_wasm_cache_seed_module(
            digest.as_ptr(),
            u32::from(policy.to_bits()),
            12,
            wasm.as_ptr(),
            wasm.len(),
            meta.as_ptr(),
            meta.len(),
        );
        assert_eq!(ok, 1);

        // Corrupt metadata and invalid policy bits fail closed (return 0).
        let bad_ok = temen_wasm_cache_seed_module(
            digest.as_ptr(),
            u32::from(policy.to_bits()),
            12,
            wasm.as_ptr(),
            wasm.len(),
            b"BAD!".as_ptr(),
            4,
        );
        assert_eq!(bad_ok, 0);
        let bad_pol = temen_wasm_cache_seed_module(
            digest.as_ptr(),
            0xff,
            12,
            wasm.as_ptr(),
            wasm.len(),
            meta.as_ptr(),
            meta.len(),
        );
        assert_eq!(bad_pol, 0);

        // Verify cache hit stored in MODULE_WASM_CACHE.
        let hit = {
            let guard = MODULE_WASM_CACHE.lock().unwrap();
            guard
                .as_ref()
                .and_then(|m| m.get(&(digest, policy, 12)))
                .cloned()
        };
        assert!(
            hit.is_some(),
            "seeded module must be present in MODULE_WASM_CACHE"
        );
        assert_eq!(&*hit.unwrap().wasm, &wasm[..]);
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

/// #1009 / #3446: the pending TIERUP's SoftMMU `u32` PTE table base (its bytes live in this
/// module's linear memory — the browser writes this pointer straight to the `"pagestate"` global;
/// the wasmi differential copies them into its own memory). Meaningful only when
/// [`temen_coop_paged`] is set.
#[no_mangle]
pub extern "C" fn temen_coop_pagestate_ptr() -> *const u8 {
    unsafe { (*core::ptr::addr_of!(COOP_RUN)).as_ref() }
        .map_or(core::ptr::null(), |s| s.pagestate_ptr)
}

/// #1009 / #3446: byte length of the pending TIERUP's SoftMMU `u32` PTE table (`0` on an unpaged run).
#[no_mangle]
pub extern "C" fn temen_coop_pagestate_len() -> usize {
    unsafe { (*core::ptr::addr_of!(COOP_RUN)).as_ref() }.map_or(0, |s| s.pagestate_len)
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

/// The run window's byte length — the live mapped high-water extent (initial `1 << win_log2`, plus
/// whatever the guest has `vm_map`-grown since, #1312 / #3446), rather than the full virtual
/// reservation of `Region::Sparse` or `Region::Mapped`. Re-read it rather than caching it.
#[no_mangle]
pub extern "C" fn temen_coop_win_len() -> usize {
    unsafe { (*core::ptr::addr_of!(COOP_RUN)).as_ref() }.map_or(0, |s| match s.owner.region() {
        Some(b) => s.run.root_mapped_len().min(b.len()).min(usize::MAX as u64) as usize,
        None => 0,
    })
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
        match s.run.active_region() {
            Some(r) => s
                .run
                .active_mapped_len()
                .min(r.len())
                .min(usize::MAX as u64) as usize,
            None => temen_coop_win_len(),
        }
    })
}

/// Native-only helper for `tests/coop_tierup_driver.rs`: read all aliased `SharedRegion` runs
/// currently mapped in the active cooperative window so `wasmi`'s linear-memory mirror can service
/// Universal B `fs.msg` accesses on 64-bit hosts where `SharedRegion` pointers exceed 32 bits.
#[cfg(not(target_arch = "wasm32"))]
pub fn coop_backed_runs_snapshot() -> Vec<(u64, bool, Vec<u8>)> {
    let Some(s) = (unsafe { (*core::ptr::addr_of!(COOP_RUN)).as_ref() }) else {
        return Vec::new();
    };
    let Some(mem) = s.run.active_guest_mem() else {
        return Vec::new();
    };
    mem.backed_runs()
        .into_iter()
        .filter_map(|r| {
            mem.read_vec(r.win_start, r.len)
                .ok()
                .map(|bytes| (r.win_start, r.writable, bytes))
        })
        .collect()
}

/// Native-only companion to [`coop_backed_runs_snapshot`]: write mirrored `wasmi` bytes back into
/// a writable aliased `SharedRegion` run before bouncing or delivering a tier-up.
#[cfg(not(target_arch = "wasm32"))]
pub fn coop_write_backed_run(win_start: u64, bytes: &[u8]) {
    if let Some(s) = unsafe { (*core::ptr::addr_of!(COOP_RUN)).as_ref() } {
        if let Some(mem) = s.run.active_guest_mem() {
            let _ = mem.write_bytes(win_start, bytes);
        }
    }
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

/// `#3547` — returns `1` iff the active cooperative session's domain (or any ancestor) has a
/// pending freeze request, so the JS driver can arm `ENV_FREEZE_STATE_OFF = 1` on `OUT_OF_FUEL`
/// instead of refilling fuel and let emitted wasm unwind its own frames.
#[no_mangle]
pub extern "C" fn temen_coop_freeze_requested() -> i32 {
    unsafe { (*core::ptr::addr_of!(COOP_RUN)).as_ref() }
        .map_or(0, |s| i32::from(s.run.freeze_requested()))
}

/// `#3547` — decode the linear-memory freeze capture buffer `[ptr, ptr + len)` written by
/// cooperative `temen-wasm-jit` unwind and deliver the canonical `FrameSnap` stack to `CoopPump`.
/// Returns `0` on success or `-1` if no session is active or decoding/restoration fails.
#[no_mangle]
pub extern "C" fn temen_coop_deliver_freeze(ptr: *const u8, len: usize) -> i32 {
    let Some(s) = (unsafe { (*core::ptr::addr_of_mut!(COOP_RUN)).as_mut() }) else {
        return -1;
    };
    if ptr.is_null() || len == 0 {
        return -1;
    }
    // SAFETY: single-threaded wasm; `[ptr, ptr + len)` is a live capture slice in linear memory.
    let bytes = unsafe { core::slice::from_raw_parts(ptr, len) };
    let Ok(raw_frames) = temen_wasm_jit::decode_freeze_frames(bytes) else {
        return -1;
    };
    let frames: Vec<temen_snapshot::runtime::FrameSnap> = raw_frames
        .into_iter()
        .map(|rf| temen_snapshot::runtime::FrameSnap {
            unit_id: rf.unit_id,
            func: rf.func,
            block: rf.block,
            inst: rf.inst,
            invoke_flags: 0,
            values: rf
                .values
                .into_iter()
                .map(|(reg, v)| {
                    let fv = match v {
                        temen_wasm_jit::RawCapturedVal::I32(x)
                        | temen_wasm_jit::RawCapturedVal::Cap(x) => {
                            temen_snapshot::runtime::FrameVal::I32(x)
                        }
                        temen_wasm_jit::RawCapturedVal::I64(x) => {
                            temen_snapshot::runtime::FrameVal::I64(x)
                        }
                        temen_wasm_jit::RawCapturedVal::Ref(x) => {
                            temen_snapshot::runtime::FrameVal::I64(x as i64)
                        }
                        temen_wasm_jit::RawCapturedVal::F32(b) => {
                            temen_snapshot::runtime::FrameVal::F32(b)
                        }
                        temen_wasm_jit::RawCapturedVal::F64(b) => {
                            temen_snapshot::runtime::FrameVal::F64(b)
                        }
                        temen_wasm_jit::RawCapturedVal::V128(b) => {
                            temen_snapshot::runtime::FrameVal::V128(b)
                        }
                    };
                    (reg, fv)
                })
                .collect(),
        })
        .collect();
    s.pending = None;
    match s.run.deliver_tierup_freeze(frames) {
        Ok(()) => 0,
        Err(_) => -1,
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

/// `#1997` — draw up to `max_slice` fuel units from the pending cooperative task's `FuelCell` /
/// `BudgetTree` for an emitted wasm-JIT slice. Returns `>= 0` on admission, or `-1` if the domain
/// was killed/ended (staging the exact trap for [`temen_coop_deliver_trap`]).
#[no_mangle]
pub extern "C" fn temen_coop_fuel_draw(max_slice: u64) -> i64 {
    let Some(s) = (unsafe { (*core::ptr::addr_of_mut!(COOP_RUN)).as_mut() }) else {
        return max_slice.min(i64::MAX as u64) as i64;
    };
    match s.run.draw_emitted_fuel(max_slice) {
        Ok(n) => n as i64,
        Err(t) => {
            s.pending_bounce_trap = Some(t);
            -1
        }
    }
}

/// `#1997` — refund `remaining` unburned fuel units from an emitted wasm-JIT slice back to the
/// pending cooperative task's `FuelCell` (before a bounce, on return, or on trap).
#[no_mangle]
pub extern "C" fn temen_coop_fuel_refund(remaining: i64) {
    if remaining <= 0 {
        return;
    }
    if let Some(s) = unsafe { (*core::ptr::addr_of_mut!(COOP_RUN)).as_mut() } {
        s.run.refund_emitted_fuel(remaining as u64);
    }
}

/// `#1997` — refill the emitted `$fuel` global at an `env.trap(OUT_OF_FUEL)` checkpoint from the
/// pending task's `BudgetTree`. Returns `M - 1 >= 0` to continue (1 unit pays for the triggering
/// safepoint), or `-1` when the budget chain is exhausted or the domain was killed/ended.
#[no_mangle]
pub extern "C" fn temen_coop_fuel_refill(max_slice: u64, extra_burned: u64) -> i64 {
    let Some(s) = (unsafe { (*core::ptr::addr_of_mut!(COOP_RUN)).as_mut() }) else {
        return -1;
    };
    match s.run.refill_emitted_fuel(max_slice, extra_burned) {
        Ok(Some(n)) => n as i64,
        Ok(None) => -1,
        Err(t) => {
            s.pending_bounce_trap = Some(t);
            -1
        }
    }
}

/// `#2280` — JSPI leaf preemption checkpoint at a fuel slice boundary.
/// Returns `1` if the leaf was parked/yielded to `CoopPump` (JS suspends until `COOP_RUN_RESUME`),
/// `0` if no sibling tasks or control flags require yielding (stay inline), or `-1` if the domain
/// was killed/ended (staging the exact trap).
#[no_mangle]
pub extern "C" fn temen_coop_leaf_yield() -> i32 {
    let Some(s) = (unsafe { (*core::ptr::addr_of_mut!(COOP_RUN)).as_mut() }) else {
        return 0;
    };
    match s.run.yield_emitted_leaf() {
        Ok(true) => {
            s.pending = None;
            1
        }
        Ok(false) => 0,
        Err(t) => {
            s.pending_bounce_trap = Some(t);
            -1
        }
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

/// Pointer to the emitted wasm the last [`temen_coop_jit_wasm_by_slot_len`] resolved.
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

/// #3499 — emit ONE wasm module bundling bounce shims for all unemitted program slots `0..nfuncs`
/// (each exported as `"t{slot}"`) so the driver compiles and instantiates one module instead of
/// hundreds of 1-function shim modules. Returns its byte length (`0` when none needed); read bytes
/// via [`temen_coop_shims_bundle_ptr`].
#[no_mangle]
pub extern "C" fn temen_coop_shims_bundle() -> usize {
    // SAFETY: single-threaded wasm; exclusive access to the session.
    let Some(s) = (unsafe { (*core::ptr::addr_of_mut!(COOP_RUN)).as_mut() }) else {
        return 0;
    };
    if !s.shims_bundle.is_empty() {
        return s.shims_bundle.len();
    }
    let slots: Vec<(u32, &[temen_ir::ValType], &[temen_ir::ValType])> = s
        .sigs
        .iter()
        .enumerate()
        .filter(|(slot, _)| !s.eligible.get(*slot).copied().unwrap_or(false))
        .map(|(slot, (p, r))| (slot as u32, p.as_slice(), r.as_slice()))
        .collect();
    if slots.is_empty() {
        return 0;
    }
    match temen_wasm_jit::emit_slot_trampoline_bundle(&slots, s.shared) {
        Ok(w) => {
            s.shims_bundle = w;
            s.shims_bundle.len()
        }
        Err(_) => {
            s.shims_bundle.clear();
            0
        }
    }
}

/// Pointer to the batched shim module [`temen_coop_shims_bundle`] generated.
#[no_mangle]
pub extern "C" fn temen_coop_shims_bundle_ptr() -> *const u8 {
    unsafe { (*core::ptr::addr_of!(COOP_RUN)).as_ref() }
        .map_or(core::ptr::null(), |s| s.shims_bundle.as_ptr())
}

/// Close the open cooperative run, freeing its window. Idempotent. `CoopPump` owns everything it
/// borrows (no leaked program), so dropping the session frees it all (finalizing an abandoned
/// reactor or warm session first; `#2910`).
#[no_mangle]
pub extern "C" fn temen_coop_close() {
    close_coop_session();
}

/// Non-destructively capture the active cooperative session (`COOP_RUN`) into canonical `v61`
/// `FrameSnap` wire bytes (`#3361`), returning the artifact byte length (`0` on failure with
/// diagnostic stashed in `temen_stdout_*`). Read the bytes via [`temen_onramp_artifact_ptr`].
#[no_mangle]
pub extern "C" fn temen_coop_capture_artifact() -> usize {
    let set = |s: i32| unsafe { LAST_STATUS = s };
    let Some(s) = (unsafe { (*core::ptr::addr_of!(COOP_RUN)).as_ref() }) else {
        set(STATUS_UNSUPPORTED);
        return 0;
    };
    match s.run.capture_artifact() {
        Ok(art) => {
            let len = art.len();
            unsafe { stash(&mut *core::ptr::addr_of_mut!(ARTIFACT), art) };
            set(STATUS_OK);
            len
        }
        Err(e) => {
            stash_out(format!("{e:?}").into_bytes());
            set(STATUS_UNSUPPORTED);
            0
        }
    }
}

/// **Portable compatibility suite (`#3357`)**: runs every `wasm32`-clean probe in
/// `temen_parity::probes` against `BrowserCoop`, `BrowserWasmJit`, `BrowserFreezeWasmJit`, and
/// `BrowserWarm` and enforces `temen_parity::compat::browser_mechanic_exception` bidirectionally.
///
/// Returns `0` on full conformance (summary stashed in `temen_stdout_ptr`/`_len`) or `1` on any
/// mismatch (full diagnostic stashed in `temen_stdout_ptr`/`_len`).
#[no_mangle]
pub extern "C" fn temen_compat_run_all() -> i32 {
    match compat_runner::run_browser_compat_suite() {
        Ok(summary) => {
            unsafe { stash(&mut *core::ptr::addr_of_mut!(OUT), summary.into_bytes()) };
            0
        }
        Err(msg) => {
            unsafe { stash(&mut *core::ptr::addr_of_mut!(OUT), msg.into_bytes()) };
            1
        }
    }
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
                linked: None,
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

    #[test]
    fn par_alloc_dealloc_round_trip_and_onramp_caches_program() {
        use std::sync::atomic::Ordering;
        let _guard = FFI_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        // 1. temen_par_alloc / temen_par_dealloc (16-aligned + null/zero safe)
        temen_par_dealloc(core::ptr::null_mut(), 64);
        assert!(temen_par_alloc(0).is_null());
        let p = temen_par_alloc(128);
        assert!(!p.is_null());
        assert_eq!((p as usize) & 15, 0, "temen_par_alloc must be 16-aligned");
        temen_par_dealloc(p, 128);

        // 2. Repeat temen_run_onramp on the same bytes must reuse CachedProgram (0 new decodes/compiles).
        let src = r#"
memory 16
export 0 func "_start" 0
func () -> (i64) {
  block 0 () {
    v = i64.const 42
    return v
  }
}
"#;
        let m = temen_text::parse_module(src).expect("parse");
        temen_verify::verify_module(&m).expect("verify");
        let bytes = temen_encode::encode_module(&m);
        let r1 = temen_run_onramp(bytes.as_ptr(), bytes.len(), core::ptr::null(), 0);
        assert_eq!(temen_status(), STATUS_OK);
        assert_eq!(r1, 42);
        let d1 = PROGRAM_DECODES.load(Ordering::Relaxed);
        let c1 = PROGRAM_COMPILES.load(Ordering::Relaxed);
        let r2 = temen_run_onramp(bytes.as_ptr(), bytes.len(), core::ptr::null(), 0);
        assert_eq!(temen_status(), STATUS_OK);
        assert_eq!(r2, 42);
        assert_eq!(
            PROGRAM_DECODES.load(Ordering::Relaxed),
            d1,
            "repeat temen_run_onramp must not re-decode"
        );
        assert_eq!(
            PROGRAM_COMPILES.load(Ordering::Relaxed),
            c1,
            "repeat temen_run_onramp must not re-compile"
        );
    }

    #[test]
    fn coop_pic_root_and_children_share_compile_once_lib_with_isolated_data() {
        let _guard = FFI_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        // Shared compile-once Stage 4 PIC library with mutable private data (`data.self 65536`,
        // initialized to 5) exporting `bump_counter(delta: i64) -> i64`.
        let lib_src = r#"
memory 18
data 65536 "\x05\x00\x00\x00\x00\x00\x00\x00"
export 0 func "bump_counter" 0
func (i64) -> (i64) {
block 0 (vdelta: i64) {
  vp = data.self 65536
  vold = i64.load vp
  vnew = i64.add vold vdelta
  i64.store vp vnew
  return vnew
}
}
"#;
        // Unused decoy PIC library with a distinct symbol to verify transitive selection skips it.
        let decoy_src = r#"
memory 18
export 0 func "unused_decoy" 0
func () -> (i64) {
block 0 () {
  v = i64.const 999
  return v
}
}
"#;
        let prog_src = |delta: i64| {
            format!(
                r#"
memory 18
type 0 func (i64) -> (i64)
import 0 func "bump_counter" 0
export 0 func "_start" 0
func () -> (i64) {{
block 0 () {{
  vd = i32.const 0
  v1 = i64.const {delta}
  vr1 = call.sym 0 vd (v1)
  v2 = i64.const 1
  vr2 = call.sym 0 vd (v2)
  return vr2
}}
}}
"#
            )
        };
        let lib_wire = temen_encode::encode_unit(&temen_text::parse_module(lib_src).expect("lib"));
        let decoy_wire =
            temen_encode::encode_unit(&temen_text::parse_module(decoy_src).expect("decoy"));
        let root_wire =
            temen_encode::encode_unit(&temen_text::parse_module(&prog_src(10)).expect("root"));

        // 1. PIC root via `temen_coop_open` matches `temen_runtime::run_linked` (5 + 10 + 1 = 16).
        let want_linked = temen_runtime::link_libraries(
            &[
                temen_runtime::compile_library_from_wire_bytecode(std::sync::Arc::from(
                    root_wire.as_slice(),
                ))
                .expect("compile root"),
                temen_runtime::compile_library_from_wire_bytecode(std::sync::Arc::from(
                    lib_wire.as_slice(),
                ))
                .expect("compile lib"),
            ],
            Some("_start"),
        )
        .expect("link");
        let want_out =
            temen_runtime::run_linked(&want_linked, &[], temen_runtime::RunConfig::default());
        assert_eq!(want_out.exit, temen_kernel::ContextExit::Returned(vec![16]));

        assert_eq!(
            temen_onramp_stage_pic_lib(decoy_wire.as_ptr(), decoy_wire.len()),
            0
        );
        assert_eq!(
            temen_onramp_stage_pic_lib(lib_wire.as_ptr(), lib_wire.len()),
            0
        );
        let opened = temen_coop_open(
            root_wire.as_ptr(),
            root_wire.len(),
            core::ptr::null(),
            0,
            0,
            core::ptr::null(),
            0,
            COOP_NO_REGIONS,
        );
        assert_eq!(opened, 0, "PIC root open must succeed");
        assert!(
            temen_coop_win_ptr().is_null(),
            "PIC bytecode coop run must use lazy Region::Sparse (no eager flat window)"
        );
        assert_eq!(temen_coop_run(), COOP_RUN_DONE);
        assert_eq!(temen_coop_value(), 16);
        temen_coop_close();

        // 2. Monolithic parent spawns TWO detached PIC child vats (`child_a` delta=10 -> 16,
        //    `child_b` delta=100 -> 106) sharing the same compile-once library with isolated data.
        let child_a_wire =
            temen_encode::encode_unit(&temen_text::parse_module(&prog_src(10)).expect("child_a"));
        let child_b_wire =
            temen_encode::encode_unit(&temen_text::parse_module(&prog_src(100)).expect("child_b"));
        let parent_src = r#"
memory 18
data 65536 "child_a"
data 65568 "child_b"
data 65600 "budget"
data 65632 "instantiator"
data 65664 "stderr"
export 0 func "_start" 0
func () -> (i64) {
block 0 () {
  vinst_p = i64.const 65632
  vinst_n = i64.const 12
  vinst = self.resolve vinst_p vinst_n
  vb_p = i64.const 65600
  vb_n = i64.const 6
  vbud = self.resolve vb_p vb_n
  va_p = i64.const 65536
  va_n = i64.const 7
  vmoda = self.resolve va_p va_n
  vc_p = i64.const 65568
  vc_n = i64.const 7
  vmodb = self.resolve vc_p vc_n
  ; Verify orchestrator root with staged children also receives `stderr` to forward to children.
  ve_p = i64.const 65664
  ve_n = i64.const 6
  vstderr = self.resolve ve_p ve_n
  ; Build 64-byte SpawnRec at 65792: size_log2=0, pager=-1, modh, budget, grants=0, args=0, region=-1, pad=0, child_off=0
  vrec = i64.const 65792
  vz32 = i32.const 0
  vneg1 = i32.const -1
  vz64 = i64.const 0
  i32.store vrec vz32 offset=0
  i32.store vrec vneg1 offset=4
  i32.store vrec vmoda offset=8
  i32.store vrec vbud offset=12
  i64.store vrec vz64 offset=16
  i64.store vrec vz64 offset=24
  i64.store vrec vz64 offset=32
  i64.store vrec vz64 offset=40
  i32.store vrec vneg1 offset=48
  i32.store vrec vz32 offset=52
  i64.store vrec vz64 offset=56
  ; Spawn child_a detached (cap_kind 6 = Instantiator, op 0 = spawn)
  vha = call.cap 6 0 (i64) -> (i32) vinst (vrec)
  ; Update modh in SpawnRec to child_b and spawn child_b BEFORE joining child_a
  i32.store vrec vmodb offset=8
  vhb = call.cap 6 0 (i64) -> (i32) vinst (vrec)
  ; Join child_a and child_b (cap_kind 6 = Instantiator, op 1 = join -> (status, value))
  vsa, vra = call.cap 6 1 (i32) -> (i64, i64) vinst (vha)
  vsb, vrb = call.cap 6 1 (i32) -> (i64, i64) vinst (vhb)
  ; Encode both results plus stderr presence: (stderr >= 0) * 100000 + ra * 1000 + rb = 116106
  vhas_err32 = i32.ge_s vstderr vz32
  vhas_err = i64.extend_i32_u vhas_err32
  ve_scale = i64.const 100000
  ve_part = i64.mul vhas_err ve_scale
  vk = i64.const 1000
  vt = i64.mul vra vk
  vsum0 = i64.add ve_part vt
  vsum = i64.add vsum0 vrb
  return vsum
}
}
"#;
        let parent_mod = temen_text::parse_module(parent_src).expect("parent");
        temen_verify::verify_module(&parent_mod).expect("verify parent");
        let parent_bytes = temen_encode::encode_module(&parent_mod);

        let cache_before = PIC_LIB_CACHE.with(|c| c.borrow().len());
        assert_eq!(
            temen_onramp_stage_pic_lib(lib_wire.as_ptr(), lib_wire.len()),
            0
        );
        assert_eq!(
            PIC_LIB_CACHE.with(|c| c.borrow().len()),
            cache_before,
            "shared .temeno library must hit compile-once cache on repeat stage"
        );
        let prev_grant = par_driver::mem_grant();
        par_driver::temen_set_mem_grant(1024 * 1024 * 1024);
        temen_onramp_stage_budget(-1, -1, -1);
        assert_eq!(temen_onramp_stage_memory_log2(29), 0);
        assert_eq!(
            temen_onramp_stage_module(
                b"child_a".as_ptr(),
                7,
                child_a_wire.as_ptr(),
                child_a_wire.len(),
            ),
            0
        );
        assert_eq!(
            temen_onramp_stage_module(
                b"child_b".as_ptr(),
                7,
                child_b_wire.as_ptr(),
                child_b_wire.len(),
            ),
            0
        );
        let opened = temen_coop_open(
            parent_bytes.as_ptr(),
            parent_bytes.len(),
            core::ptr::null(),
            0,
            0,
            core::ptr::null(),
            0,
            COOP_NO_REGIONS,
        );
        par_driver::temen_set_mem_grant(prev_grant);
        assert_eq!(opened, 0, "parent with PIC children must open");
        assert_eq!(temen_coop_run(), COOP_RUN_DONE);
        assert_eq!(
            temen_coop_value(),
            116_106,
            "child_a (16), child_b (106), and deferred stderr grant (100000) must all succeed"
        );
        temen_coop_close();
    }

    #[test]
    fn coop_child_tierup_suspends_caches_scalar_module_and_marks_leaf() {
        let _guard = FFI_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        // Monolithic child with a non-i64 scalar signature `(i32) -> i32` helper called from `_start`.
        // Spawning it under `COOP_NO_REGIONS | COOP_CHILD_TIERUP | COOP_LEAF_SUSPENDS` must emit
        // the child once into `MODULE_WASM_CACHE`, report `temen_coop_program_leaf == 1` (so JSPI
        // drivers attach suspending bounce imports), and stage scalar type metadata.
        let child_src = r#"
memory 16
func () -> (i64) {
block 0 () {
  v0 = i32.const 20
  v1 = call 1 (v0)
  v2 = i64.extend_i32_s v1
  return v2
}
}
func (i32) -> (i32) {
block 0 (vx: i32) {
  v1 = i32.const 22
  v2 = i32.add vx v1
  return v2
}
}
"#;
        let child_mod = temen_text::parse_module(child_src).expect("parse child");
        temen_verify::verify_module(&child_mod).expect("verify child");
        let child_bytes = temen_encode::encode_module(&child_mod);

        let parent_src = r#"
memory 18
data 65536 "instantiator"
data 65568 "budget"
data 65600 "child"
func () -> (i64) {
block 0 () {
  vi_p = i64.const 65536
  vi_n = i64.const 12
  vinst = self.resolve vi_p vi_n
  vb_p = i64.const 65568
  vb_n = i64.const 6
  vbud = self.resolve vb_p vb_n
  vc_p = i64.const 65600
  vc_n = i64.const 5
  vmod = self.resolve vc_p vc_n
  vrec = i64.const 65792
  vz32 = i32.const 0
  vneg1 = i32.const -1
  vz64 = i64.const 0
  i32.store vrec vz32 offset=0
  i32.store vrec vneg1 offset=4
  i32.store vrec vmod offset=8
  i32.store vrec vbud offset=12
  i64.store vrec vz64 offset=16
  i64.store vrec vz64 offset=24
  i64.store vrec vz64 offset=32
  i64.store vrec vz64 offset=40
  i32.store vrec vneg1 offset=48
  i32.store vrec vz32 offset=52
  i64.store vrec vz64 offset=56
  vh = call.cap 6 0 (i64) -> (i32) vinst (vrec)
  vs, vr = call.cap 6 1 (i32) -> (i64, i64) vinst (vh)
  return vr
}
}
"#;
        let parent_mod = temen_text::parse_module(parent_src).expect("parse parent");
        temen_verify::verify_module(&parent_mod).expect("verify parent");
        let parent_bytes = temen_encode::encode_module(&parent_mod);

        let cache_before = MODULE_WASM_CACHE
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .map_or(0, |m| m.len());
        let prev_grant = par_driver::mem_grant();
        par_driver::temen_set_mem_grant(1024 * 1024 * 1024);
        temen_onramp_stage_budget(-1, -1, -1);
        assert_eq!(temen_onramp_stage_memory_log2(29), 0);
        assert_eq!(
            temen_onramp_stage_module(
                b"child".as_ptr(),
                5,
                child_bytes.as_ptr(),
                child_bytes.len(),
            ),
            0
        );
        let opened = temen_coop_open(
            parent_bytes.as_ptr(),
            parent_bytes.len(),
            core::ptr::null(),
            0,
            0,
            core::ptr::null(),
            0,
            COOP_NO_REGIONS | COOP_CHILD_TIERUP | COOP_LEAF_SUSPENDS,
        );
        par_driver::temen_set_mem_grant(prev_grant);
        assert_eq!(opened, 0, "multi-vat suspends open must succeed");
        let ev = temen_coop_run();
        assert_eq!(ev, COOP_RUN_TIERUP, "child entry must tier up on spawn");
        let m = temen_coop_module();
        assert!(m >= 1, "child module index must be >= 1");
        assert_eq!(
            temen_coop_program_leaf(m),
            1,
            "COOP_LEAF_SUSPENDS child must report leaf=1 for JSPI bounce suspension"
        );
        assert!(
            temen_coop_program_wasm_len(m) > 0,
            "child wasm must be emitted"
        );
        let cache_after = MODULE_WASM_CACHE
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .map_or(0, |m| m.len());
        assert!(
            cache_after > cache_before,
            "child module emit must populate MODULE_WASM_CACHE"
        );
        // Deliver child's return value (42) to finish the parent cleanly.
        let ret_val: i64 = 42;
        temen_coop_deliver(&ret_val as *const i64, 1);
        assert_eq!(temen_coop_run(), COOP_RUN_DONE);
        assert_eq!(temen_coop_value(), 42);
        temen_coop_close();
    }

    #[test]
    fn parallel_and_coop_module_policies_both_admit_scalars_with_slot_types() {
        let src = r#"
memory 16
func () -> (i64) {
block 0 () {
  v0 = i32.const 20
  v1 = call 1 (v0)
  v2 = i64.extend_i32_s v1
  return v2
}
}
func (i32) -> (i32) {
block 0 (vx: i32) {
  v1 = i32.const 22
  v2 = i32.add vx v1
  return v2
}
}
"#;
        let m = temen_text::parse_module(src).expect("parse");
        temen_verify::verify_module(&m).expect("verify");
        let digest = [0x5Au8; 32];

        for (name, policy) in [
            ("parallel", ModuleEmitPolicy::parallel()),
            ("coop", ModuleEmitPolicy::coop(false, true)),
        ] {
            let emitted = emit_module_cached(digest, &m, policy)
                .unwrap_or_else(|| panic!("{name} emit succeeds"));
            assert_eq!(
                &*emitted.eligible,
                &[true, true],
                "{name} driver marshals scalar slot_types and admits (i32)->(i32)"
            );
            let st = emitted.slot_types.as_ref().expect("slot_types populated");
            assert!(st[0].0.is_empty() && st[0].1.is_empty());
            assert_eq!(st[1], (vec![0], vec![0]));
        }
        assert_eq!(
            ModuleEmitPolicy::parallel(),
            ModuleEmitPolicy::coop(true, true),
            "parallel and coop share identical ModuleEmitPolicy once serve state is preserved (#3558)"
        );
    }
}
