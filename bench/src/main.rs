//! Temen JIT vs. Wasmtime — the relative-performance harness (`DESIGN.md` §1a, AGENTS.md
//! "benchmark early, measured relative to wasm/Wasmtime").
//!
//! **Four lanes per compute kernel (the apples-to-apples comparison).** The same algorithm runs
//! as: **JIT** (our `temen-jit`, Cranelift), **wasm** (Wasmtime, also Cranelift — wasm32 + wasm64),
//! **interp** (our `temen-interp` reference interpreter — the *exact same IR* the JIT runs, so it is
//! the cleanest apples-to-apples lane: only the execution strategy differs), and **native** (the
//! algorithm hand-written once in Rust and compiled by `rustc`/LLVM straight into this binary — the
//! bare-metal *ceiling*, no VM and no per-run compile step). The C-frontend kernels (`alu_c`,
//! `locals_c`) make the "one source, every lane" story literal: a C program → chibicc IR → {interp,
//! JIT}, hand-paired WAT → wasm, and the equivalent native Rust → native. The interface kernels
//! (`hostcall`/`hostbuf`) stay JIT-vs-wasm only — a host boundary crossing has no pure-`native`
//! analog (`—` in those rows).
//!
//! Both VM engines lower the *same* algorithm through **Cranelift**, so this is a
//! like-for-like check of the design's perf thesis (§1a):
//!   - **steady-state compute → ≈ parity** ("we share the backend; we cannot out-run it on
//!     a tight inner loop"). A ratio near 1.0× is the expected, healthy result.
//!   - **cold start → we should be faster** ("SSA on the wire: no SSA reconstruction from a
//!     stack machine"). Source bytes → first result for a trivial program.
//!   - **memory: faster than wasm64, ~wash-or-worse than wasm32** (§1a). Our 64-bit window
//!     masks the final address (one `AND`); wasm32 gets the zero-instruction large-guard
//!     trick (so it wins), while wasm64 must emit an explicit bounds check per access (so a
//!     mask beats it). The memory kernel is therefore timed against *both* wasm memory types.
//!   - **interface / host calls → the "around-compute" axis** (§1a, the strongest claimed
//!     win). `hostcall` times a scalar `call.cap` round-trip vs a Wasmtime imported function;
//!     `hostbuf` times a zero-copy `(ptr,len)` **borrow buffer** the host reads in place (§7)
//!     vs a (cached-memory) wasm import doing the same read. Honest current state: scalar
//!     call.cap is *slower* (a generic arg-packing thunk; the devirtualize-to-direct-call
//!     win, D45, is deferred), while the zero-copy buffer path is *faster* (the host gets the
//!     window base for free). The larger §1a claim — vs the component model's lift/lower
//!     marshalling, and async rings — is a heavier comparison, not attempted here.
//!
//! Each kernel is written once in our IR text and once (or twice) in equivalent WAT; we
//! assert all engines agree on the result before timing (so we never benchmark a miscompile).
//! One kernel (`alu_c`) instead gets its IR from the **chibicc frontend** (the same recurrence
//! as `alu`, compiled from C), so its steady-state time tracks the **SSA-promotion win
//! end-to-end** — it should stay at ≈parity with `alu`; if a promotable loop body regressed to
//! memory it would drift toward the memory-bound path. It is skipped if the frontend can't build.
//!
//! Methodology (kept simple + dependency-light, like `crates/temen/src/bin/bench.rs`):
//!   - *compute* is isolated by **subtraction**: time the kernel at a large and a small
//!     iteration count and divide the difference by the iteration delta. For our engine each
//!     timed run recompiles, but compile cost is identical at both counts so it cancels; for
//!     Wasmtime the module is compiled once and only the call is timed. Either way the result
//!     is per-iteration steady-state compute.
//!   - the large count is sized per kernel so a sample runs about [`SAMPLE_SECS`] (#2634): at a
//!     fixed 2M iterations a sub-nanosecond kernel's sample ran under a millisecond, and one
//!     preemption moved it by tens of percent.
//!   - the JIT and wasm lanes run each kernel at [`LAYOUTS`] code layouts (#2634, #2749): a loop
//!     that straddles a 64-byte line can run 2× slower on either engine, so each lane is the mean
//!     over layouts that step the loop across a whole line, and the table shows the JIT's spread.
//!   - the binary itself builds with every function aligned to 64 bytes (`.cargo/config.toml`,
//!     #2779). Otherwise any change to the size of code in it moves the host code a lane runs,
//!     such as the `call.cap` thunk, within its cache line: `hostcall` moved ~15% that way.
//!   - every hand-written kernel's loop header exits on its `br_if`'s taken edge and falls through
//!     to the body, the shape temen's C frontend and wasm transpiler emit (#2754). The JIT now lays
//!     a loop out that way whichever edge its producer put the body on (#2758).
//!   - *cold start* times the whole path source → first result (n=0, so the loop body never
//!     runs but the full function is still compiled).
//!
//! This is a watch-it-over-time regression harness, not a statistical benchmark. Run with:
//!   cargo run --release                          # from bench/, human table
//!   cargo run --release -- --from-wasm           # Temen IR transpiled from the WAT (same bytes as wasm)
//!   cargo run --release -- --optimize            # run temen-opt over the Temen IR before the Temen lanes
//!   cargo run --release -- --csv                 # machine-readable line per kernel
//!   cargo run --release -- --save-baseline FILE  # record this CPU's ratios
//!   cargo run --release -- --check FILE           # rerun + flag any ratio regression
//!   cargo run --release -- --only call,fib        # just the named kernels
//!
//! **Over-time regression tracking (AGENTS.md "catch regressions one commit old").** The
//! absolute ns are machine-dependent, so the *tracked* quantity is a **ratio** per kernel: temen ÷
//! wasm32, ÷ wasm64 and ÷ cold Wasmtime, interp ÷ jit, and jit ÷ native. Ratios are far more
//! portable than the raw timings, but not across CPU models: the same commit's differ by up to 2×
//! between the nightly's runners (#728). So the committed file keeps a section of ratios per CPU
//! model, and `--save-baseline` writes the running CPU's. `--check` reruns and **exits non-zero**
//! if any ratio has grown past its own CPU's section by more than `--tol` (default 25%, i.e. temen
//! got relatively slower); on a CPU with no section it only reports. That band absorbs runner noise
//! while still catching a real regression (e.g. losing mask-elision moved `scatter` ≈1.21→1.53,
//! +26%; losing SSA promotion would be far larger). `--check`/`--save-baseline` default to
//! `--reps 5` (best-of, to stabilise the comparison); plain/`--csv` use one pass for speed.

mod crypto;
mod threads;

use std::cell::RefCell;
use std::hint::black_box;
use std::time::Instant;

use temen_interp::Value;
use temen_jit::{compile_and_run, JitOutcome};
use wasmtime::{Caller, Config, Engine, Instance, Linker, Memory, Module, Store, TypedFunc};

/// Wasmtime store state: the host-call buffer benchmark **caches the exported `Memory`** here
/// (populated after instantiation) so its host fn accesses linear memory without a per-call
/// `get_export("memory")` string lookup — the fair, perf-conscious wasm baseline. `None` for
/// compute kernels, which never touch host state.
type HostState = Option<Memory>;

struct Kernel {
    name: &'static str,
    /// Our IR text: `func (i64 n) -> (i64)`, entry = function 0.
    ir: &'static str,
    /// Core wasm32 (`(memory N)`): `(func (export "run") (param i64) (result i64))`. A memory
    /// kernel's accesses sit past the NULL guard `[0, 16384)` (#1094), at the words its IR uses
    /// (`offset=16384`), so `--from-wasm` runs the same bytes on temen (#2710).
    wat32: &'static str,
    /// Equivalent wasm64 (`(memory i64 N)`). Memory kernels exercise the real wasm64 bounds-check
    /// path; pure-compute kernels still carry a wasm64 twin (with a declared-but-unused memory) so
    /// every row has the column — there it just confirms wasm32≈wasm64 parity. `None` only for
    /// kernels with no wasm64 form at all (the host-call interface kernels).
    wat64: Option<&'static str>,
    /// The **native** lane: the same algorithm as a plain Rust `fn(n) -> result`, compiled by
    /// `rustc`/LLVM into this binary — the bare-metal ceiling (no VM, no per-run compile). Must
    /// return the *identical* value as the IR/WAT (the harness asserts it before timing). `None`
    /// for kernels with no pure-native analog (the `HostCall` interface kernels).
    native: Option<fn(i64) -> i64>,
    /// The least `(n_big, n_small)` span for the subtraction. `None` ⇒ the mode default (compute /
    /// host-call). [`sized_span`] lengthens the big end so a sample runs about [`SAMPLE_SECS`].
    n_span: Option<(i64, i64)>,
}

/// `(i64 n) -> i64`: an LCG-style recurrence over `n` iterations — a tight `i64` mul/add
/// inner loop, the "compute parity" case (no memory).
const ALU: Kernel = Kernel {
    name: "alu",
    ir: "\
func (i64) -> (i64) {
block 0 (v0: i64) {
  v1 = i64.const 0
  v2 = i64.const 0
  br 1(v0, v1, v2)
}
block 1 (v3: i64, v4: i64, v5: i64) {
  v6 = i64.ge_s v5 v3
  br_if v6 3(v4) 2(v3, v4, v5)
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
",
    wat32: r#"
(module
  (func (export "run") (param $n i64) (result i64)
    (local $acc i64) (local $i i64)
    (block $done
      (loop $loop
        (br_if $done (i64.ge_s (local.get $i) (local.get $n)))
        (local.set $acc
          (i64.add
            (i64.add
              (i64.mul (local.get $acc) (i64.const 6364136223846793005))
              (i64.const 1442695040888963407))
            (local.get $i)))
        (local.set $i (i64.add (local.get $i) (i64.const 1)))
        (br $loop)))
    (local.get $acc)))
"#,
    // A wasm64 twin for table completeness. `alu` touches no memory, so the only difference from
    // `wat32` is the declared `(memory i64 1)` (which makes it a genuine memory64 module) — the
    // compute lowers byte-identically, so this row confirms wasm32≈wasm64 parity for pure compute.
    wat64: Some(
        r#"
(module
  (memory i64 1)
  (func (export "run") (param $n i64) (result i64)
    (local $acc i64) (local $i i64)
    (block $done
      (loop $loop
        (br_if $done (i64.ge_s (local.get $i) (local.get $n)))
        (local.set $acc
          (i64.add
            (i64.add
              (i64.mul (local.get $acc) (i64.const 6364136223846793005))
              (i64.const 1442695040888963407))
            (local.get $i)))
        (local.set $i (i64.add (local.get $i) (i64.const 1)))
        (br $loop)))
    (local.get $acc)))
"#,
    ),
    native: Some(native_alu),
    n_span: None,
};

/// `(i64 n) -> i64`: a §17 `v128` compute loop — an `i32x4` accumulator gains `[1,2,3,4]`
/// each iteration, then a horizontal `extract_lane` sum. The "real hardware SIMD" datapoint
/// (D58): Temen lowers the lane add to one native SSE2/NEON `paddd`, exactly as Wasmtime does
/// (shared Cranelift). Result after `n` iters = (1+2+3+4)·n = 10n (mod 2^32), identical on
/// every engine (the harness asserts agreement before timing).
///
/// **Measured (a reference point, not a goal):** `simd` lands at **~1.0× of Wasmtime** — SIMD
/// *compute parity*, the shared-Cranelift "as fast as wasm" story (§1a/D36) extended to v128. Both
/// engines emit the same 25-byte loop, which runs at one cycle an iteration, or two where it straddles
/// a 64-byte line; timed at one layout per engine it read 2.0× (#2749), hence [`LAYOUTS`]. An
/// earlier version with its loop the other way round (see the kernels' loop shape, in the module
/// docs) read ~3×: one `paddd` is all the body there is to hide a second jump behind.
const SIMD: Kernel = Kernel {
    name: "simd",
    ir: "\
func (i64) -> (i64) {
block 0 (v0: i64) {
  v1 = i64.const 0
  v2 = v128.const 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
  br 1(v0, v1, v2)
}
block 1 (v0: i64, v1: i64, v2: v128) {
  v3 = i64.ge_s v1 v0
  br_if v3 2(v0, v1, v2) 3(v0, v1, v2)
}
block 2 (v0: i64, v1: i64, v2: v128) {
  v3 = i32x4.extract_lane 0 v2
  v4 = i32x4.extract_lane 1 v2
  v5 = i32.add v3 v4
  v6 = i32x4.extract_lane 2 v2
  v7 = i32x4.extract_lane 3 v2
  v8 = i32.add v6 v7
  v9 = i32.add v5 v8
  v10 = i64.extend_i32_u v9
  return v10
}
block 3 (v0: i64, v1: i64, v2: v128) {
  v3 = v128.const 1 0 0 0 2 0 0 0 3 0 0 0 4 0 0 0
  v4 = i32x4.add v2 v3
  v5 = i64.const 1
  v6 = i64.add v1 v5
  br 1(v0, v6, v4)
}
}

",
    wat32: r#"
(module
  (func (export "run") (param $n i64) (result i64)
    (local $i i64) (local $acc v128)
    (local.set $acc (v128.const i32x4 0 0 0 0))
    (block $done
      (loop $loop
        (br_if $done (i64.ge_s (local.get $i) (local.get $n)))
        (local.set $acc (i32x4.add (local.get $acc) (v128.const i32x4 1 2 3 4)))
        (local.set $i (i64.add (local.get $i) (i64.const 1)))
        (br $loop)))
    (i64.extend_i32_u
      (i32.add
        (i32.add (i32x4.extract_lane 0 (local.get $acc)) (i32x4.extract_lane 1 (local.get $acc)))
        (i32.add (i32x4.extract_lane 2 (local.get $acc)) (i32x4.extract_lane 3 (local.get $acc)))))))
"#,
    // A wasm64 twin for table completeness — like `alu`, `simd` touches no memory, so this only
    // adds a declared `(memory i64 1)`; the v128 compute lowers identically (wasm32≈wasm64).
    wat64: Some(
        r#"
(module
  (memory i64 1)
  (func (export "run") (param $n i64) (result i64)
    (local $i i64) (local $acc v128)
    (local.set $acc (v128.const i32x4 0 0 0 0))
    (block $done
      (loop $loop
        (br_if $done (i64.ge_s (local.get $i) (local.get $n)))
        (local.set $acc (i32x4.add (local.get $acc) (v128.const i32x4 1 2 3 4)))
        (local.set $i (i64.add (local.get $i) (i64.const 1)))
        (br $loop)))
    (i64.extend_i32_u
      (i32.add
        (i32.add (i32x4.extract_lane 0 (local.get $acc)) (i32x4.extract_lane 1 (local.get $acc)))
        (i32.add (i32x4.extract_lane 2 (local.get $acc)) (i32x4.extract_lane 3 (local.get $acc)))))))
"#,
    ),
    // No `native` lane: a fair native SIMD ceiling needs portable SIMD intrinsics (unstable in
    // Rust), and a *scalar* Rust loop is apples-to-oranges against the JIT's `paddd` lowering —
    // it would make the JIT look (misleadingly) faster than "native". `simd` stays a v128 reference
    // point on the interp/jit/wasm lanes.
    native: None,
    n_span: None,
};

/// `(i64 n) -> i64`: realistic 4×-unrolled §17 `v128` memory-streaming loop — each iteration loads
/// 4 contiguous 16-byte `i32x4` vectors (`[p+0]`, `[p+16]`, `[p+32]`, `[p+48]`), transforms each
/// with `v * [3,5,7,11] + [1,2,3,4]`, stores all 4 back, accumulates their sum, and advances a
/// pointer induction variable `p` across a 4 KiB L1-resident slice `[16384, 20480)`.
///
/// Exercises both real SIMD compute density (16 vector ops/iter, hiding the 2-insn safepoint) and
/// D74 `CheckedBases` sharing across all 8 `v128` memory accesses per iteration (#3292).
const SIMD_MEM: Kernel = Kernel {
    name: "simd_mem",
    ir: "\
memory 16
func (i64) -> (i64) {
block 0 (v0: i64) {
  v1 = i64.const 0
  v2 = i64.const 16384
  v3 = v128.const 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
  br 1(v0, v1, v2, v3)
}
block 1 (vn: i64, vi: i64, vp: i64, vacc: v128) {
  vdone = i64.ge_s vi vn
  br_if vdone 2(vacc) 3(vn, vi, vp, vacc)
}
block 2 (vacc: v128) {
  v0 = i32x4.extract_lane 0 vacc
  v1 = i32x4.extract_lane 1 vacc
  v2 = i32x4.extract_lane 2 vacc
  v3 = i32x4.extract_lane 3 vacc
  s0 = i32.add v0 v1
  s1 = i32.add v2 v3
  s2 = i32.add s0 s1
  r = i64.extend_i32_u s2
  return r
}
block 3 (vn: i64, vi: i64, vp: i64, vacc: v128) {
  vmul = v128.const 3 0 0 0 5 0 0 0 7 0 0 0 11 0 0 0
  vadd = v128.const 1 0 0 0 2 0 0 0 3 0 0 0 4 0 0 0
  a0 = v128.load vp offset=0
  a1 = v128.load vp offset=16
  a2 = v128.load vp offset=32
  a3 = v128.load vp offset=48
  m0 = i32x4.mul a0 vmul
  m1 = i32x4.mul a1 vmul
  m2 = i32x4.mul a2 vmul
  m3 = i32x4.mul a3 vmul
  b0 = i32x4.add m0 vadd
  b1 = i32x4.add m1 vadd
  b2 = i32x4.add m2 vadd
  b3 = i32x4.add m3 vadd
  v128.store vp b0 offset=0
  v128.store vp b1 offset=16
  v128.store vp b2 offset=32
  v128.store vp b3 offset=48
  t0 = i32x4.add b0 b1
  t1 = i32x4.add b2 b3
  t2 = i32x4.add t0 t1
  vacc2 = i32x4.add vacc t2
  v64 = i64.const 64
  vp1 = i64.add vp v64
  vend = i64.const 20480
  vwrap = i64.ge_s vp1 vend
  vbase = i64.const 16384
  vp2 = select vwrap vbase vp1
  vone = i64.const 1
  vi2 = i64.add vi vone
  br 1(vn, vi2, vp2, vacc2)
}
}
",
    wat32: r#"
(module
  (memory 1)
  (func (export "run") (param $n i64) (result i64)
    (local $i i64) (local $p i32) (local $acc v128)
    (local $b0 v128) (local $b1 v128) (local $b2 v128) (local $b3 v128)
    (local.set $p (i32.const 16384))
    (local.set $acc (v128.const i32x4 0 0 0 0))
    (block $done
      (loop $loop
        (br_if $done (i64.ge_s (local.get $i) (local.get $n)))
        (local.set $b0 (i32x4.add (i32x4.mul (v128.load offset=0 (local.get $p)) (v128.const i32x4 3 5 7 11)) (v128.const i32x4 1 2 3 4)))
        (local.set $b1 (i32x4.add (i32x4.mul (v128.load offset=16 (local.get $p)) (v128.const i32x4 3 5 7 11)) (v128.const i32x4 1 2 3 4)))
        (local.set $b2 (i32x4.add (i32x4.mul (v128.load offset=32 (local.get $p)) (v128.const i32x4 3 5 7 11)) (v128.const i32x4 1 2 3 4)))
        (local.set $b3 (i32x4.add (i32x4.mul (v128.load offset=48 (local.get $p)) (v128.const i32x4 3 5 7 11)) (v128.const i32x4 1 2 3 4)))
        (v128.store offset=0 (local.get $p) (local.get $b0))
        (v128.store offset=16 (local.get $p) (local.get $b1))
        (v128.store offset=32 (local.get $p) (local.get $b2))
        (v128.store offset=48 (local.get $p) (local.get $b3))
        (local.set $acc (i32x4.add (local.get $acc)
          (i32x4.add (i32x4.add (local.get $b0) (local.get $b1))
                     (i32x4.add (local.get $b2) (local.get $b3)))))
        (local.set $p (i32.add (local.get $p) (i32.const 64)))
        (local.set $p (select (i32.const 16384) (local.get $p) (i32.ge_s (local.get $p) (i32.const 20480))))
        (local.set $i (i64.add (local.get $i) (i64.const 1)))
        (br $loop)))
    (i64.extend_i32_u
      (i32.add
        (i32.add (i32x4.extract_lane 0 (local.get $acc)) (i32x4.extract_lane 1 (local.get $acc)))
        (i32.add (i32x4.extract_lane 2 (local.get $acc)) (i32x4.extract_lane 3 (local.get $acc)))))))
"#,
    wat64: Some(
        r#"
(module
  (memory i64 1)
  (func (export "run") (param $n i64) (result i64)
    (local $i i64) (local $p i64) (local $acc v128)
    (local $b0 v128) (local $b1 v128) (local $b2 v128) (local $b3 v128)
    (local.set $p (i64.const 16384))
    (local.set $acc (v128.const i32x4 0 0 0 0))
    (block $done
      (loop $loop
        (br_if $done (i64.ge_s (local.get $i) (local.get $n)))
        (local.set $b0 (i32x4.add (i32x4.mul (v128.load offset=0 (local.get $p)) (v128.const i32x4 3 5 7 11)) (v128.const i32x4 1 2 3 4)))
        (local.set $b1 (i32x4.add (i32x4.mul (v128.load offset=16 (local.get $p)) (v128.const i32x4 3 5 7 11)) (v128.const i32x4 1 2 3 4)))
        (local.set $b2 (i32x4.add (i32x4.mul (v128.load offset=32 (local.get $p)) (v128.const i32x4 3 5 7 11)) (v128.const i32x4 1 2 3 4)))
        (local.set $b3 (i32x4.add (i32x4.mul (v128.load offset=48 (local.get $p)) (v128.const i32x4 3 5 7 11)) (v128.const i32x4 1 2 3 4)))
        (v128.store offset=0 (local.get $p) (local.get $b0))
        (v128.store offset=16 (local.get $p) (local.get $b1))
        (v128.store offset=32 (local.get $p) (local.get $b2))
        (v128.store offset=48 (local.get $p) (local.get $b3))
        (local.set $acc (i32x4.add (local.get $acc)
          (i32x4.add (i32x4.add (local.get $b0) (local.get $b1))
                     (i32x4.add (local.get $b2) (local.get $b3)))))
        (local.set $p (i64.add (local.get $p) (i64.const 64)))
        (local.set $p (select (i64.const 16384) (local.get $p) (i64.ge_s (local.get $p) (i64.const 20480))))
        (local.set $i (i64.add (local.get $i) (i64.const 1)))
        (br $loop)))
    (i64.extend_i32_u
      (i32.add
        (i32.add (i32x4.extract_lane 0 (local.get $acc)) (i32x4.extract_lane 1 (local.get $acc)))
        (i32.add (i32x4.extract_lane 2 (local.get $acc)) (i32x4.extract_lane 3 (local.get $acc)))))))
"#,
    ),
    // No `native` lane (same rationale as `SIMD`): without `-C target-cpu=native` rustc targets
    // baseline SSE2 (no `pmulld`), which would make the JIT look misleadingly faster than native.
    native: None,
    n_span: None,
};

/// `(i64 n) -> i64`: store then load `i` through a windowed address each iteration, so the
/// memory path is exercised. Result = Σ i (independent of where it lands). Timed against
/// both wasm32 (i32 address + guard page) and wasm64 (i64 address + bounds check). The address is
/// provably in the window, so the lowering drops the mask: it runs at wasm32's speed and faster than
/// wasm64. (It read 1.5× wasm32 while its loop was written the other way round, #2754.)
const MEMSUM: Kernel = Kernel {
    name: "memsum",
    ir: "\
memory 16
func (i64) -> (i64) {
block 0 (v0: i64) {
  v1 = i64.const 0
  v2 = i64.const 0
  br 1(v0, v1, v2)
}
block 1 (v3: i64, v4: i64, v5: i64) {
  v6 = i64.ge_s v5 v3
  br_if v6 3(v4) 2(v3, v4, v5)
}
block 2 (v7: i64, v8: i64, v9: i64) {
  v10 = i64.const 1023
  v11 = i64.and v9 v10
  v12 = i64.const 8
  v13 = i64.mul v11 v12
  v14 = i64.const 16384
  v15 = i64.add v13 v14
  i64.store v15 v9
  v16 = i64.load v15
  v17 = i64.add v8 v16
  v18 = i64.const 1
  v19 = i64.add v9 v18
  br 1(v7, v17, v19)
}
block 3 (v20: i64) {
  return v20
}
}
",
    wat32: r#"
(module
  (memory 1)
  (func (export "run") (param $n i64) (result i64)
    (local $acc i64) (local $i i64) (local $addr i32)
    (block $done
      (loop $loop
        (br_if $done (i64.ge_s (local.get $i) (local.get $n)))
        (local.set $addr
          (i32.mul (i32.and (i32.wrap_i64 (local.get $i)) (i32.const 1023)) (i32.const 8)))
        (i64.store offset=16384 (local.get $addr) (local.get $i))
        (local.set $acc (i64.add (local.get $acc) (i64.load offset=16384 (local.get $addr))))
        (local.set $i (i64.add (local.get $i) (i64.const 1)))
        (br $loop)))
    (local.get $acc)))
"#,
    wat64: Some(
        r#"
(module
  (memory i64 1)
  (func (export "run") (param $n i64) (result i64)
    (local $acc i64) (local $i i64) (local $addr i64)
    (block $done
      (loop $loop
        (br_if $done (i64.ge_s (local.get $i) (local.get $n)))
        (local.set $addr
          (i64.mul (i64.and (local.get $i) (i64.const 1023)) (i64.const 8)))
        (i64.store offset=16384 (local.get $addr) (local.get $i))
        (local.set $acc (i64.add (local.get $acc) (i64.load offset=16384 (local.get $addr))))
        (local.set $i (i64.add (local.get $i) (i64.const 1)))
        (br $loop)))
    (local.get $acc)))
"#,
    ),
    native: Some(native_memsum),
    n_span: None,
};

/// `(i64 n) -> i64`: repeated 48-byte `mem.copy` between distinct slots in `[16384, 49152)` (#3010).
/// Measures the JIT's bulk-memory copy lowering (`krt_mem_copy` vs inline small-copy, #3575) against
/// Wasmtime's `memory.copy` on wasm32 and wasm64.
const MEMCOPY_SMALL: Kernel = Kernel {
    name: "memcopy_small",
    ir: "\
memory 16
func (i64) -> (i64) {
block 0 (v0: i64) {
  v1 = i64.const 0
  v2 = i64.const 0
  br 1(v0, v1, v2)
}
block 1 (v3: i64, v4: i64, v5: i64) {
  v6 = i64.ge_s v5 v3
  br_if v6 3(v4) 2(v3, v4, v5)
}
block 2 (v7: i64, v8: i64, v9: i64) {
  v10 = i64.const 255
  v11 = i64.and v9 v10
  v12 = i64.const 64
  v13 = i64.mul v11 v12
  v14 = i64.const 16384
  v15 = i64.add v13 v14
  v16 = i64.const 32768
  v17 = i64.add v13 v16
  i64.store v15 v9
  v18 = i64.const 48
  mem.copy v17 v15 v18
  v19 = i64.load v17
  v20 = i64.add v8 v19
  v21 = i64.const 1
  v22 = i64.add v9 v21
  br 1(v7, v20, v22)
}
block 3 (v23: i64) {
  return v23
}
}
",
    wat32: r#"
(module
  (memory 1)
  (func (export "run") (param $n i64) (result i64)
    (local $acc i64) (local $i i64) (local $off i32) (local $src i32) (local $dst i32)
    (block $done
      (loop $loop
        (br_if $done (i64.ge_s (local.get $i) (local.get $n)))
        (local.set $off (i32.mul (i32.and (i32.wrap_i64 (local.get $i)) (i32.const 255)) (i32.const 64)))
        (local.set $src (i32.add (local.get $off) (i32.const 16384)))
        (local.set $dst (i32.add (local.get $off) (i32.const 32768)))
        (i64.store (local.get $src) (local.get $i))
        (memory.copy (local.get $dst) (local.get $src) (i32.const 48))
        (local.set $acc (i64.add (local.get $acc) (i64.load (local.get $dst))))
        (local.set $i (i64.add (local.get $i) (i64.const 1)))
        (br $loop)))
    (local.get $acc)))
"#,
    wat64: Some(
        r#"
(module
  (memory i64 1)
  (func (export "run") (param $n i64) (result i64)
    (local $acc i64) (local $i i64) (local $off i64) (local $src i64) (local $dst i64)
    (block $done
      (loop $loop
        (br_if $done (i64.ge_s (local.get $i) (local.get $n)))
        (local.set $off (i64.mul (i64.and (local.get $i) (i64.const 255)) (i64.const 64)))
        (local.set $src (i64.add (local.get $off) (i64.const 16384)))
        (local.set $dst (i64.add (local.get $off) (i64.const 32768)))
        (i64.store (local.get $src) (local.get $i))
        (memory.copy (local.get $dst) (local.get $src) (i64.const 48))
        (local.set $acc (i64.add (local.get $acc) (i64.load (local.get $dst))))
        (local.set $i (i64.add (local.get $i) (i64.const 1)))
        (br $loop)))
    (local.get $acc)))
"#,
    ),
    native: Some(native_memcopy_small),
    n_span: None,
};

/// `(i64 n) -> i64`: repeated 48-byte `mem.fill` in `[16384, 32768)` (#3010).
/// Measures the JIT's bulk-memory fill lowering (`krt_mem_fill` vs inline small-fill, #3575) against
/// Wasmtime's `memory.fill` on wasm32 and wasm64.
const MEMFILL_SMALL: Kernel = Kernel {
    name: "memfill_small",
    ir: "\
memory 16
func (i64) -> (i64) {
block 0 (v0: i64) {
  v1 = i64.const 0
  v2 = i64.const 0
  br 1(v0, v1, v2)
}
block 1 (v3: i64, v4: i64, v5: i64) {
  v6 = i64.ge_s v5 v3
  br_if v6 3(v4) 2(v3, v4, v5)
}
block 2 (v7: i64, v8: i64, v9: i64) {
  v10 = i64.const 255
  v11 = i64.and v9 v10
  v12 = i64.const 64
  v13 = i64.mul v11 v12
  v14 = i64.const 16384
  v15 = i64.add v13 v14
  v16 = i32.wrap_i64 v11
  v17 = i64.const 48
  mem.fill v15 v16 v17
  v18 = i64.const 40
  v19 = i64.add v15 v18
  v20 = i64.load v19
  v21 = i64.add v8 v20
  v22 = i64.const 1
  v23 = i64.add v9 v22
  br 1(v7, v21, v23)
}
block 3 (v24: i64) {
  return v24
}
}
",
    wat32: r#"
(module
  (memory 1)
  (func (export "run") (param $n i64) (result i64)
    (local $acc i64) (local $i i64) (local $b i32) (local $dst i32)
    (block $done
      (loop $loop
        (br_if $done (i64.ge_s (local.get $i) (local.get $n)))
        (local.set $b (i32.and (i32.wrap_i64 (local.get $i)) (i32.const 255)))
        (local.set $dst (i32.add (i32.mul (local.get $b) (i32.const 64)) (i32.const 16384)))
        (memory.fill (local.get $dst) (local.get $b) (i32.const 48))
        (local.set $acc (i64.add (local.get $acc) (i64.load offset=40 (local.get $dst))))
        (local.set $i (i64.add (local.get $i) (i64.const 1)))
        (br $loop)))
    (local.get $acc)))
"#,
    wat64: Some(
        r#"
(module
  (memory i64 1)
  (func (export "run") (param $n i64) (result i64)
    (local $acc i64) (local $i i64) (local $b i64) (local $dst i64)
    (block $done
      (loop $loop
        (br_if $done (i64.ge_s (local.get $i) (local.get $n)))
        (local.set $b (i64.and (local.get $i) (i64.const 255)))
        (local.set $dst (i64.add (i64.mul (local.get $b) (i64.const 64)) (i64.const 16384)))
        (memory.fill (local.get $dst) (i32.wrap_i64 (local.get $b)) (i64.const 48))
        (local.set $acc (i64.add (local.get $acc) (i64.load offset=40 (local.get $dst))))
        (local.set $i (i64.add (local.get $i) (i64.const 1)))
        (br $loop)))
    (local.get $acc)))
"#,
    ),
    native: Some(native_memfill_small),
    n_span: None,
};

const KERNELS: &[Kernel] = &[
    ALU,
    MEMSUM,
    SCATTER,
    MEMCOPY_SMALL,
    MEMFILL_SMALL,
    SIMD,
    SIMD_MEM,
    FLOAT,
    CALLI,
    CALLI_POLY,
    CALL,
    FIB,
    CACHE,
];

/// `(i64 n) -> i64`: like `memsum` but the store and the load go to **different, per-iter
/// varying** slots — write slot `(i·M1)&1023`, read slot `(i·M2)&1023` (M1,M2 odd, so each
/// is a bijection mod 1024 → scattered across all slots). This defeats the same-address
/// bounds-check CSE/prefetch that `memsum` allowed, so it's the harder, more realistic test
/// of "mask vs bounds check" — does our memory gap survive when accesses are varied?
const SCATTER: Kernel = Kernel {
    name: "scatter",
    ir: "\
memory 16
func (i64) -> (i64) {
block 0 (v0: i64) {
  v1 = i64.const 0
  v2 = i64.const 0
  br 1(v0, v1, v2)
}
block 1 (v3: i64, v4: i64, v5: i64) {
  v6 = i64.ge_s v5 v3
  br_if v6 3(v4) 2(v3, v4, v5)
}
block 2 (v7: i64, v8: i64, v9: i64) {
  v10 = i64.const 2654435761
  v11 = i64.mul v9 v10
  v12 = i64.const 1023
  v13 = i64.and v11 v12
  v14 = i64.const 8
  v15 = i64.mul v13 v14
  v16 = i64.const 16384
  v17 = i64.add v15 v16
  i64.store v17 v9
  v18 = i64.const 2246822519
  v19 = i64.mul v9 v18
  v20 = i64.and v19 v12
  v21 = i64.mul v20 v14
  v22 = i64.add v21 v16
  v23 = i64.load v22
  v24 = i64.add v8 v23
  v25 = i64.const 1
  v26 = i64.add v9 v25
  br 1(v7, v24, v26)
}
block 3 (v27: i64) {
  return v27
}
}
",
    wat32: r#"
(module
  (memory 1)
  (func (export "run") (param $n i64) (result i64)
    (local $acc i64) (local $i i64)
    (block $done
      (loop $loop
        (br_if $done (i64.ge_s (local.get $i) (local.get $n)))
        (i64.store offset=16384
          (i32.mul (i32.and (i32.wrap_i64 (i64.mul (local.get $i) (i64.const 2654435761)))
                            (i32.const 1023)) (i32.const 8))
          (local.get $i))
        (local.set $acc
          (i64.add (local.get $acc)
            (i64.load offset=16384
              (i32.mul (i32.and (i32.wrap_i64 (i64.mul (local.get $i) (i64.const 2246822519)))
                                (i32.const 1023)) (i32.const 8)))))
        (local.set $i (i64.add (local.get $i) (i64.const 1)))
        (br $loop)))
    (local.get $acc)))
"#,
    wat64: Some(
        r#"
(module
  (memory i64 1)
  (func (export "run") (param $n i64) (result i64)
    (local $acc i64) (local $i i64)
    (block $done
      (loop $loop
        (br_if $done (i64.ge_s (local.get $i) (local.get $n)))
        (i64.store offset=16384
          (i64.mul (i64.and (i64.mul (local.get $i) (i64.const 2654435761))
                            (i64.const 1023)) (i64.const 8))
          (local.get $i))
        (local.set $acc
          (i64.add (local.get $acc)
            (i64.load offset=16384
              (i64.mul (i64.and (i64.mul (local.get $i) (i64.const 2246822519))
                                (i64.const 1023)) (i64.const 8)))))
        (local.set $i (i64.add (local.get $i) (i64.const 1)))
        (br $loop)))
    (local.get $acc)))
"#,
    ),
    native: Some(native_scatter),
    n_span: None,
};

/// `(i64 n) -> i64`: an **f64 compute** loop — a bounded recurrence `acc = acc*0.5 + (i & 1023)`,
/// returning `i64.reinterpret_f64(acc)` so the f64 result slots into the harness's `(i64) -> i64`
/// comparison as raw bits. Pure `fmul`/`fadd`/`convert` in a fixed order ⇒ every engine (and native
/// Rust, which does not fuse `a*b+c` to an FMA) produces a **bit-identical** result, so the
/// cross-check is exact. The first FP kernel — tracks f64 lowering on all four lanes.
const FLOAT: Kernel = Kernel {
    name: "float",
    ir: "\
func (i64) -> (i64) {
block 0 (v0: i64) {
  v1 = f64.const 0.0
  v2 = i64.const 0
  br 1(v0, v1, v2)
}
block 1 (v3: i64, v4: f64, v5: i64) {
  v6 = i64.ge_s v5 v3
  br_if v6 3(v4) 2(v3, v4, v5)
}
block 2 (v7: i64, v8: f64, v9: i64) {
  v10 = i64.const 1023
  v11 = i64.and v9 v10
  v12 = f64.convert_i64_s v11
  v13 = f64.const 0.5
  v14 = f64.mul v8 v13
  v15 = f64.add v14 v12
  v16 = i64.const 1
  v17 = i64.add v9 v16
  br 1(v7, v15, v17)
}
block 3 (v18: f64) {
  v19 = i64.reinterpret_f64 v18
  return v19
}
}
",
    wat32: r#"
(module
  (func (export "run") (param $n i64) (result i64)
    (local $acc f64) (local $i i64)
    (local.set $acc (f64.const 0))
    (block $done
      (loop $loop
        (br_if $done (i64.ge_s (local.get $i) (local.get $n)))
        (local.set $acc
          (f64.add
            (f64.mul (local.get $acc) (f64.const 0.5))
            (f64.convert_i64_s (i64.and (local.get $i) (i64.const 1023)))))
        (local.set $i (i64.add (local.get $i) (i64.const 1)))
        (br $loop)))
    (i64.reinterpret_f64 (local.get $acc))))
"#,
    // wasm64 twin for completeness (no memory ⇒ a declared-but-unused `(memory i64 1)`).
    wat64: Some(
        r#"
(module
  (memory i64 1)
  (func (export "run") (param $n i64) (result i64)
    (local $acc f64) (local $i i64)
    (local.set $acc (f64.const 0))
    (block $done
      (loop $loop
        (br_if $done (i64.ge_s (local.get $i) (local.get $n)))
        (local.set $acc
          (f64.add
            (f64.mul (local.get $acc) (f64.const 0.5))
            (f64.convert_i64_s (i64.and (local.get $i) (i64.const 1023)))))
        (local.set $i (i64.add (local.get $i) (i64.const 1)))
        (br $loop)))
    (i64.reinterpret_f64 (local.get $acc))))
"#,
    ),
    native: Some(native_float),
    n_span: None,
};

/// `(i64 n) -> i64`: a **`call.dyn` dispatch** loop — each iteration calls a leaf `x -> x+1`
/// through the function table (slot 1 = the leaf), accumulating, so the timing isolates the §3c
/// table-dispatch cost (mask + type-id check) vs a Wasmtime `call_indirect`. Result = Σ (i+1).
const CALLI: Kernel = Kernel {
    name: "calli",
    ir: "\
func (i64) -> (i64) {
block 0 (v0: i64) {
  v1 = i64.const 0
  v2 = i64.const 0
  br 1(v0, v1, v2)
}
block 1 (v3: i64, v4: i64, v5: i64) {
  v6 = i64.ge_s v5 v3
  br_if v6 3(v4) 2(v3, v4, v5)
}
block 2 (v7: i64, v8: i64, v9: i64) {
  v10 = i32.const 1
  v11 = call.dyn (i64) -> (i64) v10 (v9)
  v12 = i64.add v8 v11
  v13 = i64.const 1
  v14 = i64.add v9 v13
  br 1(v7, v12, v14)
}
block 3 (v15: i64) {
  return v15
}
}
func (i64) -> (i64) {
block 0 (v0: i64) {
  v1 = i64.const 1
  v2 = i64.add v0 v1
  return v2
}
}
",
    wat32: r#"
(module
  (type $sig (func (param i64) (result i64)))
  (table 2 funcref)
  (elem (i32.const 1) $leaf)
  (func $leaf (type $sig) (i64.add (local.get 0) (i64.const 1)))
  (func (export "run") (param $n i64) (result i64)
    (local $acc i64) (local $i i64)
    (block $done
      (loop $loop
        (br_if $done (i64.ge_s (local.get $i) (local.get $n)))
        (local.set $acc
          (i64.add (local.get $acc)
            (call_indirect (type $sig) (local.get $i) (i32.const 1))))
        (local.set $i (i64.add (local.get $i) (i64.const 1)))
        (br $loop)))
    (local.get $acc)))
"#,
    // wasm64 twin for completeness (the table is unaffected by memory64; add a dummy memory).
    wat64: Some(
        r#"
(module
  (memory i64 1)
  (type $sig (func (param i64) (result i64)))
  (table 2 funcref)
  (elem (i32.const 1) $leaf)
  (func $leaf (type $sig) (i64.add (local.get 0) (i64.const 1)))
  (func (export "run") (param $n i64) (result i64)
    (local $acc i64) (local $i i64)
    (block $done
      (loop $loop
        (br_if $done (i64.ge_s (local.get $i) (local.get $n)))
        (local.set $acc
          (i64.add (local.get $acc)
            (call_indirect (type $sig) (local.get $i) (i32.const 1))))
        (local.set $i (i64.add (local.get $i) (i64.const 1)))
        (br $loop)))
    (local.get $acc)))
"#,
    ),
    native: Some(native_calli),
    n_span: None,
};

/// `(i64 n) -> i64`: a **polymorphic `call.dyn`** loop — like `calli`, but each iteration calls one
/// of four leaves `x -> x + k` (slots 1–4), picked by the top two bits of a 64-bit LCG, so the
/// target is unpredictable. A mispredicted indirect call waits for the table's loads to resolve its
/// target, which `calli`'s one hot target hides behind the branch predictor (#2680).
const CALLI_POLY: Kernel = Kernel {
    name: "calli_poly",
    ir: "\
func (i64) -> (i64) {
block 0 (v0: i64) {
  v1 = i64.const 0
  v2 = i64.const 0
  v3 = i64.const 1
  br 1(v0, v1, v2, v3)
}
block 1 (v4: i64, v5: i64, v6: i64, v7: i64) {
  v8 = i64.ge_s v6 v4
  br_if v8 3(v5) 2(v4, v5, v6, v7)
}
block 2 (v9: i64, v10: i64, v11: i64, v12: i64) {
  v13 = i64.const 6364136223846793005
  v14 = i64.mul v12 v13
  v15 = i64.const 1442695040888963407
  v16 = i64.add v14 v15
  v17 = i64.const 62
  v18 = i64.shr_u v16 v17
  v19 = i32.wrap_i64 v18
  v20 = i32.const 1
  v21 = i32.add v19 v20
  v22 = call.dyn (i64) -> (i64) v21 (v11)
  v23 = i64.add v10 v22
  v24 = i64.const 1
  v25 = i64.add v11 v24
  br 1(v9, v23, v25, v16)
}
block 3 (v26: i64) {
  return v26
}
}
func (i64) -> (i64) {
block 0 (v0: i64) {
  v1 = i64.const 1
  v2 = i64.add v0 v1
  return v2
}
}
func (i64) -> (i64) {
block 0 (v0: i64) {
  v1 = i64.const 2
  v2 = i64.add v0 v1
  return v2
}
}
func (i64) -> (i64) {
block 0 (v0: i64) {
  v1 = i64.const 3
  v2 = i64.add v0 v1
  return v2
}
}
func (i64) -> (i64) {
block 0 (v0: i64) {
  v1 = i64.const 4
  v2 = i64.add v0 v1
  return v2
}
}
",
    wat32: r#"
(module
  (type $sig (func (param i64) (result i64)))
  (table 5 funcref)
  (elem (i32.const 1) $l1 $l2 $l3 $l4)
  (func $l1 (type $sig) (i64.add (local.get 0) (i64.const 1)))
  (func $l2 (type $sig) (i64.add (local.get 0) (i64.const 2)))
  (func $l3 (type $sig) (i64.add (local.get 0) (i64.const 3)))
  (func $l4 (type $sig) (i64.add (local.get 0) (i64.const 4)))
  (func (export "run") (param $n i64) (result i64)
    (local $acc i64) (local $i i64) (local $x i64)
    (local.set $x (i64.const 1))
    (block $done
      (loop $loop
        (br_if $done (i64.ge_s (local.get $i) (local.get $n)))
        (local.set $x
          (i64.add (i64.mul (local.get $x) (i64.const 6364136223846793005))
                   (i64.const 1442695040888963407)))
        (local.set $acc
          (i64.add (local.get $acc)
            (call_indirect (type $sig) (local.get $i)
              (i32.add (i32.wrap_i64 (i64.shr_u (local.get $x) (i64.const 62)))
                       (i32.const 1)))))
        (local.set $i (i64.add (local.get $i) (i64.const 1)))
        (br $loop)))
    (local.get $acc)))
"#,
    wat64: Some(
        r#"
(module
  (memory i64 1)
  (type $sig (func (param i64) (result i64)))
  (table 5 funcref)
  (elem (i32.const 1) $l1 $l2 $l3 $l4)
  (func $l1 (type $sig) (i64.add (local.get 0) (i64.const 1)))
  (func $l2 (type $sig) (i64.add (local.get 0) (i64.const 2)))
  (func $l3 (type $sig) (i64.add (local.get 0) (i64.const 3)))
  (func $l4 (type $sig) (i64.add (local.get 0) (i64.const 4)))
  (func (export "run") (param $n i64) (result i64)
    (local $acc i64) (local $i i64) (local $x i64)
    (local.set $x (i64.const 1))
    (block $done
      (loop $loop
        (br_if $done (i64.ge_s (local.get $i) (local.get $n)))
        (local.set $x
          (i64.add (i64.mul (local.get $x) (i64.const 6364136223846793005))
                   (i64.const 1442695040888963407)))
        (local.set $acc
          (i64.add (local.get $acc)
            (call_indirect (type $sig) (local.get $i)
              (i32.add (i32.wrap_i64 (i64.shr_u (local.get $x) (i64.const 62)))
                       (i32.const 1)))))
        (local.set $i (i64.add (local.get $i) (i64.const 1)))
        (br $loop)))
    (local.get $acc)))
"#,
    ),
    native: Some(native_calli_poly),
    n_span: None,
};

/// `(i64 n) -> i64`: a **direct `call`** loop — `calli` with a direct call of the leaf `x -> x+1`,
/// against a Wasmtime `call`. The JIT reaches a direct callee through its code word (#2594), and this
/// is that path in a loop. Result = Σ (i+1).
const CALL: Kernel = Kernel {
    name: "call",
    ir: "\
func (i64) -> (i64) {
block 0 (v0: i64) {
  v1 = i64.const 0
  v2 = i64.const 0
  br 1(v0, v1, v2)
}
block 1 (v3: i64, v4: i64, v5: i64) {
  v6 = i64.ge_s v5 v3
  br_if v6 3(v4) 2(v3, v4, v5)
}
block 2 (v7: i64, v8: i64, v9: i64) {
  v10 = call 1 (v9)
  v11 = i64.add v8 v10
  v12 = i64.const 1
  v13 = i64.add v9 v12
  br 1(v7, v11, v13)
}
block 3 (v14: i64) {
  return v14
}
}
func (i64) -> (i64) {
block 0 (v0: i64) {
  v1 = i64.const 1
  v2 = i64.add v0 v1
  return v2
}
}
",
    wat32: r#"
(module
  (func $leaf (param i64) (result i64) (i64.add (local.get 0) (i64.const 1)))
  (func (export "run") (param $n i64) (result i64)
    (local $acc i64) (local $i i64)
    (block $done
      (loop $loop
        (br_if $done (i64.ge_s (local.get $i) (local.get $n)))
        (local.set $acc (i64.add (local.get $acc) (call $leaf (local.get $i))))
        (local.set $i (i64.add (local.get $i) (i64.const 1)))
        (br $loop)))
    (local.get $acc)))
"#,
    wat64: Some(
        r#"
(module
  (memory i64 1)
  (func $leaf (param i64) (result i64) (i64.add (local.get 0) (i64.const 1)))
  (func (export "run") (param $n i64) (result i64)
    (local $acc i64) (local $i i64)
    (block $done
      (loop $loop
        (br_if $done (i64.ge_s (local.get $i) (local.get $n)))
        (local.set $acc (i64.add (local.get $acc) (call $leaf (local.get $i))))
        (local.set $i (i64.add (local.get $i) (i64.const 1)))
        (br $loop)))
    (local.get $acc)))
"#,
    ),
    native: Some(native_call),
    n_span: None,
};

/// `(i64 n) -> i64`: **recursion** — each iteration adds `fib(12)`, 465 direct calls deep in a call
/// tree, so calls and returns are most of the work. Unlike `call`'s loop, no call site repeats
/// within a frame, so nothing about reaching the callee can be hoisted. Result = 144·n. An iteration
/// takes about a microsecond, so the span starts small: at the default's 2 M iterations a sample ran
/// for seconds.
const FIB: Kernel = Kernel {
    name: "fib",
    ir: "\
func (i64) -> (i64) {
block 0 (v0: i64) {
  v1 = i64.const 0
  v2 = i64.const 0
  br 1(v0, v1, v2)
}
block 1 (v3: i64, v4: i64, v5: i64) {
  v6 = i64.ge_s v5 v3
  br_if v6 3(v4) 2(v3, v4, v5)
}
block 2 (v7: i64, v8: i64, v9: i64) {
  v10 = i64.const 12
  v11 = call 1 (v10)
  v12 = i64.add v8 v11
  v13 = i64.const 1
  v14 = i64.add v9 v13
  br 1(v7, v12, v14)
}
block 3 (v15: i64) {
  return v15
}
}
func (i64) -> (i64) {
block 0 (v0: i64) {
  v1 = i64.const 2
  v2 = i64.lt_s v0 v1
  br_if v2 1(v0) 2(v0)
}
block 1 (v3: i64) {
  return v3
}
block 2 (v4: i64) {
  v5 = i64.const 1
  v6 = i64.sub v4 v5
  v7 = call 1 (v6)
  v8 = i64.const 2
  v9 = i64.sub v4 v8
  v10 = call 1 (v9)
  v11 = i64.add v7 v10
  return v11
}
}
",
    wat32: r#"
(module
  (func $fib (param $x i64) (result i64)
    (if (result i64) (i64.lt_s (local.get $x) (i64.const 2))
      (then (local.get $x))
      (else (i64.add (call $fib (i64.sub (local.get $x) (i64.const 1)))
                     (call $fib (i64.sub (local.get $x) (i64.const 2)))))))
  (func (export "run") (param $n i64) (result i64)
    (local $acc i64) (local $i i64)
    (block $done
      (loop $loop
        (br_if $done (i64.ge_s (local.get $i) (local.get $n)))
        (local.set $acc (i64.add (local.get $acc) (call $fib (i64.const 12))))
        (local.set $i (i64.add (local.get $i) (i64.const 1)))
        (br $loop)))
    (local.get $acc)))
"#,
    wat64: Some(
        r#"
(module
  (memory i64 1)
  (func $fib (param $x i64) (result i64)
    (if (result i64) (i64.lt_s (local.get $x) (i64.const 2))
      (then (local.get $x))
      (else (i64.add (call $fib (i64.sub (local.get $x) (i64.const 1)))
                     (call $fib (i64.sub (local.get $x) (i64.const 2)))))))
  (func (export "run") (param $n i64) (result i64)
    (local $acc i64) (local $i i64)
    (block $done
      (loop $loop
        (br_if $done (i64.ge_s (local.get $i) (local.get $n)))
        (local.set $acc (i64.add (local.get $acc) (call $fib (i64.const 12))))
        (local.set $i (i64.add (local.get $i) (i64.const 1)))
        (br $loop)))
    (local.get $acc)))
"#,
    ),
    native: Some(native_fib),
    n_span: Some((2_000, 100)),
};

/// `(i64 n) -> i64`: a **memory-latency** loop — like `scatter` but over a 1 MiB array (mask
/// `0x1FFFF` ⇒ 128 Ki `i64` slots), so the hashed store/load addresses miss L1/L2 (and on smaller
/// machines L3). The interesting question: temen's confinement mask (§4) is ~one `AND`; once an access
/// is memory-latency-bound the mask hides in the miss shadow, so temen should **track wasm** here even
/// though `locals_c`'s in-cache mask shows a gap.
///
/// **Warm-buffer methodology (why this kernel needs a custom span).** temen allocates a *fresh* window
/// per run (no warm-window API), so a naive small/large subtraction would leave temen paying page-fault
/// + cold-cache cost that Wasmtime (which reuses one warm `Store` across timing iterations) does not —
/// an apples-to-oranges result. The fix: a **saturating `n_span`** — both `n_small` and `n_big` are
/// large enough that *every* page is faulted and the cache reaches steady state in **both**, so that
/// fixed transient is identical for the two and cancels in the subtraction, isolating steady-state
/// memory-bound compute on every lane. `native` likewise reuses a thread-local warm buffer (so it
/// isn't re-zeroed per call). `n_span.is_some()` also selects reduced per-call iteration counts (each
/// iteration is ~tens of ns, so the loop would otherwise take seconds).
const CACHE: Kernel = Kernel {
    name: "cache",
    ir: "\
memory 21
func (i64) -> (i64) {
block 0 (v0: i64) {
  v1 = i64.const 0
  v2 = i64.const 0
  br 1(v0, v1, v2)
}
block 1 (v3: i64, v4: i64, v5: i64) {
  v6 = i64.ge_s v5 v3
  br_if v6 3(v4) 2(v3, v4, v5)
}
block 2 (v7: i64, v8: i64, v9: i64) {
  v10 = i64.const 2654435761
  v11 = i64.mul v9 v10
  v12 = i64.const 131071
  v13 = i64.and v11 v12
  v14 = i64.const 8
  v15 = i64.mul v13 v14
  v16 = i64.const 16384
  v17 = i64.add v15 v16
  i64.store v17 v9
  v18 = i64.const 2246822519
  v19 = i64.mul v9 v18
  v20 = i64.and v19 v12
  v21 = i64.mul v20 v14
  v22 = i64.add v21 v16
  v23 = i64.load v22
  v24 = i64.add v8 v23
  v25 = i64.const 1
  v26 = i64.add v9 v25
  br 1(v7, v24, v26)
}
block 3 (v27: i64) {
  return v27
}
}
",
    wat32: r#"
(module
  (memory 17)
  (func (export "run") (param $n i64) (result i64)
    (local $acc i64) (local $i i64)
    (block $done
      (loop $loop
        (br_if $done (i64.ge_s (local.get $i) (local.get $n)))
        (i64.store offset=16384
          (i32.mul (i32.and (i32.wrap_i64 (i64.mul (local.get $i) (i64.const 2654435761)))
                            (i32.const 131071)) (i32.const 8))
          (local.get $i))
        (local.set $acc
          (i64.add (local.get $acc)
            (i64.load offset=16384
              (i32.mul (i32.and (i32.wrap_i64 (i64.mul (local.get $i) (i64.const 2246822519)))
                                (i32.const 131071)) (i32.const 8)))))
        (local.set $i (i64.add (local.get $i) (i64.const 1)))
        (br $loop)))
    (local.get $acc)))
"#,
    wat64: Some(
        r#"
(module
  (memory i64 17)
  (func (export "run") (param $n i64) (result i64)
    (local $acc i64) (local $i i64)
    (block $done
      (loop $loop
        (br_if $done (i64.ge_s (local.get $i) (local.get $n)))
        (i64.store offset=16384
          (i64.mul (i64.and (i64.mul (local.get $i) (i64.const 2654435761))
                            (i64.const 131071)) (i64.const 8))
          (local.get $i))
        (local.set $acc
          (i64.add (local.get $acc)
            (i64.load offset=16384
              (i64.mul (i64.and (i64.mul (local.get $i) (i64.const 2246822519))
                                (i64.const 131071)) (i64.const 8)))))
        (local.set $i (i64.add (local.get $i) (i64.const 1)))
        (br $loop)))
    (local.get $acc)))
"#,
    ),
    native: Some(native_cache),
    // Saturating span: both ends fault every page + reach cache steady state, so that fixed
    // transient cancels (see the kernel doc).
    n_span: Some((800_000, 400_000)),
};

const N_SMALL: i64 = 1_000;
const N_BIG: i64 = 2_000_000;
/// #2634 — how long one sample (one timed run at the big end of a span) aims to run. At a fixed 2M
/// iterations a sub-nanosecond kernel's sample ran under a millisecond, beside a JIT compile of about
/// as much, so one preemption moved it by tens of percent.
const SAMPLE_SECS: f64 = 0.03;
/// Timed runs per sample, after one warm-up ([`per_call`]).
const PER_SAMPLE: u32 = 3;
/// #2634, #2749 — how many code layouts the JIT and wasm lanes time each kernel at ([`padded`],
/// [`padded_wat`]), two padding units (about 14 bytes) apart. A loop that straddles a 64-byte line can
/// run 2× slower on either engine, so one layout's time says as much about where the loop landed as
/// about the code. Five layouts step it across a whole line, and each lane reports their mean, which
/// code that moves leaves where it was: a move turns the layouts through the line. A median jumps from
/// the fast time to the slow one once about half of them are slow, as `irreducible`'s did (#2766). The
/// table also shows the JIT's spread.
const LAYOUTS: usize = 5;
// Host-call kernels do real boundary crossings per iteration (≫ a compute op), so they use a
// smaller iteration span — still large enough that the subtraction isolates per-call cost.
const N_HOST_SMALL: i64 = 1_000;
const N_HOST_BIG: i64 = 200_000;
// The reference interpreter is ~100–1000× slower than the JIT, so its compute lane uses a much
// smaller iteration span — per-iteration cost is span-independent (the subtraction isolates it),
// so a smaller span keeps the whole harness quick while measuring the same steady-state number.
const N_INTERP_SMALL: i64 = 200;
const N_INTERP_BIG: i64 = 40_000;

// ===========================================================================================
// The `native` lane — each compute kernel's algorithm hand-written in Rust, compiled by
// `rustc`/LLVM into this binary (the bare-metal ceiling). Each must return the *identical* value
// as its IR/WAT twin (the harness asserts agreement before timing, so a drifted native impl is a
// loud failure, never a silently-wrong baseline). `black_box` inside the loops blocks LLVM from
// closed-forming the recurrence / eliding the memory round-trip — i.e. it keeps the native lane
// running the *same loop* the VMs run, so the comparison stays honest rather than measuring a
// cleverer algorithm.
// ===========================================================================================

/// Native twin of `ALU` / `alu_c`: the LCG recurrence. The data dependence (each `acc` feeds the
/// next) already prevents vectorization/closed-forming; `black_box` on the result is belt-and-braces.
fn native_alu(n: i64) -> i64 {
    let mut acc: i64 = 0;
    for i in 0..n {
        acc = acc
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407)
            .wrapping_add(i);
    }
    black_box(acc)
}

/// Native twin of `MEMSUM`: store then load `i` through slot `(i & 1023)` of a 1024-`i64` array,
/// summing — result Σ i. `black_box` on the load forces the memory round-trip (so it isn't folded
/// to `acc += i`).
fn native_memsum(n: i64) -> i64 {
    let mut mem = vec![0i64; 1024];
    let mut acc: i64 = 0;
    for i in 0..n {
        let slot = (i & 1023) as usize;
        mem[slot] = i;
        acc = acc.wrapping_add(black_box(mem[slot]));
    }
    black_box(&mem);
    acc
}

/// Native twin of `MEMCOPY_SMALL`: 48-byte copy between distinct 64-byte slots per iteration.
fn native_memcopy_small(n: i64) -> i64 {
    let mut mem = vec![0u8; 65536];
    let mut acc: i64 = 0;
    for i in 0..n {
        let off = ((i & 255) as usize) * 64;
        let src = 16384 + off;
        let dst = 32768 + off;
        mem[src..src + 8].copy_from_slice(&i.to_le_bytes());
        mem.copy_within(src..src + 48, dst);
        let v = i64::from_le_bytes(mem[dst..dst + 8].try_into().unwrap());
        acc = acc.wrapping_add(black_box(v));
    }
    black_box(&mem);
    acc
}

/// Native twin of `MEMFILL_SMALL`: 48-byte fill of `(i & 255) as u8` per iteration.
fn native_memfill_small(n: i64) -> i64 {
    let mut mem = vec![0u8; 65536];
    let mut acc: i64 = 0;
    for i in 0..n {
        let b = (i & 255) as u8;
        let dst = 16384 + (b as usize) * 64;
        mem[dst..dst + 48].fill(b);
        let v = i64::from_le_bytes(mem[dst + 40..dst + 48].try_into().unwrap());
        acc = acc.wrapping_add(black_box(v));
    }
    black_box(&mem);
    acc
}

/// Native twin of `SCATTER`: write slot `(i·M1)&1023`, read slot `(i·M2)&1023` (scattered), so the
/// store/load go to different per-iter-varying slots — the harder, prefetch-defeating memory case.
fn native_scatter(n: i64) -> i64 {
    let mut mem = vec![0i64; 1024];
    let mut acc: i64 = 0;
    for i in 0..n {
        let w = (i.wrapping_mul(2654435761) & 1023) as usize;
        mem[w] = i;
        let r = (i.wrapping_mul(2246822519) & 1023) as usize;
        acc = acc.wrapping_add(black_box(mem[r]));
    }
    black_box(&mem);
    acc
}

/// Native twin of `locals_c`: the same store-then-load-and-sum, slot `(i & 255)` of a 256-`i64`
/// array — result Σ i, matching the C run.
fn native_locals(n: i64) -> i64 {
    let mut a = vec![0i64; 256];
    let mut acc: i64 = 0;
    for i in 0..n {
        let slot = (i & 255) as usize;
        a[slot] = i;
        acc = acc.wrapping_add(black_box(a[slot]));
    }
    black_box(&a);
    acc
}

/// Native twin of `FLOAT`: the bounded f64 recurrence, returned as raw bits. Rust does not fuse
/// `acc * 0.5 + x` to an FMA, so the rounding matches the IR/WAT lanes bit-for-bit.
fn native_float(n: i64) -> i64 {
    let mut acc: f64 = 0.0;
    for i in 0..n {
        let x = (i & 1023) as f64;
        acc = acc * 0.5 + x;
    }
    black_box(acc).to_bits() as i64
}

/// Native twin of `CALLI`: call a leaf through a `black_box`'d function pointer each iteration
/// (so the compiler can't devirtualize/inline it — a real indirect call, like `call.dyn`).
fn native_calli(n: i64) -> i64 {
    fn leaf(x: i64) -> i64 {
        x.wrapping_add(1)
    }
    let table: [fn(i64) -> i64; 2] = [leaf, leaf];
    let mut acc: i64 = 0;
    for i in 0..n {
        let f = black_box(table[1]);
        acc = acc.wrapping_add(f(i));
    }
    acc
}

/// Native twin of `CALL`: a direct call of a leaf the compiler may not inline.
fn native_call(n: i64) -> i64 {
    #[inline(never)]
    fn leaf(x: i64) -> i64 {
        x.wrapping_add(1)
    }
    let mut acc: i64 = 0;
    for i in 0..n {
        acc = acc.wrapping_add(leaf(black_box(i)));
    }
    acc
}

/// Native twin of `FIB`: the same call tree, its depth `black_box`'d so it isn't folded.
fn native_fib(n: i64) -> i64 {
    #[inline(never)]
    fn fib(x: i64) -> i64 {
        if x < 2 {
            x
        } else {
            fib(x - 1).wrapping_add(fib(x - 2))
        }
    }
    let mut acc: i64 = 0;
    for _ in 0..n {
        acc = acc.wrapping_add(fib(black_box(12)));
    }
    acc
}

/// Native twin of `CALLI_POLY`: the same LCG picks one of four leaves through a `black_box`'d table
/// each iteration.
fn native_calli_poly(n: i64) -> i64 {
    fn l1(x: i64) -> i64 {
        x.wrapping_add(1)
    }
    fn l2(x: i64) -> i64 {
        x.wrapping_add(2)
    }
    fn l3(x: i64) -> i64 {
        x.wrapping_add(3)
    }
    fn l4(x: i64) -> i64 {
        x.wrapping_add(4)
    }
    let table: [fn(i64) -> i64; 5] = [l1, l1, l2, l3, l4];
    let mut acc: i64 = 0;
    let mut x: u64 = 1;
    for i in 0..n {
        x = x
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let f = black_box(table[(x >> 62) as usize + 1]);
        acc = acc.wrapping_add(f(i));
    }
    acc
}

/// Native twin of `CACHE`: the same scattered store/load over a 1 MiB array (128 Ki `i64` slots).
/// The buffer is a **fixed-size boxed array** (not a `Vec`): since the index is `& 131071`, it
/// provably lands in `[0, 131072)` = the array's const length, so LLVM elides the bounds check —
/// matching the VMs' masked window access. It is **thread-local and reused** across calls (warm +
/// faulted once). The first call (the cross-check) sees a zeroed buffer, so its result matches the
/// cold temen/wasm lanes.
///
/// **No per-iteration `black_box`.** A barrier inside the loop would serialize the loads and kill
/// **memory-level parallelism** — the CPU overlapping successive independent cache-miss latencies —
/// which is precisely what a DRAM-bound loop lives on (and which the barrier-free VM loops get for
/// free). So the dead-store/load is kept live by a *single* `black_box(&mem)` after the loop (the
/// stores feed it, the loads feed `acc`), leaving the body free to pipeline like the VM lanes.
fn native_cache(n: i64) -> i64 {
    thread_local! {
        // Heap-allocated via `into_boxed_slice().try_into()` to avoid a 1 MiB stack temporary.
        static MEM: RefCell<Box<[i64; 131_072]>> =
            RefCell::new(vec![0i64; 131_072].into_boxed_slice().try_into().unwrap());
    }
    MEM.with(|cell| {
        let mem = &mut **cell.borrow_mut();
        // Zeroed per call, as each guest run's window is: a later call must not read an earlier
        // one's stores (#2710). The fixed cost cancels in the span's subtraction.
        mem.fill(0);
        let mut acc: i64 = 0;
        for i in 0..n {
            let w = (i.wrapping_mul(2654435761) & 131071) as usize;
            mem[w] = i;
            let r = (i.wrapping_mul(2246822519) & 131071) as usize;
            acc = acc.wrapping_add(mem[r]);
        }
        black_box(&mem);
        acc
    })
}

/// Compile + run a kernel's IR entry once and return the single `i64` result. `lead` is the
/// fixed leading args (e.g. the data-stack pointer chibicc threads as v0); `n` is appended.
fn temen_call(m: &temen_ir::Module, entry: u32, lead: &[i64], n: i64) -> i64 {
    let mut args: Vec<i64> = lead.to_vec();
    args.push(n);
    match compile_and_run(m, entry, &args) {
        Ok(JitOutcome::Returned(s)) => s[0],
        other => panic!("temen jit produced {other:?}"),
    }
}

/// The **interp** lane: run the *same* IR `m`/`entry` the JIT runs through the reference
/// interpreter, returning the single `i64` result. `run` sets up the linear-memory window from the
/// module's `memory` declaration (so the memory kernels work unchanged) and consumes `fuel` per op
/// — we hand it `u64::MAX`, so a finite kernel never runs dry. Only used for `Compute` kernels (the
/// `HostCall` kernels need a granted capability the interp lane doesn't wire up — they stay
/// JIT-vs-wasm).
fn interp_call(m: &temen_ir::Module, entry: u32, lead: &[i64], n: i64) -> i64 {
    let mut args: Vec<Value> = lead.iter().map(|&x| Value::I64(x)).collect();
    args.push(Value::I64(n));
    let mut fuel = u64::MAX;
    match temen_interp::run(m, entry, &args, &mut fuel) {
        Ok(vals) => match vals.first() {
            Some(Value::I64(x)) => *x,
            Some(Value::I32(x)) => *x as i64,
            other => panic!("temen interp produced {other:?}"),
        },
        Err(t) => panic!("temen interp trapped: {t:?}"),
    }
}

/// A minimal capability host trampoline for the interface benchmark: op 0 is a scalar
/// round-trip (`x -> x+1`); op 1 sums a `(ptr, len)` **borrow buffer** read in place from the
/// window (the §7 zero-copy path). It does the least work that still forces the call, so the
/// timing isolates the boundary-crossing cost rather than the work.
///
struct BenchBridge {
    mem: std::sync::Arc<temen_jit::kernel_engine::KernelMemory>,
}

impl temen_jit::kernel_engine::KernelBridge for BenchBridge {
    fn on_poll(
        &self,
        _bits: u64,
        _upcall_depth: u32,
        _fuel: &mut temen_kernel::FuelCell,
    ) -> Result<temen_jit::kernel_engine::PollOutcome, temen_kernel::Trap> {
        Ok(temen_jit::kernel_engine::PollOutcome::Continue)
    }

    fn on_fuel_refill(&self, _fuel: &mut temen_kernel::FuelCell) -> Result<(), temen_kernel::Trap> {
        Err(temen_kernel::Trap::OutOfFuel)
    }

    fn futex_wait(
        &self,
        _addr: u64,
        _expected: i64,
        _is64: bool,
        _timeout_ns: i64,
        _fuel: &mut temen_kernel::FuelCell,
    ) -> Result<i32, temen_jit::kernel_engine::BridgeErr> {
        Err(temen_kernel::Trap::CapFault.into())
    }

    fn futex_notify(&self, _addr: u64, _count: u32) -> Result<i32, temen_kernel::Trap> {
        Err(temen_kernel::Trap::CapFault)
    }

    fn thread_spawn(
        &self,
        _func_idx: u32,
        _flags: u32,
        _arg0: i64,
        _arg1: i64,
        _fuel: &mut temen_kernel::FuelCell,
    ) -> Result<i32, temen_kernel::Trap> {
        Err(temen_kernel::Trap::CapFault)
    }

    fn thread_join(
        &self,
        _handle: i32,
        _fuel: &mut temen_kernel::FuelCell,
    ) -> Result<(i64, i64), temen_jit::kernel_engine::BridgeErr> {
        Err(temen_kernel::Trap::CapFault.into())
    }

    fn fiber_new(&self, _func_idx: u32, _arg0: i64) -> Result<i64, temen_kernel::Trap> {
        Err(temen_kernel::Trap::FiberFault)
    }

    fn fiber_resume(
        &self,
        _handle: i64,
        _val: i64,
        _block: bool,
        _fuel: &mut temen_kernel::FuelCell,
        _carrier_tls: &mut i64,
    ) -> Result<(i32, i64), temen_jit::kernel_engine::BridgeErr> {
        Err(temen_kernel::Trap::FiberFault.into())
    }

    fn fiber_suspend(&self, _val: i64) -> Result<i64, temen_jit::kernel_engine::BridgeErr> {
        Err(temen_kernel::Trap::FiberFault.into())
    }

    fn cap_call(
        &self,
        _handle: i32,
        type_id: u32,
        op: u32,
        args: &[i64],
        results: &mut [i64],
        _upcall_depth: u32,
        _fuel: &mut temen_kernel::FuelCell,
        _carrier_tls: &mut i64,
    ) -> Result<temen_jit::kernel_engine::BridgeCapOutcome, temen_kernel::Trap> {
        let op = if type_id == temen_ir::CAP_IMPORT_TYPE_ID {
            if args.len() == 2 {
                1
            } else {
                0
            }
        } else {
            op
        };
        let r: i64 = match op {
            1 => {
                let (ptr, len) = (args[0] as usize, args[1] as usize);
                // SAFETY: `HostCall` benchmark passes in-window `(ptr, len)` inside `self.mem`.
                let buf = unsafe { std::slice::from_raw_parts(self.mem.base().add(ptr), len) };
                buf.iter().map(|&b| b as i64).sum()
            }
            _ => args[0].wrapping_add(1),
        };
        if let Some(out) = results.first_mut() {
            *out = r;
        }
        Ok(temen_jit::kernel_engine::BridgeCapOutcome::Ready)
    }

    #[inline]
    fn cap_call_fast(
        &self,
        handle_counts: u64,
        tid_op: u64,
        a0: i64,
        a1: i64,
        _a2: i64,
    ) -> temen_jit::kernel_engine::FastCapOutcome {
        let (_, nargs, _) = temen_jit::kernel_engine::unpack_cap_handle_counts(handle_counts);
        let (type_id, op) = temen_jit::kernel_engine::unpack_cap_tid_op(tid_op);
        let op = if type_id == temen_ir::CAP_IMPORT_TYPE_ID {
            if nargs == 2 {
                1
            } else {
                0
            }
        } else {
            op
        };
        let r: i64 = match op {
            1 => {
                let (ptr, len) = (a0 as usize, a1 as usize);
                // SAFETY: `HostCall` benchmark passes in-window `(ptr, len)` inside `self.mem`.
                let buf = unsafe { std::slice::from_raw_parts(self.mem.base().add(ptr), len) };
                buf.iter().map(|&b| b as i64).sum()
            }
            _ => a0.wrapping_add(1),
        };
        temen_jit::kernel_engine::FastCapOutcome::Ready(r)
    }

    #[inline]
    fn fast_dispatch(&self) -> Option<temen_jit::kernel_engine::FastBridgeDispatch> {
        Some(temen_jit::kernel_engine::fast_bridge_dispatch(self))
    }
}

/// Like [`temen_call`] but drives the kernel `call.cap` bridge ([`BenchBridge`]) — for `HostCall`
/// kernels.
fn temen_call_host(m: &temen_ir::Module, entry: u32, lead: &[i64], n: i64) -> i64 {
    use std::sync::{atomic::AtomicU64, Arc};
    use temen_jit::kernel_engine::{compile_kernel_module, BoundMode, KernelMemory};
    let mut args: Vec<i64> = lead.to_vec();
    args.push(n);
    let cm =
        Arc::new(compile_kernel_module(m, BoundMode::DynamicVmCtx).expect("bench kernel compile"));
    let mem_log2 = cm.memory_size_log2.unwrap_or(0);
    let mem = Arc::new(
        KernelMemory::try_new_growable(mem_log2, 0, &cm.initial_data).expect("bench kernel mem"),
    );
    let poll = AtomicU64::new(0);
    let mut fuel = temen_kernel::FuelCell::unlimited();
    let bridge: Arc<dyn temen_jit::kernel_engine::KernelBridge> = Arc::new(BenchBridge {
        mem: Arc::clone(&mem),
    });
    let mut tls = 0i64;
    match cm.run_entry(entry, &args, &mem, &poll, &mut fuel, &mut tls, bridge) {
        Ok(s) => s[0],
        Err(t) => panic!("temen jit (host-call) trapped {t:?}"),
    }
}

/// [`temen_call_host`] through the real capability path (#2319 / #3297): `temen_runtime::run`
/// over a fresh host capability grant supporting both op 0 (`hostproc`: `x -> x + 1` via
/// `call_fast`) and op 1 (`hostbuf_proc`: 64-byte buffer sum via `GuestMem::read_bytes`).
fn temen_call_dispatch(m: &temen_ir::Module, entry: u32, lead: &[i64], n: i64) -> i64 {
    struct DispatchCap;
    impl DispatchCap {
        #[inline]
        fn sum_guest_buf(
            args: &[i64],
            mem: Option<&dyn temen_runtime::GuestMem>,
        ) -> Result<i64, temen_runtime::temen_kernel::Trap> {
            let ptr = args[0] as u64;
            let len = (args[1] as usize).min(64);
            let mut buf = [0u8; 64];
            let m = mem.ok_or(temen_runtime::temen_kernel::Trap::MemoryFault)?;
            m.read_bytes(ptr, &mut buf[..len])?;
            Ok(buf[..len].iter().map(|&b| b as i64).sum())
        }
    }
    impl temen_runtime::CapHandler for DispatchCap {
        fn call(
            &self,
            _domain: temen_runtime::temen_kernel::DomainId,
            _ctx: temen_runtime::temen_kernel::ContextId,
            _handle: i32,
            _type_id: u32,
            op: u32,
            args: &[i64],
            mem: Option<&dyn temen_runtime::GuestMem>,
        ) -> temen_runtime::temen_kernel::CapOutcome {
            match op {
                1 => match Self::sum_guest_buf(args, mem) {
                    Ok(v) => temen_runtime::temen_kernel::CapOutcome::Ready(vec![v]),
                    Err(t) => temen_runtime::temen_kernel::CapOutcome::Trap(t),
                },
                _ => temen_runtime::temen_kernel::CapOutcome::Ready(vec![args
                    .first()
                    .copied()
                    .unwrap_or(0)
                    .wrapping_add(1)]),
            }
        }

        fn call_ex(
            &self,
            _domain: temen_runtime::temen_kernel::DomainId,
            _ctx: temen_runtime::temen_kernel::ContextId,
            _handle: i32,
            _type_id: u32,
            op: u32,
            args: &[i64],
            mem: Option<&dyn temen_runtime::GuestMem>,
        ) -> temen_runtime::CapResult {
            match op {
                1 => match Self::sum_guest_buf(args, mem) {
                    Ok(v) => temen_runtime::CapResult::ready1(v),
                    Err(t) => temen_runtime::CapResult::Kernel(
                        temen_runtime::temen_kernel::CapOutcome::Trap(t),
                    ),
                },
                _ => temen_runtime::CapResult::ready1(
                    args.first().copied().unwrap_or(0).wrapping_add(1),
                ),
            }
        }

        #[inline]
        fn supports_call_fast(&self) -> bool {
            true
        }

        #[inline]
        fn call_fast(
            &self,
            _handle: i32,
            _type_id: u32,
            op: u32,
            a0: i64,
            _a1: i64,
        ) -> Option<i64> {
            if op == 0 {
                Some(a0.wrapping_add(1))
            } else {
                None
            }
        }

        #[inline]
        fn direct_scalar_fn(
            &self,
            _handle: i32,
            _type_id: u32,
            op: u32,
        ) -> Option<fn(i64, i64) -> i64> {
            fn inc(a0: i64, _a1: i64) -> i64 {
                a0.wrapping_add(1)
            }
            (op == 0).then_some(inc)
        }
    }
    struct MsgSumCap {
        region: std::sync::Arc<dyn temen_runtime::SharedBacking>,
    }
    impl MsgSumCap {
        #[inline]
        fn sum_msg_buf(&self, args: &[i64]) -> Result<i64, temen_runtime::temen_kernel::Trap> {
            let off = args[0] as u64;
            let len = (args[1] as usize).min(64);
            let mut buf = [0u8; 64];
            if !self.region.try_read_into(off, &mut buf[..len]) {
                return Err(temen_runtime::temen_kernel::Trap::MemoryFault);
            }
            Ok(buf[..len].iter().map(|&b| b as i64).sum())
        }
    }
    impl temen_runtime::CapHandler for MsgSumCap {
        fn call(
            &self,
            _domain: temen_runtime::temen_kernel::DomainId,
            _ctx: temen_runtime::temen_kernel::ContextId,
            _handle: i32,
            _type_id: u32,
            _op: u32,
            args: &[i64],
            _mem: Option<&dyn temen_runtime::GuestMem>,
        ) -> temen_runtime::temen_kernel::CapOutcome {
            match self.sum_msg_buf(args) {
                Ok(v) => temen_runtime::temen_kernel::CapOutcome::Ready(vec![v]),
                Err(t) => temen_runtime::temen_kernel::CapOutcome::Trap(t),
            }
        }

        fn call_ex(
            &self,
            _domain: temen_runtime::temen_kernel::DomainId,
            _ctx: temen_runtime::temen_kernel::ContextId,
            _handle: i32,
            _type_id: u32,
            _op: u32,
            args: &[i64],
            _mem: Option<&dyn temen_runtime::GuestMem>,
        ) -> temen_runtime::CapResult {
            match self.sum_msg_buf(args) {
                Ok(v) => temen_runtime::CapResult::ready1(v),
                Err(t) => temen_runtime::CapResult::Kernel(
                    temen_runtime::temen_kernel::CapOutcome::Trap(t),
                ),
            }
        }

        fn handler_parks(&self, _handle: i32, _type_id: u32) -> temen_runtime::OpParks {
            temen_runtime::OpParks::Never
        }

        #[inline]
        fn supports_call_fast(&self) -> bool {
            true
        }

        #[inline]
        fn call_fast(
            &self,
            _handle: i32,
            _type_id: u32,
            _op: u32,
            a0: i64,
            a1: i64,
        ) -> Option<i64> {
            self.sum_msg_buf(&[a0, a1]).ok()
        }
    }
    let handle = dispatch_host_handle();
    if !lead.is_empty() {
        assert_eq!(lead, [handle as i64], "a fresh host's first grant");
    }
    let eng = temen_runtime::compile_cranelift(m).expect("temen jit (dispatch) compile");
    let cfg = temen_runtime::RunConfig {
        caps: std::sync::Arc::new(DispatchCap),
        initial_grants: vec![
            temen_runtime::InitialGrant {
                name: "dispatch".into(),
                kind: temen_runtime::GrantKind::Host {
                    type_id: temen_ir::cap_id::GUEST_IMPL_BASE,
                    inner_handle: 0,
                },
            },
            temen_runtime::InitialGrant {
                name: "msg".into(),
                kind: temen_runtime::GrantKind::HostVtableWithMsg {
                    type_id: temen_ir::cap_id::GUEST_IMPL_BASE,
                    vtable: std::sync::Arc::new((
                        vec!["sum".into()],
                        vec![temen_ir::FuncType {
                            params: vec![temen_ir::ValType::I64, temen_ir::ValType::I64],
                            results: vec![temen_ir::ValType::I64],
                        }],
                    )),
                    msg_size: 4096,
                    make: std::sync::Arc::new(|region| std::sync::Arc::new(MsgSumCap { region })),
                },
            },
        ],
        ..temen_runtime::RunConfig::default()
    };
    let mut args = lead.to_vec();
    args.push(n);
    let out = temen_runtime::run(eng, entry, &args, cfg);
    match temen_runtime::exit_values(&out.exit) {
        Some(s) => s[0],
        None => panic!("temen jit (dispatch) produced {:?}", out.exit),
    }
}

/// First granted host-procedure handle in a fresh `temen-runtime` domain powerbox.
const fn dispatch_host_handle() -> i32 {
    temen_ir::handles::pack(0, 1)
}

/// What a kernel measures. `Compute` kernels run an import-less wasm module and the no-cap
/// Temen JIT (per-iteration *compute*). `HostCall` kernels instead make one host crossing per
/// iteration — Temen `call.cap` through a trampoline thunk vs a Wasmtime **imported host
/// function** — so the subtraction isolates the *per-host-call* cost (§1a interface axis).
#[derive(Clone, Copy, PartialEq)]
pub(crate) enum Mode {
    Compute,
    HostCall,
    /// #2319 — a `HostCall` kernel whose crossing goes where an embedder's do: `temen_run::cap_thunk`
    /// into a `Host` that dispatches a granted host procedure ([`temen_call_dispatch`]).
    Dispatch,
}

/// A kernel resolved for this run: IR text — hand-written, or generated from C through the
/// chibicc frontend — plus how to invoke its entry. `temen_call` appends `n` after `lead_args`.
pub(crate) struct Resolved {
    pub(crate) name: String,
    pub(crate) ir: String,
    pub(crate) entry: u32,
    pub(crate) lead_args: Vec<i64>,
    pub(crate) wat32: String,
    pub(crate) wat64: Option<String>,
    pub(crate) mode: Mode,
    /// The `native` lane (the bare-metal ceiling), if this kernel has one — see [`Kernel::native`].
    pub(crate) native: Option<fn(i64) -> i64>,
    /// Pre-compiled wasm32 bytes (the `irreducible` kernel: `clang --target=wasm32` output, so the
    /// LLVM wasm backend does the relooping). When `Some`, the wasm32 lane uses these directly
    /// instead of assembling `wat32` — the only kernels with a real C→wasm compile, not hand WAT.
    pub(crate) wasm32_bytes: Option<Vec<u8>>,
    /// Optional `(n_big, n_small)` override for the subtraction span (see [`Kernel::n_span`]).
    pub(crate) n_span: Option<(i64, i64)>,
    /// Optional `(n_big, n_small)` override for the interpreter subtraction span (`None` ⇒
    /// `(N_INTERP_BIG, N_INTERP_SMALL)`). Keeps heavier multi-round kernels fast in tests while
    /// [`sized_span`] still scales them up to [`SAMPLE_SECS`] in release runs.
    pub(crate) interp_span: Option<(i64, i64)>,
}

/// The hand-written [`KERNELS`] plus the crypto/wide-math/SIMD kernels ([`crypto::kernels`]) and,
/// when the C frontend is buildable, the chibicc-lowered kernels (`alu_c`, `locals_c` — see
/// [`alu_from_c`] / [`locals_from_c`]).
///
/// With `from_wasm`, each kernel's Temen IR is replaced by transpiling its `wat32` through `temen-wasm`
/// (the same bytes Wasmtime runs) — the genuine apples-to-apples comparison. This now covers the
/// **`hostcall` / `hostbuf`** interface kernels too: their `host.op` / `host.sum` imports use the
/// host-ABI convention (`module` = capability type_id, `name` = op), so they transpile to the same
/// `call.cap` the hand-written IR used. Kernels the transpiler can't handle keep their hand-written
/// IR, with a note saying why.
///
/// **temen-wasm doesn't transpile (so these keep their hand-written IR under `--from-wasm`):**
/// **`memory.grow` / `memory.size`**, **passive** data/element segments, imports across multiple
/// capability interfaces, **wide arithmetic** (`i64.mul_wide_u`/`i64.add128`), and **reference
/// types** beyond funcref tables. (Supported: i32/i64/f32/f64 numeric + all conversions, SIMD
/// `v128`, locals, the full structured control set, linear memory, direct + indirect calls,
/// globals, active data/element segments, and **function imports / the host ABI**.)
fn resolve_kernels(from_wasm: bool) -> Vec<Resolved> {
    let mut v: Vec<Resolved> = KERNELS
        .iter()
        .map(|k| Resolved {
            name: k.name.to_string(),
            ir: k.ir.to_string(),
            entry: 0,
            lead_args: Vec::new(),
            wat32: k.wat32.to_string(),
            wat64: k.wat64.map(|w| w.to_string()),
            mode: Mode::Compute,
            native: k.native,
            wasm32_bytes: None,
            n_span: k.n_span,
            interp_span: None,
        })
        .collect();
    v.extend(crypto::kernels());
    for k in [alu_from_c(), locals_from_c(), irreducible_from_c()] {
        match k {
            Ok(r) => v.push(r),
            Err(e) => eprintln!("note: skipping a C-frontend kernel (frontend unavailable): {e}"),
        }
    }
    // Interface (host-call) kernels — the §1a "around-compute" axis the harness was missing.
    v.push(hostcall_kernel());
    v.push(hostproc_kernel());
    v.push(hostbuf_kernel());
    v.push(hostbuf_proc_kernel());
    v.push(hostbuf_msg_kernel());

    if from_wasm {
        // #2319 — a `Dispatch` kernel stays hand-written: it calls the host's granted procedure by
        // handle, which a transpiled import would not reach.
        for k in v.iter_mut().filter(|k| k.mode != Mode::Dispatch) {
            // The `irreducible` kernel already *is* wasm (clang output); transpile those bytes.
            // Everything else assembles its hand-written WAT first.
            let transpiled = match &k.wasm32_bytes {
                Some(b) => transpile_wasm_to_ir(b),
                None => transpile_wat_to_ir(&k.wat32),
            };
            match transpiled {
                Ok((ir, entry)) => {
                    k.ir = ir;
                    k.entry = entry;
                    // IMPORTS.md phase 3: the transpiled entry takes only its wasm params — a
                    // `HostCall` kernel's import dispatches as a `call.import` (the thunk sees the
                    // `CAP_IMPORT_TYPE_ID` sentinel and picks the op by arity), nothing is threaded.
                    k.lead_args = Vec::new();
                }
                Err(e) => eprintln!(
                    "note: --from-wasm keeps `{}` hand-written (temen-wasm: {e})",
                    k.name
                ),
            }
        }
    }
    v
}

/// Transpile a WAT kernel through `temen-wasm` to Temen IR text + the `run` entry index. The IR is printed
/// and re-parsed by `measure`, so this also exercises the text round-trip.
fn transpile_wat_to_ir(wat32: &str) -> Result<(String, u32), String> {
    let wasm = wat::parse_str(wat32).map_err(|e| e.to_string())?;
    transpile_wasm_to_ir(&wasm)
}

/// Like [`transpile_wat_to_ir`] but from already-assembled wasm bytes (the `irreducible` kernel's
/// `clang` output) — run the *same relooped wasm* on temen under `--from-wasm`.
fn transpile_wasm_to_ir(wasm: &[u8]) -> Result<(String, u32), String> {
    let t = temen_wasm::transpile(wasm).map_err(|e| e.to_string())?;
    let entry = t
        .exports
        .iter()
        .find(|(n, _)| n == "run")
        .map(|(_, i)| *i)
        .ok_or_else(|| "transpiled module has no `run` export".to_string())?;
    Ok((temen_text::print_module(&t.module), entry))
}

/// Interface benchmark — **scalar host round-trip.** Each iteration makes one guest→host→guest
/// crossing: Temen `call.cap` (op 0) through the trampoline thunk vs a Wasmtime imported function
/// `host.op`, both `x -> x+1`. The subtraction isolates the per-call boundary cost. (Today Temen's
/// `call.cap` lowers to a *generic* indirect thunk that packs args into an array — the
/// devirtualize-to-direct-call optimization, D45, is deferred — so this is the honest baseline a
/// future inlining win will move.)
fn hostcall_kernel() -> Resolved {
    Resolved {
        name: "hostcall".into(),
        ir: "\
memory 16
func (i64) -> (i64) {
block 0 (v0: i64) {
  v1 = i64.const 0
  v2 = i64.const 0
  br 1(v0, v1, v2)
}
block 1 (v3: i64, v4: i64, v5: i64) {
  v6 = i64.ge_s v5 v3
  br_if v6 3(v4) 2(v3, v4, v5)
}
block 2 (v7: i64, v8: i64, v9: i64) {
  v10 = i32.const 0
  v11 = call.cap 0 0 (i64) -> (i64) v10(v9)
  v12 = i64.add v8 v11
  v13 = i64.const 1
  v14 = i64.add v9 v13
  br 1(v7, v12, v14)
}
block 3 (v15: i64) {
  return v15
}
}
"
        .into(),
        entry: 0,
        lead_args: Vec::new(),
        wat32: r#"
(module
  (import "0" "0" (func $op (param i64) (result i64)))
  (func (export "run") (param $n i64) (result i64)
    (local $acc i64) (local $i i64)
    (block $done
      (loop $loop
        (br_if $done (i64.ge_s (local.get $i) (local.get $n)))
        (local.set $acc (i64.add (local.get $acc) (call $op (local.get $i))))
        (local.set $i (i64.add (local.get $i) (i64.const 1)))
        (br $loop)))
    (local.get $acc)))
"#
        .into(),
        wat64: None,
        mode: Mode::HostCall,
        native: None,
        wasm32_bytes: None,
        n_span: None,
        interp_span: None,
    }
}

/// Interface benchmark — **a host call through the real dispatch** (#2319). The crossing is
/// `hostcall`'s (`x -> x+1` against the same Wasmtime import), but it goes where an embedder's go:
/// `temen_run::cap_thunk` into a `Host` that dispatches the granted host procedure. `hostcall`'s
/// [`bench_thunk`] dispatches nothing, so only this kernel sees what a call costs a real program:
/// the window view, the dispatch and the park decision.
fn hostproc_kernel() -> Resolved {
    Resolved {
        name: "hostproc".into(),
        ir: "\
memory 16
func (i32, i64) -> (i64) {
block 0 (v0: i32, v1: i64) {
  v2 = i64.const 0
  v3 = i64.const 0
  br 1(v0, v1, v2, v3)
}
block 1 (v4: i32, v5: i64, v6: i64, v7: i64) {
  v8 = i64.ge_s v7 v5
  br_if v8 3(v6) 2(v4, v5, v6, v7)
}
block 2 (v9: i32, v10: i64, v11: i64, v12: i64) {
  v13 = call.cap 268435456 0 (i64) -> (i64) v9(v12)
  v14 = i64.add v11 v13
  v15 = i64.const 1
  v16 = i64.add v12 v15
  br 1(v9, v10, v14, v16)
}
block 3 (v17: i64) {
  return v17
}
}
"
        .into(),
        entry: 0,
        lead_args: vec![dispatch_host_handle() as i64],
        wat32: hostcall_kernel().wat32,
        wat64: None,
        mode: Mode::Dispatch,
        native: None,
        wasm32_bytes: None,
        n_span: None,
        interp_span: None,
    }
}

/// Interface benchmark — **zero-copy borrow buffer (the strongest §1a claim).** Each iteration
/// hands the host a `(ptr, len)` buffer the host reads **in place** from the window (§7) and
/// sums — no marshalling, no copy-out. Temen `call.cap` (op 1) passes the window base to the thunk
/// directly; the Wasmtime import `host.sum` must fetch the exported `memory` and slice it. Both
/// are zero-copy in a *core* embedding (the larger §1a win is vs the component model's lift/lower,
/// not measured here), so this isolates the per-call buffer-access overhead. Buffer is 64 B of
/// zero-initialized window (the work is the read, not the value; the result is 0 on both).
fn hostbuf_kernel() -> Resolved {
    Resolved {
        name: "hostbuf".into(),
        ir: "\
memory 16
func (i64) -> (i64) {
block 0 (v0: i64) {
  v1 = i64.const 0
  v2 = i64.const 0
  br 1(v0, v1, v2)
}
block 1 (v3: i64, v4: i64, v5: i64) {
  v6 = i64.ge_s v5 v3
  br_if v6 3(v4) 2(v3, v4, v5)
}
block 2 (v7: i64, v8: i64, v9: i64) {
  v10 = i32.const 0
  v11 = i64.const 16384
  v12 = i64.const 64
  v13 = call.cap 0 1 (i64, i64) -> (i64) v10(v11, v12)
  v14 = i64.add v8 v13
  v15 = i64.const 1
  v16 = i64.add v9 v15
  br 1(v7, v14, v16)
}
block 3 (v17: i64) {
  return v17
}
}
"
        .into(),
        entry: 0,
        lead_args: Vec::new(),
        wat32: r#"
(module
  (import "0" "1" (func $sum (param i32 i32) (result i64)))
  (memory (export "memory") 1)
  (func (export "run") (param $n i64) (result i64)
    (local $acc i64) (local $i i64)
    (block $done
      (loop $loop
        (br_if $done (i64.ge_s (local.get $i) (local.get $n)))
        (local.set $acc (i64.add (local.get $acc) (call $sum (i32.const 16384) (i32.const 64))))
        (local.set $i (i64.add (local.get $i) (i64.const 1)))
        (br $loop)))
    (local.get $acc)))
"#
        .into(),
        wat64: None,
        mode: Mode::HostCall,
        native: None,
        wasm32_bytes: None,
        n_span: None,
        interp_span: None,
    }
}

/// Interface benchmark — **buffer crossing through the real `temen-runtime` powerbox + `GuestMem`**
/// (`#3297`). Same 64-byte buffer sum and Wasmtime import as `hostbuf`, but routed through
/// `temen-runtime`'s powerbox epoch/handle resolution and `GuestMem::read_bytes` — the honest
/// real-embedder cost of a buffer-taking host capability.
fn hostbuf_proc_kernel() -> Resolved {
    Resolved {
        name: "hostbuf_proc".into(),
        ir: "\
memory 16
func (i32, i64) -> (i64) {
block 0 (v0: i32, v1: i64) {
  v2 = i64.const 0
  v3 = i64.const 0
  br 1(v0, v1, v2, v3)
}
block 1 (v4: i32, v5: i64, v6: i64, v7: i64) {
  v8 = i64.ge_s v7 v5
  br_if v8 3(v6) 2(v4, v5, v6, v7)
}
block 2 (v9: i32, v10: i64, v11: i64, v12: i64) {
  v13 = i64.const 16384
  v14 = i64.const 64
  v15 = call.cap 268435456 1 (i64, i64) -> (i64) v9(v13, v14)
  v16 = i64.add v11 v15
  v17 = i64.const 1
  v18 = i64.add v12 v17
  br 1(v9, v10, v16, v18)
}
block 3 (v19: i64) {
  return v19
}
}
"
        .into(),
        entry: 0,
        lead_args: vec![dispatch_host_handle() as i64],
        wat32: hostbuf_kernel().wat32,
        wat64: None,
        mode: Mode::Dispatch,
        native: None,
        wasm32_bytes: None,
        n_span: None,
        interp_span: None,
    }
}

/// Interface benchmark — **Universal B `<slot>.msg` crossing** (`#3577`): `call.import 0.sum`
/// into a `GrantKind::HostVtableWithMsg` handler reading 64 bytes from its companion `<slot>.msg`
/// `SharedRegion` (`mem = None`, least privilege), paired with Wasmtime's 64-byte `hostbuf` import.
fn hostbuf_msg_kernel() -> Resolved {
    Resolved {
        name: "hostbuf_msg".into(),
        ir: "\
memory 16
type 0 func (i64, i64) -> (i64)
type 1 interface { sum: 0 }
import 0 interface \"msg\" 1
func (i64) -> (i64) {
block 0 (v0: i64) {
  v1 = i64.const 0
  v2 = i64.const 0
  br 1(v0, v1, v2)
}
block 1 (v3: i64, v4: i64, v5: i64) {
  v6 = i64.ge_s v5 v3
  br_if v6 3(v4) 2(v3, v4, v5)
}
block 2 (v7: i64, v8: i64, v9: i64) {
  v10 = i64.const 0
  v11 = i64.const 64
  v12 = call.import 0.sum (v10, v11)
  v13 = i64.add v8 v12
  v14 = i64.const 1
  v15 = i64.add v9 v14
  br 1(v7, v13, v15)
}
block 3 (v16: i64) {
  return v16
}
}
"
        .into(),
        entry: 0,
        lead_args: Vec::new(),
        wat32: hostbuf_kernel().wat32,
        wat64: None,
        mode: Mode::Dispatch,
        native: None,
        wasm32_bytes: None,
        n_span: None,
        interp_span: None,
    }
}

/// Compile `src` through the chibicc frontend and wrap its `run` as a kernel timed against
/// `wat32`. `run` is found by signature — the unique `(i64, i64) -> (i64)` function (`main`
/// returns i32, `_start` takes three i32s) — so this is robust against the frontend's function
/// ordering. `lead` is the args before `n`: `run` threads the data-stack pointer as v0, so it is
/// the initial SP. A memory-using kernel must pass an SP that clears the unconditional NULL guard
/// `[0, 16384)` (#1094) and any rodata segment (see `locals_from_c`); a pure-compute kernel that
/// never dereferences the SP (`alu_c`) is unaffected by its value. Returns `Err` (caller skips the
/// kernel) if the frontend can't be built/run.
fn c_kernel(
    name: &str,
    src: &str,
    lead: Vec<i64>,
    wat32: String,
    wat64: Option<String>,
    native: Option<fn(i64) -> i64>,
) -> Result<Resolved, String> {
    let ir = compile_c_to_ir(src)?;
    let m = temen_text::parse_module(&ir).map_err(|e| format!("parse frontend IR: {e:?}"))?;
    let entry = m
        .funcs
        .iter()
        .position(|f| {
            f.params == [temen_ir::ValType::I64, temen_ir::ValType::I64]
                && f.results == [temen_ir::ValType::I64]
        })
        .ok_or("no `run(i64,i64)->i64` entry in frontend output")? as u32;
    Ok(Resolved {
        name: name.to_string(),
        ir,
        entry,
        lead_args: lead,
        wat32,
        wat64,
        mode: Mode::Compute,
        native,
        wasm32_bytes: None,
        n_span: None,
        interp_span: None,
    })
}

/// The same LCG recurrence as `alu`, but lowered from C — so its steady-state time tracks the
/// **SSA-promotion win end-to-end**: if a promotable loop body regressed back to memory, `alu_c`
/// would drift toward the memory-bound path while the hand-written (already register-only) `alu`
/// would not. Reuses `alu`'s WAT as the oracle, since the algorithm is identical.
fn alu_from_c() -> Result<Resolved, String> {
    const SRC: &str = "long run(long n){\n  long acc = 0;\n  \
        for (long i = 0; i < n; i++)\n    \
        acc = acc * 6364136223846793005L + 1442695040888963407L + i;\n  \
        return acc;\n}\nint main(){ return (int)run(0); }\n";
    c_kernel(
        "alu_c",
        SRC,
        vec![0],
        ALU.wat32.to_string(),
        ALU.wat64.map(|w| w.to_string()),
        Some(native_alu),
    )
}

/// A **data-SP–relative** memory loop from C: an address-taken `volatile` stack array, so each
/// iteration stores/loads through `sp + (i & 255)*8` — and `sp` is an *unbounded* i64 block
/// param, so the JIT cannot prove the address in-window and masks every access. This is temen's
/// **weakest** kernel: unlike `memsum`/`scatter` (provably-small indices ⇒ mask pre-elided ⇒ temen
/// *beats* wasm64), here the mask can't be elided, so temen is slower than **both** wasm32 (~3.3×) and
/// wasm64 (~1.8×). Measured split: the mask is only ~1/3 of it (force-eliding drops it to ~2.2× wasm32
/// / ~1.2× wasm64); the rest is structural — the threaded-`sp` add + chibicc-generated IR + the
/// `volatile` memory-resident pattern, vs hand-written WAT over a pinned heap base. Closing the mask
/// third needs the verifier to prove the data-SP bounded (the §3d register-pinned-`sp` direction), not
/// 32-bit addressing (D50, rejected). Kept as a tracked metric so the mask path can't *regress
/// further*, with both a wasm32 and a (fair, 64-bit) wasm64 oracle.
fn locals_from_c() -> Result<Resolved, String> {
    const SRC: &str = "long run(long n){\n  volatile long a[256];\n  long acc = 0;\n  \
        for (long i = 0; i < n; i++) { a[i & 255] = i; acc += a[i & 255]; }\n  \
        return acc;\n}\nint main(){ return (int)run(0); }\n";
    // wasm32 oracle: the same store-then-load-and-sum through a windowed slot `(i&255)*8`.
    // Result is Σ i (the slot is overwritten then read back each iteration), matching the C run.
    const WAT32: &str = r#"
(module
  (memory 1)
  (func (export "run") (param $n i64) (result i64)
    (local $acc i64) (local $i i64) (local $addr i32)
    (block $done
      (loop $loop
        (br_if $done (i64.ge_s (local.get $i) (local.get $n)))
        (local.set $addr
          (i32.mul (i32.and (i32.wrap_i64 (local.get $i)) (i32.const 255)) (i32.const 8)))
        (i64.store offset=16384 (local.get $addr) (local.get $i))
        (local.set $acc (i64.add (local.get $acc) (i64.load offset=16384 (local.get $addr))))
        (local.set $i (i64.add (local.get $i) (i64.const 1)))
        (br $loop)))
    (local.get $acc)))
"#;
    // wasm64 oracle (`(memory i64 1)`): the **fair 64-bit comparison** — like Temen, the address is a
    // 64-bit value, so Wasmtime emits an explicit bounds check per access (it can't lean on a 4 GiB
    // guard region the way wasm32 does). This is the apples-to-apples row for a 64-bit memory model.
    const WAT64: &str = r#"
(module
  (memory i64 1)
  (func (export "run") (param $n i64) (result i64)
    (local $acc i64) (local $i i64) (local $addr i64)
    (block $done
      (loop $loop
        (br_if $done (i64.ge_s (local.get $i) (local.get $n)))
        (local.set $addr
          (i64.mul (i64.and (local.get $i) (i64.const 255)) (i64.const 8)))
        (i64.store offset=16384 (local.get $addr) (local.get $i))
        (local.set $acc (i64.add (local.get $acc) (i64.load offset=16384 (local.get $addr))))
        (local.set $i (i64.add (local.get $i) (i64.const 1)))
        (br $loop)))
    (local.get $acc)))
"#;
    // The data-SP threaded as v0. It must clear the **unconditional NULL guard** `[0, 16384)`
    // (`temen_ir::POWERBOX_NULL_GUARD`, #1094) *and* the module's rodata segment (chibicc parks the
    // function-name strings at 32768) — chibicc lays this kernel's `volatile long a[256]` at `sp+16`,
    // so the frame spans `[sp+16, sp+2064)`. `vec![0]` (the old value) put that frame inside the guard,
    // trapping `MemoryFault` on *every* tier once #1094 made the guard unconditional (#1134). `49152` is
    // chibicc's own `_start` frame base — a valid data-SP clear of both regions with ample headroom
    // below the 128 KiB window. The measured value (Σi) and timing are sp-independent (an unbounded,
    // still-masked block param), so the baseline stays comparable.
    c_kernel(
        "locals_c",
        SRC,
        vec![49152],
        WAT32.to_string(),
        Some(WAT64.to_string()),
        Some(native_locals),
    )
}

/// **Irreducible control flow (§1a/D2 differentiator).** A `goto` into the middle of a loop gives
/// the loop two entry points → an irreducible CFG. Temen runs it natively (chibicc → IR, no
/// restructuring); the wasm lane is **`clang --target=wasm32`** output, where LLVM's wasm backend
/// must reloop it (the Stackifier + `fix-irreducible-control-flow` pass — a dispatch branch per
/// iteration), so the *same C* exercises "wasm forces a relooper, temen doesn't". The wasm here is a
/// genuine C→wasm compile rather than hand-written WAT. No `native` lane (Rust has no `goto`; a
/// structured rewrite would be a different CFG — same call we make for `simd`). `clang` `-O2` can
/// sometimes remove the irreducibility, in which case the relooper cost is small — an honest
/// measurement either way. Skipped (like the other C kernels) if the toolchain is unavailable.
fn irreducible_from_c() -> Result<Resolved, String> {
    const SRC: &str = "long long run(long long n){\n  \
        long long a = 0, b = 0, i = 0;\n  \
        if (n & 1) goto odd;\n  \
        while (i < n) {\n    \
            a += i; i++;\n  \
        odd:\n    \
            b += i * 3; i++;\n  \
        }\n  \
        return a + b;\n}\n\
        int main(){ return (int)run(0); }\n";
    let ir = compile_c_to_ir(SRC)?;
    let m = temen_text::parse_module(&ir).map_err(|e| format!("parse frontend IR: {e:?}"))?;
    let entry = m
        .funcs
        .iter()
        .position(|f| {
            f.params == [temen_ir::ValType::I64, temen_ir::ValType::I64]
                && f.results == [temen_ir::ValType::I64]
        })
        .ok_or("no `run(i64,i64)->i64` entry in frontend output")? as u32;
    let wasm = compile_c_to_wasm(SRC)?;
    Ok(Resolved {
        name: "irreducible".into(),
        ir,
        entry,
        lead_args: vec![0],
        wat32: String::new(),
        wat64: None,
        mode: Mode::Compute,
        native: None,
        wasm32_bytes: Some(wasm),
        n_span: None,
        interp_span: None,
    })
}

/// Compile `src` to a wasm32 module (exporting `run`) with stock `clang` + `wasm-ld`, returning the
/// bytes. Used for the `irreducible` kernel so LLVM's wasm backend does the relooping. `Err` (caller
/// skips the kernel) if `clang`'s wasm target is unavailable.
fn compile_c_to_wasm(src: &str) -> Result<Vec<u8>, String> {
    use std::process::Command;
    let base = std::env::temp_dir().join(format!("temen_bench_wasm_{}", std::process::id()));
    let cfile = base.with_extension("c");
    let wfile = base.with_extension("wasm");
    std::fs::write(&cfile, src).map_err(|e| format!("write temp C: {e}"))?;
    let ok = Command::new("clang")
        .args([
            "--target=wasm32",
            "-O2",
            "-nostdlib",
            "-Wl,--no-entry",
            "-Wl,--export=run",
            "-o",
            wfile.to_str().unwrap(),
            cfile.to_str().unwrap(),
        ])
        .status()
        .map_err(|e| format!("run clang: {e}"))?
        .success();
    if !ok {
        return Err("clang --target=wasm32 failed".into());
    }
    std::fs::read(&wfile).map_err(|e| format!("read wasm: {e}"))
}

/// Build the chibicc fork (idempotent `make`) and compile `src` to our text IR. Returns `Err`
/// (so the caller can skip the kernel) if the C toolchain / frontend is unavailable.
fn compile_c_to_ir(src: &str) -> Result<String, String> {
    use std::process::Command;
    // `CARGO_MANIFEST_DIR` is `<repo>/bench`; the frontend lives at `<repo>/frontend/chibicc`.
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .ok_or("no repo root above CARGO_MANIFEST_DIR")?;
    let dir = root.join("frontend/chibicc");
    let ok = Command::new("make")
        .arg("-s")
        .current_dir(&dir)
        .status()
        .map_err(|e| format!("run make: {e}"))?
        .success();
    if !ok {
        return Err("chibicc build failed".into());
    }
    let base = std::env::temp_dir().join(format!("temen_bench_{}", std::process::id()));
    let cfile = base.with_extension("c");
    let irfile = base.with_extension("temen");
    std::fs::write(&cfile, src).map_err(|e| format!("write temp C: {e}"))?;
    let ok = Command::new(dir.join("chibicc"))
        .args([
            "-cc1",
            "--emit-ir",
            "-cc1-input",
            cfile.to_str().unwrap(),
            "-cc1-output",
            irfile.to_str().unwrap(),
            cfile.to_str().unwrap(),
        ])
        .status()
        .map_err(|e| format!("run chibicc: {e}"))?
        .success();
    if !ok {
        return Err("chibicc --emit-ir failed".into());
    }
    std::fs::read_to_string(&irfile).map_err(|e| format!("read frontend IR: {e}"))
}

/// Compile + instantiate a wasm module and return its `(i64) -> i64` entry, store and all.
fn wasm_entry(engine: &Engine, wasm: &[u8]) -> (Store<HostState>, TypedFunc<i64, i64>) {
    let module = Module::new(engine, wasm).expect("wasmtime compile");
    let mut store = Store::new(engine, None);
    let instance = Instance::new(&mut store, &module, &[]).expect("instantiate");
    let run = instance
        .get_typed_func(&mut store, "run")
        .expect("entry `run`");
    (store, run)
}

/// Like [`wasm_entry`] but links the host imports the `HostCall` kernels need — the wasm
/// counterpart of [`bench_thunk`]: `host.op` (`x -> x+1`) and `host.sum` (sum a `(ptr, len)`
/// slice read in place from linear memory). The exported `Memory` is **cached in the store**
/// so `host.sum` skips the per-call export lookup — the perf-conscious wasm baseline, so the
/// comparison is like-for-like: both engines do the same zero-copy read, only the boundary
/// mechanism differs.
fn wasm_entry_host(engine: &Engine, wasm: &[u8]) -> (Store<HostState>, TypedFunc<i64, i64>) {
    let module = Module::new(engine, wasm).expect("wasmtime compile");
    let mut linker: Linker<HostState> = Linker::new(engine);
    // Imports use the temen-wasm host-ABI convention (module = capability type_id, name = op) so the
    // *same WAT* transpiles to `call.cap <type_id> <op>` under `--from-wasm`: "0"/"0" → op 0 (scalar
    // x+1), "0"/"1" → op 1 (sum a borrow buffer), matching `bench_thunk`'s op dispatch.
    linker
        .func_wrap("0", "0", |x: i64| -> i64 { x.wrapping_add(1) })
        .expect("define host op 0");
    linker
        .func_wrap(
            "0",
            "1",
            |caller: Caller<'_, HostState>, ptr: i32, len: i32| -> i64 {
                let mem = caller.data().expect("memory cached in store"); // Memory is Copy
                let data = mem.data(&caller);
                let (p, l) = (ptr as usize, len as usize);
                data[p..p + l].iter().map(|&b| b as i64).sum()
            },
        )
        .expect("define host op 1");
    let mut store = Store::new(engine, None);
    let instance = linker
        .instantiate(&mut store, &module)
        .expect("instantiate (host-call)");
    // Cache the exported memory (if any) so `host.sum` avoids a per-call export lookup.
    if let Some(mem) = instance.get_memory(&mut store, "memory") {
        *store.data_mut() = Some(mem);
    }
    let run = instance
        .get_typed_func(&mut store, "run")
        .expect("entry `run`");
    (store, run)
}

/// Average wall time per call of `f`, in seconds, after a short warm-up.
fn per_call(iters: u32, mut f: impl FnMut()) -> f64 {
    for _ in 0..(iters / 4).max(1) {
        f();
    }
    let t = Instant::now();
    for _ in 0..iters {
        f();
    }
    t.elapsed().as_secs_f64() / iters as f64
}

/// Per-iteration time (ns) of `run(n)`, by subtraction over the span `(n_big, n_small)`:
/// steady-state compute for `Compute` kernels, one host crossing for `HostCall` ones. What a run costs
/// besides its loop (the JIT's compile, a wasm call) is the same at both ends, so it cancels.
fn per_iter_ns((n_big, n_small): (i64, i64), mut run: impl FnMut(i64)) -> f64 {
    let big = per_call(PER_SAMPLE, || run(n_big));
    let small = per_call(PER_SAMPLE, || run(n_small));
    (big - small) * 1e9 / (n_big - n_small) as f64
}

/// #2634 — `least` lengthened so its big end runs for about [`SAMPLE_SECS`] in the lane `run` times.
/// The probe times the big end alone, whose per-call cost is a rounding error at its count. A sample
/// subtracts the small end too, but that end runs for microseconds: a stall of a millisecond or two in
/// it could zero the difference and stretch the span to its cap, a billion iterations.
fn sized_span(least: (i64, i64), mut run: impl FnMut(i64)) -> (i64, i64) {
    let per_iter_ns = per_call(PER_SAMPLE, || run(least.0)) * 1e9 / least.0 as f64;
    let n = (SAMPLE_SECS * 1e9 / per_iter_ns.max(0.01)).min(1e9) as i64;
    (n.max(least.0), least.1)
}

/// #2634 — `ir` with `units` no-op accesses at the top of its entry function's first block, ahead of
/// its loop: each loads a word of the window and stores it back, so the kernel's result does not
/// change. Cranelift drops the store as idempotent, but it keeps the load, which can trap, so each unit
/// moves the loop by one 7- or 8-byte load (#2749). A module with no window gets a small one; the words
/// sit just past the NULL guard (#1094).
fn padded(ir: &str, entry: u32, units: usize) -> String {
    if units == 0 {
        return ir.to_string();
    }
    let mut out = String::new();
    if !ir.lines().any(|l| l.starts_with("memory ")) {
        out.push_str("memory 16\n");
    }
    let (mut funcs, mut done) = (0, false);
    for line in ir.split_inclusive('\n') {
        out.push_str(line);
        funcs += u32::from(line.starts_with("func "));
        if !done && funcs == entry + 1 && line.trim_start().starts_with("block 0 ") {
            out.push_str("  vpad_at = i64.const 16384\n");
            for u in 0..units {
                let off = 8 * u;
                out.push_str(&format!(
                    "  vpad_{u} = i64.load vpad_at offset={off}\n  i64.store vpad_at vpad_{u} offset={off}\n"
                ));
            }
            done = true;
        }
    }
    assert!(done, "no entry block to pad");
    out
}

/// #2749 — the wasm twin of [`padded`]: `wat` with `units` of the same no-op access at the top of its
/// exported `run`, ahead of its loop, and a page of memory if it has none. Wasmtime's Cranelift keeps
/// the load and drops the store just as the JIT does, so a unit moves either engine's loop alike.
fn padded_wat(wat: &str, units: usize) -> String {
    if units == 0 {
        return wat.to_string();
    }
    const RUN: &str = "(func (export \"run\")";
    let func = wat.find(RUN).expect("an exported `run`");
    // The body starts past the signature and the locals, groups with no parens inside.
    let mut body = func + RUN.len();
    loop {
        let rest = &wat[body..];
        let group = rest.trim_start();
        if !["(param", "(result", "(local"]
            .iter()
            .any(|g| group.starts_with(g))
        {
            break;
        }
        body += rest.len() - group.len() + group.find(')').expect("a closed group") + 1;
    }
    let addr = if wat.contains("(memory i64") {
        "i64"
    } else {
        "i32"
    };
    let memory = if wat.contains("(memory") {
        ""
    } else {
        "(memory 1)\n  "
    };
    let accesses: String = (0..units)
        .map(|u| {
            let a = 16384 + 8 * u;
            format!("\n    (i64.store ({addr}.const {a}) (i64.load ({addr}.const {a})))")
        })
        .collect();
    let (head, sig, rest) = (&wat[..func], &wat[func..body], &wat[body..]);
    format!("{head}{memory}{sig}{accesses}{rest}")
}

/// The mean of `v`.
fn mean(v: &[f64]) -> f64 {
    v.iter().sum::<f64>() / v.len() as f64
}

/// Raw per-iteration timings for one kernel (ns for compute, ms for cold start), each the
/// **min over `reps`** measurements (best observed per engine — the noise floor we compare); for a
/// lane timed at several [`LAYOUTS`], the mean of those per-layout mins.
struct Raw {
    /// The JIT lane's per-iteration ns: the mean of its [`LAYOUTS`].
    temen_ns: f64,
    /// #2634 — the JIT lane's slowest layout over its fastest.
    temen_spread: f64,
    /// The wasm32 lane's per-iteration ns: the mean of its [`LAYOUTS`] (#2749), or the one time of
    /// pre-compiled bytes.
    w32_ns: f64,
    /// The wasm64 lane's per-iteration ns, the mean of its [`LAYOUTS`] (kernels with a wasm64 form).
    w64_ns: Option<f64>,
    /// The interp lane's per-iteration ns (`Compute` kernels only — `None` for `HostCall`).
    interp_ns: Option<f64>,
    /// The native lane's per-iteration ns (kernels with a [`Kernel::native`] twin; `None` else).
    native_ns: Option<f64>,
    temen_cold: f64,
    wmt_cold: f64,
}

impl Raw {
    /// The machine-portable ratios we track (higher = temen/our lane slower): compute vs wasm32,
    /// compute vs wasm64 (when the kernel has a wasm64 form), cold start vs Wasmtime, the interp
    /// lane's slowdown vs our JIT (`interp ÷ jit`), and our JIT's overhead over the native ceiling
    /// (`jit ÷ native`, ≥1 ⇒ how many× the JIT runs over bare-metal). The last two are `None` for
    /// kernels lacking that lane. Ratios are the *tracked* signal — far more portable across
    /// machines than the absolute ns (see the baseline header).
    fn ratios(&self) -> Ratios {
        Ratios {
            compute32: self.temen_ns / self.w32_ns,
            compute64: self.w64_ns.map(|v| self.temen_ns / v),
            cold: self.temen_cold / self.wmt_cold,
            interp_vs_jit: self.interp_ns.map(|v| v / self.temen_ns),
            jit_vs_native: self.native_ns.map(|v| self.temen_ns / v),
        }
    }
}

/// The tracked per-kernel ratios (see [`Raw::ratios`]). A struct rather than a tuple now that there
/// are five, so call sites read by name.
struct Ratios {
    compute32: f64,
    compute64: Option<f64>,
    cold: f64,
    interp_vs_jit: Option<f64>,
    jit_vs_native: Option<f64>,
}

/// Run the temen-opt AOT optimizer over `m`, re-verifying the result, and return the optimized module
/// **and the entry function's new index**. The optimizer runs dead-function elimination, which can drop
/// (e.g. an unused `main`) and renumber functions, so the caller's original `entry` index would be
/// stale afterward. To keep it findable we tag the entry as an export before optimizing (a root DFE
/// must preserve) and resolve its new index by that tag. A verify failure falls back to the unoptimized
/// module with a note (and the original entry), so a kernel is never silently miscompiled — the
/// cross-check below would also catch a wrong result.
fn optimize_ir(m: &temen_ir::Module, entry: u32, name: &str) -> (temen_ir::Module, u32) {
    const TAG: &str = "__bench_entry";
    let mut tagged = m.clone();
    tagged.exports.push(temen_ir::Export {
        name: TAG.into(),
        func: entry,
    });
    let opt = temen_opt::optimize_module(&tagged);
    match temen_verify::verify_module(&opt) {
        Ok(()) => {
            let e = opt
                .resolve_export(TAG)
                .expect("entry export survives optimization");
            (opt, e)
        }
        Err(e) => {
            eprintln!(
                "note: --optimize keeps `{name}` unoptimized (temen-opt output failed verify: {e:?})"
            );
            (m.clone(), entry)
        }
    }
}

/// Time one kernel, taking the **best (min)** of `reps` passes per engine. Cross-checks every
/// engine agrees on the result first, so we never benchmark a miscompile.
fn measure(engine: &Engine, k: &Resolved, reps: u32, optimize: bool) -> Raw {
    // The JIT and wasm lanes run the kernel at `LAYOUTS` code layouts (#2634, #2749): its code with
    // 0, 2, 4, … padding units ahead of the loop ([`padded`], [`padded_wat`]). Layout 0 is the code as
    // written, which the interp lane and the cold start run.
    let units = |layout: usize| 2 * layout;
    let layouts: Vec<(temen_ir::Module, u32)> = (0..LAYOUTS)
        .map(|layout| {
            let m = temen_text::parse_module(&padded(&k.ir, k.entry, units(layout)))
                .expect("parse our IR text");
            if optimize {
                optimize_ir(&m, k.entry, &k.name)
            } else {
                (m, k.entry)
            }
        })
        .collect();
    let (m, entry) = (&layouts[0].0, layouts[0].1);
    let wasm_layouts = |wat: &str| -> Vec<Vec<u8>> {
        (0..LAYOUTS)
            .map(|layout| wat::parse_str(padded_wat(wat, units(layout))).expect("assemble WAT"))
            .collect()
    };
    // wasm32 bytes come either pre-compiled (the `irreducible` kernel's clang output, which has no
    // text to pad, so one layout) or by assembling the hand-written WAT.
    let wasm32 = match &k.wasm32_bytes {
        Some(b) => vec![b.clone()],
        None => wasm_layouts(&k.wat32),
    };
    let wasm64 = k.wat64.as_deref().map(wasm_layouts);
    // `Compute` kernels time the inner loop; `HostCall` kernels make one host crossing per
    // iteration, so they use the no-cap vs cap-thunk Temen path, the import-linked wasm path, and
    // a smaller least span (a host call ≫ a compute op). A kernel may set its own (`n_span`) — the
    // cache-miss kernel does, since both ends must exceed its working set.
    let least = k.n_span.unwrap_or(match k.mode {
        Mode::Compute => (N_BIG, N_SMALL),
        Mode::HostCall | Mode::Dispatch => (N_HOST_BIG, N_HOST_SMALL),
    });
    let n_small = least.1;
    let temen = |m: &temen_ir::Module, entry: u32, n: i64| match k.mode {
        Mode::Compute => temen_call(m, entry, &k.lead_args, n),
        Mode::HostCall => temen_call_host(m, entry, &k.lead_args, n),
        Mode::Dispatch => temen_call_dispatch(m, entry, &k.lead_args, n),
    };
    let inst = |wasm: &[u8]| match k.mode {
        Mode::Compute => wasm_entry(engine, wasm),
        Mode::HostCall | Mode::Dispatch => wasm_entry_host(engine, wasm),
    };

    // Cross-check every engine, and every layout, agrees before timing (never benchmark a
    // miscompile).
    let ours = temen(m, entry, n_small);
    for (lm, le) in &layouts[1..] {
        assert_eq!(
            ours,
            temen(lm, *le, n_small),
            "kernel `{}`: a padded layout disagrees",
            k.name
        );
    }
    let w64_layouts = wasm64.iter().flatten().map(|w| ("wasm64", w));
    for (lane, w) in wasm32.iter().map(|w| ("wasm32", w)).chain(w64_layouts) {
        let (mut s, run) = inst(w);
        assert_eq!(
            ours,
            run.call(&mut s, n_small).unwrap(),
            "kernel `{}`: temen vs {lane} disagree",
            k.name
        );
    }
    // The interp lane runs the *same IR* (`Compute` kernels only); the native lane runs its Rust
    // twin. Both must agree with the JIT before we time them (never benchmark a divergent lane).
    let interp = (k.mode == Mode::Compute).then_some(());
    if interp.is_some() {
        assert_eq!(
            ours,
            interp_call(m, entry, &k.lead_args, n_small),
            "kernel `{}`: temen vs interp disagree",
            k.name
        );
    }
    if let Some(nat) = k.native {
        assert_eq!(
            ours,
            nat(n_small),
            "kernel `{}`: temen vs native disagree",
            k.name
        );
    }

    // #2634: one span for the JIT, wasm and native lanes, sized from wasm32 (whose timing holds no
    // compile), and the interp lane's own.
    let span = {
        let (mut s32, run32) = inst(&wasm32[0]);
        sized_span(least, |n| {
            black_box(run32.call(&mut s32, n).unwrap());
        })
    };
    let interp_least = k.interp_span.unwrap_or((N_INTERP_BIG, N_INTERP_SMALL));
    let interp_span = interp.map(|_| {
        sized_span(interp_least, |n| {
            black_box(interp_call(m, entry, &k.lead_args, n));
        })
    });

    let mut raw = Raw {
        temen_ns: f64::INFINITY,
        temen_spread: 1.0,
        w32_ns: f64::INFINITY,
        w64_ns: None,
        interp_ns: interp.map(|_| f64::INFINITY),
        native_ns: k.native.map(|_| f64::INFINITY),
        temen_cold: f64::INFINITY,
        wmt_cold: f64::INFINITY,
    };
    // Each layout's best time, per lane; a lane's time is their mean.
    let mut jit = [f64::INFINITY; LAYOUTS];
    let mut w32 = vec![f64::INFINITY; wasm32.len()];
    let mut w64 = vec![f64::INFINITY; wasm64.as_ref().map_or(0, Vec::len)];
    let min = |best: Option<f64>, v: f64| best.map(|b| b.min(v));
    for _ in 0..reps.max(1) {
        // --- per-iteration time (subtraction isolates the loop body / the host call) ---
        for (best, (lm, le)) in jit.iter_mut().zip(&layouts) {
            *best = best.min(per_iter_ns(span, |n| {
                black_box(temen(lm, *le, n));
            }));
        }
        let w64_bests = w64.iter_mut().zip(wasm64.iter().flatten());
        for (best, w) in w32.iter_mut().zip(&wasm32).chain(w64_bests) {
            let (mut s, run) = inst(w);
            *best = best.min(per_iter_ns(span, |n| {
                black_box(run.call(&mut s, n).unwrap());
            }));
        }
        // --- interp lane: the same IR via the reference interpreter, over its own span (it is
        // ~100–1000× slower; per-iteration cost is span-independent). ---
        if let Some(span) = interp_span {
            let v = per_iter_ns(span, |n| {
                black_box(interp_call(m, entry, &k.lead_args, n));
            });
            raw.interp_ns = min(raw.interp_ns, v);
        }
        // --- native lane: the Rust twin (same span as the VMs; setup cost cancels). ---
        if let Some(nat) = k.native {
            let v = per_iter_ns(span, |n| {
                black_box(nat(n));
            });
            raw.native_ns = min(raw.native_ns, v);
        }

        // --- cold start: source bytes → first result for a trivial (n=0) program (wasm32) ---
        let temen_cold = per_call(60, || {
            black_box(temen(m, entry, 0));
        }) * 1e3;
        raw.temen_cold = raw.temen_cold.min(temen_cold);
        let wmt_cold = per_call(60, || {
            let (mut s, f) = inst(&wasm32[0]);
            black_box(f.call(&mut s, 0).unwrap());
        }) * 1e3;
        raw.wmt_cold = raw.wmt_cold.min(wmt_cold);
    }
    raw.temen_ns = mean(&jit);
    let (fastest, slowest) = jit.iter().fold((f64::INFINITY, 0.0f64), |(lo, hi), &t| {
        (lo.min(t), hi.max(t))
    });
    raw.temen_spread = slowest / fastest;
    raw.w32_ns = mean(&w32);
    raw.w64_ns = (!w64.is_empty()).then(|| mean(&w64));
    raw
}

/// Value following `flag` in the arg list, if present (`--flag value`).
fn flag_value(args: &[String], flag: &str) -> Option<String> {
    args.iter()
        .position(|a| a == flag)
        .and_then(|i| args.get(i + 1).cloned())
}

/// #728 — the CPU this run is on, as Linux names it (`/proc/cpuinfo`'s `model name`; `unknown`
/// elsewhere). It keys the run's baseline: the nightly's runners come with more than one CPU model,
/// and the same commit's ratios differ by up to 2x between them.
fn cpu_model() -> String {
    std::fs::read_to_string("/proc/cpuinfo")
        .ok()
        .and_then(|info| {
            info.lines().find_map(|line| {
                let (key, value) = line.split_once(':')?;
                (key.trim() == "model name").then(|| value.trim().to_string())
            })
        })
        .unwrap_or_else(|| "unknown".into())
}

/// A baseline file's sections in file order: a CPU model ([`cpu_model`]) and the rows taken on it
/// ([`baseline_rows`]).
type Sections = Vec<(String, Vec<String>)>;

/// Record this run's ratios as its CPU's section of the baseline file at `path`, leaving the other
/// CPUs' sections as they are.
fn save_baseline(path: &str, results: &[(Resolved, Raw)]) {
    let mut sections = match std::fs::read_to_string(path) {
        Ok(text) => parse_sections(path, &text),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Vec::new(),
        Err(e) => panic!("read baseline `{path}`: {e}"),
    };
    let cpu = cpu_model();
    put_section(&mut sections, &cpu, baseline_rows(results));
    std::fs::write(path, baseline_text(&sections))
        .unwrap_or_else(|e| panic!("write baseline `{path}`: {e}"));
    eprintln!("wrote the baseline for `{cpu}` to {path}");
}

/// Make `rows` the section for `cpu`: in its place if it has one, at the end if not.
fn put_section(sections: &mut Sections, cpu: &str, rows: Vec<String>) {
    match sections.iter_mut().find(|(c, _)| c == cpu) {
        Some(section) => section.1 = rows,
        None => sections.push((cpu.to_string(), rows)),
    }
}

/// This run's tracked ratios, a row per kernel (`NA` for a ratio the kernel lacks: no wasm64 form,
/// or no interp/native lane).
fn baseline_rows(results: &[(Resolved, Raw)]) -> Vec<String> {
    let na = |v: Option<f64>| v.map(|x| format!("{x:.3}")).unwrap_or_else(|| "NA".into());
    results
        .iter()
        .map(|(k, raw)| {
            let r = raw.ratios();
            format!(
                "{},{:.3},{},{:.3},{},{}",
                k.name,
                r.compute32,
                na(r.compute64),
                r.cold,
                na(r.interp_vs_jit),
                na(r.jit_vs_native),
            )
        })
        .collect()
}

/// One CPU's section of a baseline file: its `cpu:` line, then its rows.
fn section_text(cpu: &str, rows: &[String]) -> String {
    let mut out = format!("cpu: {cpu}\n");
    for row in rows {
        out.push_str(row);
        out.push('\n');
    }
    out
}

/// A baseline file holding `sections`, under a header that says what the numbers are and how to
/// regenerate them.
fn baseline_text(sections: &[(String, Vec<String>)]) -> String {
    let mut out = String::from(
        "# temen-bench baseline — the tracked signal is the RATIO (temen / wasm), which is far more\n\
         # portable across machines than the absolute ns. `--check` flags any ratio that grew past\n\
         # the tolerance (temen got relatively slower). The same commit's ratios differ by up to 2x\n\
         # between CPU models (#728), so the file keeps a section per CPU model, and a run is checked\n\
         # only against its own CPU's section: on a CPU with none, `--check` only reports. The nightly\n\
         # bench job's log ends with its run as a section to paste here. Elsewhere:\n\
         # cargo run --release -- --save-baseline FILE (writes this machine's section only).\n\
         # columns: kernel,compute_vs_wasm32,compute_vs_wasm64,cold_vs_wasmtime,interp_vs_jit,jit_vs_native\n",
    );
    for (cpu, rows) in sections {
        out.push('\n');
        out.push_str(&section_text(cpu, rows));
    }
    out
}

/// Split a baseline file into its [`Sections`]: a `cpu:` line starts one, and each row belongs to
/// the `cpu:` line above it. Comments and blank lines are skipped.
fn parse_sections(path: &str, text: &str) -> Sections {
    let mut sections = Sections::new();
    for line in text.lines().map(str::trim) {
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        if let Some(cpu) = line.strip_prefix("cpu:") {
            sections.push((cpu.trim().to_string(), Vec::new()));
        } else if let Some((_, rows)) = sections.last_mut() {
            rows.push(line.to_string());
        } else {
            panic!("baseline `{path}`: row `{line}` comes before any `cpu:` line");
        }
    }
    sections
}

/// One tracked baseline row loaded from a file.
struct BaseRow {
    compute32: f64,
    compute64: Option<f64>,
    cold: f64,
    interp_vs_jit: Option<f64>,
    jit_vs_native: Option<f64>,
}

/// Parse one section's rows, as [`baseline_rows`] writes them.
fn parse_rows(rows: &[String]) -> std::collections::HashMap<String, BaseRow> {
    let opt = |s: &str| (s != "NA").then(|| s.parse().expect("baseline ratio"));
    rows.iter()
        .map(|line| {
            let f: Vec<&str> = line.split(',').collect();
            assert!(f.len() == 6, "baseline line `{line}`: want 6 fields");
            let row = BaseRow {
                compute32: f[1].parse().expect("compute32"),
                compute64: opt(f[2]),
                cold: f[3].parse().expect("cold"),
                interp_vs_jit: opt(f[4]),
                jit_vs_native: opt(f[5]),
            };
            (f[0].to_string(), row)
        })
        .collect()
}

/// Rerun, compare each ratio to this CPU's section of the baseline, print a table, and return
/// `true` if **no** ratio regressed past `tol` (a fractional increase, e.g. `0.25` = 25%). A
/// missing baseline kernel is reported but not a regression; an unexpectedly *improved* ratio just
/// prints `ok`. On a CPU the baseline has no section for, it only reports (#728).
fn check_baseline(path: &str, results: &[(Resolved, Raw)], tol: f64, require_cpu: bool) -> bool {
    let text =
        std::fs::read_to_string(path).unwrap_or_else(|e| panic!("read baseline `{path}`: {e}"));
    let cpu = cpu_model();
    let rows = baseline_rows(results);
    // #2703, #728: the log ends with this run as its CPU's section, so (re-)baselining a runner's
    // CPU is a copy from its log.
    let this_run = format!(
        "\nThis run as its CPU's section of {path}:\n\n{}",
        section_text(&cpu, &rows)
    );
    let Some((_, base_rows)) = parse_sections(path, &text)
        .into_iter()
        .find(|(c, _)| *c == cpu)
    else {
        let msg = format!(
            "No baseline for this CPU in {path} (cpu: {cpu}); \
             regression check skipped (paste the section below into {path})."
        );
        if std::env::var_os("GITHUB_ACTIONS").is_some() {
            println!("::warning title=Missing bench baseline for CPU::{msg}");
        }
        eprintln!("warning: {msg}");
        println!("{this_run}");
        return !require_cpu;
    };
    let base = parse_rows(&base_rows);
    println!(
        "regression check vs {path}, cpu: {cpu}  (tol {:.0}%, ratio = temen/wasm, lower is better)\n",
        tol * 100.0
    );
    println!(
        "{:<11} {:<16} {:>9} {:>9} {:>8}  status",
        "kernel", "metric", "baseline", "current", "delta"
    );
    let mut ok = true;
    for (k, raw) in results {
        let Some(b) = base.get(k.name.as_str()) else {
            println!(
                "{:<11} {:<16} {:>9} {:>9.3} {:>8}  MISSING (no row: nothing gates it)",
                k.name,
                "compute/wasm32",
                "-",
                raw.ratios().compute32,
                "-"
            );
            continue;
        };
        let r = raw.ratios();
        // `gating: false` prints the drift but never fails the check. Used for `cold/wasmtime`:
        // cold-start wall-clock against an *external* wasmtime is dominated by runner generation
        // and wasmtime-version drift, not by our codegen — the 2026-07 CI audit (ISSUES.md I17)
        // found that row past any sane tolerance on 24 of 25 red nightlies (drifting +40→108%
        // over a month) while every compute ratio stayed put, making the lane red-by-construction
        // and therefore signal-free. The same-run temen/wasm ratios remain the gate.
        let mut row = |metric: &str, baseline: f64, current: f64, gating: bool| {
            let delta = current / baseline - 1.0;
            let over = delta > tol;
            let regressed = over && gating;
            ok &= !regressed;
            println!(
                "{:<11} {:<16} {:>9.3} {:>9.3} {:>+7.1}%  {}",
                k.name,
                metric,
                baseline,
                current,
                delta * 100.0,
                if regressed {
                    "REGRESSED"
                } else if over {
                    "high (info-only)"
                } else {
                    "ok"
                }
            );
        };
        row("compute/wasm32", b.compute32, r.compute32, true);
        if let (Some(bv), Some(cv)) = (b.compute64, r.compute64) {
            row("compute/wasm64", bv, cv, true);
        }
        row("cold/wasmtime", b.cold, r.cold, false);
        if let (Some(bv), Some(cv)) = (b.interp_vs_jit, r.interp_vs_jit) {
            row("interp/jit", bv, cv, true);
        }
        if let (Some(bv), Some(cv)) = (b.jit_vs_native, r.jit_vs_native) {
            row("jit/native", bv, cv, true);
        }
    }
    println!("{this_run}");
    if ok {
        println!("\nOK - no ratio regressed past {:.0}%.", tol * 100.0);
    } else {
        println!(
            "\nREGRESSION - a ratio grew past {:.0}% (temen got relatively slower). If intended,\n\
             re-baseline with `--save-baseline {path}`.",
            tol * 100.0
        );
    }
    ok
}

fn print_table(results: &[(Resolved, Raw)]) {
    println!(
        "Four lanes — same algorithm as native (Rust), jit (temen-jit), interp (temen-interp, same IR),\n\
         and wasm (Wasmtime); all but native via Cranelift.  ratio = temen / wasm  (<1 = temen faster).\n\
         `i/jit` = interp ÷ jit (the interpreter's slowdown); `jit/nat` = jit ÷ native (how many×\n\
         the JIT runs over the bare-metal ceiling — ≈1× ⇒ near-native).\n\
         Expect: alu compute ≈1× vs wasm; cold-start <1×.  Memory: where the lowering proves an\n\
         address in the window it drops the mask, and temen runs about as fast as wasm32 (whose\n\
         guard pages are free) and faster than wasm64 (whose bounds check stays): memsum, scatter,\n\
         cache. Where it can't, the mask costs (locals_c).\n\
         Interface (host calls, §1a): `hostcall` (scalar call.cap vs a wasm import) is temen-\n\
         slower today — call.cap is a generic arg-packing thunk; devirtualization (D45) is\n\
         deferred. `hostbuf` (a zero-copy (ptr,len) borrow buffer the host reads in place)\n\
         is temen-faster even vs a cached-memory wasm import — the §7 win. Host kernels have no\n\
         interp/native lane (`—`); their ns/ratio are per *host call*.\n\
         Each lane's span is sized so a sample runs about {sample_ms:.0} ms. The JIT and wasm lanes run\n\
         each kernel at {LAYOUTS} code layouts and report their mean; `spread` is the JIT's slowest\n\
         layout over its fastest.\n",
        sample_ms = SAMPLE_SECS * 1e3,
    );
    println!(
        "{:<13} | {:>8} {:>8} {:>6} {:>8} {:>6} {:>7} | {:>8} {:>6} | {:>8} {:>6} | {:>8} {:>8} {:>6}",
        "kernel",
        "native",
        "jit",
        "spread",
        "interp",
        "i/jit",
        "jit/nat",
        "wasm32",
        "ratio",
        "wasm64",
        "ratio",
        "temen",
        "wasm32",
        "ratio"
    );
    println!(
        "{:<13} | {:>8} {:>8} {:>6} {:>8} {:>6} {:>7} | {:>8} {:>6} | {:>8} {:>6} | {:>8} {:>8} {:>6}",
        "", "ns/it", "ns/it", "", "ns/it", "", "", "ns/it", "", "ns/it", "", "cold ms", "cold ms", ""
    );
    let fmt_ns = |o: Option<f64>| o.map(|v| format!("{v:.3}")).unwrap_or_else(|| "—".into());
    let fmt_ratio = |o: Option<f64>| o.map(|v| format!("{v:.2}×")).unwrap_or_else(|| "—".into());
    for (k, raw) in results {
        let r = raw.ratios();
        let (w64s, r64) = match (raw.w64_ns, r.compute64) {
            (Some(v), Some(rr)) => (format!("{v:.3}"), format!("{rr:.2}×")),
            _ => ("—".into(), "—".into()),
        };
        println!(
            "{:<13} | {:>8} {:>8.3} {:>5.2}× {:>8} {:>6} {:>7} | {:>8.3} {:>5.2}× | {:>8} {:>6} | {:>8.4} {:>8.4} {:>5.2}×",
            k.name,
            fmt_ns(raw.native_ns),
            raw.temen_ns,
            raw.temen_spread,
            fmt_ns(raw.interp_ns),
            fmt_ratio(r.interp_vs_jit),
            fmt_ratio(r.jit_vs_native),
            raw.w32_ns,
            r.compute32,
            w64s,
            r64,
            raw.temen_cold,
            raw.wmt_cold,
            r.cold,
        );
    }
}

fn print_csv(results: &[(Resolved, Raw)]) {
    let na = |o: Option<f64>| o.map(|v| format!("{v:.3}")).unwrap_or_else(|| "NA".into());
    for (k, raw) in results {
        let r = raw.ratios();
        let (w64s, r64) = match (raw.w64_ns, r.compute64) {
            (Some(v), Some(rr)) => (format!("{v:.3}"), format!("{rr:.3}")),
            _ => ("NA".into(), "NA".into()),
        };
        // kernel, temen, wasm32, c32, wasm64, r64, temen_cold, wmt_cold, cold, interp, native, i/jit,
        // jit/native, the JIT's layout spread
        println!(
            "{},{:.3},{:.3},{:.3},{w64s},{r64},{:.4},{:.4},{:.3},{},{},{},{},{:.3}",
            k.name,
            raw.temen_ns,
            raw.w32_ns,
            r.compute32,
            raw.temen_cold,
            raw.wmt_cold,
            r.cold,
            na(raw.interp_ns),
            na(raw.native_ns),
            na(r.interp_vs_jit),
            na(r.jit_vs_native),
            raw.temen_spread,
        );
    }
}

/// Shared Wasmtime engine configuration for both `main` and `every_kernel_runs_on_every_tier`:
/// - `wasm_memory64`: compiles `(memory i64 …)` twins without altering wasm32 lowering.
/// - `wasm_threads` + `shared_memory`: drives the `--threads` concurrency comparison.
/// - `wasm_wide_arithmetic`: enables `i64.mul_wide_u`/`i64.add128` for `wide_mul`, measuring the
///   exact gap against Temen's current schoolbook expansion (#3527).
fn make_engine() -> Engine {
    let mut config = Config::new();
    config.wasm_memory64(true);
    config.wasm_threads(true);
    config.shared_memory(true);
    config.wasm_wide_arithmetic(true);
    Engine::new(&config).expect("engine")
}

fn main() {
    // #2779 — `.cargo/config.toml` aligns every function to 64 bytes, but cargo drops it when
    // `RUSTFLAGS` is set. A build without it leaves these two aligned only by chance (1 in 16).
    let at = [temen_call_host as *const (), measure as *const ()];
    if at.iter().any(|&f| f as usize % 64 != 0) {
        eprintln!(
            "warning: built without .cargo/config.toml's function alignment (is RUSTFLAGS set?): \
             a lane through host code can move with unrelated code (#2779)"
        );
    }
    let args: Vec<String> = std::env::args().skip(1).collect();
    let csv = args.iter().any(|a| a == "--csv");
    // `--from-wasm`: get each compute kernel's Temen IR by transpiling its WAT (the same bytes Wasmtime
    // runs) instead of using the hand-written IR — the apples-to-apples comparison.
    let from_wasm = args.iter().any(|a| a == "--from-wasm");
    // `--optimize`: run the temen-opt AOT optimizer over each kernel's Temen IR before the Temen lanes
    // (jit + interp), so the Wasmtime-relative ratios reflect the optimizer. Pairs with `--from-wasm`
    // for the cleanest apples-to-apples: the same wasm bytes → transpiled IR → temen-opt → JIT vs Wasmtime.
    let optimize = args.iter().any(|a| a == "--optimize");
    // `--fast-cap`: route HostCall kernels through the §9/D45 devirtualized fast path (vs the generic
    // thunk) so the two can be compared head-to-head.
    let save = flag_value(&args, "--save-baseline");
    let check = flag_value(&args, "--check");
    let require_cpu = args.iter().any(|a| a == "--require-cpu");
    let tol = flag_value(&args, "--tol")
        .and_then(|s| s.parse().ok())
        .unwrap_or(0.25);
    // `--check`/`--save-baseline` take best-of-5 to stabilise the comparison; the live views
    // (table/csv) use a single fast pass. `--reps N` overrides.
    let reps = flag_value(&args, "--reps")
        .and_then(|s| s.parse().ok())
        .unwrap_or(if save.is_some() || check.is_some() {
            5
        } else {
            1
        });

    let engine = make_engine();

    // `--threads`: the concurrency comparison (Temen native thread.spawn vs Wasmtime+wasi-threads on the
    // same bytes) instead of the per-kernel compute table.
    if args.iter().any(|a| a == "--threads") {
        threads::run(&engine, if reps > 1 { reps as usize } else { 5 });
        return;
    }

    let only = flag_value(&args, "--only");
    let results: Vec<(Resolved, Raw)> = resolve_kernels(from_wasm)
        .into_iter()
        .filter(|k| {
            only.as_ref()
                .is_none_or(|o| o.split(',').any(|n| n == k.name))
        })
        .map(|k| {
            let raw = measure(&engine, &k, reps, optimize);
            (k, raw)
        })
        .collect();

    if let Some(path) = save {
        save_baseline(&path, &results);
    } else if let Some(path) = check {
        if !check_baseline(&path, &results, tol, require_cpu) {
            std::process::exit(1);
        }
    } else if csv {
        print_csv(&results);
    } else {
        print_table(&results);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// #728: a baseline keeps a section per CPU model. Saving one CPU's rows replaces its section
    /// in place, or adds one at the end, and leaves the other CPUs' alone; the text round-trips.
    #[test]
    fn a_baseline_section_is_saved_one_cpu_at_a_time() {
        let row = |r: &str| vec![r.to_string()];
        let mut sections: Sections = vec![
            ("CPU A".into(), row("alu,1,1,1.3,45,5")),
            ("CPU B".into(), row("alu,2,NA,1.5,NA,NA")),
        ];
        put_section(&mut sections, "CPU A", row("alu,1.1,1,1.3,46,5"));
        put_section(&mut sections, "CPU C", row("alu,0.9,0.9,1.2,40,4"));
        let cpus: Vec<&str> = sections.iter().map(|(c, _)| c.as_str()).collect();
        assert_eq!(cpus, ["CPU A", "CPU B", "CPU C"]);
        assert_eq!(sections[0].1, row("alu,1.1,1,1.3,46,5"));
        assert_eq!(parse_sections("test", &baseline_text(&sections)), sections);
        let b = &parse_rows(&sections[1].1)["alu"];
        assert!((b.compute32 - 2.0).abs() < 1e-12);
        assert!(b.compute64.is_none() && b.interp_vs_jit.is_none() && b.jit_vs_native.is_none());
    }

    /// #728: a row must sit under the `cpu:` line of the machine it was taken on.
    #[test]
    #[should_panic(expected = "before any `cpu:` line")]
    fn a_baseline_row_outside_a_cpu_section_is_refused() {
        parse_sections("test", "# header\nalu,1.0,1.0,1.0,1.0,1.0\n");
    }

    /// The committed baseline parses: every row sits in a CPU's section and has its six fields.
    #[test]
    fn the_committed_baseline_parses() {
        let sections = parse_sections("baseline.txt", include_str!("../baseline.txt"));
        assert!(
            sections
                .iter()
                .any(|(c, _)| c == "AMD EPYC 7763 64-Core Processor"),
            "baseline.txt should carry the nightly runner's AMD EPYC 7763 section (#728)"
        );
        for (_, rows) in sections {
            parse_rows(&rows);
        }
    }

    /// #728: `--check` returns `true` (report-only with warning) when the host CPU is absent from
    /// the baseline unless `--require-cpu` is set, in which case it fails closed.
    #[test]
    fn missing_cpu_respects_require_cpu_flag() {
        let p = std::env::temp_dir().join(format!(
            "temen_bench_missing_cpu_{}.txt",
            std::process::id()
        ));
        std::fs::write(&p, "cpu: Imaginary CPU 9999\nalu,1.0,1.0,1.0,1.0,1.0\n").unwrap();
        let path = p.to_str().unwrap();
        assert!(check_baseline(path, &[], 0.25, false));
        assert!(!check_baseline(path, &[], 0.25, true));
        let _ = std::fs::remove_file(&p);
    }

    /// #1134 regression guard: every resolvable kernel must **run on every tier without trapping**.
    /// `measure` asserts the Temen JIT, the reference interpreter, the wasm oracle(s), and the native
    /// twin all agree on the result *before* timing — and panics on any trap (`temen_call` /
    /// `temen_host_call`) — so a single-rep pass over every kernel proves none faults or diverges. This
    /// catches the class #1134 hid: a kernel whose memory base lands in the unconditional NULL guard
    /// `[0, 16384)` (#1094), which traps `MemoryFault` on every guard-enforcing tier. It runs the IR
    /// as written and, as `--from-wasm` does, transpiled from each kernel's WAT twin, whose accesses
    /// the guard once caught too (#2710). Fast (reps=1) and runnable via `cargo test` in `bench/`,
    /// unlike the schedule-only `--check` run.
    #[test]
    fn every_kernel_runs_on_every_tier() {
        let engine = make_engine();
        for from_wasm in [false, true] {
            let kernels = resolve_kernels(from_wasm);
            assert!(
                !kernels.is_empty(),
                "at least the hand-written kernels resolve"
            );
            for k in &kernels {
                // Panics (fails the test) on any trap or cross-tier result disagreement.
                let _ = measure(&engine, k, 1, false);
            }
        }
    }
}
