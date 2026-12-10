//! Concurrency correctness tests and microbenchmark probes for lock-free capability resolution
//! (`#2954`).
//!
//! Run the microbenchmark probe in release mode:
//! `cargo test -p temen-runtime --release --test cap_dispatch_perf -- --ignored --nocapture`

use std::sync::atomic::{AtomicI64, Ordering};
use std::sync::Arc;
use std::time::Instant;

use temen_encode::encode_module;
use temen_ir::{cap_id, handles, Data, FuncType, Module, ValType};
use temen_kernel::{CapOutcome, ContextExit, ContextId, DomainId, GuestMem, Limits, Trap};
use temen_runtime::{
    compile_bytecode, compile_cranelift, exit_values, run, CapHandler, CapResult, GrantKind,
    InitialGrant, JitGrantConfig, RunConfig, RunMode, StdPowerbox, STD_HANDLE_CLOCK,
};

fn parse(src: &str) -> Module {
    let m = temen_text::parse_module(src).expect("parse IR");
    temen_verify::verify_module(&m).expect("verify IR");
    m
}

fn push_bytes(m: &mut Module, offset: u32, bytes: &[u8]) {
    m.data.push(Data {
        offset: u64::from(offset),
        bytes: bytes.to_vec(),
        readonly: false,
    });
}

/// Zero-alloc scalar increment handler (`x -> x + delta`) via `CapResult::ready1`.
struct DeltaCapInline {
    delta: i64,
}

impl CapHandler for DeltaCapInline {
    fn call(
        &self,
        _domain: DomainId,
        _ctx: ContextId,
        _handle: i32,
        _type_id: u32,
        _op: u32,
        args: &[i64],
        _mem: Option<&dyn GuestMem>,
    ) -> CapOutcome {
        CapOutcome::Ready(vec![args
            .first()
            .copied()
            .unwrap_or(0)
            .wrapping_add(self.delta)])
    }

    fn call_ex(
        &self,
        _domain: DomainId,
        _ctx: ContextId,
        _handle: i32,
        _type_id: u32,
        _op: u32,
        args: &[i64],
        _mem: Option<&dyn GuestMem>,
    ) -> CapResult {
        CapResult::ready1(args.first().copied().unwrap_or(0).wrapping_add(self.delta))
    }

    #[inline]
    fn supports_call_fast(&self) -> bool {
        true
    }

    #[inline]
    fn call_fast(&self, _handle: i32, _type_id: u32, _op: u32, a0: i64, _a1: i64) -> Option<i64> {
        Some(a0.wrapping_add(self.delta))
    }
}

/// Handler that routes by `inner_handle` (`0 -> +1`, `1 -> +100`, `STREAM close -> 0`).
struct MultiHandleCap {
    closes: AtomicI64,
}

impl CapHandler for MultiHandleCap {
    fn call(
        &self,
        _domain: DomainId,
        _ctx: ContextId,
        handle: i32,
        type_id: u32,
        op: u32,
        args: &[i64],
        _mem: Option<&dyn GuestMem>,
    ) -> CapOutcome {
        if type_id == cap_id::STREAM && op == 2 {
            self.closes.fetch_add(1, Ordering::Relaxed);
            return CapOutcome::Ready(vec![0]);
        }
        let x = args.first().copied().unwrap_or(0);
        let delta = if handle == 0 { 1 } else { 100 };
        CapOutcome::Ready(vec![x.wrapping_add(delta)])
    }

    fn call_ex(
        &self,
        _domain: DomainId,
        _ctx: ContextId,
        handle: i32,
        type_id: u32,
        op: u32,
        args: &[i64],
        _mem: Option<&dyn GuestMem>,
    ) -> CapResult {
        if type_id == cap_id::STREAM && op == 2 {
            self.closes.fetch_add(1, Ordering::Relaxed);
            return CapResult::ready1(0);
        }
        let x = args.first().copied().unwrap_or(0);
        let delta = if handle == 0 { 1 } else { 100 };
        CapResult::ready1(x.wrapping_add(delta))
    }
}

/// Sequential `Runtime` instances reuse `DomainId(0)` on the same OS thread — the fast cache
/// must key on monotonic `powerbox_id`, never `DomainId`, so domain B never observes domain A's
/// cached handle mapping (`#2954`).
#[test]
fn sequential_domains_reusing_domain_id_zero_never_collide() {
    let m = parse(
        r#"
func (i32, i64) -> (i64) {
block 0 (h: i32, x: i64) {
  r = call.cap 268435456 0 (i64) -> (i64) h (x)
  return r
}
}
"#,
    );
    let h = handles::pack(0, 1);

    for use_cranelift in [false, true] {
        // Domain A grants inner_handle 0 (+1); Domain B grants inner_handle 1 (+100) at the exact
        // same handle `pack(0, 1)` and same `DomainId(0)` on the same OS thread.
        for (inner, expected) in [(0i32, 11i64), (1i32, 110i64), (0i32, 11i64), (1i32, 110i64)] {
            let eng = if use_cranelift {
                compile_cranelift(&m).expect("cranelift")
            } else {
                compile_bytecode(&m).expect("bytecode")
            };
            let cfg = RunConfig {
                caps: Arc::new(MultiHandleCap {
                    closes: AtomicI64::new(0),
                }),
                initial_grants: vec![InitialGrant {
                    name: "svc".into(),
                    kind: GrantKind::Host {
                        type_id: cap_id::GUEST_IMPL_BASE,
                        inner_handle: inner,
                    },
                }],
                ..RunConfig::default()
            };
            let out = run(eng, 0, &[h as i64, 10], cfg);
            assert_eq!(
                exit_values(&out.exit),
                Some(&[expected][..]),
                "cranelift={use_cranelift} inner={inner} exit={:?}",
                out.exit
            );
        }
    }
}

/// Closing a `Stream` capability retires its slot and bumps the powerbox epoch: the very next
/// call (same thread OR synchronized sibling thread) must observe `-EBADF`, never a stale cache hit.
#[test]
fn stream_close_invalidates_fast_cache_same_and_cross_thread() {
    // Guest calls Stream.read(h) -> 1 (warms cache), closes Stream(h) -> 0, then calls
    // Stream.read(h) again -> must return -EBADF (-9). Also spawns a sibling thread that warms its
    // own TLS cache before a futex barrier, waits for main to close `h`, then calls Stream.read(h)
    // and returns the result (must also be -EBADF!).
    let m = parse(
        r#"
memory 16
func (i32) -> (i64) {
block 0 (h: i32) {
  ; Warm main thread's cache
  v0 = i64.const 0
  r1 = call.cap 0 0 (i64) -> (i64) h (v0)

  ; Spawn worker thread: arg0 = h, arg1 = 0
  h64 = i64.extend_i32_s h
  th = thread.spawn 1 h64 v0

  ; Wait until worker sets memory[16384] = 1 (worker warmed its TLS cache)
  br 1 (h, r1, th)
}
block 1 (h: i32, r1: i64, th: i32) {
  p_ready = i64.const 16384
  flag = i32.atomic.load p_ready
  c0 = i32.const 0
  is_zero = i32.eq flag c0
  br_if is_zero 2 (h, r1, th) 3 (h, r1, th)
}
block 2 (h: i32, r1: i64, th: i32) {
  p_ready = i64.const 16384
  c0 = i32.const 0
  c_no_dl = i64.const -1
  _w = i32.atomic.wait p_ready c0 c_no_dl
  br 1 (h, r1, th)
}
block 3 (h: i32, r1: i64, th: i32) {
  ; Close Stream handle `h` (op 2) -> retires slot & bumps epoch!
  rc = call.cap 0 2 () -> (i64) h ()
  ; Same-thread post-close call -> must be -EBADF (-9)
  v0 = i64.const 0
  r_main_after = call.cap 0 0 (i64) -> (i64) h (v0)
  ; Signal worker (memory[16388] = 1) and wake it
  p_go = i64.const 16388
  c1 = i32.const 1
  i32.atomic.store p_go c1
  _n = atomic.notify p_go c1
  ; Join worker -> worker returns its post-close call result (must also be -EBADF!)
  _st, r_worker_after = thread.join th
  ; Pack: (r1 == 1) + (rc == 0) + (r_main_after == -9) + (r_worker_after == -9) -> 4
  c_one = i64.const 1
  c_zero = i64.const 0
  c_ebadf = i64.const -9
  ok1 = i64.eq r1 c_one
  ok2 = i64.eq rc c_zero
  ok3 = i64.eq r_main_after c_ebadf
  ok4 = i64.eq r_worker_after c_ebadf
  a1 = i64.extend_i32_u ok1
  a2 = i64.extend_i32_u ok2
  a3 = i64.extend_i32_u ok3
  a4 = i64.extend_i32_u ok4
  s1 = i64.add a1 a2
  s2 = i64.add s1 a3
  s3 = i64.add s2 a4
  return s3
}
}

; Worker: warms TLS cache on `h`, signals ready, waits for `go`, calls `h` again.
func (i64, i64) -> (i64) {
block 0 (h64: i64, _unused: i64) {
  h = i32.wrap_i64 h64
  v0 = i64.const 0
  _warm = call.cap 0 0 (i64) -> (i64) h (v0)
  p_ready = i64.const 16384
  c1 = i32.const 1
  i32.atomic.store p_ready c1
  _n = atomic.notify p_ready c1
  br 1 (h)
}
block 1 (h: i32) {
  p_go = i64.const 16388
  flag = i32.atomic.load p_go
  c0 = i32.const 0
  is_zero = i32.eq flag c0
  br_if is_zero 2 (h) 3 (h)
}
block 2 (h: i32) {
  p_go = i64.const 16388
  c0 = i32.const 0
  c_no_dl = i64.const -1
  _w = i32.atomic.wait p_go c0 c_no_dl
  br 1 (h)
}
block 3 (h: i32) {
  v0 = i64.const 0
  r_after = call.cap 0 0 (i64) -> (i64) h (v0)
  return r_after
}
}
"#,
    );
    let h = handles::pack(0, 1);

    for (mode, use_cranelift) in [
        (RunMode::Cooperative, false),
        (RunMode::Parallel, false),
        (RunMode::Parallel, true),
    ] {
        let eng = if use_cranelift {
            compile_cranelift(&m).expect("cranelift")
        } else {
            compile_bytecode(&m).expect("bytecode")
        };
        let closes = Arc::new(MultiHandleCap {
            closes: AtomicI64::new(0),
        });
        let cfg = RunConfig {
            mode,
            caps: closes.clone(),
            initial_grants: vec![InitialGrant {
                name: "st".into(),
                kind: GrantKind::Host {
                    type_id: cap_id::STREAM,
                    inner_handle: 0,
                },
            }],
            limits: Limits {
                tasks: 8,
                lanes: 4,
                ..Limits::default()
            },
            ..RunConfig::default()
        };
        let out = run(eng, 0, &[h as i64], cfg);
        assert_eq!(
            exit_values(&out.exit),
            Some(&[4i64][..]),
            "mode={mode:?} cranelift={use_cranelift} exit={:?}",
            out.exit
        );
        assert_eq!(closes.closes.load(Ordering::Relaxed), 1);
    }
}

/// Rebinding an import via `import.attach` bumps the epoch and immediately routes subsequent
/// `call.import` invocations to the newly attached capability (never the old cached binding).
#[test]
fn import_attach_rebind_invalidates_import_fast_cache() {
    let mut m = parse(
        r#"
memory 16
type 0 func (i64) -> (i64)
type 1 interface { step: 0 }
import 0 interface "svc" 1 rebindable

func () -> (i64) {
block 0 () {
  ; Call initial binding (inner_handle 0 -> +1): 10 -> 11 (warms import cache!)
  v10 = i64.const 10
  r1 = call.import 0.step (v10)

  ; Resolve grant "alt" (inner_handle 1 -> +100) and attach it to import 0!
  vh0 = i32.const 0
  vp = i64.const 16384
  vl = i64.const 3
  halt = call.cap 4294967295 2 (i64, i64) -> (i32) vh0 (vp, vl)
  _att = import.attach 0 halt

  ; Call import 0 again: must hit new binding (+100): 10 -> 110!
  r2 = call.import 0.step (v10)
  sum = i64.add r1 r2
  return sum
}
}
"#,
    );
    push_bytes(&mut m, 16384, b"alt");

    for use_cranelift in [false, true] {
        let eng = if use_cranelift {
            compile_cranelift(&m).expect("cranelift")
        } else {
            compile_bytecode(&m).expect("bytecode")
        };
        let vtable = Arc::new((
            vec!["step".to_string()],
            vec![FuncType {
                params: vec![ValType::I64],
                results: vec![ValType::I64],
            }],
        ));
        let cfg = RunConfig {
            caps: Arc::new(MultiHandleCap {
                closes: AtomicI64::new(0),
            }),
            initial_grants: vec![
                InitialGrant {
                    name: "svc".into(),
                    kind: GrantKind::HostVtable {
                        type_id: cap_id::GUEST_IMPL_BASE,
                        inner_handle: 0,
                        vtable: Arc::clone(&vtable),
                    },
                },
                InitialGrant {
                    name: "alt".into(),
                    kind: GrantKind::HostVtable {
                        type_id: cap_id::GUEST_IMPL_BASE,
                        inner_handle: 1,
                        vtable,
                    },
                },
            ],
            ..RunConfig::default()
        };
        let out = run(eng, 0, &[], cfg);
        assert_eq!(
            exit_values(&out.exit),
            Some(&[121i64][..]),
            "cranelift={use_cranelift} exit={:?}",
            out.exit
        );
    }
}

/// `Jit.release` bumps the powerbox epoch and invalidates any cached `Jit.invoke` code handle
/// so the very next `Jit.invoke` traps `CapFault` instead of calling the released unit.
#[test]
fn jit_release_invalidates_jit_code_fast_cache() {
    let unit = parse(
        r#"
memory 17
func (i64) -> (i64) {
block 0 (x: i64) {
  c1 = i64.const 1
  r = i64.add x c1
  return r
}
}
"#,
    );
    let unit_bytes = encode_module(&unit);
    let u_off = 16384u32;
    let u_len = unit_bytes.len();

    let mut m = parse(&format!(
        r#"
memory 17
import 0 "vm_jit_compile" (i64, i64) -> (i64)
import 1 "vm_jit_release" (i64) -> (i64)

func (i32) -> (i64) {{
block 0 (jit_h: i32) {{
  p = i64.const {u_off}
  l = i64.const {u_len}
  c = call.import 0 (p, l)
  ; Invoke twice to warm both jit_h and code_h fast caches
  v10 = i64.const 10
  r1 = call.cap 9 1 (i64, i64) -> (i64) jit_h (c, v10)
  r2 = call.cap 9 1 (i64, i64) -> (i64) jit_h (c, r1)
  ; Release code handle `c`
  _rel = call.import 1 (c)
  ; Invoke again -> must trap CapFault!
  r3 = call.cap 9 1 (i64, i64) -> (i64) jit_h (c, r2)
  return r3
}}
}}
"#
    ));
    push_bytes(&mut m, u_off, &unit_bytes);
    let jit_h = handles::pack(0, 1);

    for use_cranelift in [false, true] {
        let eng = if use_cranelift {
            compile_cranelift(&m).expect("cranelift")
        } else {
            compile_bytecode(&m).expect("bytecode")
        };
        let cfg = RunConfig {
            initial_grants: vec![InitialGrant {
                name: "jit".into(),
                kind: GrantKind::Jit(JitGrantConfig::new(4)),
            }],
            ..RunConfig::default()
        };
        let out = run(eng, 0, &[jit_h as i64], cfg);
        assert_eq!(
            out.exit,
            ContextExit::Trapped(Trap::CapFault),
            "cranelift={use_cranelift} exit={:?}",
            out.exit
        );
    }
}

/// Microbenchmark probe for Track A / `#2954`: single-thread & 2-thread contended `hostproc`,
/// `call.import`, `Clock.now`, and `Jit.invoke` throughput.
#[test]
#[ignore]
fn bench_cap_dispatch_probe() {
    let iters: i64 = 200_000;

    // A. Host proc `call.cap` (1 thread & 2 threads)
    let m_host = parse(
        r#"
memory 16
func (i32, i64, i64) -> (i64) {
block 0 (h: i32, n: i64, nthreads: i64) {
  c2 = i64.const 2
  two = i64.eq nthreads c2
  br_if two 1 (h, n) 2 (h, n)
}
block 1 (h: i32, n: i64) {
  h64 = i64.extend_i32_s h
  th = thread.spawn 1 h64 n
  r0 = call 1 (h64, n)
  _st, r1 = thread.join th
  s = i64.add r0 r1
  return s
}
block 2 (h: i32, n: i64) {
  h64 = i64.extend_i32_s h
  r0 = call 1 (h64, n)
  return r0
}
}

func (i64, i64) -> (i64) {
block 0 (h64: i64, n: i64) {
  h = i32.wrap_i64 h64
  z = i64.const 0
  br 1 (h, z, z, n)
}
block 1 (h: i32, i: i64, acc: i64, n: i64) {
  done = i64.ge_s i n
  br_if done 2 (acc) 3 (h, i, acc, n)
}
block 2 (acc: i64) {
  return acc
}
block 3 (h: i32, i: i64, acc: i64, n: i64) {
  acc2 = call.cap 268435456 0 (i64) -> (i64) h (acc)
  one = i64.const 1
  i2 = i64.add i one
  br 1 (h, i2, acc2, n)
}
}
"#,
    );
    let h = handles::pack(0, 1);

    for (label, nthreads) in [("hostproc_1t_inline", 1i64), ("hostproc_2t_inline", 2i64)] {
        let eng = compile_cranelift(&m_host).expect("cranelift");
        let cfg = RunConfig {
            mode: RunMode::Parallel,
            caps: Arc::new(DeltaCapInline { delta: 1 }),
            initial_grants: vec![InitialGrant {
                name: "inc".into(),
                kind: GrantKind::Host {
                    type_id: cap_id::GUEST_IMPL_BASE,
                    inner_handle: 0,
                },
            }],
            limits: Limits {
                tasks: 8,
                lanes: 4,
                fuel: u64::MAX / 4,
                ..Limits::default()
            },
            ..RunConfig::default()
        };
        let t0 = Instant::now();
        let out = run(eng, 0, &[h as i64, iters, nthreads], cfg);
        let dt = t0.elapsed();
        assert_eq!(exit_values(&out.exit), Some(&[iters * nthreads][..]));
        let total_calls = (iters * nthreads) as f64;
        let ns_per_call_wall = dt.as_nanos() as f64 / total_calls;
        let ns_per_thread_call = dt.as_nanos() as f64 / iters as f64;
        println!(
            "{label:<22} total={:.2}ms  wall_ns/call={:.2}  per_thread_ns/call={:.2}",
            dt.as_secs_f64() * 1e3,
            ns_per_call_wall,
            ns_per_thread_call
        );
    }

    // B. Bound `call.import` (1 thread & 2 threads)
    let m_imp = parse(
        r#"
memory 16
type 0 func (i64) -> (i64)
type 1 interface { inc: 0 }
import 0 interface "inc" 1

func (i64, i64) -> (i64) {
block 0 (n: i64, nthreads: i64) {
  c2 = i64.const 2
  two = i64.eq nthreads c2
  br_if two 1 (n) 2 (n)
}
block 1 (n: i64) {
  z = i64.const 0
  th = thread.spawn 1 n z
  r0 = call 1 (n, z)
  _st, r1 = thread.join th
  s = i64.add r0 r1
  return s
}
block 2 (n: i64) {
  z = i64.const 0
  r0 = call 1 (n, z)
  return r0
}
}

func (i64, i64) -> (i64) {
block 0 (n: i64, _u: i64) {
  z = i64.const 0
  br 1 (z, z, n)
}
block 1 (i: i64, acc: i64, n: i64) {
  done = i64.ge_s i n
  br_if done 2 (acc) 3 (i, acc, n)
}
block 2 (acc: i64) {
  return acc
}
block 3 (i: i64, acc: i64, n: i64) {
  acc2 = call.import 0.inc (acc)
  one = i64.const 1
  i2 = i64.add i one
  br 1 (i2, acc2, n)
}
}
"#,
    );
    for (label, nthreads) in [("import_1t_inline", 1i64), ("import_2t_inline", 2i64)] {
        let eng = compile_cranelift(&m_imp).expect("cranelift");
        let cfg = RunConfig {
            mode: RunMode::Parallel,
            caps: Arc::new(DeltaCapInline { delta: 1 }),
            initial_grants: vec![InitialGrant {
                name: "inc".into(),
                kind: GrantKind::Host {
                    type_id: cap_id::GUEST_IMPL_BASE,
                    inner_handle: 0,
                },
            }],
            limits: Limits {
                tasks: 8,
                lanes: 4,
                fuel: u64::MAX / 4,
                ..Limits::default()
            },
            ..RunConfig::default()
        };
        let t0 = Instant::now();
        let out = run(eng, 0, &[iters, nthreads], cfg);
        let dt = t0.elapsed();
        assert_eq!(exit_values(&out.exit), Some(&[iters * nthreads][..]));
        println!(
            "{label:<22} total={:.2}ms  wall_ns/call={:.2}  per_thread_ns/call={:.2}",
            dt.as_secs_f64() * 1e3,
            dt.as_nanos() as f64 / (iters * nthreads) as f64,
            dt.as_nanos() as f64 / iters as f64
        );
    }

    // C. `StdPowerbox` `Clock.now` (1 thread & 2 threads)
    let m_clk = parse(
        r#"
memory 16
func (i32, i64, i64) -> (i64) {
block 0 (h: i32, n: i64, nthreads: i64) {
  c2 = i64.const 2
  two = i64.eq nthreads c2
  br_if two 1 (h, n) 2 (h, n)
}
block 1 (h: i32, n: i64) {
  h64 = i64.extend_i32_s h
  th = thread.spawn 1 h64 n
  r0 = call 1 (h64, n)
  _st, r1 = thread.join th
  s = i64.add r0 r1
  return s
}
block 2 (h: i32, n: i64) {
  h64 = i64.extend_i32_s h
  r0 = call 1 (h64, n)
  return r0
}
}

func (i64, i64) -> (i64) {
block 0 (h64: i64, n: i64) {
  h = i32.wrap_i64 h64
  z = i64.const 0
  br 1 (h, z, z, n)
}
block 1 (h: i32, i: i64, acc: i64, n: i64) {
  done = i64.ge_s i n
  br_if done 2 (acc) 3 (h, i, acc, n)
}
block 2 (acc: i64) {
  return acc
}
block 3 (h: i32, i: i64, acc: i64, n: i64) {
  t = call.cap 2 0 () -> (i64) h ()
  acc2 = i64.xor acc t
  one = i64.const 1
  i2 = i64.add i one
  br 1 (h, i2, acc2, n)
}
}
"#,
    );
    for (label, nthreads) in [("clock_1t", 1i64), ("clock_2t", 2i64)] {
        let eng = compile_cranelift(&m_clk).expect("cranelift");
        let std_pb = StdPowerbox::new(Vec::new());
        let cfg = RunConfig {
            mode: RunMode::Parallel,
            caps: std_pb,
            initial_grants: vec![InitialGrant {
                name: "clock".into(),
                kind: GrantKind::Host {
                    type_id: cap_id::CLOCK,
                    inner_handle: STD_HANDLE_CLOCK,
                },
            }],
            limits: Limits {
                tasks: 8,
                lanes: 4,
                fuel: u64::MAX / 4,
                ..Limits::default()
            },
            ..RunConfig::default()
        };
        let clk_h = handles::pack(0, 1);
        let t0 = Instant::now();
        let out = run(eng, 0, &[clk_h as i64, iters, nthreads], cfg);
        let dt = t0.elapsed();
        assert!(exit_values(&out.exit).is_some(), "{:?}", out.exit);
        println!(
            "{label:<22} total={:.2}ms  wall_ns/call={:.2}  per_thread_ns/call={:.2}",
            dt.as_secs_f64() * 1e3,
            dt.as_nanos() as f64 / (iters * nthreads) as f64,
            dt.as_nanos() as f64 / iters as f64
        );
    }

    // D. `Jit.invoke` (1 thread & 2 threads)
    let unit = parse(
        r#"
memory 17
func (i64) -> (i64) {
block 0 (x: i64) {
  c1 = i64.const 1
  r = i64.add x c1
  return r
}
}
"#,
    );
    let unit_bytes = encode_module(&unit);
    let u_off = 16384u32;
    let u_len = unit_bytes.len();
    let mut m_jit = parse(&format!(
        r#"
memory 17
import 0 "vm_jit_compile" (i64, i64) -> (i64)

func (i32, i64, i64) -> (i64) {{
block 0 (jit_h: i32, n: i64, nthreads: i64) {{
  p = i64.const {u_off}
  l = i64.const {u_len}
  c = call.import 0 (p, l)
  ; Pack (jit_h << 32) | (c & 0xFFFF_FFFF) into one i64 for worker arg0
  j64 = i64.extend_i32_u jit_h
  s32 = i64.const 32
  jsh = i64.shl j64 s32
  mask = i64.const 4294967295
  clo = i64.and c mask
  packed = i64.or jsh clo
  c2 = i64.const 2
  two = i64.eq nthreads c2
  br_if two 1 (packed, n) 2 (packed, n)
}}
block 1 (packed: i64, n: i64) {{
  th = thread.spawn 1 packed n
  r0 = call 1 (packed, n)
  _st, r1 = thread.join th
  s = i64.add r0 r1
  return s
}}
block 2 (packed: i64, n: i64) {{
  r0 = call 1 (packed, n)
  return r0
}}
}}

func (i64, i64) -> (i64) {{
block 0 (packed: i64, n: i64) {{
  s32 = i64.const 32
  j64 = i64.shr_u packed s32
  jit_h = i32.wrap_i64 j64
  mask = i64.const 4294967295
  c = i64.and packed mask
  z = i64.const 0
  br 1 (jit_h, c, z, z, n)
}}
block 1 (jit_h: i32, c: i64, i: i64, acc: i64, n: i64) {{
  done = i64.ge_s i n
  br_if done 2 (acc) 3 (jit_h, c, i, acc, n)
}}
block 2 (acc: i64) {{
  return acc
}}
block 3 (jit_h: i32, c: i64, i: i64, acc: i64, n: i64) {{
  acc2 = call.cap 9 1 (i64, i64) -> (i64) jit_h (c, acc)
  one = i64.const 1
  i2 = i64.add i one
  br 1 (jit_h, c, i2, acc2, n)
}}
}}
"#
    ));
    push_bytes(&mut m_jit, u_off, &unit_bytes);
    let jit_h = handles::pack(0, 1);

    for (label, nthreads) in [("jit_invoke_1t", 1i64), ("jit_invoke_2t", 2i64)] {
        let eng = compile_cranelift(&m_jit).expect("cranelift");
        let cfg = RunConfig {
            mode: RunMode::Parallel,
            initial_grants: vec![InitialGrant {
                name: "jit".into(),
                kind: GrantKind::Jit(JitGrantConfig::new(4)),
            }],
            limits: Limits {
                tasks: 8,
                lanes: 4,
                fuel: u64::MAX / 4,
                ..Limits::default()
            },
            ..RunConfig::default()
        };
        let t0 = Instant::now();
        let out = run(eng, 0, &[jit_h as i64, iters, nthreads], cfg);
        let dt = t0.elapsed();
        assert_eq!(exit_values(&out.exit), Some(&[iters * nthreads][..]));
        println!(
            "{label:<22} total={:.2}ms  wall_ns/call={:.2}  per_thread_ns/call={:.2}",
            dt.as_secs_f64() * 1e3,
            dt.as_nanos() as f64 / (iters * nthreads) as f64,
            dt.as_nanos() as f64 / iters as f64
        );
    }
}

/// Regression test (`#3286`): once the MRU/fast cache is warm, a host handler returning
/// `CloseHandleAndReturn` or `Trap(Exit(..))` via `call_ex` must execute **exactly once** (never
/// re-invoked through `Fallback`), and retiring the handle must invalidate the MRU immediately.
/// Also exercises `StdPowerbox::call_fast` for `Clock.now`.
#[test]
fn cap_call_fast_trap_close_and_clock_fast_path() {
    struct OnceCap {
        calls: AtomicI64,
    }
    impl CapHandler for OnceCap {
        fn call(
            &self,
            _domain: DomainId,
            _ctx: ContextId,
            _handle: i32,
            _type_id: u32,
            _op: u32,
            _args: &[i64],
            _mem: Option<&dyn GuestMem>,
        ) -> CapOutcome {
            CapOutcome::Trap(Trap::CapFault)
        }
        fn call_ex(
            &self,
            _domain: DomainId,
            _ctx: ContextId,
            _handle: i32,
            _type_id: u32,
            op: u32,
            args: &[i64],
            _mem: Option<&dyn GuestMem>,
        ) -> CapResult {
            self.calls.fetch_add(1, Ordering::Relaxed);
            match op {
                0 => CapResult::ready1(args[0] + 1),
                1 => CapResult::CloseHandleAndReturn {
                    handle: args[0] as i32,
                    result: 77,
                },
                2 => CapResult::Kernel(CapOutcome::Trap(Trap::Exit(42))),
                _ => CapResult::Kernel(CapOutcome::Trap(Trap::CapFault)),
            }
        }
    }

    let m = parse(
        r#"
func (i32, i32) -> (i64, i64) {
block 0 (h: i32, mode: i32) {
  a = i64.const 10
  ; Warm MRU cache on op 0
  w1 = call.cap 268435456 0 (i64) -> (i64) h (a)
  w2 = call.cap 268435456 0 (i64) -> (i64) h (w1)
  z = i32.const 0
  m0 = i32.eq mode z
  br_if m0 1(h, w2) 2(h)
}
block 1 (h: i32, w2: i64) {
  ; CloseHandleAndReturn on warm handle, then re-calling the retired handle must miss MRU and
  ; return EBADF without invoking the host handler again.
  h64 = i64.extend_i32_u h
  r = call.cap 268435456 1 (i64) -> (i64) h (h64)
  bad = call.cap 268435456 0 (i64) -> (i64) h (r)
  s = i64.add w2 r
  return s, bad
}
block 2 (h: i32) {
  ; Trap(Exit(42)) on warm handle must execute call_ex once and trap Exit(42).
  r = call.cap 268435456 2 () -> (i64) h ()
  return r, r
}
}
"#,
    );
    let h = handles::pack(0, 1);

    // Mode 0: CloseHandleAndReturn runs once (calls = 2 warm + 1 close = 3) and retired handle
    // misses the MRU cache and returns EBADF without invoking `OnceCap::call_ex` again.
    let cap0 = Arc::new(OnceCap {
        calls: AtomicI64::new(0),
    });
    let cfg0 = RunConfig {
        caps: Arc::clone(&cap0) as Arc<dyn CapHandler>,
        initial_grants: vec![InitialGrant {
            name: "svc".into(),
            kind: GrantKind::Host {
                type_id: cap_id::GUEST_IMPL_BASE,
                inner_handle: 0,
            },
        }],
        ..RunConfig::default()
    };
    let out0 = run(compile_cranelift(&m).expect("jit"), 0, &[h as i64, 0], cfg0);
    assert_eq!(
        out0.exit,
        ContextExit::Returned(vec![89, temen_ir::errno::EBADF])
    );
    assert_eq!(cap0.calls.load(Ordering::Relaxed), 3);

    // Mode 1: Trap(Exit(42)) on warm MRU executes call_ex once (calls = 2 warm + 1 exit = 3).
    let cap1 = Arc::new(OnceCap {
        calls: AtomicI64::new(0),
    });
    let cfg1 = RunConfig {
        caps: Arc::clone(&cap1) as Arc<dyn CapHandler>,
        initial_grants: vec![InitialGrant {
            name: "svc".into(),
            kind: GrantKind::Host {
                type_id: cap_id::GUEST_IMPL_BASE,
                inner_handle: 0,
            },
        }],
        ..RunConfig::default()
    };
    let out1 = run(compile_cranelift(&m).expect("jit"), 0, &[h as i64, 1], cfg1);
    assert_eq!(out1.exit, ContextExit::Trapped(Trap::Exit(42)));
    assert_eq!(cap1.calls.load(Ordering::Relaxed), 3);

    // StdPowerbox Clock.now via `call_fast` returns monotonic non-negative ns across calls.
    let m_clk = parse(
        r#"
func (i32) -> (i64) {
block 0 (ch: i32) {
  t0 = call.cap 2 0 () -> (i64) ch ()
  t1 = call.cap 2 0 () -> (i64) ch ()
  d = i64.sub t1 t0
  return d
}
}
"#,
    );
    let pb = StdPowerbox::new(Vec::new());
    let cfg_clk = RunConfig {
        caps: pb,
        initial_grants: vec![InitialGrant {
            name: "clock".into(),
            kind: GrantKind::Host {
                type_id: cap_id::CLOCK,
                inner_handle: STD_HANDLE_CLOCK,
            },
        }],
        ..RunConfig::default()
    };
    let ch = handles::pack(0, 1);
    let out_clk = run(
        compile_cranelift(&m_clk).expect("jit"),
        0,
        &[ch as i64],
        cfg_clk,
    );
    let d = exit_values(&out_clk.exit).expect("clock returned")[0];
    assert!(d >= 0, "monotonic clock went backwards: {d}");
}
