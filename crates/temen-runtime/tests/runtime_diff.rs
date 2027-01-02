//! End-to-end and differential tests for `temen-runtime` (`Engine::Bytecode` on Cooperative &
//! Parallel Carriers AND `Engine::Cranelift` on native OS threads + `temen-fiber`) against
//! `temen-interp` (`#3187` / `#3196` / `#3197`).

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use temen_interp::Value;
use temen_ir::Module;
use temen_kernel::{
    CapOutcome, ContextExit, ContextId, DomainId, GuestMem, Limits, PageProt, Trap, WaitKey,
    WaitableId,
};
use temen_runtime::{run, run_module, CapHandler, RunConfig, RunMode};
use temen_text::parse_module;

#[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
use temen_runtime::{compile_cranelift_with_mode, run_cranelift};

fn parse(src: &str) -> Module {
    parse_module(src).unwrap_or_else(|e| panic!("parse failed: {e:?}\n{src}"))
}

fn value_as_i64(v: &Value) -> i64 {
    match *v {
        Value::I32(x) => i64::from(x as u32),
        Value::I64(x) => x,
        Value::F32(f) => i64::from(f.to_bits()),
        Value::F64(f) => f.to_bits() as i64,
        Value::Ref(x) => x as i64,
        Value::V128(_) => panic!("unexpected v128 in scalar helper"),
    }
}

fn assert_matches_oracle(
    label: &str,
    oracle: &Result<Vec<Value>, temen_interp::Trap>,
    oracle_used: u64,
    out: &temen_runtime::RunOutput,
    want_fuel_match: bool,
) {
    match (oracle, &out.exit) {
        (Ok(ov), ContextExit::Returned(rv)) => {
            let o_i64: Vec<i64> = ov.iter().map(value_as_i64).collect();
            assert_eq!(&o_i64, rv, "result mismatch in {label}");
            if want_fuel_match {
                assert_eq!(
                    oracle_used, out.fuel_used,
                    "exact IR safepoint fuel mismatch in {label}"
                );
            }
        }
        (Err(ot), ContextExit::Trapped(rt)) => {
            assert_eq!(ot.name(), rt.name(), "trap mismatch in {label}");
        }
        other => panic!("oracle vs runtime diverged in {label}: {other:?}"),
    }
}

fn diff_against_interp(src: &str, args: &[i64], want_fuel_match: bool) {
    let m = parse(src);
    let interp_args: Vec<Value> = m.funcs[0]
        .params
        .iter()
        .zip(args.iter())
        .map(|(ty, &a)| match ty {
            temen_ir::ValType::I32 | temen_ir::ValType::Ref | temen_ir::ValType::Cap => {
                Value::I32(a as i32)
            }
            temen_ir::ValType::I64 => Value::I64(a),
            temen_ir::ValType::F32 => Value::F32(f32::from_bits(a as u32)),
            temen_ir::ValType::F64 => Value::F64(f64::from_bits(a as u64)),
            temen_ir::ValType::V128 => Value::V128([0; 16]),
        })
        .collect();

    let mut interp_fuel = 100_000u64;
    let oracle = temen_interp::run(&m, 0, &interp_args, &mut interp_fuel);
    let oracle_used = 100_000 - interp_fuel;

    for mode in [RunMode::Cooperative, RunMode::Parallel] {
        let cfg = RunConfig {
            mode,
            limits: Limits {
                fuel: 100_000,
                ..Limits::default()
            },
            ..RunConfig::default()
        };
        let out = run_module(&m, 0, args, cfg).expect("compile & run bytecode");
        assert_matches_oracle(
            &format!("Bytecode({mode:?})"),
            &oracle,
            oracle_used,
            &out,
            want_fuel_match,
        );
    }

    #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
    {
        for bmode in [
            temen_jit::kernel_engine::BoundMode::DynamicVmCtx,
            temen_jit::kernel_engine::BoundMode::BakedImmediate,
        ] {
            let eng = compile_cranelift_with_mode(&m, bmode).expect("compile cranelift");
            let cfg = RunConfig {
                mode: RunMode::Parallel,
                limits: Limits {
                    fuel: 100_000,
                    ..Limits::default()
                },
                ..RunConfig::default()
            };
            let out = run(eng, 0, args, cfg);
            assert_matches_oracle(
                &format!("Cranelift({bmode:?})"),
                &oracle,
                oracle_used,
                &out,
                want_fuel_match,
            );
        }
    }
}

/// Run `m` across Bytecode(Cooperative), Bytecode(Parallel), and Cranelift (when enabled),
/// asserting `check` on every engine's `RunOutput`.
fn run_all_engines(
    m: &Module,
    args: &[i64],
    make_cfg: impl Fn(RunMode) -> RunConfig,
    check: impl Fn(&str, &temen_runtime::RunOutput),
) {
    for mode in [RunMode::Cooperative, RunMode::Parallel] {
        let out = run_module(m, 0, args, make_cfg(mode)).expect("run bytecode");
        check(&format!("Bytecode({mode:?})"), &out);
    }
    #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
    {
        let out = run_cranelift(m, 0, args, make_cfg(RunMode::Parallel)).expect("run cranelift");
        check("Cranelift", &out);
    }
}

#[test]
fn diff_compute_loops_memory_bulk_and_atomics() {
    // Fibonacci loop with memory scratch + bulk copy + atomic RMW.
    let src = r#"
memory 16
func (i64) -> (i64) {
block 0 (vn: i64) {
  vz = i64.const 0
  vo = i64.const 1
  br 1 (vz, vo, vz)
}
block 1 (va: i64, vb: i64, vi: i64) {
  vlt = i64.lt_s vi vn
  br_if vlt 2 () 3 ()
}
block 2 in 1 () {
  vnext = i64.add va vb
  vone = i64.const 1
  vi1 = i64.add vi vone
  br 1 (vb, vnext, vi1)
}
block 3 in 1 () {
  vp0 = i64.const 16448
  i64.store vp0 va
  vp1 = i64.const 16512
  vlen = i64.const 8
  mem.copy vp1 vp0 vlen
  vinc = i64.const 10
  vold = i64.atomic.rmw.add vp1 vinc
  vnew = i64.atomic.load vp1
  vsum = i64.add vold vnew
  return vsum
}
}
"#;
    // fib(10) = 55; vold = 55, vnew = 65 => 120.
    diff_against_interp(src, &[10], true);
}

#[test]
fn diff_null_guard_readonly_data_and_oob_trap_memory_fault() {
    // Deref inside [0, POWERBOX_NULL_GUARD) traps MemoryFault (Invariant 13).
    let null_src = r#"
memory 16
func () -> (i64) {
block 0 () {
  vp = i64.const 64
  vx = i64.load vp
  return vx
}
}
"#;
    diff_against_interp(null_src, &[], false);

    // Store to read-only data segment above NULL guard traps MemoryFault.
    let ro_src = r#"
memory 16
data ro 16384 "hello"
func () -> (i64) {
block 0 () {
  vp = i64.const 16384
  vv = i32.const 42
  i32.store8 vp vv
  vz = i64.const 0
  return vz
}
}
"#;
    diff_against_interp(ro_src, &[], false);

    // Access past window top traps MemoryFault.
    let oob_src = r#"
memory 16
func () -> (i64) {
block 0 () {
  vp = i64.const 65536
  vx = i64.load vp
  return vx
}
}
"#;
    diff_against_interp(oob_src, &[], false);
}

#[test]
fn diff_arithmetic_conversion_indirect_and_tail_calls() {
    // DivByZero
    let div0 = r#"
func (i64) -> (i64) {
block 0 (vx: i64) {
  vz = i64.const 0
  vr = i64.div_s vx vz
  return vr
}
}
"#;
    diff_against_interp(div0, &[42], false);

    // IntOverflow (i64::MIN / -1)
    let div_ov = r#"
func () -> (i64) {
block 0 () {
  vmin = i64.const -9223372036854775808
  vm1 = i64.const -1
  vr = i64.div_s vmin vm1
  return vr
}
}
"#;
    diff_against_interp(div_ov, &[], false);

    // BadConversion (NaN -> i64 trap)
    let bad_conv = r#"
func () -> (i64) {
block 0 () {
  vz = f64.const 0.0
  vnan = f64.div vz vz
  vr = i64.trunc_f64_s vnan
  return vr
}
}
"#;
    diff_against_interp(bad_conv, &[], false);

    // Indirect call (`call.dyn`) + tail call (`return_call` / `return_call.dyn`) + canonical
    // 64-bit `TypeId` mismatch -> `IndirectCallType`.
    let call_src = r#"
func (i32, i64) -> (i64) {
block 0 (vidx: i32, vx: i64) {
  vr = call.dyn (i64) -> (i64) vidx (vx)
  return vr
}
}
func (i64) -> (i64) {
block 0 (vx: i64) {
  v2 = i64.const 2
  vy = i64.mul vx v2
  return_call 2 (vy)
}
}
func (i64) -> (i64) {
block 0 (vx: i64) {
  v7 = i64.const 7
  vr = i64.add vx v7
  return vr
}
}
func (i64) -> (i64) {
block 0 (vx: i64) {
  vfn = ref.func 2
  return_call.dyn (i64) -> (i64) vfn (vx)
}
}
"#;
    // Valid indirect call -> func 1 tail-calls func 2 => 10 * 2 + 7 = 27.
    diff_against_interp(call_src, &[1, 10], true);
    // Valid indirect call -> func 3 indirect-tail-calls func 2 => 10 + 7 = 17.
    diff_against_interp(call_src, &[3, 10], true);
    // Calling func 0 through `(i64) -> (i64)` (wrong signature!) traps IndirectCallType.
    diff_against_interp(call_src, &[0, 10], false);
}

#[test]
fn diff_out_of_fuel_traps_identically() {
    let spin_src = r#"
func () -> (i64) {
block 0 () {
  vz = i64.const 0
  br 1 (vz)
}
block 1 (vi: i64) {
  v1 = i64.const 1
  vi1 = i64.add vi v1
  br 1 (vi1)
}
}
"#;
    let m = parse(spin_src);
    run_all_engines(
        &m,
        &[],
        |mode| RunConfig {
            mode,
            limits: Limits {
                fuel: 50,
                ..Limits::default()
            },
            fuel_chunk: 16,
            ..RunConfig::default()
        },
        |label, out| {
            assert_eq!(out.exit, ContextExit::Trapped(Trap::OutOfFuel), "{label}");
            assert_eq!(out.fuel_used, 50, "exact fuel consumed in {label}");
        },
    );
}

#[test]
fn diff_guest_fibers_generator_and_spent_handle_ebadf() {
    // Fiber yields (arg0 + arg1), then yields (resumed_val * 2), then returns (resumed_val + 5).
    // Root resumes 3 times, then resumes spent handle -> (-9, 0), and tests Invariant 11 tagged handle.
    let src = r#"
func () -> (i64) {
block 0 () {
  vf = ref.func 1
  va0 = i64.const 10
  vk = cont.new vf va0
  vtag = i64.const -6124895493223874560
  vkt = i64.or vk vtag
  v1 = i64.const 3
  vs1, vr1 = cont.resume vkt v1
  v2 = i64.const 7
  vs2, vr2 = cont.resume vk v2
  v3 = i64.const 20
  vs3, vr3 = cont.resume vkt v3
  vs4, vr4 = cont.resume vk v3
  vs1_64 = i64.extend_i32_s vs1
  vs2_64 = i64.extend_i32_s vs2
  vs3_64 = i64.extend_i32_s vs3
  vs4_64 = i64.extend_i32_s vs4
  va = i64.add vr1 vr2
  vb = i64.add va vr3
  vc = i64.add vb vr4
  vd = i64.add vc vs1_64
  ve = i64.add vd vs2_64
  vg = i64.add ve vs3_64
  vh = i64.add vg vs4_64
  return vh
}
}
func (i64, i64) -> (i64) {
block 0 (va0: i64, va1: i64) {
  vy1 = i64.add va0 va1
  vr1 = suspend vy1
  vt = i64.const 2
  vy2 = i64.mul vr1 vt
  vr2 = suspend vy2
  vf = i64.const 5
  vret = i64.add vr2 vf
  return vret
}
}
"#;
    // vr1 = 13 (s=0), vr2 = 14 (s=0), vr3 = 25 (s=1), vr4 = 0 (s=-9) => 13+14+25+0+0+0+1-9 = 44.
    let m = parse(src);
    run_all_engines(
        &m,
        &[],
        |mode| RunConfig {
            mode,
            ..RunConfig::default()
        },
        |label, out| {
            assert_eq!(out.exit, ContextExit::Returned(vec![44]), "{label}");
        },
    );
}

#[test]
fn diff_forged_fiber_and_thread_handles_trap() {
    let forged_fiber = parse(
        r#"
func () -> (i64) {
block 0 () {
  vbad = i64.const 123456
  vz = i64.const 0
  vs, vr = cont.resume vbad vz
  return vr
}
}
"#,
    );
    run_all_engines(
        &forged_fiber,
        &[],
        |mode| RunConfig {
            mode,
            ..RunConfig::default()
        },
        |label, out| {
            assert_eq!(out.exit, ContextExit::Trapped(Trap::FiberFault), "{label}");
        },
    );

    let forged_thread = parse(
        r#"
func () -> (i64) {
block 0 () {
  vbad = i32.const 999999
  vst, vval = thread.join vbad
  return vval
}
}
"#,
    );
    run_all_engines(
        &forged_thread,
        &[],
        |mode| RunConfig {
            mode,
            ..RunConfig::default()
        },
        |label, out| {
            assert_eq!(out.exit, ContextExit::Trapped(Trap::ThreadFault), "{label}");
        },
    );
}

#[test]
fn threads_futex_ping_pong_and_tls_on_all_engines() {
    // Root spawns worker thread (func 1).
    // Worker stores 1 at [16384], notifies [16384], waits for [16392] == 0 to become 2, checks its
    // TLS != root TLS, and returns 100 + arg0 + arg1 + tls.
    // Root waits for [16384] == 0 to become 1, stores 2 at [16392], notifies [16392], joins worker,
    // and tries a second join (spent -> -9).
    let src = r#"
memory 16
func () -> (i64) {
block 0 () {
  vtls = i64.const 777
  vcpu.tls.set vtls
  va0 = i64.const 20
  va1 = i64.const 22
  vh = thread.spawn 1 va0 va1
  vp0 = i64.const 16384
  vz = i32.const 0
  vinf = i64.const -1
  vw0 = i32.atomic.wait vp0 vz vinf
  vp8 = i64.const 16392
  vtwo = i32.const 2
  i32.atomic.store vp8 vtwo
  vone = i32.const 1
  vn = atomic.notify vp8 vone
  vj_st, vj_val = thread.join vh
  vj2_st, vj2_val = thread.join vh
  vmy_tls = vcpu.tls.get
  vs1 = i64.add vj_val vmy_tls
  vs2 = i64.add vs1 vj_st
  vs3 = i64.add vs2 vj2_st
  return vs3
}
}
func (i64, i64) -> (i64) {
block 0 (va0: i64, va1: i64) {
  vp0 = i64.const 16384
  vone = i32.const 1
  i32.atomic.store vp0 vone
  vn = atomic.notify vp0 vone
  vp8 = i64.const 16392
  vz = i32.const 0
  vinf = i64.const -1
  vw8 = i32.atomic.wait vp8 vz vinf
  vwtls = vcpu.tls.get
  v100 = i64.const 100
  va = i64.add va0 va1
  vb = i64.add va v100
  vc = i64.add vb vwtls
  return vc
}
}
"#;
    let m = parse(src);
    // Worker dense TLS starts at 1; worker returns 20+22+100+1 = 143.
    // Root TLS is 777; vj_st = 0; vj2_st = -9 => 143 + 777 + 0 - 9 = 911.
    run_all_engines(
        &m,
        &[],
        |mode| RunConfig {
            mode,
            ..RunConfig::default()
        },
        |label, out| {
            assert_eq!(out.exit, ContextExit::Returned(vec![911]), "{label}");
        },
    );
}

#[test]
fn guest_fiber_parks_non_blockingly_and_migrates_across_carriers() {
    // Root creates GuestFiber (func 2) which calls `i32.atomic.wait` on [16384] == 0.
    // Root resumes it -> receives FIBER_PARKED (status 3) immediately without blocking!
    // Root spawns a worker thread (func 1), passing the fiber handle as arg0.
    // Worker stores 1 at [16384], calls `atomic.notify`, then ITSELF resumes the migrated fiber
    // (on a different Carrier OS thread in Parallel & Cranelift modes!) and returns
    // (status * 1000 + fiber_val).
    let src = r#"
memory 16
func () -> (i64) {
block 0 () {
  vf = ref.func 2
  va0 = i64.const 40
  vk = cont.new vf va0
  vz = i64.const 0
  vs, vr = cont.resume vk vz
  vth = thread.spawn 1 vk vz
  vjst, vjval = thread.join vth
  vs64 = i64.extend_i32_s vs
  vm = i64.const 10000
  vhi = i64.mul vs64 vm
  vout = i64.add vhi vjval
  return vout
}
}
func (i64, i64) -> (i64) {
block 0 (vk: i64, vunused: i64) {
  vwtls = i64.const 2
  vcpu.tls.set vwtls
  vp0 = i64.const 16384
  vone = i32.const 1
  i32.atomic.store vp0 vone
  vn = atomic.notify vp0 vone
  vz = i64.const 0
  vs, vr = cont.resume vk vz
  vs64 = i64.extend_i32_s vs
  vk1000 = i64.const 1000
  vhi = i64.mul vs64 vk1000
  vout = i64.add vhi vr
  return vout
}
}
func (i64, i64) -> (i64) {
block 0 (va0: i64, va1: i64) {
  vp0 = i64.const 16384
  vz = i32.const 0
  vinf = i64.const -1
  vw = i32.atomic.wait vp0 vz vinf
  vtls = vcpu.tls.get
  vret = i64.add va0 vtls
  return vret
}
}
"#;
    let m = parse(src);
    // Root gets vs = 3 (FIBER_PARKED).
    // Worker wakes fiber, migrates & resumes it; fiber sees worker's TLS = 2 and returns 40 + 2 = 42
    // with vs = 1 (FIBER_RETURNED) => worker returns 1042 => root returns 30000 + 1042 = 31042!
    run_all_engines(
        &m,
        &[],
        |mode| RunConfig {
            mode,
            ..RunConfig::default()
        },
        |label, out| {
            assert_eq!(out.exit, ContextExit::Returned(vec![31042]), "{label}");
        },
    );
}

#[test]
fn cooperative_deadlock_settles_to_thread_fault_and_budget_caps_enforce() {
    // Lone waiter with infinite timeout deadlocks deterministically to ThreadFault (#2967).
    let deadlock = parse(
        r#"
memory 16
func () -> (i64) {
block 0 () {
  vp = i64.const 16384
  vz = i32.const 0
  vinf = i64.const -1
  vw = i32.atomic.wait vp vz vinf
  vr = i64.extend_i32_s vw
  return vr
}
}
"#,
    );
    let out = run_module(
        &deadlock,
        0,
        &[],
        RunConfig {
            mode: RunMode::Cooperative,
            ..RunConfig::default()
        },
    )
    .expect("run");
    assert_eq!(out.exit, ContextExit::Trapped(Trap::ThreadFault));

    // Memory ceiling smaller than declared 64 KiB window traps MemoryFault on ALL engines.
    run_all_engines(
        &deadlock,
        &[],
        |mode| RunConfig {
            mode,
            limits: Limits {
                mem: 4096,
                ..Limits::default()
            },
            ..RunConfig::default()
        },
        |label, out| {
            assert_eq!(out.exit, ContextExit::Trapped(Trap::MemoryFault), "{label}");
        },
    );
}

#[test]
fn sibling_thread_trap_terminates_parked_root_invariant_6() {
    // Root spawns a thread that immediately hits `unreachable`, then parks forever on a futex.
    // Invariant 6: the sibling trap ends the domain and wakes the parked root cleanly.
    let src = r#"
memory 16
func () -> (i64) {
block 0 () {
  vz = i64.const 0
  vh = thread.spawn 1 vz vz
  vp = i64.const 16384
  vz32 = i32.const 0
  vinf = i64.const -1
  vw = i32.atomic.wait vp vz32 vinf
  vr = i64.extend_i32_s vw
  return vr
}
}
func (i64, i64) -> (i64) {
block 0 (va: i64, vb: i64) {
  unreachable
}
}
"#;
    let m = parse(src);
    run_all_engines(
        &m,
        &[],
        |mode| RunConfig {
            mode,
            ..RunConfig::default()
        },
        |label, out| {
            assert_eq!(out.exit, ContextExit::Trapped(Trap::Unreachable), "{label}");
        },
    );
}

struct EchoCap;

impl CapHandler for EchoCap {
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
        if handle == 1 && type_id == 7 && op == 0 {
            CapOutcome::Ready(vec![args[0] + 100])
        } else {
            CapOutcome::Trap(Trap::CapFault)
        }
    }
}

#[test]
fn cap_call_dispatches_and_forged_handle_traps_cap_fault() {
    let src = r#"
func (i32, i64) -> (i64) {
block 0 (vh: i32, vx: i64) {
  vr = call.cap 7 0 (i64) -> (i64) vh (vx)
  return vr
}
}
"#;
    let m = parse(src);
    run_all_engines(
        &m,
        &[1, 23],
        |mode| RunConfig {
            mode,
            caps: Arc::new(EchoCap),
            ..RunConfig::default()
        },
        |label, out| {
            assert_eq!(out.exit, ContextExit::Returned(vec![123]), "{label}");
        },
    );

    run_all_engines(
        &m,
        &[99, 23],
        |mode| RunConfig {
            mode,
            caps: Arc::new(EchoCap),
            ..RunConfig::default()
        },
        |label, out| {
            assert_eq!(out.exit, ContextExit::Trapped(Trap::CapFault), "{label}");
        },
    );
}

#[test]
fn cont_resume_block_idles_until_sibling_wakes_parked_fiber() {
    // Root spawns a worker thread that notifies [16384], then Root creates a fiber that waits on
    // [16384] and resumes it with `cont.resume.block` so Root idles cleanly until the fiber completes.
    let src = r#"
memory 16
func () -> (i64) {
block 0 () {
  vf = ref.func 2
  va0 = i64.const 50
  vk = cont.new vf va0
  vz = i64.const 0
  vth = thread.spawn 1 vz vz
  vs, vr = cont.resume.block vk vz
  vjst, vjval = thread.join vth
  vs64 = i64.extend_i32_s vs
  vm = i64.const 1000
  vhi = i64.mul vs64 vm
  vout = i64.add vhi vr
  return vout
}
}
func (i64, i64) -> (i64) {
block 0 (va: i64, vb: i64) {
  vp0 = i64.const 16384
  vone = i32.const 1
  i32.atomic.store vp0 vone
  vn = atomic.notify vp0 vone
  return va
}
}
func (i64, i64) -> (i64) {
block 0 (va0: i64, va1: i64) {
  vp0 = i64.const 16384
  vz = i32.const 0
  vinf = i64.const -1
  vw = i32.atomic.wait vp0 vz vinf
  vseven = i64.const 7
  vret = i64.add va0 vseven
  return vret
}
}
"#;
    let m = parse(src);
    run_all_engines(
        &m,
        &[],
        |mode| RunConfig {
            mode,
            ..RunConfig::default()
        },
        |label, out| {
            assert_eq!(out.exit, ContextExit::Returned(vec![1057]), "{label}");
        },
    );
}

#[test]
fn guest_fiber_hardware_fault_cleans_up_and_traps_memory_fault() {
    // Fiber dereferences NULL inside [0, POWERBOX_NULL_GUARD) -> SIGSEGV inside native `temen-fiber`
    // stack unwinds cleanly back to Carrier's outermost `run_guarded` with zero leaked TLS state.
    let src = r#"
memory 16
func () -> (i64) {
block 0 () {
  vf = ref.func 1
  vz = i64.const 0
  vk = cont.new vf vz
  vs, vr = cont.resume vk vz
  return vr
}
}
func (i64, i64) -> (i64) {
block 0 (va0: i64, va1: i64) {
  vp = i64.const 64
  vx = i64.load vp
  return vx
}
}
"#;
    let m = parse(src);
    // Run twice sequentially on the same thread to prove TLS fiber stacks were cleanly restored.
    for _ in 0..2 {
        run_all_engines(
            &m,
            &[],
            |mode| RunConfig {
                mode,
                ..RunConfig::default()
            },
            |label, out| {
                assert_eq!(out.exit, ContextExit::Trapped(Trap::MemoryFault), "{label}");
            },
        );
    }
}

#[test]
fn guest_fiber_parks_on_thread_join_and_resumes_cleanly() {
    // Root spawns a worker thread that waits on [16384] == 0 before returning 88.
    // Root creates a fiber that calls `thread.join` on that worker -> parks non-blockingly
    // (`FIBER_PARKED` = 3)! Root then notifies [16384] and resumes with `cont.resume.block`,
    // getting `(FIBER_RETURNED = 1, 88)`!
    let src = r#"
memory 16
func () -> (i64) {
block 0 () {
  vz = i64.const 0
  vth = thread.spawn 1 vz vz
  vth64 = i64.extend_i32_u vth
  vf = ref.func 2
  vk = cont.new vf vth64
  vs1, vr1 = cont.resume vk vz
  vp0 = i64.const 16384
  vone = i32.const 1
  i32.atomic.store vp0 vone
  vn = atomic.notify vp0 vone
  vs2, vr2 = cont.resume.block vk vz
  vs1_64 = i64.extend_i32_s vs1
  vs2_64 = i64.extend_i32_s vs2
  vm1 = i64.const 10000
  vm2 = i64.const 1000
  va = i64.mul vs1_64 vm1
  vb = i64.mul vs2_64 vm2
  vc = i64.add va vb
  vout = i64.add vc vr2
  return vout
}
}
func (i64, i64) -> (i64) {
block 0 (va: i64, vb: i64) {
  vp0 = i64.const 16384
  vz = i32.const 0
  vinf = i64.const -1
  vw = i32.atomic.wait vp0 vz vinf
  v88 = i64.const 88
  return v88
}
}
func (i64, i64) -> (i64) {
block 0 (vth64: i64, vunused: i64) {
  vth = i32.wrap_i64 vth64
  vst, vval = thread.join vth
  vret = i64.add vst vval
  return vret
}
}
"#;
    let m = parse(src);
    // vs1 = 3 (FIBER_PARKED), vs2 = 1 (FIBER_RETURNED), vr2 = 0 + 88 = 88 => 31088.
    run_all_engines(
        &m,
        &[],
        |mode| RunConfig {
            mode,
            ..RunConfig::default()
        },
        |label, out| {
            assert_eq!(out.exit, ContextExit::Returned(vec![31088]), "{label}");
        },
    );
}

// ---- Stage 2a (#3200): Engine completeness, safe GuestMem, CapOutcome::Park, StackOverflow ----

#[test]
fn diff_v128_simd_all_ops_and_v128_helper_calls() {
    // Exercises ALL 34 v128 SIMD ops across temen-interp, Engine::Bytecode (Coop + Parallel), and
    // Engine::Cranelift (DynamicVmCtx + BakedImmediate), including calling an internal helper
    // function whose ABI signature takes and returns `v128`.
    let src = r#"
memory 16
func () -> (i64) {
block 0 () {
  vp = i64.const 16384
  va = v128.const 1 2 3 4 5 6 7 8 250 251 252 253 254 255 127 128
  vb = v128.const 10 20 30 40 50 60 70 80 1 2 3 4 5 6 7 8
  v128.store vp va
  va_ld = v128.load vp
  vh = call 1 (va_ld, vb)

  v_c3 = i32.const 3
  vs3 = i8x16.splat v_c3
  vh2 = v128.xor vh vs3
  v_not = v128.not vh2
  v_and = v128.and vh2 vb
  v_or = v128.or v_and v_not
  v_xor = v128.xor v_or va
  v_andnot = v128.andnot v_xor vb
  v_bs = v128.bitselect va vb v_andnot
  v_shuf = i8x16.shuffle 0 17 2 19 4 21 6 23 8 25 10 27 12 29 14 31 v_bs vh
  v_swiz = i8x16.swizzle v_shuf va

  v_mul8 = i8x16.mul va vb
  v_min64 = i64x2.min_s v_swiz v_mul8
  v_max64 = i64x2.max_u v_min64 vh
  v_cmp = i16x8.gt_s v_max64 vb
  v_sh = i32x4.shl v_cmp v_c3
  v_shr = i32x4.shr_s v_sh v_c3
  v_abs = i16x8.abs v_shr
  v_neg = i32x4.neg v_abs
  v_sat1 = i8x16.add_sat_s va vb
  v_sat2 = i8x16.sub_sat_u v_sat1 vb

  v_wlo = i16x8.extend_low_s v_sat2
  v_whi = i16x8.extend_high_u v_sat1
  v_nar = i8x16.narrow_s v_wlo v_whi
  v_pop = i8x16.popcnt v_nar
  v_avg = i8x16.avgr_u v_pop vb
  v_dot = i32x4.dot_i16x8_s v_wlo v_whi
  v_dot8 = i16x8.dot_i8x16_s v_avg v_sat1
  v_emul = i32x4.extmul_low_i16x8_s v_wlo v_dot8
  v_eadd = i32x4.extadd_pairwise_i16x8_s v_dot8
  v_q15 = i16x8.q15mulr_sat_s v_wlo v_whi

  v_f32a = f32x4.convert_i32x4_s v_dot
  v_f32b = f32x4.convert_i32x4_u v_emul
  v_fadd = f32x4.add v_f32a v_f32b
  v_fabs = f32x4.abs v_fadd
  v_fsqrt = f32x4.sqrt v_fabs
  v_fneg = f32x4.neg v_fsqrt
  v_pmin = f32x4.pmin v_f32a v_fneg
  v_pmax = f32x4.pmax v_f32b v_pmin
  v_fma = f32x4.fma v_f32a v_f32b v_pmax
  v_fnma = f32x4.fnma v_f32a v_f32b v_fma
  v_fcmp = f32x4.le v_fnma v_f32a
  v_f64 = f64x2.promote_low_f32x4 v_fnma
  v_f64c = f64x2.convert_low_i32x4_s v_eadd
  v_f64s = f64x2.sub v_f64 v_f64c
  v_dem = f32x4.demote_f64x2_zero v_f64s
  v_tr1 = i32x4.trunc_sat_f32x4_s v_dem
  v_tr2 = i32x4.trunc_sat_f64x2_s_zero v_f64s

  v_mix1 = v128.xor v_tr1 v_tr2
  v_mix2 = v128.xor v_mix1 v_fcmp
  v_mix3 = v128.xor v_mix2 v_q15
  v_mix4 = v128.xor v_mix3 v_neg
  v_any = v128.any_true v_mix4
  v_all = i32x4.all_true v_mix4
  v_bm = i8x16.bitmask v_mix4
  v_rep = i32x4.replace_lane 2 v_mix4 v_bm
  v_l0 = i64x2.extract_lane 0 v_rep
  v_l1 = i64x2.extract_lane 1 v_rep
  v_b0 = i8x16.extract_lane_s 3 v_rep
  v_b1 = i8x16.extract_lane_u 7 v_rep
  v_t0 = i64.xor v_l0 v_l1
  v_s0 = i32.add v_any v_all
  v_s1 = i32.add v_s0 v_b0
  v_s2 = i32.add v_s1 v_b1
  v_s64 = i64.extend_i32_s v_s2
  v_out = i64.xor v_t0 v_s64
  return v_out
}
}
func (v128, v128) -> (v128) {
block 0 (vx: v128, vy: v128) {
  v1 = i32x4.add vx vy
  v2 = i16x8.sub v1 vx
  return v2
}
}
"#;
    diff_against_interp(src, &[], true);
}

#[test]
fn diff_fmin_fmax_canonical_nan_bits() {
    // Non-canonical negative payload NaN (f32: 0xFF80_1234, f64: 0xFFF0_0000_0000_1234)
    // must produce exact canonical quiet NaN bits on fmin/fmax across all engines.
    let src = r#"
func (f32, f32, f64, f64) -> (i64) {
block 0 (va32: f32, vb32: f32, va64: f64, vb64: f64) {
  vmin32 = f32.min va32 vb32
  vmax32 = f32.max vb32 va32
  vb_min32 = i32.reinterpret_f32 vmin32
  vb_max32 = i32.reinterpret_f32 vmax32
  v32_xor = i32.xor vb_min32 vb_max32
  vmin64 = f64.min va64 vb64
  vmax64 = f64.max vb64 va64
  vb_min64 = i64.reinterpret_f64 vmin64
  vb_max64 = i64.reinterpret_f64 vmax64
  v32_64 = i64.extend_i32_u v32_xor
  v_a = i64.xor vb_min64 vb_max64
  v_b = i64.add v_a vb_min64
  v_out = i64.xor v_b v32_64
  return v_out
}
}
"#;
    let neg_nan32 = 0xFF80_1234u32 as i64;
    let one32 = 1.5f32.to_bits() as i64;
    let neg_nan64 = 0xFFF0_0000_0000_1234u64 as i64;
    let one64 = 2.5f64.to_bits() as i64;
    diff_against_interp(src, &[neg_nan32, one32, neg_nan64, one64], true);
}

#[test]
fn diff_setjmp_longjmp_across_callees_fibers_and_forged_buf() {
    // 1. Cross-frame longjmp: func 0 saves a live local `vkeep = 1000`, calls setjmp at [16384],
    //    calls func 1 -> func 2 which longjmps with `val` (tests both val=0 -> 1 and val=77 -> 77).
    let cross_frame = r#"
memory 16
func (i32) -> (i64) {
block 0 (varg: i32) {
  vbuf = i64.const 16384
  vkeep = i64.const 1000
  vrc = setjmp vbuf
  vz = i32.const 0
  veq = i32.eq vrc vz
  br_if veq 1 () 2 ()
}
block 1 in 0 () {
  call 1 (vbuf, varg)
  unreachable
}
block 2 in 0 () {
  vrc64 = i64.extend_i32_s vrc
  vsum = i64.add vkeep vrc64
  return vsum
}
}
func (i64, i32) -> () {
block 0 (vbuf: i64, vval: i32) {
  call 2 (vbuf, vval)
  return
}
}
func (i64, i32) -> () {
block 0 (vbuf: i64, vval: i32) {
  longjmp vbuf vval
}
}
"#;
    let diff_setjmp = |src: &str, args: &[i64]| {
        #[cfg(unix)]
        diff_against_interp(src, args, false);
        #[cfg(not(unix))]
        {
            let m = parse(src);
            let interp_args: Vec<Value> = m.funcs[0]
                .params
                .iter()
                .zip(args.iter())
                .map(|(ty, &a)| match ty {
                    temen_ir::ValType::I32 | temen_ir::ValType::Ref | temen_ir::ValType::Cap => {
                        Value::I32(a as i32)
                    }
                    temen_ir::ValType::I64 => Value::I64(a),
                    temen_ir::ValType::F32 => Value::F32(f32::from_bits(a as u32)),
                    temen_ir::ValType::F64 => Value::F64(f64::from_bits(a as u64)),
                    temen_ir::ValType::V128 => Value::V128([0; 16]),
                })
                .collect();
            let mut interp_fuel = 100_000u64;
            let oracle = temen_interp::run(&m, 0, &interp_args, &mut interp_fuel);
            let oracle_used = 100_000 - interp_fuel;
            for mode in [RunMode::Cooperative, RunMode::Parallel] {
                let out = run_module(
                    &m,
                    0,
                    args,
                    RunConfig {
                        mode,
                        limits: Limits {
                            fuel: 100_000,
                            ..Limits::default()
                        },
                        ..RunConfig::default()
                    },
                )
                .expect("run bytecode");
                assert_matches_oracle(
                    &format!("Bytecode({mode:?})"),
                    &oracle,
                    oracle_used,
                    &out,
                    false,
                );
            }
            #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
            assert!(
                compile_cranelift_with_mode(&m, temen_jit::kernel_engine::BoundMode::DynamicVmCtx)
                    .is_err(),
                "non-unix Cranelift should fail closed on setjmp"
            );
        }
    };

    // val == 0 must deliver 1 => 1001; val == 77 must deliver 77 => 1077.
    diff_setjmp(cross_frame, &[0]);
    diff_setjmp(cross_frame, &[77]);

    // 2. Forged/uninitialized jmp_buf traps Trap::Malformed on all engines.
    let forged = r#"
memory 16
func () -> (i64) {
block 0 () {
  vbuf = i64.const 16384
  vbad = i64.const 123456789
  i64.store vbuf vbad
  vone = i32.const 1
  longjmp vbuf vone
}
}
"#;
    diff_setjmp(forged, &[]);

    // 3. setjmp + suspend + resume + longjmp INSIDE a GuestFiber (proves per-Context
    //    KernelSetJmpTable works cleanly on native fiber stacks across yields!).
    let fiber_setjmp = parse(
        r#"
memory 16
func () -> (i64) {
block 0 () {
  vf = ref.func 1
  va0 = i64.const 500
  vk = cont.new vf va0
  vz = i64.const 0
  vs1, vr1 = cont.resume vk vz
  v42 = i64.const 42
  vs2, vr2 = cont.resume vk v42
  vout = i64.add vr1 vr2
  return vout
}
}
func (i64, i64) -> (i64) {
block 0 (va0: i64, va1: i64) {
  vbuf = i64.const 16384
  vrc = setjmp vbuf
  vz = i32.const 0
  veq = i32.eq vrc vz
  br_if veq 1 () 2 ()
}
block 1 in 0 () {
  v10 = i64.const 10
  vmsg = suspend v10
  vmsg32 = i32.wrap_i64 vmsg
  call 2 (vbuf, vmsg32)
  unreachable
}
block 2 in 0 () {
  vrc64 = i64.extend_i32_s vrc
  vret = i64.add va0 vrc64
  return vret
}
}
func (i64, i32) -> () {
block 0 (vbuf: i64, vval: i32) {
  longjmp vbuf vval
}
}
"#,
    );
    // First resume suspends with 10; second resume passes 42 -> callee longjmps(42) back to fiber
    // frame -> fiber returns 500 + 42 = 542 -> root returns 10 + 542 = 552!
    #[cfg(unix)]
    run_all_engines(
        &fiber_setjmp,
        &[],
        |mode| RunConfig {
            mode,
            ..RunConfig::default()
        },
        |label, out| {
            assert_eq!(out.exit, ContextExit::Returned(vec![552]), "{label}");
        },
    );
    #[cfg(not(unix))]
    for mode in [RunMode::Cooperative, RunMode::Parallel] {
        let out = run_module(
            &fiber_setjmp,
            0,
            &[],
            RunConfig {
                mode,
                ..RunConfig::default()
            },
        )
        .expect("run bytecode");
        assert_eq!(out.exit, ContextExit::Returned(vec![552]), "{mode:?}");
    }
}

struct MemTestCap;

impl CapHandler for MemTestCap {
    fn call(
        &self,
        _domain: DomainId,
        _ctx: ContextId,
        _handle: i32,
        _type_id: u32,
        op: u32,
        args: &[i64],
        mem: Option<&dyn GuestMem>,
    ) -> CapOutcome {
        let Some(m) = mem else {
            return CapOutcome::Trap(Trap::CapFault);
        };
        match op {
            // op 0: write u64 args[1] at offset args[0], read it back, return it
            0 => {
                let off = args[0] as u64;
                let val = args[1];
                if let Err(t) = m.write_bytes(off, &val.to_le_bytes()) {
                    return CapOutcome::Trap(t);
                }
                let mut buf = [0u8; 8];
                if let Err(t) = m.read_bytes(off, &mut buf) {
                    return CapOutcome::Trap(t);
                }
                CapOutcome::Ready(vec![i64::from_le_bytes(buf)])
            }
            // op 1: protect(offset=args[0], len=args[1], prot=args[2]: 0=None, 1=Ro, 2=Rw)
            1 => {
                let prot = match args[2] {
                    0 => PageProt::None,
                    1 => PageProt::Ro,
                    _ => PageProt::Rw,
                };
                match m.protect(args[0] as u64, args[1] as u64, prot) {
                    Ok(()) => CapOutcome::Ready(vec![0]),
                    Err(t) => CapOutcome::Trap(t),
                }
            }
            // op 2: grow(new_size=args[0]) -> returns old_size + new_size + page_runs().len()
            2 => match m.grow(args[0] as u64) {
                Ok(old) => {
                    let new_sz = m.window_size();
                    let runs = m.page_runs().len() as i64;
                    CapOutcome::Ready(vec![old as i64, new_sz as i64, runs])
                }
                Err(t) => CapOutcome::Trap(t),
            },
            _ => CapOutcome::Trap(Trap::CapFault),
        }
    }
}

#[test]
fn guest_mem_read_write_protect_grow_and_page_runs_parity() {
    // Use 16 KiB-aligned offset/length (32768 / 16384) so the test is page-aligned on both 4 KiB
    // (Linux/Windows) and 16 KiB (macOS Apple Silicon) hosts.
    // 1. Cap writes 0xCAFE at 32768, marks [32768, 49152) Ro -> guest load reads 0xCAFE,
    //    cap grows window from 64 KiB to 128 KiB -> guest stores & loads at 98304 cleanly!
    let grow_and_ro_read = parse(
        r#"
memory 16
func () -> (i64) {
block 0 () {
  vh = i32.const 1
  vp = i64.const 32768
  vv = i64.const 51966
  vr0 = call.cap 9 0 (i64, i64) -> (i64) vh (vp, vv)
  vpg = i64.const 16384
  vro = i64.const 1
  vr1 = call.cap 9 1 (i64, i64, i64) -> (i64) vh (vp, vpg, vro)
  vld_ro = i64.load vp
  v128k = i64.const 131072
  vold, vnew, vruns = call.cap 9 2 (i64) -> (i64, i64, i64) vh (v128k)
  vhi = i64.const 98304
  v777 = i64.const 777
  i64.store vhi v777
  vld_hi = i64.load vhi
  va = i64.add vld_ro vld_hi
  vb = i64.add va vold
  vc = i64.add vb vnew
  return vc
}
}
"#,
    );
    // 51966 + 777 + 65536 + 131072 = 249351
    run_all_engines(
        &grow_and_ro_read,
        &[],
        |mode| RunConfig {
            mode,
            reserved_size_log2: Some(17),
            caps: Arc::new(MemTestCap),
            ..RunConfig::default()
        },
        |label, out| {
            assert_eq!(out.exit, ContextExit::Returned(vec![249351]), "{label}");
            let gm = out.memory.as_ref().expect("guest_mem present");
            assert_eq!(gm.window_size(), 131072, "{label}");
            assert_eq!(gm.reserved_size(), 131072, "{label}");
            let runs = gm.page_runs();
            assert!(
                runs.iter()
                    .any(|r| r.start == 32768 && r.prot == PageProt::Ro),
                "{label}: expected Ro page run at 32768, got {runs:?}"
            );
        },
    );

    // 2. Writing to a dynamically protected `PageProt::Ro` page traps `Trap::MemoryFault` on ALL engines!
    let ro_write_trap = parse(
        r#"
memory 16
func () -> (i64) {
block 0 () {
  vh = i32.const 1
  vp = i64.const 32768
  vpg = i64.const 16384
  vro = i64.const 1
  vr1 = call.cap 9 1 (i64, i64, i64) -> (i64) vh (vp, vpg, vro)
  v9 = i64.const 9
  i64.store vp v9
  return v9
}
}
"#,
    );
    run_all_engines(
        &ro_write_trap,
        &[],
        |mode| RunConfig {
            mode,
            caps: Arc::new(MemTestCap),
            ..RunConfig::default()
        },
        |label, out| {
            assert_eq!(out.exit, ContextExit::Trapped(Trap::MemoryFault), "{label}");
        },
    );

    // 3. Reading from a dynamically protected `PageProt::None` page traps `Trap::MemoryFault` on ALL engines!
    let none_read_trap = parse(
        r#"
memory 16
func () -> (i64) {
block 0 () {
  vh = i32.const 1
  vp = i64.const 32768
  vpg = i64.const 16384
  vnone = i64.const 0
  vr1 = call.cap 9 1 (i64, i64, i64) -> (i64) vh (vp, vpg, vnone)
  vx = i64.load vp
  return vx
}
}
"#,
    );
    run_all_engines(
        &none_read_trap,
        &[],
        |mode| RunConfig {
            mode,
            caps: Arc::new(MemTestCap),
            ..RunConfig::default()
        },
        |label, out| {
            assert_eq!(out.exit, ContextExit::Trapped(Trap::MemoryFault), "{label}");
        },
    );
}

struct AsyncParkCap {
    ready: AtomicBool,
}

impl CapHandler for AsyncParkCap {
    fn call(
        &self,
        _domain: DomainId,
        _ctx: ContextId,
        _handle: i32,
        _type_id: u32,
        op: u32,
        args: &[i64],
        _mem: Option<&dyn GuestMem>,
    ) -> CapOutcome {
        let key = WaitKey::Futex {
            space: temen_kernel::MemSpaceId(1),
            offset: 20480,
        };
        match op {
            // op 0: wait until ready; park on `key` when false, return args[0] + 100 when true
            0 => {
                if self.ready.load(Ordering::Acquire) {
                    CapOutcome::Ready(vec![args[0] + 100])
                } else {
                    CapOutcome::Park {
                        key,
                        deadline: None,
                        interruptible: true,
                    }
                }
            }
            // op 1: mark ready (guest caller then invokes `atomic.notify 20480 1` to wake key!)
            1 => {
                self.ready.store(true, Ordering::Release);
                let _ = WaitableId(1);
                CapOutcome::Ready(vec![1])
            }
            _ => CapOutcome::Trap(Trap::CapFault),
        }
    }

    fn still_waiting(&self, _key: WaitKey) -> bool {
        !self.ready.load(Ordering::Acquire)
    }
}

#[test]
fn cap_outcome_park_on_root_and_inside_guest_fiber() {
    // 1. Root spawns worker thread (func 1) which sets cap ready and notifies key 20480;
    //    Root calls op 0 which parks on `CapOutcome::Park` and completes with 100 + 23 = 123!
    let root_park = parse(
        r#"
memory 16
func () -> (i64) {
block 0 () {
  vz = i64.const 0
  vth = thread.spawn 1 vz vz
  vh = i32.const 1
  v23 = i64.const 23
  vr = call.cap 9 0 (i64) -> (i64) vh (v23)
  vjst, vjval = thread.join vth
  return vr
}
}
func (i64, i64) -> (i64) {
block 0 (va: i64, vb: i64) {
  vh = i32.const 1
  vr = call.cap 9 1 () -> (i64) vh ()
  vp = i64.const 20480
  vone = i32.const 1
  vn = atomic.notify vp vone
  return vr
}
}
"#,
    );
    run_all_engines(
        &root_park,
        &[],
        |mode| RunConfig {
            mode,
            caps: Arc::new(AsyncParkCap {
                ready: AtomicBool::new(false),
            }),
            ..RunConfig::default()
        },
        |label, out| {
            assert_eq!(out.exit, ContextExit::Returned(vec![123]), "{label}");
        },
    );

    // 2. GuestFiber calls op 0 -> parks NON-BLOCKINGLY returning `FIBER_PARKED` (3) to Root!
    //    Root then marks ready + notifies 20480 + resumes fiber with `cont.resume.block`,
    //    receiving `(FIBER_RETURNED = 1, 155)` => `3 * 10000 + 1 * 1000 + 155 = 31155`!
    let fiber_park = parse(
        r#"
memory 16
func () -> (i64) {
block 0 () {
  vf = ref.func 1
  v55 = i64.const 55
  vk = cont.new vf v55
  vz = i64.const 0
  vs1, vr1 = cont.resume vk vz
  vh = i32.const 1
  vok = call.cap 9 1 () -> (i64) vh ()
  vp = i64.const 20480
  vone = i32.const 1
  vn = atomic.notify vp vone
  vs2, vr2 = cont.resume.block vk vz
  vs1_64 = i64.extend_i32_s vs1
  vs2_64 = i64.extend_i32_s vs2
  vm1 = i64.const 10000
  vm2 = i64.const 1000
  va = i64.mul vs1_64 vm1
  vb = i64.mul vs2_64 vm2
  vc = i64.add va vb
  vout = i64.add vc vr2
  return vout
}
}
func (i64, i64) -> (i64) {
block 0 (va0: i64, va1: i64) {
  vh = i32.const 1
  vr = call.cap 9 0 (i64) -> (i64) vh (va0)
  return vr
}
}
"#,
    );
    run_all_engines(
        &fiber_park,
        &[],
        |mode| RunConfig {
            mode,
            caps: Arc::new(AsyncParkCap {
                ready: AtomicBool::new(false),
            }),
            ..RunConfig::default()
        },
        |label, out| {
            assert_eq!(out.exit, ContextExit::Returned(vec![31155]), "{label}");
        },
    );
}

#[test]
fn stack_overflow_traps_cleanly_in_root_and_guest_fiber() {
    // Unbounded non-tail recursion inside a GuestFiber must trap `Trap::StackOverflow` cleanly
    // on BOTH Engine::Bytecode (max_call_depth) and Engine::Cranelift (software stack_check on
    // KernelFiber's stack — never crashing on a guard page!).
    let fiber_recurse = parse(
        r#"
func () -> (i64) {
block 0 () {
  vf = ref.func 1
  vz = i64.const 0
  vk = cont.new vf vz
  vs, vr = cont.resume vk vz
  return vr
}
}
func (i64, i64) -> (i64) {
block 0 (va: i64, vb: i64) {
  vr = call 2 (va)
  return vr
}
}
func (i64) -> (i64) {
block 0 (vn: i64) {
  v1 = i64.const 1
  vn1 = i64.add vn v1
  vr = call 2 (vn1)
  vsum = i64.add vr v1
  return vsum
}
}
"#,
    );
    run_all_engines(
        &fiber_recurse,
        &[],
        |mode| RunConfig {
            mode,
            ..RunConfig::default()
        },
        |label, out| {
            assert_eq!(
                out.exit,
                ContextExit::Trapped(Trap::StackOverflow),
                "{label}"
            );
        },
    );
}

// =================================================================================================
// Stage 2b (#3201): §14 detached children, D66 lanes, import/reflection ops, animated offers,
// and live-callee serving (`svc.poll` / `svc.wait`) — cross-engine parity.
// =================================================================================================

fn run_all_engines_with_grants(
    m: &Module,
    args: &[i64],
    make_cfg: impl Fn(RunMode, bool) -> RunConfig,
    check: impl Fn(&str, &temen_runtime::RunOutput),
) {
    for mode in [RunMode::Cooperative, RunMode::Parallel] {
        let out = run_module(m, 0, args, make_cfg(mode, false)).expect("run bytecode");
        check(&format!("Bytecode({mode:?})"), &out);
    }
    #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
    {
        let out =
            run_cranelift(m, 0, args, make_cfg(RunMode::Parallel, true)).expect("run cranelift");
        check("Cranelift", &out);
    }
}

fn compile_engine(m: &Module, cranelift: bool) -> temen_runtime::Engine {
    #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
    if cranelift {
        return temen_runtime::compile_cranelift(m).expect("compile cranelift");
    }
    let _ = cranelift;
    temen_runtime::compile_bytecode(m).expect("compile bytecode")
}

#[test]
fn stage2b_children_lifecycle_module_loader_trap_isolation_and_grant() {
    use temen_ir::{errno, trap_code, SpawnRec};
    use temen_runtime::{GrantKind, InitialGrant};

    // 1. Child that returns 42 cleanly.
    let good_child = parse(
        r#"
memory 16
func () -> (i64) {
block 0 () {
  v = i64.const 42
  return v
}
}
"#,
    );
    let good_child_bytes = temen_encode::encode_module(&good_child);

    // 2. Child that traps DivByZero (must NOT trap parent — Invariant 5!).
    let trap_child = parse(
        r#"
memory 16
func () -> (i64) {
block 0 () {
  va = i64.const 10
  vb = i64.const 0
  vc = i64.div_s va vb
  return vc
}
}
"#,
    );

    // 3. Looping child (killed by parent via `Instantiator.kill`).
    let loop_child = parse(
        r#"
memory 16
func () -> (i64) {
block 0 () {
  vz = i64.const 0
  br 1 (vz)
}
block 1 (vi: i64) {
  v1 = i64.const 1
  vn = i64.add vi v1
  br 1 (vn)
}
}
"#,
    );

    // Parent embeds `good_child_bytes` at offset 8192 in its own memory, loads it via
    // `ModuleLoader.from_bytes`, checks `Module.window()`, spawns + joins it (and checks spent
    // `-EBADF`), spawns + joins `trap_child` (asserting `DIV_BY_ZERO`), spawns + kills + joins
    // `loop_child`, and spawns + detaches another `good_child`.
    let mut parent = parse(
        r#"
memory 16
func (i64) -> (i64) {
block 0 (vlen: i64) {
  vh0 = i32.const 0
  vp_inst = i64.const 16384
  vl_inst = i64.const 4
  vh_inst = call.cap 4294967295 2 (i64, i64) -> (i32) vh0 (vp_inst, vl_inst)
  vp_ld = i64.const 16400
  vl_ld = i64.const 6
  vh_ld = call.cap 4294967295 2 (i64, i64) -> (i32) vh0 (vp_ld, vl_ld)
  vp_trap = i64.const 16416
  vl_trap = i64.const 4
  vh_trap_mod = call.cap 4294967295 2 (i64, i64) -> (i32) vh0 (vp_trap, vl_trap)
  vp_loop = i64.const 16432
  vl_loop = i64.const 4
  vh_loop_mod = call.cap 4294967295 2 (i64, i64) -> (i32) vh0 (vp_loop, vl_loop)
  vp_bud = i64.const 16448
  vl_bud = i64.const 6
  vh_bud = call.cap 4294967295 2 (i64, i64) -> (i32) vh0 (vp_bud, vl_bud)

  vbytes_ptr = i64.const 20480
  vh_good_mod = call.cap 7 0 (i64, i64) -> (i32) vh_ld (vbytes_ptr, vlen)
  vwin = call.cap 8 0 () -> (i64) vh_good_mod ()

  vrec = i64.const 32768
  vpager = i32.const -1
  i32.store vrec vpager offset=4
  i32.store vrec vh_good_mod offset=8
  i32.store vrec vh_bud offset=12
  i32.store vrec vpager offset=48

  vc1 = call.cap 6 0 (i64) -> (i32) vh_inst (vrec)
  vs1, vv1 = call.cap 6 1 (i32) -> (i64, i64) vh_inst (vc1)
  vspent, vzero = call.cap 6 1 (i32) -> (i64, i64) vh_inst (vc1)

  i32.store vrec vh_trap_mod offset=8
  vc2 = call.cap 6 0 (i64) -> (i32) vh_inst (vrec)
  vs2, vv2 = call.cap 6 1 (i32) -> (i64, i64) vh_inst (vc2)

  i32.store vrec vh_loop_mod offset=8
  vc3 = call.cap 6 0 (i64) -> (i32) vh_inst (vrec)
  vh_good_64 = i64.extend_i32_s vh_good_mod
  vgn_ptr = i64.const 33000
  vgn_ch = i32.const 103
  i32.store vgn_ptr vgn_ch
  vgn_len = i64.const 1
  vgranted = call.cap 6 6 (i32, i64, i64, i64) -> (i32) vh_inst (vc3, vh_good_64, vgn_ptr, vgn_len)
  vkill = call.cap 6 4 (i32) -> (i32) vh_inst (vc3)
  vpoll3 = call.cap 6 2 (i32) -> (i32) vh_inst (vc3)
  vs3, vv3 = call.cap 6 1 (i32) -> (i64, i64) vh_inst (vc3)

  i32.store vrec vh_good_mod offset=8
  vc4 = call.cap 6 0 (i64) -> (i32) vh_inst (vrec)
  vdet = call.cap 6 3 (i32) -> (i32) vh_inst (vc4)
  vdet_poll = call.cap 6 2 (i32) -> (i32) vh_inst (vc4)

  vout = i64.const 40960
  i64.store vout vwin offset=0
  i64.store vout vs1 offset=8
  i64.store vout vv1 offset=16
  i64.store vout vspent offset=24
  i64.store vout vs2 offset=32
  vpoll3_64 = i64.extend_i32_s vpoll3
  i64.store vout vpoll3_64 offset=40
  i64.store vout vs3 offset=48
  vdet_64 = i64.extend_i32_s vdet
  i64.store vout vdet_64 offset=56
  vdet_poll_64 = i64.extend_i32_s vdet_poll
  i64.store vout vdet_poll_64 offset=64
  vgranted_64 = i64.extend_i32_s vgranted
  i64.store vout vgranted_64 offset=72
  return vv1
}
}
"#,
    );
    parent.data.push(temen_ir::Data {
        offset: 16384,
        readonly: true,
        bytes: b"inst".to_vec(),
    });
    parent.data.push(temen_ir::Data {
        offset: 16400,
        readonly: true,
        bytes: b"loader".to_vec(),
    });
    parent.data.push(temen_ir::Data {
        offset: 16416,
        readonly: true,
        bytes: b"trap".to_vec(),
    });
    parent.data.push(temen_ir::Data {
        offset: 16432,
        readonly: true,
        bytes: b"loop".to_vec(),
    });
    parent.data.push(temen_ir::Data {
        offset: 16448,
        readonly: true,
        bytes: b"budget".to_vec(),
    });
    parent.data.push(temen_ir::Data {
        offset: 20480,
        readonly: true,
        bytes: good_child_bytes.clone(),
    });
    let _ = SpawnRec::default();

    run_all_engines_with_grants(
        &parent,
        &[good_child_bytes.len() as i64],
        |mode, clif| RunConfig {
            mode,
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
                    name: "trap".into(),
                    kind: GrantKind::Module(compile_engine(&trap_child, clif)),
                },
                InitialGrant {
                    name: "loop".into(),
                    kind: GrantKind::Module(compile_engine(&loop_child, clif)),
                },
                InitialGrant {
                    name: "budget".into(),
                    kind: GrantKind::Budget(temen_kernel::BudgetId::ROOT),
                },
            ],
            ..RunConfig::default()
        },
        |label, out| {
            assert_eq!(out.exit, ContextExit::Returned(vec![42]), "{label}");
            let gm = out.memory.as_ref().expect("memory present");
            let read_i64 = |off: u64| {
                let mut b = [0u8; 8];
                gm.read_bytes(40960 + off, &mut b).unwrap();
                i64::from_le_bytes(b)
            };
            assert_eq!(read_i64(0), 16, "{label}: Module.window");
            assert_eq!(read_i64(8), 0, "{label}: good_child status");
            assert_eq!(read_i64(16), 42, "{label}: good_child value");
            assert_eq!(read_i64(24), errno::EBADF, "{label}: spent join -> -EBADF");
            assert_eq!(
                read_i64(32),
                trap_code::DIV_BY_ZERO,
                "{label}: trapped child status"
            );
            assert_eq!(read_i64(40), 2, "{label}: killed child poll == 2 (trapped)");
            assert_eq!(
                read_i64(48),
                trap_code::THREAD_FAULT,
                "{label}: killed child join status"
            );
            assert_eq!(read_i64(56), 0, "{label}: detach status");
            assert_eq!(
                read_i64(64),
                errno::EBADF,
                "{label}: poll after detach -> -EBADF"
            );
            assert!(
                read_i64(72) > 0,
                "{label}: Instantiator.grant returned positive child handle"
            );
        },
    );

    // Forged child handle traps `Trap::ThreadFault` on all engines.
    let mut forged_join = parse(
        r#"
memory 16
func () -> (i64) {
block 0 () {
  vh0 = i32.const 0
  vp = i64.const 16384
  vl = i64.const 4
  vh_inst = call.cap 4294967295 2 (i64, i64) -> (i32) vh0 (vp, vl)
  vbad = i32.const 99999
  vs, vv = call.cap 6 1 (i32) -> (i64, i64) vh_inst (vbad)
  return vs
}
}
"#,
    );
    forged_join.data.push(temen_ir::Data {
        offset: 16384,
        readonly: true,
        bytes: b"inst".to_vec(),
    });
    run_all_engines_with_grants(
        &forged_join,
        &[],
        |mode, _| RunConfig {
            mode,
            initial_grants: vec![InitialGrant {
                name: "inst".into(),
                kind: GrantKind::Instantiator,
            }],
            ..RunConfig::default()
        },
        |label, out| {
            assert_eq!(out.exit, ContextExit::Trapped(Trap::ThreadFault), "{label}");
        },
    );
}

#[test]
fn stage2b_d66_lanes_and_self_parallelism() {
    use temen_ir::errno;
    use temen_runtime::{GrantKind, InitialGrant};

    // Child blocks in `svc.wait` until killed by parent.
    let waiting_child = parse(
        r#"
memory 16
func () -> (i64) {
block 0 () {
  vh0 = i32.const 0
  vr = svc.wait vh0
  return vr
}
}
"#,
    );

    let mut parent = parse(
        r#"
memory 16
func () -> (i64) {
block 0 () {
  vh0 = i32.const 0
  vpar = call.cap 4294967295 15 () -> (i64) vh0 ()
  vp_inst = i64.const 16384
  vl_inst = i64.const 4
  vh_inst = call.cap 4294967295 2 (i64, i64) -> (i32) vh0 (vp_inst, vl_inst)
  vp_mod = i64.const 16400
  vl_mod = i64.const 4
  vh_mod = call.cap 4294967295 2 (i64, i64) -> (i32) vh0 (vp_mod, vl_mod)
  vp_bud = i64.const 16416
  vl_bud = i64.const 6
  vh_bud = call.cap 4294967295 2 (i64, i64) -> (i32) vh0 (vp_bud, vl_bud)

  vrec = i64.const 32768
  vm1 = i32.const -1
  i32.store vrec vm1 offset=4
  i32.store vrec vh_mod offset=8
  i32.store vrec vh_bud offset=12
  i32.store vrec vm1 offset=48

  ; tasks = 2: root holds task 1; child 1 takes task 2 -> succeeds!
  vc1 = call.cap 6 0 (i64) -> (i32) vh_inst (vrec)
  ; While child 1 is live, spawning child 2 must refuse with SpawnRefusal::Room (-ENOMEM = -12)!
  vc2 = call.cap 6 0 (i64) -> (i32) vh_inst (vrec)
  ; Kill & join child 1 -> releases task 2
  vk = call.cap 6 4 (i32) -> (i32) vh_inst (vc1)
  vs1, vv1 = call.cap 6 1 (i32) -> (i64, i64) vh_inst (vc1)

  vout = i64.const 40960
  i64.store vout vpar offset=0
  vc1_64 = i64.extend_i32_s vc1
  vc2_64 = i64.extend_i32_s vc2
  i64.store vout vc1_64 offset=8
  i64.store vout vc2_64 offset=16
  return vpar
}
}
"#,
    );
    parent.data.push(temen_ir::Data {
        offset: 16384,
        readonly: true,
        bytes: b"inst".to_vec(),
    });
    parent.data.push(temen_ir::Data {
        offset: 16400,
        readonly: true,
        bytes: b"wait".to_vec(),
    });
    parent.data.push(temen_ir::Data {
        offset: 16416,
        readonly: true,
        bytes: b"budget".to_vec(),
    });

    // Test on Parallel Bytecode + Cranelift: `self.parallelism` reports `lanes = 2`, and `tasks = 2`
    // refuses a second concurrent child with `SpawnRefusal::Room` (`-ENOMEM`).
    let out_par = run_module(
        &parent,
        0,
        &[],
        RunConfig {
            mode: RunMode::Parallel,
            limits: Limits {
                tasks: 2,
                lanes: 2,
                ..Limits::default()
            },
            initial_grants: vec![
                InitialGrant {
                    name: "inst".into(),
                    kind: GrantKind::Instantiator,
                },
                InitialGrant {
                    name: "wait".into(),
                    kind: GrantKind::Module(compile_engine(&waiting_child, false)),
                },
                InitialGrant {
                    name: "budget".into(),
                    kind: GrantKind::Budget(temen_kernel::BudgetId::ROOT),
                },
            ],
            ..RunConfig::default()
        },
    )
    .expect("run bytecode parallel");
    assert_eq!(out_par.exit, ContextExit::Returned(vec![2]));
    {
        let gm = out_par.memory.as_ref().unwrap();
        let mut b = [0u8; 8];
        gm.read_bytes(40960 + 8, &mut b).unwrap();
        assert!(i64::from_le_bytes(b) > 0, "first child acquired task 2");
        gm.read_bytes(40960 + 16, &mut b).unwrap();
        assert_eq!(
            i64::from_le_bytes(b),
            errno::ENOMEM,
            "second concurrent child refused with -ENOMEM (SpawnRefusal::Room) under tasks=2"
        );
    }

    #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
    {
        let out_clif = run_cranelift(
            &parent,
            0,
            &[],
            RunConfig {
                mode: RunMode::Parallel,
                limits: Limits {
                    tasks: 2,
                    lanes: 2,
                    ..Limits::default()
                },
                initial_grants: vec![
                    InitialGrant {
                        name: "inst".into(),
                        kind: GrantKind::Instantiator,
                    },
                    InitialGrant {
                        name: "wait".into(),
                        kind: GrantKind::Module(compile_engine(&waiting_child, true)),
                    },
                    InitialGrant {
                        name: "budget".into(),
                        kind: GrantKind::Budget(temen_kernel::BudgetId::ROOT),
                    },
                ],
                ..RunConfig::default()
            },
        )
        .expect("run cranelift");
        assert_eq!(out_clif.exit, ContextExit::Returned(vec![2]));
        let gm = out_clif.memory.as_ref().unwrap();
        let mut b = [0u8; 8];
        gm.read_bytes(40960 + 8, &mut b).unwrap();
        assert!(i64::from_le_bytes(b) > 0);
        gm.read_bytes(40960 + 16, &mut b).unwrap();
        assert_eq!(i64::from_le_bytes(b), errno::ENOMEM);
    }

    // D66 lane release on park (INVARIANTS #3): under `lanes = 1`, spawning a child succeeds and
    // queues; when the parent parks in `join`, it releases its lane so the child runs and returns.
    let child_42 = parse(
        r#"
memory 16
func () -> (i64) {
block 0 () {
  v = i64.const 42
  return v
}
}
"#,
    );
    let mut parent_one_lane = parse(
        r#"
memory 16
func () -> (i64) {
block 0 () {
  vh0 = i32.const 0
  vpar = call.cap 4294967295 15 () -> (i64) vh0 ()
  vp_inst = i64.const 16384
  vl_inst = i64.const 4
  vh_inst = call.cap 4294967295 2 (i64, i64) -> (i32) vh0 (vp_inst, vl_inst)
  vp_mod = i64.const 16400
  vl_mod = i64.const 3
  vh_mod = call.cap 4294967295 2 (i64, i64) -> (i32) vh0 (vp_mod, vl_mod)
  vp_bud = i64.const 16416
  vl_bud = i64.const 6
  vh_bud = call.cap 4294967295 2 (i64, i64) -> (i32) vh0 (vp_bud, vl_bud)

  vrec = i64.const 32768
  vm1 = i32.const -1
  i32.store vrec vm1 offset=4
  i32.store vrec vh_mod offset=8
  i32.store vrec vh_bud offset=12
  i32.store vrec vm1 offset=48

  vc = call.cap 6 0 (i64) -> (i32) vh_inst (vrec)
  vs, vv = call.cap 6 1 (i32) -> (i64, i64) vh_inst (vc)
  v100 = i64.const 100
  vm = i64.mul vpar v100
  vr = i64.add vm vv
  return vr
}
}
"#,
    );
    parent_one_lane.data.push(temen_ir::Data {
        offset: 16384,
        readonly: true,
        bytes: b"inst".to_vec(),
    });
    parent_one_lane.data.push(temen_ir::Data {
        offset: 16400,
        readonly: true,
        bytes: b"c42".to_vec(),
    });
    parent_one_lane.data.push(temen_ir::Data {
        offset: 16416,
        readonly: true,
        bytes: b"budget".to_vec(),
    });

    for (label, clif) in [
        ("Parallel Bytecode lanes=1", false),
        #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
        ("Cranelift lanes=1", true),
    ] {
        let cfg = RunConfig {
            mode: RunMode::Parallel,
            limits: Limits {
                lanes: 1,
                ..Limits::default()
            },
            initial_grants: vec![
                InitialGrant {
                    name: "inst".into(),
                    kind: GrantKind::Instantiator,
                },
                InitialGrant {
                    name: "c42".into(),
                    kind: GrantKind::Module(compile_engine(&child_42, clif)),
                },
                InitialGrant {
                    name: "budget".into(),
                    kind: GrantKind::Budget(temen_kernel::BudgetId::ROOT),
                },
            ],
            ..RunConfig::default()
        };
        let out = run(compile_engine(&parent_one_lane, clif), 0, &[], cfg);
        assert_eq!(out.exit, ContextExit::Returned(vec![142]), "{label}");
    }
}

#[test]
fn stage2b_import_reflection_ops_structural_subtyping_and_rebind() {
    use temen_runtime::{GrantKind, InitialGrant};

    // Provider exports a wider interface `{ alpha, beta, gamma }`!
    let wide_provider = parse(
        r#"
type 0 (i64) -> (i64)
type 1 interface { alpha: 0, beta: 0, gamma: 0 }
export 0 interface "wide" 1 { 0, 1, 2 }
func (i64) -> (i64) {
block 0 (vx: i64) {
  v1 = i64.const 100
  vr = i64.add vx v1
  return vr
}
}
func (i64) -> (i64) {
block 0 (vx: i64) {
  v2 = i64.const 200
  vr = i64.add vx v2
  return vr
}
}
func (i64) -> (i64) {
block 0 (vx: i64) {
  v3 = i64.const 300
  vr = i64.add vx v3
  return vr
}
}
"#,
    );

    // Second provider implements `{ beta }` with +1000 so we can test `import.attach` rebind!
    let alt_provider = parse(
        r#"
type 0 (i64) -> (i64)
type 1 interface { beta: 0 }
export 0 interface "alt" 1 { 0 }
func (i64) -> (i64) {
block 0 (vx: i64) {
  v1000 = i64.const 1000
  vr = i64.add vx v1000
  return vr
}
}
"#,
    );

    // Consumer imports narrow `{ beta }` (structural subtyping remap from wide's op 1!),
    // declares a `rebindable` import slot 1, and exercises all reflection ops:
    // `CallImport`, `CallImportDyn`, `ImportAttach`, `CapSelfTypeId`, `CapSelfCovers`,
    // `self.count`, `self.get`, `self.resolve`, `self.label`, `self.list`, `fuel.remaining`.
    let mut consumer = parse(
        r#"
memory 16
type 0 (i64) -> (i64)
type 1 interface { beta: 0 }
type 2 interface { missing: 0 }
import 0 interface "wide" 1
import 1 interface "dyn_slot" 1 rebindable
func () -> (i64) {
block 0 () {
  vh0 = i32.const 0
  v5 = i64.const 5

  ; 1) Bound CallImport through structural subtyping remap: wide.beta(5) = 205
  vr1 = call.import 0.beta (v5)

  ; 2) Reflection: self.resolve("alt"), self.covers(alt, 1) == 1, self.covers(alt, 2) == 0
  vp_alt = i64.const 16384
  vl_alt = i64.const 3
  vh_alt = call.cap 4294967295 2 (i64, i64) -> (i32) vh0 (vp_alt, vl_alt)
  vcov_yes = self.covers vh_alt 1
  vcov_no = self.covers vh_alt 2
  vtid = self.type_id 1

  ; 3) Dynamic call via CallImportDyn: alt.beta(5) = 1005
  vr2 = call.import.dyn 1.beta vh_alt (v5)

  ; 4) Runtime rebind via ImportAttach: attach alt to slot 1, then call.import 1.beta(5) = 1005
  vatt = import.attach 1 vh_alt
  vr3 = call.import 1.beta (v5)

  ; 5) self.count, self.label, self.list, fuel.remaining
  vcnt = call.cap 4294967295 0 () -> (i32) vh0 ()
  vbuf = i64.const 32768
  vcap = i64.const 128
  vlab_len = call.cap 4294967295 3 (i32, i64, i64) -> (i32) vh0 (vh_alt, vbuf, vcap)
  vlist_buf = i64.const 33024
  vlist_len = call.cap 4294967295 4 (i64, i64) -> (i32) vh0 (vlist_buf, vcap)
  vfuel = call.cap 4294967295 12 () -> (i64) vh0 ()

  vout = i64.const 40960
  vcov_yes_64 = i64.extend_i32_s vcov_yes
  vcov_no_64 = i64.extend_i32_s vcov_no
  vtid_64 = i64.extend_i32_s vtid
  vatt_64 = i64.extend_i32_s vatt
  vcnt_64 = i64.extend_i32_s vcnt
  vlab_64 = i64.extend_i32_s vlab_len
  vlist_64 = i64.extend_i32_s vlist_len
  i64.store vout vcov_yes_64 offset=0
  i64.store vout vcov_no_64 offset=8
  i64.store vout vtid_64 offset=16
  i64.store vout vatt_64 offset=24
  i64.store vout vcnt_64 offset=32
  i64.store vout vlab_64 offset=40
  i64.store vout vlist_64 offset=48
  i64.store vout vfuel offset=56

  vs1 = i64.add vr1 vr2
  vs2 = i64.add vs1 vr3
  return vs2
}
}
"#,
    );
    consumer.data.push(temen_ir::Data {
        offset: 16384,
        readonly: true,
        bytes: b"alt".to_vec(),
    });

    // 205 + 1005 + 1005 = 2215
    run_all_engines_with_grants(
        &consumer,
        &[],
        |mode, clif| RunConfig {
            mode,
            limits: Limits {
                fuel: 50_000,
                ..Limits::default()
            },
            initial_grants: vec![
                InitialGrant {
                    name: "wide".into(),
                    kind: GrantKind::PureOffer {
                        engine: compile_engine(&wide_provider, clif),
                        export_idx: 0,
                    },
                },
                InitialGrant {
                    name: "alt".into(),
                    kind: GrantKind::PureOffer {
                        engine: compile_engine(&alt_provider, clif),
                        export_idx: 0,
                    },
                },
            ],
            ..RunConfig::default()
        },
        |label, out| {
            assert_eq!(out.exit, ContextExit::Returned(vec![2215]), "{label}");
            let gm = out.memory.as_ref().unwrap();
            let read_i64 = |off: u64| {
                let mut b = [0u8; 8];
                gm.read_bytes(40960 + off, &mut b).unwrap();
                i64::from_le_bytes(b)
            };
            assert_eq!(read_i64(0), 1, "{label}: covers(alt, beta) == 1");
            assert_eq!(read_i64(8), 0, "{label}: covers(alt, missing) == 0");
            assert!(read_i64(16) >= 1000, "{label}: interned type_id >= 1000");
            assert_eq!(read_i64(24), 0, "{label}: import.attach == 0");
            assert_eq!(read_i64(32), 2, "{label}: self.count == 2");
            assert_eq!(read_i64(40), 3, "{label}: self.label('alt').len == 3");
            assert!(read_i64(48) > 0, "{label}: self.list wrote rows");
            assert!(
                read_i64(56) > 0 && read_i64(56) < 50_000,
                "{label}: fuel.remaining tracks burn"
            );
            let mut lab = [0u8; 3];
            gm.read_bytes(32768, &mut lab).unwrap();
            assert_eq!(&lab, b"alt", "{label}: label bytes match");
        },
    );
}

#[test]
fn stage2b_animated_offers_pure_single_threaded_fault_isolation_and_park() {
    use temen_ir::errno;
    use temen_runtime::{GrantKind, InitialGrant, OfferPolicy};

    // Stateful counter provider (persistent window, offsets >= 32768 outside NULL guard):
    //   op 0 `inc(delta) -> new_val` (atomic add at offset 32768)
    //   op 1 `fault() -> i64` (reads NULL guard at offset 0 -> MemoryFault!)
    //   op 2 `wait_then_read() -> i64` (parks on futex at 32776 until 1, then returns [32784])
    //   op 3 `wake_with(val) -> i64` (writes val at 32784, stores 1 at 32776, memory.notify)
    let provider = parse(
        r#"
memory 16
type 0 (i64) -> (i64)
type 1 () -> (i64)
type 2 interface { inc: 0, fault: 1, wait_then_read: 1, wake_with: 0 }
export 0 interface "svc" 2 { 0, 1, 2, 3 }
func (i64) -> (i64) {
block 0 (vd: i64) {
  vp = i64.const 32768
  vold = i64.atomic.rmw.add vp vd
  vnew = i64.add vold vd
  return vnew
}
}
func () -> (i64) {
block 0 () {
  v0 = i64.const 0
  vx = i64.load v0
  return vx
}
}
func () -> (i64) {
block 0 () {
  vf = i64.const 32776
  v0 = i32.const 0
  vinf = i64.const -1
  vw = i32.atomic.wait vf v0 vinf
  vp = i64.const 32784
  vval = i64.load vp
  return vval
}
}
func (i64) -> (i64) {
block 0 (vval: i64) {
  vp = i64.const 32784
  i64.store vp vval
  vf = i64.const 32776
  v1 = i32.const 1
  i32.atomic.store vf v1
  vn = atomic.notify vf v1
  vr = i64.extend_i32_s vn
  return vr
}
}
"#,
    );

    // 1. PureOffer is stateless (inc(5) returns 5 twice), while AnimatedOffer persists (5, 12)
    //    and isolates a provider MemoryFault as `-EPIPE` without killing caller!
    let client_basic = parse(
        r#"
type 0 (i64) -> (i64)
type 1 () -> (i64)
type 2 interface { inc: 0, fault: 1, wait_then_read: 1, wake_with: 0 }
import 0 interface "pure" 2
import 1 interface "anim" 2
func () -> (i64) {
block 0 () {
  v5 = i64.const 5
  v7 = i64.const 7
  vp1 = call.import 0.inc (v5)
  vp2 = call.import 0.inc (v5)
  va1 = call.import 1.inc (v5)
  va2 = call.import 1.inc (v7)
  ; Trigger hardware MemoryFault inside animated provider -> returns -EPIPE (-32), caller lives!
  vf1 = call.import 1.fault ()
  ; Subsequent call to poisoned provider also returns -EPIPE (-32)
  vf2 = call.import 1.inc (v5)
  ; Checksum: vp1(5) + vp2(5) + va1(5) + va2(12) + vf1(-32) + vf2(-32) = -37
  s1 = i64.add vp1 vp2
  s2 = i64.add s1 va1
  s3 = i64.add s2 va2
  s4 = i64.add s3 vf1
  s5 = i64.add s4 vf2
  return s5
}
}
"#,
    );
    run_all_engines_with_grants(
        &client_basic,
        &[],
        |mode, clif| RunConfig {
            mode,
            initial_grants: vec![
                InitialGrant {
                    name: "pure".into(),
                    kind: GrantKind::PureOffer {
                        engine: compile_engine(&provider, clif),
                        export_idx: 0,
                    },
                },
                InitialGrant {
                    name: "anim".into(),
                    kind: GrantKind::PassiveOffer {
                        engine: compile_engine(&provider, clif),
                        export_idx: 0,
                        policy: Some(OfferPolicy::Single),
                        limits: None,
                    },
                },
            ],
            ..RunConfig::default()
        },
        |label, out| {
            assert_eq!(out.exit, ContextExit::Returned(vec![9]), "{label}");
        },
    );

    // 2. AnimatedOffer `Single` mid-run `OfferParked` handback + fiber call (zero nested
    //    sigsetjmp on Cranelift `#3158`!):
    //    Fiber calls `anim.wait_then_read()`, parks inside provider (`OfferParked` releases `busy`!),
    //    main thread calls `anim.wake_with(777)` (admitted into the SAME Single provider!),
    //    then resumes fiber with `cont.resume.block` -> fiber receives 777!
    let client_park_handback = parse(
        r#"
memory 16
type 0 (i64) -> (i64)
type 1 () -> (i64)
type 2 interface { inc: 0, fault: 1, wait_then_read: 1, wake_with: 0 }
import 0 interface "anim" 2
func () -> (i64) {
block 0 () {
  vf = ref.func 1
  vz = i64.const 0
  vk = cont.new vf vz
  vs1, vv1 = cont.resume vk vz
  ; Fiber parked inside Single provider (`vs1 == 3`, `FIBER_PARKED`) and released `busy`!
  v777 = i64.const 777
  vwoke = call.import 0.wake_with (v777)
  vs2, vv2 = cont.resume.block vk vz
  ; Expect vs1(3) * 10000 + vs2(1) * 1000 + vv2(777) = 31777
  v10000 = i64.const 10000
  v1000 = i64.const 1000
  vs1_64 = i64.extend_i32_s vs1
  vs2_64 = i64.extend_i32_s vs2
  t1 = i64.mul vs1_64 v10000
  t2 = i64.mul vs2_64 v1000
  t3 = i64.add t1 t2
  t4 = i64.add t3 vv2
  return t4
}
}
func (i64, i64) -> (i64) {
block 0 (va: i64, vb: i64) {
  vr = call.import 0.wait_then_read ()
  return vr
}
}
"#,
    );
    run_all_engines_with_grants(
        &client_park_handback,
        &[],
        |mode, clif| RunConfig {
            mode,
            initial_grants: vec![InitialGrant {
                name: "anim".into(),
                kind: GrantKind::PassiveOffer {
                    engine: compile_engine(&provider, clif),
                    export_idx: 0,
                    policy: Some(OfferPolicy::Single),
                    limits: None,
                },
            }],
            ..RunConfig::default()
        },
        |label, out| {
            assert_eq!(out.exit, ContextExit::Returned(vec![31777]), "{label}");
        },
    );

    // 3. AnimatedOffer `Threaded` policy: 2 concurrent OS threads each call `inc(1)` 50 times ->
    //    exact atomic total = 100 on Parallel Bytecode + Cranelift!
    let client_threaded = parse(
        r#"
memory 16
type 0 (i64) -> (i64)
type 1 () -> (i64)
type 2 interface { inc: 0, fault: 1, wait_then_read: 1, wake_with: 0 }
import 0 interface "tanim" 2
func () -> (i64) {
block 0 () {
  vz = i64.const 0
  v50 = i64.const 50
  vt = thread.spawn 1 v50 vz
  vr_self = call 1 (v50, vz)
  vst, vr_peer = thread.join vt
  vfinal = call.import 0.inc (vz)
  return vfinal
}
}
func (i64, i64) -> (i64) {
block 0 (vn: i64, vu: i64) {
  vz = i64.const 0
  br 1 (vz)
}
block 1 (vi: i64) {
  vlt = i64.lt_s vi vn
  br_if vlt 2 () 3 ()
}
block 2 in 1 () {
  v1 = i64.const 1
  vx = call.import 0.inc (v1)
  vn1 = i64.add vi v1
  br 1 (vn1)
}
block 3 in 1 () {
  vz = i64.const 0
  return vz
}
}
"#,
    );
    run_all_engines_with_grants(
        &client_threaded,
        &[],
        |mode, clif| RunConfig {
            mode,
            initial_grants: vec![InitialGrant {
                name: "tanim".into(),
                kind: GrantKind::PassiveOffer {
                    engine: compile_engine(&provider, clif),
                    export_idx: 0,
                    policy: Some(OfferPolicy::Threaded),
                    limits: None,
                },
            }],
            ..RunConfig::default()
        },
        |label, out| {
            assert_eq!(out.exit, ContextExit::Returned(vec![100]), "{label}");
        },
    );

    // 4. Caller-pays fuel inside animated offer: tight fuel budget traps `OutOfFuel` on caller!
    let client_fuel = parse(
        r#"
type 0 (i64) -> (i64)
type 1 () -> (i64)
type 2 interface { inc: 0, fault: 1, wait_then_read: 1, wake_with: 0 }
import 0 interface "anim" 2
func () -> (i64) {
block 0 () {
  vz = i64.const 0
  br 1 (vz)
}
block 1 (vi: i64) {
  v1 = i64.const 1
  vx = call.import 0.inc (v1)
  vn = i64.add vi v1
  br 1 (vn)
}
}
"#,
    );
    run_all_engines_with_grants(
        &client_fuel,
        &[],
        |mode, clif| RunConfig {
            mode,
            limits: Limits {
                fuel: 50,
                ..Limits::default()
            },
            fuel_chunk: 16,
            initial_grants: vec![InitialGrant {
                name: "anim".into(),
                kind: GrantKind::PassiveOffer {
                    engine: compile_engine(&provider, clif),
                    export_idx: 0,
                    policy: Some(OfferPolicy::Single),
                    limits: None,
                },
            }],
            ..RunConfig::default()
        },
        |label, out| {
            assert_eq!(out.exit, ContextExit::Trapped(Trap::OutOfFuel), "{label}");
        },
    );
    let _ = errno::EPIPE;
}

#[test]
fn stage2b_live_callee_serving_child_offer_grant_live_reentrant_and_epipe() {
    use temen_ir::{errno, GRANT_SERVE_LIVE_TAG};
    use temen_runtime::{GrantKind, InitialGrant};

    // 1. Live server child: serves 2 requests via `svc.wait`, accumulating state in its window,
    //    then returns the accumulated sum!
    let server_child = parse(
        r#"
memory 16
type 0 (i64) -> (i64)
type 1 interface { add: 0 }
export 0 interface "calc" 1 { 1 }
func () -> (i64) {
block 0 () {
  vz = i64.const 0
  br 1(vz)
}
block 1 (vdone: i64) {
  vh0 = i32.const 0
  vn = svc.wait vh0
  vnext = i64.add vdone vn
  v2 = i64.const 2
  vmore = i64.lt_s vnext v2
  br_if vmore 1(vnext) 2()
}
block 2 () {
  vp = i64.const 32768
  vsum = i64.load vp
  return vsum
}
}
func (i64) -> (i64) {
block 0 (vx: i64) {
  vp = i64.const 32768
  vold = i64.load vp
  vnew = i64.add vold vx
  i64.store vp vnew
  return vnew
}
}
"#,
    );

    // Parent spawns `server_child`, calls `Instantiator.child_offer(child, 0)`, invokes `add(10)`
    // and `add(32)` via `CallImportDyn`, then calls `add(99)` AFTER server exits (observing
    // `-EPIPE` death-is-revocation!), and also performs a re-entrant self-call via `export.handle 0`
    // (`#2742` / `#2842`)!
    let mut parent_calls_child = parse(
        r#"
memory 16
type 0 (i64) -> (i64)
type 1 interface { add: 0 }
export 0 interface "self_calc" 1 { 1 }
func () -> (i64) {
block 0 () {
  vh0 = i32.const 0
  vp_inst = i64.const 16384
  vl_inst = i64.const 4
  vh_inst = call.cap 4294967295 2 (i64, i64) -> (i32) vh0 (vp_inst, vl_inst)
  vp_srv = i64.const 16400
  vl_srv = i64.const 3
  vh_srv_mod = call.cap 4294967295 2 (i64, i64) -> (i32) vh0 (vp_srv, vl_srv)
  vp_bud = i64.const 16416
  vl_bud = i64.const 6
  vh_bud = call.cap 4294967295 2 (i64, i64) -> (i32) vh0 (vp_bud, vl_bud)

  ; Re-entrant self-call via `export.handle 0` (#2742 / #2842): must NOT deadlock!
  vh_self = export.handle 0
  v7 = i64.const 7
  vself_res = call.import.dyn 1.add vh_self (v7)

  ; Spawn live server child
  vrec = i64.const 32768
  vm1 = i32.const -1
  i32.store vrec vm1 offset=4
  i32.store vrec vh_srv_mod offset=8
  i32.store vrec vh_bud offset=12
  i32.store vrec vm1 offset=48
  vc = call.cap 6 0 (i64) -> (i32) vh_inst (vrec)

  ; Mint live-callee offer via `Instantiator.child_offer(vc, 0)` (op 14)
  vz = i64.const 0
  vh_live = call.cap 6 5 (i32, i64) -> (i32) vh_inst (vc, vz)

  ; Call live child twice: add(10) -> 10, add(32) -> 42
  v10 = i64.const 10
  v32 = i64.const 32
  vr1 = call.import.dyn 1.add vh_live (v10)
  vr2 = call.import.dyn 1.add vh_live (v32)

  ; Join child -> (0, 42)
  vst, vchild_ret = call.cap 6 1 (i32) -> (i64, i64) vh_inst (vc)

  ; Call dead server's live offer -> `-EBADF` (-9) (death-is-revocation!)
  v99 = i64.const 99
  vr_dead = call.import.dyn 1.add vh_live (v99)

  ; Checksum: vself_res(700) + vr1(10) + vr2(42) + vchild_ret(42) + vr_dead(-9) = 785
  s1 = i64.add vself_res vr1
  s2 = i64.add s1 vr2
  s3 = i64.add s2 vchild_ret
  s4 = i64.add s3 vr_dead
  return s4
}
}
func (i64) -> (i64) {
block 0 (vx: i64) {
  v100 = i64.const 100
  vr = i64.mul vx v100
  return vr
}
}
"#,
    );
    parent_calls_child.data.push(temen_ir::Data {
        offset: 16384,
        readonly: true,
        bytes: b"inst".to_vec(),
    });
    parent_calls_child.data.push(temen_ir::Data {
        offset: 16400,
        readonly: true,
        bytes: b"srv".to_vec(),
    });
    parent_calls_child.data.push(temen_ir::Data {
        offset: 16416,
        readonly: true,
        bytes: b"budget".to_vec(),
    });

    run_all_engines_with_grants(
        &parent_calls_child,
        &[],
        |mode, clif| RunConfig {
            mode,
            initial_grants: vec![
                InitialGrant {
                    name: "inst".into(),
                    kind: GrantKind::Instantiator,
                },
                InitialGrant {
                    name: "srv".into(),
                    kind: GrantKind::Module(compile_engine(&server_child, clif)),
                },
                InitialGrant {
                    name: "budget".into(),
                    kind: GrantKind::Budget(temen_kernel::BudgetId::ROOT),
                },
            ],
            ..RunConfig::default()
        },
        |label, out| {
            assert_eq!(out.exit, ContextExit::Returned(vec![785]), "{label}");
        },
    );

    // 2. Child calls parent via `GRANT_SERVE_LIVE_TAG | 0` in `SpawnRec` while parent serves
    //    from a `GuestFiber` (`svc.wait` parking non-blockingly in a fiber -> `FIBER_PARKED`!)
    let client_child = parse(
        r#"
memory 16
type 0 (i64) -> (i64)
type 1 interface { dbl: 0 }
import 0 interface "host_svc" 1
func () -> (i64) {
block 0 () {
  v21 = i64.const 21
  vr = call.import 0.dbl (v21)
  return vr
}
}
"#,
    );

    let mut parent_serves_child = parse(
        r#"
memory 16
type 0 (i64) -> (i64)
type 1 interface { dbl: 0 }
export 0 interface "host_svc" 1 { 2 }
func () -> (i64) {
block 0 () {
  vh0 = i32.const 0
  vp_inst = i64.const 16384
  vl_inst = i64.const 4
  vh_inst = call.cap 4294967295 2 (i64, i64) -> (i32) vh0 (vp_inst, vl_inst)
  vp_cli = i64.const 16400
  vl_cli = i64.const 3
  vh_cli_mod = call.cap 4294967295 2 (i64, i64) -> (i32) vh0 (vp_cli, vl_cli)
  vp_bud = i64.const 16432
  vl_bud = i64.const 6
  vh_bud = call.cap 4294967295 2 (i64, i64) -> (i32) vh0 (vp_bud, vl_bud)

  ; Build 16-byte grant record at 36864: { name_off: 16416 ("host_svc"), name_len: 8, handle: GRANT_SERVE_LIVE_TAG | 0, pad: 0 }
  vg = i64.const 36864
  vnoff = i32.const 16416
  vnlen = i32.const 8
  vtag = i32.const -2147483648
  i32.store vg vnoff offset=0
  i32.store vg vnlen offset=4
  i32.store vg vtag offset=8

  ; Build SpawnRec at 32768 with grants_ptr=36864, grants_n=1
  vrec = i64.const 32768
  vm1 = i32.const -1
  v1 = i64.const 1
  i32.store vrec vm1 offset=4
  i32.store vrec vh_cli_mod offset=8
  i32.store vrec vh_bud offset=12
  i64.store vrec vg offset=16
  i64.store vrec v1 offset=24
  i32.store vrec vm1 offset=48

  ; Spawn client child
  vc = call.cap 6 0 (i64) -> (i32) vh_inst (vrec)

  ; Serve the child's request inside a GuestFiber (`cont.resume.block` drives `svc.wait`)!
  vf = ref.func 1
  vz = i64.const 0
  vk = cont.new vf vz
  vfs, vfv = cont.resume.block vk vz

  ; Join child -> expect (0, 42)
  vst, vret = call.cap 6 1 (i32) -> (i64, i64) vh_inst (vc)
  return vret
}
}
func (i64, i64) -> (i64) {
block 0 (va: i64, vb: i64) {
  vh0 = i32.const 0
  vs = svc.wait vh0
  return vs
}
}
func (i64) -> (i64) {
block 0 (vx: i64) {
  v2 = i64.const 2
  vr = i64.mul vx v2
  return vr
}
}
"#,
    );
    assert_eq!(GRANT_SERVE_LIVE_TAG, 0x8000_0000);
    parent_serves_child.data.push(temen_ir::Data {
        offset: 16384,
        readonly: true,
        bytes: b"inst".to_vec(),
    });
    parent_serves_child.data.push(temen_ir::Data {
        offset: 16400,
        readonly: true,
        bytes: b"cli".to_vec(),
    });
    parent_serves_child.data.push(temen_ir::Data {
        offset: 16416,
        readonly: true,
        bytes: b"host_svc".to_vec(),
    });
    parent_serves_child.data.push(temen_ir::Data {
        offset: 16432,
        readonly: true,
        bytes: b"budget".to_vec(),
    });

    run_all_engines_with_grants(
        &parent_serves_child,
        &[],
        |mode, clif| RunConfig {
            mode,
            initial_grants: vec![
                InitialGrant {
                    name: "inst".into(),
                    kind: GrantKind::Instantiator,
                },
                InitialGrant {
                    name: "cli".into(),
                    kind: GrantKind::Module(compile_engine(&client_child, clif)),
                },
                InitialGrant {
                    name: "budget".into(),
                    kind: GrantKind::Budget(temen_kernel::BudgetId::ROOT),
                },
            ],
            ..RunConfig::default()
        },
        |label, out| {
            assert_eq!(out.exit, ContextExit::Returned(vec![42]), "{label}");
        },
    );
    let _ = errno::EPIPE;
}

struct BarrierCap {
    entered: AtomicBool,
    release: AtomicBool,
}

impl CapHandler for BarrierCap {
    fn call(
        &self,
        _domain: DomainId,
        _ctx: ContextId,
        _handle: i32,
        _type_id: u32,
        op: u32,
        _args: &[i64],
        _mem: Option<&dyn GuestMem>,
    ) -> CapOutcome {
        match op {
            // op 0: signal entered & spin-wait until released (keeps Single provider `busy == true`)
            0 => {
                self.entered.store(true, Ordering::Release);
                while !self.release.load(Ordering::Acquire) {
                    std::thread::yield_now();
                }
                CapOutcome::Ready(vec![1])
            }
            // op 1: wait until thread 1 has entered provider
            1 => {
                while !self.entered.load(Ordering::Acquire) {
                    std::thread::yield_now();
                }
                CapOutcome::Ready(vec![1])
            }
            // op 2: release thread 1
            2 => {
                self.release.store(true, Ordering::Release);
                CapOutcome::Ready(vec![1])
            }
            _ => CapOutcome::Trap(Trap::CapFault),
        }
    }
}

#[test]
fn stage2b_single_busy_eagain_budget_cap_svc_poll_and_server_trap_epipe() {
    use temen_ir::errno;
    use temen_kernel::BudgetId;
    use temen_runtime::{GrantKind, InitialGrant, OfferPolicy};

    // 1. Deterministic `OfferPolicy::Single` try-enter `-EAGAIN`:
    //    Thread 1 enters Single provider op 0 (`hold()`), signals BarrierCap op 0 while holding
    //    `busy == true`; main thread waits on BarrierCap op 1, calls `ping()` -> MUST observe
    //    `-EAGAIN` (-11), releases Thread 1, joins Thread 1, then calls `ping()` -> 99!
    let busy_provider = parse(
        r#"
type 0 () -> (i64)
type 1 interface { hold: 0, ping: 0 }
export 0 interface "busy" 1 { 0, 1 }
func () -> (i64) {
block 0 () {
  vh0 = i32.const 0
  vr = call.cap 77 0 () -> (i64) vh0 ()
  return vr
}
}
func () -> (i64) {
block 0 () {
  v99 = i64.const 99
  return v99
}
}
"#,
    );
    let busy_client = parse(
        r#"
memory 16
type 0 () -> (i64)
type 1 interface { hold: 0, ping: 0 }
import 0 interface "busy" 1
func () -> (i64) {
block 0 () {
  vh0 = i32.const 0
  vz = i64.const 0
  vt = thread.spawn 1 vz vz
  vw = call.cap 77 1 () -> (i64) vh0 ()
  veagain = call.import 0.ping ()
  vrel = call.cap 77 2 () -> (i64) vh0 ()
  vst, vtr = thread.join vt
  vok = call.import 0.ping ()
  ; Expect veagain(-11) * 1000 + vok(99) = -10901
  v1000 = i64.const 1000
  tp = i64.mul veagain v1000
  ts = i64.add tp vok
  return ts
}
}
func (i64, i64) -> (i64) {
block 0 (va: i64, vb: i64) {
  vr = call.import 0.hold ()
  return vr
}
}
"#,
    );
    // Run on Parallel Bytecode + Cranelift (true concurrent OS threads).
    {
        let barrier = Arc::new(BarrierCap {
            entered: AtomicBool::new(false),
            release: AtomicBool::new(false),
        });
        let out = run_module(
            &busy_client,
            0,
            &[],
            RunConfig {
                mode: RunMode::Parallel,
                caps: barrier,
                initial_grants: vec![InitialGrant {
                    name: "busy".into(),
                    kind: GrantKind::PassiveOffer {
                        engine: compile_engine(&busy_provider, false),
                        export_idx: 0,
                        policy: Some(OfferPolicy::Single),
                        limits: None,
                    },
                }],
                ..RunConfig::default()
            },
        )
        .expect("run bytecode parallel");
        assert_eq!(out.exit, ContextExit::Returned(vec![-10901]));
    }
    #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
    {
        let barrier = Arc::new(BarrierCap {
            entered: AtomicBool::new(false),
            release: AtomicBool::new(false),
        });
        let out = run_cranelift(
            &busy_client,
            0,
            &[],
            RunConfig {
                mode: RunMode::Parallel,
                caps: barrier,
                initial_grants: vec![InitialGrant {
                    name: "busy".into(),
                    kind: GrantKind::PassiveOffer {
                        engine: compile_engine(&busy_provider, true),
                        export_idx: 0,
                        policy: Some(OfferPolicy::Single),
                        limits: None,
                    },
                }],
                ..RunConfig::default()
            },
        )
        .expect("run cranelift");
        assert_eq!(out.exit, ContextExit::Returned(vec![-10901]));
    }

    // 2. Budget cap (`split`, `read`, `transfer`, `close` -> spent `-EBADF`), `svc.poll` when
    //    empty (`0`), and live server trapping inside ServeHandler -> client observes `-EPIPE`
    //    without dying!
    let trapping_server = parse(
        r#"
memory 16
type 0 (i64) -> (i64)
type 1 interface { boom: 0 }
export 0 interface "srv" 1 { 1 }
func () -> (i64) {
block 0 () {
  vh0 = i32.const 0
  vs = svc.wait vh0
  return vs
}
}
func (i64) -> (i64) {
block 0 (vx: i64) {
  vz = i64.const 0
  vr = i64.div_s vx vz
  return vr
}
}
"#,
    );

    let mut host_prog = parse(
        r#"
memory 16
type 0 (i64) -> (i64)
type 1 interface { boom: 0 }
func () -> (i64) {
block 0 () {
  vh0 = i32.const 0
  ; svc.wait(0) when inbox empty -> 0
  vzero_t = i64.const 0
  vpoll_empty = svc.wait vh0 (vzero_t)

  vp_inst = i64.const 16384
  vl_inst = i64.const 4
  vh_inst = call.cap 4294967295 2 (i64, i64) -> (i32) vh0 (vp_inst, vl_inst)
  vp_bud = i64.const 16400
  vl_bud = i64.const 6
  vh_bud = call.cap 4294967295 2 (i64, i64) -> (i32) vh0 (vp_bud, vl_bud)
  vp_srv = i64.const 16416
  vl_srv = i64.const 3
  vh_srv = call.cap 4294967295 2 (i64, i64) -> (i32) vh0 (vp_srv, vl_srv)

  ; Budget.split(fuel=1000, mem=1048576, tasks=4) -> sub handle
  vf1000 = i64.const 1000
  vm1m = i64.const 1048576
  vt4 = i64.const 4
  vh_sub = call.cap 10 0 (i64, i64, i64) -> (i32) vh_bud (vf1000, vm1m, vt4)
  ; Budget.read(field=0 fuel) -> 1000
  v0 = i64.const 0
  vr_fuel1 = call.cap 10 1 (i64) -> (i64) vh_sub (v0)
  ; Budget.transfer(sub, fuel=2500, mem=1048576, tasks=4) -> 0
  vsub64 = i64.extend_i32_s vh_sub
  vf2500 = i64.const 2500
  vtr = call.cap 10 2 (i64, i64, i64, i64) -> (i64) vh_bud (vsub64, vf2500, vm1m, vt4)
  vr_fuel2 = call.cap 10 1 (i64) -> (i64) vh_sub (v0)
  ; Budget.close(sub) -> 0, then read(sub) -> -EBADF (-9)
  vcls = call.cap 10 3 () -> (i64) vh_sub ()
  vr_spent = call.cap 10 1 (i64) -> (i64) vh_sub (v0)

  ; Spawn trapping_server, call boom(1) -> server traps DivByZero inside ServeHandler,
  ; caller cleanly receives -EPIPE (-32) without dying!
  vrec = i64.const 32768
  vm1 = i32.const -1
  i32.store vrec vm1 offset=4
  i32.store vrec vh_srv offset=8
  i32.store vrec vh_bud offset=12
  i32.store vrec vm1 offset=48
  vc = call.cap 6 0 (i64) -> (i32) vh_inst (vrec)
  vh_live = call.cap 6 5 (i32, i64) -> (i32) vh_inst (vc, v0)
  v1 = i64.const 1
  vboom = call.import.dyn 1.boom vh_live (v1)
  vst, vjv = call.cap 6 1 (i32) -> (i64, i64) vh_inst (vc)

  ; Checksum: vpoll_empty(0) + vr_fuel1(1000) + vr_fuel2(3500) + vr_spent(-9) + vboom(-9) = 4482
  s1 = i64.add vpoll_empty vr_fuel1
  s2 = i64.add s1 vr_fuel2
  s3 = i64.add s2 vr_spent
  s4 = i64.add s3 vboom
  return s4
}
}
"#,
    );
    host_prog.data.push(temen_ir::Data {
        offset: 16384,
        readonly: true,
        bytes: b"inst".to_vec(),
    });
    host_prog.data.push(temen_ir::Data {
        offset: 16400,
        readonly: true,
        bytes: b"budget".to_vec(),
    });
    host_prog.data.push(temen_ir::Data {
        offset: 16416,
        readonly: true,
        bytes: b"srv".to_vec(),
    });

    run_all_engines_with_grants(
        &host_prog,
        &[],
        |mode, clif| RunConfig {
            mode,
            initial_grants: vec![
                InitialGrant {
                    name: "inst".into(),
                    kind: GrantKind::Instantiator,
                },
                InitialGrant {
                    name: "budget".into(),
                    kind: GrantKind::Budget(BudgetId::ROOT),
                },
                InitialGrant {
                    name: "srv".into(),
                    kind: GrantKind::Module(compile_engine(&trapping_server, clif)),
                },
            ],
            ..RunConfig::default()
        },
        |label, out| {
            assert_eq!(out.exit, ContextExit::Returned(vec![4482]), "{label}");
        },
    );
    let _ = errno::EPIPE;
}

// ---- Stage 2c (`#3202`): LifecycleHooks, DomainControl, interrupted parks, process ops ----------

#[test]
fn stage2c_wakeable_pause_gate_and_killed_vs_out_of_fuel() {
    use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
    use std::sync::{Arc, Mutex};
    use temen_kernel::{DomainControl, DomainId, LifecycleHooks, Trap, WakeReason};
    use temen_runtime::{CapHandler, CapResult, GrantKind, InitialGrant};

    struct PauseCap {
        ctl: Arc<Mutex<Option<DomainControl>>>,
        paused_once: AtomicBool,
        kill_mode: bool,
        ticks: AtomicU32,
    }

    impl CapHandler for PauseCap {
        fn call(
            &self,
            _domain: DomainId,
            _ctx: ContextId,
            _handle: i32,
            _type_id: u32,
            op: u32,
            _args: &[i64],
            _mem: Option<&dyn temen_kernel::GuestMem>,
        ) -> CapOutcome {
            match op {
                // op 0: trigger pause (and spawn external unpauser) or kill
                0 => {
                    let ctl = self.ctl.lock().unwrap().clone().expect("ctl installed");
                    if self.kill_mode {
                        ctl.kill();
                    } else if !self.paused_once.swap(true, Ordering::AcqRel) {
                        ctl.set_paused(true);
                        let ctl2 = ctl.clone();
                        std::thread::spawn(move || {
                            // Unpause from an external host thread; Carrier wakes via Condvar/doorbell.
                            ctl2.set_paused(false);
                        });
                    }
                    CapOutcome::Ready(vec![1])
                }
                // op 1: bump tick counter after resume
                1 => {
                    let v = self.ticks.fetch_add(1, Ordering::AcqRel) + 1;
                    CapOutcome::Ready(vec![i64::from(v)])
                }
                _ => CapOutcome::Trap(Trap::CapFault),
            }
        }
    }

    // Guest calls cap op 0 (triggers pause or kill), runs a small loop so poll safepoint fires,
    // then calls cap op 1 and returns 78.
    let prog = parse(
        r#"
memory 16
func () -> (i64) {
block 0 () {
  vh = i32.const 1048576
  v0 = call.cap 100 0 () -> (i64) vh ()
  vi0 = i64.const 0
  br 1 (vi0)
}
block 1 (vi: i64) {
  v1 = i64.const 1
  vlim = i64.const 20
  vn = i64.add vi v1
  vc = i64.lt_s vn vlim
  br_if vc 1 (vn) 2 ()
}
block 2 () {
  vh = i32.const 1048576
  vt = call.cap 100 1 () -> (i64) vh ()
  v77 = i64.const 77
  vr = i64.add v77 vt
  return vr
}
}
"#,
    );

    // Part A: real wakeable pause gate resumes cleanly and returns 78 on every engine.
    run_all_engines_with_grants(
        &prog,
        &[],
        |mode, _clif| {
            let ctl_slot: Arc<Mutex<Option<DomainControl>>> = Arc::new(Mutex::new(None));
            let ctl_cb = Arc::clone(&ctl_slot);
            let caps = Arc::new(PauseCap {
                ctl: ctl_slot,
                paused_once: AtomicBool::new(false),
                kill_mode: false,
                ticks: AtomicU32::new(0),
            });
            RunConfig {
                mode,
                external_wake: true,
                caps,
                initial_grants: vec![InitialGrant {
                    name: "ctrl".into(),
                    kind: GrantKind::Host {
                        type_id: 100,
                        inner_handle: 0,
                    },
                }],
                on_domain_created: Some(Arc::new(move |_, ctl| {
                    *ctl_cb.lock().unwrap() = Some(ctl);
                })),
                ..RunConfig::default()
            }
        },
        |label, out| {
            assert_eq!(out.exit, ContextExit::Returned(vec![78]), "{label}");
        },
    );

    // Part B: `DomainControl::kill()` yields `Trap::Killed` (distinct from `Trap::OutOfFuel`)
    // AND delivers `Trap::Killed` to `LifecycleHooks::on_domain_exit`!
    struct ExitRecorder(Arc<Mutex<Option<ContextExit>>>);
    impl LifecycleHooks for ExitRecorder {
        fn on_domain_exit(&self, _domain: DomainId, exit: &ContextExit) {
            *self.0.lock().unwrap() = Some(exit.clone());
        }
    }

    let modes: Vec<(&str, RunMode, bool)> = {
        #[allow(unused_mut)]
        let mut v = vec![
            ("bc-coop", RunMode::Cooperative, false),
            ("bc-par", RunMode::Parallel, false),
        ];
        #[cfg(feature = "cranelift")]
        v.push(("cranelift", RunMode::Parallel, true));
        v
    };
    for (label, mode, clif) in modes {
        let ctl_slot: Arc<Mutex<Option<DomainControl>>> = Arc::new(Mutex::new(None));
        let ctl_cb = Arc::clone(&ctl_slot);
        let observed_exit: Arc<Mutex<Option<ContextExit>>> = Arc::new(Mutex::new(None));
        let caps = Arc::new(PauseCap {
            ctl: ctl_slot,
            paused_once: AtomicBool::new(false),
            kill_mode: true,
            ticks: AtomicU32::new(0),
        });
        let cfg = RunConfig {
            mode,
            caps,
            hooks: Arc::new(ExitRecorder(Arc::clone(&observed_exit))),
            initial_grants: vec![InitialGrant {
                name: "ctrl".into(),
                kind: GrantKind::Host {
                    type_id: 100,
                    inner_handle: 0,
                },
            }],
            on_domain_created: Some(Arc::new(move |_, ctl| {
                *ctl_cb.lock().unwrap() = Some(ctl);
            })),
            ..RunConfig::default()
        };
        let out = run(compile_engine(&prog, clif), 0, &[], cfg);
        assert_eq!(
            out.exit,
            ContextExit::Trapped(Trap::Killed),
            "{label}: kill() must produce Trap::Killed, not OutOfFuel"
        );
        assert_eq!(
            *observed_exit.lock().unwrap(),
            Some(ContextExit::Trapped(Trap::Killed)),
            "{label}: on_domain_exit must observe Trap::Killed"
        );
    }
    let _ = (
        CapResult::Kernel(CapOutcome::Ready(vec![])),
        WakeReason::Ready,
    );
}

#[test]
fn stage2c_upcall_injection_nesting_cap_and_longjmp_unwind() {
    use std::sync::atomic::{AtomicU32, Ordering};
    use std::sync::{Arc, Mutex};
    use temen_kernel::{DomainControl, DomainId, LifecycleHooks, Trap, MAX_SIG_HANDLER_NEST};
    use temen_runtime::{CapHandler, GrantKind, InitialGrant};

    struct SigHooks {
        queue: Mutex<Vec<(u32, i64, u64)>>,
        active: AtomicU32,
        max_depth: AtomicU32,
        finished: AtomicU32,
    }

    impl LifecycleHooks for SigHooks {
        fn take_upcall(&self, _domain: DomainId) -> Option<(u32, i64, u64)> {
            let up = self.queue.lock().unwrap().pop()?;
            let cur = self.active.fetch_add(1, Ordering::AcqRel) + 1;
            self.max_depth.fetch_max(cur, Ordering::AcqRel);
            Some(up)
        }

        fn upcall_finished(&self, _domain: DomainId) {
            self.active.fetch_sub(1, Ordering::AcqRel);
            self.finished.fetch_add(1, Ordering::AcqRel);
        }
    }

    struct ArmCap {
        ctl: Arc<Mutex<Option<DomainControl>>>,
        hooks: Arc<SigHooks>,
    }

    impl CapHandler for ArmCap {
        fn call(
            &self,
            _domain: DomainId,
            _ctx: ContextId,
            _handle: i32,
            _type_id: u32,
            op: u32,
            args: &[i64],
            _mem: Option<&dyn temen_kernel::GuestMem>,
        ) -> CapOutcome {
            match op {
                // op 0: enqueue upcall(func_idx, arg, alt_sp) and arm PollFlags::UPCALL
                0 => {
                    let func_idx = args[0] as u32;
                    let arg = args[1];
                    let sp = args[2] as u64;
                    self.hooks.queue.lock().unwrap().push((func_idx, arg, sp));
                    self.ctl.lock().unwrap().as_ref().unwrap().arm_upcall();
                    CapOutcome::Ready(vec![0])
                }
                // op 1: enqueue `count` upcalls atomically and arm PollFlags::UPCALL once
                1 => {
                    let func_idx = args[0] as u32;
                    let count = args[1].max(0) as usize;
                    let sp = args[2] as u64;
                    {
                        let mut q = self.hooks.queue.lock().unwrap();
                        for i in 0..count {
                            q.push((func_idx, i as i64, sp));
                        }
                    }
                    self.ctl.lock().unwrap().as_ref().unwrap().arm_upcall();
                    CapOutcome::Ready(vec![0])
                }
                _ => CapOutcome::Trap(Trap::CapFault),
            }
        }
    }

    // Func 0:
    //   Phase 1: arms upcall(1, arg=10, sp=49152) -> handler runs normally, stores 10 at [32768],
    //            returns cleanly -> `upcall_finished` fires once.
    //   Phase 2: setjmp at [32800], arms upcall(1, arg=2, sp=49152) -> handler executes
    //            `longjmp(32800, 99)` -> `upcall_finished` fires on unwind!
    //   Phase 3: atomically queues 18 upcalls on func 2 (which loops to hit safepoint)
    //            -> `MAX_SIG_HANDLER_NEST` (16) caps active nesting without clearing UPCALL!
    let prog = parse(
        r#"
memory 16
func () -> (i64) {
block 0 () {
  vh = i32.const 1048576
  vf1 = i64.const 1
  va10 = i64.const 10
  vsp = i64.const 49152
  vr0 = call.cap 100 0 (i64, i64, i64) -> (i64) vh (vf1, va10, vsp)
  v0 = i64.const 0
  br 1 (v0)
}
block 1 (vi: i64) {
  v1 = i64.const 1
  v4 = i64.const 4
  vn = i64.add vi v1
  vc = i64.lt_s vn v4
  br_if vc 1 (vn) 2 ()
}
block 2 () {
  vjb = i64.const 32800
  vsj = setjmp vjb
  vzero = i32.const 0
  vis0 = i32.eq vsj vzero
  br_if vis0 3 () 5 (vsj)
}
block 3 () {
  vh = i32.const 1048576
  vf1 = i64.const 1
  va2 = i64.const 2
  vsp = i64.const 49152
  vr1 = call.cap 100 0 (i64, i64, i64) -> (i64) vh (vf1, va2, vsp)
  v0b = i64.const 0
  br 4 (v0b)
}
block 4 (vj: i64) {
  v1b = i64.const 1
  vn2 = i64.add vj v1b
  vlim = i64.const 100
  vzero = i32.const 0
  vc2 = i64.lt_s vn2 vlim
  br_if vc2 4 (vn2) 5 (vzero)
}
block 5 (vland: i32) {
  vh = i32.const 1048576
  vf2 = i64.const 2
  v18 = i64.const 18
  vsp = i64.const 49152
  vrk = call.cap 100 1 (i64, i64, i64) -> (i64) vh (vf2, v18, vsp)
  v0d = i64.const 0
  br 6 (v0d, vland)
}
block 6 (vm: i64, vland: i32) {
  v1d = i64.const 1
  v10 = i64.const 10
  vnm = i64.add vm v1d
  vcm = i64.lt_s vnm v10
  br_if vcm 6 (vnm, vland) 7 (vland)
}
block 7 (vland: i32) {
  vp1 = i64.const 32768
  vgot10 = i64.load vp1
  vland64 = i64.extend_i32_s vland
  vp3 = i64.const 32784
  vnest_cnt = i64.load vp3
  v1000 = i64.const 1000
  v100 = i64.const 100
  t1 = i64.mul vgot10 v1000
  t2 = i64.mul vland64 v100
  t3 = i64.add t1 t2
  t4 = i64.add t3 vnest_cnt
  return t4
}
}
func (i64, i32) -> () {
block 0 (vsp: i64, vsig: i32) {
  v2 = i32.const 2
  vis2 = i32.eq vsig v2
  br_if vis2 1 () 2 (vsig)
}
block 1 () {
  vjb = i64.const 32800
  v99 = i32.const 99
  longjmp vjb v99
}
block 2 (vsig: i32) {
  vp = i64.const 32768
  vs64 = i64.extend_i32_s vsig
  i64.store vp vs64
  return
}
}
func (i64, i32) -> () {
block 0 (vsp: i64, vsig: i32) {
  vp = i64.const 32784
  v1 = i64.const 1
  vold = i64.atomic.rmw.add vp v1
  v0 = i64.const 0
  br 1 (v0)
}
block 1 (vi: i64) {
  v1b = i64.const 1
  v3 = i64.const 3
  vn = i64.add vi v1b
  vc = i64.lt_s vn v3
  br_if vc 1 (vn) 2 ()
}
block 2 () {
  return
}
}
"#,
    );

    let modes: Vec<(&str, RunMode, bool)> = {
        #[allow(unused_mut)]
        let mut v = vec![
            ("bc-coop", RunMode::Cooperative, false),
            ("bc-par", RunMode::Parallel, false),
        ];
        #[cfg(all(feature = "cranelift", unix))]
        v.push(("cranelift", RunMode::Parallel, true));
        v
    };
    #[cfg(all(feature = "cranelift", not(unix), not(target_family = "wasm")))]
    assert!(
        temen_runtime::compile_cranelift(&prog).is_err(),
        "non-unix Cranelift should fail closed on setjmp"
    );
    for (label, mode, clif) in modes {
        let ctl_slot: Arc<Mutex<Option<DomainControl>>> = Arc::new(Mutex::new(None));
        let ctl_cb = Arc::clone(&ctl_slot);
        let hooks = Arc::new(SigHooks {
            queue: Mutex::new(Vec::new()),
            active: AtomicU32::new(0),
            max_depth: AtomicU32::new(0),
            finished: AtomicU32::new(0),
        });
        let caps = Arc::new(ArmCap {
            ctl: ctl_slot,
            hooks: Arc::clone(&hooks),
        });
        let cfg = RunConfig {
            mode,
            hooks: Arc::clone(&hooks) as Arc<dyn LifecycleHooks>,
            caps,
            initial_grants: vec![InitialGrant {
                name: "sig".into(),
                kind: GrantKind::Host {
                    type_id: 100,
                    inner_handle: 0,
                },
            }],
            on_domain_created: Some(Arc::new(move |_, ctl| {
                *ctl_cb.lock().unwrap() = Some(ctl);
            })),
            ..RunConfig::default()
        };
        let out = run(compile_engine(&prog, clif), 0, &[], cfg);
        assert_eq!(out.exit, ContextExit::Returned(vec![19918]), "{label}");
        assert_eq!(
            hooks.active.load(Ordering::Acquire),
            0,
            "{label}: active balanced to 0"
        );
        assert_eq!(
            hooks.finished.load(Ordering::Acquire),
            20,
            "{label}: all 20 upcalls (normal + longjmp + 18 nested) called upcall_finished"
        );
        assert!(
            hooks.max_depth.load(Ordering::Acquire) as usize <= MAX_SIG_HANDLER_NEST,
            "{label}: max_depth {} exceeded MAX_SIG_HANDLER_NEST ({MAX_SIG_HANDLER_NEST})",
            hooks.max_depth.load(Ordering::Acquire)
        );
        assert_eq!(
            hooks.max_depth.load(Ordering::Acquire) as usize,
            MAX_SIG_HANDLER_NEST,
            "{label}: nesting cap reached exactly MAX_SIG_HANDLER_NEST ({MAX_SIG_HANDLER_NEST})"
        );
    }
}

#[test]
fn stage2c_interrupted_park_eintr_sa_restart_and_longjmp() {
    use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
    use std::sync::{Arc, Mutex};
    use temen_ir::errno;
    use temen_kernel::{DomainControl, DomainId, LifecycleHooks, Trap, WaitKey, WaitableId};
    use temen_runtime::{CapHandler, GrantKind, InitialGrant};

    const PARK_WAITABLE: WaitableId = WaitableId(777);

    struct ParkHooks {
        restart: AtomicBool,
        queued: Mutex<Option<(u32, i64, u64)>>,
        finished: AtomicU32,
        ready: Arc<AtomicBool>,
    }

    impl LifecycleHooks for ParkHooks {
        fn take_upcall(&self, _domain: DomainId) -> Option<(u32, i64, u64)> {
            self.queued.lock().unwrap().take()
        }

        fn upcall_finished(&self, _domain: DomainId) {
            self.finished.fetch_add(1, Ordering::AcqRel);
            if self.restart.load(Ordering::Acquire) {
                // Make the restarted syscall succeed immediately on re-execution!
                self.ready.store(true, Ordering::Release);
            }
        }

        fn should_restart_park(&self, _domain: DomainId) -> bool {
            self.restart.load(Ordering::Acquire)
        }
    }

    struct ParkCap {
        ctl: Arc<Mutex<Option<DomainControl>>>,
        hooks: Arc<ParkHooks>,
        ready: Arc<AtomicBool>,
    }

    impl CapHandler for ParkCap {
        fn call(
            &self,
            _domain: DomainId,
            _ctx: ContextId,
            _handle: i32,
            _type_id: u32,
            op: u32,
            args: &[i64],
            _mem: Option<&dyn temen_kernel::GuestMem>,
        ) -> CapOutcome {
            match op {
                // op 0: block until `ready` is true; spawn external interrupter with (func_idx, sig, restart)
                0 => {
                    if self.ready.load(Ordering::Acquire) {
                        return CapOutcome::Ready(vec![42]);
                    }
                    let func_idx = args[0] as u32;
                    let sig = args[1];
                    let restart = args[2] != 0;
                    self.hooks.restart.store(restart, Ordering::Release);
                    *self.hooks.queued.lock().unwrap() = Some((func_idx, sig, 49152));
                    let ctl = self.ctl.lock().unwrap().clone().expect("ctl installed");
                    std::thread::spawn(move || {
                        ctl.arm_upcall();
                        ctl.interrupt_parks();
                    });
                    CapOutcome::Park {
                        key: WaitKey::Object(PARK_WAITABLE),
                        deadline: None,
                        interruptible: true,
                    }
                }
                // op 1: reset ready flag
                1 => {
                    self.ready.store(false, Ordering::Release);
                    CapOutcome::Ready(vec![0])
                }
                _ => CapOutcome::Trap(Trap::CapFault),
            }
        }

        fn still_waiting(&self, key: WaitKey) -> bool {
            key == WaitKey::Object(PARK_WAITABLE) && !self.ready.load(Ordering::Acquire)
        }
    }

    // Tests all 3 cases sequentially in one run:
    //   1. Interrupt with restart=0 -> handler runs (stores sig=2 at [32768]), park returns -EINTR (-4).
    //   2. Interrupt with restart=1 -> handler runs, upcall_finished sets ready=true, park restarts and returns 42!
    //   3. Interrupt with handler calling longjmp(32800, 77) -> lands at setjmp with 77 and upcall_finished fires!
    let prog = parse(
        r#"
memory 16
func () -> (i64) {
block 0 () {
  vh = i32.const 1048576
  vf1 = i64.const 1
  vsig2 = i64.const 2
  v0 = i64.const 0
  v1 = i64.const 1
  vr_eintr = call.cap 100 0 (i64, i64, i64) -> (i64) vh (vf1, vsig2, v0)
  vrst = call.cap 100 1 () -> (i64) vh ()
  vr_restart = call.cap 100 0 (i64, i64, i64) -> (i64) vh (vf1, vsig2, v1)
  vrst2 = call.cap 100 1 () -> (i64) vh ()
  ; Save vr_eintr and vr_restart in memory across setjmp/longjmp!
  vp_e = i64.const 32784
  vp_r = i64.const 32792
  i64.store vp_e vr_eintr
  i64.store vp_r vr_restart
  vjb = i64.const 32800
  vsj = setjmp vjb
  vz = i32.const 0
  vis0 = i32.eq vsj vz
  br_if vis0 1 () 2 (vsj)
}
block 1 () {
  vh = i32.const 1048576
  vf1 = i64.const 1
  vsig3 = i64.const 3
  v0 = i64.const 0
  vdead = call.cap 100 0 (i64, i64, i64) -> (i64) vh (vf1, vsig3, v0)
  vneg = i32.const -1
  br 2 (vneg)
}
block 2 (vlj: i32) {
  vlj64 = i64.extend_i32_s vlj
  vp = i64.const 32768
  vp_e = i64.const 32784
  vp_r = i64.const 32792
  vgotsig = i64.load vp
  vr_eintr = i64.load vp_e
  vr_restart = i64.load vp_r
  s1 = i64.add vr_eintr vr_restart
  s2 = i64.add s1 vlj64
  s3 = i64.add s2 vgotsig
  return s3
}
}
func (i64, i32) -> () {
block 0 (vsp: i64, vsig: i32) {
  v3 = i32.const 3
  vis3 = i32.eq vsig v3
  br_if vis3 1 () 2 (vsig)
}
block 1 () {
  vjb = i64.const 32800
  v77 = i32.const 77
  longjmp vjb v77
}
block 2 (vsig: i32) {
  vp = i64.const 32768
  vs64 = i64.extend_i32_s vsig
  i64.store vp vs64
  return
}
}
"#,
    );

    let modes: Vec<(&str, RunMode, bool)> = {
        #[allow(unused_mut)]
        let mut v = vec![
            ("bc-coop", RunMode::Cooperative, false),
            ("bc-par", RunMode::Parallel, false),
        ];
        #[cfg(all(feature = "cranelift", unix))]
        v.push(("cranelift", RunMode::Parallel, true));
        v
    };
    #[cfg(all(feature = "cranelift", not(unix), not(target_family = "wasm")))]
    assert!(
        temen_runtime::compile_cranelift(&prog).is_err(),
        "non-unix Cranelift should fail closed on setjmp"
    );
    for (label, mode, clif) in modes {
        let ctl_slot: Arc<Mutex<Option<DomainControl>>> = Arc::new(Mutex::new(None));
        let ctl_cb = Arc::clone(&ctl_slot);
        let ready = Arc::new(AtomicBool::new(false));
        let hooks = Arc::new(ParkHooks {
            restart: AtomicBool::new(false),
            queued: Mutex::new(None),
            finished: AtomicU32::new(0),
            ready: Arc::clone(&ready),
        });
        let caps = Arc::new(ParkCap {
            ctl: ctl_slot,
            hooks: Arc::clone(&hooks),
            ready,
        });
        let cfg = RunConfig {
            mode,
            external_wake: true,
            hooks: Arc::clone(&hooks) as Arc<dyn LifecycleHooks>,
            caps,
            initial_grants: vec![InitialGrant {
                name: "park".into(),
                kind: GrantKind::Host {
                    type_id: 100,
                    inner_handle: 0,
                },
            }],
            on_domain_created: Some(Arc::new(move |_, ctl| {
                *ctl_cb.lock().unwrap() = Some(ctl);
            })),
            ..RunConfig::default()
        };
        let out = run(compile_engine(&prog, clif), 0, &[], cfg);
        assert_eq!(out.exit, ContextExit::Returned(vec![117]), "{label}");
        assert_eq!(
            hooks.finished.load(Ordering::Acquire),
            3,
            "{label}: all 3 interrupted parks fired upcall_finished"
        );
    }
    let _ = errno::EINTR;
}

#[test]
fn stage2c_transactional_execve_pspawn_and_bytecode_fork() {
    use std::sync::atomic::{AtomicBool, AtomicI64, Ordering};
    use std::sync::{Arc, Mutex};
    use temen_ir::errno;
    use temen_kernel::{
        DomainControl, DomainId, LifecycleHooks, Trap, WaitKey, WaitableId, WakeReason,
    };
    use temen_runtime::{
        CapHandler, CapResult, CloneDomainPlan, Engine, ExecImageSource, ForkedTwin, GrantKind,
        InitialGrant, NoopCapHandler, ReplaceImagePlan, SpawnProcessPlan,
    };

    // Target image for execve and pspawn: reads `args_blob[0]` at `module_args_base()`
    // (`POWERBOX_NULL_GUARD + POWERBOX_ARGS_BASE` = 16384) and returns 500 + args_blob[0].
    let args_base = temen_ir::module_args_base();
    let target_src = format!(
        r#"
memory 16
func () -> (i64) {{
block 0 () {{
  vp = i64.const {args_base}
  vb = i32.load8_u vp
  vb64 = i64.extend_i32_u vb
  v500 = i64.const 500
  vr = i64.add v500 vb64
  return vr
}}
}}
"#
    );
    let target_mod = parse(&target_src);

    const CHILD_WAIT: WaitableId = WaitableId(888);

    struct ChildHooks {
        parent_ctl: DomainControl,
        child_result: Arc<AtomicI64>,
    }
    impl LifecycleHooks for ChildHooks {
        fn on_domain_exit(&self, _domain: DomainId, exit: &ContextExit) {
            let v = match exit {
                ContextExit::Returned(vals) => vals.first().copied().unwrap_or(-1),
                _ => -99,
            };
            self.child_result.store(v, Ordering::Release);
            self.parent_ctl
                .notify_object_all(CHILD_WAIT, WakeReason::Ready);
        }
    }

    struct ProcCap {
        target: Engine,
        ctl: Arc<Mutex<Option<DomainControl>>>,
        rolled_back: Arc<AtomicBool>,
        committed: Arc<AtomicBool>,
        child_result: Arc<AtomicI64>,
    }

    impl CapHandler for ProcCap {
        fn call(
            &self,
            _domain: DomainId,
            _ctx: ContextId,
            _handle: i32,
            _type_id: u32,
            _op: u32,
            _args: &[i64],
            _mem: Option<&dyn temen_kernel::GuestMem>,
        ) -> CapOutcome {
            CapOutcome::Ready(vec![errno::ENOSYS])
        }

        fn call_ex(
            &self,
            _domain: DomainId,
            _ctx: ContextId,
            _handle: i32,
            _type_id: u32,
            op: u32,
            _args: &[i64],
            _mem: Option<&dyn temen_kernel::GuestMem>,
        ) -> CapResult {
            match op {
                // op 0: failing execve (invalid module bytes without ModuleLoader -> -EACCES, rollback!)
                0 => {
                    let rb = Arc::clone(&self.rolled_back);
                    let cm = Arc::clone(&self.committed);
                    CapResult::ReplaceImage(Box::new(ReplaceImagePlan {
                        source: ExecImageSource::EncodedBytes(Arc::from(
                            b"not-a-module".as_slice(),
                        )),
                        args_blob: None,
                        keep_handles: None,
                        named_grants: None,
                        on_commit: Box::new(move |_| {
                            cm.store(true, Ordering::Release);
                        }),
                        on_rollback: Some(Box::new(move || {
                            rb.store(true, Ordering::Release);
                        })),
                    }))
                }
                // op 1: pspawn target_mod with args_blob = [7]
                1 => {
                    let pctl = self.ctl.lock().unwrap().clone().expect("parent ctl");
                    let cres = Arc::clone(&self.child_result);
                    CapResult::SpawnProcess(Box::new(SpawnProcessPlan {
                        fork_factory: Box::new(move |_pid, _dom, _cctl, _waits| {
                            Some(ForkedTwin {
                                hooks: Arc::new(ChildHooks {
                                    parent_ctl: pctl.clone(),
                                    child_result: Arc::clone(&cres),
                                }),
                                caps: Arc::new(NoopCapHandler),
                                abandon: None,
                            })
                        }),
                        image: ReplaceImagePlan {
                            source: ExecImageSource::Compiled(self.target.clone()),
                            args_blob: Some(vec![7]),
                            keep_handles: None,
                            named_grants: None,
                            on_commit: Box::new(|_| {}),
                            on_rollback: None,
                        },
                        child_pid: None,
                    }))
                }
                // op 2: wait for spawned child
                2 => {
                    let v = self.child_result.load(Ordering::Acquire);
                    if v != 0 {
                        CapResult::Kernel(CapOutcome::Ready(vec![v]))
                    } else {
                        CapResult::Kernel(CapOutcome::Park {
                            key: WaitKey::Object(CHILD_WAIT),
                            deadline: None,
                            interruptible: true,
                        })
                    }
                }
                // op 3: committing execve into target_mod with args_blob = [23]
                3 => {
                    let cm = Arc::clone(&self.committed);
                    CapResult::ReplaceImage(Box::new(ReplaceImagePlan {
                        source: ExecImageSource::Compiled(self.target.clone()),
                        args_blob: Some(vec![23]),
                        keep_handles: None,
                        named_grants: None,
                        on_commit: Box::new(move |_| {
                            cm.store(true, Ordering::Release);
                        }),
                        on_rollback: None,
                    }))
                }
                // op 4: fork()
                4 => {
                    let pctl = self.ctl.lock().unwrap().clone().expect("parent ctl");
                    let cres = Arc::clone(&self.child_result);
                    CapResult::CloneDomain(Box::new(CloneDomainPlan {
                        fork_factory: Box::new(move |_pid, _dom, _cctl, _waits| {
                            Some(ForkedTwin {
                                hooks: Arc::new(ChildHooks {
                                    parent_ctl: pctl.clone(),
                                    child_result: Arc::clone(&cres),
                                }),
                                caps: Arc::new(NoopCapHandler),
                                abandon: None,
                            })
                        }),
                        child_pid: None,
                    }))
                }
                _ => CapResult::Kernel(CapOutcome::Trap(Trap::CapFault)),
            }
        }

        fn still_waiting(&self, key: WaitKey) -> bool {
            key == WaitKey::Object(CHILD_WAIT) && self.child_result.load(Ordering::Acquire) == 0
        }
    }

    // Caller runs:
    //   1. failing execve -> gets -EACCES (-13), caller memory [32768] untouched
    //   2. pspawn target_mod([7]) + wait -> gets 507
    //   3. committing execve target_mod([23]) -> replaces image and exits with 523!
    let caller_exec_pspawn = parse(
        r#"
memory 16
func () -> (i64) {
block 0 () {
  vh = i32.const 1048576
  vp = i64.const 32768
  v99 = i64.const 99
  i64.store vp v99
  vfail = call.cap 100 0 () -> (i64) vh ()
  vpid = call.cap 100 1 () -> (i64) vh ()
  vcval = call.cap 100 2 () -> (i64) vh ()
  vstill = i64.load vp
  vsum1 = i64.add vfail vcval
  vsum2 = i64.add vsum1 vstill
  vexp = i64.const 593
  vok = i64.eq vsum2 vexp
  br_if vok 1 () 2 (vsum2)
}
block 1 () {
  vh = i32.const 1048576
  vr = call.cap 100 3 () -> (i64) vh ()
  return vr
}
block 2 (vsum2: i64) {
  return vsum2
}
}
"#,
    );

    let modes: Vec<(&str, RunMode, bool)> = {
        #[allow(unused_mut)]
        let mut v = vec![
            ("bc-coop", RunMode::Cooperative, false),
            ("bc-par", RunMode::Parallel, false),
        ];
        #[cfg(feature = "cranelift")]
        v.push(("cranelift", RunMode::Parallel, true));
        v
    };
    for (label, mode, clif) in &modes {
        let ctl_slot: Arc<Mutex<Option<DomainControl>>> = Arc::new(Mutex::new(None));
        let ctl_cb = Arc::clone(&ctl_slot);
        let rolled_back = Arc::new(AtomicBool::new(false));
        let committed = Arc::new(AtomicBool::new(false));
        let child_result = Arc::new(AtomicI64::new(0));
        let caps = Arc::new(ProcCap {
            target: compile_engine(&target_mod, *clif),
            ctl: ctl_slot,
            rolled_back: Arc::clone(&rolled_back),
            committed: Arc::clone(&committed),
            child_result: Arc::clone(&child_result),
        });
        let cfg = RunConfig {
            mode: *mode,
            caps,
            initial_grants: vec![InitialGrant {
                name: "proc".into(),
                kind: GrantKind::Host {
                    type_id: 100,
                    inner_handle: 0,
                },
            }],
            on_domain_created: Some(Arc::new(move |_, ctl| {
                *ctl_cb.lock().unwrap() = Some(ctl);
            })),
            ..RunConfig::default()
        };
        let out = run(compile_engine(&caller_exec_pspawn, *clif), 0, &[], cfg);
        assert_eq!(out.exit, ContextExit::Returned(vec![523]), "{label}");
        assert!(rolled_back.load(Ordering::Acquire), "{label}: rollback ran");
        assert!(committed.load(Ordering::Acquire), "{label}: commit ran");
        assert_eq!(
            child_result.load(Ordering::Acquire),
            507,
            "{label}: pspawn child exited 507"
        );
    }

    // Fork test: Bytecode (Coop & Parallel) returns pid > 0 to parent and 0 to twin with private
    // memory; Cranelift returns -ENOSYS cleanly!
    let fork_prog = parse(
        r#"
memory 16
func () -> (i64) {
block 0 () {
  vh = i32.const 1048576
  vp = i64.const 32768
  v10 = i64.const 10
  i64.store vp v10
  vpid = call.cap 100 4 () -> (i64) vh ()
  v0 = i64.const 0
  vis_child = i64.eq vpid v0
  br_if vis_child 1 () 2 (vpid)
}
block 1 () {
  vp = i64.const 32768
  v999 = i64.const 999
  i64.store vp v999
  vcv = i64.load vp
  return vcv
}
block 2 (vpid: i64) {
  v0 = i64.const 0
  vis_err = i64.lt_s vpid v0
  br_if vis_err 3 (vpid) 4 ()
}
block 3 (vpid: i64) {
  return vpid
}
block 4 () {
  vh = i32.const 1048576
  vp = i64.const 32768
  vcres = call.cap 100 2 () -> (i64) vh ()
  vpv = i64.load vp
  vsum = i64.add vcres vpv
  return vsum
}
}
"#,
    );

    for (label, mode, clif) in &modes {
        let ctl_slot: Arc<Mutex<Option<DomainControl>>> = Arc::new(Mutex::new(None));
        let ctl_cb = Arc::clone(&ctl_slot);
        let child_result = Arc::new(AtomicI64::new(0));
        let caps = Arc::new(ProcCap {
            target: compile_engine(&target_mod, *clif),
            ctl: ctl_slot,
            rolled_back: Arc::new(AtomicBool::new(false)),
            committed: Arc::new(AtomicBool::new(false)),
            child_result: Arc::clone(&child_result),
        });
        let cfg = RunConfig {
            mode: *mode,
            caps,
            initial_grants: vec![InitialGrant {
                name: "proc".into(),
                kind: GrantKind::Host {
                    type_id: 100,
                    inner_handle: 0,
                },
            }],
            on_domain_created: Some(Arc::new(move |_, ctl| {
                *ctl_cb.lock().unwrap() = Some(ctl);
            })),
            ..RunConfig::default()
        };
        let out = run(compile_engine(&fork_prog, *clif), 0, &[], cfg);
        assert_eq!(out.exit, ContextExit::Returned(vec![1009]), "{label}");
    }
}

/// #3214 — `thread.join` returning must strictly happen-after the finished thread has both
/// released its D66 lane (`LaneGuard`) and refunded its `tasks` budget. With exact ceilings
/// (`lanes: 2, tasks: 2` — 1 for root, 1 for a single worker), a tight `spawn -> join` loop must
/// never observe `Trap::ThreadFault` on either Parallel Bytecode or Cranelift.
#[test]
fn thread_join_releases_lane_and_task_budget_before_returning() {
    let prog = parse(
        r#"
func () -> (i64) {
block 0 () {
  vn = i64.const 200
  vs = i64.const 0
  br 1(vn, vs)
}
block 1 (vi: i64, vsum: i64) {
  vz = i64.eqz vi
  br_if vz 3(vsum) 2(vi, vsum)
}
block 2 (vj: i64, vsum: i64) {
  vsp = i64.const 0
  vt = thread.spawn 1 vsp vj
  vst, vv = thread.join vt
  vsum2 = i64.add vsum vv
  vone = i64.const 1
  vk = i64.sub vj vone
  br 1(vk, vsum2)
}
block 3 (vfin: i64) {
  return vfin
}
}
func (i64, i64) -> (i64) {
block 0 (vsp: i64, va: i64) {
  return va
}
}
"#,
    );
    let expected = 200 * 201 / 2;
    let modes = [
        ("bytecode-parallel", RunMode::Parallel, false),
        ("cranelift", RunMode::Parallel, true),
    ];
    for (label, mode, clif) in modes {
        let cfg = RunConfig {
            mode,
            limits: Limits {
                tasks: 2,
                lanes: 2,
                ..Limits::default()
            },
            ..RunConfig::default()
        };
        let out = run(compile_engine(&prog, clif), 0, &[], cfg);
        assert_eq!(
            out.exit,
            ContextExit::Returned(vec![expected]),
            "{label}: tight spawn-join loop under exact (lanes=2, tasks=2) cap"
        );
    }
}

/// `#3004`: `mem.copy` and `mem.fill` across a multi-page span with a mid-span read-only page or
/// unmapped hole must trap `MemoryFault` with ZERO bytes written to the earlier writable page on
/// both `Engine::Bytecode` and `Engine::Cranelift`.
#[test]
fn bulk_mem_copy_and_fill_mid_span_fault_writes_nothing_3004() {
    let page = temen_mem::host_page_size() as u64;
    let ro = 32768u64;
    let base = 65536u64;
    let span = page * 3;
    let src_off = base + page * 4;
    let mem_log2 = (src_off + span + page).next_power_of_two().trailing_zeros();

    // Test all 4 combinations: (mem.fill vs mem.copy) x (mid-span RO vs mid-span unmapped hole).
    for (op_name, is_copy) in [("mem.fill", false), ("mem.copy", true)] {
        for (fault_name, make_hole) in [("mid_ro", false), ("mid_hole", true)] {
            let mid_protect = if make_hole {
                // AddressSpace op 1 = unmap(off, len)
                "  vu = call.cap 3 1 (i64, i64) -> (i64) vas (vmid, vp)".to_string()
            } else {
                // AddressSpace op 2 = protect(off, len, prot=1 RO)
                "  vpro = i32.const 1\n  vu = call.cap 3 2 (i64, i64, i32) -> (i64) vas (vmid, vp, vpro)".to_string()
            };
            let bulk_op = if is_copy {
                "  mem.copy vbase vsrc vspan"
            } else {
                "  vaa = i32.const 170\n  mem.fill vbase vaa vspan"
            };
            let src = format!(
                r#"memory {mem_log2}
data ro {ro} "memory"
func () -> (i64) {{
block 0 () {{
  vmp = i64.const {ro}
  vml = i64.const 6
  vas = self.resolve vmp vml
  vbase = i64.const {base}
  vsrc = i64.const {src_off}
  vspan = i64.const {span}
  vp = i64.const {page}
  vmid = i64.add vbase vp
  vzero = i64.const 0
  v55 = i32.const 85
  mem.fill vbase v55 vspan
  vbb = i32.const 187
  mem.fill vsrc vbb vspan
{mid_protect}
{bulk_op}
  return vzero
}}
}}
"#,
            );
            let prog = parse(&src);
            for (label, clif) in [("bytecode", false), ("cranelift", true)] {
                let cfg = RunConfig {
                    mode: RunMode::Parallel,
                    initial_grants: vec![temen_runtime::InitialGrant {
                        name: "memory".into(),
                        kind: temen_runtime::GrantKind::AddressSpace {
                            base: 0,
                            size: u64::MAX,
                        },
                    }],
                    ..RunConfig::default()
                };
                let out = run(compile_engine(&prog, clif), 0, &[], cfg);
                assert_eq!(
                    out.exit,
                    ContextExit::Trapped(Trap::MemoryFault),
                    "{label}/{op_name}/{fault_name}: must trap MemoryFault"
                );
                let mem = out.memory.as_ref().expect("guest memory captured on trap");
                let mut page0 = vec![0u8; page as usize];
                mem.read_bytes(base, &mut page0)
                    .expect("page 0 must remain readable");
                assert!(
                    page0.iter().all(|&b| b == 0x55),
                    "{label}/{op_name}/{fault_name}: page 0 must be completely untouched (got first byte 0x{:02x})",
                    page0[0]
                );
            }
        }
    }
}

/// `#2938` + `#3042`: `setjmp` checkpoints cap cleanly at `MAX_SETJMPS` (`Trap::StackOverflow`)
/// across `OpOracle`, `Engine::Bytecode`, and `Engine::Cranelift`, and per-Context tokens start
/// deterministically at `SETJMP_INITIAL_TOKEN` with zero cross-domain counter leak.
#[test]
fn setjmp_cap_and_per_context_tokens_2938_3042() {
    let cap_plus_one = temen_ir::MAX_SETJMPS + 1;
    let loop_src = format!(
        r#"memory 16
func () -> (i64) {{
block 0 () {{
  vi0 = i64.const 0
  br 1 (vi0)
}}
block 1 (vi: i64) {{
  vlim = i64.const {cap_plus_one}
  vdone = i64.ge_u vi vlim
  br_if vdone 3 () 2 (vi)
}}
block 2 (vi: i64) {{
  vbuf = i64.const 32768
  vr = setjmp vbuf
  vone = i64.const 1
  vnext = i64.add vi vone
  br 1 (vnext)
}}
block 3 () {{
  v0 = i64.const 0
  return v0
}}
}}
"#
    );
    let m_cap = parse(&loop_src);
    let mut fuel = 1_000_000u64;
    assert_eq!(
        temen_interp::run(&m_cap, 0, &[], &mut fuel),
        Err(temen_interp::Trap::StackOverflow),
        "OpOracle must trap StackOverflow past MAX_SETJMPS"
    );
    let out_bc = run(compile_engine(&m_cap, false), 0, &[], RunConfig::default());
    assert_eq!(
        out_bc.exit,
        ContextExit::Trapped(Trap::StackOverflow),
        "Bytecode must trap StackOverflow past MAX_SETJMPS"
    );
    #[cfg(all(feature = "cranelift", unix))]
    {
        let out_jit = run(compile_engine(&m_cap, true), 0, &[], RunConfig::default());
        assert_eq!(
            out_jit.exit,
            ContextExit::Trapped(Trap::StackOverflow),
            "Cranelift must trap StackOverflow past MAX_SETJMPS"
        );
    }

    // `#3042`: per-Context deterministic token matches across engines and repeated runs.
    let tok_src = r#"memory 16
func () -> (i64) {
block 0 () {
  vbuf = i64.const 32768
  vr = setjmp vbuf
  br 1 ()
}
block 1 () {
  vbuf2 = i64.const 32768
  vtok = i64.load vbuf2
  return vtok
}
}
"#;
    let m_tok = parse(tok_src);
    let expected = temen_ir::SETJMP_INITIAL_TOKEN as i64;
    let mut fuel = 100_000u64;
    assert_eq!(
        temen_interp::run(&m_tok, 0, &[], &mut fuel),
        Ok(vec![Value::I64(expected)]),
        "OpOracle initial token"
    );
    for _ in 0..2 {
        let out_bc = run(compile_engine(&m_tok, false), 0, &[], RunConfig::default());
        assert_eq!(out_bc.exit, ContextExit::Returned(vec![expected]));
        #[cfg(all(feature = "cranelift", unix))]
        {
            let out_jit = run(compile_engine(&m_tok, true), 0, &[], RunConfig::default());
            assert_eq!(
                out_jit.exit,
                ContextExit::Returned(vec![expected]),
                "Cranelift must emit deterministic per-Context token with no cross-run drift"
            );
        }
    }
}

/// `#3042`: a `setjmp` token store straddling a writable page and a read-only page must trap
/// `MemoryFault` with zero partial bytes written on both Bytecode and Cranelift.
#[cfg(all(feature = "cranelift", unix))]
#[test]
fn setjmp_straddling_rw_to_ro_writes_nothing_3042() {
    use temen_runtime::{GrantKind, InitialGrant};

    let page = temen_mem::host_page_size();
    let guard = temen_ir::module_null_guard();
    let ro_data = guard.max(page);
    let rw_page = ro_data + page;
    let ro_page = rw_page + page;
    let straddle = ro_page - 4; // 4 bytes in RW page, 4 bytes in RO page
    let mem_log2 = (ro_page + page).next_power_of_two().trailing_zeros();
    let src = format!(
        r#"memory {mem_log2}
data ro {ro_data} "memory"
func () -> (i64) {{
block 0 () {{
  vmp = i64.const {ro_data}
  vml = i64.const 6
  vas = self.resolve vmp vml
  vrw = i64.const {rw_page}
  vro = i64.const {ro_page}
  vp = i64.const {page}
  v55 = i32.const 85
  mem.fill vrw v55 vp
  vpro = i32.const 1
  vu = call.cap 3 2 (i64, i64, i32) -> (i64) vas (vro, vp, vpro)
  vbuf = i64.const {straddle}
  vr = setjmp vbuf
  v0 = i64.const 0
  return v0
}}
}}
"#
    );
    let m = parse(&src);
    for (label, clif) in [("bytecode", false), ("cranelift", true)] {
        let cfg = RunConfig {
            initial_grants: vec![InitialGrant {
                name: "memory".into(),
                kind: GrantKind::AddressSpace {
                    base: 0,
                    size: u64::MAX,
                },
            }],
            ..RunConfig::default()
        };
        let out = run(compile_engine(&m, clif), 0, &[], cfg);
        assert_eq!(
            out.exit,
            ContextExit::Trapped(Trap::MemoryFault),
            "{label}: straddling RW->RO setjmp must trap MemoryFault"
        );
        let mem = out.memory.as_ref().expect("memory captured");
        let mut tail = [0u8; 4];
        mem.read_bytes(straddle, &mut tail)
            .expect("RW tail readable");
        assert_eq!(
            tail, [0x55; 4],
            "{label}: RW half of straddling setjmp store must stay untouched"
        );
    }
}

/// `#2976`: large (> 4 KiB) overlapping forward and backward `mem.copy` over an aliased
/// `SharedRegion` window preserves exact `memmove` semantics using a constant-size stack buffer.
#[test]
fn aliased_mem_copy_large_overlap_forward_and_backward_2976() {
    use temen_kernel::MemSpaceId;
    use temen_runtime::{GrantKind, InitialGrant, RuntimeSharedRegion};

    let gran = temen_mem::host_region_granularity().max(temen_mem::host_page_size());
    let guard = temen_ir::module_null_guard();
    let ro = guard.max(gran);
    let base = (ro + gran).next_multiple_of(gran);
    let region_len = gran.max(32 * 1024);
    let copy_len = 12 * 1024u64; // > 4 KiB stack buffer
    let mem_log2 = (base + region_len + gran)
        .next_power_of_two()
        .trailing_zeros();
    let src = format!(
        r#"memory {mem_log2}
data ro {ro} "reg"
func () -> (i64) {{
block 0 () {{
  vnp = i64.const {ro}
  vnl = i64.const 3
  vr = self.resolve vnp vnl
  vbase = i64.const {base}
  vzero = i64.const 0
  vlen = i64.const {region_len}
  vprot = i32.const 3
  vm = call.cap 4 0 (i64, i64, i64, i32) -> (i64) vr (vbase, vzero, vlen, vprot)
  v0 = i64.const 0
  br 1 (v0)
}}
block 1 (vi: i64) {{
  vlim = i64.const 20480
  vdone = i64.ge_u vi vlim
  br_if vdone 3 () 2 (vi)
}}
block 2 (vi: i64) {{
  vbase = i64.const {base}
  vp = i64.add vbase vi
  vmod = i64.const 251
  vrem = i64.rem_u vi vmod
  vb = i32.wrap_i64 vrem
  i32.store8 vp vb
  vone = i64.const 1
  vnext = i64.add vi vone
  br 1 (vnext)
}}
block 3 () {{
  vbase = i64.const {base}
  v1k = i64.const 1024
  v12k = i64.const {copy_len}
  vd1 = i64.add vbase v1k
  mem.copy vd1 vbase v12k
  v512 = i64.const 512
  vd2 = i64.add vbase v512
  mem.copy vd2 vd1 v12k
  v0 = i64.const 0
  br 4 (v0, v0)
}}
block 4 (vi: i64, vacc: i64) {{
  vlim = i64.const {copy_len}
  vdone = i64.ge_u vi vlim
  br_if vdone 6 (vacc) 5 (vi, vacc)
}}
block 5 (vi: i64, vacc: i64) {{
  vbase = i64.const {base}
  v512 = i64.const 512
  vp0 = i64.add vbase v512
  vp = i64.add vp0 vi
  vb = i32.load8_u vp
  vbe = i64.extend_i32_u vb
  vacc2 = i64.add vacc vbe
  vone = i64.const 1
  vnext = i64.add vi vone
  br 4 (vnext, vacc2)
}}
block 6 (vacc: i64) {{
  return vacc
}}
}}
"#
    );
    let expected: i64 = (0..copy_len as i64).map(|i| i % 251).sum();
    let m = parse(&src);
    for (label, mode, clif) in [
        ("bc-coop", RunMode::Cooperative, false),
        ("bc-par", RunMode::Parallel, false),
        #[cfg(feature = "cranelift")]
        ("cranelift", RunMode::Parallel, true),
    ] {
        let backing = RuntimeSharedRegion::try_new_embedder(region_len, 1, MemSpaceId(1), false)
            .expect("shared region");
        let cfg = RunConfig {
            mode,
            initial_grants: vec![InitialGrant {
                name: "reg".into(),
                kind: GrantKind::SharedRegion(backing),
            }],
            ..RunConfig::default()
        };
        let out = run(compile_engine(&m, clif), 0, &[], cfg);
        assert_eq!(out.exit, ContextExit::Returned(vec![expected]), "{label}");
    }
}

/// `#3130`: a synchronous host capability called from inside a Cranelift run (including inside a
/// `GuestFiber`) can execute a nested Cranelift run on the same OS thread without clobbering the
/// outer run's `CARRIER` frame, `ctx_stack`, `CURRENT_CTX_FAST`, or `LaneGuard`.
#[cfg(all(feature = "cranelift", unix))]
#[test]
fn cranelift_nested_run_in_sync_cap_restores_outer_carrier_3130() {
    use temen_runtime::{Engine, GrantKind, InitialGrant};

    struct NestedRunCap {
        inner: Engine,
    }
    impl CapHandler for NestedRunCap {
        fn call(
            &self,
            _domain: DomainId,
            _ctx: ContextId,
            _handle: i32,
            _type_id: u32,
            op: u32,
            args: &[i64],
            _mem: Option<&dyn GuestMem>,
        ) -> CapOutcome {
            match op {
                0 => {
                    let out = run(self.inner.clone(), 0, &[args[0]], RunConfig::default());
                    match out.exit {
                        ContextExit::Returned(v) => CapOutcome::Ready(v),
                        other => panic!("nested run failed: {other:?}"),
                    }
                }
                _ => CapOutcome::Trap(Trap::CapFault),
            }
        }
    }

    let inner_mod = parse(
        r#"memory 16
func (i64) -> (i64) {
block 0 (x: i64) {
  v10 = i64.const 10
  vr = i64.add x v10
  return vr
}
}
"#,
    );
    let ro = temen_ir::module_null_guard().max(temen_mem::host_page_size());
    let outer_mod = parse(&format!(
        r#"memory 16
data ro {ro} "nest"
func (i64, i64) -> (i64) {{
block 0 (a0: i64, a1: i64) {{
  vp = i64.const {ro}
  vl = i64.const 4
  vh = self.resolve vp vl
  vn = call.cap 200 0 (i64) -> (i64) vh (a0)
  vs = suspend vn
  vr = i64.add vs a1
  return vr
}}
}}
func () -> (i64) {{
block 0 () {{
  vf = ref.func 0
  v7 = i64.const 7
  vk = cont.new vf v7
  v5 = i64.const 5
  vst1, vv1 = cont.resume vk v5
  v20 = i64.const 20
  vst2, vv2 = cont.resume vk v20
  vsum = i64.add vv1 vv2
  return vsum
}}
}}
"#
    ));
    let caps = Arc::new(NestedRunCap {
        inner: compile_engine(&inner_mod, true),
    });
    let cfg = RunConfig {
        mode: RunMode::Parallel,
        caps,
        initial_grants: vec![InitialGrant {
            name: "nest".into(),
            kind: GrantKind::Host {
                type_id: 200,
                inner_handle: 0,
            },
        }],
        ..RunConfig::default()
    };
    let out = run(compile_engine(&outer_mod, true), 1, &[], cfg);
    // inner(7) = 17 (suspended), then resume(20) returns 20 + 5 = 25; total = 17 + 25 = 42.
    assert_eq!(out.exit, ContextExit::Returned(vec![42]));
}

/// `#2388`: if host code panics on a forked twin's OS thread, `DomainUnwindGuard` retires the
/// twin with `Trap::ThreadFault` so a waiting parent is woken instead of hanging forever.
#[test]
fn fork_twin_panic_retires_domain_without_hanging_parent_2388() {
    use std::sync::Mutex;
    use temen_kernel::{DomainControl, LifecycleHooks, WakeReason};
    use temen_runtime::{CapResult, CloneDomainPlan, ForkedTwin, GrantKind, InitialGrant};

    const WAIT_ID: WaitableId = WaitableId(99_001);

    struct PanicTwinCap {
        ctl: Arc<Mutex<Option<DomainControl>>>,
        twin_exited: Arc<AtomicBool>,
    }
    impl CapHandler for PanicTwinCap {
        fn call(
            &self,
            _: DomainId,
            _: ContextId,
            _: i32,
            _: u32,
            _: u32,
            _: &[i64],
            _: Option<&dyn GuestMem>,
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
            _args: &[i64],
            _mem: Option<&dyn GuestMem>,
        ) -> CapResult {
            match op {
                0 => {
                    // Fork: twin's `on_domain_exit` wakes parent on WAIT_ID, while op 1 on the
                    // twin intentionally panics inside host code.
                    let parent_ctl = Arc::clone(&self.ctl);
                    let exited = Arc::clone(&self.twin_exited);
                    let panic_cap: Arc<dyn CapHandler> = Arc::new(PanicOnOp1);
                    let hooks: Arc<dyn LifecycleHooks> =
                        Arc::new(WakeOnExit { parent_ctl, exited });
                    CapResult::CloneDomain(Box::new(CloneDomainPlan {
                        fork_factory: Box::new(move |_pid, _did, _ctl, _waits| {
                            Some(ForkedTwin {
                                hooks: Arc::clone(&hooks),
                                caps: Arc::clone(&panic_cap),
                                abandon: None,
                            })
                        }),
                        child_pid: None,
                    }))
                }
                1 => CapResult::Kernel(CapOutcome::Ready(vec![0])),
                2 => {
                    if self.twin_exited.load(Ordering::Acquire) {
                        CapResult::Kernel(CapOutcome::Ready(vec![77]))
                    } else {
                        CapResult::Kernel(CapOutcome::Park {
                            key: WaitKey::Object(WAIT_ID),
                            deadline: None,
                            interruptible: false,
                        })
                    }
                }
                _ => CapResult::Kernel(CapOutcome::Trap(Trap::CapFault)),
            }
        }
        fn still_waiting(&self, key: WaitKey) -> bool {
            key == WaitKey::Object(WAIT_ID) && !self.twin_exited.load(Ordering::Acquire)
        }
    }

    struct PanicOnOp1;
    impl CapHandler for PanicOnOp1 {
        fn call(
            &self,
            _: DomainId,
            _: ContextId,
            _: i32,
            _: u32,
            op: u32,
            _: &[i64],
            _: Option<&dyn GuestMem>,
        ) -> CapOutcome {
            if op == 1 {
                panic!("simulated host panic on fork twin thread (#2388)");
            }
            CapOutcome::Ready(vec![0])
        }
    }

    struct WakeOnExit {
        parent_ctl: Arc<Mutex<Option<DomainControl>>>,
        exited: Arc<AtomicBool>,
    }
    impl LifecycleHooks for WakeOnExit {
        fn on_domain_exit(&self, _domain: DomainId, _exit: &ContextExit) {
            self.exited.store(true, Ordering::Release);
            if let Some(ctl) = self.parent_ctl.lock().unwrap().as_ref() {
                ctl.notify_object_all(WAIT_ID, WakeReason::Ready);
            }
        }
    }

    let ro = temen_ir::module_null_guard().max(temen_mem::host_page_size());
    let prog = parse(&format!(
        r#"memory 16
data ro {ro} "proc"
func () -> (i64) {{
block 0 () {{
  vp = i64.const {ro}
  vl = i64.const 4
  vh = self.resolve vp vl
  vpid = call.cap 100 0 () -> (i64) vh ()
  v0 = i64.const 0
  vis_child = i64.eq vpid v0
  br_if vis_child 1 (vh) 2 (vh)
}}
block 1 (vh: cap) {{
  vr = call.cap 100 1 () -> (i64) vh ()
  return vr
}}
block 2 (vh: cap) {{
  vw = call.cap 100 2 () -> (i64) vh ()
  return vw
}}
}}
"#
    ));

    let modes: Vec<(&str, bool)> = {
        #[allow(unused_mut)]
        let mut v = vec![("bc-par", false)];
        #[cfg(all(feature = "cranelift", unix))]
        v.push(("cranelift", true));
        v
    };
    for (label, clif) in modes {
        let ctl = Arc::new(Mutex::new(None));
        let ctl_cb = Arc::clone(&ctl);
        let twin_exited = Arc::new(AtomicBool::new(false));
        let caps = Arc::new(PanicTwinCap {
            ctl,
            twin_exited: Arc::clone(&twin_exited),
        });
        let cfg = RunConfig {
            mode: RunMode::Parallel,
            caps,
            initial_grants: vec![InitialGrant {
                name: "proc".into(),
                kind: GrantKind::Host {
                    type_id: 100,
                    inner_handle: 0,
                },
            }],
            on_domain_created: Some(Arc::new(move |_, c| {
                *ctl_cb.lock().unwrap() = Some(c);
            })),
            ..RunConfig::default()
        };
        let out = run(compile_engine(&prog, clif), 0, &[], cfg);
        assert_eq!(
            out.exit,
            ContextExit::Returned(vec![77]),
            "{label}: parent must wake and return 77 when twin panics"
        );
        assert!(twin_exited.load(Ordering::Acquire), "{label}: twin exited");
    }
}
