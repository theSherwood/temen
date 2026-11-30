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
use temen_runtime::{run_module, CapHandler, RunConfig, RunMode};
use temen_text::parse_module;

#[cfg(all(feature = "cranelift", not(target_arch = "wasm32")))]
use temen_runtime::{compile_cranelift_with_mode, run, run_cranelift};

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

    #[cfg(all(feature = "cranelift", not(target_arch = "wasm32")))]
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
    #[cfg(all(feature = "cranelift", not(target_arch = "wasm32")))]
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
block 1 (va: i64, vb: i64, vi: i64, vn = 0.vn) {
  vlt = i64.lt_s vi vn
  br_if vlt 2 () 3 ()
}
block 2 in 1 (va = 1.va, vb = 1.vb, vi = 1.vi) {
  vnext = i64.add va vb
  vone = i64.const 1
  vi1 = i64.add vi vone
  br 1 (vb, vnext, vi1)
}
block 3 in 1 (va = 1.va) {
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
    diff_against_interp(src, &[], true);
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
block 1 in 0 (vbuf = 0.vbuf, varg = 0.varg) {
  call 1 (vbuf, varg)
  unreachable
}
block 2 in 0 (vrc = 0.vrc, vkeep = 0.vkeep) {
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
  unreachable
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
            #[cfg(all(feature = "cranelift", not(target_arch = "wasm32")))]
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
  unreachable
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
block 1 in 0 (vbuf = 0.vbuf) {
  v10 = i64.const 10
  vmsg = suspend v10
  vmsg32 = i32.wrap_i64 vmsg
  call 2 (vbuf, vmsg32)
  unreachable
}
block 2 in 0 (vrc = 0.vrc, va0 = 0.va0) {
  vrc64 = i64.extend_i32_s vrc
  vret = i64.add va0 vrc64
  return vret
}
}
func (i64, i32) -> () {
block 0 (vbuf: i64, vval: i32) {
  longjmp vbuf vval
  unreachable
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
  vr = call.cap 11 0 (i64) -> (i64) vh (v23)
  vjst, vjval = thread.join vth
  return vr
}
}
func (i64, i64) -> (i64) {
block 0 (va: i64, vb: i64) {
  vh = i32.const 1
  vr = call.cap 11 1 () -> (i64) vh ()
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
  vok = call.cap 11 1 () -> (i64) vh ()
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
  vr = call.cap 11 0 (i64) -> (i64) vh (va0)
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
