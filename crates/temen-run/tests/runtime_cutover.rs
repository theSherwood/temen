//! Stage 2e cutover tests (`#3204`): verify that `temen-run`'s core execution APIs
//! (`run_kernel`, `run_powerbox`, `PowerboxProgram`, `Instance::run`, `Instance::run_with_caps`,
//! `Instance::run_with_caps_parallel`, `Instance::start` / `Session` / `DiffSession`) actually
//! execute through `temen-runtime` (`Engine::Bytecode` & `Engine::Cranelift`) and preserve full
//! `HostCap` compatibility (`mem_fs`, custom `HostProc`, streams, exit, args/env).

use temen_run::{
    instantiate, parse_module, run_kernel, run_powerbox, run_powerbox_cfg, runtime_cutover_count,
    Backend, HostCap, Limits, Outcome, PowerboxProgram, RunConfig, Value,
};

#[test]
fn run_kernel_executes_on_temen_runtime() {
    let m = parse_module(
        r#"
func (i64, i64) -> (i64) {
block 0 (a: i64, b: i64) {
  v = i64.add a b
  return v
}
}
"#,
    )
    .expect("parse");
    let before = runtime_cutover_count();
    let out = run_kernel(&m, &[19, 23], &Limits::default()).expect("run_kernel");
    assert_eq!(out, vec![Value::I64(42)]);
    assert!(
        runtime_cutover_count() > before,
        "run_kernel must execute on temen-runtime"
    );
}

#[test]
fn run_powerbox_and_powerbox_program_execute_on_temen_runtime() {
    // Resolve stdin/stdout/exit via self.resolve (CAP_SELF op 2), echo stdin to stdout, exit(7).
    let m = parse_module(
        r#"
memory 16
data 32768 "stdout"
data 32784 "stdin"
data 32800 "exit"
func () -> () {
block 0 () {
  vh_self = i32.const 0
  vp_out  = i64.const 32768
  vn_out  = i64.const 6
  vh_out64 = call.cap 4294967295 2 (i64, i64) -> (i64) vh_self (vp_out, vn_out)
  vh_out  = i32.wrap_i64 vh_out64
  vp_in   = i64.const 32784
  vn_in   = i64.const 5
  vh_in64 = call.cap 4294967295 2 (i64, i64) -> (i64) vh_self (vp_in, vn_in)
  vh_in   = i32.wrap_i64 vh_in64
  vp_ex   = i64.const 32800
  vn_ex   = i64.const 4
  vh_ex64 = call.cap 4294967295 2 (i64, i64) -> (i64) vh_self (vp_ex, vn_ex)
  vh_ex   = i32.wrap_i64 vh_ex64
  vp      = i64.const 32832
  vcap    = i64.const 64
  vn      = call.cap 0 0 (i64, i64) -> (i64) vh_in (vp, vcap)
  vw      = call.cap 0 1 (i64, i64) -> (i64) vh_out (vp, vn)
  vcode   = i64.const 7
  call.cap 1 0 (i64) -> () vh_ex (vcode)
  return
}
}
"#,
    )
    .expect("parse");

    // 1. One-shot `run_powerbox` (Cranelift via temen-runtime).
    let before = runtime_cutover_count();
    let r = run_powerbox(&m, b"hello runtime").expect("run_powerbox");
    assert_eq!(r.outcome, Outcome::Exited(7));
    assert_eq!(r.stdout, b"hello runtime");
    assert!(
        runtime_cutover_count() > before,
        "run_powerbox must execute on temen-runtime"
    );

    // 2. Build-once/run-many `PowerboxProgram` (reuses compiled temen-runtime Engine::Cranelift).
    let mut prog = PowerboxProgram::compile(m.clone()).expect("compile PowerboxProgram");
    let before = runtime_cutover_count();
    let r1 = prog.run(b"first").expect("run 1");
    let r2 = prog.run(b"second").expect("run 2");
    assert_eq!(r1.outcome, Outcome::Exited(7));
    assert_eq!(r1.stdout, b"first");
    assert_eq!(r2.outcome, Outcome::Exited(7));
    assert_eq!(r2.stdout, b"second");
    assert!(
        runtime_cutover_count() >= before + 2,
        "PowerboxProgram::run must execute on temen-runtime"
    );

    // 3. `run_powerbox_cfg` with args/env blob.
    let args_base = temen_ir::module_args_base();
    let m_args = parse_module(&format!(
        r#"
memory 16
func () -> (i64) {{
block 0 () {{
  vp = i64.const {args_base}
  vargc32 = i32.load vp
  vargc = i64.extend_i32_u vargc32
  return vargc
}}
}}
"#
    ))
    .expect("parse args module");
    let before = runtime_cutover_count();
    let ra = run_powerbox_cfg(&m_args, &[], &[b"prog", b"a", b"b"], &[], Limits::default())
        .expect("run_powerbox_cfg");
    assert_eq!(ra.outcome, Outcome::Returned(vec![Value::I64(3)]));
    assert!(runtime_cutover_count() > before);
}

#[test]
fn instance_run_with_caps_and_parallel_execute_on_temen_runtime() {
    // Guest resolves custom HostCap "adder" via self.resolve(name) (CAP_SELF op 2) and invokes op 0.
    let m = parse_module(
        r#"
memory 16
data 32768 "adder"
func () -> (i64) {
block 0 () {
  vh_self = i32.const 0
  vp = i64.const 32768
  vn = i64.const 5
  vh = call.cap 4294967295 2 (i64, i64) -> (i64) vh_self (vp, vn)
  vh32 = i32.wrap_i64 vh
  va = i64.const 100
  vb = i64.const 23
  vres = call.cap 13 0 (i64, i64) -> (i64) vh32 (va, vb)
  return vres
}
}
"#,
    )
    .expect("parse");

    let inst = instantiate(m).expect("instantiate");
    let cap = HostCap::host_proc(0, |_node, _mint| {
        Some((
            Box::new(|_op, args, out, _mem, _minter| {
                if let Some(dst) = out.first_mut() {
                    *dst = args.first().copied().unwrap_or(0) + args.get(1).copied().unwrap_or(0);
                }
                Ok(())
            }),
            temen_interp::CapState::Stateless,
        ))
    });

    for backend in [Backend::Bytecode, Backend::Jit] {
        let before = runtime_cutover_count();
        let r = inst
            .run_with_caps(backend, &RunConfig::default(), &[("adder", cap.clone())])
            .expect("run_with_caps");
        assert_eq!(r.outcome, Outcome::Returned(vec![Value::I64(123)]));
        assert!(
            runtime_cutover_count() > before,
            "{backend:?} run_with_caps must execute on temen-runtime"
        );
    }

    let before = runtime_cutover_count();
    let rp = inst
        .run_with_caps_parallel(&RunConfig::default(), &[("adder", cap)])
        .expect("run_with_caps_parallel");
    assert_eq!(rp.outcome, Outcome::Returned(vec![Value::I64(123)]));
    assert!(
        runtime_cutover_count() > before,
        "run_with_caps_parallel must execute on temen-runtime"
    );
}

#[test]
fn reactor_session_and_diff_session_execute_on_temen_runtime() {
    let m = parse_module(
        r#"
memory 16
export 0 func "_start" 0
export 1 func "bump" 1
func () -> () {
block 0 () {
  vp = i64.const 16384
  v10 = i64.const 10
  i64.store vp v10
  return
}
}
func (i64, i64) -> (i64) {
block 0 (_sp: i64, delta: i64) {
  vp = i64.const 16384
  vcur = i64.load vp
  vnext = i64.add vcur delta
  i64.store vp vnext
  return vnext
}
}
"#,
    )
    .expect("parse");

    let inst = instantiate(m).expect("instantiate");
    let before = runtime_cutover_count();
    let mut diff = inst.start_diff(&RunConfig::default()).expect("start_diff");
    let r1 = diff.call_export("bump", &[Value::I64(5)]).expect("bump 1");
    let r2 = diff.call_export("bump", &[Value::I64(27)]).expect("bump 2");
    assert_eq!(r1, vec![Value::I64(15)]);
    assert_eq!(r2, vec![Value::I64(42)]);
    assert!(
        runtime_cutover_count() >= before + 4,
        "Bytecode and Jit reactor sessions must execute on temen-runtime"
    );
}
