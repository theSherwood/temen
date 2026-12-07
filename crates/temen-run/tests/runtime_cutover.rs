//! Stage 2e cutover tests (`#3204`): verify that `temen-run`'s core execution APIs
//! (`run_kernel`, `run_powerbox`, `PowerboxProgram`, `Instance::run`, `Instance::run_with_caps`,
//! `Instance::run_with_caps_parallel`, `Instance::start` / `Session` / `DiffSession`) actually
//! execute through `temen-runtime` (`Engine::Bytecode` & `Engine::Cranelift`) and preserve full
//! `HostCap` compatibility (`mem_fs`, custom `HostProc`, streams, exit, args/env).

use std::sync::{Arc, Mutex};
use temen_run::{
    external_proc_adapter_calls, instantiate, parse_module, run_kernel, run_powerbox,
    run_powerbox_cfg, runtime_cutover_count, Backend, HostCap, Limits, Outcome, PowerboxProgram,
    RunConfig, Value,
};

/// Serializes tests that exercise legacy `HostCap::host_proc` against tests asserting zero
/// `ExternalProcAdapter` calls so parallel `cargo test` threads never race on the global counter.
static ADAPTER_LOCK: Mutex<()> = Mutex::new(());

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
    let _guard = ADAPTER_LOCK.lock().unwrap_or_else(|e| e.into_inner());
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

    struct AdderCap;
    impl temen_runtime::CapHandler for AdderCap {
        fn call(
            &self,
            _domain: temen_kernel::DomainId,
            _ctx: temen_kernel::ContextId,
            _handle: i32,
            _type_id: u32,
            _op: u32,
            args: &[i64],
            _mem: Option<&dyn temen_kernel::GuestMem>,
        ) -> temen_kernel::CapOutcome {
            let sum = args.first().copied().unwrap_or(0) + args.get(1).copied().unwrap_or(0);
            temen_kernel::CapOutcome::Ready(vec![sum])
        }
    }
    let inst = instantiate(m).expect("instantiate");
    let cap = HostCap::cap_handler(0, || Arc::new(AdderCap));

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

#[test]
fn run_diff_and_bare_kernel_diff_execute_on_temen_runtime() {
    // 1. Powerbox `Instance::run_diff` executes its JIT lane on `temen-runtime`.
    let powerbox = parse_module(
        r#"
memory 16
export 0 func "_start" 0
func () -> (i64) {
block 0 () {
  v = i64.const 99
  return v
}
}
"#,
    )
    .expect("parse");
    let inst = instantiate(powerbox).expect("instantiate");
    let before = runtime_cutover_count();
    let r = inst.run_diff(&RunConfig::default()).expect("run_diff");
    assert_eq!(r.outcome, Outcome::Returned(vec![Value::I64(99)]));
    assert!(
        runtime_cutover_count() > before,
        "Instance::run_diff JIT lane must execute on temen-runtime"
    );

    // 2. Bare kernel `Instance::call` (`run_kernel_diff`) executes its JIT lane on `temen-runtime`.
    let kernel = parse_module(
        r#"
export 0 func "mul" 0
func (i64, i64) -> (i64) {
block 0 (a: i64, b: i64) {
  v = i64.mul a b
  return v
}
}
"#,
    )
    .expect("parse");
    let kinst = instantiate(kernel).expect("instantiate");
    let before = runtime_cutover_count();
    let kr = kinst
        .call("mul", &[Value::I64(6), Value::I64(7)])
        .expect("call mul");
    assert_eq!(kr.outcome, Outcome::Returned(vec![Value::I64(42)]));
    assert!(
        runtime_cutover_count() > before,
        "Instance::run_kernel_diff JIT lane must execute on temen-runtime"
    );
}

#[test]
fn address_space_and_shared_region_execute_on_temen_runtime() {
    // Mint a 64 KiB SharedRegion via addrspace op 5, map two aliases, verify cross-alias visibility.
    let m = parse_module(
        r#"
memory 18
data 16384 "addrspace"
export 0 func "_start" 0
func () -> (i64) {
block 0 () {
  vp = i64.const 16384
  vl = i64.const 9
  vas = self.resolve vp vl
  vlen = i64.const 65536
  vrh64 = call.cap 5 5 (i64) -> (i64) vas (vlen)
  vrh = i32.wrap_i64 vrh64
  va = i64.const 65536
  vb = i64.const 131072
  vz = i64.const 0
  vprot = i32.const 3
  _m0 = call.cap 4 0 (i64, i64, i64, i32) -> (i64) vrh (va, vz, vlen, vprot)
  _m1 = call.cap 4 0 (i64, i64, i64, i32) -> (i64) vrh (vb, vz, vlen, vprot)
  vval = i64.const 777
  i64.store va vval
  vgot = i64.load vb
  return vgot
}
}
"#,
    )
    .expect("parse");
    let inst = instantiate(m).expect("instantiate");
    for backend in [Backend::Bytecode, Backend::Jit] {
        let before = runtime_cutover_count();
        let r = inst
            .run(backend, &RunConfig::default())
            .expect("region round-trip");
        assert_eq!(r.outcome, Outcome::Returned(vec![Value::I64(777)]));
        assert!(
            runtime_cutover_count() > before,
            "{backend:?} AddressSpace/SharedRegion must execute on temen-runtime"
        );
    }
}

#[test]
fn offers_templates_iface_and_spawn_limit_execute_on_temen_runtime() {
    use temen_ir::{cap_id, FuncType, ValType};
    use temen_run::{instantiate_with_imports, Imports};

    // 1. Pure offer (`HostCap::offer_func`) and animated offer (`HostCap::offer_proc`).
    let provider = parse_module(
        r#"
memory 16
type 0 func (i64) -> (i64)
type 1 interface { inc: 0 }
export 0 interface "counter" 1 { inc: 0 }
export 1 interface "adder" 1 { inc: 1 }
func (i64) -> (i64) {
block 0 (x: i64) {
  vp = i64.const 16384
  vc = i64.load vp
  vn = i64.add vc x
  i64.store vp vn
  return vn
}
}
func (i64) -> (i64) {
block 0 (x: i64) {
  v1 = i64.const 1
  vr = i64.add x v1
  return vr
}
}
"#,
    )
    .expect("parse provider");

    let consumer = parse_module(
        r#"
import 0 "op" (i64) -> (i64)
export 0 func "_start" 0
func () -> (i64) {
block 0 () {
  v10 = i64.const 10
  va = call.import 0 (v10)
  v5 = i64.const 5
  vb = call.import 0 (v5)
  vr = i64.add va vb
  return vr
}
}
"#,
    )
    .expect("parse consumer");

    // Pure offer: (10+1) + (5+1) = 17.
    let pure_imports = Imports::new().provide(
        "op",
        HostCap::offer_func(&provider, "adder", 0).expect("offer_func"),
    );
    let pure_inst = instantiate_with_imports(consumer.clone(), pure_imports).expect("inst pure");
    for backend in [Backend::Bytecode, Backend::Jit] {
        let before = runtime_cutover_count();
        let r = pure_inst.run(backend, &RunConfig::default()).expect("pure");
        assert_eq!(r.outcome, Outcome::Returned(vec![Value::I64(17)]));
        assert!(runtime_cutover_count() > before);
    }

    // Animated offer: first call 0+10=10, second 10+5=15 -> 25.
    let anim_imports = Imports::new().provide(
        "op",
        HostCap::offer_proc(&provider, "counter", 0).expect("offer_proc"),
    );
    let anim_inst = instantiate_with_imports(consumer, anim_imports).expect("inst anim");
    for backend in [Backend::Bytecode, Backend::Jit] {
        let before = runtime_cutover_count();
        let r = anim_inst.run(backend, &RunConfig::default()).expect("anim");
        assert_eq!(r.outcome, Outcome::Returned(vec![Value::I64(25)]));
        assert!(runtime_cutover_count() > before);
    }

    // 2. Rebindable template (`HostCap::template` + `import.attach`).
    let tmpl_mod = parse_module(
        r#"
memory 16
data 16384 "hi"
data 16400 "sink"
import 0 "out" (i64, i64) -> (i64) rebindable
import 1 "sink" (i64, i64) -> (i64)
export 0 func "_start" 0
func () -> (i64) {
block 0 () {
  vnp = i64.const 16400
  vnl = i64.const 4
  vh = self.resolve vnp vnl
  vok = import.attach 0 vh
  vp = i64.const 16384
  vl = i64.const 2
  vn = call.import 0 (vp, vl)
  return vn
}
}
"#,
    )
    .expect("parse tmpl");
    let tmpl_imports = Imports::new()
        .provide("out", HostCap::template(cap_id::STREAM, 1))
        .provide("sink", HostCap::stdout());
    let tmpl_inst = instantiate_with_imports(tmpl_mod, tmpl_imports).expect("inst tmpl");
    for backend in [Backend::Bytecode, Backend::Jit] {
        let before = runtime_cutover_count();
        let r = tmpl_inst.run(backend, &RunConfig::default()).expect("tmpl");
        assert_eq!(r.outcome, Outcome::Returned(vec![Value::I64(2)]));
        assert_eq!(r.stdout, b"hi");
        assert!(runtime_cutover_count() > before);
    }

    // 3. Grouped `HostCap::iface` (HostVtable).
    let iface_mod = parse_module(
        r#"
memory 16
data 16384 "ok"
type 0 func (i64, i64) -> (i64)
type 1 interface { write: 0 }
import 0 interface "io" 1
export 0 func "_start" 0
func () -> (i64) {
block 0 () {
  vp = i64.const 16384
  vl = i64.const 2
  vn = call.import 0.write (vp, vl)
  return vn
}
}
"#,
    )
    .expect("parse iface");
    let rw = FuncType {
        params: vec![ValType::I64, ValType::I64],
        results: vec![ValType::I64],
    };
    let shape = temen_run::IfaceShape::new()
        .op("read", rw.clone())
        .op("write", rw);
    let iface_imports = Imports::new().provide("io", HostCap::iface_of(&shape, HostCap::stdout()));
    let iface_inst = instantiate_with_imports(iface_mod, iface_imports).expect("inst iface");
    for backend in [Backend::Bytecode, Backend::Jit] {
        let before = runtime_cutover_count();
        let r = iface_inst
            .run(backend, &RunConfig::default())
            .expect("iface");
        assert_eq!(r.outcome, Outcome::Returned(vec![Value::I64(2)]));
        assert_eq!(r.stdout, b"ok");
        assert!(runtime_cutover_count() > before);
    }

    // 4. Native `Limits { spawn: Some(1), .. }` ceiling (root occupies the 1 task slot).
    let spawn_mod = parse_module(
        r#"
export 0 func "_start" 0
func () -> (i32) {
block 0 () {
  v0 = i64.const 4096
  v1 = i64.const 0
  vt = thread.spawn 1 v0 v1
  return vt
}
}
func (i64, i64) -> (i64) {
block 0 (_sp: i64, _arg: i64) {
  vz = i64.const 0
  return vz
}
}
"#,
    )
    .expect("parse spawn");
    let spawn_inst = instantiate(spawn_mod).expect("inst spawn");
    let cfg = RunConfig {
        limits: Limits {
            spawn: Some(1),
            ..Limits::default()
        },
        ..RunConfig::default()
    };
    for backend in [Backend::Bytecode, Backend::Jit] {
        let before = runtime_cutover_count();
        let err = spawn_inst
            .run(backend, &cfg)
            .expect_err("spawn past Limits.spawn must trap");
        assert!(err.contains("ThreadFault"), "{backend:?}: {err}");
        assert!(runtime_cutover_count() > before);
    }
}

#[test]
fn debug_trap_backtrace_works_on_bytecode_and_cranelift_via_temen_runtime() {
    let m = parse_module(
        r#"
export 0 func "_start" 0
func () -> (i64) {
block 0 () {
  va = i64.const 10
  vb = i64.const 0
  vq = i64.div_s va vb
  return vq
}
}
debug.file 0 "demo.c"
debug.fname 0 "boom"
debug.loc 0 0 2 0 42 5
"#,
    )
    .expect("parse");
    let inst = instantiate(m).expect("instantiate");
    for backend in [Backend::Bytecode, Backend::Jit] {
        let before = runtime_cutover_count();
        let err = inst
            .run(backend, &RunConfig::default())
            .expect_err("must trap with DivByZero");
        assert!(
            runtime_cutover_count() > before,
            "{backend:?} must execute on temen-runtime"
        );
        assert!(err.contains("DivByZero"), "{backend:?}: {err}");
        assert!(
            err.contains("demo.c:42"),
            "{backend:?} must carry -g source backtrace: {err}"
        );
    }
}

#[test]
fn stage3b2_native_cap_handlers_bypass_external_proc_adapter() {
    let _guard = ADAPTER_LOCK.lock().unwrap_or_else(|e| e.into_inner());

    // 1. Direct `HostCap::cap_handler` reading & mutating guest memory via `temen_kernel::GuestMem`,
    //    verified across Bytecode, Cranelift, and TreeWalk (`run_diff`).
    struct UpperHandler;
    impl temen_runtime::CapHandler for UpperHandler {
        fn call(
            &self,
            _domain: temen_kernel::DomainId,
            _ctx: temen_kernel::ContextId,
            _handle: i32,
            _type_id: u32,
            _op: u32,
            args: &[i64],
            mem: Option<&dyn temen_kernel::GuestMem>,
        ) -> temen_kernel::CapOutcome {
            let Some(mem) = mem else {
                return temen_kernel::CapOutcome::Trap(temen_kernel::Trap::MemoryFault);
            };
            let ptr = args[0] as u64;
            let len = args[1] as usize;
            let mut buf = vec![0u8; len];
            if mem.read_bytes(ptr, &mut buf).is_err() {
                return temen_kernel::CapOutcome::Trap(temen_kernel::Trap::MemoryFault);
            }
            for b in &mut buf {
                b.make_ascii_uppercase();
            }
            if mem.write_bytes(ptr, &buf).is_err() {
                return temen_kernel::CapOutcome::Trap(temen_kernel::Trap::MemoryFault);
            }
            temen_kernel::CapOutcome::Ready(vec![len as i64])
        }
    }

    let m_upper = parse_module(
        r#"
memory 16
data 32768 "upper"
data 32784 "stdout"
data 32800 "hi!"
func () -> (i64) {
block 0 () {
  vh_self = i32.const 0
  vp_u = i64.const 32768
  vn_u = i64.const 5
  vh_u64 = call.cap 4294967295 2 (i64, i64) -> (i64) vh_self (vp_u, vn_u)
  vh_u = i32.wrap_i64 vh_u64
  vp_o = i64.const 32784
  vn_o = i64.const 6
  vh_o64 = call.cap 4294967295 2 (i64, i64) -> (i64) vh_self (vp_o, vn_o)
  vh_o = i32.wrap_i64 vh_o64
  vp = i64.const 32800
  vlen = i64.const 3
  vn = call.cap 13 0 (i64, i64) -> (i64) vh_u (vp, vlen)
  vw = call.cap 0 1 (i64, i64) -> (i64) vh_o (vp, vn)
  return vw
}
}
"#,
    )
    .expect("parse upper");
    let inst_upper = instantiate(m_upper).expect("inst upper");
    let cap_upper = HostCap::cap_handler(0, || Arc::new(UpperHandler));

    let ext_before = external_proc_adapter_calls();
    for backend in [Backend::Bytecode, Backend::Jit] {
        let cut_before = runtime_cutover_count();
        let r = inst_upper
            .run_with_caps(
                backend,
                &RunConfig::default(),
                &[("upper", cap_upper.clone())],
            )
            .expect("upper run");
        assert_eq!(r.outcome, Outcome::Returned(vec![Value::I64(3)]));
        assert_eq!(r.stdout, b"HI!");
        assert!(runtime_cutover_count() > cut_before);
    }
    assert_eq!(
        external_proc_adapter_calls(),
        ext_before,
        "HostCap::cap_handler must never touch ExternalProcAdapter"
    );

    // 2. `mem_fs`, `mem_fs_shared_cap`, and `host_fs`: open, write, seek, read, close.
    let m_fs = parse_module(
        r#"
memory 16
data 32768 "fs"
data 32784 "stdout"
data 32800 "note.txt"
data 32816 "hello"
func () -> (i64) {
block 0 () {
  vh_self = i32.const 0
  vp_fs = i64.const 32768
  vn_fs = i64.const 2
  vh_fs64 = call.cap 4294967295 2 (i64, i64) -> (i64) vh_self (vp_fs, vn_fs)
  vh_fs = i32.wrap_i64 vh_fs64
  vp_out = i64.const 32784
  vn_out = i64.const 6
  vh_out64 = call.cap 4294967295 2 (i64, i64) -> (i64) vh_self (vp_out, vn_out)
  vh_out = i32.wrap_i64 vh_out64
  vp_path = i64.const 32800
  vn_path = i64.const 8
  vflags = i64.const 19
  vfd = call.cap 13 0 (i64, i64, i64) -> (i64) vh_fs (vp_path, vn_path, vflags)
  vp_data = i64.const 32816
  vn_data = i64.const 5
  vw = call.cap 13 2 (i64, i64, i64) -> (i64) vh_fs (vfd, vp_data, vn_data)
  vz = i64.const 0
  vs = call.cap 13 3 (i64, i64, i64) -> (i64) vh_fs (vfd, vz, vz)
  vp_buf = i64.const 33000
  vr = call.cap 13 1 (i64, i64, i64) -> (i64) vh_fs (vfd, vp_buf, vn_data)
  vc = call.cap 13 4 (i64) -> (i64) vh_fs (vfd)
  vo = call.cap 0 1 (i64, i64) -> (i64) vh_out (vp_buf, vr)
  return vo
}
}
"#,
    )
    .expect("parse fs");
    let inst_fs = instantiate(m_fs).expect("inst fs");
    let shared_handle = temen_run::fs::MemFsHandle::new(false);
    let tmp_dir =
        std::env::temp_dir().join(format!("temen_stage3b2_host_fs_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp_dir);
    std::fs::create_dir_all(&tmp_dir).expect("mkdir temp host_fs");

    let ext_before = external_proc_adapter_calls();
    for (label, cap) in [
        ("mem_fs", temen_run::fs::mem_fs()),
        (
            "mem_fs_shared",
            temen_run::fs::mem_fs_shared_cap(&shared_handle),
        ),
        ("host_fs", temen_run::fs::host_fs(tmp_dir.clone())),
    ] {
        for backend in [Backend::Bytecode, Backend::Jit] {
            let cut_before = runtime_cutover_count();
            let r = inst_fs
                .run_with_caps(backend, &RunConfig::default(), &[("fs", cap.clone())])
                .unwrap_or_else(|e| panic!("{label} on {backend:?}: {e}"));
            assert_eq!(r.outcome, Outcome::Returned(vec![Value::I64(5)]));
            assert_eq!(r.stdout, b"hello");
            assert!(runtime_cutover_count() > cut_before);
        }
    }
    let (files, _) = shared_handle.seed();
    assert!(
        files
            .iter()
            .any(|(k, v)| k == "note.txt" && v.as_slice() == b"hello"),
        "mem_fs_shared_cap writes must persist on MemFsHandle"
    );
    let _ = std::fs::remove_dir_all(&tmp_dir);
    assert_eq!(
        external_proc_adapter_calls(),
        ext_before,
        "mem_fs / mem_fs_shared_cap / host_fs must never touch ExternalProcAdapter"
    );

    // 3. `scripted_exec` and `domain_exec` via native `CapHandler`.
    let m_exec = parse_module(
        r#"
memory 16
data 32768 "exec"
data 32784 "stdout"
data 32800 "greet"
func () -> (i64) {
block 0 () {
  vh_self = i32.const 0
  vp_ex = i64.const 32768
  vn_ex = i64.const 4
  vh_ex64 = call.cap 4294967295 2 (i64, i64) -> (i64) vh_self (vp_ex, vn_ex)
  vh_ex = i32.wrap_i64 vh_ex64
  vp_out = i64.const 32784
  vn_out = i64.const 6
  vh_out64 = call.cap 4294967295 2 (i64, i64) -> (i64) vh_self (vp_out, vn_out)
  vh_out = i32.wrap_i64 vh_out64
  vp_cmd = i64.const 32800
  vn_cmd = i64.const 5
  vz = i64.const 0
  vjob = call.cap 13 0 (i64, i64, i64, i64) -> (i64) vh_ex (vp_cmd, vn_cmd, vz, vz)
  vp_buf = i64.const 33000
  vcap = i64.const 64
  vn = call.cap 13 1 (i64, i64, i64) -> (i64) vh_ex (vjob, vp_buf, vcap)
  vw = call.cap 0 1 (i64, i64) -> (i64) vh_out (vp_buf, vn)
  vst = call.cap 13 3 (i64) -> (i64) vh_ex (vjob)
  vc = call.cap 13 4 (i64) -> (i64) vh_ex (vjob)
  return vst
}
}
"#,
    )
    .expect("parse exec");
    let inst_exec = instantiate(m_exec).expect("inst exec");

    let cap_scripted = temen_run::exec::scripted_exec(vec![temen_run::exec::ScriptedEntry {
        argv_prefix: vec!["greet".into()],
        stdout: b"yo".to_vec(),
        stderr: Vec::new(),
        exit: 11,
    }]);

    let child_mod = parse_module(
        r#"
memory 16
data 32768 "stdout"
data 32784 "yo"
func () -> (i64) {
block 0 () {
  vh_self = i32.const 0
  vp_o = i64.const 32768
  vn_o = i64.const 6
  vh_o64 = call.cap 4294967295 2 (i64, i64) -> (i64) vh_self (vp_o, vn_o)
  vh_o = i32.wrap_i64 vh_o64
  vp = i64.const 32784
  vn = i64.const 2
  vw = call.cap 0 1 (i64, i64) -> (i64) vh_o (vp, vn)
  vrc = i64.const 11
  return vrc
}
}
"#,
    )
    .expect("parse child");
    let cap_domain = temen_run::exec::domain_exec(vec![temen_run::exec::DomainProgram {
        name: "greet".into(),
        instance: Arc::new(instantiate(child_mod).expect("inst child")),
        limits: Limits::default(),
    }]);

    let ext_before = external_proc_adapter_calls();
    for (label, cap) in [("scripted_exec", cap_scripted), ("domain_exec", cap_domain)] {
        for backend in [Backend::Bytecode, Backend::Jit] {
            let cut_before = runtime_cutover_count();
            let r = inst_exec
                .run_with_caps(backend, &RunConfig::default(), &[("exec", cap.clone())])
                .unwrap_or_else(|e| panic!("{label} on {backend:?}: {e}"));
            assert_eq!(r.outcome, Outcome::Returned(vec![Value::I64(11)]));
            assert_eq!(r.stdout, b"yo");
            assert!(runtime_cutover_count() > cut_before);
        }
    }
    assert_eq!(
        external_proc_adapter_calls(),
        ext_before,
        "scripted_exec and domain_exec must never touch ExternalProcAdapter"
    );

    // 4. `posix::net_cap` via native `temen_posix::net_cap_handler`.
    let m_net = parse_module(
        r#"
memory 16
data 32768 "net"
func () -> (i64) {
block 0 () {
  vh_self = i32.const 0
  vp = i64.const 32768
  vn = i64.const 3
  vh64 = call.cap 4294967295 2 (i64, i64) -> (i64) vh_self (vp, vn)
  vh = i32.wrap_i64 vh64
  vbadfd = i64.const 999
  vhow = i64.const 2
  vrc = call.cap 13 3 (i64, i64) -> (i64) vh (vbadfd, vhow)
  return vrc
}
}
"#,
    )
    .expect("parse net");
    let inst_net = instantiate(m_net).expect("inst net");
    let (pcap, posix) = temen_run::posix::posix_cap(0, 0, Vec::new());
    let ncap = temen_run::posix::net_cap(&posix);
    let ext_before = external_proc_adapter_calls();
    for backend in [Backend::Bytecode, Backend::Jit] {
        let cut_before = runtime_cutover_count();
        let r = inst_net
            .run_with_caps(
                backend,
                &RunConfig::default(),
                &[("posix", pcap.clone()), ("net", ncap.clone())],
            )
            .unwrap_or_else(|e| panic!("net_cap on {backend:?}: {e}"));
        assert_eq!(
            r.outcome,
            Outcome::Returned(vec![Value::I64(temen_ir::errno::EBADF)])
        );
        assert!(runtime_cutover_count() > cut_before);
    }
    assert_eq!(
        external_proc_adapter_calls(),
        ext_before,
        "posix::net_cap must never touch ExternalProcAdapter"
    );
}

#[test]
fn stage3b3_mem_hooks_shadow_code_cache_instantiator_and_nim_noc_execute_on_temen_runtime() {
    // 1. `Instance::with_mem_hooks`: observes accesses and supports veto traps on temen-runtime.
    let m_hooks = parse_module(
        r#"
memory 16
func () -> (i64) {
block 0 () {
  vp = i64.const 16384
  vv = i64.const 99
  i64.store vp vv
  vr = i64.load vp
  return vr
}
}
"#,
    )
    .expect("parse mem_hooks");
    let seen = Arc::new(Mutex::new(Vec::new()));
    let seen_cb = Arc::clone(&seen);
    let hooked = instantiate(m_hooks)
        .expect("inst mem_hooks")
        .with_mem_hooks(move || {
            let s = Arc::clone(&seen_cb);
            Box::new(move |ev| {
                s.lock().unwrap().push(ev);
                Ok(())
            })
        })
        .expect("with_mem_hooks");
    for backend in [Backend::Bytecode, Backend::Jit] {
        seen.lock().unwrap().clear();
        let cut_before = runtime_cutover_count();
        let r = hooked
            .run(backend, &RunConfig::default())
            .unwrap_or_else(|e| panic!("mem_hooks on {backend:?}: {e}"));
        assert_eq!(r.outcome, Outcome::Returned(vec![Value::I64(99)]));
        assert_eq!(
            seen.lock().unwrap().len(),
            2,
            "1 store + 1 load on {backend:?}"
        );
        assert!(
            runtime_cutover_count() > cut_before,
            "with_mem_hooks on {backend:?} must execute on temen-runtime"
        );
    }

    // 2. Durable shadow module (`memory 17 shadow 65536 69632`) executes natively on temen-runtime.
    let m_shadow = parse_module(
        r#"
memory 17 shadow 65536 69632
func () -> (i64) {
block 0 () {
  vp = i64.const 16384
  vv = i64.const 77
  i64.store vp vv
  vr = i64.load vp
  return vr
}
}
"#,
    )
    .expect("parse shadow");
    let inst_shadow = instantiate(m_shadow).expect("inst shadow");
    for backend in [Backend::Bytecode, Backend::Jit] {
        let cut_before = runtime_cutover_count();
        let r = inst_shadow
            .run(backend, &RunConfig::default())
            .unwrap_or_else(|e| panic!("shadow on {backend:?}: {e}"));
        assert_eq!(r.outcome, Outcome::Returned(vec![Value::I64(77)]));
        assert!(
            runtime_cutover_count() > cut_before,
            "durable shadow module on {backend:?} must execute on temen-runtime"
        );
    }

    // 3. `RunConfig { jit_code: Some(JitCodeCache::default()), .. }` compiles once and reuses
    //    natively on temen-runtime.
    let m_cached = parse_module(
        r#"
memory 16
func () -> (i64) {
block 0 () {
  v = i64.const 1234
  return v
}
}
"#,
    )
    .expect("parse cached");
    let inst_cached = instantiate(m_cached).expect("inst cached");
    let cache = temen_run::JitCodeCache::default();
    let cached_cfg = RunConfig {
        jit_code: Some(cache.clone()),
        ..RunConfig::default()
    };
    let cut_before = runtime_cutover_count();
    let r1 = inst_cached
        .run(Backend::Jit, &cached_cfg)
        .expect("cached run 1");
    let r2 = inst_cached
        .run(Backend::Jit, &cached_cfg)
        .expect("cached run 2");
    assert_eq!(r1.outcome, Outcome::Returned(vec![Value::I64(1234)]));
    assert_eq!(r2.outcome, Outcome::Returned(vec![Value::I64(1234)]));
    assert_eq!(
        cache.compiled(),
        1,
        "JitCodeCache must deduplicate root compiles"
    );
    assert!(
        runtime_cutover_count() >= cut_before + 2,
        "cached JitCodeCache runs must execute on temen-runtime"
    );

    // 4. Native `HostCap::instantiator()`, `HostCap::module(...)`, and `HostCap::module_loader()`.
    let m_mod = Arc::new(
        parse_module(
            r#"
memory 16
func (i64) -> (i64) {
block 0 (x: i64) {
  return x
}
}
"#,
        )
        .expect("parse child mod"),
    );
    let m_caps = parse_module(
        r#"
memory 16
data 32768 "vm"
data 32784 "child"
data 32800 "ml"
func () -> (i64) {
block 0 () {
  vh_self = i32.const 0
  vp0 = i64.const 32768
  vl0 = i64.const 2
  h0 = call.cap 4294967295 2 (i64, i64) -> (i64) vh_self (vp0, vl0)
  vp1 = i64.const 32784
  vl1 = i64.const 5
  h1 = call.cap 4294967295 2 (i64, i64) -> (i64) vh_self (vp1, vl1)
  vp2 = i64.const 32800
  vl2 = i64.const 2
  h2 = call.cap 4294967295 2 (i64, i64) -> (i64) vh_self (vp2, vl2)
  h1_32 = i32.wrap_i64 h1
  wlog2 = call.cap 8 1 () -> (i64) h1_32 ()
  vsum = i64.add h0 h2
  vgt = i64.gt_s vsum wlog2
  vgt64 = i64.extend_i32_u vgt
  vres = i64.add wlog2 vgt64
  return vres
}
}
"#,
    )
    .expect("parse caps mod");
    let inst_caps = instantiate(m_caps).expect("inst caps");
    for backend in [Backend::Bytecode, Backend::Jit] {
        let cut_before = runtime_cutover_count();
        let r = inst_caps
            .run_with_caps(
                backend,
                &RunConfig::default(),
                &[
                    ("vm", HostCap::instantiator()),
                    ("child", HostCap::module(Arc::clone(&m_mod))),
                    ("ml", HostCap::module_loader()),
                ],
            )
            .unwrap_or_else(|e| panic!("native HostCap on {backend:?}: {e}"));
        assert_eq!(r.outcome, Outcome::Returned(vec![Value::I64(17)]));
        assert!(
            runtime_cutover_count() > cut_before,
            "HostCap::instantiator/module/module_loader on {backend:?} must execute on temen-runtime"
        );
    }

    // 5. `nim_noc_run` executes natively on `temen-runtime` for Bytecode & Jit with `JitCodeCache`.
    let m_nim = parse_module(
        r#"
memory 17
import 0 "__px_write" (i64, i64, i64) -> (i64)
import 1 "__px_exit" (i64) -> ()
data 32768 "nim-rt"
func () -> () {
block 0 () {
  vfd = i64.const 1
  vp = i64.const 32768
  vn = i64.const 6
  vw = call.import 0 (vfd, vp, vn)
  vc = i64.const 0
  call.import 1 (vc)
  return
}
}
"#,
    )
    .expect("parse nim");
    let nim_cache = temen_run::JitCodeCache::default();
    for backend in [Backend::Bytecode, Backend::Jit] {
        let posix = temen_posix::Posix::new_runtime(0, 0, Vec::new());
        let cut_before = runtime_cutover_count();
        let out = temen_run::nim_noc_run(
            m_nim.clone(),
            &posix,
            &["prog".to_string()],
            &temen_run::ExecGrants::default(),
            backend,
            Some(&nim_cache),
            Some(1),
        )
        .unwrap_or_else(|e| panic!("nim_noc_run on {backend:?}: {e}"));
        assert_eq!(out, Outcome::Exited(0));
        assert_eq!(posix.stdout(), b"nim-rt");
        assert!(
            runtime_cutover_count() > cut_before,
            "nim_noc_run on {backend:?} must execute on temen-runtime"
        );
    }
    assert_eq!(
        nim_cache.compiled(),
        2,
        "1 bytecode + 1 cranelift entry in shared JitCodeCache"
    );
}

#[test]
fn stage3b4_cranelift_fork_auto_instrument_and_demand_paging_execute_on_temen_runtime() {
    // 1. `nim_noc_run` with POSIX `fork()` + `waitpid()` runs natively on `temen-runtime` for
    //    BOTH `Backend::Bytecode` and `Backend::Jit` (auto-instrumenting Cranelift via
    //    `temen_durable::TransformOpts::fork` without falling back to legacy `jit_proc`).
    let m_fork = parse_module(
        r#"
memory 18 shadow 65536 81920
import 0 "__px_fork" (i64) -> (i64)
import 1 "__px_waitpid" (i64, i64, i64) -> (i64)
import 2 "__px_write" (i64, i64, i64) -> (i64)
import 3 "__px_exit" (i64) -> ()
data 32768 "child:"
data 32784 "parent"
func () -> () {
block 0 () {
  vz = i64.const 0
  vpid = call.import 0 (vz)
  vis_child = i64.eq vpid vz
  br_if vis_child 1() 2(vpid)
}
block 1 () {
  vfd = i64.const 1
  vp = i64.const 32768
  vn = i64.const 6
  vw = call.import 2 (vfd, vp, vn)
  vc = i64.const 42
  call.import 3 (vc)
  return
}
block 2 (cpid: i64) {
  vst_ptr = i64.const 33000
  vopts = i64.const 0
  vw = call.import 1 (cpid, vst_ptr, vopts)
  vfd = i64.const 1
  vp = i64.const 32784
  vn = i64.const 6
  vwr = call.import 2 (vfd, vp, vn)
  vst = i32.load vst_ptr
  vshift = i32.const 8
  vcode32 = i32.shr_u vst vshift
  vcode = i64.extend_i32_u vcode32
  call.import 3 (vcode)
  return
}
}
"#,
    )
    .expect("parse fork module");
    let fork_cache = temen_run::JitCodeCache::default();
    for backend in [Backend::Bytecode, Backend::Jit] {
        let posix = temen_posix::Posix::new_runtime(0, 0, Vec::new());
        let cut_before = runtime_cutover_count();
        let out = temen_run::nim_noc_run(
            m_fork.clone(),
            &posix,
            &["prog".to_string()],
            &temen_run::ExecGrants::default(),
            backend,
            Some(&fork_cache),
            Some(2),
        )
        .unwrap_or_else(|e| panic!("nim_noc_run fork on {backend:?}: {e}"));
        assert_eq!(out, Outcome::Exited(42), "{backend:?}");
        assert_eq!(posix.stdout(), b"child:parent", "{backend:?}");
        assert!(
            runtime_cutover_count() > cut_before,
            "nim_noc_run fork on {backend:?} must execute natively on temen-runtime"
        );
    }

    // 2. Native `HostCap::instantiator()` + `HostCap::module(...)` §2.2 demand-paged child runs
    //    natively on `temen-runtime` across Bytecode Coop, Bytecode Parallel, and Cranelift Jit.
    let m_pager = parse_module(
        r#"
memory 17
data 16384 "vm"
data 16400 "budget"
data 16448 "child"
type 0 func (i64) -> (i64)
type 1 interface { page: 0 }
export 0 interface "pager" 1 { page: 2 }
export 0 func "child" 1
func 0 () -> (i32) {
block 0 () {
  vp = i64.const 16384
  vl = i64.const 2
  vh = self.resolve vp vl
  vbp = i64.const 16400
  vbl = i64.const 6
  vb = self.resolve vbp vbl
  vcp = i64.const 16448
  vcl = i64.const 5
  vcm = self.resolve vcp vcl
  vr0_p = i64.const 17408
  vr0_v = i64.const 17
  i64.store vr0_p vr0_v
  vrm = i64.const 17416
  i32.store vrm vcm
  vrb = i64.const 17420
  i32.store vrb vb
  vr48 = i64.const 17456
  vr48_v = i64.const 4294967295
  i64.store vr48 vr48_v
  vch = call.cap 6 17 (i64) -> (i32) vh (vr0_p)
  vz = i32.const 0
  vs = svc.wait vz
  vj_st, vj = call.cap 6 1 (i32) -> (i64, i64) vh (vch)
  vk = i64.const 1000
  vsk = i64.mul vs vk
  vt = i64.add vj vsk
  vc = i32.wrap_i64 vt
  return vc
}
}
func 1 (i64) -> (i64) {
block 0 (v0: i64) {
  va = i64.const 20000
  vb = i32.load8_u va
  vw = i64.extend_i32_u vb
  return vw
}
}
func 2 (i64) -> (i64) {
block 0 (vaddr: i64) {
  voff = i64.const 40000
  vsrc = i64.add vaddr voff
  vb = i32.const 77
  i32.store8 vsrc vb
  return vsrc
}
}
"#,
    )
    .expect("parse pager module");
    let child_img = Arc::new(temen_ir::child_image_at(&m_pager, 1).expect("child image"));
    let inst = instantiate(m_pager).expect("inst pager");
    let caps = [
        ("vm", HostCap::instantiator()),
        ("budget", HostCap::detached_budget(1 << 20)),
        ("child", HostCap::module(child_img)),
    ];
    for backend in [Some(Backend::Bytecode), Some(Backend::Jit), None] {
        let cut_before = runtime_cutover_count();
        let r = match backend {
            Some(b) => inst.run_with_caps(b, &RunConfig::default(), &caps),
            None => inst.run_with_caps_parallel(&RunConfig::default(), &caps),
        }
        .unwrap_or_else(|e| panic!("demand-paged child on {backend:?}: {e}"));
        assert_eq!(
            r.outcome,
            Outcome::Returned(vec![Value::I32(1077)]),
            "{backend:?}"
        );
        assert!(
            runtime_cutover_count() > cut_before,
            "demand-paged child on {backend:?} must execute natively on temen-runtime"
        );
    }
}

#[test]
fn stage3b5_code_dir_channel_budget_jit_and_posix_execute_on_temen_runtime() {
    // 1. `limits.channel` folds into `temen-kernel`'s 3-dimension `mem` budget instead of falling
    //    back to the legacy host path.
    let m_add = parse_module(
        r#"
memory 16
func () -> (i64) {
block 0 () {
  va = i64.const 19
  vb = i64.const 23
  vc = i64.add va vb
  return vc
}
}
"#,
    )
    .expect("parse add");
    let inst_add = instantiate(m_add.clone()).expect("inst add");
    let chan_cfg = RunConfig {
        limits: Limits {
            channel: Some(1 << 20),
            ..Limits::default()
        },
        ..RunConfig::default()
    };
    for backend in [Backend::Bytecode, Backend::Jit] {
        let cut_before = runtime_cutover_count();
        let r = inst_add
            .run_with_caps(backend, &chan_cfg, &[])
            .unwrap_or_else(|e| panic!("limits.channel on {backend:?}: {e}"));
        assert_eq!(
            r.outcome,
            Outcome::Returned(vec![Value::I64(42)]),
            "{backend:?}"
        );
        assert!(
            runtime_cutover_count() > cut_before,
            "limits.channel on {backend:?} must execute natively on temen-runtime"
        );
    }

    // 2. `JitCodeCache::kept_in(dir)` replays validated `kernel_engine` machine code from disk
    //    across fresh caches on `temen-runtime` (zero Cranelift guest compiles on warm hit).
    #[cfg(unix)]
    {
        let dir = std::env::temp_dir().join(format!(
            "temen-stage3b5-codedir-{}-{}",
            std::process::id(),
            runtime_cutover_count()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        let cold_cache = temen_run::JitCodeCache::kept_in(&dir).expect("open cold CodeDir");
        let cold_cfg = RunConfig {
            jit_code: Some(cold_cache.clone()),
            ..RunConfig::default()
        };
        let cut_before = runtime_cutover_count();
        let r1 = inst_add
            .run_with_caps(Backend::Jit, &cold_cfg, &[])
            .expect("cold CodeDir run");
        assert_eq!(r1.outcome, Outcome::Returned(vec![Value::I64(42)]));
        assert!(runtime_cutover_count() > cut_before);
        assert_eq!(
            cold_cache.disk_replays(),
            0,
            "cold CodeDir run must compile fresh and populate disk cache"
        );

        // Second completely fresh in-memory cache over the same on-disk `CodeDir`: validates and
        // replays the persisted machine code without invoking Cranelift guest codegen.
        let warm_cache = temen_run::JitCodeCache::kept_in(&dir).expect("open warm CodeDir");
        let warm_cfg = RunConfig {
            jit_code: Some(warm_cache.clone()),
            ..RunConfig::default()
        };
        let cut_before = runtime_cutover_count();
        let r2 = inst_add
            .run_with_caps(Backend::Jit, &warm_cfg, &[])
            .expect("warm CodeDir replay run");
        assert_eq!(r2.outcome, Outcome::Returned(vec![Value::I64(42)]));
        assert!(
            runtime_cutover_count() > cut_before,
            "CodeDir warm replay must execute natively on temen-runtime"
        );
        assert_eq!(
            warm_cache.disk_replays(),
            1,
            "warm CodeDir replay must load validated bytes from disk without compiling"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    // 3. `HostCap::budget` + `HostCap::jit` execute natively on `temen-runtime` across Bytecode
    //    and Jit without falling back to `temen_interp::Host`.
    let m_caps = parse_module(
        r#"
memory 16
data 32768 "budget"
data 32784 "jit"
func () -> (i64) {
block 0 () {
  vp = i64.const 32768
  vl = i64.const 6
  vb = self.resolve vp vl
  vdim = i64.const 1
  vmem = call.cap 14 1 (i64) -> (i64) vb (vdim)
  vjp = i64.const 32784
  vjl = i64.const 3
  vj = self.resolve vjp vjl
  vz = i32.const 0
  vok = i32.ge_s vj vz
  vok64 = i64.extend_i32_u vok
  vout = i64.add vmem vok64
  return vout
}
}
"#,
    )
    .expect("parse budget+jit module");
    let jit_cap = HostCap::jit(Arc::new(m_caps.clone()), 4, 8, 1 << 20);
    let inst_caps = instantiate(m_caps).expect("inst budget+jit");
    let caps = [
        (
            "budget",
            HostCap::budget(Some(100_000), Some(1 << 20), Some(4)),
        ),
        ("jit", jit_cap),
    ];
    for backend in [Backend::Bytecode, Backend::Jit] {
        let cut_before = runtime_cutover_count();
        let r = inst_caps
            .run_with_caps(backend, &RunConfig::default(), &caps)
            .unwrap_or_else(|e| panic!("HostCap::budget+jit on {backend:?}: {e}"));
        assert_eq!(
            r.outcome,
            Outcome::Returned(vec![Value::I64((1 << 20) + 1)]),
            "{backend:?}"
        );
        assert!(
            runtime_cutover_count() > cut_before,
            "HostCap::budget+jit on {backend:?} must execute natively on temen-runtime"
        );
    }
}

#[test]
fn stage3b6_host_fs_mmap_coop_session_and_limits_maps_execute_on_temen_runtime() {
    let _guard = ADAPTER_LOCK.lock().unwrap_or_else(|e| e.into_inner());

    // 1. `host_fs_mmap` (`FS_MAP_REGION`) mints a file-backed `SharedRegion` natively on
    //    `temen-runtime` (`Bytecode` and `Jit`), aliasing real on-disk bytes without touching
    //    `ExternalProcAdapter`.
    #[cfg(unix)]
    {
        let dir = std::env::temp_dir().join(format!(
            "temen-stage3b6-mmap-{}-{}",
            std::process::id(),
            runtime_cutover_count()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("mkdir mmap dir");
        let file_path = dir.join("data.bin");

        let m_mmap = parse_module(
            r#"
memory 18
data 16384 "fs"
data 16400 "data.bin"
func () -> (i64) {
block 0 () {
  vp_fs = i64.const 16384
  vl_fs = i64.const 2
  vh_fs = self.resolve vp_fs vl_fs
  vp_p = i64.const 16400
  vl_p = i64.const 8
  vflags = i64.const 3
  vfd = call.cap 13 0 (i64, i64, i64) -> (i64) vh_fs (vp_p, vl_p, vflags)
  vz = i64.const 0
  vlen = i64.const 65536
  vrh64 = call.cap 13 13 (i64, i64, i64) -> (i64) vh_fs (vfd, vz, vlen)
  vrh = i32.wrap_i64 vrh64
  vaddr = i64.const 65536
  vprot = i32.const 3
  _m = call.cap 4 0 (i64, i64, i64, i32) -> (i64) vrh (vaddr, vz, vlen, vprot)
  vcur = i64.load vaddr
  vone = i64.const 1
  vnext = i64.add vcur vone
  i64.store vaddr vnext
  return vcur
}
}
"#,
        )
        .expect("parse mmap module");
        let inst_mmap = instantiate(m_mmap).expect("inst mmap");
        let ext_before = external_proc_adapter_calls();
        let initial: u64 = 0x1122_3344_5566_7788;
        for (i, backend) in [Backend::Bytecode, Backend::Jit].into_iter().enumerate() {
            let seed = initial + (i as u64) * 10;
            let mut bytes = vec![0u8; 4096];
            bytes[..8].copy_from_slice(&seed.to_le_bytes());
            std::fs::write(&file_path, &bytes).expect("seed data.bin");

            let cut_before = runtime_cutover_count();
            let cap = temen_run::fs::host_fs_mmap(dir.clone());
            let r = inst_mmap
                .run_with_caps(backend, &RunConfig::default(), &[("fs", cap)])
                .unwrap_or_else(|e| panic!("host_fs_mmap on {backend:?}: {e}"));
            assert_eq!(r.outcome, Outcome::Returned(vec![Value::I64(seed as i64)]));
            assert!(
                runtime_cutover_count() > cut_before,
                "host_fs_mmap on {backend:?} must execute natively on temen-runtime"
            );

            let after = std::fs::read(&file_path).expect("read back data.bin");
            let on_disk = u64::from_le_bytes(after[..8].try_into().unwrap());
            assert_eq!(
                on_disk,
                seed + 1,
                "host_fs_mmap store on {backend:?} must alias the real on-disk file"
            );
        }
        assert_eq!(
            external_proc_adapter_calls(),
            ext_before,
            "host_fs_mmap must never touch ExternalProcAdapter"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    // 2. `Instance::open_coop_session` runs natively on `temen-runtime` for both `parallel = false`
    //    and `parallel = true`, parking on `HostCap::declared_cap` and resuming via `answer_cap`.
    let m_coop = parse_module(
        r#"
memory 16
data 16384 "ask"
export 0 func "_start" 0
func () -> (i32) {
block 0 () {
  vp = i64.const 16384
  vl = i64.const 3
  vh = self.resolve vp vl
  varg = i64.const 7
  vr = call.cap 13 1 (i64) -> (i64) vh (varg)
  vc = i32.wrap_i64 vr
  return vc
}
}
"#,
    )
    .expect("parse coop");
    let inst_coop = instantiate(m_coop).expect("inst coop");
    for parallel in [false, true] {
        let hub = temen_runtime::DeclaredCapHub::new();
        let cfg = RunConfig {
            parallel,
            ..RunConfig::default()
        };
        let cut_before = runtime_cutover_count();
        let mut session = inst_coop
            .open_coop_session(
                &cfg,
                &[("ask", HostCap::declared_cap(Arc::clone(&hub), "ask", 1))],
            )
            .unwrap_or_else(|e| panic!("open_coop_session(parallel={parallel}): {e}"));
        assert!(
            runtime_cutover_count() > cut_before,
            "CoopSession(parallel={parallel}) must execute natively on temen-runtime"
        );
        let id = match session.pump().expect("pump 1") {
            temen_run::SessionStep::CapPark { id } => id,
            other => panic!("parallel={parallel}: expected CapPark, got {other:?}"),
        };
        let req = hub.get(id).expect("hub recorded CapPark request");
        assert_eq!(req.args.as_slice(), &[7]);
        assert!(session.answer_cap(id, 42));
        match session.pump().expect("pump 2") {
            temen_run::SessionStep::Done(outcome) => {
                assert_eq!(outcome, Outcome::Returned(vec![Value::I32(42)]));
            }
            other => panic!("parallel={parallel}: expected Done, got {other:?}"),
        }
    }

    // 3. `Limits { maps: Some(16), .. }` no longer falls back to the legacy path.
    let m_maps = parse_module(
        r#"
memory 16
func () -> (i64) {
block 0 () {
  v = i64.const 42
  return v
}
}
"#,
    )
    .expect("parse maps");
    let inst_maps = instantiate(m_maps).expect("inst maps");
    let maps_cfg = RunConfig {
        limits: Limits {
            maps: Some(16),
            ..Limits::default()
        },
        ..RunConfig::default()
    };
    for backend in [Backend::Bytecode, Backend::Jit] {
        let cut_before = runtime_cutover_count();
        let r = inst_maps
            .run_with_caps(backend, &maps_cfg, &[])
            .unwrap_or_else(|e| panic!("limits.maps on {backend:?}: {e}"));
        assert_eq!(r.outcome, Outcome::Returned(vec![Value::I64(42)]));
        assert!(
            runtime_cutover_count() > cut_before,
            "limits.maps on {backend:?} must execute natively on temen-runtime"
        );
    }
}

#[cfg(feature = "legacy-host")]
mod legacy_cutover {
    use super::*;

    /// Stage 3b-7 (`#3191`): `JitSession` and `jit_kernel::run_fresh` both execute natively on
    /// `temen-runtime` (`Engine::Cranelift`).
    #[test]
    fn stage3b7_jitsession_and_jit_kernel_execute_on_temen_runtime() {
        // 1. `JitSession`: compile once, retain window state across prompts, re-arm fuel per prompt.
        let m_sess = parse_module(
            r#"
memory 16
func (i64) -> (i64) {
block 0 (delta: i64) {
  vp = i64.const 16384
  vcur = i64.load vp
  vnext = i64.add vcur delta
  i64.store vp vnext
  return vnext
}
}
"#,
        )
        .expect("parse session module");
        let cut_before = runtime_cutover_count();
        let mut sess = temen_run::JitSession::new(
            &m_sess,
            0,
            temen_ir::default_reserved_log2(),
            8,
            0,
            0,
            temen_interp::Host::new(),
        )
        .expect("JitSession::new");
        let r1 = sess.run_prompt(&[10]).expect("run 1");
        let r2 = sess.run_prompt(&[32]).expect("run 2");
        assert_eq!(r1, temen_jit::JitOutcome::Returned(vec![10]));
        assert_eq!(r2, temen_jit::JitOutcome::Returned(vec![42]));
        assert!(
            runtime_cutover_count() > cut_before,
            "JitSession must execute natively on temen-runtime"
        );

        // 2. Multi-vCPU thread + futex notify parity on temen-runtime via `jit_cap_run`.
        let m_kern = parse_module(
            r#"
memory 16
func () -> (i64) {
block 0 () {
  vz = i64.const 0
  vh = thread.spawn 1 vz vz
  vst, vv = thread.join vh
  return vv
}
}
func (i64, i64) -> (i64) {
block 0 (a: i64, b: i64) {
  vnull = i64.const 0
  vunaligned = i64.const 16386
  vpast = i64.const 65536
  vone = i32.const 1
  vn0 = atomic.notify vnull vone
  vn1 = atomic.notify vunaligned vone
  vn2 = atomic.notify vpast vone
  vs0 = i32.add vn0 vn1
  vs1 = i32.add vs0 vn2
  vs64 = i64.extend_i32_u vs1
  v42 = i64.const 42
  vr = i64.add vs64 v42
  return vr
}
}
"#,
        )
        .expect("parse kernel module");
        let cut_before = runtime_cutover_count();
        let mut host = temen_interp::Host::new();
        let (out, _) = temen_run::jit_cap_run(
            &m_kern,
            0,
            &[],
            &temen_interp::MemLayout::image(Vec::new()),
            temen_ir::DEFAULT_RESERVED_LOG2,
            0,
            &mut host,
            None,
        )
        .expect("jit_cap_run");
        assert_eq!(out, temen_jit::JitOutcome::Returned(vec![42]));
        assert!(
            runtime_cutover_count() > cut_before,
            "threaded jit_cap_run must execute natively on temen-runtime"
        );
    }

    /// Stage 3b-8 (`#3191`): `temen_run::hold(Executor::Jit, ...)` executes natively on
    /// `temen-runtime::DomainSession` (`Engine::Cranelift`) with shared `HeldGate` serialization,
    /// caller-lent fuel, `root_tls`, and clean teardown.
    #[test]
    fn stage3b8_held_domain_executes_on_temen_runtime() {
        let m = Arc::new(
            parse_module(
                r#"
memory 16
type 0 func (i64) -> (i64)
type 1 func () -> (i64)
type 2 interface { add: 0, tls: 1 }
export 0 interface "svc" 2 { add: 1, tls: 2 }
func () -> (i64) {
block 0 () {
  vp = i64.const 16384
  v10 = i64.const 10
  i64.store vp v10
  vt = i64.const 9876
  vcpu.tls.set vt
  v1 = i64.const 1
  return v1
}
}
func (i64) -> (i64) {
block 0 (x: i64) {
  vp = i64.const 16384
  vcur = i64.load vp
  vnext = i64.add vcur x
  i64.store vp vnext
  return vnext
}
}
func () -> (i64) {
block 0 () {
  vt = vcpu.tls.get
  return vt
}
}
"#,
            )
            .expect("parse held module"),
        );
        let mut host = temen_interp::Host::new();
        host.set_self_module(&m);
        let cut_before = runtime_cutover_count();
        let (d, init_vals) =
            temen_run::hold(temen_interp::Executor::Jit, m, 0, &[], u64::MAX, host)
                .map_err(|(t, _)| t)
                .expect("hold");
        assert_eq!(d.executor(), temen_interp::Executor::Jit);
        assert_eq!(init_vals, vec![Value::I64(1)]);
        assert!(
            runtime_cutover_count() > cut_before,
            "temen_run::hold(Executor::Jit) must execute natively on temen-runtime"
        );

        let mut fuel = 10_000u64;
        assert_eq!(
            d.call(0, 0, &[32], &mut fuel),
            temen_interp::Reply::Results(vec![42])
        );
        assert_eq!(fuel, 10_000, "activation entry prologue is free (#3138)");
        assert_eq!(
            d.call(0, 1, &[], &mut fuel),
            temen_interp::Reply::Results(vec![9876])
        );
        let (_host, trap) = d.end();
        assert_eq!(trap, None);
    }

    #[test]
    fn stage3b9_instance_run_with_caps_and_host_jit_cuts_over_to_temen_runtime() {
        // Guest resolves clock grant "clk" installed via `setup_host` closure and invokes `clock.now()`.
        let m = parse_module(
            r#"
memory 16
data 32768 "clk"
func () -> (i64) {
block 0 () {
  vh_self = i32.const 0
  vp = i64.const 32768
  vn = i64.const 3
  vh = call.cap 4294967295 2 (i64, i64) -> (i64) vh_self (vp, vn)
  vh32 = i32.wrap_i64 vh
  vnow = call.cap 2 0 () -> (i64) vh32 ()
  vzero = i64.sub vnow vnow
  v42 = i64.const 42
  vres = i64.add vzero v42
  return vres
}
}
"#,
        )
        .expect("parse");

        let inst = instantiate(m).expect("instantiate");
        let before = runtime_cutover_count();
        let r = inst
            .run_with_caps_and_host(
                Backend::Jit,
                &RunConfig::default(),
                &[],
                Some(&mut |host: &mut temen_interp::Host| {
                    let h = host.grant_clock();
                    host.register_cap_name("clk", h);
                }),
            )
            .expect("run_with_caps_and_host(Backend::Jit, Some(setup))");
        assert_eq!(r.outcome, Outcome::Returned(vec![Value::I64(42)]));
        assert!(
        runtime_cutover_count() > before,
        "Instance::run_with_caps_and_host(Backend::Jit, ..., Some(setup)) must execute on temen-runtime (#3234)"
    );
    }

    #[test]
    fn stage3b9_non_durable_jit_cap_run_cuts_over_to_temen_runtime() {
        let m = Arc::new(
            parse_module(
                r#"
memory 16
type 0 func (i64) -> (i64)
type 1 interface { bump: 0 }
export 0 interface "srv" 1 { bump: 1 }
func () -> (i64) {
block 0 () {
  vz = i32.const 0
  vn = call.cap 4294967295 9 () -> (i64) vz ()
  return vn
}
}
func (i64) -> (i64) {
block 0 (x: i64) {
  v10 = i64.const 10
  vr = i64.add x v10
  return vr
}
}
"#,
            )
            .expect("parse"),
        );

        let mut host = temen_interp::Host::new();
        host.set_self_module(&m);
        let ticket = host.svc_enqueue(0, 0, vec![32]).expect("enqueue");

        let before = runtime_cutover_count();
        let (out, _mem) = temen_run::jit_cap_run(
            &m,
            0,
            &[],
            &temen_interp::MemLayout::image(Vec::new()),
            temen_ir::DEFAULT_RESERVED_LOG2,
            0,
            &mut host,
            None,
        )
        .expect("jit_cap_run");
        assert!(
            matches!(out, temen_jit::JitOutcome::Returned(ref v) if v == &[1]),
            "expected Returned([1]), got {out:?}"
        );
        assert_eq!(
            host.svc_result(ticket),
            Some(temen_interp::Reply::Results(vec![42])),
            "pre-queued host svc request must complete through temen-runtime"
        );
        assert!(
            runtime_cutover_count() > before,
            "non-durable jit_cap_run must execute on temen-runtime (#3234)"
        );
    }

    #[test]
    fn stage3b9_two_children_premap_shared_region_ring_exact_budget() {
        let prod = parse_module(
            r#"
memory 24
export 0 func "main" 1
func (i64) -> (i64) {
block 0 (x: i64) {
  vbase = i64.const 8388608
  v42 = i64.const 42
  i64.atomic.store vbase v42
  v1 = i32.const 1
  vn = atomic.notify vbase v1
  return v42
}
}
func (i64, i64, i64, i64) -> (i32) {
block 0 (a: i64, b: i64, c: i64, d: i64) {
  vz = i32.const 0
  return vz
}
}
"#,
        )
        .expect("parse prod");
        let cons = parse_module(
            r#"
memory 17
func (i64) -> (i64) {
block 0 (x: i64) {
  vbase = i64.const 65536
  br 1(vbase)
}
block 1 (vbase: i64) {
  vh = i64.atomic.load vbase
  vz = i64.const 0
  veq = i64.eq vh vz
  br_if veq 2(vbase) 3(vh)
}
block 2 (vbase: i64) {
  ve = i32.const 0
  vt = i64.const 30000000000
  vw = i32.atomic.wait vbase ve vt
  br 1(vbase)
}
block 3 (res: i64) {
  return res
}
}
"#,
        )
        .expect("parse cons");

        let mut parent = parse_module(&format!(
            r#"
memory 17
func (i32, i32, i32, i32, i32) -> (i64, i64) {{
block 0 (inst: i32, aspace: i32, nim: i32, c: i32, budget: i32) {{
  len = i64.const 65536
  region = call.cap 5 5 (i64) -> (i64) aspace (len)
  rh = i32.wrap_i64 region
  nma = i64.const {nma}
  i32.store nma nim
  nba = i64.const {nba}
  i32.store nba budget
  nra = i64.const {nra}
  i32.store nra rh
  nrec = i64.const 17408
  pn = call.cap 6 17 (i64) -> (i32) inst (nrec)
  cma = i64.const {cma}
  i32.store cma c
  cba = i64.const {cba}
  i32.store cba budget
  cra = i64.const {cra}
  i32.store cra rh
  crec = i64.const 17536
  pc = call.cap 6 17 (i64) -> (i32) inst (crec)
  jn_st, jn = call.cap 6 1 (i32) -> (i64, i64) inst (pn)
  jc_st, jc = call.cap 6 1 (i32) -> (i64, i64) inst (pc)
  return jn, jc
}}
}}
"#,
            nma = 17408 + temen_ir::SpawnRec::MODULE_AT,
            nba = 17408 + temen_ir::SpawnRec::BUDGET_AT,
            nra = 17408 + temen_ir::SpawnRec::REGION_AT,
            cma = 17536 + temen_ir::SpawnRec::MODULE_AT,
            cba = 17536 + temen_ir::SpawnRec::BUDGET_AT,
            cra = 17536 + temen_ir::SpawnRec::REGION_AT,
        ))
        .expect("parse parent");
        let nim_rec = temen_ir::SpawnRec {
            size_log2: 24,
            child_off: 8388608,
            ..temen_ir::SpawnRec::default()
        };
        let c_rec = temen_ir::SpawnRec {
            size_log2: 17,
            child_off: 65536,
            ..temen_ir::SpawnRec::default()
        };
        parent.data.push(temen_ir::Data {
            offset: 17408,
            readonly: false,
            bytes: nim_rec.encode().to_vec(),
        });
        parent.data.push(temen_ir::Data {
            offset: 17536,
            readonly: false,
            bytes: c_rec.encode().to_vec(),
        });

        let mut host = temen_interp::Host::new();
        let inst = host.grant_instantiator();
        let aspace = host.grant_address_space(0, 1 << 17);
        let nim = host.grant_module(&prod);
        let c = host.grant_module(&cons);
        let budget = host.grant_budget(-1, (1 << 24) + (1 << 17), -1);
        host.set_region_factory(temen_run::new_shared_region);
        let (out, _) = temen_run::jit_cap_run(
            &parent,
            0,
            &[inst, aspace, nim, c, budget].map(i64::from),
            &temen_interp::MemLayout::image(Vec::new()),
            temen_ir::DEFAULT_RESERVED_LOG2,
            0,
            &mut host,
            None,
        )
        .expect("jit_cap_run");
        assert!(
            matches!(out, temen_jit::JitOutcome::Returned(ref v) if v == &[42, 42]),
            "expected Returned([42, 42]), got {out:?}"
        );
    }
}
