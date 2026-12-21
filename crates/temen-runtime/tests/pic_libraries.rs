//! Stage 4 (`#3192`): Comprehensive integration, differential, security, and real-library tests
//! for compile-once position-independent (PIC) shared libraries across `Engine::Bytecode`
//! (Cooperative + Parallel) and `Engine::Cranelift`.

use std::sync::atomic::{AtomicI64, Ordering};
use std::sync::Arc;

use temen_ir::{FuncType, LinkUnit, Module, ValType, CAP_ATTEST_TYPE_ID, POWERBOX_STACK_ALIGN};
#[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
use temen_kernel::TypeId;
use temen_kernel::{CapOutcome, ContextExit, ContextId, DomainId, GuestMem, Limits, Trap};
use temen_runtime::{
    compile_library_bytecode, exit_values, link_libraries, run_linked, CapHandler, CodeCache,
    CompiledLibrary, GrantKind, InitialGrant, RunConfig, RunMode,
};
#[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
use temen_runtime::{
    compile_library_cranelift, link_libraries_closed, run_linked_entry, LibraryLinkError,
};
use temen_text::parse_module;

fn unit(src: &str) -> LinkUnit {
    let m = parse_module(src).unwrap_or_else(|e| panic!("parse_module failed: {e:?}\n{src}"));
    unit_from_module(m)
}

fn unit_from_module(m: Module) -> LinkUnit {
    let exports = m.exports.iter().map(|e| (e.name.clone(), e.func)).collect();
    let data_exports = m.data_exports.clone();
    LinkUnit {
        module: m,
        exports,
        data_exports,
    }
}

fn run_both(
    units: &[LinkUnit],
    entry: Option<&str>,
    args: &[i64],
    make_cfg: impl Fn(RunMode) -> RunConfig,
) -> (temen_runtime::RunOutput, temen_runtime::RunOutput) {
    let bc_libs: Vec<CompiledLibrary> = units
        .iter()
        .map(|u| compile_library_bytecode(u).expect("compile_library_bytecode"))
        .collect();
    let bc_prog = link_libraries(&bc_libs, entry).expect("link bytecode libs");
    let bc_out = run_linked(&bc_prog, args, make_cfg(RunMode::Cooperative));
    #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
    let cr_out = {
        let cr_libs: Vec<CompiledLibrary> = units
            .iter()
            .map(|u| compile_library_cranelift(u).expect("compile_library_cranelift"))
            .collect();
        let cr_prog = link_libraries(&cr_libs, entry).expect("link cranelift libs");
        run_linked(&cr_prog, args, make_cfg(RunMode::Parallel))
    };
    #[cfg(not(all(feature = "cranelift", not(target_family = "wasm"))))]
    let cr_out = run_linked(&bc_prog, args, make_cfg(RunMode::Parallel));
    (bc_out, cr_out)
}

/// 1. Compile-once across 4 concurrent domains with zero recompilation, `CodeCache` reuse,
///    domain memory isolation, and exact Cranelift/Bytecode differential + fuel parity.
#[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
#[test]
fn pic_compile_once_multi_domain_zero_recompile() {
    let u_counter = unit(
        r#"
memory 18
data 65536 "\x0a\x00\x00\x00\x00\x00\x00\x00"
export 0 func "bump" 0
export 0 data "g_counter" 65536

func (i64) -> (i64) {
block 0 (v0: i64) {
  v1 = data.self 65536
  v2 = i64.load v1
  v3 = i64.add v2 v0
  i64.store v1 v3
  return v3
}
}
"#,
    );

    let u_app = unit(
        r#"
memory 18
data 65536 "\x03\x00\x00\x00\x00\x00\x00\x00"
type 0 func (i64) -> (i64)
import 0 func "bump" 0
export 0 func "main" 0

func (i64) -> (i64) {
block 0 (v0: i64) {
  v1 = i32.const 0
  v2 = call.sym 0 v1 (v0)
  v3 = data.self 65536
  v4 = i64.load v3
  v5 = i64.mul v0 v4
  v6 = call.sym 0 v1 (v5)
  v7 = data.sym "g_counter" 0
  v8 = i64.load v7
  v9 = i64.add v2 v6
  v10 = i64.add v9 v8
  return v10
}
}
"#,
    );

    // Compile once through CodeCache and verify cache deduplication.
    let cache = CodeCache::new();
    let cr_c1 = cache
        .get_or_compile_library_cranelift(&u_counter)
        .expect("cr counter");
    let cr_a1 = cache
        .get_or_compile_library_cranelift(&u_app)
        .expect("cr app");
    assert_eq!(cache.compiled_libraries(), 2);

    let cr_c2 = cache
        .get_or_compile_library_cranelift(&u_counter)
        .expect("cr counter hit");
    let cr_a2 = cache
        .get_or_compile_library_cranelift(&u_app)
        .expect("cr app hit");
    assert!(
        cr_c1.shares_code(&cr_c2) && cr_a1.shares_code(&cr_a2),
        "CodeCache must return the exact same compiled code Arc with zero recompilation"
    );
    assert_eq!(cache.compiled_libraries(), 2);

    let bc_c = cache
        .get_or_compile_library_bytecode(&u_counter)
        .expect("bc counter");
    let bc_a = cache
        .get_or_compile_library_bytecode(&u_app)
        .expect("bc app");
    let bc_c2 = cache
        .get_or_compile_library_bytecode(&u_counter)
        .expect("bc counter hit");
    assert!(bc_c.shares_code(&bc_c2));
    assert_eq!(cache.compiled_libraries(), 4);

    let cr_prog = link_libraries(&[cr_c1, cr_a1], Some("main")).expect("link cr");
    let cr_prog_2 = link_libraries(&[cr_c2, cr_a2], Some("main")).expect("link cr 2");
    let bc_prog = link_libraries(&[bc_c, bc_a], Some("main")).expect("link bc");

    // Run 4 independent concurrent domains on Cranelift with zero recompilation!
    let results: Vec<(i64, u64)> = std::thread::scope(|s| {
        let handles: Vec<_> = [1i64, 5, 17, 100]
            .into_iter()
            .enumerate()
            .map(|(idx, x)| {
                let prog = if idx % 2 == 0 {
                    cr_prog.clone()
                } else {
                    cr_prog_2.clone()
                };
                s.spawn(move || {
                    let mut cfg = RunConfig::default();
                    cfg.limits.fuel = 100_000;
                    cfg.mode = RunMode::Parallel;
                    let out = run_linked(&prog, &[x], cfg);
                    let vals = exit_values(&out.exit).expect("returned");
                    (vals[0], out.fuel_used)
                })
            })
            .collect();
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });
    assert_eq!(cache.compiled_libraries(), 4);

    // Differential & fuel parity against Bytecode (Cooperative and Parallel).
    for ((x, (cr_val, cr_fuel)), mode) in [1i64, 5, 17, 100].into_iter().zip(results).zip([
        RunMode::Cooperative,
        RunMode::Parallel,
        RunMode::Cooperative,
        RunMode::Parallel,
    ]) {
        let expected = 30 + 9 * x;
        assert_eq!(cr_val, expected, "cranelift result for x={x}");
        let mut cfg = RunConfig::default();
        cfg.limits.fuel = 100_000;
        cfg.mode = mode;
        let bc_out = run_linked(&bc_prog, &[x], cfg);
        assert_eq!(exit_values(&bc_out.exit), Some(&[expected][..]));
        assert_eq!(
            bc_out.fuel_used, cr_fuel,
            "exact fuel parity between Bytecode and Cranelift for x={x}"
        );
    }
}

/// 2. Mutual cross-library recursion (`ping <-> pong`) testing BOTH lib 0 and non-zero lib 1
///    entry points plus exact fuel parity.
#[test]
fn pic_mutual_cross_lib_calls_and_non_zero_entry() {
    let make_side = |my_name: &str, peer_name: &str, add_byte: u8| -> LinkUnit {
        unit(&format!(
            r#"
memory 18
data 65536 "\x{add_byte:02x}\x00\x00\x00\x00\x00\x00\x00"
type 0 func (i64) -> (i64)
import 0 func "{peer_name}" 0
export 0 func "{my_name}" 0

func (i64) -> (i64) {{
block 0 (v0: i64) {{
  v1 = i64.const 0
  v2 = i64.le_s v0 v1
  br_if v2 1 () 2 (v0)
}}
block 1 in 0 () {{
  v3 = i64.const 0
  return v3
}}
block 2 in 0 (v4: i64) {{
  v5 = i64.const 1
  v6 = i64.sub v4 v5
  v7 = i32.const 0
  v8 = call.sym 0 v7 (v6)
  v9 = data.self 65536
  v10 = i64.load v9
  v11 = i64.add v8 v10
  return v11
}}
}}
"#
        ))
    };

    let units = [make_side("ping", "pong", 10), make_side("pong", "ping", 1)];
    for (entry, arg, expected) in [
        (Some("ping"), 6, 33), // 3 pings (30) + 3 pongs (3)
        (Some("pong"), 5, 23), // 3 pongs (3) + 2 pings (20)
    ] {
        let (bc, cr) = run_both(&units, entry, &[arg], |mode| {
            let mut cfg = RunConfig::default();
            cfg.limits.fuel = 100_000;
            cfg.mode = mode;
            cfg
        });
        assert_eq!(exit_values(&bc.exit), Some(&[expected][..]));
        assert_eq!(exit_values(&cr.exit), Some(&[expected][..]));
        assert_eq!(
            bc.fuel_used, cr.fuel_used,
            "exact fuel parity for {entry:?}"
        );
    }
}

/// 3. `DataSelf` (plain + TLS), `DataSym` (plain + TLS + `__tls_root`/`__tls_image`/`__tls_end`),
///    and `DataTop` (stack base above all linked libraries).
#[test]
fn pic_data_self_data_sym_data_top_and_tls() {
    let lib_a = unit(
        r#"
memory 18
data 65536 "\x78\x56\x34\x12\x00\x00\x00\x00"
data tls 0 "\xbe\xba\xfe\xca\x00\x00\x00\x00"
export 0 func "read_a_tls_off" 0
export 0 data "a_plain" 65536
export 1 data "a_tls" tls 0

func () -> (i64) {
block 0 () {
  v0 = data.self tls 0
  return v0
}
}
"#,
    );

    let lib_b = unit(
        r#"
memory 18
data tls 0 "\xef\xbe\xad\xde\x00\x00\x00\x00"
type 0 func () -> (i64)
import 0 func "read_a_tls_off" 0
export 0 func "check" 0

func () -> (i64, i64, i64, i64) {
block 0 () {
  v0 = data.sym "a_plain" 0
  v1 = i64.load v0
  v2 = data.sym "__tls_root" 0
  v3 = data.sym "__tls_image" 0
  v4 = data.sym "__tls_end" 0
  v5 = data.sym tls "a_tls" 0
  v6 = data.self tls 0
  v7 = i64.add v2 v5
  v8 = i64.load v7
  v9 = i64.const 777
  i64.store v7 v9
  v10 = i64.add v3 v5
  v11 = i64.load v10
  v12 = i64.add v2 v6
  v13 = i64.load v12
  v14 = data.top
  v15 = i64.sub v4 v3
  v16 = i32.const 0
  v17 = call.sym 0 v16 ()
  v18 = i64.sub v17 v5
  v19 = i64.add v1 v18
  v20 = i64.add v8 v15
  v21 = i64.sub v20 v15
  v22 = i64.sub v21 v11
  v23 = i64.add v19 v22
  return v23, v11, v13, v14
}
}
"#,
    );

    let units = [lib_a, lib_b];
    let (bc, cr) = run_both(&units, Some("check"), &[], |mode| RunConfig {
        mode,
        ..RunConfig::default()
    });
    let bv = exit_values(&bc.exit).expect("bc returned");
    let cv = exit_values(&cr.exit).expect("cr returned");
    assert_eq!(bv, cv, "Bytecode and Cranelift must match exactly");
    assert_eq!(bv[0], 0x1234_5678);
    assert_eq!(bv[1], 0xCAFE_BABEu64 as i64);
    assert_eq!(bv[2], 0xDEAD_BEEFu64 as i64);
    assert!(bv[3] as u64 >= POWERBOX_STACK_ALIGN);
    assert_eq!((bv[3] as u64) % POWERBOX_STACK_ALIGN, 0);
}

/// 4. `RefFunc`, `RefSym`, `data.ptr`, `data.funcref`, and `qsort`-style cross-library
///    `call.dyn` callbacks verifying `KernelFnRecord.got` swap + restore.
#[test]
fn pic_ref_func_ref_sym_data_relocs_and_callbacks() {
    let util = unit(
        r#"
memory 18
data 65536 "\x64\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00"
data.ptr 65544 self 65536
data.funcref 65552 sym "cb_with_state"
export 0 func "apply_cb" 0
export 1 func "util_double" 1

func (i32, i64) -> (i64) {
block 0 (v0: i32, v1: i64) {
  v2 = call.dyn (i64) -> (i64) v0 (v1)
  v3 = data.self 65552
  v4 = i32.load v3
  v5 = call.dyn (i64) -> (i64) v4 (v1)
  v6 = data.self 65544
  v7 = i64.load v6
  v8 = i64.load v7
  v9 = i64.add v2 v5
  v10 = i64.add v9 v8
  return v10
}
}

func (i64) -> (i64) {
block 0 (v0: i64) {
  v1 = i64.const 2
  v2 = i64.mul v0 v1
  v3 = data.self 65536
  v4 = i64.load v3
  v5 = i64.add v2 v4
  return v5
}
}
"#,
    );

    let app = unit(
        r#"
memory 18
data 65536 "\x07\x00\x00\x00\x00\x00\x00\x00"
type 0 func (i32, i64) -> (i64)
import 0 func "apply_cb" 0
export 0 func "cb_with_state" 0
export 1 func "run" 1

func (i64) -> (i64) {
block 0 (v0: i64) {
  v1 = data.self 65536
  v2 = i64.load v1
  v3 = i64.mul v0 v2
  return v3
}
}

func (i64) -> (i64) {
block 0 (v0: i64) {
  v1 = ref.func 0
  v2 = i32.const 0
  v3 = call.sym 0 v2 (v1, v0)
  v4 = ref.sym "util_double"
  v5 = call.dyn (i64) -> (i64) v4 (v0)
  v6 = data.self 65536
  v7 = i64.load v6
  v8 = i64.add v3 v5
  v9 = i64.add v8 v7
  return v9
}
}
"#,
    );

    let units = [util, app];
    let (bc, cr) = run_both(&units, Some("run"), &[5], |mode| RunConfig {
        mode,
        ..RunConfig::default()
    });
    let expected = 16 * 5 + 207; // 287
    assert_eq!(exit_values(&bc.exit), Some(&[expected][..]));
    assert_eq!(exit_values(&cr.exit), Some(&[expected][..]));
}

/// 5. `return_call.dyn`:
///    - Same-library tail recursion of 50,000 steps (proves O(1) stack TCO when `rec_got == cur_got`).
///    - Cross-library `return_call.dyn` tail-calling into Lib B and verifying Lib A's caller
///      observes its own intact `vmctx.got` on return.
#[test]
fn pic_return_call_indirect_tco_and_cross_lib_got_restore() {
    let lib_a = unit(
        r#"
memory 18
data 65536 "\xe8\x03\x00\x00\x00\x00\x00\x00"
export 0 func "entry" 2

func (i64, i64) -> (i64) {
block 0 (v0: i64, v1: i64) {
  v2 = i64.eqz v0
  br_if v2 1 (v1) 2 (v0, v1)
}
block 1 in 0 (v3: i64) {
  return v3
}
block 2 in 0 (v4: i64, v5: i64) {
  v6 = i64.const 1
  v7 = i64.sub v4 v6
  v8 = i64.add v5 v6
  v9 = ref.func 0
  return_call.dyn (i64, i64) -> (i64) v9 (v7, v8)
}
}

func (i64) -> (i64) {
block 0 (v0: i64) {
  v1 = ref.sym "b_leaf"
  return_call.dyn (i64) -> (i64) v1 (v0)
}
}

func (i64) -> (i64) {
block 0 (v0: i64) {
  v1 = i64.const 0
  v2 = call 0 (v0, v1)
  v3 = call 1 (v2)
  v4 = data.self 65536
  v5 = i64.load v4
  v6 = i64.add v3 v5
  return v6
}
}
"#,
    );

    let lib_b = unit(
        r#"
memory 18
data 65536 "\x2a\x00\x00\x00\x00\x00\x00\x00"
export 0 func "b_leaf" 0

func (i64) -> (i64) {
block 0 (v0: i64) {
  v1 = data.self 65536
  v2 = i64.load v1
  v3 = i64.add v0 v2
  return v3
}
}
"#,
    );

    let units = [lib_a, lib_b];
    let (bc, cr) = run_both(&units, Some("entry"), &[50_000], |mode| RunConfig {
        mode,
        ..RunConfig::default()
    });
    let expected = 50_000 + 42 + 1000;
    assert_eq!(exit_values(&bc.exit), Some(&[expected][..]));
    assert_eq!(exit_values(&cr.exit), Some(&[expected][..]));
}

struct TestHostCaps {
    calls: AtomicI64,
}

impl CapHandler for TestHostCaps {
    fn call(
        &self,
        _domain: DomainId,
        _ctx: ContextId,
        _handle: i32,
        type_id: u32,
        op: u32,
        args: &[i64],
        _mem: Option<&dyn GuestMem>,
    ) -> CapOutcome {
        self.calls.fetch_add(1, Ordering::Relaxed);
        match (type_id, op) {
            (7001, 0) => CapOutcome::Ready(vec![args[0] + args[1]]),
            (7002, 0) => CapOutcome::Ready(vec![args[0] * 10]),
            (7002, 1) => CapOutcome::Ready(vec![args[0] + 7]),
            (7003, 0) => CapOutcome::Ready(vec![args[0] + 99]),
            _ => CapOutcome::Trap(Trap::CapFault),
        }
    }
}

/// 6. Retained host capability imports across libraries:
///    - `call.sym` fallback (`kpic_cap_{ci}` / `BytecodeGotCall::Import`) with dedup across libs
///    - Grouped `call.import` interface import + `self.type_id` + `self.covers` + `call.import.dyn`
///    - `rebindable` import + `import.attach`
///    - `attest_op::IMPORT_TRUSTED` reading merged `DomainImage::imports()`
#[test]
fn pic_retained_host_capabilities_and_manifest_dedup() {
    let lib_a = unit(
        r#"
memory 18
type 0 func (i64, i64) -> (i64)
type 1 func (i64) -> (i64)
type 2 interface { mul10: 1, add7: 1 }
import 0 func "host_add" 0
import 1 interface "math_iface" 2
export 0 func "a_work" 0

func (i64) -> (i64) {
block 0 (v0: i64) {
  v1 = i64.const 5
  v2 = i32.const 0
  v3 = call.sym 0 v2 (v0, v1)
  v4 = call.import 1.mul10 (v3)
  v5 = call.import 1.add7 (v4)
  return v5
}
}
"#,
    );

    let cap_self = temen_ir::CAP_SELF_TYPE_ID;
    let lib_b = unit(&format!(
        r#"
memory 18
data 65536 "extra_dyn"
type 0 func (i64) -> (i64)
type 1 func (i64, i64) -> (i64)
type 2 interface {{ plus99: 0 }}
import 0 func "a_work" 0
import 1 func "host_add" 1
import 2 interface "dyn_slot" 2 rebindable
export 0 func "main" 0

func (i64) -> (i64, i64, i64) {{
block 0 (v0: i64) {{
  v2 = i32.const 0
  vp = data.self 65536
  vl = i64.const 9
  v1 = call.cap {cap_self} 2 (i64, i64) -> (i32) v2 (vp, vl)
  v3 = call.sym 0 v2 (v0)
  v4 = i64.const 3
  v5 = call.sym 1 v2 (v3, v4)
  v6 = self.covers v1 2
  v6_64 = i64.extend_i32_s v6
  v7 = self.type_id 2
  v7_64 = i64.extend_i32_s v7
  v8 = call.import.dyn 2.plus99 v1 (v5)
  v9 = import.attach 2 v1
  v9_64 = i64.extend_i32_s v9
  v10 = call.import 2.plus99 (v0)
  v11 = i64.const 0
  v12 = call.cap {CAP_ATTEST_TYPE_ID} 2 (i64) -> (i64) v2 (v11)
  v13 = i64.add v8 v10
  v14 = i64.add v6_64 v12
  v15 = i64.add v13 v9_64
  return v15, v14, v7_64
}}
}}
"#
    ));

    let units = [lib_a, lib_b];
    let host_caps = Arc::new(TestHostCaps {
        calls: AtomicI64::new(0),
    });
    let make_cfg = |mode: RunMode| RunConfig {
        mode,
        caps: Arc::clone(&host_caps) as Arc<dyn CapHandler>,
        initial_grants: vec![
            InitialGrant {
                name: "host_add".into(),
                kind: GrantKind::HostVtable {
                    type_id: 7001,
                    inner_handle: 0,
                    vtable: Arc::new((
                        vec!["host_add".into()],
                        vec![FuncType {
                            params: vec![ValType::I64, ValType::I64],
                            results: vec![ValType::I64],
                        }],
                    )),
                },
            },
            InitialGrant {
                name: "math_iface".into(),
                kind: GrantKind::HostVtable {
                    type_id: 7002,
                    inner_handle: 0,
                    vtable: Arc::new((
                        vec!["mul10".into(), "add7".into()],
                        vec![
                            FuncType {
                                params: vec![ValType::I64],
                                results: vec![ValType::I64],
                            },
                            FuncType {
                                params: vec![ValType::I64],
                                results: vec![ValType::I64],
                            },
                        ],
                    )),
                },
            },
            InitialGrant {
                name: "extra_dyn".into(),
                kind: GrantKind::HostVtable {
                    type_id: 7003,
                    inner_handle: 0,
                    vtable: Arc::new((
                        vec!["plus99".into()],
                        vec![FuncType {
                            params: vec![ValType::I64],
                            results: vec![ValType::I64],
                        }],
                    )),
                },
            },
        ],
        ..RunConfig::default()
    };

    // With x = 4: a_work(4) = 97 -> host_add(97,3) = 100 -> plus99(100) + plus99(4) = 199 + 103 = 302.
    let (bc, cr) = run_both(&units, Some("main"), &[4], make_cfg);
    let bv =
        exit_values(&bc.exit).unwrap_or_else(|| panic!("bc failed: {:?} {:?}", bc.exit, bc.notes));
    let cv =
        exit_values(&cr.exit).unwrap_or_else(|| panic!("cr failed: {:?} {:?}", cr.exit, cr.notes));
    assert_eq!(bv[0], 302);
    assert_eq!(cv[0], 302);
    assert_eq!(bv[1], 2);
    assert_eq!(cv[1], 2);
    assert!(bv[2] > 0 && cv[2] > 0);
}

/// 7. Composition with `thread.spawn`/`thread.join`, `cont.new`/`suspend`/`resume`,
///    `setjmp`/`longjmp`, and exact trap/fuel parity across library boundaries.
#[test]
fn pic_threads_fibers_setjmp_traps_and_fuel() {
    // --- Part A: thread.spawn from Library 1 calling Library 0 via CallSym ---
    let lib_shared = unit(
        r#"
memory 18
data 65536 "\xe8\x03\x00\x00\x00\x00\x00\x00"
export 0 func "add_shared" 0

func (i64) -> (i64) {
block 0 (v0: i64) {
  v1 = data.self 65536
  v2 = i64.load v1
  v3 = i64.add v0 v2
  return v3
}
}
"#,
    );

    let lib_worker = unit(
        r#"
memory 18
data 65536 "\x17\x00\x00\x00\x00\x00\x00\x00"
type 0 func (i64) -> (i64)
import 0 func "add_shared" 0
export 0 func "spawn_and_join" 1

func (i64, i64) -> (i64) {
block 0 (v0: i64, v1: i64) {
  v2 = i64.add v0 v1
  v3 = i32.const 0
  v4 = call.sym 0 v3 (v2)
  v5 = data.self 65536
  v6 = i64.load v5
  v7 = i64.add v4 v6
  return v7
}
}

func (i64, i64) -> (i64) {
block 0 (v0: i64, v1: i64) {
  v2 = thread.spawn 0 v0 v1
  v3, v4 = thread.join v2
  return v4
}
}
"#,
    );

    let units_thr = [lib_shared, lib_worker];
    let (bc_t, cr_t) = run_both(&units_thr, Some("spawn_and_join"), &[10, 32], |mode| {
        RunConfig {
            mode,
            limits: Limits {
                tasks: 8,
                lanes: 4,
                ..Limits::default()
            },
            ..RunConfig::default()
        }
    });
    assert_eq!(exit_values(&bc_t.exit), Some(&[1065][..]));
    assert_eq!(exit_values(&cr_t.exit), Some(&[1065][..]));

    // Also test Bytecode Parallel mode for thread.spawn!
    let bc_libs: Vec<_> = units_thr
        .iter()
        .map(|u| compile_library_bytecode(u).unwrap())
        .collect();
    let bc_prog = link_libraries(&bc_libs, Some("spawn_and_join")).unwrap();
    let par_cfg = RunConfig {
        mode: RunMode::Parallel,
        limits: Limits {
            tasks: 8,
            lanes: 4,
            ..Limits::default()
        },
        ..RunConfig::default()
    };
    let bc_par = run_linked(&bc_prog, &[10, 32], par_cfg);
    assert_eq!(exit_values(&bc_par.exit), Some(&[1065][..]));

    // --- Part B: Fiber suspend/resume across Lib A -> Lib B -> suspend -> resume -> Lib A ---
    let lib_fib_b = unit(
        r#"
memory 18
data 65536 "\x32\x00\x00\x00\x00\x00\x00\x00"
export 0 func "yield_in_b" 0

func (i64) -> (i64) {
block 0 (v0: i64) {
  v1 = suspend v0
  v2 = data.self 65536
  v3 = i64.load v2
  v4 = i64.add v1 v3
  return v4
}
}
"#,
    );

    let lib_fib_a = unit(
        r#"
memory 18
data 65536 "\xbc\x02\x00\x00\x00\x00\x00\x00"
type 0 func (i64) -> (i64)
import 0 func "yield_in_b" 0
export 0 func "fiber_entry" 0
export 1 func "run_fiber" 1

func (i64, i64) -> (i64) {
block 0 (v0: i64, v1: i64) {
  v2 = i32.const 0
  v3 = call.sym 0 v2 (v0)
  v4 = data.self 65536
  v5 = i64.load v4
  v6 = i64.add v3 v5
  return v6
}
}

func () -> (i64) {
block 0 () {
  v0 = ref.func 0
  v1 = i64.const 11
  v2 = cont.new v0 v1
  v3 = i64.const 0
  v4, v5 = cont.resume.block v2 v3
  v6 = i64.const 9
  v7, v8 = cont.resume.block v2 v6
  v9 = i64.add v5 v8
  return v9
}
}
"#,
    );

    // lib_fib_b is lib 0, lib_fib_a is lib 1 (non-zero entry library creating a fiber!).
    let units_fib = [lib_fib_b, lib_fib_a];
    let (bc_f, cr_f) = run_both(&units_fib, Some("run_fiber"), &[], |mode| RunConfig {
        mode,
        ..RunConfig::default()
    });
    assert_eq!(exit_values(&bc_f.exit), Some(&[770][..]));
    assert_eq!(exit_values(&cr_f.exit), Some(&[770][..]));

    // --- Part C: setjmp in Lib A -> CallSym Lib B -> longjmp back to Lib A (GOT restored!) ---
    let lib_throw = unit(
        r#"
memory 18
export 0 func "do_throw" 0

func (i64, i32) -> (i64) {
block 0 (v0: i64, v1: i32) {
  longjmp v0 v1
}
}
"#,
    );

    let lib_catch = unit(
        r#"
memory 18
data 65536 "\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x2c\x01\x00\x00\x00\x00\x00\x00"
type 0 func (i64, i32) -> (i64)
import 0 func "do_throw" 0
export 0 func "catch_main" 0

func () -> (i64) {
block 0 () {
  v0 = data.self 65536
  v1 = setjmp v0
  v2 = i32.eqz v1
  br_if v2 1 (v0) 2 (v1)
}
block 1 in 0 (v3: i64) {
  v4 = i32.const 77
  v5 = i32.const 0
  v6 = call.sym 0 v5 (v3, v4)
  return v6
}
block 2 in 0 (v7: i32) {
  v8 = i64.extend_i32_s v7
  v9 = data.self 65592
  v10 = i64.load v9
  v11 = i64.add v8 v10
  return v11
}
}
"#,
    );

    let units_sj = [lib_throw, lib_catch];
    let bc_sj_libs: Vec<_> = units_sj
        .iter()
        .map(|u| compile_library_bytecode(u).expect("compile_library_bytecode setjmp"))
        .collect();
    let bc_sj_prog = link_libraries(&bc_sj_libs, Some("catch_main")).expect("link bc setjmp");
    let bc_sj = run_linked(&bc_sj_prog, &[], RunConfig::default());
    assert_eq!(exit_values(&bc_sj.exit), Some(&[377][..]));

    #[cfg(all(feature = "cranelift", unix))]
    {
        let cr_sj_libs: Vec<_> = units_sj
            .iter()
            .map(|u| compile_library_cranelift(u).expect("compile_library_cranelift setjmp"))
            .collect();
        let cr_sj_prog = link_libraries(&cr_sj_libs, Some("catch_main")).expect("link cr setjmp");
        let cr_sj = run_linked(
            &cr_sj_prog,
            &[],
            RunConfig {
                mode: RunMode::Parallel,
                ..RunConfig::default()
            },
        );
        assert_eq!(exit_values(&cr_sj.exit), Some(&[377][..]));
    }
    #[cfg(all(feature = "cranelift", not(unix), not(target_family = "wasm")))]
    {
        assert!(
            compile_library_cranelift(&units_sj[0]).is_err(),
            "non-unix Cranelift should fail closed on setjmp/longjmp"
        );
    }

    // --- Part D: Exact trap & OutOfFuel parity ---
    let trap_unit = unit(
        r#"
memory 18
export 0 func "bad_icall" 0
export 1 func "oob_mem" 1
export 2 func "spin" 2

func () -> (i32) {
block 0 () {
  v0 = ref.func 1
  v1 = i32.const 1
  v2 = call.dyn (i32) -> (i32) v0 (v1)
  return v2
}
}

func () -> (i64) {
block 0 () {
  v0 = i64.const 1048576
  v1 = i64.load v0
  return v1
}
}

func () -> (i64) {
block 0 () {
  br 0 ()
}
}
"#,
    );

    let units_trap = [trap_unit];
    let (bc_ic, cr_ic) = run_both(&units_trap, Some("bad_icall"), &[], |m| RunConfig {
        mode: m,
        ..RunConfig::default()
    });
    assert_eq!(bc_ic.exit, ContextExit::Trapped(Trap::IndirectCallType));
    assert_eq!(cr_ic.exit, ContextExit::Trapped(Trap::IndirectCallType));

    let (bc_oob, cr_oob) = run_both(&units_trap, Some("oob_mem"), &[], |m| RunConfig {
        mode: m,
        ..RunConfig::default()
    });
    assert_eq!(bc_oob.exit, ContextExit::Trapped(Trap::MemoryFault));
    assert_eq!(cr_oob.exit, ContextExit::Trapped(Trap::MemoryFault));

    let (bc_oof, cr_oof) = run_both(&units_trap, Some("spin"), &[], |m| RunConfig {
        mode: m,
        limits: Limits {
            fuel: 50,
            ..Limits::default()
        },
        ..RunConfig::default()
    });
    assert_eq!(bc_oof.exit, ContextExit::Trapped(Trap::OutOfFuel));
    assert_eq!(cr_oof.exit, ContextExit::Trapped(Trap::OutOfFuel));
    assert_eq!(bc_oof.fuel_used, cr_oof.fuel_used);
}

/// 8. Fail-closed link-time validation (`Empty`, `EngineMismatch`, `SignatureMismatch`,
///    `DuplicateSymbol`, `Unresolved`, `TlsMismatch`, `ImportShapeMismatch`).
#[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
#[test]
fn pic_fail_closed_link_errors() {
    assert!(matches!(
        link_libraries(&[], None),
        Err(LibraryLinkError::Empty)
    ));

    let simple = |name: &str, ty: &str| -> LinkUnit {
        unit(&format!(
            r#"
memory 18
export 0 func "{name}" 0

func ({ty}) -> ({ty}) {{
block 0 (v0: {ty}) {{
  return v0
}}
}}
"#
        ))
    };

    // EngineMismatch
    let u0 = simple("f", "i64");
    let u1 = simple("g", "i64");
    let bc0 = compile_library_bytecode(&u0).unwrap();
    let cr1 = compile_library_cranelift(&u1).unwrap();
    assert!(matches!(
        link_libraries(&[bc0.clone(), cr1], None),
        Err(LibraryLinkError::EngineMismatch)
    ));

    // DuplicateSymbol
    let bc_dup = compile_library_bytecode(&u0).unwrap();
    assert!(matches!(
        link_libraries(&[bc0, bc_dup], None),
        Err(LibraryLinkError::DuplicateSymbol(ref s)) if s == "f"
    ));

    // SignatureMismatch: caller imports `target(i64)->i64`, callee exports `target(i32)->i32`
    let caller_u = unit(
        r#"
memory 18
type 0 func (i64) -> (i64)
import 0 func "target" 0
export 0 func "entry" 0

func (i64) -> (i64) {
block 0 (v0: i64) {
  v1 = i32.const 0
  v2 = call.sym 0 v1 (v0)
  return v2
}
}
"#,
    );
    let callee_wrong_u = simple("target", "i32");
    for (a, b) in [
        (
            compile_library_bytecode(&caller_u).unwrap(),
            compile_library_bytecode(&callee_wrong_u).unwrap(),
        ),
        (
            compile_library_cranelift(&caller_u).unwrap(),
            compile_library_cranelift(&callee_wrong_u).unwrap(),
        ),
    ] {
        assert!(matches!(
            link_libraries(&[a, b], Some("entry")),
            Err(LibraryLinkError::SignatureMismatch {
                symbol,
                expected,
                actual,
            }) if symbol == "target"
                && expected == TypeId::of_sig(&[ValType::I64], &[ValType::I64])
                && actual == TypeId::of_sig(&[ValType::I32], &[ValType::I32])
        ));
    }

    // Unresolved in link_libraries_closed
    let bc_caller = compile_library_bytecode(&caller_u).unwrap();
    assert!(matches!(
        link_libraries_closed(&[bc_caller], Some("entry")),
        Err(LibraryLinkError::Unresolved(ref s)) if s == "target"
    ));

    // TlsMismatch: DataSym(tls=true) targeting plain data export
    let plain_data = unit(
        r#"
memory 18
data 65536 "\x00\x00\x00\x00\x00\x00\x00\x00"
export 0 data "plain_x" 65536
"#,
    );
    let bad_tls_ref = unit(
        r#"
memory 18
export 0 func "bad" 0

func () -> (i64) {
block 0 () {
  v0 = data.sym tls "plain_x" 0
  return v0
}
}
"#,
    );
    assert!(matches!(
        link_libraries(
            &[
                compile_library_cranelift(&plain_data).unwrap(),
                compile_library_cranelift(&bad_tls_ref).unwrap(),
            ],
            Some("bad")
        ),
        Err(LibraryLinkError::TlsMismatch(ref s)) if s == "plain_x"
    ));

    // ImportShapeMismatch: two libs retain same-named import with conflicting shapes
    let imp_i32 = unit(
        r#"
memory 18
type 0 func (i32) -> (i32)
import 0 func "host_fn" 0

func (i32) -> (i32) {
block 0 (v0: i32) {
  v1 = i32.const 0
  v2 = call.sym 0 v1 (v0)
  return v2
}
}
"#,
    );
    let imp_i64 = unit(
        r#"
memory 18
type 0 func (i64) -> (i64)
import 0 func "host_fn" 0

func (i64) -> (i64) {
block 0 (v0: i64) {
  v1 = i32.const 0
  v2 = call.sym 0 v1 (v0)
  return v2
}
}
"#,
    );
    assert!(matches!(
        link_libraries(
            &[
                compile_library_cranelift(&imp_i32).unwrap(),
                compile_library_cranelift(&imp_i64).unwrap(),
            ],
            None
        ),
        Err(LibraryLinkError::ImportShapeMismatch(_))
    ));
}

/// 9. Real prebuilt clang-compiled `pg_heap.temeno` (dlmalloc) & `pg_libc.temeno` compile-once
///    PIC verification + shared bump-allocator library differential test.
#[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
#[test]
fn pic_real_prebuilt_pg_heap_and_allocator_lib() {
    let heap_path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../browser/web/assets/pg_heap.temeno"
    );
    let libc_path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../browser/web/assets/pg_libc.temeno"
    );
    if let (Ok(heap_bytes), Ok(libc_bytes)) = (std::fs::read(heap_path), std::fs::read(libc_path)) {
        let heap_mod = temen_encode::decode_unit(&heap_bytes).expect("decode pg_heap.temeno");
        let libc_mod = temen_encode::decode_unit(&libc_bytes).expect("decode pg_libc.temeno");
        let heap_u = unit_from_module(heap_mod);
        let libc_u = unit_from_module(libc_mod);

        let cr_heap = compile_library_cranelift(&heap_u).expect("PIC Cranelift pg_heap");
        let cr_libc = compile_library_cranelift(&libc_u).expect("PIC Cranelift pg_libc");
        let bc_heap = compile_library_bytecode(&heap_u).expect("PIC Bytecode pg_heap");
        let bc_libc = compile_library_bytecode(&libc_u).expect("PIC Bytecode pg_libc");

        assert!(cr_heap.export_func("malloc").is_some());
        assert!(cr_heap.export_func("free").is_some());

        let cr_linked =
            link_libraries(&[cr_libc, cr_heap], Some("malloc")).expect("link pg_libc + pg_heap cr");
        let bc_linked =
            link_libraries(&[bc_libc, bc_heap], Some("malloc")).expect("link pg_libc + pg_heap bc");
        assert!(cr_linked.export_func("malloc").is_some());
        assert!(bc_linked.export_func("free").is_some());
    }

    // Shared bump-allocator PIC library (`bump_alloc(size) -> ptr`) shared across 2 domains.
    let alloc_lib = unit(
        r#"
memory 22
data 65536 "\x00\x00\x02\x00\x00\x00\x00\x00"
export 0 func "bump_alloc" 0

func (i64) -> (i64) {
block 0 (v0: i64) {
  v1 = data.self 65536
  v2 = i64.load v1
  v3 = i64.add v2 v0
  i64.store v1 v3
  return v2
}
}
"#,
    );

    let app_alloc = unit(
        r#"
memory 22
type 0 func (i64) -> (i64)
import 0 func "bump_alloc" 0
export 0 func "bench_alloc" 0

func (i64) -> (i64) {
block 0 (v0: i64) {
  v1 = i64.const 0
  br 1 (v0, v1)
}
block 1 (v2: i64, v3: i64) {
  v4 = i64.eqz v2
  br_if v4 2 (v3) 3 (v2)
}
block 2 in 1 (v5: i64) {
  return v5
}
block 3 in 1 (v6: i64) {
  v7 = i64.const 16
  v8 = i32.const 0
  v9 = call.sym 0 v8 (v7)
  v10 = i64.const 1
  v11 = i64.sub v6 v10
  br 1 (v11, v9)
}
}
"#,
    );

    let units = [alloc_lib, app_alloc];
    let cr_alloc = compile_library_cranelift(&units[0]).unwrap();
    let cr_app = compile_library_cranelift(&units[1]).unwrap();
    let cr_prog = link_libraries(&[cr_alloc, cr_app], Some("bench_alloc")).unwrap();

    let (lib_idx, fn_idx) = cr_prog.export_func("bench_alloc").unwrap();
    let out1 = run_linked_entry(&cr_prog, lib_idx, fn_idx, &[100], RunConfig::default());
    let out2 = run_linked_entry(&cr_prog, lib_idx, fn_idx, &[100], RunConfig::default());
    let expected_100 = 0x20000 + 99 * 16;
    assert_eq!(exit_values(&out1.exit), Some(&[expected_100][..]));
    assert_eq!(exit_values(&out2.exit), Some(&[expected_100][..]));

    let bc_alloc = compile_library_bytecode(&units[0]).unwrap();
    let bc_app = compile_library_bytecode(&units[1]).unwrap();
    let bc_prog = link_libraries(&[bc_alloc, bc_app], Some("bench_alloc")).unwrap();
    let bc_out = run_linked(&bc_prog, &[100], RunConfig::default());
    assert_eq!(exit_values(&bc_out.exit), Some(&[expected_100][..]));
}

/// Optional microbenchmark comparing PIC `call.sym` vs statically linked `call` for a tight
/// bump-allocator loop (run with `--release -- --ignored --nocapture`).
#[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
#[test]
#[ignore]
fn bench_pic_allocator_vs_static() {
    let alloc_lib = unit(
        r#"
memory 25
data 65536 "\x00\x00\x02\x00\x00\x00\x00\x00"
export 0 func "bump_alloc" 0

func (i64) -> (i64) {
block 0 (v0: i64) {
  v1 = data.self 65536
  v2 = i64.load v1
  v3 = i64.add v2 v0
  i64.store v1 v3
  return v2
}
}
"#,
    );
    let app_alloc = unit(
        r#"
memory 25
type 0 func (i64) -> (i64)
import 0 func "bump_alloc" 0
export 0 func "bench_alloc" 0

func (i64) -> (i64) {
block 0 (v0: i64) {
  v1 = i64.const 0
  br 1 (v0, v1)
}
block 1 (v2: i64, v3: i64) {
  v4 = i64.eqz v2
  br_if v4 2 (v3) 3 (v2)
}
block 2 in 1 (v5: i64) {
  return v5
}
block 3 in 1 (v6: i64) {
  v7 = i64.const 16
  v8 = i32.const 0
  v9 = call.sym 0 v8 (v7)
  v10 = i64.const 1
  v11 = i64.sub v6 v10
  br 1 (v11, v9)
}
}
"#,
    );

    let iters: i64 = 1_000_000;
    // PIC compile-once
    let cr_alloc = compile_library_cranelift(&alloc_lib).unwrap();
    let cr_app = compile_library_cranelift(&app_alloc).unwrap();
    let cr_prog = link_libraries(&[cr_alloc, cr_app], Some("bench_alloc")).unwrap();
    let t0 = std::time::Instant::now();
    let pic_out = run_linked(&cr_prog, &[iters], RunConfig::default());
    let pic_dt = t0.elapsed();

    // Static link + compile
    let static_mod = temen_ir::link(&[alloc_lib, app_alloc]).unwrap();
    let entry = static_mod
        .exports
        .iter()
        .find(|e| e.name == "bench_alloc")
        .unwrap()
        .func;
    let static_eng = temen_runtime::compile_cranelift(&static_mod).unwrap();
    let t1 = std::time::Instant::now();
    let static_out = temen_runtime::run(static_eng, entry, &[iters], RunConfig::default());
    let static_dt = t1.elapsed();

    assert_eq!(exit_values(&pic_out.exit), exit_values(&static_out.exit));
    let pic_ns = pic_dt.as_nanos() as f64 / iters as f64;
    let static_ns = static_dt.as_nanos() as f64 / iters as f64;
    eprintln!(
        "allocator 1M calls: PIC={:.2} ns/call ({:?}) vs Static={:.2} ns/call ({:?}) (delta={:+.2} ns/call)",
        pic_ns,
        pic_dt,
        static_ns,
        static_dt,
        pic_ns - static_ns
    );
}

// ---------------------------------------------------------------------------
// Stage 4 PR 2 (#3192): Compile-once PIC caching for guest `Jit.compile_linked` (`dlopen`)
// ---------------------------------------------------------------------------

fn encode_dlopen_symtab(
    place: Option<u64>,
    funcs: &[(&str, temen_ir::Resolved)],
    data: &[(&str, u64)],
) -> Vec<u8> {
    let mut tbl = temen_ir::SymbolTable {
        place,
        ..Default::default()
    };
    for &(name, res) in funcs {
        tbl.funcs.insert(name.to_string(), res);
    }
    for &(name, addr) in data {
        tbl.data.insert(name.to_string(), addr);
    }
    temen_encode::encode_symbol_table(&tbl)
}

fn compile_host_engines(src: &str) -> Vec<(&'static str, temen_runtime::Engine, RunMode)> {
    let m = temen_text::parse_module(src).expect("parse host");
    temen_verify::verify_module(&m).expect("verify host");
    #[cfg_attr(
        not(all(feature = "cranelift", not(target_family = "wasm"))),
        allow(unused_mut)
    )]
    let mut out = vec![(
        "bytecode",
        temen_runtime::compile_bytecode(&m).expect("compile bytecode"),
        RunMode::Cooperative,
    )];
    #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
    {
        out.push((
            "cranelift",
            temen_runtime::compile_cranelift(&m).expect("compile cranelift"),
            RunMode::Parallel,
        ));
    }
    out
}

/// Guest `Jit.compile_linked` (`dlopen`) compiles a `.temeno` PIC plugin **once** into the
/// shared [`CodeCache`] and reuses the exact same compiled code across:
/// - 3 independent domains at different `dbase`s and `data.sym` bindings (`compiled_libraries == 1`),
/// - 2 coexisting instances at two different `dbase`s inside a **single** domain (`Jit.invoke` AND
///   `Jit.install` + `call.dyn`), each preserving its own `DataSelf` counter, `DataSym`, `CallSym`,
///   and `RefFunc` callback!
#[test]
fn pic_dlopen_multi_domain_zero_recompile_and_dual_instance() {
    // Plugin `.temeno`:
    //   data 0: u64 counter initialized to 10
    //   imports: `add_base(i64) -> i64`
    //   func 0(x: i64) -> i64:
    //     c = *data.self(0); *data.self(0) = c + 1;
    //     k = *data.sym("ext_k");
    //     cb = ref.func 1;
    //     d = call.dyn cb(x);           // 2 * x
    //     b = call.sym "add_base"(d);   // 2 * x + 1000
    //     return b + c * 10 + k
    //   func 1(v: i64) -> i64: return v * 2
    let plugin = unit(
        r#"
memory 18
type 0 func (i64) -> (i64)
import 0 func "add_base" 0
data 0 "\x0a\x00\x00\x00\x00\x00\x00\x00"

func (i64) -> (i64) {
block 0 (vx: i64) {
  vp = data.self 0
  vc = i64.load vp
  v1 = i64.const 1
  vc1 = i64.add vc v1
  i64.store vp vc1
  vkp = data.sym "ext_k" 0
  vk = i64.load vkp
  vcb = ref.func 1
  vd = call.dyn (i64) -> (i64) vcb (vx)
  vi0 = i32.const 0
  vb = call.sym 0 vi0 (vd)
  v10 = i64.const 10
  vc10 = i64.mul vc v10
  vs1 = i64.add vb vc10
  vs2 = i64.add vs1 vk
  return vs2
}
}

func (i64) -> (i64) {
block 0 (v0: i64) {
  v2 = i64.const 2
  vr = i64.mul v0 v2
  return vr
}
}
"#,
    );
    let plugin_bytes = temen_encode::encode_unit(&plugin.module);

    // Host module:
    //   func 0(jit_h, ir_len, sym1_len, sym2_len):
    //     - compile_linked(ir @ 0x10000, sym1 @ 0x14000) -> h1
    //     - compile_linked(ir @ 0x10000, sym2 @ 0x16000) -> h2 (if sym2_len > 0)
    //     - install h1 -> s1; call via invoke(h1, 3) and call.dyn(s1, 4)
    //     - if sym2_len > 0: install h2 -> s2; call.dyn(s2, 5) then call.dyn(s1, 6)
    //       returns r1 * 1_000_000_000 + r2 * 1_000_000 + r3 * 1_000 + r4 (packed)
    //   func 1(x: i64) -> i64: return x + 1000  (immutable base slot 1!)
    let host_src = r#"
memory 18

func (i32, i64, i64, i64) -> (i64) {
block 0 (vjit: i32, vir_len: i64, vs1_len: i64, vs2_len: i64) {
  vir = i64.const 65536
  vs1p = i64.const 81920
  vh1 = call.cap 9 5 (i64, i64, i64, i64) -> (i64) vjit (vir, vir_len, vs1p, vs1_len)
  vsl1 = call.cap 9 3 (i64) -> (i64) vjit (vh1)
  vsl1_32 = i32.wrap_i64 vsl1
  va3 = i64.const 3
  vr1 = call.cap 9 1 (i64, i64) -> (i64) vjit (vh1, va3)
  va4 = i64.const 4
  vr2 = call.dyn (i64) -> (i64) vsl1_32 (va4)
  vz = i64.const 0
  vhas2 = i64.gt_u vs2_len vz
  br_if vhas2 1 (vjit, vir, vir_len, vs2_len, vsl1_32, vr1, vr2) 2 (vr1, vr2)
}
block 1 in 0 (vjit1: i32, vir1: i64, vir_len1: i64, vs2_len1: i64, vsl1_b: i32, vr1_b: i64, vr2_b: i64) {
  vs2p = i64.const 90112
  vh2 = call.cap 9 5 (i64, i64, i64, i64) -> (i64) vjit1 (vir1, vir_len1, vs2p, vs2_len1)
  vsl2 = call.cap 9 3 (i64) -> (i64) vjit1 (vh2)
  vsl2_32 = i32.wrap_i64 vsl2
  va5 = i64.const 5
  vr3 = call.dyn (i64) -> (i64) vsl2_32 (va5)
  va6 = i64.const 6
  vr4 = call.dyn (i64) -> (i64) vsl1_b (va6)
  vm = i64.const 10000
  vt1 = i64.mul vr1_b vm
  vt2 = i64.add vt1 vr2_b
  vt3 = i64.mul vt2 vm
  vt4 = i64.add vt3 vr3
  vt5 = i64.mul vt4 vm
  vt6 = i64.add vt5 vr4
  return vt6
}
block 2 in 0 (vr1_c: i64, vr2_c: i64) {
  vm = i64.const 10000
  vt1 = i64.mul vr1_c vm
  vt2 = i64.add vt1 vr2_c
  return vt2
}
}

func (i64) -> (i64) {
block 0 (v0: i64) {
  vk = i64.const 1000
  vr = i64.add v0 vk
  return vr
}
}
"#;

    let jit_h = i64::from(temen_ir::handles::pack(0, 1));
    for (eng_name, eng, mode) in compile_host_engines(host_src) {
        let cache = Arc::new(CodeCache::new());
        assert_eq!(cache.compiled_libraries(), 0);

        // 1a: 3 independent domains sharing `cache` at distinct `dbase`s & `ext_k` values.
        for (dbase, ext_k) in [(0x20000u64, 5u64), (0x24000u64, 7u64), (0x28000u64, 9u64)] {
            let ext_addr = 0x1c000u64;
            let sym1 = encode_dlopen_symtab(
                Some(dbase),
                &[("add_base", temen_ir::Resolved::Slot(1))],
                &[("ext_k", ext_addr)],
            );
            let mut init = vec![0u8; 0x30000];
            init[0x10000..0x10000 + plugin_bytes.len()].copy_from_slice(&plugin_bytes);
            init[0x14000..0x14000 + sym1.len()].copy_from_slice(&sym1);
            init[ext_addr as usize..ext_addr as usize + 8].copy_from_slice(&ext_k.to_le_bytes());

            let out = temen_runtime::run(
                eng.clone(),
                0,
                &[jit_h, plugin_bytes.len() as i64, sym1.len() as i64, 0],
                RunConfig {
                    mode,
                    code_cache: Some(Arc::clone(&cache)),
                    init_mem: Some(init),
                    initial_grants: vec![temen_runtime::InitialGrant {
                        name: "jit".into(),
                        kind: temen_runtime::GrantKind::Jit(temen_runtime::JitGrantConfig::new(5)),
                    }],
                    ..RunConfig::default()
                },
            );
            // r1(x=3, c=10) = (6 + 1000) + 100 + ext_k = 1106 + ext_k
            // r2(x=4, c=11) = (8 + 1000) + 110 + ext_k = 1118 + ext_k
            let r1 = 1106 + ext_k as i64;
            let r2 = 1118 + ext_k as i64;
            assert_eq!(
                out.exit,
                ContextExit::Returned(vec![r1 * 10000 + r2]),
                "{eng_name} dbase={dbase:#x} ext_k={ext_k}"
            );
            assert_eq!(
                cache.compiled_libraries(),
                1,
                "{eng_name}: CodeCache must compile the PIC plugin exactly once across domains"
            );
        }

        // 1b: TWO coexisting instances of the same `.temeno` in ONE domain at different `dbase`s!
        let ext1_addr = 0x1c000u64;
        let ext2_addr = 0x1c008u64;
        let sym1 = encode_dlopen_symtab(
            Some(0x20000),
            &[("add_base", temen_ir::Resolved::Slot(1))],
            &[("ext_k", ext1_addr)],
        );
        let sym2 = encode_dlopen_symtab(
            Some(0x24000),
            &[("add_base", temen_ir::Resolved::Slot(1))],
            &[("ext_k", ext2_addr)],
        );
        let mut init = vec![0u8; 0x30000];
        init[0x10000..0x10000 + plugin_bytes.len()].copy_from_slice(&plugin_bytes);
        init[0x14000..0x14000 + sym1.len()].copy_from_slice(&sym1);
        init[0x16000..0x16000 + sym2.len()].copy_from_slice(&sym2);
        init[ext1_addr as usize..ext1_addr as usize + 8].copy_from_slice(&3u64.to_le_bytes());
        init[ext2_addr as usize..ext2_addr as usize + 8].copy_from_slice(&200u64.to_le_bytes());

        let out = temen_runtime::run(
            eng.clone(),
            0,
            &[
                jit_h,
                plugin_bytes.len() as i64,
                sym1.len() as i64,
                sym2.len() as i64,
            ],
            RunConfig {
                mode,
                code_cache: Some(Arc::clone(&cache)),
                init_mem: Some(init),
                initial_grants: vec![temen_runtime::InitialGrant {
                    name: "jit".into(),
                    kind: temen_runtime::GrantKind::Jit(temen_runtime::JitGrantConfig::new(5)),
                }],
                ..RunConfig::default()
            },
        );
        // inst1: r1(x=3, c=10, ext=3) = 1109; r2(x=4, c=11, ext=3) = 1121
        // inst2: r3(x=5, c=10, ext=200) = 10 + 1000 + 100 + 200 = 1310 (independent c=10!)
        // inst1: r4(x=6, c=12, ext=3) = 12 + 1000 + 120 + 3 = 1135 (c continued at 12!)
        let want = ((1109i64 * 10000 + 1121) * 10000 + 1310) * 10000 + 1135;
        assert_eq!(
            out.exit,
            ContextExit::Returned(vec![want]),
            "{eng_name} dual-instance in one domain"
        );
        assert_eq!(
            cache.compiled_libraries(),
            1,
            "{eng_name}: dual-instance in one domain must still reuse the single cached PIC unit"
        );
    }
}

/// Dynamic PIC `Jit.compile_linked` works with `table_log2 == 0` (`Jit.invoke` succeeds via
/// `CodeCache` while `Jit.install` still returns `-ENOSPC`), and propagates per-instance GOTs into
/// BOTH guest fibers (`cont.new`/`suspend`) AND spawned OS threads (`thread.spawn`/`thread.join`)!
#[test]
fn pic_dlopen_zero_table_log2_and_threads_and_fibers() {
    // 12a: `table_log2 == 0` plugin using DataSelf + DataSym + CallSym (no RefFunc/ThreadSpawn).
    let simple_plugin = unit(
        r#"
memory 18
type 0 func (i64) -> (i64)
import 0 func "inc" 0
data 0 "\x2a\x00\x00\x00\x00\x00\x00\x00"

func () -> (i64) {
block 0 () {
  vp = data.self 0
  va = i64.load vp
  vkp = data.sym "k" 0
  vk = i64.load vkp
  vi0 = i32.const 0
  vb = call.sym 0 vi0 (va)
  vr = i64.add vb vk
  return vr
}
}
"#,
    );
    let simple_bytes = temen_encode::encode_unit(&simple_plugin.module);
    let host_zero_src = r#"
memory 18
func (i32, i64, i64) -> (i64) {
block 0 (vjit: i32, vir_len: i64, vs_len: i64) {
  vir = i64.const 65536
  vsp = i64.const 81920
  vh = call.cap 9 5 (i64, i64, i64, i64) -> (i64) vjit (vir, vir_len, vsp, vs_len)
  vr = call.cap 9 1 (i64) -> (i64) vjit (vh)
  vinst = call.cap 9 3 (i64) -> (i64) vjit (vh)
  v1000 = i64.const 1000
  vt = i64.mul vr v1000
  vout = i64.add vt vinst
  return vout
}
}
func (i64) -> (i64) {
block 0 (v0: i64) {
  v1 = i64.const 1
  vr = i64.add v0 v1
  return vr
}
}
"#;
    let jit_h = i64::from(temen_ir::handles::pack(0, 1));
    for (eng_name, eng, mode) in compile_host_engines(host_zero_src) {
        let cache = Arc::new(CodeCache::new());
        let sym = encode_dlopen_symtab(
            Some(0x20000),
            &[("inc", temen_ir::Resolved::Slot(1))],
            &[("k", 0x1c000)],
        );
        let mut init = vec![0u8; 0x30000];
        init[0x10000..0x10000 + simple_bytes.len()].copy_from_slice(&simple_bytes);
        init[0x14000..0x14000 + sym.len()].copy_from_slice(&sym);
        init[0x1c000..0x1c008].copy_from_slice(&7u64.to_le_bytes());

        let out = temen_runtime::run(
            eng,
            0,
            &[jit_h, simple_bytes.len() as i64, sym.len() as i64],
            RunConfig {
                mode,
                code_cache: Some(Arc::clone(&cache)),
                init_mem: Some(init),
                initial_grants: vec![temen_runtime::InitialGrant {
                    name: "jit".into(),
                    kind: temen_runtime::GrantKind::Jit(temen_runtime::JitGrantConfig::new(0)),
                }],
                ..RunConfig::default()
            },
        );
        // vr = (42 + 1) + 7 = 50; vinst = -ENOSPC (-28)
        let want = 50 * 1000 + temen_ir::errno::ENOSPC;
        assert_eq!(
            out.exit,
            ContextExit::Returned(vec![want]),
            "{eng_name} table_log2 == 0"
        );
        assert_eq!(cache.compiled_libraries(), 1);
    }

    // 12b: PIC plugin that uses BOTH a guest fiber (`ref.func 1` -> `cont.new` -> `suspend`) AND a
    // spawned thread (`thread.spawn 2`) — BOTH reading & updating `data.self 0` via the unit's GOT!
    let conc_plugin = unit(
        r#"
memory 18
data 0 "\x64\x00\x00\x00\x00\x00\x00\x00"

func () -> (i64) {
block 0 () {
  vf = ref.func 1
  vz = i64.const 0
  vk = cont.new vf vz
  va1 = i64.const 5
  vs1, vv1 = cont.resume vk va1
  va2 = i64.const 11
  vs2, vv2 = cont.resume vk va2
  vt = thread.spawn 2 vz vz
  vj_st, vj = thread.join vt
  vsum = i64.add vv1 vv2
  vtot = i64.add vsum vj
  return vtot
}
}

func (i64, i64) -> (i64) {
block 0 (vsp: i64, varg: i64) {
  vp = data.self 0
  vc = i64.load vp
  v1 = i64.add vc varg
  i64.store vp v1
  vr = suspend v1
  vc2 = i64.load vp
  v2 = i64.add vc2 vr
  i64.store vp v2
  return v2
}
}

func (i64, i64) -> (i64) {
block 0 (vsp: i64, varg: i64) {
  vp = data.self 0
  vc = i64.load vp
  v3 = i64.const 1000
  vr = i64.add vc v3
  return vr
}
}
"#,
    );
    let conc_bytes = temen_encode::encode_unit(&conc_plugin.module);
    let host_conc_src = r#"
memory 18
func (i32, i64, i64) -> (i64) {
block 0 (vjit: i32, vir_len: i64, vs_len: i64) {
  vir = i64.const 65536
  vsp = i64.const 81920
  vh = call.cap 9 5 (i64, i64, i64, i64) -> (i64) vjit (vir, vir_len, vsp, vs_len)
  vr = call.cap 9 1 (i64) -> (i64) vjit (vh)
  return vr
}
}
"#;
    for (eng_name, eng, mode) in compile_host_engines(host_conc_src) {
        let cache = Arc::new(CodeCache::new());
        for dbase in [0x20000u64, 0x28000u64] {
            let sym = encode_dlopen_symtab(Some(dbase), &[], &[]);
            let mut init = vec![0u8; 0x30000];
            init[0x10000..0x10000 + conc_bytes.len()].copy_from_slice(&conc_bytes);
            init[0x14000..0x14000 + sym.len()].copy_from_slice(&sym);

            let out = temen_runtime::run(
                eng.clone(),
                0,
                &[jit_h, conc_bytes.len() as i64, sym.len() as i64],
                RunConfig {
                    mode,
                    code_cache: Some(Arc::clone(&cache)),
                    init_mem: Some(init),
                    initial_grants: vec![temen_runtime::InitialGrant {
                        name: "jit".into(),
                        kind: temen_runtime::GrantKind::Jit(temen_runtime::JitGrantConfig::new(5)),
                    }],
                    ..RunConfig::default()
                },
            );
            // Initial *data.self(0) = 100.
            // Fiber resume 1 (arg=5): stores 105, suspends vv1 = 105.
            // Fiber resume 2 (arg=11): stores 116, returns vv2 = 116.
            // Thread spawn 2: reads 116, returns vj = 1116.
            // Total = 105 + 116 + 1116 = 1337.
            assert_eq!(
                out.exit,
                ContextExit::Returned(vec![1337]),
                "{eng_name} concurrent PIC dlopen fiber+thread at dbase={dbase:#x}"
            );
            assert_eq!(cache.compiled_libraries(), 1);
        }
    }
}

/// Composing PR 1 static-linked [`temen_runtime::LinkedProgram`] base domains with PR 2 dynamic
/// `dlopen` (`Jit.compile_linked`): a 2-library static-linked domain (`base_unit_count == 2`)
/// dynamically loads a 3rd `.temeno` PIC plugin that imports a function from static library 0 via
/// `call.sym`!
#[test]
fn pic_dlopen_on_top_of_linked_program_base() {
    // Static lib 0 (`math_lib`): slot 0 = `triple(x) -> x * 3`
    let math_u = unit(
        r#"
memory 18
export 0 func "triple" 0
func (i64) -> (i64) {
block 0 (v0: i64) {
  v3 = i64.const 3
  vr = i64.mul v0 v3
  return vr
}
}
"#,
    );
    // Dynamic plugin `.temeno`: imports `triple` (slot 0!), has own global 20, returns `triple(x) + 20`.
    let dyn_u = unit(
        r#"
memory 18
type 0 func (i64) -> (i64)
import 0 func "triple" 0
data 0 "\x14\x00\x00\x00\x00\x00\x00\x00"

func (i64) -> (i64) {
block 0 (vx: i64) {
  vp = data.self 0
  vc = i64.load vp
  vi0 = i32.const 0
  vt = call.sym 0 vi0 (vx)
  vr = i64.add vt vc
  return vr
}
}
"#,
    );
    let dyn_bytes = temen_encode::encode_unit(&dyn_u.module);
    let sym = encode_dlopen_symtab(
        Some(0x28000),
        &[("triple", temen_ir::Resolved::Slot(0))],
        &[],
    );

    // Static lib 1 (`app_lib`): slot 1 = `main(jit_h, ir_len, sym_len)` dlopens `dyn_u` and calls
    // it via BOTH `Jit.invoke` and `Jit.install` + `call.dyn`.
    let app_u = unit(
        r#"
memory 18
export 0 func "main" 0
func (i32, i64, i64) -> (i64) {
block 0 (vjit: i32, vir_len: i64, vs_len: i64) {
  vir = i64.const 131072
  vsp = i64.const 147456
  vh = call.cap 9 5 (i64, i64, i64, i64) -> (i64) vjit (vir, vir_len, vsp, vs_len)
  vsl = call.cap 9 3 (i64) -> (i64) vjit (vh)
  vsl32 = i32.wrap_i64 vsl
  va7 = i64.const 7
  vr1 = call.cap 9 1 (i64, i64) -> (i64) vjit (vh, va7)
  va10 = i64.const 10
  vr2 = call.dyn (i64) -> (i64) vsl32 (va10)
  v1000 = i64.const 1000
  vt = i64.mul vr1 v1000
  vout = i64.add vt vr2
  return vout
}
}
"#,
    );

    let jit_h = i64::from(temen_ir::handles::pack(0, 1));
    let run_engine =
        |name: &str, prog: &temen_runtime::LinkedProgram, cache: Arc<CodeCache>, mode: RunMode| {
            let mut init = vec![0u8; 0x30000];
            init[0x20000..0x20000 + dyn_bytes.len()].copy_from_slice(&dyn_bytes);
            init[0x24000..0x24000 + sym.len()].copy_from_slice(&sym);
            let out = run_linked(
                prog,
                &[jit_h, dyn_bytes.len() as i64, sym.len() as i64],
                RunConfig {
                    mode,
                    code_cache: Some(Arc::clone(&cache)),
                    init_mem: Some(init),
                    initial_grants: vec![temen_runtime::InitialGrant {
                        name: "jit".into(),
                        kind: temen_runtime::GrantKind::Jit(temen_runtime::JitGrantConfig::new(5)),
                    }],
                    ..RunConfig::default()
                },
            );
            // vr1(7) = 21 + 20 = 41; vr2(10) = 30 + 20 = 50 -> 41050
            assert_eq!(out.exit, ContextExit::Returned(vec![41050]), "{name}");
            assert_eq!(cache.compiled_libraries(), 3, "{name}: 2 static + 1 dlopen");
        };

    let bc_cache = Arc::new(CodeCache::new());
    let bc_m = bc_cache.get_or_compile_library_bytecode(&math_u).unwrap();
    let bc_a = bc_cache.get_or_compile_library_bytecode(&app_u).unwrap();
    let bc_prog = link_libraries(&[bc_m, bc_a], Some("main")).unwrap();
    run_engine("bytecode", &bc_prog, bc_cache, RunMode::Cooperative);

    #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
    {
        let cr_cache = Arc::new(CodeCache::new());
        let cr_m = cr_cache.get_or_compile_library_cranelift(&math_u).unwrap();
        let cr_a = cr_cache.get_or_compile_library_cranelift(&app_u).unwrap();
        let cr_prog = link_libraries(&[cr_m, cr_a], Some("main")).unwrap();
        run_engine("cranelift", &cr_prog, cr_cache, RunMode::Parallel);
    }
}

/// Fail-closed fallback: when a `KIND_OBJECT` unit imports a **mutable / unfilled** slot
/// (`slot >= n_own`), `Jit.compile_linked` falls back cleanly to eager linking (never caching a
/// stale raw pointer into `LibraryGot`), so late-filling that slot works identically on both
/// engines and leaves `CodeCache::compiled_libraries() == 0`.
#[test]
fn pic_dlopen_mutable_slot_fallback_preserves_late_fill() {
    // Caller plugin imports `late_fn` bound to mutable slot 1 (`>= n_own == 1`) which is EMPTY at
    // `compile_linked` time and filled later via `Jit.install`!
    let caller_u = unit(
        r#"
memory 18
type 0 func (i64) -> (i64)
import 0 func "late_fn" 0

func (i64) -> (i64) {
block 0 (vx: i64) {
  vi0 = i32.const 0
  vr = call.sym 0 vi0 (vx)
  return vr
}
}
"#,
    );
    let callee_m = temen_text::parse_module(
        r#"
memory 18
func (i64) -> (i64) {
block 0 (vx: i64) {
  v99 = i64.const 99
  vr = i64.add vx v99
  return vr
}
}
"#,
    )
    .unwrap();
    temen_verify::verify_module(&callee_m).unwrap();
    let caller_bytes = temen_encode::encode_unit(&caller_u.module);
    let callee_bytes = temen_encode::encode_module(&callee_m);
    let sym = encode_dlopen_symtab(None, &[("late_fn", temen_ir::Resolved::Slot(1))], &[]);

    // Host has 1 function (`n_own == 1`), so first `Jit.install` gets slot 1!
    let host_src = r#"
memory 18
func (i32, i64, i64, i64) -> (i64) {
block 0 (vjit: i32, vc_len: i64, vs_len: i64, vcal_len: i64) {
  vcp = i64.const 65536
  vsp = i64.const 81920
  vcalp = i64.const 98304
  vh_caller = call.cap 9 5 (i64, i64, i64, i64) -> (i64) vjit (vcp, vc_len, vsp, vs_len)
  vh_callee = call.cap 9 0 (i64, i64) -> (i64) vjit (vcalp, vcal_len)
  vslot = call.cap 9 3 (i64) -> (i64) vjit (vh_callee)
  va = i64.const 1
  vr = call.cap 9 1 (i64, i64) -> (i64) vjit (vh_caller, va)
  return vr
}
}
"#;
    let jit_h = i64::from(temen_ir::handles::pack(0, 1));
    for (eng_name, eng, mode) in compile_host_engines(host_src) {
        let cache = Arc::new(CodeCache::new());
        let mut init = vec![0u8; 0x30000];
        init[0x10000..0x10000 + caller_bytes.len()].copy_from_slice(&caller_bytes);
        init[0x14000..0x14000 + sym.len()].copy_from_slice(&sym);
        init[0x18000..0x18000 + callee_bytes.len()].copy_from_slice(&callee_bytes);

        let out = temen_runtime::run(
            eng,
            0,
            &[
                jit_h,
                caller_bytes.len() as i64,
                sym.len() as i64,
                callee_bytes.len() as i64,
            ],
            RunConfig {
                mode,
                code_cache: Some(Arc::clone(&cache)),
                init_mem: Some(init),
                initial_grants: vec![temen_runtime::InitialGrant {
                    name: "jit".into(),
                    kind: temen_runtime::GrantKind::Jit(temen_runtime::JitGrantConfig::new(4)),
                }],
                ..RunConfig::default()
            },
        );
        assert_eq!(out.exit, ContextExit::Returned(vec![100]), "{eng_name}");
        assert_eq!(
            cache.compiled_libraries(),
            0,
            "{eng_name}: mutable/unfilled slot import must fall back instead of caching PIC code"
        );
    }
}

#[test]
fn compiled_library_handle_regrants_across_spawn_and_links_without_recompiling() {
    // #3273: compile two Stage 4 PIC libraries ONCE (`lib_imp` with a host function import + own
    // static data, and `lib_pure` standalone), grant them to a parent domain via
    // `GrantKind::CompiledLibrary`, and verify the parent can re-grant both to §14 children (via
    // `SpawnRec` grants and `Instantiator.grant` op 6). Each child links `lib_imp` via
    // `Jit.link_library` (op 7) at its own `dbase` and directly invokes `lib_pure` via `Jit.invoke`
    // (op 1), sharing the compiled code with ZERO additional Cranelift compilations!
    let lib_imp_u = unit(
        r#"
memory 18
type 0 func (i64) -> (i64)
import 0 func "helper" 0
data 0 "01234567"
export 0 func "run" 0
func (i64) -> (i64) {
block 0 (vx: i64) {
  ; Read byte 0 from own relocated data (`data.self`), add to `helper(vx)`, increment byte 0.
  vp = data.self 0
  vb = i64.load8_u vp
  vb1 = i64.const 1
  vb_next = i64.add vb vb1
  i64.store8 vp vb_next
  vi0 = i32.const 0
  vh = call.sym 0 vi0 (vx)
  vr = i64.add vh vb
  return vr
}
}
"#,
    );
    let lib_pure_u = unit(
        r#"
memory 18
export 0 func "double" 0
func (i64) -> (i64) {
block 0 (vx: i64) {
  vr = i64.add vx vx
  return vr
}
}
"#,
    );

    // Child module: func 0 = entry `() -> (i64)`, func 1 = `helper(x) -> x * 10` (slot 1, immutable!).
    // Receives `"jit"`, `"lib_imp"` (via SpawnRec grant), and receives `"lib_pure"` or calls it too.
    // Links `lib_imp` at `dbase = 0x18000` (with `helper -> Slot(1)`), calls it twice (seeing its
    // own data mutate from '0' (48) to '1' (49)), and directly calls `Jit.invoke(lib_pure, 5)` (= 10).
    let sym = encode_dlopen_symtab(
        Some(0x18000),
        &[("helper", temen_ir::Resolved::Slot(1))],
        &[],
    );
    let sym_len = sym.len();
    let sym_hex: String = sym.iter().map(|b| format!("\\x{b:02x}")).collect();
    let child_src = format!(
        r#"
memory 18
data 32768 "jit"
data 32784 "lib_imp"
data 32800 "lib_pure"
data 32816 "gate"
data 36864 "{sym_hex}"
func () -> (i64) {{
block 0 () {{
  vh0 = i32.const 0
  vpj = i64.const 32768
  vlj = i64.const 3
  vjit = call.cap 4294967295 2 (i64, i64) -> (i32) vh0 (vpj, vlj)
  vpi = i64.const 32784
  vli = i64.const 7
  vlib_imp = call.cap 4294967295 2 (i64, i64) -> (i32) vh0 (vpi, vli)
  vpp = i64.const 32800
  vlp = i64.const 8
  vlib_pure = call.cap 4294967295 2 (i64, i64) -> (i32) vh0 (vpp, vlp)
  vpg = i64.const 32816
  vlg = i64.const 4
  vgate = call.cap 4294967295 2 (i64, i64) -> (i32) vh0 (vpg, vlg)

  ; Link `lib_imp` via Jit op 7 (`link_library(code_h, sym_ptr, sym_len)`) with zero recompilation.
  vsp = i64.const 36864
  vsl = i64.const {sym_len}
  vlib_imp64 = i64.extend_i32_s vlib_imp
  vunit = call.cap 9 7 (i64, i64, i64) -> (i64) vjit (vlib_imp64, vsp, vsl)
  v2 = i64.const 2
  v3 = i64.const 3
  vr1 = call.cap 9 1 (i64, i64) -> (i64) vjit (vunit, v2)
  vr2 = call.cap 9 1 (i64, i64) -> (i64) vjit (vunit, v3)

  ; Directly invoke standalone `lib_pure` via Jit op 1 (`invoke(lib_pure, 5)`) -> 10.
  vlib_pure64 = i64.extend_i32_s vlib_pure
  v5 = i64.const 5
  vr3 = call.cap 9 1 (i64, i64) -> (i64) vjit (vlib_pure64, v5)

  vs12 = i64.add vr1 vr2
  vs123 = i64.add vs12 vr3

  ; If `gate` pipe is granted (`vc1`), block reading the live-granted CompiledLibrary handle from
  ; the parent (guaranteeing `vc1` is alive during `Instantiator.grant`), then query `Code.window()`
  ; on that live-granted handle. Otherwise (`vc2`) query `Code.window()` on `lib_imp` directly.
  vz = i32.const 0
  vhas_gate = i32.ge_s vgate vz
  br_if vhas_gate 1 (vgate, vs123) 2 (vlib_imp, vs123)
}}
block 1 (vgate1: i32, vsum1: i64) {{
  vbuf = i64.const 40000
  v4 = i64.const 4
  vn = call.cap 0 0 (i64, i64) -> (i64) vgate1 (vbuf, v4)
  vgranted = i32.load vbuf
  vwin1 = call.cap 8 0 () -> (i64) vgranted ()
  vout1 = i64.add vsum1 vwin1
  return vout1
}}
block 2 (vlib2: i32, vsum2: i64) {{
  vwin2 = call.cap 8 0 () -> (i64) vlib2 ()
  vout2 = i64.add vsum2 vwin2
  return vout2
}}
}}
func (i64) -> (i64) {{
block 0 (vx: i64) {{
  v10 = i64.const 10
  vr = i64.mul vx v10
  return vr
}}
}}
"#
    );

    // Parent spawns two children with identical `CompiledLibrary` grants and returns their sum (350).
    let parent_src = r#"
memory 18
data 32768 "inst"
data 32784 "child"
data 32800 "budget"
data 32816 "jit"
data 32832 "lib_imp"
data 32848 "lib_pure"
data 32864 "gate"
func () -> (i64) {
block 0 () {
  vh0 = i32.const 0
  vpi = i64.const 32768
  vli = i64.const 4
  vinst = call.cap 4294967295 2 (i64, i64) -> (i32) vh0 (vpi, vli)
  vpc = i64.const 32784
  vlc = i64.const 5
  vchild_mod = call.cap 4294967295 2 (i64, i64) -> (i32) vh0 (vpc, vlc)
  vpb = i64.const 32800
  vlb = i64.const 6
  vbud = call.cap 4294967295 2 (i64, i64) -> (i32) vh0 (vpb, vlb)
  vpj = i64.const 32816
  vlj = i64.const 3
  vjit = call.cap 4294967295 2 (i64, i64) -> (i32) vh0 (vpj, vlj)
  vpl1 = i64.const 32832
  vll1 = i64.const 7
  vlib1 = call.cap 4294967295 2 (i64, i64) -> (i32) vh0 (vpl1, vll1)
  vpl2 = i64.const 32848
  vll2 = i64.const 8
  vlib2 = call.cap 4294967295 2 (i64, i64) -> (i32) vh0 (vpl2, vll2)

  ; Create a synchronization pipe (`self_op::PIPE = 14`) so `vc1` waits for `Instantiator.grant`.
  vp_fds = i64.const 35000
  vp_rc = call.cap 4294967295 14 (i64) -> (i32) vh0 (vp_fds)
  vr_end = i32.load vp_fds offset=0
  vw_end = i32.load vp_fds offset=4

  ; 4 grant records at 36000 (16 B each): "jit", "lib_imp", "lib_pure", "gate"
  vg = i64.const 36000
  vz32 = i32.const 0
  vn0 = i32.const 32816
  vl0 = i32.const 3
  i32.store vg vn0 offset=0
  i32.store vg vl0 offset=4
  i32.store vg vjit offset=8
  i32.store vg vz32 offset=12
  vn1 = i32.const 32832
  vl1 = i32.const 7
  i32.store vg vn1 offset=16
  i32.store vg vl1 offset=20
  i32.store vg vlib1 offset=24
  i32.store vg vz32 offset=28
  vn2 = i32.const 32848
  vl2 = i32.const 8
  i32.store vg vn2 offset=32
  i32.store vg vl2 offset=36
  i32.store vg vlib2 offset=40
  i32.store vg vz32 offset=44
  vn3 = i32.const 32864
  vl3 = i32.const 4
  i32.store vg vn3 offset=48
  i32.store vg vl3 offset=52
  i32.store vg vr_end offset=56
  i32.store vg vz32 offset=60

  ; SpawnRec at 36864: modh=vchild_mod, budget=vbud, grants=(36000, 4), region=-1
  vr = i64.const 36864
  vm1 = i32.const -1
  vg32 = i32.const 36000
  vgn4 = i32.const 4
  i32.store vr vz32 offset=0
  i32.store vr vm1 offset=4
  i32.store vr vchild_mod offset=8
  i32.store vr vbud offset=12
  i32.store vr vg32 offset=16
  i32.store vr vz32 offset=20
  i32.store vr vgn4 offset=24
  i32.store vr vz32 offset=28
  i32.store vr vm1 offset=48

  vc1 = call.cap 6 0 (i64) -> (i32) vinst (vr)
  ; Verify live `Instantiator.grant` (op 6) accepts a `CompiledLibrary` handle while `vc1` waits.
  vlib1_64 = i64.extend_i32_s vlib1
  vg_nptr = i64.const 35200
  vg_nch = i32.const 108
  i32.store vg_nptr vg_nch
  vg_nlen = i64.const 1
  vg_live = call.cap 6 6 (i32, i64, i64, i64) -> (i32) vinst (vc1, vlib1_64, vg_nptr, vg_nlen)
  vok_grant = i32.ge_s vg_live vz32
  br_if vok_grant 1 (vinst, vr, vc1, vw_end, vg_live) 2 ()
}
block 1 (vinst1: i32, vr1: i64, vc1_1: i32, vw_end1: i32, vg_live1: i32) {
  ; Send the live-granted handle to `vc1` over the gate pipe so `vc1` exercises it and exits.
  vmsg = i64.const 35008
  i32.store vmsg vg_live1 offset=0
  v4 = i64.const 4
  vw = call.cap 0 1 (i64, i64) -> (i64) vw_end1 (vmsg, v4)

  ; Spawn `vc2` with the first 3 grants (no gate pipe).
  vgn3 = i32.const 3
  i32.store vr1 vgn3 offset=24
  vc2 = call.cap 6 0 (i64) -> (i32) vinst1 (vr1)
  vs1, vv1 = call.cap 6 1 (i32) -> (i64, i64) vinst1 (vc1_1)
  vs2, vv2 = call.cap 6 1 (i32) -> (i64, i64) vinst1 (vc2)
  vsum = i64.add vv1 vv2
  return vsum
}
block 2 () {
  vbad = i64.const -1
  return vbad
}
}
"#;

    let child_m = temen_text::parse_module(&child_src).unwrap();
    temen_verify::verify_module(&child_m).unwrap();
    let parent_m = temen_text::parse_module(parent_src).unwrap();
    temen_verify::verify_module(&parent_m).unwrap();

    for (label, is_clif, mode) in [
        ("Bytecode Coop", false, RunMode::Cooperative),
        ("Bytecode Parallel", false, RunMode::Parallel),
        #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
        ("Cranelift Coop", true, RunMode::Cooperative),
        #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
        ("Cranelift Parallel", true, RunMode::Parallel),
    ] {
        let (parent_eng, child_eng, lib_imp, lib_pure) = if is_clif {
            #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
            {
                (
                    temen_runtime::compile_cranelift(&parent_m).unwrap(),
                    temen_runtime::compile_cranelift(&child_m).unwrap(),
                    compile_library_cranelift(&lib_imp_u).unwrap(),
                    compile_library_cranelift(&lib_pure_u).unwrap(),
                )
            }
            #[cfg(not(all(feature = "cranelift", not(target_family = "wasm"))))]
            unreachable!()
        } else {
            (
                temen_runtime::compile_bytecode(&parent_m).unwrap(),
                temen_runtime::compile_bytecode(&child_m).unwrap(),
                compile_library_bytecode(&lib_imp_u).unwrap(),
                compile_library_bytecode(&lib_pure_u).unwrap(),
            )
        };

        let cache = Arc::new(CodeCache::new());
        let out = temen_runtime::run(
            parent_eng,
            0,
            &[],
            RunConfig {
                mode,
                code_cache: Some(Arc::clone(&cache)),
                initial_grants: vec![
                    temen_runtime::InitialGrant {
                        name: "inst".into(),
                        kind: temen_runtime::GrantKind::Instantiator,
                    },
                    temen_runtime::InitialGrant {
                        name: "child".into(),
                        kind: temen_runtime::GrantKind::Module(child_eng),
                    },
                    temen_runtime::InitialGrant {
                        name: "budget".into(),
                        kind: temen_runtime::GrantKind::Budget(temen_kernel::BudgetId::ROOT),
                    },
                    temen_runtime::InitialGrant {
                        name: "jit".into(),
                        kind: temen_runtime::GrantKind::Jit(temen_runtime::JitGrantConfig::new(8)),
                    },
                    temen_runtime::InitialGrant {
                        name: "lib_imp".into(),
                        kind: temen_runtime::GrantKind::CompiledLibrary(lib_imp),
                    },
                    temen_runtime::InitialGrant {
                        name: "lib_pure".into(),
                        kind: temen_runtime::GrantKind::CompiledLibrary(lib_pure),
                    },
                ],
                ..RunConfig::default()
            },
        );
        assert_eq!(
            out.exit,
            ContextExit::Returned(vec![350]),
            "{label}: two §14 children linking shared CompiledLibrary handles must each return 175"
        );
        assert_eq!(
            cache.compiled(),
            0,
            "{label}: linking granted CompiledLibrary in children must not compile any new module"
        );
        assert_eq!(
            cache.compiled_libraries(),
            0,
            "{label}: linking granted CompiledLibrary in children must not recompile any library"
        );
    }
}

/// `#3331`: Stage 4 compile-once PIC `LinkedProgram` spawns isolated §14 child domains via
/// `GrantKind::LinkedProgram` / `CodeCap::LinkedProgram` across Bytecode (Coop + Parallel) and
/// Cranelift JIT (Parallel), sharing `CompiledLibrary` machine code with zero per-child
/// recompilation, isolated writable data segments, non-zero entry functions, `Code.window()`,
/// `Code.unbound()`, and retained powerbox manifest imports.
#[test]
fn stage4_pic_linked_program_spawns_isolated_children_across_drivers() {
    // Shared PIC library: writable i64 counter at `data.self + 0` initialized to 10;
    // `bump(x)` increments the counter and returns `counter + x`.
    let lib_src = r#"
memory 20
data 65536 "\x0a\x00\x00\x00\x00\x00\x00\x00"
export 0 func "bump" 0
func (i64) -> (i64) {
block 0 (vx: i64) {
  vbase = data.self 65536
  vcur = i64.load vbase offset=0
  vone = i64.const 1
  vnext = i64.add vcur vone
  i64.store vbase vnext offset=0
  vout = i64.add vnext vx
  return vout
}
}
"#;
    // Child A: func 0 is an unused helper; exported `entry` is func 1 (non-zero entry index!).
    // Calls `bump(5)` twice -> (11+5) + (12+5) = 33. Each spawned instance gets its own fresh data!
    let child_a_src = r#"
memory 20
type 0 func (i64) -> (i64)
import 0 func "bump" 0
export 0 func "entry" 1
func () -> (i64) {
block 0 () {
  v999 = i64.const 999
  return v999
}
}
func () -> (i64) {
block 0 () {
  vdummy = i32.const 0
  v5 = i64.const 5
  vr1 = call.sym 0 vdummy (v5)
  vr2 = call.sym 0 vdummy (v5)
  vsum = i64.add vr1 vr2
  return vsum
}
}
"#;
    // Child B: retains a required powerbox manifest import (`"out_pipe"`, Stream op 1 = write)
    // alongside the PIC library call `bump(100)` -> writes 111 to `"out_pipe"` and returns 111.
    let child_b_src = r#"
memory 20
type 0 func (i64) -> (i64)
type 1 func (i64, i64) -> (i64)
type 2 interface { read: 1, write: 1 }
import 0 func "bump" 0
import 1 interface "out_pipe" 2
export 0 func "main" 0
func () -> (i64) {
block 0 () {
  vdummy = i32.const 0
  v100 = i64.const 100
  vval = call.sym 0 vdummy (v100)
  vbuf = i64.const 262144
  i64.store vbuf vval offset=0
  v8 = i64.const 8
  vw = call.import 1.write (vbuf, v8)
  return vval
}
}
"#;

    // Parent:
    // 1. Queries `Code.window()` on `child_a` (expects 20).
    // 2. Queries `Code.unbound()` on `child_b` with 0 grants (expects 8 == "out_pipe".len()).
    // 3. Queries `Code.unbound()` on `child_b` with "out_pipe" granted (expects 0).
    // 4. Spawns `child_a` twice (each returns 33 -> isolated data.self!).
    // 5. Spawns `child_b` with "out_pipe" write end granted (returns 111 and writes 111).
    // 6. Joins all three, reads pipe (111), and returns 20 + 8 + 0 + 33 + 33 + 111 + 111 = 316.
    let parent_src = r#"
memory 18
data 32768 "inst"
data 32784 "budget"
data 32800 "child_a"
data 32816 "child_b"
data 32832 "out_pipe"
func () -> (i64) {
block 0 () {
  vh0 = i32.const 0
  vpi = i64.const 32768
  vli = i64.const 4
  vinst = call.cap 4294967295 2 (i64, i64) -> (i32) vh0 (vpi, vli)
  vpb = i64.const 32784
  vlb = i64.const 6
  vbud = call.cap 4294967295 2 (i64, i64) -> (i32) vh0 (vpb, vlb)
  vpa = i64.const 32800
  vla = i64.const 7
  vca = call.cap 4294967295 2 (i64, i64) -> (i32) vh0 (vpa, vla)
  vpcb = i64.const 32816
  vlcb = i64.const 7
  vcb = call.cap 4294967295 2 (i64, i64) -> (i32) vh0 (vpcb, vlcb)

  ; 1. Code.window() on child_a -> 20
  vwin = call.cap 8 0 () -> (i64) vca ()

  ; Pipe for child_b's retained manifest import "out_pipe"
  vp_fds = i64.const 35000
  vp_rc = call.cap 4294967295 14 (i64) -> (i32) vh0 (vp_fds)
  vr_end = i32.load vp_fds offset=0
  vw_end = i32.load vp_fds offset=4

  ; Grant record at 36000: "out_pipe" -> vw_end
  vg = i64.const 36000
  vz32 = i32.const 0
  vn0 = i32.const 32832
  vl0 = i32.const 8
  i32.store vg vn0 offset=0
  i32.store vg vl0 offset=4
  i32.store vg vw_end offset=8
  i32.store vg vz32 offset=12

  ; 2. Code.unbound() on child_b with 0 grants -> 8 ("out_pipe")
  vz64 = i64.const 0
  vubuf = i64.const 35500
  vucap = i64.const 32
  vunb0 = call.cap 8 1 (i64, i64, i64, i64) -> (i64) vcb (vg, vz64, vubuf, vucap)

  ; 3. Code.unbound() on child_b with 1 grant ("out_pipe") -> 0
  vone64 = i64.const 1
  vunb1 = call.cap 8 1 (i64, i64, i64, i64) -> (i64) vcb (vg, vone64, vubuf, vucap)

  ; 4. Spawn child_a twice (0 grants)
  vr = i64.const 36864
  vm1 = i32.const -1
  vg32 = i32.const 36000
  i32.store vr vz32 offset=0
  i32.store vr vm1 offset=4
  i32.store vr vca offset=8
  i32.store vr vbud offset=12
  i32.store vr vg32 offset=16
  i32.store vr vz32 offset=20
  i32.store vr vz32 offset=24
  i32.store vr vz32 offset=28
  i32.store vr vm1 offset=48
  vh_a1 = call.cap 6 0 (i64) -> (i32) vinst (vr)
  vh_a2 = call.cap 6 0 (i64) -> (i32) vinst (vr)

  ; 5. Spawn child_b with 1 grant ("out_pipe")
  vgn1 = i32.const 1
  i32.store vr vcb offset=8
  i32.store vr vgn1 offset=24
  vh_b = call.cap 6 0 (i64) -> (i32) vinst (vr)

  ; 6. Join all 3 children and read pipe
  vs_a1, vv_a1 = call.cap 6 1 (i32) -> (i64, i64) vinst (vh_a1)
  vs_a2, vv_a2 = call.cap 6 1 (i32) -> (i64, i64) vinst (vh_a2)
  vs_b, vv_b = call.cap 6 1 (i32) -> (i64, i64) vinst (vh_b)

  vrbuf = i64.const 35600
  v8 = i64.const 8
  vrn = call.cap 0 0 (i64, i64) -> (i64) vr_end (vrbuf, v8)
  vpipe_val = i64.load vrbuf offset=0

  vt0 = i64.add vwin vunb0
  vt1 = i64.add vt0 vunb1
  vt2 = i64.add vt1 vv_a1
  vt3 = i64.add vt2 vv_a2
  vt4 = i64.add vt3 vv_b
  vt5 = i64.add vt4 vpipe_val
  return vt5
}
}
"#;

    let lib_unit = unit(lib_src);
    let child_a_unit = unit(child_a_src);
    let child_b_unit = unit(child_b_src);
    let parent_mod = parse_module(parent_src).expect("parse parent");

    // Compile each library ONCE per engine.
    let bc_lib = compile_library_bytecode(&lib_unit).expect("compile bc lib");
    let bc_a = compile_library_bytecode(&child_a_unit).expect("compile bc child_a");
    let bc_b = compile_library_bytecode(&child_b_unit).expect("compile bc child_b");
    let bc_prog_a =
        Arc::new(link_libraries(&[bc_a, bc_lib.clone()], Some("entry")).expect("link bc prog_a"));
    let bc_prog_b =
        Arc::new(link_libraries(&[bc_b, bc_lib], Some("main")).expect("link bc prog_b"));

    struct DriverCase {
        label: &'static str,
        parent_eng: temen_runtime::Engine,
        mode: RunMode,
        prog_a: Arc<temen_runtime::LinkedProgram>,
        prog_b: Arc<temen_runtime::LinkedProgram>,
    }

    let mut cases = vec![
        DriverCase {
            label: "bytecode-coop",
            parent_eng: temen_runtime::compile_bytecode(&parent_mod).expect("compile bc parent"),
            mode: RunMode::Cooperative,
            prog_a: Arc::clone(&bc_prog_a),
            prog_b: Arc::clone(&bc_prog_b),
        },
        DriverCase {
            label: "bytecode-parallel",
            parent_eng: temen_runtime::compile_bytecode(&parent_mod).expect("compile bc parent"),
            mode: RunMode::Parallel,
            prog_a: bc_prog_a,
            prog_b: bc_prog_b,
        },
    ];

    #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
    {
        let jit_lib = compile_library_cranelift(&lib_unit).expect("compile jit lib");
        let jit_a = compile_library_cranelift(&child_a_unit).expect("compile jit child_a");
        let jit_b = compile_library_cranelift(&child_b_unit).expect("compile jit child_b");
        let jit_prog_a = Arc::new(
            link_libraries(&[jit_a, jit_lib.clone()], Some("entry")).expect("link jit prog_a"),
        );
        let jit_prog_b =
            Arc::new(link_libraries(&[jit_b, jit_lib], Some("main")).expect("link jit prog_b"));
        cases.push(DriverCase {
            label: "cranelift-parallel",
            parent_eng: temen_runtime::compile_cranelift(&parent_mod).expect("compile jit parent"),
            mode: RunMode::Parallel,
            prog_a: jit_prog_a,
            prog_b: jit_prog_b,
        });
    }

    for DriverCase {
        label,
        parent_eng,
        mode,
        prog_a,
        prog_b,
    } in cases
    {
        let cache = Arc::new(temen_runtime::CodeCache::new());
        let out = temen_runtime::run(
            parent_eng,
            0,
            &[],
            RunConfig {
                mode,
                code_cache: Some(Arc::clone(&cache)),
                initial_grants: vec![
                    temen_runtime::InitialGrant {
                        name: "inst".into(),
                        kind: temen_runtime::GrantKind::Instantiator,
                    },
                    temen_runtime::InitialGrant {
                        name: "budget".into(),
                        kind: temen_runtime::GrantKind::Budget(temen_kernel::BudgetId::ROOT),
                    },
                    temen_runtime::InitialGrant {
                        name: "child_a".into(),
                        kind: temen_runtime::GrantKind::LinkedProgram(prog_a),
                    },
                    temen_runtime::InitialGrant {
                        name: "child_b".into(),
                        kind: temen_runtime::GrantKind::LinkedProgram(prog_b),
                    },
                ],
                ..RunConfig::default()
            },
        );
        assert_eq!(
            out.exit,
            ContextExit::Returned(vec![316]),
            "{label}: expected 20 + 8 + 0 + 33 + 33 + 111 + 111 = 316"
        );
        assert_eq!(
            cache.compiled(),
            0,
            "{label}: spawning LinkedProgram children must not compile any new module"
        );
        assert_eq!(
            cache.compiled_libraries(),
            0,
            "{label}: spawning LinkedProgram children must not recompile any library"
        );
    }
}

/// `#3331`: spawning a `LinkedProgram` compiled for the wrong backend refuses cleanly with
/// `SpawnRefusal::Module` rather than trapping or executing mismatched code.
#[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
#[test]
fn stage4_pic_linked_program_refuses_backend_mismatch() {
    let child_src = r#"
memory 20
export 0 func "main" 0
func () -> (i64) {
block 0 () {
  v1 = i64.const 1
  return v1
}
}
"#;
    let parent_src = r#"
memory 18
data 32768 "inst"
data 32784 "budget"
data 32800 "child"
func () -> (i64) {
block 0 () {
  vh0 = i32.const 0
  vpi = i64.const 32768
  vli = i64.const 4
  vinst = call.cap 4294967295 2 (i64, i64) -> (i32) vh0 (vpi, vli)
  vpb = i64.const 32784
  vlb = i64.const 6
  vbud = call.cap 4294967295 2 (i64, i64) -> (i32) vh0 (vpb, vlb)
  vpc = i64.const 32800
  vlc = i64.const 5
  vchild = call.cap 4294967295 2 (i64, i64) -> (i32) vh0 (vpc, vlc)

  vr = i64.const 36864
  vz32 = i32.const 0
  vm1 = i32.const -1
  i32.store vr vz32 offset=0
  i32.store vr vm1 offset=4
  i32.store vr vchild offset=8
  i32.store vr vbud offset=12
  i32.store vr vz32 offset=16
  i32.store vr vz32 offset=20
  i32.store vr vz32 offset=24
  i32.store vr vz32 offset=28
  i32.store vr vm1 offset=48
  vrc = call.cap 6 0 (i64) -> (i32) vinst (vr)
  vout = i64.extend_i32_s vrc
  return vout
}
}
"#;
    let u = unit(child_src);
    let bc_prog =
        Arc::new(link_libraries(&[compile_library_bytecode(&u).unwrap()], Some("main")).unwrap());
    let jit_parent = temen_runtime::compile_cranelift(&parse_module(parent_src).unwrap()).unwrap();
    let out = temen_runtime::run(
        jit_parent,
        0,
        &[],
        RunConfig {
            mode: RunMode::Parallel,
            initial_grants: vec![
                temen_runtime::InitialGrant {
                    name: "inst".into(),
                    kind: temen_runtime::GrantKind::Instantiator,
                },
                temen_runtime::InitialGrant {
                    name: "budget".into(),
                    kind: temen_runtime::GrantKind::Budget(temen_kernel::BudgetId::ROOT),
                },
                temen_runtime::InitialGrant {
                    name: "child".into(),
                    kind: temen_runtime::GrantKind::LinkedProgram(bc_prog),
                },
            ],
            ..RunConfig::default()
        },
    );
    assert_eq!(
        out.exit,
        ContextExit::Returned(vec![temen_ir::SpawnRefusal::Module.errno()]),
        "backend mismatch must refuse with SpawnRefusal::Module"
    );
}

#[test]
fn pic_compiled_library_and_linked_program_durability_3345() {
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::Mutex;
    use temen_kernel::{CapOutcome, ContextId, DomainControl, DomainId, GuestMem};
    use temen_runtime::{
        compile_bytecode, module_digest, thaw, CapHandler, DurableHandleKind, GrantKind,
        InitialGrant, JitDurableMode, JitGrantConfig, RuntimeSnapshotError,
    };
    use temen_snapshot::runtime::decode_runtime_artifact;

    // A PIC library whose entry function reads its own relocated data (`data.self`), calls a
    // host cap (where freeze triggers MID-LIBRARY-CALL!), and returns `arg + own_data + cap_res`.
    let lib_src = r#"
memory 16
data 0 "\x2a\x00\x00\x00\x00\x00\x00\x00"
export 0 func "run_pic" 0
func (i64) -> (i64) {
block 0 (x: i64) {
  p = data.self 0
  own = i64.load p
  vh = i32.const 99
  vc = call.cap 100 0 (i64) -> (i64) vh (x)
  s1 = i64.add x own
  s2 = i64.add s1 vc
  return s2
}
}
"#;
    let alt_lib_src = r#"
memory 16
export 0 func "run_pic" 0
func (i64) -> (i64) {
block 0 (x: i64) {
  return x
}
}
"#;
    let prog_src = r#"
memory 16
export 0 func "main" 0
func () -> (i64) {
block 0 () {
  v = i64.const 7
  return v
}
}
func () -> (i64) {
block 0 () {
  v = i64.const 8
  return v
}
}
"#;
    let alt_prog_src = r#"
memory 16
export 0 func "main" 0
func () -> (i64) {
block 0 () {
  v = i64.const 9
  return v
}
}
"#;

    let sym1 = temen_encode::encode_symbol_table(&temen_ir::SymbolTable {
        place: Some(20480),
        ..Default::default()
    });
    let sym2 = temen_encode::encode_symbol_table(&temen_ir::SymbolTable {
        place: Some(20544),
        ..Default::default()
    });

    // Host module resolves `jit`, `mylib` (`CompiledLibrary`), and `myprog` (`LinkedProgram`),
    // links `mylib` via `Jit.link_library`, invokes it (freezing MID-PIC-LIBRARY-CALL!), then
    // AFTER THAW links `mylib` a second time using the persisted `CompiledLibrary` handle and
    // queries `Code.min_window_bytes` on the persisted `LinkedProgram` handle!
    let host_src = format!(
        r#"
memory 16
data 32768 "jit"
data 32784 "mylib"
data 32800 "myprog"
func () -> (i64) {{
block 0 () {{
  vh0 = i32.const 0
  pj = i64.const 32768
  lj = i64.const 3
  vjit = call.cap 4294967295 2 (i64, i64) -> (i32) vh0 (pj, lj)
  pl = i64.const 32784
  ll = i64.const 5
  vlib = call.cap 4294967295 2 (i64, i64) -> (i32) vh0 (pl, ll)
  pp = i64.const 32800
  lp = i64.const 6
  vprog = call.cap 4294967295 2 (i64, i64) -> (i32) vh0 (pp, lp)

  ; Link PIC library via `Jit.link_library` (type_id=9, op=7) with own-data placement at 4096.
  sp1 = i64.const 36864
  sl1 = i64.const {sym1_len}
  vlib64 = i64.extend_i32_s vlib
  vu1 = call.cap 9 7 (i64, i64, i64) -> (i64) vjit (vlib64, sp1, sl1)

  ; Invoke linked PIC library: triggers freeze MID-CALL on first invocation!
  arg1 = i64.const 10
  r1 = call.cap 9 1 (i64, i64) -> (i64) vjit (vu1, arg1)

  ; AFTER THAW: re-use persisted `vlib` handle to link a second instance (placed at 4160) and
  ; invoke it, and query `Code.min_window_bytes` (type_id=8, op=0) on persisted `vprog` (65536).
  sp2 = i64.const 36928
  sl2 = i64.const {sym2_len}
  vu2 = call.cap 9 7 (i64, i64, i64) -> (i64) vjit (vlib64, sp2, sl2)
  arg2 = i64.const 20
  r2 = call.cap 9 1 (i64, i64) -> (i64) vjit (vu2, arg2)
  nf = call.cap 8 0 () -> (i64) vprog ()

  s1 = i64.add r1 r2
  s2 = i64.add s1 nf
  return s2
}}
}}
"#,
        sym1_len = sym1.len(),
        sym2_len = sym2.len(),
    );

    let lib_u = unit(lib_src);
    let alt_lib_u = unit(alt_lib_src);
    let prog_u = unit(prog_src);
    let alt_prog_u = unit(alt_prog_src);
    let mut host_m = parse_module(&host_src).expect("parse host_src");
    host_m.data.push(temen_ir::Data {
        offset: 36864,
        bytes: sym1,
        readonly: false,
    });
    host_m.data.push(temen_ir::Data {
        offset: 36928,
        bytes: sym2,
        readonly: false,
    });
    temen_verify::verify_module(&host_m).expect("verify host_m");
    let host_digest = module_digest(&host_m);

    let lib_bc = compile_library_bytecode(&lib_u).expect("lib_bc");
    let alt_lib_bc = compile_library_bytecode(&alt_lib_u).expect("alt_lib_bc");
    let prog_bc = Arc::new(
        link_libraries(&[compile_library_bytecode(&prog_u).unwrap()], Some("main")).unwrap(),
    );
    let alt_prog_bc = Arc::new(
        link_libraries(
            &[compile_library_bytecode(&alt_prog_u).unwrap()],
            Some("main"),
        )
        .unwrap(),
    );
    let host_bc = compile_bytecode(&host_m).expect("host_bc");

    #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
    let (lib_clif, prog_clif, host_clif) = {
        let l = compile_library_cranelift(&lib_u).expect("lib_clif");
        let p = Arc::new(
            link_libraries(&[compile_library_cranelift(&prog_u).unwrap()], Some("main")).unwrap(),
        );
        let h = temen_runtime::compile_cranelift(&host_m).expect("host_clif");
        assert_eq!(
            lib_bc.digest(),
            l.digest(),
            "CompiledLibrary digest must be engine-independent"
        );
        assert_eq!(
            prog_bc.digest(),
            p.digest(),
            "LinkedProgram digest must be engine-independent"
        );
        (l, p, h)
    };

    struct FreezeOnceCap {
        ctl: Mutex<Option<DomainControl>>,
        armed: AtomicBool,
    }
    impl FreezeOnceCap {
        fn new(armed: bool) -> Arc<Self> {
            Arc::new(Self {
                ctl: Mutex::new(None),
                armed: AtomicBool::new(armed),
            })
        }
    }
    impl CapHandler for FreezeOnceCap {
        fn bind_control(&self, _domain: DomainId, ctl: DomainControl) {
            *self.ctl.lock().unwrap() = Some(ctl);
        }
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
            if self.armed.swap(false, Ordering::AcqRel) {
                if let Some(ref ctl) = *self.ctl.lock().unwrap() {
                    ctl.trigger_freeze();
                }
            }
            CapOutcome::Ready(vec![args.first().copied().unwrap_or(0) + 100])
        }
    }

    let make_cfg = |lib: Option<temen_runtime::CompiledLibrary>,
                    prog: Option<Arc<temen_runtime::LinkedProgram>>,
                    armed: bool,
                    mode: RunMode| {
        let mut grants = vec![
            InitialGrant {
                name: "jit".into(),
                kind: GrantKind::Jit(
                    JitGrantConfig::new(8).with_durable_mode(JitDurableMode::Strict),
                ),
            },
            InitialGrant {
                name: "freeze".into(),
                kind: GrantKind::FreezeAuthority,
            },
        ];
        if let Some(l) = lib {
            grants.push(InitialGrant {
                name: "mylib".into(),
                kind: GrantKind::CompiledLibrary(l),
            });
        }
        if let Some(p) = prog {
            grants.push(InitialGrant {
                name: "myprog".into(),
                kind: GrantKind::LinkedProgram(p),
            });
        }
        RunConfig {
            mode,
            module_digest: Some(host_digest),
            caps: FreezeOnceCap::new(armed),
            initial_grants: grants,
            ..RunConfig::default()
        }
    };

    // Expected: r1 = 10 + 42 + 110 = 162, r2 = 20 + 42 + 120 = 182, nf = 2 => 346.
    let oracle = temen_runtime::run(
        host_bc.clone(),
        0,
        &[],
        make_cfg(
            Some(lib_bc.clone()),
            Some(Arc::clone(&prog_bc)),
            false,
            RunMode::Cooperative,
        ),
    );
    assert_eq!(oracle.exit, ContextExit::Returned(vec![360]));

    // 1. Freeze MID-PIC-LIBRARY-CALL on Bytecode.
    let frozen_bc = temen_runtime::run(
        host_bc.clone(),
        0,
        &[],
        make_cfg(
            Some(lib_bc.clone()),
            Some(Arc::clone(&prog_bc)),
            true,
            RunMode::Cooperative,
        ),
    );
    let snap_bc = frozen_bc
        .snapshot
        .expect("Bytecode freeze with CompiledLibrary + LinkedProgram handles");
    let art_bc = decode_runtime_artifact(&snap_bc).expect("decode snap_bc");
    assert!(art_bc.has_frames());
    assert!(art_bc.handles.iter().any(|h| matches!(
        h.kind,
        DurableHandleKind::CompiledLibrary { digest } if digest == lib_bc.digest()
    )));
    assert!(art_bc.handles.iter().any(|h| matches!(
        h.kind,
        DurableHandleKind::LinkedProgram { digest } if digest == prog_bc.digest()
    )));

    // 2. Fail-closed on thaw: missing or digest-mismatched CompiledLibrary / LinkedProgram MUST fail!
    assert!(matches!(
        thaw(
            host_bc.clone(),
            host_digest,
            0,
            &snap_bc,
            make_cfg(
                None,
                Some(Arc::clone(&prog_bc)),
                false,
                RunMode::Cooperative
            ),
        ),
        Err(RuntimeSnapshotError::DigestMismatch)
    ));
    assert!(matches!(
        thaw(
            host_bc.clone(),
            host_digest,
            0,
            &snap_bc,
            make_cfg(
                Some(alt_lib_bc.clone()),
                Some(Arc::clone(&prog_bc)),
                false,
                RunMode::Cooperative,
            ),
        ),
        Err(RuntimeSnapshotError::DigestMismatch)
    ));
    assert!(matches!(
        thaw(
            host_bc.clone(),
            host_digest,
            0,
            &snap_bc,
            make_cfg(Some(lib_bc.clone()), None, false, RunMode::Cooperative),
        ),
        Err(RuntimeSnapshotError::DigestMismatch)
    ));
    assert!(matches!(
        thaw(
            host_bc.clone(),
            host_digest,
            0,
            &snap_bc,
            make_cfg(
                Some(lib_bc.clone()),
                Some(Arc::clone(&alt_prog_bc)),
                false,
                RunMode::Cooperative,
            ),
        ),
        Err(RuntimeSnapshotError::DigestMismatch)
    ));

    // 3. Thaw Bytecode snapshot onto Bytecode -> exact 346!
    let bc_to_bc = thaw(
        host_bc.clone(),
        host_digest,
        0,
        &snap_bc,
        make_cfg(
            Some(lib_bc.clone()),
            Some(Arc::clone(&prog_bc)),
            false,
            RunMode::Cooperative,
        ),
    )
    .expect("Bytecode -> Bytecode PIC thaw");
    assert_eq!(bc_to_bc.exit, ContextExit::Returned(vec![360]));

    #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
    {
        // 4. Cross-engine thaw: Bytecode snapshot -> Cranelift!
        let bc_to_clif = thaw(
            host_clif.clone(),
            host_digest,
            0,
            &snap_bc,
            make_cfg(
                Some(lib_clif.clone()),
                Some(Arc::clone(&prog_clif)),
                false,
                RunMode::Parallel,
            ),
        )
        .expect("Bytecode -> Cranelift PIC thaw");
        assert_eq!(bc_to_clif.exit, ContextExit::Returned(vec![360]));

        // 5. Freeze MID-PIC-LIBRARY-CALL on native Cranelift (reads dynamic `unit_id` from GOT)!
        let frozen_clif = temen_runtime::run(
            host_clif.clone(),
            0,
            &[],
            make_cfg(
                Some(lib_clif.clone()),
                Some(Arc::clone(&prog_clif)),
                true,
                RunMode::Parallel,
            ),
        );
        let snap_clif = frozen_clif.snapshot.unwrap_or_else(|| {
            panic!(
                "Cranelift mid-PIC-library freeze snapshot missing: exit={:?} bt={:?}",
                frozen_clif.exit, frozen_clif.trap_backtrace
            )
        });
        let art_clif = decode_runtime_artifact(&snap_clif).expect("decode snap_clif");
        assert!(art_clif.has_frames());
        assert!(
            art_clif.context_frames[0]
                .frames
                .iter()
                .any(|f| f.unit_id >= 1),
            "Cranelift mid-PIC freeze must capture dynamic PIC unit_id >= 1 in FrameSnap"
        );

        // 6. Thaw Cranelift PIC snapshot onto BOTH Cranelift AND Bytecode!
        let clif_to_clif = thaw(
            host_clif,
            host_digest,
            0,
            &snap_clif,
            make_cfg(
                Some(lib_clif),
                Some(Arc::clone(&prog_clif)),
                false,
                RunMode::Parallel,
            ),
        )
        .expect("Cranelift -> Cranelift PIC thaw");
        assert_eq!(clif_to_clif.exit, ContextExit::Returned(vec![360]));

        let clif_to_bc = thaw(
            host_bc,
            host_digest,
            0,
            &snap_clif,
            make_cfg(Some(lib_bc), Some(prog_bc), false, RunMode::Cooperative),
        )
        .expect("Cranelift -> Bytecode PIC thaw");
        assert_eq!(clif_to_bc.exit, ContextExit::Returned(vec![360]));
    }
}

/// `#3386`: spawning a Stage 4 PIC `GrantKind::LinkedProgram` child whose library contains
/// link-form ops (`data.top`, `data.self`) must use `LinkedProgram::digest()` rather than calling
/// `temen_encode::encode_module` on the retained unlinked PIC `source_module` (which panics).
#[test]
fn stage4_pic_linked_program_child_with_link_form_ops_3386() {
    let child_src = r#"
memory 20
data 65536 "abcd"
export 0 func "main" 0
func () -> (i64) {
block 0 () {
  vtop = data.top
  vself = data.self 65536
  v0 = i32.load8_u vself offset=0
  v0_64 = i64.extend_i32_u v0
  vok = i64.gt_u vtop vself
  vok64 = i64.extend_i32_u vok
  vsum = i64.add v0_64 vok64
  return vsum
}
}
"#;
    let parent_src = r#"
memory 18
data 32768 "inst"
data 32784 "budget"
data 32800 "child"
func () -> (i64, i64) {
block 0 () {
  vh0 = i32.const 0
  vpi = i64.const 32768
  vli = i64.const 4
  vinst = call.cap 4294967295 2 (i64, i64) -> (i32) vh0 (vpi, vli)
  vpb = i64.const 32784
  vlb = i64.const 6
  vbud = call.cap 4294967295 2 (i64, i64) -> (i32) vh0 (vpb, vlb)
  vpc = i64.const 32800
  vlc = i64.const 5
  vchild = call.cap 4294967295 2 (i64, i64) -> (i32) vh0 (vpc, vlc)

  vr = i64.const 36864
  vz32 = i32.const 0
  vm1 = i32.const -1
  i32.store vr vz32 offset=0
  i32.store vr vm1 offset=4
  i32.store vr vchild offset=8
  i32.store vr vbud offset=12
  i32.store vr vz32 offset=16
  i32.store vr vz32 offset=20
  i32.store vr vz32 offset=24
  i32.store vr vz32 offset=28
  i32.store vr vm1 offset=48
  vh = call.cap 6 0 (i64) -> (i32) vinst (vr)
  vs, vv = call.cap 6 1 (i32) -> (i64, i64) vinst (vh)
  return vs, vv
}
}
"#;
    let child_unit = unit(child_src);
    let parent_mod = temen_text::parse_module(parent_src).expect("parse parent");

    // Bytecode child + parent
    let bc_lib = compile_library_bytecode(&child_unit).expect("compile bc child");
    let bc_prog = Arc::new(link_libraries(&[bc_lib], Some("main")).expect("link bc child"));
    let bc_parent = temen_runtime::compile_bytecode(&parent_mod).expect("build bc parent");
    let out_bc = temen_runtime::run(
        bc_parent,
        0,
        &[],
        RunConfig {
            mode: RunMode::Cooperative,
            initial_grants: vec![
                temen_runtime::InitialGrant {
                    name: "inst".into(),
                    kind: temen_runtime::GrantKind::Instantiator,
                },
                temen_runtime::InitialGrant {
                    name: "budget".into(),
                    kind: temen_runtime::GrantKind::Budget(temen_kernel::BudgetId::ROOT),
                },
                temen_runtime::InitialGrant {
                    name: "child".into(),
                    kind: temen_runtime::GrantKind::LinkedProgram(bc_prog),
                },
            ],
            ..RunConfig::default()
        },
    );
    assert_eq!(out_bc.exit, ContextExit::Returned(vec![0, 98])); // 'a' (97) + 1

    // Cranelift child + parent (this panicked in `encode_module` on `data.top` before #3386)
    #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
    {
        let clif_lib = compile_library_cranelift(&child_unit).expect("compile clif child");
        let clif_prog =
            Arc::new(link_libraries(&[clif_lib], Some("main")).expect("link clif child"));
        let clif_parent = temen_runtime::compile_cranelift(&parent_mod).expect("build clif parent");
        let out_clif = temen_runtime::run(
            clif_parent,
            0,
            &[],
            RunConfig {
                mode: RunMode::Parallel,
                initial_grants: vec![
                    temen_runtime::InitialGrant {
                        name: "inst".into(),
                        kind: temen_runtime::GrantKind::Instantiator,
                    },
                    temen_runtime::InitialGrant {
                        name: "budget".into(),
                        kind: temen_runtime::GrantKind::Budget(temen_kernel::BudgetId::ROOT),
                    },
                    temen_runtime::InitialGrant {
                        name: "child".into(),
                        kind: temen_runtime::GrantKind::LinkedProgram(clif_prog),
                    },
                ],
                ..RunConfig::default()
            },
        );
        assert_eq!(out_clif.exit, ContextExit::Returned(vec![0, 98]));
    }
}

/// #3450: Stage 4 PIC `CompiledLibrary` Cranelift artifacts persist to `CodeDir` across fresh
/// `CodeCache` instances (replaying validated machine code without invoking Cranelift) and
/// fall back + heal fail-closed if an on-disk entry is corrupted.
#[cfg(all(unix, feature = "cranelift", not(target_family = "wasm")))]
#[test]
fn pic_library_code_dir_persists_replays_and_heals_poison() {
    let u_counter = unit(
        r#"
memory 18
data 65536 "\x0a\x00\x00\x00\x00\x00\x00\x00"
export 0 data "g_counter" 65536
export 0 func "bump" 0

func (i64) -> (i64) {
block 0 (v0: i64) {
  v1 = data.self 65536
  v2 = i64.load v1
  v3 = i64.add v2 v0
  i64.store v1 v3
  return v3
}
}
"#,
    );
    let u_app = unit(
        r#"
memory 18
data 65536 "\x03\x00\x00\x00\x00\x00\x00\x00"
type 0 func (i64) -> (i64)
import 0 func "bump" 0
export 0 func "main" 0

func (i64) -> (i64) {
block 0 (v0: i64) {
  v1 = i32.const 0
  v2 = call.sym 0 v1 (v0)
  v3 = data.self 65536
  v4 = i64.load v3
  v5 = i64.mul v0 v4
  v6 = call.sym 0 v1 (v5)
  v7 = data.sym "g_counter" 0
  v8 = i64.load v7
  v9 = i64.add v2 v6
  v10 = i64.add v9 v8
  return v10
}
}
"#,
    );

    let dir_path = std::env::temp_dir().join(format!(
        "temen-pic-codedir-3450-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let _ = std::fs::remove_dir_all(&dir_path);

    // 1. Cold compile populates CodeDir on disk (`disk_replays() == 0`).
    let cold_cache = CodeCache::with_disk_dir(
        temen_runtime::CodeDir::open(&dir_path).expect("open cold CodeDir"),
    );
    let c1 = cold_cache
        .get_or_compile_library_cranelift(&u_counter)
        .expect("cold counter");
    let a1 = cold_cache
        .get_or_compile_library_cranelift(&u_app)
        .expect("cold app");
    assert_eq!(cold_cache.disk_replays(), 0, "cold compile must not replay");
    let prog_cold = link_libraries(&[c1, a1], Some("main")).expect("link cold");
    let out_cold = run_linked(&prog_cold, &[5], RunConfig::default());
    // bump(5) = 15, bump(5*3=15) = 30, g_counter = 30 => 15 + 30 + 30 = 75
    assert_eq!(exit_values(&out_cold.exit), Some(&[75][..]));

    let cached_files: Vec<std::path::PathBuf> = std::fs::read_dir(&dir_path)
        .expect("read CodeDir")
        .filter_map(|e| e.ok().map(|e| e.path()))
        .collect();
    assert_eq!(
        cached_files.len(),
        2,
        "expected 2 persisted PIC CodeDir entries, found {}",
        cached_files.len()
    );

    // 2. Fresh CodeCache on the same directory replays BOTH PIC units from disk.
    let warm_cache = CodeCache::with_disk_dir(
        temen_runtime::CodeDir::open(&dir_path).expect("open warm CodeDir"),
    );
    let c2 = warm_cache
        .get_or_compile_library_cranelift(&u_counter)
        .expect("warm counter");
    let a2 = warm_cache
        .get_or_compile_library_cranelift(&u_app)
        .expect("warm app");
    assert_eq!(
        warm_cache.disk_replays(),
        2,
        "warm CodeCache must replay both PIC units from disk"
    );
    let prog_warm = link_libraries(&[c2, a2], Some("main")).expect("link warm");
    let out_warm = run_linked(&prog_warm, &[5], RunConfig::default());
    assert_eq!(out_warm.exit, out_cold.exit);
    assert_eq!(out_warm.fuel_used, out_cold.fuel_used);

    // 3. Corrupt one cached file on disk -> fail-closed fallback compiles fresh and heals cache.
    std::fs::write(&cached_files[0], b"corrupted-pic-cache").expect("poison cache file");
    let heal_cache = CodeCache::with_disk_dir(
        temen_runtime::CodeDir::open(&dir_path).expect("open heal CodeDir"),
    );
    let c3 = heal_cache
        .get_or_compile_library_cranelift(&u_counter)
        .expect("heal counter");
    let a3 = heal_cache
        .get_or_compile_library_cranelift(&u_app)
        .expect("heal app");
    assert_eq!(
        heal_cache.disk_replays(),
        1,
        "poisoned entry must miss & recompile while intact entry replays"
    );
    let prog_heal = link_libraries(&[c3, a3], Some("main")).expect("link heal");
    let out_heal = run_linked(&prog_heal, &[5], RunConfig::default());
    assert_eq!(out_heal.exit, out_cold.exit);

    // 4. Subsequent fresh CodeCache replays both again after healing.
    let healed_cache = CodeCache::with_disk_dir(
        temen_runtime::CodeDir::open(&dir_path).expect("open healed CodeDir"),
    );
    let _ = healed_cache
        .get_or_compile_library_cranelift(&u_counter)
        .expect("healed counter");
    let _ = healed_cache
        .get_or_compile_library_cranelift(&u_app)
        .expect("healed app");
    assert_eq!(healed_cache.disk_replays(), 2);

    // 5. Direct `compile_library_cranelift_cached` on real C-translated `libtemen_alloc`
    //    (which carries `call.sym` capability imports + `kpic_cap_*` thunks).
    let alloc = temen_runtime::alloc_library_unit();
    let code_dir = temen_runtime::CodeDir::open(&dir_path).expect("open alloc CodeDir");
    let alloc_cold = temen_runtime::compile_library_cranelift_cached(alloc, Some(&code_dir))
        .expect("cold alloc");
    let alloc_warm = temen_runtime::compile_library_cranelift_cached(alloc, Some(&code_dir))
        .expect("warm alloc");
    match (&alloc_cold, &alloc_warm) {
        (CompiledLibrary::Cranelift(m_cold), CompiledLibrary::Cranelift(m_warm)) => {
            assert!(
                !m_cold.replayed_from_disk,
                "first alloc compile must be cold"
            );
            assert!(
                m_warm.replayed_from_disk,
                "second alloc compile must replay from CodeDir"
            );
        }
        _ => panic!("expected Cranelift CompiledLibrary"),
    }

    let _ = std::fs::remove_dir_all(&dir_path);
}

#[cfg(all(feature = "cranelift", unix, not(target_family = "wasm")))]
#[test]
fn pic_lazy_code_dir_persists_sparse_replays_and_runs_multi_lib() {
    // `#3458`: Stage 4 PIC libraries compiled lazily (`CodeCache::with_disk_dir(...).with_lazy(true)`)
    // compile only called functions (across cross-lib `call.sym`, intra-lib direct calls, tail
    // calls, and `ref.func` + `call.dyn`), persist sparse `CodeDir` files on `flush_code_dir()`,
    // and replay on a warm process with ZERO Cranelift compiles while leaving uncalled functions
    // uncompiled and unvalidated!
    let mut lib_a_src = String::from(
        r#"
memory 18
data 65536 "\x0a\x00\x00\x00\x00\x00\x00\x00"
export 0 func "compute" 0
func (i64) -> (i64) {
block 0 (vx: i64) {
  vp = data.self 65536
  vb = i64.load vp
  vt = call 1 (vx)
  vr = i64.add vt vb
  return vr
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
    // Add 16 unused functions to lib_a to prove lazy PIC skips them.
    for i in 2..18 {
        lib_a_src.push_str(&format!(
            "func (i64) -> (i64) {{\nblock 0 (vx: i64) {{\n  vk = i64.const {}\n  vr = i64.add vx vk\n  return vr\n}}\n}}\n",
            i * 7
        ));
    }

    let mut lib_b_src = String::from(
        r#"
memory 18
type 0 func (i64) -> (i64)
import 0 func "compute" 0
export 0 func "main" 0
func (i64) -> (i64) {
block 0 (vx: i64) {
  ; Cross-lib call.sym + intra-lib direct call + intra-lib ref.func/call.dyn
  vi0 = i32.const 0
  va = call.sym 0 vi0 (vx)
  vb = call 1 (va)
  vfn = ref.func 2
  vc = call.dyn (i64) -> (i64) vfn (vb)
  return vc
}
}
func (i64) -> (i64) {
block 0 (vx: i64) {
  return_call 3 (vx)
}
}
func (i64) -> (i64) {
block 0 (vx: i64) {
  v1 = i64.const 1
  vr = i64.add vx v1
  return vr
}
}
func (i64) -> (i64) {
block 0 (vx: i64) {
  v3 = i64.const 3
  vr = i64.add vx v3
  return vr
}
}
"#,
    );
    for i in 4..20 {
        lib_b_src.push_str(&format!(
            "func (i64) -> (i64) {{\nblock 0 (vx: i64) {{\n  vk = i64.const {}\n  vr = i64.add vx vk\n  return vr\n}}\n}}\n",
            i * 11
        ));
    }

    let u_a = unit(&lib_a_src);
    let u_b = unit(&lib_b_src);
    // Expected: compute(14) = 14*2 + 10 = 38; func1->tail func3: 38 + 3 = 41; call.dyn func2: 41 + 1 = 42.

    let dir_path = std::env::temp_dir().join(format!(
        "temen-rt-pic-lazy-codedir-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let _ = std::fs::remove_dir_all(&dir_path);

    // 1. Cold lazy PIC run via CodeCache::with_disk_dir(...).with_lazy(true).
    let cold_cache = CodeCache::with_disk_dir(
        temen_runtime::CodeDir::open(&dir_path).expect("open cold CodeDir"),
    )
    .with_lazy(true);
    let a1 = cold_cache
        .get_or_compile_library_cranelift(&u_a)
        .expect("cold lazy a");
    let b1 = cold_cache
        .get_or_compile_library_cranelift(&u_b)
        .expect("cold lazy b");
    assert!(a1.is_lazy() && b1.is_lazy());
    assert_eq!(a1.lazy_compiled_count(), 0);
    assert_eq!(b1.lazy_compiled_count(), 0);
    assert_eq!(cold_cache.disk_replays(), 0);

    let prog1 = link_libraries(&[a1.clone(), b1.clone()], Some("main")).expect("link cold");
    let out1 = run_linked(&prog1, &[14], RunConfig::default());
    assert_eq!(out1.exit, ContextExit::Returned(vec![42]));
    // Only the called functions compiled: lib_a = {0, 1} (2/18), lib_b = {0, 1, 2, 3} (4/20).
    assert_eq!(a1.lazy_compiled_count(), 2);
    assert_eq!(b1.lazy_compiled_count(), 4);
    assert_eq!(a1.lazy_disk_replays(), 0);
    assert_eq!(b1.lazy_disk_replays(), 0);
    cold_cache.flush_code_dir();

    // 2. Warm lazy PIC run on a brand-new CodeCache: ZERO Cranelift compiles!
    let warm_cache = CodeCache::with_disk_dir(
        temen_runtime::CodeDir::open(&dir_path).expect("open warm CodeDir"),
    )
    .with_lazy(true);
    let a2 = warm_cache
        .get_or_compile_library_cranelift(&u_a)
        .expect("warm lazy a");
    let b2 = warm_cache
        .get_or_compile_library_cranelift(&u_b)
        .expect("warm lazy b");
    assert!(a2.is_lazy() && b2.is_lazy());
    assert_eq!(warm_cache.disk_replays(), 2);
    // Warm load batch-replays the 2 + 4 populated hot funcs in parallel with 0 compiles, while
    // leaving dead funcs uncompiled.
    assert_eq!(a2.lazy_compiled_count(), 0);
    assert_eq!(b2.lazy_compiled_count(), 0);
    assert_eq!(a2.lazy_disk_replays(), 2);
    assert_eq!(b2.lazy_disk_replays(), 4);

    let prog2 = link_libraries(&[a2.clone(), b2.clone()], Some("main")).expect("link warm");
    let out2 = run_linked(&prog2, &[14], RunConfig::default());
    assert_eq!(out2.exit, ContextExit::Returned(vec![42]));
    assert_eq!(out2.fuel_used, out1.fuel_used);
    assert_eq!(
        a2.lazy_compiled_count(),
        0,
        "warm lazy lib_a must compile 0 funcs"
    );
    assert_eq!(
        b2.lazy_compiled_count(),
        0,
        "warm lazy lib_b must compile 0 funcs"
    );
    assert_eq!(
        a2.lazy_disk_replays(),
        2,
        "warm lazy lib_a replays only its 2 called funcs"
    );
    assert_eq!(
        b2.lazy_disk_replays(),
        4,
        "warm lazy lib_b replays only its 4 called funcs"
    );

    // 3. Second domain instantiated from the same warm LinkedProgram reuses already-replayed code
    //    with zero extra replays or compiles.
    let out3 = run_linked(&prog2, &[14], RunConfig::default());
    assert_eq!(out3.exit, ContextExit::Returned(vec![42]));
    assert_eq!(a2.lazy_compiled_count(), 0);
    assert_eq!(b2.lazy_compiled_count(), 0);
    assert_eq!(a2.lazy_disk_replays(), 2);
    assert_eq!(b2.lazy_disk_replays(), 4);

    // 4. Non-freezable (`with_freezable(false)`) uses distinct CodeDir keys, runs identically, and
    //    replays cleanly on a subsequent warm cache (#3467).
    let nf_cold = CodeCache::with_disk_dir(temen_jit::CodeDir::open(&dir_path).unwrap())
        .with_lazy(true)
        .with_freezable(false);
    let nf_a1 = nf_cold
        .get_or_compile_library_cranelift(&u_a)
        .expect("nf cold a");
    let nf_b1 = nf_cold
        .get_or_compile_library_cranelift(&u_b)
        .expect("nf cold b");
    assert_eq!(
        nf_cold.disk_replays(),
        0,
        "distinct key from freezable=true"
    );
    let nf_prog1 = link_libraries(&[nf_a1, nf_b1], Some("main")).expect("nf link cold");
    let nf_out1 = run_linked(&nf_prog1, &[14], RunConfig::default());
    assert_eq!(nf_out1.exit, ContextExit::Returned(vec![42]));
    nf_cold.flush_code_dir();

    let nf_warm = CodeCache::with_disk_dir(temen_jit::CodeDir::open(&dir_path).unwrap())
        .with_lazy(true)
        .with_freezable(false);
    let nf_a2 = nf_warm
        .get_or_compile_library_cranelift(&u_a)
        .expect("nf warm a");
    let nf_b2 = nf_warm
        .get_or_compile_library_cranelift(&u_b)
        .expect("nf warm b");
    assert_eq!(nf_warm.disk_replays(), 2);
    assert_eq!(nf_a2.lazy_disk_replays(), 2);
    assert_eq!(nf_b2.lazy_disk_replays(), 4);
    let nf_prog2 = link_libraries(&[nf_a2, nf_b2], Some("main")).expect("nf link warm");
    let nf_out2 = run_linked(&nf_prog2, &[14], RunConfig::default());
    assert_eq!(nf_out2.exit, ContextExit::Returned(vec![42]));

    let _ = std::fs::remove_dir_all(&dir_path);
}

/// #3470: Stage 4 PIC libraries compiled directly from v17 wire bytes
/// (`compile_library_from_wire_cranelift_with_opts` / `CodeCache::get_or_compile_library_wire_cranelift`)
/// skip full AST decoding and IR re-encoding, persist `pic_facts` in `CodeDir` v4 so warm runs
/// skip upfront body verification and `scan_pic_facts`, report exact `symbol_summary()`, and
/// reject malformed uncalled functions fail-closed on cold compile.
#[cfg(all(unix, feature = "cranelift", not(target_family = "wasm")))]
#[test]
fn pic_wire_compile_codedir_warm_replay_and_fail_closed() {
    let u_lib = unit(
        r#"
memory 18
data 65536 "\x05\x00\x00\x00\x00\x00\x00\x00"
export 0 data "g_base" 65536
export 0 func "add_base" 0
export 1 func "dead_helper" 1

func (i64) -> (i64) {
block 0 (v0: i64) {
  v1 = data.self 65536
  v2 = i64.load v1
  v3 = i64.add v0 v2
  return v3
}
}
func (i64) -> (i64) {
block 0 (v0: i64) {
  v1 = i64.const 999
  v2 = i64.add v0 v1
  return v2
}
}
"#,
    );
    let u_app = unit(
        r#"
memory 18
type 0 func (i64) -> (i64)
import 0 func "add_base" 0
export 0 func "main" 0
export 1 func "dead_app" 1

func (i64) -> (i64) {
block 0 (v0: i64) {
  v1 = i32.const 0
  v2 = call.sym 0 v1 (v0)
  v3 = data.sym "g_base" 0
  v4 = i64.load v3
  v5 = i64.add v2 v4
  return v5
}
}
func (i64) -> (i64) {
block 0 (v0: i64) {
  v1 = i64.const 777
  v2 = i64.add v0 v1
  return v2
}
}
"#,
    );

    let lib_wire: Arc<[u8]> = Arc::from(temen_encode::encode_unit(&u_lib.module));
    let app_wire: Arc<[u8]> = Arc::from(temen_encode::encode_unit(&u_app.module));
    assert!(temen_encode::is_object_wire(&lib_wire));
    assert!(temen_encode::is_object_wire(&app_wire));

    let dir_path = std::env::temp_dir().join(format!(
        "temen-pic-wire-3470-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let _ = std::fs::remove_dir_all(&dir_path);

    // 1. Cold wire-backed lazy compile populates CodeDir v4 with `pic_facts` + called funcs only.
    let cold_cache = CodeCache::with_disk_dir(temen_jit::CodeDir::open(&dir_path).unwrap())
        .with_lazy(true)
        .with_freezable(false);
    let l1 = cold_cache
        .get_or_compile_library_wire_cranelift(Arc::clone(&lib_wire))
        .expect("cold wire lib");
    let a1 = cold_cache
        .get_or_compile_library_wire_cranelift(Arc::clone(&app_wire))
        .expect("cold wire app");
    assert!(!l1.replayed_from_code_dir());
    assert!(!a1.replayed_from_code_dir());
    assert_eq!(l1.lazy_compiled_count(), 0);
    assert_eq!(a1.lazy_compiled_count(), 0);

    let (l1_exp, l1_need) = l1.symbol_summary();
    assert!(l1_exp.contains("add_base") && l1_exp.contains("g_base"));
    assert!(l1_need.is_empty());
    let (a1_exp, a1_need) = a1.symbol_summary();
    assert!(a1_exp.contains("main"));
    assert!(a1_need.contains("add_base") && a1_need.contains("g_base"));

    let prog1 = link_libraries(&[l1.clone(), a1.clone()], Some("main")).expect("link cold");
    let out1 = run_linked(&prog1, &[32], RunConfig::default());
    // add_base(32) = 37, + g_base(5) = 42.
    assert_eq!(out1.exit, ContextExit::Returned(vec![42]));
    assert_eq!(
        l1.lazy_compiled_count(),
        1,
        "dead_helper must stay uncompiled"
    );
    assert_eq!(a1.lazy_compiled_count(), 1, "dead_app must stay uncompiled");
    cold_cache.flush_code_dir();

    // 2. Fresh CodeCache on the same CodeDir replays BOTH units from disk with 0 Cranelift compiles
    //    and identical `symbol_summary()` (populated from cached `pic_facts`).
    let warm_cache = CodeCache::with_disk_dir(temen_jit::CodeDir::open(&dir_path).unwrap())
        .with_lazy(true)
        .with_freezable(false);
    let l2 = warm_cache
        .get_or_compile_library_wire_cranelift(Arc::clone(&lib_wire))
        .expect("warm wire lib");
    let a2 = warm_cache
        .get_or_compile_library_wire_cranelift(Arc::clone(&app_wire))
        .expect("warm wire app");
    assert!(l2.replayed_from_code_dir());
    assert!(a2.replayed_from_code_dir());
    assert_eq!(warm_cache.disk_replays(), 2);
    assert_eq!(l2.symbol_summary(), (l1_exp, l1_need));
    assert_eq!(a2.symbol_summary(), (a1_exp, a1_need));
    assert_eq!(l2.lazy_disk_replays(), 1);
    assert_eq!(a2.lazy_disk_replays(), 1);

    let prog2 = link_libraries(&[l2.clone(), a2.clone()], Some("main")).expect("link warm");
    let out2 = run_linked(&prog2, &[32], RunConfig::default());
    assert_eq!(out2.exit, ContextExit::Returned(vec![42]));
    assert_eq!(l2.lazy_compiled_count(), 0);
    assert_eq!(a2.lazy_compiled_count(), 0);

    // 3. Fail-closed: an uncalled function with an ill-typed body MUST fail cold wire verify.
    let mut bad_mod = u_lib.module.clone();
    bad_mod.funcs[1].blocks[0].term = temen_ir::Terminator::Return(temen_ir::ValSpan::EMPTY); // wrong arity
    let bad_wire: Arc<[u8]> = Arc::from(temen_encode::encode_unit(&bad_mod));
    assert!(
        warm_cache
            .get_or_compile_library_wire_cranelift(bad_wire)
            .is_err(),
        "ill-typed uncalled function must be rejected fail-closed on cold compile"
    );

    let _ = std::fs::remove_dir_all(&dir_path);
}

/// `#3471`: A §14 child vat spawned from a Stage 4 PIC `LinkedProgram` (`GrantKind::LinkedProgram`)
/// with a `Jit` grant must materialize its dispatch table with the grant's `table_log2` so
/// `Jit.compile_linked` (including `ref.func` slot reservation + `call.sym` into a linked PIC
/// library), `Jit.install`, and `call.dyn` succeed identically on Bytecode and Cranelift.
#[test]
fn stage4_pic_linked_program_child_runs_guest_jit_compile_linked() {
    let lib_src = r#"
memory 18
export 0 func "helper" 0
func (i64) -> (i64) {
block 0 (v0: i64) {
  v1 = i64.const 100
  v2 = i64.add v0 v1
  return v2
}
}
"#;
    // Dynamic unit submitted via `Jit.compile_linked` from inside the Stage 4 PIC child vat:
    // imports `"helper"` from the child's linked PIC library AND takes `ref.func 1` (requiring
    // free dispatch slots in the child's `KernelFnTable` / `BytecodeFnTable`).
    let dyn_unit = unit(
        r#"
memory 18
type 0 func (i64) -> (i64)
import 0 func "helper" 0
export 0 func "entry" 0
func (i64) -> (i64) {
block 0 (v0: i64) {
  vf = ref.func 1
  v1 = call.dyn (i64) -> (i64) vf (v0)
  vzero = i32.const 0
  v2 = call.sym 0 vzero (v1)
  return v2
}
}
func (i64) -> (i64) {
block 0 (v0: i64) {
  v1 = i64.const 2
  v2 = i64.mul v0 v1
  return v2
}
}
"#,
    );
    let dyn_bytes = temen_encode::encode_unit(&dyn_unit.module);

    // Child app linked against `lib_src`: resolves `helper` via `ref.sym`, builds a minimal
    // `SymbolTable` in linear memory binding `"helper" -> Slot(slot)`, invokes `Jit.compile_linked`,
    // `Jit.install`, and `call.dyn` on the installed slot.
    let sym_bytes = encode_dlopen_symtab(None, &[("helper", temen_ir::Resolved::Slot(1))], &[]);
    let mut data_hex = String::new();
    for b in &dyn_bytes {
        data_hex.push_str(&format!("\\x{b:02x}"));
    }
    let mut sym_hex = String::new();
    for b in &sym_bytes {
        sym_hex.push_str(&format!("\\x{b:02x}"));
    }
    let child_src = format!(
        r#"
memory 18
type 0 func (i64) -> (i64)
import 0 func "helper" 0
export 0 func "main" 0
data 65536 "{data_hex}"
data 73728 "{sym_hex}"
data 73760 "jit"
func () -> (i64) {{
block 0 () {{
  vh0 = i32.const 0
  vjp = data.self 73760
  vjl = i64.const 3
  vjit = call.cap 4294967295 2 (i64, i64) -> (i32) vh0 (vjp, vjl)
  vir = data.self 65536
  vir_len = i64.const {ir_len}
  vst = data.self 73728
  vsym_len = i64.const {sym_len}
  vcode = call.cap 9 5 (i64, i64, i64, i64) -> (i64) vjit (vir, vir_len, vst, vsym_len)
  vz64 = i64.const 0
  vneg = i64.lt_s vcode vz64
  br_if vneg 1 (vcode) 2 (vjit, vcode, vz64)
}}
block 1 (vc: i64) {{
  return vc
}}
block 2 (vj: i32, vc: i64, vz: i64) {{
  vinst_slot = call.cap 9 3 (i64) -> (i64) vj (vc)
  vneg2 = i64.lt_s vinst_slot vz
  br_if vneg2 3 (vinst_slot) 4 (vinst_slot)
}}
block 3 (vs: i64) {{
  return vs
}}
block 4 (vs: i64) {{
  vfn = i32.wrap_i64 vs
  varg = i64.const 21
  vres = call.dyn (i64) -> (i64) vfn (varg)
  return vres
}}
}}
"#,
        ir_len = dyn_bytes.len(),
        sym_len = sym_bytes.len(),
    );

    let parent_src = r#"
memory 18
data 32768 "inst"
data 32784 "budget"
data 32800 "child"
data 32816 "jit"
func () -> (i64) {
block 0 () {
  vh0 = i32.const 0
  vpi = i64.const 32768
  vli = i64.const 4
  vinst = call.cap 4294967295 2 (i64, i64) -> (i32) vh0 (vpi, vli)
  vpb = i64.const 32784
  vlb = i64.const 6
  vbud = call.cap 4294967295 2 (i64, i64) -> (i32) vh0 (vpb, vlb)
  vpc = i64.const 32800
  vlc = i64.const 5
  vcode = call.cap 4294967295 2 (i64, i64) -> (i32) vh0 (vpc, vlc)
  vpj = i64.const 32816
  vlj = i64.const 3
  vjit = call.cap 4294967295 2 (i64, i64) -> (i32) vh0 (vpj, vlj)

  ; Grant record at 36000: "jit" -> vjit
  vg = i64.const 36000
  vz32 = i32.const 0
  vn0 = i32.const 32816
  vl0 = i32.const 3
  i32.store vg vn0 offset=0
  i32.store vg vl0 offset=4
  i32.store vg vjit offset=8
  i32.store vg vz32 offset=12

  ; Spawn record at 36864: 1 grant ("jit")
  vr = i64.const 36864
  vm1 = i32.const -1
  vg32 = i32.const 36000
  vgn1 = i32.const 1
  i32.store vr vz32 offset=0
  i32.store vr vm1 offset=4
  i32.store vr vcode offset=8
  i32.store vr vbud offset=12
  i32.store vr vg32 offset=16
  i32.store vr vz32 offset=20
  i32.store vr vgn1 offset=24
  i32.store vr vz32 offset=28
  i32.store vr vm1 offset=48
  vh_c = call.cap 6 0 (i64) -> (i32) vinst (vr)
  vs, vv = call.cap 6 1 (i32) -> (i64, i64) vinst (vh_c)
  return vv
}
}
"#;

    let lib_unit = unit(lib_src);
    let child_unit = unit(&child_src);
    let parent_mod = parse_module(parent_src).expect("parse parent");

    let bc_lib = compile_library_bytecode(&lib_unit).expect("compile bc lib");
    let bc_child = compile_library_bytecode(&child_unit).expect("compile bc child");
    let bc_prog = Arc::new(link_libraries(&[bc_child, bc_lib], Some("main")).expect("link bc"));

    let mut cases: Vec<(
        &str,
        temen_runtime::Engine,
        RunMode,
        Arc<temen_runtime::LinkedProgram>,
    )> = vec![
        (
            "bytecode-coop",
            temen_runtime::compile_bytecode(&parent_mod).expect("bc parent"),
            RunMode::Cooperative,
            Arc::clone(&bc_prog),
        ),
        (
            "bytecode-parallel",
            temen_runtime::compile_bytecode(&parent_mod).expect("bc parent"),
            RunMode::Parallel,
            bc_prog,
        ),
    ];
    #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
    {
        let cr_lib = compile_library_cranelift(&lib_unit).expect("compile cr lib");
        let cr_child = compile_library_cranelift(&child_unit).expect("compile cr child");
        let cr_prog = Arc::new(link_libraries(&[cr_child, cr_lib], Some("main")).expect("link cr"));
        cases.push((
            "cranelift-parallel",
            temen_runtime::compile_cranelift(&parent_mod).expect("cr parent"),
            RunMode::Parallel,
            cr_prog,
        ));
    }

    for (label, parent_eng, mode, child_prog) in cases {
        let cfg = RunConfig {
            mode,
            initial_grants: vec![
                InitialGrant {
                    name: "inst".into(),
                    kind: GrantKind::Instantiator,
                },
                InitialGrant {
                    name: "budget".into(),
                    kind: GrantKind::Budget(temen_kernel::BudgetId::ROOT),
                },
                InitialGrant {
                    name: "child".into(),
                    kind: GrantKind::LinkedProgram(child_prog),
                },
                InitialGrant {
                    name: "jit".into(),
                    kind: GrantKind::Jit(temen_runtime::JitGrantConfig::new(8)),
                },
            ],
            ..RunConfig::default()
        };
        let out = temen_runtime::run(parent_eng, 0, &[], cfg);
        // entry(21) -> local_func_1(21) = 42 -> helper(42) = 142.
        assert_eq!(
            out.exit,
            ContextExit::Returned(vec![142]),
            "{label}: Stage 4 PIC LinkedProgram child must run Jit.compile_linked + install + call.dyn"
        );
    }
}
