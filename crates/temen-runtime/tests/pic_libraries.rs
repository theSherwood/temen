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
    compile_library_bytecode, exit_values, link_libraries, run_linked, CapHandler, CompiledLibrary,
    GrantKind, InitialGrant, RunConfig, RunMode,
};
#[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
use temen_runtime::{
    compile_library_cranelift, link_libraries_closed, run_linked_entry, CodeCache, LibraryLinkError,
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
  unreachable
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
