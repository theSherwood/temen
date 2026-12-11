//! Stage 4 PIC link units for Nim (`#3294`):
//! - `temen_leng::link_nim_pic_unit` and `temen_leng::link_command --link-unit --pic-import:<u.temeno>`
//!   emit verified `KIND_OBJECT` `.temeno` PIC link units without statically copying dynamic PIC
//!   libraries into the Nim program.
//! - Bidirectional C-ABI (`$sp` first) calls work dynamically through Stage 4 per-domain GOTs:
//!   Nim -> C PIC library -> Nim `exportc` callback, plus Nim -> `libtemen_alloc` (`malloc`/`free`).
//! - Differential verification across `Engine::Bytecode` (Cooperative + Parallel) and
//!   `Engine::Cranelift` (Cooperative + Parallel), confirming `CompiledLibrary::shares_code` across
//!   two isolated domains.

use std::collections::BTreeMap;

use temen_ir::{LinkUnit, Module};
use temen_leng::{Build, Edge, WholeModule};
#[cfg(not(target_family = "wasm"))]
use temen_runtime::compile_library_cranelift;
use temen_runtime::{
    alloc_library_unit, compile_library_bytecode, exit_values, link_libraries, run_linked,
    CodeCache, GrantKind, InitialGrant, RunConfig, RunMode, StdPowerbox, LIBTEMEN_ALLOC_BYTES,
};

const SYSTEM: &str = "(stmts)";

/// Nim program calling two functions in a dynamic C PIC library (`lib_twice` calls back into Nim's
/// `exportc "host_add"`, and `lib_bump` mutates the C library's own `data.self` state), then
/// returning their sum from `main`.
const PROG_WITH_C_LIB: &str = "\
(stmts
 (proc :lib_twice.0. (params (param :x.0 . (i +64))) (i +64) (pragmas (importc \"lib_twice\")) (stmts .))
 (proc :lib_bump.0. . (i +64) (pragmas (importc \"lib_bump\")) (stmts .))
 (proc :host_add.0.
  (params (param :a.0 . (i +64)) (param :b.0 . (i +64)))
  (i +64)
  (pragmas (exportc \"host_add\"))
  (stmts . (ret (add (i +64) a.0 b.0))))
 (proc :main.0.
  (params
   (param :argc.0 . (i +32))
   (param :argv.0 . (ptr (ptr (c +8))))
   (param :envp.0 . (ptr (ptr (c +8)))))
  (i +32)
  (pragmas (exportc \"main\"))
  (stmts .
   (ret (conv (i +32) (add (i +64) (call lib_twice.0. 21) (call lib_bump.0.)))))))";

/// Stateful C PIC library (`data.self` counter + `call.sym` callback into Nim's `host_add`).
const PIC_C_LIB_IR: &str = "\
memory 18
data 65536 \"\\x00\\x00\\x00\\x00\\x00\\x00\\x00\\x00\"
type 0 func (i64, i64, i64) -> (i64)
import 0 func \"host_add\" 0
export 0 func \"lib_twice\" 0
export 1 func \"lib_bump\" 1

func (i64, i64) -> (i64) {
block 0 (v0: i64, v1: i64) {
  v2 = i32.const 0
  v3 = call.sym 0 v2 (v0, v1, v1)
  return v3
  }
}

func (i64) -> (i64) {
block 0 (v0: i64) {
  v1 = data.self 65536
  v2 = i64.load v1
  v3 = i64.const 1
  v4 = i64.add v2 v3
  i64.store v1 v4
  return v4
  }
}";

/// Nim program dynamically importing `malloc` and `free` from compile-once `libtemen_alloc`.
const PROG_WITH_ALLOC: &str = "\
(stmts
 (proc :c_malloc.0. (params (param :n.0 . (i +64))) (ptr (i +64)) (pragmas (importc \"malloc\")) (stmts .))
 (proc :c_free.0. (params (param :p.0 . (ptr (i +64)))) . (pragmas (importc \"free\")) (stmts .))
 (proc :main.0.
  (params
   (param :argc.0 . (i +32))
   (param :argv.0 . (ptr (ptr (c +8))))
   (param :envp.0 . (ptr (ptr (c +8)))))
  (i +32)
  (pragmas (exportc \"main\"))
  (stmts .
   (var :p.0 . (ptr (i +64)) (call c_malloc.0. 64))
   (asgn (deref p.0) 77)
   (var :v.0 . (i +64) (deref p.0))
   (call c_free.0. p.0)
   (ret (conv (i +32) v.0)))))";

fn unit_from_module(m: Module) -> LinkUnit {
    let exports = m.exports.iter().map(|e| (e.name.clone(), e.func)).collect();
    let data_exports = m.data_exports.clone();
    LinkUnit {
        module: m,
        exports,
        data_exports,
    }
}

fn pic_c_lib_unit() -> (LinkUnit, Vec<u8>) {
    let m = temen_text::parse_module(PIC_C_LIB_IR).expect("parse PIC C library");
    let bytes = temen_encode::encode_unit(&m);
    (unit_from_module(m), bytes)
}

fn caps_cfg(mode: RunMode) -> RunConfig {
    let pb = StdPowerbox::new(Vec::new());
    let mut cfg = RunConfig {
        mode,
        reserved_size_log2: Some(24),
        initial_grants: vec![InitialGrant {
            name: "memory".into(),
            kind: GrantKind::AddressSpace {
                base: 0,
                size: 1u64 << 24,
            },
        }],
        ..RunConfig::default()
    };
    pb.configure_run(&mut cfg);
    cfg
}

fn alloc_cfg(mode: RunMode) -> RunConfig {
    caps_cfg(mode)
}

#[test]
fn nim_pic_unit_dynamic_c_library_and_callback_differential() {
    let (c_unit, c_bytes) = pic_c_lib_unit();

    // Link through `link_command --link-unit --pic-import:` to exercise the CLI path too.
    let mut fs: BTreeMap<String, Vec<u8>> = BTreeMap::new();
    fs.insert("sysvstub.c.nif".into(), SYSTEM.as_bytes().to_vec());
    fs.insert("prog.c.nif".into(), PROG_WITH_C_LIB.as_bytes().to_vec());
    fs.insert("pic_c.temeno".into(), c_bytes.clone());

    let mut written: Option<Vec<u8>> = None;
    let empty_vtable: (&[String], &[temen_ir::FuncType]) = (&[], &[]);
    let rc = temen_leng::link_command(
        &[
            "--link-unit",
            "--edge:caps",
            "--pic-import:pic_c.temeno",
            "-o:app.temeno",
            "sysvstub.c.nif",
            "prog.c.nif",
        ],
        empty_vtable,
        &mut |p| fs.get(p).cloned(),
        &mut |p, bytes| {
            assert_eq!(p, "app.temeno");
            written = Some(bytes.to_vec());
            true
        },
    );
    assert_eq!(rc, 0, "link_command --link-unit failed");
    let app_bytes = written.expect("app.temeno written");
    let app_mod = temen_encode::decode_unit(&app_bytes).expect("decode app.temeno");
    temen_verify::verify_link_unit_module(&app_mod).expect("verify Nim PIC link unit");

    // Verify dynamic imports stayed symbolic (not statically copied into `app.temeno`) and callback
    // `host_add` + `_start` are exported.
    let import_names: Vec<&str> = app_mod.imports.iter().map(|i| i.name.as_str()).collect();
    assert!(
        import_names.contains(&"lib_twice"),
        "imports: {import_names:?}"
    );
    assert!(
        import_names.contains(&"lib_bump"),
        "imports: {import_names:?}"
    );
    let export_names: Vec<&str> = app_mod.exports.iter().map(|e| e.name.as_str()).collect();
    assert!(
        export_names.contains(&"_start"),
        "exports: {export_names:?}"
    );
    assert!(
        export_names.contains(&"host_add"),
        "exports: {export_names:?}"
    );

    let app_unit = unit_from_module(app_mod);

    // Bytecode differential (Cooperative + Parallel) with shared compile-once libraries across 2 domains.
    let bc_cache = CodeCache::new();
    let bc_app_1 = bc_cache
        .get_or_compile_library_bytecode(&app_unit)
        .expect("compile Nim PIC unit bytecode");
    let bc_c_1 = bc_cache
        .get_or_compile_library_bytecode(&c_unit)
        .expect("compile C PIC lib bytecode");
    let bc_app_2 = bc_cache
        .get_or_compile_library_bytecode(&app_unit)
        .expect("cache hit Nim PIC unit bytecode");
    let bc_c_2 = bc_cache
        .get_or_compile_library_bytecode(&c_unit)
        .expect("cache hit C PIC lib bytecode");
    assert!(bc_app_1.shares_code(&bc_app_2));
    assert!(bc_c_1.shares_code(&bc_c_2));

    let bc_prog = link_libraries(&[bc_app_1, bc_c_1], Some("_start")).expect("link bytecode PIC");
    for mode in [RunMode::Cooperative, RunMode::Parallel] {
        // Two independent domain runs must both see `42 + 1 = 43` (isolated per-domain state).
        for run_idx in 0..2 {
            let out = run_linked(&bc_prog, &[], caps_cfg(mode));
            assert_eq!(
                exit_values(&out.exit),
                Some(&[43i64][..]),
                "bytecode {mode:?} domain {run_idx}: {:?}",
                out.exit
            );
        }
    }

    // Cranelift JIT differential (Cooperative + Parallel) with shared compile-once code pages.
    #[cfg(not(target_family = "wasm"))]
    {
        let cr_cache = CodeCache::new();
        let cr_app_1 = cr_cache
            .get_or_compile_library_cranelift(&app_unit)
            .expect("compile Nim PIC unit cranelift");
        let cr_c_1 = cr_cache
            .get_or_compile_library_cranelift(&c_unit)
            .expect("compile C PIC lib cranelift");
        let cr_app_2 = cr_cache
            .get_or_compile_library_cranelift(&app_unit)
            .expect("cache hit Nim PIC unit cranelift");
        let cr_c_2 = cr_cache
            .get_or_compile_library_cranelift(&c_unit)
            .expect("cache hit C PIC lib cranelift");
        assert!(cr_app_1.shares_code(&cr_app_2));
        assert!(cr_c_1.shares_code(&cr_c_2));

        let cr_prog =
            link_libraries(&[cr_app_1, cr_c_1], Some("_start")).expect("link cranelift PIC");
        for mode in [RunMode::Cooperative, RunMode::Parallel] {
            for run_idx in 0..2 {
                let out = run_linked(&cr_prog, &[], caps_cfg(mode));
                assert_eq!(
                    exit_values(&out.exit),
                    Some(&[43i64][..]),
                    "cranelift {mode:?} domain {run_idx}: {:?}",
                    out.exit
                );
            }
        }
    }
}

#[test]
fn nim_pic_unit_links_against_libtemen_alloc_differential() {
    let units = [
        WholeModule {
            stem: "sysvstub",
            src: SYSTEM,
        },
        WholeModule {
            stem: "prog",
            src: PROG_WITH_ALLOC,
        },
    ];
    let nim_unit = temen_leng::link_nim_pic_unit(
        &units,
        Edge::Caps,
        None,
        &[],
        &[LIBTEMEN_ALLOC_BYTES],
        Build::default(),
    )
    .expect("link_nim_pic_unit with libtemen_alloc");
    temen_verify::verify_link_unit_module(&nim_unit.module).expect("verify Nim alloc PIC unit");

    let import_names: Vec<&str> = nim_unit
        .module
        .imports
        .iter()
        .map(|i| i.name.as_str())
        .collect();
    assert!(
        import_names.contains(&"malloc"),
        "imports: {import_names:?}"
    );
    assert!(import_names.contains(&"free"), "imports: {import_names:?}");

    let alloc_unit = alloc_library_unit();
    let bc_cache = CodeCache::new();
    let bc_alloc_1 = bc_cache
        .get_or_compile_alloc_library_bytecode()
        .expect("compile libtemen_alloc bytecode");
    let bc_alloc_2 = bc_cache
        .get_or_compile_alloc_library_bytecode()
        .expect("cache hit libtemen_alloc bytecode");
    assert!(bc_alloc_1.shares_code(&bc_alloc_2));
    let bc_nim = compile_library_bytecode(&nim_unit).expect("compile Nim unit bytecode");
    let bc_prog = link_libraries(&[bc_nim, bc_alloc_1], Some("_start"))
        .expect("link Nim + libtemen_alloc bytecode");

    for mode in [RunMode::Cooperative, RunMode::Parallel] {
        let out = run_linked(&bc_prog, &[], alloc_cfg(mode));
        assert_eq!(
            exit_values(&out.exit),
            Some(&[77i64][..]),
            "bytecode {mode:?}: {:?}",
            out.exit
        );
    }

    #[cfg(not(target_family = "wasm"))]
    {
        let cr_cache = CodeCache::new();
        let cr_alloc_1 = cr_cache
            .get_or_compile_alloc_library_cranelift()
            .expect("compile libtemen_alloc cranelift");
        let cr_alloc_2 = cr_cache
            .get_or_compile_alloc_library_cranelift()
            .expect("cache hit libtemen_alloc cranelift");
        assert!(cr_alloc_1.shares_code(&cr_alloc_2));
        let cr_nim = compile_library_cranelift(&nim_unit).expect("compile Nim unit cranelift");
        let cr_prog = link_libraries(&[cr_nim, cr_alloc_1], Some("_start"))
            .expect("link Nim + libtemen_alloc cranelift");
        for mode in [RunMode::Cooperative, RunMode::Parallel] {
            let out = run_linked(&cr_prog, &[], alloc_cfg(mode));
            assert_eq!(
                exit_values(&out.exit),
                Some(&[77i64][..]),
                "cranelift {mode:?}: {:?}",
                out.exit
            );
        }
    }
    let _ = alloc_unit;
}

#[test]
fn link_command_rejects_pic_import_without_link_unit() {
    let empty_vtable: (&[String], &[temen_ir::FuncType]) = (&[], &[]);
    let rc = temen_leng::link_command(
        &["--pic-import:lib.temeno", "-o:out.temen", "sysvstub.c.nif"],
        empty_vtable,
        &mut |_| Some(SYSTEM.as_bytes().to_vec()),
        &mut |_, _| true,
    );
    assert_eq!(
        rc, 1,
        "--pic-import without --link-unit must fail with exit 1"
    );
}

#[test]
fn link_pic_unit_preserves_relocations_and_tls() {
    // Unit A exports a data word and calls an external PIC function `ext_fn` via `call.sym`;
    // Unit B references Unit A's data word via `data.sym` and carries a TLS segment.
    let mod_a = temen_text::parse_module(
        r#"
memory 18
data 65536 "\x2a\x00\x00\x00\x00\x00\x00\x00"
export 0 data "shared_val" 65536
type 0 func (i64) -> (i64)
import 0 func "ext_fn" 0
export 0 func "read_and_ext" 0

func () -> (i64) {
block 0 () {
  v0 = data.self 65536
  v1 = i64.load v0
  v2 = i32.const 0
  v3 = call.sym 0 v2 (v1)
  return v3
  }
}
"#,
    )
    .expect("parse mod_a");
    let mod_b = temen_text::parse_module(
        r#"
memory 18
data tls 0 "\x05\x00\x00\x00\x00\x00\x00\x00"
import 0 "read_and_ext" () -> (i64)
export 0 func "entry" 0

func () -> (i64) {
block 0 () {
  v0 = call.import 0 ()
  v1 = data.sym "shared_val" 0
  v2 = i64.load v1
  v3 = i64.add v0 v2
  return v3
  }
}
"#,
    )
    .expect("parse mod_b");
    let ext_lib = unit_from_module(
        temen_text::parse_module(
            r#"
memory 16
export 0 func "ext_fn" 0
func (i64) -> (i64) {
block 0 (v0: i64) {
  v1 = i64.const 10
  v2 = i64.add v0 v1
  return v2
  }
}
"#,
        )
        .expect("parse ext_lib"),
    );

    let merged = temen_ir::link_pic_unit(&[unit_from_module(mod_a), unit_from_module(mod_b)])
        .expect("link_pic_unit");
    assert!(
        !merged.module.tls.is_empty(),
        "TLS template preserved in PIC unit"
    );
    temen_verify::verify_link_unit_module(&merged.module).expect("verify merged PIC unit");

    let bc_merged = compile_library_bytecode(&merged).expect("bc merged");
    let bc_ext = compile_library_bytecode(&ext_lib).expect("bc ext");
    let bc_prog = link_libraries(&[bc_merged, bc_ext], Some("entry")).expect("link bc");
    let bc_out = run_linked(&bc_prog, &[], RunConfig::default());
    // `read_and_ext()` = ext_fn(42) = 52; `shared_val` = 42; 52 + 42 = 94.
    assert_eq!(exit_values(&bc_out.exit), Some(&[94i64][..]));

    #[cfg(not(target_family = "wasm"))]
    {
        let cr_merged = compile_library_cranelift(&merged).expect("cr merged");
        let cr_ext = compile_library_cranelift(&ext_lib).expect("cr ext");
        let cr_prog = link_libraries(&[cr_merged, cr_ext], Some("entry")).expect("link cr");
        let cr_out = run_linked(&cr_prog, &[], RunConfig::default());
        assert_eq!(exit_values(&cr_out.exit), Some(&[94i64][..]));
    }
}

#[test]
fn nim_pic_unit_preserves_static_data_pointers_across_optimize_linked() {
    // Regression: `temen_opt::optimize_linked` previously cleared `data_ptrs`, `data_funcrefs`,
    // and `tls`, zeroing static pointer tables (such as Nim string/array const pointers) in
    // Stage 4 PIC units emitted by `link_nim_pic_unit`.
    let mut mod_a = temen_text::parse_module(
        r#"
memory 18
data 65536 "\x00\x00\x00\x00\x00\x00\x00\x00"
data 65544 "\x2a\x00\x00\x00\x00\x00\x00\x00"
export 0 func "read_via_ptr" 0

func () -> (i64) {
block 0 () {
  v0 = data.self 65536
  v1 = i64.load v0
  v2 = i64.load v1
  return v2
  }
}
"#,
    )
    .expect("parse mod_a");
    mod_a.data_ptrs.push(temen_ir::DataPtr {
        at: 65536,
        tls: false,
        target: temen_ir::DataPtrTarget::SelfOff(65544),
    });
    let merged = temen_ir::link_pic_unit(&[unit_from_module(mod_a)]).expect("link_pic_unit");
    let optimized = temen_opt::optimize_linked(&merged.module, temen_opt::LinkOpt::Default);
    assert!(
        !optimized.data_ptrs.is_empty(),
        "optimize_linked must retain PIC data_ptrs"
    );
    let opt_unit = unit_from_module(optimized);

    let bc_lib = compile_library_bytecode(&opt_unit).expect("bc compile");
    let bc_prog = link_libraries(&[bc_lib], Some("read_via_ptr")).expect("bc link");
    let bc_out = run_linked(&bc_prog, &[], RunConfig::default());
    assert_eq!(exit_values(&bc_out.exit), Some(&[42i64][..]));

    #[cfg(not(target_family = "wasm"))]
    {
        let cr_lib = compile_library_cranelift(&opt_unit).expect("cr compile");
        let cr_prog = link_libraries(&[cr_lib], Some("read_via_ptr")).expect("cr link");
        let cr_out = run_linked(&cr_prog, &[], RunConfig::default());
        assert_eq!(exit_values(&cr_out.exit), Some(&[42i64][..]));
    }
}
