//! #2186 — `temen-link` links a **release** build unless asked for a **debug** build with `-g`, as
//! `cc` does. A nim program's only debug info is the prebuilt guest libc's (nim code carries none),
//! and a module with any turns on the Cranelift JIT's trap capture in every function.
//!
//! Toolchain-free: a minimal Leng program and a committed `system` unit, linked against the committed
//! guest libc through `link_command`, the one function the in-guest `temen-link` and the browser's
//! native one both are.

use std::collections::HashMap;

/// `main` only: it needs nothing of `system` or the libc, which the link brings in all the same.
const PROG: &str = "\
(stmts
 (proc :main.0.
  (params
   (param :argc.0 . (i 32))
   (param :argv.0 . (ptr (ptr (c 8))))
   (param :envp.0 . (ptr (ptr (c 8)))))
  (i 32)
  (pragmas (exportc \"main\"))
  (stmts . (ret 0))))";

/// `temen-link <args>` over the program's two units and the libc at its default path; the module it
/// writes.
fn temen_link(args: &[&str], system: &[u8], libc: &[u8]) -> temen_ir::Module {
    let files: HashMap<&str, &[u8]> = [
        ("prog.c.nif", PROG.as_bytes()),
        ("sysvq0asl.c.nif", system),
        ("/lib/temen/libc.temeno", libc),
    ]
    .into();
    let (names, sigs) = temen_posix::cap_vtable();
    let mut out = None;
    let status = temen_leng::link_command(
        args,
        (&names, &sigs),
        &mut |path| files.get(path).map(|b| b.to_vec()),
        &mut |_, bytes| {
            out = Some(bytes.to_vec());
            true
        },
    );
    assert_eq!(status, 0, "temen-link {args:?}");
    temen_encode::decode_module(&out.expect("written")).expect("decodes")
}

#[test]
fn temen_link_links_a_release_build_unless_asked_for_debug() {
    let Ok(libc) = std::fs::read("../../browser/web/assets/pg_libc.temeno") else {
        eprintln!("SKIP: browser/web/assets/pg_libc.temeno absent");
        return;
    };
    let system = std::fs::read("tests/fixtures/real_system_arc.leng.nif").expect("the system unit");
    let units = ["prog.c.nif", "sysvq0asl.c.nif"];
    let release = temen_link(&[&["-o:prog.temen"], &units[..]].concat(), &system, &libc);
    let debug = temen_link(
        &[&["-g", "-o:prog.temen"], &units[..]].concat(),
        &system,
        &libc,
    );
    assert!(
        release.debug_info.is_none(),
        "a release build carries no debug info"
    );
    assert!(debug.debug_info.is_some(), "a debug build keeps the libc's");
    // The mode is the debug info alone: the code is the same either way.
    assert_eq!(
        release.funcs, debug.funcs,
        "the code differs between the modes"
    );
    temen_verify::verify_module(&release).expect("the release build verifies");
}

/// `--opt:speed` asks for a **speed link** (#2816): callees past the default link's limit are
/// inlined, so the program makes fewer calls. A level `temen-link` does not know is a bad argument.
#[test]
fn temen_link_links_for_speed_when_asked() {
    let Ok(libc) = std::fs::read("../../browser/web/assets/pg_libc.temeno") else {
        eprintln!("SKIP: browser/web/assets/pg_libc.temeno absent");
        return;
    };
    let system = std::fs::read("tests/fixtures/real_system_arc.leng.nif").expect("the system unit");
    let units = ["prog.c.nif", "sysvq0asl.c.nif"];
    let default = temen_link(&[&["-o:prog.temen"], &units[..]].concat(), &system, &libc);
    let speed = temen_link(
        &[&["--opt:speed", "-o:prog.temen"], &units[..]].concat(),
        &system,
        &libc,
    );
    temen_verify::verify_module(&speed).expect("the speed link verifies");
    let calls = |m: &temen_ir::Module| {
        m.funcs
            .iter()
            .flat_map(|f| f.blocks.iter().flat_map(|b| f.insts_of(b)))
            .filter(|i| matches!(i, temen_ir::Inst::Call { .. }))
            .count()
    };
    assert!(
        calls(&speed) < calls(&default),
        "a speed link makes fewer calls: {} against {}",
        calls(&speed),
        calls(&default)
    );
    let (names, sigs) = temen_posix::cap_vtable();
    let status = temen_leng::link_command(
        &["--opt:fast", "-o:x.temen", "prog.c.nif"],
        (&names, &sigs),
        &mut |_| None,
        &mut |_, _| true,
    );
    assert_eq!(status, 1, "an unknown level is a bad argument");
}

/// `--edge:caps` links the **capability edge**: the program asks the host for its streams and its
/// exit, and the core's memory ops its heap grows with, instead of the personality's ops. The POSIX
/// edge is the default, and an edge `temen-link` does not know is a bad argument.
#[test]
fn temen_link_links_the_edge_it_is_asked_for() {
    let Ok(libc) = std::fs::read("../../browser/web/assets/pg_libc.temeno") else {
        eprintln!("SKIP: browser/web/assets/pg_libc.temeno absent");
        return;
    };
    let system = std::fs::read("tests/fixtures/real_system_arc.leng.nif").expect("the system unit");
    let units = ["prog.c.nif", "sysvq0asl.c.nif"];
    let link = |edge: &[&str]| {
        temen_link(
            &[edge, &["-o:prog.temen"], &units[..]].concat(),
            &system,
            &libc,
        )
    };
    // What the program asks its host for. The `system` fixture is one module of a program, so it also
    // leaves its siblings' nim symbols (`arcInc.0.` …) unbound on either edge; those are not
    // capabilities.
    let imports = |m: &temen_ir::Module| {
        let mut names: Vec<String> = m
            .imports
            .iter()
            .map(|i| i.name.clone())
            .filter(|n| !n.contains('.'))
            .collect();
        names.sort_unstable();
        names
    };
    let caps = link(&["--edge:caps"]);
    assert_eq!(
        imports(&caps),
        [
            "exit",
            "stderr",
            "stream_read",
            "stream_write",
            "vm_map_any",
            "vm_page_size"
        ]
    );
    temen_verify::verify_module(&caps).expect("the capability edge's build verifies");
    let posix = link(&[]);
    assert!(
        imports(&posix)
            .iter()
            .all(|n| n.starts_with("__px_") || n.starts_with("vm_")),
        "the POSIX edge imports the personality's ops: {:?}",
        imports(&posix)
    );
    assert!(
        link(&["--edge:posix"]) == posix,
        "the POSIX edge is the default"
    );
    let (names, sigs) = temen_posix::cap_vtable();
    let status = temen_leng::link_command(
        &["--edge:wasi", "-o:x.temen", "prog.c.nif"],
        (&names, &sigs),
        &mut |_| None,
        &mut |_, _| true,
    );
    assert_eq!(status, 1, "an unknown edge is a bad argument");
}

/// `#3522` — `temen-link --pic-child:<entry> --pic-extern:<lib.temeno> [--seed-heap-base]`
/// synthesizes a Stage 4 PIC §14 child `_start` (`(i64) -> (i64)`) over `.temeno` units, keeps
/// symbols exported by `--pic-extern` as dynamic `CallSym` imports, rejects unresolved imports
/// fail-closed, and runs identically on both Cranelift JIT and bytecode.
#[test]
fn temen_link_pic_child_links_and_runs_on_jit_and_bytecode() {
    use temen_ir::{
        BinOp, Export, Func, FuncType, Import, ImportMode, ImportShape, Inst, IntTy, LinkUnit,
        LoadOp, Memory, Module, TypeEntry, ValType, POWERBOX_HEAP_BRK, POWERBOX_NULL_GUARD,
    };

    // Shared Stage 4 PIC library exporting `lib_add(a: i64, b: i64) -> i64`.
    let mut lib_fn = Func::new(vec![ValType::I64, ValType::I64], vec![ValType::I64]);
    let ret = lib_fn.ret(&[2]);
    lib_fn.push_block(
        0,
        &[ValType::I64, ValType::I64],
        &[Inst::IntBin {
            ty: IntTy::I64,
            op: BinOp::Add,
            a: 0,
            b: 1,
        }],
        ret,
    );
    let lib_mod = Module {
        memory: Some(Memory { size_log2: 16 }),
        funcs: vec![lib_fn],
        exports: vec![Export {
            name: "lib_add".into(),
            func: 0,
        }],
        ..Module::default()
    };
    let lib_bytes = temen_encode::encode_unit(&lib_mod);

    // Child unit exporting `plugin_main(sp: i64) -> i32`:
    // verifies `sp > 0` and seeded `POWERBOX_HEAP_BRK > 0`, calls `lib_add(19, 23)` -> 42.
    let mut child_fn = Func::new(vec![ValType::I64], vec![ValType::I32]);
    let call_args = child_fn.push_vals(&[4, 5]);
    let ret = child_fn.ret(&[8]);
    child_fn.push_block(
        0,
        &[ValType::I64],
        &[
            // v1 = &POWERBOX_HEAP_BRK
            Inst::ConstI64((POWERBOX_NULL_GUARD + POWERBOX_HEAP_BRK) as i64),
            // v2 = *v1 (seeded heap base, > 0)
            Inst::Load {
                op: LoadOp::I64,
                addr: 1,
                offset: 0,
            },
            // v3 = (v2 > 0) ? 1 : 0 (unused sanity load that would trap if unmapped)
            Inst::IntCmpImm {
                ty: IntTy::I64,
                op: temen_ir::CmpOp::GtU,
                a: 2,
                imm: 0,
            },
            // v4 = 19
            Inst::ConstI64(19),
            // v5 = 23
            Inst::ConstI64(23),
            // v6 = 0i32 (CallSym handle)
            Inst::ConstI32(0),
            // v7 = lib_add(19, 23) = 42
            Inst::CallSym {
                import: 0,
                handle: 6,
                args: call_args,
            },
            // v8 = wrap(v7) + v3 - 1 = 42
            Inst::Convert {
                op: temen_ir::ConvOp::WrapI64,
                a: 7,
            },
        ],
        ret,
    );
    let child_mod = Module {
        memory: Some(Memory { size_log2: 16 }),
        types: vec![TypeEntry::Func(FuncType {
            params: vec![ValType::I64, ValType::I64],
            results: vec![ValType::I64],
        })],
        imports: vec![Import {
            name: "lib_add".into(),
            shape: ImportShape::Func(0),
            mode: ImportMode::Required,
        }],
        funcs: vec![child_fn],
        exports: vec![Export {
            name: "plugin_main".into(),
            func: 0,
        }],
        ..Module::default()
    };
    let child_bytes = temen_encode::encode_unit(&child_mod);

    let files: HashMap<&str, &[u8]> = [
        ("lib.temeno", lib_bytes.as_slice()),
        ("child.temeno", child_bytes.as_slice()),
    ]
    .into();
    let (names, sigs) = temen_posix::cap_vtable();

    // Fail closed when `--pic-extern` omits a required symbol.
    let empty_lib = temen_encode::encode_unit(&Module::default());
    let mut bad_files = files.clone();
    bad_files.insert("empty.temeno", empty_lib.as_slice());
    let bad = temen_leng::link_command(
        &[
            "--pic-child:plugin_main",
            "--pic-extern:empty.temeno",
            "-o:out.temen",
            "child.temeno",
        ],
        (&names, &sigs),
        &mut |p| bad_files.get(p).map(|b| b.to_vec()),
        &mut |_, _| true,
    );
    assert_eq!(bad, 3, "unresolved import must fail closed");

    // Successful Stage 4 PIC child link with `--seed-heap-base`.
    let mut out_bytes = None;
    let status = temen_leng::link_command(
        &[
            "--pic-child:plugin_main",
            "--pic-extern:lib.temeno",
            "--seed-heap-base",
            "-o:out.temen",
            "child.temeno",
        ],
        (&names, &sigs),
        &mut |p| files.get(p).map(|b| b.to_vec()),
        &mut |_, bytes| {
            out_bytes = Some(bytes.to_vec());
            true
        },
    );
    assert_eq!(status, 0, "temen-link --pic-child must succeed");
    let linked_mod =
        temen_encode::decode_unit(&out_bytes.expect("written")).expect("decode PIC child unit");
    temen_verify::verify_link_unit_module(&linked_mod).expect("verify PIC child unit");

    let to_lu = |m: Module| LinkUnit {
        exports: m.exports.iter().map(|e| (e.name.clone(), e.func)).collect(),
        data_exports: m.data_exports.clone(),
        module: m,
    };
    let lib_lu = to_lu(lib_mod);
    let child_lu = to_lu(linked_mod);

    // Run on bytecode engine.
    let bc_libs = vec![
        temen_runtime::compile_library_bytecode(&lib_lu).expect("compile lib bc"),
        temen_runtime::compile_library_bytecode(&child_lu).expect("compile child bc"),
    ];
    let bc_prog = temen_runtime::link_libraries(&bc_libs, Some("_start")).expect("link bc");
    let bc_out = temen_runtime::run_linked(&bc_prog, &[0], temen_runtime::RunConfig::default());
    assert_eq!(
        temen_runtime::exit_values(&bc_out.exit),
        Some(&[42i64][..]),
        "bytecode PIC child result: {:?}",
        bc_out.exit
    );

    // Run on Cranelift JIT engine.
    let cr_libs = vec![
        temen_runtime::compile_library_cranelift(&lib_lu).expect("compile lib jit"),
        temen_runtime::compile_library_cranelift(&child_lu).expect("compile child jit"),
    ];
    let cr_prog = temen_runtime::link_libraries(&cr_libs, Some("_start")).expect("link jit");
    let cr_out = temen_runtime::run_linked(&cr_prog, &[0], temen_runtime::RunConfig::default());
    assert_eq!(
        temen_runtime::exit_values(&cr_out.exit),
        Some(&[42i64][..]),
        "cranelift PIC child result: {:?}",
        cr_out.exit
    );
}
