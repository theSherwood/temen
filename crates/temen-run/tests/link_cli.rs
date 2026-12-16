//! The `--link` CLI path (D-LINK, v9 object dialect): binary `.temeno` units carrying data
//! exports, `data.ptr` relocations, and the link-form data-address instructions link into one
//! runnable `.temen` — the end-to-end for the wire dialect that `temen-encode` v9 added.

use std::path::PathBuf;
use std::process::Command;

use temen_ir::{
    Block, Data, DataExport, DataPtr, DataPtrTarget, Func, Inst, LoadOp, Memory, Module,
    Terminator, ValType,
};

/// Unit A: data-only — exports `g_val`, an 8-byte little-endian 7 at unit-local offset 16384. This
/// is the *first* linked unit, so its data base is window offset 0; placing `g_val` one guard up
/// (16384) keeps it clear of the #1094 NULL guard `[0, 16384)`, which the runtime unmaps — a segment
/// at 0 would land in the guard and fault when the kernel loads it. Later units page-align above the
/// guard on their own.
fn unit_a() -> Module {
    Module {
        memory: Some(Memory { size_log2: 16 }),
        data: vec![Data {
            offset: 16384,
            readonly: false,
            bytes: 7u64.to_le_bytes().to_vec(),
        }],
        data_exports: vec![DataExport {
            name: "g_val".into(),
            offset: 16384,
            tls: false,
        }],
        ..Default::default()
    }
}

/// Unit B: an 8-byte pointer slot whose bytes a `data.ptr` relocation fills with `&g_val`, and
/// a kernel that chases it — `data.self` → load the slot (yielding `&g_val`) → load the value.
/// Exercises all three cross-unit data mechanisms through the binary object form at once.
fn unit_b() -> Module {
    Module {
        memory: Some(Memory { size_log2: 16 }),
        data: vec![Data {
            offset: 0,
            readonly: false,
            bytes: vec![0u8; 8], // placeholder, overwritten by the relocation
        }],
        data_ptrs: vec![DataPtr {
            at: 0,
            target: DataPtrTarget::Sym {
                name: "g_val".into(),
                addend: 0,
            },
            tls: false,
        }],
        data_funcrefs: vec![],
        data_funcref_slots: Vec::new(),
        tls: Vec::new(),
        funcs: vec![Func {
            params: vec![],
            results: vec![ValType::I64],
            blocks: vec![Block {
                parent: 0,
                captures: vec![],
                params: vec![],
                insts: vec![
                    Inst::DataSelf {
                        offset: 0,
                        tls: false,
                    }, // v0 = &slot (this unit's data base + 0)
                    Inst::Load {
                        op: LoadOp::I64,
                        addr: 0,
                        offset: 0,
                    }, // v1 = *v0 = &g_val (written by the data.ptr relocation)
                    Inst::Load {
                        op: LoadOp::I64,
                        addr: 1,
                        offset: 0,
                    }, // v2 = *v1 = 7
                ],
                term: Terminator::Return(vec![2]),
            }],
        }],
        ..Default::default()
    }
}

fn write_unit(dir: &std::path::Path, name: &str, m: &Module) -> PathBuf {
    let p = dir.join(name);
    std::fs::write(&p, temen_encode::encode_unit(m)).unwrap();
    p
}

#[test]
fn link_temeno_units_into_runnable_temen() {
    let bin = env!("CARGO_BIN_EXE_temen-run");
    let dir = std::env::temp_dir().join(format!("temen_link_cli_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let a = write_unit(&dir, "a.temeno", &unit_a());
    let b = write_unit(&dir, "b.temeno", &unit_b());
    let out = dir.join("out.temen");

    // Objects refuse to run directly — the error must point at --link.
    let run_obj = Command::new(bin).arg(&b).output().unwrap();
    assert!(!run_obj.status.success());
    assert!(
        String::from_utf8_lossy(&run_obj.stderr).contains("--link"),
        "direct .temeno run should point at --link"
    );

    // Link the two objects into one runnable binary.
    let link = Command::new(bin)
        .args(["--link"])
        .args([&a, &b])
        .args(["-o"])
        .arg(&out)
        .output()
        .unwrap();
    assert!(
        link.status.success(),
        "link failed: {}",
        String::from_utf8_lossy(&link.stderr)
    );

    // The artifact is a flag-0 runnable with no surviving link scaffolding.
    let bytes = std::fs::read(&out).unwrap();
    let linked = temen_encode::decode_module(&bytes).expect("linked output is runnable dialect");
    assert!(linked.data_ptrs.is_empty());

    // Running it chases the relocated pointer: unit B's kernel returns unit A's 7.
    let run = Command::new(bin).arg(&out).output().unwrap();
    assert!(
        run.status.success(),
        "run failed: {}",
        String::from_utf8_lossy(&run.stderr)
    );
    let stdout = String::from_utf8_lossy(&run.stdout);
    assert!(
        stdout.contains('7'),
        "expected the linked kernel to return 7, got: {stdout}"
    );

    std::fs::remove_dir_all(&dir).ok();
}

/// `--assemble`: the tiny text→binary-object step for text-emitting frontends. A text unit
/// carrying link forms assembles to a `.temeno` that decodes as the identical module and links.
/// `.temt` is the canonical text extension (no note); the deprecated `.ir`/`.txt` spellings still
/// work but steer the user to `.temt` on stderr.
#[test]
fn assemble_text_unit_to_temeno() {
    let bin = env!("CARGO_BIN_EXE_temen-run");
    let dir = std::env::temp_dir().join(format!("temen_asm_cli_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let unit = unit_b();
    let text_path = dir.join("b.temt");
    std::fs::write(&text_path, temen_text::print_module(&unit)).unwrap();
    let obj_path = dir.join("b.temeno");

    let asm = Command::new(bin)
        .args(["--assemble"])
        .arg(&text_path)
        .args(["-o"])
        .arg(&obj_path)
        .output()
        .unwrap();
    assert!(
        asm.status.success(),
        "assemble failed: {}",
        String::from_utf8_lossy(&asm.stderr)
    );
    assert!(
        !String::from_utf8_lossy(&asm.stderr).contains("deprecated"),
        "canonical .temt must not warn"
    );
    let decoded = temen_encode::decode_unit(&std::fs::read(&obj_path).unwrap()).expect("decode");
    assert_eq!(decoded, unit, "assembled object differs from the text unit");

    // Deprecated spelling: `.ir` still assembles identically but notes the rename.
    let old_path = dir.join("b.ir");
    std::fs::write(&old_path, temen_text::print_module(&unit)).unwrap();
    let obj2 = dir.join("b2.temeno");
    let asm2 = Command::new(bin)
        .args(["--assemble"])
        .arg(&old_path)
        .args(["-o"])
        .arg(&obj2)
        .output()
        .unwrap();
    assert!(asm2.status.success());
    assert!(
        String::from_utf8_lossy(&asm2.stderr).contains("deprecated"),
        "deprecated .ir should note the rename to .temt"
    );
    assert_eq!(
        std::fs::read(&obj_path).unwrap(),
        std::fs::read(&obj2).unwrap(),
        ".temt and .ir inputs assemble to identical objects"
    );

    std::fs::remove_dir_all(&dir).ok();
}

/// `#3400`: linking a large real binary (`micropython_snapshot.temen`) with `--opt:speed` must
/// compile and pass fail-closed machine-code validation without exceeding `RED_ZONE` (`0x4000`)
/// or exhausting `validate::x86::propose`'s fixpoint budget.
#[test]
fn speed_link_micropython_validates_under_red_zone_3400() {
    let repo_root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
    let bytes = std::fs::read(repo_root.join("browser/web/assets/micropython_snapshot.temen"))
        .expect("read micropython_snapshot.temen");
    let m = temen_encode::decode_module(&bytes).expect("decode micropython_snapshot.temen");
    #[allow(unused_mut)]
    let mut linked = temen_opt::optimize_linked(&m, temen_opt::LinkOpt::Speed);
    // Windows does not enable `setjmp_rt`; stub the tiny `setjmp`/`longjmp` wrappers so Windows
    // still compiles and validates every other `--opt:speed` function (including the culprit loop).
    #[cfg(not(unix))]
    for f in &mut linked.funcs {
        let uses_setjmp = f.blocks.iter().any(|b| {
            b.insts.iter().any(|i| {
                matches!(
                    i,
                    temen_ir::Inst::SetJmp { .. } | temen_ir::Inst::LongJmp { .. }
                )
            })
        });
        if uses_setjmp {
            f.blocks = vec![Block {
                parent: 0,
                captures: vec![],
                params: f.params.clone(),
                insts: vec![],
                term: Terminator::Unreachable,
            }];
        }
    }
    let min_reserved_log2 = linked
        .memory
        .map(|mc| temen_ir::default_reserved_log2().max(mc.size_log2));
    temen_jit::kernel_engine::compile_kernel_module_with_opts(
        &linked,
        temen_jit::kernel_engine::KernelCompileOpts {
            bound_mode: temen_jit::kernel_engine::BoundMode::DynamicVmCtx,
            freezable: false,
            min_reserved_log2,
            ..Default::default()
        },
    )
    .expect("micropython_snapshot.temen --opt:speed must validate clean under RED_ZONE");
}
