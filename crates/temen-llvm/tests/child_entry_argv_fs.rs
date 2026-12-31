//! **#1011 slice 3c — the full real-nifler spawn shape: an on-ramp `main(argc, argv)` child reads its
//! input file and writes its output, spawned with argv as the spawn's args payload and a shared memfs
//! re-granted.** This is the last mechanism gap before dropping in the real `nifler` asset. The pieces
//! were each proven apart: `child_entry_argv` had a synthesized `synth_start_argv` parse a seeded args
//! buffer, but driven *directly*, not through a spawn; `child_entry_fs` (temen-run) did a spawn + a
//! re-granted memfs + read/write, but with a *hand-written text-IR* child and *hard-coded* paths, no
//! argv.
//! This composes them on a **real on-ramp child**: a Rust `main(argc, argv)` compiled `--child-entry`
//! (so func 0 is `synth_start_argv`), spawned by `temen_run::conductor` — a window of its own, with
//! `nifler`-shaped argv `["prog","/in.nim","/out.nif"]` landing at its `module_args_base` — with a
//! forkable `mem_fs_shared_factory` re-granted as `"fs"`. The child resolves `"fs"`, opens the
//! `argv[1]` the parent named, reads it, writes it to `argv[2]`, and the parent reads that file back
//! out of its shared handle — exactly `nifler p <in> <out>`, with a copy stub standing in for the parse.
//!
//! Why a copy stub and not real `nifler`: building the real child-entry asset needs the nimony
//! toolchain (`nim` for the C backend), which isn't in per-PR CI. This proves every seam the real asset
//! rides — the args payload feeding `synth_start_argv`, the fs re-grant, the memfs hand-back — with
//! only `rustc`, so the real-nifler swap is a build-script change, not a mechanism unknown.
//!
//! The guest strips a leading `/` from each path because the memfs cap is relative-only (`EACCES` on
//! absolute) — the same normalization the real `os_shim.c` does for nifler. Window confinement
//! (invariant 2) is untouched: the shared authority is the granted cap (§3), and every
//! `open`/`read`/`write` buffer is masked to the child's own window.

#![cfg(target_os = "linux")]

use temen_ir::handles;
use temen_kernel::{ContextExit, Limits};
use temen_runtime::{
    compile_bytecode, compile_cranelift, run, GrantKind, InitialGrant, RunConfig, RunMode,
};

// A child-entry `main(argc, argv)` mini-nifler: map `"fs.msg"`, open `argv[1]` (O_READ), read up to
// 256 bytes, open `argv[2]` (O_WRITE|O_CREATE|O_TRUNC = 26), write them back, close both, return
// the byte count. Uses Universal B grouped `"fs"` + `"fs.msg"`, stripping a leading `/` (the memfs
// is relative-only). `main(argc, argv)` forces `synth_start_argv` as func 0 — the argv-parsing
// child entry.
const GUEST: &str = r##"
#![no_std]
#![allow(internal_features)]
#[panic_handler]
fn ph(_: &core::panic::PanicInfo) -> ! { loop {} }
#[no_mangle]
pub extern "C" fn rust_eh_personality() {}
#[no_mangle]
pub static __temen_iface__fs: [u8; 126] =
    *b"fs { open: (i64, i64, i64) -> (i64); read: (i64, i64, i64) -> (i64); write: (i64, i64, i64) -> (i64); close: (i64) -> (i64) }\0";
extern "C" {
    fn __vm_cap_resolve(name: *const u8, len: i64) -> i32;
    fn __vm_region_len(r: i32) -> i64;
    fn __vm_region_map_any(r: i32, off: i64, len: i64, prot: i32, repeat: i32) -> i64;
    fn __temen_op__fs__open(path_off: i64, path_len: i64, flags: i64) -> i64;
    fn __temen_op__fs__read(fd: i64, buf_off: i64, len: i64) -> i64;
    fn __temen_op__fs__write(fd: i64, buf_off: i64, len: i64) -> i64;
    fn __temen_op__fs__close(fd: i64) -> i64;
    fn snprintf(buf: *mut u8, n: usize, fmt: *const u8, ...) -> i32;
}
unsafe fn strip(p: *const u8) -> *const u8 { if *p == b'/' { p.add(1) } else { p } }
unsafe fn clen(p: *const u8) -> i64 {
    let mut n = 0i64;
    while *p.add(n as usize) != 0 { n += 1; }
    n
}
#[no_mangle]
pub extern "C" fn main(argc: i32, argv: *const *const u8) -> i32 {
    let mut fb = [0u8; 8];
    unsafe { snprintf(fb.as_mut_ptr(), 8, b"%d\0".as_ptr(), argc); }
    let keep = (unsafe { core::ptr::read_volatile(fb.as_ptr()) } as i32) & 0;
    if argc < 3 { return -1; }
    unsafe {
        let r = __vm_cap_resolve(b"fs.msg".as_ptr(), 6);
        if r < 0 { return -2; }
        let cap = __vm_region_len(r);
        let base = __vm_region_map_any(r, 0, cap, 3, 1);
        if base < 0 { return -3; }
        let msg = base as *mut u8;
        let inp = strip(*argv.add(1));
        let inl = clen(inp);
        core::ptr::copy_nonoverlapping(inp, msg, inl as usize);
        let fin = __temen_op__fs__open(0, inl, 1);
        if fin < 0 { return fin as i32; }
        let n = __temen_op__fs__read(fin, 64, 256);
        let outp = strip(*argv.add(2));
        let outl = clen(outp);
        core::ptr::copy_nonoverlapping(outp, msg, outl as usize);
        let fout = __temen_op__fs__open(0, outl, 26);
        if fout < 0 { return fout as i32; }
        __temen_op__fs__write(fout, 64, n);
        __temen_op__fs__close(fin);
        __temen_op__fs__close(fout);
        (n as i32) + keep
    }
}
"##;

fn emit_ll(src: &std::path::Path, ll: &std::path::Path) -> bool {
    std::process::Command::new("rustc")
        .args([
            "--edition",
            "2021",
            "-O",
            "-Cpanic=abort",
            "--emit=llvm-ir",
            "--crate-type=cdylib",
        ])
        .arg(src)
        .arg("-o")
        .arg(ll)
        .status()
        .map(|s| s.success())
        .unwrap_or(false)
}

#[test]
fn on_ramp_child_reads_argv_paths_and_copies_a_file_over_a_regranted_memfs() {
    let dir = std::env::temp_dir().join(format!("ce_argv_fs_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let src = dir.join("g.rs");
    let ll = dir.join("g.ll");
    std::fs::write(&src, GUEST).unwrap();
    if !emit_ll(&src, &ll) {
        eprintln!("note: skipping (rustc unavailable)");
        return;
    }

    let opts = temen_llvm::TranslateOptions {
        child_entry: true,
        ..Default::default()
    };
    let child = temen_llvm::translate_ll_path_with_options(&ll, opts)
        .expect("translate child-entry argv")
        .module;
    temen_verify::verify_module(&child).expect("child verifies");
    // The synthesized argv `_start` is inserted at func 0 (the on-ramp does not reorder past it), so it
    // is the child entry: a starter cap in (`[I64]`, or `[I64, I64]` when the module also manages its own
    // pages), an i64 status out (`child_entry_ok`). Both shapes are valid; op-13 dispatches whichever it
    // declares. (`snprintf` in the guest forces this `_start` to exist — see GUEST.)
    use temen_ir::ValType::I64 as V;
    let entry = 0u32;
    let esig = &child.funcs[entry as usize];
    assert!(
        matches!(esig.params.as_slice(), [V] | [V, V]) && esig.results == [V],
        "func 0 is a valid §14 child entry: {:?} -> {:?}",
        esig.params,
        esig.results
    );
    // The parent spawns the child with `{"fs"}` re-granted and argv `prog /in.nim /out.nif` — exactly
    // what `synth_start_argv` parses into `argv[]` — and joins it.
    let parent = temen_run::conductor(&["fs"], &["prog", "/in.nim", "/out.nif"]);

    // A cross-domain shared memfs seeded with the input the child will read as `/in.nim` (key `in.nim`,
    // after the guest strips the leading `/`). The parent's `MemFsHandle` observes the same store.
    let input = b"proc main() = echo 42".to_vec();
    let n = input.len() as i64;
    for cranelift in [false, true] {
        let handle =
            temen_run::fs::MemFsHandle::seeded(&[("in.nim".to_string(), input.clone())], &[]);
        let (parent_eng, child_eng) = if cranelift {
            (
                compile_cranelift(&parent).expect("compile parent"),
                compile_cranelift(&child).expect("compile child"),
            )
        } else {
            (
                compile_bytecode(&parent).expect("compile parent"),
                compile_bytecode(&child).expect("compile child"),
            )
        };
        let cfg = RunConfig {
            mode: if cranelift {
                RunMode::Parallel
            } else {
                RunMode::Cooperative
            },
            initial_grants: vec![
                InitialGrant {
                    name: "instantiator".into(),
                    kind: GrantKind::Instantiator,
                },
                InitialGrant {
                    name: "child".into(),
                    kind: GrantKind::Module(child_eng),
                },
                InitialGrant {
                    name: "budget".into(),
                    kind: GrantKind::BudgetLimits(Limits {
                        mem: 1 << 24,
                        fuel: u64::MAX,
                        tasks: u64::MAX,
                        lanes: u32::MAX,
                    }),
                },
                handle.initial_grant("fs"),
            ],
            ..RunConfig::default()
        };
        let args = [
            handles::pack(0, 1) as i32 as i64,
            handles::pack(1, 1) as i32 as i64,
            handles::pack(2, 1) as i32 as i64,
            handles::pack(3, 1) as i32 as i64,
        ];
        let out = run(parent_eng, 0, &args, cfg);

        // The child returned the byte count it copied (== the input length), joined back.
        let got = match out.exit {
            ContextExit::Returned(ref v) if v.len() == 2 && v[0] == 0 => v[1],
            other => panic!("the child did not return (cranelift={cranelift}): {other:?}"),
        };
        assert_eq!(
            got, n,
            "child parsed argv, opened argv[1], and copied {n} bytes to argv[2]; status joined back"
        );

        // Read `out.nif` back out of the shared store — the parent half of the `nifler p <in> <out>`
        // hand-off, with the emitted bytes now present.
        let (files, _dirs) = handle.seed();
        let emitted = files
            .into_iter()
            .find(|(name, _)| name == "out.nif")
            .map(|(_, bytes)| bytes)
            .expect("child wrote `out.nif` into the re-granted shared memfs");
        assert_eq!(
            emitted, input,
            "the on-ramp child read the parent-seeded `/in.nim` named by argv[1] and wrote it to the \
             `/out.nif` named by argv[2] through the re-granted memfs — the full `nifler p <in> <out>` \
             shape, argv and all"
        );
    }
}
