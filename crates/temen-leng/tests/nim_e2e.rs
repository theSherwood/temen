//! **Tier-2 end-to-end: real Nim source runs on Temen.** Unlike the translator-unit tests (small
//! hand-written Leng snippets), these start from *Nim source* and drive the whole real toolchain —
//! `nimony c` (→ nifler → nimony → hexer) emits the program's and the `system` module's Leng
//! (`.x.nif`), `temen-leng` lowers and links them together with the W3 runtime shim, and the result
//! runs on **both engines** (§9 interp/JIT parity). Nothing mid-pipeline is committed: the fixture
//! is the Nim source, and the toolchain regenerates everything downstream, so the test can never
//! rot against a stale snapshot.
//!
//! **Toolchain gating.** These need the nimony toolchain (`nimony` + `nim` on `PATH`, or pointed to
//! by `NIMONY_BIN`/`NIM_BIN`). In CI a provisioning step builds it (see `.github/workflows/ci.yml`,
//! the `nim-e2e` job); locally they run if the toolchain is installed. When it is absent the tests
//! **skip** (print `SKIP` and return) rather than fail — the translator's own logic is covered by
//! the fast, toolchain-free unit tests.

use std::process::Command;
use temen_interp::Value;
use temen_ir::Module;
use temen_leng::{Edge, LinkOpt};

/// Locate the nimony toolchain. Honours `NIMONY_BIN`/`NIM_BIN` (directories holding `nimony`/`nim`),
/// else looks for `nimony` on `PATH`. Returns the `PATH` value to run the compiler under (nimony
/// shells out to `nim`), or `None` when the toolchain is not installed — the caller then skips.
fn toolchain_path() -> Option<String> {
    let path = std::env::var("PATH").unwrap_or_default();
    let mut prefix = Vec::new();
    if let Ok(d) = std::env::var("NIMONY_BIN") {
        prefix.push(d);
    }
    if let Ok(d) = std::env::var("NIM_BIN") {
        prefix.push(d);
    }
    let full = if prefix.is_empty() {
        path.clone()
    } else {
        format!("{}:{}", prefix.join(":"), path)
    };
    // Confirm `nimony` is actually runnable under this PATH.
    let ok = full
        .split(':')
        .any(|d| !d.is_empty() && std::path::Path::new(d).join("nimony").exists())
        || which("nimony", &full);
    ok.then_some(full)
}

fn which(bin: &str, path: &str) -> bool {
    path.split(':')
        .any(|d| !d.is_empty() && std::path::Path::new(d).join(bin).is_file())
}

/// Compile Nim `source` with `nimony c --isMain` in a throwaway directory and return every module's
/// Leng as `(stem, x_nif_text)` — the main program plus the `system` module (and any deps). The
/// stem is the `.x.nif` basename, exactly the qualifier `temen-leng` links symbols under.
fn compile_to_leng(nim_path: &str, source: &str) -> Vec<(String, String)> {
    // A directory per call, so tests running in parallel never share a `nimcache`: each `nimony c`
    // gets its own throwaway tree. It was one per source, and two tests that compile the same
    // program removed and rebuilt one tree under each other.
    static CALLS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let call = CALLS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!("temen_nim_e2e_{}_{call}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("mk tempdir");
    let src = dir.join("prog.nim");
    std::fs::write(&src, source).expect("write prog.nim");

    let out = Command::new("nimony")
        .args(["c", "--isMain", "prog.nim"])
        .current_dir(&dir)
        .env("PATH", nim_path)
        .output()
        .expect("run nimony");
    assert!(
        out.status.success(),
        "nimony c failed:\n{}\n{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );

    let mods = program_modules(&dir.join("nimcache"), "prog", "x");
    assert!(
        mods.iter().any(|(s, _)| s.starts_with("sysv")),
        "expected the system module among {:?}",
        mods.iter().map(|(s, _)| s).collect::<Vec<_>>()
    );
    let _ = std::fs::remove_dir_all(&dir);
    mods
}

/// The Leng modules of the program nimony built as `output` (its binary's file name), as
/// `(stem, nif_text)`: for every object its link manifest names, the module at NIF stage `nif`. That
/// is `"x"` for hexer's per-module output, every proc, or `"c"` for what is left after the
/// program's dead-code pass, the files `temen-link` links. One `nimcache` holds
/// more than that program. A macro is a plugin program built there, and so is a `const` nimony
/// evaluates at compile time (and `std/macros` routes `parsegen`/`regex` through plugins of its own).
/// Each helper has its own `<stem>/<stem>.linkmanifest.nif`, and sweeping its modules in too fails
/// the link with `DuplicateSymbol("main")`. Empty when no manifest names `output`.
///
/// A backend writes under its own directory, `<nimcache>/c/` for `nimony c` (nim-lang/nimony#2616):
/// each program's build directory, and beside them the `.x.nif` of every module but a main one.
fn program_modules(nimcache: &std::path::Path, output: &str, nif: &str) -> Vec<(String, String)> {
    let backend = nimcache.join("c");
    let manifest = std::fs::read_dir(&backend)
        .into_iter()
        .flatten()
        .flatten()
        .find_map(|d| {
            let stem = d.file_name().to_string_lossy().into_owned();
            let text =
                std::fs::read_to_string(d.path().join(format!("{stem}.linkmanifest.nif"))).ok()?;
            let out = text.split("(output \"").nth(1)?.split('"').next()?;
            (std::path::Path::new(out).file_name()? == output).then_some((stem, d.path(), text))
        });
    let Some((main_stem, build_dir, text)) = manifest else {
        return Vec::new();
    };
    // Upstream nimony (#2922) stores stdlib `.x.nif` files in its shared stdlib cache rather than
    // `<nimcache>/c/`. `<nimcache>/c/<main>.final.build.nif` names every module's exact path.
    let final_build = std::fs::read_to_string(backend.join(format!("{main_stem}.final.build.nif")))
        .unwrap_or_default();
    let suffix = format!(".{nif}.nif");
    let build_paths: std::collections::HashMap<String, std::path::PathBuf> = final_build
        .split('"')
        .skip(1)
        .step_by(2)
        .filter_map(|p| {
            let path = std::path::Path::new(p);
            let stem = path.file_name()?.to_str()?.strip_suffix(&suffix)?;
            let resolved = if path.is_absolute() {
                path.to_path_buf()
            } else if let Some(root) = nimcache.parent() {
                root.join(path)
            } else {
                path.to_path_buf()
            };
            Some((stem.to_string(), resolved))
        })
        .collect();
    text.split("(file \"")
        .skip(1)
        .filter_map(|f| f.split('"').next()?.strip_suffix(".o"))
        .filter_map(|f| std::path::Path::new(f).file_name()?.to_str())
        .map(|stem| {
            // A program's `.c.nif` are all in its build directory. Of its `.x.nif`, project
            // modules sit in `build_dir`/`backend` and stdlib modules sit in the shared stdcache
            // recorded in `<main>.final.build.nif`.
            let file = [build_dir.as_path(), backend.as_path()]
                .map(|d| d.join(format!("{stem}.{nif}.nif")))
                .into_iter()
                .chain(build_paths.get(stem).cloned())
                .find(|p| p.exists())
                .unwrap_or_else(|| panic!("`{output}` links {stem}.o, but no {stem}.{nif}.nif"));
            // NIF is bytes, not UTF-8 text: a `char` literal at or above 0x80 is a lone byte (the
            // sweep hit one on `strutils`).
            let bytes = std::fs::read(&file).unwrap();
            (stem.to_string(), temen_leng::nif_text(&bytes).into_owned())
        })
        .collect()
}

/// Link the compiled Nim modules together with the W3 runtime shim into one verified, import-free
/// Temen module. The shim's exports (its 20 functions) are bound to whatever bottom-edge C imports the
/// modules actually reference — discovered from each module's compiled object, so the mangled atomic
/// symbol names never have to be hard-coded.
fn link_with_runtime(mods: &[(String, String)]) -> Module {
    // Order the **program module first** (the `system` module — stem `sysv…` — last), the convention
    // `link` builds on: the first unit's first proc is func 0, the natural entry, and the C `main`/init
    // chain lives in the program module. Callers pass modules in whatever order they collected them, so
    // pin it here — an init-chain run through `main` is order-sensitive (a `system`-first layout mislays
    // the entry region). Stable sort keeps any multi-module program's own order.
    let mut ordered: Vec<&(String, String)> = mods.iter().collect();
    ordered.sort_by_key(|(stem, _)| stem.starts_with("sysv"));
    let units: Vec<temen_leng::WholeModule> = ordered
        .iter()
        .map(|(stem, src)| temen_leng::WholeModule { stem, src })
        .collect();
    // The compute-shim link unit comes from the library's own leaf table — one route through the
    // bottom edge. A test-local copy of that table went stale the moment a leaf was added.
    let runtime = temen_leng::nim_compute_shim_unit(&units).expect("compute shim unit");
    let m = temen_leng::link_whole_with_runtime(&units, vec![runtime])
        .unwrap_or_else(|e| panic!("link with runtime: {e}"));
    temen_verify::verify_module(&m).unwrap_or_else(|e| panic!("verify: {e:?}"));
    assert_eq!(m.imports.len(), 0, "every bottom-edge import is bound");
    m
}

/// Run exported proc `export_substr` with `args` on both engines (§9 parity) and return the i64.
fn run_export(m: &Module, export_substr: &str, args: &[i64]) -> i64 {
    let idx = m
        .exports
        .iter()
        .find(|e| e.name.contains(export_substr))
        .unwrap_or_else(|| panic!("no export matching `{export_substr}`"))
        .func;
    let seed = vec![0u8; 1 << 20];
    let ivals: Vec<Value> = args.iter().map(|&n| Value::I64(n)).collect();
    let mut fuel = 500_000_000u64;
    let (ir, _) = temen_interp::run_capture(m, idx, &ivals, &mut fuel, &seed);
    let iword = match ir.expect("interp").as_slice() {
        [Value::I64(n)] => *n,
        o => panic!("unexpected {o:?}"),
    };
    let (jout, _) = temen_jit::compile_and_run_capture(m, idx, args, &seed).expect("jit");
    let jword = match jout {
        temen_jit::JitOutcome::Returned(v) => v,
        o => panic!("jit: {o:?}"),
    };
    assert_eq!(vec![iword], jword, "§9 interp/JIT parity");
    iword
}

/// Compile Nim `source`, link it with the runtime, and hand the linked module to `check` — or skip
/// (printing why) when the toolchain is not installed.
fn with_program(source: &str, check: impl FnOnce(&Module)) {
    let Some(path) = toolchain_path() else {
        eprintln!("SKIP: nimony toolchain not found (set NIMONY_BIN/NIM_BIN or install on PATH)");
        return;
    };
    let mods = compile_to_leng(&path, source);
    let m = link_with_runtime(&mods);
    check(&m);
}

/// Run exported proc `export_substr` with `args` on both engines over the caller-provided `seed`
/// (which sets the bump-allocator cursor, the `POWERBOX_HEAP_BRK` word — under the #964 guard the
/// shim reads it at `POWERBOX_NULL_GUARD + POWERBOX_HEAP_BRK`, the guard's scratch page);
/// returns the i64 result and the interp's final window (so a follow-up call can continue from the
/// advanced cursor).
fn run_export_seeded(m: &Module, export_substr: &str, args: &[i64], seed: &[u8]) -> (i64, Vec<u8>) {
    let idx = m
        .exports
        .iter()
        .find(|e| e.name.contains(export_substr))
        .unwrap_or_else(|| panic!("no export matching `{export_substr}`"))
        .func;
    let ivals: Vec<Value> = args.iter().map(|&n| Value::I64(n)).collect();
    let mut fuel = 500_000_000u64;
    let (ir, imem) = temen_interp::run_capture(m, idx, &ivals, &mut fuel, seed);
    let iword = match ir.expect("interp").as_slice() {
        [Value::I64(n)] => *n,
        o => panic!("unexpected {o:?}"),
    };
    let (jout, _) = temen_jit::compile_and_run_capture(m, idx, args, seed).expect("jit");
    let jword = match jout {
        temen_jit::JitOutcome::Returned(v) => v,
        o => panic!("jit: {o:?}"),
    };
    assert_eq!(vec![iword], jword, "§9 interp/JIT parity");
    (iword, imem)
}

#[test]
fn nim_addtwo_runs_on_temen() {
    with_program(
        "proc addTwo(a, b: int): int = a + b\nlet r = addTwo(2, 3)\n",
        |m| {
            assert_eq!(run_export(m, "addTwo", &[2, 3]), 5);
            assert_eq!(run_export(m, "addTwo", &[40, 2]), 42);
        },
    );
}

#[test]
fn nim_arithmetic_and_control_flow_runs_on_temen() {
    // A pure-integer routine with a loop and a branch — real Nim `while`/`if`, compiled through the
    // whole toolchain and run on both engines. sumTo(5) = 1+2+3+4+5 = 15; maxOf picks the larger.
    with_program(
        "proc sumTo(n: int): int =\n  result = 0\n  var i = 1\n  while i <= n:\n    result = result + i\n    i = i + 1\n\nproc maxOf(a, b: int): int =\n  if a > b: a else: b\n\nlet r = sumTo(5)\nlet s = maxOf(7, 3)\n",
        |m| {
            assert_eq!(run_export(m, "sumTo", &[5]), 15);
            assert_eq!(run_export(m, "sumTo", &[10]), 55);
            assert_eq!(run_export(m, "maxOf", &[7, 3]), 7);
            assert_eq!(run_export(m, "maxOf", &[3, 9]), 9);
        },
    );
}

#[test]
fn real_allocator_runs_end_to_end() {
    // The `system` module linked into any program is the real one, so its allocator is exercisable.
    // `osAllocPages` is the raw page source — it calls the bound `mmap`, which the shim serves from
    // the `POWERBOX_HEAP_BRK` bump cursor. Under the #964 NULL guard the shim reads that cursor one
    // guard up, at `POWERBOX_NULL_GUARD + POWERBOX_HEAP_BRK` (the guard's scratch page, #1091), so
    // seed it there. Two calls must return the seeded heap start and then one page past it — real
    // stdlib allocation running on both engines, with the `system` module sourced from the toolchain.
    with_program("proc noop() = discard\nnoop()\n", |m| {
        let mut window = vec![0u8; 1 << 20];
        let brk = (temen_ir::POWERBOX_NULL_GUARD + temen_ir::POWERBOX_HEAP_BRK) as usize;
        window[brk..brk + 8].copy_from_slice(&(1i64 << 19).to_le_bytes());
        // `osAllocPages` is frame-needing under the funcref ABI — it can reach the OOM/abort path,
        // whose handler is an indirect call — so its signature is `($sp, size)`. Give it a data-stack
        // base above the seeded heap region (heap at 1<<19; this run bumps only two pages), well clear
        // of the heap and globals; `size` is the second arg.
        let sp = 0xC_0000; // 768 KiB
        let (first, after) = run_export_seeded(m, "osAllocPages.0.sysvq0asl", &[sp, 4096], &window);
        assert_eq!(first, 1 << 19, "first page is the seeded heap start");
        let (second, _) = run_export_seeded(m, "osAllocPages.0.sysvq0asl", &[sp, 4096], &after);
        assert_eq!(second, (1 << 19) + 4096, "second page bumped by one page");
    });
}

/// Run the program's C `main` — the **full init chain** (nimony's `ini`: guards, the `system`
/// module's init, the funcref-gvar static initializers the linker materialized, then the program
/// body) — on both engines, seeding the bump-allocator cursor at window offset 8, and read module
/// global `global_substr` back from each engine's final window. Asserts `main` returns 0 (runs to
/// completion) and the two engines agree (§9 parity); returns the global.
fn run_main_read_global(m: &Module, global_substr: &str) -> i64 {
    let main = m
        .exports
        .iter()
        .find(|e| e.name == "main")
        .expect("exportc main")
        .func;
    let off = m
        .data_exports
        .iter()
        .find(|e| e.name.starts_with(global_substr))
        .unwrap_or_else(|| panic!("no data export starting with `{global_substr}`"))
        .offset as usize;
    // Powerbox layout (the model temen-llvm's C on-ramp runs under): the data stack is based at
    // `powerbox_entry_sp` (page-aligned, above all globals), and the heap lives above the 1 MiB
    // stack reserve — so globals / data stack / heap are disjoint by construction and the allocator
    // can never stomp a live frame or the seq it's growing. The heap-brk word is the shim bump
    // allocator's cursor; under the #964 guard the shim reads it at `POWERBOX_NULL_GUARD +
    // POWERBOX_HEAP_BRK` (the guard's scratch page, #1091), so seed it there to the heap base.
    let entry_sp = temen_ir::powerbox_entry_sp(m) as i64;
    let heap_base = entry_sp + temen_ir::POWERBOX_STACK_RESERVE as i64;
    let mut seed = vec![0u8; 1 << 20];
    let brk = (temen_ir::POWERBOX_NULL_GUARD + temen_ir::POWERBOX_HEAP_BRK) as usize;
    seed[brk..brk + 8].copy_from_slice(&heap_base.to_le_bytes());
    // C `main(argc, argv, envp)` with the leading frame `$sp` = the data-stack base; argc/argv/envp
    // are zero for a no-arg program.
    let ivals = [
        Value::I64(entry_sp),
        Value::I32(0),
        Value::I64(0),
        Value::I64(0),
    ];
    let mut fuel = 500_000_000u64;
    let (ir, imem) = temen_interp::run_capture(m, main, &ivals, &mut fuel, &seed);
    assert!(ir.is_ok(), "interp main: {ir:?}");
    let iv = i64::from_le_bytes(imem[off..off + 8].try_into().unwrap());
    let (jout, jmem) =
        temen_jit::compile_and_run_capture(m, main, &[entry_sp, 0, 0, 0], &seed).expect("jit");
    assert!(
        matches!(jout, temen_jit::JitOutcome::Returned(_)),
        "jit main: {jout:?}"
    );
    let jv = i64::from_le_bytes(jmem[off..off + 8].try_into().unwrap());
    assert_eq!(iv, jv, "§9 interp/JIT parity on the computed global");
    iv
}

#[test]
fn nim_heap_seq_program_runs_end_to_end() {
    // A real allocating program: build `@[i*i]` in a `seq[int]`, then sum it. Exercises the whole
    // stack from Nim source — the cross-module funcref-gvar calls (`oomHandler`), the whole-program
    // frame fixpoint (`alloc` takes `$sp`), the `data.funcref`-materialized funcref-gvar initializers
    // (so the init chain runs without a trap), and the real stdlib allocator over the runtime shim.
    // Entry is the C `main`, which runs the full init chain then `let r = sumSquares(4)`; we read `r`
    // back. Uses explicit index iteration (`while j < s.len: s[j]`).
    with_program(
        "proc sumSquares(n: int): int =\n\
         \x20 var s: seq[int] = @[]\n\
         \x20 var i = 0\n\
         \x20 while i < n:\n\
         \x20   s.add(i * i)\n\
         \x20   i = i + 1\n\
         \x20 result = 0\n\
         \x20 var j = 0\n\
         \x20 while j < s.len:\n\
         \x20   result = result + s[j]\n\
         \x20   j = j + 1\n\
         let r = sumSquares(4)\n",
        |m| {
            // 0*0 + 1*1 + 2*2 + 3*3 = 0 + 1 + 4 + 9 = 14.
            assert_eq!(run_main_read_global(m, "r.0."), 14, "sumSquares(4)");
        },
    );
}

#[test]
fn nim_for_in_seq_iterator_runs_end_to_end() {
    // The idiomatic `for x in s` openArray iterator — the same allocating program as above, but
    // iterating the seq with `for` instead of an explicit index. This exercises two fixes together:
    // the powerbox memory layout (data stack based at `powerbox_entry_sp`, heap above the reserve,
    // so the allocator can never stomp the seq — previously this corrupted `s.len` into a phantom
    // `+20` extra element), and unsigned-comparison lowering (the TLSF allocator's `uint32` bitmaps,
    // which a signed `le`/`lt` mis-ordered once the layout stopped masking the reallocation path).
    with_program(
        "proc sumSquares(n: int): int =\n\
         \x20 var s: seq[int] = @[]\n\
         \x20 var i = 0\n\
         \x20 while i < n:\n\
         \x20   s.add(i * i)\n\
         \x20   i = i + 1\n\
         \x20 result = 0\n\
         \x20 for x in s:\n\
         \x20   result = result + x\n\
         let r = sumSquares(5)\n",
        |m| {
            // 0 + 1 + 4 + 9 + 16 = 30 — no phantom trailing element.
            assert_eq!(
                run_main_read_global(m, "r.0."),
                30,
                "for x in s: sum of squares"
            );
        },
    );
}

#[test]
fn nim_seq_param_sum_runs_end_to_end() {
    // Pass a `seq[int]` across a function boundary: `build(n)` returns a seq, `sumSeq(a)` takes it and
    // sums it with `for x in a`. Exercises seq-as-parameter (aggregate by address + `toOpenArray`),
    // the real allocator building the seq, seq index/len, and the ARC destroy of the temporary — the
    // read + write + handoff paths the retired `real_seq_loop`/`real_seq_index` `.nif` fixtures
    // covered, now driven from Nim **source** against the real compiled `system` module.
    with_program(
        "proc build(n: int): seq[int] =\n\
         \x20 result = @[]\n\
         \x20 var i = 0\n\
         \x20 while i < n:\n\
         \x20   result.add(i)\n\
         \x20   i = i + 1\n\
         proc sumSeq(a: seq[int]): int =\n\
         \x20 result = 0\n\
         \x20 for x in a:\n\
         \x20   result = result + x\n\
         let r = sumSeq(build(4))\n",
        |m| {
            // build(4) = @[0,1,2,3]; sumSeq = 0+1+2+3 = 6.
            assert_eq!(run_main_read_global(m, "r.0."), 6, "sumSeq(build(4))");
        },
    );
}

/// **The end-to-end I/O milestone (Path B).** A real `std/syncio` program that writes to stdout —
/// compiled by the nimony toolchain, lowered and linked by temen-leng (this time *retaining* the raw
/// syscall leaves as manifest imports, `link_whole_with_runtime_manifest`), then run with `sysWrite`
/// bound to a capture buffer. It carries the whole Path-B chain — nimony → hexer → temen-leng →
/// manifest-link → run — end to end, exercising W1 (aggregate globals, variant objects, cross-module
/// sret, the `$`/string machinery), W2 (linking), and W3 (the syscall seam + the `$sp`-carrying
/// funcref ABI the at-exit stdout flush registered via `setExitFlush` depends on). Interp only: the
/// host-proc import binding is the tree-walker's path; the pure-compute e2e tests above cover §9
/// interp/JIT parity.
#[test]
fn real_write_program_prints_to_stdout() {
    let Some(path) = toolchain_path() else {
        eprintln!("SKIP: nimony toolchain not found (set NIMONY_BIN/NIM_BIN or install on PATH)");
        return;
    };
    let mods = compile_to_leng(
        &path,
        "import std/syncio\nwrite(stdout, \"hello, temen\\n\")\n",
    );
    assert_eq!(run_io_program(&mods), b"hello, temen\n", "captured stdout");
}

/// **The browser-shape I/O path.** Same real `std/syncio` program, but linked on the **capability
/// edge** (`Edge::Caps`) and run under the **standard** `temen_run::run_powerbox`, the exact engine the
/// browser's `temen_run_onramp` wraps. Unlike `real_write_program_prints_to_stdout`, which runs on the
/// POSIX edge under a personality, here the host binds only its own §3e powerbox caps: the edge writes
/// nimony's `sysWrite(1, buf, len)` to the `stream_write` STREAM cap, so a real Nim program prints to the
/// powerbox stdout with no personality. This is what makes a "run real Nim" playground card possible.
#[test]
fn nim_write_runs_under_the_powerbox() {
    let Some(path) = toolchain_path() else {
        eprintln!("SKIP: nimony toolchain not found (set NIMONY_BIN/NIM_BIN or install on PATH)");
        return;
    };
    let mods = compile_to_leng(
        &path,
        "import std/syncio\nwrite(stdout, \"hello, temen\\n\")\n",
    );
    let units: Vec<temen_leng::WholeModule> = mods
        .iter()
        .map(|(stem, src)| temen_leng::WholeModule { stem, src })
        .collect();
    let m = temen_leng::link_nim(&units, Edge::Caps, None, &[], temen_leng::Build::default())
        .unwrap_or_else(|e| panic!("bridge link: {e}"));
    let run = temen_run::run_powerbox(&m, &[]).unwrap_or_else(|e| panic!("run_powerbox: {e}"));
    assert_eq!(
        run.stdout, b"hello, temen\n",
        "real Nim printed via the standard powerbox"
    );
}

/// **#763 — the guest can read its own command line.** The synthesized powerbox `_start`
/// ([`temen_leng`'s `synth_start_unit`]) used to hand `main` a literal `argc = 0` and the fixed
/// empty `argv`/`envp` vectors, so *every* nim program on this route saw no arguments however the
/// host was invoked: nimony's `std/cmdline` reads the `cmdCount`/`cmdLine` globals the generated
/// `main` parks its parameters in, so `paramCount()` returned `-1` and `paramStr(i)` returned `""`.
/// That silently capped the route at argv-free programs — a real tool (`nifler2 parse in out`) does
/// nothing without one.
///
/// `_start` now parses the §3e args buffer the host seeds at `module_args_base` into real
/// `argv[]`/`envp[]` arrays. The gate is end-to-end through the standard powerbox: hand
/// `run_powerbox_cfg` an argv and assert the guest prints back what it was given, `argv[0]`
/// included. `getEnv` covers the `envp[]` half — the same walk (#1422) that must never see a NULL
/// vector pointer.
#[test]
fn nim_reads_its_argv_and_env_under_the_powerbox() {
    let Some(path) = toolchain_path() else {
        eprintln!("SKIP: nimony toolchain not found (set NIMONY_BIN/NIM_BIN or install on PATH)");
        return;
    };
    let mods = compile_to_leng(
        &path,
        "import std/syncio\nimport std/cmdline\nimport std/envvars\n\
         write(stdout, $paramCount())\n\
         for i in 0..paramCount():\n\x20 write(stdout, \"|\")\n\x20 write(stdout, paramStr(i))\n\
         write(stdout, \"|\")\nwrite(stdout, getEnv(\"TEMEN_ARGV_PROBE\"))\n",
    );
    let units: Vec<temen_leng::WholeModule> = mods
        .iter()
        .map(|(stem, src)| temen_leng::WholeModule { stem, src })
        .collect();
    let m = temen_leng::link_nim(&units, Edge::Caps, None, &[], temen_leng::Build::default())
        .unwrap_or_else(|e| panic!("bridge link: {e}"));
    let run = temen_run::run_powerbox_cfg(
        &m,
        &[],
        &[
            b"prog".as_slice(),
            b"parse".as_slice(),
            b"/in.nim".as_slice(),
        ],
        &[b"TEMEN_ARGV_PROBE=seen".as_slice()],
        temen_run::Limits::default(),
    )
    .unwrap_or_else(|e| panic!("run_powerbox_cfg: {e}"));
    // `paramCount()` is `argc - 1` (nim excludes `argv[0]`), and `paramStr(0)` is the program name.
    assert_eq!(
        String::from_utf8_lossy(&run.stdout),
        "2|prog|parse|/in.nim|seen",
        "the guest sees the argv and envp the host seeded"
    );
}

/// An argv-free run must stay exactly as it was: the host seeds no buffer, `_start` reads the zeroed
/// region back as `argc = envc = 0`, and builds the one-entry NULL-terminated vectors by the same
/// code path. This is why there is no second, no-args entry to keep in step (INVARIANTS #15).
#[test]
fn nim_with_no_argv_sees_an_empty_command_line() {
    let Some(path) = toolchain_path() else {
        eprintln!("SKIP: nimony toolchain not found (set NIMONY_BIN/NIM_BIN or install on PATH)");
        return;
    };
    let mods = compile_to_leng(
        &path,
        "import std/syncio\nimport std/cmdline\nwrite(stdout, $paramCount())\n",
    );
    let units: Vec<temen_leng::WholeModule> = mods
        .iter()
        .map(|(stem, src)| temen_leng::WholeModule { stem, src })
        .collect();
    let m = temen_leng::link_nim(&units, Edge::Caps, None, &[], temen_leng::Build::default())
        .unwrap_or_else(|e| panic!("bridge link: {e}"));
    let run = temen_run::run_powerbox(&m, &[]).unwrap_or_else(|e| panic!("run_powerbox: {e}"));
    assert_eq!(run.stdout, b"-1", "`argc = 0` ⇒ nim's `paramCount()` is -1");
}

/// **#1400 — a cross-module call widens narrow args to the callee's param type.** `std/strutils`
/// (like `std/unicode` and `std/times`) has a proc that passes a narrow (`i32`) result to a
/// cross-module callee whose real parameter is `int` (`i64`). Pre-fix, `call_import` derived the
/// import signature from the *argument* types and never coerced them, so the unwidened `i32`
/// surfaced only after the link as a verify `TypeMismatch` (the module fails to compile in the
/// browser). The linker now pools each proc's declared param types ([`export_proc_params`]) and
/// `call_import` coerces every scalar arg to its param type — exactly as the local `call_arg` path
/// already did — so the linked module verifies. A bare `import std/strutils` pulls in the offending
/// proc; the whole-program link + verify is the gate.
#[test]
fn nim_strutils_cross_module_arg_widths_verify() {
    let Some(path) = toolchain_path() else {
        eprintln!("SKIP: nimony toolchain not found (set NIMONY_BIN/NIM_BIN or install on PATH)");
        return;
    };
    let mods = compile_to_leng(&path, "import std/strutils\n");
    let units: Vec<temen_leng::WholeModule> = mods
        .iter()
        .map(|(stem, src)| temen_leng::WholeModule { stem, src })
        .collect();
    let m = temen_leng::link_nim(&units, Edge::Caps, None, &[], temen_leng::Build::default())
        .unwrap_or_else(|e| panic!("bridge link: {e}"));
    temen_verify::verify_module(&m)
        .unwrap_or_else(|e| panic!("strutils linked module must verify (#1400): {e:?}"));
}

/// Compile `import std/<module>`, link it against the nim runtime, and verify — the shape both
/// cross-module width regressions ([`nim_json_cross_module_return_widths_verify`],
/// [`nim_frame_needing_module_init_verify`]) gate on. Skips cleanly without the toolchain.
fn link_verify_std_module(module: &str) {
    let Some(path) = toolchain_path() else {
        eprintln!("SKIP: nimony toolchain not found (set NIMONY_BIN/NIM_BIN or install on PATH)");
        return;
    };
    let mods = compile_to_leng(&path, &format!("import std/{module}\n"));
    let units: Vec<temen_leng::WholeModule> = mods
        .iter()
        .map(|(stem, src)| temen_leng::WholeModule { stem, src })
        .collect();
    let m = temen_leng::link_nim(&units, Edge::Caps, None, &[], temen_leng::Build::default())
        .unwrap_or_else(|e| panic!("bridge link `{module}`: {e}"));
    temen_verify::verify_module(&m)
        .unwrap_or_else(|e| panic!("`{module}` linked module must verify: {e:?}"));
}

/// **#1498 — an *aggregate-returning* cross-module call coerces its args too.** `std/nifreader`'s
/// `openFromBuffer` calls `std/vfs`'s `initBlob`, which returns a `VfsBlob` (so it is an **sret**
/// callee) and whose last param is a defaulted `cleanup: proc {.nimcall.}` — an `i32` funcref. hexer
/// expands the default to a bare `(nil)`, which lowers as a pointer-width `i64` null.
///
/// #1400 taught the non-sret import path to coerce each arg to the callee's declared param type, but
/// the sret path was a **separate copy of the same loop** and never got it, so this `i64` reached the
/// `i32` param and the module failed to verify post-link with
/// `TypeMismatch { expected: I32, found: I64 }`. Both paths now share one `marshal_import_arg`.
///
/// `macros` and `nifply` are the two stdlib modules that reach this call; both were invisible until
/// #1490 fixed the sweep's module list, and both are gated here.
#[test]
fn nim_sret_cross_module_arg_widths_verify() {
    link_verify_std_module("macros");
    link_verify_std_module("nifply");
}

/// **#1404 — a cross-module call widens its result to the callee's real return type.** `std/json`'s
/// `getTok` calls `system.equalStrings`, which returns `bool` (`i32`), and uses the result in an
/// `i64` comparison. Pre-fix, `call_import` declared the import's *return* from the call site's
/// expected type (`i64`), but the linker binds the import to the real proc by name without
/// reconciling the return width — so after the link a narrow (`i32`) result sat in a wide (`i64`)
/// slot and the module failed to verify (`TypeMismatch`). The linker now pools each proc's real
/// return type ([`export_proc_params`]) and `call_import` declares the import with it and coerces the
/// result to the call site's expected type — the return-side twin of the #1400 arg fix.
#[test]
fn nim_json_cross_module_return_widths_verify() {
    link_verify_std_module("json");
}

/// **#1405 — a frame-needing module-init is pooled so cross-module init calls pass its `$sp`.** A
/// module whose top-level code uses a cross-module aggregate (`std/md5`, `std/monotimes`) compiles
/// its `ini` proc frame-needing (a hidden leading `$sp`), and `std/editdistance` calls a
/// frame-needing `unicode.size`. Pre-fix, the linker's frame fixpoint pre-scan
/// ([`proc_frame_nodes`]) ran without the pooled cross-module type layouts, so `proc_needs_frame`
/// under-reported the frame — the callee was emitted with a `$sp` the caller never passed
/// (`CallArgCountMismatch`). The pre-scan now imports the pooled types, exactly as the real
/// translation does, so its frame-need matches and the `$sp` is threaded.
#[test]
fn nim_frame_needing_module_init_verify() {
    link_verify_std_module("md5");
    link_verify_std_module("monotimes");
    link_verify_std_module("editdistance");
}

/// **#1054 — the nim→powerbox link is unit-order-independent.** A program with a `LongString` const
/// (a string literal ≥ 8 bytes, past hexer's small-string optimization) linked against the nim
/// runtime must print the same correct bytes **no matter what order the whole units are linked in**.
/// This exercises [`temen_leng::link_whole_powerbox_manifest`] *directly* (no `system`-first
/// reorder), so it pins the real fix — the guest heap seed in the synthesized `_start`
/// ([`temen_leng`]'s `synth_start_unit`), which places the allocator arena above all placed data.
/// Pre-fix, the arena started at 0 and overlapped static data: a heap allocation could reuse the
/// address of the program's `"the Temen"` const, and `add`/realloc then scribbled its length so
/// `write` dumped ~4 KiB of stray bytes — but *only* for orders that placed the const where an
/// allocation landed, which is why it looked like the linker was order-sensitive (it is not).
#[test]
fn nim_powerbox_link_is_unit_order_independent() {
    let Some(path) = toolchain_path() else {
        eprintln!("SKIP: nimony toolchain not found (set NIMONY_BIN/NIM_BIN or install on PATH)");
        return;
    };
    let mods = compile_to_leng(
        &path,
        "import std/syncio\n\nproc greet(name: string): string =\n  \"hello, \" & name & \"\\n\"\n\nwrite(stdout, greet(\"Nim\"))\nwrite(stdout, greet(\"the Temen\"))\n",
    );
    let units: Vec<temen_leng::WholeModule> = mods
        .iter()
        .map(|(stem, src)| temen_leng::WholeModule { stem, src })
        .collect();
    // The runtime ([compute shim, syscall adapter]) is order-independent — build it once.
    let runtime = temen_leng::nim_runtime(&units, Edge::Caps).expect("build nim runtime");
    let expected: &[u8] = b"hello, Nim\nhello, the Temen\n";

    // Cover both extremes and a reversal: `system`-first (the previously-working order),
    // `system`-last (the previously-corrupting order), and the collected order reversed.
    let n = units.len();
    let sys_first = {
        let mut v: Vec<usize> = (0..n).collect();
        v.sort_by_key(|&i| !units[i].stem.starts_with("sysv"));
        v
    };
    let sys_last = {
        let mut v: Vec<usize> = (0..n).collect();
        v.sort_by_key(|&i| units[i].stem.starts_with("sysv"));
        v
    };
    let reversed: Vec<usize> = (0..n).rev().collect();

    for order in [&sys_first, &sys_last, &reversed] {
        let ordered: Vec<temen_leng::WholeModule> = order
            .iter()
            .map(|&i| temen_leng::WholeModule {
                stem: units[i].stem,
                src: units[i].src,
            })
            .collect();
        let m = temen_leng::link_whole_powerbox_manifest(&ordered, runtime.clone())
            .unwrap_or_else(|e| panic!("link (order {order:?}): {e}"));
        temen_verify::verify_module(&m)
            .unwrap_or_else(|e| panic!("verify (order {order:?}): {e:?}"));
        let run = temen_run::run_powerbox(&m, &[])
            .unwrap_or_else(|e| panic!("run_powerbox (order {order:?}): {e}"));
        assert_eq!(
            run.stdout, expected,
            "stdout must be correct for unit order {order:?} (heap must not overlap static data)"
        );
    }
}

/// A nim program is a set of modules, so the nim link orders them itself ([`temen_leng::link_nim`],
/// on either edge): the same set links to the same module whichever order a caller lists it in. That
/// is what lets the host's link of a program be held, byte for byte, to the one `temen-link` wrote
/// in-guest from a build plan.
#[test]
fn a_nim_program_links_to_the_same_module_in_any_order() {
    let Some(path) = toolchain_path() else {
        eprintln!("SKIP: nimony toolchain not found (set NIMONY_BIN/NIM_BIN or install on PATH)");
        return;
    };
    let mods = compile_to_leng(&path, "import std/syncio\nwrite(stdout, \"in order\\n\")\n");
    assert!(mods.len() > 2, "a program of several modules");
    let units = |reverse: bool| -> Vec<temen_leng::WholeModule> {
        let mut u: Vec<temen_leng::WholeModule> = mods
            .iter()
            .map(|(stem, src)| temen_leng::WholeModule { stem, src })
            .collect();
        if reverse {
            u.reverse();
        }
        u
    };
    let posix = |reverse| {
        temen_leng::link_nim(
            &units(reverse),
            Edge::Posix(px_vtable()),
            None,
            &[],
            temen_leng::Build::default(),
        )
    };
    assert!(
        posix(false).expect("link") == posix(true).expect("link"),
        "the POSIX edge: the order the modules were listed in changed the module"
    );
    let caps = |reverse| {
        temen_leng::link_nim(
            &units(reverse),
            Edge::Caps,
            None,
            &[],
            temen_leng::Build::default(),
        )
    };
    assert!(
        caps(false).expect("link") == caps(true).expect("link"),
        "the capability edge: the order the modules were listed in changed the module"
    );
}

/// A nim program's heap **grows past its window**: a request past the committed top commits the
/// reserved tail through the core's `vm_map`, as the C on-ramp's allocator does, so a program's heap
/// is not bounded by the size its link gave the window — a compiler's depends on its input (#763:
/// nimsem ran out semchecking its own largest module). The program allocates more than its whole
/// window, on every engine, through both runtimes.
///
/// Linked with the guest libc, as a real program is: the libc's own heap layer imports the same
/// memory ops, and a stub standing in for them captured the heap's `vm_map`, answering success over
/// pages that were never committed — nimsem then faulted past its window instead of growing.
#[test]
fn a_nim_programs_heap_grows_past_its_window() {
    let Some(path) = toolchain_path() else {
        eprintln!("SKIP: nimony toolchain not found (set NIMONY_BIN/NIM_BIN or install on PATH)");
        return;
    };
    let Some(libc) = guest_libc() else {
        eprintln!("SKIP: browser/web/assets/pg_libc.temeno absent");
        return;
    };
    const N: u64 = 3_000_000;
    let mods = compile_to_leng(
        &path,
        "import std/syncio\n\
         var s = newSeq[int](3_000_000)\n\
         s[2_999_999] = 7\n\
         write(stdout, \"grew:\" & $(s.len + s[2_999_999]) & \"\\n\")\n",
    );
    let units: Vec<temen_leng::WholeModule> = mods
        .iter()
        .map(|(stem, src)| temen_leng::WholeModule { stem, src })
        .collect();
    let want = format!("grew:{}\n", N + 7);

    let posix = temen_leng::link_nim(
        &units,
        Edge::Posix(px_vtable()),
        Some(&libc),
        &[],
        temen_leng::Build::default(),
    )
    .expect("link");
    let window = 1u64 << posix.memory.expect("a window").size_log2;
    assert!(
        window < N * 8,
        "the seq ({} MiB) must not fit the window ({} MiB), or nothing grows",
        (N * 8) >> 20,
        window >> 20
    );
    for backend in [temen_run::Backend::Bytecode, temen_run::Backend::Jit] {
        let out = run_io_capture(&posix, backend, &[], &[]).stdout();
        assert_eq!(
            String::from_utf8_lossy(&out),
            want,
            "POSIX runtime on {backend:?}"
        );
    }

    let powerbox = temen_leng::link_nim(
        &units,
        Edge::Caps,
        Some(&libc),
        &[],
        temen_leng::Build::default(),
    )
    .expect("link");
    let run = temen_run::run_powerbox(&powerbox, &[]).expect("run the powerbox program");
    assert_eq!(
        String::from_utf8_lossy(&run.stdout),
        want,
        "powerbox runtime"
    );
}

/// A NIF file is bytes, not UTF-8 text: nimony writes a `char` literal at or above `0x80` as a lone
/// raw byte, and such bytes in a string raw too. Read through [`temen_leng::nif_text`] each keeps
/// its value — decoded lossily, `'\xff'` read as U+FFFD (65533), matched no `char`, and the string's
/// bytes became replacement characters, which nimony's own `expreval` and nifler2's BOM check hit.
#[test]
fn a_nim_programs_high_byte_literals_keep_their_bytes() {
    let Some(path) = toolchain_path() else {
        eprintln!("SKIP: nimony toolchain not found (set NIMONY_BIN/NIM_BIN or install on PATH)");
        return;
    };
    let m = link_posix_program(
        &path,
        "import std/syncio\n\
         let s = \"\\xff\\xefz\"\n\
         var n = 0\n\
         for ch in s:\n\
         \x20 if ch == '\\xff': n += 1\n\
         \x20 if ch == '\\xef': n += 10\n\
         write(stdout, \"high:\" & $n & \"|\" & $s.len & \"\\n\")\n",
    );
    for backend in [temen_run::Backend::Bytecode, temen_run::Backend::Jit] {
        let out = run_io_capture(&m, backend, &[], &[]).stdout();
        assert_eq!(String::from_utf8_lossy(&out), "high:11|3\n", "{backend:?}");
    }
}

/// #1060: the guest heap words are baked into the linked powerbox module's data image with the
/// **break** just above the data stack and the **ceiling** at the real window top (`1 << size_log2`),
/// so the heap spans the whole mapped window before it grows into the reserved tail — independent
/// of any runtime unit's `memory N` declaration.
#[test]
fn nim_powerbox_seeds_heap_words_to_window_top() {
    let Some(path) = toolchain_path() else {
        eprintln!("SKIP: nimony toolchain not found (set NIMONY_BIN/NIM_BIN or install on PATH)");
        return;
    };
    let mods = compile_to_leng(
        &path,
        "import std/syncio\nwrite(stdout, \"the Temen is here\\n\")\n",
    );
    let units: Vec<temen_leng::WholeModule> = mods
        .iter()
        .map(|(stem, src)| temen_leng::WholeModule { stem, src })
        .collect();
    let m = temen_leng::link_nim(&units, Edge::Caps, None, &[], temen_leng::Build::default())
        .unwrap_or_else(|e| panic!("link: {e}"));

    // Read an 8-byte little-endian word from the linked data image at window offset `off`.
    let read_word = |off: u64| -> u64 {
        let seg = m
            .data
            .iter()
            .find(|d| d.offset <= off && off + 8 <= d.offset + d.bytes.len() as u64)
            .unwrap_or_else(|| panic!("no data segment covers window offset {off:#x}"));
        let lo = (off - seg.offset) as usize;
        u64::from_le_bytes(seg.bytes[lo..lo + 8].try_into().unwrap())
    };

    let win = 1u64 << m.memory.expect("powerbox module has a window").size_log2;
    // #964/#1094: the link bakes the heap words one guard up, in the guard's scratch page — read them
    // at `scratch + POWERBOX_HEAP_BRK`/`TOP` (the DAP convention). The guard is unconditional now.
    let scratch = temen_ir::module_null_guard();
    let brk = read_word(scratch + temen_ir::POWERBOX_HEAP_BRK);
    let top = read_word(scratch + temen_ir::POWERBOX_HEAP_TOP);
    let entry_sp = temen_ir::powerbox_entry_sp(&m);

    // Without the retired in-window shadow arena (#3319), the heap starts directly above the data
    // stack reserve (`entry_sp + POWERBOX_STACK_RESERVE`).
    assert_eq!(
        brk,
        entry_sp + temen_ir::POWERBOX_STACK_RESERVE,
        "heap break seeded just above the data stack"
    );
    assert_eq!(top, win, "heap ceiling seeded to the mapped window top");
    assert!(
        top > brk,
        "the heap spans a non-empty region [{brk:#x}, {top:#x})"
    );
}

/// Manifest-link `mods` (retaining `write`/`read`/`_exit`/… as bindable imports), then run the
/// `exportc` `main` on **both engines** with `sysWrite` bound to a stdout capture and the other
/// syscall leaves stubbed, asserting the two capture the same bytes (§9 interp/JIT parity on the
/// syscall seam). `main` is `($sp, argc, argv, envp) -> cint`, so it receives a data-stack base
/// above the globals; argc/argv/envp are zero (this program reads none). Returns the captured
/// stdout bytes.
fn run_io_program(mods: &[(String, String)]) -> Vec<u8> {
    // Bind the pure-compute bottom edge to the shim (as `link_with_runtime`), but via the *manifest*
    // link so the raw-syscall leaves survive as host-bound imports rather than fail-closing.
    let mut ordered: Vec<&(String, String)> = mods.iter().collect();
    ordered.sort_by_key(|(stem, _)| stem.starts_with("sysv"));
    let units: Vec<temen_leng::WholeModule> = ordered
        .iter()
        .map(|(stem, src)| temen_leng::WholeModule { stem, src })
        .collect();
    // The **POSIX edge**: the true syscalls go to the personality's own ops, bound by name below. It
    // is the same runtime the file-I/O and nifler2 routes take — one route through this bottom edge,
    // whether the program prints or also opens files.
    // Link with a synthesized **powerbox `_start`** at function 0: it reads the post-link data-stack
    // base (`data.top` → `powerbox_entry_sp`, page-aligned above the globals) and calls the C-shaped
    // `main($sp, argc, argv, envp)` with `argc/argv/envp = 0` — a real powerbox entry, not a
    // hand-provided `$sp`. Injecting `_start` as a first link unit (rather than prepending it after
    // the link) keeps the program's `data.funcref` gvar initializers valid — the funcref-carrying
    // at-exit flush this very program registers would otherwise dispatch through a stale, off-by-one
    // index.
    let m = temen_leng::link_nim(
        &units,
        Edge::Posix(px_vtable()),
        None,
        &[],
        temen_leng::Build::default(),
    )
    .unwrap_or_else(|e| panic!("powerbox manifest link: {e}"));
    temen_verify::verify_module(&m).unwrap_or_else(|e| panic!("verify: {e:?}"));
    // The merged module carries the §3e powerbox entry shape: a paramless `_start` at function 0
    // exported by name — exactly what `run_powerbox`/`instantiate` bind manifest slots against.
    assert!(
        temen_run::is_named_powerbox_entry(&m),
        "linked module is a powerbox entry (paramless func-0 `_start`)"
    );

    // Instantiate the manifest module through the reference embedding and run `_start` on both
    // engines under the **POSIX personality** — the raw-syscall leaves (`sysWrite.0.` …) bind by name
    // to `temen_posix`'s `write`/`read`/`open`/`close`/`lseek` ops, whose `write(fd, buf, n)` ABI is the
    // exact nimony bottom edge. This is the real load-a-manifest-module, host-grants-the-caps path
    // (`instantiate_with_imports` → `Instance::run`), not a hand-wired host-binding harness. Each
    // engine gets its own fresh personality (separate fd table + stdout buffer); a divergence in the
    // two captured streams is a real engine bug on the W3 syscall seam.
    let interp_out = run_io_capture(&m, temen_run::Backend::Bytecode, &[], &[]).stdout();
    let jit_out = run_io_capture(&m, temen_run::Backend::Jit, &[], &[]).stdout();
    assert_eq!(
        interp_out, jit_out,
        "§9 interp/JIT parity on the POSIX syscall I/O seam"
    );
    interp_out
}

/// The personality's published op vocabulary, for [`Edge::Posix`] — which forwards every POSIX leaf to
/// these names, so a linked program imports nothing else (#1668).
fn px_vtable() -> temen_leng::PersonalityVtable<'static> {
    static V: std::sync::OnceLock<(Vec<String>, Vec<temen_ir::FuncType>)> =
        std::sync::OnceLock::new();
    let v = V.get_or_init(temen_posix::cap_vtable);
    (&v.0, &v.1)
}
/// Run the linked I/O program on `backend` the way every no-C driver runs one: through
/// [`temen_run::nim_noc_run`], over a fresh **POSIX personality** its imports bind to (the
/// personality's own ops, and the core's memory ops to the program's window), with `argv`. Returns
/// the personality itself, so the caller reads back whatever it cares about — the bytes the guest
/// `write`-to-fd-1'd (`Posix::stdout`), or a file it wrote to the memfs. `seed` stages the memfs
/// before `_start` (the files the guest will `open`). The program's heap is its own runtime shim's
/// (which grows the window with `vm_map`), so the personality's heap arena is unused and passed
/// empty. `nim_noc_run` runs the engine asked for or refuses: a module the bytecode engine does not
/// admit fails here, where `Instance::run` handed it to the tree-walker in silence.
fn run_io_capture(
    m: &Module,
    backend: temen_run::Backend,
    argv: &[&str],
    seed: &[(&str, &[u8])],
) -> temen_posix::Posix {
    let posix = temen_posix::Posix::new_runtime(0, 0, Vec::new());
    for (path, bytes) in seed {
        posix.write_file(path, bytes);
    }
    let argv: Vec<String> = argv.iter().map(|a| a.to_string()).collect();
    if let Err(e) = temen_run::nim_noc_run(
        m.clone(),
        &posix,
        &argv,
        &temen_run::ExecGrants::default(),
        backend,
        None,
        None,
    ) {
        // A guest that wrote before it died names its own problem — the plain `?` dropped that with
        // the personality. Print what it managed to say, then fail.
        let out = posix.stdout();
        if !out.is_empty() {
            eprintln!(
                "  guest stdout before the trap: {:?}",
                elide(&String::from_utf8_lossy(&out))
            );
        }
        panic!("run `_start` on {backend:?}: {e}");
    }
    posix
}

/// Richer end-to-end I/O over the same chain — output that actually *formats*, exercising the
/// cross-module sret `$`(int)→string conversion and the `$sp`-carrying funcref ABI (the at-exit
/// flush) on top of W1/W2/W3: an `$`-formatted integer, a loop emitting one conversion per iteration,
/// and a `writeLine` pair. Same manifest-link + `sysWrite`-capture harness as the hello case.
#[test]
fn real_formatted_output_runs_end_to_end() {
    let Some(path) = toolchain_path() else {
        eprintln!("SKIP: nimony toolchain not found (set NIMONY_BIN/NIM_BIN or install on PATH)");
        return;
    };
    assert_eq!(
        run_io_program(&compile_to_leng(
            &path,
            "import std/syncio\nwrite(stdout, $(20 + 22))\n"
        )),
        b"42",
        "`$`(int)->string then write"
    );
    assert_eq!(
        run_io_program(&compile_to_leng(
            &path,
            "import std/syncio\nfor i in 0..2: write(stdout, $i)\n"
        )),
        b"012",
        "loop with a per-iteration `$` conversion"
    );
    assert_eq!(
        run_io_program(&compile_to_leng(
            &path,
            "import std/syncio\nwriteLine(stdout, \"line one\")\nwriteLine(stdout, \"line two\")\n"
        )),
        b"line one\nline two\n",
        "two writeLine calls"
    );
}

// -------------------------------------------------------------------------------------------------
// Run-correctness of covered stdlib modules (#1382). Verify-passing is necessary but not sufficient:
// a wrong-sign width conversion or a mis-threaded frame would verify yet compute the wrong bytes.
// These compile a program exercising real ops of a covered module, run it on **both engines** (§9
// interp/JIT parity, enforced inside `run_io_program`), and diff the output against the oracle
// captured from the native nimony toolchain — a true differential test of the leng codegen.
//
// Scope: the pure-compute containers/integer modules run today. The formatting/parsing modules
// (strutils/json/unicode/…) additionally need libc `c_snprintf`/`c_strtod`, math needs the libm
// transcendentals, and times/monotimes need clock syscalls — none yet provided by the runtime shim
// (tracked separately). Those modules `link`+`verify` (their own tests); running them waits on the
// runtime-provider work.
// -------------------------------------------------------------------------------------------------

// -------------------------------------------------------------------------------------------------
// Runtime providers (#1422): programs that need the **prebuilt guest libc**. `snprintf` (nim's
// `formatBiggestFloat`), `strtod`, and the libm transcendentals are far too large to hand-write as
// Temen text, so the nim link links the same guest-C libc the chibicc playground card uses
// (`browser/web/assets/pg_libc.temeno`, built by `genlibc`). Each test diffs the program's real
// output against the oracle captured from the native nimony toolchain.
// -------------------------------------------------------------------------------------------------

/// A nim program's whole capability manifest on the capability edge, sorted: its exit, its three
/// streams, and the core's memory ops its heap grows the window with (`vm_map_any`, `vm_page_size`).
const CAPS_MANIFEST: [&str; 6] = [
    "exit",
    "stderr",
    "stream_read",
    "stream_write",
    "vm_map_any",
    "vm_page_size",
];

/// **#2294: real Nim links a C library unit beside the libc**, on both edges and every engine. The
/// library is written as the on-ramp translates C, every function taking `$sp` first:
///
/// - `lib_twice(x)` doubles `x` in memory the program's allocator serves: it calls back into two
///   `exportc` procs, `host_alloc` and `host_free`, the way unir's C ABI takes its heap from the
///   program (`unir_host_alloc`/`unir_host_free`).
/// - `lib_say(s, n)` writes through `stream_write`, a capability the libc imports too. On the
///   capability edge the manifest asks the host for it once, and on the POSIX edge it binds to the
///   edge's fd 1.
///
/// `c_library.rs` pins the same seam toolchain-free.
#[test]
fn a_nim_program_links_a_c_library() {
    let Some(path) = toolchain_path() else {
        eprintln!("SKIP: nimony toolchain not found (set NIMONY_BIN/NIM_BIN or install on PATH)");
        return;
    };
    let Some(libc) = guest_libc() else {
        eprintln!("SKIP: browser/web/assets/pg_libc.temeno absent");
        return;
    };
    const LIB: &str = "\
import 0 \"host_alloc\" (i64, i64, i64) -> (i64)
import 1 \"host_free\" (i64, i64, i64, i64) -> ()
import 2 \"stream_write\" (i64, i64) -> (i64)
export 0 func \"lib_twice\" 0
export 1 func \"lib_say\" 1

func (i64, i64) -> (i64) {
block 0 (v0: i64, v1: i64) {
  v2 = i64.const 8
  v3 = call.import 0 (v0, v2, v2)
  v4 = i64.add v1 v1
  i64.store v3 v4
  v5 = i64.load v3
  call.import 1 (v0, v3, v2, v2)
  return v5
  }
}

func (i64, i64, i64) -> (i64) {
block 0 (v0: i64, v1: i64, v2: i64) {
  v3 = call.import 2 (v1, v2)
  return v3
  }
}";
    let lib = temen_encode::encode_unit(&temen_text::parse_module(LIB).expect("parse the library"));
    let mods = compile_to_leng(
        &path,
        "import std/syncio\n\
         {.passL: \"-Wl,--unresolved-symbols=ignore-all\".}\n\
         proc lib_twice(x: int): int {.importc: \"lib_twice\".}\n\
         proc lib_say(s: cstring; n: int): int {.importc: \"lib_say\".}\n\
         proc host_alloc(size, align: uint): nil pointer {.exportc: \"host_alloc\".} =\n\
         \x20 alloc(int(size))\n\
         proc host_free(p: nil pointer; size, align: uint) {.exportc: \"host_free\".} =\n\
         \x20 dealloc(p)\n\
         discard lib_say(cstring(\"said\\n\"), 5)\n\
         write(stdout, \"twice:\" & $lib_twice(21) & \"\\n\")\n",
    );
    let units: Vec<temen_leng::WholeModule> = mods
        .iter()
        .map(|(stem, src)| temen_leng::WholeModule { stem, src })
        .collect();
    for (name, edge) in edges() {
        let m = temen_leng::link_nim(
            &units,
            edge,
            Some(&libc),
            &[&lib],
            temen_leng::Build::default(),
        )
        .unwrap_or_else(|e| panic!("{name}: link: {e}"));
        temen_verify::verify_module(&m).unwrap_or_else(|e| panic!("{name}: verify: {e:?}"));
        for engine in ENGINES {
            let ran = run_on_edge(&m, edge, &[], &[], engine)
                .unwrap_or_else(|e| panic!("{name} on {engine:?}: {e}"));
            assert_eq!(
                String::from_utf8_lossy(&ran.stdout),
                "said\ntwice:42\n",
                "{name} on {engine:?} ({:?})",
                ran.outcome
            );
        }
    }
}

/// The committed guest libc, or `None` when the asset is absent (the caller then skips).
fn guest_libc() -> Option<Vec<u8>> {
    std::fs::read("../../browser/web/assets/pg_libc.temeno").ok()
}

/// Compile `src`, link it against the guest libc, and run `_start` under the **standard powerbox**
/// (the same engine the browser's `temen_run_onramp` wraps), returning the bytes it wrote to stdout.
fn run_libc_program(src: &str) -> Option<Vec<u8>> {
    let path = toolchain_path()?;
    let libc = guest_libc()?;
    let mods = compile_to_leng(&path, src);
    let units: Vec<temen_leng::WholeModule> = mods
        .iter()
        .map(|(stem, src)| temen_leng::WholeModule { stem, src })
        .collect();
    let m = temen_leng::link_nim(
        &units,
        Edge::Caps,
        Some(&libc),
        &[],
        temen_leng::Build::default(),
    )
    .unwrap_or_else(|e| panic!("nim→powerbox link (with libc): {e}"));
    dump_module("libc_program", &m);
    temen_verify::verify_module(&m).unwrap_or_else(|e| panic!("verify: {e:?}"));
    // The guest libc's file layer resolves to stubs at link, and its streams and exit are the edge's,
    // so the program's manifest is what it is without the libc.
    let mut manifest: Vec<&str> = m.imports.iter().map(|i| i.name.as_str()).collect();
    manifest.sort_unstable();
    assert_eq!(
        manifest, CAPS_MANIFEST,
        "linking the guest libc must not widen the program's capability manifest"
    );
    let run = temen_run::run_powerbox(&m, &[]).unwrap_or_else(|e| panic!("run_powerbox: {e}"));
    Some(run.stdout)
}

/// **#1422 — `std/strutils` float formatting runs.** `formatBiggestFloat` calls C `snprintf` with
/// `%#.*g`/`%#.*e`/`%#.*f`; the guest libc serves it (varargs are clang-wasm-style on both sides, so
/// it binds with no shim). Output is diffed against the native-nimony oracle.
#[test]
fn real_strutils_float_formatting_runs() {
    let src = concat!(
        "import std/syncio\n",
        "import std/strutils\n",
        "write(stdout, formatFloat(3.14159, ffDecimal, 3))\n",
        "write(stdout, \"|\")\n",
        "write(stdout, formatFloat(2.5, ffScientific, 2))\n",
        "write(stdout, \"|\")\n",
        "write(stdout, formatFloat(1.0, ffDefault, -1))\n",
    );
    let Some(out) = run_libc_program(src) else {
        eprintln!("SKIP: nimony toolchain or guest libc asset absent");
        return;
    };
    assert_eq!(out, b"3.142|2.50e+00|1");
}

/// **#1422 — `std/parseutils` float parsing runs.** `parseBiggestFloat` falls back to C `strtod`
/// for anything its fast path won't take; the guest libc serves it. Diffed against the
/// native-nimony oracle (4 characters consumed, value 2.75).
#[test]
fn real_parseutils_strtod_runs() {
    let src = concat!(
        "import std/syncio\n",
        "import std/strutils\n",
        "import std/parseutils\n",
        "var f: BiggestFloat = 0.0\n",
        "let n = parseBiggestFloat(\"2.75xyz\", f)\n",
        "write(stdout, $n)\n",
        "write(stdout, \"|\")\n",
        "write(stdout, formatFloat(f, ffDecimal, 2))\n",
    );
    let Some(out) = run_libc_program(src) else {
        eprintln!("SKIP: nimony toolchain or guest libc asset absent");
        return;
    };
    assert_eq!(out, b"4|2.75");
}

/// **#1422 — `std/times` links and runs.** `times` (and `monotimes`) reach `std/posix`, whose
/// `clock_gettime`/`open`/`execve`/… leaves the compute shim now serves as fail-closed stubs — a
/// sandboxed program gets no ambient clock, filesystem or process table, so `clock_gettime` reports a
/// deterministic zero timespec. Before, those leaves were unbound and the program refused to start.
#[test]
fn real_times_module_runs() {
    let src = "import std/syncio\nimport std/times\nwrite(stdout, \"times ok\")\n";
    let Some(out) = run_libc_program(src) else {
        eprintln!("SKIP: nimony toolchain or guest libc asset absent");
        return;
    };
    assert_eq!(out, b"times ok");
}

/// **#1422 — `std/math` transcendentals run.** nim imports each as a `float64`/`float32` pair
/// (`sin`/`sinf`), and the guest libc now carries both, plus the hyperbolics built on `exp`/`log`/
/// `sqrt`. Values are printed through `formatFloat`, so this covers the libm *and* `snprintf` paths.
#[test]
fn real_math_transcendentals_run() {
    let src = concat!(
        "import std/syncio\n",
        "import std/strutils\n",
        "import std/math\n",
        "write(stdout, formatFloat(sin(0.5), ffDecimal, 6))\n",
        "write(stdout, \"|\")\n",
        "write(stdout, formatFloat(cos(0.5), ffDecimal, 6))\n",
        "write(stdout, \"|\")\n",
        "write(stdout, formatFloat(tanh(1.0), ffDecimal, 6))\n",
        "write(stdout, \"|\")\n",
        "write(stdout, formatFloat(arctan(1.0), ffDecimal, 6))\n",
        "write(stdout, \"|\")\n",
        "write(stdout, formatFloat(sinh(1.0), ffDecimal, 6))\n",
    );
    let Some(out) = run_libc_program(src) else {
        eprintln!("SKIP: nimony toolchain or guest libc asset absent");
        return;
    };
    assert_eq!(out, b"0.479426|0.877583|0.761594|0.785398|1.175201");
}

#[test]
fn real_tables_ops_run_correctly() {
    let Some(path) = toolchain_path() else {
        eprintln!("SKIP: nimony toolchain not found (set NIMONY_BIN/NIM_BIN or install on PATH)");
        return;
    };
    let src = concat!(
        "import std/syncio\n",
        "import std/tables\n",
        "var t = initTable[string, int]()\n",
        "t[\"a\"] = 2\n",
        "t[\"b\"] = 40\n",
        "write(stdout, $t.getOrDefault(\"a\"))\n",
        "write(stdout, \"|\")\n",
        "write(stdout, $(t.getOrDefault(\"a\") + t.getOrDefault(\"b\")))\n",
        "write(stdout, \"|\")\n",
        "write(stdout, $t.len)\n",
        "write(stdout, \"|\")\n",
        "write(stdout, $(\"b\" in t))\n",
        "write(stdout, \"|\")\n",
        "write(stdout, $(\"z\" in t))\n",
    );
    assert_eq!(
        run_io_program(&compile_to_leng(&path, src)),
        b"2|42|2|true|false",
        "tables ops match the native-nimony oracle on both engines"
    );
}

#[test]
fn real_sets_ops_run_correctly() {
    let Some(path) = toolchain_path() else {
        eprintln!("SKIP: nimony toolchain not found (set NIMONY_BIN/NIM_BIN or install on PATH)");
        return;
    };
    let src = concat!(
        "import std/syncio\n",
        "import std/sets\n",
        "var s = initHashSet[int]()\n",
        "s.incl(3)\n",
        "s.incl(7)\n",
        "s.incl(3)\n",
        "write(stdout, $s.len)\n",
        "write(stdout, \"|\")\n",
        "write(stdout, $(7 in s))\n",
        "write(stdout, \"|\")\n",
        "write(stdout, $(4 in s))\n",
    );
    assert_eq!(
        run_io_program(&compile_to_leng(&path, src)),
        b"2|true|false",
        "sets ops match the native-nimony oracle on both engines"
    );
}

#[test]
fn real_bitops_ops_run_correctly() {
    let Some(path) = toolchain_path() else {
        eprintln!("SKIP: nimony toolchain not found (set NIMONY_BIN/NIM_BIN or install on PATH)");
        return;
    };
    let src = concat!(
        "import std/syncio\n",
        "import std/bitops\n",
        "write(stdout, $countSetBits(0xF0F0'u32))\n",
        "write(stdout, \"|\")\n",
        "write(stdout, $(0b1010 shl 2))\n",
    );
    assert_eq!(
        run_io_program(&compile_to_leng(&path, src)),
        b"8|40",
        "bitops ops match the native-nimony oracle on both engines"
    );
}

// ---------------------------------------------------------------------------------------------
// #760 W1 totality sweep (diagnostic, gated on NIM_SWEEP=1). Compiles a corpus of real Nim through
// the toolchain, links each program whole, and tallies the `Unsupported`/`Malformed` reasons —
// the ranked worklist for closing residual Leng totality to nimony scale. Not a CI gate.
// ---------------------------------------------------------------------------------------------

/// Like `compile_to_leng` but never panics: returns `Err(stderr)` if `nimony c` fails, so the sweep
/// can distinguish a frontend failure from a translator gap.
fn try_compile_to_leng(
    nim_path: &str,
    name: &str,
    source: &str,
) -> Result<Vec<(String, String)>, String> {
    let dir = std::env::temp_dir().join(format!("temen_nim_sweep_{}_{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
    std::fs::write(dir.join("prog.nim"), source).map_err(|e| e.to_string())?;
    let out = Command::new("nimony")
        .args(["c", "--isMain", "prog.nim"])
        .current_dir(&dir)
        .env("PATH", nim_path)
        .output()
        .map_err(|e| e.to_string())?;
    if !out.status.success() {
        let msg = String::from_utf8_lossy(&out.stderr).to_string();
        let _ = std::fs::remove_dir_all(&dir);
        return Err(format!(
            "nimony: {}",
            msg.lines().rev().take(3).collect::<Vec<_>>().join(" | ")
        ));
    }
    let mods = program_modules(&dir.join("nimcache"), "prog", "x");
    let _ = std::fs::remove_dir_all(&dir);
    Ok(mods)
}

/// Collapse a translator error message to a stable bucket key: strip backtick-quoted specifics and
/// parenthetical detail so `named type `foo.0.`` and `named type `bar.1.`` land in one bucket.
fn bucket(msg: &str) -> String {
    let mut out = String::new();
    let mut in_tick = false;
    for c in msg.chars() {
        match c {
            '`' => {
                in_tick = !in_tick;
                if in_tick {
                    out.push_str("`…`");
                }
            }
            _ if in_tick => {}
            '0'..='9' => out.push('#'),
            _ => out.push(c),
        }
    }
    out.split(" (").next().unwrap_or(&out).trim().to_string()
}

#[test]
fn totality_sweep_760() {
    if std::env::var("NIM_SWEEP").is_err() {
        eprintln!("SKIP totality_sweep_760 (set NIM_SWEEP=1 to run)");
        return;
    }
    let path = toolchain_path().expect("toolchain required for the sweep");
    // Corpus: nimony's own examples + a batch of feature-probe programs. Extendable via NIM_SWEEP_DIR
    // (a directory of .nim files, each compiled --isMain).
    let mut corpus: Vec<(String, String)> = Vec::new();
    if let Ok(dir) = std::env::var("NIM_SWEEP_DIR") {
        for e in std::fs::read_dir(&dir).expect("sweep dir").flatten() {
            let p = e.path();
            if p.extension().and_then(|s| s.to_str()) == Some("nim") {
                let name = p.file_stem().unwrap().to_string_lossy().to_string();
                corpus.push((name, std::fs::read_to_string(&p).unwrap()));
            }
        }
    }
    // Built-in feature probes (always run).
    for (n, s) in FEATURE_PROBES {
        corpus.push((n.to_string(), s.to_string()));
    }
    // Stdlib import-drivers: a program that `import`s each named module pulls it + its deps through
    // the toolchain, exercising the translator at real stdlib scale. Set NIM_SWEEP_STD=1 to include.
    if std::env::var("NIM_SWEEP_STD").is_ok() {
        for m in STD_MODULES {
            corpus.push((format!("std_{m}"), format!("import std/{m}\n")));
        }
    }

    use std::collections::BTreeMap;
    let mut buckets: BTreeMap<String, (usize, String)> = BTreeMap::new(); // key -> (count, example prog)
    let (mut ok, mut nim_fail, mut link_ok) = (0usize, 0usize, 0usize);
    let total = corpus.len();
    for (i, (name, src)) in corpus.iter().enumerate() {
        eprintln!("[{}/{total}] {name} …", i + 1);
        match try_compile_to_leng(&path, name, src) {
            Err(e) => {
                nim_fail += 1;
                eprintln!("[nimony-fail] {name}: {e}");
            }
            Ok(mods) => {
                let units: Vec<temen_leng::WholeModule> = mods
                    .iter()
                    .map(|(stem, src)| temen_leng::WholeModule { stem, src })
                    .collect();
                // Manifest link with an *empty* runtime: every unresolved bottom-edge leaf is retained
                // as a manifest import instead of fail-closing the link, so only genuine translator
                // `Unsupported` gaps (which surface during translate, before link) are reported — not
                // "no unit exports `write`" noise.
                match temen_leng::link_whole_with_runtime_manifest(&units, Vec::new()) {
                    Ok(_) => {
                        ok += 1;
                        link_ok += 1;
                    }
                    Err(err) => {
                        eprintln!("[gap] {name}: {err}");
                        let (kind, msg) = match &err {
                            temen_leng::LengError::Unsupported(m) => ("Unsupported", m.clone()),
                            temen_leng::LengError::Malformed(m) => ("Malformed", m.clone()),
                            temen_leng::LengError::Parse(m) => ("Parse", m.clone()),
                        };
                        let key = format!("[{kind}] {}", bucket(&msg));
                        let e = buckets.entry(key).or_insert((0, name.clone()));
                        e.0 += 1;
                    }
                }
            }
        }
    }
    let mut ranked: Vec<_> = buckets.into_iter().collect();
    ranked.sort_by_key(|b| std::cmp::Reverse(b.1 .0));
    eprintln!(
        "\n===== #760 totality sweep: {} programs, {ok} translated, {nim_fail} nimony-fail =====",
        corpus.len()
    );
    eprintln!("(link_ok={link_ok})");
    for (key, (count, example)) in &ranked {
        eprintln!("{count:>3}  {key}   (e.g. {example})");
    }
    eprintln!("===== end sweep =====\n");
}

/// **#1422 — `std/os` path handling runs.** The whole `os` module used to fail to *link*: its posix
/// bottom edge (`stat`/`getcwd`/`c_getenv`/`fork`/…) had no provider, so even the **pure** half —
/// string-only path manipulation that touches no filesystem at all — was unreachable. With the
/// fail-closed posix stubs it links, and the path helpers give byte-identical answers to native
/// nimony (they are pure string functions; nothing here consults a real filesystem).
#[test]
fn real_os_path_helpers_run() {
    let src = concat!(
        "import std/syncio\n",
        "import std/os\n",
        "\n",
        "let j = joinPath(\"a/b\", \"c.txt\")\n",
        "let p = parentDir(\"a/b/c.txt\")\n",
        "let f = extractFilename(\"a/b/c.txt\")\n",
        "let e = changeFileExt(\"a/b/c.txt\", \"nif\")\n",
        "write(stdout, j & \"|\" & p & \"|\" & f & \"|\" & e)\n",
    );
    let Some(out) = run_libc_program(src) else {
        eprintln!("SKIP real_os_path_helpers_run (no toolchain / libc asset)");
        return;
    };
    // Native `nimony c --run` prints exactly this.
    assert_eq!(
        String::from_utf8_lossy(&out),
        "a/b/c.txt|a/b|c.txt|a/b/c.nif"
    );
}

/// **#1422 — `std/strtabs` runs.** `strtabs` reaches the posix edge only through `os`'s environment
/// helpers; the table itself is pure. Previously unlinkable for that reason alone.
#[test]
fn real_strtabs_runs() {
    let src = concat!(
        "import std/syncio\n",
        "import std/strtabs\n",
        "\n",
        "var t = newStringTable(modeCaseSensitive)\n",
        "t[\"a\"] = \"1\"\n",
        "t[\"b\"] = \"2\"\n",
        "write(stdout, t.getOrDefault(\"a\") & \"|\" & t.getOrDefault(\"b\") & \"|\" & $t.len & \"|\" & $t.hasKey(\"c\"))\n",
    );
    let Some(out) = run_libc_program(src) else {
        eprintln!("SKIP real_strtabs_runs (no toolchain / libc asset)");
        return;
    };
    assert_eq!(String::from_utf8_lossy(&out), "1|2|2|false");
}

/// **#1422 — `std/envvars` runs, and the sandbox's empty environment is *indistinguishable* from a
/// host where the variable is simply unset.** `c_getenv` stubs to a null pointer, so `getEnv` yields
/// `""` and `existsEnv` yields `false` — byte-identical to native nimony for an unset name. The guest
/// is told "absent", never handed the host's environment.
#[test]
fn real_envvars_report_an_empty_environment() {
    let src = concat!(
        "import std/syncio\n",
        "import std/envvars\n",
        "\n",
        "write(stdout, \"[\" & getEnv(\"TEMEN_NO_SUCH_VAR_12345\") & \"]|\" & $existsEnv(\"TEMEN_NO_SUCH_VAR_12345\"))\n",
    );
    let Some(out) = run_libc_program(src) else {
        eprintln!("SKIP real_envvars_report_an_empty_environment (no toolchain / libc asset)");
        return;
    };
    assert_eq!(String::from_utf8_lossy(&out), "[]|false");
}

/// **The epoll trio is bound, and it reports failure.** `run_libc_program` asserts the program's
/// manifest is exactly [`CAPS_MANIFEST`], so this first of all pins that `epoll_create1`/`_ctl`/
/// `_wait` are no longer unbound leaves — the thing that kept `std/threadpool` and `std/parfor` from
/// linking at all.
///
/// It then *calls* all three, because "it linked" is the weaker claim: a leaf bound to the wrong
/// shim, or to one returning a plausible-looking 0, links exactly as cleanly. `-1|-1|-1` is the
/// contract — the facility is absent, and `epoll_wait` says so rather than answering "no events
/// ready" for an epoll set that was never created.
///
/// It calls them through `std/posix/epoll`, the declarations `std/threadpool` and `std/parfor` link
/// against. It used to declare its own, against `<sys/epoll.h>` and with `ptr int64` for the event
/// buffer, and GCC 14 and later reject that mismatched pointer, so `nimony c` failed.
#[test]
fn real_epoll_leaves_report_failure() {
    let src = concat!(
        "import std/syncio\n",
        "import std/posix/epoll\n",
        "\n",
        // `epoll_wait` takes a non-nil `ptr`, so both pointer-taking leaves get a real buffer. The
        // stubs never read it. `noinit`, as nimony's own epoll backend declares its buffer: the
        // event's union holds a `pointer`, which has no default.
        "var ev {.noinit.}: array[8, EpollEvent]\n",
        "let a = epoll_create1(0.cint)\n",
        "let b = epoll_ctl(0.cint, 1.cint, 2.cint, addr ev[0])\n",
        "let c = epoll_wait(0.cint, addr ev[0], 1.cint, 0.cint)\n",
        "write(stdout, $a & \"|\" & $b & \"|\" & $c)\n",
    );
    let Some(out) = run_libc_program(src) else {
        eprintln!("SKIP real_epoll_leaves_report_failure (no toolchain / libc asset)");
        return;
    };
    assert_eq!(String::from_utf8_lossy(&out), "-1|-1|-1");
}

/// **`std/threadpool` and `std/parfor` link and run.** Both were unlinkable for one reason only —
/// the three epoll leaves above had no provider — so nothing in either module was reachable, pure or
/// not. Importing them is the whole test: `run_libc_program` pins the manifest to
/// [`CAPS_MANIFEST`], and reaching the `write` proves module-level initialization did not trap on
/// the way. A pool that runs is [`nimonys_thread_tests_run_on_every_engine`]'s.
#[test]
fn real_threadpool_and_parfor_link_and_run() {
    for module in ["threadpool", "parfor"] {
        let src = format!("import std/syncio\nimport std/{module}\n\nwrite(stdout, \"ok\")\n");
        let Some(out) = run_libc_program(&src) else {
            eprintln!("SKIP real_threadpool_and_parfor_link_and_run (no toolchain / libc asset)");
            return;
        };
        assert_eq!(String::from_utf8_lossy(&out), "ok", "std/{module}");
    }
}

/// **`std/ioring` is blocked on an upstream declaration conflict**, and this pins the blocker so it
/// self-heals.
///
/// The module used to link and run (every descriptor call sits inside an explicit proc —
/// `initIoRing`, `listenTcp`, `submitRead` — so importing is safe and a program that opens a socket
/// gets -1). Under nimony v0.6.2 it cannot link, because **three stdlib modules declare the same C
/// `syscall` with different widths**:
///
/// - `std/posix/io_uring`: `proc syscall(arg: cint): cint {.importc: "syscall", varargs.}`
/// - `std/rawthreads`:     `proc syscall(arg: clong): clong {.varargs, importc: "syscall".}`
/// - `std/private/syslocks`: `proc syscall(number: clong): clong {.importc: "syscall", varargs.}`
///
/// `std/ioring` pulls in all three. On the C backend this is invisible — `<unistd.h>`'s prototype is
/// the one that matters and nim's `importc` just calls it — but in an object-link model the bottom
/// edge has one `syscall.0.` symbol, and after the varargs marshalling its shape is either
/// `(i32, i64) -> i32` or `(i64, i64) -> i64`. C's own prototype is `long syscall(long, ...)`, so
/// io_uring's is the inaccurate one.
///
/// Refusing is correct (#1524): picking a width would be the silent-widening this project made
/// fail-closed on purpose, and it is the kind of mismatch that reads a register the callee never
/// wrote. So this asserts the **blocker**, not a workaround — the moment upstream aligns the three
/// declarations the link succeeds, this test fails, and it goes back to asserting `"ok"`.
#[test]
fn real_ioring_blocked_on_conflicting_syscall_decls() {
    let Some(path) = toolchain_path() else {
        eprintln!("SKIP real_ioring_blocked_on_conflicting_syscall_decls (no toolchain)");
        return;
    };
    let mods = compile_to_leng(
        &path,
        "import std/syncio\nimport std/ioring\n\nwrite(stdout, \"ok\")\n",
    );
    let units: Vec<temen_leng::WholeModule> = mods
        .iter()
        .map(|(stem, src)| temen_leng::WholeModule { stem, src })
        .collect();
    let err = match temen_leng::link_nim(&units, Edge::Caps, guest_libc().as_deref(), &[], temen_leng::Build::default()) {
        Err(e) => e.to_string(),
        Ok(_) => panic!(
            "std/ioring now links — upstream aligned the three `syscall` declarations. Restore this \
             test to `run_libc_program` + assert_eq!(out, \"ok\")."
        ),
    };
    assert!(
        err.contains("syscall.0.") && err.contains("ImportShapeMismatch"),
        "expected the conflicting-`syscall` link refusal, got: {err}"
    );
}

/// **`htons` computes, it does not stub.** It rides in with `std/ioring`'s socket leaves but is not
/// one of them: it is a pure 16-bit byte swap a guest is perfectly entitled to perform, so binding it
/// to the -1 its neighbours return would silently hand `listenTcp` a wrong port rather than fail.
/// Values are checked against the swap itself — `80 -> 0x5000`, `0x1234 -> 0x3412` — so a regression
/// to a constant stub cannot pass.
#[test]
fn real_htons_byte_swaps() {
    let src = concat!(
        "import std/syncio\n",
        "\n",
        "proc htons(x: uint16): uint16 {.importc, header: \"<arpa/inet.h>\".}\n",
        "\n",
        "let a = htons(80\'u16)\n",
        "let b = htons(0x1234\'u16)\n",
        "let c = htons(0\'u16)\n",
        "write(stdout, $a & \"|\" & $b & \"|\" & $c)\n",
    );
    let Some(out) = run_libc_program(src) else {
        eprintln!("SKIP real_htons_byte_swaps (no toolchain / libc asset)");
        return;
    };
    assert_eq!(String::from_utf8_lossy(&out), "20480|13330|0");
}

/// **#1422 stage-3 runnability sweep.** The `#760` sweep above answers "does it *translate*?"; this
/// one answers "does it *run*?" — the question stage 3 is about. For every stdlib module in
/// [`discovered_std_modules`] it compiles a driver that imports the module, links it through the real
/// capability edge **with the guest libc**, checks the result verifies and asks for nothing
/// beyond [`CAPS_MANIFEST`], and then **runs it and requires the driver's "ok"**. A module
/// that links with an extra manifest entry has an unbound bottom-edge leaf and would fail to
/// instantiate in the playground; a module that links and then dies in its own start-up is no more
/// runnable, and only running it says so.
///
/// This is a **diagnostic, not a gate** — it drives the whole nimony toolchain once per module
/// (~20 minutes for the full list), so it is gated on `NIM_RUN_SWEEP=1` and stays out of CI. What
/// gates in CI is the handful of `real_*_runs` tests above: each one actually *runs* a program from
/// one of these modules and diffs the output against the native-nimony oracle, which is a stronger
/// claim than "it linked" and costs seconds. Run the sweep when you change the bottom edge, to see
/// what moved. `NIM_RUN_SWEEP_STRICT=1` narrows it to [`STD_MODULES`] and asserts instead of
/// reporting, for a bisect.
#[test]
fn runnability_sweep() {
    if std::env::var("NIM_RUN_SWEEP").is_err() {
        eprintln!("SKIP runnability_sweep (set NIM_RUN_SWEEP=1 to run)");
        return;
    }
    let Some(path) = toolchain_path() else {
        eprintln!("SKIP runnability_sweep (no nimony toolchain)");
        return;
    };
    let Some(libc) = guest_libc() else {
        eprintln!("SKIP runnability_sweep (no guest libc asset)");
        return;
    };
    let Some(stdlib) = nimony_stdlib_dir() else {
        eprintln!("SKIP runnability_sweep (cannot locate nimony lib/std)");
        return;
    };
    let strict = std::env::var("NIM_RUN_SWEEP_STRICT").is_ok();
    let all = discovered_std_modules(&stdlib);
    // A name in the green list that is not in `lib/std/` is a stale entry, not a passing module:
    // before #1490 seven of them sat in `STD_MODULES` and were silently counted as green because a
    // missing file fails at the nimony step and strict mode only asserted on `unrunnable`.
    let missing_green: Vec<&str> = STD_MODULES
        .iter()
        .copied()
        .filter(|m| !all.iter().any(|a| a == m))
        .collect();
    assert!(
        missing_green.is_empty(),
        "STD_MODULES names modules that are not in {stdlib:?}: {missing_green:?} \
         — remove them or fix the spelling; they are not green, they are absent"
    );
    let mut mods: Vec<&str> = if strict {
        STD_MODULES.to_vec()
    } else {
        all.iter().map(|s| s.as_str()).collect()
    };
    // `NIM_SWEEP_ONLY=a,b,c` narrows the run to a few modules. The full sweep drives the whole
    // toolchain once per module (~25 min); when you are chasing one bottom-edge change you want the
    // three modules it touches, not all of them.
    let only = std::env::var("NIM_SWEEP_ONLY").unwrap_or_default();
    if !only.is_empty() {
        let want: Vec<&str> = only
            .split(',')
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .collect();
        mods.retain(|m| want.contains(m));
        assert!(
            !mods.is_empty(),
            "NIM_SWEEP_ONLY={only:?} matched no module in {stdlib:?}"
        );
    }
    let mut runnable: Vec<&str> = Vec::new();
    let mut unrunnable: Vec<(&str, String)> = Vec::new();
    let mut nim_fail: Vec<(&str, String)> = Vec::new();
    for (i, m) in mods.iter().enumerate() {
        let m: &str = m;
        eprintln!("[{}/{}] std/{m} …", i + 1, mods.len());
        let src = format!("import std/syncio\nimport std/{m}\n\nwrite(stdout, \"ok\")\n");
        let leng = match try_compile_to_leng(&path, m, &src) {
            Ok(v) => v,
            Err(e) => {
                nim_fail.push((m, e));
                continue;
            }
        };
        let units: Vec<temen_leng::WholeModule> = leng
            .iter()
            .map(|(stem, src)| temen_leng::WholeModule { stem, src })
            .collect();
        match temen_leng::link_nim(
            &units,
            Edge::Caps,
            Some(&libc),
            &[],
            temen_leng::Build::default(),
        ) {
            Err(e) => unrunnable.push((m, format!("link: {e}"))),
            Ok(module) => match temen_verify::verify_module(&module) {
                Err(e) => unrunnable.push((m, format!("verify: {e:?}"))),
                Ok(()) => {
                    // Report each unbound leaf **with its signature**: the name alone says a
                    // provider is missing, the shape says what to write. Binding one means adding a
                    // shim func of exactly this type, so printing it here is the difference between
                    // "go read the nim source" and "write this func".
                    let extra: Vec<String> = module
                        .imports
                        .iter()
                        .filter(|i| !CAPS_MANIFEST.contains(&i.name.as_str()))
                        .map(|i| match i.shape {
                            temen_ir::ImportShape::Func(t) => match module.types.get(t as usize) {
                                Some(temen_ir::TypeEntry::Func(f)) => {
                                    format!("{} {:?} -> {:?}", i.name, f.params, f.results)
                                }
                                _ => format!("{} (bad type ref)", i.name),
                            },
                            _ => format!("{} (grouped)", i.name),
                        })
                        .collect();
                    if !extra.is_empty() {
                        unrunnable.push((m, format!("unbound leaves: {}", extra.join(", "))));
                    } else {
                        // **Then actually run it.** Linking with no extra manifest entry says the
                        // bottom edge is covered; it does not say the module survives its own
                        // start-up. `std/encodings` is the case in point: its `Dl.…` global is
                        // initialized by a `nimLoadLibrary` call chain ending in `nimDynlibCheck`,
                        // which `die(1)`s when the handle is nil — and the `dlopen` stub always
                        // returns nil. The moment leng can lower a call-initialized global,
                        // `encodings` would link cleanly and abort on every run, and a sweep that
                        // stopped at the manifest would report it green. Running the driver and
                        // requiring its "ok" closes that gap for every module at once.
                        match temen_run::run_powerbox(&module, &[]) {
                            Err(e) => unrunnable.push((m, format!("run: {e}"))),
                            Ok(run) if run.stdout != b"ok" => unrunnable.push((
                                m,
                                format!(
                                    "ran but printed {:?}",
                                    String::from_utf8_lossy(&run.stdout)
                                ),
                            )),
                            Ok(_) => runnable.push(m),
                        }
                    }
                }
            },
        }
    }
    eprintln!(
        "\n===== #1422 runnability sweep: {} runnable / {} unrunnable / {} nimony-fail =====",
        runnable.len(),
        unrunnable.len(),
        nim_fail.len()
    );
    for (m, why) in &nim_fail {
        eprintln!("  [nimony] std/{m}: {why}");
    }
    for (m, why) in &unrunnable {
        eprintln!("  [unrunnable] std/{m}: {why}");
    }
    eprintln!("  runnable: {}", runnable.join(" "));
    eprintln!("===== end runnability sweep =====\n");
    if !STD_EXCLUDED.is_empty() {
        eprintln!(
            "  excluded: {}",
            STD_EXCLUDED
                .iter()
                .map(|(n, why)| format!("{n} ({why})"))
                .collect::<Vec<_>>()
                .join(", ")
        );
    }
    if strict {
        // Both buckets are failures for a module we claim to hold green: `unrunnable` means it
        // links but cannot run, `nim_fail` means the toolchain rejected it. Before #1490 only the
        // first was asserted, so a green-list entry that stopped resolving passed silently.
        assert!(
            unrunnable.is_empty(),
            "modules that compile but cannot run: {unrunnable:?}"
        );
        assert!(
            nim_fail.is_empty(),
            "green-list modules the nimony toolchain rejected: {nim_fail:?}"
        );
    }
}

/// Feature-probe programs — one construct family each, to surface translator gaps without needing a
/// whole stdlib module. Kept small and self-contained.
const FEATURE_PROBES: &[(&str, &str)] = &[
    ("echo_int", "echo 42\n"),
    ("string_concat", "import std/syncio\nlet s = \"a\" & \"b\"\nwrite(stdout, s)\n"),
    ("seq_map", "import std/syncio\nvar s = @[1,2,3]\nvar t = 0\nfor x in s: t += x\nwrite(stdout, $t)\n"),
    ("object_variant", "type K = enum ka, kb\ntype N = object\n  case k: K\n  of ka: a: int\n  of kb: b: int\nvar n = N(k: ka, a: 5)\n"),
    ("closure", "proc mk(): proc(): int =\n  var c = 0\n  result = proc(): int =\n    c += 1\n    c\nlet f = mk()\ndiscard f()\n"),
    ("exceptions", "import std/syncio\ntry:\n  raise newException(ValueError, \"x\")\nexcept ValueError:\n  write(stdout, \"caught\")\n"),
    ("generic_proc", "proc id[T](x: T): T = x\nlet a = id(3)\nlet b = id(\"s\")\n"),
    ("float_math", "import std/syncio\nimport std/math\nlet x = sqrt(2.0)\nwrite(stdout, $x)\n"),
];

/// Modules present in `lib/std/` that the sweep deliberately does **not** drive, each with the
/// reason. #1490: the denominator used to be a hand-written list, which drifted from the stdlib in
/// both directions — three names that no longer existed (reported every run as "nimony failed",
/// which reads like a front-end bug to chase) and seven real modules silently omitted while the doc
/// comment claimed the list was "every" module. It is now derived from the filesystem, so the only
/// way to leave something out is to say so here.
const STD_EXCLUDED: &[(&str, &str)] = &[(
    "system",
    "implicitly imported by every module; `import std/system` is not a thing",
)];

/// Every module in the vendored nimony `lib/std/`, minus [`STD_EXCLUDED`] — the denominator the
/// stage-3 runnability sweep reports against. Derived from the filesystem (#1490) so it cannot drift
/// from the stdlib it claims to enumerate, the same "the directory *is* the expectation" property
/// the `nim_diff` corpus relies on.
fn discovered_std_modules(dir: &std::path::Path) -> Vec<String> {
    let mut out: Vec<String> = std::fs::read_dir(dir)
        .unwrap_or_else(|e| panic!("read {dir:?}: {e}"))
        .filter_map(|e| e.ok())
        .filter(|e| e.path().extension().is_some_and(|x| x == "nim"))
        .map(|e| e.path().file_stem().unwrap().to_string_lossy().to_string())
        .filter(|m| !STD_EXCLUDED.iter().any(|(n, _)| n == m))
        .collect();
    out.sort();
    out
}

/// The vendored nimony stdlib's `lib/std/`, derived from `NIMONY_BIN` (`<dist>/bin`) or from
/// wherever `nimony` sits on `PATH`. `None` when no toolchain is present — the callers already skip.
fn nimony_stdlib_dir() -> Option<std::path::PathBuf> {
    let bin = std::env::var("NIMONY_BIN")
        .ok()
        .map(std::path::PathBuf::from)
        .or_else(|| {
            std::env::var("PATH").ok().and_then(|p| {
                p.split(':')
                    .map(std::path::PathBuf::from)
                    .find(|d| d.join("nimony").exists())
            })
        })?;
    let dir = bin.parent()?.join("lib").join("std");
    dir.is_dir().then_some(dir)
}

/// The subset the sweep **holds green** under `NIM_RUN_SWEEP_STRICT=1` — a spread across strings,
/// containers, numerics and parsing, the constructs a real program (and nimony itself) hits. Every
/// entry must exist in `lib/std/`; the sweep asserts that up front (#1490) rather than letting an
/// absent module read as a pass.
const STD_MODULES: &[&str] = &[
    // Runnable since #1443 lowered `cpuRelax`'s `{.emit.}` hint and bound the last four atomic leaves.
    "atomics",
    // Runnable since #1498 taught the sret import path to coerce args to the callee's param types.
    "macros",
    "nifply",
    // Runnable since #1499 made the generic atomic leaves bind by signature, not by name.
    "locks",
    "rlocks",
    "ticketlocks",
    // Runnable since the epoll trio was bound as fail-closed stubs — the residue of #1443, whose
    // `{.emit.}` half fixed the other four threading modules and left these two on `epoll_*`.
    "parfor",
    "threadpool",
    // Runnable since its posix/socket edge was stubbed and `htons` given a real byte swap.
    "ioring",
    "strutils",
    "sequtils",
    "algorithm",
    "math",
    "tables",
    "sets",
    "hashes",
    "options",
    "deques",
    "heapqueue",
    "intsets",
    "bitops",
    "parseutils",
    "unicode",
    "times",
    "json",
    "base64",
    "editdistance",
    "md5",
    "monotimes",
    "complex",
    "assertions",
    "setutils",
];

/// **#1375 — the rest of `std/math` runs, not just the trigonometric family.** `LIBC_SERVED` first
/// listed only sin/cos/tan and their relatives, because the test written beside it
/// ([`real_math_transcendentals_run`]) called only those. Everything else — `sqrt`, `pow`, `exp`, the
/// logs, the rounding family, `hypot`, `arctan2`, `cbrt` — was left unbound at link, so a program
/// calling them compiled fine and then **trapped at run**, in the playground included.
///
/// A name missing from `LIBC_SERVED` is not a compile error, so only a test that actually *calls*
/// each function can catch it. Values go through `formatFloat` rather than `$`: `$` on a non-integral
/// float is itself broken (`$3.14` prints `17.966570549813729`, on `main` and well before this work
/// — filed separately), and this test is about libm, not about the formatter.
#[test]
fn real_math_powers_roots_and_rounding_run() {
    let src = concat!(
        "import std/syncio\n",
        "import std/strutils\n",
        "import std/math\n",
        "\n",
        "proc f(x: float): string = formatFloat(x, ffDecimal, 6)\n",
        "\n",
        "write(stdout, f(sqrt(2.0)) & \"|\" & f(pow(2.0, 10.0)) & \"|\" & f(exp(1.0)) & \"|\" &\n",
        "              f(ln(100.0)) & \"|\" & f(log10(100.0)) & \"|\" & f(log2(8.0)) & \"|\" &\n",
        "              f(floor(1.7)) & \"|\" & f(ceil(1.2)) & \"|\" & f(hypot(3.0, 4.0)) & \"|\" &\n",
        "              f(arctan2(1.0, 1.0)) & \"|\" & f(cbrt(27.0)))\n",
    );
    let Some(out) = run_libc_program(src) else {
        eprintln!("SKIP real_math_powers_roots_and_rounding_run (no toolchain / libc asset)");
        return;
    };
    // `nimony c --run` prints exactly this.
    assert_eq!(
        String::from_utf8_lossy(&out),
        "1.414214|1024.000000|2.718282|4.605170|2.000000|3.000000|1.000000|2.000000|5.000000|0.785398|3.000000"
    );
}

/// **#1472 — `$` on a float.** `$3.14` printed `17.966570549813729`: `system/formatfloat`'s
/// Schubfach dtoa is built on `uint64(sfHi32(x)) * cp`, and every `(u 32)` with bit 31 set was
/// **sign**-extended into its 64-bit context, so the whole digit generation ran on garbage. Values
/// whose shortest form falls out of the dtoa's special cases (`0.5`, `2.0`, `100.0`) stayed correct
/// and hid it — which is why a suite full of `formatFloat` assertions never noticed.
///
/// The widening fix is unit-tested toolchain-free in `tests/integer.rs`
/// (`unsigned_widening_zero_extends`); this is the end-to-end proof, against the native oracle.
#[test]
fn real_dollar_float_matches_native() {
    let vals = [
        "0.5", "1.5", "2.0", "3.0", "1.25", "0.1", "3.14", "10.0", "100.0", "0.25", "7.5", "1e10",
    ];
    let mut src = String::from("import std/syncio\n\n");
    for v in &vals {
        src.push_str(&format!("write(stdout, ${v})\nwrite(stdout, \"|\")\n"));
    }
    let Some(out) = run_libc_program(&src) else {
        eprintln!("SKIP real_dollar_float_matches_native (no toolchain / libc asset)");
        return;
    };
    // `nimony c --run` prints exactly this.
    assert_eq!(
        String::from_utf8_lossy(&out),
        "0.5|1.5|2.0|3.0|1.25|0.1|3.14|10.0|100.0|0.25|7.5|10000000000.0|"
    );
}

/// **#1472, the arithmetic underneath.** 64-bit work built on `uint32` halves — the shape
/// `roundToOdd` uses, and the one that corrupted the dtoa. Every value is diffed against native
/// nimony; before the fix, `hi32` and everything derived from it came back negative.
#[test]
fn real_unsigned_32bit_halves_match_native() {
    let src = concat!(
        "import std/syncio\n\n",
        "proc lo32(x: uint64): uint32 = cast[uint32](x)\n",
        "proc hi32(x: uint64): uint32 = cast[uint32](x shr 32)\n",
        "let g: uint64 = 0x81CEB32C4B43FCF5'u64\n",
        "let cp: uint32 = 0x1234567'u32\n",
        "let b01: uint64 = uint64(lo32(g)) * cp\n",
        "let b11: uint64 = uint64(hi32(g)) * cp\n",
        "let hi: uint64 = b11 + hi32(b01)\n",
        "write(stdout, $int(lo32(g)) & \"|\" & $int(hi32(g)) & \"|\" & $int(b01) & \"|\" &\n",
        "              $int(b11) & \"|\" & $int(hi))\n",
    );
    let Some(out) = run_libc_program(src) else {
        eprintln!("SKIP real_unsigned_32bit_halves_match_native (no toolchain / libc asset)");
        return;
    };
    assert_eq!(
        String::from_utf8_lossy(&out),
        "1262746869|2177807148|24104250456395667|41571600951734964|41571600957347172"
    );
}

// ---------------------------------------------------------------------------
// The nim differential corpus.
// ---------------------------------------------------------------------------

/// Build and run `src` with the **native** toolchain (`nimony c --isMain --run`), returning what it
/// printed — the oracle — and the program's Leng after its dead-code pass (`.c.nif`). The native
/// binary is compiled from those same files (lengc → cc). `nimony t` would hand them to `temen-link`:
/// its pipeline is the C backend's up to them, byte for byte (`patches/nimony/temen-backend.patch`).
/// So the Temen run starts from exactly what the oracle was built from, as a user's build does, and
/// each case is compiled once rather than once per side.
/// `Err` carries the compiler's own diagnostic, so a corpus program outside nimony's subset says so
/// rather than looking like a Temen failure.
fn native_build(
    nim_path: &str,
    name: &str,
    src: &str,
) -> Result<(String, Vec<(String, String)>), String> {
    let dir = std::env::temp_dir().join(format!("temen_nim_diff_n_{}_{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
    std::fs::write(dir.join("prog.nim"), src).map_err(|e| e.to_string())?;
    let out = Command::new("nimony")
        .args(["c", "--isMain", "--run", "prog.nim"])
        .current_dir(&dir)
        .env("PATH", nim_path)
        .output()
        .map_err(|e| e.to_string())?;
    let mods = program_modules(&dir.join("nimcache"), "prog", "c");
    let _ = std::fs::remove_dir_all(&dir);
    if !out.status.success() {
        return Err(format!(
            "native nimony: {}",
            String::from_utf8_lossy(&out.stderr)
                .lines()
                .rev()
                .take(3)
                .collect::<Vec<_>>()
                .join(" | ")
        ));
    }
    Ok((String::from_utf8_lossy(&out.stdout).into_owned(), mods))
}

/// `NIM_DIFF_DUMP=<dir>` writes the linked module as text next to its bound import list. A program
/// that runs cleanly and prints nothing gives the Nim side no way to say why; reading the generated
/// IR for the write path is what found the dropped-`scope` miscompile, after a day of bisecting from
/// the guest side. `print_module` output is large (a hello-world links ~660 functions), so this is
/// opt-in. Call it BEFORE `verify_module`: a module that fails to verify is exactly the one whose IR
/// you need, and dumping after the `?` would never produce it.
///
/// One helper rather than one per link path, so every caller reports the same way.
fn dump_module(name: &str, m: &temen_ir::Module) {
    let Ok(dir) = std::env::var("NIM_DIFF_DUMP") else {
        return;
    };
    let mut txt = String::new();
    for i in &m.imports {
        txt.push_str(&format!(
            "; import {:?} shape {:?} sig {:?}\n",
            i.name,
            i.shape,
            import_sig_dbg(m, i)
        ));
    }
    txt.push_str(&temen_text::print_module(m));
    let _ = std::fs::write(format!("{dir}/{name}.temt"), txt);
}

/// The `(params, results)` behind an import's type index, for `NIM_DIFF_DUMP`.
fn import_sig_dbg(
    m: &temen_ir::Module,
    imp: &temen_ir::Import,
) -> Option<(Vec<temen_ir::ValType>, Vec<temen_ir::ValType>)> {
    let temen_ir::ImportShape::Func(t) = imp.shape else {
        return None;
    };
    match m.types.get(t as usize)? {
        temen_ir::TypeEntry::Func(f) => Some((f.params.clone(), f.results.clone())),
        _ => None,
    }
}

/// The engines every corpus program runs on, each held to native's bytes on its own. So the corpus
/// is also the engines' differential over real Nim programs: an engine bug shows as that engine
/// diverging from native. [`run_on_edge`] runs each one or refuses: it never hands a module the
/// bytecode engine declines to the tree-walker.
const ENGINES: [temen_run::Backend; 2] = [temen_run::Backend::Bytecode, temen_run::Backend::Jit];

/// The bottom edges every corpus program links on, by name: the POSIX edge `temen-link` links
/// nimony's own build on, and the capability edge.
fn edges() -> [(&'static str, Edge<'static>); 2] {
    [("posix", Edge::Posix(px_vtable())), ("caps", Edge::Caps)]
}

/// The links every corpus program runs from, by name: each of [`edges`] at the default level, and a
/// speed link (#2816) on the POSIX edge. So the corpus is also the speed link's differential: what it
/// inlines changes no program's output on any engine. The edge is the runtime the program links
/// against, which the inliner does not care about, so one edge is enough.
fn links() -> [(&'static str, Edge<'static>, LinkOpt); 3] {
    let [(posix, p), (caps, c)] = edges();
    [
        (posix, p, LinkOpt::Default),
        (caps, c, LinkOpt::Default),
        ("posix.speed", p, LinkOpt::Speed),
    ]
}

/// Run a program's Leng on **Temen** the way a user's build does, and diff it against `want`,
/// native's output: link it as each of [`links`] says, as `temen-link` does ([`temen_link`]), then run
/// it on each of [`ENGINES`] on the host that edge needs ([`run_on_edge`]). Returns each way Temen
/// diverged, so an empty list means every engine on every edge printed exactly `want` and exited
/// cleanly. Every failure mode (link, verify, an unbound import, a trap) is a divergence with its
/// reason, so the differential reports *where* a program diverged rather than panicking on the
/// first one.
///
/// A divergence names how the run ended, because a program that produces no output has told you
/// nothing about *why*: `Exited(0)` (ran to completion and printed nothing), `Exited(127)` (panicked
/// through `cAbort`) and a trap are three different bugs that a bare `""` renders identical. That
/// ambiguity is what made the v0.6.2 empty-output blocker expensive.
fn temen_divergences(
    libc: &[u8],
    name: &str,
    mods: &[(String, String)],
    want: &str,
) -> Vec<String> {
    links()
        .into_iter()
        .flat_map(|(label, edge, opt)| {
            let m = match temen_link(libc, &format!("{name}.{label}"), mods, edge, opt) {
                Ok(m) => m,
                Err(e) => return vec![format!("{label}: {e}  (native prints {:?})", elide(want))],
            };
            ENGINES
                .iter()
                .filter_map(|&engine| {
                    let Ran {
                        outcome,
                        stdout: got,
                        ..
                    } = match run_on_edge(&m, edge, &[name], b"", engine) {
                        Ok(ran) => ran,
                        Err(e) => {
                            return Some(format!(
                                "{label}/{engine:?}: {e}  (native prints {:?})",
                                elide(want)
                            ))
                        }
                    };
                    let got = String::from_utf8_lossy(&got).into_owned();
                    if got != want {
                        Some(format!(
                            "{label}/{engine:?}: OUTPUT DIFFERS ({outcome:?})\n       temen: {:?}\n      native: {:?}",
                            elide(&got),
                            elide(want)
                        ))
                    } else if !is_clean_exit(&outcome) {
                        // The bytes are only half the answer. `native_build` rejects a program that
                        // exits non-zero natively, so every corpus case ends cleanly on the oracle: a
                        // Temen run that ends any other way has diverged even when it printed the
                        // right bytes. `Exited(127)` is what a nim panic looks like once `cAbort`
                        // reaches the stubbed `kill`, and a program that panics after printing its
                        // output would otherwise pass.
                        Some(format!(
                            "{label}/{engine:?}: output matches but the run ended {outcome:?} \
                             (native exits 0)"
                        ))
                    } else {
                        None
                    }
                })
                .collect()
        })
        .collect()
}

/// How a run ended, and what it wrote to stdout and stderr.
#[derive(Debug, PartialEq)]
struct Ran {
    outcome: temen_run::Outcome,
    stdout: Vec<u8>,
    stderr: Vec<u8>,
}

/// Run a linked program on `engine`, on the host its `edge` needs, with `argv` and `stdin`. On the
/// POSIX edge that is a fresh personality, through [`temen_run::nim_noc_run`], the route every no-C
/// driver takes; on the capability edge it is the bare powerbox, which grants the edge's capabilities
/// and nothing else. Neither swaps the engine: a module the bytecode engine does not admit is refused,
/// as `nim_noc_run` refuses it, where `Instance::run` would hand it to the tree-walker.
fn run_on_edge(
    m: &Module,
    edge: Edge,
    argv: &[&str],
    stdin: &[u8],
    engine: temen_run::Backend,
) -> Result<Ran, String> {
    let Edge::Caps = edge else {
        let posix = temen_posix::Posix::new_runtime(0, 0, stdin.to_vec());
        let argv: Vec<String> = argv.iter().map(|a| a.to_string()).collect();
        let outcome = temen_run::nim_noc_run(
            m.clone(),
            &posix,
            &argv,
            &temen_run::ExecGrants::default(),
            engine,
            None,
            None,
        )?;
        return Ok(Ran {
            outcome,
            stdout: posix.stdout(),
            stderr: posix.stderr(),
        });
    };
    let cfg = temen_run::RunConfig {
        limits: temen_run::Limits {
            fuel: None,
            ..temen_run::Limits::default()
        },
        stdin: stdin.to_vec(),
        args: argv.iter().map(|a| a.as_bytes().to_vec()).collect(),
        ..temen_run::RunConfig::default()
    };
    let run = temen_run::instantiate(m.clone())?.run(engine, &cfg)?;
    Ok(Ran {
        outcome: run.outcome,
        stdout: run.stdout,
        stderr: run.stderr,
    })
}

/// Link a program's `.c.nif` as `temen-link` does on `edge`: [`temen_leng::link_nim`], the call its
/// `link_command` makes, against the guest libc, a release build. `nimony t` hands `temen-link` these
/// same files, so on the POSIX edge this is the module a user's build produces, and on the
/// capability edge the one `temen-link --edge:caps` writes.
fn temen_link(
    libc: &[u8],
    name: &str,
    mods: &[(String, String)],
    edge: Edge,
    opt: LinkOpt,
) -> Result<Module, String> {
    let units: Vec<temen_leng::WholeModule> = mods
        .iter()
        .map(|(stem, src)| temen_leng::WholeModule { stem, src })
        .collect();
    let build = temen_leng::Build {
        opt,
        ..temen_leng::Build::default()
    };
    let m = temen_leng::link_nim(&units, edge, Some(libc), &[], build)
        .map_err(|e| format!("link: {e}"))?;
    dump_module(name, &m);
    Ok(m)
}

/// **The nim differential corpus** — every `tests/nim_diff/*.nim` built once by native nimony and run
/// natively and, as a user's build would link it, on each of Temen's [`ENGINES`] on each of Nim's
/// bottom [`edges`], with each Temen output diffed byte for byte against native's.
///
/// This exists because the wrong-answer bugs keep being found by accident. `$3.14` printing
/// `17.966570549813729` (#1472) sat in `main` behind a suite that only ever asserted `formatFloat`;
/// half of libm was unbound (#1375) behind a test that happened to call only the trigonometric
/// functions. Both compiled, verified, and ran — they just produced the wrong bytes, which no
/// link-level or feature-envelope check can see.
///
/// The oracle is the native toolchain rather than a transcribed constant, so **adding a case is
/// adding a file**: no expected value to work out by hand, and no risk of baking in a wrong one.
/// Keep each program deterministic (no clock, no addresses, no iteration order that nim does not
/// pin) and inside nimony's subset.
#[test]
fn nim_differential_corpus() {
    let Some(path) = toolchain_path() else {
        eprintln!("SKIP nim_differential_corpus (no nimony toolchain)");
        return;
    };
    let Some(libc) = guest_libc() else {
        eprintln!("SKIP nim_differential_corpus (no guest libc asset)");
        return;
    };
    let dir = std::path::Path::new("tests/nim_diff");
    let mut cases = nim_cases(dir);
    assert!(!cases.is_empty(), "no corpus programs in {dir:?}");
    // `NIM_DIFF_ONLY=a,b,c` narrows the run to a few cases. The full corpus drives the whole
    // toolchain for every case (native oracle + temen), so chasing one divergence over the whole
    // corpus costs minutes of wall clock to reach the case you care about. Filtering here — rather
    // than in a hand-rolled probe harness — keeps the one code path: the case runs under exactly the
    // driver that reports it, oracle comparison included.
    let only = std::env::var("NIM_DIFF_ONLY").unwrap_or_default();
    if !only.is_empty() {
        let want: Vec<&str> = only
            .split(',')
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .collect();
        cases.retain(|c| {
            c.file_stem()
                .map(|s| want.contains(&&*s.to_string_lossy()))
                .unwrap_or(false)
        });
        assert_eq!(
            cases.len(),
            want.len(),
            "NIM_DIFF_ONLY named {want:?} but matched {:?}",
            cases
                .iter()
                .map(|c| c.file_stem().unwrap().to_string_lossy().to_string())
                .collect::<Vec<_>>()
        );
    }
    // `known_gaps/` holds programs that are *expected* to diverge, each naming its issue. They are
    // still run: a gap that quietly starts working should be promoted and its issue closed, so that
    // is reported as a failure too. A directory is the whole expectation mechanism — no per-case
    // enum to keep in sync.
    let gap_dir = dir.join("known_gaps");
    // `NIM_DIFF_ONLY` names cases, so a filtered run skips the gaps outright — they are a separate
    // expectation, and re-running them would dominate the wall clock the filter exists to cut.
    let gaps = if only.is_empty() {
        nim_cases(&gap_dir)
    } else {
        Vec::new()
    };

    // Every case is independent — its own temp directory, build and run — so the cases share out
    // across the cores. Run one after another, they were most of the `nim-e2e` CI job's wall clock.
    let work: Vec<(&std::path::Path, bool)> = cases
        .iter()
        .map(|c| (c.as_path(), false))
        .chain(gaps.iter().map(|g| (g.as_path(), true)))
        .collect();
    let next = std::sync::atomic::AtomicUsize::new(0);
    let failures = std::sync::Mutex::new(Vec::new());
    std::thread::scope(|s| {
        for _ in 0..std::thread::available_parallelism().map_or(1, |n| n.get()) {
            s.spawn(|| {
                while let Some(&(case, known_gap)) =
                    work.get(next.fetch_add(1, std::sync::atomic::Ordering::Relaxed))
                {
                    if let Some(f) = corpus_case(&path, &libc, case, known_gap) {
                        failures.lock().unwrap().push(f);
                    }
                }
            });
        }
    });
    let mut failures = failures.into_inner().unwrap();
    failures.sort();
    assert!(
        failures.is_empty(),
        "{} of {} corpus programs diverged from native nimony:\n  - {}",
        failures.len(),
        work.len(),
        failures.join("\n  - ")
    );
}

/// One corpus program, native nimony against Temen: `None` when the two agree — or, for a
/// `known_gaps/` program, when they still disagree as expected — else the failure to report.
fn corpus_case(
    nim_path: &str,
    libc: &[u8],
    case: &std::path::Path,
    known_gap: bool,
) -> Option<String> {
    let name = case.file_stem().unwrap().to_string_lossy().to_string();
    let label = if known_gap {
        format!("known_gaps/{name}")
    } else {
        name.clone()
    };
    let src = std::fs::read_to_string(case).expect("read case");
    // Announce the case **before** running it, and time it. Reporting only on success makes a slow
    // or non-terminating case invisible: the suite just stops producing output, which reads as "hung
    // on the first case" no matter which case it actually is. That cost real debugging time on the
    // v0.6.2 bump.
    eprintln!("  {label}: …");
    let started = std::time::Instant::now();
    let (want, mods) = match native_build(nim_path, &name, &src) {
        Ok(built) => built,
        // Outside nimony's own subset: the corpus program is wrong, not Temen. Say so loudly — a
        // case that never runs natively silently tests nothing.
        Err(e) => return Some(format!("{label}: does not run under native nimony — {e}")),
    };
    let diverged = temen_divergences(libc, &name, &mods, &want);
    match (known_gap, diverged.is_empty()) {
        (false, true) => {
            eprintln!(
                "  {label}: ok in {}ms ({:?})",
                started.elapsed().as_millis(),
                elide(&want)
            );
            None
        }
        (false, false) => Some(format!("{label}: {}", diverged.join("\n    "))),
        (true, true) => Some(format!(
            "{label}: NOW MATCHES native on every engine and edge — the gap is fixed. Move it into \
             tests/nim_diff/ and close the issue named in its header."
        )),
        (true, false) => {
            eprintln!("  {label}: still diverges (expected)");
            None
        }
    }
}

/// Did the Temen run end the way a normally-terminating program does — `main` returning 0, or an
/// explicit `quit(0)`? Anything else (a non-zero status from `cExit`/`cAbort`, a returned non-zero)
/// is a divergence from the native oracle, which by construction exited 0.
fn is_clean_exit(outcome: &temen_run::Outcome) -> bool {
    *outcome == temen_run::Outcome::Exited(0)
        || *outcome == temen_run::Outcome::Returned(vec![Value::I32(0)])
}

/// **Both edges serve a program's streams and its exit status**, on every engine: it reads stdin,
/// writes stdout and stderr, and ends with `quit(3)`. On the capability edge fd 0, 1 and 2 are the
/// host's streams and `_exit` is the host's `exit`. Before that edge was real its stdin read EOF, its
/// stderr went nowhere and `quit` returned, so the program ran on. The file the program asks for is on
/// neither edge (the capability edge has no files at all), so nim raises on both and they print the
/// same.
#[test]
fn both_edges_serve_a_programs_streams_and_exit_status() {
    let Some(path) = toolchain_path() else {
        eprintln!("SKIP: nimony toolchain not found (set NIMONY_BIN/NIM_BIN or install on PATH)");
        return;
    };
    let mods = compile_to_leng(
        &path,
        "import std/syncio\n\
         var line = \"\"\n\
         if readLine(stdin, line):\n\x20 echo \"echo: \", line\n\
         write(stderr, \"to stderr\\n\")\n\
         try:\n\x20 discard readFile(\"/in.txt\")\n\x20 echo \"read a file\"\n\
         except:\n\x20 echo \"no files\"\n\
         quit(3)\n",
    );
    let units: Vec<temen_leng::WholeModule> = mods
        .iter()
        .map(|(stem, src)| temen_leng::WholeModule { stem, src })
        .collect();
    for (label, edge) in edges() {
        let m = temen_leng::link_nim(&units, edge, None, &[], temen_leng::Build::default())
            .unwrap_or_else(|e| panic!("{label}: link: {e}"));
        for engine in ENGINES {
            let ran = run_on_edge(&m, edge, &["prog"], b"hello\n", engine)
                .unwrap_or_else(|e| panic!("{label}/{engine:?}: {e}"));
            assert_eq!(
                ran,
                Ran {
                    outcome: temen_run::Outcome::Exited(3),
                    stdout: b"echo: hello\nno files\n".to_vec(),
                    stderr: b"to stderr\n".to_vec(),
                },
                "{label}/{engine:?}"
            );
        }
    }
}

/// **A panic says why on both edges**, on every engine: its message reaches stderr, and the run ends
/// with the panic's status 1. `panics.nim` writes the message with `write(2, …)`, its leaf
/// `cWriteErr`, which the compute shim's stub dropped on both edges, so a program that panicked said
/// nothing about why.
#[test]
fn a_panic_says_why_on_both_edges() {
    let Some(path) = toolchain_path() else {
        eprintln!("SKIP: nimony toolchain not found (set NIMONY_BIN/NIM_BIN or install on PATH)");
        return;
    };
    let mods = compile_to_leng(
        &path,
        "import std/syncio\necho \"before\"\npanic(\"boom\\n\")\n",
    );
    let units: Vec<temen_leng::WholeModule> = mods
        .iter()
        .map(|(stem, src)| temen_leng::WholeModule { stem, src })
        .collect();
    for (label, edge) in edges() {
        let m = temen_leng::link_nim(&units, edge, None, &[], temen_leng::Build::default())
            .unwrap_or_else(|e| panic!("{label}: link: {e}"));
        for engine in ENGINES {
            let ran = run_on_edge(&m, edge, &["prog"], b"", engine)
                .unwrap_or_else(|e| panic!("{label}/{engine:?}: {e}"));
            assert_eq!(
                ran,
                Ran {
                    outcome: temen_run::Outcome::Exited(1),
                    stdout: b"before\n".to_vec(),
                    stderr: b"boom\n".to_vec(),
                },
                "{label}/{engine:?}"
            );
        }
    }
}

/// `nim_diff/MATRIX.md` is the conformance matrix (#956): a row per feature, the corpus cases that
/// exercise it, and its status. This checks it against the corpus without the toolchain, so the matrix
/// cannot drift from what [`nim_differential_corpus`] runs. A ✅ row's cases are in `nim_diff/`; a
/// `❌ #N` row's are in `known_gaps/` under a header naming #N; an n/a row (nimony itself rejects the
/// construct) names none; and every case is in exactly one row. A passing case may not keep a
/// `KNOWN GAP` header either; two kept theirs after #1488 was fixed.
#[test]
fn the_matrix_matches_the_corpus() {
    let dir = std::path::Path::new("tests/nim_diff");
    let matrix = std::fs::read_to_string(dir.join("MATRIX.md")).expect("read MATRIX.md");
    let stems = |d: &std::path::Path| -> Vec<String> {
        nim_cases(d)
            .iter()
            .map(|p| p.file_stem().unwrap().to_string_lossy().into_owned())
            .collect()
    };
    let header = |case: std::path::PathBuf| -> String {
        let src = std::fs::read_to_string(&case).unwrap_or_else(|e| panic!("{case:?}: {e}"));
        src.lines().next().unwrap_or("").to_string()
    };
    let passing = stems(dir);
    let gaps = stems(&dir.join("known_gaps"));
    let mut named: Vec<&str> = Vec::new();
    let mut wrong: Vec<String> = Vec::new();
    for row in matrix.lines().filter(|l| l.starts_with('|')) {
        let cells: Vec<&str> = row.trim_matches('|').split('|').map(str::trim).collect();
        let [feature, cases, status] = cells[..] else {
            wrong.push(format!("not a three-cell row: {row}"));
            continue;
        };
        if feature == "Feature" || feature.chars().all(|c| c == '-') {
            continue; // a table's header or separator
        }
        let cases: Vec<&str> = cases.split('`').skip(1).step_by(2).collect();
        named.extend(&cases);
        if status == "✅" {
            if cases.is_empty() {
                wrong.push(format!("{feature}: ✅ names no case"));
            }
            for c in cases.iter().filter(|c| !passing.iter().any(|p| p == *c)) {
                wrong.push(format!("{feature}: `{c}` is ✅ but not in nim_diff/"));
            }
        } else if let Some(issue) = status.strip_prefix("❌ #") {
            if cases.is_empty() || !issue.chars().all(|c| c.is_ascii_digit()) {
                wrong.push(format!(
                    "{feature}: a gap needs a case and an issue, not `{status}`"
                ));
            }
            let want = format!("# KNOWN GAP — #{issue}");
            for c in cases {
                if !gaps.iter().any(|g| g == c) {
                    wrong.push(format!("{feature}: `{c}` is ❌ but not in known_gaps/"));
                } else if !header(dir.join("known_gaps").join(format!("{c}.nim")))
                    .strip_prefix(&want)
                    .is_some_and(|rest| !rest.starts_with(|d: char| d.is_ascii_digit()))
                {
                    wrong.push(format!("{feature}: `{c}`'s header does not start `{want}`"));
                }
            }
        } else if status.starts_with("n/a") {
            if !cases.is_empty() {
                wrong.push(format!(
                    "{feature}: n/a, so nimony has nothing to run, yet names {cases:?}"
                ));
            }
        } else {
            wrong.push(format!("{feature}: unknown status `{status}`"));
        }
    }
    for case in passing.iter().chain(&gaps) {
        match named.iter().filter(|n| *n == case).count() {
            1 => {}
            0 => wrong.push(format!("`{case}` is in no row")),
            k => wrong.push(format!("`{case}` is in {k} rows")),
        }
    }
    for case in &passing {
        if header(dir.join(format!("{case}.nim"))).starts_with("# KNOWN GAP") {
            wrong.push(format!("`{case}` passes, but its header says KNOWN GAP"));
        }
    }
    assert!(
        wrong.is_empty(),
        "MATRIX.md disagrees with the corpus:\n  - {}",
        wrong.join("\n  - ")
    );
}

/// The `.nim` programs in `dir`, sorted, or empty if the directory is absent.
fn nim_cases(dir: &std::path::Path) -> Vec<std::path::PathBuf> {
    let Ok(rd) = std::fs::read_dir(dir) else {
        return Vec::new();
    };
    let mut v: Vec<std::path::PathBuf> = rd
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("nim"))
        .collect();
    v.sort();
    v
}

/// Trim a long output for a readable failure message, keeping both ends.
fn elide(s: &str) -> String {
    if s.len() <= 160 {
        return s.to_string();
    }
    format!("{}…{}", &s[..100], &s[s.len() - 40..])
}

/// **A nim program reads and writes real files** through the POSIX personality — the route
/// [`Edge::Posix`] links: the compute shim plus `POSIX_OPEN_ADAPTER`, with the syscalls left as
/// retained manifest imports the host binds to `temen_posix`'s fd ops over an in-memory filesystem.
///
/// The capability edge cannot do this at all (its `sysOpen` fails closed: a capability host has no
/// filesystem), so until now nothing on the leng route had ever opened a file. This is
/// the smallest program that does, and the gate for the ABI reconciliation the route needs: C's
/// `open` takes a NUL-terminated `char*` where every `temen_posix` path op takes `(ptr, len)`.
#[test]
fn nim_memory_maps_a_file_through_the_posix_personality() {
    // #1595. nim reads a file by **mapping** it: `memfiles.open` is `open` + `fstat` + `mmap(fd)`.
    // Both of the last two were fail-closed compute-shim stubs — `fstat` reported size 0, and the
    // shim's `mmap` is the heap bump allocator, which ignores `fd` and hands back uninitialized
    // pages. So every mapped file read as empty, and hexer asserted in `jumpTo` on a zero-length
    // buffer rather than compiling its input.
    //
    // This is the small, fast version of that path: map a seeded file and read its bytes back.
    let Some(path) = toolchain_path() else {
        eprintln!("SKIP nim_memory_maps_a_file_through_the_posix_personality (no toolchain)");
        return;
    };
    let mods = compile_to_leng(
        &path,
        "import std/syncio\n\
         import std/memfiles\n\
         try:\n\
         \x20 var mf = memfiles.open(\"/in.txt\")\n\
         \x20 write(stdout, \"size=\" & $mf.size & \"|\")\n\
         \x20 var s = newString(mf.size)\n\
         \x20 for i in 0 ..< mf.size:\n\
         \x20   s[i] = cast[ptr UncheckedArray[char]](mf.mem)[i]\n\
         \x20 write(stdout, s)\n\
         \x20 mf.close()\n\
         except:\n\
         \x20 write(stdout, \"MMAP FAILED\")\n",
    );
    let units: Vec<temen_leng::WholeModule> = mods
        .iter()
        .map(|(stem, src)| temen_leng::WholeModule { stem, src })
        .collect();
    let m = temen_leng::link_nim(
        &units,
        Edge::Posix(px_vtable()),
        None,
        &[],
        temen_leng::Build::default(),
    )
    .unwrap_or_else(|e| panic!("posix-route link: {e}"));
    temen_verify::verify_module(&m).unwrap_or_else(|e| panic!("verify: {e:?}"));
    let posix = run_io_capture(
        &m,
        temen_run::Backend::Bytecode,
        &[],
        &[("/in.txt", b"mapped bytes")],
    );
    assert_eq!(
        String::from_utf8_lossy(&posix.stdout()),
        "size=12|mapped bytes",
        "the mapping must carry the file's real size and its real bytes"
    );
}

/// #2178: closing a mapped file gives its pages back. `memfiles.close` unmaps it, and the next file
/// mapped reuses the pages, zeroed past that file's own end. While `munmap` was a stub, every file a
/// program read stayed in its heap, and silently: the stub's `-1` came with `errno` 0, which nim's
/// `pcall` reads as success.
#[test]
fn nim_unmapping_a_file_gives_its_pages_back() {
    let Some(path) = toolchain_path() else {
        eprintln!("SKIP nim_unmapping_a_file_gives_its_pages_back (no toolchain)");
        return;
    };
    let mods = compile_to_leng(
        &path,
        "import std/syncio\n\
         import std/memfiles\n\
         try:\n\
         \x20 var a = memfiles.open(\"/a.txt\")\n\
         \x20 let first = cast[int](a.mem)\n\
         \x20 var closed = \"closed\"\n\
         \x20 try:\n\
         \x20   a.close()\n\
         \x20 except:\n\
         \x20   closed = \"close raised\"\n\
         \x20 var b = memfiles.open(\"/b.txt\")\n\
         \x20 let bytes = cast[ptr UncheckedArray[char]](b.mem)\n\
         \x20 var s = newString(b.size)\n\
         \x20 for i in 0 ..< b.size:\n\
         \x20   s[i] = bytes[i]\n\
         \x20 let pages = if cast[int](b.mem) == first: \"same pages\" else: \"new pages\"\n\
         \x20 let tail = if bytes[b.size] == '\\0': \"zero tail\" else: \"stale tail\"\n\
         \x20 write(stdout, closed & \"|\" & pages & \"|\" & s & \"|\" & tail)\n\
         \x20 b.close()\n\
         except:\n\
         \x20 write(stdout, \"MMAP FAILED\")\n",
    );
    let units: Vec<temen_leng::WholeModule> = mods
        .iter()
        .map(|(stem, src)| temen_leng::WholeModule { stem, src })
        .collect();
    let m = temen_leng::link_nim(
        &units,
        Edge::Posix(px_vtable()),
        None,
        &[],
        temen_leng::Build::default(),
    )
    .unwrap_or_else(|e| panic!("posix-route link: {e}"));
    temen_verify::verify_module(&m).unwrap_or_else(|e| panic!("verify: {e:?}"));
    for backend in [temen_run::Backend::Bytecode, temen_run::Backend::Jit] {
        let posix = run_io_capture(
            &m,
            backend,
            &[],
            &[("/a.txt", b"first file"), ("/b.txt", b"second")],
        );
        assert_eq!(
            String::from_utf8_lossy(&posix.stdout()),
            "closed|same pages|second|zero tail",
            "{backend:?}"
        );
    }
}

#[path = "../../temen/tests/support/chibicc.rs"]
mod chibicc_mod;

/// A command for [`temen_run::ExecGrants::commands`]: `m`, executable at `path`.
fn command(path: &str, m: &temen_ir::Module) -> (std::sync::Arc<temen_ir::Module>, Vec<String>) {
    (std::sync::Arc::new(m.clone()), vec![path.to_string()])
}

/// The POSIX build of `demos/shell` — the `/bin/sh` a nim program's `execShellCmd` execs (#1662) —
/// compiled by the in-tree chibicc exactly as `nim_selfhost_lane --sh` expects it.
fn posix_sh() -> temen_ir::Module {
    let demo = concat!(env!("CARGO_MANIFEST_DIR"), "/../temen-run/demos/shell/");
    let src = ["shim.c", "ring.c", "shell_main.c"]
        .iter()
        .map(|f| std::fs::read_to_string(format!("{demo}{f}")).expect("read shell source"))
        .collect::<Vec<_>>()
        .join("\n");
    chibicc_child("sh", &src, &["-DTEMEN_SHELL_POSIX"])
}

/// `src` compiled by the in-tree chibicc as a `--child-entry` program (func 0 is a spawnable
/// `(i64) -> (i64)` that runs `main`), verified.
fn chibicc_child(name: &str, src: &str, flags: &[&str]) -> temen_ir::Module {
    let dir = std::env::temp_dir().join(format!("chibicc_{name}_{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("mk chibicc dir");
    let (c, ir) = (
        dir.join(format!("{name}.c")),
        dir.join(format!("{name}.ir")),
    );
    std::fs::write(&c, src).expect("write the C source");
    let st = Command::new(chibicc_mod::chibicc())
        .args(["-cc1", "--emit-ir", "--child-entry"])
        .args(flags)
        .arg("-cc1-input")
        .arg(&c)
        .arg("-cc1-output")
        .arg(&ir)
        .arg(&c)
        .status()
        .expect("run chibicc");
    assert!(st.success(), "chibicc failed on {name}.c");
    let m = temen_text::parse_module(&std::fs::read_to_string(&ir).expect("read the IR"))
        .expect("parse the IR");
    temen_verify::verify_module(&m).expect("verify the IR");
    m
}

/// The imports of `m` no no-C driver binds — asked of the binder itself
/// ([`temen_run::nim_posix_imports`]) rather than of a second list of what it binds.
fn posix_unbound(m: &temen_ir::Module) -> Vec<String> {
    let posix = temen_posix::Posix::new_runtime(0, 0, Vec::new());
    temen_run::nim_posix_imports(m, &posix).1
}

/// A nim program linked through the POSIX runtime, checked to import only what a no-C driver binds:
/// the personality's own ops, and the core's memory ops (its heap's growth).
fn link_posix_program(path: &str, src: &str) -> temen_ir::Module {
    let mods = compile_to_leng(path, src);
    let units: Vec<temen_leng::WholeModule> = mods
        .iter()
        .map(|(stem, src)| temen_leng::WholeModule { stem, src })
        .collect();
    let m = temen_leng::link_nim(
        &units,
        Edge::Posix(px_vtable()),
        None,
        &[],
        temen_leng::Build::default(),
    )
    .expect("link");
    temen_verify::verify_module(&m).unwrap_or_else(|e| panic!("verify: {e:?}"));
    let unbound = posix_unbound(&m);
    assert!(unbound.is_empty(), "a linked program imports {unbound:?}");
    m
}

/// **The shell-out by fork + exec, gated on every PR** — what a nim program not built for Temen does,
/// at a size CI can afford. A program built for Temen (`-d:temen`: nimony's own tools in the lane,
/// `scripts/ci/nim-selfhost-lane.sh`) spawns instead (`patches/nimony/temen-spawn.patch`), and
/// `caller_request_parity.rs` gates the spawn on the three engines.
///
/// The parent calls the real `std/os.execShellCmd`, which is fork + `execve("/bin/sh", ["-c", cmd])` +
/// `waitpid`, inlined. `/bin/sh` is the chibicc-built POSIX shell; `-c` of one simple command execs
/// it in place. The command is a nim program: it binds against the personality the exec carried,
/// reads the argv `execve` wrote, writes a file into the shared memfs, and exits with a status of its
/// own. The parent must see that status — the child's, not the shell's — and the file.
///
/// Each link of that chain has broken, silently, at least once: #1621/#1635 (the caller request and
/// the reap), #1662 (the shell), #1667 (a miscompiled capability call), #1668 (the nim import names
/// and the `_start` entry). And none of them trapped — they exited, or crashed into a bare status —
/// so the last assertion is that no command crashed at all (#1665).
#[test]
fn nim_shells_out_through_the_posix_sh() {
    let Some(path) = toolchain_path() else {
        eprintln!("SKIP nim_shells_out_through_the_posix_sh (no toolchain)");
        return;
    };
    let child = link_posix_program(
        &path,
        "import std/syncio\nimport std/cmdline\n\
         try:\n\
         \x20 writeFile(\"/out.txt\", \"from \" & paramStr(1))\n\
         except:\n\
         \x20 quit(9)\n\
         write(stdout, \"child:\" & paramStr(1) & \"|\")\n\
         quit(3)\n",
    );
    let parent = link_posix_program(
        &path,
        "import std/syncio\nimport std/os\n\
         let rc = execShellCmd(\"bin/child hi\")\n\
         try:\n\
         \x20 write(stdout, \"parent:\" & $rc & \"|\" & readFile(\"/out.txt\"))\n\
         except:\n\
         \x20 write(stdout, \"parent:\" & $rc & \"|no file\")\n",
    );
    // Every engine: the tree-walker is the oracle; the bytecode engine must agree — its exec path used
    // to refuse a nim `_start` the tree-walker admitted (one rule now, #1668) — and so must the JIT,
    // which forks by unwinding the parent into the shadow arena its link declares (#1768).
    let sh = posix_sh();
    for engine in [temen_run::Backend::Bytecode, temen_run::Backend::Jit] {
        let posix = temen_posix::Posix::new_runtime(0, 0, Vec::new());
        let run = temen_run::nim_noc_run(
            parent.clone(),
            &posix,
            &["parent".to_string()],
            &temen_run::ExecGrants {
                commands: &[command("/bin/sh", &sh), command("bin/child", &child)],
                built: false,
            },
            engine,
            None,
            None,
        );
        let crashed = temen_run::last_twin_traps();
        assert!(
            crashed.is_empty(),
            "{engine:?}: a command crashed:\n{}",
            crashed
                .iter()
                .map(|(pid, t)| format!("pid {pid}: {t:?}"))
                .collect::<Vec<_>>()
                .join("\n")
        );
        assert!(
            run.as_ref().is_ok_and(is_clean_exit),
            "{engine:?}: the parent ran to completion: {run:?}"
        );
        assert_eq!(
            String::from_utf8_lossy(&posix.stdout()),
            "child:hi|parent:3|from hi",
            "{engine:?}: the shell became the child; the parent reaped the child's own status and \
             read its file"
        );
    }
}

/// **A process that polls its child sleeps between polls; it does not spin.** nifmake waits for its
/// jobs this way: `running()`, then `sleep 1`, which is `nanosleep`. The bottom edge's `nanosleep`
/// returned at once, so the poll spun, and on the cooperative scheduler it took half of every slice
/// its child ran. nimony's build spent over half its time there (#1930). Now `nanosleep` parks the
/// process (the compute shim's row 47).
///
/// Every engine runs the tree to the child's status. The threaded engines sleep in real time, so
/// their count is the child's run time in milliseconds. The cooperative scheduler (the bytecode
/// engine) sleeps on its logical clock, which moves with the child's work, one ns per op (#2224), so
/// its count is the child's work in logical milliseconds: a handful, and the same on every run.
#[test]
fn a_nim_process_that_polls_its_child_sleeps() {
    let Some(path) = toolchain_path() else {
        eprintln!("SKIP a_nim_process_that_polls_its_child_sleeps (no toolchain)");
        return;
    };
    // Long enough to need several of the cooperative scheduler's slices.
    let child = link_posix_program(
        &path,
        "import std/syncio\n\
         var s = 0\n\
         for i in 0 ..< 400_000:\n\
         \x20 s = s xor (i * 7)\n\
         write(stdout, \"child:\" & $(s and 1) & \"|\")\n\
         quit(3)\n",
    );
    // nifmake's `waitForAnyJob`, with its `sleep` (patches/nimony/nifmake-builds-with-nimony.patch)
    // and its `startProcess` options.
    let parent = link_posix_program(
        &path,
        "import std/[syncio, osproc]\n\
         import std/posix/posix\n\
         proc sleep(ms: int) =\n\
         \x20 var req = Timespec(tv_sec: posix.Time(ms div 1000), tv_nsec: (ms mod 1000) * 1_000_000)\n\
         \x20 var rem = Timespec()\n\
         \x20 discard nanosleep(req, rem)\n\
         var polls = 0\n\
         var code = -1\n\
         try:\n\
         \x20 let p = startProcess(\"bin/child\", options = {poStdErrToStdOut, poParentStreams, poEvalCommand})\n\
         \x20 while running(p):\n\
         \x20   inc polls\n\
         \x20   sleep 1\n\
         \x20 code = peekExitCode(p)\n\
         except:\n\
         \x20 quit(9)\n\
         write(stdout, \"polls:\" & $polls & \"|exit:\" & $code)\n",
    );
    let sh = posix_sh();
    for engine in [temen_run::Backend::Bytecode, temen_run::Backend::Jit] {
        let posix = temen_posix::Posix::new_runtime(0, 0, Vec::new());
        let run = temen_run::nim_noc_run(
            parent.clone(),
            &posix,
            &["parent".to_string()],
            &temen_run::ExecGrants {
                commands: &[command("/bin/sh", &sh), command("bin/child", &child)],
                built: false,
            },
            engine,
            None,
            None,
        );
        assert!(
            run.as_ref().is_ok_and(is_clean_exit),
            "{engine:?}: the parent ran to completion: {run:?}"
        );
        let out = String::from_utf8_lossy(&posix.stdout()).into_owned();
        let polls = out
            .split("polls:")
            .nth(1)
            .and_then(|s| s.split('|').next())
            .and_then(|n| n.parse::<u64>().ok())
            .unwrap_or_else(|| panic!("{engine:?}: no poll count in {out:?}"));
        assert!(
            out.starts_with("child:") && out.ends_with("|exit:3"),
            "{engine:?}: the parent saw its child's own status: {out:?}"
        );
        if engine == temen_run::Backend::Bytecode {
            assert!(
                (1..=64).contains(&polls),
                "{engine:?}: the parent sleeps between polls, and does not spin: {polls} polls"
            );
        }
        eprintln!("{engine:?}: {polls} poll(s)");
    }
}

/// An `execve`'d nim program's heap **grows past its window** too, and survives a fork: the image
/// that replaces a process holds the process's own memory authority over its window, not a carve
/// of its backed prefix (#763). nimsem is such a program — `nifmake` runs it through `/bin/sh` —
/// and ran out of memory on its largest module once the heap outgrew the window. Here the command
/// allocates more than its whole window, shells out, allocates as much again and reads both.
#[test]
fn an_execd_nim_programs_heap_grows_past_its_window() {
    let Some(path) = toolchain_path() else {
        eprintln!("SKIP an_execd_nim_programs_heap_grows_past_its_window (no toolchain)");
        return;
    };
    const N: u64 = 3_000_000;
    let child = link_posix_program(
        &path,
        "import std/syncio\nimport std/cmdline\n\
         write(stdout, \"child:\" & paramStr(1) & \"|\")\n\
         quit(3)\n",
    );
    let grower = link_posix_program(
        &path,
        "import std/syncio\nimport std/os\n\
         var s = newSeq[int](3_000_000)\n\
         s[2_999_999] = 7\n\
         let rc = execShellCmd(\"bin/child hi\")\n\
         var t = newSeq[int](3_000_000)\n\
         t[2_999_999] = 5\n\
         write(stdout, \"grower:\" & $rc & \"|\" & $(s[2_999_999] + t[2_999_999]) & \"|\")\n\
         quit(4)\n",
    );
    let parent = link_posix_program(
        &path,
        "import std/syncio\nimport std/os\n\
         let rc = execShellCmd(\"bin/grower\")\n\
         write(stdout, \"parent:\" & $rc)\n",
    );
    // The command runs in the window of the process it replaces — the parent's, through the shell.
    let window = 1u64 << parent.memory.expect("a window").size_log2;
    assert!(
        window < N * 8,
        "one seq ({} MiB) must not fit the window ({} MiB), or nothing grows",
        (N * 8) >> 20,
        window >> 20
    );
    let sh = posix_sh();
    for engine in [temen_run::Backend::Bytecode, temen_run::Backend::Jit] {
        let posix = temen_posix::Posix::new_runtime(0, 0, Vec::new());
        let run = temen_run::nim_noc_run(
            parent.clone(),
            &posix,
            &["parent".to_string()],
            &temen_run::ExecGrants {
                commands: &[
                    command("/bin/sh", &sh),
                    command("bin/child", &child),
                    command("bin/grower", &grower),
                ],
                built: false,
            },
            engine,
            None,
            None,
        );
        let crashed = temen_run::last_twin_traps();
        assert!(
            crashed.is_empty(),
            "{engine:?}: a command crashed:\n{}",
            crashed
                .iter()
                .map(|(pid, t)| format!("pid {pid}: {t:?}"))
                .collect::<Vec<_>>()
                .join("\n")
        );
        assert!(
            run.as_ref().is_ok_and(is_clean_exit),
            "{engine:?}: the parent ran to completion: {run:?}"
        );
        assert_eq!(
            String::from_utf8_lossy(&posix.stdout()),
            "child:hi|grower:3|12|parent:4",
            "{engine:?}: the command grew its heap past the window, shelled out, grew it again, and \
             exited with its own status (127 was nim's out-of-memory abort)"
        );
    }
}

/// #763 — **a nim program reads a command's output** (`osproc.execCmdEx`): how nimony's compile-time
/// evaluation runs the program it built for a `const` and reads its answer, and how it builds that
/// program in the first place. Unlike `execShellCmd`, the child's stdin, stdout and stderr are
/// pipes (`startProcess` without `poParentStreams`): the parent reads the child's stdout until EOF
/// and reaps its exit code. The second command is the shell's own builtins: the shell itself writes
/// the pipe, a core pipe, whose redirect tag its shim used to drop as a failed write (#2371).
#[test]
fn nim_reads_a_commands_output_through_execcmdex() {
    let Some(path) = toolchain_path() else {
        eprintln!("SKIP nim_reads_a_commands_output_through_execcmdex (no toolchain)");
        return;
    };
    let child = link_posix_program(
        &path,
        "import std/syncio\nimport std/cmdline\n\
         write(stdout, \"child:\" & paramStr(1) & \"\\n\")\n\
         quit(3)\n",
    );
    let parent = link_posix_program(
        &path,
        "import std/syncio\nimport std/osproc\n\
         try:\n\
         \x20 for cmd in [\"bin/child hi\", \"echo builtin; exit 4\"]:\n\
         \x20   let (outp, rc) = execCmdEx(cmd)\n\
         \x20   write(stdout, \"parent:\" & $rc & \"|\" & outp)\n\
         except ErrorCode as e:\n\
         \x20 write(stdout, \"parent raised:\" & $e)\n",
    );
    let sh = posix_sh();
    for engine in [temen_run::Backend::Bytecode, temen_run::Backend::Jit] {
        let posix = temen_posix::Posix::new_runtime(0, 0, Vec::new());
        let run = temen_run::nim_noc_run(
            parent.clone(),
            &posix,
            &["parent".to_string()],
            &temen_run::ExecGrants {
                commands: &[command("/bin/sh", &sh), command("bin/child", &child)],
                built: false,
            },
            engine,
            None,
            None,
        );
        assert!(
            run.as_ref().is_ok_and(is_clean_exit),
            "{engine:?}: the parent ran to completion: {run:?}"
        );
        assert_eq!(
            String::from_utf8_lossy(&posix.stdout()),
            "parent:3|child:hi\nparent:4|builtin\n",
            "{engine:?}: the parent read each command's output and its exit code (stderr: {:?})",
            String::from_utf8_lossy(&posix.stderr())
        );
    }
}

/// #1668 — **a nim program forks and execs a nim program**, the shape every nimony compiler phase
/// uses to reach the next one (`os.execShellCmd` is fork + `execve` + `waitpid`, inlined).
///
/// Both halves used to be impossible for the same reason: a nim program's POSIX imports were
/// nimony's mangled leaf names, which only temen-run's root linker could match, and exec admitted only
/// the chibicc child-entry shape. Now the POSIX runtime forwards every leaf to the personality's own
/// op names — the parent imports exactly what a C command does — and exec admits a powerbox `_start`.
/// So this exercises the whole chain: the parent binds at root; its twin execs; the child's manifest
/// binds against the personality the exec carried, with no host-side table in sight; the child reads
/// the argv `execve` wrote; and the parent reaps the child's own status.
#[test]
fn nim_forks_and_execs_a_nim_program() {
    let Some(path) = toolchain_path() else {
        eprintln!("SKIP nim_forks_and_execs_a_nim_program (no toolchain)");
        return;
    };
    let link = |src: &str| link_posix_program(&path, src);
    let child = link(
        "import std/syncio\nimport std/cmdline\n\
         write(stdout, \"child:\" & paramStr(1) & \"|\")\n\
         quit(7)\n",
    );
    // `execShellCmd`'s own sequence (std/os), pointed at the child instead of a shell.
    let parent = link(
        "import std/syncio\nimport std/posix/posix\n\
         var path = \"/bin/child\"\n\
         var arg1 = \"hi\"\n\
         let argv = cast[ptr UncheckedArray[nil cstring]](alloc0(3 * sizeof(cstring)))\n\
         argv[0] = path.toCString\n\
         argv[1] = arg1.toCString\n\
         argv[2] = nil.cstring\n\
         let pid = fork()\n\
         if pid == Pid(0):\n\
         \x20 discard execve(path.toCString, cast[CCharArray](argv), cast[CCharArray](posix_environ))\n\
         \x20 exitnow(127'i32)\n\
         var status: cint = 0'i32\n\
         if waitpid(pid, status, 0'i32).int < 0:\n\
         \x20 write(stdout, \"waitpid failed\")\n\
         else:\n\
         \x20 write(stdout, \"parent:\" & $WEXITSTATUS(status))\n",
    );
    for engine in [temen_run::Backend::Bytecode, temen_run::Backend::Jit] {
        let posix = temen_posix::Posix::new_runtime(0, 0, Vec::new());
        let run = temen_run::nim_noc_run(
            parent.clone(),
            &posix,
            &["parent".to_string()],
            &temen_run::ExecGrants {
                commands: &[command("/bin/child", &child)],
                built: false,
            },
            engine,
            None,
            None,
        );
        assert!(
            run.as_ref().is_ok_and(is_clean_exit),
            "{engine:?}: the parent ran to completion: {run:?}"
        );
        assert_eq!(
            String::from_utf8_lossy(&posix.stdout()),
            "child:hi|parent:7",
            "{engine:?}: the child ran with the argv execve wrote, and the parent reaped its own \
             exit status"
        );
    }
}

#[test]
fn nim_reads_and_writes_files_through_the_posix_personality() {
    let Some(path) = toolchain_path() else {
        eprintln!("SKIP: nimony toolchain not found (set NIMONY_BIN/NIM_BIN or install on PATH)");
        return;
    };
    let mods = compile_to_leng(
        &path,
        "import std/syncio\n\
         try:\n\
         \x20 let s = readFile(\"/in.txt\")\n\
         \x20 write(stdout, s)\n\
         \x20 writeFile(\"/out.txt\", s & \"!\")\n\
         except:\n\
         \x20 write(stdout, \"IO FAILED\")\n",
    );
    let units: Vec<temen_leng::WholeModule> = mods
        .iter()
        .map(|(stem, src)| temen_leng::WholeModule { stem, src })
        .collect();
    let m = temen_leng::link_nim(
        &units,
        Edge::Posix(px_vtable()),
        None,
        &[],
        temen_leng::Build::default(),
    )
    .unwrap_or_else(|e| panic!("posix-route link: {e}"));
    temen_verify::verify_module(&m).unwrap_or_else(|e| panic!("verify: {e:?}"));
    let posix = run_io_capture(
        &m,
        temen_run::Backend::Bytecode,
        &[],
        &[("/in.txt", b"hello from the memfs")],
    );
    assert_eq!(
        String::from_utf8_lossy(&posix.stdout()),
        "hello from the memfs",
        "the guest read a seeded memfs file and printed it"
    );
    assert_eq!(
        posix.read_file("/out.txt").as_deref(),
        Some(b"hello from the memfs!".as_slice()),
        "the guest wrote a new memfs file"
    );
}

/// **#763 spike — `nifler2` through the no-C path.** The retired LLVM route built `nifler.temen`
/// `nifler.nim → (stock nim c) → C → clang → bitcode → temen-llvm-translate`, and that clang hop was
/// exactly the "no C compiler" dependency the capstone existed to remove. v0.6.2 ships **nifler2**,
/// which hexer's own builder calls "a NIMONY program" — it has no stock-compiler dependency, so it
/// can go `nimony c → Leng → link_nim` with no C anywhere.
///
/// This compiles the real `src/nifler2/nifler2.nim` **in the nimony tree** (its imports are relative,
/// so it cannot be copied into a scratch dir the way [`compile_to_leng`] does for a source string)
/// and links its whole `.x.nif` closure. It is the same route as the corpus — `program_modules` then
/// `link_nim` — parameterized by *where the source lives*, not a second copy of it.
///
/// Gated on `NIM_NIFLER2=1`: the compile is minutes and the closure is 10× the corpus, far past what
/// the per-PR suite should carry. Reports how far it gets rather than asserting, until it lands.
///
/// **Where it stands:** `nifler2 parse /in.nim /out.nif` writes a `.nif` **byte-identical** to the
/// native binary's, and so does `hexer` on a real module (374 bytes) — the phases below the Leng
/// backend compile with no C compiler anywhere. `nimsem` links (12.7k funcs), verifies, and matches
/// native on its own argv handling; driving it over a whole module is the open end.
///
/// Getting here took nine edges, each of which looked like the last one's cause. Three were argv and
/// stdout-stub shaped: `argc = 0` (`_start` passed no argv, so `getopt()` saw nothing), then
/// `cannot read the input file` from the stdout-only edge's `sysOpen` stub, then the same
/// message from `getcwd` returning NULL. The other six were the **bottom edge under a real
/// personality** (#1595): `fstat` stubbed to 0 (so every mapped file looked empty), `mmap` ignoring
/// its `fd` (so a file mapping was uninitialized heap), `std/posix`'s own `open` left on the shim
/// (so `readFile` worked while mapping the same file failed), relative paths never resolved against
/// the cwd, `mmap` returning unaligned memory (so nim's `pageAddr(p) = p & ~0xFFF` found the wrong
/// chunk header), and `rename`/`unlink` stubbed (so nim's atomic temp-then-rename write failed
/// *after* the compile succeeded). Two memory hypotheses were tested and disproved early (run window
/// 64 MiB/256 MiB/1 GiB, heap 11 MiB → 251 MiB, all identical), which is what pointed at the bottom
/// edge rather than the sizing.
///
/// **Knobs**, for bisecting from the outside: `NIM_NIFLER2_SRC` picks a different in-tree program
/// (a smaller probe against the same parser, or another phase — `src/lengc/shoggoth/shoggoth.nim`,
/// `src/nimony/nimsem.nim`), `NIM_NIFLER2_ARGS` the guest's argv, `NIM_NIFLER2_SEED` the inputs to
/// seed into both the guest memfs and the oracle's cwd (so a phase is driven over **real work**
/// rather than an argv it rejects), `NIM_NIFLER2_OUT` the file to compare, `NIM_NIFLER2_SL` the
/// window.
#[test]
fn nifler2_links_through_leng() {
    if std::env::var("NIM_NIFLER2").is_err() {
        eprintln!("SKIP nifler2_links_through_leng (set NIM_NIFLER2=1)");
        return;
    }
    let Some(path) = toolchain_path() else {
        eprintln!("SKIP nifler2_links_through_leng (no nimony toolchain)");
        return;
    };
    // The nimony source root is the parent of the `bin/` the toolchain lives in.
    let bin = std::env::var("NIMONY_BIN").expect("NIMONY_BIN");
    let root = std::path::Path::new(&bin).parent().expect("nimony root");
    // `NIM_NIFLER2_SRC` points at a different program in the same tree — a smaller probe against the
    // same parser, compiled and linked by this one route rather than a copy of it.
    let rel = std::env::var("NIM_NIFLER2_SRC").unwrap_or_else(|_| "src/nifler2/nifler2.nim".into());
    let src = root.join(&rel);
    if !src.exists() {
        eprintln!("SKIP nifler2_links_through_leng ({src:?} absent — v0.6.2+ only)");
        return;
    }
    // One output path **per source**. A shared path is a stale-oracle trap: `nimony c` is cached, so
    // a probe whose binary is already up to date rewrites nothing, and the native side of the
    // comparison is then whichever program the *previous* probe built — a hexer run leaves a hexer
    // binary that the next nifler2 run happily diffs against. Name the binary after the source.
    let out = std::env::temp_dir().join(format!(
        "nifler2_spike_bin_{}",
        rel.replace(['/', '\\', '.'], "_")
    ));
    let started = std::time::Instant::now();
    let st = Command::new("nimony")
        .args([
            "c",
            "-d:release",
            "--silentMake",
            &format!("--out:{}", out.display()),
            &rel,
        ])
        .current_dir(root)
        .env("PATH", &path)
        .output()
        .expect("run nimony on nifler2");
    assert!(
        st.status.success(),
        "nimony c nifler2 failed:\n{}\n{}",
        String::from_utf8_lossy(&st.stdout),
        String::from_utf8_lossy(&st.stderr)
    );
    eprintln!("  nifler2: nimony c ok in {}s", started.elapsed().as_secs());

    // The tree has one shared `nimcache` and nimony takes no `--nimcache`, so it holds the modules of
    // every program ever built there: hexer's, a previous probe's, each plugin's. The link manifest
    // of the binary just built names this program's own (`program_modules`). Matching on the binary,
    // not on the newest `main`, matters because `nimony c` is cached: a run whose output is already
    // up to date rewrites nothing, and the newest program would then be whichever was built last.
    let bin = out
        .file_name()
        .and_then(|n| n.to_str())
        .expect("binary name");
    let mods = program_modules(&root.join("nimcache"), bin, "x");
    assert!(
        !mods.is_empty(),
        "no link manifest in the nimcache names `{bin}`"
    );
    eprintln!("  nifler2: {} modules in the Leng closure", mods.len());
    if let Ok(want) = std::env::var("NIM_CLOSURE_HAS") {
        eprintln!(
            "  nifler2: closure contains `{want}`: {}",
            mods.iter().any(|(s, _)| *s == want)
        );
    }
    let units: Vec<temen_leng::WholeModule> = mods
        .iter()
        .map(|(stem, src)| temen_leng::WholeModule { stem, src })
        .collect();
    // The **POSIX edge**, not the capability edge: that one has no files (`sysOpen` → `-1`), so a
    // program that reads a file cannot work on it at all. The POSIX edge forwards the true syscalls to
    // the personality's own op names, which `run_io_capture` binds to `temen_posix`'s real fd ops over
    // an in-memory filesystem — the same route `run_io_program` already uses for stdout, with files.
    match temen_leng::link_nim(
        &units,
        Edge::Posix(px_vtable()),
        guest_libc().as_deref(),
        &[],
        temen_leng::Build::default(),
    ) {
        Ok(m) => {
            dump_module("nifler2", &m);
            let v = temen_verify::verify_module(&m);
            eprintln!(
                "  nifler2: LINKED — {} funcs, {} imports, verify {:?}",
                m.funcs.len(),
                m.imports.len(),
                v.map(|_| "ok")
            );
            // The personality's own ops and the core's memory ops are *meant* to survive here — they
            // bind by name at instantiation. Anything else is a leaf nothing serves.
            let unbound = posix_unbound(&m);
            eprintln!(
                "  nifler2: imports: {:?}",
                m.imports.iter().map(|i| &i.name).collect::<Vec<_>>()
            );
            if !unbound.is_empty() {
                eprintln!("  nifler2: unbound leaves: {}", unbound.join(", "));
                return;
            }
            if let Some(mem) = m.memory.as_ref() {
                let win = 1u64 << mem.size_log2;
                let brk = temen_ir::powerbox_entry_sp(&m) + temen_ir::POWERBOX_STACK_RESERVE;
                eprintln!(
                    "  nifler2: window 2^{} = {} MiB · heap [{}, {}) = {} MiB",
                    mem.size_log2,
                    win >> 20,
                    brk,
                    win,
                    (win - brk) >> 20
                );
            }
            nifler2_run_vs_native(&m, &out);
        }
        Err(e) => eprintln!("  nifler2: LINK FAILED — {e}"),
    }
}

/// Drive the Temen-linked nifler2 over an in-memory fs and diff its `.nif` against the **native**
/// nifler2 binary the same `nimony c` just produced.
///
/// The guest runs on the **POSIX personality** ([`run_io_capture`]): the retained `sysOpen`/
/// `sysRead`/`sysWrite`/`sysClose`/`sysLseek` leaves bind to `temen_posix`'s real fd ops over an
/// in-memory filesystem seeded with the input, and the argv `_start` now marshals reaches nifler2's
/// own `paramStr` — the two things this route needed that the stdout-only edge of the time could
/// never supply.
#[cfg(test)]
fn nifler2_run_vs_native(m: &temen_ir::Module, native_bin: &std::path::Path) {
    use temen_run::Backend;
    const SRC: &str = "let x = 5\n";

    // Native oracle: run in a scratch cwd with the input named `in.nim`, so the path nifler2 embeds
    // in the NIF header matches what the guest sees at `/in.nim` (`fs::norm` strips the leading `/`).
    let dir = std::env::temp_dir().join("nifler2_oracle");
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("mk oracle dir");
    std::fs::write(dir.join("in.nim"), SRC).expect("write in.nim");
    // Extra inputs, so a phase can be driven over **real work** rather than an argv it rejects.
    // `NIM_NIFLER2_SEED=/a.nif=/host/a.nif,/b.nif=…` seeds each into the guest memfs *and* drops it
    // in the oracle's cwd under the same basename, so both sides read identical bytes. Without it a
    // hexer/nimsem/lengc probe only ever compares a usage message: proof that the phase starts and
    // exits like native, not that it compiles like native.
    let extra: Vec<(String, Vec<u8>)> = std::env::var("NIM_NIFLER2_SEED")
        .unwrap_or_default()
        .split(',')
        .filter(|e| !e.is_empty())
        .map(|e| {
            let (guest, host) = e.split_once('=').expect("seed is guestpath=hostpath");
            let bytes = std::fs::read(host).unwrap_or_else(|e| panic!("read seed {host}: {e}"));
            // Mirror the guest path's **whole shape** into the oracle cwd, not just its basename: a
            // compiler phase looks for its inputs where its config says they live (`nimcache/x.p.nif`),
            // so flattening to a basename would have the two sides read different trees.
            let rel = guest.trim_start_matches('/');
            let at = dir.join(rel);
            if let Some(p) = at.parent() {
                std::fs::create_dir_all(p).expect("mk oracle seed dir");
            }
            std::fs::write(&at, &bytes).expect("write oracle seed");
            (guest.to_string(), bytes)
        })
        .collect();
    // The oracle runs the **same argv** the guest gets (minus `argv[0]`), so a probe program with no
    // arguments is its own oracle on stdout and `nifler2 parse` is one on the written file.
    let argv: Vec<String> = std::env::var("NIM_NIFLER2_ARGS")
        .unwrap_or_else(|_| "nifler2 parse in.nim out.nif".into())
        .split_whitespace()
        .skip(1)
        .map(|a| {
            // The guest reads absolute memfs paths; the oracle runs in a real cwd. Rewrite each
            // seeded path to its basename so both sides name the same bytes.
            let mut a = a
                .replace("/in.nim", "in.nim")
                .replace("/out.nif", "out.nif");
            for (guest, _) in &extra {
                a = a.replace(guest.as_str(), guest.trim_start_matches('/'));
            }
            a
        })
        .collect();
    // The oracle runs under the **toolchain's own PATH**: a phase is allowed to shell out to a
    // sibling (nimsem runs `nifler` to parse a dependency), and without this the native side fails
    // with `/bin/sh: nifler: not found` while the guest fails for an unrelated reason — two
    // different failures compared against each other, which is not an oracle.
    let mut oracle = Command::new(native_bin);
    oracle.args(&argv).current_dir(&dir);
    if let Some(p) = toolchain_path() {
        oracle.env("PATH", p);
    }
    let st = oracle.output().expect("run native nifler2");
    if !st.status.success() {
        eprintln!(
            "  nifler2: native oracle failed: {}",
            String::from_utf8_lossy(&st.stderr)
        );
    }
    // Which file the run is expected to produce — `out.nif` unless the caller's argv names another.
    let out_name = std::env::var("NIM_NIFLER2_OUT").unwrap_or_else(|_| "out.nif".into());
    let want = std::fs::read(dir.join(&out_name)).unwrap_or_default();
    if !st.stdout.is_empty() {
        eprintln!(
            "  nifler2: native stdout {:?}",
            elide(&String::from_utf8_lossy(&st.stdout))
        );
    }

    // `NIM_NIFLER2_SL` overrides the window so the need can be *measured* rather than argued — the
    // same knob #1591 wanted and did not have. The run takes the module's own window, so it is set
    // there.
    let mut m = m.clone();
    if let Some(size_log2) = std::env::var("NIM_NIFLER2_SL")
        .ok()
        .and_then(|v| v.parse().ok())
    {
        m.memory = Some(temen_ir::Memory { size_log2 });
    }
    let args = std::env::var("NIM_NIFLER2_ARGS")
        .unwrap_or_else(|_| "nifler2 parse /in.nim /out.nif".into());
    let argv: Vec<&str> = args.split_whitespace().collect();
    let mut seeds: Vec<(&str, &[u8])> = vec![("/in.nim", SRC.as_bytes())];
    seeds.extend(extra.iter().map(|(g, b)| (g.as_str(), b.as_slice())));
    let seeded: std::collections::HashSet<String> =
        seeds.iter().map(|(p, _)| (*p).to_string()).collect();
    let posix = run_io_capture(&m, Backend::Bytecode, &argv, &seeds);
    let out = posix.stdout();
    if !out.is_empty() {
        eprintln!(
            "  nifler2: stdout {:?}",
            elide(&String::from_utf8_lossy(&out))
        );
    }
    // **And stderr**, which this probe used to throw away. nim's `quit(msg)` writes its message
    // there, so a phase that rejected its input exited cleanly with an empty stdout and no output
    // file, and the only thing the probe could say was "wrote no output" — the diagnosis was sitting
    // in a buffer nobody read. Every phase failure this probe has chased so far was a run that told
    // you what was wrong if you listened on the right fd.
    let err = posix.stderr();
    if !err.is_empty() {
        eprintln!(
            "  nifler2: stderr {:?}",
            elide(&String::from_utf8_lossy(&err))
        );
    }
    // **Assert**, do not narrate. Every arm here used to be an `eprintln!`, `DIFFERS` included, so
    // the run reported success whatever came out — the headline "byte-identical" line was a print
    // statement and the probe could not fail on a wrong answer. A comparison that cannot fail is not
    // a comparison.
    if want.is_empty() {
        // A program invoked with no file to write (`hexer` with no args) is its own oracle on
        // stdout: native and Temen ran the same argv, so the bytes must match.
        assert_eq!(
            String::from_utf8_lossy(&out),
            String::from_utf8_lossy(&st.stdout),
            "stdout must match native (no output file to compare)"
        );
        eprintln!(
            "  nifler2: ✅ stdout BYTE-IDENTICAL to native ({} bytes) — compiled with no C \
             compiler, running on Temen",
            out.len()
        );
        return;
    }
    match posix.read_file(&format!("/{out_name}")) {
        None => panic!(
            "wrote no /{out_name}, but native wrote {} bytes\n    guest stdout: {:?}\n    \
             guest stderr: {:?}\n    the guest wrote: {:?}",
            want.len(),
            elide(&String::from_utf8_lossy(&out)),
            elide(&String::from_utf8_lossy(&err)),
            posix
                .file_names()
                .into_iter()
                .filter(|n| !seeded.contains(n))
                .collect::<Vec<_>>(),
        ),
        Some(got) if got == want => eprintln!(
            "  nifler2: ✅ BYTE-IDENTICAL to native ({} bytes) — the real Nim parser, compiled with \
             no C compiler, runs on Temen",
            got.len()
        ),
        Some(got) => panic!(
            "DIFFERS — temen {} bytes, native {} bytes\n    temen:  {:?}\n    native: {:?}",
            got.len(),
            want.len(),
            elide(&String::from_utf8_lossy(&got)),
            elide(&String::from_utf8_lossy(&want))
        ),
    }
}

// -------------------------------------------------------------------------------------------------
// #2202: a Nim domain and a C domain share a ring in a region, as a Nim guest beside other domains
// would. Each runs in a window of its own, and the region is the only memory they share.
// -------------------------------------------------------------------------------------------------

/// The messages the ring carries, which both sources spell out as `Count`/`COUNT`.
const RING_COUNT: i64 = 10_000;

/// The Nim producer. It publishes `Count` messages into a 16-slot ring in the region, which the
/// parent maps at `RingAt` in its window, through `system`'s atomics (the compute shim's leaves).
/// A message is three words that must agree, and both sides count `inflight` with atomic adds, so a
/// torn message, a lost one and a lost update each show. When the ring is full it parks on the
/// consumer's counter, through a futex pair the test serves ([`RING_GLUE`]). nimony also links the
/// program natively, where that pair has no definition; the native binary never runs, so its linker
/// is told to leave them unresolved.
const RING_PRODUCER: &str = r#"
const
  RingAt = 0x800000
  Slots = 16
  Count = 10000

type
  Msg = object
    seq, inv, sq: int
  Ring = object
    head, tail, inflight: int
    msgs: array[Slots, Msg]

{.passL: "-Wl,--unresolved-symbols=ignore-all".}
proc ringWait(p: ptr int; seen: int) {.importc.}
proc ringWake(p: ptr int) {.importc.}

proc produce(x: int): int {.exportc.} =
  let r = cast[ptr Ring](RingAt)
  for i in 0 ..< Count:
    var t = atomicLoadN(addr r.tail, ATOMIC_ACQUIRE)
    while i - t >= Slots:
      ringWait(addr r.tail, t)
      t = atomicLoadN(addr r.tail, ATOMIC_ACQUIRE)
    let m = addr r.msgs[i mod Slots]
    m.seq = i
    m.inv = not i
    m.sq = i * i
    discard atomicAddFetch(addr r.inflight, 1, ATOMIC_SEQ_CST)
    atomicStoreN(addr r.head, i + 1, ATOMIC_RELEASE)
    ringWake(addr r.head)
  result = Count
"#;

/// The producer's futex pair, and its child entry, which calls `produce`. `produce` keeps every local
/// in a slot, so it takes no stack pointer: its loop counter's `inc`, once nimony inlines it, is a
/// dereference of the counter's address, which temen-leng reads as the counter itself (#2685). Each
/// side re-checks before it waits, so no wake is lost; a wait that still runs 30 s traps (the
/// consumer returns -1), so a broken wake fails rather than hangs.
const RING_GLUE: &str = r#"import 0 "produce" (i64) -> (i64)
func (i64, i64) -> () {
block 0 (p: i64, seen: i64) {
  e = i32.wrap_i64 seen
  t = i64.const 30000000000
  st = i32.atomic.wait p e t
  two = i32.const 2
  late = i32.eq st two
  br_if late 1() 2()
  }
block 1 () {
  unreachable
  }
block 2 () {
  return
  }
}
func (i64) -> () {
block 0 (p: i64) {
  one = i32.const 1
  n = atomic.notify p one
  return
  }
}
func (i64) -> (i64) {
block 0 (x: i64) {
  r = call.import 0 (x)
  return r
  }
}
"#;

/// The C consumer, a chibicc `--child-entry` program. It takes the messages in order from the ring,
/// which the parent maps at `RING_AT` in its window, and returns how many were wrong, plus a
/// million if `inflight` did not come back to 0; -1 if a wait ran 30 s.
const RING_CONSUMER: &str = r#"
#define RING_AT 0x10000L
#define SLOTS 16
#define COUNT 10000
struct msg { long seq, inv, sq; };
struct ring { long head, tail, inflight; struct msg msgs[SLOTS]; };
int __vm_wait32(void *p, int expected, long timeout_ns);
int __vm_notify(void *p, int count);
long __vm_atomic_load(void *p);
void __vm_atomic_store(void *p, long v);
long __vm_atomic_add(void *p, long v);

int main(void) {
  struct ring *r = (struct ring *)RING_AT;
  long bad = 0;
  for (long i = 0; i < COUNT; i++) {
    long h = __vm_atomic_load(&r->head);
    while (h <= i) {
      if (__vm_wait32(&r->head, (int)h, 30000000000L) == 2) return -1;
      h = __vm_atomic_load(&r->head);
    }
    struct msg *m = &r->msgs[i % SLOTS];
    if (m->seq != i || m->inv != ~i || m->sq != i * i) bad++;
    __vm_atomic_add(&r->inflight, -1);
    __vm_atomic_store(&r->tail, i + 1);
    __vm_notify(&r->tail, 1);
  }
  if (__vm_atomic_load(&r->inflight) != 0) bad += 1000000;
  return bad;
}
"#;

#[path = "../../temen-runtime/tests/support/rec.rs"]
mod rec;

/// The parent, over `(Instantiator, AddressSpace, Nim producer, C module, Budget)`: it mints a 64 KiB
/// region, spawns the Nim child (the producer's image, its 16 MiB window, the region at 8 MiB) and
/// the C child (its 128 KiB window, the region at 64 KiB, above its data and stack), each detached
/// from a spawn record of its own (the Nim child's at 17408, the C child's at 17536) with the region
/// pre-mapped, and returns both children's results. A pre-map must lie inside the window the child's
/// module declares.
fn ring_parent() -> temen_ir::Module {
    let nim_child = temen_ir::SpawnRec {
        size_log2: 24,
        child_off: 8388608,
        ..temen_ir::SpawnRec::default()
    };
    let c_child = temen_ir::SpawnRec {
        size_log2: 17,
        child_off: 65536,
        ..temen_ir::SpawnRec::default()
    };
    let text = format!(
        "memory 17
func (i32, i32, i32, i32, i32) -> (i64, i64) {{
block 0 (inst: i32, aspace: i32, nim: i32, c: i32, budget: i32) {{
  len = i64.const 65536
  region = call.cap 3 4 (i64) -> (i64) aspace (len)
  rh = i32.wrap_i64 region
  nma = i64.const {nim_module}
  i32.store nma nim
  nba = i64.const {nim_budget}
  i32.store nba budget
  nra = i64.const {nim_region}
  i32.store nra rh
  nrec = i64.const 17408
  pn = call.cap 6 0 (i64) -> (i32) inst (nrec)
  cma = i64.const {c_module}
  i32.store cma c
  cba = i64.const {c_budget}
  i32.store cba budget
  cra = i64.const {c_region}
  i32.store cra rh
  crec = i64.const 17536
  pc = call.cap 6 0 (i64) -> (i32) inst (crec)
  jn_st, jn = call.cap 6 1 (i32) -> (i64, i64) inst (pn)
  jc_st, jc = call.cap 6 1 (i32) -> (i64, i64) inst (pc)
  return jn, jc
  }}
}}
{nim_rec}{c_rec}",
        nim_module = 17408 + temen_ir::SpawnRec::MODULE_AT,
        nim_budget = 17408 + temen_ir::SpawnRec::BUDGET_AT,
        nim_region = 17408 + temen_ir::SpawnRec::REGION_AT,
        c_module = 17536 + temen_ir::SpawnRec::MODULE_AT,
        c_budget = 17536 + temen_ir::SpawnRec::BUDGET_AT,
        c_region = 17536 + temen_ir::SpawnRec::REGION_AT,
        nim_rec = rec::segment(17408, &nim_child),
        c_rec = rec::segment(17536, &c_child),
    );
    let m = temen_text::parse_module(&text).expect("parse the parent");
    temen_verify::verify_module(&m).expect("verify the parent");
    m
}

/// #2202's acceptance: a Nim domain and a C domain move 10,000 messages through a 16-slot ring in a
/// region they share, on the tree-walker, the bytecode engine and the JIT. Both sides wait and wake
/// each other as the ring fills and drains. No message may be lost or torn, and `inflight`, which
/// each side updates with atomic adds, must come back to 0. On the tree-walker and the JIT the two
/// domains run on threads of their own, at the same time.
#[test]
fn a_nim_domain_and_a_c_domain_share_a_ring() {
    let Some(path) = toolchain_path() else {
        eprintln!("SKIP: nimony toolchain not found (set NIMONY_BIN/NIM_BIN or install on PATH)");
        return;
    };
    let mods = compile_to_leng(&path, RING_PRODUCER);
    // `child_image_at` puts the child's bootstrap in function 0, so function 0 must be a proc nothing
    // calls. It is the first unit's first proc: the program module comes first, and its first proc is
    // `produce`, which the glue calls. A unit of one empty proc takes the slot instead.
    let reserved = temen_leng::WholeModule {
        stem: "reserved",
        src: "(stmts (proc :reserved.0. . . . (stmts)))",
    };
    let units: Vec<temen_leng::WholeModule> = std::iter::once(reserved)
        .chain(
            mods.iter()
                .map(|(stem, src)| temen_leng::WholeModule { stem, src }),
        )
        .collect();
    let shim = temen_leng::nim_compute_shim_unit(&units).expect("compute shim unit");
    // nimony names a C import `<name>.0.`.
    let glue = temen_ir::LinkUnit {
        module: temen_text::parse_module(RING_GLUE).expect("parse the glue"),
        exports: vec![
            ("ringWait.0.".into(), 0),
            ("ringWake.0.".into(), 1),
            ("ringProducer".into(), 2),
        ],
        ..Default::default()
    };
    let nim = temen_leng::link_whole_with_runtime(&units, vec![shim, glue])
        .unwrap_or_else(|e| panic!("link the producer: {e}"));
    dump_module("ring_producer", &nim);
    temen_verify::verify_module(&nim).unwrap_or_else(|e| panic!("verify the producer: {e:?}"));
    let entry = nim
        .exports
        .iter()
        .find(|e| e.name == "ringProducer")
        .expect("the producer's entry")
        .func;
    // #2219: the child runs a module, from its function 0: the producer's image.
    let producer = temen_ir::child_image_at(&nim, entry).expect("the producer's image");
    let c = chibicc_child("ring_consumer", RING_CONSUMER, &[]);
    let parent = ring_parent();
    let args: [i64; 5] = [0, 1, 2, 3, 4].map(|slot| i64::from(temen_ir::handles::pack(slot, 1)));
    let make_cfg = |mode, prod_eng, c_eng| temen_runtime::RunConfig {
        mode,
        limits: temen_runtime::temen_kernel::Limits {
            fuel: 1_000_000_000,
            ..temen_runtime::temen_kernel::Limits::default()
        },
        reserved_size_log2: Some(temen_ir::DEFAULT_RESERVED_LOG2),
        initial_grants: vec![
            temen_runtime::InitialGrant {
                name: "instantiator".into(),
                kind: temen_runtime::GrantKind::Instantiator,
            },
            temen_runtime::InitialGrant {
                name: "memory".into(),
                kind: temen_runtime::GrantKind::AddressSpace {
                    base: 0,
                    size: 1 << 17,
                },
            },
            temen_runtime::InitialGrant {
                name: "producer".into(),
                kind: temen_runtime::GrantKind::Module(prod_eng),
            },
            temen_runtime::InitialGrant {
                name: "consumer".into(),
                kind: temen_runtime::GrantKind::Module(c_eng),
            },
            temen_runtime::InitialGrant {
                name: "budget".into(),
                kind: temen_runtime::GrantKind::BudgetLimits(temen_runtime::temen_kernel::Limits {
                    mem: (1 << 24) + (1 << 17),
                    ..temen_runtime::temen_kernel::Limits::default()
                }),
            },
        ],
        ..temen_runtime::RunConfig::default()
    };

    for mode in [
        temen_runtime::RunMode::Cooperative,
        temen_runtime::RunMode::Parallel,
    ] {
        let out = temen_runtime::run(
            temen_runtime::compile_bytecode(&parent).expect("parent bc"),
            0,
            &args,
            make_cfg(
                mode,
                temen_runtime::compile_bytecode(&producer).expect("producer bc"),
                temen_runtime::compile_bytecode(&c).expect("consumer bc"),
            ),
        );
        let vals = temen_runtime::exit_values(&out.exit)
            .unwrap_or_else(|| panic!("bytecode ({mode:?}) trapped: {:?}", out.exit));
        assert_eq!(
            vals,
            &[RING_COUNT, 0],
            "bytecode ({mode:?}): (sent, wrong at the consumer)"
        );
    }

    if !temen_jit::fiber_supported() {
        return;
    }
    let out = temen_runtime::run(
        temen_runtime::compile_cranelift(&parent).expect("parent jit"),
        0,
        &args,
        make_cfg(
            temen_runtime::RunMode::Parallel,
            temen_runtime::compile_cranelift(&producer).expect("producer jit"),
            temen_runtime::compile_cranelift(&c).expect("consumer jit"),
        ),
    );
    let vals = temen_runtime::exit_values(&out.exit)
        .unwrap_or_else(|| panic!("JIT trapped: {:?}", out.exit));
    assert_eq!(vals, &[RING_COUNT, 0], "JIT: (sent, wrong at the consumer)");
}

/// A pool of four workers sums 0..999, one task per number.
const POOL4: &str = "\
import std / [atomics, threadpool, syncio]

const NumTasks = 1000
var total: int
var done: int

type AddFrame = object of CoroutineBase
  amount: int

proc addStep(coro: ptr CoroutineBase): Continuation {.nimcall.} =
  let self = cast[ptr AddFrame](coro)
  discard atomicFetchAdd(total, self.amount, moRelaxed)
  discard atomicFetchAdd(done, 1, moRelease)
  result = Continuation(fn: nil, env: nil)

proc main =
  initPool(4)
  for i in 0 ..< NumTasks:
    let frame = cast[ptr AddFrame](alloc(sizeof(AddFrame)))
    frame.amount = i
    submit(Continuation(fn: addStep, env: cast[ptr CoroutineBase](frame)), hint = i)
  while atomicLoad(done, moAcquire) < NumTasks:
    discard
  let workers = workerCount
  shutdownPool()
  echo \"workers: \", workers, \" sum: \", atomicLoad(total, moRelaxed)

main()
";

/// nimony's own thread tests (`tests/nimony/threads/`), each against the output it records, on the
/// tree-walker, the bytecode engine and the JIT. #2202's acceptance for threads: they start and join
/// threads (`threads1`), keep each thread's `{.threadvar.}`s its own whether read by name or address
/// (`tthreadlocals`), hand a thread's heap to the next one and free across threads (`tallocpool`,
/// `tallochandoffrace`, `tforeignfree`), drop shared references concurrently (`tconcurrentdecref`),
/// and run `std/threadpool` and `std/parfor` (`tpool1`, `tparfor`, `tparfib`, and [`POOL4`]'s four
/// workers). The I/O-ring tests and `tpoolaffinity` (it narrows its own CPU affinity) are not here:
/// the sandbox serves neither.
///
/// They link as the playground links a program, over the compute shim alone. A pool's idle worker
/// naps in `nanosleep`, a timed wait, while `tpool1`'s main spins on it: the bytecode engine's logical
/// clock moves with main's work, so the nap ends there too (#2224).
#[test]
fn nimonys_thread_tests_run_on_every_engine() {
    let Some(path) = toolchain_path() else {
        eprintln!("SKIP: nimony toolchain not found (set NIMONY_BIN/NIM_BIN or install on PATH)");
        return;
    };
    let Some(libc) = guest_libc() else {
        eprintln!("SKIP: browser/web/assets/pg_libc.temeno absent");
        return;
    };
    let dir = std::path::Path::new("../../nimony/tests/nimony/threads");
    // Ample for any of them, so a regression that spins forever fails in minutes rather than hangs.
    let mut cfg = temen_run::RunConfig::default();
    cfg.limits.fuel = Some(1 << 34);
    let mut failures = Vec::new();
    let nimonys = [
        "threads1",
        "tthreadlocals",
        "tallocpool",
        "tallochandoffrace",
        "tforeignfree",
        "tconcurrentdecref",
        "tpool1",
        "tparfor",
        "tparfib",
    ]
    .map(|name| {
        let file = |ext: &str| std::fs::read_to_string(dir.join(format!("{name}.{ext}")));
        let output = file("output").expect("its output");
        (
            name,
            file("nim").expect("test source"),
            [output.clone(), output],
        )
    });
    // Theirs size the pool from the CPU count, the run's `self.parallelism` through the shim's
    // `sysconf`. This one asks for four, and the last prints the count: the bytecode engine runs
    // every vCPU on one thread, the JIT the host's workers (#2254).
    let pool4_out = "workers: 4 sum: 499500\n".to_string();
    let pool4 = ("pool4", POOL4.to_string(), [pool4_out.clone(), pool4_out]);
    let workers = format!(
        "{}\n",
        std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
            .clamp(1, 32)
    );
    let cpus = (
        "cpus",
        "import std / [cpuinfo, syncio]\necho countProcessors()\n".to_string(),
        ["1\n".to_string(), workers],
    );
    for (name, src, wants) in nimonys.into_iter().chain([pool4, cpus]) {
        let mods = compile_to_leng(&path, &src);
        let units: Vec<temen_leng::WholeModule> = mods
            .iter()
            .map(|(stem, src)| temen_leng::WholeModule { stem, src })
            .collect();
        let m = temen_leng::link_nim(
            &units,
            Edge::Caps,
            Some(&libc),
            &[],
            temen_leng::Build::default(),
        )
        .unwrap_or_else(|e| panic!("{name}: link: {e}"));
        temen_verify::verify_module(&m).unwrap_or_else(|e| panic!("{name}: verify: {e:?}"));
        let backends = [temen_run::Backend::Bytecode, temen_run::Backend::Jit];
        for (backend, want) in backends.into_iter().zip(wants) {
            let started = std::time::Instant::now();
            let run = temen_run::instantiate(m.clone())
                .expect("instantiates")
                .run(backend, &cfg);
            eprintln!("  {name} on {backend:?}: {:?}", started.elapsed());
            match run {
                Ok(r) if String::from_utf8_lossy(&r.stdout).trim_end() == want.trim_end() => {}
                Ok(r) => failures.push(format!(
                    "{name} on {backend:?}: {:?}, printed {}",
                    r.outcome,
                    elide(&String::from_utf8_lossy(&r.stdout))
                )),
                Err(e) => failures.push(format!("{name} on {backend:?}: {e}")),
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// #3063 — call-site aliasing size table (`gotcha(myseq, myseq[0])` across 8, 16, 24, 32, and 40
/// bytes, plus a nested field path `f(o, o.xs[0])` and heap-owning 24-byte object):
/// - Plain-data objects ≤ 24 bytes (8, 16, 24B) pass by value in nimony (`sizeof.typeIsBig` is
///   `> 24`), and `temen-leng` copies by-value aggregate lvalue arguments into a caller scratch
///   temp at the call site so growing `myseq` inside `gotcha` cannot corrupt or free `elem`
///   (prints `42` on both Bytecode and Cranelift JIT).
/// - Objects ≥ 32 bytes (32, 40B) and heap-owning objects (e.g. a 24B object containing a `string`)
///   are refused at compile time by nimony's borrow checker.
#[test]
fn call_site_aliasing_size_table_3063() {
    let Some(path) = toolchain_path() else {
        eprintln!("SKIP: nimony toolchain not found (set NIMONY_BIN/NIM_BIN or install on PATH)");
        return;
    };
    let Some(libc) = guest_libc() else {
        eprintln!("SKIP: browser/web/assets/pg_libc.temeno absent");
        return;
    };

    let by_val_cases = [
        (
            "8B",
            "import std/syncio\n\
             type T = object\n\
             \x20 f0: uint64\n\
             proc gotcha(s: var seq[T]; elem: T) =\n\
             \x20 for i in 0 ..< 1000: s.add T()\n\
             \x20 echo elem.f0\n\
             var myseq = @[T(f0: 42)]\n\
             gotcha(myseq, myseq[0])\n",
        ),
        (
            "16B",
            "import std/syncio\n\
             type T = object\n\
             \x20 f0, f1: uint64\n\
             proc gotcha(s: var seq[T]; elem: T) =\n\
             \x20 for i in 0 ..< 1000: s.add T()\n\
             \x20 echo elem.f0\n\
             var myseq = @[T(f0: 42, f1: 43)]\n\
             gotcha(myseq, myseq[0])\n",
        ),
        (
            "24B",
            "import std/syncio\n\
             type T = object\n\
             \x20 f0, f1, f2: uint64\n\
             proc gotcha(s: var seq[T]; elem: T) =\n\
             \x20 for i in 0 ..< 1000: s.add T()\n\
             \x20 echo elem.f0\n\
             var myseq = @[T(f0: 42, f1: 43, f2: 44)]\n\
             gotcha(myseq, myseq[0])\n",
        ),
        (
            "24B_field_path",
            "import std/syncio\n\
             type\n\
             \x20 T = object\n\
             \x20   f0, f1, f2: uint64\n\
             \x20 Outer = object\n\
             \x20   xs: seq[T]\n\
             proc f(o: var Outer; elem: T) =\n\
             \x20 for i in 0 ..< 1000: o.xs.add T()\n\
             \x20 echo elem.f0\n\
             var o = Outer(xs: @[T(f0: 42, f1: 43, f2: 44)])\n\
             f(o, o.xs[0])\n",
        ),
    ];

    for (label, src) in by_val_cases {
        let mods = compile_to_leng(&path, src);
        let units: Vec<temen_leng::WholeModule> = mods
            .iter()
            .map(|(stem, src)| temen_leng::WholeModule { stem, src })
            .collect();
        let m = temen_leng::link_nim(
            &units,
            Edge::Caps,
            Some(&libc),
            &[],
            temen_leng::Build::default(),
        )
        .unwrap_or_else(|e| panic!("{label}: link: {e}"));
        temen_verify::verify_module(&m).unwrap_or_else(|e| panic!("{label}: verify: {e:?}"));
        for engine in ENGINES {
            let ran = run_on_edge(&m, Edge::Caps, &[], &[], engine)
                .unwrap_or_else(|e| panic!("{label} on {engine:?}: {e}"));
            assert_eq!(
                String::from_utf8_lossy(&ran.stdout),
                "42\n",
                "{label} on {engine:?} must preserve by-value element across seq reallocation"
            );
        }
    }

    let refused_cases = [
        (
            "32B",
            "import std/syncio\n\
             type T = object\n\
             \x20 f0, f1, f2, f3: uint64\n\
             proc gotcha(s: var seq[T]; elem: T) =\n\
             \x20 for i in 0 ..< 1000: s.add T()\n\
             \x20 echo elem.f0\n\
             var myseq = @[T(f0: 42, f1: 43, f2: 44, f3: 45)]\n\
             gotcha(myseq, myseq[0])\n",
        ),
        (
            "40B",
            "import std/syncio\n\
             type T = object\n\
             \x20 f0, f1, f2, f3, f4: uint64\n\
             proc gotcha(s: var seq[T]; elem: T) =\n\
             \x20 for i in 0 ..< 1000: s.add T()\n\
             \x20 echo elem.f0\n\
             var myseq = @[T(f0: 42, f1: 43, f2: 44, f3: 45, f4: 46)]\n\
             gotcha(myseq, myseq[0])\n",
        ),
        (
            "24B_heap_owning",
            "import std/syncio\n\
             type T = object\n\
             \x20 s: string\n\
             \x20 f0: uint64\n\
             proc gotcha(xs: var seq[T]; elem: T) =\n\
             \x20 for i in 0 ..< 1000: xs.add T()\n\
             \x20 echo elem.s\n\
             var myseq = @[T(s: \"hello world long enough for heap\", f0: 42)]\n\
             gotcha(myseq, myseq[0])\n",
        ),
    ];

    for (label, src) in refused_cases {
        let dir = std::env::temp_dir().join(format!(
            "temen_nim_alias_refuse_{label}_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("mk tempdir");
        std::fs::write(dir.join("prog.nim"), src).expect("write prog.nim");
        let out = Command::new("nimony")
            .args(["c", "--isMain", "prog.nim"])
            .current_dir(&dir)
            .env("PATH", &path)
            .output()
            .expect("run nimony");
        let _ = std::fs::remove_dir_all(&dir);
        let combined = format!(
            "{}\n{}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
        assert!(
            !out.status.success(),
            "{label}: expected nimony to refuse aliasing call, but it compiled"
        );
        assert!(
            combined.contains("mutable argument aliases with immutable parameter"),
            "{label}: expected aliasing diagnostic, got:\n{combined}"
        );
    }
}

/// #3182 — `nimony t` forwards `{.link: "...temeno".}` libraries as trailing inputs to `temen-link`
/// and forwards recognized `temen-link` flags from `{.passL.}` (filtering out C-linker flags like
/// `-pthread`) plus CLI `--passL:` (after pragma flags so CLI overrides), while keeping compile-time
/// evaluation helpers on the POSIX edge.
#[test]
#[cfg(unix)]
fn nimony_t_links_temeno_and_edge_passl_3182() {
    use std::os::unix::fs::PermissionsExt;

    let Some(path) = toolchain_path() else {
        eprintln!("SKIP: nimony toolchain not found (set NIMONY_BIN/NIM_BIN or install on PATH)");
        return;
    };
    let Some(libc) = guest_libc() else {
        eprintln!("SKIP: browser/web/assets/pg_libc.temeno absent");
        return;
    };

    const LIB_IR: &str = "\
import 0 \"stream_write\" (i64, i64) -> (i64)
export 0 func \"lib_add42\" 0
export 1 func \"lib_say\" 1

func (i64, i64) -> (i64) {
block 0 (v0: i64, v1: i64) {
  v2 = i64.const 42
  v3 = i64.add v1 v2
  return v3
  }
}

func (i64, i64, i64) -> (i64) {
block 0 (v0: i64, v1: i64, v2: i64) {
  v3 = call.import 0 (v1, v2)
  return v3
  }
}";

    let dir = std::env::temp_dir().join(format!("temen_nim_3182_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("mk tempdir");

    let lib_path = dir.join("mylib.temeno");
    let lib_bytes =
        temen_encode::encode_unit(&temen_text::parse_module(LIB_IR).expect("parse lib"));
    std::fs::write(&lib_path, &lib_bytes).expect("write mylib.temeno");

    // Stage a logging `temen-link` stub first on PATH: records every invocation's argv and touches
    // the `-o:<path>` output so `nimony t` succeeds without needing an external `temen_link` binary.
    let bin_dir = dir.join("bin");
    std::fs::create_dir_all(&bin_dir).expect("mk bin_dir");
    let log_path = dir.join("temen_link_args.log");
    let stub = bin_dir.join("temen-link");
    std::fs::write(
        &stub,
        format!(
            "#!/bin/sh\n\
             set -e\n\
             printf '===CALL===\\n' >> '{}'\n\
             out=''\n\
             for a in \"$@\"; do\n\
               printf '%s\\n' \"$a\" >> '{}'\n\
               case \"$a\" in -o:*) out=\"${{a#-o:}}\" ;; esac\n\
             done\n\
             [ -n \"$out\" ] && : > \"$out\"\n",
            log_path.display(),
            log_path.display(),
        ),
    )
    .expect("write stub temen-link");
    let mut perms = std::fs::metadata(&stub).unwrap().permissions();
    perms.set_mode(0o755);
    std::fs::set_permissions(&stub, perms).unwrap();

    let src = format!(
        "import std/syncio\n\
         {{.link: \"{}\".}}\n\
         {{.passL: \"--edge:caps -pthread\".}}\n\
         const C = (block:\n\
         \x20 var s = 0\n\
         \x20 for i in 1..5: s += i\n\
         \x20 s)\n\
         proc lib_add42(x: int): int {{.importc: \"lib_add42\".}}\n\
         proc lib_say(s: cstring; n: int): int {{.importc: \"lib_say\".}}\n\
         discard lib_say(cstring(\"hi\\n\"), 3)\n\
         echo lib_add42(C)\n",
        lib_path.display()
    );
    std::fs::write(dir.join("app.nim"), src).expect("write app.nim");

    let test_path = format!("{}:{path}", bin_dir.display());

    // 1) Bare `nimony t --isMain app.nim`: picks up `{.link: "...temeno".}` and `{.passL: "--edge:caps".}`
    //    while dropping `-pthread`.
    let out = Command::new("nimony")
        .args(["t", "--isMain", "app.nim"])
        .current_dir(&dir)
        .env("PATH", &test_path)
        .output()
        .expect("run nimony t");
    assert!(
        out.status.success(),
        "nimony t failed:\n{}\n{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    let logged = std::fs::read_to_string(&log_path).expect("read args log");
    let calls: Vec<Vec<&str>> = logged
        .split("===CALL===\n")
        .filter(|s| !s.is_empty())
        .map(|s| s.lines().collect())
        .collect();
    assert_eq!(calls.len(), 1, "expected 1 temen-link call, got {calls:?}");
    let args1 = &calls[0];
    assert!(
        args1.contains(&"--edge:caps"),
        "expected --edge:caps in temen-link argv: {args1:?}"
    );
    assert!(
        !args1.contains(&"-pthread"),
        "C-linker flag -pthread must not be forwarded to temen-link: {args1:?}"
    );
    let lib_str = lib_path.to_string_lossy().into_owned();
    assert!(
        args1.iter().any(|a| *a == lib_str),
        "expected linked .temeno `{lib_str}` in temen-link argv: {args1:?}"
    );

    // Run the real `temen_leng::link_command` with the EXACT argv `nimony t` emitted (+ `--libc:`)!
    let libc_path = dir.join("libc.temeno");
    std::fs::write(&libc_path, &libc).expect("write libc");
    let libc_flag = format!("--libc:{}", libc_path.display());
    let mut link_args: Vec<&str> = args1.clone();
    link_args.push(&libc_flag);
    let (pnames, psigs) = temen_posix::cap_vtable();
    let mut linked_bytes: Option<Vec<u8>> = None;
    let rc = temen_leng::link_command(
        &link_args,
        (&pnames, &psigs),
        &mut |p| {
            let full = if std::path::Path::new(p).is_absolute() {
                std::path::PathBuf::from(p)
            } else {
                dir.join(p)
            };
            std::fs::read(full).ok()
        },
        &mut |_out, bytes| {
            linked_bytes = Some(bytes.to_vec());
            true
        },
    );
    assert_eq!(
        rc, 0,
        "link_command failed on nimony t's argv: {link_args:?}"
    );
    let m =
        temen_encode::decode_module(&linked_bytes.expect("linked output")).expect("decode .temen");
    temen_verify::verify_module(&m).expect("verify .temen");
    let mut manifest: Vec<&str> = m.imports.iter().map(|i| i.name.as_str()).collect();
    manifest.sort();
    assert_eq!(
        manifest,
        CAPS_MANIFEST.to_vec(),
        "linked module must use the capability edge, not POSIX"
    );
    for engine in ENGINES {
        let ran = run_on_edge(&m, Edge::Caps, &[], &[], engine)
            .unwrap_or_else(|e| panic!("run on {engine:?}: {e}"));
        assert_eq!(
            String::from_utf8_lossy(&ran.stdout),
            "hi\n57\n",
            "CTFE 15 + lib_add42 = 57 on {engine:?}"
        );
    }

    // 2) CLI `--passL:--edge:posix` invalidates the backend memo and overrides `{.passL: "--edge:caps".}`.
    let out2 = Command::new("nimony")
        .args(["t", "--isMain", "--passL:--edge:posix", "app.nim"])
        .current_dir(&dir)
        .env("PATH", &test_path)
        .output()
        .expect("run nimony t with --passL");
    assert!(
        out2.status.success(),
        "nimony t --passL failed:\n{}\n{}",
        String::from_utf8_lossy(&out2.stdout),
        String::from_utf8_lossy(&out2.stderr)
    );
    let logged2 = std::fs::read_to_string(&log_path).expect("read args log 2");
    let calls2: Vec<Vec<&str>> = logged2
        .split("===CALL===\n")
        .filter(|s| !s.is_empty())
        .map(|s| s.lines().collect())
        .collect();
    assert_eq!(
        calls2.len(),
        2,
        "changing --passL must invalidate the backend memo and re-run temen-link"
    );
    let args2 = &calls2[1];
    let pos_caps = args2.iter().position(|a| *a == "--edge:caps");
    let pos_posix = args2.iter().position(|a| *a == "--edge:posix");
    assert!(
        pos_caps.is_some() && pos_posix.is_some() && pos_posix > pos_caps,
        "CLI --passL:--edge:posix must come after module {{.passL: \"--edge:caps\".}}: {args2:?}"
    );

    let _ = std::fs::remove_dir_all(&dir);
}

/// End-to-end gate for `temen-leng`'s `__vm_fiber_*` primitives (`VM_BUILTIN_LEAVES`), the
/// `demos/nim_fibers` wrapper (`Task[T]`, `Generator[T]`, `ErrorCode` forwarding, transparent
/// `nanosleep` kernel parking), and the `deps/spawn_fiber.nim` Nimony template plugin — including
/// compile-time rejection of `var` parameter borrows passed into `spawn`.
#[cfg(unix)]
#[test]
fn nim_fibers_demo_and_spawn_plugin_run_on_every_engine() {
    use std::os::unix::fs::PermissionsExt;

    let Some(path) = toolchain_path() else {
        eprintln!("SKIP: nimony toolchain not found (set NIMONY_BIN/NIM_BIN or install on PATH)");
        return;
    };
    let Some(libc) = guest_libc() else {
        eprintln!("SKIP: browser/web/assets/pg_libc.temeno absent");
        return;
    };
    let demo_dir =
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../temen-run/demos/nim_fibers");
    static CALLS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let work = std::env::temp_dir().join(format!(
        "temen_nim_fibers_{}_{}",
        std::process::id(),
        CALLS.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
    ));
    let _ = std::fs::remove_dir_all(&work);
    std::fs::create_dir_all(work.join("deps")).expect("create work/deps");
    for rel in ["temen_fibers.nim", "demo.nim", "deps/spawn_fiber.nim"] {
        std::fs::copy(demo_dir.join(rel), work.join(rel))
            .unwrap_or_else(|e| panic!("copy {rel}: {e}"));
    }

    // Stage a stub `temen-link` first on PATH to capture the `.c.nif` paths `nimony t` hands it.
    let bin_dir = work.join("bin");
    std::fs::create_dir_all(&bin_dir).expect("create work/bin");
    let args_log = work.join("temen_link.args");
    let stub = bin_dir.join("temen-link");
    std::fs::write(
        &stub,
        format!(
            "#!/bin/sh\n\
             set -e\n\
             out=''\n\
             for a in \"$@\"; do\n\
               printf '%s\\n' \"$a\" >> '{}'\n\
               case \"$a\" in -o:*) out=\"${{a#-o:}}\" ;; esac\n\
             done\n\
             [ -n \"$out\" ] && : > \"$out\"\n",
            args_log.display()
        ),
    )
    .expect("write stub temen-link");
    let mut perms = std::fs::metadata(&stub).unwrap().permissions();
    perms.set_mode(0o755);
    std::fs::set_permissions(&stub, perms).unwrap();
    let test_path = format!("{}:{path}", bin_dir.display());

    // 1) Compile demo.nim (which builds and runs `deps/spawn_fiber.nim`) via `nimony t` and link.
    let out = Command::new("nimony")
        .args(["t", "--novalidate", "--isMain", "demo.nim"])
        .current_dir(&work)
        .env("PATH", &test_path)
        .output()
        .expect("run nimony t demo.nim");
    assert!(
        out.status.success(),
        "nimony t demo.nim failed:\n{}\n{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    let logged = std::fs::read_to_string(&args_log).expect("read temen-link args");
    let mods: Vec<(String, String)> = logged
        .lines()
        .filter(|line| line.ends_with(".c.nif"))
        .map(|line| {
            let p = std::path::Path::new(line);
            let full = if p.is_absolute() {
                p.to_path_buf()
            } else {
                work.join(p)
            };
            let stem = full
                .file_name()
                .and_then(|s| s.to_str())
                .and_then(|s| s.strip_suffix(".c.nif"))
                .expect("c.nif stem")
                .to_string();
            let text = std::fs::read_to_string(&full)
                .unwrap_or_else(|e| panic!("read {}: {e}", full.display()));
            (stem, text)
        })
        .collect();
    assert!(!mods.is_empty(), "expected .c.nif inputs in {logged:?}");
    let units: Vec<temen_leng::WholeModule> = mods
        .iter()
        .map(|(stem, src)| temen_leng::WholeModule { stem, src })
        .collect();
    let m = temen_leng::link_nim(
        &units,
        Edge::Caps,
        Some(&libc),
        &[],
        temen_leng::Build::default(),
    )
    .expect("link demo.nim on Edge::Caps");
    temen_verify::verify_module(&m).expect("verify linked demo.nim");
    assert!(
        m.funcs.iter().any(|f| f.uses_fibers()),
        "demo.nim must emit real fiber ops"
    );

    let want = "\
interleave=A:1,B:1,A:2,B:2,A:3,B:3\n\
results=61,62\n\
msg=Hello, Temen!\n\
caught=ValueError\n\
gen=20\n\
parked=3,42\n\
notify=0,-1\n";
    let mut cfg = temen_run::RunConfig::default();
    cfg.limits.fuel = Some(1 << 32);
    for backend in [temen_run::Backend::Bytecode, temen_run::Backend::Jit] {
        let ran = temen_run::instantiate(m.clone())
            .expect("instantiate demo.nim")
            .run(backend, &cfg)
            .unwrap_or_else(|e| panic!("run demo.nim on {backend:?}: {e}"));
        assert_eq!(
            String::from_utf8_lossy(&ran.stdout),
            want,
            "demo.nim stdout mismatch on {backend:?}"
        );
    }

    // 2) Negative compile-time gate: `spawn` must reject passing a `var` alias into a fiber.
    std::fs::write(
        work.join("bad_var.nim"),
        "import temen_fibers\n\
         proc bump(x: var int): int =\n\
           x += 1\n\
           result = x\n\
         var v = 10\n\
         var t = spawn bump(v)\n\
         discard try: await(t) except ErrorCode: 0\n",
    )
    .expect("write bad_var.nim");
    let bad = Command::new("nimony")
        .args(["check", "--novalidate", "bad_var.nim"])
        .current_dir(&work)
        .env("PATH", &path)
        .output()
        .expect("run nimony check bad_var.nim");
    assert!(
        !bad.status.success(),
        "spawn must reject `var` parameter aliasing at compile time"
    );
    let _ = std::fs::remove_dir_all(&work);
}
