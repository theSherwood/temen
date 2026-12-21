//! End-to-end tests for the embedding runtime + CLI: hand-written sandboxed programs (text IR,
//! no frontend) exercised through `run_powerbox`/`run_kernel`, the shipped demo, and the `temen-run`
//! binary itself driving a `.temt` file with real stdout + exit code.

use std::path::PathBuf;
use std::process::Command;
use std::time::{Duration, Instant};

use temen_ir::Module;
use temen_run::{
    is_named_powerbox_entry, run_kernel, run_powerbox, run_powerbox_cfg, Limits, Outcome, Value,
};
use temen_text::parse_module;
use temen_verify::verify_module;

/// Parse + verify a text-IR program (verification is what makes it safe to run).
fn load(src: &str) -> Module {
    let m = parse_module(src).expect("parse text IR");
    verify_module(&m).expect("verify");
    m
}

#[test]
fn entry_points_reject_unverified_modules_fail_closed() {
    // A module that parses but fails verification: an `i64.load` with no declared `memory`
    // (`MemoryNotDeclared`). The library run entry points re-verify internally, so an embedder that
    // skips `verify_module` cannot bypass the §2a escape gate — both must fail closed, not run it.
    let m = parse_module(
        "func () -> (i64) {\n\
         block 0 () {\n\
         \x20 v0 = i64.const 0\n\
         \x20 v1 = i64.load v0\n\
         \x20 return v1\n\
           }\n\
         }\n",
    )
    .expect("parse");
    assert!(
        verify_module(&m).is_err(),
        "module must be genuinely invalid"
    );

    let err = run_kernel(&m, &[], &Limits::default())
        .expect_err("run_kernel must reject an unverified module");
    assert!(err.contains("verification failed"), "run_kernel: {err}");

    let err = run_powerbox(&m, b"").expect_err("run_powerbox must reject an unverified module");
    assert!(err.contains("verification failed"), "run_powerbox: {err}");
}

#[test]
fn writes_to_stdout_and_returns() {
    // A powerbox program (phase-4 shape): a paramless exported `_start` whose `write` manifest
    // import binds to the stdout slot at instantiation; the handle operand is a vestigial dummy.
    let m = load(
        "memory 16\n\
         data 16400 \"hi\\n\"\n\
         export 0 func \"_start\" 0\n\
         func () -> (i32) {\n\
         block 0 () {\n\
         \x20 v0 = i32.const 0\n\
         \x20 v1 = i64.const 16400\n\
         \x20 v2 = i64.const 3\n\
         \x20 v3 = call.sym \"write\" (i64, i64) -> (i64) v0(v1, v2)\n\
         \x20 v4 = i32.const 7\n\
         \x20 return v4\n\
           }\n\
         }\n",
    );
    assert!(is_named_powerbox_entry(&m));
    let run = run_powerbox(&m, b"").expect("run");
    assert_eq!(run.stdout, b"hi\n");
    assert_eq!(run.outcome, Outcome::Returned(vec![Value::I32(7)]));
    assert!(run.stderr.is_empty());
}

#[test]
fn exit_capability_sets_code() {
    // The guest invokes Exit(5) through its `exit` manifest import — terminal.
    let m = load(
        "export 0 func \"_start\" 0\n\
         func () -> (i32) {\n\
         block 0 () {\n\
         \x20 v0 = i32.const 0\n\
         \x20 v1 = i32.const 5\n\
         \x20 call.sym \"exit\" (i32) -> () v0(v1)\n\
         \x20 unreachable\n\
           }\n\
         }\n",
    );
    let run = run_powerbox(&m, b"").expect("run");
    assert_eq!(run.outcome, Outcome::Exited(5));
}

#[test]
fn echoes_stdin_to_stdout() {
    // read(stdin) into the window, then write that many bytes back out — a stdin round-trip
    // through the `read` / `write` manifest slots (both `Stream`; the bound handle picks the
    // endpoint: read→stdin, write→stdout).
    let m = load(
        "memory 16\n\
         export 0 func \"_start\" 0\n\
         func () -> (i32) {\n\
         block 0 () {\n\
         \x20 v0 = i32.const 0\n\
         \x20 v1 = i64.const 16384\n\
         \x20 v2 = i64.const 64\n\
         \x20 v3 = call.sym \"read\" (i64, i64) -> (i64) v0(v1, v2)\n\
         \x20 v4 = call.sym \"write\" (i64, i64) -> (i64) v0(v1, v3)\n\
         \x20 v5 = i32.const 0\n\
         \x20 return v5\n\
           }\n\
         }\n",
    );
    let run = run_powerbox(&m, b"ping").expect("run");
    assert_eq!(run.stdout, b"ping");
}

#[test]
fn a_stdin_source_may_have_nothing_yet() {
    // #2019: a lazy stdin source answers `None` when it has nothing yet, and the read returns
    // `-EAGAIN` rather than blocking or ending the input; the next read asks again. Here: nothing
    // (-11), then "ab" (2), then end of input (0); the guest echoes what it read and returns
    // `r1 + 100·r2 + 10000·r3` = 189, on every engine.
    let m = load(
        "memory 16\n\
         export 0 func \"_start\" 0\n\
         func () -> (i32) {\n\
         block 0 () {\n\
         \x20 v0 = i32.const 0\n\
         \x20 v1 = i64.const 16384\n\
         \x20 v2 = i64.const 64\n\
         \x20 v3 = call.sym \"read\" (i64, i64) -> (i64) v0(v1, v2)\n\
         \x20 v4 = call.sym \"read\" (i64, i64) -> (i64) v0(v1, v2)\n\
         \x20 v5 = call.sym \"write\" (i64, i64) -> (i64) v0(v1, v4)\n\
         \x20 v6 = call.sym \"read\" (i64, i64) -> (i64) v0(v1, v2)\n\
         \x20 v7 = i64.const 100\n\
         \x20 v8 = i64.mul v4 v7\n\
         \x20 v9 = i64.const 10000\n\
         \x20 v10 = i64.mul v6 v9\n\
         \x20 v11 = i64.add v3 v8\n\
         \x20 v12 = i64.add v11 v10\n\
         \x20 v13 = i32.wrap_i64 v12\n\
         \x20 return v13\n\
           }\n\
         }\n",
    );
    for jit in [false, true] {
        let mut answers = vec![None, Some(b"ab".to_vec()), Some(Vec::new())].into_iter();
        let pb = std::sync::Arc::new(temen_runtime::StdPowerbox::new(Vec::new()));
        pb.set_stdin_source(move || answers.next().unwrap_or_default());
        let mut cfg = temen_runtime::RunConfig::default();
        pb.configure_run(&mut cfg);
        let eng = if jit {
            temen_runtime::compile_cranelift(&m).expect("compile jit")
        } else {
            temen_runtime::compile_bytecode(&m).expect("compile bytecode")
        };
        let out = temen_runtime::run(eng, 0, &[], cfg);
        assert_eq!(pb.stdout(), b"ab", "jit={jit}");
        assert_eq!(
            out.exit,
            temen_kernel::ContextExit::Returned(vec![189]),
            "jit={jit}"
        );
    }
}

#[test]
fn bare_kernel_returns_value() {
    // A non-powerbox entry — a pure function (i64 x) -> (i64) returning x + 1.
    let m = load(
        "func (i64) -> (i64) {\n\
         block 0 (v0: i64) {\n\
         \x20 v1 = i64.const 1\n\
         \x20 v2 = i64.add v0 v1\n\
         \x20 return v2\n\
           }\n\
         }\n",
    );
    assert!(!is_named_powerbox_entry(&m));
    let out = run_kernel(&m, &[41], &Limits::default()).expect("run kernel");
    assert_eq!(out, vec![Value::I64(42)]);
}

/// A bare kernel that never returns: a counter around a back edge.
const SPIN_KERNEL: &str = "func () -> (i64) {\n\
                           block 0 () {\n\
                           \x20 v0 = i64.const 0\n\
                           \x20 br 1(v0)\n\
                           }\n\
                           block 1 (v1: i64) {\n\
                           \x20 v2 = i64.const 1\n\
                           \x20 v3 = i64.add v1 v2\n\
                           \x20 br 1(v3)\n\
                             }\n\
                           }\n";

/// Run the zero-argument `kernel` under `limits` on a thread of its own, waiting at most `bound`: a
/// kernel its grant fails to stop fails the test instead of hanging it (the spinning thread is
/// abandoned to the end of the test process).
fn run_kernel_bounded(
    kernel: &Module,
    limits: Limits,
    bound: Duration,
) -> Result<Vec<Value>, String> {
    let (tx, rx) = std::sync::mpsc::channel();
    let kernel = kernel.clone();
    std::thread::spawn(move || {
        let _ = tx.send(run_kernel(&kernel, &[], &limits));
    });
    rx.recv_timeout(bound)
        .unwrap_or_else(|_| panic!("the grant did not stop the kernel within {bound:?}"))
}

/// #2636 — a bare kernel is a run's root like any other: it runs under the root's grant, so a
/// runaway kernel is stopped by its fuel or by the deadline instead of spinning forever.
#[test]
fn bare_kernel_runs_under_the_root_grant() {
    let spin = load(SPIN_KERNEL);
    let bound = Duration::from_secs(60);
    let fuel = Limits {
        fuel: Some(10_000),
        ..Limits::default()
    };
    let err = run_kernel_bounded(&spin, fuel, bound)
        .expect_err("a kernel that spends its fuel must trap");
    assert!(err.contains("OutOfFuel"), "fuel: {err}");
    // With no fuel limit, the deadline stops it.
    let deadline = Limits {
        fuel: Some(u64::MAX),
        deadline: Some(Duration::from_millis(100)),
        ..Limits::default()
    };
    let err = run_kernel_bounded(&spin, deadline, bound)
        .expect_err("a runaway kernel must be killed at the deadline");
    assert!(err.contains("OutOfFuel"), "deadline: {err}");
}

/// #2636 — the `temen-run` binary gives a bare kernel the same grant and deadline as a powerbox
/// program: `TEMEN_FUEL` and `TEMEN_DEADLINE_MS` each stop a runaway kernel. The wait is bounded, so
/// a kernel the CLI fails to stop fails the test instead of hanging it.
#[test]
fn cli_bare_kernel_honours_fuel_and_deadline() {
    let path = std::env::temp_dir().join(format!("temen_spin_kernel_{}.temt", std::process::id()));
    std::fs::write(&path, SPIN_KERNEL).expect("write temp kernel");
    for (var, val) in [("TEMEN_FUEL", "10000"), ("TEMEN_DEADLINE_MS", "200")] {
        let mut child = Command::new(env!("CARGO_BIN_EXE_temen-run"))
            .arg(&path)
            .env(var, val)
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::piped())
            .spawn()
            .expect("spawn temen-run");
        let start = Instant::now();
        let status = loop {
            if let Some(status) = child.try_wait().expect("wait temen-run") {
                break status;
            }
            if start.elapsed() > Duration::from_secs(60) {
                let _ = child.kill();
                let _ = child.wait();
                let _ = std::fs::remove_file(&path);
                panic!("{var}={val}: the CLI did not stop a runaway kernel within 60 s");
            }
            std::thread::sleep(Duration::from_millis(20));
        };
        let mut err = String::new();
        std::io::Read::read_to_string(&mut child.stderr.take().expect("stderr"), &mut err).ok();
        assert!(
            !status.success(),
            "{var}={val}: a stopped kernel must exit non-zero; stderr: {err}"
        );
        assert!(
            err.contains("OutOfFuel"),
            "{var}={val}: expected OutOfFuel; stderr: {err}"
        );
    }
    let _ = std::fs::remove_file(&path);
}

fn demo(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("demos")
        .join(name)
}

/// Run a demo through the `temen-run` binary with a hard wall-clock timeout, so the rare
/// work-stealing **wedge** (ISSUES.md I7 — a liveness flake in the guest scheduler / fiber-steal
/// path, seen once on Linux CI where it hung the job for >1 h) fails *fast* with a captured thread
/// dump instead of blocking CI for hours. Two layers:
///   1. `TEMEN_DEADLINE_MS` arms the §5 detect-and-kill, so a *guest-side* wedge — a spinning **or**
///      futex-parked worker (the kill door wakes a parked vCPU) — is unwound and the process exits
///      non-zero with the runner's own kill diagnostic.
///   2. A host-side process timeout is the backstop for any stall the guest kill can't reach: on
///      expiry it best-effort dumps every thread's backtrace (`gdb -p` — the exact root-cause data
///      I7 asks for) and then SIGKILLs the child.
///
/// A healthy demo finishes in milliseconds, far under either bound, so this never trips normally.
#[cfg(all(unix, target_arch = "x86_64"))]
fn run_demo_failfast(rel: &str) -> std::process::Output {
    use std::io::Read;
    use std::process::Stdio;
    use std::sync::mpsc;

    // A wedge is pathological; a healthy run is ~milliseconds. The guest deadline sits well inside
    // the process timeout so a guest-side wedge fails with the graceful kill message before the
    // hard backstop fires.
    const GUEST_DEADLINE_MS: u64 = 30_000;
    const HARD_TIMEOUT: Duration = Duration::from_secs(90);

    let mut child = Command::new(env!("CARGO_BIN_EXE_temen-run"))
        .arg(demo(rel))
        .env("TEMEN_DEADLINE_MS", GUEST_DEADLINE_MS.to_string())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn temen-run");
    let pid = child.id();

    // Drain the pipes on their own threads so a chatty child can't deadlock on a full pipe buffer.
    let mut so = child.stdout.take().expect("stdout pipe");
    let mut se = child.stderr.take().expect("stderr pipe");
    let h_out = std::thread::spawn(move || {
        let mut v = Vec::new();
        let _ = so.read_to_end(&mut v);
        v
    });
    let h_err = std::thread::spawn(move || {
        let mut v = Vec::new();
        let _ = se.read_to_end(&mut v);
        v
    });

    // Wait for exit on a helper thread; the main thread enforces the timeout, keeping the ability to
    // SIGKILL the child by pid if it wedges (a moved-in `Child::wait` would surrender that).
    let (tx, rx) = mpsc::channel();
    let waiter = std::thread::spawn(move || {
        let _ = tx.send(child.wait());
    });

    match rx.recv_timeout(HARD_TIMEOUT) {
        Ok(status) => {
            let status = status.expect("wait temen-run");
            let stdout = h_out.join().expect("join stdout reader");
            let stderr = h_err.join().expect("join stderr reader");
            let _ = waiter.join();
            std::process::Output {
                status,
                stdout,
                stderr,
            }
        }
        Err(_) => {
            // Wedged. Capture every thread's backtrace before killing — the root-cause data I7 asks
            // for ("attach gdb and dump all thread backtraces"). Best-effort: gdb may be absent or
            // ptrace-restricted on a given runner, in which case we still SIGKILL and fail.
            match Command::new("gdb")
                .args([
                    "-p",
                    &pid.to_string(),
                    "-batch",
                    "-nx",
                    "-ex",
                    "set pagination off",
                    "-ex",
                    "info threads",
                    "-ex",
                    "thread apply all bt",
                ])
                .output()
            {
                Ok(o) => eprintln!(
                    "I7 WEDGE thread dump for {rel} (pid {pid}):\n{}\n{}",
                    String::from_utf8_lossy(&o.stdout),
                    String::from_utf8_lossy(&o.stderr),
                ),
                Err(e) => eprintln!("I7 WEDGE: gdb dump unavailable ({e}); killing pid {pid}"),
            }
            let _ = Command::new("kill").args(["-9", &pid.to_string()]).status();
            let _ = waiter.join();
            panic!(
                "demo {rel} WEDGED (> {HARD_TIMEOUT:?}) — the ISSUES.md I7 work-stealing liveness \
                 flake. Fail-fast tripped (this used to hang CI for hours); see the thread dump above."
            );
        }
    }
}

#[test]
fn runs_shipped_demo() {
    let src = std::fs::read_to_string(demo("hello.temt")).expect("read hello.temt");
    let m = load(&src);
    let run = run_powerbox(&m, b"").expect("run");
    assert_eq!(run.stdout, b"hello, sandbox!\n");
    assert_eq!(run.outcome, Outcome::Returned(vec![Value::I32(0)]));
}

/// Drive the actual `temen-run` binary on the demo `.temt`: it must print the greeting to stdout
/// and exit 0 — the "a program runs in the sandbox from the command line" milestone.
#[test]
fn cli_runs_temen_file() {
    let out = Command::new(env!("CARGO_BIN_EXE_temen-run"))
        .arg(demo("hello.temt"))
        .output()
        .expect("spawn temen-run");
    assert!(
        out.status.success(),
        "exit: {:?}\nstderr: {}",
        out.status,
        String::from_utf8_lossy(&out.stderr)
    );
    assert_eq!(out.stdout, b"hello, sandbox!\n");
}

/// Compile a demo `.c` with native `cc`, run both it and `temen-run`, and assert identical
/// stdout — a real-program oracle (the whole stack vs. a real compiler). Skipped (not failed)
/// when `cc` or the frontend is unavailable.
fn assert_demo_matches_cc(name: &str) {
    let c = demo(name);
    let exe = std::env::temp_dir().join(format!(
        "temen_demo_{}_{}",
        std::process::id(),
        name.replace(['.', '/'], "_") // flatten subdirs (e.g. `jsmn/jsmn_demo.c`) into one name
    ));
    match Command::new("cc").arg(&c).arg("-o").arg(&exe).status() {
        Ok(s) if s.success() => {}
        _ => {
            eprintln!("note: skipping {name} (cc unavailable)");
            return;
        }
    }
    let native = Command::new(&exe).output().expect("run native build");
    let temen = Command::new(env!("CARGO_BIN_EXE_temen-run"))
        .arg(&c)
        .output()
        .expect("spawn temen-run");
    if !temen.status.success() {
        let err = String::from_utf8_lossy(&temen.stderr);
        if err.contains("chibicc") {
            eprintln!(
                "note: skipping {name} (frontend unavailable): {}",
                err.trim()
            );
            return;
        }
        panic!("temen-run on {name} failed: {err}");
    }
    assert_eq!(
        String::from_utf8_lossy(&temen.stdout),
        String::from_utf8_lossy(&native.stdout),
        "{name}: temen-run vs native cc stdout differ"
    );
}

/// A recursive-descent calculator (recursion, a global string table + a global struct-array of
/// function pointers, indirect dispatch) — sandboxed output must match native `cc`.
#[test]
fn demo_calc_matches_native() {
    assert_demo_matches_cc("calc.c");
}

/// **The capstone: a real third-party C library runs in the sandbox.** The Clay UI layout
/// library (`demos/clay/clay.h`, ~5k lines, zlib-licensed, vendored) compiles through the
/// frontend to ~93k lines of IR, verifies, and runs on the JIT — building a small layout and
/// printing its render commands, deterministically and identically to a native build. Skipped
/// (not failed) when the chibicc frontend is unavailable.
#[test]
fn demo_clay_layout_runs() {
    let out = Command::new(env!("CARGO_BIN_EXE_temen-run"))
        .arg(demo("clay/clay_demo.c"))
        .output()
        .expect("spawn temen-run");
    if !out.status.success() {
        let err = String::from_utf8_lossy(&out.stderr);
        if err.contains("chibicc") {
            eprintln!(
                "note: skipping Clay demo (frontend unavailable): {}",
                err.trim()
            );
            return;
        }
        panic!("temen-run on clay_demo.c failed: {err}");
    }
    assert_eq!(
        String::from_utf8_lossy(&out.stdout),
        "3 render commands:\n\
         \x20 cmd 1 bbox=(16,16 768x40)\n\
         \x20 cmd 3 bbox=(16,16 168x18)\n\
         \x20 cmd 1 bbox=(16,64 768x520)\n",
    );
}

/// Exact-rational arithmetic (by-value struct args/returns through direct *and* indirect calls,
/// recursion) — sandboxed output must match native `cc`. The program that surfaced the
/// sret-from-a-non-entry-block bug.
#[test]
fn demo_rational_matches_native() {
    assert_demo_matches_cc("rational.c");
}

/// The jsmn JSON tokenizer (`demos/jsmn/jsmn.h`, MIT, vendored) — a different shape from Clay:
/// pure char/state-machine string scanning, zero allocations. Tokenizes a JSON string sandboxed
/// and prints the token types/spans; output must match a native `cc` build. (It needed no new
/// fixes — a clean validation that string parsing, escapes, nesting, and error paths work.)
#[test]
fn demo_jsmn_matches_native() {
    assert_demo_matches_cc("jsmn/jsmn_demo.c");
}

/// SHA-256 (B-Con's `crypto-algorithms`, public domain, vendored) — a pure integer/bit shape
/// (32-bit wrapping arithmetic, rotates-as-shifts, a round-key table). Hashes a few strings
/// sandboxed and prints the hex digests; must match a native `cc` build (and the standard test
/// vectors). The shakedown turned a `func_index` null-token crash into a clean error.
#[test]
fn demo_sha256_matches_native() {
    assert_demo_matches_cc("sha256/sha_demo.c");
}

/// xxHash (Cyan4973/xxHash, BSD-2-Clause, vendored) — XXH32/XXH64 in a self-contained scalar
/// build. Another integer/bit shape (multiply/rotate hashing); output matches a native `cc`
/// build and the standard test vectors. The shakedown added `_Static_assert` support.
#[test]
fn demo_xxhash_matches_native() {
    assert_demo_matches_cc("xxhash/xxh_demo.c");
}

/// tinfl (miniz, MIT, vendored) — miniz's standalone DEFLATE/zlib *inflate* engine. A new shape:
/// a coroutine-style inflate state machine (a deeply nested `switch` driven by `TINFL_CR_*`
/// macros), bit-buffer shifts, Huffman lookup tables, and a 32 KiB LZ77 dictionary inside the
/// `tinfl_decompressor` struct. Inflates an embedded zlib stream and writes the result; output
/// matches a native `cc` build byte-for-byte. It ran identically with no new fixes.
#[test]
fn demo_tinfl_matches_native() {
    assert_demo_matches_cc("tinfl/tinfl_demo.c");
}

/// stb_perlin (Sean Barrett, public domain, vendored) — the series' first floating-point-heavy
/// shakedown. Dense f32 arithmetic (gradient dot products, the quintic ease polynomial, trilinear
/// lerps), int<->float conversion, and multiply/accumulate chains over octaves. The driver prints
/// each noise value as a fixed-point integer, so any f32 divergence from native `cc` would show in
/// the digits; output matches byte-for-byte with no new fixes.
#[test]
fn demo_perlin_matches_native() {
    assert_demo_matches_cc("perlin/perlin_demo.c");
}

/// tiny-regex-c (kokke, Unlicense/public domain, vendored) — a Rob-Pike-style backtracking
/// matcher: `re_match` recurses through `matchpattern`/`matchstar`/`matchplus`, retrying on
/// failure. Recursion-with-backtracking is a new control-flow shape for the series (a workout for
/// data-stack threading + general goto/branch lowering). Runs a table of (pattern, text) cases and
/// prints match index/length; output matches a native `cc` build with no new fixes.
#[test]
fn demo_regex_matches_native() {
    assert_demo_matches_cc("regex/regex_demo.c");
}

/// heapgrow — the first demo to **consume the Memory capability**: a guest `malloc` (`vm_malloc.h`)
/// that grows the window into the reserved tail via `__vm_map` on demand. Allocates 1 MiB (~16× the
/// initial window) in eight blocks, sums them, and prints the totals — byte-identical to a native
/// `cc` build (which uses the real `malloc`). Exercises the powerbox Memory grant → `__vm_map`
/// builtin → `call.cap` → `mprotect` growth → masked tail access, the §1a sparse-address-space win.
#[test]
fn demo_heapgrow_matches_native() {
    assert_demo_matches_cc("heapgrow/heapgrow.c");
}

/// If the chibicc frontend is buildable, the CLI compiles and runs the C demo too — the same
/// greeting from C source. Skipped (not failed) when the toolchain is unavailable.
#[test]
fn cli_compiles_and_runs_c() {
    let out = Command::new(env!("CARGO_BIN_EXE_temen-run"))
        .arg(demo("hello.c"))
        .output()
        .expect("spawn temen-run");
    if !out.status.success() {
        let err = String::from_utf8_lossy(&out.stderr);
        if err.contains("chibicc") {
            eprintln!(
                "note: skipping C demo (frontend unavailable): {}",
                err.trim()
            );
            return;
        }
        panic!("temen-run on hello.c failed: {err}");
    }
    assert_eq!(out.stdout, b"hello, sandbox!\n");
}

// ── §5 kill-path through the embedding entry (`run_powerbox_cfg` deadline) ─────────────────────

/// A runaway powerbox guest (ignores its handles, loops forever) is **detect-and-killed** at the
/// deadline rather than hanging the process — the CLI's `TEMEN_DEADLINE_MS` is this, end to end.
#[test]
fn deadline_kills_runaway_powerbox_guest() {
    let m = load(
        "export 0 func \"_start\" 0\n\
         func () -> (i32) {\n\
         block 0 () {\n\
         \x20 v0 = i32.const 0\n\
         \x20 br 1(v0)\n\
         }\n\
         block 1 (v1: i32) {\n\
         \x20 v2 = i32.const 1\n\
         \x20 v3 = i32.add v1 v2\n\
         \x20 br 1(v3)\n\
           }\n\
         }\n",
    );
    let err = run_powerbox_cfg(
        &m,
        b"",
        &[],
        &[],
        Limits {
            deadline: Some(Duration::from_millis(100)),
            ..Limits::default()
        },
    )
    .expect_err("a runaway guest must be killed, not returned");
    assert!(
        err.contains("OutOfFuel"),
        "expected an OutOfFuel detect-and-kill, got: {err}"
    );
}

/// §5 W3 — a trap's kill message carries the **source backtrace** when the module was built with
/// `-g`: a powerbox guest that divides by zero is detect-and-killed, and the error names the div's
/// `file:line:col in <fn>`. Cross-platform: the explicit-trap capture (`trap_capture.c`'s
/// `temen_capture_explicit_trap`, threaded the trapping frame pointer via `get_frame_pointer`) runs on
/// unix **and** windows, so the source frame is present on every target.
#[test]
fn trap_kill_message_carries_a_source_backtrace() {
    let m = load(
        "export 0 func \"_start\" 0\n\
         func () -> (i32) {\n\
         block 0 () {\n\
         \x20 v0 = i32.const 1\n\
         \x20 v1 = i32.const 0\n\
         \x20 v2 = i32.div_s v0 v1\n\
         \x20 return v2\n\
           }\n\
         }\n\
         debug.file 0 \"guest.c\"\n\
         debug.fname 0 \"divide\"\n\
         debug.loc 0 0 2 0 7 5\n",
    );
    let err = run_powerbox_cfg(&m, b"", &[], &[], Limits::default())
        .expect_err("div-by-zero must be killed");
    assert!(err.contains("DivByZero"), "names the trap kind: {err}");
    assert!(
        err.contains("guest.c:7:5 in divide"),
        "the kill message carries the trap-time source backtrace + function name: {err}"
    );
}

/// §5 W3 — a **memory-fault** kill message carries the source backtrace on **every** platform: the
/// capture is the SIGSEGV/SIGBUS handler on unix and the Vectored Exception Handler on Windows, so an
/// out-of-bounds store that the §5 guard catches names the store's `file:line` cross-platform. (The
/// explicit-check-trap path — `trap_kill_message_carries_a_source_backtrace`, div-by-zero — is
/// unix-only; see ISSUES I3.) An 8-byte store at 65532 in a 64 KiB window overruns into the guard.
#[test]
fn memfault_kill_message_carries_a_source_backtrace() {
    let m = load(
        "memory 16\n\
         export 0 func \"_start\" 0\n\
         func () -> (i32) {\n\
         block 0 () {\n\
         \x20 v0 = i64.const 65532\n\
         \x20 v1 = i64.const 0\n\
         \x20 i64.store v0 v1\n\
         \x20 v2 = i32.const 0\n\
         \x20 return v2\n\
           }\n\
         }\n\
         debug.file 0 \"mem.c\"\n\
         debug.fname 0 \"store_oob\"\n\
         debug.loc 0 0 2 0 9 5\n",
    );
    let err = run_powerbox_cfg(&m, b"", &[], &[], Limits::default())
        .expect_err("the overrun must be detect-and-killed");
    assert!(err.contains("MemoryFault"), "names the trap kind: {err}");
    assert!(
        err.contains("mem.c:9:5 in store_oob"),
        "the kill message carries the trap-time source backtrace + function name: {err}"
    );
}

/// Arming the kill-path must not penalize a well-behaved guest: a fast program finishes normally —
/// and *quickly* — because the watchdog wakes the instant the run completes (it never blocks the
/// full deadline).
#[test]
fn deadline_does_not_delay_fast_guest() {
    let m = load(
        "memory 16\n\
         data 16400 \"hi\\n\"\n\
         export 0 func \"_start\" 0\n\
         func () -> (i32) {\n\
         block 0 () {\n\
         \x20 v0 = i32.const 0\n\
         \x20 v1 = i64.const 16400\n\
         \x20 v2 = i64.const 3\n\
         \x20 v3 = call.sym \"write\" (i64, i64) -> (i64) v0(v1, v2)\n\
         \x20 v4 = i32.const 7\n\
         \x20 return v4\n\
           }\n\
         }\n",
    );
    let t0 = Instant::now();
    let run = run_powerbox_cfg(
        &m,
        b"",
        &[],
        &[],
        Limits {
            deadline: Some(Duration::from_secs(30)),
            ..Limits::default()
        },
    )
    .expect("run");
    let elapsed = t0.elapsed();
    assert_eq!(run.stdout, b"hi\n");
    assert_eq!(run.outcome, Outcome::Returned(vec![Value::I32(7)]));
    assert!(
        elapsed < Duration::from_secs(5),
        "the watchdog must not delay a fast run (took {elapsed:?} of a 30s deadline)"
    );
}

// ── §13/§14 region minting through the powerbox (the 5-handle grant + region factory) ──────────

/// A powerbox guest mints a `SharedRegion` through its `vm_region_create` manifest import (the
/// `AddressSpace` slot, §14), maps it at two window offsets, and aliases through it — pinning that
/// `run_powerbox` binds the AddressSpace *and* installs the OS-shared-memory factory so a stock
/// embedded guest can build the zero-copy data plane (the same capability `<temen.h>` exposes to C).
/// The region handle `create` returns is a **real** runtime-minted handle the `call.cap`s use
/// (§2.3: SharedRegion is dynamic-mode, never a manifest slot). Host-granularity-agnostic: it
/// queries `region_page_size` (op 3) and works in whole granules.
#[test]
fn powerbox_region_minting_round_trips() {
    // `memory 18` (256 KiB): the two aliases sit at granule-aligned offsets `65536` and `65536 + g`
    // (#1094: above the NULL guard AND aligned to the 64 KiB Windows allocation granularity, which
    // `MapViewOfFile3` requires for the placement address — 16384 would EINVAL there), so the second
    // alias ends at 65536 + 2g = 196608 < 262144 even at the largest granule.
    let m = load(
        "memory 18\n\
         export 0 func \"_start\" 0\n\
         func () -> (i32) {\n\
         block 0 () {\n\
         \x20 v0 = i32.const 0\n\
         \x20 v1 = i64.const 65536\n\
         \x20 v2 = call.sym \"vm_region_create\" (i64) -> (i64) v0(v1)\n\
         \x20 v3 = i32.wrap_i64 v2\n\
         \x20 v4 = call.cap 4 3 () -> (i64) v3()\n\
         \x20 v5 = i64.const 0\n\
         \x20 v6 = i32.const 3\n\
         \x20 vg = i64.const 65536\n\
         \x20 vg2 = i64.add vg v4\n\
         \x20 v7 = call.cap 4 0 (i64, i64, i64, i32) -> (i64) v3(vg, v5, v4, v6)\n\
         \x20 v8 = call.cap 4 0 (i64, i64, i64, i32) -> (i64) v3(vg2, v5, v4, v6)\n\
         \x20 v9 = i32.const 123\n\
         \x20 i32.store8 vg v9\n\
         \x20 v10 = i32.load8_u vg2\n\
         \x20 return v10\n\
           }\n\
         }\n",
    );
    let run = run_powerbox(&m, b"").expect("run");
    assert_eq!(
        run.outcome,
        Outcome::Returned(vec![Value::I32(123)]),
        "the value stored through one mapping must read back through the alias"
    );
}

/// Unmapping one alias of a `SharedRegion` drops **that alias**, never the region's bytes: another
/// mapping of the same region still reads what was stored, and the unmapped window range, mapped
/// again as ordinary memory, is the domain's own private zero page — a store there reaches no alias.
/// The same on every engine (the oracle's `Mem::unmap` re-points the page at the domain's own
/// backing). The region is mapped at `A1 = 65536` and `A2 = 65536 + g` (whole granules, as
/// `powerbox_region_minting_round_trips` lays them out); `123` goes in through `A1`, `A1` is unmapped
/// through the region and mapped again as memory, `7` is stored there, and the guest returns
/// `A2 + (A1 << 8) + (A2 << 16)` as read after the unmap, after the re-map, and after that store.
#[test]
fn unmapping_a_region_alias_keeps_the_regions_bytes_on_every_engine() {
    let m = load(
        "memory 18\n\
         export 0 func \"_start\" 0\n\
         func () -> (i32) {\n\
         block 0 () {\n\
         \x20 v0 = i32.const 0\n\
         \x20 v1 = i64.const 65536\n\
         \x20 v2 = call.sym \"vm_region_create\" (i64) -> (i64) v0(v1)\n\
         \x20 v3 = i32.wrap_i64 v2\n\
         \x20 vg = call.cap 4 3 () -> (i64) v3()\n\
         \x20 vz = i64.const 0\n\
         \x20 vrw = i32.const 3\n\
         \x20 va1 = i64.const 65536\n\
         \x20 va2 = i64.add va1 vg\n\
         \x20 vm1 = call.cap 4 0 (i64, i64, i64, i32) -> (i64) v3(va1, vz, vg, vrw)\n\
         \x20 vm2 = call.cap 4 0 (i64, i64, i64, i32) -> (i64) v3(va2, vz, vg, vrw)\n\
         \x20 v123 = i32.const 123\n\
         \x20 i32.store8 va1 v123\n\
         \x20 vu = call.cap 4 1 (i64, i64) -> (i64) v3(va1, vg)\n\
         \x20 vx = i32.load8_u va2\n\
         \x20 vr = call.sym \"vm_map\" (i64, i64, i32) -> (i64) v0(va1, vg, vrw)\n\
         \x20 vy = i32.load8_u va1\n\
         \x20 v7 = i32.const 7\n\
         \x20 i32.store8 va1 v7\n\
         \x20 vw = i32.load8_u va2\n\
         \x20 v8 = i32.const 8\n\
         \x20 v16 = i32.const 16\n\
         \x20 vys = i32.shl vy v8\n\
         \x20 vws = i32.shl vw v16\n\
         \x20 vs1 = i32.add vx vys\n\
         \x20 vs2 = i32.add vs1 vws\n\
         \x20 return vs2\n\
           }\n\
         }\n",
    );
    let want = Outcome::Returned(vec![Value::I32(123 + (123 << 16))]);
    for backend in [temen_run::Backend::Bytecode, temen_run::Backend::Jit] {
        let run = temen_run::instantiate(m.clone())
            .expect("instantiate")
            .run(backend, &temen_run::RunConfig::default())
            .unwrap_or_else(|e| panic!("{backend:?}: {e}"));
        assert_eq!(run.outcome, want, "{backend:?}");
    }
}

/// The capstone for the §5 kill-path: drive the **`temen-run` binary** on a C `for(;;){}` compiled by
/// the frontend, with `TEMEN_DEADLINE_MS` set — it must be detect-and-killed (non-zero exit, an
/// `OutOfFuel` message) instead of hanging the process. The real end-to-end product path: C source →
/// frontend → JIT → watchdog → CLI exit. Skipped (not failed) when the frontend is unavailable.
#[test]
fn cli_deadline_kills_runaway_c_program() {
    let cfile = std::env::temp_dir().join(format!("temen_runaway_{}.c", std::process::id()));
    std::fs::write(&cfile, "int main(void){ for(;;){} return 0; }\n").expect("write temp C");
    let out = Command::new(env!("CARGO_BIN_EXE_temen-run"))
        .arg(&cfile)
        .env("TEMEN_DEADLINE_MS", "200")
        .output()
        .expect("spawn temen-run");
    let _ = std::fs::remove_file(&cfile);
    let err = String::from_utf8_lossy(&out.stderr);
    if err.contains("chibicc") {
        eprintln!("note: skipping (frontend unavailable): {}", err.trim());
        return;
    }
    assert!(
        !out.status.success(),
        "a detect-and-killed guest must exit non-zero; stderr: {err}"
    );
    assert!(
        err.contains("OutOfFuel"),
        "expected an OutOfFuel detect-and-kill on the CLI; stderr: {err}"
    );
}

/// The guest-built **M:N green-thread scheduler** demo (`demos/mn_sched`), end to end through the
/// `temen-run` binary: 4 worker threads each cooperatively scheduling 8 fibers over the VM's
/// primitives — the scheduler is entirely guest code (D56/D57). Must print the interleaving-
/// invariant total `1024`. The interp↔JIT differential lives in `c_frontend::c_guest_mn_scheduler_demo`;
/// this is the product-path smoke test. Skipped (not failed) when the frontend is unavailable.
#[test]
#[cfg(all(unix, target_arch = "x86_64"))]
fn demo_mn_scheduler_runs() {
    // Fail-fast like the work-stealing siblings (ISSUES.md I7): a threaded/fiber scheduler is the
    // same wedge class, so don't let a hang block on a bare unbounded `.output()`.
    let out = run_demo_failfast("mn_sched/mn_sched.c");
    let err = String::from_utf8_lossy(&out.stderr);
    if err.contains("chibicc") {
        eprintln!(
            "note: skipping mn_sched demo (frontend unavailable): {}",
            err.trim()
        );
        return;
    }
    assert!(out.status.success(), "temen-run on mn_sched failed: {err}");
    assert_eq!(out.stdout, b"1024\n", "guest M:N scheduler total");
}

/// The guest-built **work-stealing** M:N scheduler demo (`demos/work_stealing`, stackless tasks),
/// end to end through the `temen-run` binary — must print the interleaving-invariant total `256`. The
/// interp↔JIT differential lives in `c_frontend::c_guest_work_stealing_demo`; this is the
/// product-path smoke test. Skipped (not failed) when the frontend is unavailable.
#[test]
#[cfg(all(unix, target_arch = "x86_64"))]
fn demo_work_stealing_runs() {
    let out = run_demo_failfast("work_stealing/work_stealing.c");
    let err = String::from_utf8_lossy(&out.stderr);
    if err.contains("chibicc") {
        eprintln!(
            "note: skipping work_stealing demo (frontend unavailable): {}",
            err.trim()
        );
        return;
    }
    assert!(
        out.status.success(),
        "temen-run on work_stealing failed: {err}"
    );
    assert_eq!(out.stdout, b"256\n", "guest work-stealing scheduler total");
}

/// **Demo 3** — the guest-built work-stealing scheduler over **stackful, migratable fibers**
/// (`demos/steal_fibers`, D57 complete), end to end through the `temen-run` binary: suspended
/// fibers are stolen across real OS threads and must print both interleaving-invariant totals
/// (`256` work units; `121920` = the sum of returns whose values depend on locals carried across
/// every migration — the stack-integrity check). The interp↔JIT differential lives in
/// `c_frontend::c_guest_steal_fibers_demo`; this is the product-path smoke test. Skipped (not
/// failed) when the frontend is unavailable.
#[test]
#[cfg(all(unix, target_arch = "x86_64"))]
fn demo_steal_fibers_runs() {
    let out = run_demo_failfast("steal_fibers/steal_fibers.c");
    let err = String::from_utf8_lossy(&out.stderr);
    if err.contains("chibicc") {
        eprintln!(
            "note: skipping steal_fibers demo (frontend unavailable): {}",
            err.trim()
        );
        return;
    }
    assert!(
        out.status.success(),
        "temen-run on steal_fibers failed: {err}"
    );
    assert_eq!(
        out.stdout, b"256\n121920\n",
        "stackful work-stealing scheduler totals"
    );
}

/// The **threaded guest-driven JIT** demo (`demos/jit/jit_threads.c`, DESIGN.md §22), end to end
/// through the `temen-run` binary: 4 worker threads each Cranelift-compile a distinct unit
/// **concurrently** (several `Jit.compile`s in flight, serialized through the per-domain
/// `Mutex<Host>` the powerbox engages for a `thread.spawn`ing guest) and invoke the native code,
/// checking each against a C reference. Must print `0` (no input mismatches across any worker) — the
/// product-path proof that concurrent guest JIT compilation is sound. Gated to the `fiber_rt` targets
/// (elsewhere `thread.spawn` is `Unsupported`). Skipped (not failed) when the frontend is unavailable.
#[test]
#[cfg(any(
    all(unix, target_arch = "x86_64"),
    all(unix, target_arch = "aarch64"),
    all(windows, target_arch = "x86_64")
))]
fn demo_jit_threads_runs() {
    let out = Command::new(env!("CARGO_BIN_EXE_temen-run"))
        .arg(demo("jit/jit_threads.c"))
        .output()
        .expect("spawn temen-run");
    let err = String::from_utf8_lossy(&out.stderr);
    if err.contains("chibicc") {
        eprintln!(
            "note: skipping jit_threads demo (frontend unavailable): {}",
            err.trim()
        );
        return;
    }
    assert!(
        out.status.success(),
        "temen-run on jit_threads failed: {err}"
    );
    assert_eq!(
        out.stdout, b"0\n",
        "every worker's concurrently-JITed unit must agree with the reference"
    );
}

/// #2113 — the embedder's `spawn` grant (`run_powerbox_cfg`) is enforced end-to-end on the JIT: a
/// powerbox guest that spawns a vCPU is **detect-and-killed** under a grant with no room for it, and
/// runs under the default. Gated to the targets where the JIT thread runtime exists (elsewhere
/// `thread.spawn` is `Unsupported`, a different `Err`).
#[cfg(any(
    all(unix, target_arch = "x86_64"),
    all(unix, target_arch = "aarch64"),
    all(windows, target_arch = "x86_64")
))]
#[test]
fn the_spawn_grant_contains_a_powerbox_thread_bomb() {
    // A powerbox entry (paramless exported `_start`) that just spawns a vCPU and returns.
    let src = "memory 16\n\
        export 0 func \"_start\" 0\n\
        func () -> () {\n\
        block 0 () {\n\
        \x20 v0 = i64.const 5\n\
        \x20 v1 = thread.spawn 1 v0 v0\n\
        \x20 v2_st, v2 = thread.join v1\n\
        \x20 return\n\
          }\n\
        }\n\
        func (i64, i64) -> (i64) {\n\
        block 0 (vsp: i64, varg: i64) {\n\
        \x20 return varg\n\
          }\n\
        }\n";
    let m = load(src);

    // `spawn` for the root's own vCPU and no more: the spawn detect-and-kills (Err).
    let tight = Limits {
        spawn: Some(1),
        ..Limits::default()
    };
    let r = run_powerbox_cfg(&m, b"", &[], &[], tight);
    assert!(
        r.is_err(),
        "a spawn past the grant must detect-and-kill, got {r:?}"
    );

    // The default grant admits the spawn+join.
    let r = run_powerbox_cfg(&m, b"", &[], &[], Limits::default());
    assert!(
        r.is_ok(),
        "the default grant must run the program, got {r:?}"
    );
}

/// #2282 — a threaded program given an argv runs on the bytecode engine. A run with an argv or an
/// environment seeds its window, and every seeded bytecode run used to take the engine's durable
/// seam, which refuses `thread.*`. So a threaded program fell back to the tree-walker, and
/// `nim_noc_run`, which refuses rather than fall back, would not run it on bytecode at all.
#[test]
fn a_threaded_program_given_an_argv_runs_on_the_bytecode_engine() {
    // `_start` spawns a vCPU and joins it.
    let m = load(
        "memory 16\n\
         export 0 func \"_start\" 0\n\
         func () -> () {\n\
         block 0 () {\n\
         \x20 v0 = i64.const 5\n\
         \x20 v1 = thread.spawn 1 v0 v0\n\
         \x20 v2_st, v2 = thread.join v1\n\
         \x20 return\n\
           }\n\
         }\n\
         func (i64, i64) -> (i64) {\n\
         block 0 (vsp: i64, varg: i64) {\n\
         \x20 return varg\n\
           }\n\
         }\n",
    );
    let posix = temen_posix::Posix::new_runtime(0, 0, Vec::new());
    let run = temen_run::nim_noc_run(
        m,
        &posix,
        &["prog".to_string()],
        &temen_run::ExecGrants::default(),
        temen_run::Backend::Bytecode,
        None,
        None,
    );
    assert_eq!(run, Ok(Outcome::Returned(vec![])));
}

/// A nimony tree seeds a build with every file but its toolchain (`bin/`) and what a build wrote
/// (`nimcache/`), in path order, under the directory the build has it at; a linked directory is
/// walked like any other (the card's tree links nimony's `lib/` and `src/`).
#[cfg(unix)]
#[test]
fn a_nimony_tree_seeds_its_files_in_path_order_without_bin_or_nimcache() {
    let tree = std::env::temp_dir().join(format!("temen_nim_tree_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tree);
    let lib = tree.with_extension("lib");
    let _ = std::fs::remove_dir_all(&lib);
    for (path, text) in [
        (lib.join("std/sys.nim"), "sys"),
        (lib.join("a.nim"), "a"),
        (tree.join("prog.nim"), "prog"),
        (tree.join("bin/nimony"), "the driver"),
        (tree.join("nimcache/prog.p.nif"), "built"),
        (tree.join("src/nimony/lib/nifcore.nim"), "nifcore"),
        (tree.join("src/bin/kept.nim"), "kept"),
    ] {
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(&path, text).unwrap();
    }
    std::os::unix::fs::symlink(&lib, tree.join("lib")).unwrap();
    let files = temen_run::nim_tree_files(&tree, "/nim/");
    let _ = (
        std::fs::remove_dir_all(&tree),
        std::fs::remove_dir_all(&lib),
    );
    let got: Vec<(&str, &[u8])> = files
        .iter()
        .map(|(n, b)| (n.as_str(), b.as_slice()))
        .collect();
    assert_eq!(
        got,
        [
            ("/nim/lib/a.nim", &b"a"[..]),
            ("/nim/lib/std/sys.nim", b"sys"),
            ("/nim/prog.nim", b"prog"),
            ("/nim/src/bin/kept.nim", b"kept"),
            ("/nim/src/nimony/lib/nifcore.nim", b"nifcore"),
        ]
    );
}

/// A build's library pack is what it wrote under its `nimcache/` for library modules — each module
/// told by the source its `.p.nif` records, in nimony's `lib/` or `src/` — the plugins it built
/// into the cache's root, and nimony's memos of the options it was built with, the program's too, in
/// the order they were written, which is the order that keeps them newer than their sources when
/// seeded.
#[test]
fn a_library_pack_is_the_librarys_cache_in_write_order() {
    let posix = temen_posix::Posix::new_runtime(0, 0, Vec::new());
    // Any module's encoding: what a built plugin is.
    let executable = temen_encode::encode_module(&load(
        "memory 17\n\
         func (i64) -> (i64) {\n\
         block 0 (v0: i64) {\n\
         \x20 return v0\n\
           }\n\
         }\n",
    ));
    let files: [(&str, &[u8]); 16] = [
        ("/w/lib/std/sys.nim", b"proc x() = discard"),
        ("/w/src/lib/nifcore.nim", b"proc y() = discard"),
        ("/w/prog.nim", b"echo 1"),
        // nimony's options memos (nim-lang/nimony#2616): the frontend's, and each program's backend one.
        ("/w/nimcache/config.nif", b"(.nif24)\n(config (frontend))"),
        (
            "/w/nimcache/sys1.p.nif",
            b"(.nif24)\n(stmts@,1,lib/std/sys.nim (proc))",
        ),
        (
            "/w/nimcache/nif3.p.nif",
            b"(.nif24)\n(stmts@,1,src/lib/nifcore.nim (proc))",
        ),
        (
            "/w/nimcache/pro2.p.nif",
            b"(.nif24)\n(stmts@,1,prog.nim (call))",
        ),
        ("/w/nimcache/sys1.s.nif", b"sem"),
        ("/w/nimcache/nif3.s.nif", b"sem"),
        ("/w/nimcache/pro2.s.nif", b"sem"),
        // A plugin the library declares, which nimony links into the cache's root.
        ("/w/nimcache/regex", &executable),
        // The Temen backend's directory (nim-lang/nimony#2616): every module's `.x.nif`, and a
        // directory for each program built.
        ("/w/nimcache/t/sys1.x.nif", b"lowered"),
        ("/w/nimcache/t/sys1/sys1.c.nif", b"lowered for sys1"),
        ("/w/nimcache/t/pro2/sys1.c.nif", b"lowered for pro2"),
        // The program: an executable too, but in its own directory.
        ("/w/nimcache/t/pro2/prog.temen", &executable),
        (
            "/w/nimcache/t/pro2/config.nif",
            b"(.nif24)\n(config (frontend) (backend))",
        ),
    ];
    for (path, bytes) in files {
        posix.write_file(path, bytes);
    }
    // Rewritten last: it goes where its latest write puts it.
    posix.write_file("/w/nimcache/sys1.p.nif", files[4].1);
    let pack = temen_run::nim_library_pack(&posix, "/w");
    let names: Vec<&str> = pack.iter().map(|(n, _)| n.as_str()).collect();
    assert_eq!(
        names,
        [
            "/w/nimcache/config.nif",
            "/w/nimcache/nif3.p.nif",
            "/w/nimcache/sys1.s.nif",
            "/w/nimcache/nif3.s.nif",
            "/w/nimcache/regex",
            "/w/nimcache/t/sys1.x.nif",
            "/w/nimcache/t/sys1/sys1.c.nif",
            "/w/nimcache/t/pro2/config.nif",
            "/w/nimcache/sys1.p.nif",
        ]
    );
    assert!(pack
        .iter()
        .all(|(n, b)| posix.read_file(n).as_ref() == Some(b)));
}

// ----------------------------------------------------------------------------
// §7 named capability imports (manifest binding, IMPORTS.md phase 4): a frontend
// declares `extern`-style capability imports by name in the module manifest; the
// runtime binds each import to a capability slot at instantiation (no rewrite).
// ----------------------------------------------------------------------------

#[test]
fn manifest_imports_run_like_inline_capcalls() {
    // The same effects as an inline-`call.cap` program, but the capabilities are reached by NAME
    // (`write`, `exit`) through the manifest: a paramless `_start` (func 0, exported — the phase-4
    // powerbox-entry marker) whose `call.import`s dispatch through slots bound at instantiation
    // under the reference policy (`default_cap_resolver`). The handle operands are vestigial
    // dummies (`i32.const 0`).
    let named = "memory 16\n\
        import 0 \"write\" (i64, i64) -> (i64)\n\
        import 1 \"exit\" (i32) -> ()\n\
        data 16400 \"hi\\n\"\n\
        export 0 func \"_start\" 0\n\
        func () -> (i32) {\n\
        block 0 () {\n\
        \x20 v0 = i32.const 0\n\
        \x20 v1 = i64.const 16400\n\
        \x20 v2 = i64.const 3\n\
        \x20 v3 = call.import 0 (v1, v2)\n\
        \x20 v4 = i32.const 0\n\
        \x20 call.import 1 (v4)\n\
        \x20 unreachable\n\
          }\n\
        }\n";
    let m = load(named);
    assert_eq!(m.imports.len(), 2, "two named imports declared");
    assert!(
        is_named_powerbox_entry(&m),
        "paramless exported `_start` is the powerbox-entry shape"
    );

    // Its inline-`call.cap` twin: the same paramless `_start`, reaching stdout/exit through
    // handles resolved from the fixed powerbox's canonical name directory (`self.resolve`)
    // and invoked with inline `call.cap 0 1` / `1 0` instead of manifest slots.
    let inline = load(
        "memory 16\n\
        data 16400 \"hi\\n\"\n\
        data 16416 \"stdout\"\n\
        data 16424 \"exit\"\n\
        export 0 func \"_start\" 0\n\
        func () -> (i32) {\n\
        block 0 () {\n\
        \x20 v0 = i64.const 16416\n\
        \x20 v1 = i64.const 6\n\
        \x20 v2 = self.resolve v0 v1\n\
        \x20 v3 = i64.const 16400\n\
        \x20 v4 = i64.const 3\n\
        \x20 v5 = call.cap 0 1 (i64, i64) -> (i64) v2(v3, v4)\n\
        \x20 v6 = i64.const 16424\n\
        \x20 v7 = i64.const 4\n\
        \x20 v8 = self.resolve v6 v7\n\
        \x20 v9 = i32.const 0\n\
        \x20 call.cap 1 0 (i32) -> () v8(v9)\n\
        \x20 unreachable\n\
          }\n\
        }\n",
    );

    // Both run through `run_powerbox` and agree exactly — the manifest slot binding IS the same
    // dispatch the inline call.cap calls perform.
    let named_run = run_powerbox(&m, b"").expect("run manifest module");
    let inline_run = run_powerbox(&inline, b"").expect("run inline twin");
    assert_eq!(named_run.stdout, b"hi\n", "write import produced stdout");
    assert_eq!(
        named_run.outcome,
        Outcome::Exited(0),
        "exit import set the code"
    );
    assert_eq!(named_run.stdout, inline_run.stdout, "identical stdout");
    assert_eq!(named_run.outcome, inline_run.outcome, "identical outcome");
}

#[test]
fn unknown_named_import_fails_closed() {
    // A capability name the host policy doesn't know is a clean instantiation error
    // (`validate_powerbox_manifest`) — never a silent no-op or a wrong call.
    let src = "import 0 \"frobnicate\" (i64) -> (i64)\n\
        export 0 func \"_start\" 0\n\
        func () -> (i32) {\n\
        block 0 () {\n\
        \x20 v0 = i32.const 0\n\
        \x20 v1 = i64.const 0\n\
        \x20 v2 = call.import 0 (v1)\n\
        \x20 v3 = i32.const 0\n\
        \x20 return v3\n\
          }\n\
        }\n";
    let m = parse_module(src).expect("parse");
    let err = match temen_run::instantiate(m) {
        Ok(_) => panic!("unknown import must fail closed at instantiate"),
        Err(e) => e,
    };
    assert!(
        err.contains("no grant satisfies its import `frobnicate`"),
        "error names the bad import: {err}"
    );
}

#[test]
fn cli_engine_flag_and_posix_edge_2705() {
    // #2705: `temen-run <prog.temen> [--engine jit|bytecode]` auto-detects POSIX-edge modules
    // (those importing `__px_*` ops, e.g. nimony programs linked on the POSIX edge) and honours
    // `--engine` on POSIX, powerbox, and bare-kernel modules.
    let bin = env!("CARGO_BIN_EXE_temen-run");
    let dir = std::env::temp_dir().join(format!("temen_run_2705_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    // 1. POSIX-edge module: writes "ok\n" to fd 1, "err\n" to fd 2, exits 7 via `__px_exit`.
    let posix_mod = parse_module(
        "memory 16\n\
         import 0 \"__px_write\" (i64, i64, i64) -> (i64)\n\
         import 1 \"__px_exit\" (i64) -> ()\n\
         data 16400 \"ok\\n\"\n\
         data 16416 \"err\\n\"\n\
         export 0 func \"_start\" 0\n\
         func () -> () {\n\
         block 0 () {\n\
         \x20 v0 = i64.const 1\n\
         \x20 v1 = i64.const 16400\n\
         \x20 v2 = i64.const 3\n\
         \x20 v3 = call.import 0 (v0, v1, v2)\n\
         \x20 v4 = i64.const 2\n\
         \x20 v5 = i64.const 16416\n\
         \x20 v6 = i64.const 4\n\
         \x20 v7 = call.import 0 (v4, v5, v6)\n\
         \x20 v8 = i64.const 7\n\
         \x20 call.import 1 (v8)\n\
         \x20 return\n\
           }\n\
         }\n",
    )
    .expect("parse posix module");
    assert!(temen_run::is_posix_edge(&posix_mod));
    let posix_path = dir.join("posix.temen");
    std::fs::write(&posix_path, temen_encode::encode_module(&posix_mod)).unwrap();

    for engine in ["jit", "bytecode"] {
        let out = std::process::Command::new(bin)
            .args([
                "--engine",
                engine,
                posix_path.to_str().unwrap(),
                "--",
                "arg1",
            ])
            .output()
            .expect("spawn temen-run");
        assert_eq!(
            out.status.code(),
            Some(7),
            "posix {engine}: stderr={}",
            String::from_utf8_lossy(&out.stderr)
        );
        assert_eq!(out.stdout, b"ok\n", "posix {engine} stdout");
        assert_eq!(out.stderr, b"err\n", "posix {engine} stderr");
    }

    // 2. Powerbox module on both `--engine jit` and `--engine bytecode`.
    let pb_mod = parse_module(
        "memory 16\n\
         import 0 \"write\" (i64, i64) -> (i64)\n\
         import 1 \"exit\" (i32) -> ()\n\
         data 16400 \"pb\\n\"\n\
         export 0 func \"_start\" 0\n\
         func () -> (i32) {\n\
         block 0 () {\n\
         \x20 v0 = i64.const 16400\n\
         \x20 v1 = i64.const 3\n\
         \x20 v2 = call.import 0 (v0, v1)\n\
         \x20 v3 = i32.const 3\n\
         \x20 call.import 1 (v3)\n\
         \x20 unreachable\n\
           }\n\
         }\n",
    )
    .expect("parse powerbox module");
    let pb_path = dir.join("pb.temen");
    std::fs::write(&pb_path, temen_encode::encode_module(&pb_mod)).unwrap();

    for engine in ["jit", "bytecode"] {
        let out = std::process::Command::new(bin)
            .args([&format!("--engine={engine}"), pb_path.to_str().unwrap()])
            .output()
            .expect("spawn temen-run");
        assert_eq!(out.status.code(), Some(3), "powerbox {engine}");
        assert_eq!(out.stdout, b"pb\n", "powerbox {engine} stdout");
    }

    // 3. Bare kernel on `--engine bytecode`.
    let kern_mod = parse_module(
        "func () -> (i64) {\n\
         block 0 () {\n\
         \x20 v0 = i64.const 42\n\
         \x20 return v0\n\
           }\n\
         }\n",
    )
    .expect("parse kernel");
    let kern_path = dir.join("kern.temen");
    std::fs::write(&kern_path, temen_encode::encode_module(&kern_mod)).unwrap();
    let out = std::process::Command::new(bin)
        .args(["--engine", "bytecode", kern_path.to_str().unwrap()])
        .output()
        .expect("spawn temen-run");
    assert!(out.status.success(), "kernel bytecode failed");
    assert_eq!(String::from_utf8_lossy(&out.stdout).trim(), "[I64(42)]");

    // 4. Retired `--engine tree` and unknown engine names fail cleanly.
    let tree_out = std::process::Command::new(bin)
        .args(["--engine", "tree", kern_path.to_str().unwrap()])
        .output()
        .expect("spawn temen-run");
    assert!(!tree_out.status.success());
    let tree_err = String::from_utf8_lossy(&tree_out.stderr);
    assert!(tree_err.contains("#3244"), "tree error: {tree_err}");

    let bad_out = std::process::Command::new(bin)
        .args(["--engine", "bogus", kern_path.to_str().unwrap()])
        .output()
        .expect("spawn temen-run");
    assert!(!bad_out.status.success());
    let bad_err = String::from_utf8_lossy(&bad_out.stderr);
    assert!(bad_err.contains("unknown --engine"), "bad error: {bad_err}");

    let _ = std::fs::remove_dir_all(&dir);
}
