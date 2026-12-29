//! `temen-run` — run a guest program in the sandbox from the command line.
//!
//! ```text
//! temen-run <file> [--stdin FILE | --interactive] [-- <guest args>]
//! ```
//!
//! `<file>` is `.temt` (text IR; `.temt` deprecated), `.temen` (binary), or `.c` (C source —
//! compiled through the chibicc frontend, located via `$TEMEN_CHIBICC` or the in-repo build). The module is verified,
//! then run on the Cranelift JIT under the MVP powerbox (§3e): bytes it writes to `stdout`/
//! `stderr` go to the real streams, and it terminates with the guest's exit code (`Exit(code)`
//! or `main`'s return value). A bare kernel (a non-powerbox entry) is run with zero args and its
//! result printed. Every run, a bare kernel included, gets the same root grant and deadline from the
//! environment (`TEMEN_FUEL`, …, `TEMEN_DEADLINE_MS`; see `--help`). A guest that traps is
//! detect-and-killed (§5) and reported on stderr.
//!
//! `--interactive` (the default when stdin is a terminal) wires the process's real stdin to the
//! guest's `read` a line at a time, and streams the guest's stdout as it is written — so a REPL
//! guest (`temen-run demos/forth/forth.temt`) is live. Without it a guest reads `--stdin FILE`, or
//! nothing.
//!
//! `--specialize` instead partial-evaluates the entry (§20c first Futamura projection): bind some
//! parameters to constants (`--arg i64:N`) and/or declare window bytes constant (`--const-region`),
//! and the residual — re-verified — is written as a binary artifact (`-o`), printed as text IR
//! (`--emit-text`), or run as a kernel. See `--help`.

use std::hash::{BuildHasher, RandomState};
use std::io::{IsTerminal, Write};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{SystemTime, UNIX_EPOCH};
use std::{env, fs, process};

use temen_ir::Module;
use temen_run::{
    instantiate, is_named_powerbox_entry, is_posix_edge, nim_noc_run, run_kernel_on,
    run_powerbox_interactive, specialize_module, Backend, ExecGrants, Limits, Outcome, RunConfig,
    SpecArg, SpecializeOpts, Value,
};
use temen_verify::verify_module;

fn main() {
    // #2306 — as many descriptors for the guests' pool as the host allows.
    temen_run::raise_descriptor_limit();
    if let Err(e) = try_main() {
        eprintln!("temen-run: {e}");
        process::exit(1);
    }
}

fn parse_engine(s: &str) -> Result<Backend, String> {
    match s {
        "jit" => Ok(Backend::Jit),
        "bytecode" => Ok(Backend::Bytecode),
        "tree" => Err("--engine tree was removed (#3244); use `jit` or `bytecode`".into()),
        other => Err(format!(
            "unknown --engine `{other}` — expected `jit` or `bytecode`"
        )),
    }
}

fn try_main() -> Result<(), String> {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.is_empty() || args.iter().any(|a| a == "-h" || a == "--help") {
        print_usage();
        return Err("no input file".into());
    }
    let mut file: Option<String> = None;
    let mut backend = Backend::Jit;
    // `--link` (D-LINK): statically link several units (`.temt`/`.temeno`/`.temen`) into one module.
    let mut link = false;
    // `--assemble`: text unit → binary object (`.temeno`), the tiny assembler for frontends that
    // emit text (chibicc `--emit-object`), so anything that links can move binary objects around.
    let mut assemble = false;
    let mut link_files: Vec<String> = Vec::new();
    let mut stdin_path: Option<String> = None;
    let mut interactive = false;
    let mut webgpu = false;
    // Everything after a `--` is the guest's own argument vector (the §3e args buffer): it becomes
    // `argv[1..]`, with `argv[0]` set to the input file name — so a `main(int, char**)` program sees
    // them exactly as a native invocation would.
    let mut guest_args: Vec<String> = Vec::new();
    // `--specialize` (§20c partial evaluation) options.
    let mut specialize = false;
    let mut func: u32 = 0;
    let mut spec_args: Vec<SpecArg> = Vec::new();
    let mut const_regions: Vec<(u64, u64)> = Vec::new();
    let mut rename: Option<(u64, u64)> = None;
    let mut rename_private = false;
    let mut optimize = true;
    let mut outline = false;
    let mut selective_outline = false;
    let mut out_path: Option<String> = None;
    let mut emit_text = false;
    let mut run_args: Vec<i64> = Vec::new();

    let mut it = args.iter();
    while let Some(a) = it.next() {
        match a.as_str() {
            "--" => {
                guest_args.extend(it.by_ref().cloned());
                break;
            }
            "--engine" => {
                let name = it.next().ok_or("--engine needs `jit` or `bytecode`")?;
                backend = parse_engine(name)?;
            }
            _ if a.starts_with("--engine=") => {
                backend = parse_engine(&a["--engine=".len()..])?;
            }
            "--stdin" => {
                stdin_path = Some(it.next().ok_or("--stdin needs a file argument")?.clone())
            }
            "--interactive" => interactive = true,
            "--webgpu" => webgpu = true,
            "--link" => link = true,
            "--assemble" => assemble = true,
            "--specialize" => specialize = true,
            "--func" => func = parse_u64v(it.next().ok_or("--func needs an index")?)? as u32,
            "--arg" => spec_args.push(parse_arg(it.next().ok_or("--arg needs a binding")?)?),
            "--const-region" => const_regions.push(parse_region(
                it.next().ok_or("--const-region needs lo:hi")?,
            )?),
            "--rename" => rename = Some(parse_region(it.next().ok_or("--rename needs lo:hi")?)?),
            "--rename-private" => rename_private = true,
            "--outline" => outline = true,
            "--selective" => selective_outline = true,
            "--no-optimize" => optimize = false,
            "-o" | "--out" => out_path = Some(it.next().ok_or("-o needs a file argument")?.clone()),
            "--emit-text" => emit_text = true,
            "--run-args" => {
                for p in it
                    .next()
                    .ok_or("--run-args needs a comma-separated list")?
                    .split(',')
                    .filter(|p| !p.is_empty())
                {
                    run_args.push(parse_i64v(p)?);
                }
            }
            _ if a.starts_with('-') => return Err(format!("unknown flag `{a}`")),
            _ => {
                link_files.push(a.clone());
                if file.replace(a.clone()).is_some() && !link {
                    return Err("more than one input file given".into());
                }
            }
        }
    }
    if assemble {
        if link {
            return Err("--assemble and --link are mutually exclusive".into());
        }
        let [unit] = link_files.as_slice() else {
            return Err("--assemble takes exactly one text unit (.temt)".into());
        };
        is_text_ext(
            Path::new(unit)
                .extension()
                .and_then(|e| e.to_str())
                .unwrap_or(""),
            Path::new(unit),
        ); // deprecation note only — the input is parsed as text regardless
        let out = out_path.ok_or("--assemble needs -o OUT.temeno")?;
        let text = fs::read_to_string(unit).map_err(|e| format!("read `{unit}`: {e}"))?;
        let m = temen_text::parse_module(&text).map_err(|e| format!("parse text IR: {e:?}"))?;
        fs::write(&out, temen_encode::encode_unit(&m))
            .map_err(|e| format!("write `{out}`: {e}"))?;
        return Ok(());
    }
    if link {
        if link_files.is_empty() {
            return Err("--link needs at least one unit (.temt/.temeno/.temen)".into());
        }
        return run_link(&link_files, out_path, emit_text);
    }
    let file = file.ok_or("no input file")?;
    if interactive && stdin_path.is_some() {
        return Err("--interactive and --stdin are mutually exclusive".into());
    }
    // A terminal on stdin means a person is typing: interactive unless a file was given.
    let interactive = interactive || (stdin_path.is_none() && std::io::stdin().is_terminal());
    let stdin = match stdin_path {
        Some(p) => fs::read(&p).map_err(|e| format!("read --stdin file `{p}`: {e}"))?,
        None => Vec::new(),
    };

    let module = load_module(Path::new(&file))?;
    let posix_edge = is_posix_edge(&module);
    // IMPORTS.md phase 4: the runtime never rewrites. A powerbox entry keeps its manifest —
    // `run_powerbox` binds each slot at instantiation and `call.import` dispatches through the
    // bindings. A module that declares imports without the powerbox entry shape (and without
    // POSIX personality imports, #2705) cannot run.
    if !module.imports.is_empty() && !posix_edge && !temen_run::is_named_powerbox_entry(&module) {
        return Err(
            "module declares imports but has no powerbox entry (paramless exported `_start`) — \
             the runtime binds manifest slots, it does not rewrite (IMPORTS.md phase 4)"
                .into(),
        );
    }
    verify_module(&module).map_err(|e| format!("verification failed (fail-closed): {e:?}"))?;

    if specialize {
        return run_specialize(
            &module,
            backend,
            func,
            spec_args,
            const_regions,
            rename,
            rename_private,
            optimize,
            outline,
            selective_outline,
            out_path,
            emit_text,
            run_args,
        );
    }

    if posix_edge {
        // #2705: modules importing POSIX personality ops (`__px_*`, e.g. nimony programs linked on
        // the default POSIX edge) run under `temen_posix` via `nim_noc_run` on the chosen backend.
        let posix = temen_posix::Posix::new_runtime(0, 0, stdin);
        let argv: Vec<String> = std::iter::once(file).chain(guest_args).collect();
        let outcome = nim_noc_run(
            module,
            &posix,
            &argv,
            &ExecGrants::default(),
            backend,
            None,
            None,
        );
        // Flush stdout even on failure so any partial output reaches the caller.
        let mut out = std::io::stdout().lock();
        out.write_all(&posix.stdout()).ok();
        out.flush().ok();
        let outcome = outcome?;
        let mut err = std::io::stderr().lock();
        err.write_all(&posix.stderr()).ok();
        err.flush().ok();
        process::exit(exit_code(&outcome));
    }

    if is_named_powerbox_entry(&module) {
        let limits = cli_limits();
        // The guest's `argv`: when the user passes `-- <args>`, the input file name is `argv[0]`
        // and the post-`--` tokens follow. When *no* `--` args are given, pass an empty vector so the
        // runner seeds **no** args buffer (`init_mem` stays `None`, byte-identical to a bare run) —
        // a program that wants `argc>=1` must be invoked with `--`. (Seeding the window for every run
        // is both pointless for `main(void)` programs and an unnecessary perturbation of the guest's
        // initial state.) The environment is deliberately empty — no ambient host env leaks in (§3e/§7).
        let argv: Vec<&[u8]> = if guest_args.is_empty() {
            Vec::new()
        } else {
            std::iter::once(file.as_bytes())
                .chain(guest_args.iter().map(|s| s.as_bytes()))
                .collect()
        };
        let extra_caps: Vec<(&str, temen_run::HostCap)> = if webgpu {
            #[cfg(feature = "webgpu")]
            {
                vec![(
                    "webgpu",
                    temen_run::webgpu::webgpu_cap(temen_run::webgpu::Surface::None),
                )]
            }
            #[cfg(not(feature = "webgpu"))]
            {
                return Err("--webgpu requires building temen-run with `--features webgpu`".into());
            }
        } else {
            Vec::new()
        };
        let use_interactive = interactive && extra_caps.is_empty();
        // Interactive: the guest's `read` pulls the real stdin a line at a time, and each `write`
        // to its stdout goes straight to the real stream (a tee, flushed per write) — the run
        // still captures stdout, so it is *not* echoed again below.
        let run = if use_interactive {
            run_powerbox_interactive(backend, &module, &argv, &[], limits)?
        } else {
            let config = RunConfig {
                limits,
                stdin,
                args: argv.iter().map(|s| s.to_vec()).collect(),
                ..RunConfig::default()
            };
            instantiate(module)?.run_with_caps(backend, &config, &extra_caps)?
        };
        // Flush captured output to the real streams (process::exit skips destructors, so flush
        // explicitly), then terminate with the guest's exit code.
        let mut out = std::io::stdout().lock();
        if !use_interactive {
            out.write_all(&run.stdout).ok();
        }
        out.flush().ok();
        let mut err = std::io::stderr().lock();
        err.write_all(&run.stderr).ok();
        for note in &run.notes {
            writeln!(err, "temen-run: {note}").ok();
        }
        err.flush().ok();
        process::exit(exit_code(&run.outcome));
    } else {
        // A bare kernel: run entry 0 with zero args and print its result values.
        let args = vec![0i64; module.funcs[0].params.len()];
        let results = run_kernel_on(backend, &module, &args, &cli_limits())?;
        println!("{results:?}");
        Ok(())
    }
}

/// The run's root grant and deadline (CLI policy), the same for every entry kind (#2636): a
/// powerbox program, a bare kernel and a `--specialize` residual.
/// - #2113 — `TEMEN_FUEL`, `TEMEN_MEM`, `TEMEN_CHANNEL`, `TEMEN_SPAWN` and `TEMEN_MAPS` bound the
///   run, a fiber or thread bomb included; each unset is the default grant.
/// - §5 kill-path: `TEMEN_DEADLINE_MS` bounds a possibly-runaway guest so it is detect-and-killed
///   after the deadline instead of hanging the process; unset ⇒ unbounded.
fn cli_limits() -> Limits {
    let env_u64 = |k: &str| env::var(k).ok().and_then(|s| s.parse::<u64>().ok());
    Limits {
        fuel: env_u64("TEMEN_FUEL"),
        deadline: env_u64("TEMEN_DEADLINE_MS")
            .filter(|&ms| ms > 0)
            .map(std::time::Duration::from_millis),
        mem: env_u64("TEMEN_MEM"),
        channel: env_u64("TEMEN_CHANNEL"),
        spawn: env_u64("TEMEN_SPAWN"),
        maps: env_u64("TEMEN_MAPS"),
    }
}

/// The `--specialize` path: partial-evaluate the entry against the declared static/dynamic binding
/// and constant-memory config (§20c), then emit the residual as a binary artifact (`-o`), print it
/// as text (`--emit-text`), or run it as a kernel and print the results.
#[allow(clippy::too_many_arguments)]
fn run_specialize(
    module: &Module,
    backend: Backend,
    func: u32,
    spec_args: Vec<SpecArg>,
    const_regions: Vec<(u64, u64)>,
    rename: Option<(u64, u64)>,
    rename_private: bool,
    optimize: bool,
    outline: bool,
    selective_outline: bool,
    out_path: Option<String>,
    emit_text: bool,
    mut run_args: Vec<i64>,
) -> Result<(), String> {
    // `specialize_module` validates the arity and pads missing bindings with `Dynamic`.
    let opts = SpecializeOpts {
        func,
        args: spec_args,
        const_regions,
        rename,
        rename_private,
        optimize,
        outline,
        selective_outline,
    };
    let residual = specialize_module(module, &opts)?;

    if let Some(path) = out_path {
        let bytes = temen_encode::encode_module(&residual);
        fs::write(&path, &bytes).map_err(|e| format!("write {path}: {e}"))?;
        eprintln!(
            "temen-run: wrote specialized residual to {path} ({} bytes, {} block(s))",
            bytes.len(),
            residual.funcs[0].blocks.len()
        );
        Ok(())
    } else if emit_text {
        print!("{}", temen_text::print_module(&residual));
        Ok(())
    } else {
        // Run the residual as a kernel. Its parameters are the dynamic args, in order.
        let want = residual.funcs[0].params.len();
        if run_args.is_empty() {
            run_args = vec![0i64; want];
        }
        if run_args.len() != want {
            return Err(format!(
                "--run-args has {} value(s) but the residual takes {want} dynamic argument(s)",
                run_args.len()
            ));
        }
        let results = run_kernel_on(backend, &residual, &run_args, &cli_limits())?;
        println!("{results:?}");
        Ok(())
    }
}

/// Parse an unsigned address/size (decimal, or `0x`-prefixed hex).
fn parse_u64v(s: &str) -> Result<u64, String> {
    let s = s.trim();
    let r = if let Some(h) = s.strip_prefix("0x") {
        u64::from_str_radix(h, 16)
    } else {
        s.parse::<u64>()
    };
    r.map_err(|_| format!("invalid number `{s}`"))
}

/// Parse a signed 64-bit value (decimal with optional `-`, or `0x` hex bit-pattern).
fn parse_i64v(s: &str) -> Result<i64, String> {
    let s = s.trim();
    let r = if let Some(h) = s.strip_prefix("0x") {
        u64::from_str_radix(h, 16).map(|u| u as i64)
    } else {
        s.parse::<i64>()
    };
    r.map_err(|_| format!("invalid integer `{s}`"))
}

/// Parse a `lo:hi` window range.
fn parse_region(s: &str) -> Result<(u64, u64), String> {
    let (lo, hi) = s
        .split_once(':')
        .ok_or(format!("region `{s}` must be lo:hi"))?;
    let (lo, hi) = (parse_u64v(lo)?, parse_u64v(hi)?);
    if lo >= hi {
        return Err(format!("region `{s}`: lo must be < hi"));
    }
    Ok((lo, hi))
}

/// Parse one `--arg` parameter binding: `dyn`, `i32:N`, or `i64:N`.
fn parse_arg(s: &str) -> Result<SpecArg, String> {
    if s == "dyn" {
        return Ok(SpecArg::Dynamic);
    }
    let (ty, v) = s
        .split_once(':')
        .ok_or(format!("--arg `{s}` must be `dyn`, `i32:N`, or `i64:N`"))?;
    match ty {
        "i32" => Ok(SpecArg::ConstI32(parse_i64v(v)? as i32)),
        "i64" => Ok(SpecArg::ConstI64(parse_i64v(v)?)),
        _ => Err(format!("--arg type `{ty}` must be i32 or i64")),
    }
}

fn print_usage() {
    eprintln!(
        "usage: temen-run <file.temt|.temen|.c> [--engine jit|bytecode] [--stdin FILE | --interactive] [-- <guest args>]\n\
         \n  Verify a module, then run it sandboxed on the chosen engine (default: jit) under the\n\
         \n  MVP powerbox — or under `temen-posix` (`nim_noc_run`) when the module imports POSIX\n\
         \n  personality ops (`__px_*`, e.g. nimony programs linked on the POSIX edge).\n\
         \n  (stdout/stderr → real streams, exit code = the guest's). `.c` is compiled via\n\
         \n  the chibicc frontend ($TEMEN_CHIBICC or the in-repo build). Arguments after `--`\n\
         \n  are passed to the guest as argv[1..] (argv[0] = the file name; empty environment).\n\
         \n  --engine E     execution engine: `jit` (default) or `bytecode`\n\
         \n  --stdin FILE   the guest's stdin (default: empty)\n\
         \n  --interactive  the guest reads the real stdin a line at a time and its stdout\n\
         \n                 streams live (a REPL guest is live); the default on a terminal\n\
         \n  --webgpu       grant the `webgpu` capability (requires `--features webgpu`)\n\
         \n  env: TEMEN_DEADLINE_MS (kill a runaway guest after N ms),\n\
         \n       TEMEN_FUEL / TEMEN_MEM / TEMEN_CHANNEL / TEMEN_SPAWN / TEMEN_MAPS (the run's\n\
         \n       grant: fuel, bytes of memory and of pipe buffers, live vCPUs with the root's own,\n\
         \n       the host's OS mappings; each unset is the default).\n\
         \n\
         \nlink (D-LINK): statically link units into one runnable module.\n\
         \n  temen-run --link <unit.temt|.temeno|.temen>... [-o OUT.temen | --emit-text]\n\
         \n  Units are text IR (.temt; .temt deprecated) or binary objects (`.temeno`, the v9\n\
         \n  object dialect); each unit's export tables are its link symbols. The linked module\n\
         \n  is re-verified, then written (-o, text or binary by extension) or printed\n\
         \n  (--emit-text).\n\
         \n  temen-run --assemble <unit.temt> -o OUT.temeno\n\
         \n  assembles one text unit to a binary object (for text-emitting frontends, e.g.\n\
         \n  chibicc --emit-object).\n\
         \n\
         \nspecialize (§20c first Futamura projection): turn an interpreter + a fixed program into\n\
         \nthe compiled residual.\n\
         \n  temen-run <file> --specialize [--func N] [--arg BIND]... [--const-region lo:hi]...\n\
         \n                 [--rename lo:hi] [--rename-private] [--outline] [--selective]\n\
         \n                 [--no-optimize]\n\
         \n                 [-o OUT.temen | --emit-text | --run-args v,v,...]\n\
         \n  --arg BIND   per-parameter binding in order: `dyn`, `i32:N`, or `i64:N`\n\
         \n               (parameters without a binding default to `dyn`)\n\
         \n  --const-region lo:hi   promise window bytes [lo,hi) are constant at spec time\n\
         \n  --rename lo:hi         lift a private value-stack/locals range into SSA (Stage 2)\n\
         \n  --outline    specialize calls into shared residual functions (multi-function residual)\n\
         \n               instead of inlining — bounds size; specializes dynamic-depth recursion\n\
         \n  --selective  inline leaves/structure, outline only recursion back-edges (a tight\n\
         \n               recursive residual rather than one function per call site)\n\
         \n  -o OUT.temen  write the (re-verified) residual as a binary artifact; else --emit-text\n\
         \n               prints it as text IR, else it is run as a kernel and its results printed.\n\
         \n  lo/hi/N accept decimal or 0x-hex."
    );
}

/// The process exit code for a finished program: the `Exit(code)`, or `main`'s integer return
/// value (C convention), or 0.
fn exit_code(outcome: &Outcome) -> i32 {
    match outcome {
        Outcome::Exited(c) => *c,
        Outcome::Returned(v) => match v.first() {
            Some(Value::I32(n)) => *n,
            Some(Value::I64(n)) => *n as i32,
            _ => 0,
        },
    }
}

/// The `--link` path (D-LINK): load each unit (`.temt` text, `.temeno` binary object, or an
/// already-resolved `.temen`), pair its first-class export tables into a [`temen_ir::LinkUnit`]
/// (the same conversion the test drivers do), statically link, **re-verify** the result (a
/// unit is untrusted like any frontend output — a cross-unit signature mismatch is caught
/// here), and write it (`-o out.temen|.temt`) or print it (`--emit-text`).
fn run_link(files: &[String], out_path: Option<String>, emit_text: bool) -> Result<(), String> {
    let mut units = Vec::new();
    for f in files {
        let m = load_unit(Path::new(f))?;
        let exports = m.exports.iter().map(|e| (e.name.clone(), e.func)).collect();
        let data_exports = m.data_exports.clone();
        units.push(temen_ir::LinkUnit {
            module: m,
            exports,
            data_exports,
        });
    }
    let mut linked = temen_ir::link(&units).map_err(|e| format!("link failed: {e}"))?;
    verify_module(&linked)
        .map_err(|e| format!("verification of linked module failed (fail-closed): {e:?}"))?;
    // What it writes is in dominance form (#2454), whatever form its units came in, with its integer
    // ops' constants as immediates (#2585); whoever loads it verifies it again.
    linked.raise();
    linked.fold_immediates();
    match out_path {
        Some(p) => {
            if p.ends_with(".temt") || p.ends_with(".ir") || p.ends_with(".txt") {
                fs::write(&p, temen_text::print_module(&linked))
                    .map_err(|e| format!("write `{p}`: {e}"))?;
            } else {
                fs::write(&p, temen_encode::encode_module(&linked))
                    .map_err(|e| format!("write `{p}`: {e}"))?;
            }
            eprintln!("linked {} units -> {p}", files.len());
            Ok(())
        }
        None if emit_text => {
            print!("{}", temen_text::print_module(&linked));
            Ok(())
        }
        None => Err("--link needs -o OUT.temen (or --emit-text)".into()),
    }
}

/// Is this extension the text-IR form, and warn once per file on the deprecated spelling.
/// `.temt` is canonical (the text member of the `.temt`/`.temen`/`.temeno` triple); the older
/// `.ir`/`.txt` spellings still load but steer users to `.temt`.
fn is_text_ext(ext: &str, path: &Path) -> bool {
    match ext {
        "temt" => true,
        "ir" | "txt" => {
            eprintln!(
                "temen-run: note: `.{ext}` is deprecated for text IR — rename {} to `.temt`",
                path.display()
            );
            true
        }
        _ => false,
    }
}

/// Load a **link unit** by extension: `.temt` text (which may carry the link forms; `.temt`
/// deprecated), or `.temeno`/`.temen`/`.bin` binary via `decode_unit` (the object dialect; an
/// already-resolved runnable module is a degenerate unit and links fine).
fn load_unit(path: &Path) -> Result<Module, String> {
    let ext = path.extension().and_then(|e| e.to_str()).unwrap_or("");
    if is_text_ext(ext, path) {
        let text = fs::read_to_string(path).map_err(|e| format!("read {}: {e}", path.display()))?;
        return temen_text::parse_module(&text).map_err(|e| format!("parse text IR: {e:?}"));
    }
    match ext {
        "temeno" | "temen" | "bin" => {
            let bytes = fs::read(path).map_err(|e| format!("read {}: {e}", path.display()))?;
            temen_encode::decode_unit(&bytes).map_err(|e| format!("decode unit: {e:?}"))
        }
        other => Err(format!(
            "unknown unit extension `.{other}` — expected .temt, .temeno, or .temen"
        )),
    }
}

/// Load a module by file extension: `.temt` text IR (`.temt` deprecated), `.temen`/`.bin` binary,
/// or `.c` C source (compiled through the frontend).
fn load_module(path: &Path) -> Result<Module, String> {
    let ext = path.extension().and_then(|e| e.to_str()).unwrap_or("");
    if is_text_ext(ext, path) {
        let text = fs::read_to_string(path).map_err(|e| format!("read {}: {e}", path.display()))?;
        return temen_text::parse_module(&text).map_err(|e| format!("parse text IR: {e:?}"));
    }
    match ext {
        "temeno" => Err("`.temeno` is an object (a pre-link unit) — link it first: \
             temen-run --link <units...> -o out.temen"
            .into()),
        "temen" | "bin" => {
            let bytes = fs::read(path).map_err(|e| format!("read {}: {e}", path.display()))?;
            temen_encode::decode_module(&bytes).map_err(|e| match e {
                temen_encode::DecodeError::ObjectInput => "this file is an object (a pre-link \
                     unit) — link it first: temen-run --link <units...> -o out.temen"
                    .to_string(),
                e => format!("decode binary module: {e:?}"),
            })
        }
        "c" => {
            let ir = compile_c(path)?;
            temen_text::parse_module(&ir).map_err(|e| format!("parse frontend IR: {e:?}"))
        }
        other => Err(format!(
            "unknown extension `.{other}` — expected .temt, .temen, or .c"
        )),
    }
}

/// Compile a C source file to text IR through the chibicc frontend (the same `--emit-ir`
/// backend the tests use). The guest is *untrusted for escape* (§2a) — the verifier re-checks
/// whatever the frontend emits.
fn compile_c(path: &Path) -> Result<String, String> {
    let chibicc = locate_chibicc()?;
    let dir = fresh_temp_dir()?;
    let ir_out = dir.join("out.temt");
    let result = (|| {
        let ok = Command::new(&chibicc)
            .args([
                "-cc1",
                "--emit-ir",
                "-cc1-input",
                path.to_str().ok_or("non-UTF-8 input path")?,
                "-cc1-output",
                ir_out.to_str().ok_or("non-UTF-8 temp path")?,
                path.to_str().unwrap(),
            ])
            .status()
            .map_err(|e| format!("run chibicc ({}): {e}", chibicc.display()))?
            .success();
        if !ok {
            return Err("chibicc failed to compile the C source".into());
        }
        fs::read_to_string(&ir_out).map_err(|e| format!("read frontend IR: {e}"))
    })();
    // Don't leak the intermediate dir (and its IR file) regardless of outcome.
    let _ = fs::remove_dir_all(&dir);
    result
}

/// Create a fresh, **owner-only** temp *directory* to hold the frontend's IR output, returning its
/// path. chibicc's `-cc1-output` (and our read-back) reopen the IR **by path**, which follows
/// symlinks — so an unpredictable filename + `O_EXCL` on the *file* still left a swap window between
/// our create and chibicc's reopen. Containing the IR in a private directory closes it: the name is
/// OS-RNG-seeded (`RandomState`, process-secret seed), the directory is created **non-recursively**
/// (`mkdir(2)` — which returns `EEXIST` rather than following a pre-planted symlink at that path),
/// and on unix it is mode `0700`, so a different-uid attacker cannot traverse it to place or swap
/// `out.temt`. `$TEMEN_CHIBICC`/`.c` compilation is a trusted-operator path (the binary it runs is
/// operator-chosen); this removes the residual reopen-by-path TOCTOU on top of that.
fn fresh_temp_dir() -> Result<PathBuf, String> {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let rnd = RandomState::new().hash_one((process::id(), nanos));
    let dir = env::temp_dir().join(format!("temen_run_{rnd:016x}"));
    // `mut` is used only on unix (the `mode` call below); on other targets the cfg block is empty,
    // so silence the would-be `unused_mut` warning there rather than under `-D warnings` failing CI.
    #[cfg_attr(not(unix), allow(unused_mut))]
    let mut b = fs::DirBuilder::new();
    // Non-recursive create: fails (EEXIST) on any pre-existing path — including a planted symlink —
    // rather than following it. On unix, restrict to owner so the inner file can't be swapped.
    #[cfg(unix)]
    {
        use std::os::unix::fs::DirBuilderExt;
        b.mode(0o700);
    }
    b.create(&dir)
        .map_err(|e| format!("create temp IR dir: {e}"))?;
    Ok(dir)
}

/// Find the chibicc binary: `$TEMEN_CHIBICC`, else the in-repo `frontend/chibicc/chibicc` (built
/// on demand via `make`, when `temen-run` is run from its source tree).
///
/// The build holds the tree's `.cache.lock`, the OS file lock the test suites take for the same
/// tree (`crates/temen/tests/support/cache_lock.rs`). Two unlocked `make`s there compile the same
/// `.o`, link a half-written one, or rewrite `chibicc` while another process runs it (#1610). Under
/// the lock the first caller builds and every later one finds the tree up to date. A failed build
/// is an error: the binary it leaves behind, if any, is stale or partial.
fn locate_chibicc() -> Result<PathBuf, String> {
    if let Ok(p) = env::var("TEMEN_CHIBICC") {
        return Ok(PathBuf::from(p));
    }
    const UNAVAILABLE: &str =
        "set $TEMEN_CHIBICC to the frontend binary, or pass a .temt/.temen file";
    // `CARGO_MANIFEST_DIR` is `<repo>/crates/temen-run`; the frontend is `<repo>/frontend/chibicc`.
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .ancestors()
        .nth(2)
        .ok_or("cannot locate the repo root")?
        .join("frontend/chibicc");
    if !dir.is_dir() {
        return Err(format!("cannot find chibicc — {UNAVAILABLE}"));
    }
    let lock = fs::File::options()
        .create(true)
        .truncate(false)
        .write(true)
        .open(dir.join(".cache.lock"))
        .and_then(|f| f.lock().map(|()| f))
        .map_err(|e| format!("cannot lock the chibicc tree {}: {e}", dir.display()))?;
    let built = Command::new("make").arg("-s").current_dir(&dir).status();
    drop(lock);
    match built {
        Ok(s) if s.success() => Ok(dir.join("chibicc")),
        Ok(s) => Err(format!("building chibicc failed ({s}) — {UNAVAILABLE}")),
        Err(e) => Err(format!("cannot build chibicc: `make`: {e} — {UNAVAILABLE}")),
    }
}
