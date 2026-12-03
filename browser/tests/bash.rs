//! **GNU bash in the browser** (#1080 slice 1) — the playground `bash_exec` entry running the real
//! whole-program bash module on the bytecode engine under the POSIX personality, the browser twin of
//! `demos/bash`'s native `bash_probe`/capstone.
//!
//! bash is **GPLv3 and never vendored** (`demos/bash/build_bitcode.sh` fetches it from ftp.gnu.org),
//! so there is no committed `bash.temen` fixture the way `shell.temen` is committed — it is a
//! build-at-deploy asset. These tests therefore **gate on the locally-built asset**: point
//! `TEMEN_BASH_TEMEN` at a `bash.temen` (default `/tmp/temen_bash_cache/bash.temen`), or the test
//! skips-loud like the #802 capstone does offline. Build it with the on-ramp translator (the same
//! `temen-llvm-translate` binary the browser Postgres asset uses), matching the browser host:
//!   (cd crates/temen-run/demos/bash && ./build_bitcode.sh)        # → bash_linked.ll
//!   (cd crates/temen-llvm && cargo build --release --bin temen-llvm-translate \
//!      && ./target/release/temen-llvm-translate /tmp/temen_bash_cache/bash_linked.ll \
//!         -o /tmp/temen_bash_cache/bash.temen --host-page 65536 --stub-externs --null-guard)
//! `--null-guard` is **required**, not optional: the coreutils in `/bin` (chibicc `--child-entry`)
//! are guarded, so their args base is `guard+128`; bash's `execve` must write the child argv to the
//! same place, which it only does when bash is guarded too. A guard-0 bash writes argv at 128 and the
//! guarded `seq`/`echo` read an empty region at 16512 (external commands run argv-less). `--host-page
//! 65536` matches the wasm host's 64 KiB pages (D40), as for every browser-target asset.

use temen_browser::{bash_exec, bash_exec_with, STATUS_EXIT};

/// The committed `/bin` coreutils (repo-owned C — unlike GPLv3 bash, these ARE vendored). Decode each
/// and return `(path, module)` for `bash_exec_with` to register as filesystem executables, so bash
/// resolves an external command (`seq` → `/bin/seq`) and fork → execve's it.
/// Regenerate the fixtures with the `gen_browser_bash_coreutils` ignored test (see c_shell.rs).
fn load_coreutils() -> Vec<(&'static str, temen_ir::Module)> {
    let raw: &[(&str, &[u8])] = &[
        ("/bin/true", include_bytes!("fixtures/bin_true.temen")),
        ("/bin/false", include_bytes!("fixtures/bin_false.temen")),
        ("/bin/echo", include_bytes!("fixtures/bin_echo.temen")),
        ("/bin/cat", include_bytes!("fixtures/bin_cat.temen")),
        ("/bin/seq", include_bytes!("fixtures/bin_seq.temen")),
        ("/bin/head", include_bytes!("fixtures/bin_head.temen")),
        ("/bin/wc", include_bytes!("fixtures/bin_wc.temen")),
        ("/bin/sort", include_bytes!("fixtures/bin_sort.temen")),
        ("/bin/uniq", include_bytes!("fixtures/bin_uniq.temen")),
        ("/bin/ls", include_bytes!("fixtures/bin_ls.temen")),
        ("/bin/pwd", include_bytes!("fixtures/bin_pwd.temen")),
        ("/bin/grep", include_bytes!("fixtures/bin_grep.temen")),
        ("/bin/tr", include_bytes!("fixtures/bin_tr.temen")),
        ("/bin/cut", include_bytes!("fixtures/bin_cut.temen")),
        ("/bin/tail", include_bytes!("fixtures/bin_tail.temen")),
        ("/bin/tac", include_bytes!("fixtures/bin_tac.temen")),
        ("/bin/rev", include_bytes!("fixtures/bin_rev.temen")),
        ("/bin/nl", include_bytes!("fixtures/bin_nl.temen")),
        ("/bin/fold", include_bytes!("fixtures/bin_fold.temen")),
        (
            "/bin/basename",
            include_bytes!("fixtures/bin_basename.temen"),
        ),
        ("/bin/dirname", include_bytes!("fixtures/bin_dirname.temen")),
        ("/bin/tee", include_bytes!("fixtures/bin_tee.temen")),
        ("/bin/touch", include_bytes!("fixtures/bin_touch.temen")),
        ("/bin/mkdir", include_bytes!("fixtures/bin_mkdir.temen")),
        ("/bin/rmdir", include_bytes!("fixtures/bin_rmdir.temen")),
        ("/bin/rm", include_bytes!("fixtures/bin_rm.temen")),
        ("/bin/cp", include_bytes!("fixtures/bin_cp.temen")),
        ("/bin/mv", include_bytes!("fixtures/bin_mv.temen")),
    ];
    raw.iter()
        .map(|(path, bytes)| {
            (
                *path,
                temen_encode::decode_module(bytes).expect("decode coreutil"),
            )
        })
        .collect()
}

/// Load the deploy-built bash module, or `None` (with a loud note) when it is absent — the CI/offline
/// skip, since the GPLv3 asset is never in the tree.
fn load_bash() -> Option<temen_ir::Module> {
    let path = std::env::var("TEMEN_BASH_TEMEN")
        .unwrap_or_else(|_| "/tmp/temen_bash_cache/bash.temen".to_string());
    let bytes = std::fs::read(&path).ok()?;
    Some(temen_encode::decode_module(&bytes).expect("decode bash.temen"))
}

/// `bash -c 'echo …'` — the headline: the real shell parses argv from the powerbox args buffer, runs
/// the command, and its `write(1, …)` lands in the personality's captured stdout.
#[test]
fn bash_dash_c_echo() {
    let Some(m) = load_bash() else {
        eprintln!("note: skipping bash_dash_c_echo — no bash.temen (set TEMEN_BASH_TEMEN or run build_bitcode.sh + bash_asset)");
        return;
    };
    let out = bash_exec(&m, &[b"bash", b"-c", b"echo hi from browser bash"], b"");
    // bash always leaves through `exit_shell` → the personality exit → `Trap::Exit`, so a clean run
    // is STATUS_EXIT with code 0 (never STATUS_OK — that is a C `main` that *returns*).
    assert_eq!(
        out.status,
        STATUS_EXIT,
        "bash -c should exit cleanly (stderr: {})",
        String::from_utf8_lossy(&out.stderr)
    );
    assert_eq!(out.exit_code, 0, "clean exit code");
    assert_eq!(
        String::from_utf8_lossy(&out.stdout),
        "hi from browser bash\n"
    );
}

/// Argv seeding carries multiple words + an arithmetic expansion — proves the whole `{argc,envc}`
/// blob (not just argv[2]) reaches bash's `_start`.
#[test]
fn bash_dash_c_arithmetic() {
    let Some(m) = load_bash() else {
        eprintln!("note: skipping bash_dash_c_arithmetic — no bash.temen");
        return;
    };
    let out = bash_exec(&m, &[b"bash", b"-c", b"echo $((6 * 7))"], b"");
    assert_eq!(
        out.status,
        STATUS_EXIT,
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert_eq!(out.exit_code, 0);
    assert_eq!(String::from_utf8_lossy(&out.stdout), "42\n");
}

/// An explicit `exit N` — the #1062 path (a `COPY_PROCENV` `longjmp` on every `bash -c`) resolving on
/// the bytecode tier, and the exit code flowing back through the personality as `Trap::Exit`.
#[test]
fn bash_dash_c_exit_code() {
    let Some(m) = load_bash() else {
        eprintln!("note: skipping bash_dash_c_exit_code — no bash.temen");
        return;
    };
    let out = bash_exec(&m, &[b"bash", b"-c", b"echo before; exit 7"], b"");
    assert_eq!(
        out.status, STATUS_EXIT,
        "explicit exit should report STATUS_EXIT"
    );
    assert_eq!(
        out.exit_code, 7,
        "the real exit code, not the fork-twin crash status"
    );
    assert_eq!(String::from_utf8_lossy(&out.stdout), "before\n");
}

/// #1080 slice 2 — an **external command as the last of `-c`**: bash's process-saving optimization
/// `execve`s the final simple command directly on its own (root) task instead of fork+exec+wait. So
/// `bash -c 'seq 3'` image-replaces the root bash with `/bin/seq` (carrying bash's personality — its
/// fd 1 — via the shared `exec_carry`), and `seq` returns its exit code (0). The coreutil's stdout is
/// the run's output.
#[test]
fn bash_dash_c_external_seq_last() {
    let Some(bash) = load_bash() else {
        eprintln!("note: skipping bash_dash_c_external_seq_last — no bash.temen");
        return;
    };
    let bins = load_coreutils();
    let bin_refs: Vec<(&str, &temen_ir::Module)> = bins.iter().map(|(p, m)| (*p, m)).collect();
    let out = bash_exec_with(&bash, &[b"bash", b"-c", b"seq 3"], b"", &bin_refs);
    // The last command is exec'd on the root, so `seq` *returns* its status (STATUS_OK, value 0) —
    // it did not go through bash's own `exit_shell` (which would be STATUS_EXIT).
    assert_eq!(
        out.status,
        temen_browser::STATUS_OK,
        "seq exec'd on the root returns its status (status={} stdout={:?} stderr={:?})",
        out.status,
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr),
    );
    assert_eq!(out.value, 0, "seq's exit status");
    assert_eq!(String::from_utf8_lossy(&out.stdout), "1\n2\n3\n");
}

/// #1080 — a **fork-twin exec**: a non-final external command forces bash to fork → execve (rather
/// than exec-the-last-command). `bash -c 'seq 2; echo done'` forks a twin for `seq 2`, the twin
/// image-replaces with `/bin/seq`, bash reaps it, then runs the builtin `echo done` and exits.
///
/// The whole fork-twin-exec argv path composes on the bytecode engine: the twin `execve`s `/bin/seq`
/// carrying bash's fd 1, bash reaps it, then the builtin `echo done` runs. Gates on the deploy-built
/// `bash.temen` (skips-loud when absent). NB: the asset must be built with `--null-guard` so bash's
/// args base (`guard+128`) matches the guarded coreutils' — a guard-mismatched bash writes the child
/// argv where the coreutil never reads it (an earlier stale-`bash_linked.ll` symptom; see header doc).
#[test]
fn bash_dash_c_external_seq_forked() {
    let Some(bash) = load_bash() else {
        eprintln!("note: skipping bash_dash_c_external_seq_forked — no bash.temen");
        return;
    };
    let bins = load_coreutils();
    let bin_refs: Vec<(&str, &temen_ir::Module)> = bins.iter().map(|(p, m)| (*p, m)).collect();
    let out = bash_exec_with(
        &bash,
        &[b"bash", b"-c", b"seq 2; echo done"],
        b"",
        &bin_refs,
    );
    assert_eq!(
        out.status,
        STATUS_EXIT,
        "bash exits after reaping the forked seq (status={} stdout={:?} stderr={:?})",
        out.status,
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr),
    );
    assert_eq!(
        String::from_utf8_lossy(&out.stdout),
        "1\n2\ndone\n",
        "exit={} value={} stderr={:?}",
        out.exit_code,
        out.value,
        String::from_utf8_lossy(&out.stderr)
    );
}

/// #1080 — a **two-stage pipeline of external commands** in the browser: `echo hi | cat`. bash forks
/// both stages, wires a CorePipe between them, each twin `execve`s its coreutil (`/bin/echo`,
/// `/bin/cat`), the reader blocks on the pipe until the writer's bytes arrive, then EOFs when it exits.
///
/// Root-caused and fixed: the wedge was an engine LIVELOCK, not a pipe bug — the root bash's
/// `waitpid(-1)` park (`BlockedReapPersonality(None)`) was re-woken forever by the already-reaped
/// `echo` twin (a stale `Done` entry in the any-child wake set), and the endlessly re-woken root
/// (lowest task index) starved the `cat` twin, which never got scheduled at all. The fix prunes
/// consumed Done twins from the wake set when an any-child parker re-parks (bytecode.rs ReapWait arm).
/// Diagnosed natively via `bash_probe` (`BASH_PROBE_BACKEND=bytecode`) — same asset, same personality,
/// reliable builds — where the pick counts showed root:~2M, echo:1, cat:0.
#[test]
fn bash_dash_c_pipeline_echo_cat() {
    let Some(bash) = load_bash() else {
        eprintln!("note: skipping bash_dash_c_pipeline_echo_cat — no bash.temen");
        return;
    };
    let bins = load_coreutils();
    let bin_refs: Vec<(&str, &temen_ir::Module)> = bins.iter().map(|(p, m)| (*p, m)).collect();
    let out = bash_exec_with(&bash, &[b"bash", b"-c", b"echo hi | cat"], b"", &bin_refs);
    assert_eq!(
        out.status,
        STATUS_EXIT,
        "status={} stdout={:?} stderr={:?}",
        out.status,
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr),
    );
    assert_eq!(String::from_utf8_lossy(&out.stdout), "hi\n");
}

/// #801 — the **`cut` coreutil** in real pipelines: field mode (`-d`/`-f` with a comma list and an
/// open `N-` range), char mode (`-c` range), and the GNU no-delimiter passthrough — each `echo`/`printf`
/// piped into `/bin/cut`, exec'd on the bytecode engine. Outputs are byte-verified against native
/// `cut` (`b:d` / `bcd` / `r s` / the passthrough+field / multi-line field). Adds `cut` to bash's `/bin`
/// so real pipelines like `ls | grep .txt | cut -d. -f1` run in the card.
#[test]
fn bash_dash_c_cut_pipeline() {
    let Some(bash) = load_bash() else {
        eprintln!("note: skipping bash_dash_c_cut_pipeline — no bash.temen");
        return;
    };
    let bins = load_coreutils();
    let bin_refs: Vec<(&str, &temen_ir::Module)> = bins.iter().map(|(p, m)| (*p, m)).collect();
    let script = "echo 'a:b:c:d' | cut -d: -f2,4; \
                  echo abcdef | cut -c2-4; \
                  echo 'p q r s' | cut -d' ' -f3-; \
                  printf 'nodlim\\nx:y\\n' | cut -d: -f1";
    let out = bash_exec_with(&bash, &[b"bash", b"-c", script.as_bytes()], b"", &bin_refs);
    assert_eq!(
        out.status,
        STATUS_EXIT,
        "status={} stdout={:?} stderr={:?}",
        out.status,
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr),
    );
    // Byte-for-byte the native `cut` output for the same four pipelines.
    assert_eq!(
        String::from_utf8_lossy(&out.stdout),
        "b:d\nbcd\nr s\nnodlim\nx\n"
    );
}

/// #801 — the **tier-1 + tier-2 coreutil batch** in real `bash -c` pipelines: `tail -n`, `rev`,
/// `tac`, `nl`, `fold -w`, and the args-only `basename`/`dirname` path staples, each exec'd on the
/// bytecode engine and byte-verified against the GNU shapes. Rounds out bash's `/bin` so scripts can
/// filter and re-shape streams (and munge paths) the way a real shell does.
#[test]
fn bash_dash_c_tier1_tier2_coreutils() {
    let Some(bash) = load_bash() else {
        eprintln!("note: skipping bash_dash_c_tier1_tier2_coreutils — no bash.temen");
        return;
    };
    let bins = load_coreutils();
    let bin_refs: Vec<(&str, &temen_ir::Module)> = bins.iter().map(|(p, m)| (*p, m)).collect();
    let script = "seq 1 5 | tail -n 2; \
                  echo 'x y z' | rev; \
                  printf 'a\\nb\\nc\\n' | tac; \
                  printf 'p\\nq\\n' | nl; \
                  echo abcdef | fold -w2; \
                  basename /usr/local/bin.txt .txt; \
                  dirname /usr/local/bin";
    let out = bash_exec_with(&bash, &[b"bash", b"-c", script.as_bytes()], b"", &bin_refs);
    // The final simple command (`dirname`) is exec'd on the root via bash's process-saving
    // optimization, so it *returns* its status (STATUS_OK, 0) rather than going through
    // bash's own `exit_shell` — the same contract as `bash_dash_c_external_seq_last`.
    assert_eq!(
        out.status,
        temen_browser::STATUS_OK,
        "status={} stdout={:?} stderr={:?}",
        out.status,
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr),
    );
    assert_eq!(
        String::from_utf8_lossy(&out.stdout),
        "4\n5\nz y x\nc\nb\na\n     1\tp\n     2\tq\nab\ncd\nef\nbin\n/usr/local\n"
    );
}

/// #801 — the **tier-3 filesystem writers** through real bash: `tee` writes a file (and echoes),
/// `cp`/`mv` move its bytes, `cat` reads each result back, `touch` makes an empty file, `mkdir`/`rmdir`
/// create and drop a directory — all exec'd coreutils mutating bash's shared memfs. Proves the write
/// surface (`open(O_CREAT)` + `file_write`, `unlink`, `rename`, `mkdir`, `rmdir`) is reachable from a
/// real shell in the browser, not just filter pipelines.
#[test]
fn bash_dash_c_fs_writers() {
    let Some(bash) = load_bash() else {
        eprintln!("note: skipping bash_dash_c_fs_writers — no bash.temen");
        return;
    };
    let bins = load_coreutils();
    let bin_refs: Vec<(&str, &temen_ir::Module)> = bins.iter().map(|(p, m)| (*p, m)).collect();
    // tee echoes "one" and writes it to `a`; cp→b, mv b→c, cat each; touch an empty `t` (cat prints
    // nothing); rm/mkdir/rmdir mutate silently; the builtin `echo done` ends the run via exit_shell.
    let script = "echo one | tee a; cp a b; cat b; mv b c; cat c; \
                  touch t; cat t; rm a; mkdir d; rmdir d; echo done";
    let out = bash_exec_with(&bash, &[b"bash", b"-c", script.as_bytes()], b"", &bin_refs);
    assert_eq!(
        out.status,
        STATUS_EXIT,
        "status={} stdout={:?} stderr={:?}",
        out.status,
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr),
    );
    assert_eq!(
        String::from_utf8_lossy(&out.stdout),
        "one\none\none\ndone\n"
    );
}

/// #801 — **recursive `cp -r` / `rm -r`** through real bash: build a small tree, deep-copy it,
/// read the copy back, remove the original recursively, confirm the copy survives, then remove it
/// too. Exercises the exec'd coreutils' opendir/readdir walk + unlink/rmdir/mkdir over bash's shared
/// memfs (bash's `printf > file` redirection seeds the tree via its own open).
#[test]
fn bash_dash_c_recursive_fs() {
    let Some(bash) = load_bash() else {
        eprintln!("note: skipping bash_dash_c_recursive_fs — no bash.temen");
        return;
    };
    let bins = load_coreutils();
    let bin_refs: Vec<(&str, &temen_ir::Module)> = bins.iter().map(|(p, m)| (*p, m)).collect();
    let script = "mkdir -p d/sub; printf 'A\\n' > d/a; printf 'C\\n' > d/sub/c; \
                  cp -r d e; cat e/a; cat e/sub/c; \
                  rm -rf d; cat e/sub/c; echo done";
    let out = bash_exec_with(&bash, &[b"bash", b"-c", script.as_bytes()], b"", &bin_refs);
    assert_eq!(
        out.status,
        STATUS_EXIT,
        "status={} stdout={:?} stderr={:?}",
        out.status,
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr),
    );
    // cat e/a, cat e/sub/c, (rm -rf d), cat e/sub/c (copy survives), echo done
    assert_eq!(String::from_utf8_lossy(&out.stdout), "A\nC\nC\ndone\n");
}

/// #1080 — a **three-stage coreutil pipeline** in the browser: `seq 5 | head -n 3 | wc -l` → `3`. Three
/// forks, three `execve`d coreutils, two CorePipes, every read park + carried pipe end + EOF + reap
/// composing under real bash on the bytecode engine — the milestone capstone.
///
/// Fixed by the same any-child-wake prune as `bash_dash_c_pipeline_echo_cat` above (see its doc) —
/// three forks, three exec'd coreutils, two CorePipes, read parks + EOF + reaps composing under real
/// bash on the bytecode engine.
#[test]
fn bash_dash_c_pipeline_seq_head_wc() {
    let Some(bash) = load_bash() else {
        eprintln!("note: skipping bash_dash_c_pipeline_seq_head_wc — no bash.temen");
        return;
    };
    let bins = load_coreutils();
    let bin_refs: Vec<(&str, &temen_ir::Module)> = bins.iter().map(|(p, m)| (*p, m)).collect();
    let out = bash_exec_with(
        &bash,
        &[b"bash", b"-c", b"seq 5 | head -n 3 | wc -l"],
        b"",
        &bin_refs,
    );
    assert_eq!(
        out.status,
        STATUS_EXIT,
        "status={} stdout={:?} stderr={:?}",
        out.status,
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr),
    );
    // wc -l prints the line count (3), typically right-padded/whitespace-formatted; assert it contains 3.
    let s = String::from_utf8_lossy(&out.stdout);
    assert!(s.trim() == "3", "expected line count 3, got {s:?}");
}

/// Regression pin running without `bash.temen`: a minimal POSIX parent forks, `execve`s the
/// committed `/bin/seq` coreutil (`seq 2`), and reaps it through `bash_exec_with`.
#[test]
fn posix_fork_execve_committed_bin_seq() {
    let seq = temen_encode::decode_module(include_bytes!("fixtures/bin_seq.temen")).unwrap();
    let parent_src = r#"memory 17
import 0 "__px_fork" (i64) -> (i64)
import 1 "__px_execve" (i64, i64, i64) -> (i64)
import 2 "__px_waitpid" (i64, i64, i64) -> (i64)
import 3 "__px_exit" (i64) -> ()
data ro 49152 "/bin/seq\x00"
data ro 49168 "seq\x00"
data ro 49184 "2\x00"
func () -> (i64) {
block 0 () {
  vz = i64.const 0
  vpid = call.import 0 (vz)
  vis_child = i64.eq vpid vz
  br_if vis_child 1() 2(vpid)
}
block 1 () {
  vargv = i64.const 32768
  va0 = i64.const 49168
  va1 = i64.const 49184
  vnull = i64.const 0
  i64.store vargv va0
  i64.store vargv va1 offset=8
  i64.store vargv vnull offset=16
  vpath = i64.const 49152
  verr = call.import 1 (vpath, vargv, vnull)
  call.import 3 (verr)
  return verr
}
block 2 (vcpid: i64) {
  vst = i64.const 32800
  vzero = i64.const 0
  vw = call.import 2 (vcpid, vst, vzero)
  vcode = i32.load vst
  vcode64 = i64.extend_i32_s vcode
  return vcode64
}
}
export 0 func "_start" 0
"#;
    let parent = temen_text::parse_module(parent_src).expect("parse parent");
    let out = bash_exec_with(&parent, &[b"parent"], b"", &[("/bin/seq", &seq)]);
    assert_eq!(
        String::from_utf8_lossy(&out.stdout),
        "1\n2\n",
        "status={} value={} exit_code={} stderr={:?}",
        out.status,
        out.value,
        out.exit_code,
        String::from_utf8_lossy(&out.stderr)
    );
}

/// Regression pin for GNU bash's exact exec path (`posix_libc/exec.c`): `__px_fork` ->
/// `__px_exec_resolve("/bin/seq", 8)` -> pack `{argc=2, envc=0, "seq\02\0"}` at `module_args_base`
/// (16512) -> `CAP_SELF` op 14 (`exec_module`) -> `__px_waitpid`.
#[test]
fn posix_fork_exec_resolve_and_self_exec_bin_seq() {
    let seq = temen_encode::decode_module(include_bytes!("fixtures/bin_seq.temen")).unwrap();
    let parent_src = r#"memory 17
import 0 "__px_fork" (i64) -> (i64)
import 1 "__px_exec_resolve" (i64, i64) -> (i64)
import 2 "__px_waitpid" (i64, i64, i64) -> (i64)
import 3 "__px_exit" (i64) -> ()
data ro 49152 "/bin/seq\x00"
func () -> (i64) {
block 0 () {
  vz = i64.const 0
  vpid = call.import 0 (vz)
  vis_child = i64.eq vpid vz
  br_if vis_child 1() 2(vpid)
}
block 1 () {
  vpath = i64.const 49152
  vplen = i64.const 8
  vm = call.import 1 (vpath, vplen)
  vbase = i64.const 16512
  vargc = i32.const 2
  venvc = i32.const 0
  i32.store vbase vargc
  i32.store vbase venvc offset=4
  vstrs = i64.const 214755796339
  i64.store vbase vstrs offset=8
  vzero32 = i32.const 0
  vz64 = i64.const 0
  v17 = i64.const 17
  verr = call.cap 4294967295 14 (i64, i64, i64, i64, i64) -> (i64) vzero32 (vm, vz64, vz64, vz64, v17)
  call.import 3 (verr)
  return verr
}
block 2 (vcpid: i64) {
  vst = i64.const 32800
  vzero = i64.const 0
  vw = call.import 2 (vcpid, vst, vzero)
  vcode = i32.load vst
  vcode64 = i64.extend_i32_s vcode
  return vcode64
}
}
export 0 func "_start" 0
"#;
    let parent = temen_text::parse_module(parent_src).expect("parse parent");
    let out = bash_exec_with(&parent, &[b"parent"], b"", &[("/bin/seq", &seq)]);
    assert_eq!(
        String::from_utf8_lossy(&out.stdout),
        "1\n2\n",
        "status={} value={} exit_code={} stderr={:?}",
        out.status,
        out.value,
        out.exit_code,
        String::from_utf8_lossy(&out.stderr)
    );
}

/// Regression pin for bash's multi-pipeline pattern (`echo piped | cat` followed by
/// `seq 5 | head -n 3`): open and close a first pipe (bumping its handle slots to generation 2),
/// then open a second pipe (generation 2 handles), fork two children that `dup2` the pipe ends,
/// close the unused ends, and exec `/bin/seq 5` and `/bin/head -n 3` via `OP_EXEC_RESOLVE` +
/// `CAP_SELF` op 14 (`exec_module`). Without generation-preserving `Powerbox::clone_for_fork`,
/// the generation-2 pipe handles trap with `CapFault` in the forked children.
#[test]
fn posix_reused_pipe_generation_across_fork_and_exec_pipeline() {
    let seq = temen_encode::decode_module(include_bytes!("fixtures/bin_seq.temen")).unwrap();
    let head = temen_encode::decode_module(include_bytes!("fixtures/bin_head.temen")).unwrap();
    let pack_stores = |argv: &[&[u8]]| -> String {
        let blob = temen_ir::write_args_blob(argv, &[]);
        let mut s = String::new();
        for (i, chunk) in blob.chunks(4).enumerate() {
            let mut b = [0u8; 4];
            b[..chunk.len()].copy_from_slice(chunk);
            let v = i32::from_le_bytes(b);
            let off = i * 4;
            s.push_str(&format!(
                "  vw{i} = i32.const {v}\n  i32.store vbase vw{i} offset={off}\n"
            ));
        }
        s
    };
    let seq_stores = pack_stores(&[b"seq", b"5"]);
    let head_stores = pack_stores(&[b"head", b"-n", b"3"]);
    let parent_src = format!(
        r#"memory 17
import 0 "__px_fork" (i64) -> (i64)
import 1 "__px_exec_resolve" (i64, i64) -> (i64)
import 2 "__px_waitpid" (i64, i64, i64) -> (i64)
import 3 "__px_exit" (i64) -> ()
import 4 "__px_pipe_adopt" (i64, i64, i64) -> (i64)
import 5 "__px_dup2" (i64, i64) -> (i64)
import 6 "__px_close" (i64) -> (i64)
data ro 49152 "/bin/seq\x00"
data ro 49168 "/bin/head\x00"
func () -> (i64) {{
block 0 () {{
  vzero32 = i32.const 0
  vpbuf = i64.const 32768
  vfbuf = i64.const 32784
  ; Pipe 1: mint and immediately close both core ends so those slots advance to generation 2.
  vpr1 = call.cap 4294967295 16 (i64) -> (i64) vzero32 (vpbuf)
  vr1 = i32.load vpbuf
  vw1 = i32.load vpbuf offset=4
  vc1 = call.cap 0 2 () -> (i64) vr1 ()
  vc2 = call.cap 0 2 () -> (i64) vw1 ()
  ; Pipe 2: reuses the same slots at generation 2, adopted into POSIX fds.
  vpr2 = call.cap 4294967295 16 (i64) -> (i64) vzero32 (vpbuf)
  vr2 = i32.load vpbuf
  vw2 = i32.load vpbuf offset=4
  vr2_64 = i64.extend_i32_s vr2
  vw2_64 = i64.extend_i32_s vw2
  vad = call.import 4 (vr2_64, vw2_64, vfbuf)
  vrfd32 = i32.load vfbuf
  vwfd32 = i32.load vfbuf offset=4
  vrfd = i64.extend_i32_s vrfd32
  vwfd = i64.extend_i32_s vwfd32
  ; Fork child 1 (`seq 5` writing to pipe 2 write end).
  vz = i64.const 0
  vpid1 = call.import 0 (vz)
  vis1 = i64.eq vpid1 vz
  br_if vis1 1(vr2, vw2, vrfd, vwfd) 2(vr2, vw2, vrfd, vwfd, vpid1)
}}
block 1 (cr2: i32, cw2: i32, crfd: i64, cwfd: i64) {{
  vone = i64.const 1
  vd1 = call.import 5 (cwfd, vone)
  vcr = call.import 6 (crfd)
  vcrh = call.cap 0 2 () -> (i64) cr2 ()
  vcw = call.import 6 (cwfd)
  vpath = i64.const 49152
  vplen = i64.const 8
  vm = call.import 1 (vpath, vplen)
  vbase = i64.const 16512
{seq_stores}  vzero32 = i32.const 0
  vz64 = i64.const 0
  v17 = i64.const 17
  verr = call.cap 4294967295 14 (i64, i64, i64, i64, i64) -> (i64) vzero32 (vm, vz64, vz64, vz64, v17)
  call.import 3 (verr)
  return verr
}}
block 2 (pr2: i32, pw2: i32, prfd: i64, pwfd: i64, ppid1: i64) {{
  ; Fork child 2 (`head -n 3` reading from pipe 2 read end).
  vz = i64.const 0
  vpid2 = call.import 0 (vz)
  vis2 = i64.eq vpid2 vz
  br_if vis2 3(pr2, pw2, prfd, pwfd) 4(pr2, pw2, prfd, pwfd, ppid1, vpid2)
}}
block 3 (cr2: i32, cw2: i32, crfd: i64, cwfd: i64) {{
  vzero = i64.const 0
  vd0 = call.import 5 (crfd, vzero)
  vcw = call.import 6 (cwfd)
  vcwh = call.cap 0 2 () -> (i64) cw2 ()
  vcr = call.import 6 (crfd)
  vpath = i64.const 49168
  vplen = i64.const 9
  vm = call.import 1 (vpath, vplen)
  vbase = i64.const 16512
{head_stores}  vzero32 = i32.const 0
  vz64 = i64.const 0
  v17 = i64.const 17
  verr = call.cap 4294967295 14 (i64, i64, i64, i64, i64) -> (i64) vzero32 (vm, vz64, vz64, vz64, v17)
  call.import 3 (verr)
  return verr
}}
block 4 (pr2: i32, pw2: i32, prfd: i64, pwfd: i64, ppid1: i64, ppid2: i64) {{
  ; Parent closes both pipe 2 ends and reaps both children.
  vcr = call.import 6 (prfd)
  vcrh = call.cap 0 2 () -> (i64) pr2 ()
  vcw = call.import 6 (pwfd)
  vcwh = call.cap 0 2 () -> (i64) pw2 ()
  vst = i64.const 32800
  vzero = i64.const 0
  vw1 = call.import 2 (ppid1, vst, vzero)
  vw2 = call.import 2 (ppid2, vst, vzero)
  vcode = i32.load vst
  vcode64 = i64.extend_i32_s vcode
  return vcode64
}}
}}
export 0 func "_start" 0
"#
    );
    let parent = temen_text::parse_module(&parent_src).expect("parse parent");
    let out = bash_exec_with(
        &parent,
        &[b"parent"],
        b"",
        &[("/bin/seq", &seq), ("/bin/head", &head)],
    );
    assert_eq!(
        String::from_utf8_lossy(&out.stdout),
        "1\n2\n3\n",
        "status={} value={} exit_code={} stderr={:?}",
        out.status,
        out.value,
        out.exit_code,
        String::from_utf8_lossy(&out.stderr)
    );
}




