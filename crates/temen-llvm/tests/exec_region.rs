//! `#2962` (Universal B, slice 1) — **interposition invisibility end to end for `exec`.**
//!
//! One clang-built C client binary imports the grouped `"exec"` interface (`EXEC_IFACE_DESC`:
//! `run`, `read_out`, `read_err`, `status`, `close` bound by op name) and maps the companion
//! `"exec.msg"` `SharedRegion`. It runs `echo hi`, `cat` with stdin `"yo"`, a disallowed command
//! (`-EPERM`), and an oversized payload (`-E2BIG`), verifying every byte, EOF, status, and errno.
//!
//! That **exact same compiled `Module`** runs unchanged under:
//! 1. **Real `host_exec(&["echo", "cat"])`** re-granted by a passthrough parent to the child,
//! 2. **A clang-built guest servicer** that mints its own `"exec.msg"` `SharedRegion`, serves
//!    `"exec"` via `TEMEN_SERVE_GRANT(exec)` (copying the input range out of shared memory once
//!    before parsing, per `#2962`'s copy-once rule), and answers every call in its `__vm_svc_wait`
//!    loop, and
//! 3. **Direct root execution** against `host_exec` and `scripted_exec` via `Imports::provide`.
//!
//! Every case runs across `Backend::Bytecode`, `Backend::Jit`, and `Parallel`, plus a negative
//! mutation check dropping `"cat"` from the `host_exec` allowlist to verify the client genuinely
//! exercises and checks every command.

#![cfg(target_os = "linux")]

use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;

use temen_run::exec::{host_exec, scripted_exec, ScriptedEntry, EXEC_IFACE_DESC};
use temen_run::{Backend, HostCap, Imports, Outcome, RunConfig, Value};

const SUCCESS_CODE: i32 = 0x1337;

const C_PRELUDE: &str = r#"
#define TEMEN_INTERFACE(name, ops) const char __temen_iface__##name[] = ops
#define TEMEN_OP(iface, op) __temen_op__##iface##__##op
#define TEMEN_SERVE_GRANT(name) __vm_serve_grant(__temen_iface__##name)
long __vm_svc_wait(void);
int __vm_serve_grant(const char *descriptor);
int __vm_cap_resolve(const char *name, long len);
long __vm_instantiate_rec(int inst, long rec);
long __vm_join(int inst, long child, long *status);
long __vm_region_create(long len);
long __vm_region_map(int r, long win_off, long region_off, long len, int prot);
long __vm_region_map_any(int r, long region_off, long len, int prot, int repeat);
long __vm_region_len(int r);
long __vm_region_page_size(int r);
"#;

/// The ONE client binary: speaks the Universal B grouped `exec` interface + `"exec.msg"`.
/// Discovers `"exec.msg"` size dynamically via `__vm_region_len` + `__vm_region_map_any` (`#3570`)
/// and never knows whether `"exec"` is backed by `host_exec`, `scripted_exec`, or a guest servicer.
fn c_client() -> String {
    format!(
        r#"{C_PRELUDE}
TEMEN_INTERFACE(exec, "{EXEC_IFACE_DESC}");
long TEMEN_OP(exec, run)(long off, long argv_len, long stdin_len);
long TEMEN_OP(exec, read_out)(long job, long off, long cap);
long TEMEN_OP(exec, read_err)(long job, long off, long cap);
long TEMEN_OP(exec, status)(long job);
long TEMEN_OP(exec, close)(long job);

static char *map_msg_region(long *out_len) {{
  int h = __vm_cap_resolve("exec.msg", 8);
  if (h < 0) return (char *)0;
  long len = __vm_region_len(h);
  if (len <= 0) return (char *)0;
  long base = __vm_region_map_any(h, 0, len, 3, 1);
  if (base < 0) return (char *)0;
  *out_len = len;
  return (char *)base;
}}

int main(void) {{
  long msg_len = 0;
  char *msg = map_msg_region(&msg_len);
  if (!msg) return -1;

  /* 1. echo hi -> "hi\n", exit 0 */
  const char echo_argv[7] = {{ 'e','c','h','o',0,'h','i' }};
  for (int i = 0; i < 7; i++) msg[i] = echo_argv[i];
  long j1 = TEMEN_OP(exec, run)(0, 7, 0);
  if (j1 < 0) return -10;
  long n1 = TEMEN_OP(exec, read_out)(j1, 64, 32);
  if (n1 != 3) return -11;
  if (msg[64] != 'h' || msg[65] != 'i' || msg[66] != '\n') return -12;
  if (TEMEN_OP(exec, read_out)(j1, 64, 32) != 0) return -13;
  if (TEMEN_OP(exec, status)(j1) != 0) return -14;
  if (TEMEN_OP(exec, close)(j1) != 0) return -15;

  /* 2. cat <<< "yo" -> "yo", exit 0 (argv at [16, 19), stdin at [19, 21)) */
  msg[16] = 'c'; msg[17] = 'a'; msg[18] = 't';
  msg[19] = 'y'; msg[20] = 'o';
  long j2 = TEMEN_OP(exec, run)(16, 3, 2);
  if (j2 < 0) return -20;
  long n2 = TEMEN_OP(exec, read_out)(j2, 128, 32);
  if (n2 != 2) return -21;
  if (msg[128] != 'y' || msg[129] != 'o') return -22;
  if (TEMEN_OP(exec, read_out)(j2, 128, 32) != 0) return -23;
  if (TEMEN_OP(exec, status)(j2) != 0) return -24;
  if (TEMEN_OP(exec, close)(j2) != 0) return -25;

  /* 3. Disallowed command -> -EPERM (-1), never a trap */
  msg[0] = 'n'; msg[1] = 'o'; msg[2] = 'p'; msg[3] = 'e';
  long j3 = TEMEN_OP(exec, run)(0, 4, 0);
  if (j3 != -1) return -30;

  /* 4. Oversized payload (> region len) -> -E2BIG (-7) */
  long j4 = TEMEN_OP(exec, run)(0, 4, msg_len);
  if (j4 != -7) return -40;

  return {SUCCESS_CODE};
}}
"#
    )
}

/// Passthrough parent: resolves `"exec"` and `"exec.msg"` granted by the host (`host_exec`),
/// re-grants both to the child `c_client`, and returns the child's exit code.
fn c_passthrough_parent() -> String {
    format!(
        r#"{C_PRELUDE}
static unsigned rec[16] __attribute__((aligned(8)));
static unsigned grants[8];

int main(void) {{
  int inst = __vm_cap_resolve("vm", 2);
  int budget = __vm_cap_resolve("budget", 6);
  int child = __vm_cap_resolve("child", 5);
  int ex = __vm_cap_resolve("exec", 4);
  int msg = __vm_cap_resolve("exec.msg", 8);
  if (inst < 0 || budget < 0 || child < 0 || ex < 0 || msg < 0) return -1;

  grants[0] = (unsigned)(long)"exec";
  grants[1] = 4;
  grants[2] = (unsigned)ex;
  grants[3] = 0;

  grants[4] = (unsigned)(long)"exec.msg";
  grants[5] = 8;
  grants[6] = (unsigned)msg;
  grants[7] = 0;

  unsigned words[16] = {{
    0, ~0u, (unsigned)child, (unsigned)budget, (unsigned)(long)grants, 0, 2, 0,
    0, 0, 0, 0, ~0u, 0, 0, 0
  }};
  for (int i = 0; i < 16; i++) rec[i] = words[i];
  long h = __vm_instantiate_rec(inst, (long)rec);
  if (h < 0) return (int)h;
  long st = 0;
  long r = __vm_join(inst, h, &st);
  if (st != 0) return (int)(-1000 - st);
  return (int)r;
}}
"#
    )
}

/// Guest servicer parent: mints its own 64 KiB `"exec.msg"` `SharedRegion`, serves `"exec"` with
/// its own C handlers (`TEMEN_SERVE_GRANT(exec)`), and follows `#2962`'s copy-once rule before
/// parsing argv/stdin. Runs the exact same `c_client` binary as `c_passthrough_parent`.
fn c_guest_servicer_parent() -> String {
    format!(
        r#"{C_PRELUDE}
TEMEN_INTERFACE(exec, "{EXEC_IFACE_DESC}");

static char region_buf[1 << 17];
static volatile char *msg_base;

struct job {{
  int live;
  char out[256];
  long out_len;
  long out_pos;
  long exit_code;
}};

static struct job jobs[4];
static char local_copy[512];

static int eq_bytes(const char *a, long alen, const char *b, long blen) {{
  if (alen != blen) return 0;
  for (long i = 0; i < alen; i++) {{
    if (a[i] != b[i]) return 0;
  }}
  return 1;
}}

long TEMEN_OP(exec, run)(long off, long argv_len, long stdin_len) {{
  if (off < 0 || argv_len <= 0 || stdin_len < 0) return -22; /* -EINVAL */
  long total = argv_len + stdin_len;
  if (total < 0 || total > 65536) return -7;                 /* -E2BIG */
  if (off + total > 65536) return -14;                       /* -EFAULT */
  if (total > (long)sizeof(local_copy)) return -12;          /* -ENOMEM */

  /* Copy-once rule (#2962): snapshot [off, off + total) into private memory before parsing. */
  for (long i = 0; i < total; i++) {{
    local_copy[i] = msg_base[off + i];
  }}

  /* Split first token (argv[0]) and optional second token (argv[1]). */
  long a0_end = 0;
  while (a0_end < argv_len && local_copy[a0_end] != 0) a0_end++;
  if (a0_end == 0) return -22;

  int slot = -1;
  for (int i = 0; i < 4; i++) {{
    if (!jobs[i].live) {{ slot = i; break; }}
  }}
  if (slot < 0) return -12;

  if (eq_bytes(local_copy, a0_end, "echo", 4)) {{
    long pos = 0;
    long a1 = a0_end + 1;
    while (a1 < argv_len && local_copy[a1] == 0) a1++;
    long a1_end = a1;
    while (a1_end < argv_len && local_copy[a1_end] != 0) a1_end++;
    for (long i = a1; i < a1_end && pos < 255; i++) {{
      jobs[slot].out[pos++] = local_copy[i];
    }}
    jobs[slot].out[pos++] = '\n';
    jobs[slot].out_len = pos;
    jobs[slot].out_pos = 0;
    jobs[slot].exit_code = 0;
    jobs[slot].live = 1;
    return slot;
  }}

  if (eq_bytes(local_copy, a0_end, "cat", 3)) {{
    long pos = 0;
    for (long i = 0; i < stdin_len && pos < 256; i++) {{
      jobs[slot].out[pos++] = local_copy[argv_len + i];
    }}
    jobs[slot].out_len = pos;
    jobs[slot].out_pos = 0;
    jobs[slot].exit_code = 0;
    jobs[slot].live = 1;
    return slot;
  }}

  return -1; /* -EPERM */
}}

long TEMEN_OP(exec, read_out)(long j, long off, long cap) {{
  if (j < 0 || j >= 4 || !jobs[j].live) return -9; /* -EBADF */
  if (off < 0 || cap < 0) return -22;
  if (off > 65536) return -14;
  long rem = jobs[j].out_len - jobs[j].out_pos;
  long n = rem < cap ? rem : cap;
  if (n == 0) return 0;
  if (off + n > 65536) return -14;
  for (long i = 0; i < n; i++) {{
    msg_base[off + i] = jobs[j].out[jobs[j].out_pos + i];
  }}
  jobs[j].out_pos += n;
  return n;
}}

long TEMEN_OP(exec, read_err)(long j, long off, long cap) {{
  if (j < 0 || j >= 4 || !jobs[j].live) return -9;
  if (off < 0 || cap < 0) return -22;
  return 0;
}}

long TEMEN_OP(exec, status)(long j) {{
  if (j < 0 || j >= 4 || !jobs[j].live) return -9;
  return jobs[j].exit_code;
}}

long TEMEN_OP(exec, close)(long j) {{
  if (j < 0 || j >= 4 || !jobs[j].live) return -9;
  jobs[j].live = 0;
  return 0;
}}

static unsigned rec[16] __attribute__((aligned(8)));
static unsigned grants[8];

int main(void) {{
  int inst = __vm_cap_resolve("vm", 2);
  int budget = __vm_cap_resolve("budget", 6);
  int child = __vm_cap_resolve("child", 5);
  int msg = (int)__vm_region_create(65536);
  if (inst < 0 || budget < 0 || child < 0 || msg < 0) return -1;

  long base = ((long)region_buf + 65535L) & ~65535L;
  if (__vm_region_map(msg, base, 0, 65536, 3) < 0) return -2;
  msg_base = (volatile char *)base;

  grants[0] = (unsigned)(long)"exec";
  grants[1] = 4;
  grants[2] = (unsigned)TEMEN_SERVE_GRANT(exec);
  grants[3] = 0;

  grants[4] = (unsigned)(long)"exec.msg";
  grants[5] = 8;
  grants[6] = (unsigned)msg;
  grants[7] = 0;

  unsigned words[16] = {{
    0, ~0u, (unsigned)child, (unsigned)budget, (unsigned)(long)grants, 0, 2, 0,
    0, 0, 0, 0, ~0u, 0, 0, 0
  }};
  for (int i = 0; i < 16; i++) rec[i] = words[i];
  long h = __vm_instantiate_rec(inst, (long)rec);
  if (h < 0) return (int)h;

  while (__vm_svc_wait() > 0) {{}}

  long st = 0;
  long r = __vm_join(inst, h, &st);
  if (st != 0) return (int)(-1000 - st);
  return (int)r;
}}
"#
    )
}

fn work_dir(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("exec_region_{tag}_{}", std::process::id()));
    std::fs::create_dir_all(&d).expect("work dir");
    d
}

fn clang_ll(dir: &Path, name: &str, src: &str) -> Option<PathBuf> {
    let c = dir.join(format!("{name}.c"));
    let ll = dir.join(format!("{name}.ll"));
    std::fs::write(&c, src).expect("write C source");
    let ok = Command::new("clang")
        .args(["-O2", "-emit-llvm", "-S"])
        .arg(&c)
        .arg("-o")
        .arg(&ll)
        .status()
        .is_ok_and(|s| s.success());
    ok.then_some(ll)
}

fn translate(ll: &Path, child_entry: bool) -> temen_ir::Module {
    let opts = temen_llvm::TranslateOptions {
        child_entry,
        ..Default::default()
    };
    let t = temen_llvm::translate_ll_path_with_options(ll, opts).expect("translate");
    temen_verify::verify_module(&t.module).expect("verify");
    t.module
}

const DRIVERS: [Option<Backend>; 3] = [Some(Backend::Bytecode), Some(Backend::Jit), None];

fn run_parent(
    parent: &temen_ir::Module,
    child: &Arc<temen_ir::Module>,
    extra: &[(&str, HostCap)],
    backend: Option<Backend>,
) -> Result<i32, String> {
    let inst = temen_run::instantiate(parent.clone()).map_err(|e| e.to_string())?;
    let mut caps: Vec<(&str, HostCap)> = vec![
        ("vm", HostCap::instantiator()),
        ("budget", HostCap::detached_budget(64 << 20)),
        ("child", HostCap::module(Arc::clone(child))),
    ];
    caps.extend(extra.iter().cloned());
    let cfg = RunConfig::default();
    let r = match backend {
        Some(b) => inst.run_with_caps(b, &cfg, &caps),
        None => inst.run_with_caps_parallel(&cfg, &caps),
    }
    .map_err(|e| e.to_string())?;
    match r.outcome {
        Outcome::Returned(v) => match v[..] {
            [Value::I32(x)] => Ok(x),
            _ => Err(format!("result {v:?}")),
        },
        o => Err(format!("outcome {o:?}, notes {:?}", r.notes)),
    }
}

/// One clang-compiled client runs unchanged against BOTH real `host_exec` (re-granted to child)
/// and a clang-compiled guest servicer across Bytecode, Cranelift JIT, and Parallel, plus direct
/// root execution and a negative allowlist-mutation check.
#[test]
fn one_clang_client_runs_unchanged_against_host_exec_and_guest_servicer() {
    let dir = work_dir("interpose");
    let Some(client_ll) = clang_ll(&dir, "client", &c_client()) else {
        return; // clang unavailable
    };
    let pass_ll = clang_ll(&dir, "pass", &c_passthrough_parent()).expect("clang pass");
    let serve_ll = clang_ll(&dir, "serve", &c_guest_servicer_parent()).expect("clang serve");

    let client_child = Arc::new(translate(&client_ll, true));
    let pass_parent = translate(&pass_ll, false);
    let serve_parent = translate(&serve_ll, false);

    assert!(
        client_child
            .imports
            .iter()
            .any(|i| i.name == "exec" && matches!(i.shape, temen_ir::ImportShape::Interface(_))),
        "client imports `exec` as a single grouped interface slot"
    );
    assert_eq!(serve_parent.impl_exports.len(), 1);
    assert_eq!(serve_parent.impl_exports[0].name, "exec");

    // 1. Real `host_exec(&["echo", "cat"])` re-granted through passthrough parent -> child.
    for drv in DRIVERS {
        let got = run_parent(
            &pass_parent,
            &client_child,
            &[("exec", host_exec(&["echo", "cat"]))],
            drv,
        );
        assert_eq!(
            got,
            Ok(SUCCESS_CODE),
            "host_exec re-granted to child on {drv:?}"
        );
    }

    // 2. Guest servicer serving the exact same `client_child` binary unchanged.
    for drv in DRIVERS {
        let got = run_parent(&serve_parent, &client_child, &[], drv);
        assert_eq!(got, Ok(SUCCESS_CODE), "guest servicer on {drv:?}");
    }

    // 3. Negative mutation check: drop "cat" from the allowlist; client must detect -EPERM (-20).
    let denied = run_parent(
        &pass_parent,
        &client_child,
        &[("exec", host_exec(&["echo"]))],
        Some(Backend::Bytecode),
    );
    assert_eq!(
        denied,
        Ok(-20),
        "dropping `cat` from host_exec allowlist must make the client observe -EPERM at step 2"
    );

    // 4. Direct root execution via `Imports::provide("exec", ...)` against host_exec & scripted_exec.
    let client_root = translate(&client_ll, false);
    let table = vec![
        ScriptedEntry {
            argv_prefix: vec!["echo".into(), "hi".into()],
            stdout: b"hi\n".to_vec(),
            stderr: Vec::new(),
            exit: 0,
        },
        ScriptedEntry {
            argv_prefix: vec!["cat".into()],
            stdout: b"yo".to_vec(),
            stderr: Vec::new(),
            exit: 0,
        },
    ];
    for (label, cap) in [
        ("host_exec", host_exec(&["echo", "cat"])),
        ("scripted_exec", scripted_exec(table)),
    ] {
        let inst = temen_run::instantiate_with_imports(
            client_root.clone(),
            Imports::new().provide("exec", cap),
        )
        .expect("instantiate root client");
        for backend in [Backend::Bytecode, Backend::Jit] {
            let r = inst
                .run(backend, &RunConfig::default())
                .unwrap_or_else(|e| panic!("{label} root on {backend:?}: {e}"));
            assert_eq!(
                r.outcome,
                Outcome::Returned(vec![Value::I32(SUCCESS_CODE)]),
                "{label} direct root on {backend:?}"
            );
        }
    }
}

/// `#3570`: wirer overrides `<slot>.msg` size via `HostCap::with_msg_size(128 * 1024)`; client
/// discovers the length dynamically via `__vm_region_len` + `__vm_region_map_any` and round-trips
/// an 80 KiB payload (> 64 KiB default) through `cat`.
#[test]
fn wirer_configurable_msg_size_accepts_large_payload() {
    let dir = work_dir("msg_size");
    let src = format!(
        r#"{C_PRELUDE}
TEMEN_INTERFACE(exec, "{EXEC_IFACE_DESC}");
long TEMEN_OP(exec, run)(long off, long argv_len, long stdin_len);
long TEMEN_OP(exec, read_out)(long job, long off, long cap);
long TEMEN_OP(exec, read_err)(long job, long off, long cap);
long TEMEN_OP(exec, status)(long job);
long TEMEN_OP(exec, close)(long job);

int main(void) {{
  int h = __vm_cap_resolve("exec.msg", 8);
  if (h < 0) return -1;
  long len = __vm_region_len(h);
  if (len != 131072) return -2;
  long base = __vm_region_map_any(h, 0, len, 3, 1);
  if (base < 0) return -3;
  char *msg = (char *)base;

  /* Stage "cat" (3 bytes) + 80 KiB deterministic pattern at [0, 3 + 81920). */
  const long payload = 81920;
  msg[0] = 'c'; msg[1] = 'a'; msg[2] = 't';
  for (long i = 0; i < payload; i++) {{
    msg[3 + i] = (char)((i * 31 + 7) & 0x7f);
  }}
  long job = TEMEN_OP(exec, run)(0, 3, payload);
  if (job < 0) return (int)job;

  long got = 0;
  while (got < payload) {{
    long n = TEMEN_OP(exec, read_out)(job, 0, 16384);
    if (n <= 0) return -10;
    for (long i = 0; i < n; i++) {{
      char want = (char)(((got + i) * 31 + 7) & 0x7f);
      if (msg[i] != want) return -11;
    }}
    got += n;
  }}
  if (TEMEN_OP(exec, read_out)(job, 0, 16384) != 0) return -12;
  if (TEMEN_OP(exec, status)(job) != 0) return -13;
  if (TEMEN_OP(exec, close)(job) != 0) return -14;
  return {SUCCESS_CODE};
}}
"#
    );
    let Some(ll) = clang_ll(&dir, "large_msg", &src) else {
        return;
    };
    let m = translate(&ll, false);
    let inst = temen_run::instantiate_with_imports(
        m,
        Imports::new().provide("exec", host_exec(&["cat"]).with_msg_size(128 * 1024)),
    )
    .expect("instantiate");
    for backend in [Backend::Bytecode, Backend::Jit] {
        let r = inst
            .run(backend, &RunConfig::default())
            .unwrap_or_else(|e| panic!("{backend:?}: {e}"));
        assert_eq!(
            r.outcome,
            Outcome::Returned(vec![Value::I32(SUCCESS_CODE)]),
            "{backend:?}: 128 KiB msg region must accept 80 KiB payload"
        );
    }
}

/// `#3570`: when a parent spawns two §14 children granting ONLY `("exec", h_exec)` without
/// `"exec.msg"`, each child automatically receives its own isolated `"exec.msg"` `SharedRegion`
/// and host handler — mutations written to child 1's `"exec.msg"` are invisible to child 2 and
/// both children run `cat` concurrently without clobbering each other.
#[test]
fn isolated_multi_child_regrant_derives_distinct_msg_regions() {
    let dir = work_dir("multi_child");
    let child_src = format!(
        r#"{C_PRELUDE}
TEMEN_INTERFACE(exec, "{EXEC_IFACE_DESC}");
long TEMEN_OP(exec, run)(long off, long argv_len, long stdin_len);
long TEMEN_OP(exec, read_out)(long job, long off, long cap);
long TEMEN_OP(exec, read_err)(long job, long off, long cap);
long TEMEN_OP(exec, status)(long job);
long TEMEN_OP(exec, close)(long job);

int main(void) {{
  int h = __vm_cap_resolve("exec.msg", 8);
  if (h < 0) return -1;
  long len = __vm_region_len(h);
  if (len <= 0) return -2;
  long base = __vm_region_map_any(h, 0, len, 3, 1);
  if (base < 0) return -3;
  char *msg = (char *)base;

  /* Fresh isolated region must start zeroed (never carrying another child's or parent's sentinel). */
  if (msg[4096] != 0) return -4;
  msg[4096] = 'X';

  msg[0] = 'c'; msg[1] = 'a'; msg[2] = 't';
  msg[3] = 'o'; msg[4] = 'k';
  long j = TEMEN_OP(exec, run)(0, 3, 2);
  if (j < 0) return -10;
  long n = TEMEN_OP(exec, read_out)(j, 64, 16);
  if (n != 2 || msg[64] != 'o' || msg[65] != 'k') return -11;
  if (TEMEN_OP(exec, status)(j) != 0) return -12;
  if (TEMEN_OP(exec, close)(j) != 0) return -13;
  return {SUCCESS_CODE};
}}
"#
    );
    let parent_src = format!(
        r#"{C_PRELUDE}
static unsigned rec1[16] __attribute__((aligned(8)));
static unsigned rec2[16] __attribute__((aligned(8)));
static unsigned grants[4];

int main(void) {{
  int inst = __vm_cap_resolve("vm", 2);
  int budget = __vm_cap_resolve("budget", 6);
  int child = __vm_cap_resolve("child", 5);
  int ex = __vm_cap_resolve("exec", 4);
  int pmsg = __vm_cap_resolve("exec.msg", 8);
  if (inst < 0 || budget < 0 || child < 0 || ex < 0 || pmsg < 0) return -1;

  /* Dirty parent's own exec.msg[4096] so any accidental aliasing is immediately caught. */
  long plen = __vm_region_len(pmsg);
  long pbase = __vm_region_map_any(pmsg, 0, plen, 3, 1);
  if (pbase < 0) return -2;
  ((char *)pbase)[4096] = 'P';

  /* Grant ONLY ("exec", ex) — omit "exec.msg" so each child gets a fresh isolated region. */
  grants[0] = (unsigned)(long)"exec";
  grants[1] = 4;
  grants[2] = (unsigned)ex;
  grants[3] = 0;

  unsigned words[16] = {{
    0, ~0u, (unsigned)child, (unsigned)budget, (unsigned)(long)grants, 0, 1, 0,
    0, 0, 0, 0, ~0u, 0, 0, 0
  }};
  for (int i = 0; i < 16; i++) {{ rec1[i] = words[i]; rec2[i] = words[i]; }}

  long h1 = __vm_instantiate_rec(inst, (long)rec1);
  long h2 = __vm_instantiate_rec(inst, (long)rec2);
  if (h1 < 0 || h2 < 0) return -3;

  long st1 = 0, st2 = 0;
  long r1 = __vm_join(inst, h1, &st1);
  long r2 = __vm_join(inst, h2, &st2);
  if (st1 != 0 || st2 != 0) return -4;
  if (r1 != {SUCCESS_CODE} || r2 != {SUCCESS_CODE}) return -5;
  if (((char *)pbase)[4096] != 'P') return -6;
  return {SUCCESS_CODE};
}}
"#
    );
    let Some(child_ll) = clang_ll(&dir, "iso_child", &child_src) else {
        return;
    };
    let parent_ll = clang_ll(&dir, "iso_parent", &parent_src).expect("clang parent");
    let child_mod = Arc::new(translate(&child_ll, true));
    let parent_mod = translate(&parent_ll, false);
    for drv in DRIVERS {
        let got = run_parent(
            &parent_mod,
            &child_mod,
            &[("exec", host_exec(&["cat"]))],
            drv,
        );
        assert_eq!(
            got,
            Ok(SUCCESS_CODE),
            "isolated multi-child exec re-grant on {drv:?}"
        );
    }
}

/// `#2970`: `fork()` isolates `<slot>.msg` on the twin: a pointer mapped to `"exec.msg"` BEFORE
/// `fork()` stays valid in the twin, carries pre-fork staged bytes, is re-aliased to a distinct
/// `SharedRegion` so twin mutations never alias the parent, and both parent and twin invoke
/// `exec.run` through their own isolated host handlers across Bytecode and Cranelift JIT.
#[test]
fn fork_twin_gets_isolated_msg_region_and_remapped_va() {
    let dir = work_dir("fork_iso");
    let src = format!(
        r#"{C_PRELUDE}
TEMEN_INTERFACE(exec, "{EXEC_IFACE_DESC}");
long TEMEN_OP(exec, run)(long off, long argv_len, long stdin_len);
long TEMEN_OP(exec, read_out)(long job, long off, long cap);
long TEMEN_OP(exec, read_err)(long job, long off, long cap);
long TEMEN_OP(exec, status)(long job);
long TEMEN_OP(exec, close)(long job);

extern long __vm_host_call(int h, int op, long a, long b, long c, long d);
long __vm_pipe(int *fds);
long __vm_read(int h, void *buf, long len);
long __vm_write(int h, const void *buf, long len);
int __vm_close(int h);

int main(void) {{
  int px = __vm_cap_resolve("posix", 5);
  int mh = __vm_cap_resolve("exec.msg", 8);
  if (px < 0 || mh < 0) return -1;
  long len = __vm_region_len(mh);
  if (len <= 0) return -2;
  long base = __vm_region_map_any(mh, 0, len, 3, 1);
  if (base < 0) return -3;
  volatile char *msg = (volatile char *)base;

  /* Stage sentinel bytes BEFORE fork() to verify copy-on-fork preservation. */
  msg[1024] = 'P'; msg[1025] = 'R'; msg[1026] = 'E';

  int p[2];
  if (__vm_pipe(p) != 0) return -4;

  long pid = __vm_host_call(px, 51, 0, 0, 0, 0); /* fork */
  if (pid < 0) return -5;

  if (pid == 0) {{
    /* Twin: pre-fork sentinel survived, mutate it and run `cat` with "TWIN". */
    char ok = 'O';
    if (msg[1024] != 'P' || msg[1025] != 'R' || msg[1026] != 'E') ok = '1';
    msg[1024] = 'T'; msg[1025] = 'W'; msg[1026] = 'N';
    msg[0] = 'c'; msg[1] = 'a'; msg[2] = 't';
    msg[3] = 'T'; msg[4] = 'W'; msg[5] = 'I'; msg[6] = 'N';
    long j = TEMEN_OP(exec, run)(0, 3, 4);
    if (j < 0) ok = '2';
    else {{
      long n = TEMEN_OP(exec, read_out)(j, 64, 16);
      if (n != 4 || msg[64] != 'T' || msg[65] != 'W' || msg[66] != 'I' || msg[67] != 'N') ok = '3';
      if (TEMEN_OP(exec, close)(j) != 0) ok = '4';
    }}
    __vm_write(p[1], &ok, 1);
    __vm_close(p[1]);
    __vm_host_call(px, 4, 0, 0, 0, 0); /* exit(0) */
  }}

  /* Parent: wait for twin's byte on pipe, then verify parent's msg was NOT clobbered. */
  __vm_close(p[1]);
  char got = 0;
  if (__vm_read(p[0], &got, 1) != 1 || got != 'O') return -20 - (int)got;
  __vm_close(p[0]);

  if (msg[1024] != 'P' || msg[1025] != 'R' || msg[1026] != 'E') return -30;

  msg[0] = 'c'; msg[1] = 'a'; msg[2] = 't';
  msg[3] = 'P'; msg[4] = 'A'; msg[5] = 'R';
  long j = TEMEN_OP(exec, run)(0, 3, 3);
  if (j < 0) return -31;
  long n = TEMEN_OP(exec, read_out)(j, 64, 16);
  if (n != 3 || msg[64] != 'P' || msg[65] != 'A' || msg[66] != 'R') return -32;
  if (TEMEN_OP(exec, close)(j) != 0) return -33;
  return {SUCCESS_CODE};
}}
"#
    );
    let Some(ll) = clang_ll(&dir, "fork_iso", &src) else {
        return;
    };
    let m = translate(&ll, false);
    for backend in [Backend::Bytecode, Backend::Jit] {
        let inst = temen_run::instantiate_with_imports(
            m.clone(),
            Imports::new().provide("exec", host_exec(&["cat"])),
        )
        .expect("instantiate");
        let (px_cap, _posix) = temen_run::posix::posix_cap(0, 0, Vec::new());
        let r = inst
            .run_with_caps(backend, &RunConfig::default(), &[("posix", px_cap)])
            .unwrap_or_else(|e| panic!("fork isolation on {backend:?}: {e}"));
        assert_eq!(
            r.outcome,
            Outcome::Returned(vec![Value::I32(SUCCESS_CODE)]),
            "fork twin must isolate <slot>.msg on {backend:?}"
        );
    }
}

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("crates/")
        .parent()
        .expect("repo root")
        .to_path_buf()
}

fn chibicc_bin() -> PathBuf {
    static BUILT: std::sync::OnceLock<PathBuf> = std::sync::OnceLock::new();
    BUILT
        .get_or_init(|| {
            let dir = repo_root().join("frontend/chibicc");
            let status = Command::new("make")
                .arg("-C")
                .arg(&dir)
                .status()
                .expect("build chibicc via make");
            assert!(status.success(), "make -C frontend/chibicc failed");
            dir.join("chibicc")
        })
        .clone()
}

fn chibicc_compile(dir: &Path, name: &str, src: &str, extra_flags: &[&str]) -> temen_ir::Module {
    let c = dir.join(format!("{name}.c"));
    let ir = dir.join(format!("{name}.ir"));
    std::fs::write(&c, src).expect("write C source");
    let inc = repo_root().join("frontend/chibicc/include");
    let out = Command::new(chibicc_bin())
        .arg("-S")
        .args(extra_flags)
        .arg(format!("-I{}", inc.display()))
        .arg("-o")
        .arg(&ir)
        .arg(&c)
        .output()
        .expect("run chibicc");
    assert!(
        out.status.success(),
        "chibicc failed on {name}:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    let text = std::fs::read_to_string(&ir).expect("read chibicc IR");
    let m = temen_text::parse_module(&text).expect("parse chibicc IR");
    if !extra_flags.contains(&"--emit-object") {
        temen_verify::verify_module(&m).expect("verify chibicc module");
    }
    m
}

/// `#2973`: the exact same `c_client()` compiled with **chibicc** emits a single grouped
/// `import N interface "exec" T` + `call.import N.<op>` and passes unchanged against BOTH
/// real `host_exec` (re-granted by passthrough parent) and the clang-compiled guest servicer
/// across Bytecode, Cranelift JIT, and Parallel, plus `--emit-object` + `temen_ir::link` dedup.
#[test]
fn chibicc_client_runs_unchanged_against_host_exec_and_guest_servicer() {
    let dir = work_dir("chibicc_iface");
    let Some(pass_ll) = clang_ll(&dir, "pass", &c_passthrough_parent()) else {
        return;
    };
    let serve_ll = clang_ll(&dir, "serve", &c_guest_servicer_parent()).expect("clang serve");
    let pass_parent = translate(&pass_ll, false);
    let serve_parent = translate(&serve_ll, false);

    // Compile the exact same `c_client()` with chibicc (`--child-entry` and root).
    let client_src = c_client();
    let chibicc_child = Arc::new(chibicc_compile(
        &dir,
        "client_child",
        &client_src,
        &["--emit-ir", "--child-entry"],
    ));
    assert!(
        chibicc_child
            .imports
            .iter()
            .any(|i| i.name == "exec" && matches!(i.shape, temen_ir::ImportShape::Interface(_))),
        "chibicc client must import `exec` as a single grouped interface slot"
    );

    // 1. Real `host_exec(&["echo", "cat"])` re-granted through passthrough parent -> chibicc child.
    for drv in DRIVERS {
        let got = run_parent(
            &pass_parent,
            &chibicc_child,
            &[("exec", host_exec(&["echo", "cat"]))],
            drv,
        );
        assert_eq!(
            got,
            Ok(SUCCESS_CODE),
            "chibicc client vs host_exec on {drv:?}"
        );
    }

    // 2. Guest servicer serving the chibicc child unchanged.
    for drv in DRIVERS {
        let got = run_parent(&serve_parent, &chibicc_child, &[], drv);
        assert_eq!(
            got,
            Ok(SUCCESS_CODE),
            "chibicc client vs guest servicer on {drv:?}"
        );
    }

    // 3. Direct root execution of the chibicc client.
    let chibicc_root = chibicc_compile(&dir, "client_root", &client_src, &["--emit-ir"]);
    let inst = temen_run::instantiate_with_imports(
        chibicc_root,
        Imports::new().provide("exec", host_exec(&["echo", "cat"])),
    )
    .expect("instantiate chibicc root");
    for backend in [Backend::Bytecode, Backend::Jit] {
        let r = inst
            .run(backend, &RunConfig::default())
            .unwrap_or_else(|e| panic!("chibicc root on {backend:?}: {e}"));
        assert_eq!(
            r.outcome,
            Outcome::Returned(vec![Value::I32(SUCCESS_CODE)]),
            "chibicc direct root on {backend:?}"
        );
    }

    // 4. Separate compilation (`--emit-object` + `temen_ir::link`) where two TUs both include
    //    `TEMEN_INTERFACE(exec, ...)` and call ops — linker D59-dedups them into one import slot.
    let helper_src = format!(
        r#"#include <temen.h>
TEMEN_INTERFACE(exec, "{EXEC_IFACE_DESC}");
long TEMEN_OP(exec, run)(long off, long argv_len, long stdin_len);
long TEMEN_OP(exec, read_out)(long job, long off, long cap);
long TEMEN_OP(exec, close)(long job);

int run_echo_hi(char *msg) {{
  msg[0] = 'e'; msg[1] = 'c'; msg[2] = 'h'; msg[3] = 'o';
  msg[4] = 0;   msg[5] = 'h'; msg[6] = 'i';
  long j = TEMEN_OP(exec, run)(0, 7, 0);
  if (j < 0) return -1;
  long n = TEMEN_OP(exec, read_out)(j, 64, 16);
  TEMEN_OP(exec, close)(j);
  return (n == 3 && msg[64] == 'h' && msg[65] == 'i' && msg[66] == '\n') ? 1 : -2;
}}
"#
    );
    let main_src = format!(
        r#"#include <temen.h>
TEMEN_INTERFACE(exec, "{EXEC_IFACE_DESC}");
long TEMEN_OP(exec, run)(long off, long argv_len, long stdin_len);
long TEMEN_OP(exec, status)(long job);
long TEMEN_OP(exec, close)(long job);
extern int run_echo_hi(char *msg);

int main(void) {{
  int h = __vm_cap_resolve("exec.msg", 8);
  if (h < 0) return -10;
  long len = __vm_region_len(h);
  long base = __vm_region_map_any(h, 0, len, 3, 1);
  if (base < 0) return -11;
  char *msg = (char *)base;
  if (run_echo_hi(msg) != 1) return -12;
  msg[0] = 'e'; msg[1] = 'c'; msg[2] = 'h'; msg[3] = 'o';
  long j = TEMEN_OP(exec, run)(0, 4, 0);
  if (j < 0) return -13;
  long st = TEMEN_OP(exec, status)(j);
  TEMEN_OP(exec, close)(j);
  return st == 0 ? {SUCCESS_CODE} : -14;
}}
"#
    );
    let to_unit = |m: temen_ir::Module| -> temen_ir::LinkUnit {
        let bytes = temen_encode::encode_unit(&m);
        let re = temen_encode::decode_unit(&bytes).expect("decode grouped-iface object");
        assert_eq!(
            m, re,
            ".temeno wire must round-trip grouped interface imports"
        );
        let exports = re
            .exports
            .iter()
            .map(|e| (e.name.clone(), e.func))
            .collect();
        let data_exports = re.data_exports.clone();
        temen_ir::LinkUnit {
            module: re,
            exports,
            data_exports,
        }
    };
    let u_main = to_unit(chibicc_compile(
        &dir,
        "obj_main",
        &main_src,
        &["--emit-object"],
    ));
    let u_helper = to_unit(chibicc_compile(
        &dir,
        "obj_helper",
        &helper_src,
        &["--emit-object"],
    ));
    let linked =
        temen_ir::link_with_manifest(&[u_main, u_helper]).expect("link two grouped-iface units");
    temen_verify::verify_module(&linked).expect("verify linked");
    let exec_imports = linked.imports.iter().filter(|i| i.name == "exec").count();
    assert_eq!(
        exec_imports, 1,
        "linker must deduplicate grouped `exec` interface across linked objects"
    );
    let inst = temen_run::instantiate_with_imports(
        linked,
        Imports::new().provide("exec", host_exec(&["echo"])),
    )
    .expect("instantiate linked");
    let r = inst
        .run(Backend::Bytecode, &RunConfig::default())
        .expect("run linked");
    assert_eq!(
        r.outcome,
        Outcome::Returned(vec![Value::I32(SUCCESS_CODE)]),
        "linked two-TU grouped-iface chibicc binary"
    );
}

/// `#3571`: 4 guest threads concurrently share ONE `"exec"` + `"exec.msg"` slot via `temen_msg.h`
/// configured with only 2 slabs (`desired_slots = 2`), forcing lock-free CAS contention plus
/// `__vm_wait32` / `__vm_notify` parking across Bytecode, Cranelift JIT, and Parallel.
#[test]
fn multithreaded_guest_shares_exec_msg_via_temen_msg_h() {
    let dir = work_dir("msg_slab_mt");
    let inc = repo_root().join("frontend/chibicc/include");
    let src = format!(
        r#"#include <temen_msg.h>

#define TEMEN_INTERFACE(name, ops) const char __temen_iface__##name[] = ops
#define TEMEN_OP(iface, op) __temen_op__##iface##__##op
TEMEN_INTERFACE(exec, "{EXEC_IFACE_DESC}");
long TEMEN_OP(exec, run)(long off, long argv_len, long stdin_len);
long TEMEN_OP(exec, read_out)(long job, long off, long cap);
long TEMEN_OP(exec, status)(long job);
long TEMEN_OP(exec, close)(long job);

extern int __vm_thread_spawn(long (*fn)(long), void *stack, long arg);
extern long __vm_thread_join(int th, long *status);

static struct temen_msg_pool pool;
static char stacks[4][16384] __attribute__((aligned(16)));

static long worker(long tid) {{
  if (temen_msg_init(&pool, "exec.msg", 8, 2) < 0) return -1;
  for (int iter = 0; iter < 8; iter++) {{
    struct temen_msg_slot s = temen_msg_alloc(&pool);
    if (s.idx < 0 || s.cap < 128) return -2;
    s.ptr[0] = 'c'; s.ptr[1] = 'a'; s.ptr[2] = 't';
    char tag = (char)('A' + (int)tid * 8 + iter);
    for (int k = 0; k < 64; k++) {{
      s.ptr[3 + k] = (char)(tag ^ (k & 7));
    }}
    long j = TEMEN_OP(exec, run)(s.off, 3, 64);
    if (j < 0) {{ temen_msg_free(&pool, s); return -3; }}
    long n = TEMEN_OP(exec, read_out)(j, s.off, 64);
    long st = TEMEN_OP(exec, status)(j);
    long cl = TEMEN_OP(exec, close)(j);
    int bad = (n != 64 || st != 0 || cl != 0);
    for (int k = 0; !bad && k < 64; k++) {{
      if (s.ptr[k] != (char)(tag ^ (k & 7))) bad = 1;
    }}
    temen_msg_free(&pool, s);
    if (bad) return -4;
  }}
  return 0;
}}

int main(void) {{
  int th[4];
  for (int i = 0; i < 4; i++) {{
    th[i] = __vm_thread_spawn(worker, &stacks[i][0], (long)i);
    if (th[i] < 0) return -10 - i;
  }}
  for (int i = 0; i < 4; i++) {{
    long status = -1;
    long r = __vm_thread_join(th[i], &status);
    if (status != 0 || r != 0) return -20 - i;
  }}
  return {SUCCESS_CODE};
}}
"#
    );
    let c = dir.join("mt_slab.c");
    let ll = dir.join("mt_slab.ll");
    std::fs::write(&c, &src).expect("write mt_slab.c");
    let ok = Command::new("clang")
        .args(["-O2", "-emit-llvm", "-S"])
        .arg(format!("-I{}", inc.display()))
        .arg(&c)
        .arg("-o")
        .arg(&ll)
        .status()
        .is_ok_and(|s| s.success());
    if !ok {
        return; // clang unavailable
    }
    let m = translate(&ll, false);
    for drv in DRIVERS {
        let inst = temen_run::instantiate_with_imports(
            m.clone(),
            Imports::new().provide("exec", host_exec(&["cat"])),
        )
        .expect("instantiate mt_slab");
        let cfg = RunConfig::default();
        let r = match drv {
            Some(b) => inst.run(b, &cfg),
            None => inst.run_with_caps_parallel(&cfg, &[]),
        }
        .unwrap_or_else(|e| panic!("mt_slab on {drv:?}: {e}"));
        assert_eq!(
            r.outcome,
            Outcome::Returned(vec![Value::I32(SUCCESS_CODE)]),
            "4-thread temen_msg.h slab contention on {drv:?}"
        );
    }
}
