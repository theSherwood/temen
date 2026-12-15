//! Stage 1 (STAGE1.md §5) — **`spawn` in the POSIX personality**: a compiled-C shell running on the
//! real `temen-posix` personality dispatches an *unknown* command to a spawned external child instead of
//! printing `<cmd>: not found`. This folds the exec path (`c_shell_exec.rs`) onto the personality:
//! the shell reads its own `argv` through the personality (`argc`/`argv`), writes its own output through
//! the personality (`write`), looks a command up in the personality's **PATH registry** (`exec_lookup`),
//! and re-grants the personality's forwardable stdout (`exec_stdout`) to the child — but the spawn
//! itself is the shell's own `Instantiator.instantiate_rec` (op 17, a detached spawn record) + `join`, driven through
//! capability imports (`Resolved::Cap`, link-time symbol resolution; the guest discovers the
//! `Instantiator`/personality handles itself via `cap.self` reflection).
//!
//! The two stdout models are **unified**: the personality's fd-1 writes and the child's re-granted
//! `Stream` writes both land in the `Host`'s shared sink (`Host::shared_stdout` + `Posix::set_stdout_sink`),
//! so the shell's own output and the command's output interleave in one stream. Differential
//! interp==JIT (the JIT is given the module resolver *and* the named-grant hooks the spawn needs).
//!
//! Three paths exercised: a **builtin** (handled without spawning), an **external command** (spawned,
//! its argv echoed to the shared sink, its `argc` the shell's status), and a **not-found** command
//! (`exec_lookup` returns `-1` → status 127).
//!
//! Gated `#![cfg(unix)]` (needs the chibicc toolchain).
#![cfg(unix)]

use std::process::Command;
use std::sync::Arc;

use temen_ir::{cap_id, handles, Resolved};
use temen_kernel::{CapOutcome, ContextExit, ContextId, DomainId, GuestMem, Limits};
use temen_runtime::{
    compile_bytecode, compile_cranelift, run as run_runtime, CapHandler, GrantKind, InitialGrant,
    RunConfig, RunMode,
};
use temen_text::parse_module as parse_module_raw;
use temen_verify::verify_module;

#[allow(unused_imports)]
use crate::chibicc_mod;
use chibicc_mod::chibicc;

struct ShellStdoutCap {
    posix: temen_posix::Posix,
}

impl CapHandler for ShellStdoutCap {
    fn call(
        &self,
        _domain: DomainId,
        _ctx: ContextId,
        handle: i32,
        type_id: u32,
        op: u32,
        args: &[i64],
        mem: Option<&dyn GuestMem>,
    ) -> CapOutcome {
        if type_id == cap_id::STREAM && handle == 1 && op == 1 {
            let Some(m) = mem else {
                return CapOutcome::Ready(vec![temen_ir::errno::EFAULT]);
            };
            let ptr = args.first().copied().unwrap_or(0) as u64;
            let len = args.get(1).copied().unwrap_or(0).max(0) as usize;
            let mut buf = vec![0u8; len];
            if len > 0 && m.read_bytes(ptr, &mut buf).is_err() {
                return CapOutcome::Ready(vec![temen_ir::errno::EFAULT]);
            }
            self.posix.push_stdout(&buf);
            return CapOutcome::Ready(vec![len as i64]);
        }
        if type_id == cap_id::STREAM && op == 2 {
            return CapOutcome::Ready(vec![0]);
        }
        CapOutcome::Trap(temen_kernel::Trap::CapFault)
    }
}

/// Compile `src` to text IR; `child_entry` selects the §14 spawnable entry ABI.
fn c_to_ir(src: &str, child_entry: bool) -> String {
    use std::sync::atomic::{AtomicUsize, Ordering};
    static N: AtomicUsize = AtomicUsize::new(0);
    let id = N.fetch_add(1, Ordering::Relaxed);
    let base = std::env::temp_dir().join(format!("temen_pxspawn_{}_{id}", std::process::id()));
    let cfile = base.with_extension("c");
    let irfile = base.with_extension("temen");
    std::fs::write(&cfile, src).unwrap();
    let mut args = vec!["-cc1", "--emit-ir"];
    if child_entry {
        args.push("--child-entry");
    }
    let cin = cfile.to_str().unwrap().to_string();
    let cout = irfile.to_str().unwrap().to_string();
    args.extend(["-cc1-input", &cin, "-cc1-output", &cout, &cin]);
    let status = Command::new(chibicc()).args(&args).status().unwrap();
    assert!(status.success(), "chibicc failed on:\n{src}");
    std::fs::read_to_string(&irfile).unwrap()
}

/// The external command: echo every `argv[i]` on its own line (ambient `write(1, …)`), return `argc`.
const CMD: &str = r#"
long write(long fd, void *buf, long n);
static long slen(char *s){ long n=0; while(s[n]) n++; return n; }
int main(int argc, char **argv){
  for (int i = 0; i < argc; i++){ write(1, argv[i], slen(argv[i])); write(1, "\n", 1); }
  return argc;
}
"#;

/// The shell, running on the `temen-posix` personality. It reads its own `argv` via the personality
/// (`__px_argc`/`__px_argv`), writes its own output via the personality (`__px_write`), and — for a
/// command that is not the `hi` builtin — looks it up (`__px_exec_lookup`) and either reports
/// `not found` or spawns it. The spawn re-grants the personality's forwardable stdout
/// (`__px_exec_stdout`) under the name `"stdout"` and drives `Instantiator` op 17 (`__spawn_rec`, a v1
/// detached record: the command's own window, paid from the `Budget`) + `join`. Its argv travels as the
/// spawn's args payload.
const SHELL: &str = r#"
#include <temen.h>
long __px_write(int h, long fd, void *buf, long n);
long __px_exec_lookup(int h, void *name, long len);
long __px_exec_stdout(int h);
int  __px_argc(int h);
long __px_argv(int h, long i, void *buf, long cap);
long __px_exec_win(int h, long module);
long __spawn_rec(int inst, long rec);
static long slen(char *s){ long n=0; while(s[n]) n++; return n; }
/* Discover the handle of interface `want` from the domain's own capability table
   (cap.self reflection — the discovery tier IMPORTS.md keeps). */
static int __capof(int want) {
  int n = __vm_cap_count();
  int i = 0;
  while (i < n) {
    int t = 0;
    int h = __vm_cap_at(i, &t);
    if (want == 0x10000000 ? t >= 0x10000000 : t == want) return h;
    i = i + 1;
  }
  return -1;
}
static int __h_px = -1;
static int __px(void) { if (__h_px < 0) __h_px = __capof(0x10000000); return __h_px; }
static int __h_inst = -1;
static int __inst(void) { if (__h_inst < 0) __h_inst = __capof(6); return __h_inst; } /* Instantiator = 6 */
static int __h_budget = -1;
static int __budget(void) { if (__h_budget < 0) __h_budget = __capof(10); return __h_budget; } /* Budget = 10 */
static int  seq(char *a, char *b){ long i=0; for(;;){ if(a[i]!=b[i]) return 0; if(!a[i]) return 1; i++; } }
static int rec[4];
static char nm[8];
static struct vm_spawn_rec spawn; /* the op-17 record */
static char args[4096];
int main(void){
  int n = __px_argc(__px());
  if (n < 2){ __px_write(__px(), 1, "usage\n", 6); return 2; }
  char cmd[256];
  __px_argv(__px(), 1, cmd, 256);            /* argv[1] = command name */
  if (seq(cmd, "hi")){ __px_write(__px(), 1, "hi from shell\n", 14); return 0; }  /* a builtin */
  long mod = __px_exec_lookup(__px(), cmd, slen(cmd));
  if (mod < 0){
    __px_write(__px(), 1, cmd, slen(cmd));
    __px_write(__px(), 1, ": not found\n", 12);
    return 127;
  }
  long out = __px_exec_stdout(__px());
  /* grant record: {name_off, name_len, out, flags} */
  rec[0] = (int)(long)nm;
  rec[1] = 6;
  rec[2] = (int)out;
  rec[3] = 0;
  nm[0]='s'; nm[1]='t'; nm[2]='d'; nm[3]='o'; nm[4]='u'; nm[5]='t';
  /* the args payload (lands at the command's module_args_base): {argc-1, envc=0} then packed argv[1..] */
  int *hdr = (int *)args;
  hdr[0] = n - 1;
  hdr[1] = 0;
  char *p = args + 8;
  for (int i = 1; i < n; i++){
    char tmp[256];
    long L = __px_argv(__px(), i, tmp, 256);
    for (long k = 0; k < L; k++) *p++ = tmp[k];
    *p++ = 0;
  }
  struct vm_spawn_rec init = VM_SPAWN_REC_INIT;
  spawn = init;
  spawn.size_log2 = (unsigned int)__px_exec_win(__px(), mod); /* the command's declared window */
  spawn.module = (int)mod;
  spawn.budget = __budget();
  spawn.grants_ptr = (long)rec;
  spawn.grants_n = 1;
  spawn.args_ptr = (long)args;
  spawn.args_len = p - args;
  long child = __spawn_rec(__inst(), (long)&spawn);
  if (child < 0) return 126;
  long st;
  long r = __vm_instantiate_join(__inst(), child, &st);
  return st == 0 ? r : 128;                    /* a command's trap is a crash status, not ours */
}
"#;

/// Link the shim's import names — the shell demo's one resolver ([`temen_run::shell_demo_resolver`]).
fn link_shim(name: &str) -> Option<Resolved> {
    temen_run::shell_demo_resolver(name)
}

/// Run the shell with `argv` on Cooperative Bytecode, Parallel Bytecode, or Cranelift.
fn run(
    shell: &temen_ir::Module,
    cmd: &temen_ir::Module,
    argv: &[&str],
    mode: RunMode,
    cranelift: bool,
) -> (i64, Vec<u8>) {
    let m = temen_ir::resolve_imports_with(shell, link_shim).expect("resolve");
    verify_module(&m).expect("verify shell");
    let win = 1u64 << m.memory.expect("shell window").size_log2;

    let (eng, cmd_eng) = if cranelift {
        (
            compile_cranelift(&m).expect("compile shell cranelift"),
            compile_cranelift(cmd).expect("compile cmd cranelift"),
        )
    } else {
        (
            compile_bytecode(&m).expect("compile shell bytecode"),
            compile_bytecode(cmd).expect("compile cmd bytecode"),
        )
    };

    let posix = temen_posix::Posix::new_runtime(win - (64 << 10), win, Vec::new());
    let stream_cap: Arc<dyn CapHandler> = Arc::new(ShellStdoutCap {
        posix: posix.clone(),
    });
    let out_h = handles::pack(0, 1);
    let echo_h = handles::pack(2, 1);
    posix.set_exec_stdout(out_h);
    posix.register_command("echo", echo_h, cmd.memory.map_or(0, |mm| mm.size_log2));
    posix.set_args(argv);

    let mut cfg = RunConfig {
        mode,
        limits: Limits {
            fuel: 200_000_000,
            ..Limits::default()
        },
        caps: stream_cap,
        initial_grants: vec![
            InitialGrant {
                name: "stdout".into(),
                kind: GrantKind::Host {
                    type_id: cap_id::STREAM,
                    inner_handle: 1,
                },
            },
            InitialGrant {
                name: "inst".into(),
                kind: GrantKind::Instantiator,
            },
            InitialGrant {
                name: "echo".into(),
                kind: GrantKind::Module(cmd_eng),
            },
            InitialGrant {
                name: "budget".into(),
                kind: GrantKind::BudgetLimits(Limits {
                    mem: 1 << 20,
                    ..Limits::default()
                }),
            },
        ],
        ..RunConfig::default()
    };
    posix.configure_run(&mut cfg);

    let out = run_runtime(eng, 0, &[], cfg).exit;
    let code = match out {
        ContextExit::Returned(ref s) => s.first().copied().unwrap_or(0),
        ContextExit::Exited(c) => i64::from(c),
        other => panic!("ended abnormally: {other:?}"),
    };
    (code, posix.stdout())
}

/// A shell on the real POSIX personality dispatches an unknown command to a spawned external child
/// (echoing its argv to the shared sink, its `argc` the shell's status), handles a builtin without
/// spawning, and reports `not found` — identically across Cooperative Bytecode, Parallel Bytecode,
/// and Cranelift.
#[test]
fn posix_shell_spawns_external_command() {
    let shell = parse_module_raw(&c_to_ir(SHELL, false)).expect("parse shell");
    let cmd = parse_module_raw(&c_to_ir(CMD, true)).expect("parse cmd");
    verify_module(&cmd).expect("verify cmd");

    let cases: &[(&[&str], &[u8], i64)] = &[
        (&["sh", "hi"], b"hi from shell\n", 0),
        (&["sh", "echo", "a", "bb"], b"echo\na\nbb\n", 3),
        (&["sh", "echo", "one"], b"echo\none\n", 2),
        (&["sh", "nope"], b"nope: not found\n", 127),
    ];

    let mut lanes = vec![
        ("CoopBytecode", RunMode::Cooperative, false),
        ("ParallelBytecode", RunMode::Parallel, false),
    ];
    if temen_jit::fiber_supported() {
        lanes.push(("Cranelift", RunMode::Parallel, true));
    }

    for &(argv, expect_out, expect_st) in cases {
        for &(name, mode, cranelift) in &lanes {
            let (code, out) = run(&shell, &cmd, argv, mode, cranelift);
            assert_eq!(out, expect_out, "{name}: stdout for {argv:?}");
            assert_eq!(code, expect_st, "{name}: status for {argv:?}");
        }
    }
}
