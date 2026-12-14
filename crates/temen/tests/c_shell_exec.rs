//! Stage 1 (STAGE1.md) — **a compiled-C shell execs a compiled-C command**: the shell (not
//! hand-written IR) spawns a *separate*, unmodified compiled-C command with inherited stdout and
//! collects its status. The shell parses its own `argv` (the powerbox args buffer), looks the command
//! up, seeds the command's `argv` into a carve, and spawns + `join`s through `posix_libc/spawn.c`
//! (#1509) — `vm_spawn` fills the `Instantiator.instantiate_rec` (op 17) record and the by-name grant
//! list (`{"stdout" -> out}`) that used to be laid out by hand here — the whole external-command path
//! emitted by the frontend.
//!
//! Both the shell and the command are ordinary C. Capability wiring: `stdout` is a re-grantable
//! `Stream` (shared sink, so the command's output and any shell output unify); `exec_stdout`/
//! `exec_lookup` are a tiny host fn (the embedder's PATH → `Module` map, `Resolved::Cap`, link-time
//! symbol resolution); the helper's `__vm_instantiate_rec`/`__vm_instantiate_join` are frontend
//! builtins (static `call.cap 6 0`/`6 1`) that dispatch on the `Instantiator`/host-fn handles the
//! guest discovers itself via `cap.self` reflection.
//! Differential interp==JIT — the JIT is given the module resolver *and* the named-grant hooks the
//! record spawn needs.
//!
//! The second test is the **per-child attenuation witness**: one parent spawns the same command
//! twice with different grant lists, and only the child that was handed `stdout` can resolve it.
//!
//! This is the frontend-drives-exec proof. Folding it into the full `c_shell.rs` builtin dispatch (its
//! personality-heap-at-`win/2` layout vs. a 128 KiB command carve) is the follow-up.
//!
//! Gated `#![cfg(unix)]` (needs the chibicc toolchain).
#![cfg(unix)]

use std::process::Command;
use std::sync::Arc;

use temen_ir::{cap_id, handles, Resolved, ResolvedCap};
use temen_kernel::{CapOutcome, ContextExit, ContextId, DomainId, GuestMem, Limits, Trap};
use temen_runtime::{
    compile_bytecode, compile_cranelift, run as run_runtime, CapHandler, CapRouter, GrantKind,
    InitialGrant, RunConfig, RunMode, StdPowerbox, STD_HANDLE_STDOUT,
};
use temen_text::parse_module as parse_module_raw;
use temen_verify::verify_module;

#[allow(unused_imports)]
use crate::chibicc_mod;
use chibicc_mod::chibicc;

/// Compile `src` to text IR; `child_entry` selects the §14 spawnable entry ABI.
fn c_to_ir(src: &str, child_entry: bool) -> String {
    use std::sync::atomic::{AtomicUsize, Ordering};
    static N: AtomicUsize = AtomicUsize::new(0);
    let id = N.fetch_add(1, Ordering::Relaxed);
    let base = std::env::temp_dir().join(format!("temen_cshx_{}_{id}", std::process::id()));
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

/// The command: echo every `argv[i]` on its own line (ambient `write(1, …)`), return `argc`.
const CMD: &str = r#"
long write(long fd, void *buf, long n);
static long slen(char *s){ long n=0; while(s[n]) n++; return n; }
int main(int argc, char **argv){
  for (int i = 0; i < argc; i++){ write(1, argv[i], slen(argv[i])); write(1, "\n", 1); }
  return argc;
}
"#;

/// The guest-side spawn helper (#1509), concatenated ahead of each C program that spawns.
const SPAWN_C: &str = include_str!("../../temen-run/demos/posix_libc/spawn.c");

/// The shell: `main(argc, argv)` — exec `argv[1]` as an external command, passing it `argv[1..]` as
/// the spawn's args payload (the §3e buffer the command's `main(argc, argv)` reads). The command runs
/// in a window of its own (the detached spawn record, #1863), so nothing is written into its memory.
/// Names link via imports (see [`link_shim`]); handles come from the guest's own cap.self reflection
/// (`vm_cap_of`).
///
/// chibicc widens every scalar to an i64 slot, so the helper's `call.cap 6 0`/`6 1` are declared
/// `(i64…) -> (i64)` even though the Instantiator contract's canonical child handle is i32. Both
/// backends reconcile that width: the interp reads args as i64 slots and coerces the result to the
/// declared type; the JIT's `lower_instantiator` does the matching `slot_i64`/`slot_i32`/`result_as`
/// coercions.
const SHELL_MAIN: &str = r#"
long exec_stdout(int h);
long exec_lookup(int h, char *name, long len);
long stream_write(int h, void *buf, long n);
static long slen(char *s){ long n=0; while(s[n]) n++; return n; }
static long scratch[32];   /* the spawn record + one grant record */
static long argsbuf[64];   /* the command's §3e args: {argc, envc} then packed argv[1..] */
int main(int argc, char **argv){
  int hf = vm_cap_of(0x10000000);   /* GUEST_IMPL_BASE: the embedder's exec host fn */
  long out = exec_stdout(hf);
  if (argc < 2) return 1;
  long mod = exec_lookup(hf, argv[1], slen(argv[1]));
  if (mod < 0){ stream_write(out, "not found\n", 10); return 127; }
  char *ab = (char *)argsbuf;
  int *hdr = (int *)ab;
  hdr[0] = argc - 1;
  hdr[1] = 0;
  char *p = ab + 8;
  for (int i = 1; i < argc; i++){ char *s = argv[i]; long L = slen(s); for (long k=0;k<L;k++) *p++ = s[k]; *p++ = 0; }
  vm_grant g[1];
  g[0].name = "stdout";
  g[0].handle = (int)out;
  long child = vm_spawn(mod, 17, g, 1, ab, p - ab, scratch);
  long st;
  long r = vm_join(child, &st);
  return st == 0 ? (int)r : 128;   /* a command that ended in a trap: a crash status, not ours */
}
"#;

/// The attenuation-witness command: returns 1 and prints if it was handed `stdout`, else 0. It
/// writes through the handle `self.resolve` returns (`__vm_write`, a `call.cap` on that handle) rather
/// than the ambient `write`: an ambient `write` is a manifest import, and a child whose manifest names
/// a capability its powerbox cannot bind is refused at spawn (`-EINVAL`, fail closed) — which is also
/// attenuation, but the witness wants the ungranted child to *run* and find nothing.
const PROBE: &str = r#"
long __vm_resolve(const char *name, long len);
long __vm_write(int h, void *buf, long len);
int main(int argc, char **argv){
  long h = __vm_resolve("stdout", 6);
  if (h < 0) return 0;
  __vm_write((int)h, "granted\n", 8);
  return 1;
}
"#;

/// The witness parent: spawns `PROBE` twice from one module — child A with `{"stdout" -> out}`,
/// child B with an empty grant list — and returns `A*10 + B`.
const TWO_CHILDREN: &str = r#"
long exec_stdout(int h);
long exec_lookup(int h, char *name, long len);
static long scratch[32];
int main(int argc, char **argv){
  int hf = vm_cap_of(0x10000000);
  long out = exec_stdout(hf);
  long mod = exec_lookup(hf, "echo", 4);
  vm_grant g[1];
  g[0].name = "stdout";
  g[0].handle = (int)out;
  long st;
  long a = vm_spawn(mod, 17, g, 1, 0, 0, scratch);
  long ra = vm_join(a, &st);
  long b = vm_spawn(mod, 17, g, 0, 0, 0, scratch);
  long rb = vm_join(b, &st);
  return (int)(ra * 10 + rb);
}
"#;

/// The embedder's PATH → `Module` map + stdout handle, as one `CapHandler` (op 0 = stdout handle,
/// op 1 = look a command name up).
struct ExecHost {
    out_h: i32,
    echo_h: i32,
}

impl CapHandler for ExecHost {
    fn call(
        &self,
        _domain: DomainId,
        _ctx: ContextId,
        _handle: i32,
        _type_id: u32,
        op: u32,
        args: &[i64],
        mem: Option<&dyn GuestMem>,
    ) -> CapOutcome {
        match op {
            0 => CapOutcome::Ready(vec![i64::from(self.out_h)]),
            1 => {
                let Some(m) = mem else {
                    return CapOutcome::Trap(Trap::Malformed);
                };
                let ptr = args.first().copied().unwrap_or(0) as u64;
                let len = args.get(1).copied().unwrap_or(0).max(0) as usize;
                let mut name = vec![0u8; len];
                if len > 0 && m.read_bytes(ptr, &mut name).is_err() {
                    return CapOutcome::Trap(Trap::Malformed);
                }
                CapOutcome::Ready(vec![if name == b"echo" {
                    i64::from(self.echo_h)
                } else {
                    -1
                }])
            }
            _ => CapOutcome::Trap(Trap::CapFault),
        }
    }
}

/// Link the shell's import names to their interfaces.
fn link_shim(name: &str) -> Option<Resolved> {
    let cap = match name {
        "stream_write" => ResolvedCap { type_id: 0, op: 1 },
        "exec_stdout" => ResolvedCap {
            type_id: 268435456,
            op: 0,
        },
        "exec_lookup" => ResolvedCap {
            type_id: 268435456,
            op: 1,
        },
        _ => return None,
    };
    Some(Resolved::Cap(cap))
}

/// The §3e args blob for `argv` (the shell's own args): `{argc, envc}` + packed NUL-terminated strings.
fn args_blob(argv: &[&str]) -> Vec<u8> {
    let mut b = Vec::new();
    b.extend_from_slice(&(argv.len() as u32).to_le_bytes());
    b.extend_from_slice(&0u32.to_le_bytes());
    for a in argv {
        b.extend_from_slice(a.as_bytes());
        b.push(0);
    }
    b
}

/// Run the shell with powerbox `argv`; return (status, stdout).
fn run(
    shell: &temen_ir::Module,
    cmd: &temen_ir::Module,
    argv: &[&str],
    mode: RunMode,
    cranelift: bool,
) -> (i64, Vec<u8>) {
    let m = temen_ir::resolve_imports_with(shell, link_shim).expect("resolve");
    verify_module(&m).expect("verify shell");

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

    let out_h = handles::pack(0, 1);
    let echo_h = handles::pack(3, 1);
    let std_pb = StdPowerbox::new(Vec::new());
    let exec_cap: Arc<dyn CapHandler> = Arc::new(ExecHost { out_h, echo_h });
    let mut router = CapRouter::new();
    router.route_type(cap_id::GUEST_IMPL_BASE, exec_cap);
    router.with_fallback(std_pb.clone());

    let cfg = RunConfig {
        mode,
        limits: Limits {
            fuel: 200_000_000,
            ..Limits::default()
        },
        args_blob: Some(args_blob(argv)),
        caps: Arc::new(router),
        initial_grants: vec![
            InitialGrant {
                name: "stdout".into(),
                kind: GrantKind::Host {
                    type_id: cap_id::STREAM,
                    inner_handle: STD_HANDLE_STDOUT,
                },
            },
            InitialGrant {
                name: "inst".into(),
                kind: GrantKind::Instantiator,
            },
            InitialGrant {
                name: "budget".into(),
                kind: GrantKind::BudgetLimits(Limits {
                    mem: 1 << 20,
                    ..Limits::default()
                }),
            },
            InitialGrant {
                name: "echo".into(),
                kind: GrantKind::Module(cmd_eng),
            },
            InitialGrant {
                name: "exec".into(),
                kind: GrantKind::Host {
                    type_id: cap_id::GUEST_IMPL_BASE,
                    inner_handle: 0,
                },
            },
        ],
        ..RunConfig::default()
    };

    let out = run_runtime(eng, 0, &[], cfg).exit;
    let code = match out {
        ContextExit::Returned(ref s) => s.first().copied().unwrap_or(0),
        ContextExit::Exited(c) => i64::from(c),
        other => panic!("ended abnormally: {other:?}"),
    };
    (code, std_pb.stdout())
}

fn lanes() -> Vec<(&'static str, RunMode, bool)> {
    let mut v = vec![
        ("CoopBytecode", RunMode::Cooperative, false),
        ("ParallelBytecode", RunMode::Parallel, false),
    ];
    if temen_jit::fiber_supported() {
        v.push(("Cranelift", RunMode::Parallel, true));
    }
    v
}

#[test]
fn compiled_shell_execs_command_via_vm_spawn() {
    let shell = parse_module_raw(&c_to_ir(&format!("{SPAWN_C}\n{SHELL_MAIN}"), false))
        .expect("parse shell");
    let cmd = parse_module_raw(&c_to_ir(CMD, true)).expect("parse cmd");
    verify_module(&cmd).expect("verify cmd");

    for argv in [&["sh", "echo", "hi"][..], &["sh", "echo", "a", "bb"][..]] {
        let cmd_argv = &argv[1..];
        let expect: Vec<u8> = cmd_argv
            .iter()
            .flat_map(|a| [a.as_bytes(), b"\n"].concat())
            .collect();
        for (name, mode, cranelift) in lanes() {
            let (code, out) = run(&shell, &cmd, argv, mode, cranelift);
            assert_eq!(out, expect, "{name}: command echoed its argv");
            assert_eq!(code, cmd_argv.len() as i64, "{name}: status = argc");
        }
    }
}

#[test]
fn siblings_get_the_powerboxes_their_grant_lists_say() {
    let parent = parse_module_raw(&c_to_ir(&format!("{SPAWN_C}\n{TWO_CHILDREN}"), false))
        .expect("parse parent");
    let probe = parse_module_raw(&c_to_ir(PROBE, true)).expect("parse probe");
    verify_module(&probe).expect("verify probe");

    for (name, mode, cranelift) in lanes() {
        let (code, out) = run(&parent, &probe, &["p"], mode, cranelift);
        assert_eq!(out, b"granted\n", "{name}: only the granted child printed");
        assert_eq!(code, 10, "{name}: A (granted) = 1, B (not granted) = 0");
    }
}
