//! Stage 1 (STAGE1.md) slice 3 — **exit-status fidelity across a multi-applet binary**: one module
//! carries several "external commands" as applets (`true` → 0, `false` → 1, `echo` → writes its
//! seeded argv and returns the byte count), and a parent "shell" spawns a chosen applet, inherits
//! stdout into it, `join`s, and returns its status. Spawning different applets yields different
//! `(stdout, status)` pairs — the guarantee the shell's command dispatch rests on: look a command up,
//! spawn the matching applet, thread its exit code into `$?`.
//!
//! The binary exports each applet by name, and the host grants each one's child image (#2219) under
//! that name, so the shell looks a command up by name and spawns what it finds. BusyBox-multicall
//! shape (a detached spawn record spawn with one named grant, + `join`), differential across
//! Cooperative Bytecode, Parallel Bytecode, and Cranelift.
#![cfg(unix)]

#[path = "../../temen-runtime/tests/support/rec.rs"]
mod rec;

use temen_ir::{cap_id, child_image_at, handles, module_args_base, SpawnRec};
use temen_kernel::{ContextExit, Limits};
use temen_runtime::{
    compile_bytecode, compile_cranelift, run, GrantKind, InitialGrant, RunConfig, RunMode,
    StdPowerbox, STD_HANDLE_STDOUT,
};
use temen_text::parse_module;
use temen_verify::verify_module;

/// Where the parent stores the applet's argv before the spawn, in its own window.
const TOKEN_AT: u64 = 16700;

/// One module: parent (func 0) plus three applets — func 1 `true` (→0), func 2 `false` (→1), func 3
/// `echo` (resolve `stdout`, write its 3 argv bytes, →3). The parent stores `token`, lays a `stdout`
/// grant record, resolves `applet`, spawns it detached through a spawn record paid from its `Budget`
/// that carries the token as the args payload (it lands at the applet's `module_args_base`), joins,
/// and returns its status.
fn src(applet: &str, token: &[u8; 3]) -> String {
    let seed: String = token
        .iter()
        .enumerate()
        .map(|(i, &b)| {
            let addr = TOKEN_AT + i as u64;
            format!("  q{i} = i64.const {addr}\n  c{i} = i32.const {b}\n  i32.store8 q{i} c{i}\n")
        })
        .collect();
    let spawn = SpawnRec {
        grants_ptr: 16384,
        grants_n: 1,
        args: (TOKEN_AT, token.len() as u64),
        ..SpawnRec::default()
    };
    let args = module_args_base();
    format!(
        r#"memory 17
data 16484 "stdout"
data 16620 "{applet}"
{rec}export 0 func "true" 1
export 1 func "false" 2
export 2 func "echo" 3
func (i32, i32, i32) -> (i64) {{
block 0 (vinst: i32, vout: i32, vbud: i32) {{
{stdout_grant}{seed}  vap = i64.const 16620
  val = i64.const {applet_len}
  vapp = self.resolve vap val
  rrm = i64.const 17544
  i32.store rrm vapp
  rrb = i64.const 17548
  i32.store rrb vbud
  rra0 = i64.const 17536
  vch = call.cap 6 17 (i64) -> (i32) vinst (rra0)
  r_st, r = call.cap 6 1 (i32) -> (i64, i64) vinst (vch)
  return r
  }}
}}
func (i64) -> (i64) {{
block 0 (vt: i64) {{
  z = i64.const 0
  return z
  }}
}}
func (i64) -> (i64) {{
block 0 (vf: i64) {{
  o = i64.const 1
  return o
  }}
}}
func (i64) -> (i64) {{
block 0 (vci: i64) {{
  ; `"stdout"` is a data segment, so the applet finds the name in its own window too
  np = i64.const 16484
  len6 = i64.const 6
  hout = self.resolve np len6
  a0 = i64.const {args}
  len3 = i64.const 3
  w = call.cap 0 1 (i64, i64) -> (i64) hout (a0, len3)
  return w
  }}
}}
"#,
        rec = rec::segment(17536, &spawn),
        stdout_grant = rec::grant("g", 16384, 16484, 6, "vout"),
        applet_len = applet.len(),
    )
}

#[derive(Clone, Copy, Debug)]
enum Flavor {
    BytecodeCoop,
    BytecodePar,
    Cranelift,
}

fn run_applet(flavor: Flavor, applet: &str, token: &[u8; 3]) -> (ContextExit, Vec<u8>) {
    let m = parse_module(&src(applet, token)).expect("parse");
    verify_module(&m).expect("verify");
    let compile = |mod_: &temen_ir::Module| match flavor {
        Flavor::BytecodeCoop | Flavor::BytecodePar => {
            compile_bytecode(mod_).expect("compile bytecode")
        }
        Flavor::Cranelift => compile_cranelift(mod_).expect("compile cranelift"),
    };
    let pb = StdPowerbox::new(Vec::new());
    let mut grants = vec![
        InitialGrant {
            name: "inst".into(),
            kind: GrantKind::Instantiator,
        },
        InitialGrant {
            name: "stdout".into(),
            kind: GrantKind::Host {
                type_id: cap_id::STREAM,
                inner_handle: STD_HANDLE_STDOUT,
            },
        },
        InitialGrant {
            name: "budget".into(),
            kind: GrantKind::BudgetLimits(Limits {
                mem: 1 << 20,
                ..Limits::default()
            }),
        },
    ];
    for e in &m.exports {
        let img = child_image_at(&m, e.func).expect("applet image");
        grants.push(InitialGrant {
            name: e.name.clone(),
            kind: GrantKind::Module(compile(&img)),
        });
    }
    let cfg = RunConfig {
        mode: match flavor {
            Flavor::BytecodeCoop => RunMode::Cooperative,
            Flavor::BytecodePar | Flavor::Cranelift => RunMode::Parallel,
        },
        caps: pb.clone(),
        initial_grants: grants,
        ..RunConfig::default()
    };
    let args = [0u32, 1, 2].map(|s| handles::pack(s, 1) as i32 as i64);
    let out = run(compile(&m), 0, &args, cfg);
    (out.exit, pb.stdout())
}

/// Spawning each applet yields its own `(status, stdout)`: `true`→(0,""), `false`→(1,""),
/// `echo`→(3,"hey"). Every engine agrees — the shell's dispatch can thread any command's exit code
/// into `$?` and see its output on the inherited stream.
#[test]
fn dispatch_selects_applet_and_threads_its_status() {
    let cases: &[(&str, i64, &[u8])] = &[("true", 0, b""), ("false", 1, b""), ("echo", 3, b"hey")];
    let mut flavors = vec![Flavor::BytecodeCoop, Flavor::BytecodePar];
    if temen_jit::fiber_supported() {
        flavors.push(Flavor::Cranelift);
    }
    for &(applet, status, want_out) in cases {
        let token = b"hey";
        for &flavor in &flavors {
            let (exit, got_out) = run_applet(flavor, applet, token);
            assert_eq!(
                exit,
                ContextExit::Returned(vec![status]),
                "{flavor:?}: applet {applet} status"
            );
            assert_eq!(got_out, want_out, "{flavor:?}: applet {applet} stdout");
        }
    }
}
