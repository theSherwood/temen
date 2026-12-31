//! FORK.md §8.5 slices 4+5 — **a chibicc-compiled C program calling `fork()`**, forking for real under
//! the manager topology. This is the frontend capstone: the substrate (`fork_manager.rs`) and the
//! named-import binding (`fork_import.rs`) are proven with hand-written IR; here the guest is *ordinary
//! C*, compiled by the chibicc fork, spawned as its own module through a spawn record (op 17).
//!
//! The guest is a normal separate-module command (the `c_shell_exec.rs` `--child-entry` shape). Its libc
//! shim is two externs — chibicc drops the leading "handle" arg of a cap-style call, so `write(1, &x, 8)`
//! lowers to `Stream.write(&x, 8)` (bound to the granted `"stdout"` stream by the manifest reference
//! policy) and `__fork(0, 0)` lowers to a `(i64)->(i64)` call bound to the live **fork offer** by the
//! named-offer step of `bind_child_manifest` (the `fork_import.rs` change). The C wrapper
//! `long fork(void){ return __fork(0,0); }` is the whole POSIX face.
//!
//! Topology (manager root = 0, server = 1, guest = 2, twin = 3): the manager (hand-written IR)
//! spawns the server (its own func 1's child image, #2219: a `svc.wait` loop whose handler runs
//! pid-mode `clone_caller`), mints a `child_offer` over its `fork` export, then spawns the
//! **compiled guest module** detached, re-granting the fork offer (as `"__fork"`, the guest's
//! import name) and the shared stdout stream (as `"stdout"`), and joins. The guest's `fork()`
//! returns the twin's pid (3) in the original and 0 in the twin; both copies `write(1, &slot, 8)`
//! their result to the one shared stdout sink. Interp only (the serve substrate is eval-loop-only,
//! as for every fork test). Gated `#![cfg(unix)]` (needs the chibicc toolchain).
#![cfg(unix)]

use std::process::Command;
use std::sync::Arc;

use temen_ir::{cap_id, handles, SpawnRec};
use temen_kernel::{ContextExit, Limits};
use temen_run::fs::MemFsHandle;
use temen_runtime::{
    compile_bytecode, run as rt_run, GrantKind, InitialGrant, RunConfig, RunMode, StdPowerbox,
    STD_HANDLE_STDOUT,
};
use temen_text::parse_module as parse_module_raw;
use temen_verify::verify_module;

#[allow(unused_imports)]
use crate::chibicc_mod;
use chibicc_mod::chibicc;

#[allow(unused_imports)]
use crate::rec;

/// Native `temen-runtime` host builder for the manager-topology fork tests.
struct ForkHost {
    pb: Arc<StdPowerbox>,
    grants: Vec<InitialGrant>,
    next_slot: u32,
    budget_slot: u32,
    last_budget_used_mem: u64,
}

impl ForkHost {
    fn new() -> (Self, [i32; 3]) {
        let pb = StdPowerbox::new(Vec::new());
        let mut h = Self {
            pb,
            grants: Vec::new(),
            next_slot: 0,
            budget_slot: 0,
            last_budget_used_mem: 0,
        };
        let stream = h.push_grant(
            "stdout",
            GrantKind::Host {
                type_id: cap_id::STREAM,
                inner_handle: STD_HANDLE_STDOUT,
            },
        );
        let inst = h.push_grant("instantiator", GrantKind::Instantiator);
        h.budget_slot = h.next_slot;
        let budget = h.push_grant(
            "budget",
            GrantKind::BudgetLimits(Limits {
                mem: 64 << 20,
                ..Limits::default()
            }),
        );
        (h, [stream, inst, budget])
    }

    fn push_grant(&mut self, name: impl Into<String>, kind: GrantKind) -> i32 {
        let slot = self.next_slot;
        self.next_slot += match &kind {
            GrantKind::HostVtableWithMsg { .. } => 2,
            _ => 1,
        };
        self.grants.push(InitialGrant {
            name: name.into(),
            kind,
        });
        handles::pack(slot, 1) as i32
    }

    fn grant_module(&mut self, m: &temen_ir::Module) -> i32 {
        let idx = self.grants.len();
        let eng = compile_bytecode(m).expect("compile module");
        self.push_grant(format!("mod_{idx}"), GrantKind::Module(eng))
    }

    fn grant_memfs(
        &mut self,
        files: Vec<(String, Vec<u8>)>,
        dirs: Vec<String>,
    ) -> (i32, MemFsHandle) {
        let memfs = MemFsHandle::seeded(&files, &dirs);
        let grant = memfs.initial_grant("fs");
        let h = self.push_grant(grant.name, grant.kind);
        (h, memfs)
    }

    fn stdout_bytes(&self) -> Vec<u8> {
        self.pb.stdout()
    }

    fn budget_used_mem(&self) -> u64 {
        self.last_budget_used_mem
    }

    fn run(&mut self, manager: &temen_ir::Module, args: &[i64], fuel: u64) -> Vec<i64> {
        let eng = compile_bytecode(manager).expect("compile manager");
        let out = rt_run(
            eng,
            0,
            args,
            RunConfig {
                mode: RunMode::Cooperative,
                limits: Limits {
                    fuel,
                    ..Limits::default()
                },
                initial_grants: self.grants.clone(),
                caps: self.pb.clone(),
                ..RunConfig::default()
            },
        );
        self.last_budget_used_mem = out
            .powerbox
            .budget_usage
            .iter()
            .find(|(slot, _, _)| *slot == self.budget_slot)
            .map(|(_, mem, _)| *mem)
            .unwrap_or(0);
        match out.exit {
            ContextExit::Returned(v) => v,
            other => panic!("manager run failed: {other:?}"),
        }
    }
}

/// `src` with its spawn records (#1867), both detached and paid from the root's `Budget`: the fork
/// server at 17536, the manager's child image of its func 1 (#2219), whose handle is the root's
/// last argument, and the guest at 17664 — entry 0 of the module the root names, granted the list
/// at 16640. The root writes each module, the budget and the guest's list length into the records.
fn spawning(src: &str) -> String {
    let guest = SpawnRec {
        grants_ptr: 16640,
        ..SpawnRec::default()
    };
    format!(
        "{src}{}{}",
        rec::segment(17536, &SpawnRec::default()),
        rec::segment(17664, &guest)
    )
}

/// The host each fork-manager run starts from: one shared stdout sink (so the streams the manager
/// re-grants land in it), its `stdout`, an `Instantiator` over its 512 KiB window, a 64 MiB
/// `Budget`, and the fork server it spawns, the child image (#2219) of its func 1. Returns the host
/// and `[stream, inst, budget, server]`.
fn fork_host(manager: &temen_ir::Module) -> (ForkHost, [i32; 4]) {
    let (mut host, [stream, inst, budget]) = ForkHost::new();
    let server = host.grant_module(&temen_ir::child_image_at(manager, 1).expect("server image"));
    (host, [stream, inst, budget, server])
}

/// Compile `src` to text IR with the §14 spawnable `--child-entry` ABI.
fn c_to_ir(src: &str) -> String {
    use std::sync::atomic::{AtomicUsize, Ordering};
    static N: AtomicUsize = AtomicUsize::new(0);
    let id = N.fetch_add(1, Ordering::Relaxed);
    let base = std::env::temp_dir().join(format!("temen_cfork_{}_{id}", std::process::id()));
    let cfile = base.with_extension("c");
    let irfile = base.with_extension("temen");
    std::fs::write(&cfile, src).unwrap();
    let cin = cfile.to_str().unwrap().to_string();
    let cout = irfile.to_str().unwrap().to_string();
    let status = Command::new(chibicc())
        .args([
            "-cc1",
            "--emit-ir",
            "--child-entry",
            "-cc1-input",
            &cin,
            "-cc1-output",
            &cout,
            &cin,
        ])
        .status()
        .expect("run chibicc");
    assert!(status.success(), "chibicc failed on:\n{src}");
    std::fs::read_to_string(&irfile).unwrap()
}

/// The reusable guest-side process libc (`fork`/`wait_pid`/`setpgid`/`execvp`/`getenv`) over the
/// fork/exec/wait surface — the layer a shell links so it writes the idiomatic fork/exec/wait loop
/// instead of hand-marshalling the args buffer. `#[allow(dead_code)]`-style: all entry points are
/// `static`, so chibicc drops the ones a given program doesn't call. Prepended to a guest's C source.
const FORK_SHIM: &str = include_str!("fork_shim.c");

/// The guest: `fork()` (through the `__fork` import → the fork offer), retrying while it returns `< 0`
/// (the `-EAGAIN` serve/park race — the `while ((pid = fork()) < 0)` shell idiom, ISSUES.md I68), then
/// write the 8-byte fork return to fd 1 (the granted stdout stream) — in BOTH the original and the twin.
/// `slot` is a `static` so its address is a plain data pointer (no stack-array codegen). `__fork` takes a
/// leading dummy arg chibicc drops, so the lowered call is `(i64)->(i64)` — matching the fork offer op.
const GUEST_SRC: &str = r#"
long write(long fd, void *buf, long n);
long __fork(int h, long a);
long fork(void) { return __fork(0, 0); }
static long slot;
int main(int argc, char **argv) {
  while ((slot = fork()) < 0);
  write(1, &slot, 8);
  return slot;
}
"#;

/// The manager program: `main(inst, stream, guestmod, budget)` spawns the server, mints the fork offer,
/// builds a 2-entry grant list {`"stdout"` → stream, `"__fork"` → offer} at window offset 16640 (above
/// the #1094 NULL guard), spawns the guest module, and joins it. Both spawns are detached and paid from
/// `budget` ([`spawning`] lays their records). Server = func 1, handler = func 2.
const MANAGER: &str = r#"
memory 19
type 0 func (i64) -> (i64)
type 1 interface { op: 0 }
export 0 interface "fork" 1 { op: 2 }
data 16684 "__fork"
data 16694 "stdout"
func (i32, i32, i64, i32, i32) -> (i64) {
block 0 (v0: i32, vstream: i32, vgmod: i64, vbud: i32, vsrv: i32) {
  q0m = i64.const 17544
  i32.store q0m vsrv
  q0b = i64.const 17548
  i32.store q0b vbud
  q0p = i64.const 17536
  vs = call.cap 6 0 (i64) -> (i32) v0 (q0p)
  vz0 = i64.const 0
  vforkoff = call.cap 6 5 (i32, i64) -> (i32) v0 (vs, vz0)
  va0 = i64.const 16640
  vnp0 = i32.const 16694
  i32.store va0 vnp0
  va1 = i64.const 16644
  vsix = i32.const 6
  i32.store va1 vsix
  va2 = i64.const 16648
  i32.store va2 vstream
  va3 = i64.const 16656
  vnp1 = i32.const 16684
  i32.store va3 vnp1
  va4 = i64.const 16660
  i32.store va4 vsix
  va5 = i64.const 16664
  i32.store va5 vforkoff
  vgm = i32.wrap_i64 vgmod
  qgm = i64.const 17672
  i32.store qgm vgm
  qgb = i64.const 17676
  i32.store qgb vbud
  vgn = i64.const 2
  qgn = i64.const 17688
  i64.store qgn vgn
  qgp = i64.const 17664
  vg = call.cap 6 0 (i64) -> (i32) v0 (qgp)
  vjg_st, vjg = call.cap 6 1 (i32) -> (i64, i64) v0 (vg)
  return vjg
  }
}
func (i64) -> (i64) {
block 0 (v0: i64) {
  br 1()
  }
block 1 () {
  vz = i32.const 0
  vn = call.cap 4294967295 9 () -> (i64) vz ()
  br 1()
  }
}
func (i64) -> (i64) {
block 0 (vx: i64) {
  vz = i32.const 0
  vzero = i64.const 0
  vt = call.cap 4294967295 10 (i64) -> (i64) vz (vzero)
  return vt
  }
}
"#;

/// FORK.md §8.6 — **the shell's command loop in one compiled-C program: `fork()` → `exec` → `wait()`.**
/// The guest runs the classic `pid = fork(); if (pid == 0) exec(cmd); else wait(pid);`:
///
/// - **fork** through `__fork` (the fork offer), retrying on the `-EAGAIN` serve/park race (I68).
/// - **exec** is **BusyBox-multicall applet dispatch** (STAGE1.md — "a shell's `exec` and BusyBox's
///   applet dispatch are the same shape"): the child transfers to the selected command entry
///   (`applet(1)`) and *becomes* it, exiting with the command's status (`42`). This is the achievable
///   first rung; true cross-module image-replace `execve` is the separate capstone (§8.6 remaining).
/// - **wait** through `__wait` (the wait offer → `reap`), retrying on `-EAGAIN` too — the parent reaps
///   the twin and observes the exec'd command's status, which it writes to stdout.
///
/// The status `42` **originates in the exec'd command**, flows through the child's exit into the
/// scheduler's `results[twin]`, and is reaped by the parent's `wait` — the full fork→exec→wait data
/// path, end to end, in ordinary compiled C. The server serves **two** verbs over two offers: `fork`
/// (export 0, op → func 2 `clone_caller`) and `wait` (export 1, op → func 3 `reap`). Interp only, like
/// every fork test.
const EXEC_GUEST_SRC: &str = r#"
long write(long fd, void *buf, long n);
long __fork(int h, long a);
long __wait(int h, long pid);
long fork(void) { return __fork(0, 0); }
long wait_pid(long pid) { return __wait(0, pid); }
int applet(int which) {
  if (which == 1) return 42;
  return 7;
}
static long pid;
static long status;
int main(int argc, char **argv) {
  while ((pid = fork()) < 0);
  if (pid == 0) {
    return applet(1);
  }
  while ((status = wait_pid(pid)) < 0);
  write(1, &status, 8);
  return status;
}
"#;

/// The manager for the fork→exec→wait guest: same shape as `MANAGER`, but the server serves **two**
/// offers over two exports — `fork` (export 0 → func 2 `clone_caller`) and `wait` (export 1 → func 3
/// `reap`) — and the 3-entry grant list re-grants `{"stdout" → stream, "__fork" → fork offer, "__wait"
/// → wait offer}`. One `svc.wait` loop (func 1) serves both, dispatched by `(export, op)`.
const EXEC_MANAGER: &str = r#"
memory 19
type 0 func (i64) -> (i64)
type 1 interface { op: 0 }
export 0 interface "fork" 1 { op: 2 }
export 1 interface "wait" 1 { op: 3 }
data 16684 "__fork"
data 16694 "stdout"
data 16704 "__wait"
func (i32, i32, i64, i32, i32) -> (i64) {
block 0 (v0: i32, vstream: i32, vgmod: i64, vbud: i32, vsrv: i32) {
  q0m = i64.const 17544
  i32.store q0m vsrv
  q0b = i64.const 17548
  i32.store q0b vbud
  q0p = i64.const 17536
  vs = call.cap 6 0 (i64) -> (i32) v0 (q0p)
  vz0 = i64.const 0
  vforkoff = call.cap 6 5 (i32, i64) -> (i32) v0 (vs, vz0)
  v1c = i64.const 1
  vwaitoff = call.cap 6 5 (i32, i64) -> (i32) v0 (vs, v1c)
  va0 = i64.const 16640
  vnp0 = i32.const 16694
  i32.store va0 vnp0
  va1 = i64.const 16644
  vsix = i32.const 6
  i32.store va1 vsix
  va2 = i64.const 16648
  i32.store va2 vstream
  va3 = i64.const 16656
  vnp1 = i32.const 16684
  i32.store va3 vnp1
  va4 = i64.const 16660
  i32.store va4 vsix
  va5 = i64.const 16664
  i32.store va5 vforkoff
  va6 = i64.const 16672
  vnp2 = i32.const 16704
  i32.store va6 vnp2
  va7 = i64.const 16676
  i32.store va7 vsix
  va8 = i64.const 16680
  i32.store va8 vwaitoff
  vgm = i32.wrap_i64 vgmod
  qgm = i64.const 17672
  i32.store qgm vgm
  qgb = i64.const 17676
  i32.store qgb vbud
  vgn = i64.const 3
  qgn = i64.const 17688
  i64.store qgn vgn
  qgp = i64.const 17664
  vg = call.cap 6 0 (i64) -> (i32) v0 (qgp)
  vjg_st, vjg = call.cap 6 1 (i32) -> (i64, i64) v0 (vg)
  return vjg
  }
}
func (i64) -> (i64) {
block 0 (v0: i64) {
  br 1()
  }
block 1 () {
  vz = i32.const 0
  vn = call.cap 4294967295 9 () -> (i64) vz ()
  br 1()
  }
}
func (i64) -> (i64) {
block 0 (vx: i64) {
  vz = i32.const 0
  vzero = i64.const 0
  vt = call.cap 4294967295 10 (i64) -> (i64) vz (vzero)
  return vt
  }
}
func (i64) -> (i64) {
block 0 (vpid: i64) {
  vz = i32.const 0
  vt = call.cap 4294967295 11 (i64) -> (i64) vz (vpid)
  return vt
  }
}
"#;

#[test]
fn a_compiled_c_program_runs_fork_exec_wait_end_to_end() {
    let manager = parse_module_raw(&spawning(EXEC_MANAGER)).expect("parse exec manager");
    verify_module(&manager).expect("verify exec manager");
    let guest = parse_module_raw(&c_to_ir(EXEC_GUEST_SRC)).expect("parse exec guest");
    verify_module(&guest).expect("verify exec guest");

    let (mut host, [stream, inst, budget, server]) = fork_host(&manager);
    let gmod = host.grant_module(&guest);

    let r = host.run(
        &manager,
        &[
            i64::from(inst),
            i64::from(stream),
            gmod as i64,
            i64::from(budget),
            i64::from(server),
        ],
        80_000_000u64,
    );

    // The parent forked, waited on the twin, and returned the reaped status — the exec'd command's 42.
    assert_eq!(
        r,
        vec![42],
        "the parent's wait(pid) reaped the exec'd applet's exit status (42)"
    );

    // Exactly ONE write reached stdout: the parent's reaped status. The child took the exec branch
    // (applet → exit 42) and never wrote — the status flowed command → child-exit → wait → parent.
    let out = host.stdout_bytes();
    assert_eq!(
        out.len(),
        8,
        "only the parent wrote — the exec'd child exited"
    );
    let status = i64::from_le_bytes(out[..8].try_into().unwrap());
    assert_eq!(
        status, 42,
        "the reaped status is the exec'd command's exit code"
    );
    // #2106 — the twin paid the guest's budget for its copy of the window, and the exec'd image kept
    // paying for it; every window the run made is gone, so the whole ceiling is room again.
    assert_eq!(host.budget_used_mem(), 0, "every window's charge went back");
}

/// FORK.md §8.6 — **`waitpid(-1)`: reap *any* child.** The shell's `wait`-for-any-child loop, in
/// compiled C. The guest forks **twice** (two children exiting `3` and `4`), then reaps both with
/// `wait(-1)` — passing `pid == -1` so the servicer reaps whichever twin finishes next, not a named
/// one — accumulating their statuses. `3 + 4 = 7` proves both children were reaped through the
/// any-child path regardless of completion order. Reuses `EXEC_MANAGER` (grants `{stdout, __fork,
/// __wait}`); `__wait(0, -1)` lowers to the wait offer with `pid = -1`, which the `reap` self-op
/// routes to `reap_any_parked_caller`. The `s < 0` retry absorbs the `-EAGAIN` serve/park race.
const WAITANY_GUEST_SRC: &str = r#"
long write(long fd, void *buf, long n);
long __fork(int h, long a);
long __wait(int h, long pid);
long fork(void) { return __fork(0, 0); }
long wait_any(void) { return __wait(0, -1); }
static long pid1, pid2, s, total, n;
int main(int argc, char **argv) {
  while ((pid1 = fork()) < 0);
  if (pid1 == 0) return 3;
  while ((pid2 = fork()) < 0);
  if (pid2 == 0) return 4;
  total = 0;
  n = 0;
  while (n < 2) {
    s = wait_any();
    if (s < 0) continue;
    total = total + s;
    n = n + 1;
  }
  write(1, &total, 8);
  return total;
}
"#;

#[test]
fn a_compiled_c_program_reaps_two_children_with_waitpid_minus_one() {
    let manager = parse_module_raw(&spawning(EXEC_MANAGER)).expect("parse exec manager");
    verify_module(&manager).expect("verify exec manager");
    let guest = parse_module_raw(&c_to_ir(WAITANY_GUEST_SRC)).expect("parse wait-any guest");
    verify_module(&guest).expect("verify wait-any guest");

    let (mut host, [stream, inst, budget, server]) = fork_host(&manager);
    let gmod = host.grant_module(&guest);

    let r = host.run(
        &manager,
        &[
            i64::from(inst),
            i64::from(stream),
            gmod as i64,
            i64::from(budget),
            i64::from(server),
        ],
        120_000_000u64,
    );

    // Both children (exit 3 and 4) were reaped via wait(-1); the parent summed their statuses.
    assert_eq!(
        r,
        vec![7],
        "the parent reaped both children through wait(-1): 3 + 4 = 7"
    );
    // Exactly one write — the parent's summed total. Neither child wrote (both returned before write).
    let out = host.stdout_bytes();
    assert_eq!(out.len(), 8, "only the parent wrote its summed total");
    let total = i64::from_le_bytes(out[..8].try_into().unwrap());
    assert_eq!(total, 7, "3 + 4, both reaped via the any-child wait");
}

/// FORK.md §8.6 — `waitpid(-1)` with **no children** is `-ECHILD`, not a hang. A shell's wait loop
/// must terminate when every child has been reaped; the any-child reap fails closed on an empty
/// `forked_twins` set *before* claiming the caller, so this is deterministic even under the serve
/// race (there is no twin to wait for). The guest never forks — its single `wait(-1)` sees `-10`
/// (`ECHILD`) and branches on it (returning `55`, so the check survives `int main`'s truncation of
/// a negative `long`).
const WAITANY_NOCHILD_GUEST_SRC: &str = r#"
long __wait(int h, long pid);
long wait_any(void) { return __wait(0, -1); }
static long s;
int main(int argc, char **argv) {
  s = wait_any();
  if (s == -10) return 55;
  return 66;
}
"#;

#[test]
fn waitpid_minus_one_with_no_children_is_echild() {
    let manager = parse_module_raw(&spawning(EXEC_MANAGER)).expect("parse exec manager");
    verify_module(&manager).expect("verify exec manager");
    let guest =
        parse_module_raw(&c_to_ir(WAITANY_NOCHILD_GUEST_SRC)).expect("parse no-child guest");
    verify_module(&guest).expect("verify no-child guest");

    let (mut host, [stream, inst, budget, server]) = fork_host(&manager);
    let gmod = host.grant_module(&guest);

    let r = host.run(
        &manager,
        &[
            i64::from(inst),
            i64::from(stream),
            gmod as i64,
            i64::from(budget),
            i64::from(server),
        ],
        80_000_000u64,
    );

    // wait(-1) with no children returned -ECHILD at once (the guest saw it and took the `55` branch)
    // — the shell's wait loop terminates rather than hanging.
    assert_eq!(
        r,
        vec![55],
        "wait(-1) with no children is -ECHILD, so the guest took the `s == -10` branch"
    );
}

/// FORK.md §8.6 — **per-parent child scoping**: `wait` only reaps a domain's *own* children. The
/// twin table (`forked_twins`) records each twin's forking parent, so a `wait(-1)` sees only the
/// twins that parent forked — even though the fork/wait offer (and thus the servicer) is shared.
///
/// The guest forks a child; the **child** then calls `wait(-1)` with no children of its own. The
/// global twin table is *not* empty (it holds the child itself, under the parent's key), so without
/// parent scoping the child's `wait(-1)` would block forever (nothing of its to reap) and deadlock
/// the whole run. With scoping the child gets `-ECHILD` at once and returns `77`; the parent then
/// reaps the child through *its* `wait(-1)` and returns that `77`. So `r == 77` proves both halves:
/// the child was correctly told it has no children, and the parent reaped only its own. Both the
/// child and parent retry on `-EAGAIN` (`-11`, the serve/park race); the child stops on `-ECHILD`.
const WAIT_SCOPE_GUEST_SRC: &str = r#"
long __fork(int h, long a);
long __wait(int h, long pid);
long fork(void) { return __fork(0, 0); }
long wait_any(void) { return __wait(0, -1); }
static long pid, s, cs;
int main(int argc, char **argv) {
  while ((pid = fork()) < 0);
  if (pid == 0) {
    do { cs = wait_any(); } while (cs == -11);
    if (cs == -10) return 77;
    return 66;
  }
  while ((s = wait_any()) < 0);
  return s;
}
"#;

#[test]
fn wait_only_reaps_a_domains_own_children() {
    let manager = parse_module_raw(&spawning(EXEC_MANAGER)).expect("parse exec manager");
    verify_module(&manager).expect("verify exec manager");
    let guest = parse_module_raw(&c_to_ir(WAIT_SCOPE_GUEST_SRC)).expect("parse scope guest");
    verify_module(&guest).expect("verify scope guest");

    let (mut host, [stream, inst, budget, server]) = fork_host(&manager);
    let gmod = host.grant_module(&guest);

    let r = host.run(
        &manager,
        &[
            i64::from(inst),
            i64::from(stream),
            gmod as i64,
            i64::from(budget),
            i64::from(server),
        ],
        120_000_000u64,
    );

    // The child's wait(-1) got -ECHILD (it has no children of its own → returned 77), and the parent
    // reaped only its own child (returning that 77). A cross-reap or a hang would not yield 77.
    assert_eq!(
        r,
        vec![77],
        "the child saw -ECHILD (no children of its own) and the parent reaped only its own child"
    );
}

/// FORK.md §8.6 — **`execve` delivers argv to the command.** A shell running `echo hello` must hand
/// the command its argument vector. The §3e powerbox args buffer lives at
/// `[POWERBOX_ARGS_BASE=128, POWERBOX_ARGS_END=16384)` as `{argc:u32, envc:u32}` + packed
/// NUL-terminated strings, and a `--child-entry` `main(argc, argv)` `_start` parses it. `execve`
/// replaces the image in the caller's *own* window in place, and a `main(argc,argv)` command's globals
/// start at `POWERBOX_ARGS_END`, so a forked child seeds the buffer *before* `execve` and the new image
/// reads it. Proven end to end: the child seeds `argv = {"cmd", "42"}` then `execve`s a command that
/// returns `argv[1][0]` (`'4'` = 52) — pointer-array delivery, not a flat read (the image-replace
/// preserves the args window; the command's data lands above it). This is the primitive the microshell
/// below builds on; env (`envc > 0`) is not yet parsed by the `_start` (the next frontier).
const EXECVE_ARGV_GUEST_SRC: &str = r#"
long __fork(int h, long a);
long __wait(int h, long pid);
long __vm_resolve(const char *name, long len);
long __vm_exec_module(long mod, long grants, long n, long entry, long sl);
long fork(void) { return __fork(0, 0); }
long wait_pid(long pid) { return __wait(0, pid); }
struct grant { int name_off; int name_len; int handle; int pad; };
static struct grant grec;
static char stdout_name[] = "stdout";
static char cmd_name[] = "cmd";
static long pid, status;
int main(int argc, char **argv) {
  while ((pid = fork()) < 0);
  if (pid == 0) {
    int *hdr = (int *)16512;    /* guard + POWERBOX_ARGS_BASE (#1059: 16384 + 128) */
    hdr[0] = 2;                 /* argc */
    hdr[1] = 0;                 /* envc */
    char *s = (char *)16520;    /* packed strings: base + 8 */
    s[0] = 'c'; s[1] = 'm'; s[2] = 'd'; s[3] = 0;
    s[4] = '4'; s[5] = '2'; s[6] = 0;
    long cmd = __vm_resolve(cmd_name, 3);
    long soh = __vm_resolve(stdout_name, 6);
    grec.name_off = (int)(long)stdout_name;
    grec.name_len = 6;
    grec.handle = (int)soh;
    __vm_exec_module(cmd, (long)&grec, 1, 0, 17);
    return -1;
  }
  while ((status = wait_pid(pid)) < 0);
  return status;
}
"#;

/// The command: return the first byte of `argv[1]` — `'4'` (52) if argv was delivered.
const EXECVE_ARGV_CMD_SRC: &str = r#"
int main(int argc, char **argv) {
  return argv[1][0];
}
"#;

#[test]
fn execve_delivers_argv_to_the_command() {
    let manager = parse_module_raw(&spawning(EXECVE_MANAGER)).expect("parse execve manager");
    verify_module(&manager).expect("verify execve manager");
    let guest = parse_module_raw(&c_to_ir(EXECVE_ARGV_GUEST_SRC)).expect("parse argv guest");
    verify_module(&guest).expect("verify argv guest");
    let cmd = parse_module_raw(&c_to_ir(EXECVE_ARGV_CMD_SRC)).expect("parse argv command");
    verify_module(&cmd).expect("verify argv command");

    let (mut host, [stream, inst, budget, server]) = fork_host(&manager);
    let gmod = host.grant_module(&guest);
    let cmod = host.grant_module(&cmd);

    let r = host.run(
        &manager,
        &[
            i64::from(inst),
            i64::from(stream),
            gmod as i64,
            cmod as i64,
            i64::from(budget),
            i64::from(server),
        ],
        120_000_000u64,
    );

    assert_eq!(
        r,
        vec![52],
        "the exec'd command read argv[1][0] = '4' (52) — argv was delivered through execve"
    );
}

/// MICROSHELL (pointing a real shell at the fork/exec/wait surface) — a shell's whole command loop in
/// ordinary compiled C: a reusable `run(name, arg)` that **forks**, has the child build an `argv` from
/// runtime strings, **resolves the command module by name** (dynamic dispatch — the shell's PATH is the
/// name→module grant map), **execve**s it, and the parent **waitpid**s for the status. `main` runs two
/// *different* named commands in sequence and sums their statuses. This is the real shape — not a single
/// hardcoded exec — exercising dynamic command lookup, runtime argv marshalling from inside a fork
/// twin's own window, and repeated fork→exec→wait, all end to end.
const MICROSHELL_GUEST_SRC: &str = r#"
long __fork(int h, long a);
long __wait(int h, long pid);
long __vm_resolve(const char *name, long len);
long __vm_exec_module(long mod, long grants, long n, long entry, long sl);
long fork(void) { return __fork(0, 0); }
long wait_pid(long pid) { return __wait(0, pid); }
struct grant { int name_off; int name_len; int handle; int pad; };
static struct grant grec;
static char stdout_name[] = "stdout";
static long slen(const char *s) { long n = 0; while (s[n]) n = n + 1; return n; }
static long run(const char *name, const char *arg) {
  long pid, st, i, k;
  while ((pid = fork()) < 0);
  if (pid == 0) {
    int *hdr = (int *)16512;                /* guard + POWERBOX_ARGS_BASE (#1059) */
    hdr[0] = 2; hdr[1] = 0;                 /* argc = 2, envc = 0 */
    char *s = (char *)16520;
    i = 0;
    for (k = 0; name[k]; k = k + 1) { s[i] = name[k]; i = i + 1; } s[i] = 0; i = i + 1;
    for (k = 0; arg[k]; k = k + 1) { s[i] = arg[k]; i = i + 1; } s[i] = 0;
    long cmd = __vm_resolve(name, slen(name));
    long soh = __vm_resolve(stdout_name, 6);
    grec.name_off = (int)(long)stdout_name;
    grec.name_len = 6;
    grec.handle = (int)soh;
    __vm_exec_module(cmd, (long)&grec, 1, 0, 17);
    return -1;
  }
  while ((st = wait_pid(pid)) < 0);
  return st;
}
static char n_one[] = "one";
static char n_two[] = "two";
static char a_five[] = "5";
int main(int argc, char **argv) {
  long r1 = run(n_one, a_five);   /* command "one": returns argv[1][0] = '5' = 53 */
  long r2 = run(n_two, a_five);   /* command "two": returns argv[1][0] + 1 = 54 */
  return r1 + r2;                 /* 53 + 54 = 107 */
}
"#;

/// The two commands the microshell dispatches — each reads its `argv[1]` (proving per-command argv
/// delivery) and returns a distinct function of it, so the summed status pins that *both* ran with the
/// right arguments through *different* name lookups.
const MICROSHELL_CMD_ONE_SRC: &str = r#"
int main(int argc, char **argv) { return argv[1][0]; }
"#;
const MICROSHELL_CMD_TWO_SRC: &str = r#"
int main(int argc, char **argv) { return argv[1][0] + 1; }
"#;

/// The manager: spawns the fork/wait server, then the microshell guest with a 5-entry grant
/// list `{stdout, __fork, __wait, "one"→mod1, "two"→mod2}` (the two commands are the shell's PATH), and
/// joins. `main(inst, stream, guestmod, mod1, mod2, budget)`.
const MICROSHELL_MANAGER: &str = r#"
memory 19
type 0 func (i64) -> (i64)
type 1 interface { op: 0 }
export 0 interface "fork" 1 { op: 2 }
export 1 interface "wait" 1 { op: 3 }
data 16784 "__fork"
data 16794 "stdout"
data 16804 "__wait"
data 16814 "one"
data 16824 "two"
func (i32, i32, i64, i64, i64, i32, i32) -> (i64) {
block 0 (v0: i32, vstream: i32, vgmod: i64, vmod1: i64, vmod2: i64, vbud: i32, vsrv: i32) {
  q0m = i64.const 17544
  i32.store q0m vsrv
  q0b = i64.const 17548
  i32.store q0b vbud
  q0p = i64.const 17536
  vs = call.cap 6 0 (i64) -> (i32) v0 (q0p)
  vz0 = i64.const 0
  vforkoff = call.cap 6 5 (i32, i64) -> (i32) v0 (vs, vz0)
  v1c = i64.const 1
  vwaitoff = call.cap 6 5 (i32, i64) -> (i32) v0 (vs, v1c)
  vmod1_32 = i32.wrap_i64 vmod1
  vmod2_32 = i32.wrap_i64 vmod2
  va0 = i64.const 16640
  vnp0 = i32.const 16794
  i32.store va0 vnp0
  va1 = i64.const 16644
  vsix = i32.const 6
  i32.store va1 vsix
  va2 = i64.const 16648
  i32.store va2 vstream
  va3 = i64.const 16656
  vnp1 = i32.const 16784
  i32.store va3 vnp1
  va4 = i64.const 16660
  i32.store va4 vsix
  va5 = i64.const 16664
  i32.store va5 vforkoff
  va6 = i64.const 16672
  vnp2 = i32.const 16804
  i32.store va6 vnp2
  va7 = i64.const 16676
  i32.store va7 vsix
  va8 = i64.const 16680
  i32.store va8 vwaitoff
  va9 = i64.const 16688
  vnp3 = i32.const 16814
  i32.store va9 vnp3
  va10 = i64.const 16692
  vthree = i32.const 3
  i32.store va10 vthree
  va11 = i64.const 16696
  i32.store va11 vmod1_32
  va12 = i64.const 16704
  vnp4 = i32.const 16824
  i32.store va12 vnp4
  va13 = i64.const 16708
  i32.store va13 vthree
  va14 = i64.const 16712
  i32.store va14 vmod2_32
  vgm = i32.wrap_i64 vgmod
  qgm = i64.const 17672
  i32.store qgm vgm
  qgb = i64.const 17676
  i32.store qgb vbud
  vgn = i64.const 5
  qgn = i64.const 17688
  i64.store qgn vgn
  qgp = i64.const 17664
  vg = call.cap 6 0 (i64) -> (i32) v0 (qgp)
  vjg_st, vjg = call.cap 6 1 (i32) -> (i64, i64) v0 (vg)
  return vjg
  }
}
func (i64) -> (i64) {
block 0 (v0: i64) {
  br 1()
  }
block 1 () {
  vz = i32.const 0
  vn = call.cap 4294967295 9 () -> (i64) vz ()
  br 1()
  }
}
func (i64) -> (i64) {
block 0 (vx: i64) {
  vz = i32.const 0
  vzero = i64.const 0
  vt = call.cap 4294967295 10 (i64) -> (i64) vz (vzero)
  return vt
  }
}
func (i64) -> (i64) {
block 0 (vpid: i64) {
  vz = i32.const 0
  vt = call.cap 4294967295 11 (i64) -> (i64) vz (vpid)
  return vt
  }
}
"#;

#[test]
fn a_microshell_dispatches_two_named_commands_through_fork_exec_wait() {
    let manager =
        parse_module_raw(&spawning(MICROSHELL_MANAGER)).expect("parse microshell manager");
    verify_module(&manager).expect("verify microshell manager");
    let guest = parse_module_raw(&c_to_ir(MICROSHELL_GUEST_SRC)).expect("parse microshell guest");
    verify_module(&guest).expect("verify microshell guest");
    let one = parse_module_raw(&c_to_ir(MICROSHELL_CMD_ONE_SRC)).expect("parse cmd one");
    verify_module(&one).expect("verify cmd one");
    let two = parse_module_raw(&c_to_ir(MICROSHELL_CMD_TWO_SRC)).expect("parse cmd two");
    verify_module(&two).expect("verify cmd two");

    let (mut host, [stream, inst, budget, server]) = fork_host(&manager);
    let gmod = host.grant_module(&guest);
    let mod1 = host.grant_module(&one);
    let mod2 = host.grant_module(&two);

    let r = host.run(
        &manager,
        &[
            i64::from(inst),
            i64::from(stream),
            gmod as i64,
            mod1 as i64,
            mod2 as i64,
            i64::from(budget),
            i64::from(server),
        ],
        200_000_000u64,
    );

    // Both commands ran through the shell's fork→resolve-by-name→execve→wait loop with their own argv:
    // "one" returned '5' (53), "two" returned '6' (54); the shell summed them → 107.
    assert_eq!(
        r,
        vec![107],
        "the microshell dispatched two named commands via fork/exec/wait (53 + 54 = 107)"
    );
}

/// FORK.md §8.6 — **`execve` delivers the environment.** The gap the microshell surfaced: `envc` was
/// always 0 and chibicc's `_start` never parsed the env portion of the args buffer, so a command could
/// not read an exported variable. Now a `main(argc, argv, envp)` entry (3 params) makes `_start` also
/// parse the `envc` env strings — which follow the argv strings in the §3e buffer — into an `envp[]`
/// pointer array, passed as `main`'s third argument. Here a forked child seeds `argc=1, envc=1` with
/// `argv={"c"}` and `env={"V=7"}`, then `execve`s a command that returns `envp[0][2]` (`'7'` = 55) —
/// proving the env vector reaches the exec'd image, indexed through the pointer array.
const EXECVE_ENV_GUEST_SRC: &str = r#"
long __fork(int h, long a);
long __wait(int h, long pid);
long __vm_resolve(const char *name, long len);
long __vm_exec_module(long mod, long grants, long n, long entry, long sl);
long fork(void) { return __fork(0, 0); }
long wait_pid(long pid) { return __wait(0, pid); }
struct grant { int name_off; int name_len; int handle; int pad; };
static struct grant grec;
static char stdout_name[] = "stdout";
static char cmd_name[] = "cmd";
static long pid, status;
int main(int argc, char **argv) {
  while ((pid = fork()) < 0);
  if (pid == 0) {
    int *hdr = (int *)16512;    /* guard + POWERBOX_ARGS_BASE (#1059) */
    hdr[0] = 1;                 /* argc = 1 */
    hdr[1] = 1;                 /* envc = 1 */
    char *s = (char *)16520;
    s[0] = 'c'; s[1] = 0;                        /* argv[0] = "c" */
    s[2] = 'V'; s[3] = '='; s[4] = '7'; s[5] = 0; /* env[0]  = "V=7" */
    long cmd = __vm_resolve(cmd_name, 3);
    long soh = __vm_resolve(stdout_name, 6);
    grec.name_off = (int)(long)stdout_name;
    grec.name_len = 6;
    grec.handle = (int)soh;
    __vm_exec_module(cmd, (long)&grec, 1, 0, 17);
    return -1;
  }
  while ((status = wait_pid(pid)) < 0);
  return status;
}
"#;

/// The command: a 3-arg `main` that returns the third byte of its first env string — `'7'` (55) for
/// `env[0] = "V=7"`, if the environment was delivered through `execve`.
const EXECVE_ENV_CMD_SRC: &str = r#"
int main(int argc, char **argv, char **envp) {
  return envp[0][2];
}
"#;

#[test]
fn execve_delivers_the_environment_to_the_command() {
    let manager = parse_module_raw(&spawning(EXECVE_MANAGER)).expect("parse execve manager");
    verify_module(&manager).expect("verify execve manager");
    let guest = parse_module_raw(&c_to_ir(EXECVE_ENV_GUEST_SRC)).expect("parse env guest");
    verify_module(&guest).expect("verify env guest");
    let cmd = parse_module_raw(&c_to_ir(EXECVE_ENV_CMD_SRC)).expect("parse env command");
    verify_module(&cmd).expect("verify env command");

    let (mut host, [stream, inst, budget, server]) = fork_host(&manager);
    let gmod = host.grant_module(&guest);
    let cmod = host.grant_module(&cmd);

    let r = host.run(
        &manager,
        &[
            i64::from(inst),
            i64::from(stream),
            gmod as i64,
            cmod as i64,
            i64::from(budget),
            i64::from(server),
        ],
        120_000_000u64,
    );

    assert_eq!(
        r,
        vec![55],
        "the exec'd command read envp[0][2] = '7' (55) — the environment was delivered through execve"
    );
}

/// FORK.md §8.6 — **the process libc shim in action.** The microshell above hand-marshalled the args
/// buffer and drove the raw self-ops; a real shell links `fork_shim.c` and writes the idiomatic loop:
/// `pid = fork(); if (pid == 0) execvp(cmd, argv); else wait_pid(pid);` with a NUL-terminated `argv[]`.
/// The shell points `environ` at its own env, `execvp` marshals both argv and env into the §3e buffer,
/// and the command — also linking the shim — sets `environ = envp` and reads a var back with `getenv`.
/// The shim's `static` entry points mean the command drags in only `getenv`/`strlen`, **not**
/// `fork`/`execvp` and their `__fork`/`__wait` offer imports (which it was never granted). The command
/// returns `argv[1][0] + getenv("V")[0]` = `'4'`(52) + `'7'`(55) = 107.
const SHIM_SHELL_SRC: &str = r#"
static char *sh_env[] = { "V=7", 0 };
static char *cmd_argv[] = { "cmd", "42", 0 };
int main(int argc, char **argv) {
  environ = sh_env;
  long pid = fork();
  while (pid < 0) pid = fork();
  if (pid == 0) { execvp("cmd", cmd_argv); return 127; }
  return wait_pid(pid);
}
"#;

/// The command, also over the shim: wire `environ` from `envp`, then return a function of both its
/// argument (`argv[1]`) and its environment (`getenv("V")`) — so a correct result proves *both* the
/// argv and the env crossed `execvp`, and that `getenv` reads the delivered env.
const SHIM_CMD_SRC: &str = r#"
int main(int argc, char **argv, char **envp) {
  environ = envp;
  char *v = getenv("V");
  return argv[1][0] + (v ? v[0] : 0);
}
"#;

#[test]
fn a_shell_linking_the_process_libc_runs_execvp_with_argv_and_env() {
    let manager = parse_module_raw(&spawning(EXECVE_MANAGER)).expect("parse execve manager");
    verify_module(&manager).expect("verify execve manager");
    let shell_src = format!("{FORK_SHIM}\n{SHIM_SHELL_SRC}");
    let cmd_src = format!("{FORK_SHIM}\n{SHIM_CMD_SRC}");
    let guest = parse_module_raw(&c_to_ir(&shell_src)).expect("parse shim shell");
    verify_module(&guest).expect("verify shim shell");
    let cmd = parse_module_raw(&c_to_ir(&cmd_src)).expect("parse shim command");
    verify_module(&cmd).expect("verify shim command");

    let (mut host, [stream, inst, budget, server]) = fork_host(&manager);
    let gmod = host.grant_module(&guest);
    let cmod = host.grant_module(&cmd);

    let r = host.run(
        &manager,
        &[
            i64::from(inst),
            i64::from(stream),
            gmod as i64,
            cmod as i64,
            i64::from(budget),
            i64::from(server),
        ],
        160_000_000u64,
    );

    // The shell forked, execvp'd "cmd" with argv={"cmd","42"} and env={"V=7"}, and waited: the command
    // read argv[1][0]='4' (52) + getenv("V")[0]='7' (55) = 107 through the libc shim.
    assert_eq!(
        r,
        vec![107],
        "the shim shell ran execvp with argv + env; the command read both (52 + 55 = 107)"
    );
}

/// FORK.md §8.6 — **a pipe between two forked commands: `one | two`.** The shell mints a pipe with the
/// `pipe()` self-op (via the shim), forks the producer with the pipe **write** end wired to its
/// `stdout`, waits, then forks the consumer with the pipe **read** end wired to its `stdin` and the
/// shell's own `stdout` as its output. The two commands use plain `write(1)` / `read(0)` — they never
/// know a pipe is there; the shim's `exec_io` re-grants the pipe ends by name, and the FIFO backing
/// aliases across each `execve`, so the producer's bytes reach the consumer transparently. Sequential
/// (fill-then-drain): the producer completes before the consumer runs. After reaping it the shell
/// **closes its own write end** (`close(fds[1])`) so the pipe has no writers left — the blocking read
/// then EOFs once the buffered bytes drain. `one` writes `"hi\n"`; `two` uppercases stdin to stdout →
/// the sink holds `"HI\n"` and `two` returns the 3 bytes it moved.
const PIPE_SHELL_SRC: &str = r#"
static char *a_one[] = { "one", 0 };
static char *a_two[] = { "two", 0 };
int main(int argc, char **argv) {
  int shell_out = (int)__vm_resolve("stdout", 6);
  int fds[2];
  pipe(fds);                       /* fds[0] = read end, fds[1] = write end */
  long p1 = fork();
  while (p1 < 0) p1 = fork();
  if (p1 == 0) { exec_io("one", a_one, fds[1], 0); return 127; }
  wait_pid(p1);                    /* producer fills the pipe, then exits */
  close(fds[1]);                   /* no writers left → the consumer's read EOFs after draining */
  long p2 = fork();
  while (p2 < 0) p2 = fork();
  if (p2 == 0) { exec_io("two", a_two, shell_out, fds[0]); return 127; }
  return wait_pid(p2);             /* consumer drains the pipe → shell stdout */
}
"#;

/// The producer `one`: write `"hi\n"` to its stdout (the pipe write end). Plain `write(1, …)`.
const PIPE_PRODUCER_SRC: &str = r#"
long write(long fd, void *buf, long n);
static char msg[] = "hi\n";
int main(int argc, char **argv) {
  write(1, msg, 3);
  return 0;
}
"#;

/// The consumer `two`: read stdin (the pipe read end) to EOF, uppercase it, write to stdout (the
/// shell's sink). Returns the byte count. Plain `read(0, …)` / `write(1, …)`.
const PIPE_CONSUMER_SRC: &str = r#"
long read(long fd, void *buf, long n);
long write(long fd, void *buf, long n);
int main(int argc, char **argv) {
  char buf[64];
  long total = 0, n, k;
  while ((n = read(0, buf, 64)) > 0) {
    for (k = 0; k < n; k = k + 1) {
      char c = buf[k];
      if (c >= 'a' && c <= 'z') c = c - 32;
      buf[k] = c;
    }
    write(1, buf, n);
    total = total + n;
  }
  return total;
}
"#;

#[test]
fn a_shell_pipes_the_output_of_one_forked_command_into_another() {
    let manager =
        parse_module_raw(&spawning(MICROSHELL_MANAGER)).expect("parse microshell manager");
    verify_module(&manager).expect("verify microshell manager");
    let shell_src = format!("{FORK_SHIM}\n{PIPE_SHELL_SRC}");
    let guest = parse_module_raw(&c_to_ir(&shell_src)).expect("parse pipe shell");
    verify_module(&guest).expect("verify pipe shell");
    let producer = parse_module_raw(&c_to_ir(PIPE_PRODUCER_SRC)).expect("parse producer");
    verify_module(&producer).expect("verify producer");
    let consumer = parse_module_raw(&c_to_ir(PIPE_CONSUMER_SRC)).expect("parse consumer");
    verify_module(&consumer).expect("verify consumer");

    let (mut host, [stream, inst, budget, server]) = fork_host(&manager);
    let gmod = host.grant_module(&guest);
    let mod1 = host.grant_module(&producer); // granted as "one"
    let mod2 = host.grant_module(&consumer); // granted as "two"

    let r = host.run(
        &manager,
        &[
            i64::from(inst),
            i64::from(stream),
            gmod as i64,
            mod1 as i64,
            mod2 as i64,
            i64::from(budget),
            i64::from(server),
        ],
        200_000_000u64,
    );

    // The consumer read all 3 bytes the producer piped to it (returned 3) and uppercased them to the
    // shell's stdout: `one` wrote "hi\n", `two` turned it into "HI\n".
    assert_eq!(
        r,
        vec![3],
        "the consumer drained 3 bytes through the pipe from the producer"
    );
    let out = host.stdout_bytes();
    assert_eq!(
        &out, b"HI\n",
        "one | two: the producer's output flowed through the pipe and the consumer uppercased it"
    );
}

/// FORK.md §8.6 — **concurrent pipe: `one | two` with both stages live at once.** Unlike the sequential
/// test above (fork producer, *wait*, fork consumer), the shell forks **both** stages, closes its own
/// copies of the pipe ends, and only then waits — so the consumer starts reading before the producer
/// has written. This exercises the **blocking read**: the producer `one` first burns a long compute
/// loop, so the consumer `two` reaches its `read(0)` on an empty FIFO and **parks** (writers still open)
/// rather than seeing a false EOF; when `one` finally writes and exits (the last write end closing), the
/// parked read wakes — draining the bytes, then EOF. Were the read non-blocking (the pre-slice
/// behavior) the consumer would EOF immediately and emit nothing. The producer's write end reaches it
/// through fork+exec; the shell's `close(fds…)` leaves `one` the sole writer so EOF arrives on its exit.
/// `one` writes `"go\n"`; `two` uppercases → the sink holds `"GO\n"` and `two` returns 3.
const CONCURRENT_PIPE_SHELL_SRC: &str = r#"
static char *a_one[] = { "one", 0 };
static char *a_two[] = { "two", 0 };
int main(int argc, char **argv) {
  int shell_out = (int)__vm_resolve("stdout", 6);
  int fds[2];
  pipe(fds);
  long p1 = fork();
  while (p1 < 0) p1 = fork();
  if (p1 == 0) { exec_io("one", a_one, fds[1], 0); return 127; }
  long p2 = fork();
  while (p2 < 0) p2 = fork();
  if (p2 == 0) { exec_io("two", a_two, shell_out, fds[0]); return 127; }
  /* Both stages are live; the shell drops its own ends so `one` is the sole writer (EOF on its exit). */
  close(fds[0]);
  close(fds[1]);
  wait_pid(p1);
  return wait_pid(p2);   /* the consumer's byte count */
}
"#;

/// The concurrent producer `one`: burn a compute loop *first* (so the consumer parks on an empty read),
/// then write `"go\n"`. The `volatile` accumulator keeps the loop from folding away.
const CONCURRENT_PRODUCER_SRC: &str = r#"
long write(long fd, void *buf, long n);
static char msg[] = "go\n";
int main(int argc, char **argv) {
  volatile long acc = 0;
  long i;
  for (i = 0; i < 3000000; i = i + 1) acc = acc + i;
  write(1, msg, 3);
  return 0;
}
"#;

#[test]
fn a_shell_runs_a_concurrent_pipe_with_a_blocking_read() {
    let manager =
        parse_module_raw(&spawning(MICROSHELL_MANAGER)).expect("parse microshell manager");
    verify_module(&manager).expect("verify microshell manager");
    let shell_src = format!("{FORK_SHIM}\n{CONCURRENT_PIPE_SHELL_SRC}");
    let guest = parse_module_raw(&c_to_ir(&shell_src)).expect("parse concurrent pipe shell");
    verify_module(&guest).expect("verify concurrent pipe shell");
    let producer = parse_module_raw(&c_to_ir(CONCURRENT_PRODUCER_SRC)).expect("parse producer");
    verify_module(&producer).expect("verify producer");
    // Reuse the uppercasing consumer from the sequential test.
    let consumer = parse_module_raw(&c_to_ir(PIPE_CONSUMER_SRC)).expect("parse consumer");
    verify_module(&consumer).expect("verify consumer");

    let (mut host, [stream, inst, budget, server]) = fork_host(&manager);
    let gmod = host.grant_module(&guest);
    let mod1 = host.grant_module(&producer); // "one"
    let mod2 = host.grant_module(&consumer); // "two"

    let r = host.run(
        &manager,
        &[
            i64::from(inst),
            i64::from(stream),
            gmod as i64,
            mod1 as i64,
            mod2 as i64,
            i64::from(budget),
            i64::from(server),
        ],
        400_000_000u64,
    );

    // The consumer blocked on the empty pipe, was woken by the producer's write, drained all 3 bytes
    // (returned 3), and — after the producer exited (EOF) — uppercased "go\n" to "GO\n" on the sink.
    assert_eq!(
        r,
        vec![3],
        "the concurrent consumer blocked, woke on the write, and drained 3 bytes"
    );
    let out = host.stdout_bytes();
    assert_eq!(
        &out, b"GO\n",
        "concurrent one | two: the blocking read delivered the producer's output in full"
    );
}

/// FORK.md §8.6 (backpressure) — **a full pipe bounds a write to the capacity.** The pipe FIFO is no
/// longer unbounded: a `write` never grows it past `PIPE_CAP` (64 KiB). This shell mints a pipe, holds
/// both ends itself (so there is a reader — no EPIPE — and the write does not block), and writes a
/// 100 000-byte buffer in one call; the write **short-returns** the 65 536 bytes that fit, leaving the
/// rest for a later call once the reader drains. Proves the buffer is bounded (a runaway producer can't
/// balloon host memory) without needing a second live stage.
const BACKPRESSURE_BOUND_SHELL_SRC: &str = r#"
long __vm_write(int fd, void *buf, long len);
/* The source is a modest buffer; the write `len` intentionally exceeds both it and PIPE_CAP. The extra
 * source span is backed (zero-filled) window memory — the point of the test is the *return value*: the
 * bounded pipe accepts only PIPE_CAP bytes in one call and short-returns, so the FIFO can never balloon. */
static char src[256];
int main(int argc, char **argv) {
  int fds[2];
  pipe(fds);
  return (int)__vm_write(fds[1], src, 100000);   /* fills to PIPE_CAP, short-returns 65536 */
}
"#;

#[test]
fn a_full_pipe_write_is_bounded_to_the_capacity() {
    let manager =
        parse_module_raw(&spawning(MICROSHELL_MANAGER)).expect("parse microshell manager");
    verify_module(&manager).expect("verify microshell manager");
    let shell_src = format!("{FORK_SHIM}\n{BACKPRESSURE_BOUND_SHELL_SRC}");
    let guest = parse_module_raw(&c_to_ir(&shell_src)).expect("parse backpressure shell");
    verify_module(&guest).expect("verify backpressure shell");
    // The shell uses no commands; grant the guest itself as the (unused) one/two module slots.
    let filler = parse_module_raw(&c_to_ir(EPIPE_CONSUMER_SRC)).expect("parse filler");
    verify_module(&filler).expect("verify filler");

    let (mut host, [stream, inst, budget, server]) = fork_host(&manager);
    let gmod = host.grant_module(&guest);
    let mod1 = host.grant_module(&filler);
    let mod2 = host.grant_module(&filler);

    let r = host.run(
        &manager,
        &[
            i64::from(inst),
            i64::from(stream),
            gmod as i64,
            mod1 as i64,
            mod2 as i64,
            i64::from(budget),
            i64::from(server),
        ],
        60_000_000u64,
    );

    // The 100 000-byte write filled the FIFO to exactly PIPE_CAP (64 KiB) and short-returned — the
    // buffer never grew past the bound.
    assert_eq!(
        r,
        vec![65536],
        "a write to a bounded pipe returns only the bytes that fit (PIPE_CAP = 64 KiB)"
    );
}

/// FORK.md §8.6 (SIGPIPE + backpressure) — the **`yes | head`** story: a producer that writes forever
/// into a consumer that reads a little and quits. The producer `one` writes 1000-byte chunks in a loop,
/// **checking the return** — so it blocks (backpressure) once the pipe fills, resumes as the consumer
/// drains, and finally gets `-EPIPE` (returns 88) the moment the consumer's read end is gone. The
/// consumer `two` reads *once* (up to 10 bytes) and exits, closing the last read end. Without EPIPE the
/// producer would spin to its 1 000 000-iteration safety cap (returning 99); without backpressure it
/// would balloon the FIFO to megabytes before the consumer exits. The shell forks both, drops its own
/// ends, reaps the consumer, then returns the **producer's** status — 88, proving EPIPE terminated it.
const EPIPE_PRODUCER_SRC: &str = r#"
long write(long fd, void *buf, long n);
static char buf[1000];
int main(int argc, char **argv) {
  long i, r;
  for (i = 0; i < 1000000; i = i + 1) {
    r = write(1, buf, 1000);
    if (r < 0) return 88;   /* -EPIPE: the consumer's read end is closed */
  }
  return 99;                /* safety cap — never reached if EPIPE works */
}
"#;

/// The `yes | head` consumer `two`: read *once* (up to 10 bytes) and exit — dropping the last read end,
/// which flips the producer's next write to `-EPIPE`.
const EPIPE_CONSUMER_SRC: &str = r#"
long read(long fd, void *buf, long n);
static char buf[10];
int main(int argc, char **argv) {
  return (int)read(0, buf, 10);
}
"#;

const EPIPE_SHELL_SRC: &str = r#"
static char *a_one[] = { "one", 0 };
static char *a_two[] = { "two", 0 };
int main(int argc, char **argv) {
  int shell_out = (int)__vm_resolve("stdout", 6);
  int fds[2];
  pipe(fds);
  long p1 = fork();
  while (p1 < 0) p1 = fork();
  if (p1 == 0) { exec_io("one", a_one, fds[1], 0); return 127; }
  long p2 = fork();
  while (p2 < 0) p2 = fork();
  if (p2 == 0) { exec_io("two", a_two, shell_out, fds[0]); return 127; }
  close(fds[0]);
  close(fds[1]);
  wait_pid(p2);              /* reap the consumer (its exit closes the last read end) */
  return wait_pid(p1);       /* the producer's status: 88 = it got EPIPE */
}
"#;

#[test]
fn a_producer_gets_epipe_when_its_consumer_exits() {
    let manager =
        parse_module_raw(&spawning(MICROSHELL_MANAGER)).expect("parse microshell manager");
    verify_module(&manager).expect("verify microshell manager");
    let shell_src = format!("{FORK_SHIM}\n{EPIPE_SHELL_SRC}");
    let guest = parse_module_raw(&c_to_ir(&shell_src)).expect("parse epipe shell");
    verify_module(&guest).expect("verify epipe shell");
    let producer = parse_module_raw(&c_to_ir(EPIPE_PRODUCER_SRC)).expect("parse producer");
    verify_module(&producer).expect("verify producer");
    let consumer = parse_module_raw(&c_to_ir(EPIPE_CONSUMER_SRC)).expect("parse consumer");
    verify_module(&consumer).expect("verify consumer");

    let (mut host, [stream, inst, budget, server]) = fork_host(&manager);
    let gmod = host.grant_module(&guest);
    let mod1 = host.grant_module(&producer); // "one"
    let mod2 = host.grant_module(&consumer); // "two"

    let r = host.run(
        &manager,
        &[
            i64::from(inst),
            i64::from(stream),
            gmod as i64,
            mod1 as i64,
            mod2 as i64,
            i64::from(budget),
            i64::from(server),
        ],
        400_000_000u64,
    );

    // The producer blocked when the pipe filled (backpressure), resumed as the consumer drained, and
    // got -EPIPE (returned 88) once the consumer exited — it did not spin to its safety cap (99).
    assert_eq!(
        r,
        vec![88],
        "yes | head: the producer got EPIPE when the consumer's read end closed"
    );
}

/// FORK.md §8.6 — **file redirection `cmd > out.txt`**, built as a *pump* over the concurrent-pipe + fs
/// substrate (no new mechanism). The shell wires the command's stdout to a pipe **write** end, then —
/// instead of forking a second stage to drain it — the shell itself is the reader: it closes its own
/// copies of the pipe ends (leaving `cmd` the sole writer), then loops `read_fd(pipe_read)` and forwards
/// each chunk to a memfs file through the granted `vm_fs` cap (`FS_WRITE`), until the read returns EOF
/// (0) — which arrives when `cmd` exits and its write end closes (the writer count hits 0, waking the
/// blocking read). The read drains through the **direct `call.cap`** route (`__vm_read`), so this also
/// exercises the pipe-read park on that arm. `cmd` writes `"redirected!"`; the file ends up holding it.
const REDIRECT_CMD_SRC: &str = r#"
long write(long fd, void *buf, long n);
static char msg[] = "redirected!";
int main(int argc, char **argv) {
  write(1, msg, 11);
  return 11;
}
"#;

/// Minimal Universal B `fs` + `fs.msg` helper shim for `c_fork` test guests.
const FS_SHIM: &str = r#"
long __vm_resolve(const char *name, long len);
long __vm_region_map_any(int h, long off, long len, int prot, int repeat);
static const char __temen_iface__fs[] =
  "fs { open: (i64, i64, i64) -> (i64); read: (i64, i64, i64) -> (i64); write: (i64, i64, i64) -> (i64); close: (i64) -> (i64) }";
long __temen_op__fs__open(long p_off, long p_len, long flags);
long __temen_op__fs__read(long fd, long b_off, long len);
long __temen_op__fs__write(long fd, long b_off, long len);
long __temen_op__fs__close(long fd);
static char *__fs_base;
static char *__fs_map(void) {
  if (!__fs_base) {
    int h = (int)__vm_resolve("fs.msg", 6);
    if (h >= 0) __fs_base = (char *)__vm_region_map_any(h, 0, 65536, 3, 1);
  }
  return __fs_base;
}
static long fs_open(const char *p, long len, long flags) {
  char *b = __fs_map();
  if (!b) return -1;
  for (long i = 0; i < len; i++) b[i] = p[i];
  return __temen_op__fs__open(0, len, flags);
}
static long fs_write(long fd, const char *src, long len) {
  char *b = __fs_map();
  if (!b) return -1;
  for (long i = 0; i < len; i++) b[i] = src[i];
  return __temen_op__fs__write(fd, 0, len);
}
static long fs_read(long fd, char *dst, long len) {
  char *b = __fs_map();
  if (!b) return -1;
  long n = __temen_op__fs__read(fd, 0, len);
  for (long i = 0; i < n; i++) dst[i] = b[i];
  return n;
}
static long fs_close(long fd) { return __temen_op__fs__close(fd); }
"#;

/// The redirect shell (links `FORK_SHIM` + `FS_SHIM`): fork `cmd` with its stdout on the pipe write end,
/// drop both of the shell's own pipe ends, `fs_open` the target (`O_CREATE|O_WRITE`), pump pipe → file
/// until EOF, then close + reap. Returns the byte count pumped.
const REDIRECT_SHELL_SRC: &str = r#"
static char *a_cmd[] = { "cmd", 0 };
static char outpath[] = "out.txt";
static char buf[64];
int main(int argc, char **argv) {
  int fds[2];
  pipe(fds);
  long p = fork();
  while (p < 0) p = fork();
  if (p == 0) { exec_io("cmd", a_cmd, fds[1], 0); return 127; }
  close(fds[1]);                              /* the shell drops its write end: `cmd` is the sole writer */
  long wfd = fs_open(outpath, 7, 18);         /* FS_OPEN(out.txt, len=7, O_CREATE|O_WRITE = 16|2) */
  if (wfd < 0) return -1;
  long total = 0, n;
  while ((n = read_fd(fds[0], buf, 64)) > 0) {
    fs_write(wfd, buf, n);                    /* FS_WRITE(wfd, buf, n) */
    total = total + n;
  }
  close(fds[0]);
  fs_close(wfd);                              /* FS_CLOSE(wfd) */
  wait_pid(p);
  return total;
}
"#;

#[test]
fn a_shell_redirects_a_command_output_to_a_file() {
    let manager = parse_module_raw(&spawning(FS_FORK_MANAGER)).expect("parse fs-fork manager");
    verify_module(&manager).expect("verify fs-fork manager");
    let shell_src = format!("{FORK_SHIM}\n{FS_SHIM}\n{REDIRECT_SHELL_SRC}");
    let guest = parse_module_raw(&c_to_ir(&shell_src)).expect("parse redirect shell");
    verify_module(&guest).expect("verify redirect shell");
    let cmd = parse_module_raw(&c_to_ir(REDIRECT_CMD_SRC)).expect("parse redirect command");
    verify_module(&cmd).expect("verify redirect command");

    let (mut host, [stream, inst, budget, server]) = fork_host(&manager);
    let gmod = host.grant_module(&guest);
    let cmod = host.grant_module(&cmd);

    // A fresh shared memfs (no seed files): the shell creates `out.txt` and the redirect fills it.
    let (fs_cap, memfs) = host.grant_memfs(vec![], vec![]);

    let r = host.run(
        &manager,
        &[
            i64::from(inst),
            i64::from(stream),
            gmod as i64,
            cmod as i64,
            i64::from(fs_cap),
            i64::from(budget),
            i64::from(server),
        ],
        120_000_000u64,
    );

    // The shell pumped all 11 bytes of `cmd`'s output through the pipe into the file, then reaped `cmd`.
    assert_eq!(
        r,
        vec![11],
        "the redirect shell pumped 11 bytes (`cmd`'s output) from the pipe into the file"
    );
    // `cmd`'s stdout went to the pipe, not the shell's stdout, so the shared sink stays empty.
    assert!(
        host.stdout_bytes().is_empty(),
        "the redirected command wrote to the pipe, not the shell's stdout"
    );
    // The redirect target holds exactly `cmd`'s output — a real file written by draining a real pipe.
    let (files, _dirs) = memfs.seed();
    let out = files
        .iter()
        .find(|(name, _)| name == "out.txt")
        .expect("the shell created out.txt in the shared memfs");
    assert_eq!(
        out.1, b"redirected!",
        "`cmd > out.txt`: the file holds the command's output, pumped through the pipe"
    );
}

/// `cmd >> file` (append). Identical pump to `>` except the shell opens the target with `O_APPEND`
/// (`O_CREATE|O_WRITE|O_APPEND` = 22), so the command's output lands **after** the file's existing bytes
/// rather than truncating. Reuses `REDIRECT_CMD_SRC` (writes `"redirected!"`); the memfs is seeded with a
/// `log.txt` already holding `"existing\n"`, so the result is the concatenation.
const APPEND_SHELL_SRC: &str = r#"
static char *a_cmd[] = { "cmd", 0 };
static char logpath[] = "log.txt";
static char buf[64];
int main(int argc, char **argv) {
  int fds[2];
  pipe(fds);
  long p = fork();
  while (p < 0) p = fork();
  if (p == 0) { exec_io("cmd", a_cmd, fds[1], 0); return 127; }
  close(fds[1]);
  long wfd = fs_open(logpath, 7, 22);         /* FS_OPEN(log.txt, len=7, O_CREATE|O_WRITE|O_APPEND) */
  if (wfd < 0) return -1;
  long total = 0, n;
  while ((n = read_fd(fds[0], buf, 64)) > 0) {
    fs_write(wfd, buf, n);
    total = total + n;
  }
  close(fds[0]);
  fs_close(wfd);
  wait_pid(p);
  return total;
}
"#;

#[test]
fn a_shell_appends_a_command_output_to_a_file() {
    let manager = parse_module_raw(&spawning(FS_FORK_MANAGER)).expect("parse fs-fork manager");
    verify_module(&manager).expect("verify fs-fork manager");
    let shell_src = format!("{FORK_SHIM}\n{FS_SHIM}\n{APPEND_SHELL_SRC}");
    let guest = parse_module_raw(&c_to_ir(&shell_src)).expect("parse append shell");
    verify_module(&guest).expect("verify append shell");
    let cmd = parse_module_raw(&c_to_ir(REDIRECT_CMD_SRC)).expect("parse append command");
    verify_module(&cmd).expect("verify append command");

    let (mut host, [stream, inst, budget, server]) = fork_host(&manager);
    let gmod = host.grant_module(&guest);
    let cmod = host.grant_module(&cmd);

    // Seed `log.txt` with existing content — the append must preserve it and add after it.
    let (fs_cap, memfs) =
        host.grant_memfs(vec![("log.txt".into(), b"existing\n".to_vec())], vec![]);

    let r = host.run(
        &manager,
        &[
            i64::from(inst),
            i64::from(stream),
            gmod as i64,
            cmod as i64,
            i64::from(fs_cap),
            i64::from(budget),
            i64::from(server),
        ],
        120_000_000u64,
    );

    assert_eq!(
        r,
        vec![11],
        "the append shell pumped 11 bytes (`cmd`'s output) into the file"
    );
    let (files, _dirs) = memfs.seed();
    let out = files
        .iter()
        .find(|(name, _)| name == "log.txt")
        .expect("log.txt survives the append");
    assert_eq!(
        out.1, b"existing\nredirected!",
        "`cmd >> log.txt`: the command's output is appended after the pre-existing content"
    );
}

/// `cmd < file` (input redirection). The **reverse** pump: the shell opens the source (`O_READ`), reads
/// it in chunks, and writes each into a pipe whose *read* end is the command's `stdin`; when the file is
/// drained the shell closes the write end, so the command's `stdin` read EOFs. `cmd` echoes its stdin to
/// stdout, so the shell's own stdout ends up holding the file's bytes — routed in through a real pipe.
const INPUT_CMD_SRC: &str = r#"
long read(long fd, void *buf, long n);
long write(long fd, void *buf, long n);
static char buf[64];
int main(int argc, char **argv) {
  long n;
  while ((n = read(0, buf, 64)) > 0) write(1, buf, n);  /* echo stdin -> stdout (fd ignored: stdin/stdout) */
  return 0;
}
"#;

/// The input-redirect shell (links `FORK_SHIM` + `FS_SHIM`): mint a pipe, fork `cmd` with the pipe **read** end as
/// its `stdin`, then pump `in.txt` → pipe **write** end until the file EOFs, close it, and reap.
const INPUT_SHELL_SRC: &str = r#"
static char *a_cmd[] = { "cmd", 0 };
static char inpath[] = "in.txt";
static char buf[64];
int main(int argc, char **argv) {
  int fds[2];
  pipe(fds);                                  /* fds[0] = read (command's stdin), fds[1] = write (shell pumps) */
  int shell_out = (int)__vm_resolve("stdout", 6);
  long p = fork();
  while (p < 0) p = fork();
  if (p == 0) { exec_io("cmd", a_cmd, shell_out, fds[0]); return 127; }
  close(fds[0]);                              /* the shell drops the read end: `cmd` is the sole reader */
  long rfd = fs_open(inpath, 6, 1);           /* FS_OPEN(in.txt, len=6, O_READ) */
  if (rfd < 0) return -1;
  long n;
  while ((n = fs_read(rfd, buf, 64)) > 0)     /* FS_READ the file... */
    write_fd(fds[1], buf, n);                 /* ...and pump it into the command's stdin pipe */
  fs_close(rfd);
  close(fds[1]);                              /* EOF for the command's stdin read */
  return wait_pid(p);
}
"#;

#[test]
fn a_shell_redirects_a_file_into_a_command_stdin() {
    let manager = parse_module_raw(&spawning(FS_FORK_MANAGER)).expect("parse fs-fork manager");
    verify_module(&manager).expect("verify fs-fork manager");
    let shell_src = format!("{FORK_SHIM}\n{FS_SHIM}\n{INPUT_SHELL_SRC}");
    let guest = parse_module_raw(&c_to_ir(&shell_src)).expect("parse input shell");
    verify_module(&guest).expect("verify input shell");
    let cmd = parse_module_raw(&c_to_ir(INPUT_CMD_SRC)).expect("parse input command");
    verify_module(&cmd).expect("verify input command");

    let (mut host, [stream, inst, budget, server]) = fork_host(&manager);
    let gmod = host.grant_module(&guest);
    let cmod = host.grant_module(&cmd);

    // Seed the source file the shell reads and pumps into the command's stdin.
    let (fs_cap, _memfs) = host.grant_memfs(
        vec![("in.txt".into(), b"hello from a file".to_vec())],
        vec![],
    );

    let r = host.run(
        &manager,
        &[
            i64::from(inst),
            i64::from(stream),
            gmod as i64,
            cmod as i64,
            i64::from(fs_cap),
            i64::from(budget),
            i64::from(server),
        ],
        120_000_000u64,
    );

    assert_eq!(r, vec![0], "the shell reaped `cmd`'s exit (0)");
    assert_eq!(
        host.stdout_bytes(),
        b"hello from a file",
        "`cmd < in.txt`: the file's bytes were pumped through a pipe into the command's stdin and echoed out"
    );
}

/// `cmd 2> file` (stderr redirection). The command writes normal output to `stdout` (the frontend `write`
/// builtin) and diagnostics to a **distinct** `stderr` handle it resolves by name (`__vm_write`). The
/// shell wires that stderr end to a pipe (via `exec_io3`), pumps it to `err.txt`, and leaves the command's
/// stdout on the shell's own stdout — so the two streams land in different places, the point of `2>`.
const STDERR_CMD_SRC: &str = r#"
long __vm_resolve(const char *name, long len);
long __vm_write(int h, void *buf, long len);
long write(long fd, void *buf, long n);
static char out_msg[] = "stdout-line";
static char err_msg[] = "stderr-line";
int main(int argc, char **argv) {
  int e = (int)__vm_resolve("stderr", 6);
  write(1, out_msg, 11);            /* normal output -> stdout (the ambient stream) */
  __vm_write(e, err_msg, 11);       /* diagnostics -> the granted stderr handle */
  return 0;
}
"#;

/// The stderr-redirect shell (links `FORK_SHIM` + `FS_SHIM`): fork `cmd` with its `stdout` on the shell's stdout and
/// its `stderr` on a pipe write end (`exec_io3`), then pump the stderr pipe → `err.txt` and reap.
const STDERR_SHELL_SRC: &str = r#"
static char *a_cmd[] = { "cmd", 0 };
static char errpath[] = "err.txt";
static char buf[64];
int main(int argc, char **argv) {
  int fds[2];
  pipe(fds);
  int shell_out = (int)__vm_resolve("stdout", 6);
  long p = fork();
  while (p < 0) p = fork();
  if (p == 0) { exec_io3("cmd", a_cmd, shell_out, 0, fds[1]); return 127; }  /* stderr -> pipe write end */
  close(fds[1]);
  long wfd = fs_open(errpath, 7, 18);         /* FS_OPEN(err.txt, len=7, O_CREATE|O_WRITE) */
  if (wfd < 0) return -1;
  long total = 0, n;
  while ((n = read_fd(fds[0], buf, 64)) > 0) {
    fs_write(wfd, buf, n);
    total = total + n;
  }
  close(fds[0]);
  fs_close(wfd);
  wait_pid(p);
  return total;
}
"#;

#[test]
fn a_shell_redirects_a_command_stderr_to_a_file() {
    let manager = parse_module_raw(&spawning(FS_FORK_MANAGER)).expect("parse fs-fork manager");
    verify_module(&manager).expect("verify fs-fork manager");
    let shell_src = format!("{FORK_SHIM}\n{FS_SHIM}\n{STDERR_SHELL_SRC}");
    let guest = parse_module_raw(&c_to_ir(&shell_src)).expect("parse stderr shell");
    verify_module(&guest).expect("verify stderr shell");
    let cmd = parse_module_raw(&c_to_ir(STDERR_CMD_SRC)).expect("parse stderr command");
    verify_module(&cmd).expect("verify stderr command");

    let (mut host, [stream, inst, budget, server]) = fork_host(&manager);
    let gmod = host.grant_module(&guest);
    let cmod = host.grant_module(&cmd);

    let (fs_cap, memfs) = host.grant_memfs(vec![], vec![]);

    let r = host.run(
        &manager,
        &[
            i64::from(inst),
            i64::from(stream),
            gmod as i64,
            cmod as i64,
            i64::from(fs_cap),
            i64::from(budget),
            i64::from(server),
        ],
        120_000_000u64,
    );

    // The shell pumped the 11 stderr bytes into the file; the command's stdout went elsewhere.
    assert_eq!(
        r,
        vec![11],
        "the shell pumped 11 bytes of the command's stderr into the file"
    );
    // Stream separation: stdout landed on the shell's stdout, stderr in the file.
    assert_eq!(
        host.stdout_bytes(),
        b"stdout-line",
        "the command's stdout stayed on the shell's stdout (not redirected)"
    );
    let (files, _dirs) = memfs.seed();
    let out = files
        .iter()
        .find(|(name, _)| name == "err.txt")
        .expect("the shell created err.txt");
    assert_eq!(
        out.1, b"stderr-line",
        "`cmd 2> err.txt`: the file holds exactly the command's stderr, pumped through the pipe"
    );
}

/// #773 (FORK.md §8.6) — **a forked child execs a command with a large static/BSS buffer.** A command
/// that declares more memory than the default 128 KiB window (its window directive is `memory 18`, 256
/// KiB, because of the 60 KB array) used to be un-`exec`able: the fork/exec surface required the child's
/// declared window to **equal** the caller's carve, but the shell shim hardcodes the exec's window hint
/// (17), so the command was rejected — and a manager that then joined the failed spawn wedged. The fix
/// admits a command whose declared memory **fits** the inherited window (a larger window is a safe
/// superset, still masked to its actual size by invariant 2). This shell declares a 256 KiB window (its
/// `room` buffer), so its forked child inherits the room to exec the 256 KiB command: a detached
/// window is its module's declared memory, where a carve could be larger (#2104 tracks giving a small
/// shell that room). The command touches the *far end* of its 60 KB buffer (proving the big window is
/// genuinely mapped and usable) and writes a byte from it; the shell reaps its exit.
const BIGEXEC_CMD_SRC: &str = r#"
long write(long fd, void *buf, long n);
static char big[60000];
int main(int argc, char **argv) {
  big[59999] = 'Z';           /* touch the far end of the 60 KB BSS (only reachable in the big window) */
  write(1, &big[59999], 1);   /* prove the large window is mapped + usable */
  return 0;
}
"#;

const BIGEXEC_SHELL_SRC: &str = r#"
static char *a_one[] = { "one", 0 };
static char room[70000];      /* declares the shell's window `memory 18`, room for the command */
int main(int argc, char **argv) {
  room[0] = 0;
  int shell_out = (int)__vm_resolve("stdout", 6);
  long p = fork();
  while (p < 0) p = fork();
  if (p == 0) { exec_io("one", a_one, shell_out, 0); return 127; }
  return wait_pid(p);         /* the large command's exit status (0) */
}
"#;

#[test]
fn a_shell_execs_a_command_with_a_large_bss_buffer() {
    // The shell declares a 256 KiB window; the forked child's exec of the `memory 18` command
    // exercises op-14's window-≥-declared admission.
    let manager = parse_module_raw(&spawning(MICROSHELL_MANAGER)).expect("parse manager");
    verify_module(&manager).expect("verify manager");
    let shell_src = format!("{FORK_SHIM}\n{BIGEXEC_SHELL_SRC}");
    let guest = parse_module_raw(&c_to_ir(&shell_src)).expect("parse bigexec shell");
    verify_module(&guest).expect("verify bigexec shell");
    let cmd = parse_module_raw(&c_to_ir(BIGEXEC_CMD_SRC)).expect("parse bigexec command");
    verify_module(&cmd).expect("verify bigexec command");

    let (mut host, [stream, inst, budget, server]) = fork_host(&manager);
    let gmod = host.grant_module(&guest);
    let mod1 = host.grant_module(&cmd); // "one"
    let mod2 = host.grant_module(&cmd); // "two" (unused)

    let r = host.run(
        &manager,
        &[
            i64::from(inst),
            i64::from(stream),
            gmod as i64,
            mod1 as i64,
            mod2 as i64,
            i64::from(budget),
            i64::from(server),
        ],
        120_000_000u64,
    );

    // The command ran to completion in the big inherited window and the shell reaped its exit (0) —
    // no wedge, no exec refusal.
    assert_eq!(
        r,
        vec![0],
        "the shell reaped the large-BSS command's exit status (0)"
    );
    // It genuinely used the far end of its 60 KB buffer and wrote from it.
    assert_eq!(
        host.stdout_bytes(),
        b"Z",
        "the exec'd command touched its 60 KB buffer (only reachable in the enlarged window) and wrote from it"
    );
}

/// Isolation (no fork/wait): a **spawned** compiled-C guest resolves a re-granted command
/// module `"cmd"` by name and `execve`s into it — testing the module-regrant + `__vm_resolve` +
/// `__vm_exec_module` builtins + nested-child image-replace, without the fork/wait topology.
const NEXEC_GUEST_SRC: &str = r#"
long __vm_resolve(const char *name, long len);
long __vm_exec_module(long mod, long grants, long n, long entry, long sl);
struct grant { int name_off; int name_len; int handle; int pad; };
static struct grant grec;
static char stdout_name[] = "stdout";
static char cmd_name[] = "cmd";
int main(int argc, char **argv) {
  long cmd = __vm_resolve(cmd_name, 3);
  long soh = __vm_resolve(stdout_name, 6);
  grec.name_off = (int)(long)stdout_name;
  grec.name_len = 6;
  grec.handle = (int)soh;
  __vm_exec_module(cmd, (long)&grec, 1, 0, 17);
  return -1;
}
"#;

const NEXEC_MANAGER: &str = r#"
memory 19
data 16694 "stdout"
data 16714 "cmd"
func (i32, i32, i64, i64, i32) -> (i64) {
block 0 (v0: i32, vstream: i32, vgmod: i64, vcmod: i64, vbud: i32) {
  vcmod32 = i32.wrap_i64 vcmod
  va0 = i64.const 16640
  vnp0 = i32.const 16694
  i32.store va0 vnp0
  va1 = i64.const 16644
  vsix = i32.const 6
  i32.store va1 vsix
  va2 = i64.const 16648
  i32.store va2 vstream
  va3 = i64.const 16656
  vnp1 = i32.const 16714
  i32.store va3 vnp1
  va4 = i64.const 16660
  vthree = i32.const 3
  i32.store va4 vthree
  va5 = i64.const 16664
  i32.store va5 vcmod32
  vgm = i32.wrap_i64 vgmod
  qgm = i64.const 17672
  i32.store qgm vgm
  qgb = i64.const 17676
  i32.store qgb vbud
  vgn = i64.const 2
  qgn = i64.const 17688
  i64.store qgn vgn
  qgp = i64.const 17664
  vg = call.cap 6 0 (i64) -> (i32) v0 (qgp)
  vjg_st, vjg = call.cap 6 1 (i32) -> (i64, i64) v0 (vg)
  return vjg
  }
}
"#;

#[test]
fn a_nested_compiled_c_guest_execs_a_separate_command() {
    let manager = parse_module_raw(&spawning(NEXEC_MANAGER)).expect("parse nexec manager");
    verify_module(&manager).expect("verify nexec manager");
    let guest = parse_module_raw(&c_to_ir(NEXEC_GUEST_SRC)).expect("parse nexec guest");
    verify_module(&guest).expect("verify nexec guest");
    let cmd = parse_module_raw(&c_to_ir(EXECVE_CMD_SRC)).expect("parse nexec command");
    verify_module(&cmd).expect("verify nexec command");

    let (mut host, [stream, inst, budget]) = ForkHost::new();
    let gmod = host.grant_module(&guest);
    let cmod = host.grant_module(&cmd);

    let r = host.run(
        &manager,
        &[
            i64::from(inst),
            i64::from(stream),
            gmod as i64,
            cmod as i64,
            i64::from(budget),
        ],
        120_000_000u64,
    );

    assert_eq!(r, vec![42], "the nested guest exec'd the command (exit 42)");
    let out = host.stdout_bytes();
    assert_eq!(
        &out, b"EXEC",
        "the exec'd separate command wrote through the inherited stdout"
    );
}

/// FORK.md §8.6 (increment 3a) — **a real command reading a real file**: the isolation slice of the
/// "run a real command end-to-end" milestone. A spawned compiled-C guest `execve`s into a
/// small `cat`-shaped command that `open`/`read`/`close`s a file from a granted **`vm_fs` capability**
/// (the shared in-memory filesystem, `crates/temen-fs`) and writes the bytes to stdout — no fork/wait yet,
/// so this proves the fs-cap-through-exec plumbing on its own. Three caps ride the exec grant list:
/// `"stdout"` (the inherited stream), `"cmd"` (the command module — a module regrant), and `"vm_fs"`
/// (the memfs `HostProc`, re-granted by name so `bind_child_manifest` binds the command's
/// `call.sym "vm_fs"` straight to the closure — the op-in-arg0 fs protocol). The manager seeds
/// `greeting = "HELLO"` host-side; the command reads it back through the cap and echoes it.
const FS_CAT_CMD_SRC: &str = r#"
long write(long fd, void *buf, long n);
static char path[] = "greeting";
static char buf[128];
int main(int argc, char **argv) {
  long fd = fs_open(path, 8, 1);   /* FS_OPEN(path, len=8, O_READ) */
  if (fd < 0) return 1;
  long n = fs_read(fd, buf, 128);  /* FS_READ(fd, buf, cap) */
  if (n > 0) write(1, buf, n);
  fs_close(fd);                    /* FS_CLOSE(fd) */
  return (int)n;
}
"#;

/// The nested guest (no fork/wait): resolve the three re-granted caps by name, build a **2-entry** exec
/// grant list `{"stdout" → stream, "fs" → memfs}` (the command inherits both), and `execve` into the
/// `"cmd"` command. Mirrors `NEXEC_GUEST_SRC` but carries the fs cap forward to the exec'd image.
const FS_GUEST_SRC: &str = r#"
long __vm_resolve(const char *name, long len);
long __vm_exec_module(long mod, long grants, long n, long entry, long sl);
struct grant { int name_off; int name_len; int handle; int pad; };
static struct grant grecs[2];
static char stdout_name[] = "stdout";
static char cmd_name[] = "cmd";
static char fs_name[] = "fs";
int main(int argc, char **argv) {
  long cmd = __vm_resolve(cmd_name, 3);
  long soh = __vm_resolve(stdout_name, 6);
  long fsh = __vm_resolve(fs_name, 2);
  grecs[0].name_off = (int)(long)stdout_name;
  grecs[0].name_len = 6;
  grecs[0].handle = (int)soh;
  grecs[1].name_off = (int)(long)fs_name;
  grecs[1].name_len = 2;
  grecs[1].handle = (int)fsh;
  __vm_exec_module(cmd, (long)grecs, 2, 0, 17);
  return -1;
}
"#;

/// The manager: `main(inst, stream, guestmod, cmdmod, fscap, budget)` spawns the guest with a
/// **3-entry** grant list `{"stdout" → stream, "cmd" → cmdmod, "fs" → fscap}`, then joins the guest.
const FS_MANAGER: &str = r#"
memory 19
data 16694 "stdout"
data 16714 "cmd"
data 16724 "fs"
func (i32, i32, i64, i64, i32, i32) -> (i64) {
block 0 (v0: i32, vstream: i32, vgmod: i64, vcmod: i64, vfs: i32, vbud: i32) {
  vcmod32 = i32.wrap_i64 vcmod
  va0 = i64.const 16640
  vnp0 = i32.const 16694
  i32.store va0 vnp0
  va1 = i64.const 16644
  vsix = i32.const 6
  i32.store va1 vsix
  va2 = i64.const 16648
  i32.store va2 vstream
  va3 = i64.const 16656
  vnp1 = i32.const 16714
  i32.store va3 vnp1
  va4 = i64.const 16660
  vthree = i32.const 3
  i32.store va4 vthree
  va5 = i64.const 16664
  i32.store va5 vcmod32
  va6 = i64.const 16672
  vnp2 = i32.const 16724
  i32.store va6 vnp2
  va7 = i64.const 16676
  vtwo = i32.const 2
  i32.store va7 vtwo
  va8 = i64.const 16680
  i32.store va8 vfs
  vgm = i32.wrap_i64 vgmod
  qgm = i64.const 17672
  i32.store qgm vgm
  qgb = i64.const 17676
  i32.store qgb vbud
  vgn = i64.const 3
  qgn = i64.const 17688
  i64.store qgn vgn
  qgp = i64.const 17664
  vg = call.cap 6 0 (i64) -> (i32) v0 (qgp)
  vjg_st, vjg = call.cap 6 1 (i32) -> (i64, i64) v0 (vg)
  return vjg
  }
}
"#;

#[test]
fn a_nested_compiled_c_command_reads_a_file_through_a_granted_fs_cap() {
    let manager = parse_module_raw(&spawning(FS_MANAGER)).expect("parse fs manager");
    verify_module(&manager).expect("verify fs manager");
    let guest = parse_module_raw(&c_to_ir(FS_GUEST_SRC)).expect("parse fs guest");
    verify_module(&guest).expect("verify fs guest");
    let cmd_src = format!("{FS_SHIM}\n{FS_CAT_CMD_SRC}");
    let cmd = parse_module_raw(&c_to_ir(&cmd_src)).expect("parse fs command");
    verify_module(&cmd).expect("verify fs command");

    let (mut host, [stream, inst, budget]) = ForkHost::new();
    let gmod = host.grant_module(&guest);
    let cmod = host.grant_module(&cmd);

    // The shared in-memory filesystem, seeded `greeting = "HELLO"`. The cap is granted **forkable**
    // (a factory that re-mints the closure over the one shared store), the shape `regrant_into_child`
    // carries into a spawned child; the op-in-arg0 wrapper drops the dispatch op and forwards `args[0]`
    // as the fs op (matching the compiled-C `call.sym "vm_fs"` protocol, as in `c_link.rs`).
    let (fs_cap, _memfs) =
        host.grant_memfs(vec![("greeting".to_string(), b"HELLO".to_vec())], vec![]);

    let r = host.run(
        &manager,
        &[
            i64::from(inst),
            i64::from(stream),
            gmod as i64,
            cmod as i64,
            i64::from(fs_cap),
            i64::from(budget),
        ],
        120_000_000u64,
    );

    assert_eq!(
        r,
        vec![5],
        "the command read all 5 bytes of `greeting` and returned the count"
    );
    let out = host.stdout_bytes();
    assert_eq!(
        &out, b"HELLO",
        "the real `cat` command echoed the file it read through the granted fs cap"
    );
}

/// FORK.md §8.6 — **the shell command loop with a *real* `execve`**: `fork()` → **`execve` (image
/// -replace of a separate command module)** → `wait()`, all in ordinary compiled C. This upgrades the
/// multicall stand-in above to the true capstone — the forked child *becomes a different program*.
///
/// - **fork** through `__fork` (retry on the `-EAGAIN` serve/park race).
/// - **execve** through `__vm_exec_module` (the `CAP_SELF_EXEC` self-op): the child resolves the
///   command module `"cmd"` (re-granted to it by name — modules are now regrantable) and the inherited
///   `"stdout"` handle (`__vm_resolve`), builds a 1-entry grant list, and replaces its image with the
///   command. Its `TaskId` is preserved, so it *is* the command now.
/// - **wait** through `__wait` (`reap`): the parent reaps the twin — which is running the command — and
///   returns the command's exit status.
///
/// The **separate command module** writes `"EXEC"` to the inherited stdout and exits `42`. So the sink
/// holds exactly `"EXEC"` (a different program did that I/O, as the child's task) and the run returns
/// `42` (the parent reaped the command's exit through the child's pid). Interp only, like every fork test.
const EXECVE_GUEST_SRC: &str = r#"
long write(long fd, void *buf, long n);
long __fork(int h, long a);
long __wait(int h, long pid);
long __vm_resolve(const char *name, long len);
long __vm_exec_module(long mod, long grants, long n, long entry, long sl);
long fork(void) { return __fork(0, 0); }
long wait_pid(long pid) { return __wait(0, pid); }
struct grant { int name_off; int name_len; int handle; int pad; };
static struct grant grec;
static char stdout_name[] = "stdout";
static char cmd_name[] = "cmd";
static long pid;
static long status;
int main(int argc, char **argv) {
  while ((pid = fork()) < 0);
  if (pid == 0) {
    long cmd = __vm_resolve(cmd_name, 3);
    long soh = __vm_resolve(stdout_name, 6);
    grec.name_off = (int)(long)stdout_name;
    grec.name_len = 6;
    grec.handle = (int)soh;
    __vm_exec_module(cmd, (long)&grec, 1, 0, 17);
    return -1;
  }
  while ((status = wait_pid(pid)) < 0);
  return status;
}
"#;

/// The separate command the child `execve`s into: write `"EXEC"` to the inherited stdout (its `write`
/// import binds to the regranted `"stdout"` at exec) and exit `42`.
const EXECVE_CMD_SRC: &str = r#"
long write(long fd, void *buf, long n);
static char msg[] = "EXEC";
int main(int argc, char **argv) {
  write(1, msg, 4);
  return 42;
}
"#;

/// The manager: like `EXEC_MANAGER` but `main(inst, stream, guestmod, cmdmod, budget)` re-grants a **4th** entry
/// `{"cmd" → command module}` (a module regrant) so the guest resolves it by name and `execve`s it.
const EXECVE_MANAGER: &str = r#"
memory 19
type 0 func (i64) -> (i64)
type 1 interface { op: 0 }
export 0 interface "fork" 1 { op: 2 }
export 1 interface "wait" 1 { op: 3 }
data 16784 "__fork"
data 16794 "stdout"
data 16804 "__wait"
data 16814 "cmd"
func (i32, i32, i64, i64, i32, i32) -> (i64) {
block 0 (v0: i32, vstream: i32, vgmod: i64, vcmod: i64, vbud: i32, vsrv: i32) {
  q0m = i64.const 17544
  i32.store q0m vsrv
  q0b = i64.const 17548
  i32.store q0b vbud
  q0p = i64.const 17536
  vs = call.cap 6 0 (i64) -> (i32) v0 (q0p)
  vz0 = i64.const 0
  vforkoff = call.cap 6 5 (i32, i64) -> (i32) v0 (vs, vz0)
  v1c = i64.const 1
  vwaitoff = call.cap 6 5 (i32, i64) -> (i32) v0 (vs, v1c)
  vcmod32 = i32.wrap_i64 vcmod
  va0 = i64.const 16640
  vnp0 = i32.const 16794
  i32.store va0 vnp0
  va1 = i64.const 16644
  vsix = i32.const 6
  i32.store va1 vsix
  va2 = i64.const 16648
  i32.store va2 vstream
  va3 = i64.const 16656
  vnp1 = i32.const 16784
  i32.store va3 vnp1
  va4 = i64.const 16660
  i32.store va4 vsix
  va5 = i64.const 16664
  i32.store va5 vforkoff
  va6 = i64.const 16672
  vnp2 = i32.const 16804
  i32.store va6 vnp2
  va7 = i64.const 16676
  i32.store va7 vsix
  va8 = i64.const 16680
  i32.store va8 vwaitoff
  va9 = i64.const 16688
  vnp3 = i32.const 16814
  i32.store va9 vnp3
  va10 = i64.const 16692
  vthree = i32.const 3
  i32.store va10 vthree
  va11 = i64.const 16696
  i32.store va11 vcmod32
  vgm = i32.wrap_i64 vgmod
  qgm = i64.const 17672
  i32.store qgm vgm
  qgb = i64.const 17676
  i32.store qgb vbud
  vgn = i64.const 4
  qgn = i64.const 17688
  i64.store qgn vgn
  qgp = i64.const 17664
  vg = call.cap 6 0 (i64) -> (i32) v0 (qgp)
  vjg_st, vjg = call.cap 6 1 (i32) -> (i64, i64) v0 (vg)
  return vjg
  }
}
func (i64) -> (i64) {
block 0 (v0: i64) {
  br 1()
  }
block 1 () {
  vz = i32.const 0
  vn = call.cap 4294967295 9 () -> (i64) vz ()
  br 1()
  }
}
func (i64) -> (i64) {
block 0 (vx: i64) {
  vz = i32.const 0
  vzero = i64.const 0
  vt = call.cap 4294967295 10 (i64) -> (i64) vz (vzero)
  return vt
  }
}
func (i64) -> (i64) {
block 0 (vpid: i64) {
  vz = i32.const 0
  vt = call.cap 4294967295 11 (i64) -> (i64) vz (vpid)
  return vt
  }
}
"#;

#[test]
fn a_compiled_c_program_runs_fork_execve_wait_with_a_separate_command() {
    let manager = parse_module_raw(&spawning(EXECVE_MANAGER)).expect("parse execve manager");
    verify_module(&manager).expect("verify execve manager");
    let guest = parse_module_raw(&c_to_ir(EXECVE_GUEST_SRC)).expect("parse execve guest");
    verify_module(&guest).expect("verify execve guest");
    let cmd = parse_module_raw(&c_to_ir(EXECVE_CMD_SRC)).expect("parse execve command");
    verify_module(&cmd).expect("verify execve command");

    let (mut host, [stream, inst, budget, server]) = fork_host(&manager);
    let gmod = host.grant_module(&guest);
    let cmod = host.grant_module(&cmd);

    let r = host.run(
        &manager,
        &[
            i64::from(inst),
            i64::from(stream),
            gmod as i64,
            cmod as i64,
            i64::from(budget),
            i64::from(server),
        ],
        120_000_000u64,
    );

    // The parent reaped the twin — which had replaced its image with the command — and returned the
    // command's exit status (42).
    assert_eq!(
        r,
        vec![42],
        "the parent's wait reaped the exec'd separate command's exit status (42)"
    );
    // The separate command module wrote "EXEC" to the inherited stdout, as the child's task.
    let out = host.stdout_bytes();
    assert_eq!(
        &out, b"EXEC",
        "the exec'd separate command did real I/O through the inherited stdout"
    );
}

/// FORK.md §8.6 (increment 3b) — **run a real command end-to-end**: the capstone of the milestone.
/// `fork()` → `execve` (into a separate command) → `wait()`, all compiled C — *and* the command the
/// child becomes is the real `cat` from 3a, doing genuine file I/O through a granted `vm_fs` cap. This
/// is the full POSIX shell loop over a real program: the parent forks, the twin replaces its image with
/// `cat`, `cat` `open`/`read`/`close`s `greeting` from the shared memfs and writes `"HELLO"` to the
/// inherited stdout, and the parent reaps the twin's exit status (the byte count). The manager re-grants
/// **five** caps (fork/wait offers, stdout, cmd, and now `vm_fs`); the forked child carries `stdout` +
/// `vm_fs` into its execve grant list so the exec'd `cat` inherits the filesystem authority.
const FS_FORK_GUEST_SRC: &str = r#"
long write(long fd, void *buf, long n);
long __fork(int h, long a);
long __wait(int h, long pid);
long __vm_resolve(const char *name, long len);
long __vm_exec_module(long mod, long grants, long n, long entry, long sl);
long fork(void) { return __fork(0, 0); }
long wait_pid(long pid) { return __wait(0, pid); }
struct grant { int name_off; int name_len; int handle; int pad; };
static struct grant grecs[2];
static char stdout_name[] = "stdout";
static char cmd_name[] = "cmd";
static char fs_name[] = "fs";
static long pid;
static long status;
int main(int argc, char **argv) {
  while ((pid = fork()) < 0);
  if (pid == 0) {
    long cmd = __vm_resolve(cmd_name, 3);
    long soh = __vm_resolve(stdout_name, 6);
    long fsh = __vm_resolve(fs_name, 2);
    grecs[0].name_off = (int)(long)stdout_name;
    grecs[0].name_len = 6;
    grecs[0].handle = (int)soh;
    grecs[1].name_off = (int)(long)fs_name;
    grecs[1].name_len = 2;
    grecs[1].handle = (int)fsh;
    __vm_exec_module(cmd, (long)grecs, 2, 0, 17);
    return -1;
  }
  while ((status = wait_pid(pid)) < 0);
  return status;
}
"#;

/// The manager: like `EXECVE_MANAGER` but `main(inst, stream, guestmod, cmdmod, fscap, budget)` re-grants a
/// **5th** entry `{"fs" → fscap}` (Universal B `HostVtableWithMsg`, which auto-mints an isolated
/// child `"fs.msg"`) so the forked child can carry it into its execve grant list.
const FS_FORK_MANAGER: &str = r#"
memory 19
type 0 func (i64) -> (i64)
type 1 interface { op: 0 }
export 0 interface "fork" 1 { op: 2 }
export 1 interface "wait" 1 { op: 3 }
data 16784 "__fork"
data 16794 "stdout"
data 16804 "__wait"
data 16814 "cmd"
data 16824 "fs"
func (i32, i32, i64, i64, i32, i32, i32) -> (i64) {
block 0 (v0: i32, vstream: i32, vgmod: i64, vcmod: i64, vfs: i32, vbud: i32, vsrv: i32) {
  q0m = i64.const 17544
  i32.store q0m vsrv
  q0b = i64.const 17548
  i32.store q0b vbud
  q0p = i64.const 17536
  vs = call.cap 6 0 (i64) -> (i32) v0 (q0p)
  vz0 = i64.const 0
  vforkoff = call.cap 6 5 (i32, i64) -> (i32) v0 (vs, vz0)
  v1c = i64.const 1
  vwaitoff = call.cap 6 5 (i32, i64) -> (i32) v0 (vs, v1c)
  vcmod32 = i32.wrap_i64 vcmod
  va0 = i64.const 16640
  vnp0 = i32.const 16794
  i32.store va0 vnp0
  va1 = i64.const 16644
  vsix = i32.const 6
  i32.store va1 vsix
  va2 = i64.const 16648
  i32.store va2 vstream
  va3 = i64.const 16656
  vnp1 = i32.const 16784
  i32.store va3 vnp1
  va4 = i64.const 16660
  i32.store va4 vsix
  va5 = i64.const 16664
  i32.store va5 vforkoff
  va6 = i64.const 16672
  vnp2 = i32.const 16804
  i32.store va6 vnp2
  va7 = i64.const 16676
  i32.store va7 vsix
  va8 = i64.const 16680
  i32.store va8 vwaitoff
  va9 = i64.const 16688
  vnp3 = i32.const 16814
  i32.store va9 vnp3
  va10 = i64.const 16692
  vthree = i32.const 3
  i32.store va10 vthree
  va11 = i64.const 16696
  i32.store va11 vcmod32
  va12 = i64.const 16704
  vnp4 = i32.const 16824
  i32.store va12 vnp4
  va13 = i64.const 16708
  vtwo = i32.const 2
  i32.store va13 vtwo
  va14 = i64.const 16712
  i32.store va14 vfs
  vgm = i32.wrap_i64 vgmod
  qgm = i64.const 17672
  i32.store qgm vgm
  qgb = i64.const 17676
  i32.store qgb vbud
  vgn = i64.const 5
  qgn = i64.const 17688
  i64.store qgn vgn
  qgp = i64.const 17664
  vg = call.cap 6 0 (i64) -> (i32) v0 (qgp)
  vjg_st, vjg = call.cap 6 1 (i32) -> (i64, i64) v0 (vg)
  return vjg
  }
}
func (i64) -> (i64) {
block 0 (v0: i64) {
  br 1()
  }
block 1 () {
  vz = i32.const 0
  vn = call.cap 4294967295 9 () -> (i64) vz ()
  br 1()
  }
}
func (i64) -> (i64) {
block 0 (vx: i64) {
  vz = i32.const 0
  vzero = i64.const 0
  vt = call.cap 4294967295 10 (i64) -> (i64) vz (vzero)
  return vt
  }
}
func (i64) -> (i64) {
block 0 (vpid: i64) {
  vz = i32.const 0
  vt = call.cap 4294967295 11 (i64) -> (i64) vz (vpid)
  return vt
  }
}
"#;

#[test]
fn a_compiled_c_program_forks_execs_a_real_command_that_reads_a_file_and_waits() {
    let manager = parse_module_raw(&spawning(FS_FORK_MANAGER)).expect("parse fs-fork manager");
    verify_module(&manager).expect("verify fs-fork manager");
    let guest = parse_module_raw(&c_to_ir(FS_FORK_GUEST_SRC)).expect("parse fs-fork guest");
    verify_module(&guest).expect("verify fs-fork guest");
    let cmd = parse_module_raw(&c_to_ir(&format!("{FS_SHIM}{FS_CAT_CMD_SRC}")))
        .expect("parse fs-fork command");
    verify_module(&cmd).expect("verify fs-fork command");

    let (mut host, [stream, inst, budget, server]) = fork_host(&manager);
    let gmod = host.grant_module(&guest);
    let cmod = host.grant_module(&cmd);

    let (fs_cap, _memfs) =
        host.grant_memfs(vec![("greeting".to_string(), b"HELLO".to_vec())], vec![]);

    let r = host.run(
        &manager,
        &[
            i64::from(inst),
            i64::from(stream),
            gmod as i64,
            cmod as i64,
            i64::from(fs_cap),
            i64::from(budget),
            i64::from(server),
        ],
        120_000_000u64,
    );

    // The parent forked, the twin exec'd `cat`, and the parent reaped its exit status (5 bytes read).
    assert_eq!(
        r,
        vec![5],
        "the parent's wait reaped the forked+exec'd `cat`'s exit status (5 bytes read)"
    );
    // A real command — a different program running as the child's task — read a real file from the
    // shared memfs and echoed it through the inherited stdout.
    let out = host.stdout_bytes();
    assert_eq!(
        &out, b"HELLO",
        "the forked+exec'd `cat` read `greeting` through the inherited fs cap and wrote it to stdout"
    );
}

#[test]
fn a_compiled_c_program_forks_for_real_and_both_copies_write_through_the_shared_stream() {
    let manager = parse_module_raw(&spawning(MANAGER)).expect("parse manager");
    verify_module(&manager).expect("verify manager");
    // Parse the guest RAW so its `write`/`__fork` call.syms stay manifest imports the spawn binds.
    let guest = parse_module_raw(&c_to_ir(GUEST_SRC)).expect("parse guest");
    verify_module(&guest).expect("verify guest");

    let (mut host, [stream, inst, budget, server]) = fork_host(&manager);
    let gmod = host.grant_module(&guest);

    let r = host.run(
        &manager,
        &[
            i64::from(inst),
            i64::from(stream),
            gmod as i64,
            i64::from(budget),
            i64::from(server),
        ],
        60_000_000u64,
    );

    assert_eq!(
        r,
        vec![3],
        "the compiled guest's fork() returns the twin's pid (task id 3)"
    );

    let out = host.stdout_bytes();
    assert_eq!(
        out.len(),
        16,
        "two 8-byte writes reached the shared stdout stream"
    );
    let mut vals: Vec<i64> = out
        .chunks_exact(8)
        .map(|c| i64::from_le_bytes(c.try_into().unwrap()))
        .collect();
    vals.sort();
    assert_eq!(
        vals,
        vec![0, 3],
        "child wrote 0, parent wrote its pid (3) — a real compiled-C fork() through the shared stream"
    );
}
