//! The **`exec` capability** (EXEC.md): shell-out as granted, attenuated authority. One
//! interface a guest resolves by name (`"exec"`); *what a spawn is* — a real host process, a
//! scripted table entry, or a child temen domain — is the wirer's choice, invisible to the guest.
//! This module holds the real-subprocess backend ([`host_exec`]) and child-domain backend
//! ([`domain_exec`]); the deterministic [`scripted_exec`] backend and shared wire protocol live in
//! the wasm-safe `temen-exec` crate, re-exported here so `temen_run::exec::*` is one surface.
//!
//! No subprocess authority exists un-granted: without a grant, `self.resolve("exec")` is
//! negative and the guest's fallback runs. An allowlist miss is a refused op (`-EPERM`), never
//! a trap — the same failure shape as a `scripted_exec` table miss, so a guest cannot tell the
//! backends apart by how they refuse (interposition invisibility, per EXEC.md).

pub use temen_exec::*;
use temen_ir::errno::*; // the one shared negative-errno table (#905)

use crate::Descriptor;
use crate::{Backend, HostCap, Instance, Limits, Outcome, RunConfig};
use std::io::{Read, Write};
use std::process::{Command, Stdio};
use std::sync::{Arc, Mutex};
use temen_ir::Value;
use temen_kernel::{CapOutcome, CapPool, ContextId, DomainId, GuestMem, HostBuffer};
use temen_runtime::CapHandler;

/// The deterministic **scripted** backend as a [`HostCap`]: a `(argv-prefix → {stdout, stderr,
/// exit})` table, no host processes. What differential tests and wasm/browser embedders grant.
pub fn scripted_exec(table: Vec<ScriptedEntry>) -> HostCap {
    HostCap::cap_handler(0, temen_exec::scripted_exec_cap_handler(table))
}

/// Construct a native `temen-runtime` [`CapHandler`] for the real subprocess backend attenuated by
/// `allowlist` (see [`host_exec`]).
pub fn host_exec_cap_handler(allowlist: &[&str]) -> Arc<dyn CapHandler> {
    let allow: Arc<Vec<String>> = Arc::new(allowlist.iter().map(|s| s.to_string()).collect());
    Arc::new(HostExecCapHandler {
        allow,
        jobs: Mutex::new(JobTable::new(None)),
    })
}

/// The **real subprocess** backend: spawn via the host, attenuated by an explicit program
/// **allowlist** — `run`'s `argv[0]` must match an entry exactly, or the op is refused
/// (`-EPERM`). An **empty allowlist means "any program"** and is a choice the embedder must
/// spell out at the grant site. v1 is blocking one-shot: `run` feeds `stdin`, waits for exit,
/// and captures stdout/stderr; reads then drain the captured bytes. The exit code is collapsed
/// the POSIX-shell way (0-255; signal death as `128 + signo`).
pub fn host_exec(allowlist: &[&str]) -> HostCap {
    let allow: Arc<Vec<String>> = Arc::new(allowlist.iter().map(|s| s.to_string()).collect());
    HostCap::cap_handler(0, move || {
        Arc::new(HostExecCapHandler {
            allow: Arc::clone(&allow),
            jobs: Mutex::new(JobTable::new(None)),
        })
    })
}

/// One program in a [`domain_exec`] registry: the name a `run`'s `argv[0]` selects (exact
/// match — the registry *is* the attenuation, like `host_exec`'s allowlist), the instantiated
/// module to run, and the per-run [`Limits`] (a fuel bound is what makes a domain run
/// deterministic — EXEC.md).
#[derive(Clone)]
pub struct DomainProgram {
    pub name: String,
    pub instance: Arc<Instance>,
    pub limits: Limits,
}

/// The **child-domain** backend (EXEC.md's third row): a spawn is a fresh temen domain — its own
/// window, powerbox, and fuel — run to completion with the wire `stdin` seeded and both output
/// streams captured, no OS process anywhere. `argv[0]` resolves through the program registry
/// (a miss is `-EPERM`, the same refusal shape as an allowlist or table miss); the full argv
/// rides the §3e args buffer, so a `main(int, char**)` program reads it exactly as it would
/// standalone. The exit code is the child's entry result **verbatim** (`Exit(code)` or the
/// first returned value; nothing collapsed) per the contract's exit-code table; a child that
/// **traps** is a failed `run` (`-EINVAL`, probeable) — v1 does not invent an exit code for a
/// crash. Runs on `Engine::Bytecode` (deterministic under fuel). Blocking profile: v1 `run`
/// executes the child inline, exactly as `host_exec` blocks on the process.
pub fn domain_exec(programs: Vec<DomainProgram>) -> HostCap {
    domain_exec_inner(programs, None)
}

/// Like [`domain_exec`], but each spawned child additionally inherits `child_fs` — an explicitly
/// provided `fs` capability, granted to the child under the name `"fs"`. Back it with a
/// [`crate::fs::mem_fs_shared_cap`] and every phase shares **one** working filesystem, so phase N
/// writes `x.nif` and phase N+1 reads it — the faithful file-based `nifmake` hand-off (NIM.md §3c).
pub fn domain_exec_with_fs(programs: Vec<DomainProgram>, child_fs: HostCap) -> HostCap {
    domain_exec_inner(programs, Some(child_fs))
}

fn domain_exec_inner(programs: Vec<DomainProgram>, child_fs: Option<HostCap>) -> HostCap {
    let programs = Arc::new(programs);
    let child_fs = Arc::new(child_fs);
    HostCap::cap_handler(0, move || {
        Arc::new(DomainExecCapHandler {
            programs: Arc::clone(&programs),
            child_fs: Arc::clone(&child_fs),
            jobs: Mutex::new(JobTable::new(None)),
        })
    })
}

struct DomainExecCapHandler {
    programs: Arc<Vec<DomainProgram>>,
    child_fs: Arc<Option<HostCap>>,
    jobs: Mutex<JobTable>,
}

impl CapHandler for DomainExecCapHandler {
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
        let mut jobs = self.jobs.lock().unwrap_or_else(|e| e.into_inner());
        let r = if op != EXEC_RUN {
            jobs.handle(op, args, mem)
        } else {
            match run_args(args, mem) {
                Ok((argv, stdin)) => domain_dispatch_run(
                    &self.programs,
                    (*self.child_fs).as_ref(),
                    &mut jobs,
                    argv,
                    stdin,
                ),
                Err(e) => e,
            }
        };
        CapOutcome::Ready(vec![r])
    }

    fn bind_pool(&self, pool: CapPool) -> Result<(), i64> {
        self.jobs
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .bind(pool);
        Ok(())
    }
}

fn domain_dispatch_run(
    programs: &[DomainProgram],
    child_fs: Option<&HostCap>,
    jobs: &mut JobTable,
    argv: Vec<String>,
    stdin: Vec<u8>,
) -> i64 {
    let Some(p) = programs.iter().find(|p| p.name == argv[0]) else {
        return EPERM; // outside the registry: refused, not a trap
    };
    let config = RunConfig {
        limits: p.limits.clone(),
        stdin,
        memory_size_log2: None,
        args: argv.into_iter().map(String::into_bytes).collect(),
        env: Vec::new(),
        ..RunConfig::default()
    };
    let child_run = match child_fs {
        Some(fs) => p
            .instance
            .run_with_caps(Backend::Bytecode, &config, &[("fs", fs.clone())]),
        None => p.instance.run(Backend::Bytecode, &config),
    };
    match child_run {
        Ok(run) => {
            let exit = match run.outcome {
                Outcome::Exited(c) => c as i64,
                Outcome::Returned(vals) => vals.first().map_or(0, |v| match v {
                    Value::I64(x) => *x,
                    Value::I32(x) => *x as i64,
                    _ => 0,
                }),
            };
            match (jobs.output_of(&run.stdout), jobs.output_of(&run.stderr)) {
                (Ok(stdout), Ok(stderr)) => jobs.push(Job {
                    stdout,
                    stderr,
                    out_pos: 0,
                    err_pos: 0,
                    exit,
                }),
                _ => ENOMEM,
            }
        }
        Err(_) => EINVAL, // the child trapped / ran out of fuel: a failed run, probeable
    }
}

struct HostExecCapHandler {
    allow: Arc<Vec<String>>,
    jobs: Mutex<JobTable>,
}

impl CapHandler for HostExecCapHandler {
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
        let mut jobs = self.jobs.lock().unwrap_or_else(|e| e.into_inner());
        let r = if op != EXEC_RUN {
            jobs.handle(op, args, mem)
        } else {
            match run_args(args, mem) {
                Ok((argv, stdin)) => host_dispatch_run(&self.allow, &mut jobs, argv, stdin),
                Err(e) => e,
            }
        };
        CapOutcome::Ready(vec![r])
    }

    fn bind_pool(&self, pool: CapPool) -> Result<(), i64> {
        self.jobs
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .bind(pool);
        Ok(())
    }
}

fn host_dispatch_run(
    allow: &[String],
    jobs: &mut JobTable,
    argv: Vec<String>,
    stdin: Vec<u8>,
) -> i64 {
    if !allow.is_empty() && !allow.iter().any(|a| a == &argv[0]) {
        return EPERM; // outside the allowlist: refused, not a trap
    }
    match spawn_blocking(&argv, &stdin, jobs) {
        Ok(job) => jobs.push(job),
        Err(e) => e,
    }
}

/// Read `from` to its end into `into`: `false`, having stopped, once `into`'s payer has no room for
/// more (#2306). A read error ends the stream, as its end would.
fn drain(from: Option<impl Read>, into: &mut HostBuffer) -> bool {
    let Some(mut from) = from else {
        return true;
    };
    let mut piece = [0u8; 8192];
    loop {
        match from.read(&mut piece) {
            Ok(0) => return true,
            Ok(n) if !into.push(&piece[..n]) => return false,
            Ok(_) => {}
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => {}
            Err(_) => return true,
        }
    }
}

/// Run `argv` to completion with `stdin` fed to it; capture both output streams and collapse
/// the wait status the POSIX-shell way. #2306: the output is charged as it arrives to the payer of
/// `jobs`, and a child that writes more than it has room for is killed and its run refused
/// (`-ENOMEM`).
fn spawn_blocking(argv: &[String], stdin: &[u8], jobs: &JobTable) -> Result<Job, i64> {
    // #2306 — the three pipes to the child are this process's descriptors while it runs.
    let _held = [
        Descriptor::take()?,
        Descriptor::take()?,
        Descriptor::take()?,
    ];
    let mut child = Command::new(&argv[0])
        .args(&argv[1..])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|_| ENOENT)?;
    let (mut stdout, mut stderr) = (jobs.output(), jobs.output());
    let si = child.stdin.take();
    let so = child.stdout.take();
    let se = child.stderr.take();
    let (out_fits, err_fits) = std::thread::scope(|s| {
        let writer = s.spawn(move || {
            if let Some(mut si) = si {
                let _ = si.write_all(stdin);
            }
        });
        let err_reader = s.spawn(|| drain(se, &mut stderr));
        let out_fits = drain(so, &mut stdout);
        if !out_fits {
            let _ = child.kill();
        }
        let err_fits = err_reader.join().unwrap_or(false);
        if !err_fits {
            let _ = child.kill();
        }
        let _ = writer.join();
        (out_fits, err_fits)
    });
    let status = child.wait().map_err(|_| EINVAL)?;
    if !(out_fits && err_fits) {
        return Err(ENOMEM);
    }
    let exit = {
        #[cfg(unix)]
        {
            use std::os::unix::process::ExitStatusExt;
            match (status.code(), status.signal()) {
                (Some(c), _) => (c & 0xff) as i64,
                (None, Some(sig)) => 128 + sig as i64,
                (None, None) => EINVAL,
            }
        }
        #[cfg(not(unix))]
        {
            status.code().map_or(EINVAL, |c| c as i64)
        }
    };
    Ok(Job {
        stdout,
        stderr,
        out_pos: 0,
        err_pos: 0,
        exit,
    })
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;

    /// Regression for `#2902`: feeding stdin larger than the OS pipe buffer (64 KiB on Linux) to a
    /// filter that echoes it back to stdout must drive stdin, stdout, and stderr concurrently
    /// instead of deadlocking on a full pipe.
    #[test]
    fn spawn_blocking_large_stdin_and_stdout_does_not_deadlock() {
        let jobs = JobTable::new(None);
        let payload: Vec<u8> = (0..(256 * 1024)).map(|i| b'a' + (i % 26) as u8).collect();
        let job = spawn_blocking(&["cat".to_string()], &payload, &jobs)
            .expect("cat with 256 KiB stdin/stdout must complete without deadlock");
        assert_eq!(job.exit, 0);
        assert_eq!(job.stdout.len(), payload.len());
        assert_eq!(&job.stdout[..], payload.as_slice());
        assert!(job.stderr.is_empty());
    }
}
