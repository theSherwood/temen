//! **Deterministic `exec` capability backend + the shared exec-cap wire protocol.**
//!
//! This crate holds the wasm-safe half of the subprocess capability (EXEC.md): the op-code /
//! argv / errno protocol every backend speaks, and the deterministic **scripted** backend
//! (`scripted_exec_cap_handler`) — a `(argv-prefix → {stdout, stderr, exit})` table, no processes
//! at all. It depends only on `temen-kernel` / `temen-runtime` (`CapHandler` / `GuestMem`), so it
//! builds for **wasm**. `temen-run` keeps the real subprocess `host_exec` backend
//! (`crates/temen-run/src/exec.rs`) and wraps these handlers in its `HostCap`; it re-exports this
//! crate so `temen_run::exec::*` is one surface.
//!
//! One interface, wirer-chosen backend (EXEC.md): a guest resolves `"exec"` by name and cannot
//! tell which backend serves it — the interposition-invisibility property the capability model
//! guarantees. v1 is **blocking one-shot**: `run` executes to completion with the given stdin;
//! `read_out`/`read_err` drain the captured output in chunks; `status` reports the exit code.
//! The contract *reserves* streaming (a future backend may yield output before exit) — guests
//! must not depend on output being complete before `status` returns 0-EOF reads.

#![forbid(unsafe_code)]

use std::sync::{Arc, Mutex};
use temen_ir::errno::*;
use temen_kernel::{
    CapOutcome, CapPool, ContextId, DomainId, GuestMem, HostBuffer, HostCharge, TABLE_ENTRY,
};
use temen_runtime::CapHandler;

/// `run(argv_ptr, argv_len, stdin_ptr, stdin_len) -> job | -errno` — spawn with `argv`
/// (NUL-separated bytes, `argv[0]` the program) and `stdin` fed to it; v1 runs the job to
/// completion before returning. A program the capability does not permit (allowlist miss /
/// no table entry) is `-EPERM` — a refused op, never a trap.
pub const EXEC_RUN: u32 = 0;
/// `read_out(job, buf_ptr, buf_cap) -> n | 0 = EOF | -errno` — copy the next chunk of the
/// job's stdout into the guest buffer.
pub const EXEC_READ_OUT: u32 = 1;
/// `read_err(job, buf_ptr, buf_cap) -> n | 0 = EOF | -errno` — same for stderr.
pub const EXEC_READ_ERR: u32 = 2;
/// `status(job) -> exit code | -errno` — the job's exit code (POSIX-shell collapse on the
/// host backend: 0-255, signal death as 128+signo; verbatim on scripted/domain backends).
pub const EXEC_STATUS: u32 = 3;
/// `close(job) -> 0 | -errno` — release the job handle.
pub const EXEC_CLOSE: u32 = 4;

fn read_slice(mem: &dyn GuestMem, ptr: u64, len: u64) -> Option<Vec<u8>> {
    mem.read_vec(ptr, len).ok()
}

/// Parse the wire `argv`: NUL-separated byte strings, no trailing NUL required, each a
/// non-empty UTF-8 token. `argv[0]` is the program. Empty argv or a non-UTF-8 token is
/// `-EINVAL`; an unreadable buffer is `-EFAULT`.
pub fn read_argv(mem: Option<&dyn GuestMem>, ptr: i64, len: i64) -> Result<Vec<String>, i64> {
    let mem = mem.ok_or(EFAULT)?;
    if !(1..=65536).contains(&len) || ptr < 0 {
        return Err(EINVAL);
    }
    let bytes = read_slice(mem, ptr as u64, len as u64).ok_or(EFAULT)?;
    let argv: Vec<String> = bytes
        .split(|&b| b == 0)
        .filter(|t| !t.is_empty())
        .map(|t| String::from_utf8(t.to_vec()).map_err(|_| EINVAL))
        .collect::<Result<_, i64>>()?;
    if argv.is_empty() {
        return Err(EINVAL);
    }
    Ok(argv)
}

/// Read a guest byte buffer (`stdin` payload); `len == 0` is an empty stdin, not an error.
pub fn read_bytes(mem: Option<&dyn GuestMem>, ptr: i64, len: i64) -> Result<Vec<u8>, i64> {
    if len == 0 {
        return Ok(Vec::new());
    }
    let mem = mem.ok_or(EFAULT)?;
    if len < 0 || ptr < 0 {
        return Err(EINVAL);
    }
    read_slice(mem, ptr as u64, len as u64).ok_or(EFAULT)
}

/// Decode `run`'s `(argv_ptr, argv_len, stdin_ptr, stdin_len)` into `(argv, stdin_bytes)` —
/// shared by every exec backend so the wire shape cannot drift.
pub fn run_args(args: &[i64], mem: Option<&dyn GuestMem>) -> Result<(Vec<String>, Vec<u8>), i64> {
    let (&ap, &al, &sp, &sl) = match (args.first(), args.get(1), args.get(2), args.get(3)) {
        (Some(a), Some(b), Some(c), Some(d)) => (a, b, c, d),
        _ => return Err(EINVAL),
    };
    let argv = read_argv(mem, ap, al)?;
    let stdin = read_bytes(mem, sp, sl)?;
    Ok((argv, stdin))
}

/// One completed job: captured output with read cursors + the exit code. v1 jobs are complete
/// at creation (`run` is synchronous-to-completion), so reads only ever drain buffers. Its output
/// is charged to the table's payer until the job is closed (`#2306`, [`JobTable::output`]).
pub struct Job {
    pub stdout: HostBuffer,
    pub stderr: HostBuffer,
    pub out_pos: usize,
    pub err_pos: usize,
    pub exit: i64,
}

/// Shared per-grant job table + op dispatch: everything except *how a job is produced*.
/// Both backends (`scripted_exec` here, `host_exec` / `domain_exec` in `temen-run`) route their
/// non-`run` ops through this, so read/status/close semantics are backend-identical by construction.
pub struct JobTable {
    jobs: Vec<Option<Job>>,
    /// `#2306` — the jobs the guest holds, a [`TABLE_ENTRY`] each, charged with their output to
    /// the domain the capability was granted to.
    slots: HostCharge,
}

impl JobTable {
    /// An empty table whose jobs and outputs are charged to `payer` (or untracked if `None`).
    pub fn new(payer: Option<CapPool>) -> JobTable {
        JobTable {
            jobs: Vec::new(),
            slots: HostCharge::new(payer),
        }
    }

    /// Bind an unbound table to `payer` so subsequent jobs and outputs are charged against
    /// `Budget.mem`. No-op if already bound.
    pub fn bind(&mut self, payer: CapPool) {
        if self.slots.payer().is_none() {
            let cur = self.slots.bytes();
            let mut next = HostCharge::new(Some(payer));
            if cur > 0 {
                let _ = next.resize(cur);
            }
            self.slots = next;
        }
    }

    /// An empty buffer for a job's output, charged to the table's payer as it fills.
    pub fn output(&self) -> HostBuffer {
        HostBuffer::new(self.slots.payer().cloned())
    }

    /// A job's output holding `bytes`: `-ENOMEM` when the payer has no room for them.
    pub fn output_of(&self, bytes: &[u8]) -> Result<HostBuffer, i64> {
        let mut out = self.output();
        if out.push(bytes) {
            Ok(out)
        } else {
            Err(ENOMEM)
        }
    }

    /// Install a completed job, returning its handle: `-ENOMEM`, the job dropped, when the payer
    /// has no room for another.
    pub fn push(&mut self, job: Job) -> i64 {
        if !self.slots.resize(self.slots.bytes() + TABLE_ENTRY) {
            return ENOMEM;
        }
        match self.jobs.iter().position(Option::is_none) {
            Some(i) => {
                self.jobs[i] = Some(job);
                i as i64
            }
            None => {
                self.jobs.push(Some(job));
                (self.jobs.len() - 1) as i64
            }
        }
    }

    /// Dispatch a non-`run` op (`read_out`/`read_err`/`status`/`close`) over `GuestMem`.
    pub fn handle(&mut self, op: u32, args: &[i64], mem: Option<&dyn GuestMem>) -> i64 {
        let job_idx = match args.first() {
            Some(&j) if j >= 0 && (j as usize) < self.jobs.len() => j as usize,
            _ => return EBADF,
        };
        let Some(job) = self.jobs[job_idx].as_mut() else {
            return EBADF;
        };
        match op {
            EXEC_READ_OUT | EXEC_READ_ERR => {
                let (&ptr, &cap) = match (args.get(1), args.get(2)) {
                    (Some(p), Some(c)) if *p >= 0 && *c >= 0 => (p, c),
                    _ => return EINVAL,
                };
                let (buf, pos) = if op == EXEC_READ_OUT {
                    (&job.stdout, &mut job.out_pos)
                } else {
                    (&job.stderr, &mut job.err_pos)
                };
                let n = (buf.len() - *pos).min(cap as usize);
                if n == 0 {
                    return 0; // EOF
                }
                let Some(mem) = mem else { return EFAULT };
                if mem.write_bytes(ptr as u64, &buf[*pos..*pos + n]).is_err() {
                    return EFAULT;
                }
                *pos += n;
                n as i64
            }
            EXEC_STATUS => job.exit,
            EXEC_CLOSE => {
                self.jobs[job_idx] = None;
                self.slots.resize(self.slots.bytes() - TABLE_ENTRY);
                0
            }
            _ => EINVAL,
        }
    }
}

/// One scripted entry: an argv **prefix** and the result any matching `run` yields.
#[derive(Clone)]
pub struct ScriptedEntry {
    pub argv_prefix: Vec<String>,
    pub stdout: Vec<u8>,
    pub stderr: Vec<u8>,
    pub exit: i64,
}

struct ScriptedExecCap {
    table: Arc<Vec<ScriptedEntry>>,
    jobs: Mutex<JobTable>,
}

impl CapHandler for ScriptedExecCap {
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
        let ret = if op != EXEC_RUN {
            jobs.handle(op, args, mem)
        } else {
            match run_args(args, mem) {
                Ok((argv, _stdin)) => {
                    let hit = self
                        .table
                        .iter()
                        .filter(|e| argv.starts_with(&e.argv_prefix))
                        .max_by_key(|e| e.argv_prefix.len());
                    match hit {
                        None => EPERM,
                        Some(e) => match (jobs.output_of(&e.stdout), jobs.output_of(&e.stderr)) {
                            (Ok(stdout), Ok(stderr)) => jobs.push(Job {
                                stdout,
                                stderr,
                                out_pos: 0,
                                err_pos: 0,
                                exit: e.exit,
                            }),
                            _ => ENOMEM,
                        },
                    }
                }
                Err(e) => e,
            }
        };
        CapOutcome::Ready(vec![ret])
    }

    fn bind_pool(&self, pool: CapPool) -> Result<(), i64> {
        self.jobs
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .bind(pool);
        Ok(())
    }
}

/// Native `temen-runtime` [`CapHandler`] factory for the deterministic **scripted** backend
/// (EXEC.md): `run` matches the wire argv against the table (longest matching argv-prefix wins)
/// and yields that entry's `{stdout, stderr, exit}` — no host process is ever created.
pub fn scripted_exec_cap_handler(
    table: Vec<ScriptedEntry>,
) -> impl Fn() -> Arc<dyn CapHandler> + Send + Sync + 'static {
    let table = Arc::new(table);
    move || {
        Arc::new(ScriptedExecCap {
            table: Arc::clone(&table),
            jobs: Mutex::new(JobTable::new(None)),
        }) as Arc<dyn CapHandler>
    }
}
