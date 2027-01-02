//! **Deterministic `exec` capability backend + the shared exec-cap wire protocol.**
//!
//! This crate holds the wasm-safe half of the subprocess capability (EXEC.md, `#2962`): the grouped
//! interface shape (`EXEC_IFACE_DESC` / [`exec_iface_ops`]), the region-backed wire protocol, the
//! shared [`ExecCapHandler`] dispatcher, and the deterministic **scripted** backend
//! ([`scripted_exec_cap_handler`]) — a `(argv-prefix → {stdout, stderr, exit})` table, no processes
//! at all. It depends only on `temen-ir`, `temen-kernel`, and `temen-runtime`, so it builds for
//! **wasm**. `temen-run` keeps the real subprocess `host_exec` and child-domain `domain_exec`
//! backends (`crates/temen-run/src/exec.rs`) and wraps these handlers in its `HostCap`; it
//! re-exports this crate so `temen_run::exec::*` is one surface.
//!
//! ## Universal B protocol (`#2962`)
//!
//! `exec` is a **grouped interface** bound by op name (`run`, `read_out`, `read_err`, `status`,
//! `close`). Bulk payloads (`argv`, `stdin`, captured `stdout`/`stderr`) ride a companion
//! `SharedRegion` granted alongside the interface under **`<slot>.msg`** (e.g. `"exec.msg"`,
//! default size [`EXEC_MSG_SIZE`]). Every op takes offsets into that message region instead of
//! guest window pointers, so a guest client speaks the exact same ABI whether `<slot>` is served
//! by `host_exec`, `scripted_exec`, `domain_exec`, or a guest domain. Every servicer copies the
//! input range out of the region **once** before parsing so concurrent caller writes cannot cause
//! TOCTOU bugs.

#![forbid(unsafe_code)]

use std::sync::{Arc, Mutex};
use temen_ir::errno::*;
use temen_ir::{FuncType, ValType};
use temen_kernel::{
    CapOutcome, CapPool, ContextId, DomainId, GuestMem, HostBuffer, HostCharge, SharedBacking,
    TABLE_ENTRY,
};
use temen_runtime::CapHandler;

/// `run(off, argv_len, stdin_len) -> job | -errno` — spawn with `argv` at `[off, off + argv_len)`
/// (NUL-separated UTF-8 bytes, `argv[0]` the program) and `stdin` immediately after at
/// `[off + argv_len, off + argv_len + stdin_len)` inside `<slot>.msg`. v1 runs the job to
/// completion before returning. A program the capability does not permit (allowlist miss /
/// no table entry) is `-EPERM`; a payload larger than `<slot>.msg` is `-E2BIG`.
pub const EXEC_RUN: u32 = 0;
/// `read_out(job, off, cap) -> n | 0 = EOF | -errno` — copy up to `cap` bytes of the job's stdout
/// into `<slot>.msg` starting at `off`.
pub const EXEC_READ_OUT: u32 = 1;
/// `read_err(job, off, cap) -> n | 0 = EOF | -errno` — same for stderr.
pub const EXEC_READ_ERR: u32 = 2;
/// `status(job) -> exit code | -errno` — the job's exit code (POSIX-shell collapse on the
/// host backend: 0-255, signal death as 128+signo; verbatim on scripted/domain backends).
pub const EXEC_STATUS: u32 = 3;
/// `close(job) -> 0 | -errno` — release the job handle.
pub const EXEC_CLOSE: u32 = 4;

/// Default byte length of the companion `<slot>.msg` `SharedRegion` minted for a host `exec`
/// grant (64 KiB: page-aligned across 4 KiB, 16 KiB, and 64 KiB host page sizes).
pub const EXEC_MSG_SIZE: u64 = 64 * 1024;

/// Interface descriptor for LLVM/C/Rust guests (`TEMEN_INTERFACE(exec, EXEC_IFACE_DESC)`).
pub const EXEC_IFACE_DESC: &str = "exec { \
    run: (i64, i64, i64) -> (i64); \
    read_out: (i64, i64, i64) -> (i64); \
    read_err: (i64, i64, i64) -> (i64); \
    status: (i64) -> (i64); \
    close: (i64) -> (i64) \
}";

/// Structural `(op_name, FuncType)` list for the `exec` grouped interface in canonical op-index
/// order (`EXEC_RUN`..=`EXEC_CLOSE`).
pub fn exec_iface_ops() -> Vec<(String, FuncType)> {
    let i3_1 = FuncType {
        params: vec![ValType::I64, ValType::I64, ValType::I64],
        results: vec![ValType::I64],
    };
    let i1_1 = FuncType {
        params: vec![ValType::I64],
        results: vec![ValType::I64],
    };
    vec![
        ("run".into(), i3_1.clone()),
        ("read_out".into(), i3_1.clone()),
        ("read_err".into(), i3_1),
        ("status".into(), i1_1.clone()),
        ("close".into(), i1_1),
    ]
}

/// Parse the wire `argv` from an already-copied byte slice: NUL-separated byte strings, no
/// trailing NUL required, each a non-empty UTF-8 token. `argv[0]` is the program. Empty argv or a
/// non-UTF-8 token is `-EINVAL`.
pub fn parse_argv(bytes: &[u8]) -> Result<Vec<String>, i64> {
    if bytes.is_empty() {
        return Err(EINVAL);
    }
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

/// Decode `run(off, argv_len, stdin_len)` from `region`, copying `[off, off + argv_len + stdin_len)`
/// out of shared memory **once** before parsing so concurrent caller mutations cannot race parsing
/// (`#2962` copy-once rule).
///
/// - Negative `off`/`stdin_len` or `argv_len <= 0` → `-EINVAL`
/// - `argv_len + stdin_len > region.len()` → `-E2BIG`
/// - `off + argv_len + stdin_len > region.len()` (or backing read fault) → `-EFAULT`
pub fn read_run_args(
    region: &dyn SharedBacking,
    args: &[i64],
) -> Result<(Vec<String>, Vec<u8>), i64> {
    let (&off, &argv_len, &stdin_len) = match (args.first(), args.get(1), args.get(2)) {
        (Some(a), Some(b), Some(c)) => (a, b, c),
        _ => return Err(EINVAL),
    };
    if off < 0 || argv_len <= 0 || stdin_len < 0 {
        return Err(EINVAL);
    }
    let argv_u = argv_len as u64;
    let stdin_u = stdin_len as u64;
    let total = argv_u.checked_add(stdin_u).ok_or(E2BIG)?;
    let rlen = region.len();
    if total > rlen {
        return Err(E2BIG);
    }
    let off_u = off as u64;
    if off_u.checked_add(total).is_none_or(|end| end > rlen) {
        return Err(EFAULT);
    }
    let total_usize = usize::try_from(total).map_err(|_| E2BIG)?;
    let mut buf = vec![0u8; total_usize];
    if !region.try_read_into(off_u, &mut buf) {
        return Err(EFAULT);
    }
    let stdin = buf.split_off(argv_len as usize);
    let argv = parse_argv(&buf)?;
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
/// All host backends (`scripted_exec`, `host_exec`, `domain_exec`) route their non-`run` ops
/// through this, so read/status/close semantics are backend-identical by construction.
pub struct JobTable {
    jobs: temen_ir::handles::Table<Job>,
    /// `#2306` — the jobs the guest holds, a [`TABLE_ENTRY`] each, charged with their output to
    /// the domain the capability was granted to.
    slots: HostCharge,
}

impl JobTable {
    /// An empty table whose jobs and outputs are charged to `payer` (or untracked if `None`).
    pub fn new(payer: Option<CapPool>) -> JobTable {
        JobTable {
            jobs: temen_ir::handles::Table::new(),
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

    /// Install a completed job, returning its generational handle: `-ENOMEM`, the job dropped,
    /// when the payer has no room for another or the handle table is full (`#2906`).
    pub fn push(&mut self, job: Job) -> i64 {
        let prev = self.slots.bytes();
        if !self.slots.resize(prev + TABLE_ENTRY) {
            return ENOMEM;
        }
        match self.jobs.issue(job) {
            Ok(h) => i64::from(h),
            Err(_) => {
                self.slots.resize(prev);
                ENOMEM
            }
        }
    }

    /// Dispatch a non-`run` op (`read_out`/`read_err`/`status`/`close`) against `region`.
    pub fn handle(&mut self, op: u32, args: &[i64], region: &dyn SharedBacking) -> i64 {
        let handle = match args.first().and_then(|&j| i32::try_from(j).ok()) {
            Some(h) => h,
            None => return EBADF,
        };
        let slot = match self.jobs.name(handle) {
            temen_ir::handles::Named::Live(slot) => slot,
            temen_ir::handles::Named::Spent | temen_ir::handles::Named::Forged => return EBADF,
        };
        let Some(job) = self.jobs.get_mut(slot) else {
            return EBADF;
        };
        match op {
            EXEC_READ_OUT | EXEC_READ_ERR => {
                let (&off, &cap) = match (args.get(1), args.get(2)) {
                    (Some(o), Some(c)) if *o >= 0 && *c >= 0 => (o, c),
                    _ => return EINVAL,
                };
                let off_u = off as u64;
                let rlen = region.len();
                if off_u > rlen {
                    return EFAULT;
                }
                let (buf, pos) = if op == EXEC_READ_OUT {
                    (&job.stdout, &mut job.out_pos)
                } else {
                    (&job.stderr, &mut job.err_pos)
                };
                let n = (buf.len() - *pos).min(cap as usize);
                if n == 0 {
                    return 0; // EOF
                }
                if off_u.checked_add(n as u64).is_none_or(|end| end > rlen) {
                    return EFAULT;
                }
                if !region.try_write_from(off_u, &buf[*pos..*pos + n]) {
                    return EFAULT;
                }
                *pos += n;
                n as i64
            }
            EXEC_STATUS => job.exit,
            EXEC_CLOSE => {
                self.jobs.retire(slot);
                self.slots.resize(self.slots.bytes() - TABLE_ENTRY);
                0
            }
            _ => EINVAL,
        }
    }
}

/// Unified [`CapHandler`] shared by every host `exec` backend (`scripted_exec`, `host_exec`,
/// `domain_exec` — Invariant 15). Never inspects guest linear memory (`GuestMem`); all payload I/O
/// goes strictly through the companion `<slot>.msg` `SharedRegion`.
pub struct ExecCapHandler<F> {
    region: Arc<dyn SharedBacking>,
    jobs: Mutex<JobTable>,
    run: F,
}

impl<F> ExecCapHandler<F>
where
    F: Fn(&mut JobTable, Vec<String>, Vec<u8>) -> i64 + Send + Sync + 'static,
{
    pub fn new(region: Arc<dyn SharedBacking>, run: F) -> Self {
        Self {
            region,
            jobs: Mutex::new(JobTable::new(None)),
            run,
        }
    }
}

impl<F> ExecCapHandler<F>
where
    F: Fn(&mut JobTable, Vec<String>, Vec<u8>) -> i64 + Send + Sync + 'static,
{
    fn invoke(&self, op: u32, args: &[i64]) -> i64 {
        let mut jobs = self.jobs.lock().unwrap_or_else(|e| e.into_inner());
        if op != EXEC_RUN {
            jobs.handle(op, args, self.region.as_ref())
        } else {
            match read_run_args(self.region.as_ref(), args) {
                Ok((argv, stdin)) => (self.run)(&mut jobs, argv, stdin),
                Err(e) => e,
            }
        }
    }
}

impl<F> CapHandler for ExecCapHandler<F>
where
    F: Fn(&mut JobTable, Vec<String>, Vec<u8>) -> i64 + Send + Sync + 'static,
{
    fn call(
        &self,
        _domain: DomainId,
        _ctx: ContextId,
        _handle: i32,
        _type_id: u32,
        op: u32,
        args: &[i64],
        _mem: Option<&dyn GuestMem>,
    ) -> CapOutcome {
        CapOutcome::Ready(vec![self.invoke(op, args)])
    }

    fn call_ex(
        &self,
        _domain: DomainId,
        _ctx: ContextId,
        _handle: i32,
        _type_id: u32,
        op: u32,
        args: &[i64],
        _mem: Option<&dyn GuestMem>,
    ) -> temen_runtime::CapResult {
        temen_runtime::CapResult::ready1(self.invoke(op, args))
    }

    fn handler_parks(&self, _handle: i32, _type_id: u32) -> temen_runtime::OpParks {
        temen_runtime::OpParks::Never
    }

    fn bind_pool(&self, pool: CapPool) -> Result<(), i64> {
        self.jobs
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .bind(pool);
        Ok(())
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

/// Native `temen-runtime` [`CapHandler`] for the deterministic **scripted** backend (EXEC.md):
/// `run` matches the wire argv against `table` (longest matching argv-prefix wins) and yields that
/// entry's `{stdout, stderr, exit}` — no host process is ever created.
pub fn scripted_exec_cap_handler(
    table: Arc<Vec<ScriptedEntry>>,
    region: Arc<dyn SharedBacking>,
) -> Arc<dyn CapHandler> {
    Arc::new(ExecCapHandler::new(region, move |jobs, argv, _stdin| {
        let hit = table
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
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use temen_kernel::MemSpaceId;

    struct VecRegion(Mutex<Vec<u8>>);

    impl VecRegion {
        fn new(len: usize) -> Arc<Self> {
            Arc::new(Self(Mutex::new(vec![0u8; len])))
        }
        fn write(&self, off: usize, data: &[u8]) {
            let mut g = self.0.lock().unwrap();
            g[off..off + data.len()].copy_from_slice(data);
        }
        fn read(&self, off: usize, len: usize) -> Vec<u8> {
            let g = self.0.lock().unwrap();
            g[off..off + len].to_vec()
        }
    }

    impl SharedBacking for VecRegion {
        fn region_id(&self) -> u64 {
            1
        }
        fn mem_space(&self) -> MemSpaceId {
            MemSpaceId(1)
        }
        fn len(&self) -> u64 {
            self.0.lock().unwrap().len() as u64
        }
        fn read_into(&self, off: u64, out: &mut [u8]) {
            let g = self.0.lock().unwrap();
            let s = off as usize;
            let e = (s + out.len()).min(g.len());
            if s < g.len() {
                out[..e - s].copy_from_slice(&g[s..e]);
            }
        }
        fn write_from(&self, off: u64, src: &[u8]) {
            let mut g = self.0.lock().unwrap();
            let s = off as usize;
            let e = (s + src.len()).min(g.len());
            if s < g.len() {
                g[s..e].copy_from_slice(&src[..e - s]);
            }
        }
        fn atomic_load(&self, _off: u64, _width: u32) -> u64 {
            unimplemented!()
        }
        fn atomic_store(&self, _off: u64, _width: u32, _val: u64) {
            unimplemented!()
        }
        fn atomic_rmw(&self, _off: u64, _width: u32, _op: u8, _val: u64) -> u64 {
            unimplemented!()
        }
        fn atomic_cmpxchg(&self, _off: u64, _width: u32, _expected: u64, _desired: u64) -> u64 {
            unimplemented!()
        }
    }

    fn call(h: &Arc<dyn CapHandler>, op: u32, args: &[i64]) -> i64 {
        match h.call(DomainId(0), ContextId(0), 0, 0, op, args, None) {
            CapOutcome::Ready(v) => v[0],
            other => panic!("unexpected CapOutcome: {other:?}"),
        }
    }

    #[test]
    fn region_protocol_roundtrip_and_bounds() {
        let reg = VecRegion::new(16);
        let table = Arc::new(vec![ScriptedEntry {
            argv_prefix: vec!["echo".into(), "hi".into()],
            stdout: b"hello world".to_vec(),
            stderr: b"warn".to_vec(),
            exit: 7,
        }]);
        let h = scripted_exec_cap_handler(table, reg.clone());

        // Payload larger than region -> -E2BIG.
        assert_eq!(call(&h, EXEC_RUN, &[0, 10, 7]), E2BIG);
        // Offset + total past end of region -> -EFAULT.
        assert_eq!(call(&h, EXEC_RUN, &[12, 7, 0]), EFAULT);
        // Invalid args -> -EINVAL.
        assert_eq!(call(&h, EXEC_RUN, &[-1, 4, 0]), EINVAL);
        assert_eq!(call(&h, EXEC_RUN, &[0, 0, 0]), EINVAL);
        assert_eq!(call(&h, EXEC_RUN, &[0, 4, -1]), EINVAL);

        // Valid run: argv = "echo\0hi" (7 bytes) at off 2, stdin = "xy" (2 bytes) immediately after.
        reg.write(2, b"echo\0hixy");
        let job = call(&h, EXEC_RUN, &[2, 7, 2]);
        assert!(job >= 0, "expected job handle, got {job}");

        // Out-of-bounds read_out -> -EFAULT, cursor does not advance.
        assert_eq!(call(&h, EXEC_READ_OUT, &[job, 12, 6]), EFAULT);
        assert_eq!(call(&h, EXEC_READ_OUT, &[job, 17, 1]), EFAULT);

        // Chunked read_out + EOF.
        assert_eq!(call(&h, EXEC_READ_OUT, &[job, 0, 5]), 5);
        assert_eq!(reg.read(0, 5), b"hello");
        assert_eq!(call(&h, EXEC_READ_OUT, &[job, 5, 10]), 6);
        assert_eq!(reg.read(5, 6), b" world");
        assert_eq!(call(&h, EXEC_READ_OUT, &[job, 0, 10]), 0);

        // read_err, status, close.
        assert_eq!(call(&h, EXEC_READ_ERR, &[job, 0, 8]), 4);
        assert_eq!(reg.read(0, 4), b"warn");
        assert_eq!(call(&h, EXEC_STATUS, &[job]), 7);
        assert_eq!(call(&h, EXEC_CLOSE, &[job]), 0);
        assert_eq!(call(&h, EXEC_STATUS, &[job]), EBADF);
    }

    #[test]
    fn job_handles_are_generational_2906() {
        let reg = VecRegion::new(32);
        let table = Arc::new(vec![
            ScriptedEntry {
                argv_prefix: vec!["one".into()],
                stdout: b"first".to_vec(),
                stderr: Vec::new(),
                exit: 11,
            },
            ScriptedEntry {
                argv_prefix: vec!["two".into()],
                stdout: b"second".to_vec(),
                stderr: Vec::new(),
                exit: 22,
            },
        ]);
        let h = scripted_exec_cap_handler(table, reg.clone());

        reg.write(0, b"one");
        let j1 = call(&h, EXEC_RUN, &[0, 3, 0]);
        assert!(j1 > 0);
        assert_eq!(call(&h, EXEC_STATUS, &[j1]), 11);
        assert_eq!(call(&h, EXEC_CLOSE, &[j1]), 0);

        // Reuse the freed slot with a second job: handle must differ and j1 must stay EBADF.
        reg.write(0, b"two");
        let j2 = call(&h, EXEC_RUN, &[0, 3, 0]);
        assert!(j2 > 0);
        assert_ne!(j1, j2, "reused slot must carry a fresh generation");
        assert_eq!(call(&h, EXEC_STATUS, &[j1]), EBADF);
        assert_eq!(call(&h, EXEC_READ_OUT, &[j1, 0, 8]), EBADF);
        // Double-closing j1 must NOT close j2.
        assert_eq!(call(&h, EXEC_CLOSE, &[j1]), EBADF);
        assert_eq!(call(&h, EXEC_STATUS, &[j2]), 22);
        assert_eq!(call(&h, EXEC_READ_OUT, &[j2, 0, 8]), 6);
        assert_eq!(reg.read(0, 6), b"second");
        assert_eq!(call(&h, EXEC_CLOSE, &[j2]), 0);
        assert_eq!(call(&h, EXEC_STATUS, &[j2]), EBADF);
    }

    #[test]
    fn iface_ops_match_op_indices() {
        let ops = exec_iface_ops();
        assert_eq!(ops.len(), 5);
        assert_eq!(ops[EXEC_RUN as usize].0, "run");
        assert_eq!(ops[EXEC_READ_OUT as usize].0, "read_out");
        assert_eq!(ops[EXEC_READ_ERR as usize].0, "read_err");
        assert_eq!(ops[EXEC_STATUS as usize].0, "status");
        assert_eq!(ops[EXEC_CLOSE as usize].0, "close");
    }
}
