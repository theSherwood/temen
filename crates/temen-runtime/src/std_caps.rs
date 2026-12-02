//! Composable capability routing ([`CapRouter`]) and built-in §3e powerbox capabilities
//! ([`StdPowerbox`]) for `temen-runtime` (`#3204`).
//!
//! Pure `#![forbid(unsafe_code)]`, wasm32/wasm64-clean, zero `temen-interp` dependency.
//! Shared across all high-level embedders (`temen-run`, `temen-capi`, `temen`, `browser/`).

use std::collections::HashMap;
use std::sync::atomic::{AtomicI64, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use temen_ir::{cap_id, errno};
use temen_kernel::{
    CapOutcome, ContextExit, ContextId, DomainControl, DomainId, GuestMem, PageProt, Trap, WaitKey,
};

use crate::powerbox::{GrantKind, InitialGrant};
use crate::{CapHandler, CapResult, RunConfig};

/// Composable [`CapHandler`] that routes capability calls by `(type_id, handle)` first, then by
/// `type_id`, and finally to an optional `fallback` handler (`#3204`).
///
/// Lets embedders combine [`StdPowerbox`], `temen-posix` (`posix` + `net`), `fs`, `exec`, and
/// custom host capabilities inside a single [`RunConfig`] without one overwriting another.
#[derive(Default)]
pub struct CapRouter {
    by_type_handle: HashMap<(u32, i32), Arc<dyn CapHandler>>,
    by_type: HashMap<u32, Arc<dyn CapHandler>>,
    fallback: Option<Arc<dyn CapHandler>>,
}

impl CapRouter {
    pub fn new() -> Self {
        Self::default()
    }

    /// Route calls matching `(type_id, handle)` to `handler`.
    pub fn route_handle(
        &mut self,
        type_id: u32,
        handle: i32,
        handler: Arc<dyn CapHandler>,
    ) -> &mut Self {
        self.by_type_handle.insert((type_id, handle), handler);
        self
    }

    /// Route all calls with `type_id` (not overridden by [`Self::route_handle`]) to `handler`.
    pub fn route_type(&mut self, type_id: u32, handler: Arc<dyn CapHandler>) -> &mut Self {
        self.by_type.insert(type_id, handler);
        self
    }

    /// Set the fallback handler for any `(type_id, handle)` not explicitly routed.
    pub fn with_fallback(&mut self, handler: Arc<dyn CapHandler>) -> &mut Self {
        self.fallback = Some(handler);
        self
    }

    fn resolve(&self, type_id: u32, handle: i32) -> Option<&Arc<dyn CapHandler>> {
        self.by_type_handle
            .get(&(type_id, handle))
            .or_else(|| self.by_type.get(&type_id))
            .or(self.fallback.as_ref())
    }
}

impl CapHandler for CapRouter {
    fn call(
        &self,
        domain: DomainId,
        ctx: ContextId,
        handle: i32,
        type_id: u32,
        op: u32,
        args: &[i64],
        mem: Option<&dyn GuestMem>,
    ) -> CapOutcome {
        match self.resolve(type_id, handle) {
            Some(h) => h.call(domain, ctx, handle, type_id, op, args, mem),
            None => CapOutcome::Trap(Trap::CapFault),
        }
    }

    fn call_ex(
        &self,
        domain: DomainId,
        ctx: ContextId,
        handle: i32,
        type_id: u32,
        op: u32,
        args: &[i64],
        mem: Option<&dyn GuestMem>,
    ) -> CapResult {
        match self.resolve(type_id, handle) {
            Some(h) => h.call_ex(domain, ctx, handle, type_id, op, args, mem),
            None => CapResult::Kernel(CapOutcome::Trap(Trap::CapFault)),
        }
    }

    fn still_waiting(&self, key: WaitKey) -> bool {
        // Any registered handler that tracks `key` keeps it pending; if none explicitly claim
        // completion, check handlers conservatively.
        for h in self.by_type_handle.values() {
            if !h.still_waiting(key) {
                return false;
            }
        }
        for h in self.by_type.values() {
            if !h.still_waiting(key) {
                return false;
            }
        }
        if let Some(ref fb) = self.fallback {
            if !fb.still_waiting(key) {
                return false;
            }
        }
        true
    }

    fn handles_external_powerbox(&self) -> bool {
        self.fallback
            .as_ref()
            .is_some_and(|fb| fb.handles_external_powerbox())
    }
}

/// Inner handle numbers used by [`StdPowerbox`] for §3e capabilities.
pub const STD_HANDLE_STDIN: i32 = 1;
pub const STD_HANDLE_STDOUT: i32 = 2;
pub const STD_HANDLE_STDERR: i32 = 3;
pub const STD_HANDLE_EXIT: i32 = 4;
pub const STD_HANDLE_CLOCK: i32 = 5;
pub const STD_HANDLE_MEMORY: i32 = 6;

type StreamTeeFn = Box<dyn Fn(&[u8]) + Send + Sync>;
type StdinSourceFn = Box<dyn FnMut() -> Option<Vec<u8>> + Send>;

struct StdState {
    stdin: Vec<u8>,
    stdin_pos: usize,
    stdin_closed: bool,
    stdin_source: Option<StdinSourceFn>,
    stdout: Vec<u8>,
    stdout_closed: bool,
    stderr: Vec<u8>,
    stderr_closed: bool,
    stdout_tee: Option<StreamTeeFn>,
    stderr_tee: Option<StreamTeeFn>,
    exit_code: Option<i32>,
    ctl: Option<DomainControl>,
}

/// Built-in §3e powerbox capabilities (`Stream` stdin/stdout/stderr, `Exit`, `Clock`,
/// `AddressSpace`) for `temen-runtime` (`#3204`).
pub struct StdPowerbox {
    state: Mutex<StdState>,
    #[cfg(not(target_family = "wasm"))]
    start: std::time::Instant,
    clock_offset_ns: AtomicU64,
    fixed_clock_ns: AtomicI64,
}

impl StdPowerbox {
    /// Construct a fresh §3e powerbox seeded with `stdin`.
    pub fn new(stdin: Vec<u8>) -> Arc<Self> {
        Arc::new(Self {
            state: Mutex::new(StdState {
                stdin,
                stdin_pos: 0,
                stdin_closed: false,
                stdin_source: None,
                stdout: Vec::new(),
                stdout_closed: false,
                stderr: Vec::new(),
                stderr_closed: false,
                stdout_tee: None,
                stderr_tee: None,
                exit_code: None,
                ctl: None,
            }),
            #[cfg(not(target_family = "wasm"))]
            start: std::time::Instant::now(),
            clock_offset_ns: AtomicU64::new(0),
            fixed_clock_ns: AtomicI64::new(-1),
        })
    }

    /// Pin `Clock.now` to a deterministic value (`>= 0`) plus [`Self::advance_clock_ns`] deltas
    /// (useful for deterministic cooperative tests and browser runs).
    pub fn set_fixed_clock_ns(&self, ns: i64) {
        self.fixed_clock_ns.store(ns, Ordering::Release);
    }

    /// Advance the virtual clock offset by `delta_ns` nanoseconds.
    pub fn advance_clock_ns(&self, delta_ns: u64) {
        self.clock_offset_ns.fetch_add(delta_ns, Ordering::AcqRel);
    }

    /// Install a lazy `stdin` refill callback invoked whenever a guest `stdin.read` exhausts the
    /// buffered bytes (e.g. `temen-run --interactive` reading one line at a time from host stdin).
    /// Returning `None` or an empty `Vec` signals EOF.
    pub fn set_stdin_source(&self, src: impl FnMut() -> Option<Vec<u8>> + Send + 'static) {
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .stdin_source = Some(Box::new(src));
    }

    /// Install a live tee callback invoked whenever guest writes to `stdout`.
    pub fn set_stdout_tee(&self, tee: impl Fn(&[u8]) + Send + Sync + 'static) {
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .stdout_tee = Some(Box::new(tee));
    }

    /// Install a live tee callback invoked whenever guest writes to `stderr`.
    pub fn set_stderr_tee(&self, tee: impl Fn(&[u8]) + Send + Sync + 'static) {
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .stderr_tee = Some(Box::new(tee));
    }

    /// Return a copy of captured `stdout` bytes.
    pub fn stdout(&self) -> Vec<u8> {
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .stdout
            .clone()
    }

    /// Take and clear captured `stdout` bytes.
    pub fn take_stdout(&self) -> Vec<u8> {
        std::mem::take(&mut self.state.lock().unwrap_or_else(|e| e.into_inner()).stdout)
    }

    /// Return a copy of captured `stderr` bytes.
    pub fn stderr(&self) -> Vec<u8> {
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .stderr
            .clone()
    }

    /// Take and clear captured `stderr` bytes.
    pub fn take_stderr(&self) -> Vec<u8> {
        std::mem::take(&mut self.state.lock().unwrap_or_else(|e| e.into_inner()).stderr)
    }

    /// Return the guest exit code if `Exit.exit(code)` was invoked.
    pub fn exit_code(&self) -> Option<i32> {
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .exit_code
    }

    /// Wire `DomainControl` capture into `cfg.on_domain_created` (chaining any existing callback)
    /// so `Exit.exit(code)` ends the domain cleanly.
    pub fn attach_domain_control(self: &Arc<Self>, cfg: &mut RunConfig) {
        let prev_cb = cfg.on_domain_created.take();
        let me_cb = Arc::clone(self);
        cfg.on_domain_created = Some(Arc::new(move |id, ctl| {
            me_cb.state.lock().unwrap_or_else(|e| e.into_inner()).ctl = Some(ctl.clone());
            if let Some(ref prev) = prev_cb {
                prev(id, ctl);
            }
        }));
    }

    /// Wire the standard §3e capability grants (`stdin`, `stdout`, `stderr`, `exit`, `clock`,
    /// `memory`), [`CapRouter`] dispatch, and `DomainControl` lifecycle hook into `cfg`,
    /// preserving any existing `cfg.caps` as fallback and chaining any existing
    /// `cfg.on_domain_created` callback.
    pub fn configure_run(self: &Arc<Self>, cfg: &mut RunConfig) {
        let grants = [
            ("stdin", cap_id::STREAM, STD_HANDLE_STDIN),
            ("stdout", cap_id::STREAM, STD_HANDLE_STDOUT),
            ("stderr", cap_id::STREAM, STD_HANDLE_STDERR),
            ("exit", cap_id::EXIT, STD_HANDLE_EXIT),
            ("clock", cap_id::CLOCK, STD_HANDLE_CLOCK),
        ];
        for (name, type_id, inner_handle) in grants {
            if !cfg.initial_grants.iter().any(|g| g.name == name) {
                cfg.initial_grants.push(InitialGrant {
                    name: name.to_string(),
                    kind: GrantKind::Host {
                        type_id,
                        inner_handle,
                    },
                });
            }
        }
        if !cfg.initial_grants.iter().any(|g| g.name == "memory") {
            cfg.initial_grants.push(InitialGrant {
                name: "memory".to_string(),
                kind: GrantKind::AddressSpace {
                    base: 0,
                    size: u64::MAX,
                },
            });
        }

        let prev_caps = Arc::clone(&cfg.caps);
        let mut router = CapRouter::new();
        let me: Arc<dyn CapHandler> = Arc::clone(self) as Arc<dyn CapHandler>;
        router.route_type(cap_id::STREAM, Arc::clone(&me));
        router.route_type(cap_id::EXIT, Arc::clone(&me));
        router.route_type(cap_id::CLOCK, Arc::clone(&me));
        router.route_type(cap_id::ADDRESS_SPACE, me);
        router.with_fallback(prev_caps);
        cfg.caps = Arc::new(router);

        self.attach_domain_control(cfg);
    }

    fn read_clock_ns(&self) -> i64 {
        let off = self.clock_offset_ns.load(Ordering::Acquire);
        let fixed = self.fixed_clock_ns.load(Ordering::Acquire);
        if fixed >= 0 {
            return fixed.saturating_add(off as i64);
        }
        #[cfg(not(target_family = "wasm"))]
        {
            let elapsed = self.start.elapsed().as_nanos().min(i64::MAX as u128) as u64;
            elapsed.saturating_add(off).min(i64::MAX as u64) as i64
        }
        #[cfg(target_family = "wasm")]
        {
            off.min(i64::MAX as u64) as i64
        }
    }
}

fn decode_page_prot(bits: i64) -> Option<PageProt> {
    match bits {
        0 => Some(PageProt::None),
        1 => Some(PageProt::Ro),
        3 => Some(PageProt::Rw),
        _ => None,
    }
}

impl CapHandler for StdPowerbox {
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
        match type_id {
            cap_id::STREAM => {
                let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
                match (handle, op) {
                    // stdin.read(ptr, len) -> n | -errno
                    (STD_HANDLE_STDIN, 0) => {
                        if st.stdin_closed {
                            return CapOutcome::Ready(vec![errno::EBADF]);
                        }
                        let Some(mem) = mem else {
                            return CapOutcome::Ready(vec![errno::EFAULT]);
                        };
                        let ptr = *args.first().unwrap_or(&0) as u64;
                        let len = (*args.get(1).unwrap_or(&0)).max(0) as usize;
                        if len == 0 {
                            return CapOutcome::Ready(vec![0]);
                        }
                        if st.stdin_pos >= st.stdin.len() {
                            if let Some(ref mut src) = st.stdin_source {
                                if let Some(more) = src() {
                                    if !more.is_empty() {
                                        st.stdin.clear();
                                        st.stdin.extend_from_slice(&more);
                                        st.stdin_pos = 0;
                                    }
                                }
                            }
                        }
                        let avail = st.stdin.len().saturating_sub(st.stdin_pos);
                        let n = len.min(avail);
                        if n == 0 {
                            return CapOutcome::Ready(vec![0]);
                        }
                        let slice = &st.stdin[st.stdin_pos..st.stdin_pos + n];
                        if mem.write_bytes(ptr, slice).is_err() {
                            return CapOutcome::Ready(vec![errno::EFAULT]);
                        }
                        st.stdin_pos += n;
                        CapOutcome::Ready(vec![n as i64])
                    }
                    // stdout/stderr write(ptr, len) -> n | -errno
                    (STD_HANDLE_STDOUT | STD_HANDLE_STDERR, 1) => {
                        let is_out = handle == STD_HANDLE_STDOUT;
                        if (is_out && st.stdout_closed) || (!is_out && st.stderr_closed) {
                            return CapOutcome::Ready(vec![errno::EBADF]);
                        }
                        let Some(mem) = mem else {
                            return CapOutcome::Ready(vec![errno::EFAULT]);
                        };
                        let ptr = *args.first().unwrap_or(&0) as u64;
                        let len = (*args.get(1).unwrap_or(&0)).max(0) as usize;
                        if len == 0 {
                            return CapOutcome::Ready(vec![0]);
                        }
                        let mut buf = vec![0u8; len];
                        if mem.read_bytes(ptr, &mut buf).is_err() {
                            return CapOutcome::Ready(vec![errno::EFAULT]);
                        }
                        if is_out {
                            st.stdout.extend_from_slice(&buf);
                            if let Some(ref tee) = st.stdout_tee {
                                tee(&buf);
                            }
                        } else {
                            st.stderr.extend_from_slice(&buf);
                            if let Some(ref tee) = st.stderr_tee {
                                tee(&buf);
                            }
                        }
                        CapOutcome::Ready(vec![len as i64])
                    }
                    // close()
                    (STD_HANDLE_STDIN, 2) => {
                        st.stdin_closed = true;
                        CapOutcome::Ready(vec![0])
                    }
                    (STD_HANDLE_STDOUT, 2) => {
                        st.stdout_closed = true;
                        CapOutcome::Ready(vec![0])
                    }
                    (STD_HANDLE_STDERR, 2) => {
                        st.stderr_closed = true;
                        CapOutcome::Ready(vec![0])
                    }
                    _ => CapOutcome::Ready(vec![errno::EBADF]),
                }
            }
            cap_id::EXIT if op == 0 => {
                let code = *args.first().unwrap_or(&0) as i32;
                let ctl = {
                    let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
                    st.exit_code = Some(code);
                    st.ctl.clone()
                };
                if let Some(ctl) = ctl {
                    ctl.end(ContextExit::Exited(code));
                }
                CapOutcome::Trap(Trap::Killed)
            }
            cap_id::CLOCK if op == 0 => CapOutcome::Ready(vec![self.read_clock_ns()]),
            cap_id::ADDRESS_SPACE => {
                let Some(mem) = mem else {
                    return CapOutcome::Ready(vec![errno::EFAULT]);
                };
                match op {
                    // map(off, len, prot) -> 0 | -errno
                    0 => {
                        let off = *args.first().unwrap_or(&0) as u64;
                        let len = *args.get(1).unwrap_or(&0) as u64;
                        let Some(prot) = decode_page_prot(*args.get(2).unwrap_or(&3)) else {
                            return CapOutcome::Ready(vec![errno::EINVAL]);
                        };
                        let Some(end) = off.checked_add(len) else {
                            return CapOutcome::Ready(vec![errno::EINVAL]);
                        };
                        if end > mem.window_size() && mem.grow(end).is_err() {
                            return CapOutcome::Ready(vec![errno::ENOMEM]);
                        }
                        if len > 0 && mem.protect(off, len, prot).is_err() {
                            return CapOutcome::Ready(vec![errno::EINVAL]);
                        }
                        CapOutcome::Ready(vec![0])
                    }
                    // unmap(off, len) -> 0 | -errno
                    1 => {
                        let off = *args.first().unwrap_or(&0) as u64;
                        let len = *args.get(1).unwrap_or(&0) as u64;
                        if len > 0 && mem.protect(off, len, PageProt::None).is_err() {
                            return CapOutcome::Ready(vec![errno::EINVAL]);
                        }
                        CapOutcome::Ready(vec![0])
                    }
                    // protect(off, len, prot) -> 0 | -errno
                    2 => {
                        let off = *args.first().unwrap_or(&0) as u64;
                        let len = *args.get(1).unwrap_or(&0) as u64;
                        let Some(prot) = decode_page_prot(*args.get(2).unwrap_or(&0)) else {
                            return CapOutcome::Ready(vec![errno::EINVAL]);
                        };
                        if len > 0 && mem.protect(off, len, prot).is_err() {
                            return CapOutcome::Ready(vec![errno::EINVAL]);
                        }
                        CapOutcome::Ready(vec![0])
                    }
                    // page_size() -> i64
                    3 => CapOutcome::Ready(vec![mem.page_size() as i64]),
                    _ => CapOutcome::Trap(Trap::CapFault),
                }
            }
            _ => CapOutcome::Trap(Trap::CapFault),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mem::BytecodeMem;
    use temen_kernel::GuestMem;

    #[test]
    fn stdin_source_refills_lazily_and_tees_stdout() {
        let pb = StdPowerbox::new(Vec::new());
        let mut lines = std::collections::VecDeque::from(vec![b"hi\n".to_vec(), b"bye\n".to_vec()]);
        pb.set_stdin_source(move || lines.pop_front());
        let teed = Arc::new(Mutex::new(Vec::new()));
        let teed_cb = Arc::clone(&teed);
        pb.set_stdout_tee(move |b| teed_cb.lock().unwrap().extend_from_slice(b));

        let mem = BytecodeMem::new(16, 16, &[]).expect("mem");
        let call = |h: i32, op: u32, ptr: u64, len: u64| {
            pb.call(
                DomainId(0),
                ContextId(0),
                h,
                cap_id::STREAM,
                op,
                &[ptr as i64, len as i64],
                Some(mem.as_ref() as &dyn GuestMem),
            )
        };

        // First read pulls "hi\n" (3 bytes).
        assert_eq!(
            call(STD_HANDLE_STDIN, 0, 32768, 16),
            CapOutcome::Ready(vec![3])
        );
        let mut buf = [0u8; 3];
        mem.read_bytes(32768, &mut buf).unwrap();
        assert_eq!(&buf, b"hi\n");

        // Echo to stdout and verify tee + capture both see it.
        assert_eq!(
            call(STD_HANDLE_STDOUT, 1, 32768, 3),
            CapOutcome::Ready(vec![3])
        );
        assert_eq!(pb.stdout(), b"hi\n");
        assert_eq!(&*teed.lock().unwrap(), b"hi\n");

        // Second read pulls "bye\n" (4 bytes), third read hits EOF (0).
        assert_eq!(
            call(STD_HANDLE_STDIN, 0, 32768, 16),
            CapOutcome::Ready(vec![4])
        );
        assert_eq!(
            call(STD_HANDLE_STDIN, 0, 32768, 16),
            CapOutcome::Ready(vec![0])
        );
    }
}
