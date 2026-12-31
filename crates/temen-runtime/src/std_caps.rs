//! Composable capability routing ([`CapRouter`]) and built-in §3e powerbox capabilities
//! ([`StdPowerbox`]) for `temen-runtime` (`#3204`).
//!
//! Pure `#![forbid(unsafe_code)]`, wasm32/wasm64-clean, zero `temen-interp` dependency.
//! Shared across all high-level embedders (`temen-run`, `temen-capi`, `temen`, `browser/`).

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicI64, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use temen_ir::{cap_id, errno};
use temen_kernel::{
    CapOutcome, ContextExit, ContextId, DomainControl, DomainId, GuestMem, PageProt, Trap,
    WaitIndex, WaitKey, WaitableId, WakeReason,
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

    #[inline]
    fn resolve(&self, type_id: u32, handle: i32) -> Option<&Arc<dyn CapHandler>> {
        if !self.by_type_handle.is_empty() {
            if let Some(h) = self.by_type_handle.get(&(type_id, handle)) {
                return Some(h);
            }
        }
        if !self.by_type.is_empty() {
            if let Some(h) = self.by_type.get(&type_id) {
                return Some(h);
            }
        }
        self.fallback.as_ref()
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

    fn supports_call_fast(&self) -> bool {
        self.by_type_handle.values().any(|h| h.supports_call_fast())
            || self.by_type.values().any(|h| h.supports_call_fast())
            || self
                .fallback
                .as_ref()
                .is_some_and(|h| h.supports_call_fast())
    }

    #[inline]
    fn call_fast(&self, handle: i32, type_id: u32, op: u32, a0: i64, a1: i64) -> Option<i64> {
        self.resolve(type_id, handle)?
            .call_fast(handle, type_id, op, a0, a1)
    }

    #[inline]
    fn direct_scalar_fn(&self, handle: i32, type_id: u32, op: u32) -> Option<fn(i64, i64) -> i64> {
        self.resolve(type_id, handle)?
            .direct_scalar_fn(handle, type_id, op)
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

    fn has_in_flight_for_domain(&self, domain: DomainId) -> bool {
        self.by_type_handle
            .values()
            .any(|h| h.has_in_flight_for_domain(domain))
            || self
                .by_type
                .values()
                .any(|h| h.has_in_flight_for_domain(domain))
            || self
                .fallback
                .as_ref()
                .is_some_and(|fb| fb.has_in_flight_for_domain(domain))
    }

    fn handles_external_powerbox(&self) -> bool {
        self.fallback
            .as_ref()
            .is_some_and(|fb| fb.handles_external_powerbox())
    }

    fn check_durable(&self) -> Result<(), &'static str> {
        let mut seen = std::collections::HashSet::new();
        for h in self
            .by_type_handle
            .values()
            .chain(self.by_type.values())
            .chain(self.fallback.iter())
        {
            if seen.insert(Arc::as_ptr(h) as *const () as usize) {
                h.check_durable()?;
            }
        }
        Ok(())
    }

    fn snapshot_host_caps(&self) -> Vec<(String, Vec<u8>)> {
        let mut seen = std::collections::HashSet::new();
        let mut out = Vec::new();
        for h in self
            .by_type_handle
            .values()
            .chain(self.by_type.values())
            .chain(self.fallback.iter())
        {
            if seen.insert(Arc::as_ptr(h) as *const () as usize) {
                out.extend(h.snapshot_host_caps());
            }
        }
        out
    }

    fn restore_host_caps(&self, caps: &[(String, Vec<u8>)]) -> Result<(), &'static str> {
        let mut seen = std::collections::HashSet::new();
        for h in self
            .by_type_handle
            .values()
            .chain(self.by_type.values())
            .chain(self.fallback.iter())
        {
            if seen.insert(Arc::as_ptr(h) as *const () as usize) {
                h.restore_host_caps(caps)?;
            }
        }
        Ok(())
    }

    fn reexec_on_replay(&self, handle: i32, type_id: u32, op: u32) -> bool {
        self.resolve(type_id, handle)
            .is_some_and(|h| h.reexec_on_replay(handle, type_id, op))
    }

    fn on_exec_commit(&self, remap_pairs: &[(i32, i32)]) {
        for h in self.by_type_handle.values() {
            h.on_exec_commit(remap_pairs);
        }
        for h in self.by_type.values() {
            h.on_exec_commit(remap_pairs);
        }
        if let Some(ref fb) = self.fallback {
            fb.on_exec_commit(remap_pairs);
        }
    }

    fn bind_pool(&self, pool: temen_kernel::CapPool) -> Result<(), i64> {
        let mut seen = Vec::new();
        for h in self
            .by_type_handle
            .values()
            .chain(self.by_type.values())
            .chain(self.fallback.iter())
        {
            let key = Arc::as_ptr(h) as *const () as usize;
            if !seen.contains(&key) {
                seen.push(key);
                h.bind_pool(pool.clone())?;
            }
        }
        Ok(())
    }

    fn bind_control(&self, domain: DomainId, ctl: temen_kernel::DomainControl) {
        let mut seen = Vec::new();
        for h in self
            .by_type_handle
            .values()
            .chain(self.by_type.values())
            .chain(self.fallback.iter())
        {
            let key = Arc::as_ptr(h) as *const () as usize;
            if !seen.contains(&key) {
                seen.push(key);
                h.bind_control(domain, ctl.clone());
            }
        }
    }

    fn handler_parks(&self, handle: i32, type_id: u32) -> crate::OpParks {
        self.resolve(type_id, handle)
            .map_or(crate::OpParks::Never, |h| h.handler_parks(handle, type_id))
    }

    fn import_parks(&self, handle: i32, type_id: u32, name: &str) -> Option<crate::OpParks> {
        self.resolve(type_id, handle)
            .and_then(|h| h.import_parks(handle, type_id, name))
    }

    fn cap_op_parks(&self, type_id: u32, op: u32) -> Option<crate::OpParks> {
        let mut acc: Option<crate::OpParks> = None;
        for (&(tid, _), h) in &self.by_type_handle {
            if tid == type_id {
                let p = h
                    .cap_op_parks(type_id, op)
                    .unwrap_or_else(|| h.host_procs_park());
                acc = Some(acc.map_or(p, |a| a.join(p)));
            }
        }
        if let Some(h) = self.by_type.get(&type_id) {
            let p = h
                .cap_op_parks(type_id, op)
                .unwrap_or_else(|| h.host_procs_park());
            acc = Some(acc.map_or(p, |a| a.join(p)));
        }
        if let Some(fb) = &self.fallback {
            if let Some(p) = fb.cap_op_parks(type_id, op) {
                acc = Some(acc.map_or(p, |a| a.join(p)));
            }
        }
        acc
    }

    fn host_procs_park(&self) -> crate::OpParks {
        let mut acc = crate::OpParks::Never;
        for (&(tid, _), h) in &self.by_type_handle {
            if temen_ir::is_non_builtin_iface(tid) {
                acc = acc.join(h.host_procs_park());
            }
        }
        for (&tid, h) in &self.by_type {
            if temen_ir::is_non_builtin_iface(tid) {
                acc = acc.join(h.host_procs_park());
            }
        }
        if let Some(ref fb) = self.fallback {
            acc = acc.join(fb.host_procs_park());
        }
        acc
    }

    fn stdin_blocking(&self) -> bool {
        if let Some(h) = self.resolve(temen_ir::cap_id::STREAM, STD_HANDLE_STDIN) {
            if h.stdin_blocking() {
                return true;
            }
        }
        self.fallback.as_ref().is_some_and(|fb| fb.stdin_blocking())
    }
}

/// Inner handle numbers used by [`StdPowerbox`] for §3e capabilities.
pub const STD_HANDLE_STDIN: i32 = 1;
pub const STD_HANDLE_STDOUT: i32 = 2;
pub const STD_HANDLE_STDERR: i32 = 3;
pub const STD_HANDLE_EXIT: i32 = 4;
pub const STD_HANDLE_CLOCK: i32 = 5;
pub const STD_HANDLE_MEMORY: i32 = 6;

/// Distinct waitable namespace for `StdPowerbox` / `DeclaredCapHub` parks (disjoint from
/// `temen-posix`'s `1 << 48` and `temen-runtime` internal `1 << 62`).
static NEXT_STD_WAITABLE: AtomicU64 = AtomicU64::new(1u64 << 50);

fn alloc_std_waitable() -> WaitableId {
    WaitableId(NEXT_STD_WAITABLE.fetch_add(1, Ordering::Relaxed))
}

/// Captured stream state of a [`StdPowerbox`] for deterministic debugger checkpoint / rewind.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StdStreamSnapshot {
    pub stdin_pos: usize,
    pub stdin_read_cursor: usize,
    pub stdin_closed: bool,
    pub stdout: Vec<u8>,
    pub stdout_closed: bool,
    pub stderr: Vec<u8>,
    pub stderr_closed: bool,
    pub exit_code: Option<i32>,
}

type StreamTeeFn = Box<dyn Fn(&[u8]) + Send + Sync>;
type StdinSourceFn = Box<dyn FnMut() -> Option<Vec<u8>> + Send>;

struct StdState {
    stdin: Vec<u8>,
    stdin_pos: usize,
    stdin_read_history: Vec<usize>,
    stdin_read_cursor: usize,
    stdin_closed: bool,
    stdin_blocking: bool,
    stdin_parked: bool,
    stdin_source: Option<StdinSourceFn>,
    stdout: temen_kernel::HostBuffer,
    stdout_closed: bool,
    stderr: temen_kernel::HostBuffer,
    stderr_closed: bool,
    pool: Option<temen_kernel::CapPool>,
    stdout_tee: Option<StreamTeeFn>,
    stderr_tee: Option<StreamTeeFn>,
    exit_code: Option<i32>,
    root_domain: Option<DomainId>,
    ctl: Option<DomainControl>,
}

/// Built-in §3e powerbox capabilities (`Stream` stdin/stdout/stderr, `Exit`, `Clock`,
/// `AddressSpace`) for `temen-runtime` (`#3204`).
pub struct StdPowerbox {
    state: Mutex<StdState>,
    stdin_waitable: WaitableId,
    #[cfg(not(target_family = "wasm"))]
    start: std::time::Instant,
    clock_offset_ns: AtomicU64,
    fixed_clock_ns: AtomicI64,
    clock_step_ns: AtomicU64,
    clock_pinned: AtomicBool,
    virtual_clock: std::sync::OnceLock<Arc<crate::powerbox::VirtualClock>>,
}

impl StdPowerbox {
    /// Construct a fresh §3e powerbox seeded with `stdin`.
    pub fn new(stdin: Vec<u8>) -> Arc<Self> {
        Arc::new(Self {
            state: Mutex::new(StdState {
                stdin,
                stdin_pos: 0,
                stdin_read_history: Vec::new(),
                stdin_read_cursor: 0,
                stdin_closed: false,
                stdin_blocking: false,
                stdin_parked: false,
                stdin_source: None,
                stdout: temen_kernel::HostBuffer::new(None),
                stdout_closed: false,
                stderr: temen_kernel::HostBuffer::new(None),
                stderr_closed: false,
                pool: None,
                stdout_tee: None,
                stderr_tee: None,
                exit_code: None,
                root_domain: None,
                ctl: None,
            }),
            stdin_waitable: alloc_std_waitable(),
            #[cfg(not(target_family = "wasm"))]
            start: std::time::Instant::now(),
            clock_offset_ns: AtomicU64::new(0),
            fixed_clock_ns: AtomicI64::new(0),
            clock_step_ns: AtomicU64::new(0),
            clock_pinned: AtomicBool::new(false),
            virtual_clock: std::sync::OnceLock::new(),
        })
    }

    /// Arm blocking stdin (DAP W4): when `on`, a `stdin.read` on an empty buffer parks on
    /// [`Self::stdin_waitable`] instead of returning `0` (EOF) until [`Self::provide_stdin`] feeds
    /// bytes.
    pub fn set_stdin_blocking(&self, on: bool) {
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .stdin_blocking = on;
    }

    /// The [`WaitableId`] used when blocking `stdin.read` parks.
    pub fn stdin_waitable(&self) -> WaitableId {
        self.stdin_waitable
    }

    /// Returns `true` if a guest is currently parked waiting for [`Self::provide_stdin`].
    pub fn is_stdin_parked(&self) -> bool {
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .stdin_parked
    }

    /// Append bytes to `stdin` and wake any waiter parked on [`Self::stdin_waitable`].
    pub fn provide_stdin(&self, bytes: &[u8], waits: Option<&WaitIndex>) {
        {
            let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            st.stdin.extend_from_slice(bytes);
            if !bytes.is_empty() {
                st.stdin_parked = false;
            }
        }
        if !bytes.is_empty() {
            if let Some(w) = waits {
                w.notify(
                    WaitKey::Object(self.stdin_waitable),
                    u32::MAX,
                    WakeReason::Ready,
                );
            }
        }
    }

    /// End blocking `stdin` (signal EOF to any current or future reader) and wake parked readers.
    pub fn end_stdin(&self, waits: Option<&WaitIndex>) {
        {
            let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            st.stdin_blocking = false;
            st.stdin_parked = false;
        }
        if let Some(w) = waits {
            w.notify(
                WaitKey::Object(self.stdin_waitable),
                u32::MAX,
                WakeReason::Ready,
            );
        }
    }

    /// Snapshot captured stream outputs and `stdin` cursor for debugger checkpoints.
    pub fn snapshot_streams(&self) -> StdStreamSnapshot {
        let st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        StdStreamSnapshot {
            stdin_pos: st.stdin_pos,
            stdin_read_cursor: st.stdin_read_cursor,
            stdin_closed: st.stdin_closed,
            stdout: st.stdout.to_vec(),
            stdout_closed: st.stdout_closed,
            stderr: st.stderr.to_vec(),
            stderr_closed: st.stderr_closed,
            exit_code: st.exit_code,
        }
    }

    /// Restore captured stream outputs and `stdin` cursor from a debugger checkpoint.
    pub fn restore_streams(&self, snap: &StdStreamSnapshot) {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        st.stdin_pos = snap.stdin_pos.min(st.stdin.len());
        st.stdin_read_cursor = snap.stdin_read_cursor.min(st.stdin_read_history.len());
        st.stdin_closed = snap.stdin_closed;
        st.stdin_parked = false;
        st.stdout.restore(snap.stdout.clone());
        st.stdout_closed = snap.stdout_closed;
        st.stderr.restore(snap.stderr.clone());
        st.stderr_closed = snap.stderr_closed;
        st.exit_code = snap.exit_code;
    }

    /// Pin `Clock.now` to a deterministic value plus [`Self::advance_clock_ns`] deltas
    /// (useful for deterministic cooperative tests and browser runs).
    pub fn set_fixed_clock_ns(&self, ns: i64) {
        self.fixed_clock_ns.store(ns, Ordering::Release);
        self.clock_step_ns.store(0, Ordering::Release);
        self.clock_pinned.store(true, Ordering::Release);
    }

    /// Pin `Clock.now` to a deterministic sequence starting at `start_ns` (any `i64`, wrapping on
    /// overflow) and advancing by `step_ns` after each read (matching `temen-interp::Host`).
    pub fn set_stepping_clock_ns(&self, start_ns: i64, step_ns: u64) {
        self.clock_offset_ns.store(0, Ordering::Release);
        self.fixed_clock_ns.store(start_ns, Ordering::Release);
        self.clock_step_ns.store(step_ns, Ordering::Release);
        self.clock_pinned.store(true, Ordering::Release);
    }

    /// Attach an injectable [`crate::powerbox::VirtualClock`] so guest `Clock.now` reads stay in
    /// lockstep with virtual timer deadlines (`#3381`).
    pub fn set_virtual_clock(&self, vc: Arc<crate::powerbox::VirtualClock>) {
        let _ = self.virtual_clock.set(vc);
    }

    /// Read the current deterministic clock value without advancing it.
    pub fn current_clock_ns(&self) -> i64 {
        if let Some(vc) = self.virtual_clock.get() {
            return vc.now_ns().min(i64::MAX as u64) as i64;
        }
        let off = self.clock_offset_ns.load(Ordering::Acquire);
        if self.clock_pinned.load(Ordering::Acquire) {
            let fixed = self.fixed_clock_ns.load(Ordering::Acquire);
            return fixed.wrapping_add(off as i64);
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

    /// Advance the virtual clock offset by `delta_ns` nanoseconds.
    pub fn advance_clock_ns(&self, delta_ns: u64) {
        self.clock_offset_ns.fetch_add(delta_ns, Ordering::AcqRel);
    }

    /// Install a lazy `stdin` refill callback invoked whenever a guest `stdin.read` exhausts the
    /// buffered bytes (e.g. `temen-run --interactive` reading one line at a time from host stdin).
    /// Returning `Some(Vec::new())` signals EOF (`0`); returning `None` means "nothing yet"
    /// (`-EAGAIN`, `#2019`).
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
            .to_vec()
    }

    /// Take and clear captured `stdout` bytes.
    pub fn take_stdout(&self) -> Vec<u8> {
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .stdout
            .take()
    }

    /// Return a copy of captured `stderr` bytes.
    pub fn stderr(&self) -> Vec<u8> {
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .stderr
            .to_vec()
    }

    /// Take and clear captured `stderr` bytes.
    pub fn take_stderr(&self) -> Vec<u8> {
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .stderr
            .take()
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
            {
                let mut st = me_cb.state.lock().unwrap_or_else(|e| e.into_inner());
                st.root_domain = Some(id);
                st.ctl = Some(ctl.clone());
            }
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
        if !cfg
            .grant_aliases
            .iter()
            .any(|(alias, _)| alias == "addrspace")
        {
            cfg.grant_aliases
                .push(("addrspace".to_string(), "memory".to_string()));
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
        if let Some(vc) = self.virtual_clock.get() {
            return vc.now_ns().min(i64::MAX as u64) as i64;
        }
        let step = self.clock_step_ns.load(Ordering::Acquire);
        let off = if step != 0 {
            self.clock_offset_ns.fetch_add(step, Ordering::AcqRel)
        } else {
            self.clock_offset_ns.load(Ordering::Acquire)
        };
        if self.clock_pinned.load(Ordering::Acquire) {
            let fixed = self.fixed_clock_ns.load(Ordering::Acquire);
            return fixed.wrapping_add(off as i64);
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
        domain: DomainId,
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
                        if args.len() < 2 {
                            return CapOutcome::Trap(Trap::Malformed);
                        }
                        if st.stdin_closed {
                            return CapOutcome::Ready(vec![errno::EBADF]);
                        }
                        let Some(mem) = mem else {
                            return CapOutcome::Ready(vec![errno::EFAULT]);
                        };
                        let ptr = args[0] as u64;
                        let len = args[1].max(0) as usize;
                        if len == 0 {
                            return CapOutcome::Ready(vec![0]);
                        }
                        if st.stdin_pos >= st.stdin.len() {
                            if let Some(ref mut src) = st.stdin_source {
                                match src() {
                                    Some(more) => {
                                        if !more.is_empty() {
                                            st.stdin.clear();
                                            st.stdin.extend_from_slice(&more);
                                            st.stdin_pos = 0;
                                        }
                                    }
                                    None => {
                                        return CapOutcome::Ready(vec![errno::EAGAIN]);
                                    }
                                }
                            }
                        }
                        let avail = st.stdin.len().saturating_sub(st.stdin_pos);
                        let cap_len = if st.stdin_read_cursor < st.stdin_read_history.len() {
                            st.stdin_read_history[st.stdin_read_cursor]
                        } else {
                            len
                        };
                        let n = len.min(avail).min(cap_len);
                        if n == 0 {
                            if st.stdin_blocking {
                                st.stdin_parked = true;
                                return CapOutcome::Park {
                                    key: WaitKey::Object(self.stdin_waitable),
                                    deadline: None,
                                    interruptible: true,
                                };
                            }
                            return CapOutcome::Ready(vec![0]);
                        }
                        st.stdin_parked = false;
                        let slice = &st.stdin[st.stdin_pos..st.stdin_pos + n];
                        if mem.write_bytes(ptr, slice).is_err() {
                            return CapOutcome::Ready(vec![errno::EFAULT]);
                        }
                        st.stdin_pos += n;
                        if st.stdin_read_cursor < st.stdin_read_history.len() {
                            st.stdin_read_cursor += 1;
                        } else {
                            st.stdin_read_history.push(n);
                            st.stdin_read_cursor = st.stdin_read_history.len();
                        }
                        CapOutcome::Ready(vec![n as i64])
                    }
                    // stdout/stderr write(ptr, len) -> n | -errno
                    (STD_HANDLE_STDOUT | STD_HANDLE_STDERR, 1) => {
                        if args.len() < 2 {
                            return CapOutcome::Trap(Trap::Malformed);
                        }
                        let is_out = handle == STD_HANDLE_STDOUT;
                        if (is_out && st.stdout_closed) || (!is_out && st.stderr_closed) {
                            return CapOutcome::Ready(vec![errno::EBADF]);
                        }
                        let Some(mem) = mem else {
                            return CapOutcome::Ready(vec![errno::EFAULT]);
                        };
                        let ptr = args[0] as u64;
                        let len_u64 = args[1] as u64;
                        if len_u64 == 0 {
                            return CapOutcome::Ready(vec![0]);
                        }
                        if ptr
                            .checked_add(len_u64)
                            .is_none_or(|end| end > mem.reserved_size())
                        {
                            return CapOutcome::Ready(vec![errno::EFAULT]);
                        }
                        let len = len_u64 as usize;
                        let st = &mut *st;
                        let (target, tee) = if is_out {
                            (&mut st.stdout, &st.stdout_tee)
                        } else {
                            (&mut st.stderr, &st.stderr_tee)
                        };
                        let old_len = target.len();
                        let Some(new_len) = (old_len as u64).checked_add(len_u64) else {
                            return CapOutcome::Ready(vec![errno::ENOMEM]);
                        };
                        if !target.resize(new_len) {
                            return CapOutcome::Ready(vec![errno::ENOMEM]);
                        }
                        const CHUNK: usize = 64 * 1024;
                        let mut off = 0usize;
                        while off < len {
                            let step = (len - off).min(CHUNK);
                            if mem
                                .read_bytes(
                                    ptr + off as u64,
                                    &mut target[old_len + off..old_len + off + step],
                                )
                                .is_err()
                            {
                                let _ = target.resize(old_len as u64);
                                return CapOutcome::Ready(vec![errno::EFAULT]);
                            }
                            off += step;
                        }
                        if let Some(ref tee) = tee {
                            tee(&target[old_len..]);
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
                    (STD_HANDLE_STDIN, 1) | (STD_HANDLE_STDOUT | STD_HANDLE_STDERR, 0) => {
                        CapOutcome::Ready(vec![errno::EINVAL])
                    }
                    (STD_HANDLE_STDIN | STD_HANDLE_STDOUT | STD_HANDLE_STDERR, _) => {
                        CapOutcome::Ready(vec![errno::EBADF])
                    }
                    _ => CapOutcome::Trap(Trap::CapFault),
                }
            }
            cap_id::EXIT if op == 0 => {
                let Some(&raw_code) = args.first() else {
                    return CapOutcome::Trap(Trap::Malformed);
                };
                let code = raw_code as i32;
                let ctl = {
                    let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
                    if st.root_domain.is_none() || st.root_domain == Some(domain) {
                        st.exit_code = Some(code);
                        st.ctl.clone()
                    } else {
                        return CapOutcome::Trap(Trap::Exit(code));
                    }
                };
                if let Some(ctl) = ctl {
                    ctl.end(ContextExit::Exited(code));
                }
                CapOutcome::Trap(Trap::Killed)
            }
            cap_id::CLOCK => CapOutcome::Ready(vec![self.read_clock_ns()]),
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
                    // map_any(len, align, prot) -> +off | -errno (#3443)
                    5 => {
                        let len_i64 = *args.first().unwrap_or(&0);
                        let align_i64 = *args.get(1).unwrap_or(&0);
                        if len_i64 <= 0 || align_i64 < 0 {
                            return CapOutcome::Ready(vec![errno::EINVAL]);
                        }
                        let Some(prot) = decode_page_prot(*args.get(2).unwrap_or(&3)) else {
                            return CapOutcome::Ready(vec![errno::EINVAL]);
                        };
                        match mem.map_anon_any(
                            0,
                            mem.reserved_size(),
                            len_i64 as u64,
                            align_i64 as u64,
                            prot,
                        ) {
                            Ok(addr) => CapOutcome::Ready(vec![addr as i64]),
                            Err(e) => CapOutcome::Ready(vec![e]),
                        }
                    }
                    _ => CapOutcome::Trap(Trap::CapFault),
                }
            }
            _ => CapOutcome::Trap(Trap::CapFault),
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
        if type_id == cap_id::CLOCK {
            if op != 0 || handle != STD_HANDLE_CLOCK {
                return CapResult::Kernel(CapOutcome::Trap(Trap::CapFault));
            }
            return CapResult::ready1(self.read_clock_ns());
        }
        CapResult::Kernel(self.call(domain, ctx, handle, type_id, op, args, mem))
    }

    #[inline]
    fn supports_call_fast(&self) -> bool {
        true
    }

    #[inline]
    fn call_fast(&self, handle: i32, type_id: u32, op: u32, _a0: i64, _a1: i64) -> Option<i64> {
        if type_id == cap_id::CLOCK && op == 0 && handle == STD_HANDLE_CLOCK {
            return Some(self.read_clock_ns());
        }
        None
    }

    fn still_waiting(&self, key: WaitKey) -> bool {
        if key == WaitKey::Object(self.stdin_waitable) {
            let st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            return st.stdin_pos >= st.stdin.len() && !st.stdin_closed && st.stdin_blocking;
        }
        true
    }

    fn reexec_on_replay(&self, _handle: i32, type_id: u32, _op: u32) -> bool {
        type_id != cap_id::CLOCK
    }

    fn stdin_blocking(&self) -> bool {
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .stdin_blocking
    }

    fn bind_pool(&self, pool: temen_kernel::CapPool) -> Result<(), i64> {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if st.pool.is_none() {
            st.stdout.bind(&pool);
            st.stderr.bind(&pool);
            st.pool = Some(pool);
        }
        Ok(())
    }
}

/// One in-flight host-completed capability request parked via [`DeclaredCapHub`] (DAP `hostCaps`
/// `#1366`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DeclaredCapRequest {
    pub id: u64,
    pub name: String,
    pub op: u32,
    pub args: Vec<i64>,
    pub waitable: WaitableId,
}

type CallerKey = (DomainId, ContextId, i32, u32);

#[derive(Default)]
struct DeclaredCapState {
    next_id: u64,
    pending: HashMap<u64, (CallerKey, DeclaredCapRequest)>,
    announced: std::collections::VecDeque<u64>,
    active_by_caller: HashMap<CallerKey, u64>,
    completed: HashMap<CallerKey, i64>,
    /// Waitables answered by `provide_cap` so `still_waiting` vetoes only its own completed keys
    /// and never interferes with sibling handlers (e.g. `StdPowerbox::stdin_waitable`) in `CapRouter`.
    completed_waitables: std::collections::HashSet<WaitableId>,
    /// Delivered answers in completion order so rewinding via `seek` / `undo_to` and re-running
    /// forward replays previously answered calls without re-parking (`#1366`).
    history: Vec<i64>,
    replay_cursor: usize,
    on_announce: Option<Arc<dyn Fn() + Send + Sync>>,
}

/// Session-scoped hub for DAP declared host-completed capabilities (`hostCaps`, `#1366`):
/// each registered capability parks the calling guest on a unique [`WaitableId`], surfaces
/// `(id, name, op, args)` to the debugger, and resumes once [`Self::provide_cap`] supplies the
/// answer.
#[derive(Default)]
pub struct DeclaredCapHub {
    state: Mutex<DeclaredCapState>,
}

impl DeclaredCapHub {
    pub fn new() -> Arc<Self> {
        Arc::new(Self::default())
    }

    /// Register a notification callback fired whenever a new capability call is parked (used by
    /// [`crate::ParallelRun`] to wake the pump thread immediately).
    pub(crate) fn set_on_announce(&self, cb: Arc<dyn Fn() + Send + Sync>) {
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .on_announce = Some(cb);
    }

    /// True if any newly parked request `id` is queued for announcement.
    pub fn has_announced(&self) -> bool {
        let st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        st.announced.iter().any(|id| st.pending.contains_key(id))
    }

    /// Build a [`CapHandler`] for declared host capability `name`.
    pub fn handler(self: &Arc<Self>, name: impl Into<String>) -> Arc<dyn CapHandler> {
        Arc::new(DeclaredCapHandler {
            hub: Arc::clone(self),
            name: name.into(),
        })
    }

    /// Pop the next newly parked request `id` not yet surfaced to [`crate::CoopPump`].
    pub fn take_announced(&self) -> Option<u64> {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        while let Some(id) = st.announced.pop_front() {
            if st.pending.contains_key(&id) {
                return Some(id);
            }
        }
        None
    }

    /// Return the first outstanding parked request, if any (ordered by lowest request `id`).
    pub fn pending_request(&self) -> Option<DeclaredCapRequest> {
        let st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        st.pending
            .values()
            .min_by_key(|(_, req)| req.id)
            .map(|(_, req)| req.clone())
    }

    /// Look up an outstanding parked request by `id`.
    pub fn get(&self, id: u64) -> Option<DeclaredCapRequest> {
        let st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        st.pending.get(&id).map(|(_, req)| req.clone())
    }

    /// True if any declared host-completed capability request is currently awaiting an answer.
    pub fn has_pending(&self) -> bool {
        let st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        !st.pending.is_empty()
    }

    /// Discard any pending/announced requests (e.g. after a declined leaf offer re-opens cleanly).
    pub fn clear_pending(&self) {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        st.pending.clear();
        st.announced.clear();
        st.active_by_caller.clear();
        st.completed.clear();
        st.completed_waitables.clear();
    }

    /// Look up an outstanding parked request by its `WaitKey`.
    pub fn by_wait_key(&self, key: WaitKey) -> Option<DeclaredCapRequest> {
        let WaitKey::Object(wid) = key else {
            return None;
        };
        let st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        st.pending
            .values()
            .find(|(_, req)| req.waitable == wid)
            .map(|(_, req)| req.clone())
    }

    /// Capture the current replay cursor for a debugger checkpoint (`add_extra_state_hook`).
    pub fn snapshot_cursor(&self) -> usize {
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .replay_cursor
    }

    /// Restore the replay cursor at a debugger checkpoint while preserving recorded `history`.
    pub fn restore_cursor(&self, cursor: usize) {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        st.replay_cursor = cursor.min(st.history.len());
        st.pending.clear();
        st.announced.clear();
        st.active_by_caller.clear();
        st.completed.clear();
        st.completed_waitables.clear();
    }

    /// Answer an outstanding parked capability call `id` with `value` and wake its waiter.
    pub fn provide_cap(&self, id: u64, value: i64, waits: Option<&WaitIndex>) -> bool {
        let req = {
            let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            let Some((caller, req)) = st.pending.remove(&id) else {
                return false;
            };
            st.active_by_caller.remove(&caller);
            st.completed_waitables.insert(req.waitable);
            st.completed.insert(caller, value);
            req
        };
        if let Some(w) = waits {
            w.notify(WaitKey::Object(req.waitable), u32::MAX, WakeReason::Ready);
        }
        true
    }
}

struct DeclaredCapHandler {
    hub: Arc<DeclaredCapHub>,
    name: String,
}

impl CapHandler for DeclaredCapHandler {
    fn call(
        &self,
        domain: DomainId,
        ctx: ContextId,
        handle: i32,
        _type_id: u32,
        op: u32,
        args: &[i64],
        _mem: Option<&dyn GuestMem>,
    ) -> CapOutcome {
        let caller = (domain, ctx, handle, op);
        let (waitable, notify) = {
            let mut st = self.hub.state.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(val) = st.completed.remove(&caller) {
                st.history.push(val);
                st.replay_cursor = st.history.len();
                return CapOutcome::Ready(vec![val]);
            }
            if st.replay_cursor < st.history.len() {
                let val = st.history[st.replay_cursor];
                st.replay_cursor += 1;
                return CapOutcome::Ready(vec![val]);
            }
            if let Some(&id) = st.active_by_caller.get(&caller) {
                (st.pending[&id].1.waitable, None)
            } else {
                st.next_id += 1;
                let id = st.next_id;
                let waitable = alloc_std_waitable();
                let req = DeclaredCapRequest {
                    id,
                    name: self.name.clone(),
                    op,
                    args: args.to_vec(),
                    waitable,
                };
                st.pending.insert(id, (caller, req));
                st.announced.push_back(id);
                st.active_by_caller.insert(caller, id);
                (waitable, st.on_announce.clone())
            }
        };
        if let Some(cb) = notify {
            cb();
        }
        CapOutcome::Park {
            key: WaitKey::Object(waitable),
            deadline: None,
            interruptible: true,
        }
    }

    fn still_waiting(&self, key: WaitKey) -> bool {
        let WaitKey::Object(wid) = key else {
            return true;
        };
        let st = self.hub.state.lock().unwrap_or_else(|e| e.into_inner());
        !st.completed_waitables.contains(&wid)
    }

    fn reexec_on_replay(&self, _handle: i32, _type_id: u32, _op: u32) -> bool {
        // Replay via `CapTape` so both the park-to-wake turn span and the taped scalar result
        // replay identically without re-invoking the live host (`#2558`).
        false
    }

    fn handler_parks(&self, _handle: i32, _type_id: u32) -> crate::OpParks {
        crate::OpParks::OnHost
    }

    fn host_procs_park(&self) -> crate::OpParks {
        crate::OpParks::OnHost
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
        let mut lines = std::collections::VecDeque::from(vec![
            None,
            Some(b"hi\n".to_vec()),
            Some(b"bye\n".to_vec()),
            Some(Vec::new()),
        ]);
        pb.set_stdin_source(move || lines.pop_front().unwrap_or_else(|| Some(Vec::new())));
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

        // First read sees `None` ("nothing yet") -> `-EAGAIN` (#2019).
        assert_eq!(
            call(STD_HANDLE_STDIN, 0, 32768, 16),
            CapOutcome::Ready(vec![errno::EAGAIN])
        );

        // Next read pulls "hi\n" (3 bytes).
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

        // Next read pulls "bye\n" (4 bytes), final read sees `Some(empty)` -> EOF (0).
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
