//! Stage 3b-1 native `temen-runtime` embedder driver (`#3191`): routes `temen-run` execution
//! (`run_kernel`, `run_powerbox*`, `PowerboxProgram`, `Instance::run*`, `Session` / `DiffSession`)
//! directly onto `temen-runtime`'s native `Powerbox`, `StdPowerbox`, `CapRouter`, `DomainSession`,
//! `Engine::Bytecode` (Cooperative & Parallel), and `Engine::Cranelift`.
//!
//! Pure safe Rust (`unsafe` is never needed here). Built-in capabilities (`Stream`, `Exit`,
//! `Clock`, `AddressSpace`, `SharedRegion`, `Budget`, `Instantiator`, `ModuleLoader`, `Module`,
//! `FreezeAuthority`, `Blocking`, §22 `Jit`/`JitCode` + `vm_jit_*`, `CAP_SELF`, `PureOffer`,
//! `AnimatedOffer`, `Template`/`ImportAttach`, grouped `HostVtable`, and `temen-posix`) execute
//! natively inside `temen-runtime`. Only external `HostProc` callbacks (`mem_fs`, `host_fs`,
//! `exec`, `temen-capi` callbacks) ride a thin `ExternalProcAdapter: CapHandler` until Stage 3b-2
//! moves those crates off `temen_interp::HostProc`.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use temen_interp::{Host, HostProc, RootWindow, Value};
use temen_ir::{cap_id, Module, ValType};
use temen_kernel::{
    CapOutcome, ContextExit, ContextId, DomainId, GuestMem, Limits as KernelLimits, PageProt,
    Trap as KernelTrap,
};
use temen_runtime::std_caps::{
    STD_HANDLE_EXIT, STD_HANDLE_STDERR, STD_HANDLE_STDIN, STD_HANDLE_STDOUT,
};
use temen_runtime::{
    compile_bytecode, compile_cranelift, run as runtime_run, CapHandler, CapRouter, CodeCache,
    CoopPump, DeclaredCapHub, DomainSession, Engine, GrantKind, ImportSlotRule, InitialGrant,
    JitGrantConfig, OfferPolicy, ParallelRun, ParallelStep, PumpStep, RunConfig as RuntimeConfig,
    RunMode, StdPowerbox, TrapFrameLoc,
};

use crate::{Backend, HostCap, Instance, Limits, Outcome, Run, RunConfig};

/// Monotonic diagnostic counter incremented each time `temen-run` executes on `temen-runtime`.
/// Used by `tests/runtime_cutover.rs` to assert cutover paths actually run on `temen-runtime`.
static RUNTIME_CUTOVER_COUNT: AtomicU64 = AtomicU64::new(0);

/// Monotonic diagnostic counter incremented each time a capability call falls back through
/// `ExternalProcAdapter` instead of running as a native `CapHandler`.
static EXTERNAL_PROC_ADAPTER_CALLS: AtomicU64 = AtomicU64::new(0);

#[doc(hidden)]
pub fn runtime_cutover_count() -> u64 {
    RUNTIME_CUTOVER_COUNT.load(Ordering::Acquire)
}

#[doc(hidden)]
pub fn external_proc_adapter_calls() -> u64 {
    EXTERNAL_PROC_ADAPTER_CALLS.load(Ordering::Acquire)
}

pub(crate) fn note_cutover() {
    RUNTIME_CUTOVER_COUNT.fetch_add(1, Ordering::AcqRel);
}

pub(crate) type IfaceGrantFn = Arc<dyn Fn(&mut Host, u64) -> i32 + Send + Sync>;
pub(crate) type ExternalProcFactory = Arc<dyn Fn() -> HostProc + Send + Sync>;
pub(crate) type CapHandlerFactory = Arc<dyn Fn() -> Arc<dyn CapHandler> + Send + Sync>;

/// Native `temen-runtime` grant descriptor attached to built-in [`HostCap`] constructors so
/// `temen-run` constructs a real `temen-runtime::Powerbox` without instantiating `temen_interp::Host`.
#[derive(Clone)]
pub(crate) enum RuntimeGrant {
    /// Built-in §3e capability served by [`StdPowerbox`].
    Std {
        type_id: u32,
        inner_handle: i32,
        op: u32,
    },
    /// Whole-window `AddressSpace` capability (`HostCap::memory(op)`, unbounded `u64::MAX` ceiling).
    AddressSpace { op: u32 },
    /// Bounded `AddressSpace` over `[0, win)` (`HostCap::address_space(op)`).
    AddressSpaceWindow { op: u32 },
    /// §14 `Instantiator` capability (`HostCap::instantiator()`).
    Instantiator,
    /// §14 / exec `ModuleLoader` capability (`HostCap::module_loader()`).
    ModuleLoader,
    /// Pre-verified `Module` capability (`HostCap::module(Arc<Module>)`).
    Module(Arc<Module>),
    /// Child 3-dim `Budget` split from root (`HostCap::budget` / `HostCap::detached_budget`).
    Budget {
        fuel: Option<u64>,
        mem: Option<u64>,
        tasks: Option<u64>,
    },
    /// §22 guest-JIT capability grant (`HostCap::jit`).
    Jit {
        table_log2: u8,
        max_units: u32,
        max_bytes: u64,
    },
    /// Stateless pure guest offer (`HostCap::offer_func`).
    PureOffer {
        provider: Arc<Module>,
        export_idx: u32,
        op: u32,
    },
    /// Stateful animated guest offer (`HostCap::offer_proc` / `offer_proc_threaded`).
    AnimatedOffer {
        provider: Arc<Module>,
        export_idx: u32,
        op: u32,
        policy: Option<OfferPolicy>,
    },
    /// Empty `rebindable` import template (`HostCap::template`).
    Template { type_id: u32, op: u32 },
    /// Grouped host-native interface provider (`HostCap::iface`).
    Iface {
        shape: Arc<Vec<(String, temen_ir::FuncType)>>,
        grant: IfaceGrantFn,
    },
    /// Native `temen-runtime` [`CapHandler`] capability (`mem_fs`, `host_fs`, `exec`, `net_cap`,
    /// `temen-capi` callbacks, `HostCap::cap_handler`) dispatched directly on `CapRouter` using
    /// `temen_kernel::GuestMem` with zero `ExternalProcAdapter` overhead.
    CapHandler {
        op: u32,
        make: CapHandlerFactory,
        /// Non-`None` when multiple import names share one powerbox handle.
        shared_key: Option<usize>,
    },
    /// Legacy external `HostProc` callback routed through `ExternalProcAdapter` (only for caller-
    /// provided `HostCap::host_proc` closures not yet migrated to `HostCap::cap_handler`).
    ExternalProc {
        op: u32,
        make: ExternalProcFactory,
        /// Non-`None` for `SharedHostProc` so multiple import names share one powerbox handle.
        shared_key: Option<usize>,
    },
    /// Native `temen-posix` personality (`posix_cap` / `posix_cap_terminal`).
    Posix {
        posix: temen_posix::Posix,
        terminal: bool,
    },
    /// Single op binding onto a shared `temen-posix` personality (`SharedHostProc::posix`).
    PosixOp { posix: temen_posix::Posix, op: u32 },
    /// Host-answered capability routed through [`DeclaredCapHub`] (for [`crate::CoopSession`]).
    DeclaredCap {
        hub: Arc<DeclaredCapHub>,
        name: String,
        op: u32,
    },
    /// Pre-granted core pipe end (`cap_id::STREAM`). Entries sharing `(pipe_group, is_write)`
    /// deduplicate onto one powerbox handle so separate `write` and `close` imports close the
    /// exact same pipe end.
    PipeEnd {
        pipe_group: u64,
        is_write: bool,
        op: u32,
    },
}

/// Safe adapter from `temen_kernel::GuestMem` to `temen_interp::GuestMem` for external `HostProc`s
/// until Stage 3b-2 migrates `temen-fs`/`temen-exec`/`temen-capi` onto `temen_kernel::GuestMem`.
struct KernelMemAdapter<'a>(&'a dyn GuestMem);

fn decode_prot(prot: i32) -> Option<PageProt> {
    match prot {
        0 => Some(PageProt::None),
        1 => Some(PageProt::Ro),
        3 => Some(PageProt::Rw),
        _ => None,
    }
}

impl temen_interp::GuestMem for KernelMemAdapter<'_> {
    fn read_bytes(&self, ptr: u64, len: u64) -> Option<Vec<u8>> {
        let len_usize = usize::try_from(len).ok()?;
        let end = ptr.checked_add(len)?;
        if end > self.0.window_size() {
            return None;
        }
        let mut buf = vec![0u8; len_usize];
        self.0.read_bytes(ptr, &mut buf).ok()?;
        Some(buf)
    }

    fn write_bytes(&mut self, ptr: u64, data: &[u8]) -> Option<()> {
        self.0.write_bytes(ptr, data).ok()
    }

    fn window_size(&self) -> u64 {
        self.0.window_size()
    }

    fn page_size(&self) -> i64 {
        self.0.page_size() as i64
    }

    fn map(&mut self, offset: u64, len: u64, prot: i32) -> i64 {
        let Some(p) = decode_prot(prot) else {
            return temen_ir::errno::EINVAL;
        };
        let Some(end) = offset.checked_add(len) else {
            return temen_ir::errno::EINVAL;
        };
        if end > self.0.window_size() && self.0.grow(end).is_err() {
            return temen_ir::errno::ENOMEM;
        }
        if len > 0 && self.0.protect(offset, len, p).is_err() {
            return temen_ir::errno::EINVAL;
        }
        0
    }

    fn unmap(&mut self, offset: u64, len: u64) -> i64 {
        if len > 0 && self.0.protect(offset, len, PageProt::None).is_err() {
            return temen_ir::errno::EINVAL;
        }
        0
    }

    fn protect(&mut self, offset: u64, len: u64, prot: i32) -> i64 {
        let Some(p) = decode_prot(prot) else {
            return temen_ir::errno::EINVAL;
        };
        if len > 0 && self.0.protect(offset, len, p).is_err() {
            return temen_ir::errno::EINVAL;
        }
        0
    }

    fn map_region(
        &mut self,
        win_off: u64,
        region_off: u64,
        len: u64,
        prot: i32,
        _region: u32,
        backing: temen_interp::RegionBacking,
    ) -> i64 {
        let writable = match prot {
            1 => false,
            3 => true,
            _ => return temen_ir::errno::EINVAL,
        };
        let bridged = Arc::new(InterpSharedBackingBridge::new(backing));
        match self
            .0
            .map_region(win_off, region_off, len, writable, bridged)
        {
            Ok(()) => 0,
            Err(e) => e,
        }
    }
}

/// Zero-copy adapter exposing a legacy `temen_interp::RegionBacking` (including its OS `fd` /
/// Windows `HANDLE` for hardware `mmap` aliasing) as a `temen_kernel::SharedBacking`.
struct InterpSharedBackingBridge {
    inner: temen_interp::RegionBacking,
    region_id: u64,
    mem_space: temen_kernel::MemSpaceId,
}

impl InterpSharedBackingBridge {
    fn new(inner: temen_interp::RegionBacking) -> Self {
        static NEXT_ID: AtomicU64 = AtomicU64::new(0x4000_0000);
        static NEXT_SPACE: AtomicU64 = AtomicU64::new(0x4000_0000);
        Self {
            inner,
            region_id: NEXT_ID.fetch_add(1, Ordering::Relaxed),
            mem_space: temen_kernel::MemSpaceId(NEXT_SPACE.fetch_add(1, Ordering::Relaxed)),
        }
    }
}

impl temen_kernel::SharedBacking for InterpSharedBackingBridge {
    fn region_id(&self) -> u64 {
        self.region_id
    }

    fn mem_space(&self) -> temen_kernel::MemSpaceId {
        self.mem_space
    }

    fn len(&self) -> u64 {
        self.inner.size()
    }

    fn outside_writers(&self) -> bool {
        self.inner.outside_writers()
    }

    fn read_into(&self, off: u64, out: &mut [u8]) {
        for (i, b) in out.iter_mut().enumerate() {
            *b = self.inner.read_byte(off.saturating_add(i as u64));
        }
    }

    fn write_from(&self, off: u64, src: &[u8]) {
        for (i, &b) in src.iter().enumerate() {
            self.inner.write_byte(off.saturating_add(i as u64), b);
        }
    }

    fn atomic_load(&self, off: u64, width: u32) -> u64 {
        self.inner.atomic(off, width, &mut |_| None)
    }

    fn atomic_store(&self, off: u64, width: u32, val: u64) {
        let _ = self.inner.atomic(off, width, &mut |_| Some(val));
    }

    fn atomic_rmw(&self, off: u64, width: u32, op: u8, val: u64) -> u64 {
        self.inner.atomic(off, width, &mut |cur| {
            let next = match op {
                0 => cur.wrapping_add(val),
                1 => cur.wrapping_sub(val),
                2 => cur & val,
                3 => cur | val,
                4 => cur ^ val,
                _ => val,
            };
            Some(next)
        })
    }

    fn atomic_cmpxchg(&self, off: u64, width: u32, expected: u64, replacement: u64) -> u64 {
        let mask = match width {
            1 => 0xff,
            2 => 0xffff,
            4 => 0xffff_ffff,
            _ => u64::MAX,
        };
        self.inner.atomic(off, width, &mut |cur| {
            if (cur & mask) == (expected & mask) {
                Some(replacement)
            } else {
                None
            }
        })
    }

    fn os_fd(&self) -> Option<i32> {
        self.inner.os_fd()
    }

    fn os_section(&self) -> Option<isize> {
        self.inner.os_section()
    }
}

fn map_interp_trap(t: temen_interp::Trap) -> KernelTrap {
    match t {
        temen_interp::Trap::OutOfFuel => KernelTrap::OutOfFuel,
        temen_interp::Trap::DivByZero => KernelTrap::DivByZero,
        temen_interp::Trap::IntOverflow => KernelTrap::IntOverflow,
        temen_interp::Trap::MemoryFault => KernelTrap::MemoryFault,
        temen_interp::Trap::StackOverflow => KernelTrap::StackOverflow,
        temen_interp::Trap::IndirectCallType => KernelTrap::IndirectCallType,
        temen_interp::Trap::Unreachable => KernelTrap::Unreachable,
        temen_interp::Trap::BadConversion => KernelTrap::BadConversion,
        temen_interp::Trap::CapFault => KernelTrap::CapFault,
        temen_interp::Trap::Exit(code) => KernelTrap::Exit(code),
        temen_interp::Trap::FiberFault => KernelTrap::FiberFault,
        temen_interp::Trap::ThreadFault => KernelTrap::ThreadFault,
        temen_interp::Trap::Malformed => KernelTrap::Malformed,
    }
}

fn kernel_to_interp_trap(t: KernelTrap) -> temen_interp::Trap {
    match t {
        KernelTrap::OutOfFuel => temen_interp::Trap::OutOfFuel,
        KernelTrap::DivByZero => temen_interp::Trap::DivByZero,
        KernelTrap::IntOverflow => temen_interp::Trap::IntOverflow,
        KernelTrap::MemoryFault => temen_interp::Trap::MemoryFault,
        KernelTrap::StackOverflow => temen_interp::Trap::StackOverflow,
        KernelTrap::IndirectCallType => temen_interp::Trap::IndirectCallType,
        KernelTrap::Unreachable => temen_interp::Trap::Unreachable,
        KernelTrap::BadConversion => temen_interp::Trap::BadConversion,
        KernelTrap::CapFault => temen_interp::Trap::CapFault,
        KernelTrap::Exit(code) => temen_interp::Trap::Exit(code),
        KernelTrap::FiberFault => temen_interp::Trap::FiberFault,
        KernelTrap::ThreadFault | KernelTrap::Killed => temen_interp::Trap::ThreadFault,
        KernelTrap::Malformed => temen_interp::Trap::Malformed,
    }
}

fn publish_runtime_twin_traps(traps: &[(i32, KernelTrap)]) {
    temen_interp::publish_twin_traps(
        traps
            .iter()
            .map(|&(pid, trap)| temen_interp::TwinTrap {
                task: pid as u64,
                trap: kernel_to_interp_trap(trap),
                backtrace: Vec::new(),
                fault: None,
            })
            .collect(),
    );
}

/// Thin `CapHandler` wrapping one external `HostProc` callback (`mem_fs`, `host_fs`, `exec`,
/// `net_cap`, `temen-capi` callbacks). Does NOT hijack the powerbox (`handles_external_powerbox`
/// stays `false`).
struct ExternalProcAdapter {
    proc_fn: Mutex<HostProc>,
}

impl CapHandler for ExternalProcAdapter {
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
        EXTERNAL_PROC_ADAPTER_CALLS.fetch_add(1, Ordering::AcqRel);
        let mut f = self.proc_fn.lock().unwrap_or_else(|e| e.into_inner());
        let mut out = [0i64; 8];
        let mut adapter = mem.map(KernelMemAdapter);
        let mem_arg: Option<&mut dyn temen_interp::GuestMem> = adapter
            .as_mut()
            .map(|a| a as &mut dyn temen_interp::GuestMem);
        match (f)(op, args, &mut out, mem_arg, None) {
            Ok(()) => CapOutcome::Ready(out.to_vec()),
            Err(t) => CapOutcome::Trap(map_interp_trap(t)),
        }
    }
}

/// Thin `CapHandler` wrapping an unlocked `temen_interp::UnlockedHostProc` without taking any
/// per-handler mutex so concurrent vCPUs execute in parallel.
struct UnlockedProcAdapter {
    proc_fn: temen_interp::UnlockedHostProc,
}

impl CapHandler for UnlockedProcAdapter {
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
        let mut out = [0i64; 8];
        let mut adapter = mem.map(KernelMemAdapter);
        let mem_arg: Option<&mut dyn temen_interp::GuestMem> = adapter
            .as_mut()
            .map(|a| a as &mut dyn temen_interp::GuestMem);
        match (self.proc_fn)(op, args, &mut out, mem_arg) {
            Ok(()) => CapOutcome::Ready(out.to_vec()),
            Err(t) => CapOutcome::Trap(map_interp_trap(t)),
        }
    }
}

/// Thin `CapHandler` wrapping `ProcHandler::Offloadable` / `ProcHandler::HostAnswered` using
/// `temen_interp::Completions` + `CapOutcome::Park` + `WaitIndex` notifications.
struct OffloadProcAdapter {
    proc_fn: Mutex<temen_interp::OffloadHostProc>,
    completions: Arc<temen_interp::Completions>,
    waitable: temen_kernel::WaitableId,
    /// Per-context in-flight `(completion_id, nresults)` awaiting wake + re-execution.
    pending: Mutex<HashMap<ContextId, (u64, usize)>>,
    /// Declared result signature per `op` in the module (`op -> Vec<ValType>`).
    op_results: HashMap<u32, Vec<ValType>>,
}

impl OffloadProcAdapter {
    fn alloc_waitable() -> temen_kernel::WaitableId {
        static NEXT: AtomicU64 = AtomicU64::new(0x5000_0000);
        temen_kernel::WaitableId(NEXT.fetch_add(1, Ordering::Relaxed))
    }
}

impl CapHandler for OffloadProcAdapter {
    fn call(
        &self,
        _domain: DomainId,
        ctx: ContextId,
        _handle: i32,
        _type_id: u32,
        op: u32,
        args: &[i64],
        _mem: Option<&dyn GuestMem>,
    ) -> CapOutcome {
        if let Some((comp_id, nresults)) = {
            let g = self.pending.lock().unwrap_or_else(|e| e.into_inner());
            g.get(&ctx).copied()
        } {
            if let Some(val) = self.completions.try_take(comp_id) {
                self.pending
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .remove(&ctx);
                return CapOutcome::Ready(if nresults == 0 { Vec::new() } else { vec![val] });
            }
            return CapOutcome::Park {
                key: temen_kernel::WaitKey::Object(self.waitable),
                deadline: None,
                interruptible: true,
            };
        }

        let res_types: &[ValType] = self
            .op_results
            .get(&op)
            .map(Vec::as_slice)
            .unwrap_or(&[ValType::I64]);
        let mut out = vec![0i64; res_types.len().max(1)];
        let outcome = {
            let mut f = self.proc_fn.lock().unwrap_or_else(|e| e.into_inner());
            (f)(op, args, &mut out)
        };
        match outcome {
            temen_interp::OffloadOutcome::Done(Ok(())) => {
                CapOutcome::Ready(out[..res_types.len()].to_vec())
            }
            temen_interp::OffloadOutcome::Done(Err(t)) => CapOutcome::Trap(map_interp_trap(t)),
            temen_interp::OffloadOutcome::Offload(job) => {
                if res_types.len() > 1 {
                    return CapOutcome::Trap(KernelTrap::CapFault);
                }
                let id = self.completions.mint();
                self.pending
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .insert(ctx, (id, res_types.len()));
                let comps = Arc::clone(&self.completions);
                std::thread::spawn(move || {
                    let ans = job();
                    comps.complete(id, ans);
                });
                CapOutcome::Park {
                    key: temen_kernel::WaitKey::Object(self.waitable),
                    deadline: None,
                    interruptible: true,
                }
            }
            temen_interp::OffloadOutcome::Host(submit) => {
                if res_types != [ValType::I64] {
                    return CapOutcome::Trap(KernelTrap::CapFault);
                }
                let id = self.completions.submit_host_owned(None, submit);
                self.pending
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .insert(ctx, (id, 1));
                CapOutcome::Park {
                    key: temen_kernel::WaitKey::Object(self.waitable),
                    deadline: None,
                    interruptible: true,
                }
            }
        }
    }

    fn still_waiting(&self, key: temen_kernel::WaitKey) -> bool {
        if key != temen_kernel::WaitKey::Object(self.waitable) {
            return true;
        }
        let g = self.pending.lock().unwrap_or_else(|e| e.into_inner());
        g.values().all(|&(id, _)| !self.completions.is_ready(id))
    }
}

/// Scan `module` for `call.cap HOST_PROC op` instructions to collect the declared result types
/// per `op` (used by [`OffloadProcAdapter`] to enforce oracle punt-shape rules).
fn collect_host_proc_op_results(module: &Module) -> HashMap<u32, Vec<ValType>> {
    let mut map = HashMap::new();
    for f in &module.funcs {
        for blk in &f.blocks {
            for inst in &blk.insts {
                if let temen_ir::Inst::CapCall(c) = inst {
                    if c.type_id == cap_id::HOST_PROC {
                        if let Some(temen_ir::TypeEntry::Func(ft)) =
                            module.types.get(c.sig as usize)
                        {
                            map.insert(c.op, ft.results.clone());
                        }
                    }
                }
            }
        }
    }
    map
}

/// Thin `CapHandler` backing one `HostCap::iface` grouped host-native provider on a small isolated
/// `Host` instance.
struct IfaceHostAdapter {
    host: Mutex<Host>,
    host_handle: i32,
}

impl CapHandler for IfaceHostAdapter {
    fn call(
        &self,
        _domain: DomainId,
        _ctx: ContextId,
        _handle: i32,
        type_id: u32,
        op: u32,
        args: &[i64],
        mem: Option<&dyn GuestMem>,
    ) -> CapOutcome {
        let mut h = self.host.lock().unwrap_or_else(|e| e.into_inner());
        let mut out = [0i64; 8];
        let mut adapter = mem.map(KernelMemAdapter);
        let mem_arg: Option<&mut dyn temen_interp::GuestMem> = adapter
            .as_mut()
            .map(|a| a as &mut dyn temen_interp::GuestMem);
        match h.cap_dispatch_slots_deferring(
            type_id,
            op,
            self.host_handle,
            args,
            &mut out,
            mem_arg,
            None,
            None,
            None,
        ) {
            Ok(()) => CapOutcome::Ready(out.to_vec()),
            Err(t) => CapOutcome::Trap(map_interp_trap(t)),
        }
    }
}

impl IfaceHostAdapter {
    fn take_outputs(&self) -> (Vec<u8>, Vec<u8>) {
        let mut h = self.host.lock().unwrap_or_else(|e| e.into_inner());
        (h.take_stdout(), h.take_stderr())
    }
}

/// Native `CapHandler` backing `Instance::with_mem_hooks` on `temen-runtime`.
struct MemHookCapHandler {
    hook: Mutex<crate::MemHookFn>,
}

impl CapHandler for MemHookCapHandler {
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
        let Some(ev) = crate::decode_mem_event(op, args) else {
            return CapOutcome::Trap(KernelTrap::Malformed);
        };
        let mut f = self.hook.lock().unwrap_or_else(|e| e.into_inner());
        match (*f)(ev) {
            Ok(()) => CapOutcome::Ready(Vec::new()),
            Err(t) => CapOutcome::Trap(map_interp_trap(t)),
        }
    }
}

/// Process-wide OS mappings (#2268 `maps_pool`) and virtual address space (#2305 `reserved_pool`)
/// admission guard. Holds the run's root activation against the shared process pools until dropped,
/// refusing admission with `ThreadFault` before window allocation when the process pool is full.
/// Moves into `temen-mem` / `temen-runtime` when `temen-interp` is retired in Stage 3c-2.
struct PoolGuard {
    _host: Host,
}

impl PoolGuard {
    fn acquire(module: &Module) -> Result<Self, String> {
        let mut host = Host::new();
        let window = RootWindow::fresh(module, temen_ir::default_reserved_log2());
        if host.begin_activation(0, window).is_none() {
            return Err(crate::no_room_for_run());
        }
        Ok(Self { _host: host })
    }
}

/// All `Limits` fields map onto `temen-runtime`'s 3-dimension `BudgetTree` (`fuel`, `mem`, `tasks`)
/// and `deadline` (#3187 Decision 7: `channel` folds into `mem`, and `maps` is an internal process
/// cap in `temen-mem`).
fn kernel_limits(limits: &Limits) -> KernelLimits {
    let mem = match (limits.mem, limits.channel) {
        (Some(m), Some(c)) => m.min(c),
        (Some(m), None) => m,
        (None, Some(c)) => c,
        (None, None) => u64::MAX,
    };
    KernelLimits {
        fuel: limits.fuel(),
        mem,
        tasks: limits.spawn.unwrap_or(u64::MAX),
        lanes: u32::MAX,
    }
}

/// Compile `m` for `backend` (`Bytecode` or `Jit`) on `temen-runtime`, consulting `code_cache`
/// when present. Returns `None` if the target engine declines this module (or for
/// `Backend::TreeWalk`).
fn compile_for_backend(
    backend: Backend,
    m: &Module,
    code_cache: Option<&Arc<CodeCache>>,
) -> Option<Engine> {
    match (backend, code_cache) {
        (Backend::TreeWalk, _) => None,
        (Backend::Bytecode, Some(cache)) => cache.get_or_compile_bytecode(m).ok(),
        (Backend::Bytecode, None) => compile_bytecode(m).ok(),
        (Backend::Jit, Some(cache)) => cache.get_or_compile_cranelift(m).ok(),
        (Backend::Jit, None) => compile_cranelift(m).ok(),
    }
}

/// Format a `temen-runtime` trap + optional `-g` source backtrace in `temen-run`'s standard
/// detect-and-kill diagnostic format (matching `trap_kill_message_carries_a_source_backtrace`).
fn format_trap_message(t: KernelTrap, has_deadline: bool, backtrace: &[TrapFrameLoc]) -> String {
    let base = match t {
        KernelTrap::Killed if has_deadline => {
            "guest trapped (OutOfFuel) — detect-and-kill (§5)".to_string()
        }
        other => format!("guest trapped ({other:?}) — detect-and-kill (§5)"),
    };
    if backtrace.is_empty() {
        return base;
    }
    let mut s = base;
    for (i, f) in backtrace.iter().enumerate() {
        s.push_str(if i == 0 { "\n  at " } else { "\n  in " });
        s.push_str(&format!("{}:{}:{}", f.file, f.line, f.col));
        if let Some(ref name) = f.func_name {
            s.push_str(&format!(" in {name}"));
        }
    }
    s
}

fn outcome_from_runtime(
    results: &[ValType],
    exit: ContextExit,
    has_deadline: bool,
    window_refused: bool,
    backtrace: &[TrapFrameLoc],
) -> Result<Outcome, String> {
    if window_refused {
        return Err(crate::no_room_for_run());
    }
    match exit {
        ContextExit::Returned(raw) => Ok(Outcome::Returned(
            results
                .iter()
                .zip(raw.iter())
                .map(|(t, &v)| crate::typed(*t, v))
                .collect(),
        )),
        ContextExit::Exited(code) => Ok(Outcome::Exited(code)),
        ContextExit::Trapped(KernelTrap::Exit(code)) => Ok(Outcome::Exited(code)),
        ContextExit::Trapped(t) => Err(format_trap_message(t, has_deadline, backtrace)),
    }
}

fn is_window_refused(module: &Module, out: &temen_runtime::RunOutput) -> bool {
    module.memory.is_some()
        && out.memory.is_none()
        && out.fuel_used == 0
        && out.exit == ContextExit::Trapped(KernelTrap::MemoryFault)
}

/// Read the low `min(reserved, max(mapped, cap))` bytes of guest memory from a
/// `temen_kernel::GuestMem`, skipping `PageProt::None` pages (including the NULL guard page) and
/// zero-filling any unmapped tail up to `cap` — matching `temen_interp::Mem::snapshot_window`.
fn snapshot_low_window(mem: Option<&dyn GuestMem>, cap: usize) -> Vec<u8> {
    let Some(mem) = mem else {
        return Vec::new();
    };
    let len = mem.reserved_size().min(mem.window_size().max(cap as u64)) as usize;
    let mut snap = vec![0u8; len];
    for run in mem.page_runs() {
        if run.prot == PageProt::None {
            continue;
        }
        let start = run.start as usize;
        if start >= len {
            continue;
        }
        let end = (run.start.saturating_add(run.len) as usize).min(len);
        if end > start {
            let _ = mem.read_bytes(start as u64, &mut snap[start..end]);
        }
    }
    snap
}

/// Output collectors paired with a native `temen-runtime` [`RuntimeConfig`].
struct NativeOutputs {
    std_pb: Arc<StdPowerbox>,
    iface_adapters: Vec<Arc<IfaceHostAdapter>>,
}

impl NativeOutputs {
    fn drain_outputs(&self) -> (Vec<u8>, Vec<u8>) {
        let mut stdout = self.std_pb.take_stdout();
        let mut stderr = self.std_pb.take_stderr();
        for ad in &self.iface_adapters {
            let (o, e) = ad.take_outputs();
            stdout.extend_from_slice(&o);
            stderr.extend_from_slice(&e);
        }
        (stdout, stderr)
    }

    fn peek_outputs(&self) -> (Vec<u8>, Vec<u8>) {
        let mut stdout = self.std_pb.stdout();
        let mut stderr = self.std_pb.stderr();
        for ad in &self.iface_adapters {
            let h = ad.host.lock().unwrap_or_else(|e| e.into_inner());
            stdout.extend_from_slice(&h.stdout_bytes());
            stderr.extend_from_slice(&h.stderr_bytes());
        }
        (stdout, stderr)
    }
}

/// Built native `temen-runtime` configuration + output collectors for one `temen-run` execution.
struct NativeRunSetup {
    cfg: RuntimeConfig,
    outputs: NativeOutputs,
}

/// Shared `HOST_PROC` registration for both native [`RuntimeGrant::CapHandler`] and legacy
/// [`RuntimeGrant::ExternalProc`] (Invariant 15: single handle-allocation and `shared_key`
/// deduplication path).
#[allow(clippy::too_many_arguments)]
fn wire_host_proc_handler(
    name: &str,
    op: u32,
    shared_key: Option<usize>,
    for_import_slot: bool,
    make_handler: impl FnOnce() -> Arc<dyn CapHandler>,
    cfg: &mut RuntimeConfig,
    router: &mut CapRouter,
    shared_handles: &mut HashMap<usize, (String, i32)>,
    next_inner_handle: &mut i32,
) -> Option<ImportSlotRule> {
    let grant_name = if let Some(key) = shared_key {
        if let Some((existing_name, _)) = shared_handles.get(&key) {
            if name != existing_name {
                cfg.grant_aliases
                    .push((name.to_string(), existing_name.clone()));
            }
            existing_name.clone()
        } else {
            let inner = *next_inner_handle;
            *next_inner_handle += 1;
            router.route_handle(cap_id::HOST_PROC, inner, make_handler());
            cfg.initial_grants.push(InitialGrant {
                name: name.to_string(),
                kind: GrantKind::Host {
                    type_id: cap_id::HOST_PROC,
                    inner_handle: inner,
                },
            });
            shared_handles.insert(key, (name.to_string(), inner));
            name.to_string()
        }
    } else {
        let inner = *next_inner_handle;
        *next_inner_handle += 1;
        router.route_handle(cap_id::HOST_PROC, inner, make_handler());
        cfg.initial_grants.push(InitialGrant {
            name: name.to_string(),
            kind: GrantKind::Host {
                type_id: cap_id::HOST_PROC,
                inner_handle: inner,
            },
        });
        name.to_string()
    };
    for_import_slot.then_some(ImportSlotRule::NamedOp { grant_name, op })
}

/// Install one `HostCap` into `cfg` + `router`, returning `Some(Some(ImportSlotRule))` if it needs
/// an explicit manifest slot rule, `Some(None)` if auto-bound via `Powerbox::bind_imports`, or
/// `None` if this `HostCap` is an opaque legacy `HostCap::custom` that cannot run natively yet.
#[allow(clippy::too_many_arguments)]
fn wire_host_cap(
    backend: Backend,
    win: u64,
    name: &str,
    cap: &HostCap,
    for_import_slot: bool,
    code_cache: Option<&Arc<CodeCache>>,
    cfg: &mut RuntimeConfig,
    router: &mut CapRouter,
    iface_adapters: &mut Vec<Arc<IfaceHostAdapter>>,
    shared_handles: &mut HashMap<usize, (String, i32)>,
    next_inner_handle: &mut i32,
    posix_attached: &mut Option<(temen_posix::Posix, bool)>,
    pipe_handles: &mut HashMap<(u64, bool), String>,
) -> Option<Option<ImportSlotRule>> {
    let spec = cap.runtime_grant.as_ref()?;
    match spec {
        RuntimeGrant::Template { type_id, op } => Some(Some(ImportSlotRule::Template {
            type_id: *type_id,
            op: *op,
        })),
        RuntimeGrant::Std {
            type_id,
            inner_handle,
            op,
        } => {
            cfg.initial_grants.push(InitialGrant {
                name: name.to_string(),
                kind: GrantKind::Host {
                    type_id: *type_id,
                    inner_handle: *inner_handle,
                },
            });
            let rule = for_import_slot.then(|| ImportSlotRule::NamedOp {
                grant_name: name.to_string(),
                op: *op,
            });
            Some(rule)
        }
        RuntimeGrant::AddressSpace { op } => {
            cfg.initial_grants.push(InitialGrant {
                name: name.to_string(),
                kind: GrantKind::AddressSpace {
                    base: 0,
                    size: u64::MAX,
                },
            });
            let rule = for_import_slot.then(|| ImportSlotRule::NamedOp {
                grant_name: name.to_string(),
                op: *op,
            });
            Some(rule)
        }
        RuntimeGrant::AddressSpaceWindow { op } => {
            cfg.initial_grants.push(InitialGrant {
                name: name.to_string(),
                kind: GrantKind::AddressSpace { base: 0, size: win },
            });
            let rule = for_import_slot.then(|| ImportSlotRule::NamedOp {
                grant_name: name.to_string(),
                op: *op,
            });
            Some(rule)
        }
        RuntimeGrant::Instantiator => {
            cfg.initial_grants.push(InitialGrant {
                name: name.to_string(),
                kind: GrantKind::Instantiator,
            });
            let rule = for_import_slot.then(|| ImportSlotRule::NamedOp {
                grant_name: name.to_string(),
                op: 0,
            });
            Some(rule)
        }
        RuntimeGrant::ModuleLoader => {
            cfg.initial_grants.push(InitialGrant {
                name: name.to_string(),
                kind: GrantKind::ModuleLoader,
            });
            let rule = for_import_slot.then(|| ImportSlotRule::NamedOp {
                grant_name: name.to_string(),
                op: 0,
            });
            Some(rule)
        }
        RuntimeGrant::Module(module) => {
            let eng = compile_for_backend(backend, module, code_cache)?;
            cfg.initial_grants.push(InitialGrant {
                name: name.to_string(),
                kind: GrantKind::Module(eng),
            });
            let rule = for_import_slot.then(|| ImportSlotRule::NamedOp {
                grant_name: name.to_string(),
                op: 0,
            });
            Some(rule)
        }
        RuntimeGrant::Budget { fuel, mem, tasks } => {
            cfg.initial_grants.push(InitialGrant {
                name: name.to_string(),
                kind: GrantKind::BudgetLimits(KernelLimits {
                    fuel: fuel.unwrap_or(u64::MAX),
                    mem: mem.unwrap_or(u64::MAX),
                    tasks: tasks.unwrap_or(u64::MAX),
                    lanes: u32::MAX,
                }),
            });
            let rule = for_import_slot.then(|| ImportSlotRule::NamedOp {
                grant_name: name.to_string(),
                op: 0,
            });
            Some(rule)
        }
        RuntimeGrant::Jit {
            table_log2,
            max_units,
            max_bytes,
        } => {
            let mut jcfg = temen_runtime::JitGrantConfig::new(*table_log2);
            jcfg.max_units = *max_units;
            jcfg.max_blob_bytes = *max_bytes;
            cfg.initial_grants.push(InitialGrant {
                name: name.to_string(),
                kind: GrantKind::Jit(jcfg),
            });
            let rule = for_import_slot.then(|| ImportSlotRule::NamedOp {
                grant_name: name.to_string(),
                op: 0,
            });
            Some(rule)
        }
        RuntimeGrant::PureOffer {
            provider,
            export_idx,
            op,
        } => {
            let eng = compile_for_backend(backend, provider, code_cache)?;
            cfg.initial_grants.push(InitialGrant {
                name: name.to_string(),
                kind: GrantKind::PureOffer {
                    engine: eng,
                    export_idx: *export_idx,
                },
            });
            let rule = for_import_slot.then(|| ImportSlotRule::NamedOp {
                grant_name: name.to_string(),
                op: *op,
            });
            Some(rule)
        }
        RuntimeGrant::AnimatedOffer {
            provider,
            export_idx,
            op,
            policy,
        } => {
            let eng = compile_for_backend(backend, provider, code_cache)?;
            cfg.initial_grants.push(InitialGrant {
                name: name.to_string(),
                kind: GrantKind::AnimatedOffer {
                    engine: eng,
                    export_idx: *export_idx,
                    policy: *policy,
                    limits: None,
                },
            });
            let rule = for_import_slot.then(|| ImportSlotRule::NamedOp {
                grant_name: name.to_string(),
                op: *op,
            });
            Some(rule)
        }
        RuntimeGrant::Iface { shape, grant } => {
            let mut host = Host::new();
            let host_handle = (grant)(&mut host, win);
            let tid = host.type_id_of(host_handle)?;
            let inner = *next_inner_handle;
            *next_inner_handle += 1;
            let adapter = Arc::new(IfaceHostAdapter {
                host: Mutex::new(host),
                host_handle,
            });
            router.route_handle(tid, inner, Arc::clone(&adapter) as Arc<dyn CapHandler>);
            iface_adapters.push(adapter);
            let (op_names, op_sigs): (Vec<String>, Vec<temen_ir::FuncType>) =
                shape.iter().cloned().unzip();
            cfg.initial_grants.push(InitialGrant {
                name: name.to_string(),
                kind: GrantKind::HostVtable {
                    type_id: tid,
                    inner_handle: inner,
                    vtable: Arc::new((op_names, op_sigs)),
                },
            });
            // Grouped HostVtable auto-binds via `Powerbox::bind_imports_with_rules` step 1.
            Some(None)
        }
        RuntimeGrant::CapHandler {
            op,
            make,
            shared_key,
        } => Some(wire_host_proc_handler(
            name,
            *op,
            *shared_key,
            for_import_slot,
            || (make)(),
            cfg,
            router,
            shared_handles,
            next_inner_handle,
        )),
        RuntimeGrant::ExternalProc {
            op,
            make,
            shared_key,
        } => Some(wire_host_proc_handler(
            name,
            *op,
            *shared_key,
            for_import_slot,
            || {
                Arc::new(ExternalProcAdapter {
                    proc_fn: Mutex::new((make)()),
                }) as Arc<dyn CapHandler>
            },
            cfg,
            router,
            shared_handles,
            next_inner_handle,
        )),
        RuntimeGrant::Posix { posix, terminal } => {
            if let Some((existing, term)) = posix_attached.as_mut() {
                if !existing.is_same(posix) {
                    return None;
                }
                *term |= *terminal;
            } else {
                *posix_attached = Some((posix.clone(), *terminal));
            }
            if name != "posix" {
                cfg.grant_aliases
                    .push((name.to_string(), "posix".to_string()));
            }
            let rule = for_import_slot.then(|| ImportSlotRule::NamedOp {
                grant_name: "posix".to_string(),
                op: 0,
            });
            Some(rule)
        }
        RuntimeGrant::PosixOp { posix, op } => {
            if let Some((existing, _)) = posix_attached.as_ref() {
                if !existing.is_same(posix) {
                    return None;
                }
            } else {
                *posix_attached = Some((posix.clone(), false));
            }
            let rule = for_import_slot.then(|| ImportSlotRule::NamedOp {
                grant_name: "posix".to_string(),
                op: *op,
            });
            Some(rule)
        }
        RuntimeGrant::DeclaredCap {
            hub,
            name: cap_name,
            op,
        } => {
            let inner = *next_inner_handle;
            *next_inner_handle += 1;
            router.route_handle(cap_id::HOST_PROC, inner, hub.handler(cap_name.clone()));
            cfg.initial_grants.push(InitialGrant {
                name: name.to_string(),
                kind: GrantKind::Host {
                    type_id: cap_id::HOST_PROC,
                    inner_handle: inner,
                },
            });
            cfg.declared_caps = Some(Arc::clone(hub));
            let rule = for_import_slot.then(|| ImportSlotRule::NamedOp {
                grant_name: name.to_string(),
                op: *op,
            });
            Some(rule)
        }
        RuntimeGrant::PipeEnd {
            pipe_group,
            is_write,
            op,
        } => {
            let grant_name = if let Some(existing) = pipe_handles.get(&(*pipe_group, *is_write)) {
                if name != existing {
                    cfg.grant_aliases.push((name.to_string(), existing.clone()));
                }
                existing.clone()
            } else {
                cfg.initial_grants.push(InitialGrant {
                    name: name.to_string(),
                    kind: GrantKind::PipeEnd {
                        pipe_group: *pipe_group,
                        is_write: *is_write,
                        cap: 0,
                    },
                });
                pipe_handles.insert((*pipe_group, *is_write), name.to_string());
                name.to_string()
            };
            let rule = for_import_slot.then(|| ImportSlotRule::NamedOp {
                grant_name,
                op: *op,
            });
            Some(rule)
        }
    }
}

/// Build a 100% native `temen-runtime` [`RuntimeConfig`] for `inst` (either fixed §3e powerbox or
/// custom `Imports` registry + `extra_caps`). Returns `None` only when the run uses an unmigrated
/// opaque `HostCap::custom` closure.
#[allow(clippy::too_many_arguments)]
fn build_native_setup(
    backend: Backend,
    inst: &Instance,
    module: &Module,
    stdin: &[u8],
    limits: &Limits,
    args_blob: Option<Vec<u8>>,
    extra_caps: &[(&str, HostCap)],
    parallel: bool,
    code_cache: Option<&Arc<CodeCache>>,
) -> Option<NativeRunSetup> {
    let win = module.memory.map_or(0, |mc| 1u64 << mc.size_log2);
    let std_pb = StdPowerbox::new(stdin.to_vec());
    let mut router = CapRouter::new();
    let std_handler: Arc<dyn CapHandler> = Arc::clone(&std_pb) as Arc<dyn CapHandler>;
    router.route_type(cap_id::STREAM, Arc::clone(&std_handler));
    router.route_type(cap_id::EXIT, Arc::clone(&std_handler));
    router.route_type(cap_id::CLOCK, std_handler);

    let mode = if parallel || matches!(backend, Backend::Jit) {
        RunMode::Parallel
    } else {
        RunMode::Cooperative
    };

    let mut cfg = RuntimeConfig {
        limits: kernel_limits(limits),
        mode,
        reserved_size_log2: Some(temen_ir::default_reserved_log2()),
        args_blob,
        deadline: limits.deadline,
        code_cache: code_cache.cloned(),
        ..RuntimeConfig::default()
    };

    let mut iface_adapters = Vec::new();
    let mut shared_handles = HashMap::new();
    let mut next_inner_handle = 100i32;
    let mut posix_attached: Option<(temen_posix::Posix, bool)> = None;
    let mut pipe_handles: HashMap<(u64, bool), String> = HashMap::new();

    // Memory hooks first: `Instance::with_mem_hooks` bakes the first deterministic handle
    // (`temen_ir::handles::pack(0, 1)`) into the instrumented `call.cap`s, which matches the
    // very first entry of `cfg.initial_grants` on a fresh `Powerbox`.
    if let Some(hooks) = &inst.hooks {
        debug_assert_eq!(hooks.handle, temen_ir::handles::pack(0, 1));
        let inner = next_inner_handle;
        next_inner_handle += 1;
        router.route_handle(
            cap_id::HOST_PROC,
            inner,
            Arc::new(MemHookCapHandler {
                hook: Mutex::new((hooks.make)()),
            }),
        );
        cfg.initial_grants.push(InitialGrant {
            name: String::new(),
            kind: GrantKind::Host {
                type_id: cap_id::HOST_PROC,
                inner_handle: inner,
            },
        });
    }

    match &inst.binding {
        Some(b) => {
            cfg.import_slot_rules = Vec::with_capacity(b.order.len());
            for name in &b.order {
                let cap = &b.imports.map[name];
                let rule = wire_host_cap(
                    backend,
                    win,
                    name,
                    cap,
                    true,
                    code_cache,
                    &mut cfg,
                    &mut router,
                    &mut iface_adapters,
                    &mut shared_handles,
                    &mut next_inner_handle,
                    &mut posix_attached,
                    &mut pipe_handles,
                )?;
                cfg.import_slot_rules.push(rule);
                if !cap.unbound {
                    if let Some(canon) = crate::canonical_cap_name(name) {
                        cfg.grant_aliases.push((canon.to_string(), name.clone()));
                    }
                }
            }
        }
        None => {
            // Exact `POWERBOX_CAP_NAMES` grant order:
            // ["stdout", "stdin", "exit", "memory", "addrspace", "jit", "stderr"]
            // followed by "instantiator", "module_loader", and optional "budget".
            cfg.initial_grants.push(InitialGrant {
                name: "stdout".to_string(),
                kind: GrantKind::Host {
                    type_id: cap_id::STREAM,
                    inner_handle: STD_HANDLE_STDOUT,
                },
            });
            cfg.initial_grants.push(InitialGrant {
                name: "stdin".to_string(),
                kind: GrantKind::Host {
                    type_id: cap_id::STREAM,
                    inner_handle: STD_HANDLE_STDIN,
                },
            });
            cfg.initial_grants.push(InitialGrant {
                name: "exit".to_string(),
                kind: GrantKind::Host {
                    type_id: cap_id::EXIT,
                    inner_handle: STD_HANDLE_EXIT,
                },
            });
            cfg.initial_grants.push(InitialGrant {
                name: "memory".to_string(),
                kind: GrantKind::AddressSpace {
                    base: 0,
                    size: u64::MAX,
                },
            });
            cfg.initial_grants.push(InitialGrant {
                name: "addrspace".to_string(),
                kind: GrantKind::AddressSpace { base: 0, size: win },
            });
            cfg.initial_grants.push(InitialGrant {
                name: "jit".to_string(),
                kind: GrantKind::Jit(JitGrantConfig::new(crate::CLI_JIT_TABLE_LOG2)),
            });
            cfg.initial_grants.push(InitialGrant {
                name: "stderr".to_string(),
                kind: GrantKind::Host {
                    type_id: cap_id::STREAM,
                    inner_handle: STD_HANDLE_STDERR,
                },
            });
            cfg.initial_grants.push(InitialGrant {
                name: "instantiator".to_string(),
                kind: GrantKind::Instantiator,
            });
            cfg.initial_grants.push(InitialGrant {
                name: "module_loader".to_string(),
                kind: GrantKind::ModuleLoader,
            });
            if temen_ir::spawns_detached(module) {
                cfg.initial_grants.push(InitialGrant {
                    name: "budget".to_string(),
                    kind: GrantKind::BudgetLimits(KernelLimits {
                        fuel: u64::MAX,
                        mem: win,
                        tasks: u64::MAX,
                        lanes: u32::MAX,
                    }),
                });
                if let Some(Ok(child_mod)) = temen_ir::child_image(module) {
                    let child_engine = compile_for_backend(backend, &child_mod, code_cache)?;
                    cfg.initial_grants.push(InitialGrant {
                        name: "child".to_string(),
                        kind: GrantKind::Module(child_engine),
                    });
                }
            }
        }
    }

    for (name, cap) in extra_caps {
        let _ = wire_host_cap(
            backend,
            win,
            name,
            cap,
            false,
            code_cache,
            &mut cfg,
            &mut router,
            &mut iface_adapters,
            &mut shared_handles,
            &mut next_inner_handle,
            &mut posix_attached,
            &mut pipe_handles,
        )?;
    }

    cfg.caps = Arc::new(router);
    std_pb.attach_domain_control(&mut cfg);

    if let Some((posix, terminal)) = posix_attached {
        if terminal {
            posix.enable_terminal_runtime();
        }
        posix.configure_run(&mut cfg);
        if matches!(backend, Backend::Jit) {
            cfg.fork_transform = Some(Arc::new(posix_fork_transform));
        }
    }

    Some(NativeRunSetup {
        cfg,
        outputs: NativeOutputs {
            std_pb,
            iface_adapters,
        },
    })
}

/// Execute a bare (non-powerbox) kernel function `fidx` on `temen-runtime` (`Engine::Cranelift`).
pub(crate) fn run_kernel_func_native(
    module: &Module,
    fidx: temen_ir::FuncIdx,
    args: &[i64],
    limits: &Limits,
) -> Result<Vec<Value>, String> {
    let _pool = PoolGuard::acquire(module)?;
    let engine = compile_cranelift(module).map_err(|e| format!("JIT compile failed: {e}"))?;
    note_cutover();
    let has_deadline = limits.deadline.is_some_and(|d| !d.is_zero());
    let cfg = RuntimeConfig {
        limits: kernel_limits(limits),
        mode: RunMode::Parallel,
        reserved_size_log2: Some(temen_ir::default_reserved_log2()),
        deadline: limits.deadline,
        ..RuntimeConfig::default()
    };
    let out = runtime_run(engine, fidx, args, cfg);
    let window_refused = is_window_refused(module, &out);
    let results = &module.funcs[fidx as usize].results;
    match outcome_from_runtime(
        results,
        out.exit,
        has_deadline,
        window_refused,
        &out.trap_backtrace,
    ) {
        Ok(Outcome::Returned(vals)) => Ok(vals),
        Ok(Outcome::Exited(code)) => Err(format!("kernel called Exit({code})")),
        Err(e) => Err(e),
    }
}

/// Execute a bare (non-powerbox) kernel entry (func 0) on `temen-runtime` (`Engine::Cranelift`).
pub(crate) fn run_kernel_native(
    module: &Module,
    args: &[i64],
    limits: &Limits,
) -> Result<Vec<Value>, String> {
    run_kernel_func_native(module, 0, args, limits)
}

/// Execute an `Instance` powerbox entry natively on `temen-runtime` (`Bytecode` Coop/Parallel or
/// `Cranelift`). Returns `None` only if the run requires `Backend::TreeWalk` or an unmigrated
/// opaque `HostCap::custom`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn try_run_instance_native(
    backend: Backend,
    inst: &Instance,
    module: &Module,
    config: &RunConfig,
    args_blob: Option<Vec<u8>>,
    extra_caps: &[(&str, HostCap)],
    parallel: bool,
) -> Option<Result<Run, String>> {
    try_run_instance_native_with_stdio(
        backend, inst, module, config, args_blob, extra_caps, parallel, false,
    )
}

/// Like [`try_run_instance_native`], optionally wiring live interactive host stdin/stdout onto
/// [`StdPowerbox`] (for `temen-run --interactive`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn try_run_instance_native_with_stdio(
    backend: Backend,
    inst: &Instance,
    module: &Module,
    config: &RunConfig,
    args_blob: Option<Vec<u8>>,
    extra_caps: &[(&str, HostCap)],
    parallel: bool,
    live_stdio: bool,
) -> Option<Result<Run, String>> {
    if matches!(backend, Backend::TreeWalk) {
        return None;
    }
    let code_cache = config
        .jit_code
        .as_ref()
        .map(crate::JitCodeCache::runtime_cache);
    let try_build = |b: Backend| {
        let mut setup = build_native_setup(
            b,
            inst,
            module,
            &config.stdin,
            &config.limits,
            args_blob.clone(),
            extra_caps,
            parallel,
            code_cache,
        )?;
        setup.cfg.attestation = config.attestation;
        let engine = match setup.cfg.fork_transform.as_ref() {
            Some(tf) => compile_for_backend_with_fork(b, module, code_cache, tf)?,
            None => compile_for_backend(b, module, code_cache)?,
        };
        Some((engine, setup))
    };
    let (engine, setup) = match backend {
        Backend::Jit => try_build(Backend::Jit).or_else(|| try_build(Backend::Bytecode))?,
        other => try_build(other)?,
    };
    if live_stdio {
        use std::io::{BufRead, Write};
        setup.outputs.std_pb.set_stdin_source(|| {
            let mut line = Vec::new();
            let _ = std::io::stdin().lock().read_until(b'\n', &mut line);
            Some(line)
        });
        setup.outputs.std_pb.set_stdout_tee(|bytes| {
            let mut out = std::io::stdout().lock();
            out.write_all(bytes).ok();
            out.flush().ok();
        });
    }
    let _pool = match PoolGuard::acquire(module) {
        Ok(p) => p,
        Err(e) => return Some(Err(e)),
    };
    note_cutover();
    let has_deadline = config.limits.deadline.is_some_and(|d| !d.is_zero());
    let entry_func = engine.fork_entry().unwrap_or(0);
    let out = runtime_run(engine, entry_func, &[], setup.cfg);
    publish_runtime_twin_traps(&out.twin_traps);
    let window_refused = is_window_refused(module, &out);
    let (stdout, stderr) = setup.outputs.drain_outputs();
    let results = if out.result_types.is_empty() {
        &module.funcs[0].results
    } else {
        &out.result_types
    };
    Some(
        match outcome_from_runtime(
            results,
            out.exit,
            has_deadline,
            window_refused,
            &out.trap_backtrace,
        ) {
            Ok(outcome) => Ok(Run {
                outcome,
                stdout,
                stderr,
                notes: Vec::new(),
            }),
            Err(e) => Err(crate::trap_err_with_output(e, &stdout, &stderr)),
        },
    )
}

/// Reusable build-once/run-many powerbox program backed 100% by `temen-runtime`
/// (`Engine::Cranelift`, zero `unsafe`, zero legacy `CompiledModule`).
pub(crate) struct RuntimePowerboxProgram {
    inst: Instance,
    engine: Engine,
}

impl RuntimePowerboxProgram {
    pub(crate) fn compile(inst: Instance) -> Result<Self, String> {
        let engine =
            compile_cranelift(&inst.module).map_err(|e| format!("JIT compile failed: {e}"))?;
        Ok(Self { inst, engine })
    }

    pub(crate) fn run(&mut self, stdin: &[u8]) -> Result<Run, String> {
        let _pool = PoolGuard::acquire(&self.inst.module)?;
        let setup = build_native_setup(
            Backend::Jit,
            &self.inst,
            &self.inst.module,
            stdin,
            &Limits::default(),
            None,
            &[],
            true,
            None,
        )
        .ok_or_else(|| "PowerboxProgram: unsupported powerbox configuration".to_string())?;
        note_cutover();
        let out = runtime_run(self.engine.clone(), 0, &[], setup.cfg);
        let window_refused = is_window_refused(&self.inst.module, &out);
        let (stdout, stderr) = setup.outputs.drain_outputs();
        let outcome = match outcome_from_runtime(
            &self.inst.module.funcs[0].results,
            out.exit,
            false,
            window_refused,
            &out.trap_backtrace,
        ) {
            Ok(o) => o,
            Err(e) => return Err(crate::trap_err_with_output(e, &stdout, &stderr)),
        };
        Ok(Run {
            outcome,
            stdout,
            stderr,
            notes: Vec::new(),
        })
    }
}

/// Persistent reactor session backed natively by `temen_runtime::DomainSession`.
pub(crate) struct RuntimeSession {
    _pool: PoolGuard,
    session: DomainSession,
    outputs: NativeOutputs,
    module: Module,
    entry_sp: u64,
    snap: Vec<u8>,
    stderr_cache: Vec<u8>,
    has_deadline: bool,
}

impl RuntimeSession {
    pub(crate) fn try_start(
        backend: Backend,
        inst: &Instance,
        module: &Module,
        config: &RunConfig,
        entry_sp: u64,
    ) -> Option<Result<Box<Self>, String>> {
        if matches!(backend, Backend::TreeWalk) {
            return None;
        }
        let code_cache = config
            .jit_code
            .as_ref()
            .map(crate::JitCodeCache::runtime_cache);
        let try_build = |b: Backend| {
            let setup = build_native_setup(
                b,
                inst,
                module,
                &config.stdin,
                &config.limits,
                None,
                &[],
                matches!(b, Backend::Jit),
                code_cache,
            )?;
            let engine = match setup.cfg.fork_transform.as_ref() {
                Some(tf) => compile_for_backend_with_fork(b, module, code_cache, tf)?,
                None => compile_for_backend(b, module, code_cache)?,
            };
            Some((engine, setup))
        };
        let (engine, setup) = match backend {
            Backend::Jit => try_build(Backend::Jit).or_else(|| try_build(Backend::Bytecode))?,
            other => try_build(other)?,
        };
        let pool = match PoolGuard::acquire(module) {
            Ok(p) => p,
            Err(e) => return Some(Err(e)),
        };
        note_cutover();
        let has_deadline = config.limits.deadline.is_some_and(|d| !d.is_zero());
        let entry_func = engine.fork_entry().unwrap_or(0);
        let mut session = match DomainSession::new(engine, setup.cfg) {
            Ok(s) => s,
            Err(KernelTrap::MemoryFault) if module.memory.is_some() => {
                return Some(Err(crate::no_room_for_run()))
            }
            Err(t) => return Some(Err(format!("guest trapped ({t:?}) — detect-and-kill (§5)"))),
        };
        let out = session.call_func(entry_func, &[]);
        let window_refused = is_window_refused(module, &out);
        if let Err(e) = outcome_from_runtime(
            &module.funcs[0].results,
            out.exit,
            has_deadline,
            window_refused,
            &out.trap_backtrace,
        ) {
            return Some(Err(e));
        }
        let snap = snapshot_low_window(out.memory.as_deref(), crate::REACTOR_SNAP_CAP);
        let (_, stderr_cache) = setup.outputs.peek_outputs();
        Some(Ok(Box::new(Self {
            _pool: pool,
            session,
            outputs: setup.outputs,
            module: module.clone(),
            entry_sp,
            snap,
            stderr_cache,
            has_deadline,
        })))
    }

    pub(crate) fn call_export(&mut self, name: &str, args: &[Value]) -> Result<Vec<Value>, String> {
        let fidx = self
            .module
            .resolve_export(name)
            .ok_or_else(|| format!("no export named `{name}`"))?;
        note_cutover();
        let mut slots = Vec::with_capacity(args.len() + 1);
        slots.push(self.entry_sp as i64);
        for &v in args {
            slots.push(crate::value_slot(v));
        }
        let out = self.session.call_func(fidx, &slots);
        let window_refused = is_window_refused(&self.module, &out);
        self.snap = snapshot_low_window(out.memory.as_deref(), crate::REACTOR_SNAP_CAP);
        let (_, stderr) = self.outputs.peek_outputs();
        self.stderr_cache = stderr;
        match outcome_from_runtime(
            &self.module.funcs[fidx as usize].results,
            out.exit,
            self.has_deadline,
            window_refused,
            &out.trap_backtrace,
        )? {
            Outcome::Returned(v) => Ok(v),
            Outcome::Exited(code) => Err(format!("export `{name}` called Exit({code})")),
        }
    }

    pub(crate) fn snap(&self) -> &[u8] {
        &self.snap
    }

    pub(crate) fn stdout(&self) -> Vec<u8> {
        self.outputs.peek_outputs().0
    }

    pub(crate) fn stderr(&self) -> &[u8] {
        &self.stderr_cache
    }
}

/// Auto-instrument a POSIX module for Cranelift `fork()` via `temen_durable::TransformOpts::fork`
/// when it declares a `ShadowArena` (`region_fits(0)`), is not already durable-instrumented, and
/// contains at least one POSIX `fork` call site (`CallImport` resolving to `OP_FORK`, or
/// `CallCap(CAP_POSIX, OP_FORK)`).
fn posix_fork_transform(m: &Module) -> Option<(Module, u32)> {
    let arena = m.memory?.shadow?;
    if !arena.region_fits(0) {
        return None;
    }
    let already_instrumented = m.funcs.iter().any(|f| {
        f.blocks.iter().any(|b| {
            b.insts
                .iter()
                .any(|i| matches!(i, temen_ir::Inst::DurableShadowBase))
        })
    });
    if already_instrumented {
        return None;
    }
    let fork_imports: Vec<u32> = m
        .imports
        .iter()
        .enumerate()
        .filter_map(|(idx, im)| {
            temen_posix::resolve_import(&im.name)
                .or_else(|| temen_posix::resolve(&im.name))
                .is_some_and(|c| c.op == temen_posix::OP_FORK)
                .then_some(idx as u32)
        })
        .collect();
    let is_fork_inst = |inst: &temen_ir::Inst| match inst {
        temen_ir::Inst::CallImport(c) => fork_imports.contains(&c.import),
        temen_ir::Inst::CallSym(c) => fork_imports.contains(&c.import),
        temen_ir::Inst::CapCall(c) => {
            c.type_id == temen_ir::cap_id::HOST_PROC && c.op == temen_posix::OP_FORK
        }
        _ => false,
    };
    let has_site = m
        .funcs
        .iter()
        .any(|f| f.blocks.iter().any(|b| b.insts.iter().any(is_fork_inst)));
    if !has_site {
        return None;
    }
    let t = temen_durable::transform(m, &temen_durable::TransformOpts::fork(&is_fork_inst)).ok()?;
    Some((t.module, t.body[0]))
}

fn compile_for_backend_with_fork(
    backend: Backend,
    m: &Module,
    code_cache: Option<&Arc<CodeCache>>,
    fork_tf: &temen_runtime::ForkTransformFn,
) -> Option<Engine> {
    match backend {
        Backend::TreeWalk => None,
        Backend::Bytecode => compile_for_backend(backend, m, code_cache),
        Backend::Jit => match code_cache {
            Some(cache) => cache
                .get_or_compile_cranelift_fork(
                    m,
                    temen_jit::kernel_engine::BoundMode::DynamicVmCtx,
                    fork_tf,
                )
                .ok(),
            None => match fork_tf(m) {
                Some((inst, entry)) => temen_runtime::compile_cranelift_with_opts(
                    &inst,
                    temen_jit::kernel_engine::BoundMode::DynamicVmCtx,
                    false,
                    Some(entry),
                )
                .ok(),
                None => compile_cranelift(m).ok(),
            },
        },
    }
}

/// Run a no-C Nim / POSIX program natively on `temen-runtime` (`Backend::Bytecode` or
/// `Backend::Jit`), sharing `jit_code`'s `CodeCache` across root, `exec.commands`, and
/// `ModuleLoader` built programs.
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_nim_noc_native(
    module: &Module,
    posix: &temen_posix::Posix,
    argv: &[String],
    exec: &crate::ExecGrants<'_>,
    backend: Backend,
    jit_code: Option<&crate::JitCodeCache>,
    cpus: Option<usize>,
) -> Option<Result<Outcome, String>> {
    if matches!(backend, Backend::TreeWalk) {
        return None;
    }
    let code_cache = jit_code.map(crate::JitCodeCache::runtime_cache);
    let fork_tf: temen_runtime::ForkTransformFn = Arc::new(posix_fork_transform);
    type CompiledCmds<'a> = Vec<(Engine, &'a [String])>;
    let try_compile_all = |b: Backend| -> Option<(Engine, CompiledCmds<'_>, Backend)> {
        let engine = compile_for_backend_with_fork(b, module, code_cache, &fork_tf)?;
        let mut compiled_cmds = Vec::with_capacity(exec.commands.len());
        for (cmd, paths) in exec.commands {
            let cmd_eng = compile_for_backend_with_fork(b, cmd.module(), code_cache, &fork_tf)?;
            compiled_cmds.push((cmd_eng, paths.as_slice()));
        }
        Some((engine, compiled_cmds, b))
    };
    let (engine, compiled_cmds, effective_backend) = match backend {
        Backend::Jit => match try_compile_all(Backend::Jit)
            .or_else(|| try_compile_all(Backend::Bytecode))
        {
            Some(v) => v,
            None => {
                return Some(Err(
                    "neither Cranelift nor bytecode admits this module or its commands".to_string(),
                ));
            }
        },
        other => match try_compile_all(other) {
            Some(v) => v,
            None => {
                return Some(Err(
                    "the bytecode engine does not admit this module or its commands".to_string(),
                ));
            }
        },
    };
    let args_cfg = RunConfig {
        args: argv.iter().map(|a| a.as_bytes().to_vec()).collect(),
        ..RunConfig::default()
    };
    let args_blob = match args_cfg.args_blob() {
        Ok(b) => b,
        Err(e) => return Some(Err(e)),
    };
    for (cmd_eng, paths) in compiled_cmds {
        for path in paths {
            posix.register_runtime_executable(path, cmd_eng.clone());
        }
    }
    let _pool = match PoolGuard::acquire(module) {
        Ok(p) => p,
        Err(e) => return Some(Err(e)),
    };
    let lanes = cpus.map_or(KernelLimits::default().lanes, |n| {
        u32::try_from(n).unwrap_or(u32::MAX).max(1)
    });
    let mut cfg = RuntimeConfig {
        limits: KernelLimits {
            fuel: u64::MAX,
            mem: u64::MAX,
            tasks: u64::MAX,
            lanes,
        },
        mode: if matches!(effective_backend, Backend::Jit) {
            RunMode::Parallel
        } else {
            RunMode::Cooperative
        },
        reserved_size_log2: Some(temen_ir::default_reserved_log2()),
        args_blob,
        code_cache: code_cache.cloned(),
        fork_transform: matches!(effective_backend, Backend::Jit).then_some(fork_tf),
        ..RuntimeConfig::default()
    };
    cfg.initial_grants.push(InitialGrant {
        name: "memory".to_string(),
        kind: GrantKind::AddressSpace {
            base: 0,
            size: u64::MAX,
        },
    });
    if exec.built {
        cfg.initial_grants.push(InitialGrant {
            name: "module_loader".to_string(),
            kind: GrantKind::ModuleLoader,
        });
    }
    posix.configure_run(&mut cfg);
    note_cutover();
    let entry_func = engine.fork_entry().unwrap_or(0);
    let out = runtime_run(engine, entry_func, &[], cfg);
    publish_runtime_twin_traps(&out.twin_traps);
    let window_refused = is_window_refused(module, &out);
    Some(outcome_from_runtime(
        &module.funcs[0].results,
        out.exit,
        false,
        window_refused,
        &out.trap_backtrace,
    ))
}

/// Native `temen-runtime` backing for [`crate::CoopSession`] (`CoopPump` for cooperative sessions
/// and `ParallelRun` with `pump = true` for `config.parallel`).
pub(crate) struct RuntimeCoopSession {
    _pool: PoolGuard,
    driver: RuntimeCoopDriver,
    module: Module,
    hub: Option<Arc<DeclaredCapHub>>,
    has_deadline: bool,
}

enum RuntimeCoopDriver {
    Coop(Box<CoopPump>),
    Parallel(Box<ParallelRun>),
}

impl RuntimeCoopSession {
    pub(crate) fn open(
        inst: &Instance,
        module: &Module,
        config: &RunConfig,
        extra_caps: &[(&str, HostCap)],
    ) -> Result<Self, String> {
        let args_blob = config.args_blob()?;
        let mut setup = build_native_setup(
            Backend::Bytecode,
            inst,
            module,
            &config.stdin,
            &config.limits,
            args_blob,
            extra_caps,
            config.parallel,
            None,
        )
        .ok_or_else(|| {
            "session uses a legacy HostCap::custom closure not supported on temen-runtime"
                .to_string()
        })?;
        setup.cfg.external_wake = true;
        let hub = setup.cfg.declared_caps.clone();
        let engine = compile_bytecode(module).map_err(|_| {
            "module outside the session's executor (an op outside the bytecode engine's subset)"
                .to_string()
        })?;
        let pool = PoolGuard::acquire(module)?;
        let driver = if config.parallel {
            let run = ParallelRun::new(engine, 0, &[], setup.cfg, true)
                .map_err(|t| format!("guest trapped while scheduling ({t:?})"))?;
            RuntimeCoopDriver::Parallel(Box::new(run))
        } else {
            let pump = CoopPump::new(engine, 0, &[], setup.cfg)
                .map_err(|t| format!("guest trapped while scheduling ({t:?})"))?;
            RuntimeCoopDriver::Coop(Box::new(pump))
        };
        note_cutover();
        Ok(Self {
            _pool: pool,
            driver,
            module: module.clone(),
            hub,
            has_deadline: config.limits.deadline.is_some_and(|d| !d.is_zero()),
        })
    }

    pub(crate) fn pump(&mut self) -> Result<crate::SessionStep, String> {
        let results = &self.module.funcs[0].results;
        match &mut self.driver {
            RuntimeCoopDriver::Coop(pump) => match pump.pump() {
                PumpStep::Idle { next_deadline_ns } => Ok(crate::SessionStep::Idle {
                    timer: next_deadline_ns,
                }),
                PumpStep::CapPark { id } => Ok(crate::SessionStep::CapPark { id }),
                PumpStep::Done(out) => {
                    let window_refused = is_window_refused(&self.module, &out);
                    outcome_from_runtime(
                        results,
                        out.exit,
                        self.has_deadline,
                        window_refused,
                        &out.trap_backtrace,
                    )
                    .map(crate::SessionStep::Done)
                }
                _ => Err("unexpected tier-up event on a cooperative session".to_string()),
            },
            RuntimeCoopDriver::Parallel(run) => loop {
                match run.step() {
                    ParallelStep::Paused => continue,
                    ParallelStep::Idle => return Ok(crate::SessionStep::Idle { timer: None }),
                    ParallelStep::CapPark { id } => return Ok(crate::SessionStep::CapPark { id }),
                    ParallelStep::Done(out) => {
                        let window_refused = is_window_refused(&self.module, &out);
                        return outcome_from_runtime(
                            results,
                            out.exit,
                            self.has_deadline,
                            window_refused,
                            &out.trap_backtrace,
                        )
                        .map(crate::SessionStep::Done);
                    }
                }
            },
        }
    }

    pub(crate) fn pass_time(&mut self, ns: u64) {
        if let RuntimeCoopDriver::Coop(pump) = &mut self.driver {
            pump.pass_time(ns);
        }
    }

    pub(crate) fn waits(&self) -> Arc<temen_kernel::WaitIndex> {
        match &self.driver {
            RuntimeCoopDriver::Coop(pump) => pump.waits(),
            RuntimeCoopDriver::Parallel(run) => Arc::clone(run.waits()),
        }
    }

    pub(crate) fn answer_cap(&self, id: u64, value: i64) -> bool {
        let Some(ref hub) = self.hub else {
            return false;
        };
        let waits = self.waits();
        hub.provide_cap(id, value, Some(&waits))
    }
}

/// Shared translation from a legacy [`temen_interp::Host`] powerbox into a native
/// `temen-runtime` [`RuntimeConfig`] + [`StdPowerbox`] (used by both [`crate::JitSession`] and
/// [`crate::held::hold`], Invariant #15).
///
/// Preserves exact slot-to-handle numbering (`pack(slot, gen)`), names/aliases, import bindings,
/// pre-granted `Module` capabilities (compiled on Cranelift), `Budget` ceilings, §22 `Jit` tables,
/// `Instantiator`, `ModuleLoader`, `AddressSpace`, `FreezeAuthority`, `Blocking`, and stdio/exit/
/// clock streams.
pub(crate) fn translate_host_to_runtime(
    base: &Module,
    reserved_log2: u8,
    table_reserve_log2: u8,
    fuel_limit: u64,
    held: bool,
    host: &mut Host,
) -> Result<(RuntimeConfig, Arc<StdPowerbox>), temen_jit::JitError> {
    use std::collections::BTreeMap;
    use temen_interp::{DurableBinding, NonDurableKind, StreamRole};
    use temen_runtime::{
        BlockingState, STD_HANDLE_CLOCK, STD_HANDLE_EXIT, STD_HANDLE_STDERR, STD_HANDLE_STDIN,
        STD_HANDLE_STDOUT,
    };

    let mut names_by_slot: HashMap<u32, Vec<String>> = HashMap::new();
    for (name, handle) in host.cap_names() {
        let slot = temen_ir::handles::slot_of(*handle) as u32;
        names_by_slot.entry(slot).or_default().push(name.clone());
    }

    // Extract any pre-granted `Module` capabilities before `drain_non_durable` clears their slots.
    let mut modules_by_slot: HashMap<u32, Arc<Module>> = HashMap::new();
    for (slot, &gen) in host.slot_generations().iter().enumerate() {
        if gen > 0 {
            let h = temen_ir::handles::pack(slot as u32, gen);
            if let Some(child_mod) = host.spawn_module(h) {
                modules_by_slot.insert(slot as u32, child_mod);
            }
        }
    }

    let mut host_procs_by_slot: HashMap<u32, temen_interp::ProcHandler> =
        host.take_host_procs().into_iter().collect();
    let host_completions = host.completions();
    let op_results = collect_host_proc_op_results(base);
    let mut offload_waitables: Vec<temen_kernel::WaitableId> = Vec::new();
    let mut host_proc_routes: Vec<(i32, Arc<dyn CapHandler>)> = Vec::new();
    let mut next_inner_handle = 100i32;

    let mut install_host_proc = |slot: u32| -> Result<GrantKind, temen_jit::JitError> {
        let handler = host_procs_by_slot
            .remove(&slot)
            .ok_or(temen_jit::JitError::Unsupported(
                "missing HostProc in temen-runtime bridge",
            ))?;
        let inner_handle = next_inner_handle;
        next_inner_handle += 1;
        let adapter: Arc<dyn CapHandler> = match handler {
            temen_interp::ProcHandler::Sync(f) | temen_interp::ProcHandler::Minting(f) => {
                Arc::new(ExternalProcAdapter {
                    proc_fn: Mutex::new(f),
                })
            }
            temen_interp::ProcHandler::Unlocked(f) => Arc::new(UnlockedProcAdapter { proc_fn: f }),
            temen_interp::ProcHandler::Offloadable(f)
            | temen_interp::ProcHandler::HostAnswered(f) => {
                let waitable = OffloadProcAdapter::alloc_waitable();
                offload_waitables.push(waitable);
                Arc::new(OffloadProcAdapter {
                    proc_fn: Mutex::new(f),
                    completions: Arc::clone(&host_completions),
                    waitable,
                    pending: Mutex::new(HashMap::new()),
                    op_results: op_results.clone(),
                })
            }
        };
        host_proc_routes.push((inner_handle, adapter));
        Ok(GrantKind::Host {
            type_id: cap_id::HOST_PROC,
            inner_handle,
        })
    };

    let durable_budgets: HashMap<u32, temen_interp::DurableBudget> = host
        .capture_durable_budgets()
        .into_iter()
        .map(|b| (b.key, b))
        .collect();

    let mut grants_by_slot: BTreeMap<u32, GrantKind> = BTreeMap::new();
    let drained = host.drain_non_durable();
    for nd in drained {
        let kind = match nd.kind {
            NonDurableKind::Blocking => {
                GrantKind::Blocking(BlockingState::new(std::time::Duration::ZERO))
            }
            NonDurableKind::ModuleLoader => GrantKind::ModuleLoader,
            NonDurableKind::Module => {
                let child_mod = modules_by_slot
                    .remove(&nd.slot)
                    .ok_or(temen_jit::JitError::Unsupported("missing Module grant"))?;
                let child_eng = compile_cranelift(&child_mod)
                    .map_err(|_| temen_jit::JitError::Unsupported("child Cranelift compile"))?;
                GrantKind::Module(child_eng)
            }
            NonDurableKind::HostProc => install_host_proc(nd.slot)?,
            _ => {
                return Err(temen_jit::JitError::Unsupported(
                    "non-durable handle in temen-runtime bridge",
                ));
            }
        };
        grants_by_slot.insert(nd.slot, kind);
    }

    let handles = host.capture_durable_handles().map_err(|_| {
        temen_jit::JitError::Unsupported("non-durable handle in temen-runtime bridge")
    })?;
    let mut regions_by_key: HashMap<usize, Arc<temen_runtime::RuntimeSharedRegion>> =
        HashMap::new();
    let mut bridge_region = |region_id: u32| -> Result<
        Arc<temen_runtime::RuntimeSharedRegion>,
        temen_jit::JitError,
    > {
        let backing = host
            .region(region_id)
            .ok_or(temen_jit::JitError::Unsupported(
                "missing SharedRegion backing in temen-runtime bridge",
            ))?;
        let key = host.region_key(region_id).unwrap_or(region_id as usize);
        if let Some(existing) = regions_by_key.get(&key) {
            return Ok(Arc::clone(existing));
        }
        let bytes: Vec<u8> = (0..backing.size()).map(|o| backing.read_byte(o)).collect();
        let reg =
            temen_runtime::Runtime::new_shared_region_from_bytes(&bytes, backing.outside_writers())
                .map_err(|_| temen_jit::JitError::Unsupported("SharedRegion allocation failed"))?;
        regions_by_key.insert(key, Arc::clone(&reg));
        Ok(reg)
    };
    for dh in &handles {
        let kind = match &dh.binding {
            DurableBinding::Stream {
                role: StreamRole::In,
                ..
            } => GrantKind::Host {
                type_id: cap_id::STREAM,
                inner_handle: STD_HANDLE_STDIN,
            },
            DurableBinding::Stream {
                role: StreamRole::Out,
                ..
            } => GrantKind::Host {
                type_id: cap_id::STREAM,
                inner_handle: STD_HANDLE_STDOUT,
            },
            DurableBinding::Stream {
                role: StreamRole::Err,
                ..
            } => GrantKind::Host {
                type_id: cap_id::STREAM,
                inner_handle: STD_HANDLE_STDERR,
            },
            DurableBinding::Exit => GrantKind::Host {
                type_id: cap_id::EXIT,
                inner_handle: STD_HANDLE_EXIT,
            },
            DurableBinding::Clock => GrantKind::Host {
                type_id: cap_id::CLOCK,
                inner_handle: STD_HANDLE_CLOCK,
            },
            DurableBinding::AddressSpace { base, size } => GrantKind::AddressSpace {
                base: *base,
                size: *size,
            },
            DurableBinding::Instantiator => GrantKind::Instantiator,
            DurableBinding::FreezeAuthority => GrantKind::FreezeAuthority,
            DurableBinding::JitTable { .. } => {
                GrantKind::Jit(JitGrantConfig::new(table_reserve_log2))
            }
            DurableBinding::PipeEnd { pipe, write } => GrantKind::PipeEnd {
                pipe_group: u64::from(*pipe),
                is_write: *write,
                cap: 0,
            },
            DurableBinding::SharedRegion { region } => {
                GrantKind::SharedRegion(bridge_region(*region)?)
            }
            DurableBinding::RegionPost { region, off, badge } => GrantKind::RegionPost {
                region: bridge_region(*region)?,
                off: *off,
                badge: *badge,
            },
            DurableBinding::Module { .. } => {
                let child_mod = modules_by_slot
                    .remove(&dh.slot)
                    .ok_or(temen_jit::JitError::Unsupported("missing Module grant"))?;
                let child_eng = compile_cranelift(&child_mod)
                    .map_err(|_| temen_jit::JitError::Unsupported("child Cranelift compile"))?;
                GrantKind::Module(child_eng)
            }
            DurableBinding::Named { .. } => install_host_proc(dh.slot)?,
            DurableBinding::Budget { node } => {
                if let Some(db) = durable_budgets.get(node) {
                    let dim_u64 = |v: i64| if v < 0 { u64::MAX } else { v as u64 };
                    let dim_u32 = |v: i64| {
                        if v < 0 {
                            u32::MAX
                        } else {
                            (v as u64).min(u32::MAX as u64) as u32
                        }
                    };
                    GrantKind::BudgetLimits(KernelLimits {
                        mem: dim_u64(db.ceiling.mem),
                        fuel: dim_u64(db.ceiling.fuel),
                        tasks: dim_u64(db.ceiling.spawn),
                        lanes: dim_u32(db.ceiling.lane),
                    })
                } else {
                    GrantKind::Budget(temen_kernel::BudgetId::ROOT)
                }
            }
            _ => {
                return Err(temen_jit::JitError::Unsupported(
                    "unsupported handle kind in temen-runtime bridge",
                ));
            }
        };
        grants_by_slot.insert(dh.slot, kind);
    }

    let std_pb = StdPowerbox::new(host.stdin.clone());
    std_pb.set_stepping_clock_ns(host.clock_ns, 1);
    if host.is_stdin_blocking() {
        std_pb.set_stdin_blocking(true);
    }
    if let Some(mut src) = host.take_stdin_source() {
        std_pb.set_stdin_source(move || (src)());
    }
    if let Some(tee) = host.take_stream_tee() {
        let out_tee = Arc::clone(&tee);
        std_pb.set_stdout_tee(move |bytes| {
            let mut f = out_tee.lock().unwrap_or_else(|e| e.into_inner());
            (f)(StreamRole::Out, bytes);
        });
        std_pb.set_stderr_tee(move |bytes| {
            let mut f = tee.lock().unwrap_or_else(|e| e.into_inner());
            (f)(StreamRole::Err, bytes);
        });
    }

    let mut router = CapRouter::new();
    let std_handler: Arc<dyn CapHandler> = Arc::clone(&std_pb) as Arc<dyn CapHandler>;
    router.route_type(cap_id::STREAM, Arc::clone(&std_handler));
    router.route_type(cap_id::EXIT, Arc::clone(&std_handler));
    router.route_type(cap_id::CLOCK, std_handler);
    for (inner_handle, adapter) in host_proc_routes {
        router.route_handle(cap_id::HOST_PROC, inner_handle, adapter);
    }

    let (own_mem, own_channel, own_spawn) = host.own_budget_ceilings();
    let dim_u64 = |v: i64| if v < 0 { u64::MAX } else { v as u64 };
    let root_mem = dim_u64(own_mem).min(dim_u64(own_channel));
    let root_tasks = dim_u64(own_spawn);
    let root_lanes = if host.lane_cap() < 0 {
        u32::MAX
    } else {
        (host.lane_cap() as u64).min(u32::MAX as u64) as u32
    };

    let att = host.attestation();
    let mut cfg = RuntimeConfig {
        limits: KernelLimits {
            fuel: fuel_limit,
            mem: root_mem,
            tasks: root_tasks,
            lanes: root_lanes,
        },
        mode: RunMode::Parallel,
        caps: Arc::new(router),
        reserved_size_log2: Some(reserved_log2),
        workers: host.configured_workers(),
        held,
        attestation: Some(temen_runtime::Attestation {
            tier: att.tier,
            window_exposed: att.window_exposed,
            freeze_exposed: att.freeze_exposed,
        }),
        ..RuntimeConfig::default()
    };
    std_pb.attach_domain_control(&mut cfg);
    if !offload_waitables.is_empty() {
        cfg.external_wake = true;
        let prev_cb = cfg.on_domain_created.take();
        let comps = Arc::clone(&host_completions);
        cfg.on_domain_created = Some(Arc::new(move |id, ctl| {
            let ctl_wake = ctl.clone();
            let wids = offload_waitables.clone();
            comps.set_notify(Some(Arc::new(move || {
                for &wid in &wids {
                    ctl_wake.notify_object_all(wid, temen_kernel::WakeReason::Ready);
                }
            })));
            if let Some(ref prev) = prev_cb {
                prev(id, ctl);
            }
        }));
    }

    let mut primary_name_by_slot: HashMap<u32, String> = HashMap::new();
    for (slot, kind) in grants_by_slot {
        let mut slot_names = names_by_slot.remove(&slot).unwrap_or_default();
        let primary = if slot_names.is_empty() {
            format!("__host_slot_{slot}")
        } else {
            slot_names.remove(0)
        };
        for alias in slot_names {
            cfg.grant_aliases.push((alias, primary.clone()));
        }
        primary_name_by_slot.insert(slot, primary.clone());
        cfg.initial_grants.push(InitialGrant {
            name: primary,
            kind,
        });
    }

    if !base.imports.is_empty() {
        let mut rules = Vec::with_capacity(base.imports.len());
        let mut any_rule = false;
        for i in 0..base.imports.len() {
            let rule = host.import_binding(i as u32).and_then(|b| {
                if !b.bound {
                    return None;
                }
                let slot = temen_ir::handles::slot_of(b.handle) as u32;
                let grant_name = primary_name_by_slot.get(&slot)?.clone();
                any_rule = true;
                Some(ImportSlotRule::NamedOp {
                    grant_name,
                    op: b.op,
                })
            });
            rules.push(rule);
        }
        if any_rule {
            cfg.import_slot_rules = rules;
        }
    }

    Ok((cfg, std_pb))
}

/// Execute a configured legacy `&mut Host` on `temen-runtime` (`Engine::Cranelift`, falling back
/// to `Engine::Bytecode` if Cranelift declines the module), syncing stdout/stderr/notes/clock back
/// onto `host` (`#3234` Stage 3b-9 — replaces legacy `run_jit` / `jit_proc::run_root`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_host_on_runtime(
    m: &Module,
    slots: &[i64],
    host: &mut Host,
    limits: &Limits,
    init_mem: Option<&[u8]>,
    code: Option<&crate::JitCodeCache>,
) -> Result<(Outcome, Vec<String>), String> {
    limits.grant(host);
    let _pool = PoolGuard::acquire(m)?;
    let reserved_log2 = temen_ir::default_reserved_log2();
    let (mut cfg, std_pb) = translate_host_to_runtime(
        m,
        reserved_log2,
        crate::CLI_JIT_TABLE_LOG2,
        limits.fuel(),
        false,
        host,
    )
    .map_err(|e| format!("JIT compile failed: {e:?}"))?;
    let code_cache = code.map(crate::JitCodeCache::runtime_cache);
    cfg.deadline = limits.deadline;
    cfg.init_mem = init_mem.map(|b| b.to_vec());
    cfg.code_cache = code_cache.cloned();
    // Apply explicit `Limits` overrides (if tighter than what `Host::own_node` carried).
    let k_lim = kernel_limits(limits);
    cfg.limits.mem = cfg.limits.mem.min(k_lim.mem);
    cfg.limits.tasks = cfg.limits.tasks.min(k_lim.tasks);
    cfg.limits.fuel = k_lim.fuel;

    let engine = compile_for_backend(Backend::Jit, m, code_cache)
        .or_else(|| compile_for_backend(Backend::Bytecode, m, code_cache))
        .ok_or_else(|| {
            "JIT compile failed: Unsupported(\"module declined by temen-runtime\")".to_string()
        })?;

    note_cutover();
    let has_deadline = limits.deadline.is_some_and(|d| !d.is_zero());
    let out = runtime_run(engine, 0, slots, cfg);
    host.stdout.extend_from_slice(&std_pb.take_stdout());
    host.stderr.extend_from_slice(&std_pb.take_stderr());
    host.clock_ns = std_pb.current_clock_ns();
    let notes = out.notes.clone();
    let window_refused = is_window_refused(m, &out);
    let results = if out.result_types.is_empty() {
        &m.funcs[0].results
    } else {
        &out.result_types
    };
    let outcome = outcome_from_runtime(
        results,
        out.exit,
        has_deadline,
        window_refused,
        &out.trap_backtrace,
    )?;
    Ok((outcome, notes))
}
