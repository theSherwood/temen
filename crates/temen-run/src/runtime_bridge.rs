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

/// Reverse adapter exposing a guest-minted `temen_runtime::RuntimeSharedRegion` as a legacy
/// `temen_interp::SharedBacking` so `temen_snapshot::freeze_layout` captures its bytes and OS fd.
struct RuntimeRegionToInterpBridge(Arc<temen_runtime::RuntimeSharedRegion>);

impl temen_interp::SharedBacking for RuntimeRegionToInterpBridge {
    fn size(&self) -> u64 {
        temen_runtime::SharedBacking::len(self.0.as_ref())
    }

    fn read_byte(&self, off: u64) -> u8 {
        let mut b = [0u8; 1];
        temen_runtime::SharedBacking::read_into(self.0.as_ref(), off, &mut b);
        b[0]
    }

    fn write_byte(&self, off: u64, byte: u8) {
        temen_runtime::SharedBacking::write_from(self.0.as_ref(), off, &[byte]);
    }

    fn atomic(&self, off: u64, width: u32, f: &mut dyn FnMut(u64) -> Option<u64>) -> u64 {
        loop {
            let cur = temen_runtime::SharedBacking::atomic_load(self.0.as_ref(), off, width);
            let Some(next) = f(cur) else {
                return cur;
            };
            let prev = temen_runtime::SharedBacking::atomic_cmpxchg(
                self.0.as_ref(),
                off,
                width,
                cur,
                next,
            );
            if prev == cur {
                return prev;
            }
        }
    }

    fn outside_writers(&self) -> bool {
        temen_runtime::SharedBacking::outside_writers(self.0.as_ref())
    }

    fn os_fd(&self) -> Option<i32> {
        temen_runtime::SharedBacking::os_fd(self.0.as_ref())
    }

    fn os_section(&self) -> Option<isize> {
        temen_runtime::SharedBacking::os_section(self.0.as_ref())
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

/// Bridges a legacy `temen_interp::Host` `SignalSource` + `armed` flag into `temen-runtime`'s
/// 4-hook [`temen_kernel::LifecycleHooks`] and `DomainControl::arm_upcall` (`#3235`).
struct HostSignalHooks {
    door: Arc<dyn temen_interp::SignalSource + Send + Sync>,
    armed: Arc<std::sync::atomic::AtomicBool>,
    ctl: std::sync::OnceLock<temen_kernel::DomainControl>,
}

impl HostSignalHooks {
    fn sync_arm(&self) {
        if let Some(ctl) = self.ctl.get() {
            if self.armed.load(Ordering::Acquire) {
                ctl.arm_upcall();
            } else {
                ctl.disarm_upcall();
            }
        }
    }
}

impl temen_kernel::LifecycleHooks for HostSignalHooks {
    fn take_upcall(&self, _domain: DomainId) -> Option<(u32, i64, u64)> {
        match self.door.take_deliverable() {
            Some((handler, sig, sp)) => {
                self.sync_arm();
                Some((handler as u32, i64::from(sig), sp))
            }
            None => {
                if let Some(ctl) = self.ctl.get() {
                    ctl.disarm_upcall();
                }
                None
            }
        }
    }

    fn upcall_finished(&self, _domain: DomainId) {
        self.door.handler_returned();
        self.sync_arm();
    }
}

/// Thin `CapHandler` wrapping an embedder-owned read-only input pipe (`Host::grant_input_pipe`)
/// so filters spawned by `c_shell` read live bytes pushed by personalities during the run.
struct HostInputPipeAdapter {
    backing: Arc<Mutex<std::collections::VecDeque<u8>>>,
}

impl CapHandler for HostInputPipeAdapter {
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
            // op 0: Stream.read(buf_ptr, len) -> n | -errno
            0 => {
                if args.len() < 2 {
                    return CapOutcome::Trap(KernelTrap::Malformed);
                }
                let Some(mem) = mem else {
                    return CapOutcome::Ready(vec![temen_ir::errno::EFAULT]);
                };
                let ptr = args[0] as u64;
                let len = args[1].max(0) as usize;
                if len == 0 {
                    return CapOutcome::Ready(vec![0]);
                }
                let chunk: Vec<u8> = {
                    let mut q = self.backing.lock().unwrap_or_else(|e| e.into_inner());
                    let take = len.min(q.len());
                    q.drain(..take).collect()
                };
                if chunk.is_empty() {
                    return CapOutcome::Ready(vec![0]);
                }
                if mem.write_bytes(ptr, &chunk).is_err() {
                    return CapOutcome::Trap(KernelTrap::MemoryFault);
                }
                CapOutcome::Ready(vec![chunk.len() as i64])
            }
            // op 1: Stream.write -> read-only input pipe (`-EINVAL`, matching `temen-interp`)
            1 => CapOutcome::Ready(vec![temen_ir::errno::EINVAL]),
            // op 2: Stream.close -> ok
            2 => CapOutcome::Ready(vec![0]),
            _ => CapOutcome::Trap(KernelTrap::CapFault),
        }
    }
}

/// Thin `CapHandler` wrapping one external `HostProc` callback (`mem_fs`, `host_fs`, `exec`,
/// `net_cap`, `temen-capi` callbacks). Does NOT hijack the powerbox (`handles_external_powerbox`
/// stays `false`).
struct ExternalProcAdapter {
    proc_fn: Arc<Mutex<Option<HostProc>>>,
    signal_hooks: Option<Arc<HostSignalHooks>>,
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
        let res = {
            let mut guard = self.proc_fn.lock().unwrap_or_else(|e| e.into_inner());
            let Some(f) = guard.as_mut() else {
                return CapOutcome::Trap(KernelTrap::CapFault);
            };
            let mut out = [0i64; 8];
            let mut adapter = mem.map(KernelMemAdapter);
            let mem_arg: Option<&mut dyn temen_interp::GuestMem> = adapter
                .as_mut()
                .map(|a| a as &mut dyn temen_interp::GuestMem);
            match (f)(op, args, &mut out, mem_arg, None) {
                Ok(()) => CapOutcome::Ready(out.to_vec()),
                Err(t) => CapOutcome::Trap(map_interp_trap(t)),
            }
        };
        if let Some(ref sh) = self.signal_hooks {
            sh.sync_arm();
        }
        res
    }

    fn call_ex(
        &self,
        _domain: DomainId,
        _ctx: ContextId,
        _handle: i32,
        _type_id: u32,
        op: u32,
        args: &[i64],
        mem: Option<&dyn GuestMem>,
    ) -> temen_runtime::CapResult {
        EXTERNAL_PROC_ADAPTER_CALLS.fetch_add(1, Ordering::AcqRel);
        let res = {
            let mut guard = self.proc_fn.lock().unwrap_or_else(|e| e.into_inner());
            let Some(f) = guard.as_mut() else {
                return temen_runtime::CapResult::Kernel(CapOutcome::Trap(KernelTrap::CapFault));
            };
            let mut out = [0i64; 8];
            let mut adapter = mem.map(KernelMemAdapter);
            let mem_arg: Option<&mut dyn temen_interp::GuestMem> = adapter
                .as_mut()
                .map(|a| a as &mut dyn temen_interp::GuestMem);
            match (f)(op, args, &mut out, mem_arg, None) {
                Ok(()) => temen_runtime::CapResult::ReadyInline(out, 8),
                Err(t) => temen_runtime::CapResult::Kernel(CapOutcome::Trap(map_interp_trap(t))),
            }
        };
        if let Some(ref sh) = self.signal_hooks {
            sh.sync_arm();
        }
        res
    }
}

/// Thin `CapHandler` wrapping an unlocked `temen_interp::UnlockedHostProc` without taking any
/// per-handler mutex so concurrent vCPUs execute in parallel.
struct UnlockedProcAdapter {
    proc_fn: temen_interp::UnlockedHostProc,
    signal_hooks: Option<Arc<HostSignalHooks>>,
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
        let res = match (self.proc_fn)(op, args, &mut out, mem_arg) {
            Ok(()) => CapOutcome::Ready(out.to_vec()),
            Err(t) => CapOutcome::Trap(map_interp_trap(t)),
        };
        if let Some(ref sh) = self.signal_hooks {
            sh.sync_arm();
        }
        res
    }

    fn call_ex(
        &self,
        _domain: DomainId,
        _ctx: ContextId,
        _handle: i32,
        _type_id: u32,
        op: u32,
        args: &[i64],
        mem: Option<&dyn GuestMem>,
    ) -> temen_runtime::CapResult {
        let mut out = [0i64; 8];
        let mut adapter = mem.map(KernelMemAdapter);
        let mem_arg: Option<&mut dyn temen_interp::GuestMem> = adapter
            .as_mut()
            .map(|a| a as &mut dyn temen_interp::GuestMem);
        let res = match (self.proc_fn)(op, args, &mut out, mem_arg) {
            Ok(()) => temen_runtime::CapResult::ReadyInline(out, 8),
            Err(t) => temen_runtime::CapResult::Kernel(CapOutcome::Trap(map_interp_trap(t))),
        };
        if let Some(ref sh) = self.signal_hooks {
            sh.sync_arm();
        }
        res
    }
}

/// Thin `CapHandler` wrapping `ProcHandler::Offloadable` / `ProcHandler::HostAnswered` using
/// `temen_interp::Completions` + `CapOutcome::Park` + `WaitIndex` notifications.
type PendingOffloadMap = HashMap<(DomainId, ContextId), (u64, usize, temen_kernel::WaitableId)>;

struct OffloadProcAdapter {
    proc_fn: Arc<Mutex<Option<temen_interp::OffloadHostProc>>>,
    completions: Arc<temen_interp::Completions>,
    submit_offload: temen_interp::OffloadSubmitter,
    /// Shared `WaitableId -> completion_id` map across all `OffloadProcAdapter`s in a run so
    /// `completions.set_notify` wakes only the exact parked call(s) whose answer arrived.
    waitables: Arc<Mutex<HashMap<temen_kernel::WaitableId, u64>>>,
    /// Per-`(domain, ctx)` in-flight `(completion_id, nresults, waitable)` awaiting wake + re-exec.
    pending: Mutex<PendingOffloadMap>,
    /// Declared result signature per `op` in the module (`op -> Vec<ValType>`).
    op_results: HashMap<u32, Vec<ValType>>,
    /// True when the run is durable (`#2504`: decline `OffloadOutcome::Host` with `CapFault`).
    durable: bool,
    /// `#2504`: durable runs decline `HostAnswered` calls with `CapFault` before the embedder sees them.
    refuse_host_answered: bool,
}

/// Borrowed `ProcHandler` slots extracted from a `temen_interp::Host` for one `temen-runtime` run
/// and restored back into `Host` once the run returns so reusing the same `Host` across multiple
/// runs (e.g. run → freeze → thaw on a cached compile) preserves every `HostProc`.
enum StolenHostProc {
    Sync(Arc<Mutex<Option<HostProc>>>, bool),
    Unlocked(temen_interp::UnlockedHostProc),
    Offload(Arc<Mutex<Option<temen_interp::OffloadHostProc>>>, bool),
}

#[derive(Default)]
pub(crate) struct StolenHostProcs(Vec<(u32, StolenHostProc)>);

impl StolenHostProcs {
    pub(crate) fn restore_into(self, host: &mut Host) {
        for (slot, stolen) in self.0 {
            let handler = match stolen {
                StolenHostProc::Sync(cell, minting) => {
                    let Some(f) = cell.lock().unwrap_or_else(|e| e.into_inner()).take() else {
                        continue;
                    };
                    if minting {
                        temen_interp::ProcHandler::Minting(f)
                    } else {
                        temen_interp::ProcHandler::Sync(f)
                    }
                }
                StolenHostProc::Unlocked(f) => temen_interp::ProcHandler::Unlocked(f),
                StolenHostProc::Offload(cell, host_answered) => {
                    let Some(f) = cell.lock().unwrap_or_else(|e| e.into_inner()).take() else {
                        continue;
                    };
                    if host_answered {
                        temen_interp::ProcHandler::HostAnswered(f)
                    } else {
                        temen_interp::ProcHandler::Offloadable(f)
                    }
                }
            };
            host.put_host_proc(slot, handler);
        }
    }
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
        domain: DomainId,
        ctx: ContextId,
        _handle: i32,
        _type_id: u32,
        op: u32,
        args: &[i64],
        _mem: Option<&dyn GuestMem>,
    ) -> CapOutcome {
        if self.refuse_host_answered {
            return CapOutcome::Trap(KernelTrap::CapFault);
        }
        let key = (domain, ctx);
        if let Some((comp_id, nresults, wid)) = {
            let g = self.pending.lock().unwrap_or_else(|e| e.into_inner());
            g.get(&key).copied()
        } {
            if let Some(val) = self.completions.try_take(comp_id) {
                self.pending
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .remove(&key);
                self.waitables
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .remove(&wid);
                return CapOutcome::Ready(if nresults == 0 { Vec::new() } else { vec![val] });
            }
            return CapOutcome::Park {
                key: temen_kernel::WaitKey::Object(wid),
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
            let mut guard = self.proc_fn.lock().unwrap_or_else(|e| e.into_inner());
            let Some(f) = guard.as_mut() else {
                return CapOutcome::Trap(KernelTrap::CapFault);
            };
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
                let wid = Self::alloc_waitable();
                self.waitables
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .insert(wid, id);
                self.pending
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .insert(key, (id, res_types.len(), wid));
                let comps = Arc::clone(&self.completions);
                (self.submit_offload)(Box::new(move || {
                    let ans = job();
                    comps.complete(id, ans);
                }));
                CapOutcome::Park {
                    key: temen_kernel::WaitKey::Object(wid),
                    deadline: None,
                    interruptible: true,
                }
            }
            temen_interp::OffloadOutcome::Host(submit) => {
                if self.durable {
                    return CapOutcome::Trap(KernelTrap::CapFault);
                }
                if res_types != [ValType::I64] {
                    return CapOutcome::Trap(KernelTrap::CapFault);
                }
                let id = self.completions.submit_host_owned(None, submit);
                // #2757: if the embedder answered inline before `submit` returned, deliver directly.
                if let Some(val) = self.completions.try_take(id) {
                    return CapOutcome::Ready(vec![val]);
                }
                let wid = Self::alloc_waitable();
                self.waitables
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .insert(wid, id);
                self.pending
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .insert(key, (id, 1, wid));
                CapOutcome::Park {
                    key: temen_kernel::WaitKey::Object(wid),
                    deadline: None,
                    interruptible: true,
                }
            }
        }
    }

    fn still_waiting(&self, key: temen_kernel::WaitKey) -> bool {
        let temen_kernel::WaitKey::Object(wid) = key else {
            return true;
        };
        let comp_id = self
            .waitables
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(&wid)
            .copied();
        match comp_id {
            Some(id) => !self.completions.is_ready(id),
            None => true,
        }
    }

    fn has_in_flight_for_domain(&self, domain: DomainId) -> bool {
        self.pending
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .keys()
            .any(|&(d, _)| d == domain)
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

    fn call_ex(
        &self,
        _domain: DomainId,
        _ctx: ContextId,
        _handle: i32,
        type_id: u32,
        op: u32,
        args: &[i64],
        mem: Option<&dyn GuestMem>,
    ) -> temen_runtime::CapResult {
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
            Ok(()) => temen_runtime::CapResult::ReadyInline(out, 8),
            Err(t) => temen_runtime::CapResult::Kernel(CapOutcome::Trap(map_interp_trap(t))),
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
        let window = RootWindow::fresh(module, temen_ir::default_reserved_log2());
        Self::acquire_window(window).ok_or_else(crate::no_room_for_run)
    }

    fn acquire_window(window: RootWindow) -> Option<Self> {
        let mut host = Host::new();
        host.begin_activation(0, window)?;
        Some(Self { _host: host })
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
                    proc_fn: Arc::new(Mutex::new(Some((make)()))),
                    signal_hooks: None,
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
            let rule = for_import_slot.then_some(ImportSlotRule::NamedOp {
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

/// Build a forward-only [`temen_runtime::debug::DebugInspector`] over `inst`'s powerbox setup
/// (`Backend::Bytecode` / `RuntimeDebugSession`), replacing legacy `temen_interp::Inspector`.
pub(crate) fn build_debug_inspector(
    inst: &Instance,
    stdin: Vec<u8>,
    fuel: u64,
) -> temen_runtime::debug::DebugInspector {
    let limits = Limits {
        fuel: Some(fuel),
        ..Limits::default()
    };
    let setup = build_native_setup(
        Backend::Bytecode,
        inst,
        &inst.module,
        &stdin,
        &limits,
        None,
        &[],
        false,
        None,
    )
    .expect("build_debug_inspector: native powerbox setup");
    temen_runtime::debug::DebugInspector::attach_with_config(&inst.module, 0, &[], setup.cfg)
        .expect("build_debug_inspector: attach")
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
#[derive(Default)]
pub(crate) struct HostRegionBridgeMap {
    by_key: HashMap<usize, Arc<temen_runtime::RuntimeSharedRegion>>,
    rt_to_host: HashMap<u64, u32>,
}

impl HostRegionBridgeMap {
    fn get_or_bridge(
        &mut self,
        host: &Host,
        host_region_id: u32,
    ) -> Option<Arc<temen_runtime::RuntimeSharedRegion>> {
        let backing = host.region(host_region_id)?;
        let key = host
            .region_key(host_region_id)
            .unwrap_or(host_region_id as usize);
        if let Some(existing) = self.by_key.get(&key) {
            let rt_id = temen_runtime::SharedBacking::region_id(existing.as_ref());
            self.rt_to_host.entry(rt_id).or_insert(host_region_id);
            return Some(Arc::clone(existing));
        }
        let bridged = Arc::new(InterpSharedBackingBridge::new(Arc::clone(backing)));
        let reg = temen_runtime::RuntimeSharedRegion::from_backing(bridged);
        let rt_id = temen_runtime::SharedBacking::region_id(reg.as_ref());
        self.by_key.insert(key, Arc::clone(&reg));
        self.rt_to_host.insert(rt_id, host_region_id);
        Some(reg)
    }
}

pub(crate) fn translate_host_to_runtime(
    base: &Module,
    reserved_log2: u8,
    table_reserve_log2: u8,
    fuel_limit: u64,
    held: bool,
    host: &mut Host,
) -> Result<(RuntimeConfig, Arc<StdPowerbox>, StolenHostProcs), temen_jit::JitError> {
    let mut regions = HostRegionBridgeMap::default();
    translate_host_to_runtime_with_regions(
        base,
        reserved_log2,
        table_reserve_log2,
        fuel_limit,
        held,
        host,
        &mut regions,
        None,
        None,
    )
}

fn build_std_powerbox_from_host(host: &mut Host) -> Arc<StdPowerbox> {
    use temen_interp::StreamRole;
    let std_pb = StdPowerbox::new(host.stdin.clone());
    std_pb.set_stepping_clock_ns(host.clock_ns, 1);
    if host.is_stdin_blocking() {
        std_pb.set_stdin_blocking(true);
    }
    if let Some(src) = host.take_stdin_source() {
        std_pb.set_stdin_source(src);
    }
    let shared_out = host.peek_shared_stdout();
    let shared_err = host.peek_shared_stderr();
    let tee = host.take_stream_tee();
    if shared_out.is_some() || tee.is_some() {
        let out_tee = tee.as_ref().map(Arc::clone);
        std_pb.set_stdout_tee(move |bytes| {
            if let Some(ref sink) = shared_out {
                let _ = sink.lock().unwrap_or_else(|e| e.into_inner()).push(bytes);
            } else if let Some(ref t) = out_tee {
                let mut f = t.lock().unwrap_or_else(|e| e.into_inner());
                (f)(StreamRole::Out, bytes);
            }
        });
    }
    if shared_err.is_some() || tee.is_some() {
        std_pb.set_stderr_tee(move |bytes| {
            if let Some(ref sink) = shared_err {
                let _ = sink.lock().unwrap_or_else(|e| e.into_inner()).push(bytes);
            } else if let Some(ref t) = tee {
                let mut f = t.lock().unwrap_or_else(|e| e.into_inner());
                (f)(StreamRole::Err, bytes);
            }
        });
    }
    std_pb
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn translate_host_to_runtime_with_regions(
    base: &Module,
    reserved_log2: u8,
    table_reserve_log2: u8,
    fuel_limit: u64,
    held: bool,
    host: &mut Host,
    region_map: &mut HostRegionBridgeMap,
    shared_std_pb: Option<Arc<StdPowerbox>>,
    code_cache: Option<&Arc<CodeCache>>,
) -> Result<(RuntimeConfig, Arc<StdPowerbox>, StolenHostProcs), temen_jit::JitError> {
    use std::collections::BTreeMap;
    use temen_interp::{DurableBinding, NonDurableKind, StreamRole};
    use temen_runtime::{
        BlockingState, STD_HANDLE_CLOCK, STD_HANDLE_EXIT, STD_HANDLE_STDERR, STD_HANDLE_STDIN,
        STD_HANDLE_STDOUT,
    };

    let mut names_by_slot: HashMap<u32, Vec<String>> = HashMap::new();
    let mut empty_grants: Vec<String> = Vec::new();
    for (name, handle) in host.cap_names() {
        if *handle == temen_interp::GRANT_EMPTY as i32 {
            empty_grants.push(name.clone());
        } else {
            let slot = temen_ir::handles::slot_of(*handle) as u32;
            names_by_slot.entry(slot).or_default().push(name.clone());
        }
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

    let (handles, non_durable) = host.peek_all_slots();
    // Pre-validate every slot before taking any non-Clone `ProcHandler` out of `host` so a
    // declined translation leaves `host` completely untouched.
    for nd in &non_durable {
        if !matches!(
            nd.kind,
            NonDurableKind::Blocking
                | NonDurableKind::ModuleLoader
                | NonDurableKind::Module
                | NonDurableKind::HostProc
                | NonDurableKind::Pipe
        ) {
            return Err(temen_jit::JitError::Unsupported(
                "non-durable handle in temen-runtime bridge",
            ));
        }
    }
    for dh in &handles {
        if !matches!(
            dh.binding,
            DurableBinding::Stream { .. }
                | DurableBinding::Exit
                | DurableBinding::Clock
                | DurableBinding::AddressSpace { .. }
                | DurableBinding::Instantiator
                | DurableBinding::FreezeAuthority
                | DurableBinding::JitTable { .. }
                | DurableBinding::JitCode { .. }
                | DurableBinding::PipeEnd { .. }
                | DurableBinding::SharedRegion { .. }
                | DurableBinding::RegionPost { .. }
                | DurableBinding::Module { .. }
                | DurableBinding::Named { .. }
                | DurableBinding::Budget { .. }
        ) {
            return Err(temen_jit::JitError::Unsupported(
                "unsupported handle kind in temen-runtime bridge",
            ));
        }
    }

    let jit_durable_mode = match host.jit_validator().map(|f| f as usize) {
        Some(addr) if addr == crate::jit_blob_validator_durable_confined as *const () as usize => {
            temen_runtime::JitDurableMode::AssumeConfined
        }
        Some(addr) if addr == crate::jit_blob_validator_durable as *const () as usize => {
            temen_runtime::JitDurableMode::Strict
        }
        _ => temen_runtime::JitDurableMode::Disabled,
    };
    let durable_jit = host.capture_durable_jit();
    let has_prepopulated_jit = durable_jit
        .iter()
        .any(|dj| !dj.units.is_empty() || !dj.installed.is_empty());
    let mut next_ref_slot = base.funcs.len() as u32;
    let initial_jit_tables: Vec<temen_runtime::JitTableSnap> = if has_prepopulated_jit {
        durable_jit
            .iter()
            .map(|dj| {
                let units = dj
                    .units
                    .iter()
                    .enumerate()
                    .map(|(ui, u)| {
                        let prior_installed: std::collections::BTreeSet<u32> = dj
                            .installed
                            .iter()
                            .filter(|&&(_, unit_idx)| (unit_idx as usize) < ui)
                            .map(|&(slot, _)| slot)
                            .collect();
                        let ref_slots =
                            temen_encode::decode_module(&u.unit_ir).ok().and_then(|um| {
                                if temen_runtime::unit_uses_ref_func(&um.funcs) {
                                    let mut slots = Vec::with_capacity(um.funcs.len());
                                    for _ in 0..um.funcs.len() {
                                        while prior_installed.contains(&next_ref_slot) {
                                            next_ref_slot += 1;
                                        }
                                        slots.push(next_ref_slot);
                                        next_ref_slot += 1;
                                    }
                                    Some(slots)
                                } else {
                                    None
                                }
                            });
                        temen_runtime::JitUnitSnap {
                            unit_ir: u.unit_ir.clone(),
                            ref_slots,
                        }
                    })
                    .collect();
                temen_runtime::JitTableSnap {
                    mem_log2: dj.mem_log2,
                    units_left: dj.units_left,
                    bytes_left: dj.bytes_left,
                    durable_mode: jit_durable_mode as u8,
                    units,
                    installed: dj.installed.clone(),
                }
            })
            .collect()
    } else {
        Vec::new()
    };
    let durable_budgets: HashMap<u32, temen_interp::DurableBudget> = host
        .capture_durable_budgets()
        .into_iter()
        .map(|b| (b.key, b))
        .collect();

    let mut host_procs_by_slot: HashMap<u32, temen_interp::ProcHandler> =
        host.take_host_procs().into_iter().collect();
    let has_any_offload = host_procs_by_slot.values().any(|h| {
        matches!(
            h,
            temen_interp::ProcHandler::Offloadable(_) | temen_interp::ProcHandler::HostAnswered(_)
        )
    });
    let submit_offload = has_any_offload.then(|| host.offload_submitter());
    let host_completions = host.completions();
    let op_results = collect_host_proc_op_results(base);
    let offload_waitables: Arc<Mutex<HashMap<temen_kernel::WaitableId, u64>>> =
        Arc::new(Mutex::new(HashMap::new()));
    let mut has_offload_procs = false;
    let mut host_proc_routes: Vec<(u32, i32, Arc<dyn CapHandler>)> = Vec::new();
    let mut stolen_procs = StolenHostProcs::default();
    let mut next_inner_handle = 100i32;
    let signal_hooks: Option<Arc<HostSignalHooks>> =
        host.peek_signal_source().map(|(door, armed)| {
            Arc::new(HostSignalHooks {
                door,
                armed,
                ctl: std::sync::OnceLock::new(),
            })
        });

    let mut install_host_proc = |slot: u32| -> Result<GrantKind, temen_jit::JitError> {
        let handler = host_procs_by_slot
            .remove(&slot)
            .ok_or(temen_jit::JitError::Unsupported(
                "missing HostProc in temen-runtime bridge",
            ))?;
        let inner_handle = next_inner_handle;
        next_inner_handle += 1;
        let adapter: Arc<dyn CapHandler> = match handler {
            temen_interp::ProcHandler::Sync(f) => {
                let cell = Arc::new(Mutex::new(Some(f)));
                stolen_procs
                    .0
                    .push((slot, StolenHostProc::Sync(Arc::clone(&cell), false)));
                Arc::new(ExternalProcAdapter {
                    proc_fn: cell,
                    signal_hooks: signal_hooks.clone(),
                })
            }
            temen_interp::ProcHandler::Minting(f) => {
                let cell = Arc::new(Mutex::new(Some(f)));
                stolen_procs
                    .0
                    .push((slot, StolenHostProc::Sync(Arc::clone(&cell), true)));
                Arc::new(ExternalProcAdapter {
                    proc_fn: cell,
                    signal_hooks: signal_hooks.clone(),
                })
            }
            temen_interp::ProcHandler::Unlocked(f) => {
                stolen_procs
                    .0
                    .push((slot, StolenHostProc::Unlocked(Arc::clone(&f))));
                Arc::new(UnlockedProcAdapter {
                    proc_fn: f,
                    signal_hooks: signal_hooks.clone(),
                })
            }
            temen_interp::ProcHandler::Offloadable(f) => {
                has_offload_procs = true;
                let cell = Arc::new(Mutex::new(Some(f)));
                stolen_procs
                    .0
                    .push((slot, StolenHostProc::Offload(Arc::clone(&cell), false)));
                Arc::new(OffloadProcAdapter {
                    proc_fn: cell,
                    completions: Arc::clone(&host_completions),
                    submit_offload: Arc::clone(
                        submit_offload
                            .as_ref()
                            .expect("submit_offload present for offloadable host proc"),
                    ),
                    waitables: Arc::clone(&offload_waitables),
                    pending: Mutex::new(HashMap::new()),
                    op_results: op_results.clone(),
                    durable: host.is_durable(),
                    refuse_host_answered: false,
                })
            }
            temen_interp::ProcHandler::HostAnswered(f) => {
                has_offload_procs = true;
                let cell = Arc::new(Mutex::new(Some(f)));
                stolen_procs
                    .0
                    .push((slot, StolenHostProc::Offload(Arc::clone(&cell), true)));
                Arc::new(OffloadProcAdapter {
                    proc_fn: cell,
                    completions: Arc::clone(&host_completions),
                    submit_offload: Arc::clone(
                        submit_offload
                            .as_ref()
                            .expect("submit_offload present for offloadable host proc"),
                    ),
                    waitables: Arc::clone(&offload_waitables),
                    pending: Mutex::new(HashMap::new()),
                    op_results: op_results.clone(),
                    durable: host.is_durable(),
                    refuse_host_answered: host.is_durable(),
                })
            }
        };
        host_proc_routes.push((cap_id::HOST_PROC, inner_handle, adapter));
        Ok(GrantKind::Host {
            type_id: cap_id::HOST_PROC,
            inner_handle,
        })
    };

    let mut grants_by_slot: BTreeMap<u32, GrantKind> = BTreeMap::new();
    let mut input_pipe_routes: Vec<(i32, Arc<dyn CapHandler>)> = Vec::new();
    let mut next_pipe_inner_handle = 10_000i32;
    for nd in &non_durable {
        let kind = match nd.kind {
            NonDurableKind::Blocking => match host.peek_blocking(nd.slot) {
                Some((d, Some(barrier))) => {
                    GrantKind::Blocking(BlockingState::with_barrier(d, barrier))
                }
                Some((d, None)) => GrantKind::Blocking(BlockingState::new(d)),
                None => GrantKind::Blocking(BlockingState::new(std::time::Duration::ZERO)),
            },
            NonDurableKind::ModuleLoader => GrantKind::ModuleLoader,
            NonDurableKind::Module => {
                let child_mod = modules_by_slot
                    .remove(&nd.slot)
                    .ok_or(temen_jit::JitError::Unsupported("missing Module grant"))?;
                let child_eng = match code_cache {
                    Some(cc) => cc.get_or_compile_cranelift(&child_mod),
                    None => compile_cranelift(&child_mod),
                }
                .map_err(|_| temen_jit::JitError::Unsupported("child Cranelift compile"))?;
                GrantKind::NonDurableModule(child_eng)
            }
            NonDurableKind::HostProc => install_host_proc(nd.slot)?,
            NonDurableKind::Pipe => {
                if let Some(backing) = host.peek_input_pipe_backing(nd.slot) {
                    let inner_handle = next_pipe_inner_handle;
                    next_pipe_inner_handle += 1;
                    input_pipe_routes
                        .push((inner_handle, Arc::new(HostInputPipeAdapter { backing })));
                    GrantKind::Host {
                        type_id: cap_id::STREAM,
                        inner_handle,
                    }
                } else {
                    let (pipe_group, is_write) =
                        host.peek_pipe_end(nd.slot)
                            .ok_or(temen_jit::JitError::Unsupported(
                                "missing PipeEnd in temen-runtime bridge",
                            ))?;
                    GrantKind::PipeEnd {
                        pipe_group,
                        is_write,
                        cap: 0,
                    }
                }
            }
            _ => unreachable!("pre-validated above"),
        };
        grants_by_slot.insert(nd.slot, kind);
    }

    let mut bridge_region =
        |region_id: u32| -> Result<Arc<temen_runtime::RuntimeSharedRegion>, temen_jit::JitError> {
            region_map
                .get_or_bridge(host, region_id)
                .ok_or(temen_jit::JitError::Unsupported(
                    "missing SharedRegion backing in temen-runtime bridge",
                ))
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
            DurableBinding::JitTable { idx } => {
                let mut jcfg = JitGrantConfig::new(table_reserve_log2)
                    .with_durable_mode(jit_durable_mode)
                    .with_hosts_threads(host.jit_hosts_threads())
                    .with_strict_invoke_barrier(true);
                if let Some(dj) = durable_jit.get(*idx as usize) {
                    jcfg.max_units = dj.units_left;
                    jcfg.max_blob_bytes = dj.bytes_left;
                }
                if has_prepopulated_jit {
                    GrantKind::RestoredJit {
                        table_idx: *idx,
                        config: jcfg,
                    }
                } else {
                    GrantKind::Jit(jcfg)
                }
            }
            DurableBinding::JitCode { domain, unit } => GrantKind::RestoredJitCode {
                table_idx: *domain,
                unit_idx: *unit,
            },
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
            DurableBinding::Module { digest } => {
                let child_mod = modules_by_slot
                    .remove(&dh.slot)
                    .ok_or(temen_jit::JitError::Unsupported("missing Module grant"))?;
                let child_eng = match code_cache {
                    Some(cc) => cc.get_or_compile_cranelift(&child_mod),
                    None => compile_cranelift(&child_mod),
                }
                .map_err(|_| temen_jit::JitError::Unsupported("child Cranelift compile"))?;
                if host.durable_module_by_digest(digest).is_some() {
                    GrantKind::Module(child_eng)
                } else {
                    GrantKind::NonDurableModule(child_eng)
                }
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
                    GrantKind::OwnBudget
                }
            }
            _ => unreachable!("pre-validated above"),
        };
        grants_by_slot.insert(dh.slot, kind);
    }

    let std_pb = match shared_std_pb {
        Some(pb) => pb,
        None => build_std_powerbox_from_host(host),
    };

    let mut router = CapRouter::new();
    let std_handler: Arc<dyn CapHandler> = Arc::clone(&std_pb) as Arc<dyn CapHandler>;
    router.route_type(cap_id::STREAM, Arc::clone(&std_handler));
    router.route_type(cap_id::EXIT, Arc::clone(&std_handler));
    router.route_type(cap_id::CLOCK, std_handler);
    for (type_id, inner_handle, adapter) in host_proc_routes {
        router.route_handle(type_id, inner_handle, adapter);
    }
    for (inner_handle, adapter) in input_pipe_routes {
        router.route_handle(cap_id::STREAM, inner_handle, adapter);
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

    let own_maps_ceiling = host.own_maps_ceiling();
    let max_mappings = if own_maps_ceiling < 0 {
        None
    } else {
        let base_overhead = temen_interp::MAPS_PER_DOMAIN + temen_interp::MAPS_PER_VCPU;
        Some(
            (own_maps_ceiling as u64)
                .saturating_sub(base_overhead)
                .saturating_add(temen_ir::WINDOW_RUNS),
        )
    };

    let initial_end_post = host.end_post().and_then(|(rid, off, badge)| {
        region_map
            .get_or_bridge(host, rid)
            .map(|reg| (reg, off, badge))
    });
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
        max_mappings,
        jit_table_log2: if has_prepopulated_jit {
            table_reserve_log2
        } else {
            0
        },
        initial_jit_tables,
        initial_end_post,
        empty_grants,
        durable_run: Some(host.is_durable()),
        region_factory: host.region_factory().map(|f| {
            let rf: temen_runtime::RegionFactory = Arc::new(move |len: usize| {
                let backing = f(len)?;
                Ok(Arc::new(InterpSharedBackingBridge::new(backing))
                    as Arc<dyn temen_kernel::SharedBacking>)
            });
            rf
        }),
        strict_powerbox: true,
        ..RuntimeConfig::default()
    };
    std_pb.attach_domain_control(&mut cfg);
    if let Some(sh) = signal_hooks {
        cfg.hooks = Arc::clone(&sh) as Arc<dyn temen_kernel::LifecycleHooks>;
        let prev_cb = cfg.on_domain_created.take();
        cfg.on_domain_created = Some(Arc::new(move |id, ctl| {
            if id == DomainId(0) {
                let _ = sh.ctl.set(ctl.clone());
                sh.sync_arm();
            }
            if let Some(ref prev) = prev_cb {
                prev(id, ctl);
            }
        }));
    }
    if has_offload_procs {
        let prev_cb = cfg.on_domain_created.take();
        let comps = Arc::clone(&host_completions);
        let wmap = Arc::clone(&offload_waitables);
        cfg.on_domain_created = Some(Arc::new(move |id, ctl| {
            if id == DomainId(0) {
                let ctl_wake = ctl.clone();
                let comps_inner = Arc::clone(&comps);
                let wmap_inner = Arc::clone(&wmap);
                comps.set_notify(Some(Arc::new(move || {
                    let ready_wids: Vec<temen_kernel::WaitableId> = {
                        let g = wmap_inner.lock().unwrap_or_else(|e| e.into_inner());
                        g.iter()
                            .filter_map(|(&wid, &cid)| comps_inner.is_ready(cid).then_some(wid))
                            .collect()
                    };
                    for wid in ready_wids {
                        ctl_wake.notify_object_all(wid, temen_kernel::WakeReason::Ready);
                    }
                })));
            }
            if let Some(ref prev) = prev_cb {
                prev(id, ctl);
            }
        }));
    }

    let mut primary_name_by_slot: HashMap<u32, String> = HashMap::new();
    cfg.initial_slot_generations = host.slot_generations().to_vec();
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
        cfg.initial_grant_slots.push(slot);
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

    Ok((cfg, std_pb, stolen_procs))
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
    let (mut cfg, std_pb, stolen_procs) = translate_host_to_runtime(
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

    let Some(engine) = compile_for_backend(Backend::Jit, m, code_cache)
        .or_else(|| compile_for_backend(Backend::Bytecode, m, code_cache))
    else {
        stolen_procs.restore_into(host);
        return Err(
            "JIT compile failed: Unsupported(\"module declined by temen-runtime\")".to_string(),
        );
    };

    note_cutover();
    let has_deadline = limits.deadline.is_some_and(|d| !d.is_zero());
    let out = runtime_run(engine, 0, slots, cfg);
    stolen_procs.restore_into(host);
    if host.peek_shared_stdout().is_none() {
        host.append_stdout(&std_pb.take_stdout());
    } else {
        let _ = std_pb.take_stdout();
    }
    if host.peek_shared_stderr().is_none() {
        host.append_stderr(&std_pb.take_stderr());
    } else {
        let _ = std_pb.take_stderr();
    }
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

fn captured_prot_to_kernel(p: temen_interp::CapturedProt) -> PageProt {
    match p {
        temen_interp::CapturedProt::Ro => PageProt::Ro,
        temen_interp::CapturedProt::Unmapped => PageProt::None,
        temen_interp::CapturedProt::Rw | temen_interp::CapturedProt::Backed { .. } => PageProt::Rw,
    }
}

fn build_init_pages(
    init: &temen_interp::MemLayout,
    host: &Host,
    region_map: &mut HostRegionBridgeMap,
) -> Option<temen_runtime::InitPages> {
    let staged_premap = host.peek_premap();
    if init.is_seed() && staged_premap.is_none() {
        return None;
    }
    let page = temen_interp::host_page_size() as u64;
    let codec_page = temen_interp::DURABLE_SNAPSHOT_PAGE;
    let step = (page / codec_page).max(1) as usize;
    // Fail-closed coarsening when host page > 4 KiB codec page (e.g. macOS aarch64 16 KiB):
    // strictest protection wins (`None` > `Ro` > `Rw`) so a restored `Ro` or `Unmapped` sub-page
    // still faults on disallowed accesses.
    let merge_prot = |a: PageProt, b: PageProt| match (a, b) {
        (PageProt::None, _) | (_, PageProt::None) => PageProt::None,
        (PageProt::Ro, _) | (_, PageProt::Ro) => PageProt::Ro,
        (PageProt::Rw, PageProt::Rw) => PageProt::Rw,
    };
    let raw_dense = if init.is_seed() {
        Vec::new()
    } else {
        init.dense_prots()
    };
    let dense_prots: Vec<PageProt> = raw_dense
        .chunks(step)
        .map(|chunk| {
            chunk.iter().fold(PageProt::Rw, |acc, &p| {
                merge_prot(acc, captured_prot_to_kernel(p))
            })
        })
        .collect();
    let tail_pages: Vec<(u64, PageProt, Option<Vec<u8>>)> = if init.is_seed() {
        Vec::new()
    } else {
        let mut by_host_page: std::collections::BTreeMap<u64, (PageProt, Option<Vec<u8>>)> =
            std::collections::BTreeMap::new();
        for (off, p, bytes) in init.tail_pages() {
            let host_off = off & !(page - 1);
            let within = (off - host_off) as usize;
            let kp = captured_prot_to_kernel(p);
            let entry = by_host_page
                .entry(host_off)
                .and_modify(|e| e.0 = merge_prot(e.0, kp))
                .or_insert((kp, None));
            if let Some(sub) = bytes {
                let buf = entry.1.get_or_insert_with(|| vec![0u8; page as usize]);
                let end = (within + sub.len()).min(buf.len());
                if within < end {
                    buf[within..end].copy_from_slice(&sub[..end - within]);
                }
            }
        }
        let held = init.page_map().held_span();
        if !held.is_empty() {
            let mut off = held.start & !(page - 1);
            while off < held.end {
                by_host_page.entry(off).or_insert((PageProt::Rw, None));
                off = off.saturating_add(page);
            }
        }
        // Dense layouts (e.g. `MemLayout::from_dense(bytes, &prots, mapped)`) carry grown pages
        // past `init.mapped()` directly in `init.bytes()` + `dense_prots`; promote any non-None
        // dense host page at `off >= init.mapped()` into `tail_pages` so `driver.rs` maps and
        // seeds it above the declared window.
        let mapped = init.mapped();
        for (idx, &prot) in dense_prots.iter().enumerate() {
            let off = (idx as u64).saturating_mul(page);
            if off < mapped || prot == PageProt::None || by_host_page.contains_key(&off) {
                continue;
            }
            let start = off as usize;
            let end = start.saturating_add(page as usize);
            let slice = init
                .bytes()
                .get(start..end)
                .filter(|s| s.iter().any(|&b| b != 0))
                .map(<[u8]>::to_vec);
            by_host_page.insert(off, (prot, slice));
        }
        by_host_page
            .into_iter()
            .map(|(off, (prot, data))| (off, prot, data))
            .collect()
    };
    let mut premap_regions: Vec<(u64, u64, u64, bool, Arc<temen_runtime::RuntimeSharedRegion>)> =
        Vec::new();
    let mut push_premap = |win_off: u64,
                           reg_off: u64,
                           len: u64,
                           writable: bool,
                           reg: Arc<temen_runtime::RuntimeSharedRegion>| {
        if let Some(last) = premap_regions.last_mut() {
            let same_reg = temen_runtime::SharedBacking::region_id(last.4.as_ref())
                == temen_runtime::SharedBacking::region_id(reg.as_ref());
            if same_reg
                && last.3 == writable
                && last.0.saturating_add(last.2) == win_off
                && last.1.saturating_add(last.2) == reg_off
            {
                last.2 = last.2.saturating_add(len);
                return;
            }
        }
        premap_regions.push((win_off, reg_off, len, writable, reg));
    };
    let mut region_for = |region: u32| -> Option<(u64, Arc<temen_runtime::RuntimeSharedRegion>)> {
        let len = host.region(region)?.size();
        let reg = region_map.get_or_bridge(host, region)?;
        Some((len, reg))
    };
    if !init.is_seed() {
        for (host_idx, &p) in raw_dense.iter().step_by(step).enumerate() {
            if let temen_interp::CapturedProt::Backed {
                region,
                off,
                writable,
            } = p
            {
                if let Some((_, reg)) = region_for(region) {
                    push_premap((host_idx as u64) * page, off, page, writable, reg);
                }
            }
        }
        for (win_off, p, _) in init.tail_pages() {
            if win_off % page != 0 {
                continue;
            }
            if let temen_interp::CapturedProt::Backed {
                region,
                off,
                writable,
            } = p
            {
                if let Some((_, reg)) = region_for(region) {
                    push_premap(win_off, off, page, writable, reg);
                }
            }
        }
    }
    if let Some((region, win_off)) = staged_premap {
        if let Some((len, reg)) = region_for(region) {
            push_premap(win_off, 0, len, true, reg);
        }
    }
    Some(temen_runtime::InitPages {
        dense_prots,
        tail_pages,
        premap_regions,
    })
}

fn reconstruct_mem_layout(
    m: &Module,
    init: &temen_interp::MemLayout,
    mem_opt: Option<&Arc<dyn GuestMem>>,
    durable: bool,
    rt_region_to_host_id: &HashMap<u64, u32>,
    backed_runs_override: Option<&[temen_kernel::BackedRun]>,
) -> temen_interp::MemLayout {
    let Some(mem) = mem_opt else {
        return temen_interp::MemLayout::image(Vec::new());
    };
    let declared = m.memory.as_ref().map_or(0, |mc| 1u64 << mc.size_log2);
    if declared == 0 {
        return temen_interp::MemLayout::image(Vec::new());
    }
    let page = mem.page_size();
    let head_len = if durable {
        declared as usize
    } else {
        // Match `temen-interp`'s `snapshot_window(SNAP_CAP)`: `min(reserved, max(mapped, 256 KiB))`
        // so both grown tail pages up to 256 KiB and larger declared windows (e.g. `memory 20`)
        // are captured identically across engines.
        mem.reserved_size()
            .min(mem.window_size().max(declared).max(1u64 << 18)) as usize
    };
    let head_u64 = head_len as u64;
    let runs = mem.page_runs();
    let mut bytes = if let Some(snap) = mem.snapshot_prefix(head_len) {
        snap
    } else {
        let mut buf = vec![0u8; head_len];
        for run in &runs {
            if run.prot == PageProt::None || run.start >= head_u64 {
                continue;
            }
            let start = run.start as usize;
            let end = (run.start.saturating_add(run.len) as usize).min(head_len);
            if end > start {
                let _ = mem.read_bytes(run.start, &mut buf[start..end]);
            }
        }
        buf
    };
    let guard_sz = temen_ir::module_null_guard() as usize;
    if init.is_seed() && guard_sz <= declared as usize {
        let guard = guard_sz.min(bytes.len());
        if !init.bytes().is_empty() {
            let n = guard.min(init.bytes().len());
            bytes[..n].copy_from_slice(&init.bytes()[..n]);
        }
        for d in &m.data {
            let off = d.offset as usize;
            if off < guard {
                let end = off.saturating_add(d.bytes.len()).min(guard);
                bytes[off..end].copy_from_slice(&d.bytes[..end - off]);
            }
        }
    }
    let backed_runs: Vec<temen_kernel::BackedRun> = match backed_runs_override {
        Some(ov) => ov.to_vec(),
        None => mem.backed_runs(),
    };
    let mut backed_pages: std::collections::HashSet<u64> = std::collections::HashSet::new();
    for br in &backed_runs {
        let mut off = br.win_start;
        let end = br.win_start.saturating_add(br.len);
        while off < end {
            backed_pages.insert(off);
            off = off.saturating_add(page);
        }
    }
    let mut entries: Vec<(u64, u8)> = Vec::new();
    let mut tail_holds: Vec<(u64, temen_interp::CapturedProt, Vec<u8>)> = Vec::new();
    for run in &runs {
        if run.prot == PageProt::None && run.start >= declared {
            continue;
        }
        let run_end = run.start.saturating_add(run.len);
        // Process prefix `< declared` in page steps (always small).
        if run.start < declared {
            let prefix_end = run_end.min(declared);
            let mut off = run.start;
            while off < prefix_end {
                if !backed_pages.contains(&off) {
                    match run.prot {
                        PageProt::Ro => entries.push((off, 0)),
                        PageProt::None => entries.push((off, 2)),
                        PageProt::Rw => {}
                    }
                }
                off = off.saturating_add(page);
            }
        }
        // Process mapped tail `>= declared` (never iterates over `PageProt::None`).
        if run_end > declared && run.prot != PageProt::None {
            let mut off = run.start.max(declared);
            while off < run_end {
                if !backed_pages.contains(&off) {
                    let prot = match run.prot {
                        PageProt::Ro => temen_interp::CapturedProt::Ro,
                        PageProt::Rw => temen_interp::CapturedProt::Rw,
                        PageProt::None => unreachable!(),
                    };
                    let mut buf = vec![0u8; page as usize];
                    let _ = mem.read_bytes(off, &mut buf);
                    tail_holds.push((off, prot, buf));
                }
                off = off.saturating_add(page);
            }
        }
    }
    let mut layout = temen_interp::MemLayout::from_parts(bytes, page, declared, &entries)
        .unwrap_or_else(|| temen_interp::MemLayout::image(Vec::new()));
    for (off, prot, buf) in tail_holds {
        layout.hold(off, prot, Some(buf));
    }
    for br in backed_runs {
        let Some(&host_rid) = rt_region_to_host_id.get(&br.region_id) else {
            continue;
        };
        let mut rel = 0u64;
        while rel < br.len {
            let win_off = br.win_start.saturating_add(rel);
            let reg_off = br.region_off.saturating_add(rel);
            layout.hold(
                win_off,
                temen_interp::CapturedProt::Backed {
                    region: host_rid,
                    off: reg_off,
                    writable: br.writable,
                },
                None,
            );
            rel = rel.saturating_add(page);
        }
    }
    layout
}

struct FreezeRetireGuard(Option<Arc<temen_jit::FreezeController>>);

impl Drop for FreezeRetireGuard {
    fn drop(&mut self) {
        if let Some(ref fc) = self.0 {
            fc.retire_callback();
        }
    }
}

/// #3034 — whether a JIT domain that re-creates `[fibers, vcpus, detached]` re-creates all of `r`.
fn reseeds(kinds: [bool; 3], r: &temen_interp::Residue) -> bool {
    let [fibers, vcpus, detached] = kinds;
    (fibers || r.fibers.is_empty())
        && (vcpus || r.vcpus.is_empty())
        && (detached || (r.detached.is_empty() && r.live_detached.is_empty()))
}

/// #2010 / #2438 / #3034 — whether `temen-runtime` Cranelift can re-create every thawed detached
/// child and residue on `host` at every depth (leaves `host` untouched when false).
fn jit_relaunches(host: &Host) -> bool {
    host.thawed_twins().is_empty()
        && host.frozen_twins().is_empty()
        && host.frozen_handlers().is_empty()
        && host.thawed_detached().iter().all(|td| {
            let c = &td.payload.host;
            host.durable_module_by_digest(&td.payload.digest)
                .is_some_and(|m| reseeds(temen_ir::thaw::CodeFacts::of(&*m).reseeds(), c.residue()))
                && td.payload.pager.is_none()
                && jit_relaunches(c)
        })
}

/// Collect all durable `Module` grants reachable from `host` and its thawed descendants, keyed by
/// their canonical 32-byte `module_digest`, so harvested detached children can resolve their IR.
fn collect_durable_modules(host: &Host, out: &mut HashMap<[u8; 32], Arc<Module>>) {
    for (slot, &gen) in host.slot_generations().iter().enumerate() {
        if gen > 0 {
            let h = temen_ir::handles::pack(slot as u32, gen);
            if let Some(m) = host.spawn_module(h) {
                let rt_d = temen_runtime::module_digest(&m);
                let id_d = temen_interp::module_digest(&m);
                out.entry(rt_d).or_insert_with(|| Arc::clone(&m));
                out.entry(id_d).or_insert(m);
            }
        }
    }
    for td in host.thawed_detached() {
        if let Some(m) = host.durable_module_by_digest(&td.payload.digest) {
            let rt_d = temen_runtime::module_digest(&m);
            out.entry(rt_d).or_insert_with(|| Arc::clone(&m));
            out.entry(td.payload.digest).or_insert(m);
        }
        collect_durable_modules(&td.payload.host, out);
    }
}

/// Recursively convert a legacy `Host`'s admitted thaw residue into a `temen-runtime` [`ThawSeed`],
/// sharing `region_map` across parent and detached children so cross-domain `SharedRegion`s alias.
#[allow(clippy::too_many_arguments)]
fn build_thaw_seed(
    m: &Module,
    host: &mut Host,
    task: u64,
    rewind_root: bool,
    table_reserve_log2: u8,
    region_map: &mut HostRegionBridgeMap,
    durable_modules: &mut HashMap<[u8; 32], Arc<Module>>,
    shared_std_pb: &Arc<StdPowerbox>,
) -> Result<Option<temen_runtime::ThawSeed>, temen_jit::JitError> {
    let facts = temen_ir::thaw::CodeFacts::of(m);
    let thaw = host.take_thaw(&facts).map_err(|_| {
        temen_jit::JitError::Unsupported("durable JIT thaw: a residue the thaw pass refuses")
    })?;
    let parts = thaw.rerooted(task).seed(&facts, 0).map_err(|_| {
        temen_jit::JitError::Unsupported("durable JIT thaw: a residue the thaw pass refuses")
    })?;
    if !rewind_root
        && parts.fibers.is_empty()
        && parts.vcpus.is_empty()
        && parts.children.is_empty()
        && parts.detached.is_empty()
        && parts.live_detached.is_empty()
    {
        return Ok(None);
    }

    let shadow = m.memory.and_then(|mc| mc.shadow);
    let slot_for_sp = |sp: u64| -> u32 {
        match shadow {
            Some(s) => temen_ir::durable_abi::ShadowContexts::vcpu_of_sp(s, sp).unwrap_or(0) as u32,
            None => 0,
        }
    };

    let fibers: Vec<temen_runtime::ThawFiberSeed> = parts
        .fibers
        .into_iter()
        .map(|f| {
            if f.is_free() {
                temen_runtime::ThawFiberSeed {
                    slot: f.slot as u32,
                    gen: f.generation as u32,
                    entry_func: -1,
                    arg0: 0,
                    durable_slot: 0,
                    sp: 0,
                    consumed: false,
                }
            } else {
                let dslot = slot_for_sp(f.shadow_sp);
                temen_runtime::ThawFiberSeed {
                    slot: f.slot as u32,
                    gen: f.generation as u32,
                    entry_func: f.func,
                    arg0: f.arg0,
                    durable_slot: dslot,
                    sp: f.shadow_sp,
                    consumed: f.consumed,
                }
            }
        })
        .collect();

    let threads: Vec<temen_runtime::ThawThreadSeed> = parts
        .vcpus
        .into_iter()
        .map(|t| {
            let gen = parts.children.get(t.slot).copied().unwrap_or(1).max(1);
            if let Some(res) = t.completed_result {
                temen_runtime::ThawThreadSeed {
                    task: t.task,
                    parent_task: t.parent_task,
                    slot: t.slot as u32,
                    gen,
                    joinable: t.joinable,
                    entry_func: 0,
                    arg0: 0,
                    arg1: 0,
                    durable_slot: 0,
                    sp: 0,
                    completed: Some(Ok(res)),
                }
            } else {
                let dslot = slot_for_sp(t.shadow_sp);
                temen_runtime::ThawThreadSeed {
                    task: t.task,
                    parent_task: t.parent_task,
                    slot: t.slot as u32,
                    gen,
                    joinable: t.joinable,
                    entry_func: t.func as u32,
                    arg0: t.args.first().copied().unwrap_or(0),
                    arg1: t.args.get(1).copied().unwrap_or(0),
                    durable_slot: dslot,
                    sp: t.shadow_sp,
                    completed: None,
                }
            }
        })
        .collect();

    let mut detached: Vec<temen_runtime::ThawDetachedSeed> = Vec::new();
    for d in parts.detached {
        let gen = parts.children.get(d.slot).copied().unwrap_or(1).max(1);
        detached.push(temen_runtime::ThawDetachedSeed::Completed {
            slot: d.slot as u32,
            gen,
            outcome: d.completed_result,
        });
    }
    for l in parts.live_detached {
        let gen = parts.children.get(l.slot).copied().unwrap_or(1).max(1);
        let launch = temen_interp::detached_launch(&l);
        let temen_interp::ThawedDetached {
            window,
            reserved_log2: ch_res_log2,
            host: mut child,
            ..
        } = l.payload;
        let runs = window
            .page_map()
            .window_runs(temen_ir::module_null_guard(), 1u64 << ch_res_log2);
        let ready = host
            .prepare_detached_relaunch(&launch, &mut child, window.page_map())
            .and_then(|r| {
                let lease = host.relaunch_lease(&mut child, r.memory_log2, runs).ok()?;
                Some((r, lease))
            });
        let Some((r, _window_lease)) = ready else {
            let _ = child.drop_restored(&launch, &window, false);
            if l.joinable {
                detached.push(temen_runtime::ThawDetachedSeed::Completed {
                    slot: l.slot as u32,
                    gen,
                    outcome: Err(KernelTrap::ThreadFault.code()),
                });
            }
            continue;
        };
        durable_modules
            .entry(launch.digest)
            .or_insert_with(|| Arc::clone(&r.module));
        collect_durable_modules(&child, durable_modules);
        child.reset_cap_pages(window.page_map());
        let _ = host.try_grant_lane(launch.lane);

        let child_thaw = build_thaw_seed(
            &r.module,
            &mut child,
            launch.task,
            true,
            table_reserve_log2,
            region_map,
            durable_modules,
            shared_std_pb,
        )?;
        let ch_eng = compile_cranelift(&r.module)
            .map_err(|_| temen_jit::JitError::Unsupported("detached child Cranelift compile"))?;
        let ch_init_pages = build_init_pages(&window, &child, region_map);
        let (mut ch_cfg, _ch_std_pb, _ch_stolen_procs) = translate_host_to_runtime_with_regions(
            &r.module,
            ch_res_log2,
            table_reserve_log2,
            temen_interp::DEFAULT_FUEL,
            false,
            &mut child,
            region_map,
            Some(Arc::clone(shared_std_pb)),
            None,
        )?;
        ch_cfg.module_digest = Some(launch.digest);
        if !window.bytes().is_empty() {
            ch_cfg.init_mem = Some(window.bytes().to_vec());
        }
        ch_cfg.init_pages = ch_init_pages;
        ch_cfg.initial_thaw = child_thaw;
        detached.push(temen_runtime::ThawDetachedSeed::Live {
            slot: l.slot as u32,
            gen,
            joinable: l.joinable,
            engine: ch_eng,
            entry_func: 0,
            args: Vec::new(),
            cfg: Box::new(ch_cfg),
        });
    }

    Ok(Some(temen_runtime::ThawSeed {
        rewind_root,
        child_generations: parts.children,
        fibers,
        threads,
        detached,
    }))
}

struct HarvestSyncCtx<'a> {
    root_host: &'a Host,
    durable_modules: &'a HashMap<[u8; 32], Arc<Module>>,
    rt_region_backing: HashMap<u64, Arc<dyn temen_interp::SharedBacking>>,
    rt_budget_to_host_node: HashMap<u32, u32>,
    unreached: Vec<temen_interp::PendingDetached>,
}

impl<'a> HarvestSyncCtx<'a> {
    fn region_backing(
        &mut self,
        reg: &Arc<temen_runtime::RuntimeSharedRegion>,
    ) -> (u64, Arc<dyn temen_interp::SharedBacking>) {
        let rt_id = temen_runtime::SharedBacking::region_id(reg.as_ref());
        let backing = self
            .rt_region_backing
            .entry(rt_id)
            .or_insert_with(|| Arc::new(RuntimeRegionToInterpBridge(Arc::clone(reg))));
        (rt_id, Arc::clone(backing))
    }

    #[allow(clippy::too_many_arguments)]
    fn resolve_budget_node(
        &mut self,
        rt_id: u32,
        parent_rt_id: Option<u32>,
        mem: u64,
        fuel: u64,
        tasks: u64,
        lanes: u32,
        used_mem: u64,
    ) -> u32 {
        if let Some(&node) = self.rt_budget_to_host_node.get(&rt_id) {
            return node;
        }
        let parent_node =
            parent_rt_id.and_then(|pid| self.rt_budget_to_host_node.get(&pid).copied());
        let node = self.root_host.alloc_captured_budget_node(
            parent_node,
            mem,
            fuel,
            tasks,
            lanes,
            used_mem,
        );
        self.rt_budget_to_host_node.insert(rt_id, node);
        node
    }

    fn adopt_on_child(
        &mut self,
        ch: &mut Host,
        child_rt_to_host_rid: &mut HashMap<u64, u32>,
        reg: &Arc<temen_runtime::RuntimeSharedRegion>,
    ) -> u32 {
        let (rt_id, backing) = self.region_backing(reg);
        if let Some(&id) = child_rt_to_host_rid.get(&rt_id) {
            id
        } else {
            let id = ch.adopt_region(backing);
            child_rt_to_host_rid.insert(rt_id, id);
            id
        }
    }

    fn build_child_host(
        &mut self,
        child_mod: &Arc<Module>,
        hd: &temen_runtime::HarvestedDetached,
    ) -> (Host, HashMap<u64, u32>) {
        use temen_interp::{DurableBinding, DurableHandle, StreamRole};
        use temen_runtime::PowerboxSlotKind;

        let mut ch = self.root_host.new_captured_child();
        ch.set_self_module(child_mod);
        ch.set_lane_cap(hd.lane_cap);

        let mut child_rt_to_host_rid: HashMap<u64, u32> = HashMap::new();
        let mut handles: Vec<DurableHandle> = Vec::new();
        let mut budget_pins: Vec<(u32, u32, u32)> = Vec::new();
        let mut module_pins: Vec<(u32, u32, Arc<Module>)> = Vec::new();

        for (slot, gen, kind) in &hd.powerbox.slots {
            match kind {
                PowerboxSlotKind::Instantiator => handles.push(DurableHandle {
                    slot: *slot,
                    generation: *gen,
                    type_id: cap_id::INSTANTIATOR,
                    binding: DurableBinding::Instantiator,
                }),
                PowerboxSlotKind::AddressSpace { base, size } => handles.push(DurableHandle {
                    slot: *slot,
                    generation: *gen,
                    type_id: cap_id::ADDRESS_SPACE,
                    binding: DurableBinding::AddressSpace {
                        base: *base,
                        size: *size,
                    },
                }),
                PowerboxSlotKind::FreezeAuthority => handles.push(DurableHandle {
                    slot: *slot,
                    generation: *gen,
                    type_id: cap_id::FREEZE_AUTHORITY,
                    binding: DurableBinding::FreezeAuthority,
                }),
                PowerboxSlotKind::Stream { role } => {
                    let role = match role {
                        0 => StreamRole::In,
                        1 => StreamRole::Out,
                        _ => StreamRole::Err,
                    };
                    handles.push(DurableHandle {
                        slot: *slot,
                        generation: *gen,
                        type_id: cap_id::STREAM,
                        binding: DurableBinding::Stream {
                            role,
                            inherited: true,
                        },
                    });
                }
                PowerboxSlotKind::Exit => handles.push(DurableHandle {
                    slot: *slot,
                    generation: *gen,
                    type_id: cap_id::EXIT,
                    binding: DurableBinding::Exit,
                }),
                PowerboxSlotKind::Clock => handles.push(DurableHandle {
                    slot: *slot,
                    generation: *gen,
                    type_id: cap_id::CLOCK,
                    binding: DurableBinding::Clock,
                }),
                PowerboxSlotKind::SharedRegion(reg) => {
                    let rid = self.adopt_on_child(&mut ch, &mut child_rt_to_host_rid, reg);
                    handles.push(DurableHandle {
                        slot: *slot,
                        generation: *gen,
                        type_id: cap_id::SHARED_REGION,
                        binding: DurableBinding::SharedRegion { region: rid },
                    });
                }
                PowerboxSlotKind::RegionPost { region, off, badge } => {
                    let rid = self.adopt_on_child(&mut ch, &mut child_rt_to_host_rid, region);
                    handles.push(DurableHandle {
                        slot: *slot,
                        generation: *gen,
                        type_id: cap_id::SHARED_REGION,
                        binding: DurableBinding::RegionPost {
                            region: rid,
                            off: *off,
                            badge: *badge,
                        },
                    });
                }
                PowerboxSlotKind::Budget {
                    rt_id,
                    parent_rt_id,
                    mem,
                    fuel,
                    tasks,
                    lanes,
                    used_mem,
                } => {
                    let node = self.resolve_budget_node(
                        *rt_id,
                        *parent_rt_id,
                        *mem,
                        *fuel,
                        *tasks,
                        *lanes,
                        *used_mem,
                    );
                    budget_pins.push((*slot, *gen, node));
                }
                PowerboxSlotKind::Module { digest } => {
                    if let Some(m) = self.durable_modules.get(digest) {
                        module_pins.push((*slot, *gen, Arc::clone(m)));
                    }
                }
                PowerboxSlotKind::JitTable { table_idx } => handles.push(DurableHandle {
                    slot: *slot,
                    generation: *gen,
                    type_id: cap_id::JIT,
                    binding: DurableBinding::JitTable { idx: *table_idx },
                }),
                PowerboxSlotKind::JitCode {
                    table_idx,
                    unit_idx,
                } => handles.push(DurableHandle {
                    slot: *slot,
                    generation: *gen,
                    type_id: cap_id::JIT_CODE,
                    binding: DurableBinding::JitCode {
                        domain: *table_idx,
                        unit: *unit_idx,
                    },
                }),
                PowerboxSlotKind::PipeEnd { .. } => {}
            }
        }
        ch.restore_durable_handles(&hd.powerbox.slot_generations, &handles);
        for (slot, gen, node) in budget_pins {
            ch.pin_budget_slot(slot, gen, node);
        }
        for (slot, gen, m) in module_pins {
            ch.pin_durable_module_slot(slot, gen, m);
        }
        if let Some((ref reg, off, badge)) = hd.powerbox.end_post {
            let rid = self.adopt_on_child(&mut ch, &mut child_rt_to_host_rid, reg);
            ch.restore_end_post(rid, off, badge);
        }
        ch.set_cap_names(&hd.names);
        if let Some(bh) = ch.resolve_cap_name("budget") {
            let slot = temen_ir::handles::slot_of(bh) as u32;
            if let Some(node) = ch.budget_node_of_slot(slot) {
                ch.set_own_budget(node);
            }
        }
        if !hd.jit_tables.is_empty() {
            let tables: Vec<temen_interp::DurableJitTable> = hd
                .jit_tables
                .iter()
                .map(|t| temen_interp::DurableJitTable {
                    mem_log2: t.mem_log2,
                    units_left: t.units_left,
                    bytes_left: t.bytes_left,
                    units: t
                        .units
                        .iter()
                        .map(|u| temen_interp::DurableJitUnit {
                            unit_ir: u.unit_ir.clone(),
                            install_type_id: 0,
                        })
                        .collect(),
                    installed: t.installed.clone(),
                })
                .collect();
            if let Ok(prepared) = Host::prepare_durable_jit(&tables) {
                ch.install_durable_jit(prepared);
            }
        }
        (ch, child_rt_to_host_rid)
    }

    fn collect_unreached_descendants(&mut self, harvest: temen_runtime::DurableFreezeHarvest) {
        let killed_code = KernelTrap::Killed.code();
        for mut hd in harvest.detached_children {
            if let Some(sub) = hd.harvest.take() {
                self.collect_unreached_descendants(*sub);
            }
            if hd.outcome.is_none() || hd.outcome == Some(Err(killed_code)) {
                if let Some(child_mod) = self.durable_modules.get(&hd.module_digest).cloned() {
                    let (child_host, _) = self.build_child_host(&child_mod, &hd);
                    self.unreached.push(temen_interp::PendingDetached {
                        parent_task: 0,
                        slot: hd.slot,
                        child_task: 0,
                        host: Arc::new(Mutex::new(child_host)),
                        spawn: temen_interp::DetachedSpawn {
                            digest: hd.module_digest,
                            module: child_mod,
                            pager: None,
                        },
                        joinable: hd.joinable,
                    });
                }
            }
        }
    }

    fn count_live_fibers(harvest: &temen_runtime::DurableFreezeHarvest) -> u64 {
        let own = harvest.fibers.iter().filter(|f| f.shadow_sp != 0).count() as u64;
        let sub: u64 = harvest
            .detached_children
            .iter()
            .filter_map(|hd| hd.harvest.as_deref())
            .map(Self::count_live_fibers)
            .sum();
        own + sub
    }

    fn count_live_threads(harvest: &temen_runtime::DurableFreezeHarvest) -> u64 {
        let own = harvest
            .threads
            .iter()
            .filter(|t| t.completed_result.is_none())
            .count() as u64;
        let sub: u64 = harvest
            .detached_children
            .iter()
            .filter_map(|hd| hd.harvest.as_deref())
            .map(Self::count_live_threads)
            .sum();
        own + sub
    }

    fn apply_harvest(&mut self, target: &mut Host, harvest: temen_runtime::DurableFreezeHarvest) {
        // #2112 / #2001 — thaw re-charges `FIBER_STACK` per live fiber and `1` spawn slot per
        // live `thread.spawn` vCPU, while keeping live detached-child window `used_mem` and
        // detached-child root `used_spawn` (`1` per live child) in the frozen budget node.
        let fiber_mem = Self::count_live_fibers(&harvest).saturating_mul(temen_ir::FIBER_STACK);
        let live_threads = Self::count_live_threads(&harvest);
        for &(slot, used_mem, used_tasks) in &harvest.budget_usage {
            target.sync_budget_usage(
                slot,
                used_mem.saturating_sub(fiber_mem),
                used_tasks.saturating_sub(live_threads),
            );
        }
        let mut captured: Vec<temen_interp::CapturedDetached> = Vec::new();
        let mut completed: Vec<temen_interp::FrozenDetached> = harvest
            .completed_detached
            .into_iter()
            .map(|(slot, completed_result)| temen_interp::FrozenDetached {
                parent_task: 0,
                slot,
                completed_result,
            })
            .collect();

        for hd in harvest.detached_children {
            let Some(child_mod) = self.durable_modules.get(&hd.module_digest).cloned() else {
                if let Some(outcome) = hd.outcome {
                    completed.push(temen_interp::FrozenDetached {
                        parent_task: 0,
                        slot: hd.slot,
                        completed_result: outcome,
                    });
                }
                continue;
            };
            let id_digest = temen_interp::module_digest(&child_mod);
            if let Some(outcome) = hd.outcome {
                if let Some(sub) = hd.harvest {
                    self.collect_unreached_descendants(*sub);
                }
                completed.push(temen_interp::FrozenDetached {
                    parent_task: 0,
                    slot: hd.slot,
                    completed_result: outcome,
                });
                continue;
            }
            let (mut child_host, mut child_rt_to_host_rid) = self.build_child_host(&child_mod, &hd);
            if !hd.unwound {
                if let Some(sub) = hd.harvest {
                    self.collect_unreached_descendants(*sub);
                }
                self.unreached.push(temen_interp::PendingDetached {
                    parent_task: 0,
                    slot: hd.slot,
                    child_task: 0,
                    host: Arc::new(Mutex::new(child_host)),
                    spawn: temen_interp::DetachedSpawn {
                        digest: id_digest,
                        module: child_mod,
                        pager: None,
                    },
                    joinable: hd.joinable,
                });
                continue;
            }
            if let Some(sub) = hd.harvest {
                self.apply_harvest(&mut child_host, *sub);
            }
            for br in &hd.backed_runs {
                if let std::collections::hash_map::Entry::Vacant(e) =
                    child_rt_to_host_rid.entry(br.region_id)
                {
                    if let Some(backing) = self.rt_region_backing.get(&br.region_id) {
                        let id = child_host.adopt_region(Arc::clone(backing));
                        e.insert(id);
                    }
                }
            }
            let window = reconstruct_mem_layout(
                &child_mod,
                &temen_interp::MemLayout::image(Vec::new()),
                hd.memory.as_ref(),
                true,
                &child_rt_to_host_rid,
                Some(&hd.backed_runs),
            );
            captured.push(temen_interp::CapturedDetached {
                parent_task: 0,
                slot: hd.slot,
                window,
                reserved_log2: hd.reserved_log2,
                host: Arc::new(Mutex::new(child_host)),
                module: child_mod,
                launch: temen_interp::DetachedLaunch {
                    task: 0,
                    digest: id_digest,
                    lane: hd.lane_cap,
                    names: hd.names,
                    pager: None,
                    joinable: hd.joinable,
                },
            });
        }

        if !captured.is_empty() {
            target.set_captured_detached(captured);
        }
        let fibers: Vec<temen_ir::thaw::FrozenFiber> = harvest
            .fibers
            .into_iter()
            .map(|f| temen_ir::thaw::FrozenFiber {
                slot: f.slot,
                func: f.func,
                arg0: f.arg0,
                shadow_sp: f.shadow_sp,
                generation: f.generation,
                consumed: f.consumed,
            })
            .collect();
        let vcpus: Vec<temen_ir::thaw::FrozenVCpu> = harvest
            .threads
            .into_iter()
            .enumerate()
            .map(|(i, t)| temen_ir::thaw::FrozenVCpu {
                task: if t.task > 0 { t.task } else { i + 1 },
                parent_task: t.parent_task,
                slot: t.slot,
                joinable: t.joinable,
                func: t.func,
                args: t.args,
                shadow_sp: t.shadow_sp,
                completed_result: t.completed_result.and_then(Result::ok),
            })
            .collect();
        target.leave_freeze(temen_interp::Residue {
            root_sp: harvest.root_sp,
            fibers,
            vcpus,
            children: harvest.child_generations,
            detached: completed,
            ..Default::default()
        });
    }
}

/// Sync a captured `temen-runtime` durable snapshot (`FORMAT_VERSION = 56`) back onto a legacy
/// [`temen_interp::Host`] when `freeze_harvest` is not present.
fn sync_runtime_snapshot_to_host(host: &mut Host, snap_bytes: &[u8]) {
    let Ok(art) = temen_runtime::decode_runtime_artifact(snap_bytes) else {
        return;
    };
    let fibers: Vec<temen_ir::thaw::FrozenFiber> = art
        .fibers
        .iter()
        .map(|f| temen_ir::thaw::FrozenFiber {
            slot: f.slot as usize,
            func: f.entry_func as i32,
            arg0: f.arg0,
            shadow_sp: f.sp,
            generation: u64::from(f.gen),
            consumed: false,
        })
        .collect();
    let vcpus: Vec<temen_ir::thaw::FrozenVCpu> = art
        .threads
        .iter()
        .enumerate()
        .map(|(i, t)| temen_ir::thaw::FrozenVCpu {
            task: i + 1,
            parent_task: 0,
            slot: temen_ir::handles::slot_of(t.ctx_id as i32),
            joinable: true,
            func: t.entry_func as i32,
            args: vec![t.arg, 0],
            shadow_sp: t.sp,
            completed_result: None,
        })
        .collect();
    host.leave_freeze(temen_interp::Residue {
        root_sp: Some(art.root_sp),
        fibers,
        vcpus,
        ..Default::default()
    });
}

/// Execute [`crate::jit_cap_run`] natively on `temen-runtime` (`Engine::Cranelift`, Stage 3b-9 /
/// Stage 3c-A `#3235`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn jit_cap_run_on_runtime(
    m: &Module,
    entry: u32,
    args: &[i64],
    init: &temen_interp::MemLayout,
    host: &mut Host,
    opts: crate::JitCapOpts,
) -> Result<(temen_jit::JitOutcome, temen_interp::MemLayout), temen_jit::JitError> {
    let reserved_log2 = opts.reserved_log2;
    let table_reserve_log2 = opts.table_reserve_log2;
    let fuel_limit = opts.fuel.unwrap_or(temen_interp::DEFAULT_FUEL);
    let freeze = opts.freeze;
    let user_on_domain_created = opts.on_domain_created;
    let code_cache = opts.code_cache;
    let durable = host.is_durable();
    if durable && host.jit_hosts_threads() {
        return Err(temen_jit::JitError::Unsupported(
            "durable JIT run hosting a unit's threads: the tree-walker declines their freezes",
        ));
    }
    if durable {
        if !jit_relaunches(host) {
            return Err(temen_jit::JitError::Unsupported(
                "durable JIT thaw: a detached child or fork twin the JIT cannot re-create",
            ));
        }
        let mut root_kinds = temen_ir::thaw::CodeFacts::of(m).reseeds();
        root_kinds[0] |= host.jit_hosts_fibers();
        if !reseeds(root_kinds, host.residue()) {
            return Err(temen_jit::JitError::Unsupported(
                "durable JIT thaw: a record kind this run stands up no runtime for",
            ));
        }
    }
    // Compile first so a Cranelift refusal leaves `host` untouched.
    let engine = if let Some(ref cc) = code_cache {
        cc.runtime_cache().get_or_compile_cranelift(m)
    } else {
        compile_cranelift(m)
    }
    .map_err(|e| temen_jit::JitError::Backend(format!("temen-runtime compile: {e}")))?;
    let eff_reserved = if reserved_log2 == 0 {
        m.memory.map_or(0, |mc| mc.size_log2)
    } else {
        reserved_log2
    };
    let root_window = {
        let fresh = RootWindow::fresh(m, eff_reserved);
        let restored = init
            .page_map()
            .window_runs(temen_ir::module_null_guard(), 1u64 << eff_reserved);
        RootWindow {
            grown: init.page_map().grown_bytes(),
            runs: fresh.runs + restored.saturating_sub(temen_ir::WINDOW_RUNS),
            ..fresh
        }
    };
    let Some(_pool_guard) = PoolGuard::acquire_window(root_window) else {
        return Ok((
            temen_jit::JitOutcome::Trapped(temen_jit::TrapKind::ThreadFault),
            init.clone(),
        ));
    };
    let mut durable_modules: HashMap<[u8; 32], Arc<Module>> = HashMap::new();
    if durable {
        collect_durable_modules(host, &mut durable_modules);
    }
    let had_shared_stdout = host.peek_shared_stdout().is_some();
    let had_shared_stderr = host.peek_shared_stderr().is_some();
    let root_std_pb = build_std_powerbox_from_host(host);
    let mut region_map = HostRegionBridgeMap::default();
    let initial_thaw = if durable {
        build_thaw_seed(
            m,
            host,
            0,
            false,
            table_reserve_log2,
            &mut region_map,
            &mut durable_modules,
            &root_std_pb,
        )?
    } else {
        None
    };
    let init_pages = build_init_pages(init, host, &mut region_map);
    let mut jit_handles: Vec<(u32, u32, i32)> = {
        let (handles, _) = host.peek_all_slots();
        let gens = host.slot_generations();
        handles
            .into_iter()
            .filter_map(|dh| match dh.binding {
                temen_interp::DurableBinding::JitTable { idx } => {
                    let gen = gens.get(dh.slot as usize).copied().unwrap_or(0);
                    (gen > 0).then_some((dh.slot, idx, temen_ir::handles::pack(dh.slot, gen)))
                }
                _ => None,
            })
            .collect()
    };
    jit_handles.sort_by_key(|&(slot, _, _)| slot);
    let (mut cfg, std_pb, stolen_procs) = translate_host_to_runtime_with_regions(
        m,
        eff_reserved,
        table_reserve_log2,
        fuel_limit,
        false,
        host,
        &mut region_map,
        Some(root_std_pb),
        code_cache.as_ref().map(|cc| cc.runtime_cache()),
    )?;
    if let Some(ref cc) = code_cache {
        cfg.code_cache = Some(Arc::clone(cc.runtime_cache()));
    }
    let mut rt_region_to_host_id = region_map.rt_to_host;
    // Drop `region_map.by_key` before running so temporary `Arc` handles to pre-existing host
    // regions don't outlive the run and inflate `Arc::strong_count` during R4 freeze checks.
    drop(region_map.by_key);
    if !init.bytes().is_empty() {
        let mut buf = init.bytes().to_vec();
        if init.is_seed() {
            for d in &m.data {
                let off = d.offset as usize;
                let end = off.saturating_add(d.bytes.len());
                if end <= buf.len() {
                    buf[off..end].copy_from_slice(&d.bytes);
                }
            }
        }
        cfg.init_mem = Some(buf);
    }
    cfg.init_pages = init_pages;
    cfg.initial_thaw = initial_thaw;
    if durable {
        cfg.module_digest = Some(temen_runtime::module_digest(m));
    }
    let _freeze_guard = FreezeRetireGuard(freeze.clone());
    if let Some(fc) = freeze {
        let has_shadow = m.memory.and_then(|mc| mc.shadow).is_some();
        let prev_cb = cfg.on_domain_created.take();
        cfg.on_domain_created = Some(Arc::new(move |id, ctl| {
            if id == DomainId(0) {
                if has_shadow {
                    let ctl_f = ctl.clone();
                    fc.publish_callback(Some(Arc::new(move || {
                        let _ = ctl_f.trigger_freeze();
                    })));
                } else {
                    fc.publish_callback(None);
                }
            }
            if let Some(ref prev) = prev_cb {
                prev(id, ctl);
            }
        }));
    }
    if let Some(user_cb) = user_on_domain_created {
        let prev_cb = cfg.on_domain_created.take();
        cfg.on_domain_created = Some(Arc::new(move |id, ctl| {
            if let Some(ref prev) = prev_cb {
                prev(id, ctl.clone());
            }
            user_cb(id, ctl);
        }));
    }
    let mut svc_tickets: Vec<(u64, u32, u32, Vec<i64>, temen_runtime::SvcReplySlotCell)> =
        Vec::new();
    for (ticket, export, op, req_args) in host.drain_svc_queue() {
        let slot_out = Arc::new(std::sync::Mutex::new(None));
        svc_tickets.push((ticket, export, op, req_args.clone(), Arc::clone(&slot_out)));
        cfg.initial_svc_requests
            .push(temen_runtime::InitialSvcRequest {
                export_idx: export,
                op,
                args: req_args,
                reply_slot: slot_out,
            });
    }

    let blocking_states: Vec<Arc<temen_runtime::BlockingState>> = cfg
        .initial_grants
        .iter()
        .filter_map(|g| match &g.kind {
            GrantKind::Blocking(st) => Some(Arc::clone(st)),
            _ => None,
        })
        .collect();
    note_cutover();
    let out = runtime_run(engine, entry, args, cfg);
    drop(_freeze_guard);
    stolen_procs.restore_into(host);
    let total_punts: u64 = blocking_states.iter().map(|st| st.punts()).sum();
    host.completions().note_minted(total_punts);
    host.sync_slot_generations_and_retire(&out.powerbox.slot_generations, &out.powerbox.live_slots);
    let mut rt_region_backing: HashMap<u64, Arc<dyn temen_interp::SharedBacking>> = HashMap::new();
    for (&rt_id, &host_rid) in &rt_region_to_host_id {
        if let Some(b) = host.region(host_rid) {
            rt_region_backing.insert(rt_id, Arc::clone(b));
        }
    }
    for (slot, gen, reg) in &out.powerbox.shared_regions {
        let rt_id = temen_runtime::SharedBacking::region_id(reg.as_ref());
        let host_rid = match rt_region_to_host_id.get(&rt_id).copied() {
            Some(id) => id,
            None => {
                let backing: Arc<dyn temen_interp::SharedBacking> =
                    Arc::new(RuntimeRegionToInterpBridge(Arc::clone(reg)));
                let id = host.adopt_region(Arc::clone(&backing));
                rt_region_to_host_id.insert(rt_id, id);
                rt_region_backing.insert(rt_id, backing);
                id
            }
        };
        host.pin_shared_region_slot(*slot, *gen, host_rid);
    }
    for (slot, gen, reg, off, badge) in &out.powerbox.region_posts {
        let rt_id = temen_runtime::SharedBacking::region_id(reg.as_ref());
        let host_rid = match rt_region_to_host_id.get(&rt_id).copied() {
            Some(id) => id,
            None => {
                let backing: Arc<dyn temen_interp::SharedBacking> =
                    Arc::new(RuntimeRegionToInterpBridge(Arc::clone(reg)));
                let id = host.adopt_region(Arc::clone(&backing));
                rt_region_to_host_id.insert(rt_id, id);
                rt_region_backing.insert(rt_id, backing);
                id
            }
        };
        host.pin_region_post_slot(*slot, *gen, host_rid, *off, *badge);
    }
    if !out.jit_tables.is_empty() {
        let mut tables = host.capture_durable_jit();
        for (rt_idx, &(_, host_table_idx, _)) in jit_handles.iter().enumerate() {
            let Some(tsnap) = out.jit_tables.get(rt_idx) else {
                continue;
            };
            let Some(dst) = tables.get_mut(host_table_idx as usize) else {
                continue;
            };
            dst.units_left = tsnap.units_left;
            dst.bytes_left = tsnap.bytes_left;
            dst.installed = tsnap.installed.clone();
            dst.units = tsnap
                .units
                .iter()
                .map(|u| temen_interp::DurableJitUnit {
                    unit_ir: u.unit_ir.clone(),
                    install_type_id: 0,
                })
                .collect();
        }
        if let Ok(prepared) = Host::prepare_durable_jit(&tables) {
            host.install_durable_jit(prepared);
        }
        for &(slot, gen, rt_table_idx, unit_idx) in &out.powerbox.jit_codes {
            if let Some(&(_, host_table_idx, _)) = jit_handles.get(rt_table_idx as usize) {
                host.pin_jit_code_slot(slot, gen, host_table_idx, unit_idx);
            }
        }
    }
    let is_frozen = durable && (out.freeze_harvest.is_some() || out.snapshot.is_some());
    for (ticket, export, op, req_args, slot_out) in svc_tickets {
        let slot = slot_out.lock().unwrap_or_else(|e| e.into_inner()).take();
        match slot.and_then(|s| s.take()) {
            Some(temen_kernel::SvcReply::Err(e)) if is_frozen && e == temen_ir::errno::EBADF => {
                host.requeue_svc(ticket, export, op, req_args);
            }
            Some(reply) => {
                let legacy_reply = match reply {
                    temen_kernel::SvcReply::Ok(vals) => temen_interp::Reply::Results(vals),
                    temen_kernel::SvcReply::Err(e) => temen_interp::Reply::Failed(e),
                    temen_kernel::SvcReply::Trapped(_) => {
                        temen_interp::Reply::Failed(temen_ir::errno::EBADF)
                    }
                    _ => temen_interp::Reply::Failed(temen_ir::errno::EINVAL),
                };
                host.deliver_svc_result(ticket, legacy_reply);
            }
            None => {
                host.requeue_svc(ticket, export, op, req_args);
            }
        }
    }
    if !had_shared_stdout {
        host.append_stdout(&std_pb.take_stdout());
    } else {
        let _ = std_pb.take_stdout();
    }
    if !had_shared_stderr {
        host.append_stderr(&std_pb.take_stderr());
    } else {
        let _ = std_pb.take_stderr();
    }
    for note in out.notes {
        host.note(note);
    }
    host.clock_ns = std_pb.current_clock_ns();
    host.set_fuel_left(fuel_limit.saturating_sub(out.fuel_used));
    if let Some(addr) = out.fault_addr {
        let _ = addr;
    }
    let layout = reconstruct_mem_layout(
        m,
        init,
        out.memory.as_ref(),
        durable,
        &rt_region_to_host_id,
        None,
    );
    if durable {
        if matches!(out.exit, ContextExit::Returned(_)) {
            if let Some(harvest) = out.freeze_harvest {
                let mut rt_budget_to_host_node: HashMap<u32, u32> = HashMap::new();
                rt_budget_to_host_node.insert(0, 0);
                for (slot, _, kind) in &out.powerbox.slots {
                    if let temen_runtime::PowerboxSlotKind::Budget { rt_id, .. } = kind {
                        if let Some(node) = host.budget_node_of_slot(*slot) {
                            rt_budget_to_host_node.insert(*rt_id, node);
                        }
                    }
                }
                let root_ref = host.new_captured_child();
                let mut sync = HarvestSyncCtx {
                    root_host: &root_ref,
                    durable_modules: &durable_modules,
                    rt_region_backing,
                    rt_budget_to_host_node,
                    unreached: Vec::new(),
                };
                sync.apply_harvest(host, *harvest);
                if !sync.unreached.is_empty() {
                    host.set_unreached_detached(sync.unreached);
                }
            } else {
                for &(slot, used_mem, used_tasks) in &out.powerbox.budget_usage {
                    host.sync_budget_usage(slot, used_mem, used_tasks);
                }
                if let Some(ref snap_bytes) = out.snapshot {
                    sync_runtime_snapshot_to_host(host, snap_bytes);
                }
            }
        } else {
            for &(slot, used_mem, used_tasks) in &out.powerbox.budget_usage {
                host.sync_budget_usage(slot, used_mem, used_tasks);
            }
            host.drop_freeze();
        }
    }
    let outcome = match out.exit {
        ContextExit::Returned(v) => temen_jit::JitOutcome::Returned(v),
        ContextExit::Exited(code) | ContextExit::Trapped(KernelTrap::Exit(code)) => {
            temen_jit::JitOutcome::Exited(code)
        }
        ContextExit::Trapped(t) => {
            let kind = temen_jit::TrapKind::from_code(t.code() as u32)
                .unwrap_or(temen_jit::TrapKind::SetjmpFault);
            temen_jit::JitOutcome::Trapped(kind)
        }
    };
    Ok((outcome, layout))
}

/// Compiled native code kept across runs (`RunConfig::jit_code`, `#2145`, `#2452`), backed by
/// `temen-runtime`'s [`temen_runtime::CodeCache`].
#[derive(Clone, Default)]
pub struct JitCodeCache {
    runtime: Arc<temen_runtime::CodeCache>,
}

impl JitCodeCache {
    /// An in-memory compiled-code cache shared across runs.
    pub fn new() -> Self {
        Self::default()
    }

    /// A cache that keeps the code it compiles in the directory at `dir` too, made if it does not
    /// exist: a later process handed a cache over the same directory defines the code of the
    /// programs and children this one compiled, instead of compiling them (`#2452`).
    pub fn kept_in(dir: impl Into<std::path::PathBuf>) -> std::io::Result<JitCodeCache> {
        let dir = temen_jit::CodeDir::open(dir)?;
        Ok(JitCodeCache {
            runtime: Arc::new(temen_runtime::CodeCache::with_disk_dir(dir)),
        })
    }

    pub(crate) fn runtime_cache(&self) -> &Arc<temen_runtime::CodeCache> {
        &self.runtime
    }

    /// How many §14 children it holds a compile of.
    pub fn children_compiled(&self) -> usize {
        self.runtime.compiled()
    }

    /// How many programs it holds a compile of.
    pub fn compiled(&self) -> usize {
        self.runtime.compiled()
    }

    /// How many modules this cache replayed from its on-disk [`temen_jit::CodeDir`] without
    /// running Cranelift compilation.
    pub fn disk_replays(&self) -> u64 {
        self.runtime.disk_replays()
    }
}

impl std::fmt::Debug for JitCodeCache {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("JitCodeCache")
            .field("compiled", &self.compiled())
            .finish()
    }
}
