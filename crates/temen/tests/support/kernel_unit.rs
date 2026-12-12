//! Shared low-level `temen_jit::kernel_engine` harness for §22 unit / dynamic-linking tests
//! (`dynlink_repl`, `dynlink_resolve`, `dynlink_runtime`, `jit_compaction`, `jit_incremental`).

#![allow(dead_code)]

use std::sync::atomic::AtomicU64;
use std::sync::Arc;
use temen_ir::Module;
use temen_jit::kernel_engine::{
    compile_kernel_module, compile_kernel_unit, BoundMode, BridgeCapOutcome, BridgeErr,
    CompiledKernelModule, KernelBridge, KernelFnTable, KernelMemory, KernelRunOutcome, PollOutcome,
};
use temen_jit::{JitOutcome, TrapKind};
use temen_kernel::{FuelCell, GuestMem, Trap};

/// Inert [`KernelBridge`] for tests that exercise compiled code + `KernelFnTable` without
/// capabilities, threads, or fibers.
pub struct InertBridge;

impl KernelBridge for InertBridge {
    fn on_poll(
        &self,
        _flags: u64,
        _upcall_depth: u32,
        _fuel: &mut FuelCell,
    ) -> Result<PollOutcome, Trap> {
        Ok(PollOutcome::Continue)
    }

    fn on_fuel_refill(&self, fuel: &mut FuelCell) -> Result<(), Trap> {
        fuel.remaining = u64::MAX / 2;
        Ok(())
    }

    fn futex_wait(
        &self,
        _addr: u64,
        _expected: i64,
        _width64: bool,
        _timeout_ns: i64,
        _fuel: &mut FuelCell,
    ) -> Result<i32, BridgeErr> {
        Err(Trap::ThreadFault.into())
    }

    fn futex_notify(&self, _addr: u64, _count: u32) -> Result<i32, Trap> {
        Err(Trap::ThreadFault)
    }

    fn thread_spawn(
        &self,
        _unit_id: u32,
        _func_idx: u32,
        _arg0: i64,
        _arg1: i64,
        _fuel: &mut FuelCell,
    ) -> Result<i32, Trap> {
        Err(Trap::ThreadFault)
    }

    fn thread_join(&self, _handle: i32, _fuel: &mut FuelCell) -> Result<(i64, i64), BridgeErr> {
        Err(Trap::ThreadFault.into())
    }

    fn fiber_new(&self, _func_idx: u32, _arg0: i64) -> Result<i64, Trap> {
        Err(Trap::FiberFault)
    }

    fn fiber_resume(
        &self,
        _handle: i64,
        _val: i64,
        _block: bool,
        _fuel: &mut FuelCell,
        _carrier_tls: &mut i64,
    ) -> Result<(i32, i64), BridgeErr> {
        Err(Trap::FiberFault.into())
    }

    fn fiber_suspend(&self, _val: i64) -> Result<i64, BridgeErr> {
        Err(Trap::FiberFault.into())
    }

    fn cap_call(
        &self,
        _handle: i32,
        _type_id: u32,
        _op: u32,
        _args: &[i64],
        _results: &mut [i64],
        _upcall_depth: u32,
        _fuel: &mut FuelCell,
        _carrier_tls: &mut i64,
    ) -> Result<BridgeCapOutcome, Trap> {
        Err(Trap::CapFault)
    }
}

pub fn to_jit_outcome(out: KernelRunOutcome) -> JitOutcome {
    match out {
        KernelRunOutcome::Returned(v) => JitOutcome::Returned(v),
        KernelRunOutcome::Trapped(t) => JitOutcome::Trapped(
            TrapKind::from_code(t.code() as u32).unwrap_or(TrapKind::ThreadFault),
        ),
        KernelRunOutcome::HostUnwind | KernelRunOutcome::Frozen(_) => {
            JitOutcome::Trapped(TrapKind::ThreadFault)
        }
    }
}

/// A compiled base module + its live [`KernelFnTable`] + linear memory (if declared).
pub struct KernelDomain {
    pub base: Arc<CompiledKernelModule>,
    pub table: Arc<KernelFnTable>,
    pub mem: Arc<KernelMemory>,
    pub next_unit_id: u32,
}

impl KernelDomain {
    pub fn new(m: &Module, reserved_log2: u8, table_log2: u8) -> Self {
        let base =
            Arc::new(compile_kernel_module(m, BoundMode::DynamicVmCtx).expect("compile base"));
        let mem = match m.memory {
            Some(mem) => KernelMemory::try_new_growable(
                mem.size_log2,
                reserved_log2.max(mem.size_log2),
                &base.initial_data,
            )
            .expect("kernel memory"),
            None => KernelMemory::empty(),
        };
        let table = KernelFnTable::new(Arc::clone(&base), table_log2);
        Self {
            base,
            table,
            mem,
            next_unit_id: 1,
        }
    }

    pub fn compile_unit(&mut self, unit: &Module) -> Arc<CompiledKernelModule> {
        let id = self.next_unit_id;
        self.next_unit_id += 1;
        Arc::new(
            compile_kernel_unit(unit, BoundMode::DynamicVmCtx, id, None)
                .expect("compile kernel unit"),
        )
    }

    pub fn run_base(&self, func_idx: u32, args: &[i64]) -> JitOutcome {
        self.run_in(&self.base, func_idx, args)
    }

    pub fn run_in(&self, module: &CompiledKernelModule, func_idx: u32, args: &[i64]) -> JitOutcome {
        let poll = AtomicU64::new(0);
        let mut fuel = FuelCell::unlimited();
        let mut tls = 0i64;
        let out = module.run_entry_with_table(
            func_idx,
            args,
            &self.mem,
            &poll,
            &mut fuel,
            &mut tls,
            0,
            Some(&self.table),
            temen_jit::kernel_engine::KernelGotHandle::NULL,
            Arc::new(InertBridge),
        );
        to_jit_outcome(out)
    }

    pub fn snapshot_mem(&self, len: usize) -> Vec<u8> {
        let mapped = self.mem.mapped() as usize;
        let n = len.min(mapped);
        if n == 0 {
            return Vec::new();
        }
        self.mem.snapshot_prefix(n).unwrap_or_else(|| vec![0u8; n])
    }
}
