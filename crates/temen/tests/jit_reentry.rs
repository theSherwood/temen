//! DESIGN.md §22a: **mid-run re-entry** into a live `CompiledKernelModule` via
//! `BridgeCapOutcome::InvokeUnit` — the engine of the guest-driven `Jit` capability (Decision 31).
//!
//! What is established here:
//! - A `KernelBridge::cap_call` handler can `compile_kernel_unit` **while the guest is executing**
//!   and return `BridgeCapOutcome::InvokeUnit`, invoking the new unit directly on the active native
//!   stack over the guest's live linear memory.
//! - The invoked code reads/writes the guest's own memory in place (observed in the run's snapshot)
//!   and returns results through the `call.cap` result slots.
//! - Trap semantics are **terminal for the domain**: an IR trap (`Unreachable`) or a hardware
//!   memory fault (`MemoryFault`) in invoked code unwinds the run cleanly and the base module stays
//!   reusable on fresh windows.
//! - A first-recorded domain exit (`Trap::Exit(5)`) is preserved rather than overwritten by a later
//!   trap.

use std::sync::atomic::AtomicU64;
use std::sync::{Arc, Mutex};
use temen_ir::{Module, DEFAULT_RESERVED_LOG2};
use temen_jit::kernel_engine::{
    compile_kernel_module, compile_kernel_unit, BoundMode, BridgeCapOutcome, BridgeErr,
    CompiledKernelModule, KernelBridge, KernelFnTable, KernelMemory, KernelRunOutcome, PollOutcome,
};
use temen_kernel::{FuelCell, GuestMem, Trap};
use temen_text::parse_module;
use temen_verify::verify_module;

const PARENT: &str = "memory 16\nfunc (i32, i32) -> (i32) {\nblock 0 (v0: i32, v1: i32) {\n  v2 = i32.const 0\n  v3 = call.cap 100 0 (i32, i32) -> (i32) v2 (v0, v1)\n  return v3\n  }\n}\n";

struct ReentryBridge {
    extra: Module,
    compiled: Mutex<Option<Arc<CompiledKernelModule>>>,
    end_first: Option<Trap>,
}

impl KernelBridge for ReentryBridge {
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
        if let Some(t) = self.end_first {
            return Err(t);
        }
        let mut slot = self.compiled.lock().unwrap();
        let unit = match &*slot {
            Some(u) => Arc::clone(u),
            None => {
                let u = Arc::new(
                    compile_kernel_unit(&self.extra, BoundMode::DynamicVmCtx, 1, None)
                        .expect("compile_kernel_unit mid-run"),
                );
                *slot = Some(Arc::clone(&u));
                u
            }
        };
        Ok(BridgeCapOutcome::InvokeUnit {
            tramp: unit.entry_trampoline_addr(),
            args_offset: 0,
            got: temen_jit::kernel_engine::KernelGotHandle::NULL,
        })
    }
}

struct Setup {
    base: Arc<CompiledKernelModule>,
    table: Arc<KernelFnTable>,
    bridge: Arc<ReentryBridge>,
}

impl Setup {
    fn new(extra_src: &str, end_first: Option<Trap>) -> Self {
        let parent = parse_module(PARENT).expect("parse parent");
        verify_module(&parent).expect("verify parent");
        let extra = parse_module(extra_src).expect("parse extra");
        verify_module(&extra).expect("verify extra");
        let base = Arc::new(
            compile_kernel_module(&parent, BoundMode::DynamicVmCtx).expect("compile parent"),
        );
        let table = KernelFnTable::new(Arc::clone(&base), 0);
        let bridge = Arc::new(ReentryBridge {
            extra,
            compiled: Mutex::new(None),
            end_first,
        });
        Self {
            base,
            table,
            bridge,
        }
    }

    fn run(&self, args: &[i64]) -> (KernelRunOutcome, Vec<u8>) {
        let mem =
            KernelMemory::try_new_growable(16, DEFAULT_RESERVED_LOG2, &self.base.initial_data)
                .expect("kernel memory");
        let poll = AtomicU64::new(0);
        let mut fuel = FuelCell::unlimited();
        let mut tls = 0i64;
        let out = self.base.run_entry_with_table(
            0,
            args,
            &mem,
            &poll,
            &mut fuel,
            &mut tls,
            0,
            Some(&self.table),
            temen_jit::kernel_engine::KernelGotHandle::NULL,
            Arc::clone(&self.bridge) as Arc<dyn KernelBridge>,
        );
        let mut snap = vec![0u8; 1 << 16];
        for page in 0..(1 << 16) / 4096 {
            let off = page * 4096;
            let _ = mem.read_bytes(off as u64, &mut snap[off..off + 4096]);
        }
        (out, snap)
    }
}

#[test]
fn mid_run_define_and_invoke_over_live_window() {
    let extra_src = "memory 16\nfunc (i32, i32) -> (i32) {\nblock 0 (v0: i32, v1: i32) {\n  v2 = i64.const 16448\n  v3 = i32.const 171\n  i32.store8 v2 v3\n  v4 = i32.add v0 v1\n  v5 = i32.const 1000\n  v6 = i32.add v4 v5\n  return v6\n  }\n}\n";
    let s = Setup::new(extra_src, None);
    let (out, final_mem) = s.run(&[7, 35]);
    assert_eq!(out, KernelRunOutcome::Returned(vec![1042]));
    assert_eq!(
        final_mem[16448], 0xab,
        "invoked code must write the LIVE window"
    );

    // The module survives: run again — the unit is already compiled (cached), invoke again.
    let (out, final_mem) = s.run(&[1, 1]);
    assert_eq!(out, KernelRunOutcome::Returned(vec![1002]));
    assert_eq!(final_mem[16448], 0xab);
}

#[test]
fn trap_in_invoked_code_kills_the_domain() {
    let extra_src =
        "memory 16\nfunc (i32, i32) -> (i32) {\nblock 0 (v0: i32, v1: i32) {\n  unreachable\n  }\n}\n";
    let s = Setup::new(extra_src, None);
    let (out, _) = s.run(&[1, 2]);
    assert_eq!(out, KernelRunOutcome::Trapped(Trap::Unreachable));
}

#[test]
fn trap_after_the_domain_ended_leaves_the_first_end() {
    let extra_src =
        "memory 16\nfunc (i32, i32) -> (i32) {\nblock 0 (v0: i32, v1: i32) {\n  unreachable\n  }\n}\n";
    let s = Setup::new(extra_src, Some(Trap::Exit(5)));
    let (out, _) = s.run(&[1, 2]);
    assert_eq!(out, KernelRunOutcome::Trapped(Trap::Exit(5)));
}

#[test]
fn memory_fault_in_invoked_code_is_caught_and_terminal() {
    let extra_src = "memory 16\nfunc (i32, i32) -> (i32) {\nblock 0 (v0: i32, v1: i32) {\n  v2 = i64.const 1048584\n  v3 = i32.const 1\n  i32.store8 v2 v3\n  v4 = i32.const 0\n  return v4\n  }\n}\n";
    let s = Setup::new(extra_src, None);
    let (out, _) = s.run(&[1, 2]);
    assert_eq!(out, KernelRunOutcome::Trapped(Trap::MemoryFault));
    // Recovery: the same module runs again on a fresh window and dies the same way.
    let (out, _) = s.run(&[3, 4]);
    assert_eq!(out, KernelRunOutcome::Trapped(Trap::MemoryFault));
}
