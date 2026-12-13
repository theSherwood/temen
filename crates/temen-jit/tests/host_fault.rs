//! #2996 — a fault that host code takes on the guest's window inside a guarded call is a host bug,
//! not the guest's `MemoryFault`. A build with debug assertions (this suite's) dies of it, with the
//! faulting pc and address reported, instead of unwinding past the host's frames.
//!
//! A death test: the parent re-runs this test binary with `TEMEN_HOST_FAULT_CHILD` set, so only the
//! child process faults, and reads how it died.
#![cfg(any(
    all(unix, target_arch = "x86_64"),
    all(unix, target_arch = "aarch64"),
    all(windows, target_arch = "x86_64")
))]

use std::process::Command;
use std::sync::atomic::AtomicU64;
use std::sync::Arc;
use temen_jit::kernel_engine::{
    compile_kernel_module, BoundMode, BridgeCapOutcome, BridgeErr, KernelBridge, KernelMemory,
    PollOutcome,
};
use temen_kernel::{FuelCell, Trap};
use temen_text::parse_module;

const CHILD: &str = "TEMEN_HOST_FAULT_CHILD";

struct FaultyBridge {
    mem: Arc<KernelMemory>,
}

impl KernelBridge for FaultyBridge {
    fn on_poll(&self, _: u64, _: u32, _: &mut FuelCell) -> Result<PollOutcome, Trap> {
        Ok(PollOutcome::Continue)
    }
    fn on_fuel_refill(&self, _: &mut FuelCell) -> Result<(), Trap> {
        Err(Trap::OutOfFuel)
    }
    fn futex_wait(
        &self,
        _: u64,
        _: i64,
        _: bool,
        _: i64,
        _: &mut FuelCell,
    ) -> Result<i32, BridgeErr> {
        Err(Trap::ThreadFault.into())
    }
    fn futex_notify(&self, _: u64, _: u32) -> Result<i32, Trap> {
        Err(Trap::ThreadFault)
    }
    fn thread_spawn(&self, _: u32, _: u32, _: i64, _: i64, _: &mut FuelCell) -> Result<i32, Trap> {
        Err(Trap::ThreadFault)
    }
    fn thread_join(&self, _: i32, _: &mut FuelCell) -> Result<(i64, i64), BridgeErr> {
        Err(Trap::ThreadFault.into())
    }
    fn fiber_new(&self, _: u32, _: i64) -> Result<i64, Trap> {
        Err(Trap::FiberFault)
    }
    fn fiber_resume(
        &self,
        _: i64,
        _: i64,
        _: bool,
        _: &mut FuelCell,
        _: &mut i64,
    ) -> Result<(i32, i64), BridgeErr> {
        Err(Trap::FiberFault.into())
    }
    fn fiber_suspend(&self, _: i64) -> Result<i64, BridgeErr> {
        Err(Trap::FiberFault.into())
    }
    fn cap_call(
        &self,
        _: i32,
        _: u32,
        _: u32,
        _: &[i64],
        _: &mut [i64],
        _: u32,
        _: &mut FuelCell,
        _: &mut i64,
    ) -> Result<BridgeCapOutcome, Trap> {
        // Deliberate host bug: write past the 64 KiB mapped prefix into the reserved tail.
        // SAFETY: death-test child intentionally faults on the guard tail.
        unsafe { core::ptr::write_volatile(self.mem.base().add(1 << 20), 1) };
        Ok(BridgeCapOutcome::Ready)
    }
}

const CALLS_THE_THUNK: &str = "memory 16
func () -> (i64) {
block 0 () {
  vh = i32.const 0
  call.cap 2 0 () -> () vh ()
  vr = i64.const 7
  return vr
  }
}
";

/// The child: runs the module, whose bridge faults. Does nothing unless the parent started it.
#[test]
fn child_a_thunk_faults_on_the_window() {
    if std::env::var_os(CHILD).is_none() {
        return;
    }
    let m = parse_module(CALLS_THE_THUNK).expect("parse");
    temen_verify::verify_module(&m).expect("verify");
    let km = compile_kernel_module(&m, BoundMode::DynamicVmCtx).expect("compile");
    let mem = KernelMemory::try_new_growable(16, 22, &[]).expect("mem");
    let poll = AtomicU64::new(0);
    let mut fuel = FuelCell::unlimited();
    let mut tls = 0i64;
    let bridge: Arc<dyn KernelBridge> = Arc::new(FaultyBridge {
        mem: Arc::clone(&mem),
    });
    let out = km.run_entry(0, &[], &mem, &poll, &mut fuel, &mut tls, bridge);
    // Reached only if the fault did not kill the process.
    println!("SURVIVED: {out:?}");
}

#[cfg(debug_assertions)]
#[test]
fn a_host_fault_on_the_window_kills_the_process_and_names_the_pc() {
    let out = Command::new(std::env::current_exe().expect("this test binary"))
        .args([
            "--exact",
            "child_a_thunk_faults_on_the_window",
            "--nocapture",
        ])
        .env(CHILD, "1")
        .output()
        .expect("run the child");
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        !stdout.contains("SURVIVED"),
        "the host fault was taken as the guest's: {stdout}"
    );
    assert!(
        stderr
            .contains("temen-jit: host code faulted on guest memory inside a guarded call: pc=0x")
            && stderr.contains("addr=0x"),
        "no report of the faulting pc and address: {stderr}"
    );
    #[cfg(unix)]
    {
        use std::os::unix::process::ExitStatusExt;
        let sig = out.status.signal();
        assert!(
            sig == Some(libc::SIGSEGV) || sig == Some(libc::SIGBUS),
            "the child should die of the fault, not {:?}: {stderr}",
            out.status
        );
    }
    #[cfg(windows)]
    assert_eq!(
        out.status.code(),
        Some(0xC000_0005_u32 as i32),
        "the child should die of the access violation: {stderr}"
    );
}
