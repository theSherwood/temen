//! Personality-agnostic `#![no_std]` + `alloc` RV64GC + Sv39 Linux virtual machine (`#3549`).
//!
//! Designed with zero external dependencies and `#![forbid(unsafe_code)]` so the **exact same**
//! emulator core runs natively on Cranelift, in the browser on `WasmJit` / `Bytecode` (via
//! `temen-llvm`), and inside downstream consumers like Unir (`unir#830`, Invariant 15).

#![no_std]
#![forbid(unsafe_code)]

extern crate alloc;

pub mod bus;
pub mod cpu;
pub mod csr;
pub mod devices;
pub mod dram;
pub mod exception;
pub mod fdt;
pub mod float_ops;
pub mod host_io;
pub mod interrupt;
pub mod micro_guest;
pub mod sbi;
pub mod virtio;

use alloc::string::String;
use alloc::sync::Arc;
use alloc::vec::Vec;

use crate::bus::Bus;
use crate::cpu::{Cpu, Mode};
use crate::csr::{MEDELEG, MIDELEG};
use crate::dram::{DEFAULT_DRAM_SIZE, DRAM_BASE};
use crate::exception::{Exception, Trap};
use crate::host_io::{NullHostIo, Rv64HostIo};
use crate::micro_guest::KERNEL_LOAD_ADDR;

/// Configuration for a [`Machine`] instance.
#[derive(Clone, Debug)]
pub struct MachineConfig {
    /// Guest physical RAM size in bytes (default 64 MiB).
    pub dram_size: usize,
    /// `virtio-gpu` scanout width in pixels.
    pub display_width: u32,
    /// `virtio-gpu` scanout height in pixels.
    pub display_height: u32,
    /// `virtio-9p` mount tag advertised to Linux (e.g. `"unir"` or `"host"`).
    pub mount_tag: String,
    /// Kernel command line (`chosen/bootargs` in DTB).
    pub bootargs: String,
}

impl Default for MachineConfig {
    fn default() -> Self {
        Self {
            dram_size: DEFAULT_DRAM_SIZE,
            display_width: 640,
            display_height: 480,
            mount_tag: String::from("host"),
            bootargs: String::from("console=ttyS0 root=/dev/vda ro rootfstype=squashfs quiet"),
        }
    }
}

/// Outcome returned by [`Machine::step_budget`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StepOutcome {
    /// Machine executed `executed` instructions and is still running.
    Running { executed: u64 },
    /// Guest requested clean poweroff / reboot (via SBI SRST or SiFive syscon).
    Shutdown(u32),
    /// Guest hit an unrecoverable fatal trap.
    FatalTrap,
}

/// Complete single-hart RV64GC + Sv39 virtual machine with 6 VirtIO/MMIO host-I/O seams.
pub struct Machine {
    pub cpu: Cpu,
    pub dtb_addr: u64,
    pub total_insns: u64,
}

impl Machine {
    /// Creates a new RV64GC machine seeded with `boot_wall_ns` (Goldfish RTC epoch) and immutable
    /// read-only SquashFS `rootfs` (`Arc<[u8]>` so forked timelines share one backing).
    pub fn new(config: MachineConfig, boot_wall_ns: u64, rootfs: Arc<[u8]>) -> Self {
        let bus = Bus::new(
            config.dram_size,
            boot_wall_ns,
            config.display_width,
            config.display_height,
            &config.mount_tag,
            rootfs,
        );
        Self {
            cpu: Cpu::new(bus),
            dtb_addr: 0,
            total_insns: 0,
        }
    }

    /// Loads an unmodified RV64GC Linux `Image` (or S-mode flat kernel) at `0x8020_0000`, builds
    /// and places the FDT DTB near the top of RAM, and configures direct S-mode boot with the
    /// built-in SBI v0.2 `ecall` shim (`a0 = 0`, `a1 = dtb_addr`).
    pub fn load_linux_image(&mut self, kernel: &[u8], bootargs: &str) -> Result<(), Exception> {
        let dram_size = self.cpu.bus.dram.size();
        let kernel_off = (KERNEL_LOAD_ADDR - DRAM_BASE) as usize;
        self.cpu.bus.load_dram(kernel_off, kernel)?;

        let dtb = fdt::build_dtb(dram_size, bootargs);
        let dtb_reserve = ((dtb.len() as u64).div_ceil(4096) * 4096).max(0x10_0000);
        let dtb_off = dram_size
            .checked_sub(dtb_reserve)
            .ok_or(Exception::StoreAMOAccessFault)?;
        self.cpu.bus.load_dram(dtb_off as usize, &dtb)?;
        self.dtb_addr = DRAM_BASE + dtb_off;

        self.cpu.pc = KERNEL_LOAD_ADDR;
        self.cpu.mode = Mode::Supervisor;
        self.cpu.sbi_enabled = true;
        // Delegate standard S-mode exceptions (page faults, u-mode ecall, breakpoints) & interrupts.
        self.cpu.state.write(MEDELEG, 0xb109);
        self.cpu.state.write(MIDELEG, 0x0222);
        self.cpu.xregs.write(10, 0); // a0 = hartid 0
        self.cpu.xregs.write(11, self.dtb_addr); // a1 = DTB physical address
        Ok(())
    }

    /// Loads a raw M-mode binary (e.g. a `riscv-tests` vector) at `DRAM_BASE` (`0x8000_0000`).
    pub fn load_raw_at_dram_base(&mut self, binary: &[u8]) -> Result<(), Exception> {
        self.cpu.bus.load_dram(0, binary)?;
        self.cpu.pc = DRAM_BASE;
        self.cpu.mode = Mode::Machine;
        self.cpu.sbi_enabled = false;
        Ok(())
    }

    /// Executes up to `max_insns` RV64GC instructions, servicing SBI v0.2 `ecall`s, interrupts,
    /// virtual timers, and async VirtIO host I/O (`virtio-input`, `virtio-net`, `uart`).
    pub fn step_budget(&mut self, host: &mut dyn Rv64HostIo, max_insns: u64) -> StepOutcome {
        let mut executed = 0u64;
        while executed < max_insns {
            if let Some(code) = self.cpu.bus.syscon.shutdown_code {
                return StepOutcome::Shutdown(code);
            }
            // Poll devices and advance virtual timers every 64 instructions (fast, deterministic).
            if (executed & 63) == 0 {
                self.cpu.devices_increment(64);
                if let Some(intr) = self.cpu.check_pending_interrupt(host) {
                    intr.take_trap(&mut self.cpu);
                }
            }

            match self.cpu.execute(host) {
                Ok(_) => {
                    executed += 1;
                    self.total_insns += 1;
                }
                Err(Exception::EnvironmentCallFromSMode) if self.cpu.sbi_enabled => {
                    let shutdown = sbi::handle_sbi_ecall(&mut self.cpu, host);
                    executed += 1;
                    self.total_insns += 1;
                    if shutdown {
                        return StepOutcome::Shutdown(
                            self.cpu.bus.syscon.shutdown_code.unwrap_or(0x5555),
                        );
                    }
                }
                Err(exc) => {
                    let trap = exc.take_trap(&mut self.cpu);
                    executed += 1;
                    self.total_insns += 1;
                    if matches!(trap, Trap::Fatal) {
                        return StepOutcome::FatalTrap;
                    }
                }
            }
        }
        StepOutcome::Running { executed }
    }

    /// Executes one official `riscv-tests` flat binary loaded at `DRAM_BASE`, returning `Ok(())`
    /// when it finishes via `ecall` (`a7 == 93`, `a0 == 0`) or exits cleanly with `a0 == 0`.
    pub fn run_riscv_test(binary: &[u8], max_insns: u64) -> Result<(), u64> {
        let cfg = MachineConfig {
            dram_size: 4 * 1024 * 1024,
            display_width: 64,
            display_height: 64,
            ..MachineConfig::default()
        };
        let mut m = Machine::new(cfg, 0, Arc::from(Vec::new()));
        m.load_raw_at_dram_base(binary).map_err(|_| u64::MAX)?;
        let mut null_host = NullHostIo;
        let end = DRAM_BASE + (binary.len() as u64);
        for _ in 0..max_insns {
            // Physical-mode tests (`-p-`) jump to `tohost` / loop at end once done.
            if !m.cpu.is_paging_enabled() && (m.cpu.pc < DRAM_BASE || m.cpu.pc >= end) {
                break;
            }
            match m.cpu.execute(&mut null_host) {
                Ok(_) => {}
                Err(
                    exc @ (Exception::EnvironmentCallFromUMode
                    | Exception::EnvironmentCallFromSMode
                    | Exception::EnvironmentCallFromMMode),
                ) => {
                    // `riscv-tests` terminates by invoking `ecall` with `a7 == 93` (SYS_exit)
                    // and `a0 == 0` on PASS (or `(testnum << 1) | 1` on FAIL).
                    if m.cpu.xregs.read(17) == 93 && m.cpu.mode == Mode::Machine {
                        let a0 = m.cpu.xregs.read(10);
                        return if a0 == 0 { Ok(()) } else { Err(a0) };
                    }
                    exc.take_trap(&mut m.cpu);
                }
                Err(exc) => {
                    exc.take_trap(&mut m.cpu);
                }
            }
        }
        let a0 = m.cpu.xregs.read(10);
        if a0 == 0 && m.cpu.mode == Mode::Machine {
            Ok(())
        } else {
            Err(a0.max(1))
        }
    }

    /// Forces a full-frame `virtio-gpu` scanout presentation onto `host` (called after thaw /
    /// display reconnect so newly attached surfaces immediately receive the full frame).
    pub fn flush_display(&self, host: &mut dyn Rv64HostIo) -> bool {
        self.cpu.bus.gpu.dev.flush_full_scanout(host)
    }

    /// Returns the current `virtio-gpu` scanout framebuffer if initialized.
    pub fn current_scanout(&self) -> Option<host_io::GpuScanout> {
        self.cpu.bus.gpu.dev.current_scanout()
    }

    /// Current Goldfish RTC virtual wall-clock time in nanoseconds.
    pub fn rtc_now_ns(&self) -> u64 {
        self.cpu.bus.rtc.now_ns()
    }

    /// Current Goldfish RTC virtual running time elapsed since boot (unaffected by freeze pauses).
    pub fn rtc_virtual_ns(&self) -> u64 {
        self.cpu.bus.rtc.virtual_ns()
    }
}
