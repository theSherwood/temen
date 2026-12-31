//! Minimal RISC-V SBI v0.2 `ecall` shim for S-mode direct boot (`#3549`).
//!
//! When a guest kernel boots directly in Supervisor mode (`sbi_enabled == true`), an `ecall` from
//! S-mode is handled right here rather than trapping into M-mode firmware (OpenSBI):
//! - Legacy Console/Timer/Shutdown (`EID 0x00..=0x08`)
//! - Base Extension (`EID 0x10`): spec version v0.2, impl ID, `PROBE_EXTENSION`, `MVENDORID`/`MARCHID`/`MIMPID`
//! - Timer Extension (`EID 0x54494D45` `"TIME"`): `set_timer` (`CLINT.mtimecmp`, clears `STIP`)
//! - RFENCE Extension (`EID 0x52464E43` `"RFNC"`): single-hart no-op success
//! - System Reset Extension (`EID 0x53525354` `"SRST"`): clean shutdown/reboot

use crate::cpu::Cpu;
use crate::csr::{MIP, MIP_STIP};
use crate::host_io::Rv64HostIo;

// SBI v0.2 error codes.
pub const SBI_SUCCESS: u64 = 0;
pub const SBI_ERR_NOT_SUPPORTED: u64 = (-2i64) as u64;

// SBI Extension IDs.
pub const EID_LEGACY_SET_TIMER: u64 = 0x00;
pub const EID_LEGACY_CONSOLE_PUTCHAR: u64 = 0x01;
pub const EID_LEGACY_CONSOLE_GETCHAR: u64 = 0x02;
pub const EID_LEGACY_CLEAR_IPI: u64 = 0x03;
pub const EID_LEGACY_SEND_IPI: u64 = 0x04;
pub const EID_LEGACY_REMOTE_FENCE_I: u64 = 0x05;
pub const EID_LEGACY_REMOTE_SFENCE_VMA: u64 = 0x06;
pub const EID_LEGACY_REMOTE_SFENCE_VMA_ASID: u64 = 0x07;
pub const EID_LEGACY_SHUTDOWN: u64 = 0x08;

pub const EID_BASE: u64 = 0x10;
pub const EID_TIME: u64 = 0x5449_4d45; // "TIME"
pub const EID_RFNC: u64 = 0x5246_4e43; // "RFNC"
pub const EID_SRST: u64 = 0x5352_5354; // "SRST"

/// Handles an S-mode `ecall` according to RISC-V SBI v0.2.
/// Advances `cpu.pc` past the 4-byte `ecall` instruction and returns `true` if the guest
/// requested a clean shutdown/reboot.
pub fn handle_sbi_ecall(cpu: &mut Cpu, host: &mut dyn Rv64HostIo) -> bool {
    let eid = cpu.xregs.read(17); // a7
    let fid = cpu.xregs.read(16); // a6
    let a0 = cpu.xregs.read(10);
    let _a1 = cpu.xregs.read(11);

    let mut shutdown = false;

    match eid {
        EID_LEGACY_SET_TIMER => {
            cpu.bus.clint.mtimecmp = a0;
            let mip = cpu.state.read(MIP) & !MIP_STIP;
            cpu.state.write(MIP, mip);
            cpu.xregs.write(10, 0);
        }
        EID_LEGACY_CONSOLE_PUTCHAR => {
            host.console_write(&[a0 as u8]);
            cpu.xregs.write(10, 0);
        }
        EID_LEGACY_CONSOLE_GETCHAR => {
            let ch = host.console_read().map_or((-1i64) as u64, u64::from);
            cpu.xregs.write(10, ch);
        }
        EID_LEGACY_CLEAR_IPI
        | EID_LEGACY_SEND_IPI
        | EID_LEGACY_REMOTE_FENCE_I
        | EID_LEGACY_REMOTE_SFENCE_VMA
        | EID_LEGACY_REMOTE_SFENCE_VMA_ASID => {
            cpu.xregs.write(10, 0);
        }
        EID_LEGACY_SHUTDOWN => {
            cpu.bus.syscon.shutdown_code = Some(0x5555);
            cpu.xregs.write(10, 0);
            shutdown = true;
        }
        EID_BASE => {
            let (err, val) = match fid {
                0 => (SBI_SUCCESS, 0x0000_0002), // SBI v0.2
                1 => (SBI_SUCCESS, 0x5445_4d4e), // impl ID "TEMN"
                2 => (SBI_SUCCESS, 1),           // impl version
                3 => {
                    let supported = matches!(
                        a0,
                        EID_LEGACY_SET_TIMER
                            ..=EID_LEGACY_SHUTDOWN | EID_BASE | EID_TIME | EID_RFNC | EID_SRST
                    );
                    (SBI_SUCCESS, u64::from(supported))
                }
                4..=6 => (SBI_SUCCESS, 0), // mvendorid / marchid / mimpid
                _ => (SBI_ERR_NOT_SUPPORTED, 0),
            };
            cpu.xregs.write(10, err);
            cpu.xregs.write(11, val);
        }
        EID_TIME => {
            if fid == 0 {
                cpu.bus.clint.mtimecmp = a0;
                let mip = cpu.state.read(MIP) & !MIP_STIP;
                cpu.state.write(MIP, mip);
                cpu.xregs.write(10, SBI_SUCCESS);
                cpu.xregs.write(11, 0);
            } else {
                cpu.xregs.write(10, SBI_ERR_NOT_SUPPORTED);
                cpu.xregs.write(11, 0);
            }
        }
        EID_RFNC => {
            // Single hart: all remote fences succeed trivially.
            cpu.xregs.write(10, SBI_SUCCESS);
            cpu.xregs.write(11, 0);
        }
        EID_SRST => {
            cpu.bus.syscon.shutdown_code = Some(0x5555);
            cpu.xregs.write(10, SBI_SUCCESS);
            cpu.xregs.write(11, 0);
            shutdown = true;
        }
        _ => {
            cpu.xregs.write(10, SBI_ERR_NOT_SUPPORTED);
            cpu.xregs.write(11, 0);
        }
    }

    cpu.pc = cpu.pc.wrapping_add(4);
    shutdown
}
