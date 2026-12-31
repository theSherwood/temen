//! Platform MMIO devices: CLINT, PLIC, NS16550A UART, Goldfish RTC, and SiFive Test syscon.

use alloc::collections::VecDeque;

use crate::csr::{State, MIP, MIP_MSIP, MIP_MTIP};
use crate::exception::Exception;
use crate::host_io::Rv64HostIo;

/// SiFive Test syscon (`0x0010_0000`) for clean Linux poweroff (`0x5555`) / reboot (`0x7777`).
#[derive(Default)]
pub struct Syscon {
    pub shutdown_code: Option<u32>,
}

impl Syscon {
    pub fn read(&self, _off: u64) -> u64 {
        0
    }

    pub fn write(&mut self, off: u64, val: u64) {
        if off == 0 {
            let low = (val & 0xffff) as u32;
            if low == 0x5555 || low == 0x7777 || low == 0x3333 {
                self.shutdown_code = Some(val as u32);
            }
        }
    }
}

/// Google Goldfish RTC (`0x0010_1000`, `google,goldfish-rtc`).
///
/// Seeded ONCE on boot from [`Rv64HostIo::wall_clock_ns`] (so TLS certificate validation sees a
/// realistic wall clock), then advanced strictly by **virtual running time** (`virtual_ns`) so
/// freeze pauses of arbitrarily long wall duration NEVER cause Linux watchdog soft-lockups.
pub struct GoldfishRtc {
    boot_wall_ns: u64,
    virtual_ns: u64,
    latched_high: u32,
    alarm_ns: u64,
    alarm_armed: bool,
    irq_enabled: bool,
    irq_pending: bool,
}

impl GoldfishRtc {
    pub fn new(boot_wall_ns: u64) -> Self {
        Self {
            boot_wall_ns,
            virtual_ns: 0,
            latched_high: 0,
            alarm_ns: 0,
            alarm_armed: false,
            irq_enabled: false,
            irq_pending: false,
        }
    }

    /// Re-seeds the boot epoch (only before boot; never mutated across freeze/thaw).
    pub fn set_boot_wall_ns(&mut self, ns: u64) {
        self.boot_wall_ns = ns;
    }

    /// Current virtual wall-clock time in nanoseconds (`boot_wall_ns + virtual_ns`).
    #[inline]
    pub fn now_ns(&self) -> u64 {
        self.boot_wall_ns.saturating_add(self.virtual_ns)
    }

    /// Virtual running time elapsed since boot (unaffected by host freeze pauses).
    #[inline]
    pub fn virtual_ns(&self) -> u64 {
        self.virtual_ns
    }

    /// Advances the virtual clock by `delta_ns` of guest execution time.
    #[inline]
    pub fn advance_virtual_ns(&mut self, delta_ns: u64) {
        self.virtual_ns = self.virtual_ns.saturating_add(delta_ns);
        if self.alarm_armed && self.now_ns() >= self.alarm_ns {
            self.alarm_armed = false;
            if self.irq_enabled {
                self.irq_pending = true;
            }
        }
    }

    pub fn is_irq_pending(&self) -> bool {
        self.irq_pending
    }

    /// Reads Goldfish RTC MMIO registers (`TIME_LOW = 0x00`, `TIME_HIGH = 0x04`, `ALARM_*`, etc.).
    pub fn read(&mut self, off: u64) -> u64 {
        match off {
            0x00 => {
                // Reading TIME_LOW atomically latches TIME_HIGH per goldfish_rtc spec.
                let now = self.now_ns();
                self.latched_high = (now >> 32) as u32;
                u64::from(now as u32)
            }
            0x04 => u64::from(self.latched_high),
            0x08 => u64::from(self.alarm_ns as u32),
            0x0c => u64::from((self.alarm_ns >> 32) as u32),
            0x10 => u64::from(u32::from(self.irq_enabled)),
            0x14 => u64::from(u32::from(self.alarm_armed)),
            0x18 => u64::from(u32::from(self.irq_pending)),
            _ => 0,
        }
    }

    /// Writes Goldfish RTC MMIO registers.
    pub fn write(&mut self, off: u64, val: u64) {
        let v = val as u32;
        match off {
            0x08 => {
                self.alarm_ns = (self.alarm_ns & 0xffff_ffff_0000_0000) | u64::from(v);
                self.alarm_armed = true;
            }
            0x0c => {
                self.alarm_ns = (self.alarm_ns & 0x0000_0000_ffff_ffff) | (u64::from(v) << 32);
            }
            0x10 => {
                self.irq_enabled = (v & 1) != 0;
            }
            0x14 => {
                self.alarm_armed = false;
            }
            0x18 => {
                self.irq_pending = false;
            }
            _ => {}
        }
    }
}

/// Core-Local Interruptor (`0x0200_0000`): `msip`, `mtimecmp`, `mtime`.
pub struct Clint {
    msip: u32,
    pub mtime: u64,
    pub mtimecmp: u64,
}

impl Default for Clint {
    fn default() -> Self {
        Self::new()
    }
}

impl Clint {
    pub fn new() -> Self {
        Self {
            msip: 0,
            mtime: 0,
            mtimecmp: u64::MAX,
        }
    }

    /// Advances `mtime` by `ticks` and updates `MIP_MTIP` / `MIP_MSIP` in CSR state.
    pub fn advance(&mut self, ticks: u64, state: &mut State) {
        self.mtime = self.mtime.wrapping_add(ticks);
        if (self.msip & 1) != 0 {
            state.write(MIP, state.read(MIP) | MIP_MSIP);
        } else {
            state.write(MIP, state.read(MIP) & !MIP_MSIP);
        }
        if self.mtime >= self.mtimecmp {
            state.write(MIP, state.read(MIP) | MIP_MTIP);
        } else {
            state.write(MIP, state.read(MIP) & !MIP_MTIP);
        }
    }

    pub fn read(&self, off: u64, size: u8) -> Result<u64, Exception> {
        match (off, size) {
            (0x0000, 32) => Ok(u64::from(self.msip)),
            (0x4000, 64) => Ok(self.mtimecmp),
            (0x4000, 32) => Ok(u64::from(self.mtimecmp as u32)),
            (0x4004, 32) => Ok(u64::from((self.mtimecmp >> 32) as u32)),
            (0xbff8, 64) => Ok(self.mtime),
            (0xbff8, 32) => Ok(u64::from(self.mtime as u32)),
            (0xbffc, 32) => Ok(u64::from((self.mtime >> 32) as u32)),
            _ => Ok(0),
        }
    }

    pub fn write(&mut self, off: u64, val: u64, size: u8) -> Result<(), Exception> {
        match (off, size) {
            (0x0000, 32) => self.msip = (val as u32) & 1,
            (0x4000, 64) => self.mtimecmp = val,
            (0x4000, 32) => {
                self.mtimecmp = (self.mtimecmp & 0xffff_ffff_0000_0000) | (val & 0xffff_ffff);
            }
            (0x4004, 32) => {
                self.mtimecmp = (self.mtimecmp & 0x0000_0000_ffff_ffff) | (val << 32);
            }
            (0xbff8, 64) => self.mtime = val,
            _ => {}
        }
        Ok(())
    }
}

/// Platform-Level Interrupt Controller (`0x0C00_0000`, 32 sources, M-mode ctx 0 + S-mode ctx 1).
pub struct Plic {
    priority: [u32; 32],
    pending: u32,
    enable_m: u32,
    enable_s: u32,
    threshold_m: u32,
    threshold_s: u32,
    claimed_m: u32,
    claimed_s: u32,
}

impl Default for Plic {
    fn default() -> Self {
        Self::new()
    }
}

impl Plic {
    pub fn new() -> Self {
        Self {
            priority: [0; 32],
            pending: 0,
            enable_m: 0,
            enable_s: 0,
            threshold_m: 0,
            threshold_s: 0,
            claimed_m: 0,
            claimed_s: 0,
        }
    }

    /// Updates the pending bitmask from live device IRQ lines (bits 1..=31).
    pub fn update_pending(&mut self, irq_mask: u32) {
        self.pending = irq_mask & !1;
    }

    /// Highest-priority enabled pending IRQ for S-mode (context 1), or `0` if none.
    pub fn highest_s_irq(&self) -> u32 {
        self.pick_irq(self.enable_s, self.threshold_s, self.claimed_s)
    }

    /// Highest-priority enabled pending IRQ for M-mode (context 0), or `0` if none.
    pub fn highest_m_irq(&self) -> u32 {
        self.pick_irq(self.enable_m, self.threshold_m, self.claimed_m)
    }

    fn pick_irq(&self, enable: u32, threshold: u32, claimed: u32) -> u32 {
        let active = self.pending & enable & !claimed;
        let mut best_irq = 0u32;
        let mut best_prio = threshold;
        for irq in 1..32u32 {
            if ((active >> irq) & 1) != 0 {
                let p = self.priority[irq as usize];
                if p > best_prio {
                    best_prio = p;
                    best_irq = irq;
                }
            }
        }
        best_irq
    }

    pub fn read(&mut self, off: u64) -> u64 {
        match off {
            0x0000..=0x007c => {
                let idx = (off / 4) as usize;
                u64::from(*self.priority.get(idx).unwrap_or(&0))
            }
            0x1000 => u64::from(self.pending),
            0x2000 => u64::from(self.enable_m),
            0x2080 => u64::from(self.enable_s),
            0x20_0000 => u64::from(self.threshold_m),
            0x20_0004 => {
                let irq = self.highest_m_irq();
                if irq != 0 {
                    self.claimed_m |= 1 << irq;
                }
                u64::from(irq)
            }
            0x20_1000 => u64::from(self.threshold_s),
            0x20_1004 => {
                let irq = self.highest_s_irq();
                if irq != 0 {
                    self.claimed_s |= 1 << irq;
                }
                u64::from(irq)
            }
            _ => 0,
        }
    }

    pub fn write(&mut self, off: u64, val: u64) {
        let v = val as u32;
        match off {
            0x0004..=0x007c => {
                let idx = (off / 4) as usize;
                if let Some(slot) = self.priority.get_mut(idx) {
                    *slot = v & 0x7;
                }
            }
            0x2000 => self.enable_m = v,
            0x2080 => self.enable_s = v,
            0x20_0000 => self.threshold_m = v & 0x7,
            0x20_0004 if v > 0 && v < 32 => {
                self.claimed_m &= !(1 << v);
            }
            0x20_1000 => self.threshold_s = v & 0x7,
            0x20_1004 if v > 0 && v < 32 => {
                self.claimed_s &= !(1 << v);
            }
            _ => {}
        }
    }
}

/// NS16550A UART (`0x1000_0000`) bridged directly to `Rv64HostIo::console_write/read`.
pub struct Uart {
    ier: u8,
    lcr: u8,
    mcr: u8,
    scr: u8,
    rx_fifo: VecDeque<u8>,
    tx_irq_pending: bool,
}

impl Default for Uart {
    fn default() -> Self {
        Self::new()
    }
}

impl Uart {
    pub fn new() -> Self {
        Self {
            ier: 0,
            lcr: 0,
            mcr: 0,
            scr: 0,
            rx_fifo: VecDeque::new(),
            tx_irq_pending: false,
        }
    }

    pub fn poll_host(&mut self, host: &mut dyn Rv64HostIo) {
        while self.rx_fifo.len() < 64 {
            let Some(b) = host.console_read() else {
                break;
            };
            self.rx_fifo.push_back(b);
        }
    }

    pub fn is_irq_pending(&self) -> bool {
        let rx_ready = !self.rx_fifo.is_empty() && (self.ier & 0x01) != 0;
        let tx_ready = self.tx_irq_pending && (self.ier & 0x02) != 0;
        rx_ready || tx_ready
    }

    pub fn read(&mut self, off: u64, host: &mut dyn Rv64HostIo) -> u64 {
        self.poll_host(host);
        let dlab = (self.lcr & 0x80) != 0;
        let val: u8 = match off & 7 {
            0 => {
                if dlab {
                    0
                } else {
                    self.rx_fifo.pop_front().unwrap_or(0)
                }
            }
            1 => {
                if dlab {
                    0
                } else {
                    self.ier
                }
            }
            2 => {
                if !self.rx_fifo.is_empty() && (self.ier & 0x01) != 0 {
                    0x04 // RX data available
                } else if self.tx_irq_pending && (self.ier & 0x02) != 0 {
                    self.tx_irq_pending = false;
                    0x02 // THR empty
                } else {
                    0x01 // no interrupt pending
                }
            }
            3 => self.lcr,
            4 => self.mcr,
            5 => {
                // LSR: bit 5 (THRE) + bit 6 (TEMT) always set; bit 0 (DR) if rx_fifo non-empty.
                0x60 | u8::from(!self.rx_fifo.is_empty())
            }
            6 => 0xb0, // MSR: DCD | DSR | CTS
            7 => self.scr,
            _ => 0,
        };
        u64::from(val)
    }

    pub fn write(&mut self, off: u64, val: u64, host: &mut dyn Rv64HostIo) {
        let b = val as u8;
        let dlab = (self.lcr & 0x80) != 0;
        match off & 7 {
            0 => {
                if !dlab {
                    host.console_write(&[b]);
                    self.tx_irq_pending = true;
                }
            }
            1 => {
                if !dlab {
                    self.ier = b;
                    if (b & 0x02) != 0 {
                        self.tx_irq_pending = true;
                    }
                }
            }
            3 => self.lcr = b,
            4 => self.mcr = b,
            7 => self.scr = b,
            _ => {}
        }
    }
}
