//! Physical address space and MMIO bus routing for the Temen RV64GC machine.

use alloc::sync::Arc;
use alloc::vec::Vec;

use crate::devices::{Clint, GoldfishRtc, Plic, Syscon, Uart};
pub use crate::dram::{Dram, DEFAULT_DRAM_SIZE, DRAM_BASE};
use crate::exception::Exception;
use crate::host_io::Rv64HostIo;
use crate::virtio::blk::VirtioBlk;
use crate::virtio::gpu::VirtioGpu;
use crate::virtio::input::VirtioInput;
use crate::virtio::net::VirtioNet;
use crate::virtio::p9::Virtio9p;
use crate::virtio::rng::VirtioRng;
use crate::virtio::VirtioMmio;

// Physical memory map (QEMU `virt`-compatible addresses):
pub const SYSCON_BASE: u64 = 0x0010_0000;
pub const SYSCON_SIZE: u64 = 0x1000;
pub const GOLDFISH_RTC_BASE: u64 = 0x0010_1000;
pub const GOLDFISH_RTC_SIZE: u64 = 0x1000;
pub const CLINT_BASE: u64 = 0x0200_0000;
pub const CLINT_SIZE: u64 = 0x0001_0000;
pub const PLIC_BASE: u64 = 0x0c00_0000;
pub const PLIC_SIZE: u64 = 0x0021_0000;
pub const UART_BASE: u64 = 0x1000_0000;
pub const UART_SIZE: u64 = 0x0100;

/// Base physical address of the 6 VirtIO-MMIO v2 device slots (`0x1000_1000..0x1000_7000`).
pub const VIRTIO_MMIO_BASE: u64 = 0x1000_1000;
pub const VIRTIO_MMIO_STRIDE: u64 = 0x1000;
pub const VIRTIO_MMIO_COUNT: usize = 6;

// Fixed VirtIO-MMIO slot addresses and PLIC IRQs:
pub const VIRTIO_BLK_BASE: u64 = VIRTIO_MMIO_BASE; // slot 0, IRQ 1
pub const VIRTIO_GPU_BASE: u64 = VIRTIO_MMIO_BASE + VIRTIO_MMIO_STRIDE; // slot 1, IRQ 2
pub const VIRTIO_INPUT_BASE: u64 = VIRTIO_MMIO_BASE + VIRTIO_MMIO_STRIDE * 2; // slot 2, IRQ 3
pub const VIRTIO_9P_BASE: u64 = VIRTIO_MMIO_BASE + VIRTIO_MMIO_STRIDE * 3; // slot 3, IRQ 4
pub const VIRTIO_NET_BASE: u64 = VIRTIO_MMIO_BASE + VIRTIO_MMIO_STRIDE * 4; // slot 4, IRQ 5
pub const VIRTIO_RNG_BASE: u64 = VIRTIO_MMIO_BASE + VIRTIO_MMIO_STRIDE * 5; // slot 5, IRQ 6

pub const VIRTIO_BLK_IRQ: u32 = 1;
pub const VIRTIO_GPU_IRQ: u32 = 2;
pub const VIRTIO_INPUT_IRQ: u32 = 3;
pub const VIRTIO_9P_IRQ: u32 = 4;
pub const VIRTIO_NET_IRQ: u32 = 5;
pub const VIRTIO_RNG_IRQ: u32 = 6;
pub const UART_IRQ: u32 = 10;
pub const GOLDFISH_RTC_IRQ: u32 = 11;

/// Physical memory bus holding DRAM + platform devices + all 6 VirtIO-MMIO slots.
pub struct Bus {
    pub dram: Dram,
    pub syscon: Syscon,
    pub rtc: GoldfishRtc,
    pub clint: Clint,
    pub plic: Plic,
    pub uart: Uart,
    pub blk: VirtioMmio<VirtioBlk>,
    pub gpu: VirtioMmio<VirtioGpu>,
    pub input: VirtioMmio<VirtioInput>,
    pub p9: VirtioMmio<Virtio9p>,
    pub net: VirtioMmio<VirtioNet>,
    pub rng: VirtioMmio<VirtioRng>,
}

impl Bus {
    pub fn new(
        dram_size: usize,
        boot_wall_ns: u64,
        display_w: u32,
        display_h: u32,
        mount_tag: &str,
        rootfs: Arc<[u8]>,
    ) -> Self {
        Self {
            dram: Dram::new(dram_size),
            syscon: Syscon::default(),
            rtc: GoldfishRtc::new(boot_wall_ns),
            clint: Clint::new(),
            plic: Plic::new(),
            uart: Uart::new(),
            blk: VirtioMmio::new(VirtioBlk::new(rootfs)),
            gpu: VirtioMmio::new(VirtioGpu::new(display_w, display_h)),
            input: VirtioMmio::new(VirtioInput::new()),
            p9: VirtioMmio::new(Virtio9p::new(mount_tag)),
            net: VirtioMmio::new(VirtioNet::default()),
            rng: VirtioMmio::new(VirtioRng),
        }
    }

    /// Polls async host devices (`uart`, `virtio-input`, `virtio-net`) and refreshes PLIC IRQs.
    pub fn poll_devices(&mut self, host: &mut dyn Rv64HostIo) {
        self.uart.poll_host(host);
        self.input.poll_async(&mut self.dram, host);
        self.net.poll_async(&mut self.dram, host);
        self.refresh_plic();
    }

    /// Recomputes live PLIC pending bits from every device's IRQ status.
    pub fn refresh_plic(&mut self) {
        let mut mask = 0u32;
        if self.blk.is_irq_pending() {
            mask |= 1 << VIRTIO_BLK_IRQ;
        }
        if self.gpu.is_irq_pending() {
            mask |= 1 << VIRTIO_GPU_IRQ;
        }
        if self.input.is_irq_pending() {
            mask |= 1 << VIRTIO_INPUT_IRQ;
        }
        if self.p9.is_irq_pending() {
            mask |= 1 << VIRTIO_9P_IRQ;
        }
        if self.net.is_irq_pending() {
            mask |= 1 << VIRTIO_NET_IRQ;
        }
        if self.rng.is_irq_pending() {
            mask |= 1 << VIRTIO_RNG_IRQ;
        }
        if self.uart.is_irq_pending() {
            mask |= 1 << UART_IRQ;
        }
        if self.rtc.is_irq_pending() {
            mask |= 1 << GOLDFISH_RTC_IRQ;
        }
        self.plic.update_pending(mask);
    }

    /// Convenience helper for loading a flat binary into DRAM at `DRAM_BASE + offset`.
    pub fn load_dram(&mut self, offset: usize, data: &[u8]) -> Result<(), Exception> {
        self.dram.load_at(offset, data)
    }

    /// Convenience helper for replacing the read-only SquashFS rootfs image.
    pub fn set_rootfs(&mut self, image: Arc<[u8]>) {
        self.blk.dev.set_image(image);
    }

    /// Reads `size` bits (`8`/`16`/`32`/`64`) from physical address `addr`.
    #[inline]
    pub fn read(
        &mut self,
        addr: u64,
        size: u8,
        host: &mut dyn Rv64HostIo,
    ) -> Result<u64, Exception> {
        if addr >= DRAM_BASE && addr < DRAM_BASE.saturating_add(self.dram.size()) {
            return self.dram.read(addr, size);
        }
        if (SYSCON_BASE..SYSCON_BASE + SYSCON_SIZE).contains(&addr) {
            return Ok(self.syscon.read(addr - SYSCON_BASE));
        }
        if (GOLDFISH_RTC_BASE..GOLDFISH_RTC_BASE + GOLDFISH_RTC_SIZE).contains(&addr) {
            return Ok(self.rtc.read(addr - GOLDFISH_RTC_BASE));
        }
        if (CLINT_BASE..CLINT_BASE + CLINT_SIZE).contains(&addr) {
            return self.clint.read(addr - CLINT_BASE, size);
        }
        if (PLIC_BASE..PLIC_BASE + PLIC_SIZE).contains(&addr) {
            return Ok(self.plic.read(addr - PLIC_BASE));
        }
        if (UART_BASE..UART_BASE + UART_SIZE).contains(&addr) {
            return Ok(self.uart.read(addr - UART_BASE, host));
        }
        if (VIRTIO_MMIO_BASE..VIRTIO_MMIO_BASE + (VIRTIO_MMIO_COUNT as u64) * VIRTIO_MMIO_STRIDE)
            .contains(&addr)
        {
            let slot = ((addr - VIRTIO_MMIO_BASE) / VIRTIO_MMIO_STRIDE) as usize;
            let off = (addr - VIRTIO_MMIO_BASE) % VIRTIO_MMIO_STRIDE;
            let val = match slot {
                0 => self.blk.read(off, size),
                1 => self.gpu.read(off, size),
                2 => self.input.read(off, size),
                3 => self.p9.read(off, size),
                4 => self.net.read(off, size),
                5 => self.rng.read(off, size),
                _ => 0,
            };
            return Ok(val);
        }
        Err(Exception::LoadAccessFault)
    }

    /// Writes `size` bits (`8`/`16`/`32`/`64`) to physical address `addr`.
    #[inline]
    pub fn write(
        &mut self,
        addr: u64,
        value: u64,
        size: u8,
        host: &mut dyn Rv64HostIo,
    ) -> Result<(), Exception> {
        if addr >= DRAM_BASE && addr < DRAM_BASE.saturating_add(self.dram.size()) {
            return self.dram.write(addr, value, size);
        }
        if (SYSCON_BASE..SYSCON_BASE + SYSCON_SIZE).contains(&addr) {
            self.syscon.write(addr - SYSCON_BASE, value);
            return Ok(());
        }
        if (GOLDFISH_RTC_BASE..GOLDFISH_RTC_BASE + GOLDFISH_RTC_SIZE).contains(&addr) {
            self.rtc.write(addr - GOLDFISH_RTC_BASE, value);
            return Ok(());
        }
        if (CLINT_BASE..CLINT_BASE + CLINT_SIZE).contains(&addr) {
            return self.clint.write(addr - CLINT_BASE, value, size);
        }
        if (PLIC_BASE..PLIC_BASE + PLIC_SIZE).contains(&addr) {
            self.plic.write(addr - PLIC_BASE, value);
            return Ok(());
        }
        if (UART_BASE..UART_BASE + UART_SIZE).contains(&addr) {
            self.uart.write(addr - UART_BASE, value, host);
            self.refresh_plic();
            return Ok(());
        }
        if (VIRTIO_MMIO_BASE..VIRTIO_MMIO_BASE + (VIRTIO_MMIO_COUNT as u64) * VIRTIO_MMIO_STRIDE)
            .contains(&addr)
        {
            let slot = ((addr - VIRTIO_MMIO_BASE) / VIRTIO_MMIO_STRIDE) as usize;
            let off = (addr - VIRTIO_MMIO_BASE) % VIRTIO_MMIO_STRIDE;
            match slot {
                0 => self.blk.write(off, value, size, &mut self.dram, host),
                1 => self.gpu.write(off, value, size, &mut self.dram, host),
                2 => self.input.write(off, value, size, &mut self.dram, host),
                3 => self.p9.write(off, value, size, &mut self.dram, host),
                4 => self.net.write(off, value, size, &mut self.dram, host),
                5 => self.rng.write(off, value, size, &mut self.dram, host),
                _ => {}
            }
            self.refresh_plic();
            return Ok(());
        }
        Err(Exception::StoreAMOAccessFault)
    }

    /// Reads physical DRAM bytes for DTB/kernel inspection (not MMIO).
    pub fn dram_bytes(&self) -> &[u8] {
        self.dram.as_slice()
    }

    /// Replaces the entire DRAM buffer (used for tests).
    pub fn load_program(&mut self, data: Vec<u8>) -> Result<(), Exception> {
        self.dram.load_at(0, &data)
    }
}
