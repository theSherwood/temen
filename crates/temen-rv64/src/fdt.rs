//! Pure-Rust Flattened Device Tree (FDT v17) binary generator for single-hart RV64GC Linux 6.x.
//!
//! Describes the exact Temen RV64GC virtual board:
//! - Single `rv64imafdc` hart with `riscv,sv39` MMU + `riscv,cpu-intc`
//! - `memory@80000000` (configurable RAM size, default 64 MiB)
//! - `clint@2000000`, `plic@c000000`
//! - `uart@10000000` (`ns16550a`, IRQ 10)
//! - `rtc@101000` (`google,goldfish-rtc`, IRQ 11)
//! - `test@100000` (`sifive,test1`, syscon poweroff/reboot)
//! - 6 `virtio_mmio` slots at `0x1000_1000..=0x1000_6000` (IRQs 1..=6):
//!   blk, gpu, input, 9p, net, rng.

use alloc::format;
use alloc::vec::Vec;

use crate::bus::{
    CLINT_BASE, CLINT_SIZE, DRAM_BASE, GOLDFISH_RTC_BASE, GOLDFISH_RTC_IRQ, GOLDFISH_RTC_SIZE,
    PLIC_BASE, PLIC_SIZE, SYSCON_BASE, SYSCON_SIZE, UART_BASE, UART_IRQ, UART_SIZE,
    VIRTIO_MMIO_BASE, VIRTIO_MMIO_COUNT, VIRTIO_MMIO_STRIDE,
};

const FDT_MAGIC: u32 = 0xd00d_feed;
const FDT_VERSION: u32 = 17;
const FDT_LAST_COMP_VERSION: u32 = 16;
const FDT_BEGIN_NODE: u32 = 1;
const FDT_END_NODE: u32 = 2;
const FDT_PROP: u32 = 3;
const FDT_END: u32 = 9;

struct FdtBuilder {
    struct_buf: Vec<u8>,
    strings_buf: Vec<u8>,
}

impl FdtBuilder {
    fn new() -> Self {
        Self {
            struct_buf: Vec::with_capacity(4096),
            strings_buf: Vec::with_capacity(512),
        }
    }

    fn push_u32(&mut self, v: u32) {
        self.struct_buf.extend_from_slice(&v.to_be_bytes());
    }

    fn pad4(&mut self) {
        while (self.struct_buf.len() & 3) != 0 {
            self.struct_buf.push(0);
        }
    }

    fn intern_string(&mut self, name: &str) -> u32 {
        let needle = [name.as_bytes(), &[0]].concat();
        if let Some(pos) = self
            .strings_buf
            .windows(needle.len())
            .position(|w| w == needle.as_slice())
        {
            if pos == 0 || self.strings_buf[pos - 1] == 0 {
                return pos as u32;
            }
        }
        let off = self.strings_buf.len() as u32;
        self.strings_buf.extend_from_slice(&needle);
        off
    }

    fn begin_node(&mut self, name: &str) {
        self.push_u32(FDT_BEGIN_NODE);
        self.struct_buf.extend_from_slice(name.as_bytes());
        self.struct_buf.push(0);
        self.pad4();
    }

    fn end_node(&mut self) {
        self.push_u32(FDT_END_NODE);
    }

    fn prop_bytes(&mut self, name: &str, val: &[u8]) {
        let name_off = self.intern_string(name);
        self.push_u32(FDT_PROP);
        self.push_u32(val.len() as u32);
        self.push_u32(name_off);
        self.struct_buf.extend_from_slice(val);
        self.pad4();
    }

    fn prop_empty(&mut self, name: &str) {
        self.prop_bytes(name, &[]);
    }

    fn prop_u32(&mut self, name: &str, v: u32) {
        self.prop_bytes(name, &v.to_be_bytes());
    }

    fn prop_u32_list(&mut self, name: &str, vals: &[u32]) {
        let mut bytes = Vec::with_capacity(vals.len() * 4);
        for v in vals {
            bytes.extend_from_slice(&v.to_be_bytes());
        }
        self.prop_bytes(name, &bytes);
    }

    fn prop_reg2(&mut self, addr: u64, size: u64) {
        let mut bytes = Vec::with_capacity(16);
        bytes.extend_from_slice(&addr.to_be_bytes());
        bytes.extend_from_slice(&size.to_be_bytes());
        self.prop_bytes("reg", &bytes);
    }

    fn prop_str(&mut self, name: &str, s: &str) {
        let mut b = Vec::with_capacity(s.len() + 1);
        b.extend_from_slice(s.as_bytes());
        b.push(0);
        self.prop_bytes(name, &b);
    }

    fn prop_str_list(&mut self, name: &str, items: &[&str]) {
        let mut b = Vec::new();
        for s in items {
            b.extend_from_slice(s.as_bytes());
            b.push(0);
        }
        self.prop_bytes(name, &b);
    }

    fn finish(mut self) -> Vec<u8> {
        self.push_u32(FDT_END);
        // Header (40 bytes) + 16-byte empty mem_rsvmap terminator.
        let header_size = 40u32;
        let off_mem_rsvmap = header_size;
        let off_dt_struct = off_mem_rsvmap + 16;
        let size_dt_struct = self.struct_buf.len() as u32;
        let off_dt_strings = off_dt_struct + size_dt_struct;
        let size_dt_strings = self.strings_buf.len() as u32;
        let totalsize = off_dt_strings + size_dt_strings;

        let mut out = Vec::with_capacity(totalsize as usize);
        for w in [
            FDT_MAGIC,
            totalsize,
            off_dt_struct,
            off_dt_strings,
            off_mem_rsvmap,
            FDT_VERSION,
            FDT_LAST_COMP_VERSION,
            0, // boot_cpuid_phys
            size_dt_strings,
            size_dt_struct,
        ] {
            out.extend_from_slice(&w.to_be_bytes());
        }
        out.extend_from_slice(&[0u8; 16]); // mem_rsvmap terminator
        out.extend_from_slice(&self.struct_buf);
        out.extend_from_slice(&self.strings_buf);
        out
    }
}

/// Builds a complete Flattened Device Tree blob for the RV64GC Linux board.
pub fn build_dtb(ram_bytes: u64, bootargs: &str) -> Vec<u8> {
    const PHANDLE_CPU_INTC: u32 = 1;
    const PHANDLE_PLIC: u32 = 2;

    let mut b = FdtBuilder::new();
    b.begin_node("");
    b.prop_u32("#address-cells", 2);
    b.prop_u32("#size-cells", 2);
    b.prop_str("compatible", "riscv-virtio");
    b.prop_str("model", "temen,rv64gc-virt");

    // chosen
    b.begin_node("chosen");
    b.prop_str("bootargs", bootargs);
    b.prop_str("stdout-path", "/soc/uart@10000000");
    b.end_node();

    // memory
    b.begin_node(&format!("memory@{DRAM_BASE:x}"));
    b.prop_str("device_type", "memory");
    b.prop_reg2(DRAM_BASE, ram_bytes);
    b.end_node();

    // cpus
    b.begin_node("cpus");
    b.prop_u32("#address-cells", 1);
    b.prop_u32("#size-cells", 0);
    b.prop_u32("timebase-frequency", 10_000_000);
    b.begin_node("cpu@0");
    b.prop_str("device_type", "cpu");
    b.prop_u32("reg", 0);
    b.prop_str("status", "okay");
    b.prop_str("compatible", "riscv");
    b.prop_str("riscv,isa", "rv64imafdc");
    b.prop_str("mmu-type", "riscv,sv39");
    b.begin_node("interrupt-controller");
    b.prop_u32("#interrupt-cells", 1);
    b.prop_empty("interrupt-controller");
    b.prop_str("compatible", "riscv,cpu-intc");
    b.prop_u32("phandle", PHANDLE_CPU_INTC);
    b.end_node();
    b.end_node();
    b.end_node();

    // soc
    b.begin_node("soc");
    b.prop_u32("#address-cells", 2);
    b.prop_u32("#size-cells", 2);
    b.prop_str("compatible", "simple-bus");
    b.prop_empty("ranges");

    // SiFive Test syscon (poweroff/reboot)
    b.begin_node(&format!("test@{SYSCON_BASE:x}"));
    b.prop_str_list("compatible", &["sifive,test1", "sifive,test0", "syscon"]);
    b.prop_reg2(SYSCON_BASE, SYSCON_SIZE);
    b.end_node();

    // Goldfish RTC
    b.begin_node(&format!("rtc@{GOLDFISH_RTC_BASE:x}"));
    b.prop_str("compatible", "google,goldfish-rtc");
    b.prop_reg2(GOLDFISH_RTC_BASE, GOLDFISH_RTC_SIZE);
    b.prop_u32("interrupt-parent", PHANDLE_PLIC);
    b.prop_u32("interrupts", GOLDFISH_RTC_IRQ);
    b.end_node();

    // CLINT
    b.begin_node(&format!("clint@{CLINT_BASE:x}"));
    b.prop_str("compatible", "riscv,clint0");
    b.prop_reg2(CLINT_BASE, CLINT_SIZE);
    b.prop_u32_list(
        "interrupts-extended",
        &[PHANDLE_CPU_INTC, 3, PHANDLE_CPU_INTC, 7],
    );
    b.end_node();

    // PLIC
    b.begin_node(&format!("plic@{PLIC_BASE:x}"));
    b.prop_u32("#interrupt-cells", 1);
    b.prop_empty("interrupt-controller");
    b.prop_str("compatible", "riscv,plic0");
    b.prop_reg2(PLIC_BASE, PLIC_SIZE);
    b.prop_u32("riscv,ndev", 31);
    b.prop_u32_list(
        "interrupts-extended",
        &[PHANDLE_CPU_INTC, 11, PHANDLE_CPU_INTC, 9],
    );
    b.prop_u32("phandle", PHANDLE_PLIC);
    b.end_node();

    // NS16550A UART
    b.begin_node(&format!("uart@{UART_BASE:x}"));
    b.prop_str("compatible", "ns16550a");
    b.prop_reg2(UART_BASE, UART_SIZE);
    b.prop_u32("clock-frequency", 3_686_400);
    b.prop_u32("interrupt-parent", PHANDLE_PLIC);
    b.prop_u32("interrupts", UART_IRQ);
    b.end_node();

    // 6 VirtIO-MMIO slots (IRQs 1..=6): blk, gpu, input, 9p, net, rng.
    for slot in 0..VIRTIO_MMIO_COUNT {
        let addr = VIRTIO_MMIO_BASE + (slot as u64) * VIRTIO_MMIO_STRIDE;
        let irq = (slot as u32) + 1;
        b.begin_node(&format!("virtio_mmio@{addr:x}"));
        b.prop_str("compatible", "virtio,mmio");
        b.prop_reg2(addr, VIRTIO_MMIO_STRIDE);
        b.prop_u32("interrupt-parent", PHANDLE_PLIC);
        b.prop_u32("interrupts", irq);
        b.end_node();
    }

    b.end_node(); // soc
    b.end_node(); // root
    b.finish()
}
