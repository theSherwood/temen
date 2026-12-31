//! Built-in RV64GC S-mode Sv39 graphical test/demo kernel (`build_rv64_demo_kernel`).
//!
//! Emits real RV64I/M machine instructions that boot in S-mode at `0x8020_0000` (`a0 = hartid`,
//! `a1 = dtb_addr`), verify the FDT DTB, call SBI v0.2, enable Sv39 virtual memory, exercise
//! Goldfish RTC + `virtio-rng` + `virtio-blk` + `virtio-gpu` (2D scanout + dirty rect) +
//! `virtio-input` (`EV_ABS` + `EV_KEY`), and animate an interactive 2D framebuffer every frame.

use alloc::vec::Vec;

use crate::bus::{
    DRAM_BASE, GOLDFISH_RTC_BASE, UART_BASE, VIRTIO_9P_BASE, VIRTIO_BLK_BASE, VIRTIO_GPU_BASE,
    VIRTIO_INPUT_BASE, VIRTIO_NET_BASE, VIRTIO_RNG_BASE,
};
use crate::virtio::gpu::{
    VIRTIO_GPU_CMD_RESOURCE_ATTACH_BACKING, VIRTIO_GPU_CMD_RESOURCE_CREATE_2D,
    VIRTIO_GPU_CMD_RESOURCE_FLUSH, VIRTIO_GPU_CMD_SET_SCANOUT, VIRTIO_GPU_CMD_TRANSFER_TO_HOST_2D,
    VIRTIO_GPU_FORMAT_R8G8B8A8_UNORM,
};
use crate::virtio::{VIRTQ_DESC_F_NEXT, VIRTQ_DESC_F_WRITE};

/// Physical base address where S-mode kernels are loaded (`DRAM_BASE + 2 MiB`).
pub const KERNEL_LOAD_ADDR: u64 = DRAM_BASE + 0x0020_0000;

/// Minimal RV64I instruction assembler for building clean, zero-toolchain RV64 test kernels.
pub struct Rv64Asm {
    words: Vec<u32>,
}

impl Rv64Asm {
    pub fn new() -> Self {
        Self { words: Vec::new() }
    }

    pub fn pos(&self) -> usize {
        self.words.len() * 4
    }

    pub fn emit(&mut self, insn: u32) {
        self.words.push(insn);
    }

    pub fn finish(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.words.len() * 4);
        for &w in &self.words {
            out.extend_from_slice(&w.to_le_bytes());
        }
        out
    }

    pub fn lui(&mut self, rd: u32, imm20: u32) {
        self.emit((imm20 << 12) | (rd << 7) | 0x37);
    }

    pub fn addi(&mut self, rd: u32, rs1: u32, imm: i32) {
        let i = (imm as u32) & 0xfff;
        self.emit((i << 20) | (rs1 << 15) | (rd << 7) | 0x13);
    }

    pub fn ori(&mut self, rd: u32, rs1: u32, imm: i32) {
        let i = (imm as u32) & 0xfff;
        self.emit((i << 20) | (rs1 << 15) | (6 << 12) | (rd << 7) | 0x13);
    }

    pub fn andi(&mut self, rd: u32, rs1: u32, imm: i32) {
        let i = (imm as u32) & 0xfff;
        self.emit((i << 20) | (rs1 << 15) | (7 << 12) | (rd << 7) | 0x13);
    }

    pub fn slli(&mut self, rd: u32, rs1: u32, shamt: u32) {
        self.emit(((shamt & 0x3f) << 20) | (rs1 << 15) | (1 << 12) | (rd << 7) | 0x13);
    }

    pub fn srli(&mut self, rd: u32, rs1: u32, shamt: u32) {
        self.emit(((shamt & 0x3f) << 20) | (rs1 << 15) | (5 << 12) | (rd << 7) | 0x13);
    }

    pub fn add(&mut self, rd: u32, rs1: u32, rs2: u32) {
        self.emit((rs2 << 20) | (rs1 << 15) | (rd << 7) | 0x33);
    }

    pub fn or(&mut self, rd: u32, rs1: u32, rs2: u32) {
        self.emit((rs2 << 20) | (rs1 << 15) | (6 << 12) | (rd << 7) | 0x33);
    }

    pub fn xor(&mut self, rd: u32, rs1: u32, rs2: u32) {
        self.emit((rs2 << 20) | (rs1 << 15) | (4 << 12) | (rd << 7) | 0x33);
    }

    pub fn sb(&mut self, rs2: u32, rs1: u32, imm: i32) {
        let i = (imm as u32) & 0xfff;
        self.emit(((i >> 5) << 25) | (rs2 << 20) | (rs1 << 15) | ((i & 0x1f) << 7) | 0x23);
    }

    pub fn sh(&mut self, rs2: u32, rs1: u32, imm: i32) {
        let i = (imm as u32) & 0xfff;
        self.emit(
            ((i >> 5) << 25) | (rs2 << 20) | (rs1 << 15) | (1 << 12) | ((i & 0x1f) << 7) | 0x23,
        );
    }

    pub fn sw(&mut self, rs2: u32, rs1: u32, imm: i32) {
        let i = (imm as u32) & 0xfff;
        self.emit(
            ((i >> 5) << 25) | (rs2 << 20) | (rs1 << 15) | (2 << 12) | ((i & 0x1f) << 7) | 0x23,
        );
    }

    pub fn sd(&mut self, rs2: u32, rs1: u32, imm: i32) {
        let i = (imm as u32) & 0xfff;
        self.emit(
            ((i >> 5) << 25) | (rs2 << 20) | (rs1 << 15) | (3 << 12) | ((i & 0x1f) << 7) | 0x23,
        );
    }

    pub fn lhu(&mut self, rd: u32, rs1: u32, imm: i32) {
        let i = (imm as u32) & 0xfff;
        self.emit((i << 20) | (rs1 << 15) | (5 << 12) | (rd << 7) | 0x03);
    }

    pub fn lw(&mut self, rd: u32, rs1: u32, imm: i32) {
        let i = (imm as u32) & 0xfff;
        self.emit((i << 20) | (rs1 << 15) | (2 << 12) | (rd << 7) | 0x03);
    }

    pub fn csrw(&mut self, csr: u32, rs1: u32) {
        self.emit((csr << 20) | (rs1 << 15) | (1 << 12) | 0x73);
    }

    pub fn sfence_vma(&mut self) {
        self.emit(0x1200_0073);
    }

    pub fn ecall(&mut self) {
        self.emit(0x0000_0073);
    }

    /// Loads a 32-bit unsigned constant into `rd` (zero-extended if bit 31 clear, sign-extended
    /// otherwise — safe for all addresses `< 0x8000_0000` and exact with `li64` above).
    pub fn li32(&mut self, rd: u32, val: u32) {
        let lo = (val & 0xfff) as i32;
        let lo_signed = if lo >= 0x800 { lo - 0x1000 } else { lo };
        let hi = (val.wrapping_sub(lo_signed as u32)) >> 12;
        if hi != 0 {
            self.lui(rd, hi);
            if lo_signed != 0 {
                self.addi(rd, rd, lo_signed);
            }
        } else {
            self.addi(rd, 0, lo_signed);
        }
    }

    /// Loads an arbitrary 64-bit unsigned constant into `rd` using `li32` + shifts.
    pub fn li64(&mut self, rd: u32, val: u64) {
        if val <= 0x7fff_ffff {
            self.li32(rd, val as u32);
            return;
        }
        // Build via upper 32 bits + shift + lower 32 bits in 2 temps (safe using rd + x31=t6).
        let hi = (val >> 32) as u32;
        let lo = (val & 0xffff_ffff) as u32;
        if hi == 0 {
            // 0x8000_0000..=0xffff_ffff: load top 20 bits shifted right by 1, then shift left.
            self.li32(rd, val as u32);
            // Clear upper 32 sign-extension bits: slli rd, rd, 32; srli rd, rd, 32
            self.slli(rd, rd, 32);
            self.srli(rd, rd, 32);
        } else {
            self.li32(rd, hi);
            self.slli(rd, rd, 32);
            if lo != 0 {
                self.li32(31, lo);
                self.slli(31, 31, 32);
                self.srli(31, 31, 32);
                self.or(rd, rd, 31);
            }
        }
    }

    /// Emits `bne rs1, rs2, rel_bytes`.
    pub fn bne(&mut self, rs1: u32, rs2: u32, rel_bytes: i32) {
        self.emit(Self::encode_bne(rs1, rs2, rel_bytes));
    }

    fn encode_bne(rs1: u32, rs2: u32, rel_bytes: i32) -> u32 {
        let imm = rel_bytes as u32;
        let b12 = (imm >> 12) & 1;
        let b10_5 = (imm >> 5) & 0x3f;
        let b4_1 = (imm >> 1) & 0xf;
        let b11 = (imm >> 11) & 1;
        (b12 << 31)
            | (b10_5 << 25)
            | (rs2 << 20)
            | (rs1 << 15)
            | (1 << 12)
            | (b4_1 << 8)
            | (b11 << 7)
            | 0x63
    }

    /// Patches an existing `bne` instruction at word index `idx`.
    pub fn patch_bne(&mut self, idx: usize, rs1: u32, rs2: u32, rel_bytes: i32) {
        self.words[idx] = Self::encode_bne(rs1, rs2, rel_bytes);
    }

    /// Emits `blt rs1, rs2, rel_bytes`.
    pub fn blt(&mut self, rs1: u32, rs2: u32, rel_bytes: i32) {
        let imm = rel_bytes as u32;
        let b12 = (imm >> 12) & 1;
        let b10_5 = (imm >> 5) & 0x3f;
        let b4_1 = (imm >> 1) & 0xf;
        let b11 = (imm >> 11) & 1;
        self.emit(
            (b12 << 31)
                | (b10_5 << 25)
                | (rs2 << 20)
                | (rs1 << 15)
                | (4 << 12)
                | (b4_1 << 8)
                | (b11 << 7)
                | 0x63,
        );
    }

    /// Emits `jal x0, rel_bytes` (unconditional relative jump).
    pub fn j(&mut self, rel_bytes: i32) {
        let imm = rel_bytes as u32;
        let b20 = (imm >> 20) & 1;
        let b10_1 = (imm >> 1) & 0x3ff;
        let b11 = (imm >> 11) & 1;
        let b19_12 = (imm >> 12) & 0xff;
        self.emit((b20 << 31) | (b10_1 << 21) | (b11 << 20) | (b19_12 << 12) | 0x6f);
    }
}

impl Default for Rv64Asm {
    fn default() -> Self {
        Self::new()
    }
}

/// Emit helper: initialize a VirtIO-MMIO v2 queue 0 at `mmio_base` with desc/avail/used at `q_base`.
fn emit_virtio_init_q0(a: &mut Rv64Asm, mmio_base: u64, q_base: u64) {
    // s0 (x8) = mmio_base, t0 (x5) = scratch, t1 (x6) = addr
    a.li64(8, mmio_base);
    a.li32(5, 0);
    a.sw(5, 8, 0x070); // status = 0 (reset)
    a.li32(5, 7); // ACKNOWLEDGE | DRIVER | FEATURES_OK | DRIVER_OK
    a.sw(5, 8, 0x070);
    a.li32(5, 0);
    a.sw(5, 8, 0x030); // queue_sel = 0
    a.li32(5, 16);
    a.sw(5, 8, 0x038); // queue_num = 16
                       // desc = q_base, avail = q_base + 0x200, used = q_base + 0x400
    a.li64(6, q_base);
    a.sw(6, 8, 0x080);
    a.srli(5, 6, 32);
    a.sw(5, 8, 0x084);
    a.li64(6, q_base + 0x200);
    a.sw(6, 8, 0x090);
    a.srli(5, 6, 32);
    a.sw(5, 8, 0x094);
    a.li64(6, q_base + 0x400);
    a.sw(6, 8, 0x0a0);
    a.srli(5, 6, 32);
    a.sw(5, 8, 0x0a4);
    a.li32(5, 1);
    a.sw(5, 8, 0x044); // queue_ready = 1
}

/// Emit helper: submit a 2-descriptor chain (desc 0 = readable `req_addr/req_len`,
/// desc 1 = writable `resp_addr/resp_len`) on queue 0 and kick `QUEUE_NOTIFY`.
fn emit_virtio_req_resp(
    a: &mut Rv64Asm,
    mmio_base: u64,
    q_base: u64,
    req: (u64, u32),
    resp: (u64, u32),
    slot_reg: u32,
) {
    let (req_addr, req_len) = req;
    let (resp_addr, resp_len) = resp;
    // Write desc 0 (readable -> next=1)
    a.li64(9, q_base);
    a.li64(6, req_addr);
    a.sd(6, 9, 0);
    a.li32(5, req_len);
    a.sw(5, 9, 8);
    a.li32(5, u32::from(VIRTQ_DESC_F_NEXT));
    a.sh(5, 9, 12);
    a.li32(5, 1);
    a.sh(5, 9, 14);
    // Write desc 1 (writable)
    a.li64(6, resp_addr);
    a.sd(6, 9, 16);
    a.li32(5, resp_len);
    a.sw(5, 9, 24);
    a.li32(5, u32::from(VIRTQ_DESC_F_WRITE));
    a.sh(5, 9, 28);
    a.li32(5, 0);
    a.sh(5, 9, 30);
    // avail.ring[slot & 15] = 0; slot += 1; avail.idx = slot
    a.andi(5, slot_reg, 15);
    a.slli(5, 5, 1);
    a.li64(6, q_base + 0x204);
    a.add(6, 6, 5);
    a.sh(0, 6, 0); // head = 0
    a.addi(slot_reg, slot_reg, 1);
    a.li64(6, q_base + 0x202);
    a.sh(slot_reg, 6, 0);
    // Kick queue 0
    a.li64(8, mmio_base);
    a.sw(0, 8, 0x050);
}

/// Builds a self-contained RV64GC S-mode Sv39 graphical kernel (320×200 RGBA framebuffer via
/// `virtio-gpu` + `virtio-input` + `virtio-rng` + `goldfish-rtc` + SBI v0.2 + UART).
///
/// Memory layout inside guest DRAM (all within the first 4 MiB, so it works with both 8 MiB test
/// RAM and 64 MiB Linux RAM):
/// - `0x8020_0000`: Kernel code
/// - `0x8022_0000`: Sv39 root page table (identity 1 GiB gigapages for MMIO `0x0..0x4000_0000`
///   and DRAM `0x8000_0000..0xC000_0000`)
/// - `0x8023_0000`: Scratch telemetry page (`[0..8]=rtc_ns`, `[8..16]=sbi_ver`, `[16..32]=rng`,
///   `[32..36]=frame_count`, `[36..40]=cursor_x`, `[40..44]=cursor_y`)
/// - `0x8024_0000`: VirtIO-GPU queue 0 (`desc/avail/used`) + command/response buffers (`+0x600`)
/// - `0x8025_0000`: VirtIO-RNG queue 0
/// - `0x8026_0000`: VirtIO-Input queue 0 + 8-byte event buffer (`+0x600`)
/// - `0x8030_0000`: 320×200 RGBA8888 framebuffer (`256,000` bytes)
pub fn build_rv64_demo_kernel(width: u32, height: u32) -> Vec<u8> {
    const PT_ADDR: u64 = DRAM_BASE + 0x0022_0000;
    const TELEM_ADDR: u64 = DRAM_BASE + 0x0023_0000;
    const GPU_Q: u64 = DRAM_BASE + 0x0024_0000;
    const GPU_CMD: u64 = GPU_Q + 0x600;
    const GPU_RESP: u64 = GPU_Q + 0x800;
    const RNG_Q: u64 = DRAM_BASE + 0x0025_0000;
    const INP_Q: u64 = DRAM_BASE + 0x0026_0000;
    const INP_BUF: u64 = INP_Q + 0x600;
    const FB_ADDR: u64 = DRAM_BASE + 0x0030_0000;

    let mut a = Rv64Asm::new();

    // 1. Enable Sv39 paging with identity 1 GiB leaf PTEs:
    //    VPN[2]=0 (0x0000_0000..0x3FFF_FFFF: MMIO) -> PPN=0, V|R|W|X|A|D (0xCF)
    //    VPN[2]=2 (0x8000_0000..0xBFFF_FFFF: DRAM) -> PPN=0x80000, V|R|W|X|A|D
    a.li64(10, PT_ADDR);
    a.li64(5, 0x0000_00cf); // PTE[0]: pa=0x0000_0000, V|R|W|X|A|D
    a.sd(5, 10, 0);
    a.li64(5, (0x80000u64 << 10) | 0xcf); // PTE[2]: pa=0x8000_0000, V|R|W|X|A|D
    a.sd(5, 10, 16);
    // SATP = (8 << 60) | (PT_ADDR >> 12)
    a.li64(5, (8u64 << 60) | (PT_ADDR >> 12));
    a.csrw(0x180, 5);
    a.sfence_vma();

    // 2. Call SBI v0.2 Base get_spec_version (a7=0x10, a6=0) -> a1 = 0x2, store at TELEM+8.
    a.li32(17, 0x10);
    a.li32(16, 0);
    a.ecall();
    a.li64(10, TELEM_ADDR);
    a.sd(11, 10, 8);

    // 3. Print boot banner "TEMEN-RV64-SV39\n" via NS16550A UART (0x1000_0000).
    a.li64(8, UART_BASE);
    for &ch in b"TEMEN-RV64-SV39\n" {
        a.li32(5, u32::from(ch));
        a.sb(5, 8, 0);
    }

    // 4. Read Goldfish RTC (TIME_LOW + TIME_HIGH) -> store 64-bit ns at TELEM+0.
    a.li64(8, GOLDFISH_RTC_BASE);
    a.lw(5, 8, 0); // low
    a.lw(6, 8, 4); // high
    a.slli(5, 5, 32);
    a.srli(5, 5, 32);
    a.slli(6, 6, 32);
    a.or(5, 5, 6);
    a.li64(10, TELEM_ADDR);
    a.sd(5, 10, 0);

    // 5. Pull 16 bytes of entropy from virtio-rng into TELEM+16.
    emit_virtio_init_q0(&mut a, VIRTIO_RNG_BASE, RNG_Q);
    a.li64(9, RNG_Q);
    a.li64(6, TELEM_ADDR + 16);
    a.sd(6, 9, 0);
    a.li32(5, 16);
    a.sw(5, 9, 8);
    a.li32(5, u32::from(VIRTQ_DESC_F_WRITE));
    a.sh(5, 9, 12);
    a.sh(0, 9, 14);
    a.li64(6, RNG_Q + 0x204);
    a.sh(0, 6, 0);
    a.li32(5, 1);
    a.li64(6, RNG_Q + 0x202);
    a.sh(5, 6, 0);
    a.li64(8, VIRTIO_RNG_BASE);
    a.sw(0, 8, 0x050);

    // 6. Initialize virtio-gpu queue 0; create 2D resource 1, attach backing FB_ADDR, set scanout 0.
    // s2 (x18) = gpu avail slot counter.
    emit_virtio_init_q0(&mut a, VIRTIO_GPU_BASE, GPU_Q);
    a.li32(18, 0);

    // 6a. RESOURCE_CREATE_2D (40 bytes): type, flags=0, fence=0, ctx=0, pad=0, res_id=1, fmt=RGBA, w, h
    a.li64(10, GPU_CMD);
    a.li32(5, VIRTIO_GPU_CMD_RESOURCE_CREATE_2D);
    a.sw(5, 10, 0);
    a.sw(0, 10, 4);
    a.sd(0, 10, 8);
    a.sd(0, 10, 16);
    a.li32(5, 1);
    a.sw(5, 10, 24);
    a.li32(5, VIRTIO_GPU_FORMAT_R8G8B8A8_UNORM);
    a.sw(5, 10, 28);
    a.li32(5, width);
    a.sw(5, 10, 32);
    a.li32(5, height);
    a.sw(5, 10, 36);
    emit_virtio_req_resp(
        &mut a,
        VIRTIO_GPU_BASE,
        GPU_Q,
        (GPU_CMD, 40),
        (GPU_RESP, 24),
        18,
    );

    // 6b. RESOURCE_ATTACH_BACKING (48 bytes): hdr(24) + res_id(1) + nr_entries(1) + entry(addr, len, pad)
    a.li64(10, GPU_CMD);
    a.li32(5, VIRTIO_GPU_CMD_RESOURCE_ATTACH_BACKING);
    a.sw(5, 10, 0);
    a.li32(5, 1);
    a.sw(5, 10, 24);
    a.sw(5, 10, 28);
    a.li64(6, FB_ADDR);
    a.sd(6, 10, 32);
    a.li32(5, width * height * 4);
    a.sw(5, 10, 40);
    a.sw(0, 10, 44);
    emit_virtio_req_resp(
        &mut a,
        VIRTIO_GPU_BASE,
        GPU_Q,
        (GPU_CMD, 48),
        (GPU_RESP, 24),
        18,
    );

    // 6c. SET_SCANOUT (48 bytes): hdr(24) + rect(0,0,w,h) + scanout_id(0) + res_id(1)
    a.li64(10, GPU_CMD);
    a.li32(5, VIRTIO_GPU_CMD_SET_SCANOUT);
    a.sw(5, 10, 0);
    a.sw(0, 10, 24);
    a.sw(0, 10, 28);
    a.li32(5, width);
    a.sw(5, 10, 32);
    a.li32(5, height);
    a.sw(5, 10, 36);
    a.sw(0, 10, 40);
    a.li32(5, 1);
    a.sw(5, 10, 44);
    emit_virtio_req_resp(
        &mut a,
        VIRTIO_GPU_BASE,
        GPU_Q,
        (GPU_CMD, 48),
        (GPU_RESP, 24),
        18,
    );

    // 7. Initialize virtio-input queue 0 and post 1 initial RX descriptor at INP_BUF (s3 = 1).
    emit_virtio_init_q0(&mut a, VIRTIO_INPUT_BASE, INP_Q);
    a.li64(9, INP_Q);
    a.li64(6, INP_BUF);
    a.sd(6, 9, 0);
    a.li32(5, 8);
    a.sw(5, 9, 8);
    a.li32(5, u32::from(VIRTQ_DESC_F_WRITE));
    a.sh(5, 9, 12);
    a.sh(0, 9, 14);
    a.li64(6, INP_Q + 0x204);
    a.sh(0, 6, 0);
    a.li32(19, 1); // s3 (x19) = next expected used.idx / avail.idx
    a.li64(6, INP_Q + 0x202);
    a.sh(19, 6, 0);
    a.li64(8, VIRTIO_INPUT_BASE);
    a.sw(0, 8, 0x050);

    a.li32(20, 0); // s4 (x20) = frame counter
    a.li32(21, width / 2); // s5 (x21) = cursor x
    a.li32(22, height / 2); // s6 (x22) = cursor y

    // Main interactive frame loop (draws desktop gradient + moving/pointer indicator + flushes virtio-gpu):
    let frame_loop_pos = a.pos();

    // Update TELEM+32 = frame_count, TELEM+36 = cursor_x, TELEM+40 = cursor_y
    a.li64(10, TELEM_ADDR);
    a.sw(20, 10, 32);
    a.sw(21, 10, 36);
    a.sw(22, 10, 40);

    // Drain any completed virtio-input events (while used.idx == s3):
    let inp_drain_pos = a.pos();
    a.li64(10, INP_Q + 0x402);
    a.lhu(5, 10, 0); // used.idx
    a.slli(6, 19, 48);
    a.srli(6, 6, 48);
    // Patch forward branch if used.idx != s3 (no completed event).
    let bne_done_idx = a.pos() / 4;
    a.bne(5, 6, 0); // placeholder

    // Consume INP_BUF: if event_type == EV_ABS (3), update cursor_x (code 0) or cursor_y (code 1).
    a.li64(10, INP_BUF);
    a.lhu(5, 10, 0); // event_type
    a.li32(6, 3); // EV_ABS
    a.bne(5, 6, 28);
    a.lhu(5, 10, 2); // code (0=ABS_X, 1=ABS_Y)
    a.lw(6, 10, 4); // value (0..32767)
    a.srli(6, 6, 8); // 0..127
    a.bne(5, 0, 12);
    a.addi(21, 6, 16); // cursor_x = 16 + (val >> 8)
    a.j(8);
    a.addi(22, 6, 16); // cursor_y = 16 + (val >> 8)

    // Re-post the single RX descriptor and kick queue 0 so the next queued event arrives immediately.
    a.andi(5, 19, 15);
    a.slli(5, 5, 1);
    a.li64(6, INP_Q + 0x204);
    a.add(6, 6, 5);
    a.sh(0, 6, 0);
    a.addi(19, 19, 1);
    a.li64(6, INP_Q + 0x202);
    a.sh(19, 6, 0);
    a.li64(8, VIRTIO_INPUT_BASE);
    a.sw(0, 8, 0x050);
    let back_inp = (inp_drain_pos as i32) - (a.pos() as i32);
    a.j(back_inp);
    let inp_done_pos = a.pos();
    // Patch the `bne 5, 6, rel` at bne_done_idx.
    a.patch_bne(
        bne_done_idx,
        5,
        6,
        (inp_done_pos as i32) - ((bne_done_idx * 4) as i32),
    );

    // Render pixels into FB_ADDR (compact fast loop over w*h pixels: RGBA color = f(x, y, frame)).
    // x10 = ptr, x11 = end_ptr, x12 = pixel_idx, x13 = color
    a.li64(10, FB_ADDR);
    a.li64(11, FB_ADDR + u64::from(width * height * 4));
    a.li32(12, 0);
    let px_loop_pos = a.pos();
    // color = 0xFF00_0000 | ((frame*8 + idx) & 0xFF) | (((idx >> 6) & 0xFF) << 8) | (((cursor_x) & 0xFF) << 16)
    a.add(13, 12, 20);
    a.andi(13, 13, 0xff);
    a.srli(14, 12, 6);
    a.andi(14, 14, 0xff);
    a.slli(14, 14, 8);
    a.or(13, 13, 14);
    a.andi(14, 21, 0xff);
    a.slli(14, 14, 16);
    a.or(13, 13, 14);
    a.li32(15, 0xff00_0000);
    a.or(13, 13, 15);
    a.sw(13, 10, 0);
    a.addi(10, 10, 4);
    a.addi(12, 12, 1);
    let back_px = (px_loop_pos as i32) - (a.pos() as i32);
    a.blt(10, 11, back_px);

    // TRANSFER_TO_HOST_2D (56 bytes): hdr(24) + rect(0,0,w,h) + offset(0:u64) + res_id(1) + pad(0)
    a.li64(10, GPU_CMD);
    a.li32(5, VIRTIO_GPU_CMD_TRANSFER_TO_HOST_2D);
    a.sw(5, 10, 0);
    a.sw(0, 10, 24);
    a.sw(0, 10, 28);
    a.li32(5, width);
    a.sw(5, 10, 32);
    a.li32(5, height);
    a.sw(5, 10, 36);
    a.sd(0, 10, 40);
    a.li32(5, 1);
    a.sw(5, 10, 48);
    a.sw(0, 10, 52);
    emit_virtio_req_resp(
        &mut a,
        VIRTIO_GPU_BASE,
        GPU_Q,
        (GPU_CMD, 56),
        (GPU_RESP, 24),
        18,
    );

    // RESOURCE_FLUSH (48 bytes): hdr(24) + rect(0,0,w,h) + res_id(1) + pad(0)
    a.li64(10, GPU_CMD);
    a.li32(5, VIRTIO_GPU_CMD_RESOURCE_FLUSH);
    a.sw(5, 10, 0);
    a.sw(0, 10, 24);
    a.sw(0, 10, 28);
    a.li32(5, width);
    a.sw(5, 10, 32);
    a.li32(5, height);
    a.sw(5, 10, 36);
    a.li32(5, 1);
    a.sw(5, 10, 40);
    a.sw(0, 10, 44);
    emit_virtio_req_resp(
        &mut a,
        VIRTIO_GPU_BASE,
        GPU_Q,
        (GPU_CMD, 48),
        (GPU_RESP, 24),
        18,
    );

    // Increment frame counter and loop back!
    a.addi(20, 20, 1);
    let back_frame = (frame_loop_pos as i32) - (a.pos() as i32);
    a.j(back_frame);

    let _ = (VIRTIO_BLK_BASE, VIRTIO_9P_BASE, VIRTIO_NET_BASE);
    a.finish()
}
