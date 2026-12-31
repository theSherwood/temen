//! Single shared VirtIO-MMIO v2 transport (Invariant 15) plus the 6 device backends.
//!
//! Every VirtIO device (`virtio-blk`, `virtio-gpu`, `virtio-input`, `virtio-9p`, `virtio-net`,
//! `virtio-rng`) rides this ONE VirtIO 1.0+ MMIO v2 split-virtqueue state machine (`VirtioMmio`).

pub mod blk;
pub mod gpu;
pub mod input;
pub mod net;
pub mod p9;
pub mod rng;

use alloc::vec;
use alloc::vec::Vec;

use crate::dram::Dram;
use crate::host_io::Rv64HostIo;

const VIRTIO_MAGIC: u32 = 0x7472_6976; // "virt"
const VIRTIO_VERSION: u32 = 2; // modern VirtIO-MMIO v2
const VIRTIO_VENDOR_ID: u32 = 0x5445_4d4e; // "TEMN"

pub const VIRTQ_DESC_F_NEXT: u16 = 1;
pub const VIRTQ_DESC_F_WRITE: u16 = 2;

/// One descriptor chain extracted from a split virtqueue for a device backend to service.
pub struct DescChain {
    /// Descriptor head index (to place back in the used ring).
    pub head: u16,
    /// Guest-to-device readable bytes (concatenated across readable descriptors).
    pub readable: Vec<u8>,
    /// Device-to-guest writable descriptors `(paddr, len)`.
    pub writable: Vec<(u64, u32)>,
}

impl DescChain {
    /// Writes `bytes` sequentially across the chain's writable descriptors in `dram`.
    /// Returns total bytes written.
    pub fn write_response(&self, dram: &mut Dram, bytes: &[u8]) -> u32 {
        let mut off = 0usize;
        for &(paddr, len) in &self.writable {
            if off >= bytes.len() {
                break;
            }
            let take = (len as usize).min(bytes.len() - off);
            if !dram.write_slice(paddr, &bytes[off..off + take]) {
                break;
            }
            off += take;
        }
        off as u32
    }
}

/// Split virtqueue state for one queue inside a [`VirtioMmio`] device.
#[derive(Clone, Debug)]
pub struct VirtQueue {
    pub max_size: u16,
    pub num: u16,
    pub ready: bool,
    pub desc_addr: u64,
    pub avail_addr: u64,
    pub used_addr: u64,
    pub last_avail_idx: u16,
}

impl VirtQueue {
    pub fn new(max_size: u16) -> Self {
        Self {
            max_size,
            num: max_size,
            ready: false,
            desc_addr: 0,
            avail_addr: 0,
            used_addr: 0,
            last_avail_idx: 0,
        }
    }

    pub fn reset(&mut self) {
        self.num = self.max_size;
        self.ready = false;
        self.desc_addr = 0;
        self.avail_addr = 0;
        self.used_addr = 0;
        self.last_avail_idx = 0;
    }

    /// Pops the next available descriptor chain from guest DRAM, if any.
    pub fn pop_avail(&mut self, dram: &Dram) -> Option<DescChain> {
        if !self.ready || self.num == 0 {
            return None;
        }
        let avail_idx = dram.read(self.avail_addr.wrapping_add(2), 16).ok()? as u16;
        if avail_idx == self.last_avail_idx {
            return None;
        }
        let ring_slot = u64::from(self.last_avail_idx % self.num);
        let head = dram
            .read(self.avail_addr.wrapping_add(4 + ring_slot * 2), 16)
            .ok()? as u16;
        self.last_avail_idx = self.last_avail_idx.wrapping_add(1);

        let mut readable = Vec::new();
        let mut writable = Vec::new();
        let mut idx = head;
        for _ in 0..self.num {
            let base = self.desc_addr.wrapping_add(u64::from(idx) * 16);
            let addr = dram.read(base, 64).ok()?;
            let len = dram.read(base + 8, 32).ok()? as u32;
            let flags = dram.read(base + 12, 16).ok()? as u16;
            let next = dram.read(base + 14, 16).ok()? as u16;

            if (flags & VIRTQ_DESC_F_WRITE) != 0 {
                writable.push((addr, len));
            } else if len > 0 {
                if let Some(slice) = dram.read_slice(addr, len as usize) {
                    readable.extend_from_slice(slice);
                }
            }
            if (flags & VIRTQ_DESC_F_NEXT) == 0 {
                break;
            }
            idx = next;
        }
        Some(DescChain {
            head,
            readable,
            writable,
        })
    }

    /// Pushes `(head, written_len)` to the used ring in guest DRAM.
    pub fn push_used(&mut self, dram: &mut Dram, head: u16, written_len: u32) -> bool {
        if !self.ready || self.num == 0 {
            return false;
        }
        let Ok(used_idx) = dram.read(self.used_addr.wrapping_add(2), 16) else {
            return false;
        };
        let used_idx = used_idx as u16;
        let slot = u64::from(used_idx % self.num);
        let elem = self.used_addr.wrapping_add(4 + slot * 8);
        let _ = dram.write(elem, u64::from(head), 32);
        let _ = dram.write(elem + 4, u64::from(written_len), 32);
        let _ = dram.write(
            self.used_addr.wrapping_add(2),
            u64::from(used_idx.wrapping_add(1)),
            16,
        );
        true
    }
}

/// Device-specific behaviour plugged into the single [`VirtioMmio`] transport.
pub trait VirtioDevice {
    fn device_id(&self) -> u32;
    fn features(&self) -> u64 {
        1u64 << 32 // VIRTIO_F_VERSION_1
    }
    fn num_queues(&self) -> usize;
    fn read_config(&self, off: usize) -> u8 {
        let _ = off;
        0
    }
    fn write_config(&mut self, _off: usize, _val: u8) {}
    fn reset(&mut self) {}
    /// Handles one descriptor chain popped from `queue_idx`. Returns `Some(written_len)` to
    /// immediately push the chain onto the used ring, or `None` if the device retains the chain
    /// asynchronously (e.g. `virtio-input` / `virtio-net` RX buffers).
    fn process_chain(
        &mut self,
        queue_idx: usize,
        chain: DescChain,
        dram: &mut Dram,
        host: &mut dyn Rv64HostIo,
    ) -> Option<u32>;

    /// Optional periodic host poll (for async RX devices like `virtio-input` and `virtio-net`).
    /// Returns `true` if any used-ring entry was produced (asserting device IRQ).
    fn poll_async(
        &mut self,
        _queues: &mut [VirtQueue],
        _dram: &mut Dram,
        _host: &mut dyn Rv64HostIo,
    ) -> bool {
        false
    }
}

/// Generic VirtIO-MMIO v2 transport wrapping any [`VirtioDevice`].
pub struct VirtioMmio<D: VirtioDevice> {
    pub dev: D,
    device_features_sel: u32,
    driver_features: u64,
    driver_features_sel: u32,
    queue_sel: usize,
    queues: Vec<VirtQueue>,
    interrupt_status: u32,
    status: u32,
    config_generation: u32,
}

impl<D: VirtioDevice> VirtioMmio<D> {
    pub fn new(dev: D) -> Self {
        let n = dev.num_queues().max(1);
        Self {
            dev,
            device_features_sel: 0,
            driver_features: 0,
            driver_features_sel: 0,
            queue_sel: 0,
            queues: vec![VirtQueue::new(64); n],
            interrupt_status: 0,
            status: 0,
            config_generation: 0,
        }
    }

    pub fn is_irq_pending(&self) -> bool {
        self.interrupt_status != 0
    }

    pub fn poll_async(&mut self, dram: &mut Dram, host: &mut dyn Rv64HostIo) {
        if self.dev.poll_async(&mut self.queues, dram, host) {
            self.interrupt_status |= 1;
        }
    }

    pub fn read(&self, off: u64, size: u8) -> u64 {
        if off >= 0x100 {
            let base = (off - 0x100) as usize;
            let bytes = match size {
                8 => 1,
                16 => 2,
                32 => 4,
                64 => 8,
                _ => 4,
            };
            let mut val = 0u64;
            for i in 0..bytes {
                val |= u64::from(self.dev.read_config(base + i)) << (i * 8);
            }
            return val;
        }
        let v: u32 = match off {
            0x000 => VIRTIO_MAGIC,
            0x004 => VIRTIO_VERSION,
            0x008 => self.dev.device_id(),
            0x00c => VIRTIO_VENDOR_ID,
            0x010 => {
                let f = self.dev.features() | (1u64 << 32);
                if self.device_features_sel == 0 {
                    f as u32
                } else {
                    (f >> 32) as u32
                }
            }
            0x034 => self
                .queues
                .get(self.queue_sel)
                .map_or(0, |q| u32::from(q.max_size)),
            0x044 => self
                .queues
                .get(self.queue_sel)
                .map_or(0, |q| u32::from(q.ready)),
            0x060 => self.interrupt_status,
            0x070 => self.status,
            0x0fc => self.config_generation,
            _ => 0,
        };
        u64::from(v)
    }

    pub fn write(
        &mut self,
        off: u64,
        val: u64,
        size: u8,
        dram: &mut Dram,
        host: &mut dyn Rv64HostIo,
    ) {
        if off >= 0x100 {
            let base = (off - 0x100) as usize;
            let bytes = match size {
                8 => 1,
                16 => 2,
                32 => 4,
                64 => 8,
                _ => 4,
            };
            for i in 0..bytes {
                self.dev
                    .write_config(base + i, ((val >> (i * 8)) & 0xff) as u8);
            }
            return;
        }
        let v = val as u32;
        match off {
            0x014 => self.device_features_sel = v,
            0x020 => {
                if self.driver_features_sel == 0 {
                    self.driver_features =
                        (self.driver_features & 0xffff_ffff_0000_0000) | u64::from(v);
                } else {
                    self.driver_features =
                        (self.driver_features & 0x0000_0000_ffff_ffff) | (u64::from(v) << 32);
                }
            }
            0x024 => self.driver_features_sel = v,
            0x030 => self.queue_sel = v as usize,
            0x038 => {
                if let Some(q) = self.queues.get_mut(self.queue_sel) {
                    q.num = (v as u16).min(q.max_size);
                }
            }
            0x044 => {
                if let Some(q) = self.queues.get_mut(self.queue_sel) {
                    q.ready = (v & 1) != 0;
                }
            }
            0x050 => {
                let qidx = v as usize;
                let mut raised = false;
                while let Some(chain) = self.queues.get_mut(qidx).and_then(|q| q.pop_avail(dram)) {
                    let head = chain.head;
                    if let Some(written) = self.dev.process_chain(qidx, chain, dram, host) {
                        if let Some(q) = self.queues.get_mut(qidx) {
                            q.push_used(dram, head, written);
                            raised = true;
                        }
                    }
                }
                if raised {
                    self.interrupt_status |= 1;
                }
            }
            0x064 => {
                self.interrupt_status &= !v;
            }
            0x070 => {
                if v == 0 {
                    self.status = 0;
                    self.interrupt_status = 0;
                    self.driver_features = 0;
                    for q in &mut self.queues {
                        q.reset();
                    }
                    self.dev.reset();
                } else {
                    self.status = v;
                }
            }
            0x080 => {
                if let Some(q) = self.queues.get_mut(self.queue_sel) {
                    q.desc_addr = (q.desc_addr & 0xffff_ffff_0000_0000) | u64::from(v);
                }
            }
            0x084 => {
                if let Some(q) = self.queues.get_mut(self.queue_sel) {
                    q.desc_addr = (q.desc_addr & 0x0000_0000_ffff_ffff) | (u64::from(v) << 32);
                }
            }
            0x090 => {
                if let Some(q) = self.queues.get_mut(self.queue_sel) {
                    q.avail_addr = (q.avail_addr & 0xffff_ffff_0000_0000) | u64::from(v);
                }
            }
            0x094 => {
                if let Some(q) = self.queues.get_mut(self.queue_sel) {
                    q.avail_addr = (q.avail_addr & 0x0000_0000_ffff_ffff) | (u64::from(v) << 32);
                }
            }
            0x0a0 => {
                if let Some(q) = self.queues.get_mut(self.queue_sel) {
                    q.used_addr = (q.used_addr & 0xffff_ffff_0000_0000) | u64::from(v);
                }
            }
            0x0a4 => {
                if let Some(q) = self.queues.get_mut(self.queue_sel) {
                    q.used_addr = (q.used_addr & 0x0000_0000_ffff_ffff) | (u64::from(v) << 32);
                }
            }
            _ => {}
        }
    }
}
