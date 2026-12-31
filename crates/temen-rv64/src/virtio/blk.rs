//! `virtio-blk` (device ID 2): read-only SquashFS rootfs backed by shared `Arc<[u8]>`.
//!
//! Sharing an immutable `Arc<[u8]>` allows base and forked timelines to reference the same
//! read-only rootfs backing without copying megabytes on every fork.

use alloc::sync::Arc;
use alloc::vec;

use crate::dram::Dram;
use crate::host_io::Rv64HostIo;
use crate::virtio::{DescChain, VirtioDevice};

const VIRTIO_ID_BLOCK: u32 = 2;
const VIRTIO_BLK_F_RO: u64 = 1 << 5;
const VIRTIO_BLK_T_IN: u32 = 0;
const VIRTIO_BLK_T_OUT: u32 = 1;
const VIRTIO_BLK_T_FLUSH: u32 = 4;

const VIRTIO_BLK_S_OK: u8 = 0;
const VIRTIO_BLK_S_IOERR: u8 = 1;
const VIRTIO_BLK_S_UNSUPP: u8 = 2;

/// Read-only `virtio-blk` device serving 512-byte sectors from an immutable backing image.
pub struct VirtioBlk {
    image: Arc<[u8]>,
}

impl VirtioBlk {
    pub fn new(image: Arc<[u8]>) -> Self {
        Self { image }
    }

    pub fn set_image(&mut self, image: Arc<[u8]>) {
        self.image = image;
    }

    pub fn image(&self) -> &Arc<[u8]> {
        &self.image
    }

    fn sectors(&self) -> u64 {
        (self.image.len() as u64).div_ceil(512)
    }
}

impl VirtioDevice for VirtioBlk {
    fn device_id(&self) -> u32 {
        VIRTIO_ID_BLOCK
    }

    fn features(&self) -> u64 {
        (1u64 << 32) | VIRTIO_BLK_F_RO
    }

    fn num_queues(&self) -> usize {
        1
    }

    fn read_config(&self, off: usize) -> u8 {
        if off < 8 {
            self.sectors().to_le_bytes()[off]
        } else {
            0
        }
    }

    fn process_chain(
        &mut self,
        _queue_idx: usize,
        chain: DescChain,
        dram: &mut Dram,
        _host: &mut dyn Rv64HostIo,
    ) -> Option<u32> {
        if chain.readable.len() < 16 {
            return Some(chain.write_response(dram, &[VIRTIO_BLK_S_IOERR]));
        }
        let req_type = u32::from_le_bytes([
            chain.readable[0],
            chain.readable[1],
            chain.readable[2],
            chain.readable[3],
        ]);
        let sector = u64::from_le_bytes([
            chain.readable[8],
            chain.readable[9],
            chain.readable[10],
            chain.readable[11],
            chain.readable[12],
            chain.readable[13],
            chain.readable[14],
            chain.readable[15],
        ]);

        match req_type {
            VIRTIO_BLK_T_IN => {
                // Total writable bytes = data payload + 1-byte trailing status.
                let total_writable: usize = chain.writable.iter().map(|&(_, l)| l as usize).sum();
                if total_writable == 0 {
                    return Some(0);
                }
                let data_len = total_writable - 1;
                let byte_off = (sector as usize).saturating_mul(512);
                let mut resp = vec![0u8; total_writable];
                if byte_off < self.image.len() {
                    let avail = (self.image.len() - byte_off).min(data_len);
                    resp[..avail].copy_from_slice(&self.image[byte_off..byte_off + avail]);
                }
                resp[data_len] = VIRTIO_BLK_S_OK;
                Some(chain.write_response(dram, &resp))
            }
            VIRTIO_BLK_T_FLUSH => Some(chain.write_response(dram, &[VIRTIO_BLK_S_OK])),
            VIRTIO_BLK_T_OUT => Some(chain.write_response(dram, &[VIRTIO_BLK_S_IOERR])),
            _ => Some(chain.write_response(dram, &[VIRTIO_BLK_S_UNSUPP])),
        }
    }
}
