//! `virtio-rng` (device ID 4): cryptographic entropy -> `Rv64HostIo::fill_random`.

use alloc::vec;

use crate::dram::Dram;
use crate::host_io::Rv64HostIo;
use crate::virtio::{DescChain, VirtioDevice};

const VIRTIO_ID_RNG: u32 = 4;

/// `virtio-rng` entropy source required by Linux `/dev/urandom` / OpenSSL / GnuTLS.
#[derive(Default)]
pub struct VirtioRng;

impl VirtioDevice for VirtioRng {
    fn device_id(&self) -> u32 {
        VIRTIO_ID_RNG
    }

    fn num_queues(&self) -> usize {
        1
    }

    fn process_chain(
        &mut self,
        _queue_idx: usize,
        chain: DescChain,
        dram: &mut Dram,
        host: &mut dyn Rv64HostIo,
    ) -> Option<u32> {
        let total: usize = chain
            .writable
            .iter()
            .map(|&(_, len)| len as usize)
            .sum::<usize>()
            .min(4096);
        let mut entropy = vec![0u8; total];
        host.fill_random(&mut entropy);
        Some(chain.write_response(dram, &entropy))
    }
}
