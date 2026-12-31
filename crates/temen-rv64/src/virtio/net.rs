//! `virtio-net` (device ID 1): raw Ethernet frames bridged to `Rv64HostIo::net_tx/net_rx`.

use alloc::collections::VecDeque;
use alloc::vec::Vec;

use crate::dram::Dram;
use crate::host_io::Rv64HostIo;
use crate::virtio::{DescChain, VirtQueue, VirtioDevice};

const VIRTIO_ID_NET: u32 = 1;
const VIRTIO_NET_F_MAC: u64 = 1 << 5;
const VIRTIO_NET_F_STATUS: u64 = 1 << 16;
const VIRTIO_NET_HDR_LEN: usize = 12;

/// `virtio-net` Ethernet device (queue 0 = RX, queue 1 = TX).
pub struct VirtioNet {
    mac: [u8; 6],
    rx_chains: VecDeque<DescChain>,
}

impl VirtioNet {
    pub fn new(mac: [u8; 6]) -> Self {
        Self {
            mac,
            rx_chains: VecDeque::new(),
        }
    }

    pub fn mac(&self) -> [u8; 6] {
        self.mac
    }
}

impl Default for VirtioNet {
    fn default() -> Self {
        Self::new([0x52, 0x54, 0x00, 0x12, 0x34, 0x56])
    }
}

impl VirtioDevice for VirtioNet {
    fn device_id(&self) -> u32 {
        VIRTIO_ID_NET
    }

    fn features(&self) -> u64 {
        (1u64 << 32) | VIRTIO_NET_F_MAC | VIRTIO_NET_F_STATUS
    }

    fn num_queues(&self) -> usize {
        2 // 0: rxq, 1: txq
    }

    fn read_config(&self, off: usize) -> u8 {
        match off {
            0..=5 => self.mac[off],
            6 => 1, // VIRTIO_NET_S_LINK_UP
            7 => 0,
            _ => 0,
        }
    }

    fn reset(&mut self) {
        self.rx_chains.clear();
    }

    fn process_chain(
        &mut self,
        queue_idx: usize,
        chain: DescChain,
        dram: &mut Dram,
        host: &mut dyn Rv64HostIo,
    ) -> Option<u32> {
        match queue_idx {
            // RX queue: guest supplies writable buffer for inbound Ethernet frames.
            0 => {
                if let Some(frame) = host.net_rx() {
                    let mut buf = Vec::with_capacity(VIRTIO_NET_HDR_LEN + frame.len());
                    buf.extend_from_slice(&[0u8; VIRTIO_NET_HDR_LEN]);
                    buf.extend_from_slice(&frame);
                    Some(chain.write_response(dram, &buf))
                } else {
                    self.rx_chains.push_back(chain);
                    None
                }
            }
            // TX queue: strip 12-byte virtio_net_hdr_v1 and deliver Ethernet frame to host.
            1 => {
                if chain.readable.len() > VIRTIO_NET_HDR_LEN {
                    host.net_tx(&chain.readable[VIRTIO_NET_HDR_LEN..]);
                }
                Some(0)
            }
            _ => Some(0),
        }
    }

    fn poll_async(
        &mut self,
        queues: &mut [VirtQueue],
        dram: &mut Dram,
        host: &mut dyn Rv64HostIo,
    ) -> bool {
        let mut raised = false;
        while !self.rx_chains.is_empty() {
            let Some(frame) = host.net_rx() else {
                break;
            };
            let Some(chain) = self.rx_chains.pop_front() else {
                break;
            };
            let mut buf = Vec::with_capacity(VIRTIO_NET_HDR_LEN + frame.len());
            buf.extend_from_slice(&[0u8; VIRTIO_NET_HDR_LEN]);
            buf.extend_from_slice(&frame);
            let written = chain.write_response(dram, &buf);
            if let Some(q) = queues.get_mut(0) {
                q.push_used(dram, chain.head, written);
                raised = true;
            }
        }
        raised
    }
}
