//! `virtio-input` (device ID 18): keyboard (`EV_KEY`) + `EV_ABS` absolute tablet pointer.
//!
//! Advertises `EV_KEY` (full keyboard + `BTN_LEFT`/`BTN_RIGHT`) and `EV_ABS` (`ABS_X`/`ABS_Y`
//! `0..=32767`) in VirtIO input config space so Linux `evdev` + Xorg map host pointer coordinates
//! 1:1 onto the framebuffer without relative-mouse drift or focus-out selection loss.

use alloc::collections::VecDeque;

use crate::dram::Dram;
use crate::host_io::{InputEvent, Rv64HostIo};
use crate::virtio::{DescChain, VirtQueue, VirtioDevice};

const VIRTIO_ID_INPUT: u32 = 18;

const VIRTIO_INPUT_CFG_UNSET: u8 = 0x00;
const VIRTIO_INPUT_CFG_ID_NAME: u8 = 0x01;
const VIRTIO_INPUT_CFG_ID_SERIAL: u8 = 0x02;
const VIRTIO_INPUT_CFG_ID_DEVIDS: u8 = 0x03;
const VIRTIO_INPUT_CFG_EV_BITS: u8 = 0x11;
const VIRTIO_INPUT_CFG_ABS_INFO: u8 = 0x12;

/// Combined `virtio-input` keyboard + absolute tablet pointer device.
pub struct VirtioInput {
    select: u8,
    subsel: u8,
    rx_chains: VecDeque<DescChain>,
}

impl Default for VirtioInput {
    fn default() -> Self {
        Self::new()
    }
}

impl VirtioInput {
    pub fn new() -> Self {
        Self {
            select: VIRTIO_INPUT_CFG_UNSET,
            subsel: 0,
            rx_chains: VecDeque::new(),
        }
    }

    fn config_payload(&self) -> (u8, [u8; 128]) {
        let mut data = [0u8; 128];
        match self.select {
            VIRTIO_INPUT_CFG_ID_NAME => {
                let name = b"Temen VirtIO Keyboard+Tablet";
                data[..name.len()].copy_from_slice(name);
                (name.len() as u8, data)
            }
            VIRTIO_INPUT_CFG_ID_SERIAL => {
                let ser = b"temen-input-0";
                data[..ser.len()].copy_from_slice(ser);
                (ser.len() as u8, data)
            }
            VIRTIO_INPUT_CFG_ID_DEVIDS => {
                // bustype=0x06 (BUS_VIRTUAL), vendor=0x5445, product=0x0001, version=1
                data[0..2].copy_from_slice(&0x0006u16.to_le_bytes());
                data[2..4].copy_from_slice(&0x5445u16.to_le_bytes());
                data[4..6].copy_from_slice(&0x0001u16.to_le_bytes());
                data[6..8].copy_from_slice(&0x0001u16.to_le_bytes());
                (8, data)
            }
            VIRTIO_INPUT_CFG_EV_BITS => match self.subsel {
                // EV_KEY: advertise standard keys (1..=127) + BTN_LEFT/BTN_RIGHT (0x110..=0x112).
                1 => {
                    for code in 1usize..128 {
                        data[code / 8] |= 1 << (code & 7);
                    }
                    for code in [0x110usize, 0x111, 0x112] {
                        data[code / 8] |= 1 << (code & 7);
                    }
                    (40, data)
                }
                // EV_ABS: ABS_X (0) and ABS_Y (1).
                3 => {
                    data[0] = 0b11;
                    (1, data)
                }
                _ => (0, data),
            },
            VIRTIO_INPUT_CFG_ABS_INFO => {
                if self.subsel == 0 || self.subsel == 1 {
                    // struct virtio_input_absinfo { min, max, fuzz, flat, res }
                    data[0..4].copy_from_slice(&0u32.to_le_bytes());
                    data[4..8].copy_from_slice(&32767u32.to_le_bytes());
                    (20, data)
                } else {
                    (0, data)
                }
            }
            _ => (0, data),
        }
    }
}

impl VirtioDevice for VirtioInput {
    fn device_id(&self) -> u32 {
        VIRTIO_ID_INPUT
    }

    fn num_queues(&self) -> usize {
        2 // 0: eventq, 1: statusq
    }

    fn read_config(&self, off: usize) -> u8 {
        match off {
            0 => self.select,
            1 => self.subsel,
            2 => self.config_payload().0,
            3..=7 => 0,
            8..=135 => self.config_payload().1[off - 8],
            _ => 0,
        }
    }

    fn write_config(&mut self, off: usize, val: u8) {
        match off {
            0 => self.select = val,
            1 => self.subsel = val,
            _ => {}
        }
    }

    fn reset(&mut self) {
        self.select = VIRTIO_INPUT_CFG_UNSET;
        self.subsel = 0;
        self.rx_chains.clear();
    }

    fn process_chain(
        &mut self,
        queue_idx: usize,
        chain: DescChain,
        dram: &mut Dram,
        host: &mut dyn Rv64HostIo,
    ) -> Option<u32> {
        if queue_idx == 1 {
            // statusq (LED feedback): acknowledge immediately.
            return Some(0);
        }
        if let Some(ev) = host.poll_input() {
            let mut raw = [0u8; 8];
            raw[0..2].copy_from_slice(&ev.event_type.to_le_bytes());
            raw[2..4].copy_from_slice(&ev.code.to_le_bytes());
            raw[4..8].copy_from_slice(&ev.value.to_le_bytes());
            Some(chain.write_response(dram, &raw))
        } else {
            self.rx_chains.push_back(chain);
            None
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
            let Some(ev) = host.poll_input() else {
                break;
            };
            let Some(chain) = self.rx_chains.pop_front() else {
                break;
            };
            let mut raw = [0u8; 8];
            raw[0..2].copy_from_slice(&ev.event_type.to_le_bytes());
            raw[2..4].copy_from_slice(&ev.code.to_le_bytes());
            raw[4..8].copy_from_slice(&ev.value.to_le_bytes());
            let written = chain.write_response(dram, &raw);
            if let Some(q) = queues.get_mut(0) {
                q.push_used(dram, chain.head, written);
                raised = true;
            }
        }
        // Check also if guest posted fresh rx descriptors without kicking.
        while let Some(q) = queues.get_mut(0) {
            if self.rx_chains.len() >= 32 {
                break;
            }
            if let Some(chain) = q.pop_avail(dram) {
                if let Some(ev) = host.poll_input() {
                    let mut raw = [0u8; 8];
                    raw[0..2].copy_from_slice(&ev.event_type.to_le_bytes());
                    raw[2..4].copy_from_slice(&ev.code.to_le_bytes());
                    raw[4..8].copy_from_slice(&ev.value.to_le_bytes());
                    let written = chain.write_response(dram, &raw);
                    q.push_used(dram, chain.head, written);
                    raised = true;
                } else {
                    self.rx_chains.push_back(chain);
                }
            } else {
                break;
            }
        }
        let _ = InputEvent::EV_SYN;
        raised
    }
}
