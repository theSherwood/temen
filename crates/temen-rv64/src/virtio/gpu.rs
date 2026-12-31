//! `virtio-gpu` (device ID 16): 2D scanout + dirty rect -> `Rv64HostIo::gpu_present`.
//!
//! Implements the VirtIO GPU 2D command set required by Linux `virtio-gpu` / Xorg `fbdev`:
//! - `VIRTIO_GPU_CMD_GET_DISPLAY_INFO`
//! - `VIRTIO_GPU_CMD_RESOURCE_CREATE_2D`
//! - `VIRTIO_GPU_CMD_RESOURCE_UNREF`
//! - `VIRTIO_GPU_CMD_SET_SCANOUT`
//! - `VIRTIO_GPU_CMD_RESOURCE_FLUSH` (emits dirty rect to `Rv64HostIo::gpu_present`)
//! - `VIRTIO_GPU_CMD_TRANSFER_TO_HOST_2D`
//! - `VIRTIO_GPU_CMD_RESOURCE_ATTACH_BACKING`
//! - `VIRTIO_GPU_CMD_RESOURCE_DETACH_BACKING`

use alloc::collections::BTreeMap;
use alloc::vec;
use alloc::vec::Vec;

use crate::dram::Dram;
use crate::host_io::{DirtyRect, GpuScanout, Rv64HostIo};
use crate::virtio::{DescChain, VirtioDevice};

const VIRTIO_ID_GPU: u32 = 16;

// Control command types (VirtIO 1.1 §5.7.6.7).
pub const VIRTIO_GPU_CMD_GET_DISPLAY_INFO: u32 = 0x0100;
pub const VIRTIO_GPU_CMD_RESOURCE_CREATE_2D: u32 = 0x0101;
pub const VIRTIO_GPU_CMD_RESOURCE_UNREF: u32 = 0x0102;
pub const VIRTIO_GPU_CMD_SET_SCANOUT: u32 = 0x0103;
pub const VIRTIO_GPU_CMD_RESOURCE_FLUSH: u32 = 0x0104;
pub const VIRTIO_GPU_CMD_TRANSFER_TO_HOST_2D: u32 = 0x0105;
pub const VIRTIO_GPU_CMD_RESOURCE_ATTACH_BACKING: u32 = 0x0106;
pub const VIRTIO_GPU_CMD_RESOURCE_DETACH_BACKING: u32 = 0x0107;

pub const VIRTIO_GPU_RESP_OK_NODATA: u32 = 0x1100;
pub const VIRTIO_GPU_RESP_OK_DISPLAY_INFO: u32 = 0x1101;
pub const VIRTIO_GPU_RESP_ERR_UNSPEC: u32 = 0x1200;
pub const VIRTIO_GPU_RESP_ERR_INVALID_RESOURCE_ID: u32 = 0x1202;

pub const VIRTIO_GPU_FORMAT_B8G8R8A8_UNORM: u32 = 1;
pub const VIRTIO_GPU_FORMAT_B8G8R8X8_UNORM: u32 = 2;
pub const VIRTIO_GPU_FORMAT_R8G8B8A8_UNORM: u32 = 67;
pub const VIRTIO_GPU_FORMAT_R8G8B8X8_UNORM: u32 = 68;

#[derive(Clone)]
struct GpuResource2d {
    width: u32,
    height: u32,
    format: u32,
    pixels_rgba: Vec<u8>,
    backing: Vec<(u64, u32)>,
}

/// 2D `virtio-gpu` device maintaining guest resources and scanout 0.
pub struct VirtioGpu {
    pub display_width: u32,
    pub display_height: u32,
    resources: BTreeMap<u32, GpuResource2d>,
    scanout_resource_id: u32,
}

impl VirtioGpu {
    pub fn new(width: u32, height: u32) -> Self {
        Self {
            display_width: width.max(16),
            display_height: height.max(16),
            resources: BTreeMap::new(),
            scanout_resource_id: 0,
        }
    }

    /// Forces a full-frame presentation of the active scanout to `host` (required on post-thaw
    /// reconnect so a freshly attached display surface never shows stale black pixels).
    pub fn flush_full_scanout(&self, host: &mut dyn Rv64HostIo) -> bool {
        let Some(res) = self.resources.get(&self.scanout_resource_id) else {
            return false;
        };
        let scanout = GpuScanout {
            width: res.width,
            height: res.height,
            rgba: res.pixels_rgba.clone(),
        };
        let dirty = DirtyRect {
            x: 0,
            y: 0,
            width: res.width,
            height: res.height,
        };
        host.gpu_present(&scanout, dirty);
        true
    }

    /// Returns the active scanout RGBA buffer if bound.
    pub fn current_scanout(&self) -> Option<GpuScanout> {
        let res = self.resources.get(&self.scanout_resource_id)?;
        Some(GpuScanout {
            width: res.width,
            height: res.height,
            rgba: res.pixels_rgba.clone(),
        })
    }

    fn rd_u32(buf: &[u8], off: usize) -> u32 {
        if off + 4 > buf.len() {
            return 0;
        }
        u32::from_le_bytes([buf[off], buf[off + 1], buf[off + 2], buf[off + 3]])
    }

    fn rd_u64(buf: &[u8], off: usize) -> u64 {
        if off + 8 > buf.len() {
            return 0;
        }
        u64::from_le_bytes([
            buf[off],
            buf[off + 1],
            buf[off + 2],
            buf[off + 3],
            buf[off + 4],
            buf[off + 5],
            buf[off + 6],
            buf[off + 7],
        ])
    }

    fn write_hdr(resp_type: u32, fence_id: u64) -> [u8; 24] {
        let mut h = [0u8; 24];
        h[0..4].copy_from_slice(&resp_type.to_le_bytes());
        if fence_id != 0 {
            h[4..8].copy_from_slice(&1u32.to_le_bytes()); // VIRTIO_GPU_FLAG_FENCE
            h[8..16].copy_from_slice(&fence_id.to_le_bytes());
        }
        h
    }
}

fn read_scatter_byte(backing: &[(u64, u32)], dram: &Dram, mut offset: usize, dst: &mut [u8]) {
    let mut dst_off = 0usize;
    for &(addr, len) in backing {
        let seg_len = len as usize;
        if offset >= seg_len {
            offset -= seg_len;
            continue;
        }
        let avail = (seg_len - offset).min(dst.len() - dst_off);
        if let Some(slice) = dram.read_slice(addr.wrapping_add(offset as u64), avail) {
            dst[dst_off..dst_off + avail].copy_from_slice(slice);
        }
        dst_off += avail;
        offset = 0;
        if dst_off >= dst.len() {
            break;
        }
    }
}

impl VirtioDevice for VirtioGpu {
    fn device_id(&self) -> u32 {
        VIRTIO_ID_GPU
    }

    fn num_queues(&self) -> usize {
        2 // 0: controlq, 1: cursorq
    }

    fn read_config(&self, off: usize) -> u8 {
        // struct virtio_gpu_config { u32 events_read; u32 events_clear; u32 num_scanouts; u32 num_capsets; }
        let mut cfg = [0u8; 16];
        cfg[8..12].copy_from_slice(&1u32.to_le_bytes()); // num_scanouts = 1
        *cfg.get(off).unwrap_or(&0)
    }

    fn reset(&mut self) {
        self.resources.clear();
        self.scanout_resource_id = 0;
    }

    fn process_chain(
        &mut self,
        queue_idx: usize,
        chain: DescChain,
        dram: &mut Dram,
        host: &mut dyn Rv64HostIo,
    ) -> Option<u32> {
        if queue_idx != 0 || chain.readable.len() < 24 {
            let hdr = Self::write_hdr(VIRTIO_GPU_RESP_OK_NODATA, 0);
            return Some(chain.write_response(dram, &hdr));
        }
        let cmd = Self::rd_u32(&chain.readable, 0);
        let fence_id = Self::rd_u64(&chain.readable, 8);

        match cmd {
            VIRTIO_GPU_CMD_GET_DISPLAY_INFO => {
                // 24-byte header + 16 * 24-byte display_one entries = 408 bytes.
                let mut resp = vec![0u8; 24 + 16 * 24];
                resp[0..24]
                    .copy_from_slice(&Self::write_hdr(VIRTIO_GPU_RESP_OK_DISPLAY_INFO, fence_id));
                // Scanout 0: rect(0, 0, display_width, display_height), enabled=1, flags=0.
                resp[24 + 8..24 + 12].copy_from_slice(&self.display_width.to_le_bytes());
                resp[24 + 12..24 + 16].copy_from_slice(&self.display_height.to_le_bytes());
                resp[24 + 16..24 + 20].copy_from_slice(&1u32.to_le_bytes());
                Some(chain.write_response(dram, &resp))
            }
            VIRTIO_GPU_CMD_RESOURCE_CREATE_2D => {
                let res_id = Self::rd_u32(&chain.readable, 24);
                let format = Self::rd_u32(&chain.readable, 28);
                let width = Self::rd_u32(&chain.readable, 32).min(2048);
                let height = Self::rd_u32(&chain.readable, 36).min(2048);
                let byte_len = (width as usize)
                    .saturating_mul(height as usize)
                    .saturating_mul(4);
                if res_id == 0 || byte_len == 0 || byte_len > 16 * 1024 * 1024 {
                    let hdr = Self::write_hdr(VIRTIO_GPU_RESP_ERR_UNSPEC, fence_id);
                    return Some(chain.write_response(dram, &hdr));
                }
                self.resources.insert(
                    res_id,
                    GpuResource2d {
                        width,
                        height,
                        format,
                        pixels_rgba: vec![0u8; byte_len],
                        backing: Vec::new(),
                    },
                );
                let hdr = Self::write_hdr(VIRTIO_GPU_RESP_OK_NODATA, fence_id);
                Some(chain.write_response(dram, &hdr))
            }
            VIRTIO_GPU_CMD_RESOURCE_UNREF => {
                let res_id = Self::rd_u32(&chain.readable, 24);
                self.resources.remove(&res_id);
                if self.scanout_resource_id == res_id {
                    self.scanout_resource_id = 0;
                }
                let hdr = Self::write_hdr(VIRTIO_GPU_RESP_OK_NODATA, fence_id);
                Some(chain.write_response(dram, &hdr))
            }
            VIRTIO_GPU_CMD_RESOURCE_ATTACH_BACKING => {
                let res_id = Self::rd_u32(&chain.readable, 24);
                let nr_entries = Self::rd_u32(&chain.readable, 28) as usize;
                let Some(res) = self.resources.get_mut(&res_id) else {
                    let hdr = Self::write_hdr(VIRTIO_GPU_RESP_ERR_INVALID_RESOURCE_ID, fence_id);
                    return Some(chain.write_response(dram, &hdr));
                };
                res.backing.clear();
                for i in 0..nr_entries.min(1024) {
                    let off = 32 + i * 16;
                    if off + 12 > chain.readable.len() {
                        break;
                    }
                    let addr = Self::rd_u64(&chain.readable, off);
                    let len = Self::rd_u32(&chain.readable, off + 8);
                    res.backing.push((addr, len));
                }
                let hdr = Self::write_hdr(VIRTIO_GPU_RESP_OK_NODATA, fence_id);
                Some(chain.write_response(dram, &hdr))
            }
            VIRTIO_GPU_CMD_RESOURCE_DETACH_BACKING => {
                let res_id = Self::rd_u32(&chain.readable, 24);
                if let Some(res) = self.resources.get_mut(&res_id) {
                    res.backing.clear();
                }
                let hdr = Self::write_hdr(VIRTIO_GPU_RESP_OK_NODATA, fence_id);
                Some(chain.write_response(dram, &hdr))
            }
            VIRTIO_GPU_CMD_SET_SCANOUT => {
                let _scanout_id = Self::rd_u32(&chain.readable, 40);
                let res_id = Self::rd_u32(&chain.readable, 44);
                self.scanout_resource_id = res_id;
                let hdr = Self::write_hdr(VIRTIO_GPU_RESP_OK_NODATA, fence_id);
                Some(chain.write_response(dram, &hdr))
            }
            VIRTIO_GPU_CMD_TRANSFER_TO_HOST_2D => {
                let rx = Self::rd_u32(&chain.readable, 24);
                let ry = Self::rd_u32(&chain.readable, 28);
                let rw = Self::rd_u32(&chain.readable, 32);
                let rh = Self::rd_u32(&chain.readable, 36);
                let backing_off = Self::rd_u64(&chain.readable, 40) as usize;
                let res_id = Self::rd_u32(&chain.readable, 48);
                let Some(res) = self.resources.get_mut(&res_id) else {
                    let hdr = Self::write_hdr(VIRTIO_GPU_RESP_ERR_INVALID_RESOURCE_ID, fence_id);
                    return Some(chain.write_response(dram, &hdr));
                };
                let stride = (res.width as usize) * 4;
                let copy_w = rw.min(res.width.saturating_sub(rx)) as usize;
                let copy_h = rh.min(res.height.saturating_sub(ry)) as usize;
                let is_bgr = matches!(
                    res.format,
                    VIRTIO_GPU_FORMAT_B8G8R8A8_UNORM | VIRTIO_GPU_FORMAT_B8G8R8X8_UNORM
                );
                let force_opaque = matches!(
                    res.format,
                    VIRTIO_GPU_FORMAT_B8G8R8X8_UNORM | VIRTIO_GPU_FORMAT_R8G8B8X8_UNORM
                );
                let mut row_tmp = vec![0u8; copy_w * 4];
                for dy in 0..copy_h {
                    let y = (ry as usize) + dy;
                    let src_off = backing_off + dy * stride;
                    read_scatter_byte(&res.backing, dram, src_off, &mut row_tmp);
                    if is_bgr {
                        for px in row_tmp.as_chunks_mut::<4>().0 {
                            px.swap(0, 2);
                            if force_opaque {
                                px[3] = 255;
                            }
                        }
                    } else if force_opaque {
                        for px in row_tmp.as_chunks_mut::<4>().0 {
                            px[3] = 255;
                        }
                    }
                    let dst_off = y * stride + (rx as usize) * 4;
                    res.pixels_rgba[dst_off..dst_off + copy_w * 4].copy_from_slice(&row_tmp);
                }
                let hdr = Self::write_hdr(VIRTIO_GPU_RESP_OK_NODATA, fence_id);
                Some(chain.write_response(dram, &hdr))
            }
            VIRTIO_GPU_CMD_RESOURCE_FLUSH => {
                let rx = Self::rd_u32(&chain.readable, 24);
                let ry = Self::rd_u32(&chain.readable, 28);
                let rw = Self::rd_u32(&chain.readable, 32);
                let rh = Self::rd_u32(&chain.readable, 36);
                let res_id = Self::rd_u32(&chain.readable, 40);
                let Some(res) = self.resources.get(&res_id) else {
                    let hdr = Self::write_hdr(VIRTIO_GPU_RESP_ERR_INVALID_RESOURCE_ID, fence_id);
                    return Some(chain.write_response(dram, &hdr));
                };
                if res_id == self.scanout_resource_id {
                    let scanout = GpuScanout {
                        width: res.width,
                        height: res.height,
                        rgba: res.pixels_rgba.clone(),
                    };
                    let dirty = DirtyRect {
                        x: rx.min(res.width),
                        y: ry.min(res.height),
                        width: rw.min(res.width.saturating_sub(rx)),
                        height: rh.min(res.height.saturating_sub(ry)),
                    };
                    host.gpu_present(&scanout, dirty);
                }
                let hdr = Self::write_hdr(VIRTIO_GPU_RESP_OK_NODATA, fence_id);
                Some(chain.write_response(dram, &hdr))
            }
            _ => {
                let hdr = Self::write_hdr(VIRTIO_GPU_RESP_OK_NODATA, fence_id);
                Some(chain.write_response(dram, &hdr))
            }
        }
    }
}
