//! Flat guest DRAM backing (`DRAM_BASE = 0x8000_0000`, default 64 MiB).

use alloc::vec;
use alloc::vec::Vec;

use crate::exception::Exception;

/// Physical base address of guest DRAM (QEMU `virt` / Linux standard).
pub const DRAM_BASE: u64 = 0x8000_0000;
/// Default guest DRAM capacity (64 MiB, per `#3549`).
pub const DEFAULT_DRAM_SIZE: usize = 64 * 1024 * 1024;

/// Contiguous byte-addressed guest DRAM.
pub struct Dram {
    bytes: Vec<u8>,
}

impl Dram {
    /// Allocates zeroed guest DRAM of `size` bytes.
    pub fn new(size: usize) -> Self {
        Self {
            bytes: vec![0u8; size],
        }
    }

    /// Total capacity in bytes.
    pub fn size(&self) -> u64 {
        self.bytes.len() as u64
    }

    /// Immutable view of DRAM bytes.
    pub fn as_slice(&self) -> &[u8] {
        &self.bytes
    }

    /// Mutable view of DRAM bytes.
    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        &mut self.bytes
    }

    /// Loads `data` into DRAM starting at `offset` (relative to `DRAM_BASE`).
    pub fn load_at(&mut self, offset: usize, data: &[u8]) -> Result<(), Exception> {
        let end = offset
            .checked_add(data.len())
            .ok_or(Exception::StoreAMOAccessFault)?;
        if end > self.bytes.len() {
            return Err(Exception::StoreAMOAccessFault);
        }
        self.bytes[offset..end].copy_from_slice(data);
        Ok(())
    }

    /// Reads `size` bits (`8`, `16`, `32`, `64`) little-endian from physical address `addr`.
    #[inline]
    pub fn read(&self, addr: u64, size: u8) -> Result<u64, Exception> {
        let off = addr
            .checked_sub(DRAM_BASE)
            .ok_or(Exception::LoadAccessFault)? as usize;
        match size {
            8 => self
                .bytes
                .get(off)
                .map(|&b| u64::from(b))
                .ok_or(Exception::LoadAccessFault),
            16 => {
                let s = self
                    .bytes
                    .get(off..off + 2)
                    .ok_or(Exception::LoadAccessFault)?;
                Ok(u64::from(u16::from_le_bytes([s[0], s[1]])))
            }
            32 => {
                let s = self
                    .bytes
                    .get(off..off + 4)
                    .ok_or(Exception::LoadAccessFault)?;
                Ok(u64::from(u32::from_le_bytes([s[0], s[1], s[2], s[3]])))
            }
            64 => {
                let s = self
                    .bytes
                    .get(off..off + 8)
                    .ok_or(Exception::LoadAccessFault)?;
                Ok(u64::from_le_bytes([
                    s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7],
                ]))
            }
            _ => Err(Exception::LoadAccessFault),
        }
    }

    /// Writes `size` bits (`8`, `16`, `32`, `64`) little-endian to physical address `addr`.
    #[inline]
    pub fn write(&mut self, addr: u64, value: u64, size: u8) -> Result<(), Exception> {
        let off = addr
            .checked_sub(DRAM_BASE)
            .ok_or(Exception::StoreAMOAccessFault)? as usize;
        match size {
            8 => {
                let slot = self
                    .bytes
                    .get_mut(off)
                    .ok_or(Exception::StoreAMOAccessFault)?;
                *slot = value as u8;
                Ok(())
            }
            16 => {
                let s = self
                    .bytes
                    .get_mut(off..off + 2)
                    .ok_or(Exception::StoreAMOAccessFault)?;
                s.copy_from_slice(&(value as u16).to_le_bytes());
                Ok(())
            }
            32 => {
                let s = self
                    .bytes
                    .get_mut(off..off + 4)
                    .ok_or(Exception::StoreAMOAccessFault)?;
                s.copy_from_slice(&(value as u32).to_le_bytes());
                Ok(())
            }
            64 => {
                let s = self
                    .bytes
                    .get_mut(off..off + 8)
                    .ok_or(Exception::StoreAMOAccessFault)?;
                s.copy_from_slice(&value.to_le_bytes());
                Ok(())
            }
            _ => Err(Exception::StoreAMOAccessFault),
        }
    }

    /// Reads a physical DMA byte slice `[paddr .. paddr + len]` for VirtIO descriptors.
    pub fn read_slice(&self, paddr: u64, len: usize) -> Option<&[u8]> {
        let off = paddr.checked_sub(DRAM_BASE)? as usize;
        let end = off.checked_add(len)?;
        self.bytes.get(off..end)
    }

    /// Writes `src` into physical DMA range `[paddr .. paddr + src.len()]` for VirtIO descriptors.
    pub fn write_slice(&mut self, paddr: u64, src: &[u8]) -> bool {
        let Some(off) = paddr.checked_sub(DRAM_BASE).map(|v| v as usize) else {
            return false;
        };
        let Some(end) = off.checked_add(src.len()) else {
            return false;
        };
        if let Some(dst) = self.bytes.get_mut(off..end) {
            dst.copy_from_slice(src);
            true
        } else {
            false
        }
    }
}
