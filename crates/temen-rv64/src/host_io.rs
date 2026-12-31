//! Personality-agnostic host-I/O seam (`Rv64HostIo`) for the 6 VirtIO/MMIO devices plus UART.
//!
//! Both Temen's standalone playground guest (native/browser) and downstream consumers (such as
//! Unir) implement this single trait to bind `virtio-gpu`, `virtio-input`, `virtio-9p`,
//! `virtio-net`, `virtio-rng`, `goldfish-rtc`, and UART without duplicating any RV64GC or VirtIO
//! logic (Invariant 15).

use alloc::collections::{BTreeMap, VecDeque};
use alloc::string::String;
use alloc::vec::Vec;

/// Dirty rectangle reported by `virtio-gpu` `RESOURCE_FLUSH`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DirtyRect {
    pub x: u32,
    pub y: u32,
    pub width: u32,
    pub height: u32,
}

/// Presented 2D scanout framebuffer (RGBA8888 / BGRX8888 normalized to RGBA8888).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GpuScanout {
    pub width: u32,
    pub height: u32,
    /// `width * height * 4` RGBA8888 pixels.
    pub rgba: Vec<u8>,
}

/// Linux `input_event` tuple delivered over `virtio-input` (keyboard + `EV_ABS` tablet pointer).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct InputEvent {
    /// Event type (`EV_SYN = 0`, `EV_KEY = 1`, `EV_ABS = 3`).
    pub event_type: u16,
    /// Linux keycode (`KEY_*`), button (`BTN_LEFT = 0x110`), or axis (`ABS_X = 0`, `ABS_Y = 1`).
    pub code: u16,
    /// Key state (`0`/`1`/`2`) or absolute tablet coordinate (`0..=32767`).
    pub value: u32,
}

impl InputEvent {
    pub const EV_SYN: u16 = 0x00;
    pub const EV_KEY: u16 = 0x01;
    pub const EV_ABS: u16 = 0x03;

    pub const SYN_REPORT: u16 = 0x00;
    pub const ABS_X: u16 = 0x00;
    pub const ABS_Y: u16 = 0x01;
    pub const BTN_LEFT: u16 = 0x110;
    pub const BTN_RIGHT: u16 = 0x111;

    pub const fn syn() -> Self {
        Self {
            event_type: Self::EV_SYN,
            code: Self::SYN_REPORT,
            value: 0,
        }
    }

    pub const fn key(code: u16, pressed: bool) -> Self {
        Self {
            event_type: Self::EV_KEY,
            code,
            value: if pressed { 1 } else { 0 },
        }
    }

    pub const fn abs_x(x_0_32767: u32) -> Self {
        Self {
            event_type: Self::EV_ABS,
            code: Self::ABS_X,
            value: x_0_32767,
        }
    }

    pub const fn abs_y(y_0_32767: u32) -> Self {
        Self {
            event_type: Self::EV_ABS,
            code: Self::ABS_Y,
            value: y_0_32767,
        }
    }
}

/// File metadata returned by the 9P2000.L host filesystem seam (`cache=none`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Fs9pStat {
    /// Synthetic stable inode number (`qid.path`).
    pub ino: u64,
    /// POSIX mode (`S_IFDIR | 0o755` or `S_IFREG | 0o644`).
    pub mode: u32,
    /// File length in bytes (`0` for directories).
    pub size: u64,
}

impl Fs9pStat {
    pub const S_IFDIR: u32 = 0o040_000;
    pub const S_IFREG: u32 = 0o100_000;

    pub fn is_dir(&self) -> bool {
        (self.mode & 0o170_000) == Self::S_IFDIR
    }
}

/// Directory entry returned by `Rv64HostIo::fs9p_readdir`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Fs9pDirEntry {
    pub name: String,
    pub ino: u64,
    pub is_dir: bool,
}

/// Standard POSIX errno codes returned by 9P2000.L (`Rlerror`).
pub const EPERM: u32 = 1;
pub const ENOENT: u32 = 2;
pub const EIO: u32 = 5;
pub const EACCES: u32 = 13;
pub const EEXIST: u32 = 17;
pub const ENOTDIR: u32 = 20;
pub const EISDIR: u32 = 21;
pub const EINVAL: u32 = 22;
pub const ENOSYS: u32 = 38;

/// Personality-agnostic host-I/O seam connecting the 6 VirtIO/MMIO devices (+ UART) to any host.
pub trait Rv64HostIo {
    /// 1. `virtio-gpu`: present a 2D scanout frame with its dirty rectangle.
    fn gpu_present(&mut self, _scanout: &GpuScanout, _dirty: DirtyRect) {}

    /// 2. `virtio-input`: poll the next queued keyboard or `EV_ABS` absolute pointer event.
    fn poll_input(&mut self) -> Option<InputEvent> {
        None
    }

    /// 3a. `virtio-9p`: stat a clean relative path (`""` is the mount root).
    fn fs9p_stat(&mut self, _rel_path: &str) -> Result<Fs9pStat, u32> {
        Err(ENOENT)
    }

    /// 3b. `virtio-9p`: list entries inside a directory (`""` is the mount root).
    fn fs9p_readdir(&mut self, _rel_dir: &str) -> Result<Vec<Fs9pDirEntry>, u32> {
        Err(ENOENT)
    }

    /// 3c. `virtio-9p`: read up to `count` bytes from `rel_path` at `offset` (`cache=none`).
    fn fs9p_read(&mut self, _rel_path: &str, _offset: u64, _count: u32) -> Result<Vec<u8>, u32> {
        Err(ENOENT)
    }

    /// 3d. `virtio-9p`: write `data` into `rel_path` at `offset` (creating if needed, `cache=none`).
    fn fs9p_write(&mut self, _rel_path: &str, _offset: u64, _data: &[u8]) -> Result<u32, u32> {
        Err(EACCES)
    }

    /// 3e. `virtio-9p`: create an empty regular file or directory at `rel_path`.
    fn fs9p_create(&mut self, _rel_path: &str, _is_dir: bool) -> Result<Fs9pStat, u32> {
        Err(EACCES)
    }

    /// 3f. `virtio-9p`: truncate `rel_path` to `new_size` bytes.
    fn fs9p_truncate(&mut self, _rel_path: &str, _new_size: u64) -> Result<(), u32> {
        Err(EACCES)
    }

    /// 3g. `virtio-9p`: unlink a file at `rel_path`.
    fn fs9p_unlink(&mut self, _rel_path: &str) -> Result<(), u32> {
        Err(EACCES)
    }

    /// 4a. `virtio-net`: transmit one raw Ethernet frame emitted by the guest kernel.
    fn net_tx(&mut self, _eth_frame: &[u8]) {}

    /// 4b. `virtio-net`: poll the next inbound raw Ethernet frame destined for the guest kernel.
    fn net_rx(&mut self) -> Option<Vec<u8>> {
        None
    }

    /// 5. `virtio-rng`: fill `dst` with cryptographic entropy from the host `Random` capability.
    fn fill_random(&mut self, dst: &mut [u8]) {
        // Fallback deterministic PRNG if host does not grant `Random`.
        for (i, b) in dst.iter_mut().enumerate() {
            *b = ((i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 56) as u8;
        }
    }

    /// 6. `goldfish-rtc`: wall-clock UNIX nanoseconds read ONCE at boot to seed the RTC (for TLS
    ///    certificate validation); subsequent ticks advance strictly by virtual running time.
    fn wall_clock_ns(&mut self) -> u64 {
        1_735_689_600_000_000_000 // 2025-01-01T00:00:00Z default
    }

    /// UART / SBI legacy console write.
    fn console_write(&mut self, _bytes: &[u8]) {}

    /// UART / SBI legacy console read (non-blocking).
    fn console_read(&mut self) -> Option<u8> {
        None
    }
}

/// No-op host I/O backend useful for headless ISA tests (`riscv-tests`).
#[derive(Default)]
pub struct NullHostIo;

impl Rv64HostIo for NullHostIo {}

/// Deterministic in-memory `Rv64HostIo` implementation for tests and self-contained demos.
pub struct MemHostIo {
    pub console_out: Vec<u8>,
    pub console_in: VecDeque<u8>,
    pub input_events: VecDeque<InputEvent>,
    pub last_scanout: Option<(GpuScanout, DirtyRect)>,
    pub present_count: u64,
    pub files: BTreeMap<String, Vec<u8>>,
    pub net_tx_frames: Vec<Vec<u8>>,
    pub net_rx_frames: VecDeque<Vec<u8>>,
    pub rng_state: u64,
    pub boot_wall_ns: u64,
}

impl Default for MemHostIo {
    fn default() -> Self {
        Self {
            console_out: Vec::new(),
            console_in: VecDeque::new(),
            input_events: VecDeque::new(),
            last_scanout: None,
            present_count: 0,
            files: BTreeMap::new(),
            net_tx_frames: Vec::new(),
            net_rx_frames: VecDeque::new(),
            rng_state: 0x243F_6A88_85A3_08D3,
            boot_wall_ns: 1_735_689_600_000_000_000,
        }
    }
}

fn hash_ino(path: &str) -> u64 {
    if path.is_empty() {
        return 1;
    }
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for b in path.as_bytes() {
        h ^= u64::from(*b);
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h.max(2)
}

impl Rv64HostIo for MemHostIo {
    fn gpu_present(&mut self, scanout: &GpuScanout, dirty: DirtyRect) {
        self.last_scanout = Some((scanout.clone(), dirty));
        self.present_count += 1;
    }

    fn poll_input(&mut self) -> Option<InputEvent> {
        self.input_events.pop_front()
    }

    fn fs9p_stat(&mut self, rel_path: &str) -> Result<Fs9pStat, u32> {
        let norm = rel_path.trim_matches('/');
        if norm.is_empty() {
            return Ok(Fs9pStat {
                ino: 1,
                mode: Fs9pStat::S_IFDIR | 0o755,
                size: 0,
            });
        }
        if let Some(data) = self.files.get(norm) {
            return Ok(Fs9pStat {
                ino: hash_ino(norm),
                mode: Fs9pStat::S_IFREG | 0o644,
                size: data.len() as u64,
            });
        }
        let prefix = alloc::format!("{norm}/");
        if self.files.keys().any(|k| k.starts_with(&prefix)) {
            return Ok(Fs9pStat {
                ino: hash_ino(norm),
                mode: Fs9pStat::S_IFDIR | 0o755,
                size: 0,
            });
        }
        Err(ENOENT)
    }

    fn fs9p_readdir(&mut self, rel_dir: &str) -> Result<Vec<Fs9pDirEntry>, u32> {
        let norm = rel_dir.trim_matches('/');
        let prefix = if norm.is_empty() {
            String::new()
        } else {
            alloc::format!("{norm}/")
        };
        let mut seen = BTreeMap::<String, bool>::new();
        for key in self.files.keys() {
            if let Some(rest) = key.strip_prefix(&prefix) {
                if let Some((head, _)) = rest.split_once('/') {
                    seen.entry(String::from(head)).or_insert(true);
                } else if !rest.is_empty() {
                    seen.entry(String::from(rest)).or_insert(false);
                }
            }
        }
        Ok(seen
            .into_iter()
            .map(|(name, is_dir)| {
                let full = if norm.is_empty() {
                    name.clone()
                } else {
                    alloc::format!("{norm}/{name}")
                };
                Fs9pDirEntry {
                    ino: hash_ino(&full),
                    name,
                    is_dir,
                }
            })
            .collect())
    }

    fn fs9p_read(&mut self, rel_path: &str, offset: u64, count: u32) -> Result<Vec<u8>, u32> {
        let norm = rel_path.trim_matches('/');
        let data = self.files.get(norm).ok_or(ENOENT)?;
        let start = (offset as usize).min(data.len());
        let end = start.saturating_add(count as usize).min(data.len());
        Ok(data[start..end].to_vec())
    }

    fn fs9p_write(&mut self, rel_path: &str, offset: u64, data: &[u8]) -> Result<u32, u32> {
        let norm = rel_path.trim_matches('/');
        if norm.is_empty() {
            return Err(EISDIR);
        }
        let entry = self.files.entry(String::from(norm)).or_default();
        let start = offset as usize;
        let end = start.saturating_add(data.len());
        if entry.len() < end {
            entry.resize(end, 0);
        }
        entry[start..end].copy_from_slice(data);
        Ok(data.len() as u32)
    }

    fn fs9p_create(&mut self, rel_path: &str, is_dir: bool) -> Result<Fs9pStat, u32> {
        let norm = rel_path.trim_matches('/');
        if norm.is_empty() {
            return Err(EEXIST);
        }
        if is_dir {
            return Ok(Fs9pStat {
                ino: hash_ino(norm),
                mode: Fs9pStat::S_IFDIR | 0o755,
                size: 0,
            });
        }
        self.files.entry(String::from(norm)).or_default();
        Ok(Fs9pStat {
            ino: hash_ino(norm),
            mode: Fs9pStat::S_IFREG | 0o644,
            size: self.files.get(norm).map_or(0, Vec::len) as u64,
        })
    }

    fn fs9p_truncate(&mut self, rel_path: &str, new_size: u64) -> Result<(), u32> {
        let norm = rel_path.trim_matches('/');
        let entry = self.files.get_mut(norm).ok_or(ENOENT)?;
        entry.resize(new_size as usize, 0);
        Ok(())
    }

    fn fs9p_unlink(&mut self, rel_path: &str) -> Result<(), u32> {
        let norm = rel_path.trim_matches('/');
        self.files.remove(norm).map(|_| ()).ok_or(ENOENT)
    }

    fn net_tx(&mut self, eth_frame: &[u8]) {
        self.net_tx_frames.push(eth_frame.to_vec());
    }

    fn net_rx(&mut self) -> Option<Vec<u8>> {
        self.net_rx_frames.pop_front()
    }

    fn fill_random(&mut self, dst: &mut [u8]) {
        for b in dst.iter_mut() {
            // SplitMix64 deterministic stream.
            self.rng_state = self.rng_state.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = self.rng_state;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            *b = ((z ^ (z >> 31)) & 0xff) as u8;
        }
    }

    fn wall_clock_ns(&mut self) -> u64 {
        self.boot_wall_ns
    }

    fn console_write(&mut self, bytes: &[u8]) {
        self.console_out.extend_from_slice(bytes);
    }

    fn console_read(&mut self) -> Option<u8> {
        self.console_in.pop_front()
    }
}
