//! Personality-agnostic Temen reactor guest (`linux_rv64.temen`, `#3549`).
//!
//! Wraps [`temen_rv64::Machine`] onto Temen's standard playground capabilities (`display`,
//! `keyboard`, `mouse`, `fs`, `clock`, `stdout`), exporting `main` and `tick` so the exact same
//! compiled `.temen` module runs natively (Cranelift / Bytecode) and in the browser (`WasmJit` /
//! `Bytecode`) with live canonical `v66` freeze/thaw support.

#![no_std]

extern crate alloc;

use alloc::boxed::Box;
use alloc::collections::VecDeque;
use alloc::string::String;
use alloc::sync::Arc;
use alloc::vec::Vec;
use core::alloc::{GlobalAlloc, Layout};
use core::panic::PanicInfo;

use temen_rv64::host_io::{DirtyRect, EACCES, ENOENT, Fs9pStat, GpuScanout, InputEvent, Rv64HostIo};
use temen_rv64::micro_guest::build_rv64_demo_kernel;
use temen_rv64::{Machine, MachineConfig, StepOutcome};

extern "C" {
    fn malloc(size: usize) -> *mut u8;
    fn free(ptr: *mut u8);
    fn realloc(ptr: *mut u8, size: usize) -> *mut u8;
    fn write(fd: i32, buf: *const u8, n: usize) -> isize;
    fn __vm_cap_resolve(name: *const u8, len: isize) -> i32;
    fn __vm_host_call(h: i32, op: i32, a: isize, b: isize, c: isize, d: isize) -> isize;
    fn __vm_region_len(r: i32) -> isize;
    fn __vm_region_map_any(r: i32, off: isize, len: isize, prot: i32, repeat: i32) -> isize;
    fn __temen_op__fs__open(path_off: i64, path_len: i64, flags: i64) -> i64;
    fn __temen_op__fs__read(fd: i64, buf_off: i64, len: i64) -> i64;
    fn __temen_op__fs__close(fd: i64) -> i64;
}

#[no_mangle]
pub static __temen_iface__fs: [u8; 93] =
    *b"fs { open: (i64, i64, i64) -> (i64); read: (i64, i64, i64) -> (i64); close: (i64) -> (i64) }\0";

struct MallocAlloc;

unsafe impl GlobalAlloc for MallocAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if layout.size() == 0 {
            return layout.align() as *mut u8;
        }
        // Over-allocate slightly when align > 16 is requested (rare in temen-rv64).
        let align = layout.align().max(16);
        let raw = malloc(layout.size() + align);
        if raw.is_null() {
            return core::ptr::null_mut();
        }
        let base = raw as usize;
        let aligned = (base + align) & !(align - 1);
        *((aligned - core::mem::size_of::<usize>()) as *mut usize) = base;
        aligned as *mut u8
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        if layout.size() == 0 || ptr.is_null() {
            return;
        }
        let raw = *((ptr as usize - core::mem::size_of::<usize>()) as *const usize) as *mut u8;
        free(raw);
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        if layout.align() <= 16 && layout.size() > 0 && new_size > 0 {
            let raw_old =
                *((ptr as usize - core::mem::size_of::<usize>()) as *const usize) as *mut u8;
            let align = 16usize;
            let raw_new = realloc(raw_old, new_size + align);
            if raw_new.is_null() {
                return core::ptr::null_mut();
            }
            let base = raw_new as usize;
            let aligned = (base + align) & !(align - 1);
            *((aligned - core::mem::size_of::<usize>()) as *mut usize) = base;
            return aligned as *mut u8;
        }
        let new_layout = Layout::from_size_align_unchecked(new_size, layout.align());
        let new_ptr = self.alloc(new_layout);
        if !new_ptr.is_null() {
            core::ptr::copy_nonoverlapping(ptr, new_ptr, layout.size().min(new_size));
            self.dealloc(ptr, layout);
        }
        new_ptr
    }
}

#[global_allocator]
static ALLOC: MallocAlloc = MallocAlloc;

#[panic_handler]
fn panic(_info: &PanicInfo) -> ! {
    loop {}
}

struct TemenCapHost {
    disp: i32,
    kbd: i32,
    mouse: i32,
    fs_msg_base: *mut u8,
    fs_msg_cap: usize,
    rng_state: u64,
    boot_wall_ns: u64,
    pending_input: VecDeque<InputEvent>,
    display_w: u32,
    display_h: u32,
}

impl TemenCapHost {
    fn resolve() -> Self {
        let cap = |s: &str| unsafe { __vm_cap_resolve(s.as_ptr(), s.len() as isize) };
        let disp = cap("display");
        let kbd = cap("keyboard");
        let mouse = cap("mouse");
        let fs_msg = cap("fs.msg");
        let (fs_msg_base, fs_msg_cap) = if fs_msg >= 0 {
            let cap_len = unsafe { __vm_region_len(fs_msg) };
            let base = if cap_len > 0 {
                unsafe { __vm_region_map_any(fs_msg, 0, cap_len, 3, 1) }
            } else {
                -1
            };
            if base >= 0 {
                (base as *mut u8, cap_len as usize)
            } else {
                (core::ptr::null_mut(), 0)
            }
        } else {
            (core::ptr::null_mut(), 0)
        };
        let clock = cap("clock");
        let boot_wall_ns = if clock >= 0 {
            let v = unsafe { __vm_host_call(clock, 0, 0, 0, 0, 0) };
            if v > 0 {
                v as u64
            } else {
                1_735_689_600_000_000_000
            }
        } else {
            1_735_689_600_000_000_000
        };
        Self {
            disp,
            kbd,
            mouse,
            fs_msg_base,
            fs_msg_cap,
            rng_state: 0x243F_6A88_85A3_08D3 ^ boot_wall_ns,
            boot_wall_ns,
            pending_input: VecDeque::new(),
            display_w: 160,
            display_h: 120,
        }
    }

    fn read_fs_file(&self, name: &str, max_bytes: usize) -> Option<Vec<u8>> {
        if self.fs_msg_base.is_null() || name.len() > self.fs_msg_cap {
            return None;
        }
        unsafe {
            core::ptr::copy_nonoverlapping(name.as_ptr(), self.fs_msg_base, name.len());
        }
        let fd = unsafe { __temen_op__fs__open(0, name.len() as i64, 1) };
        if fd < 0 {
            return None;
        }
        let mut out = Vec::new();
        while out.len() < max_bytes {
            let want = self.fs_msg_cap.min(max_bytes - out.len());
            let n = unsafe { __temen_op__fs__read(fd, 0, want as i64) };
            if n <= 0 {
                break;
            }
            let chunk = unsafe { core::slice::from_raw_parts(self.fs_msg_base, n as usize) };
            out.extend_from_slice(chunk);
        }
        unsafe {
            __temen_op__fs__close(fd);
        }
        Some(out)
    }

    fn drain_temen_input(&mut self) {
        if self.kbd >= 0 {
            for _ in 0..32 {
                let e = unsafe { __vm_host_call(self.kbd, 0, 0, 0, 0, 0) };
                if e < 0 {
                    break;
                }
                let code = (e & 0xffff) as u16;
                let pressed = ((e >> 16) & 1) != 0;
                self.pending_input.push_back(InputEvent::key(code, pressed));
                self.pending_input.push_back(InputEvent::syn());
            }
        }
        if self.mouse >= 0 {
            let w = self.display_w.max(1);
            let h = self.display_h.max(1);
            for _ in 0..32 {
                let e = unsafe { __vm_host_call(self.mouse, 0, 0, 0, 0, 0) };
                if e < 0 {
                    break;
                }
                let kind = ((e as u64) >> 32) as u32;
                let payload = (e & 0xffff_ffff) as u32;
                if kind == 0 {
                    let buttons = (payload >> 24) & 0xff;
                    let x = (payload >> 12) & 0xfff;
                    let y = payload & 0xfff;
                    let abs_x = (x.min(w) * 32767) / w;
                    let abs_y = (y.min(h) * 32767) / h;
                    self.pending_input.push_back(InputEvent::abs_x(abs_x));
                    self.pending_input.push_back(InputEvent::abs_y(abs_y));
                    self.pending_input
                        .push_back(InputEvent::key(InputEvent::BTN_LEFT, (buttons & 1) != 0));
                    self.pending_input.push_back(InputEvent::syn());
                }
            }
        }
    }
}

impl Rv64HostIo for TemenCapHost {
    fn gpu_present(&mut self, scanout: &GpuScanout, _dirty: DirtyRect) {
        if self.disp >= 0 && !scanout.rgba.is_empty() {
            unsafe {
                __vm_host_call(
                    self.disp,
                    0,
                    scanout.rgba.as_ptr() as isize,
                    scanout.width as isize,
                    scanout.height as isize,
                    0,
                );
            }
        }
    }

    fn poll_input(&mut self) -> Option<InputEvent> {
        self.pending_input.pop_front()
    }

    fn fs9p_stat(&mut self, rel_path: &str) -> Result<Fs9pStat, u32> {
        if rel_path.is_empty() {
            return Ok(Fs9pStat {
                ino: 1,
                mode: Fs9pStat::S_IFDIR | 0o755,
                size: 0,
            });
        }
        let data = self.read_fs_file(rel_path, 4 * 1024 * 1024).ok_or(ENOENT)?;
        Ok(Fs9pStat {
            ino: 2,
            mode: Fs9pStat::S_IFREG | 0o644,
            size: data.len() as u64,
        })
    }

    fn fs9p_read(&mut self, rel_path: &str, offset: u64, count: u32) -> Result<Vec<u8>, u32> {
        let data = self.read_fs_file(rel_path, 4 * 1024 * 1024).ok_or(ENOENT)?;
        let start = (offset as usize).min(data.len());
        let end = start.saturating_add(count as usize).min(data.len());
        Ok(data[start..end].to_vec())
    }

    fn fs9p_write(&mut self, _rel_path: &str, _offset: u64, _data: &[u8]) -> Result<u32, u32> {
        Err(EACCES)
    }

    fn fill_random(&mut self, dst: &mut [u8]) {
        for b in dst.iter_mut() {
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
        let mut off = 0;
        while off < bytes.len() {
            let n = unsafe { write(1, bytes[off..].as_ptr(), bytes.len() - off) };
            if n <= 0 {
                break;
            }
            off += n as usize;
        }
    }
}

struct GuestState {
    host: TemenCapHost,
    machine: Machine,
}

static mut STATE: *mut GuestState = core::ptr::null_mut();

#[no_mangle]
pub extern "C" fn main() -> i32 {
    let mut host = TemenCapHost::resolve();
    let external_kernel = host.read_fs_file("Image", 16 * 1024 * 1024);
    let external_rootfs = host
        .read_fs_file("rootfs.squashfs", 32 * 1024 * 1024)
        .unwrap_or_default();

    let (dram_size, display_w, display_h, kernel) = if let Some(k) = external_kernel {
        (64 * 1024 * 1024, 640, 480, k)
    } else {
        (8 * 1024 * 1024, 160, 120, build_rv64_demo_kernel(160, 120))
    };
    host.display_w = display_w;
    host.display_h = display_h;

    let cfg = MachineConfig {
        dram_size,
        display_width: display_w,
        display_height: display_h,
        mount_tag: String::from("host"),
        bootargs: String::from("console=ttyS0 root=/dev/vda ro rootfstype=squashfs quiet"),
    };
    let mut machine = Machine::new(cfg, host.wall_clock_ns(), Arc::from(external_rootfs));
    if machine
        .load_linux_image(&kernel, "console=ttyS0 root=/dev/vda ro rootfstype=squashfs quiet")
        .is_err()
    {
        return 1;
    }
    // Boot & paint first frame synchronously during `main`.
    let _ = machine.step_budget(&mut host, 250_000);

    let boxed = Box::new(GuestState { host, machine });
    unsafe {
        STATE = Box::into_raw(boxed);
    }
    0
}

#[no_mangle]
pub extern "C" fn tick() -> i32 {
    let state = unsafe {
        if STATE.is_null() {
            return 1;
        }
        &mut *STATE
    };
    state.host.drain_temen_input();
    match state.machine.step_budget(&mut state.host, 250_000) {
        StepOutcome::Running { .. } => 0,
        StepOutcome::Shutdown(_) => 0,
        StepOutcome::FatalTrap => 2,
    }
}
