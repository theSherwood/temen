//! OS-backed §13 `SharedRegion` storage (`#3191` / `#3187`).
//!
//! Encapsulates platform shared-memory objects so `temen-kernel` and `temen-runtime` remain
//! `#![forbid(unsafe_code)]`:
//! - **Unix:** anonymous `memfd_create` (Linux/Android) or immediately-unlinked `shm_open`
//!   (macOS/BSD), sized to whole host pages and mapped `MAP_SHARED` into the host for software
//!   accesses and hardware atomics, while exposing `os_fd()` for hardware `MAP_SHARED | MAP_FIXED`
//!   aliasing into `GuestWindow`.
//! - **Windows:** anonymous `CreateFileMappingW(INVALID_HANDLE_VALUE, ...)` pagefile section sized
//!   to whole allocation granules (64 KiB) and mapped into the host via `MapViewOfFile`, while
//!   exposing `os_section()` for hardware `MapViewOfFile3(MEM_REPLACE_PLACEHOLDER)` aliasing.
//! - **Wasm / other:** safe [`crate::Region`] backing (no OS fd/section).

use crate::RmwOp;

/// Host virtual-memory page size (bytes, power of two).
#[inline]
pub fn host_page_size() -> u64 {
    #[cfg(unix)]
    {
        use std::sync::atomic::{AtomicU64, Ordering};
        static CACHED: AtomicU64 = AtomicU64::new(0);
        let v = CACHED.load(Ordering::Relaxed);
        if v != 0 {
            return v;
        }
        // SAFETY: `sysconf(_SC_PAGESIZE)` reads a process-constant OS parameter.
        let p = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
        let p = if p > 0 && (p as u64).is_power_of_two() {
            p as u64
        } else {
            4096
        };
        CACHED.store(p, Ordering::Relaxed);
        p
    }
    #[cfg(windows)]
    {
        use std::sync::atomic::{AtomicU64, Ordering};
        static CACHED: AtomicU64 = AtomicU64::new(0);
        let v = CACHED.load(Ordering::Relaxed);
        if v != 0 {
            return v;
        }
        // SAFETY: `GetSystemInfo` writes a POD `SYSTEM_INFO` struct.
        let p = unsafe {
            let mut info: windows_sys::Win32::System::SystemInformation::SYSTEM_INFO =
                core::mem::zeroed();
            windows_sys::Win32::System::SystemInformation::GetSystemInfo(&mut info);
            let ps = u64::from(info.dwPageSize);
            if ps > 0 && ps.is_power_of_two() {
                ps
            } else {
                4096
            }
        };
        CACHED.store(p, Ordering::Relaxed);
        p
    }
    #[cfg(not(any(unix, windows)))]
    {
        // 4 KiB preserves compatibility with existing wasm32 fixtures and guests (e.g. `data ro`
        // placed 6 KiB from RW scratch), matches `POWERBOX_NULL_GUARD = 16384` (4 pages), and
        // carves cleanly as 16 frames per 64 KiB wasm `memory.grow` slab with 12 free PTE bits.
        4096
    }
}

/// Host shared-region mapping granularity (bytes, power of two): equals [`host_page_size`] on
/// Unix/wasm, and `dwAllocationGranularity` (64 KiB) on Windows (`MapViewOfFile3` requirement).
#[inline]
pub fn host_region_granularity() -> u64 {
    #[cfg(windows)]
    {
        use std::sync::atomic::{AtomicU64, Ordering};
        static CACHED: AtomicU64 = AtomicU64::new(0);
        let v = CACHED.load(Ordering::Relaxed);
        if v != 0 {
            return v;
        }
        // SAFETY: `GetSystemInfo` writes a POD `SYSTEM_INFO` struct.
        let g = unsafe {
            let mut info: windows_sys::Win32::System::SystemInformation::SYSTEM_INFO =
                core::mem::zeroed();
            windows_sys::Win32::System::SystemInformation::GetSystemInfo(&mut info);
            let ag = u64::from(info.dwAllocationGranularity);
            if ag > 0 && ag.is_power_of_two() {
                ag
            } else {
                65536
            }
        };
        CACHED.store(g, Ordering::Relaxed);
        g
    }
    #[cfg(not(windows))]
    {
        host_page_size()
    }
}

/// Hardware-atomic helper on a host `MAP_SHARED` / `MapViewOfFile` pointer covering `[0, len)`.
///
/// # Safety
/// `ptr` must be page-aligned and point to a readable/writable mapping of at least `len` bytes
/// for the duration of the call.
#[cfg(all(any(unix, windows), not(miri)))]
unsafe fn ptr_atomic_load(ptr: *mut u8, len: usize, off: u64, width: u32) -> u64 {
    use core::sync::atomic::{AtomicU16, AtomicU32, AtomicU64, AtomicU8, Ordering::SeqCst};
    let (off, w) = (off as usize, width as usize);
    if !matches!(w, 1 | 2 | 4 | 8)
        || !off.is_multiple_of(w)
        || off.checked_add(w).is_none_or(|e| e > len)
    {
        return 0;
    }
    // SAFETY: bounds and alignment checked above.
    let p = unsafe { ptr.add(off) };
    match w {
        1 => u64::from(unsafe { AtomicU8::from_ptr(p).load(SeqCst) }),
        2 => u64::from(unsafe { AtomicU16::from_ptr(p.cast::<u16>()).load(SeqCst) }),
        4 => u64::from(unsafe { AtomicU32::from_ptr(p.cast::<u32>()).load(SeqCst) }),
        _ => unsafe { AtomicU64::from_ptr(p.cast::<u64>()).load(SeqCst) },
    }
}

/// # Safety
/// Same as [`ptr_atomic_load`].
#[cfg(all(any(unix, windows), not(miri)))]
unsafe fn ptr_atomic_store(ptr: *mut u8, len: usize, off: u64, width: u32, val: u64) {
    use core::sync::atomic::{AtomicU16, AtomicU32, AtomicU64, AtomicU8, Ordering::SeqCst};
    let (off, w) = (off as usize, width as usize);
    if !matches!(w, 1 | 2 | 4 | 8)
        || !off.is_multiple_of(w)
        || off.checked_add(w).is_none_or(|e| e > len)
    {
        return;
    }
    // SAFETY: bounds and alignment checked above.
    let p = unsafe { ptr.add(off) };
    match w {
        1 => unsafe { AtomicU8::from_ptr(p).store(val as u8, SeqCst) },
        2 => unsafe { AtomicU16::from_ptr(p.cast::<u16>()).store(val as u16, SeqCst) },
        4 => unsafe { AtomicU32::from_ptr(p.cast::<u32>()).store(val as u32, SeqCst) },
        _ => unsafe { AtomicU64::from_ptr(p.cast::<u64>()).store(val, SeqCst) },
    }
}

/// # Safety
/// Same as [`ptr_atomic_load`].
#[cfg(all(any(unix, windows), not(miri)))]
unsafe fn ptr_atomic_rmw(
    ptr: *mut u8,
    len: usize,
    off: u64,
    width: u32,
    op: RmwOp,
    val: u64,
) -> u64 {
    use core::sync::atomic::{AtomicU16, AtomicU32, AtomicU64, AtomicU8, Ordering::SeqCst};
    let (off, w) = (off as usize, width as usize);
    if !matches!(w, 1 | 2 | 4 | 8)
        || !off.is_multiple_of(w)
        || off.checked_add(w).is_none_or(|e| e > len)
    {
        return 0;
    }
    // SAFETY: bounds and alignment checked above.
    let p = unsafe { ptr.add(off) };
    macro_rules! do_rmw {
        ($a:ty, $t:ty) => {{
            let a = unsafe { <$a>::from_ptr(p.cast::<$t>()) };
            let v = val as $t;
            let old = match op {
                RmwOp::Add => a.fetch_add(v, SeqCst),
                RmwOp::Sub => a.fetch_sub(v, SeqCst),
                RmwOp::And => a.fetch_and(v, SeqCst),
                RmwOp::Or => a.fetch_or(v, SeqCst),
                RmwOp::Xor => a.fetch_xor(v, SeqCst),
                RmwOp::Xchg => a.swap(v, SeqCst),
            };
            u64::from(old)
        }};
    }
    match w {
        1 => do_rmw!(AtomicU8, u8),
        2 => do_rmw!(AtomicU16, u16),
        4 => do_rmw!(AtomicU32, u32),
        _ => do_rmw!(AtomicU64, u64),
    }
}

/// # Safety
/// Same as [`ptr_atomic_load`].
#[cfg(all(any(unix, windows), not(miri)))]
unsafe fn ptr_atomic_cmpxchg(
    ptr: *mut u8,
    len: usize,
    off: u64,
    width: u32,
    expected: u64,
    replacement: u64,
) -> u64 {
    use core::sync::atomic::{AtomicU16, AtomicU32, AtomicU64, AtomicU8, Ordering::SeqCst};
    let (off, w) = (off as usize, width as usize);
    if !matches!(w, 1 | 2 | 4 | 8)
        || !off.is_multiple_of(w)
        || off.checked_add(w).is_none_or(|e| e > len)
    {
        return 0;
    }
    // SAFETY: bounds and alignment checked above.
    let p = unsafe { ptr.add(off) };
    macro_rules! do_cas {
        ($a:ty, $t:ty) => {{
            let a = unsafe { <$a>::from_ptr(p.cast::<$t>()) };
            let res = a.compare_exchange(expected as $t, replacement as $t, SeqCst, SeqCst);
            u64::from(match res {
                Ok(old) | Err(old) => old,
            })
        }};
    }
    match w {
        1 => do_cas!(AtomicU8, u8),
        2 => do_cas!(AtomicU16, u16),
        4 => do_cas!(AtomicU32, u32),
        _ => do_cas!(AtomicU64, u64),
    }
}

/// Bulk relaxed atomic copy out of `[0, len)` into `out`, zero-filling any tail past `len`.
/// Uses aligned `AtomicU64` loads for the interior and `AtomicU8` for unaligned prefix/suffix
/// bytes so concurrent guest data races remain UB-free while avoiding per-byte bounds checks.
///
/// # Safety
/// `ptr` must point to a valid mapping of `[0, len)` bytes for the duration of the call.
#[cfg(all(any(unix, windows), not(miri)))]
#[inline]
pub unsafe fn atomic_read_from_ptr(ptr: *const u8, len: usize, off: u64, out: &mut [u8]) {
    // SAFETY: caller upholds `[0, len)` readability; `ptr_read_into` only reads.
    unsafe { ptr_read_into(ptr as *mut u8, len, off, out) }
}

/// Bulk relaxed atomic copy from `src` into `[0, len)`, dropping any bytes past `len`.
///
/// # Safety
/// `ptr` must point to a valid writable mapping of `[0, len)` bytes for the duration of the call.
#[cfg(all(any(unix, windows), not(miri)))]
#[inline]
pub unsafe fn atomic_write_to_ptr(ptr: *mut u8, len: usize, off: u64, src: &[u8]) {
    // SAFETY: caller upholds `[0, len)` writability.
    unsafe { ptr_write_from(ptr, len, off, src) }
}

/// # Safety
/// `ptr` must point to a valid mapping of `[0, len)` bytes for the duration of the call.
#[cfg(all(any(unix, windows), not(miri)))]
#[inline]
unsafe fn ptr_read_into(ptr: *mut u8, len: usize, off: u64, out: &mut [u8]) {
    use core::sync::atomic::{AtomicU64, AtomicU8, Ordering::Relaxed};
    let Ok(start) = usize::try_from(off) else {
        out.fill(0);
        return;
    };
    if start >= len {
        out.fill(0);
        return;
    }
    let avail = len - start;
    let n = out.len().min(avail);
    let mut i = 0usize;
    let base_addr = (ptr as usize).wrapping_add(start);
    let align_prefix = (8 - (base_addr & 7)) & 7;
    let prefix = align_prefix.min(n);
    while i < prefix {
        // SAFETY: `start + i < len` and `ptr` maps `[0, len)` via relaxed byte atomic.
        out[i] = unsafe { AtomicU8::from_ptr(ptr.add(start + i)).load(Relaxed) };
        i += 1;
    }
    let end_aligned = i + ((n - i) & !7);
    while i < end_aligned {
        // SAFETY: `ptr.add(start + i)` is 8-byte aligned and `[start + i, start + i + 8) <= len`.
        // Relaxed 64-bit atomic load is defined even under concurrent guest data races.
        let word = unsafe { AtomicU64::from_ptr(ptr.add(start + i).cast::<u64>()).load(Relaxed) };
        out[i..i + 8].copy_from_slice(&word.to_ne_bytes());
        i += 8;
    }
    while i < n {
        // SAFETY: `start + i < len`.
        out[i] = unsafe { AtomicU8::from_ptr(ptr.add(start + i)).load(Relaxed) };
        i += 1;
    }
    if n < out.len() {
        out[n..].fill(0);
    }
}

/// Bulk relaxed atomic copy from `src` into `[0, len)`, dropping any bytes past `len`.
/// Uses aligned `AtomicU64` stores for the interior and `AtomicU8` for unaligned prefix/suffix
/// bytes so concurrent guest data races remain UB-free while avoiding per-byte bounds checks.
///
/// # Safety
/// `ptr` must point to a valid writable mapping of `[0, len)` bytes for the duration of the call.
#[cfg(all(any(unix, windows), not(miri)))]
#[inline]
unsafe fn ptr_write_from(ptr: *mut u8, len: usize, off: u64, src: &[u8]) {
    use core::sync::atomic::{AtomicU64, AtomicU8, Ordering::Relaxed};
    let Ok(start) = usize::try_from(off) else {
        return;
    };
    if start >= len {
        return;
    }
    let avail = len - start;
    let n = src.len().min(avail);
    let mut i = 0usize;
    let base_addr = (ptr as usize).wrapping_add(start);
    let align_prefix = (8 - (base_addr & 7)) & 7;
    let prefix = align_prefix.min(n);
    while i < prefix {
        // SAFETY: `start + i < len` and `ptr` maps `[0, len)` RW via relaxed byte atomic.
        unsafe { AtomicU8::from_ptr(ptr.add(start + i)).store(src[i], Relaxed) };
        i += 1;
    }
    let end_aligned = i + ((n - i) & !7);
    while i < end_aligned {
        let word = u64::from_ne_bytes(src[i..i + 8].try_into().unwrap());
        // SAFETY: `ptr.add(start + i)` is 8-byte aligned and `[start + i, start + i + 8) <= len`.
        unsafe { AtomicU64::from_ptr(ptr.add(start + i).cast::<u64>()).store(word, Relaxed) };
        i += 8;
    }
    while i < n {
        // SAFETY: `start + i < len`.
        unsafe { AtomicU8::from_ptr(ptr.add(start + i)).store(src[i], Relaxed) };
        i += 1;
    }
}

/// Fast single-word relaxed atomic read on `[0, len)` (`#2969`), falling back to byte atomics for
/// unaligned or tail-straddling reads so concurrent guest data races remain UB-free.
///
/// # Safety
/// `ptr` must point to a valid mapping of `[0, len)` bytes for the duration of the call.
#[cfg(all(any(unix, windows), not(miri)))]
#[inline]
unsafe fn ptr_read_word(ptr: *mut u8, len: usize, off: u64, width: u32) -> u64 {
    use core::sync::atomic::{AtomicU16, AtomicU32, AtomicU64, AtomicU8, Ordering::Relaxed};
    let (start, w) = (off as usize, width as usize);
    if start.is_multiple_of(w) && start.checked_add(w).is_some_and(|e| e <= len) {
        let p = unsafe { ptr.add(start) };
        return match w {
            1 => u64::from(unsafe { AtomicU8::from_ptr(p).load(Relaxed) }),
            2 => u64::from(unsafe { AtomicU16::from_ptr(p.cast::<u16>()).load(Relaxed) }),
            4 => u64::from(unsafe { AtomicU32::from_ptr(p.cast::<u32>()).load(Relaxed) }),
            8 => unsafe { AtomicU64::from_ptr(p.cast::<u64>()).load(Relaxed) },
            _ => 0,
        };
    }
    let mut buf = [0u8; 8];
    unsafe { ptr_read_into(ptr, len, off, &mut buf[..w.min(8)]) };
    u64::from_le_bytes(buf)
}

/// Fast single-word relaxed atomic write on `[0, len)` (`#2969`), falling back to byte atomics for
/// unaligned or tail-straddling writes so concurrent guest data races remain UB-free.
///
/// # Safety
/// `ptr` must point to a valid writable mapping of `[0, len)` bytes for the duration of the call.
#[cfg(all(any(unix, windows), not(miri)))]
#[inline]
unsafe fn ptr_write_word(ptr: *mut u8, len: usize, off: u64, width: u32, val: u64) {
    use core::sync::atomic::{AtomicU16, AtomicU32, AtomicU64, AtomicU8, Ordering::Relaxed};
    let (start, w) = (off as usize, width as usize);
    if start.is_multiple_of(w) && start.checked_add(w).is_some_and(|e| e <= len) {
        let p = unsafe { ptr.add(start) };
        match w {
            1 => unsafe { AtomicU8::from_ptr(p).store(val as u8, Relaxed) },
            2 => unsafe { AtomicU16::from_ptr(p.cast::<u16>()).store(val as u16, Relaxed) },
            4 => unsafe { AtomicU32::from_ptr(p.cast::<u32>()).store(val as u32, Relaxed) },
            8 => unsafe { AtomicU64::from_ptr(p.cast::<u64>()).store(val, Relaxed) },
            _ => {}
        }
        return;
    }
    let bytes = val.to_le_bytes();
    unsafe { ptr_write_from(ptr, len, off, &bytes[..w.min(8)]) };
}

// ================================ Platform SharedMem ================================

#[cfg(all(unix, not(miri)))]
mod imp {
    use super::*;
    use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};

    pub struct SharedMem {
        fd: OwnedFd,
        ptr: *mut u8,
        cap: usize,
        len: usize,
        file_backed: bool,
        _guard: Option<Box<dyn core::any::Any + Send + Sync>>,
    }

    // SAFETY: `fd`/`ptr` refer to a process-wide shared-memory mapping with no thread affinity.
    // All reads/writes use atomic accesses so concurrent guest races never cause host UB.
    unsafe impl Send for SharedMem {}
    unsafe impl Sync for SharedMem {}

    fn create_region_fd(cap: usize) -> std::io::Result<OwnedFd> {
        #[cfg(any(target_os = "linux", target_os = "android"))]
        // SAFETY: valid NUL-terminated name; returns a fresh owned fd or -1.
        let raw = unsafe { libc::memfd_create(c"temen_region".as_ptr(), libc::MFD_CLOEXEC) };
        #[cfg(not(any(target_os = "linux", target_os = "android")))]
        let raw = {
            use std::sync::atomic::{AtomicU64, Ordering};
            static SEQ: AtomicU64 = AtomicU64::new(0);
            let uniq = ((std::process::id() as u64) << 24) ^ SEQ.fetch_add(1, Ordering::Relaxed);
            let name = format!("/temen{uniq:x}\0");
            // SAFETY: valid NUL-terminated name; O_EXCL creates a fresh object.
            let raw = unsafe {
                libc::shm_open(
                    name.as_ptr() as *const libc::c_char,
                    libc::O_RDWR | libc::O_CREAT | libc::O_EXCL,
                    0o600 as libc::c_int,
                )
            };
            if raw >= 0 {
                // SAFETY: immediately unlink so the fd alone owns the anonymous object.
                unsafe { libc::shm_unlink(name.as_ptr() as *const libc::c_char) };
            }
            raw
        };
        if raw < 0 {
            return Err(std::io::Error::last_os_error());
        }
        // SAFETY: `raw` is a fresh owned fd.
        let fd = unsafe { OwnedFd::from_raw_fd(raw) };
        // SAFETY: size the fresh object once before any mmap.
        if unsafe { libc::ftruncate(raw, cap as libc::off_t) } < 0 {
            return Err(std::io::Error::last_os_error());
        }
        Ok(fd)
    }

    impl SharedMem {
        pub fn try_new(len: usize) -> Result<SharedMem, i32> {
            let page = host_page_size() as usize;
            let cap = len
                .max(1)
                .div_ceil(page)
                .checked_mul(page)
                .ok_or(libc::ENOMEM)?;
            let fd = create_region_fd(cap).map_err(|e| e.raw_os_error().unwrap_or(libc::ENOMEM))?;
            // SAFETY: maps `[0, cap)` RW of our fresh fd into host VA.
            let ptr = unsafe {
                libc::mmap(
                    core::ptr::null_mut(),
                    cap,
                    libc::PROT_READ | libc::PROT_WRITE,
                    libc::MAP_SHARED,
                    fd.as_raw_fd(),
                    0,
                )
            };
            if ptr == libc::MAP_FAILED {
                let err = std::io::Error::last_os_error()
                    .raw_os_error()
                    .unwrap_or(libc::ENOMEM);
                return Err(err);
            }
            Ok(SharedMem {
                fd,
                ptr: ptr as *mut u8,
                cap,
                len,
                file_backed: false,
                _guard: None,
            })
        }

        /// Map `len` bytes from offset 0 of `file` as a shared, hardware-aliasable [`SharedMem`]
        /// (duplicating the file descriptor so the mapping stays coherent with the file's page
        /// cache and outlives the caller's handle). Grows a shorter file to the page-rounded
        /// mapping size so whole-page `MAP_SHARED` accesses never fault past EOF.
        pub fn try_from_file(file: &std::fs::File, len: usize) -> Result<SharedMem, i32> {
            let page = host_page_size() as usize;
            let cap = len
                .max(1)
                .div_ceil(page)
                .checked_mul(page)
                .ok_or(libc::ENOMEM)?;
            let dup = file
                .try_clone()
                .map_err(|e| e.raw_os_error().unwrap_or(libc::EMFILE))?;
            let meta = dup
                .metadata()
                .map_err(|e| e.raw_os_error().unwrap_or(libc::EIO))?;
            if (meta.len() as usize) < cap {
                dup.set_len(cap as u64)
                    .map_err(|e| e.raw_os_error().unwrap_or(libc::EIO))?;
            }
            let fd: OwnedFd = dup.into();
            // SAFETY: maps `[0, cap)` RW shared of `fd` into host VA; file length >= cap.
            let ptr = unsafe {
                libc::mmap(
                    core::ptr::null_mut(),
                    cap,
                    libc::PROT_READ | libc::PROT_WRITE,
                    libc::MAP_SHARED,
                    fd.as_raw_fd(),
                    0,
                )
            };
            if ptr == libc::MAP_FAILED {
                let err = std::io::Error::last_os_error()
                    .raw_os_error()
                    .unwrap_or(libc::ENOMEM);
                return Err(err);
            }
            Ok(SharedMem {
                fd,
                ptr: ptr as *mut u8,
                cap,
                len,
                file_backed: true,
                _guard: None,
            })
        }

        /// Attach an opaque guard dropped right after `fd` closes (e.g. a process descriptor-pool
        /// token).
        pub fn with_guard(mut self, guard: impl core::any::Any + Send + Sync) -> Self {
            self._guard = Some(Box::new(guard));
            self
        }

        #[inline]
        pub fn len(&self) -> u64 {
            self.len as u64
        }

        #[inline]
        pub fn is_empty(&self) -> bool {
            self.len == 0
        }

        fn file_len_covers(&self, off: u64, n: usize) -> bool {
            let Some(end) = off.checked_add(n as u64) else {
                return false;
            };
            let mut st: libc::stat = unsafe { core::mem::zeroed() };
            // SAFETY: `self.fd` is an owned open descriptor.
            if unsafe { libc::fstat(self.fd.as_raw_fd(), &mut st) } != 0 {
                return false;
            }
            st.st_size >= 0 && (st.st_size as u64) >= end
        }

        /// Fault-safe read (`#3005`): for externally backed host files, reads via `pread` so an
        /// external `ftruncate` returns `false` instead of raising `SIGBUS` and crashing the host.
        #[inline]
        pub fn try_read_into(&self, off: u64, out: &mut [u8]) -> bool {
            if !self.file_backed {
                // SAFETY: `self.ptr` maps `[0, self.cap)` of an internal anonymous fd.
                unsafe { ptr_read_into(self.ptr, self.len, off, out) };
                return true;
            }
            if out.is_empty() {
                return true;
            }
            let Some(end) = off.checked_add(out.len() as u64) else {
                return false;
            };
            if end > self.len as u64 {
                return false;
            }
            let mut done = 0usize;
            while done < out.len() {
                let Ok(pos) = libc::off_t::try_from(off + done as u64) else {
                    return false;
                };
                // SAFETY: `out[done..]` is valid writable host memory and `self.fd` is valid.
                let n = unsafe {
                    libc::pread(
                        self.fd.as_raw_fd(),
                        out.as_mut_ptr().add(done) as *mut libc::c_void,
                        out.len() - done,
                        pos,
                    )
                };
                if n > 0 {
                    done += n as usize;
                } else if n < 0
                    && std::io::Error::last_os_error().raw_os_error() == Some(libc::EINTR)
                {
                    continue;
                } else {
                    return false;
                }
            }
            true
        }

        /// Fault-safe write (`#3005`): for externally backed host files, verifies the file has not
        /// been truncated past `off + src.len()` and writes via `pwrite` so an external
        /// `ftruncate` returns `false` instead of raising `SIGBUS` and crashing the host.
        #[inline]
        pub fn try_write_from(&self, off: u64, src: &[u8]) -> bool {
            if !self.file_backed {
                // SAFETY: `self.ptr` maps `[0, self.cap)` RW of an internal anonymous fd.
                unsafe { ptr_write_from(self.ptr, self.len, off, src) };
                return true;
            }
            if src.is_empty() {
                return true;
            }
            let Some(end) = off.checked_add(src.len() as u64) else {
                return false;
            };
            if end > self.len as u64 || !self.file_len_covers(off, src.len()) {
                return false;
            }
            let mut done = 0usize;
            while done < src.len() {
                let Ok(pos) = libc::off_t::try_from(off + done as u64) else {
                    return false;
                };
                // SAFETY: `src[done..]` is valid readable host memory and `self.fd` is valid.
                let n = unsafe {
                    libc::pwrite(
                        self.fd.as_raw_fd(),
                        src.as_ptr().add(done) as *const libc::c_void,
                        src.len() - done,
                        pos,
                    )
                };
                if n > 0 {
                    done += n as usize;
                } else if n < 0
                    && std::io::Error::last_os_error().raw_os_error() == Some(libc::EINTR)
                {
                    continue;
                } else {
                    return false;
                }
            }
            true
        }

        /// Fault-safe SeqCst atomic load (`#3005`): returns `None` if an externally backed host
        /// file was truncated past `off + width`.
        #[inline]
        pub fn try_atomic_load(&self, off: u64, width: u32) -> Option<u64> {
            if !self.file_backed {
                // SAFETY: `self.ptr` is page-aligned and maps `[0, self.len)` of an anonymous fd.
                return Some(unsafe { ptr_atomic_load(self.ptr, self.len, off, width) });
            }
            let w = width as usize;
            if !matches!(w, 1 | 2 | 4 | 8) {
                return None;
            }
            core::sync::atomic::fence(core::sync::atomic::Ordering::SeqCst);
            let mut buf = [0u8; 8];
            if !self.try_read_into(off, &mut buf[..w]) {
                return None;
            }
            core::sync::atomic::fence(core::sync::atomic::Ordering::SeqCst);
            Some(u64::from_le_bytes(buf))
        }

        #[inline]
        pub fn read_into(&self, off: u64, out: &mut [u8]) {
            if !self.try_read_into(off, out) {
                out.fill(0);
            }
        }

        #[inline]
        pub fn write_from(&self, off: u64, src: &[u8]) {
            let _ = self.try_write_from(off, src);
        }

        #[inline]
        pub fn try_read_word(&self, off: u64, width: u32) -> Option<u64> {
            if self.file_backed {
                let mut buf = [0u8; 8];
                let w = (width as usize).min(8);
                if !self.try_read_into(off, &mut buf[..w]) {
                    return None;
                }
                return Some(u64::from_le_bytes(buf));
            }
            // SAFETY: `self.ptr` maps `[0, self.len)` RW.
            Some(unsafe { ptr_read_word(self.ptr, self.len, off, width) })
        }

        #[inline]
        pub fn try_write_word(&self, off: u64, width: u32, val: u64) -> bool {
            if self.file_backed {
                let bytes = val.to_le_bytes();
                return self.try_write_from(off, &bytes[..(width as usize).min(8)]);
            }
            // SAFETY: `self.ptr` maps `[0, self.len)` RW.
            unsafe { ptr_write_word(self.ptr, self.len, off, width, val) };
            true
        }

        #[inline]
        pub fn atomic_load(&self, off: u64, width: u32) -> u64 {
            self.try_atomic_load(off, width).unwrap_or(0)
        }

        #[inline]
        pub fn try_atomic_store(&self, off: u64, width: u32, val: u64) -> bool {
            if self.file_backed {
                let w = width as usize;
                if !matches!(w, 1 | 2 | 4 | 8) {
                    return false;
                }
                core::sync::atomic::fence(core::sync::atomic::Ordering::SeqCst);
                let ok = self.try_write_from(off, &val.to_le_bytes()[..w]);
                core::sync::atomic::fence(core::sync::atomic::Ordering::SeqCst);
                return ok;
            }
            // SAFETY: `self.ptr` is page-aligned and maps `[0, self.len)` RW.
            unsafe { ptr_atomic_store(self.ptr, self.len, off, width, val) };
            true
        }

        #[inline]
        pub fn try_atomic_rmw(&self, off: u64, width: u32, op: RmwOp, val: u64) -> Option<u64> {
            if self.file_backed && !self.file_len_covers(off, width as usize) {
                return None;
            }
            // SAFETY: `self.ptr` is page-aligned and maps `[0, self.len)` RW.
            Some(unsafe { ptr_atomic_rmw(self.ptr, self.len, off, width, op, val) })
        }

        #[inline]
        pub fn try_atomic_cmpxchg(
            &self,
            off: u64,
            width: u32,
            expected: u64,
            replacement: u64,
        ) -> Option<u64> {
            if self.file_backed && !self.file_len_covers(off, width as usize) {
                return None;
            }
            // SAFETY: `self.ptr` is page-aligned and maps `[0, self.len)` RW.
            Some(unsafe {
                ptr_atomic_cmpxchg(self.ptr, self.len, off, width, expected, replacement)
            })
        }

        #[inline]
        pub fn atomic_store(&self, off: u64, width: u32, val: u64) {
            let _ = self.try_atomic_store(off, width, val);
        }

        #[inline]
        pub fn atomic_rmw(&self, off: u64, width: u32, op: RmwOp, val: u64) -> u64 {
            self.try_atomic_rmw(off, width, op, val).unwrap_or(0)
        }

        #[inline]
        pub fn atomic_cmpxchg(&self, off: u64, width: u32, expected: u64, replacement: u64) -> u64 {
            self.try_atomic_cmpxchg(off, width, expected, replacement)
                .unwrap_or(0)
        }

        #[inline]
        pub fn os_fd(&self) -> Option<i32> {
            Some(self.fd.as_raw_fd())
        }

        #[inline]
        pub fn os_section(&self) -> Option<isize> {
            None
        }

        /// Page-aligned host linear pointer for page offset `off` (aligned to `host_page_size()`).
        #[inline]
        pub fn ensure_page_ptr(&self, off: u64) -> Option<*mut u8> {
            let off_usize = usize::try_from(off).ok()?;
            if off_usize >= self.cap {
                return None;
            }
            // SAFETY: `off_usize < self.cap`, and `self.ptr` maps `[0, self.cap)`.
            Some(unsafe { self.ptr.add(off_usize) })
        }
    }

    impl Drop for SharedMem {
        fn drop(&mut self) {
            // SAFETY: `self.ptr` is the host `mmap` of `self.cap` bytes created in `try_new`.
            unsafe {
                libc::munmap(self.ptr as *mut libc::c_void, self.cap);
            }
        }
    }
}

#[cfg(all(windows, not(miri)))]
mod imp {
    use super::*;
    use core::ffi::c_void;
    use windows_sys::Win32::Foundation::{CloseHandle, HANDLE, INVALID_HANDLE_VALUE};
    use windows_sys::Win32::System::Memory::{
        CreateFileMappingW, MapViewOfFile, UnmapViewOfFile, FILE_MAP_ALL_ACCESS,
        MEMORY_MAPPED_VIEW_ADDRESS, PAGE_READWRITE,
    };

    pub struct SharedMem {
        section: HANDLE,
        ptr: *mut u8,
        len: usize,
        _guard: Option<Box<dyn core::any::Any + Send + Sync>>,
    }

    // SAFETY: process-wide section mapping with atomic accesses; no thread affinity.
    unsafe impl Send for SharedMem {}
    unsafe impl Sync for SharedMem {}

    impl SharedMem {
        pub fn try_new(len: usize) -> Result<SharedMem, i32> {
            let gran = host_region_granularity() as usize;
            let cap = len.max(1).div_ceil(gran).checked_mul(gran).ok_or(12)?; // ENOMEM
            let hi = ((cap as u64) >> 32) as u32;
            let lo = (cap as u64 & 0xffff_ffff) as u32;
            // SAFETY: creates an unnamed pagefile-backed RW section of `cap` bytes.
            let section = unsafe {
                CreateFileMappingW(
                    INVALID_HANDLE_VALUE,
                    core::ptr::null(),
                    PAGE_READWRITE,
                    hi,
                    lo,
                    core::ptr::null(),
                )
            };
            if section.is_null() {
                return Err(12); // ENOMEM
            }
            // SAFETY: maps the full section RW into host VA.
            let view = unsafe { MapViewOfFile(section, FILE_MAP_ALL_ACCESS, 0, 0, cap) };
            if view.Value.is_null() {
                // SAFETY: close section on error.
                unsafe { CloseHandle(section) };
                return Err(12);
            }
            Ok(SharedMem {
                section,
                ptr: view.Value as *mut u8,
                len,
                _guard: None,
            })
        }

        /// Attach an opaque guard dropped right after `section` closes (e.g. a process
        /// descriptor-pool token).
        pub fn with_guard(mut self, guard: impl core::any::Any + Send + Sync) -> Self {
            self._guard = Some(Box::new(guard));
            self
        }

        #[inline]
        pub fn len(&self) -> u64 {
            self.len as u64
        }

        #[inline]
        pub fn is_empty(&self) -> bool {
            self.len == 0
        }

        #[inline]
        pub fn read_into(&self, off: u64, out: &mut [u8]) {
            // SAFETY: `self.ptr` maps `[0, cap)` with `self.len <= cap`.
            unsafe { ptr_read_into(self.ptr, self.len, off, out) }
        }

        #[inline]
        pub fn write_from(&self, off: u64, src: &[u8]) {
            // SAFETY: `self.ptr` maps `[0, cap)` RW with `self.len <= cap`.
            unsafe { ptr_write_from(self.ptr, self.len, off, src) }
        }

        #[inline]
        pub fn try_read_into(&self, off: u64, out: &mut [u8]) -> bool {
            self.read_into(off, out);
            true
        }

        #[inline]
        pub fn try_write_from(&self, off: u64, src: &[u8]) -> bool {
            self.write_from(off, src);
            true
        }

        #[inline]
        pub fn try_read_word(&self, off: u64, width: u32) -> Option<u64> {
            // SAFETY: `self.ptr` maps `[0, cap)` with `self.len <= cap`.
            Some(unsafe { ptr_read_word(self.ptr, self.len, off, width) })
        }

        #[inline]
        pub fn try_write_word(&self, off: u64, width: u32, val: u64) -> bool {
            // SAFETY: `self.ptr` maps `[0, cap)` RW with `self.len <= cap`.
            unsafe { ptr_write_word(self.ptr, self.len, off, width, val) };
            true
        }

        #[inline]
        pub fn try_atomic_load(&self, off: u64, width: u32) -> Option<u64> {
            Some(self.atomic_load(off, width))
        }

        #[inline]
        pub fn try_atomic_store(&self, off: u64, width: u32, val: u64) -> bool {
            self.atomic_store(off, width, val);
            true
        }

        #[inline]
        pub fn try_atomic_rmw(&self, off: u64, width: u32, op: RmwOp, val: u64) -> Option<u64> {
            Some(self.atomic_rmw(off, width, op, val))
        }

        #[inline]
        pub fn try_atomic_cmpxchg(
            &self,
            off: u64,
            width: u32,
            expected: u64,
            replacement: u64,
        ) -> Option<u64> {
            Some(self.atomic_cmpxchg(off, width, expected, replacement))
        }

        #[inline]
        pub fn atomic_load(&self, off: u64, width: u32) -> u64 {
            // SAFETY: `self.ptr` is 64 KiB-aligned and maps `[0, self.len)`.
            unsafe { ptr_atomic_load(self.ptr, self.len, off, width) }
        }

        #[inline]
        pub fn atomic_store(&self, off: u64, width: u32, val: u64) {
            // SAFETY: `self.ptr` is 64 KiB-aligned and maps `[0, self.len)` RW.
            unsafe { ptr_atomic_store(self.ptr, self.len, off, width, val) }
        }

        #[inline]
        pub fn atomic_rmw(&self, off: u64, width: u32, op: RmwOp, val: u64) -> u64 {
            // SAFETY: `self.ptr` is 64 KiB-aligned and maps `[0, self.len)` RW.
            unsafe { ptr_atomic_rmw(self.ptr, self.len, off, width, op, val) }
        }

        #[inline]
        pub fn atomic_cmpxchg(&self, off: u64, width: u32, expected: u64, replacement: u64) -> u64 {
            // SAFETY: `self.ptr` is 64 KiB-aligned and maps `[0, self.len)` RW.
            unsafe { ptr_atomic_cmpxchg(self.ptr, self.len, off, width, expected, replacement) }
        }

        #[inline]
        pub fn os_fd(&self) -> Option<i32> {
            None
        }

        #[inline]
        pub fn os_section(&self) -> Option<isize> {
            Some(self.section as isize)
        }

        /// Page-aligned host linear pointer for page offset `off`.
        #[inline]
        pub fn ensure_page_ptr(&self, off: u64) -> Option<*mut u8> {
            let off_usize = usize::try_from(off).ok()?;
            if off_usize >= self.len {
                return None;
            }
            // SAFETY: `off_usize < self.len`, and `self.ptr` maps at least `[0, self.len)`.
            Some(unsafe { self.ptr.add(off_usize) })
        }
    }

    impl Drop for SharedMem {
        fn drop(&mut self) {
            // SAFETY: unmap host view then close section handle owned by `self`.
            unsafe {
                UnmapViewOfFile(MEMORY_MAPPED_VIEW_ADDRESS {
                    Value: self.ptr as *mut c_void,
                });
                CloseHandle(self.section);
            }
        }
    }
}

#[cfg(any(miri, not(any(unix, windows))))]
mod imp {
    use super::*;
    use crate::Region;

    pub struct SharedMem {
        region: Region,
        len: u64,
        _guard: Option<Box<dyn core::any::Any + Send + Sync>>,
    }

    impl SharedMem {
        pub fn try_new(len: usize) -> Result<SharedMem, i32> {
            let len_u64 = len as u64;
            let page = host_page_size();
            Ok(SharedMem {
                region: Region::new(len_u64.max(page), page),
                len: len_u64,
                _guard: None,
            })
        }

        /// Attach an opaque guard dropped with this `SharedMem`.
        pub fn with_guard(mut self, guard: impl core::any::Any + Send + Sync) -> Self {
            self._guard = Some(Box::new(guard));
            self
        }

        #[inline]
        pub fn len(&self) -> u64 {
            self.len
        }

        #[inline]
        pub fn is_empty(&self) -> bool {
            self.len == 0
        }

        #[inline]
        pub fn read_into(&self, off: u64, out: &mut [u8]) {
            self.region.read_into(off, out);
        }

        #[inline]
        pub fn write_from(&self, off: u64, src: &[u8]) {
            self.region.write_from(off, src);
        }

        #[inline]
        pub fn try_read_into(&self, off: u64, out: &mut [u8]) -> bool {
            self.read_into(off, out);
            true
        }

        #[inline]
        pub fn try_write_from(&self, off: u64, src: &[u8]) -> bool {
            self.write_from(off, src);
            true
        }

        #[inline]
        pub fn try_read_word(&self, off: u64, width: u32) -> Option<u64> {
            Some(self.region.read_word(off, width))
        }

        #[inline]
        pub fn try_write_word(&self, off: u64, width: u32, val: u64) -> bool {
            self.region.write_word(off, width, val);
            true
        }

        #[inline]
        pub fn try_atomic_load(&self, off: u64, width: u32) -> Option<u64> {
            Some(self.atomic_load(off, width))
        }

        #[inline]
        pub fn try_atomic_store(&self, off: u64, width: u32, val: u64) -> bool {
            self.atomic_store(off, width, val);
            true
        }

        #[inline]
        pub fn try_atomic_rmw(&self, off: u64, width: u32, op: RmwOp, val: u64) -> Option<u64> {
            Some(self.atomic_rmw(off, width, op, val))
        }

        #[inline]
        pub fn try_atomic_cmpxchg(
            &self,
            off: u64,
            width: u32,
            expected: u64,
            replacement: u64,
        ) -> Option<u64> {
            Some(self.atomic_cmpxchg(off, width, expected, replacement))
        }

        #[inline]
        pub fn atomic_load(&self, off: u64, width: u32) -> u64 {
            self.region.atomic_load(off, width)
        }

        #[inline]
        pub fn atomic_store(&self, off: u64, width: u32, val: u64) {
            self.region.atomic_store(off, width, val);
        }

        #[inline]
        pub fn atomic_rmw(&self, off: u64, width: u32, op: RmwOp, val: u64) -> u64 {
            self.region.atomic_rmw(off, width, op, val)
        }

        #[inline]
        pub fn atomic_cmpxchg(&self, off: u64, width: u32, expected: u64, replacement: u64) -> u64 {
            self.region
                .atomic_cmpxchg(off, width, expected, replacement)
        }

        #[inline]
        pub fn os_fd(&self) -> Option<i32> {
            None
        }

        #[inline]
        pub fn os_section(&self) -> Option<isize> {
            None
        }

        /// Commit and return the fixed `host_page_size()`-aligned linear-memory pointer for `off`.
        /// On `wasm32`, this fits directly in a SoftMMU `u32` PTE for zero-copy `SharedRegion`
        /// aliasing and `repeat=2` mirrored circular queues.
        #[inline]
        pub fn ensure_page_ptr(&self, off: u64) -> Option<*mut u8> {
            if off >= self.len {
                return None;
            }
            self.region.ensure_page_ptr(off)
        }
    }
}

pub use imp::SharedMem;

impl SharedMem {
    /// Allocate a fresh [`SharedMem`] initialized with `bytes`.
    pub fn from_bytes(bytes: &[u8]) -> Result<SharedMem, i32> {
        let m = Self::try_new(bytes.len())?;
        if !bytes.is_empty() {
            m.write_from(0, bytes);
        }
        Ok(m)
    }

    /// Snapshot the full logical contents `[0, len)` into a `Vec<u8>`.
    pub fn snapshot_bytes(&self) -> Vec<u8> {
        let mut out = vec![0u8; self.len() as usize];
        if !out.is_empty() {
            self.read_into(0, &mut out);
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shared_mem_rw_and_atomics() {
        let m = SharedMem::try_new(8192).expect("alloc shared mem");
        assert_eq!(m.len(), 8192);
        #[cfg(all(unix, not(miri)))]
        assert!(m.os_fd().is_some());
        #[cfg(all(windows, not(miri)))]
        assert!(m.os_section().is_some());

        m.write_from(16, b"hello");
        let mut buf = [0u8; 5];
        m.read_into(16, &mut buf);
        assert_eq!(&buf, b"hello");

        assert_eq!(m.atomic_rmw(0, 8, RmwOp::Or, 0x0f), 0);
        assert_eq!(m.atomic_rmw(0, 8, RmwOp::Or, 0xf0), 0x0f);
        assert_eq!(m.atomic_load(0, 8), 0xff);
        assert_eq!(m.atomic_rmw(8, 4, RmwOp::Add, 1), 0);
        assert_eq!(m.atomic_cmpxchg(8, 4, 1, 7), 1);
        assert_eq!(m.atomic_load(8, 4), 7);

        let snap = m.snapshot_bytes();
        let m2 = SharedMem::from_bytes(&snap).expect("restore shared mem");
        assert_eq!(m2.atomic_load(0, 8), 0xff);
        assert_eq!(m2.atomic_load(8, 4), 7);
    }

    #[cfg(all(unix, not(miri)))]
    #[test]
    fn file_backed_truncation_returns_fault_without_sigbus_3005() {
        use std::io::Write;
        let path = std::env::temp_dir().join(format!(
            "temen_shared_mem_3005_{}_{}.bin",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let mut f = std::fs::OpenOptions::new()
            .create(true)
            .truncate(true)
            .read(true)
            .write(true)
            .open(&path)
            .expect("create temp file");
        let page = host_page_size() as usize;
        f.write_all(&vec![0xABu8; page * 2]).expect("write");
        f.flush().expect("flush");

        let m = SharedMem::try_from_file(&f, page * 2).expect("try_from_file");
        let mut buf = [0u8; 8];
        assert!(m.try_read_into(page as u64, &mut buf));
        assert_eq!(buf, [0xABu8; 8]);
        assert!(m.try_write_from(page as u64, b"12345678"));
        assert_eq!(
            m.try_atomic_load(page as u64, 8),
            Some(u64::from_le_bytes(*b"12345678"))
        );

        // External truncation below the mapped second page — must NOT SIGBUS!
        f.set_len(0).expect("truncate");
        assert!(!m.try_read_into(page as u64, &mut buf));
        assert!(!m.try_write_from(page as u64, b"zzzzzzzz"));
        assert_eq!(m.try_atomic_load(page as u64, 8), None);
        // Legacy non-fallible read_into also does not SIGBUS (zeroes output on EOF).
        buf.fill(0x55);
        m.read_into(page as u64, &mut buf);
        assert_eq!(buf, [0u8; 8]);

        drop(m);
        drop(f);
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn shared_mem_bulk_unaligned_and_oob() {
        let len = 65536usize;
        let m = SharedMem::try_new(len).expect("alloc shared mem");
        let pattern: Vec<u8> = (0..len)
            .map(|i| (i.wrapping_mul(37).wrapping_add(13) & 0xff) as u8)
            .collect();
        m.write_from(0, &pattern);
        let mut full = vec![0u8; len];
        m.read_into(0, &mut full);
        assert_eq!(full, pattern);

        // Sweep unaligned offsets 0..16 and lengths 0..65 (including 0, 1..7, 8, 9..15, 16, 64).
        for off in 0..16u64 {
            for n in 0..=65usize {
                let src: Vec<u8> = (0..n)
                    .map(|j| ((off as usize + j).wrapping_mul(73) ^ 0x5a) as u8)
                    .collect();
                m.write_from(off, &src);
                let mut got = vec![0xEEu8; n];
                m.read_into(off, &mut got);
                assert_eq!(got, src, "mismatch at off={off} n={n}");
            }
        }

        // OOB tail straddling the end of the region must zero-fill out[avail..] and drop OOB writes.
        let tail_off = (len - 11) as u64;
        m.write_from(tail_off, &[0xCCu8; 24]);
        let mut tail = [0xAAu8; 24];
        m.read_into(tail_off, &mut tail);
        assert_eq!(&tail[..11], &[0xCCu8; 11]);
        assert_eq!(&tail[11..], &[0u8; 13]);

        // Completely OOB offset must zero-fill the entire output buffer.
        let mut oob = [0x77u8; 19];
        m.read_into(len as u64 + 5, &mut oob);
        assert_eq!(oob, [0u8; 19]);
    }
}
