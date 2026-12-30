//! **The WebGPU capability's protocol** (`DESIGN.md` §17, #2665): one protocol for every host.
//!
//! A guest drives a GPU through the `webgpu` capability (`__vm_cap_resolve("webgpu")` +
//! `__vm_host_call`). It never holds a GPU object. It names objects by ids it chooses, and it
//! submits **command streams**: runs of records it builds in its own window ([`command`]), as a
//! WebGPU client's wire protocol does. A stream is copied out of the window, decoded totally, and
//! checked against the live ids ([`Session`]) before any of it runs, so a malformed or ill-named
//! stream runs nothing. What remains to validate (formats, usages, layouts, WGSL) WebGPU itself
//! validates, host-side: validation, not raw access, is the boundary (§2a).
//!
//! The protocol is all here, and both hosts share it through [`Gpu`]: the ops, the decoding, the
//! checks, and the errors. A host supplies only a [`Backend`]: natively wgpu (`temen-webgpu`), and
//! in the browser the page's `navigator.gpu`, through the JS form of [`js`]. A stream is plain data,
//! so a GPU broker in another process (§17) takes the same streams.
//!
//! ## Ops (`__vm_host_call(handle, op, a, b, c, d) -> i64`)
//!
//! | op | name | args | returns |
//! |----|------|------|---------|
//! | 0 | `submit` | `(ptr, len)`: a stream | `0`; `-EINVAL` for a stream refused, which ran nothing; `-ENODEV` with no adapter |
//! | 1 | `read` | `(buffer, ptr, len)` | the readback's length, with up to `len` bytes copied; `-EAGAIN` until it arrives; `-ENOENT` with none asked for |
//! | 2 | `error` | `(ptr, cap)` | the length of the first error since the last call, with up to `cap` bytes of it copied; `0` for none |
//! | 3 | `surface` | `(ptr)` | `0`, with `{u32 width, height, format, 0}` written; `-ENODEV` with no surface |
//! | 7 | `wait` | `(buffer)` | parks the caller until `buffer`'s readback arrives (§12, `#2838`), then `0`; `-ENOENT` with none asked for (or failed) |
//!
//! Errors are values (D42): a refused stream says why through `error`, as does an error WebGPU
//! reports. WebGPU reports its own errors when it has checked the work, which in a browser is
//! after the call returns, so a guest reads them with `error` rather than from `submit`.
//!
//! A readback completes some time after its submit: a reactor tick may poll `read` (`-EAGAIN`
//! until ready), while a blocking thread or guest fiber calls `wait(buffer)` to park without
//! burning CPU and then calls `read` once (`#2838`).

#![no_std]

extern crate alloc;

pub mod command;
pub mod enums;
pub mod js;
pub mod session;

use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

pub use command::{decode, Command, Encoder};
pub use enums::TextureFormat;
pub use session::{GpuLimits, Kind, RefusalKind, Session};

/// An object's id, chosen by the guest: 1 up to [`session::MAX_IDS`].
pub type Id = u32;

/// The ops' numbers on the `webgpu` capability handle.
pub mod op {
    pub const SUBMIT: u32 = 0;
    pub const READ: u32 = 1;
    pub const ERROR: u32 = 2;
    pub const SURFACE: u32 = 3;
    /// Exports a local `TEXTURE_BINDING` offscreen texture as a read-only `GpuTexture` capability
    /// handle (`#3330`).
    pub const EXPORT_TEXTURE: u32 = 4;
    /// Imports a domain-staged read-only `GpuTexture` ticket into `(dst_texture_id, dst_view_id)`
    /// (`#3330`).
    pub const IMPORT_TEXTURE: u32 = 5;
    /// Revokes any read-only export of a local texture id so future imports fail closed (`#3330`).
    pub const REVOKE_TEXTURE: u32 = 6;
    /// Parks the caller (§12) until the pending readback of `buffer` arrives, then returns `0`
    /// (`-ENOENT` if no readback was requested or it failed; `-EINVAL` for an invalid id, `#2838`).
    pub const WAIT: u32 = 7;
}

/// The ops' numbers on a read-only `GpuTexture` capability handle (`#3330`).
pub mod tex_op {
    /// Writes `{u32 width, u32 height, u32 format, u32 flags}` (bit 0 = revoked) into guest memory.
    pub const INFO: u32 = 0;
    /// Stages this texture for the calling domain's `webgpu` `IMPORT_TEXTURE`, returning a
    /// domain-scoped single-use ticket (`> 0`) or `-ENOENT` if revoked.
    pub const STAGE: u32 = 1;
    /// Closes this capability handle in the calling domain's powerbox.
    pub const CLOSE: u32 = 2;
}

/// The negative errnos the ops return.
pub mod errno {
    pub const ENOENT: i64 = -2;
    pub const EAGAIN: i64 = -11;
    pub const ENOMEM: i64 = -12;
    pub const EFAULT: i64 = -14;
    pub const ENODEV: i64 = -19;
    pub const EINVAL: i64 = -22;
    pub const ENOSPC: i64 = -28;
}

/// The guest's window, as a host reaches it: reads copy out, writes copy in, and either fails for
/// a range outside it.
pub trait Window {
    fn read(&mut self, ptr: u64, len: u64) -> Option<Vec<u8>>;
    fn write(&mut self, ptr: u64, bytes: &[u8]) -> Option<()>;

    /// Copies `dst.len()` bytes starting at `ptr` directly into `dst`, avoiding a temporary `Vec`.
    fn read_into(&mut self, ptr: u64, dst: &mut [u8]) -> Option<()> {
        let bytes = self.read(ptr, dst.len() as u64)?;
        if bytes.len() != dst.len() {
            return None;
        }
        dst.copy_from_slice(&bytes);
        Some(())
    }

    /// Returns `true` iff every page in `[ptr, ptr + len)` is mapped and readable in the guest
    /// window. Used to fail closed before running any command in a stream (`#3329`).
    fn check_range(&mut self, ptr: u64, len: u64) -> bool {
        let Some(end) = ptr.checked_add(len) else {
            return false;
        };
        if len == 0 {
            return true;
        }
        let mut probe = [0u8; 1];
        let mut at = ptr;
        while at < end {
            if self.read_into(at, &mut probe).is_none() {
                return false;
            }
            let next = at.saturating_add(4096);
            if next <= at {
                break;
            }
            at = next;
        }
        self.read_into(end - 1, &mut probe).is_some()
    }
}

/// The surface a host binds: its size and format, which a guest's pipelines target.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SurfaceInfo {
    pub width: u32,
    pub height: u32,
    pub format: TextureFormat,
}

/// Where a readback stands.
pub enum Readback {
    Ready(Vec<u8>),
    Pending,
    /// None was asked for.
    None,
}

/// Why a backend could not run a stream at all.
pub enum Fault {
    /// The host has no adapter, or lost its device.
    NoDevice(String),
    /// An out-of-band guest-memory read (`WriteBufferFromGuest` / `WriteTextureFromGuest`) faulted.
    GuestFault(String),
}

/// What a host supplies: a GPU to run checked streams on.
pub trait Backend {
    /// Runs a stream that [`Session::check`] passed, in order.
    fn run(&mut self, cmds: &[Command<'_>]) -> Result<(), Fault>;

    /// Runs a checked stream that may include out-of-band guest-memory uploads (`#3329`).
    /// Backends that do not override this fall back to [`Self::run`].
    fn run_with_window(
        &mut self,
        cmds: &[Command<'_>],
        window: Option<&mut dyn Window>,
    ) -> Result<(), Fault> {
        let _ = window;
        self.run(cmds)
    }

    /// Takes the readback of `buffer` once it has arrived.
    fn readback(&mut self, buffer: Id) -> Readback;
    /// The surface, if the host bound one.
    fn surface(&mut self) -> Option<SurfaceInfo>;
    /// The first error WebGPU reported since the last call.
    fn take_error(&mut self) -> Option<String>;
}

/// The capability's state for one guest: its ids, its backend, and the first error not yet read.
pub struct Gpu<B> {
    pub session: Session,
    pub backend: B,
    error: Option<String>,
}

impl<B: Backend> Gpu<B> {
    pub fn new(backend: B) -> Self {
        Self::with_limits(backend, GpuLimits::default())
    }

    /// Creates a `Gpu` capability instance enforcing explicit [`GpuLimits`] (`#2330` B).
    pub fn with_limits(backend: B, limits: GpuLimits) -> Self {
        Gpu {
            session: Session::with_limits(limits),
            backend,
            error: None,
        }
    }

    /// Records the first unread error message and returns `errno`.
    pub fn record_error(&mut self, errno: i64, message: String) -> i64 {
        self.error.get_or_insert(message);
        errno
    }

    fn fail(&mut self, errno: i64, message: String) -> i64 {
        self.record_error(errno, message)
    }

    /// Answers one op. `args` are its arguments; `window`, the guest's window.
    pub fn call(&mut self, op: u32, args: &[i64], window: Option<&mut dyn Window>) -> i64 {
        let a = |i: usize| args.get(i).copied().unwrap_or(0);
        let Some(window) = window else {
            return errno::EFAULT;
        };
        match op {
            op::SUBMIT => {
                let (ptr, len) = (a(0), a(1));
                if !(0..=command::MAX_STREAM as i64).contains(&len) {
                    return self.fail(errno::EINVAL, format!("a stream of {len} bytes"));
                }
                let Some(stream) = window.read(ptr as u64, len as u64) else {
                    return errno::EFAULT;
                };
                self.submit_with_window(&stream, Some(window))
            }
            op::READ => {
                let (buffer, ptr, len) = (a(0), a(1), a(2));
                if !(0..=u32::MAX as i64).contains(&buffer) || len < 0 {
                    return errno::EINVAL;
                }
                match self.backend.readback(buffer as Id) {
                    Readback::Ready(bytes) => {
                        self.session.complete_readback(buffer as Id);
                        let n = bytes.len().min(len as usize);
                        if window.write(ptr as u64, &bytes[..n]).is_none() {
                            return errno::EFAULT;
                        }
                        bytes.len() as i64
                    }
                    Readback::Pending => errno::EAGAIN,
                    Readback::None => {
                        self.session.complete_readback(buffer as Id);
                        errno::ENOENT
                    }
                }
            }
            op::ERROR => {
                let (ptr, cap) = (a(0), a(1));
                let Some(message) = self.error.take().or_else(|| self.backend.take_error()) else {
                    return 0;
                };
                let n = message.len().min(cap.max(0) as usize);
                if window.write(ptr as u64, &message.as_bytes()[..n]).is_none() {
                    return errno::EFAULT;
                }
                message.len() as i64
            }
            op::SURFACE => {
                let Some(s) = self.backend.surface() else {
                    return errno::ENODEV;
                };
                let mut b = [0u8; 16];
                b[..4].copy_from_slice(&s.width.to_le_bytes());
                b[4..8].copy_from_slice(&s.height.to_le_bytes());
                b[8..12].copy_from_slice(&s.format.code().to_le_bytes());
                if window.write(a(0) as u64, &b).is_none() {
                    return errno::EFAULT;
                }
                0
            }
            _ => errno::EINVAL,
        }
    }

    /// Decodes, checks and runs one stream without an out-of-band guest window.
    pub fn submit(&mut self, stream: &[u8]) -> i64 {
        self.submit_with_window(stream, None)
    }

    /// Decodes, checks (including every out-of-band guest-memory range), and runs one stream.
    /// Any decode, validation, or guest-memory bounds failure leaves [`Self::session`] unchanged
    /// and executes zero commands (`#3329`).
    pub fn submit_with_window(
        &mut self,
        stream: &[u8],
        mut window: Option<&mut dyn Window>,
    ) -> i64 {
        let cmds = match decode(stream) {
            Ok(c) => c,
            Err(e) => {
                return self.fail(
                    errno::EINVAL,
                    format!("command {} (code {}): {}", e.index, e.command, e.what),
                )
            }
        };
        if self.backend.surface().is_none() {
            if let Some(i) = cmds
                .iter()
                .position(|c| matches!(c, Command::Acquire { .. }))
            {
                return self.fail(
                    errno::EINVAL,
                    format!("command {i} (acquire): the host bound no surface"),
                );
            }
        }
        // Fail closed on missing window or OOB/unmapped guest-memory slices BEFORE `session.check`
        // mutates any live-object state. Size/overflow/zero-length errors still fall through to
        // `session.check` so they report `EINVAL` consistently.
        for (i, c) in cmds.iter().enumerate() {
            let (guest_ptr, len) = match c {
                Command::WriteBufferFromGuest { guest_ptr, len, .. }
                | Command::WriteTextureFromGuest { guest_ptr, len, .. } => (*guest_ptr, *len),
                _ => continue,
            };
            if len == 0 || len > command::MAX_STREAM as u64 || guest_ptr.checked_add(len).is_none()
            {
                continue;
            }
            let Some(w) = window.as_mut() else {
                return self.fail(
                    errno::EINVAL,
                    format!(
                        "command {i} ({}): guest-memory write requires a guest window",
                        c.name()
                    ),
                );
            };
            if !w.check_range(guest_ptr, len) {
                return self.fail(
                    errno::EFAULT,
                    format!(
                        "command {i} ({}): guest range [{guest_ptr:#x}, +{len}) is outside the window",
                        c.name()
                    ),
                );
            }
        }
        if let Err(r) = self.session.check(&cmds) {
            let err = match r.kind {
                RefusalKind::Invalid => errno::EINVAL,
                RefusalKind::OutOfMemory => errno::ENOMEM,
            };
            return self.fail(
                err,
                format!("command {} ({}): {}", r.index, r.command, r.what),
            );
        }
        match self.backend.run_with_window(&cmds, window) {
            Ok(()) => 0,
            Err(Fault::NoDevice(why)) => self.fail(errno::ENODEV, why),
            Err(Fault::GuestFault(why)) => self.fail(errno::EFAULT, why),
        }
    }
}

#[cfg(test)]
mod tests;
