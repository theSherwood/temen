//! **The `webgpu` capability natively, over [`wgpu`]** (`DESIGN.md` §17, #2665).
//!
//! The protocol is `temen-gpu`'s, which the browser's capability shares: a guest submits command
//! streams that name objects by its own ids, and [`temen_gpu::Gpu`] decodes and checks each one
//! before any of it runs. This crate is the [`Backend`] that then runs it on a wgpu device, and the
//! `HostCap` that grants it, [`webgpu_cap`], with the `cap` feature, which is on by default. The host holds the device; the guest only ever passes data
//! (validation, not raw access, is the boundary, §2a), and wgpu validates what the protocol leaves
//! to WebGPU.
//!
//! - **The device** is made on first use: a hardware adapter if the host has one, else a software
//!   one (lavapipe), which is what tests and CI run on. With none, every submit says `-ENODEV`.
//! - **Errors** never panic the host. wgpu's own validation errors are recorded for the guest's
//!   `error` op, and a panic inside wgpu, which the protocol's checks exist to rule out, loses the
//!   device rather than the host.
//! - **The surface** is what [`Surface`] binds: the embedder's window, which each present shows
//!   (#2837), or an offscreen texture of the host's, which each present reads back into [`Frames`],
//!   so a test sees exactly what was presented. Either follows a [`Size`] the embedder keeps current,
//!   as a page's canvas follows its element: the `surface` op reports the size, and the next acquire
//!   gives a texture of it. A frame the surface cannot give never fails the guest's stream: a
//!   stand-in takes its place, present shows nothing, and the `error` op says why.
//!
//! Kept in its own workspace-excluded crate (like `temen-llvm`) so the heavy `wgpu` dependency
//! never enters the default build.

pub mod wgsl;

#[cfg(feature = "cap")]
use std::collections::HashMap;
use std::num::NonZeroU64;
use std::panic::{catch_unwind, AssertUnwindSafe};
#[cfg(feature = "cap")]
use std::sync::atomic::AtomicU64 as CapAtomicU64;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicU8, Ordering};
#[cfg(feature = "cap")]
use std::sync::Condvar;
use std::sync::{Arc, Mutex};

use temen_gpu::command::*;
use temen_gpu::enums::*;
use temen_gpu::{errno, Backend, Fault, Id, Readback, SurfaceInfo};
#[cfg(feature = "cap")]
use temen_gpu::{op, tex_op};
#[cfg(feature = "cap")]
use temen_kernel::{
    CapOutcome, ContextId, DomainControl, DomainId, GuestMem, WaitKey, WaitableId, WakeReason,
};
#[cfg(feature = "cap")]
use temen_runtime::{CapHandler, CapResult, OpParks};

/// Resource and work ceilings enforced on every host (`#2330` B, `#2839`).
pub use temen_gpu::GpuLimits;

/// What an embedder's window must be for [`Surface::Window`]: wgpu's, so that an embedder names
/// it without depending on wgpu itself. A winit window is one, as is anything with raw window and
/// display handles that is `Send` and `Sync`.
pub use wgpu::WindowHandle;

/// What a guest's frames are presented to.
#[derive(Clone)]
pub enum Surface {
    /// No surface: the `surface` op says `-ENODEV`, and a stream that acquires one is refused.
    None,
    /// A texture the host owns, of `size` and a 4-byte format; each present reads it back into
    /// `frames`.
    Offscreen {
        size: Size,
        format: TextureFormat,
        frames: Frames,
    },
    /// The embedder's window (#2837): each present shows a frame in it. `size` is the window's,
    /// which the embedder keeps current as it resizes. The format is the window's own, a 4-byte
    /// one unless the window offers none of those: `Bgra8Unorm` or `Rgba8Unorm` when the window
    /// offers either, as a browser's canvas prefers.
    Window {
        window: Arc<dyn WindowHandle>,
        size: Size,
    },
}

/// A surface's size in texels, which its embedder may change while a guest runs. The `surface` op
/// reports the size it holds then, and the next `acquire` gives a texture of it. A size with a
/// zero side, as a minimized window's, gives nothing to draw: `acquire` refuses until it grows.
#[derive(Clone)]
pub struct Size(Arc<AtomicU64>);

impl Size {
    pub fn new(width: u32, height: u32) -> Size {
        Size(Arc::new(AtomicU64::new(pack(width, height))))
    }
    pub fn set(&self, width: u32, height: u32) {
        self.0.store(pack(width, height), Ordering::Release);
    }
    pub fn get(&self) -> (u32, u32) {
        let s = self.0.load(Ordering::Acquire);
        ((s >> 32) as u32, s as u32)
    }
}

fn pack(width: u32, height: u32) -> u64 {
    (width as u64) << 32 | height as u64
}

/// The frames a guest has presented to an offscreen surface: the last one, and how many. An
/// embedder that needs each in turn, as a capture that stamps and keeps every frame does, gives
/// [`Frames::each`] a function to hand each to as it is presented.
#[derive(Clone, Default)]
pub struct Frames(Arc<Mutex<Shown>>);

#[derive(Default)]
struct Shown {
    count: u64,
    last: Option<Frame>,
    each: Option<Each>,
}

/// What [`Frames::each`] hands every frame to.
type Each = Box<dyn FnMut(&Frame) + Send>;

/// One presented frame: rows of `width` texels of 4 bytes each, top to bottom, in the surface's
/// format.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Frame {
    pub width: u32,
    pub height: u32,
    pub format: TextureFormat,
    pub texels: Vec<u8>,
}

impl Frames {
    /// Frames that also hand each frame to `f` as it is presented, on the thread presenting it.
    pub fn each(f: impl FnMut(&Frame) + Send + 'static) -> Frames {
        let shown = Shown {
            each: Some(Box::new(f)),
            ..Shown::default()
        };
        Frames(Arc::new(Mutex::new(shown)))
    }

    /// The number of frames presented, and the last.
    pub fn last(&self) -> (u64, Option<Frame>) {
        let s = self.0.lock().unwrap();
        (s.count, s.last.clone())
    }

    fn present(&self, frame: Frame) {
        let mut s = self.0.lock().unwrap();
        s.count += 1;
        if let Some(each) = &mut s.each {
            each(&frame);
        }
        s.last = Some(frame);
    }
}

/// Maximum number of unstaged read-only texture import tickets a single domain may hold pending
/// concurrently, preventing unbounded host-side growth.
#[cfg(feature = "cap")]
const MAX_STAGED_PER_DOMAIN: usize = 64;

/// Shared underlying WebGPU device, queue, and domain-scoped texture-export registry (`#3330`).
///
/// Domains granted capabilities from the same [`WebGpuHub`] share one `wgpu::Device` so a producer
/// domain can export a read-only offscreen texture capability and a sibling compositor domain can
/// sample it directly with zero CPU copies and zero GPU readback, while keeping each domain's
/// [`temen_gpu::Session`], ID namespace, readbacks, and validation errors isolated.
#[derive(Clone, Default)]
pub struct WebGpuHub {
    inner: Arc<HubInner>,
}

/// Distinct waitable namespace for `temen-webgpu` parking readback waits (`#2838`, disjoint from
/// `temen-posix`'s `1 << 48`, `StdPowerbox`'s `1 << 50`, and `temen-runtime`'s `1 << 62`).
#[cfg(feature = "cap")]
static NEXT_WEBGPU_WAITABLE: CapAtomicU64 = CapAtomicU64::new(1u64 << 51);

#[cfg(feature = "cap")]
struct ReadbackWait {
    waitable: WaitableId,
    key: WaitKey,
    ctl: Mutex<Option<DomainControl>>,
}

#[cfg(feature = "cap")]
impl ReadbackWait {
    fn new() -> Self {
        let waitable = WaitableId(NEXT_WEBGPU_WAITABLE.fetch_add(1, Ordering::Relaxed));
        ReadbackWait {
            waitable,
            key: WaitKey::Object(waitable),
            ctl: Mutex::new(None),
        }
    }

    fn set_ctl(&self, ctl: DomainControl) {
        *self.ctl.lock().unwrap_or_else(|e| e.into_inner()) = Some(ctl);
    }

    fn notify_all(&self) {
        let ctl = self.ctl.lock().unwrap_or_else(|e| e.into_inner()).clone();
        if let Some(ctl) = ctl {
            ctl.notify_object_all(self.waitable, WakeReason::Ready);
        }
    }
}

#[cfg(feature = "cap")]
struct PollerState {
    device: Option<wgpu::Device>,
    pokes: u64,
    shutdown: bool,
}

/// Lazy single background thread per [`WebGpuHub`] that calls `wgpu::Device::poll(Maintain::Wait)`
/// only while at least one guest context is parked on `op::WAIT` (`#2838`). Never holds `WgpuCap`'s
/// mutex while polling, sleeps on a `Condvar` when idle, and joins cleanly on hub drop.
#[cfg(feature = "cap")]
struct DevicePoller {
    shared: Arc<(Mutex<PollerState>, Condvar)>,
    thread: Mutex<Option<std::thread::JoinHandle<()>>>,
}

#[cfg(feature = "cap")]
impl Default for DevicePoller {
    fn default() -> Self {
        DevicePoller {
            shared: Arc::new((
                Mutex::new(PollerState {
                    device: None,
                    pokes: 0,
                    shutdown: false,
                }),
                Condvar::new(),
            )),
            thread: Mutex::new(None),
        }
    }
}

#[cfg(feature = "cap")]
impl DevicePoller {
    fn poke(&self, device: wgpu::Device) {
        {
            let mut st = self.shared.0.lock().unwrap_or_else(|e| e.into_inner());
            st.device = Some(device);
            st.pokes = st.pokes.wrapping_add(1);
            self.shared.1.notify_one();
        }
        let mut handle = self.thread.lock().unwrap_or_else(|e| e.into_inner());
        if handle.is_none() {
            let shared = Arc::clone(&self.shared);
            if let Ok(jh) = std::thread::Builder::new()
                .name("temen-wgpu-poll".into())
                .spawn(move || {
                    let mut seen = 0u64;
                    loop {
                        let dev = {
                            let mut st = shared.0.lock().unwrap_or_else(|e| e.into_inner());
                            while !st.shutdown && st.pokes == seen {
                                st = shared.1.wait(st).unwrap_or_else(|e| e.into_inner());
                            }
                            if st.shutdown {
                                break;
                            }
                            seen = st.pokes;
                            st.device.clone()
                        };
                        if let Some(dev) = dev {
                            let _ = dev.poll(wgpu::Maintain::Wait);
                        }
                    }
                })
            {
                *handle = Some(jh);
            }
        }
    }
}

#[cfg(feature = "cap")]
impl Drop for DevicePoller {
    fn drop(&mut self) {
        {
            let mut st = self.shared.0.lock().unwrap_or_else(|e| e.into_inner());
            st.shutdown = true;
            st.device = None;
            self.shared.1.notify_all();
        }
        if let Some(jh) = self.thread.lock().unwrap_or_else(|e| e.into_inner()).take() {
            let _ = jh.join();
        }
    }
}

struct HubInner {
    /// Optional window handle used to select a presentation-compatible adapter on first open.
    preferred_window: Option<Arc<dyn WindowHandle>>,
    /// Resource and work ceilings enforced for every domain on this hub (`#2330` B).
    limits: GpuLimits,
    device: Mutex<Option<Result<SharedDevice, String>>>,
    /// Serializes `push_error_scope` / `pop_error_scope` across domains sharing one `wgpu::Device`
    /// so validation/OOM errors are strictly attributed to the submitting domain.
    scope_lock: Mutex<()>,
    /// Domain-authenticated single-use import tickets: `(domain_id, ticket) -> ExportedTexture`.
    #[cfg(feature = "cap")]
    staged: Mutex<HashMap<(u64, u64), Arc<ExportedTexture>>>,
    #[cfg(feature = "cap")]
    next_ticket: CapAtomicU64,
    /// Lazy background poller driving `map_async` completion callbacks for `op::WAIT` (`#2838`).
    #[cfg(feature = "cap")]
    poller: DevicePoller,
}

impl Default for HubInner {
    fn default() -> Self {
        HubInner {
            preferred_window: None,
            limits: GpuLimits::default(),
            device: Mutex::new(None),
            scope_lock: Mutex::new(()),
            #[cfg(feature = "cap")]
            staged: Mutex::new(HashMap::new()),
            #[cfg(feature = "cap")]
            next_ticket: CapAtomicU64::new(1),
            #[cfg(feature = "cap")]
            poller: DevicePoller::default(),
        }
    }
}

#[derive(Clone)]
struct SharedDevice {
    instance: wgpu::Instance,
    adapter: wgpu::Adapter,
    device: wgpu::Device,
    queue: wgpu::Queue,
}

/// A read-only exported offscreen texture owned by a [`WebGpuHub`] (`#3330`).
///
/// Holds a `wgpu::Texture` reference so the underlying GPU resource remains valid even if the
/// producer domain exits or drops its local handle, until every importing domain drops its ref.
pub struct ExportedTexture {
    hub: Arc<HubInner>,
    texture: wgpu::Texture,
    width: u32,
    height: u32,
    format: TextureFormat,
    revoked: AtomicBool,
}

impl ExportedTexture {
    pub fn width(&self) -> u32 {
        self.width
    }
    pub fn height(&self) -> u32 {
        self.height
    }
    pub fn format(&self) -> TextureFormat {
        self.format
    }
    pub fn is_revoked(&self) -> bool {
        self.revoked.load(Ordering::Acquire)
    }
}

impl HubInner {
    fn open_device(
        &self,
        window: Option<&Arc<dyn WindowHandle>>,
    ) -> Result<(SharedDevice, Option<WindowSurface>), String> {
        let mut guard = self.device.lock().unwrap_or_else(|e| e.into_inner());
        let mut precreated_surface: Option<wgpu::Surface<'static>> = None;
        let shared = match guard.as_ref() {
            Some(Ok(d)) => d.clone(),
            Some(Err(e)) => return Err(e.clone()),
            None => {
                let compat_win = window.or(self.preferred_window.as_ref());
                let (d, surf) = SharedDevice::open(compat_win)?;
                if window.is_some() {
                    precreated_surface = surf;
                }
                *guard = Some(Ok(d.clone()));
                d
            }
        };
        drop(guard);
        let ws = match window {
            Some(w) => {
                let surface = match precreated_surface {
                    Some(s) => s,
                    None => shared
                        .instance
                        .create_surface(wgpu::SurfaceTarget::Window(Box::new(Arc::clone(w))))
                        .map_err(|e| format!("no surface for the window: {e}"))?,
                };
                Some(WindowSurface::new(surface, &shared.adapter)?)
            }
            None => None,
        };
        Ok((shared, ws))
    }

    #[cfg(feature = "cap")]
    fn stage_for_domain(&self, domain: u64, exp: Arc<ExportedTexture>) -> Result<u64, i64> {
        if exp.is_revoked() {
            return Err(errno::ENOENT);
        }
        let mut map = self.staged.lock().unwrap_or_else(|e| e.into_inner());
        let count = map.keys().filter(|(d, _)| *d == domain).count();
        if count >= MAX_STAGED_PER_DOMAIN {
            return Err(errno::ENOSPC);
        }
        let ticket = self.next_ticket.fetch_add(1, Ordering::Relaxed);
        map.insert((domain, ticket), exp);
        Ok(ticket)
    }

    #[cfg(feature = "cap")]
    fn take_staged(&self, domain: u64, ticket: u64) -> Option<Arc<ExportedTexture>> {
        let mut map = self.staged.lock().unwrap_or_else(|e| e.into_inner());
        let exp = map.remove(&(domain, ticket))?;
        if exp.is_revoked() {
            return None;
        }
        Some(exp)
    }

    fn purge_revoked(&self, _target: &Arc<ExportedTexture>) {
        #[cfg(feature = "cap")]
        {
            let mut map = self.staged.lock().unwrap_or_else(|e| e.into_inner());
            map.retain(|_, v| !Arc::ptr_eq(v, _target));
        }
    }
}

impl WebGpuHub {
    /// Creates a new shared WebGPU hub (suitable for offscreen surfaces and headless testing).
    pub fn new() -> Self {
        Self::default()
    }

    /// Creates a new shared WebGPU hub enforcing explicit [`GpuLimits`] (`#2330` B).
    pub fn with_limits(limits: GpuLimits) -> Self {
        WebGpuHub {
            inner: Arc::new(HubInner {
                limits,
                ..HubInner::default()
            }),
        }
    }

    /// Creates a new shared WebGPU hub whose shared adapter is selected to be compatible with
    /// `window` so a windowed compositor and offscreen producer domains share one `wgpu::Device`.
    pub fn with_window(window: Arc<dyn WindowHandle>) -> Self {
        WebGpuHub {
            inner: Arc::new(HubInner {
                preferred_window: Some(window),
                ..HubInner::default()
            }),
        }
    }

    /// Creates a new shared WebGPU hub bound to `window` and enforcing explicit [`GpuLimits`].
    pub fn with_window_and_limits(window: Arc<dyn WindowHandle>, limits: GpuLimits) -> Self {
        WebGpuHub {
            inner: Arc::new(HubInner {
                preferred_window: Some(window),
                limits,
                ..HubInner::default()
            }),
        }
    }

    /// The resource and work ceilings enforced on this hub.
    pub fn limits(&self) -> GpuLimits {
        self.inner.limits
    }

    /// Creates a `temen-runtime` [`CapHandler`] bound to `surface` and backed by this hub's shared
    /// device (for direct `CapRouter` wiring or `temen_run::webgpu::webgpu_cap`).
    #[cfg(feature = "cap")]
    pub fn cap_handler(&self, surface: Surface) -> Arc<dyn CapHandler> {
        Arc::new(WgpuCap {
            gpu: Mutex::new(temen_gpu::Gpu::with_limits(
                Wgpu::new_in_hub(self.clone(), surface),
                self.inner.limits,
            )),
            ctls: Mutex::new(HashMap::new()),
            default_ctl: Mutex::new(None),
            active_waits: Mutex::new(HashMap::new()),
        })
    }
}

#[cfg(feature = "cap")]
struct WgpuCap {
    gpu: Mutex<temen_gpu::Gpu<Wgpu>>,
    ctls: Mutex<HashMap<DomainId, DomainControl>>,
    default_ctl: Mutex<Option<DomainControl>>,
    /// Active `op::WAIT` keys mapped to `(domain, readback_state_atomic)` so `still_waiting` and
    /// `has_in_flight_for_domain` never touch `self.gpu` (`#2838`).
    active_waits: Mutex<HashMap<WaitKey, (DomainId, Arc<AtomicU8>)>>,
}

#[cfg(feature = "cap")]
impl WgpuCap {
    fn ctl_for(&self, domain: DomainId) -> Option<DomainControl> {
        if let Some(c) = self
            .ctls
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(&domain)
            .cloned()
        {
            return Some(c);
        }
        self.default_ctl
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }

    fn wait_readback(&self, domain: DomainId, args: &[i64]) -> CapOutcome {
        let raw_buf = args.first().copied().unwrap_or(-1);
        if !(0..=u32::MAX as i64).contains(&raw_buf) {
            return CapOutcome::Ready(vec![errno::EINVAL]);
        }
        let buf = raw_buf as Id;
        let mut gpu = self.gpu.lock().unwrap_or_else(|e| e.into_inner());
        let Some(i) = gpu.backend.pending.iter().position(|p| p.buffer == buf) else {
            return CapOutcome::Ready(vec![errno::ENOENT]);
        };
        if let Some(Ok(d)) = &gpu.backend.device {
            let _ = d.device.poll(wgpu::Maintain::Poll);
        }
        let state_now = gpu.backend.pending[i].state.load(Ordering::Acquire);
        if state_now == 1 {
            let key = gpu.backend.pending[i].wait.key;
            self.active_waits
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .remove(&key);
            return CapOutcome::Ready(vec![0]);
        }
        if state_now != 0 {
            let p = gpu.backend.pending.remove(i);
            self.active_waits
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .remove(&p.wait.key);
            gpu.backend
                .error
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .get_or_insert_with(|| format!("the readback of buffer {buf} failed"));
            gpu.session.complete_readback(buf);
            return CapOutcome::Ready(vec![errno::ENOENT]);
        }
        // Still pending (`state == 0`): park if a `DomainControl` is bound, otherwise fall back
        // to blocking `Maintain::Wait` (standalone non-runtime `call`).
        let key = gpu.backend.pending[i].wait.key;
        let state_arc = Arc::clone(&gpu.backend.pending[i].state);
        if let Some(ctl) = self.ctl_for(domain) {
            gpu.backend.pending[i].wait.set_ctl(ctl);
            self.active_waits
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .insert(key, (domain, Arc::clone(&state_arc)));
            let post = state_arc.load(Ordering::Acquire);
            if post == 1 {
                self.active_waits
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .remove(&key);
                return CapOutcome::Ready(vec![0]);
            }
            if post != 0 {
                let p = gpu.backend.pending.remove(i);
                self.active_waits
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .remove(&p.wait.key);
                gpu.backend
                    .error
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .get_or_insert_with(|| format!("the readback of buffer {buf} failed"));
                gpu.session.complete_readback(buf);
                return CapOutcome::Ready(vec![errno::ENOENT]);
            }
            let dev_and_hub = gpu
                .backend
                .device
                .as_ref()
                .and_then(|r| r.as_ref().ok())
                .map(|d| (d.device.clone(), Arc::clone(&gpu.backend.hub.inner)));
            drop(gpu);
            if let Some((dev, hub)) = dev_and_hub {
                hub.poller.poke(dev);
            }
            return CapOutcome::Park {
                key,
                deadline: None,
                interruptible: true,
            };
        }
        let dev = gpu
            .backend
            .device
            .as_ref()
            .and_then(|r| r.as_ref().ok())
            .map(|d| d.device.clone());
        drop(gpu);
        if let Some(dev) = dev {
            let _ = dev.poll(wgpu::Maintain::Wait);
        }
        if state_arc.load(Ordering::Acquire) == 1 {
            CapOutcome::Ready(vec![0])
        } else {
            CapOutcome::Ready(vec![errno::ENOENT])
        }
    }
}

#[cfg(feature = "cap")]
struct GpuTextureCap(Arc<ExportedTexture>);

#[cfg(feature = "cap")]
impl CapHandler for GpuTextureCap {
    fn call(
        &self,
        _domain: DomainId,
        _ctx: ContextId,
        _handle: i32,
        _type_id: u32,
        _op: u32,
        _args: &[i64],
        _mem: Option<&dyn GuestMem>,
    ) -> CapOutcome {
        CapOutcome::Ready(vec![errno::EINVAL])
    }

    fn call_ex(
        &self,
        domain: DomainId,
        _ctx: ContextId,
        handle: i32,
        _type_id: u32,
        op: u32,
        args: &[i64],
        mem: Option<&dyn GuestMem>,
    ) -> CapResult {
        let a = |i: usize| args.get(i).copied().unwrap_or(0);
        match op {
            tex_op::INFO => {
                let Some(m) = mem else {
                    return CapResult::ready1(errno::EFAULT);
                };
                let mut b = [0u8; 16];
                b[..4].copy_from_slice(&self.0.width.to_le_bytes());
                b[4..8].copy_from_slice(&self.0.height.to_le_bytes());
                b[8..12].copy_from_slice(&self.0.format.code().to_le_bytes());
                let flags: u32 = u32::from(self.0.is_revoked());
                b[12..16].copy_from_slice(&flags.to_le_bytes());
                if m.write_bytes(a(0) as u64, &b).is_err() {
                    return CapResult::ready1(errno::EFAULT);
                }
                CapResult::ready1(0)
            }
            tex_op::STAGE => {
                match self
                    .0
                    .hub
                    .stage_for_domain(u64::from(domain.0), Arc::clone(&self.0))
                {
                    Ok(ticket) => CapResult::ready1(ticket as i64),
                    Err(e) => CapResult::ready1(e),
                }
            }
            tex_op::CLOSE => CapResult::CloseHandleAndReturn { handle, result: 0 },
            _ => CapResult::ready1(errno::EINVAL),
        }
    }
}

#[cfg(feature = "cap")]
impl CapHandler for WgpuCap {
    fn call(
        &self,
        domain: DomainId,
        _ctx: ContextId,
        _handle: i32,
        _type_id: u32,
        op_code: u32,
        args: &[i64],
        mem: Option<&dyn GuestMem>,
    ) -> CapOutcome {
        if op_code == op::WAIT {
            return self.wait_readback(domain, args);
        }
        let mut gpu = self.gpu.lock().unwrap_or_else(|e| e.into_inner());
        let r = match mem {
            Some(m) => gpu.call(op_code, args, Some(&mut Window(m))),
            None => gpu.call(op_code, args, None),
        };
        CapOutcome::Ready(vec![r])
    }

    fn call_ex(
        &self,
        domain: DomainId,
        _ctx: ContextId,
        _handle: i32,
        _type_id: u32,
        op_code: u32,
        args: &[i64],
        mem: Option<&dyn GuestMem>,
    ) -> CapResult {
        if op_code == op::WAIT {
            return CapResult::Kernel(self.wait_readback(domain, args));
        }
        let a = |i: usize| args.get(i).copied().unwrap_or(0);
        let mut gpu = self.gpu.lock().unwrap_or_else(|e| e.into_inner());
        match op_code {
            op::EXPORT_TEXTURE => {
                let raw_id = a(0);
                if !(1..temen_gpu::session::MAX_IDS as i64).contains(&raw_id) {
                    return CapResult::ready1(
                        gpu.record_error(
                            errno::EINVAL,
                            "export_texture: invalid texture id".into(),
                        ),
                    );
                }
                let id = raw_id as Id;
                if gpu.session.acquired().is_some_and(|(t, _)| t == id) {
                    return CapResult::ready1(gpu.record_error(
                        errno::EINVAL,
                        "export_texture: cannot export the acquired surface texture".into(),
                    ));
                }
                if gpu.session.is_read_only(id) {
                    return CapResult::ready1(gpu.record_error(
                        errno::EINVAL,
                        "export_texture: cannot re-export an imported read-only texture".into(),
                    ));
                }
                let Some(usage) = gpu.session.texture_usage(id) else {
                    return CapResult::ready1(gpu.record_error(
                        errno::EINVAL,
                        "export_texture: id does not name a live texture".into(),
                    ));
                };
                if usage & texture_usage::TEXTURE_BINDING == 0
                    || usage & texture_usage::STORAGE_BINDING != 0
                {
                    return CapResult::ready1(gpu.record_error(
                        errno::EINVAL,
                        "export_texture: texture must have TEXTURE_BINDING and must not have STORAGE_BINDING"
                            .into(),
                    ));
                }
                match gpu.backend.export_texture(id) {
                    Ok(exp) => CapResult::MintHostCap(Arc::new(GpuTextureCap(exp))),
                    Err((e, msg)) => CapResult::ready1(gpu.record_error(e, msg)),
                }
            }
            op::IMPORT_TEXTURE => {
                let (ticket, raw_tex, raw_view) = (a(0), a(1), a(2));
                if ticket <= 0
                    || !(1..temen_gpu::session::MAX_IDS as i64).contains(&raw_tex)
                    || !(1..temen_gpu::session::MAX_IDS as i64).contains(&raw_view)
                {
                    return CapResult::ready1(gpu.record_error(
                        errno::EINVAL,
                        "import_texture: invalid ticket or object ids".into(),
                    ));
                }
                let (dst_tex, dst_view) = (raw_tex as Id, raw_view as Id);
                let Some(exp) = gpu
                    .backend
                    .hub
                    .inner
                    .take_staged(u64::from(domain.0), ticket as u64)
                else {
                    return CapResult::ready1(gpu.record_error(
                        errno::ENOENT,
                        "import_texture: unknown, cross-domain, or revoked texture ticket".into(),
                    ));
                };
                if let Err(why) = gpu.session.import_texture(dst_tex, dst_view) {
                    return CapResult::ready1(
                        gpu.record_error(errno::EINVAL, format!("import_texture: {why}")),
                    );
                }
                if let Err((e, msg)) = gpu.backend.import_texture(exp, dst_tex, dst_view) {
                    return CapResult::ready1(gpu.record_error(e, msg));
                }
                CapResult::ready1(0)
            }
            op::REVOKE_TEXTURE => {
                let raw_id = a(0);
                if !(1..temen_gpu::session::MAX_IDS as i64).contains(&raw_id) {
                    return CapResult::ready1(
                        gpu.record_error(
                            errno::EINVAL,
                            "revoke_texture: invalid texture id".into(),
                        ),
                    );
                }
                match gpu.backend.revoke_texture(raw_id as Id) {
                    Ok(()) => CapResult::ready1(0),
                    Err((e, msg)) => CapResult::ready1(gpu.record_error(e, msg)),
                }
            }
            _ => {
                let r = match mem {
                    Some(m) => gpu.call(op_code, args, Some(&mut Window(m))),
                    None => gpu.call(op_code, args, None),
                };
                CapResult::ready1(r)
            }
        }
    }

    fn bind_control(&self, domain: DomainId, ctl: DomainControl) {
        self.ctls
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(domain, ctl.clone());
        let mut def = self.default_ctl.lock().unwrap_or_else(|e| e.into_inner());
        if def.is_none() {
            *def = Some(ctl);
        }
    }

    fn still_waiting(&self, key: WaitKey) -> bool {
        let waits = self.active_waits.lock().unwrap_or_else(|e| e.into_inner());
        match waits.get(&key) {
            Some((_, state)) => state.load(Ordering::Acquire) == 0,
            None => true,
        }
    }

    fn has_in_flight_for_domain(&self, domain: DomainId) -> bool {
        let mut waits = self.active_waits.lock().unwrap_or_else(|e| e.into_inner());
        waits.retain(|_, (_, state)| state.load(Ordering::Acquire) == 0);
        waits.values().any(|(d, _)| *d == domain)
    }

    fn handler_parks(&self, _handle: i32, _type_id: u32) -> OpParks {
        OpParks::OnHost
    }

    fn cap_op_parks(&self, _type_id: u32, op_code: u32) -> Option<OpParks> {
        Some(if op_code == op::WAIT {
            OpParks::OnHost
        } else {
            OpParks::Never
        })
    }
}

/// Whether this host has an adapter, hardware or software.
pub fn adapter_available() -> bool {
    SharedDevice::open(None).is_ok()
}

/// The guest's window, as the protocol reaches it.
#[cfg(feature = "cap")]
struct Window<'m>(&'m dyn GuestMem);

#[cfg(feature = "cap")]
impl temen_gpu::Window for Window<'_> {
    fn read(&mut self, ptr: u64, len: u64) -> Option<Vec<u8>> {
        self.0.read_vec(ptr, len).ok()
    }
    fn write(&mut self, ptr: u64, bytes: &[u8]) -> Option<()> {
        self.0.write_bytes(ptr, bytes).ok()
    }
    fn read_into(&mut self, ptr: u64, dst: &mut [u8]) -> Option<()> {
        self.0.read_bytes(ptr, dst).ok()
    }
    fn check_range(&mut self, ptr: u64, len: u64) -> bool {
        let Some(end) = ptr.checked_add(len) else {
            return false;
        };
        if len == 0 {
            return true;
        }
        if end > self.0.reserved_size() {
            return false;
        }
        let step = self.0.page_size().max(1);
        let mut probe = [0u8; 1];
        let mut at = ptr;
        while at < end {
            if self.0.read_bytes(at, &mut probe).is_err() {
                return false;
            }
            let next = at.saturating_add(step);
            if next <= at {
                break;
            }
            at = next;
        }
        self.0.read_bytes(end - 1, &mut probe).is_ok()
    }
}

struct Device {
    device: wgpu::Device,
    queue: wgpu::Queue,
    /// The window's surface, for a [`Surface::Window`].
    window: Option<WindowSurface>,
}

/// A window's surface, as the device presents to it.
struct WindowSurface {
    surface: wgpu::Surface<'static>,
    /// The format and usages it is configured with, and the size it was last configured at:
    /// `(0, 0)` until the first acquire.
    format: wgpu::TextureFormat,
    usage: wgpu::TextureUsages,
    alpha: wgpu::CompositeAlphaMode,
    configured: (u32, u32),
    /// The frame acquired and not yet presented.
    frame: Option<wgpu::SurfaceTexture>,
}

impl SharedDevice {
    /// A hardware adapter if there is one, else a software one; for a window, one that can present
    /// to it.
    fn open(
        window: Option<&Arc<dyn WindowHandle>>,
    ) -> Result<(SharedDevice, Option<wgpu::Surface<'static>>), String> {
        pollster::block_on(async {
            let instance = wgpu::Instance::default();
            let surface = match window {
                Some(w) => Some(
                    instance
                        .create_surface(wgpu::SurfaceTarget::Window(Box::new(Arc::clone(w))))
                        .map_err(|e| format!("no surface for the window: {e}"))?,
                ),
                None => None,
            };
            let mut adapter = None;
            for fallback in [false, true] {
                adapter = instance
                    .request_adapter(&wgpu::RequestAdapterOptions {
                        power_preference: wgpu::PowerPreference::HighPerformance,
                        force_fallback_adapter: fallback,
                        compatible_surface: surface.as_ref(),
                    })
                    .await;
                if adapter.is_some() {
                    break;
                }
            }
            let adapter =
                adapter.ok_or("no WebGPU adapter: install a Vulkan driver, such as lavapipe")?;
            let (device, queue) = adapter
                .request_device(&wgpu::DeviceDescriptor::default(), None)
                .await
                .map_err(|e| format!("no WebGPU device: {e}"))?;
            // Validation and OOM errors are captured per-submit via `push_error_scope` /
            // `pop_error_scope` so domains sharing a hub never see each other's errors; install a
            // silent fallback so no uncaptured error can ever panic the host.
            device.on_uncaptured_error(Box::new(|_| {}));
            Ok((
                SharedDevice {
                    instance,
                    adapter,
                    device,
                    queue,
                },
                surface,
            ))
        })
    }
}

impl WindowSurface {
    /// The window's surface, in the format a guest will be told: a 4-byte unorm one where the
    /// window offers it, else the first the protocol names.
    fn new(surface: wgpu::Surface<'static>, adapter: &wgpu::Adapter) -> Result<Self, String> {
        let caps = surface.get_capabilities(adapter);
        let named = |f: &&wgpu::TextureFormat| protocol_format(**f).is_some();
        let format = caps
            .formats
            .iter()
            .find(|f| {
                matches!(
                    f,
                    wgpu::TextureFormat::Bgra8Unorm | wgpu::TextureFormat::Rgba8Unorm
                )
            })
            .or_else(|| caps.formats.iter().find(named))
            .copied()
            .ok_or("the window offers no format the protocol names")?;
        // A guest that reads its frame back copies from it, where the window allows that.
        let usage =
            wgpu::TextureUsages::RENDER_ATTACHMENT | (caps.usages & wgpu::TextureUsages::COPY_SRC);
        let alpha = if caps.alpha_modes.contains(&wgpu::CompositeAlphaMode::Opaque) {
            wgpu::CompositeAlphaMode::Opaque
        } else {
            caps.alpha_modes[0]
        };
        Ok(WindowSurface {
            surface,
            format,
            usage,
            alpha,
            configured: (0, 0),
            frame: None,
        })
    }

    fn configure(&mut self, device: &wgpu::Device, (width, height): (u32, u32)) {
        self.surface.configure(
            device,
            &wgpu::SurfaceConfiguration {
                usage: self.usage,
                format: self.format,
                width,
                height,
                present_mode: wgpu::PresentMode::Fifo,
                desired_maximum_frame_latency: 2,
                alpha_mode: self.alpha,
                view_formats: vec![],
            },
        );
        self.configured = (width, height);
    }

    /// The window's next frame at `size`, configuring the surface first if the size changed. A
    /// surface that is outdated or lost is configured again once; a second failure is the guest's
    /// to read.
    fn acquire(
        &mut self,
        device: &wgpu::Device,
        size: (u32, u32),
    ) -> Result<wgpu::Texture, String> {
        if self.configured != size {
            self.configure(device, size);
        }
        let frame = match self.surface.get_current_texture() {
            Err(wgpu::SurfaceError::Outdated | wgpu::SurfaceError::Lost) => {
                self.configure(device, size);
                self.surface.get_current_texture()
            }
            r => r,
        }
        .map_err(|e| format!("the window gave no frame: {e}"))?;
        let texture = frame.texture.clone();
        self.frame = Some(frame);
        Ok(texture)
    }
}

/// What an id names on the device.
enum Obj {
    Free,
    Buffer(wgpu::Buffer),
    Texture {
        texture: wgpu::Texture,
        format: TextureFormat,
        exported: Option<Arc<ExportedTexture>>,
    },
    ImportedTexture(Arc<ExportedTexture>),
    View(wgpu::TextureView),
    Sampler(wgpu::Sampler),
    Module(wgpu::ShaderModule),
    Render(wgpu::RenderPipeline),
    Compute(wgpu::ComputePipeline),
    Layout(wgpu::BindGroupLayout),
    Group(wgpu::BindGroup),
}

/// A readback on its way: the host's staging buffer, and whether its map has finished (0 not yet,
/// 1 done, 2 failed).
struct Pending {
    buffer: Id,
    staging: wgpu::Buffer,
    state: Arc<AtomicU8>,
    #[cfg(feature = "cap")]
    wait: Arc<ReadbackWait>,
}

/// The [`Backend`] over wgpu, bound to a [`Surface`]. [`webgpu_cap`] grants one to each guest. A
/// host that runs the protocol in-process, with no guest, such as a native compositor's tests, drives
/// `temen_gpu::Gpu::new(Wgpu::new(surface))` itself: the same checks, device and surfaces.
pub struct Wgpu {
    hub: WebGpuHub,
    surface: Surface,
    device: Option<Result<Device, String>>,
    objs: Vec<Obj>,
    pending: Vec<Pending>,
    /// Reusable staging buffer for `WriteTextureFromGuest` (and unaligned `WriteBufferFromGuest`)
    /// so repeated guest-memory uploads avoid per-frame heap allocations (`#3329`).
    upload_scratch: Vec<u8>,
    /// The offscreen surface's texture, made on the first acquire and again when its size changes.
    offscreen: Option<wgpu::Texture>,
    /// Whether the texture acquired is the surface's, which present shows, rather than a stand-in
    /// for a frame the surface could not give.
    shown: bool,
    /// Number of command-encoder submits pushed since the last device queue drain (`#2330` B.3).
    in_flight_submits: u32,
    /// The first error wgpu reported since the guest last asked.
    error: Arc<Mutex<Option<String>>>,
}

impl Wgpu {
    pub fn new(surface: Surface) -> Self {
        let hub = match &surface {
            Surface::Window { window, .. } => WebGpuHub::with_window(Arc::clone(window)),
            _ => WebGpuHub::new(),
        };
        Self::new_in_hub(hub, surface)
    }

    /// Creates a `Wgpu` backend sharing its underlying `wgpu::Device` with other backends on `hub`
    /// (`#3330`).
    pub fn new_in_hub(hub: WebGpuHub, surface: Surface) -> Self {
        Wgpu {
            hub,
            surface,
            device: None,
            objs: Vec::new(),
            pending: Vec::new(),
            upload_scratch: Vec::new(),
            offscreen: None,
            shown: false,
            in_flight_submits: 0,
            error: Arc::default(),
        }
    }

    fn device(&mut self) -> Result<(), Fault> {
        let window = match &self.surface {
            Surface::Window { window, .. } => Some(window),
            _ => None,
        };
        let hub = &self.hub.inner;
        let d = self.device.get_or_insert_with(|| {
            hub.open_device(window).map(|(shared, window)| Device {
                device: shared.device,
                queue: shared.queue,
                window,
            })
        });
        match d {
            Ok(_) => Ok(()),
            Err(why) => Err(Fault::NoDevice(why.clone())),
        }
    }

    fn set(&mut self, id: Id, obj: Obj) {
        let i = id as usize;
        if i >= self.objs.len() {
            self.objs.resize_with(i + 1, || Obj::Free);
        }
        self.objs[i] = obj;
    }

    fn get_texture(&self, id: Id) -> &wgpu::Texture {
        match &self.objs[id as usize] {
            Obj::Texture { texture, .. } => texture,
            Obj::ImportedTexture(exp) => &exp.texture,
            _ => panic!("id {id} is not a live Texture"),
        }
    }

    /// Exports a live local texture `id` as a read-only [`ExportedTexture`] shareable with sibling
    /// domains on the same [`WebGpuHub`] (`#3330`).
    pub fn export_texture(&mut self, id: Id) -> Result<Arc<ExportedTexture>, (i64, String)> {
        if let Err(Fault::NoDevice(why) | Fault::GuestFault(why)) = self.device() {
            return Err((errno::ENODEV, why));
        }
        let hub = Arc::clone(&self.hub.inner);
        let Some(Obj::Texture {
            texture,
            format,
            exported,
        }) = self.objs.get_mut(id as usize)
        else {
            return Err((
                errno::EINVAL,
                format!("export_texture: id {id} is not a local texture"),
            ));
        };
        if let Some(exp) = exported.as_ref() {
            if !exp.is_revoked() {
                return Ok(Arc::clone(exp));
            }
        }
        let exp = Arc::new(ExportedTexture {
            hub,
            texture: texture.clone(),
            width: texture.width(),
            height: texture.height(),
            format: *format,
            revoked: AtomicBool::new(false),
        });
        *exported = Some(Arc::clone(&exp));
        Ok(exp)
    }

    /// Imports a read-only [`ExportedTexture`] into `(dst_texture, dst_view)` on this backend
    /// (`#3330`). Caller must have registered `(dst_texture, dst_view)` in `Session::import_texture`.
    pub fn import_texture(
        &mut self,
        exp: Arc<ExportedTexture>,
        dst_texture: Id,
        dst_view: Id,
    ) -> Result<(), (i64, String)> {
        if !Arc::ptr_eq(&exp.hub, &self.hub.inner) {
            return Err((
                errno::EINVAL,
                "import_texture: texture belongs to a different WebGpuHub".into(),
            ));
        }
        if exp.is_revoked() {
            return Err((errno::ENOENT, "import_texture: texture was revoked".into()));
        }
        if let Err(Fault::NoDevice(why) | Fault::GuestFault(why)) = self.device() {
            return Err((errno::ENODEV, why));
        }
        let view = exp.texture.create_view(&Default::default());
        self.set(dst_texture, Obj::ImportedTexture(exp));
        self.set(dst_view, Obj::View(view));
        Ok(())
    }

    /// Revokes any read-only export of local texture `id`, causing future staging/imports to fail
    /// closed (`#3330`).
    pub fn revoke_texture(&mut self, id: Id) -> Result<(), (i64, String)> {
        let Some(Obj::Texture {
            exported: Some(exp),
            ..
        }) = self.objs.get_mut(id as usize)
        else {
            return Err((
                errno::ENOENT,
                format!("revoke_texture: texture {id} has no export"),
            ));
        };
        exp.revoked.store(true, Ordering::Release);
        self.hub.inner.purge_revoked(exp);
        Ok(())
    }
}

// What the session's checks guarantee: each id names a live object of the kind its command
// expects. A broken guarantee panics, which `run` turns into a lost device.
macro_rules! get {
    ($self:ident, $kind:ident, $id:expr) => {
        match &$self.objs[$id as usize] {
            Obj::$kind(o) => o,
            _ => panic!("id {} is not a live {}", $id, stringify!($kind)),
        }
    };
}

impl Backend for Wgpu {
    fn run(&mut self, cmds: &[Command<'_>]) -> Result<(), Fault> {
        self.run_with_window(cmds, None)
    }

    fn run_with_window(
        &mut self,
        cmds: &[Command<'_>],
        window: Option<&mut dyn temen_gpu::Window>,
    ) -> Result<(), Fault> {
        self.device()?;
        let hub_inner = Arc::clone(&self.hub.inner);
        let scope_guard = hub_inner
            .scope_lock
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let dev_handle = self.dev().device.clone();
        dev_handle.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
        dev_handle.push_error_scope(wgpu::ErrorFilter::Validation);
        let ran = catch_unwind(AssertUnwindSafe(|| self.execute(cmds, window)));
        let val_err = pollster::block_on(dev_handle.pop_error_scope());
        let oom_err = pollster::block_on(dev_handle.pop_error_scope());
        drop(scope_guard);
        for err in [val_err, oom_err].into_iter().flatten() {
            self.error
                .lock()
                .unwrap()
                .get_or_insert_with(|| err.to_string());
        }
        match ran {
            Ok(res) => res,
            Err(panic) => {
                let why = panic
                    .downcast_ref::<String>()
                    .cloned()
                    .or_else(|| panic.downcast_ref::<&str>().map(|s| s.to_string()))
                    .unwrap_or_default();
                let why = format!("the WebGPU device failed, and is lost: {why}");
                self.device = Some(Err(why.clone()));
                Err(Fault::NoDevice(why))
            }
        }
    }

    fn readback(&mut self, buffer: Id) -> Readback {
        let Some(i) = self.pending.iter().position(|p| p.buffer == buffer) else {
            return Readback::None;
        };
        if let Some(Ok(d)) = &self.device {
            let _ = d.device.poll(wgpu::Maintain::Poll);
        }
        match self.pending[i].state.load(Ordering::Acquire) {
            0 => Readback::Pending,
            1 => {
                let p = self.pending.remove(i);
                let bytes = p.staging.slice(..).get_mapped_range().to_vec();
                p.staging.unmap();
                Readback::Ready(bytes)
            }
            _ => {
                self.pending.remove(i);
                self.error
                    .lock()
                    .unwrap()
                    .get_or_insert_with(|| format!("the readback of buffer {buffer} failed"));
                Readback::None
            }
        }
    }

    fn surface(&mut self) -> Option<SurfaceInfo> {
        let ((width, height), format) = match &self.surface {
            Surface::None => return None,
            Surface::Offscreen { size, format, .. } => (size.get(), *format),
            // The window's format is known once its device is open.
            Surface::Window { size, .. } => {
                let size = size.get();
                self.device().ok()?;
                let w = self
                    .dev()
                    .window
                    .as_ref()
                    .expect("a window's device has its surface");
                (
                    size,
                    protocol_format(w.format).expect("chosen from the named formats"),
                )
            }
        };
        Some(SurfaceInfo {
            width,
            height,
            format,
        })
    }

    fn take_error(&mut self) -> Option<String> {
        self.error.lock().unwrap().take()
    }
}

impl Wgpu {
    /// Runs a checked stream in order. Commands that record go into one encoder, which is
    /// submitted before anything that acts on the queue, so each command sees all before it.
    fn execute(
        &mut self,
        cmds: &[Command<'_>],
        mut window: Option<&mut dyn temen_gpu::Window>,
    ) -> Result<(), Fault> {
        let mut enc: Option<wgpu::CommandEncoder> = None;
        let mut i = 0;
        while i < cmds.len() {
            match &cmds[i] {
                Command::BeginRenderPass { colors } => {
                    let attachments: Vec<_> = colors
                        .iter()
                        .map(|a| {
                            Some(wgpu::RenderPassColorAttachment {
                                view: get!(self, View, a.view),
                                resolve_target: a.resolve.map(|r| get!(self, View, r)),
                                ops: wgpu::Operations {
                                    load: match a.load {
                                        LoadOp::Clear => wgpu::LoadOp::Clear(wgpu::Color {
                                            r: a.clear[0],
                                            g: a.clear[1],
                                            b: a.clear[2],
                                            a: a.clear[3],
                                        }),
                                        LoadOp::Load => wgpu::LoadOp::Load,
                                    },
                                    store: match a.store {
                                        StoreOp::Store => wgpu::StoreOp::Store,
                                        StoreOp::Discard => wgpu::StoreOp::Discard,
                                    },
                                },
                            })
                        })
                        .collect();
                    let d = self.dev();
                    let e = enc.get_or_insert_with(|| {
                        d.device.create_command_encoder(&Default::default())
                    });
                    let mut pass = e.begin_render_pass(&wgpu::RenderPassDescriptor {
                        label: None,
                        color_attachments: &attachments,
                        depth_stencil_attachment: None,
                        timestamp_writes: None,
                        occlusion_query_set: None,
                    });
                    i += 1;
                    while !matches!(cmds[i], Command::EndPass) {
                        self.render(&mut pass, &cmds[i]);
                        i += 1;
                    }
                }
                Command::BeginComputePass => {
                    let d = self.dev();
                    let e = enc.get_or_insert_with(|| {
                        d.device.create_command_encoder(&Default::default())
                    });
                    let mut pass = e.begin_compute_pass(&Default::default());
                    i += 1;
                    while !matches!(cmds[i], Command::EndPass) {
                        match &cmds[i] {
                            Command::SetPipeline { pipeline } => {
                                pass.set_pipeline(get!(self, Compute, *pipeline))
                            }
                            Command::SetBindGroup { index, group } => {
                                pass.set_bind_group(*index, get!(self, Group, *group), &[])
                            }
                            Command::Dispatch { x, y, z } => pass.dispatch_workgroups(*x, *y, *z),
                            c => panic!("{} in a compute pass", c.name()),
                        }
                        i += 1;
                    }
                }
                Command::CopyBufferToBuffer {
                    src,
                    dst,
                    src_offset,
                    dst_offset,
                    size,
                } => {
                    let d = self.dev();
                    enc.get_or_insert_with(|| d.device.create_command_encoder(&Default::default()))
                        .copy_buffer_to_buffer(
                            get!(self, Buffer, *src),
                            *src_offset,
                            get!(self, Buffer, *dst),
                            *dst_offset,
                            *size,
                        );
                }
                Command::CopyBufferToTexture {
                    buffer,
                    texture,
                    size,
                } => {
                    let d = self.dev();
                    enc.get_or_insert_with(|| d.device.create_command_encoder(&Default::default()))
                        .copy_buffer_to_texture(
                            self.buffer_copy(buffer),
                            self.texture_copy(texture),
                            extent(*size),
                        );
                }
                Command::CopyTextureToBuffer {
                    buffer,
                    texture,
                    size,
                } => {
                    let d = self.dev();
                    enc.get_or_insert_with(|| d.device.create_command_encoder(&Default::default()))
                        .copy_texture_to_buffer(
                            self.texture_copy(texture),
                            self.buffer_copy(buffer),
                            extent(*size),
                        );
                }
                c @ (Command::WriteBuffer { .. }
                | Command::WriteTexture { .. }
                | Command::WriteBufferFromGuest { .. }
                | Command::WriteTextureFromGuest { .. }
                | Command::Readback { .. }
                | Command::Present { .. }
                | Command::Destroy { .. }) => {
                    self.flush(&mut enc);
                    self.queue(c, &mut window)?;
                }
                Command::Acquire { texture, view } => self.acquire(*texture, *view),
                c => self.create(c),
            }
            i += 1;
        }
        self.flush(&mut enc);
        Ok(())
    }

    fn dev(&self) -> &Device {
        match &self.device {
            Some(Ok(d)) => d,
            _ => panic!("no device"),
        }
    }

    fn flush(&mut self, enc: &mut Option<wgpu::CommandEncoder>) {
        if let Some(e) = enc.take() {
            let max_in_flight = self.hub.inner.limits.max_in_flight_submits;
            self.dev().queue.submit(Some(e.finish()));
            self.in_flight_submits = self.in_flight_submits.saturating_add(1);
            if max_in_flight > 0 && self.in_flight_submits >= max_in_flight {
                let _ = self.dev().device.poll(wgpu::Maintain::Wait);
                self.in_flight_submits = 0;
            }
        }
    }

    fn texture_copy(&self, t: &TextureCopy) -> wgpu::TexelCopyTextureInfo<'_> {
        wgpu::TexelCopyTextureInfo {
            texture: self.get_texture(t.texture),
            mip_level: t.mip,
            origin: wgpu::Origin3d {
                x: t.origin[0],
                y: t.origin[1],
                z: t.origin[2],
            },
            aspect: wgpu::TextureAspect::All,
        }
    }

    fn buffer_copy(&self, b: &BufferCopy) -> wgpu::TexelCopyBufferInfo<'_> {
        wgpu::TexelCopyBufferInfo {
            buffer: get!(self, Buffer, b.buffer),
            layout: layout(b.offset, b.bytes_per_row, b.rows_per_image),
        }
    }

    /// One command inside a render pass.
    fn render(&self, pass: &mut wgpu::RenderPass<'_>, c: &Command<'_>) {
        match c {
            Command::SetPipeline { pipeline } => pass.set_pipeline(get!(self, Render, *pipeline)),
            Command::SetBindGroup { index, group } => {
                pass.set_bind_group(*index, get!(self, Group, *group), &[])
            }
            Command::SetVertexBuffer {
                slot,
                buffer,
                offset,
                size,
            } => pass.set_vertex_buffer(*slot, slice(get!(self, Buffer, *buffer), *offset, *size)),
            Command::SetIndexBuffer {
                buffer,
                format,
                offset,
                size,
            } => pass.set_index_buffer(
                slice(get!(self, Buffer, *buffer), *offset, *size),
                index_format(*format),
            ),
            Command::SetScissor {
                x,
                y,
                width,
                height,
            } => pass.set_scissor_rect(*x, *y, *width, *height),
            Command::Draw {
                vertices,
                instances,
                first_vertex,
                first_instance,
            } => pass.draw(
                *first_vertex..first_vertex + vertices,
                *first_instance..first_instance + instances,
            ),
            Command::DrawIndexed {
                indices,
                instances,
                first_index,
                base_vertex,
                first_instance,
            } => pass.draw_indexed(
                *first_index..first_index + indices,
                *base_vertex,
                *first_instance..first_instance + instances,
            ),
            c => panic!("{} in a render pass", c.name()),
        }
    }

    /// A command that acts on the queue, after the encoder before it is submitted.
    fn queue(
        &mut self,
        c: &Command<'_>,
        window: &mut Option<&mut dyn temen_gpu::Window>,
    ) -> Result<(), Fault> {
        match c {
            Command::WriteBuffer {
                buffer,
                offset,
                data,
            } => self
                .dev()
                .queue
                .write_buffer(get!(self, Buffer, *buffer), *offset, data),
            Command::WriteTexture {
                texture,
                size,
                bytes_per_row,
                rows_per_image,
                data,
            } => self.dev().queue.write_texture(
                self.texture_copy(texture),
                data,
                layout(0, *bytes_per_row, *rows_per_image),
                extent(*size),
            ),
            Command::WriteBufferFromGuest {
                buffer,
                offset,
                guest_ptr,
                len,
            } => {
                let Some(w) = window.as_mut() else {
                    return Err(Fault::GuestFault(
                        "write_buffer_from_guest requires a guest window".into(),
                    ));
                };
                // Single-copy fast path directly into wgpu's staging belt when 4-byte aligned
                // (every valid WebGPU buffer write); unaligned writes fall back to `write_buffer`
                // so wgpu reports its standard validation error without panicking.
                if *offset % wgpu::COPY_BUFFER_ALIGNMENT == 0
                    && *len % wgpu::COPY_BUFFER_ALIGNMENT == 0
                {
                    if let Some(size) = NonZeroU64::new(*len) {
                        if let Some(mut view) = self.dev().queue.write_buffer_with(
                            get!(self, Buffer, *buffer),
                            *offset,
                            size,
                        ) {
                            if w.read_into(*guest_ptr, &mut view).is_none() {
                                view.fill(0);
                                return Err(Fault::GuestFault(format!(
                                    "guest range [{guest_ptr:#x}, +{len}) faulted during write_buffer_from_guest"
                                )));
                            }
                            return Ok(());
                        }
                    }
                }
                let n = usize::try_from(*len)
                    .map_err(|_| Fault::GuestFault("guest write length overflows usize".into()))?;
                self.upload_scratch.resize(n, 0);
                if w.read_into(*guest_ptr, &mut self.upload_scratch).is_none() {
                    return Err(Fault::GuestFault(format!(
                        "guest range [{guest_ptr:#x}, +{len}) faulted during write_buffer_from_guest"
                    )));
                }
                let Some(Ok(d)) = &self.device else {
                    panic!("no device");
                };
                let buf = match &self.objs[*buffer as usize] {
                    Obj::Buffer(b) => b,
                    _ => panic!("id {buffer} is not a live Buffer"),
                };
                d.queue.write_buffer(buf, *offset, &self.upload_scratch);
            }
            Command::WriteTextureFromGuest {
                texture,
                size,
                bytes_per_row,
                rows_per_image,
                guest_ptr,
                len,
            } => {
                let Some(w) = window.as_mut() else {
                    return Err(Fault::GuestFault(
                        "write_texture_from_guest requires a guest window".into(),
                    ));
                };
                let n = usize::try_from(*len)
                    .map_err(|_| Fault::GuestFault("guest write length overflows usize".into()))?;
                self.upload_scratch.resize(n, 0);
                if w.read_into(*guest_ptr, &mut self.upload_scratch).is_none() {
                    return Err(Fault::GuestFault(format!(
                        "guest range [{guest_ptr:#x}, +{len}) faulted during write_texture_from_guest"
                    )));
                }
                let Some(Ok(d)) = &self.device else {
                    panic!("no device");
                };
                let tex = match &self.objs[texture.texture as usize] {
                    Obj::Texture { texture, .. } => texture,
                    Obj::ImportedTexture(exp) => &exp.texture,
                    _ => panic!("id {} is not a live Texture", texture.texture),
                };
                let copy = wgpu::TexelCopyTextureInfo {
                    texture: tex,
                    mip_level: texture.mip,
                    origin: wgpu::Origin3d {
                        x: texture.origin[0],
                        y: texture.origin[1],
                        z: texture.origin[2],
                    },
                    aspect: wgpu::TextureAspect::All,
                };
                d.queue.write_texture(
                    copy,
                    &self.upload_scratch,
                    layout(0, *bytes_per_row, *rows_per_image),
                    extent(*size),
                );
            }
            Command::Readback {
                buffer,
                offset,
                size,
            } => {
                let d = self.dev();
                let staging = d.device.create_buffer(&wgpu::BufferDescriptor {
                    label: None,
                    size: *size,
                    usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
                let mut e = d.device.create_command_encoder(&Default::default());
                e.copy_buffer_to_buffer(get!(self, Buffer, *buffer), *offset, &staging, 0, *size);
                d.queue.submit(Some(e.finish()));
                let state = Arc::new(AtomicU8::new(0));
                let s = Arc::clone(&state);
                #[cfg(feature = "cap")]
                let wait = Arc::new(ReadbackWait::new());
                #[cfg(feature = "cap")]
                let w_cb = Arc::clone(&wait);
                staging.slice(..).map_async(wgpu::MapMode::Read, move |r| {
                    s.store(if r.is_ok() { 1 } else { 2 }, Ordering::Release);
                    #[cfg(feature = "cap")]
                    w_cb.notify_all();
                });
                // A newer readback of the same buffer replaces an older one not yet read; wake any
                // waiter parked on the superseded entry so it re-executes against the new state.
                self.pending.retain(|p| {
                    if p.buffer == *buffer {
                        p.state.store(2, Ordering::Release);
                        #[cfg(feature = "cap")]
                        p.wait.notify_all();
                        false
                    } else {
                        true
                    }
                });
                self.pending.push(Pending {
                    buffer: *buffer,
                    staging,
                    state,
                    #[cfg(feature = "cap")]
                    wait,
                });
            }
            Command::Present { texture, view } => {
                self.present();
                self.set(*texture, Obj::Free);
                self.set(*view, Obj::Free);
            }
            Command::Destroy { id } => {
                match std::mem::replace(&mut self.objs[*id as usize], Obj::Free) {
                    Obj::Buffer(b) => b.destroy(),
                    Obj::Texture {
                        texture, exported, ..
                    } => {
                        // Only destroy immediately when never exported; exported textures stay
                        // alive via wgpu's internal refcount until every compositor drops its ref.
                        if exported.is_none() {
                            texture.destroy();
                        }
                    }
                    Obj::ImportedTexture(_) => {}
                    _ => {}
                }
                self.pending.retain(|p| {
                    if p.buffer == *id {
                        p.state.store(2, Ordering::Release);
                        #[cfg(feature = "cap")]
                        p.wait.notify_all();
                        false
                    } else {
                        true
                    }
                });
            }
            c => panic!("{} on the queue", c.name()),
        }
        Ok(())
    }

    /// Gives `texture` and `view` the surface's next texture at its current size. A surface with
    /// no area, or a window that gives no frame, gives a stand-in of the host's instead: the
    /// guest's stream still runs, present shows nothing, and the `error` op says why.
    fn acquire(&mut self, texture: Id, view: Id) {
        let got = match &self.surface {
            Surface::None => panic!("acquire with no surface"),
            Surface::Offscreen { size, format, .. } => {
                let (w, h) = size.get();
                let proto_fmt = *format;
                let format = texture_format(proto_fmt);
                if w == 0 || h == 0 {
                    Err(("the surface has no area".to_string(), format, proto_fmt))
                } else {
                    let stale = self
                        .offscreen
                        .as_ref()
                        .is_none_or(|t| (t.width(), t.height()) != (w, h));
                    if stale {
                        self.offscreen = Some(self.texture([w, h], format, "offscreen surface"));
                    }
                    Ok((self.offscreen.clone().unwrap(), proto_fmt))
                }
            }
            Surface::Window { size, .. } => {
                let size = size.get();
                let Some(Ok(d)) = &mut self.device else {
                    panic!("no device");
                };
                let w = d
                    .window
                    .as_mut()
                    .expect("a window's device has its surface");
                let proto_fmt = protocol_format(w.format).expect("chosen from the named formats");
                if size.0 == 0 || size.1 == 0 {
                    Err(("the window has no area".to_string(), w.format, proto_fmt))
                } else {
                    w.acquire(&d.device, size)
                        .map(|t| (t, proto_fmt))
                        .map_err(|why| (why, w.format, proto_fmt))
                }
            }
        };
        self.shown = got.is_ok();
        let (t, proto_fmt) = got.unwrap_or_else(|(why, format, proto_fmt)| {
            self.error.lock().unwrap().get_or_insert(why);
            (
                self.texture([1, 1], format, "stand-in for a frame"),
                proto_fmt,
            )
        });
        let v = t.create_view(&Default::default());
        self.set(
            texture,
            Obj::Texture {
                texture: t,
                format: proto_fmt,
                exported: None,
            },
        );
        self.set(view, Obj::View(v));
    }

    /// A texture a guest renders to and copies from, as a surface's is.
    fn texture(&self, [w, h]: [u32; 2], format: wgpu::TextureFormat, label: &str) -> wgpu::Texture {
        self.dev().device.create_texture(&wgpu::TextureDescriptor {
            label: Some(label),
            size: extent([w, h, 1]),
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        })
    }

    /// Shows the frame the guest acquired: in the window, or read back into the offscreen
    /// surface's frames. A stand-in shows nothing.
    fn present(&mut self) {
        if !std::mem::take(&mut self.shown) {
            return;
        }
        match &self.surface {
            Surface::Window { .. } => {
                let Some(Ok(d)) = &mut self.device else {
                    panic!("no device");
                };
                let w = d
                    .window
                    .as_mut()
                    .expect("a window's device has its surface");
                w.frame.take().expect("acquired before present").present();
            }
            Surface::Offscreen { .. } => self.read_back(),
            Surface::None => panic!("present with no surface"),
        }
    }

    /// Reads the offscreen surface back into the frames, as the guest presented it.
    fn read_back(&mut self) {
        let Surface::Offscreen { format, frames, .. } = &self.surface else {
            panic!("read back with no offscreen surface");
        };
        let texture = self.offscreen.as_ref().expect("acquired before present");
        let (w, h) = (texture.width(), texture.height());
        let row = w * 4;
        let padded = row.div_ceil(256) * 256;
        let d = self.dev();
        let staging = d.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: (padded * h) as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut e = d.device.create_command_encoder(&Default::default());
        e.copy_texture_to_buffer(
            texture.as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: &staging,
                layout: layout(0, padded, h),
            },
            extent([w, h, 1]),
        );
        d.queue.submit(Some(e.finish()));
        staging.slice(..).map_async(wgpu::MapMode::Read, |_| {});
        let _ = d.device.poll(wgpu::Maintain::Wait);
        let mapped = staging.slice(..).get_mapped_range();
        let mut texels = Vec::with_capacity((row * h) as usize);
        for y in 0..h as usize {
            let at = y * padded as usize;
            texels.extend_from_slice(&mapped[at..at + row as usize]);
        }
        drop(mapped);
        staging.unmap();
        frames.present(Frame {
            width: w,
            height: h,
            format: *format,
            texels,
        });
    }

    /// A command that makes an object.
    fn create(&mut self, c: &Command<'_>) {
        let Some(Ok(d)) = &self.device else {
            panic!("no device");
        };
        let (id, obj) = match c {
            Command::CreateBuffer { id, size, usage } => (
                *id,
                Obj::Buffer(d.device.create_buffer(&wgpu::BufferDescriptor {
                    label: None,
                    size: *size,
                    usage: wgpu::BufferUsages::from_bits_truncate(*usage),
                    mapped_at_creation: false,
                })),
            ),
            Command::CreateTexture(t) => (
                t.id,
                Obj::Texture {
                    texture: d.device.create_texture(&wgpu::TextureDescriptor {
                        label: None,
                        size: extent(t.size),
                        mip_level_count: t.mips,
                        sample_count: t.samples,
                        dimension: match t.dimension {
                            TextureDimension::D1 => wgpu::TextureDimension::D1,
                            TextureDimension::D2 => wgpu::TextureDimension::D2,
                            TextureDimension::D3 => wgpu::TextureDimension::D3,
                        },
                        format: texture_format(t.format),
                        usage: wgpu::TextureUsages::from_bits_truncate(t.usage),
                        view_formats: &[],
                    }),
                    format: t.format,
                    exported: None,
                },
            ),
            Command::CreateView { id, texture } => (
                *id,
                Obj::View(self.get_texture(*texture).create_view(&Default::default())),
            ),
            Command::CreateSampler(s) => (
                s.id,
                Obj::Sampler(d.device.create_sampler(&wgpu::SamplerDescriptor {
                    label: None,
                    address_mode_u: address(s.address[0]),
                    address_mode_v: address(s.address[1]),
                    address_mode_w: address(s.address[2]),
                    mag_filter: filter(s.mag),
                    min_filter: filter(s.min),
                    mipmap_filter: filter(s.mipmap),
                    lod_min_clamp: s.lod_min,
                    lod_max_clamp: s.lod_max,
                    compare: s.compare.map(compare),
                    anisotropy_clamp: s.anisotropy as u16,
                    border_color: None,
                })),
            ),
            Command::CreateShaderModule { id, wgsl } => {
                // Inject loop fuel (#2330 B.2) and deterministic ReadZeroSkipWrite OOB bounds
                // checks (#2330 C) so shaders terminate and behave identically across Vulkan,
                // Metal, DX12, and browser hosts. Invalid guest WGSL falls through so wgpu's error
                // scope reports the exact diagnostic as a value.
                let hardened = wgsl::harden_wgsl(wgsl, self.hub.inner.limits.max_shader_loop_iters)
                    .unwrap_or_else(|_| (*wgsl).to_owned());
                (
                    *id,
                    Obj::Module(d.device.create_shader_module(wgpu::ShaderModuleDescriptor {
                        label: None,
                        source: wgpu::ShaderSource::Wgsl(hardened.into()),
                    })),
                )
            }
            Command::CreateRenderPipeline(p) => (p.id, Obj::Render(self.render_pipeline(p))),
            Command::CreateComputePipeline { id, module, entry } => (
                *id,
                Obj::Compute(
                    d.device
                        .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                            label: None,
                            layout: None,
                            module: get!(self, Module, *module),
                            entry_point: Some(*entry),
                            compilation_options: Default::default(),
                            cache: None,
                        }),
                ),
            ),
            Command::BindGroupLayoutOf {
                id,
                pipeline,
                group,
            } => (
                *id,
                Obj::Layout(match &self.objs[*pipeline as usize] {
                    Obj::Render(p) => p.get_bind_group_layout(*group),
                    Obj::Compute(p) => p.get_bind_group_layout(*group),
                    _ => panic!("id {pipeline} is not a pipeline"),
                }),
            ),
            Command::CreateBindGroup {
                id,
                layout,
                entries,
            } => {
                let entries: Vec<_> = entries
                    .iter()
                    .map(|e| wgpu::BindGroupEntry {
                        binding: e.binding,
                        resource: match e.resource {
                            Resource::Buffer { id, offset, size } => {
                                wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                                    buffer: get!(self, Buffer, id),
                                    offset,
                                    size: NonZeroU64::new(size),
                                })
                            }
                            Resource::Sampler(id) => {
                                wgpu::BindingResource::Sampler(get!(self, Sampler, id))
                            }
                            Resource::View(id) => {
                                wgpu::BindingResource::TextureView(get!(self, View, id))
                            }
                        },
                    })
                    .collect();
                (
                    *id,
                    Obj::Group(d.device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: None,
                        layout: get!(self, Layout, *layout),
                        entries: &entries,
                    })),
                )
            }
            c => panic!("{} is not a creation", c.name()),
        };
        self.set(id, obj);
    }

    fn render_pipeline(&self, p: &RenderPipeline<'_>) -> wgpu::RenderPipeline {
        let attributes: Vec<Vec<wgpu::VertexAttribute>> = p
            .buffers
            .iter()
            .map(|b| {
                b.attributes
                    .iter()
                    .map(|a| wgpu::VertexAttribute {
                        format: vertex_format(a.format),
                        offset: a.offset,
                        shader_location: a.location,
                    })
                    .collect()
            })
            .collect();
        let buffers: Vec<wgpu::VertexBufferLayout> = p
            .buffers
            .iter()
            .zip(&attributes)
            .map(|(b, a)| wgpu::VertexBufferLayout {
                array_stride: b.stride,
                step_mode: match b.step {
                    StepMode::Vertex => wgpu::VertexStepMode::Vertex,
                    StepMode::Instance => wgpu::VertexStepMode::Instance,
                },
                attributes: a,
            })
            .collect();
        let targets: Vec<Option<wgpu::ColorTargetState>> = p
            .targets
            .iter()
            .map(|t| {
                Some(wgpu::ColorTargetState {
                    format: texture_format(t.format),
                    blend: t.blend.map(|b| wgpu::BlendState {
                        color: component(b.color),
                        alpha: component(b.alpha),
                    }),
                    write_mask: wgpu::ColorWrites::from_bits_truncate(t.write_mask),
                })
            })
            .collect();
        let module = get!(self, Module, p.module);
        self.dev()
            .device
            .create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: None,
                layout: None,
                vertex: wgpu::VertexState {
                    module,
                    entry_point: Some(p.vertex),
                    compilation_options: Default::default(),
                    buffers: &buffers,
                },
                primitive: wgpu::PrimitiveState {
                    topology: match p.topology {
                        Topology::PointList => wgpu::PrimitiveTopology::PointList,
                        Topology::LineList => wgpu::PrimitiveTopology::LineList,
                        Topology::LineStrip => wgpu::PrimitiveTopology::LineStrip,
                        Topology::TriangleList => wgpu::PrimitiveTopology::TriangleList,
                        Topology::TriangleStrip => wgpu::PrimitiveTopology::TriangleStrip,
                    },
                    strip_index_format: p.strip_index_format.map(index_format),
                    front_face: match p.front_face {
                        FrontFace::Ccw => wgpu::FrontFace::Ccw,
                        FrontFace::Cw => wgpu::FrontFace::Cw,
                    },
                    cull_mode: p.cull.map(|f| match f {
                        Face::Front => wgpu::Face::Front,
                        Face::Back => wgpu::Face::Back,
                    }),
                    unclipped_depth: false,
                    polygon_mode: wgpu::PolygonMode::Fill,
                    conservative: false,
                },
                depth_stencil: None,
                multisample: wgpu::MultisampleState {
                    count: p.samples,
                    mask: !0,
                    alpha_to_coverage_enabled: false,
                },
                fragment: Some(wgpu::FragmentState {
                    module,
                    entry_point: Some(p.fragment),
                    compilation_options: Default::default(),
                    targets: &targets,
                }),
                multiview: None,
                cache: None,
            })
    }
}

/// A slice the session checked: inside the buffer, and not empty.
fn slice(b: &wgpu::Buffer, offset: u64, size: u64) -> wgpu::BufferSlice<'_> {
    if size == 0 {
        b.slice(offset..)
    } else {
        b.slice(offset..offset + size)
    }
}

fn layout(offset: u64, bytes_per_row: u32, rows_per_image: u32) -> wgpu::TexelCopyBufferLayout {
    wgpu::TexelCopyBufferLayout {
        offset,
        bytes_per_row: (bytes_per_row != 0).then_some(bytes_per_row),
        rows_per_image: (rows_per_image != 0).then_some(rows_per_image),
    }
}

fn extent(s: [u32; 3]) -> wgpu::Extent3d {
    wgpu::Extent3d {
        width: s[0],
        height: s[1],
        depth_or_array_layers: s[2],
    }
}

/// The protocol's name for a wgpu format, if it has one.
fn protocol_format(f: wgpu::TextureFormat) -> Option<TextureFormat> {
    (1..=u8::MAX as u32)
        .map_while(TextureFormat::from_code)
        .find(|p| texture_format(*p) == f)
}

fn texture_format(f: TextureFormat) -> wgpu::TextureFormat {
    use wgpu::TextureFormat as W;
    match f {
        TextureFormat::R8Unorm => W::R8Unorm,
        TextureFormat::Rg8Unorm => W::Rg8Unorm,
        TextureFormat::Rgba8Unorm => W::Rgba8Unorm,
        TextureFormat::Rgba8UnormSrgb => W::Rgba8UnormSrgb,
        TextureFormat::Bgra8Unorm => W::Bgra8Unorm,
        TextureFormat::Bgra8UnormSrgb => W::Bgra8UnormSrgb,
        TextureFormat::R16Float => W::R16Float,
        TextureFormat::Rg16Float => W::Rg16Float,
        TextureFormat::Rgba16Float => W::Rgba16Float,
        TextureFormat::R32Float => W::R32Float,
        TextureFormat::Rg32Float => W::Rg32Float,
        TextureFormat::Rgba32Float => W::Rgba32Float,
        TextureFormat::R32Uint => W::R32Uint,
        TextureFormat::Rgb10a2Unorm => W::Rgb10a2Unorm,
    }
}

fn vertex_format(f: VertexFormat) -> wgpu::VertexFormat {
    use wgpu::VertexFormat as W;
    match f {
        VertexFormat::Float32 => W::Float32,
        VertexFormat::Float32x2 => W::Float32x2,
        VertexFormat::Float32x3 => W::Float32x3,
        VertexFormat::Float32x4 => W::Float32x4,
        VertexFormat::Uint32 => W::Uint32,
        VertexFormat::Uint32x2 => W::Uint32x2,
        VertexFormat::Uint32x3 => W::Uint32x3,
        VertexFormat::Uint32x4 => W::Uint32x4,
        VertexFormat::Sint32 => W::Sint32,
        VertexFormat::Sint32x2 => W::Sint32x2,
        VertexFormat::Sint32x3 => W::Sint32x3,
        VertexFormat::Sint32x4 => W::Sint32x4,
        VertexFormat::Unorm8x4 => W::Unorm8x4,
        VertexFormat::Uint8x4 => W::Uint8x4,
        VertexFormat::Uint16x2 => W::Uint16x2,
        VertexFormat::Sint16x2 => W::Sint16x2,
        VertexFormat::Unorm16x2 => W::Unorm16x2,
        VertexFormat::Float16x2 => W::Float16x2,
        VertexFormat::Float16x4 => W::Float16x4,
    }
}

fn index_format(f: IndexFormat) -> wgpu::IndexFormat {
    match f {
        IndexFormat::Uint16 => wgpu::IndexFormat::Uint16,
        IndexFormat::Uint32 => wgpu::IndexFormat::Uint32,
    }
}

fn component(c: BlendComponent) -> wgpu::BlendComponent {
    use wgpu::BlendFactor as F;
    let factor = |f: BlendFactor| match f {
        BlendFactor::Zero => F::Zero,
        BlendFactor::One => F::One,
        BlendFactor::Src => F::Src,
        BlendFactor::OneMinusSrc => F::OneMinusSrc,
        BlendFactor::SrcAlpha => F::SrcAlpha,
        BlendFactor::OneMinusSrcAlpha => F::OneMinusSrcAlpha,
        BlendFactor::Dst => F::Dst,
        BlendFactor::OneMinusDst => F::OneMinusDst,
        BlendFactor::DstAlpha => F::DstAlpha,
        BlendFactor::OneMinusDstAlpha => F::OneMinusDstAlpha,
        BlendFactor::SrcAlphaSaturated => F::SrcAlphaSaturated,
    };
    wgpu::BlendComponent {
        src_factor: factor(c.src),
        dst_factor: factor(c.dst),
        operation: match c.op {
            BlendOperation::Add => wgpu::BlendOperation::Add,
            BlendOperation::Subtract => wgpu::BlendOperation::Subtract,
            BlendOperation::ReverseSubtract => wgpu::BlendOperation::ReverseSubtract,
            BlendOperation::Min => wgpu::BlendOperation::Min,
            BlendOperation::Max => wgpu::BlendOperation::Max,
        },
    }
}

fn address(a: AddressMode) -> wgpu::AddressMode {
    match a {
        AddressMode::ClampToEdge => wgpu::AddressMode::ClampToEdge,
        AddressMode::Repeat => wgpu::AddressMode::Repeat,
        AddressMode::MirrorRepeat => wgpu::AddressMode::MirrorRepeat,
    }
}

fn filter(f: FilterMode) -> wgpu::FilterMode {
    match f {
        FilterMode::Nearest => wgpu::FilterMode::Nearest,
        FilterMode::Linear => wgpu::FilterMode::Linear,
    }
}

fn compare(c: CompareFunction) -> wgpu::CompareFunction {
    use wgpu::CompareFunction as W;
    match c {
        CompareFunction::Never => W::Never,
        CompareFunction::Less => W::Less,
        CompareFunction::Equal => W::Equal,
        CompareFunction::LessEqual => W::LessEqual,
        CompareFunction::Greater => W::Greater,
        CompareFunction::NotEqual => W::NotEqual,
        CompareFunction::GreaterEqual => W::GreaterEqual,
        CompareFunction::Always => W::Always,
    }
}
