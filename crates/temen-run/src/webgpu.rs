//! Promoted native `webgpu` capability (`#2839`, `#2330`, `DESIGN.md` §17).
//!
//! Enabled via `temen-run`'s opt-in `webgpu` feature so default workspace builds never compile
//! `wgpu` or `naga`. Wraps [`temen_webgpu::WebGpuHub`] into `temen-run`'s [`crate::HostCap`]
//! (`HostCap::cap_handler`), carrying the capability across every Invariant 14 execution axis
//! (Bytecode Cooperative, Bytecode Parallel, Cranelift, Held `CoopPump`, `DomainSession`,
//! `RuntimeDebugSession`, §14 child nesting, and §22 guest-JIT code origin) through one shared
//! `temen-runtime::CapHandler` seam (`INVARIANTS.md` #15).

use std::sync::Arc;

pub use temen_webgpu::{
    adapter_available, wgsl, ExportedTexture, Frame, Frames, GpuLimits, Size, Surface, WebGpuHub,
    Wgpu, WindowHandle,
};

use crate::HostCap;

/// Grants the `webgpu` capability bound to `surface` with default [`GpuLimits`] (`#2330` B).
/// Grant under the name `"webgpu"`. For cross-domain zero-copy texture sharing (`#3330`),
/// construct capabilities from a shared [`WebGpuHub`] via [`webgpu_cap_in_hub`].
pub fn webgpu_cap(surface: Surface) -> HostCap {
    webgpu_cap_with_limits(surface, GpuLimits::default())
}

/// Grants the `webgpu` capability bound to `surface` enforcing explicit [`GpuLimits`].
pub fn webgpu_cap_with_limits(surface: Surface, limits: GpuLimits) -> HostCap {
    let hub = match &surface {
        Surface::Window { window, .. } => {
            WebGpuHub::with_window_and_limits(Arc::clone(window), limits)
        }
        _ => WebGpuHub::with_limits(limits),
    };
    webgpu_cap_in_hub(&hub, surface)
}

/// Grants a `webgpu` capability backed by a shared [`WebGpuHub`] so sibling or nested domains
/// share one underlying `wgpu::Device` and can transfer read-only textures with zero CPU copies
/// (`#3330`) while keeping each domain's `temen_gpu::Session`, ID namespace, and metering isolated.
pub fn webgpu_cap_in_hub(hub: &WebGpuHub, surface: Surface) -> HostCap {
    let hub = hub.clone();
    // Live GPU objects live on the device and are non-durable (`#1699`).
    HostCap::cap_handler(0, move || hub.cap_handler(surface.clone()))
}
