//! The **POSIX personality as a powerbox `HostCap`** — the bridge that lets the LLVM on-ramp world
//! (`temen-llvm` guests, which reach the host through `__vm_cap_resolve` + `__vm_host_call`) use the
//! `temen-posix` process/fd/signal ABI (POSIX.md).
//!
//! [`posix_cap`] wraps a [`Posix`] personality in a [`HostCap`] routed natively onto `temen-runtime`
//! (`RuntimeGrant::Posix`), so an embedder can grant it under a name (e.g. `"posix"`) via
//! `Instance::run_with_caps`, and a guest calls
//! `__vm_host_call(__vm_cap_resolve("posix"), OP_*, a, b, c, d)`.

use crate::HostCap;
pub use temen_posix::grant;
use temen_posix::Posix;

/// Build the POSIX personality as a named powerbox capability. Returns the [`HostCap`] to grant (e.g.
/// `("posix", cap)` in `run_with_caps`) and the shared [`Posix`] handle the embedder keeps to read the
/// captured output, register the programs it may spawn ([`Posix::register_executable`]), or raise a signal
/// ([`Posix::raise_signal`]). `heap_base`/`heap_end` bound the window-heap region the personality's
/// `malloc` hands out (both window offsets, within the guest window and clear of its data/stack); pass
/// `0, 0` when the guest brings its own allocator and only uses the process/fd/signal ops. `stdin`
/// preloads standard input for `read(0, …)`.
pub fn posix_cap(heap_base: u64, heap_end: u64, stdin: Vec<u8>) -> (HostCap, Posix) {
    posix_cap_inner(heap_base, heap_end, stdin, false)
}

/// [`posix_cap`] with the **#797 controlling terminal** enabled at grant time: fds 0-2 answer
/// `isatty`, `read(0)` rides the terminal input pipe (parks empty — a real prompt), and the
/// embedder types with [`Posix::feed_terminal`] from another thread while the run is live.
pub fn posix_cap_terminal(heap_base: u64, heap_end: u64) -> (HostCap, Posix) {
    posix_cap_inner(heap_base, heap_end, Vec::new(), true)
}

fn posix_cap_inner(
    heap_base: u64,
    heap_end: u64,
    stdin: Vec<u8>,
    terminal: bool,
) -> (HostCap, Posix) {
    let posix = Posix::new_runtime(heap_base, heap_end, stdin);
    let mut cap = HostCap::custom(temen_ir::cap_id::HOST_PROC, 0, move |_, _| {
        panic!("posix_cap requires temen-runtime (Backend::Bytecode or Backend::Jit)")
    });
    cap.runtime_grant = Some(crate::runtime_bridge::RuntimeGrant::Posix {
        posix: posix.clone(),
        terminal,
    });
    (cap, posix)
}

/// The **`net` capability** over an existing personality (POSIX.md §5a) — grant it alongside the
/// posix cap under its own name (e.g. `("net", net_cap(&posix))` in `run_with_caps`). Socket fds it
/// mints live in the same fd table, so the guest reads/writes them through the posix cap's ordinary
/// `read`/`write` ops. Loopback is served in-personality (the memnet); anything beyond routes to the
/// embedder's [`temen_posix::NetDelegate`] ([`Posix::set_net`]) or fails closed.
pub fn net_cap(posix: &Posix) -> HostCap {
    let p = posix.clone();
    HostCap::cap_handler(0, move || temen_posix::net_cap_handler(&p))
}
