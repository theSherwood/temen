//! Browser DAP session seam (`temen_dap_*`) over [`temen_dap::DapServer`] (`#3361`, `#3363`).
//!
//! Feeds single JSON objects or batched JSON arrays (`[req, ...]`) through `DapServer::handle`,
//! stages binary `.temen` modules / canonical `v61` artifacts / immutable `fs` base files directly
//! without base64 JSON blowup, and attaches [`crate::OnrampCaps`] (`display`, `keyboard`, `mouse`,
//! `fs` overlay, `jit`) via [`temen_dap::RunConfigHook`] so any frozen reactor or binary card
//! live-attaches and steps cleanly.

use std::sync::Arc;

use crate::{
    clear_framebuffer, host_slice, publish_framebuffer, stash, OnrampCaps, ONRAMP_JIT_TABLE_LOG2,
};

/// The live DAP session's server (single-threaded, like every browser stash).
static mut DAP_SERVER: Option<temen_dap::DapServer> = None;
/// The stashed reply of the most recent [`temen_dap_request`] or [`temen_dap_freeze_artifact`].
static mut DAP_OUT: (*mut u8, usize) = (core::ptr::null_mut(), 0);
/// Optional immutable base file (`(name, bytes)`) staged for the next DAP session's `fs` overlay.
static mut DAP_FS_BASE: Option<(String, Vec<u8>)> = None;
/// Active [`OnrampCaps`] attached to the live DAP session (for draining newly presented frames).
static mut DAP_CAPS: Option<OnrampCaps> = None;

fn make_browser_dap_server() -> temen_dap::DapServer {
    let mut server = temen_dap::DapServer::new();
    server.set_config_hook(Arc::new(|module, cfg| {
        let fs_base = unsafe { (*core::ptr::addr_of!(DAP_FS_BASE)).clone() };
        let mut extra_hooks = Vec::new();
        // Attach OnrampCaps (`display`, `keyboard`, `mouse`, `fs` overlay) whenever the session
        // opted into the on-ramp powerbox (`initial_grants` non-empty) or staged a base file —
        // reactors like `bounce.temen` resolve `display`/`keyboard` dynamically via `self.resolve`
        // rather than static `module.imports`, and store the resolved slot indices in linear
        // memory across `v61` freeze/thaw. Align `initial_grants` to `grant_onramp_caps_runtime`'s
        // canonical slot order so thawed handle numbers match 1:1.
        if !cfg.initial_grants.is_empty() || fs_base.is_some() {
            let has_fs_base = fs_base.is_some();
            let caps = OnrampCaps::new(fs_base);
            let mut router = temen_runtime::CapRouter::new();
            router.with_fallback(Arc::clone(&cfg.caps));

            let has_stderr_import = module.imports.iter().any(|im| im.name == "stderr");
            let orig = core::mem::take(&mut cfg.initial_grants);
            let mut prefix = Vec::new();
            let mut tail = Vec::new();
            let mut deferred_stderr = None;
            let mut dap_fs = None;
            for g in orig {
                match g.name.as_str() {
                    "stdout" | "stdin" | "exit" | "memory" | "addrspace" => prefix.push(g),
                    "stderr" if has_stderr_import => prefix.push(g),
                    "stderr" => deferred_stderr = Some(g),
                    // When `fs_base` is staged, `OnrampCaps` provides the base-layered `fs` grant;
                    // otherwise keep `temen-dap`'s own `fs` grant so `fsImage`/rewind stay wired.
                    "fs" if has_fs_base => {}
                    "fs" => dap_fs = Some(g),
                    _ => tail.push(g),
                }
            }
            if module
                .imports
                .iter()
                .any(|im| im.name.starts_with("vm_jit_"))
                && !prefix.iter().chain(&tail).any(|g| g.name == "jit")
            {
                prefix.push(temen_runtime::InitialGrant {
                    name: "jit".to_string(),
                    kind: temen_runtime::GrantKind::Jit(
                        temen_runtime::JitGrantConfig::new(ONRAMP_JIT_TABLE_LOG2)
                            .with_durable_mode(temen_runtime::JitDurableMode::AssumeConfined),
                    ),
                });
            }
            caps.grant_runtime(&mut router, &mut prefix);
            if let Some(fs_g) = dap_fs {
                prefix.push(fs_g);
            }
            prefix.extend(tail);
            if let Some(se) = deferred_stderr {
                prefix.push(se);
            }
            cfg.initial_grants = prefix;
            cfg.caps = Arc::new(router);

            for name in ["keyboard", "mouse", "fs"] {
                if caps.get_state(name).is_some() {
                    let c_cap = caps.clone();
                    let c_res = caps.clone();
                    let key = name;
                    extra_hooks.push(temen_dap::ExtraCapState {
                        capture: Box::new(move || c_cap.get_state(key).unwrap_or_default()),
                        restore: Box::new(move |b| c_res.set_state(key, b)),
                    });
                }
            }
            // SAFETY: single-threaded browser wasm; DAP runs on one owning thread/Worker.
            unsafe {
                *core::ptr::addr_of_mut!(DAP_CAPS) = Some(caps);
            }
        }
        Ok(extra_hooks)
    }));
    server
}

fn ensure_server() -> &'static mut temen_dap::DapServer {
    // SAFETY: single-threaded; the server is only ever touched from the owning thread/Worker.
    unsafe {
        let slot = &mut *core::ptr::addr_of_mut!(DAP_SERVER);
        if slot.is_none() {
            *slot = Some(make_browser_dap_server());
        }
        slot.as_mut().unwrap()
    }
}

/// Start a fresh debug session (drop any prior server and staged base file). Call before
/// `initialize` (and before staging binary module / artifact / fs base) so each session begins clean.
#[no_mangle]
pub extern "C" fn temen_dap_reset() -> i32 {
    // SAFETY: single-threaded browser state, like `PARSE`/`OUT`.
    unsafe {
        *core::ptr::addr_of_mut!(DAP_FS_BASE) = None;
        *core::ptr::addr_of_mut!(DAP_CAPS) = None;
        *core::ptr::addr_of_mut!(DAP_SERVER) = Some(make_browser_dap_server());
    }
    0
}

/// Stage a binary `.temen` module at `[ptr, len)` for the next DAP `launch`/`attach` (`#3363`),
/// avoiding base64 JSON expansion in wasm32 linear memory.
#[no_mangle]
pub extern "C" fn temen_dap_stage_module(ptr: *const u8, len: usize) -> i32 {
    if ptr.is_null() || len == 0 {
        return -1;
    }
    // SAFETY: host guarantees `[ptr, len)` is a live allocation it just filled.
    let bytes = unsafe { host_slice(ptr, len) }.to_vec();
    ensure_server().stage_module(bytes);
    0
}

/// Stage canonical `v61` frozen artifact bytes at `[ptr, len)` for the next DAP `attach` (`#3363`),
/// avoiding base64 JSON expansion in wasm32 linear memory.
#[no_mangle]
pub extern "C" fn temen_dap_stage_artifact(ptr: *const u8, len: usize) -> i32 {
    if ptr.is_null() || len == 0 {
        return -1;
    }
    // SAFETY: host guarantees `[ptr, len)` is a live allocation it just filled.
    let bytes = unsafe { host_slice(ptr, len) }.to_vec();
    ensure_server().stage_artifact(bytes);
    0
}

/// Stage an immutable base file (`name`, `data`) for the next DAP session's `fs` overlay
/// (`#3363`, `#1719` — e.g. DOOM IWAD or Uxn ROM).
#[no_mangle]
pub extern "C" fn temen_dap_stage_fs_base(
    name_ptr: *const u8,
    name_len: usize,
    data_ptr: *const u8,
    data_len: usize,
) -> i32 {
    if name_ptr.is_null() || name_len == 0 || data_ptr.is_null() {
        return -1;
    }
    // SAFETY: host guarantees both slices are live allocations it just filled.
    let name_bytes = unsafe { host_slice(name_ptr, name_len) };
    let Ok(name) = core::str::from_utf8(name_bytes) else {
        return -1;
    };
    let data = unsafe { host_slice(data_ptr, data_len) }.to_vec();
    // SAFETY: single-threaded browser wasm.
    unsafe {
        *core::ptr::addr_of_mut!(DAP_FS_BASE) = Some((name.to_string(), data));
    }
    0
}

/// Feed one DAP request (a JSON object or batched JSON array at `[ptr, len)`) to the session server
/// and stash the JSON array of reply messages (`[response, event…]`) for [`temen_dap_response_ptr`]
/// and [`temen_dap_response_len`]. Returns `0`, or `-1` if the request isn't valid UTF-8 / JSON.
/// Lazily creates the server if [`temen_dap_reset`] wasn't called first.
#[no_mangle]
pub extern "C" fn temen_dap_request(ptr: *const u8, len: usize) -> i32 {
    // SAFETY: the host guarantees `[ptr, len)` is a live allocation it just filled.
    let bytes: &[u8] = unsafe { host_slice(ptr, len) };
    // SAFETY: single-reader stash, like the `temen_parse` accessors.
    let put = |data: Vec<u8>| unsafe { stash(&mut *core::ptr::addr_of_mut!(DAP_OUT), data) };
    let text = match core::str::from_utf8(bytes) {
        Ok(s) => s,
        Err(_) => {
            put(Vec::new());
            return -1;
        }
    };
    let req = match temen_dap::parse(text) {
        Some(j) => j,
        None => {
            put(Vec::new());
            return -1;
        }
    };
    clear_framebuffer();
    let server = ensure_server();
    let reply = match &req {
        temen_dap::Json::Arr(reqs) => {
            let mut msgs = Vec::new();
            for r in reqs {
                msgs.extend(server.handle(r));
            }
            temen_dap::Json::Arr(msgs)
        }
        _ => temen_dap::Json::Arr(server.handle(&req)),
    }
    .to_string()
    .into_bytes();
    // If stepping caused a reactor guest to present a `display` frame, surface it in `FB`/`FB_W`/`FB_H`.
    if let Some(frame) =
        unsafe { (*core::ptr::addr_of!(DAP_CAPS)).as_ref() }.and_then(|c| c.take_frame())
    {
        publish_framebuffer(frame);
    }
    put(reply);
    0
}

/// Export the live DAP session as raw canonical `v61` wire bytes stashed into
/// [`temen_dap_response_ptr`] / [`temen_dap_response_len`] (`#3363`), avoiding base64 JSON
/// overhead. `idle != 0` exports an idle boundary artifact suitable for [`crate::temen_onramp_thaw`]
/// (finishing an in-progress `tick` cleanly if needed). Returns `0` on success, `-1` on failure.
#[no_mangle]
pub extern "C" fn temen_dap_freeze_artifact(idle: i32) -> i32 {
    let put = |data: Vec<u8>| unsafe { stash(&mut *core::ptr::addr_of_mut!(DAP_OUT), data) };
    let Some(bytes) = ensure_server().freeze_artifact_bytes(idle != 0) else {
        put(Vec::new());
        return -1;
    };
    if let Some(frame) =
        unsafe { (*core::ptr::addr_of!(DAP_CAPS)).as_ref() }.and_then(|c| c.take_frame())
    {
        publish_framebuffer(frame);
    }
    put(bytes);
    0
}

/// Pointer / length of the most recent [`temen_dap_request`] or [`temen_dap_freeze_artifact`] reply.
#[no_mangle]
pub extern "C" fn temen_dap_response_ptr() -> *const u8 {
    unsafe { (*core::ptr::addr_of!(DAP_OUT)).0 }
}

#[no_mangle]
pub extern "C" fn temen_dap_response_len() -> usize {
    unsafe { (*core::ptr::addr_of!(DAP_OUT)).1 }
}
