//! Browser DAP session seam (`temen_dap_*`) over [`temen_dap::DapServer`] (`#3361`).
//!
//! Feeds single JSON objects or batched JSON arrays (`[req, ...]`) through `DapServer::handle`
//! and stashes the concatenated JSON reply array for [`temen_dap_response_ptr`] /
//! [`temen_dap_response_len`].

use crate::{host_slice, stash};

/// The live DAP session's server (single-threaded, like every browser stash).
static mut DAP_SERVER: Option<temen_dap::DapServer> = None;
/// The stashed reply of the most recent [`temen_dap_request`].
static mut DAP_OUT: (*mut u8, usize) = (core::ptr::null_mut(), 0);

/// Start a fresh debug session (drop any prior server). Call before the `initialize` request so each
/// session begins clean.
#[no_mangle]
pub extern "C" fn temen_dap_reset() -> i32 {
    // SAFETY: single-threaded browser state, like `PARSE`/`OUT`.
    unsafe {
        *core::ptr::addr_of_mut!(DAP_SERVER) = Some(temen_dap::DapServer::new());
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
    // SAFETY: single-threaded; the server is only ever touched from the owning thread.
    let server = unsafe {
        let slot = &mut *core::ptr::addr_of_mut!(DAP_SERVER);
        if slot.is_none() {
            *slot = Some(temen_dap::DapServer::new());
        }
        slot.as_mut().unwrap()
    };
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
    put(reply);
    0
}

/// Pointer / length of the most recent [`temen_dap_request`] reply (a JSON array of DAP messages).
#[no_mangle]
pub extern "C" fn temen_dap_response_ptr() -> *const u8 {
    unsafe { (*core::ptr::addr_of!(DAP_OUT)).0 }
}

#[no_mangle]
pub extern "C" fn temen_dap_response_len() -> usize {
    unsafe { (*core::ptr::addr_of!(DAP_OUT)).1 }
}
