//! **Warm-runtime snapshot of a `vm_map`-growing guest** (#816) — end-to-end through the real
//! `temen_warm_open`/`temen_warm_eval` FFI: a guest whose `warmup` grows the window past its declared
//! size must restore per eval to the same mapped geometry (the committed-extent round-trip), with
//! fresh-per-Run isolation intact. Before #816 this shape required the `WARM_MAPPED_LOG2` over-size
//! workaround (declared ≥ heap) — this guest deliberately declares a 64-KiB window and heaps past it.
//!
//! The negative half of the contract (an unseeded fresh `Mem` faults on the grown page) is pinned
//! at the engine seam in `temen-interp/tests/run_over_grown.rs`.

use std::sync::Mutex;
use temen_browser::{temen_status, temen_warm_close, temen_warm_eval, temen_warm_open, STATUS_OK};

/// The warm session is one process-global static: serialize the tests in this binary across it.
static WARM_LOCK: Mutex<()> = Mutex::new(());

/// Marker the warmup plants in the grown page; scratch cell the evals write (must NOT persist).
const MARKER: i64 = 424242;
const MARKER_ADDR: u64 = 65552; // 64 KiB + 16 — inside the vm_map-grown page
const SCRATCH_ADDR: u64 = 65560;

/// The memory (whole-window AddressSpace) handle `grant_onramp_caps_runtime` mints — slot 3 in the
/// deterministic grant order (stdout=0, stdin=1, exit=2, memory=3, …).
fn memory_handle() -> i32 {
    temen_ir::handles::pack(3, 1)
}

/// The two-phase growing guest. `warmup(sp)`: `vm_map` a 16-KiB page above the declared 64-KiB
/// window (whole page on every host page size), plant the marker there, and advance the on-ramp
/// brk word so the image capture covers the grown bytes. `eval_run(sp)`: read the marker plus the
/// scratch cell (fresh-per-Run: must be 0 every eval), write the scratch, and return
/// `marker + scratch`.
fn guest_text() -> String {
    let h = memory_handle();
    // The on-ramp brk word sits one guard up on the #1094 marked layout (`warm_read_brk`:
    // `scratch + POWERBOX_HEAP_BRK`, scratch = the module guard base) — where the warm host seeds it.
    let brk = temen_ir::POWERBOX_NULL_GUARD + temen_ir::POWERBOX_HEAP_BRK;
    format!(
        r#"memory 16
func (i64) -> (i64) {{
block 0 (vsp: i64) {{
  vas = i32.const {h}
  voff = i64.const 65536
  vlen = i64.const 16384
  vprot = i32.const 3
  vr = call.cap 5 0 (i64, i64, i32) -> (i64) vas (voff, vlen, vprot)
  vaddr = i64.const {MARKER_ADDR}
  vmark = i64.const {MARKER}
  i64.store vaddr vmark
  vbrkaddr = i64.const {brk}
  vbrk = i64.const 81920
  i64.store vbrkaddr vbrk
  return vr
  }}
}}
func (i64) -> (i64) {{
block 0 (vsp: i64) {{
  vaddr = i64.const {MARKER_ADDR}
  vm = i64.load vaddr
  vsaddr = i64.const {SCRATCH_ADDR}
  vs = i64.load vsaddr
  vseven = i64.const 7
  i64.store vsaddr vseven
  vsum = i64.add vm vs
  return vsum
  }}
}}
export 0 func "warmup" 0
export 1 func "eval_run" 1
"#
    )
}

#[test]
fn warm_session_restores_a_grown_heap_across_evals() {
    let _g = WARM_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let mut m = temen_text::parse_module(&guest_text()).expect("parse");
    // Belt-and-braces: the text `export` lines must have resolved (temen_warm_open requires both).
    assert!(m.resolve_export("warmup").is_some() && m.resolve_export("eval_run").is_some());
    temen_verify::verify_module(&m).expect("verify");
    let bytes = temen_encode::encode_module(&m);

    let live = temen_warm_open(bytes.as_ptr(), bytes.len());
    assert!(
        live > 0,
        "warm open must succeed for a growing guest (status {})",
        temen_status()
    );
    // The image must cover the grown marker (brk was advanced past it by warmup).
    assert!(
        live as u64 >= MARKER_ADDR + 8,
        "image covers the grown page (live {live})"
    );

    // Eval 1: marker restored from the grown page, scratch fresh (0) → MARKER + 0.
    let v1 = temen_warm_eval(core::ptr::null(), 0);
    assert_eq!(temen_status(), 0, "eval 1 status");
    assert_eq!(
        v1, MARKER,
        "eval 1 must read the vm_map-grown marker over a restored extent"
    );

    // Eval 2: identical — the restore re-establishes the SAME committed extent and the scratch the
    // prior eval wrote is wiped (fresh-per-Run isolation, INVARIANT #6).
    let v2 = temen_warm_eval(core::ptr::null(), 0);
    assert_eq!(temen_status(), 0, "eval 2 status");
    assert_eq!(
        v2, MARKER,
        "eval 2 must see byte-identical warm state (no scratch leak)"
    );

    temen_warm_close();
    // Ensure the module the test built stays alive to here (the FFI copied what it needed).
    m.exports.clear();
}

/// The #1734 guest. `warmup` `vm_map`s 16 KiB at [`TAIL`], above its brk, so the warm image's page
/// map holds a committed page past the captured bytes. `eval_run` returns the `i64` it finds at
/// `TAIL + 16`, then stores [`MARKER`] there.
fn tail_guest_text() -> String {
    let h = memory_handle();
    format!(
        r#"memory 16
func (i64) -> (i64) {{
block 0 (vsp: i64) {{
  vas = i32.const {h}
  vt = i64.const {TAIL}
  vlen = i64.const 16384
  vprot = i32.const 3
  vr = call.cap 5 0 (i64, i64, i32) -> (i64) vas (vt, vlen, vprot)
  return vr
  }}
}}
func (i64) -> (i64) {{
block 0 (vsp: i64) {{
  vaddr = i64.const {cell}
  vv = i64.load vaddr
  vmark = i64.const {MARKER}
  i64.store vaddr vmark
  return vv
  }}
}}
export 0 func "warmup" 0
export 1 func "eval_run" 1
"#,
        cell = TAIL + 16,
    )
}

/// Where the #1734 guest's warmup commits its page: above the brk.
const TAIL: i64 = 1 << 20;

/// #1734 — an eval leaves nothing for the next one. An eval may write a page warmup left committed
/// above its brk, and the next eval may read it without mapping it, so every restore zeroes it.
/// The restore is one body for every warm tier (`restore_warm_window`).
#[test]
fn an_eval_leaves_nothing_above_the_brk_for_the_next() {
    let _g = WARM_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let m = temen_text::parse_module(&tail_guest_text()).expect("parse");
    temen_verify::verify_module(&m).expect("verify");
    let bytes = temen_encode::encode_module(&m);
    assert!(temen_warm_open(bytes.as_ptr(), bytes.len()) > 0, "open");
    for eval in 1..=2 {
        assert_eq!(
            (temen_warm_eval(core::ptr::null(), 0), temen_status()),
            (0, STATUS_OK),
            "eval {eval} must find the page warmup committed zeroed"
        );
    }
    temen_warm_close();
}

/// #816 Slice C — native twin of `browser-durable-persist-reload-test.mjs`: freeze a `vm_map`-grown
/// durable guest through `temen_durable_freeze` and resume it on a fresh runtime via
/// `temen_durable_thaw_resume`, checking grown-page survival and clock replay (`42 + 77 = 119`).
#[test]
fn durable_freeze_thaw_replays_clock_and_grown_page() {
    let _g = WARM_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let arena_base: u64 = 16448;
    let freeze_word = arena_base + 16;
    let src = format!(
        r#"memory 17 shadow {arena_base} 65536
func (i32, i32) -> (i64) {{
block 0 (v0: i32, v1: i32) {{
  voff = i64.const 131072
  vlen = i64.const 65536
  vprot = i32.const 3
  vg = call.cap 5 0 (i64, i64, i32) -> (i64) v0 (voff, vlen, vprot)
  vaddr = i64.const 143367
  vmark = i64.const 77
  i64.store vaddr vmark
  vsa = i64.const {freeze_word}
  vsu = i32.const 1
  i32.store vsa vsu
  vz = i32.const 0
  vc = call.cap 2 0 (i32) -> (i64) v1 (vz)
  vld = i64.load vaddr
  vsum = i64.add vc vld
  return vsum
  }}
}}
"#
    );
    let m = temen_text::parse_module(&src).expect("parse durable guest");
    let bytes = temen_encode::encode_module(&m);
    let st = temen_browser::temen_durable_freeze(bytes.as_ptr(), bytes.len(), 42, 20);
    assert_eq!(st, STATUS_OK, "durable freeze must succeed");
    let art_ptr = temen_browser::temen_durable_art_ptr();
    let art_len = temen_browser::temen_durable_art_len();
    assert!(art_len > 32, "snapshot artifact must be non-trivial");
    let art = unsafe { core::slice::from_raw_parts(art_ptr, art_len) }.to_vec();
    let res = temen_browser::temen_durable_thaw_resume(
        bytes.as_ptr(),
        bytes.len(),
        art.as_ptr(),
        art.len(),
        9999,
    );
    assert_eq!(temen_status(), STATUS_OK, "durable thaw must succeed");
    assert_eq!(
        res, 119,
        "replayed clock (42) + grown-page marker (77) must survive freeze/thaw"
    );
}
