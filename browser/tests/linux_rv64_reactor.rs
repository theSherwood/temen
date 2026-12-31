//! **RV64GC Linux guest runs in the browser reactor (`#3549`)** — exercises the committed
//! `browser/web/assets/linux_rv64.temen` (`crates/temen-rv64` + `demos/linux_rv64/guest`) through
//! the exact `OnrampSession` Rust surface wrapped by `temen_browser.wasm`:
//! - Boots S-mode Sv39 + SBI v0.2 + Goldfish RTC + VirtIO-RNG + VirtIO-GPU + VirtIO-Input.
//! - Presents animated 160×120 RGBA frames through `virtio-gpu` -> Temen `display`.
//! - Delivers mouse pointer events through `mouse` -> `virtio-input` (`EV_ABS`) affecting pixels.
//! - Freezes a canonical `v66` snapshot (`OnrampSession::freeze`) and thaws into a fresh session
//!   (`OnrampSession::thaw`), verifying byte-identical post-thaw continuation.
//! - Compiles the guest through `temen_wasm_jit::emit_wasm` to prove browser `WasmJit` readiness.
//!
//! Rebuild `web/assets/linux_rv64.temen` with `ONLY=linux_rv64 bash scripts/rebuild-assets.sh`.

use temen_browser::{OnrampSession, STATUS_OK};

const W: u32 = 160;
const H: u32 = 120;

#[test]
fn linux_rv64_boots_animates_takes_input_and_roundtrips_v66_freeze_thaw() {
    let bytes = include_bytes!("../web/assets/linux_rv64.temen");
    let m = temen_encode::decode_module(bytes).expect("decode linux_rv64.temen");

    // 1. Open session (`main` boots Sv39 kernel and paints initial virtio-gpu frame).
    let mut s = OnrampSession::open(&m).expect("open linux_rv64.temen");
    let (st1, stdout1) = s.frame();
    assert_eq!(st1, STATUS_OK, "first tick succeeds");
    let f1 = s
        .take_frame()
        .expect("virtio-gpu presented 160x120 scanout on tick 1");
    assert_eq!((f1.width, f1.height), (W, H));
    assert_eq!(f1.rgba.len(), (W * H * 4) as usize);
    let _ = stdout1;

    // 2. Second tick advances frame counter so pixels change.
    let (st2, _) = s.frame();
    assert_eq!(st2, STATUS_OK);
    let f2 = s.take_frame().expect("frame 2 presented");
    assert_ne!(f1.rgba, f2.rgba, "virtio-gpu scanout animates across ticks");

    // 3. Freeze canonical v66 snapshot at frame 2, then branch into:
    //    (a) original session continuing to frame 3, and
    //    (b) freshly thawed session continuing to frame 3 — must match byte-for-byte!
    let snap = s.freeze(&m).expect("canonical v66 freeze_idle");
    assert!(!snap.is_empty());

    let (st3_orig, _) = s.frame();
    assert_eq!(st3_orig, STATUS_OK);
    let f3_orig = s.take_frame().expect("orig frame 3");

    let mut thawed = OnrampSession::thaw(&snap, &m, None).expect("canonical v66 thaw");
    let (st3_thaw, _) = thawed.frame();
    assert_eq!(st3_thaw, STATUS_OK);
    let f3_thaw = thawed.take_frame().expect("thawed frame 3");
    assert_eq!(
        f3_orig.rgba, f3_thaw.rgba,
        "thawed linux_rv64 session continues byte-identically from v66 snapshot"
    );

    // 4. Push an EV_ABS pointer event into thawed session and step 2 ticks so the RV64 frame loop
    //    reaches the virtio-input poll at the top of the next frame and renders the new cursor tint.
    let mut steered = OnrampSession::thaw(&snap, &m, None).expect("thaw steered");
    steered.push_mouse(0, (1 << 24) | (140 << 12) | 90);
    let _ = steered.frame();
    let (st_in, _) = steered.frame();
    assert_eq!(st_in, STATUS_OK);
    let f_in = steered.take_frame().expect("steered frame");
    let (st4_thaw, _) = thawed.frame();
    assert_eq!(st4_thaw, STATUS_OK);
    let f4_thaw = thawed.take_frame().expect("unsteered frame 4");
    assert_ne!(
        f_in.rgba, f4_thaw.rgba,
        "mouse -> virtio-input EV_ABS changed RV64 guest scanout"
    );
}

#[test]
fn linux_rv64_emits_valid_wasm_jit_unit() {
    let bytes = include_bytes!("../web/assets/linux_rv64.temen");
    let mut m = temen_encode::decode_module(bytes).expect("decode linux_rv64.temen");
    temen_wasm_jit::outline_cap_calls(&mut m);
    let (wasm, emitted) = temen_wasm_jit::compile_module_tierup_paged(&m, false, 16)
        .expect("temen-wasm-jit emits tierup-paged wasm for linux_rv64");
    assert!(
        !wasm.is_empty() && wasm.starts_with(b"\0asm"),
        "expected valid wasm32 binary from temen-wasm-jit"
    );
    assert!(
        emitted.iter().any(|&ok| ok),
        "expected hot functions emitted to wasm32"
    );
}
