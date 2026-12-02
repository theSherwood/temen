//! Stage 2e browser embedder cutover tests (`#3204`): verify `temen-browser` executes
//! `temen_run`, `temen_run0`, `temen_run_bench`, `temen_run_shared` (`Region::shared`), and
//! `capture_exec` (`temen_run_capture`) through `temen-runtime` (`default-features = false`,
//! wasm32/wasm64-clean) without breaking the `EXPORTS.md` ABI.

use temen_browser::{
    capture_exec, run_guest, run_roundtrip, run_threads, temen_run, temen_run0, temen_run_bench,
    temen_run_shared, temen_status, STATUS_OK, STATUS_TRAP,
};

fn encode(src: &str) -> Vec<u8> {
    let m = temen_text::parse_module(src).expect("parse");
    temen_verify::verify_module(&m).expect("verify");
    temen_encode::encode_module(&m)
}

#[test]
fn browser_temen_run_and_temen_run0_execute_on_temen_runtime() {
    let bytes = encode(
        r#"
func (i64) -> (i64) {
block 0 (x: i64) {
  v1 = i64.const 10
  v2 = i64.add x v1
  return v2
}
}
"#,
    );
    let out = temen_run(bytes.as_ptr(), bytes.len(), 32);
    assert_eq!(temen_status(), STATUS_OK);
    assert_eq!(out, 42);

    // 0-arg module spawning a cooperative thread and joining it via temen-runtime!
    let th_bytes = encode(
        r#"
memory 16
func () -> (i64) {
block 0 () {
  vsp = i64.const 49152
  varg = i64.const 21
  vh = thread.spawn 1 vsp varg
  vst, vres = thread.join vh
  vout = i64.add vres vres
  return vout
}
}
func (i64, i64) -> (i64) {
block 0 (_sp: i64, x: i64) {
  return x
}
}
"#,
    );
    let out0 = temen_run0(th_bytes.as_ptr(), th_bytes.len());
    assert_eq!(temen_status(), STATUS_OK);
    assert_eq!(out0, 42);

    // Trap returns STATUS_TRAP.
    let trap_bytes = encode(
        r#"
func (i64) -> (i64) {
block 0 (_x: i64) {
  unreachable
}
}
"#,
    );
    let _ = temen_run(trap_bytes.as_ptr(), trap_bytes.len(), 0);
    assert_eq!(temen_status(), STATUS_TRAP);
}

#[test]
fn browser_temen_run_bench_and_shared_region_execute_on_temen_runtime() {
    let bench_bytes = encode(
        r#"
memory 16
func (i64, i32) -> (i32) {
block 0 (_sp: i64, n: i32) {
  v = i32.add n n
  return v
}
}
"#,
    );
    let res = temen_run_bench(bench_bytes.as_ptr(), bench_bytes.len(), 0, 49152, 21);
    assert_eq!(temen_status(), STATUS_OK);
    assert_eq!(res, 42);

    // `temen_run_shared`: guest writes directly into caller-owned `Region::shared` window.
    let shared_bytes = encode(
        r#"
memory 16
func (i64) -> (i64) {
block 0 (val: i64) {
  vp = i64.const 32768
  i64.store vp val
  v1 = i64.const 1
  vr = i64.add val v1
  return vr
}
}
"#,
    );
    let mut win = vec![0u8; 65536];
    let r = temen_run_shared(
        shared_bytes.as_ptr(),
        shared_bytes.len(),
        win.as_mut_ptr(),
        win.len(),
        99,
    );
    assert_eq!(r, 100);
    assert_eq!(
        i64::from_le_bytes(win[32768..32776].try_into().unwrap()),
        99
    );
}

#[test]
fn browser_capture_exec_seeds_and_captures_memory_on_temen_runtime() {
    let m = temen_text::parse_module(
        r#"
memory 16
func (i64) -> (i64) {
block 0 (delta: i64) {
  vp = i64.const 32768
  v0 = i64.load vp
  v1 = i64.add v0 delta
  i64.store vp v1
  return v1
}
}
"#,
    )
    .expect("parse");
    temen_verify::verify_module(&m).expect("verify");
    let mut init = vec![0u8; 36864];
    init[32768..32776].copy_from_slice(&100i64.to_le_bytes());
    let out = capture_exec(&m, &init, 42);
    assert_eq!(out.status, STATUS_OK);
    assert_eq!(out.value, 142);
    assert_eq!(out.snapshot.len(), init.len());
    assert_eq!(
        i64::from_le_bytes(out.snapshot[32768..32776].try_into().unwrap()),
        142
    );
}

#[test]
fn browser_smoke_probes_run_on_temen_runtime() {
    assert_eq!(run_guest(0), 0);
    assert_eq!(run_guest(1), 1_442_695_040_888_963_407);
    assert_eq!(run_roundtrip(), 1_442_695_040_888_963_407);
    assert_eq!(run_threads(), 4000);
}
