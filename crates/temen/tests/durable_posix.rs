//! #1894 — a **POSIX guest freezes**. The personality captures its guest-visible state (memfs,
//! root process fd table and file offsets, allocator, cwd and environment) via
//! [`temen_posix::Posix::capture_state`] / [`temen_posix::Posix::from_state`], while the guest
//! execution freezes and thaws through native `temen-runtime` v56 snapshots across Bytecode and
//! Cranelift.
//!
//! The guest `malloc`s, opens `/f` for writing, `chdir`s, then writes one byte per loop iteration;
//! the freeze lands mid-loop. After the loop it `malloc`s again, closes, re-opens `/f` and reads it
//! back. Uninterrupted and thawed alike it answers `20·1000 + 1`, and the thawed personality's cwd
//! is `/d`.

use temen_durable::{init_durable_window, transform_module_assume_confined};
use temen_ir::durable_abi::ShadowArena;
use temen_ir::{handles, Memory, Module};
use temen_kernel::ContextExit;
use temen_posix::Posix;
use temen_runtime::module_digest;
use temen_runtime::{compile_bytecode, compile_cranelift, run, thaw, RunConfig, RunMode};

const ARENA: ShadowArena = ShadowArena::new(16448, 65536);
const SIZE_LOG2: u8 = 17;
const WINDOW: usize = 1 << SIZE_LOG2;
const HEAP: (u64, u64) = (100_000, 120_000);

/// `op(args)` on the personality: `call.cap HOST_PROC op`, every argument and result an `i64`.
/// At iteration 10, if `FREEZE_AT` is non-zero, flips the shadow freeze word so the freeze lands
/// mid-loop with `/f` open and half-written.
const SRC: &str = r#"
memory 17
data 66000 "/f"
data 66010 "/d"
data 66020 "x"
func () -> (i64) {
block 0 () {
  vl = i32.const POSIX_H
  v16 = i64.const 16
  vp1 = call.cap 268435456 2 (i64) -> (i64) vl (v16)
  vpath = i64.const 66000
  vplen = i64.const 2
  vflags = i64.const 65
  vfd = call.cap 268435456 5 (i64, i64, i64) -> (i64) vl (vpath, vplen, vflags)
  vdir = i64.const 66010
  vc = call.cap 268435456 10 (i64, i64) -> (i64) vl (vdir, vplen)
  vz = i64.const 0
  br 1(vl, vfd, vp1, vz)
}
block 1 (vl1: i32, vfd1: i64, vp11: i64, vi: i64) {
  vx = i64.const 66020
  vone = i64.const 1
  vw = call.cap 268435456 0 (i64, i64, i64) -> (i64) vl1 (vfd1, vx, vone)
  vi2 = i64.add vi vone
  vten = i64.const FREEZE_AT
  vflip = i64.eq vi2 vten
  br_if vflip 2(vl1, vfd1, vp11, vi2) 3(vl1, vfd1, vp11, vi2)
}
block 2 (vl3: i32, vfd3: i64, vp13: i64, vi3: i64) {
  vsa = i64.const FREEZE_WORD
  vsu = i32.const 1
  i32.store vsa vsu
  br 3(vl3, vfd3, vp13, vi3)
}
block 3 (vl4: i32, vfd4: i64, vp14: i64, vi4: i64) {
  vlim = i64.const 20
  vmore = i64.ne vi4 vlim
  br_if vmore 1(vl4, vfd4, vp14, vi4) 4(vl4, vfd4, vp14)
}
block 4 (vl2: i32, vfd2: i64, vp12: i64) {
  v16b = i64.const 16
  vp2 = call.cap 268435456 2 (i64) -> (i64) vl2 (v16b)
  vcl = call.cap 268435456 6 (i64) -> (i64) vl2 (vfd2)
  vpath2 = i64.const 66000
  vplen2 = i64.const 2
  vro = i64.const 0
  vfd3 = call.cap 268435456 5 (i64, i64, i64) -> (i64) vl2 (vpath2, vplen2, vro)
  vbuf = i64.const 67000
  vcap = i64.const 100
  vn = call.cap 268435456 1 (i64, i64, i64) -> (i64) vl2 (vfd3, vbuf, vcap)
  vk = i64.const 1000
  vnk = i64.mul vn vk
  vgap = i64.sub vp2 vp12
  vsix = i64.const 16
  vnext = i64.eq vgap vsix
  vd64 = i64.extend_i32_u vnext
  vr = i64.add vnk vd64
  return vr
  }
}
"#;

fn instrumented(freeze_at: i64) -> (Module, [u8; 32]) {
    let word = ARENA.freeze_word().expect("the arena holds the word");
    let src = SRC
        .replace("POSIX_H", &handles::pack(0, 1).to_string())
        .replace("FREEZE_AT", &freeze_at.to_string())
        .replace("FREEZE_WORD", &word.to_string());
    let mut m = temen_text::parse_module(&src).expect("parse");
    m.memory = Some(Memory {
        size_log2: SIZE_LOG2,
        shadow: Some(ARENA),
    });
    let inst = transform_module_assume_confined(&m).expect("transform");
    temen_verify::verify_module(&inst).expect("verify");
    let digest = module_digest(&inst);
    (inst, digest)
}

fn seed_with_data(inst: &Module, mut win: Vec<u8>) -> Vec<u8> {
    for seg in &inst.data {
        let start = seg.offset as usize;
        let end = start + seg.bytes.len();
        if end > win.len() {
            win.resize(end, 0);
        }
        win[start..end].copy_from_slice(&seg.bytes);
    }
    win
}

fn posix_cfg(
    posix: &Posix,
    mode: RunMode,
    digest: [u8; 32],
    init_mem: Option<Vec<u8>>,
) -> RunConfig {
    let mut cfg = RunConfig {
        mode,
        init_mem,
        module_digest: Some(digest),
        ..RunConfig::default()
    };
    cfg.limits.fuel = 10_000_000;
    posix.configure_run(&mut cfg);
    cfg
}

#[test]
fn a_posix_guest_freezes_mid_loop_and_thaws_through_the_codec() {
    let (plain, plain_digest) = instrumented(0);
    let (inst, digest) = instrumented(10);

    // Uninterrupted run on Cooperative Bytecode.
    let posix = Posix::new_runtime(HEAP.0, HEAP.1, Vec::new());
    let win = seed_with_data(&plain, init_durable_window(WINDOW, ARENA));
    let out = run(
        compile_bytecode(&plain).expect("compile"),
        0,
        &[],
        posix_cfg(&posix, RunMode::Cooperative, plain_digest, Some(win)),
    );
    assert_eq!(
        out.exit,
        ContextExit::Returned(vec![20_001]),
        "uninterrupted: twenty bytes read, the next block"
    );
    assert_eq!(posix.read_file("/f"), Some(vec![b'x'; 20]));

    // Freeze mid-loop on Cooperative Bytecode, with `/f` open and part-written.
    let posix_f = Posix::new_runtime(HEAP.0, HEAP.1, Vec::new());
    let fwin = seed_with_data(&inst, init_durable_window(WINDOW, ARENA));
    let frozen = run(
        compile_bytecode(&inst).expect("compile"),
        0,
        &[],
        posix_cfg(&posix_f, RunMode::Cooperative, digest, Some(fwin)),
    );
    let snap = frozen.snapshot.expect("expected mid-loop freeze snapshot");
    let state = posix_f.capture_state();

    // Thaw into both Cooperative Bytecode and Cranelift!
    for (label, mode, cl) in [
        ("bytecode", RunMode::Cooperative, false),
        ("cranelift", RunMode::Parallel, true),
    ] {
        let restored = Posix::from_state(&state).expect("Posix::from_state");
        assert_eq!(restored.cwd(), "/d", "{label}: the cwd rode");
        let partial = restored.read_file("/f").expect("the file rode");
        assert!(
            !partial.is_empty() && partial.len() < 20,
            "{label}: frozen mid-loop: {} bytes written",
            partial.len()
        );
        let eng = if cl {
            compile_cranelift(&inst).expect("compile cranelift")
        } else {
            compile_bytecode(&inst).expect("compile bytecode")
        };
        let thawed = thaw(
            eng,
            digest,
            0,
            &snap,
            posix_cfg(&restored, mode, digest, None),
        )
        .unwrap_or_else(|e| panic!("{label}: thaw failed: {e}"));
        assert_eq!(
            thawed.exit,
            ContextExit::Returned(vec![20_001]),
            "{label}: the thaw writes on at the carried offset"
        );
        assert_eq!(restored.read_file("/f"), Some(vec![b'x'; 20]));

        // §12.6: the thawed personality's state re-captures to the bytes it was restored from.
        let again = Posix::from_state(&restored.capture_state()).expect("re-restore");
        assert_eq!(again.capture_state(), restored.capture_state());
    }
}
