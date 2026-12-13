//! #1894 & #3319 — a **POSIX guest freezes**. The personality captures its guest-visible state
//! (memfs, root process fd table and file offsets, allocator, cwd and environment) via
//! [`temen_posix::Posix::capture_state`] / [`temen_posix::Posix::from_state`], while the
//! un-instrumented guest freezes and thaws natively via canonical `FrameSnap` snapshots across
//! Bytecode and Cranelift.

use std::sync::{
    atomic::{AtomicU32, Ordering},
    Arc, Mutex,
};
use temen_ir::{handles, Module};
use temen_kernel::{CapOutcome, ContextExit, ContextId, DomainControl, DomainId, GuestMem};
use temen_posix::Posix;
use temen_runtime::{
    compile_bytecode, compile_cranelift, module_digest, run, thaw, CapHandler, CapResult,
    RunConfig, RunMode,
};

const HEAP: (u64, u64) = (100_000, 120_000);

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
  vlim = i64.const 20
  vmore = i64.ne vi2 vlim
  br_if vmore 1(vl1, vfd1, vp11, vi2) 2(vl1, vfd1, vp11)
}
block 2 (vl2: i32, vfd2: i64, vp12: i64) {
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

struct FreezeOnNthWrite {
    inner: Arc<dyn CapHandler>,
    ctl: Mutex<Option<DomainControl>>,
    writes: AtomicU32,
    freeze_at: Option<u32>,
}

impl CapHandler for FreezeOnNthWrite {
    fn call(
        &self,
        domain: DomainId,
        ctx: ContextId,
        handle: i32,
        type_id: u32,
        op: u32,
        args: &[i64],
        mem: Option<&dyn GuestMem>,
    ) -> CapOutcome {
        let out = self.inner.call(domain, ctx, handle, type_id, op, args, mem);
        if op == 0 {
            let n = self.writes.fetch_add(1, Ordering::AcqRel);
            if self.freeze_at == Some(n) {
                if let Some(ref ctl) = *self.ctl.lock().unwrap() {
                    ctl.trigger_freeze();
                }
            }
        }
        out
    }

    fn call_ex(
        &self,
        domain: DomainId,
        ctx: ContextId,
        handle: i32,
        type_id: u32,
        op: u32,
        args: &[i64],
        mem: Option<&dyn GuestMem>,
    ) -> CapResult {
        let out = self
            .inner
            .call_ex(domain, ctx, handle, type_id, op, args, mem);
        if op == 0 {
            let n = self.writes.fetch_add(1, Ordering::AcqRel);
            if self.freeze_at == Some(n) {
                if let Some(ref ctl) = *self.ctl.lock().unwrap() {
                    ctl.trigger_freeze();
                }
            }
        }
        out
    }
}

fn guest_module() -> (Module, [u8; 32]) {
    let src = SRC.replace("POSIX_H", &handles::pack(0, 1).to_string());
    let m = temen_text::parse_module(&src).expect("parse");
    temen_verify::verify_module(&m).expect("verify");
    let digest = module_digest(&m);
    (m, digest)
}

fn posix_cfg(
    posix: &Posix,
    mode: RunMode,
    digest: [u8; 32],
    freeze_at_write: Option<u32>,
) -> RunConfig {
    let mut cfg = RunConfig {
        mode,
        module_digest: Some(digest),
        ..RunConfig::default()
    };
    cfg.limits.fuel = 10_000_000;
    posix.configure_run(&mut cfg);
    if freeze_at_write.is_some() {
        let wrapper = Arc::new(FreezeOnNthWrite {
            inner: cfg.caps,
            ctl: Mutex::new(None),
            writes: AtomicU32::new(0),
            freeze_at: freeze_at_write,
        });
        let w_cb = Arc::clone(&wrapper);
        let prev = cfg.on_domain_created.take();
        cfg.on_domain_created = Some(Arc::new(move |id, ctl| {
            if let Some(ref p) = prev {
                p(id, ctl.clone());
            }
            if id == DomainId(0) {
                *w_cb.ctl.lock().unwrap() = Some(ctl);
            }
        }));
        cfg.caps = wrapper;
    }
    cfg
}

#[test]
fn a_posix_guest_freezes_mid_loop_and_thaws_through_the_codec() {
    let (m, digest) = guest_module();

    // Uninterrupted run on Cooperative Bytecode.
    let posix = Posix::new_runtime(HEAP.0, HEAP.1, Vec::new());
    let out = run(
        compile_bytecode(&m).expect("compile"),
        0,
        &[],
        posix_cfg(&posix, RunMode::Cooperative, digest, None),
    );
    assert_eq!(
        out.exit,
        ContextExit::Returned(vec![20_001]),
        "uninterrupted: twenty bytes read, the next block"
    );
    assert_eq!(posix.read_file("/f"), Some(vec![b'x'; 20]));

    // Freeze mid-loop after 10 writes on Cooperative Bytecode, with `/f` open and part-written.
    let posix_f = Posix::new_runtime(HEAP.0, HEAP.1, Vec::new());
    let frozen = run(
        compile_bytecode(&m).expect("compile"),
        0,
        &[],
        posix_cfg(&posix_f, RunMode::Cooperative, digest, Some(9)),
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
            compile_cranelift(&m).expect("compile cranelift")
        } else {
            compile_bytecode(&m).expect("compile bytecode")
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

        let again = Posix::from_state(&restored.capture_state()).expect("re-restore");
        assert_eq!(again.capture_state(), restored.capture_state());
    }
}
