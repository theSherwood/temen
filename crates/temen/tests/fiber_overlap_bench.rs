//! Single-vCPU fiber-overlap probe (run on demand, not in CI):
//!
//!   cargo test -p temen --test fiber_overlap_bench -- --ignored --nocapture
//!
//! **What it measures and why.** The IoRing retirement (DESIGN.md §12) recorded one known loss:
//! `submit_async`/`reap` was the only *single-vCPU* compute/host overlap. Fiber-park promotion
//! (the FIBER_PARK arc) is its replacement: one vCPU resumes `n` fibers, each punting one
//! blocking `call.cap` (block = 2 ms) — every punt's pool job is dispatched at park time, so all
//! `n` co-reside on the K=4 offload pool and the batch completes in ~ceil(n/K)·2 ms instead of
//! the serialized n·2 ms. The **root lane** (the same `n` punts made sequentially from the root,
//! each vCPU-parking alone) is the in-file serialized baseline.
//!
//! Checksums are asserted across all engines *before* timing (never benchmark a miscompile); the
//! timing itself is print-only — the rendezvous-pinned correctness lives in `fiber_punt_jit.rs` /
//! `fiber_punt_diff.rs`, never here.
#![cfg(any(
    all(unix, target_arch = "x86_64"),
    all(unix, target_arch = "aarch64"),
    all(windows, target_arch = "x86_64")
))]

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use temen_ir::handles;
use temen_kernel::{
    CapOutcome, ContextExit, ContextId, DomainControl, DomainId, GuestMem, Trap, WaitKey,
    WaitableId, WakeReason,
};
use temen_runtime::{
    compile_bytecode, compile_cranelift, run, CapHandler, Engine, GrantKind, InitialGrant,
    RunConfig, RunMode,
};
use temen_text::parse_module;
use temen_verify::verify_module;

/// Deterministic transform for the async offload probe.
fn mix(arg: i64) -> i64 {
    arg.wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407)
}

type InFlightMap = HashMap<ContextId, (WaitableId, Option<i64>)>;

/// Minimal test-only async `CapHandler` that offloads `op 0` onto a thread sleeping `delay`,
/// then wakes the parked context via `WaitIndex::notify_all` (replaces retired `Blocking`).
struct SleepMixCap {
    delay: Duration,
    /// When `true`, synchronize with the spawned worker so it completes and calls `notify_all`
    /// *before* `call` returns `CapOutcome::Park` — deterministically forcing `#3429`'s lost-wake
    /// interleaving unless `CapHandler::still_waiting` is implemented.
    complete_before_return: bool,
    punts: AtomicU64,
    next_waitable: AtomicU64,
    ctl: Mutex<Option<DomainControl>>,
    in_flight: Arc<Mutex<InFlightMap>>,
}

impl SleepMixCap {
    fn new(delay: Duration) -> Arc<Self> {
        Self::with_mode(delay, false)
    }

    fn with_mode(delay: Duration, complete_before_return: bool) -> Arc<Self> {
        Arc::new(Self {
            delay,
            complete_before_return,
            punts: AtomicU64::new(0),
            next_waitable: AtomicU64::new(0x5000_0001),
            ctl: Mutex::new(None),
            in_flight: Arc::new(Mutex::new(HashMap::new())),
        })
    }

    fn punts(&self) -> u64 {
        self.punts.load(Ordering::Relaxed)
    }
}

impl CapHandler for SleepMixCap {
    fn call(
        &self,
        _d: DomainId,
        ctx: ContextId,
        _h: i32,
        type_id: u32,
        op: u32,
        args: &[i64],
        _mem: Option<&dyn GuestMem>,
    ) -> CapOutcome {
        if type_id != 100 || op != 0 {
            return CapOutcome::Trap(Trap::CapFault);
        }
        let arg = args.first().copied().unwrap_or(0);
        let mut map = self.in_flight.lock().unwrap();
        if let Some(&(wid, res)) = map.get(&ctx) {
            if let Some(val) = res {
                map.remove(&ctx);
                return CapOutcome::Ready(vec![val]);
            }
            return CapOutcome::Park {
                key: WaitKey::Object(wid),
                deadline: None,
                interruptible: false,
            };
        }
        let wid = WaitableId(self.next_waitable.fetch_add(1, Ordering::Relaxed));
        map.insert(ctx, (wid, None));
        drop(map);
        self.punts.fetch_add(1, Ordering::Relaxed);

        let delay = self.delay;
        let ctl = self.ctl.lock().unwrap().clone();
        let in_flight = Arc::clone(&self.in_flight);
        let handle = std::thread::spawn(move || {
            if !delay.is_zero() {
                std::thread::sleep(delay);
            }
            let val = mix(arg);
            {
                let mut m = in_flight.lock().unwrap();
                if let Some(entry) = m.get_mut(&ctx) {
                    entry.1 = Some(val);
                }
            }
            if let Some(ctl) = ctl {
                ctl.waits()
                    .notify_all(WaitKey::Object(wid), WakeReason::Ready);
            }
        });
        if self.complete_before_return {
            let _ = handle.join();
        }
        CapOutcome::Park {
            key: WaitKey::Object(wid),
            deadline: None,
            interruptible: false,
        }
    }

    fn still_waiting(&self, key: WaitKey) -> bool {
        let WaitKey::Object(wid) = key else {
            return true;
        };
        let map = self.in_flight.lock().unwrap();
        map.values().any(|&(w, res)| w == wid && res.is_none())
    }
}

/// Fiber lane `(i32 h) -> (i64)`: create `n` fibers (handles stored at window 16400+8i, above the
/// #1094 NULL guard), resume each once (each punts `SleepMixCap(i)` and parks), then poll each to
/// completion in order, summing `mix(i)`. The resume arg packs `h | (i << 16)`.
fn fiber_lane(n: u64) -> String {
    format!(
        "memory 16
func (i32) -> (i64) {{
block 0 (v0: i32) {{
  vh64 = i64.extend_i32_u v0
  vi0 = i64.const 0
  br 1(vi0, vh64)
}}
block 1 (vi: i64, vh: i64) {{
  vn = i64.const {n}
  vlt = i64.lt_u vi vn
  br_if vlt 2(vi, vh) 3(vh)
}}
block 2 (vi2: i64, vh2: i64) {{
  vf = ref.func 1
  vz = i64.const 0
  vk = cont.new vf vz
  vsh = i64.const 16
  vsw = i64.shl vi2 vsh
  varg = i64.or vh2 vsw
  vs, vv = cont.resume vk varg
  veight = i64.const 8
  voff = i64.mul vi2 veight
  vb = i64.const 16400
  va = i64.add vb voff
  i64.store va vk
  vone = i64.const 1
  vnext = i64.add vi2 vone
  br 1(vnext, vh2)
}}
block 3 (vh3: i64) {{
  vj0 = i64.const 0
  vsum0 = i64.const 0
  br 4(vj0, vsum0, vh3)
}}
block 4 (vj: i64, vsum: i64, vh4: i64) {{
  vn2 = i64.const {n}
  vlt2 = i64.lt_u vj vn2
  br_if vlt2 5(vj, vsum, vh4) 8(vsum)
}}
block 5 (vj2: i64, vsum2: i64, vh5: i64) {{
  veight2 = i64.const 8
  voff2 = i64.mul vj2 veight2
  vb2 = i64.const 16400
  va2 = i64.add vb2 voff2
  vk2 = i64.load va2
  vsh2 = i64.const 16
  vsw2 = i64.shl vj2 vsh2
  varg2 = i64.or vh5 vsw2
  br 6(vj2, vsum2, vh5, vk2, varg2)
}}
block 6 (vj3: i64, vsum3: i64, vh6: i64, vk3: i64, varg3: i64) {{
  vs3, vv3 = cont.resume vk3 varg3
  vone3 = i32.const 1
  vdone = i32.eq vs3 vone3
  br_if vdone 7(vj3, vsum3, vh6, vv3) 6(vj3, vsum3, vh6, vk3, varg3)
}}
block 7 (vj4: i64, vsum4: i64, vh7: i64, vv4: i64) {{
  vsum5 = i64.add vsum4 vv4
  vone4 = i64.const 1
  vjn = i64.add vj4 vone4
  br 4(vjn, vsum5, vh7)
}}
block 8 (vr: i64) {{
  return vr
  }}
}}
func (i64, i64) -> (i64) {{
block 0 (vsp: i64, varg: i64) {{
  vmask = i64.const 65535
  vh = i64.and varg vmask
  vhi = i32.wrap_i64 vh
  vsh = i64.const 16
  vi = i64.shr_u varg vsh
  vr = call.cap 100 0 (i64) -> (i64) vhi (vi)
  return vr
  }}
}}
"
    )
}

/// Root lane `(i32 h) -> (i64)`: the same `n` punts made sequentially from the root — each
/// vCPU-parks alone, so the batch serializes at n·block (the pre-arc shape, the baseline).
fn root_lane(n: u64) -> String {
    format!(
        "func (i32) -> (i64) {{
block 0 (v0: i32) {{
  vi0 = i64.const 0
  vs0 = i64.const 0
  br 1(v0, vi0, vs0)
}}
block 1 (vh: i32, vi: i64, vsum: i64) {{
  vn = i64.const {n}
  vlt = i64.lt_u vi vn
  br_if vlt 2(vh, vi, vsum) 3(vsum)
}}
block 2 (vh2: i32, vi2: i64, vsum2: i64) {{
  vr = call.cap 100 0 (i64) -> (i64) vh2 (vi2)
  vsum3 = i64.add vsum2 vr
  vone = i64.const 1
  vnext = i64.add vi2 vone
  br 1(vh2, vnext, vsum3)
}}
block 3 (vr2: i64) {{
  return vr2
  }}
}}
"
    )
}

fn parse(src: &str) -> temen_ir::Module {
    let m = parse_module(src).expect("parse");
    verify_module(&m).expect("verify");
    m
}

const N: u64 = 8;
const BLOCK: Duration = Duration::from_millis(2);
const WARM: usize = 2;
const TIMED: usize = 10;

fn want(n: u64) -> i64 {
    (0..n as i64).map(mix).fold(0i64, |a, b| a.wrapping_add(b))
}

fn run_blocking(eng: Engine, mode: RunMode) -> (i64, u64) {
    run_blocking_with(eng, mode, SleepMixCap::new(BLOCK))
}

fn run_blocking_with(eng: Engine, mode: RunMode, cap: Arc<SleepMixCap>) -> (i64, u64) {
    let cap_ctl = Arc::clone(&cap);
    let h = handles::pack(0, 1) as i32 as i64;
    let cfg = RunConfig {
        mode,
        external_wake: true,
        caps: Arc::clone(&cap) as Arc<dyn CapHandler>,
        on_domain_created: Some(Arc::new(move |_id, ctl| {
            *cap_ctl.ctl.lock().unwrap() = Some(ctl);
        })),
        initial_grants: vec![InitialGrant {
            name: "sleep_mix".into(),
            kind: GrantKind::Host {
                type_id: 100,
                inner_handle: 0,
            },
        }],
        ..RunConfig::default()
    };
    let out = run(eng, 0, &[h], cfg);
    let val = match out.exit {
        ContextExit::Returned(vals) => vals[0],
        other => panic!("unexpected outcome {other:?}"),
    };
    (val, cap.punts())
}

fn time_lane(label: &str, w: i64, mut run_once: impl FnMut() -> i64) {
    for _ in 0..WARM {
        assert_eq!(
            run_once(),
            w,
            "{label}: checksum (never benchmark a miscompile)"
        );
    }
    let mut best = Duration::MAX;
    let mut total = Duration::ZERO;
    for _ in 0..TIMED {
        let t0 = Instant::now();
        let got = run_once();
        let dt = t0.elapsed();
        assert_eq!(got, w, "{label}: checksum");
        best = best.min(dt);
        total += dt;
    }
    println!(
        "  {label:<28} best {:>7.2} ms   avg {:>7.2} ms",
        best.as_secs_f64() * 1e3,
        total.as_secs_f64() * 1e3 / TIMED as f64
    );
}

#[test]
#[ignore = "perf probe — run with --ignored --nocapture"]
fn single_vcpu_fiber_overlap_vs_serialized_root() {
    let fiber_m = parse(&fiber_lane(N));
    let root_m = parse(&root_lane(N));
    let floor_m = parse(&fiber_lane(0));
    println!(
        "\nn={N} punts, block={:?}, pool K=4 — anchors (DESIGN §12): ring ~5.2–5.8 ms, \
         threaded ~5.1–5.5 ms, serialized 18.5 ms",
        BLOCK
    );

    println!("fiber lane (one vCPU, n fibers — the promotion overlap):");
    let fiber_bc = compile_bytecode(&fiber_m).expect("bytecode");
    let fiber_jit = compile_cranelift(&fiber_m).expect("cranelift");
    time_lane("bytecode-coop", want(N), || {
        run_blocking(fiber_bc.clone(), RunMode::Cooperative).0
    });
    time_lane("bytecode-par", want(N), || {
        run_blocking(fiber_bc.clone(), RunMode::Parallel).0
    });
    time_lane("cranelift-jit", want(N), || {
        run_blocking(fiber_jit.clone(), RunMode::Parallel).0
    });

    println!("root lane (sequential punts — the serialized baseline):");
    let root_bc = compile_bytecode(&root_m).expect("bytecode");
    let root_jit = compile_cranelift(&root_m).expect("cranelift");
    let floor_jit = compile_cranelift(&floor_m).expect("cranelift");
    time_lane("bytecode (root)", want(N), || {
        run_blocking(root_bc.clone(), RunMode::Cooperative).0
    });
    time_lane("cranelift-jit (floor)", 0, || {
        run_blocking(floor_jit.clone(), RunMode::Parallel).0
    });
    time_lane("cranelift-jit (root)", want(N), || {
        run_blocking(root_jit.clone(), RunMode::Parallel).0
    });
}

/// Diagnostic (gating): the fiber lane must actually PUNT on every engine — a lane that ran its
/// blocking calls inline would silently benchmark the wrong thing.
#[test]
fn the_fiber_lane_punts_on_every_engine() {
    let m = parse(&fiber_lane(N));
    let w = want(N);

    for (label, eng, mode) in [
        (
            "bytecode-coop",
            compile_bytecode(&m).expect("bytecode"),
            RunMode::Cooperative,
        ),
        (
            "bytecode-par",
            compile_bytecode(&m).expect("bytecode"),
            RunMode::Parallel,
        ),
        (
            "cranelift",
            compile_cranelift(&m).expect("cranelift"),
            RunMode::Parallel,
        ),
    ] {
        let (got, punts) = run_blocking(eng, mode);
        assert_eq!(got, w, "{label}: checksum");
        assert_eq!(punts, N, "{label}: one punt per fiber");
    }
}

/// Regression for `#3429`: when the offload worker finishes and calls `notify_all` *before*
/// `WaitIndex::register_object_checked` registers the parked fiber, `CapHandler::still_waiting`
/// must return `false` so the wake is never lost and the fiber never hangs forever.
#[test]
fn sleep_mix_cap_fast_completion_before_park_registration_never_loses_wake_3429() {
    let m = parse(&fiber_lane(N));
    let w = want(N);

    for (label, eng, mode) in [
        (
            "bytecode-coop",
            compile_bytecode(&m).expect("bytecode"),
            RunMode::Cooperative,
        ),
        (
            "bytecode-par",
            compile_bytecode(&m).expect("bytecode"),
            RunMode::Parallel,
        ),
        (
            "cranelift",
            compile_cranelift(&m).expect("cranelift"),
            RunMode::Parallel,
        ),
    ] {
        let cap = SleepMixCap::with_mode(Duration::ZERO, true);
        let (got, punts) = run_blocking_with(eng, mode, cap);
        assert_eq!(got, w, "{label}: checksum");
        assert_eq!(punts, N, "{label}: one punt per fiber");
    }
}
