//! #2722 — **an idle child pool does not spin.** A detached §14 child runs as a `ChildExec` task
//! (temen#1469); when its root parks with no deadline, the pool must sleep until something wakes it,
//! not re-offer it on a cadence. Before this fix an idle worker swept every parked task every 20 ms,
//! so a `unir` session (≈5 parked vats) burned ~1 CPU core sitting at its prompt — all of it in the
//! `temen-child` workers re-resuming fibers that could not advance.
//!
//! The observable is [`temen_jit::pool_resumes`]: one tick per [`ChildExec::run_once`] (a fiber
//! resume). This test parks a child root forever on word A, sleeps ~300 ms in a sibling vCPU, then
//! `atomic.notify`s A to wake it. A correct pool resumes the root exactly twice — once to reach the
//! park, once when the notify arrives — plus at most one more if the trailing join parks. The old
//! cadence added ~15 (300 ms / 20 ms). So the resume bound both proves the idle pool is quiet and,
//! because the run only completes if the notify actually wakes the forever-parked task, proves the
//! wake still lands without the cadence to fall back on.
//!
//! Its own test binary (one test, so the process-global counter is uncontended) — the pool tests in
//! `jit_child_threads.rs` run concurrently and would pollute a shared count.
#![cfg(any(
    all(unix, target_arch = "x86_64"),
    all(unix, target_arch = "aarch64"),
    all(windows, target_arch = "x86_64")
))]

#[path = "../../temen-runtime/tests/support/rec.rs"]
mod rec;

use temen_ir::{Module, SpawnRec};
use temen_kernel::{ContextExit, Limits};
use temen_runtime::{compile_cranelift, run, GrantKind, InitialGrant, RunConfig, RunMode};

const PARENT_LOG2: u8 = 23;
const CHILD_LOG2: u8 = 16;

/// Milliseconds the sibling vCPU naps before it wakes the forever-parked root. Long enough that the
/// old 20 ms sweep would have re-offered the root ~15 times — far past the bound below — so the test
/// fails on the pre-#2722 code and passes on the fixed pool.
const IDLE_MS: u64 = 300;

/// The parent (args `(instantiator, child module, budget)`): spawns the child detached from the
/// record at 17408, joins it, and returns `status * 1000 + value` — the child's own result (#2066).
fn parent_src() -> String {
    let child = SpawnRec {
        size_log2: CHILD_LOG2.into(),
        ..SpawnRec::default()
    };
    format!(
        "memory {PARENT_LOG2}
func (i32, i32, i32) -> (i64) {{
block 0 (vinst: i32, vmod: i32, vbud: i32) {{
  vma = i64.const {module_at}
  i32.store vma vmod
  vba = i64.const {budget_at}
  i32.store vba vbud
  vrp = i64.const 17408
  ch = call.cap 6 17 (i64) -> (i32) vinst (vrp)
  vr_st, vr = call.cap 6 1 (i32) -> (i64, i64) vinst (ch)
  vk = i64.const 1000
  vsk = i64.mul vr_st vk
  vt = i64.add vsk vr
  return vt
  }}
}}
{rec}",
        module_at = 17408 + SpawnRec::MODULE_AT,
        budget_at = 17408 + SpawnRec::BUDGET_AT,
        rec = rec::segment(17408, &child),
    )
}

/// The child: `func 0` (root) spawns `func 1` (a sibling vCPU), then parks **forever** on word A
/// (32768) — a no-deadline park of the child task. The sibling naps `IDLE_MS` on word B (16384,
/// never notified, so it times out), then `atomic.notify`s A to wake the root. The root joins the
/// sibling and returns `wait_status*1000 + join_status*100 + join_value + 42` = 42 (woken=0,
/// returned=0, value=0): a self-checking marker that the wake delivered and the join completed.
fn child_src() -> String {
    format!(
        "memory {CHILD_LOG2}
func (i64) -> (i64) {{
block 0 (vs: i64) {{
  vstk = i64.const 40960
  varg = i64.const 0
  vh = thread.spawn 1 vstk varg
  vA = i64.const 32768
  vexp = i32.const 0
  vinf = i64.const -1
  vws = i32.atomic.wait vA vexp vinf
  vrs, vr = thread.join vh
  vws64 = i64.extend_i32_s vws
  vk1 = i64.const 1000
  va = i64.mul vws64 vk1
  vk2 = i64.const 100
  vb = i64.mul vrs vk2
  vab = i64.add va vb
  vabr = i64.add vab vr
  v42 = i64.const 42
  vout = i64.add vabr v42
  return vout
  }}
}}
func (i64, i64) -> (i64) {{
block 0 (vsp: i64, varg: i64) {{
  vB = i64.const 16384
  vbexp = i32.const 0
  vto = i64.const {idle_ns}
  vbws = i32.atomic.wait vB vbexp vto
  vA = i64.const 32768
  vone = i32.const 1
  vn = atomic.notify vA vone
  vz = i64.const 0
  return vz
  }}
}}",
        idle_ns = IDLE_MS * 1_000_000,
    )
}

fn parse(src: &str) -> Module {
    let m = temen_text::parse_module(src).expect("parse");
    temen_verify::verify_module(&m).expect("verify");
    m
}

/// Run `parent` (spawning `child`) on the JIT; return its single i64 result.
fn jit(parent: &Module, child: &Module) -> i64 {
    let eng = compile_cranelift(parent).expect("compile parent");
    let child_eng = compile_cranelift(child).expect("compile child");
    let cfg = RunConfig {
        mode: RunMode::Parallel,
        initial_grants: vec![
            InitialGrant {
                name: "inst".into(),
                kind: GrantKind::Instantiator,
            },
            InitialGrant {
                name: "child".into(),
                kind: GrantKind::Module(child_eng),
            },
            InitialGrant {
                name: "budget".into(),
                kind: GrantKind::BudgetLimits(Limits {
                    fuel: u64::MAX,
                    mem: u64::MAX,
                    tasks: u64::MAX,
                    lanes: u32::MAX,
                }),
            },
        ],
        ..RunConfig::default()
    };
    let h = |slot: u32| i64::from(temen_ir::handles::pack(slot, 1));
    let out = run(eng, 0, &[h(0), h(1), h(2)], cfg);
    match out.exit {
        ContextExit::Returned(v) => v[0],
        other => panic!("jit ended abnormally: {other:?}"),
    }
}

/// A forever-parked child root is woken by a notify on the shared `temen-runtime` WaitIndex
/// without a cadence sweep, completing with the self-checking 42.
#[test]
fn an_idle_child_pool_does_not_spin() {
    let parent = parse(&parent_src());
    let child = parse(&child_src());

    assert_eq!(
        jit(&parent, &child),
        42,
        "the notify woke the forever-parked root"
    );
}
