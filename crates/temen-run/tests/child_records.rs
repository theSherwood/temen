//! **#2359 — a parent keeps no powerbox of a child it has joined or detached**, nor its kill flag or
//! its result. A supervisor or server that spawns a child per request or per connection otherwise
//! grows with every child it has ever had.

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;

use temen_ir::{handles, Module, SpawnRec};
use temen_kernel::Limits;
use temen_runtime::{
    compile_bytecode, compile_cranelift, exit_values, run, GrantKind, InitialGrant, RunConfig,
    RunMode,
};

#[path = "../../temen-runtime/tests/support/rec.rs"]
mod rec;

/// Every byte this process holds, and the most it has held since [`held_at_most`] last reset it.
struct Counting;

static LIVE: AtomicUsize = AtomicUsize::new(0);
static PEAK: AtomicUsize = AtomicUsize::new(0);

fn grew(by: usize) {
    let now = LIVE.fetch_add(by, Ordering::Relaxed) + by;
    PEAK.fetch_max(now, Ordering::Relaxed);
}

// SAFETY: every call forwards to `System` with the caller's arguments; the counters only observe.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let p = unsafe { System.alloc(layout) };
        if !p.is_null() {
            grew(layout.size());
        }
        p
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        let p = unsafe { System.alloc_zeroed(layout) };
        if !p.is_null() {
            grew(layout.size());
        }
        p
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) };
        LIVE.fetch_sub(layout.size(), Ordering::Relaxed);
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let p = unsafe { System.realloc(ptr, layout, new_size) };
        if !p.is_null() {
            LIVE.fetch_sub(layout.size(), Ordering::Relaxed);
            grew(new_size);
        }
        p
    }
}

#[global_allocator]
static COUNTING: Counting = Counting;

/// The counters see the whole process, so one measurement runs at a time.
static ONE_AT_A_TIME: Mutex<()> = Mutex::new(());

/// The children of the two runs compared.
const FEW: u64 = 40;
const MANY: u64 = 440;

/// What a joined or detached child may leave behind: its spent slot (#2380), with the completion
/// cell beside it.
const PER_CHILD: usize = 512;

/// What `run` grew the process to, past what it held before.
fn held_at_most(run: impl FnOnce()) -> usize {
    let before = LIVE.load(Ordering::Relaxed);
    PEAK.store(before, Ordering::Relaxed);
    run();
    PEAK.load(Ordering::Relaxed).saturating_sub(before)
}

#[derive(Clone, Copy, Debug)]
enum End {
    Join,
    Detach,
}

fn src(n: u64, end: End) -> String {
    let take = match end {
        End::Join => "vst, vr = call.cap 6 1 (i32) -> (i64, i64) vi (vch)",
        End::Detach => {
            "vw = call 2 (vi, vch)
  vd = call.cap 6 10 (i32) -> (i32) vi (vch)
  vreturned = i32.const 1
  vret = i32.eq vw vreturned
  vr = i64.extend_i32_u vret"
        }
    };
    format!(
        "memory 16
func (i32, i32, i32) -> (i64) {{
block 0 (vinst: i32, vbud: i32, vmod: i32) {{
  vma = i64.const {module_at}
  i32.store vma vmod
  vba = i64.const {budget_at}
  i32.store vba vbud
  vn = i64.const {n}
  vz = i64.const 0
  br 1(vn, vz, vinst)
}}
block 1 (vleft: i64, vsum: i64, vi: i32) {{
  vrp = i64.const 17408
  vch = call.cap 6 17 (i64) -> (i32) vi (vrp)
  {take}
  vsum2 = i64.add vsum vr
  vone = i64.const 1
  vleft2 = i64.sub vleft vone
  vzero = i64.const 0
  vmore = i64.ne vleft2 vzero
  br_if vmore 1(vleft2, vsum2, vi) 2(vsum2)
}}
block 2 (vtotal: i64) {{
  return vtotal
}}
}}
func (i64, i64) -> (i64) {{
block 0 (vinst: i64, vas: i64) {{
  vseven = i64.const 7
  return vseven
}}
}}
func (i32, i32) -> (i32) {{
block 0 (vpi: i32, vpc: i32) {{
  br 1(vpi, vpc)
}}
block 1 (vqi: i32, vqc: i32) {{
  vp = call.cap 6 9 (i32) -> (i32) vqi (vqc)
  vrunning = i32.const 0
  vstill = i32.eq vp vrunning
  br_if vstill 1(vqi, vqc) 2(vp)
}}
block 2 (vended: i32) {{
  return vended
}}
}}
{rec}",
        module_at = 17408 + SpawnRec::MODULE_AT,
        budget_at = 17408 + SpawnRec::BUDGET_AT,
        rec = rec::segment(17408, &SpawnRec::default()),
    )
}

fn module(n: u64, end: End) -> Module {
    let m = temen_text::parse_module(&src(n, end)).expect("parse");
    temen_verify::verify_module(&m).expect("verify");
    m
}

fn want(n: u64, end: End) -> i64 {
    match end {
        End::Join => 7 * n as i64,
        End::Detach => n as i64,
    }
}

fn run_on_engine(cranelift: bool, n: u64, end: End) {
    let m = module(n, end);
    let child = temen_ir::child_image_at(&m, 1).expect("child image");
    let (root_eng, child_eng) = if cranelift {
        (
            compile_cranelift(&m).expect("compile root"),
            compile_cranelift(&child).expect("compile child"),
        )
    } else {
        (
            compile_bytecode(&m).expect("compile root"),
            compile_bytecode(&child).expect("compile child"),
        )
    };
    let args = [
        handles::pack(0, 1) as i32 as i64,
        handles::pack(1, 1) as i32 as i64,
        handles::pack(2, 1) as i32 as i64,
    ];
    let cfg = RunConfig {
        mode: if cranelift {
            RunMode::Parallel
        } else {
            RunMode::Cooperative
        },
        initial_grants: vec![
            InitialGrant {
                name: "instantiator".into(),
                kind: GrantKind::Instantiator,
            },
            InitialGrant {
                name: "budget".into(),
                kind: GrantKind::BudgetLimits(Limits {
                    mem: u64::MAX,
                    fuel: u64::MAX,
                    tasks: u64::MAX,
                    lanes: u32::MAX,
                }),
            },
            InitialGrant {
                name: "child".into(),
                kind: GrantKind::Module(child_eng),
            },
        ],
        ..RunConfig::default()
    };
    let out = run(root_eng, 0, &args, cfg);
    assert_eq!(
        exit_values(&out.exit),
        Some([want(n, end)].as_slice()),
        "cranelift={cranelift}, {end:?}, {n} children: {:?}",
        out.exit
    );
}

fn left_per_child(engine: &str, run: impl Fn(u64)) -> usize {
    let _one = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    run(FEW);
    let few = held_at_most(|| run(FEW));
    let many = held_at_most(|| run(MANY));
    let per = many.saturating_sub(few) / (MANY - FEW) as usize;
    eprintln!("{engine}: {few} B for {FEW} children, {many} B for {MANY}: {per} B a child");
    per
}

fn check(end: End) {
    let mut over = Vec::new();
    for (label, cranelift) in [("Bytecode", false), ("JIT", true)] {
        let per = left_per_child(&format!("{label} {end:?}"), |n| {
            run_on_engine(cranelift, n, end)
        });
        if per > PER_CHILD {
            over.push(format!("{label}: {per} B, past {PER_CHILD}"));
        }
    }
    assert!(
        over.is_empty(),
        "a {end:?}ed child left too much behind: {over:?}"
    );
}

#[test]
fn a_joined_childs_powerbox_goes_on_every_engine() {
    check(End::Join);
}

#[test]
fn a_detached_childs_powerbox_goes_on_every_engine() {
    check(End::Detach);
}
