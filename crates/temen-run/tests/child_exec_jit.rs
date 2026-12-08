//! D66 — **the child-domain executor on the native JIT** (DESIGN.md §23; #1600 slice 2). Detached
//! children (spawned from records, op 17) are migrating tasks over a lane-bounded worker pool, not
//! one OS thread each:
//!
//! * **the dispatch-time bound** — with the parent's lane cap at 1, two spinning children never
//!   overlap (a shared pre-mapped region carries the running counter they both bump);
//! * **a park frees the lane** — under that same cap of 1, a child parked in `atomic.wait` lets its
//!   sibling run and notify it, so the pair completes (a pinned worker would deadlock);
//! * **a timed wait fires on an idle worker** — no resumer polls a task, the executor's deadline does;
//! * **teardown unwinds a task parked forever** — a parent that never joins still returns.
//!
//! The interpreter (whose lanes landed in slice 4) is the oracle where its scheduling is
//! deterministic for the program; the executor's own guarantees are pinned directly.

#[path = "../../temen-runtime/tests/support/rec.rs"]
mod rec;

use std::sync::Arc;
use temen_ir::{handles, SpawnRec};
use temen_kernel::Limits;
use temen_runtime::{
    compile_bytecode, compile_cranelift, exit_values, run, CodeCache, GrantKind, InitialGrant,
    RunConfig, RunMode,
};

fn module(text: &str) -> temen_ir::Module {
    let m = temen_text::parse_module(text).expect("parse");
    temen_verify::verify_module(&m).expect("verify");
    m
}

/// `v0` Instantiator, `v1` AddressSpace, `v2` child module A, `v3` child module B, `v4` Budget.
/// Mints a 64 KiB region, maps it at 65536 of its own window, spawns A then B detached, each from a
/// record of its own (A's at 17408, B's at 17536), with the region pre-mapped at 65536 of each
/// child's window (2^17), running `between` after A's spawn and before B's, then runs `tail`.
fn parent(between: &str, tail: &str) -> String {
    let child = SpawnRec {
        size_log2: 17,
        child_off: 65536,
        ..SpawnRec::default()
    };
    format!(
        r#"memory 17
func (i32, i32, i32, i32, i32) -> (i64) {{
block 0 (v0: i32, v1: i32, v2: i32, v3: i32, v4: i32) {{
  vlen = i64.const 65536
  vrh64 = call.cap 5 5 (i64) -> (i64) v1 (vlen)
  vrh = i32.wrap_i64 vrh64
  vwo = i64.const 65536
  vro = i64.const 0
  vprot = i32.const 3
  vm0 = call.cap 4 0 (i64, i64, i64, i32) -> (i64) vrh (vwo, vro, vlen, vprot)
  vamod = i64.const {a_module}
  i32.store vamod v2
  vabud = i64.const {a_budget}
  i32.store vabud v4
  vareg = i64.const {a_region}
  i32.store vareg vrh
  vbmod = i64.const {b_module}
  i32.store vbmod v3
  vbbud = i64.const {b_budget}
  i32.store vbbud v4
  vbreg = i64.const {b_region}
  i32.store vbreg vrh
  varec = i64.const 17408
  vca = call.cap 6 17 (i64) -> (i32) v0 (varec)
  {between}
  vbrec = i64.const 17536
  vcb = call.cap 6 17 (i64) -> (i32) v0 (vbrec)
  {tail}
  }}
}}
{rec_a}{rec_b}"#,
        a_module = 17408 + SpawnRec::MODULE_AT,
        a_budget = 17408 + SpawnRec::BUDGET_AT,
        a_region = 17408 + SpawnRec::REGION_AT,
        b_module = 17536 + SpawnRec::MODULE_AT,
        b_budget = 17536 + SpawnRec::BUDGET_AT,
        b_region = 17536 + SpawnRec::REGION_AT,
        rec_a = rec::segment(17408, &child),
        rec_b = rec::segment(17536, &child),
    )
}

/// Join both, then return the region's **violation** word (region byte 8).
const TAIL_VIOLATIONS: &str = "vja_st, vja = call.cap 6 1 (i32) -> (i64, i64) v0 (vca)
  vjb_st, vjb = call.cap 6 1 (i32) -> (i64, i64) v0 (vcb)
  vviol = i64.const 65544
  vv = i64.load vviol
  return vv";

/// Join both; return `1000·A + B`.
const TAIL_SUM: &str = "vja_st, vja = call.cap 6 1 (i32) -> (i64, i64) v0 (vca)
  vjb_st, vjb = call.cap 6 1 (i32) -> (i64, i64) v0 (vcb)
  vk = i64.const 1000
  vm = i64.mul vja vk
  vr = i64.add vm vjb
  return vr";

/// Join neither: return at once, leaving the children to run teardown.
const TAIL_LEAVE: &str = "vr = i64.const 7
  return vr";

/// A spinner over the shared region: bump RUN (region byte 0), note a violation at VIOL (byte 8) if
/// another spinner was already running, spin, drop RUN.
const SPINNER: &str = r#"memory 17
func (i64) -> (i64) {
block 0 (v0: i64) {
  vrun = i64.const 65536
  vone = i64.const 1
  vold = i64.atomic.rmw.add vrun vone
  vge = i64.ge_s vold vone
  br_if vge 1() 2()
}
block 1 () {
  vviol = i64.const 65544
  vone1 = i64.const 1
  vx = i64.atomic.rmw.add vviol vone1
  br 2()
}
block 2 () {
  vz = i64.const 0
  br 3(vz)
}
block 3 (vi: i64) {
  vlim = i64.const 2000000
  vlt = i64.lt_u vi vlim
  vone3 = i64.const 1
  vi1 = i64.add vi vone3
  br_if vlt 3(vi1) 4()
}
block 4 () {
  vrun2 = i64.const 65536
  vneg = i64.const -1
  vd = i64.atomic.rmw.add vrun2 vneg
  vz4 = i64.const 0
  return vz4
  }
}
"#;

/// Park on region word X (byte 16) while it is 0, with `timeout` ns (`-1` = forever); return
/// `100·status + X`.
fn waiter(timeout: i64) -> String {
    format!(
        r#"memory 17
func (i64) -> (i64) {{
block 0 (v0: i64) {{
  vx = i64.const 65552
  ve = i32.const 0
  vt = i64.const {timeout}
  vs = i32.atomic.wait vx ve vt
  vv = i32.load vx
  vs64 = i64.extend_i32_u vs
  vk = i64.const 100
  vm = i64.mul vs64 vk
  vv64 = i64.extend_i32_u vv
  vr = i64.add vm vv64
  return vr
  }}
}}
"#
    )
}

/// Store 1 to X and notify one waiter; return how many were woken.
const NOTIFIER: &str = r#"memory 17
func (i64) -> (i64) {
block 0 (v0: i64) {
  vx = i64.const 65552
  vone = i32.const 1
  i32.atomic.store vx vone
  vn = atomic.notify vx vone
  vr = i64.extend_i32_u vn
  return vr
  }
}
"#;

const TRIVIAL: &str = r#"memory 17
func (i64) -> (i64) {
block 0 (v0: i64) {
  vz = i64.const 0
  return vz
  }
}
"#;

fn make_grants(
    a_eng: temen_runtime::Engine,
    b_eng: temen_runtime::Engine,
) -> (Vec<InitialGrant>, [i64; 5]) {
    let grants = vec![
        InitialGrant {
            name: "instantiator".into(),
            kind: GrantKind::Instantiator,
        },
        InitialGrant {
            name: "addrspace".into(),
            kind: GrantKind::AddressSpace {
                base: 0,
                size: 1u64 << 17,
            },
        },
        InitialGrant {
            name: "a".into(),
            kind: GrantKind::Module(a_eng),
        },
        InitialGrant {
            name: "b".into(),
            kind: GrantKind::Module(b_eng),
        },
        InitialGrant {
            name: "budget".into(),
            kind: GrantKind::BudgetLimits(Limits {
                mem: 2u64 << 17,
                fuel: u64::MAX,
                tasks: u64::MAX,
                lanes: u32::MAX,
            }),
        },
    ];
    let args = std::array::from_fn(|i| handles::pack(i as u32, 1) as i32 as i64);
    (grants, args)
}

fn lane_limit(cap: i64) -> u32 {
    if cap < 0 {
        u32::MAX
    } else {
        (cap as u64).min(u32::MAX as u64) as u32
    }
}

fn run_jit(p: &temen_ir::Module, a: &temen_ir::Module, b: &temen_ir::Module, cap: i64) -> i64 {
    run_jit_on(p, a, b, cap, None)
}

fn run_jit_on(
    p: &temen_ir::Module,
    a: &temen_ir::Module,
    b: &temen_ir::Module,
    cap: i64,
    workers: Option<usize>,
) -> i64 {
    let p_eng = compile_cranelift(p).expect("compile p");
    let a_eng = compile_cranelift(a).expect("compile a");
    let b_eng = compile_cranelift(b).expect("compile b");
    let (grants, args) = make_grants(a_eng, b_eng);
    let cfg = RunConfig {
        mode: RunMode::Parallel,
        limits: Limits {
            lanes: lane_limit(cap),
            ..Limits::default()
        },
        workers,
        reserved_size_log2: Some(temen_ir::DEFAULT_RESERVED_LOG2),
        initial_grants: grants,
        ..RunConfig::default()
    };
    let out = run(p_eng, 0, &args, cfg);
    match exit_values(&out.exit) {
        Some(v) => v.first().copied().unwrap_or(-1),
        None => panic!("jit ended abnormally: {:?}", out.exit),
    }
}

fn run_interp(p: &temen_ir::Module, a: &temen_ir::Module, b: &temen_ir::Module, cap: i64) -> i64 {
    let p_eng = compile_bytecode(p).expect("compile p");
    let a_eng = compile_bytecode(a).expect("compile a");
    let b_eng = compile_bytecode(b).expect("compile b");
    let (grants, args) = make_grants(a_eng, b_eng);
    let cfg = RunConfig {
        mode: RunMode::Parallel,
        limits: Limits {
            lanes: lane_limit(cap),
            ..Limits::default()
        },
        reserved_size_log2: Some(temen_ir::DEFAULT_RESERVED_LOG2),
        initial_grants: grants,
        ..RunConfig::default()
    };
    let out = run(p_eng, 0, &args, cfg);
    match exit_values(&out.exit) {
        Some(v) => v.first().copied().unwrap_or(-1),
        None => panic!("bytecode ended abnormally: {:?}", out.exit),
    }
}

/// **The dispatch-time bound on the JIT.** Two spinning detached children under a parent lane cap
/// of 1 never share a worker instant: the lane is taken at each resume and every resume is gated
/// on the whole chain. (Without the cap this program reports violations on ≥2 cores — the mutation
/// the pin was checked against; deliberately not asserted, as in the interpreter's twin.)
///
/// The spin count is sized for the **interpreter** side, which dominates the runtime: the oracle
/// walks every iteration of both children, where the JIT compiles them. At 2M it costs a couple of
/// seconds and still opens an overlap window wide enough for the no-cap mutation to report
/// violations; at 20M it cost 27s of CI time for no extra signal.
#[test]
fn a_parent_lane_cap_of_one_serializes_two_detached_children_on_the_jit() {
    let p = module(&parent("", TAIL_VIOLATIONS));
    let s = module(SPINNER);
    assert_eq!(run_interp(&p, &s, &s, 1), 0, "the oracle");
    assert_eq!(
        run_jit(&p, &s, &s, 1),
        0,
        "no two children were ever on a worker at once"
    );
}

/// **A park frees the lane.** Cap 1, child A parks in an infinite `atomic.wait` on the shared word,
/// child B (spawned second, so dispatched second) stores + notifies it. A holds no worker while
/// parked, so B runs on the one lane, its notify wakes A (status 0, X = 1 ⇒ A returns 1; B woke 1)
/// and the parent joins both: `1001`. A worker pinned to the parked child would never run B.
#[test]
fn a_parked_child_hands_its_lane_to_the_sibling_that_wakes_it() {
    let p = module(&parent("", TAIL_SUM));
    let a = module(&waiter(-1));
    let b = module(NOTIFIER);
    // Neither the interpreter nor `temen-runtime` strictly orders two freshly spawned children
    // contending for 1 lane — B may store before A parks (`101000`, the racy shape
    // `futex_cross_domain.rs` documents) — so both valid non-deadlocking outcomes are accepted.
    let interp = run_interp(&p, &a, &b, 1);
    assert!(
        interp == 1001 || interp == 101_000,
        "the oracle completes either way: {interp}"
    );
    let jit = run_jit(&p, &a, &b, 1);
    assert!(
        jit == 1001 || jit == 101_000,
        "the jit completes either way: {jit}"
    );
}

/// **A timed wait fires on an idle worker.** No resumer polls a task; the executor re-dispatches
/// it once its deadline is due. A 1 ms wait nobody notifies returns `TIMED_OUT` (2) with X still
/// 0: `200`, and the trivial sibling `0` ⇒ `200000`.
#[test]
fn a_tasks_timed_wait_times_out_without_a_poller() {
    let p = module(&parent("", TAIL_SUM));
    let a = module(&waiter(1_000_000));
    let b = module(TRIVIAL);
    assert_eq!(run_interp(&p, &a, &b, 1), 200_000, "the oracle");
    assert_eq!(run_jit(&p, &a, &b, 1), 200_000);
}

/// `n` timed waits of `ns` each on a word nobody stores; returns how many timed out.
fn sleeper(n: i64, ns: i64) -> String {
    format!(
        r#"memory 17
func (i64) -> (i64) {{
block 0 (v0: i64) {{
  vi = i64.const 0
  vc = i64.const 0
  br 1(vi, vc)
}}
block 1 (vi1: i64, vc1: i64) {{
  vn = i64.const {n}
  vlt = i64.lt_u vi1 vn
  br_if vlt 2(vi1, vc1) 3(vc1)
}}
block 2 (vi2: i64, vc2: i64) {{
  vx = i64.const 65552
  ve = i32.const 0
  vt = i64.const {ns}
  vs = i32.atomic.wait vx ve vt
  vtwo = i32.const 2
  vto = i32.eq vs vtwo
  vto64 = i64.extend_i32_u vto
  vc3 = i64.add vc2 vto64
  vone = i64.const 1
  vi3 = i64.add vi2 vone
  br 1(vi3, vc3)
}}
block 3 (vr: i64) {{
  return vr
  }}
}}
"#
    )
}

/// **#2012 — a task's short timed wait ends at its deadline, not on the next cadence sweep.** An
/// idle worker used to wake parked tasks only every `RECHECK` (20 ms), so each 1 ms wait inside a
/// child lasted ~20 ms. It now wakes for the earliest parked deadline. All 100 time out (`100`, the
/// trivial sibling `0` ⇒ `100000`).
///
/// The elapsed-time bound is the pin, taken relative to what 100 timed waits of 1 ms cost the host
/// itself (a condvar's, as the executor's idle worker uses), since that is the floor: about 0.1 s
/// on Linux and macOS, but ~1.5 s on Windows, whose default timer ticks every ~15.6 ms. Measured on
/// a 4-core Linux box: ~0.1 s with the fix, 2.02 s without (100 waits × the 20 ms cadence). The
/// bound, 1.5 × the host's own figure + 0.2 s, sits well under the broken figure wherever the host
/// can wait 1 ms, and on Windows asks only that a child's wait cost about what the host's does.
///
/// The host's figure is sampled for as long as the child runs, not before it (#2392): on a shared
/// runner a "1 ms" wait stretches with whatever else is running, so a figure taken first can be
/// stale by the time the child waits — 3.6 ms per wait sampled, then 8.4 ms in the child, on macOS.
#[test]
fn a_tasks_short_timed_waits_end_at_their_deadlines() {
    let p = module(&parent("", TAIL_SUM));
    let a = module(&sleeper(100, 1_000_000));
    let b = module(TRIVIAL);
    assert_eq!(run_interp(&p, &a, &b, -1), 100_000, "the oracle");
    let run = std::thread::spawn(move || {
        let t = std::time::Instant::now();
        assert_eq!(run_jit(&p, &a, &b, -1), 100_000);
        t.elapsed()
    });
    // At least 100 waits, and on until the run ends; scaled to 100.
    let host = {
        let (m, cv) = (std::sync::Mutex::new(()), std::sync::Condvar::new());
        let t = std::time::Instant::now();
        let mut g = m.lock().unwrap();
        let mut waits = 0;
        while waits < 100 || !run.is_finished() {
            g = cv
                .wait_timeout(g, std::time::Duration::from_millis(1))
                .unwrap()
                .0;
            waits += 1;
        }
        t.elapsed() * 100 / waits
    };
    let took = run.join().expect("the JIT run");
    let bound = host.mul_f64(1.5) + std::time::Duration::from_millis(200);
    assert!(
        took < bound,
        "100 timed waits of 1 ms took {took:?} in a child task, {host:?} on the host"
    );
}

/// Where #1991's pair meets in the shared region: each child stores its `READY` word before it
/// parks on `GO`, which the root sets once both have; the sleeper stores `DONE` when its waits are
/// over.
const READY_A: u64 = 65560;
const READY_B: u64 = 65564;
const GO: u64 = 65568;
const DONE: u64 = 65572;

/// A child's first lines: store 1 to `ready` and notify it, then park on [`GO`] until the root sets
/// it.
fn ready_then_go(ready: u64) -> String {
    format!(
        "vrdy = i64.const {ready}
  vone = i32.const 1
  i32.atomic.store vrdy vone
  vnr = atomic.notify vrdy vone
  vgo = i64.const {GO}
  vz = i32.const 0
  vinf = i64.const -1
  vwg = i32.atomic.wait vgo vz vinf"
    )
}

/// #1991's A: [`ready_then_go`], then `waits` timed waits of 1 ms on X, which nobody stores, then
/// [`DONE`]. Returns 1.
fn sleep_then_done(waits: i64) -> String {
    format!(
        r#"memory 17
func (i64) -> (i64) {{
block 0 (v0: i64) {{
  {ready}
  vi = i64.const 0
  br 1(vi)
}}
block 1 (vi1: i64) {{
  vn = i64.const {waits}
  vlt = i64.lt_u vi1 vn
  br_if vlt 2(vi1) 3()
}}
block 2 (vi2: i64) {{
  vx = i64.const 65552
  ve = i32.const 0
  vt = i64.const 1000000
  vs = i32.atomic.wait vx ve vt
  vone2 = i64.const 1
  vi3 = i64.add vi2 vone2
  br 1(vi3)
}}
block 3 () {{
  vdone = i64.const {DONE}
  vone3 = i32.const 1
  i32.atomic.store vdone vone3
  vr = i64.const 1
  return vr
  }}
}}
"#,
        ready = ready_then_go(READY_A),
    )
}

/// #1991's B: [`ready_then_go`], then spin, never parking, until [`DONE`] is set, for at most
/// `limit` turns. Returns 1 if it saw `DONE`, 0 if it gave up.
fn spin_until_done(limit: i64) -> String {
    format!(
        r#"memory 17
func (i64) -> (i64) {{
block 0 (v0: i64) {{
  {ready}
  vi = i64.const 0
  br 1(vi)
}}
block 1 (vi1: i64) {{
  vdone = i64.const {DONE}
  vd = i32.atomic.load vdone
  vz1 = i32.const 0
  vseen = i32.ne vd vz1
  br_if vseen 3() 2(vi1)
}}
block 2 (vi2: i64) {{
  vlim = i64.const {limit}
  vone2 = i64.const 1
  vi3 = i64.add vi2 vone2
  vlt = i64.lt_u vi3 vlim
  br_if vlt 1(vi3) 4()
}}
block 3 () {{
  vr = i64.const 1
  return vr
}}
block 4 () {{
  vr0 = i64.const 0
  return vr0
  }}
}}
"#,
        ready = ready_then_go(READY_B),
    )
}

/// The root waits until the child has stored `ready` (registers prefixed `p`).
fn root_waits(ready: u64, p: &str) -> String {
    format!(
        "v{p}r = i64.const {ready}
  v{p}z = i32.const 0
  v{p}inf = i64.const -1
  v{p}w = i32.atomic.wait v{p}r v{p}z v{p}inf"
    )
}

/// After B's spawn: wait until B is ready too, set [`GO`] and wake both, then [`TAIL_SUM`].
fn tail_go() -> String {
    format!(
        "{wait_b}
  vgo = i64.const {GO}
  vgone = i32.const 1
  i32.atomic.store vgo vgone
  vgtwo = i32.const 2
  vgn = atomic.notify vgo vgtwo
  {TAIL_SUM}",
        wait_b = root_waits(READY_B, "b"),
    )
}

/// **#1991 — a task's deadline fires while its sibling spins, on one worker.** A sleeps through 20
/// timed waits of 1 ms, then sets `DONE`; B, its sibling, spins without ever parking until it sees
/// `DONE`, for at most 4·10⁹ turns (seconds on the JIT). Both wait for `GO` first, and the root spawns
/// B only once A is ready. The pool holds one worker. Without preemption B took it and A's deadlines
/// waited for B to give it back, after B's last turn with `DONE` still unset: `1000`. Preempted at
/// the end of each quantum, where the pool also fires the deadlines that have passed, B gives the
/// worker to A each time a wait of A's ends, and sees `DONE`: `1001`, the oracle's answer, whose
/// quantum round-robin gives every child its own progress.
#[test]
fn a_tasks_deadline_fires_while_its_sibling_spins() {
    let p = module(&parent(&root_waits(READY_A, "a"), &tail_go()));
    let a = module(&sleep_then_done(20));
    let b = module(&spin_until_done(4_000_000_000));
    assert_eq!(run_interp(&p, &a, &b, -1), 1001, "the oracle");
    assert_eq!(run_jit_on(&p, &a, &b, -1, Some(1)), 1001);
}

/// #1991: stores 1 to `mine`, then spins, never parking, until `other` is set, for at most `limit`
/// turns. Returns 1 if it saw `other`, 0 if it gave up.
fn spin_on(mine: u64, other: u64, limit: i64) -> String {
    format!(
        r#"memory 17
func (i64) -> (i64) {{
block 0 (v0: i64) {{
  vmine = i64.const {mine}
  vone = i32.const 1
  i32.atomic.store vmine vone
  vi = i64.const 0
  br 1(vi)
}}
block 1 (vi1: i64) {{
  voth = i64.const {other}
  vd = i32.atomic.load voth
  vz1 = i32.const 0
  vseen = i32.ne vd vz1
  br_if vseen 3() 2(vi1)
}}
block 2 (vi2: i64) {{
  vlim = i64.const {limit}
  vone2 = i64.const 1
  vi3 = i64.add vi2 vone2
  vlt = i64.lt_u vi3 vlim
  br_if vlt 1(vi3) 4()
}}
block 3 () {{
  vr = i64.const 1
  return vr
}}
block 4 () {{
  vr0 = i64.const 0
  return vr0
  }}
}}
"#
    )
}

/// **#1991 — two tasks that spin on each other both finish on one worker** (the interpreter's #2202,
/// as tasks). Each sets its own word, then spins, never parking, until it sees the other's, for at
/// most 4·10⁹ turns. Without preemption the first held the pool's one worker for all of its turns and
/// gave up before the second ever ran: `1` or `1000`. Preempted at its quantum's end, each sees the
/// other's word: `1001`, as on the interpreter.
#[test]
fn two_tasks_that_spin_on_each_other_finish_on_one_worker() {
    let p = module(&parent("", TAIL_SUM));
    let a = module(&spin_on(READY_A, READY_B, 4_000_000_000));
    let b = module(&spin_on(READY_B, READY_A, 4_000_000_000));
    assert_eq!(run_interp(&p, &a, &b, -1), 1001, "the oracle");
    assert_eq!(run_jit_on(&p, &a, &b, -1, Some(1)), 1001);
}

/// **Teardown unwinds a task parked forever.** The parent spawns a child that waits on a word no
/// one stores, and returns without joining. Run teardown poisons the parked task (the domain is
/// over — `DOMAIN_DONE`, D37 death-is-revocation), it unwinds through its trailing guard, and the
/// run completes with the parent's `7` instead of hanging on the child.
#[test]
fn run_teardown_unwinds_a_detached_child_parked_forever() {
    let p = module(&parent("", TAIL_LEAVE));
    let a = module(&waiter(-1));
    let b = module(TRIVIAL);
    assert_eq!(run_jit(&p, &a, &b, -1), 7);
    assert_eq!(run_jit(&p, &a, &b, 1), 7, "under a cap too");
}

/// A futex ping-pong side: wait until the turn word (region byte 0) reads `mine`, hand the turn to
/// `other` and notify, `rounds` times. Returns `rounds`.
fn pingpong(mine: i32, other: i32, rounds: i64) -> String {
    format!(
        r#"memory 17
func (i64) -> (i64) {{
block 0 (v0: i64) {{
  vz = i64.const 0
  br 1(vz)
}}
block 1 (vi: i64) {{
  vn = i64.const {rounds}
  vlt = i64.lt_u vi vn
  br_if vlt 2(vi) 5(vi)
}}
block 2 (vi2: i64) {{
  vt = i64.const 65536
  vcur = i32.atomic.load vt
  vmine = i32.const {mine}
  veq = i32.eq vcur vmine
  br_if veq 4(vi2) 3(vi2)
}}
block 3 (vi3: i64) {{
  vt3 = i64.const 65536
  vother3 = i32.const {other}
  vinf = i64.const -1
  vs = i32.atomic.wait vt3 vother3 vinf
  br 2(vi3)
}}
block 4 (vi4: i64) {{
  vt4 = i64.const 65536
  vother4 = i32.const {other}
  i32.atomic.store vt4 vother4
  vone = i32.const 1
  vw = atomic.notify vt4 vone
  vstep = i64.const 1
  vi5 = i64.add vi4 vstep
  br 1(vi5)
}}
block 5 (vi6: i64) {{
  return vi6
  }}
}}
"#
    )
}

/// **Child-to-child pipelining.** Two detached children hand a turn word back and forth over a
/// shared pre-mapped region, 200 rounds each, under a parent lane cap of 1 — so the pair can only
/// make progress if each `notify` promptly re-offers the parked sibling *and* the parked one's lane
/// is free for it. Both complete their rounds: `1000·200 + 200`.
///
/// The elapsed-time bound is the pin on the wake route itself (`thread_notify` →
/// `Domain::wake_child_tasks`). Without it the pair still finishes — an idle worker's cadence
/// sweep is the correctness backstop — but every handoff then waits out a sweep. Measured on this
/// 4-core box: 0.16s with the route, 4.17s with it mutated out. The broken figure is wall-clock
/// (400 handoffs × the 20 ms cadence) and so is machine-independent; the healthy one is real work
/// and will be slower on a loaded 2-core runner. The threshold is placed between with room on both
/// sides — well over any plausible healthy run, comfortably under the 4 s floor of a broken one.
#[test]
fn two_child_tasks_ping_pong_through_the_futex_without_waiting_on_the_sweep() {
    let p = module(&parent("", TAIL_SUM));
    let a = module(&pingpong(0, 1, 200));
    let b = module(&pingpong(1, 0, 200));
    let start = std::time::Instant::now();
    assert_eq!(
        run_jit(&p, &a, &b, 1),
        200_200,
        "both sides completed 200 rounds"
    );
    let elapsed = start.elapsed();
    assert!(
        elapsed < std::time::Duration::from_millis(2000),
        "400 handoffs took {elapsed:?} — the notify wake route is not reaching parked tasks"
    );
}

/// A child task that sleeps on its **own** deadline and then wakes the root: a 50 ms timed wait on
/// a word nobody stores (so it times out), then store-and-notify the word the root is parked on.
const SLEEP_THEN_NOTIFY: &str = r#"memory 17
func (i64) -> (i64) {
block 0 (v0: i64) {
  vx = i64.const 65552
  ve = i32.const 0
  vt = i64.const 50000000
  vs = i32.atomic.wait vx ve vt
  vx2 = i64.const 65556
  vone = i32.const 1
  i32.atomic.store vx2 vone
  vn = atomic.notify vx2 vone
  vr = i64.extend_i32_u vn
  return vr
  }
}
"#;

/// The root parks **indefinitely** on the word the child will notify, then joins both children and
/// returns its own wait status.
const TAIL_ROOT_WAITS_FOR_A_SLEEPING_CHILD: &str = "vx2 = i64.const 65556
  ve2 = i32.const 0
  vinf = i64.const -1
  vs2 = i32.atomic.wait vx2 ve2 vinf
  vja_st, vja = call.cap 6 1 (i32) -> (i64, i64) v0 (vca)
  vjb_st, vjb = call.cap 6 1 (i32) -> (i64, i64) v0 (vcb)
  vs64 = i64.extend_i32_u vs2
  return vs64";

/// **#1631 — a task asleep on its own deadline is a notifier, not a deadlock.**
///
/// The root waits indefinitely for a notify that a child task will send once its *timed* wait
/// expires. That task comes back by itself, so it is a potential notifier — but the executor
/// counted every park in `Domain::parked`, whose one reader is `live > parked`. At the moment the
/// root parked, `live(2) == parked(2)` and the root killed a correct program with `ThreadFault`.
///
/// This is #1625's case 1 one layer down: there it was a *timed* 1:1 `futex_wait` counted as
/// blocked, here a timed task park. #1625 noted the possibility and explicitly did not confirm it;
/// this is the confirmation, and unlike either of that issue's cases it is also an oracle
/// divergence — the interpreter answered `WAIT_WOKEN` throughout.
#[test]
fn a_task_asleep_on_its_own_deadline_is_not_a_deadlock() {
    let p = module(&parent("", TAIL_ROOT_WAITS_FOR_A_SLEEPING_CHILD));
    let a = module(SLEEP_THEN_NOTIFY);
    let b = module(TRIVIAL);
    // WAIT_WOKEN (0) on both engines: the root is woken by the task, not failed closed.
    assert_eq!(run_interp(&p, &a, &b, -1), 0, "the oracle");
    assert_eq!(run_jit(&p, &a, &b, -1), 0);
}

/// The root's side of [`pingpong`] as a [`parent`] tail: the same turn word, `rounds` times as
/// `mine = 1`, then join both children and return `1000·A + B`.
fn tail_root_pingpong(rounds: i64) -> String {
    format!(
        "vz0 = i64.const 0
  br 1(v0, vca, vcb, vz0)
}}
block 1 (h1: i32, a1: i32, b1: i32, vi: i64) {{
  vn = i64.const {rounds}
  vlt = i64.lt_u vi vn
  br_if vlt 2(h1, a1, b1, vi) 5(h1, a1, b1)
}}
block 2 (h2: i32, a2: i32, b2: i32, vi2: i64) {{
  vt = i64.const 65536
  vcur = i32.atomic.load vt
  vmine = i32.const 1
  veq = i32.eq vcur vmine
  br_if veq 4(h2, a2, b2, vi2) 3(h2, a2, b2, vi2)
}}
block 3 (h3: i32, a3: i32, b3: i32, vi3: i64) {{
  vt3 = i64.const 65536
  vother3 = i32.const 0
  vinf = i64.const -1
  vs = i32.atomic.wait vt3 vother3 vinf
  br 2(h3, a3, b3, vi3)
}}
block 4 (h4: i32, a4: i32, b4: i32, vi4: i64) {{
  vt4 = i64.const 65536
  vother4 = i32.const 0
  i32.atomic.store vt4 vother4
  vone = i32.const 1
  vw = atomic.notify vt4 vone
  vstep = i64.const 1
  vi5 = i64.add vi4 vstep
  br 1(h4, a4, b4, vi5)
}}
block 5 (h5: i32, a5: i32, b5: i32) {{
  vja_st, vja = call.cap 6 1 (i32) -> (i64, i64) h5 (a5)
  vjb_st, vjb = call.cap 6 1 (i32) -> (i64, i64) h5 (b5)
  vk = i64.const 1000
  vm = i64.mul vja vk
  vr = i64.add vm vjb
  return vr"
    )
}

/// **#1711 — a notify that reaches a task while its worker is still filing the park is not lost.**
///
/// The root and a child task ping-pong the turn word, every wait infinite. A task's wait yields to
/// its worker, which marks the entry parked (and counts it in `Domain::parked`) only after it gets
/// the executor lock back. The executor's wake used to visit only entries already marked parked, so
/// a root `notify` landing in that window claimed the task's cell and then skipped the task: the
/// worker parked it on a cell that already said woken, and the root's next infinite wait saw
/// `live(2) == parked(2)` and trapped `ThreadFault` on a program with no deadlock — typically
/// within the first few hundred of these round trips.
#[test]
fn a_notify_racing_a_tasks_park_is_not_lost() {
    const ROUNDS: i64 = 3000;
    let p = module(&parent("", &tail_root_pingpong(ROUNDS)));
    let a = module(&pingpong(0, 1, ROUNDS));
    let b = module(TRIVIAL);
    let want = 1000 * ROUNDS;
    assert_eq!(run_interp(&p, &a, &b, -1), want, "the oracle");
    for run in 0..5 {
        assert_eq!(run_jit(&p, &a, &b, -1), want, "run {run}");
    }
}

/// #1956, #3240 — `v0` Instantiator, `v1` AddressSpace, `v2` the [`grandchild_spins`] module,
/// `v3` its grandchild's image, `v4` Budget. Mints a 64 KiB region, maps it at 65536 of its own
/// window and grants the child that region (`"r"`) and the grandchild's image (`"grandchild"`) by
/// name, in the grant list of its spawn record at 17408. Waits for the child to spawn the
/// grandchild (region byte 16 `READY`), spins over the region concurrently with the grandchild
/// (while the child stays alive parked in `join(grandchild)`), then joins the child and returns
/// `1000·VIOL + the child's result`.
fn root_spins_beside_grandchild() -> String {
    let child = SpawnRec {
        size_log2: 17,
        grants_ptr: 18432,
        grants_n: 2,
        ..SpawnRec::default()
    };
    format!(
        r#"memory 17
data 18464 "r"
data 18480 "grandchild"
func (i32, i32, i32, i32, i32) -> (i64) {{
block 0 (v0: i32, v1: i32, v2: i32, v3: i32, v4: i32) {{
  vlen = i64.const 65536
  vrh64 = call.cap 5 5 (i64) -> (i64) v1 (vlen)
  vrh = i32.wrap_i64 vrh64
  vwo = i64.const 65536
  vro = i64.const 0
  vprot = i32.const 3
  vm0 = call.cap 4 0 (i64, i64, i64, i32) -> (i64) vrh (vwo, vro, vlen, vprot)
  vrec = i64.const 18432
  vname = i64.const 4294985760
  i64.store vrec vname
  vrec2 = i64.const 18440
  vh64 = i64.extend_i32_u vrh
  i64.store vrec2 vh64
  vrec3 = i64.const 18448
  vgname = i64.const 42949691440
  i64.store vrec3 vgname
  vrec4 = i64.const 18456
  vg64 = i64.extend_i32_u v3
  i64.store vrec4 vg64
  vma = i64.const {module_at}
  i32.store vma v2
  vba = i64.const {budget_at}
  i32.store vba v4
  vrp = i64.const 17408
  vc = call.cap 6 17 (i64) -> (i32) v0 (vrp)
  br 1(v0, vc)
}}
block 1 (vi1: i32, vc1: i32) {{
  vrdy = i64.const 65552
  vcur = i32.atomic.load vrdy
  vz1 = i32.const 0
  vwait = i32.eq vcur vz1
  br_if vwait 2(vi1, vc1) 3(vi1, vc1)
}}
block 2 (vi2: i32, vc2: i32) {{
  vrdy2 = i64.const 65552
  vz2 = i32.const 0
  vinf = i64.const -1
  vw = i32.atomic.wait vrdy2 vz2 vinf
  br 1(vi2, vc2)
}}
block 3 (vi3: i32, vc3: i32) {{
  vone = i64.const 1
  vrun = i64.const 65536
  vold = i64.atomic.rmw.add vrun vone
  vge = i64.ge_s vold vone
  br_if vge 4(vi3, vc3) 5(vi3, vc3)
}}
block 4 (vi4: i32, vc4: i32) {{
  vviol = i64.const 65544
  vone4 = i64.const 1
  vx = i64.atomic.rmw.add vviol vone4
  br 5(vi4, vc4)
}}
block 5 (vi5: i32, vc5: i32) {{
  vz5 = i64.const 0
  br 6(vi5, vc5, vz5)
}}
block 6 (vi6: i32, vc6: i32, vi: i64) {{
  vlim = i64.const 1000000
  vlt = i64.lt_u vi vlim
  vone6 = i64.const 1
  vi_next = i64.add vi vone6
  br_if vlt 6(vi6, vc6, vi_next) 7(vi6, vc6)
}}
block 7 (vi7: i32, vc7: i32) {{
  vrun7 = i64.const 65536
  vneg = i64.const -1
  vd = i64.atomic.rmw.add vrun7 vneg
  vj_st, vj = call.cap 6 1 (i32) -> (i64, i64) vi7 (vc7)
  vviol7 = i64.const 65544
  vv = i64.load vviol7
  vk = i64.const 1000
  vm = i64.mul vv vk
  vr = i64.add vm vj
  return vr
  }}
}}
{rec}"#,
        module_at = 17408 + SpawnRec::MODULE_AT,
        budget_at = 17408 + SpawnRec::BUDGET_AT,
        rec = rec::segment(17408, &child),
    )
}

/// #1956, #3240 — the child (func 0) and the grandchild (func 1, exported as `"grandchild"`) of
/// [`root_spins_beside_grandchild`]. The child maps `"r"` at 65536, spawns the grandchild's image
/// it was granted as `"grandchild"` from its own `"budget"` with `"r"` pre-mapped at 65536,
/// signals `READY` (region byte 16) so the root wakes and contends with the grandchild, parks in
/// `join(grandchild)` (keeping ownership alive while releasing its lane), and returns the
/// grandchild's handle plus 7. The grandchild spins over the region as [`SPINNER`] does.
fn grandchild_spins() -> String {
    let grandchild = SpawnRec {
        size_log2: 17,
        child_off: 65536,
        ..SpawnRec::default()
    };
    format!(
        r#"memory 17
data 20000 "budget"
data 20016 "r"
data 20032 "grandchild"
export 0 func "grandchild" 1
func (i64) -> (i64) {{
block 0 (v0: i64) {{
  vnp = i64.const 20000
  vnl = i64.const 6
  vb = self.resolve vnp vnl
  vrp = i64.const 20016
  vrl = i64.const 1
  vr = self.resolve vrp vrl
  vgp = i64.const 20032
  vgl = i64.const 10
  vgc = self.resolve vgp vgl
  vwo = i64.const 65536
  vro = i64.const 0
  vlen = i64.const 65536
  vprot = i32.const 3
  vm = call.cap 4 0 (i64, i64, i64, i32) -> (i64) vr (vwo, vro, vlen, vprot)
  vma = i64.const {module_at}
  i32.store vma vgc
  vba = i64.const {budget_at}
  i32.store vba vb
  vra = i64.const {region_at}
  i32.store vra vr
  vrec = i64.const 17408
  vinst = i32.wrap_i64 v0
  vg = call.cap 6 17 (i64) -> (i32) vinst (vrec)
  vrdy = i64.const 65552
  vone32 = i32.const 1
  i32.atomic.store vrdy vone32
  vn = atomic.notify vrdy vone32
  vjg_st, vjg = call.cap 6 1 (i32) -> (i64, i64) vinst (vg)
  vg64 = i64.extend_i32_s vg
  v7 = i64.const 7
  vres = i64.add vg64 v7
  return vres
  }}
}}
func (i64) -> (i64) {{
block 0 (v0: i64) {{
  vrun = i64.const 65536
  vone = i64.const 1
  vold = i64.atomic.rmw.add vrun vone
  vge = i64.ge_s vold vone
  br_if vge 1() 2()
}}
block 1 () {{
  vviol = i64.const 65544
  vone1 = i64.const 1
  vx = i64.atomic.rmw.add vviol vone1
  br 2()
}}
block 2 () {{
  vz = i64.const 0
  br 3(vz)
}}
block 3 (vi: i64) {{
  vlim = i64.const 1000000
  vlt = i64.lt_u vi vlim
  vone3 = i64.const 1
  vi1 = i64.add vi vone3
  br_if vlt 3(vi1) 4()
}}
block 4 () {{
  vrun2 = i64.const 65536
  vneg = i64.const -1
  vd = i64.atomic.rmw.add vrun2 vneg
  vz4 = i64.const 0
  return vz4
  }}
}}
{rec}"#,
        module_at = 17408 + SpawnRec::MODULE_AT,
        budget_at = 17408 + SpawnRec::BUDGET_AT,
        region_at = 17408 + SpawnRec::REGION_AT,
        rec = rec::segment(17408, &grandchild),
    )
}

/// #1956, #3240 — **a grandchild is gated on every lane up to the root's**, on the JIT as on the
/// interpreter. Under a root lane cap of 1, while the child stays alive parked in
/// `join(grandchild)`, the root and grandchild never spin at once: the grandchild's chain holds
/// the root's lane, so they serialize cleanly with zero overlap.
#[test]
fn a_grandchild_is_gated_on_the_roots_lane_on_the_jit() {
    let p = module(&root_spins_beside_grandchild());
    let c = module(&grandchild_spins());
    let g = temen_ir::child_image_at(&c, 1).expect("the grandchild's image");
    // The child returns its grandchild's handle (its table's first, #2043) + 7.
    let want = i64::from(temen_ir::handles::pack(0, 1)) + 7;
    assert_eq!(run_interp(&p, &c, &g, 1), want, "the oracle");
    for run in 0..3 {
        assert_eq!(run_jit(&p, &c, &g, 1), want, "run {run}: no overlap");
    }
}

// ---- #3024 — one compile, many runs ----

/// One compile of `p`, its host and child modules `a`, `b` (lane cap `cap`), run `runs` times; each
/// run's answer, in order, checking after each that the nursery holds nothing of it. On a thread of
/// its own, with every run bounded: a run that hangs fails
/// the test after 30 s, saying which run, rather than stalling the suite.
fn reused_jit(
    p: &temen_ir::Module,
    a: &temen_ir::Module,
    b: &temen_ir::Module,
    cap: i64,
    runs: usize,
) -> Vec<i64> {
    let (p, a, b) = (p.clone(), a.clone(), b.clone());
    let (tx, rx) = std::sync::mpsc::channel();
    let (done_tx, done_rx) = std::sync::mpsc::channel();
    let t = std::thread::spawn(move || {
        let p_eng = compile_cranelift(&p).expect("compile p");
        let a_eng = compile_cranelift(&a).expect("compile a");
        let b_eng = compile_cranelift(&b).expect("compile b");
        let cache = Arc::new(CodeCache::new());
        for r_idx in 1..=runs {
            let (grants, args) = make_grants(a_eng.clone(), b_eng.clone());
            let cfg = RunConfig {
                mode: RunMode::Parallel,
                limits: Limits {
                    lanes: lane_limit(cap),
                    ..Limits::default()
                },
                code_cache: Some(Arc::clone(&cache)),
                reserved_size_log2: Some(temen_ir::DEFAULT_RESERVED_LOG2),
                initial_grants: grants,
                ..RunConfig::default()
            };
            let out = run(p_eng.clone(), 0, &args, cfg);
            let r = match exit_values(&out.exit) {
                Some(v) => v.first().copied().unwrap_or(-1),
                None => panic!(
                    "run {r_idx} of one compile ended abnormally: {:?}",
                    out.exit
                ),
            };
            if tx.send(r).is_err() {
                return;
            }
        }
        let _ = done_tx.send(());
    });
    let mut t = Some(t);
    let answers = (1..=runs)
        .map(|run| {
            match rx.recv_timeout(std::time::Duration::from_secs(30)) {
                Ok(r) => r,
                // A panic drops the sender: report it as itself.
                Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => std::panic::resume_unwind(
                    t.take()
                        .expect("the runs' thread")
                        .join()
                        .expect_err("the runs panicked"),
                ),
                Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {
                    panic!("run {run} of one compile did not end within 30 s")
                }
            }
        })
        .collect();
    // The worker's teardown (the compile's and the host's drop) after its last send fails the test
    // too, bounded as each run is.
    let t = t.expect("the runs' thread");
    match done_rx.recv_timeout(std::time::Duration::from_secs(30)) {
        Ok(()) => t.join().expect("the runs' thread"),
        Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => {
            std::panic::resume_unwind(t.join().expect_err("the teardown panicked"))
        }
        Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {
            panic!("the compile's teardown did not end within 30 s")
        }
    }
    answers
}

/// #3024 — a later run of one compile spawns and joins detached children as its first did: the
/// executor its teardown shut down serves the next run.
#[test]
fn a_reused_compile_spawns_and_joins_children_on_every_run() {
    let p = module(&parent("", TAIL_SUM));
    let a = module(TRIVIAL);
    let b = module(TRIVIAL);
    assert_eq!(reused_jit(&p, &a, &b, -1, 3), vec![0, 0, 0]);
}

/// #3024 — a child that spawns a grandchild: the child's nursery is held in the run's `kids` from its
/// birth, and the run's teardown lets it go. Three runs of one compile answer the same, and after
/// each the run's nursery holds nothing (the harness checks). Fails without the clear: run 1's child
/// nursery is still held after it.
#[test]
fn a_reused_compile_lets_go_of_each_run_s_child_nurseries() {
    let p = module(&root_spins_beside_grandchild());
    let c = module(&grandchild_spins());
    let g = temen_ir::child_image_at(&c, 1).expect("the grandchild's image");
    let want = i64::from(temen_ir::handles::pack(0, 1)) + 7;
    assert_eq!(reused_jit(&p, &c, &g, 1, 3), vec![want; 3]);
}

/// Detach both, while they spin, and return 7.
const TAIL_DETACH: &str = "vda = call.cap 6 10 (i32) -> (i32) v0 (vca)
  vdb = call.cap 6 10 (i32) -> (i32) v0 (vcb)
  vr = i64.const 7
  return vr";

/// #3024 — children a run detaches while they still run: each detach leaves the child in the
/// nursery's `unclaimed` until its subtree has ended, which for a spinner is the run's teardown. The
/// teardown lets them go, so after every run the nursery holds nothing (the harness checks). Fails
/// without the clear: run 1 leaves its two spinners in `unclaimed`.
#[test]
fn a_reused_compile_keeps_nothing_of_a_run_s_detached_children() {
    let p = module(&parent("", TAIL_DETACH));
    let a = module(SPINNER);
    let b = module(SPINNER);
    assert_eq!(reused_jit(&p, &a, &b, -1, 3), vec![7, 7, 7]);
}

/// #3024 — a child that parks on a later run parks: it is not poisoned by the last run's teardown.
/// Under a lane cap of 1, either A parks and B wakes it (`1001`) or B stores first (`101_000`).
#[test]
fn a_reused_compile_s_child_parks_on_every_run() {
    let p = module(&parent("", TAIL_SUM));
    let a = module(&waiter(-1));
    let b = module(NOTIFIER);
    let res = reused_jit(&p, &a, &b, 1, 3);
    assert_eq!(res.len(), 3);
    assert!(
        res.iter().all(|&v| v == 1001 || v == 101_000),
        "each run completes without deadlock: {res:?}"
    );
}

/// #3024 — sequential: spawn A, join it, then spawn B and join it; `1000·A + B`. On a later run the
/// pool's worker, which left when the task table emptied after A, must be replaced for B.
#[test]
fn a_reused_compile_spawns_a_child_after_joining_one_on_every_run() {
    let between = "vja_st, vja = call.cap 6 1 (i32) -> (i64, i64) v0 (vca)";
    let tail = "vjb_st, vjb = call.cap 6 1 (i32) -> (i64, i64) v0 (vcb)
  vk = i64.const 1000
  vm = i64.mul vja vk
  vr = i64.add vm vjb
  return vr";
    let p = module(&parent(between, tail));
    let a = module(TRIVIAL);
    let b = module(TRIVIAL);
    assert_eq!(run_interp(&p, &a, &b, -1), 0, "the oracle");
    assert_eq!(reused_jit(&p, &a, &b, -1, 3), vec![0, 0, 0]);
}

// ---- #3059 — a reused host records at its current window ----

/// #3059 — two reused hosts in one process: each run's maps are recorded at its own window, so a
/// waiter and its notifier always agree on the key. Before, a host's later runs recorded at its first
/// window's base, which the other host's child could hold by then: the notify woke nobody and the
/// join's deadlock verdict fired, about 1 iteration in 7. The address reuse cannot be forced from
/// here, so the row loops the interleaving.
#[test]
fn two_reused_hosts_in_one_process_agree_on_their_futex_keys() {
    for i in 0..60 {
        let parks = std::thread::spawn(|| {
            let p = module(&parent("", TAIL_SUM));
            reused_jit(&p, &module(&waiter(-1)), &module(NOTIFIER), 1, 3)
        });
        let p = module(&parent("", TAIL_SUM));
        let other = reused_jit(&p, &module(TRIVIAL), &module(TRIVIAL), -1, 3);
        assert_eq!(other, vec![0, 0, 0], "iteration {i}: the trivial host");
        let got = parks.join().expect("the parking host's thread");
        assert_eq!(got.len(), 3, "iteration {i}: the parking host");
        assert!(
            got.iter().all(|&v| v == 1001 || v == 101_000),
            "iteration {i}: the parking host completed without deadlock: {got:?}"
        );
    }
}
