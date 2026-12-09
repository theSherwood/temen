//! **#2047, #2424 — a host call that waits on outside input parks its caller, on every engine
//! (`Bytecode` Cooperative, `Bytecode` Parallel, and `Cranelift` Parallel), whether the caller is
//! a root or a §14 child.**
//!
//! The caller parks in a host capability (`wait`) until something outside the guest has happened:
//! here, until a ticker in the guest has called a second capability (`tick`) [`TICKS`] times. The
//! ticker runs only if the wait parks its caller and leaves everything else in the run running.
//!
//! Covers:
//! - Root waiting while a child or thread ticks (unpaced, timer-paced, and under 1 D66 lane).
//! - Child waiting (directly or from a fiber) while its root ticks (unpaced, paced, 1 lane,
//!   two concurrent waiting children, and `#2757` already-answered-before-park-registration).
//! - Out-of-order answers within a domain (`#2477`).
//! - Slow host answer from a fiber resumed with `cont.resume.block` not falsely deadlocking.
//! - Prompt teardown when a waiting child is killed or a root exits over a waiting fiber (`#2493`),
//!   and prompt deadlock detection after a child with a waiting fiber ends (`#2480`).
//! - Killing a root while it waits on the host stops promptly (`DomainControl::end`).
//! - A host procedure answering another thread's parked call (`#2522`).
//! - A polling/timer-paced root seeing its thread's host answer (`#2538`).
//! - A child re-granted a [`DeclaredCapHub`] capability filing its call with its op (`#2579`).
//! - Concurrent unlocked `CapHandler` execution and window memory access (`#2645`).

use std::collections::{HashMap, HashSet};
use std::sync::{
    atomic::{AtomicU64, Ordering},
    Arc, Condvar, Mutex,
};
use std::time::{Duration, Instant};

use temen_ir::{cap_id, handles, Module, SpawnRec};
use temen_kernel::{
    CapOutcome, ContextExit, ContextId, DomainControl, DomainId, GuestMem, Limits, Trap, WaitIndex,
    WaitKey, WaitableId, WakeReason,
};
use temen_runtime::{
    compile_bytecode, compile_cranelift, run, CapHandler, CapRouter, DeclaredCapHub, Engine,
    GrantKind, InitialGrant, OpParks, RunConfig, RunMode,
};

#[path = "../../temen-runtime/tests/support/rec.rs"]
mod rec;

/// How many ticks a wait waits for.
const TICKS: u64 = 5;

/// How long a wait waits before it gives up and returns `-1`: long enough for a loaded CI runner
/// to schedule the ticker, and only spent when an engine stalls it.
const GIVE_UP: Duration = Duration::from_secs(10);

/// How long `wait`'s op 2 takes to answer: longer than the deadlock re-check window, so a resumer
/// that counted itself blocked on it would read the run as deadlocked.
const SLOW: Duration = Duration::from_millis(100);

/// Non-colliding waitable ID allocator in the embedder namespace (below `RUNTIME_WAITABLE_BASE`).
static NEXT_CAP_WAITABLE: AtomicU64 = AtomicU64::new(1u64 << 40);

fn alloc_waitable() -> WaitableId {
    WaitableId(NEXT_CAP_WAITABLE.fetch_add(1, Ordering::Relaxed))
}

#[derive(Clone, Copy, Debug)]
enum Backend {
    BytecodeCoop,
    BytecodePar,
    Cranelift,
}

const ALL_BACKENDS: [Backend; 3] = [
    Backend::BytecodeCoop,
    Backend::BytecodePar,
    Backend::Cranelift,
];

fn compile_for(backend: Backend, m: &Module) -> Engine {
    match backend {
        Backend::BytecodeCoop | Backend::BytecodePar => {
            compile_bytecode(m).expect("compile bytecode")
        }
        Backend::Cranelift => compile_cranelift(m).expect("compile cranelift"),
    }
}

fn mode_for(backend: Backend) -> RunMode {
    match backend {
        Backend::BytecodeCoop => RunMode::Cooperative,
        Backend::BytecodePar | Backend::Cranelift => RunMode::Parallel,
    }
}

fn grant_handle(cfg: &RunConfig, name: &str) -> i64 {
    let idx = cfg
        .initial_grants
        .iter()
        .position(|g| g.name == name)
        .unwrap_or_else(|| panic!("missing grant {name:?}"));
    i64::from(handles::pack(idx as u32, 1))
}

/// The ticks so far and the waits begun, and the bell both ring.
#[derive(Default)]
struct Ticks {
    n: Mutex<(u64, u64)>,
    rung: Condvar,
}

impl Ticks {
    fn tick(&self) -> i64 {
        let mut n = self.n.lock().unwrap();
        n.0 += 1;
        self.rung.notify_all();
        n.0 as i64
    }

    /// `want` ticks' count once they have all come, or `-1` after [`GIVE_UP`]. Counts a wait
    /// begun first.
    fn wait_for(&self, want: u64) -> i64 {
        let mut n = self.n.lock().unwrap();
        n.1 += 1;
        self.rung.notify_all();
        self.until(n, |n| n.0 >= want, |n| n.0)
    }

    /// The waits begun so far, at once.
    fn begun(&self) -> i64 {
        self.n.lock().unwrap().1 as i64
    }

    /// The waits begun once `want` have, or `-1` after [`GIVE_UP`].
    fn started(&self, want: u64) -> i64 {
        let n = self.n.lock().unwrap();
        self.until(n, |n| n.1 >= want, |n| n.1)
    }

    fn until(
        &self,
        n: std::sync::MutexGuard<'_, (u64, u64)>,
        done: impl Fn(&(u64, u64)) -> bool,
        count: impl Fn(&(u64, u64)) -> u64,
    ) -> i64 {
        let (n, waited) = self
            .rung
            .wait_timeout_while(n, GIVE_UP, |n| !done(n))
            .unwrap();
        if waited.timed_out() {
            -1
        } else {
            count(&n) as i64
        }
    }
}

/// Who ticks while a root waits.
#[derive(Clone, Copy, Debug)]
enum Ticker {
    /// A detached child (func 1's child image), granted `tick` by name.
    Child,
    /// A thread of the root's domain (func 2), handed the root's `tick`.
    Thread,
}

/// A 1 ms timed wait on a word nobody notifies, when `paced`.
fn pace(paced: bool) -> &'static str {
    if paced {
        "  vpa = i64.const 17800\n  vpe = i32.const 0\n  vpt = i64.const 1000000\n  vps = i32.atomic.wait vpa vpe vpt\n"
    } else {
        ""
    }
}

/// A ticker's loop, after an entry block that leaves `tick`'s handle in `vh`: `TICKS` calls, each
/// after a 1 ms timed wait when `paced`. Returns the last tick's count.
fn tick_loop(entry: &str, paced: bool) -> String {
    let pace = pace(paced);
    format!(
        "block 0 {entry}  vn = i64.const {TICKS}
  br 1(vh, vn)
}}
block 1 (vh1: i32, vleft: i64) {{
{pace}  vz = i64.const 0
  vt = call.cap 268435456 0 (i64) -> (i64) vh1 (vz)
  vone = i64.const 1
  vleft2 = i64.sub vleft vone
  vmore = i64.ne vleft2 vz
  br_if vmore 1(vh1, vleft2) 2(vt)
}}
block 2 (vlast: i64) {{
  return vlast
}}
}}"
    )
}

/// Stores naming module `vmod` and budget `vbud` in the spawn record at `at`, and that record's
/// address in `vrp{k}` (registers suffixed `k`, so a root can spawn more than once).
fn spawn_prelude(at: u64, vmod: &str, k: &str) -> String {
    format!(
        "  vma{k} = i64.const {module_at}
  i32.store vma{k} {vmod}
  vba{k} = i64.const {budget_at}
  i32.store vba{k} vbud
  vrp{k} = i64.const {at}
",
        module_at = at + SpawnRec::MODULE_AT,
        budget_at = at + SpawnRec::BUDGET_AT,
    )
}

/// A root `(inst, tick, wait, budget, child) -> i64` that starts `ticker`, waits in `wait` for
/// `TICKS` ticks, joins the ticker and returns what the wait returned.
fn src(ticker: Ticker, paced: bool) -> String {
    let (start, end) = match ticker {
        Ticker::Child => (
            format!(
                "{grant}{prelude}  vch = call.cap 6 0 (i64) -> (i32) vinst (vrp)
",
                grant = rec::grant("g", 17600, 17700, 4, "vtick"),
                prelude = spawn_prelude(17408, "vmod", ""),
            ),
            "  vst, vj = call.cap 6 1 (i32) -> (i64, i64) vinst (vch)\n",
        ),
        Ticker::Thread => (
            "  vsp = i64.const 0\n  vta = i64.extend_i32_u vtick\n  vth = thread.spawn 2 vsp vta\n"
                .to_string(),
            "  vj_st, vj = thread.join vth\n",
        ),
    };
    let child = SpawnRec {
        grants_ptr: 17600,
        grants_n: 1,
        ..SpawnRec::default()
    };
    format!(
        "memory 17
data 17700 \"tick\"
func (i32, i32, i32, i32, i32) -> (i64) {{
block 0 (vinst: i32, vtick: i32, vwait: i32, vbud: i32, vmod: i32) {{
{start}  vwant = i64.const {TICKS}
  vw = call.cap 268435456 0 (i64) -> (i64) vwait (vwant)
{end}  return vw
}}
}}
func (i64) -> (i64) {{
{child_loop}
func (i64, i64) -> (i64) {{
{thread_loop}
{rec}",
        child_loop = tick_loop(
            "(v0: i64) {\n  vp = i64.const 17700\n  vl = i64.const 4\n  vh = self.resolve vp vl\n",
            paced
        ),
        thread_loop = tick_loop("(vsp: i64, varg: i64) {\n  vh = i32.wrap_i64 varg\n", paced),
        rec = rec::segment(17408, &child),
    )
}

/// The two children a waiting-child root spawns (#2424): func 1 waits for `2 * TICKS` ticks; func
/// 2 waits for `TICKS` and then ticks `TICKS` times itself.
fn waiting_children(in_fiber: bool) -> String {
    let resolve = |name_at: u64, v: &str| {
        format!(
            "  {v}p = i64.const {name_at}\n  {v}l = i64.const 4\n  {v} = self.resolve {v}p {v}l\n"
        )
    };
    let (wait, tick) = (resolve(17710, "vh"), resolve(17700, "vt"));
    let (func2_wait, ticks_at) = if in_fiber {
        (
            format!(
                "{wait}  vf = ref.func 3
  vsp = i64.const 0
  vk = cont.new vf vsp
  vh64 = i64.extend_i32_u vh
  br 1(vk, vh64)
}}
block 1 (vk1: i64, varg: i64) {{
  vs, vv = cont.resume.block vk1 varg
  vthree = i32.const 3
  vparked = i32.eq vs vthree
  br_if vparked 1(vk1, varg) 2(vv)
}}
block 2 (vw: i64) {{
"
            ),
            3,
        )
    } else {
        (
            format!(
                "{wait}  vwant = i64.const {TICKS}
  vw = call.cap 268435456 0 (i64) -> (i64) vh (vwant)
"
            ),
            1,
        )
    };
    let done_at = ticks_at + 1;
    format!(
        "func (i64) -> (i64) {{
block 0 (v0: i64) {{
{wait}  vwant = i64.const {double}
  vw = call.cap 268435456 0 (i64) -> (i64) vh (vwant)
  return vw
}}
}}
func (i64) -> (i64) {{
block 0 (v0: i64) {{
{func2_wait}{tick}  vn = i64.const {TICKS}
  br {ticks_at}(vt, vw, vn)
}}
block {ticks_at} (vt1: i32, vw1: i64, vleft: i64) {{
  vz = i64.const 0
  vtk = call.cap 268435456 0 (i64) -> (i64) vt1 (vz)
  vdec = i64.const 1
  vleft2 = i64.sub vleft vdec
  vmore = i64.ne vleft2 vz
  br_if vmore {ticks_at}(vt1, vw1, vleft2) {done_at}(vw1)
}}
block {done_at} (vw2: i64) {{
  return vw2
}}
}}
func (i64, i64) -> (i64) {{
block 0 (vsp: i64, varg: i64) {{
  vh = i32.wrap_i64 varg
  vwant = i64.const {TICKS}
  vw = call.cap 268435456 0 (i64) -> (i64) vh (vwant)
  return vw
}}
}}
",
        double = 2 * TICKS,
    )
}

/// A root `(inst, tick, wait, budget, child 1, child 2) -> i64` whose children wait (#2424).
fn child_waits_src(children: u64, paced: bool, in_fiber: bool) -> String {
    let grants = format!(
        "{}{}",
        rec::grant("gw", 17600, 17710, 4, "vwait"),
        rec::grant("gt", 17616, 17700, 4, "vtick")
    );
    let spawn = |k: u64, at: u64, vmod: &str| {
        format!(
            "{prelude}  vch{k} = call.cap 6 0 (i64) -> (i32) vinst (vrp{k})
  vwk{k} = i64.const {k}
  vs{k} = call.cap 268435456 1 (i64) -> (i64) vwait (vwk{k})
",
            prelude = spawn_prelude(at, vmod, &k.to_string()),
        )
    };
    let pace = pace(paced);
    let entry = "block 0 (vinst: i32, vtick: i32, vwait: i32, vbud: i32, vm1: i32, vm2: i32) {";
    let root = if children == 1 {
        format!(
            "{entry}
{grants}{spawn}  vone = i64.const 1
  vlate = i64.sub vs1 vone
  vk = i64.const 1000
  vmiss = i64.mul vlate vk
  vn = i64.const {TICKS}
  br 1(vinst, vtick, vch1, vmiss, vn)
}}
block 1 (vi: i32, vh: i32, vc: i32, vm: i64, vleft: i64) {{
{pace}  vz = i64.const 0
  vt = call.cap 268435456 0 (i64) -> (i64) vh (vz)
  vdec = i64.const 1
  vleft2 = i64.sub vleft vdec
  vmore = i64.ne vleft2 vz
  br_if vmore 1(vi, vh, vc, vm, vleft2) 2(vi, vc, vm)
}}
block 2 (vi2: i32, vc2: i32, vm2: i64) {{
  vst, vj = call.cap 6 1 (i32) -> (i64, i64) vi2 (vc2)
  vr = i64.add vj vm2
  return vr
}}",
            spawn = spawn(1, 17504, "vm2"),
        )
    } else {
        format!(
            "{entry}
{grants}{first}{second}  vtwo = i64.const 2
  vlate = i64.sub vs2 vtwo
  vk = i64.const 1000
  vmiss = i64.mul vlate vk
  vn = i64.const {TICKS}
  br 1(vinst, vtick, vch1, vch2, vmiss, vn)
}}
block 1 (vi: i32, vh: i32, vca: i32, vcb: i32, vm: i64, vleft: i64) {{
{pace}  vz = i64.const 0
  vt = call.cap 268435456 0 (i64) -> (i64) vh (vz)
  vdec = i64.const 1
  vleft2 = i64.sub vleft vdec
  vmore = i64.ne vleft2 vz
  br_if vmore 1(vi, vh, vca, vcb, vm, vleft2) 2(vi, vca, vcb, vm)
}}
block 2 (vi2: i32, vca2: i32, vcb2: i32, vm2: i64) {{
  vstb, vjb = call.cap 6 1 (i32) -> (i64, i64) vi2 (vcb2)
  vsta, vja = call.cap 6 1 (i32) -> (i64, i64) vi2 (vca2)
  vr = i64.add vja vm2
  return vr
}}",
            first = spawn(1, 17408, "vm1"),
            second = spawn(2, 17504, "vm2"),
        )
    };
    let rec = |at| {
        rec::segment(
            at,
            &SpawnRec {
                grants_ptr: 17600,
                grants_n: 2,
                ..SpawnRec::default()
            },
        )
    };
    format!(
        "memory 17
data 17700 \"tick\"
data 17710 \"wait\"
func (i32, i32, i32, i32, i32, i32) -> (i64) {{
{root}
}}
{children}{first}{second}",
        children = waiting_children(in_fiber),
        first = rec(17408),
        second = rec(17504),
    )
}

fn module_of(src: &str) -> Module {
    let m = temen_text::parse_module(src).unwrap_or_else(|e| panic!("parse: {e}\n{src}"));
    temen_verify::verify_module(&m).expect("verify");
    m
}

type CallerKey = (DomainId, ContextId, i32, u32);

/// Synchronous `tick` capability (`inner_handle = 1`).
struct TickCap {
    ticks: Arc<Ticks>,
}

impl CapHandler for TickCap {
    fn call(
        &self,
        _domain: DomainId,
        _ctx: ContextId,
        _handle: i32,
        _type_id: u32,
        _op: u32,
        _args: &[i64],
        _mem: Option<&dyn GuestMem>,
    ) -> CapOutcome {
        CapOutcome::Ready(vec![self.ticks.tick()])
    }
}

/// How [`WaitCap`] delivers its answer.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Answer {
    /// Background host thread completes the wait and rings `WaitIndex::notify`.
    Async,
    /// Completes inline before returning `CapOutcome::Park`, so `still_waiting` is already `false`
    /// when the caller registers its park (`#2757`).
    Inline,
}

#[derive(Default)]
struct WaitCapState {
    in_flight: HashMap<CallerKey, WaitableId>,
    completed: HashMap<CallerKey, i64>,
    completed_waitables: HashSet<WaitableId>,
}

/// Async-parking `wait` capability (`inner_handle = 2`): op 0 `wait(n)` waits for `n` ticks,
/// op 1 `started(k)` waits for `k` waits to have begun, op 2 sleeps [`SLOW`] and answers `n`.
struct WaitCap {
    ticks: Arc<Ticks>,
    answer: Answer,
    waits: Arc<Mutex<Option<Arc<WaitIndex>>>>,
    state: Arc<Mutex<WaitCapState>>,
}

impl WaitCap {
    fn new(
        ticks: Arc<Ticks>,
        answer: Answer,
        waits: Arc<Mutex<Option<Arc<WaitIndex>>>>,
    ) -> Arc<Self> {
        Arc::new(Self {
            ticks,
            answer,
            waits,
            state: Arc::new(Mutex::new(WaitCapState::default())),
        })
    }
}

impl CapHandler for WaitCap {
    fn call(
        &self,
        domain: DomainId,
        ctx: ContextId,
        handle: i32,
        _type_id: u32,
        op: u32,
        args: &[i64],
        _mem: Option<&dyn GuestMem>,
    ) -> CapOutcome {
        let caller = (domain, ctx, handle, op);
        let wid = {
            let mut st = self.state.lock().unwrap();
            if let Some(val) = st.completed.remove(&caller) {
                st.in_flight.remove(&caller);
                return CapOutcome::Ready(vec![val]);
            }
            if let Some(&existing) = st.in_flight.get(&caller) {
                return CapOutcome::Park {
                    key: WaitKey::Object(existing),
                    deadline: None,
                    interruptible: true,
                };
            }
            let wid = alloc_waitable();
            st.in_flight.insert(caller, wid);
            wid
        };

        let ticks = Arc::clone(&self.ticks);
        let n = args.first().copied().unwrap_or(0) as u64;
        let work = move || match op {
            1 => ticks.started(n),
            2 => {
                std::thread::sleep(SLOW);
                n as i64
            }
            _ => ticks.wait_for(n),
        };

        match self.answer {
            Answer::Async => {
                let state = Arc::clone(&self.state);
                let waits = Arc::clone(&self.waits);
                std::thread::spawn(move || {
                    let val = work();
                    {
                        let mut st = state.lock().unwrap();
                        st.completed.insert(caller, val);
                        st.completed_waitables.insert(wid);
                    }
                    if let Some(w) = waits.lock().unwrap().as_ref() {
                        w.notify(WaitKey::Object(wid), u32::MAX, WakeReason::Ready);
                    }
                });
            }
            Answer::Inline => {
                let val = work();
                let mut st = self.state.lock().unwrap();
                st.completed.insert(caller, val);
                st.completed_waitables.insert(wid);
            }
        }

        CapOutcome::Park {
            key: WaitKey::Object(wid),
            deadline: None,
            interruptible: true,
        }
    }

    fn still_waiting(&self, key: WaitKey) -> bool {
        let WaitKey::Object(wid) = key else {
            return true;
        };
        !self
            .state
            .lock()
            .unwrap()
            .completed_waitables
            .contains(&wid)
    }

    fn has_in_flight_for_domain(&self, domain: DomainId) -> bool {
        self.state
            .lock()
            .unwrap()
            .in_flight
            .keys()
            .any(|(d, _, _, _)| *d == domain)
    }

    fn reexec_on_replay(&self, _handle: i32, _type_id: u32, _op: u32) -> bool {
        true
    }

    fn handler_parks(&self, _handle: i32, _type_id: u32) -> OpParks {
        OpParks::OnHost
    }

    fn host_procs_park(&self) -> OpParks {
        OpParks::OnHost
    }
}

/// Run `m` on `backend` with `(inst, tick, wait, budget, kids...)`.
fn run_with_wait(
    backend: Backend,
    m: &Module,
    kids: &[u32],
    lanes: u32,
    answer: Answer,
) -> Result<i64, String> {
    let ticks = Arc::new(Ticks::default());
    let waits: Arc<Mutex<Option<Arc<WaitIndex>>>> = Arc::new(Mutex::new(None));
    let tick_cap: Arc<dyn CapHandler> = Arc::new(TickCap {
        ticks: Arc::clone(&ticks),
    });
    let wait_cap: Arc<dyn CapHandler> =
        WaitCap::new(Arc::clone(&ticks), answer, Arc::clone(&waits));

    let mut router = CapRouter::new();
    router.route_handle(cap_id::GUEST_IMPL_BASE, 1, tick_cap);
    router.route_handle(cap_id::GUEST_IMPL_BASE, 2, wait_cap);

    let waits_cb = Arc::clone(&waits);
    let mut cfg = RunConfig {
        mode: mode_for(backend),
        limits: Limits {
            lanes,
            ..Limits::default()
        },
        caps: Arc::new(router),
        on_domain_created: Some(Arc::new(move |_id, ctl| {
            let mut slot = waits_cb.lock().unwrap();
            if slot.is_none() {
                *slot = Some(Arc::clone(ctl.waits()));
            }
        })),
        ..RunConfig::default()
    };

    cfg.initial_grants.push(InitialGrant {
        name: "instantiator".to_string(),
        kind: GrantKind::Instantiator,
    });
    cfg.initial_grants.push(InitialGrant {
        name: "tick".to_string(),
        kind: GrantKind::Host {
            type_id: cap_id::GUEST_IMPL_BASE,
            inner_handle: 1,
        },
    });
    cfg.initial_grants.push(InitialGrant {
        name: "wait".to_string(),
        kind: GrantKind::Host {
            type_id: cap_id::GUEST_IMPL_BASE,
            inner_handle: 2,
        },
    });
    cfg.initial_grants.push(InitialGrant {
        name: "budget".to_string(),
        kind: GrantKind::BudgetLimits(Limits {
            fuel: u64::MAX,
            mem: u64::MAX,
            tasks: u64::MAX,
            lanes: u32::MAX,
        }),
    });
    let mut args = vec![
        grant_handle(&cfg, "instantiator"),
        grant_handle(&cfg, "tick"),
        grant_handle(&cfg, "wait"),
        grant_handle(&cfg, "budget"),
    ];
    for (idx, &k) in kids.iter().enumerate() {
        let child_mod = temen_ir::child_image_at(m, k).expect("child image");
        let name = format!("child_{idx}");
        cfg.initial_grants.push(InitialGrant {
            name: name.clone(),
            kind: GrantKind::Module(compile_for(backend, &child_mod)),
        });
        args.push(grant_handle(&cfg, &name));
    }

    let out = run(compile_for(backend, m), 0, &args, cfg);
    match out.exit {
        ContextExit::Returned(v) if v.len() == 1 => Ok(v[0]),
        other => Err(format!("ended {other:?}")),
    }
}

fn check_on_every_engine(what: &str, m: &Module, kids: &[u32], want: i64, paced: bool, lanes: u32) {
    let mut wrong = Vec::new();
    for backend in ALL_BACKENDS {
        let got = run_with_wait(backend, m, kids, lanes, Answer::Async);
        if got != Ok(want) {
            wrong.push(format!("  {backend:?}: {got:?}"));
        }
    }
    assert!(
        wrong.is_empty(),
        "{what}{}{}: want {want} on every engine, but\n{}",
        if paced { ", paced" } else { "" },
        if lanes == 1 { ", one lane" } else { "" },
        wrong.join("\n")
    );
}

fn check_prompt(
    what: &str,
    m: &Module,
    kids: &[u32],
    want: Result<i64, &str>,
    backends: &[Backend],
) {
    let mut wrong = Vec::new();
    for &backend in backends {
        let started = Instant::now();
        let got = run_with_wait(backend, m, kids, u32::MAX, Answer::Async);
        let took = started.elapsed();
        let right = match (&got, want) {
            (Ok(r), Ok(w)) => *r == w,
            (Err(ended), Err(trap)) => ended.contains(trap),
            _ => false,
        };
        if !right || took >= GIVE_UP / 2 {
            wrong.push(format!("  {backend:?}: {got:?} after {took:?}"));
        }
    }
    assert!(
        wrong.is_empty(),
        "{what}: want {want:?} on every engine, before its call could answer, but\n{}",
        wrong.join("\n")
    );
}

fn check(ticker: Ticker, paced: bool, lanes: u32) {
    let what = format!("a root waiting on a {ticker:?} ticker");
    let m = module_of(&src(ticker, paced));
    check_on_every_engine(&what, &m, &[1], TICKS as i64, paced, lanes);
}

fn check_children(children: u64, in_fiber: bool, paced: bool, lanes: u32) {
    let what = format!(
        "{children} waiting child(ren){}",
        if in_fiber { ", in a fiber" } else { "" }
    );
    let m = module_of(&child_waits_src(children, paced, in_fiber));
    check_on_every_engine(&what, &m, &[1, 2], (children * TICKS) as i64, paced, lanes);
}

#[test]
fn a_root_waiting_on_the_host_lets_its_child_run() {
    check(Ticker::Child, false, u32::MAX);
}

#[test]
fn a_root_waiting_on_the_host_lets_its_thread_run() {
    check(Ticker::Thread, false, u32::MAX);
}

#[test]
fn a_root_waiting_on_the_host_lets_a_childs_timer_fire() {
    check(Ticker::Child, true, u32::MAX);
}

#[test]
fn a_root_waiting_on_the_host_lets_a_threads_timer_fire() {
    check(Ticker::Thread, true, u32::MAX);
}

#[test]
fn a_root_waiting_on_the_host_gives_its_lane_to_its_child() {
    check(Ticker::Child, false, 1);
}

#[test]
fn a_root_waiting_on_the_host_gives_its_lane_to_its_thread() {
    check(Ticker::Thread, false, 1);
}

#[test]
fn a_child_waiting_on_the_host_lets_its_root_run() {
    check_children(1, false, false, u32::MAX);
}

#[test]
fn a_child_waiting_on_the_host_lets_its_roots_timer_fire() {
    check_children(1, false, true, u32::MAX);
}

#[test]
fn a_child_waiting_on_the_host_gives_its_lane_to_its_root() {
    check_children(1, false, false, 1);
}

#[test]
fn a_childs_answer_waits_for_no_other_childs_call() {
    check_children(2, false, false, u32::MAX);
}

/// The child's call is made from a fiber of the child's: the fiber parks in the child's registry,
/// and its answer comes through the child's store.
#[test]
fn a_childs_fiber_waiting_on_the_host_lets_its_root_run() {
    check_children(1, true, false, u32::MAX);
}

/// #2757 — **a child's fiber whose answer is in before it waits is still woken.** With the answer
/// posted before `call` returns `CapOutcome::Park` (`Answer::Inline`), `still_waiting` is already
/// `false` when the fiber registers its park; the runtime must wake immediately instead of hanging.
#[test]
fn a_childs_fiber_whose_answer_is_in_before_it_waits_is_woken() {
    for backend in [Backend::BytecodePar, Backend::Cranelift] {
        let (done, got) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let m = module_of(&child_waits_src(1, false, true));
            let _ = done.send(run_with_wait(
                backend,
                &m,
                &[1, 2],
                u32::MAX,
                Answer::Inline,
            ));
        });
        match got.recv_timeout(GIVE_UP) {
            Ok(got) => assert_eq!(
                got,
                Ok(TICKS as i64),
                "{backend:?}: what the child's fiber's wait answered"
            ),
            Err(_) => panic!("{backend:?}: hung for {GIVE_UP:?}"),
        }
    }
}

/// A thread waits on the host; the root waits until that wait has begun, makes a slow call of its
/// own (op 2), ticks the thread's ticks and joins it (#2477).
#[test]
fn a_later_answer_waits_for_no_earlier_call_of_its_domain() {
    let m = module_of(&format!(
        "memory 17
func (i32, i32, i32, i32) -> (i64) {{
block 0 (vinst: i32, vtick: i32, vwait: i32, vbud: i32) {{
  vsp = i64.const 0
  vwa = i64.extend_i32_u vwait
  vth = thread.spawn 1 vsp vwa
  vone = i64.const 1
  vs = call.cap 268435456 1 (i64) -> (i64) vwait (vone)
  vzero = i64.const 0
  vq = call.cap 268435456 2 (i64) -> (i64) vwait (vzero)
  vsq = i64.add vs vq
  vn = i64.const {TICKS}
  br 1(vtick, vth, vsq, vn)
}}
block 1 (vh: i32, vt: i32, vs1: i64, vleft: i64) {{
  vz = i64.const 0
  vtk = call.cap 268435456 0 (i64) -> (i64) vh (vz)
  vdec = i64.const 1
  vleft2 = i64.sub vleft vdec
  vmore = i64.ne vleft2 vz
  br_if vmore 1(vh, vt, vs1, vleft2) 2(vt, vs1)
}}
block 2 (vt2: i32, vs2: i64) {{
  vj_st, vj = thread.join vt2
  vone2 = i64.const 1
  vlate = i64.sub vs2 vone2
  vk = i64.const 1000
  vmiss = i64.mul vlate vk
  vr = i64.add vj vmiss
  return vr
}}
}}
func (i64, i64) -> (i64) {{
block 0 (vsp: i64, varg: i64) {{
  vh = i32.wrap_i64 varg
  vwant = i64.const {TICKS}
  vw = call.cap 268435456 0 (i64) -> (i64) vh (vwant)
  return vw
}}
}}"
    ));
    let what = "a root's call while its thread waits";
    check_on_every_engine(what, &m, &[], TICKS as i64, false, u32::MAX);
}

/// A root resumes a fiber of its own, blocking, until the fiber's slow host call answers: the
/// resumer waits on the world through its fiber, and nothing else in the run is live.
#[test]
fn a_root_resuming_its_fiber_through_a_slow_answer_is_not_deadlocked() {
    let m = module_of(
        "func (i32, i32, i32, i32) -> (i64) {
block 0 (vinst: i32, vtick: i32, vwait: i32, vbud: i32) {
  vf = ref.func 1
  vsp = i64.const 0
  vk = cont.new vf vsp
  vh64 = i64.extend_i32_u vwait
  br 1(vk, vh64)
}
block 1 (vk1: i64, varg: i64) {
  vs, vv = cont.resume.block vk1 varg
  vthree = i32.const 3
  vparked = i32.eq vs vthree
  br_if vparked 1(vk1, varg) 2(vv)
}
block 2 (vr: i64) {
  return vr
}
}
func (i64, i64) -> (i64) {
block 0 (vsp: i64, varg: i64) {
  vh = i32.wrap_i64 varg
  vn = i64.const 7
  vr = call.cap 268435456 2 (i64) -> (i64) vh (vn)
  return vr
}
}",
    );
    check_on_every_engine(
        "a root resuming its slow fiber",
        &m,
        &[],
        7,
        false,
        u32::MAX,
    );
}

/// A root kills a child that waits on a host call nobody will answer, and joins it (#2493).
#[test]
fn a_killed_child_joins_while_its_call_still_waits() {
    let child = SpawnRec {
        grants_ptr: 17600,
        grants_n: 1,
        ..SpawnRec::default()
    };
    let m = module_of(&format!(
        "memory 17
data 17710 \"wait\"
func (i32, i32, i32, i32, i32) -> (i64) {{
block 0 (vinst: i32, vtick: i32, vwait: i32, vbud: i32, vmod: i32) {{
{grant}{prelude}  vch = call.cap 6 0 (i64) -> (i32) vinst (vrp)
  vone = i64.const 1
  vs = call.cap 268435456 1 (i64) -> (i64) vwait (vone)
  vk = call.cap 6 4 (i32) -> (i32) vinst (vch)
  vst, vj = call.cap 6 1 (i32) -> (i64, i64) vinst (vch)
  return vs
}}
}}
func (i64) -> (i64) {{
block 0 (v0: i64) {{
  vp = i64.const 17710
  vl = i64.const 4
  vh = self.resolve vp vl
  vwant = i64.const {TICKS}
  vw = call.cap 268435456 0 (i64) -> (i64) vh (vwant)
  return vw
}}
}}
{rec}",
        grant = rec::grant("gw", 17600, 17710, 4, "vwait"),
        prelude = spawn_prelude(17408, "vmod", ""),
        rec = rec::segment(17408, &child),
    ));
    let what = "a killed child waiting on the host";
    check_prompt(what, &m, &[1], Ok(1), &ALL_BACKENDS);
}

/// A root returns over a fiber of its own still waiting on a host call nobody will answer (#2493):
/// the run ends at once, with the resume's `FIBER_PARKED` (3).
#[test]
fn a_run_ends_while_its_fiber_waits_on_the_host() {
    let m = module_of(&format!(
        "func (i32, i32, i32, i32) -> (i64) {{
block 0 (vinst: i32, vtick: i32, vwait: i32, vbud: i32) {{
  vf = ref.func 1
  vsp = i64.const 0
  vk = cont.new vf vsp
  vh64 = i64.extend_i32_u vwait
  vs, vv = cont.resume vk vh64
  vr = i64.extend_i32_u vs
  return vr
}}
}}
func (i64, i64) -> (i64) {{
block 0 (vsp: i64, varg: i64) {{
  vh = i32.wrap_i64 varg
  vn = i64.const {TICKS}
  vr = call.cap 268435456 0 (i64) -> (i64) vh (vn)
  return vr
}}
}}"
    ));
    check_prompt("a run over a waiting fiber", &m, &[], Ok(3), &ALL_BACKENDS);
}

/// A child resumes a fiber of its own that waits on a host call nobody will answer, and returns
/// over it; the root joins the child, then waits on a word nothing will ever notify (#2480).
#[test]
fn a_run_deadlocks_at_once_over_an_ended_childs_waiting_fiber() {
    let child = SpawnRec {
        grants_ptr: 17600,
        grants_n: 1,
        ..SpawnRec::default()
    };
    let m = module_of(&format!(
        "memory 17
data 17710 \"wait\"
func (i32, i32, i32, i32, i32) -> (i64) {{
block 0 (vinst: i32, vtick: i32, vwait: i32, vbud: i32, vmod: i32) {{
{grant}{prelude}  vch = call.cap 6 0 (i64) -> (i32) vinst (vrp)
  vst, vj = call.cap 6 1 (i32) -> (i64, i64) vinst (vch)
  va = i64.const 17800
  ve = i32.const 0
  vinf = i64.const -1
  vs = i32.atomic.wait va ve vinf
  vr = i64.extend_i32_u vs
  return vr
}}
}}
func (i64) -> (i64) {{
block 0 (v0: i64) {{
  vp = i64.const 17710
  vl = i64.const 4
  vh = self.resolve vp vl
  vf = ref.func 2
  vsp = i64.const 0
  vk = cont.new vf vsp
  vh64 = i64.extend_i32_u vh
  vs, vv = cont.resume vk vh64
  vr = i64.extend_i32_u vs
  return vr
}}
}}
func (i64, i64) -> (i64) {{
block 0 (vsp: i64, varg: i64) {{
  vh = i32.wrap_i64 varg
  vn = i64.const {TICKS}
  vr = call.cap 268435456 0 (i64) -> (i64) vh (vn)
  return vr
}}
}}
{rec}",
        grant = rec::grant("gw", 17600, 17710, 4, "vwait"),
        prelude = spawn_prelude(17408, "vmod", ""),
        rec = rec::segment(17408, &child),
    ));
    let what = "a run over an ended child's waiting fiber";
    check_prompt(
        what,
        &m,
        &[1],
        Err("ThreadFault"),
        &[Backend::BytecodePar, Backend::Cranelift],
    );
}

/// A root killed while it waits on a host call that will not answer stops promptly with
/// `Trap::OutOfFuel` on both Bytecode and Cranelift.
#[test]
fn a_jit_root_killed_while_it_waits_on_the_host_stops() {
    let m = module_of(
        "func (i32) -> (i64) {
block 0 (vh: i32) {
  vz = i64.const 0
  vr = call.cap 268435456 0 (i64) -> (i64) vh (vz)
  return vr
}
}",
    );
    struct NeverAnswerCap {
        wid: WaitableId,
    }
    impl CapHandler for NeverAnswerCap {
        fn call(
            &self,
            _d: DomainId,
            _c: ContextId,
            _h: i32,
            _t: u32,
            _o: u32,
            _a: &[i64],
            _m: Option<&dyn GuestMem>,
        ) -> CapOutcome {
            CapOutcome::Park {
                key: WaitKey::Object(self.wid),
                deadline: None,
                interruptible: true,
            }
        }
        fn reexec_on_replay(&self, _h: i32, _t: u32, _o: u32) -> bool {
            true
        }
        fn handler_parks(&self, _h: i32, _t: u32) -> OpParks {
            OpParks::OnHost
        }
        fn host_procs_park(&self) -> OpParks {
            OpParks::OnHost
        }
    }

    for backend in [Backend::BytecodePar, Backend::Cranelift] {
        let (ctrl_tx, ctrl_rx) = std::sync::mpsc::channel::<DomainControl>();
        let watchdog = std::thread::spawn(move || {
            if let Ok(ctrl) = ctrl_rx.recv_timeout(GIVE_UP) {
                std::thread::sleep(Duration::from_millis(50));
                ctrl.end(ContextExit::Trapped(Trap::OutOfFuel));
            }
        });
        let mut router = CapRouter::new();
        router.route_handle(
            cap_id::GUEST_IMPL_BASE,
            1,
            Arc::new(NeverAnswerCap {
                wid: alloc_waitable(),
            }),
        );
        let mut cfg = RunConfig {
            mode: mode_for(backend),
            external_wake: true,
            caps: Arc::new(router),
            on_domain_created: Some(Arc::new(move |_, ctl| {
                let _ = ctrl_tx.send(ctl);
            })),
            ..RunConfig::default()
        };
        cfg.initial_grants.push(InitialGrant {
            name: "wait".to_string(),
            kind: GrantKind::Host {
                type_id: cap_id::GUEST_IMPL_BASE,
                inner_handle: 1,
            },
        });
        let h = grant_handle(&cfg, "wait");
        let started = Instant::now();
        let out = run(compile_for(backend, &m), 0, &[h], cfg);
        let took = started.elapsed();
        watchdog.join().unwrap();
        assert_eq!(
            out.exit,
            ContextExit::Trapped(Trap::OutOfFuel),
            "{backend:?}"
        );
        assert!(
            took < GIVE_UP / 2,
            "{backend:?}: the wait outlived the kill: {took:?}"
        );
    }
}

/// How long a call stays filed before `answer` answers it: time for its caller to park on it.
const PARKING: Duration = Duration::from_millis(20);

/// How long `answer` sleeps after raising the flag at 16388 before answering.
const SETTLE: Duration = Duration::from_millis(100);

fn bounded(f: impl FnOnce() -> Result<i64, String> + Send + 'static) -> Result<i64, String> {
    let (tx, rx) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        let _ = tx.send(f());
    });
    rx.recv_timeout(GIVE_UP)
        .unwrap_or_else(|_| Err(format!("still running after {GIVE_UP:?}")))
}

/// #2522 — a host procedure answers another thread's host-answered call.
#[test]
fn a_host_procedure_answers_another_threads_call() {
    let m = module_of(
        "memory 17
func (i32, i32) -> (i64) {
block 0 (vcall: i32, vanswer: i32) {
  vz = i64.const 0
  vcall64 = i64.extend_i32_u vcall
  vcaller = thread.spawn 1 vz vcall64
  vanswer64 = i64.extend_i32_u vanswer
  vanswerer = thread.spawn 2 vz vanswer64
  br 1(vcaller, vanswerer)
}
block 1 (vcaller: i32, vanswerer: i32) {
  vheld = i64.const 16388
  vup = i32.atomic.load vheld
  vzero = i32.const 0
  vgo = i32.ne vup vzero
  br_if vgo 2(vcaller, vanswerer) 1(vcaller, vanswerer)
}
block 2 (vcaller: i32, vanswerer: i32) {
  vr0_st, vr0 = thread.join vcaller
  vr1_st, vr1 = thread.join vanswerer
  vk = i64.const 1000
  vm = i64.mul vr0 vk
  vsum = i64.add vm vr1
  return vsum
}
}
func (i64, i64) -> (i64) {
block 0 (vsp: i64, varg: i64) {
  vh = i32.wrap_i64 varg
  vseven = i64.const 7
  vr = call.cap 268435456 0 (i64) -> (i64) vh (vseven)
  return vr
}
}
func (i64, i64) -> (i64) {
block 0 (vsp: i64, varg: i64) {
  vh = i32.wrap_i64 varg
  br 1(vh)
}
block 1 (vh: i32) {
  vz = i64.const 0
  vr = call.cap 268435456 0 (i64) -> (i64) vh (vz)
  vnone = i64.eq vr vz
  br_if vnone 1(vh) 2(vr)
}
block 2 (vr: i64) {
  return vr
}
}",
    );

    #[derive(Default)]
    struct Shared {
        filed: Option<(CallerKey, WaitableId, i64, Instant)>,
        completed: HashMap<CallerKey, i64>,
        completed_waitables: HashSet<WaitableId>,
    }

    struct CallCap {
        shared: Arc<Mutex<Shared>>,
    }
    impl CapHandler for CallCap {
        fn call(
            &self,
            domain: DomainId,
            ctx: ContextId,
            handle: i32,
            _t: u32,
            op: u32,
            args: &[i64],
            _m: Option<&dyn GuestMem>,
        ) -> CapOutcome {
            let caller = (domain, ctx, handle, op);
            let mut st = self.shared.lock().unwrap();
            if let Some(val) = st.completed.remove(&caller) {
                return CapOutcome::Ready(vec![val]);
            }
            if let Some((_, wid, _, _)) = st.filed.as_ref().filter(|(k, _, _, _)| *k == caller) {
                return CapOutcome::Park {
                    key: WaitKey::Object(*wid),
                    deadline: None,
                    interruptible: true,
                };
            }
            let wid = alloc_waitable();
            st.filed = Some((caller, wid, args[0], Instant::now()));
            CapOutcome::Park {
                key: WaitKey::Object(wid),
                deadline: None,
                interruptible: true,
            }
        }
        fn still_waiting(&self, key: WaitKey) -> bool {
            let WaitKey::Object(wid) = key else {
                return true;
            };
            !self
                .shared
                .lock()
                .unwrap()
                .completed_waitables
                .contains(&wid)
        }
        fn reexec_on_replay(&self, _h: i32, _t: u32, _o: u32) -> bool {
            true
        }
        fn handler_parks(&self, _h: i32, _t: u32) -> OpParks {
            OpParks::OnHost
        }
        fn host_procs_park(&self) -> OpParks {
            OpParks::OnHost
        }
    }

    struct AnswerCap {
        shared: Arc<Mutex<Shared>>,
        waits: Arc<Mutex<Option<Arc<WaitIndex>>>>,
    }
    impl CapHandler for AnswerCap {
        fn call(
            &self,
            _d: DomainId,
            _c: ContextId,
            _h: i32,
            _t: u32,
            _o: u32,
            _a: &[i64],
            mem: Option<&dyn GuestMem>,
        ) -> CapOutcome {
            let parked = self
                .shared
                .lock()
                .unwrap()
                .filed
                .take_if(|(_, _, _, at)| at.elapsed() >= PARKING);
            let Some((caller, wid, a, _)) = parked else {
                return CapOutcome::Ready(vec![0]);
            };
            mem.expect("window")
                .write_bytes(16388, &1u32.to_le_bytes())
                .expect("write flag");
            std::thread::sleep(SETTLE);
            {
                let mut st = self.shared.lock().unwrap();
                st.completed.insert(caller, a + 100);
                st.completed_waitables.insert(wid);
            }
            if let Some(w) = self.waits.lock().unwrap().as_ref() {
                w.notify(WaitKey::Object(wid), u32::MAX, WakeReason::Ready);
            }
            CapOutcome::Ready(vec![1])
        }
    }

    let mut wrong = Vec::new();
    for backend in ALL_BACKENDS {
        let m = m.clone();
        let got = bounded(move || {
            let shared = Arc::new(Mutex::new(Shared::default()));
            let waits: Arc<Mutex<Option<Arc<WaitIndex>>>> = Arc::new(Mutex::new(None));
            let mut router = CapRouter::new();
            router.route_handle(
                cap_id::GUEST_IMPL_BASE,
                1,
                Arc::new(CallCap {
                    shared: Arc::clone(&shared),
                }),
            );
            router.route_handle(
                cap_id::GUEST_IMPL_BASE,
                2,
                Arc::new(AnswerCap {
                    shared: Arc::clone(&shared),
                    waits: Arc::clone(&waits),
                }),
            );
            let waits_cb = Arc::clone(&waits);
            let mut cfg = RunConfig {
                mode: mode_for(backend),
                external_wake: true,
                caps: Arc::new(router),
                on_domain_created: Some(Arc::new(move |_, ctl| {
                    let mut slot = waits_cb.lock().unwrap();
                    if slot.is_none() {
                        *slot = Some(Arc::clone(ctl.waits()));
                    }
                })),
                ..RunConfig::default()
            };
            cfg.initial_grants.push(InitialGrant {
                name: "call".to_string(),
                kind: GrantKind::Host {
                    type_id: cap_id::GUEST_IMPL_BASE,
                    inner_handle: 1,
                },
            });
            cfg.initial_grants.push(InitialGrant {
                name: "answer".to_string(),
                kind: GrantKind::Host {
                    type_id: cap_id::GUEST_IMPL_BASE,
                    inner_handle: 2,
                },
            });
            let args = [grant_handle(&cfg, "call"), grant_handle(&cfg, "answer")];
            match run(compile_for(backend, &m), 0, &args, cfg).exit {
                ContextExit::Returned(v) if v.len() == 1 => Ok(v[0]),
                other => Err(format!("ended {other:?}")),
            }
        });
        if got != Ok(107_001) {
            wrong.push(format!("  {backend:?}: {got:?}"));
        }
    }
    assert!(
        wrong.is_empty(),
        "want 107001 on every engine, but\n{}",
        wrong.join("\n")
    );
}

/// #2538 — a root polls while its thread waits on the host.
#[test]
fn a_polling_root_sees_its_threads_answer() {
    let mut wrong = Vec::new();
    for paced in [true, false] {
        let m = module_of(&format!(
            "memory 17
func (i32, i32, i32, i32) -> (i64) {{
block 0 (vinst: i32, vtick: i32, vwait: i32, vbud: i32) {{
  vsp = i64.const 0
  vwa = i64.extend_i32_u vwait
  vth = thread.spawn 1 vsp vwa
  br 1(vth)
}}
block 1 (vth1: i32) {{
{pace}  vfa = i64.const 16388
  vf = i32.atomic.load vfa
  vdown = i32.const 0
  vup = i32.ne vf vdown
  br_if vup 2(vth1) 1(vth1)
}}
block 2 (vth2: i32) {{
  vr_st, vr = thread.join vth2
  return vr
}}
}}
func (i64, i64) -> (i64) {{
block 0 (vsp: i64, varg: i64) {{
  vh = i32.wrap_i64 varg
  vn = i64.const 7
  vr = call.cap 268435456 2 (i64) -> (i64) vh (vn)
  vfa = i64.const 16388
  vone = i32.const 1
  i32.atomic.store vfa vone
  return vr
}}
}}",
            pace = pace(paced)
        ));
        for backend in ALL_BACKENDS {
            let m = m.clone();
            let got = bounded(move || run_with_wait(backend, &m, &[], u32::MAX, Answer::Async));
            if got != Ok(7) {
                let how = if paced { "paced" } else { "spinning" };
                wrong.push(format!("  {backend:?}, {how}: {got:?}"));
            }
        }
    }
    assert!(
        wrong.is_empty(),
        "want 7 on every engine, but\n{}",
        wrong.join("\n")
    );
}

/// A root `(inst, ping, budget, child) -> i64` that re-grants `ping` by name to a detached child
/// (func 1's child image) and returns what the child returns. The child resolves `ping` by name and
/// calls its op 3 with 35.
fn declared_child_src() -> String {
    let child = SpawnRec {
        grants_ptr: 17600,
        grants_n: 1,
        ..SpawnRec::default()
    };
    format!(
        "memory 17
data 17700 \"ping\"
func (i32, i32, i32, i32) -> (i64) {{
block 0 (vinst: i32, vping: i32, vbud: i32, vmod: i32) {{
{grant}{prelude}  vch = call.cap 6 0 (i64) -> (i32) vinst (vrp)
  vst, vj = call.cap 6 1 (i32) -> (i64, i64) vinst (vch)
  return vj
}}
}}
func (i64) -> (i64) {{
block 0 (v0: i64) {{
  vp = i64.const 17700
  vl = i64.const 4
  vh = self.resolve vp vl
  va = i64.const 35
  vr = call.cap 268435456 3 (i64) -> (i64) vh (va)
  return vr
}}
}}
{rec}",
        grant = rec::grant("g", 17600, 17700, 4, "vping"),
        prelude = spawn_prelude(17408, "vmod", ""),
        rec = rec::segment(17408, &child),
    )
}

/// #2579 — a child re-granted a declared host-answered cap (`DeclaredCapHub`) files its call in
/// the embedder's requests, op included, and gets the embedder's answer across every engine.
#[test]
fn a_child_granted_a_declared_cap_files_its_call_with_its_op() {
    let m = module_of(&declared_child_src());
    let want = 3035;
    let mut wrong = Vec::new();
    for backend in ALL_BACKENDS {
        let m = m.clone();
        let got = bounded(move || {
            let hub = DeclaredCapHub::new();
            let waits: Arc<Mutex<Option<Arc<WaitIndex>>>> = Arc::new(Mutex::new(None));
            let hub_bg = Arc::clone(&hub);
            let waits_bg = Arc::clone(&waits);
            let answerer = std::thread::spawn(move || {
                let deadline = Instant::now() + GIVE_UP;
                while Instant::now() < deadline {
                    if let Some(req) = hub_bg.pending_request() {
                        let value = match (req.name.as_str(), req.args.as_slice()) {
                            ("ping", &[a]) => i64::from(req.op) * 1000 + a,
                            _ => -1,
                        };
                        let w = waits_bg.lock().unwrap().clone();
                        hub_bg.provide_cap(req.id, value, w.as_deref());
                        return;
                    }
                    std::thread::sleep(Duration::from_millis(1));
                }
            });

            let mut router = CapRouter::new();
            router.route_handle(cap_id::GUEST_IMPL_BASE, 1, hub.handler("ping"));
            let waits_cb = Arc::clone(&waits);
            let mut cfg = RunConfig {
                mode: mode_for(backend),
                external_wake: true,
                declared_caps: Some(Arc::clone(&hub)),
                caps: Arc::new(router),
                on_domain_created: Some(Arc::new(move |_, ctl| {
                    let mut slot = waits_cb.lock().unwrap();
                    if slot.is_none() {
                        *slot = Some(Arc::clone(ctl.waits()));
                    }
                })),
                ..RunConfig::default()
            };
            cfg.initial_grants.push(InitialGrant {
                name: "instantiator".to_string(),
                kind: GrantKind::Instantiator,
            });
            cfg.initial_grants.push(InitialGrant {
                name: "ping".to_string(),
                kind: GrantKind::Host {
                    type_id: cap_id::GUEST_IMPL_BASE,
                    inner_handle: 1,
                },
            });
            cfg.initial_grants.push(InitialGrant {
                name: "budget".to_string(),
                kind: GrantKind::BudgetLimits(Limits {
                    fuel: u64::MAX,
                    mem: u64::MAX,
                    tasks: u64::MAX,
                    lanes: u32::MAX,
                }),
            });
            let child_mod = temen_ir::child_image_at(&m, 1).expect("child image");
            cfg.initial_grants.push(InitialGrant {
                name: "child".to_string(),
                kind: GrantKind::Module(compile_for(backend, &child_mod)),
            });
            let args = [
                grant_handle(&cfg, "instantiator"),
                grant_handle(&cfg, "ping"),
                grant_handle(&cfg, "budget"),
                grant_handle(&cfg, "child"),
            ];
            let res = match run(compile_for(backend, &m), 0, &args, cfg).exit {
                ContextExit::Returned(v) if v.len() == 1 => Ok(v[0]),
                other => Err(format!("ended {other:?}")),
            };
            let _ = answerer.join();
            res
        });
        if got != Ok(want) {
            wrong.push(format!("  {backend:?}: {got:?}"));
        }
    }
    assert!(
        wrong.is_empty(),
        "want {want} on every engine, but\n{}",
        wrong.join("\n")
    );
}

/// A root `(wait, probe) -> i64` whose thread 1 blocks in a synchronous `CapHandler` waiting for
/// one tick, while thread 2 polls `probe` (op 0) until that wait has begun, then ticks (op 1).
const UNLOCKED_WAIT: &str = "memory 17
func (i32, i32) -> (i64) {
block 0 (vwait: i32, vprobe: i32) {
  vsp = i64.const 0
  vwa = i64.extend_i32_u vwait
  vt1 = thread.spawn 1 vsp vwa
  vpa = i64.extend_i32_u vprobe
  vt2 = thread.spawn 2 vsp vpa
  vr1_st, vr1 = thread.join vt1
  vr2_st, vr2 = thread.join vt2
  vk = i64.const 1000
  vm = i64.mul vr1 vk
  vs = i64.add vm vr2
  return vs
}
}
func (i64, i64) -> (i64) {
block 0 (vsp: i64, varg: i64) {
  vh = i32.wrap_i64 varg
  vone = i64.const 1
  vr = call.cap 268435456 0 (i64) -> (i64) vh (vone)
  return vr
}
}
func (i64, i64) -> (i64) {
block 0 (vsp: i64, varg: i64) {
  vh = i32.wrap_i64 varg
  br 1(vh)
}
block 1 (vh1: i32) {
  vz = i64.const 0
  vb = call.cap 268435456 0 (i64) -> (i64) vh1 (vz)
  vnone = i64.eq vb vz
  br_if vnone 1(vh1) 2(vh1)
}
block 2 (vh2: i32) {
  vz2 = i64.const 0
  vt = call.cap 268435456 1 (i64) -> (i64) vh2 (vz2)
  return vt
}
}";

/// #2645 — in `temen-runtime`, `CapHandler::call` always runs unlocked: a thread waiting inside
/// one holds back no other thread's host call on multi-threaded engines.
#[test]
fn a_thread_waiting_in_an_unlocked_call_holds_no_other_threads_host_call() {
    struct BlockingWait(Arc<Ticks>);
    impl CapHandler for BlockingWait {
        fn call(
            &self,
            _d: DomainId,
            _c: ContextId,
            _h: i32,
            _t: u32,
            _o: u32,
            args: &[i64],
            _m: Option<&dyn GuestMem>,
        ) -> CapOutcome {
            CapOutcome::Ready(vec![self.0.wait_for(args[0] as u64)])
        }
    }
    struct Probe(Arc<Ticks>);
    impl CapHandler for Probe {
        fn call(
            &self,
            _d: DomainId,
            _c: ContextId,
            _h: i32,
            _t: u32,
            op: u32,
            _a: &[i64],
            _m: Option<&dyn GuestMem>,
        ) -> CapOutcome {
            CapOutcome::Ready(vec![if op == 0 {
                self.0.begun()
            } else {
                self.0.tick()
            }])
        }
    }

    let m = module_of(UNLOCKED_WAIT);
    let want = 1001;
    let mut wrong = Vec::new();
    for backend in [Backend::BytecodePar, Backend::Cranelift] {
        let m = m.clone();
        let got = bounded(move || {
            let ticks = Arc::new(Ticks::default());
            let mut router = CapRouter::new();
            router.route_handle(
                cap_id::GUEST_IMPL_BASE,
                1,
                Arc::new(BlockingWait(Arc::clone(&ticks))),
            );
            router.route_handle(cap_id::GUEST_IMPL_BASE, 2, Arc::new(Probe(ticks)));
            let mut cfg = RunConfig {
                mode: mode_for(backend),
                caps: Arc::new(router),
                ..RunConfig::default()
            };
            cfg.initial_grants.push(InitialGrant {
                name: "wait".to_string(),
                kind: GrantKind::Host {
                    type_id: cap_id::GUEST_IMPL_BASE,
                    inner_handle: 1,
                },
            });
            cfg.initial_grants.push(InitialGrant {
                name: "probe".to_string(),
                kind: GrantKind::Host {
                    type_id: cap_id::GUEST_IMPL_BASE,
                    inner_handle: 2,
                },
            });
            let args = [grant_handle(&cfg, "wait"), grant_handle(&cfg, "probe")];
            match run(compile_for(backend, &m), 0, &args, cfg).exit {
                ContextExit::Returned(v) if v.len() == 1 => Ok(v[0]),
                other => Err(format!("ended {other:?}")),
            }
        });
        if got != Ok(want) {
            wrong.push(format!("  {backend:?}: {got:?}"));
        }
    }
    assert!(
        wrong.is_empty(),
        "want {want} on every engine, but\n{}",
        wrong.join("\n")
    );
}

/// A root `(upper) -> i64` whose thread calls `upper` on the six bytes `"shout!"` at 17408 and
/// returns `1000 * first_byte_after + len`.
const UNLOCKED_UPPER: &str = "memory 17
data 17408 \"shout!\"
func (i32) -> (i64) {
block 0 (vupper: i32) {
  vsp = i64.const 0
  vua = i64.extend_i32_u vupper
  vt = thread.spawn 1 vsp vua
  vr_st, vr = thread.join vt
  return vr
}
}
func (i64, i64) -> (i64) {
block 0 (vsp: i64, varg: i64) {
  vh = i32.wrap_i64 varg
  vp = i64.const 17408
  vl = i64.const 6
  vn = call.cap 268435456 0 (i64, i64) -> (i64) vh (vp, vl)
  vb = i64.load8_u vp
  vk = i64.const 1000
  vm = i64.mul vb vk
  vr = i64.add vm vn
  return vr
}
}";

/// #2645 — a concurrent `CapHandler` reads and writes its guest window cleanly on every engine.
#[test]
fn an_unlocked_call_reads_and_writes_its_window_on_every_engine() {
    struct Upper;
    impl CapHandler for Upper {
        fn call(
            &self,
            _d: DomainId,
            _c: ContextId,
            _h: i32,
            _t: u32,
            _o: u32,
            args: &[i64],
            mem: Option<&dyn GuestMem>,
        ) -> CapOutcome {
            let Some(mem) = mem else {
                return CapOutcome::Trap(Trap::CapFault);
            };
            let (ptr, len) = (args[0] as u64, args[1] as usize);
            let mut bytes = vec![0u8; len];
            if mem.read_bytes(ptr, &mut bytes).is_err() {
                return CapOutcome::Ready(vec![-14]);
            }
            bytes.make_ascii_uppercase();
            let ret = if mem.write_bytes(ptr, &bytes).is_ok() {
                len as i64
            } else {
                -14
            };
            CapOutcome::Ready(vec![ret])
        }
    }

    let m = module_of(UNLOCKED_UPPER);
    let want = 83006;
    let mut wrong = Vec::new();
    for backend in ALL_BACKENDS {
        let m = m.clone();
        let got = bounded(move || {
            let mut router = CapRouter::new();
            router.route_handle(cap_id::GUEST_IMPL_BASE, 1, Arc::new(Upper));
            let mut cfg = RunConfig {
                mode: mode_for(backend),
                caps: Arc::new(router),
                ..RunConfig::default()
            };
            cfg.initial_grants.push(InitialGrant {
                name: "upper".to_string(),
                kind: GrantKind::Host {
                    type_id: cap_id::GUEST_IMPL_BASE,
                    inner_handle: 1,
                },
            });
            let h = grant_handle(&cfg, "upper");
            match run(compile_for(backend, &m), 0, &[h], cfg).exit {
                ContextExit::Returned(v) if v.len() == 1 => Ok(v[0]),
                other => Err(format!("ended {other:?}")),
            }
        });
        if got != Ok(want) {
            wrong.push(format!("  {backend:?}: {got:?}"));
        }
    }
    assert!(
        wrong.is_empty(),
        "want {want} on every engine, but\n{}",
        wrong.join("\n")
    );
}

#[test]
fn cap_handler_bind_control_wakes_parked_call_via_run_with_caps() {
    use std::sync::atomic::AtomicBool;
    use temen_kernel::{DomainControl, WaitKey, WaitableId, WakeReason};
    use temen_run::{Backend, HostCap, RunConfig as HostRunConfig};
    use temen_runtime::OpParks;

    struct EventCap {
        waitable: WaitableId,
        fired: AtomicBool,
        parked: AtomicBool,
        ctl: Mutex<Option<DomainControl>>,
    }

    impl EventCap {
        fn new() -> Arc<Self> {
            Arc::new(Self {
                waitable: WaitableId(0x6100_4242),
                fired: AtomicBool::new(false),
                parked: AtomicBool::new(false),
                ctl: Mutex::new(None),
            })
        }

        fn fire(&self) {
            self.fired.store(true, Ordering::SeqCst);
            if let Some(ctl) = self.ctl.lock().unwrap().clone() {
                ctl.notify_object_all(self.waitable, WakeReason::Ready);
            }
        }
    }

    impl CapHandler for EventCap {
        fn call(
            &self,
            _d: DomainId,
            _c: ContextId,
            _h: i32,
            _t: u32,
            _o: u32,
            _args: &[i64],
            _m: Option<&dyn GuestMem>,
        ) -> CapOutcome {
            if self.fired.load(Ordering::SeqCst) {
                self.parked.store(false, Ordering::SeqCst);
                CapOutcome::Ready(vec![77])
            } else {
                self.parked.store(true, Ordering::SeqCst);
                CapOutcome::Park {
                    key: WaitKey::Object(self.waitable),
                    deadline: None,
                    interruptible: true,
                }
            }
        }

        fn still_waiting(&self, key: WaitKey) -> bool {
            key == WaitKey::Object(self.waitable) && !self.fired.load(Ordering::SeqCst)
        }

        fn has_in_flight_for_domain(&self, _domain: DomainId) -> bool {
            self.parked.load(Ordering::SeqCst) && !self.fired.load(Ordering::SeqCst)
        }

        fn handler_parks(&self, _handle: i32, _type_id: u32) -> OpParks {
            OpParks::OnHost
        }

        fn host_procs_park(&self) -> OpParks {
            OpParks::OnHost
        }

        fn bind_control(&self, _domain: DomainId, ctl: DomainControl) {
            *self.ctl.lock().unwrap() = Some(ctl);
            if self.fired.load(Ordering::SeqCst) {
                if let Some(c) = self.ctl.lock().unwrap().clone() {
                    c.notify_object_all(self.waitable, WakeReason::Ready);
                }
            }
        }
    }

    // Resolve "bell" via CAP_SELF resolve (op 2) and invoke op 0 returning 77.
    let src = "memory 16
data 17700 \"bell\"
func () -> (i64) {
block 0 () {
  vp = i64.const 17700
  vn = i64.const 4
  vz = i32.const 0
  vh = call.cap 4294967295 2 (i64, i64) -> (i32) vz (vp, vn)
  va = i64.const 0
  vr = call.cap 268435456 0 (i64, i64, i64, i64) -> (i64) vh (va, va, va, va)
  return vr
}
}";
    let m = module_of(src);
    let inst = temen_run::instantiate(m).expect("instantiate");
    for backend in [Backend::Bytecode, Backend::Jit] {
        let ev = EventCap::new();
        let ev_bg = Arc::clone(&ev);
        let t = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(20));
            ev_bg.fire();
        });
        let ev_cap = Arc::clone(&ev);
        let cap = HostCap::cap_handler(0, move || Arc::clone(&ev_cap) as Arc<dyn CapHandler>);
        let run = inst
            .run_with_caps(backend, &HostRunConfig::default(), &[("bell", cap)])
            .unwrap_or_else(|e| panic!("{backend:?} failed: {e}"));
        t.join().unwrap();
        assert_eq!(
            run.outcome,
            temen_run::Outcome::Returned(vec![temen_ir::Value::I64(77)]),
            "{backend:?}"
        );
    }
}

#[test]
fn run_config_stdin_source_and_stdout_tee_work_on_both_backends() {
    use temen_run::{Backend, RunConfig as HostRunConfig, StdinSource, StdoutTee};

    // Powerbox guest: read once from stdin (import 0), write what was read to stdout (import 1).
    let src = "memory 16
import 0 \"read\" (i64, i64) -> (i64)
import 1 \"write\" (i64, i64) -> (i64)
func 0 () -> (i64) {
block 0 () {
  vbuf = i64.const 17700
  vcap = i64.const 32
  vn = call.import 0 (vbuf, vcap)
  vw = call.import 1 (vbuf, vn)
  return vw
}
}
export 0 func \"_start\" 0";
    let m = module_of(src);
    let inst = temen_run::instantiate(m).expect("instantiate");
    for backend in [Backend::Bytecode, Backend::Jit] {
        let chunks = Arc::new(Mutex::new(std::collections::VecDeque::from([
            Some(b"hello".to_vec()),
            Some(Vec::new()),
        ])));
        let chunks_src = Arc::clone(&chunks);
        let teed = Arc::new(Mutex::new(Vec::<u8>::new()));
        let teed_cb = Arc::clone(&teed);
        let cfg = HostRunConfig {
            stdin_source: Some(StdinSource::new(move || {
                chunks_src.lock().unwrap().pop_front().flatten()
            })),
            stdout_tee: Some(StdoutTee::new(move |b| {
                teed_cb.lock().unwrap().extend_from_slice(b);
            })),
            ..HostRunConfig::default()
        };
        let run = inst
            .run_with_caps(backend, &cfg, &[])
            .unwrap_or_else(|e| panic!("{backend:?} failed: {e}"));
        assert_eq!(run.stdout, b"hello", "{backend:?} captured stdout");
        assert_eq!(*teed.lock().unwrap(), b"hello", "{backend:?} teed stdout");
    }
}
