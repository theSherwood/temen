//! #1768 — the JIT's **processes**: a personality `fork`, `execve` and blocking `waitpid` served on
//! the Cranelift JIT (FORK.md §9.4–§9.5).
//!
//! The interpreters serve these caller requests from their schedulers: a forking vCPU is cloned, a
//! waiting one is benched until its child exits. On the JIT a process is a live native stack, so the
//! same three requests are served by a **process tree** — the root process and every fork twin it
//! (transitively) spawned, each on its own OS thread over its own window and powerbox:
//!
//! * **exec** unwinds the run and starts the new image in its place (§9.4) — no continuation to keep.
//! * **fork** is durable freeze → copy the window → thaw both (FORK.md §1). The program is compiled
//!   with its fork calls as durable suspend points ([`ForkPlan`] — the one `temen-durable`
//!   transform, restricted to the calls that can fork), so a fork unwinds the caller's native frames
//!   into its window's shadow stack; the run hands the frozen window to [`Tree::fork`], which
//!   duplicates the process — its pid, its powerbox ([`Host::fork_powerbox_jit`]), a private copy of
//!   its window with `0` injected as the call's result — and starts the twin on its own thread
//!   ([`CompiledModule::run_twin`]) running its parent's code; the parent rewinds in place with the
//!   twin's pid. Both resume past the same call with their own answer: reply injection, never
//!   re-issue (FORK.md §3).
//! * **a blocking `waitpid`** re-runs its op whenever the tree's bell rings — a child exited, a
//!   signal arrived — exactly the interpreters' rewound park (invariant 7), with the OS thread blocked
//!   in between; in a run that delivers signals, a deliverable one completes it `-EINTR`.
//!
//! A program is compiled once per tree (#1825). Its code is an [`Image`] every process running it
//! instantiates ([`temen_jit::SharedCode`]), each over its own powerbox, function table and run state:
//! the process that compiled it, its fork twins, and every later `execve` of the same command — found
//! in the tree's cache by what the code depends on besides the module ([`CodeKey`]). An embedder that
//! hands one [`JitCodeCache`] to several runs has each program compiled once for all of them (#2145).
//!
//! Pids follow the interpreters' (#799: a twin's pid *is* its task id): the root is `1`, twins count
//! from `2` in fork order, a refused powerbox burns its number (#1648), and a fork past the run's
//! `spawn` grant or [`temen_ir::MAX_VCPUS`] answers `-EAGAIN`. When the root's image chain finishes, the run ends with it (DESIGN.md
//! §12 domain lifetime): every running twin is stopped at its next safepoint through the tree's
//! kill-path cell and joined, as the oracle's teardown stops running siblings.
//!
//! Where the JIT cannot fork what the oracle would, it answers `-ENOSYS` — fork unavailable here —
//! never a wrong answer (FORK.md §9.5 enumerates the cases).

use std::collections::{BTreeSet, HashMap};
use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};

use temen_interp::{
    ExecCmd, GuestMem, Host, LiveVcpu, ParkEvent, ParkTransients, SpawnPlan, Trap, TwinTrap, Value,
};
use temen_ir::durable_abi::{ShadowArena, STATE_UNWINDING};
use temen_ir::errno::{EAGAIN, EINTR, EINVAL, ENOSYS};
use temen_ir::{cap_id, FuncIdx, Inst, Module, ValType};
use temen_jit::{
    CompiledModule, ForkPoint, InstanceAddrs, JitOutcome, SharedCode, TrapKind, TwinWindow, VmCtx,
};

use crate::{
    blocked_wait_interrupted, fast_cap_resolver, module_resolver, module_resolver_locked,
    module_serves, production_grant_hooks, CapCtx, HostParkReq, JitRun, JitSigDelivery,
    CLI_JIT_TABLE_LOG2,
};

/// The root process's pid — the personality's process-table root, as on both interpreters.
const ROOT_PID: u64 = 1;

/// A process thread's stack. A process runs a whole program — a compiler phase, say — on it, so it
/// gets the room a main thread would, not a worker's 2 MiB (only what it touches is committed).
const PROC_STACK: usize = 256 << 20;

/// The personality op that raises [`ParkEvent::ForkSelf`] — `temen-posix`'s `fork`.
fn is_fork_op(type_id: u32, op: u32) -> bool {
    type_id == cap_id::HOST_PROC && op == temen_posix::OP_FORK
}

/// Whether a call handing the host's dispatch entry `(type_id, op)` ([`Inst::host_dispatch`]) can
/// reach an op `pred` names over `host`'s import bindings. A `call.cap` names its op; an import call
/// reaches its slot's binding — or anything, when `import.attach` may retarget the slot; a
/// dynamic-mode call's interface is interned at run time, so it may reach anything.
///
/// Read where a program's reading over a powerbox is made ([`ForkPlan::of`], [`drives_jit`], a held
/// domain's decline, `held::fiber_may_call_in`), over
/// bindings that cannot change afterwards except through a rebindable slot (counted as reaching
/// anything).
pub(crate) fn may_reach(
    type_id: u32,
    op: u32,
    host: &Host,
    pred: impl Fn(u32, u32) -> bool,
) -> bool {
    match type_id {
        temen_ir::CAP_IMPORT_TYPE_ID => {
            host.import_rebindable(op & 0xFFFF)
                || host.import_target(op).is_ok_and(|(t, o, _)| pred(t, o))
        }
        temen_ir::CAP_DYN_TYPE_ID => true,
        _ => pred(type_id, op),
    }
}

/// The distinct dispatch pairs ([`Inst::host_dispatch`]) of `m`'s calls out of the window — all a
/// powerbox's reading of the program looks at.
pub(crate) fn host_calls(m: &Module) -> BTreeSet<(u32, u32)> {
    m.funcs
        .iter()
        .flat_map(|f| f.blocks.iter().flat_map(|b| &b.insts))
        .filter_map(Inst::host_dispatch)
        .collect()
}

/// Whether a program making `calls` can drive the §22 `Jit` interface over `host`: define code of its
/// own at run time, into its own code arena — which then holds more than the code it shares.
pub(crate) fn drives_jit(calls: &BTreeSet<(u32, u32)>, host: &Host) -> bool {
    calls
        .iter()
        .any(|&(t, o)| may_reach(t, o, host, |t, _| t == cap_id::JIT))
}

/// #3080 — whether `m`'s compile under `host` hosts fibers (`CompiledModule::compile`'s
/// `hosts_fibers`): its host lets submitted units host them, and `m` can reach `Jit` to submit one.
/// A program that cannot reach `Jit` hosts no unit, so its code is lowered as before. The one rule
/// for every JIT entry that compiles a root over a powerbox.
pub(crate) fn hosts_fibers(m: &Module, host: &Host) -> bool {
    host.jit_hosts_fibers() && drives_jit(&host_calls(m), host)
}

/// #3080 (review H1) — whether a unit `m` submits under `host` may make fibers: `m` can reach `Jit`,
/// and its compile stands a fiber runtime up, which is what `define_extra` admits a unit's `cont.*`
/// on (`CompiledModule`'s `fibers`). The compile reads it from the same two facts: `m`'s own code
/// (`CodeFacts::uses_fibers`: a `cont.*` or a `gc.roots`), or the hosting grant ([`hosts_fibers`]).
pub(crate) fn units_make_fibers(m: &Module, host: &Host) -> bool {
    hosts_fibers(m, host)
        || temen_ir::thaw::CodeFacts::of(m).uses_fibers() && drives_jit(&host_calls(m), host)
}

/// #2695 — whether a program making `calls` can serve its offers in a serve loop over `host`: reach
/// `svc.poll` or `svc.wait` ([`temen_ir::durable_abi::is_serve_op`]).
pub(crate) fn serves(calls: &BTreeSet<(u32, u32)>, host: &Host) -> bool {
    calls
        .iter()
        .any(|&(t, o)| may_reach(t, o, host, temen_ir::durable_abi::is_serve_op))
}

/// How a program forks on the JIT (FORK.md §9.5): its **fork sites** — the dispatch pairs of the calls
/// that can dispatch the fork op — and the shadow arena its root unwinds into.
pub(crate) struct ForkPlan {
    /// Sorted.
    sites: Vec<(u32, u32)>,
    arena: ShadowArena,
}

impl ForkPlan {
    /// The plan of `m`, which makes `calls`, over `host` — `None` when `m` cannot fork here, in which
    /// case a `fork` it makes answers `-ENOSYS` ("unavailable on this tier").
    ///
    /// `m` can fork on the JIT when it can reach a fork site at all, declares a shadow arena to unwind
    /// into (INVARIANTS.md #16: the placement is the module's; there is no default), and is **bare** —
    /// no fibers, threads, `setjmp`, §14 children or §22 units, the state a fork would have to
    /// duplicate that lives outside the window, or code the transform never saw on the stack. (The
    /// oracle forks such a module when it is momentarily bare; FORK.md §9.5.) Nor does it run over
    /// the locked powerbox ([`locked`]): a twin's is raw, and its code is linked to the thunk for
    /// the powerbox it was compiled over (temen#2389).
    ///
    /// The plan is what the program is instrumented by ([`Self::instrument`]) and what the cap thunk
    /// reads a fork call against ([`serve_request`]): a call is a site by its dispatch pair — the pair
    /// the thunk is handed — so the compile and the thunk cannot disagree about which calls are sites.
    fn of(m: &Module, calls: &BTreeSet<(u32, u32)>, host: &Host) -> Option<ForkPlan> {
        let arena = m.memory?.shadow?;
        if !arena.region_fits(0) {
            return None;
        }
        // §14 children and §22 units run code the transform never saw: a child on its own vCPU, a unit
        // through the `call.dyn` slot `Jit.install` gives it.
        let foreign = |t: u32, _| t == cap_id::INSTANTIATOR || t == cap_id::JIT;
        let bare = !locked(m)
            && !m
                .funcs
                .iter()
                .flat_map(|f| f.blocks.iter().flat_map(|b| &b.insts))
                .any(|i| matches!(i, Inst::SetJmp { .. } | Inst::LongJmp { .. }))
            && !calls.iter().any(|&(t, o)| may_reach(t, o, host, foreign));
        let sites: Vec<(u32, u32)> = calls
            .iter()
            .copied()
            .filter(|&(t, o)| may_reach(t, o, host, is_fork_op))
            .collect();
        (bare && !sites.is_empty()).then_some(ForkPlan { sites, arena })
    }

    /// Whether a call handing the host `pair` ([`Inst::host_dispatch`]) is one of the plan's sites.
    fn is_site(&self, pair: (u32, u32)) -> bool {
        self.sites.binary_search(&pair).is_ok()
    }

    /// `m` instrumented to fork, and where its `entry` enters it now — `None` when the transform
    /// refuses a function that can reach a site (FORK.md §9.5, refusal 2), and `m` cannot fork. The
    /// transform instruments the functions that can reach a fork site — through direct calls, and
    /// through `call.dyn`s that can select a function whose address the program takes
    /// ([`temen_durable::TransformOpts::fork`]) — and leaves everything else byte-identical.
    fn instrument(&self, m: &Module, entry: FuncIdx) -> Option<(Module, FuncIdx)> {
        let site = |i: &Inst| i.host_dispatch().is_some_and(|p| self.is_site(p));
        let t = temen_durable::transform(m, &temen_durable::TransformOpts::fork(&site)).ok()?;
        Some((t.module, t.body[entry as usize]))
    }
}

/// A JIT run's **process tree**: the state its processes share. Lives as long as any of them.
pub(crate) struct Tree {
    state: Mutex<TreeState>,
    /// The root's run has ended: a running twin is being stopped, a blocked one must return.
    torn_down: AtomicBool,
    /// The bell a blocked process waits on (see [`Self::ring`]). Its mutex guards only the wait, and
    /// no path takes another lock while holding it.
    bell: (Mutex<()>, Condvar),
    /// Bumped by every ring — what a waiter snapshots before its op and waits to see change.
    rings: AtomicU64,
    /// The tree's kill door: the run's watchdog's when a deadline is armed, else the tree's own.
    /// Every image a twin runs polls it (so teardown can stop a running twin), and so does a root
    /// image that can fork.
    interrupt: Arc<temen_jit::Interrupt>,
    /// Whether the run armed a deadline (then every image polls the cell, the root's included).
    deadline: bool,
    /// #1944 slice 3 — the run's fuel chain when `Limits.fuel` bounds the run (`None`: un-metered).
    /// Each process charges a cell of its own that draws from it ([`Self::fuel_cell`]): a process
    /// shares its forker's budget node, as a fork twin does on the interpreters.
    fuel: Option<Arc<dyn temen_jit::BudgetNode>>,
    /// The programs the tree compiled (#1825), by what their code depends on: its own, or the
    /// embedder's when it keeps them past the run (`kept`, #2145).
    code: JitCodeCache,
    /// The embedder keeps [`Self::code`] past this run, so the root's program is worth caching too.
    kept: bool,
}

struct TreeState {
    /// The next twin pid (from 2; a refused powerbox burns one).
    next_pid: u64,
    /// Live processes, the root included — held to [`temen_ir::MAX_VCPUS`], the oracle's task cap.
    /// Each process but the root is also one `spawn` of its forker's budget node (#2001, #2113).
    live: usize,
    /// Every twin's thread, joined at teardown.
    threads: Vec<std::thread::JoinHandle<()>>,
    /// Twins that trapped (not a clean `exit`), for [`temen_interp::last_twin_traps`].
    traps: Vec<TwinTrap>,
}

impl Tree {
    fn new(
        interrupt: Option<&Arc<temen_jit::Interrupt>>,
        fuel: Option<Arc<dyn temen_jit::BudgetNode>>,
        code: Option<&JitCodeCache>,
    ) -> Arc<Tree> {
        Arc::new(Tree {
            state: Mutex::new(TreeState {
                next_pid: 2,
                live: 1,
                threads: Vec::new(),
                traps: Vec::new(),
            }),
            torn_down: AtomicBool::new(false),
            bell: (Mutex::new(()), Condvar::new()),
            rings: AtomicU64::new(0),
            interrupt: interrupt.cloned().unwrap_or_else(temen_jit::Interrupt::new),
            deadline: interrupt.is_some(),
            fuel,
            code: code.cloned().unwrap_or_default(),
            kept: code.is_some(),
        })
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, TreeState> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// The kill door an image of process `pid` polls, if any (see [`Self::interrupt`]).
    fn interrupt_for(&self, pid: u64, forks: bool) -> Option<&Arc<temen_jit::Interrupt>> {
        (self.deadline || forks || pid != ROOT_PID).then_some(&self.interrupt)
    }

    /// Where an instance of shared code runs in this tree: over the powerbox `cc` names, polling
    /// `interrupt` and charging `fuel`, its process's cell ([`Self::fuel_cell`]) — this run's cells,
    /// whichever run compiled it.
    fn addrs(
        &self,
        cc: CapCtx,
        interrupt: Option<&Arc<temen_jit::Interrupt>>,
        fuel: *mut temen_jit::FuelCell,
    ) -> InstanceAddrs {
        InstanceAddrs {
            cap_ctx: cc.ptr(),
            epoch: interrupt.map_or(std::ptr::null(), Arc::as_ptr),
            fuel,
            ..InstanceAddrs::NONE
        }
    }

    /// A fuel cell of its own for a process to charge, drawing from the run's chain; `None` when the
    /// run meters nothing. Every fuel safepoint stores to its cell, so processes running at once on
    /// one cell stall on each other's stores to its cache line: while a tree's processes shared one,
    /// a build on four CPUs burned more than twice the CPU time of the same build on one (#2459). A
    /// process holds its cell until it ends, and the cell hands back what it did not burn as it
    /// drops, before the process can be reaped.
    fn fuel_cell(&self) -> Option<Box<temen_jit::FuelCell>> {
        self.fuel.clone().map(temen_jit::FuelCell::drawing)
    }

    /// Something happened a blocked process may be waiting for: wake every waiter to re-run its op.
    /// Wake-all, never a pick (invariant 4) — each waiter's own op decides whether it proceeds.
    fn ring(&self) {
        self.rings.fetch_add(1, Ordering::SeqCst);
        let _g = self.bell.0.lock().unwrap_or_else(|e| e.into_inner());
        self.bell.1.notify_all();
    }

    /// The ring a process's personality doors pull ([`Host::set_wake_bell`]). Weak: a door that
    /// outlives the run (the embedder's personality does) rings nothing.
    fn bell(self: &Arc<Self>) -> Arc<dyn Fn() + Send + Sync> {
        let tree = Arc::downgrade(self);
        Arc::new(move || {
            if let Some(t) = tree.upgrade() {
                t.ring();
            }
        })
    }

    /// Block until the bell rings past `seen`, the tree is torn down, the kill door fires, or `stop`
    /// holds. Each of those rings the bell (#2757): the door and the end of the waiter's own domain
    /// through the waker [`wait_for_bell`] registers, teardown itself. Nothing re-checks on a timer.
    fn wait(&self, seen: u64, stop: impl Fn() -> bool) {
        let mut g = self.bell.0.lock().unwrap_or_else(|e| e.into_inner());
        while self.rings.load(Ordering::SeqCst) == seen
            && !self.torn_down.load(Ordering::SeqCst)
            && !self.interrupt.fired()
            && !stop()
        {
            g = self.bell.1.wait(g).unwrap_or_else(|e| e.into_inner());
        }
    }

    /// The code process `pid` starts `program` at `entry` with, over the powerbox `cc` names (#1825).
    /// An `execve` of a command the tree already compiled under an equal [`CodeKey`] instantiates that
    /// compile, and so does the embedder's program when the embedder keeps the tree's code past the
    /// run (#2145). Anything else is compiled here ([`compile`]): the embedder's program otherwise,
    /// which no other process starts; a program that can extend its code, which is then its own; a
    /// concurrent program, whose code is never shared (it owns a runtime) and whose powerbox is
    /// locked; the first start of a program, whose compile the cache keeps. A `process` image (not a
    /// serve handler) may fork. The code charges `fuel`, the process's cell ([`Self::fuel_cell`]).
    ///
    /// # Safety
    /// As [`compile_image`].
    unsafe fn load(
        &self,
        pid: u64,
        cc: CapCtx,
        program: &Program<'_>,
        entry: FuncIdx,
        process: bool,
        fuel: *mut temen_jit::FuelCell,
    ) -> Result<Loaded, temen_jit::JitError> {
        let m = program.module();
        let calls = host_calls(m);
        let (jit, plan) = cc.with_host(|host| {
            let plan = process.then(|| ForkPlan::of(m, &calls, host)).flatten();
            (drives_jit(&calls, host), plan)
        });
        let interrupt = self.interrupt_for(pid, plan.is_some());
        let digest = match program {
            Program::Command { digest, .. } => Some(*digest),
            Program::Embedder(m) if self.kept => Some(temen_interp::module_digest(m)),
            Program::Embedder(_) => None,
        };
        let (cm, image) = match digest {
            Some(digest) if !jit => {
                let key = CodeKey {
                    digest,
                    entry,
                    polls: interrupt.is_some(),
                    fuel: self.fuel.is_some(),
                    debug: m.debug_info.is_some(),
                    sites: plan.as_ref().map(|p| p.sites.clone()),
                    locked: cc.is_locked(),
                };
                let slot = Arc::clone(
                    self.code
                        .programs
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .entry(key)
                        .or_insert_with(|| {
                            Arc::new(CodeSlot {
                                image: Mutex::new(None),
                            })
                        }),
                );
                let mut kept = slot.image.lock().unwrap_or_else(|e| e.into_inner());
                match kept.clone() {
                    Some(Some(image)) => {
                        // temen#2389 — the instance's threads, fibers and children charge its run.
                        let node = cc.with_host(|h| crate::run_node(h));
                        let cm = image.code.instance(self.addrs(cc, interrupt, fuel), node);
                        (cm, Some(image))
                    }
                    Some(None) => {
                        drop(kept);
                        let digest = Some(digest);
                        compile(cc, program, entry, jit, plan, interrupt, self, fuel, digest)?
                    }
                    None => {
                        let digest = Some(digest);
                        let (cm, image) =
                            compile(cc, program, entry, jit, plan, interrupt, self, fuel, digest)?;
                        *kept = Some(image.clone());
                        (cm, image)
                    }
                }
            }
            // A `Jit`-driving image extends its own code, so it shares no compile; a directory can
            // still keep the code it starts from (temen#2452).
            _ => compile(cc, program, entry, jit, plan, interrupt, self, fuel, digest)?,
        };
        Ok(Loaded { cm, image })
    }

    /// **Fork** the process frozen at `point` over `host` (FORK.md §9.5, the JIT's arm of the
    /// oracle's `fork_vcpu`): mint the twin's pid, copy the window, duplicate the powerbox, and start
    /// the twin running `image` — returning the parent's reply: the twin's pid, or `-EAGAIN` for a
    /// refusal that duplicated nothing (no `spawn` is left; the window aliases shared memory; a
    /// capability the core cannot duplicate). Holds the tree lock throughout, as the oracle holds its
    /// scheduler lock, so concurrent forks mint pids in one order.
    fn fork(self: &Arc<Self>, host: &mut Host, point: &ForkPoint<'_>, image: &Arc<Image>) -> i64 {
        let mut st = self.lock();
        if st.live >= temen_ir::MAX_VCPUS || self.torn_down.load(Ordering::SeqCst) {
            return EAGAIN;
        }
        // #2001, #2113 — the twin is one `spawn` of the node it shares with its parent while it
        // lives, as the oracle's `fork_vcpu` charges it: a full ceiling refuses the fork. A refusal
        // below drops the charge, handing it back.
        let Some(live) = LiveVcpu::charge(host.own_node()) else {
            return EAGAIN;
        };
        let pid = st.next_pid;
        let pages = host.cap_window_pages(point.window_base()).lock().clone();
        // The window first: refusing it has registered nothing, so its number is not burned.
        let Some(window) = point.twin(&pages, 0) else {
            return EAGAIN;
        };
        // #1648 — past here a fork factory may have registered a process under this pid: never
        // reuse it, whatever happens next.
        st.next_pid = pid + 1;
        let Some(twin_host) = host.fork_powerbox_jit(pid, window.base(), window.mapped()) else {
            return EAGAIN;
        };
        let tree = Arc::clone(self);
        let start = Start::Twin {
            image: Arc::clone(image),
            window,
            args: point.args().to_vec(),
        };
        let twin = Arc::new(Mutex::new(Some(twin_host)));
        let cell = Arc::clone(&twin);
        let spawned = std::thread::Builder::new()
            .name(format!("temen-jit-pid{pid}"))
            .stack_size(PROC_STACK)
            .spawn(move || {
                let host = cell.lock().unwrap_or_else(|e| e.into_inner()).take();
                if let Some(host) = host {
                    tree.run_proc(pid, host, start, live);
                }
            });
        match spawned {
            Ok(t) => {
                st.live += 1;
                st.threads.push(t);
            }
            // The OS would not give the twin a thread, after its personalities registered it: it
            // dies at birth, as a crash — retired through its exit hooks, with its window's charge
            // and its pipe ends released, and reaped by its parent like any twin that trapped, never
            // a table entry no one can reap.
            Err(_) => {
                let host = twin.lock().unwrap_or_else(|e| e.into_inner()).take();
                if let Some(mut host) = host {
                    host.spawn_failed(temen_interp::reap_status(&Err(Trap::ThreadFault)));
                }
                st.traps.push(TwinTrap {
                    task: pid,
                    trap: Trap::ThreadFault,
                    backtrace: Vec::new(),
                    fault: None,
                });
                drop(st);
                self.ring();
            }
        }
        pid as i64
    }

    /// **Spawn** a process for the caller over `host` (a personality `posix_spawn`, the JIT's arm of
    /// the oracle's `spawn_vcpu`): mint its pid as [`Self::fork`] mints a twin's, commit the spawn's
    /// staged state to a duplicate of the caller's powerbox ([`Host::spawn_powerbox`]), build its
    /// image there as an exec builds one ([`Host::exec_image`]), and start it on its own thread, from
    /// its entry, in a fresh window of its declared memory. Nothing of the caller is copied, so
    /// nothing unwinds: the caller's call completes with the pid, or `-EAGAIN` when no process could
    /// be minted. A process whose image cannot be built exits as it is born
    /// ([`Host::spawn_failed`]).
    fn spawn(
        self: &Arc<Self>,
        host: &mut Host,
        cmd: ExecCmd,
        plan: SpawnPlan,
        (mapped, reserved): (u64, u64),
    ) -> i64 {
        let mut st = self.lock();
        if st.live >= temen_ir::MAX_VCPUS || self.torn_down.load(Ordering::SeqCst) {
            return EAGAIN;
        }
        // #2001, #2113 — the process is one `spawn` of the caller's node while it lives, as the
        // oracle's `spawn_vcpu` charges it. A process that dies at birth hands it back.
        let Some(live) = LiveVcpu::charge(host.own_node()) else {
            return EAGAIN;
        };
        let pid = st.next_pid;
        // #1648 — from here a factory may register a process under this pid: burn it.
        st.next_pid = pid + 1;
        let Some(mut twin) = host.spawn_powerbox(pid, plan, mapped) else {
            return EAGAIN;
        };
        let built = twin
            .exec_module(cmd)
            .and_then(|m| twin.exec_image(&m, &[], 0, 0, reserved));
        let img = match built {
            Ok(img) => img,
            Err(_) => {
                twin.spawn_failed(temen_interp::SPAWN_EXEC_FAILED);
                drop(st);
                self.ring();
                return pid as i64;
            }
        };
        let (start, child) = image_start(img);
        let child = Arc::new(Mutex::new(Some(child)));
        let (tree, cell) = (Arc::clone(self), Arc::clone(&child));
        let spawned = std::thread::Builder::new()
            .name(format!("temen-jit-pid{pid}"))
            .stack_size(PROC_STACK)
            .spawn(move || {
                let host = cell.lock().unwrap_or_else(|e| e.into_inner()).take();
                if let Some(host) = host {
                    tree.run_proc(pid, host, start, live);
                }
            });
        match spawned {
            Ok(t) => {
                st.live += 1;
                st.threads.push(t);
            }
            // As a fork twin the OS gives no thread: it dies at birth, as a crash, retired through
            // its exit hooks with its pipe ends released.
            Err(_) => {
                let host = child.lock().unwrap_or_else(|e| e.into_inner()).take();
                if let Some(mut host) = host {
                    host.spawn_failed(temen_interp::reap_status(&Err(Trap::ThreadFault)));
                }
                st.traps.push(TwinTrap {
                    task: pid,
                    trap: Trap::ThreadFault,
                    backtrace: Vec::new(),
                    fault: None,
                });
            }
        }
        drop(st);
        // The pipes the caller's duplicate left with no writers or no readers: their waiters see it.
        self.ring();
        pid as i64
    }

    /// A process's thread: run it to the end from `start` (a fork twin re-entering its parent's
    /// image, or a spawned process starting a new one), then retire it — the exit hooks its
    /// personalities rode in on first (so a parent's re-run `waitpid` finds it a zombie), then the
    /// ring that wakes that parent.
    fn run_proc(self: Arc<Self>, pid: u64, mut host: Host, start: Start<'static>, live: LiveVcpu) {
        // SAFETY: this thread owns `host` for the whole process.
        let (r, results, final_host) = unsafe { run_process(&self, pid, &mut host, start, None) };
        let result = interp_result(&r, &results);
        // Retire it from the tree before its exit is observable: once its exit hooks run, its parent
        // can reap it and go on — fork again, or end the run — so its vCPU slot must be free and its
        // crash on record by then, as the oracle's are when its task ends.
        {
            let mut st = self.lock();
            st.live -= 1;
            drop(live); // its `spawn` goes back with its slot
                        // A twin the run's end stopped did not crash: the oracle reaps it with the run, recording
                        // nothing, and so does the tree.
            let stopped = self.torn_down.load(Ordering::SeqCst);
            if let Err(trap) = result {
                if !matches!(trap, Trap::Exit(_)) && !stopped {
                    st.traps.push(TwinTrap {
                        task: pid,
                        trap,
                        backtrace: Vec::new(),
                        fault: None,
                    });
                }
            }
        }
        for hook in final_host.as_ref().unwrap_or(&host).exit_hooks() {
            hook(temen_interp::reap_status(&result));
        }
        self.ring();
    }

    /// The root's run has ended, and the run ends with it (DESIGN.md §12): stop every running twin
    /// at its next safepoint (the kill-path cell every twin image polls), wake every blocked one,
    /// wait for them all, and publish the ones that trapped.
    fn teardown(&self) {
        self.torn_down.store(true, Ordering::SeqCst);
        let threads = std::mem::take(&mut self.lock().threads);
        if !threads.is_empty() {
            self.interrupt.fire();
            self.ring();
        }
        for t in threads {
            let _ = t.join();
        }
        temen_interp::publish_twin_traps(std::mem::take(&mut self.lock().traps));
    }
}

/// A program compiled for the tree (#1825): the code every process that runs it instantiates — the
/// process that compiled it, its fork twins, and every later `execve` of the same command — each over
/// its own powerbox, function table and run state.
pub(crate) struct Image {
    code: SharedCode,
    /// The entry's result types.
    results: Vec<ValType>,
    /// How the program forks — `None` when it cannot fork here (the code is not instrumented).
    fork: Option<ForkPlan>,
}

/// What a program's code depends on besides the module itself (#1825): a start whose key is equal
/// instantiates the cache's compile of it.
#[derive(PartialEq, Eq, Hash)]
struct CodeKey {
    /// The module's content digest ([`temen_interp::module_digest`]): the same code however it
    /// reached the start — a registered command, a program the tree built and promoted on each run of
    /// it (#763), or the embedder's. Identity is structural (INVARIANTS #10). It covers the window
    /// the module declares, which every program runs in (#2332) and whose confinement mask the code
    /// bakes.
    digest: [u8; 32],
    entry: FuncIdx,
    /// Whether the code polls the tree's kill-path cell.
    polls: bool,
    /// Whether it charges a fuel cell: a cache kept across runs serves metered and unmetered ones.
    fuel: bool,
    /// Whether the module carries debug info, which the digest leaves out: the code captures trap
    /// sites when it does.
    debug: bool,
    /// The fork sites its powerbox reads it as having — what its instrumentation depends on.
    sites: Option<Vec<(u32, u32)>>,
    /// Whether it runs over the locked powerbox ([`locked`]): its code is linked to the `call.cap`
    /// thunk for the powerbox's shape (temen#2389).
    locked: bool,
}

/// One command's compile, made by the first process to exec it; a later one waits on the lock while
/// it compiles. `None` until then, then whether the code could be shared: when it could not, each
/// process compiles its own.
struct CodeSlot {
    image: Mutex<Option<Option<Arc<Image>>>>,
}

/// Compiled programs, by what their code depends on ([`CodeKey`]), and the §14 children their
/// processes spawn ([`temen_jit::ChildCodeCache`], temen#2168). Every process tree has one for its
/// run. An embedder that hands the same one to several runs ([`crate::RunConfig::jit_code`]) has
/// each program and child compiled once for all of them, the root's included: a toolchain across
/// builds (#2145), or a shell's jobs across sessions. The code lives as long as the cache; how long
/// that is, and so how much code it holds, is the embedder's call.
#[derive(Clone, Default)]
pub struct JitCodeCache {
    programs: Arc<Mutex<HashMap<CodeKey, Arc<CodeSlot>>>>,
    children: temen_jit::ChildCodeCache,
    /// Native `temen-runtime` compile cache shared across runs, `execve`, and `ModuleLoader`.
    runtime: Arc<temen_runtime::CodeCache>,
    /// temen#2452 — where it keeps the code it compiles on disk too.
    dir: Option<temen_jit::CodeDir>,
}

impl JitCodeCache {
    /// A cache that keeps the code it compiles in the directory at `dir` too, made if it does not
    /// exist: a later process handed a cache over the same directory defines the code of the
    /// programs and children this one compiled, instead of compiling them (temen#2452). Fails as
    /// [`temen_jit::CodeDir::open`] does: unless only its owner can write it, and off unix.
    pub fn kept_in(dir: impl Into<std::path::PathBuf>) -> std::io::Result<JitCodeCache> {
        let dir = temen_jit::CodeDir::open(dir)?;
        Ok(JitCodeCache {
            programs: Arc::default(),
            children: temen_jit::ChildCodeCache::kept_in(dir.clone()),
            runtime: Arc::new(temen_runtime::CodeCache::with_disk_dir(dir.clone())),
            dir: Some(dir),
        })
    }

    pub(crate) fn runtime_cache(&self) -> &Arc<temen_runtime::CodeCache> {
        &self.runtime
    }

    /// How many §14 children it holds a compile of ([`temen_jit::ChildCodeCache::compiled`]).
    pub fn children_compiled(&self) -> usize {
        self.children.compiled()
    }

    /// How many programs it holds a compile of. A program being compiled right now is not counted
    /// (its slot is held for the compile, and this does not wait for it).
    pub fn compiled(&self) -> usize {
        let legacy = self
            .programs
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .values()
            .filter(|slot| {
                slot.image
                    .try_lock()
                    .is_ok_and(|image| matches!(*image, Some(Some(_))))
            })
            .count();
        legacy + self.runtime.compiled()
    }

    /// How many modules this cache replayed from its on-disk [`temen_jit::CodeDir`] without
    /// running Cranelift compilation.
    pub fn disk_replays(&self) -> u64 {
        self.runtime.disk_replays()
    }
}

impl std::fmt::Debug for JitCodeCache {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("JitCodeCache")
            .field("compiled", &self.compiled())
            .field("children_compiled", &self.children_compiled())
            .finish()
    }
}

/// What a fresh image runs.
pub(crate) enum Program<'a> {
    /// The embedder's program: the root's first image. No other process starts it.
    Embedder(&'a Module),
    /// An `execve`'s command, from its grant, in the window it declares (#2332).
    Command {
        grant: Arc<Module>,
        digest: [u8; 32],
    },
}

impl Program<'_> {
    fn module(&self) -> &Module {
        match self {
            Program::Embedder(m) => m,
            Program::Command { grant, .. } => grant,
        }
    }
}

/// How a process image starts: fresh from its program (the root's first image, or an exec's), or as a
/// fork twin re-entering its parent's image over the window the fork duplicated.
enum Start<'a> {
    Fresh {
        program: Program<'a>,
        entry: FuncIdx,
        args: Vec<i64>,
        init_mem: Option<Vec<u8>>,
    },
    Twin {
        image: Arc<Image>,
        window: TwinWindow,
        args: Vec<i64>,
    },
}

/// What a process image's `call.cap` thunk finds through its vmctx's `embedder` slot: the tree it
/// belongs to, the image it runs when its code is shared — whose fork plan the thunk reads a fork
/// call against — and whether its program spawns threads.
pub(crate) struct ProcCtx {
    tree: Arc<Tree>,
    image: Option<Arc<Image>>,
    threads: bool,
}

impl ProcCtx {
    /// How the process forks — `None` when it cannot.
    fn fork(&self) -> Option<&ForkPlan> {
        self.image.as_ref()?.fork.as_ref()
    }
}

/// The process a thunk call's `vm` (the running instance's vmctx) belongs to, if any.
///
/// # Safety
/// `vm` is the `vm` of a thunk call made by compiled code — which every call over a host
/// armed for caller requests is (only a process run arms one, [`run_process`]).
unsafe fn proc_of<'a>(vm: &VmCtx) -> Option<&'a ProcCtx> {
    (!vm.embedder.is_null()).then(|| &*(vm.embedder as *const ProcCtx))
}

/// Run one **process** of `tree` — pid `pid` over `host` — from `start`, down its chain of execs.
/// Returns the last image's run, its entry's result types, and — when an exec replaced the first
/// image's powerbox — the powerbox the process ended in (whose exit hooks retire it).
///
/// # Safety
/// `host` is this process's live powerbox, used by no one else while it runs.
unsafe fn run_process(
    tree: &Arc<Tree>,
    pid: u64,
    host: &mut Host,
    first: Start<'_>,
    snapshot_cap: Option<usize>,
) -> (
    Result<JitRun, temen_jit::JitError>,
    Vec<ValType>,
    Option<Host>,
) {
    // The running image's powerbox once an exec has replaced the first one.
    let mut image_host: Option<Host> = None;
    let mut start = first;
    // The fuel cell it charges through every image it execs.
    let mut own_fuel = tree.fuel_cell();
    let fuel = own_fuel
        .as_deref_mut()
        .map_or(std::ptr::null_mut(), |c| c as *mut temen_jit::FuelCell);
    loop {
        let cur: &mut Host = match image_host.as_mut() {
            Some(h) => h,
            None => &mut *host,
        };
        let (r, results) = match start {
            Start::Fresh {
                program,
                entry,
                args,
                init_mem,
            } => {
                let module = program.module();
                let results = module.funcs[entry as usize].results.clone();
                // A serve handler is not a process image: a serving module serves no requests, and
                // does not fork.
                let process = !module_serves(module);
                if process {
                    cur.arm_caller_requests();
                }
                let threads = module.funcs.iter().any(temen_ir::Func::uses_threads);
                let r = with_cap_ctx(cur, locked(module), |cc| {
                    tree.load(pid, cc, &program, entry, process, fuel)
                        .and_then(|code| {
                            let ctx = ProcCtx {
                                tree: Arc::clone(tree),
                                image: code.image,
                                threads,
                            };
                            let start = Entry::Fresh {
                                args: &args,
                                init_mem: init_mem.as_deref(),
                                snapshot_cap,
                            };
                            run_image(cc, code.cm, Some(&ctx), start)
                        })
                });
                (r, results)
            }
            // A twin's image forks, so its program is bare: single-threaded.
            Start::Twin {
                image,
                window,
                args,
            } => {
                cur.arm_caller_requests();
                let cc = CapCtx::Raw(&mut *cur);
                let interrupt = tree.interrupt_for(pid, true);
                let node = cc.with_host(|h| crate::run_node(h));
                let cm = image.code.instance(tree.addrs(cc, interrupt, fuel), node);
                let results = image.results.clone();
                let ctx = ProcCtx {
                    tree: Arc::clone(tree),
                    image: Some(image),
                    threads: false,
                };
                let start = Entry::Twin {
                    window,
                    args: &args,
                };
                (run_image(cc, cm, Some(&ctx), start), results)
            }
        };
        let unwound = matches!(
            r,
            Ok(JitRun {
                outcome: JitOutcome::HostUnwound,
                ..
            })
        );
        if !unwound {
            retire(tree, cur);
            return (r, results, image_host);
        }
        // An exec: only an armed process stores the unwind code, and only with an image parked.
        let Some(img) = cur.take_exec_image() else {
            retire(tree, cur);
            return (Err(temen_jit::JitError::Malformed), results, image_host);
        };
        cur.disarm_caller_requests();
        let (next, next_host) = image_start(img);
        start = next;
        image_host = Some(next_host);
    }
}

/// Where an image an exec or a spawn built ([`Host::exec_image`]) starts, and the powerbox it runs
/// over: fresh, at its command's entry, in the window it declares, with the argv the commit hands
/// over (the personality's staged argv) in its args region.
fn image_start(img: temen_interp::ExecImage) -> (Start<'static>, Host) {
    let init = img.host.exec_commit_args().map(|blob| {
        let mut buf = vec![0u8; temen_ir::module_args_base() as usize];
        buf.extend_from_slice(&blob);
        buf
    });
    let start = Start::Fresh {
        program: Program::Command {
            grant: img.module,
            digest: img.digest,
        },
        entry: img.entry as FuncIdx,
        args: img.entry_args,
        init_mem: init,
    };
    (start, img.host)
}

/// A process is done with its last image: disarm its powerbox, hand back what its window held
/// ([`Host::release_memory`], #1909, #2106), and release the pipe ends it holds
/// ([`Host::release_pipe_ends`]) — ringing the tree when that left a pipe with no writers or no
/// readers, whose blocked readers wake to EOF and writers to `-EPIPE`.
fn retire(tree: &Tree, host: &mut Host) {
    host.disarm_caller_requests();
    // #1936 — a process has no end post: only a spawn record names one.
    let no_end_post = host.release_memory();
    debug_assert!(no_end_post.is_none());
    let (eof, epipe) = host.release_pipe_ends();
    if !eof.is_empty() || !epipe.is_empty() {
        tree.ring();
    }
}

/// A process image's code ([`Tree::load`]): its own instance, and the image it instantiates when
/// the code is shared.
struct Loaded {
    cm: CompiledModule,
    image: Option<Arc<Image>>,
}

/// Compile `program` at `entry` over the powerbox `cc` names — instrumented to fork when `plan` says
/// it can — and share its code as an [`Image`], unless the program can extend its code (`jit`) or the
/// code is more than code ([`CompiledModule::share`]: a concurrent program's is). `tree` is the run's:
/// its quota, and its code cache, whose directory, if it has one, keeps the code under the program's
/// `digest` (temen#2452; `None` for a program no cache keeps). The compile charges `fuel`, its
/// process's cell (null: un-metered).
///
/// # Safety
/// As [`compile_image`].
#[allow(clippy::too_many_arguments)]
unsafe fn compile(
    cc: CapCtx,
    program: &Program<'_>,
    entry: FuncIdx,
    jit: bool,
    plan: Option<ForkPlan>,
    interrupt: Option<&Arc<temen_jit::Interrupt>>,
    tree: &Tree,
    fuel: *mut temen_jit::FuelCell,
    digest: Option<[u8; 32]>,
) -> Result<(CompiledModule, Option<Arc<Image>>), temen_jit::JitError> {
    let m = program.module();
    let instrumented = plan.as_ref().and_then(|p| p.instrument(m, entry));
    let (code, at) = instrumented
        .as_ref()
        .map_or((m, entry), |(im, at)| (im, *at));
    let fuel = (!fuel.is_null()).then_some(fuel);
    // temen#2452 — the code is kept under what it was compiled from: the program, and the fork
    // sites it was instrumented at.
    let kept = tree.code.dir.as_ref().zip(digest).map(|(dir, digest)| {
        let digest = match (&instrumented, &plan) {
            (Some(_), Some(plan)) => {
                let mut at_sites = digest.to_vec();
                for (a, b) in &plan.sites {
                    at_sites.extend(a.to_le_bytes());
                    at_sites.extend(b.to_le_bytes());
                }
                temen_encode::digest256(&at_sites)
            }
            _ => digest,
        };
        (dir, digest)
    });
    let cm = compile_image(cc, code, at, interrupt, jit, fuel, kept)?;
    let image = (!jit).then(|| cm.share()).flatten().map(|code| {
        Arc::new(Image {
            code,
            results: m.funcs[entry as usize].results.clone(),
            fork: plan.filter(|_| instrumented.is_some()),
        })
    });
    Ok((cm, image))
}

/// Where an image's run starts: its entry, fresh (seeded with `init_mem`, snapshotting
/// `snapshot_cap` bytes), or re-entered as a fork twin over the window the fork duplicated.
pub(crate) enum Entry<'a> {
    Fresh {
        args: &'a [i64],
        init_mem: Option<&'a [u8]>,
        snapshot_cap: Option<usize>,
    },
    Twin {
        window: TwinWindow,
        args: &'a [i64],
    },
}

/// Whether `m` runs over the **locked** powerbox ([`CapCtx::Locked`]) — the one rule every JIT
/// entry decides the shape by. Its `call.cap`s can come from more than one vCPU at once: it spawns
/// threads or runs fibers (§12; waiting and notifying alone make no second caller, so a program
/// that only sleeps on a futex — nim's `nanosleep` — is single-threaded, and can fork). Or it has
/// a service point: the JIT's one serve loop runs over the locked cell, root or child (#2166). Or
/// its detached children can call it back (#744): it declares an impl-export and builds a detached
/// child's powerbox (a spawn, op 17, or `Module.unbound`, #2874), which may grant the child a live
/// offer into the root's cell.
pub(crate) fn locked(m: &Module) -> bool {
    m.funcs.iter().any(|f| f.uses_fibers_or_threads())
        || crate::has_service_point(m)
        || (!m.impl_exports.is_empty() && crate::builds_detached_children(m))
}

/// Run `f` over `host` in the shape a program's `call.cap`s need ([`CapCtx`]): a [`locked`]
/// program's powerbox is locked for the span of `f` and handed back after; any other program's is
/// the raw host.
///
/// # Safety
/// `host` is live, and touched by no one else during `f`.
pub(crate) unsafe fn with_cap_ctx<R>(
    host: &mut Host,
    locked: bool,
    f: impl FnOnce(CapCtx) -> R,
) -> R {
    if !locked {
        return f(CapCtx::Raw(host));
    }
    // #744 — a cell that knows itself, so a child can be granted a live offer back into it.
    let cell = std::mem::take(host).into_cell();
    let r = f(CapCtx::Locked(Arc::as_ptr(&cell)));
    *host = Host::from_cell(cell);
    r
}

/// The one JIT compile of an image over the powerbox `cc` names, in its shape: the unlocked
/// [`crate::cap_thunk`] over a raw `*mut Host` with the D45 fast path, or for a concurrent program
/// [`crate::cap_thunk_locked`] over the `Mutex<Host>` that serializes its vCPUs' calls. §14 module
/// children resolve their `Module` grant, and the §5 kill-path `interrupt` is polled when `Some`.
/// `kept` names the directory its code is kept in and the image's digest, when a cache keeps it.
///
/// An image that can drive the §22 `Jit` interface (`jit`, see [`drives_jit`]) gets the runtime its
/// grant hosts in a submitted unit: the fibers a unit's `cont.*` resolve against, and in the
/// concurrent shape the thread scheduler an installed unit's `thread.*` resolve against (its vCPUs
/// are concurrent callers). No other image does — none could use them, and they are run state the
/// code would then own (#1825).
///
/// # Safety
/// `cc`'s host is the live powerbox the code dispatches into (every instance of shared code passes
/// its own, in the same unlocked shape); `interrupt` (when `Some`) outlives the code.
pub(crate) unsafe fn compile_image(
    cc: CapCtx,
    module: &Module,
    entry: FuncIdx,
    interrupt: Option<&Arc<temen_jit::Interrupt>>,
    jit: bool,
    fuel: Option<*mut temen_jit::FuelCell>,
    kept: Option<(&temen_jit::CodeDir, [u8; 32])>,
) -> Result<CompiledModule, temen_jit::JitError> {
    // The fast fns and the raw resolver deref a `*mut Host`, not a `Mutex<Host>`.
    let (resolver, fast): (
        temen_jit::ModuleResolver,
        Option<temen_jit::FastCapResolver>,
    ) = match cc {
        CapCtx::Raw(_) => (module_resolver, Some(fast_cap_resolver)),
        CapCtx::Locked(_) => (module_resolver_locked, None),
    };
    let (fibers, threads) = cc.with_host(|h| (h.jit_hosts_fibers(), h.jit_hosts_threads()));
    let fibers = jit && fibers; // #3080 — [`hosts_fibers`] with the caller's `drives_jit`
    let mut cm = CompiledModule::compile_kept(
        kept,
        module,
        entry,
        cc.thunk(),
        cc.ptr(),
        temen_ir::default_reserved_log2(),
        Some(resolver),
        interrupt,
        fuel, // the cell the code charges when `Limits.fuel` bounds the run (`jit_run`)
        fast,
        cc.with_host(|h| crate::run_node(h)), // #2113 — what its vCPUs, fibers and processes charge
        CLI_JIT_TABLE_LOG2,
        fibers, // #3080 — stands up hosting over code lowered for it
    )?;
    if jit && threads && cc.is_locked() {
        cm.enable_thread_hosting()?;
    }
    Ok(cm)
}

/// The JIT run of an image's code `cm` over the powerbox `cc` names: register the live module for the
/// cap thunk's re-entries, arm the production §14 hooks, and run it. As a `process` of a tree, the
/// image also carries its [`ProcCtx`], rings the tree's bell from its personality's doors, and — when
/// it can fork — the fork hook that duplicates it.
///
/// # Safety
/// `cc`'s host is the live powerbox `cm` dispatches into, touched by no one else during the run but
/// through its lock.
pub(crate) unsafe fn run_image(
    cc: CapCtx,
    mut cm: CompiledModule,
    process: Option<&ProcCtx>,
    start: Entry<'_>,
) -> Result<JitRun, temen_jit::JitError> {
    if let Some(p) = process {
        cm.set_embedder_ctx(p as *const ProcCtx as *mut c_void);
        // Only a bare program forks (`ForkPlan::of`), and a bare program is single-threaded.
        let forks = p.image.as_ref().filter(|i| i.fork.is_some());
        if let (CapCtx::Raw(raw_host), Some(image)) = (cc, forks) {
            let tree = Arc::clone(&p.tree);
            let image = Arc::clone(image);
            let host = SendPtr(raw_host);
            cm.set_fork_hook(Some(Box::new(move |point: &ForkPoint<'_>| {
                // SAFETY: the hook runs on the forking process's own thread, between two entries
                // of its run, when nothing else touches its powerbox.
                tree.fork(unsafe { &mut *host.get() }, point, &image)
            })));
        }
    }
    let cm_ptr = &mut cm as *mut CompiledModule as usize;
    cc.with_host(|host| {
        if let Some(p) = process {
            host.set_wake_bell(p.tree.bell());
        }
        host.set_jit_native_ctx(cm_ptr);
        // §3.6 / #2166: register the module as the domain's serve context too — a serving module
        // need not hold a `Jit` grant (whose per-domain ctx the line above sets).
        host.set_serve_ctx(cm_ptr);
        // #2173 — the parks of the run's shared cells key into its hub.
        host.set_park_hub(cm.park_hub());
    });
    // CALLS.md 5c.1c — production granted-child hooks + the kill cell for thunk-blocked waits.
    cm.set_grant_child_hooks(Some(production_grant_hooks(cc)));
    cm.set_window_ready(Some(cc.window_ready()));
    // temen#2168 — a process's §14 children compile into its tree's code, kept with it by an
    // embedder that keeps that (#2145).
    if let Some(p) = process {
        cm.set_child_code(p.tree.code.children.clone());
    }
    let r = match start {
        Entry::Fresh {
            args,
            init_mem,
            snapshot_cap,
        } => CompiledModule::run_raw(&mut cm, args, init_mem, snapshot_cap),
        Entry::Twin { window, args } => CompiledModule::run_twin(&mut cm, window, args),
    };
    // The run's native contexts and kill-path cell die with it: a later run over this host must not
    // find them.
    cc.with_host(|host| {
        host.set_jit_native_ctx(0);
        host.set_serve_ctx(0);
        host.set_park_hub(0);
    });
    r.map(|(outcome, snapshot)| JitRun {
        outcome,
        backtrace: cm.last_trap_backtrace().to_vec(),
        trap_fiber: cm.last_trap_fiber(),
        snapshot,
    })
}

/// A raw pointer the fork hook carries to the thread it runs on (its own).
struct SendPtr(*mut Host);
// SAFETY: the pointee is the forking process's powerbox; the hook is called only on that process's
// own thread (see `run_image`).
unsafe impl Send for SendPtr {}
impl SendPtr {
    fn get(&self) -> *mut Host {
        self.0
    }
}

/// #1768/#1826 — the JIT's arm of the park decision (the interpreters' `decide`), made by the
/// `call.cap` thunk of a JIT process right after an op, over the transients the op left (`parks`,
/// [`Host::take_park_transients`], and `stdin_park`, [`Host::take_stdin_parked`]). `dispatch` is the
/// `(type_id, op)` the call handed the thunk ([`Inst::host_dispatch`]); `bell` is the tree's ring
/// count read *before* the op ran ([`bell_of`]), so an event between the op's look and the wait is
/// not slept through. Returns the park the caller waits out, with every lock the process's other
/// vCPUs need released, before it runs the op again ([`crate::HostParkReq::park`]).
///
/// * a pipe **wake** (a write, or the last close of an end) rings the tree: a process blocked on
///   the other end may proceed.
/// * a pipe **park** (a read of an empty pipe, or a write to a full one, with the other end open)
///   waits for the bell ([`tree_park`]) where [`temen_jit::park_here`] answers `Thread`: the other
///   end may be another process's. A fiber parks alone and re-checks its pipe each time it is
///   resumed, as outside a tree (#1952). Below a guarded call's floor (`Refused`) the park fails
///   closed, `ThreadFault`, as every refused park does.
/// * #3158 — the gates below (`execve`, `fork`, `posix_spawn` of self) ask whether the call is the
///   vCPU's root computation ([`temen_jit::at_root`]: no fiber on the stack, running or with a guarded
///   call nested in its frames); the parks ask only how to park.
/// * `execve` — admit and build the image through the one rule every engine shares
///   ([`Host::exec_image`]); admitted, park it and unwind the whole run
///   ([`temen_jit::HOST_UNWIND_CODE`]) — an image-replace never returns to its caller, so the
///   caller's native stack is simply discarded (FORK.md §9.4). Refused: `-EINVAL`, nothing changed.
///   A program that spawns threads answers `-ENOSYS`, as it did before it ran as a process: its
///   exec is not served on this tier.
/// * `fork` — on the process's root computation, at one of its image's fork sites
///   ([`ForkPlan::is_site`]), start the unwind ([`begin_fork_unwind`]): the call's trailing poll
///   unwinds the caller into its shadow stack, and the run hands the frozen window to the fork hook.
///   In a fiber, `-EAGAIN`, as the oracle refuses a non-bare fork; anywhere else the JIT cannot unwind
///   to (an image with no fork plan, a host frame or a barrier below the call), `-ENOSYS` — fork
///   unavailable here.
/// * `posix_spawn` — start the process the op staged ([`Tree::spawn`]); the call completes with its
///   pid.
/// * a blocking `waitpid` — where no fiber can park, wait for the bell ([`tree_park`]) and run the op
///   again, which reaps a child that exited or waits on. In a fiber the op's `-ECHILD` stands, as on
///   the interpreters.
/// * anything else — a blocking stdin read — parks as it would outside a tree
///   ([`crate::host_park`]).
///
/// `window` is the call's view of the guest window — the one its op read and wrote through —
/// `mem_base` its base, and `(mapped, reserved)` its backed prefix and reservation.
///
/// # Safety
/// The [`crate::cap_thunk`] contract for `results`/`vm`, over a host armed for caller
/// requests.
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn serve_request(
    host: &mut Host,
    mut parks: ParkTransients,
    stdin_park: bool,
    dispatch: (u32, u32),
    window: Option<&mut dyn GuestMem>,
    mem_base: *mut u8,
    (mapped, reserved): (u64, u64),
    results: *mut i64,
    n_results: u64,
    vm: &VmCtx,
    bell: u64,
) -> Option<HostParkReq> {
    let answer = |v: i64| {
        if n_results != 0 {
            *results = v;
        }
    };
    let proc = proc_of(vm)?;
    if parks.wake_readers.is_some() || parks.wake_writers.is_some() {
        proc.tree.ring();
    }
    // #3158 — two questions. The process-tree gates (`exec`, `fork`, `spawn` of self) ask whether the
    // code is the root computation: no fiber on this vCPU's stack, so not code a fiber's
    // `Jit.invoke` runs either. The tree's parks ask how the park may be made (`park_here`): an OS
    // vCPU's blocks its thread on the tree's bell, which another process's write rings; a fiber's
    // parks alone (`host_park`); a pool task's code below a guarded call's yield floor, a serve
    // handler's shell included (its context is its serving vCPU's, the process's), fails closed,
    // since blocking the worker's thread on the bell could starve what would ring it.
    let root = temen_jit::at_root();
    let how = temen_jit::park_here();
    let tree_parks = parks.read_park.is_some()
        || parks.write_park.is_some()
        || matches!(
            parks.request,
            Some(ParkEvent::TaskExit(_) | ParkEvent::TaskExitAny)
        );
    if tree_parks && how == temen_jit::ParkHere::Refused {
        vm.raise(temen_jit::TrapKind::ThreadFault as i64);
        return None;
    }
    let parks_the_thread = how == temen_jit::ParkHere::Thread;
    if parks_the_thread && (parks.read_park.is_some() || parks.write_park.is_some()) {
        return tree_park(host, bell, vm, answer);
    }
    match parks.request.take() {
        Some(ParkEvent::ExecSelf { cmd }) => {
            // The JIT's own gates — the interpreters' `durable` + clean-root checks: a durable
            // domain's subtree must stay snapshottable, and a fiber is not the process's image to
            // replace. A threaded program's exec is not served here (see above).
            let admitted = if proc.threads {
                Err(ENOSYS)
            } else if host.is_durable() || !root {
                Err(EINVAL)
            } else {
                host.exec_module(cmd)
                    .and_then(|m| host.exec_image(&m, &[], 0, 0, reserved))
            };
            match admitted {
                Ok(img) => {
                    // The old image's pipe ends went with it.
                    if !img.zeroed_pipes.0.is_empty() || !img.zeroed_pipes.1.is_empty() {
                        proc.tree.ring();
                    }
                    host.stash_exec_image(img);
                    vm.raise(temen_jit::HOST_UNWIND_CODE as i64);
                }
                Err(e) => answer(e),
            }
            None
        }
        Some(ParkEvent::ForkSelf) => {
            if !root {
                answer(EAGAIN);
            } else if !proc.fork().is_some_and(|plan| {
                plan.is_site(dispatch)
                    && !temen_jit::reentered()
                    && !in_signal_handler(vm)
                    && window.is_some_and(|w| begin_fork_unwind(w, plan.arena))
            }) {
                answer(ENOSYS);
            }
            None
        }
        // As on the interpreters: a fiber, or a source that staged nothing, keeps the op's
        // placeholder. Nothing of the caller is copied, so nothing unwinds.
        Some(ParkEvent::SpawnSelf { cmd }) => {
            if let Some(plan) = parks.spawn.take().filter(|_| root) {
                answer(proc.tree.spawn(host, cmd, plan, (mapped, reserved)));
            }
            None
        }
        Some(ParkEvent::TaskExit(_) | ParkEvent::TaskExitAny) if parks_the_thread => {
            tree_park(host, bell, vm, answer)
        }
        _ => crate::host_park(host, &parks, stdin_park, mem_base, results, n_results, vm),
    }
}

/// The park that waits for the tree's bell to ring past `bell` ([`wait_for_bell`]) — or, when a
/// deliverable signal is pending in a run that delivers signals, none: the op completes `-EINTR`,
/// as on the interpreters, and the handler takes it. A run that delivers none (every process run
/// today: the #932 delivery is armed only by the one-shot entry) would find the same signal still
/// pending on every retry, so it waits on.
///
/// # Safety
/// As [`serve_request`].
unsafe fn tree_park(
    host: &Host,
    bell: u64,
    vm: &VmCtx,
    answer: impl Fn(i64),
) -> Option<HostParkReq> {
    if delivers_signals(vm) && host.wait_interrupted() {
        answer(EINTR);
        return None;
    }
    Some(HostParkReq::Tree { bell })
}

/// Wait out a [`tree_park`]: wait for the tree's bell to ring past `bell` and return `true`, so the
/// op runs again (invariant 7: the rewound park) and either proceeds or parks anew. A kill-path store
/// (a deadline, the tree's teardown) ends the wait with the kill trap; any end of the process's
/// domain — a sibling vCPU's trap or `exit`, its teardown — ends it with that end (#2499). Takes no
/// lock the process's other vCPUs need.
///
/// # Safety
/// `vm` is the live context of a JIT process's thunk call.
pub(crate) unsafe fn wait_for_bell(vm: &VmCtx, bell: u64) -> bool {
    let Some(proc) = proc_of(vm) else {
        return false;
    };
    // #2757 — a kill of the run or the end of this process's domain rings the bell for this wait.
    let tree = Arc::downgrade(&proc.tree);
    let _woken = temen_jit::wake_on_run_event(
        vm,
        Box::new(move || {
            if let Some(t) = tree.upgrade() {
                t.ring();
            }
        }),
    );
    proc.tree.wait(bell, || vm.ended().is_some());
    if blocked_wait_interrupted(vm.epoch as usize, vm) {
        vm.raise(TrapKind::OutOfFuel as i64);
        return false;
    }
    true
}

/// Start the root context's unwind for a fork: set the arena's freeze word, which the call's
/// trailing poll reads. Only from an **empty** shadow stack — its SP word reads its frame base. The
/// leaf frame must land there, where the fork injects the reply ([`ShadowArena::leaf_reply`]); and a
/// barrier below the call holds it occupied ([`temen_durable::BARRIER_SP`]) when a `call.dyn`
/// reached the fork through an index the program never took, whose uninstrumented frame the unwind
/// could not resume. Read and written as a host op reads the guest's memory: a control word the guest
/// unmapped refuses the fork rather than faulting the host.
fn begin_fork_unwind(window: &mut dyn GuestMem, arena: ShadowArena) -> bool {
    let empty = window
        .read_bytes(arena.region_base(0), 8)
        .and_then(|b| <[u8; 8]>::try_from(b.as_slice()).ok())
        .is_some_and(|b| u64::from_le_bytes(b) == arena.frame_base(0));
    empty
        && arena.freeze_word().is_some_and(|at| {
            window
                .write_bytes(at, &STATE_UNWINDING.to_le_bytes())
                .is_some()
        })
}

/// Whether the run delivers #932 async signals (its compile armed the delivery check).
unsafe fn delivers_signals(vm: &VmCtx) -> bool {
    !vm.sig_armed.is_null()
}

/// Whether the call is inside a #932 injected signal handler — a frame the JIT's safepoint pushed,
/// which no durable unwind can save. (A process run arms no signal delivery today, so this is the
/// gate's statement of its precondition rather than a live case.)
unsafe fn in_signal_handler(vm: &VmCtx) -> bool {
    delivers_signals(vm) && (*(vm.sig_ctx as *const JitSigDelivery)).depth.get() != 0
}

/// The tree's bell count for a thunk call of a JIT process, read before its op (see
/// [`serve_request`]); `0` outside one.
///
/// # Safety
/// As [`serve_request`].
pub(crate) unsafe fn bell_of(vm: &VmCtx) -> u64 {
    proc_of(vm).map_or(0, |p| p.tree.rings.load(Ordering::SeqCst))
}

/// A process's outcome as the interpreters' result, for its reap status and trap record.
fn interp_result(
    r: &Result<JitRun, temen_jit::JitError>,
    results: &[ValType],
) -> Result<Vec<Value>, Trap> {
    match r {
        Ok(run) => match &run.outcome {
            JitOutcome::Returned(s) => Ok(results
                .iter()
                .zip(s)
                .map(|(t, &v)| crate::typed(*t, v))
                .collect()),
            JitOutcome::Exited(code) => Err(Trap::Exit(*code)),
            JitOutcome::Trapped(kind) => Err(trap_of(*kind)),
            JitOutcome::HostUnwound => Err(Trap::Malformed),
        },
        Err(_) => Err(Trap::Malformed),
    }
}

/// The interpreters' [`Trap`] for a JIT trap kind: the same trap wire code (#1735).
pub(crate) fn trap_of(kind: TrapKind) -> Trap {
    Trap::from_code(kind.code()).expect("every trap kind is a trap")
}

/// Run `m`'s `func` as the root of a process tree — process 1 over the embedder's `host` — then end
/// the tree with it. Returns the root's last run and the result types of the entry that produced it
/// (an exec'd command's, not the caller's). The embedder's `host` stays the powerbox it granted: an
/// image-replace swaps the running image's powerbox, not the caller's. The tree compiles into `code`
/// when the embedder keeps one (#2145). Each of its processes charges a fuel cell of its own that
/// draws from `fuel`, the run's chain when the run is metered.
///
/// # Safety
/// `host` is live and exclusively the run's; `interrupt` (when `Some`) outlives the call.
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn run_root(
    m: &Module,
    func: FuncIdx,
    slots: &[i64],
    host: &mut Host,
    interrupt: Option<&Arc<temen_jit::Interrupt>>,
    init_mem: Option<&[u8]>,
    snapshot_cap: Option<usize>,
    fuel: Option<Arc<dyn temen_jit::BudgetNode>>,
    code: Option<&JitCodeCache>,
) -> (Result<JitRun, temen_jit::JitError>, Vec<ValType>) {
    let tree = Tree::new(interrupt, fuel, code);
    let start = Start::Fresh {
        program: Program::Embedder(m),
        entry: func,
        args: slots.to_vec(),
        init_mem: init_mem.map(<[u8]>::to_vec),
    };
    let (r, results, _) = run_process(&tree, ROOT_PID, host, start, snapshot_cap);
    tree.teardown();
    (r, results)
}
