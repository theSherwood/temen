//! `temen-run` — the **embedding runtime**: instantiate a verified module with the MVP powerbox
//! (§3e) and run it on the Cranelift JIT, returning its outcome and the bytes it wrote.
//!
//! This is the single, reusable host glue — the `call.cap` trampoline ([`cap_thunk`]) plus the
//! powerbox grant ([`run_powerbox`]) — that was previously copy-pasted across the JIT test
//! harnesses (`c_frontend.rs`, `jit_diff.rs`). The `temen-run` **CLI** is a thin wrapper over it.
//!
//! It is *not* escape-TCB: the verifier (run before this) is what makes a module safe to run;
//! this crate only wires the host capabilities a guest is granted. A guest that traps
//! (out-of-window fault, `unreachable`, …) is **detect-and-killed** (§5) — surfaced here as an
//! `Err`, never undefined behaviour in the host.
//!
//! **Cost note for embedders:** the convenience entry [`Instance::call`] runs the guest on the
//! **three-backend differential** (tree-walk + bytecode + JIT in lockstep) so a divergence is caught
//! — it costs ~3× a single run. A production embedder that doesn't need the cross-check should call
//! [`Instance::run`]`(Backend::Jit, …)` (or [`Session`] for a cap-using export) to pay for one
//! backend only.

// Front-door re-exports (#918): the common embedder builds a runnable module from text or bytes and
// runs it through this one crate — `parse_module` (text → IR), `decode_module` (bytes → IR), then
// `verify_module` before instantiating. Re-exported here so `temen-run` is the single dependency an
// embedder needs.
pub use temen_encode::decode_module;
pub use temen_text::parse_module;
pub use temen_verify::verify_module;

use core::ffi::c_void;

use std::collections::{BTreeMap, HashMap};
use std::sync::{Arc, Mutex};
use temen_interp::{
    cap_id, host_page_size, run_capture_reserved_with_host, run_with_host, run_with_host_fast,
    CallerHost, CapPageMap, GuestMem, Host, HostProc, HostProcGrant, LiveTarget, NodeRef,
    ProcHandler, RegionBacking, Reply, RootWindow, StreamRole, Trap, UnlockedCall,
};
// `SharedBacking` is implemented by the per-OS shared-mapping backing (unix `ShmBacking`, windows
// `WinShmBacking`) the JIT aliases into the window for §13.
#[cfg(any(unix, windows))]
use temen_interp::SharedBacking;
use temen_ir::errno::{EAGAIN, EEXIST, EFAULT, EINVAL, ENOMEM, ENOSPC};
/// D37 — the dead-callee errno: what a call through a live offer answers when its callee's serve
/// loop is gone with the call unserved (death is revocation).
const CAP_REVOKED: i64 = -9;
use temen_ir::{FuncIdx, FuncType, Module, ValType};

// Re-export the value type so embedders (and the CLI) need not also depend on `temen-interp`.
pub use temen_interp::Value;
// Re-export the mem-hook instrumentation stats so [`Instance::mem_hook_stats`] consumers need not
// also depend on `temen-opt`.
pub use temen_opt::instrument::MemHookStats;
mod descriptors;
pub use descriptors::raise_descriptor_limit;
use descriptors::Descriptor;
pub mod exec;
pub mod fs;
mod held;
mod jit_proc;
// #2958: a JIT program's vCPUs as executor 2's tasks.
pub mod jit_kernel;
pub use jit_proc::JitCodeCache;
pub mod posix;
mod runtime_bridge;
pub use held::hold;
#[doc(hidden)]
pub use runtime_bridge::{external_proc_adapter_calls, runtime_cutover_count};
use temen_jit::{CompiledModule, JitFrameLoc, JitOutcome, Parks, TrapKind};
pub use temen_peval::{SpecArg, SpecConfig};

/// Render a JIT trap-time backtrace (§5 W3) for a kill message — `\n    #i file:line:col in <name>`
/// per frame, innermost first, where `<name>` is the `-g` function name or the synthesized `fn{N}`.
/// Empty string when there are no frames (the module carried no `-g`), so the kill message is
/// byte-identical to before in that case.
fn format_backtrace(frames: &[JitFrameLoc]) -> String {
    if frames.is_empty() {
        return String::new();
    }
    let mut s = String::from("\n  backtrace (innermost first):");
    for (i, f) in frames.iter().enumerate() {
        let name = f
            .func_name
            .clone()
            .unwrap_or_else(|| format!("fn{}", f.func));
        s.push_str(&format!(
            "\n    #{i} {}:{}:{} in {name}",
            f.file, f.line, f.col
        ));
    }
    s
}

/// Options for the CLI `--specialize` path — the §20c first Futamura projection driven from the
/// command line.
#[derive(Clone, Debug, Default)]
pub struct SpecializeOpts {
    /// Which function to specialize (the residual's entry, index 0). Default `0`.
    pub func: u32,
    /// Per-parameter binding (a static constant or `Dynamic`), in parameter order.
    pub args: Vec<SpecArg>,
    /// Window ranges `[lo, hi)` the caller promises are constant at specialization time.
    pub const_regions: Vec<(u64, u64)>,
    /// A private, zero-initialized rename region (the interpreter's value-stack / locals) to lift
    /// into SSA and elide (Stage 2).
    pub rename: Option<(u64, u64)>,
    /// Promise the rename region is private (lets a dynamic-address heap coexist with it).
    pub rename_private: bool,
    /// Run the generic cleanup optimizer (fold / DCE / block-merge) on the residual.
    pub optimize: bool,
    /// Outline calls into shared residual functions instead of inlining them (a multi-function
    /// residual). Bounds code growth and specializes dynamic-depth recursion; requires no rename
    /// region (see [`temen_peval::SpecConfig::outline_calls`]).
    pub outline: bool,
    /// Selective outlining: inline the leaves/structure and outline **only** unbounded-recursion
    /// back-edges — a tight recursive residual rather than one function per call site (see
    /// [`temen_peval::SpecConfig::selective_outline`]). Requires no rename region.
    pub selective_outline: bool,
}

/// Specialize `module`'s entry against `opts` and re-verify the residual. The specializer is
/// untrusted-for-escape (§20c) like any frontend output, so [`temen_verify::verify_module`] is the
/// gate: a specializer bug is a clean verify error here, never an escape. Returns the residual — a
/// single function (index 0) whose parameters are the dynamic args, in order.
pub fn specialize_module(module: &Module, opts: &SpecializeOpts) -> Result<Module, String> {
    let nparams = module
        .funcs
        .get(opts.func as usize)
        .ok_or(format!(
            "func {} is out of range ({} functions)",
            opts.func,
            module.funcs.len()
        ))?
        .params
        .len();
    if opts.args.len() > nparams {
        return Err(format!(
            "{} argument binding(s) given for a {nparams}-parameter function",
            opts.args.len()
        ));
    }
    // Parameters without an explicit binding default to dynamic.
    let mut args = opts.args.clone();
    args.resize(nparams, SpecArg::Dynamic);

    let cfg = SpecConfig {
        rename: opts.rename,
        const_regions: opts.const_regions.clone(),
        rename_is_private: opts.rename_private,
        outline_calls: opts.outline,
        selective_outline: opts.selective_outline,
        ..SpecConfig::default()
    };
    let residual = temen_peval::specialize_with_config(module, opts.func, &args, &cfg)
        .map_err(|e| format!("specialization failed: {e:?}"))?;
    temen_verify::verify_module(&residual)
        .map_err(|e| format!("specialized residual failed re-verification: {e:?}"))?;
    if !opts.optimize {
        return Ok(residual);
    }
    let opt = temen_opt::optimize_module(&residual);
    temen_verify::verify_module(&opt)
        .map_err(|e| format!("optimized residual failed re-verification: {e:?}"))?;
    Ok(opt)
}

/// Default `call.dyn` table reservation for the CLI powerbox (`2^10` = 1024 slots) so a
/// guest using the `Jit` capability can `install` units (DESIGN.md §22). Embedders pick their
/// own via [`grant_jit`] + the compile `table_reserve_log2`.
const CLI_JIT_TABLE_LOG2: u8 = 10;

/// The host trampoline bridging the JIT's [`temen_jit::CapThunk`] ABI (§9) to the reference
/// [`Host`]'s capability dispatch — the host code a real embedder supplies. One shared copy. The
/// powerbox (`vm.cap_ctx`, a live `*mut Host`) and the window are the calling context's (#2534);
/// the arguments and result slots are the call's buffer ([`temen_jit::cap_slots`]).
///
/// # Safety
/// Honours the `CapThunk` contract. `vm` is the calling instance's live [`temen_jit::VmCtx`], as
/// compiled code passes it — a park and a punted call's wait read the instance through it. A host
/// trap is raised on it as its wire code ([`Trap::code`], [`temen_ir::trap_code`]); a call that
/// succeeds leaves it alone, since it may already hold the domain's end, raised by a sibling vCPU
/// during the call (#2499).
pub unsafe extern "C" fn cap_thunk(
    vm: &temen_jit::VmCtx,
    buf: *mut i64,
    counts: u64,
    type_id: u32,
    op: u32,
    handle: i32,
) {
    let (call_args, call_results) = temen_jit::cap_slots(buf, counts);
    let (args, n_args) = (call_args.as_ptr(), call_args.len() as u64);
    let (results, n_results) = (call_results.as_mut_ptr(), call_results.len() as u64);
    let ctx = vm.cap_ctx;
    let w = vm.window();
    let (mem_base, mem_size, mem_reserved) = (w.base, w.mapped, w.reserved);
    // #1166: this thunk takes the `Host` as a raw `&mut`, so it serves one caller at a time. A call
    // from a `thread.spawn`ed vCPU means the guest is concurrent, and a concurrent guest runs
    // [`cap_thunk_locked`] (`jit_cap_run` picks it on `uses_concurrency`). Refuse rather than race the
    // `Host`: six workers entering here at once raced its lazily built page map (#1166).
    if temen_jit::on_spawned_vcpu() {
        vm.raise(TrapKind::ThreadFault as i64);
        return;
    }
    // F3 (FIBER_PARK.md), #2047 — a punt parks its caller, never the run: route through the
    // pending face so the dispatch can punt to the pool, then wait for the completion as a park
    // ([`cap_wait`]). A fiber parks alone (the §3.6 slice-5a contract, completion form). A vCPU
    // waits outside the run with its lane given back, while the run's children run — the call may
    // wait on the world, or on what a child does. Gated on the oracle's predicate: exactly one
    // result slot (the wake delivers a punted job's one scalar) and a non-durable run (the freeze
    // driver has no cap-park re-derivation). Sync ops never pay: nothing is minted unless a handler
    // punts. Either face, a would-block op parks the calling fiber and runs again (#1826, #1952).
    // #2495 — nor under a recording host: this engine tapes no host-answered call's delivered
    // value, so one declines there before its embedder sees it (a pool job runs inline under a
    // tape on either face).
    let host = &*(ctx as *mut Host);
    let pending_face = n_results == 1 && !host.is_durable() && !host.records_caps();
    loop {
        let (mut pending_id, mut park, mut live) = (None, None, None);
        cap_thunk_impl(
            ctx,
            mem_base,
            mem_size,
            mem_reserved,
            type_id,
            op,
            handle,
            args,
            n_args,
            results,
            n_results,
            vm,
            pending_face.then_some(&mut pending_id),
            None, // one caller at a time: an unlocked procedure runs inline
            &mut park,
            &mut live,
        );
        // CALLS.md 5c.1b — the caller side of the JIT parked transport (§10.2 arm 5): a call through
        // a minted live-impl, which the dispatch handed back, enqueues on the callee child's shared
        // cell and **thread-blocks** on the reply.
        if let Some(target) = live {
            let host = &mut *(ctx as *mut Host);
            let fast = host.handoff();
            let out = result_slots(results, n_results);
            live_impl_call(
                &mut CallerHost::Owned(host),
                &target,
                fast,
                call_args,
                out,
                vm,
            );
            return;
        }
        if let Some(id) = pending_id {
            let comps = (*(ctx as *mut Host)).completions();
            let r = cap_wait(&comps, id, temen_jit::park_here(), vm);
            if vm.ended().is_none() {
                *results = r;
            }
            return;
        }
        if !park.is_some_and(|p| p.park(vm)) {
            return;
        }
    }
}

/// A would-block op on a JIT run: what its caller parks on, with every lock the run's other vCPUs
/// need released, before running the op again (invariant 7: the rewound park). The op's placeholder
/// results are already written.
pub(crate) enum HostParkReq {
    /// #1826 — outside a process tree: a pipe read of an empty FIFO with writers open, a pipe write
    /// to a full one with readers open, or a blocking stdin read with no input, parked through the
    /// run's futex hub ([`temen_jit::park_host_call`]).
    Hub {
        /// The pipe end the op is waiting on, or `None` for stdin, which nothing can feed during a
        /// JIT run (the embedder's `push_stdin` needs the `Host` the run holds).
        probe: Option<temen_interp::PipeProbe>,
        /// Where a durable run's park watches for a freeze; `None` where none can land.
        freeze: Option<temen_jit::FreezeWatch>,
    },
    /// #1768 — in a process tree: a pipe park or a blocking `wait4`, which another process may end,
    /// so it waits for the tree's bell to ring past `bell`, the count read before the op looked
    /// ([`jit_proc::wait_for_bell`]).
    Tree { bell: u64 },
    /// #2958 slice 5 — on a kernel vCPU: what the call left its task to do, which the kernel's rules
    /// carry out as an interpreted op's ([`jit_kernel::park_call`]): a pipe or stdin park, rewound,
    /// or a region post's wake, after which the call is done.
    Kernel(temen_interp::bytecode::CallPark),
}

impl HostParkReq {
    /// The stdin park's key: past every pipe's global id (a `u32`). A shared cell's bell keys its
    /// parks above both ([`bell_key`]).
    const STDIN: u64 = u64::MAX;

    /// Park; `true` when the op must run again. A freeze leaves the placeholder answer for the trailing
    /// poll to unwind past, and a park no live vCPU could end is the oracle's deadlock, `ThreadFault`.
    ///
    /// # Safety
    /// `vm` is the live call's context; the caller holds no lock the run's other vCPUs need.
    unsafe fn park(self, vm: &temen_jit::VmCtx) -> bool {
        let (probe, freeze) = match self {
            HostParkReq::Tree { bell } => return jit_proc::wait_for_bell(vm, bell),
            HostParkReq::Hub { probe, freeze } => (probe, freeze),
            HostParkReq::Kernel(park) => {
                // A rewound park runs the op again once its task can run; a wake is the op's last act.
                let rewound = !matches!(park, temen_interp::bytecode::CallPark::Done(_));
                // SAFETY: `vm` is the live call's context and the caller holds no lock (this
                // function's contract), on the cap thunk's own thread.
                return unsafe { jit_kernel::park_call(vm, park) }.is_some()
                    && rewound
                    && vm.ended().is_none();
            }
        };
        let key = probe.as_ref().map_or(Self::STDIN, |p| p.gid() as u64);
        let still_parked = || probe.as_ref().is_none_or(|p| !p.ready());
        match temen_jit::park_host_call(vm, freeze, key, Parks::Fiber, None, still_parked) {
            temen_jit::HostPark::Woken => true,
            temen_jit::HostPark::Frozen | temen_jit::HostPark::Ended => false,
            temen_jit::HostPark::Deadlock => {
                vm.raise(TrapKind::ThreadFault as i64);
                false
            }
        }
    }
}

/// F3, #2047 — wait for punted call `id`'s completion as a park, as `how` says. A fiber parks alone
/// ([`fiber_cap_wait`]); a vCPU waits outside the run with its lane given back
/// ([`temen_jit::wait_outside`]). #3158 — a pool task's code below a guarded call's yield floor
/// fails closed (`ThreadFault`): it can park neither a fiber of its own nor the task, and blocking
/// the worker's thread could starve the guest progress the answer may wait on (a punted job can
/// wait on another vCPU or a child of the run). A run that ends meanwhile leaves the answer
/// unclaimed and the trap cell set, so the caller writes no result.
///
/// # Safety
/// `vm` is the live call's context; with [`temen_jit::ParkHere::Fiber`], the call runs in a live
/// fiber ([`fiber_cap_wait`]'s contract). The caller holds no lock the run's other vCPUs need.
unsafe fn cap_wait(
    comps: &std::sync::Arc<temen_interp::Completions>,
    id: u64,
    how: temen_jit::ParkHere,
    vm: &temen_jit::VmCtx,
) -> i64 {
    // #2958 slice 5 — a kernel vCPU's task parks on the call through its rules, which deliver the
    // answer; a run that ends meanwhile leaves it unclaimed, as here.
    if vm.on_kernel() {
        let park = temen_interp::bytecode::CallPark::CapPending(id);
        // SAFETY: `vm` is the live call's context and the caller holds no lock (this function's
        // contract), on the cap thunk's own thread.
        return unsafe { jit_kernel::park_call(vm, park) }.map_or(0, |[r, _]| r);
    }
    match how {
        temen_jit::ParkHere::Fiber => return fiber_cap_wait(comps, id, vm),
        temen_jit::ParkHere::Thread => {}
        // A host-answered call is withdrawn, as a declined one is: its completer answers nothing
        // and it stops counting in flight. A pool job's answer stays unclaimed for the sweep, as at
        // a run's end.
        temen_jit::ParkHere::Refused => {
            comps.withdraw(id);
            vm.raise(TrapKind::ThreadFault as i64);
            return 0;
        }
    }
    let roused = std::sync::Arc::clone(comps);
    temen_jit::wait_outside(vm, Box::new(move || roused.rouse()), |stop| {
        comps.wait_until(id, stop)
    })
    .unwrap_or(0)
}

/// F3 (FIBER_PARK.md) — the fiber-park completion wait: register the fiber's cell (an answer
/// that raced the park fills it at once), then park-poll: each `cont.resume` of this fiber
/// re-enters here once, checks the cell, and re-parks (`FIBER_PARKED` to the resumer) until the
/// call has answered, each call's answer as it comes (#2477). Parking before the first check gives the one
/// transient `FIBER_PARKED` even on an insta-ready completion, matching the oracle's
/// register-then-recheck. A trap raised meanwhile (teardown) abandons the wait — the result
/// stays unclaimed for the sweep and the caller's trailing guards unwind before the guest
/// could observe the placeholder scalar.
///
/// # Safety
/// Same fiber-context contract as [`temen_jit::fiber_park_outside`]; `vm` is the live trap
/// cell.
unsafe fn fiber_cap_wait(
    comps: &std::sync::Arc<temen_interp::Completions>,
    id: u64,
    vm: &temen_jit::VmCtx,
) -> i64 {
    let cell = comps.fiber_register(id);
    // #2424 — a §14 child's task parked here is re-offered as soon as its answer is in. The hook is
    // installed before the park: an answer posted after it rings it while the task still runs, and
    // the wake it latches re-offers the task once it parks. An answer posted before the hook rang
    // nothing, and nothing polls a parked task (#2757), so ring it here: `fiber_register` took that
    // answer out of the store, or `complete` filled this cell before it read the hook.
    if let Some(wake) = temen_jit::outside_waker(vm) {
        comps.set_notify(Some(std::sync::Arc::clone(&wake)));
        if cell.ready() {
            wake();
        }
    }
    loop {
        temen_jit::fiber_park_outside();
        if let Some(r) = cell.take() {
            return r;
        }
        if vm.ended().is_some() {
            comps.fiber_deregister(id);
            return 0;
        }
    }
}

// ---- #932: JIT async signal delivery bridge ---------------------------------------------------
//
// The JIT (`temen-jit`) polls a host `armed` flag at its safepoints and, when set, calls out here to
// decide + finish a delivery. The DECISION (nesting bound + `take_deliverable`) and the RETURN
// bookkeeping (`handler_returned`) live in the shared `temen_interp::SignalSource`, so JIT delivery is
// byte-identical to the interpreter's per-op redirect under the differential oracle (DESIGN.md §18);
// the JIT supplies only the redirect *codegen*. This lives in `temen-run` (not the
// `#![forbid(unsafe_code)]` interp crate) because the thunks dereference the raw delivery ctx the
// calling context names (`VmCtx::sig_ctx`, #2534) — the same reason `cap_thunk` lives here.

/// #932 — the host-side **delivery context** for a JIT run's async signals: the `Host::sig_armed`
/// flag the JIT polls, the installed personality it consults, and the live injected-handler `depth`
/// (the JIT's analogue of the tree-walker's `VCpu::sig_handler_stack.len()`). Build it from a granted
/// host with [`jit_sig_delivery`], hand its address + [`jit_sig_take`]/[`jit_sig_return`] to the JIT
/// as a [`temen_jit::SignalArm`], and keep it alive for the whole run (its address is baked into the
/// compiled code). Single-threaded per run — the thunks fire synchronously from the running vCPU's
/// safepoint — so a `Cell` depth needs no atomics.
pub struct JitSigDelivery {
    armed: Arc<std::sync::atomic::AtomicBool>,
    source: Arc<dyn temen_interp::SignalSource + Send + Sync>,
    depth: std::cell::Cell<usize>,
}

impl JitSigDelivery {
    /// The address of the `AtomicBool` "a signal is armed" flag ([`Host::sig_armed`]) the JIT polls at
    /// each safepoint. Stable for the delivery's life (the `Arc` keeps the cell pinned).
    pub fn armed_ptr(&self) -> *const std::sync::atomic::AtomicBool {
        Arc::as_ptr(&self.armed)
    }
}

/// #932 — build the JIT async-signal delivery context for `host`, or `None` when no `SignalSource` is
/// installed (a poll-only run — the JIT emits no signal check). Call **after** the personality is
/// granted (which installs the source) and before the run.
pub fn jit_sig_delivery(host: &Host) -> Option<Box<JitSigDelivery>> {
    host.signal_arm_pair().map(|(armed, source)| {
        Box::new(JitSigDelivery {
            armed,
            source,
            depth: std::cell::Cell::new(0),
        })
    })
}

/// #932 — the JIT **delivery-decision** thunk (the analogue of the interpreter's per-op redirect):
/// gate on the nesting bound, then consume one deliverable signal via `take_deliverable`. On success
/// write `(handler_funcref, signum, handler_sp)` into `out[0..3]` and return `1`; otherwise `0`. The
/// consume + mask handling live in the shared `SignalSource`, so block-during-handler / `sa_mask` /
/// `SA_RESTART` come out identical to the interpreter.
///
/// # Safety
/// `vm.sig_ctx` must be a live `*mut JitSigDelivery` for the call; `out` must point at 3 writable
/// `i64` slots.
pub unsafe extern "C" fn jit_sig_take(vm: &temen_jit::VmCtx, out: *mut i64) -> i32 {
    let d = &*(vm.sig_ctx as *const JitSigDelivery);
    if d.depth.get() >= temen_interp::MAX_SIG_HANDLER_NEST {
        return 0; // nesting bound reached — hold (interp: `sig_handler_stack.len() < MAX_SIG_HANDLER_NEST`)
    }
    match d.source.take_deliverable() {
        Some((fref, signum, sp)) => {
            *out.add(0) = fref as i64;
            *out.add(1) = signum as i64;
            *out.add(2) = sp as i64;
            d.depth.set(d.depth.get() + 1);
            1
        }
        None => 0,
    }
}

/// #932 — the JIT **handler-return** thunk (the analogue of the interpreter's handler-frame pop): pop
/// the nesting count and fire `handler_returned` so the source restores the block-during-handler mask
/// (and re-arms any signal that unblocking exposes). Called right after the guest handler's dispatched
/// call returns on the JIT.
///
/// # Safety
/// `vm.sig_ctx` must be a live `*mut JitSigDelivery` for the call.
pub unsafe extern "C" fn jit_sig_return(vm: &temen_jit::VmCtx) {
    let d = &*(vm.sig_ctx as *const JitSigDelivery);
    d.depth.set(d.depth.get().saturating_sub(1));
    d.source.handler_returned();
}

/// The shared [`cap_thunk`] body. `pending` is the §12 parking out-param: `Some` only from
/// [`cap_thunk_locked`]'s generic tail, where a punted offloadable dispatch must not run (or
/// wait) under the domain lock — the caller takes the completion id, releases the lock, and
/// waits on [`Host::completions`]. `unlocked` (#2645) is the same for an unlocked host procedure:
/// the caller takes the call, releases the lock, and runs it ([`Host::cap_dispatch_slots_deferring`]).
/// `live` (#2847) is a call through a live-callee offer, which the dispatch hands back: each thunk
/// makes it as its caller can, the locked one with the domain lock released.
///
/// # Safety
/// Same contract as [`cap_thunk`].
///
/// #2847 — inlined into each thunk, which specializes it to the faces that thunk offers: a call
/// marshals none of its fifteen arguments, and the two copies come to less code than the one.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
unsafe fn cap_thunk_impl(
    ctx: *mut c_void,
    mem_base: *mut u8,
    mem_size: u64,
    mem_reserved: u64,
    type_id: u32,
    op: u32,
    handle: i32,
    args: *const i64,
    n_args: u64,
    results: *mut i64,
    n_results: u64,
    vm: &temen_jit::VmCtx,
    pending: Option<&mut Option<u64>>,
    unlocked: Option<&mut Option<UnlockedCall>>,
    park: &mut Option<HostParkReq>,
    live: &mut Option<LiveTarget>,
) {
    let host = &mut *(ctx as *mut Host);
    // PROCESS.md S1b/S1c — the canonical-key futex region recorder for this window: installed on the
    // root thread's first `call.cap` of the window (before any `map`/spawn, so no vCPU races it), and
    // again when the host's next window is another (#3059).
    install_region_hook(host, mem_base);
    // The JIT passes a null args/results pointer when the count is 0; `from_raw_parts` requires a
    // non-null (aligned) pointer even for an empty slice, so use `&[]` in that case (UB otherwise).
    let arg_slots = if n_args == 0 {
        &[][..]
    } else {
        std::slice::from_raw_parts(args, n_args as usize)
    };
    // The guest window with a real hardware-protected Memory capability (`map`/`unmap`/`protect`,
    // incl. growth into the reserved tail): `mprotect` on unix, `VirtualProtect`/`VirtualAlloc` on
    // windows — the same software-page-map model, only the syscalls differ. The page map is the
    // **per-run** one from the `Host` (keyed by window base), so growth committed in an earlier
    // `call.cap` is still seen committed here — a borrow of a guest-grown page doesn't fail-closed.
    // #2319 — the view is the run's, kept on the running vCPU's (or task's) context ([`RunView`]):
    // a fiber's code uses the view of the vCPU it runs on (#3133, `VmCtx::runner`), so a fiber's
    // context keeps none. A call made while another holds it builds a view of its own. The lease is
    // this function's and every park is the thunk's, after it returns, so no stack switch happens
    // while a call holds a view: only the runner's own thread reaches it.
    #[cfg(any(unix, windows))]
    let (mut lease, mut own);
    #[cfg(any(unix, windows))]
    let gm: Option<&mut dyn GuestMem> = if mem_base.is_null() {
        None
    } else {
        lease = vm
            .runner()
            .thunk_state(RunView::default)
            .and_then(|run| run.lease(host, mem_base, mem_size, mem_reserved));
        match &mut lease {
            Some(held) => Some(held.window()),
            None => {
                own = MprotectWindow::of(host, mem_base, mem_size, mem_reserved);
                Some(&mut own)
            }
        }
    };
    // Any other target has no window backend (the JIT, `temen-jit`, does not build there anyway).
    #[cfg(not(any(unix, windows)))]
    let gm: Option<&mut dyn GuestMem> = {
        let _ = (mem_base, mem_size, mem_reserved);
        None
    };
    // #1768 — the call's own `(type_id, op)`, before any translation: what a JIT process's fork
    // gate matches against the fork sites its program was instrumented at.
    let dispatch = (type_id, op);
    // IMPORTS.md phase 3: a `call.import` dispatch arrives as the `CAP_IMPORT_TYPE_ID` sentinel
    // (the packed import slot in `op`). Translate it *here*, before the `Jit` interception below —
    // otherwise an imported `Jit.compile` would bypass the native servicing and dead-end in the
    // generic Host arm. An unbound slot is a fail-closed CapFault.
    let (type_id, op, handle) = if type_id == temen_ir::CAP_IMPORT_TYPE_ID {
        match import_dispatch(host, op) {
            Some(t) => t,
            None => {
                vm.raise(TrapKind::CapFault as i64);
                return;
            }
        }
    } else {
        (type_id, op, handle)
    };
    // Guest-driven `Jit` (iface 11, DESIGN.md §22): serviced natively here, not in the generic
    // Host dispatch — `compile` must call into Cranelift (`define_extra` on the live
    // `CompiledModule`) and `invoke` must call the unit's trampoline over the live window,
    // neither of which `temen-interp` can (or should) reach. The interpreter backend services the
    // same iface in its eval loop; both share the Host-side state and validator, so they stay in
    // differential lockstep.
    if type_id == cap_id::JIT {
        // #2958 slice 4 — every `Jit` op is the JIT's own runtime's (`jit cap`).
        if kernel_backstop(vm) {
            return;
        }
        jit_native_op(
            host, op, handle, arg_slots, results, n_results, vm, gm, mem_base,
        );
        return;
    }
    // #1768 — a JIT process's powerbox serves its personality's caller requests (`fork`, `execve`,
    // a blocking `waitpid`) and its pipes' parks here, after the op that raised one
    // ([`jit_proc::serve_request`]).
    let serves = host.caller_requests_armed();
    // FORK.md §8.6 — `pipe(fds)`: a process tree serves the parks its pipes' reads and writes make,
    // so it mints them, through the one mint ([`Host::mint_pipe`]), as a kernel run does, whose rules
    // park them (#2958 slice 5). Any other JIT run leaves the op to the host's dispatch, which
    // refuses it (#3070: both interpreters mint).
    if (serves || vm.on_kernel())
        && type_id == temen_ir::CAP_SELF_TYPE_ID
        && op == temen_interp::CAP_SELF_PIPE
    {
        let r = host.mint_pipe(arg_slots.first().copied().unwrap_or(0) as u64, gm);
        if n_results != 0 {
            *results = r;
        }
        return;
    }
    // Clear the caller-request cell first, so the only request acted on is one THIS dispatch raised;
    // and read the process tree's bell before the op looks, so a child that exits between that look
    // and a wait is not slept through.
    let bell = if serves {
        let _ = host.take_park_request();
        jit_proc::bell_of(vm)
    } else {
        0
    };
    let mut gm = gm;
    let view = gm.as_mut().map(|g| &mut **g as &mut dyn GuestMem);
    // The dispatch writes its results straight into the call's result slots, which the compiled
    // code zeroed (#2361, #2319). A deferred call writes none there, and it raised no park.
    let out = result_slots(results, n_results);
    let r = host.cap_dispatch_slots_deferring(
        type_id,
        op,
        handle,
        arg_slots,
        out,
        view,
        pending,
        unlocked,
        Some(&mut *live),
    );
    match r {
        // #2847 — a call through a live-callee offer, handed back: the thunk makes it, and the
        // dispatch left no transient.
        Ok(()) if live.is_some() => {}
        // #2958 slice 5 — on a kernel vCPU what the op leaves its task to do is the one decision an
        // interpreted op's is ([`temen_interp::bytecode::call_park`]), made under this hold, and the
        // kernel's rules carry it out once the thunk lets the lock go ([`HostParkReq::Kernel`]).
        Ok(()) if vm.on_kernel() => {
            use temen_interp::bytecode::{call_park, CallPark};
            let read = type_id == cap_id::STREAM && op == 0;
            match call_park(host, read) {
                CallPark::Done(None) => {}
                CallPark::Eintr if n_results != 0 => *results = temen_ir::errno::EINTR,
                p @ (CallPark::Done(Some(_))
                | CallPark::Stdin
                | CallPark::PipeRead(_)
                | CallPark::PipeWrite(_)) => *park = Some(HostParkReq::Kernel(p)),
                // A request, an abandon, or `EINTR` with no slot to answer in: none reachable on a
                // kernel run (`native_scope`'s `signals`, `process` and `durable`).
                _ => _ = kernel_backstop(vm),
            }
        }
        Ok(()) => {
            // Every transient the op left is drained, acted on or not: one left set would land on a
            // later call.
            let stdin_park = host.take_stdin_parked();
            let parks = match host.take_park_transients() {
                Some(parks) => parks,
                // #2319 — an op that left none has nothing to wake, park on or serve (most calls),
                // and `*park` stays `None`.
                None if !stdin_park => return,
                None => temen_interp::ParkTransients::default(),
            };
            // #1936 — a post's signal: its word's waiters wake by the key a §13 `map` gave it.
            if let Some((backing, off)) = parks.wake_region.as_ref().and_then(|w| w.os_key()) {
                temen_jit::notify_region(vm, backing, off);
            }
            // A park the caller waits out runs the op again (invariant 7: the rewound park).
            *park = if serves {
                let view = gm.as_mut().map(|g| &mut **g as &mut dyn GuestMem);
                jit_proc::serve_request(
                    host,
                    parks,
                    stdin_park,
                    dispatch,
                    view,
                    mem_base,
                    (mem_size, mem_reserved),
                    results,
                    n_results,
                    vm,
                    bell,
                )
            } else {
                host_park(host, &parks, stdin_park, mem_base, results, n_results, vm)
            };
        }
        // #1735 — the host's trap, whichever it is, on the one wire code: every trap but `Exit` used
        // to become `CapFault` here, so a forged `join` handle reported `CapFault` on the JIT and
        // `ThreadFault` on the oracle (#1573).
        Err(t) => vm.raise(t.code()),
    }
}

/// #1826 — the park decision for a JIT run outside a process tree, over the transients an op left:
/// the interpreters' `decide` for its pipe and stdin parks. A pipe wake re-checks the parks on that
/// pipe ([`temen_jit::wake_host_parks`]). A would-block op returns what the calling fiber parks on
/// (#1952: any fiber, as on the oracle). A deliverable signal interrupts it instead: `-EINTR`.
///
/// # Safety
/// `results`/`vm` as [`cap_thunk`]'s.
pub(crate) unsafe fn host_park(
    host: &Host,
    parks: &temen_interp::ParkTransients,
    stdin_park: bool,
    mem_base: *mut u8,
    results: *mut i64,
    n_results: u64,
    vm: &temen_jit::VmCtx,
) -> Option<HostParkReq> {
    // A wake names the pipe by its global id, the park key.
    for gid in [parks.wake_readers, parks.wake_writers]
        .into_iter()
        .flatten()
    {
        temen_jit::wake_host_parks(vm, gid as u64);
    }
    let pipe_park = parks
        .read_park
        .map(|p| (p, false))
        .or(parks.write_park.map(|p| (p, true)));
    if pipe_park.is_none() && !stdin_park {
        return None;
    }
    if parks.sig_intr {
        if n_results != 0 {
            *results = temen_ir::errno::EINTR;
        }
        return None;
    }
    let probe = match pipe_park {
        Some((pipe, write)) => Some(host.pipe_probe(pipe, write)?),
        None => None,
    };
    // #2518 — the window the cap names, whose arena the host was given as it started.
    let freeze = host
        .is_durable()
        .then(|| temen_jit::FreezeWatch::new(mem_base as u64, host.cap_window_shadow()))
        .flatten();
    Some(HostParkReq::Hub { probe, freeze })
}

/// The `(type_id, op, handle)` a thunk's `call.import` dispatch reaches — `packed` is the dispatch's
/// op, `slot | consumer_op << 16`: the slot's live binding (the one getter, [`Host::import_binding`],
/// with its #1300 durable rule), and its consumer op through the one translation every engine's
/// dispatch reads ([`Host::import_target`]). `None` (unbound, withheld, an out-of-range consumer op)
/// is a fail-closed `CapFault`. Translating by the slot alone sent a grouped import's every op but
/// its first to a `CapFault` on this tier only, while both interpreters dispatched it.
fn import_dispatch(host: &Host, packed: u32) -> Option<(u32, u32, i32)> {
    host.import_binding(packed & 0xFFFF)?;
    host.import_target(packed).ok()
}

/// #2958 slices 4 and 5 — the kernel route's backstop: on a kernel task's context, a call whose
/// dispatch left something only the JIT's own runtime acts on (a live callee, a service point,
/// `Jit.invoke`, a personality's request, a freeze's abandon) traps the domain `Malformed`, in every
/// build. Its parks (a pipe or stdin read, a pipe write, a punted call) and its region wakes are the
/// kernel's rules' ([`HostParkReq::Kernel`], [`cap_wait`]). Each call that reaches this is one
/// `native_scope` declines, and each host fact it reads at admission (the import bindings, the
/// signal source, the guest offers held, a live callee's or a module's own (`serving`), the minting
/// procedures and outside-written backings held (`file region`), the host-answered procedures held
/// (`punt shape`)) changes mid-run only through a call it declines too: so reaching this is a bug in
/// that predicate, and it fails closed instead of reaching a runtime the task is not on. `true` when
/// it trapped.
fn kernel_backstop(vm: &temen_jit::VmCtx) -> bool {
    if vm.on_kernel() {
        vm.raise(Trap::Malformed.code());
    }
    vm.on_kernel()
}

/// **Multi-threaded `call.cap` thunk** (DESIGN.md §22 threaded *compile*): the same dispatch as
/// [`cap_thunk`], but serialized through a per-domain [`Mutex<Host>`] so a guest whose worker
/// threads make concurrent `call.cap`s (notably `Jit.compile`, which mutates the `Host` unit
/// registry and the live `CompiledModule`) does not data-race. `ctx` is `*const Mutex<Host>`
/// (vs `cap_thunk`'s raw `*mut Host`), so single-threaded guests keep the unlocked `cap_thunk`
/// and pay nothing; only a concurrent guest's run links *this* thunk (see [`jit_cap_run`]).
///
/// **Re-entrancy** (the "running units compile more" case): `Jit.invoke` runs guest code that may
/// itself `call.cap` (e.g. compile more) on the same thread, so the lock must **not** be held
/// across it — invoke reads the unit under the lock, *releases*, then trampolines. Every other op
/// is host-side only (the §14 Instantiator / fibers re-enter via their own runtimes, never through
/// here), so holding the lock across a plain delegate to [`cap_thunk`] is deadlock-free.
///
/// # Safety
/// Same contract as [`cap_thunk`]; additionally `vm.cap_ctx` is a live `*const Mutex<Host>` whose
/// `Host` has the in-flight run's `Jit` native ctx registered, and the lock is uncontended-safe to
/// take from any of the run's vCPU threads.
pub unsafe extern "C" fn cap_thunk_locked(
    vm: &temen_jit::VmCtx,
    buf: *mut i64,
    counts: u64,
    type_id: u32,
    op: u32,
    handle: i32,
) {
    let (call_args, call_results) = temen_jit::cap_slots(buf, counts);
    let (args, n_args) = (call_args.as_ptr(), call_args.len() as u64);
    let (results, n_results) = (call_results.as_mut_ptr(), call_results.len() as u64);
    let ctx = vm.cap_ctx;
    let w = vm.window();
    let (mem_base, mem_size, mem_reserved) = (w.base, w.mapped, w.reserved);
    let m = &*(ctx as *const Mutex<Host>);
    // Phase 3: translate a `CAP_IMPORT_TYPE_ID` dispatch through the binding table under a short
    // lock (released before any re-entrant path below) — same reason as [`cap_thunk`]'s translate.
    let (type_id, op, handle) = if type_id == temen_ir::CAP_IMPORT_TYPE_ID {
        let guard = m.lock().unwrap_or_else(|e| e.into_inner());
        match import_dispatch(&guard, op) {
            Some(t) => t,
            None => {
                vm.raise(TrapKind::CapFault as i64);
                return;
            }
        }
    } else {
        (type_id, op, handle)
    };
    // §3.6, #2166: a service point — the one serve loop, root or child. It re-enters guest code,
    // so it takes the lock only in short scopes, never across a handler.
    if type_id == temen_ir::CAP_SELF_TYPE_ID && matches!(op, 9 | 10) {
        if kernel_backstop(vm) {
            return;
        }
        serve_locked(
            m,
            op == 10,
            n_args,
            mem_base,
            mem_size,
            mem_reserved,
            results,
            n_results,
            vm,
        );
        return;
    }
    // `Jit.invoke` (iface 11 op 1) re-enters guest code → never hold the lock across it.
    if type_id == cap_id::JIT && op == 1 {
        if kernel_backstop(vm) {
            return;
        }
        let arg_slots = if n_args == 0 {
            &[][..]
        } else {
            std::slice::from_raw_parts(args, n_args as usize)
        };
        jit_invoke_locked(m, handle, arg_slots, results, n_results, vm, mem_base);
        return;
    }
    // Everything else is host-side only: hold the lock across a plain delegate to the unlocked
    // thunk over the locked `Host`'s pointer (compile/install/uninstall/release mutate the unit
    // registry + the live module; the generic ops mutate `Host` state). The guard is released on
    // return.
    // A parked op runs again from the top: its dispatch re-takes the lock (#1826).
    loop {
        let mut guard = m.lock().unwrap_or_else(|e| e.into_inner());
        let host_ptr = &mut *guard as *mut Host as *mut c_void;
        let mut pending_id = None;
        let (mut unlocked, mut live) = (None, None);
        let mut park = None;
        // #2495 — no parking face under a recording host, as in [`cap_thunk`].
        let face = (!guard.records_caps()).then_some(&mut pending_id);
        cap_thunk_impl(
            host_ptr,
            mem_base,
            mem_size,
            mem_reserved,
            type_id,
            op,
            handle,
            args,
            n_args,
            results,
            n_results,
            vm,
            face,
            Some(&mut unlocked),
            &mut park,
            &mut live,
        );
        // CALLS.md 5c.1b — a **locked-domain caller** takes the parked transport too, with this
        // domain's guard released before it blocks (#2139): blocking on a sibling's reply while
        // holding it would deadlock (A holds A waiting B; B blocked on A's lock).
        // A kernel task's call to a live callee is one `native_scope` declines (`serving`): reaching
        // it here is that predicate's bug, and it traps rather than take today's transport.
        if live.is_some() && kernel_backstop(vm) {
            return;
        }
        if let Some(target) = live {
            let fast = guard.handoff();
            drop(guard);
            let out = result_slots(results, n_results);
            live_impl_call(&mut CallerHost::Cell(m), &target, fast, call_args, out, vm);
            return;
        }
        // #2645 — an unlocked host procedure runs with the domain lock released, so the run's other
        // vCPUs make their host calls meanwhile. Its window copies each take the lock
        // ([`LockedWindow`]). It raised no park.
        if let Some(call) = unlocked {
            #[cfg(any(unix, windows))]
            let mut window = (!mem_base.is_null()).then(|| LockedWindow {
                window: MprotectWindow::of(&mut guard, mem_base, mem_size, mem_reserved),
                host: m,
            });
            drop(guard);
            #[cfg(any(unix, windows))]
            let view = window.as_mut().map(|w| w as &mut dyn GuestMem);
            #[cfg(not(any(unix, windows)))]
            let view = None;
            let arg_slots = if n_args == 0 {
                &[][..]
            } else {
                std::slice::from_raw_parts(args, n_args as usize)
            };
            if let Err(t) = call.run(arg_slots, result_slots(results, n_results), view) {
                vm.raise(t.code());
            }
            return;
        }
        // #1826 — a would-block op parks with the domain lock released, so a sibling's write gets in,
        // then runs again.
        if let Some(p) = park {
            drop(guard);
            if p.park(vm) {
                continue;
            }
            return;
        }
        // §12 parking-on-blocking: a punted offloadable dispatch — release the domain lock **before**
        // waiting, so sibling vCPU threads' call.cap calls proceed while the offload pool does the work
        // (the §5b serialization fix on the JIT threaded tier). The impl wrote no results on the punt;
        // the completion's scalar is the call's single result slot (a punted job answers one — a
        // wider declared signature fails closed).
        if let Some(id) = pending_id {
            let comps = guard.completions();
            let durable = guard.is_durable();
            drop(guard);
            // #2495 — a host-answered call without a one-scalar reply cannot park either, as on
            // every engine: withdrawn, it declines.
            let declined = n_results != 1 && comps.withdraw(id);
            if n_results > 1 || declined {
                vm.raise(TrapKind::CapFault as i64);
                return;
            }
            // F3, #2047 — the lock is already released: wait as a park ([`cap_wait`]). A punt
            // inside a FIBER parks the fiber, so its vCPU keeps polling its other fibers; any other
            // waits as its vCPU, with the vCPU's lane given back. #3158 — a durable run's punt, and
            // one whose result count is not 1, never park a fiber: they wait as main's did, whatever
            // the floor, so they are decided first.
            let how = if n_results != 1 || durable {
                temen_jit::ParkHere::Thread
            } else {
                temen_jit::park_here()
            };
            let r = cap_wait(&comps, id, how, vm);
            if vm.ended().is_some() {
                return;
            }
            if n_results == 1 {
                *results = r;
            }
        }
        return;
    }
}

/// `Jit.invoke` for the [`cap_thunk_locked`] path: resolve the unit **under the lock**, then
/// **release** before running its trampoline (`invoke_extra`), so the invoked unit may itself
/// `call.cap` (e.g. compile more) on this thread without self-deadlocking and other threads keep
/// making progress while it runs. Mirrors [`jit_native_op`]'s op-1 arm exactly, minus the lock
/// scope.
///
/// # Safety
/// As [`cap_thunk_locked`].
unsafe fn jit_invoke_locked(
    m: &Mutex<Host>,
    handle: i32,
    args: &[i64],
    results: *mut i64,
    n_results: u64,
    vm: &temen_jit::VmCtx,
    mem_base: *mut u8,
) {
    let cap_fault = || vm.raise(TrapKind::CapFault as i64);
    // Read the target unit + its module pointer under the lock, then drop the guard.
    let resolved: Option<(usize, usize)> = {
        let host = m.lock().unwrap_or_else(|e| e.into_inner());
        (|| {
            let domain = host.resolve_jit_domain(handle).ok()?;
            let &ch = args.first()?;
            let (cd, cu) = host.resolve_jit_code(ch as i32).ok()?;
            if cd != domain {
                return None;
            }
            let code = host.jit_unit_native(cd, cu);
            let cm = host.jit_native_ctx(cd);
            let funcs = host.jit_unit_funcs(cd, cu)?;
            if code == 0 || cm == 0 {
                return None;
            }
            let entry = &funcs[0];
            if args.len() - 1 != entry.params.len() || n_results as usize != entry.results.len() {
                return None;
            }
            // Seam-free-leaf gate (CONSOLIDATION.md §11): see [`invoke_refuses`] — `None` here ⇒
            // `cap_fault` below, mirroring [`jit_native_op`]'s op-1 arm. Install + dispatch is its path.
            if invoke_refuses(&funcs) {
                return None;
            }
            Some((code, cm))
        })()
    };
    let Some((code, cm)) = resolved else {
        return cap_fault();
    };
    let out: &mut [i64] = if n_results == 0 {
        &mut []
    } else {
        std::slice::from_raw_parts_mut(results, n_results as usize)
    };
    // SAFETY: lock released; `cm` is the in-flight run's CompiledModule, `code` its unit's
    // finalized trampoline; arity checked above; a nested `call.cap` (e.g. compile) from the
    // invoked code re-acquires the lock on this thread.
    if CompiledModule::invoke_extra(
        cm as *mut CompiledModule,
        code as *const u8,
        &args[1..],
        out,
        mem_base,
        // The thunk's `vm` is the running instance's `VmCtx`:
        // the unit runs as the instance that invoked it.
        vm as *const temen_jit::VmCtx,
    )
    .is_err()
    {
        cap_fault();
    }
}

/// The §22 **seam-free leaf** gate for `Jit.invoke` on the native tier: whether a unit uses something
/// only a scheduler seam can serve, so invoking it must `CapFault` (CONSOLIDATION.md §11). The
/// interpreters `CapFault` at the op itself — `run_invoke` for §12 threads/futex, the tree-walker's
/// and the nested drive's `Instantiator` refusal (#1578) — and the native tier matches by refusing
/// before it trampolines. Such a unit's supported path is **install** + dispatch, where it runs in the
/// caller's frames: its `thread.*` are ordinary module-aware ops there, and an `instantiate` spawns
/// the unit's own function (#1726). One predicate for both invoke entries (INVARIANTS #15).
///
/// Refusing up front is coarser than the interpreters by one case, shared by all three kinds: a unit
/// whose scheduler op sits on a path that never runs is refused here and runs there.
fn invoke_refuses(funcs: &[temen_ir::Func]) -> bool {
    funcs.iter().any(|f| {
        f.uses_threads()
            || f.uses_futex()
            || f.blocks.iter().any(|b| {
                b.insts.iter().any(|i| {
                    matches!(
                        i,
                        temen_ir::Inst::CapCall(c) if c.type_id == temen_ir::cap_id::INSTANTIATOR
                    )
                })
            })
    })
}

/// The native (Cranelift) half of the guest-driven `Jit` capability (DESIGN.md §22), reached
/// from [`cap_thunk`]'s iface-11 intercept. Op semantics — including every fail-closed path —
/// mirror the interpreter reference (`temen-interp`'s `Binding::JitTable` dispatch arm + its
/// eval-loop `invoke`) exactly, so the two backends agree on results, errnos, and traps:
/// - op 0 `compile(ptr, len)`: borrow the blob, run the shared `Host::jit_compile` (the
///   injected validator gate), then **additionally** compile the unit into the live
///   [`CompiledModule`] (`define_extra`) and register its trampoline. Any failure leaves
///   nothing installed.
/// - op 1 `invoke(code_handle, args…)`: strict-arity call of the unit's trampoline over the
///   **live window** (`invoke_extra`); a trap in the invoked code lands in `vm` (the
///   run's trap cell) — terminal for the domain.
/// - op 2 `release(code_handle)`: revoke the handle (non-fatal `-EINVAL` if forged/closed).
///
/// # Safety
/// Called from [`cap_thunk`] (same contract); additionally, when a `Jit` domain has a native
/// ctx registered it must be the `*mut CompiledModule` of the **in-flight run on this thread**
/// (see [`jit_cap_run`]), so the transient re-entry here aliases no live reference
/// (`CompiledModule::run_raw`'s contract).
#[allow(clippy::too_many_arguments)]
unsafe fn jit_native_op(
    host: &mut Host,
    op: u32,
    handle: i32,
    args: &[i64],
    results: *mut i64,
    n_results: u64,
    vm: &temen_jit::VmCtx,
    mut gm: Option<&mut dyn GuestMem>,
    mem_base: *mut u8,
) {
    // Negative-errno results (§3e D42), matching `temen-interp`'s private consts.
    // One errno/handle result slot — the compile/release result shape.
    let put = |results: *mut i64, n_results: u64, v: i64| {
        if n_results != 0 {
            *results = v;
        }
    };
    let cap_fault = || vm.raise(TrapKind::CapFault as i64);
    // Every op names a `Jit` table, so a forged handle faults before an op reads its arguments or the
    // window, as the interpreter's dispatch resolves the binding before it reaches an op. One resolve
    // for all of them: op 6 once checked the window first and answered a forged handle (#2610).
    let Ok(domain) = host.resolve_jit_domain(handle) else {
        return cap_fault();
    };
    match op {
        0 => {
            // compile(ptr, len) -> code_handle | -errno.
            let cm = host.jit_native_ctx(domain) as *mut CompiledModule;
            if cm.is_null() {
                // No live module registered (host wiring bug) — fail closed, non-fatally.
                return put(results, n_results, EINVAL);
            }
            let ptr = *args.first().unwrap_or(&0) as u64;
            let len = *args.get(1).unwrap_or(&0) as u64;
            let Some(bytes) = gm.as_mut().and_then(|m| m.read_bytes(ptr, len)) else {
                return put(results, n_results, EFAULT);
            };
            let compiled = match host.jit_compile(handle, &bytes) {
                Ok(Ok(c)) => c,
                Ok(Err(e)) => return put(results, n_results, e),
                Err(_) => return cap_fault(),
            };
            let funcs = host
                .jit_unit_funcs(compiled.domain, compiled.unit)
                .expect("unit was just stored");
            let types = host
                .jit_unit_types(compiled.domain, compiled.unit)
                .expect("unit was just stored");
            // SAFETY: `cm` is the in-flight run's CompiledModule (jit_cap_run registered it);
            // the guest is suspended in this synchronous call.cap, so this transient re-entry
            // aliases no live reference (run_raw's contract).
            match (*cm).define_extra(&funcs, &types) {
                Ok(defs) => {
                    // The unit entry (func 0): trampoline for `invoke`, natural code + type_id
                    // for B2 `install` into the call.dyn table.
                    let d = defs[0];
                    host.set_jit_unit_native(
                        compiled.domain,
                        compiled.unit,
                        d.tramp as usize,
                        d.code as usize,
                        d.type_id,
                    );
                    put(results, n_results, compiled.handle as i64);
                }
                Err(_) => {
                    // Verified but not natively lowerable (a backend gap): revoke the minted
                    // handle so nothing half-installed is guest-reachable; non-fatal errno.
                    let _ = host.jit_release(compiled.handle);
                    put(results, n_results, EINVAL);
                }
            }
        }
        1 => {
            // invoke(code_handle, args…) -> results.
            let Some(&ch) = args.first() else {
                return cap_fault();
            };
            let Ok((cd, cu)) = host.resolve_jit_code(ch as i32) else {
                return cap_fault();
            };
            // A code handle is only valid on the domain that compiled it.
            if cd != domain {
                return cap_fault();
            }
            let code = host.jit_unit_native(cd, cu);
            let cm = host.jit_native_ctx(cd) as *mut CompiledModule;
            let Some(funcs) = host.jit_unit_funcs(cd, cu) else {
                return cap_fault();
            };
            if code == 0 || cm.is_null() {
                return cap_fault();
            }
            // Strict arity vs the unit's entry (parity with the interp eval arm): the invoke
            // args are the call.cap args minus the code handle; results must match exactly.
            let entry = &funcs[0];
            if args.len() - 1 != entry.params.len() || n_results as usize != entry.results.len() {
                return cap_fault();
            }
            // `invoke` is a **seam-free leaf** (CONSOLIDATION.md §11): a unit that uses §12 threads
            // or the futex cannot run here — the interpreter's `run_invoke` CapFaults any scheduler
            // event (spawn/join/wait/notify), so the native tier matches by refusing before it
            // trampolines. Such a unit's supported path is **install** + dispatch: it then runs in
            // the caller's own frames on the scheduler seam, where its `thread.*` are ordinary
            // module-aware ops. (The unit still *compiles* — `define_extra` admits it — so it can be
            // installed; only the seam-free invoke entry is refused.)
            if invoke_refuses(&funcs) {
                return cap_fault();
            }
            let out: &mut [i64] = if n_results == 0 {
                &mut []
            } else {
                std::slice::from_raw_parts_mut(results, n_results as usize)
            };
            // SAFETY: an in-flight run on this thread (we are inside its call.cap); `code` is
            // the unit's finalized trampoline; arity checked above; `mem_base`/`vm` are
            // the live run's window base and context. A trap in the unit is raised on `vm` by the
            // trampoline / nested guard, as any end of the run is.
            if CompiledModule::invoke_extra(
                cm,
                code as *const u8,
                &args[1..],
                out,
                mem_base,
                // The thunk's `vm` is the invoking instance's `VmCtx`.
                vm as *const temen_jit::VmCtx,
            )
            .is_err()
            {
                cap_fault();
            }
        }
        2 => {
            // release(code_handle) -> 0 | -EINVAL (forged/double release is non-fatal: it is
            // guest-reachable in a loop and must not kill the domain).
            let ch = *args.first().unwrap_or(&0) as i32;
            let v = match host.jit_release(ch) {
                Ok(()) => 0,
                Err(_) => EINVAL,
            };
            put(results, n_results, v);
        }
        3 => {
            // install(code_handle) -> slot_index | -errno (DESIGN.md §22): write the unit's
            // natural entry + interned type_id into the live fn_table's next padding slot. The
            // slot index agrees with the interpreter's (both fill from the parent's funcs count).
            let Some(&ch) = args.first() else {
                return cap_fault();
            };
            let Ok((cd, cu)) = host.resolve_jit_code(ch as i32) else {
                return cap_fault();
            };
            if cd != domain {
                return cap_fault();
            }
            let cm = host.jit_native_ctx(cd) as *mut CompiledModule;
            let (code, type_id) = host.jit_unit_install(cd, cu);
            if cm.is_null() || code == 0 {
                return cap_fault();
            }
            // SAFETY: `cm` is the in-flight run's CompiledModule (guest suspended in this
            // synchronous call.cap); `code` is a natural-ABI entry the JIT registered for this
            // unit. The slot write does not move the table base (pre-reserved at compile).
            let v = match (*cm).install(code as *const u8, type_id) {
                Some(slot) => {
                    // Record the occupancy on the domain so it survives the run and rides a
                    // snapshot (DURABILITY.md §12.5 install-durability), matching the interp path.
                    host.jit_record_install(cd, slot, cu);
                    slot as i64
                }
                None => ENOSPC,
            };
            put(results, n_results, v);
        }
        4 => {
            // uninstall(slot) -> 0 | -EINVAL (DESIGN.md §22 reclaim): clear an installed slot
            // so the index is reusable and a stale call.dyn of it traps.
            let cm = host.jit_native_ctx(domain) as *mut CompiledModule;
            if cm.is_null() {
                return put(results, n_results, EINVAL);
            }
            let slot = *args.first().unwrap_or(&-1);
            // SAFETY: `cm` is the in-flight run's CompiledModule (guest suspended).
            let v = if slot >= 0 && (*cm).uninstall(slot as u32) {
                // Drop the occupancy record so a snapshot doesn't re-apply a cleared slot.
                host.jit_forget_install(slot as u32);
                0
            } else {
                EINVAL
            };
            put(results, n_results, v);
        }
        5 => {
            // compile_linked(ir_ptr, ir_len, symtab_ptr, symtab_len) -> code_handle | -errno
            // (DESIGN.md §22 host-assisted dynamic linking). Like op 0, but the unit may carry
            // unresolved §7 imports bound by name against the guest's symbol-table buffer before
            // verify+compile. Any failure leaves nothing installed.
            let cm = host.jit_native_ctx(domain) as *mut CompiledModule;
            if cm.is_null() {
                return put(results, n_results, EINVAL);
            }
            let ir_ptr = *args.first().unwrap_or(&0) as u64;
            let ir_len = *args.get(1).unwrap_or(&0) as u64;
            let st_ptr = *args.get(2).unwrap_or(&0) as u64;
            let st_len = *args.get(3).unwrap_or(&0) as u64;
            let Some(ir) = gm.as_mut().and_then(|m| m.read_bytes(ir_ptr, ir_len)) else {
                return put(results, n_results, EFAULT);
            };
            let Some(symtab) = gm.as_mut().and_then(|m| m.read_bytes(st_ptr, st_len)) else {
                return put(results, n_results, EFAULT);
            };
            let compiled = match host.jit_compile_linked(handle, &ir, &symtab, gm) {
                Ok(Ok(c)) => c,
                Ok(Err(e)) => return put(results, n_results, e),
                Err(_) => return cap_fault(),
            };
            let funcs = host
                .jit_unit_funcs(compiled.domain, compiled.unit)
                .expect("unit was just stored");
            let types = host
                .jit_unit_types(compiled.domain, compiled.unit)
                .expect("unit was just stored");
            // SAFETY: identical contract to op 0 — `cm` is the in-flight run's CompiledModule and
            // the guest is suspended in this synchronous call.cap, so the re-entry aliases nothing.
            match (*cm).define_extra(&funcs, &types) {
                Ok(defs) => {
                    let d = defs[0];
                    host.set_jit_unit_native(
                        compiled.domain,
                        compiled.unit,
                        d.tramp as usize,
                        d.code as usize,
                        d.type_id,
                    );
                    put(results, n_results, compiled.handle as i64);
                }
                Err(_) => {
                    let _ = host.jit_release(compiled.handle);
                    put(results, n_results, EINVAL);
                }
            }
        }
        6 => {
            // unit_info(ir_ptr, ir_len, buf_ptr, cap) -> len | -errno (#2167): what a guest loader
            // needs to place a link unit's data. No window, nothing to read (-EFAULT, like op 0).
            let Some(mem) = gm else {
                return put(results, n_results, EFAULT);
            };
            match host.jit_unit_info(handle, mem, args) {
                Ok(v) => put(results, n_results, v),
                Err(_) => cap_fault(),
            }
        }
        // An op-index outside the Jit interface's defined ops (0..=6) is out of range, so it
        // traps (`CapFault`) — matching the interpreter, where an unknown Jit op falls through
        // the explicit op arms to the generic dispatch and faults, and §3c (an out-of-range
        // op-index is a runtime trap, not a non-fatal errno). The defined ops above own their
        // own errno-vs-fault choices; only genuinely unknown ops land here.
        _ => cap_fault(),
    }
}

/// The canonical `Jit` and `ModuleLoader` gates live with the seam they implement, in
/// `temen-interp`, so every engine and embedder installs the same functions (#2183).
pub use temen_interp::{jit_blob_validator, module_blob_validator};

/// The [`jit_blob_validator`] for a **durable** `Jit` domain (installed by [`grant_jit_durable`]):
/// identical gate, but each submitted unit is instrumented for freeze/thaw before verify (§4,
/// DURABILITY.md §12.5). A unit outside the durable transform's scope (e.g. a guest-memory op under the
/// strict path) fails closed with `-EINVAL`, exactly like any other rejected blob.
pub fn jit_blob_validator_durable(
    bytes: &[u8],
    mem_log2: Option<u8>,
    symtab: &[u8],
) -> Result<temen_interp::JitValidated, i64> {
    temen_interp::jit_validate(bytes, mem_log2, symtab, |m| {
        temen_durable::transform_module(&m).ok()
    })
}

/// [`jit_blob_validator_durable`] for a durable domain whose program went through
/// `temen_durable::transform_module_assume_confined` — a **cooperating toolchain** whose units may use
/// linear memory (its own regions, never the durable control words or its declared arena) on the same
/// guarantee the program gave. The Forth kernel's REPL line-units are the case: a line that resumes a
/// fiber also loads/stores the REPL data stack, which the strict path rightly refuses for an
/// untrusted unit. Installed by [`grant_jit_durable_confined`].
pub fn jit_blob_validator_durable_confined(
    bytes: &[u8],
    mem_log2: Option<u8>,
    symtab: &[u8],
) -> Result<temen_interp::JitValidated, i64> {
    temen_interp::jit_validate(bytes, mem_log2, symtab, |m| {
        temen_durable::transform_module_assume_confined(&m).ok()
    })
}

/// Grant the guest-driven `Jit` capability (opt-in, like `Memory`): install the canonical
/// [`jit_blob_validator`] and mint the domain handle bound to `m`'s declared memory (the
/// memory-match precondition). Works for both backends — the interpreter services the iface
/// in its eval loop/dispatch; the JIT needs the module registered too (see [`jit_cap_run`]).
/// `table_log2` reserves the `call.dyn` table for B2 `install` (pass the **same** value as
/// the JIT compile's `table_reserve_log2`); `0` ⇒ no install room.
pub fn grant_jit(host: &mut Host, m: &Module, table_log2: u8) -> i32 {
    host.set_jit_validator(jit_blob_validator);
    host.grant_jit_with_table(m.memory.map(|mc| mc.size_log2), table_log2)
}

/// Grant a §14 `ModuleLoader` capability (iface 7) and install its decode+verify gate
/// ([`module_blob_validator`]) — the "run-in-guest" primitive: the holder can promote its own bytes
/// (a linked program it produced) to a spawnable `Module` via `from_bytes`, then run it as a confined
/// child through the `Instantiator`'s module ops. Both backends: the interpreter services the iface in
/// its dispatch; the JIT tier's [`cap_thunk`] services it natively. Register a name for it
/// ([`Host::register_cap_name`]) if the guest resolves by name.
pub fn grant_module_loader(host: &mut Host) -> i32 {
    host.set_module_validator(module_blob_validator);
    host.grant_module_loader()
}

/// Like [`grant_jit`], but the granted domain may host §12 **fibers** (`cont.*`) in submitted units
/// (DESIGN.md §22 "Concurrency", renegotiated 2026-07-30): [`jit_cap_run`] compiles a parent that
/// drives `Jit` with `hosts_fibers`, which stands its fiber runtime up so a unit's `cont.*` resolve, and the
/// interpreter runs them in its eval loop — so the backends stay in differential lockstep.
/// **Threads/futex** in a submitted unit are admitted at compile (CONSOLIDATION.md §11); `invoke`
/// still refuses them at runtime (seam-free), `install` + dispatch runs them. Same handle value +
/// memory-match precondition as [`grant_jit`].
pub fn grant_jit_fibers(host: &mut Host, m: &Module, table_log2: u8) -> i32 {
    host.set_jit_hosts_fibers(true);
    grant_jit(host, m, table_log2)
}

/// Like [`grant_jit`], but the granted domain may host §12 **threads** (`thread.spawn`/`join`) and
/// the **futex** (`memory.wait`/`notify`) in an **installed** submitted unit (CONSOLIDATION.md §11 —
/// installed units join the caller's concurrency model). [`jit_cap_run`] stands up the parent's
/// thread scheduler (`CompiledModule::enable_thread_hosting`) and runs the serialized cap path so
/// spawned vCPUs' concurrent `call.cap`s don't race; the interpreter drives `thread.*` in its own
/// scheduler, so the backends stay in differential lockstep. `invoke` of a threaded unit still
/// refuses (seam-free leaf); `install` + `call.dyn` runs it. Table room (`table_log2 > 0`) is
/// required for `install`. Same handle value + memory-match precondition as [`grant_jit`].
pub fn grant_jit_threads(host: &mut Host, m: &Module, table_log2: u8) -> i32 {
    host.set_jit_hosts_threads(true);
    grant_jit(host, m, table_log2)
}

/// Like [`grant_jit`], but the granted domain **hosts durability** (§4 × §22, DURABILITY.md §12.5):
/// installs the [`jit_blob_validator_durable`] gate (each submitted unit is instrumented for freeze/thaw
/// via `temen_durable::transform_module` before verify) and flags the domain so a durable run admits the
/// unit instead of failing closed. The instrumented unit runs like any durable module (NORMAL-inert; it
/// can unwind/rewind at a freeze); a unit outside the transform's Phase-1 scope fails closed at compile.
/// Handles still drain before a snapshot (JIT handles staying non-durable is the Slice-2 follow-on).
/// Same handle value + memory-match precondition as [`grant_jit`]; the caller sets `host.set_durable(true)`.
pub fn grant_jit_durable(host: &mut Host, m: &Module, table_log2: u8) -> i32 {
    grant_jit_durable_with(host, m, table_log2, jit_blob_validator_durable)
}

/// [`grant_jit_durable`] for a program instrumented through
/// `temen_durable::transform_module_assume_confined`: its units get the same confined transform
/// ([`jit_blob_validator_durable_confined`]) — a unit that uses linear memory is admitted on the
/// program's own confinement guarantee instead of failing closed. Everything else (the install fence,
/// the taint set, the memory-match precondition) is identical.
pub fn grant_jit_durable_confined(host: &mut Host, m: &Module, table_log2: u8) -> i32 {
    grant_jit_durable_with(host, m, table_log2, jit_blob_validator_durable_confined)
}

fn grant_jit_durable_with(
    host: &mut Host,
    m: &Module,
    table_log2: u8,
    validator: temen_interp::JitValidator,
) -> i32 {
    set_jit_durable_policy_with(host, m, validator);
    host.grant_jit_with_table(m.memory.map(|mc| mc.size_log2), table_log2)
}

/// The durable-`Jit` **policy** of [`grant_jit_durable_confined`] without the grant: the validator,
/// the `jit_hosts_durable` flag, the install fence and the taint fn. For a host that receives its
/// `Jit` domain from a **restored artifact** (a thaw) rather than a fresh grant — the handle table
/// re-pins the domain, but the policy is host configuration the artifact does not carry.
pub fn set_jit_durable_policy_confined(host: &mut Host, m: &Module) {
    set_jit_durable_policy_with(host, m, jit_blob_validator_durable_confined);
}

fn set_jit_durable_policy_with(host: &mut Host, m: &Module, validator: temen_interp::JitValidator) {
    host.set_jit_hosts_durable(true);
    host.set_jit_validator(validator);
    // Install fence (DURABILITY.md §12.5, R8 fork-critical case): stash the program's tainted
    // signatures + the gate predicate so a later `Jit.compile` of a *suspendable* unit whose entry
    // signature the program does not taint fails closed (an un-instrumented `call.dyn` could
    // otherwise reach the installed unit and lose its continuation on thaw). The analysis lives here
    // in `temen-durable`; the TCB `Host` only stores the data and calls the predicate.
    host.set_jit_durable_gate(
        temen_durable::unit_suspends_untainted,
        temen_durable::tainted_signatures_of(&m.funcs, &m.types),
    );
    // #1296: also inject the taint fn so a §14 child that inherits this grant (its table minted by
    // `regrant_into_child` before its module is bound) can resolve its *own* tainted set from its
    // module at compile time — the parent's eager set above is for the parent's program only.
    host.set_jit_durable_taint_fn(temen_durable::tainted_signatures_of);
}

/// Run `m` on the **JIT** with the `Jit` capability live: the long-lived compile→run split
/// ([`CompiledModule`]), with the module pointer registered in `host` so [`cap_thunk`]'s
/// native `Jit` ops can re-enter it mid-run (`define_extra` / `invoke_extra` while the guest
/// is suspended in its synchronous `call.cap`). The interpreter counterpart is the plain
/// `run_capture_reserved_with_host` over the same `Host` setup ([`grant_jit`]) — drive both
/// with identical inputs for the differential.
///
/// `init` seeds the window: a bare [`MemLayout::image`](temen_interp::MemLayout::image) for a fresh
/// run, or a restored layout for a thaw, whose page map the window is built under (#1834) — the
/// form the run hands back, so one run's capture can seed the next.
///
/// `freeze` is a durable run's async freeze trigger ([`temen_jit::FreezeController`]): another thread
/// may request a freeze while the guest runs. `None` for none.
#[allow(clippy::too_many_arguments)]
pub fn jit_cap_run(
    m: &Module,
    entry: u32,
    args: &[i64],
    init: &temen_interp::MemLayout,
    reserved_log2: u8,
    table_reserve_log2: u8,
    host: &mut Host,
    freeze: Option<std::sync::Arc<temen_jit::FreezeController>>,
) -> Result<(JitOutcome, temen_interp::MemLayout), temen_jit::JitError> {
    // A fresh window: its page map is `init`'s, none from an earlier run (see `reset_cap_pages`).
    host.reset_cap_pages(init.page_map());
    // #2958 — a program `jit_kernel::admit` admits runs its vCPUs as executor 2's tasks.
    if let Ok(admitted) = jit_kernel::admit(m, host, false) {
        let start = jit_kernel::Start {
            entry,
            args,
            init_mem: init.bytes(),
            init: Some(init),
            reserved_log2,
            fuel: temen_interp::DEFAULT_FUEL,
            snapshot_cap: Some(1 << 18),
            kill: None,
        };
        let end = jit_kernel::run(admitted, start, host)?;
        let (outcome, bytes) = end.outcome();
        return Ok((outcome, jit_layout(m, host, bytes, Vec::new())));
    }
    // #1944 slice 3, #2113 — an activation of the run `host` roots, as `jit_run`'s: the default fuel,
    // and its window (with what `init` grew) and main vCPU charged to its node.
    // #2268 — and what its window will hold of the process's mappings, reserved before the window is
    // built: a fresh window's bound, and the runs a thaw's page map adds to it.
    let window = jit_root_window(m, Some(init), reserved_log2);
    let Some(node) = host.begin_activation(temen_interp::DEFAULT_FUEL, window) else {
        // A run the process has no room for does not start: its main vCPU is refused.
        return Ok((JitOutcome::Trapped(TrapKind::ThreadFault), init.clone()));
    };
    let mut root_fuel = temen_jit::FuelCell::metering(Arc::new(HostNode(node)));
    let fuel = root_fuel
        .as_deref_mut()
        .map(|c| c as *mut temen_jit::FuelCell);
    let restore = jit_restore(init);
    let init_mem = init.bytes();
    // #1810, #2427: a durable run's capture is its freeze image, so it carries each page the guest
    // holds past its declared window.
    let durable = host.is_durable();
    // Fiber-hosting grant (`grant_jit_fibers`): the parent must stand up its fiber runtime so a
    // submitted unit's `cont.*` resolve (DESIGN.md §22 "Concurrency"). Read before any `mem::take`.
    let hosts_fibers = jit_proc::hosts_fibers(m, host);
    // Thread-hosting grant (`grant_jit_threads`, CONSOLIDATION.md §11): the parent stands up its
    // thread scheduler so an installed unit's `thread.*` / futex resolve. A hosted unit spawns real
    // vCPU threads that make **concurrent** `call.cap`s, so — like a top-level concurrent module — it
    // must run the serialized (locked-`Host`) thunk, even if the top-level module itself uses no
    // concurrency op. Read before any `mem::take`.
    let hosts_threads = host.jit_hosts_threads();
    // #3034 — a durable run whose units may spawn threads is the tree-walker's: a unit's thread
    // cannot be frozen (its residue names a function of the unit, not the unit), and the tree-walker's
    // freeze census declines a freeze while one runs (`DeclineCause::UnitThread`). The JIT has no
    // census, so it declines the run whole rather than reach a freeze it would have to refuse.
    if durable && hosts_threads {
        return Err(temen_jit::JitError::Unsupported(
            "durable JIT run hosting a unit's threads: the tree-walker declines their freezes",
        ));
    }
    // A guest whose workers make concurrent `call.cap`s (threaded `Jit.compile`, DESIGN.md §22) runs
    // the **serialized** thunk over a per-domain `Mutex<Host>`; a single-threaded guest keeps the
    // unlocked `cap_thunk` + raw `Host` path verbatim (zero lock cost). The guest-facing iface is
    // identical either way — the serialization is an internal detail that can be made finer-grained
    // later without changing guest software. Thread-hosting forces the serialized path (a hosted
    // unit's spawned vCPUs are the concurrent callers, even when the top-level module is sequential).
    if hosts_threads || jit_proc::locked(m) {
        let node = run_node(host); // the node goes with the host into its lock
                                   // #744 — a shared cell that knows itself, so a child can be granted a live offer back into it.
        let host_cell = std::mem::take(host).into_cell();
        let cc = CapCtx::Locked(std::sync::Arc::as_ptr(&host_cell));
        let mut cm = CompiledModule::compile(
            m,
            entry,
            cc.thunk(),
            cc.ptr(),
            reserved_log2,
            Some(module_resolver_locked), // §14 module children resolve their `Module` grant
            None,                         // interrupt
            fuel,
            None, // fast_resolver
            node,
            table_reserve_log2,
            hosts_fibers, // #3080 — lowered for, and standing up, the fiber hosting
        )?;
        // The granted §14 spawns (named, separate-module, detached) — the hooks the CLI path installs
        // (`jit_proc::run_image`); without them a granted spawn here was an inert `CapFault`.
        cm.set_grant_child_hooks(Some(production_grant_hooks(cc)));
        if durable {
            cm.set_held_tail(Some(cc.held_tail()));
        }
        cm.set_window_ready(Some(cc.window_ready()));
        cm.set_restore(restore);
        cm.set_freeze_controller(freeze);
        if hosts_threads {
            cm.enable_thread_hosting()?;
        }
        {
            let mut hg = host_cell.lock().unwrap_or_else(|e| e.into_inner());
            hg.set_jit_native_ctx(&mut cm as *mut CompiledModule as usize);
            hg.set_serve_ctx(&mut cm as *mut CompiledModule as usize);
            hg.set_park_hub(cm.park_hub());
        }
        // Reconstruct-on-thaw (DURABILITY.md §12.5 Slice 3), locked twin of the single-threaded path
        // below: re-compile any restore-rebuilt units into this fresh module. A no-op for a fresh run.
        {
            let mut hg = host_cell.lock().unwrap_or_else(|e| e.into_inner());
            // Either failing hands the embedder its powerbox back (it moved into the cell above).
            let prepared = reconstruct_jit_units(&mut cm, &mut hg)
                .and_then(|()| jit_durable_enter(&mut cm, &mut hg));
            drop(hg);
            if let Err(e) = prepared {
                *host = Host::from_cell(host_cell);
                return Err(e);
            }
        }
        // SAFETY: `&mut cm` is the only pointer the thunk's handlers re-enter through (registered
        // above); all of the run's vCPU threads serialize their `call.cap`s through `host_cell`.
        let r = unsafe { CompiledModule::run_raw(&mut cm, args, Some(init_mem), Some(1 << 18)) };
        {
            let mut hg = host_cell.lock().unwrap_or_else(|e| e.into_inner());
            hg.set_jit_native_ctx(0);
            hg.set_serve_ctx(0);
            hg.set_park_hub(0);
            let r = jit_durable_leave(&mut cm, &mut hg, r);
            drop(hg);
            *host = Host::from_cell(host_cell);
            return r.map(|(o, bytes)| (o, jit_layout(m, host, bytes, cm.take_tail_out())));
        }
    }
    let cc = CapCtx::Raw(host as *mut Host);
    let mut cm = CompiledModule::compile(
        m,
        entry,
        cc.thunk(),
        cc.ptr(),
        reserved_log2,
        Some(module_resolver), // §14 module children resolve their `Module` grant
        None,                  // interrupt
        fuel,
        None, // fast_resolver
        run_node(host),
        table_reserve_log2,
        hosts_fibers, // #3080 — lowered for, and standing up, the fiber hosting
    )?;
    // The granted §14 spawns, as in the locked branch above.
    cm.set_grant_child_hooks(Some(production_grant_hooks(cc)));
    if durable {
        cm.set_held_tail(Some(cc.held_tail()));
    }
    cm.set_window_ready(Some(cc.window_ready()));
    cm.set_restore(restore);
    cm.set_freeze_controller(freeze);
    let cm_ptr: *mut CompiledModule = &mut cm;
    host.set_jit_native_ctx(cm_ptr as usize);
    host.set_park_hub(cm.park_hub());
    // Reconstruct-on-thaw (DURABILITY.md §12.5 Slice 3): re-compile any units a restore rebuilt into
    // this fresh module so a native `invoke` of them runs their own code. A no-op for a fresh run (no
    // restored units); the guest is not yet running, so `define_extra` is at a quiescent point.
    let prepared =
        reconstruct_jit_units(&mut cm, host).and_then(|()| jit_durable_enter(&mut cm, host));
    if let Err(e) = prepared {
        host.set_jit_native_ctx(0);
        host.set_park_hub(0);
        return Err(e);
    }
    // Snapshot span: the low 256 KiB, matching the interp/JIT `SNAP_CAP` capture pairing — and, for a
    // durable run, its declared window and each page the guest holds past it (#1810, #2427).
    // SAFETY: `cm_ptr` is the only pointer used for this run (the same one the thunk's handlers
    // re-enter through, registered above); the run is single-threaded on this thread.
    let r = unsafe { CompiledModule::run_raw(cm_ptr, args, Some(init_mem), Some(1 << 18)) };
    // The module dies with this call — leave no dangling registration behind.
    host.set_jit_native_ctx(0);
    host.set_park_hub(0);
    let r = jit_durable_leave(&mut cm, host, r);
    r.map(|(o, bytes)| (o, jit_layout(m, host, bytes, cm.take_tail_out())))
}

/// Whether a run ended other than by returning: a trap, an exit or a host unwind. A freeze in such a
/// run leaves no residue ([`Host::leave_freeze`]).
fn ended<B>(r: &Result<(JitOutcome, B), temen_jit::JitError>) -> bool {
    !matches!(r, Ok((JitOutcome::Returned(_), _)))
}

/// Durable [`jit_cap_run`] (DURABILITY.md §12.8, #1236): a `Host` marked durable makes the run
/// durable, seeded with the **whole** residue a restore re-created on it — fibers, spawned vCPUs and
/// the root's extent, detached children — taken, as the interp's thaw consumes them. A plain host
/// leaves the run byte-identical.
///
/// Residue the JIT cannot yet re-create is refused whole (`Unsupported`), never dropped (#1690): the
/// detached children [`jit_relaunches`] refuses. The embedder then thaws on the interpreter, which
/// carries all of it.
fn jit_durable_enter(cm: &mut CompiledModule, host: &mut Host) -> Result<(), temen_jit::JitError> {
    if !host.is_durable() {
        return Ok(());
    }
    // Checked before anything is taken, so the refusal leaves the residue on the Host (as the other
    // refusals here do) for a thaw that re-grants the program, or thaws on the tree-walker.
    if !jit_relaunches(host) {
        return Err(temen_jit::JitError::Unsupported(
            "durable JIT thaw: a detached child or fork twin the JIT cannot re-create",
        ));
    }
    // #3034 — nor a kind of record this instance stood up no runtime for: the pass admits one that
    // code installed through a `Jit` grant made, which this instance hosts only under the grant's
    // hosting (#3104).
    if !reseeds(cm.reseeds(), host.residue()) {
        return Err(temen_jit::JitError::Unsupported(
            "durable JIT thaw: a record kind this run stands up no runtime for",
        ));
    }
    // Taken admitted against the compiled module's own facts, the check `set_durable` repeats: it
    // cannot refuse what this take admitted, so no residue is lost between them.
    let thaw = jit_thaw(host, cm.thaw_facts(), 0).ok_or(temen_jit::JitError::Unsupported(
        "durable JIT thaw: a residue the thaw pass refuses",
    ))?;
    cm.set_durable(thaw).map_err(|refused| {
        // Unreachable as the take is the check (and the twins were declined above), but the seed's
        // relaunch payloads hold refs on the child powerboxes this crate built: hand them back.
        // SAFETY: each payload was built by `relaunch_payload`, whose powerboxes `grant_child_release`
        // releases, and is released once, here.
        unsafe { temen_jit::release_thaw(grant_child_release, *refused.seed) };
        temen_jit::JitError::Unsupported("durable JIT thaw: a seed the compiled module refuses")
    })
}

/// #3034 — the residue a restore left on `host` (a run root's, or a captured detached child's on its
/// powerbox, #2010, #2031), taken and admitted again for the JIT against `facts`, the program it thaws:
/// each live detached child prepared for re-launch exactly as the interpreter's thaw prepares it
/// ([`relaunch_payload`]). `task` is the id its root had in the frozen run, which the vCPUs it spawned
/// name as their parent: a JIT domain's root is task 0. `None`, the residue left on `host`, if the pass
/// refuses it, which a restore against the same program never leaves.
fn jit_thaw(
    host: &mut Host,
    facts: &temen_ir::thaw::CodeFacts,
    task: u64,
) -> Option<temen_jit::JitThaw> {
    // Refused, the residue stays on `host` for the engine the caller declines to (#3034).
    let thaw = host.take_thaw(facts).ok()?;
    Some(
        thaw.rerooted(task)
            .map(|l| relaunch_payload(host, l), |_| ()),
    )
}

/// #1361 step 4 — a captured detached child a restore seeded, as a JIT re-launch payload: its program
/// resolved and its powerbox prepared by the same [`Host::prepare_detached_relaunch`] the
/// interpreter's thaw uses, then built into a shared child powerbox exactly as a spawn builds one
/// ([`grant_child`]). #2010 — it carries its own thaw, its captured children with it. #2430 — its
/// caller has checked that the JIT re-launches every one ([`jit_relaunches`]), so nothing here
/// refuses the thaw part-way, once leases are filed: a child it cannot relaunch is dropped, as the
/// interpreter drops it ([`Host::drop_restored`]).
fn relaunch_payload(host: &mut Host, l: temen_interp::LiveDetached) -> temen_jit::JitDetached {
    let launch = temen_interp::detached_launch(&l);
    let temen_interp::ThawedDetached {
        window,
        reserved_log2,
        host: mut child,
        ..
    } = l.payload;
    // #1971 — the lease the spawn filed for its window, filed again for the thawed child's end.
    let runs = window
        .page_map()
        .window_runs(temen_ir::module_null_guard(), 1u64 << reserved_log2);
    let ready = host
        .prepare_detached_relaunch(&launch, &mut child, window.page_map())
        .and_then(|r| {
            let lease = host.relaunch_lease(&mut child, r.memory_log2, runs).ok()?;
            Some((r, lease))
        });
    let Some((r, window_lease)) = ready else {
        // #2430 — not relaunched, as the interpreter's thaw drops one, whatever refused it (its
        // program no longer binds, or #2318 the process's pools have no room for its lease): with
        // what the freeze kept for it and its own captured children, and one its parent can join
        // ends with `ThreadFault`. #2465 — one its parent detached just ends. #1936 — its end post
        // is signalled with no wake: the run has not started, so its waiters' waits re-issue on the
        // thaw and read the new sequence.
        let _ = child.drop_restored(&launch, &window, false);
        return temen_jit::JitDetached::Dropped;
    };
    // #1854 — its Memory capability sees the pages its window is restored with, as a thawed root's
    // does (`jit_cap_run`).
    child.reset_cap_pages(window.page_map());
    if !host.try_grant_lane(launch.lane) {
        // As the interpreter's re-launch: a lane the thawing parent's cap no longer fits is not
        // re-drawn; the child keeps its own cap either way.
    }
    // Its own thaw, its captured children with it. Its root is task 0 in its domain, as in a JIT
    // capture: the vCPUs it spawned are re-parented from the id an interpreter capture gave it.
    let facts = temen_ir::thaw::CodeFacts::of(&*r.module);
    let Some(residue) = jit_thaw(&mut child, &facts, launch.task) else {
        debug_assert!(
            false,
            "a detached child's residue the restore admitted, refused"
        );
        let _ = child.drop_restored(&launch, &window, false);
        return temen_jit::JitDetached::Dropped;
    };
    // A thawed child's window is always a whole window, never a seed.
    let restore = jit_restore(&window).unwrap_or_default();
    // A thaw never re-launches a demand-paged child on this engine (#2438).
    let child = grant_child(host, child, 0, 0, None);
    temen_jit::JitDetached::Relaunch(Box::new(temen_jit::CapturedSeed {
        mapped_log2: r.memory_log2,
        reserved_log2,
        funcs: r.funcs,
        types: r.types,
        impl_exports: r.module.impl_exports.clone(),
        shadow: r
            .shadow
            .unwrap_or(temen_ir::durable_abi::ShadowArena::EMPTY),
        digest: launch.digest,
        image: window.bytes().to_vec(),
        restore,
        child,
        window: window_lease.map(|l| (l.budget, l.bytes, l.runs)),
        residue,
    }))
}

/// #2010 — whether the JIT can re-create every detached child a restore seeded on `host`, at every
/// depth: its program is granted, and its own powerbox's residue — its children (captured or
/// completed, #2041), its fibers (#2031) and its `thread.spawn` vCPUs — is one the JIT re-creates.
///
/// #2438 — and none is demand-paged: a durable JIT run pages no child, so its relaunch re-links no
/// pager (#2489). A paged artifact thaws on the interpreter, where it was frozen.
fn jit_relaunches(host: &Host) -> bool {
    // #3034 — and no fork twin, live or exited, at any depth: the JIT does not re-create one (#3098).
    // Nor a serve loop's frozen handlers (#1676), which only the tree-walker's serve loop adopts.
    host.thawed_twins().is_empty()
        && host.frozen_twins().is_empty()
        && host.frozen_handlers().is_empty()
        && host.thawed_detached().iter().all(|td| {
            let c = &td.payload.host;
            // Nor, in a child, a kind of record its code stands up no runtime for: the pass admits
            // one that code installed through a `Jit` grant made (#3104).
            host.durable_module_by_digest(&td.payload.digest)
                .is_some_and(|m| reseeds(temen_jit::child_reseeds(&m), c.residue()))
                && td.payload.pager.is_none()
                && jit_relaunches(c)
        })
}

/// #3034 — whether a JIT domain that re-creates the record kinds `[fibers, vcpus, detached]` re-creates
/// all of `r`.
fn reseeds(kinds: [bool; 3], r: &temen_interp::Residue) -> bool {
    let [fibers, vcpus, detached] = kinds;
    (fibers || r.fibers.is_empty())
        && (vcpus || r.vcpus.is_empty())
        && (detached || (r.detached.is_empty() && r.live_detached.is_empty()))
}

/// #1361 step 4 — the durable detached children a JIT freeze reached, onto the `Host` where the
/// interpreter's harvest leaves them: an unwound child as a [`temen_interp::CapturedDetached`] (its
/// window, its powerbox, its launch record), one that completed before the cut as a
/// [`temen_interp::FrozenDetached`] result, as is one a trap of its own ended in the cut (owner
/// decision 25), and one that never reached its poll as unreached — which the codec refuses whole
/// rather than emit part of the tree. One the freeze could not carry (`refused`) fails the run. #2010 — a captured
/// child's own children land on its powerbox the same way, and every unreached one in the tree on
/// the root's, as the oracle's recursive harvest leaves them.
fn jit_detached_leave(
    cm: &mut CompiledModule,
    host: &mut Host,
    trapped: bool,
    refused: &mut bool,
) -> Vec<temen_interp::FrozenDetached> {
    let mut unreached = Vec::new();
    let (captured, completed) =
        detached_left(cm.take_detached_harvest(), &mut unreached, trapped, refused);
    if !captured.is_empty() {
        host.set_captured_detached(captured);
    }
    if !unreached.is_empty() {
        host.set_unreached_detached(unreached);
    }
    completed
}

/// A finished child's `join` outcome from its `(result, trap)` cell — its value, or its trap (#1674);
/// `None` for a child not finished, or a trap cell that names no trap.
fn join_outcome(outcome: Option<(i64, i64)>) -> Option<Result<i64, temen_ir::thaw::TrapCode>> {
    outcome.and_then(|(result, trap)| match trap {
        0 => Some(Ok(result)),
        t => temen_interp::Trap::from_code(t).map(|t| Err(t.code())),
    })
}

/// [`jit_detached_leave`] for one domain: its captured and its completed children. The unreached ones
/// go to `unreached`, as do a non-captured child's captured children: it rides no artifact, so their
/// continuations would be lost. Its completed children are dropped, as their results can reach no
/// one.
fn detached_left(
    harvest: Vec<temen_jit::DetachedHarvest>,
    unreached: &mut Vec<temen_interp::PendingDetached>,
    trapped: bool,
    refused: &mut bool,
) -> (
    Vec<temen_interp::CapturedDetached>,
    Vec<temen_interp::FrozenDetached>,
) {
    let mut captured = Vec::new();
    let mut completed = Vec::new();
    for h in harvest {
        if h.powerbox.is_null() {
            // #2044 — a child a thaw delivered as completed, still unjoined: its outcome rides again.
            if let Some(completed_result) = join_outcome(h.outcome) {
                completed.push(temen_interp::FrozenDetached {
                    parent_task: 0,
                    slot: h.slot,
                    completed_result,
                });
            }
            continue;
        }
        // SAFETY: the harvest hands over the nursery's retained ref — one counted `Arc` to the
        // child's `Mutex<Host>`, built by `finish_child_build` — now ours.
        let child = unsafe { std::sync::Arc::from_raw(h.powerbox as *const Mutex<Host>) };
        // Owner decision 25 — a child the freeze could not carry fails the run.
        *refused |= h.refused;
        let (module, lane, names) = {
            let c = child.lock().unwrap_or_else(|e| e.into_inner());
            (c.self_module(), c.lane_cap(), c.cap_names().to_vec())
        };
        let Some(module) = module else {
            continue;
        };
        // A durable JIT run's child is never demand-paged: its op-17 thunk refuses a pager record in
        // a durable run (#2489).
        let spawn = temen_interp::DetachedSpawn {
            digest: temen_interp::module_digest(&module),
            module: std::sync::Arc::clone(&module),
            pager: None,
        };
        let (grand_captured, grand_completed) =
            detached_left(h.children, unreached, trapped, refused);
        let outcome = join_outcome(h.outcome);
        let Some(capture) = h.capture else {
            unreached.extend(grand_captured.into_iter().map(pending_detached));
            match outcome {
                Some(outcome) => completed.push(temen_interp::FrozenDetached {
                    parent_task: 0,
                    slot: h.slot,
                    completed_result: outcome,
                }),
                None => unreached.push(temen_interp::PendingDetached {
                    parent_task: 0,
                    slot: h.slot,
                    child_task: 0,
                    host: child,
                    spawn,
                    joinable: h.joinable,
                }),
            }
            continue;
        };
        // The page map the child's Memory capability kept, as the root's capture reads its own
        // (#1854): a page the guest grew or protected rides the artifact.
        let window = {
            let mut c = child.lock().unwrap_or_else(|e| e.into_inner());
            if !grand_captured.is_empty() {
                c.set_captured_detached(grand_captured);
            }
            // #2010, #2031 — what its root, fibers and vCPUs left rides its artifact too.
            leave_residue(&mut c, capture.residue, grand_completed, trapped);
            jit_layout(&module, &c, capture.image, capture.tail)
        };
        captured.push(temen_interp::CapturedDetached {
            parent_task: 0,
            slot: h.slot,
            window,
            reserved_log2: h.reserved_log2,
            host: child,
            module,
            launch: temen_interp::DetachedLaunch {
                task: 0,
                digest: spawn.digest,
                lane,
                names,
                pager: None,
                joinable: h.joinable,
            },
        });
    }
    (captured, completed)
}

/// #2010 — a captured child no artifact can carry, as the unreached record that refuses the freeze.
fn pending_detached(c: temen_interp::CapturedDetached) -> temen_interp::PendingDetached {
    temen_interp::PendingDetached {
        parent_task: c.parent_task,
        slot: c.slot,
        child_task: c.launch.task,
        host: c.host,
        spawn: temen_interp::DetachedSpawn {
            digest: c.launch.digest,
            module: c.module,
            pager: c.launch.pager,
        },
        joinable: c.launch.joinable,
    }
}

/// The freeze residue of a durable [`jit_cap_run`], handed to the embedder on the `Host` exactly where
/// the interp's freeze driver leaves it, so one `temen_snapshot::freeze(module, window, host)` serves
/// both engines. The whole residue, not just the fibers (#1690); none from a run that `trapped`. Each
/// extent in it was checked where the JIT read it (#3034): a guest's fault ended its context as a trap.
///
/// Owner decision 25 — a detached child the freeze could not carry (its window could not be read)
/// fails the run, as on the tree-walker: a run that returned ends `ThreadFault` instead, and nothing
/// is carried.
fn jit_durable_leave<B>(
    cm: &mut CompiledModule,
    host: &mut Host,
    r: Result<(JitOutcome, B), temen_jit::JitError>,
) -> Result<(JitOutcome, B), temen_jit::JitError> {
    let mut refused = false;
    let trapped = ended(&r);
    let completed = jit_detached_leave(cm, host, trapped, &mut refused);
    let residue = cm.take_durable_residue();
    // A refusal is a freeze's: a child whose window could not be re-opened at its finish in a run
    // that did not freeze is no member of a cut. The run froze iff its root unwound (its extent).
    let refused = refused && residue.root_sp.is_some();
    leave_residue(host, residue, completed, trapped || refused);
    // A run that ended for a reason of its own keeps that end.
    match r {
        Ok((JitOutcome::Returned(_), b)) if refused => {
            Ok((JitOutcome::Trapped(temen_jit::TrapKind::ThreadFault), b))
        }
        r => r,
    }
}

/// A JIT freeze's residue onto `host`, where the interpreter's freeze leaves it: a run root's, or a
/// captured detached child's on its powerbox (#2010, #2031), with the children it left completed and
/// unjoined ([`Host::leave_freeze`]). None from a run that `trapped`.
fn leave_residue(
    host: &mut Host,
    r: temen_jit::DurableResidue,
    completed: Vec<temen_interp::FrozenDetached>,
    trapped: bool,
) {
    if trapped {
        host.drop_freeze();
    } else {
        host.leave_freeze(temen_interp::Residue {
            detached: completed,
            ..r.into_raw()
        });
    }
}

/// **Code-memory compaction** for a guest-driven `Jit` domain (DESIGN.md §22): rebuild the domain's
/// *live* JIT code into a **fresh** [`CompiledModule`], reclaiming the old module's 256 MiB code
/// arena (cranelift-jit has no per-function free, so reclaim = whole-module recompaction — drop
/// the old module and its arena goes with it). Returns the fresh module for the caller to swap in
/// (register its pointer with [`Host::set_jit_native_ctx`] and run on it from now on); the old
/// module stays valid until the caller drops it.
///
/// **Quiescent-only.** The guest is suspended *inside* the module being compacted during any
/// `call.cap`, so this is **embedder-facing** — call it between runs (a REPL between prompts),
/// never from a `call.cap` handler. Asserts `!old.is_running()`.
///
/// **What is carried, and why it is transparent.** Every unit that is still reachable — either
/// occupying a `call.dyn` table slot ([`CompiledModule::installed_slots`]) or held through a
/// live `CompiledCode` handle ([`Host::jit_live_units`]) — is re-`define_extra`'d into the fresh
/// module, its `Host` unit→native pointers are remapped (so existing `CompiledCode` handles, which
/// name a `(domain, unit)` not a code address, keep invoking the right code), and any slot it
/// occupied is reproduced at the **exact** index with [`CompiledModule::install_at`] (so a funcref
/// old code already holds still resolves to it). A unit that is neither installed nor live-handled
/// is dead and is **not** carried — that is the reclaim. The handle table itself needs no edit
/// (handles are `(domain, unit)` indices, indirected through the remapped native pointers).
///
/// `base`/`entry`/`reserved_log2`/`table_reserve_log2` must be the **same** inputs the old module
/// was compiled with (the caller owns them — the same ones it passed to [`jit_cap_run`] /
/// [`CompiledModule::compile`]); the fresh module shares the parent's baked environment exactly,
/// its fuel cell included ([`CompiledModule::fuel_cell`]), which must then outlive both.
pub fn recompact_jit(
    base: &Module,
    entry: u32,
    reserved_log2: u8,
    table_reserve_log2: u8,
    host: &mut Host,
    domain: u32,
    old: &CompiledModule,
) -> Result<CompiledModule, temen_jit::JitError> {
    assert!(
        !old.is_running(),
        "recompact_jit is quiescent-only: no run may be in flight on the old module"
    );
    // Single-threaded path: the fresh module links the unlocked `cap_thunk` over a raw `Host`. A
    // *concurrent* guest must compact through [`JitSession`] (or replicate its pattern:
    // `cap_thunk_locked` over a stable `Mutex<Host>`, then [`recompact_into`]) — re-running a fresh
    // module that links the unlocked thunk under threads would race (DESIGN.md §22).
    let mut fresh = CompiledModule::compile(
        base,
        entry,
        cap_thunk,
        host as *mut Host as *mut c_void,
        reserved_log2,
        None, // resolve_module
        None, // interrupt
        old.fuel_cell(),
        None, // fast_resolver
        run_node(host),
        table_reserve_log2,
        old.reloads_fuel_cell(), // #3080 — lowered as the old code was
    )?;
    fresh.set_window_ready(Some(CapCtx::Raw(host).window_ready()));
    recompact_into(&mut fresh, host, domain, old)?;
    Ok(fresh)
}

/// Rebuild the domain's **live unit set** into an already-compiled `fresh` module: carry every unit
/// still reachable (held through a live `CompiledCode` handle, [`Host::jit_live_units`], **or**
/// occupying a `call.dyn` slot of `old`), re-`define_extra` it, remap the `Host` unit→native record
/// (so existing handles keep resolving), and reproduce occupied slots at their **exact** index. The
/// thunk/ctx `fresh` is compiled with (locked vs raw) is the caller's choice — this is the
/// thunk-agnostic half of compaction, shared by [`recompact_jit`] (raw) and [`JitSession`] (locked,
/// concurrency-capable). Quiescent-only.
pub fn recompact_into(
    fresh: &mut CompiledModule,
    host: &mut Host,
    domain: u32,
    old: &CompiledModule,
) -> Result<(), temen_jit::JitError> {
    // The set of live table slots in the OLD module, keyed by the unit's natural-entry code so we
    // can rejoin slot → owning unit below (a unit may, in principle, occupy more than one slot).
    let mut code_to_slots: std::collections::HashMap<u64, Vec<u32>> =
        std::collections::HashMap::new();
    for (slot, code, _type_id) in old.installed_slots() {
        code_to_slots.entry(code).or_default().push(slot);
    }
    // Carry every unit that is still reachable: live-handled OR occupying a slot. (A slot can be
    // occupied by a unit whose handle was already released — a redefinition survivor — so the two
    // sources are unioned, not either alone.)
    let mut keep: Vec<u32> = host.jit_live_units(domain);
    for unit in 0..host.jit_unit_count(domain) {
        let (install_code, _) = host.jit_unit_install(domain, unit);
        if install_code != 0
            && code_to_slots.contains_key(&(install_code as u64))
            && !keep.contains(&unit)
        {
            keep.push(unit);
        }
    }
    keep.sort_unstable();
    keep.dedup();

    for unit in keep {
        // The unit's OLD natural-entry pointer — used to find the slot(s) it occupied — read
        // *before* we overwrite the Host's record with the fresh pointers.
        let (old_install_code, _) = host.jit_unit_install(domain, unit);
        let Some(funcs) = host.jit_unit_funcs(domain, unit) else {
            continue; // no IR retained (cannot happen for a compiled unit) — skip defensively
        };
        let types = host.jit_unit_types(domain, unit).unwrap_or_default();
        let defs = fresh.define_extra(&funcs, &types)?;
        let d = defs[0];
        host.set_jit_unit_native(domain, unit, d.tramp as usize, d.code as usize, d.type_id);
        if let Some(slots) = code_to_slots.get(&(old_install_code as u64)) {
            for &slot in slots {
                // Exact-slot reproduction: a funcref old code holds keeps resolving to this unit.
                fresh.install_at(slot, d.code, d.type_id);
            }
        }
    }
    Ok(())
}

/// **Reconstruct-on-thaw** for a durable guest-`Jit` domain (DURABILITY.md §12.5 Slice 3): after
/// [`temen_snapshot::restore`] rebuilds each domain's units (interpreter funcs; native code reset to
/// `0` — the units' IR rode the artifact, not their process-local code pointers, §12.5 Slice 2),
/// re-compile each **live-handled** unit into the thaw run's `cm` and re-register its native
/// trampoline. A native `invoke` of a restored unit then runs its own code, not just the
/// interpreter reference. Every re-granted domain is walked ([`Host::jit_domain_count`]); this is
/// the cold-start twin of [`recompact_into`] (which sources from a live *old* module).
///
/// **Quiescent-only.** Call after `cm` is compiled and its native ctx registered, before
/// re-entering the guest. [`jit_cap_run`] runs it transparently, so an embedder that thaws through
/// `jit_cap_run` needs no extra call — and a *fresh* run (no restored units) is a no-op, since a
/// just-granted domain holds no live `CompiledCode` handle.
///
/// **Scope.** The `invoke` path (live `CompiledCode` handles) **and** the B2 `install` path: a
/// unit occupying a `call.dyn` table slot ([`Host::jit_installs`]) is compiled and its slot
/// reproduced at the exact index ([`CompiledModule::install_at`]), so a `call.dyn` through an
/// installed slot resolves after a thaw (DURABILITY.md §12.5 install-durability) — the interpreter
/// re-applies the same occupancy when it builds the run's dispatch table. An installed unit whose
/// `CompiledCode` handle was already released is still carried (union of live + installed), like
/// [`recompact_into`]'s `keep`.
///
/// # Safety
/// `cm` must be the run's live [`CompiledModule`] (the one whose native ctx is registered in
/// `host`); `define_extra` requires `!cm.is_running()`, which holds at this quiescent thaw point.
pub fn reconstruct_jit_units(
    cm: &mut CompiledModule,
    host: &mut Host,
) -> Result<(), temen_jit::JitError> {
    for domain in 0..host.jit_domain_count() {
        let installs = host.jit_installs(domain);
        // Carry every reachable unit: live-handled (the `invoke` path) unioned with installed (a
        // slot occupant whose handle may have been released — the redefinition-survivor case).
        let mut keep = host.jit_live_units(domain);
        for &(_, unit) in &installs {
            if !keep.contains(&unit) {
                keep.push(unit);
            }
        }
        keep.sort_unstable();
        keep.dedup();
        for unit in keep {
            let Some(funcs) = host.jit_unit_funcs(domain, unit) else {
                continue; // no IR retained (cannot happen for a restored unit) — skip defensively
            };
            let types = host.jit_unit_types(domain, unit).unwrap_or_default();
            let defs = cm.define_extra(&funcs, &types)?;
            let d = defs[0];
            host.set_jit_unit_native(domain, unit, d.tramp as usize, d.code as usize, d.type_id);
        }
        // Reproduce the B2 install slots (the unit's natural-ABI entry + type id are now registered).
        for (slot, unit) in installs {
            let (install_code, type_id) = host.jit_unit_install(domain, unit);
            if install_code != 0 {
                cm.install_at(slot, install_code as *const u8, type_id);
            }
        }
    }
    Ok(())
}

/// A long-lived **guest-driven JIT REPL session** over one domain (DESIGN.md §22): the persistent
/// `CompiledModule` + window an embedder re-enters once per prompt, with **automatic compaction**
/// when code-arena occupancy crosses a watermark. This is the auto-trigger policy that turns the
/// [`recompact_jit`] primitive into a usable long-session story — the missing piece between
/// "compaction works if you call it" and "a REPL never exhausts the 256 MiB arena."
///
/// Each [`Self::run_prompt`] runs the guest entry over the **carried window** (the prior prompt's
/// final low bytes seed the next, so guest heap/global state persists across prompts) with the
/// module registered for the `Jit` capability's mid-run re-entry (`compile`/`invoke`/`install`,
/// exactly as [`jit_cap_run`]). After the prompt returns — a **quiescent** point, the guest no
/// longer suspended — if [`CompiledModule::extra_byte_count`] has reached `watermark` code bytes, the session
/// rebuilds the domain's live code into a fresh module ([`recompact_jit`]) and drops the old one,
/// reclaiming its arena. Because compaction is transparent (live slots + handles are preserved,
/// see `recompact_jit`), the guest never observes it.
///
/// **Concurrency.** The session **owns** the `Host` behind a boxed `Mutex` (stable address) and bakes
/// [`cap_thunk_locked`], so a **multi-threaded** guest's worker `call.cap`s (incl. threaded
/// `Jit.compile`, DESIGN.md §22) serialize correctly — and compaction (a quiescent, between-prompts
/// operation) rebuilds the module with the **same** locked thunk, so the next multi-threaded prompt
/// stays sound. A single-threaded guest pays only an uncontended lock per `call.cap`, negligible for
/// an interactive REPL driver (the perf-critical single-run path is [`jit_cap_run`], which stays
/// unlocked). Retrieve the host with [`Self::into_host`].
///
/// # Lifetime contract
/// The boxed `Mutex<Host>`'s heap address is baked into the compiled code as the `call.cap` ctx (at
/// construction and at every recompaction); the `Box` keeps it stable across `JitSession` moves.
pub struct JitSession {
    base: Module,
    entry: u32,
    reserved_log2: u8,
    table_reserve_log2: u8,
    domain: u32,
    /// Auto-compact once `cm.extra_byte_count() >= watermark` **code bytes** (checked after each
    /// prompt, at the quiescent point) — a byte-accurate trigger, so a few large units fire it the
    /// same as many tiny ones. `0` disables auto-compaction (the embedder may still call
    /// [`Self::compact`] by hand).
    watermark: usize,
    cm: CompiledModule,
    /// The session-owned powerbox, boxed so its address is stable (baked as the `call.cap` ctx) and
    /// behind a `Mutex` so a multi-threaded guest's concurrent `call.cap`s serialize.
    host: Box<Mutex<Host>>,
    /// #2113 — the fuel cell the session's code charges, boxed so its address is stable (baked at
    /// construction and at every recompaction): each prompt re-arms it from the session's node.
    fuel: Box<temen_jit::FuelCell>,
    /// The carried guest window (low `SNAP` bytes), seeding each prompt and updated from its result.
    window: Vec<u8>,
    /// How many times this session has auto-compacted (observability / tests).
    compactions: usize,
}

/// The window snapshot span carried across prompts — matches the interp/JIT `SNAP_CAP` pairing
/// ([`jit_cap_run`]).
const SESSION_SNAP: usize = 1 << 18;

impl JitSession {
    /// Build a session that **takes ownership** of `host`: compile `base` (entry `func`) long-lived
    /// with the `Jit` ctx baked to the session's boxed `Mutex<Host>`, ready to run prompts on
    /// `domain` (the [`grant_jit`]-returned domain). `watermark` is the auto-compaction threshold in
    /// **code bytes** ([`CompiledModule::extra_byte_count`]; `0` = manual only). Pass the **same**
    /// `reserved_log2`/`table_reserve_log2` you
    /// grant the cap with. Recover the host via [`Self::into_host`].
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        base: &Module,
        entry: u32,
        reserved_log2: u8,
        table_reserve_log2: u8,
        domain: u32,
        watermark: usize,
        host: Host,
    ) -> Result<JitSession, temen_jit::JitError> {
        let node = run_node(&host);
        let host = Box::new(Mutex::new(host));
        let ctx = &*host as *const Mutex<Host> as *mut c_void;
        let mut fuel = temen_jit::FuelCell::fixed(0);
        let mut cm = CompiledModule::compile(
            base,
            entry,
            cap_thunk_locked,
            ctx,
            reserved_log2,
            None, // resolve_module
            None, // interrupt
            Some(&mut *fuel as *mut _),
            None, // fast_resolver
            node,
            table_reserve_log2,
            false,
        )?;
        cm.set_window_ready(Some(CapCtx::Locked(&*host).window_ready()));
        Ok(JitSession {
            base: base.clone(),
            entry,
            reserved_log2,
            table_reserve_log2,
            domain,
            watermark,
            cm,
            host,
            fuel,
            window: vec![0u8; SESSION_SNAP],
            compactions: 0,
        })
    }

    /// Run the guest entry on `args` over the carried window, then auto-compact if the watermark is
    /// reached. Returns the prompt's [`JitOutcome`]; the window snapshot is retained for the next
    /// prompt (read it via [`Self::window`]). `args` is the raw i64-slot ABI (e.g. the `Jit` handle
    /// followed by the guest's own arguments). The guest may spawn threads (its worker `call.cap`s
    /// serialize through the session's `Mutex<Host>`).
    pub fn run_prompt(&mut self, args: &[i64]) -> Result<JitOutcome, temen_jit::JitError> {
        let cm_ptr: *mut CompiledModule = &mut self.cm;
        {
            let mut h = self.host.lock().unwrap_or_else(|e| e.into_inner());
            // #2113 — each prompt is an activation over a fresh window: the session's node pays for
            // it and its main vCPU, and its code draws the default fuel from it.
            let window = RootWindow::fresh(&self.base, self.reserved_log2);
            let Some(node) = h.begin_activation(temen_interp::DEFAULT_FUEL, window) else {
                // #2268 — a prompt the process has no room for does not start.
                return Ok(JitOutcome::Trapped(TrapKind::ThreadFault));
            };
            self.fuel.rearm(Some(Arc::new(HostNode(node))));
            h.set_jit_native_ctx(cm_ptr as usize);
        }
        // SAFETY: `cm_ptr` is the only pointer used for this run and the one the thunk's handlers
        // re-enter through (registered above); the run's vCPU threads serialize their `call.cap`s
        // through the session's `Mutex<Host>`; `self.cm` is not moved during the call (we hold
        // `&mut self`, and `run_raw` keeps no live reference across the guarded call).
        let r = unsafe {
            CompiledModule::run_raw(cm_ptr, args, Some(&self.window), Some(SESSION_SNAP))
        };
        self.host
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .set_jit_native_ctx(0);
        self.fuel.rearm(None); // what the prompt drew and did not burn goes back to its node
        let (out, mem) = r?;
        self.window = mem;
        if self.watermark != 0 && self.cm.extra_byte_count() >= self.watermark {
            self.compact()?;
        }
        Ok(out)
    }

    /// Force a compaction now (the embedder's manual trigger; [`Self::run_prompt`] calls it
    /// automatically at the watermark). Quiescent — only valid between prompts. The fresh module
    /// bakes the **same** locked thunk over the session's `Mutex<Host>`, so a subsequent
    /// multi-threaded prompt stays sound.
    pub fn compact(&mut self) -> Result<(), temen_jit::JitError> {
        assert!(
            !self.cm.is_running(),
            "JitSession::compact is quiescent-only: no prompt may be in flight"
        );
        let ctx = &*self.host as *const Mutex<Host> as *mut c_void;
        let node = run_node(&self.host.lock().unwrap_or_else(|e| e.into_inner()));
        let mut fresh = CompiledModule::compile(
            &self.base,
            self.entry,
            cap_thunk_locked,
            ctx,
            self.reserved_log2,
            None, // resolve_module
            None, // interrupt
            Some(&mut *self.fuel as *mut _),
            None, // fast_resolver
            node,
            self.table_reserve_log2,
            self.cm.reloads_fuel_cell(), // #3080 — lowered as the old code was
        )?;
        fresh.set_window_ready(Some(CapCtx::Locked(&*self.host).window_ready()));
        {
            let mut host = self.host.lock().unwrap_or_else(|e| e.into_inner());
            recompact_into(&mut fresh, &mut host, self.domain, &self.cm)?;
        }
        self.cm = fresh;
        self.compactions += 1;
        Ok(())
    }

    /// Recover the owned `Host` (e.g. to read captured stdout) after the session ends.
    pub fn into_host(self) -> Host {
        (*self.host).into_inner().unwrap_or_else(|e| e.into_inner())
    }

    /// Seed `bytes` into the carried guest window at `off` before the next prompt — e.g. a
    /// submitted-IR blob the guest `call.cap compile`s, or argv/env/data a REPL hands the first
    /// prompt. Persists like any window state (each prompt seeds from, and writes back to, the
    /// carried window). Out-of-range writes are clamped to the window.
    pub fn seed_window(&mut self, off: usize, bytes: &[u8]) {
        let end = (off + bytes.len()).min(self.window.len());
        if off < end {
            self.window[off..end].copy_from_slice(&bytes[..end - off]);
        }
    }

    /// The carried guest window (low [`SESSION_SNAP`] bytes) as of the last prompt.
    pub fn window(&self) -> &[u8] {
        &self.window
    }

    /// Current code-arena occupancy in **code bytes** ([`CompiledModule::extra_byte_count`]) — the
    /// quantity the `watermark` is compared against.
    pub fn occupancy(&self) -> usize {
        self.cm.extra_byte_count()
    }

    /// How many auto/manual compactions have run over this session's life.
    pub fn compactions(&self) -> usize {
        self.compactions
    }
}

/// The §9/D45 **devirtualized `call.cap` fast-path resolver** for the production powerbox. It claims
/// only the **window-independent, authority-checked** hot op — `Clock.now` — so
/// it takes the register-to-register fast path; every other op (all *window-touching* ones —
/// `Memory`/`Stream`/`SharedRegion`/`IoRing` — and any multi-result or arity-mismatched op) returns
/// `null`, so the generic [`cap_thunk`] handles it unchanged.
///
/// **Safety / authority is preserved by construction:** the specialized fns delegate to the *same*
/// [`Host::cap_dispatch_slots`] the generic thunk uses (with `gm = None`, since these ops never touch
/// the guest window), so the I2 authority check — a forged/closed/wrong-type handle is an inert
/// `CapFault` — and the op semantics are byte-identical to the generic path. The win is only the
/// leaner JIT→host boundary (args/result in registers, no stack marshalling, no runtime `(type_id,
/// op)` dispatch). The arity gate (`n_args`/`n_res`) prevents a C-ABI mismatch if a frontend emits a
/// `call.cap` to one of these ops with an unexpected signature.
///
/// Pass it to [`temen_jit::compile_and_run_with_host_fast`] /
/// [`temen_jit::compile_and_run_with_host_interruptible_fast`]; [`run_powerbox`] uses it automatically.
///
/// **Parking pin (DESIGN.md §12):** a *parkable* registration — any `cap_id::HOST_PROC` entry, and
/// the test-only `cap_id::BLOCKING` exerciser — must **never** be claimed here. The D45 contract
/// bakes the returned address at compile time and completes in registers; a handler that can answer
/// `Pending` needs the generic thunk's full dispatch (completion mint + park). Adding a `HOST_PROC`
/// or `BLOCKING` arm to this match is a design violation, not an optimization
/// (`fast_cap.rs::resolver_never_claims_parkable_ifaces` pins it).
///
/// # Safety
/// Honours the [`temen_jit::FastCapResolver`] contract: `ctx` (passed to the returned fns) is a live
/// `*mut Host`; the returned fns gate on the supplied arity and stay valid for the run.
pub unsafe extern "C" fn fast_cap_resolver(
    type_id: u32,
    op: u32,
    n_args: u32,
    n_res: u32,
) -> *const c_void {
    use temen_interp::cap_id;
    match (type_id, op, n_args, n_res) {
        (cap_id::CLOCK, 0, 0, 1) => fast_clock_now as *const c_void,
        _ => std::ptr::null(),
    }
}

/// `Clock.now() -> i64` (iface 2, op 0, no args) on the fast path.
///
/// Uses [`temen_interp::Host::fast_clock_now`] — an authority-checked, **allocation-free** inline read
/// (ISSUES.md I12), so this is genuinely cheaper than the generic dispatch, not just a leaner JIT→host
/// boundary. Falls back to [`fast_dispatch`] (the full slot dispatch) when a W1 record/replay tape is
/// active, so the clock crossing is still taped/served faithfully.
///
/// # Safety
/// `vm` is the caller's live context, whose powerbox `vm.cap_ctx` is a live `*mut Host` — the
/// [`temen_jit::FastCapResolver`] contract (#2534).
unsafe extern "C" fn fast_clock_now(vm: &temen_jit::VmCtx, handle: i32) -> i64 {
    let ctx = vm.cap_ctx;
    let host = &mut *(ctx as *mut Host);
    match host.fast_clock_now(handle) {
        Some(Ok(ns)) => ns,
        Some(Err(t)) => {
            vm.raise(t.code());
            0
        }
        // A W1 tape is active — take the full path so the input is recorded/replayed.
        None => fast_dispatch(ctx, temen_interp::cap_id::CLOCK, 0, handle, &[], vm),
    }
}

/// Shared body for the fast-path fns: drive the **same** [`Host::cap_dispatch_slots`] the generic
/// thunk uses (so the authority check + semantics are identical), with no window (`gm = None` — these
/// ops never touch the guest window). The register args are already collected in `args`; the single
/// result is returned and a trap raised exactly as [`cap_thunk`] raises it.
///
/// # Safety
/// `ctx` is a live `*mut Host`; `vm` is the caller's live context.
#[inline]
unsafe fn fast_dispatch(
    ctx: *mut c_void,
    type_id: u32,
    op: u32,
    handle: i32,
    args: &[i64],
    vm: &temen_jit::VmCtx,
) -> i64 {
    let host = &mut *(ctx as *mut Host);
    let mut out = [0];
    match host.cap_dispatch_slots(type_id, op, handle, args, &mut out, None) {
        Ok(()) => out[0],
        Err(t) => {
            vm.raise(t.code()); // #1735: the host's own trap, as `cap_thunk` reports it
            0
        }
    }
}

/// The §14 **module resolver** for the JIT's nesting runtime: resolve a guest's `Module` handle
/// (granted by [`Host::grant_module`]) to the module's code/data so the runtime can compile and spawn
/// a **separate-module child** (`instantiate_module` & friends). Pass it (with the same `Host` ctx as
/// [`cap_thunk`]) to `compile_and_run_capture_reserved_with_host_ex`. Deliberately not routed through
/// `call.cap` dispatch: it yields host pointers, which must never be guest-reachable.
///
/// # Safety
/// `ctx` is the live `*mut Host` (the same as the cap thunk's); `out` is a writable
/// [`temen_jit::ResolvedModule`]. The `Host` must outlive the run (it owns the resolved views).
pub unsafe extern "C" fn module_resolver(
    ctx: *mut c_void,
    handle: i32,
    out: *mut temen_jit::ResolvedModule,
) -> i32 {
    resolve_module_into(&*(ctx as *const Host), handle, out)
}

/// [`module_resolver`] for the **locked** cap-context shape ([`CapCtx::Locked`]): `ctx` is the
/// `*const Mutex<Host>` the locked thunk takes. Same views, taken under the lock.
///
/// # Safety
/// As [`module_resolver`], with `ctx` the live `*const Mutex<Host>` of the run.
pub unsafe extern "C" fn module_resolver_locked(
    ctx: *mut c_void,
    handle: i32,
    out: *mut temen_jit::ResolvedModule,
) -> i32 {
    let host = (*(ctx as *const Mutex<Host>))
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    resolve_module_into(&host, handle, out)
}

/// The body of both resolvers: fill `out` with the module a spawn's operand names and what its grant
/// records ([`Host::resolve_module_parts`]), `1`; `0` for a forged/closed/wrong handle.
///
/// # Safety
/// `out` is a writable [`temen_jit::ResolvedModule`].
unsafe fn resolve_module_into(
    host: &Host,
    handle: i32,
    out: *mut temen_jit::ResolvedModule,
) -> i32 {
    match host.resolve_module_parts(handle) {
        Some((m, memory_log2, shadow, durable, digest)) => {
            *out = temen_jit::ResolvedModule {
                module: m,
                memory_log2,
                shadow,
                durable,
                digest,
            };
            1
        }
        None => 0,
    }
}

/// #1234 — the `Mutex<Host>`-ctx twin of a §14 child hook. Every hook below reaches the run's
/// **parent** host through the ctx the run baked into its `call.cap` sites, and there are two shapes
/// for that one pointer: a single-threaded run bakes a raw `*mut Host` (with [`cap_thunk`]), a
/// concurrent one a `*const Mutex<Host>` (with [`cap_thunk_locked`]) — the same split that keeps the
/// D45 fast path off the locked arm, for the same reason. The pointer cannot say which it is, so the
/// shape has to be chosen where the thunk is: [`production_grant_hooks`] takes `locked` and hands
/// back the matching family. Each locked hook takes the lock and delegates to its raw twin, so there
/// is one implementation of every hook, not two. (The §14 thunks are reached straight from emitted
/// code, not through `cap_thunk_locked`, so the lock is free when these run.)
macro_rules! locked_parent_hook {
    ($name:ident, $raw:ident, ($($a:ident: $t:ty),* $(,)?) -> $r:ty) => {
        /// # Safety
        /// `ctx` is the concurrent run's live `*const Mutex<Host>`; every other argument is its
        /// raw twin's.
        pub unsafe extern "C" fn $name(ctx: *mut c_void, $($a: $t),*) -> $r {
            let m = &*(ctx as *const Mutex<Host>);
            let mut g = m.lock().unwrap_or_else(|e| e.into_inner());
            let raw = &mut *g as *mut Host as *mut c_void;
            $raw(raw, $($a),*)
        }
    };
}

locked_parent_hook!(
    grant_detached_child_build_locked,
    grant_detached_child_build,
    (
        mem_base: *mut u8,
        mem_size: u64,
        grants_ptr: u64,
        grants_n: u64,
        child_size: u64,
        budget: i32,
        bytes: u64,
        runs: u64,
        lane: i64,
        pager: u32,
        out: *mut temen_jit::GrantChild,
        vm: &temen_jit::VmCtx,
    ) -> i32
);
locked_parent_hook!(
    budget_mem_take_locked,
    budget_mem_take,
    (budget: i32, bytes: u64, runs: u64, lane: *mut i64) -> i64
);
locked_parent_hook!(
    grant_list_check_locked,
    grant_list_check,
    (
        mem_base: *mut u8,
        mem_size: u64,
        grants_ptr: u64,
        grants_n: u64,
        vm: &temen_jit::VmCtx,
    ) -> i32
);
locked_parent_hook!(
    budget_mem_give_locked,
    budget_mem_give,
    (child: *mut c_void, budget: i32, bytes: u64, runs: u64) -> ()
);
locked_parent_hook!(lane_give_locked, lane_give, (lane: i64) -> ());
locked_parent_hook!(pager_admit_locked, pager_admit, (export: u32) -> i32);
locked_parent_hook!(
    premap_admit_locked,
    premap_admit,
    (region: i32, child_off: u64, child_size: u64, vm: &temen_jit::VmCtx) -> i32
);
locked_parent_hook!(
    premap_stage_locked,
    premap_stage,
    (child_ctx: *mut c_void, region: i32, child_off: u64) -> i32
);
locked_parent_hook!(
    child_bind_imports_locked,
    child_bind_imports,
    (child_ctx: *mut c_void, module: i64) -> i32
);
locked_parent_hook!(
    child_offer_mint_locked,
    child_offer_mint,
    (child_ctx: *mut c_void, export: i64) -> i32
);
locked_parent_hook!(
    child_grant_locked,
    child_grant,
    (child_ctx: *mut c_void, handle: i64, vm: &temen_jit::VmCtx) -> i32
);

/// #1234 — **the parent host a run baked into its `call.cap` sites, together with the shape it
/// baked.** A single-threaded run bakes a raw `*mut Host` decoded by [`cap_thunk`]; a concurrent one
/// bakes a `*const Mutex<Host>` decoded by [`cap_thunk_locked`]. The two thunks differ in more than
/// a lock (the locked one must not hold its guard across anything that re-enters guest code — the
/// serve loop, `Jit.invoke`, the §3.6 caller transport), so the split is load-bearing and stays.
///
/// What does not have to stay is *deducing* the shape at each use. The thunk never got it wrong —
/// it and its ctx are arguments to the same `CompiledModule::compile` call. The §14 child hooks
/// did: they were registered separately and decoded a pointer chosen elsewhere, so when the run had
/// picked the other shape they read a lock header as a `Host`. Threading one value through both
/// sites makes the pair a fact rather than a convention.
#[derive(Clone, Copy)]
pub enum CapCtx {
    /// A single-threaded run: the raw host, decoded by [`cap_thunk`].
    Raw(*mut Host),
    /// A concurrent run: the per-domain lock cell, decoded by [`cap_thunk_locked`].
    Locked(*const Mutex<Host>),
}

impl CapCtx {
    /// The thunk that decodes this shape — pass it and [`CapCtx::ptr`] to the same compile.
    pub fn thunk(self) -> temen_jit::CapThunk {
        match self {
            CapCtx::Raw(_) => cap_thunk,
            CapCtx::Locked(_) => cap_thunk_locked,
        }
    }

    /// The opaque pointer to bake, valid only for [`CapCtx::thunk`] and the hook family
    /// [`production_grant_hooks`] returns for this same value.
    pub fn ptr(self) -> *mut c_void {
        match self {
            CapCtx::Raw(h) => h as *mut c_void,
            CapCtx::Locked(m) => m as *mut c_void,
        }
    }

    fn is_locked(self) -> bool {
        matches!(self, CapCtx::Locked(_))
    }

    /// Run `f` over the host this names, through its lock when it is the concurrent shape.
    ///
    /// # Safety
    /// The host is live, and a raw one is touched by no one else for the call.
    unsafe fn with_host<R>(self, f: impl FnOnce(&mut Host) -> R) -> R {
        match self {
            CapCtx::Raw(h) => f(&mut *h),
            CapCtx::Locked(m) => f(&mut (*m).lock().unwrap_or_else(|e| e.into_inner())),
        }
    }

    /// The #1810, #2427 held-tail hook for this shape, with its ctx.
    fn held_tail(self) -> (temen_jit::HeldTail, *mut c_void) {
        let f: temen_jit::HeldTail = match self {
            CapCtx::Raw(_) => cap_held_tail,
            CapCtx::Locked(_) => cap_held_tail_locked,
        };
        (f, self.ptr())
    }

    /// #2025 — the root window's [`temen_jit::WindowReady`] in this shape ([`window_aliases`]): its
    /// page map takes its read-only pages (#2268), and a durable thaw's §13 pages are aliased back
    /// onto their regions.
    fn window_ready(self) -> (temen_jit::WindowReady, *mut c_void) {
        let f: temen_jit::WindowReady = match self {
            CapCtx::Raw(_) => window_ready,
            CapCtx::Locked(_) => premap_apply,
        };
        (f, self.ptr())
    }
}

/// [`premap_apply`] over a raw host: a single-threaded run's root window.
///
/// # Safety
/// `ctx` is the run's live `*mut Host`; `[base, base+reserved)` its live reservation; `ro` points at
/// `n_ro` ranges.
unsafe extern "C" fn window_ready(
    ctx: *mut c_void,
    base: *mut u8,
    mapped: u64,
    reserved: u64,
    ro: *const [u64; 2],
    n_ro: usize,
    shadow: temen_interp::ShadowArena,
) -> i32 {
    let ro = ranges(ro, n_ro);
    window_aliases(&mut *(ctx as *mut Host), base, mapped, reserved, ro, shadow)
}

/// The `n` ranges a [`temen_jit::WindowReady`] hook is handed at `ro`.
///
/// # Safety
/// `ro` points at `n` live ranges, or `n` is `0`.
unsafe fn ranges<'a>(ro: *const [u64; 2], n: usize) -> &'a [[u64; 2]] {
    if n == 0 {
        &[]
    } else {
        std::slice::from_raw_parts(ro, n)
    }
}

/// [`temen_jit::HeldTail`] over a raw host: [`Host::cap_held_tail`].
///
/// # Safety
/// `ctx` is the run's live `*mut Host`.
unsafe fn cap_held_tail(ctx: *mut c_void, base: usize, mapped: u64) -> Vec<u64> {
    (*(ctx as *const Host)).cap_held_tail(base, mapped)
}

/// [`cap_held_tail`] over a locked host (the run's vCPUs are joined by the time it is asked).
///
/// # Safety
/// `ctx` is the run's live `*const Mutex<Host>`.
unsafe fn cap_held_tail_locked(ctx: *mut c_void, base: usize, mapped: u64) -> Vec<u64> {
    (*(ctx as *const Mutex<Host>))
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .cap_held_tail(base, mapped)
}

/// #1944 slice 3 — a budget node as the JIT sees it: a [`temen_jit::FuelCell`] draws from it and
/// hands back what it did not burn, and a domain charges its threads (#2001) and fibers (#2112) to
/// it.
struct HostNode(temen_interp::NodeRef);

impl temen_jit::BudgetNode for HostNode {
    fn draw(&self) -> Option<u64> {
        self.0.draw()
    }
    fn give_back(&self, unspent: u64) {
        self.0.give_back(unspent)
    }
    fn take_exact(&self, n: u64) -> Option<bool> {
        self.0.take_exact(n)
    }
    fn room(&self) -> i64 {
        self.0.fuel_room()
    }
    fn charge_vcpu(&self) -> bool {
        self.0.charge_vcpu()
    }
    fn rebuild_vcpu(&self) -> bool {
        self.0.rebuild_vcpu()
    }
    fn vcpu_ended(&self) {
        self.0.vcpu_ended()
    }
    fn charge_fiber(&self) -> bool {
        self.0.charge_fiber()
    }
    fn force_fiber(&self) {
        self.0.force_fiber()
    }
    fn fiber_ended(&self) {
        self.0.fiber_ended()
    }
}

/// #1944 slice 3 — a detached child's [`temen_jit::ChildBudgetNode`] over its powerbox (always the
/// shared form): its own node, the budget that paid for its window.
unsafe fn child_budget_node(ctx: *mut c_void) -> Option<Arc<dyn temen_jit::BudgetNode>> {
    let node = (*(ctx as *const Mutex<Host>))
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .own_node();
    Some(Arc::new(HostNode(node)))
}

/// #1834, #2427, #2441 — the window a run started from `init` restores, as the JIT re-establishes it
/// ([`temen_jit::CompiledModule::set_restore`]): `None` for a fresh run's seed
/// ([`temen_interp::MemLayout::is_seed`]), whose window lays the module's data segments; else `init`
/// as a thaw's whole window, under its page map — one protection per codec page of its bytes — with
/// each page it holds past them.
fn jit_restore(init: &temen_interp::MemLayout) -> Option<temen_jit::WindowRestore> {
    if init.is_seed() {
        return None;
    }
    let prots = init.dense_prots().into_iter().map(window_prot).collect();
    let tail = init
        .tail_pages()
        .into_iter()
        .map(|(off, p, bytes)| temen_jit::TailPage {
            off,
            prot: window_prot(p),
            bytes: bytes.map(<[u8]>::to_vec),
        })
        .collect();
    Some(temen_jit::WindowRestore {
        prots,
        tail,
        held: init.page_map().held_span(),
    })
}

/// A captured page's protection as the JIT window re-applies it.
fn window_prot(p: temen_interp::CapturedProt) -> temen_jit::WindowProt {
    match p {
        temen_interp::CapturedProt::Ro => temen_jit::WindowProt::Ro,
        temen_interp::CapturedProt::Unmapped => temen_jit::WindowProt::Unmapped,
        // A §13 alias starts as the window's own page; `Host::apply_premap` re-aliases it (#2025).
        temen_interp::CapturedProt::Rw | temen_interp::CapturedProt::Backed { .. } => {
            temen_jit::WindowProt::Rw
        }
    }
}

/// #1810 — a JIT run's window image in the interpreter's capture form: its bytes, each page it holds
/// past them (#2427: a durable run's `tail`), and the window's page map, the NULL guard added
/// ([`Host::capture_window_layout`]). One form for both engines; an embedder freezes it with
/// `temen_snapshot::freeze_layout`, which keeps the page map.
fn jit_layout(
    m: &Module,
    host: &Host,
    bytes: Vec<u8>,
    tail: Vec<(u64, Vec<u8>)>,
) -> temen_interp::MemLayout {
    let mapped = m.memory.as_ref().map_or(0, |mc| 1u64 << mc.size_log2);
    host.capture_window_layout(mapped, temen_ir::module_null_guard(), bytes, tail)
}

/// The production §14 child hooks for a run with this cap ctx: the family that decodes `ctx`'s shape
/// (see [`locked_parent_hook`]) *and* `ctx` itself as `parent_ctx`, so a hook can never be handed a
/// pointer it does not know how to read. `release` and `register_serve` take the *child* ctx (always
/// a shared `Arc<Mutex<Host>>`), so they are the same function either way.
pub fn production_grant_hooks(ctx: CapCtx) -> temen_jit::GrantChildHooks {
    let locked = ctx.is_locked();
    // D66 — the parent's lane coordinates, read now (before any guest runs): the run's own lane, which
    // its domain's vCPUs and its children's tasks draw on; and its driver's workers, the most its
    // child pool holds (#1991).
    // SAFETY: `ctx` is the live parent host in the shape it declares (the contract of this fn).
    let (parent_domain, parent_lane_cap, workers) = unsafe {
        match ctx {
            CapCtx::Raw(h) => ((*h).domain_id(), (*h).lane_cap(), (*h).workers()),
            CapCtx::Locked(m) => {
                let g = (*m).lock().unwrap_or_else(|e| e.into_inner());
                (g.domain_id(), g.lane_cap(), g.workers())
            }
        }
    };
    temen_jit::GrantChildHooks {
        parent_domain,
        parent_lane_cap,
        workers,
        build_detached: if locked {
            grant_detached_child_build_locked
        } else {
            grant_detached_child_build
        },
        check_grants: if locked {
            grant_list_check_locked
        } else {
            grant_list_check
        },
        budget_mem_take: if locked {
            budget_mem_take_locked
        } else {
            budget_mem_take
        },
        budget_mem_give: if locked {
            budget_mem_give_locked
        } else {
            budget_mem_give
        },
        child_ended,
        child_end_signal,
        lane_give: if locked { lane_give_locked } else { lane_give },
        premap_admit: if locked {
            premap_admit_locked
        } else {
            premap_admit
        },
        premap_stage: if locked {
            premap_stage_locked
        } else {
            premap_stage
        },
        premap_apply,
        held_tail: cap_held_tail_locked,
        budget_node: child_budget_node,
        pager_admit: if locked {
            pager_admit_locked
        } else {
            pager_admit
        },
        page_miss,
        release: grant_child_release,
        bind_imports: if locked {
            child_bind_imports_locked
        } else {
            child_bind_imports
        },
        mint: if locked {
            child_offer_mint_locked
        } else {
            child_offer_mint
        },
        grant: if locked {
            child_grant_locked
        } else {
            child_grant
        },
        thunk: cap_thunk_locked,
        register_serve: child_register_serve,
        parent_ctx: ctx.ptr(),
        resolve_module: if locked {
            module_resolver_locked
        } else {
            module_resolver
        },
        as_parent: child_as_parent,
    }
}

/// #1956 — the [`temen_jit::AsParent`]: [`production_grant_hooks`] over a detached child's powerbox,
/// which is always the shared form, so the child spawns its own children as a concurrent run does.
///
/// # Safety
/// `child_ctx` is a live child powerbox a builder returned.
unsafe fn child_as_parent(child_ctx: *mut c_void) -> temen_jit::GrantChildHooks {
    production_grant_hooks(CapCtx::Locked(child_ctx as *const Mutex<Host>))
}

/// Free a child `Host` built by [`grant_detached_child_build`] — the paired
/// [`temen_jit::GrantChildReleaser`], called once after the child has run.
///
/// # Safety
/// `ctx` is a [`temen_jit::GrantChild::ctx`] a `grant_detached_child_build` returned and that has
/// not yet been released.
pub unsafe extern "C" fn grant_child_release(ctx: *mut c_void) {
    if !ctx.is_null() {
        // CALLS.md 5c.1b — clear the serve context first (idempotent across the two releases): the
        // child's module dies with the child thread, so no reader may see the pointer after
        // either ref is released. A caller mid-wait observes ctx==0 as the dead-callee signal.
        let providers = {
            let cell = &*(ctx as *const Mutex<Host>);
            let mut g = cell.lock().unwrap_or_else(|e| e.into_inner());
            // The child's end is the release that finds its serve context still registered.
            let ended = g.serve_ctx() != 0;
            g.set_serve_ctx(0);
            g.set_jit_native_ctx(0); // #1296 — the child's module dies with its thread too
            ring(&g);
            // #2173 — and the cell rings nothing more: its run may end before its last ref goes.
            g.set_park_hub(0);
            if ended {
                // #2164 — and the pager its faults called: it can no longer call one.
                let offers = g.live_offer_providers().into_iter();
                let mut providers: Vec<_> = offers.map(|p| (p, None)).collect();
                providers.extend(g.take_jit_pager().map(|p| (p, g.jit_paging())));
                providers
            } else {
                Vec::new()
            }
        };
        // #1217 — the child's end releases every service domain it was a client of: a serve loop
        // parked in `svc.wait` there answers `0` and can reach its `join` (or its next wait does).
        // #3166 — its pager's lock also retires the window its page requests' sinks write into,
        // before the window is freed (its task drops it after this teardown). Every vCPU of the
        // child has ended by now, so a request still filed is one only its pager can reach.
        for (p, paging) in providers {
            let mut g = p.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(paging) = paging {
                paging.retire(&g);
            }
            g.set_client_gone();
            ring(&g);
        }
        // CALLS.md 5c.0 — one counted ref of the shared child powerbox (see `finish_child_build`);
        // the `Host` drops when the last of {child-thread ref, nursery-retained ref} is released.
        drop(std::sync::Arc::from_raw(ctx as *const Mutex<Host>));
    }
}

/// CALLS.md 5c.1b — the [`temen_jit::ChildServeRegistrar`]: record a spawned granted child's live
/// `CompiledModule` address on its shared powerbox, so the locked thunk's serve arm can resolve and
/// invoke its handlers. Cleared by [`grant_child_release`].
///
/// # Safety
/// `child_ctx` is a live shared-cell ref a builder returned; `serve_ctx` is the child's
/// `CompiledModule` address, valid until the releaser clears it.
pub unsafe extern "C" fn child_register_serve(child_ctx: *mut c_void, serve_ctx: usize) {
    if !child_ctx.is_null() {
        let cell = &*(child_ctx as *const Mutex<Host>);
        let mut g = cell.lock().unwrap_or_else(|e| e.into_inner());
        g.set_serve_ctx(serve_ctx);
        // #1296 — the registered address is the child's own `CompiledModule` (a §14 child compiles
        // to the root's shape), so it is also the native ctx of every `Jit` table re-granted into
        // the child: `jit_native_op` compiles / installs / invokes the child's units in *its*
        // module and *its* dispatch table — never the parent's. Cleared with the serve ctx.
        g.set_jit_native_ctx(serve_ctx);
    }
}

/// CALLS.md 5c.1b — the kill-path re-check a thunk-blocked wait polls (the `instantiator_rt`
/// join-park discipline): the run's epoch cell (host-written, nonzero ⇒ fired) and the in-flight
/// trap cell (a concurrent detect-and-kill / domain teardown).
unsafe fn blocked_wait_interrupted(epoch_cell: usize, vm: &temen_jit::VmCtx) -> bool {
    use std::sync::atomic::{AtomicU64, Ordering};
    if epoch_cell != 0 && (*(epoch_cell as *const AtomicU64)).load(Ordering::Relaxed) != 0 {
        return true;
    }
    vm.ended().is_some()
}

/// #2173 — the futex key a shared cell's parks use: its bell's address with the top bit set, clear
/// of every pipe's `u32` global id and of [`HostParkReq::STDIN`].
fn bell_key(bell: &Arc<std::sync::atomic::AtomicU64>) -> u64 {
    (1 << 63) | Arc::as_ptr(bell) as u64
}

/// #2173 — ring a shared cell's bell, under its lock, after a change a wait parked on the cell may
/// be waiting for: each such wait — its serve loop, waiting for a dispatch or for its gate, a caller
/// of it — wakes and re-checks its own state. A cell with no bell has no waits to wake.
///
/// # Safety
/// `g` is the locked host of a live cell, whose park hub (if any) is its live run's.
unsafe fn ring(g: &Host) {
    if let Some(bell) = g.svc_bell() {
        bell.fetch_add(1, std::sync::atomic::Ordering::AcqRel);
        temen_jit::wake_host_parks_in(g.park_hub(), bell_key(bell));
    }
}

/// #2173 — a parked-transport wait: park on the run's one host-call park
/// ([`temen_jit::park_host_call`]), as `parks` says, until the cell's `bell` moves past `seen`, the
/// value read under the cell's lock together with the state that made the wait park. So it is
/// counted for the run's deadlock verdict as every other park is, ends on a kill or the domain's
/// teardown, and a task's wait parks the task rather than its worker thread. With no bell nothing
/// can ring it: it ends only on the verdict, a kill or the teardown. A wait that `freeze` watches
/// also ends when a freeze lands. One with `spin_until` watches the bell until then before it blocks,
/// where it would block its thread (#2823).
///
/// # Safety
/// `vm` is the live call's context, and the caller holds no lock.
unsafe fn park_on_bell(
    vm: &temen_jit::VmCtx,
    bell: Option<&Arc<std::sync::atomic::AtomicU64>>,
    seen: u64,
    parks: Parks,
    freeze: Option<temen_jit::FreezeWatch>,
    spin_until: Option<std::time::Instant>,
) -> temen_jit::HostPark {
    let key = bell.map_or(1 << 63, bell_key);
    temen_jit::park_host_call(vm, freeze, key, parks, spin_until, || {
        bell.is_none_or(|b| b.load(std::sync::atomic::Ordering::Acquire) == seen)
    })
}

/// A bell's current generation, `0` when there is none (nothing then rings it).
fn bell_now(bell: Option<&Arc<std::sync::atomic::AtomicU64>>) -> u64 {
    bell.map_or(0, |b| b.load(std::sync::atomic::Ordering::Acquire))
}

/// §3.6, CALLS.md 5c.1b, #2166 — the JIT's **one serve loop**: a domain's `svc.poll`/`svc.wait`,
/// root or §14 child, serviced on its own thread over its locked powerbox cell (a serving root runs
/// locked for this, [`jit_proc::locked`]). It serves queued dispatches through the domain's
/// registered serve context ([`temen_jit::handler_tramp_of`]), the guard **dropped** around each
/// handler, so the handler's own `call.cap`s relock freely and an enqueuing caller is never blocked
/// out; each settle rings the cell's bell, waking the caller parked on its ticket.
///
/// #2742 — each dispatch runs as a **handler fiber** of the serving vCPU (DESIGN.md §12a), through
/// its [`temen_jit::ServeSite`]: a handler that parks parks alone, and the loop goes on to the next
/// dispatch, as on the oracle. The serve op holds its window's gate whenever it is not parked, so
/// its handlers run one at a time and never beside it; it resumes a woken handler of its own before
/// the next dispatch, its dispatch being the older. Its handlers run nowhere else but in its serve
/// ops (the window is shut outside them), on a pool worker or a caller's thread while it parks.
/// Every handler's end, wherever it runs, settles its dispatch ([`handler_done`]) and counts in this
/// loop's served count. A run with no pool (no §14 child, so no live offer reaches it), and a domain
/// a freeze can land in (a handler fiber cannot ride the snapshot yet), runs each handler inline on
/// the serve op's stack instead ([`temen_jit::invoke_handler`]).
///
/// An empty-queue `svc.wait` with nothing served **parks** until the bell rings (the arm-5 park,
/// [`park_on_bell`]), counted for the run's deadlock verdict: a wait nothing can end — no bell, or
/// every live vCPU parked — fails closed (`ThreadFault`), the oracle's answer (#2173, ISSUES.md
/// I36). No serve context ⇒ the probeable `-EINVAL`; so is the timed `svc.wait` form (a timeout
/// arg), and a **nested** serve under a handler, refused as the interp refuses it (#2160).
///
/// #2627 — under a landed freeze a serve op makes no progress, as on the oracle (DURABILITY.md
/// §13.4): it serves nothing more, ends its wait, and answers `0`. Its trailing poll unwinds with
/// the queue intact, and the thaw's re-issue serves it.
#[allow(clippy::too_many_arguments)]
unsafe fn serve_locked(
    m: &Mutex<Host>,
    wait: bool,
    n_args: u64,
    mem_base: *mut u8,
    mem_size: u64,
    mem_reserved: u64,
    results: *mut i64,
    n_results: u64,
    vm: &temen_jit::VmCtx,
) {
    let put = |v: i64| {
        if n_results != 0 {
            *results = v;
        }
    };
    // A nested serve under a handler; or the timed `svc.wait`, oracle-only (it needs deadline
    // machinery this tier doesn't host).
    if temen_jit::serve_handlers() != 0 || n_args != 0 {
        return put(EINVAL);
    }
    let lock = || m.lock().unwrap_or_else(|e| e.into_inner());
    let mut guard = lock();
    let (serve_ctx, bell) = (guard.serve_ctx(), guard.svc_bell().cloned());
    if serve_ctx == 0 {
        // No serve context (an embedder entry that registers none, or a child already released).
        return put(EINVAL);
    }
    let freeze = guard
        .is_durable()
        .then(|| temen_jit::FreezeWatch::new(mem_base as u64, guard.cap_window_shadow()))
        .flatten();
    // SAFETY: the watched window is this domain's, live while its serve op runs.
    let frozen = || freeze.is_some_and(|f| unsafe { f.landed() });
    let cell = guard.own_cell().map(|c| Arc::downgrade(&c));
    // A handler fiber cannot ride a freeze yet (its frames are on no shadow region the snapshot
    // takes, #2804), so a domain a freeze can land in keeps its handlers on the serve op's own
    // stack.
    let site = cell
        .clone()
        .filter(|_| bell.is_some() && freeze.is_none())
        .and_then(|cell| {
            // #3133 — the site is the running vCPU's (or task's), also when this code is a fiber's.
            temen_jit::ServeSite::of(
                vm.runner(),
                serve_ctx as *const c_void,
                mem_base,
                mem_reserved,
                || Box::new(move || ring_cell(&cell)),
            )
        });
    let window = (mem_base as usize, mem_size, mem_reserved);
    if let Some(s) = &site {
        s.begin();
    }
    // Whether this serve op holds its window's gate: always, but while it parks, or after a handler
    // it ran kept the gate (a whole-vCPU park, a quantum's end).
    let mut held = true;
    let mut count: i64 = 0;
    // How the loop ends: with a count, or unwinding (the trap cell set).
    let answer = loop {
        if vm.ended().is_some() {
            break None; // a handler trap or fault (incl. Exit) — terminal for the domain
        }
        if let Some(s) = &site {
            if !held {
                // Take the gate back, waiting while a handler holds it: one that ended its domain,
                // or a deadlock, ends the loop (the trap cell says which).
                if !s.try_enter() {
                    drop(guard);
                    let entered = s.wait_enter(vm);
                    guard = lock();
                    if !entered {
                        break None;
                    }
                }
                held = true;
            }
            // With the gate: every handler that let go of it has settled and counted.
            count += s.take_served();
            // A woken handler of this window first: its dispatch is older than any queued.
            if s.holds_handlers() {
                drop(guard);
                let resumed = s.resume_woken();
                guard = lock();
                if let Some(ran) = resumed {
                    held = ran.held;
                    if ran.ended {
                        ring(&guard); // for whoever waits on its dispatch
                    }
                    continue;
                }
            }
        }
        let next = if frozen() { None } else { guard.svc_pop() };
        if let Some((export, dop, args, ticket)) = next {
            let Some(fidx) = guard.svc_handler(export, dop) else {
                vm.raise(temen_jit::TrapKind::CapFault as i64);
                break None;
            };
            let Some((code, n_params, n_res)) =
                temen_jit::handler_tramp_of(serve_ctx as *const c_void, fidx)
            else {
                vm.raise(temen_jit::TrapKind::CapFault as i64);
                break None;
            };
            if args.len() != n_params {
                let v = guard.settle_page(ticket, EINVAL, None); // a page request's sink goes too
                guard.svc_settle(ticket, Reply::Failed(v));
                ring(&guard);
                continue;
            }
            drop(guard);
            match (&site, &cell) {
                // SAFETY: the gate is held, and this vCPU is in its serve op.
                (Some(s), Some(cell)) => {
                    let ran = s.start(fidx, &args, &mut || handler_done(cell, ticket, window));
                    let mut g = lock();
                    let ended = match ran {
                        Ok(ran) => {
                            held = ran.held;
                            if let Some(end) = ran.end {
                                settle_handler(&mut g, ticket, end, window);
                            }
                            ran.ended
                        }
                        // The OS refused its stack: probeable backpressure.
                        Err(_) => {
                            let v = g.settle_page(ticket, EAGAIN, None);
                            g.svc_settle(ticket, Reply::Failed(v));
                            true
                        }
                    };
                    // For whoever waits on the dispatch, once it is settled.
                    if ended {
                        ring(&g);
                    }
                    guard = g;
                    continue;
                }
                _ => {
                    let mut res = vec![0i64; n_res];
                    // SAFETY: `serve_ctx` is the live module (cleared only after the domain's guest
                    // code — including this serve — has returned); `mem_base` is this domain's live
                    // window, handed to this very thunk call. Served on the domain's own thread,
                    // inside its own run: the thunk's `vm` is its `VmCtx`.
                    temen_jit::invoke_handler(
                        serve_ctx as *const c_void,
                        code,
                        &args,
                        &mut res,
                        mem_base,
                        mem_reserved,
                        vm as *const temen_jit::VmCtx,
                    );
                    guard = lock();
                    if vm.ended().is_some() {
                        break None;
                    }
                    settle_handler(
                        &mut guard,
                        ticket,
                        temen_jit::HandlerEnd::Returned(res),
                        window,
                    );
                    ring(&guard);
                    count += 1;
                    continue;
                }
            }
        }
        if frozen() {
            break Some(0);
        }
        // #2842 — a handler of this window whose call into this domain is in flight is not back
        // yet, though this loop may have answered it: the oracle's serve op would find it woken
        // and resume it first, so wait for it here as for any other ring.
        let self_calls = site.as_ref().is_some_and(|s| s.self_calls_in_flight());
        if (!wait || count != 0) && !self_calls {
            break Some(count);
        }
        // #1217 — a client of this domain has finished since its last wait: answer the timed form's
        // no-progress `0`, so the server reaches its `join` instead of waiting on a caller that is
        // gone. A server with other live clients sees a spurious `0` and waits again.
        if !self_calls && guard.take_client_gone() {
            break Some(0);
        }
        // Empty queue, nothing to answer yet (nothing served on `svc.wait`, or a handler's call into
        // this domain still in flight) and no handler of this window woken: the arm-5 park, until
        // the bell rings — a new dispatch, a handler's end, a gate given back. The gate goes back for
        // the park, so a woken handler of this window runs meanwhile.
        // A caller finding the serve op parked (published) may start its own call's handler on its
        // own thread, taking the gate (the direct handoff, [`live_reply`]).
        let seen = bell_now(bell.as_ref());
        if let Some(s) = &site {
            s.step_aside();
            held = false;
            guard.publish_site(Arc::clone(s) as Arc<dyn std::any::Any + Send + Sync>);
        }
        drop(guard);
        let serving = freeze.map(temen_jit::FreezeWatch::serving);
        let parked = park_on_bell(vm, bell.as_ref(), seen, Parks::Fiber, serving, None);
        guard = lock();
        if let Some(s) = &site {
            guard.withdraw_site(Arc::as_ptr(s) as *const ());
        }
        if let Some(end) = bell_park_end(parked, vm) {
            break end;
        }
    };
    drop(guard);
    if let Some(s) = &site {
        s.end(held);
    }
    if let Some(count) = answer {
        put(count);
    }
}

/// How a serve op's bell park ended: on with the loop (`None`), or the loop's end — unwinding, the
/// trap cell set: no live vCPU could ring it (`ThreadFault`, the oracle's deadlock verdict), or a
/// kill (the domain's teardown has already raised why it ended, which outranks this).
fn bell_park_end(parked: temen_jit::HostPark, vm: &temen_jit::VmCtx) -> Option<Option<i64>> {
    match parked {
        temen_jit::HostPark::Woken | temen_jit::HostPark::Frozen => None,
        temen_jit::HostPark::Deadlock => {
            vm.raise(temen_jit::TrapKind::ThreadFault as i64);
            Some(None)
        }
        temen_jit::HostPark::Ended => {
            vm.raise(temen_jit::TrapKind::OutOfFuel as i64);
            Some(None)
        }
    }
}

/// #2742 — what a serve handler's end does, wherever it ends (the serve op's thread, a pool worker,
/// a caller's thread): settle dispatch `ticket` on the serving domain's cell. Whoever ran the handler
/// rings the cell's bell once it is done with it (`temen_jit::Ran`), so one ring wakes both the
/// dispatch's caller and a serve op waiting on the handler's gate. A page request's bytes move first, out of the serving domain's `window` (`(base, size, reserved)`,
/// the pager's), before the reply wakes the child and before the pager can reuse its buffer; its
/// status is the handler's one result (§2.2 / #2164). INVARIANTS #8: the reply is every result. A
/// handler that trapped ended the serving domain: its caller gets the dying-callee errno now, as
/// every other caller gets it at the domain's end.
fn handler_done(
    cell: &std::sync::Weak<Mutex<Host>>,
    ticket: u64,
    window: (usize, u64, u64),
) -> temen_jit::HandlerDone {
    let cell = cell.clone();
    Box::new(move |end| {
        if let Some(cell) = cell.upgrade() {
            let mut g = cell.lock().unwrap_or_else(|e| e.into_inner());
            settle_handler(&mut g, ticket, end, window);
        }
    })
}

/// The settle [`handler_done`] runs, under the serving domain's lock `g`; the caller rings.
fn settle_handler(
    g: &mut Host,
    ticket: u64,
    end: temen_jit::HandlerEnd,
    #[cfg_attr(not(any(unix, windows)), allow(unused_variables))] window: (usize, u64, u64),
) {
    match end {
        temen_jit::HandlerEnd::Returned(mut res) => {
            #[cfg(any(unix, windows))]
            if let Some(first) = res.first_mut() {
                let (base, size, reserved) = window;
                let pager = MprotectWindow::of(g, base as *mut u8, size, reserved);
                *first = g.settle_page(ticket, *first, Some(&pager));
            }
            g.svc_settle(ticket, Reply::Results(res));
        }
        temen_jit::HandlerEnd::Trapped(_) => {
            let v = g.settle_page(ticket, CAP_REVOKED, None);
            g.svc_settle(ticket, Reply::Failed(v));
        }
    }
}

/// #2742 — [`ring`] a cell held weakly: a serve site's, which may outlive its cell's run.
fn ring_cell(cell: &std::sync::Weak<Mutex<Host>>) {
    if let Some(cell) = cell.upgrade() {
        let g = cell.lock().unwrap_or_else(|e| e.into_inner());
        // SAFETY: `g` is the locked host of a live cell, whose park hub (if any) is its live run's.
        unsafe { ring(&g) };
    }
}

/// The `n_results` result slots of a cap call at `results`, which compiled code zeroes before the call.
///
/// # Safety
/// `results` is valid for `n_results` slots, as the `CapThunk` contract has it.
unsafe fn result_slots<'a>(results: *mut i64, n_results: u64) -> &'a mut [i64] {
    if n_results == 0 {
        &mut []
    } else {
        std::slice::from_raw_parts_mut(results, n_results as usize)
    }
}

/// CALLS.md 5c.1b — the **caller side** of the JIT parked transport: a cross-domain `call.cap`
/// through a minted live-impl, `target`, made from `caller` ([`live_reply`]). INVARIANTS #8: the
/// call's results land in `out`, every one the op declares ([`LiveTarget::sig`]), each handle among
/// them granted into the caller's table; a transport failure lands as its errno in the first when
/// that is an integer ([`temen_interp::complete_call`]). A call of another arity, a handle that names
/// nothing, or a failure the op cannot carry raises `CapFault`.
unsafe fn live_impl_call(
    caller: &mut CallerHost,
    target: &LiveTarget,
    fast: bool,
    args: &[i64],
    out: &mut [i64],
    vm: &temen_jit::VmCtx,
) {
    let op = target.op;
    let Ok(sig) = target.sig(args.len(), out.len()) else {
        vm.raise(TrapKind::CapFault as i64);
        return;
    };
    let callee = &*target.callee;
    let Some(reply) = live_reply(
        caller,
        callee,
        target.export,
        fast,
        op,
        args,
        sig.params(),
        vm,
    ) else {
        return;
    };
    match temen_interp::complete_call(reply, sig.results(), callee, caller) {
        Ok(slots) => out.copy_from_slice(&slots),
        Err(_) => vm.raise(TrapKind::CapFault as i64),
    }
}

/// The transport of a [`live_impl_call`]: its callee's reply, or `None` with the trap cell set to
/// unwind the caller. The call is a dispatch on the callee child's shared cell (ticket `t`), and the
/// caller parks on the cell's bell until it is settled ([`await_settle`]: a task's fiber yields, an OS
/// vCPU waits, #2173) — the §10.2 arm-5 transport, caller half.
///
/// #2742 — the direct handoff (§10.2 arm 4): when the callee's serve op is parked at an empty queue
/// and `fast` (the caller's handoff knob, read by the caller from its own powerbox before the call,
/// a locked caller with its domain guard released first, #2139), the caller starts its dispatch's
/// handler itself, on its own thread: no wake, no worker, and a handler that returns at once answers
/// before the caller parks. It takes the serve op's gate first, so neither the serve op nor another
/// handler of its window runs meanwhile, and gives it back once the handler has ended or parked; a
/// handler that parks is the pool's, as one its serve op started is ([`handoff_call`]). Each
/// handler has a stack of its own, so a chain of crossings needs no depth bound.
///
/// Fail-closed edges: full callee queue ⇒ `-EAGAIN` (probeable backpressure, the interp's exact
/// answer); a callee cell with no bell (not a shared JIT child) ⇒ `-EINVAL` (the pre-5c.1 dispatch
/// answer); a callee whose serve ctx cleared (child exited without serving) ⇒ `CAP_REVOKED` (-9, the
/// D37 dead-callee errno); epoch/trap fire ⇒ unwind via the trap cell. INVARIANTS #8: the call's
/// handles (a `cap` of `params`, the op's) are granted into the callee before its handler sees them.
#[allow(clippy::too_many_arguments)]
unsafe fn live_reply(
    caller: &mut CallerHost,
    callee: &Mutex<Host>,
    export: u32,
    fast: bool,
    op: u32,
    args: &[i64],
    params: &[temen_ir::ValType],
    vm: &temen_jit::VmCtx,
) -> Option<Reply> {
    // #2742 — a serve handler's call gives its window's gate back for the call, as on the oracle,
    // where a handler's call parks it, and takes it back once the call is answered: the window's
    // serve op serves meanwhile, a call the handler's own call makes into its domain included.
    // #2842 — that one, a call into the handler's own domain (its powerbox is the callee's), keeps
    // the serve op in its serve op until the handler is back: the serve op answers it.
    let self_call = matches!(caller, CallerHost::Cell(own) if std::ptr::eq(*own, callee));
    let aside = temen_jit::handler_steps_aside(vm, self_call);
    let reply = live_call(caller, callee, export, fast, op, args, params, vm);
    if let Some(aside) = aside {
        if !temen_jit::handler_steps_back(aside, vm) {
            return None;
        }
    }
    reply
}

/// [`live_reply`]'s call itself.
///
/// # Safety
/// As [`live_reply`].
#[allow(clippy::too_many_arguments)]
unsafe fn live_call(
    caller: &mut CallerHost,
    callee: &Mutex<Host>,
    export: u32,
    fast: bool,
    op: u32,
    args: &[i64],
    params: &[temen_ir::ValType],
    vm: &temen_jit::VmCtx,
) -> Option<Reply> {
    let guard = callee.lock().unwrap_or_else(|e| e.into_inner());
    if guard.svc_bell().is_none() {
        // Not a JIT run's shared cell (e.g. an interp-tier callee reached from a JIT run): no
        // serve loop here can ever answer, so keep the pre-5c.1 probeable answer.
        return Some(Reply::Failed(EINVAL));
    }
    // #2695 step 2 — a domain the JIT holds takes its calls as activations on their callers'
    // threads, once it rests.
    if guard.held_for_engine() {
        drop(guard);
        return held::held_call(caller, callee, export, op, args, params, vm);
    }
    // A guest fiber's call takes the queue: it parks the fiber at least once, as the oracle's
    // register-then-recheck does (#1952), and a handoff would answer it before it could.
    let in_fiber = temen_jit::in_guest_fiber();
    if fast && !in_fiber {
        if let Some((claim, func)) = handoff_site(&guard, export, op, args.len()) {
            drop(guard);
            return handoff_call(caller, callee, claim, func, args, params, vm);
        }
    }
    let bell = guard.svc_bell().cloned().expect("checked above");
    drop(guard);
    let seen = bell_now(Some(&bell));
    let ticket = match temen_interp::enqueue_live_call(
        caller,
        callee,
        export,
        op,
        args.to_vec(),
        params,
        None,
    ) {
        Ok((Some(ticket), _)) => ticket,
        // A full queue / unservable op: probeable backpressure.
        Ok(_) => return Some(Reply::Failed(EAGAIN)),
        Err(_) => {
            vm.raise(TrapKind::CapFault as i64);
            return None;
        }
    };
    let mut guard = callee.lock().unwrap_or_else(|e| e.into_inner());
    ring(&guard); // the callee's serve loop, parked on its empty queue
    if in_fiber {
        // #1952 — however soon its answer comes, the fiber parks once: its resumer sees
        // `FIBER_PARKED`, as on the oracle. `seen` was read before the enqueue, so a settle since
        // has moved the bell past it, and the park ends at the fiber's next resume.
        drop(guard);
        if !park_until_rung(&bell, seen, Parks::Fiber, None, vm) {
            return None;
        }
        guard = callee.lock().unwrap_or_else(|e| e.into_inner());
    }
    await_settle(callee, guard, &bell, ticket, Parks::Fiber, vm)
}

/// #2742 — the direct handoff of a call to handler `func` of the callee's serve op the caller claimed
/// (`claim`: its gate and a place in its domain's handlers, #3060): the handler runs on the caller's
/// thread, on the caller's own stack when it cannot park ([`temen_jit::ServeSite::run_inline`]),
/// else on a fiber of its own. Its dispatch is the caller's own, so it takes no ticket: its end
/// leaves the reply in a slot the caller reads, at once when it ended here, else once the pool ends
/// it (a handler that parks). It counts in the serve op's served count, whose bell the claim's
/// release rings ([`leave_site`]), the one way out of every route here.
unsafe fn handoff_call(
    caller: &mut CallerHost,
    callee: &Mutex<Host>,
    mut claim: temen_jit::Claim,
    func: u32,
    args: &[i64],
    params: &[temen_ir::ValType],
    vm: &temen_jit::VmCtx,
) -> Option<Reply> {
    // INVARIANTS #8: the call's handles, granted into the callee before its handler sees them; a
    // call with none passes its arguments as they are.
    let granted;
    let args = if params.contains(&temen_ir::ValType::Cap) {
        let mut a = args.to_vec();
        if temen_interp::grant_live_args(caller, callee, params, &mut a).is_err() {
            leave_site(claim, callee);
            vm.raise(TrapKind::CapFault as i64);
            return None;
        }
        granted = a;
        &granted[..]
    } else {
        args
    };
    // A handler that cannot park runs on this stack: it never gives the gate back, and returns or
    // traps here.
    if claim.inline_ok(func) {
        // SAFETY: the gate is the claim's, its serve op parked in its serve loop, and `inline_ok`.
        let end = claim.run_inline(func, args);
        leave_site(claim, callee);
        return Some(match end {
            Ok(end) => handoff_reply(end),
            Err(_) => Reply::Failed(EAGAIN),
        });
    }
    // A handler that parks leaves its reply here, once the pool has ended it.
    let mut slot: Option<Arc<std::sync::OnceLock<Reply>>> = None;
    // SAFETY: the gate is the claim's, and its serve op is parked in its serve loop.
    let ran = claim.start(func, args, &mut || {
        let reply = Arc::new(std::sync::OnceLock::new());
        slot = Some(Arc::clone(&reply));
        Box::new(move |end| {
            let _ = reply.set(handoff_reply(end));
        })
    });
    // Ended here, parked or preempted (it counts as the domain's handler in the pool now), or
    // refused: the claim goes either way, ringing only if it still held the gate. A handler that
    // kept the gate (preempted, or parked on a whole-vCPU wait) gives it back from the pool.
    leave_site(claim, callee);
    let ran = match ran {
        Ok(ran) => ran,
        // The OS refused the handler's stack: probeable backpressure.
        Err(_) => return Some(Reply::Failed(EAGAIN)),
    };
    if let Some(end) = ran.end {
        return Some(handoff_reply(end));
    }
    let reply = slot.expect("a handler that parks is given its done");
    let bell = (callee
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .svc_bell()
        .cloned())
    .expect("a serving cell has a bell");
    loop {
        let seen = bell_now(Some(&bell));
        if let Some(r) = reply.get() {
            return Some(r.clone());
        }
        // Parked, its end rings the callee's bell; a callee that ends first drains it, which ends
        // it with `CAP_REVOKED`.
        if !park_until_rung(&bell, seen, Parks::Fiber, None, vm) {
            return None;
        }
    }
}

/// #2742 — a caller lets its claim of a serve op go (#3060), whether its handler ran or never
/// started: its place in the domain's handlers, so an end that waited for it goes on; the gate, if
/// the claim still holds it, so a woken handler of the window may run on the pool, and then the
/// bell of `callee`, the site's cell, rings for the serve op, which counts the dispatch served or
/// waits to take the gate. A handler that kept the gate (preempted, or parked on a whole-vCPU
/// wait) gives it back from the pool: no ring here.
unsafe fn leave_site(claim: temen_jit::Claim, callee: &Mutex<Host>) {
    if claim.release() {
        // SAFETY: the callee's cell is live, its hub its live run's.
        ring(&callee.lock().unwrap_or_else(|e| e.into_inner()));
    }
}

/// #2742 — the reply a handler's end gives a direct handoff's caller: its results, or, for a handler
/// that ended the callee, the dying-callee errno.
fn handoff_reply(end: temen_jit::HandlerEnd) -> Reply {
    match end {
        temen_jit::HandlerEnd::Returned(results) => Reply::Results(results),
        temen_jit::HandlerEnd::Trapped(_) => Reply::Failed(CAP_REVOKED),
    }
}

/// #2742 — the callee's parked serve op, claimed (its gate and a place in its domain's handlers,
/// under `g`, the callee's lock: #3060), for a direct handoff of a call of op `op` of export `export`
/// with `n_args` arguments: its queue is empty, and the op's handler exists and takes that many.
/// `None` otherwise: the call is queued, and its serve loop answers it, refusals included.
fn handoff_site(g: &Host, export: u32, op: u32, n_args: usize) -> Option<(temen_jit::Claim, u32)> {
    if g.svc_queued() != 0 {
        return None;
    }
    let site = g.parked_site()?.downcast::<temen_jit::ServeSite>().ok()?;
    let func = g.svc_handler(export, op)?;
    // SAFETY: a published site's serve context is live while its serve op parks.
    let (_, n_params, _) =
        unsafe { temen_jit::handler_tramp_of(g.serve_ctx() as *const c_void, func)? };
    if n_params != n_args {
        return None;
    }
    Some((site.claim()?, func))
}

/// The arm-5 caller park: wait, from `guard` on `callee`'s cell, parked as `parks` says, for its
/// serve loop to settle `ticket`. The result, `CAP_REVOKED` when the callee's serve loop is gone with
/// it unserved (the dead-callee edge, probeable, never a hang: D37 death-is-revocation), or `None`
/// when the wait ended without one: the deadlock verdict, a kill, or this domain's teardown, with the
/// trap cell set to unwind the caller. Before a park blocks the caller's thread, it watches the bell
/// for [`SETTLE_SPIN`], in all, for the reply (#2823).
unsafe fn await_settle<'a>(
    callee: &'a Mutex<Host>,
    mut guard: std::sync::MutexGuard<'a, Host>,
    bell: &Arc<std::sync::atomic::AtomicU64>,
    ticket: u64,
    parks: Parks,
    vm: &temen_jit::VmCtx,
) -> Option<Reply> {
    // One watch for the whole wait: a ring for anything else does not extend it.
    let spin_until = Some(std::time::Instant::now() + SETTLE_SPIN);
    loop {
        if let Some(r) = guard.svc_result(ticket) {
            return Some(r);
        }
        if guard.serve_ctx() == 0 {
            return Some(Reply::Failed(CAP_REVOKED));
        }
        // Until the callee's settle (or its end) rings its bell.
        let seen = bell_now(Some(bell));
        drop(guard);
        if !park_until_rung(bell, seen, parks, spin_until, vm) {
            return None;
        }
        guard = callee.lock().unwrap_or_else(|e| e.into_inner());
    }
}

/// #2823 — how long, in all, a caller waiting for a live call's reply watches the callee's bell
/// before its park blocks, where it would block the caller's thread ([`temen_jit::park_host_call`]).
/// A callee's reply takes a few microseconds; a block and the wake that ends it take tens when the
/// two run on different cores.
const SETTLE_SPIN: std::time::Duration = std::time::Duration::from_micros(20);

/// Park on `bell`, as `parks` says, until it rings past `seen` (watching it until `spin_until` first,
/// [`park_on_bell`]): `true`, or `false` with the trap cell set — nothing live can ring it (the
/// oracle's deadlock verdict), a kill, or this domain's teardown.
unsafe fn park_until_rung(
    bell: &Arc<std::sync::atomic::AtomicU64>,
    seen: u64,
    parks: Parks,
    spin_until: Option<std::time::Instant>,
    vm: &temen_jit::VmCtx,
) -> bool {
    match park_on_bell(vm, Some(bell), seen, parks, None, spin_until) {
        temen_jit::HostPark::Woken => true,
        temen_jit::HostPark::Deadlock => {
            vm.raise(temen_jit::TrapKind::ThreadFault as i64);
            false
        }
        // A kill; this domain's teardown has already raised why it ended, which outranks this.
        _ => {
            vm.raise(temen_jit::TrapKind::OutOfFuel as i64);
            false
        }
    }
}

/// §2.2 / #2164 — a demand-paged JIT child's request for a page: file `page(addr)` on export `export`
/// of its pager's cell, with the sink `sink` makes, where the reply's page lands, then park until the
/// pager's serve loop settles it, which copies the page in — the parked transport a live-offer call
/// takes ([`await_settle`]). A full queue is backpressure, as on the interpreters: wait for the pager
/// to settle something, then ask again. The reply, or `None` with the trap cell set.
///
/// A sink writes into the child's window, which goes with the child, so a request the child stops
/// waiting for (a kill, a teardown, a pager gone) is withdrawn before this returns. The settle and the
/// withdrawal both run under the pager's lock, so no supply reaches the window once it has. A request
/// whose waiter did not come back for it (#3166) the child's teardown makes harmless: it retires the
/// window under the same lock ([`grant_child_release`]), and the sink writes nothing after.
unsafe fn request_page(
    pager: &Mutex<Host>,
    export: u32,
    sink: impl Fn() -> temen_interp::PageSink,
    vm: &temen_jit::VmCtx,
) -> Option<i64> {
    let mut guard = pager.lock().unwrap_or_else(|e| e.into_inner());
    // A pager is its spawner's domain, a JIT run's shared cell; without a bell no serve loop of it
    // could ever answer.
    let Some(bell) = guard.svc_bell().cloned() else {
        return Some(EINVAL);
    };
    let ticket = loop {
        if guard.serve_ctx() == 0 {
            return Some(CAP_REVOKED);
        }
        if let Some(ticket) = guard.request_page(export, sink()) {
            break ticket;
        }
        let seen = bell_now(Some(&bell));
        drop(guard);
        if !park_until_rung(&bell, seen, Parks::Vcpu, None, vm) {
            return None;
        }
        guard = pager.lock().unwrap_or_else(|e| e.into_inner());
    };
    ring(&guard); // the pager's serve loop, parked on its empty queue
    let reply = await_settle(pager, guard, &bell, ticket, Parks::Vcpu, vm).map(|r| r.status());
    if reply.is_none_or(|r| r == CAP_REVOKED) {
        pager
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .abandon_page(ticket);
    }
    reply
}

/// §2.2 / #2164 — the [`temen_jit::PageMissThunk`]: a demand-paged JIT child's code calls it when an
/// access's page check fails. It walks the access's pages in order, as the interpreters' protection
/// check does, against the child's page map, the authority its access table mirrors:
///
/// - a page that admits the access passes;
/// - a page that refuses it is fatal (`MemoryFault`) when its pager cannot supply it, as
///   `Mem::take_fault` rules: below the NULL guard, past the declared window, or a §13 alias. So is
///   any refused page of a `memory.wait` ([`temen_jit::PAGE_MISS_FATAL`]), which no engine pages;
/// - any other is asked of the child's pager ([`request_page`]), then checked again. A refusal, or a
///   pager that is gone, is fatal, as a pagerless fault is.
///
/// The span is the code's to name and the window the context's (#2534), so a span past the
/// window's reservation is the `MemoryFault` a guest access there is, asked of no pager.
///
/// # Safety
/// `vm` is the faulting instance's live context, whose powerbox is a JIT child's shared cell.
#[cfg(any(unix, windows))]
pub unsafe extern "C" fn page_miss(vm: &temen_jit::VmCtx, off: u64, len: u64, flags: u64) {
    let fault = || vm.raise(temen_jit::TrapKind::MemoryFault as i64);
    if vm.window().span(off, len).is_none() {
        return fault();
    }
    let base = vm.window().base;
    let cell = &*(vm.cap_ctx as *const Mutex<Host>);
    let (win, paging, pager) = {
        let mut g = cell.lock().unwrap_or_else(|e| e.into_inner());
        let Some(paging) = g.jit_paging() else {
            return fault();
        };
        // The reservation the child's window was built with: the default, raised to the window.
        let reserved = (1u64 << temen_ir::default_reserved_log2()).max(paging.mapped);
        let win = MprotectWindow::of(&mut g, base, paging.mapped, reserved);
        (win, paging, g.jit_pager())
    };
    let mapped = paging.mapped;
    let write = flags & temen_jit::PAGE_MISS_WRITE != 0;
    let pageable = flags & temen_jit::PAGE_MISS_FATAL == 0;
    let pg = win.page;
    for page in off / pg..=(off + (len - 1)) / pg {
        while !matches!(win.page_access(page), Some(w) if w || !write) {
            let start = page * pg;
            let own = start >= win.null_guard
                && start < mapped
                && !matches!(win.prot_get(page), Some(PageState::Backed { .. }));
            let Some((pager, export)) = pager.as_ref().filter(|_| pageable && own) else {
                return fault();
            };
            let sink = || {
                paging.sink(
                    Box::new(PagedChild(win.clone())),
                    start,
                    pg.min(mapped - start),
                    off.max(start) - start,
                )
            };
            match request_page(pager, *export, sink, vm) {
                None => return, // the end raised on `vm` unwinds the child
                Some(r) if r < 0 => return fault(),
                Some(_) => {} // supplied: check the page again
            }
        }
    }
}

/// No window backend, so no paged child (the JIT does not build here anyway).
#[cfg(not(any(unix, windows)))]
pub unsafe extern "C" fn page_miss(vm: &temen_jit::VmCtx, _: u64, _: u64, _: u64) {
    vm.raise(temen_jit::TrapKind::MemoryFault as i64);
}

/// #2164 — a demand-paged JIT child's window as a page sink writes into it
/// ([`temen_interp::ChildWindow`]): [`MprotectWindow::supply`], through
/// [`temen_interp::JitPaging::sink`].
#[cfg(any(unix, windows))]
struct PagedChild(MprotectWindow);

// SAFETY: the window's base is only written by `supply`, at a settle of the request this sink was
// filed with, under its pager's lock, and only until the child's teardown retires the window
// under that same lock, before it frees it ([`grant_child_release`], #3166). So every write lands
// in a live window, whether or not the request's waiter is still there.
#[cfg(any(unix, windows))]
unsafe impl Send for PagedChild {}

#[cfg(any(unix, windows))]
impl temen_interp::ChildWindow for PagedChild {
    fn supply(&self, page: u64, bytes: &[u8]) -> bool {
        self.0.supply(page, bytes)
    }
}

/// §2.2 / #2164 — the [`temen_jit::PagerAdmit`] hook: whether the spawner's program has a pager
/// export `export` ([`Host::has_pager_export`]).
///
/// # Safety
/// `ctx` is the live parent `*mut Host`.
pub unsafe extern "C" fn pager_admit(ctx: *mut c_void, export: u32) -> i32 {
    i32::from((*(ctx as *mut Host)).has_pager_export(export))
}

/// IMPORTS.md phase 3 / S2.1 — bind a spawned child module's import manifest against its freshly
/// built powerbox (the [`temen_jit::ChildManifestBinder`] hook a detached spawn calls): resolve the granted
/// `Module`'s retained manifest on the parent and apply the shared reference child policy on the
/// child host ([`Host::bind_child_manifest`] — the same call the interpreter's inline spawn makes),
/// so the two backends bind identically. A forged module handle binds nothing (the spawn itself
/// already failed closed on it).
///
/// # Safety
/// `parent_ctx`/`child_ctx` are the live parent/child `*mut Host` the spawn runtime holds.
pub unsafe extern "C" fn child_bind_imports(
    parent_ctx: *mut c_void,
    child_ctx: *mut c_void,
    module: i64,
) -> i32 {
    let parent = &*(parent_ctx as *mut Host);
    // 5c.0 — the child powerbox is a shared cell now (`Arc<Mutex<Host>>` raw): lock to bind.
    let child_cell = &*(child_ctx as *const Mutex<Host>);
    if let Some(m) = parent.spawn_module(module as i32) {
        // §3.3 withhold: the spawn fails closed at the JIT call site, answering this code (#2864).
        // The child never runs, so it is discarded here, which gives back what its grants took.
        let mut child = child_cell.lock().unwrap_or_else(|e| e.into_inner());
        if child.bind_child_manifest(&m.imports, &m.types).is_err() {
            std::mem::take(&mut *child).discard();
            return temen_ir::SpawnRefusal::Unbound.errno() as i32;
        }
        // The child runs this program: its own self module, as the interpreter's spawn arms stamp it
        // (serve/offer resolution; and what a freeze of a detached child names it by, #1361).
        child.set_self_module(&m);
    }
    0
}

/// CALLS.md 5c.0 — the [`temen_jit::ChildOfferMint`] hook: mint a `child_offer` (op 14) live-impl
/// in the **parent's** powerbox over a nursery-retained shared child powerbox. The interp op-14
/// arm's semantics exactly: any miss (no shared child, bad export, unknown interface) is the
/// probeable `-EINVAL`, never a trap. The child ref is **borrowed, not consumed** (the nursery
/// keeps its count); the two powerbox locks are never held together (`Host::mint_child_offer`).
///
/// # Safety
/// `parent_ctx` is the run's `cap_ctx` (the parent `Host`, its guest suspended in the thunk);
/// `child_ctx` is a live [`temen_jit::GrantChild::retained_ctx`] not yet released.
pub unsafe extern "C" fn child_offer_mint(
    parent_ctx: *mut c_void,
    child_ctx: *mut c_void,
    export: i64,
) -> i32 {
    if child_ctx.is_null() {
        return -22;
    }
    let parent = &mut *(parent_ctx as *mut Host);
    // Borrow the retained Arc without consuming its count.
    let child =
        std::mem::ManuallyDrop::new(std::sync::Arc::from_raw(child_ctx as *const Mutex<Host>));
    parent
        .mint_child_offer(&child, export as u32)
        .unwrap_or(-22)
}

/// #2220 — the [`temen_jit::ChildGrant`] hook: `grant` (op 19) on the JIT, the interp op-19 arm's
/// body ([`Host::grant_running_child`]) over the nursery-retained powerbox of a running child, its
/// lock taken inside the parent's — the order every hook that holds both takes. The child ref is
/// borrowed, not consumed (the nursery keeps its count). A live self-serve grant calls back through
/// the cell the parent sits in, as at a detached spawn's build.
///
/// # Safety
/// `parent_ctx` is the run's `cap_ctx` (the parent `Host`, its guest suspended in the thunk);
/// `child_ctx` is null or a live [`temen_jit::GrantChild::retained_ctx`] not yet released;
/// `vm` is the live call's context.
pub unsafe extern "C" fn child_grant(
    parent_ctx: *mut c_void,
    child_ctx: *mut c_void,
    handle: i64,
    vm: &temen_jit::VmCtx,
) -> i32 {
    let parent = &mut *(parent_ctx as *mut Host);
    let cell = parent.own_cell();
    let mut child = (!child_ctx.is_null()).then(|| {
        (*(child_ctx as *const Mutex<Host>))
            .lock()
            .unwrap_or_else(|e| e.into_inner())
    });
    match parent.grant_running_child(cell.as_ref(), handle as i32, child.as_deref_mut()) {
        Ok(h) => h as i32,
        Err(t) => {
            vm.raise(t.code());
            0
        }
    }
}

/// PROCESS.md §5 / #1287 — the **detached** child's powerbox builder ([`temen_jit::GrantChildHooks::
/// build_detached`]): read `grants_n` 16-byte records `{name_off: u32, name_len: u32, handle: i32,
/// flags: u32}` at window-relative `grants_ptr` and re-grant each record's copyable handle into a
/// fresh child powerbox `Host` **under its name**, built through [`Host::spawn_detached_child`]: the
/// child attests `window_exposed = false` (unless paged, below), its starter caps span `child_size` = the window
/// reservation (a root's shape; the JIT thunk passes it), and it gets what [`budget_mem_take`] just
/// admitted it with: the lease's `budget` as its `"budget"`, the `runs` its window is paid for up
/// to, and `lane`.
///
/// Fails the whole spawn closed, exactly like the interpreter: an out-of-window record or name is a
/// `MemoryFault`; a non-UTF-8 name or a forged / non-copyable handle is a `CapFault`. Returns `1` on
/// success (`out` filled), `0` with a trap raised on `vm` otherwise. Frees nothing — the paired
/// [`grant_child_release`] does.
///
/// §2.2 / #2164 — a `pager` export (not `u32::MAX`, checked by [`pager_admit`]) makes the child
/// demand-paged: it attests its window exposed, its faults go to that export of this program, and
/// its powerbox holds the access table its code checks (`out.pages`).
///
/// # Safety
/// `ctx` is the live parent `*mut Host`; `[mem_base, mem_base+mem_size)` is the parent's mapped window
/// (records/names are read within it); `out`/`vm` are writable. The returned `ctx` must be freed
/// with [`grant_child_release`].
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn grant_detached_child_build(
    ctx: *mut c_void,
    mem_base: *mut u8,
    mem_size: u64,
    grants_ptr: u64,
    grants_n: u64,
    child_size: u64,
    budget: i32,
    bytes: u64,
    runs: u64,
    lane: i64,
    pager: u32,
    out: *mut temen_jit::GrantChild,
    vm: &temen_jit::VmCtx,
) -> i32 {
    let parent = &mut *(ctx as *mut Host);
    let _ = (mem_base, mem_size); // the window is `vm`'s (#2996: read through the host's view)
    let Some(grants) = read_grant_records(parent, grants_ptr, grants_n, vm) else {
        return 0;
    };
    let lease = temen_interp::Lease {
        budget,
        bytes,
        runs,
    };
    let paged = pager != u32::MAX;
    let built = parent.spawn_detached_child(&grants, child_size, lease, lane, paged);
    // The pager is this program's export, served by this domain's own cell (a pager-capable program
    // runs in one, `jit_proc::locked`); `bytes` is the declared window, which it supplies.
    let paging = match paged.then(|| parent.own_cell()) {
        None => None,
        Some(Some(spawner)) => Some((spawner, pager, bytes)),
        Some(None) => {
            vm.raise(TrapKind::CapFault as i64);
            return 0;
        }
    };
    finish_child_build(parent, built, paging, out, vm)
}

/// PROCESS.md S1b/S1c — install the **canonical-key futex** region recorder on `host` over the window
/// at `mem_base`, unless one already records for that window (a no-op for a null base). The JIT
/// futex thunk has no region map, so a §13 `map` must record which absolute pages alias which region
/// bytes into the JIT registry (`temen_jit::region_canon_record`) and `unmap` must forget them. The
/// `Host` dispatch owns the backing (hence its `os_fd`), but only the cap trampoline — and the op-17
/// pre-map apply, which runs before the child's first `call.cap` — know the window's base. The interp
/// needs none: it canonicalizes via its own `PageProt::Backed`.
///
/// #3059 — a recorder serves one window. A host reused across runs gets a fresh one for each run's
/// window, so it never records at an earlier window's base. A recycled base needs no new recorder:
/// the earlier window forgot its entries as it was released, and the recorder records only a base.
fn install_region_hook(host: &mut Host, mem_base: *mut u8) {
    let base = mem_base as u64;
    if mem_base.is_null() || host.region_hook_window() == Some(base) {
        return;
    }
    host.set_region_hook(Some((
        base,
        std::sync::Arc::new(
            move |win_off: u64, len: u64, mapped: Option<(u64, u64)>| match mapped {
                Some((region_off, backing)) => {
                    temen_jit::region_canon_record(base + win_off, len, backing, region_off)
                }
                None => temen_jit::region_canon_forget_window(base + win_off, len),
            },
        ),
    )));
}

/// Spawn **pre-map admission** on the JIT ([`temen_jit::PremapAdmit`]): the interpreter's
/// `Host::premap_admit` — `1` admitted, `0` refused (bad geometry; the spawn answers `-EINVAL`,
/// charging nothing), `-1` with a `CapFault` raised on `vm` for a forged / wrong-kind handle.
///
/// # Safety
/// `ctx` is the live `*mut Host` (the cap thunk's parent host)); `vm` the spawner's live context.
pub unsafe extern "C" fn premap_admit(
    ctx: *mut c_void,
    region: i32,
    child_off: u64,
    child_size: u64,
    vm: &temen_jit::VmCtx,
) -> i32 {
    let parent = &*(ctx as *mut Host);
    match parent.premap_admit(region, child_off, child_size) {
        Ok(true) => 1,
        Ok(false) => 0,
        Err(t) => {
            vm.raise(t.code()); // #1735: the host's own trap
            -1
        }
    }
}

/// Spawn **pre-map staging** on the JIT ([`temen_jit::PremapStage`]): `Host::stage_premap` — re-grant
/// the region into the built child powerbox and record the pending alias. Nonzero on success.
///
/// # Safety
/// `parent_ctx` is the live `*mut Host`; `child_ctx` a child powerbox cell from
/// [`grant_detached_child_build`].
pub unsafe extern "C" fn premap_stage(
    parent_ctx: *mut c_void,
    child_ctx: *mut c_void,
    region: i32,
    child_off: u64,
) -> i32 {
    let parent = &mut *(parent_ctx as *mut Host);
    let child_cell = &*(child_ctx as *const Mutex<Host>);
    let mut child = child_cell.lock().unwrap_or_else(|e| e.into_inner());
    i32::from(parent.stage_premap(region, child_off, &mut child))
}

/// A fresh window's ready hook on the JIT ([`temen_jit::WindowReady`]) over a shared powerbox cell:
/// every detached child's, on its thread once its window exists, and a locked run's root's. Then
/// [`window_aliases`] — the same `MprotectWindow` (shared page map, NULL guard) and the same futex
/// region recorder its first `call.cap` would set up, so an op-17 pre-mapped page is a real
/// `MAP_SHARED` alias, canonicalized exactly like a self-mapped one. `0` ⇒ the backing cannot be
/// aliased here (a software-only region); the window's guest never runs.
///
/// # Safety
/// `ctx` is the powerbox cell; `[base, base+reserved)` its live reservation; `ro` points at `n_ro`
/// ranges.
pub unsafe extern "C" fn premap_apply(
    ctx: *mut c_void,
    base: *mut u8,
    mapped: u64,
    reserved: u64,
    ro: *const [u64; 2],
    n_ro: usize,
    shadow: temen_interp::ShadowArena,
) -> i32 {
    let ro = ranges(ro, n_ro);
    let cell = &*(ctx as *const Mutex<Host>);
    let mut host = cell.lock().unwrap_or_else(|e| e.into_inner());
    window_aliases(&mut host, base, mapped, reserved, ro, shadow)
}

/// `host`'s fresh window `[base, base+mapped)` starts, before its guest runs: its page map starts
/// ([`Host::start_window_pages`]) with the read-only pages `ro` its data segments made (#2268), as the
/// interpreter's own starts with them, and with `shadow`, the arena its module declared (#2426); then
/// `Host::apply_premap` aliases the op-17 pre-map and a durable thaw's §13 pages (#2025) — all through
/// the window view its first `call.cap` would set up — and the domain holds the window's runs of page
/// state ([`Host::start_window`]).
///
/// # Safety
/// `[base, base+reserved)` is `host`'s live reservation.
unsafe fn window_aliases(
    host: &mut Host,
    base: *mut u8,
    mapped: u64,
    reserved: u64,
    ro: &[[u64; 2]],
    shadow: temen_interp::ShadowArena,
) -> i32 {
    match window_view(host, base, mapped, reserved, ro, shadow) {
        Some(wm) => {
            host.start_window(wm.window_runs());
            1
        }
        None => 0,
    }
}

/// [`window_aliases`] but its charge: the view of `host`'s fresh window that every host-side path
/// takes, its page map started. `None` when a pre-map was refused, or on a target with no window
/// backend.
///
/// # Safety
/// `[base, base+reserved)` is `host`'s live reservation.
#[cfg(any(unix, windows))]
unsafe fn window_view(
    host: &mut Host,
    base: *mut u8,
    mapped: u64,
    reserved: u64,
    ro: &[[u64; 2]],
    shadow: temen_interp::ShadowArena,
) -> Option<MprotectWindow> {
    install_region_hook(host, base);
    host.start_window_pages(base as usize, shadow);
    let mut wm = MprotectWindow::of(host, base, mapped, reserved);
    wm.seed_readonly(ro);
    // §2.2 / #2164 — a demand-paged child's window starts unmapped, as on the interpreters:
    // seeded, then demand-paged, then pre-mapped.
    if wm.table.is_some() {
        wm.demand_page();
    }
    (host.apply_premap(&mut wm) >= 0).then_some(wm)
}
#[cfg(not(any(unix, windows)))]
unsafe fn window_view(
    _host: &mut Host,
    _base: *mut u8,
    _mapped: u64,
    _reserved: u64,
    _ro: &[[u64; 2]],
    _shadow: temen_interp::ShadowArena,
) -> Option<std::convert::Infallible> {
    None
}

/// #2958 slice 3 — the kernel route's window start, after `seed_window`: the window's view
/// ([`window_view`]), what its rules read the window through, and the runs of page state it holds,
/// which the run's activation settles to ([`Host::start_window`]) once it has charged the bound
/// ([`jit_root_window`]), as [`window_aliases`] settles the JIT's own run. `None` as
/// [`window_view`].
///
/// # Safety
/// `[base, base+reserved)` is `host`'s live reservation, kept mapped for as long as `keep` lives:
/// the reader holds it.
pub(crate) unsafe fn start_window_view(
    host: &mut Host,
    base: *mut u8,
    mapped: u64,
    reserved: u64,
    ro: &[[u64; 2]],
    shadow: temen_interp::ShadowArena,
    keep: Arc<dyn std::any::Any + Send + Sync>,
) -> Option<(Arc<dyn temen_interp::FutexWindow + Send + Sync>, u64)> {
    let wm = window_view(host, base, mapped, reserved, ro, shadow)?;
    #[cfg(any(unix, windows))]
    {
        let runs = wm.window_runs();
        Some((Arc::new(KernelWindow(wm, keep)), runs))
    }
    #[cfg(not(any(unix, windows)))]
    {
        let _ = keep;
        match wm {}
    }
}

/// #2958 slice 3 — the JIT's window as the kernel's rules read it: [`MprotectWindow`]'s guarded
/// read, shared by the run's threads, and what keeps the window mapped while it can be read.
#[cfg(any(unix, windows))]
struct KernelWindow(
    MprotectWindow,
    #[allow(dead_code)] Arc<dyn std::any::Any + Send + Sync>,
);

// SAFETY: the view is only read (`&self`), its page map is behind its own lock, and its pointers
// are the run's window, which the view's second field keeps mapped for as long as the view lives.
#[cfg(any(unix, windows))]
unsafe impl Send for KernelWindow {}
#[cfg(any(unix, windows))]
unsafe impl Sync for KernelWindow {}

#[cfg(any(unix, windows))]
impl temen_interp::FutexWindow for KernelWindow {
    fn prepare_wait(&self, addr: u64, width: u32) -> Result<u64, Trap> {
        self.0.prepare_wait(addr, width)
    }
    fn confine_for_notify(&self, addr: u64) -> Result<u64, Trap> {
        self.0.confine_for_notify(addr)
    }
    fn wait_word(&self, base: u64, width: u32) -> Option<u64> {
        self.0.wait_word(base, width)
    }
    fn futex_site(&self, base: u64) -> temen_interp::FutexSite {
        self.0.futex_site(base)
    }
    fn site_key(&self, site: temen_interp::FutexSite) -> temen_interp::FutexKey {
        self.0.site_key(site)
    }
}

/// #2268 — what a JIT run's activation charges for its window before the window exists: its
/// module's declared memory, what `init` grew, a fresh window's bound of runs and the runs a thaw's
/// page map adds to it, and its reservation. The run then settles the runs to what its start made
/// ([`Host::start_window`]). Both of the JIT's routes charge this.
pub(crate) fn jit_root_window(
    m: &Module,
    init: Option<&temen_interp::MemLayout>,
    reserved_log2: u8,
) -> RootWindow {
    let fresh = RootWindow::fresh(m, reserved_log2);
    let Some(init) = init else {
        return fresh;
    };
    let restored = init
        .page_map()
        .window_runs(temen_ir::module_null_guard(), 1u64 << reserved_log2);
    RootWindow {
        grown: init.page_map().grown_bytes(),
        runs: fresh.runs + restored.saturating_sub(temen_ir::WINDOW_RUNS),
        ..fresh
    }
}

/// #2864 — the [`temen_jit::GrantListCheck`] a detached spawn makes before it is admitted: its grant
/// records read from the parent's window, as [`grant_detached_child_build`] reads them, and their
/// handles checked as the interpreters check them ([`Host::check_grant_list`]). `1`, or `0` with the
/// trap raised.
///
/// # Safety
/// `ctx` is the live `*mut Host`; `[mem_base, mem_base + mem_size)` is the parent's mapped window.
pub unsafe extern "C" fn grant_list_check(
    ctx: *mut c_void,
    mem_base: *mut u8,
    mem_size: u64,
    grants_ptr: u64,
    grants_n: u64,
    vm: &temen_jit::VmCtx,
) -> i32 {
    let parent = &mut *(ctx as *mut Host);
    let _ = (mem_base, mem_size); // the window is `vm`'s (#2996: read through the host's view)
    let Some(grants) = read_grant_records(parent, grants_ptr, grants_n, vm) else {
        return 0;
    };
    match parent.check_grant_list(&grants) {
        Ok(()) => 1,
        Err(t) => {
            vm.raise(t.code());
            0
        }
    }
}

/// PROCESS.md §5 / #1287 — the admission for a detached spawn on the JIT
/// ([`temen_jit::BudgetMemTaker`]): `0`, with the lane it reserved written to `lane`, or the
/// refusal's `-errno` (nothing charged) — the spawn refuses probeably, as the interpreter's admission
/// does, with the same code (#2864).
///
/// # Safety
/// `ctx` is the live `*mut Host` (the cap thunk's parent host), and `lane` is writable.
pub unsafe extern "C" fn budget_mem_take(
    ctx: *mut c_void,
    budget: i32,
    bytes: u64,
    runs: u64,
    lane: *mut i64,
) -> i64 {
    let parent = &mut *(ctx as *mut Host);
    // D66 — the same one-call admission the interpreter engines use (`Host::admit_detached_spawn`):
    // the funding budget's lane is reserved against the parent's Σ and its `mem` taken, or neither.
    // The thunk hands the lane to the builder that follows ([`grant_detached_child_build`]), and it
    // comes back through [`lane_give`] when the child-domain executor reaps the task.
    let lease = temen_interp::Lease {
        budget,
        bytes,
        runs,
    };
    match parent.admit_detached_spawn(lease) {
        Ok(reserved) => {
            *lane = reserved;
            0
        }
        Err(refused) => refused.errno(),
    }
}

/// D66 — a reaped detached child returns its lane to the parent ([`temen_jit::LaneGiver`]).
///
/// # Safety
/// `ctx` is the live `*mut Host` (the cap thunk's parent host).
pub unsafe extern "C" fn lane_give(ctx: *mut c_void, lane: i64) {
    let parent = &mut *(ctx as *mut Host);
    parent.give_lane(lane);
}

/// #1587, #1877 — the settling of what [`budget_mem_take`] admitted ([`temen_jit::BudgetMemGiver`]):
/// at the child's end, or for a spawn that failed after the take, its window's `bytes` and its first
/// vCPU go back to `budget` on the parent `Host` ([`Host::release_detached`]). At the child's end what
/// its window grew goes back too, from its own powerbox `child` ([`Host::release_memory`], #1909).
///
/// # Safety
/// `ctx` is the live `*mut Host` (the cap thunk's parent host); `child` is null or a live
/// [`temen_jit::GrantChild::ctx`].
pub unsafe extern "C" fn budget_mem_give(
    ctx: *mut c_void,
    child: *mut c_void,
    budget: i32,
    bytes: u64,
    runs: u64,
) {
    if !child.is_null() {
        // #1936 — the child's end already went through [`child_ended`], which signalled its end post
        // when its root ended; what its window held since, and a child that never ran, go back here
        // without one.
        let child = &*(child as *const Mutex<Host>);
        child
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .release_unsignalled();
    }
    let parent = &mut *(ctx as *mut Host);
    parent.release_detached(temen_interp::Lease {
        budget,
        bytes,
        runs,
    });
}

/// #1936 — [`temen_jit::ChildEnded`]: a detached child's domain ended, at its root's end. What it
/// holds goes back ([`Host::release_memory`]), and its end post is answered, with the run it wakes
/// waiters in, for [`child_end_signal`] once the end is published (#2800).
///
/// # Safety
/// `child` is a live [`temen_jit::GrantChild::ctx`].
pub unsafe extern "C" fn child_ended(child: *mut c_void) -> *mut c_void {
    let child = &*(child as *const Mutex<Host>);
    let mut g = child.lock().unwrap_or_else(|e| e.into_inner());
    match g.release_memory() {
        Some(end) => Box::into_raw(Box::new((end, g.park_hub()))) as *mut c_void,
        None => core::ptr::null_mut(),
    }
}

/// #2800 — [`temen_jit::ChildEndSignal`]: signal the end post [`child_ended`] answered, and wake its
/// waiters in its run.
///
/// # Safety
/// `post` is what [`child_ended`] answered, not null, and not yet signalled; the run whose park hub
/// it names is live (it outlives every task).
pub unsafe extern "C" fn child_end_signal(post: *mut c_void) {
    let (end, hub) = *Box::from_raw(post as *mut (temen_interp::EndPost, usize));
    if let Some((backing, off)) = end.signal().os_key() {
        temen_jit::notify_region_in(hub, backing, off);
    }
}

/// The by-name builders' grant list: [`temen_interp::read_grant_records`] over the parent's window,
/// `vm`'s. `None` with the parse's trap raised on `vm`.
///
/// #2996 — read through `host`'s view of the window, which checks each record against the page map
/// every protection change goes through, as every other host access under the Host lock does: a
/// record on a page the guest cannot read is its `MemoryFault`, as on the interpreters, and never a
/// hardware fault taken with the Host lock held.
fn read_grant_records(
    host: &mut Host,
    grants_ptr: u64,
    grants_n: u64,
    vm: &temen_jit::VmCtx,
) -> Option<Vec<(String, i32)>> {
    #[cfg(any(unix, windows))]
    let read = {
        let w = vm.window();
        let view = MprotectWindow::of(host, w.base, w.mapped, w.reserved);
        move |off: u64, len: usize| view.read_bytes(off, len as u64).ok_or(Trap::MemoryFault)
    };
    // No window backend on any other target (nor a JIT to call this).
    #[cfg(not(any(unix, windows)))]
    let read = {
        let _ = host;
        |_: u64, _: usize| Err::<Vec<u8>, _>(Trap::MemoryFault)
    };
    temen_interp::read_grant_records(grants_ptr, grants_n, read)
        .map_err(|t| vm.raise(t.code()))
        .ok()
}

/// Fill `out` with the child powerbox `built` ([`grant_child`]). `None` (a non-re-grantable handle)
/// is the fail-closed `CapFault`.
unsafe fn finish_child_build(
    parent: &Host,
    built: Option<(Host, i32, i32)>,
    paging: Option<(Arc<Mutex<Host>>, u32, u64)>,
    out: *mut temen_jit::GrantChild,
    vm: &temen_jit::VmCtx,
) -> i32 {
    let Some((child, inst_handle, as_handle)) = built else {
        vm.raise(TrapKind::CapFault as i64);
        return 0;
    };
    *out = grant_child(parent, child, inst_handle, as_handle, paging);
    1
}

/// Wrap a built child powerbox as the two counted shared refs the JIT expects: arm the wake signal,
/// inherit the kill cell. `paging` makes it a demand-paged child (#2164): its spawner's cell, the
/// pager export there, and the declared window's length.
fn grant_child(
    parent: &Host,
    mut child: Host,
    inst_handle: i32,
    as_handle: i32,
    paging: Option<(Arc<Mutex<Host>>, u32, u64)>,
) -> temen_jit::GrantChild {
    // CALLS.md 5c.0 — the child powerbox is **shared**: one ref rides the child thread (compiled
    // against the lock-taking thunk), one is retained by the nursery so `child_offer` can mint a
    // live-impl over it. Each ref is released exactly once via `grant_child_release` (child exit /
    // nursery teardown).
    // CALLS.md 5c.1b, #2173 — inherit the run's park hub, so the parked transport's waits on this
    // cell (its bell is armed with the cell, `Host::into_cell`) are parks of the run.
    child.set_park_hub(parent.park_hub());
    // #1296 — the table reservation a re-granted `Jit` carried into the child (0 ⇒ none), and
    // whether it holds one at all.
    let jit_table_log2 = child.jit_table_log2();
    let holds_jit = child.has_jit_table();
    // D66 — the lane chain the executor gates this child's dispatch on: the child's own `(domain,
    // cap)` (the cap `admit_detached_spawn` reserved and `spawn_detached_child` stamped) under the
    // parent's.
    let (domain, lane_cap) = (child.domain_id(), child.lane_cap());
    let (parent_domain, parent_lane_cap) = (parent.domain_id(), parent.lane_cap());
    // §2.2 / #2164 — a demand-paged child's access table: every page of its declared window
    // unmapped until its window starts (`window_aliases`), and the page past it admitting
    // everything, as the code that tests it expects.
    let pages = paging.map(|(spawner, export, mapped)| {
        use std::sync::atomic::AtomicU8;
        let n = mapped.div_ceil(host_page_size()).max(1);
        let table: Arc<[AtomicU8]> = (0..=n)
            .map(|p| {
                AtomicU8::new(if p == n {
                    temen_ir::PAGE_READ | temen_ir::PAGE_WRITE
                } else {
                    0
                })
            })
            .collect();
        let paging = temen_interp::JitPaging::new(Arc::clone(&table), mapped);
        child.set_jit_pager(spawner, export, paging);
        table.as_ptr()
    });
    let shared = child.into_cell();
    let retained = std::sync::Arc::clone(&shared);
    temen_jit::GrantChild {
        ctx: std::sync::Arc::into_raw(shared) as *mut c_void,
        retained_ctx: std::sync::Arc::into_raw(retained) as *mut c_void,
        inst_handle,
        as_handle,
        jit_table_log2,
        holds_jit,
        grant_handle: 0,
        domain,
        lane_cap,
        parent_domain,
        parent_lane_cap,
        // The child's powerbox holds the table, so the pointer lives as long as its code.
        pages: pages.unwrap_or(core::ptr::null()),
    }
}

/// #2645 — the window an unlocked host procedure's call ([`UnlockedCall`]) runs over on a JIT run
/// whose vCPUs share the domain's host under a lock ([`cap_thunk_locked`]): the JIT's window, each
/// access under that lock. The window's pages are hardware-protected, and every page-protection
/// change runs under the lock, so a copy never meets a page another vCPU is unmapping or protecting:
/// the call keeps, for its window accesses alone, the serialization it had when it ran under the lock.
#[cfg(any(unix, windows))]
struct LockedWindow<'a> {
    window: MprotectWindow,
    host: &'a Mutex<Host>,
}

#[cfg(any(unix, windows))]
fn held(host: &Mutex<Host>) -> std::sync::MutexGuard<'_, Host> {
    host.lock().unwrap_or_else(|e| e.into_inner())
}

#[cfg(any(unix, windows))]
impl GuestMem for LockedWindow<'_> {
    fn read_bytes(&self, ptr: u64, len: u64) -> Option<Vec<u8>> {
        let _held = held(self.host);
        self.window.read_bytes(ptr, len)
    }
    fn write_bytes(&mut self, ptr: u64, data: &[u8]) -> Option<()> {
        let _held = held(self.host);
        self.window.write_bytes(ptr, data)
    }
    fn window_size(&self) -> u64 {
        self.window.window_size()
    }
    fn map(&mut self, offset: u64, len: u64, prot: i32) -> i64 {
        let _held = held(self.host);
        self.window.map(offset, len, prot)
    }
    fn unmap(&mut self, offset: u64, len: u64) -> i64 {
        let _held = held(self.host);
        self.window.unmap(offset, len)
    }
    fn protect(&mut self, offset: u64, len: u64, prot: i32) -> i64 {
        let _held = held(self.host);
        self.window.protect(offset, len, prot)
    }
    fn tail_bytes(&self, offset: u64, len: u64) -> temen_interp::TailBytes {
        let _held = held(self.host);
        self.window.tail_bytes(offset, len)
    }
    fn page_runs(&self, offset: u64, len: u64, change: temen_interp::ClassChange) -> (u64, u64) {
        let _held = held(self.host);
        self.window.page_runs(offset, len, change)
    }
    fn window_runs(&self) -> u64 {
        let _held = held(self.host);
        self.window.window_runs()
    }
    fn map_region(
        &mut self,
        win_off: u64,
        region_off: u64,
        len: u64,
        prot: i32,
        region: u32,
        backing: RegionBacking,
    ) -> i64 {
        let _held = held(self.host);
        self.window
            .map_region(win_off, region_off, len, prot, region, backing)
    }
    fn maps_region(&self, region: u32) -> bool {
        let _held = held(self.host);
        self.window.maps_region(region)
    }
    fn page_size(&self) -> i64 {
        self.window.page_size()
    }
    fn region_page_size(&self) -> i64 {
        self.window.region_page_size()
    }
    fn shadow(&self) -> temen_interp::ShadowArena {
        self.window.shadow()
    }
}

/// A [`GuestMem`] over the JIT's guest window whose `map`/`unmap`/`protect` (the Memory capability,
/// §3e) are backed by **real hardware page protection** on the window pages (`mprotect` on unix,
/// `VirtualAlloc`/`VirtualProtect` on windows), mirrored by a software page-state map. The mirror
/// lets cap-buffer borrows (§7) **fail closed** (`-EFAULT`) on an unmapped/RO page instead of
/// faulting the host outside the guarded call, and bounds growth to the reserved mask domain —
/// keeping this backend bit-identical to the interpreter's paged `Mem` (the §18 oracle, enforced by
/// `jit_diff`'s differential). The page-map model is portable; only the hardware primitives
/// (`hw_protect`/`hw_release_hint`/`hw_unalias`, and `zero_private`'s drop) differ per OS.
///
/// # Safety
/// `base` must point at the JIT guest window: `[base, base+mapped)` initially RW and the whole
/// `[base, base+reserved)` a live inaccessible/RW reservation owned for the call's duration.
#[cfg(any(unix, windows))]
#[derive(Clone)]
pub struct MprotectWindow {
    base: *mut u8,
    mapped: u64,
    reserved: u64,
    /// Host page size ([`host_page_size`], the interpreter's own), the protection granularity.
    page: u64,
    /// Page index ⇒ explicit [`PageState`]; absent ⇒ region default (rw in
    /// `[0, mapped)`, unmapped in the reserved tail). Mirrors `temen_interp`'s page map so the two
    /// backends agree page-for-page. **Shared** ([`Arc<Mutex<…>>`]) so every view of the window sees
    /// the same pages: the run's own ([`RunView`]), a re-entrant call's, and one built after the run's
    /// is replaced. So guest-grown pages stay borrowable. The persistent home is the `Host`
    /// ([`Host::cap_window_pages`]); a one-off [`MprotectWindow::new`] gets a private fresh map.
    prot: CapPageMap,
    /// #964: the marked module's reserved NULL region (`0` = unguarded, the default). `[0, guard)`
    /// reports unmapped to borrow checks and is **refused** to `map`/`unmap`/`protect` (the
    /// `mmap_min_addr` analogue), mirroring the interpreter's `prot_pages`/`check_prot` so the
    /// hardware-protected window and the oracle agree. Set from [`temen_interp::Host::null_guard`]
    /// by the cap thunk ([`MprotectWindow::set_null_guard`]).
    null_guard: u64,
    /// #2426 — the shadow arena the window's module declared: the pages holding its runtime-private
    /// words are refused to `map`/`unmap`/`protect` ([`temen_interp::ShadowArena::fences`]), as the
    /// interpreter's `prot_pages` refuses them. Empty, fencing nothing, until
    /// [`MprotectWindow::set_shadow`].
    shadow: temen_interp::ShadowArena,
    /// #2164 — a demand-paged child's access table ([`temen_interp::JitPaging::table`]), which its
    /// code tests before each access: every write of a declared-window page's state here writes its
    /// byte too, so the two always agree. Its declared window is committed read-write (an unsupplied
    /// page too), so the table, not the hardware, gates its accesses there; host code still trusts
    /// this map. `None` for any other window.
    table: Option<Arc<[std::sync::atomic::AtomicU8]>>,
}

#[cfg(any(unix, windows))]
use temen_ir::PageState;

/// #2319 — the run's view of its window, kept on the calling context
/// ([`temen_jit::VmCtx::thunk_state`]): built by the first call that touches the window, then fitted
/// to each call ([`MprotectWindow::fit`]). So a call neither builds a view nor takes a reference to
/// the page map, which cost 30 of a 74 ns `call.cap`. A call made while another holds the view
/// (guest code under `Jit.invoke` calling back in) builds a view of its own, as every call once did.
#[cfg(any(unix, windows))]
#[derive(Default)]
struct RunView {
    /// The view and the `Host` it is of; `None` until the first call.
    view: core::cell::UnsafeCell<Option<(*const Host, MprotectWindow)>>,
    /// A call holds the view.
    busy: core::sync::atomic::AtomicBool,
}

// SAFETY: a context serves one `call.cap` at a time (`cap_thunk` one caller, #1166;
// `cap_thunk_locked` each under the domain's lock), so only that call's thread reaches the view,
// and `busy` keeps a re-entrant call on the same thread off it ([`RunView::lease`]). The view's raw
// pointers are the window and the host the run itself holds.
#[cfg(any(unix, windows))]
unsafe impl Send for RunView {}
#[cfg(any(unix, windows))]
unsafe impl Sync for RunView {}

#[cfg(any(unix, windows))]
impl RunView {
    /// Hold the view of `host`'s window `[base, base + mapped)`, in a `reserved` reservation, for
    /// one call: the kept one fitted to the call, or a new one where the kept one is of another
    /// window. `None` while another call holds it.
    fn lease(
        &self,
        host: &mut Host,
        base: *mut u8,
        mapped: u64,
        reserved: u64,
    ) -> Option<ViewLease<'_>> {
        use core::sync::atomic::Ordering::Relaxed;
        // A load and a store, not a swap: only the context's own thread comes here (the `Sync`
        // impl's argument), and a swap would cost about what keeping the view saves.
        if self.busy.load(Relaxed) {
            return None;
        }
        self.busy.store(true, Relaxed);
        // Lets the view go however this call ends.
        let lease = ViewLease(self);
        let me: *const Host = host;
        // SAFETY: `busy` gives this call the view until the lease drops.
        let kept = unsafe { &mut *self.view.get() };
        match kept {
            Some((of, w)) if core::ptr::eq(*of, me) && w.views(host, base) => {
                w.fit(host, mapped, reserved)
            }
            _ => *kept = Some((me, MprotectWindow::of(host, base, mapped, reserved))),
        }
        Some(lease)
    }
}

/// A call's hold on its context's [`RunView`]; the next call has the view once this drops.
#[cfg(any(unix, windows))]
struct ViewLease<'a>(&'a RunView);

#[cfg(any(unix, windows))]
impl ViewLease<'_> {
    fn window(&mut self) -> &mut MprotectWindow {
        // SAFETY: the lease holds `busy`, so this is the view's only reference.
        let kept = unsafe { &mut *self.0.view.get() };
        &mut kept.as_mut().expect("a held view is built").1
    }
}

#[cfg(any(unix, windows))]
impl Drop for ViewLease<'_> {
    fn drop(&mut self) {
        self.0
            .busy
            .store(false, core::sync::atomic::Ordering::Relaxed);
    }
}

#[cfg(any(unix, windows))]
impl MprotectWindow {
    /// Wrap the JIT window `[base, base+mapped)` (backed) inside a `reserved` mask domain with a
    /// **private** fresh page map — for a one-off view. Most callers want [`MprotectWindow::new_shared`]
    /// (the `cap_thunk` path) so growth persists across the run's call.cap calls.
    pub fn new(base: *mut u8, mapped: u64, reserved: u64) -> MprotectWindow {
        Self::new_shared(base, mapped, reserved, CapPageMap::default())
    }

    /// Like [`MprotectWindow::new`], but with a **shared** page map (typically the per-run one from
    /// [`Host::cap_window_pages`]) so a guest-grown page committed in one `call.cap` is still seen
    /// committed by a later one — the cap-buffer borrow of grown heap memory no longer fail-closes.
    pub fn new_shared(
        base: *mut u8,
        mapped: u64,
        reserved: u64,
        prot: CapPageMap,
    ) -> MprotectWindow {
        MprotectWindow {
            base,
            mapped,
            reserved: reserved.max(mapped),
            page: host_page_size(),
            prot,
            null_guard: 0,
            shadow: temen_interp::ShadowArena::EMPTY,
            table: None,
        }
    }

    /// The view of `host`'s window `[base, base + mapped)`, in a `reserved` reservation, that every
    /// host-side path takes: the per-run page map, the NULL guard (#964), the runtime-private pages
    /// of its module (#2426), and a demand-paged child's access table (#2164).
    fn of(host: &mut Host, base: *mut u8, mapped: u64, reserved: u64) -> MprotectWindow {
        let pages = host.cap_window_pages(base as usize);
        let mut wm = MprotectWindow::new_shared(base, mapped, reserved, pages);
        wm.table = host.jit_paging().map(|p| p.table);
        wm.fit(host, mapped, reserved);
        wm
    }

    /// #2319 — this view is still of `host`'s window at `base`: it shares the host's page map and
    /// access table for it, so [`MprotectWindow::fit`] makes it the view [`MprotectWindow::of`] would
    /// build. Those two are what a view holds of the host; the rest it takes from each call.
    fn views(&self, host: &Host, base: *mut u8) -> bool {
        let pages = host.cap_window_pages_held(base as usize);
        self.base == base
            && pages.is_some_and(|m| Arc::ptr_eq(m, &self.prot))
            && match (host.jit_paging_table(), &self.table) {
                (None, None) => true,
                (Some(a), Some(b)) => Arc::ptr_eq(a, b),
                _ => false,
            }
    }

    /// The part of [`MprotectWindow::of`] each call sets: the window's backed size and reservation,
    /// the NULL guard (which engages only on a window that holds it), and the shadow arena.
    fn fit(&mut self, host: &Host, mapped: u64, reserved: u64) {
        self.mapped = mapped;
        self.reserved = reserved.max(mapped);
        // #964/#1094: carry the NULL guard into the window backend, so `[0, guard)` is refused to
        // page ops and reads as unmapped to borrow checks, matching the interpreter oracle. Read from
        // `module_null_guard()` — the single chokepoint every tier reads the extent from (INVARIANTS
        // #13: the guard is UNCONDITIONAL, a constant of the layout, not per-run state). It used to
        // come from `Host::null_guard()`, which only became non-zero as a side effect of
        // `set_self_module` — so an embedder that never registered a self module ran the JIT with
        // guard `0` and let a guest `map`/`unmap`/`protect` inside the reserved region the
        // interpreter refuses. The `diff` fuzz target found it: `map(off=8192, len=4096)` is
        // `-EINVAL` on the interpreter and `0` on the JIT.
        self.null_guard = 0;
        self.set_null_guard(temen_ir::module_null_guard());
        // #2426: and the runtime-private pages of a durable module's window, as its start recorded
        // them.
        self.set_shadow(host.cap_window_shadow());
    }

    /// #2426: install the shadow arena the window's module declared (see the `shadow` field).
    pub fn set_shadow(&mut self, shadow: temen_interp::ShadowArena) {
        self.shadow = shadow;
    }

    /// #964: install the NULL guard (see the `null_guard` field) — the twin of
    /// [`temen_interp::Mem::seed_null_guard`], engage rule included, so the two tiers guard and
    /// disengage over exactly the same windows. The guard engages only when it is page-exact and
    /// fits the window; three cases leave it at `0`:
    ///
    /// - `guard == 0` — nothing to install.
    /// - not a multiple of the host page (e.g. a 64 KiB-page aarch64 host against the 16 KiB guard):
    ///   a page-map seed would swallow live scratch above the guard, so both tiers disengage and keep
    ///   per-platform trap parity.
    /// - larger than the window (a module that declares less memory than the guard): seeding would
    ///   unmap the whole window, so a small window stays usable on both tiers.
    ///
    /// Assigning the constant *unconditionally* here once broke the granted-child test: a granted
    /// child's carve is smaller than the guard, the interpreter left it unguarded, and this tier
    /// refused its low pages as unmapped — a `CapFault` where the oracle joins cleanly.
    pub fn set_null_guard(&mut self, guard: u64) {
        // #2847 — a host page is a power of two, so a mask tests page exactness: a call's fit
        // divides nothing.
        debug_assert!(self.page.is_power_of_two());
        if guard == 0 || guard & (self.page - 1) != 0 || guard > self.mapped {
            return;
        }
        self.null_guard = guard;
    }

    /// #2268 — the runs of `pages` of the page map, before and after `change`
    /// ([`temen_interp::page_runs`]).
    fn runs(
        &self,
        pages: core::ops::RangeInclusive<u64>,
        edges: (bool, bool),
        change: temen_interp::ClassChange,
    ) -> (u64, u64) {
        use temen_interp::PageClass;
        let map = self.prot.lock();
        temen_interp::page_runs(
            &map,
            pages,
            self.null_guard / self.page,
            self.mapped.div_ceil(self.page),
            |p, s| match *s {
                PageState::Rw => PageClass::Own(2),
                PageState::Ro => PageClass::Own(1),
                PageState::Unmapped => PageClass::Own(0),
                PageState::Backed {
                    region,
                    off,
                    writable,
                } => PageClass::alias(region, p, off, self.page, writable),
            },
            edges,
            change,
        )
    }

    /// #2268 — record the pages the window's `readonly` data segments made read-only, `ro` (byte
    /// ranges), as the interpreter's `init_data` records them in its own page map: whole pages, in
    /// the backed prefix, and none the NULL guard covers, which is protected after them on every
    /// engine. A fresh window's alone: a thaw's window lays no segment, so its map is the artifact's
    /// (#2307). A page the map already names keeps its entry.
    pub fn seed_readonly(&mut self, ro: &[[u64; 2]]) {
        let guard = self.null_guard / self.page;
        let prefix = self.mapped.div_ceil(self.page);
        let mut map = self.prot.lock();
        for &[start, end] in ro.iter().filter(|r| r[1] > r[0]) {
            for page in (start / self.page).max(guard)..end.div_ceil(self.page).min(prefix) {
                let st = *map.entry(page).or_insert(PageState::Ro);
                self.mirror(page, st.access());
            }
        }
    }

    /// Read one page's explicit state from the shared map (locks; `None` ⇒ absent / region default).
    fn prot_get(&self, page: u64) -> Option<PageState> {
        self.prot.lock().get(&page).copied()
    }
    /// Set one page's explicit state in the shared map.
    fn prot_set(&self, page: u64, st: PageState) {
        self.prot.lock().insert(page, st);
        self.mirror(page, st.access());
    }
    /// Clear one page back to the region default (absent).
    fn prot_clear(&self, page: u64) {
        self.prot.lock().remove(&page);
        // The default is read-write in the declared window, the only pages the table holds.
        self.mirror(page, temen_ir::PAGE_READ | temen_ir::PAGE_WRITE);
    }

    /// #2164 — write declared-window page `page`'s `access` into the access table, after its state in
    /// the map: a supply's bytes, and a map's zeroes, are in place before a vCPU that reads the byte
    /// can reach them.
    fn mirror(&self, page: u64, access: u8) {
        if let Some(t) = &self.table {
            // The last byte is the page past the declared window, which admits every access.
            if let Some(b) = t
                .get(page as usize)
                .filter(|_| (page as usize) < t.len() - 1)
            {
                b.store(access, std::sync::atomic::Ordering::Release);
            }
        }
    }

    /// §2.2 / #2164 — mark the declared window's pages unmapped, demand-paging it, as the
    /// interpreters' `Mem::demand_page` does: every one but those the runtime keeps its words on
    /// (#2438), which are never the pager's to supply and keep their state. The table, all unmapped
    /// until now, takes every page's.
    fn demand_page(&self) {
        let pages = self.mapped.div_ceil(self.page).max(1);
        let mut map = self.prot.lock();
        for page in 0..pages {
            let st = if self.shadow.fences(page, page, self.page) {
                map.get(&page).copied().unwrap_or(PageState::Rw)
            } else {
                map.insert(page, PageState::Unmapped);
                PageState::Unmapped
            };
            self.mirror(page, st.access());
        }
    }

    /// §2.2 / #2164 — supply a demand-paged page: commit it read-write, write `bytes` at its base
    /// `page`, then make it the window's own read-write page, in that order (see [`Self::mirror`]).
    /// Its hardware is read-write unless the guest narrowed it, and committing a committed page is a
    /// no-op. `false` when the OS refused the commit (`vm.max_map_count`, #2268), and nothing changed.
    fn supply(&self, page: u64, bytes: &[u8]) -> bool {
        if !self.hw_protect(page, self.page, 3) {
            return false;
        }
        // SAFETY: `[page, page + bytes.len())` is one page of the declared window (the sink's
        // length), inside the reservation `base` owns, and committed read-write just above.
        unsafe {
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), self.base.add(page as usize), bytes.len())
        };
        self.prot_clear(page / self.page);
        true
    }

    /// One page's access state: `None` ⇒ faults (unmapped), `Some(writable)` ⇒ committed — the
    /// same default rule as the interpreter (`temen_interp::Mem::page_access`).
    fn page_access(&self, page: u64) -> Option<bool> {
        self.access_of(page, self.prot_get(page))
    }

    /// [`Self::page_access`]'s rule, for `page` whose map entry is `st`: the one rule every reader of
    /// this map applies.
    fn access_of(&self, page: u64, st: Option<PageState>) -> Option<bool> {
        // #964: the reserved NULL region reads as unmapped — a cap-buffer borrow at/near NULL is
        // refused exactly as the interpreter's `Unmapped`-seeded page map refuses it.
        if page * self.page < self.null_guard {
            return None;
        }
        match st {
            Some(PageState::Rw) => Some(true),
            Some(PageState::Ro) => Some(false),
            Some(PageState::Backed { writable, .. }) => Some(writable),
            Some(PageState::Unmapped) => None,
            None => (page * self.page < self.mapped).then_some(true),
        }
    }

    /// The window's bound, as the interpreter confines to it: temen-mask's reserved check.
    fn confine(&self, addr: u64, width: u32) -> Result<u64, Trap> {
        // A reservation is a power of two; one that were not would confine to less, fail-closed.
        debug_assert!(self.reserved.is_power_of_two());
        temen_mask::Window::new(self.reserved.ilog2() as u8)
            .checked_reserved(addr, 0, width)
            .ok_or(Trap::MemoryFault)
    }

    /// Whether the word of `width` bytes at confined, aligned `base` is on a page a load may read,
    /// under the map's lock `map`. A §13 alias is read through its shared mapping, at the address the
    /// guest uses, and keyed on its region ([`temen_interp::FutexWindow::futex_site`]).
    fn word_readable(&self, map: &BTreeMap<u64, PageState>, base: u64) -> bool {
        self.access_of(base / self.page, map.get(&(base / self.page)).copied())
            .is_some()
    }
}

/// #2958 slice 3 — the kernel route's window: the rules read the JIT's window through the page map
/// the domain's `Host` keeps for it, the one every host-side access of the window checks
/// ([`MprotectWindow::reprotect`]'s contract).
#[cfg(any(unix, windows))]
impl temen_interp::FutexWindow for MprotectWindow {
    fn prepare_wait(&self, addr: u64, width: u32) -> Result<u64, Trap> {
        let base = self.confine(addr, width)?;
        if !base.is_multiple_of(u64::from(width)) {
            return Err(Trap::MemoryFault);
        }
        let map = self.prot.lock();
        match self.word_readable(&map, base) {
            true => Ok(base),
            false => Err(Trap::MemoryFault),
        }
    }
    fn confine_for_notify(&self, addr: u64) -> Result<u64, Trap> {
        self.confine(addr, 1)
    }
    /// The guarded read: the map check and the load under one hold of the map's lock. Two
    /// mechanisms, for two hazards:
    /// - **The lock** keeps the read off the transient hardware states of the VM's own page ops:
    ///   every page op and `map_region` either revokes the page in the map before it changes the
    ///   hardware or holds the lock across the change ([`MprotectWindow::reprotect`]'s contract).
    ///   Without it, a wait racing a unix map over a live alias (not atomic on macOS) would answer
    ///   `MemoryFault` for a page readable before and after.
    /// - **The recoverable load** ([`temen_jit::try_load_in`], today's route's, for every page)
    ///   covers what no lock of the VM's can: a backing that shrinks outside it (a file a trusted
    ///   host procedure mapped directly, then truncated). The read answers `MemoryFault` and counts
    ///   ([`temen_interp::CapPages::recovered`]); on unix it never faults in host code. (Windows'
    ///   handler does not recover `STATUS_IN_PAGE_ERROR`, but no file region reaches a window there:
    ///   [`new_file_region`] is unix-only.)
    ///
    /// The map check decides the guest's answer for every page the VM's own ops left unreadable; a
    /// page it calls readable that faults anyway (a backing shrunk outside the VM) is the recovered
    /// load's `MemoryFault`. The lock is a leaf: no other lock is taken while it is held, but the
    /// process's fault handler is installed under it on its first call (a `Once`).
    fn wait_word(&self, base: u64, width: u32) -> Option<u64> {
        // A naturally aligned word of at most 8 bytes lies on one page.
        if !matches!(width, 4 | 8) || !base.is_multiple_of(u64::from(width)) {
            return None;
        }
        // The one bound of the window's futex face (temen-mask's).
        let base = self.confine(base, width).ok()?;
        let map = self.prot.lock();
        if !self.word_readable(&map, base) {
            return None;
        }
        // SAFETY: `[self.base, + reserved)` is the window's live reservation (the type's contract).
        let word = unsafe {
            temen_jit::try_load_in(
                self.base,
                self.reserved as usize,
                self.base.add(base as usize),
                width,
            )
        };
        if word.is_none() {
            self.prot.note_recovered();
        }
        drop(map);
        word
    }
    /// A word on a §13 alias parks at its region's byte, so every mapping of that byte rendezvous
    /// (`Mem::futex_site`'s rule); any other word at its address. A window that never held an alias
    /// answers with no lock: `aliased` is set before the first `Backed` entry is written and never
    /// cleared, so a notify that reads it unset while the window's first `map_region` is in flight
    /// keys the word as it was before the map, a legal order of the guest's race with its own page op.
    fn futex_site(&self, base: u64) -> temen_interp::FutexSite {
        if self.prot.aliased() {
            if let Some(PageState::Backed { region, off, .. }) =
                self.prot.lock().get(&(base / self.page)).copied()
            {
                return temen_interp::FutexSite::Region(region, off + base % self.page);
            }
        }
        temen_interp::FutexSite::Anon(base)
    }
    /// The canonical key: a private word on the window's reservation (its base, unique while the run
    /// holds it) and its offset, as the interpreter keys a word on its backing and address; a region
    /// word on its backing's allocation, the identity every engine's region key uses
    /// ([`temen_interp::FutexKey::Region`]). Rendezvous is per run on every engine: a run's waiters
    /// are in its own wait index (executor 2's, the JIT's hub). So today's route, whose JIT waiters key
    /// a region word on its OS handle in the JIT's hub, never shares a run with kernel tasks, and the
    /// two keys never need to meet. A region the window never recorded (unreachable: its pages are
    /// marked only after it is) fails closed, on an identity no backing has.
    fn site_key(&self, site: temen_interp::FutexSite) -> temen_interp::FutexKey {
        match site {
            temen_interp::FutexSite::Anon(off) => {
                temen_interp::FutexKey::Anon(self.base as u64, off)
            }
            temen_interp::FutexSite::Region(region, off) => {
                temen_interp::FutexKey::Region(self.prot.region_ident(region).unwrap_or(0), off)
            }
        }
    }
}

#[cfg(any(unix, windows))]
impl MprotectWindow {
    /// Every page of `[ptr, ptr+len)` is committed (and writable when `write`), within
    /// `[0, reserved)` — the §7 borrow check, mirroring `temen_interp`.
    fn range_committed(&self, ptr: u64, len: u64, write: bool) -> bool {
        let Some(end) = ptr.checked_add(len) else {
            return false;
        };
        if end > self.reserved {
            return false;
        }
        if len == 0 {
            return true;
        }
        (ptr / self.page..=(end - 1) / self.page)
            .all(|p| matches!(self.page_access(p), Some(w) if w || !write))
    }

    /// Validate a `map`/`unmap`/`protect` range and return its inclusive page-index span, or
    /// `-EINVAL` (page-aligned offset, non-zero len, within `[0, reserved)`, clear of the NULL guard
    /// and of a durable module's runtime-private pages) — matching the interpreter's `prot_pages`
    /// (growth into the reserved tail is allowed).
    fn prot_pages(&self, offset: u64, len: u64) -> Result<std::ops::RangeInclusive<u64>, i64> {
        if len == 0 || !offset.is_multiple_of(self.page) {
            return Err(EINVAL);
        }
        // #964: the reserved NULL region is permanent — re-mapping it would make the tiers' baked
        // guard diverge from the live map (the `mmap_min_addr` analogue; interp `prot_pages` twin).
        if offset < self.null_guard {
            return Err(EINVAL);
        }
        let end = offset.checked_add(len).ok_or(EINVAL)?;
        if end > self.reserved {
            return Err(EINVAL);
        }
        let (first, last) = (offset / self.page, (end - 1) / self.page);
        // #2426: the host touches a durable window's runtime-private words outside the guarded
        // call, so a protection the guest gave their pages would fault in the host.
        if self.shadow.fences(first, last, self.page) {
            return Err(EINVAL);
        }
        Ok(first..=last)
    }

    /// Update one page's software state from cap `prot` bits, mirroring `temen_interp::set_prot`:
    /// a read-write page is left absent in the prefix, explicit `Rw` in the reserved tail, and an
    /// unmapped tail page absent unless it `keeps` the contents the window held there (#1909).
    fn set_prot(&mut self, page: u64, prot: i32, keeps: bool) {
        const PROT_READ: i32 = 1;
        const PROT_WRITE: i32 = 2;
        let tail = page * self.page >= self.mapped;
        if prot & PROT_WRITE != 0 {
            if tail {
                self.prot_set(page, PageState::Rw);
            } else {
                self.prot_clear(page);
            }
        } else if prot & PROT_READ != 0 {
            self.prot_set(page, PageState::Ro);
        } else if tail && !(keeps && self.prot_get(page).is_some_and(|p| held_tail(&p))) {
            self.prot_clear(page);
        } else {
            self.prot_set(page, PageState::Unmapped);
        }
    }

    /// Mirror a §13 alias in the software page state: each page of `pages` is committed (RW or RO,
    /// for in-call §7 borrow checks) and names the bytes of `region` it aliases, from `region_off`
    /// on — what a freeze records in place of the page's bytes (#2025). Called once the alias's
    /// mapping is in, never for a refused one, under the map's lock `map`, which the caller held
    /// across the mapping. #2958 slice 4 — the caller has recorded `region`'s backing
    /// ([`temen_interp::CapPages::record_region`]) before, so a reader that sees a page `Backed`
    /// finds the region it keys a futex word on.
    fn mark_backed(
        &self,
        map: &mut BTreeMap<u64, PageState>,
        pages: std::ops::RangeInclusive<u64>,
        region: u32,
        region_off: u64,
        writable: bool,
    ) {
        let first = *pages.start();
        for page in pages {
            let off = region_off + (page - first) * self.page;
            let st = PageState::Backed {
                region,
                off,
                writable,
            };
            map.insert(page, st);
            self.mirror(page, st.access());
        }
    }

    /// The maximal runs of §13 alias pages in `pages`, as `(first, last)` page indices.
    fn alias_runs(&self, pages: std::ops::RangeInclusive<u64>) -> Vec<(u64, u64)> {
        let map = self.prot.lock();
        let mut runs: Vec<(u64, u64)> = Vec::new();
        for (&page, _) in map
            .range(pages)
            .filter(|(_, p)| matches!(p, PageState::Backed { .. }))
        {
            match runs.last_mut() {
                Some((_, last)) if *last + 1 == page => *last = page,
                _ => runs.push((page, page)),
            }
        }
        runs
    }

    /// #2370 — the runs of `pages` a page op leaving them `prot` can change
    /// ([`temen_interp::changed_runs`]): every engine's page map visits the same pages.
    fn changed_runs(&self, pages: std::ops::RangeInclusive<u64>, prot: i32) -> Vec<(u64, u64)> {
        let map = self.prot.lock();
        temen_interp::changed_runs(&map, pages, self.mapped.div_ceil(self.page), prot)
    }

    /// `protect`'s page-map update for one page. A §13 alias stays an alias — only its writability
    /// changes — exactly the interpreter's `Mem::protect`; a `protect(none)` has dropped it already
    /// ([`MprotectWindow::drop_aliases`]).
    fn protect_page(&mut self, page: u64, prot: i32) {
        match self.prot_get(page) {
            Some(PageState::Backed { region, off, .. }) => self.prot_set(
                page,
                PageState::Backed {
                    region,
                    off,
                    writable: prot & 2 != 0,
                },
            ),
            _ => self.set_prot(page, prot, true),
        }
    }

    /// Drop every §13 alias in `pages`, as the interpreter's page ops do when they end one: a run
    /// loses its access in the page map, then [`MprotectWindow::hw_unalias`] makes it the window's
    /// own again — private, zero, inaccessible — so nothing the op does next reaches the region,
    /// which every other mapping of it still reads (#1707). `0`, or the `-errno` of a refusal.
    fn drop_aliases(&mut self, pages: std::ops::RangeInclusive<u64>) -> i64 {
        for run in self.alias_runs(pages) {
            let mut e = 0;
            self.reprotect_with(
                &[run],
                |w| (run.0..=run.1).for_each(|page| w.set_prot(page, 0, false)),
                |w, start, len| {
                    e = w.hw_unalias(start, len);
                    e == 0
                },
                |_, _| {},
            );
            if e != 0 {
                return e;
            }
        }
        0
    }

    /// **The one way a page op changes the window's hardware** (#2958 slice 3), and the contract
    /// every host-side reader of the window rests on: **a page readable in the page map is readable
    /// in hardware for as long as the reader holds the map's lock**, for every change the VM makes
    /// to the window's hardware while a reader can run. Each keeps it in one of two ways: it
    /// revokes the page in the map before it changes the hardware and grants the new state only once
    /// the hardware has it, or it holds the map's lock across the hardware change and the map's
    /// update. (The changes made before any reader exists or after every vCPU has gone are listed
    /// below.) So a reader that checks the map and loads under one hold of the lock
    /// ([`temen_interp::FutexWindow::wait_word`]) meets no transient state of the VM's own page
    /// ops. What the contract cannot cover is a backing that shrinks outside the VM (a host file
    /// truncated under a mapping): `wait_word`'s load is recoverable for that, and counts what it
    /// recovers. A grant the reader misses answers a fault the guest raced itself into. **Every host copy of
    /// guest memory and every page op is made under the domain's `Host` lock; `wait_word` is the
    /// exception and takes the page-map lock** (pinned by `jit_kernel.rs`'s
    /// `a_stream_write_racing_page_ops_on_its_buffer_never_faults_the_host`).
    ///
    /// Here the page op's `revoke` first takes from the map whatever access the op takes away, then
    /// `hw` changes each run of `runs` (page indices) in hardware, then `grant` gives each of their
    /// pages its new state in the map. A hardware call the OS refuses (`ENOMEM` past
    /// `vm.max_map_count`, #2268) stops the op with the map granting no more than the hardware may:
    /// `-ENOMEM`, and no grant.
    ///
    /// Each change to the window's hardware, and how it keeps the contract:
    /// - [`GuestMem::map`], `unmap`, `protect` and the §13 alias drop
    ///   ([`MprotectWindow::drop_aliases`]): here, revoke first;
    /// - a §13 `map_region` on unix: holds the lock across its `MAP_FIXED` replacement, which is
    ///   not atomic to a concurrent reader on every OS (macOS);
    /// - a §13 `map_region` on windows: revokes each granule first, then grants once every view
    ///   is in;
    /// - a demand-paged child's `supply`: grants only, hardware first;
    /// - outside this type, the window's start (`CompiledModule::seed_window`, before any reader),
    ///   a snapshot's `restore_rw` (grants, after every vCPU has gone), and a fork's copy (a new
    ///   window).
    fn reprotect(
        &mut self,
        runs: &[(u64, u64)],
        revoke: impl FnOnce(&mut Self),
        hw: impl FnMut(&Self, u64, u64) -> bool,
        grant: impl Fn(&mut Self, u64),
    ) -> i64 {
        match self.reprotect_with(runs, revoke, hw, grant) {
            true => 0,
            false => ENOMEM,
        }
    }

    /// [`MprotectWindow::reprotect`], answering whether every hardware call succeeded.
    fn reprotect_with(
        &mut self,
        runs: &[(u64, u64)],
        revoke: impl FnOnce(&mut Self),
        mut hw: impl FnMut(&Self, u64, u64) -> bool,
        grant: impl Fn(&mut Self, u64),
    ) -> bool {
        revoke(self);
        for &(first, last) in runs {
            if !hw(self, first * self.page, (last + 1 - first) * self.page) {
                return false;
            }
        }
        for page in runs.iter().flat_map(|&(first, last)| first..=last) {
            grant(self, page);
        }
        true
    }

    // ---- the hardware primitives (the only per-OS part) -----------------------------------------
    // All take a **page-aligned** `[off, off+len)` already validated `⊆ reserved` by `prot_pages`, and
    // say whether the OS applied the change. It can refuse one (`ENOMEM` once the process holds
    // `vm.max_map_count` mappings, #2268), leaving the old protection or, over several mappings, a
    // mix of old and new. So a page op never lets the page map grant more than the hardware might:
    // a page losing access loses it in the map *before* the hardware call ([`MprotectWindow::narrow`]),
    // and one gaining access gains it only once the call succeeded. Host code trusts the map (a §7
    // borrow check, then a plain copy), so a map ahead of the hardware would fault the host outside
    // any guarded call. A refused op returns `-ENOMEM`.

    /// Give `[off, off+len)` the cap `prot` bits (`0` none / `1` read / `3` read-write) without
    /// touching its contents. On unix the reservation is `MAP_NORESERVE`, so `mprotect` alone commits
    /// (a page never touched reads zero). On windows the tail is a **placeholder** reservation
    /// (`temen-jit`'s `mem::pal`), which a plain `VirtualAlloc(MEM_COMMIT)` cannot commit — it must be
    /// split and replace-committed — and one `VirtualProtect` cannot span a §13 view; the JIT's own
    /// primitives do both, so the two stay identical (committing is idempotent: a committed page is
    /// re-asserted RW, never re-zeroed).
    #[cfg(unix)]
    fn hw_protect(&self, off: u64, len: u64, prot: i32) -> bool {
        const PROT_READ: i32 = 1;
        const PROT_WRITE: i32 = 2;
        let hw = if prot & PROT_WRITE != 0 {
            libc::PROT_READ | libc::PROT_WRITE
        } else if prot & PROT_READ != 0 {
            libc::PROT_READ
        } else {
            libc::PROT_NONE
        };
        // SAFETY: `[base+off, +len)` is within the reserved mapping (validated), owned for the call.
        unsafe { libc::mprotect(self.base.add(off as usize) as *mut c_void, len as usize, hw) == 0 }
    }
    #[cfg(windows)]
    fn hw_protect(&self, off: u64, len: u64, prot: i32) -> bool {
        // SAFETY: `[base+off, +len)` is within the reservation that produced `self.base` (validated).
        unsafe {
            let p = self.base.add(off as usize);
            temen_jit::win_commit_rw(p, len as usize)
                && temen_jit::win_protect(p, len as usize, prot)
        }
    }

    /// Hint the OS to drop the physical backing of `[off, off+len)` after zeros were written over it
    /// (a pure memory-footprint optimization: the zeros already make a re-`map` read zero), so it need
    /// not be exact: `MADV_DONTNEED` on unix; a no-op on windows (the pages stay committed-but-
    /// `NOACCESS`, which keeps the snapshot's `restore_rw` able to read the backed prefix).
    #[cfg(unix)]
    fn hw_release_hint(&self, off: u64, len: u64) {
        // SAFETY: `[base+off, +len)` is within the reserved mapping (validated), owned for the call.
        unsafe {
            libc::madvise(
                self.base.add(off as usize) as *mut c_void,
                len as usize,
                libc::MADV_DONTNEED,
            );
        }
    }
    #[cfg(windows)]
    fn hw_release_hint(&self, _off: u64, _len: u64) {}

    /// Make the window's own (non-§13) pages `[off, off+len)` read zero (#2267). On Linux, Android's
    /// kernel included, they are **dropped** with `MADV_DONTNEED`, which is exact on this private
    /// anonymous reservation whatever the pages' protection (zero-fill on demand), so a fresh commit
    /// stays non-resident until the guest touches it. Elsewhere — Darwin treats `MADV_DONTNEED` as
    /// advisory, windows keeps committed pages — zeros are written, and `release` then hints their
    /// backing away. `false` if the OS refused to make the range writable, so nothing was zeroed.
    /// Never call it over a §13 alias: dropping a shared page re-reads the region instead of zeroing.
    fn zero_private(&self, off: u64, len: u64, release: bool) -> bool {
        #[cfg(any(target_os = "linux", target_os = "android"))]
        {
            // SAFETY: page-aligned, within the reserved mapping (validated), and private anonymous.
            let rc = unsafe {
                libc::madvise(
                    self.base.add(off as usize) as *mut c_void,
                    len as usize,
                    libc::MADV_DONTNEED,
                )
            };
            if rc == 0 {
                return true;
            }
        }
        if !self.hw_protect(off, len, 3) {
            return false;
        }
        // SAFETY: the range is committed read-write (just above) and within the reserved mapping.
        unsafe { std::ptr::write_bytes(self.base.add(off as usize), 0, len as usize) };
        if release {
            self.hw_release_hint(off, len);
        }
        true
    }

    /// Before a page op changes the hardware: give each page of `pages` that `apply` leaves with
    /// *less* access than it has now — `prot` grants less — its new state already (see the hardware
    /// primitives). The op runs `apply` over every page it changes once the hardware has; on the
    /// pages narrowed here that repeats the same update. A page that loses access holds some now, so
    /// only the pages that hold something are visited (#2370).
    fn narrow(
        &mut self,
        pages: std::ops::RangeInclusive<u64>,
        prot: i32,
        apply: impl Fn(&mut Self, u64),
    ) {
        let rank = |access: Option<bool>| match access {
            None => 0,
            Some(false) => 1,
            Some(true) => 2,
        };
        let new = if prot & 2 != 0 {
            2
        } else if prot & 1 != 0 {
            1
        } else {
            0
        };
        for (first, last) in self.changed_runs(pages, 0) {
            for page in first..=last {
                if new < rank(self.page_access(page)) {
                    apply(self, page);
                }
            }
        }
    }

    /// Drop the §13 alias over `[off, off+len)`: the range stops being the region's memory and is
    /// the window's own again — private, zero, inaccessible — with the region's bytes untouched for
    /// every other mapping of it. On unix, a fresh private anonymous `MAP_FIXED` mapping replaces
    /// the shared one. On windows the range must be whole views (allocation granules, as `map_region`
    /// placed them): each view is released back to a placeholder, then committed as private memory
    /// like the rest of the backed prefix, and protected `none`. `0`, or the `-errno` of a refusal:
    /// the caller has already taken the range's access away in the page map.
    #[cfg(unix)]
    fn hw_unalias(&self, off: u64, len: u64) -> i64 {
        // SAFETY: `[base+off, +len)` is within the reserved mapping (validated); `MAP_FIXED` replaces
        // exactly those pages, which are this window's (the shared view is dropped, not the region).
        let p = unsafe {
            libc::mmap(
                self.base.add(off as usize) as *mut c_void,
                len as usize,
                libc::PROT_NONE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_FIXED | libc::MAP_NORESERVE,
                -1,
                0,
            )
        };
        if p == libc::MAP_FAILED {
            ENOMEM
        } else {
            0
        }
    }
    #[cfg(windows)]
    fn hw_unalias(&self, off: u64, len: u64) -> i64 {
        use windows_sys::Win32::System::Memory::{
            UnmapViewOfFile2, MEMORY_MAPPED_VIEW_ADDRESS, MEM_PRESERVE_PLACEHOLDER,
        };
        use windows_sys::Win32::System::Threading::GetCurrentProcess;
        let gran = temen_interp::host_region_granularity();
        if !off.is_multiple_of(gran) || !len.is_multiple_of(gran) {
            return EINVAL;
        }
        // SAFETY: GetCurrentProcess returns the current-process pseudo-handle; always safe.
        let proc = unsafe { GetCurrentProcess() };
        for i in 0..len / gran {
            let addr = MEMORY_MAPPED_VIEW_ADDRESS {
                // SAFETY: in the reservation (validated); `map_region` mapped a view at each granule.
                Value: unsafe { self.base.add((off + i * gran) as usize) } as *mut c_void,
            };
            // SAFETY: `addr` is the base of a view `map_region` placed; releasing it with
            // `MEM_PRESERVE_PLACEHOLDER` leaves the placeholder the window's reservation had.
            if unsafe { UnmapViewOfFile2(proc, addr, MEM_PRESERVE_PLACEHOLDER) } == 0 {
                return EINVAL;
            }
        }
        if self.hw_protect(off, len, 0) {
            0
        } else {
            ENOMEM
        }
    }
}

#[cfg(any(unix, windows))]
/// #1909 — whether a reserved-tail page in this state is the window's own memory, which its budget
/// pays for: `temen_interp`'s rule over the JIT's page states (an unmapped tail page is absent, so a
/// tail `Unmapped` page kept its contents).
fn held_tail(p: &PageState) -> bool {
    matches!(p, PageState::Rw | PageState::Ro | PageState::Unmapped)
}

impl GuestMem for MprotectWindow {
    /// The reserved mask domain — what the interpreter's `Mem` answers (`window.reserved()`), and the
    /// bound an `execve`'s window check reads. #1768: without it the JIT's window reported the trait
    /// default `0` ("no window"), and every `execve` on the JIT was refused `-E2BIG`.
    fn window_size(&self) -> u64 {
        self.reserved
    }
    fn read_bytes(&self, ptr: u64, len: u64) -> Option<Vec<u8>> {
        if !self.range_committed(ptr, len, false) {
            return None;
        }
        // SAFETY: range_committed proved every page mapped+readable and `[ptr,ptr+len) ⊆ reserved`.
        let w = unsafe { std::slice::from_raw_parts(self.base, self.reserved as usize) };
        Some(w[ptr as usize..(ptr + len) as usize].to_vec())
    }
    fn write_bytes(&mut self, ptr: u64, data: &[u8]) -> Option<()> {
        if !self.range_committed(ptr, data.len() as u64, true) {
            return None;
        }
        // SAFETY: range_committed proved every page mapped+writable and the range ⊆ reserved.
        let w = unsafe { std::slice::from_raw_parts_mut(self.base, self.reserved as usize) };
        w[ptr as usize..ptr as usize + data.len()].copy_from_slice(data);
        Some(())
    }
    /// §3e op 0 `map`: (re)commit the **whole pages** covering `[offset,offset+len)` with `prot`,
    /// zero-filled — including **growth** into the reserved tail. The commit/zero/protect span the
    /// page range, not the raw `[offset, len)`, so the zeroing is page-granular and matches the
    /// interpreter's per-page `Mem::map` on any host page size (on a 16 KiB host, `len` may be a
    /// fraction of a page). A range holding a §13 alias is refused, `-EEXIST`, nothing changed, as
    /// the interpreter's is (#3173).
    fn map(&mut self, offset: u64, len: u64, prot: i32) -> i64 {
        let pages = match self.prot_pages(offset, len) {
            Ok(p) => p,
            Err(e) => return e,
        };
        if !self.alias_runs(pages.clone()).is_empty() {
            return EEXIST;
        }
        let runs = self.changed_runs(pages.clone(), prot);
        // Zero them (a fresh commit reads zero; dropped rather than written, so they stay unbacked
        // until touched) and apply the requested protection.
        self.reprotect(
            &runs,
            |w| w.narrow(pages, prot, |w, page| w.set_prot(page, prot, false)),
            |w, start, len| w.zero_private(start, len, false) && w.hw_protect(start, len, prot),
            |w, page| w.set_prot(page, prot, false),
        )
    }
    /// §3e op 1 `unmap`: decommit the **whole pages** covering `[offset,offset+len)` — any access
    /// faults, and a re-`map` reads zero. Operates on the page range (page-granular work needs whole
    /// pages) to match `Mem::unmap`.
    ///
    /// The range is **zeroed** so a later re-`map` reads zero on every platform: on Linux by
    /// dropping the pages (`MADV_DONTNEED`, exact for private anonymous memory — the next fault
    /// returns a fresh zero page), elsewhere by writing zeros, since Darwin treats `MADV_DONTNEED` as
    /// advisory (stale bytes survive) and windows keeps the page committed; their backing is then
    /// hinted away.
    fn unmap(&mut self, offset: u64, len: u64) -> i64 {
        let pages = match self.prot_pages(offset, len) {
            Ok(p) => p,
            Err(e) => return e,
        };
        // The runs it changes (#2370), named before an alias it drops leaves the page map.
        let runs = self.changed_runs(pages.clone(), 0);
        // A §13 alias is the region's memory, not the window's: it is dropped before the zeroing,
        // which then never reaches the region (the oracle's `Mem::unmap` re-points the page at the
        // domain's own backing). Every page loses its access in the page map before the hardware.
        let e = self.drop_aliases(pages);
        if e != 0 {
            return e;
        }
        // Zero it, then protect NONE so any later access faults (detect-and-kill).
        self.reprotect(
            &runs,
            |w| {
                for page in runs.iter().flat_map(|&(first, last)| first..=last) {
                    w.set_prot(page, 0, false);
                }
            },
            |w, start, len| w.zero_private(start, len, true) && w.hw_protect(start, len, 0),
            |_, _| {},
        )
    }
    fn tail_bytes(&self, offset: u64, len: u64) -> temen_interp::TailBytes {
        let Ok(pages) = self.prot_pages(offset, len) else {
            return temen_interp::TailBytes::default();
        };
        let map = self.prot.lock();
        temen_interp::window_tail_bytes(&map, pages, self.mapped, self.page, held_tail, |p| {
            matches!(p, PageState::Backed { .. })
        })
    }
    /// The runs here are the window's real mappings: one per run of equal protection, one per
    /// §13 view (see [`temen_interp::PageClass`]).
    fn page_runs(&self, offset: u64, len: u64, change: temen_interp::ClassChange) -> (u64, u64) {
        let Ok(pages) = self.prot_pages(offset, len) else {
            return (0, 0);
        };
        let (first, last) = (*pages.start(), *pages.end());
        let end = self.reserved.div_ceil(self.page) - 1;
        let (lo, hi) = (first.saturating_sub(1), (last + 1).min(end));
        self.runs(lo..=hi, (lo < first, hi > last), change)
    }
    fn window_runs(&self) -> u64 {
        match self.reserved.div_ceil(self.page) {
            0 => 0,
            pages => {
                let keep = temen_interp::ClassChange::Keep;
                self.runs(0..=pages - 1, (false, false), keep).0
            }
        }
    }
    /// §3e op 2 `protect`: change protection without touching backing (the D40 RO mechanism). A
    /// never-mapped reserved tail page becomes addressable (on windows `hw_protect` commits it),
    /// matching the interpreter's "absent page reads zero" model, and live contents are never zeroed.
    fn protect(&mut self, offset: u64, len: u64, prot: i32) -> i64 {
        let pages = match self.prot_pages(offset, len) {
            Ok(p) => p,
            Err(e) => return e,
        };
        // The runs it changes (#2370), named before an alias it drops leaves the page map.
        let runs = self.changed_runs(pages.clone(), prot);
        // Neither R nor W left ends a §13 alias, as in the interpreter: the shared view goes too.
        if prot & 3 == 0 {
            let e = self.drop_aliases(pages.clone());
            if e != 0 {
                return e;
            }
        }
        self.reprotect(
            &runs,
            |w| w.narrow(pages, prot, |w, page| w.protect_page(page, prot)),
            |w, start, len| w.hw_protect(start, len, prot),
            |w, page| w.protect_page(page, prot),
        )
    }
    /// §3e op 3 `page_size`: the hardware protection granularity (`self.page` = the host page) —
    /// the unit `map`/`unmap`/`protect` round to, matching the interpreter's `Mem::page_size` on the
    /// same host so the two backends agree.
    /// #2358 — from the page map [`MprotectWindow::map_region`] marks, as the paged `Mem` answers
    /// from its own.
    fn maps_region(&self, region: u32) -> bool {
        let map = self.prot.lock();
        map.values()
            .any(|s| matches!(*s, PageState::Backed { region: r, .. } if r == region))
    }
    fn page_size(&self) -> i64 {
        self.page as i64
    }

    /// §13 op 0 `map`: alias a `SharedRegion` into the window with a **real shared mapping** —
    /// `mmap(MAP_SHARED | MAP_FIXED)` of the region's `os_fd` over `[win_off, win_off+len)`, so two
    /// mappings of the same region (here, or in another window) name the *same* physical pages: true
    /// hardware aliasing with zero per-access overhead (§13). The mapping persists in the window's
    /// reservation across `call.cap`s — this `MprotectWindow` is rebuilt per call, but the OS mapping
    /// and the region fd (owned by the `Host`'s backing) are not. Validation mirrors the interpreter's
    /// `Mem::map_region`. Wired on Linux (`memfd`); macOS/windows are a follow-up (→ `-EINVAL`).
    fn map_region(
        &mut self,
        win_off: u64,
        region_off: u64,
        len: u64,
        prot: i32,
        region: u32,
        backing: RegionBacking,
    ) -> i64 {
        #[cfg(unix)]
        {
            const PROT_READ: i32 = 1;
            const PROT_WRITE: i32 = 2;
            let pages = match self.prot_pages(win_off, len) {
                Ok(p) => p,
                Err(e) => return e,
            };
            if !region_off.is_multiple_of(self.page) || prot & PROT_READ == 0 {
                return EINVAL;
            }
            match region_off.checked_add(len) {
                Some(end) if end <= backing.size() => {}
                _ => return EINVAL,
            }
            let Some(fd) = backing.os_fd() else {
                return EINVAL;
            };
            let writable = prot & PROT_WRITE != 0;
            let start = *pages.start() * self.page;
            // Whole-page span covering `[win_off, win_off+len)`. The region fd is page-rounded ≥ this,
            // so `region_off + plen` never maps past EOF (no SIGBUS); bytes past the logical region
            // size read zero on both backends.
            let plen = (*pages.end() + 1 - *pages.start()) * self.page;
            let hw = if writable {
                libc::PROT_READ | libc::PROT_WRITE
            } else {
                libc::PROT_READ
            };
            // The page map's lock is held across the replacement and the marking, so a host reader
            // that checks the map and loads under it ([`temen_interp::FutexWindow::wait_word`])
            // never meets the replacement midway: a `MAP_FIXED` over a live mapping is not atomic to
            // a concurrent reader on every OS (macOS faults one, #2958 slice 4). No other host
            // reader runs outside the `Host` lock this call holds; the guest's own loads that race
            // it fault into the guest, on macOS and Windows only (#3050). A refused `mmap` leaves
            // the window, and so its map, as they were.
            // #2958 slice 4 — the backing's identity, which the page map keys a region word on, is
            // recorded once the call is valid and before the map's lock is taken, so the identity
            // lock is never taken under it. (A refused `mmap` leaves the entry, which keys nothing
            // until a page of the region is `Backed`.)
            self.prot.record_region(region, &backing);
            let mut map = self.prot.lock();
            // SAFETY: `[base+start, +plen) ⊆` the reserved window (validated by `prot_pages`).
            // `MAP_FIXED` replaces those reserved pages with a shared mapping of the region fd at
            // `region_off`; the fd outlives the run (held by the Host's backing).
            let p = unsafe {
                libc::mmap(
                    self.base.add(start as usize) as *mut c_void,
                    plen as usize,
                    hw,
                    libc::MAP_SHARED | libc::MAP_FIXED,
                    fd,
                    region_off as libc::off_t,
                )
            };
            if p == libc::MAP_FAILED {
                // `MAP_FIXED` checks the mapping limit before it replaces anything, so the range is
                // as it was (#2268).
                return match std::io::Error::last_os_error().raw_os_error() {
                    Some(libc::ENOMEM) => ENOMEM,
                    _ => EINVAL,
                };
            }
            self.mark_backed(&mut map, pages, region, region_off, writable);
            0
        }
        // §13 windows (issue #1): real shared mappings via **placeholder reservations**. The JIT
        // window is one `MEM_RESERVE_PLACEHOLDER` reservation (`temen-jit::mem`); to alias a section at
        // a fixed sub-range we free that sub-range back to a placeholder (`MEM_PRESERVE_PLACEHOLDER`)
        // — whether it is currently committed (the backed prefix) or an untouched placeholder tail —
        // then replace it with a view of the section (`MapViewOfFile3(MEM_REPLACE_PLACEHOLDER)`). Two
        // mappings of the same section then name the same physical pages: true hardware aliasing,
        // zero per-access overhead, persisting across `call.cap`s (the OS view + the section handle
        // held by the `Host` backing outlive this per-call `MprotectWindow`). Mirrors the unix path,
        // but at **allocation-granularity** (64 KiB) — what `MapViewOfFile3` requires for the
        // placement address and the section offset (the guest aligns to `region_page_size`, which
        // reports this granularity on windows).
        #[cfg(windows)]
        {
            use windows_sys::Win32::Foundation::HANDLE;
            use windows_sys::Win32::System::Memory::{
                MapViewOfFile3, VirtualFree, MEM_PRESERVE_PLACEHOLDER, MEM_RELEASE,
                MEM_REPLACE_PLACEHOLDER, PAGE_READONLY, PAGE_READWRITE,
            };
            use windows_sys::Win32::System::Threading::GetCurrentProcess;
            const PROT_READ: i32 = 1;
            const PROT_WRITE: i32 = 2;
            // Validate the window range (page-granular, within `[0, reserved)`) like unix…
            let pages = match self.prot_pages(win_off, len) {
                Ok(p) => p,
                Err(e) => return e,
            };
            // …then add the windows-only allocation-granularity constraints `MapViewOfFile3` imposes.
            let gran = temen_interp::host_region_granularity();
            if prot & PROT_READ == 0
                || !win_off.is_multiple_of(gran)
                || !region_off.is_multiple_of(gran)
                || !len.is_multiple_of(gran)
            {
                return EINVAL;
            }
            match region_off.checked_add(len) {
                Some(end) if end <= backing.size() => {}
                _ => return EINVAL,
            }
            let Some(section) = backing.os_section() else {
                return EINVAL;
            };
            let section = section as HANDLE;
            let writable = prot & PROT_WRITE != 0;
            let flags = if writable {
                PAGE_READWRITE
            } else {
                PAGE_READONLY
            };
            // The backing's identity, recorded as on unix: once valid, outside the map's lock.
            self.prot.record_region(region, &backing);
            // SAFETY: GetCurrentProcess returns the current-process pseudo-handle; always safe.
            let proc = unsafe { GetCurrentProcess() };
            // Map one allocation granule at a time so each free-to-placeholder targets a single,
            // self-contained sub-range (committed prefix granule *or* placeholder tail granule).
            for i in 0..(len / gran) {
                let addr = unsafe { self.base.add((win_off + i * gran) as usize) };
                let roff = region_off + i * gran;
                // Freeing the granule to a placeholder leaves it inaccessible until its view lands,
                // so its pages lose their access in the map first ([`Self::reprotect`]'s contract),
                // and gain the alias once every view is in. A granule after a failing one is left as
                // it was.
                let first = *pages.start() + i * (gran / self.page);
                for page in first..first + gran / self.page {
                    self.set_prot(page, 0, false);
                }
                // SAFETY: `[addr, addr+gran) ⊆` the reserved window (validated by `prot_pages`).
                // Free-to-placeholder decommits whatever is there (committed or placeholder) leaving
                // an exact placeholder; `MapViewOfFile3(MEM_REPLACE_PLACEHOLDER)` then aliases the
                // section over it. The section (held by the `Host` backing) outlives the run.
                unsafe {
                    VirtualFree(
                        addr as *mut c_void,
                        gran as usize,
                        MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER,
                    );
                    let view = MapViewOfFile3(
                        section,
                        proc,
                        addr as *const c_void,
                        roff,
                        gran as usize,
                        MEM_REPLACE_PLACEHOLDER,
                        flags,
                        core::ptr::null_mut(),
                        0,
                    );
                    if view.Value.is_null() {
                        // Fold GetLastError into the return so a red CI run names the failing call.
                        // The granules before this one alias the region now, and this one may have
                        // gone back to a placeholder: the page map says so, never more (#2268).
                        let err = EINVAL - last_error_win();
                        let (first, per) = (*pages.start(), gran / self.page);
                        if i > 0 {
                            self.mark_backed(
                                &mut self.prot.lock(),
                                first..=first + i * per - 1,
                                region,
                                region_off,
                                writable,
                            );
                        }
                        for page in first + i * per..first + (i + 1) * per {
                            self.set_prot(page, 0, false);
                        }
                        return err;
                    }
                }
            }
            self.mark_backed(&mut self.prot.lock(), pages, region, region_off, writable);
            0
        }
        #[cfg(not(any(unix, windows)))]
        {
            let _ = (win_off, region_off, len, prot, region, backing);
            EINVAL
        }
    }

    fn shadow(&self) -> temen_interp::ShadowArena {
        self.shadow
    }
}

/// `GetLastError()` as a non-negative `i64`, for folding into a `-EINVAL`-shaped return so a failing
/// Win32 call is identifiable in CI logs (no debugger). Windows-only.
#[cfg(windows)]
fn last_error_win() -> i64 {
    use windows_sys::Win32::Foundation::GetLastError;
    // SAFETY: GetLastError reads thread-local state; always safe.
    unsafe { GetLastError() as i64 }
}

/// Create a fresh anonymous, `cap`-byte OS shared-memory fd: `memfd_create` on Linux and Android
/// (Bionic has no `shm_open`, and has `memfd_create` from API level 30), an immediately-`shm_unlink`ed
/// POSIX `shm_open` object on other unix (macOS). The fd keeps the (unlinked) object alive; closing
/// it reclaims the memory. Sized with `ftruncate` so a window `mmap` of whole pages
/// never faults past EOF.
#[cfg(unix)]
fn create_region_fd(cap: usize) -> std::io::Result<std::os::fd::OwnedFd> {
    use std::os::fd::{FromRawFd, OwnedFd};
    #[cfg(any(target_os = "linux", target_os = "android"))]
    // SAFETY: a valid NUL-terminated name; returns a fresh owned fd or -1.
    let raw = unsafe { libc::memfd_create(c"temen_region".as_ptr(), libc::MFD_CLOEXEC) };
    #[cfg(not(any(target_os = "linux", target_os = "android")))]
    let raw = {
        use std::sync::atomic::{AtomicU64, Ordering};
        static SEQ: AtomicU64 = AtomicU64::new(0);
        // A short unique name (POSIX shm names are length-capped): "/temen<pid·seq in hex>".
        let uniq = ((std::process::id() as u64) << 24) ^ SEQ.fetch_add(1, Ordering::Relaxed);
        let name = format!("/temen{uniq:x}\0");
        // SAFETY: a valid NUL-terminated name; O_EXCL so we own a fresh object, or -1.
        let raw = unsafe {
            libc::shm_open(
                name.as_ptr() as *const libc::c_char,
                libc::O_RDWR | libc::O_CREAT | libc::O_EXCL,
                0o600 as libc::c_int,
            )
        };
        if raw >= 0 {
            // Unlink now: the open fd keeps the object usable; it's anonymous + auto-reclaimed on close.
            // SAFETY: `name` is the just-created object's NUL-terminated name.
            unsafe { libc::shm_unlink(name.as_ptr() as *const libc::c_char) };
        }
        raw
    };
    if raw < 0 {
        return Err(std::io::Error::last_os_error());
    }
    // SAFETY: `raw` is a fresh owned fd.
    let fd = unsafe { OwnedFd::from_raw_fd(raw) };
    // SAFETY: sizing the just-created object (before any mmap), per the once-only ftruncate rule.
    if unsafe { libc::ftruncate(raw, cap as libc::off_t) } < 0 {
        return Err(std::io::Error::last_os_error());
    }
    Ok(fd)
}

/// #2127 — [`SharedBacking::atomic`] over a host mapping of `[0, len)` at `ptr`: a real hardware
/// atomic on the same memory the JIT's guests alias, so the interpreter's atomics on the region are
/// atomic and SC against theirs as well as against each other. An access out of range, misaligned,
/// or of another width than 1, 2, 4 or 8 returns 0 and stores nothing.
///
/// # Safety
///
/// `ptr` must map `[0, len)` readable and writable for the call, and be aligned to 8 (a page).
unsafe fn mapped_atomic(
    ptr: *mut u8,
    len: usize,
    off: u64,
    width: u32,
    f: &mut dyn FnMut(u64) -> Option<u64>,
) -> u64 {
    use std::sync::atomic::{AtomicU16, AtomicU32, AtomicU64, AtomicU8, Ordering::SeqCst};
    let (off, w) = (off as usize, width as usize);
    if !matches!(w, 1 | 2 | 4 | 8) || off % w != 0 || off.checked_add(w).is_none_or(|e| e > len) {
        return 0;
    }
    // SAFETY: `off + w ≤ len`, inside the mapping (the caller's contract).
    let p = unsafe { ptr.add(off) };
    macro_rules! rmw {
        ($a:ty, $t:ty) => {{
            // SAFETY: `p` is in the mapping and aligned to `w` (an aligned `off` from an aligned
            // `ptr`); an atomic view of shared memory is how every engine accesses it.
            let a = unsafe { <$a>::from_ptr(p.cast::<$t>()) };
            // A compare-exchange loop: `f` may run more than once, as its contract allows.
            let mut v = a.load(SeqCst);
            loop {
                let Some(n) = f(u64::from(v)) else {
                    break u64::from(v);
                };
                match a.compare_exchange_weak(v, n as $t, SeqCst, SeqCst) {
                    Ok(old) => break u64::from(old),
                    Err(now) => v = now,
                }
            }
        }};
    }
    match w {
        1 => rmw!(AtomicU8, u8),
        2 => rmw!(AtomicU16, u16),
        4 => rmw!(AtomicU32, u32),
        _ => rmw!(AtomicU64, u64),
    }
}

/// A §13 `SharedRegion` backing over a real OS shared-memory object (`memfd`/`shm`), whose `os_fd` a
/// window `mmap`s `MAP_SHARED` for true hardware aliasing. The fd is also mapped once into the host
/// process so `read_byte`/`write_byte` work (e.g. if an interpreter `Mem` uses this backing); in the
/// JIT differential the guest's loads/stores go straight through the window's shared mapping. Unix
/// only; windows (`CreateFileMapping` + placeholder reservations) is a follow-up.
#[cfg(unix)]
struct ShmBacking {
    fd: std::os::fd::OwnedFd,
    ptr: *mut u8,
    cap: usize,        // page-rounded mapping length (the fd size)
    len: usize,        // logical region size the guest sees
    _held: Descriptor, // #2306 — `fd`'s share of the process's descriptors
}

// SAFETY: `ptr` is a `MAP_SHARED` mapping of `fd` — a process-wide shared object, not thread-local.
// A §13 region is shared across vCPU threads (§12); `read_byte`/`write_byte` go through that shared
// mapping, and concurrent access is the guest's own race, confined to the region (never an escape).
#[cfg(unix)]
unsafe impl Send for ShmBacking {}
#[cfg(unix)]
unsafe impl Sync for ShmBacking {}

#[cfg(unix)]
impl ShmBacking {
    fn new(len: usize, held: Descriptor) -> std::io::Result<ShmBacking> {
        use std::os::fd::AsRawFd;
        let page = host_page_size() as usize;
        let cap = len.max(1).div_ceil(page) * page;
        let fd = create_region_fd(cap)?;
        // SAFETY: map the whole object shared into the host (for `read_byte`/`write_byte`).
        let p = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                cap,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_SHARED,
                fd.as_raw_fd(),
                0,
            )
        };
        if p == libc::MAP_FAILED {
            return Err(std::io::Error::last_os_error());
        }
        Ok(ShmBacking {
            fd,
            ptr: p as *mut u8,
            cap,
            len,
            _held: held,
        })
    }
}

#[cfg(unix)]
impl SharedBacking for ShmBacking {
    fn size(&self) -> u64 {
        self.len as u64
    }
    fn read_byte(&self, off: u64) -> u8 {
        if (off as usize) < self.len {
            // SAFETY: off < len ≤ cap; `ptr` maps `[0, cap)` RW for `self`'s lifetime.
            unsafe { *self.ptr.add(off as usize) }
        } else {
            0
        }
    }
    fn write_byte(&self, off: u64, b: u8) {
        if (off as usize) < self.len {
            // SAFETY: off < len ≤ cap; `ptr` maps `[0, cap)` RW for `self`'s lifetime.
            unsafe { *self.ptr.add(off as usize) = b }
        }
    }
    fn atomic(&self, off: u64, width: u32, f: &mut dyn FnMut(u64) -> Option<u64>) -> u64 {
        // SAFETY: `ptr` maps `[0, cap)` RW for `self`'s lifetime, page-aligned, and `len ≤ cap`.
        unsafe { mapped_atomic(self.ptr, self.len, off, width, f) }
    }
    fn os_fd(&self) -> Option<i32> {
        use std::os::fd::AsRawFd;
        Some(self.fd.as_raw_fd())
    }
}

#[cfg(unix)]
impl Drop for ShmBacking {
    fn drop(&mut self) {
        // SAFETY: `ptr`/`cap` are the host mapping from `new`; the fd is closed by `OwnedFd`.
        unsafe { libc::munmap(self.ptr as *mut c_void, self.cap) };
    }
}

/// Create a §13 `SharedRegion` backing over a fresh `len`-byte OS shared-memory object — install it
/// with [`temen_interp::Host::grant_shared_region_backed`] so the JIT can `mmap` it for real aliasing.
/// #2306 — the guest-minted region's factory too ([`temen_interp::Host::set_region_factory`]), so
/// it never panics: `Err` is the errno, `-EMFILE` past the process's descriptors ([`Descriptor`]),
/// or what the OS refused.
#[cfg(unix)]
pub fn new_shared_region(len: usize) -> Result<RegionBacking, i64> {
    let backing = ShmBacking::new(len, Descriptor::take()?).map_err(|e| fs::io_errno(&e))?;
    Ok(std::sync::Arc::new(backing))
}

/// A §13 `SharedRegion` backing over a **real host file** (not a fresh memfd) — the bridge that makes
/// a granted file zero-copy-aliasable into a guest window (MMAP_CAPABILITY.md §4b). Its
/// [`os_fd`](SharedBacking::os_fd) is the *file's* fd, so a flat-window backend `mmap`s
/// `MAP_SHARED | MAP_FIXED` of the file over the window — guest loads/stores hit the file's page-cache
/// pages directly, `msync`/`fsync` persist them, and it stays coherent with the *same* file's
/// `pread`/`pwrite` through the fs capability (one OS file, one page cache). Like [`ShmBacking`], the
/// file is also mapped once into the host process so `read_byte`/`write_byte` serve the interpreter's
/// software-aliased path. Unix only for now (macOS/Windows follow `SharedRegion`'s per-OS story).
#[cfg(unix)]
struct FileBacking {
    file: std::fs::File,
    ptr: *mut u8,
    cap: usize, // page-rounded mapping length (≤ the file size, so no access faults past EOF)
    len: usize, // logical region size the guest sees
    _held: Descriptor, // #2306 — `file`'s share of the process's descriptors
}

// SAFETY: identical rationale to `ShmBacking` — `ptr` is a `MAP_SHARED` mapping of a process-wide
// file, not thread-local; a §13 region is shared across vCPU threads and access goes through that
// shared mapping (a concurrent race is the guest's own, confined to the region — never an escape).
#[cfg(unix)]
unsafe impl Send for FileBacking {}
#[cfg(unix)]
unsafe impl Sync for FileBacking {}

#[cfg(unix)]
impl FileBacking {
    fn new(file: std::fs::File, len: usize, held: Descriptor) -> std::io::Result<FileBacking> {
        use std::os::fd::AsRawFd;
        let page = host_page_size() as usize;
        let cap = len.max(1).div_ceil(page) * page;
        // A whole-page `MAP_SHARED` of the file must not fault past EOF: grow the file to `cap` first
        // (LMDB already sizes its file to the map size, so this is usually a no-op).
        if (file.metadata()?.len() as usize) < cap {
            file.set_len(cap as u64)?;
        }
        // SAFETY: map the whole (page-rounded) file region shared into the host, for the interpreter's
        // `read_byte`/`write_byte` path; the JIT instead aliases `os_fd()` straight into the window.
        let p = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                cap,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_SHARED,
                file.as_raw_fd(),
                0,
            )
        };
        if p == libc::MAP_FAILED {
            return Err(std::io::Error::last_os_error());
        }
        Ok(FileBacking {
            file,
            ptr: p as *mut u8,
            cap,
            len,
            _held: held,
        })
    }

    /// Persist the mapping to disk: `msync` the shared mapping, then `fsync` the fd — the durability
    /// barrier the §4c contract names, now backed by the real OS rather than an emulated flush.
    #[allow(dead_code)] // consumed once the bridge's guest-facing sync op is wired (slice 2 tail)
    fn sync(&self) -> std::io::Result<()> {
        // SAFETY: `ptr`/`cap` are this backing's own host mapping from `new`.
        let r = unsafe { libc::msync(self.ptr as *mut c_void, self.cap, libc::MS_SYNC) };
        if r != 0 {
            return Err(std::io::Error::last_os_error());
        }
        self.file.sync_all()
    }
}

#[cfg(unix)]
impl SharedBacking for FileBacking {
    fn size(&self) -> u64 {
        self.len as u64
    }
    fn read_byte(&self, off: u64) -> u8 {
        if (off as usize) < self.len {
            // SAFETY: off < len ≤ cap; `ptr` maps `[0, cap)` RW for `self`'s lifetime.
            unsafe { *self.ptr.add(off as usize) }
        } else {
            0
        }
    }
    fn write_byte(&self, off: u64, b: u8) {
        if (off as usize) < self.len {
            // SAFETY: off < len ≤ cap; `ptr` maps `[0, cap)` RW for `self`'s lifetime.
            unsafe { *self.ptr.add(off as usize) = b }
        }
    }
    fn atomic(&self, off: u64, width: u32, f: &mut dyn FnMut(u64) -> Option<u64>) -> u64 {
        // SAFETY: `ptr` maps `[0, cap)` RW for `self`'s lifetime, page-aligned, and `len ≤ cap`.
        unsafe { mapped_atomic(self.ptr, self.len, off, width, f) }
    }
    fn os_fd(&self) -> Option<i32> {
        use std::os::fd::AsRawFd;
        Some(self.file.as_raw_fd())
    }
    /// The file is the host's: another process can write it, so its bytes are no part of a
    /// freeze (D-region, #2025).
    fn outside_writers(&self) -> bool {
        true
    }
}

#[cfg(unix)]
impl Drop for FileBacking {
    fn drop(&mut self) {
        // SAFETY: `ptr`/`cap` are the host mapping from `new`; the file is closed by `File`.
        unsafe { libc::munmap(self.ptr as *mut c_void, self.cap) };
    }
}

/// Create a §13 `SharedRegion` backing over an already-open host `file` of logical size `len` — the
/// zero-copy file-mmap bridge (MMAP_CAPABILITY.md §4b). Install it with
/// [`temen_interp::Host::grant_shared_region_backed`] and the guest maps it with the built-in
/// `SharedRegion.map`, aliasing the real file into its window. Unix only for now.
///
/// The backing holds its **own** descriptor, a dup of `file`'s, so it outlives the caller's and
/// both share one page cache. #2306 — that descriptor is one of the process's ([`Descriptor`]):
/// `Err` is the errno, `-EMFILE` past them, or what the OS refused.
#[cfg(unix)]
pub fn new_file_region(file: &std::fs::File, len: usize) -> Result<RegionBacking, i64> {
    let held = Descriptor::take()?;
    let dup = file.try_clone().map_err(|e| fs::io_errno(&e))?;
    let backing = FileBacking::new(dup, len, held).map_err(|e| fs::io_errno(&e))?;
    Ok(std::sync::Arc::new(backing))
}

/// A §13 `SharedRegion` backing over a Windows **pagefile-backed section** (`CreateFileMappingW` with
/// `INVALID_HANDLE_VALUE`), whose section handle a window aliases via `MapViewOfFile3` for true
/// hardware aliasing. Like the unix `ShmBacking`, the section is also mapped once into the host
/// process so `read_byte`/`write_byte` work; in the JIT differential the guest's loads/stores go
/// straight through the window's mapped views. The section is sized to whole allocation granules so a
/// window view of whole granules never maps past its end.
#[cfg(windows)]
struct WinShmBacking {
    section: windows_sys::Win32::Foundation::HANDLE,
    ptr: *mut u8,
    len: usize,        // logical region size the guest sees
    _held: Descriptor, // #2306 — `section`'s share of the process's descriptors (unbounded here)
}

// SAFETY: `ptr`/`section` name a process-wide file mapping, not thread-local state. A §13 region is
// shared across vCPU threads (§12); access goes through the shared mapping and a concurrent race is
// the guest's own, confined to the region (never an escape).
#[cfg(windows)]
unsafe impl Send for WinShmBacking {}
#[cfg(windows)]
unsafe impl Sync for WinShmBacking {}

#[cfg(windows)]
impl WinShmBacking {
    fn new(len: usize, held: Descriptor) -> std::io::Result<WinShmBacking> {
        use windows_sys::Win32::Foundation::INVALID_HANDLE_VALUE;
        use windows_sys::Win32::System::Memory::{
            CreateFileMappingW, MapViewOfFile, FILE_MAP_ALL_ACCESS, PAGE_READWRITE,
        };
        let gran = temen_interp::host_region_granularity() as usize;
        let cap = len.max(1).div_ceil(gran) * gran;
        // SAFETY: `INVALID_HANDLE_VALUE` + `PAGE_READWRITE` makes an anonymous pagefile-backed section
        // of `cap` bytes; NULL attrs/name → an unnamed section owned by the returned handle.
        let section = unsafe {
            CreateFileMappingW(
                INVALID_HANDLE_VALUE,
                core::ptr::null(),
                PAGE_READWRITE,
                (cap >> 32) as u32,
                (cap & 0xffff_ffff) as u32,
                core::ptr::null(),
            )
        };
        if section.is_null() {
            return Err(std::io::Error::last_os_error());
        }
        // SAFETY: map the whole section RW into the host for `read_byte`/`write_byte`.
        let view = unsafe { MapViewOfFile(section, FILE_MAP_ALL_ACCESS, 0, 0, cap) };
        if view.Value.is_null() {
            let e = std::io::Error::last_os_error();
            // SAFETY: `section` is the just-created handle; close it on the error path.
            unsafe { windows_sys::Win32::Foundation::CloseHandle(section) };
            return Err(e);
        }
        Ok(WinShmBacking {
            section,
            ptr: view.Value as *mut u8,
            len,
            _held: held,
        })
    }
}

#[cfg(windows)]
impl SharedBacking for WinShmBacking {
    fn size(&self) -> u64 {
        self.len as u64
    }
    fn read_byte(&self, off: u64) -> u8 {
        if (off as usize) < self.len {
            // SAFETY: off < len ≤ cap; `ptr` maps `[0, cap)` RW for `self`'s lifetime.
            unsafe { *self.ptr.add(off as usize) }
        } else {
            0
        }
    }
    fn write_byte(&self, off: u64, b: u8) {
        if (off as usize) < self.len {
            // SAFETY: off < len ≤ cap; `ptr` maps `[0, cap)` RW for `self`'s lifetime.
            unsafe { *self.ptr.add(off as usize) = b }
        }
    }
    fn atomic(&self, off: u64, width: u32, f: &mut dyn FnMut(u64) -> Option<u64>) -> u64 {
        // SAFETY: `ptr` maps `[0, cap)` RW for `self`'s lifetime, page-aligned, and `len ≤ cap`.
        unsafe { mapped_atomic(self.ptr, self.len, off, width, f) }
    }
    fn os_section(&self) -> Option<isize> {
        Some(self.section as isize)
    }
}

#[cfg(windows)]
impl Drop for WinShmBacking {
    fn drop(&mut self) {
        use windows_sys::Win32::System::Memory::{UnmapViewOfFile, MEMORY_MAPPED_VIEW_ADDRESS};
        // SAFETY: `ptr` is the host mapping from `new`; the section handle is closed after.
        unsafe {
            UnmapViewOfFile(MEMORY_MAPPED_VIEW_ADDRESS {
                Value: self.ptr as *mut c_void,
            });
            windows_sys::Win32::Foundation::CloseHandle(self.section);
        }
    }
}

/// Create a §13 `SharedRegion` backing over a fresh `len`-byte Windows section — install it with
/// [`temen_interp::Host::grant_shared_region_backed`] so the JIT can alias it via `MapViewOfFile3`.
/// #2306 — `Err` is the errno, as on unix.
#[cfg(windows)]
pub fn new_shared_region(len: usize) -> Result<RegionBacking, i64> {
    let backing = WinShmBacking::new(len, Descriptor::take()?).map_err(|e| fs::io_errno(&e))?;
    Ok(std::sync::Arc::new(backing))
}

/// How a guest program ended: its entry returned values, or it invoked `Exit(code)` (§3e).
#[derive(Debug, Clone, PartialEq)]
pub enum Outcome {
    Returned(Vec<Value>),
    Exited(i32),
}

/// The result of running a program through the powerbox: how it ended, plus the bytes it wrote
/// to stdout/stderr via the `Stream` capabilities.
/// #1122 route (a) — one pump step of a [`CoopSession`].
#[derive(Debug)]
pub enum SessionStep {
    /// Nothing can run until the embedder acts or the run's next timer is due (#1414 D4, #2439):
    /// every task is parked on input only the embedder can supply (a terminal read: feed the
    /// terminal), on the answer to a call it was told of ([`SessionStep::CapPark`]: answer it), or
    /// on a timed wait. The run is live and its whole state retained in the session. `timer` is how
    /// long, in ns, until that timer, which fires once the embedder has let its time pass
    /// ([`CoopSession::pass_time`]), and `None` when no wait has a deadline
    /// ([`temen_interp::bytecode::CoopEvent::Idle`]).
    Idle { timer: Option<u64> },
    /// #2528 — the guest has just made host-answered call `id`: a call to a capability whose proc
    /// answers with [`temen_interp::OffloadOutcome::Host`]. Answer it with the
    /// [`temen_interp::Completer`] the proc's submit hook was handed, now or later. Each call is
    /// told once, as it is made; a pump runs the run's other tasks meanwhile, and returns
    /// [`SessionStep::Idle`] once nothing can run until the answer.
    CapPark { id: u64 },
    /// The run finished — the guest's exit code or returned values.
    Done(Outcome),
}

/// #1122 route (a) — a resumable bytecode run ([`Instance::open_coop_session`]): the embedder owns
/// it and drives it with [`pump`](Self::pump) between input feeds and answers.
pub struct CoopSession {
    run: temen_interp::bytecode::CoopRun,
}

impl CoopSession {
    /// Run until the session idles on external input ([`SessionStep::Idle`]), waits on a
    /// host-answered call ([`SessionStep::CapPark`]) or finishes ([`SessionStep::Done`]); a fatal
    /// trap is the `Err` (§5 detect-and-kill).
    pub fn pump(&mut self) -> Result<SessionStep, String> {
        match self.run.run() {
            temen_interp::bytecode::CoopEvent::Idle { timer } => Ok(SessionStep::Idle { timer }),
            temen_interp::bytecode::CoopEvent::CapPark { id } => Ok(SessionStep::CapPark { id }),
            temen_interp::bytecode::CoopEvent::Done(v) => {
                outcome_from_interp(Ok(v)).map(SessionStep::Done)
            }
            temen_interp::bytecode::CoopEvent::Trapped(t) => {
                outcome_from_interp(Err(t)).map(SessionStep::Done)
            }
            // Tier-up / `Jit.invoke` surfacing is never enabled on a session (no eligibility set).
            _ => Err("unexpected tier-up event on a cooperative session".to_string()),
        }
    }

    /// #2557 — `ns` of the embedder's time has passed since the session went
    /// [`SessionStep::Idle`]: the run's waits that time reaches time out at the next
    /// [`pump`](Self::pump) ([`temen_interp::bytecode::CoopRun::pass_time`]).
    pub fn pass_time(&mut self, ns: u64) {
        self.run.pass_time(ns);
    }
}

#[derive(Debug, Clone)]
pub struct Run {
    pub outcome: Outcome,
    pub stdout: Vec<u8>,
    pub stderr: Vec<u8>,
    /// #2219 — what the run's domains left to say about a refusal the guest only saw as `-EINVAL`
    /// ([`temen_interp::Host::take_notes`]): which import of a child no grant satisfied.
    pub notes: Vec<String>,
}

/// The powerbox entry shape (IMPORTS.md phase 3+): a paramless `_start` (function 0) the frontend
/// marks with `export "_start" 0`. `_start` takes no handle arguments — the module's import
/// manifest binds each capability slot at instantiation (the positional 3–8 `i32`-handle entry
/// died in phase 4, IMPORTS.md §2.5). The named export is the marker, so the runtime knows to
/// grant the powerbox rather than treat func 0 as a bare kernel.
///
/// Defined once in `temen-ir` ([`temen_ir::is_named_powerbox_entry`]) so every host keys off the same
/// predicate (#912); re-exported here for the reference host's callers.
pub use temen_ir::is_named_powerbox_entry;

/// The `temen-strip` packaging step (#907, #2790), defined once in `temen-ir` so the translator's
/// `--keep` and `temen-strip` share it: demote the exports no host resolves
/// ([`temen_ir::demote_exports`]), then empty the code nothing kept reaches
/// ([`temen_ir::keep_entries`]).
pub use temen_ir::{demote_exports, keep_entries, KeptEntries};

/// The reference host's capability-import name policy (§7 "Host-defined capabilities &
/// discoverability") — **re-exported** from `temen_ir`, where the table lives so the native runner,
/// the browser cdylib and the debugger cannot drift (#912). This is
/// the standard `name → (type_id, op)` binding a manifest module's import names resolve to when the
/// powerbox binds its slots ([`Instance::grant_caps`], [`run_powerbox`]); a *different* host binds
/// these (or entirely new) names to its own capabilities via [`instantiate_with_imports`] — the §7
/// late binding.
pub use temen_ir::default_cap_resolver;

fn typed(t: ValType, v: i64) -> Value {
    match t {
        ValType::I32 => Value::I32(v as i32),
        ValType::I64 => Value::I64(v),
        ValType::F32 => Value::F32(f32::from_bits(v as u32)),
        ValType::F64 => Value::F64(f64::from_bits(v as u64)),
        ValType::Ref => Value::Ref(v as u64), // opaque i64-width reference
        ValType::Cap => Value::I32(v as i32), // §3.5 i32-width handle marker
        // CLI entry args are scalar `i64` slots; a `v128` entry param is out of scope. Total arm:
        // zero-extend the slot into the low lanes.
        ValType::V128 => {
            let mut bytes = [0u8; 16];
            bytes[..8].copy_from_slice(&v.to_le_bytes());
            Value::V128(bytes)
        }
    }
}

/// The raw result of a JIT compile→run: the outcome plus the §5 W3 trap diagnostics (source
/// backtrace + trapping fiber, both empty/`None` unless the guest trapped under a `-g` module) and the
/// captured low-window snapshot (`snapshot_cap` bytes; empty when no snapshot was requested).
struct JitRun {
    outcome: JitOutcome,
    backtrace: Vec<JitFrameLoc>,
    trap_fiber: Option<i64>,
    snapshot: Vec<u8>,
}

/// Run `module`'s entry (function 0) on the JIT under the MVP powerbox (§3e): a writable
/// `stdout`, a readable `stdin` seeded from `stdin`, and `Exit` — the three handles the
/// frontend's `_start` expects, granted in declared order. Returns the outcome and captured
/// output. `Err` if the (already-verified) module fails to JIT-compile, or if the guest
/// **traps** (detect-and-kill, §5) — the guest can never corrupt the host. The run holds the
/// default grant ([`Limits::default`]); use [`run_powerbox_cfg`] to set its grant or a deadline, or
/// to hand it an argv/env.
pub fn run_powerbox(module: &Module, stdin: &[u8]) -> Result<Run, String> {
    run_powerbox_cfg(module, stdin, &[], &[], Limits::default())
}

/// Build the §3e powerbox **args buffer** from `args` (the `argv` vector — `args[0]` is the program
/// name) and `env` (the `envp` vector, each `KEY=VALUE`), at the layout
/// `temen_ir::POWERBOX_ARGS_BASE` documents: `{ argc:u32-LE, envc:u32-LE }` then the packed
/// NUL-terminated strings. An argument containing an embedded NUL, or a blob that would reach
/// `POWERBOX_ARGS_END`, is rejected (the C `argv[]` model can't represent the former, and the latter
/// would collide with the program's data segments).
fn build_args_blob(args: &[&[u8]], env: &[&[u8]]) -> Result<Vec<u8>, String> {
    // A NUL-terminated blob can't carry an embedded NUL in any string (§3e / D44).
    if args.iter().chain(env.iter()).any(|s| s.contains(&0)) {
        return Err("powerbox arg/env contains an embedded NUL".into());
    }
    // The wire layout is shared (`temen_ir::write_args_blob`); this host owns the region-bound policy.
    let blob = temen_ir::write_args_blob(args, env);
    if temen_ir::POWERBOX_ARGS_BASE + blob.len() as u64 > temen_ir::POWERBOX_ARGS_END {
        return Err(format!(
            "powerbox args buffer ({} bytes) does not fit in the args region [{}, {})",
            blob.len(),
            temen_ir::POWERBOX_ARGS_BASE,
            temen_ir::POWERBOX_ARGS_END
        ));
    }
    Ok(blob)
}

/// The full powerbox entry — everything [`run_powerbox`]'s simple form fixes to a default, made
/// explicit: a program-arguments vector `args` + environment `env` (the §3e args buffer — the
/// frontend's `_start` for `main(int, char**)` parses these into `argc`/`argv`, D44; a `main(void)`
/// program leaves the buffer unread; `args[0]` is conventionally the program name, `env` entries are
/// `KEY=VALUE`, see [`build_args_blob`] for the bounded layout), the §5 kill-path `deadline` (a
/// watchdog thread stops a runaway guest that long after it starts — surfacing as an `Err`, not a
/// hang — waking early the moment the run finishes; `None` ⇒ unbounded) and the root's grant (#2113),
/// both in `limits`. The `temen-run` CLI reads them from `TEMEN_DEADLINE_MS`, `TEMEN_FUEL`,
/// `TEMEN_MEM`, `TEMEN_CHANNEL` and `TEMEN_SPAWN`, and forwards its post-`--` arguments through here;
/// an embedder supplies its own policy (reading process env is the CLI's job, not the library's).
/// `run_powerbox(m, stdin)` is exactly `run_powerbox_cfg(m, stdin, &[], &[], Limits::default())`.
pub fn run_powerbox_cfg(
    module: &Module,
    stdin: &[u8],
    args: &[&[u8]],
    env: &[&[u8]],
    limits: Limits,
) -> Result<Run, String> {
    run_powerbox_with_host(module, stdin, args, env, limits, None)
}

/// [`run_powerbox_cfg`] plus a **host setup hook** ([`Instance::run_with_caps_and_host`]): the CLI's
/// interactive mode (`temen-run --interactive`) wires the real stdin/stdout to the guest's streams
/// through it. `None` is exactly `run_powerbox_cfg`.
pub fn run_powerbox_with_host(
    module: &Module,
    stdin: &[u8],
    args: &[&[u8]],
    env: &[&[u8]],
    limits: Limits,
    host_setup: Option<&mut dyn FnMut(&mut Host)>,
) -> Result<Run, String> {
    // Escape gate (fail-closed, §2a): the single chokepoint both public powerbox entry points funnel
    // through (`run_powerbox`, `run_powerbox_cfg`). Verify here so a library embedder
    // calling any of them directly cannot bypass the verifier the CLI (`main.rs`) and guest-driven JIT
    // (`jit_blob_validator`) paths enforce — a verified module is the precondition for escape-freedom.
    // Verification is a single linear pass, negligible beside the JIT compile, so re-checking
    // already-validated frontend output (chibicc / temen-llvm) is free insurance, not a hot-path cost.
    temen_verify::verify_module(module)
        .map_err(|e| format!("verification failed (fail-closed): {e:?}"))?;
    // §2.1 fail-closed: a manifest module's required imports must all be bindable (same gate as
    // `instantiate` — an unknown name refuses to start, not CapFaults mid-run).
    validate_powerbox_manifest(module)?;
    // The fixed §3e powerbox preset, expressed over the converged [`Instance`] core (F1): the
    // arity-based grant ([`grant_powerbox_prefix`]) and the JIT compile→run + §5 watchdog
    // ([`run_jit`]) now live in exactly one place, shared with the frontend-independent embedding
    // API. The `Instance` is built directly (not via [`instantiate`]) so this path does **not**
    // re-resolve named imports — preserving its behaviour for already-validated frontend output
    // (chibicc / temen-llvm), which emits inline `call.cap`s and a func-0 `_start` and runs JIT-only.
    let inst = Instance {
        module: Arc::new(module.clone()),
        binding: None,
        hooks: None,
    };
    let config = RunConfig {
        limits,
        stdin: stdin.to_vec(),
        memory_size_log2: None,
        args: args.iter().map(|s| s.to_vec()).collect(),
        env: env.iter().map(|s| s.to_vec()).collect(),
        ..RunConfig::default()
    };
    inst.run_with_caps_and_host(Backend::Jit, &config, &[], host_setup)
}

/// Interactive variant of [`run_powerbox_cfg`] for `temen-run --interactive`: wires host stdin
/// (one line at a time) and a flushing stdout tee directly onto `temen-runtime`'s [`StdPowerbox`],
/// falling back to [`run_powerbox_with_host`] only if the module requires an unmigrated legacy
/// feature (e.g. `limits.maps`).
pub fn run_powerbox_interactive(
    module: &Module,
    args: &[&[u8]],
    env: &[&[u8]],
    limits: Limits,
) -> Result<Run, String> {
    temen_verify::verify_module(module)
        .map_err(|e| format!("verification failed (fail-closed): {e:?}"))?;
    validate_powerbox_manifest(module)?;
    let inst = Instance {
        module: Arc::new(module.clone()),
        binding: None,
        hooks: None,
    };
    let config = RunConfig {
        limits: limits.clone(),
        stdin: Vec::new(),
        memory_size_log2: None,
        args: args.iter().map(|s| s.to_vec()).collect(),
        env: env.iter().map(|s| s.to_vec()).collect(),
        ..RunConfig::default()
    };
    let args_blob = config.args_blob()?;
    if let Some(res) = runtime_bridge::try_run_instance_native_with_stdio(
        Backend::Jit,
        &inst,
        module,
        &config,
        args_blob,
        &[],
        false,
        true,
    ) {
        return res;
    }
    use std::io::{BufRead, Write};
    let mut live_stdio = |host: &mut Host| {
        host.set_stdin_source(Box::new(|| {
            let mut line = Vec::new();
            let _ = std::io::stdin().lock().read_until(b'\n', &mut line);
            Some(line)
        }));
        host.set_stream_tee(Box::new(|role, bytes: &[u8]| {
            if role == temen_interp::StreamRole::Out {
                let mut out = std::io::stdout().lock();
                out.write_all(bytes).ok();
                out.flush().ok();
            }
        }));
    };
    run_powerbox_with_host(module, &[], args, env, limits, Some(&mut live_stdio))
}

/// **A powerbox program compiled once, run many times** — the build-once/run-many split for the §3e
/// powerbox path. [`run_powerbox`] JIT-compiles the whole module on *every* call (~ms of Cranelift
/// codegen, dominating small programs); a caller that runs the same module against many inputs — the
/// natural shape for a **partial-evaluation residual**, whose whole value is that its module was
/// already built — pays that compile once here and reuses the native code per input via
/// [`PowerboxProgram::run`].
///
/// Each [`run`](PowerboxProgram::run) is as independent as a fresh [`run_powerbox`]: `run_raw`
/// allocates a new guest window and re-applies the module's data segments every call, and the
/// per-run [`Host`] is reset to a fresh powerbox (fresh `stdin`/`stdout`, caps re-granted in the
/// same deterministic order) — so no guest state leaks between runs. Output is byte-identical to
/// calling [`run_powerbox`] with the same `stdin` (the `powerbox_program_matches_run_powerbox`
/// differential test pins this).
///
/// **Scope.** Only the single-threaded compute powerbox is cached — the `cap_thunk` + raw-`*mut
/// Host` + [`fast_cap_resolver`] path (fiber hosting for submitted units is stood up exactly as the
/// one-shot non-locked branch does). A module that uses §12 concurrency (the locked-thunk arm), or
/// that folds to the tree-walker (spawns demand children / serves without a native serve arm), is
/// refused by [`compile`](PowerboxProgram::compile) with an explanatory error; use [`run_powerbox`]
/// for those (they compile per call anyway). This keeps the reused-native-code TCB surface small and
/// its soundness argument the same one the one-shot non-locked path already makes.
pub struct PowerboxProgram {
    inner: runtime_bridge::RuntimePowerboxProgram,
}

impl PowerboxProgram {
    /// Compile `module`'s `_start` (function 0) once under the §3e powerbox, ready to [`run`] against
    /// many inputs. Verifies first (the same fail-closed escape gate as [`run_powerbox`]) and refuses
    /// module shapes outside the cached single-threaded compute path (see the type doc) so the caller
    /// falls back to [`run_powerbox`] rather than silently getting a different execution path.
    ///
    /// [`run`]: PowerboxProgram::run
    pub fn compile(module: Module) -> Result<PowerboxProgram, String> {
        // Escape gate (fail-closed, §2a), paid once for all runs — the precondition for the reused
        // native code to be confinement-sound is that the module verified.
        temen_verify::verify_module(&module)
            .map_err(|e| format!("verification failed (fail-closed): {e:?}"))?;
        validate_powerbox_manifest(&module)?;
        // Refuse the shapes the cached single-threaded compute path explicitly declines.
        if jit_proc::locked(&module) || module.funcs.iter().any(|f| f.uses_concurrency()) {
            return Err(
                "PowerboxProgram: module uses §12 concurrency (cont.*/thread.*/futex), serves \
                        (svc.poll/svc.wait), or can grant a detached child a live offer back into \
                        itself, which run over the locked powerbox; use run_powerbox (per-call \
                        compile)"
                    .into(),
            );
        }
        if folds_to_oracle(&module) {
            return Err(
                "PowerboxProgram: module folds off the JIT (the JIT declines it, or it \
                        serves); use run_powerbox"
                    .into(),
            );
        }
        let inst = Instance {
            module: Arc::new(module),
            binding: None,
            hooks: None,
        };
        let rt = runtime_bridge::RuntimePowerboxProgram::compile(inst)?;
        Ok(PowerboxProgram { inner: rt })
    }

    /// Run the compiled program against `stdin`, reusing the native code. Returns the same [`Run`]
    /// (`outcome` + captured `stdout`/`stderr`) that `run_powerbox(module, stdin)` would, but without
    /// recompiling. Each call gets a fresh window and powerbox.
    pub fn run(&mut self, stdin: &[u8]) -> Result<Run, String> {
        self.inner.run(stdin)
    }
}

/// **A content-keyed cache of [`PowerboxProgram`]s** — the build-once/run-many split applied across
/// a *stream* of `(module, stdin)` invocations, so the same module compiled by several calls pays
/// Cranelift codegen exactly once (`WASM_AOT.md` slice 1; the gap named in `ISSUES.md`: "the payoff
/// shape requires build-once/run-many with a compiled-module cache").
///
/// [`PowerboxProgram`] already amortizes compile when the caller *holds* one program; this adds the
/// missing piece — **identity by content**, not by object — so a driver that sees modules by value
/// (a playground re-Run of the same source, a residual re-run against many inputs) reuses the
/// compiled native code without threading a program handle through. The key is the module's encoded
/// image ([`temen_encode::digest256`] over [`temen_encode::encode_module`]): two modules that encode
/// identically compile identically under the fixed powerbox config, so a digest hit is sound.
///
/// **Caches code, never window/guest state (INVARIANTS #6 / DESIGN §21 "one entry over a fresh
/// window per call").** Each [`run`](CompiledCache::run) delegates to [`PowerboxProgram::run`], which
/// allocates a fresh window, re-applies data segments, and resets the powerbox host every call — so a
/// cached-code run is byte-identical to a cold [`run_powerbox`], with no state leaking between runs
/// (pinned in `tests/compiled_cache.rs`).
///
/// **Scope mirrors [`PowerboxProgram`].** Only single-threaded compute modules are cacheable; a
/// module [`PowerboxProgram::compile`] refuses (§12 concurrency, or tree-walker folds) surfaces that
/// `Err` from [`run`](CompiledCache::run) — the caller falls back to [`run_powerbox`] for those, as
/// it would without the cache. Nothing is inserted for a module that fails to compile.
#[derive(Default)]
pub struct CompiledCache {
    programs: std::collections::HashMap<[u8; 32], PowerboxProgram>,
    /// Count of cold compiles performed (cache misses that compiled). Observable so a caller — and
    /// the tests — can prove reuse without timing.
    compiles: u64,
    /// Count of cache hits served from an already-compiled program.
    hits: u64,
}

impl CompiledCache {
    /// An empty cache.
    pub fn new() -> CompiledCache {
        CompiledCache::default()
    }

    /// The content key for `module`: a digest of its encoded image. Public so a caller can pre-check
    /// membership ([`contains`](CompiledCache::contains)) or key its own bookkeeping the same way.
    pub fn key(module: &Module) -> [u8; 32] {
        temen_encode::digest256(&temen_encode::encode_module(module))
    }

    /// Run `module` against `stdin`, compiling it on the first sighting and reusing the compiled
    /// native code on every later call with an identical module — byte-identical to
    /// `run_powerbox(module, stdin)` either way. Returns the compile error for a module
    /// [`PowerboxProgram`] refuses (the caller falls back to [`run_powerbox`]); such a module is not
    /// cached, so a later cacheable module is unaffected.
    pub fn run(&mut self, module: &Module, stdin: &[u8]) -> Result<Run, String> {
        let key = CompiledCache::key(module);
        match self.programs.entry(key) {
            std::collections::hash_map::Entry::Occupied(mut e) => {
                self.hits += 1;
                e.get_mut().run(stdin)
            }
            std::collections::hash_map::Entry::Vacant(slot) => {
                // Compile on miss. A refusal (concurrency / tree-walker fold) or a real error is
                // propagated and nothing is inserted — the next cacheable module still keys cleanly.
                let mut prog = PowerboxProgram::compile(module.clone())?;
                let run = prog.run(stdin);
                // Insert only once the program is built (compile succeeded); a failed *run* still
                // caches the code, exactly as holding a `PowerboxProgram` and re-running would.
                slot.insert(prog);
                self.compiles += 1;
                run
            }
        }
    }

    /// Whether `module` is already compiled in this cache (its digest is present).
    pub fn contains(&self, module: &Module) -> bool {
        self.programs.contains_key(&CompiledCache::key(module))
    }

    /// Number of distinct modules compiled (cold-compile count).
    pub fn compiles(&self) -> u64 {
        self.compiles
    }

    /// Number of runs served from an already-compiled program (cache hits).
    pub fn hits(&self) -> u64 {
        self.hits
    }

    /// Number of distinct compiled modules resident.
    pub fn len(&self) -> usize {
        self.programs.len()
    }

    /// Whether the cache holds no compiled modules.
    pub fn is_empty(&self) -> bool {
        self.programs.is_empty()
    }
}

/// Run a bare (non-powerbox) kernel — `module`'s entry on the JIT with `args` and no host
/// capabilities — under `limits`, returning its typed result values. For hand-written IR that is a
/// pure function rather than a program. A kernel is a run's root like any other (#2636): it runs
/// through `jit_run`, which charges it to the root's grant (the default grant where `limits`
/// names none) and arms the deadline. `Err` on compile failure, a guest trap (`OutOfFuel`
/// included), or an `Exit` (a kernel should not call one).
pub fn run_kernel(module: &Module, args: &[i64], limits: &Limits) -> Result<Vec<Value>, String> {
    // Escape gate (fail-closed, §2a): like the powerbox entry point, verify before running so a
    // direct library caller can't skip the verifier. Idempotent vs an already-verified module.
    temen_verify::verify_module(module)
        .map_err(|e| format!("verification failed (fail-closed): {e:?}"))?;
    runtime_bridge::run_kernel_native(module, args, limits)
}

/// Pack a typed [`Value`] into the raw `i64` register slot the JIT entry takes (the inverse of the
/// reference-host [`typed`]). A `v128` arg keeps its low 8 bytes (CLI/entry args are scalar slots).
fn value_slot(v: Value) -> i64 {
    match v {
        Value::I32(x) => x as i64,
        Value::I64(x) => x,
        Value::F32(x) => x.to_bits() as i64,
        Value::F64(x) => x.to_bits() as i64,
        Value::Ref(x) => x as i64,
        Value::V128(b) => i64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]),
    }
}

/// Grant the full §3e powerbox — the six fixed `VM_CAP_*` capabilities in canonical order
/// (stdout, stdin, exit, memory, addrspace, jit) — returning the handles in that
/// order for the manifest slot binding. Grants are deterministic, so two backends' hosts granted
/// identically see matching handle values (the differential paths rely on this). (The mock
/// `Blocking` cap left this set with CONSOLIDATION §5a — test harnesses that exercise the
/// offload pool grant it themselves and register the `"blocking"` name.)
/// The canonical §7 name for the capability an import of this name binds — the inverse of the
/// vocabulary in [`POWERBOX_CAP_NAMES`]. `None` for an import with no canonical counterpart.
fn canonical_cap_name(import: &str) -> Option<&'static str> {
    Some(match import {
        "write" => "stdout",
        "read" => "stdin",
        // Aliases of the two above — see `temen_ir::default_cap_resolver`.
        "stream_write" => "stdout",
        "stream_read" => "stdin",
        "stderr" => "stderr",
        "exit" => "exit",
        "vm_map" | "vm_unmap" | "vm_protect" | "vm_page_size" => "addrspace",
        "vm_jit_compile"
        | "vm_jit_compile_linked"
        | "vm_jit_invoke2"
        | "vm_jit_release"
        | "vm_jit_install"
        | "vm_jit_uninstall"
        | "vm_jit_unit_info" => "jit",
        _ => return None,
    })
}

fn grant_powerbox_prefix(h: &mut Host, win: u64) -> [i32; 7] {
    // Guest-minted §13/§14 regions need an OS-shared-memory backing so the JIT can `map` them; the
    // `Jit` cap needs the canonical blob validator. Both are inert if never used.
    h.set_region_factory(new_shared_region);
    h.set_jit_validator(jit_blob_validator);
    // The powerbox `Jit` grant hosts §12 **fibers** (`cont.*`) in submitted units (DESIGN.md §22
    // "Concurrency"): the maximal CLI grant admits a unit running its own cooperative scheduler —
    // e.g. `[interpret …]` of concurrent JACL source (spawn/await), whose in-guest entry runs the
    // program body on a scheduler root fiber. `jit_proc::compile_image` reads this to compile a top-level module
    // that drives `Jit` with `hosts_fibers` so a submitted unit's `cont.*` resolve even when the top-level program
    // uses no fibers of its own. Threads/futex in a submitted unit stay rejected (they would outlive
    // the synchronous `call.cap`). In-domain stack switches, not an escape vector.
    h.set_jit_hosts_fibers(true);
    let mem_log2 = (win != 0).then(|| win.trailing_zeros() as u8);
    // The §3e prefix + its canonical-name registration is the shared sequence every powerbox host
    // performs (#912); the CLI appends the two capabilities only it grants, keeping the prefix
    // indices — guest-visible through `self.count`/`self.get` — unchanged.
    let [stdout, stdin, exit, memory, addrspace] = h.grant_powerbox_prefix(win);
    let v = [
        stdout,
        stdin,
        exit,
        memory,
        addrspace,
        // Reserve the `call.dyn` install table at `CLI_JIT_TABLE_LOG2` — the **same** value the
        // JIT compile uses (see [`jit_proc::compile_image`]) — so a `Jit.install` guest has room.
        h.grant_jit_with_table(mem_log2, CLI_JIT_TABLE_LOG2),
        // stderr — a second write-only `Stream` (`StreamRole::Err` → `host.stderr`), appended last so
        // the earlier handle indices are unchanged. Reached by the `"stderr"` manifest import.
        h.grant_stream(StreamRole::Err),
    ];
    // §7 register the two appended grants under their canonical names (F7; the prefix registered its
    // own) so a powerbox guest can `cap.self`-resolve them by name too.
    for (name, handle) in POWERBOX_CAP_NAMES[5..].iter().zip(&v[5..]) {
        h.register_cap_name(name, *handle);
    }
    // #1234: a §14 `Instantiator`, resolvable by name only — it is *not* part of the fixed §3e
    // positional prefix (that arity is an ABI: `_start` reads its caps by index), so a translated
    // guest is unperturbed and only a guest that asks for `"instantiator"` by name finds one. Spawn
    // authority is a strict subset of the guest's own reach: a child runs in a window of its own
    // that the guest's `"budget"` pays for, with a powerbox attenuated to what the parent re-grants
    // by name. The browser on-ramp grants the same cap under the same
    // name (`grant_onramp_caps`) so both reference hosts present one frontier (INVARIANTS #14).
    let inst = h.grant_instantiator();
    h.register_cap_name("instantiator", inst);
    // The by-name spawn set (`"budget"`, and `"child"` for a program exporting `_child`), only for
    // a guest that spawns detached (`temen_ir::spawns_detached`): least authority.
    if h.self_module_spawns_detached() {
        h.grant_detached_spawn_caps(win);
    }
    v
}

/// The canonical names of the seven fixed §3e powerbox capabilities, in grant order — the vocabulary a
/// powerbox guest resolves against via `cap.self` (F7). A name-bound guest
/// ([`instantiate_with_imports`]) instead resolves its own import names. One list, shared with the
/// frontends: re-exported from `temen_ir` so the grant order and the emitters' vocabulary cannot drift.
const POWERBOX_CAP_NAMES: [&str; 7] = temen_ir::POWERBOX_CAP_NAMES;

/// Reconcile the interpreter's `Result<Vec<Value>, Trap>` with the JIT's [`JitOutcome`] for an entry
/// whose results are `results`: assert the two backends agree (the differential oracle of
/// `run_c_full`) and fold them into one [`Outcome`]. `Err` if they diverge or the guest trapped.
fn diff_outcome(
    results: &[ValType],
    interp: Result<Vec<Value>, Trap>,
    jit: JitOutcome,
) -> Result<Outcome, String> {
    match (interp, jit) {
        (Ok(want), JitOutcome::Returned(got)) => {
            let got_typed: Vec<Value> = results
                .iter()
                .zip(&got)
                .map(|(t, &v)| typed(*t, v))
                .collect();
            if want != got_typed {
                return Err(format!(
                    "interp/JIT results diverge: interp={want:?} jit={got_typed:?}"
                ));
            }
            Ok(Outcome::Returned(want))
        }
        (Err(Trap::Exit(wi)), JitOutcome::Exited(gj)) => {
            if wi != gj {
                return Err(format!(
                    "interp/JIT exit codes diverge: interp={wi} jit={gj}"
                ));
            }
            Ok(Outcome::Exited(wi))
        }
        (Err(t), j) if !matches!(t, Trap::Exit(_)) => Err(format!(
            "guest trapped under the interpreter ({t:?}); jit={j:?}"
        )),
        (i, j) => Err(format!(
            "interp/JIT outcomes diverge: interp={i:?} jit={j:?}"
        )),
    }
}

/// CALLS.md 5c.1c — does the module spawn §14 children (any `Instantiator` `call.cap`)? A
/// serving module that also **nests** is the child-serving shape the JIT now runs natively (the
/// 5c.1 parked transport: the serve points live in granted children, not the root), so the
/// serve fold below must not send it to the oracle. A top-level-serving non-nesting module still
/// folds — the root's own `svc.wait` remains eval-loop territory until 5c.2+.
fn module_nests(m: &temen_ir::Module) -> bool {
    m.funcs.iter().any(|f| {
        f.blocks.iter().any(|b| {
            b.insts
                .iter()
                .any(|i| matches!(i, temen_ir::Inst::CapCall(c) if c.type_id == 6))
        })
    })
}

/// Whether `m` builds a **detached** child's powerbox from a grant list, which may grant the child a
/// live offer back into `m`'s cell (#744, [`jit_proc::locked`]): it spawns one (`Instantiator` op
/// 17, the record), or asks `Module.unbound` (op 2, #2874), which builds the child a spawn with that
/// list would get and so admits the grants that spawn would.
fn builds_detached_children(m: &Module) -> bool {
    use temen_ir::cap_id::{INSTANTIATOR, MODULE};
    m.funcs.iter().any(|f| {
        f.blocks.iter().any(|b| {
            b.insts.iter().any(|i| {
                matches!(
                    i,
                    temen_ir::Inst::CapCall(c)
                        if (c.type_id, c.op) == (INSTANTIATOR, 17) || (c.type_id, c.op) == (MODULE, 2)
                )
            })
        })
    })
}

/// Whether `m` has a service point (`svc.poll` / `svc.wait`, the CAP_SELF ops 9/10): it serves its
/// own queue, which the JIT does over the locked powerbox ([`jit_proc::locked`], #2166).
fn has_service_point(m: &Module) -> bool {
    m.funcs.iter().any(|f| {
        f.blocks.iter().any(|b| {
            b.insts.iter().any(|i| {
                matches!(
                    i,
                    temen_ir::Inst::CapCall(c) if c.type_id == temen_ir::CAP_SELF_TYPE_ID && matches!(c.op, 9 | 10)
                )
            })
        })
    })
}

/// §3.6 — whether a module **statically serves**: it contains a service point (`svc.poll`/
/// `svc.wait`, the reserved self ops 9/10) or mints a live-callee offer
/// (`Instantiator.child_offer`, op 14). Since I36 slice 3 this is only half the routing: a
/// **serve-qualified** module ([`temen_interp::bytecode::serve_qualifies`] — service points, no
/// park-capable seams) runs its serve loop natively on both fast backends (the bytecode engine's
/// serve ops; the JIT cap thunk's one serve loop over compiled handler trampolines, #2166), so
/// only the remainder folds to the tree-walk oracle: op-14 offer mints (caller-side wiring is not
/// yet native on the JIT) and serving modules whose handlers could park (the oracle's serve arm
/// has the fiber-park machinery). Runtime-granted live caps on a JIT run (an embedder wiring
/// `wire_live_impl` into a compiled module) remain the embedder's choice and still answer
/// `-EINVAL` — the static scan covers everything a guest can express in its bytes.
fn module_serves(m: &Module) -> bool {
    has_service_point(m)
        || m.funcs.iter().any(|f| {
            f.blocks.iter().any(|b| {
                b.insts.iter().any(|i| {
                    matches!(
                        i,
                        temen_ir::Inst::CapCall(c) if c.type_id == 6 && c.op == 14
                    )
                })
            })
        })
}

/// The **one** definition of the JIT routing fold (INVARIANTS #9: a veto composition must not
/// have per-site copies — #897 found the reactor path had silently dropped a clause). True when a
/// `Backend::Jit` run must leave the Cranelift JIT:
/// - the JIT declines the module ([`temen_jit::admits`], the check its compile makes first): it
///   has an op the JIT can't run as the oracle does, such as fork's `clone_caller`/`reap` (#2553)
///   or `exec_module` (#2555), so the run takes the ladder rather than ending in the compile's
///   error;
/// - or the module statically serves without being serve-qualified or nesting (the oracle's serve
///   arm has the fiber-park machinery).
///
/// A module that could page a child no longer folds: the JIT pages a child itself (#2164).
///
/// Fold **down the ladder, not straight to the tree-walker** (owner decision 2026-08-13, #891):
/// callers fold to [`Backend::Bytecode`], whose own compile gate decides the final landing —
/// the bytecode engine runs what it admits (bit-exact to the oracle) and transparently falls
/// back to the tree-walker for the rest, so a legitimate short-circuit (a shape bytecode also
/// declines) collapses the ladder by construction rather than by caller assumption.
pub(crate) fn folds_to_oracle(m: &temen_ir::Module) -> bool {
    !temen_jit::admits(m)
        || (module_serves(m)
            && !temen_interp::bytecode::serve_qualifies(&m.funcs)
            && !module_nests(m))
}

/// Fold an interpreter result (`TreeWalk`/`Bytecode`) into an [`Outcome`]: a clean return, an
/// `Exit(code)`, or a trap (detect-and-kill, surfaced as `Err`). The interpreter already returns typed
/// [`Value`]s, so no result-type table is needed (unlike [`outcome_from_jit`]).
/// Append the guest's captured `stdout`/`stderr` (each tail-bounded) to a trap error message. A
/// trapped program has usually already told you what went wrong — a progress line, an `ereport`, an
/// assertion — so surfacing that output turns an opaque "guest trapped" into a legible diagnostic.
/// The streams are merged into the powerbox `Stream` (there is one endpoint), so both are shown.
/// Bind every retained import of a no-C nim module to one shared **POSIX personality**.
///
/// The module's POSIX imports are the personality's own names (`__px_<op>`, #1668) — the same as a
/// chibicc command's — so they bind through [`temen_posix::resolve_import`]. It used to be a table
/// of nimony's mangled leaf names matched by prefix, plus a host stdout `Stream` for the guest libc's
/// `write` and the `Exit` capability for `_exit`: a vocabulary only this root linker knew, and two
/// authorities an `execve`'d image does not hold. temen-leng's POSIX edge now forwards every one of
/// those to the personality, so a nim program binds identically at root and after an exec. Its only
/// other imports are the core's memory ops (`vm_map`, `vm_page_size`), with which its allocator grows
/// the heap into the window's reserved tail: those bind to the program's own window
/// ([`HostCap::memory`]), as they do in an `execve`'d image and in a C on-ramp command.
///
/// Returns the [`Imports`], the names it could not serve, and the personality's
/// [`SharedHostProc`] — its single powerbox entry (#1645), which a caller needs to publish the op
/// vtable on or to reach the personality for something other than an import binding. Unserved
/// names are returned rather than panicked on: a caller that wants them fatal can say so, and a
/// probe reporting "unbound leaves" wants the list.
pub fn nim_posix_imports(
    module: &Module,
    posix: &temen_posix::Posix,
    make: std::sync::Arc<
        dyn Fn() -> (temen_interp::HostProc, temen_interp::CapState) + Send + Sync,
    >,
) -> (Imports, Vec<String>, SharedHostProc) {
    // #1645 — every personality-served slot binds to **one** entry ([`SharedHostProc`]), at its own
    // op. This lane used to grant an entry per import — sixteen for nimsem — which is what made
    // #1635: `fork_powerbox` mints one process per entry, so the twin got sixteen `Proc`s behind
    // one pid and the core's single park door reached only one of them. It is also sixteen factory
    // calls per `fork()` and sixteen re-grants per `exec_carry`, in a guest that forks per command.
    //
    // The slot carries temen-posix's OWN fork factory rather than `HostCap::host_proc`'s
    // shared-state default, which re-mints a twin's handler over the **parent's** `Proc` — wrong
    // for a personality with real per-process state (the twin would write the parent's fd table).
    let slot = SharedHostProc::new(
        {
            let posix = posix.clone();
            move |payer| {
                posix.bind(payer); // #2306 — the domain it is granted to pays for its state
                (*make)()
            }
        },
        temen_posix::cap_fork_factory(posix),
    );
    let mut imports = Imports::new();
    let mut unbound = Vec::new();
    for imp in &module.imports {
        let cap = if let Some(c) = temen_posix::resolve_import(&imp.name) {
            HostCap::host_proc_shared(c.op, &slot)
        } else if let Some(c) =
            temen_ir::default_cap_resolver(&imp.name).filter(|c| c.type_id == cap_id::ADDRESS_SPACE)
        {
            HostCap::memory(c.op)
        } else {
            unbound.push(imp.name.clone());
            continue;
        };
        imports = imports.provide(imp.name.clone(), cap);
    }
    (imports, unbound, slot)
}

/// What the processes of a [`nim_noc_run`] may `execve` (#1609, #763): the run's exec authority,
/// granted on its host, so it arrives down the grant graph (invariant 3). What the embedder does not
/// pass is simply not there.
#[derive(Default)]
pub struct ExecGrants<'a> {
    /// The **command registry**: each module is granted once and registered as a filesystem
    /// executable at each of its paths ([`temen_posix::Posix::grant_executable`]), so the guest's own
    /// `execve(path, …)` ([`temen_posix::OP_EXECVE`]) can become it. That is what lets a nim program
    /// spawn its own helpers (nimony's driver runs nifmake, which runs every phase) rather than a
    /// host cranking the shell-outs from outside.
    pub commands: &'a [(temen_interp::PreparedModule, Vec<String>)],
    /// Whether they may also run the **programs they build**: a `ModuleLoader`
    /// ([`grant_module_loader`]), which every fork and exec carries, promotes a file holding a
    /// module's encoding at its `execve` (PROCESS.md: `cc x.c && ./a.out`). nimony's compile-time
    /// evaluation and its plugins build a program and run it.
    pub built: bool,
}

/// **Run one no-C nim program** over a shared POSIX personality, with `argv`, on `backend`.
///
/// The single route every no-C driver takes: bind the module's retained imports with
/// [`nim_posix_imports`], refuse if any name is unserved, instantiate, and run with `argv` as the
/// guest's argument vector. `module` is taken by value because instantiation consumes it, and a
/// caller running the same phase twice must hand over a fresh copy on purpose — a second run inside
/// one instance would see the first run's globals and heap, which for a compiler phase is not a
/// rerun at all.
///
/// `exec` is what the run's processes may `execve` ([`ExecGrants`]): its registered commands, and
/// whether they may run the programs they build.
///
/// `jit_code`, on [`Backend::Jit`]: where the run's programs are compiled, when the caller keeps them
/// across runs ([`RunConfig::jit_code`], #2145) — a toolchain run once per phase or per build then
/// compiles each program once.
///
/// `cpus`: how many CPUs the guest sees (`sysconf`, the `self.parallelism` it answers), when not the
/// driver's workers ([`temen_interp::Host::set_workers`]); every process the run starts inherits it.
/// A build whose output is committed runs with one: nifmake then runs one job at a time, so the build
/// writes its files in the same order every time (#2442).
///
/// `backend` is honoured or refused, never quietly swapped: [`Backend::Bytecode`] normally falls
/// back to the tree-walker for a module outside its subset, which would turn an engine
/// differential into the oracle checked against itself. So a module the bytecode engine does not
/// admit is an error here. (Its exec'd images need no such check: the engine compiles each one, and
/// refuses the exec rather than fall back.)
///
/// Returns how the program ended: its exit status ([`Outcome::Exited`]) or what `_start` returned.
/// Any ending counts. A driver that quits with a failure status ended ordinarily, and judging the
/// status is the caller's: a differential needs a clean exit, a build asks what it wrote.
///
/// Errors carry the guest's own stderr when it wrote any: a phase that rejected its input says so,
/// and the trap alone does not.
#[allow(clippy::too_many_arguments)]
pub fn nim_noc_run(
    module: Module,
    posix: &temen_posix::Posix,
    make: std::sync::Arc<
        dyn Fn() -> (temen_interp::HostProc, temen_interp::CapState) + Send + Sync,
    >,
    argv: &[String],
    exec: &ExecGrants,
    backend: Backend,
    jit_code: Option<&JitCodeCache>,
    cpus: Option<usize>,
) -> Result<Outcome, String> {
    if matches!(backend, Backend::Bytecode) && !temen_interp::bytecode::admits(&module) {
        return Err(
            "the bytecode engine does not admit this module (it would run on the tree-walker)"
                .to_string(),
        );
    }
    let (imports, unbound, slot) = nim_posix_imports(&module, posix, make);
    if !unbound.is_empty() {
        return Err(format!(
            "unbound imports — neither personality ops (`__px_*`) nor the core's memory ops: \
             {unbound:?}"
        ));
    }
    let format_err = |e: String| {
        let err = posix.stderr();
        if err.is_empty() {
            format!("run failed: {e}")
        } else {
            format!(
                "run failed: {e}\n--- guest stderr ---\n{}",
                String::from_utf8_lossy(&err)
            )
        }
    };
    if let Some(res) =
        runtime_bridge::run_nim_noc_native(&module, posix, argv, exec, backend, jit_code, cpus)
    {
        return res.map_err(format_err);
    }
    let cfg = RunConfig {
        limits: Limits {
            fuel: None,
            ..Limits::default()
        },
        args: argv.iter().map(|a| a.as_bytes().to_vec()).collect(),
        jit_code: jit_code.cloned(),
        ..RunConfig::default()
    };
    let inst =
        instantiate_with_imports(module, imports).map_err(|e| format!("instantiate: {e}"))?;
    // #1609 — install what a **process-shaped** run needs, which binding imports does not: the
    // async-signal door, and with it the #799 **caller-request door** that rides it. Without that
    // door `fork` (op 51) answers `-ENOSYS`, nim's `execShellCmd` reads that as "fork failed", and
    // the shell-out reports failure having never reached `execve` at all. The same installs
    // `posix_cap` does on the powerbox path, for the same reasons: the signal+request door, the
    // #972 exec-remap hook, and the #801 op vtable — published on the personality's ONE entry
    // (#1645), so an exec'd image's `__px_*` manifest binds through the coverage walk against the
    // same entry the imports resolve to. `install` grants that entry if no import claimed it
    // (a module with no POSIX-served import still gets a personality to fork).
    let mut setup = |host: &mut temen_interp::Host| {
        let handle = slot.install(host);
        let (door, armed) = temen_posix::cap_signal_source(posix);
        host.set_signal_source(door, armed);
        host.push_exec_remap_hook(temen_posix::cap_exec_remap_hook(posix));
        let (names, sigs) = temen_posix::cap_vtable();
        host.set_host_proc_vtable(handle, names, sigs);
        // What this run may exec, granted on the very host it uses.
        for (m, paths) in exec.commands {
            posix.grant_executable(host, m, paths);
        }
        if exec.built {
            grant_module_loader(host);
        }
        if let Some(n) = cpus {
            host.set_workers(n);
        }
    };
    inst.run_with_caps_and_host(backend, &cfg, &[], Some(&mut setup))
        .map(|run| run.outcome)
        .map_err(format_err)
}

/// The `demos/shell` **import vocabulary** — link-time symbol resolution for the shim's own names
/// (IMPORTS.md §2.5, the linker-only [`temen_ir::resolve_imports_with`]).
///
/// `__px_*` names strip the prefix and map through [`temen_posix::resolve`] to `(HOST_PROC, op)`;
/// the six §14 names are the shell's own spellings of standard ops, which
/// [`temen_ir::default_cap_resolver`] deliberately does **not** know — that table is "the
/// vocabulary the bundled toolchain agrees on", and a host with its own names binds them through
/// §7 late binding instead. This is that late binding.
///
/// **No handle is baked at link.** Each name lowers to a `call.cap` dispatching on the *guest's
/// own* handle operand, which the shim discovers at run time through `__vm_cap_count` /
/// `__vm_cap_at` reflection — so the authority check stays where it belongs, on `Host::resolve`
/// against a handle the guest actually holds.
///
/// **For the default (op-17) build, linking is not optional.** An unlinked `call.sym "__spawn_rec"`
/// is an import slot no resolver anywhere knows, and an unbound slot is refused at bind — or, when
/// #1628 bound exec'd images leniently, a `Trap::CapFault` at first use. The POSIX build
/// (`-DTEMEN_SHELL_POSIX`, #1662) calls none of these names: its imports are all `__px_*`, which
/// bind against the personality like any other command's, so it needs no linking at all.
pub fn shell_demo_resolver(name: &str) -> Option<temen_ir::Resolved> {
    let cap = match name {
        // The shell's own `Instantiator` spawn (STAGE1.md §5). Its join is chibicc's
        // `__vm_instantiate_join` builtin: op 1 answers two results, which a linked import can't (#2066).
        "__spawn_rec" => temen_ir::ResolvedCap { type_id: 6, op: 17 },
        // The ring-pipeline surface (STAGE1.md item 6): mint a region (`AddressSpace` op 5) and
        // alias/query it (`SharedRegion` ops 0/1/3) — the shell pumps stage-0 output into a mapped
        // ring; the `__stage` filter runner maps its granted rings the same way.
        "__as_region" => temen_ir::ResolvedCap { type_id: 5, op: 5 },
        "__rg_map" => temen_ir::ResolvedCap { type_id: 4, op: 0 },
        "__rg_unmap" => temen_ir::ResolvedCap { type_id: 4, op: 1 },
        "__rg_granule" => temen_ir::ResolvedCap { type_id: 4, op: 3 },
        n => temen_posix::resolve_import(n)?,
    };
    Some(temen_ir::Resolved::Cap(cap))
}

/// A §14 **conductor**: spawn a granted `Module` as a detached child — an op-17 spawn record,
/// so the child runs in a window of its own (its declared memory: `size_log2 = 0`), paid from a `Budget`
/// and returned to it when the child ends — with `caps` re-granted to it by name and `argv` as the
/// spawn's args payload (`{argc, envc = 0}` + packed NUL-terminated strings, landing at the child's
/// [`temen_ir::module_args_base`]), then join it and return how it ended, `(status, value)` as the join
/// answers it (#2066): `(0, its result)` if it returned, `(its trap's wire code, 0)` if not — an
/// `exit(n)` is `trap_code::exit(n)`. A refused spawn answers `(-errno, 0)` instead of joining: a trap's
/// code is never negative.
///
/// Entry: `(Instantiator, Module, Budget, cap_0, …, cap_{n-1}) -> (i64, i64)`, where `cap_i` is the handle
/// re-granted as `caps[i]`. Every nested-phase harness (the nim chain, nifler, the child-entry tests)
/// spawns through this one program (INVARIANTS #15); [`grant_conductor`] grants its first three args.
/// Its own scratch — the record, the grant records and their names, the payload — sits above the
/// NULL guard of its [`CONDUCTOR_LOG2`] window.
pub fn conductor(caps: &[&str], argv: &[&str]) -> temen_ir::Module {
    let m =
        temen_text::parse_module(&conductor_src(caps, argv)).expect("the conductor's text parses");
    temen_verify::verify_module(&m).expect("the conductor verifies");
    m
}

/// Grant [`conductor`]'s first three args on `host`: an `Instantiator`, `child` as a `Module`, and a
/// `Budget` unbounded on its own level, which pays for `child`'s window and for what `child` grows
/// past it (#1909): a phase grows as freely as it would at the root.
pub fn grant_conductor(host: &mut Host, child: &temen_ir::Module) -> (i32, i32, i32) {
    let inst = host.grant_instantiator();
    let modh = host.grant_module(child);
    let budget = host.grant_budget(-1, -1, -1);
    (inst, modh, budget)
}

/// The [`conductor`]'s own declared window.
pub const CONDUCTOR_LOG2: u8 = 17;

fn conductor_src(caps: &[&str], argv: &[&str]) -> String {
    let guard = temen_ir::POWERBOX_NULL_GUARD;
    let (rec, grants, names, args) = (guard + 512, guard + 1024, guard + 2048, guard + 4096);
    assert!(caps.len() <= 64, "conductor: at most 64 re-granted caps");
    let mut payload = Vec::new();
    payload.extend_from_slice(&(argv.len() as u32).to_le_bytes());
    payload.extend_from_slice(&0u32.to_le_bytes()); // envc
    for s in argv {
        payload.extend_from_slice(s.as_bytes());
        payload.push(0);
    }
    let esc = |b: &[u8]| -> String { b.iter().map(|b| format!("\\x{b:02x}")).collect() };
    let n = 3 + caps.len();
    let sig = vec!["i32"; n].join(", ");
    let params: Vec<String> = (0..n).map(|i| format!("v{i}: i32")).collect();
    // Every field but the module and budget handles, which only the entry knows, is data.
    let record = temen_ir::SpawnRec {
        grants_ptr: grants,
        grants_n: caps.len() as u64,
        args: (args, payload.len() as u64),
        ..temen_ir::SpawnRec::default()
    };
    let mut data = format!(
        "data {args} \"{}\"\ndata {rec} \"{}\"\n",
        esc(&payload),
        esc(&record.encode())
    );
    let mut body = String::new();
    for (i, name) in caps.iter().enumerate() {
        let (noff, goff) = (names + 16 * i as u64, grants + 16 * i as u64);
        data.push_str(&format!("data {noff} \"{}\"\n", esc(name.as_bytes())));
        // {name_off: u32, name_len: u32} then {handle: i32, flags: u32 = 0}
        body.push_str(&format!(
            "  g{i}a = i64.const {goff}\n  g{i}n = i64.const {w}\n  i64.store g{i}a g{i}n\n  \
             g{i}h = i64.extend_i32_u v{vi}\n  i64.store g{i}a g{i}h offset=8\n",
            w = noff | ((name.len() as u64) << 32),
            vi = 3 + i,
        ));
    }
    format!(
        r#"memory {CONDUCTOR_LOG2}
{data}func ({sig}) -> (i64, i64) {{
block 0 ({params}) {{
{body}  r = i64.const {rec}
  i32.store r v1 offset={module_at}
  i32.store r v2 offset={budget_at}
  h = call.cap 6 17 (i64) -> (i32) v0 (r)
  z = i32.const 0
  refused = i32.lt_s h z
  br_if refused 1(h) 2(v0, h)
  }}
block 1 (e: i32) {{
  e64 = i64.extend_i32_s e
  none = i64.const 0
  return e64, none
  }}
block 2 (inst: i32, c: i32) {{
  st, v = call.cap 6 1 (i32) -> (i64, i64) inst (c)
  return st, v
  }}
}}
"#,
        params = params.join(", "),
        module_at = temen_ir::SpawnRec::MODULE_AT,
        budget_at = temen_ir::SpawnRec::BUDGET_AT,
    )
}

/// The search paths nimony itself puts first, as [`nim_module_suffix`] takes them, for a build run at
/// the root of nimony's tree (`semos.setupPaths`): its stdlib, and `src/lib`, the compiler-internal
/// modules it has kept on the path since nim-lang/nimony bdf5398c.
pub const NIMONY_TREE_PATHS: [&str; 2] = ["lib", "src/lib"];

/// nimony's **module stem** for a source path — the `<stem>` in `<nimcache>/<stem>.p.nif`.
///
/// A faithful port of `nimony/src/gear2/modnames.nim`'s `moduleSuffix`: the first three characters
/// of the module name, then `uhash` of the *shortest* spelling of the path rendered in base 36,
/// least-significant digit first. `uhash` (`nimony/src/lib/tinyhashes.nim`) is a Jenkins
/// one-at-a-time over `u32`, deliberately independent of nim's own `hash` because the value ends up
/// inside NIF files.
///
/// **Why we need it.** nimsem does not take dependency `.p.nif` files by name; it computes the stem
/// and looks for that file. Seeding a `nimcache` produced by a native run does not line up, because
/// the stem is a hash of the *path* and the two runs see different path layouts — the finding that
/// closed off the "just stage the cache" idea in #1609. Computing it here means a driver can write
/// the file nimsem will actually ask for.
///
/// `search_paths` mirrors nimony's search path list, spelled from the same place as `path` (both
/// relative to one cwd, or both absolute): the shortest of the given spelling and its `relativePath`
/// from each search path wins, `../` walks included. A walk can win: nimony keeps its tree's `src/lib`
/// on the path ([`NIMONY_TREE_PATHS`]), so `src/nifmake/nifmake.nim` is hashed as
/// `../nifmake/nifmake.nim`.
pub fn nim_module_suffix(path: &str, search_paths: &[&str]) -> String {
    /// `tinyhashes.uhash` — mix each byte, then finish. All arithmetic wraps at 32 bits.
    fn uhash(s: &str) -> u32 {
        let mut h: u32 = 0;
        for &c in s.as_bytes() {
            h = h.wrapping_add(c as u32);
            h = h.wrapping_add(h << 10);
            h ^= h >> 6;
        }
        h = h.wrapping_add(h << 3);
        h ^= h >> 11;
        h.wrapping_add(h << 15)
    }
    const BASE36: &[u8] = b"0123456789abcdefghijklmnopqrstuvwxyz";

    /// `os.relativePath(path, base, '/')`: the walk up out of `base`, then down into `path`.
    fn relative_path(path: &str, base: &str) -> String {
        let split = |s: &str| -> Vec<String> {
            s.split('/')
                .filter(|c| !c.is_empty() && *c != ".")
                .map(str::to_string)
                .collect()
        };
        let (p, b) = (split(path), split(base));
        let common = p.iter().zip(&b).take_while(|(x, y)| x == y).count();
        let mut out = vec!["..".to_string(); b.len() - common];
        out.extend_from_slice(&p[common..]);
        out.join("/")
    }

    let mut f = path.to_string();
    for sp in search_paths {
        let candidate = relative_path(path, sp);
        if candidate.len() < f.len() {
            f = candidate;
        }
    }
    let f = f.as_str();
    let name = f.rsplit('/').next().unwrap_or(f);
    let stem = name.rsplit_once('.').map_or(name, |(base, _)| base);

    let mut out: String = stem.chars().take(3).collect();
    let mut id = uhash(f);
    while id > 0 {
        out.push(BASE36[(id % 36) as usize] as char);
        id /= 36;
    }
    out
}

/// A nim program's modules as nimony's backends link them: the DCE'd Leng of each, `<stem>.c.nif`,
/// from the program's own build directory under the C backend's, `<nimcache>/c/<main>/`
/// (nim-lang/nimony#2616), as `(stem, NIF bytes)` by stem — the
/// bytes for `temen_leng::nif_text`, since NIF is not UTF-8 text. It is
/// what `nimony t` hands `temen-link`, and what `nimony c` hands `lengc`: exactly the program's
/// modules, whatever else a shared `nimcache` holds — the programs its compile-time evaluation
/// built, or other programs built in the same tree.
///
/// `<main>` is the stem of `src`, the program's path as nimony was given it (relative to its cwd),
/// over `search_paths`, nimony's search paths spelled from that cwd: [`NIMONY_TREE_PATHS`] for a
/// build at the root of nimony's tree, none for a program built elsewhere.
pub fn nim_program_units(
    nimcache: &std::path::Path,
    src: &str,
    search_paths: &[&str],
) -> Result<Vec<(String, Vec<u8>)>, String> {
    let main = nim_module_suffix(src, search_paths);
    let dir = nimcache.join("c").join(&main);
    let entries = std::fs::read_dir(&dir)
        .map_err(|e| format!("{src}: no build directory {}: {e}", dir.display()))?;
    let mut units = Vec::new();
    for e in entries.flatten() {
        let p = e.path();
        let Some(stem) = p
            .file_name()
            .and_then(|n| n.to_str())
            .and_then(|n| n.strip_suffix(".c.nif"))
        else {
            continue;
        };
        let nif = std::fs::read(&p).map_err(|e| format!("{}: {e}", p.display()))?;
        units.push((stem.to_string(), nif));
    }
    units.sort();
    if !units.iter().any(|(stem, _)| *stem == main) {
        return Err(format!(
            "{src}: {} holds no {main}.c.nif — not built with `--isMain`?",
            dir.display()
        ));
    }
    Ok(units)
}

/// The files of a nimony tree as a build in it reads them, keyed by where the build has the tree,
/// `at`: all of them but those under its `bin/` (the toolchain, which a guest has as commands) and its
/// `nimcache/` (what a build writes), in path order. A guest build is seeded with them before
/// anything is derived from them, so everything a phase derives is newer: the memfs stamps write
/// order into `st_mtim`, which is what the freshness checks in `deps.nim` and nifmake read. The
/// self-hosted lane seeds its tree with them (`examples/nim_selfhost_lane.rs`), and so does the
/// card's build (`examples/nim_card_bundle.rs`).
pub fn nim_tree_files(tree: &std::path::Path, at: &str) -> Vec<(String, Vec<u8>)> {
    fn walk(path: &std::path::Path, name: String, top: bool, out: &mut Vec<(String, Vec<u8>)>) {
        if !path.is_dir() {
            let bytes = std::fs::read(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
            out.push((name, bytes));
            return;
        }
        let mut entries: Vec<String> = std::fs::read_dir(path)
            .unwrap_or_else(|e| panic!("{}: {e}", path.display()))
            .flatten()
            .map(|e| e.file_name().to_string_lossy().into_owned())
            .filter(|e| !(top && (e == "bin" || e == "nimcache")))
            .collect();
        entries.sort();
        for e in entries {
            walk(&path.join(&e), format!("{name}/{e}"), false, out);
        }
    }
    let mut files = Vec::new();
    walk(tree, at.trim_end_matches('/').to_string(), true, &mut files);
    files
}

/// The **library pack** of a build run in `at`: every file it wrote under `<at>/nimcache/` for a
/// library module, in the order it wrote them, and nimony's memos of the options it was built with
/// ([`OPTIONS_MEMO`]). A library module is one whose `.p.nif` records a source in nimony's tree:
/// under `lib/`, or under `src/`, which the library imports (#2033). Its files include what the
/// Temen backend wrote for it under `t/` (nim-lang/nimony#2616): its `.x.nif`, and what a build of
/// it as a program wrote (`t/<stem>/…`), such as the helper compile-time evaluation runs. So do the
/// plugins the library declares (#2049): their executables, which nimony links into the cache's
/// root (`deps.nim`'s `pluginExe`). Seeded into a later build in the same directory, after the
/// library's sources and in this order, they are newer than everything they were made from, so that
/// build compiles only its own modules (#958). `examples/nim_card_bundle.rs` ships the card's.
pub fn nim_library_pack(posix: &temen_posix::Posix, at: &str) -> Vec<(String, Vec<u8>)> {
    let cache = format!("{at}/nimcache/");
    let mut library = std::collections::HashMap::new();
    let mut pack = Vec::new();
    for name in posix.file_names_by_write() {
        let Some(rest) = name.strip_prefix(&cache) else {
            continue;
        };
        let Some(bytes) = posix.read_file(&name) else {
            continue;
        };
        let in_backend = rest.strip_prefix("t/").unwrap_or(rest);
        let stem = in_backend
            .split(['.', '/'])
            .next()
            .unwrap_or(in_backend)
            .to_string();
        let keep = rest.rsplit('/').next() == Some(OPTIONS_MEMO)
            || (!rest.contains('/') && temen_encode::wire::is_module_blob(&bytes))
            || *library.entry(stem).or_insert_with_key(|stem| {
                posix
                    .read_file(&format!("{cache}{stem}.p.nif"))
                    .is_some_and(|nif| {
                        nif_source(&nif)
                            .is_some_and(|src| src.starts_with("lib/") || src.starts_with("src/"))
                    })
            });
        if keep {
            pack.push((name, bytes));
        }
    }
    pack
}

/// nimony's memo of the options a stage's artifacts were made with (`deps.nim`'s `memoDiffers`,
/// nim-lang/nimony#2616): the frontend's at the cache's root, and each program's backend one in its
/// build directory (`t/<main>/`). A build that finds its stage's missing or different reruns every
/// step of the stage, so a pack without them would be rebuilt from its sources. A card build reads
/// the backend memo of `prog.nim`, the program the pack is built as (`scripts/rebuild-assets.sh`).
const OPTIONS_MEMO: &str = "config.nif";

/// The source file a `.p.nif` was parsed from: the file of its top `stmts` node's line info
/// (`(stmts@<col>,<line>,<file>`).
fn nif_source(nif: &[u8]) -> Option<&str> {
    const TOP: &[u8] = b"(stmts@";
    let at = nif.windows(TOP.len()).position(|w| w == TOP)? + TOP.len();
    let info = nif[at..]
        .split(|b| b.is_ascii_whitespace() || *b == b')')
        .next()?;
    let file = info.splitn(3, |&b| b == b',').nth(2)?;
    core::str::from_utf8(file).ok()
}

/// Append a trap-time backtrace, and the address the guest faulted on, to a trap message — innermost
/// frame first. An empty trace leaves the message untouched, so an engine that records none says
/// nothing rather than printing a bare header.
///
/// `bt` and `fault` are **passed in**, not read from
/// [`temen_interp::last_capture_backtrace`]/[`temen_interp::last_capture_fault_addr`] here: those
/// thread-locals describe the last *interpreter* run, and a formatter that reaches for them itself
/// would decorate a JIT trap with a stale trace from some earlier run. The caller knows which run it
/// is reporting; this only formats.
///
/// Public so an op-13 child driver can report its child's trap the same way a top-level run does
/// (#1591) — the child's frames and its own window-relative address, named from the child's module.
pub fn with_backtrace(
    msg: String,
    bt: &[temen_interp::IrPc],
    fault: Option<u64>,
    m: &Module,
) -> String {
    if bt.is_empty() {
        return msg;
    }
    const FRAMES: usize = 12; // the innermost frames are the useful ones; a deep stack is noise
                              // Name each frame from the module's export table where it can. A linked nim program exports its
                              // procs under their global names, so most frames resolve to a real symbol — "func 10309" alone
                              // is a number, `sysFatal.0.sysvq0asl` is a lead.
    let name_of = |f: u32| -> String {
        m.exports
            .iter()
            .find(|e| e.func == f)
            .map(|e| format!(" `{}`", e.name))
            .unwrap_or_default()
    };
    let mut out = msg;
    if let Some(addr) = fault {
        out.push_str(&format!(
            "\n--- faulting address: {addr:#x} (window-relative) ---"
        ));
    }
    out.push_str("\n--- guest backtrace (innermost first) ---");
    for pc in bt.iter().take(FRAMES) {
        out.push_str(&format!(
            "\n  func {}{} block {} inst {}",
            pc.func,
            name_of(pc.func),
            pc.block,
            pc.inst
        ));
    }
    if bt.len() > FRAMES {
        out.push_str(&format!("\n  … {} more frames", bt.len() - FRAMES));
    }
    out
}

fn trap_err_with_output(msg: String, stdout: &[u8], stderr: &[u8]) -> String {
    const TAIL: usize = 8192; // last N bytes — a runaway guest can produce a lot; the tail is the useful part
    let tail = |b: &[u8]| -> String {
        let start = b.len().saturating_sub(TAIL);
        String::from_utf8_lossy(&b[start..]).into_owned()
    };
    let mut out = msg;
    if !stdout.is_empty() {
        out.push_str("\n--- guest stdout (tail) ---\n");
        out.push_str(&tail(stdout));
    }
    if !stderr.is_empty() {
        out.push_str("\n--- guest stderr (tail) ---\n");
        out.push_str(&tail(stderr));
    }
    out
}

fn outcome_from_interp(r: Result<Vec<Value>, Trap>) -> Result<Outcome, String> {
    match r {
        Ok(v) => Ok(Outcome::Returned(v)),
        Err(Trap::Exit(code)) => Ok(Outcome::Exited(code)),
        Err(t) => Err(format!("guest trapped ({t:?}) — detect-and-kill (§5)")),
    }
}

/// Fold a JIT outcome into an [`Outcome`], typing the raw result slots. A `Trapped` is normally folded
/// to `Err` earlier (with the backtrace + trapping fiber) by [`run_jit`]; handled here for totality.
fn outcome_from_jit(results: &[ValType], jit: JitOutcome) -> Result<Outcome, String> {
    match jit {
        JitOutcome::Returned(s) => Ok(Outcome::Returned(
            results.iter().zip(&s).map(|(t, &v)| typed(*t, v)).collect(),
        )),
        JitOutcome::Exited(code) => Ok(Outcome::Exited(code)),
        JitOutcome::Trapped(kind) => Err(format!("guest trapped ({kind:?})")),
        // `jit_run` starts the image an unwind parks, so an unwind never reaches here.
        JitOutcome::HostUnwound => Err("the JIT run unwound with no image to start".into()),
    }
}

/// Which execution backend a run targets. All three honour the same [`RunConfig`] where they support
/// it; the differential oracle ([`Instance::run_diff`]) cross-checks `TreeWalk` against `Jit`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Backend {
    /// The reference tree-walking interpreter (the §18 differential oracle).
    TreeWalk,
    /// The bytecode engine (transparently falls back to the tree-walker for ops it doesn't lower).
    Bytecode,
    /// The Cranelift JIT.
    Jit,
}

/// The run's resource limits, applied **uniformly across backends**: the consumer sets these once
/// regardless of backend. All but `deadline` are the run's root grant (#2113): its own budget node's
/// ceilings, which bound everything the run does, its children included, as a spawn's budget bounds a
/// child. `None` is the default grant ([`temen_interp::DEFAULT_FUEL`], [`temen_interp::DEFAULT_MEM`],
/// …), one value on every backend; a value past `i64::MAX` is no limit. The window size is
/// [`RunConfig::memory_size_log2`].
#[derive(Clone, Debug, Default)]
pub struct Limits {
    /// The fuel the root is granted for an activation, which every vCPU of the run (a child's
    /// included) draws from, on every backend (#1944 slice 3); `None` is the default grant's
    /// ([`temen_interp::DEFAULT_FUEL`]). The JIT's code carries fuel checks unless it is `u64::MAX`,
    /// no limit.
    pub fuel: Option<u64>,
    /// Wall-clock deadline for the JIT's detect-and-kill watchdog (§5); ignored by the interpreters.
    pub deadline: Option<std::time::Duration>,
    /// The root's `mem`: its window and what it grows, its fibers' stacks, the regions it mints, and
    /// its processes' and children's windows, together.
    pub mem: Option<u64>,
    /// The root's `channel`: its pipes' worst-case FIFOs and its children's.
    pub channel: Option<u64>,
    /// The root's `spawn`: the run's live vCPUs, its own main vCPU first (threads, fork twins,
    /// spawned processes, children).
    pub spawn: Option<u64>,
    /// The root's `maps` (#2268): the OS mappings the run causes the host — its windows' page-state
    /// runs, its vCPUs, domains and regions. Unbounded by default: the process-wide pool bounds it.
    pub maps: Option<u64>,
}

impl Limits {
    /// The fuel these limits grant an activation.
    fn fuel(&self) -> u64 {
        self.fuel.unwrap_or(temen_interp::DEFAULT_FUEL)
    }

    /// #2113 — set the root's grant on `host`: its own node's `mem`, `channel`, `spawn` and `maps`
    /// ceilings.
    fn grant(&self, host: &mut Host) {
        let ceiling =
            |v: Option<u64>, default: u64| i64::try_from(v.unwrap_or(default)).unwrap_or(-1);
        host.set_grant(
            ceiling(self.mem, temen_interp::DEFAULT_MEM),
            ceiling(self.channel, temen_interp::DEFAULT_CHANNEL),
            ceiling(self.spawn, temen_interp::DEFAULT_SPAWN),
            ceiling(self.maps, temen_interp::DEFAULT_MAPS),
        );
    }
}

/// #2113 — `host`'s own budget node as the JIT charges it: what the run's vCPUs, fibers and processes
/// are charged to, as on the interpreters. The `node` an embedder passes to
/// [`temen_jit::CompiledModule::compile`] for a run over `host`.
pub fn run_node(host: &Host) -> Option<Arc<dyn temen_jit::BudgetNode>> {
    Some(Arc::new(HostNode(host.own_node())))
}

/// How to run a powerbox entry: the resource [`Limits`], the guest's stdin, and an optional override of
/// the module's declared window size (the "amount of memory available"). `Default` is the easy button —
/// default limits, empty stdin, the module's own window, direct handoff on.
#[derive(Clone, Debug)]
pub struct RunConfig {
    pub limits: Limits,
    pub stdin: Vec<u8>,
    /// Override the module's linear-memory window `size_log2` for this run (must be ≥ what the program
    /// needs, or the guest faults). `None` ⇒ the module's declared size.
    pub memory_size_log2: Option<u8>,
    /// The guest's program-arguments vector (`argv`): `args[0]` is conventionally the program name. A
    /// `main(int, char**)` `_start` parses these (§3e / D44); a `main(void)` program leaves them
    /// unread. Empty ⇒ no args buffer is seeded (identical to the legacy no-args run).
    pub args: Vec<Vec<u8>>,
    /// The guest's environment vector (`envp`), each entry `KEY=VALUE`. See [`RunConfig::args`].
    pub env: Vec<Vec<u8>>,
    /// CALLS.md 4d/§10.2 **direct handoff**: a `call.cap` into a provider parked at an empty-queue
    /// `svc.wait` runs the handler inline on the caller's thread instead of queueing through the
    /// scheduler (measured ~3.4x on the serving round-trip; CONSOLIDATION.md §2.1b). On by default —
    /// semantics are pinned handoff-on ≡ handoff-off by the `direct_handoff` differential tests; turn
    /// off to force the queued transport (e.g. when diagnosing scheduling itself).
    pub handoff: bool,
    /// #2145 — where the JIT keeps the programs this run compiles, when the embedder keeps them past
    /// it: every run handed the same cache compiles each program once. `None`: the run's own.
    pub jit_code: Option<JitCodeCache>,
    /// #1414 5b — run on executor 2, each task on an OS thread of its own, rather than on the
    /// pump. Only [`Instance::open_coop_session`] reads it: a one-shot run picks executor 2 with
    /// [`Instance::run_with_caps_parallel`]. Off by default.
    pub parallel: bool,
}

impl Default for RunConfig {
    fn default() -> Self {
        Self {
            limits: Limits::default(),
            stdin: Vec::new(),
            memory_size_log2: None,
            args: Vec::new(),
            env: Vec::new(),
            handoff: true,
            jit_code: None,
            parallel: false,
        }
    }
}

impl RunConfig {
    /// The §3e args buffer to seed the window's low bytes with (argv/env at `POWERBOX_ARGS_BASE`), or
    /// `None` when neither `args` nor `env` is set. Seeded *before* the module's data segments (which
    /// live at/above `POWERBOX_ARGS_END`), so the two never overlap. The single source for the
    /// powerbox args layout (shared by `Instance::run`/`run_diff` and the `run_powerbox*` wrappers).
    fn args_blob(&self) -> Result<Option<Vec<u8>>, String> {
        if self.args.is_empty() && self.env.is_empty() {
            return Ok(None);
        }
        let args: Vec<&[u8]> = self.args.iter().map(|v| v.as_slice()).collect();
        let env: Vec<&[u8]> = self.env.iter().map(|v| v.as_slice()).collect();
        build_args_blob(&args, &env).map(Some)
    }

    fn init_mem(&self) -> Result<Option<Vec<u8>>, String> {
        let Some(blob) = self.args_blob()? else {
            return Ok(None);
        };
        // #964/#1094: every module reads its args at the guarded base — place the blob where the
        // module's own `_start` looks (`module_args_base`).
        let base = temen_ir::module_args_base() as usize;
        let mut buf = vec![0u8; base + blob.len()];
        buf[base..].copy_from_slice(&blob);
        Ok(Some(buf))
    }
}

/// Run `f` with the §5 kill-path armed when `deadline` is `Some`: a watchdog thread fires a kill door
/// after `deadline` (the JIT polls its cell at back-edges, and the door wakes its parked vCPUs →
/// detect-and-kill), and wakes early when `f` returns so a fast run is never delayed. `None` ⇒ no
/// watchdog. Mirrors `run_powerbox_cfg`'s arming.
fn with_deadline<T>(
    deadline: Option<std::time::Duration>,
    f: impl FnOnce(Option<&std::sync::Arc<temen_jit::Interrupt>>) -> T,
) -> T {
    match deadline.filter(|d| !d.is_zero()) {
        None => f(None),
        Some(d) => {
            let interrupt = temen_jit::Interrupt::new();
            let (done_tx, done_rx) = std::sync::mpsc::channel::<()>();
            let wd = interrupt.clone();
            let handle = std::thread::spawn(move || {
                if done_rx.recv_timeout(d).is_err() {
                    wd.fire();
                }
            });
            let out = f(Some(&interrupt));
            let _ = done_tx.send(()); // run finished — wake the watchdog so it exits promptly
            let _ = handle.join();
            out
        }
    }
}

/// The single JIT compile→run path: run `func` on the JIT under `limits` (the root's grant + optional
/// deadline watchdog), seeded with `init_mem` and (when `snapshot_cap` is `Some`) returning the low-window
/// snapshot, folding a guest trap into an `Err` (with the §5 W3 backtrace + trapping fiber). A
/// concurrent guest serializes the cap-thunk over a `Mutex<Host>`; a single-threaded guest keeps the
/// unlocked fast path ([`jit_proc::with_cap_ctx`]). Run as a `process`, either is the root of a
/// process tree whose personality `fork`/`execve`/`posix_spawn`/blocking `waitpid` the JIT serves
/// (#1768, [`jit_proc`]). Backs both the run-once [`run_jit`] (`func` 0, no snapshot, a process) and
/// the reactor per-call capture ([`run_capture_on`]'s `Jit` arm: an export `func`,
/// `REACTOR_SNAP_CAP` snapshot, not a process). A process tree compiles into `code` when the embedder
/// keeps one (#2145).
#[allow(clippy::too_many_arguments)]
fn jit_run(
    m: &Module,
    func: FuncIdx,
    slots: &[i64],
    host: &mut Host,
    limits: &Limits,
    init_mem: Option<&[u8]>,
    snapshot_cap: Option<usize>,
    process: bool,
    code: Option<&JitCodeCache>,
) -> Result<(JitOutcome, Vec<u8>, Vec<ValType>), String> {
    // #1944 slice 3, #2113 — `Limits.fuel` is the root budget's fuel ceiling on the JIT too (#1705),
    // the default grant's when it names none: the run's fuel cells draw from the host's own node,
    // which pays for its window and main vCPU as an interpreter's does. A chain unbounded at every
    // level meters nothing, and the run's code compiles without fuel checks.
    limits.grant(host);
    // #2958 — a program `jit_kernel::admit` admits runs its vCPUs as executor 2's tasks.
    if let Ok(admitted) = jit_kernel::admit(m, host, code.is_some()) {
        let mut end = with_deadline(limits.deadline, |kill| {
            let start = jit_kernel::Start {
                entry: func,
                args: slots,
                init_mem: init_mem.unwrap_or(&[]),
                init: None,
                reserved_log2: temen_ir::default_reserved_log2(),
                fuel: limits.fuel(),
                snapshot_cap,
                kill,
            };
            jit_kernel::run(admitted, start, host)
        })
        .map_err(|e| format!("JIT compile failed: {e:?}"))?;
        let (backtrace, trap_fiber) = (std::mem::take(&mut end.backtrace), end.trap_fiber);
        let (outcome, snapshot) = end.outcome();
        if let JitOutcome::Trapped(kind) = outcome {
            return Err(trapped_message(kind, trap_fiber, &backtrace));
        }
        return Ok((outcome, snapshot, m.funcs[func as usize].results.clone()));
    }
    let window = RootWindow::fresh(m, temen_ir::default_reserved_log2());
    let Some(node) = host.begin_activation(limits.fuel(), window) else {
        return Err(no_room_for_run());
    };
    let chain =
        (node.fuel_room() >= 0).then(|| Arc::new(HostNode(node)) as Arc<dyn temen_jit::BudgetNode>);
    // SAFETY: `host` outlives the run; the watchdog interrupt (if armed) outlives it too (joined inside
    // `with_deadline`); `init_mem` (when `Some`) outlives the call; the thunk/ctx contracts hold.
    let (run, results) = with_deadline(limits.deadline, |interrupt| {
        if process {
            unsafe {
                jit_proc::run_root(
                    m,
                    func,
                    slots,
                    host,
                    interrupt,
                    init_mem,
                    snapshot_cap,
                    chain,
                    code,
                )
            }
        } else {
            // What the cell drew and did not burn goes back to its node as it drops, with the run.
            let mut cell = chain.map(temen_jit::FuelCell::drawing);
            let fuel = cell.as_deref_mut().map(|c| c as *mut temen_jit::FuelCell);
            let start = jit_proc::Entry::Fresh {
                args: slots,
                init_mem,
                snapshot_cap,
            };
            let jit = jit_proc::drives_jit(&jit_proc::host_calls(m), host);
            let r = unsafe {
                jit_proc::with_cap_ctx(host, jit_proc::locked(m), |cc| {
                    jit_proc::compile_image(cc, m, func, interrupt, jit, fuel, None)
                        .and_then(|cm| jit_proc::run_image(cc, cm, None, start))
                })
            };
            (r, m.funcs[func as usize].results.clone())
        }
    });
    let run = run.map_err(|e| format!("JIT compile failed: {e:?}"))?;
    if let JitOutcome::Trapped(kind) = run.outcome {
        return Err(trapped_message(kind, run.trap_fiber, &run.backtrace));
    }
    Ok((run.outcome, run.snapshot, results))
}

/// A JIT run's trap as it is reported, on either of `jit_run`'s routes and on a prebuilt powerbox's
/// run: the trap, the fiber it trapped in, and its backtrace (§5 W3).
fn trapped_message(kind: TrapKind, fiber: Option<i64>, backtrace: &[JitFrameLoc]) -> String {
    let who = match fiber {
        Some(h) if h >= 0 => format!(" [fiber {h}]"),
        _ => String::new(),
    };
    format!(
        "guest trapped ({kind:?}) — detect-and-kill (§5){who}{}",
        format_backtrace(backtrace)
    )
}

/// #2268 — a run whose activation the process's pool of mappings cannot hold
/// ([`temen_interp::maps_pool`]): it never starts, its main vCPU refused, as every engine reports it.
fn no_room_for_run() -> String {
    format!(
        "guest trapped ({:?}) — the process has no room for this run's mappings",
        TrapKind::ThreadFault
    )
}

/// Compile + run function 0 on the JIT under `limits` (the run-once powerbox entry, no snapshot),
/// folding a guest trap into an `Err`. A thin wrapper over [`jit_run`]. Shared by the single-backend
/// [`Instance::run`] and the [`Instance::run_diff`] oracle.
fn run_jit(
    m: &Module,
    slots: &[i64],
    host: &mut Host,
    limits: &Limits,
    init_mem: Option<&[u8]>,
    code: Option<&JitCodeCache>,
) -> Result<(JitOutcome, Vec<ValType>), String> {
    jit_run(m, 0, slots, host, limits, init_mem, None, true, code)
        .map(|(outcome, _snap, results)| (outcome, results))
}

/// Run an interpreter `backend` (`TreeWalk`/`Bytecode`) on `func`, seeding the window with `init_mem`
/// when present (the §3e argv/env buffer) and discarding the run-once snapshot. With no `init_mem` it
/// keeps the zero-overhead fast paths ([`run_with_host`] / [`run_with_host_fast`]); with one it routes
/// through the capture-reserved variants (the only interp entries that seed). `Bytecode` falls back to
/// the tree-walker for modules the engine doesn't lower (matching `TreeWalk` exactly there). Shared by
/// [`Instance::run`] and the [`Instance::run_diff`] oracle so both seed args identically.
fn run_interp(
    backend: Backend,
    m: &Module,
    func: FuncIdx,
    args: &[Value],
    fuel: &mut u64,
    init_mem: Option<&[u8]>,
    host: &mut Host,
) -> Result<Vec<Value>, Trap> {
    run_interp_traced(backend, m, func, args, fuel, init_mem, host).0
}

/// [`run_interp`], plus the **trap-time backtrace** (innermost frame first) when the engine records
/// one. A bare `MemoryFault` on a large guest is nearly unactionable — "it faulted somewhere in
/// 10,554 functions" — and the JIT path has folded its backtrace into the error since it was
/// written while the interpreter path dropped it on the floor. Only the tree-walk arm carries one
/// today; every other arm returns an empty trace rather than pretending to have one.
fn run_interp_traced(
    backend: Backend,
    m: &Module,
    func: FuncIdx,
    args: &[Value],
    fuel: &mut u64,
    init_mem: Option<&[u8]>,
    host: &mut Host,
) -> (Result<Vec<Value>, Trap>, Vec<temen_interp::IrPc>) {
    if let (Backend::TreeWalk, None) = (backend, init_mem) {
        let (r, bt, _fiber) = temen_interp::run_with_host_traced(m, func, args, fuel, host);
        return (r, bt);
    }
    let r = run_interp_untraced(backend, m, func, args, fuel, init_mem, host);
    // The seeded-memory arm is the one that matters in practice: `RunConfig::init_mem` is `Some`
    // whenever the guest has argv or env, so every real program takes it. Its backtrace comes back
    // through `last_capture_backtrace`, read immediately after the run it describes.
    let bt = if matches!(backend, Backend::TreeWalk) && init_mem.is_some() {
        temen_interp::last_capture_backtrace()
    } else {
        Vec::new()
    };
    (r, bt)
}

fn run_interp_untraced(
    backend: Backend,
    m: &Module,
    func: FuncIdx,
    args: &[Value],
    fuel: &mut u64,
    init_mem: Option<&[u8]>,
    host: &mut Host,
) -> Result<Vec<Value>, Trap> {
    match (backend, init_mem) {
        (Backend::Jit, _) => unreachable!("run_interp is interpreter-only"),
        (Backend::TreeWalk, None) => run_with_host(m, func, args, fuel, host),
        (Backend::Bytecode, None) => run_with_host_fast(m, func, args, fuel, host),
        (Backend::TreeWalk, Some(mem)) => {
            run_capture_reserved_with_host(
                m,
                func,
                args,
                fuel,
                mem,
                temen_ir::default_reserved_log2(),
                host,
            )
            .0
        }
        (Backend::Bytecode, Some(mem)) => {
            // A durable run takes the durable seam, which refuses `thread.*` (it would freeze one
            // vCPU of several). Any other run takes the seeded entry, which drives everything a plain
            // run does, threads included, as the browser's on-ramp runs do. Every seeded run used to
            // take the durable seam, so a threaded program given an argv ran on the tree-walker (#2282).
            let ran = if host.is_durable() {
                temen_interp::bytecode::compile_and_run_capture_reserved_with_host(
                    m,
                    func,
                    args,
                    fuel,
                    mem,
                    temen_ir::default_reserved_log2(),
                    host,
                )
                .map(|(r, _snap)| r)
            } else {
                temen_interp::bytecode::compile_and_run_seeded_with_host(
                    m, func, args, fuel, mem, host,
                )
            };
            match ran {
                Some(r) => r,
                None => {
                    run_capture_reserved_with_host(
                        m,
                        func,
                        args,
                        fuel,
                        mem,
                        temen_ir::default_reserved_log2(),
                        host,
                    )
                    .0
                }
            }
        }
    }
}

/// A host capability offered to a module's named import (wasm-style import matching, §7). It carries
/// the `(type_id, op)` the guest's `call.sym "<name>"` lowers to *and* a re-grantable action that
/// mints the backing handle on a [`Host`]. Re-grantable (a plain `Fn`, not `FnOnce`) because the
/// differential wrapper grants it on **two** hosts (interpreter + JIT) which must agree; grants are
/// deterministic, so granting in the same order on both yields the same handle value.
/// The re-grantable grant action a [`HostCap`] carries: `(host, window_size) -> handle`. The window
/// size serves window-scoped caps (e.g. `AddressSpace`); most ignore it. `Arc` + `Send`/`Sync` so a
/// `HostCap` is cheap to clone and the differential wrapper can grant it on either backend's host.
type GrantFn = Arc<dyn Fn(&mut Host, u64) -> i32 + Send + Sync>;

/// One grouped host-cap slot's post-binding fixups (`grant_caps`): its import index, the frozen
/// consumer→native op remap, and the requirement set (names + sigs) retained for `import.attach`.
type GroupedSlot = (usize, Arc<[u32]>, Vec<String>, Vec<FuncType>);

/// #2428 — what a [`HostCap::host_proc`]'s `make` mints a handler for, which decides how the state it
/// makes is charged.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Mint {
    /// The embedder's grant: state it chose to hand over, the grantee's from now on past any ceiling.
    Grant,
    /// A process the guest makes (a `fork()` twin, a spawned child re-granted the capability): its
    /// copy of the state is the guest's own act, charged within every limit and refused when there
    /// is no room, which fails that fork or re-grant.
    Inherit,
}

/// Thin `temen_interp::GuestMem` -> `temen_kernel::GuestMem` adapter used ONLY when a native
/// [`HostCap::cap_handler`] runs on the legacy `Backend::TreeWalk` oracle so one `CapHandler`
/// serves all backends (Invariant 15). Never constructed on `temen-runtime` (`Bytecode` / `Jit`).
struct InterpMemAsKernelMem<'a>(std::sync::Mutex<&'a mut dyn temen_interp::GuestMem>);

// SAFETY: `InterpMemAsKernelMem` is constructed on the stack strictly for the duration of one
// synchronous `CapHandler::call` invocation on the TreeWalk oracle thread, and the inner `Mutex`
// serializes all accesses to the borrowed `GuestMem`. Every `temen_interp::GuestMem` in TreeWalk
// (`Mem`, `SoleMem`, `WindowMem`, `RecordingMem`) holds only owned memory/buffers with no `!Send`
// thread-local state.
unsafe impl Send for InterpMemAsKernelMem<'_> {}
unsafe impl Sync for InterpMemAsKernelMem<'_> {}

impl temen_kernel::GuestMem for InterpMemAsKernelMem<'_> {
    fn window_size(&self) -> u64 {
        self.0
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .window_size()
    }

    fn reserved_size(&self) -> u64 {
        self.window_size()
    }

    fn page_size(&self) -> u64 {
        self.0
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .page_size()
            .max(1) as u64
    }

    fn read_bytes(&self, offset: u64, out: &mut [u8]) -> Result<(), temen_kernel::Trap> {
        let bytes = self
            .0
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .read_bytes(offset, out.len() as u64)
            .ok_or(temen_kernel::Trap::MemoryFault)?;
        out.copy_from_slice(&bytes);
        Ok(())
    }

    fn write_bytes(&self, offset: u64, src: &[u8]) -> Result<(), temen_kernel::Trap> {
        self.0
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .write_bytes(offset, src)
            .ok_or(temen_kernel::Trap::MemoryFault)
    }

    fn protect(
        &self,
        offset: u64,
        len: u64,
        prot: temen_kernel::PageProt,
    ) -> Result<(), temen_kernel::Trap> {
        let bits = match prot {
            temen_kernel::PageProt::None => 0,
            temen_kernel::PageProt::Ro => 1,
            temen_kernel::PageProt::Rw => 3,
        };
        let rc = self
            .0
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .protect(offset, len, bits);
        if rc == 0 {
            Ok(())
        } else {
            Err(temen_kernel::Trap::MemoryFault)
        }
    }

    fn grow(&self, new_size: u64) -> Result<u64, temen_kernel::Trap> {
        let prev = self.window_size();
        if new_size <= prev {
            Ok(prev)
        } else {
            Err(temen_kernel::Trap::MemoryFault)
        }
    }

    fn page_runs(&self) -> Vec<temen_kernel::PageRun> {
        Vec::new()
    }
}

fn map_kernel_trap_to_interp(t: temen_kernel::Trap) -> temen_interp::Trap {
    match t {
        temen_kernel::Trap::OutOfFuel | temen_kernel::Trap::Killed => temen_interp::Trap::OutOfFuel,
        temen_kernel::Trap::DivByZero => temen_interp::Trap::DivByZero,
        temen_kernel::Trap::IntOverflow => temen_interp::Trap::IntOverflow,
        temen_kernel::Trap::MemoryFault => temen_interp::Trap::MemoryFault,
        temen_kernel::Trap::StackOverflow => temen_interp::Trap::StackOverflow,
        temen_kernel::Trap::IndirectCallType => temen_interp::Trap::IndirectCallType,
        temen_kernel::Trap::Unreachable => temen_interp::Trap::Unreachable,
        temen_kernel::Trap::BadConversion => temen_interp::Trap::BadConversion,
        temen_kernel::Trap::CapFault => temen_interp::Trap::CapFault,
        temen_kernel::Trap::Exit(code) => temen_interp::Trap::Exit(code),
        temen_kernel::Trap::FiberFault => temen_interp::Trap::FiberFault,
        temen_kernel::Trap::ThreadFault => temen_interp::Trap::ThreadFault,
        temen_kernel::Trap::Malformed => temen_interp::Trap::Malformed,
    }
}

fn cap_handler_as_host_proc(handler: Arc<dyn temen_runtime::CapHandler>) -> HostProc {
    Box::new(
        move |op: u32,
              args: &[i64],
              out: &mut [i64],
              mem: Option<&mut dyn temen_interp::GuestMem>,
              _minter: Option<&mut dyn temen_interp::RegionMinter>| {
            let adapter = mem.map(|m| InterpMemAsKernelMem(std::sync::Mutex::new(m)));
            let mem_arg: Option<&dyn temen_kernel::GuestMem> =
                adapter.as_ref().map(|a| a as &dyn temen_kernel::GuestMem);
            match handler.call(
                temen_kernel::DomainId(0),
                temen_kernel::ContextId(0),
                0,
                cap_id::HOST_PROC,
                op,
                args,
                mem_arg,
            ) {
                temen_kernel::CapOutcome::Ready(vals) => temen_interp::put_results(out, &vals),
                temen_kernel::CapOutcome::Trap(t) => Err(map_kernel_trap_to_interp(t)),
                temen_kernel::CapOutcome::Park { .. } => Err(temen_interp::Trap::CapFault),
            }
        },
    )
}

#[derive(Clone)]
pub struct HostCap {
    type_id: u32,
    op: u32,
    grant: GrantFn,
    /// Phase-2 (IMPORTS.md): a **template-only** capability for a `rebindable` import — declares
    /// the slot's `(type_id, op)` interface but grants nothing at instantiation (the slot starts
    /// empty; the guest fills it with `import.attach`). Built by [`HostCap::template`].
    unbound: bool,
    /// §3.2 (IMPORTS.md): a **wired interface offer** — the slot binds to op `op` of a guest
    /// `impl` export instead of a host-native capability. When set, `type_id` is unused (the
    /// interface id is interned per-host at wiring) and `grant` is never called. Built by
    /// [`HostCap::offer_func`]; signature-checked structurally, fail-closed, at
    /// [`instantiate_with_imports`].
    offer: Option<OfferBinding>,
    /// §3.5 (IMPORTS.md): a **grouped host-native provider** — the slot binds a *whole
    /// interface* served by one host handle, its ops in the handle's native op order. When set,
    /// `grant` mints the handle and this shape (op names + signatures) is coverage-matched
    /// against the consumer's grouped requirement at instantiation. Built by [`HostCap::iface`].
    iface: Option<Arc<Vec<(String, temen_ir::FuncType)>>>,
    /// Stage 3b-1 native `temen-runtime` grant descriptor (populated for all built-in constructors
    /// and `temen-posix`, `None` only for opaque `HostCap::custom` / `host_proc_region`).
    pub(crate) runtime_grant: Option<runtime_bridge::RuntimeGrant>,
}

/// A host-native interface's **canonical shape**: op names and signatures in the providing
/// handle's native op order (position `i` is the handle's op `i`). What [`HostCap::iface`]
/// coverage-matches a consumer's grouped requirement against — the (trusted) embedder asserting
/// the interface a handle implements, mirroring the text `interface { name: sig, … }` form.
#[derive(Clone, Default)]
pub struct IfaceShape {
    ops: Vec<(String, temen_ir::FuncType)>,
}

impl IfaceShape {
    /// An empty shape; build it up with [`IfaceShape::op`] in the handle's op order.
    pub fn new() -> IfaceShape {
        IfaceShape::default()
    }
    /// Append op `name` with signature `sig` at the next native op index.
    pub fn op(mut self, name: impl Into<String>, sig: temen_ir::FuncType) -> IfaceShape {
        self.ops.push((name.into(), sig));
        self
    }
    /// The canonical shape of a **pre-seeded built-in interface** (IMPORTS.md §3.5), so an
    /// embedder can offer a host-native handle as a whole interface without re-declaring its op
    /// names and signatures by hand — e.g. `IfaceShape::builtin(temen_interp::cap_id::STREAM)` for a
    /// host stream. Returns `None` for a built-in that is not pre-seeded (handle-typed built-ins,
    /// `HOST_PROC`) or an unknown id.
    pub fn builtin(id: u32) -> Option<IfaceShape> {
        temen_interp::builtin_iface_shape(id).map(|ops| IfaceShape {
            ops: ops.into_iter().map(|(n, s)| (n.to_string(), s)).collect(),
        })
    }
}

/// The state a [`HostCap::offer_func`] carries: the offering module's function table and the
/// offer's per-op funcidx list (both shared, cheap to clone per host), plus which op this
/// import name selects.
#[derive(Clone)]
struct OfferBinding {
    funcs: Arc<[temen_ir::Func]>,
    /// #922 — the offering module's type section, so `wire_offer_func` can carry it into the
    /// minted offer entry (the offer's residual funcs reference interned call type indices).
    types: Arc<[temen_ir::TypeEntry]>,
    ops: Arc<[u32]>,
    op: u32,
    /// §3.2 v2: `Some` = an **instanced** offer ([`HostCap::offer_proc`]) — the provider
    /// module whose memory declaration + data segments seed a persistent provider domain,
    /// wired per host with `Host::wire_offer_proc` (each run's fresh host gets a fresh
    /// provider instance, so backends stay in differential lockstep). `None` = a v1 pure
    /// offer ([`HostCap::offer_func`]).
    provider: Option<Arc<Module>>,
    /// CALLS.md increment 7 — the instanced offer's concurrency policy (`Single` unless wired via
    /// [`HostCap::offer_proc_threaded`]); inert for a pure offer.
    policy: temen_interp::OfferPolicy,
}

/// What makes a host capability's handler and its [`CapState`](temen_interp::CapState) (#1699) at
/// a grant, handed the node of the domain it is granted to, which pays for what the guest grows its
/// state by (#2306).
type MakeHostProc = dyn Fn(&NodeRef) -> (HostProc, temen_interp::CapState) + Send + Sync;

/// #1645 — a **shared** `host_proc` slot: ONE powerbox entry serving many import slots.
///
/// [`HostCap::host_proc`] and its forkable sibling grant a fresh entry per slot, which is right for
/// an independent capability and wrong for a **personality**. A provider with real per-process
/// state must occupy exactly one entry, because two core mechanisms are *entry*-scoped while the
/// thing they configure is *domain*-scoped:
///
/// - `Host::fork_powerbox` runs the fork factory once per entry, so N entries mint N processes for
///   one twin — N fd tables, N cwds, all behind one pid;
/// - `Scheduler::wire_signal_doors` installs the domain's wake/stop/kill/**park-request** closures
///   on the *single* signal source one of those N happened to supply, so the handlers of the other
///   N-1 fire a door that writes into nobody's cell.
///
/// That is #1635: nimsem's twin got sixteen `Proc`s, its `execve` fired the **parent's** door, and
/// the parent later image-replaced itself with the command. temen-posix now dedupes by pid
/// defensively (#1644), but the premise is what this type removes.
///
/// An entry is not a capability — `(entry, op)` is. So one entry serves `read`, `write`, `fork`,
/// `execve` … through as many [`HostCap::host_proc_shared`] slots as the module declares, each
/// keeping its own op, exactly as the manifest path's published vtable does over one handle.
///
/// The slot grants on first use **per `Host`** (keyed by `Host::domain_id`, so a run's interp and
/// JIT hosts each get their own entry) and returns that handle for every later slot. Cloning is a
/// cheap `Arc` bump and shares the memo — clones of one slot are one slot.
#[derive(Clone)]
pub struct SharedHostProc {
    make: Arc<MakeHostProc>,
    fork: temen_interp::HostProcFork,
    /// `(domain_id, handle)` per `Host` this slot has been granted on. A `Vec` because the count is
    /// one or two (interp, JIT) for the life of an `Imports`, and a linear scan says so.
    granted: Arc<Mutex<Vec<(u64, i32)>>>,
    /// When constructed via [`SharedHostProc::posix`], carries the shared [`temen_posix::Posix`]
    /// so `HostCap::host_proc_shared` routes natively onto `temen-runtime`'s `PosixCapHandler` and
    /// Cranelift `TransformOpts::fork` auto-instrumentation.
    posix: Option<temen_posix::Posix>,
}

impl SharedHostProc {
    /// A slot over `make` (the provider's handler factory, each mint with its [`CapState`], #1699,
    /// and paid for by the node it is handed, #2306) and `fork` (its own fork factory — the
    /// per-process split a personality needs; see [`HostCap::host_proc_forkable`]).
    ///
    /// [`CapState`]: temen_interp::CapState
    pub fn new(
        make: impl Fn(&NodeRef) -> (temen_interp::HostProc, temen_interp::CapState)
            + Send
            + Sync
            + 'static,
        fork: temen_interp::HostProcFork,
    ) -> Self {
        Self {
            make: Arc::new(make),
            fork,
            granted: Arc::new(Mutex::new(Vec::new())),
            posix: None,
        }
    }

    /// A [`SharedHostProc`] backed by a [`temen_posix::Posix`] personality: installs signal doors,
    /// exec-remap hook, and op vtable on `Backend::TreeWalk` and routes natively onto
    /// `temen-runtime`'s `PosixCapHandler` (including Cranelift `fork()` auto-instrumentation) on
    /// `Backend::Bytecode` and `Backend::Jit`.
    pub fn posix(
        posix: &temen_posix::Posix,
        make: impl Fn() -> (temen_interp::HostProc, temen_interp::CapState) + Send + Sync + 'static,
    ) -> Self {
        Self {
            make: Arc::new(move |_| make()),
            fork: temen_posix::cap_fork_factory(posix),
            granted: Arc::new(Mutex::new(Vec::new())),
            posix: Some(posix.clone()),
        }
    }

    /// This slot's entry on `host`, granting it if this is the first slot to ask. Idempotent per
    /// host — every later caller gets the same handle. Embedders call it directly to reach the
    /// entry for something handle-shaped that is not an import binding (temen-run's nim lane
    /// publishes the personality's op vtable on it, so an exec'd image's `__px_`-linked manifest
    /// binds against this same entry).
    pub fn install(&self, host: &mut Host) -> i32 {
        let dom = host.domain_id();
        let mut g = self.granted.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((_, h)) = g.iter().find(|(d, _)| *d == dom) {
            return *h;
        }
        if let Some(ref p) = self.posix {
            p.bind(&host.own_node());
        }
        let (f, state) = (self.make)(&host.own_node());
        let handle = host.grant_host_proc(
            HostProcGrant::new(ProcHandler::Sync(f), state).forkable(Arc::clone(&self.fork)),
        );
        if let Some(ref p) = self.posix {
            let (door, armed) = temen_posix::cap_signal_source(p);
            host.set_signal_source(door, armed);
            host.push_exec_remap_hook(temen_posix::cap_exec_remap_hook(p));
            let (names, sigs) = temen_posix::cap_vtable();
            host.set_host_proc_vtable(handle, names, sigs);
            p.grant_registered_modules(host);
        }
        g.push((dom, handle));
        handle
    }
}

impl HostCap {
    /// **Install this host-native capability into `host`** and return its handle — the same grant
    /// [`Instance::run_with_caps`] applies for an `extra_caps` entry, exposed so a caller wiring a §14
    /// op-13 spawn by hand can hold an embedder cap's handle (to re-grant it into a child via the spawn's
    /// grant list — e.g. handing a phase child the `exec` cap it needs to spawn its own grandchildren).
    /// `win` is the granting domain's window size (used by window-relative grants). Only meaningful for
    /// caps that actually grant a host handle — an `offer`/`template`/`iface` cap binds at
    /// [`instantiate_with_imports`], not here, so `install` on one returns whatever its (unused) `grant`
    /// yields; use it for `stdout`/`exit`/`host_proc`/`domain_exec`-shaped caps.
    pub fn install(&self, host: &mut Host, win: u64) -> i32 {
        (self.grant)(host, win)
    }

    /// A `Stream` write endpoint (stdout): `write(buf, len)` is op 1.
    pub fn stdout() -> HostCap {
        HostCap {
            type_id: cap_id::STREAM,
            op: 1,
            grant: Arc::new(|h, _| h.grant_stream(StreamRole::Out)),
            unbound: false,
            offer: None,
            iface: None,
            runtime_grant: Some(runtime_bridge::RuntimeGrant::Std {
                type_id: cap_id::STREAM,
                inner_handle: temen_runtime::std_caps::STD_HANDLE_STDOUT,
                op: 1,
            }),
        }
    }
    /// A `Stream` read endpoint (stdin): `read(buf, len)` is op 0.
    pub fn stdin() -> HostCap {
        HostCap {
            type_id: cap_id::STREAM,
            op: 0,
            grant: Arc::new(|h, _| h.grant_stream(StreamRole::In)),
            unbound: false,
            offer: None,
            iface: None,
            runtime_grant: Some(runtime_bridge::RuntimeGrant::Std {
                type_id: cap_id::STREAM,
                inner_handle: temen_runtime::std_caps::STD_HANDLE_STDIN,
                op: 0,
            }),
        }
    }
    /// The `Exit` lifecycle capability: `exit(code)` (op 0, noreturn).
    pub fn exit() -> HostCap {
        HostCap {
            type_id: cap_id::EXIT,
            op: 0,
            grant: Arc::new(|h, _| h.grant_exit()),
            unbound: false,
            offer: None,
            iface: None,
            runtime_grant: Some(runtime_bridge::RuntimeGrant::Std {
                type_id: cap_id::EXIT,
                inner_handle: temen_runtime::std_caps::STD_HANDLE_EXIT,
                op: 0,
            }),
        }
    }
    /// The `Clock` capability: `now(clock_id) -> i64` (op 0).
    pub fn clock() -> HostCap {
        HostCap {
            type_id: cap_id::CLOCK,
            op: 0,
            grant: Arc::new(|h, _| h.grant_clock()),
            unbound: false,
            offer: None,
            iface: None,
            runtime_grant: Some(runtime_bridge::RuntimeGrant::Std {
                type_id: cap_id::CLOCK,
                inner_handle: temen_runtime::std_caps::STD_HANDLE_CLOCK,
                op: 0,
            }),
        }
    }
    /// Whole-window memory authority (an `AddressSpace` over the full window — CONSOLIDATION §4):
    /// `vm_map`/`vm_unmap`/`vm_protect`/`vm_page_size` are ops 0/1/2/3 on the guest window. `op`
    /// selects which — so `HostCap::memory(0)` binds a `vm_map` import and `HostCap::memory(3)` a
    /// `vm_page_size` import. Granting it twice (once per name) is fine: the capability acts on the
    /// single shared window, not per-handle state, so both handles see the same growth. This is the
    /// name-keyed ([`instantiate_with_imports`]) counterpart to the fixed powerbox's one whole-window
    /// grant serving all four names by `(type_id, op)`.
    pub fn memory(op: u32) -> HostCap {
        HostCap {
            type_id: cap_id::ADDRESS_SPACE,
            op,
            grant: Arc::new(|h, _| h.grant_memory()),
            unbound: false,
            offer: None,
            iface: None,
            runtime_grant: Some(runtime_bridge::RuntimeGrant::AddressSpace { op }),
        }
    }

    /// Bounded `AddressSpace` capability over `[0, win)` (the module's declared window size).
    pub fn address_space(op: u32) -> HostCap {
        HostCap {
            type_id: cap_id::ADDRESS_SPACE,
            op,
            grant: Arc::new(|h, win| h.grant_address_space(0, win)),
            unbound: false,
            offer: None,
            iface: None,
            runtime_grant: Some(runtime_bridge::RuntimeGrant::AddressSpaceWindow { op }),
        }
    }

    /// The §14 `Instantiator` capability (`spawn_detached`, `join`, `grant`, etc.).
    pub fn instantiator() -> HostCap {
        HostCap {
            type_id: cap_id::INSTANTIATOR,
            op: 0,
            grant: Arc::new(|h, _| h.grant_instantiator()),
            unbound: false,
            offer: None,
            iface: None,
            runtime_grant: Some(runtime_bridge::RuntimeGrant::Instantiator),
        }
    }

    /// The §14 / `execve` `ModuleLoader` capability (`from_bytes` -> `Module` handle).
    pub fn module_loader() -> HostCap {
        HostCap {
            type_id: cap_id::MODULE_LOADER,
            op: 0,
            grant: Arc::new(|h, _| grant_module_loader(h)),
            unbound: false,
            offer: None,
            iface: None,
            runtime_grant: Some(runtime_bridge::RuntimeGrant::ModuleLoader),
        }
    }

    /// A pre-verified `Module` capability (`cap_id::MODULE`) usable as a §14 child image or
    /// `exec_module` target.
    pub fn module(module: Arc<Module>) -> HostCap {
        let m_legacy = Arc::clone(&module);
        HostCap {
            type_id: cap_id::MODULE,
            op: 0,
            grant: Arc::new(move |h, _| h.grant_module(&m_legacy)),
            unbound: false,
            offer: None,
            iface: None,
            runtime_grant: Some(runtime_bridge::RuntimeGrant::Module(module)),
        }
    }

    /// A **host-defined** capability implemented directly as a `temen-runtime` [`CapHandler`]
    /// using `temen_kernel::GuestMem` — runs natively on `temen-runtime` (`Bytecode` and `Jit`)
    /// with zero `ExternalProcAdapter` or `temen_interp::HostProc` indirection.
    ///
    /// Also provides a thin `temen_interp::GuestMem` -> `temen_kernel::GuestMem` bridge so
    /// `Backend::TreeWalk` oracle differential runs execute the exact same handler (Invariant 15).
    pub fn cap_handler(
        op: u32,
        make: impl Fn() -> Arc<dyn temen_runtime::CapHandler> + Send + Sync + 'static,
    ) -> HostCap {
        let make = Arc::new(make);
        let rt_make = Arc::clone(&make);
        HostCap {
            type_id: cap_id::HOST_PROC,
            op,
            grant: Arc::new(move |h, _| {
                let fork: temen_interp::HostProcFork = Arc::new({
                    let make = Arc::clone(&make);
                    move |_pid| {
                        let proc_fn = cap_handler_as_host_proc(make());
                        Some(temen_interp::ForkedProc::shared(
                            ProcHandler::Sync(proc_fn),
                            temen_interp::CapState::Uncaptured,
                        ))
                    }
                });
                let proc_fn = cap_handler_as_host_proc(make());
                h.grant_host_proc(
                    HostProcGrant::new(
                        ProcHandler::Sync(proc_fn),
                        temen_interp::CapState::Uncaptured,
                    )
                    .forkable(fork),
                )
            }),
            unbound: false,
            offer: None,
            iface: None,
            runtime_grant: Some(runtime_bridge::RuntimeGrant::CapHandler {
                op,
                make: rt_make,
                shared_key: None,
            }),
        }
    }

    /// Attach a native `temen-runtime` [`CapHandler`] factory to an existing [`HostCap`] so
    /// `Bytecode`/`Jit` runs dispatch directly through `CapRouter` with zero `ExternalProcAdapter`
    /// while legacy `TreeWalk` / `Host` installs retain their payer-charged `HostProc`.
    pub(crate) fn with_runtime_cap_handler(
        mut self,
        op: u32,
        make: impl Fn() -> Arc<dyn temen_runtime::CapHandler> + Send + Sync + 'static,
    ) -> HostCap {
        self.runtime_grant = Some(runtime_bridge::RuntimeGrant::CapHandler {
            op,
            make: Arc::new(make),
            shared_key: None,
        });
        self
    }

    /// A **host-defined** capability (iface [`cap_id::HOST_PROC`]) — arbitrary semantics behind a named
    /// import, the wasm-like escape hatch. `op` is the operation this name selects; `make` builds a
    /// fresh handler per host (called once per backend, so it must be re-buildable). The handler is
    /// `(op, args, guest_mem) -> result slots | Trap`. Each mint comes with the provider's
    /// [`CapState`](temen_interp::CapState) for it (#1699): the handler's host-side state, stated
    /// where the handler is made. `make` is handed the node of the domain the capability is granted
    /// to (#2306), which pays for the host memory a guest grows that state by
    /// ([`temen_interp::HostCharge`]), and what it mints for ([`Mint`]): `None` refuses an
    /// [`Mint::Inherit`] with no room for its state, and is never returned for a [`Mint::Grant`].
    pub fn host_proc(
        op: u32,
        make: impl Fn(&NodeRef, Mint) -> Option<(HostProc, temen_interp::CapState)>
            + Send
            + Sync
            + 'static,
    ) -> HostCap {
        let make = Arc::new(make);
        let rt_make = Arc::clone(&make);
        HostCap {
            type_id: cap_id::HOST_PROC,
            op,
            grant: Arc::new(move |h, _| {
                // FORK.md PR 5 / #863: with no provider-supplied fork factory, `make` doubles as a
                // shared-state one — a `fork()` twin re-mints a fresh closure over the SAME provider
                // state (`ForkedProc::shared`), the right default for an arbitrary host cap whose
                // state the runtime cannot split. A personality with real per-process state supplies
                // its own factory via [`HostCap::host_proc_forkable`] (e.g. `posix_cap`). What a twin
                // mints is paid for by the grantee, as a child's re-grant is (#2306), within its
                // limits (#2428).
                let payer = h.own_node();
                let fork: temen_interp::HostProcFork = Arc::new({
                    let (make, payer) = (Arc::clone(&make), payer.clone());
                    move |_pid| {
                        let (h, state) = make(&payer, Mint::Inherit)?;
                        Some(temen_interp::ForkedProc::shared(
                            ProcHandler::Sync(h),
                            state,
                        ))
                    }
                });
                let (f, state) = make(&payer, Mint::Grant).expect("a grant always mints");
                h.grant_host_proc(HostProcGrant::new(ProcHandler::Sync(f), state).forkable(fork))
            }),
            unbound: false,
            offer: None,
            iface: None,
            runtime_grant: Some(runtime_bridge::RuntimeGrant::ExternalProc {
                op,
                make: Arc::new(move || {
                    let node = Host::new().own_node();
                    rt_make(&node, Mint::Grant).expect("a grant always mints").0
                }),
                shared_key: None,
            }),
        }
    }

    /// [`HostCap::host_proc`] with a **provider-supplied fork factory** (#863): the factory decides
    /// what a `fork()` twin inherits — temen-posix's clones the per-process side (own fd table / cwd /
    /// env / signal state) and shares the world, real POSIX fork semantics. A twin's powerbox
    /// re-mints through this factory (`Host::fork_powerbox`).
    pub fn host_proc_forkable(
        op: u32,
        make: impl Fn(&NodeRef) -> (HostProc, temen_interp::CapState) + Send + Sync + 'static,
        fork: temen_interp::HostProcFork,
    ) -> HostCap {
        let make = Arc::new(make);
        let rt_make = Arc::clone(&make);
        HostCap {
            type_id: cap_id::HOST_PROC,
            op,
            grant: Arc::new(move |h, _| {
                let (f, state) = make(&h.own_node());
                h.grant_host_proc(
                    HostProcGrant::new(ProcHandler::Sync(f), state).forkable(Arc::clone(&fork)),
                )
            }),
            unbound: false,
            offer: None,
            iface: None,
            runtime_grant: Some(runtime_bridge::RuntimeGrant::ExternalProc {
                op,
                make: Arc::new(move || {
                    let node = Host::new().own_node();
                    rt_make(&node).0
                }),
                shared_key: None,
            }),
        }
    }
    /// #1645 — a [`HostCap`] over a [`SharedHostProc`]: this slot's **one** powerbox entry, at `op`.
    /// See [`SharedHostProc`] for why a personality wants one entry rather than one per import.
    pub fn host_proc_shared(op: u32, slot: &SharedHostProc) -> HostCap {
        let slot = slot.clone();
        let shared_key = Arc::as_ptr(&slot.granted) as usize;
        let rt_make = Arc::clone(&slot.make);
        let runtime_grant = if let Some(ref posix) = slot.posix {
            Some(runtime_bridge::RuntimeGrant::PosixOp {
                posix: posix.clone(),
                op,
            })
        } else {
            Some(runtime_bridge::RuntimeGrant::ExternalProc {
                op,
                make: Arc::new(move || {
                    let node = Host::new().own_node();
                    rt_make(&node).0
                }),
                shared_key: Some(shared_key),
            })
        };
        HostCap {
            type_id: cap_id::HOST_PROC,
            op,
            grant: Arc::new(move |h, _| slot.install(h)),
            unbound: false,
            offer: None,
            iface: None,
            runtime_grant,
        }
    }

    /// An **mmap-capable** host-defined capability (§4b): like [`host_proc`](HostCap::host_proc) but the
    /// handler is registered as [`temen_interp::ProcHandler::Minting`], so it is also handed a
    /// [`temen_interp::RegionMinter`] and can mint a file-backed `SharedRegion` to hand the guest for
    /// zero-copy aliasing. Resolves under the same [`cap_id::HOST_PROC`], so the guest reaches it exactly
    /// like a plain `host_proc`.
    pub fn host_proc_region(
        op: u32,
        make: impl Fn(&NodeRef) -> (temen_interp::HostProc, temen_interp::CapState)
            + Send
            + Sync
            + 'static,
    ) -> HostCap {
        HostCap {
            type_id: cap_id::HOST_PROC,
            op,
            grant: Arc::new(move |h, _| {
                let (f, state) = make(&h.own_node());
                h.grant_host_proc(HostProcGrant::new(ProcHandler::Minting(f), state))
            }),
            unbound: false,
            offer: None,
            iface: None,
            runtime_grant: None,
        }
    }
    /// A fully custom binding: an explicit `(type_id, op)` and a re-grantable grant action. The escape
    /// hatch for any capability the named constructors don't cover (e.g. `Memory`, `AddressSpace`).
    pub fn custom(
        type_id: u32,
        op: u32,
        grant: impl Fn(&mut Host, u64) -> i32 + Send + Sync + 'static,
    ) -> HostCap {
        HostCap {
            type_id,
            op,
            grant: Arc::new(grant),
            unbound: false,
            offer: None,
            iface: None,
            runtime_grant: None,
        }
    }

    /// PROCESS.md §5 — a **3-dimension `Budget`** (`fuel`, `mem`, `tasks`; `None` = unbounded on
    /// this node) routed natively on `temen-runtime` (`GrantKind::BudgetLimits`) and `TreeWalk`.
    pub fn budget(fuel: Option<u64>, mem: Option<u64>, tasks: Option<u64>) -> HostCap {
        HostCap {
            type_id: cap_id::BUDGET,
            op: 0,
            grant: Arc::new(move |h, _| {
                h.grant_budget(
                    fuel.map_or(-1, |v| v as i64),
                    mem.map_or(-1, |v| v as i64),
                    tasks.map_or(-1, |v| v as i64),
                )
            }),
            unbound: false,
            offer: None,
            iface: None,
            runtime_grant: Some(runtime_bridge::RuntimeGrant::Budget { fuel, mem, tasks }),
        }
    }

    /// PROCESS.md §5 — a **detached-spawn `Budget`** with a `mem` byte quota (#1289 R2: minting a
    /// detached window is not a separate authority — it spends `Budget.mem`; the standalone
    /// `WindowMinter` retired). Convenience wrapper around [`HostCap::budget`].
    pub fn detached_budget(mem: u64) -> HostCap {
        HostCap::budget(None, Some(mem), None)
    }

    /// DESIGN.md §22 — native `Jit` capability grant (`table_log2` dispatch-table reservation and
    /// `(max_units, max_bytes)` quota) routed natively on `temen-runtime` (`GrantKind::Jit`) and
    /// `TreeWalk` (`grant_jit` + `set_jit_quota`).
    pub fn jit(module: Arc<Module>, table_log2: u8, max_units: u32, max_bytes: u64) -> HostCap {
        HostCap {
            type_id: cap_id::JIT,
            op: 0,
            grant: Arc::new(move |h, _| {
                let handle = grant_jit(h, &module, table_log2);
                h.set_jit_quota(max_units, max_bytes);
                handle
            }),
            unbound: false,
            offer: None,
            iface: None,
            runtime_grant: Some(runtime_bridge::RuntimeGrant::Jit {
                table_log2,
                max_units,
                max_bytes,
            }),
        }
    }

    /// §3.2 (IMPORTS.md): bind an import slot to **op `op` of a guest interface offer** — a
    /// named `impl` export of `provider` (`export "<offer>" impl <funcidx>...`). The wiring is
    /// the authority-moving act: at instantiation the offer is wired into the instance's table
    /// (`Host::wire_offer_func` — the interface id is interned per-host from the ops' derived
    /// signatures) and the slot binds to `(interned id, op, handle)` after a structural,
    /// fail-closed signature check against the import's declaration
    /// ([`instantiate_with_imports`] refuses a mismatch).
    ///
    /// v1 executes a wired op as a **pure dispatch** (see `temen_interp::Binding::Offer`):
    /// the impl computes over its arguments alone — no window, no capabilities.
    ///
    /// `None` if `provider` has no offer named `offer` or `op` is outside its op list.
    pub fn offer_func(provider: &Module, offer: &str, op: u32) -> Option<HostCap> {
        let export_idx = provider.impl_exports.iter().position(|e| e.name == offer)? as u32;
        let e = &provider.impl_exports[export_idx as usize];
        if op as usize >= e.ops.len() {
            return None;
        }
        Some(HostCap {
            type_id: 0, // unused: the real interface id is interned per-host at wiring
            op,
            grant: Arc::new(|_, _| -1), // never called for an offer binding
            unbound: false,
            offer: Some(OfferBinding {
                funcs: provider.funcs.clone().into(),
                types: provider.types.clone().into(),
                ops: e.ops.clone().into(),
                op,
                provider: None,
                policy: temen_interp::OfferPolicy::Single, // inert: pure offers race nothing
            }),
            iface: None,
            runtime_grant: Some(runtime_bridge::RuntimeGrant::PureOffer {
                provider: Arc::new(provider.clone()),
                export_idx,
                op,
            }),
        })
    }

    /// §3.2 v2 (IMPORTS.md): like [`HostCap::offer_func`], but **instanced** — the offer gets a
    /// persistent provider domain (a window seeded from `provider`'s memory declaration + data
    /// segments, plus its own powerbox), so ops keep exporter-domain state across calls within a
    /// run. Each run's fresh host wires a fresh instance from the same initial image, so the
    /// three backends stay in differential lockstep.
    ///
    /// `None` if `provider` has no offer named `offer` or `op` is outside its op list.
    /// The instance's concurrency policy is the provider module's **own declaration** (CALLS.md
    /// 7.4: the `threaded` keyword on its offer export — §10.1, policy is the provider's to
    /// declare); an undeclared offer is `Single`.
    pub fn offer_proc(provider: &Module, offer: &str, op: u32) -> Option<HostCap> {
        Self::offer_proc_with_policy(provider, offer, op, None)
    }

    /// CALLS.md increment 7 — like [`HostCap::offer_proc`] but the wirer **forces** the
    /// **`Threaded`** policy regardless of the module's declaration: no admission gate,
    /// concurrent handler animations over the shared provider world, provider-owned
    /// synchronization (§12). (The declaration-driven route is plain [`HostCap::offer_proc`]
    /// over a module that says `threaded` itself.)
    pub fn offer_proc_threaded(provider: &Module, offer: &str, op: u32) -> Option<HostCap> {
        Self::offer_proc_with_policy(
            provider,
            offer,
            op,
            Some(temen_interp::OfferPolicy::Threaded),
        )
    }

    fn offer_proc_with_policy(
        provider: &Module,
        offer: &str,
        op: u32,
        force: Option<temen_interp::OfferPolicy>,
    ) -> Option<HostCap> {
        let export_idx = provider.impl_exports.iter().position(|e| e.name == offer)? as u32;
        let e = &provider.impl_exports[export_idx as usize];
        if op as usize >= e.ops.len() {
            return None;
        }
        let policy = force.unwrap_or(if e.threaded {
            temen_interp::OfferPolicy::Threaded
        } else {
            temen_interp::OfferPolicy::Single
        });
        let rt_policy = force.map(|p| match p {
            temen_interp::OfferPolicy::Single => temen_runtime::OfferPolicy::Single,
            temen_interp::OfferPolicy::Threaded => temen_runtime::OfferPolicy::Threaded,
        });
        let prov_arc = Arc::new(provider.clone());
        Some(HostCap {
            type_id: 0, // unused: the real interface id is interned per-host at wiring
            op,
            grant: Arc::new(|_, _| -1), // never called for an offer binding
            unbound: false,
            offer: Some(OfferBinding {
                funcs: provider.funcs.clone().into(),
                types: provider.types.clone().into(),
                ops: e.ops.clone().into(),
                op,
                provider: Some(Arc::clone(&prov_arc)),
                policy,
            }),
            iface: None,
            runtime_grant: Some(runtime_bridge::RuntimeGrant::AnimatedOffer {
                provider: prov_arc,
                export_idx,
                op,
                policy: rt_policy,
            }),
        })
    }

    /// §3.5 (IMPORTS.md): a **grouped host-native provider** — bind a consumer's whole-interface
    /// import to one host handle implementing `shape` (op names + signatures in the handle's
    /// native op order). `grant` mints the handle each run (its runtime `type_id` is read back
    /// for the binding); at instantiation the consumer's grouped requirement is coverage-matched
    /// against `shape` — name-keyed, signature-equal, **subset allowed** (a consumer needing only
    /// `{read, len}` binds a four-op provider), extra provider ops ignored — and the frozen op
    /// remap makes `call.import slot.op` dispatch the right native op. This is the host-side
    /// mirror of a guest offer: `HostCap::offer_proc` wires a guest module as the provider,
    /// `HostCap::iface` wires a host-native handle.
    pub fn iface(
        shape: &IfaceShape,
        grant: impl Fn(&mut Host, u64) -> i32 + Send + Sync + 'static,
    ) -> HostCap {
        let grant: GrantFn = Arc::new(grant);
        let ops = Arc::new(shape.ops.clone());
        HostCap {
            type_id: 0, // the real interface id is the granted handle's, read back at wiring
            op: 0,
            grant: Arc::clone(&grant),
            unbound: false,
            offer: None,
            iface: Some(Arc::clone(&ops)),
            runtime_grant: Some(runtime_bridge::RuntimeGrant::Iface { shape: ops, grant }),
        }
    }

    /// Phase-2 (IMPORTS.md): a **template-only** binding for a `rebindable` import — the slot's
    /// declared interface `(type_id, op)` with **no** initial grant. The slot starts empty
    /// (`call.import` traps until the guest `import.attach`es a held capability of `type_id`).
    pub fn template(type_id: u32, op: u32) -> HostCap {
        HostCap {
            type_id,
            op,
            // Never called (grant_caps skips template caps); inert if a future path slips.
            grant: Arc::new(|_, _| -1),
            unbound: true,
            offer: None,
            iface: None,
            runtime_grant: Some(runtime_bridge::RuntimeGrant::Template { type_id, op }),
        }
    }
}

/// A name → [`HostCap`] registry: the capabilities a host offers a module's imports, matched **by
/// name** at [`instantiate_with_imports`] (wasm-style linking — arbitrary names, interfaces, and
/// counts). The fixed §3e powerbox is just one preset over this mechanism (see [`instantiate`]).
#[derive(Default, Clone)]
pub struct Imports {
    map: HashMap<String, HostCap>,
}

impl Imports {
    pub fn new() -> Imports {
        Imports::default()
    }
    /// Offer `cap` under `name`. Builder-style; last write wins.
    pub fn provide(mut self, name: impl Into<String>, cap: HostCap) -> Imports {
        self.map.insert(name.into(), cap);
        self
    }

    /// Offer a **module** of named bindings backed by **one shared instance** — the wasm two-level
    /// import: a wasm `(import "fs" "open" …)` arrives (via `temen-wasm`'s `"{module}.{name}"`
    /// encoding) as the import `"fs.open"`, and *every* field of a module must reach the same
    /// provider instance, exactly as wasm instantiation supplies one instance per imported module.
    ///
    /// Each `(field, op)` is registered as `"{module}.{field}"`, pinned to `cap`'s interface with
    /// that `op`. The provider is granted **once per host**: the first member granted (in import
    /// order) runs `cap`'s grant and registers the handle under the bare module name in the §7
    /// capability-name directory (F7); its siblings resolve that name instead of granting anew, so
    /// all members share one handle — and one state — per run. (Without this, N `provide` calls of
    /// N `HostCap::host_proc`s would mint N independent closures — N filesystems.) Bonus symmetry:
    /// the guest can also `self.resolve("{module}")` for the shared handle at runtime.
    pub fn provide_module(mut self, module: &str, cap: HostCap, fields: &[(&str, u32)]) -> Imports {
        let shared_token = Arc::new(());
        let shared_key = Arc::as_ptr(&shared_token) as usize;
        for &(field, op) in fields {
            let provider = cap.clone();
            let module_name = module.to_string();
            let keep_token = Arc::clone(&shared_token);
            let runtime_grant = match &cap.runtime_grant {
                Some(runtime_bridge::RuntimeGrant::ExternalProc { make, .. }) => {
                    let make = Arc::clone(make);
                    Some(runtime_bridge::RuntimeGrant::ExternalProc {
                        op,
                        make: Arc::new(move || {
                            let _ = &keep_token;
                            (make)()
                        }),
                        shared_key: Some(shared_key),
                    })
                }
                _ => None,
            };
            self.map.insert(
                format!("{module}.{field}"),
                HostCap {
                    type_id: cap.type_id,
                    op,
                    unbound: false,
                    offer: None,
                    iface: None,
                    grant: Arc::new(move |h, win| match h.resolve_cap_name(&module_name) {
                        Some(handle) => handle,
                        None => {
                            let handle = (provider.grant)(h, win);
                            h.register_cap_name(&module_name, handle);
                            handle
                        }
                    }),
                    runtime_grant,
                },
            );
        }
        self
    }
}

/// The name-bound capability set captured at [`instantiate_with_imports`]: the registry plus the
/// module's import order (binding-table slot `i` ↔ import `i`), so the installed bindings match
/// the manifest's declaration order.
struct NamedBinding {
    imports: Imports,
    order: Vec<String>,
}

/// A resolved, verified program ready to run on **both** backends — the easy "instantiate &amp; run"
/// default over a frontend's IR (built by [`instantiate`] / [`instantiate_with_imports`]). This is the
/// [`run_powerbox`] / `run_c_full` experience **decoupled from any C frontend**: hand it a module whose
/// function 0 is a powerbox `_start` (a paramless exported entry over an import manifest) and
/// [`Instance::call`] grants the capabilities, runs the entry on the interpreter *and* the JIT under
/// identical capabilities, asserts they agree (interp == jit), and returns the captured output.
///
/// The handle / object-capability model remains the escape hatch: for a fully custom setup, grant on a
/// [`temen_interp::Host`] yourself and call [`temen_interp::run_with_host`] /
/// [`temen_jit::compile_and_run_with_host`] directly. This wrapper is the default for the common case.
pub struct Instance {
    /// Shared with each run's host, which runs it as its own (`Host::set_self_module`), and kept by
    /// the bytecode engine for the functions it has still to compile (#2764). A run copies it only
    /// to resize its window.
    module: Arc<Module>,
    // `Some` when built via `instantiate_with_imports` (name-bound capabilities); `None` for the fixed
    // powerbox preset (`instantiate`).
    binding: Option<NamedBinding>,
    // `Some` when this instance opted into memory-access hooks ([`Instance::with_mem_hooks`]): the
    // module has been instrumented and every run must grant the hook capability first.
    hooks: Option<MemHooks>,
}

// The access vocabulary (`MemEvent`) lives in `temen-interp` — it is shared with the debug-session
// access sink (`bytecode::AccessSinkFn`), and a differential pins the two streams equal — and is
// re-exported here unchanged as the [`Instance::with_mem_hooks`] handler's event type.
pub use temen_interp::MemEvent;

/// A per-host memory-hook handler: observe each [`MemEvent`]; return `Err(Trap)` to veto — the run
/// aborts with that trap, with ordinary backend-identical cap-trap semantics.
pub use temen_interp::Trap as MemHookTrap;
pub type MemHookFn = Box<dyn FnMut(MemEvent) -> Result<(), Trap> + Send>;

/// The hook binding a hooked [`Instance`] carries: a re-buildable handler factory (called once per
/// host — [`Instance::run_diff`] grants two hosts that must agree) plus the capability handle the
/// instrumented code baked in as a constant.
#[derive(Clone)]
struct MemHooks {
    make: Arc<dyn Fn() -> MemHookFn + Send + Sync>,
    handle: i32,
    stats: MemHookStats,
}

/// Decode a hook `call.cap` (`op` = event kind, `args` per `temen_opt::instrument::mem_hook_op`)
/// into its [`MemEvent`]. `None` is malformed — unreachable from a module the pass produced.
fn decode_mem_event(op: u32, args: &[i64]) -> Option<MemEvent> {
    use temen_opt::instrument::mem_hook_op as k;
    let addr = |i: usize| args.get(i).copied().map(|v| v as u64);
    Some(match (op, args.len()) {
        (k::LOAD, 2) => MemEvent::Load {
            addr: addr(0)?,
            width: args[1] as u32,
        },
        (k::STORE, 2) => MemEvent::Store {
            addr: addr(0)?,
            width: args[1] as u32,
        },
        (k::ATOMIC_LOAD, 2) => MemEvent::AtomicLoad {
            addr: addr(0)?,
            width: args[1] as u32,
        },
        (k::ATOMIC_STORE, 2) => MemEvent::AtomicStore {
            addr: addr(0)?,
            width: args[1] as u32,
        },
        (k::ATOMIC_RMW, 2) => MemEvent::AtomicRmw {
            addr: addr(0)?,
            width: args[1] as u32,
        },
        (k::ATOMIC_CMPXCHG, 2) => MemEvent::AtomicCmpxchg {
            addr: addr(0)?,
            width: args[1] as u32,
        },
        (k::COPY, 3) => MemEvent::Copy {
            dst: addr(0)?,
            src: addr(1)?,
            len: addr(2)?,
        },
        (k::FILL, 2) => MemEvent::Fill {
            dst: addr(0)?,
            len: addr(1)?,
        },
        _ => return None,
    })
}

/// §2.1 fail-closed instantiation check for a manifest (named-powerbox) module: every `required`
/// import must bind on the fixed powerbox ([`grant_powerbox_prefix`], which grants every row of the
/// reference policy, [`default_cap_resolver`]), through the one binder's rule
/// ([`temen_interp::powerbox_manifest_bindings`]). An unknown name, a dynamic-only interface (e.g.
/// `SharedRegion`, whose objects are runtime-minted), or an import not shaped like its capability's
/// op refuses to start the module — the `ImportError::Unresolved` semantics IMPORTS.md §2.1 keeps.
fn validate_powerbox_manifest(module: &Module) -> Result<(), String> {
    let granted = temen_ir::PowerboxHandles {
        jit: Some(0),
        stderr: Some(0),
        ..temen_ir::PowerboxHandles::prefix([0; 5])
    };
    let grant = temen_interp::powerbox_grant(&granted, &[]);
    match temen_interp::powerbox_manifest_bindings(&module.imports, &module.types, &grant) {
        Ok(_) => Ok(()),
        Err(refusals) => {
            let why: Vec<String> = refusals.iter().map(ToString::to_string).collect();
            Err(format!("refused to start: {}", why.join("; ")))
        }
    }
}

/// Verify `module` (the escape-freedom gate, §2a) and build an [`Instance`] over its manifest: a
/// **powerbox entry** (paramless exported `_start`) keeps its imports — `grant_caps` binds each
/// slot at run (`default_cap_resolver` name → `(type_id, op)`, handle by interface) and
/// `call.import` dispatches through the bindings, the module bytes never rewritten (IMPORTS.md
/// phase 4: instantiation never rewrites). Entry points are reached by name through the module's
/// first-class [`temen_ir::Module::exports`] table.
///
/// Returns an `Err` (fail-closed) if the module declares imports without the powerbox entry
/// shape, a required import fails [`validate_powerbox_manifest`], or verification fails — exactly
/// the gates a frontend's output must pass before it can run.
pub fn instantiate(module: Module) -> Result<Instance, String> {
    if is_named_powerbox_entry(&module) {
        validate_powerbox_manifest(&module)?;
    } else if !module.imports.is_empty() {
        // Phase 4 (IMPORTS.md §2.5): instantiation never rewrites. A module that declares imports
        // must carry the powerbox entry shape (paramless exported `_start`) so its slots can bind.
        return Err(
            "module declares imports but has no powerbox entry (paramless exported `_start`) — \
             the runtime binds manifest slots, it does not rewrite (IMPORTS.md phase 4)"
                .into(),
        );
    }
    temen_verify::verify_module(&module)
        .map_err(|e| format!("verify failed (fail-closed): {e:?}"))?;
    Ok(Instance {
        module: Arc::new(module),
        binding: None,
        hooks: None,
    })
}

/// Instantiate `module` against a **name-keyed capability registry** (`imports`), wasm-style: each
/// `call.sym "<name>"` is matched by name to a [`HostCap`] and — at [`Instance::call`] — the
/// slot bindings are installed in import order (slot `i` ↔ import `i`). This is decision #2's
/// *dynamic, name-based* binding: arbitrary names, interfaces, and counts, with the fixed §3e
/// powerbox ([`instantiate`]) just one preset over the same machinery.
///
/// Fails closed if an imported name has no binding in `imports`, an import names an interface the
/// slot dispatch cannot serve (use dynamic mode — `call.cap` on a live handle, IMPORTS.md §2.2),
/// or the module fails verification.
pub fn instantiate_with_imports(module: Module, imports: Imports) -> Result<Instance, String> {
    // Capture the import order. Slot i ↔ import i (the powerbox-prefix layout, IMPORTS.md §2.1).
    let order: Vec<String> = module.imports.iter().map(|i| i.name.clone()).collect();
    // Every name must be bound in the registry — fail-closed before anything else (no silent no-op).
    for name in &order {
        if !imports.map.contains_key(name) {
            return Err(format!(
                "unbound capability import `{name}` (no binding in the host registry)"
            ));
        }
    }
    // Phase-2 mode checks (IMPORTS.md §2.1): a `required` import must have a real grant (a
    // template-only cap can never satisfy fail-closed instantiation), and `rebindable` imports
    // only exist on the no-rewrite path (the legacy rewrite has no binding table to attach into).
    for (i, name) in order.iter().enumerate() {
        if module.imports[i].mode == temen_ir::ImportMode::Required && imports.map[name].unbound {
            return Err(format!(
                "required import `{name}` bound to a template-only capability \
                 (templates serve rebindable slots — IMPORTS.md phase 2)"
            ));
        }
    }
    // Phase 4 (IMPORTS.md §2.5): the module's bytes are never rewritten — every import must bind
    // to an interface the slot dispatch serves. An executor-dispatch interface (`Instantiator`,
    // …) is a dynamic-mode capability: dispatch on the interface handle at the call
    // site (§2.2/§2.3), not through a manifest slot. A §3.2 offer binding is exempt: it is
    // served by the generic dispatch under its per-host interned id.
    if let Some(name) = order.iter().find(|n| {
        let cap = &imports.map[n.as_str()];
        cap.offer.is_none() && cap.iface.is_none() && !generic_dispatch_iface(cap.type_id)
    }) {
        return Err(format!(
            "capability import `{name}` names an interface the slot dispatch cannot serve — use \
             dynamic mode (`call.cap` on a live handle, IMPORTS.md §2.2)"
        ));
    }
    // §3.5 grouped host-native providers: the consumer's grouped requirement must be **covered**
    // by the provided shape — name-keyed, signature-equal, subset allowed (extra provider ops
    // ignored). Checked here (host-independently, fail-closed) so `grant_caps` wires under a
    // validated invariant; the actual op remap is recomputed there once the handle is granted.
    for (i, name) in order.iter().enumerate() {
        let Some(shape) = &imports.map[name.as_str()].iface else {
            continue;
        };
        let req = module.import_named_ops(i as u32).ok_or_else(|| {
            format!("grouped import `{name}` has a malformed type-section reference")
        })?;
        let (rn, rs): (Vec<String>, Vec<FuncType>) = req
            .into_iter()
            .map(|(n, s)| (n.to_string(), s.clone()))
            .unzip();
        let sn: Vec<String> = shape.iter().map(|(n, _)| n.clone()).collect();
        let ss: Vec<FuncType> = shape.iter().map(|(_, s)| s.clone()).collect();
        if temen_interp::coverage_remap(&rn, &rs, &sn, &ss).is_none() {
            return Err(format!(
                "grouped import `{name}` is not covered by the provided host interface \
                 (IMPORTS.md §3.5: every required op present by name with an equal signature)"
            ));
        }
    }
    // §3.2 offer bindings: the wiring-time signature check, structural and fail-closed — the
    // import's declared op signature must equal the offered function's declared type exactly.
    // (Checked here, host-independently, so `grant_caps` wires under a validated invariant.)
    for (i, name) in order.iter().enumerate() {
        let Some(off) = &imports.map[name.as_str()].offer else {
            continue;
        };
        let f = &off.funcs[off.ops[off.op as usize] as usize];
        let declared = module
            .import_op_sig(i as u32, 0)
            .ok_or_else(|| format!("import `{name}` has a malformed type-section reference"))?;
        if declared.params != f.params || declared.results != f.results {
            return Err(format!(
                "import `{name}` declares {:?} -> {:?} but the wired offer's op {} implements \
                 {:?} -> {:?} (IMPORTS.md §3.2: structural, fail-closed)",
                declared.params, declared.results, off.op, f.params, f.results
            ));
        }
    }
    // The **no-rewrite** path: keep the module's bytes exactly as verified (the manifest stays;
    // `call.import` executes through the instantiation-time binding table each run installs). The
    // module is content-addressable across instantiations — the §1 motivation.
    temen_verify::verify_module(&module)
        .map_err(|e| format!("verify failed (fail-closed): {e:?}"))?;
    Ok(Instance {
        module: Arc::new(module),
        binding: Some(NamedBinding { imports, order }),
        hooks: None,
    })
}

/// Whether `type_id` is serviced entirely by the host's **generic** capability dispatch
/// (`Host::cap_dispatch_slots`) — the slot-binding precondition for a registry-bound import
/// ([`instantiate_with_imports`]). The executor capability variants (`Instantiator`,
/// `SharedRegion` grant) are special-cased in each backend's eval/compile loop; per IMPORTS.md
/// §2.3 they are dynamic-mode capabilities, never manifest slots.
fn generic_dispatch_iface(type_id: u32) -> bool {
    matches!(
        type_id,
        cap_id::STREAM | cap_id::EXIT | cap_id::CLOCK | cap_id::ADDRESS_SPACE | cap_id::HOST_PROC
    )
}

impl Instance {
    /// The resolved, verified module (function 0 is the powerbox `_start`).
    pub fn module(&self) -> &Module {
        &self.module
    }

    /// Opt this instance into **memory-access hooks**: rewrite its module so every guest memory op
    /// (loads, stores, v128, atomics, `mem.copy`/`move`/`fill`) announces itself to `make`'s
    /// handler *before* it executes, re-verify the result (fail-closed, like every rewrite pass),
    /// and auto-grant the handler as a host capability on every run. The instrumented module is an
    /// ordinary module, so this works on **every backend** — and programs that don't opt in are
    /// byte-for-byte untouched (no engine changes anywhere; the zero-cost path is structural).
    ///
    /// `make` builds a fresh handler per host: [`Instance::run_diff`] runs two backends under two
    /// hosts, so shared consumer state belongs behind an `Arc` inside the closure. The handler
    /// observes and may veto (`Err(Trap)` aborts the run with that trap).
    ///
    /// Costs, for the opted-in run only: one `call.cap` (plus a couple of consts) per memory op —
    /// so more fuel than the pristine module (scale [`Limits::fuel`]) — and the module's
    /// `debug_info` is dropped (its per-inst positions would be stale after insertion). Not
    /// reported: host-side `GuestMem` accesses from other capability handlers, futex word touches,
    /// and accesses a frontend's SSA promotion removed before the IR existed.
    pub fn with_mem_hooks(
        self,
        make: impl Fn() -> MemHookFn + Send + Sync + 'static,
    ) -> Result<Instance, String> {
        // IMPORTS.md §2.1 slot-layout rule: the hook capability deliberately takes slot 0 (the
        // first grant), which a manifest-carrying (no-rewrite) instance reserves for import 0 —
        // the two are exclusive. Refused fail-closed; hooks remain available on legacy resolved
        // instances (whose manifest is empty).
        if !self.module.imports.is_empty() {
            return Err(
                "mem hooks are exclusive with a manifest-carrying instance (the hook grant \
                 would occupy import slot 0 — IMPORTS.md §2.1)"
                    .into(),
            );
        }
        // Discover the handle the hook grant will mint: grants are deterministic and `grant_caps`
        // grants the hook first on each run's fresh Host, so a scratch first-grant yields exactly
        // the value the instrumented code must bake in as its `call.cap` handle constant.
        let handle = {
            let mut scratch = Host::new();
            scratch.grant_host_proc(HostProcGrant::new(
                ProcHandler::Sync(Box::new(|_, _, _out, _, _| Ok(()))),
                temen_interp::CapState::Stateless,
            ))
        };
        let spec = temen_opt::instrument::MemHookSpec {
            type_id: cap_id::HOST_PROC,
            handle,
        };
        let (m, stats) = temen_opt::instrument::instrument_mem_hooks(&self.module, spec);
        temen_verify::verify_module(&m)
            .map_err(|e| format!("mem-hook instrumented module failed re-verification: {e:?}"))?;
        Ok(Instance {
            module: Arc::new(m),
            binding: self.binding,
            hooks: Some(MemHooks {
                make: Arc::new(make),
                handle,
                stats,
            }),
        })
    }

    /// What instrumentation did to this instance's module, or `None` if it never opted into hooks
    /// ([`Instance::with_mem_hooks`]). `inserted_insts` is the extra per-execution op count — the
    /// knob for scaling [`Limits::fuel`] on hooked runs relative to the pristine module.
    pub fn mem_hook_stats(&self) -> Option<MemHookStats> {
        self.hooks.as_ref().map(|h| h.stats)
    }

    /// Grant the mem-hook capability, when this instance carries one. **Must be the first grant on
    /// `h`** — the instrumented module baked the handle a fresh host's first grant mints; asserted
    /// fail-closed (a mismatch would make every hook `call.cap` an inert `CapFault`).
    fn grant_mem_hooks(&self, h: &mut Host) {
        let Some(hooks) = &self.hooks else { return };
        let mut hook = (hooks.make)();
        let handle = h.grant_host_proc(HostProcGrant::new(
            ProcHandler::Sync(Box::new(
                move |op,
                      args,
                      _out,
                      _mem,
                      _minter: Option<&mut dyn temen_interp::RegionMinter>| {
                    let ev = decode_mem_event(op, args).ok_or(Trap::Malformed)?;
                    hook(ev)?;
                    Ok(())
                },
            )), // The hook observes; the guest reads nothing back from it.
            temen_interp::CapState::Stateless,
        ));
        assert_eq!(
            handle, hooks.handle,
            "mem-hook grant must be the first grant on a fresh Host (deterministic handles)"
        );
    }

    /// Run the named export and return its outcome plus captured stdout/stderr.
    ///
    /// For the powerbox entry (`"_start"`, function 0), the capabilities are auto-granted — the
    /// name-bound registry (from [`instantiate_with_imports`]) if present, else the fixed §3e powerbox
    /// ([`instantiate`]) — and `args` must be empty. This is the easy default: [`Instance::run_diff`]
    /// with [`RunConfig::default`] (interpreter == JIT enforced). Any other export runs as a **bare
    /// kernel** with `args` and **no host capabilities** (the escape hatch for pure functions).
    ///
    /// Why a non-`_start` export gets no capabilities (decision F3): without `_start` having run,
    /// the module's initializer hasn't populated the window, and a one-shot kernel call has no
    /// import bindings installed — granting caps to it would be a footgun, not a feature. A
    /// cap-using export is meant to be reached through a [`Session`] ([`Instance::start`]): the
    /// reactor runs `_start` once, then calls exports against the live window. So the rule is:
    /// **pure function → `Instance::call`; cap-using export → `Session::call_export`.**
    ///
    /// For a single backend or non-default limits, use [`Instance::run`] / [`Instance::run_diff`].
    pub fn call(&self, export: &str, args: &[Value]) -> Result<Run, String> {
        let fidx = self
            .module
            .resolve_export(export)
            .ok_or_else(|| format!("no export named `{export}`"))?;
        let is_powerbox_func0 =
            fidx == 0 && (self.binding.is_some() || is_named_powerbox_entry(&self.module));
        if is_powerbox_func0 {
            if !args.is_empty() {
                return Err(
                    "the powerbox entry takes no caller args (the handles are auto-granted)".into(),
                );
            }
            self.run_diff(&RunConfig::default())
        } else {
            self.run_kernel_diff(fidx, args)
        }
    }

    /// Like [`Instance::call`] for the powerbox entry, but seed the guest's `Stream{In}` (stdin).
    pub fn call_with_stdin(&self, stdin: &[u8]) -> Result<Run, String> {
        self.run_diff(&RunConfig {
            stdin: stdin.to_vec(),
            ..RunConfig::default()
        })
    }

    /// Run the powerbox entry (function 0) on a **single** `backend` under `config`. Grants the
    /// name-bound registry (or the fixed powerbox) and applies the [`Limits`] each backend supports —
    /// the uniform "pick a backend, set the knobs, run" entry. Returns the outcome + captured output,
    /// or `Err` on a guest trap / compile failure.
    pub fn run(&self, backend: Backend, config: &RunConfig) -> Result<Run, String> {
        self.run_with_caps(backend, config, &[])
    }

    /// [`run`](Instance::run), plus **extra named capabilities** granted for this run only — the
    /// wasm-style configurable-import path for capabilities *outside* the fixed §3e prefix (e.g. a
    /// [`fs`](crate::fs) backend). Each `(name, cap)` is granted on the host and registered in the
    /// §7 capability-name directory (F7); the guest reaches it at runtime via
    /// `self.resolve(name)` (`__vm_cap_resolve` from C) + `call.cap` (`__vm_host_call`) — no
    /// stash slot, no ABI change, no authority unless the embedder injects it.
    /// #1122 route (a) — open a **cooperative suspend/resume session** on the bytecode engine: the
    /// same host build as [`run_with_caps`](Self::run_with_caps) (powerbox, `extra_caps` by name,
    /// stdin/grant/handoff), but the run is returned as a [`CoopSession`] the caller pumps. Whenever
    /// every task is parked on something only the embedder can satisfy (a terminal read), `pump`
    /// returns [`SessionStep::Idle`] instead of blocking a thread on the doorbell; the caller feeds
    /// the terminal (`Posix::feed_terminal`) and pumps again. No second thread, no doorbell, the
    /// deterministic cooperative schedule — the interactive-shell shape for a host without threads
    /// or SharedArrayBuffer. With [`RunConfig::parallel`] the session runs on executor 2, each task
    /// on an OS thread of its own, and pumps the same way. `Err` if the module is outside the
    /// bytecode engine's subset (this entry does not fall back to the tree-walker: a session needs
    /// the resumable driver), or, with `parallel`, its powerbox is durable: executor 2 has no freeze
    /// driver.
    pub fn open_coop_session(
        &self,
        config: &RunConfig,
        extra_caps: &[(&str, HostCap)],
    ) -> Result<CoopSession, String> {
        use temen_interp::bytecode::CoopRun;
        let owned = self.window_override(config);
        let m = owned.as_ref().unwrap_or(&self.module);
        let win = m.memory.map_or(0, |mc| 1u64 << mc.size_log2);
        let init_mem = config.init_mem()?;
        let init_mem = init_mem.as_deref().unwrap_or(&[]);
        let mut host = self.powerbox_host(config, win, extra_caps);
        let fuel = config.limits.fuel();
        let reserved_log2 = temen_ir::default_reserved_log2();
        let run = if config.parallel {
            CoopRun::new_parallel(m, 0, &[], fuel, host, init_mem, reserved_log2, None, true)
        } else {
            host.set_workers(1); // #2254: the cooperative driver runs every vCPU on one thread
            CoopRun::new_reserved(m, 0, &[], fuel, host, None, init_mem, reserved_log2)
        };
        let run = run
            .ok_or_else(|| {
                "module outside the session's executor (an op outside the bytecode engine's \
                 subset, or a durable powerbox on executor 2)"
                    .to_string()
            })?
            .map_err(|t| format!("guest trapped while scheduling ({t:?})"))?;
        Ok(CoopSession { run })
    }

    pub fn run_with_caps(
        &self,
        backend: Backend,
        config: &RunConfig,
        extra_caps: &[(&str, HostCap)],
    ) -> Result<Run, String> {
        self.run_with_caps_and_host(backend, config, extra_caps, None)
    }

    /// [`run_with_caps`](Instance::run_with_caps), plus a **host setup hook** run on the granted
    /// powerbox `Host` just before the guest starts — for what a [`RunConfig`] cannot carry: live
    /// I/O closures. The CLI's interactive mode installs a lazy stdin source and a stdout tee here
    /// (`Host::set_stdin_source` / `set_stream_tee`); an embedder can set any other per-run host
    /// policy the same way. `None` is exactly `run_with_caps`.
    pub fn run_with_caps_and_host(
        &self,
        backend: Backend,
        config: &RunConfig,
        extra_caps: &[(&str, HostCap)],
        host_setup: Option<&mut dyn FnMut(&mut Host)>,
    ) -> Result<Run, String> {
        let owned = self.window_override(config);
        let m = owned.as_ref().unwrap_or(&self.module);
        let win = m.memory.map_or(0, |mc| 1u64 << mc.size_log2);
        let args_blob = config.args_blob()?;

        // Stage 3b-1: route directly onto `temen-runtime` (Bytecode Coop/Parallel or Cranelift)
        // with native `Powerbox`, `StdPowerbox`, `CapRouter`, offers, templates, §22 Jit, and
        // `temen-posix` — zero `temen_interp::Host` construction on the native path.
        if host_setup.is_none() {
            if let Some(res) = runtime_bridge::try_run_instance_native(
                backend,
                self,
                m,
                config,
                args_blob.clone(),
                extra_caps,
                false,
            ) {
                return res;
            }
        }

        let init_mem = config.init_mem()?;
        let backend = if matches!(backend, Backend::Jit) && folds_to_oracle(m) {
            Backend::Bytecode
        } else {
            backend
        };
        let mut host = self.powerbox_host(config, win, extra_caps);
        if matches!(backend, Backend::Bytecode) {
            host.set_workers(1);
        }
        if let Some(setup) = host_setup {
            setup(&mut host);
        }
        let mut trap_bt: Vec<temen_interp::IrPc> = Vec::new();
        let folded = match backend {
            Backend::TreeWalk | Backend::Bytecode => {
                let mut fuel = config.limits.fuel();
                let (r, bt) = run_interp_traced(
                    backend,
                    m,
                    0,
                    &[],
                    &mut fuel,
                    init_mem.as_deref(),
                    &mut host,
                );
                trap_bt = bt;
                outcome_from_interp(r)
            }
            Backend::Jit => match run_jit(
                m,
                &[],
                &mut host,
                &config.limits,
                init_mem.as_deref(),
                config.jit_code.as_ref(),
            ) {
                Ok((jit, results)) => outcome_from_jit(&results, jit),
                Err(e) => Err(e),
            },
        };
        let outcome = match folded {
            Ok(o) => o,
            Err(e) => {
                return Err(trap_err_with_output(
                    with_backtrace(e, &trap_bt, temen_interp::last_capture_fault_addr(), m),
                    &host.stdout_bytes(),
                    &host.stderr_bytes(),
                ))
            }
        };
        Ok(Run {
            outcome,
            stdout: host.take_stdout(),
            stderr: host.take_stderr(),
            notes: host.take_notes(),
        })
    }

    /// Build a **debug run** of the powerbox entry, over the same granted `Host` that
    /// [`run_with_caps`](Instance::run_with_caps) would build — same capability set, same names, same
    /// grant and handoff, and the same argv/env blob seeded at `module_args_base`.
    ///
    /// This is what makes the debug engine usable on a *real* guest rather than on hand-written test
    /// modules. #1455 lifted `Host::admits_checkpoint`'s refusal of cap-using guests (it reads
    /// `every_host_proc_reconstructible()` now), but nothing assembled the powerbox for a `ScheduledDebugRun`,
    /// so the "debug-tier time travel on cap-using guests" cell of #1454 stayed theoretical. The host
    /// setup here is deliberately the *same code path* as `run_with_caps_and_host`'s — a second way to
    /// grant a powerbox would be a second answer to what a guest is allowed to do (INVARIANTS #15).
    ///
    /// `None` when the module is outside the bytecode debug engine's subset (`ScheduledDebugRun::new_with_host`
    /// declines), in which case the tree-walk `Inspector` is the engine that serves it.
    pub fn debug_run_with_caps(
        &self,
        config: &RunConfig,
        extra_caps: &[(&str, HostCap)],
    ) -> Result<Option<temen_interp::bytecode::ScheduledDebugRun>, String> {
        let owned = self.window_override(config);
        let m = owned.as_ref().unwrap_or(&self.module);
        let win = m.memory.map_or(0, |mc| 1u64 << mc.size_log2);
        let init_mem = config.init_mem()?;

        let mut host = self.powerbox_host(config, win, extra_caps);
        host.set_workers(1); // #2254: the debug engine schedules every vCPU on one thread
        let Some(mut run) =
            temen_interp::bytecode::ScheduledDebugRun::new_with_host(m, 0, &[], host)
        else {
            return Ok(None);
        };
        if let Some(init) = init_mem.as_deref() {
            run.seed_mem(init);
        }
        Ok(Some(run))
    }

    /// Run the powerbox entry under the **parallel** driver (THREADS.md 4c): one OS thread per task
    /// over a single shared window, on the cooperative pump's scheduling rules, with the powerbox
    /// `host` shared across the root's threads (host I/O serialized per call). This is the opt-in
    /// parallel execution mode — real races, *not* the deterministic oracle — so it is used for
    /// **smoke** coverage (assert the outcome, not the schedule) of the threaded `std` programs the
    /// cooperative entries pin exactly.
    ///
    /// The driver reserves the window itself, as the cooperative engines do, so a guest's heap and
    /// thread stacks in the reserved tail (chibicc's heap starts at 256 MiB) hold what is stored to
    /// them (#2196). It runs what the pump runs but the emitted tier; a durable powerbox is outside
    /// it.
    pub fn run_with_caps_parallel(
        &self,
        config: &RunConfig,
        extra_caps: &[(&str, HostCap)],
    ) -> Result<Run, String> {
        let owned = self.window_override(config);
        let m = owned.as_ref().unwrap_or(&self.module);
        let win = m.memory.map_or(0, |mc| 1u64 << mc.size_log2);
        let args_blob = config.args_blob()?;

        if let Some(res) = runtime_bridge::try_run_instance_native(
            Backend::Bytecode,
            self,
            m,
            config,
            args_blob,
            extra_caps,
            true,
        ) {
            return res;
        }

        let init_mem = config.init_mem()?;
        let mut host = self.powerbox_host(config, win, extra_caps);
        let mut fuel = config.limits.fuel();
        let cap = temen_interp::bytecode::compile_and_run_capture_over_parallel_with_host(
            m,
            0,
            &[],
            &mut fuel,
            init_mem.as_deref().unwrap_or(&[]),
            None,
            &mut host,
        );

        let (res, _snap) = cap.ok_or("module is outside the parallel engine's subset")?;
        let outcome = match outcome_from_interp(res) {
            Ok(o) => o,
            Err(e) => {
                return Err(trap_err_with_output(
                    e,
                    &host.stdout_bytes(),
                    &host.stderr_bytes(),
                ))
            }
        };
        Ok(Run {
            outcome,
            stdout: host.take_stdout(),
            stderr: host.take_stderr(),
            notes: host.take_notes(),
        })
    }

    /// Run the powerbox entry on the tree-walker **and** the JIT under identical capabilities + `config`
    /// and assert they agree (the §18 interp == jit oracle), returning the shared outcome + output.
    /// `Err` on divergence, a guest trap, or compile failure.
    /// One of [`Instance::run_diff`]'s two hosts, for a window of `win` bytes.
    fn diff_host(&self, config: &RunConfig, win: u64) -> Host {
        let mut h = Host::new();
        h.stdin = config.stdin.clone();
        config.limits.grant(&mut h);
        h.set_handoff(config.handoff);
        self.grant_caps(&mut h, win);
        h
    }

    /// #2958 — test-facing: whether [`Instance::run_diff`]'s JIT lane runs this instance's vCPUs as
    /// the kernel's tasks under `config` (`jit_kernel::admit`), or the clause that keeps it on the
    /// JIT's own runtime.
    #[doc(hidden)]
    pub fn kernel_route(&self, config: &RunConfig) -> Result<(), &'static str> {
        let owned = self.window_override(config);
        let m = owned.as_ref().unwrap_or(&self.module);
        let host = self.diff_host(config, m.memory.map_or(0, |mc| 1u64 << mc.size_log2));
        jit_kernel::admit(m, &host, config.jit_code.is_some()).map(|_| ())
    }

    pub fn run_diff(&self, config: &RunConfig) -> Result<Run, String> {
        let owned = self.window_override(config);
        let m = owned.as_ref().unwrap_or(&self.module);
        let win = m.memory.map_or(0, |mc| 1u64 << mc.size_log2);
        let init_mem = config.init_mem()?;
        let args_blob = config.args_blob()?;

        // Oracle lane (`TreeWalk`).
        let mut hi = self.diff_host(config, win);
        let mut fuel = config.limits.fuel();
        let interp = run_interp(
            Backend::TreeWalk,
            m,
            0,
            &[],
            &mut fuel,
            init_mem.as_deref(),
            &mut hi,
        );

        // Stage 3b-1: run the JIT lane natively on `temen-runtime` (`Engine::Cranelift`).
        if let Some(jit_res) = runtime_bridge::try_run_instance_native(
            Backend::Jit,
            self,
            m,
            config,
            args_blob,
            &[],
            true,
        ) {
            return match (interp, jit_res) {
                (Ok(want), Ok(jit)) => {
                    match jit.outcome {
                        Outcome::Returned(got) if want == got => {}
                        Outcome::Returned(got) => {
                            return Err(format!(
                                "interp/JIT results diverge: interp={want:?} jit={got:?}"
                            ));
                        }
                        other => {
                            return Err(format!(
                                "interp/JIT outcomes diverge: interp={want:?} jit={other:?}"
                            ));
                        }
                    }
                    if hi.stdout_bytes() != jit.stdout.as_slice() {
                        return Err("interp/JIT stdout diverge".into());
                    }
                    if hi.stderr_bytes() != jit.stderr.as_slice() {
                        return Err("interp/JIT stderr diverge".into());
                    }
                    Ok(Run {
                        outcome: Outcome::Returned(want),
                        stdout: hi.take_stdout(),
                        stderr: hi.take_stderr(),
                        notes: hi.take_notes(),
                    })
                }
                (Err(Trap::Exit(wi)), Ok(jit)) => {
                    match jit.outcome {
                        Outcome::Exited(gj) if wi == gj => {}
                        Outcome::Exited(gj) => {
                            return Err(format!(
                                "interp/JIT exit codes diverge: interp={wi} jit={gj}"
                            ));
                        }
                        other => {
                            return Err(format!(
                                "interp/JIT outcomes diverge: interp=Exit({wi}) jit={other:?}"
                            ));
                        }
                    }
                    if hi.stdout_bytes() != jit.stdout.as_slice() {
                        return Err("interp/JIT stdout diverge".into());
                    }
                    if hi.stderr_bytes() != jit.stderr.as_slice() {
                        return Err("interp/JIT stderr diverge".into());
                    }
                    Ok(Run {
                        outcome: Outcome::Exited(wi),
                        stdout: hi.take_stdout(),
                        stderr: hi.take_stderr(),
                        notes: hi.take_notes(),
                    })
                }
                (Err(t), jit) if !matches!(t, Trap::Exit(_)) => Err(format!(
                    "guest trapped under the interpreter ({t:?}); jit={jit:?}"
                )),
                (i, j) => Err(format!(
                    "interp/JIT outcomes diverge: interp={i:?} jit={j:?}"
                )),
            };
        }

        // Legacy fallback only for unmigrated features (`mem_hooks`, `jit_code`,
        // `limits.{channel,maps}`, opaque `HostCap::custom`).
        let mut hj = self.diff_host(config, win);
        let (jit, results) = run_jit(
            m,
            &[],
            &mut hj,
            &config.limits,
            init_mem.as_deref(),
            config.jit_code.as_ref(),
        )?;

        let outcome = diff_outcome(&results, interp, jit)?;
        if hi.stdout_bytes() != hj.stdout_bytes() {
            return Err("interp/JIT stdout diverge".into());
        }
        if hi.stderr_bytes() != hj.stderr_bytes() {
            return Err("interp/JIT stderr diverge".into());
        }
        Ok(Run {
            outcome,
            stdout: hi.take_stdout(),
            stderr: hi.take_stderr(),
            notes: hi.take_notes(),
        })
    }

    /// An owned copy of the module with its window resized, when `config` overrides it; else `None`
    /// (run against `self.module` directly — no clone in the common case).
    fn window_override(&self, config: &RunConfig) -> Option<Module> {
        config.memory_size_log2.map(|size_log2| {
            let mut m = Module::clone(&self.module);
            m.memory = Some(temen_ir::Memory {
                size_log2,
                shadow: None,
            });
            m
        })
    }

    /// Grant the powerbox capabilities on `h` for function 0 and install the module's manifest
    /// slot bindings: the name-bound registry (import order, slot i ↔ import i) when present, else
    /// the fixed §3e powerbox. The entry takes no positional args (IMPORTS.md phase 4 — the slot
    /// binding IS the capability delivery).
    /// Attach an [`temen_interp::Inspector`] (the debug engine) to this instance's powerbox `_start`,
    /// with a full powerbox host (`stdin`, the eight §3e caps, and — for a manifest module — its
    /// import slots bound), so a caller can breakpoint / single-step / capture a real capability-using
    /// program on the interpreter. This is the debug counterpart of [`Instance::run`]; it reuses the
    /// same [`grant_caps`](Instance::grant_caps) setup so cap dispatch, `cap.self`, and manifest slot
    /// binding all behave identically. Tooling entry point (e.g. the Lua Futamura capture harness).
    pub fn debug_attach(&self, stdin: Vec<u8>, fuel: u64) -> temen_interp::Inspector {
        let win = self.module.memory.map_or(0, |mc| 1u64 << mc.size_log2);
        let mut host = Host::new();
        host.stdin = stdin;
        self.grant_caps(&mut host, win);
        host.set_workers(1); // #2254: the debug engine schedules every vCPU on one thread
        temen_interp::Inspector::attach_with_host(&self.module, 0, &[], fuel, host)
    }

    /// The powerbox host every run of this instance starts from: stdin, the limits, the handoff,
    /// the module's grants, and each of `extra_caps` under its name. One build for every driver, so
    /// no driver answers differently what a guest may do (INVARIANTS #15). A caller whose driver
    /// runs every vCPU on one thread sets its worker count to 1 ([`Host::set_workers`], #2254).
    fn powerbox_host(&self, config: &RunConfig, win: u64, extra_caps: &[(&str, HostCap)]) -> Host {
        let mut host = Host::new();
        host.stdin = config.stdin.clone();
        config.limits.grant(&mut host);
        host.set_handoff(config.handoff);
        self.grant_caps(&mut host, win);
        for (name, cap) in extra_caps {
            let handle = (cap.grant)(&mut host, win);
            host.register_cap_name(name, handle);
        }
        host
    }

    fn grant_caps(&self, h: &mut Host, win: u64) {
        // §3.5: register the module's self-referential surface so `call.import.dyn`,
        // `self.type_id`/`covers`, and `export.handle` resolve host-side.
        h.set_self_module(&self.module);
        // Hooks first: the instrumented module bakes the handle of a fresh host's first grant.
        self.grant_mem_hooks(h);
        match &self.binding {
            Some(b) => {
                // Inert unless a granted cap needs them (region-backed / Jit caps).
                h.set_region_factory(new_shared_region);
                h.set_jit_validator(jit_blob_validator);
                // Grant in import order, and register each grant under the guest's own import name
                // in the §7 capability-name directory (F7).
                let mut bindings = Vec::with_capacity(b.order.len());
                // §3.5 grouped-slot remaps + requirement sets to freeze *after* the bindings are
                // installed (`set_import_bindings` sizes the remap/req tables): per slot, its
                // `(index, op remap, requirement names, requirement sigs)`.
                let mut grouped: Vec<GroupedSlot> = Vec::new();
                for (i, name) in b.order.iter().enumerate() {
                    let cap = &b.imports.map[name];
                    // The declared mode of import `i` (order was captured from `module.imports`,
                    // same indices).
                    let rebindable = self
                        .module
                        .imports
                        .get(i)
                        .is_some_and(|im| im.mode == temen_ir::ImportMode::Rebindable);
                    // Phase-2 template-only cap: declare the interface, grant nothing — the slot
                    // starts empty and the guest fills it with `import.attach`. No name
                    // registration (there is no handle yet).
                    if cap.unbound {
                        bindings.push(temen_interp::BoundImport::rebindable(
                            cap.type_id,
                            cap.op,
                            None,
                        ));
                        continue;
                    }
                    // §3.5 grouped host-native provider: grant the handle, coverage-match the
                    // consumer's grouped requirement against the provided shape (validated at
                    // instantiation, so it cannot fail here), and bind the slot to the handle's
                    // real interned/native `type_id` with the op remap frozen below.
                    if let Some(shape) = &cap.iface {
                        let handle = (cap.grant)(h, win);
                        h.register_cap_name(name, handle);
                        let tid = h
                            .type_id_of(handle)
                            .expect("granted grouped host cap is live");
                        let req = self
                            .module
                            .import_named_ops(i as u32)
                            .expect("grouped import shape validated at instantiation");
                        let (rn, rs): (Vec<String>, Vec<FuncType>) = req
                            .into_iter()
                            .map(|(n, s)| (n.to_string(), s.clone()))
                            .unzip();
                        let sn: Vec<String> = shape.iter().map(|(n, _)| n.clone()).collect();
                        let ss: Vec<FuncType> = shape.iter().map(|(_, s)| s.clone()).collect();
                        let remap = temen_interp::coverage_remap(&rn, &rs, &sn, &ss)
                            .expect("iface coverage validated at instantiation");
                        let base = remap[0];
                        bindings.push(if rebindable {
                            temen_interp::BoundImport::rebindable(tid, base, Some(handle))
                        } else {
                            temen_interp::BoundImport::required(tid, base, handle)
                        });
                        grouped.push((i, remap, rn, rs));
                        continue;
                    }
                    // §3.2 offer binding: wire the offer into this host's table (interning its
                    // interface id) and bind the slot to the selected op. The signature check
                    // already passed at `instantiate_with_imports` (structural, fail-closed), so
                    // failure here is unreachable for a validated instance.
                    if let Some(off) = &cap.offer {
                        let handle = match &off.provider {
                            // §3.2 v2 instanced offer: a fresh provider instance from the
                            // module's initial image, per host — backends stay in lockstep.
                            Some(m) => h.wire_offer_proc_with_policy(m, &off.ops, off.policy),
                            None => h.wire_offer_func(&off.funcs, &off.types, &off.ops),
                        }
                        .expect("offer validated at instantiation");
                        h.register_cap_name(name, handle);
                        let declared = self
                            .module
                            .import_op_sig(i as u32, 0)
                            .expect("import shape validated at instantiation");
                        bindings.push(
                            h.bound_import_for_impl(handle, off.op, declared, rebindable)
                                .expect("offer signature validated at instantiation"),
                        );
                        continue;
                    }
                    let handle = (cap.grant)(h, win);
                    h.register_cap_name(name, handle);
                    // §7 F7: also register the **canonical** name for this interface, so a guest can
                    // name its own capabilities without knowing what it happened to call its imports.
                    // A guest delegating a cap into a §14 child (#1234) needs exactly this: grant
                    // lists name caps canonically (`"stdout"`), while a manifest guest's own grants
                    // are otherwise only reachable as `"write"`. First registration wins, so an
                    // explicit `"stderr"` import never displaces `"stdout"`.
                    if let Some(canon) = canonical_cap_name(name) {
                        if h.resolve_cap_name(canon).is_none() {
                            h.register_cap_name(canon, handle);
                        }
                    }
                    bindings.push(if rebindable {
                        temen_interp::BoundImport::rebindable(cap.type_id, cap.op, Some(handle))
                    } else {
                        temen_interp::BoundImport::required(cap.type_id, cap.op, handle)
                    });
                }
                // A manifest-carrying instance executes its `call.import`s through this
                // instantiation-time binding table — entry `i` is import `i`'s resolved
                // `(type_id, op)` + granted handle.
                if !self.module.imports.is_empty() {
                    h.set_import_bindings(bindings);
                    // Freeze each grouped host-cap slot's op remap + requirement set now that the
                    // remap/req tables are sized (`call.import slot.op` → remap → native op; a
                    // later `import.attach` coverage-checks against the requirement).
                    for (slot, remap, rn, rs) in grouped {
                        h.set_import_remap(slot, remap);
                        h.set_import_req(slot, rn, rs);
                    }
                }
            }
            None => {
                // Grant + register the full fixed powerbox, then bind the module's manifest slots —
                // import `i`'s name maps to its `(type_id, op)` via [`default_cap_resolver`] and to
                // the granted handle by interface (`Stream` disambiguated by op: write→stdout,
                // read→stdin). The frontend `_start` has no resolve prologue and call sites carry a
                // vestigial handle: the slot binding IS the dispatch. A name outside the fixed
                // policy leaves its slot unbound (a dispatch through it is a fail-closed
                // `CapFault`).
                let [stdout, stdin, exit, memory, addrspace, jit, stderr] =
                    grant_powerbox_prefix(h, win);
                if !self.module.imports.is_empty() {
                    let granted = temen_ir::PowerboxHandles {
                        stdout,
                        stdin,
                        exit,
                        memory,
                        addrspace,
                        jit: Some(jit),
                        stderr: Some(stderr),
                    };
                    // The one shared powerbox binder (#1524), which refused at
                    // instantiation every module whose imports this powerbox cannot bind.
                    h.bind_powerbox_manifest(
                        &self.module.imports,
                        &self.module.types,
                        &temen_interp::powerbox_grant(&granted, &[]),
                    )
                    .expect("instantiate refused a manifest the fixed powerbox cannot bind");
                }
            }
        }
    }

    /// Run a bare (non-powerbox) export with `args` on both backends, assert they agree, and return
    /// the outcome (no host capabilities granted — the escape hatch for pure kernel functions).
    fn run_kernel_diff(&self, fidx: FuncIdx, args: &[Value]) -> Result<Run, String> {
        if self.hooks.is_some() {
            // A bare kernel export gets a fresh host with no capabilities, so the hook capability
            // has nowhere to live.
            return Err(
                "a mem-hooked instance runs through the powerbox entry (`run`/`run_with_caps`/\
                 `run_diff`/`call(\"_start\")`), not a bare kernel export"
                    .into(),
            );
        }
        let m = &self.module;
        // #2636 — both lanes run under the same grant, so a kernel that runs out of fuel runs out
        // on both, and the JIT's lane goes through `jit_run` like every other JIT run.
        let limits = Limits {
            fuel: Some(50_000_000),
            ..Limits::default()
        };
        let mut h = Host::new();
        let mut fuel = limits.fuel();
        let interp = run_with_host(m, fidx, args, &mut fuel, &mut h);
        let slots: Vec<i64> = args.iter().copied().map(value_slot).collect();
        let jit = runtime_bridge::run_kernel_func_native(m, fidx, &slots, &limits);
        let outcome = match (interp, jit) {
            (Ok(want), Ok(got)) if want == got => Outcome::Returned(want),
            (Ok(want), Ok(got)) => {
                return Err(format!(
                    "interp/JIT results diverge: interp={want:?} jit={got:?}"
                ));
            }
            (Err(t), jit) if !matches!(t, Trap::Exit(_)) => {
                return Err(format!(
                    "guest trapped under the interpreter ({t:?}); jit={jit:?}"
                ));
            }
            (i, j) => {
                return Err(format!(
                    "interp/JIT outcomes diverge: interp={i:?} jit={j:?}"
                ));
            }
        };
        Ok(Run {
            outcome,
            stdout: h.take_stdout(),
            stderr: h.take_stderr(),
            notes: h.take_notes(),
        })
    }
}

// ----------------------------------------------------------------------------
// Phase 6 — the reactor model: a live, stateful Session you call exports into
// ----------------------------------------------------------------------------

/// The window span the reactor persists between calls. **Must match `temen_interp`/`temen_jit`'s private
/// `SNAP_CAP`** — the tree-walker and bytecode engine snapshot exactly this span, and the JIT is told
/// to (`run_raw`'s `snapshot_cap`), so the three round-trip the same bytes. (The cross-backend
/// `Session` diff would fail loudly if these ever diverged.)
const REACTOR_SNAP_CAP: usize = 1 << 18; // 256 KiB

/// Run export `fidx` on `backend`, seeded from `init_mem`, returning its outcome and the new window
/// snapshot. `Bytecode` transparently falls back to the tree-walker for modules it doesn't support
/// (so that arm matches `TreeWalk` exactly there). The shared per-call primitive for [`Session`].
fn run_capture_on(
    backend: Backend,
    m: &Module,
    fidx: FuncIdx,
    args: &[Value],
    init_mem: &[u8],
    host: &mut Host,
    limits: &Limits,
) -> Result<(Outcome, Vec<u8>), String> {
    // §3.6 behavioral parity (reactor path): the same routing as `Instance::run_with_caps` —
    // now by construction (`folds_to_oracle`, one definition). This path once hand-copied the
    // composition and silently dropped a clause of it (#897).
    let backend = if matches!(backend, Backend::Jit) && folds_to_oracle(m) {
        Backend::Bytecode
    } else {
        backend
    };
    let treewalk = |host: &mut Host| {
        let mut fuel = limits.fuel();
        run_capture_reserved_with_host(
            m,
            fidx,
            args,
            &mut fuel,
            init_mem,
            temen_ir::default_reserved_log2(),
            host,
        )
    };
    match backend {
        Backend::TreeWalk => {
            let (r, snap) = treewalk(host);
            Ok((outcome_from_interp(r)?, snap))
        }
        Backend::Bytecode => {
            let mut fuel = limits.fuel();
            match temen_interp::bytecode::compile_and_run_capture_reserved_with_host(
                m,
                fidx,
                args,
                &mut fuel,
                init_mem,
                temen_ir::default_reserved_log2(),
                host,
            ) {
                Some((r, snap)) => Ok((outcome_from_interp(r)?, snap)),
                None => {
                    let (r, snap) = treewalk(host); // unsupported by the bytecode engine — fall back
                    Ok((outcome_from_interp(r)?, snap))
                }
            }
        }
        Backend::Jit => {
            let slots: Vec<i64> = args.iter().copied().map(value_slot).collect();
            // Snapshot the low `REACTOR_SNAP_CAP` window so the next call resumes this state. The
            // reactor is single-threaded (`start` rejects concurrent guests), so `jit_run` takes its
            // unlocked fast path.
            // No exec here: a reactor's image persists across calls by design, so it is never armed
            // to replace it.
            let (jo, snap, _) = jit_run(
                m,
                fidx,
                &slots,
                host,
                limits,
                Some(init_mem),
                Some(REACTOR_SNAP_CAP),
                false,
                None,
            )?;
            Ok((outcome_from_jit(&m.funcs[fidx as usize].results, jo)?, snap))
        }
    }
}

/// A **live, stateful instance** on one backend (the reactor model): the powerbox is granted once and
/// the guest window (globals, the handle stash, BSS) **persists** across [`Session::call_export`]
/// calls. Built by [`Instance::start`]. This is the "instantiate once, call exports many times" shape
/// (wasm reactor / component model) that run-once [`Instance::run`] doesn't provide.
///
/// **Slice-1 scope:** single-threaded guests only; persistence covers the low [`REACTOR_SNAP_CAP`]
/// window (globals/stash/BSS) — a `malloc` heap living in the reserved tail above the mapped window is
/// **not** persisted yet. Exports use the convention `(i64 sp, <args…>) -> <results…>`: `call_export`
/// supplies a fresh `sp` (the powerbox data-stack base) and appends the caller's `args`.
pub struct Session {
    backend: Backend,
    inner: SessionInner,
}

enum SessionInner {
    Runtime(Box<runtime_bridge::RuntimeSession>),
    Legacy(Box<LegacySession>),
}

struct LegacySession {
    module: Module,
    host: Host,
    /// The persisted window image (low `REACTOR_SNAP_CAP` bytes), round-tripped each call.
    snap: Vec<u8>,
    entry_sp: u64,
    limits: Limits,
}

impl Session {
    fn snap_slice(&self) -> &[u8] {
        match &self.inner {
            SessionInner::Runtime(rt) => rt.snap(),
            SessionInner::Legacy(leg) => &leg.snap,
        }
    }

    /// Call exported function `name` with `args`, returning its results. The window (globals, stash,
    /// BSS) and granted capability handles persist from prior calls. `Err` on a missing export, a
    /// trap, or an `Exit`.
    pub fn call_export(&mut self, name: &str, args: &[Value]) -> Result<Vec<Value>, String> {
        let SessionInner::Legacy(leg) = &mut self.inner else {
            let SessionInner::Runtime(rt) = &mut self.inner else {
                unreachable!()
            };
            return rt.call_export(name, args);
        };
        let fidx = leg
            .module
            .resolve_export(name)
            .ok_or_else(|| format!("no export named `{name}`"))?;
        // Reactor calling convention: export is `(i64 sp, <args…>)` — supply a fresh data-stack base
        // above the persistent globals, then the caller's args.
        let mut call_args = Vec::with_capacity(args.len() + 1);
        call_args.push(Value::I64(leg.entry_sp as i64));
        call_args.extend_from_slice(args);
        let (outcome, new_snap) = run_capture_on(
            self.backend,
            &leg.module,
            fidx,
            &call_args,
            &leg.snap,
            &mut leg.host,
            &leg.limits,
        )?;
        leg.snap = new_snap;
        match outcome {
            Outcome::Returned(v) => Ok(v),
            Outcome::Exited(code) => Err(format!("export `{name}` called Exit({code})")),
        }
    }

    /// The backend this session runs on.
    pub fn backend(&self) -> Backend {
        self.backend
    }
    /// Bytes the guest has written to stdout across all calls so far.
    pub fn stdout(&self) -> Vec<u8> {
        match &self.inner {
            SessionInner::Runtime(rt) => rt.stdout(),
            SessionInner::Legacy(leg) => leg.host.stdout_bytes(),
        }
    }
    /// Bytes the guest has written to stderr across all calls so far.
    pub fn stderr(&self) -> &[u8] {
        match &self.inner {
            SessionInner::Runtime(rt) => rt.stderr(),
            SessionInner::Legacy(leg) => &leg.host.stderr,
        }
    }
}

/// A reactor [`Session`] mirrored across **all three backends** (tree-walker, bytecode engine, JIT),
/// stepped in lockstep: every [`DiffSession::call_export`] runs the call on each and asserts they
/// agree on results, captured stdout/stderr, and the persistent window prefix — the §18 oracle
/// extended to a *stateful sequence* of calls (state desyncs are caught the moment they appear). This
/// is the powerbox layer's first direct exercise of the bytecode engine (Followup F10).
pub struct DiffSession {
    sessions: Vec<Session>, // one per backend, in [TreeWalk, Bytecode, Jit] order
    entry_sp: u64,
}

impl DiffSession {
    /// Call `name` with `args` on all three backends in lockstep; return the agreed results, or `Err`
    /// the moment any backend diverges (results, output, or persistent window state).
    pub fn call_export(&mut self, name: &str, args: &[Value]) -> Result<Vec<Value>, String> {
        // The persistent window prefix `[0, entry_sp)` (stash + globals + BSS) must match across
        // backends; the data stack above `entry_sp` is transient and backend-specific (the JIT's frame
        // layout differs from the interpreters'), so it is excluded from the comparison.
        let persist = (self.entry_sp as usize).min(REACTOR_SNAP_CAP);
        let mut agreed: Option<(Vec<Value>, Vec<u8>, Vec<u8>)> = None;
        for s in &mut self.sessions {
            let backend = s.backend;
            let results = s.call_export(name, args)?;
            let snap = s.snap_slice();
            let prefix = snap.get(..persist.min(snap.len())).unwrap_or(&[]).to_vec();
            let stdout = s.stdout();
            match &agreed {
                None => agreed = Some((results, prefix, stdout)),
                Some((r0, w0, o0)) => {
                    if *r0 != results {
                        return Err(format!(
                            "backend {backend:?} results diverge on `{name}`: {r0:?} vs {results:?}"
                        ));
                    }
                    if *w0 != prefix {
                        return Err(format!(
                            "backend {backend:?} persistent window diverges on `{name}`"
                        ));
                    }
                    if *o0 != stdout {
                        return Err(format!("backend {backend:?} stdout diverges on `{name}`"));
                    }
                }
            }
        }
        Ok(agreed.expect("at least one backend").0)
    }

    /// Captured stdout (identical across backends — asserted on every call).
    pub fn stdout(&self) -> Vec<u8> {
        self.sessions[0].stdout()
    }
}

impl Instance {
    /// Start a **reactor session** on `backend` under `config`: grant the powerbox once, run the
    /// bootstrap `_start` (function 0) to stash handles + run the initializer, and keep the window +
    /// host live for repeated [`Session::call_export`] calls. Slice 1 is single-threaded — a guest
    /// using §12 threads is rejected (use [`Instance::run`]/[`Instance::run_diff`] for those).
    pub fn start(&self, backend: Backend, config: &RunConfig) -> Result<Session, String> {
        if self.module.funcs.iter().any(|f| f.uses_concurrency()) {
            return Err(
                "reactor Session is single-threaded (slice 1); use run/run_diff for concurrent guests"
                    .into(),
            );
        }
        let module = self
            .window_override(config)
            .unwrap_or_else(|| Module::clone(&self.module));
        let win = module.memory.map_or(0, |mc| 1u64 << mc.size_log2);
        let entry_sp = temen_ir::powerbox_entry_sp(&module);

        if let Some(res) =
            runtime_bridge::RuntimeSession::try_start(backend, self, &module, config, entry_sp)
        {
            return res.map(|rt| Session {
                backend,
                inner: SessionInner::Runtime(rt),
            });
        }

        let mut host = Host::new();
        host.stdin = config.stdin.clone();
        config.limits.grant(&mut host);
        host.set_handoff(config.handoff);
        self.grant_caps(&mut host, win);

        // Run `_start` (func 0) once: run the module's initializer against the installed import
        // bindings. Capture the resulting window image as the session's persistent state.
        let (_init, snap) =
            run_capture_on(backend, &module, 0, &[], &[], &mut host, &config.limits)?;
        Ok(Session {
            backend,
            inner: SessionInner::Legacy(Box::new(LegacySession {
                module,
                host,
                snap,
                entry_sp,
                limits: config.limits.clone(),
            })),
        })
    }

    /// Start a reactor session mirrored across all three backends (the stateful differential oracle).
    /// Fails if the backends disagree on the post-`_start` window.
    pub fn start_diff(&self, config: &RunConfig) -> Result<DiffSession, String> {
        let entry_sp = temen_ir::powerbox_entry_sp(&self.module);
        let sessions = [Backend::TreeWalk, Backend::Bytecode, Backend::Jit]
            .into_iter()
            .map(|b| self.start(b, config))
            .collect::<Result<Vec<_>, _>>()?;
        // The post-`_start` persistent window must already agree across backends.
        let persist = (entry_sp as usize).min(REACTOR_SNAP_CAP);
        let prefix = |s: &Session| {
            let snap = s.snap_slice();
            snap.get(..persist.min(snap.len())).unwrap_or(&[]).to_vec()
        };
        let base = prefix(&sessions[0]);
        for s in &sessions[1..] {
            if prefix(s) != base {
                return Err(format!(
                    "backend {:?} window diverges from {:?} at start",
                    s.backend, sessions[0].backend
                ));
            }
        }
        Ok(DiffSession { sessions, entry_sp })
    }
}

#[cfg(all(test, unix))]
mod file_region_tests {
    //! The file-backed `SharedRegion` backing (the §4b zero-copy mmap bridge). These pin the
    //! `SharedBacking` contract on a real file: the host mapping and the file are the same page cache
    //! (writes through the alias land in the file's bytes and vice versa), and `sync` is a real
    //! durability barrier. The interpreter's software aliasing and the JIT's `os_fd` mapping are both
    //! backing-agnostic (they only call `size`/`read_byte`/`write_byte`/`os_fd`), so satisfying the
    //! contract here is what makes a granted file alias correctly into a window on both backends.
    use super::*;
    use std::io::{Read, Seek, SeekFrom, Write};

    fn temp_path(tag: &str) -> std::path::PathBuf {
        std::env::temp_dir().join(format!("temen_file_region_{}_{tag}", std::process::id()))
    }

    #[test]
    fn alias_writes_reach_the_file_and_file_writes_are_seen_through_the_alias() {
        let path = temp_path("rt");
        let _ = std::fs::remove_file(&path);
        // A fresh 8 KiB file with a recognizable prefix.
        {
            let mut f = std::fs::File::create(&path).unwrap();
            f.write_all(b"ORIGINAL").unwrap();
            f.set_len(8192).unwrap();
        }
        let file = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .open(&path)
            .unwrap();
        let backing = new_file_region(&file, 8192).expect("map file region");

        // 1. The file's existing bytes are visible through the alias (no copy-in, no staleness).
        let seen: Vec<u8> = (0..8).map(|i| backing.read_byte(i)).collect();
        assert_eq!(
            &seen, b"ORIGINAL",
            "the alias must see the file's current bytes"
        );

        // 2. A write through the alias lands in the real file's page cache — read it back with a
        //    fresh fd (pread-style), the path the fs capability uses.
        for (i, b) in b"REPLACED".iter().enumerate() {
            backing.write_byte(i as u64, *b);
        }
        // Downcast to reach `sync` (the durability barrier); in the bridge the guest drives this via
        // the fs cap's fsync on the same fd.
        {
            let mut probe = std::fs::File::open(&path).unwrap();
            let mut buf = [0u8; 8];
            probe.read_exact(&mut buf).unwrap();
            assert_eq!(
                &buf, b"REPLACED",
                "alias writes must be visible on the same OS file"
            );
        }

        // 3. A write to the file through a *different* fd is seen through the alias (coherent page
        //    cache — the property that lets fs-cap pread/pwrite and the map share one file).
        {
            let mut w = std::fs::OpenOptions::new().write(true).open(&path).unwrap();
            w.seek(SeekFrom::Start(0)).unwrap();
            w.write_all(b"FROMFILE").unwrap();
            w.flush().unwrap();
        }
        let seen2: Vec<u8> = (0..8).map(|i| backing.read_byte(i)).collect();
        assert_eq!(
            &seen2, b"FROMFILE",
            "a file write must be visible through the alias"
        );

        // 4. `size` is the logical region length; out-of-range reads are 0 (never a host OOB).
        assert_eq!(backing.size(), 8192);
        assert_eq!(backing.read_byte(8192), 0);
        assert_eq!(backing.read_byte(u64::MAX), 0);

        // 5. `os_fd` is the file's fd (what a flat-window backend mmaps for real aliasing).
        assert!(
            backing.os_fd().is_some(),
            "a file backing exposes its fd for MAP_SHARED aliasing"
        );

        drop(backing);
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn new_file_region_grows_a_short_file_to_avoid_faulting_past_eof() {
        // A file shorter than the requested region is grown so a whole-page MAP_SHARED never faults.
        let path = temp_path("grow");
        let _ = std::fs::remove_file(&path);
        std::fs::File::create(&path).unwrap(); // zero-length
        let file = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .open(&path)
            .unwrap();
        let backing = new_file_region(&file, 4096).expect("map file region");
        // The whole region is addressable (reads return the zero-fill, not a fault).
        assert_eq!(backing.read_byte(0), 0);
        assert_eq!(backing.read_byte(4095), 0);
        backing.write_byte(4095, 0xAB);
        assert_eq!(backing.read_byte(4095), 0xAB);
        assert!(
            std::fs::metadata(&path).unwrap().len() >= 4096,
            "file grown to cover the mapping"
        );
        drop(backing);
        let _ = std::fs::remove_file(&path);
    }
}

#[cfg(test)]
mod routing_tests {
    //! #897 — the JIT routing fold is **one definition** (`folds_to_oracle`) consumed by the
    //! batch (`Instance::run_with_caps`), reactor (`run_capture_on`), and cache
    //! (`PowerboxProgram::new`) paths alike: a clause one site dropped once (#897) cannot drift
    //! between them. These pin what the predicate answers. End-to-end paging on every driver is
    //! `crates/temen/tests/instantiate_record.rs`'s pager suite.
    use super::*;

    /// A minimal module that could page a child: an op-17 `Instantiator` record-spawn plus a
    /// pager-shaped export (the record's `pager` field is runtime data, so any module that *could*
    /// name one of its exports as a pager). The body is never executed by this test — only the
    /// static routing predicate is checked.
    fn demand_spawn_module() -> Module {
        let src = r#"memory 17
type 0 func (i64) -> (i64)
type 1 interface { page: 0 }
export 0 interface "pager" 1 { page: 1 }

func 0 (i32) -> (i32) {
block 0 (vh: i32) {
  vrp = i64.const 1024
  vch = call.cap 6 17 (i64) -> (i32) vh (vrp)
  return vch
  }
}

func 1 (i64) -> (i64) {
block 0 (vaddr: i64) {
  vzero = i64.const 0
  return vzero
  }
}
"#;
        let m = temen_text::parse_module(src).expect("parse");
        temen_verify::verify_module(&m).expect("verify");
        assert!(
            !m.impl_exports.is_empty(),
            "fixture must carry an impl export"
        );
        m
    }

    /// #2164 — a module that could page a child runs on the JIT, which pages a child itself. It
    /// used to fold to the bytecode engine, and the JIT's op 17 refused a pager record.
    #[test]
    fn a_module_that_could_page_a_child_runs_on_the_jit() {
        let m = demand_spawn_module();
        assert!(m.declares_pager(), "the fixture declares a pager export");
        assert!(!folds_to_oracle(&m), "the JIT pages its children itself");
    }

    /// #744 — a parent that serves its own children: an op-17 spawn and a `svc.wait`, with an export
    /// that is not pager-shaped ([`Module::is_pager_export`]), so it cannot build a pager record. It
    /// runs on the JIT, which serves its children's calls over the root's shared cell.
    #[test]
    fn a_self_serving_parent_runs_on_the_jit() {
        let src = r#"memory 17
type 0 func (i64, i64) -> (i64)
type 1 interface { run: 0 }
export 0 interface "exec" 1 { run: 1 }

func 0 (i32) -> (i64) {
block 0 (vh: i32) {
  vrp = i64.const 17408
  vch = call.cap 6 17 (i64) -> (i32) vh (vrp)
  vz = i32.const 0
  vn = call.cap 4294967295 10 () -> (i64) vz ()
  vj_st, vj = call.cap 6 1 (i32) -> (i64, i64) vh (vch)
  vs = i64.add vn vj
  return vs
  }
}

func 1 (i64, i64) -> (i64) {
block 0 (va: i64, vb: i64) {
  vs = i64.add va vb
  return vs
  }
}
"#;
        let m = temen_text::parse_module(src).expect("parse");
        temen_verify::verify_module(&m).expect("verify");
        assert!(!m.declares_pager(), "an `exec` export is not a pager");
        assert!(!folds_to_oracle(&m), "and the JIT runs the parent itself");
    }

    /// #744 — `svc_parity.rs`'s shape: a parent that calls a serving child through a
    /// `child_offer` (op 14) and joins it. It serves and spawns, with an export that is not
    /// pager-shaped, so the JIT runs it.
    #[test]
    fn a_parent_calling_its_serving_child_runs_on_the_jit() {
        let src = r#"memory 17
type 0 func (i64, i64) -> (i64)
type 1 interface { add: 0 }
export 0 interface "adder" 1 { add: 2 }

func 0 (i32) -> (i64) {
block 0 (vh: i32) {
  vrp = i64.const 17408
  vch = call.cap 6 17 (i64) -> (i32) vh (vrp)
  vz = i64.const 0
  voff = call.cap 6 14 (i32, i64) -> (i32) vh (vch, vz)
  va = i64.const 40
  vb = i64.const 2
  vr = call.cap 268435456 0 (i64, i64) -> (i64) voff (va, vb)
  vj_st, vj = call.cap 6 1 (i32) -> (i64, i64) vh (vch)
  vs = i64.add vr vj
  return vs
  }
}

func 1 (i64) -> (i64) {
block 0 (v0: i64) {
  vz = i32.const 0
  vn = call.cap 4294967295 10 () -> (i64) vz ()
  return vn
  }
}

func 2 (i64, i64) -> (i64) {
block 0 (va: i64, vb: i64) {
  vs = i64.add va vb
  return vs
  }
}
"#;
        let m = temen_text::parse_module(src).expect("parse");
        temen_verify::verify_module(&m).expect("verify");
        assert!(!folds_to_oracle(&m), "the JIT runs it");
    }

    /// #2553 — a module the Cranelift JIT declines folds: the routing asks the JIT's own check
    /// (`temen_jit::admits`), so the run takes the ladder rather than ending in the compile's error.
    /// Each self op the JIT can't run as the oracle does is enough on its own (`clone_caller`,
    /// `reap`, `exec_module`), in a module that spawns a child, which the serve clause lets through.
    #[test]
    fn a_module_the_jit_declines_folds() {
        for (op, sig, args) in [
            (11, "(i64, i64) -> (i64)", "100, 200"),
            (12, "(i64) -> (i64)", "3"),
            (14, "(i64, i64, i64, i64, i64) -> (i64)", "0, 0, 0, 0, 16"),
        ] {
            let (consts, regs): (String, Vec<String>) = args
                .split(", ")
                .enumerate()
                .map(|(i, a)| (format!("  va{i} = i64.const {a}\n"), format!("va{i}")))
                .unzip();
            let src = format!(
                "memory 16\nfunc 0 (i32) -> (i64) {{\nblock 0 (vh: i32) {{\n  \
                 vrp = i64.const 17408\n  vch = call.cap 6 17 (i64) -> (i32) vh (vrp)\n  \
                 vz = i32.const 0\n{consts}  vt = call.cap 4294967295 {op} {sig} vz ({})\n  \
                 return vt\n  }}\n}}\n",
                regs.join(", ")
            );
            let m = temen_text::parse_module(&src).expect("parse");
            temen_verify::verify_module(&m).expect("verify");
            assert!(!temen_jit::admits(&m), "self-op {op}: the JIT declines it");
            assert!(folds_to_oracle(&m), "self-op {op}: so a JIT run folds");
        }
    }

    /// #2877 — a module whose code takes `setjmp` checkpoints folds when the JIT's one-stack rule
    /// refuses it: beside its own fibers or threads, or serving an interface (`temen_jit::admits`, on
    /// unix where the JIT has `setjmp`; elsewhere it declines `setjmp` outright). Without `setjmp`,
    /// neither folds it.
    #[test]
    fn a_module_with_setjmp_folds_where_the_one_stack_rule_refuses_it() {
        let module = |body: &str, head: &str| {
            let src = format!(
                "memory 16\n{head}func 0 (i32) -> (i64) {{\nblock 0 (vh: i32) {{\n{body}  \
                 vr = i64.const 0\n  return vr\n  }}\n}}\nfunc 1 (i64, i64) -> (i64) {{\n\
                 block 0 (va: i64, vb: i64) {{\n  return va\n  }}\n}}\n"
            );
            let m = temen_text::parse_module(&src).unwrap_or_else(|e| panic!("{e:?}\n{src}"));
            temen_verify::verify_module(&m).unwrap_or_else(|e| panic!("{e:?}\n{src}"));
            m
        };
        let sj = "  vb = i64.const 48000\n  vs = setjmp vb\n";
        let serves = "type 0 func (i64, i64) -> (i64)\ntype 1 interface { f: 0 }\n\
                      export 0 interface \"svc\" 1 { f: 1 }\n";
        let spawns = "  vz = i64.const 0\n  vt = thread.spawn 1 vz vz\n";
        for (name, m, folds) in [
            ("setjmp alone", module(sj, ""), false),
            ("setjmp, serving", module(sj, serves), true),
            (
                "setjmp, spawning",
                module(&format!("{sj}{spawns}"), ""),
                true,
            ),
            ("serving, no setjmp", module("", serves), false),
            ("spawning, no setjmp", module(spawns, ""), false),
        ] {
            // Off unix the JIT has no `setjmp` at all, so every module with one folds.
            let folds = folds || (!cfg!(unix) && name.starts_with("setjmp"));
            assert_eq!(temen_jit::admits(&m), !folds, "{name}: the JIT's own check");
            assert_eq!(folds_to_oracle(&m), folds, "{name}");
        }
    }
}

#[cfg(test)]
mod nim_module_suffix_tests {
    //! #1609 — pin [`nim_module_suffix`] against stems a **guest actually asked for**, not against
    //! the port's own arithmetic. If the two ever disagree nimsem silently re-parses a dependency
    //! it was handed, which is the failure this exists to stop.
    use super::nim_module_suffix;

    #[test]
    fn it_reproduces_the_stem_a_running_nimsem_asked_for() {
        // Observed verbatim from a no-C nimsem run over a memfs holding the stdlib at `lib/`:
        //   FAILURE: nifler --portablePaths --deps parse lib/system/basic_types.nim \
        //            nimcache/basu363p61.p.nif
        // The *source* is spelled relative to the cwd; the *stem* is hashed from the shortest
        // spelling, which is the one relative to the `lib` search path — the two differ, and that
        // difference is the whole reason a hand-guessed stem never matched.
        assert_eq!(
            nim_module_suffix("lib/system/basic_types.nim", &["lib"]),
            "basu363p61"
        );
        // Without the search path the cwd-relative spelling is hashed instead, and the stem differs.
        assert_eq!(
            nim_module_suffix("lib/system/basic_types.nim", &[]),
            "bas9s4yu5"
        );
    }

    #[test]
    fn it_reproduces_the_build_directories_nimony_names_in_its_own_tree() {
        use super::NIMONY_TREE_PATHS;
        // Observed verbatim: nimony 4a965c9b, run at the root of its tree, built these programs in
        // `nimcache/c/<stem>/`. `src/lib` is on its search path, so the stem is hashed from a `../`
        // walk, one character shorter than the spelling it was given.
        for (prog, stem) in [
            ("src/nifmake/nifmake.nim", "niffw7j0b1"),
            ("src/nifler2/nifler2.nim", "nif6gnbnq1"),
            ("src/nimony/nimony.nim", "nimwe39eh1"),
            ("src/lengc/shoggoth/shoggoth.nim", "shonb1wwj"),
        ] {
            assert_eq!(nim_module_suffix(prog, &NIMONY_TREE_PATHS), stem, "{prog}");
        }
        // A program at the root, the lane's `prog.nim`, keeps its own spelling.
        assert_eq!(
            nim_module_suffix("prog.nim", &NIMONY_TREE_PATHS),
            nim_module_suffix("prog.nim", &[])
        );
    }

    #[test]
    fn the_prefix_is_three_characters_of_the_module_name() {
        // `PrefixLen = 3`, and a name shorter than that contributes all of itself.
        assert!(nim_module_suffix("system/basic_types.nim", &[]).starts_with("bas"));
        assert!(nim_module_suffix("a/os.nim", &["a"]).starts_with("os"));
        // A longer search path that does not match leaves the spelling alone.
        assert_eq!(
            nim_module_suffix("lib/system/basic_types.nim", &["other"]),
            nim_module_suffix("lib/system/basic_types.nim", &[])
        );
    }
}

#[cfg(all(test, any(unix, windows)))]
mod run_view_tests {
    //! #2319 — the run's kept window view ([`RunView`]): fitted to each call, held by one call at a
    //! time, and rebuilt once the host's page map is not the one it shares. A view never touches
    //! its window here, so any base will do.
    use super::*;

    fn window() -> Vec<u8> {
        vec![0; 1 << 16]
    }

    /// Two calls get the same view, each with its own call's backed size, and the NULL guard engages
    /// once the window holds it (#964).
    #[test]
    fn a_kept_view_is_fitted_to_each_call() {
        let (mut host, mut mem) = (Host::new(), window());
        let base = mem.as_mut_ptr();
        let guard = temen_ir::module_null_guard();
        let engaged = if guard.is_multiple_of(host_page_size()) {
            guard
        } else {
            0
        };
        let run = RunView::default();
        let first: *const MprotectWindow = {
            let mut held = run
                .lease(&mut host, base, guard / 2, 1 << 16)
                .expect("free");
            let w = held.window();
            assert_eq!((w.mapped, w.null_guard), (guard / 2, 0), "the guard is off");
            w
        };
        let mut held = run
            .lease(&mut host, base, guard * 2, 1 << 16)
            .expect("free");
        let w = held.window();
        assert!(std::ptr::eq(first, w), "the kept view");
        assert_eq!((w.mapped, w.null_guard), (guard * 2, engaged), "fitted");
    }

    /// A call made while another holds the view (guest code under `Jit.invoke` calling back in) gets
    /// none, so it builds its own; the next call has it again.
    #[test]
    fn a_call_while_the_view_is_held_gets_none() {
        let (mut host, mut mem) = (Host::new(), window());
        let base = mem.as_mut_ptr();
        let run = RunView::default();
        let held = run.lease(&mut host, base, 4096, 1 << 16);
        assert!(held.is_some());
        assert!(run.lease(&mut host, base, 4096, 1 << 16).is_none());
        drop(held);
        assert!(run.lease(&mut host, base, 4096, 1 << 16).is_some());
    }

    /// A new window start replaces the host's page map (#2268, as a thaw's does), and a view of it is
    /// rebuilt over the new one; so is a view another host asks for.
    #[test]
    fn a_view_of_a_replaced_page_map_is_rebuilt() {
        let (mut host, mut mem) = (Host::new(), window());
        let base = mem.as_mut_ptr();
        let shares = |host: &Host, w: &MprotectWindow| {
            host.cap_window_pages_held(base as usize)
                .is_some_and(|m| Arc::ptr_eq(m, &w.prot))
        };
        let run = RunView::default();
        drop(run.lease(&mut host, base, 4096, 1 << 16));
        host.start_window_pages(base as usize, temen_interp::ShadowArena::EMPTY);
        let mut held = run.lease(&mut host, base, 4096, 1 << 16).expect("free");
        assert!(shares(&host, held.window()));
        drop(held);
        let mut other = Host::new();
        let mut held = run.lease(&mut other, base, 4096, 1 << 16).expect("free");
        assert!(shares(&other, held.window()));
    }
}

#[cfg(test)]
mod paged_child_end_tests {
    //! #3166 — a demand-paged JIT child's teardown retires the window its page requests' sinks
    //! write into, so a request still queued with its pager then writes nothing.
    use super::*;
    use std::sync::atomic::{AtomicBool, Ordering::SeqCst};

    /// A child window that records whether a settle reached it.
    struct Records(Arc<AtomicBool>);

    impl temen_interp::ChildWindow for Records {
        fn supply(&self, _: u64, _: &[u8]) -> bool {
            self.0.store(true, SeqCst);
            true
        }
    }

    /// A pager's window, every byte of it 7.
    struct Sevens;

    impl temen_interp::GuestMem for Sevens {
        fn read_bytes(&self, _: u64, len: u64) -> Option<Vec<u8>> {
            Some(vec![7; len as usize])
        }
        fn write_bytes(&mut self, _: u64, _: &[u8]) -> Option<()> {
            None
        }
    }

    /// A request still queued when its child is torn down, through the teardown's own release
    /// ([`grant_child_release`]): the pager's later serve of it, with bytes to copy, writes
    /// nothing. Before the teardown the same serve writes.
    #[test]
    fn a_paged_childs_teardown_retires_its_window_for_requests_still_queued() {
        let m = temen_text::parse_module(
            "type 0 func (i64) -> (i64)
type 1 interface { page: 0 }
export 0 interface \"pager\" 1 { page: 1 }
func () -> (i64) {
block 0 () {
  vz = i64.const 0
  return vz
  }
}
func (i64) -> (i64) {
block 0 (va: i64) {
  return va
  }
}
",
        )
        .expect("parse");
        let pager = Arc::new(Mutex::new(Host::new()));
        pager.lock().unwrap().set_self_module(&Arc::new(m));
        let paging = temen_interp::JitPaging::new(Arc::from(vec![]), 1 << 16);
        let child = Arc::new(Mutex::new(Host::new()));
        {
            let mut c = child.lock().unwrap();
            c.set_jit_pager(Arc::clone(&pager), 0, paging.clone());
            c.set_serve_ctx(1); // a child still running: its first release is its end
        }
        let reached = Arc::new(AtomicBool::new(false));
        let request = || {
            let sink = paging.sink(Box::new(Records(Arc::clone(&reached))), 0, 4096, 0);
            (pager.lock().unwrap().request_page(0, sink)).expect("the pager takes the request")
        };
        let serve = |ticket| pager.lock().unwrap().settle_page(ticket, 0, Some(&Sevens));
        // Served while the child lives, the page is written.
        assert_eq!(serve(request()), 0);
        assert!(
            reached.swap(false, SeqCst),
            "a live child's page is written"
        );
        // Filed, then the child is torn down with it still queued.
        let ticket = request();
        let ctx = Arc::into_raw(Arc::clone(&child)) as *mut c_void;
        // SAFETY: `ctx` is one counted ref of the child's powerbox, as its teardown releases it.
        unsafe { grant_child_release(ctx) };
        assert_eq!(serve(ticket), 0, "the serve answers as it would have");
        assert!(
            !reached.load(SeqCst),
            "and writes nothing to the retired window"
        );
    }
}
