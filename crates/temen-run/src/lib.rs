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
    CapPageMap, GuestMem, Host, HostProc, HostProcGrant, NodeRef, ProcHandler, RegionBacking,
    StreamRole, Trap,
};
// `SharedBacking` is implemented by the per-OS shared-mapping backing (unix `ShmBacking`, windows
// `WinShmBacking`) the JIT aliases into the window for §13.
#[cfg(any(unix, windows))]
use temen_interp::SharedBacking;
use temen_ir::errno::{EEXIST, EINVAL, ENOMEM};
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
pub mod posix;
mod runtime_bridge;
pub use held::hold;
pub use runtime_bridge::JitCodeCache;
#[doc(hidden)]
pub use runtime_bridge::{external_proc_adapter_calls, runtime_cutover_count};
pub use temen_kernel::{DomainControl, DomainId};
use temen_jit::{JitOutcome, TrapKind};
pub use temen_peval::{SpecArg, SpecConfig};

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
/// Optional run parameters for [`jit_cap_run_opts`] on `temen-runtime` (`Engine::Cranelift`).
#[derive(Default)]
pub struct JitCapOpts {
    /// Virtual reservation size `log2` (`0` = module's declared window size).
    pub reserved_log2: u8,
    /// §22 Guest-JIT `call.dyn` table reservation `log2` (`0` = none).
    pub table_reserve_log2: u8,
    /// Optional explicit fuel limit (`None` = [`temen_interp::DEFAULT_FUEL`]).
    pub fuel: Option<u64>,
    /// Optional async freeze trigger for durable runs.
    pub freeze: Option<std::sync::Arc<temen_jit::FreezeController>>,
    /// Optional callback invoked when each domain is created (e.g. external kill/interrupt/upcall).
    pub on_domain_created: Option<
        std::sync::Arc<dyn Fn(DomainId, DomainControl) + Send + Sync>,
    >,
    /// Optional compiled code cache.
    pub code_cache: Option<JitCodeCache>,
}

/// [`jit_cap_run`] with explicit [`JitCapOpts`] (custom fuel, external domain control, code cache).
pub fn jit_cap_run_opts(
    m: &Module,
    entry: u32,
    args: &[i64],
    init: &temen_interp::MemLayout,
    host: &mut Host,
    opts: JitCapOpts,
) -> Result<(JitOutcome, temen_interp::MemLayout), temen_jit::JitError> {
    runtime_bridge::jit_cap_run_on_runtime(m, entry, args, init, host, opts)
}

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
    jit_cap_run_opts(
        m,
        entry,
        args,
        init,
        host,
        JitCapOpts {
            reserved_log2,
            table_reserve_log2,
            freeze,
            ..JitCapOpts::default()
        },
    )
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
    entry: u32,
    /// Auto-compact once `session.jit_code_bytes() >= watermark` **code bytes** (checked after each
    /// prompt, at the quiescent point). `0` disables auto-compaction (the embedder may still call
    /// [`Self::compact`] by hand).
    watermark: usize,
    /// Whether to clear suspended fibers between prompts (`#3020`): `true` for standard runs where
    /// fibers end with their prompt, `false` when the host opted into fiber-hosting §22 units
    /// (`Host::jit_hosts_fibers`).
    clear_fibers: bool,
    session: temen_runtime::DomainSession,
    std_pb: Arc<temen_runtime::StdPowerbox>,
    /// Preserved embedder `Host` so [`Self::into_host`] returns it with captured stdout/stderr.
    host: Host,
    /// Cached low [`SESSION_SNAP`] bytes of the session's live guest window for [`Self::window`].
    window: Vec<u8>,
    /// How many times this session has compacted (observability / tests).
    compactions: usize,
}

/// The window snapshot span returned by [`JitSession::window`].
const SESSION_SNAP: usize = 1 << 18;

impl JitSession {
    /// Build a session that **takes ownership** of `host`: compile `base` (entry `entry`) once on
    /// `temen-runtime` (`Engine::Cranelift`) with `table_reserve_log2` §22 install slots and
    /// `watermark`-triggered quiescent compaction (`0` = manual only). Recover the host (with
    /// captured stdout/stderr) via [`Self::into_host`].
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        base: &Module,
        entry: u32,
        reserved_log2: u8,
        table_reserve_log2: u8,
        _domain: u32,
        watermark: usize,
        mut host: Host,
    ) -> Result<JitSession, temen_jit::JitError> {
        let (cfg, std_pb) = crate::runtime_bridge::translate_host_to_runtime(
            base,
            reserved_log2,
            table_reserve_log2,
            temen_interp::DEFAULT_FUEL,
            false,
            &mut host,
        )?;
        let engine = temen_runtime::compile_cranelift(base)
            .map_err(|e| temen_jit::JitError::Backend(format!("temen-runtime compile: {e}")))?;
        let session = temen_runtime::DomainSession::new(engine, cfg)
            .map_err(|t| temen_jit::JitError::Backend(format!("DomainSession::new: {t:?}")))?;
        crate::runtime_bridge::note_cutover();
        let window = session.read_window(0, SESSION_SNAP);
        let clear_fibers = !host.jit_hosts_fibers();
        Ok(JitSession {
            entry,
            watermark,
            clear_fibers,
            session,
            std_pb,
            host,
            window,
            compactions: 0,
        })
    }

    /// Run the guest entry on `args` over the persistent live window, then auto-compact if the
    /// code-byte watermark is reached. Returns the prompt's [`JitOutcome`]; the cached window
    /// prefix is refreshed for [`Self::window`].
    pub fn run_prompt(&mut self, args: &[i64]) -> Result<JitOutcome, temen_jit::JitError> {
        self.session
            .reset_prompt_activation(temen_interp::DEFAULT_FUEL, self.clear_fibers);
        crate::runtime_bridge::note_cutover();
        let out = self.session.call_func(self.entry, args);
        self.window = self.session.read_window(0, SESSION_SNAP);
        let jit_out = match out.exit {
            temen_kernel::ContextExit::Returned(v) => JitOutcome::Returned(v),
            temen_kernel::ContextExit::Exited(c) => JitOutcome::Exited(c),
            temen_kernel::ContextExit::Trapped(t) => JitOutcome::Trapped(
                TrapKind::from_code(t.code() as u32).unwrap_or(TrapKind::ThreadFault),
            ),
        };
        if self.watermark != 0 && self.session.jit_code_bytes() >= self.watermark {
            self.compact()?;
        }
        Ok(jit_out)
    }

    /// Force a quiescent §22 compaction now (dropping every dead compiled unit neither held by a
    /// live `JitCode` handle nor occupying an installed `call.dyn` slot).
    pub fn compact(&mut self) -> Result<(), temen_jit::JitError> {
        let _ = self.session.compact_jit();
        self.compactions += 1;
        Ok(())
    }

    /// Recover the owned `Host` (with captured stdout/stderr) after the session ends.
    pub fn into_host(mut self) -> Host {
        self.host
            .stdout
            .extend_from_slice(&self.std_pb.take_stdout());
        self.host
            .stderr
            .extend_from_slice(&self.std_pb.take_stderr());
        self.host
    }

    /// Seed `bytes` into the live guest window at `off` before the next prompt (clamped to the
    /// carried window span).
    pub fn seed_window(&mut self, off: usize, bytes: &[u8]) {
        let end = (off + bytes.len()).min(self.window.len());
        if off < end {
            let slice = &bytes[..end - off];
            self.window[off..end].copy_from_slice(slice);
            let _ = self.session.seed_window(off, slice);
        }
    }

    /// The carried guest window (low [`SESSION_SNAP`] bytes) as of the last prompt.
    pub fn window(&self) -> &[u8] {
        &self.window
    }

    /// Current code-arena occupancy in **code bytes** across retained §22 guest-JIT units — the
    /// quantity the `watermark` is compared against.
    pub fn occupancy(&self) -> usize {
        self.session.jit_code_bytes()
    }

    /// How many auto/manual compactions have run over this session's life.
    pub fn compactions(&self) -> usize {
        self.compactions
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
}

#[cfg(any(unix, windows))]
use temen_ir::PageState;

#[cfg(any(unix, windows))]
impl MprotectWindow {
    /// Wrap the JIT window `[base, base+mapped)` (backed) inside a `reserved` mask domain with a
    /// **private** fresh page map — for a one-off view.
    pub fn new(base: *mut u8, mapped: u64, reserved: u64) -> MprotectWindow {
        Self::new_shared(base, mapped, reserved, CapPageMap::default())
    }

    /// Like [`MprotectWindow::new`], but with a **shared** page map.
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
        }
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
    pub fn set_null_guard(&mut self, guard: u64) {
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
    /// ranges), as the interpreter's `init_data` records them in its own page map.
    pub fn seed_readonly(&mut self, ro: &[[u64; 2]]) {
        let guard = self.null_guard / self.page;
        let prefix = self.mapped.div_ceil(self.page);
        let mut map = self.prot.lock();
        for &[start, end] in ro.iter().filter(|r| r[1] > r[0]) {
            for page in (start / self.page).max(guard)..end.div_ceil(self.page).min(prefix) {
                map.entry(page).or_insert(PageState::Ro);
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
    }
    /// Clear one page back to the region default (absent).
    fn prot_clear(&self, page: u64) {
        self.prot.lock().remove(&page);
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
    inner: runtime_bridge::RuntimeCoopSession,
}

impl CoopSession {
    /// Run until the session idles on external input ([`SessionStep::Idle`]), waits on a
    /// host-answered call ([`SessionStep::CapPark`]) or finishes ([`SessionStep::Done`]); a fatal
    /// trap is the `Err` (§5 detect-and-kill).
    pub fn pump(&mut self) -> Result<SessionStep, String> {
        self.inner.pump()
    }

    /// #2557 — `ns` of the embedder's time has passed since the session went
    /// [`SessionStep::Idle`]: the run's waits that time reaches time out at the next
    /// [`pump`](Self::pump).
    pub fn pass_time(&mut self, ns: u64) {
        self.inner.pass_time(ns);
    }

    /// The session's kernel [`temen_kernel::WaitIndex`], for waking external waitables.
    pub fn waits(&self) -> Arc<temen_kernel::WaitIndex> {
        self.inner.waits()
    }

    /// Answer a parked declared host capability call (`SessionStep::CapPark { id }`) and wake the
    /// waiting guest context.
    pub fn answer_cap(&self, id: u64, value: i64) -> bool {
        self.inner.answer_cap(id, value)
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
/// (one line at a time) and a flushing stdout tee directly onto `temen-runtime`'s [`StdPowerbox`].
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
        limits,
        stdin: Vec::new(),
        memory_size_log2: None,
        args: args.iter().map(|s| s.to_vec()).collect(),
        env: env.iter().map(|s| s.to_vec()).collect(),
        ..RunConfig::default()
    };
    let args_blob = config.args_blob()?;
    runtime_bridge::try_run_instance_native_with_stdio(
        Backend::Jit,
        &inst,
        module,
        &config,
        args_blob,
        &[],
        false,
        true,
    )
    .ok_or_else(|| "module outside native temen-runtime engines".to_string())?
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
        if has_service_point(&module)
            || (!module.impl_exports.is_empty() && builds_detached_children(&module))
            || module.funcs.iter().any(|f| f.uses_concurrency())
        {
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
    /// Optional explicit root domain [`temen_runtime::Attestation`] stamped before entry (`None`
    /// keeps the default attestation).
    pub attestation: Option<temen_runtime::Attestation>,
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
            attestation: None,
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

/// #2268 — a run whose activation the process's pool of mappings cannot hold
/// ([`temen_interp::maps_pool`]): it never starts, its main vCPU refused, as every engine reports it.
fn no_room_for_run() -> String {
    format!(
        "guest trapped ({:?}) — the process has no room for this run's mappings",
        TrapKind::ThreadFault
    )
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

    /// A per-op forkable POSIX [`HostCap`]: grants an individual forkable entry per op on
    /// `Backend::TreeWalk` (exercising `#1644`'s per-entry fork-factory coalescing) and routes
    /// natively onto `temen-runtime`'s `PosixCapHandler` on `Backend::Bytecode` and `Backend::Jit`.
    pub fn posix_op_forkable(
        posix: &temen_posix::Posix,
        op: u32,
        make: impl Fn() -> (HostProc, temen_interp::CapState) + Send + Sync + 'static,
    ) -> HostCap {
        let mut cap =
            Self::host_proc_forkable(op, move |_| make(), temen_posix::cap_fork_factory(posix));
        cap.runtime_grant = Some(runtime_bridge::RuntimeGrant::PosixOp {
            posix: posix.clone(),
            op,
        });
        cap
    }

    /// One end of a pre-granted core pipe (`cap_id::STREAM`) backed by a shared `pipe_group`
    /// identifier: calls with the same `(pipe_group, is_write)` bind to the exact same pipe-end
    /// handle (so `write` and `close` share one write end), and calls with the same `pipe_group`
    /// share one underlying pipe on both `temen-runtime` and `Backend::TreeWalk`.
    pub fn pipe_end(
        pipe_group: u64,
        shared_legacy: &Arc<Mutex<Option<(i32, i32)>>>,
        is_write: bool,
        op: u32,
    ) -> HostCap {
        let shared = Arc::clone(shared_legacy);
        let mut cap = Self::custom(cap_id::STREAM, op, move |h, _| {
            let (w, r) = *shared
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .get_or_insert_with(|| h.grant_pipe());
            if is_write {
                w
            } else {
                r
            }
        });
        cap.runtime_grant = Some(runtime_bridge::RuntimeGrant::PipeEnd {
            pipe_group,
            is_write,
            op,
        });
        cap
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

    /// A host-answered capability backed by `temen-runtime`'s [`temen_runtime::DeclaredCapHub`]:
    /// calling it parks the guest and surfaces [`SessionStep::CapPark`] from [`CoopSession::pump`],
    /// and [`CoopSession::answer_cap`] (or [`temen_runtime::DeclaredCapHub::provide_cap`]) resumes
    /// it with the host's answer.
    pub fn declared_cap(
        hub: Arc<temen_runtime::DeclaredCapHub>,
        name: impl Into<String>,
        op: u32,
    ) -> HostCap {
        HostCap {
            type_id: cap_id::HOST_PROC,
            op,
            grant: Arc::new(|_, _| -1),
            unbound: false,
            offer: None,
            iface: None,
            runtime_grant: Some(runtime_bridge::RuntimeGrant::DeclaredCap {
                hub,
                name: name.into(),
                op,
            }),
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
        let owned = self.window_override(config);
        let m = owned.as_ref().unwrap_or(&self.module);
        let inner = runtime_bridge::RuntimeCoopSession::open(self, m, config, extra_caps)?;
        Ok(CoopSession { inner })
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

        // Stage 3b-6: route `Bytecode` and `Jit` unconditionally onto `temen-runtime` when no
        // legacy `&mut Host` setup hook is provided — zero silent fallback to `temen_interp::Host`.
        if host_setup.is_none() && !matches!(backend, Backend::TreeWalk) {
            return runtime_bridge::try_run_instance_native(
                backend, self, m, config, args_blob, extra_caps, false,
            )
            .ok_or_else(|| {
                format!("run_with_caps on {backend:?} requires an unmigrated HostCap::custom")
            })?;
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
        let mut rt_notes: Vec<String> = Vec::new();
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
            Backend::Jit => match runtime_bridge::run_host_on_runtime(
                m,
                &[],
                &mut host,
                &config.limits,
                init_mem.as_deref(),
                config.jit_code.as_ref(),
            ) {
                Ok((o, notes)) => {
                    rt_notes = notes;
                    Ok(o)
                }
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
        let mut notes = host.take_notes();
        notes.extend(rt_notes);
        Ok(Run {
            outcome,
            stdout: host.take_stdout(),
            stderr: host.take_stderr(),
            notes,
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
        let args_blob = config.args_blob()?;

        runtime_bridge::try_run_instance_native(
            Backend::Bytecode,
            self,
            m,
            config,
            args_blob,
            extra_caps,
            true,
        )
        .ok_or_else(|| "module is outside the parallel engine's subset".to_string())?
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

        // Stage 3b-6: run the JIT lane unconditionally on `temen-runtime` (`Engine::Cranelift`).
        let jit_res = runtime_bridge::try_run_instance_native(
            Backend::Jit,
            self,
            m,
            config,
            args_blob,
            &[],
            true,
        )
        .ok_or_else(|| "JIT lane requires an unmigrated HostCap::custom".to_string())?;
        match (interp, jit_res) {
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
        }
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
        if let Some(att) = config.attestation {
            host.set_attestation(temen_interp::Attestation {
                tier: att.tier,
                window_exposed: att.window_exposed,
                freeze_exposed: att.freeze_exposed,
            });
        }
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

/// Run export `fidx` on `Backend::TreeWalk`, seeded from `init_mem`, returning its outcome and the
/// new window snapshot. `Backend::Bytecode` and `Backend::Jit` sessions always run on
/// `temen-runtime`'s [`runtime_bridge::RuntimeSession`].
fn run_capture_treewalk(
    m: &Module,
    fidx: FuncIdx,
    args: &[Value],
    init_mem: &[u8],
    host: &mut Host,
    limits: &Limits,
) -> Result<(Outcome, Vec<u8>), String> {
    let mut fuel = limits.fuel();
    let (r, snap) = run_capture_reserved_with_host(
        m,
        fidx,
        args,
        &mut fuel,
        init_mem,
        temen_ir::default_reserved_log2(),
        host,
    );
    Ok((outcome_from_interp(r)?, snap))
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
        let (outcome, new_snap) = run_capture_treewalk(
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

        if !matches!(backend, Backend::TreeWalk) {
            let rt =
                runtime_bridge::RuntimeSession::try_start(backend, self, &module, config, entry_sp)
                    .ok_or_else(|| {
                        format!(
                            "reactor Session on {backend:?} requires an unmigrated HostCap::custom"
                        )
                    })??;
            return Ok(Session {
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
        let (_init, snap) = run_capture_treewalk(&module, 0, &[], &[], &mut host, &config.limits)?;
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

