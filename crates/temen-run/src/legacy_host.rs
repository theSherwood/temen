//! Legacy `temen-interp::Host` compatibility APIs (`jit_cap_run*`, `grant_jit*`, `MprotectWindow`,
//! `new_shared_region`, `new_file_region`). Gated behind `legacy-host` and retired in Stage 3c-B4.

use core::ffi::c_void;
use std::collections::BTreeMap;
use std::sync::Arc;
#[cfg(any(unix, windows))]
use temen_interp::SharedBacking;
use temen_interp::{host_page_size, CapPageMap, GuestMem, Host, RegionBacking, Trap};
use temen_ir::errno::{EEXIST, EINVAL, ENOMEM};
use temen_ir::Module;
use temen_jit::{JitOutcome, TrapKind};

use crate::{fs, runtime_bridge, Descriptor, DomainControl, DomainId, JitCodeCache};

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
    pub on_domain_created: Option<std::sync::Arc<dyn Fn(DomainId, DomainControl) + Send + Sync>>,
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

/// [`jit_cap_run_opts`] targeting `temen-runtime` (`Engine::Bytecode`, `mode`).
pub fn bytecode_cap_run_opts(
    m: &Module,
    entry: u32,
    args: &[i64],
    init: &temen_interp::MemLayout,
    host: &mut Host,
    opts: JitCapOpts,
    mode: temen_runtime::RunMode,
) -> Result<(JitOutcome, temen_interp::MemLayout), temen_jit::JitError> {
    runtime_bridge::cap_run_on_runtime_mode(m, entry, args, init, host, opts, Some(mode))
}

/// Run `m` on `temen-runtime` (`Engine::Bytecode`, Cooperative) over a legacy `&mut Host`,
/// syncing outputs and remaining fuel back onto `host`/`fuel`.
pub fn bytecode_cap_run(
    m: &Module,
    entry: u32,
    args: &[temen_ir::Value],
    fuel: &mut u64,
    host: &mut Host,
) -> Option<Result<Vec<temen_ir::Value>, temen_interp::Trap>> {
    bytecode_cap_run_mode(
        m,
        entry,
        args,
        fuel,
        None,
        None,
        host,
        temen_runtime::RunMode::Cooperative,
    )
    .map(|(r, _)| r)
}

/// Run `m` on `temen-runtime` (`Engine::Bytecode`, Parallel) over a legacy `&mut Host`.
pub fn bytecode_cap_run_parallel(
    m: &Module,
    entry: u32,
    args: &[temen_ir::Value],
    fuel: &mut u64,
    host: &mut Host,
) -> Option<Result<Vec<temen_ir::Value>, temen_interp::Trap>> {
    bytecode_cap_run_mode(
        m,
        entry,
        args,
        fuel,
        None,
        None,
        host,
        temen_runtime::RunMode::Parallel,
    )
    .map(|(r, _)| r)
}

/// Run `m` on `temen-runtime` (`Engine::Bytecode`, `mode`) starting from optional `init_bytes` and
/// `reserved_log2`, returning the result and the captured post-run dense window bytes.
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub fn bytecode_cap_run_capture(
    m: &Module,
    entry: u32,
    args: &[temen_ir::Value],
    fuel: &mut u64,
    init_bytes: &[u8],
    reserved_log2: u8,
    host: &mut Host,
    mode: temen_runtime::RunMode,
) -> Option<(Result<Vec<temen_ir::Value>, temen_interp::Trap>, Vec<u8>)> {
    let init =
        (!init_bytes.is_empty()).then(|| temen_interp::MemLayout::image(init_bytes.to_vec()));
    let (res, layout) =
        bytecode_cap_run_mode(m, entry, args, fuel, init, Some(reserved_log2), host, mode)?;
    Some((res, layout.to_dense().0))
}

/// Translate a legacy [`Host`] into a `temen-runtime` [`temen_runtime::RunConfig`] and
/// [`temen_runtime::StdPowerbox`] for parity/session drivers (`RuntimeDebugSession`, `CoopPump`,
/// `DomainSession`).
pub fn bridge_host_for_runtime(
    m: &Module,
    reserved_log2: u8,
    fuel_limit: u64,
    host: &mut Host,
) -> Result<
    (
        temen_runtime::RunConfig,
        std::sync::Arc<temen_runtime::StdPowerbox>,
    ),
    temen_jit::JitError,
> {
    let table_reserve_log2 = host.jit_table_log2();
    let (mut cfg, std_pb, _stolen) = runtime_bridge::translate_host_to_runtime(
        m,
        reserved_log2,
        table_reserve_log2,
        fuel_limit,
        false,
        true,
        host,
    )?;
    for (_ticket, export, op, req_args) in host.drain_svc_queue() {
        cfg.initial_svc_requests
            .push(temen_runtime::InitialSvcRequest {
                export_idx: export,
                op,
                args: req_args,
                reply_slot: std::sync::Arc::new(std::sync::Mutex::new(None)),
            });
    }
    Ok((cfg, std_pb))
}

#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn bytecode_cap_run_mode(
    m: &Module,
    entry: u32,
    args: &[temen_ir::Value],
    fuel: &mut u64,
    init: Option<temen_interp::MemLayout>,
    reserved_log2: Option<u8>,
    host: &mut Host,
    mode: temen_runtime::RunMode,
) -> Option<(
    Result<Vec<temen_ir::Value>, temen_interp::Trap>,
    temen_interp::MemLayout,
)> {
    let mut slots = Vec::with_capacity(args.len());
    for v in args {
        match *v {
            temen_ir::Value::I32(x) => slots.push(i64::from(x)),
            temen_ir::Value::I64(x) => slots.push(x),
            temen_ir::Value::F32(x) => slots.push(i64::from(x.to_bits() as i32)),
            temen_ir::Value::F64(x) => slots.push(x.to_bits() as i64),
            temen_ir::Value::Ref(x) => slots.push(x as i64),
            temen_ir::Value::V128(_) => return None,
        }
    }
    let win_len = m.memory.map_or(0, |mc| 1usize << mc.size_log2);
    let init = init.unwrap_or_else(|| temen_interp::MemLayout::image(vec![0u8; win_len]));
    let reserved = reserved_log2
        .unwrap_or_else(temen_ir::default_reserved_log2)
        .max(m.memory.map_or(0, |mc| mc.size_log2));
    let opts = JitCapOpts {
        reserved_log2: reserved,
        table_reserve_log2: host.jit_table_log2(),
        fuel: Some(*fuel),
        ..JitCapOpts::default()
    };
    let (outcome, layout) =
        runtime_bridge::cap_run_on_runtime_mode(m, entry, &slots, &init, host, opts, Some(mode))
            .ok()?;
    *fuel = host.fuel_left();
    let results_ty = m
        .funcs
        .get(entry as usize)
        .map(|f| f.results.as_slice())
        .unwrap_or(&[]);
    let res = match outcome {
        JitOutcome::Returned(vals) => Ok(vals
            .into_iter()
            .enumerate()
            .map(|(i, raw)| match results_ty.get(i) {
                Some(temen_ir::ValType::I32) => temen_ir::Value::I32(raw as i32),
                Some(temen_ir::ValType::F32) => temen_ir::Value::F32(f32::from_bits(raw as u32)),
                Some(temen_ir::ValType::F64) => temen_ir::Value::F64(f64::from_bits(raw as u64)),
                Some(temen_ir::ValType::Ref) => temen_ir::Value::Ref(raw as u64),
                _ => temen_ir::Value::I64(raw),
            })
            .collect()),
        JitOutcome::Exited(code) => Err(temen_interp::Trap::Exit(code)),
        JitOutcome::Trapped(k) => {
            Err(temen_interp::Trap::from_code(k.code()).unwrap_or(temen_interp::Trap::Malformed))
        }
        _ => Err(temen_interp::Trap::Malformed),
    };
    Some((res, layout))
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
        let (cfg, std_pb, _stolen_procs) = crate::runtime_bridge::translate_host_to_runtime(
            base,
            reserved_log2,
            table_reserve_log2,
            temen_interp::DEFAULT_FUEL,
            false,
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
