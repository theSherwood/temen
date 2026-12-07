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

use std::collections::HashMap;
use std::sync::Arc;
#[cfg(feature = "legacy-host")]
use std::sync::Mutex;
#[cfg(feature = "legacy-host")]
use temen_interp::{Host, HostProc, HostProcGrant, NodeRef, ProcHandler, StreamRole, Trap};
#[cfg(feature = "legacy-host")]
use temen_ir::FuncType;
use temen_ir::{cap_id, FuncIdx, Module, ValType};

// Re-export the canonical value & memory-event types so embedders need not depend on `temen-ir`.
pub use temen_ir::{MemEvent, Value};
// Re-export the mem-hook instrumentation stats so [`Instance::mem_hook_stats`] consumers need not
// also depend on `temen-opt`.
pub use temen_opt::instrument::MemHookStats;
mod descriptors;
use descriptors::Descriptor;
pub use descriptors::{new_runtime_shared_region, raise_descriptor_limit};
pub mod exec;
pub mod fs;
#[cfg(feature = "legacy-host")]
mod held;
#[cfg(feature = "legacy-host")]
mod legacy_host;
#[cfg(feature = "legacy-host")]
pub use legacy_host::*;
pub mod posix;
mod runtime_bridge;

/// Forward-only debugger & state-capture inspector over `temen-runtime::RuntimeDebugSession`
/// (`Engine::Bytecode`), replacing retired `temen_interp::Inspector` for programmatic capture.
pub mod debug {
    pub use temen_kernel::Trap;
    pub use temen_runtime::debug::{
        DebugInspector as Inspector, DebugValue as Value, DebugVarValue as VarValue,
        InspectorStop as Stop, ModulePc as IrPc, SourceLoc, StopReason, WatchId, WatchKind,
    };
}
#[cfg(feature = "legacy-host")]
pub use held::hold;
#[doc(hidden)]
pub use runtime_bridge::{external_proc_adapter_calls, runtime_cutover_count};
pub use runtime_bridge::{last_twin_traps, JitCodeCache};
use temen_jit::TrapKind;
pub use temen_kernel::{DomainControl, DomainId};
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
        stdin: stdin.to_vec(),
        memory_size_log2: None,
        args: args.iter().map(|s| s.to_vec()).collect(),
        env: env.iter().map(|s| s.to_vec()).collect(),
        ..RunConfig::default()
    };
    inst.run_with_caps(Backend::Jit, &config, &[])
}

/// [`run_powerbox_cfg`] plus a **host setup hook** ([`Instance::run_with_caps_and_host`]).
#[cfg(feature = "legacy-host")]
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

#[cfg(feature = "legacy-host")]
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
#[cfg(feature = "legacy-host")]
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
    let s = temen_ir::seams::scan_seams(&m.funcs);
    let serve_qualifies = s.has_svc && !s.svc_park_veto();
    !temen_jit::admits(m) || (module_serves(m) && !serve_qualifies && !module_nests(m))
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
pub fn nim_posix_imports(module: &Module, posix: &temen_posix::Posix) -> (Imports, Vec<String>) {
    let mut imports = Imports::new();
    let mut unbound = Vec::new();
    for imp in &module.imports {
        let cap = if let Some(c) = temen_posix::resolve_import(&imp.name) {
            HostCap::posix_op(posix, c.op)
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
    (imports, unbound)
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
    pub commands: &'a [(Arc<Module>, Vec<String>)],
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
    argv: &[String],
    exec: &ExecGrants,
    backend: Backend,
    jit_code: Option<&JitCodeCache>,
    cpus: Option<usize>,
) -> Result<Outcome, String> {
    let (_imports, unbound) = nim_posix_imports(&module, posix);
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
    runtime_bridge::run_nim_noc_native(&module, posix, argv, exec, backend, jit_code, cpus)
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
#[cfg(feature = "legacy-host")]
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
#[cfg(feature = "legacy-host")]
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

/// Which execution backend a run targets. Both honour the same [`RunConfig`]; the differential
/// oracle ([`Instance::run_diff`]) cross-checks `Bytecode` against `Jit`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Backend {
    /// The bytecode engine (`temen-runtime` / `Engine::Bytecode`).
    Bytecode,
    /// The Cranelift JIT (`temen-runtime` / `Engine::Cranelift`).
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
        self.fuel.unwrap_or(temen_kernel::DEFAULT_FUEL)
    }

    /// #2113 — set the root's grant on `host`: its own node's `mem`, `channel`, `spawn` and `maps`
    /// ceilings.
    #[cfg(feature = "legacy-host")]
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

    #[cfg(feature = "legacy-host")]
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

/// A host capability offered to a module's named import (wasm-style import matching, §7). It carries
/// the `(type_id, op)` the guest's `call.sym "<name>"` lowers to *and* a re-grantable action that
/// mints the backing handle on a [`Host`]. Re-grantable (a plain `Fn`, not `FnOnce`) because the
/// differential wrapper grants it on **two** hosts (interpreter + JIT) which must agree; grants are
/// deterministic, so granting in the same order on both yields the same handle value.
/// The re-grantable grant action a [`HostCap`] carries: `(host, window_size) -> handle`. The window
/// size serves window-scoped caps (e.g. `AddressSpace`); most ignore it. `Arc` + `Send`/`Sync` so a
/// `HostCap` is cheap to clone and the differential wrapper can grant it on either backend's host.
#[cfg(feature = "legacy-host")]
type GrantFn = Arc<dyn Fn(&mut Host, u64) -> i32 + Send + Sync>;

/// One grouped host-cap slot's post-binding fixups (`grant_caps`): its import index, the frozen
/// consumer→native op remap, and the requirement set (names + sigs) retained for `import.attach`.
#[cfg(feature = "legacy-host")]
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

/// Thin `temen_interp::GuestMem` -> `temen_kernel::GuestMem` adapter used ONLY by the temporary
/// Stage-3c-B2 `Host` compatibility bridges (`run_with_caps_and_host`, `fs::mem_fs_shared_factory`,
/// `fs::grant_vm_fs`). Never constructed on native `temen-runtime` (`Bytecode` / `Jit`) runs.
#[cfg(feature = "legacy-host")]
struct InterpMemAsKernelMem<'a>(std::sync::Mutex<&'a mut dyn temen_interp::GuestMem>);

// SAFETY: `InterpMemAsKernelMem` is constructed on the stack strictly for the duration of one
// synchronous `CapHandler::call` invocation on a legacy `Host` thread, and the inner `Mutex`
// serializes all accesses to the borrowed `GuestMem`. Every `temen_interp::GuestMem`
// (`Mem`, `SoleMem`, `WindowMem`, `RecordingMem`) holds only owned memory/buffers with no `!Send`
// thread-local state.
#[cfg(feature = "legacy-host")]
unsafe impl Send for InterpMemAsKernelMem<'_> {}
#[cfg(feature = "legacy-host")]
unsafe impl Sync for InterpMemAsKernelMem<'_> {}

#[cfg(feature = "legacy-host")]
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

    fn read_vec(&self, offset: u64, len: u64) -> Result<Vec<u8>, temen_kernel::Trap> {
        self.0
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .read_bytes(offset, len)
            .ok_or(temen_kernel::Trap::MemoryFault)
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

#[cfg(feature = "legacy-host")]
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

#[cfg(feature = "legacy-host")]
struct SharedMemAsInterpBacking {
    mem: temen_runtime::SharedMem,
    outside_writers: bool,
}

#[cfg(feature = "legacy-host")]
impl temen_interp::SharedBacking for SharedMemAsInterpBacking {
    fn size(&self) -> u64 {
        self.mem.len()
    }
    fn read_byte(&self, off: u64) -> u8 {
        let mut b = [0u8; 1];
        self.mem.read_into(off, &mut b);
        b[0]
    }
    fn write_byte(&self, off: u64, b: u8) {
        self.mem.write_from(off, &[b]);
    }
    fn atomic(&self, off: u64, width: u32, f: &mut dyn FnMut(u64) -> Option<u64>) -> u64 {
        loop {
            let old = self.mem.atomic_load(off, width);
            match f(old) {
                None => return old,
                Some(new) => {
                    if self.mem.atomic_cmpxchg(off, width, old, new) == old {
                        return old;
                    }
                }
            }
        }
    }
    fn os_fd(&self) -> Option<i32> {
        self.mem.os_fd()
    }
    fn os_section(&self) -> Option<isize> {
        self.mem.os_section()
    }
    fn outside_writers(&self) -> bool {
        self.outside_writers
    }
}

#[cfg(feature = "legacy-host")]
pub(crate) fn cap_handler_as_host_proc(handler: Arc<dyn temen_runtime::CapHandler>) -> HostProc {
    Box::new(
        move |op: u32,
              args: &[i64],
              out: &mut [i64],
              mem: Option<&mut dyn temen_interp::GuestMem>,
              minter: Option<&mut dyn temen_interp::RegionMinter>| {
            let adapter = mem.map(|m| InterpMemAsKernelMem(std::sync::Mutex::new(m)));
            let mem_arg: Option<&dyn temen_kernel::GuestMem> =
                adapter.as_ref().map(|a| a as &dyn temen_kernel::GuestMem);
            match handler.call_ex(
                temen_kernel::DomainId(0),
                temen_kernel::ContextId(0),
                0,
                cap_id::HOST_PROC,
                op,
                args,
                mem_arg,
            ) {
                temen_runtime::CapResult::Kernel(temen_kernel::CapOutcome::Ready(vals)) => {
                    temen_interp::put_results(out, &vals)
                }
                temen_runtime::CapResult::ReadyInline(vals, len) => {
                    let n = usize::from(len).min(vals.len());
                    temen_interp::put_results(out, &vals[..n])
                }
                temen_runtime::CapResult::MintSharedRegion {
                    mem,
                    outside_writers,
                } => {
                    let val = match minter {
                        Some(m) => m.grant_region(Arc::new(SharedMemAsInterpBacking {
                            mem,
                            outside_writers,
                        })) as i64,
                        None => temen_ir::errno::EINVAL,
                    };
                    temen_interp::put_results(out, &[val])
                }
                temen_runtime::CapResult::Kernel(temen_kernel::CapOutcome::Trap(t)) => {
                    Err(map_kernel_trap_to_interp(t))
                }
                _ => Err(temen_interp::Trap::CapFault),
            }
        },
    )
}

#[derive(Clone)]
pub struct HostCap {
    type_id: u32,
    #[cfg_attr(not(feature = "legacy-host"), allow(dead_code))]
    op: u32,
    #[cfg(feature = "legacy-host")]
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
    #[cfg(feature = "legacy-host")]
    offer: Option<OfferBinding>,
    /// §3.5 (IMPORTS.md): a **grouped host-native provider** — the slot binds a *whole
    /// interface* served by one host handle, its ops in the handle's native op order. When set,
    /// `grant` mints the handle and this shape (op names + signatures) is coverage-matched
    /// against the consumer's grouped requirement at instantiation. Built by [`HostCap::iface`].
    #[cfg(feature = "legacy-host")]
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
    /// names and signatures by hand — e.g. `IfaceShape::builtin(temen_ir::cap_id::STREAM)` for a
    /// host stream. Returns `None` for a built-in that is not pre-seeded (handle-typed built-ins,
    /// `HOST_PROC`) or an unknown id.
    pub fn builtin(id: u32) -> Option<IfaceShape> {
        use temen_ir::{FuncType, ValType};
        match id {
            cap_id::STREAM => {
                let rw = FuncType {
                    params: vec![ValType::I64, ValType::I64],
                    results: vec![ValType::I64],
                };
                let unit = FuncType {
                    params: vec![],
                    results: vec![],
                };
                Some(
                    IfaceShape::new()
                        .op("read", rw.clone())
                        .op("write", rw)
                        .op("close", unit),
                )
            }
            cap_id::EXIT => Some(IfaceShape::new().op(
                "exit",
                FuncType {
                    params: vec![ValType::I32],
                    results: vec![],
                },
            )),
            _ => None,
        }
    }
}

/// The state a [`HostCap::offer_func`] carries: the offering module's function table and the
/// offer's per-op funcidx list (both shared, cheap to clone per host), plus which op this
/// import name selects.
#[cfg(feature = "legacy-host")]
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
#[cfg(feature = "legacy-host")]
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
#[cfg(feature = "legacy-host")]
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

#[cfg(feature = "legacy-host")]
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

    /// A [`SharedHostProc`] backed by a [`temen_posix::Posix`] personality: routes natively onto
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
    /// Construct a native `temen-runtime` [`HostCap`] (zero `temen_interp::Host` closure).
    pub(crate) fn from_runtime(
        type_id: u32,
        op: u32,
        runtime_grant: runtime_bridge::RuntimeGrant,
    ) -> HostCap {
        HostCap {
            type_id,
            op,
            #[cfg(feature = "legacy-host")]
            grant: Arc::new(|_, _| -1),
            unbound: false,
            #[cfg(feature = "legacy-host")]
            offer: None,
            #[cfg(feature = "legacy-host")]
            iface: None,
            runtime_grant: Some(runtime_grant),
        }
    }

    /// A per-op native POSIX [`HostCap`] backed by a shared [`temen_posix::Posix`] personality.
    pub fn posix_op(posix: &temen_posix::Posix, op: u32) -> HostCap {
        Self::from_runtime(
            cap_id::HOST_PROC,
            op,
            runtime_bridge::RuntimeGrant::PosixOp {
                posix: posix.clone(),
                op,
            },
        )
    }

    #[cfg(feature = "legacy-host")]
    pub fn install(&self, host: &mut Host, win: u64) -> i32 {
        (self.grant)(host, win)
    }

    /// A `Stream` write endpoint (stdout): `write(buf, len)` is op 1.
    pub fn stdout() -> HostCap {
        HostCap {
            type_id: cap_id::STREAM,
            op: 1,
            #[cfg(feature = "legacy-host")]
            grant: Arc::new(|h, _| h.grant_stream(StreamRole::Out)),
            unbound: false,
            #[cfg(feature = "legacy-host")]
            offer: None,
            #[cfg(feature = "legacy-host")]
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
            #[cfg(feature = "legacy-host")]
            grant: Arc::new(|h, _| h.grant_stream(StreamRole::In)),
            unbound: false,
            #[cfg(feature = "legacy-host")]
            offer: None,
            #[cfg(feature = "legacy-host")]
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
            #[cfg(feature = "legacy-host")]
            grant: Arc::new(|h, _| h.grant_exit()),
            unbound: false,
            #[cfg(feature = "legacy-host")]
            offer: None,
            #[cfg(feature = "legacy-host")]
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
            #[cfg(feature = "legacy-host")]
            grant: Arc::new(|h, _| h.grant_clock()),
            unbound: false,
            #[cfg(feature = "legacy-host")]
            offer: None,
            #[cfg(feature = "legacy-host")]
            iface: None,
            runtime_grant: Some(runtime_bridge::RuntimeGrant::Std {
                type_id: cap_id::CLOCK,
                inner_handle: temen_runtime::std_caps::STD_HANDLE_CLOCK,
                op: 0,
            }),
        }
    }
    /// Whole-window memory authority (`AddressSpace` over the full window).
    pub fn memory(op: u32) -> HostCap {
        HostCap {
            type_id: cap_id::ADDRESS_SPACE,
            op,
            #[cfg(feature = "legacy-host")]
            grant: Arc::new(|h, _| h.grant_memory()),
            unbound: false,
            #[cfg(feature = "legacy-host")]
            offer: None,
            #[cfg(feature = "legacy-host")]
            iface: None,
            runtime_grant: Some(runtime_bridge::RuntimeGrant::AddressSpace { op }),
        }
    }

    /// Bounded `AddressSpace` capability over `[0, win)` (the module's declared window size).
    pub fn address_space(op: u32) -> HostCap {
        HostCap {
            type_id: cap_id::ADDRESS_SPACE,
            op,
            #[cfg(feature = "legacy-host")]
            grant: Arc::new(|h, win| h.grant_address_space(0, win)),
            unbound: false,
            #[cfg(feature = "legacy-host")]
            offer: None,
            #[cfg(feature = "legacy-host")]
            iface: None,
            runtime_grant: Some(runtime_bridge::RuntimeGrant::AddressSpaceWindow { op }),
        }
    }

    /// The §14 `Instantiator` capability (`spawn_detached`, `join`, `grant`, etc.).
    pub fn instantiator() -> HostCap {
        HostCap {
            type_id: cap_id::INSTANTIATOR,
            op: 0,
            #[cfg(feature = "legacy-host")]
            grant: Arc::new(|h, _| h.grant_instantiator()),
            unbound: false,
            #[cfg(feature = "legacy-host")]
            offer: None,
            #[cfg(feature = "legacy-host")]
            iface: None,
            runtime_grant: Some(runtime_bridge::RuntimeGrant::Instantiator),
        }
    }

    /// The §14 / `execve` `ModuleLoader` capability (`from_bytes` -> `Module` handle).
    pub fn module_loader() -> HostCap {
        HostCap {
            type_id: cap_id::MODULE_LOADER,
            op: 0,
            #[cfg(feature = "legacy-host")]
            grant: Arc::new(|h, _| grant_module_loader(h)),
            unbound: false,
            #[cfg(feature = "legacy-host")]
            offer: None,
            #[cfg(feature = "legacy-host")]
            iface: None,
            runtime_grant: Some(runtime_bridge::RuntimeGrant::ModuleLoader),
        }
    }

    /// A pre-verified `Module` capability (`cap_id::MODULE`) usable as a §14 child image or
    /// `exec_module` target.
    pub fn module(module: Arc<Module>) -> HostCap {
        #[cfg(feature = "legacy-host")]
        let m_legacy = Arc::clone(&module);
        HostCap {
            type_id: cap_id::MODULE,
            op: 0,
            #[cfg(feature = "legacy-host")]
            grant: Arc::new(move |h, _| h.grant_module(&m_legacy)),
            unbound: false,
            #[cfg(feature = "legacy-host")]
            offer: None,
            #[cfg(feature = "legacy-host")]
            iface: None,
            runtime_grant: Some(runtime_bridge::RuntimeGrant::Module(module)),
        }
    }

    /// A **host-defined** capability implemented directly as a `temen-runtime` [`CapHandler`]
    /// using `temen_kernel::GuestMem` — runs natively on `temen-runtime` (`Bytecode` and `Jit`)
    /// with zero `ExternalProcAdapter` or `temen_interp::HostProc` indirection.
    pub fn cap_handler(
        op: u32,
        make: impl Fn() -> Arc<dyn temen_runtime::CapHandler> + Send + Sync + 'static,
    ) -> HostCap {
        let make = Arc::new(make);
        let rt_make = Arc::clone(&make);
        HostCap {
            type_id: cap_id::HOST_PROC,
            op,
            #[cfg(feature = "legacy-host")]
            grant: Arc::new(move |h, _| {
                let fork: temen_interp::HostProcFork = Arc::new({
                    let make = Arc::clone(&make);
                    move |_pid| {
                        let proc_fn = cap_handler_as_host_proc(make());
                        Some(temen_interp::ForkedProc::shared(
                            ProcHandler::Minting(proc_fn),
                            temen_interp::CapState::Uncaptured,
                        ))
                    }
                });
                let proc_fn = cap_handler_as_host_proc(make());
                h.grant_host_proc(
                    HostProcGrant::new(
                        ProcHandler::Minting(proc_fn),
                        temen_interp::CapState::Uncaptured,
                    )
                    .forkable(fork),
                )
            }),
            unbound: false,
            #[cfg(feature = "legacy-host")]
            offer: None,
            #[cfg(feature = "legacy-host")]
            iface: None,
            runtime_grant: Some(runtime_bridge::RuntimeGrant::CapHandler {
                op,
                make: rt_make,
                shared_key: None,
            }),
        }
    }

    /// Legacy `HostProc` capability (retired in Stage 3c-B4).
    #[cfg(feature = "legacy-host")]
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

    /// Legacy forkable `HostProc` capability (retired in Stage 3c-B4).
    #[cfg(feature = "legacy-host")]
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

    /// Legacy shared `HostProc` slot (retired in Stage 3c-B4).
    #[cfg(feature = "legacy-host")]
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

    /// Legacy per-op forkable POSIX `HostCap` (use [`HostCap::posix_op`] instead).
    #[cfg(feature = "legacy-host")]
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
    /// share one underlying pipe on `temen-runtime`.
    pub fn pipe_end(pipe_group: u64, is_write: bool, op: u32) -> HostCap {
        Self::from_runtime(
            cap_id::STREAM,
            op,
            runtime_bridge::RuntimeGrant::PipeEnd {
                pipe_group,
                is_write,
                op,
            },
        )
    }

    /// Legacy mmap-capable `HostProc` (retired in Stage 3c-B4).
    #[cfg(feature = "legacy-host")]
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

    /// Legacy custom `Host` grant escape hatch (retired in Stage 3c-B4).
    #[cfg(feature = "legacy-host")]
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

    /// A host-answered capability backed by `temen-runtime`'s [`temen_runtime::DeclaredCapHub`].
    pub fn declared_cap(
        hub: Arc<temen_runtime::DeclaredCapHub>,
        name: impl Into<String>,
        op: u32,
    ) -> HostCap {
        Self::from_runtime(
            cap_id::HOST_PROC,
            op,
            runtime_bridge::RuntimeGrant::DeclaredCap {
                hub,
                name: name.into(),
                op,
            },
        )
    }

    /// PROCESS.md §5 — a **3-dimension `Budget`** (`fuel`, `mem`, `tasks`; `None` = unbounded).
    pub fn budget(fuel: Option<u64>, mem: Option<u64>, tasks: Option<u64>) -> HostCap {
        HostCap {
            type_id: cap_id::BUDGET,
            op: 0,
            #[cfg(feature = "legacy-host")]
            grant: Arc::new(move |h, _| {
                h.grant_budget(
                    fuel.map_or(-1, |v| v as i64),
                    mem.map_or(-1, |v| v as i64),
                    tasks.map_or(-1, |v| v as i64),
                )
            }),
            unbound: false,
            #[cfg(feature = "legacy-host")]
            offer: None,
            #[cfg(feature = "legacy-host")]
            iface: None,
            runtime_grant: Some(runtime_bridge::RuntimeGrant::Budget { fuel, mem, tasks }),
        }
    }

    /// PROCESS.md §5 — a **detached-spawn `Budget`** with a `mem` byte quota.
    pub fn detached_budget(mem: u64) -> HostCap {
        HostCap::budget(None, Some(mem), None)
    }

    /// DESIGN.md §22 — native `Jit` capability grant (`table_log2` dispatch-table reservation and
    /// `(max_units, max_bytes)` quota).
    pub fn jit(module: Arc<Module>, table_log2: u8, max_units: u32, max_bytes: u64) -> HostCap {
        #[cfg(not(feature = "legacy-host"))]
        let _ = &module;
        HostCap {
            type_id: cap_id::JIT,
            op: 0,
            #[cfg(feature = "legacy-host")]
            grant: Arc::new(move |h, _| {
                let handle = grant_jit(h, &module, table_log2);
                h.set_jit_quota(max_units, max_bytes);
                handle
            }),
            unbound: false,
            #[cfg(feature = "legacy-host")]
            offer: None,
            #[cfg(feature = "legacy-host")]
            iface: None,
            runtime_grant: Some(runtime_bridge::RuntimeGrant::Jit {
                table_log2,
                max_units,
                max_bytes,
            }),
        }
    }

    /// §3.2 (IMPORTS.md): bind an import slot to **op `op` of a guest interface offer**.
    pub fn offer_func(provider: &Module, offer: &str, op: u32) -> Option<HostCap> {
        let export_idx = provider.impl_exports.iter().position(|e| e.name == offer)? as u32;
        let e = &provider.impl_exports[export_idx as usize];
        if op as usize >= e.ops.len() {
            return None;
        }
        Some(HostCap {
            type_id: 0,
            op,
            #[cfg(feature = "legacy-host")]
            grant: Arc::new(|_, _| -1),
            unbound: false,
            #[cfg(feature = "legacy-host")]
            offer: Some(OfferBinding {
                funcs: provider.funcs.clone().into(),
                types: provider.types.clone().into(),
                ops: e.ops.clone().into(),
                op,
                provider: None,
                policy: temen_interp::OfferPolicy::Single,
            }),
            #[cfg(feature = "legacy-host")]
            iface: None,
            runtime_grant: Some(runtime_bridge::RuntimeGrant::PureOffer {
                provider: Arc::new(provider.clone()),
                export_idx,
                op,
            }),
        })
    }

    /// §3.2 v2 (IMPORTS.md): instanced guest offer.
    pub fn offer_proc(provider: &Module, offer: &str, op: u32) -> Option<HostCap> {
        Self::offer_proc_with_policy(provider, offer, op, None)
    }

    /// CALLS.md increment 7 — instanced guest offer with forced `Threaded` policy.
    pub fn offer_proc_threaded(provider: &Module, offer: &str, op: u32) -> Option<HostCap> {
        Self::offer_proc_with_policy(
            provider,
            offer,
            op,
            Some(temen_runtime::OfferPolicy::Threaded),
        )
    }

    fn offer_proc_with_policy(
        provider: &Module,
        offer: &str,
        op: u32,
        force: Option<temen_runtime::OfferPolicy>,
    ) -> Option<HostCap> {
        let export_idx = provider.impl_exports.iter().position(|e| e.name == offer)? as u32;
        let e = &provider.impl_exports[export_idx as usize];
        if op as usize >= e.ops.len() {
            return None;
        }
        #[cfg(feature = "legacy-host")]
        let policy = match force {
            Some(temen_runtime::OfferPolicy::Threaded) => temen_interp::OfferPolicy::Threaded,
            Some(temen_runtime::OfferPolicy::Single) => temen_interp::OfferPolicy::Single,
            None if e.threaded => temen_interp::OfferPolicy::Threaded,
            None => temen_interp::OfferPolicy::Single,
        };
        let prov_arc = Arc::new(provider.clone());
        Some(HostCap {
            type_id: 0,
            op,
            #[cfg(feature = "legacy-host")]
            grant: Arc::new(|_, _| -1),
            unbound: false,
            #[cfg(feature = "legacy-host")]
            offer: Some(OfferBinding {
                funcs: provider.funcs.clone().into(),
                types: provider.types.clone().into(),
                ops: e.ops.clone().into(),
                op,
                provider: Some(Arc::clone(&prov_arc)),
                policy,
            }),
            #[cfg(feature = "legacy-host")]
            iface: None,
            runtime_grant: Some(runtime_bridge::RuntimeGrant::AnimatedOffer {
                provider: prov_arc,
                export_idx,
                op,
                policy: force,
            }),
        })
    }

    /// §3.5 (IMPORTS.md): grouped host-native provider (`legacy-host`).
    #[cfg(feature = "legacy-host")]
    pub fn iface(
        shape: &IfaceShape,
        grant: impl Fn(&mut Host, u64) -> i32 + Send + Sync + 'static,
    ) -> HostCap {
        let grant: GrantFn = Arc::new(grant);
        let ops = Arc::new(shape.ops.clone());
        HostCap {
            type_id: 0,
            op: 0,
            grant: Arc::clone(&grant),
            unbound: false,
            offer: None,
            iface: Some(Arc::clone(&ops)),
            runtime_grant: Some(runtime_bridge::RuntimeGrant::Iface { shape: ops, grant }),
        }
    }

    /// §3.5 (IMPORTS.md): native grouped host-native interface provider wrapping an existing
    /// standard (`stdout`, `stdin`, `exit`, `clock`) or `cap_handler` capability under `shape`.
    pub fn iface_of(shape: &IfaceShape, inner: HostCap) -> HostCap {
        let ops = Arc::new(shape.ops.clone());
        let runtime_grant = match inner.runtime_grant {
            Some(runtime_bridge::RuntimeGrant::Std {
                type_id,
                inner_handle,
                ..
            }) => runtime_bridge::RuntimeGrant::IfaceNative {
                shape: Arc::clone(&ops),
                type_id,
                inner_handle,
                handler: None,
            },
            Some(runtime_bridge::RuntimeGrant::CapHandler { make, .. }) => {
                runtime_bridge::RuntimeGrant::IfaceNative {
                    shape: Arc::clone(&ops),
                    type_id: inner.type_id,
                    inner_handle: 0,
                    handler: Some(make),
                }
            }
            _ => panic!("HostCap::iface_of requires a standard or CapHandler capability"),
        };
        HostCap {
            type_id: 0,
            op: 0,
            #[cfg(feature = "legacy-host")]
            grant: inner.grant,
            unbound: false,
            #[cfg(feature = "legacy-host")]
            offer: None,
            #[cfg(feature = "legacy-host")]
            iface: Some(ops),
            runtime_grant: Some(runtime_grant),
        }
    }

    /// Shape of a grouped host-native interface provider, if any.
    fn iface_shape(&self) -> Option<&[(String, temen_ir::FuncType)]> {
        match &self.runtime_grant {
            Some(runtime_bridge::RuntimeGrant::IfaceNative { shape, .. }) => Some(shape),
            #[cfg(feature = "legacy-host")]
            Some(runtime_bridge::RuntimeGrant::Iface { shape, .. }) => Some(shape),
            _ => None,
        }
    }

    /// Phase-2 (IMPORTS.md): a **template-only** binding for a `rebindable` import.
    pub fn template(type_id: u32, op: u32) -> HostCap {
        HostCap {
            type_id,
            op,
            #[cfg(feature = "legacy-host")]
            grant: Arc::new(|_, _| -1),
            unbound: true,
            #[cfg(feature = "legacy-host")]
            offer: None,
            #[cfg(feature = "legacy-host")]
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
            #[cfg(feature = "legacy-host")]
            let provider = cap.clone();
            #[cfg(feature = "legacy-host")]
            let module_name = module.to_string();
            let keep_token = Arc::clone(&shared_token);
            let runtime_grant = match &cap.runtime_grant {
                Some(runtime_bridge::RuntimeGrant::CapHandler { make, .. }) => {
                    let make = Arc::clone(make);
                    Some(runtime_bridge::RuntimeGrant::CapHandler {
                        op,
                        make: Arc::new(move || {
                            let _ = &keep_token;
                            (make)()
                        }),
                        shared_key: Some(shared_key),
                    })
                }
                #[cfg(feature = "legacy-host")]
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
                    #[cfg(feature = "legacy-host")]
                    offer: None,
                    #[cfg(feature = "legacy-host")]
                    iface: None,
                    #[cfg(feature = "legacy-host")]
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

/// A per-host memory-hook handler: observe each [`MemEvent`]; return `Err(Trap)` to veto — the run
/// aborts with that trap, with ordinary backend-identical cap-trap semantics.
pub use temen_kernel::Trap as MemHookTrap;
pub type MemHookFn = Box<dyn FnMut(MemEvent) -> Result<(), MemHookTrap> + Send>;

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
    let mut refusals = Vec::new();
    for (i, im) in module.imports.iter().enumerate() {
        let Some((cap, _)) = granted.bind(&im.name) else {
            if im.mode == temen_ir::ImportMode::Required {
                refusals.push(format!("no grant satisfies its import `{}`", im.name));
            }
            continue;
        };
        let expected_arity = match (cap.type_id, cap.op) {
            (cap_id::STREAM, 0 | 1) => Some((2usize, 1usize)),
            (cap_id::STREAM, 2) => Some((0, 0)),
            (cap_id::EXIT, 0) => Some((1, 0)),
            _ => None,
        };
        if let (temen_ir::ImportShape::Func(t), Some((ep, er))) = (im.shape, expected_arity) {
            let ok = matches!(
                module.types.get(t as usize),
                Some(temen_ir::TypeEntry::Func(ft))
                    if ft.params.len() == ep && ft.results.len() == er
            );
            if !ok {
                refusals.push(format!(
                    "import #{i} `{}`: signature arity does not match capability op",
                    im.name
                ));
            }
        }
    }
    if refusals.is_empty() {
        Ok(())
    } else {
        Err(format!("refused to start: {}", refusals.join("; ")))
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
    let is_offer_or_iface = |cap: &HostCap| -> bool {
        matches!(
            cap.runtime_grant,
            Some(
                runtime_bridge::RuntimeGrant::PureOffer { .. }
                    | runtime_bridge::RuntimeGrant::AnimatedOffer { .. }
            )
        ) || cap.iface_shape().is_some()
    };
    if let Some(name) = order.iter().find(|n| {
        let cap = &imports.map[n.as_str()];
        !is_offer_or_iface(cap) && !generic_dispatch_iface(cap.type_id)
    }) {
        return Err(format!(
            "capability import `{name}` names an interface the slot dispatch cannot serve — use \
             dynamic mode (`call.cap` on a live handle, IMPORTS.md §2.2)"
        ));
    }
    for (i, name) in order.iter().enumerate() {
        let Some(shape) = imports.map[name.as_str()].iface_shape() else {
            continue;
        };
        let req = module.import_named_ops(i as u32).ok_or_else(|| {
            format!("grouped import `{name}` has a malformed type-section reference")
        })?;
        let req_owned: Vec<(String, temen_ir::FuncType)> = req
            .into_iter()
            .map(|(n, s)| (n.to_string(), s.clone()))
            .collect();
        if temen_runtime::powerbox::coverage_remap(&req_owned, shape).is_none() {
            return Err(format!(
                "grouped import `{name}` is not covered by the provided host interface \
                 (IMPORTS.md §3.5: every required op present by name with an equal signature)"
            ));
        }
    }
    for (i, name) in order.iter().enumerate() {
        let (provider, export_idx, op) = match &imports.map[name.as_str()].runtime_grant {
            Some(runtime_bridge::RuntimeGrant::PureOffer {
                provider,
                export_idx,
                op,
            })
            | Some(runtime_bridge::RuntimeGrant::AnimatedOffer {
                provider,
                export_idx,
                op,
                ..
            }) => (provider, *export_idx, *op),
            _ => continue,
        };
        let e = &provider.impl_exports[export_idx as usize];
        let f = &provider.funcs[e.ops[op as usize] as usize];
        let declared = module
            .import_op_sig(i as u32, 0)
            .ok_or_else(|| format!("import `{name}` has a malformed type-section reference"))?;
        if declared.params != f.params || declared.results != f.results {
            return Err(format!(
                "import `{name}` declares {:?} -> {:?} but the wired offer's op {} implements \
                 {:?} -> {:?} (IMPORTS.md §3.2: structural, fail-closed)",
                declared.params, declared.results, op, f.params, f.results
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
        let handle = temen_ir::handles::pack(0, 1);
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
    #[cfg(feature = "legacy-host")]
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
                    hook(ev).map_err(map_kernel_trap_to_interp)?;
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
        let owned = self.window_override(config);
        let m = owned.as_ref().unwrap_or(&self.module);
        let args_blob = config.args_blob()?;
        runtime_bridge::try_run_instance_native(
            backend, self, m, config, args_blob, extra_caps, false,
        )
        .ok_or_else(|| {
            format!("run_with_caps on {backend:?} requires an unmigrated HostCap::custom")
        })?
    }

    /// [`run_with_caps`](Instance::run_with_caps), plus a legacy `&mut Host` setup hook.
    #[cfg(feature = "legacy-host")]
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
        if host_setup.is_none() {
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
        let (outcome, rt_notes) = match runtime_bridge::run_host_on_runtime(
            backend,
            m,
            &[],
            &mut host,
            &config.limits,
            init_mem.as_deref(),
            config.jit_code.as_ref(),
        ) {
            Ok(res) => res,
            Err(e) => {
                return Err(trap_err_with_output(
                    e,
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

    /// Run the powerbox entry on `Backend::Bytecode` **and** `Backend::Jit` under identical
    /// capabilities + `config` and assert they agree (the §18 bytecode == jit oracle), returning
    /// the shared outcome + output. `Err` on divergence, a guest trap, or compile failure.
    pub fn run_diff(&self, config: &RunConfig) -> Result<Run, String> {
        let owned = self.window_override(config);
        let m = owned.as_ref().unwrap_or(&self.module);
        let args_blob = config.args_blob()?;

        let bc_res = runtime_bridge::try_run_instance_native(
            Backend::Bytecode,
            self,
            m,
            config,
            args_blob.clone(),
            &[],
            false,
        )
        .ok_or_else(|| "Bytecode lane requires an unmigrated HostCap::custom".to_string())?;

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

        match (bc_res, jit_res) {
            (Ok(bc), Ok(jit)) => {
                if bc.outcome != jit.outcome {
                    return Err(format!(
                        "interp/JIT outcomes diverge: interp={:?} jit={:?}",
                        bc.outcome, jit.outcome
                    ));
                }
                if bc.stdout != jit.stdout {
                    return Err("interp/JIT stdout diverge".into());
                }
                if bc.stderr != jit.stderr {
                    return Err("interp/JIT stderr diverge".into());
                }
                Ok(bc)
            }
            (Err(e), jit) => Err(format!(
                "guest trapped under the interpreter ({e}); jit={jit:?}"
            )),
            (Ok(bc), Err(e)) => Err(format!(
                "interp/JIT outcomes diverge: interp={:?} jit=Err({e:?})",
                bc.outcome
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

    /// Attach a [`debug::Inspector`] (`temen_runtime::debug::DebugInspector`) to this instance's
    /// powerbox `_start` with full powerbox grants (`stdin`, the §3e caps, and manifest bindings),
    /// so tooling (e.g. Futamura capture harnesses) can breakpoint / step / snapshot guest state
    /// over `temen-runtime::RuntimeDebugSession`.
    pub fn debug_attach(&self, stdin: Vec<u8>, fuel: u64) -> debug::Inspector {
        runtime_bridge::build_debug_inspector(self, stdin, fuel)
    }

    /// The powerbox host every run of this instance starts from: stdin, the limits, the handoff,
    /// the module's grants, and each of `extra_caps` under its name. One build for every driver, so
    /// no driver answers differently what a guest may do (INVARIANTS #15). A caller whose driver
    /// runs every vCPU on one thread sets its worker count to 1 ([`Host::set_workers`], #2254).
    #[cfg(feature = "legacy-host")]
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

    #[cfg(feature = "legacy-host")]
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
        let slots: Vec<i64> = args.iter().copied().map(value_slot).collect();
        let bc =
            runtime_bridge::run_kernel_func_on_backend(Backend::Bytecode, m, fidx, &slots, &limits);
        let jit = runtime_bridge::run_kernel_func_native(m, fidx, &slots, &limits);
        let outcome = match (bc, jit) {
            (Ok(want), Ok(got)) if want == got => Outcome::Returned(want),
            (Ok(want), Ok(got)) => {
                return Err(format!(
                    "bytecode/JIT results diverge: bytecode={want:?} jit={got:?}"
                ));
            }
            (Ok(want), Err(e)) => {
                return Err(format!(
                    "bytecode/JIT outcomes diverge: bytecode={want:?} jit=Err({e})"
                ));
            }
            (Err(e), jit) => {
                return Err(format!("guest trapped under bytecode ({e}); jit={jit:?}"));
            }
        };
        Ok(Run {
            outcome,
            stdout: Vec::new(),
            stderr: Vec::new(),
            notes: Vec::new(),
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
    inner: Box<runtime_bridge::RuntimeSession>,
}

impl Session {
    fn snap_slice(&self) -> &[u8] {
        self.inner.snap()
    }

    /// Call exported function `name` with `args`, returning its results. The window (globals, stash,
    /// BSS) and granted capability handles persist from prior calls. `Err` on a missing export, a
    /// trap, or an `Exit`.
    pub fn call_export(&mut self, name: &str, args: &[Value]) -> Result<Vec<Value>, String> {
        self.inner.call_export(name, args)
    }

    /// The backend this session runs on.
    pub fn backend(&self) -> Backend {
        self.backend
    }
    /// Bytes the guest has written to stdout across all calls so far.
    pub fn stdout(&self) -> Vec<u8> {
        self.inner.stdout()
    }
    /// Bytes the guest has written to stderr across all calls so far.
    pub fn stderr(&self) -> &[u8] {
        self.inner.stderr()
    }
}

/// A reactor [`Session`] mirrored across **both native backends** (`Bytecode`, `Jit`), stepped in
/// lockstep: every [`DiffSession::call_export`] runs the call on each and asserts they agree on
/// results, captured stdout/stderr, and the persistent window prefix — the §18 oracle extended to
/// a *stateful sequence* of calls (state desyncs are caught the moment they appear).
pub struct DiffSession {
    sessions: Vec<Session>, // one per backend, in [Bytecode, Jit] order
    entry_sp: u64,
}

impl DiffSession {
    /// Call `name` with `args` on both backends in lockstep; return the agreed results, or `Err`
    /// the moment either backend diverges (results, output, or persistent window state).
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
        let entry_sp = temen_ir::powerbox_entry_sp(&module);
        let rt =
            runtime_bridge::RuntimeSession::try_start(backend, self, &module, config, entry_sp)
                .ok_or_else(|| {
                format!("reactor Session on {backend:?} requires an unmigrated HostCap::custom")
            })??;
        Ok(Session { backend, inner: rt })
    }

    /// Start a reactor session mirrored across both native backends (`Bytecode` and `Jit`).
    /// Fails if the backends disagree on the post-`_start` window.
    pub fn start_diff(&self, config: &RunConfig) -> Result<DiffSession, String> {
        let entry_sp = temen_ir::powerbox_entry_sp(&self.module);
        let sessions = [Backend::Bytecode, Backend::Jit]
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

#[cfg(all(test, unix, feature = "legacy-host"))]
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
