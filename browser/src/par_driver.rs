//! Executor-2 / Web Worker parallel driver (`temen_par_*`, `temen_x2_*`, `#1414 B6`, `#2912`).

#[allow(unused_imports)]
use crate::*;

/// #2251 — how many of a run's threads run at once, each on a Worker of its own: the page's core count (`navigator.hardwareConcurrency`), set by [`temen_par_set_workers`] before
/// the run. `0` until the page sets it, which leaves each host's default (1 on wasm).
#[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
static PAR_WORKERS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// #2251 — the page tells the run how many Workers can run at once, what a guest's
/// `self.parallelism` answers (bounded by its lane cap). `navigator.hardwareConcurrency`; call it
/// before starting the run. Linear memory is shared, so every Worker's engine sees it.
#[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
#[no_mangle]
pub extern "C" fn temen_par_set_workers(n: usize) {
    PAR_WORKERS.store(n, std::sync::atomic::Ordering::Release);
}

// ---- Executor-2 run recipe (#2912) --------------------------------------------------------------
// A single `Mutex<Option<Arc<ParRecipe>>>` replaces the four leaked `AtomicUsize` pointers and
// `PAR_JIT_CODEGEN`. One-hot is enforced by construction (publishing replaces the slot), and old
// recipes drop as soon as no in-flight run holds a cloned `Arc` (zero `&'static` leaks).

/// Live `ParRecipe` allocation count, compiled in tests to verify republishing drops old recipes.
#[cfg(test)]
static PAR_RECIPE_LIVE: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Drop guard tracking live [`ParRecipe`] instances in tests (`#2912`).
#[cfg(any(test, all(target_arch = "wasm32", target_feature = "atomics")))]
struct ParRecipeGuard;

#[cfg(any(test, all(target_arch = "wasm32", target_feature = "atomics")))]
impl ParRecipeGuard {
    fn new() -> Self {
        #[cfg(test)]
        PAR_RECIPE_LIVE.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        Self
    }
}

#[cfg(any(test, all(target_arch = "wasm32", target_feature = "atomics")))]
impl Drop for ParRecipeGuard {
    fn drop(&mut self) {
        #[cfg(test)]
        PAR_RECIPE_LIVE.fetch_sub(1, std::sync::atomic::Ordering::Relaxed);
    }
}

/// The shared §22 powerbox: a host-compiled unit staged for `(jit, code)`.
#[cfg(any(test, all(target_arch = "wasm32", target_feature = "atomics")))]
#[cfg_attr(
    not(all(target_arch = "wasm32", target_feature = "atomics")),
    allow(dead_code)
)]
struct ParPowerbox {
    service: Vec<u8>,
    codegen: std::sync::atomic::AtomicBool,
}

/// The §14 run recipe: `Instantiator` authority + an optional `Module` grant + an optional `Budget`
/// (#1286: `minter_quota > 0` bytes of detached-window admission).
#[cfg(any(test, all(target_arch = "wasm32", target_feature = "atomics")))]
#[cfg_attr(
    not(all(target_arch = "wasm32", target_feature = "atomics")),
    allow(dead_code)
)]
struct ParInstCfg {
    module: Option<temen_ir::Module>,
    minter_quota: u64,
}

/// The shared I/O powerbox recipe: the prebuilt [`temen_runtime::RunConfig`] (taken once by
/// [`temen_x2_open`]), plus the live [`temen_runtime::StdPowerbox`], optional `DeclaredCapHub`,
/// `vm_fs`, framebuffer cell, and entry arg handle.
#[cfg(any(test, all(target_arch = "wasm32", target_feature = "atomics")))]
#[cfg_attr(
    not(all(target_arch = "wasm32", target_feature = "atomics")),
    allow(dead_code)
)]
struct ParIoCfg {
    cfg: std::sync::Mutex<Option<temen_runtime::RunConfig>>,
    pb: std::sync::Arc<temen_runtime::StdPowerbox>,
    hub: Option<std::sync::Arc<temen_runtime::DeclaredCapHub>>,
    fs: Option<temen_fs::MemFsHandle>,
    /// The `Stream(Out)` handle — the root's single entry arg. `None` for the **on-ramp** recipe
    /// ([`temen_par_powerbox_onramp`]): its entry is the paramless manifest `_start`.
    out: Option<i32>,
    /// The last frame the guest presented through `display` (the on-ramp recipe's), for the run's
    /// report as the pump's carries it.
    frame: std::sync::Arc<std::sync::Mutex<Option<Frame>>>,
    /// The host-answered caps the on-ramp recipe declares (#1414 5b-2), which the page answers.
    caps: Vec<String>,
    /// Whether the page feeds the run's stdin as it runs (#1414 5b-2): a read of empty stdin then
    /// waits for more (`StdPowerbox::set_stdin_blocking`), until the page ends it.
    fed_later: bool,
    /// Stage 4 compile-once PIC root program (`#3557`), linked by `temen_par_powerbox_onramp` when
    /// the guest is an object-dialect module or imports staged PIC libraries.
    linked: Option<std::sync::Arc<temen_runtime::LinkedProgram>>,
}

/// #2317 — Warm-session recipe for Executor 2: carries the open warm session's cached program,
/// `eval_run` entry, snapshot bytes/page-map, and its on-ramp I/O powerbox so `temen_x2_open`
/// restores a fresh window per run over the shared parallel driver (Invariant #15).
#[cfg(any(test, all(target_arch = "wasm32", target_feature = "atomics")))]
#[cfg_attr(
    not(all(target_arch = "wasm32", target_feature = "atomics")),
    allow(dead_code)
)]
struct ParWarmCfg {
    prog: std::sync::Arc<CachedProgram>,
    io: std::sync::Arc<ParIoCfg>,
    eval_fn: temen_ir::FuncIdx,
    entry_sp: u64,
    warm_bytes: Vec<u8>,
    warm_prots: Vec<(u64, u8)>,
}

/// #2376 — POSIX-session recipe for Executor 2: carries the built POSIX `RunConfig` and shared
/// `Posix` personality so `temen_x2_open` runs POSIX process trees (`fork`/`execve`/`waitpid`,
/// pipes, threads, memfs) over the shared parallel driver (Invariant #15).
#[cfg(any(test, all(target_arch = "wasm32", target_feature = "atomics")))]
#[cfg_attr(
    not(all(target_arch = "wasm32", target_feature = "atomics")),
    allow(dead_code)
)]
struct ParPosixCfg {
    cfg: std::sync::Mutex<Option<temen_runtime::RunConfig>>,
    posix: temen_posix::Posix,
    /// Pre-prepared nimony driver (`PreparedTool`) + toolchain token when published by
    /// [`nimony::temen_par_powerbox_nim`].
    #[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
    nim: Option<(nimony::PreparedTool, u32)>,
}

/// Publish a nimony POSIX session recipe for Executor 2 (`#2376`, called by
/// [`nimony::temen_par_powerbox_nim`]).
#[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
pub(crate) fn publish_par_nim_recipe(
    cfg: temen_runtime::RunConfig,
    posix: temen_posix::Posix,
    driver: nimony::PreparedTool,
    token: u32,
) {
    set_par_recipe(Some(ParRecipeKind::Posix(std::sync::Arc::new(
        ParPosixCfg {
            cfg: std::sync::Mutex::new(Some(cfg)),
            posix,
            nim: Some((driver, token)),
        },
    ))));
}

/// One-hot executor-2 run recipe (`#2912`).
#[cfg(any(test, all(target_arch = "wasm32", target_feature = "atomics")))]
#[cfg_attr(
    not(all(target_arch = "wasm32", target_feature = "atomics")),
    allow(dead_code)
)]
enum ParRecipeKind {
    Pb(ParPowerbox),
    Inst(Box<ParInstCfg>),
    Io(std::sync::Arc<ParIoCfg>),
    Warm(std::sync::Arc<ParWarmCfg>),
    Posix(std::sync::Arc<ParPosixCfg>),
    JitRt {
        codegen: std::sync::atomic::AtomicBool,
    },
}

#[cfg(any(test, all(target_arch = "wasm32", target_feature = "atomics")))]
struct ParRecipe {
    kind: ParRecipeKind,
    _guard: ParRecipeGuard,
}

#[cfg(any(test, all(target_arch = "wasm32", target_feature = "atomics")))]
impl ParRecipe {
    fn new(kind: ParRecipeKind) -> std::sync::Arc<Self> {
        std::sync::Arc::new(Self {
            kind,
            _guard: ParRecipeGuard::new(),
        })
    }
}

/// The single published executor-2 run recipe, shared across Workers via shared linear memory.
#[cfg(any(test, all(target_arch = "wasm32", target_feature = "atomics")))]
static PAR_RECIPE: std::sync::Mutex<Option<std::sync::Arc<ParRecipe>>> =
    std::sync::Mutex::new(None);

#[cfg(any(test, all(target_arch = "wasm32", target_feature = "atomics")))]
fn set_par_recipe(recipe: Option<ParRecipeKind>) {
    *PAR_RECIPE.lock().unwrap_or_else(|e| e.into_inner()) = recipe.map(ParRecipe::new);
}

#[cfg(any(test, all(target_arch = "wasm32", target_feature = "atomics")))]
#[cfg_attr(not(test), allow(dead_code))]
fn par_recipe_io() -> Option<std::sync::Arc<ParIoCfg>> {
    let guard = PAR_RECIPE.lock().unwrap_or_else(|e| e.into_inner());
    match guard.as_deref().map(|r| &r.kind) {
        Some(ParRecipeKind::Io(io)) => Some(std::sync::Arc::clone(io)),
        Some(ParRecipeKind::Warm(w)) => Some(std::sync::Arc::clone(&w.io)),
        _ => None,
    }
}

#[cfg(any(test, all(target_arch = "wasm32", target_feature = "atomics")))]
#[cfg_attr(
    not(all(target_arch = "wasm32", target_feature = "atomics")),
    allow(dead_code)
)]
fn par_recipe_stdout() -> Option<Vec<u8>> {
    let guard = PAR_RECIPE.lock().unwrap_or_else(|e| e.into_inner());
    match guard.as_deref().map(|r| &r.kind) {
        Some(ParRecipeKind::Io(io)) => Some(io.pb.stdout()),
        Some(ParRecipeKind::Warm(w)) => Some(w.io.pb.stdout()),
        Some(ParRecipeKind::Posix(p)) => Some(p.posix.stdout()),
        _ => None,
    }
}

#[cfg(any(test, all(target_arch = "wasm32", target_feature = "atomics")))]
#[cfg_attr(
    not(all(target_arch = "wasm32", target_feature = "atomics")),
    allow(dead_code)
)]
fn par_recipe_stderr() -> Option<Vec<u8>> {
    let guard = PAR_RECIPE.lock().unwrap_or_else(|e| e.into_inner());
    match guard.as_deref().map(|r| &r.kind) {
        Some(ParRecipeKind::Io(io)) => Some(io.pb.stderr()),
        Some(ParRecipeKind::Warm(w)) => Some(w.io.pb.stderr()),
        Some(ParRecipeKind::Posix(p)) => Some(p.posix.stderr()),
        _ => None,
    }
}

/// Take a `Pb` recipe once or clone any other active recipe for [`temen_x2_open`].
#[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
fn take_or_clone_par_recipe() -> Option<std::sync::Arc<ParRecipe>> {
    let mut guard = PAR_RECIPE.lock().unwrap_or_else(|e| e.into_inner());
    if matches!(
        guard.as_deref().map(|r| &r.kind),
        Some(ParRecipeKind::Pb(_))
    ) {
        guard.take()
    } else {
        guard.clone()
    }
}

/// `2^4 = 16` dispatch-table slots — the `Jit` table reservation of the §22 powerboxes, so a guest
/// `install` lands in range (mirrors [`jit_exec`]).
#[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
const PAR_JIT_TABLE_LOG2: u8 = 4;

/// `2^10 = 1024` dispatch-table slots for the on-ramp `Jit` grant — matches temen-run's
/// `CLI_JIT_TABLE_LOG2`. A self-hosted guest (the JACL compiler) binds a staged unit's `Slot` imports
/// to its own functions by index, so the table must cover the host program's function count (~800).
/// This is the **minimum**: a guest with more functions needs a bigger table (see
/// [`tierup_table_log2`]).
pub(crate) const ONRAMP_JIT_TABLE_LOG2: u8 = 10;

/// The B2 shared dispatch-table log2 for a guest with `n_funcs` functions (#1009 Mechanism 1): at
/// least [`ONRAMP_JIT_TABLE_LOG2`], but grown so `1 << log2` covers every function — exactly the
/// size the runtime's dispatch table takes (`max(1 << log2, n.next_power_of_two())`). A **fixed**
/// `1 << ONRAMP_JIT_TABLE_LOG2` under-sized the emitted table for a guest with more than 1024
/// functions (QuickJS 1185, SQLite 1445, Tcl 2669), so a high-index `call.dyn` masked `idx & 1023`
/// in the emitted leaf but `idx & (2*n-1)` on the interpreter — a wrong slot (→ "null function /
/// signature mismatch", or a wrong-but-typed function). Threaded through the emit, the engine table,
/// the slot mirror, the unit emitter, and the driver accessor so all four agree on `1 << log2`.
pub(crate) fn tierup_table_log2(n_funcs: usize) -> u8 {
    let ceil = (n_funcs.max(1) as u64).next_power_of_two().trailing_zeros() as u8;
    ONRAMP_JIT_TABLE_LOG2.max(ceil)
}

/// Shared publish path for [`temen_par_powerbox`] and [`temen_par_powerbox_jit_codegen`]: decode
/// `guest` to validate its memory size against `service_src`, encode `service_src`, and publish it
/// as the next run's staged §22 unit recipe.
#[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
fn par_publish_jit_service(
    guest_ptr: *const u8,
    guest_len: usize,
    service_src: &str,
    codegen: bool,
) -> i32 {
    // SAFETY: the host guarantees `[guest_ptr, guest_len)` is a live allocation it just filled.
    let bytes = unsafe { core::slice::from_raw_parts(guest_ptr, guest_len) };
    let Ok(m) = temen_encode::decode_module(bytes) else {
        return 0;
    };
    let Ok(service_m) = temen_text::parse_module(service_src) else {
        return 0;
    };
    let service = temen_encode::encode_module(&service_m);
    let empty_symtab = temen_encode::encode_symbol_table(&temen_ir::SymbolTable::default());
    if temen_runtime::validate_and_link_unit(
        &service,
        m.memory.map(|mc| mc.size_log2),
        &empty_symtab,
    )
    .is_err()
    {
        return 0;
    }
    set_par_recipe(Some(ParRecipeKind::Pb(ParPowerbox {
        service,
        codegen: std::sync::atomic::AtomicBool::new(codegen),
    })));
    1
}

/// Build the **shared powerbox** for a §22-JIT run: grant the `Jit` cap (16-slot table) and stage
/// [`JIT_SERVICE`] into it, then publish the recipe for every Worker. `guest`'s declared memory
/// sizes the domain (the validator's memory-match precondition). Returns `1` on success, `0` on
/// decode / parse / validate failure. Call **once** (on the main thread) before the run.
#[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
#[no_mangle]
pub extern "C" fn temen_par_powerbox(guest_ptr: *const u8, guest_len: usize) -> i32 {
    par_publish_jit_service(guest_ptr, guest_len, JIT_SERVICE, false)
}

/// A **float** §22 unit for the real-codegen proof: `fservice(a, b) = a*b + 100.0`, all `f64` — so
/// the Worker marshals args from the slot bits to JS `Number`s and the `f64` result back to its bits
/// (the ABI generalization to floats). `fservice(6.0, 7.0) = 142.0`.
#[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
const JIT_SERVICE_FLOAT: &str = r#"memory 16
func (f64, f64) -> (f64) {
block 0 (v0: f64, v1: f64) {
  v2 = f64.mul v0 v1
  v3 = f64.const 100.0
  v4 = f64.add v2 v3
  return v4
  }
}
"#;

/// Which §22 unit the codegen powerbox host-compiles + emits: `0` = the i32 [`JIT_SERVICE`] (the
/// default, matching the interp `#jit` item), `1` = the f64 [`JIT_SERVICE_FLOAT`]. The JS host sets
/// this (via [`temen_par_jit_codegen_service`]) before the run to exercise int vs float marshalling.
#[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
static PAR_JIT_SERVICE: std::sync::atomic::AtomicI32 = std::sync::atomic::AtomicI32::new(0);

/// Select the unit [`temen_par_powerbox_jit_codegen`] host-compiles for the next run (`0` = i32
/// service, `1` = f64 service).
#[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
#[no_mangle]
pub extern "C" fn temen_par_jit_codegen_service(kind: i32) {
    PAR_JIT_SERVICE.store(kind, std::sync::atomic::Ordering::Release);
}

#[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
fn codegen_service_src() -> &'static str {
    if PAR_JIT_SERVICE.load(std::sync::atomic::Ordering::Acquire) == 1 {
        JIT_SERVICE_FLOAT
    } else {
        JIT_SERVICE
    }
}

/// Toggle codegen mode on the current §22 powerbox (`on != 0` ⇒ `Jit.invoke` runs on emitted wasm;
/// `0` ⇒ the interpreter services it in-Rust). Lets a host run the **same** guest + unit both ways
/// for a differential (the emitted region must match the interpreter). Set by
/// [`temen_par_powerbox_jit_codegen`]; a host that wants the interpreter path flips it off.
#[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
#[no_mangle]
pub extern "C" fn temen_par_jit_set_codegen(on: i32) {
    let guard = PAR_RECIPE.lock().unwrap_or_else(|e| e.into_inner());
    match guard.as_deref().map(|r| &r.kind) {
        Some(ParRecipeKind::Pb(pb)) => {
            pb.codegen
                .store(on != 0, std::sync::atomic::Ordering::Release);
        }
        Some(ParRecipeKind::JitRt { codegen }) => {
            codegen.store(on != 0, std::sync::atomic::Ordering::Release);
        }
        _ => {}
    }
}

/// Build the **shared powerbox** for a §22 **real-codegen** run: like [`temen_par_powerbox`] but the
/// host-compiled unit is the scalar service selected by [`codegen_service_src`] (i32 [`JIT_SERVICE`]
/// or f64 [`JIT_SERVICE_FLOAT`]), and codegen mode is on, so a guest's `Jit.invoke` runs it on
/// emitted wasm. Returns `1`, or `0` on a decode, parse or validate failure. Call **once** (on the
/// main thread) before the run.
#[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
#[no_mangle]
pub extern "C" fn temen_par_powerbox_jit_codegen(guest_ptr: *const u8, guest_len: usize) -> i32 {
    par_publish_jit_service(guest_ptr, guest_len, codegen_service_src(), true)
}

// ---- §14 instantiate: the root's recipe (THREADS.md 4c-domain §14-D2) ----------------------------

/// Publish the §14 run recipe: the root gets an `Instantiator`; a non-empty `[mod_ptr, mod_len)` is
/// decoded as the **granted module** it spawns (`0` len ⇒ no grant); a non-zero `minter_quota` grants
/// the root a `Budget` of that many bytes of `mem` (#1286 — the admission for a detached spawn; its
/// handle follows the module's in the root's args). Returns `1`, or `0` on a bad module. Call once
/// (on the main thread) before the run.
#[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
#[no_mangle]
pub extern "C" fn temen_par_powerbox_inst(
    mod_ptr: *const u8,
    mod_len: usize,
    minter_quota: u64,
) -> i32 {
    let module = if mod_len == 0 {
        None
    } else {
        // SAFETY: the host guarantees `[mod_ptr, mod_len)` is a live allocation it just filled.
        let bytes = unsafe { core::slice::from_raw_parts(mod_ptr, mod_len) };
        match temen_encode::decode_module(bytes) {
            Ok(m) => Some(m),
            Err(_) => return 0,
        }
    };
    set_par_recipe(Some(ParRecipeKind::Inst(Box::new(ParInstCfg {
        module,
        minter_quota,
    }))));
    1
}

/// The §14 recipe's root [`temen_runtime::RunConfig`] for a run of `module`: an `Instantiator`,
/// the granted module and a `Budget` when the recipe has them, and the root's args (their handles,
/// in that order). A run whose children tier up through their module's emit (`outline`, #1414 ED-2)
/// grants that module outlined, as the run's own program is, so a child's spawn, join and wait sit
/// in wrappers its emitted entry bounces to (#2443).
#[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
fn par_inst_powerbox(
    cfg: &ParInstCfg,
    module: &temen_ir::Module,
    outline: bool,
) -> (temen_runtime::RunConfig, Vec<i64>) {
    let mut run_cfg = run_config(DEFAULT_FUEL);
    let mut args = Vec::new();
    let inst = temen_ir::handles::pack(run_cfg.initial_grants.len() as u32, 1);
    run_cfg.initial_grants.push(temen_runtime::InitialGrant {
        name: "instantiator".to_string(),
        kind: temen_runtime::GrantKind::Instantiator,
    });
    args.push(i64::from(inst));
    if let Some(m) = &cfg.module {
        let mut m = m.clone();
        if outline {
            temen_wasm_jit::outline_cap_calls(&mut m);
        }
        if let Ok(eng) = temen_runtime::compile_bytecode(&m) {
            let h = temen_ir::handles::pack(run_cfg.initial_grants.len() as u32, 1);
            run_cfg.initial_grants.push(temen_runtime::InitialGrant {
                name: "module".to_string(),
                kind: temen_runtime::GrantKind::Module(eng),
            });
            args.push(i64::from(h));
        }
    }
    if cfg.minter_quota > 0 {
        let h = temen_ir::handles::pack(run_cfg.initial_grants.len() as u32, 1);
        run_cfg.initial_grants.push(temen_runtime::InitialGrant {
            name: "budget".to_string(),
            kind: temen_runtime::GrantKind::BudgetLimits(temen_kernel::Limits {
                mem: cfg.minter_quota,
                ..temen_kernel::Limits::default()
            }),
        });
        args.push(i64::from(h));
    }
    // #2219: a root that spawns copies of itself finds its child image as `"child"`, as under the
    // reference powerboxes. Granted after the positional handles, so they keep their values.
    if let Some(Ok(child_mod)) = temen_ir::child_image(module) {
        if let Ok(child_eng) = temen_runtime::compile_bytecode(&child_mod) {
            run_cfg.initial_grants.push(temen_runtime::InitialGrant {
                name: "child".to_string(),
                kind: temen_runtime::GrantKind::Module(child_eng),
            });
        }
    }
    (run_cfg, args)
}

// ---- 4d: host I/O across Workers — the run's shared powerbox ------------------------------------

/// Publish the run's **shared I/O powerbox**: a fresh [`temen_runtime::StdPowerbox`] granted a
/// `Stream(Out)` at slot 0. The root is seeded with `[out_handle]`; read the accumulated stdout
/// back after the run via [`temen_par_stdout_len`] + [`temen_par_stdout_ptr`]. Call once (on the
/// main thread) before the run; last-published run recipe wins.
#[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
#[no_mangle]
pub extern "C" fn temen_par_powerbox_io() -> i32 {
    let pb = temen_runtime::StdPowerbox::new(Vec::new());
    attach_browser_stream_tees(&pb);
    let mut cfg = run_config(DEFAULT_FUEL);
    cfg.caps = std::sync::Arc::clone(&pb) as std::sync::Arc<dyn temen_runtime::CapHandler>;
    cfg.initial_grants = vec![temen_runtime::InitialGrant {
        name: "stdout".to_string(),
        kind: temen_runtime::GrantKind::Host {
            type_id: temen_ir::cap_id::STREAM,
            inner_handle: temen_runtime::STD_HANDLE_STDOUT,
        },
    }];
    pb.attach_domain_control(&mut cfg);
    let out = temen_ir::handles::pack(0, 1);
    set_par_recipe(Some(ParRecipeKind::Io(std::sync::Arc::new(ParIoCfg {
        cfg: std::sync::Mutex::new(Some(cfg)),
        pb,
        hub: None,
        fs: None,
        out: Some(out),
        frame: Default::default(),
        caps: Vec::new(),
        fed_later: false,
        linked: None,
    }))));
    1
}

/// Publish the **on-ramp powerbox** as the run's shared I/O powerbox (#152): the same grants a
/// single-threaded on-ramp run gets ([`grant_onramp_caps_runtime`] — the §3e prefix, the by-name
/// caps, the manifest import bindings), shared across every Worker of the run. So a `.temen` off
/// the on-ramp toolchain whose runtime `thread.spawn`s (JACL's worker pool, a pthreads C program)
/// runs each thread on its own Worker instead of multiplexing them on one. `stdin`
/// (`[stdin_ptr, stdin_len)`, null/empty ⇒ none) is seeded as the on-ramp run seeds it. Read the
/// streams back after the run via [`temen_par_stdout_len`] / [`temen_par_stderr_len`]; an `exit`
/// ends the run with its code ([`temen_exit_code`]).
///
/// #1414 5b-2: `[caps_ptr, caps_len)` names the host-answered caps the page answers, as
/// [`temen_coop_open`]'s do: a call to one is told to the Worker that pumps the run
/// ([`COOP_RUN_CAP_PARK`]), and the page answers it ([`temen_x2_answer`]). With `fed_later` set, the
/// page feeds stdin as the run goes ([`temen_x2_feed`]): a read of empty stdin waits for more, and
/// the run idles on it ([`COOP_RUN_IDLE`]) until the page feeds it or ends it
/// ([`temen_x2_feed_end`]). A JS host may leave the trailing three out (they read as zero).
///
/// What the page staged for the next open ([`Staged`]) is granted here too. A JS capability (#2579)
/// is answered inside the call, by its function on the page: the calling task's Worker sends the
/// call there and waits inside it (`web/worker.js`'s `js_cap_call`), and the page answers over the
/// task's window (`web/par.js`).
///
/// `#3557`: also supports Stage 4 compile-once PIC root executables (`.temeno` or modules importing
/// staged PIC libraries via `temen_onramp_stage_pic_lib`) and staged linked PIC children.
///
/// Returns `1`, or `0` — nothing published — for undecodable bytes or cap names, or a module the
/// on-ramp refuses ([`onramp_check`]) or whose required imports its powerbox does not grant (#2579,
/// its notes published). Call on the main thread before the run, like [`temen_par_powerbox_io`].
#[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
#[no_mangle]
pub extern "C" fn temen_par_powerbox_onramp(
    guest_ptr: *const u8,
    guest_len: usize,
    stdin_ptr: *const u8,
    stdin_len: usize,
    caps_ptr: *const u8,
    caps_len: usize,
    fed_later: i32,
) -> i32 {
    // SAFETY: the host guarantees both ranges are live allocations it just filled.
    let bytes = unsafe { core::slice::from_raw_parts(guest_ptr, guest_len) };
    let stdin: &[u8] = if stdin_ptr.is_null() || stdin_len == 0 {
        &[]
    } else {
        unsafe { core::slice::from_raw_parts(stdin_ptr, stdin_len) }
    };
    let Some(caps) = host_cap_names(caps_ptr, caps_len) else {
        return 0;
    };
    let staged = take_staged();
    let hub = temen_runtime::DeclaredCapHub::new();
    let (mut rt, linked, uses_pic) = match (!temen_encode::is_object_wire(bytes))
        .then(|| cached_program(bytes))
        .transpose()
    {
        Ok(Some(prog)) if !module_needs_pic_lib(&prog.module, &staged.pic_libs) => {
            let m = &prog.module;
            if onramp_check(m).is_err() {
                return 0;
            }
            let Some(eng) = prog.engine() else {
                return 0;
            };
            let Ok(mut rt) =
                grant_onramp_caps_runtime(m, &eng, stdin, None, Some((&caps, &hub)), &staged)
            else {
                return 0;
            };
            if let Some(l) = staged.memory_size_log2 {
                let declared = m.memory.map_or(0, |mc| mc.size_log2);
                rt.cfg.memory_size_log2 = Some(l.max(declared));
            }
            let uses_pic = !staged.pic_libs.is_empty() || !staged.linked_children.is_empty();
            (rt, None, uses_pic)
        }
        Ok(_) | Err(_) if temen_encode::is_object_wire(bytes) || !staged.pic_libs.is_empty() => {
            let Ok(linked) = select_and_link_pic(bytes, &staged.pic_libs, true) else {
                return 0;
            };
            let Ok(mut rt) = grant_onramp_caps_runtime_target(
                RootTarget::Linked(&linked),
                stdin,
                None,
                Some((&caps, &hub)),
                &staged,
            ) else {
                return 0;
            };
            if let Some(l) = staged.memory_size_log2 {
                let declared = linked.memory_size_log2().unwrap_or(0);
                rt.cfg.memory_size_log2 = Some(l.max(declared));
            }
            (rt, Some(std::sync::Arc::new(linked)), true)
        }
        _ => return 0,
    };
    if uses_pic {
        rt.cfg.child_window = Some(std::sync::Arc::new(|sz| root_window(1u64 << sz)));
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
    populate_x2_preemit_queue(&staged, linked.as_deref());
    rt.pb.set_stdin_blocking(fed_later != 0);
    let env = run_env();
    if !env.is_empty() {
        let refs: Vec<&[u8]> = env.iter().map(Vec::as_slice).collect();
        rt.cfg.args_blob = Some(temen_ir::write_args_blob(&[], &refs));
    }
    let frame = rt.caps.frame;
    set_par_recipe(Some(ParRecipeKind::Io(std::sync::Arc::new(ParIoCfg {
        cfg: std::sync::Mutex::new(Some(rt.cfg)),
        pb: rt.pb,
        hub: Some(hub),
        fs: rt.fs,
        out: None,
        frame,
        caps,
        fed_later: fed_later != 0,
        linked,
    }))));
    1
}

/// #2317 — Publish a **warm-session** recipe for Executor 2 over the currently open
/// [`WARM_SESSION`] (opened via [`temen_warm_open`]): grants the on-ramp powerbox with `stdin`,
/// declared host-answered `caps`, `fed_later`, and staged capabilities, and snapshots the warm
/// image + page-map so [`temen_x2_open`] restores a fresh window per run and drives `eval_run` on
/// the shared parallel driver (Invariant #15). Returns `1`, or `0` if no warm session is open or
/// grants fail.
#[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
#[no_mangle]
pub extern "C" fn temen_par_powerbox_warm(
    stdin_ptr: *const u8,
    stdin_len: usize,
    caps_ptr: *const u8,
    caps_len: usize,
    fed_later: i32,
) -> i32 {
    let stdin: &[u8] = if stdin_ptr.is_null() || stdin_len == 0 {
        &[]
    } else {
        // SAFETY: the host guarantees `[stdin_ptr, stdin_len)` is a live allocation it just filled.
        unsafe { core::slice::from_raw_parts(stdin_ptr, stdin_len) }
    };
    let Some(caps) = host_cap_names(caps_ptr, caps_len) else {
        return 0;
    };
    let (prog, eval_fn, entry_sp, warm_bytes, warm_prots) = {
        let guard = WARM_SESSION.lock().unwrap_or_else(|e| e.into_inner());
        let Some(s) = guard.as_ref() else {
            return 0;
        };
        (
            std::sync::Arc::clone(&s.prog),
            s.eval_fn,
            s.entry_sp,
            s.warm.bytes.clone(),
            s.warm.prots.clone(),
        )
    };
    if onramp_check(&prog.module).is_err() {
        return 0;
    }
    let Some(eng) = prog.engine() else {
        return 0;
    };
    let staged = take_staged();
    let hub = temen_runtime::DeclaredCapHub::new();
    let Ok(mut rt) = grant_onramp_caps_runtime(
        &prog.module,
        &eng,
        stdin,
        None,
        Some((&caps, &hub)),
        &staged,
    ) else {
        return 0;
    };
    rt.pb.set_stdin_blocking(fed_later != 0);
    let env = run_env();
    if !env.is_empty() {
        let refs: Vec<&[u8]> = env.iter().map(Vec::as_slice).collect();
        rt.cfg.args_blob = Some(temen_ir::write_args_blob(&[], &refs));
    }
    let frame = rt.caps.frame;
    let io = std::sync::Arc::new(ParIoCfg {
        cfg: std::sync::Mutex::new(Some(rt.cfg)),
        pb: rt.pb,
        hub: Some(hub),
        fs: rt.fs,
        out: None,
        frame,
        caps,
        fed_later: fed_later != 0,
        linked: None,
    });
    set_par_recipe(Some(ParRecipeKind::Warm(std::sync::Arc::new(ParWarmCfg {
        prog,
        io,
        eval_fn,
        entry_sp,
        warm_bytes,
        warm_prots,
    }))));
    1
}

/// #2376 — Publish a **POSIX-session** recipe for Executor 2 over `[guest_ptr, guest_len)`:
/// decodes the guest, parses NUL-separated `argv` (defaulting to `["prog"]`), reads environment
/// entries from [`temen_set_run_env`] (defaulting to `PATH=/bin`, `HOME=/` when unset), seeds
/// `stdin`, optional `/bin` executables (`bins`, [`parse_shell_cmds`] format — outlined so exec'd
/// child processes also tier up on their Workers), and optional memfs files (`files`,
/// [`blob_entries`] format), and publishes the shared [`temen_posix::Posix`] personality +
/// `RunConfig` for [`temen_x2_open`] (Invariant #15). Read stdout/stderr back via
/// [`temen_par_stdout_len`] / [`temen_par_stderr_len`]. Returns `1`, or `0` on decode/import error.
#[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn temen_par_powerbox_posix(
    guest_ptr: *const u8,
    guest_len: usize,
    argv_ptr: *const u8,
    argv_len: usize,
    stdin_ptr: *const u8,
    stdin_len: usize,
    bins_ptr: *const u8,
    bins_len: usize,
    files_ptr: *const u8,
    files_len: usize,
) -> i32 {
    let slice = |p: *const u8, n: usize| -> &[u8] {
        if p.is_null() || n == 0 {
            &[]
        } else {
            // SAFETY: the host guarantees `[p, n)` is a live allocation it just filled.
            unsafe { core::slice::from_raw_parts(p, n) }
        }
    };
    let bytes = slice(guest_ptr, guest_len);
    let Ok(prog) = cached_program(bytes) else {
        return 0;
    };
    let Some(eng) = prog.engine() else {
        return 0;
    };
    let argv_raw = slice(argv_ptr, argv_len);
    let mut argv: Vec<&[u8]> = argv_raw
        .split(|&b| b == 0)
        .filter(|s| !s.is_empty())
        .collect();
    if argv.is_empty() {
        argv.push(b"prog");
    }
    let stdin = slice(stdin_ptr, stdin_len);
    let env_owned = run_env();
    let mut env_pairs: Vec<(&str, &str)> = env_owned
        .iter()
        .filter_map(|e| std::str::from_utf8(e).ok()?.split_once('='))
        .collect();
    if !env_pairs.iter().any(|(k, _)| *k == "PATH") {
        env_pairs.push(("PATH", "/bin"));
    }
    if !env_pairs.iter().any(|(k, _)| *k == "HOME") {
        env_pairs.push(("HOME", "/"));
    }
    let owned_cmds = parse_shell_cmds(slice(bins_ptr, bins_len));
    let mut compiled_cmds: Vec<(temen_runtime::Engine, String)> =
        Vec::with_capacity(owned_cmds.len());
    for (name, mut cm) in owned_cmds {
        // Outlining preserves exact interpreted semantics and lets exec'd commands tier up on x2.
        temen_wasm_jit::outline_cap_calls(&mut cm);
        if let Ok(ce) = temen_runtime::compile_bytecode(&cm) {
            compiled_cmds.push((ce, name));
        }
    }
    let commands: Vec<(temen_runtime::Engine, Vec<&str>)> = compiled_cmds
        .iter()
        .map(|(ce, name)| (ce.clone(), vec![name.as_str()]))
        .collect();
    let Some((cfg, posix)) = posix_runtime_build(
        &prog.module,
        &eng,
        &argv,
        &env_pairs,
        stdin,
        &commands,
        false,
        false,
    ) else {
        return 0;
    };
    for (path, data) in blob_entries(slice(files_ptr, files_len)) {
        posix.write_file_if_changed(path, data);
    }
    set_par_recipe(Some(ParRecipeKind::Posix(std::sync::Arc::new(
        ParPosixCfg {
            cfg: std::sync::Mutex::new(Some(cfg)),
            posix,
            nim: None,
        },
    ))));
    1
}

/// #2376 — Publish a **`temen-posix` shell** recipe for Executor 2 over `[guest_ptr, guest_len)`:
/// shares [`posix_shell_build`] with [`temen_run_shell`] (Invariant #15) so the shell's PATH
/// registry (`__stage` ring-filter runner, `primes`, `upper`, …) runs its §14 detached pipeline
/// stages and external commands concurrently across real Web Workers. Read stdout/stderr back via
/// [`temen_par_stdout_len`] / [`temen_par_stderr_len`]. Returns `1`, or `0` on decode error.
#[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
#[no_mangle]
pub extern "C" fn temen_par_powerbox_shell(
    guest_ptr: *const u8,
    guest_len: usize,
    stdin_ptr: *const u8,
    stdin_len: usize,
    cmds_ptr: *const u8,
    cmds_len: usize,
) -> i32 {
    let slice = |p: *const u8, n: usize| -> &[u8] {
        if p.is_null() || n == 0 {
            &[]
        } else {
            // SAFETY: the host guarantees `[p, n)` is a live allocation it just filled.
            unsafe { core::slice::from_raw_parts(p, n) }
        }
    };
    let bytes = slice(guest_ptr, guest_len);
    let Ok(prog) = cached_program(bytes) else {
        return 0;
    };
    let stdin = slice(stdin_ptr, stdin_len);
    let mut owned = parse_shell_cmds(slice(cmds_ptr, cmds_len));
    for (_, cm) in &mut owned {
        temen_wasm_jit::outline_cap_calls(cm);
    }
    let cmds: Vec<(&str, &temen_ir::Module)> = owned.iter().map(|(n, m)| (n.as_str(), m)).collect();
    let (cfg, posix) = posix_shell_build(&prog.module, stdin, &cmds);
    set_par_recipe(Some(ParRecipeKind::Posix(std::sync::Arc::new(
        ParPosixCfg {
            cfg: std::sync::Mutex::new(Some(cfg)),
            posix,
            nim: None,
        },
    ))));
    1
}

/// Clear the published run recipe — the next run is **plain** (compute-only, no powerbox). The
/// recipes are last-published-wins for back-to-back runs of *different* kinds; a plain run after a
/// powerbox run (the playground can run modes in any order) needs this explicit "none" publish, or
/// the stale recipe would seed the new root with args its entry doesn't take.
#[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
#[no_mangle]
pub extern "C" fn temen_par_powerbox_none() {
    set_par_recipe(None);
}

// ---- §22 runtime `Jit.compile` on the wasm tier --------------------------------------------------

/// Publish the runtime-`Jit.compile` powerbox: grants `Jit` (`PAR_JIT_TABLE_LOG2` dispatch-table
/// slots) at slot 0; the root is seeded `[jit]`. The guest builds an IR blob, `compile`s it, and
/// `invoke`s it. Codegen on by default (flip with [`temen_par_jit_set_codegen`] to run the
/// interpreter path for a differential). Call once (on the main thread) before the run; last-published
/// wins. Returns `1`, or `0` on a bad guest module.
#[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
#[no_mangle]
pub extern "C" fn temen_par_powerbox_jit_runtime(guest_ptr: *const u8, guest_len: usize) -> i32 {
    // SAFETY: the host guarantees `[guest_ptr, guest_len)` is a live allocation it just filled.
    let bytes = unsafe { core::slice::from_raw_parts(guest_ptr, guest_len) };
    if temen_encode::decode_module(bytes).is_err() {
        return 0;
    }
    set_par_recipe(Some(ParRecipeKind::JitRt {
        codegen: std::sync::atomic::AtomicBool::new(true),
    }));
    1
}

/// Pointer / length of the accumulated stdout in the run's shared I/O, on-ramp, warm, or POSIX
/// powerbox. Call `len` **first** — it snapshots the buffer under the powerbox lock into a stable
/// stash `ptr` then reads — after the run completes: mid-run output streams through `stream_chunk`
/// (#1414 S5a). `0` when no output-capturing recipe was published.
#[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
#[no_mangle]
pub extern "C" fn temen_par_stdout_len() -> usize {
    let Some(bytes) = par_recipe_stdout() else {
        return 0;
    };
    // SAFETY: the stash slot is only touched from the main thread (the JS host reads results after
    // the run), matching the `temen_run_pb` accessors' single-reader contract.
    unsafe { stash(&mut *core::ptr::addr_of_mut!(PAR_OUT), bytes) };
    unsafe { (*core::ptr::addr_of!(PAR_OUT)).1 }
}
#[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
#[no_mangle]
pub extern "C" fn temen_par_stdout_ptr() -> *const u8 {
    // SAFETY: as above — main-thread single-reader stash.
    unsafe { (*core::ptr::addr_of!(PAR_OUT)).0 }
}
/// The stashed 4d stdout snapshot (`temen_par_stdout_len` fills it; `_ptr` reads it).
#[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
static mut PAR_OUT: (*mut u8, usize) = (core::ptr::null_mut(), 0);

/// [`temen_par_stdout_len`]'s stderr twin — the shared powerbox's stderr, as [`onramp_exec`] returns it.
#[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
#[no_mangle]
pub extern "C" fn temen_par_stderr_len() -> usize {
    let Some(bytes) = par_recipe_stderr() else {
        return 0;
    };
    // SAFETY: as `temen_par_stdout_len` — main-thread single-reader stash.
    unsafe { stash(&mut *core::ptr::addr_of_mut!(PAR_ERR), bytes) };
    unsafe { (*core::ptr::addr_of!(PAR_ERR)).1 }
}
#[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
#[no_mangle]
pub extern "C" fn temen_par_stderr_ptr() -> *const u8 {
    // SAFETY: as above — main-thread single-reader stash.
    unsafe { (*core::ptr::addr_of!(PAR_ERR)).0 }
}
/// The stashed stderr snapshot (`temen_par_stderr_len` fills it; `_ptr` reads it).
#[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
static mut PAR_ERR: (*mut u8, usize) = (core::ptr::null_mut(), 0);

// ---- I22 diagnostics: capture a Rust panic's location+message ----------------------------------
// `panic = "abort"` lowers a Rust panic to a wasm `unreachable`, which reaches the JS host as a bare
// `[pageerror] unreachable` with no location — the exact signature of the Jul 12 nightly `real-browser`
// flake (ISSUES.md I22). A `unreachable` trap unwinds to the host but leaves the instance's memory
// intact, so a panic hook can stash the message here and worker.js reads it back AFTER the trap via
// the accessors below. No new wasm import needed (the threads build instantiates
// with only `env.memory`). Alloc-free in the hook (formats into a stack buffer); the one heap alloc is
// the `Box`ed closure at install, once.
const PAR_PANIC_CAP: usize = 512;
static mut PAR_PANIC_BUF: [u8; PAR_PANIC_CAP] = [0; PAR_PANIC_CAP];
static PAR_PANIC_LEN: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
#[cfg(target_arch = "wasm32")]
static PAR_PANIC_ONCE: std::sync::Once = std::sync::Once::new();

/// Install the panic-capture hook once per shared-memory image. wasm-only: on native this is a no-op
/// so the default hook (backtraces, `#[should_panic]` test output) is untouched.
pub(crate) fn par_install_panic_capture() {
    #[cfg(target_arch = "wasm32")]
    PAR_PANIC_ONCE.call_once(|| {
        std::panic::set_hook(Box::new(|info| {
            use std::io::Write;
            let mut buf = [0u8; PAR_PANIC_CAP];
            let mut cur = std::io::Cursor::new(&mut buf[..]);
            let _ = write!(cur, "{info}"); // Display = "panicked at FILE:LINE:COL:\nMESSAGE"; truncates on overflow
            let n = cur.position() as usize;
            // SAFETY: fixed static buffer. A concurrent double-panic may interleave bytes, but we only
            // need one legible message; publish `len` last (Release) so a reader sees a written prefix.
            unsafe {
                core::ptr::copy_nonoverlapping(
                    buf.as_ptr(),
                    core::ptr::addr_of_mut!(PAR_PANIC_BUF) as *mut u8,
                    n,
                );
            }
            PAR_PANIC_LEN.store(n, std::sync::atomic::Ordering::Release);
        }));
    });
}

/// Pointer to the captured-panic buffer (read `temen_par_last_panic_len` bytes). Valid after any trap.
#[no_mangle]
pub extern "C" fn temen_par_last_panic_ptr() -> *const u8 {
    core::ptr::addr_of!(PAR_PANIC_BUF) as *const u8
}
/// Length of the last captured panic message (0 = none captured this image).
#[no_mangle]
pub extern "C" fn temen_par_last_panic_len() -> usize {
    PAR_PANIC_LEN.load(std::sync::atomic::Ordering::Acquire)
}

// ---- #1414 B6: the parallel driver across Workers --------------------------------------------------
// `temen_runtime::ParallelRun` runs a guest whole, in-Rust, from one call, given a way to start a
// thread and read a clock (`ParallelPlatform`). Here a thread is a Web Worker the page starts,
// running a boxed closure out of the one shared memory, and the clock is the page's. The page never
// blocks, so the run itself starts on a Worker too. A thread runs its own task's tier-ups on its
// Worker's instance of the run's tier-up module (#1414 B6-3).

// The imports the parallel driver's platform needs (`X2_PLATFORM`). (Plain `//`: rustdoc rejects
// `///` on an extern block.)
// - `x2_spawn(start, mem)`: ask the page to start a Worker that runs `temen_x2_thread(start)`. `mem`
//   is the foreign memory the thread's window lives in (a detached child's own, [`child_window`]),
//   or -1: the page hands it to the Worker, which registers it under the same id before it runs the
//   thread. 0 when the request is posted; nonzero when this agent cannot start Workers.
// - `x2_now_ms()`: milliseconds since the epoch, below a millisecond, on a clock every Worker reads
//   alike (`performance.timeOrigin + performance.now()`).
// - `x2_tierup(module, func, types, nparams, nresults, argv, argc, win, mapped, over, out, mem, work)`:
//   run `f{func}(win, env, ...argv)` (or PIC table slot `func`) of program `module`'s emit on this
//   Worker's emitted tier, with `"mapped"` set, and write its results at `out`. When `types` is
//   non-null (`nparams + nresults > 0`), `types` holds the `nparams` parameter type codes followed
//   by `nresults` result type codes ([`scalar_type_code`]) for scalar `i32`/`i64`/`f32`/`f64`
//   marshalling (`#3557`); otherwise all slots are `i64`. Returns how many results were written, or
//   `-(1 + code)` when it trapped with `code`. The emitted code's fuel checks look at the end word
//   at `over`, and once it is set the next one ends the call ([`temen_runtime::EmittedCall::end`]).
//   With `mem` -1 the program runs over the engine's memory at `win` (a PIC linked program, a leaf
//   image, a non-root child module emit, or the run's own [`temen_x2_wasm_ptr`]). Otherwise `mem`
//   is a detached child's foreign memory, which the Worker registered, and the program a granted
//   module ([`temen_x2_program_len`]): the window starts past the child's header and the call's
//   context is in it (#1414 ED-2).
// - `x2_invoke(code, wasm, wasm_len, types, nparams, nresults, argv, win, mapped, over, out)`: as
//   `x2_tierup`, for the entry `f0` of the §22 unit the guest invoked with code handle `code`, whose
//   emitted module is `[wasm, wasm + wasm_len)`. The unit's parameter and then result types are the
//   bytes at `types` ([`scalar_type_code`]): the argument and result slots carry them.
#[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
#[link(wasm_import_module = "temen_host")]
extern "C" {
    fn x2_spawn(start: *mut core::ffi::c_void, mem: i32, hand_off: i32) -> i32;
    fn x2_now_ms() -> f64;
    fn x2_tierup(
        module: u32,
        func: u32,
        types: *const u8,
        nparams: u32,
        nresults: u32,
        argv: *const i64,
        argc: u32,
        win: u32,
        mapped: u64,
        over: u32,
        out: *mut i64,
        mem: i32,
        work: *mut u64,
    ) -> i32;
    fn x2_invoke(
        code: i32,
        wasm: *const u8,
        wasm_len: u32,
        types: *const u8,
        nparams: u32,
        nresults: u32,
        argv: *const i64,
        win: u32,
        mapped: u64,
        over: u32,
        out: *mut i64,
    ) -> i32;
}

/// The run's tier-up module, which each Worker instantiates when it first runs emitted code. Empty
/// when no function of the run tiers up.
#[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
static X2_WASM: std::sync::Mutex<Option<std::sync::Arc<[u8]>>> = std::sync::Mutex::new(None);

/// The granted modules the run's children tier up into (#1414 ED-2), by program index: what the
/// tier's module emitter emitted for them ([`module_emitter`]).
#[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
static X2_PROGRAMS: std::sync::Mutex<Option<Programs>> = std::sync::Mutex::new(None);

/// The leaf images the run runs whole (#1414 5c), by program index: what the tier's leaf emitter
/// emitted for them ([`leaf_emitter`]). The run's root is program 0, and an image a process execs
/// or spawns has its own. A program a child also runs as a granted module has its module emit in
/// [`X2_PROGRAMS`]: a leaf runs over the engine's memory, a child over its own.
#[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
static X2_LEAVES: std::sync::Mutex<Option<Programs>> = std::sync::Mutex::new(None);

/// Stage 4 compile-once PIC linked programs emitted for this run (`#3557`), by `mod_id`: what
/// [`linked_emitter`] stored for the PIC root and each detached PIC child domain. Entries remain
/// immutable and pinned in memory for the duration of the run so Workers can read library wasm,
/// per-domain GOT pointers, and shim bytes concurrently without copying.
#[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
static X2_LINKED: std::sync::Mutex<Option<LinkedPrograms>> = std::sync::Mutex::new(None);

/// Look up the [`LinkedProgramEmit`] for `module` in [`X2_LINKED`].
#[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
fn x2_linked_program(module: u32) -> Option<std::sync::Arc<LinkedProgramEmit>> {
    let linked = X2_LINKED
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .clone()?;
    let map = linked.lock().unwrap_or_else(|e| e.into_inner());
    map.get(&module).cloned()
}

/// `#3557`: number of Stage 4 compile-once PIC libraries in linked program `module` (`0` when
/// `module` is not a Stage 4 PIC linked program).
#[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
#[no_mangle]
pub extern "C" fn temen_x2_program_pic_count(module: u32) -> u32 {
    x2_linked_program(module).map_or(0, |lp| lp.libs.len() as u32)
}

/// `#3557`: total `WebAssembly.Table` size (guest power-of-two table + synthetic host-import bounce
/// slots) for Stage 4 PIC linked program `module`.
#[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
#[no_mangle]
pub extern "C" fn temen_x2_program_pic_table_size(module: u32) -> u32 {
    x2_linked_program(module).map_or(0, |lp| lp.table_size)
}

/// `#3557`: content-addressed compile-once cache key for library `lib` of Stage 4 PIC linked
/// program `module` (written to this Worker's thread-local [`temen_x2_program_key_ptr`], returns
/// byte length or `0`).
#[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
#[no_mangle]
pub extern "C" fn temen_x2_program_pic_lib_key(module: u32, lib: u32) -> usize {
    let key =
        x2_linked_program(module).and_then(|lp| lp.libs.get(lib as usize).map(|l| l.key.bytes()));
    X2_KEY.with(|slot| *slot.borrow_mut() = key.unwrap_or([0; EMIT_KEY_LEN]));
    key.map_or(0, |_| EMIT_KEY_LEN)
}

/// `#3557`: pointer to this Worker's thread-local 32-byte key buffer populated by
/// [`temen_x2_program_pic_lib_key`].
#[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
#[no_mangle]
pub extern "C" fn temen_x2_program_key_ptr() -> *const u8 {
    X2_KEY.with(|slot| slot.borrow().as_ptr())
}

/// `#3557`: emitted PIC wasm byte pointer for library `lib` of Stage 4 PIC linked program `module`.
#[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
#[no_mangle]
pub extern "C" fn temen_x2_program_pic_lib_wasm_ptr(module: u32, lib: u32) -> *const u8 {
    x2_linked_program(module)
        .and_then(|lp| lp.libs.get(lib as usize).map(|l| l.lib.wasm.as_ptr()))
        .unwrap_or(core::ptr::null())
}

/// `#3557`: byte length of [`temen_x2_program_pic_lib_wasm_ptr`].
#[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
#[no_mangle]
pub extern "C" fn temen_x2_program_pic_lib_wasm_len(module: u32, lib: u32) -> usize {
    x2_linked_program(module)
        .and_then(|lp| lp.libs.get(lib as usize).map(|l| l.lib.wasm.len()))
        .unwrap_or(0)
}

/// `#3557`: engine linear-memory byte pointer to library `lib`'s per-domain GOT table (written into
/// the library instance's exported `"got"` global).
#[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
#[no_mangle]
pub extern "C" fn temen_x2_program_pic_lib_got_ptr(module: u32, lib: u32) -> *const u8 {
    x2_linked_program(module)
        .and_then(|lp| {
            lp.libs
                .get(lib as usize)
                .map(|l| l.got.as_ptr() as *const u8)
        })
        .unwrap_or(core::ptr::null())
}

/// `#3557`: starting global `WebAssembly.Table` slot (`ref_func_base`) for library `lib`.
#[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
#[no_mangle]
pub extern "C" fn temen_x2_program_pic_lib_fbase(module: u32, lib: u32) -> u32 {
    x2_linked_program(module)
        .and_then(|lp| lp.libs.get(lib as usize).map(|l| l.fbase))
        .unwrap_or(0)
}

/// `#3557`: local function count for library `lib` of Stage 4 PIC linked program `module`.
#[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
#[no_mangle]
pub extern "C" fn temen_x2_program_pic_lib_nfuncs(module: u32, lib: u32) -> u32 {
    x2_linked_program(module)
        .and_then(|lp| lp.libs.get(lib as usize).map(|l| l.nfuncs))
        .unwrap_or(0)
}

/// `#3557`: batched B2 bounce-shim wasm bytes (for unemitted library functions and bounceable
/// retained domain imports) for Stage 4 PIC linked program `module`.
#[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
#[no_mangle]
pub extern "C" fn temen_x2_program_pic_shims_ptr(module: u32) -> *const u8 {
    x2_linked_program(module).map_or(core::ptr::null(), |lp| lp.shims_wasm.as_ptr())
}

/// `#3557`: byte length of [`temen_x2_program_pic_shims_ptr`].
#[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
#[no_mangle]
pub extern "C" fn temen_x2_program_pic_shims_len(module: u32) -> usize {
    x2_linked_program(module).map_or(0, |lp| lp.shims_wasm.len())
}

/// Look up per-slot scalar type codes `(param_types, result_types)` for `module`/`func` (`#3557`).
/// Returns `None` when the target uses the legacy all-`i64` ABI.
#[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
fn x2_region_slot_types(module: u32, func: u32, is_leaf: bool) -> Option<(Vec<u8>, Vec<u8>)> {
    if let Some(lp) = x2_linked_program(module) {
        return lp.slot_types.get(func as usize).cloned();
    }
    if is_leaf {
        return None;
    }
    let programs = X2_PROGRAMS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .clone()?;
    let map = programs.lock().unwrap_or_else(|e| e.into_inner());
    map.get(&module)
        .and_then(|e| e.as_ref())
        .and_then(|e| e.slot_types.as_ref())
        .and_then(|st| st.get(func as usize).cloned())
}

/// Program `module`'s emit in `programs` ([`X2_PROGRAMS`] or [`X2_LEAVES`]), for the Worker to copy
/// ([`temen_x2_bytes_ptr`]): its length, `0` when the run emitted none for it.
#[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
fn x2_emit_len(programs: &std::sync::Mutex<Option<Programs>>, module: u32) -> usize {
    let programs = programs.lock().unwrap_or_else(|e| e.into_inner()).clone();
    let wasm = programs.and_then(|p| {
        let p = p.lock().unwrap_or_else(|e| e.into_inner());
        p.get(&module).cloned().flatten().map(|e| e.wasm)
    });
    x2_keep(wasm)
}

/// Program `module`'s module emit ([`X2_PROGRAMS`]), for the Worker to copy
/// ([`temen_x2_bytes_ptr`]): its length, `0` when the run emitted none for it.
#[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
#[no_mangle]
pub extern "C" fn temen_x2_program_len(module: u32) -> usize {
    x2_emit_len(&X2_PROGRAMS, module)
}

/// `#3589`: content-addressed 37-byte `EmitKey` for monolithic child program `module`
/// ([`X2_PROGRAMS`]), written to this Worker's [`temen_x2_program_key_ptr`] so `worker.js` can
/// check the engine-wide shared `WebAssembly.Module` cache before slicing bytes out of linear
/// memory or invoking synchronous `new WebAssembly.Module`. Returns `37` or `0`.
#[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
#[no_mangle]
pub extern "C" fn temen_x2_program_key(module: u32) -> usize {
    let programs = X2_PROGRAMS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .clone();
    let key = programs.and_then(|p| {
        let p = p.lock().unwrap_or_else(|e| e.into_inner());
        p.get(&module)
            .and_then(|e| e.as_ref())
            .map(|e| e.key.bytes())
    });
    X2_KEY.with(|slot| *slot.borrow_mut() = key.unwrap_or([0; EMIT_KEY_LEN]));
    key.map_or(0, |_| EMIT_KEY_LEN)
}

#[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
static X2_PREEMIT_QUEUE: std::sync::Mutex<Vec<std::sync::Arc<temen_runtime::BytecodeCode>>> =
    std::sync::Mutex::new(Vec::new());

/// Populate [`X2_PREEMIT_QUEUE`] with uncached Stage 4 PIC libraries from `staged.linked_children`
/// (plus `root_linked` if any), sorted largest-first so a background pool Worker can emit them in
/// parallel with root/sibling startup (`#3589`).
#[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
fn populate_x2_preemit_queue(staged: &Staged, root_linked: Option<&temen_runtime::LinkedProgram>) {
    let page_log2 = temen_mem::host_page_size().trailing_zeros() as u8;
    let mut seen: std::collections::HashSet<[u8; 32]> = std::collections::HashSet::new();
    let mut jobs: Vec<std::sync::Arc<temen_runtime::BytecodeCode>> = Vec::new();
    let cached = PIC_WASM_CACHE.lock().unwrap_or_else(|e| e.into_inner());
    let mut push_lp = |lp: &temen_runtime::LinkedProgram| {
        let Some(libs) = lp.bytecode_libs() else {
            return;
        };
        for code in libs {
            let Some(pm) = code.pic_meta.as_ref() else {
                continue;
            };
            if !seen.insert(pm.unit_digest) {
                continue;
            }
            let key = (pm.unit_digest, true, page_log2);
            if cached.as_ref().is_some_and(|m| m.contains_key(&key)) {
                continue;
            }
            jobs.push(std::sync::Arc::clone(code));
        }
    };
    if let Some(rl) = root_linked {
        push_lp(rl);
    }
    for (_, lp) in &staged.linked_children {
        push_lp(lp);
    }
    drop(cached);
    // Largest libraries last so `Vec::pop()` pops largest-first (keeping peak transient decode
    // slabs early before smaller emitted wasm blobs accumulate in linear memory).
    jobs.sort_by_key(|c| c.pic_meta.as_ref().map_or(0, |pm| pm.raw_unit_ir.len()));
    let mut q = X2_PREEMIT_QUEUE.lock().unwrap_or_else(|e| e.into_inner());
    *q = jobs;
}

/// `#3589`: number of uncached Stage 4 PIC libraries queued for background pre-emit.
/// Uses `try_lock` so the main thread never blocks.
#[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
#[no_mangle]
pub extern "C" fn temen_x2_preemit_count() -> u32 {
    X2_PREEMIT_QUEUE.try_lock().map_or(0, |q| q.len() as u32)
}

#[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
thread_local! {
    static X2_PREEMIT_LIB: std::cell::RefCell<Option<std::sync::Arc<temen_wasm_jit::PicWasmLib>>> =
        const { std::cell::RefCell::new(None) };
}

/// `#3589`: pop and emit one queued Stage 4 PIC library on a background Executor 2 Worker.
/// On success (`> 0`), returns the emitted wasm byte length, stores the 32-byte `EmitKey` in
/// [`temen_x2_program_key_ptr`], and pins the zero-copy `Arc<PicWasmLib>` for
/// [`temen_x2_preemit_wasm_ptr`]. Returns `0` (and releases the pin) when the queue is empty.
#[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
#[no_mangle]
pub extern "C" fn temen_x2_preemit_next() -> usize {
    let page_log2 = temen_mem::host_page_size().trailing_zeros() as u8;
    loop {
        let job = {
            let mut q = X2_PREEMIT_QUEUE.lock().unwrap_or_else(|e| e.into_inner());
            q.pop()
        };
        let Some(code) = job else {
            X2_PREEMIT_LIB.with(|s| *s.borrow_mut() = None);
            return 0;
        };
        if let Some((digest, lib)) = compile_pic_lib_wasm_cached(&code, true, page_log2) {
            let key = EmitKey {
                digest,
                entry: u32::from(page_log2),
                leaf: false,
                parks: false,
                paged: true,
                shared: true,
            }
            .bytes();
            let len = lib.wasm.len();
            X2_KEY.with(|slot| *slot.borrow_mut() = key);
            X2_PREEMIT_LIB.with(|s| *s.borrow_mut() = Some(lib));
            return len;
        }
    }
}

/// `#3589`: pointer to the zero-copy emitted wasm bytes pinned by [`temen_x2_preemit_next`].
#[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
#[no_mangle]
pub extern "C" fn temen_x2_preemit_wasm_ptr() -> *const u8 {
    X2_PREEMIT_LIB.with(|s| {
        s.borrow()
            .as_ref()
            .map_or(core::ptr::null(), |lib| lib.wasm.as_ptr())
    })
}

/// #1414 5c: program `module`'s leaf image ([`X2_LEAVES`]), for the Worker to copy
/// ([`temen_x2_bytes_ptr`]): its length, `0` when the run runs none for it. A tier-up over the
/// engine's memory runs its program's leaf when there is one; otherwise its program is the run's
/// own, whose region emit it runs.
#[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
#[no_mangle]
pub extern "C" fn temen_x2_leaf_len(module: u32) -> usize {
    let is_leaf = X2_CALL.with(|c| {
        c.get().is_none_or(|p| {
            // SAFETY: `p` is the live `EmittedCall` installed by `x2_run` on this thread.
            unsafe { (*p).is_leaf }
        })
    });
    if !is_leaf {
        return 0;
    }
    x2_emit_len(&X2_LEAVES, module)
}

/// The run's tier-up module ([`X2_WASM`]): its bytes.
#[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
#[no_mangle]
pub extern "C" fn temen_x2_wasm_ptr() -> *const u8 {
    let wasm = X2_WASM.lock().unwrap_or_else(|e| e.into_inner());
    wasm.as_deref().map_or(core::ptr::null(), <[u8]>::as_ptr)
}

/// The run's tier-up module ([`X2_WASM`]): its length.
#[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
#[no_mangle]
pub extern "C" fn temen_x2_wasm_len() -> usize {
    let wasm = X2_WASM.lock().unwrap_or_else(|e| e.into_inner());
    wasm.as_deref().map_or(0, <[u8]>::len)
}

/// The run's program's signatures: its dispatch table's natural prefix, whose slots a Worker fills
/// with the tier-up module's `f{i}`, or a bounce shim for a function it does not take
/// ([`temen_x2_shim_len`]).
#[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
static X2_SIGS: std::sync::Mutex<Vec<(Vec<temen_ir::ValType>, Vec<temen_ir::ValType>)>> =
    std::sync::Mutex::new(Vec::new());

/// The `log2` size of the run's dispatch table: the `WebAssembly.Table` each Worker fills.
#[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
static X2_TABLE_LOG2: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// The emitted call running on this thread ([`x2_run`]), its lifetime erased while it runs.
#[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
type X2Call = *mut temen_runtime::EmittedCall<'static>;

#[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
thread_local! {
    /// The emitted call running on this thread: what its code's calls back into the engine reach.
    static X2_CALL: std::cell::Cell<Option<X2Call>> = const { std::cell::Cell::new(None) };
    /// The trap the last bounce ended in, which the emitted code unwinds over.
    static X2_BOUNCE_TRAP: std::cell::Cell<Option<temen_kernel::Trap>> =
        const { std::cell::Cell::new(None) };
    /// The bytes the last [`temen_x2_slot_wasm_len`] or [`temen_x2_shim_len`] fetched
    /// ([`temen_x2_bytes_ptr`]).
    static X2_BYTES: std::cell::RefCell<Option<std::sync::Arc<[u8]>>> =
        const { std::cell::RefCell::new(None) };
    /// Thread-local 32-byte key buffer for [`temen_x2_program_pic_lib_key`] so concurrent Workers
    /// never race on a shared static (`#3557`).
    static X2_KEY: std::cell::RefCell<[u8; EMIT_KEY_LEN]> =
        const { std::cell::RefCell::new([0; EMIT_KEY_LEN]) };
}

/// Run one call on this thread's emitted tier ([`temen_runtime::ParallelTier::run`]): a tier-up
/// through `x2_tierup`, or a §22 invoke through `x2_invoke`. The emitted code's calls back into the
/// engine (`temen_x2_*`) reach the call while it runs. A trap in a bounce is the call's, else the
/// emitted code's own.
#[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
fn x2_run(call: &mut temen_runtime::EmittedCall<'_>) -> Result<(), temen_kernel::Trap> {
    // Enough for any result list the i64-slot transport carries.
    let mut out = [0i64; temen_wasm_jit::XCALL_MAX_SLOTS];
    let (argv, argc) = (call.argv.as_ptr(), call.argv.len() as u32);
    let (win, mapped) = (call.win as usize as u32, call.mapped);
    let over = call.end.as_ptr() as usize as u32;
    let mem = call.memory.map_or(-1, |id| id as i32);
    let unit = match call.target {
        temen_runtime::EmittedTarget::Region { module, func } => {
            let (types, nparams, nresults) = match x2_region_slot_types(module, func, call.is_leaf)
            {
                Some((pt, rt)) if !pt.is_empty() || !rt.is_empty() => {
                    let np = pt.len() as u32;
                    let nr = rt.len() as u32;
                    let mut buf = Vec::with_capacity(pt.len() + rt.len());
                    buf.extend_from_slice(&pt);
                    buf.extend_from_slice(&rt);
                    (buf, np, nr)
                }
                _ => (Vec::new(), 0, 0),
            };
            Err((module, func, types, nparams, nresults))
        }
        // A Worker runs a unit over the engine's memory: executor 2's root, whose units these are,
        // has its window there (#1414 5d).
        temen_runtime::EmittedTarget::Unit { .. } if call.memory.is_some() => {
            return Err(temen_kernel::Trap::Malformed)
        }
        temen_runtime::EmittedTarget::Unit {
            code,
            wasm,
            params,
            results,
        } => {
            // The rules surface only a unit whose types the i64 slots carry.
            let types: Option<Vec<u8>> = params
                .iter()
                .chain(results)
                .map(|t| scalar_type_code(*t))
                .collect();
            let types = types.ok_or(temen_kernel::Trap::Malformed)?;
            Ok((
                code,
                std::sync::Arc::clone(wasm),
                types,
                params.len() as u32,
                results.len() as u32,
            ))
        }
    };
    let ptr: *mut temen_runtime::EmittedCall<'_> = call;
    // SAFETY: only the lifetime is erased, and the pointer is taken back below, before `call` is
    // used again.
    let ptr: X2Call = unsafe { std::mem::transmute(ptr) };
    let outer = X2_CALL.with(|c| c.replace(Some(ptr)));
    X2_BOUNCE_TRAP.with(|t| t.set(None));
    // #2474: the fuel the emitted code burns, which the Worker counts.
    let mut work = 0u64;
    // SAFETY: `argv`, `out`, `work`, the unit's bytes and types are live for the call; `win` and
    // `over` are this run's.
    let n = unsafe {
        match &unit {
            Err((module, func, types, nparams, nresults)) => {
                let types_ptr = if types.is_empty() {
                    core::ptr::null()
                } else {
                    types.as_ptr()
                };
                x2_tierup(
                    *module,
                    *func,
                    types_ptr,
                    *nparams,
                    *nresults,
                    argv,
                    argc,
                    win,
                    mapped,
                    over,
                    out.as_mut_ptr(),
                    mem,
                    &mut work,
                )
            }
            Ok((code, wasm, types, nparams, nresults)) => x2_invoke(
                *code,
                wasm.as_ptr(),
                wasm.len() as u32,
                types.as_ptr(),
                *nparams,
                *nresults,
                argv,
                win,
                mapped,
                over,
                out.as_mut_ptr(),
            ),
        }
    };
    X2_CALL.with(|c| c.set(outer));
    if n < 0 {
        let bounced = X2_BOUNCE_TRAP.with(|t| t.take());
        return Err(bounced.unwrap_or_else(|| emitted_kernel_trap(-(n + 1))));
    }
    call.results = out[..n as usize].to_vec();
    call.work = work;
    Ok(())
}

/// `f` on the emitted call running on this thread; `None` when there is none.
#[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
fn x2_call<R>(f: impl FnOnce(&mut temen_runtime::EmittedCall<'static>) -> R) -> Option<R> {
    let call = X2_CALL.with(|c| c.get())?;
    // SAFETY: set by `x2_run` for the call running on this thread, which outlives its callbacks.
    Some(f(unsafe { &mut *call }))
}

/// Keep `bytes` for the Worker to copy ([`temen_x2_bytes_ptr`]) and return their length (`0` for
/// none).
#[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
fn x2_keep(bytes: Option<std::sync::Arc<[u8]>>) -> usize {
    X2_BYTES.with(|b| {
        let len = bytes.as_ref().map_or(0, |w| w.len());
        *b.borrow_mut() = bytes;
        len
    })
}

/// The emitted code's call back into the interpreter (`env.call_interp`): function `target`, with
/// its arguments at `args_ptr` (the call scratch, `XCALL_MAX_SLOTS` i64s) and its results written
/// back there, over the running call's task. `spill_len` is how many words the emitted frames beneath
/// it pushed to the thread's spill stack ([`temen_x2_spill_ptr`]). `0` on success; `1` when it
/// trapped.
#[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
#[no_mangle]
pub extern "C" fn temen_x2_call_interp(target: u32, args_ptr: *mut u8, spill_len: usize) -> i32 {
    // SAFETY: the emitted code passes its env cell's call scratch, `XCALL_MAX_SLOTS` i64s wide.
    let io = unsafe {
        core::slice::from_raw_parts_mut(args_ptr as *mut i64, temen_wasm_jit::XCALL_MAX_SLOTS)
    };
    match x2_call(|c| c.bounce(target, io, spill_len)) {
        Some(Ok(_)) => 0,
        Some(Err(t)) => {
            X2_BOUNCE_TRAP.with(|c| c.set(Some(t)));
            1
        }
        None => 1,
    }
}

/// #2688 — parameter and result slot counts for Executor 2 bounce `target`, packed as
/// `(in_slots << 16) | out_slots` so `windowTier` copies only the live scratch prefix instead of
/// all `XCALL_MAX_SLOTS * 8` bytes both ways. Falls back to `XCALL_MAX_SLOTS` when unknown.
#[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
#[no_mangle]
pub extern "C" fn temen_x2_bounce_slots(target: u32) -> u32 {
    pack_bounce_slots(x2_call(|c| c.bounce_slots(target)).flatten())
}

/// #2275 — where a memory fault in the running call's emitted code faulted: the address its guard
/// left in the env cell at [`temen_wasmjit_fault_off`], window-relative (`-1` there means none). The
/// Worker hands it over before the call returns its trap, and the task's window records it
/// ([`temen_runtime::EmittedCall::fault`]), so the run reports it as it reports an interpreted fault.
#[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
#[no_mangle]
pub extern "C" fn temen_x2_deliver_fault_addr(addr: i64) {
    x2_call(|c| c.fault = u64::try_from(addr).ok());
}

/// #1773 — read the active vCPU's `vcpu.tls` word for the running Executor 2 emitted call.
#[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
#[no_mangle]
pub extern "C" fn temen_x2_tls() -> i64 {
    x2_call(|c| c.tls).unwrap_or(0)
}

/// #1773 — write back the active vCPU's `vcpu.tls` word from the env cell (`temen_wasmjit_tls_off`).
#[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
#[no_mangle]
pub extern "C" fn temen_x2_set_tls(val: i64) {
    x2_call(|c| c.tls = val);
}

/// `#1997` — draw up to `max_slice` fuel units from the active parallel task's `FuelCell` /
/// `BudgetTree` for an emitted wasm-JIT slice. Returns `>= 0`, or `-1` on kill/end (staging the
/// exact trap in `X2_BOUNCE_TRAP`).
#[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
#[no_mangle]
pub extern "C" fn temen_x2_fuel_draw(max_slice: u64) -> i64 {
    match x2_call(|c| c.draw_fuel(max_slice)) {
        Some(Ok(n)) => n as i64,
        Some(Err(t)) => {
            X2_BOUNCE_TRAP.with(|b| b.set(Some(t)));
            -1
        }
        None => max_slice.min(i64::MAX as u64) as i64,
    }
}

/// `#1997` — refund `remaining` unburned fuel units back to the active parallel task's `FuelCell`.
#[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
#[no_mangle]
pub extern "C" fn temen_x2_fuel_refund(remaining: i64) {
    if remaining > 0 {
        let _ = x2_call(|c| c.refund_fuel(remaining as u64));
    }
}

/// `#1997` / `#2280` — refill emitted `$fuel` at an `env.trap(OUT_OF_FUEL)` checkpoint on a Web
/// Worker carrier: blocks while `SIGSTOP`-paused, aborts on `SIGKILL`/ended, and draws from the
/// task's `BudgetTree`. Returns `M - 1 >= 0` to continue, or `-1` to abort.
#[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
#[no_mangle]
pub extern "C" fn temen_x2_fuel_refill(max_slice: u64, extra_burned: u64) -> i64 {
    match x2_call(|c| c.refill_fuel(max_slice, extra_burned)) {
        Some(Ok(Some(n))) => n as i64,
        Some(Ok(None)) | None => -1,
        Some(Err(t)) => {
            X2_BOUNCE_TRAP.with(|b| b.set(Some(t)));
            -1
        }
    }
}

/// #2443 — execution context slot within a detached child's foreign window header (`0` for root,
/// `1..DETACHED_CONTEXTS` for concurrent emitted child threads).
#[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
#[no_mangle]
pub extern "C" fn temen_x2_context_slot() -> u32 {
    x2_call(|c| c.context_slot).unwrap_or(0)
}

/// The `log2` size of the run's dispatch table ([`X2_TABLE_LOG2`]).
#[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
#[no_mangle]
pub extern "C" fn temen_x2_table_log2() -> u32 {
    X2_TABLE_LOG2.load(std::sync::atomic::Ordering::Relaxed) as u32
}

/// How many functions the run's program has: its dispatch table's natural prefix ([`X2_SIGS`]).
#[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
#[no_mangle]
pub extern "C" fn temen_x2_nfuncs() -> usize {
    X2_SIGS.lock().unwrap_or_else(|e| e.into_inner()).len()
}

/// The generation of the running call's dispatch table ([`temen_runtime::EmittedCall::table_gen`]):
/// a Worker rebuilds its table only when this moved.
#[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
#[no_mangle]
pub extern "C" fn temen_x2_table_gen() -> u32 {
    x2_call(|c| c.table_gen()).unwrap_or(0)
}

/// The `(domain, unit)` installed or `ref.func`-reserved at `slot` of the running call's dispatch
/// table, packed `domain << 32 | unit` (`-1` for none): the key a Worker caches the slot's emitted
/// unit by.
#[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
#[no_mangle]
pub extern "C" fn temen_x2_slot_unit(slot: u32) -> i64 {
    x2_call(|c| c.slot_unit(slot))
        .flatten()
        .map_or(-1, |(d, u)| ((d as i64) << 32) | u as i64)
}

/// Function index (`f{i}`) within the §22 unit occupying `slot` (`0` for entry or none; `#2326`).
#[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
#[no_mangle]
pub extern "C" fn temen_x2_slot_func(slot: u32) -> u32 {
    x2_call(|c| c.slot_unit_func(slot))
        .flatten()
        .map_or(0, |(_, _, fi)| fi)
}

/// The emitted wasm of the unit installed at `slot` of the running call's dispatch table: its
/// length (`0` for an empty slot or a unit that stays on the interpreter), the bytes at
/// [`temen_x2_bytes_ptr`].
#[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
#[no_mangle]
pub extern "C" fn temen_x2_slot_wasm_len(slot: u32) -> usize {
    x2_keep(x2_call(|c| c.slot_unit(slot).and_then(|u| c.unit_wasm(u))).flatten())
}

/// The bounce shim for `slot` of the running call's dispatch table: a one-function module (export
/// `"t"`, [`temen_wasm_jit::emit_slot_trampoline`]) with the slot's function's signature, which
/// bounces to `env.call_interp(slot, …)`. Its length (`0` for an empty slot or a signature the
/// slots cannot carry), the bytes at [`temen_x2_bytes_ptr`].
#[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
#[no_mangle]
pub extern "C" fn temen_x2_shim_len(slot: u32) -> usize {
    let natural = X2_SIGS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get(slot as usize)
        .cloned();
    let sig = natural.or_else(|| {
        x2_call(|c| {
            c.slot_unit_func(slot)
                .and_then(|(d, u, fi)| c.unit_func_sig((d, u), fi))
        })
        .flatten()
        .map(|(p, r)| (p.into_vec(), r.into_vec()))
    });
    let shim = sig.and_then(|(params, results)| {
        temen_wasm_jit::emit_slot_trampoline(&params, &results, slot, true).ok()
    });
    x2_keep(shim.map(Into::into))
}

/// The bytes the last [`temen_x2_slot_wasm_len`] or [`temen_x2_shim_len`] fetched.
#[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
#[no_mangle]
pub extern "C" fn temen_x2_bytes_ptr() -> *const u8 {
    X2_BYTES.with(|b| {
        b.borrow()
            .as_ref()
            .map_or(core::ptr::null(), |w| w.as_ptr())
    })
}

/// The running call's window's committed extent now ([`temen_runtime::EmittedCall::mapped_now`]):
/// what a Worker gives its instances' `"mapped"` after a bounce.
#[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
#[no_mangle]
pub extern "C" fn temen_x2_mapped_now() -> u64 {
    x2_call(|c| c.mapped_now()).unwrap_or(0)
}

/// Whether the running call is page-checked ([`temen_runtime::EmittedCall::pagestate`]): 1 or 0.
#[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
#[no_mangle]
pub extern "C" fn temen_x2_paged() -> i32 {
    x2_call(|c| c.pagestate().is_some() as i32).unwrap_or(0)
}

/// The base of the running thread's spill stack ([`temen_runtime::EmittedCall::spill`]), which lives
/// as long as the thread: null when its tier does not spill.
#[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
#[no_mangle]
pub extern "C" fn temen_x2_spill_ptr() -> *mut u64 {
    x2_call(|c| c.spill().map(|(base, _)| base))
        .flatten()
        .unwrap_or(core::ptr::null_mut())
}

/// The size of the running thread's spill stack in bytes ([`temen_runtime::EmittedCall::spill`]):
/// `0` when its tier does not spill.
#[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
#[no_mangle]
pub extern "C" fn temen_x2_spill_bytes() -> usize {
    x2_call(|c| c.spill().map_or(0, |(_, words)| words * 8)).unwrap_or(0)
}

/// The running call's page-state table ([`temen_runtime::EmittedCall::pagestate`]): what a Worker
/// gives its instances' `"pagestate"` at the call and after each bounce. Null when the call is not
/// page-checked.
#[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
#[no_mangle]
pub extern "C" fn temen_x2_pagestate_ptr() -> *const u8 {
    x2_call(|c| c.pagestate().map(|(base, _)| base))
        .flatten()
        .unwrap_or(core::ptr::null())
}

/// The length of the running call's page-state table ([`temen_x2_pagestate_ptr`]), which a Worker
/// copies into a detached child's header (#1414 ED-2): `0` when the call is not page-checked.
#[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
#[no_mangle]
pub extern "C" fn temen_x2_pagestate_len() -> usize {
    x2_call(|c| c.pagestate().map_or(0, |(_, len)| len)).unwrap_or(0)
}

/// Monotonic page-map mutation version of the running call's domain (`#2592`), used by foreign
/// detached child `windowTier`s as their `pagestate` cache stamp.
#[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
#[no_mangle]
pub extern "C" fn temen_x2_pagestate_version() -> u64 {
    x2_call(|c| c.pagestate_version()).unwrap_or(0)
}

/// The parallel driver's [`temen_runtime::ParallelPlatform`] in a browser: each thread a Worker,
/// and the page's clock.
#[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
const X2_PLATFORM: temen_runtime::ParallelPlatform = temen_runtime::ParallelPlatform {
    spawn: |f, window| {
        let start = Box::into_raw(Box::new(f));
        let (mem, hand_off) = window.map_or((-1, 0), |w| (w.id as i32, i32::from(w.hand_off)));
        // SAFETY: on success the page hands `start` to exactly one Worker, which takes it back.
        if unsafe { x2_spawn(start.cast(), mem, hand_off) } == 0 {
            return Ok(());
        }
        // SAFETY: no Worker will run it, so it is still ours.
        drop(unsafe { Box::from_raw(start) });
        Err(())
    },
    // SAFETY: a pure import.
    now_ns: || (unsafe { x2_now_ms() } * 1e6) as u64,
};

/// A browser run's `mem` grant when its embedder sets none (#1414 D5): 512 MiB. A window's memory is
/// made to hold it ([`root_window`], [`child_window`]), and V8 reserves a shared memory's maximum as
/// address space, which a page has a few GiB of.
pub const DEFAULT_MEM_GRANT: u64 = 512 << 20;
static MEM_GRANT: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(DEFAULT_MEM_GRANT);
static WORKER_WALL_CLOCK: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
static OBSERVE_DOMAINS: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
static LAST_RUN_REPORT: std::sync::Mutex<Vec<u8>> = std::sync::Mutex::new(Vec::new());

/// Set the `mem` grant of the runs opened after this (#1414 D5): `bytes`, or with 0 the default
/// ([`DEFAULT_MEM_GRANT`]). It bounds what a run's guest maps, its windows and its children's
/// included, and each window's memory is made to hold it.
#[no_mangle]
pub extern "C" fn temen_set_mem_grant(bytes: u64) {
    let bytes = if bytes == 0 { DEFAULT_MEM_GRANT } else { bytes };
    MEM_GRANT.store(bytes, std::sync::atomic::Ordering::Relaxed);
}

/// Opt into real blocking wall-clock sleeps (`Condvar::wait_timeout` / `memory.atomic.wait32`) for
/// synchronous run-to-completion runs inside a private-memory browser Web Worker (`#2576`).
///
/// MUST only be enabled in an off-main-thread Worker with its own `WebAssembly.Memory` (such as
/// `card-worker.js`); never on the browser main thread (where `Atomics.wait` throws).
#[no_mangle]
pub extern "C" fn temen_set_worker_wall_clock(enabled: i32) {
    WORKER_WALL_CLOCK.store(enabled != 0, std::sync::atomic::Ordering::Relaxed);
}

/// Enable or disable the opt-in runtime domain-tree observer (`RunConfig::observe_domains`, `#3407`).
///
/// Off by default so hot-path benchmarks pay zero observer overhead. When enabled, subsequent runs
/// stash their canonical `version: 1` `DomainTreeReport` JSON readable via
/// [`temen_run_report_ptr`] / [`temen_run_report_len`].
#[no_mangle]
pub extern "C" fn temen_set_observe_domains(enabled: i32) {
    OBSERVE_DOMAINS.store(enabled != 0, std::sync::atomic::Ordering::Relaxed);
}

/// Pointer to the UTF-8 JSON bytes of the most recent observed run's `DomainTreeReport` (`#3407`),
/// or null when empty / observation was disabled.
#[no_mangle]
pub extern "C" fn temen_run_report_ptr() -> *const u8 {
    let g = LAST_RUN_REPORT.lock().unwrap_or_else(|e| e.into_inner());
    if g.is_empty() {
        std::ptr::null()
    } else {
        g.as_ptr()
    }
}

/// Byte length of the UTF-8 JSON buffer returned by [`temen_run_report_ptr`].
#[no_mangle]
pub extern "C" fn temen_run_report_len() -> usize {
    LAST_RUN_REPORT
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .len()
}

/// Stash (or clear) the last run's serialized `DomainTreeReport` JSON (`#3407`).
pub(crate) fn stash_run_report(report: Option<&temen_runtime::DomainTreeReport>) {
    let mut g = LAST_RUN_REPORT.lock().unwrap_or_else(|e| e.into_inner());
    match report {
        Some(r) => *g = r.to_json_string().into_bytes(),
        None => g.clear(),
    }
}

/// Whether `temen_set_observe_domains(1)` is currently enabled.
pub(crate) fn observe_domains_enabled() -> bool {
    OBSERVE_DOMAINS.load(std::sync::atomic::Ordering::Relaxed)
}

/// The `mem` grant of a run opened now ([`temen_set_mem_grant`]).
pub(crate) fn mem_grant() -> u64 {
    MEM_GRANT.load(std::sync::atomic::Ordering::Relaxed)
}

#[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
fn worker_wall_clock() -> Option<fn() -> u64> {
    WORKER_WALL_CLOCK
        .load(std::sync::atomic::Ordering::Relaxed)
        .then_some(|| (unsafe { x2_now_ms() } * 1e6) as u64)
}

/// A browser run's base [`temen_runtime::RunConfig`]: cooperative mode, the embedder's `mem` grant
/// ([`temen_set_mem_grant`]), and on the threads build each detached child's window in a
/// `WebAssembly.Memory` of its own ([`child_window`], `#1414 5d`). Every browser run starts from
/// one, so none can leave its children's windows in the engine's memory, or run past its grant, by
/// omission.
pub(crate) fn run_config(fuel: u64) -> temen_runtime::RunConfig {
    temen_runtime::RunConfig {
        limits: temen_kernel::Limits {
            fuel,
            mem: mem_grant(),
            ..temen_kernel::Limits::default()
        },
        mode: temen_runtime::RunMode::Cooperative,
        #[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
        child_window: Some(std::sync::Arc::new(child_window)),
        #[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
        child_window_contexts: DETACHED_CONTEXTS,
        #[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
        wall_clock: worker_wall_clock(),
        observe_domains: observe_domains_enabled(),
        ..temen_runtime::RunConfig::default()
    }
}

/// A detached child's window in a browser, on either executor (#1414 B6-3c, 5d, #2443): a
/// `WebAssembly.Memory` of its own ([`WindowHeader`] with [`DETACHED_CONTEXTS`] contexts so a
/// child's spawned threads can run emitted alongside its root, then the window, growable to the
/// run's grant), minted in the spawner's agent. On the parallel driver it is handed to each Worker
/// that runs one of the child's threads ([`x2_spawn`]'s `mem`). `None` when the agent cannot make
/// one: a page holds so many memories, and an agent that adopted no engine instance makes none.
#[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
fn child_window(size_log2: u8) -> Option<std::sync::Arc<temen_mem::Region>> {
    let size = 1u64 << size_log2;
    let maximum = mem_grant().max(size);
    let header = WindowHeader::with_contexts(maximum, DETACHED_CONTEXTS, false);
    foreign_mem::mint(&header, size, maximum).map(std::sync::Arc::new)
}

/// A pump root's window (`#1414 5d`, `#3446`, `#3509`, `#1752`), `initial` bytes to start with: on
/// `wasm32` (both plain and threads builds) backed by a domain-local `FramePool`
/// (`Region::sparse_paged`) inside the engine's linear memory (`SharedArrayBuffer` on the threads
/// build), so roots get sparse lazy physical frames, O(1) frame recycling on `vm_unmap`, fallible
/// `-ENOMEM` on host OOM, and full SoftMMU `SharedRegion` aliasing without minting a separate
/// `WebAssembly.Memory`. Rejects declared windows `>= 4 GiB` (`WASM32_MAX`) cleanly.
pub(crate) fn root_window(initial: u64) -> Option<std::sync::Arc<temen_mem::Region>> {
    let reserved = (1u64 << temen_ir::DEFAULT_RESERVED_LOG2).max(initial);
    #[cfg(target_arch = "wasm32")]
    {
        if initial >= temen_mem::wasm_foreign::WASM32_MAX {
            return None;
        }
        temen_mem::Region::sparse_paged(reserved, temen_mem::host_page_size())
            .map(std::sync::Arc::new)
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        Some(std::sync::Arc::new(temen_mem::Region::new(
            reserved,
            temen_mem::host_page_size(),
        )))
    }
}

/// Run the parallel-driver thread the page started this Worker for: `start` is what `x2_spawn`
/// passed it. The Worker is the thread's alone, and closes once the thread returns.
#[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
#[no_mangle]
pub extern "C" fn temen_x2_thread(start: *mut temen_runtime::ThreadStart) {
    // I22: a panic on this thread names its FILE:LINE.
    par_install_panic_capture();
    // SAFETY: `start` came from `X2_PLATFORM.spawn`, and the page handed it to this Worker alone.
    let f = unsafe { Box::from_raw(start) };
    f()
}

/// Open the guest at `[guest_ptr, guest_len)` on the parallel driver from this Worker, for it to pump
/// ([`temen_x2_run`]), each of the run's threads on a Worker of its own. It runs under the published
/// recipe's powerbox: the shared I/O or on-ramp host ([`temen_par_powerbox_io`],
/// [`temen_par_powerbox_onramp`]), the §14 root's ([`temen_par_powerbox_inst`]), the §22 host with
/// its compiled unit ([`temen_par_powerbox`], [`temen_par_powerbox_jit_codegen`]) or the one that
/// compiles the guest's own units ([`temen_par_powerbox_jit_runtime`]), or none
/// ([`temen_par_powerbox_none`]). `[seed_ptr, seed_len)` is written into the window from offset 0
/// (skipping the null guard) before execution: the unit blobs a runtime-compile guest reads.
///
/// With `tierup` set, a module-0 task's calls to the functions the coop driver's region emit takes
/// ([`coop_emit_for`], when [`temen_coop_set_hotness`] says) run on it, each on its thread's
/// Worker, and the run is of the module that emit outlined. A root the leaf emitter takes
/// ([`leaf_emitter`]) runs whole from its entry instead, as the pump's root leaf does (#1414 5c).
/// With §22 codegen on ([`temen_par_jit_set_codegen`]), a guest's `Jit.invoke` of a unit with
/// emitted wasm runs it there too, its `call.dyn`s reaching the run's dispatch table through each
/// Worker's mirror of it. The emitted code addresses the root's window as one span, so then the
/// window is a flat one of the declared size or `win_size`, whichever is larger, rounded up to a
/// power of two, and it cannot grow past that; otherwise it is the driver's own, which grows on
/// demand.
///
/// Returns `0` once the run is open. Otherwise the run's report is published, as at a run's end
/// ([`temen_x2_run`]), and the status returned.
#[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
#[no_mangle]
pub extern "C" fn temen_x2_open(
    guest_ptr: *const u8,
    guest_len: usize,
    win_size: usize,
    tierup: i32,
    seed_ptr: *const u8,
    seed_len: usize,
) -> i32 {
    use std::sync::atomic::Ordering;
    par_install_panic_capture();
    // SAFETY: only this Worker reaches the run, and the run before it is over.
    unsafe { *core::ptr::addr_of_mut!(X2_RUN) = None };
    set_last_notes(Vec::new());
    let recipe = take_or_clone_par_recipe();
    let is_posix = matches!(
        recipe.as_deref().map(|r| &r.kind),
        Some(ParRecipeKind::Posix(_))
    );
    let (prog_opt, entry_fn, warm_min_log2, nim_driver, linked_opt) =
        match recipe.as_deref().map(|r| &r.kind) {
            Some(ParRecipeKind::Io(io_cfg)) if io_cfg.linked.is_some() => {
                (None, 0, 0, None, io_cfg.linked.clone())
            }
            Some(ParRecipeKind::Warm(w)) => {
                let declared = w.prog.module.memory.map_or(0, |mc| 1u64 << mc.size_log2);
                let mapped = w
                    .warm_prots
                    .iter()
                    .filter(|&&(_, kind)| kind == 0 || kind == 1)
                    .map(|&(off, _)| off.saturating_add(temen_mem::host_page_size()))
                    .max()
                    .unwrap_or(0);
                let min_bytes = (w.warm_bytes.len() as u64).max(mapped).max(declared);
                let min_log2 = min_bytes.max(1).next_power_of_two().trailing_zeros() as u8;
                (
                    Some(std::sync::Arc::clone(&w.prog)),
                    w.eval_fn,
                    min_log2,
                    None,
                    None,
                )
            }
            Some(ParRecipeKind::Posix(p)) if p.nim.is_some() => {
                let (driver, _) = p.nim.as_ref().unwrap();
                (None, 0, 0, Some(driver.clone()), None)
            }
            _ => {
                // SAFETY: the host guarantees `[guest_ptr, guest_len)` is a live allocation it just filled.
                let bytes = unsafe { host_slice(guest_ptr, guest_len) };
                if temen_encode::is_object_wire(bytes) {
                    let linked = match select_and_link_pic(bytes, &[], true) {
                        Ok(l) => std::sync::Arc::new(l),
                        Err(status) => return PbOutcome::refused(status).report(),
                    };
                    (None, 0, 0, None, Some(linked))
                } else {
                    let prog = match cached_program(bytes) {
                        Ok(p) => p,
                        Err(status) => return PbOutcome::refused(status).report(),
                    };
                    (Some(prog), 0, 0, None, None)
                }
            }
        };
    let declared_log2 = linked_opt
        .as_ref()
        .and_then(|l| l.memory_size_log2())
        .or_else(|| {
            nim_driver
                .as_ref()
                .and_then(|d| d.module().memory)
                .or_else(|| prog_opt.as_ref().and_then(|p| p.module.memory))
                .map(|mc| mc.size_log2)
        })
        .unwrap_or(0);
    // Emitted code addresses the window as one flat span masked to `1 << win_log2`, so a run with an
    // emitted tier gets a flat window of at least that size: the declared size, warm snapshot extent,
    // or `win_size`, whichever is largest, rounded up to a power of two.
    let win_log2 = declared_log2
        .max(warm_min_log2)
        .max(win_size.next_power_of_two().trailing_zeros() as u8);
    let staged_mem_log2 = match recipe.as_deref().map(|r| &r.kind) {
        Some(ParRecipeKind::Io(io_cfg)) => io_cfg
            .cfg
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .and_then(|c| c.memory_size_log2),
        Some(ParRecipeKind::Warm(w)) => {
            w.io.cfg
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .as_ref()
                .and_then(|c| c.memory_size_log2)
        }
        _ => None,
    };
    // When `memory_size_log2` widens the root window beyond its declared memory (e.g. a sparse
    // high-address supervisor root that maps `SharedRegion`s far above its declared heap), keep
    // the root on the interpreter over lazy `Region::Sparse` instead of emitting it into a
    // SoftMMU `live_pagestate()` table that would eagerly back every RW page in `0..1<<win_log2`
    // (matching `temen_coop_open`'s `COOP_NO_REGIONS` zero-eager-allocation guarantee). Child vats
    // (`module >= 1`) and Stage 4 PIC libraries still tier up to emitted wasm normally.
    let root_sparse_widened = staged_mem_log2.is_some_and(|l| l > declared_log2);
    // #2589: With `tierup`, outline cap calls once (`prog.outlined()`) so leaf and region tiers
    // share the same function numbering, but defer region wasm emission to `TierUpConfig::root_fallback`
    // so a root accepted as a whole leaf never pays for a region emit it will not use.
    // POSIX roots (nimony, bash, shell) skip `root_fallback` (matching `nim_open`): leaf-eligible
    // roots like nimony run whole as a leaf, while non-leaf roots interpret and tier up their children.
    let can_emit_root = !is_posix
        && !root_sparse_widened
        && tierup != 0
        && prog_opt
            .as_ref()
            .is_some_and(|p| p.module.memory.is_some() && onramp_check(&p.module).is_ok());
    enum X2Root {
        Engine {
            m: std::sync::Arc<temen_ir::Module>,
            eng: temen_runtime::Engine,
            digest: [u8; 32],
        },
        Linked(std::sync::Arc<temen_runtime::LinkedProgram>),
    }
    let root = if let Some(linked) = linked_opt {
        X2Root::Linked(linked)
    } else if let Some(ref driver) = nim_driver {
        let Some(eng) = driver.engine() else {
            return PbOutcome::refused(STATUS_UNSUPPORTED).report();
        };
        X2Root::Engine {
            m: std::sync::Arc::clone(driver.module()),
            eng,
            digest: driver.digest(),
        }
    } else {
        let prog = prog_opt.as_ref().expect("non-nim recipe has CachedProgram");
        let outline_for_tierup =
            can_emit_root || (is_posix && tierup != 0 && prog.module.memory.is_some());
        if outline_for_tierup {
            let m = prog.outlined();
            let Some(eng) = prog.outlined_engine() else {
                return PbOutcome::refused(STATUS_UNSUPPORTED).report();
            };
            X2Root::Engine {
                m,
                eng,
                digest: prog.outlined_digest(),
            }
        } else {
            let Some(eng) = prog.engine() else {
                return PbOutcome::refused(STATUS_UNSUPPORTED).report();
            };
            X2Root::Engine {
                m: std::sync::Arc::clone(&prog.module),
                eng,
                digest: prog.digest,
            }
        }
    };
    let digest = match &root {
        X2Root::Engine { digest, .. } => *digest,
        X2Root::Linked(l) => l.digest(),
    };
    let entry_nparams = match &root {
        X2Root::Engine { m, .. } => m.funcs.first().map_or(0, |f| f.params.len()),
        X2Root::Linked(l) => l.entry_arity().map_or(0, |(n, _)| n),
    };
    // A §22 recipe whose units run on emitted wasm: codegen asked for, and a unit to run.
    let mut codegen = false;
    let mut io: Option<std::sync::Arc<ParIoCfg>> = None;
    let mut nim_done: Option<(temen_posix::Posix, u32)> = None;
    let (mut cfg, args) = match recipe.as_deref().map(|r| &r.kind) {
        Some(ParRecipeKind::Io(io_cfg)) => {
            io = Some(std::sync::Arc::clone(io_cfg));
            let cfg = io_cfg
                .cfg
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .take()
                .unwrap_or_else(|| run_config(DEFAULT_FUEL));
            let args = match io_cfg.out {
                Some(out) => vec![i64::from(out)],
                // An import-free on-ramp module (e.g. `gradient`) may take a data-stack param;
                // zero-seed missing entry params per `onramp_check` (matches `onramp_run`).
                None => vec![0i64; entry_nparams],
            };
            (cfg, args)
        }
        Some(ParRecipeKind::Warm(warm_cfg)) => {
            io = Some(std::sync::Arc::clone(&warm_cfg.io));
            let mut cfg = warm_cfg
                .io
                .cfg
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .take()
                .unwrap_or_else(|| run_config(DEFAULT_FUEL));
            // #2317: Fresh-per-Run isolation on Executor 2 — restore the warm snapshot bytes and
            // page-state map into a dedicated flat window for this Run (never mutating WARM_SESSION).
            let page = temen_mem::host_page_size();
            let Some(flat) = temen_mem::Region::owned_zeroed(1u64 << win_log2, page) else {
                return PbOutcome::refused(STATUS_UNSUPPORTED).report();
            };
            flat.write_from(0, &warm_cfg.warm_bytes);
            warm_restore_run_config(
                &mut cfg,
                std::sync::Arc::new(flat),
                warm_cfg.warm_prots.clone(),
            );
            (cfg, vec![warm_cfg.entry_sp as i64])
        }
        Some(ParRecipeKind::Posix(posix_cfg)) => {
            if let Some((_, token)) = posix_cfg.nim {
                nim_done = Some((posix_cfg.posix.clone(), token));
            }
            let cfg = posix_cfg
                .cfg
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .take()
                .unwrap_or_else(|| run_config(DEFAULT_FUEL));
            (cfg, Vec::new())
        }
        Some(ParRecipeKind::Inst(inst_cfg)) => match &root {
            X2Root::Engine { m, .. } => par_inst_powerbox(inst_cfg, m, tierup != 0),
            X2Root::Linked(_) => (run_config(DEFAULT_FUEL), Vec::new()),
        },
        Some(ParRecipeKind::JitRt { codegen: cg }) => {
            codegen = cg.load(Ordering::Acquire);
            let mut cfg = run_config(DEFAULT_FUEL);
            cfg.initial_grants = vec![temen_runtime::InitialGrant {
                name: "jit".to_string(),
                kind: temen_runtime::GrantKind::Jit(temen_runtime::JitGrantConfig::new(
                    PAR_JIT_TABLE_LOG2,
                )),
            }];
            if seed_len > 0 {
                // SAFETY: the host guarantees `[seed_ptr, seed_len)` is a live allocation it just filled.
                cfg.init_mem = Some(unsafe { host_slice(seed_ptr, seed_len) }.to_vec());
            }
            let jit = temen_ir::handles::pack(0, 1);
            (cfg, vec![i64::from(jit)])
        }
        Some(ParRecipeKind::Pb(pb)) => {
            codegen = pb.codegen.load(Ordering::Acquire);
            let mut cfg = run_config(DEFAULT_FUEL);
            cfg.initial_grants = vec![
                temen_runtime::InitialGrant {
                    name: "jit".to_string(),
                    kind: temen_runtime::GrantKind::Jit(temen_runtime::JitGrantConfig::new(
                        PAR_JIT_TABLE_LOG2,
                    )),
                },
                temen_runtime::InitialGrant {
                    name: "code".to_string(),
                    kind: temen_runtime::GrantKind::JitCode {
                        jit_name: "jit".to_string(),
                        blob: pb.service.clone(),
                        symtab: None,
                    },
                },
            ];
            let jit = temen_ir::handles::pack(0, 1);
            let code = temen_ir::handles::pack(1, 1);
            (cfg, vec![i64::from(jit), i64::from(code)])
        }
        None => {
            let mut cfg = run_config(DEFAULT_FUEL);
            if matches!(root, X2Root::Linked(_)) {
                cfg.child_window = Some(std::sync::Arc::new(|sz| root_window(1u64 << sz)));
            }
            (cfg, vec![0i64; entry_nparams])
        }
    };
    let win_log2 = win_log2.max(cfg.memory_size_log2.unwrap_or(0));
    let root_sparse_widened =
        root_sparse_widened || cfg.memory_size_log2.is_some_and(|l| l > declared_log2);
    let emit_root = can_emit_root && !root_sparse_widened;
    cfg.module_digest = Some(digest);
    if cfg.reserved_size_log2.is_none() {
        cfg.reserved_size_log2 = Some(temen_ir::default_reserved_log2().max(win_log2));
    }
    // Whatever the recipe, the page can stop the run or wake the Worker that pumps it
    // ([`temen_x2_stop`], [`temen_x2_wake`]).
    cfg.run_door = Some(std::sync::Arc::clone(x2_door()));
    cfg.parallel_platform = Some(X2_PLATFORM);
    // #2251: a guest's `self.parallelism` answers the page's core count: each of the run's threads
    // gets a Worker of its own.
    if let n @ 1.. = PAR_WORKERS.load(Ordering::Acquire) {
        cfg.workers = Some(n);
    }
    // §22 units run emitted when codegen asks and the run's table can fill every slot their
    // `call.dyn`s may reach, as on the coop driver.
    let shimmable = match &root {
        X2Root::Engine { m, .. } => all_shimmable(m),
        X2Root::Linked(_) => false,
    };
    let codegen = codegen && shimmable;
    // With `tierup`, a detached child tiers up through its granted module's emit, over its own
    // memory, whether or not the run's own program has regions (#1414 ED-2).
    if tierup != 0 || codegen {
        if cfg.external_region.is_none() && !root_sparse_widened {
            let page = temen_mem::host_page_size();
            let reserved = (1u64
                << cfg
                    .reserved_size_log2
                    .unwrap_or(temen_ir::default_reserved_log2()))
            .max(1u64 << win_log2);
            let Some(pool) = temen_mem::Region::sparse_paged(reserved, page) else {
                if let Some((posix, token)) = nim_done.take() {
                    let _ = nimony::finish(nimony::NimSession::new(posix, token));
                }
                return PbOutcome::refused(STATUS_UNSUPPORTED).report();
            };
            cfg.external_region = Some(std::sync::Arc::new(pool));
        }
        let table_log2 = match &root {
            X2Root::Engine { m, .. } if emit_root && shimmable => {
                let t = tierup_table_log2(m.funcs.len());
                if t <= temen_ir::MAX_TABLE_LOG2 {
                    t
                } else {
                    0
                }
            }
            _ => 0,
        };
        let grant_table_log2 = cfg
            .initial_grants
            .iter()
            .filter_map(|g| match &g.kind {
                temen_runtime::GrantKind::Jit(jc) => Some(jc.table_log2),
                _ => None,
            })
            .max()
            .unwrap_or(0);
        // A B2 emit masks `call.dyn` by its table's size, so the run's dispatch table is that size.
        let effective_table_log2 = table_log2.max(grant_table_log2).max(cfg.jit_table_log2);
        cfg.jit_table_log2 = effective_table_log2;
        // The units emit as the coop driver's do, over this run's window and table, or none does
        // and every invoke interprets.
        if codegen {
            cfg.jit_wasm_emitter = Some(runtime_unit_emitter(true, win_log2, effective_table_log2));
        } else {
            cfg.jit_wasm_emitter = None;
        }
        *X2_WASM.lock().unwrap_or_else(|e| e.into_inner()) = Some(std::sync::Arc::from([]));
        *X2_SIGS.lock().unwrap_or_else(|e| e.into_inner()) = match &root {
            X2Root::Engine { m, .. } => m
                .funcs
                .iter()
                .map(|f| (f.params.clone(), f.results.clone()))
                .collect(),
            X2Root::Linked(_) => Vec::new(),
        };
        X2_TABLE_LOG2.store(effective_table_log2, Ordering::Relaxed);
        let programs = (tierup != 0).then(Programs::default);
        let leaves = (tierup != 0).then(Programs::default);
        let linked_programs = (tierup != 0).then(LinkedPrograms::default);
        *X2_PROGRAMS.lock().unwrap_or_else(|e| e.into_inner()) = programs.clone();
        *X2_LEAVES.lock().unwrap_or_else(|e| e.into_inner()) = leaves.clone();
        *X2_LINKED.lock().unwrap_or_else(|e| e.into_inner()) = linked_programs.clone();
        // #2589: Emit root regions lazily only if the leaf emitter declines the root.
        let root_fallback: Option<temen_runtime::ModuleEmitter> =
            if let (true, Some(prog)) = (emit_root, prog_opt.as_ref()) {
                let prog = std::sync::Arc::clone(prog);
                Some(
                    std::sync::Arc::new(move |_: &temen_runtime::ModuleOffer<'_>| {
                        let e = coop_emit_for_cached(&prog, true, win_log2, true, false).ok()?;
                        *X2_WASM.lock().unwrap_or_else(|e| e.into_inner()) =
                            Some(std::sync::Arc::clone(&e.wasm));
                        Some(e.program_emit())
                    }) as temen_runtime::ModuleEmitter,
                )
            } else {
                None
            };
        let leaf = leaves.map(|p| {
            let inner = leaf_emitter(p, true, true);
            if root_sparse_widened {
                std::sync::Arc::new(move |o: &temen_runtime::LeafOffer| {
                    if o.module == 0 {
                        return false;
                    }
                    inner(o)
                }) as temen_runtime::LeafEmitter
            } else {
                inner
            }
        });
        let linked = linked_programs.map(|p| {
            let inner = linked_emitter(p, true, true);
            if root_sparse_widened {
                std::sync::Arc::new(move |o: &temen_runtime::LinkedOffer<'_>| {
                    if o.module == 0 {
                        return None;
                    }
                    inner(o)
                }) as temen_runtime::LinkedEmitter
            } else {
                inner
            }
        });
        cfg.parallel_tier = Some(temen_runtime::ParallelTier {
            config: temen_runtime::TierUpConfig {
                root: temen_runtime::ProgramEmit::default(),
                root_fallback,
                // A leaf's thread holds its emitted frames while a call in them waits, so it may
                // take one that parks (#1414 5c).
                leaf,
                modules: programs.map(|p| module_emitter(p, ModuleEmitPolicy::parallel())),
                // `#3557` / `#3558`: Stage 4 PIC libraries emit with `parks = true` on Executor 2
                // since each Worker thread blocks synchronously inside `run_parallel_bounce` and
                // preserves `parked_serves` / `serve_wait_deadline` / `handoff_wait`.
                linked,
            },
            // Region emits currently keep `spill = false`; reserve 0 spill words.
            spill_words: 0,
            run: std::sync::Arc::new(x2_run),
        });
    } else {
        *X2_PROGRAMS.lock().unwrap_or_else(|e| e.into_inner()) = None;
        *X2_LEAVES.lock().unwrap_or_else(|e| e.into_inner()) = None;
        *X2_LINKED.lock().unwrap_or_else(|e| e.into_inner()) = None;
    }
    let ret_ty = match &root {
        X2Root::Engine { m, .. } => m
            .funcs
            .get(entry_fn as usize)
            .and_then(|f| f.results.first().copied()),
        X2Root::Linked(l) => l.entry_arity().and_then(|(_, r)| r),
    };
    // The page hears of the run's events only when it has a part in it: answering a declared
    // host-answered call, or feeding stdin later. Otherwise the root runs on this Worker to the end:
    // another Worker would cost the run about 11 ms.
    let pump = io
        .as_deref()
        .is_some_and(|io| io.fed_later || !io.caps.is_empty());
    let opened = match root {
        X2Root::Engine { eng, .. } => {
            temen_runtime::ParallelRun::new(eng, entry_fn, &args, cfg, pump)
        }
        X2Root::Linked(linked) => temen_runtime::ParallelRun::new_linked(&linked, &args, cfg, pump),
    };
    match opened {
        Ok(run) => {
            // SAFETY: only this Worker reaches the run.
            unsafe {
                *core::ptr::addr_of_mut!(X2_RUN) = Some(X2Run {
                    run,
                    io,
                    nim_done,
                    ret_ty,
                })
            };
            0
        }
        Err(t) => {
            if let Some((posix, token)) = nim_done.take() {
                let _ = nimony::finish(nimony::NimSession::new(posix, token));
            }
            PbOutcome {
                trap: Some(t),
                ..PbOutcome::refused(STATUS_TRAP)
            }
            .report()
        }
    }
}

/// #1414 5b-2: the run on executor 2 its Worker pumps, from [`temen_x2_open`] to its end in
/// [`temen_x2_run`]: one at a time, reached only from the Worker that opened it.
#[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
struct X2Run {
    run: temen_runtime::ParallelRun,
    /// The I/O powerbox recipe (when this run is an I/O or on-ramp run).
    io: Option<std::sync::Arc<ParIoCfg>>,
    /// When this run is a nimony build (`temen_par_powerbox_nim`), its `Posix` + toolchain token
    /// saved back into `TOOLCHAIN.dir` when the run ends (`#2099`, `#2376`).
    nim_done: Option<(temen_posix::Posix, u32)>,
    /// Expected entry function return type (for `PbOutcome` conversion).
    ret_ty: Option<temen_ir::ValType>,
}

#[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
impl Drop for X2Run {
    fn drop(&mut self) {
        if let Some((posix, token)) = self.nim_done.take() {
            let _ = nimony::finish(nimony::NimSession::new(posix, token));
        }
    }
}

#[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
static mut X2_RUN: Option<X2Run> = None;

#[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
impl X2Run {
    /// Take what the page left since the last pump, in the order it left it: answers to the calls
    /// it was told of, each through its `DeclaredCapHub`, and input for the run's stdin.
    fn take_inbox(&mut self) {
        let words = X2_INBOX.take();
        let mut words = words.into_iter();
        while let Some(tag) = words.next() {
            match tag {
                X2_ANSWER => {
                    let (Some(id), Some(value)) = (words.next(), words.next()) else {
                        return;
                    };
                    if let Some(ref io) = self.io {
                        if let Some(ref hub) = io.hub {
                            hub.provide_cap(id, value as i64, Some(self.run.waits()));
                        }
                    }
                }
                X2_INPUT => {
                    let Some(len) = words.next() else { return };
                    let bytes: Vec<u8> = words
                        .by_ref()
                        .take((len as usize).div_ceil(8))
                        .flat_map(u64::to_le_bytes)
                        .take(len as usize)
                        .collect();
                    if let Some(ref io) = self.io {
                        io.pb.provide_stdin(&bytes, Some(self.run.waits()));
                    }
                }
                X2_INPUT_END => {
                    if let Some(ref io) = self.io {
                        io.pb.end_stdin(Some(self.run.waits()));
                    }
                }
                // Only this crate's exports put words here.
                _ => return,
            }
        }
    }
}

/// #1414 5b-2: pump the run [`temen_x2_open`] opened, on its Worker, to its next event. What the page
/// left for the run is taken first ([`temen_x2_answer`], [`temen_x2_feed`]), and again each time the
/// page wakes the Worker for more ([`temen_x2_wake`]). Returns one of the pump's event codes:
/// - [`COOP_RUN_CAP_PARK`]: a task called a declared host-answered cap. Read the request
///   ([`temen_coop_cap_len`]/[`temen_coop_cap_ptr`]): the page answers it ([`temen_x2_answer`])
///   while the Worker pumps on.
/// - [`COOP_RUN_IDLE`]: no task can run until the page acts, by answering or feeding. Wait for it
///   ([`temen_x2_wait`]), then pump again.
/// - [`COOP_RUN_DONE`] or [`COOP_RUN_TRAP`]: the run is over. Its report is published as every
///   browser run's is (#1414 S4-1): [`temen_status`], [`temen_run_value`], [`temen_exit_code`],
///   [`temen_trap_ptr`], and a memory fault's address (#2275), which the driver records from the
///   first fault of any of the run's threads, interpreted or emitted. Its output stays in the
///   powerbox for [`temen_par_stdout_len`] to read.
#[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
#[no_mangle]
pub extern "C" fn temen_x2_run() -> i32 {
    // SAFETY: only the Worker that opened the run reaches it.
    let Some(s) = (unsafe { (*core::ptr::addr_of_mut!(X2_RUN)).as_mut() }) else {
        PbOutcome::refused(STATUS_UNSUPPORTED).publish();
        return COOP_RUN_TRAP;
    };
    let ev = loop {
        s.take_inbox();
        match s.run.step() {
            // The page woke the Worker to take what it left.
            temen_runtime::ParallelStep::Paused => {}
            ev => break ev,
        }
    };
    let mut ran = match ev {
        temen_runtime::ParallelStep::CapPark { id } => {
            let words =
                s.io.as_deref()
                    .and_then(|io| {
                        io.hub
                            .as_ref()
                            .and_then(|hub| cap_park_words_runtime(&io.caps, hub, id))
                    })
                    .unwrap_or_default();
            // SAFETY: the read-back slot is this Worker's while it pumps the run.
            unsafe { *core::ptr::addr_of_mut!(CAP_REQUEST) = words };
            return COOP_RUN_CAP_PARK;
        }
        temen_runtime::ParallelStep::Idle => return COOP_RUN_IDLE,
        temen_runtime::ParallelStep::Done(out) => *out,
        temen_runtime::ParallelStep::Paused => unreachable!("handled in loop above"),
    };
    // SAFETY: as above; the run is over, so it goes (Drop saves `nim_done` back into `TOOLCHAIN`).
    let Some(mut x2) = (unsafe { (*core::ptr::addr_of_mut!(X2_RUN)).take() }) else {
        unreachable!("the run pumped above")
    };
    let io = x2.io.take();
    let ret_ty = x2.ret_ty;
    drop(x2);
    // #2527: publish the run's notes into the process-wide browser slot so the page reads them via
    // `temen_notes_len`/`temen_notes_ptr` after the run's end message, as it does for pump runs.
    set_last_notes(std::mem::take(&mut ran.notes));
    // The files the run ended with, read as the pump's are ([`temen_coop_fs_image`]).
    let fs = io
        .as_deref()
        .and_then(|io| io.fs.as_ref().map(|h| h.image()))
        .unwrap_or_default();
    let framebuffer = io
        .as_deref()
        .and_then(|io| io.frame.lock().unwrap_or_else(|e| e.into_inner()).take());
    let exit_code = io.as_deref().and_then(|io| io.pb.exit_code());
    // SAFETY: the page reads the image back only after the run's end message, as it does the
    // report's slots.
    unsafe { stash(&mut *core::ptr::addr_of_mut!(FS_IMAGE), fs) };
    let mut out = PbOutcome::from_runtime_ret(ret_ty, ran, Vec::new(), Vec::new(), exit_code);
    out.framebuffer = framebuffer;
    match out.report() {
        STATUS_OK | STATUS_EXIT => COOP_RUN_DONE,
        _ => COOP_RUN_TRAP,
    }
}

/// #1414 5b-2: wait, on the run's Worker, for the run to change after [`COOP_RUN_IDLE`]: an answer
/// or input its page left and woke it for ([`temen_x2_wake`]), a call a task files, a stop, or its
/// end. Then pump again ([`temen_x2_run`]).
#[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
#[no_mangle]
pub extern "C" fn temen_x2_wait() {
    // SAFETY: only the Worker that opened the run reaches it.
    if let Some(s) = unsafe { (*core::ptr::addr_of!(X2_RUN)).as_ref() } {
        s.run.wait();
    }
}

/// #2765 — monotonic atomic word bumped whenever the Worker drains `X2_INBOX` or releases the
/// `x2_door` / `PumpSignal` lock, so the main thread waits with `Atomics.waitAsync` instead of
/// 1 ms `setTimeout` polling.
#[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
static X2_SIGNAL: std::sync::atomic::AtomicI32 = std::sync::atomic::AtomicI32::new(0);

#[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
fn x2_signal_bump() {
    X2_SIGNAL.fetch_add(1, std::sync::atomic::Ordering::Release);
    // SAFETY: `X2_SIGNAL` is a valid aligned `i32` in shared wasm linear memory.
    unsafe {
        let _ = core::arch::wasm32::memory_atomic_notify(X2_SIGNAL.as_ptr(), u32::MAX);
    }
}

/// Address of the shared `i32` word bumped whenever `X2_INBOX` drains or `x2_door` releases a
/// lock (`#2765`). The page passes this to `Atomics.waitAsync` to retry without busy polling.
#[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
#[no_mangle]
pub extern "C" fn temen_x2_signal_ptr() -> *const i32 {
    X2_SIGNAL.as_ptr()
}

/// The door every run on executor 2 takes ([`temen_x2_stop`], [`temen_x2_wake`]): one at a time
/// runs, so one serves.
#[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
fn x2_door() -> &'static std::sync::Arc<temen_runtime::RunDoor> {
    static DOOR: std::sync::OnceLock<std::sync::Arc<temen_runtime::RunDoor>> =
        std::sync::OnceLock::new();
    DOOR.get_or_init(|| {
        std::sync::Arc::new(temen_runtime::RunDoor::with_progress_hook(
            std::sync::Arc::new(x2_signal_bump),
        ))
    })
}

/// #1414 S5a: stop the run on executor 2 (`ask` nonzero), or set up for the next run (`ask` zero:
/// the page calls it as it sets one up, while none is live). Setting up withdraws a stop and a wake,
/// and drops what the page left for an earlier run ([`temen_x2_answer`], [`temen_x2_feed`]), so the
/// page may feed the next run before its Worker opens it. Asking never blocks, so the page calls it
/// on its main thread: `1` once the run has been told, or holds none; `0` when its lock was busy, and
/// the page asks again. A stopped run ends as one whose fuel ran out, its threads leaving at their
/// next look, and its Workers close as after any run, so the engine stays usable.
#[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
#[no_mangle]
pub extern "C" fn temen_x2_stop(ask: i32) -> i32 {
    let door = x2_door();
    if ask == 0 {
        door.reset();
        X2_INBOX.clear();
        return 1;
    }
    i32::from(door.stop())
}

/// #1414 5b-2: wake the Worker that pumps the run on executor 2, to take what the page left for it
/// ([`temen_x2_answer`], [`temen_x2_feed`]). It never blocks, so the page calls it on its main
/// thread: `1` once the Worker has been rung, or no run is live; `0` when a lock was busy, and the
/// page asks again.
#[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
#[no_mangle]
pub extern "C" fn temen_x2_wake() -> i32 {
    i32::from(x2_door().wake())
}

/// What the page leaves for the run its Worker pumps (#1414 5b-2), in the order it left it: answers
/// to the host-answered calls it was told of, input for the run's stdin, and that input's end. The
/// page's main thread cannot wait on a lock, so it writes here with atomics alone, and the Worker
/// takes what it finds before each pump ([`temen_x2_run`]): a ring of words with one writer, the
/// page, and one reader, the Worker. A message is a tag and its words: [`X2_ANSWER`], the call's
/// id and its answer; [`X2_INPUT`], the byte count and the bytes, eight to a word; [`X2_INPUT_END`].
#[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
struct X2Inbox {
    words: [std::sync::atomic::AtomicU64; X2_INBOX_WORDS],
    /// How many words the page has put, and how many the Worker has taken, each counted on from
    /// the last. Only the page moves `put`, and only the Worker `took`, but for the page's
    /// [`clear`](Self::clear) while no run is live.
    put: std::sync::atomic::AtomicU32,
    took: std::sync::atomic::AtomicU32,
}

#[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
const X2_INBOX_WORDS: usize = 8192;
#[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
const X2_ANSWER: u64 = 1;
#[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
const X2_INPUT: u64 = 2;
#[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
const X2_INPUT_END: u64 = 3;

#[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
static X2_INBOX: X2Inbox = X2Inbox {
    words: [const { std::sync::atomic::AtomicU64::new(0) }; X2_INBOX_WORDS],
    put: std::sync::atomic::AtomicU32::new(0),
    took: std::sync::atomic::AtomicU32::new(0),
};

#[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
impl X2Inbox {
    /// The page's side: put a message of `len` words, word `i` being `word(i)`, if it fits whole.
    /// Whether it did. It takes no lock and allocates nothing: the page's main thread calls it.
    fn put(&self, len: usize, word: impl Fn(usize) -> u64) -> bool {
        use std::sync::atomic::Ordering;
        let put = self.put.load(Ordering::Relaxed);
        let free = X2_INBOX_WORDS - put.wrapping_sub(self.took.load(Ordering::Acquire)) as usize;
        if len > free {
            return false;
        }
        for i in 0..len {
            self.words[put.wrapping_add(i as u32) as usize % X2_INBOX_WORDS]
                .store(word(i), Ordering::Relaxed);
        }
        self.put
            .store(put.wrapping_add(len as u32), Ordering::Release);
        true
    }

    /// The Worker's side: take every word the page has put since the last take.
    fn take(&self) -> Vec<u64> {
        use std::sync::atomic::Ordering;
        let took = self.took.load(Ordering::Relaxed);
        let put = self.put.load(Ordering::Acquire);
        let words: Vec<u64> = (0..put.wrapping_sub(took))
            .map(|i| {
                self.words[took.wrapping_add(i) as usize % X2_INBOX_WORDS].load(Ordering::Relaxed)
            })
            .collect();
        self.took.store(put, Ordering::Release);
        if !words.is_empty() {
            x2_signal_bump();
        }
        words
    }

    /// Drop what the page left for an earlier run: the page's side, as it sets up the next run and
    /// none takes words.
    fn clear(&self) {
        use std::sync::atomic::Ordering;
        self.took
            .store(self.put.load(Ordering::Relaxed), Ordering::Release);
    }
}

/// #1414 5b-2: leave `value` as the answer to host-answered call `id` (a [`COOP_RUN_CAP_PARK`] the
/// page was told of), for the run's Worker to take once the page wakes it ([`temen_x2_wake`]). It
/// never blocks, so the page calls it on its main thread: `1` once left; `0` while what the page left
/// before fills the inbox, and the page wakes the Worker and asks again.
#[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
#[no_mangle]
pub extern "C" fn temen_x2_answer(id: u64, value: i64) -> i32 {
    let msg = [X2_ANSWER, id, value as u64];
    i32::from(X2_INBOX.put(msg.len(), |i| msg[i]))
}

/// The page's own bytes for input it feeds ([`temen_x2_feed`]): only its main thread writes them.
#[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
static mut X2_FEED: [u8; X2_FEED_BYTES] = [0; X2_FEED_BYTES];
#[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
const X2_FEED_BYTES: usize = 4096;

/// #1414 5b-2: where the page writes up to [`temen_x2_feed_cap`] bytes of input before it feeds them
/// ([`temen_x2_feed`]).
#[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
#[no_mangle]
pub extern "C" fn temen_x2_feed_ptr() -> *mut u8 {
    core::ptr::addr_of_mut!(X2_FEED).cast()
}

/// #1414 5b-2: how many bytes [`temen_x2_feed_ptr`] holds.
#[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
#[no_mangle]
pub extern "C" fn temen_x2_feed_cap() -> usize {
    X2_FEED_BYTES
}

/// #1414 5b-2: leave the first `len` bytes at [`temen_x2_feed_ptr`] as input to the run's stdin,
/// for its Worker to take once the page wakes it ([`temen_x2_wake`]). A read the input arrives for
/// goes on. It never blocks, so the page calls it on its main thread: `1` once left; `0` while what
/// the page left before fills the inbox, and the page wakes the Worker and asks again, or for a `len`
/// past [`temen_x2_feed_cap`].
#[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
#[no_mangle]
pub extern "C" fn temen_x2_feed(len: usize) -> i32 {
    // SAFETY: only the page's main thread reaches these bytes.
    let Some(bytes) = (unsafe { (*core::ptr::addr_of!(X2_FEED)).get(..len) }) else {
        return 0;
    };
    let word = |i: usize| match i {
        0 => X2_INPUT,
        1 => len as u64,
        _ => {
            let mut w = [0u8; 8];
            let c = &bytes[(i - 2) * 8..bytes.len().min((i - 1) * 8)];
            w[..c.len()].copy_from_slice(c);
            u64::from_le_bytes(w)
        }
    };
    i32::from(X2_INBOX.put(2 + len.div_ceil(8), word))
}

/// #1414 5b-2: end the run's stdin, after any input left before, for its Worker to take once the
/// page wakes it ([`temen_x2_wake`]): a read of empty stdin then sees its end. It never blocks: `1`
/// once left; `0` while what the page left before fills the inbox, and the page wakes the Worker and
/// asks again.
#[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
#[no_mangle]
pub extern "C" fn temen_x2_feed_end() -> i32 {
    i32::from(X2_INBOX.put(1, |_| X2_INPUT_END))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// #2912: republishing executor-2 recipes in a loop is strictly one-hot and drops superseded
    /// recipes (zero leaks), while an active run holding a cloned `Arc` keeps its recipe alive
    /// until the run finishes.
    #[test]
    fn par_recipe_republish_is_one_hot_and_drops_old_recipes() {
        set_par_recipe(None);
        assert_eq!(
            PAR_RECIPE_LIVE.load(std::sync::atomic::Ordering::Relaxed),
            0
        );
        for i in 0..100u64 {
            set_par_recipe(Some(ParRecipeKind::Inst(Box::new(ParInstCfg {
                module: None,
                minter_quota: i,
            }))));
            assert_eq!(
                PAR_RECIPE_LIVE.load(std::sync::atomic::Ordering::Relaxed),
                1
            );
            assert!(par_recipe_io().is_none(), "Inst replaces any Io recipe");

            let pb = temen_runtime::StdPowerbox::new(Vec::new());
            set_par_recipe(Some(ParRecipeKind::Io(std::sync::Arc::new(ParIoCfg {
                cfg: std::sync::Mutex::new(None),
                pb,
                hub: None,
                fs: None,
                out: Some(1),
                frame: Default::default(),
                caps: Vec::new(),
                fed_later: false,
                linked: None,
            }))));
            assert_eq!(
                PAR_RECIPE_LIVE.load(std::sync::atomic::Ordering::Relaxed),
                1
            );
            let held = par_recipe_io().expect("Io recipe is active");

            set_par_recipe(Some(ParRecipeKind::Pb(ParPowerbox {
                service: vec![1, 2, 3],
                codegen: std::sync::atomic::AtomicBool::new(true),
            })));
            assert_eq!(
                PAR_RECIPE_LIVE.load(std::sync::atomic::Ordering::Relaxed),
                1
            );
            assert!(par_recipe_io().is_none(), "Pb clears Io");
            assert_eq!(held.out, Some(1), "held Io Arc survives republish");
            drop(held);

            set_par_recipe(Some(ParRecipeKind::JitRt {
                codegen: std::sync::atomic::AtomicBool::new(true),
            }));
            assert_eq!(
                PAR_RECIPE_LIVE.load(std::sync::atomic::Ordering::Relaxed),
                1
            );

            set_par_recipe(None);
            assert_eq!(
                PAR_RECIPE_LIVE.load(std::sync::atomic::Ordering::Relaxed),
                0
            );
        }
        // An in-flight run holding an Arc<ParRecipe> keeps it alive across a republish, then drops.
        set_par_recipe(Some(ParRecipeKind::JitRt {
            codegen: std::sync::atomic::AtomicBool::new(false),
        }));
        let active = PAR_RECIPE
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
            .expect("active");
        set_par_recipe(Some(ParRecipeKind::Inst(Box::new(ParInstCfg {
            module: None,
            minter_quota: 0,
        }))));
        assert_eq!(
            PAR_RECIPE_LIVE.load(std::sync::atomic::Ordering::Relaxed),
            2
        );
        drop(active);
        assert_eq!(
            PAR_RECIPE_LIVE.load(std::sync::atomic::Ordering::Relaxed),
            1
        );
        set_par_recipe(None);
        assert_eq!(
            PAR_RECIPE_LIVE.load(std::sync::atomic::Ordering::Relaxed),
            0
        );
    }
}
