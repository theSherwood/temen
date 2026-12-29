//! # Unified runtime compatibility matrix (`COMPATIBILITY.md`, `#3356`, `INVARIANTS.md` #14 & #15)
//!
//! Replaces the overlapping `FRONTIER.md` (`#1413`) and `RUN_MODES.md` (`#2545`) matrices with
//! **one** post-consolidation compatibility model over the single `temen-runtime` kernel:
//!
//! 1. **Capabilities** ([`Capability`] × [`Axis`]) — compile-time exhaustive over
//!    `temen_ir::cap_id` (`0..=12`) plus non-builtin powerbox kinds (`PipeEnd`, `WebGPU`,
//!    `HostIface`, `Offer`, `LiveImpl`).
//! 2. **Runtime Mechanics** ([`Mechanic`] × [`ExecAxis`]) — derived mechanically by folding
//!    [`mechanic_exception`] across the [`Runner`]s implementing each execution axis.
//! 3. **Mode Compositions** ([`Composition`]) — explicit orthogonal combinations (replacing the
//!    noisy 7×7 triangle and unexecuted `config_exception` prose), showing exact `N/M` pass counts
//!    derived from the same [`mechanic_exception`] table.
//!
//! Every `NotYet` cell cites an open GitHub issue (`every_known_gap_names_its_issue`), and
//! `tests/compat_conformance.rs` (native, Linux/macOS/Windows) + `browser/` (`#3357`, Node/Chromium)
//! enforce every audited cell bidirectionally: unexpected failures break CI, and passing runs with
//! a stale `NotYet` exception break CI until the gap is deleted and its issue closed.

use crate::probes::Mechanic;
use crate::{Cell, Status};

const fn cell(status: Status, note: &'static str) -> Cell {
    Cell { status, note }
}

const F: Cell = cell(Status::Full, "");

const fn declines(note: &'static str) -> Cell {
    cell(Status::Declines, note)
}

const fn conditional(note: &'static str) -> Cell {
    cell(Status::Conditional, note)
}

// ---- Axes (INVARIANTS.md #14) --------------------------------------------------------------------

/// The 12 compatibility columns — matching `INVARIANTS.md` #14's axes directly on the
/// post-consolidation runtime.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Hash)]
pub enum Axis {
    /// `Engine::Bytecode` with `RunMode::Cooperative` — the canonical reference executor.
    Coop,
    /// `Engine::Bytecode` with `RunMode::Parallel` (OS threads natively, Web Workers in browser).
    Parallel,
    /// `Engine::Cranelift` with `RunMode::Parallel`.
    Cranelift,
    /// `wasm32` browser build (`CoopPump` + Worker `Parallel`). Audited in `#3357`.
    Browser,
    /// Browser + `temen-wasm-jit` emitted tier (leaf accelerator). Audited in `#3357`.
    WasmJit,
    /// Embedder-driven stepping (`CoopPump` / `ParallelRun`).
    Held,
    /// Canonical `v61` `FrameSnap` freeze + same- and cross-engine thaw.
    FreezeThaw,
    /// `RuntimeDebugSession` (forward + reverse stepping + live-attach).
    Debugger,
    /// `DomainSession` persistent multi-call re-entry.
    Session,
    /// Re-granted into and executed inside a `§14` child domain.
    Nesting,
    /// Executed from a `§22` guest-JIT unit (installed & invoked) or Stage 4 PIC library.
    CodeOrigin,
    /// Multi-target parity (`Linux x86-64` · `macOS aarch64` · `Windows x86-64` · `wasm32`).
    Targets,
}

impl Axis {
    pub const ALL: [Axis; 12] = [
        Axis::Coop,
        Axis::Parallel,
        Axis::Cranelift,
        Axis::Browser,
        Axis::WasmJit,
        Axis::Held,
        Axis::FreezeThaw,
        Axis::Debugger,
        Axis::Session,
        Axis::Nesting,
        Axis::CodeOrigin,
        Axis::Targets,
    ];

    /// The 10 execution axes shown for Runtime Mechanics (`Nesting` and `CodeOrigin` are
    /// capability-level axes).
    pub const EXEC: [Axis; 10] = [
        Axis::Coop,
        Axis::Parallel,
        Axis::Cranelift,
        Axis::Browser,
        Axis::WasmJit,
        Axis::Held,
        Axis::FreezeThaw,
        Axis::Debugger,
        Axis::Session,
        Axis::Targets,
    ];

    pub fn id(self) -> &'static str {
        match self {
            Axis::Coop => "coop",
            Axis::Parallel => "parallel",
            Axis::Cranelift => "cranelift",
            Axis::Browser => "browser",
            Axis::WasmJit => "wasm_jit",
            Axis::Held => "held",
            Axis::FreezeThaw => "freeze_thaw",
            Axis::Debugger => "debugger",
            Axis::Session => "session",
            Axis::Nesting => "nesting",
            Axis::CodeOrigin => "code_origin",
            Axis::Targets => "targets",
        }
    }

    pub fn short(self) -> &'static str {
        match self {
            Axis::Coop => "Coop",
            Axis::Parallel => "Parallel",
            Axis::Cranelift => "Cranelift",
            Axis::Browser => "Browser",
            Axis::WasmJit => "wasm-JIT",
            Axis::Held => "Held",
            Axis::FreezeThaw => "Freeze/Thaw",
            Axis::Debugger => "Debugger",
            Axis::Session => "Session",
            Axis::Nesting => "Nesting",
            Axis::CodeOrigin => "Code Origin",
            Axis::Targets => "Targets",
        }
    }

    pub fn question(self) -> &'static str {
        match self {
            Axis::Coop => {
                "Engine::Bytecode on RunMode::Cooperative — the canonical reference executor"
            }
            Axis::Parallel => {
                "Engine::Bytecode on RunMode::Parallel (OS threads natively, Web Workers in browser)"
            }
            Axis::Cranelift => "Engine::Cranelift native JIT on RunMode::Parallel",
            Axis::Browser => "wasm32 browser build (CoopPump + DomainSession in Node & Chromium)",
            Axis::WasmJit => {
                "temen-wasm-jit emitted leaf tier (compute/mem/SIMD emitted; cap/concurrency ops fold to Bytecode)"
            }
            Axis::Held => "embedder-held stepping via CoopPump (Cooperative and Parallel)",
            Axis::FreezeThaw => {
                "canonical FrameSnap freeze + thaw across Coop, Parallel, Cranelift, cross-engine Bytecode↔Cranelift, Held, Debugger, DomainSession, and Browser"
            }
            Axis::Debugger => {
                "RuntimeDebugSession forward + reverse stepping and live-attach from frozen artifacts"
            }
            Axis::Session => "DomainSession persistent multi-call re-entry (one-shot call_func and held begin_pump)",
            Axis::Nesting => "re-grantable into a §14 child domain via Instantiator op 0",
            Axis::CodeOrigin => "identical answers from a §22 guest-JIT unit (install + invoke) and base module",
            Axis::Targets => "CI parity across Linux x86-64, macOS aarch64, Windows x86-64, and wasm32 (Node + Chromium)",
        }
    }

    /// True when conformance tests actively enforce this column today.
    pub fn conformed(self) -> bool {
        true
    }
}

/// Concrete browser/wasm32 conformance runners executed in `browser/src/compat_runner.rs`
/// (driven in `wasm32 differential (Node)`, `real-browser (Chromium)`, and `browser host guests`).
#[derive(Clone, Copy, PartialEq, Eq, Debug, Hash)]
pub enum BrowserRunner {
    /// `CoopPump` compiled to `wasm32-unknown-unknown` (no OS thread pool).
    BrowserCoop,
    /// `CoopPump` with `TierUpConfig` (`temen-wasm-jit`) armed in `wasm32` / `wasmi`.
    BrowserWasmJit,
    /// `CoopPump::freeze_now()` + `thaw_with_args()` with `TierUpConfig` armed (`#3343`) in `wasm32`.
    BrowserFreezeWasmJit,
    /// Warm snapshot (`DomainSession` frame 0 → `freeze_idle()` → `DomainSession::from_artifact()` → frame 1) in `wasm32`.
    BrowserWarm,
}

impl BrowserRunner {
    pub const ALL: [BrowserRunner; 4] = [
        BrowserRunner::BrowserCoop,
        BrowserRunner::BrowserWasmJit,
        BrowserRunner::BrowserFreezeWasmJit,
        BrowserRunner::BrowserWarm,
    ];

    pub fn label(self) -> &'static str {
        match self {
            BrowserRunner::BrowserCoop => "Browser (wasm32 CoopPump)",
            BrowserRunner::BrowserWasmJit => "Browser + wasm-JIT (TierUpConfig)",
            BrowserRunner::BrowserFreezeWasmJit => "Freeze/Thaw (Browser + wasm-JIT)",
            BrowserRunner::BrowserWarm => "Warm Snapshot (Browser DomainSession)",
        }
    }
}

// ---- Concrete Runners (the single source of truth for Mechanics & Compositions) ------------------

/// Every concrete execution runner driven by conformance tests.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Hash)]
pub enum Runner {
    /// `temen_runtime::run` on `Engine::Bytecode` (`RunMode::Cooperative`).
    Coop,
    /// `temen_runtime::run` on `Engine::Bytecode` (`RunMode::Parallel`).
    Parallel,
    /// `temen_runtime::run` on `Engine::Cranelift` (`RunMode::Parallel`).
    Cranelift,
    /// `CoopPump` on `Engine::Bytecode` (`RunMode::Cooperative`).
    HeldCoop,
    /// `CoopPump` on `Engine::Bytecode` (`RunMode::Parallel`).
    HeldParallel,
    /// `CoopPump` (backed by `ParallelRun`) on `Engine::Cranelift` (`#2561`).
    HeldCranelift,
    /// Freeze + thaw (`v61` `FrameSnap`) on `Engine::Bytecode` (`RunMode::Cooperative`).
    FreezeCoop,
    /// Freeze + thaw (`v61` `FrameSnap`) on `Engine::Bytecode` (`RunMode::Parallel`).
    FreezeParallel,
    /// Freeze + thaw (`v61` `FrameSnap`) on `Engine::Cranelift` (`RunMode::Parallel`).
    FreezeCranelift,
    /// Cross-engine freeze + thaw: freeze `Bytecode` → thaw `Cranelift`, and freeze `Cranelift` → thaw `Bytecode`.
    FreezeCrossEngine,
    /// Freeze + thaw from a held `CoopPump` (`trigger_freeze` / `freeze_now` → `thaw_with_args`).
    FreezeHeld,
    /// Freeze + live-attach debug (`RuntimeDebugSession::from_artifact_bytes` → step/continue + `freeze()` → thaw).
    FreezeDebugger,
    /// Freeze between/during `DomainSession` calls + thaw.
    FreezeSession,
    /// `RuntimeDebugSession` forward execution (plus reverse step smoke).
    Debugger,
    /// `DomainSession::call_func` on `Engine::Bytecode` (`RunMode::Cooperative`).
    SessionOneShot,
    /// `DomainSession::begin_pump` on `Engine::Bytecode` (`RunMode::Cooperative`).
    SessionHeld,
    /// `DomainSession::call_func` on `Engine::Bytecode` (`RunMode::Parallel`, `#2662`).
    SessionParallelOneShot,
    /// `DomainSession::begin_pump` on `Engine::Bytecode` (`RunMode::Parallel`, `#2662`).
    SessionParallelHeld,
    /// `DomainSession::call_func` on `Engine::Cranelift` (`#2662`).
    SessionCraneliftOneShot,
    /// `DomainSession::begin_pump` on `Engine::Cranelift` (`#2561`, `#2662`).
    SessionCraneliftHeld,
}

impl Runner {
    pub const NATIVE_ALL: [Runner; 20] = [
        Runner::Coop,
        Runner::Parallel,
        Runner::Cranelift,
        Runner::HeldCoop,
        Runner::HeldParallel,
        Runner::HeldCranelift,
        Runner::FreezeCoop,
        Runner::FreezeParallel,
        Runner::FreezeCranelift,
        Runner::FreezeCrossEngine,
        Runner::FreezeHeld,
        Runner::FreezeDebugger,
        Runner::FreezeSession,
        Runner::Debugger,
        Runner::SessionOneShot,
        Runner::SessionHeld,
        Runner::SessionParallelOneShot,
        Runner::SessionParallelHeld,
        Runner::SessionCraneliftOneShot,
        Runner::SessionCraneliftHeld,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Runner::Coop => "Coop (Bytecode)",
            Runner::Parallel => "Parallel (Bytecode)",
            Runner::Cranelift => "Cranelift JIT",
            Runner::HeldCoop => "Held (CoopPump · Coop)",
            Runner::HeldParallel => "Held (CoopPump · Parallel)",
            Runner::HeldCranelift => "Held (CoopPump · Cranelift)",
            Runner::FreezeCoop => "Freeze/Thaw (Bytecode Coop)",
            Runner::FreezeParallel => "Freeze/Thaw (Bytecode Parallel)",
            Runner::FreezeCranelift => "Freeze/Thaw (Cranelift)",
            Runner::FreezeCrossEngine => "Freeze/Thaw (Cross-Engine Bytecode↔Cranelift)",
            Runner::FreezeHeld => "Freeze/Thaw (Held CoopPump)",
            Runner::FreezeDebugger => "Freeze/Thaw (Debugger Live-Attach)",
            Runner::FreezeSession => "Freeze/Thaw (DomainSession)",
            Runner::Debugger => "Debugger (RuntimeDebugSession)",
            Runner::SessionOneShot => "DomainSession (call_func · Coop)",
            Runner::SessionHeld => "DomainSession (begin_pump · Coop)",
            Runner::SessionParallelOneShot => "DomainSession (call_func · Parallel)",
            Runner::SessionParallelHeld => "DomainSession (begin_pump · Parallel)",
            Runner::SessionCraneliftOneShot => "DomainSession (call_func · Cranelift)",
            Runner::SessionCraneliftHeld => "DomainSession (begin_pump · Cranelift)",
        }
    }

    pub fn uses_cranelift(self) -> bool {
        matches!(
            self,
            Runner::Cranelift
                | Runner::HeldCranelift
                | Runner::FreezeCranelift
                | Runner::FreezeCrossEngine
                | Runner::SessionCraneliftOneShot
                | Runner::SessionCraneliftHeld
        )
    }

    pub fn is_unheld(self) -> bool {
        matches!(
            self,
            Runner::Coop
                | Runner::Parallel
                | Runner::Cranelift
                | Runner::FreezeCoop
                | Runner::FreezeParallel
                | Runner::FreezeCranelift
                | Runner::FreezeCrossEngine
                | Runner::FreezeSession
                | Runner::SessionOneShot
                | Runner::SessionParallelOneShot
                | Runner::SessionCraneliftOneShot
        )
    }
}

/// Which native runners feed each [`Axis`] for the Runtime Mechanics table.
pub fn runners_for_axis(axis: Axis) -> &'static [Runner] {
    match axis {
        Axis::Coop => &[Runner::Coop],
        Axis::Parallel => &[Runner::Parallel],
        Axis::Cranelift => &[Runner::Cranelift],
        Axis::Held => &[
            Runner::HeldCoop,
            Runner::HeldParallel,
            Runner::HeldCranelift,
        ],
        Axis::FreezeThaw => &[
            Runner::FreezeCoop,
            Runner::FreezeParallel,
            Runner::FreezeCranelift,
            Runner::FreezeCrossEngine,
            Runner::FreezeHeld,
            Runner::FreezeDebugger,
            Runner::FreezeSession,
        ],
        Axis::Debugger => &[Runner::Debugger],
        Axis::Session => &[
            Runner::SessionOneShot,
            Runner::SessionHeld,
            Runner::SessionParallelOneShot,
            Runner::SessionParallelHeld,
            Runner::SessionCraneliftOneShot,
            Runner::SessionCraneliftHeld,
        ],
        Axis::Targets => &[Runner::Coop, Runner::Parallel, Runner::Cranelift],
        Axis::Browser | Axis::WasmJit | Axis::Nesting | Axis::CodeOrigin => &[],
    }
}

// ---- Shared notes --------------------------------------------------------------------------------

const FIBER_RT: &str =
    "Full on unix x86-64 / unix aarch64 / Windows x86-64 (fiber_rt); Declines elsewhere";
const OS_SHMEM_JIT: &str = "Full for OS shared-memory objects (new_runtime_shared_region); software-only regions answer -EINVAL on Cranelift";
const LEAF_DECLINE: &str =
    "leaf accelerator: cap/concurrency ops fold to Engine::Bytecode (DESIGN §3)";
const WASMJIT_LEAF_FOLD: &str = "runs identically with wasm-JIT armed; non-leaf cap/concurrency ops fold to Engine::Bytecode (DESIGN §3)";
const WASMJIT_SOFTMMU_MEM: &str = "memory/data plane runs natively emitted through SoftMMU PTEs (#3446); only AddressSpace/SharedRegion cap syscalls outline-bounce to Engine::Bytecode";
const BROWSER_NO_OS_POOL: &str = "single-threaded wasm32 has no OS thread pool; browser async host work uses HostAnswered (DeclaredCapHub) or Web Workers";
const EXEC_SESSION: &str = "exec_module replaces the session image during frame 0 so frame 1 cannot re-enter the pre-exec entry signature";

// ---- Mechanic × Runner Exception Tables (THE single source of truth) -----------------------------

/// What native `runner` does with `mechanic` when it is not plain `Status::Full` (`None`).
pub fn mechanic_exception(m: Mechanic, r: Runner) -> Option<Cell> {
    use Mechanic::*;
    use Runner::*;
    Some(match (m, r) {
        // Cranelift fiber/thread/child targets.
        (Threads | Fibers | Children | Fork, r) if r.uses_cranelift() => conditional(FIBER_RT),

        // SharedRegion on Cranelift needs an OS shmem backing (probe supplies one on native).
        (SharedRegion, r) if r.uses_cranelift() => conditional(OS_SHMEM_JIT),

        // Exec inside a multi-call DomainSession replaces the image on call 0 so call 1 cannot
        // re-enter call 0's signature with the original arguments.
        (
            Exec,
            SessionOneShot
            | SessionHeld
            | SessionParallelOneShot
            | SessionParallelHeld
            | SessionCraneliftOneShot
            | SessionCraneliftHeld
            | FreezeSession,
        ) => declines(EXEC_SESSION),

        _ => return None,
    })
}

/// What browser/wasm32 `runner` does with `mechanic` when it is not plain `Status::Full` (`None`).
/// Enforced bidirectionally by `browser/src/compat_runner.rs` (Node `wasm32`, Chromium, `wasmi`).
pub fn browser_mechanic_exception(m: Mechanic, r: BrowserRunner) -> Option<Cell> {
    use BrowserRunner::*;
    use Mechanic::*;
    Some(match (m, r) {
        // wasm32 has no OS thread pool inside the wasm instance; browser async host work rides
        // `HostAnswered` (`DeclaredCapHub`) or JS Workers.
        (Offloaded, _) => declines(BROWSER_NO_OS_POOL),

        // Exec inside a warm DomainSession replaces the image during frame 0 so frame 1 cannot
        // re-enter frame 0's signature.
        (Exec, BrowserWarm) => declines(EXEC_SESSION),

        // Under SoftMMU (#3446), grown pages and in-process SharedRegion aliases translate
        // natively inside emitted wasm PTE lookups; only the cap syscall itself bounces.
        (GrowingWindow | SharedRegion, BrowserWasmJit) => conditional(WASMJIT_SOFTMMU_MEM),

        // Under wasm-JIT (`BrowserWasmJit`), every mechanic probe uses cap/concurrency/dynamic-code
        // ops which cleanly leaf-fold to `Engine::Bytecode` while compute leaves execute emitted.
        (_, BrowserWasmJit) => conditional(WASMJIT_LEAF_FOLD),

        _ => return None,
    })
}

/// Fold a slice of per-runner [`Status`] values into a single cell status.
pub fn fold_status(statuses: &[Status]) -> Option<Status> {
    if statuses.is_empty() {
        return None;
    }
    if statuses.contains(&Status::NotYet) {
        return Some(Status::NotYet);
    }
    if statuses.iter().all(|s| *s == Status::Full) {
        return Some(Status::Full);
    }
    if statuses.iter().all(|s| *s == Status::Declines) {
        return Some(Status::Declines);
    }
    if statuses.iter().all(|s| *s == Status::Unaudited) {
        return Some(Status::Unaudited);
    }
    Some(Status::Conditional)
}

/// Fold [`mechanic_exception`] / [`browser_mechanic_exception`] over the runners feeding `axis`.
pub fn mechanic_axis_cell(m: Mechanic, axis: Axis) -> (Status, String) {
    match axis {
        Axis::Browser => {
            return match browser_mechanic_exception(m, BrowserRunner::BrowserCoop) {
                None => (Status::Full, String::new()),
                Some(c) => (
                    c.status,
                    format!("{}: {}", BrowserRunner::BrowserCoop.label(), c.note),
                ),
            };
        }
        Axis::WasmJit => {
            return match browser_mechanic_exception(m, BrowserRunner::BrowserWasmJit) {
                None => (Status::Full, String::new()),
                Some(c) => (
                    c.status,
                    format!("{}: {}", BrowserRunner::BrowserWasmJit.label(), c.note),
                ),
            };
        }
        Axis::Targets => {
            let mut statuses = Vec::new();
            let mut notes = Vec::new();
            for &r in &[Runner::Coop, Runner::Parallel, Runner::Cranelift] {
                match mechanic_exception(m, r) {
                    None => statuses.push(Status::Full),
                    Some(c) => {
                        statuses.push(c.status);
                        if !c.note.is_empty() {
                            let e = format!("{}: {}", r.label(), c.note);
                            if !notes.contains(&e) {
                                notes.push(e);
                            }
                        }
                    }
                }
            }
            match browser_mechanic_exception(m, BrowserRunner::BrowserCoop) {
                None => statuses.push(Status::Full),
                Some(c) => {
                    statuses.push(c.status);
                    if !c.note.is_empty() {
                        notes.push(format!(
                            "{}: {}",
                            BrowserRunner::BrowserCoop.label(),
                            c.note
                        ));
                    }
                }
            }
            return (
                fold_status(&statuses).unwrap_or(Status::Full),
                notes.join("; "),
            );
        }
        Axis::Nesting | Axis::CodeOrigin => {
            return (Status::Unaudited, String::new());
        }
        _ => {}
    }

    let runners = runners_for_axis(axis);
    let mut statuses = Vec::with_capacity(runners.len() + 1);
    let mut notes: Vec<String> = Vec::new();
    for &r in runners {
        match mechanic_exception(m, r) {
            None => statuses.push(Status::Full),
            Some(c) => {
                statuses.push(c.status);
                if !c.note.is_empty() {
                    let entry = format!("{}: {}", r.label(), c.note);
                    if !notes.contains(&entry) {
                        notes.push(entry);
                    }
                }
            }
        }
    }
    if axis == Axis::FreezeThaw {
        match browser_mechanic_exception(m, BrowserRunner::BrowserFreezeWasmJit) {
            None => statuses.push(Status::Full),
            Some(c) => {
                statuses.push(c.status);
                if !c.note.is_empty() {
                    notes.push(format!(
                        "{}: {}",
                        BrowserRunner::BrowserFreezeWasmJit.label(),
                        c.note
                    ));
                }
            }
        }
    }
    (
        fold_status(&statuses).unwrap_or(Status::Unaudited),
        notes.join("; "),
    )
}

// ---- Section 1: Capabilities (compile-time exhaustive over temen_ir::cap_id) ---------------------

/// Every powerbox capability kind (`temen_ir::cap_id` `0..=12` plus non-builtin powerbox shapes).
#[derive(Clone, Copy, PartialEq, Eq, Debug, Hash)]
pub enum Capability {
    Stream,
    PipeEnd,
    Exit,
    Clock,
    AddressSpace,
    SharedRegion,
    Post,
    Instantiator,
    Budget,
    Code,
    ModuleLoader,
    Jit,
    FreezeAuthority,
    Attester,
    WebGpu,
    HostIface,
    Offer,
    LiveImpl,
}

impl Capability {
    pub const ALL: [Capability; 18] = [
        Capability::Stream,
        Capability::PipeEnd,
        Capability::Exit,
        Capability::Clock,
        Capability::AddressSpace,
        Capability::SharedRegion,
        Capability::Post,
        Capability::Instantiator,
        Capability::Budget,
        Capability::Code,
        Capability::ModuleLoader,
        Capability::Jit,
        Capability::FreezeAuthority,
        Capability::Attester,
        Capability::WebGpu,
        Capability::HostIface,
        Capability::Offer,
        Capability::LiveImpl,
    ];

    pub fn name(self) -> &'static str {
        match self {
            Capability::Stream => "Stream",
            Capability::PipeEnd => "PipeEnd",
            Capability::Exit => "Exit",
            Capability::Clock => "Clock",
            Capability::AddressSpace => "AddressSpace",
            Capability::SharedRegion => "SharedRegion",
            Capability::Post => "Post",
            Capability::Instantiator => "Instantiator",
            Capability::Budget => "Budget",
            Capability::Code => "Code",
            Capability::ModuleLoader => "ModuleLoader",
            Capability::Jit => "Jit",
            Capability::FreezeAuthority => "FreezeAuthority",
            Capability::Attester => "Attester",
            Capability::WebGpu => "WebGPU",
            Capability::HostIface => "HostIface",
            Capability::Offer => "Offer",
            Capability::LiveImpl => "LiveImpl",
        }
    }

    pub fn id(self) -> &'static str {
        match self {
            Capability::Stream => "stream",
            Capability::PipeEnd => "pipe_end",
            Capability::Exit => "exit",
            Capability::Clock => "clock",
            Capability::AddressSpace => "address_space",
            Capability::SharedRegion => "shared_region",
            Capability::Post => "post",
            Capability::Instantiator => "instantiator",
            Capability::Budget => "budget",
            Capability::Code => "code",
            Capability::ModuleLoader => "module_loader",
            Capability::Jit => "jit",
            Capability::FreezeAuthority => "freeze_authority",
            Capability::Attester => "attester",
            Capability::WebGpu => "webgpu",
            Capability::HostIface => "host_iface",
            Capability::Offer => "offer",
            Capability::LiveImpl => "live_impl",
        }
    }

    /// Builtin `temen_ir::cap_id` constant for this capability, if it has one.
    pub fn cap_id(self) -> Option<u32> {
        use temen_ir::cap_id as c;
        Some(match self {
            Capability::Stream | Capability::PipeEnd => c::STREAM,
            Capability::Exit => c::EXIT,
            Capability::Clock => c::CLOCK,
            Capability::AddressSpace => c::ADDRESS_SPACE,
            Capability::SharedRegion => c::SHARED_REGION,
            Capability::Post => c::POST,
            Capability::Instantiator => c::INSTANTIATOR,
            Capability::Budget => c::BUDGET,
            Capability::Code => c::CODE,
            Capability::ModuleLoader => c::MODULE_LOADER,
            Capability::Jit => c::JIT,
            Capability::FreezeAuthority => c::FREEZE_AUTHORITY,
            Capability::Attester => c::ATTESTER,
            Capability::WebGpu
            | Capability::HostIface
            | Capability::Offer
            | Capability::LiveImpl => return None,
        })
    }
}

/// **Exhaustive capability manifest** across all 12 [`Axis`] columns.
///
/// Order matches [`Axis::ALL`]:
/// `[Coop, Parallel, Cranelift, Browser, WasmJit, Held, FreezeThaw, Debugger, Session, Nesting, CodeOrigin, Targets]`.
pub fn capability_axes(cap: Capability) -> [Cell; 12] {
    let leaf = declines(LEAF_DECLINE);
    let nat_targets = F;
    let browser_u = F;

    match cap {
        Capability::Stream => [
            F, F, F, browser_u, leaf, F, F, F, F, F, F, nat_targets,
        ],
        Capability::PipeEnd => [
            F,
            F,
            F,
            browser_u,
            leaf,
            F,
            conditional("cut-internal pipes ride the snapshot (#1680); external-endpoint pipes are the cut boundary"),
            F,
            F,
            F,
            F,
            nat_targets,
        ],
        Capability::Exit => [
            F, F, F, browser_u, leaf, F, F, F, F, F, F, nat_targets,
        ],
        Capability::Clock => [
            F, F, F, browser_u, leaf, F, F, F, F, F, F, nat_targets,
        ],
        Capability::AddressSpace => [
            F,
            F,
            F,
            browser_u,
            leaf,
            F,
            F,
            F,
            F,
            declines("each child gets its own AddressSpace over its own window"),
            F,
            nat_targets,
        ],
        Capability::SharedRegion => [
            F,
            F,
            F,
            browser_u,
            leaf,
            F,
            conditional("cut-local regions ride the snapshot with aliases; external/file-backed regions are the cut boundary"),
            F,
            F,
            F,
            F,
            nat_targets,
        ],
        Capability::Post => [
            F,
            F,
            F,
            browser_u,
            leaf,
            F,
            conditional("posts targeting a cut-local SharedRegion ride with it; external targets are the cut boundary"),
            F,
            F,
            F,
            F,
            nat_targets,
        ],
        Capability::Instantiator => [
            F,
            F,
            F,
            browser_u,
            leaf,
            F,
            F,
            F,
            F,
            declines("each child gets its own Instantiator over its own window"),
            F,
            nat_targets,
        ],
        Capability::Budget => [
            F,
            F,
            F,
            browser_u,
            leaf,
            F,
            F,
            F,
            F,
            declines("not re-grantable by name: a child receives its own sub-budget node (#1944)"),
            F,
            nat_targets,
        ],
        Capability::Code => [
            F,
            F,
            F,
            browser_u,
            leaf,
            F,
            conditional("durable for attested-freezable Modules, JitUnits (TAG_JIT), and Stage 4 PIC CompiledLibrary/LinkedProgram (#3345); un-attested guest Code refuses snapshot"),
            F,
            F,
            conditional("standalone Module/CompiledLibrary/LinkedProgram re-grants into children; domain-local JitUnit handles stay bound to their Jit table"),
            F,
            nat_targets,
        ],
        Capability::ModuleLoader => [
            F,
            F,
            F,
            browser_u,
            leaf,
            F,
            conditional("re-granted through restoring host initial_grants; loader-minted modules re-resolve by digest or re-verify under a thawed ModuleLoader (#1682)"),
            F,
            F,
            declines("not re-grantable into children: minting authority must be granted explicitly"),
            F,
            nat_targets,
        ],
        Capability::Jit => [
            F, F, F, browser_u, leaf, F, F, F, F, F, F, nat_targets,
        ],
        Capability::FreezeAuthority => [
            F, F, F, browser_u, leaf, F, F, F, F, F, F, nat_targets,
        ],
        Capability::Attester => [
            F,
            F,
            F,
            browser_u,
            leaf,
            F,
            declines("Attester authority is never serialized into untrusted snapshot bytes (#3263)"),
            F,
            F,
            F,
            F,
            nat_targets,
        ],
        Capability::WebGpu => [
            conditional("promoted behind temen-run's opt-in webgpu feature when a hardware or software (lavapipe) adapter is available (#2839, #2330)"),
            conditional("promoted behind temen-run's opt-in webgpu feature when an adapter is available (#2839, #2330)"),
            conditional("promoted behind temen-run's opt-in webgpu feature when an adapter is available (#2839, #2330)"),
            conditional("available in browser where navigator.gpu (or lavapipe in CI) provides an adapter"),
            leaf,
            conditional("CoopPump / ParallelRun over temen-run --features webgpu when an adapter is available (#2839)"),
            declines("live GPU device/buffer handles are external host state and non-durable"),
            conditional("RuntimeDebugSession over temen-run --features webgpu when an adapter is available (#2839)"),
            conditional("DomainSession persistent GPU objects over temen-run --features webgpu when an adapter is available (#2839)"),
            conditional("re-grantable into §14 children via Instantiator op 0 over temen-run --features webgpu (#2839)"),
            conditional("identical from §22 guest-JIT units over temen-run --features webgpu (#2839)"),
            conditional("native over wgpu (opt-in temen-run webgpu feature; tested on Linux lavapipe in CI) and browser over navigator.gpu"),
        ],
        Capability::HostIface => [
            F,
            F,
            F,
            browser_u,
            leaf,
            F,
            conditional("durable when the host re-supplies the matching named grant on thaw"),
            F,
            F,
            conditional("only a forkable HostIface (carrying a fork factory) crosses into a child"),
            F,
            nat_targets,
        ],
        Capability::Offer => [
            F,
            F,
            F,
            browser_u,
            leaf,
            F,
            conditional(
                "durable for cut-internal exclusive passive LiveOffer (including mid-call parked callees, #3374/#3375) and named cut-external PureOffer/passive LiveOffer re-supplied on thaw (#3373)",
            ),
            F,
            F,
            F,
            F,
            nat_targets,
        ],
        Capability::LiveImpl => [
            F,
            F,
            F,
            browser_u,
            leaf,
            F,
            conditional(
                "durable for cut-internal LiveOffer (including mid-call RPCs, FIFO ServeQueue requests, and cut-internal svc_notify, #3374) and named cut-external LiveOffer re-supplied on thaw (#3373)",
            ),
            F,
            F,
            F,
            F,
            nat_targets,
        ],
    }
}

/// Convenience lookup for one `(Capability, Axis)` cell.
pub fn capability_cell(cap: Capability, axis: Axis) -> Cell {
    capability_axes(cap)[axis as usize]
}

// ---- Section 3: Mode Compositions (explicit orthogonal rows with N/M pass counts) ----------------

/// One orthogonal mode × mode composition tracked directly in `COMPATIBILITY.md`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Composition {
    FreezeCoop,
    FreezeParallel,
    FreezeCranelift,
    FreezeCrossEngine,
    FreezeHeld,
    FreezeDebugger,
    FreezeSession,
    FreezeBrowserWasmJit,
    DebuggerForwardReverse,
    DebuggerLiveAttachCranelift,
    HeldNative,
    HeldCranelift,
    HeldBrowser,
    SessionNative,
    SessionParallelAndCranelift,
    WarmBrowser,
}

impl Composition {
    pub const ALL: [Composition; 16] = [
        Composition::FreezeCoop,
        Composition::FreezeParallel,
        Composition::FreezeCranelift,
        Composition::FreezeCrossEngine,
        Composition::FreezeHeld,
        Composition::FreezeDebugger,
        Composition::FreezeSession,
        Composition::FreezeBrowserWasmJit,
        Composition::DebuggerForwardReverse,
        Composition::DebuggerLiveAttachCranelift,
        Composition::HeldNative,
        Composition::HeldCranelift,
        Composition::HeldBrowser,
        Composition::SessionNative,
        Composition::SessionParallelAndCranelift,
        Composition::WarmBrowser,
    ];

    pub fn id(self) -> &'static str {
        match self {
            Composition::FreezeCoop => "freeze_coop",
            Composition::FreezeParallel => "freeze_parallel",
            Composition::FreezeCranelift => "freeze_cranelift",
            Composition::FreezeCrossEngine => "freeze_cross_engine",
            Composition::FreezeHeld => "freeze_held",
            Composition::FreezeDebugger => "freeze_debugger",
            Composition::FreezeSession => "freeze_session",
            Composition::FreezeBrowserWasmJit => "freeze_browser_wasm_jit",
            Composition::DebuggerForwardReverse => "debugger_forward_reverse",
            Composition::DebuggerLiveAttachCranelift => "debugger_live_attach_cranelift",
            Composition::HeldNative => "held_native",
            Composition::HeldCranelift => "held_cranelift",
            Composition::HeldBrowser => "held_browser",
            Composition::SessionNative => "session_native",
            Composition::SessionParallelAndCranelift => "session_parallel_cranelift",
            Composition::WarmBrowser => "warm_browser",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Composition::FreezeCoop => "Freeze → Thaw · Bytecode Coop",
            Composition::FreezeParallel => "Freeze → Thaw · Bytecode Parallel",
            Composition::FreezeCranelift => "Freeze → Thaw · Cranelift",
            Composition::FreezeCrossEngine => "Freeze → Thaw · Cross-Engine (Bytecode ↔ Cranelift)",
            Composition::FreezeHeld => "Freeze → Thaw · Held (CoopPump)",
            Composition::FreezeDebugger => "Freeze → Thaw · Debugger (RuntimeDebugSession)",
            Composition::FreezeSession => "Freeze → Thaw · DomainSession",
            Composition::FreezeBrowserWasmJit => "Freeze → Thaw · Browser + wasm-JIT",
            Composition::DebuggerForwardReverse => "Debugger (Forward + Reverse) · Bytecode Coop",
            Composition::DebuggerLiveAttachCranelift => {
                "Debugger (Live-Attach) · Frozen Cranelift → Bytecode"
            }
            Composition::HeldNative => "Held (CoopPump) · Bytecode Coop & Parallel",
            Composition::HeldCranelift => "Held · Cranelift",
            Composition::HeldBrowser => "Held (CoopPump) · Browser & wasm-JIT",
            Composition::SessionNative => "DomainSession · One-shot & Held",
            Composition::SessionParallelAndCranelift => {
                "DomainSession · Bytecode Parallel & Cranelift"
            }
            Composition::WarmBrowser => "Warm Snapshot · Browser & wasm-JIT",
        }
    }

    /// Backing native runners whose mechanic verdicts mechanically compute this row's `N/M` count
    /// and status. Empty for compositions that are browser-only (`#3357`) or open design gaps.
    pub fn runners(self) -> &'static [Runner] {
        match self {
            Composition::FreezeCoop => &[Runner::FreezeCoop],
            Composition::FreezeParallel => &[Runner::FreezeParallel],
            Composition::FreezeCranelift => &[Runner::FreezeCranelift],
            Composition::FreezeCrossEngine => &[Runner::FreezeCrossEngine],
            Composition::FreezeHeld => &[Runner::FreezeHeld],
            Composition::FreezeDebugger => &[Runner::FreezeDebugger],
            Composition::FreezeSession => &[Runner::FreezeSession],
            Composition::DebuggerForwardReverse => &[Runner::Debugger],
            Composition::HeldNative => &[Runner::HeldCoop, Runner::HeldParallel],
            Composition::HeldCranelift => &[Runner::HeldCranelift],
            Composition::SessionNative => &[Runner::SessionOneShot, Runner::SessionHeld],
            Composition::SessionParallelAndCranelift => &[
                Runner::SessionParallelOneShot,
                Runner::SessionParallelHeld,
                Runner::SessionCraneliftOneShot,
                Runner::SessionCraneliftHeld,
            ],
            // Dedicated scenario test (not all 14 mechanics): pinned directly in compat_conformance.
            Composition::DebuggerLiveAttachCranelift => &[],
            // Browser-only compositions (#3357).
            Composition::FreezeBrowserWasmJit
            | Composition::HeldBrowser
            | Composition::WarmBrowser => &[],
        }
    }
    /// Backing browser runners whose mechanic verdicts mechanically compute this row's `N/M`
    /// count and status (`browser/src/compat_runner.rs`, `#3357`).
    pub fn browser_runners(self) -> &'static [BrowserRunner] {
        match self {
            Composition::FreezeBrowserWasmJit => &[BrowserRunner::BrowserFreezeWasmJit],
            Composition::HeldBrowser => {
                &[BrowserRunner::BrowserCoop, BrowserRunner::BrowserWasmJit]
            }
            Composition::WarmBrowser => &[BrowserRunner::BrowserWarm],
            _ => &[],
        }
    }
}

/// Summary of one [`Composition`] row for Markdown + JSON rendering.
#[derive(Clone, Debug)]
pub struct CompositionRow {
    pub composition: Composition,
    pub status: Status,
    /// `(passed_or_conditional, total)` across all `(Mechanic, Runner)` pairs for runner-backed
    /// compositions, or `None` for unimplemented rows.
    pub counts: Option<(usize, usize)>,
    pub note: String,
}

fn format_grouped_notes(entries: &[(&'static str, &'static str)]) -> String {
    let mut groups: Vec<(&'static str, Vec<&'static str>)> = Vec::new();
    for &(mech, note) in entries {
        if let Some((_, mechs)) = groups.iter_mut().find(|(n, _)| *n == note) {
            if !mechs.contains(&mech) {
                mechs.push(mech);
            }
        } else {
            groups.push((note, vec![mech]));
        }
    }
    groups
        .into_iter()
        .map(|(note, mechs)| {
            if mechs.len() >= 6 {
                format!("{note} ({} mechanics)", mechs.len())
            } else {
                format!("{}: {note}", mechs.join(", "))
            }
        })
        .collect::<Vec<_>>()
        .join("; ")
}

/// Compute the summary row for `comp` mechanically from [`mechanic_exception`] and
/// [`browser_mechanic_exception`] (zero drift!).
pub fn composition_row(comp: Composition) -> CompositionRow {
    let runners = comp.runners();
    if !runners.is_empty() {
        let mut total = 0usize;
        let mut passed = 0usize;
        let mut statuses = Vec::new();
        let mut notes: Vec<(&'static str, &'static str)> = Vec::new();
        for &r in runners {
            for &m in &Mechanic::ALL {
                total += 1;
                match mechanic_exception(m, r) {
                    None => {
                        passed += 1;
                        statuses.push(Status::Full);
                    }
                    Some(c) => {
                        if c.status == Status::Conditional {
                            passed += 1;
                        }
                        statuses.push(c.status);
                        notes.push((m.label(), c.note));
                    }
                }
            }
        }
        let status = fold_status(&statuses).unwrap_or(Status::Full);
        return CompositionRow {
            composition: comp,
            status,
            counts: Some((passed, total)),
            note: format_grouped_notes(&notes),
        };
    }

    let b_runners = comp.browser_runners();
    if !b_runners.is_empty() {
        let mut total = 0usize;
        let mut passed = 0usize;
        let mut statuses = Vec::new();
        let mut notes: Vec<(&'static str, &'static str)> = Vec::new();
        for &br in b_runners {
            for &m in &Mechanic::ALL {
                total += 1;
                match browser_mechanic_exception(m, br) {
                    None => {
                        passed += 1;
                        statuses.push(Status::Full);
                    }
                    Some(c) => {
                        if c.status == Status::Conditional {
                            passed += 1;
                        }
                        statuses.push(c.status);
                        notes.push((m.label(), c.note));
                    }
                }
            }
        }
        let status = fold_status(&statuses).unwrap_or(Status::Full);
        return CompositionRow {
            composition: comp,
            status,
            counts: Some((passed, total)),
            note: format_grouped_notes(&notes),
        };
    }

    match comp {
        Composition::DebuggerLiveAttachCranelift => CompositionRow {
            composition: comp,
            status: Status::Full,
            counts: Some((1, 1)),
            note: "Cranelift freezes mid-run → RuntimeDebugSession::from_artifact_bytes attaches, steps backward, and resumes (#3344)".into(),
        },
        _ => unreachable!("all runner-backed compositions handled above"),
    }
}

/// Summary counts across all Capability and Mechanic cells in `COMPATIBILITY.md`.
pub fn summary_counts() -> (usize, usize, usize, usize, usize) {
    let (mut full, mut cond, mut decl, mut notyet, mut unau) = (0, 0, 0, 0, 0);
    let mut bump = |s: Status| match s {
        Status::Full => full += 1,
        Status::Conditional => cond += 1,
        Status::Declines => decl += 1,
        Status::NotYet => notyet += 1,
        Status::Unaudited => unau += 1,
    };
    for &c in &Capability::ALL {
        for cell in capability_axes(c) {
            bump(cell.status);
        }
    }
    for &m in &Mechanic::ALL {
        for &a in &Axis::EXEC {
            bump(mechanic_axis_cell(m, a).0);
        }
    }
    (full, cond, decl, notyet, unau)
}
