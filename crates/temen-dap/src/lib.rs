//! A **Debug Adapter Protocol server** (DEBUGGING.md W5) backed by `temen-runtime`.
//!
//! DAP is the protocol VS Code (and other editors) speak to a debugger. This crate translates DAP
//! requests onto [`BytecodeBackend`] (`temen_runtime::RuntimeDebugSession`) — which handles
//! breakpoints, stepping, reverse time-travel, backtraces, source-location, and named-variable
//! resolution from the §6/W4 debug info. So the **bytecode runtime is the stepping engine** and
//! source mapping comes straight from the IR debug info: no DWARF, no JIT. The result is the W5
//! acceptance: set a breakpoint on a source line, it binds, and hitting it shows the source frame
//! and inspectable locals.
//!
//! [`DapServer::handle`] is pure request→messages logic (response + any events), unit-testable by
//! scripting a DAP conversation; [`run_stdio`] is the thin `Content-Length`-framed wire loop a real
//! client connects to.

use std::sync::{Arc, Mutex};

use temen_ir::{DebugInfo, Encoding, TypeDef, TypeId, ValType, VarInfo, VarLoc};

mod backend;
mod expr;
mod json;
pub mod models;
pub mod races;
pub use backend::{
    BytecodeBackend, Debuggee, ExtraCapState, IrPc, RunConfigHook, SharedSink, SourceLoc, Stop,
    StopReason, Trap, Value, VarValue, WatchId, WatchKind,
};
pub use json::{parse, Json};
pub use temen_runtime::debug::{BlockedOn, MemEvent, SchedTraceEvent};

/// On-demand IR disassembly for one function of a stripped binary module (`#3363`).
struct DisasmFunc {
    text: String,
    /// `(block, inst, line_1based)` in emission order (including block terminators).
    lines: Vec<(u32, u32, u32)>,
}

/// Per-session launch options parsed atomically in `on_launch` (`#2921`).
#[derive(Clone, Copy, Default)]
struct LaunchConfig {
    /// `launch` arg: pause at the entry op instead of running to the first breakpoint.
    stop_on_entry: bool,
    /// `launch` arg `justMyCode` (#2341): a library's code has no source line to step to
    /// ([`step_position`](DapServer::step_position)), so a step does not end in it.
    just_my_code: bool,
}

/// The DAP server: protocol state + (after `launch`) a debug [`Session`]. Drive it by feeding parsed
/// request objects to [`handle`](DapServer::handle), or run the wire loop with [`run_stdio`].
#[derive(Default)]
pub struct DapServer {
    /// Monotonic sequence number for messages this server emits.
    seq: i64,
    session: Option<Session>,
    /// Set once the client explicitly sends `disconnect` (`#2921`).
    disconnected: bool,
    /// Optional embedder-staged binary `.temen` module bytes (`#3363`), avoiding base64 JSON
    /// overhead in wasm32 browser hosts.
    staged_module: Option<Vec<u8>>,
    /// Optional embedder-staged canonical `v61` artifact bytes (`#3363`).
    staged_artifact: Option<Vec<u8>>,
    /// Optional embedder `RunConfig` customizer for host capabilities (`display`/`keyboard`/
    /// `mouse`/`fs` overlay, etc., `#3363`).
    config_hook: Option<RunConfigHook>,
}

/// The live debug target, created by `launch`, driven directly by [`BytecodeBackend`]
/// (`temen-runtime::RuntimeDebugSession`).
struct Session {
    inspector: BytecodeBackend,
    /// Launch options committed atomically with this session (`#2921`).
    config: LaunchConfig,
    /// Whether `configurationDone` has already run for this session (makes repeats idempotent).
    configured: bool,
    /// Whether this session's guest has finished (`Stop::Finished`). Reset on relaunch (`#2921`).
    terminated: bool,
    /// The session's memory model (INTERACTIVE_EMBEDDING.md slice 4), fed by the engine's access
    /// sink when the `launch` arg `memModel` armed one; read back by `memModelStats`. `None` = no
    /// model, no sink, no cost.
    mem_model: Option<Arc<Mutex<models::MemModel>>>,
    /// The session's race model (#1987), fed by the access sink and the scheduler-event sink when
    /// the `launch` arg `raceDetect` armed one; read back by `races`. `None` = no model.
    race_model: Option<Arc<Mutex<races::RaceModel>>>,
    /// The source-line breakpoints `setBreakpoints` set, by file. The backend binds each in every
    /// module it debugs with §6 info for its file (#2239), so a breakpoint is its line, not one op.
    breakpoints: Vec<SourceBreakpoint>,
    /// DAP `frameId` → `(thread id, frame index)`, assigned during `stackTrace` and consumed by
    /// `scopes`/`variables`/`evaluate`, so a reference names a specific thread's frame (multithreaded
    /// DAP). Cleared whenever execution resumes (old frames become stale).
    frame_refs: Vec<(u64, usize)>,
    /// Expandable aggregate/array sub-values, indexed by `variablesReference - PLACE_BASE`. A
    /// `variables` request on such a reference enumerates the struct's fields / array's elements
    /// (each itself expandable if aggregate). Cleared on resume alongside `frame_refs`.
    place_refs: Vec<Place>,
    /// Window watchpoints armed via DAP `setDataBreakpoints` (DEBUGGING.md W2 — the user-facing
    /// surface for `Inspector::set_watchpoint`, incl. the Milestone-B cross-thread case). Held so
    /// the next `setDataBreakpoints` can clear the prior set, per the protocol's replace semantics.
    data_watch_ids: Vec<WatchId>,
    /// Scheduled run (the tree-walker's `attach_scheduled[_seeded]`; every bytecode session)? Selects
    /// the time-travel coordinate: the global scheduler `turn` when scheduled, the op `clock`
    /// single-threaded.
    scheduled: bool,
    /// Byte length of the guest stdout last surfaced as a DAP `output` event — so each stop emits one
    /// only when the captured output *changed*. On a reverse `seek` the output shrinks, so the event
    /// carries the **full** current stdout (not an append delta) and the client replaces its view.
    stdout_shown: usize,
    /// [`stdout_shown`](Self::stdout_shown)'s twin for the guest's stderr stream.
    stderr_shown: usize,
    /// Lazy per-function IR disassembly cache for stripped binary modules (`#3363`).
    disasm_cache: std::collections::HashMap<u32, DisasmFunc>,
    /// Active breakpoints set on virtual `temen-ir://func/{N}` sources, keyed by func index.
    disasm_bps: std::collections::HashMap<u32, Vec<IrPc>>,
}

/// A source-line breakpoint as `setBreakpoints` asked for it (DEBUGGING.md W5): a line of a file,
/// and a `condition`, an integer expression that must be nonzero in the stopped frame for it to
/// stop (absent ⇒ unconditional; evaluated by [`expr::eval_int`] over the frame's source
/// variables).
struct SourceBreakpoint {
    file: String,
    /// The line it resolved to, which the backend binds in each module; the line asked for while
    /// no module resolves it.
    line: u32,
    condition: Option<String>,
}

impl Session {
    /// The §6 debug info of the module `pc` is in: the program's, or a module a child runs (#2239).
    fn debug_at(&self, pc: IrPc) -> Option<Arc<DebugInfo>> {
        self.inspector.debug_info(pc.module)
    }

    /// Resolve a source variable `name` (declared in the function of `pc`) to an `i64`, in the
    /// frame `frame_idx` levels up the focused thread, whose op `pc` is — the binding the
    /// expression evaluator and conditional breakpoints use. `None` if there is no such variable or
    /// its value isn't integral.
    fn resolve_var(&self, frame_idx: usize, pc: IrPc, name: &str) -> Option<i64> {
        let debug = self.debug_at(pc)?;
        let func = pc.func;
        let var = debug
            .vars
            .iter()
            .find(|v| (v.func == func || v.func == temen_ir::GLOBAL_SCOPE) && v.name == name)?;
        let width = scalar_width(&debug.types, var.type_id, &var.ty);
        var_to_i64(&self.inspector.read_var(frame_idx, name, width)?)
    }

    /// Resolve a source variable `name` (declared in the function of `pc`) to its `(window address,
    /// byte length)` for a data watchpoint, in the frame `frame_idx` levels up the focused thread,
    /// whose op `pc` is. `None` if the name has no in-scope **memory** location (`var_addr` rejects
    /// a promoted SSA scalar) — honestly unwatchable. Length comes from the variable's debug type
    /// (scalar width or full aggregate size).
    fn resolve_watch(&self, frame_idx: usize, pc: IrPc, name: &str) -> Option<(u64, u64)> {
        let addr = self.inspector.var_addr(frame_idx, name)?;
        let debug = self.debug_at(pc)?;
        let func = pc.func;
        let var = debug
            .vars
            .iter()
            .find(|v| (v.func == func || v.func == temen_ir::GLOBAL_SCOPE) && v.name == name)?;
        let len = scalar_width(&debug.types, var.type_id, &var.ty).max(1) as u64;
        Some((addr, len))
    }

    /// Whether a breakpoint stop at `pc` should fire: `true` for an unconditional breakpoint, or a
    /// `condition` that evaluates nonzero in the stopped (innermost) frame. A malformed/unresolvable
    /// condition also fires (so the user notices rather than silently skipping). Shared by forward
    /// `continue` and reverse `reverseContinue` so both honor conditional breakpoints identically.
    ///
    /// The breakpoints that bound at `pc` are the lines whose binding in `pc`'s module is `pc`: a
    /// stop fires if one of them has no condition, or a condition that holds.
    fn condition_holds(&self, pc: IrPc) -> bool {
        let Some(debug) = self.debug_at(pc) else {
            return true; // no line bound here: an exact op's breakpoint
        };
        let conds: Vec<Option<&str>> = self
            .breakpoints
            .iter()
            .filter(|b| {
                temen_bytecode::debug::bind_line_with_line(&debug, &b.file, b.line).is_some_and(
                    |(line, at)| {
                        line == b.line
                            && at.func == pc.func
                            && at.block as usize == pc.block
                            && at.inst as usize == pc.inst
                    },
                )
            })
            .map(|b| b.condition.as_deref())
            .collect();
        if conds.is_empty() || conds.contains(&None) {
            return true; // unconditional
        }
        let top = match self.inspector.frame_pcs().first() {
            Some(&top) => top,
            None => return true,
        };
        let resolve = |name: &str| self.resolve_var(0, top, name);
        conds
            .into_iter()
            .flatten()
            .any(|cond| match expr::eval_int(cond, &resolve) {
                Some(v) => v != 0,
                None => true,
            })
    }
    /// Lazily disassemble function `func` of module 0 into Temen IR text + line map (`#3363`).
    fn disasm_func(&mut self, func: u32) -> Option<&DisasmFunc> {
        if !self.disasm_cache.contains_key(&func) {
            let (text, lines) = temen_text::print_func_with_lines(self.inspector.module(), func)?;
            self.disasm_cache.insert(func, DisasmFunc { text, lines });
        }
        self.disasm_cache.get(&func)
    }
}

/// Parse a virtual IR disassembly source reference (`sourceReference > 0` or `"temen-ir://func/N"`).
fn parse_disasm_func_ref(args: Option<&Json>) -> Option<u32> {
    let args = args?;
    let src = args.get("source");
    let sref = args
        .get("sourceReference")
        .or_else(|| src.and_then(|s| s.get("sourceReference")))
        .and_then(|v| v.as_i64());
    if let Some(r) = sref {
        if r > 0 {
            return u32::try_from(r - 1).ok();
        }
    }
    let path = src
        .and_then(|s| s.get("path").or_else(|| s.get("name")))
        .and_then(|v| v.as_str())?;
    path.strip_prefix("temen-ir://func/")?.parse::<u32>().ok()
}

/// An event to emit after a response: `(event-name, body)`.
type Event = (&'static str, Json);

/// Which DAP step request is being served: `stepIn` (into calls), `next` (over calls), `stepOut`.
enum StepKind {
    In,
    Over,
    Out,
}

/// A typed location in a thread's window — the target of an expandable `variablesReference`. Holds
/// the focused thread and the absolute window address + structured type of the aggregate/array, so
/// `variables` can read its members (DEBUGGING.md §6 structured `TypeRef`).
struct Place {
    /// The module whose type table `type_id` indexes: the frame's it was found in (#2239).
    module: u32,
    tid: u64,
    addr: u64,
    type_id: TypeId,
    /// For a pointer type: `addr` *is* the pointer's value rather than where it is stored — a
    /// pointer held in an SSA value has no window location to read it back from.
    rvalue: bool,
}

/// Expandable-variable references start here, above the frame references (`frame_refs`, numbered
/// `1..=len`). `variablesReference >= PLACE_BASE` ⇒ an aggregate/array place (`place_refs[ref -
/// PLACE_BASE]`); a smaller nonzero reference is a frame's Locals scope.
const PLACE_BASE: i64 = 1 << 20;

impl DapServer {
    pub fn new() -> DapServer {
        DapServer::default()
    }

    /// Stage binary `.temen` module bytes directly on the server (`#3363`), consumed by the next
    /// `launch`/`attach` when neither `programText`, `program`, nor `programBase64` is supplied.
    pub fn stage_module(&mut self, bytes: Vec<u8>) {
        self.staged_module = Some(bytes);
    }

    /// Stage canonical `v61` artifact bytes directly on the server (`#3363`), consumed by the next
    /// `attach` (or `launch`) when neither `artifactBase64` nor `artifactPath` is supplied.
    pub fn stage_artifact(&mut self, bytes: Vec<u8>) {
        self.staged_artifact = Some(bytes);
    }

    /// Register an embedder [`RunConfigHook`] (`#3363`) invoked on every `launch`/`attach` to wire
    /// custom host capabilities (`display`/`keyboard`/`mouse`/`fs` overlay, etc.).
    pub fn set_config_hook(&mut self, hook: RunConfigHook) {
        self.config_hook = Some(hook);
    }

    /// Export canonical `v61` artifact wire bytes directly without base64 JSON encoding (`#3363`).
    /// When `idle` is true, returns an idle frame-boundary artifact suitable for
    /// [`temen_runtime::DomainSession::from_artifact`] (finishing an in-progress entry call if
    /// needed).
    pub fn freeze_artifact_bytes(&mut self, idle: bool) -> Option<Vec<u8>> {
        let s = self.session.as_mut()?;
        if idle {
            s.inspector.freeze_idle_artifact()
        } else {
            s.inspector.freeze_artifact()
        }
    }

    /// Whether the session has ended (guest finished or client disconnected).
    pub fn is_terminated(&self) -> bool {
        self.disconnected || self.session.as_ref().is_some_and(|s| s.terminated)
    }

    /// Process one DAP request, returning the response followed by any events to emit (each a
    /// complete DAP message object).
    pub fn handle(&mut self, request: &Json) -> Vec<Json> {
        let command = request
            .get("command")
            .and_then(|c| c.as_str())
            .unwrap_or("")
            .to_string();
        let req_seq = request.get("seq").and_then(|s| s.as_i64()).unwrap_or(0);
        let args = request.get("arguments");

        let (success, body, events) = match command.as_str() {
            "initialize" => self.on_initialize(),
            "launch" => self.on_launch(args, false),
            "attach" => self.on_launch(args, true),
            "setBreakpoints" => self.on_set_breakpoints(args),
            "dataBreakpointInfo" => self.on_data_breakpoint_info(args),
            "setDataBreakpoints" => self.on_set_data_breakpoints(args),
            "configurationDone" => self.on_configuration_done(),
            "threads" => self.on_threads(),
            "stackTrace" => self.on_stack_trace(args),
            "source" => self.on_source(args),
            "scopes" => self.on_scopes(args),
            "variables" => self.on_variables(args),
            "continue" => self.on_continue(args),
            "next" => self.on_step(StepKind::Over, args),
            "stepIn" => self.on_step(StepKind::In, args),
            "stepOut" => self.on_step(StepKind::Out, args),
            "stepBack" => self.on_step_back(args),
            "reverseContinue" => self.on_reverse_continue(),
            "evaluate" => self.on_evaluate(args),
            "provideStdin" => self.on_provide_stdin(args),
            "provideCap" => self.on_provide_cap(args),
            "memModelStats" => self.on_mem_model_stats(),
            "fsImage" => self.on_fs_image(),
            "temen/freezeArtifact" | "freezeArtifact" => self.on_freeze_artifact(args),
            "temen/domainTree" | "domainTree" => self.on_domain_tree(),
            "blockedThreads" => self.on_blocked_threads(),
            "races" => self.on_races(),
            "memoryMap" => self.on_memory_map(),
            "schedTrace" => self.on_sched_trace(args),
            "globals" => self.on_globals(),
            "forceSwitch" => self.on_force_switch(args),
            "setVariable" => self.on_set_variable(args),
            "writeMemory" => self.on_write_memory(args),
            "readMemory" => self.on_read_memory(args),
            "seek" => self.on_seek(args),
            "disconnect" => self.on_disconnect(),
            // An unrecognized request fails cleanly rather than crashing the session.
            _ => (false, Json::Null, vec![]),
        };

        let mut out = vec![self.response(req_seq, &command, success, body)];
        for (name, ebody) in events {
            out.push(self.event(name, ebody));
        }
        out
    }

    // --- message builders ---------------------------------------------------------------------

    fn next_seq(&mut self) -> i64 {
        self.seq += 1;
        self.seq
    }

    fn response(&mut self, req_seq: i64, command: &str, success: bool, body: Json) -> Json {
        let seq = self.next_seq();
        Json::obj(vec![
            ("seq", Json::i(seq)),
            ("type", Json::s("response")),
            ("request_seq", Json::i(req_seq)),
            ("success", Json::Bool(success)),
            ("command", Json::s(command)),
            ("body", body),
        ])
    }

    fn event(&mut self, name: &str, body: Json) -> Json {
        let seq = self.next_seq();
        Json::obj(vec![
            ("seq", Json::i(seq)),
            ("type", Json::s("event")),
            ("event", Json::s(name)),
            ("body", body),
        ])
    }

    // --- request handlers ---------------------------------------------------------------------

    fn on_initialize(&mut self) -> (bool, Json, Vec<Event>) {
        let caps = Json::obj(vec![
            ("supportsConfigurationDoneRequest", Json::Bool(true)),
            ("supportsSingleThreadExecutionRequests", Json::Bool(true)),
            // Reverse debugging (DEBUGGING.md W1 time-travel): tells the client to enable its
            // step-back / reverse-continue controls, backed by `Inspector::step_back`/`seek`.
            ("supportsStepBack", Json::Bool(true)),
            // Resolve a variable on hover, not just in the Variables pane.
            ("supportsEvaluateForHovers", Json::Bool(true)),
            // Conditional breakpoints (DEBUGGING.md W5): stop only when the `condition` is nonzero.
            ("supportsConditionalBreakpoints", Json::Bool(true)),
            // Data breakpoints (DEBUGGING.md W2 watchpoints): "Break on Value Change/Access" over a
            // source variable's window range, backed by `Inspector::set_watchpoint`. Two-request
            // protocol — `dataBreakpointInfo` mints a `dataId`, `setDataBreakpoints` arms it.
            ("supportsDataBreakpoints", Json::Bool(true)),
            // State writes (INTERACTIVE_EMBEDDING.md slice 8): edit a variable / raw memory at a
            // stop, recorded so reverse debugging re-applies them (bytecode backend; the
            // tree-walker fails the requests cleanly).
            ("supportsSetVariable", Json::Bool(true)),
            ("supportsWriteMemoryRequest", Json::Bool(true)),
            ("supportsReadMemoryRequest", Json::Bool(true)),
        ]);
        // The client now sends breakpoints, then `configurationDone`.
        (true, caps, vec![("initialized", Json::obj(vec![]))])
    }

    fn on_launch(&mut self, args: Option<&Json>, is_attach: bool) -> (bool, Json, Vec<Event>) {
        let Some(args) = args else {
            return (false, Json::Null, vec![]);
        };
        // On `attach`, pause at the thawed frozen moment on `configurationDone` unless the client
        // explicitly sets `stopOnEntry: false`. Kept local until `self.session` commits (`#2921`).
        let config = LaunchConfig {
            stop_on_entry: args
                .get("stopOnEntry")
                .and_then(|v| v.as_bool())
                .unwrap_or(is_attach),
            just_my_code: args
                .get("justMyCode")
                .and_then(|v| v.as_bool())
                .unwrap_or(false),
        };

        // Optional `v61` frozen artifact bytes (`artifactBase64`, `artifactPath`, or embedder-staged
        // via `DapServer::stage_artifact`, `#3344`, `#3363`). Required on `attach`; optional on
        // `launch`.
        let mut used_staged_artifact = false;
        let artifact: Option<Vec<u8>> = if let Some(b64) = args.get("artifactBase64") {
            let Some(bytes) = b64.as_str().and_then(base64_decode) else {
                return (false, Json::Null, vec![]);
            };
            Some(bytes)
        } else if let Some(path) = args.get("artifactPath") {
            let Some(p) = path.as_str() else {
                return (false, Json::Null, vec![]);
            };
            let Ok(bytes) = std::fs::read(p) else {
                return (false, Json::Null, vec![]);
            };
            Some(bytes)
        } else if let Some(staged) = self.staged_artifact.as_ref() {
            used_staged_artifact = true;
            Some(staged.clone())
        } else if is_attach {
            return (false, Json::Null, vec![]);
        } else {
            None
        };

        // Module source: `programBase64` (binary `.temen`), `programText` (inline IR text),
        // `program` (path — `.temen` binary or text IR), or embedder-staged binary bytes
        // (`DapServer::stage_module`, `#3363`).
        let mut used_staged_module = false;
        let module = if let Some(b64) = args.get("programBase64").and_then(|v| v.as_str()) {
            let Some(bytes) = base64_decode(b64) else {
                return (false, Json::Null, vec![]);
            };
            let Ok(m) = temen_encode::decode_module(&bytes) else {
                return (false, Json::Null, vec![]);
            };
            m
        } else if let Some(text) = args.get("programText").and_then(|v| v.as_str()) {
            // Synthesize debug info for hand-written Temen text with no explicit `debug` section.
            let Ok(m) = temen_text::parse_module_debug(text) else {
                return (false, Json::Null, vec![]);
            };
            m
        } else if let Some(path) = args.get("program").and_then(|v| v.as_str()) {
            let Ok(raw) = std::fs::read(path) else {
                return (false, Json::Null, vec![]);
            };
            if let Ok(m) = temen_encode::decode_module(&raw) {
                m
            } else if let Ok(text) = String::from_utf8(raw) {
                let Ok(m) = temen_text::parse_module_debug(&text) else {
                    return (false, Json::Null, vec![]);
                };
                m
            } else {
                return (false, Json::Null, vec![]);
            }
        } else if let Some(staged) = self.staged_module.as_ref() {
            used_staged_module = true;
            let Ok(m) = temen_encode::decode_module(staged) else {
                return (false, Json::Null, vec![]);
            };
            m
        } else {
            return (false, Json::Null, vec![]);
        };
        let func = if let Some(name) = args.get("functionName").and_then(|v| v.as_str()) {
            let Some(idx) = module.resolve_export(name) else {
                return (false, Json::Null, vec![]);
            };
            idx
        } else if let Some(v) = args.get("function") {
            let Some(idx) = v.as_id() else {
                return (false, Json::Null, vec![]);
            };
            idx
        } else {
            0
        };
        let Some(fdef) = module.funcs.get(func as usize) else {
            return (false, Json::Null, vec![]);
        };
        let call_args = if args.get("args").is_none()
            && args
                .get("reactorEntrySp")
                .and_then(|v| v.as_bool())
                .unwrap_or(false)
            && fdef.params.as_slice() == [ValType::I64]
        {
            vec![Value::I64(temen_ir::powerbox_entry_sp(&module) as i64)]
        } else {
            coerce_args(args.get("args"), &fdef.params)
        };
        let fuel = args
            .get("fuel")
            .and_then(|v| v.as_i64())
            .map(|v| v as u64)
            .unwrap_or(if artifact.is_some() {
                u64::MAX
            } else {
                1_000_000_000
            });

        // Execution mode (DEBUGGING.md Milestone B): `seed` ⇒ a fuzzed interleaving; `schedule`
        // (possibly empty) ⇒ a fixed multithreaded interleaving (a witness, or the deterministic
        // default); neither ⇒ single-threaded. Multithreaded debugging surfaces every `thread.spawn`
        // vCPU as a DAP thread.
        // The single debug engine (`temen-runtime::RuntimeDebugSession` over `Engine::Bytecode`):
        // absent or `"bytecode"` launches it; any unknown or retired engine name (e.g. `"treewalk"`)
        // fails the launch closed.
        let engine = args
            .get("engine")
            .and_then(|v| v.as_str())
            .unwrap_or("bytecode");
        if engine != "bytecode" {
            return (false, Json::Null, vec![]);
        }
        // `powerbox: "onramp"` runs the guest under the on-ramp I/O powerbox (stdout/stdin/exit/memory),
        // so a manifest program that calls a host capability — a chibicc `printf` → `write` — runs and its
        // output is captured (surfaced as DAP `output` events), instead of `CapFault`ing. Absent ⇒
        // deny-all (compute-only), unchanged. `stdin` preloads `read(0, …)`.
        let powerbox = args.get("powerbox").and_then(|v| v.as_str()) == Some("onramp");
        let stdin = args
            .get("stdin")
            .and_then(|v| v.as_str())
            .map(|s| s.as_bytes().to_vec())
            .unwrap_or_default();
        // `blockStdin: true` (INTERACTIVE_EMBEDDING.md W4): a `read` on an exhausted stdin buffer
        // parks the session (a `stopped` event, reason `"stdin"`) instead of returning EOF; the
        // custom `provideStdin` request appends bytes and a resume re-issues the read. Powerbox
        // sessions only (fail-closed otherwise).
        let block_stdin = args
            .get("blockStdin")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);
        if block_stdin && !powerbox {
            return (false, Json::Null, vec![]);
        }
        // #1366 slice (c): `hostCaps` — names of host-completed caps the embedder services (each
        // guest `call.sym "<name>"` parks as `stopped{reason:"cap"}`, answered by `provideCap`).
        // On-ramp powerbox only, like `blockStdin`/`fsImage` (fail-closed launch gate).
        let host_caps: Vec<String> = args
            .get("hostCaps")
            .and_then(|v| v.as_array())
            .map(|a| {
                a.iter()
                    .filter_map(|n| n.as_str().map(String::from))
                    .collect()
            })
            .unwrap_or_default();
        if !host_caps.is_empty() && !powerbox {
            return (false, Json::Null, vec![]);
        }
        // `memoryLimit: N` (slice 5): cap the Memory capability's total committed bytes — a
        // `vm_map` past it returns -ENOMEM, so a guest malloc observes NULL (the OOM-teaching
        // knob). Needs the powerbox's Memory grant (fail-closed otherwise).
        let mem_limit = args
            .get("memoryLimit")
            .and_then(|v| v.as_i64())
            .map(|v| v.max(0) as u64);
        if mem_limit.is_some() && !powerbox {
            return (false, Json::Null, vec![]);
        }
        let seed = args.get("seed").and_then(|v| v.as_i64()).map(|v| v as u64);
        let schedule = args.get("schedule").and_then(|v| v.as_array()).map(|plan| {
            plan.iter()
                .filter_map(|t| t.as_i64())
                .map(|t| t as u64)
                .collect::<Vec<u64>>()
        });
        // #1323 slice 3: an optional `fsImage` launch arg (base64 of a Temen fs-image blob — the
        // same `encode_image` format the compile-time `extraFiles` use) pre-seeds the `vm_fs`
        // memfs, so a debugged program can `fopen` a file the lesson provided (e.g. reading a
        // seeded `colors.txt`). Absent/undecodable ⇒ an empty scratch store (unchanged).
        let fs_seed = args
            .get("fsImage")
            .and_then(|v| v.as_str())
            .and_then(base64_decode)
            .and_then(|bytes| temen_fs::decode_image(&bytes).ok());
        let backend_opt = BytecodeBackend::open_with_config_hook(
            module,
            func,
            &call_args,
            artifact.as_deref(),
            fuel,
            powerbox,
            stdin,
            block_stdin,
            mem_limit,
            seed,
            fs_seed,
            host_caps,
            self.config_hook.clone(),
        );
        let (mut inspector, scheduled) = match backend_opt {
            Some(mut b) => {
                if schedule.is_some() {
                    b.set_schedule(schedule);
                }
                // The bytecode engine is one debug scheduler (a spawn-free guest is a one-task
                // schedule): its reverse coordinate is the global `turn`.
                (b, true)
            }
            None => return (false, Json::Null, vec![]),
        };
        // `memModel` (INTERACTIVE_EMBEDDING.md slice 4): arm a host-side cache/paging model over
        // the engine's access sink. Geometry keys are optional (teaching-scale defaults).
        let mem_model = match args.get("memModel") {
            None => None,
            Some(mm) => {
                let d = models::MemModelCfg::default();
                let cache = |j: Option<&Json>, d: models::CacheCfg| models::CacheCfg {
                    sets: j
                        .and_then(|c| c.get("sets"))
                        .and_then(|v| v.as_i64())
                        .map(|v| (v.max(1)) as u64)
                        .unwrap_or(d.sets),
                    ways: j
                        .and_then(|c| c.get("ways"))
                        .and_then(|v| v.as_i64())
                        .map(|v| (v.max(1)) as usize)
                        .unwrap_or(d.ways),
                    line: j
                        .and_then(|c| c.get("line"))
                        .and_then(|v| v.as_i64())
                        .map(|v| (v.max(1)) as u64)
                        .unwrap_or(d.line),
                };
                let cfg = models::MemModelCfg {
                    l1: cache(mm.get("l1"), d.l1),
                    l2: cache(mm.get("l2"), d.l2),
                    page_size: mm
                        .get("pageSize")
                        .and_then(|v| v.as_i64())
                        .map(|v| (v.max(1)) as u64)
                        .unwrap_or(d.page_size),
                };
                Some(Arc::new(Mutex::new(models::MemModel::new(cfg))))
            }
        };
        // `raceDetect: true` (#1987): arm a happens-before race model over the same access sink,
        // plus the engine's scheduler-event sink for the spawn/join/wake edges. Fail-closed on an
        // engine without a scheduler (the tree-walker).
        let race_model = (args.get("raceDetect").and_then(|v| v.as_bool()) == Some(true))
            .then(|| Arc::new(Mutex::new(races::RaceModel::new())));
        if let Some(model) = &race_model {
            let feed = Arc::clone(model);
            let sink: backend::SharedSchedSink =
                Arc::new(Mutex::new(move |ev: &SchedTraceEvent| {
                    feed.lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .observe_sched(ev)
                }));
            inspector.set_sched_sink(sink);
        }
        if let Some(model) = &mem_model {
            let feed = Arc::clone(model);
            let sink: backend::SharedRewindSink =
                Arc::new(Mutex::new(move |ev: temen_runtime::RewindEvent| {
                    feed.lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .on_rewind_event(ev)
                }));
            inspector.set_rewind_sink(sink);
        }
        // One access sink feeds every model armed (the engine has one).
        if mem_model.is_some() || race_model.is_some() {
            let (mem, race) = (mem_model.clone(), race_model.clone());
            let sink: SharedSink =
                Arc::new(Mutex::new(move |clock: u64, task: usize, ev: MemEvent| {
                    if let Some(m) = &mem {
                        m.lock()
                            .unwrap_or_else(|e| e.into_inner())
                            .observe(clock, task, ev);
                    }
                    if let Some(r) = &race {
                        r.lock()
                            .unwrap_or_else(|e| e.into_inner())
                            .observe(clock, task, ev);
                    }
                }));
            inspector.set_access_sink(sink);
        }
        // `schedTrace: true` (slice 6): arm the scheduler trace tape — any bytecode session
        // (a spawn-free guest is a one-task schedule that traces its own turns); fail-closed on
        // the tree-walker, which has no schedule to trace (`set_sched_trace` returns false there).
        if args.get("schedTrace").and_then(|v| v.as_bool()) == Some(true)
            && !inspector.set_sched_trace(true)
        {
            return (false, Json::Null, vec![]);
        }
        if used_staged_artifact {
            self.staged_artifact = None;
        }
        if used_staged_module {
            self.staged_module = None;
        }
        self.session = Some(Session {
            inspector,
            config,
            configured: false,
            terminated: false,
            mem_model,
            race_model,
            breakpoints: Vec::new(),
            frame_refs: Vec::new(),
            place_refs: Vec::new(),
            data_watch_ids: Vec::new(),
            scheduled,
            stdout_shown: 0,
            stderr_shown: 0,
            disasm_cache: std::collections::HashMap::new(),
            disasm_bps: std::collections::HashMap::new(),
        });
        (true, Json::Null, vec![])
    }

    fn on_set_breakpoints(&mut self, args: Option<&Json>) -> (bool, Json, Vec<Event>) {
        let Some(session) = self.session.as_mut() else {
            return (false, Json::Null, vec![]);
        };
        let requested = args
            .and_then(|a| a.get("breakpoints"))
            .and_then(|b| b.as_array())
            .map(|a| a.to_vec())
            .unwrap_or_default();
        let lines: Vec<u32> = requested
            .iter()
            .map(|bp| bp.get("line").and_then(|l| l.as_i64()).unwrap_or(0) as u32)
            .collect();
        // Virtual IR disassembly source (`temen-ir://func/{N}`, `#3363`): bind directly to the
        // instruction PC matching each requested line in the function's disassembled IR.
        if let Some(func) = parse_disasm_func_ref(args) {
            if let Some(prev) = session.disasm_bps.remove(&func) {
                for pc in prev {
                    session.inspector.clear_breakpoint(pc);
                }
            }
            let map = session
                .disasm_func(func)
                .map(|d| d.lines.clone())
                .unwrap_or_default();
            let mut installed = Vec::new();
            let mut out = Vec::new();
            for req_line in lines {
                if let Some(&(block, inst, bound_line)) =
                    map.iter().find(|&&(_, _, l)| l >= req_line)
                {
                    let pc = IrPc {
                        module: 0,
                        func,
                        block: block as usize,
                        inst: inst as usize,
                    };
                    session.inspector.set_breakpoint(pc);
                    installed.push(pc);
                    out.push(Json::obj(vec![
                        ("verified", Json::Bool(true)),
                        ("line", Json::i(bound_line as i64)),
                    ]));
                } else {
                    out.push(Json::obj(vec![("verified", Json::Bool(false))]));
                }
            }
            if !installed.is_empty() {
                session.disasm_bps.insert(func, installed);
            }
            return (
                true,
                Json::obj(vec![("breakpoints", Json::Arr(out))]),
                vec![],
            );
        }
        // The requested source, which the backend matches to a module's debug-info file (exact /
        // suffix / basename) in every module it debugs (#2239).
        let path = args
            .and_then(|a| a.get("source"))
            .and_then(|s| s.get("path").or_else(|| s.get("name")))
            .and_then(|p| p.as_str())
            .unwrap_or("");
        // Per DAP, setBreakpoints *replaces this source's* breakpoints, and only this source's: a
        // client sends one request per source (#2295).
        let bound = session.inspector.set_line_breakpoints(path, lines.clone());
        session.breakpoints.retain(|b| b.file != path);
        let mut out = Vec::new();
        for ((bp, line), at) in requested.iter().zip(lines).zip(bound) {
            // A `condition` (an integer expression) only stops when it evaluates nonzero.
            let condition = bp
                .get("condition")
                .and_then(|c| c.as_str())
                .filter(|c| !c.trim().is_empty())
                .map(str::to_string);
            session.breakpoints.push(SourceBreakpoint {
                file: path.to_string(),
                line: at.unwrap_or(line),
                condition,
            });
            // Verified once a module the run has admitted has code for it. One a child's module
            // binds when the run admits it, and stops then.
            out.push(match at {
                Some(at) => Json::obj(vec![
                    ("verified", Json::Bool(true)),
                    ("line", Json::i(at as i64)),
                ]),
                None => Json::obj(vec![("verified", Json::Bool(false))]),
            });
        }
        (
            true,
            Json::obj(vec![("breakpoints", Json::Arr(out))]),
            vec![],
        )
    }

    /// `dataBreakpointInfo`: mint an opaque `dataId` for a source variable the client wants to watch
    /// (the right-click "Break on Value Change/Access" target). The `dataId` encodes the variable's
    /// resolved window range (`addr:len`) so `setDataBreakpoints` can arm it without re-resolving. A
    /// `null` `dataId` is the protocol's "not watchable" — e.g. a promoted scalar with no address.
    fn on_data_breakpoint_info(&mut self, args: Option<&Json>) -> (bool, Json, Vec<Event>) {
        let name = args
            .and_then(|a| a.get("name"))
            .and_then(|n| n.as_str())
            .unwrap_or("")
            .to_string();
        let body = match self.watch_data_id(args, &name) {
            Some(data_id) => Json::obj(vec![
                ("dataId", Json::s(data_id)),
                ("description", Json::s(name)),
                (
                    "accessTypes",
                    Json::Arr(vec![
                        Json::s("read"),
                        Json::s("write"),
                        Json::s("readWrite"),
                    ]),
                ),
                // The id is range/value-not-handle, valid only at the current stop, so don't persist.
                ("canPersist", Json::Bool(false)),
            ]),
            None => Json::obj(vec![
                ("dataId", Json::Null),
                (
                    "description",
                    Json::s(format!("`{name}` is not watchable here")),
                ),
            ]),
        };
        (true, body, vec![])
    }

    /// Mint the `dataId` a `dataBreakpointInfo` request names, scoped to the request's container (a
    /// scope's `variablesReference` == `frameId + 1`), else the stopped thread's top frame. Two forms:
    /// a **window-range** watch `"addr:len"` for a memory-located variable, or — when the variable has
    /// no address but is a live SSA-held scalar (#1229) — a **value** watch `"val:<frame_idx>:<name>"`.
    /// `None` if the variable is neither (unknown, or not live here).
    fn watch_data_id(&mut self, args: Option<&Json>, name: &str) -> Option<String> {
        let session = self.session.as_ref()?;
        let (tid, frame_idx) = match args.and_then(|a| a.get("variablesReference")) {
            Some(v) => {
                let vref = v.as_id()?;
                let idx = vref.checked_sub(1)? as usize;
                session.frame_refs.get(idx).copied()?
            }
            None => session.frame_refs.first().copied()?,
        };
        let session = self.session.as_mut()?;
        session.inspector.select_task(tid);
        let pc = *session.inspector.frame_pcs().get(frame_idx)?;
        // Prefer a window-range watch (an addressable var).
        if let Some((addr, len)) = self.session.as_ref()?.resolve_watch(frame_idx, pc, name) {
            return Some(format!("{addr}:{len}"));
        }
        // Otherwise, an SSA-held scalar is readable but has no address — value-watch it (#1229).
        // `read_var` returns `Some` only when the var is live at this frame's pc; width is
        // irrelevant for the SSA case (it reads the value slot, not window bytes).
        let session = self.session.as_ref()?;
        if session.inspector.read_var(frame_idx, name, 8).is_some() {
            return Some(format!("val:{frame_idx}:{name}"));
        }
        None
    }

    /// `setDataBreakpoints`: replace the armed data watchpoints with the requested set (the protocol
    /// sends the full list each call, like `setBreakpoints`). Each `dataId` (`addr:len` from
    /// `dataBreakpointInfo`) arms an `Inspector::set_watchpoint`; the stop side is already wired —
    /// a hit surfaces as `StopReason::Watchpoint` → a `stopped` event with reason `data breakpoint`.
    fn on_set_data_breakpoints(&mut self, args: Option<&Json>) -> (bool, Json, Vec<Event>) {
        let Some(session) = self.session.as_mut() else {
            return (false, Json::Null, vec![]);
        };
        for id in session.data_watch_ids.drain(..) {
            session.inspector.clear_watchpoint(id);
        }
        let requested = args
            .and_then(|a| a.get("breakpoints"))
            .and_then(|b| b.as_array())
            .map(|a| a.to_vec())
            .unwrap_or_default();
        let mut out = Vec::new();
        for bp in &requested {
            // `accessType` omitted (or "write") ⇒ break on value change, the common case.
            let kind = match bp.get("accessType").and_then(|a| a.as_str()) {
                Some("read") => WatchKind::Read,
                Some("readWrite") => WatchKind::ReadWrite,
                _ => WatchKind::Write,
            };
            let data_id = bp.get("dataId").and_then(|d| d.as_str());
            // A `"val:<frame>:<name>"` dataId arms a value watch (#1229); an `"addr:len"` one arms a
            // window-range watch. Either returns `None` on a backend that can't serve it (report the
            // data breakpoint unverified rather than silently dropping it).
            let armed = match data_id {
                Some(id) if id.starts_with("val:") => {
                    parse_value_data_id(id).and_then(|(frame, name)| {
                        session.inspector.set_value_watchpoint(frame, name, kind)
                    })
                }
                Some(id) => parse_data_id(id)
                    .and_then(|(addr, len)| session.inspector.set_watchpoint(addr, len, kind)),
                None => None,
            };
            match armed {
                Some(id) => {
                    session.data_watch_ids.push(id);
                    out.push(Json::obj(vec![("verified", Json::Bool(true))]));
                }
                None => out.push(Json::obj(vec![
                    ("verified", Json::Bool(false)),
                    ("message", Json::s("unresolved or unsupported dataId")),
                ])),
            }
        }
        (
            true,
            Json::obj(vec![("breakpoints", Json::Arr(out))]),
            vec![],
        )
    }

    fn on_configuration_done(&mut self) -> (bool, Json, Vec<Event>) {
        let Some(session) = self.session.as_mut() else {
            return (false, Json::Null, vec![]);
        };
        // Idempotent (`#2921`): a repeat `configurationDone` succeeds with zero events rather than
        // re-emitting an entry stop or resuming execution unexpectedly.
        if session.configured {
            return (true, Json::Null, vec![]);
        }
        session.configured = true;
        let config = session.config;
        let has_debug = session.inspector.debug_info(0).is_some();
        // The interpreter starts paused before the first op. If `stopOnEntry`, surface that as a
        // stop; otherwise run to the first breakpoint (or completion).
        if config.stop_on_entry {
            if config.just_my_code && has_debug {
                return (true, Json::Null, self.enter_program());
            }
            let ev = stopped_event("entry", 1);
            (true, Json::Null, vec![ev])
        } else {
            let stop = self.run_with_conditions(None);
            (true, Json::Null, self.stop_events(stop))
        }
    }

    fn on_threads(&mut self) -> (bool, Json, Vec<Event>) {
        // Every live `thread.spawn` vCPU is a DAP thread (Milestone B). DAP thread id = vCPU id + 1
        // (1-based; the root vCPU 0 ⇒ thread 1). Single-threaded runs report the sole vCPU.
        let ids = self
            .session
            .as_ref()
            .map(|s| s.inspector.threads())
            .unwrap_or_default();
        let threads = ids
            .iter()
            .map(|&tid| {
                Json::obj(vec![
                    ("id", Json::i(tid as i64 + 1)),
                    ("name", Json::s(format!("thread-{tid}"))),
                ])
            })
            .collect();
        (
            true,
            Json::obj(vec![("threads", Json::Arr(threads))]),
            vec![],
        )
    }

    fn on_stack_trace(&mut self, args: Option<&Json>) -> (bool, Json, Vec<Event>) {
        // Focus the requested thread, then report *its* stack (multithreaded DAP). In a
        // single-threaded run `select_task` is a no-op and the sole vCPU is used.
        let tid = match args.and_then(|a| a.get("threadId")) {
            Some(v) => {
                let Some(id) = v.as_id() else {
                    return (false, Json::Null, vec![]);
                };
                u64::from(id.max(1) - 1)
            }
            None => 0,
        };
        let arg = |key: &str| args.and_then(|a| a.get(key)).and_then(|v| v.as_i64());
        let Some(session) = self.session.as_mut() else {
            return (false, Json::Null, vec![]);
        };
        session.inspector.select_task(tid);
        // Only the requested window (`startFrame`, and `levels` frames from it; absent or 0 = the rest
        // of the stack) is resolved to names and lines: a runaway recursion is ~100k frames deep, and
        // a client showing twenty of them shouldn't pay for the rest (#2304).
        let pcs = session.inspector.frame_pcs();
        let start = usize::try_from(arg("startFrame").unwrap_or(0))
            .unwrap_or(0)
            .min(pcs.len());
        let end = match usize::try_from(arg("levels").unwrap_or(0)) {
            Ok(n) if n > 0 => start.saturating_add(n).min(pcs.len()),
            _ => pcs.len(),
        };
        let mut out = Vec::new();
        for (index, &pc) in pcs.iter().enumerate().take(end).skip(start) {
            // Assign a `frameId` that records (thread, frame index) so `variables` reads the right
            // thread's frame even after the client switches threads.
            let frame_id = session.frame_refs.len();
            session.frame_refs.push((tid, index));
            // Frame name: the `-g` function name (`compute`), exported symbol name (`tick`),
            // else `func{N}`.
            let fname = session
                .inspector
                .func_name(pc)
                .or_else(|| {
                    (pc.module == 0)
                        .then(|| {
                            session
                                .inspector
                                .exported_func_name(pc.func)
                                .map(str::to_string)
                        })
                        .flatten()
                })
                .unwrap_or_else(|| format!("func{}", pc.func));
            let source = session.inspector.source_loc(pc);
            let disasm_line = if source.is_none()
                && pc.module == 0
                && session.inspector.debug_info(0).is_none()
            {
                session.disasm_func(pc.func).and_then(|d| {
                    d.lines
                        .iter()
                        .find(|&&(b, i, _)| b as usize == pc.block && i as usize == pc.inst)
                        .map(|&(_, _, l)| l)
                })
            } else {
                None
            };
            let mut fields = vec![
                ("id", Json::i(frame_id as i64)),
                ("name", Json::s(format!("#{index} {fname}"))),
                (
                    "line",
                    Json::i(
                        source
                            .as_ref()
                            .map(|s| s.line as i64)
                            .or_else(|| disasm_line.map(|l| l as i64))
                            .unwrap_or(0),
                    ),
                ),
                (
                    "column",
                    Json::i(
                        source
                            .as_ref()
                            .map(|s| s.col as i64)
                            .unwrap_or(if disasm_line.is_some() { 1 } else { 0 }),
                    ),
                ),
            ];
            if let Some(src) = &source {
                let mut src_fields = vec![
                    ("name", Json::s(basename(&src.file))),
                    ("path", Json::s(src.file.clone())),
                ];
                if src.library {
                    // A library's frame (#2341) reads as one: DAP's `subtle` frame over
                    // `deemphasize`d source, which a client collapses or dims.
                    src_fields.push(("presentationHint", Json::s("deemphasize")));
                    fields.push(("presentationHint", Json::s("subtle")));
                }
                fields.push(("source", Json::obj(src_fields)));
            } else if disasm_line.is_some() {
                fields.push((
                    "source",
                    Json::obj(vec![
                        ("name", Json::s(format!("{fname}.temen"))),
                        ("path", Json::s(format!("temen-ir://func/{}", pc.func))),
                        ("sourceReference", Json::i((pc.func as i64) + 1)),
                    ]),
                ));
            }
            out.push(Json::Obj(
                fields
                    .into_iter()
                    .map(|(k, v)| (k.to_string(), v))
                    .collect(),
            ));
        }
        (
            true,
            Json::obj(vec![
                ("stackFrames", Json::Arr(out)),
                ("totalFrames", Json::i(pcs.len() as i64)),
            ]),
            vec![],
        )
    }

    /// Standard DAP `source` request (`#3363`): serve on-demand formatted Temen IR disassembly for
    /// virtual `sourceReference` / `temen-ir://func/{N}` sources of stripped binary modules.
    fn on_source(&mut self, args: Option<&Json>) -> (bool, Json, Vec<Event>) {
        let Some(session) = self.session.as_mut() else {
            return (false, Json::Null, vec![]);
        };
        let Some(func) = parse_disasm_func_ref(args) else {
            return (false, Json::Null, vec![]);
        };
        let Some(disasm) = session.disasm_func(func) else {
            return (false, Json::Null, vec![]);
        };
        (
            true,
            Json::obj(vec![
                ("content", Json::s(disasm.text.clone())),
                ("mimeType", Json::s("text/x-temen")),
            ]),
            vec![],
        )
    }

    fn on_scopes(&mut self, args: Option<&Json>) -> (bool, Json, Vec<Event>) {
        let frame_id = match args.and_then(|a| a.get("frameId")) {
            Some(v) => {
                let Some(id) = v.as_id() else {
                    return (false, Json::Null, vec![]);
                };
                id
            }
            None => 0,
        };
        // A single "Locals" scope per frame; variablesReference = frameId+1 (nonzero ⇒ has children,
        // and `variables` recovers the frame from `frame_refs[ref-1]`). `frame_id` is a `u32`, so
        // `i64::from(frame_id) + 1` can never overflow (`#2921`).
        let scope = Json::obj(vec![
            ("name", Json::s("Locals")),
            ("variablesReference", Json::i(i64::from(frame_id) + 1)),
            ("expensive", Json::Bool(false)),
        ]);
        (
            true,
            Json::obj(vec![("scopes", Json::Arr(vec![scope]))]),
            vec![],
        )
    }

    /// The custom `globals` request: enumerate the module's module-scoped scalar globals
    /// (`func == GLOBAL_SCOPE`, `VarLoc::Fixed`) as `{name, addr, size, value}`, reading each
    /// value from the window and formatting through its structured type when present. This is
    /// the enumeration the shared-state panel needs — DAP `scopes` only exposes per-frame Locals,
    /// so there is otherwise no way to list globals by name. Read-only; the consumer joins these
    /// against the mem model's contested set for last-writer/contested. Fails cleanly with no
    /// debug info. Aggregates (arrays/structs) are skipped — the panel tracks scalar shared state.
    fn on_globals(&mut self) -> (bool, Json, Vec<Event>) {
        let Some(session) = self.session.as_ref() else {
            return (false, Json::Null, vec![]);
        };
        let Some(debug) = session.inspector.debug_info(0) else {
            return (false, Json::Null, vec![]);
        };
        // Snapshot (name, addr, width, type_id) first, then read the window. One entry per name (a
        // global is declared once).
        let mut seen: std::collections::HashSet<String> = std::collections::HashSet::new();
        let mut globals: Vec<(String, u64, usize, Option<TypeId>)> = Vec::new();
        for v in debug
            .vars
            .iter()
            .filter(|v| v.func == temen_ir::GLOBAL_SCOPE)
        {
            // A thread-local (`VarLoc::Tls`) is not shared state — each thread has its own — so the
            // panel does not list it.
            if let VarLoc::Fixed { addr } = v.loc {
                // Scalars only: an aggregate carries a type_id whose TypeDef is Array/Aggregate.
                let is_aggregate = v
                    .type_id
                    .and_then(|t| debug.types.get(t as usize))
                    .is_some_and(|t| {
                        matches!(t, TypeDef::Aggregate { .. } | TypeDef::Array { .. })
                    });
                if is_aggregate || !seen.insert(v.name.clone()) {
                    continue;
                }
                let width = scalar_width(&debug.types, v.type_id, &v.ty);
                globals.push((v.name.clone(), addr, width, v.type_id));
            }
        }
        let mut out = Vec::new();
        for (name, addr, width, type_id) in globals {
            let value = match session.inspector.read_window(addr, width) {
                Ok(bytes) => match type_id {
                    Some(tid) => fmt_scalar(&debug.types, tid, &bytes),
                    None => le_sint(&bytes, width).to_string(),
                },
                Err(_) => "<unreadable>".to_string(),
            };
            out.push(Json::obj(vec![
                ("name", Json::s(name)),
                ("addr", Json::i(addr as i64)),
                ("size", Json::i(width as i64)),
                ("value", Json::s(value)),
            ]));
        }
        (true, Json::obj(vec![("globals", Json::Arr(out))]), vec![])
    }

    fn on_variables(&mut self, args: Option<&Json>) -> (bool, Json, Vec<Event>) {
        let vref = match args.and_then(|a| a.get("variablesReference")) {
            Some(v) => {
                let Some(id) = v.as_id() else {
                    return (false, Json::Null, vec![]);
                };
                i64::from(id)
            }
            None => 0,
        };
        let empty = (
            true,
            Json::obj(vec![("variables", Json::Arr(vec![]))]),
            vec![],
        );
        if self.session.is_none() {
            return (false, Json::Null, vec![]);
        }
        // A reference at/above PLACE_BASE expands a struct/array sub-value; below it is a frame's
        // Locals scope.
        let out = if vref >= PLACE_BASE {
            self.expand_place((vref - PLACE_BASE) as usize)
        } else {
            self.frame_locals(vref)
        };
        match out {
            Some(vars) => (
                true,
                Json::obj(vec![("variables", Json::Arr(vars))]),
                vec![],
            ),
            None => empty,
        }
    }

    /// The Locals of a frame reference (`vref = frameId + 1`): one DAP variable per source local,
    /// with an expandable `variablesReference` for aggregates/arrays (DEBUGGING.md §6).
    fn frame_locals(&mut self, vref: i64) -> Option<Vec<Json>> {
        let session = self.session.as_mut()?;
        let &(tid, frame_idx) = vref
            .checked_sub(1)
            .and_then(|r| session.frame_refs.get(r as usize))?;
        session.inspector.select_task(tid);
        let pc = *session.inspector.frame_pcs().get(frame_idx)?;
        // The frame's module's own §6 info: a child's module has its own (#2239). When a binary
        // module is stripped (no `debug_info`), surface the frame's live SSA registers (`#3363`).
        let module = pc.module;
        let Some(debug) = session.inspector.debug_info(module) else {
            let ssa = session.inspector.frame_ssa_values(frame_idx);
            let out = ssa
                .into_iter()
                .map(|(name, value, ty)| {
                    Json::obj(vec![
                        ("name", Json::s(name)),
                        ("value", Json::s(value)),
                        ("type", Json::s(ty)),
                        ("variablesReference", Json::i(0)),
                    ])
                })
                .collect();
            return Some(out);
        };
        let types = &debug.types;
        // The stopped source line drives lexical-scope resolution of shadowed names (§6).
        let line = session.inspector.source_loc(pc).map(|s| s.line);
        let in_scope = |v: &VarInfo| {
            (v.func == pc.func || v.func == temen_ir::GLOBAL_SCOPE) && scope_covers(v.scope, line)
        };
        // The innermost (largest scope start) in-scope declaration of `name` — the one to show.
        let best_for = |name: &str| {
            debug
                .vars
                .iter()
                .filter(|v| in_scope(v) && v.name == name)
                .max_by_key(|v| v.scope.map_or(0u32, |(s, _)| s))
        };
        // Snapshot the in-scope locals, one per name (a shadowed name shows only its innermost
        // visible declaration).
        let mut seen: std::collections::HashSet<String> = std::collections::HashSet::new();
        let mut vars: Vec<(String, String, VarLoc, Option<TypeId>, bool)> = debug
            .vars
            .iter()
            .filter(|v| in_scope(v))
            .filter_map(|v| {
                if !seen.insert(v.name.clone()) {
                    return None;
                }
                best_for(&v.name).map(|b| {
                    let is_local = b.func == pc.func;
                    (
                        b.name.clone(),
                        b.ty.clone(),
                        b.loc.clone(),
                        b.type_id,
                        is_local,
                    )
                })
            })
            .collect();
        // The frame's **own** locals first, then the module-scoped globals — a stable partition, so
        // declaration order is preserved within each group. Without it the pane's order follows the
        // debug table's, which for a *linked* program starts with the library's globals: a separately
        // compiled libc (temen#1392) put `__pg_std`/`__pg_brk`/… above the user's `i`/`acc`.
        vars.sort_by_key(|v| !v.4);
        let mut out = Vec::new();
        for (name, ty, loc, type_id, _) in vars {
            // A memory-located aggregate/array (`Window`, the wasm `WindowVia`, a global's `Fixed`
            // address, or a thread-local in the focused thread's block) is expandable: name a `Place`
            // at its base address (resolved per pc and thread by the Inspector).
            let is_mem = matches!(
                loc,
                VarLoc::Window { .. }
                    | VarLoc::WindowVia { .. }
                    | VarLoc::Fixed { .. }
                    | VarLoc::Tls { .. }
            );
            if let Some(tid_ref) = type_id.filter(|&t| is_mem && is_expandable(types, t)) {
                if let Some(base) = self.session.as_ref()?.inspector.var_addr(frame_idx, &name) {
                    let summary = self.place_summary(types, base, tid_ref);
                    let vr = self.alloc_place(module, tid, base, tid_ref);
                    out.push(var_json(
                        &name,
                        &summary,
                        &ty,
                        vr,
                        type_info(types, Some(tid_ref)),
                    ));
                    continue;
                }
            }
            // Otherwise a scalar: read it and format through the structured type when present (so a
            // window `double`/pointer reads typed, not as raw bytes), else the raw value.
            let width = scalar_width(types, type_id, &ty);
            let session = self.session.as_ref()?;
            if let Some(val) = session.inspector.read_var(frame_idx, &name, width) {
                // A pointer held in an SSA value is still followable: render its address like a
                // window pointer's and expand it to its pointee through an rvalue place.
                let ptr = match (&val, type_id) {
                    (VarValue::Value(Value::I64(p)), Some(t))
                        if matches!(types.get(t as usize), Some(TypeDef::Pointer { .. })) =>
                    {
                        Some((*p as u64, t))
                    }
                    _ => None,
                };
                if let Some((addr, type_id)) = ptr {
                    let vr = self.push_place(Place {
                        module,
                        tid,
                        addr,
                        type_id,
                        rvalue: true,
                    });
                    out.push(var_json(
                        &name,
                        &format!("0x{addr:x}"),
                        &ty,
                        vr,
                        type_info(types, Some(type_id)),
                    ));
                    continue;
                }
                let rendered = match (&val, type_id) {
                    (VarValue::Bytes(b), Some(tid)) => fmt_scalar(types, tid, b),
                    _ => fmt_var(&val),
                };
                out.push(var_json(
                    &name,
                    &rendered,
                    &ty,
                    0,
                    type_info(types, type_id),
                ));
            }
        }
        Some(out)
    }

    /// The members of an expandable `Place`: a struct's fields or an array's elements, each itself
    /// expandable if aggregate. Reads scalar leaves straight from the thread's window.
    fn expand_place(&mut self, idx: usize) -> Option<Vec<Json>> {
        let session = self.session.as_ref()?;
        let place = session.place_refs.get(idx)?;
        let (module, tid, base, type_id, rvalue) = (
            place.module,
            place.tid,
            place.addr,
            place.type_id,
            place.rvalue,
        );
        let debug = session.inspector.debug_info(module)?;
        let types = &debug.types;
        self.session.as_mut()?.inspector.select_task(tid);

        // Build the (name, addr, type) of each member, then render — reading children below.
        let mut members: Vec<(String, u64, TypeId)> = Vec::new();
        match types.get(type_id as usize)? {
            TypeDef::Aggregate { fields, .. } => {
                for f in fields {
                    members.push((f.name.clone(), base + f.offset as u64, f.ty));
                }
            }
            TypeDef::Array { elem, count, .. } => {
                let stride = type_size(types, *elem) as u64;
                for i in 0..*count as u64 {
                    members.push((format!("[{i}]"), base + i * stride, *elem));
                }
            }
            // A pointer expands to its pointee under a synthetic `*` child (`*p`).
            TypeDef::Pointer { pointee, .. } => {
                let session = self.session.as_ref()?;
                let ptr = if rvalue {
                    Ok(base)
                } else {
                    session
                        .inspector
                        .read_window(base, 8)
                        .map(|b| le_uint(&b, 8))
                };
                match ptr {
                    // A null pointer has no pointee; an unreadable one can't be followed.
                    Ok(0) => return Some(vec![var_json("*", "<null>", "", 0, None)]),
                    Err(_) => return Some(vec![var_json("*", "<unreadable>", "", 0, None)]),
                    Ok(ptr) => members.push(("*".to_string(), ptr, *pointee)),
                }
            }
            _ => return Some(vec![]),
        }

        let mut out = Vec::new();
        for (name, addr, mty) in members {
            let ty_name = type_render_name(types, mty);
            if is_expandable(types, mty) {
                let summary = self.place_summary(types, addr, mty);
                let vr = self.alloc_place(module, tid, addr, mty);
                out.push(var_json(
                    &name,
                    &summary,
                    &ty_name,
                    vr,
                    type_info(types, Some(mty)),
                ));
            } else {
                let size = type_size(types, mty) as usize;
                let session = self.session.as_ref()?;
                let value = match session.inspector.read_window(addr, size) {
                    Ok(bytes) => fmt_scalar(types, mty, &bytes),
                    Err(_) => "<unreadable>".to_string(),
                };
                out.push(var_json(
                    &name,
                    &value,
                    &ty_name,
                    0,
                    type_info(types, Some(mty)),
                ));
            }
        }
        Some(out)
    }

    /// The value summary shown next to an expandable variable of type `type_id` in `types`: a
    /// struct/array uses the static [`type_summary`]; a pointer shows its current address (read
    /// from the window).
    fn place_summary(&self, types: &[TypeDef], addr: u64, type_id: TypeId) -> String {
        if matches!(types.get(type_id as usize), Some(TypeDef::Pointer { .. })) {
            return match self
                .session
                .as_ref()
                .and_then(|s| s.inspector.read_window(addr, 8).ok())
            {
                Some(bytes) => format!("0x{:x}", le_uint(&bytes, 8)),
                None => "<unreadable>".to_string(),
            };
        }
        type_summary(types, type_id)
    }

    /// Record an expandable `Place` of module `module`'s type `type_id` and return its
    /// `variablesReference`.
    fn alloc_place(&mut self, module: u32, tid: u64, addr: u64, type_id: TypeId) -> i64 {
        self.push_place(Place {
            module,
            tid,
            addr,
            type_id,
            rvalue: false,
        })
    }

    fn push_place(&mut self, place: Place) -> i64 {
        let session = self.session.as_mut().expect("session present");
        session.place_refs.push(place);
        PLACE_BASE + (session.place_refs.len() - 1) as i64
    }

    /// The custom `provideStdin` request (W4 blocking stdin): append `arguments.data` to the parked
    /// session's stdin. The client then resumes (`continue`/`next`) and the parked read re-issues
    /// against the new bytes. Fails cleanly when there is no session, no `data`, or the session is
    /// not a blocking-stdin one (`Debuggee::provide_stdin` returns `false`).
    fn on_provide_stdin(&mut self, args: Option<&Json>) -> (bool, Json, Vec<Event>) {
        let Some(session) = self.session.as_mut() else {
            return (false, Json::Null, vec![]);
        };
        let Some(data) = args.and_then(|a| a.get("data")).and_then(|d| d.as_str()) else {
            return (false, Json::Null, vec![]);
        };
        let ok = session.inspector.provide_stdin(data.as_bytes());
        (ok, Json::Null, vec![])
    }

    /// #1366 — the custom `provideCap` request: deliver `arguments.value` (i64) for the
    /// host-completed cap call the session is parked on (`arguments.id` = the `capId` of the
    /// `stopped` event). The client then resumes and execution continues past the call. Fails
    /// cleanly without a session, malformed arguments, or when the session isn't parked on `id`.
    fn on_provide_cap(&mut self, args: Option<&Json>) -> (bool, Json, Vec<Event>) {
        let Some(session) = self.session.as_mut() else {
            return (false, Json::Null, vec![]);
        };
        let id = args.and_then(|a| a.get("id")).and_then(|v| v.as_i64());
        let value = args.and_then(|a| a.get("value")).and_then(|v| v.as_i64());
        let (Some(id), Some(value)) = (id, value) else {
            return (false, Json::Null, vec![]);
        };
        if id < 0 {
            return (false, Json::Null, vec![]);
        }
        let ok = session.inspector.provide_cap(id as u64, value);
        (ok, Json::Null, vec![])
    }

    /// The standard `setVariable` request (slice 8): write an integer value to a named local in
    /// the scope's frame. The write is recorded by the backend and re-applied on every seek
    /// replay, so reverse debugging stays truthful. Fails cleanly on the tree-walker, a non-int
    /// value, or an unresolvable name.
    fn on_set_variable(&mut self, args: Option<&Json>) -> (bool, Json, Vec<Event>) {
        let fail = (false, Json::Null, vec![]);
        let Some(args) = args else { return fail };
        let Some(vref) = args.get("variablesReference").and_then(|v| v.as_id()) else {
            return fail;
        };
        let Some(name) = args.get("name").and_then(|n| n.as_str()).map(String::from) else {
            return fail;
        };
        let Some(value) = args
            .get("value")
            .and_then(|v| v.as_str())
            .and_then(parse_int)
        else {
            return fail;
        };
        // Resolve the scope reference to its (thread, frame), like `variables` does.
        let Some(session) = self.session.as_mut() else {
            return fail;
        };
        let Some(&(tid, frame_idx)) = vref
            .checked_sub(1)
            .and_then(|r| session.frame_refs.get(r as usize))
        else {
            return fail;
        };
        session.inspector.select_task(tid);
        // The var's byte width for a memory-located write, resolved like the Variables pane: the
        // innermost in-scope declaration's scalar width.
        let Some(&pc) = session.inspector.frame_pcs().get(frame_idx) else {
            return fail;
        };
        let line = session.inspector.source_loc(pc).map(|s| s.line);
        let func = pc.func;
        let Some(debug) = session.inspector.debug_info(pc.module) else {
            return fail;
        };
        let Some(var) = debug
            .vars
            .iter()
            .filter(|v| {
                (v.func == func || v.func == temen_ir::GLOBAL_SCOPE)
                    && scope_covers(v.scope, line)
                    && v.name == name
            })
            .max_by_key(|v| v.scope.map_or(0u32, |(s, _)| s))
        else {
            return fail;
        };
        let width = scalar_width(&debug.types, var.type_id, &var.ty);
        let Some(session) = self.session.as_mut() else {
            return fail;
        };
        if !session.inspector.write_var(frame_idx, &name, value, width) {
            return fail;
        }
        (
            true,
            Json::obj(vec![("value", Json::s(value.to_string()))]),
            vec![],
        )
    }

    /// The standard `writeMemory` request (slice 8): base64 `data` at `memoryReference` (a decimal
    /// or `0x` window address) + `offset`. Recorded and replay-applied like `setVariable`.
    fn on_write_memory(&mut self, args: Option<&Json>) -> (bool, Json, Vec<Event>) {
        let fail = (false, Json::Null, vec![]);
        let Some(args) = args else { return fail };
        let Some(addr) = args
            .get("memoryReference")
            .and_then(|v| v.as_str())
            .and_then(parse_int)
        else {
            return fail;
        };
        let offset = args.get("offset").and_then(|v| v.as_i64()).unwrap_or(0);
        let Some(bytes) = args
            .get("data")
            .and_then(|v| v.as_str())
            .and_then(base64_decode)
        else {
            return fail;
        };
        let Some(session) = self.session.as_mut() else {
            return fail;
        };
        let target = (addr as u64).wrapping_add(offset as u64);
        if !session.inspector.write_window(target, &bytes) {
            return fail;
        }
        (
            true,
            Json::obj(vec![("bytesWritten", Json::i(bytes.len() as i64))]),
            vec![],
        )
    }

    /// The standard `readMemory` request (`writeMemory`'s read twin — the memory-panel poll an
    /// interactive embedder drives): `count` bytes at `memoryReference` (decimal or `0x` hex)
    /// + `offset`, base64 in the reply. Fails cleanly on an unreadable range or no session.
    fn on_read_memory(&mut self, args: Option<&Json>) -> (bool, Json, Vec<Event>) {
        let fail = (false, Json::Null, vec![]);
        let Some(args) = args else { return fail };
        let Some(addr) = args
            .get("memoryReference")
            .and_then(|v| v.as_str())
            .and_then(parse_int)
        else {
            return fail;
        };
        let offset = args.get("offset").and_then(|v| v.as_i64()).unwrap_or(0);
        let Some(count) = args
            .get("count")
            .and_then(|v| v.as_i64())
            .and_then(|c| usize::try_from(c).ok())
        else {
            return fail;
        };
        let Some(session) = self.session.as_ref() else {
            return fail;
        };
        let target = (addr as u64).wrapping_add(offset as u64);
        let Ok(bytes) = session.inspector.read_window(target, count) else {
            return fail;
        };
        (
            true,
            Json::obj(vec![
                ("address", Json::s(format!("0x{target:x}"))),
                ("data", Json::s(base64_encode(&bytes))),
            ]),
            vec![],
        )
    }

    /// The custom `seek` request (the history slider's verb): jump the session to time
    /// `arguments.t` — the global scheduler turn multithreaded, the op clock single-threaded,
    /// the same coordinate `reverseContinue` navigates. Forward or backward; replays through the
    /// checkpoint ladder and lands as an ordinary stop (a seek past the end terminates). Replies
    /// with the landed `t`.
    fn on_seek(&mut self, args: Option<&Json>) -> (bool, Json, Vec<Event>) {
        let Some(t) = args
            .and_then(|a| a.get("t"))
            .and_then(|v| v.as_i64())
            .and_then(|t| u64::try_from(t).ok())
        else {
            return (false, Json::Null, vec![]);
        };
        let Some(session) = self.session.as_mut() else {
            return (false, Json::Null, vec![]);
        };
        let stop = session.inspector.seek(t);
        let landed = if session.scheduled {
            session.inspector.turn()
        } else {
            session.inspector.clock()
        };
        let events = self.stop_events(stop);
        (true, Json::obj(vec![("t", Json::i(landed as i64))]), events)
    }

    /// The custom `forceSwitch` request (slice 7): override the schedule's next pick —
    /// `arguments.threadId` names the target DAP thread (task + 1), absent = "switch away" to the
    /// lowest-index other runnable task. The override is recorded at the current turn and survives
    /// `seek` (replays re-apply it). Replies with the resolved `threadId`; fails cleanly when
    /// unsupported (tree-walker, single-vCPU) or the target isn't runnable.
    fn on_force_switch(&mut self, args: Option<&Json>) -> (bool, Json, Vec<Event>) {
        let Some(session) = self.session.as_mut() else {
            return (false, Json::Null, vec![]);
        };
        let target = match args.and_then(|a| a.get("threadId")) {
            Some(v) => {
                let Some(tid) = v.as_id() else {
                    return (false, Json::Null, vec![]);
                };
                Some(tid.saturating_sub(1) as usize)
            }
            None => None,
        };
        let Some(chosen) = session.inspector.force_switch(target) else {
            return (false, Json::Null, vec![]);
        };
        (
            true,
            Json::obj(vec![("threadId", Json::i(chosen as i64 + 1))]),
            vec![],
        )
    }

    /// The custom `schedTrace` request (slice 6): the scheduler trace tape as a JSON array —
    /// turns, parks, wakes with waker→wakee identities, spawns. Fails cleanly when unarmed.
    fn on_sched_trace(&mut self, args: Option<&Json>) -> (bool, Json, Vec<Event>) {
        // `from` (a Temen extension): only the events from that index on, so a client draining the
        // tape as a run goes reads each event once instead of the whole tape every time (#1981).
        let from = args
            .and_then(|a| a.get("from"))
            .and_then(|f| f.as_i64())
            .map_or(0, |f| f.max(0) as usize);
        let Some(tape) = self
            .session
            .as_ref()
            .and_then(|s| s.inspector.sched_trace_json(from))
        else {
            return (false, Json::Null, vec![]);
        };
        (true, tape, vec![])
    }

    /// The custom `memoryMap` request (slice 5): the window's memory-map introspection — geometry,
    /// data segments, explicit-state pages, the powerbox stack/heap regions — as JSON. Fails
    /// cleanly when the backend doesn't expose it (tree-walker) or there is no session.
    fn on_memory_map(&mut self) -> (bool, Json, Vec<Event>) {
        let Some(map) = self.session.as_ref().and_then(|s| s.inspector.memory_map()) else {
            return (false, Json::Null, vec![]);
        };
        (true, map, vec![])
    }

    /// The custom `races` request (#1987): the data races the session's race model has found, as
    /// `{ races: [{ addr, first, second }] }` — the 4-byte word, and for each side `{ thread, turn,
    /// write }` (a DAP thread id, the turn of the access, whether it wrote). Fails cleanly when the
    /// session armed no model (`raceDetect`).
    fn on_races(&mut self) -> (bool, Json, Vec<Event>) {
        let Some(model) = self.session.as_ref().and_then(|s| s.race_model.as_ref()) else {
            return (false, Json::Null, vec![]);
        };
        let side = |r: &races::RaceSide| {
            Json::obj(vec![
                ("thread", Json::i(r.task as i64 + 1)),
                ("turn", Json::i(r.turn as i64)),
                ("write", Json::Bool(r.write)),
            ])
        };
        let list = model
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .races()
            .iter()
            .map(|r| {
                Json::obj(vec![
                    ("addr", Json::i(r.addr as i64)),
                    ("first", side(&r.first)),
                    ("second", side(&r.second)),
                ])
            })
            .collect();
        (true, Json::obj(vec![("races", Json::Arr(list))]), vec![])
    }

    /// The custom `blockedThreads` request (#1986): what each blocked thread waits on —
    /// `{ id, futex, value }` for a `memory.wait` (the word's address and its current 32-bit value,
    /// from which an embedder that knows the guest's sync objects reads their owner) or `{ id, joins }`
    /// for a `thread.join`. Thread ids are DAP thread ids. After a `deadlock` stop, this is the cycle.
    fn on_blocked_threads(&mut self) -> (bool, Json, Vec<Event>) {
        let Some(s) = self.session.as_ref() else {
            return (false, Json::Null, vec![]);
        };
        let threads = s
            .inspector
            .blocked_on()
            .into_iter()
            .map(|(t, on)| {
                let id = ("id", Json::i(t as i64 + 1));
                match on {
                    BlockedOn::Futex(addr) => {
                        let value = s
                            .inspector
                            .read_window(addr, 4)
                            .ok()
                            .and_then(|b| b.try_into().ok())
                            .map_or(Json::Null, |b| Json::i(i64::from(u32::from_le_bytes(b))));
                        Json::obj(vec![id, ("futex", Json::i(addr as i64)), ("value", value)])
                    }
                    BlockedOn::Join(child) => {
                        Json::obj(vec![id, ("joins", Json::i(child as i64 + 1))])
                    }
                }
            })
            .collect();
        (
            true,
            Json::obj(vec![("threads", Json::Arr(threads))]),
            vec![],
        )
    }

    /// The custom `fsImage` request: the program's `vm_fs` files, as base64 of a Temen fs-image blob —
    /// the format the `fsImage` launch argument seeds from. It rewinds with the program, so a step back
    /// past a file's creation removes it. Fails cleanly with no session.
    fn on_fs_image(&mut self) -> (bool, Json, Vec<Event>) {
        let Some(s) = self.session.as_ref() else {
            return (false, Json::Null, vec![]);
        };
        let image = base64_encode(&s.inspector.fs_image());
        (true, Json::obj(vec![("image", Json::s(image))]), vec![])
    }

    /// Custom `temen/freezeArtifact` request (`#3344`, `#3363`): non-destructively export the live
    /// debug session as canonical `v61` artifact wire bytes (base64 `data` + `byteLength`) so a
    /// native Cranelift or browser `CoopPump` / `DomainSession` runner can thaw and resume at full
    /// speed. Pass `idle: true` to export an idle boundary artifact for `DomainSession::from_artifact`.
    fn on_freeze_artifact(&mut self, args: Option<&Json>) -> (bool, Json, Vec<Event>) {
        let idle = args
            .and_then(|a| a.get("idle"))
            .and_then(|v| v.as_bool())
            .unwrap_or(false);
        let Some(bytes) = self.freeze_artifact_bytes(idle) else {
            return (false, Json::Null, vec![]);
        };
        let len = bytes.len() as i64;
        let data = base64_encode(&bytes);
        (
            true,
            Json::obj(vec![("data", Json::s(data)), ("byteLength", Json::i(len))]),
            vec![],
        )
    }

    /// Custom `temen/domainTree` request (`#3407`, `#3409`): return the live point-in-time
    /// `DomainTreeReport` (`version: 1`) across root and all child domains, including grants,
    /// exported offers, pipe taps, shared regions, offer call counts, budgets, counters, and the
    /// current seekable `turn` coordinate for time-travel scrubbing.
    fn on_domain_tree(&self) -> (bool, Json, Vec<Event>) {
        let Some(s) = self.session.as_ref() else {
            return (false, Json::Null, vec![]);
        };
        let Some(raw) = s.inspector.domain_tree_json() else {
            return (false, Json::Null, vec![]);
        };
        let pos = if s.scheduled {
            s.inspector.turn()
        } else {
            s.inspector.clock()
        };
        match json::parse(&raw) {
            Some(Json::Obj(mut fields)) => {
                fields.push(("turn".to_string(), Json::i(pos as i64)));
                (true, Json::Obj(fields), vec![])
            }
            Some(val) => (true, val, vec![]),
            None => (false, Json::Null, vec![]),
        }
    }

    /// The custom `memModelStats` request (slice 4): the armed memory model's counters + line-state
    /// grids, as JSON. Fails cleanly when the session has no model.
    fn on_mem_model_stats(&mut self) -> (bool, Json, Vec<Event>) {
        let Some(model) = self.session.as_ref().and_then(|s| s.mem_model.as_ref()) else {
            return (false, Json::Null, vec![]);
        };
        let body = model.lock().unwrap_or_else(|e| e.into_inner()).stats_json();
        (true, body, vec![])
    }

    fn on_continue(&mut self, args: Option<&Json>) -> (bool, Json, Vec<Event>) {
        // `budget` (a Temen extension): run at most this many turns, then stop with reason `pause` —
        // so a single-threaded embedder can run a long program in slices, streaming its output and
        // honoring a Pause between them, where one `continue` would otherwise run to the end.
        let budget = args
            .and_then(|a| a.get("budget"))
            .and_then(|b| b.as_i64())
            .map(|b| b.max(1) as u64);
        let until = match self.session.as_ref() {
            Some(s) => budget.map(|b| s.inspector.turn().saturating_add(b)),
            None => return (false, Json::Null, vec![]),
        };
        let stop = self.run_with_conditions(until);
        (
            true,
            Json::obj(vec![("allThreadsContinued", Json::Bool(true))]),
            self.stop_events(stop),
        )
    }

    /// Resume until a stop, transparently skipping conditional breakpoints whose condition is false
    /// (DEBUGGING.md W5) — so `continue` lands only on breakpoints that actually fire.
    ///
    /// `until` bounds the run at that turn (a `pause` stop), for a budgeted `continue`.
    fn run_with_conditions(&mut self, until: Option<u64>) -> Stop {
        loop {
            let stop = match (self.session.as_mut(), until) {
                (Some(s), Some(t)) => s.inspector.run_until_turn(t),
                (Some(s), None) => s.inspector.run_until_stop(),
                (None, _) => return Stop::Blocked,
            };
            match stop {
                Stop::Break {
                    reason: StopReason::Breakpoint,
                    pc,
                } if !self.condition_holds(pc) => continue, // condition false: keep going
                other => return other,
            }
        }
    }

    /// Whether a stop at `pc` should surface (delegates to [`Session::condition_holds`]).
    fn condition_holds(&self, pc: IrPc) -> bool {
        self.session.as_ref().is_none_or(|s| s.condition_holds(pc))
    }

    fn on_step(&mut self, kind: StepKind, args: Option<&Json>) -> (bool, Json, Vec<Event>) {
        // `stepIn` descends into calls (single op); `next` runs over them; `stepOut` runs to return.
        // With debug info, `next`/`stepIn` step a whole *source line* (op-stepping until the frame's
        // line changes) so the editor advances a line at a time, not an op at a time; `stepOut`
        // already lands in the caller. Without debug info, all three stay op-level (IR debugging).
        //
        // The step drives the thread `threadId` names (#1942) and reads that thread's lines. Without
        // one, the thread that stopped (a `stackTrace` of another thread must not redirect it). The
        // other threads keep running meanwhile, as the DAP spec has them do, unless `singleThread`
        // freezes them — a split view stepping one thread at a time.
        let thread = match args.and_then(|a| a.get("threadId")) {
            Some(v) => {
                let Some(t) = v.as_id() else {
                    return (false, Json::Null, vec![]);
                };
                Some(u64::from(t.max(1) - 1))
            }
            None => None,
        };
        let single_thread = args
            .and_then(|a| a.get("singleThread"))
            .and_then(|v| v.as_bool())
            .unwrap_or(false);
        let has_debug = match self.session.as_mut() {
            Some(s) => {
                if let Some(t) = thread.or_else(|| s.inspector.stopped_task()) {
                    s.inspector.select_task(t);
                }
                s.inspector.set_single_thread(single_thread);
                s.inspector.debug_info(0).is_some()
            }
            None => return (false, Json::Null, vec![]),
        };
        let stop = match kind {
            StepKind::Out => {
                let stop = self.session.as_mut().unwrap().inspector.step_out();
                // Under `justMyCode`, a step out into a library's code (a callback returning to
                // `qsort`) goes on as a `next` from there would: out of it, to the program's code.
                if is_step(&stop) && self.step_position().1 {
                    self.step_source_line(StepKind::Over)
                } else {
                    stop
                }
            }
            StepKind::In | StepKind::Over if has_debug => self.step_source_line(kind),
            StepKind::In => self.session.as_mut().unwrap().inspector.step(),
            StepKind::Over => self.session.as_mut().unwrap().inspector.step_over(),
        };
        (true, Json::Null, self.stop_events(stop))
    }

    /// Under `justMyCode`, `stopOnEntry` stops on the program's own first line (#2341), as a C
    /// debugger stops at `main` rather than at `_start`'s first op: a step in from the first op, which
    /// passes the startup code (it has no source) and any library's initialisation (its code has no
    /// line). A breakpoint, a fault or the end of the run on the way reports as itself.
    fn enter_program(&mut self) -> Vec<Event> {
        let stop = self.step_source_line(StepKind::In);
        if is_step(&stop) {
            let mut events = self.output_events();
            events.push(stopped_event("entry", self.stopped_thread_id()));
            return events;
        }
        self.stop_events(stop)
    }

    /// Op-step (in / over) until the focused frame's *source line* changes — so DAP `next`/`stepIn`
    /// advance one source line, not one IR op (DEBUGGING.md W5). Stops early on a breakpoint, a
    /// finish, or a generous op cap (defensive against unmapped code). Skips ops with no source line
    /// and ops still on the starting line. Under `justMyCode` a library's code has no line either
    /// ([`step_position`](Self::step_position)): `stepIn` op-steps through it, so a callback it makes
    /// into the program still stops, and `next` leaves it with a step out rather than op-stepping it.
    fn step_source_line(&mut self, kind: StepKind) -> Stop {
        const CAP: usize = 1_000_000;
        let (start, mut in_library) = self.step_position();
        let mut last = Stop::Blocked;
        for _ in 0..CAP {
            last = match self.session.as_mut() {
                Some(s) => match kind {
                    StepKind::In => s.inspector.step(),
                    _ if in_library => s.inspector.step_out(),
                    _ => s.inspector.step_over(),
                },
                None => return Stop::Blocked,
            };
            if !is_step(&last) {
                return last; // a real breakpoint, finish, or block preempts the line-step
            }
            let now;
            (now, in_library) = self.step_position();
            if now.is_some() && now != start {
                return last; // reached a different source line
            }
            // else: same line or an unmapped op — keep stepping
        }
        last
    }

    /// Where a line step finds the focused thread's innermost frame: the `(file, line)` it can stop
    /// on, if any, and whether the frame runs a library's code that `justMyCode` passes. Line 0 is
    /// not a line: the compiler gives it to ops that belong to none (the code around a call), so a
    /// line step passes them like any unmapped op instead of stopping there. Under `justMyCode` a
    /// library's code has no line either (#2341).
    fn step_position(&self) -> (Option<(String, u32)>, bool) {
        let Some(session) = self.session.as_ref() else {
            return (None, false);
        };
        let Some(src) = session
            .inspector
            .frame_pcs()
            .first()
            .and_then(|pc| session.inspector.source_loc(*pc))
        else {
            return (None, false);
        };
        let library = session.config.just_my_code && src.library;
        let line = (src.line != 0 && !library).then_some((src.file, src.line));
        (line, library)
    }

    fn on_step_back(&mut self, args: Option<&Json>) -> (bool, Json, Vec<Event>) {
        // Reverse step (DEBUGGING.md W1). With debug info it is the reverse of `next`: one *source
        // line* back, landing where a forward `next` would have stopped. `granularity: "instruction"`
        // (the DAP `SteppingGranularity`), or no debug info, keeps the single op: `Inspector::step_back`
        // re-executes to one unit of logical time earlier. At the start it stays put. Lands as a `step`
        // stop. Fails cleanly on a backend without reverse.
        let by_op = args
            .and_then(|a| a.get("granularity"))
            .and_then(|g| g.as_str())
            == Some("instruction");
        let stop = match self.session.as_mut() {
            Some(s) if s.inspector.supports_reverse() => {
                if by_op || s.inspector.debug_info(0).is_none() {
                    s.inspector.step_back()
                } else {
                    self.step_back_source_line()
                }
            }
            _ => return (false, Json::Null, vec![]),
        };
        (true, Json::Null, self.stop_events(stop))
    }

    /// One source line back — the reverse of [`step_source_line`](Self::step_source_line)'s `next`.
    /// Computed in a single backward scan of `stoppable_history` and executed with one
    /// checkpoint-ladder `seek` (`#3337`).
    fn step_back_source_line(&mut self) -> Stop {
        let session = self.session.as_mut().unwrap();
        let jmc = session.config.just_my_code;
        session.inspector.step_back_source_line(jmc)
    }

    fn on_reverse_continue(&mut self) -> (bool, Json, Vec<Event>) {
        // Run *backward* to the previous breakpoint, else to the start (DEBUGGING.md W1). Found by
        // re-executing from time 0 and remembering the last stop strictly before the current time,
        // then seeking there. (Single-threaded DAP uses the op `clock`; multithreaded would use the
        // global `turn`.)
        let Some(session) = self.session.as_mut() else {
            return (false, Json::Null, vec![]);
        };
        if !session.inspector.supports_reverse() {
            return (false, Json::Null, vec![]); // forward-only backend (bytecode)
        }
        session.frame_refs.clear();
        session.place_refs.clear();
        // The time-travel coordinate: the global scheduler `turn` when multithreaded, the op `clock`
        // single-threaded.
        let scheduled = session.scheduled;
        let pos = |i: &dyn Debuggee| if scheduled { i.turn() } else { i.clock() };
        let target = pos(&session.inspector);
        session.inspector.seek(0);
        let mut prev: Option<(u64, Option<u64>)> = None;
        while let Stop::Break { reason, pc } = session.inspector.run_until_stop() {
            let t = pos(&session.inspector);
            if t >= target {
                break; // reached (or passed) where we started
            }
            // Honor conditional breakpoints, like forward `continue`: a breakpoint whose condition is
            // false is not a real stop, so don't treat it as the previous breakpoint. Other stop
            // reasons (watchpoints, call.cap) always count.
            let fires = !matches!(reason, StopReason::Breakpoint) || session.condition_holds(pc);
            if fires {
                prev = Some((t, session.inspector.stopped_task()));
            }
        }
        let (landed, landed_task, reason) = match prev {
            Some((t, task)) => (t, task, "breakpoint"),
            None => (0, None, "entry"), // no earlier breakpoint: rewound to the start
        };
        session.inspector.seek(landed);
        if let Some(task) = landed_task {
            let _ = session.inspector.select_task(task);
        }
        let tid = session
            .inspector
            .stopped_task()
            .map(|t| t as i64 + 1)
            .unwrap_or(1);
        // Flush the (rewound) powerbox output before the stop, so the client sees the captured stdout as
        // it stood at this earlier point (the reverse search left the run rebuilt at `landed`).
        let mut events = self.output_events();
        events.push(stopped_event(reason, tid));
        (true, Json::Null, events)
    }

    fn on_evaluate(&mut self, args: Option<&Json>) -> (bool, Json, Vec<Event>) {
        // Watch / hover / REPL / breakpoint-condition expression. A bare known variable keeps its
        // rich form (declared type + formatted value); anything else is a C expression over the
        // frame's source variables — including member / index / arrow access (`a.b`, `arr[i]`,
        // `p->x`) walked over the §6 structured types via an `EvalEnv` resolver. Failure ⇒
        // `success:false`.
        let fail = (false, Json::Null, vec![]);
        let expr = args
            .and_then(|a| a.get("expression"))
            .and_then(|e| e.as_str())
            .unwrap_or("")
            .trim()
            .to_string();
        let Some(frame_id) = args.and_then(|a| a.get("frameId")).and_then(|v| v.as_id()) else {
            return fail; // no frame context to resolve names in
        };
        let Some(session) = self.session.as_mut() else {
            return fail;
        };
        let Some(&(tid, frame_idx)) = session.frame_refs.get(frame_id as usize) else {
            return fail;
        };
        session.inspector.select_task(tid); // focus the requested thread, then read it immutably
        let session = self.session.as_ref().unwrap();
        let Some(pc) = session.inspector.frame_pcs().get(frame_idx).copied() else {
            return fail;
        };
        let func = pc.func;
        // The frame's module's own §6 info: a child's module has its own (#2239).
        let debug = session.inspector.debug_info(pc.module);

        // A bare known variable: return its declared type + formatted value (richer than a raw i64).
        let bare = debug.as_deref().and_then(|d| {
            d.vars
                .iter()
                .find(|v| (v.func == func || v.func == temen_ir::GLOBAL_SCOPE) && v.name == expr)
                .map(|v| (d, v))
        });
        if let Some((debug, var)) = bare {
            let width = scalar_width(&debug.types, var.type_id, &var.ty);
            if let Some(val) = session.inspector.read_var(frame_idx, &expr, width) {
                // Format window bytes through the structured type (so a `double` reads as 2.5, a
                // pointer as 0x…), falling back to the raw integer/value rendering otherwise.
                let rendered = match (&val, var.type_id) {
                    (VarValue::Bytes(b), Some(tid)) => fmt_scalar(&debug.types, tid, b),
                    _ => fmt_var(&val),
                };
                let info = type_info(&debug.types, var.type_id);
                return (true, eval_json(rendered, var.ty.clone(), info), vec![]);
            }
        }

        // Otherwise evaluate as a C expression (arithmetic + member/index/arrow) over the frame's
        // variables, walking the structured types through the window.
        let (types, vars) = match debug.as_deref() {
            Some(d) => (d.types.as_slice(), d.vars.as_slice()),
            None => (&[][..], &[][..]),
        };
        let mut env = EvalEnv {
            inspector: &session.inspector,
            types,
            vars,
            frame_idx,
            func,
        };
        let (result, ty, type_id) = match expr::eval(&expr, &mut env) {
            Some(expr::Value::Int(n)) => (n.to_string(), String::new(), None),
            Some(expr::Value::Float(x)) => (x.to_string(), String::new(), None),
            // A bare pointer rvalue renders as its address value (navigate it with `->`/`[]`/`*`).
            Some(expr::Value::Ptr { addr, .. }) => (addr.to_string(), String::new(), None),
            Some(expr::Value::Place { addr, type_id }) => {
                if matches!(
                    types.get(type_id as usize),
                    Some(TypeDef::Aggregate { .. } | TypeDef::Array { .. })
                ) {
                    // An aggregate result renders as a summary (expandable-from-evaluate is a TODO).
                    (
                        type_summary(types, type_id),
                        type_render_name(types, type_id),
                        Some(type_id),
                    )
                } else {
                    let size = type_size(types, type_id) as usize;
                    match session.inspector.read_window(addr, size) {
                        Ok(bytes) => (
                            fmt_scalar(types, type_id, &bytes),
                            type_render_name(types, type_id),
                            Some(type_id),
                        ),
                        Err(_) => return fail,
                    }
                }
            }
            None => return fail,
        };
        (
            true,
            eval_json(result, ty, type_info(types, type_id)),
            vec![],
        )
    }

    fn on_disconnect(&mut self) -> (bool, Json, Vec<Event>) {
        self.disconnected = true;
        self.session = None;
        (true, Json::Null, vec![])
    }

    /// Map a resume's outcome to the DAP event(s) that follow the response. The previous stop's
    /// frame references are now stale, so clear them; the next `stackTrace` assigns fresh ones. Any new
    /// powerbox stdout is flushed as an `output` event first, so the client sees the guest's output
    /// before the stop/terminate.
    fn stop_events(&mut self, stop: Stop) -> Vec<Event> {
        if let Some(s) = self.session.as_mut() {
            s.frame_refs.clear();
            s.place_refs.clear();
        }
        let mut events = self.output_events();
        let tid = self.stopped_thread_id();
        match stop {
            Stop::Break { reason, .. } => {
                // #1366 slice (c): a declared-cap park carries the request for the client.
                let request = if matches!(reason, StopReason::CapPark { .. }) {
                    self.session
                        .as_ref()
                        .and_then(|s| s.inspector.cap_park_request())
                } else {
                    None
                };
                events.push(break_event(reason, tid, request));
            }
            Stop::Finished(result) => {
                if let Some(s) = self.session.as_mut() {
                    s.terminated = true;
                }
                // Standard DAP: an `exited` event carrying the guest's exit code precedes
                // `terminated`, so a client can show "exited with N". The on-ramp powerbox turns
                // `main`'s return into an `exit` capability call (`Trap::Exit(code)`); a deny-all
                // compute session instead finishes with returned values, whose first scalar is the
                // result.
                //
                // A non-`Exit` trap is an *involuntary* crash — the SIGSEGV/SIGILL channel, not a
                // chosen exit code — so `exitCode` alone (which collapses every such trap to `1`)
                // cannot tell it from a clean `exit(1)`. #1190: tag the trap kind, and for a
                // `MemoryFault` the faulting guest address, so a client can report a segfault (and
                // where) the way a native shell distinguishes "killed by signal" from a normal exit.
                // Both are optional/additive — a clean exit carries neither field.
                let mut body = vec![("exitCode", Json::i(exit_code_of(&result) as i64))];
                if let Err(trap) = &result {
                    body.push(("trap", Json::s(trap.name())));
                    if matches!(trap, Trap::MemoryFault) {
                        if let Some(addr) =
                            self.session.as_ref().and_then(|s| s.inspector.fault_addr())
                        {
                            body.push(("faultAddr", Json::i(addr as i64)));
                        }
                    }
                }
                events.push(("exited", Json::obj(body)));
                events.push(("terminated", Json::obj(vec![])));
            }
            // No thread can run (#1986): its own reason, not a `pause` — a client running in
            // budgeted slices would otherwise take it for a spent budget and resume forever.
            // `blockedThreads` says what each thread waits on.
            Stop::Blocked => events.push(stopped_event("deadlock", tid)),
        }
        events
    }

    /// DAP `output` events carrying the guest's captured stdout and stderr, each when a powerbox
    /// session's stream has **changed** since the last stop (category `stdout` / `stderr`). An event
    /// carries the stream's *full* current text — on a reverse `seek` the output shrinks, so the client
    /// **replaces** its view rather than appending. None when there is no powerbox output, or it is
    /// unchanged (a compute-only / deny-all session never emits one).
    fn output_events(&mut self) -> Vec<Event> {
        let Some(s) = self.session.as_mut() else {
            return vec![];
        };
        let mut events = Vec::new();
        for (category, text, shown) in [
            ("stdout", s.inspector.stdout(), &mut s.stdout_shown),
            ("stderr", s.inspector.stderr(), &mut s.stderr_shown),
        ] {
            if text.len() == *shown {
                continue;
            }
            *shown = text.len();
            events.push((
                "output",
                Json::obj(vec![
                    ("category", Json::s(category)),
                    (
                        "output",
                        Json::s(String::from_utf8_lossy(&text).into_owned()),
                    ),
                ]),
            ));
        }
        events
    }

    /// The DAP thread id of the stopped thread (vCPU id + 1); `1` in single-threaded mode.
    fn stopped_thread_id(&self) -> i64 {
        self.session
            .as_ref()
            .and_then(|s| s.inspector.stopped_task())
            .map(|t| t as i64 + 1)
            .unwrap_or(1)
    }
}

/// The exit code a finished run reports to the DAP `exited` event. A powerbox guest ends via the
/// `exit` capability (`Trap::Exit(code)`) — the usual case, carrying `main`'s return. A compute
/// session returns values directly; its first scalar is the result (truncated to i32, like a
/// process exit status). Any other trap is a non-zero abnormal exit (1), mirroring a process
/// killed by a fault.
fn exit_code_of(result: &Result<Vec<Value>, Trap>) -> i32 {
    match result {
        Ok(vals) => match vals.first() {
            Some(Value::I32(n)) => *n,
            Some(Value::I64(n)) => *n as i32,
            _ => 0,
        },
        Err(Trap::Exit(code)) => *code,
        Err(_) => 1,
    }
}

/// A `stopped` event for `thread_id`.
/// A `stopped` event for an engine break: the DAP reason plus, for a #1366 host-completed cap park,
/// the completion id (`capId`) the client answers with `provideCap`.
fn break_event(
    reason: StopReason,
    thread_id: i64,
    request: Option<(String, u32, Vec<i64>)>,
) -> Event {
    let cap_id = if let StopReason::CapPark { id } = &reason {
        Some(*id)
    } else {
        None
    };
    let mut body = vec![
        ("reason", Json::s(dap_reason(reason))),
        ("threadId", Json::i(thread_id)),
        ("allThreadsStopped", Json::Bool(true)),
    ];
    if let Some(id) = cap_id {
        body.push(("capId", Json::i(id as i64)));
    }
    if let Some((name, op, args)) = request {
        body.push(("capName", Json::s(&name)));
        body.push(("op", Json::i(i64::from(op))));
        body.push(("args", Json::Arr(args.into_iter().map(Json::i).collect())));
    }
    ("stopped", Json::obj(body))
}

fn stopped_event(reason: &'static str, thread_id: i64) -> Event {
    (
        "stopped",
        Json::obj(vec![
            ("reason", Json::s(reason)),
            ("threadId", Json::i(thread_id)),
            ("allThreadsStopped", Json::Bool(true)),
        ]),
    )
}

/// Parse a `dataBreakpointInfo` `dataId` (`"addr:len"`, both decimal) back into the window range to
/// watch. `None` on any malformed id (an old/foreign id ⇒ the breakpoint reports unverified).
fn parse_data_id(s: &str) -> Option<(u64, u64)> {
    let (addr, len) = s.split_once(':')?;
    Some((addr.parse().ok()?, len.parse().ok()?))
}

/// Parse a **value**-watch `dataId` (`"val:<frame_idx>:<name>"`, #1229) into the frame level and
/// variable name to arm via `set_value_watchpoint`. `None` on any malformed id (a C identifier never
/// contains `:`, so the name is the whole remainder).
fn parse_value_data_id(s: &str) -> Option<(usize, &str)> {
    let (frame, name) = s.strip_prefix("val:")?.split_once(':')?;
    Some((frame.parse().ok()?, name))
}

/// Parse a decimal or `0x`-hex integer (the `setVariable` value / `writeMemory` address forms).
fn parse_int(s: &str) -> Option<i64> {
    let t = s.trim();
    if let Some(h) = t.strip_prefix("0x").or_else(|| t.strip_prefix("0X")) {
        return i64::from_str_radix(h, 16).ok();
    }
    t.parse::<i64>().ok()
}

/// Minimal RFC 4648 base64 decoder (the DAP `writeMemory` payload encoding) — standard alphabet,
/// `=` padding, no line breaks. `None` on any malformed input.
/// Minimal RFC 4648 base64 encoder (the `readMemory` payload encoding) — standard alphabet, padded.
fn base64_encode(bytes: &[u8]) -> String {
    const ALPHABET: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for chunk in bytes.chunks(3) {
        let acc = (chunk[0] as u32) << 16
            | (chunk.get(1).copied().unwrap_or(0) as u32) << 8
            | chunk.get(2).copied().unwrap_or(0) as u32;
        for i in 0..4 {
            if i <= chunk.len() {
                out.push(ALPHABET[(acc >> (18 - 6 * i)) as usize & 63] as char);
            } else {
                out.push('=');
            }
        }
    }
    out
}

fn base64_decode(s: &str) -> Option<Vec<u8>> {
    let val = |c: u8| -> Option<u32> {
        Some(match c {
            b'A'..=b'Z' => (c - b'A') as u32,
            b'a'..=b'z' => (c - b'a' + 26) as u32,
            b'0'..=b'9' => (c - b'0' + 52) as u32,
            b'+' => 62,
            b'/' => 63,
            _ => return None,
        })
    };
    let raw: &[u8] = s.trim().as_bytes();
    if !raw.len().is_multiple_of(4) {
        return None;
    }
    let mut out = Vec::with_capacity(raw.len() / 4 * 3);
    for chunk in raw.chunks(4) {
        let pad = chunk.iter().filter(|&&c| c == b'=').count();
        if pad > 2 || chunk[..4 - pad].contains(&b'=') {
            return None;
        }
        let mut acc: u32 = 0;
        for &c in &chunk[..4 - pad] {
            acc = (acc << 6) | val(c)?;
        }
        acc <<= 6 * pad as u32;
        let bytes = acc.to_be_bytes();
        out.extend_from_slice(&bytes[1..4 - pad]);
    }
    Some(out)
}

fn dap_reason(r: StopReason) -> &'static str {
    match r {
        StopReason::Breakpoint => "breakpoint",
        StopReason::Step => "step",
        StopReason::Watchpoint { .. } => "data breakpoint",
        // W4 blocking stdin: parked at a `read` awaiting input — the client shows an input prompt
        // and resumes after `provideStdin`.
        StopReason::StdinPark => "stdin",
        StopReason::CapPark { .. } => "cap",
        StopReason::Pause => "pause",
    }
}

fn basename(path: &str) -> &str {
    path.rsplit(['/', '\\']).next().unwrap_or(path)
}

/// The byte width to read for a window-resident scalar. Prefers the **structured type's** size
/// (`TypeDef.size`) — frontend-neutral: any producer that emits a `TypeRef` gets the exact width,
/// no type-name spelling involved. Falls back to the C-name heuristic ([`ty_width`]) only when the
/// variable carries no structured type (or a zero-size one), e.g. hand-written / name-only debug
/// info. Ignored for promoted (SSA) variables, whose value comes from the frame value table.
fn scalar_width(types: &[TypeDef], type_id: Option<TypeId>, ty_name: &str) -> usize {
    match type_id.map(|t| type_size(types, t)) {
        Some(n) if n > 0 => n as usize,
        _ => ty_width(ty_name),
    }
}

/// Whether a variable's lexical `scope` (a `(start_line, end_line)` source-line range, or `None` for
/// function-wide) covers `line` — the §6 shadowing filter for the Variables pane. An absent line
/// (no source mapping at the pc) covers everything (the function-wide back-compat behavior).
fn scope_covers(scope: Option<(u32, u32)>, line: Option<u32>) -> bool {
    match (scope, line) {
        (None, _) | (_, None) => true,
        (Some((s, e)), Some(l)) => s <= l && l <= e,
    }
}

/// Best-effort byte width inferred from a C type *name* — the **fallback** [`scalar_width`] uses
/// only when a variable carries no structured `TypeRef`. The structured path is preferred and is
/// frontend-neutral; this heuristic exists for name-only / legacy debug info and is the one piece
/// of C-specific knowledge left in the consumer.
fn ty_width(ty: &str) -> usize {
    match ty {
        "_Bool" | "bool" | "char" | "signed char" | "unsigned char" => 1,
        "short" | "unsigned short" => 2,
        "int" | "unsigned int" | "unsigned" | "float" => 4,
        _ => 8, // long, long long, pointers, double, long double
    }
}

fn fmt_var(v: &VarValue) -> String {
    match v {
        VarValue::Value(Value::I32(n)) => n.to_string(),
        VarValue::Value(Value::I64(n)) => n.to_string(),
        VarValue::Value(Value::F32(x)) => x.to_string(),
        VarValue::Value(Value::F64(x)) => x.to_string(),
        VarValue::Value(_) => "<value>".to_string(),
        VarValue::Bytes(b) => {
            if b.len() <= 8 {
                let mut x = 0u64;
                for (i, &byte) in b.iter().enumerate() {
                    x |= (byte as u64) << (8 * i);
                }
                x.to_string()
            } else {
                b.iter().map(|byte| format!("{byte:02x}")).collect()
            }
        }
    }
}

/// A source variable's value as an `i64`, for the expression evaluator: scalars directly, a window
/// byte range as a little-endian integer, a float truncated. `None` for a non-integral value.
fn var_to_i64(v: &VarValue) -> Option<i64> {
    Some(match v {
        VarValue::Value(Value::I32(n)) => *n as i64,
        VarValue::Value(Value::I64(n)) => *n,
        VarValue::Value(Value::F32(x)) => *x as i64,
        VarValue::Value(Value::F64(x)) => *x as i64,
        VarValue::Value(_) => return None,
        VarValue::Bytes(b) => {
            let mut x = 0u64;
            for (i, &byte) in b.iter().take(8).enumerate() {
                x |= (byte as u64) << (8 * i);
            }
            x as i64
        }
    })
}

/// Whether `stop` is a step's own: it ran its course, with no breakpoint, fault or finish on the way.
fn is_step(stop: &Stop) -> bool {
    matches!(
        stop,
        Stop::Break {
            reason: StopReason::Step,
            ..
        }
    )
}

/// Build a DAP `variables` entry. `vref` is `0` for a leaf scalar, or an expandable reference;
/// `info` is the value's [`type_info`], when its type is structured.
fn var_json(name: &str, value: &str, ty: &str, vref: i64, info: Option<Json>) -> Json {
    let mut fields = vec![
        ("name", Json::s(name.to_string())),
        ("value", Json::s(value.to_string())),
        ("type", Json::s(ty.to_string())),
        ("variablesReference", Json::i(vref)),
    ];
    if let Some(info) = info {
        fields.push(("typeInfo", info));
    }
    Json::obj(fields)
}

/// Build a DAP `evaluate` body: `result`, of type `ty`, with `info` as in [`var_json`].
fn eval_json(result: String, ty: String, info: Option<Json>) -> Json {
    let mut fields = vec![
        ("result", Json::s(result)),
        ("type", Json::s(ty)),
        ("variablesReference", Json::i(0)),
    ];
    if let Some(info) = info {
        fields.push(("typeInfo", info));
    }
    Json::obj(fields)
}

/// The structured shape of type `id` (#2341), for a client to render a value by without parsing its
/// render name (`char *` is a C spelling): its `name`, `kind` (`scalar`, `pointer`, `array`,
/// `aggregate` — a struct or a union — or `opaque`) and `size`; a scalar's `encoding` (`signed`,
/// `unsigned`, `float`, `bool`); an array's `count`; and as `target`, the same summary of a
/// pointer's pointee or an array's element, one level down. `None` with no structured type.
fn type_info(types: &[TypeDef], id: Option<TypeId>) -> Option<Json> {
    fn summary(types: &[TypeDef], id: TypeId, outer: bool) -> Option<Json> {
        let mut fields = vec![("name", Json::s(type_render_name(types, id)))];
        let (kind, target) = match types.get(id as usize)? {
            TypeDef::Base { encoding, .. } => {
                let encoding = match encoding {
                    Encoding::Signed => "signed",
                    Encoding::Unsigned => "unsigned",
                    Encoding::Float => "float",
                    Encoding::Bool => "bool",
                };
                fields.push(("encoding", Json::s(encoding)));
                ("scalar", None)
            }
            TypeDef::Pointer { pointee, .. } => ("pointer", Some(*pointee)),
            TypeDef::Array { elem, count, .. } => {
                fields.push(("count", Json::i(*count as i64)));
                ("array", Some(*elem))
            }
            TypeDef::Aggregate { .. } => ("aggregate", None),
            TypeDef::Opaque { .. } => ("opaque", None),
        };
        fields.push(("kind", Json::s(kind)));
        fields.push(("size", Json::i(type_size(types, id) as i64)));
        // One level down only: a struct that points at itself would otherwise never end.
        if let Some(target) = target
            .filter(|_| outer)
            .and_then(|t| summary(types, t, false))
        {
            fields.push(("target", target));
        }
        Some(Json::obj(fields))
    }
    summary(types, id?, true)
}

/// The render name of a structured type (every [`TypeDef`] variant carries one), or `"?"`.
fn type_render_name(types: &[TypeDef], id: TypeId) -> String {
    match types.get(id as usize) {
        Some(
            TypeDef::Base { name, .. }
            | TypeDef::Pointer { name, .. }
            | TypeDef::Array { name, .. }
            | TypeDef::Aggregate { name, .. }
            | TypeDef::Opaque { name, .. },
        ) => name.clone(),
        None => "?".to_string(),
    }
}

/// Does type `type_id` of `types` expand into children — a struct's fields, an array's elements, or
/// a pointer's pointee (`*p`)?
fn is_expandable(types: &[TypeDef], type_id: TypeId) -> bool {
    matches!(
        types.get(type_id as usize),
        Some(TypeDef::Aggregate { .. } | TypeDef::Array { .. } | TypeDef::Pointer { .. })
    )
}

/// A brief value summary shown next to an expandable variable (its members appear on expansion).
fn type_summary(types: &[TypeDef], id: TypeId) -> String {
    match types.get(id as usize) {
        Some(TypeDef::Array { count, .. }) => format!("[{count}]"),
        Some(TypeDef::Aggregate { .. }) => "{...}".to_string(),
        _ => type_render_name(types, id),
    }
}

/// The `sizeof` of a structured type — like [`TypeDef::size`] but resolving an array to
/// `count * elem.size` (the stride the element type defines).
fn type_size(types: &[TypeDef], id: TypeId) -> u32 {
    match types.get(id as usize) {
        Some(TypeDef::Array { elem, count, .. }) => count * type_size(types, *elem),
        Some(t) => t.size(),
        None => 0,
    }
}

/// Read a little-endian unsigned integer from the first `n` bytes (`n <= 8`).
fn le_uint(bytes: &[u8], n: usize) -> u64 {
    let mut x = 0u64;
    for (i, &b) in bytes.iter().take(n).enumerate() {
        x |= (b as u64) << (8 * i);
    }
    x
}

/// Little-endian signed decode over `n` bytes (`n <= 8`), sign-extended to `i64`. The fallback for
/// a scalar with no structured type (name-only debug info) — the typed path uses `fmt_scalar`.
fn le_sint(bytes: &[u8], n: usize) -> i64 {
    let n = n.clamp(1, 8);
    let u = le_uint(bytes, n);
    let bits = (n as u32) * 8;
    if bits < 64 && (u >> (bits - 1)) & 1 == 1 {
        (u | (!0u64 << bits)) as i64
    } else {
        u as i64
    }
}

/// Format a scalar leaf's window bytes per its structured type: signed/unsigned ints, floats, a
/// `_Bool`, or a pointer (hex address). Aggregates/arrays never reach here (they expand instead).
fn fmt_scalar(types: &[TypeDef], id: TypeId, bytes: &[u8]) -> String {
    match types.get(id as usize) {
        Some(TypeDef::Base { encoding, size, .. }) => {
            let n = *size as usize;
            match encoding {
                Encoding::Unsigned => le_uint(bytes, n).to_string(),
                Encoding::Bool => (le_uint(bytes, n) != 0).to_string(),
                Encoding::Signed => {
                    let raw = le_uint(bytes, n);
                    // Sign-extend from the value's width to i64.
                    let bits = (n * 8) as u32;
                    if bits == 0 || bits >= 64 {
                        (raw as i64).to_string()
                    } else {
                        let shift = 64 - bits;
                        (((raw << shift) as i64) >> shift).to_string()
                    }
                }
                Encoding::Float => {
                    if *size == 4 {
                        f32::from_bits(le_uint(bytes, 4) as u32).to_string()
                    } else {
                        f64::from_bits(le_uint(bytes, 8)).to_string()
                    }
                }
            }
        }
        Some(TypeDef::Pointer { .. }) => format!("0x{:x}", le_uint(bytes, 8)),
        _ => bytes.iter().map(|b| format!("{b:02x}")).collect(),
    }
}

/// Decode a scalar's window bytes to `i64` for the expression evaluator: signed ints
/// sign-extended, unsigned/`_Bool` zero-extended, a float truncated, a pointer as its address.
/// Aggregates/arrays aren't integers ⇒ `None`.
fn scalar_to_i64(types: &[TypeDef], id: TypeId, bytes: &[u8]) -> Option<i64> {
    match types.get(id as usize)? {
        TypeDef::Base { encoding, size, .. } => {
            let n = *size as usize;
            Some(match encoding {
                Encoding::Unsigned | Encoding::Bool => le_uint(bytes, n) as i64,
                Encoding::Signed => {
                    let raw = le_uint(bytes, n);
                    let bits = (n * 8) as u32;
                    if bits == 0 || bits >= 64 {
                        raw as i64
                    } else {
                        let shift = 64 - bits;
                        ((raw << shift) as i64) >> shift
                    }
                }
                Encoding::Float => {
                    if *size == 4 {
                        f32::from_bits(le_uint(bytes, 4) as u32) as i64
                    } else {
                        f64::from_bits(le_uint(bytes, 8)) as i64
                    }
                }
            })
        }
        TypeDef::Pointer { .. } => Some(le_uint(bytes, 8) as i64),
        _ => None,
    }
}

/// The [`expr::Resolver`] for `evaluate`: resolves names + member/index/arrow access against a
/// stopped frame, reading the focused thread's window through the neutral structured types. Holds
/// only immutable borrows; navigation is pure address arithmetic over `TypeDef` (frontend-neutral).
struct EvalEnv<'a> {
    inspector: &'a dyn Debuggee,
    types: &'a [TypeDef],
    vars: &'a [VarInfo],
    frame_idx: usize,
    func: u32,
}

impl EvalEnv<'_> {
    /// Read an 8-byte pointer value from the window.
    fn read_ptr(&self, addr: u64) -> Option<u64> {
        Some(le_uint(&self.inspector.read_window(addr, 8).ok()?, 8))
    }
}

impl expr::Resolver for EvalEnv<'_> {
    fn ident(&mut self, name: &str) -> Option<expr::Value> {
        let var = self.vars.iter().find(|v| {
            (v.func == self.func || v.func == temen_ir::GLOBAL_SCOPE) && v.name == name
        })?;
        match &var.loc {
            // A memory-located var (`Window` data-SP slot, the wasm `WindowVia` runtime base, a
            // global's `Fixed` address, or a thread-local in the focused thread's block) is a typed
            // `Place` (so member/index/expansion work), resolved per pc and thread by the Inspector.
            VarLoc::Window { .. }
            | VarLoc::WindowVia { .. }
            | VarLoc::Fixed { .. }
            | VarLoc::Tls { .. } => {
                let addr = self.inspector.var_addr(self.frame_idx, name)?;
                match var.type_id {
                    Some(type_id) => Some(expr::Value::Place { addr, type_id }),
                    None => {
                        // Name-only / legacy var: read as a scalar integer (width from the name).
                        let w = ty_width(&var.ty);
                        let bytes = self.inspector.read_window(addr, w).ok()?;
                        Some(expr::Value::Int(le_uint(&bytes, w.min(8)) as i64))
                    }
                }
            }
            // A promoted scalar (single value / location list): the Inspector resolves it at the
            // frame's pc; map the read-back value to an Int/Float operand — or, for a **pointer**-typed
            // promoted value, a `Ptr` rvalue so `p->field` / `p[i]` navigate from its value (the
            // window-var path already yields a `Place`; this is the SSA-promoted pointer chibicc emits
            // for `struct T *p = &x;`).
            VarLoc::Ssa { .. } | VarLoc::SsaList(_) => {
                let width = scalar_width(self.types, var.type_id, &var.ty);
                if let Some(&TypeDef::Pointer { pointee, .. }) =
                    var.type_id.and_then(|t| self.types.get(t as usize))
                {
                    let v = self.inspector.read_var(self.frame_idx, name, width)?;
                    return var_to_i64(&v).map(|addr| expr::Value::Ptr {
                        addr: addr as u64,
                        pointee,
                    });
                }
                match self.inspector.read_var(self.frame_idx, name, width)? {
                    VarValue::Value(Value::F32(x)) => Some(expr::Value::Float(x as f64)),
                    VarValue::Value(Value::F64(x)) => Some(expr::Value::Float(x)),
                    v => var_to_i64(&v).map(expr::Value::Int),
                }
            }
        }
    }

    fn member(&mut self, base: &expr::Value, name: &str) -> Option<expr::Value> {
        let &expr::Value::Place { addr, type_id } = base else {
            return None;
        };
        match self.types.get(type_id as usize)? {
            TypeDef::Aggregate { fields, .. } => {
                let f = fields.iter().find(|f| f.name == name)?;
                Some(expr::Value::Place {
                    addr: addr.wrapping_add(f.offset as u64),
                    type_id: f.ty,
                })
            }
            _ => None,
        }
    }

    fn index(&mut self, base: &expr::Value, index: i64) -> Option<expr::Value> {
        // A pointer *rvalue* indexes from its own value: `p[i] == *(p + i)`, no read-out first.
        if let &expr::Value::Ptr { addr, pointee } = base {
            let stride = type_size(self.types, pointee) as u64;
            return Some(expr::Value::Place {
                addr: addr.wrapping_add((index as u64).wrapping_mul(stride)),
                type_id: pointee,
            });
        }
        let &expr::Value::Place { addr, type_id } = base else {
            return None;
        };
        match self.types.get(type_id as usize)? {
            TypeDef::Array { elem, .. } => {
                let stride = type_size(self.types, *elem) as u64;
                Some(expr::Value::Place {
                    addr: addr.wrapping_add((index as u64).wrapping_mul(stride)),
                    type_id: *elem,
                })
            }
            // `p[i] == *(p + i)`: dereference (read the stored pointer), then offset by the stride.
            TypeDef::Pointer { pointee, .. } => {
                let base = self.read_ptr(addr)?;
                let stride = type_size(self.types, *pointee) as u64;
                Some(expr::Value::Place {
                    addr: base.wrapping_add((index as u64).wrapping_mul(stride)),
                    type_id: *pointee,
                })
            }
            _ => None,
        }
    }

    fn deref(&mut self, base: &expr::Value) -> Option<expr::Value> {
        // A pointer rvalue derefs to a `Place` at its own value (`*p` where `p` is a promoted pointer).
        if let &expr::Value::Ptr { addr, pointee } = base {
            return Some(expr::Value::Place {
                addr,
                type_id: pointee,
            });
        }
        let &expr::Value::Place { addr, type_id } = base else {
            return None;
        };
        match self.types.get(type_id as usize)? {
            TypeDef::Pointer { pointee, .. } => Some(expr::Value::Place {
                addr: self.read_ptr(addr)?,
                type_id: *pointee,
            }),
            _ => None,
        }
    }

    fn load(&mut self, v: &expr::Value) -> Option<expr::Value> {
        // A pointer rvalue loads to its numeric value (so `p` on its own prints as an address).
        if let &expr::Value::Ptr { addr, .. } = v {
            return Some(expr::Value::Int(addr as i64));
        }
        let &expr::Value::Place { addr, type_id } = v else {
            return Some(*v); // an Int/Float literal resolves to itself
        };
        let size = type_size(self.types, type_id) as usize;
        let bytes = self.inspector.read_window(addr, size).ok()?;
        // A float base type loads as a float; everything else (ints, bools, pointers) as an i64.
        if let Some(TypeDef::Base {
            encoding: Encoding::Float,
            size: sz,
            ..
        }) = self.types.get(type_id as usize)
        {
            let f = if *sz == 4 {
                f32::from_bits(le_uint(&bytes, 4) as u32) as f64
            } else {
                f64::from_bits(le_uint(&bytes, 8))
            };
            return Some(expr::Value::Float(f));
        }
        scalar_to_i64(self.types, type_id, &bytes).map(expr::Value::Int)
    }
}

/// Coerce a JSON array of integers to entry-function arguments, one per declared parameter type.
fn coerce_args(args: Option<&Json>, params: &[ValType]) -> Vec<Value> {
    let ints = args.and_then(|a| a.as_array()).unwrap_or(&[]);
    params
        .iter()
        .enumerate()
        .map(|(i, ty)| {
            let n = ints.get(i).and_then(|v| v.as_i64()).unwrap_or(0);
            match ty {
                ValType::I64 => Value::I64(n),
                ValType::F32 => Value::F32(n as f32),
                ValType::F64 => Value::F64(n as f64),
                _ => Value::I32(n as i32),
            }
        })
        .collect()
}

/// Run the DAP wire protocol over stdin/stdout: `Content-Length`-framed JSON messages, the
/// transport a real client (VS Code) connects to. Loops until the session terminates or EOF.
pub fn run_stdio() -> std::io::Result<()> {
    use std::io::{BufRead, Read, Write};
    let stdin = std::io::stdin();
    let mut reader = stdin.lock();
    let stdout = std::io::stdout();
    let mut server = DapServer::new();

    loop {
        // Read headers until the blank line; we only need Content-Length.
        let mut content_len: Option<usize> = None;
        loop {
            let mut line = String::new();
            if reader.read_line(&mut line)? == 0 {
                return Ok(()); // EOF
            }
            let trimmed = line.trim_end();
            if trimmed.is_empty() {
                break;
            }
            if let Some(rest) = trimmed.strip_prefix("Content-Length:") {
                content_len = rest.trim().parse().ok();
            }
        }
        let Some(len) = content_len else { continue };
        let mut buf = vec![0u8; len];
        reader.read_exact(&mut buf)?;
        let Ok(body) = String::from_utf8(buf) else {
            continue;
        };
        let Some(request) = json::parse(&body) else {
            continue;
        };

        for msg in server.handle(&request) {
            let text = msg.to_string();
            let mut out = stdout.lock();
            write!(out, "Content-Length: {}\r\n\r\n{}", text.len(), text)?;
            out.flush()?;
        }
        if server.is_terminated() {
            return Ok(());
        }
    }
}
