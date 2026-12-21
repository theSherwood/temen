//! The **debuggee backend seam** (DEBUGGING.md G3).
//!
//! `BytecodeBackend` drives `temen_runtime::RuntimeDebugSession` (`Engine::Bytecode` +
//! `DomainWorld` + `StdPowerbox` + `DeclaredCapHub` + `temen_fs::MemFsHandle`), all
//! `#![forbid(unsafe_code)]` and `wasm32`/`wasm64`-clean (`default-features = false`).

use std::borrow::Cow;
use std::sync::{Arc, Mutex};

pub use temen_bytecode::debug::WatchKind;
use temen_bytecode::debug::{
    func_name as bc_func_name, source_loc as bc_source_loc, IrPc as BcIrPc, VarValue as BcVarValue,
};
use temen_fs::{FsSeed, MemFsHandle};
use temen_ir::{DebugInfo, FuncIdx, Inst, Module, ValType};
pub use temen_kernel::Trap;
use temen_kernel::{ContextExit, DomainId, Limits, PageProt};
use temen_runtime::debug::{
    reg_to_debug_value as reg_to_value, AccessSinkFn, BlockedOn, DebugStop, MemEvent, RewindEvent,
    RewindSinkFn, SchedSinkFn, SchedTraceEvent, StoppableTurn,
    CHECKPOINT_STRIDE as RT_CHECKPOINT_STRIDE,
};
pub use temen_runtime::debug::{
    DebugValue as Value, DebugVarValue as VarValue, InspectorStop as Stop, ModulePc as IrPc,
    SourceLoc, StopReason, WatchId,
};
use temen_runtime::{
    compile_bytecode, CapRouter, DeclaredCapHub, GrantKind, InitialGrant, RunConfig,
    RuntimeDebugSession, StdPowerbox,
};

use crate::json::Json;

/// Custom host capability type IDs used internally by [`BytecodeBackend`] for `vm_fs` and DAP
/// declared `hostCaps` (`#1323`, `#1366`).
const TYPE_ID_VM_FS: u32 = 0x1000;
const TYPE_ID_DECLARED_CAP: u32 = 0x1001;

/// The op-clock stride between time-travel checkpoints (DEBUGGING.md W1). Shared with host-side
/// models (`models.rs`) so any clock the engine can restore to has a matching model snapshot.
pub(crate) const CHECKPOINT_STRIDE: u64 = RT_CHECKPOINT_STRIDE;

/// A shared, re-installable access-sink consumer: `(clock-or-turn, task, event)`.
pub type SharedSink = Arc<Mutex<dyn FnMut(u64, usize, MemEvent) + Send>>;

/// A shared, re-installable scheduler-event consumer (`#1987`).
pub type SharedSchedSink = Arc<Mutex<dyn FnMut(&SchedTraceEvent) + Send>>;

/// A shared, re-installable rewind-event consumer (`#2917`).
pub type SharedRewindSink = Arc<Mutex<dyn FnMut(RewindEvent) + Send>>;

/// Closure that captures an embedder capability's opaque rewind state.
pub type CapCaptureFn = Box<dyn Fn() -> Vec<u8> + Send>;

/// Closure that restores an embedder capability's opaque rewind state.
pub type CapRestoreFn = Box<dyn Fn(&[u8]) + Send>;

/// Extra embedder capability state capture/restore pair registered on a debug session so
/// time-travel rewind (`stepBack`/`seek`) restores embedder-owned host capability state alongside
/// guest memory and `StdPowerbox` streams (`#3363`).
pub struct ExtraCapState {
    pub capture: CapCaptureFn,
    pub restore: CapRestoreFn,
}

/// Pluggable embedder hook invoked during [`BytecodeBackend`] startup after standard powerbox
/// grants are wired (`#3363`), allowing an embedder (such as `browser/`'s `OnrampCaps`) to attach
/// named host capabilities (`display`, `keyboard`, `mouse`, `fs` overlay, etc.) and time-travel
/// rewind hooks before the session launches or thaws a `v61` artifact.
pub type RunConfigHook =
    Arc<dyn Fn(&Module, &mut RunConfig) -> Result<Vec<ExtraCapState>, String> + Send + Sync>;

fn wrap_sink(sink: &SharedSink) -> AccessSinkFn {
    let s = Arc::clone(sink);
    Box::new(move |clock, task, ev| {
        let mut g = s.lock().unwrap_or_else(|e| e.into_inner());
        (*g)(clock, task, ev)
    })
}

fn wrap_sched_sink(sink: &SharedSchedSink) -> SchedSinkFn {
    let s = Arc::clone(sink);
    Box::new(move |ev| {
        let mut g = s.lock().unwrap_or_else(|e| e.into_inner());
        (*g)(ev)
    })
}

fn wrap_rewind_sink(sink: &SharedRewindSink) -> RewindSinkFn {
    let s = Arc::clone(sink);
    Box::new(move |ev| {
        let mut g = s.lock().unwrap_or_else(|e| e.into_inner());
        (*g)(ev)
    })
}

fn module_spawns_threads(m: &Module) -> bool {
    m.funcs.iter().any(|f| {
        f.blocks.iter().any(|b| {
            f.insts_of(b)
                .iter()
                .any(|i| matches!(i, Inst::ThreadSpawn { .. }))
        })
    })
}

fn value_to_i64(v: Value) -> i64 {
    v.to_raw_i64()
}

fn raw_to_value(raw: i64, ty: Option<ValType>) -> Value {
    Value::from_raw_i64(raw, ty)
}

fn to_dap_pc(module: u32, pc: BcIrPc) -> IrPc {
    IrPc {
        module,
        func: pc.func,
        block: pc.block as usize,
        inst: pc.inst as usize,
    }
}

fn to_bc_pc(pc: IrPc) -> BcIrPc {
    BcIrPc {
        func: pc.func,
        block: pc.block as u32,
        inst: pc.inst as u32,
    }
}

/// The ~20 debug operations `DapServer` drives on [`BytecodeBackend`]
/// (`temen-runtime::RuntimeDebugSession`).
pub trait Debuggee {
    // --- execution -------------------------------------------------------------------------------
    fn run_until_stop(&mut self) -> Stop;
    /// Run until a stop, or until logical time [`turn`](Self::turn) reaches `until` — then a live
    /// [`StopReason::Pause`] stop. A backend without budgeted runs just runs to the next stop.
    fn run_until_turn(&mut self, until: u64) -> Stop {
        let _ = until;
        self.run_until_stop()
    }
    fn step(&mut self) -> Stop;
    fn step_over(&mut self) -> Stop;
    fn step_out(&mut self) -> Stop;
    fn step_back(&mut self) -> Stop;
    fn seek(&mut self, t: u64) -> Stop;

    // --- breakpoints / watchpoints ---------------------------------------------------------------
    fn set_breakpoint(&mut self, pc: IrPc);
    fn clear_breakpoint(&mut self, pc: IrPc) -> bool;
    fn set_line_breakpoints(&mut self, file: &str, lines: Vec<u32>) -> Vec<Option<u32>>;
    fn set_watchpoint(&mut self, addr: u64, len: u64, kind: WatchKind) -> Option<WatchId>;
    fn clear_watchpoint(&mut self, id: WatchId) -> bool;
    fn set_value_watchpoint(
        &mut self,
        frame_from_top: usize,
        name: &str,
        kind: WatchKind,
    ) -> Option<WatchId> {
        let _ = (frame_from_top, name, kind);
        None
    }

    // --- inspection ------------------------------------------------------------------------------
    fn frame_pcs(&self) -> Vec<IrPc>;
    fn debug_info(&self, module: u32) -> Option<Arc<DebugInfo>>;
    fn func_name(&self, pc: IrPc) -> Option<String> {
        let di = self.debug_info(pc.module)?;
        bc_func_name(&di, pc.func).map(str::to_string)
    }
    fn source_loc(&self, pc: IrPc) -> Option<SourceLoc> {
        let di = self.debug_info(pc.module)?;
        let (file, line, col) = bc_source_loc(&di, to_bc_pc(pc))?;
        let library = di
            .files
            .iter()
            .position(|f| f == file)
            .is_some_and(|idx| di.lib_files.contains(&(idx as u32)));
        Some(SourceLoc {
            file: file.to_string(),
            line,
            col,
            library,
        })
    }
    fn read_var(&self, frame_from_top: usize, name: &str, width: usize) -> Option<VarValue>;
    fn var_addr(&self, frame_from_top: usize, name: &str) -> Option<u64>;
    fn read_window(&self, addr: u64, len: usize) -> Result<Vec<u8>, Trap>;
    fn fault_addr(&self) -> Option<u64> {
        None
    }

    // --- threads / time coordinate ---------------------------------------------------------------
    fn threads(&self) -> Vec<u64>;
    fn select_task(&mut self, id: u64) -> bool;
    fn blocked_on(&self) -> Vec<(u64, BlockedOn)> {
        Vec::new()
    }
    fn set_single_thread(&mut self, _on: bool) {}
    fn stopped_task(&self) -> Option<u64>;
    fn turn(&self) -> u64;
    fn clock(&self) -> u64;

    // --- capability gates ------------------------------------------------------------------------
    fn supports_reverse(&self) -> bool {
        true
    }
    fn supports_watch(&self) -> bool {
        true
    }

    // --- blocking stdin (W4) ---------------------------------------------------------------------
    fn provide_stdin(&mut self, _bytes: &[u8]) -> bool {
        false
    }
    fn provide_cap(&mut self, _id: u64, _value: i64) -> bool {
        false
    }
    fn cap_park_request(&self) -> Option<(String, u32, Vec<i64>)> {
        None
    }

    // --- memory map (slice 5) --------------------------------------------------------------------
    fn memory_map(&self) -> Option<Json> {
        None
    }

    // --- scheduler trace (slice 6) ---------------------------------------------------------------
    fn set_sched_trace(&mut self, _on: bool) -> bool {
        false
    }
    fn sched_trace_json(&self, _from: usize) -> Option<Json> {
        None
    }

    // --- state writes (slice 8) ------------------------------------------------------------------
    fn write_window(&mut self, _addr: u64, _bytes: &[u8]) -> bool {
        false
    }
    fn write_var(
        &mut self,
        _frame_from_top: usize,
        _name: &str,
        _value: i64,
        _width: usize,
    ) -> bool {
        false
    }
    fn force_switch(&mut self, _target: Option<usize>) -> Option<usize> {
        None
    }
    fn focus_last_ran(&mut self) {}

    // --- access sink / models --------------------------------------------------------------------
    fn set_access_sink(&mut self, _sink: SharedSink) -> bool {
        false
    }
    fn set_sched_sink(&mut self, _sink: SharedSchedSink) -> bool {
        false
    }
    fn set_rewind_sink(&mut self, _sink: SharedRewindSink) -> bool {
        false
    }

    // --- powerbox output -------------------------------------------------------------------------
    fn stdout(&self) -> Cow<'_, [u8]> {
        Cow::Borrowed(&[])
    }
    fn stderr(&self) -> Cow<'_, [u8]> {
        Cow::Borrowed(&[])
    }
    fn fs_image(&self) -> Vec<u8> {
        temen_fs::encode_image(&[], &[])
    }
}

/// The production **bytecode backend**, powered directly by `temen_runtime::RuntimeDebugSession`
/// (`Engine::Bytecode` + `DomainWorld` + `StdPowerbox` + `DeclaredCapHub` + `MemFsHandle`).
pub struct BytecodeBackend {
    sess: RuntimeDebugSession,
    root_domain: DomainId,
    module: Module,
    func: FuncIdx,
    powerbox: bool,
    block_stdin: bool,
    pb: Option<Arc<StdPowerbox>>,
    vm_fs: Option<MemFsHandle>,
    hub: Arc<DeclaredCapHub>,
    mem_watch_ids: Vec<(WatchId, u32)>,
    value_watch_ids: Vec<(WatchId, u32)>,
}

impl BytecodeBackend {
    /// Open a bytecode debug session on `module`'s `func(args)` over
    /// `temen_runtime::RuntimeDebugSession`.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        module: Module,
        func: FuncIdx,
        args: &[Value],
        fuel: u64,
        powerbox: bool,
        stdin: Vec<u8>,
        block_stdin: bool,
        mem_limit: Option<u64>,
        seed: Option<u64>,
    ) -> Option<BytecodeBackend> {
        Self::new_with_fs_seed(
            module,
            func,
            args,
            fuel,
            powerbox,
            stdin,
            block_stdin,
            mem_limit,
            seed,
            None,
            Vec::new(),
        )
    }

    /// Open a bytecode debug session with optional `vm_fs` seed (`#1323`) and declared
    /// host-completed capabilities (`hostCaps`, `#1366`).
    #[allow(clippy::too_many_arguments)]
    pub fn new_with_fs_seed(
        module: Module,
        func: FuncIdx,
        args: &[Value],
        fuel: u64,
        powerbox: bool,
        stdin: Vec<u8>,
        block_stdin: bool,
        mem_limit: Option<u64>,
        seed: Option<u64>,
        fs_seed: Option<FsSeed>,
        host_caps: Vec<String>,
    ) -> Option<BytecodeBackend> {
        Self::open_inner(
            module,
            func,
            args,
            fuel,
            powerbox,
            stdin,
            block_stdin,
            mem_limit,
            seed,
            fs_seed,
            host_caps,
            None,
            None,
        )
    }

    /// Attach a bytecode debug session to canonical `v61` frozen artifact wire bytes (`#3344`).
    #[allow(clippy::too_many_arguments)]
    pub fn from_artifact(
        module: Module,
        func: FuncIdx,
        args: &[Value],
        artifact: &[u8],
        fuel: u64,
        powerbox: bool,
        stdin: Vec<u8>,
        block_stdin: bool,
        mem_limit: Option<u64>,
        seed: Option<u64>,
        fs_seed: Option<FsSeed>,
        host_caps: Vec<String>,
    ) -> Option<BytecodeBackend> {
        Self::open_inner(
            module,
            func,
            args,
            fuel,
            powerbox,
            stdin,
            block_stdin,
            mem_limit,
            seed,
            fs_seed,
            host_caps,
            Some(artifact),
            None,
        )
    }

    /// Open (or attach to `artifact`) a bytecode debug session with an optional embedder
    /// [`RunConfigHook`] for custom host capabilities (`#3363`).
    #[allow(clippy::too_many_arguments)]
    pub fn open_with_config_hook(
        module: Module,
        func: FuncIdx,
        args: &[Value],
        artifact: Option<&[u8]>,
        fuel: u64,
        powerbox: bool,
        stdin: Vec<u8>,
        block_stdin: bool,
        mem_limit: Option<u64>,
        seed: Option<u64>,
        fs_seed: Option<FsSeed>,
        host_caps: Vec<String>,
        config_hook: Option<RunConfigHook>,
    ) -> Option<BytecodeBackend> {
        Self::open_inner(
            module,
            func,
            args,
            fuel,
            powerbox,
            stdin,
            block_stdin,
            mem_limit,
            seed,
            fs_seed,
            host_caps,
            artifact,
            config_hook,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn open_inner(
        module: Module,
        func: FuncIdx,
        args: &[Value],
        fuel: u64,
        powerbox: bool,
        stdin: Vec<u8>,
        block_stdin: bool,
        mem_limit: Option<u64>,
        seed: Option<u64>,
        fs_seed: Option<FsSeed>,
        host_caps: Vec<String>,
        artifact: Option<&[u8]>,
        config_hook: Option<RunConfigHook>,
    ) -> Option<BytecodeBackend> {
        // A seed is meaningless with one vCPU — decline rather than silently ignore it.
        if seed.is_some() && !module_spawns_threads(&module) {
            return None;
        }
        let engine = compile_bytecode(&module).ok()?;
        let raw_args: Vec<i64> = args.iter().copied().map(value_to_i64).collect();

        let declared_win = module.memory.map_or(0, |mc| 1u64 << mc.size_log2);
        let mut cfg = RunConfig {
            limits: Limits {
                fuel,
                mem: match mem_limit {
                    Some(limit) => declared_win.saturating_add(limit),
                    None => Limits::default().mem.max(declared_win),
                },
                ..Limits::default()
            },
            reserved_size_log2: Some(temen_ir::default_reserved_log2()),
            observe_domains: true,
            ..RunConfig::default()
        };

        let hub = DeclaredCapHub::new();
        let mut pb_opt: Option<Arc<StdPowerbox>> = None;
        let mut vm_fs_opt: Option<MemFsHandle> = None;

        if powerbox {
            let pb = StdPowerbox::new(stdin);
            pb.set_stdin_blocking(block_stdin);
            pb.configure_run(&mut cfg);
            pb_opt = Some(pb);

            let mut extra_router = CapRouter::new();
            let mut has_extra_routes = false;

            if module.imports.iter().any(|im| im.name == "vm_fs") {
                let fs = match &fs_seed {
                    Some(s) => MemFsHandle::seeded(&s.0, &s.1),
                    None => MemFsHandle::new(false),
                };
                extra_router.route_type(TYPE_ID_VM_FS, temen_fs::vm_fs_cap_handler(&fs));
                cfg.initial_grants.push(InitialGrant {
                    name: "vm_fs".to_string(),
                    kind: GrantKind::Host {
                        type_id: TYPE_ID_VM_FS,
                        inner_handle: 0,
                    },
                });
                vm_fs_opt = Some(fs);
                has_extra_routes = true;
            }

            for (idx, name) in host_caps.iter().enumerate() {
                // #1722: a parked host-cap reply delivers one `i64` scalar; route any import or
                // `call.sym` whose declared return signature is incompatible to `NoopCapHandler`
                // so launch still binds the grant and calling it traps with `CapFault` instead of
                // parking forever.
                let bad_ret = module.imports.iter().any(|im| {
                    im.name == *name
                        && matches!(
                            im.shape,
                            temen_ir::ImportShape::Func(ti)
                                if matches!(
                                    module.types.get(ti as usize),
                                    Some(temen_ir::TypeEntry::Func(ft))
                                        if ft.results.as_slice() != [ValType::I64]
                                )
                        )
                }) || module.funcs.iter().any(|f| {
                    f.blocks.iter().any(|b| {
                        f.insts_of(b).iter().any(|inst| match inst {
                            Inst::CallSym { import, .. } => {
                                module.imports.get(*import as usize).is_some_and(|im| {
                                    im.name == *name
                                        && matches!(
                                            im.shape,
                                            temen_ir::ImportShape::Func(sig)
                                                if matches!(
                                                    module.types.get(sig as usize),
                                                    Some(temen_ir::TypeEntry::Func(ft))
                                                        if ft.results.as_slice() != [ValType::I64]
                                                )
                                        )
                                })
                            }
                            _ => false,
                        })
                    })
                });
                let h = idx as i32;
                let handler: Arc<dyn temen_runtime::CapHandler> = if bad_ret {
                    Arc::new(temen_runtime::NoopCapHandler)
                } else {
                    hub.handler(name)
                };
                extra_router.route_handle(TYPE_ID_DECLARED_CAP, h, handler);
                cfg.initial_grants.push(InitialGrant {
                    name: name.clone(),
                    kind: GrantKind::Host {
                        type_id: TYPE_ID_DECLARED_CAP,
                        inner_handle: h,
                    },
                });
                has_extra_routes = true;
            }

            if has_extra_routes {
                let prev = Arc::clone(&cfg.caps);
                extra_router.with_fallback(prev);
                cfg.caps = Arc::new(extra_router);
            }

            // §14 by-name spawn set (`#1528`, `#2239`): `"instantiator"`, plus `"budget"` &
            // `"child"` when the program spawns detached.
            cfg.initial_grants.push(InitialGrant {
                name: "instantiator".to_string(),
                kind: GrantKind::Instantiator,
            });
            if temen_ir::spawns_detached(&module) {
                cfg.initial_grants.push(InitialGrant {
                    name: "budget".to_string(),
                    kind: GrantKind::BudgetLimits(Limits {
                        mem: declared_win,
                        ..Limits::default()
                    }),
                });
                if let Some(Ok(child_mod)) = temen_ir::child_image(&module) {
                    if let Ok(child_eng) = compile_bytecode(&child_mod) {
                        cfg.initial_grants.push(InitialGrant {
                            name: "child".to_string(),
                            kind: GrantKind::Module(child_eng),
                        });
                    }
                }
            }
        }

        let extra_cap_hooks = match config_hook {
            Some(hook) => hook(&module, &mut cfg).ok()?,
            None => Vec::new(),
        };

        let mut sess = if let Some(bytes) = artifact {
            let mut digests = vec![temen_runtime::module_digest(&module)];
            if module.debug_info.is_some() {
                let mut stripped = module.clone();
                stripped.debug_info = None;
                digests.push(temen_runtime::module_digest(&stripped));
            }
            RuntimeDebugSession::from_artifact_bytes(engine, &digests, func, &raw_args, bytes, cfg)
                .ok()?
        } else {
            RuntimeDebugSession::new(engine, func, &raw_args, cfg).ok()?
        };
        let root_domain = sess.root_world().domain.id;
        sess.set_lowest_index_sched(true);
        sess.set_sched_seed(seed);

        if let Some(ref pb) = pb_opt {
            let pb_cap = Arc::clone(pb);
            let pb_res = Arc::clone(pb);
            sess.add_extra_state_hook(
                move || pb_cap.snapshot_streams(),
                move |snap| pb_res.restore_streams(snap),
            );
        }
        if let Some(ref fs) = vm_fs_opt {
            let fs_cap = fs.clone();
            let fs_res = fs.clone();
            sess.add_extra_state_hook(
                move || fs_cap.capture_state(),
                move |bytes| {
                    let _ = fs_res.restore_state(bytes);
                },
            );
        }
        if !host_caps.is_empty() {
            let hub_cap = Arc::clone(&hub);
            let hub_res = Arc::clone(&hub);
            sess.add_extra_state_hook(
                move || hub_cap.snapshot_cursor(),
                move |&cursor| hub_res.restore_cursor(cursor),
            );
        }
        for hook in extra_cap_hooks {
            let cap = hook.capture;
            let res = hook.restore;
            sess.add_extra_state_hook(cap, move |bytes| res(bytes));
        }

        Some(BytecodeBackend {
            sess,
            root_domain,
            module,
            func,
            powerbox,
            block_stdin,
            pb: pb_opt,
            vm_fs: vm_fs_opt,
            hub,
            mem_watch_ids: Vec::new(),
            value_watch_ids: Vec::new(),
        })
    }

    /// Borrow the loaded module (used for on-demand IR disassembly of stripped modules, `#3363`).
    pub fn module(&self) -> &Module {
        &self.module
    }

    /// Exported symbol name for `func`, if any (used to label stripped binary stack frames).
    pub fn exported_func_name(&self, func: u32) -> Option<&str> {
        self.module
            .exports
            .iter()
            .find(|e| e.func == func)
            .map(|e| e.name.as_str())
    }

    /// Read live SSA registers (`v0`, `v1`, …) defined in the current block of `frame_from_top`
    /// for stripped modules lacking `debug_info` (`#3363`). Returns `(name, formatted_value, type)`.
    pub fn frame_ssa_values(&self, frame_from_top: usize) -> Vec<(String, String, String)> {
        let Some(&pc) = self.frame_pcs().get(frame_from_top) else {
            return Vec::new();
        };
        if pc.module != 0 {
            return Vec::new();
        }
        let Some(fdef) = self.module.funcs.get(pc.func as usize) else {
            return Vec::new();
        };
        let Some(bdef) = fdef.blocks.get(pc.block) else {
            return Vec::new();
        };
        let fn_results: Vec<usize> = self.module.funcs.iter().map(|f| f.results.len()).collect();
        let starts = fdef.block_val_starts(&fn_results, &self.module.imports, &self.module.types);
        let start = starts.get(pc.block).copied().unwrap_or(0) as usize;
        let mut max_vals = bdef.params.len();
        for inst in fdef.insts_of(bdef).iter().take(pc.inst) {
            max_vals += inst.result_count(&fn_results, &self.module.imports, &self.module.types);
        }
        let mut out = Vec::new();
        for rel in 0..max_vals.min(128) {
            let idx = start + rel;
            if let Some((_, _, reg)) = self.sess.read_ssa_raw(frame_from_top, idx) {
                let ty = fdef.params_of(bdef).get(rel).copied();
                let (vstr, tstr) = match ty {
                    Some(ValType::I32) => ((reg.0 as u32 as i32).to_string(), "i32"),
                    Some(ValType::I64) => ((reg.0 as u64 as i64).to_string(), "i64"),
                    Some(ValType::F32) => (format!("{}", f32::from_bits(reg.0 as u32)), "f32"),
                    Some(ValType::F64) => (format!("{}", f64::from_bits(reg.0 as u64)), "f64"),
                    Some(ValType::V128) => (format!("0x{:032x}", reg.0), "v128"),
                    Some(ValType::Cap) => (format!("cap({})", reg.0 as u32 as i32), "cap"),
                    _ => {
                        if reg.0 > u64::MAX as u128 {
                            (format!("0x{:032x}", reg.0), "v128")
                        } else {
                            ((reg.0 as u64 as i64).to_string(), "i64")
                        }
                    }
                };
                out.push((format!("v{idx}"), vstr, tstr.to_string()));
            }
        }
        out
    }

    /// Non-destructively export the live debug session as canonical `v61` artifact wire bytes
    /// so execution can resume on native Cranelift or browser `CoopPump` (`#3344`).
    pub fn freeze_artifact(&self) -> Option<Vec<u8>> {
        self.sess.freeze_artifact().ok()
    }

    /// Export an **idle** canonical `v61` artifact suitable for [`temen_runtime::DomainSession::from_artifact`]
    /// / `OnrampReactor::thaw` (`#3363`). If mid-tick (`turn > 0` and not yet returned), clears
    /// breakpoints and finishes the current entry call cleanly first.
    pub fn freeze_idle_artifact(&mut self) -> Option<Vec<u8>> {
        if let Ok(bytes) = self.sess.freeze_idle_artifact() {
            return Some(bytes);
        }
        // Finish the current tick cleanly so memory + host caps commit at a frame boundary.
        self.sess.clear_breakpoints();
        let stop = self.run_until_stop();
        if matches!(stop, Stop::Finished(Ok(_))) {
            self.sess.freeze_idle_artifact().ok()
        } else {
            None
        }
    }

    /// Point-in-time `DomainTreeReport` serialized to canonical `version: 1` JSON (`#3407`).
    pub fn domain_tree_json(&self) -> Option<String> {
        self.sess.domain_tree_report().map(|r| r.to_json_string())
    }

    pub fn set_access_sink(&mut self, sink: SharedSink) {
        self.sess.set_access_sink(Some(wrap_sink(&sink)));
    }

    pub fn set_sched_sink(&mut self, sink: SharedSchedSink) {
        self.sess.set_sched_sink(Some(wrap_sched_sink(&sink)));
    }

    pub fn set_rewind_sink(&mut self, sink: SharedRewindSink) {
        self.sess.set_rewind_sink(Some(wrap_rewind_sink(&sink)));
    }

    /// Rewind restore telemetry: `(dirty_fast_restores, full_restores)` (`#3337`).
    pub fn rewind_restore_counts(&self) -> (usize, usize) {
        self.sess.rewind_restore_counts()
    }

    pub fn checkpoint_count(&self) -> usize {
        self.sess.checkpoint_count()
    }

    pub fn set_schedule(&mut self, plan: Option<Vec<u64>>) {
        self.sess.set_sched_plan(plan);
    }

    fn line_for_pc(&self, pc: IrPc, just_my_code: bool) -> Option<(String, u32)> {
        let src = self.source_loc(pc)?;
        let library = just_my_code && src.library;
        (src.line != 0 && !library).then_some((src.file, src.line))
    }

    fn line_of_turn(&self, e: &StoppableTurn, just_my_code: bool) -> Option<(String, u32)> {
        if !e.has_source_loc {
            return None;
        }
        self.line_for_pc(to_dap_pc(e.module, e.pc), just_my_code)
    }

    /// One source line back — the reverse of `next` — computed in a single backward scan of
    /// `stoppable_history` and executed with **one** checkpoint-ladder `seek` (`#3337`).
    pub fn step_back_source_line(&mut self, just_my_code: bool) -> Stop {
        let now = self.sess.turn();
        if now == 0 {
            return self.step_stop();
        }
        let Some(last) = self
            .sess
            .stoppable_history()
            .iter()
            .rev()
            .find(|e| e.turn < now)
            .copied()
        else {
            return self.rewind_to(0);
        };
        let task = last.task;
        let live = self.select_task(task) && self.sess.exited().is_none();
        let start_line = self
            .frame_pcs()
            .first()
            .and_then(|&pc| self.line_for_pc(pc, just_my_code));

        // Walk `stoppable_history` backward in-memory:
        // 1. Find the first backward stop on a different mapped source line (`target_line`).
        // 2. Continue backward through `target_line`'s run to its first op (`on_line`), skipping
        //    callees (`depth > cur_depth`) and same-frame unmapped ops (`depth >= target_depth`).
        let mut cur_depth = self.sess.frames().len();
        let mut is_live = live;
        let mut target: Option<((String, u32), u64, usize)> = None;

        for e in self
            .sess
            .stoppable_history()
            .iter()
            .rev()
            .filter(|e| e.turn < now)
        {
            if e.task != task {
                continue;
            }
            if is_live {
                if e.depth > cur_depth {
                    continue;
                }
            } else if !e.has_source_loc {
                continue;
            }
            is_live = true;
            cur_depth = e.depth;
            let line = self.line_of_turn(e, just_my_code);
            match target {
                None => {
                    if let Some(l) = line {
                        if Some(&l) != start_line.as_ref() {
                            target = Some((l, e.turn, e.depth));
                        }
                    }
                }
                Some((ref tgt, ref mut on_line, tgt_depth)) => match line {
                    Some(l) if l == *tgt => *on_line = e.turn,
                    None if e.depth >= tgt_depth => {}
                    _ => break,
                },
            }
        }

        let Some((_, on_line, _)) = target else {
            // No earlier source line — only sourceless startup precedes this one. A forward
            // `next` never stops on an unmapped op, so neither does its reverse: stay where we are.
            if start_line.is_some() {
                return self.step_stop();
            }
            return self.rewind_to(0);
        };
        let stop = self.rewind_to(on_line);
        if self.select_task(task) {
            return self.step_stop();
        }
        stop
    }

    fn map_exit(&self, exit: &ContextExit) -> Stop {
        match exit {
            ContextExit::Returned(raws) => {
                let res_tys = self
                    .module
                    .funcs
                    .get(self.func as usize)
                    .map(|f| f.results.as_slice())
                    .unwrap_or(&[]);
                let vals = raws
                    .iter()
                    .enumerate()
                    .map(|(i, &r)| raw_to_value(r, res_tys.get(i).copied()))
                    .collect();
                Stop::Finished(Ok(vals))
            }
            ContextExit::Exited(code) => Stop::Finished(Err(Trap::Exit(*code))),
            ContextExit::Trapped(t) => Stop::Finished(Err(*t)),
        }
    }

    fn current_pc(&self) -> Option<IrPc> {
        let pc = self.sess.current_ir_pc()?;
        Some(to_dap_pc(self.sess.selected_module(), pc))
    }

    fn idle_stop(&self) -> Stop {
        let pc = self.current_pc();
        if let Some(req) = self.hub.pending_request() {
            if let Some(pc) = pc {
                return Stop::Break {
                    reason: StopReason::CapPark { id: req.id },
                    pc,
                };
            }
        }
        if self.pb.as_ref().is_some_and(|p| p.is_stdin_parked()) {
            if let Some(pc) = pc {
                return Stop::Break {
                    reason: StopReason::StdinPark,
                    pc,
                };
            }
        }
        if let Some(exit) = self.sess.exited() {
            return self.map_exit(exit);
        }
        Stop::Blocked
    }

    fn step_stop(&self) -> Stop {
        if let Some(exit) = self.sess.exited() {
            return self.map_exit(exit);
        }
        match self.current_pc() {
            Some(pc) => Stop::Break {
                reason: StopReason::Step,
                pc,
            },
            None => self.idle_stop(),
        }
    }

    fn map_debug_stop(&self, stop: DebugStop) -> Stop {
        match stop {
            DebugStop::Step => self.step_stop(),
            DebugStop::Breakpoint(pc) => Stop::Break {
                reason: StopReason::Breakpoint,
                pc: to_dap_pc(self.sess.selected_module(), pc),
            },
            DebugStop::MemWatch { access, .. } => match self.current_pc() {
                Some(pc) => Stop::Break {
                    reason: StopReason::Watchpoint {
                        addr: access.addr,
                        write: access.write,
                    },
                    pc,
                },
                None => Stop::Blocked,
            },
            DebugStop::ValueWatch { .. } => match self.current_pc() {
                Some(pc) => Stop::Break {
                    reason: StopReason::Watchpoint {
                        addr: 0,
                        write: true,
                    },
                    pc,
                },
                None => Stop::Blocked,
            },
            DebugStop::Idle => self.idle_stop(),
            DebugStop::Exited(exit) => self.map_exit(&exit),
        }
    }

    fn task_id_for(&self, domain: DomainId, ctx: temen_kernel::ContextId) -> u64 {
        if domain == self.root_domain {
            u64::from(ctx.0)
        } else {
            // Distinct non-colliding ID for child-domain tasks (`#2239`).
            let mod_id = self
                .sess
                .threads()
                .iter()
                .position(|t| t.domain == domain && t.ctx == ctx)
                .unwrap_or(1) as u64;
            mod_id.max(1)
        }
    }

    fn rewind_to(&mut self, target: u64) -> Stop {
        let _ = self.sess.seek(target);
        self.sess.arm_breakpoint_skip();
        self.step_stop()
    }
}

impl Debuggee for BytecodeBackend {
    fn run_until_stop(&mut self) -> Stop {
        self.sess.set_single_thread(false);
        let stop = self.sess.run_until_stop();
        self.map_debug_stop(stop)
    }

    fn run_until_turn(&mut self, until: u64) -> Stop {
        self.sess.set_single_thread(false);
        loop {
            if self.sess.turn() >= until {
                return match self.current_pc() {
                    Some(pc) => Stop::Break {
                        reason: StopReason::Pause,
                        pc,
                    },
                    None => self.idle_stop(),
                };
            }
            match self.sess.step_checking_traps() {
                DebugStop::Step => continue,
                other => return self.map_debug_stop(other),
            }
        }
    }

    fn step(&mut self) -> Stop {
        let stop = self.sess.step_in();
        self.map_debug_stop(stop)
    }

    fn step_over(&mut self) -> Stop {
        let stop = self.sess.step_over();
        self.map_debug_stop(stop)
    }

    fn step_out(&mut self) -> Stop {
        let stop = self.sess.step_out();
        self.map_debug_stop(stop)
    }

    fn step_back(&mut self) -> Stop {
        let now = self.sess.turn();
        if now == 0 {
            return self.step_stop();
        }
        let history = self.sess.stoppable_history();
        let Some(last) = history.iter().rev().find(|e| e.turn < now) else {
            return self.rewind_to(0);
        };
        let task = last.task;
        let live = self.select_task(task) && self.sess.exited().is_none();
        let now_depth = self.sess.frames().len();
        let target = self
            .sess
            .stoppable_history()
            .iter()
            .rev()
            .find(|e| {
                e.turn < now
                    && e.task == task
                    && if live {
                        e.depth <= now_depth
                    } else {
                        e.has_source_loc
                    }
            })
            .map_or(0, |e| e.turn);
        let stop = self.rewind_to(target);
        // `rewind_to(target)` replays through `target - 1`, leaving `sess.selected` on whichever
        // thread ran at `target - 1`. Re-focus `task` (the thread whose op at `target` was just
        // undone) so callers inspect `task`'s position at `target` across context-switch
        // boundaries.
        if live && self.select_task(task) {
            return self.step_stop();
        }
        stop
    }

    fn seek(&mut self, t: u64) -> Stop {
        let stop = self.sess.seek(t);
        if t > 0 {
            self.sess.arm_breakpoint_skip();
        }
        match stop {
            DebugStop::Step => self.step_stop(),
            other => self.map_debug_stop(other),
        }
    }

    fn set_breakpoint(&mut self, pc: IrPc) {
        self.sess.add_breakpoint(to_bc_pc(pc));
    }

    fn clear_breakpoint(&mut self, pc: IrPc) -> bool {
        let bpc = to_bc_pc(pc);
        let had = self.sess.is_breakpoint(bpc);
        self.sess.remove_breakpoint(bpc);
        had
    }

    fn set_line_breakpoints(&mut self, file: &str, lines: Vec<u32>) -> Vec<Option<u32>> {
        self.sess.set_line_breakpoints(file, lines)
    }

    fn set_watchpoint(&mut self, addr: u64, len: u64, kind: WatchKind) -> Option<WatchId> {
        let raw = self.sess.add_mem_watch(addr, len, kind);
        let wid = WatchId::from_raw(raw);
        self.mem_watch_ids.push((wid, raw));
        Some(wid)
    }

    fn clear_watchpoint(&mut self, id: WatchId) -> bool {
        if let Some(pos) = self.mem_watch_ids.iter().position(|(w, _)| *w == id) {
            let (_, raw) = self.mem_watch_ids.remove(pos);
            self.sess.remove_mem_watch(raw);
            return true;
        }
        if let Some(pos) = self.value_watch_ids.iter().position(|(w, _)| *w == id) {
            let (_, raw) = self.value_watch_ids.remove(pos);
            self.sess.remove_value_watch(raw);
            return true;
        }
        false
    }

    fn set_value_watchpoint(
        &mut self,
        frame_from_top: usize,
        name: &str,
        _kind: WatchKind,
    ) -> Option<WatchId> {
        let (func, site) = self.sess.resolve_value_watch(frame_from_top, name)?;
        let raw = self.sess.add_value_watch(func, site);
        let wid = WatchId::from_raw(raw);
        self.value_watch_ids.push((wid, raw));
        Some(wid)
    }

    fn frame_pcs(&self) -> Vec<IrPc> {
        let m = self.sess.selected_module();
        self.sess
            .frames()
            .into_iter()
            .map(|pc| to_dap_pc(m, pc))
            .collect()
    }

    fn debug_info(&self, module: u32) -> Option<Arc<DebugInfo>> {
        self.sess.debug_info_for(module)
    }

    fn read_var(&self, frame_from_top: usize, name: &str, width: usize) -> Option<VarValue> {
        match self.sess.read_var(frame_from_top, name, width)? {
            BcVarValue::Bytes(b) => Some(VarValue::Bytes(b)),
            BcVarValue::Reg(r) => {
                let m = self.sess.selected_module();
                let di = self.sess.debug_info_for(m);
                let func = self
                    .sess
                    .frames()
                    .get(frame_from_top)
                    .map(|pc| pc.func)
                    .unwrap_or(0);
                Some(VarValue::Value(reg_to_value(
                    r,
                    di.as_deref(),
                    func,
                    name,
                    width,
                )))
            }
        }
    }

    fn var_addr(&self, frame_from_top: usize, name: &str) -> Option<u64> {
        self.sess.var_addr(frame_from_top, name)
    }

    fn read_window(&self, addr: u64, len: usize) -> Result<Vec<u8>, Trap> {
        self.sess.read_window(addr, len)
    }

    fn fault_addr(&self) -> Option<u64> {
        self.sess.fault_addr()
    }

    fn threads(&self) -> Vec<u64> {
        let list = self.sess.threads();
        let mut out: Vec<u64> = list
            .iter()
            .map(|t| self.task_id_for(t.domain, t.ctx))
            .collect();
        out.sort_unstable();
        out.dedup();
        out
    }

    fn select_task(&mut self, id: u64) -> bool {
        let list = self.sess.threads();
        if let Some(t) = list
            .iter()
            .find(|t| self.task_id_for(t.domain, t.ctx) == id)
        {
            return self.sess.select_thread(t.domain, t.ctx);
        }
        false
    }

    fn set_single_thread(&mut self, on: bool) {
        self.sess.set_single_thread(on);
    }

    fn blocked_on(&self) -> Vec<(u64, BlockedOn)> {
        self.sess.blocked_on()
    }

    fn stopped_task(&self) -> Option<u64> {
        let (dom, ctx) = self.sess.selected_thread();
        Some(self.task_id_for(dom, ctx))
    }

    fn turn(&self) -> u64 {
        self.sess.turn()
    }

    fn clock(&self) -> u64 {
        self.sess.turn()
    }

    fn supports_reverse(&self) -> bool {
        true
    }

    fn supports_watch(&self) -> bool {
        true
    }

    fn memory_map(&self) -> Option<Json> {
        let info = self.sess.mem_map_info()?;
        let declared = self.module.memory.map_or(0, |mc| 1u64 << mc.size_log2);
        let page = info.page_size.max(1);
        let mut pages = Vec::new();
        for run in &info.page_runs {
            let kind = match run.prot {
                PageProt::Ro => "ro",
                PageProt::Rw => "rw",
                PageProt::None => "unmapped",
            };
            let mut off = run.start;
            let end = run.start.saturating_add(run.len);
            while off < end {
                // Report explicit-state pages: guard/unmapped/ro anywhere, and `rw` grown pages
                // in the tail past `declared`.
                if kind != "rw" || off >= declared {
                    pages.push(Json::obj(vec![
                        ("base", Json::i(off as i64)),
                        ("kind", Json::s(kind)),
                    ]));
                }
                off = off.saturating_add(page);
            }
        }
        let mut fields = vec![
            ("pageSize", Json::i(info.page_size as i64)),
            ("mapped", Json::i(declared as i64)),
            ("reserved", Json::i(info.reserved as i64)),
            (
                "segments",
                Json::Arr(
                    self.module
                        .data
                        .iter()
                        .map(|d| {
                            Json::obj(vec![
                                ("offset", Json::i(d.offset as i64)),
                                ("len", Json::i(d.bytes.len() as i64)),
                                ("readonly", Json::Bool(d.readonly)),
                            ])
                        })
                        .collect(),
                ),
            ),
            ("pages", Json::Arr(pages)),
            (
                "stack",
                Json::obj(vec![
                    ("argsBase", Json::i(temen_ir::module_args_base() as i64)),
                    ("argsEnd", Json::i(temen_ir::module_args_end() as i64)),
                    ("stackPage", Json::i(temen_ir::POWERBOX_STACK_PAGE as i64)),
                    (
                        "stackReserve",
                        Json::i(temen_ir::POWERBOX_STACK_RESERVE as i64),
                    ),
                ]),
            ),
        ];
        if self.powerbox {
            let word = |off: u64| -> Option<i64> {
                let b = self.read_window(off, 8).ok()?;
                Some(i64::from_le_bytes(b.try_into().ok()?))
            };
            let scratch = temen_ir::module_null_guard();
            if let (Some(brk), Some(top)) = (
                word(scratch + temen_ir::POWERBOX_HEAP_BRK),
                word(scratch + temen_ir::POWERBOX_HEAP_TOP),
            ) {
                fields.push((
                    "heap",
                    Json::obj(vec![
                        ("base", Json::i(declared as i64)),
                        ("brk", Json::i(brk)),
                        ("top", Json::i(top)),
                    ]),
                ));
            }
        }
        Some(Json::obj(fields))
    }

    fn set_sched_trace(&mut self, on: bool) -> bool {
        self.sess.set_sched_trace(on);
        true
    }

    fn sched_trace_json(&self, from: usize) -> Option<Json> {
        let tape = self.sess.sched_trace()?;
        use SchedTraceEvent as E;
        Some(Json::Arr(
            tape.get(from..)
                .unwrap_or_default()
                .iter()
                .map(|e| match e {
                    E::Turn { turn, task } => Json::obj(vec![
                        ("kind", Json::s("turn")),
                        ("turn", Json::i(*turn as i64)),
                        ("task", Json::i(*task as i64)),
                    ]),
                    E::ParkJoin { turn, task, child } => Json::obj(vec![
                        ("kind", Json::s("parkJoin")),
                        ("turn", Json::i(*turn as i64)),
                        ("task", Json::i(*task as i64)),
                        ("child", Json::i(*child as i64)),
                    ]),
                    E::ParkWait { turn, task, key } => Json::obj(vec![
                        ("kind", Json::s("parkWait")),
                        ("turn", Json::i(*turn as i64)),
                        ("task", Json::i(*task as i64)),
                        ("key", Json::i(*key as i64)),
                    ]),
                    E::WakeNotify { turn, waker, wakee } => Json::obj(vec![
                        ("kind", Json::s("wakeNotify")),
                        ("turn", Json::i(*turn as i64)),
                        ("waker", Json::i(*waker as i64)),
                        ("wakee", Json::i(*wakee as i64)),
                    ]),
                    E::WakeJoin { turn, waker, wakee } => Json::obj(vec![
                        ("kind", Json::s("wakeJoin")),
                        ("turn", Json::i(*turn as i64)),
                        ("waker", Json::i(*waker as i64)),
                        ("wakee", Json::i(*wakee as i64)),
                    ]),
                    E::WakeTimeout { turn, task } => Json::obj(vec![
                        ("kind", Json::s("wakeTimeout")),
                        ("turn", Json::i(*turn as i64)),
                        ("task", Json::i(*task as i64)),
                    ]),
                    E::Spawn { turn, parent, task } => Json::obj(vec![
                        ("kind", Json::s("spawn")),
                        ("turn", Json::i(*turn as i64)),
                        ("parent", Json::i(*parent as i64)),
                        ("task", Json::i(*task as i64)),
                    ]),
                    E::Call {
                        turn,
                        task,
                        module,
                        func,
                    } => {
                        let name = self
                            .sess
                            .debug_info_for(*module as u32)
                            .and_then(|di| bc_func_name(&di, *func).map(str::to_string))
                            .unwrap_or_else(|| format!("#{func}"));
                        Json::obj(vec![
                            ("kind", Json::s("call")),
                            ("turn", Json::i(*turn as i64)),
                            ("task", Json::i(*task as i64)),
                            ("func", Json::s(name)),
                        ])
                    }
                    E::Return { turn, task } => Json::obj(vec![
                        ("kind", Json::s("return")),
                        ("turn", Json::i(*turn as i64)),
                        ("task", Json::i(*task as i64)),
                    ]),
                    E::Join { turn, task, child } => Json::obj(vec![
                        ("kind", Json::s("join")),
                        ("turn", Json::i(*turn as i64)),
                        ("task", Json::i(*task as i64)),
                        ("child", Json::i(*child as i64)),
                    ]),
                })
                .collect(),
        ))
    }

    fn write_window(&mut self, addr: u64, bytes: &[u8]) -> bool {
        self.sess.record_write_window(addr, bytes)
    }

    fn write_var(&mut self, frame_from_top: usize, name: &str, value: i64, width: usize) -> bool {
        self.sess.write_var(frame_from_top, name, value, width)
    }

    fn focus_last_ran(&mut self) {
        let now = self.sess.turn();
        if let Some(last) = self
            .sess
            .stoppable_history()
            .iter()
            .rev()
            .find(|e| e.turn < now)
        {
            self.select_task(last.task);
        }
    }

    fn force_switch(&mut self, target: Option<usize>) -> Option<usize> {
        let chosen = self.sess.force_switch(target.map(|t| t as u64))?;
        Some(chosen as usize)
    }

    fn set_access_sink(&mut self, sink: SharedSink) -> bool {
        BytecodeBackend::set_access_sink(self, sink);
        true
    }

    fn set_sched_sink(&mut self, sink: SharedSchedSink) -> bool {
        BytecodeBackend::set_sched_sink(self, sink);
        true
    }

    fn set_rewind_sink(&mut self, sink: SharedRewindSink) -> bool {
        BytecodeBackend::set_rewind_sink(self, sink);
        true
    }

    fn provide_stdin(&mut self, bytes: &[u8]) -> bool {
        if !self.block_stdin {
            return false;
        }
        let Some(ref pb) = self.pb else {
            return false;
        };
        pb.provide_stdin(bytes, Some(self.sess.wait_index()));
        true
    }

    fn provide_cap(&mut self, id: u64, value: i64) -> bool {
        self.hub
            .provide_cap(id, value, Some(self.sess.wait_index()))
    }

    fn cap_park_request(&self) -> Option<(String, u32, Vec<i64>)> {
        let req = self.hub.pending_request()?;
        Some((req.name, req.op, req.args))
    }

    fn stdout(&self) -> Cow<'_, [u8]> {
        match &self.pb {
            Some(pb) => Cow::Owned(pb.stdout()),
            None => Cow::Borrowed(&[]),
        }
    }

    fn stderr(&self) -> Cow<'_, [u8]> {
        match &self.pb {
            Some(pb) => Cow::Owned(pb.stderr()),
            None => Cow::Borrowed(&[]),
        }
    }

    fn fs_image(&self) -> Vec<u8> {
        match &self.vm_fs {
            Some(fs) => fs.image(),
            None => temen_fs::encode_image(&[], &[]),
        }
    }
}
