//! The **debuggee backend seam** (DEBUGGING.md G3).
//!
//! `BytecodeBackend` drives `temen_runtime::RuntimeDebugSession` (`Engine::Bytecode` +
//! `DomainWorld` + `StdPowerbox` + `DeclaredCapHub` + `temen_fs::MemFsHandle`), all
//! `#![forbid(unsafe_code)]` and `wasm32`/`wasm64`-clean (`default-features = false`).
//!
//! `impl Debuggee for Inspector` remains as a thin compatibility adapter for the `"treewalk"`
//! launch mode until Stage 3c retires `temen-interp`'s old runtime.

use std::borrow::Cow;
use std::sync::{Arc, Mutex};

use temen_bytecode::debug::{
    func_name as bc_func_name, source_loc as bc_source_loc, IrPc as BcIrPc, VarValue as BcVarValue,
    WatchKind as BcWatchKind,
};
use temen_fs::{FsSeed, MemFsHandle};
use temen_interp::{
    Inspector, IrPc, SourceLoc, Stop, StopReason, Trap, Value, VarValue, WatchId, WatchKind,
};
use temen_ir::{DebugInfo, Encoding, FuncIdx, Inst, Module, TypeDef, ValType};
use temen_kernel::{ContextExit, DomainId, Limits, PageProt, Trap as KernelTrap};
use temen_runtime::debug::{
    AccessSinkFn, BlockedOn, DebugStop, JournalPolicy, MemEvent, SchedSinkFn, SchedTraceEvent,
    CHECKPOINT_STRIDE as RT_CHECKPOINT_STRIDE,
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

fn module_spawns_threads(m: &Module) -> bool {
    m.funcs.iter().any(|f| {
        f.blocks.iter().any(|b| {
            b.insts
                .iter()
                .any(|i| matches!(i, Inst::ThreadSpawn { .. }))
        })
    })
}

fn value_to_i64(v: Value) -> i64 {
    match v {
        Value::I32(x) => x as i64,
        Value::I64(x) => x,
        Value::F32(x) => x.to_bits() as i64,
        Value::F64(x) => x.to_bits() as i64,
        Value::Ref(x) => x as i64,
        Value::V128(b) => i64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]),
    }
}

fn raw_to_value(raw: i64, ty: Option<ValType>) -> Value {
    match ty {
        Some(ValType::I32) => Value::I32(raw as i32),
        Some(ValType::F32) => Value::F32(f32::from_bits(raw as u32)),
        Some(ValType::F64) => Value::F64(f64::from_bits(raw as u64)),
        Some(ValType::Ref) => Value::Ref(raw as u64),
        _ => Value::I64(raw),
    }
}

fn map_trap(t: KernelTrap) -> Trap {
    match t {
        KernelTrap::OutOfFuel => Trap::OutOfFuel,
        KernelTrap::DivByZero => Trap::DivByZero,
        KernelTrap::IntOverflow => Trap::IntOverflow,
        KernelTrap::MemoryFault => Trap::MemoryFault,
        KernelTrap::StackOverflow => Trap::StackOverflow,
        KernelTrap::IndirectCallType => Trap::IndirectCallType,
        KernelTrap::Unreachable => Trap::Unreachable,
        KernelTrap::BadConversion => Trap::BadConversion,
        KernelTrap::CapFault => Trap::CapFault,
        KernelTrap::Exit(c) => Trap::Exit(c),
        KernelTrap::ThreadFault | KernelTrap::FiberFault | KernelTrap::Malformed => Trap::CapFault,
        KernelTrap::Killed => Trap::OutOfFuel,
    }
}

fn to_bc_watch_kind(k: WatchKind) -> BcWatchKind {
    match k {
        WatchKind::Read => BcWatchKind::Read,
        WatchKind::Write => BcWatchKind::Write,
        WatchKind::ReadWrite => BcWatchKind::ReadWrite,
    }
}

fn to_interp_pc(module: u32, pc: BcIrPc) -> IrPc {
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

fn reg_to_value(
    r: temen_bytecode::Reg,
    di: Option<&DebugInfo>,
    func: u32,
    name: &str,
    width: usize,
) -> Value {
    if let Some(di) = di {
        if let Some(v) = di
            .vars
            .iter()
            .find(|v| (v.func == func || v.func == u32::MAX) && v.name == name)
        {
            if let Some(tid) = v.type_id {
                if let Some(TypeDef::Base { encoding, size, .. }) = di.types.get(tid as usize) {
                    match (encoding, *size) {
                        (Encoding::Float, 4) => return Value::F32(r.f32()),
                        (Encoding::Float, 8) => return Value::F64(r.f64()),
                        (_, 1..=4) => return Value::I32(r.i32()),
                        (_, 16) => return Value::V128(r.0.to_le_bytes()),
                        _ => return Value::I64(r.i64()),
                    }
                }
            }
            match v.ty.as_str() {
                "float" | "f32" => return Value::F32(r.f32()),
                "double" | "f64" => return Value::F64(r.f64()),
                "v128" => return Value::V128(r.0.to_le_bytes()),
                "i32" | "int" | "unsigned int" | "signed int" => return Value::I32(r.i32()),
                _ => {}
            }
        }
    }
    match width {
        16 => Value::V128(r.0.to_le_bytes()),
        4 => Value::I32(r.i32()),
        _ => Value::I64(r.i64()),
    }
}

/// The ~20 debug operations `DapServer` drives, abstracted behind a trait so `BytecodeBackend`
/// (`temen-runtime::RuntimeDebugSession`) and the legacy `Inspector` share one DAP server.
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

/// Legacy tree-walker backend (`engine: "treewalk"`), retained strictly until Stage 3c retires
/// `temen-interp::Inspector`.
impl Debuggee for Inspector {
    fn run_until_stop(&mut self) -> Stop {
        Inspector::run_until_stop(self)
    }
    fn step(&mut self) -> Stop {
        Inspector::step(self)
    }
    fn step_over(&mut self) -> Stop {
        Inspector::step_over(self)
    }
    fn step_out(&mut self) -> Stop {
        Inspector::step_out(self)
    }
    fn step_back(&mut self) -> Stop {
        Inspector::step_back(self)
    }
    fn seek(&mut self, t: u64) -> Stop {
        Inspector::seek(self, t)
    }
    fn set_breakpoint(&mut self, pc: IrPc) {
        Inspector::set_breakpoint(self, pc)
    }
    fn clear_breakpoint(&mut self, pc: IrPc) -> bool {
        Inspector::clear_breakpoint(self, pc)
    }
    fn set_line_breakpoints(&mut self, file: &str, lines: Vec<u32>) -> Vec<Option<u32>> {
        Inspector::set_line_breakpoints(self, file, lines)
    }
    fn set_watchpoint(&mut self, addr: u64, len: u64, kind: WatchKind) -> Option<WatchId> {
        Some(Inspector::set_watchpoint(self, addr, len, kind))
    }
    fn clear_watchpoint(&mut self, id: WatchId) -> bool {
        Inspector::clear_watchpoint(self, id)
    }
    fn set_value_watchpoint(
        &mut self,
        frame_from_top: usize,
        name: &str,
        kind: WatchKind,
    ) -> Option<WatchId> {
        Inspector::set_value_watchpoint(self, frame_from_top, name, kind)
    }
    fn frame_pcs(&self) -> Vec<IrPc> {
        Inspector::frame_pcs(self)
    }
    fn debug_info(&self, module: u32) -> Option<Arc<DebugInfo>> {
        Inspector::debug_info(self, module)
    }
    fn read_var(&self, frame_from_top: usize, name: &str, width: usize) -> Option<VarValue> {
        Inspector::read_var(self, frame_from_top, name, width)
    }
    fn var_addr(&self, frame_from_top: usize, name: &str) -> Option<u64> {
        Inspector::var_addr(self, frame_from_top, name)
    }
    fn read_window(&self, addr: u64, len: usize) -> Result<Vec<u8>, Trap> {
        Inspector::read_window(self, addr, len)
    }
    fn fault_addr(&self) -> Option<u64> {
        Inspector::fault_addr(self)
    }
    fn threads(&self) -> Vec<u64> {
        Inspector::threads(self)
    }
    fn select_task(&mut self, id: u64) -> bool {
        Inspector::select_task(self, id)
    }
    fn stopped_task(&self) -> Option<u64> {
        Inspector::stopped_task(self)
    }
    fn turn(&self) -> u64 {
        Inspector::turn(self)
    }
    fn clock(&self) -> u64 {
        Inspector::clock(self)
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
    journaling: bool,
    undo_steps: usize,
    replay_steps: usize,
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
                        b.insts.iter().any(|inst| match inst {
                            Inst::CallSym(c) => {
                                module
                                    .imports
                                    .get(c.import as usize)
                                    .is_some_and(|im| im.name == *name)
                                    && matches!(
                                        module.types.get(c.sig as usize),
                                        Some(temen_ir::TypeEntry::Func(ft))
                                            if ft.results.as_slice() != [ValType::I64]
                                    )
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

        let mut sess = RuntimeDebugSession::new(engine, func, &raw_args, cfg).ok()?;
        let root_domain = sess.root_world().domain.id;
        sess.set_lowest_index_sched(true);
        sess.set_sched_seed(seed);
        sess.set_journal_armed(true);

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
            journaling: true,
            undo_steps: 0,
            replay_steps: 0,
        })
    }

    pub fn set_access_sink(&mut self, sink: SharedSink) {
        self.sess.set_access_sink(Some(wrap_sink(&sink)));
    }

    pub fn set_sched_sink(&mut self, sink: SharedSchedSink) {
        self.sess.set_sched_sink(Some(wrap_sched_sink(&sink)));
    }

    pub fn set_journaling(&mut self, on: bool) {
        self.journaling = on;
        self.sess.set_journal_armed(on);
    }

    pub fn set_journal_policy(&mut self, policy: JournalPolicy) {
        self.sess.set_journal_policy(policy);
    }

    pub fn backward_counts(&self) -> (usize, usize) {
        (self.undo_steps, self.replay_steps)
    }

    pub fn checkpoint_count(&self) -> usize {
        self.sess.checkpoint_count()
    }

    pub fn checkpoint_refusal(&self) -> Option<temen_interp::moment::Refusal> {
        None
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
            ContextExit::Trapped(t) => Stop::Finished(Err(map_trap(*t))),
        }
    }

    fn current_pc(&self) -> Option<IrPc> {
        let pc = self.sess.current_ir_pc()?;
        Some(to_interp_pc(self.sess.selected_module(), pc))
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
                pc: to_interp_pc(self.sess.selected_module(), pc),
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
        if self.journaling && self.sess.can_undo_to(target) && self.sess.undo_to(target) {
            self.undo_steps += 1;
        } else {
            self.replay_steps += 1;
            let _ = self.sess.seek(target);
        }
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
        let Some(&(_, task, _, _)) = history.iter().rev().find(|&&(t, ..)| t < now) else {
            return self.rewind_to(0);
        };
        let live = self.select_task(task) && self.sess.exited().is_none();
        let now_depth = self.sess.frames().len();
        let target = self
            .sess
            .stoppable_history()
            .iter()
            .rev()
            .find(|&&(c, t, d, sourced)| {
                c < now && t == task && if live { d <= now_depth } else { sourced }
            })
            .map_or(0, |&(c, ..)| c);
        self.rewind_to(target)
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
        let raw = self.sess.add_mem_watch(addr, len, to_bc_watch_kind(kind));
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
            .map(|pc| to_interp_pc(m, pc))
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
        self.sess.read_window(addr, len).map_err(map_trap)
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
        if let Some(&(_, task, _, _)) = self
            .sess
            .stoppable_history()
            .iter()
            .rev()
            .find(|&&(t, ..)| t < now)
        {
            self.select_task(task);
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
