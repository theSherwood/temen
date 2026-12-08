//! Shared `temen-runtime` test harness for `crates/temen-durable/tests/`.
#![allow(dead_code)]

use std::sync::{Arc, Mutex};
use temen_ir::durable_abi::ShadowArena;
use temen_ir::{cap_id, handles, Module};
use temen_kernel::{
    CapOutcome, ContextExit, ContextId, DomainId, GuestMem, Limits, SvcReply, SvcReplySlot, Trap,
};
use temen_runtime::{
    compile_bytecode, run, thaw_artifact, thaw_with_args, CapHandler, CapRouter,
    DurableFreezeHarvest, GrantKind, InitialGrant, InitialSvcRequest, OnDomainCreated, RunConfig,
    RunMode, RunOutput, StdPowerbox, ThawFiberSeed, ThawSeed, ThawThreadSeed, STD_HANDLE_CLOCK,
    STD_HANDLE_STDIN, STD_HANDLE_STDOUT,
};
use temen_snapshot::runtime::{decode_runtime_artifact, RuntimeArtifact, RuntimeSnapshotError};

type HostProcFn =
    dyn Fn(u32, &[i64], Option<&dyn GuestMem>) -> Result<Vec<i64>, Trap> + Send + Sync;

struct ClosureProcCap(Arc<HostProcFn>);

impl CapHandler for ClosureProcCap {
    fn call(
        &self,
        _domain: DomainId,
        _ctx: ContextId,
        _handle: i32,
        _type_id: u32,
        op: u32,
        args: &[i64],
        mem: Option<&dyn GuestMem>,
    ) -> CapOutcome {
        match (self.0)(op, args, mem) {
            Ok(v) => CapOutcome::Ready(v),
            Err(t) => CapOutcome::Trap(t),
        }
    }
}

pub struct TestHost {
    pub std_pb: Arc<StdPowerbox>,
    grants: Vec<InitialGrant>,
    proc_caps: Vec<(i32, Arc<dyn CapHandler>)>,
    next_proc_inner: i32,
    next_pipe_group: u64,
    pub durable: Option<bool>,
    on_domain_created: Option<OnDomainCreated>,
    initial_thaw: Option<ThawSeed>,
    initial_svc: Vec<InitialSvcRequest>,
}

impl Default for TestHost {
    fn default() -> Self {
        Self::new()
    }
}

impl TestHost {
    pub fn new() -> Self {
        let std_pb = StdPowerbox::new(Vec::new());
        std_pb.set_stepping_clock_ns(0, 1);
        Self {
            std_pb,
            grants: Vec::new(),
            proc_caps: Vec::new(),
            next_proc_inner: 100,
            next_pipe_group: 1,
            durable: None,
            on_domain_created: None,
            initial_thaw: None,
            initial_svc: Vec::new(),
        }
    }

    pub fn set_clock_ns(&self, ns: i64) {
        self.std_pb.set_stepping_clock_ns(ns, 1);
    }

    pub fn clock_ns(&self) -> i64 {
        self.std_pb.current_clock_ns()
    }

    pub fn stdout(&self) -> Vec<u8> {
        self.std_pb.stdout()
    }

    pub fn set_stdin_blocking(&self, blocking: bool) {
        self.std_pb.set_stdin_blocking(blocking);
    }

    pub fn push_stdin(&self, bytes: &[u8]) {
        self.std_pb.provide_stdin(bytes, None);
    }

    pub fn set_durable(&mut self, durable: bool) {
        self.durable = Some(durable);
    }

    pub fn set_on_domain_created(&mut self, cb: OnDomainCreated) {
        self.on_domain_created = Some(cb);
    }

    pub fn set_thaw(&mut self, seed: ThawSeed) {
        self.initial_thaw = Some(seed);
    }

    fn push_grant(&mut self, name: &str, kind: GrantKind) -> i32 {
        let slot = self.grants.len();
        self.grants.push(InitialGrant {
            name: name.to_string(),
            kind,
        });
        handles::pack(slot as u32, 1)
    }

    pub fn grant_clock(&mut self) -> i32 {
        let name = if self.grants.iter().any(|g| g.name == "clock") {
            format!("clock_{}", self.grants.len())
        } else {
            "clock".to_string()
        };
        self.push_grant(
            &name,
            GrantKind::Host {
                type_id: cap_id::CLOCK,
                inner_handle: STD_HANDLE_CLOCK,
            },
        )
    }

    pub fn grant_stdout(&mut self) -> i32 {
        let name = if self.grants.iter().any(|g| g.name == "stdout") {
            format!("stdout_{}", self.grants.len())
        } else {
            "stdout".to_string()
        };
        self.push_grant(
            &name,
            GrantKind::Host {
                type_id: cap_id::STREAM,
                inner_handle: STD_HANDLE_STDOUT,
            },
        )
    }

    pub fn grant_stdin(&mut self) -> i32 {
        let name = if self.grants.iter().any(|g| g.name == "stdin") {
            format!("stdin_{}", self.grants.len())
        } else {
            "stdin".to_string()
        };
        self.push_grant(
            &name,
            GrantKind::Host {
                type_id: cap_id::STREAM,
                inner_handle: STD_HANDLE_STDIN,
            },
        )
    }

    /// Returns `(write_handle, read_handle)`, matching the historical `grant_pipe` order.
    pub fn grant_pipe(&mut self) -> (i32, i32) {
        let grp = self.next_pipe_group;
        self.next_pipe_group += 1;
        let w = self.push_grant(
            &format!("pipe_w_{grp}"),
            GrantKind::PipeEnd {
                pipe_group: grp,
                is_write: true,
                cap: 0,
            },
        );
        let r = self.push_grant(
            &format!("pipe_r_{grp}"),
            GrantKind::PipeEnd {
                pipe_group: grp,
                is_write: false,
                cap: 0,
            },
        );
        (w, r)
    }

    pub fn grant_host_proc<F>(&mut self, f: F) -> i32
    where
        F: Fn(u32, &[i64], Option<&dyn GuestMem>) -> Result<Vec<i64>, Trap> + Send + Sync + 'static,
    {
        let inner = self.next_proc_inner;
        self.next_proc_inner += 1;
        self.proc_caps
            .push((inner, Arc::new(ClosureProcCap(Arc::new(f)))));
        self.push_grant(
            &format!("proc_{inner}"),
            GrantKind::Host {
                type_id: cap_id::GUEST_IMPL_BASE,
                inner_handle: inner,
            },
        )
    }

    pub fn svc_enqueue(
        &mut self,
        export_idx: u32,
        op: u32,
        args: Vec<i64>,
    ) -> Arc<Mutex<Option<Arc<SvcReplySlot>>>> {
        let cell = Arc::new(Mutex::new(None));
        self.initial_svc.push(InitialSvcRequest {
            export_idx,
            op,
            args,
            reply_slot: Arc::clone(&cell),
        });
        cell
    }

    pub fn build_config(
        &mut self,
        fuel: u64,
        win: Option<&[u8]>,
        reserved_log2: Option<u8>,
    ) -> RunConfig {
        let mut router = CapRouter::new();
        for (inner, handler) in &self.proc_caps {
            router.route_handle(cap_id::GUEST_IMPL_BASE, *inner, Arc::clone(handler));
        }
        router.with_fallback(Arc::clone(&self.std_pb) as Arc<dyn CapHandler>);

        RunConfig {
            mode: RunMode::Cooperative,
            limits: Limits {
                fuel,
                ..Limits::default()
            },
            caps: Arc::new(router),
            initial_grants: self.grants.clone(),
            strict_powerbox: !self.grants.is_empty(),
            reserved_size_log2: reserved_log2,
            init_mem: win.map(|w| w.to_vec()),
            durable_run: self.durable,
            on_domain_created: self.on_domain_created.clone(),
            initial_thaw: self.initial_thaw.take(),
            initial_svc_requests: std::mem::take(&mut self.initial_svc),
            ..RunConfig::default()
        }
    }

    pub fn run_capture(
        &mut self,
        m: &Module,
        entry: u32,
        args: &[i64],
        fuel: u64,
        win: &[u8],
        reserved_log2: u8,
    ) -> CaptureOutcome {
        let engine = compile_bytecode(m).expect("compile_bytecode");
        let cfg = self.build_config(fuel, Some(win), Some(reserved_log2));
        let out = run(engine, entry, args, cfg);
        let res = exit_to_result(&out.exit);
        let captured = capture_window(&out, win.len());
        (res, captured, out)
    }

    pub fn run_plain(
        &mut self,
        m: &Module,
        entry: u32,
        args: &[i64],
        fuel: u64,
    ) -> Result<Vec<i64>, Trap> {
        let engine = compile_bytecode(m).expect("compile_bytecode");
        let cfg = self.build_config(fuel, None, None);
        let out = run(engine, entry, args, cfg);
        exit_to_result(&out.exit)
    }

    pub fn thaw_bytes(
        &mut self,
        m: &Module,
        entry: u32,
        args: &[i64],
        fuel: u64,
        snap: &[u8],
    ) -> Result<CaptureOutcome, RuntimeSnapshotError> {
        let engine = compile_bytecode(m).expect("compile_bytecode");
        let cfg = self.build_config(fuel, None, None);
        let out = thaw_with_args(engine, [0u8; 32], entry, args, snap, cfg)?;
        let res = exit_to_result(&out.exit);
        let len = m.memory.map_or(0, |mem| 1usize << mem.size_log2);
        let captured = capture_window(&out, len);
        Ok((res, captured, out))
    }

    pub fn thaw_art(
        &mut self,
        m: &Module,
        entry: u32,
        args: &[i64],
        fuel: u64,
        art: RuntimeArtifact,
    ) -> Result<CaptureOutcome, RuntimeSnapshotError> {
        let engine = compile_bytecode(m).expect("compile_bytecode");
        let cfg = self.build_config(fuel, None, None);
        let out = thaw_artifact(engine, entry, args, art, cfg)?;
        let res = exit_to_result(&out.exit);
        let len = m.memory.map_or(0, |mem| 1usize << mem.size_log2);
        let captured = capture_window(&out, len);
        Ok((res, captured, out))
    }
}

pub type CaptureOutcome = (Result<Vec<i64>, Trap>, Vec<u8>, RunOutput);

pub fn exit_to_result(exit: &ContextExit) -> Result<Vec<i64>, Trap> {
    match exit {
        ContextExit::Returned(v) => Ok(v.clone()),
        ContextExit::Trapped(t) => Err(*t),
        ContextExit::Exited(code) => Err(Trap::Exit(*code)),
    }
}

pub fn capture_window(out: &RunOutput, len: usize) -> Vec<u8> {
    let mut buf = vec![0u8; len];
    let Some(ref mem) = out.memory else {
        return buf;
    };
    let page = mem.page_size().max(4096) as usize;
    let total = len.min(mem.window_size() as usize);
    let mut off = 0usize;
    while off < total {
        let chunk = (total - off).min(page);
        let _ = mem.read_bytes(off as u64, &mut buf[off..off + chunk]);
        off += chunk;
    }
    buf
}

pub fn shadow_slot_for_sp(shadow: ShadowArena, sp: u64) -> u32 {
    if sp < shadow.base || sp >= shadow.end {
        return 0;
    }
    ((sp - shadow.base) / shadow.stride) as u32
}

pub fn thaw_seed_from_harvest(h: &DurableFreezeHarvest, shadow: ShadowArena) -> ThawSeed {
    ThawSeed {
        rewind_root: false,
        child_generations: h.child_generations.clone(),
        fibers: h
            .fibers
            .iter()
            .map(|f| ThawFiberSeed {
                slot: f.slot as u32,
                gen: f.generation as u32,
                entry_func: f.func,
                arg0: f.arg0,
                durable_slot: shadow_slot_for_sp(shadow, f.shadow_sp),
                sp: f.shadow_sp,
                consumed: f.consumed,
            })
            .collect(),
        threads: h
            .threads
            .iter()
            .map(|t| ThawThreadSeed {
                task: t.task,
                parent_task: t.parent_task,
                slot: t.slot as u32,
                gen: h.child_generations.get(t.slot).copied().unwrap_or(1),
                joinable: t.joinable,
                entry_func: t.func as u32,
                arg0: t.args.first().copied().unwrap_or(0),
                arg1: t.args.get(1).copied().unwrap_or(0),
                durable_slot: shadow_slot_for_sp(shadow, t.shadow_sp),
                sp: t.shadow_sp,
                completed: t.completed_result,
            })
            .collect(),
        detached: Vec::new(),
    }
}

pub fn decode_snap(out: &RunOutput) -> RuntimeArtifact {
    decode_runtime_artifact(out.snapshot.as_ref().expect("snapshot captured"))
        .expect("valid v56 RuntimeArtifact")
}

pub fn svc_reply(cell: &Arc<Mutex<Option<Arc<SvcReplySlot>>>>) -> Option<SvcReply> {
    let slot = cell.lock().unwrap().clone()?;
    slot.take()
}
