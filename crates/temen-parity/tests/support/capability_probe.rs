//! **The shared capability probe** — one fixture, both axis conformance tests (#1413).
//!
//! `axis_conformance.rs` asks what each of the run-mode matrix's runners does with each powerbox
//! capability's ops, held to the reference pump (the `backend`, `concurrency`, `debugger` and
//! `durability` axes); `code_origin_conformance.rs` asks whether the same ops answer the same way
//! when the caller is a §22 guest-JIT **unit** rather than the host-translated base module. Both
//! need the identical scaffolding — how to mint a handle for each capability, which ops its ABI
//! declares, and how to build a one-call module around them — so that scaffolding lives here once
//! and each test supplies only its own runs and verdict vocabulary.
//!
//! That is INVARIANTS #15 applied to the matrix's own machinery: the row set is a *parameter* of
//! one structure, not a copy per column.

#![allow(dead_code)]

use std::any::Any;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use temen_ir::{cap_id, handles};
use temen_kernel::{
    CapOutcome, ContextId, DomainControl, DomainId, GuestMem, Limits, SharedBacking, TrustSet,
    WaitIndex, WaitableId,
};
use temen_parity::compat::Capability;
use temen_runtime::region::{PipeEndHandle, PipeState};
use temen_runtime::{
    compile_bytecode, CapHandler, CapRouter, CompiledLibrary, Engine, GrantKind, InitialGrant,
    InitialSvcRequest, JitDurableMode, JitGrantConfig, LinkedProgram, RegionFactory, RunConfig,
    RunMode, RuntimeSharedRegion, StdPowerbox, STD_HANDLE_CLOCK, STD_HANDLE_EXIT, STD_HANDLE_STDIN,
    STD_HANDLE_STDOUT,
};

pub fn a_module() -> temen_ir::Module {
    let m = temen_text::parse_module(
        "memory 15\nfunc (i64) -> (i64) {\nblock 0 (v0: i64) {\n  return v0\n  }\n}\n",
    )
    .expect("parse");
    temen_verify::verify_module(&m).expect("verify");
    m
}

/// Native `temen-runtime` powerbox builder shared by `capability_probe.rs`, `run_probes.rs`, and
/// `runners.rs` (INVARIANTS #15).
pub struct ProbeBox {
    pub std_pb: Arc<StdPowerbox>,
    pub grants: Vec<InitialGrant>,
    pub router_entries: Vec<(u32, i32, Arc<dyn CapHandler>)>,
    pub initial_svc_requests: Vec<InitialSvcRequest>,
    pub region_factory: Option<RegionFactory>,
    pub on_domain_created: Vec<Arc<dyn Fn(DomainId, DomainControl) + Send + Sync>>,
    pub keep_alive: Vec<Box<dyn Any + Send + Sync>>,
    pub external_wake: bool,
    pub durable_run: Option<bool>,
    pub reserved_size_log2: Option<u8>,
    pub init_mem: Option<Vec<u8>>,
    pub module_digest: Option<[u8; 32]>,
    pub fuel: u64,
    next_inner: i32,
    next_pipe_group: u64,
}

impl Default for ProbeBox {
    fn default() -> Self {
        Self::new()
    }
}

impl ProbeBox {
    pub fn new() -> Self {
        Self {
            std_pb: StdPowerbox::new(Vec::new()),
            grants: Vec::new(),
            router_entries: Vec::new(),
            initial_svc_requests: Vec::new(),
            region_factory: Some(Arc::new(temen_run::new_runtime_shared_region)),
            on_domain_created: Vec::new(),
            keep_alive: Vec::new(),
            external_wake: false,
            durable_run: None,
            reserved_size_log2: None,
            init_mem: None,
            module_digest: None,
            fuel: 50_000_000,
            next_inner: 100,
            next_pipe_group: 1,
        }
    }

    pub fn push_grant(&mut self, name: impl Into<String>, kind: GrantKind) -> i32 {
        let slot = self.grants.len() as u32;
        self.grants.push(InitialGrant {
            name: name.into(),
            kind,
        });
        handles::pack(slot, 1)
    }

    pub fn grant_stdout(&mut self) -> i32 {
        self.push_grant(
            "stdout",
            GrantKind::Host {
                type_id: cap_id::STREAM,
                inner_handle: STD_HANDLE_STDOUT,
            },
        )
    }

    pub fn grant_stdin(&mut self) -> i32 {
        self.push_grant(
            "stdin",
            GrantKind::Host {
                type_id: cap_id::STREAM,
                inner_handle: STD_HANDLE_STDIN,
            },
        )
    }

    pub fn grant_exit(&mut self) -> i32 {
        self.push_grant(
            "exit",
            GrantKind::Host {
                type_id: cap_id::EXIT,
                inner_handle: STD_HANDLE_EXIT,
            },
        )
    }

    pub fn grant_clock(&mut self) -> i32 {
        self.push_grant(
            "clock",
            GrantKind::Host {
                type_id: cap_id::CLOCK,
                inner_handle: STD_HANDLE_CLOCK,
            },
        )
    }

    pub fn grant_pipe(&mut self) -> (i32, i32) {
        let grp = self.next_pipe_group;
        self.next_pipe_group += 1;
        let r = self.push_grant(
            format!("pipe_r_{grp}"),
            GrantKind::PipeEnd {
                pipe_group: grp,
                is_write: false,
                cap: 0,
            },
        );
        let w = self.push_grant(
            format!("pipe_w_{grp}"),
            GrantKind::PipeEnd {
                pipe_group: grp,
                is_write: true,
                cap: 0,
            },
        );
        (r, w)
    }

    /// Grant the read end of a pipe whose write end is held outside the domain (cut boundary).
    pub fn grant_external_input_pipe(&mut self) -> i32 {
        let waits = Arc::new(WaitIndex::new(None));
        let pipe = PipeState::new(
            0x7fff_0000 + self.next_pipe_group,
            4096,
            WaitableId(0x7000_0001),
            WaitableId(0x7000_0002),
            waits,
        );
        self.next_pipe_group += 1;
        let r_end = PipeEndHandle::new(Arc::clone(&pipe), false);
        let w_end = PipeEndHandle::new(pipe, true);
        self.keep_alive.push(Box::new(w_end));
        self.push_grant("ext_pipe_r", GrantKind::SharedPipeEnd(r_end))
    }

    pub fn grant_address_space(&mut self, base: u64, size: u64) -> i32 {
        self.push_grant("memory", GrantKind::AddressSpace { base, size })
    }

    pub fn grant_instantiator(&mut self) -> i32 {
        self.push_grant("instantiator", GrantKind::Instantiator)
    }

    pub fn grant_budget(&mut self, limits: Limits) -> i32 {
        self.push_grant("budget", GrantKind::BudgetLimits(limits))
    }

    pub fn grant_module(&mut self, eng: Engine, durable_attested: bool) -> i32 {
        let kind = if durable_attested {
            GrantKind::Module(eng)
        } else {
            GrantKind::NonDurableModule(eng)
        };
        self.push_grant("module", kind)
    }

    pub fn grant_module_loader(&mut self) -> i32 {
        self.push_grant("loader", GrantKind::ModuleLoader)
    }

    pub fn grant_attester(&mut self) -> i32 {
        self.push_grant(
            "attester",
            GrantKind::Attester(TrustSet::parse_lines(b"*").expect("wildcard trust set")),
        )
    }

    pub fn grant_freeze_authority(&mut self) -> i32 {
        self.push_grant("freeze_authority", GrantKind::FreezeAuthority)
    }

    pub fn grant_compiled_library(&mut self, name: impl Into<String>, lib: CompiledLibrary) -> i32 {
        self.push_grant(name, GrantKind::CompiledLibrary(lib))
    }

    pub fn grant_linked_program(
        &mut self,
        name: impl Into<String>,
        prog: Arc<LinkedProgram>,
    ) -> i32 {
        self.push_grant(name, GrantKind::LinkedProgram(prog))
    }

    pub fn grant_shared_region(&mut self, region: Arc<RuntimeSharedRegion>) -> i32 {
        self.push_grant("region", GrantKind::SharedRegion(region))
    }

    pub fn grant_jit(&mut self, cfg: JitGrantConfig) -> i32 {
        self.push_grant("jit", GrantKind::Jit(cfg))
    }

    pub fn grant_jit_code(&mut self, jit_name: impl Into<String>, blob: Vec<u8>) -> i32 {
        self.push_grant(
            "jit_code",
            GrantKind::JitCode {
                jit_name: jit_name.into(),
                blob,
                symtab: None,
            },
        )
    }

    pub fn grant_pure_offer(
        &mut self,
        name: impl Into<String>,
        engine: Engine,
        export_idx: u32,
    ) -> i32 {
        self.push_grant(name, GrantKind::PureOffer { engine, export_idx })
    }

    pub fn grant_animated_offer(
        &mut self,
        name: impl Into<String>,
        engine: Engine,
        export_idx: u32,
    ) -> i32 {
        self.push_grant(
            name,
            GrantKind::AnimatedOffer {
                engine,
                export_idx,
                policy: None,
                limits: None,
            },
        )
    }

    pub fn grant_host_proc(
        &mut self,
        name: impl Into<String>,
        handler: Arc<dyn CapHandler>,
    ) -> i32 {
        let inner = self.next_inner;
        self.next_inner += 1;
        self.router_entries
            .push((cap_id::GUEST_IMPL_BASE, inner, handler));
        self.push_grant(
            name,
            GrantKind::Host {
                type_id: cap_id::GUEST_IMPL_BASE,
                inner_handle: inner,
            },
        )
    }

    pub fn on_domain_created(
        &mut self,
        cb: impl Fn(DomainId, DomainControl) + Send + Sync + 'static,
    ) {
        self.on_domain_created.push(Arc::new(cb));
    }

    pub fn into_run_config(
        self,
        mode: RunMode,
    ) -> (RunConfig, Arc<StdPowerbox>, Vec<Box<dyn Any + Send + Sync>>) {
        let std_pb = self.std_pb;
        let mut router = CapRouter::new();
        router.with_fallback(Arc::clone(&std_pb) as Arc<dyn CapHandler>);
        for (ty, inner, handler) in self.router_entries {
            router.route_handle(ty, inner, handler);
        }
        let cbs = self.on_domain_created;
        let on_domain_created: Option<Arc<dyn Fn(DomainId, DomainControl) + Send + Sync>> =
            if cbs.is_empty() {
                None
            } else {
                Some(Arc::new(move |id, ctl| {
                    for cb in &cbs {
                        cb(id, ctl.clone());
                    }
                }))
            };
        let mut cfg = RunConfig {
            mode,
            limits: Limits {
                fuel: self.fuel,
                ..Limits::default()
            },
            caps: Arc::new(router),
            initial_grants: self.grants,
            initial_svc_requests: self.initial_svc_requests,
            region_factory: self.region_factory,
            on_domain_created,
            external_wake: self.external_wake,
            durable_run: self.durable_run,
            reserved_size_log2: self.reserved_size_log2,
            init_mem: self.init_mem,
            module_digest: self.module_digest,
            ..RunConfig::default()
        };
        std_pb.attach_domain_control(&mut cfg);
        (cfg, std_pb, self.keep_alive)
    }
}

/// Real argument values a row's ops need, as `(op, argument index, value)` — see [`Row::mints`].
pub type RealArgs = Vec<(u32, usize, i64)>;

/// Mint a row's powerbox and handle, plus the real argument values its ops need.
pub type Mint = Box<dyn Fn() -> (ProbeBox, i32, RealArgs)>;

pub struct Row {
    pub cap: Capability,
    pub iface: u32,
    pub ops: &'static [u32],
    pub mints: Vec<Mint>,
}

/// Where the probe lays `instantiate_rec`'s (op 17's) record: above the durable control words at the
/// NULL guard's base, in the probe's 64 KiB window.
pub const RECORD_AT: u64 = 17408;

/// How far past a no-op capability's (empty) interface to probe when checking that nothing on it
/// reaches either gate.
pub const PROBE_BEYOND: u32 = 4;

/// The name the `HostProc` row's durable grant is under.
pub const ZERO: &str = "zero";

/// Stateless `HostProc` handler answering `0` to any call.
pub struct ZeroCap;

impl CapHandler for ZeroCap {
    fn call(
        &self,
        _domain: DomainId,
        _ctx: ContextId,
        _handle: i32,
        _type_id: u32,
        _op: u32,
        _args: &[i64],
        _mem: Option<&dyn GuestMem>,
    ) -> CapOutcome {
        CapOutcome::Ready(vec![0])
    }
}

pub fn zero_cap() -> Arc<dyn CapHandler> {
    Arc::new(ZeroCap)
}

/// A region backing something outside the VM writes, as a host file's is, so no freeze carries its
/// bytes (#2025, R4). Otherwise the OS shared-memory region it wraps.
struct HostWritten(Arc<dyn SharedBacking>);

impl SharedBacking for HostWritten {
    fn region_id(&self) -> u64 {
        self.0.region_id()
    }
    fn mem_space(&self) -> temen_kernel::MemSpaceId {
        self.0.mem_space()
    }
    fn len(&self) -> u64 {
        self.0.len()
    }
    fn outside_writers(&self) -> bool {
        true
    }
    fn read_into(&self, off: u64, out: &mut [u8]) {
        self.0.read_into(off, out);
    }
    fn write_from(&self, off: u64, src: &[u8]) {
        self.0.write_from(off, src);
    }
    fn atomic_load(&self, off: u64, width: u32) -> u64 {
        self.0.atomic_load(off, width)
    }
    fn atomic_store(&self, off: u64, width: u32, val: u64) {
        self.0.atomic_store(off, width, val);
    }
    fn atomic_rmw(&self, off: u64, width: u32, op: u8, val: u64) -> u64 {
        self.0.atomic_rmw(off, width, op, val)
    }
    fn atomic_cmpxchg(&self, off: u64, width: u32, expected: u64, desired: u64) -> u64 {
        self.0.atomic_cmpxchg(off, width, expected, desired)
    }
    fn os_fd(&self) -> Option<i32> {
        self.0.os_fd()
    }
    fn os_section(&self) -> Option<isize> {
        self.0.os_section()
    }
}

/// Ensure a fresh `RuntimeSharedRegion` has a unique region id even across concurrent sweeps.
fn unique_region(outside_writers: bool) -> Arc<RuntimeSharedRegion> {
    let page = temen_runtime::host_region_granularity().max(4096) as usize;
    let os = temen_run::new_runtime_shared_region(page).expect("an OS shared region");
    if outside_writers {
        RuntimeSharedRegion::from_backing(Arc::new(HostWritten(os)))
    } else {
        RuntimeSharedRegion::from_backing(os)
    }
}

/// Waitable-based async `CapHandler` shared by `run_probes.rs` (`HostAnswered` / `Offloaded`).
pub struct AsyncPlus100Cap {
    ctl: Arc<Mutex<Option<DomainControl>>>,
    delay: Option<Duration>,
    waitable: WaitableId,
    state: Arc<Mutex<AsyncState>>,
}

#[derive(Default)]
struct AsyncState {
    pending_ctx: Option<(DomainId, ContextId)>,
    active_notifiers: Vec<DomainId>,
    ready: Option<(DomainId, ContextId, i64)>,
}

impl AsyncPlus100Cap {
    pub fn new(
        delay: Option<Duration>,
        waitable: WaitableId,
    ) -> (Arc<Self>, Arc<Mutex<Option<DomainControl>>>) {
        let ctl = Arc::new(Mutex::new(None));
        let cap = Arc::new(Self {
            ctl: Arc::clone(&ctl),
            delay,
            waitable,
            state: Arc::new(Mutex::new(AsyncState::default())),
        });
        (cap, ctl)
    }
}

impl CapHandler for AsyncPlus100Cap {
    fn call(
        &self,
        domain: DomainId,
        ctx: ContextId,
        _handle: i32,
        _type_id: u32,
        _op: u32,
        args: &[i64],
        _mem: Option<&dyn GuestMem>,
    ) -> CapOutcome {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((d, c, val)) = st.ready {
            if d == domain && c == ctx {
                st.ready = None;
                return CapOutcome::Ready(vec![val]);
            }
        }
        if st.pending_ctx.is_none() {
            st.pending_ctx = Some((domain, ctx));
            st.active_notifiers.push(domain);
            let val = args.first().copied().unwrap_or(0) + 100;
            let state = Arc::clone(&self.state);
            let ctl = Arc::clone(&self.ctl);
            let delay = self.delay;
            let waitable = self.waitable;
            std::thread::spawn(move || {
                if let Some(d) = delay {
                    std::thread::sleep(d);
                }
                {
                    let mut st = state.lock().unwrap_or_else(|e| e.into_inner());
                    st.pending_ctx = None;
                    st.ready = Some((domain, ctx, val));
                }
                if let Some(c) = ctl.lock().unwrap_or_else(|e| e.into_inner()).clone() {
                    c.notify_object_all(waitable, temen_kernel::WakeReason::Ready);
                }
                // Release in-flight status strictly AFTER `notify_object_all` has woken any parked
                // carrier; clearing it before notifying opens a window where parallel deadlock
                // detection sees zero in-flight offloads before the wake lands.
                let mut st = state.lock().unwrap_or_else(|e| e.into_inner());
                if let Some(pos) = st.active_notifiers.iter().position(|&d| d == domain) {
                    st.active_notifiers.swap_remove(pos);
                }
            });
        }
        CapOutcome::Park {
            key: temen_kernel::WaitKey::Object(self.waitable),
            deadline: None,
            interruptible: true,
        }
    }

    fn still_waiting(&self, _key: temen_kernel::WaitKey) -> bool {
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .ready
            .is_none()
    }

    fn has_in_flight_for_domain(&self, domain: DomainId) -> bool {
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .active_notifiers
            .contains(&domain)
    }

    fn handler_parks(&self, _handle: i32, _type_id: u32) -> temen_runtime::OpParks {
        temen_runtime::OpParks::OnHost
    }
}

pub fn rows() -> Vec<Row> {
    let row = |cap, iface, ops, mints: &[fn() -> (ProbeBox, i32)]| -> Row {
        Row {
            cap,
            iface,
            ops,
            mints: mints
                .iter()
                .map(|&mint| -> Mint {
                    Box::new(move || {
                        let (pb, x) = mint();
                        (pb, x, Vec::new())
                    })
                })
                .collect(),
        }
    };
    use temen_ir::cap_id as c;
    vec![
        row(
            Capability::Stream,
            c::STREAM,
            &[0, 1, 2],
            &[|| {
                let mut pb = ProbeBox::new();
                let x = pb.grant_stdout();
                (pb, x)
            }],
        ),
        row(
            Capability::PipeEnd,
            c::STREAM,
            &[0, 1, 2],
            &[
                || {
                    let mut pb = ProbeBox::new();
                    let (r, _w) = pb.grant_pipe();
                    (pb, r)
                },
                || {
                    let mut pb = ProbeBox::new();
                    let r = pb.grant_external_input_pipe();
                    (pb, r)
                },
            ],
        ),
        row(
            Capability::Exit,
            c::EXIT,
            &[0],
            &[|| {
                let mut pb = ProbeBox::new();
                let x = pb.grant_exit();
                (pb, x)
            }],
        ),
        row(
            Capability::Clock,
            c::CLOCK,
            &[0],
            &[|| {
                let mut pb = ProbeBox::new();
                pb.std_pb.set_stepping_clock_ns(0, 1);
                let x = pb.grant_clock();
                (pb, x)
            }],
        ),
        row(
            Capability::SharedRegion,
            c::SHARED_REGION,
            &[0, 1, 2, 3, 4, 5],
            &[
                || {
                    let mut pb = ProbeBox::new();
                    let x = pb.grant_shared_region(unique_region(false));
                    (pb, x)
                },
                || {
                    let mut pb = ProbeBox::new();
                    let x = pb.grant_shared_region(unique_region(true));
                    (pb, x)
                },
            ],
        ),
        row(
            Capability::AddressSpace,
            c::ADDRESS_SPACE,
            &[0, 1, 2, 3, 4],
            &[|| {
                let mut pb = ProbeBox::new();
                let x = pb.grant_address_space(0, 1 << 16);
                (pb, x)
            }],
        ),
        Row {
            cap: Capability::Instantiator,
            iface: c::INSTANTIATOR,
            ops: &[1, 5, 0],
            mints: vec![Box::new(|| {
                let mut pb = ProbeBox::new();
                let x = pb.grant_instantiator();
                let eng = compile_bytecode(&a_module()).expect("compile child");
                let modh = pb.grant_module(eng, true);
                (pb, x, vec![(0, 0, i64::from(modh))])
            })],
        },
        row(
            Capability::ModuleLoader,
            c::MODULE_LOADER,
            &[0],
            &[|| {
                let mut pb = ProbeBox::new();
                let x = pb.grant_module_loader();
                (pb, x)
            }],
        ),
        row(
            Capability::Code,
            c::CODE,
            &[0, 1],
            &[
                || {
                    let mut pb = ProbeBox::new();
                    let eng = compile_bytecode(&a_module()).expect("compile child");
                    let x = pb.grant_module(eng, false);
                    (pb, x)
                },
                || {
                    let mut pb = ProbeBox::new();
                    let eng = compile_bytecode(&a_module()).expect("compile child");
                    let x = pb.grant_module(eng, true);
                    (pb, x)
                },
            ],
        ),
        row(
            Capability::Attester,
            c::ATTESTER,
            &[0, 1, 2, 3],
            &[|| {
                let mut pb = ProbeBox::new();
                let x = pb.grant_attester();
                (pb, x)
            }],
        ),
        row(
            Capability::HostIface,
            c::GUEST_IMPL_BASE,
            &[0],
            &[
                || {
                    let mut pb = ProbeBox::new();
                    let x = pb.grant_host_proc("", zero_cap());
                    (pb, x)
                },
                || {
                    let mut pb = ProbeBox::new();
                    let x = pb.grant_host_proc(ZERO, zero_cap());
                    (pb, x)
                },
            ],
        ),
        row(
            Capability::Budget,
            c::BUDGET,
            &[0, 1, 3],
            &[|| {
                let mut pb = ProbeBox::new();
                let x = pb.grant_budget(Limits {
                    mem: 1 << 16,
                    tasks: 4,
                    ..Limits::default()
                });
                (pb, x)
            }],
        ),
    ]
}

/// Ops are tried across this many arities: the lowering's arms are arity-guarded, so calling an op
/// with too few arguments makes it look unsupported when it is merely miscalled.
pub const MAX_ARGC: usize = 10;

/// Which entry shape the generated probe wears — the parameter the **code-origin** column varies,
/// and the reason there is one probe generator rather than two.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Entry {
    /// `f0(handle: i32) -> i64` — a host-translated base module, run by a driver with the handle
    /// passed in as an argument.
    Base,
    /// `f0(handle: i64) -> i64` — a §22 unit, reached through `Jit.invoke`, whose marshalling ABI is
    /// i64-only. The handle therefore arrives widened and is narrowed back before the cap call; the
    /// call itself, argument for argument, is the one [`Entry::Base`] makes.
    Unit,
}

pub fn probe_module(iface: u32, op: u32, argc: usize) -> temen_ir::Module {
    probe_module_with(iface, op, argc, "i64", &[])
}

pub fn probe_module_with(
    iface: u32,
    op: u32,
    argc: usize,
    result: &str,
    overrides: &[(usize, i64)],
) -> temen_ir::Module {
    build_probe(Entry::Base, iface, op, argc, result, overrides)
}

pub fn unit_module_with(
    iface: u32,
    op: u32,
    argc: usize,
    result: &str,
    overrides: &[(usize, i64)],
) -> temen_ir::Module {
    build_probe(Entry::Unit, iface, op, argc, result, overrides)
}

fn build_probe(
    entry: Entry,
    iface: u32,
    op: u32,
    argc: usize,
    result: &str,
    overrides: &[(usize, i64)],
) -> temen_ir::Module {
    let mut body = String::new();
    let mut args = String::new();
    let mut params = String::new();
    let record = iface == temen_ir::cap_id::INSTANTIATOR && op == 0;
    for i in 0..argc {
        let mut v = overrides
            .iter()
            .find(|(idx, _)| *idx == i)
            .map_or(0, |(_, v)| *v);
        if record && i == 0 && v != 0 {
            body.push_str(&format!(
                "  vrec = i64.const {RECORD_AT}\n  \
                 vnone = i32.const -1\n  i32.store vrec vnone offset=4\n  \
                 vmod = i32.const {v}\n  i32.store vrec vmod offset={module_at}\n  \
                 i32.store vrec vnone offset={region_at}\n",
                module_at = temen_ir::SpawnRec::MODULE_AT,
                region_at = temen_ir::SpawnRec::REGION_AT,
            ));
            v = RECORD_AT as i64;
        }
        body.push_str(&format!("  va{i} = i64.const {v}\n"));
        if i > 0 {
            args.push_str(", ");
            params.push_str(", ");
        }
        args.push_str(&format!("va{i}"));
        params.push_str("i64");
    }
    let (call_res, tail) = match result {
        "i32" => ("i32", "  vw = i64.extend_i32_s vr\n  return vw"),
        _ => ("i64", "  return vr"),
    };
    let extra = temen_ir::served_contract(iface, op).map_or(0, |(_, r)| r.len().saturating_sub(1));
    let names: String = (0..extra).map(|i| format!(", vx{i}")).collect();
    let call_res = format!("{call_res}{}", ", i64".repeat(extra));
    let (sig, narrow) = match entry {
        Entry::Base => ("(i32) -> (i64) {\nblock 0 (vh: i32) {", String::new()),
        Entry::Unit => (
            "(i64) -> (i64) {\nblock 0 (vh64: i64) {",
            "  vh = i32.wrap_i64 vh64\n".to_string(),
        ),
    };
    let src = format!(
        "memory 16\nfunc {sig}\n{narrow}{body}  \
         vr{names} = call.cap {iface} {op} ({params}) -> ({call_res}) vh ({args})\n{tail}\n  }}\n}}\n"
    );
    let m = temen_text::parse_module(&src).expect("the generated module parses");
    temen_verify::verify_module(&m).expect("the generated module verifies");
    m
}

pub fn durable_jit_config(durable: bool, table_log2: u8) -> JitGrantConfig {
    let mut cfg = JitGrantConfig::new(table_log2);
    if durable {
        cfg = cfg.with_durable_mode(JitDurableMode::AssumeConfined);
    }
    cfg
}
