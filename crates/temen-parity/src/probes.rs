//! **Portable, `wasm32`-clean compatibility probe descriptors (`#3356`, `#3357`).**
//!
//! Every probe is pure data over `temen-ir`, `temen-text`, and `temen-encode` — zero OS, thread,
//! or runtime dependencies. Both native conformance (`crates/temen-parity/tests/compat_conformance.rs`)
//! and browser conformance (`browser/`, `#3357`) execute the **exact same probe definitions**
//! against the **exact same exception manifest** (`INVARIANTS.md` #15).

use temen_ir::{Module, SpawnRec, SymbolTable};

/// A runtime mechanic probed across execution axes and mode compositions.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Hash)]
pub enum Mechanic {
    /// `thread.spawn` / `thread.join`.
    Threads,
    /// `cont.new` / `cont.resume` / `suspend` (§12 fibers).
    Fibers,
    /// A §14 detached child: `Instantiator.spawn` (op 0) + `join` (op 1).
    Children,
    /// Fork: self-namespace `clone_caller` (10) / `reap` (11) (FORK.md §9).
    Fork,
    /// Exec: self-namespace `exec_module` (13), replacing the running image (FORK.md §8.6).
    Exec,
    /// A capability call the embedder answers asynchronously (`CapOutcome::Park`).
    HostAnswered,
    /// A capability call answered by a runtime offload/pool thread.
    Offloaded,
    /// A stdin `read` made before its input has arrived, which parks until fed.
    StdinLater,
    /// Job-control stop and continue (`DomainControl::set_paused`).
    Signals,
    /// A window that grows past its initial size via `AddressSpace.map`.
    GrowingWindow,
    /// A §13 shared region mapped at two offsets (aliased write → read).
    SharedRegion,
    /// §22 guest JIT: compile, install + `call.dyn`, and `invoke`.
    GuestJit,
    /// Stage 4 PIC shared library: `CompiledLibrary` + `Jit.link_library` + `invoke`.
    PicLibrary,
    /// Serving: `svc.wait` (op 9) on a live exported offer.
    Serving,
}

impl Mechanic {
    pub const ALL: [Mechanic; 14] = [
        Mechanic::Threads,
        Mechanic::Fibers,
        Mechanic::Children,
        Mechanic::Fork,
        Mechanic::Exec,
        Mechanic::HostAnswered,
        Mechanic::Offloaded,
        Mechanic::StdinLater,
        Mechanic::Signals,
        Mechanic::GrowingWindow,
        Mechanic::SharedRegion,
        Mechanic::GuestJit,
        Mechanic::PicLibrary,
        Mechanic::Serving,
    ];

    /// Stable machine id for JSON output and CLI filtering.
    pub fn id(self) -> &'static str {
        match self {
            Mechanic::Threads => "threads",
            Mechanic::Fibers => "fibers",
            Mechanic::Children => "children",
            Mechanic::Fork => "fork",
            Mechanic::Exec => "exec",
            Mechanic::HostAnswered => "host_answered",
            Mechanic::Offloaded => "offloaded",
            Mechanic::StdinLater => "stdin_later",
            Mechanic::Signals => "signals",
            Mechanic::GrowingWindow => "growing_window",
            Mechanic::SharedRegion => "shared_region",
            Mechanic::GuestJit => "guest_jit",
            Mechanic::PicLibrary => "pic_library",
            Mechanic::Serving => "serving",
        }
    }

    /// Human-readable row label.
    pub fn label(self) -> &'static str {
        match self {
            Mechanic::Threads => "spawns threads",
            Mechanic::Fibers => "runs fibers",
            Mechanic::Children => "spawns a child domain (§14)",
            Mechanic::Fork => "forks itself (clone_caller)",
            Mechanic::Exec => "execs another image (exec_module)",
            Mechanic::HostAnswered => "makes a call the embedder answers",
            Mechanic::Offloaded => "makes a call a pool thread answers",
            Mechanic::StdinLater => "reads input that arrives later",
            Mechanic::Signals => "is stopped and continued (job control)",
            Mechanic::GrowingWindow => "grows its window",
            Mechanic::SharedRegion => "maps a shared region (§13)",
            Mechanic::GuestJit => "compiles code at runtime (§22)",
            Mechanic::PicLibrary => "links a Stage 4 PIC library",
            Mechanic::Serving => "serves calls on its offer",
        }
    }

    /// What the mechanic's probe verifies, for legends and tooltips.
    pub fn description(self) -> &'static str {
        match self {
            Mechanic::Threads => "spawns two threads (thread.spawn) and joins both",
            Mechanic::Fibers => {
                "runs a generator fiber (cont.new, cont.resume, suspend) to completion"
            }
            Mechanic::Children => "spawns a detached §14 child (Instantiator op 0) and joins it",
            Mechanic::Fork => {
                "a served call forks its caller (clone_caller) and the caller reaps the twin"
            }
            Mechanic::Exec => "replaces the running image with another module (exec_module)",
            Mechanic::HostAnswered => {
                "makes two async capability calls answered later from outside the run"
            }
            Mechanic::Offloaded => {
                "makes two capability calls answered on a background pool thread"
            }
            Mechanic::StdinLater => {
                "reads stdin before bytes arrive, parking until the embedder feeds them"
            }
            Mechanic::Signals => "stops its own domain and resumes when continued by the embedder",
            Mechanic::GrowingWindow => {
                "maps pages past its initial window through AddressSpace and writes them"
            }
            Mechanic::SharedRegion => {
                "maps a §13 shared region at two offsets and observes an aliased store"
            }
            Mechanic::GuestJit => {
                "compiles a §22 unit, installs + call.dyn dispatches it, and invokes it"
            }
            Mechanic::PicLibrary => {
                "links a Stage 4 PIC CompiledLibrary via Jit.link_library and invokes it"
            }
            Mechanic::Serving => {
                "services two queued offer calls via svc.wait and checks state updates"
            }
        }
    }
}

/// Declarative grant recipe interpreted by both native and browser runners.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GrantRecipe {
    Stdout,
    Stdin,
    Clock,
    Exit,
    AddressSpace,
    SharedRegion,
    Instantiator,
    Budget {
        fuel: u64,
        mem: u64,
    },
    /// Child module compiled from text IR (attested-freezable when running durably).
    ChildModule {
        src: &'static str,
    },
    /// Derived child image sliced from the root module at `func_idx` via `temen_ir::child_image_at`.
    RootChildAt {
        func_idx: u32,
    },
    /// Guest-JIT capability with `table_log2` install slots.
    Jit {
        table_log2: u8,
    },
    /// Stage 4 PIC `CompiledLibrary` grant named `"mylib"`, compiled from `src`.
    PicLibrary {
        src: &'static str,
    },
    /// Async host capability (`plus100`: returns `arg + 100` after host wake).
    HostAsyncPlus100,
    /// Pool-thread offloaded host capability (`plus100`: returns `arg + 100` from background thread).
    HostOffloadPlus100,
    /// Job-control `stop` capability (sets `DomainControl::set_paused(true)`).
    HostStop,
    /// Job-control `continued` capability (returns `1` once embedder unpaused the domain).
    HostContinued,
    /// Pre-queued `InitialSvcRequest` against export 0, op 0, with args `[5]` and `[30]`.
    InitialSvcBumpPair,
    /// `FreezeAuthority` grant (required when freezing domains with detached children).
    FreezeAuthority,
}

/// External embedder interaction required by a probe.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OutsideEvent {
    Nothing,
    FeedStdin(&'static [u8]),
    ContinueStop,
}

/// Portable descriptor for one runtime mechanic probe.
#[derive(Clone, Copy)]
pub struct MechanicProbe {
    pub mechanic: Mechanic,
    pub src: fn() -> String,
    /// Grants minted in order; unless `pass_grants_as_args` is false, their handles are passed
    /// as entry arguments in the exact same order (excluding `InitialSvcBumpPair` / `FreezeAuthority`).
    pub grants: &'static [GrantRecipe],
    /// Whether minted handles are forwarded as entry function arguments.
    pub pass_grants_as_args: bool,
    pub outside: OutsideEvent,
    pub want: i64,
}

/// Authority & handle-liveness probe (`#1743`) — catches backends that silently diverge on
/// invalid handles, closed handles, or attenuated permissions instead of matching the reference.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum AuthorityCheck {
    /// Calling a capability op on an ungranted handle must trap/refuse identically across backends.
    UngrantedHandle,
    /// Closing a `SharedRegion` / `Post` handle and calling it again must refuse identically.
    ClosedHandleReuse,
    /// Attenuating a `SharedRegion` via `readonly()` (op 6) must refuse RW mapping (`-EACCES`)
    /// while admitting RO mapping (`0`).
    ReadonlyRegionAttenuation,
}

impl AuthorityCheck {
    pub const ALL: [AuthorityCheck; 3] = [
        AuthorityCheck::UngrantedHandle,
        AuthorityCheck::ClosedHandleReuse,
        AuthorityCheck::ReadonlyRegionAttenuation,
    ];

    pub fn id(self) -> &'static str {
        match self {
            AuthorityCheck::UngrantedHandle => "authority_ungranted_handle",
            AuthorityCheck::ClosedHandleReuse => "authority_closed_handle_reuse",
            AuthorityCheck::ReadonlyRegionAttenuation => "authority_readonly_region",
        }
    }

    pub fn src(self) -> &'static str {
        match self {
            AuthorityCheck::UngrantedHandle => AUTHORITY_UNGRANTED,
            AuthorityCheck::ClosedHandleReuse => AUTHORITY_CLOSED_REUSE,
            AuthorityCheck::ReadonlyRegionAttenuation => AUTHORITY_READONLY_REGION,
        }
    }

    pub fn src_fn(self) -> fn() -> String {
        match self {
            AuthorityCheck::UngrantedHandle => || AUTHORITY_UNGRANTED.into(),
            AuthorityCheck::ClosedHandleReuse => || AUTHORITY_CLOSED_REUSE.into(),
            AuthorityCheck::ReadonlyRegionAttenuation => || AUTHORITY_READONLY_REGION.into(),
        }
    }

    pub fn grants(self) -> &'static [GrantRecipe] {
        match self {
            AuthorityCheck::UngrantedHandle => &[],
            AuthorityCheck::ClosedHandleReuse | AuthorityCheck::ReadonlyRegionAttenuation => {
                &[GrantRecipe::SharedRegion]
            }
        }
    }
}

/// Render a [`SpawnRec`] as a Temen text `data` segment at guest address `at`.
pub fn spawn_rec_segment(at: u64, rec: &SpawnRec) -> String {
    format!("data {at} \"{}\"\n", escape_bytes(&rec.encode()))
}

/// Escape raw bytes for a Temen text `data` segment literal.
pub fn escape_bytes(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("\\x{b:02x}")).collect()
}

/// Parse a Temen text IR module (panicking on malformed test fixture).
pub fn parse_ir(src: &str) -> Module {
    temen_text::parse_module(src).expect("portable probe IR must parse")
}

/// Parse a Stage 4 PIC [`temen_ir::LinkUnit`] from Temen text IR.
pub fn parse_link_unit(src: &str) -> temen_ir::LinkUnit {
    let m = parse_ir(src);
    let exports = m.exports.iter().map(|e| (e.name.clone(), e.func)).collect();
    let data_exports = m.data_exports.clone();
    temen_ir::LinkUnit {
        module: m,
        exports,
        data_exports,
    }
}

/// All 14 portable mechanic probes in canonical [`Mechanic::ALL`] order.
pub fn mechanic_probes() -> Vec<MechanicProbe> {
    vec![
        MechanicProbe {
            mechanic: Mechanic::Threads,
            src: || THREADS_IR.into(),
            grants: &[],
            pass_grants_as_args: false,
            outside: OutsideEvent::Nothing,
            want: 212,
        },
        MechanicProbe {
            mechanic: Mechanic::Fibers,
            src: || FIBERS_IR.into(),
            grants: &[],
            pass_grants_as_args: false,
            outside: OutsideEvent::Nothing,
            want: 10,
        },
        MechanicProbe {
            mechanic: Mechanic::Children,
            src: children_ir,
            grants: &[
                GrantRecipe::Instantiator,
                GrantRecipe::ChildModule { src: CHILD_42_IR },
                GrantRecipe::Budget {
                    fuel: 5_000_000,
                    mem: 0,
                },
            ],
            pass_grants_as_args: true,
            outside: OutsideEvent::Nothing,
            want: 42,
        },
        MechanicProbe {
            mechanic: Mechanic::Fork,
            src: fork_ir,
            grants: &[
                GrantRecipe::Instantiator,
                GrantRecipe::Stdout,
                GrantRecipe::Budget {
                    fuel: 0,
                    mem: 8 << 20,
                },
                GrantRecipe::RootChildAt { func_idx: 1 },
                GrantRecipe::RootChildAt { func_idx: 4 },
            ],
            pass_grants_as_args: true,
            outside: OutsideEvent::Nothing,
            want: 100,
        },
        MechanicProbe {
            mechanic: Mechanic::Exec,
            src: || EXEC_IR.into(),
            grants: &[
                GrantRecipe::Instantiator,
                GrantRecipe::ChildModule { src: EXEC_CMD_IR },
                GrantRecipe::Stdout,
            ],
            pass_grants_as_args: true,
            outside: OutsideEvent::Nothing,
            want: 42,
        },
        MechanicProbe {
            mechanic: Mechanic::HostAnswered,
            src: || TWO_CALLS_IR.into(),
            grants: &[GrantRecipe::HostAsyncPlus100],
            pass_grants_as_args: true,
            outside: OutsideEvent::Nothing,
            want: 105_107,
        },
        MechanicProbe {
            mechanic: Mechanic::Offloaded,
            src: || TWO_CALLS_IR.into(),
            grants: &[GrantRecipe::HostOffloadPlus100],
            pass_grants_as_args: true,
            outside: OutsideEvent::Nothing,
            want: 105_107,
        },
        MechanicProbe {
            mechanic: Mechanic::StdinLater,
            src: || READ_ONCE_IR.into(),
            grants: &[GrantRecipe::Stdin],
            pass_grants_as_args: true,
            outside: OutsideEvent::FeedStdin(b"abc"),
            want: 3,
        },
        MechanicProbe {
            mechanic: Mechanic::Signals,
            src: || STOP_SELF_IR.into(),
            grants: &[GrantRecipe::HostStop, GrantRecipe::HostContinued],
            pass_grants_as_args: true,
            outside: OutsideEvent::ContinueStop,
            want: 1001,
        },
        MechanicProbe {
            mechanic: Mechanic::GrowingWindow,
            src: || GROW_IR.into(),
            grants: &[GrantRecipe::AddressSpace],
            pass_grants_as_args: true,
            outside: OutsideEvent::Nothing,
            want: 424_242,
        },
        MechanicProbe {
            mechanic: Mechanic::SharedRegion,
            src: || REGION_IR.into(),
            grants: &[GrantRecipe::SharedRegion],
            pass_grants_as_args: true,
            outside: OutsideEvent::Nothing,
            want: 41,
        },
        MechanicProbe {
            mechanic: Mechanic::GuestJit,
            src: guest_jit_ir,
            grants: &[GrantRecipe::Jit { table_log2: 4 }],
            pass_grants_as_args: true,
            outside: OutsideEvent::Nothing,
            want: 105_107,
        },
        MechanicProbe {
            mechanic: Mechanic::PicLibrary,
            src: pic_library_host_ir,
            grants: &[
                GrantRecipe::Jit { table_log2: 4 },
                GrantRecipe::PicLibrary {
                    src: PIC_LIB_UNIT_IR,
                },
            ],
            pass_grants_as_args: true,
            outside: OutsideEvent::Nothing,
            want: 52,
        },
        MechanicProbe {
            mechanic: Mechanic::Serving,
            src: || SERVER_IR.into(),
            grants: &[GrantRecipe::InitialSvcBumpPair],
            pass_grants_as_args: false,
            outside: OutsideEvent::Nothing,
            want: 2042,
        },
    ]
}

/// Self-contained capability probe IR for `Post` (mints a `Post` doorbell from a `SharedRegion`,
/// calls `Post.signal()` and `Post.close()`, returns `0` on success).
pub const POST_CAP_PROBE_IR: &str = r#"memory 16
func (i32) -> (i64) {
block 0 (vreg: i32) {
  voff = i64.const 0
  vbadge = i64.const 1
  vpost = call.cap 4 5 (i64, i64) -> (i32) vreg (voff, vbadge)
  vsig = call.cap 5 0 () -> (i64) vpost ()
  vcls = call.cap 5 1 () -> (i64) vpost ()
  vs = i64.add vsig vcls
  return vs
  }
}
"#;

/// Self-contained capability probe IR for `Offer` + `LiveImpl`: spawns a child exporting an
/// interface, takes `Instantiator.child_offer`, calls its op (`+100`), and joins/kills the child.
pub fn offer_live_impl_probe_ir() -> String {
    format!(
        r#"memory 18
type 0 func (i64) -> (i64)
type 1 interface {{ add100: 0 }}
export 0 interface "adder" 1 {{ add100: 2 }}
func (i32, i32, i32) -> (i64) {{
block 0 (vinst: i32, vsmod: i32, vbud: i32) {{
  qsm = i64.const {m}
  i32.store qsm vsmod
  qsb = i64.const {b}
  i32.store qsb vbud
  qrp = i64.const {REC_AT}
  vs = call.cap 6 0 (i64) -> (i32) vinst (qrp)
  vz0 = i64.const 0
  voffer = call.cap 6 5 (i32, i64) -> (i32) vinst (vs, vz0)
  varg = i64.const 23
  vr = call.cap 268435456 0 (i64) -> (i64) voffer (varg)
  vk = call.cap 6 4 (i32) -> (i64) vinst (vs)
  return vr
  }}
}}
func (i64) -> (i64) {{
block 0 (v0: i64) {{
  br 1()
  }}
block 1 () {{
  vz = i32.const 0
  vn = call.cap 4294967295 9 () -> (i64) vz ()
  br 1()
  }}
}}
func (i64) -> (i64) {{
block 0 (vx: i64) {{
  v100 = i64.const 100
  vr = i64.add vx v100
  return vr
  }}
}}
{rec}"#,
        m = REC_AT + SpawnRec::MODULE_AT,
        b = REC_AT + SpawnRec::BUDGET_AT,
        rec = spawn_rec_segment(REC_AT, &SpawnRec::default()),
    )
}

// ---- IR fixtures (pure static strings + minimal builders) ----------------------------------------

const THREADS_IR: &str = r#"memory 16
func () -> (i64) {
block 0 () {
  vz = i64.const 0
  v5 = i64.const 5
  t0 = thread.spawn 1 vz v5
  v7 = i64.const 7
  t1 = thread.spawn 1 vz v7
  j0_st, j0 = thread.join t0
  j1_st, j1 = thread.join t1
  vs = i64.add j0 j1
  return vs
  }
}
func (i64, i64) -> (i64) {
block 0 (vsp: i64, varg: i64) {
  v100 = i64.const 100
  vr = i64.add varg v100
  return vr
  }
}
"#;

const FIBERS_IR: &str = r#"memory 16
func () -> (i64) {
block 0 () {
  v0 = ref.func 1
  v1 = i64.const 4096
  v2 = cont.new v0 v1
  v3 = i64.const 0
  br 1(v2, v3)
}
block 1 (v4: i64, v5: i64) {
  v6 = i64.const 0
  v7, v8 = cont.resume v4 v6
  v9 = i64.add v5 v8
  br_if v7 2(v9) 1(v4, v9)
}
block 2 (v10: i64) {
  return v10
  }
}
func (i64, i64) -> (i64) {
block 0 (v0: i64, v1: i64) {
  v2 = i64.const 1
  v3 = suspend v2
  v4 = i64.const 2
  v5 = suspend v4
  v6 = i64.const 3
  v7 = suspend v6
  v8 = i64.const 4
  return v8
  }
}
"#;

pub const CHILD_42_IR: &str = "memory 12
func (i64) -> (i64) {
block 0 (v0: i64) {
  vr = i64.const 42
  return vr
  }
}
";

const REC_AT: u64 = 17536;

fn children_ir() -> String {
    format!(
        "memory 17
func (i32, i32, i32) -> (i64) {{
block 0 (vinst: i32, vmod: i32, vbud: i32) {{
  vma = i64.const {m}
  i32.store vma vmod
  vba = i64.const {b}
  i32.store vba vbud
  vrp = i64.const {REC_AT}
  vch = call.cap 6 0 (i64) -> (i32) vinst (vrp)
  vst, vr = call.cap 6 1 (i32) -> (i64, i64) vinst (vch)
  return vr
  }}
}}
{rec}",
        m = REC_AT + SpawnRec::MODULE_AT,
        b = REC_AT + SpawnRec::BUDGET_AT,
        rec = spawn_rec_segment(REC_AT, &SpawnRec::default()),
    )
}

fn fork_ir() -> String {
    let caller = SpawnRec {
        grants_ptr: 16640,
        grants_n: 2,
        ..SpawnRec::default()
    };
    format!(
        "{FORK_TWIN_IR}{}{}",
        spawn_rec_segment(17536, &SpawnRec::default()),
        spawn_rec_segment(17664, &caller)
    )
}

const FORK_TWIN_IR: &str = r#"
memory 18
type 0 func (i64) -> (i64)
type 1 interface { fork: 0, wait: 0 }
export 0 interface "svc" 1 { fork: 2, wait: 3 }
data 16684 "svc"
data 16694 "o"
func (i32, i32, i32, i32, i32) -> (i64) {
block 0 (v0: i32, vout: i32, vbud: i32, vsm: i32, vcm: i32) {
  qsm = i64.const 17544
  i32.store qsm vsm
  q1b = i64.const 17548
  i32.store q1b vbud
  q1p = i64.const 17536
  vs = call.cap 6 0 (i64) -> (i32) v0 (q1p)
  vz0 = i64.const 0
  vcap = call.cap 6 5 (i32, i64) -> (i32) v0 (vs, vz0)
  va0 = i64.const 16640
  vnp = i32.const 16684
  i32.store va0 vnp
  va1 = i64.const 16644
  vnl = i32.const 3
  i32.store va1 vnl
  va2 = i64.const 16648
  i32.store va2 vcap
  va3 = i64.const 16656
  vnp2 = i32.const 16694
  i32.store va3 vnp2
  va4 = i64.const 16660
  vnl2 = i32.const 1
  i32.store va4 vnl2
  va5 = i64.const 16664
  i32.store va5 vout
  qcm = i64.const 17672
  i32.store qcm vcm
  q2b = i64.const 17676
  i32.store q2b vbud
  q2p = i64.const 17664
  vc = call.cap 6 0 (i64) -> (i32) v0 (q2p)
  vjc_st, vjc = call.cap 6 1 (i32) -> (i64, i64) v0 (vc)
  return vjc
  }
}
func (i64) -> (i64) {
block 0 (v0: i64) {
  br 1()
  }
block 1 () {
  vz = i32.const 0
  vn = call.cap 4294967295 9 () -> (i64) vz ()
  br 1()
  }
}
func (i64) -> (i64) {
block 0 (vx: i64) {
  vz = i32.const 0
  vro = i64.const 100
  vrt = i64.const 200
  vt = call.cap 4294967295 10 (i64, i64) -> (i64) vz (vro, vrt)
  return vt
  }
}
func (i64) -> (i64) {
block 0 (vpid: i64) {
  vz = i32.const 0
  vt = call.cap 4294967295 11 (i64) -> (i64) vz (vpid)
  return vt
  }
}
func (i64) -> (i64) {
block 0 (v0: i64) {
  vp0 = i64.const 16684
  vl3 = i64.const 3
  vhsvc = self.resolve vp0 vl3
  vp8 = i64.const 16694
  vl1 = i64.const 1
  vho = self.resolve vp8 vl1
  br 1(vhsvc, vho)
  }
block 1 (vhsvc: i32, vho: i32) {
  varg = i64.const 7
  vr = call.cap 268435456 0 (i64) -> (i64) vhsvc (varg)
  v200 = i64.const 200
  vistwin = i64.eq vr v200
  br_if vistwin 4(vr, vho) 2(vr, vhsvc, vho)
  }
block 2 (vr: i64, vhsvc: i32, vho: i32) {
  vpid_any = i64.const -1
  vstatus = call.cap 268435456 1 (i64) -> (i64) vhsvc (vpid_any)
  veagain = i64.const -11
  viseagain = i64.eq vstatus veagain
  br_if viseagain 2(vr, vhsvc, vho) 3(vr, vstatus, vhsvc, vho)
  }
block 3 (vr: i64, vstatus: i64, vhsvc: i32, vho: i32) {
  vechild = i64.const -10
  visechild = i64.eq vstatus vechild
  br_if visechild 1(vhsvc, vho) 4(vr, vho)
  }
block 4 (vr: i64, vho: i32) {
  vp16 = i64.const 17408
  i64.store vp16 vr
  vlen = i64.const 8
  vw = call.cap 0 1 (i64, i64) -> (i64) vho (vp16, vlen)
  return vr
  }
}
"#;

const EXEC_IR: &str = r#"
memory 16
data 16684 "stdout"
func (i32, i64, i32) -> (i64) {
block 0 (vinst: i32, vcmd: i64, vstream: i32) {
  va0 = i64.const 16640
  vnp = i32.const 16684
  i32.store va0 vnp
  va1 = i64.const 16644
  vlen = i32.const 6
  i32.store va1 vlen
  va2 = i64.const 16648
  i32.store va2 vstream
  vz = i32.const 0
  vgp = i64.const 16640
  vgn = i64.const 1
  ventry = i64.const 0
  vsl = i64.const 16
  vr = call.cap 4294967295 13 (i64, i64, i64, i64, i64) -> (i64) vz (vcmd, vgp, vgn, ventry, vsl)
  v99 = i64.const 99
  return v99
  }
}
"#;

const EXEC_CMD_IR: &str = r#"
memory 16
data 16484 "EXEC"
data 16584 "stdout"
func (i64) -> (i64) {
block 0 (vinst: i64) {
  vp = i64.const 16584
  vl = i64.const 6
  vh = self.resolve vp vl
  vwp = i64.const 16484
  vwl = i64.const 4
  vw = call.cap 0 1 (i64, i64) -> (i64) vh (vwp, vwl)
  v42 = i64.const 42
  return v42
  }
}
"#;

const TWO_CALLS_IR: &str = r#"memory 16
func (i32) -> (i64) {
block 0 (vh: i32) {
  vfive = i64.const 5
  vr0 = call.cap 268435456 1 (i64) -> (i64) vh (vfive)
  vseven = i64.const 7
  vr1 = call.cap 268435456 1 (i64) -> (i64) vh (vseven)
  vk = i64.const 1000
  vm = i64.mul vr0 vk
  vsum = i64.add vm vr1
  return vsum
  }
}
"#;

const READ_ONCE_IR: &str = r#"memory 16
func (i32) -> (i64) {
block 0 (vin: i32) {
  vptr = i64.const 17408
  vlen = i64.const 64
  vn = call.cap 0 0 (i64, i64) -> (i64) vin (vptr, vlen)
  return vn
  }
}
"#;

const STOP_SELF_IR: &str = r#"memory 16
func (i32, i32) -> (i64) {
block 0 (vstop: i32, vcont: i32) {
  vz = i64.const 0
  vs = call.cap 268435456 0 (i64) -> (i64) vstop (vz)
  vc = call.cap 268435456 0 (i64) -> (i64) vcont (vz)
  vk = i64.const 1000
  vr = i64.add vk vc
  return vr
  }
}
"#;

const GROW_IR: &str = r#"memory 16
func (i32) -> (i64) {
block 0 (vas: i32) {
  voff = i64.const 65536
  vlen = i64.const 65536
  vprot = i32.const 3
  vr = call.cap 3 0 (i64, i64, i32) -> (i64) vas (voff, vlen, vprot)
  vaddr = i64.const 65552
  vmark = i64.const 424242
  i64.store vaddr vmark
  vl = i64.load vaddr
  vk = i64.const 10
  vm = i64.mul vr vk
  vs = i64.add vm vl
  return vs
  }
}
"#;

const REGION_IR: &str = r#"memory 18
func (i32) -> (i64) {
block 0 (vrh: i32) {
  vlen = call.cap 4 3 () -> (i64) vrh ()
  vro = i64.const 0
  vprot = i32.const 3
  va = i64.const 65536
  vm0 = call.cap 4 0 (i64, i64, i64, i32) -> (i64) vrh (va, vro, vlen, vprot)
  vb = i64.add va vlen
  vm1 = call.cap 4 0 (i64, i64, i64, i32) -> (i64) vrh (vb, vro, vlen, vprot)
  vin = i64.const 41
  i64.store va vin
  vout = i64.load vb
  vk = i64.const 1000
  vh = i64.const 100
  vx = i64.mul vm0 vk
  vy = i64.mul vm1 vh
  vxy = i64.add vx vy
  vs = i64.add vxy vout
  return vs
  }
}
"#;

const UNIT_IR: &str = r#"memory 16
func (i64) -> (i64) {
block 0 (v0: i64) {
  v100 = i64.const 100
  vr = i64.add v0 v100
  return vr
  }
}
"#;

const BLOB_AT: u64 = 20480;

fn guest_jit_ir() -> String {
    let blob = temen_encode::encode_module(&parse_ir(UNIT_IR));
    let bytes = escape_bytes(&blob);
    format!(
        "memory 16
data {BLOB_AT} \"{bytes}\"
func (i32) -> (i64) {{
block 0 (vjit: i32) {{
  vat = i64.const {BLOB_AT}
  vlen = i64.const {len}
  vc = call.cap 9 0 (i64, i64) -> (i64) vjit (vat, vlen)
  vslot = call.cap 9 3 (i64) -> (i64) vjit (vc)
  vs32 = i32.wrap_i64 vslot
  vfive = i64.const 5
  vr0 = call.dyn (i64) -> (i64) vs32 (vfive)
  vseven = i64.const 7
  vr1 = call.cap 9 1 (i64, i64) -> (i64) vjit (vc, vseven)
  vk = i64.const 1000
  vm = i64.mul vr0 vk
  vs = i64.add vm vr1
  return vs
  }}
}}
",
        len = blob.len(),
    )
}

/// PIC library unit: reads its relocated `data.self 0` (`42`) and returns `x + 42`.
pub const PIC_LIB_UNIT_IR: &str = r#"memory 16
data 0 "\x2a\x00\x00\x00\x00\x00\x00\x00"
export 0 func "add_own" 0
func (i64) -> (i64) {
block 0 (x: i64) {
  p = data.self 0
  own = i64.load p
  s = i64.add x own
  return s
  }
}
"#;

fn pic_library_host_ir() -> String {
    let sym = temen_encode::encode_symbol_table(&SymbolTable {
        place: Some(20480),
        ..Default::default()
    });
    let sym_bytes = escape_bytes(&sym);
    format!(
        "memory 16
data 36864 \"{sym_bytes}\"
func (i32, i32) -> (i64) {{
block 0 (vjit: i32, vlib: i32) {{
  vsp = i64.const 36864
  vsl = i64.const {sym_len}
  vlib64 = i64.extend_i32_u vlib
  vu = call.cap 9 7 (i64, i64, i64) -> (i64) vjit (vlib64, vsp, vsl)
  varg = i64.const 10
  vr = call.cap 9 1 (i64, i64) -> (i64) vjit (vu, varg)
  return vr
  }}
}}
",
        sym_len = sym.len(),
    )
}

const SERVER_IR: &str = r#"
memory 16
type 0 func (i64) -> (i64)
type 1 interface { bump: 0 }
export 0 interface "counter" 1 { bump: 1 }

func () -> (i64) {
block 0 () {
  va = i64.const 16384
  vseed = i64.const 7
  i64.store va vseed
  vz = i32.const 0
  vzero = i64.const 0
  vn = call.cap 4294967295 9 (i64) -> (i64) vz (vzero)
  vafter = i64.load va
  vk = i64.const 1000
  vm = i64.mul vn vk
  vr = i64.add vm vafter
  return vr
  }
}

func (i64) -> (i64) {
block 0 (vx: i64) {
  va = i64.const 16384
  vold = i64.load va
  vnew = i64.add vold vx
  i64.store va vnew
  return vold
  }
}
"#;

// ---- Authority & handle-liveness probes (#1743) --------------------------------------------------

const AUTHORITY_UNGRANTED: &str = r#"memory 16
func () -> (i64) {
block 0 () {
  vbad = i32.const 123456
  vr = call.cap 2 0 () -> (i64) vbad ()
  return vr
  }
}
"#;

const AUTHORITY_CLOSED_REUSE: &str = r#"memory 16
func (i32) -> (i64) {
block 0 (vreg: i32) {
  voff = i64.const 0
  vbadge = i64.const 1
  vpost = call.cap 4 5 (i64, i64) -> (i32) vreg (voff, vbadge)
  vcls = call.cap 5 1 () -> (i64) vpost ()
  vafter = call.cap 5 0 () -> (i64) vpost ()
  return vafter
  }
}
"#;

const AUTHORITY_READONLY_REGION: &str = r#"memory 18
func (i32) -> (i64) {
block 0 (vreg: i32) {
  vlen = call.cap 4 3 () -> (i64) vreg ()
  vro_h = call.cap 4 6 () -> (i32) vreg ()
  vro = i64.const 0
  va = i64.const 65536
  vprot_rw = i32.const 3
  vrefused = call.cap 4 0 (i64, i64, i64, i32) -> (i64) vro_h (va, vro, vlen, vprot_rw)
  vprot_ro = i32.const 1
  vok = call.cap 4 0 (i64, i64, i64, i32) -> (i64) vro_h (va, vro, vlen, vprot_ro)
  vk = i64.const 100
  vm = i64.mul vok vk
  vr = i64.add vm vrefused
  return vr
  }
}
"#;
