//! The run-mode matrix's **probes** (#2545): one small program per guest feature, the powerbox it
//! runs with, and the expected answer. `run_mode_conformance.rs` runs each on every runner the
//! manifest lists.
//!
//! The embedder a runner plays ([`Embedder`], [`Stopper`], [`Outside`]) is here too, so
//! `axis_conformance.rs`, which runs the frontier's capability probes on the same runners, includes
//! this module for it.

#![allow(dead_code)]

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::Duration;

use temen_durable::transform_module_assume_confined;
use temen_ir::durable_abi::ShadowArena;
use temen_ir::{Module, SpawnRec};
use temen_kernel::{CapOutcome, ContextId, DomainControl, DomainId, GuestMem, Limits, WaitableId};
use temen_parity::run_modes::Feature;
use temen_runtime::{compile_bytecode, CapHandler, InitialSvcRequest, RuntimeSharedRegion};

use crate::support::capability_probe::{durable_jit_config, AsyncPlus100Cap, ProbeBox};

/// One feature's probe.
#[derive(Clone, Copy)]
pub struct Probe {
    pub feature: Feature,
    pub src: fn() -> String,
    /// The powerbox and entry arguments, built fresh for each run from the run's module and the
    /// embedder that runs it.
    pub setup: fn(&Module, &Embedder) -> (ProbeBox, Vec<i64>),
    /// What the embedder does from outside the run, beside answering its calls.
    pub outside: Outside,
    /// The reference answer: what the entry returns.
    pub want: i64,
}

/// What a probe's embedder does from outside the run. Each runner does it the way its embedder
/// would.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Outside {
    /// Nothing.
    Nothing,
    /// It supplies these bytes on stdin after the run has read: a run it holds is fed when it waits
    /// on them, and any other run pulls them from a source that blocks until they arrive.
    Feed(&'static [u8]),
    /// It continues the process the probe stops ([`Embedder::stopper`]). A run it holds is
    /// continued when it waits on that. A run nobody holds faults when its embedder has not said
    /// it may act from outside, and waits for the continue when it has (#2529).
    Continue,
}

/// One run's embedder, as far as a probe reaches it.
#[derive(Clone, Default)]
pub struct Embedder {
    /// The job control it holds over the run's process.
    pub stopper: Arc<Stopper>,
    /// Whether it freezes and thaws the run.
    pub durable: bool,
}

impl Embedder {
    pub fn durable() -> Embedder {
        Embedder {
            durable: true,
            ..Embedder::default()
        }
    }

    pub fn image(&self, m: Module) -> Module {
        if self.durable {
            instrumented(&m).expect("every probe's module instruments")
        } else {
            m
        }
    }

    pub fn grant_module(&self, pb: &mut ProbeBox, m: &Module) -> i32 {
        let eng = compile_bytecode(m).expect("compile child image");
        pb.grant_module(eng, self.durable)
    }
}

/// The shadow arena a durable run's modules declare (INVARIANTS #16): four context regions, in a
/// part of the window no probe uses.
pub const ARENA: ShadowArena = ShadowArena::new(32768, 49152);

/// `m` made durable: its window, at least 64 KiB, declares [`ARENA`], and the `temen-durable`
/// transform instruments it on the guarantee that the guest leaves the arena alone, which every
/// probe does.
pub fn instrumented(m: &Module) -> Result<Module, String> {
    let mut m = m.clone();
    let size_log2 = m.memory.map_or(16, |w| w.size_log2.max(16));
    m.memory = Some(temen_ir::Memory {
        size_log2,
        shadow: Some(ARENA),
    });
    let inst = transform_module_assume_confined(&m)
        .map_err(|e| format!("the transform refuses the module: {e:?}"))?;
    temen_verify::verify_module(&inst).map_err(|e| format!("{e:?}"))?;
    Ok(inst)
}

/// An embedder's job control over `temen_kernel::DomainControl::set_paused`: the guest stops its
/// own domain via a host call (`StopCap`), and the embedder continues it.
#[derive(Default)]
pub struct Stopper {
    ctl: Mutex<Option<DomainControl>>,
    stopped: AtomicBool,
    continued: AtomicBool,
    asked: (Mutex<bool>, Condvar),
    closed: AtomicBool,
}

impl Stopper {
    pub fn attach(&self, ctl: DomainControl) {
        let mut slot = self.ctl.lock().unwrap();
        if self.is_stopped() {
            ctl.set_paused(true);
        }
        *slot = Some(ctl);
    }

    pub fn set(&self, stopped: bool) {
        if !stopped {
            self.continued.store(true, Ordering::SeqCst);
        }
        {
            let slot = self.ctl.lock().unwrap();
            self.stopped.store(stopped, Ordering::SeqCst);
            if let Some(ref ctl) = *slot {
                ctl.set_paused(stopped);
            }
        }
        if stopped {
            self.wake_waiter();
        }
    }

    pub fn is_stopped(&self) -> bool {
        self.stopped.load(Ordering::SeqCst)
    }

    pub fn continue_each_stop(&self) {
        let (asked, cv) = &self.asked;
        loop {
            let mut a = asked.lock().unwrap();
            while !*a {
                a = cv.wait(a).unwrap();
            }
            *a = false;
            drop(a);
            if self.closed.load(Ordering::SeqCst) {
                return;
            }
            if self.is_stopped() {
                self.set(false);
            }
        }
    }

    pub fn close(&self) {
        self.closed.store(true, Ordering::SeqCst);
        self.wake_waiter();
    }

    fn wake_waiter(&self) {
        *self.asked.0.lock().unwrap() = true;
        self.asked.1.notify_all();
    }
}

struct StopCap(Arc<Stopper>);
impl CapHandler for StopCap {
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
        self.0.set(true);
        CapOutcome::Ready(vec![0])
    }
}

struct ContinuedCap(Arc<Stopper>);
impl CapHandler for ContinuedCap {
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
        CapOutcome::Ready(vec![i64::from(self.0.continued.load(Ordering::SeqCst))])
    }
}

pub fn module(src: &str) -> Module {
    let m = temen_text::parse_module(src).expect("parse");
    temen_verify::verify_module(&m).expect("verify");
    m
}

pub fn probes() -> Vec<Probe> {
    vec![
        Probe {
            feature: Feature::Threads,
            src: || THREADS.into(),
            setup: |_, _| bare(),
            outside: Outside::Nothing,
            want: 212,
        },
        Probe {
            feature: Feature::Fibers,
            src: || FIBERS.into(),
            setup: |_, _| bare(),
            outside: Outside::Nothing,
            want: 10,
        },
        Probe {
            feature: Feature::Children,
            src: children,
            setup: |_, e| child_powerbox(e),
            outside: Outside::Nothing,
            want: 42,
        },
        Probe {
            feature: Feature::Fork,
            src: fork,
            setup: |m, e| fork_powerbox(m, e),
            outside: Outside::Nothing,
            want: 100,
        },
        Probe {
            feature: Feature::Exec,
            src: || EXEC.into(),
            setup: |_, e| exec_powerbox(e),
            outside: Outside::Nothing,
            want: 42,
        },
        Probe {
            feature: Feature::HostAnswered,
            src: || TWO_CALLS.into(),
            setup: |_, _| host_answered(),
            outside: Outside::Nothing,
            want: 105_107,
        },
        Probe {
            feature: Feature::Offloaded,
            src: || TWO_CALLS.into(),
            setup: |_, _| offloaded(),
            outside: Outside::Nothing,
            want: 105_107,
        },
        Probe {
            feature: Feature::StdinLater,
            src: || READ_ONCE.into(),
            setup: |_, _| stdin(),
            outside: Outside::Feed(b"abc"),
            want: 3,
        },
        Probe {
            feature: Feature::Signals,
            src: || STOP_SELF.into(),
            setup: |_, e| stop_self(e),
            outside: Outside::Continue,
            want: 1001,
        },
        Probe {
            feature: Feature::GrowingWindow,
            src: || GROW.into(),
            setup: |_, _| memory(),
            outside: Outside::Nothing,
            want: 424_242,
        },
        Probe {
            feature: Feature::SharedRegion,
            src: || REGION.into(),
            setup: |_, _| region(),
            outside: Outside::Nothing,
            want: 41,
        },
        Probe {
            feature: Feature::GuestJit,
            src: guest_jit,
            setup: |_, e| jit_powerbox(e),
            outside: Outside::Nothing,
            want: 105_107,
        },
        Probe {
            feature: Feature::Serving,
            src: || SERVER.into(),
            setup: |_, _| serve_powerbox(),
            outside: Outside::Nothing,
            want: 2042,
        },
    ]
}

// ---- threads and fibers ---------------------------------------------------------------------------

fn bare() -> (ProbeBox, Vec<i64>) {
    (ProbeBox::new(), Vec::new())
}

const THREADS: &str = r#"memory 16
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

const FIBERS: &str = r#"memory 16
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

// ---- processes ------------------------------------------------------------------------------------

const CHILD_42: &str = "memory 12
func (i64) -> (i64) {
block 0 (v0: i64) {
  vr = i64.const 42
  return vr
  }
}
";

const REC_AT: u64 = 17536;

fn children() -> String {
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
        rec = crate::rec::segment(REC_AT, &SpawnRec::default()),
    )
}

fn child_powerbox(e: &Embedder) -> (ProbeBox, Vec<i64>) {
    let mut pb = ProbeBox::new();
    let i = pb.grant_instantiator();
    let c = e.grant_module(&mut pb, &e.image(module(CHILD_42)));
    let b = pb.grant_budget(Limits {
        fuel: 5_000_000,
        ..Limits::default()
    });
    (pb, [i, c, b].into_iter().map(i64::from).collect())
}

fn fork() -> String {
    let caller = SpawnRec {
        grants_ptr: 16640,
        grants_n: 2,
        ..SpawnRec::default()
    };
    format!(
        "{FORK_TWIN}{}{}",
        crate::rec::segment(17536, &SpawnRec::default()),
        crate::rec::segment(17664, &caller)
    )
}

const FORK_TWIN: &str = r#"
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

fn fork_powerbox(m: &Module, e: &Embedder) -> (ProbeBox, Vec<i64>) {
    let mut pb = ProbeBox::new();
    let inst = pb.grant_instantiator();
    let out = pb.grant_stdout();
    let budget = pb.grant_budget(Limits {
        mem: 8 << 20,
        ..Limits::default()
    });
    let s = e.grant_module(&mut pb, &temen_ir::child_image_at(m, 1).expect("child 1"));
    let c = e.grant_module(&mut pb, &temen_ir::child_image_at(m, 4).expect("child 4"));
    (
        pb,
        [inst, out, budget, s, c]
            .into_iter()
            .map(i64::from)
            .collect(),
    )
}

const EXEC: &str = r#"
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

const EXEC_CMD: &str = r#"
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

fn exec_powerbox(e: &Embedder) -> (ProbeBox, Vec<i64>) {
    let mut pb = ProbeBox::new();
    let inst = pb.grant_instantiator();
    let stream = pb.grant_stdout();
    let cmd = e.grant_module(&mut pb, &e.image(module(EXEC_CMD)));
    (pb, vec![i64::from(inst), i64::from(cmd), i64::from(stream)])
}

// ---- host calls and input -------------------------------------------------------------------------

const TWO_CALLS: &str = r#"memory 16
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

fn host_answered() -> (ProbeBox, Vec<i64>) {
    let mut pb = ProbeBox::new();
    let (cap, ctl_slot) =
        AsyncPlus100Cap::new(Some(Duration::from_millis(1)), WaitableId(0x6100_0001));
    pb.on_domain_created(move |_id, ctl| {
        *ctl_slot.lock().unwrap_or_else(|e| e.into_inner()) = Some(ctl);
    });
    let h = pb.grant_host_proc("plus100", cap);
    (pb, vec![i64::from(h)])
}

fn offloaded() -> (ProbeBox, Vec<i64>) {
    let mut pb = ProbeBox::new();
    let (cap, ctl_slot) = AsyncPlus100Cap::new(None, WaitableId(0x6100_0002));
    pb.on_domain_created(move |_id, ctl| {
        *ctl_slot.lock().unwrap_or_else(|e| e.into_inner()) = Some(ctl);
    });
    let h = pb.grant_host_proc("plus100", cap);
    (pb, vec![i64::from(h)])
}

const READ_ONCE: &str = r#"memory 16
func (i32) -> (i64) {
block 0 (vin: i32) {
  vptr = i64.const 17408
  vlen = i64.const 64
  vn = call.cap 0 0 (i64, i64) -> (i64) vin (vptr, vlen)
  return vn
  }
}
"#;

fn stdin() -> (ProbeBox, Vec<i64>) {
    let mut pb = ProbeBox::new();
    let vin = pb.grant_stdin();
    (pb, vec![i64::from(vin)])
}

// ---- job control ----------------------------------------------------------------------------------

const STOP_SELF: &str = r#"memory 16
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

fn stop_self(e: &Embedder) -> (ProbeBox, Vec<i64>) {
    let mut pb = ProbeBox::new();
    let stopper = Arc::clone(&e.stopper);
    pb.on_domain_created(move |_id, ctl| {
        stopper.attach(ctl);
    });
    let stop = pb.grant_host_proc("stop", Arc::new(StopCap(Arc::clone(&e.stopper))));
    let cont = pb.grant_host_proc("continued", Arc::new(ContinuedCap(Arc::clone(&e.stopper))));
    (pb, vec![i64::from(stop), i64::from(cont)])
}

// ---- memory ---------------------------------------------------------------------------------------

const GROW: &str = r#"memory 16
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

fn memory() -> (ProbeBox, Vec<i64>) {
    let mut pb = ProbeBox::new();
    let a = pb.grant_address_space(0, u64::MAX);
    (pb, vec![i64::from(a)])
}

const REGION: &str = r#"memory 18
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

fn region() -> (ProbeBox, Vec<i64>) {
    let mut pb = ProbeBox::new();
    let page = temen_runtime::host_region_granularity() as usize;
    let backing = temen_run::new_runtime_shared_region(page).expect("an OS shared-memory object");
    let reg = RuntimeSharedRegion::from_backing(backing);
    let r = pb.grant_shared_region(reg);
    (pb, vec![i64::from(r)])
}

// ---- code -----------------------------------------------------------------------------------------

const UNIT: &str = r#"memory 16
func (i64) -> (i64) {
block 0 (v0: i64) {
  v100 = i64.const 100
  vr = i64.add v0 v100
  return vr
  }
}
"#;

const BLOB_AT: u64 = 20480;

fn guest_jit() -> String {
    let blob = temen_encode::encode_module(&module(UNIT));
    let bytes: String = blob.iter().map(|b| format!("\\x{b:02x}")).collect();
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

fn jit_powerbox(e: &Embedder) -> (ProbeBox, Vec<i64>) {
    let mut pb = ProbeBox::new();
    let jit = pb.grant_jit(durable_jit_config(e.durable, 4));
    (pb, vec![i64::from(jit)])
}

const SERVER: &str = r#"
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

fn serve_powerbox() -> (ProbeBox, Vec<i64>) {
    let mut pb = ProbeBox::new();
    for x in [5, 30] {
        pb.initial_svc_requests.push(InitialSvcRequest {
            export_idx: 0,
            op: 0,
            args: vec![x],
            reply_slot: Arc::new(Mutex::new(None)),
        });
    }
    (pb, Vec::new())
}
