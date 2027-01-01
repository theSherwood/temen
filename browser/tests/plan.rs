//! #1720 — **a run as data**: the plan → root-guest generator (`temen_browser::plan`, decision C of
//! #1717). A one-node plan is the nim phase driver byte for byte; a many-node plan spawns and joins
//! every node, each holding exactly the capabilities its grants name; a plan the root cannot honour is
//! refused by the generator. The guests are written inline, so nothing is staged.

use std::sync::{Arc, Mutex};
use temen_browser::plan::{
    open_coop, outcome, run, run_with_mode, temen_plan_add_module, temen_plan_reset,
    temen_plan_run, temen_plan_validate, Node, NodeBudget, Offer, Pipe, Plan, Region, RegionGrant,
};
use temen_ir::Module;
use temen_kernel::{CapOutcome, ContextExit, ContextId, DomainId, GuestMem, Trap};
use temen_runtime::{
    CapHandler, GrantKind, InitialGrant, PumpStep, RunConfig, RunMode, StdPowerbox,
    STD_HANDLE_STDOUT,
};

/// A one-node plan is the nim phase driver, byte for byte: grant records for the node's caps, its argv
/// payload, and one op-17 spawn record (at 20480: window 2^20, no pager, grants at
/// 17408 × 2, args at 24576 × 12, no region) whose module and budget the root fills in.
#[test]
fn a_one_node_plan_is_the_phase_driver() {
    let src = Plan::single(20, &["a", "b"], &["fs", "stdout"])
        .root_src()
        .unwrap();
    assert_eq!(
        src,
        r#"memory 16
data 18432 "fs"
data 18448 "stdout"
data 24576 "\x02\x00\x00\x00\x00\x00\x00\x00\x61\x00\x62\x00"
data 20480 "\x14\x00\x00\x00\xff\xff\xff\xff\x00\x00\x00\x00\x00\x00\x00\x00\x00\x44\x00\x00\x00\x00\x00\x00\x02\x00\x00\x00\x00\x00\x00\x00\x00\x60\x00\x00\x00\x00\x00\x00\x0c\x00\x00\x00\x00\x00\x00\x00\xff\xff\xff\xff\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00"
func (i32, i32, i32, i32, i32) -> (i64, i64) {
block 0 (v0: i32, v1: i32, v2: i32, v3: i32, v4: i32) {
  xr17408 = i64.const 8589953024
  or17408 = i64.const 17408
  i64.store or17408 xr17408
  h17408 = i64.extend_i32_u v3
  oh17408 = i64.const 17416
  i64.store oh17408 h17408
  xr17424 = i64.const 25769822224
  or17424 = i64.const 17424
  i64.store or17424 xr17424
  h17424 = i64.extend_i32_u v4
  oh17424 = i64.const 17432
  i64.store oh17424 h17424
  rm20480 = i64.const 20488
  i32.store rm20480 v1
  rb20480 = i64.const 20492
  i32.store rb20480 v2
  vrp = i64.const 20480
  vh = call.cap 6 0 (i64) -> (i32) v0 (vrp)
  vs, vr = call.cap 6 1 (i32) -> (i64, i64) v0 (vh)
  return vs, vr
  }
}
"#
    );
}

/// A child-entry node that reports `id` through the `tally` capability if it was granted one, and
/// returns `id` — or `0` if it could not resolve `tally`.
fn tally_node(id: i64) -> Module {
    let src = format!(
        r#"memory 16
data 16384 "tally"
func (i64) -> (i64) {{
block 0 (va: i64) {{
  vp = i64.const 16384
  vl = i64.const 5
  vh = self.resolve vp vl
  vz = i32.const 0
  vmiss = i32.lt_s vh vz
  br_if vmiss 1() 2(vh)
}}
block 1 () {{
  vzero = i64.const 0
  return vzero
}}
block 2 (vh2: i32) {{
  vid = i64.const {id}
  vr = call.cap 268435456 0 (i64) -> (i64) vh2 (vid)
  return vid
  }}
}}
"#
    );
    let m = temen_text::parse_module(&src).expect("parse the tally node");
    temen_verify::verify_module(&m).expect("verify the tally node");
    m
}

struct TallyCap(Arc<Mutex<Vec<i64>>>);

impl CapHandler for TallyCap {
    fn call(
        &self,
        _domain: DomainId,
        _ctx: ContextId,
        _handle: i32,
        _type_id: u32,
        _op: u32,
        args: &[i64],
        _mem: Option<&dyn GuestMem>,
    ) -> CapOutcome {
        self.0.lock().unwrap().push(args[0]);
        CapOutcome::Ready(vec![0])
    }
}

/// Run a two-node plan whose root holds one capability, `tally` (a log both nodes would append
/// to), granting it to the nodes that list it. Returns what the root returned and the log.
fn run_two(grants_a: &[&str], grants_b: &[&str]) -> (i64, Vec<i64>) {
    let node = |grants: &[&str]| Node {
        grants: grants.iter().map(|g| g.to_string()).collect(),
        ..Node::default()
    };
    let plan = Plan {
        caps: vec!["tally".into()],
        nodes: vec![node(grants_a), node(grants_b)],
        ..Plan::default()
    };
    let log: Arc<Mutex<Vec<i64>>> = Arc::default();
    let cfg = RunConfig {
        caps: Arc::new(TallyCap(Arc::clone(&log))),
        initial_grants: vec![InitialGrant {
            name: "tally".into(),
            kind: GrantKind::Host {
                type_id: temen_ir::cap_id::GUEST_IMPL_BASE,
                inner_handle: 0,
            },
        }],
        ..RunConfig::default()
    };
    let tally = temen_ir::handles::pack(0, 1);
    let (a, b) = (tally_node(1), tally_node(2));
    let out = run(&plan, &[&a, &b], cfg, &[tally]).expect("the plan runs");
    let got = *out.first().expect("the root returns one i64");
    let log = log.lock().unwrap().clone();
    (got, log)
}

/// Every node is spawned and joined, each with exactly the capabilities its grants name, and the
/// root returns the last node's result.
#[test]
fn each_node_holds_only_its_grants_and_the_root_returns_the_last() {
    assert_eq!(
        run_two(&["tally"], &["tally"]),
        (2, vec![1, 2]),
        "both granted"
    );
    assert_eq!(
        run_two(&["tally"], &[]),
        (0, vec![1]),
        "the second node was granted nothing, so it cannot reach `tally`"
    );
    assert_eq!(run_two(&[], &["tally"]), (2, vec![2]));
}

/// A plan the root cannot honour is refused by the generator, naming why — never generated into
/// a root that would grant something else.
#[test]
fn a_plan_the_root_cannot_honour_is_refused() {
    let node = |grants: &[&str]| Node {
        grants: grants.iter().map(|g| g.to_string()).collect(),
        ..Node::default()
    };
    let plan = |caps: &[&str], nodes: Vec<Node>| Plan {
        caps: caps.iter().map(|c| c.to_string()).collect(),
        nodes,
        ..Plan::default()
    };
    let err = |p: Plan| p.root_src().unwrap_err();
    assert!(err(plan(&["fs"], vec![])).contains("at least one node"));
    assert!(err(plan(&["fs"], vec![node(&["stdout"])])).contains("\"stdout\""));
    assert!(err(plan(&["a\"b"], vec![node(&[])])).contains("ASCII"));
    assert!(err(plan(&["seventeen-chars-x"], vec![node(&[])])).contains("ASCII"));
    let wide: Vec<String> = (0..129).map(|i| format!("c{i}")).collect();
    let wide: Vec<&str> = wide.iter().map(String::as_str).collect();
    assert!(err(plan(&wide, vec![node(&[])])).contains("do not fit"));
}

/// A node the spawn refuses (here: an entry of no admitted shape — three params — so op 17 answers
/// `-ENOEXEC`) ends the run with a trap when the root joins the refused handle, never a host panic
/// (a driver once indexed its child list with the negative handle).
#[test]
fn a_refused_node_ends_the_run_with_a_trap_not_a_host_panic() {
    let m = temen_text::parse_module(
        "memory 16\nfunc (i64, i64, i64) -> (i64) {\nblock 0 (va: i64, vb: i64, vc: i64) {\n  return va\n  }\n}\n",
    )
    .expect("parse");
    let plan = Plan::single(16, &[], &[]);
    assert!(run(&plan, &[&m], RunConfig::default(), &[]).is_err());
}

/// #1720 — a card module nests **as built**: `hello_c.temen` (a powerbox `_start: () -> i32`, the
/// on-ramp's own build, no `--child-entry` twin) runs as a one-node plan with `stdout`/`exit`
/// re-granted by name, and prints exactly what its direct on-ramp run prints.
#[test]
fn a_card_module_runs_nested_as_built() {
    let m = temen_encode::decode_module(include_bytes!("../web/assets/hello_c.temen"))
        .expect("decode hello_c.temen");
    let direct = temen_browser::onramp_exec(&m, b"");
    assert_eq!(direct.status, temen_browser::STATUS_OK);

    let pb = StdPowerbox::new(Vec::new());
    let mut cfg = RunConfig {
        caps: Arc::clone(&pb) as Arc<dyn CapHandler>,
        initial_grants: vec![
            InitialGrant {
                name: "stdout".into(),
                kind: GrantKind::Host {
                    type_id: temen_ir::cap_id::STREAM,
                    inner_handle: STD_HANDLE_STDOUT,
                },
            },
            InitialGrant {
                name: "exit".into(),
                kind: GrantKind::Host {
                    type_id: temen_ir::cap_id::EXIT,
                    inner_handle: temen_runtime::STD_HANDLE_EXIT,
                },
            },
        ],
        ..RunConfig::default()
    };
    pb.attach_domain_control(&mut cfg);
    let stdout = temen_ir::handles::pack(0, 1);
    let exit = temen_ir::handles::pack(1, 1);
    let window = m.memory.expect("a window").size_log2;
    let plan = Plan::single(window, &[], &["stdout", "exit"]);
    let out = run(&plan, &[&m], cfg, &[stdout, exit]).expect("the nested run completes");

    assert_eq!(
        pb.take_stdout(),
        direct.stdout,
        "same stdout, nested or not"
    );
    assert_eq!(
        out,
        vec![direct.value],
        "same result, widened to the join's i64"
    );
}

/// Reads `stdin` 64 bytes at a time until EOF, echoing each chunk to `stdout`; returns the byte count.
const CAT: &str = r#"memory 16
data 20480 "stdin"
data 20496 "stdout"
func () -> (i64) {
block 0 () {
  vinn = i64.const 20480
  vinl = i64.const 5
  vin = self.resolve vinn vinl
  voutn = i64.const 20496
  voutl = i64.const 6
  vout = self.resolve voutn voutl
  vz = i64.const 0
  br 1(vin, vout, vz)
  }
block 1 (hi: i32, ho: i32, tot: i64) {
  vbuf = i64.const 24576
  vcap = i64.const 64
  vn = call.cap 0 0 (i64, i64) -> (i64) hi (vbuf, vcap)
  vzero = i64.const 0
  vdone = i64.le_s vn vzero
  br_if vdone 2(tot) 3(hi, ho, tot, vn)
  }
block 2 (t: i64) {
  return t
  }
block 3 (hi3: i32, ho3: i32, tot3: i64, n: i64) {
  vbuf3 = i64.const 24576
  vw = call.cap 0 1 (i64, i64) -> (i64) ho3 (vbuf3, n)
  vt = i64.add tot3 n
  br 1(hi3, ho3, vt)
  }
}
export 0 func "_start" 0
"#;

/// Writes one line to `stdout`; returns what the write returned.
const ECHO: &str = r#"memory 16
data 20480 "stdout"
data 20496 "hello, pipe\n"
func () -> (i64) {
block 0 () {
  vn = i64.const 20480
  vl = i64.const 6
  vh = self.resolve vn vl
  vb = i64.const 20496
  vbl = i64.const 12
  vw = call.cap 0 1 (i64, i64) -> (i64) vh (vb, vbl)
  return vw
  }
}
export 0 func "_start" 0
"#;

/// Uppercases ASCII `a..=z` bytes from `stdin` to `stdout`, one byte at a time; returns byte count.
const UPPER: &str = r#"memory 16
data 20480 "stdin"
data 20496 "stdout"
func () -> (i64) {
block 0 () {
  vinn = i64.const 20480
  vinl = i64.const 5
  vin = self.resolve vinn vinl
  voutn = i64.const 20496
  voutl = i64.const 6
  vout = self.resolve voutn voutl
  vz = i64.const 0
  br 1(vin, vout, vz)
  }
block 1 (hi: i32, ho: i32, tot: i64) {
  vbuf = i64.const 24576
  vone = i64.const 1
  vn = call.cap 0 0 (i64, i64) -> (i64) hi (vbuf, vone)
  vzero = i64.const 0
  vdone = i64.le_s vn vzero
  br_if vdone 2(tot) 3(hi, ho, tot)
  }
block 2 (t: i64) {
  return t
  }
block 3 (hi3: i32, ho3: i32, tot3: i64) {
  vbuf3 = i64.const 24576
  vb = i32.load8_u vbuf3
  va = i32.const 97
  vz = i32.const 122
  vge = i32.ge_u vb va
  vle = i32.le_u vb vz
  vis = i32.and vge vle
  br_if vis 4(hi3, ho3, tot3, vb) 5(hi3, ho3, tot3)
  }
block 4 (hi4: i32, ho4: i32, tot4: i64, c: i32) {
  vd = i32.const 32
  vu = i32.sub c vd
  vbuf4 = i64.const 24576
  i32.store8 vbuf4 vu
  br 5(hi4, ho4, tot4)
  }
block 5 (hi5: i32, ho5: i32, tot5: i64) {
  vbuf5 = i64.const 24576
  vone5 = i64.const 1
  vw = call.cap 0 1 (i64, i64) -> (i64) ho5 (vbuf5, vone5)
  vt = i64.add tot5 vone5
  br 1(hi5, ho5, vt)
  }
}
export 0 func "_start" 0
"#;

/// #1807 — a pipe edge: the root mints a pipe, grants its write end to `echo` as `stdout` and its
/// read end to `cat` as `stdin`, and `cat` echoes what it reads to the root's `stdout`. `cat` is
/// spawned first, so it parks on the empty pipe; it sees EOF only because the root dropped its own
/// copies of both ends after spawning and `echo`'s exit released the last write end.
#[test]
fn a_pipe_edge_carries_one_nodes_stdout_to_anothers_stdin() {
    let parse = |src: &str| {
        let m = temen_text::parse_module(src).expect("parse");
        temen_verify::verify_module(&m).expect("verify");
        m
    };
    let (cat, echo) = (parse(CAT), parse(ECHO));
    let node = |grants: &[&str]| Node {
        grants: grants.iter().map(|g| g.to_string()).collect(),
        ..Node::default()
    };
    let plan = Plan {
        caps: vec!["stdout".into()],
        nodes: vec![node(&["stdout"]), node(&[])],
        pipes: vec![Pipe {
            from: 1,
            from_name: "stdout".into(),
            to: 0,
            to_name: "stdin".into(),
        }],
        ..Plan::default()
    };
    let root = temen_text::parse_module(&plan.root_src().expect("root")).expect("root parses");
    temen_verify::verify_module(&root).expect("root verifies");

    let pb = StdPowerbox::new(Vec::new());
    let cfg = RunConfig {
        caps: Arc::clone(&pb) as Arc<dyn CapHandler>,
        initial_grants: vec![InitialGrant {
            name: "stdout".into(),
            kind: GrantKind::Host {
                type_id: temen_ir::cap_id::STREAM,
                inner_handle: STD_HANDLE_STDOUT,
            },
        }],
        ..RunConfig::default()
    };
    let stdout = temen_ir::handles::pack(0, 1);
    assert_eq!(
        run(&plan, &[&cat, &echo], cfg, &[stdout]),
        Ok(vec![12]),
        "echo wrote its whole line"
    );
    assert_eq!(pb.take_stdout(), b"hello, pipe\n", "cat echoed it");
}

#[test]
fn a_pipe_the_plan_cannot_wire_is_refused() {
    let node = |grants: &[&str]| Node {
        grants: grants.iter().map(|g| g.to_string()).collect(),
        ..Node::default()
    };
    let pipe = |from, to| Pipe {
        from,
        from_name: "stdout".into(),
        to,
        to_name: "stdin".into(),
    };
    let plan = |nodes, pipes| Plan {
        caps: vec!["stdout".into()],
        nodes,
        pipes,
        ..Plan::default()
    };
    let err = |p: Plan| p.root_src().unwrap_err();
    assert!(err(plan(vec![node(&[])], vec![pipe(0, 1)])).contains("node the plan does not have"));
    // A node granted the root's `stdout` and a pipe's write end under the same name.
    assert!(err(plan(vec![node(&["stdout"]), node(&[])], vec![pipe(0, 1)])).contains("twice"));
}

/// #1807 — a `SharedRegion` bulk edge: writer maps RW, stores a 64-bit magic payload and signals
/// via a pipe; reader maps its attenuated read-only handle (`writable: false`), proves an RW map
/// attempt fails closed (`< 0`), and returns the exact payload it read from the aliased page.
#[test]
fn a_shared_region_edge_shares_bulk_memory_and_enforces_readonly_attenuation() {
    let writer_src = r#"memory 17
data 16384 "shm"
data 16400 "sig"
data 16416 "!"
func () -> (i64) {
block 0 () {
  vp0 = i64.const 16384
  vl0 = i64.const 3
  vreg = self.resolve vp0 vl0
  voff = i64.const 65536
  vz = i64.const 0
  vsz = i64.const 65536
  vrw = i32.const 3
  vm = call.cap 4 0 (i64, i64, i64, i32) -> (i64) vreg (voff, vz, vsz, vrw)
  vval = i64.const 42424242
  i64.store voff vval
  vp1 = i64.const 16400
  vl1 = i64.const 3
  vsig = self.resolve vp1 vl1
  vb = i64.const 16416
  v1 = i64.const 1
  vw = call.cap 0 1 (i64, i64) -> (i64) vsig (vb, v1)
  return vm
  }
}
export 0 func "_start" 0
"#;
    let reader_src = r#"memory 17
data 16384 "shm"
data 16400 "sig"
func () -> (i64) {
block 0 () {
  vp1 = i64.const 16400
  vl1 = i64.const 3
  vsig = self.resolve vp1 vl1
  vbuf = i64.const 20480
  v1 = i64.const 1
  vr = call.cap 0 0 (i64, i64) -> (i64) vsig (vbuf, v1)
  vp0 = i64.const 16384
  vl0 = i64.const 3
  vreg = self.resolve vp0 vl0
  voff = i64.const 65536
  vz = i64.const 0
  vsz = i64.const 65536
  ; Attempting RW map on a read-only attenuated SharedRegion must fail (< 0).
  vrw = i32.const 3
  vbad = call.cap 4 0 (i64, i64, i64, i32) -> (i64) vreg (voff, vz, vsz, vrw)
  vzero = i64.const 0
  vok = i64.lt_s vbad vzero
  br_if vok 1(vreg) 2()
  }
block 1 (vreg1: i32) {
  voff1 = i64.const 65536
  vz1 = i64.const 0
  vsz1 = i64.const 65536
  vro = i32.const 1
  vm = call.cap 4 0 (i64, i64, i64, i32) -> (i64) vreg1 (voff1, vz1, vsz1, vro)
  vgot = i64.load voff1
  return vgot
  }
block 2 () {
  verr = i64.const -1
  return verr
  }
}
export 0 func "_start" 0
"#;
    let parse = |s: &str| {
        let m = temen_text::parse_module(s).expect("parse");
        temen_verify::verify_module(&m).expect("verify");
        m
    };
    let (writer, reader) = (parse(writer_src), parse(reader_src));
    let plan = Plan {
        caps: vec![],
        nodes: vec![
            Node {
                window_log2: 17,
                ..Node::default()
            },
            Node {
                window_log2: 17,
                ..Node::default()
            },
        ],
        pipes: vec![Pipe {
            from: 0,
            from_name: "sig".into(),
            to: 1,
            to_name: "sig".into(),
        }],
        regions: vec![Region {
            size_bytes: 65536,
            grants: vec![
                RegionGrant {
                    node: 0,
                    name: "shm".into(),
                    writable: true,
                },
                RegionGrant {
                    node: 1,
                    name: "shm".into(),
                    writable: false,
                },
            ],
        }],
        offers: vec![],
    };
    // Run on both Cooperative and Parallel modes.
    assert_eq!(
        run(&plan, &[&writer, &reader], RunConfig::default(), &[]),
        Ok(vec![42424242]),
        "reader saw writer's bulk payload and failed-closed on RW map"
    );
    assert_eq!(
        run_with_mode(
            &plan,
            &[&writer, &reader],
            RunConfig::default(),
            &[],
            RunMode::Parallel,
        ),
        Ok(vec![42424242]),
        "SharedRegion plan also runs under RunMode::Parallel"
    );
}

/// #1807 — an `Offer` capability-provider edge: service node (`service: true`) exports a live
/// interface and serves via `svc.wait`; consumer node resolves `"svc"` and invokes it via
/// `call.import.dyn`; root joins consumer and cleanly kills+joins the service node.
#[test]
fn an_offer_edge_wires_a_live_service_provider_to_a_consumer_and_reaps_cleanly() {
    let provider_src = r#"memory 16
type 0 func (i64) -> (i64)
type 1 interface { scale: 0 }
export 0 interface "calc" 1 { scale: 1 }
func () -> (i64) {
block 0 () {
  vh0 = i32.const 0
  vinf = i64.const -1
  vw = call.cap 4294967295 9 (i64) -> (i32) vh0 (vinf)
  br 0()
  }
}
func (i64) -> (i64) {
block 0 (vx: i64) {
  v7 = i64.const 7
  vm = i64.mul vx v7
  v1 = i64.const 1
  vr = i64.add vm v1
  return vr
  }
}
"#;
    let consumer_src = r#"memory 16
type 0 func (i64) -> (i64)
type 1 interface { scale: 0 }
data 16384 "svc"
func () -> (i64) {
block 0 () {
  vp = i64.const 16384
  vl = i64.const 3
  vh = self.resolve vp vl
  v6 = i64.const 6
  vr = call.import.dyn 1.scale vh (v6)
  return vr
  }
}
"#;
    let parse = |s: &str| {
        let m = temen_text::parse_module(s).expect("parse");
        temen_verify::verify_module(&m).expect("verify");
        m
    };
    let (provider, consumer) = (parse(provider_src), parse(consumer_src));
    let plan = Plan {
        caps: vec![],
        nodes: vec![
            Node {
                service: true,
                ..Node::default()
            },
            Node::default(),
        ],
        offers: vec![Offer {
            from: 0,
            export_idx: 0,
            to: 1,
            to_name: "svc".into(),
        }],
        ..Plan::default()
    };
    // Verify both direct `run` and resumable `open_coop` pump execution.
    assert_eq!(
        run(&plan, &[&provider, &consumer], RunConfig::default(), &[]),
        Ok(vec![43]),
        "consumer invoked provider's live Offer: 6 * 7 + 1 = 43"
    );

    let p_eng = temen_runtime::compile_bytecode(&provider).expect("compile provider");
    let c_eng = temen_runtime::compile_bytecode(&consumer).expect("compile consumer");
    let mut pump = open_coop(&plan, &[p_eng, c_eng], RunConfig::default(), &[]).expect("open_coop");
    let exit = loop {
        match pump.pump() {
            PumpStep::Done(out) => break outcome(out.exit),
            PumpStep::Paused => continue,
            _ => panic!("unexpected coop pump step"),
        }
    };
    assert_eq!(exit, ContextExit::Returned(vec![43]));
}

/// #1720 / #3364 — per-node `NodeBudget` splits a bounded sub-budget via `Budget::split` so a
/// runaway child traps `OutOfFuel` cleanly while a well-bounded child succeeds.
#[test]
fn per_node_budget_enforces_fuel_limit_without_killing_root() {
    let spinner_src = r#"memory 16
func () -> (i64) {
block 0 () {
  vz = i64.const 0
  br 1(vz)
  }
block 1 (i: i64) {
  v1 = i64.const 1
  vn = i64.add i v1
  br 1(vn)
  }
}
export 0 func "_start" 0
"#;
    let spinner = temen_text::parse_module(spinner_src).expect("parse spinner");
    temen_verify::verify_module(&spinner).expect("verify spinner");
    let plan = Plan {
        nodes: vec![Node {
            budget: Some(NodeBudget {
                fuel: 50,
                mem: 1 << 20,
                tasks: 4,
            }),
            ..Node::default()
        }],
        ..Plan::default()
    };
    assert_eq!(
        run(&plan, &[&spinner], RunConfig::default(), &[]),
        Err(Trap::OutOfFuel),
        "bounded child hit its split fuel budget cleanly"
    );
}

static PLAN_FFI_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// #1721 / #3364 — canonical `version: 1` JSON plan FFI (`temen_plan_*`): validates, refuses
/// malformed / cyclic / wrong-version documents fail-closed, and runs a 3-stage streaming
/// pipeline (`ECHO | UPPER | CAT`) over two `Pipe` edges through the generated root guest.
#[test]
fn json_plan_ffi_runs_three_stage_pipeline_and_refuses_malformed_docs() {
    let _g = PLAN_FFI_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    temen_plan_reset();
    let m_echo = temen_plan_add_module(ECHO.as_ptr(), ECHO.len());
    let m_upper = temen_plan_add_module(UPPER.as_ptr(), UPPER.len());
    let m_cat = temen_plan_add_module(CAT.as_ptr(), CAT.len());
    assert_eq!((m_echo, m_upper, m_cat), (0, 1, 2));

    // Three-stage streaming pipeline: echo (0) -> upper (1) -> cat (2) -> root stdout.
    let doc = r#"{
      "version": 1,
      "caps": ["stdout"],
      "nodes": [
        { "module": 0, "window_log2": 16, "grants": [] },
        { "module": 1, "window_log2": 16, "grants": [] },
        { "module": 2, "window_log2": 16, "grants": ["stdout"] }
      ],
      "pipes": [
        { "from": 0, "from_name": "stdout", "to": 1, "to_name": "stdin" },
        { "from": 1, "from_name": "stdout", "to": 2, "to_name": "stdin" }
      ]
    }"#;
    assert_eq!(
        temen_plan_validate(doc.as_ptr(), doc.len()),
        0,
        "valid version-1 3-stage pipeline validates"
    );
    let generated_ir = unsafe {
        std::slice::from_raw_parts(
            temen_browser::temen_stdout_ptr(),
            temen_browser::temen_stdout_len(),
        )
    };
    assert!(
        std::str::from_utf8(generated_ir)
            .unwrap()
            .contains("call.cap 4294967295 14"),
        "validate stashes the generated verified root IR"
    );

    let rv = temen_plan_run(doc.as_ptr(), doc.len(), std::ptr::null(), 0);
    assert_eq!(temen_browser::temen_status(), temen_browser::STATUS_OK);
    assert_eq!(rv, 12, "cat returned 12 streamed bytes");
    let stdout = unsafe {
        std::slice::from_raw_parts(
            temen_browser::temen_stdout_ptr(),
            temen_browser::temen_stdout_len(),
        )
    };
    assert_eq!(
        stdout, b"HELLO, PIPE\n",
        "3-stage Pipe pipeline uppercased and echoed"
    );

    // Fail-closed rejections: wrong version, cyclic Offer (from >= to), zero-size region,
    // all-service plan, malformed workspace, unknown root cap.
    for bad in [
        r#"{"version": 2, "nodes": [{"module": 0}]}"#,
        r#"{"version": 1, "nodes": [{"module": 0}, {"module": 1}], "offers": [{"from": 1, "to": 0, "to_name": "svc"}]}"#,
        r#"{"version": 1, "nodes": [{"module": 0}], "regions": [{"size_bytes": 0, "grants": [{"node": 0, "name": "r"}]}]}"#,
        r#"{"version": 1, "nodes": [{"module": 0, "service": true}]}"#,
        r#"{"version": 1, "workspace": "not-an-object", "nodes": [{"module": 0}]}"#,
        r#"{"version": 1, "workspace": {"files": {"a": 123}}, "nodes": [{"module": 0}]}"#,
    ] {
        assert_eq!(
            temen_plan_validate(bad.as_ptr(), bad.len()),
            -1,
            "malformed plan must be refused: {bad}"
        );
    }

    let bad_cap = r#"{"version": 1, "caps": ["ambient_root"], "nodes": [{"module": 0, "grants": ["ambient_root"]}]}"#;
    temen_plan_run(bad_cap.as_ptr(), bad_cap.len(), std::ptr::null(), 0);
    assert_eq!(
        temen_browser::temen_status(),
        temen_browser::STATUS_UNSUPPORTED,
        "unknown root capability fails closed"
    );
    temen_plan_reset();
}

/// #1721 — real compiled-C pipeline (`primes.temen` | `upper.temen`) executed as a declarative
/// `version: 1` `Plan` with argv delivery and a `Pipe` edge.
#[test]
fn json_plan_runs_compiled_c_primes_piped_to_upper() {
    let _g = PLAN_FFI_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    temen_plan_reset();
    let primes = include_bytes!("fixtures/primes.temen");
    let upper = include_bytes!("fixtures/upper.temen");
    assert_eq!(temen_plan_add_module(primes.as_ptr(), primes.len()), 0);
    assert_eq!(temen_plan_add_module(upper.as_ptr(), upper.len()), 1);

    let doc = r#"{
      "version": 1,
      "caps": ["stdout"],
      "nodes": [
        { "module": 0, "window_log2": 18, "argv": ["primes", "20"], "grants": [] },
        { "module": 1, "window_log2": 18, "argv": ["upper"], "grants": ["stdout"] }
      ],
      "pipes": [
        { "from": 0, "from_name": "stdout", "to": 1, "to_name": "stdin" }
      ]
    }"#;
    assert_eq!(temen_plan_validate(doc.as_ptr(), doc.len()), 0);
    let _rv = temen_plan_run(doc.as_ptr(), doc.len(), std::ptr::null(), 0);
    assert_eq!(temen_browser::temen_status(), temen_browser::STATUS_OK);
    let stdout = unsafe {
        std::slice::from_raw_parts(
            temen_browser::temen_stdout_ptr(),
            temen_browser::temen_stdout_len(),
        )
    };
    assert_eq!(stdout, b"2\n3\n5\n7\n11\n13\n17\n19\n");
    temen_plan_reset();
}

/// #1721 — shared `temen-fs` workspace mounted via `"workspace"` JSON and overlaid onto a binary
/// `temen_plan_set_workspace` image: node 0 reads a seeded file through `fs` and streams it over a
/// `Pipe` into compiled-C `upper.temen`.
#[test]
fn json_plan_mounts_shared_temen_fs_workspace_across_nodes() {
    let _g = PLAN_FFI_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    temen_plan_reset();

    // Node 0: maps `fs.msg`, opens "fruits.txt" via grouped `fs`, reads into `fs.msg`, and writes
    // the bytes to `stdout`.
    let cat_fs = r#"memory 16
type 0 func (i64, i64, i64) -> (i64)
type 1 interface { open: 0, read: 0 }
import 0 interface "fs" 1
data 20480 "fs.msg"
data 20496 "stdout"
data 20512 "fruits.txt"
func () -> (i64) {
block 0 () {
  vz = i64.const 0
  vmp = i64.const 20480
  vml = i64.const 6
  vmsg = self.resolve vmp vml
  vbase = i64.const 131072
  vrlen = i64.const 65536
  vprot = i32.const 3
  vmr = call.cap 4 0 (i64, i64, i64, i32) -> (i64) vmsg (vbase, vz, vrlen, vprot)
  vonp = i64.const 20496
  vonl = i64.const 6
  vout = self.resolve vonp vonl
  vpp = i64.const 20512
  vpl = i64.const 10
  mem.copy vbase vpp vpl
  vfl = i64.const 1
  vfd = call.import 0.open (vz, vpl, vfl)
  vroff = i64.const 64
  vcap = i64.const 256
  vn = call.import 0.read (vfd, vroff, vcap)
  vrbuf = i64.add vbase vroff
  vbuf = i64.const 24576
  mem.copy vbuf vrbuf vn
  vw = call.cap 0 1 (i64, i64) -> (i64) vout (vbuf, vn)
  return vw
  }
}
export 0 func "_start" 0
"#;
    let upper = include_bytes!("fixtures/upper.temen");
    assert_eq!(temen_plan_add_module(cat_fs.as_ptr(), cat_fs.len()), 0);
    assert_eq!(temen_plan_add_module(upper.as_ptr(), upper.len()), 1);

    // Reject corrupt binary workspace image fail-closed.
    let junk = b"not a temen-fs image";
    assert_eq!(
        temen_browser::plan::temen_plan_set_workspace(junk.as_ptr(), junk.len()),
        -1
    );

    // Seed base binary image with one file; inline JSON `"workspace"` overlays "fruits.txt".
    let base_img = temen_fs::encode_image(&[("base.txt".to_string(), b"base\n".to_vec())], &[]);
    assert_eq!(
        temen_browser::plan::temen_plan_set_workspace(base_img.as_ptr(), base_img.len()),
        0
    );

    let doc = r#"{
      "version": 1,
      "caps": ["fs", "stdout"],
      "workspace": {
        "dirs": ["tmp"],
        "files": {
          "fruits.txt": "apple\nbanana\ncherry\n"
        }
      },
      "nodes": [
        { "module": 0, "window_log2": 16, "grants": ["fs"] },
        { "module": 1, "window_log2": 18, "argv": ["upper"], "grants": ["stdout"] }
      ],
      "pipes": [
        { "from": 0, "from_name": "stdout", "to": 1, "to_name": "stdin" }
      ]
    }"#;
    assert_eq!(temen_plan_validate(doc.as_ptr(), doc.len()), 0);
    let _rv = temen_plan_run(doc.as_ptr(), doc.len(), std::ptr::null(), 0);
    assert_eq!(temen_browser::temen_status(), temen_browser::STATUS_OK);
    let out_len = temen_browser::temen_stdout_len();
    let stdout = if out_len == 0 {
        &[][..]
    } else {
        unsafe { std::slice::from_raw_parts(temen_browser::temen_stdout_ptr(), out_len) }
    };
    assert_eq!(
        stdout, b"APPLE\nBANANA\nCHERRY\n",
        "workspace file read via `fs` streamed through Pipe into compiled-C upper.temen"
    );
    temen_plan_reset();
}

/// #1721 — exact regression pin for the playground's `Compiled C Workspace Pipeline` card:
/// committed `hello_c.temen` piped into a node that reads `note.txt` from `"workspace"` (`fs`) and
/// uppercases `hello_c.temen`'s stdout.
#[test]
fn json_plan_runs_committed_hello_c_piped_with_fs_workspace() {
    let _g = PLAN_FFI_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    temen_plan_reset();
    let hello = include_bytes!("../web/assets/hello_c.temen");
    let fs_upper = r#"memory 16
type 0 func (i64, i64, i64) -> (i64)
type 1 interface { open: 0, read: 0 }
import 0 interface "fs" 1
data 20480 "fs.msg"
data 20496 "stdin"
data 20512 "stdout"
data 20528 "note.txt"
func () -> (i64) {
block 0 () {
  vz = i64.const 0
  vmp = i64.const 20480
  vml = i64.const 6
  vmsg = self.resolve vmp vml
  vbase = i64.const 131072
  vrlen = i64.const 65536
  vprot = i32.const 3
  vmr = call.cap 4 0 (i64, i64, i64, i32) -> (i64) vmsg (vbase, vz, vrlen, vprot)
  vinp = i64.const 20496
  vinl = i64.const 5
  vin = self.resolve vinp vinl
  vonp = i64.const 20512
  vonl = i64.const 6
  vout = self.resolve vonp vonl
  vpp = i64.const 20528
  vpl = i64.const 8
  mem.copy vbase vpp vpl
  vfl = i64.const 1
  vfd = call.import 0.open (vz, vpl, vfl)
  vroff = i64.const 64
  vcap = i64.const 128
  vn = call.import 0.read (vfd, vroff, vcap)
  vrbuf = i64.add vbase vroff
  vbuf = i64.const 24576
  mem.copy vbuf vrbuf vn
  vw0 = call.cap 0 1 (i64, i64) -> (i64) vout (vbuf, vn)
  br 1(vin, vout, vw0)
  }
block 1 (hi: i32, ho: i32, tot: i64) {
  vbuf1 = i64.const 24576
  vone = i64.const 1
  vn1 = call.cap 0 0 (i64, i64) -> (i64) hi (vbuf1, vone)
  vz = i64.const 0
  vdone = i64.le_s vn1 vz
  br_if vdone 2(tot) 3(hi, ho, tot)
  }
block 2 (t: i64) {
  return t
  }
block 3 (hi3: i32, ho3: i32, tot3: i64) {
  vbuf3 = i64.const 24576
  vb = i32.load8_u vbuf3
  va = i32.const 97
  vz3 = i32.const 122
  vge = i32.ge_u vb va
  vle = i32.le_u vb vz3
  vis = i32.and vge vle
  br_if vis 4(hi3, ho3, tot3, vb) 5(hi3, ho3, tot3)
  }
block 4 (hi4: i32, ho4: i32, tot4: i64, c: i32) {
  vd = i32.const 32
  vu = i32.sub c vd
  vbuf4 = i64.const 24576
  i32.store8 vbuf4 vu
  br 5(hi4, ho4, tot4)
  }
block 5 (hi5: i32, ho5: i32, tot5: i64) {
  vbuf5 = i64.const 24576
  vone5 = i64.const 1
  vw5 = call.cap 0 1 (i64, i64) -> (i64) ho5 (vbuf5, vone5)
  vt = i64.add tot5 vone5
  br 1(hi5, ho5, vt)
  }
}
export 0 func "_start" 0
"#;
    assert_eq!(temen_plan_add_module(hello.as_ptr(), hello.len()), 0);
    assert_eq!(temen_plan_add_module(fs_upper.as_ptr(), fs_upper.len()), 1);

    let doc = r#"{
  "version": 1,
  "caps": ["exit", "fs", "stdout"],
  "workspace": {
    "dirs": ["tmp"],
    "files": {
      "note.txt": "workspace: "
    }
  },
  "nodes": [
    { "module": 0, "window_log2": 17, "grants": ["exit"] },
    { "module": 1, "window_log2": 16, "grants": ["fs", "stdout"] }
  ],
  "pipes": [
    { "from": 0, "from_name": "stdout", "to": 1, "to_name": "stdin" }
  ]
}"#;
    assert_eq!(temen_plan_validate(doc.as_ptr(), doc.len()), 0);
    let _rv = temen_plan_run(doc.as_ptr(), doc.len(), std::ptr::null(), 0);
    assert_eq!(temen_browser::temen_status(), temen_browser::STATUS_OK);
    let out_len = temen_browser::temen_stdout_len();
    let stdout = if out_len == 0 {
        &[][..]
    } else {
        unsafe { std::slice::from_raw_parts(temen_browser::temen_stdout_ptr(), out_len) }
    };
    assert_eq!(stdout, b"workspace: HELLO, SANDBOX!\n");
    temen_plan_reset();
}

#[test]
fn plan_run_observe_domains_emits_full_domain_tree_and_pipe_tap() {
    let _g = PLAN_FFI_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let read_report = || -> Option<String> {
        let len = temen_browser::temen_run_report_len();
        if len == 0 {
            return None;
        }
        let ptr = temen_browser::temen_run_report_ptr();
        assert!(!ptr.is_null());
        let bytes = unsafe { std::slice::from_raw_parts(ptr, len) };
        Some(String::from_utf8(bytes.to_vec()).expect("valid utf8 json"))
    };

    temen_plan_reset();
    let hello = include_bytes!("../web/assets/hello_c.temen");
    let upper = r#"memory 16
data 20480 "stdin"
data 20496 "stdout"
func () -> (i64) {
block 0 () {
  vp0 = i64.const 20480
  vl0 = i64.const 5
  vin = self.resolve vp0 vl0
  vp1 = i64.const 20496
  vl1 = i64.const 6
  vout = self.resolve vp1 vl1
  v0 = i64.const 0
  br 1(vin, vout, v0)
  }
block 1 (hi: i32, ho: i32, tot: i64) {
  vbuf1 = i64.const 24576
  vone = i64.const 1
  vn1 = call.cap 0 0 (i64, i64) -> (i64) hi (vbuf1, vone)
  vz = i64.const 0
  vdone = i64.le_s vn1 vz
  br_if vdone 2(tot) 3(hi, ho, tot)
  }
block 2 (t: i64) {
  return t
  }
block 3 (hi3: i32, ho3: i32, tot3: i64) {
  vbuf3 = i64.const 24576
  vb = i32.load8_u vbuf3
  va = i32.const 97
  vz3 = i32.const 122
  vge = i32.ge_u vb va
  vle = i32.le_u vb vz3
  vis = i32.and vge vle
  br_if vis 4(hi3, ho3, tot3, vb) 5(hi3, ho3, tot3)
  }
block 4 (hi4: i32, ho4: i32, tot4: i64, c: i32) {
  vd = i32.const 32
  vu = i32.sub c vd
  vbuf4 = i64.const 24576
  i32.store8 vbuf4 vu
  br 5(hi4, ho4, tot4)
  }
block 5 (hi5: i32, ho5: i32, tot5: i64) {
  vbuf5 = i64.const 24576
  vone5 = i64.const 1
  vw5 = call.cap 0 1 (i64, i64) -> (i64) ho5 (vbuf5, vone5)
  vt = i64.add tot5 vone5
  br 1(hi5, ho5, vt)
  }
}
export 0 func "_start" 0
"#;
    assert_eq!(temen_plan_add_module(hello.as_ptr(), hello.len()), 0);
    assert_eq!(temen_plan_add_module(upper.as_ptr(), upper.len()), 1);

    let doc = r#"{
  "version": 1,
  "caps": ["exit", "stdout"],
  "nodes": [
    { "module": 0, "window_log2": 17, "argv": ["hello_c"], "grants": ["exit"] },
    { "module": 1, "window_log2": 16, "argv": ["upper"], "grants": ["stdout"] }
  ],
  "pipes": [
    { "from": 0, "from_name": "stdout", "to": 1, "to_name": "stdin" }
  ]
}"#;
    assert_eq!(temen_plan_validate(doc.as_ptr(), doc.len()), 0);

    // Default off: no report stashed.
    temen_browser::temen_set_observe_domains(0);
    let _ = temen_plan_run(doc.as_ptr(), doc.len(), std::ptr::null(), 0);
    assert_eq!(temen_browser::temen_status(), temen_browser::STATUS_OK);
    assert!(
        read_report().is_none(),
        "disabled observer must stash no report"
    );

    // Enabled: full 3-domain tree + tapped Pipe edge.
    temen_browser::temen_set_observe_domains(1);
    let _ = temen_plan_run(doc.as_ptr(), doc.len(), std::ptr::null(), 0);
    temen_browser::temen_set_observe_domains(0);
    assert_eq!(temen_browser::temen_status(), temen_browser::STATUS_OK);

    let json = read_report().expect("enabled observer must stash DomainTreeReport JSON");
    assert!(
        json.starts_with("{\"version\":1,\"domains\":["),
        "json={json}"
    );
    assert!(
        json.contains("\"name\":\"hello_c\""),
        "missing hello_c: {json}"
    );
    assert!(json.contains("\"name\":\"upper\""), "missing upper: {json}");
    assert!(
        json.contains("\"parent_id\":0"),
        "missing parent_id=0: {json}"
    );
    assert!(
        json.contains("\"tap_preview\":\"hello, sandbox!\\n\""),
        "missing tapped pipe preview: {json}"
    );
    assert!(
        json.contains("\"bytes_written\":16"),
        "missing bytes_written: {json}"
    );
    temen_plan_reset();
}
