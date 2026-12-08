//! #1720 — **a run as data**: the plan → root-guest generator (`temen_browser::plan`, decision C of
//! #1717). A one-node plan is the nim phase driver byte for byte; a many-node plan spawns and joins
//! every node, each holding exactly the capabilities its grants name; a plan the root cannot honour is
//! refused by the generator. The guests are written inline, so nothing is staged.

use std::sync::{Arc, Mutex};
use temen_browser::plan::{run, Node, Pipe, Plan};
use temen_ir::Module;
use temen_kernel::{CapOutcome, ContextId, DomainId, GuestMem};
use temen_runtime::{
    CapHandler, GrantKind, InitialGrant, RunConfig, StdPowerbox, STD_HANDLE_STDOUT,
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
        window_log2: 16,
        argv: vec![],
        env: vec![],
        grants: grants.iter().map(|g| g.to_string()).collect(),
    };
    let plan = Plan {
        caps: vec!["tally".into()],
        nodes: vec![node(grants_a), node(grants_b)],
        pipes: vec![],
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
        window_log2: 16,
        argv: vec![],
        env: vec![],
        grants: grants.iter().map(|g| g.to_string()).collect(),
    };
    let plan = |caps: &[&str], nodes: Vec<Node>| Plan {
        caps: caps.iter().map(|c| c.to_string()).collect(),
        nodes,
        pipes: vec![],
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
        window_log2: 16,
        argv: vec![],
        env: vec![],
        grants: grants.iter().map(|g| g.to_string()).collect(),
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
        window_log2: 16,
        argv: vec![],
        env: vec![],
        grants: grants.iter().map(|g| g.to_string()).collect(),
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
    };
    let err = |p: Plan| p.root_src().unwrap_err();
    assert!(err(plan(vec![node(&[])], vec![pipe(0, 1)])).contains("node the plan does not have"));
    // A node granted the root's `stdout` and a pipe's write end under the same name.
    assert!(err(plan(vec![node(&["stdout"]), node(&[])], vec![pipe(0, 1)])).contains("twice"));
}
