//! #2112 — **a live fiber spends `Budget.mem`**, on every engine: Cooperative Bytecode, Parallel
//! Bytecode, and the Cranelift JIT.
//!
//! Each fiber `cont.new` makes is `FIBER_STACK` of its domain's `mem`, charged to the domain's node and
//! every ancestor, all or nothing: past a ceiling `cont.new` traps `FiberFault`. The charge goes back
//! when the fiber returns, and with the domain when it ends with the fiber unfinished.
//!
//! The root pays for a detached child from a budget that holds the child's window and some fibers.
//! The child reads the budget's `mem` room around its fibers: one it runs to its return, then one it
//! leaves unfinished. The parent reads the room again once the child has ended.

#[path = "../../temen-runtime/tests/support/rec.rs"]
mod rec;

use temen_ir::{handles, Module, SpawnRec, FIBER_STACK};
use temen_kernel::{ContextExit, Limits};
use temen_runtime::{
    compile_bytecode, compile_cranelift, run, GrantKind, InitialGrant, RunConfig, RunMode,
};

/// The child's window: the module's declared memory, which a self-spawned detached child takes.
const WINDOW: i64 = 1 << 16;

/// A root that pays for its child (func 1's child image, #2219) from its `Budget` and returns
/// `(status * 1000 + value) * 10_000_000 + room`: how the child ended, as its join answers it
/// (#2066) — its result, or its trap's wire code times 1000 — and the budget's `mem` room once it
/// has ended. The child returns a bit per expected room: 1 a new fiber spends `FIBER_STACK`, 2 its
/// return hands it back, 4 a second fiber spends it again.
fn src() -> String {
    format!(
        "memory 16
data 20000 \"budget\"
func (i32, i32, i32) -> (i64) {{
block 0 (vinst: i32, vbud: i32, vmod: i32) {{
  rm = i64.const 17416
  i32.store rm vmod
  rb = i64.const 17420
  i32.store rb vbud
  rp = i64.const 17408
  vch = call.cap 6 17 (i64) -> (i32) vinst (rp)
  vst, vval = call.cap 6 1 (i32) -> (i64, i64) vinst (vch)
  thousand = i64.const 1000
  vst1000 = i64.mul vst thousand
  vr = i64.add vst1000 vval
  one = i64.const 1
  vroom = call.cap 14 1 (i64) -> (i64) vbud (one)
  k = i64.const 10000000
  vhi = i64.mul vr k
  vsum = i64.add vhi vroom
  return vsum
  }}
}}
func (i64, i64) -> (i64) {{
block 0 (vinst: i64, vas: i64) {{
  l6 = i64.const 6
  np = i64.const 20000
  vb = self.resolve np l6
  one = i64.const 1
  r0 = call.cap 14 1 (i64) -> (i64) vb (one)
  vf = ref.func 2
  vz = i64.const 0
  k1 = cont.new vf vz
  r1 = call.cap 14 1 (i64) -> (i64) vb (one)
  vs, vv = cont.resume k1 vz
  r2 = call.cap 14 1 (i64) -> (i64) vb (one)
  k2 = cont.new vf vz
  r3 = call.cap 14 1 (i64) -> (i64) vb (one)
  fs = i64.const {FIBER_STACK}
  d1 = i64.sub r0 r1
  e1 = i64.eq d1 fs
  e2 = i64.eq r2 r0
  d3 = i64.sub r0 r3
  e3 = i64.eq d3 fs
  w1 = i64.extend_i32_u e1
  w2 = i64.extend_i32_u e2
  w3 = i64.extend_i32_u e3
  two = i64.const 2
  four = i64.const 4
  x2 = i64.mul w2 two
  x3 = i64.mul w3 four
  s12 = i64.add w1 x2
  s = i64.add s12 x3
  return s
  }}
}}
func (i64, i64) -> (i64) {{
block 0 (vsp: i64, varg: i64) {{
  return varg
  }}
}}
{rec}",
        rec = rec::segment(17408, &SpawnRec::default()),
    )
}

fn module() -> Module {
    let m: Module = temen_text::parse_module(&src()).expect("parse");
    temen_verify::verify_module(&m).expect("verify");
    m
}

fn run_on(m: &Module, fibers: i64, cranelift: bool, mode: RunMode) -> ContextExit {
    let child = temen_ir::child_image_at(m, 1).expect("child image");
    let (root_eng, child_eng) = if cranelift {
        (
            compile_cranelift(m).expect("compile root cranelift"),
            compile_cranelift(&child).expect("compile child cranelift"),
        )
    } else {
        (
            compile_bytecode(m).expect("compile root bytecode"),
            compile_bytecode(&child).expect("compile child bytecode"),
        )
    };
    let inst = handles::pack(0, 1) as i32 as i64;
    let bud = handles::pack(1, 1) as i32 as i64;
    let ch = handles::pack(2, 1) as i32 as i64;
    let cfg = RunConfig {
        mode,
        initial_grants: vec![
            InitialGrant {
                name: "inst".into(),
                kind: GrantKind::Instantiator,
            },
            InitialGrant {
                name: "budget".into(),
                kind: GrantKind::BudgetLimits(Limits {
                    mem: (WINDOW + fibers * FIBER_STACK as i64) as u64,
                    ..Limits::default()
                }),
            },
            InitialGrant {
                name: "child".into(),
                kind: GrantKind::Module(child_eng),
            },
        ],
        ..RunConfig::default()
    };
    run(root_eng, 0, &[inst, bud, ch], cfg).exit
}

/// Run `m` on Cooperative Bytecode, Parallel Bytecode, and Cranelift, and assert each returns `want`.
fn every_engine(what: &str, m: &Module, fibers: i64, want: i64) {
    let expected = ContextExit::Returned(vec![want]);
    assert_eq!(
        run_on(m, fibers, false, RunMode::Cooperative),
        expected,
        "{what}: bytecode cooperative"
    );
    assert_eq!(
        run_on(m, fibers, false, RunMode::Parallel),
        expected,
        "{what}: bytecode parallel"
    );
    if temen_jit::fiber_supported() {
        assert_eq!(
            run_on(m, fibers, true, RunMode::Parallel),
            expected,
            "{what}: Cranelift"
        );
    }
}

/// With room for two fibers, each the child makes spends `FIBER_STACK`, the one that returns hands it
/// back, and the one left unfinished hands it back as the child ends: the whole ceiling is room again.
#[test]
fn a_fiber_spends_its_domains_mem_until_it_returns_or_the_domain_ends_on_every_engine() {
    let m = module();
    let ceiling = WINDOW + 2 * FIBER_STACK as i64;
    every_engine("fibers", &m, 2, 7 * 10_000_000 + ceiling);
}

/// With no room past the child's window, its first `cont.new` traps `FiberFault`, which the parent's
/// `join` answers; the refusal charged nothing, and the window goes back as the child ends.
#[test]
fn a_fiber_past_the_ceiling_traps_and_charges_nothing_on_every_engine() {
    let m = module();
    let fiber_fault = temen_ir::trap_code::FIBER_FAULT;
    every_engine(
        "a fiber past the ceiling",
        &m,
        0,
        fiber_fault * 1000 * 10_000_000 + WINDOW,
    );
}
