//! #1469 — a §14 child that uses §12 fibers runs on the **Cranelift JIT**, with a fiber registry of
//! its own, as on the tree-walk oracle. A detached child (spawned from a record, op 17) runs as an
//! executor task, and each task carries its own fiber runtime: the child's `cont.*` handles number
//! from 0 and never reach the parent's fibers. The parent parks a fiber of its own across the spawn,
//! so a registry shared across domains shows up as a different result (the programs are
//! `temen`'s `bytecode_spawn_fibers.rs`, the bytecode engine's half of the same guarantee).
#![cfg(any(
    all(unix, target_arch = "x86_64"),
    all(unix, target_arch = "aarch64"),
    all(windows, target_arch = "x86_64")
))]

#[path = "../../temen-runtime/tests/support/rec.rs"]
mod rec;

use temen_ir::{Module, SpawnRec};
use temen_kernel::{ContextExit, Limits};
use temen_runtime::{
    compile_bytecode, compile_cranelift, run, GrantKind, InitialGrant, RunConfig, RunMode,
};

const PARENT_LOG2: u8 = 23;
const CHILD_LOG2: u8 = 16;

/// A generator fiber: resumed with `a`, suspends with `a + 1`; resumed with `b`, returns `b + 5`.
const FIBER: &str = "func (i64, i64) -> (i64) {
block 0 (vsp: i64, varg: i64) {
  v0 = i64.const 1
  v1 = i64.add varg v0
  v2 = suspend v1
  v3 = i64.const 5
  v4 = i64.add v2 v3
  return v4
  }
}
";

/// The child: its first fiber's handle × 100, plus that fiber's two results (2 + 8).
fn child_src() -> String {
    format!(
        "memory {CHILD_LOG2}
func (i64) -> (i64) {{
block 0 (vs: i64) {{
  v0 = ref.func 1
  v1 = i64.const 0
  h = cont.new v0 v1
  a = i64.const 1
  s1, r1 = cont.resume h a
  b = i64.const 3
  s2, r2 = cont.resume h b
  c = i64.const 100
  hh = i64.mul h c
  t = i64.add r1 r2
  out = i64.add hh t
  return out
  }}
}}
{FIBER}"
    )
}

/// The parent (args `(instantiator, child module, budget)`): parks a fiber at its suspend, spawns the
/// child from the record at 17408 and joins it, resumes the fiber to its return. Result: child
/// status × 1000 + 11 + 25.
fn parent_src() -> String {
    let child = SpawnRec {
        size_log2: CHILD_LOG2.into(),
        ..SpawnRec::default()
    };
    format!(
        "memory {PARENT_LOG2}
func (i32, i32, i32) -> (i64) {{
block 0 (vinst: i32, vmod: i32, vbud: i32) {{
  f0 = ref.func 1
  z = i64.const 0
  pf = cont.new f0 z
  a = i64.const 10
  s1, r1 = cont.resume pf a
  vma = i64.const {module_at}
  i32.store vma vmod
  vba = i64.const {budget_at}
  i32.store vba vbud
  vrp = i64.const 17408
  ch = call.cap 6 17 (i64) -> (i32) vinst (vrp)
  vr_st, vr = call.cap 6 1 (i32) -> (i64, i64) vinst (ch)
  b = i64.const 20
  s2, r2 = cont.resume pf b
  k = i64.const 1000
  x = i64.mul vr k
  y = i64.add r1 r2
  out = i64.add x y
  return out
  }}
}}
{FIBER}{rec}",
        module_at = 17408 + SpawnRec::MODULE_AT,
        budget_at = 17408 + SpawnRec::BUDGET_AT,
        rec = rec::segment(17408, &child),
    )
}

fn parse(src: &str) -> Module {
    let m = temen_text::parse_module(src).expect("parse");
    temen_verify::verify_module(&m).expect("verify");
    m
}

fn run_engine(parent: &Module, child: &Module, jit: bool) -> Result<i64, String> {
    let (eng, child_eng) = if jit {
        (
            compile_cranelift(parent).expect("compile jit"),
            compile_cranelift(child).expect("compile child jit"),
        )
    } else {
        (
            compile_bytecode(parent).expect("compile bytecode"),
            compile_bytecode(child).expect("compile child bytecode"),
        )
    };
    let cfg = RunConfig {
        mode: RunMode::Parallel,
        initial_grants: vec![
            InitialGrant {
                name: "inst".into(),
                kind: GrantKind::Instantiator,
            },
            InitialGrant {
                name: "child".into(),
                kind: GrantKind::Module(child_eng),
            },
            InitialGrant {
                name: "budget".into(),
                kind: GrantKind::BudgetLimits(Limits {
                    fuel: u64::MAX,
                    mem: u64::MAX,
                    tasks: u64::MAX,
                    lanes: u32::MAX,
                }),
            },
        ],
        ..RunConfig::default()
    };
    let h = |slot: u32| i64::from(temen_ir::handles::pack(slot, 1));
    let out = run(eng, 0, &[h(0), h(1), h(2)], cfg);
    match out.exit {
        ContextExit::Returned(v) => Ok(v[0]),
        ContextExit::Trapped(t) => Err(format!("{t:?}")),
        o => panic!("ended abnormally: {o:?}"),
    }
}

fn parity(parent: &str, child: &str) -> Result<i64, String> {
    let (p, c) = (parse(parent), parse(child));
    let want = run_engine(&p, &c, false);
    let before = temen_jit::module_compiles();
    assert_eq!(run_engine(&p, &c, true), want, "the JIT matches bytecode");
    assert!(
        temen_jit::module_compiles() >= before + 2,
        "the child was JIT-compiled"
    );
    want
}

#[test]
fn a_detached_child_has_its_own_fiber_registry_on_the_jit() {
    assert_eq!(
        parity(&parent_src(), &child_src()),
        Ok(10 * 1000 + 11 + 25),
        "the child's first fiber is its handle 0"
    );
}

/// A parent with no fibers of its own: spawns the child from the record at 17408, joins it, and
/// returns `status * 1000 + value` (#2066).
fn spawner_src() -> String {
    let child = SpawnRec {
        size_log2: CHILD_LOG2.into(),
        ..SpawnRec::default()
    };
    format!(
        "memory {PARENT_LOG2}
func (i32, i32, i32) -> (i64) {{
block 0 (vinst: i32, vmod: i32, vbud: i32) {{
  vma = i64.const {module_at}
  i32.store vma vmod
  vba = i64.const {budget_at}
  i32.store vba vbud
  vrp = i64.const 17408
  ch = call.cap 6 17 (i64) -> (i32) vinst (vrp)
  vr_st, vr = call.cap 6 1 (i32) -> (i64, i64) vinst (ch)
  vk = i64.const 1000
  vsk = i64.mul vr_st vk
  vt = i64.add vsk vr
  return vt
  }}
}}
{rec}",
        module_at = 17408 + SpawnRec::MODULE_AT,
        budget_at = 17408 + SpawnRec::BUDGET_AT,
        rec = rec::segment(17408, &child),
    )
}

/// A child root that `suspend`s is the root computation suspending: a `FiberFault`, never a yield to
/// the executor worker the task runs on.
#[test]
fn a_child_root_that_suspends_faults_as_on_the_oracle() {
    let child = format!(
        "memory {CHILD_LOG2}
func (i64) -> (i64) {{
block 0 (vs: i64) {{
  a = i64.const 7
  r = suspend a
  return r
  }}
}}"
    );
    assert_eq!(
        parity(&spawner_src(), &child),
        Ok(temen_ir::trap_code::FIBER_FAULT * 1000),
        "the suspend faults, and the parent's join answers it"
    );
}

/// The child's fiber waits on a window word with a 1 ms timeout. Its `cont.resume` reports
/// `FIBER_PARKED` (3) until the wait times out, so the root re-polls — or, with `block`, the root's
/// one `cont.resume.block` parks the whole task until the fiber finishes. Either way the fiber
/// returns the wait status (2 = timed out) + 7.
fn waiting_child(block: bool) -> String {
    let drive = if block {
        "s, r = cont.resume.block hh a
  br 2(r)"
    } else {
        "s, r = cont.resume hh a
  parked = i32.const 3
  again = i32.eq s parked
  br_if again 1(hh) 2(r)"
    };
    format!(
        "memory {CHILD_LOG2}
func (i64) -> (i64) {{
block 0 (vs: i64) {{
  f = ref.func 1
  z = i64.const 0
  h = cont.new f z
  br 1(h)
  }}
block 1 (hh: i64) {{
  a = i64.const 0
  {drive}
  }}
block 2 (res: i64) {{
  return res
  }}
}}
func (i64, i64) -> (i64) {{
block 0 (vsp: i64, varg: i64) {{
  addr = i64.const 32768
  exp = i32.const 0
  t = i64.const 1000000
  w = i32.atomic.wait addr exp t
  w64 = i64.extend_i32_u w
  seven = i64.const 7
  out = i64.add w64 seven
  return out
  }}
}}"
    )
}

#[test]
fn a_childs_fiber_parks_on_a_timed_wait() {
    for block in [false, true] {
        assert_eq!(
            parity(&spawner_src(), &waiting_child(block)),
            Ok(9),
            "block {block}"
        );
    }
}
