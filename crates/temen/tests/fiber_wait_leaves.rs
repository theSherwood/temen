//! #3078 phase 2 slice 1 — engine-level rows for the ways a fiber's futex wait leaves the run's wait
//! index (`Waits`) that `fiber_wait_order.rs` and `fiber_wait_counts_out.rs` do not reach: its
//! domain's end. A wait that stayed filed past its fiber's registry would be found by the next rule
//! that walks the index (a notify, or the clock reaching its deadline).

#[path = "../../temen-runtime/tests/support/rec.rs"]
mod rec;

use temen_ir::{handles, Module, SpawnRec};
use temen_kernel::{ContextExit, Limits};
use temen_runtime::{
    compile_bytecode, compile_cranelift, run, GrantKind, InitialGrant, RunConfig, RunMode,
};
use temen_text::parse_module;

/// The root `(i32 inst, i32 child, i32 budget) -> i64` spawns a §14 child (func 1's image), never
/// joins it, then waits 100 ms on a word nothing notifies and returns 42. The child makes a fiber
/// (func 2) that parks on a 50 ms timed wait in the child's own window, and returns at once: its
/// domain ends with its fiber still waiting. Were that wait left in the index, its 50 ms deadline
/// would be the run's next one, reached before the root's.
const CHILD_ENDS_WITH_A_WAITING_FIBER: &str = r#"memory 17
func (i32, i32, i32) -> (i64) {
block 0 (v0: i32, vc: i32, vb: i32) {
  vrm = i64.const 17416
  i32.store vrm vc
  vrb = i64.const 17420
  i32.store vrb vb
  vrp = i64.const 17408
  vh = call.cap 6 17 (i64) -> (i32) v0 (vrp)
  va = i64.const 16384
  vz = i32.const 0
  vw = i64.const 100000000
  vr = i32.atomic.wait va vz vw
  v42 = i64.const 42
  return v42
  }
}
func (i64) -> (i64) {
block 0 (v0: i64) {
  vf = ref.func 2
  vz = i64.const 0
  vc = cont.new vf vz
  vs, vv = cont.resume vc vz
  return vz
  }
}
func (i64, i64) -> (i64) {
block 0 (vsp: i64, varg: i64) {
  va = i64.const 16384
  vz = i32.const 0
  vw = i64.const 50000000
  vr = i32.atomic.wait va vz vw
  vr64 = i64.extend_i32_s vr
  return vr64
  }
}
"#;

fn module() -> Module {
    let src = format!(
        "{CHILD_ENDS_WITH_A_WAITING_FIBER}{}",
        rec::segment(17408, &SpawnRec::default())
    );
    parse_module(&src).expect("parse")
}

fn run_mode(m: &Module, child: &Module, cranelift: bool, mode: RunMode) -> ContextExit {
    let (root_eng, child_eng) = if cranelift {
        (
            compile_cranelift(m).expect("compile root cranelift"),
            compile_cranelift(child).expect("compile child cranelift"),
        )
    } else {
        (
            compile_bytecode(m).expect("compile root bytecode"),
            compile_bytecode(child).expect("compile child bytecode"),
        )
    };
    let inst = handles::pack(0, 1) as i32 as i64;
    let child_h = handles::pack(1, 1) as i32 as i64;
    let budget = handles::pack(2, 1) as i32 as i64;
    let cfg = RunConfig {
        mode,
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
                    mem: 1 << 20,
                    ..Limits::default()
                }),
            },
        ],
        ..RunConfig::default()
    };
    run(root_eng, 0, &[inst, child_h, budget], cfg).exit
}

/// A child domain that ends with a fiber still in a timed wait takes the wait out of the index
/// with its registry: the run goes on to the root's own deadline and answers 42 on Cooperative
/// Bytecode, Parallel Bytecode, and Cranelift.
#[test]
fn a_domain_that_ends_with_a_waiting_fiber_takes_its_wait_out_of_the_index() {
    let m = module();
    temen_verify::verify_module(&m).expect("verify");
    let child = temen_ir::child_image_at(&m, 1).expect("child image");
    let want = ContextExit::Returned(vec![42]);
    assert_eq!(
        run_mode(&m, &child, false, RunMode::Cooperative),
        want,
        "bytecode cooperative"
    );
    assert_eq!(
        run_mode(&m, &child, false, RunMode::Parallel),
        want,
        "bytecode parallel"
    );
    if temen_jit::fiber_supported() {
        assert_eq!(
            run_mode(&m, &child, true, RunMode::Parallel),
            want,
            "cranelift"
        );
    }
}
