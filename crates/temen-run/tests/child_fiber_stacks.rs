//! #3020 — a §14 child that ends with fibers parked on an event gives their stacks back, as a run's
//! root does: its domain's fiber table ends with it. Alone in its binary: the count of live stacks
//! is the process's.

#[path = "../../temen-runtime/tests/support/rec.rs"]
mod rec;

use std::sync::Arc;
use temen_ir::{handles, SpawnRec};
use temen_kernel::Limits;
use temen_runtime::{
    compile_cranelift, exit_values, run, CodeCache, GrantKind, InitialGrant, RunConfig, RunMode,
};

/// `v0` Instantiator, `v1` the child's module, `v2` its Budget: spawn the child detached from the
/// record at 17408 and join it; answer its result.
fn parent() -> String {
    let child = SpawnRec {
        size_log2: 16,
        ..SpawnRec::default()
    };
    format!(
        r#"memory 17
func (i32, i32, i32) -> (i64) {{
block 0 (v0: i32, v1: i32, v2: i32) {{
  vmod = i64.const {module_at}
  i32.store vmod v1
  vbud = i64.const {budget_at}
  i32.store vbud v2
  vrec = i64.const 17408
  vc = call.cap 6 17 (i64) -> (i32) v0 (vrec)
  vj_st, vj = call.cap 6 1 (i32) -> (i64, i64) v0 (vc)
  return vj
  }}
}}
{rec}"#,
        module_at = 17408 + SpawnRec::MODULE_AT,
        budget_at = 17408 + SpawnRec::BUDGET_AT,
        rec = rec::segment(17408, &child),
    )
}

/// The child: make 8 fibers, resume each once: it waits on 16384, which nothing notifies, and parks.
/// Answer 8.
const CHILD: &str = r#"memory 16
func (i64) -> (i64) {
block 0 (v0: i64) {
  vn = i64.const 8
  vz = i64.const 0
  br 1(vn, vz)
}
block 1 (vn1: i64, vi1: i64) {
  vlt = i64.lt_u vi1 vn1
  br_if vlt 2(vn1, vi1) 3(vn1)
}
block 2 (vn2: i64, vi2: i64) {
  vf = ref.func 1
  vsp = i64.const 4096
  vh = cont.new vf vsp
  va = i64.const 0
  vs, vr = cont.resume vh va
  vone = i64.const 1
  vin = i64.add vi2 vone
  br 1(vn2, vin)
}
block 3 (vn3: i64) {
  return vn3
  }
}
func (i64, i64) -> (i64) {
block 0 (a: i64, b: i64) {
  vw = i64.const 16384
  vz = i32.const 0
  vinf = i64.const -1
  vs = i32.atomic.wait vw vz vinf
  vr = i64.const 0
  return vr
  }
}
"#;

fn module(text: &str) -> temen_ir::Module {
    let m = temen_text::parse_module(text).expect("parse");
    temen_verify::verify_module(&m).expect("verify");
    m
}

#[test]
fn a_child_gives_back_the_stacks_of_fibers_it_left_parked() {
    if !temen_fiber::supported() {
        return;
    }
    let Some(_) = temen_fiber::live_stacks() else {
        return; // the guard-paged backend counts nothing
    };
    let p = module(&parent());
    let child = module(CHILD);
    let p_eng = compile_cranelift(&p).expect("compile parent");
    let c_eng = compile_cranelift(&child).expect("compile child");
    let cache = Arc::new(CodeCache::new());
    let args = [
        handles::pack(0, 1) as i32 as i64,
        handles::pack(1, 1) as i32 as i64,
        handles::pack(2, 1) as i32 as i64,
    ];
    let run_once = || {
        let cfg = RunConfig {
            mode: RunMode::Parallel,
            code_cache: Some(Arc::clone(&cache)),
            initial_grants: vec![
                InitialGrant {
                    name: "instantiator".into(),
                    kind: GrantKind::Instantiator,
                },
                InitialGrant {
                    name: "child".into(),
                    kind: GrantKind::Module(c_eng.clone()),
                },
                InitialGrant {
                    name: "budget".into(),
                    kind: GrantKind::BudgetLimits(Limits {
                        mem: 8u64 << 20,
                        fuel: u64::MAX,
                        tasks: u64::MAX,
                        lanes: u32::MAX,
                    }),
                },
            ],
            ..RunConfig::default()
        };
        run(p_eng.clone(), 0, &args, cfg).exit
    };
    // The first run warms whatever the pool keeps; every later one must leave the count where the
    // first did.
    assert_eq!(exit_values(&run_once()), Some([8i64].as_slice()), "run 1");
    let after_one = temen_fiber::live_stacks();
    for r in 2..=5 {
        assert_eq!(exit_values(&run_once()), Some([8i64].as_slice()), "run {r}");
        assert_eq!(
            temen_fiber::live_stacks(),
            after_one,
            "run {r}'s child left its parked fibers' stacks live"
        );
    }
}
