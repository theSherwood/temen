//! DESIGN.md §22: incremental unit compilation (`compile_kernel_unit`) and `KernelFnTable`
//! installation over a live `CompiledKernelModule` domain.

mod support {
    #[path = "kernel_unit.rs"]
    pub mod kernel_unit;
}

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use support::kernel_unit::KernelDomain;
use temen_interp::{run, Value};
use temen_ir::DEFAULT_RESERVED_LOG2;
use temen_jit::kernel_engine::{compile_kernel_unit, BoundMode};
use temen_jit::{JitOutcome, TrapKind};
use temen_text::parse_module;
use temen_verify::verify_module;

fn compile(src: &str) -> KernelDomain {
    let m = parse_module(src).expect("parse");
    verify_module(&m).expect("verify");
    KernelDomain::new(&m, DEFAULT_RESERVED_LOG2, 0)
}

fn interp(src: &str, args: &[Value]) -> Vec<i64> {
    let m = parse_module(src).expect("parse");
    verify_module(&m).expect("verify");
    let mut fuel = 1_000_000u64;
    run(&m, 0, args, &mut fuel)
        .expect("interp")
        .into_iter()
        .map(|v| match v {
            Value::I32(x) => x as i64,
            Value::I64(x) => x,
            other => panic!("scalar result expected, got {other:?}"),
        })
        .collect()
}

const ADD: &str =
    "func (i32, i32) -> (i32) {\nblock 0 (v0: i32, v1: i32) {\n  v2 = i32.add v0 v1\n  return v2\n  }\n}\n";

#[test]
fn compile_then_run_twice_matches_interp() {
    let dom = compile(ADD);
    for (a, b) in [(2, 40), (-7, 7)] {
        let out = dom.run_base(0, &[a as i64, b as i64]);
        let want = interp(ADD, &[Value::I32(a), Value::I32(b)]);
        assert!(
            matches!(out, JitOutcome::Returned(ref s) if s == &want),
            "{out:?} != {want:?}"
        );
    }
}

#[test]
fn run_rejects_short_args() {
    let dom = compile(ADD);
    assert!(matches!(
        dom.run_base(0, &[1]),
        JitOutcome::Trapped(TrapKind::IndirectCallType)
    ));
}

#[test]
fn define_extra_pure_function_matches_interp() {
    let mut dom = compile(ADD);
    let extra_src = "func (i32, i32) -> (i32) {\nblock 0 (v0: i32, v1: i32) {\n  v2 = i32.mul v0 v1\n  return v2\n  }\n}\n";
    let extra = parse_module(extra_src).expect("parse");
    verify_module(&extra).expect("verify");
    let unit = dom.compile_unit(&extra);
    let out = dom.run_in(&unit, 0, &[6, 7]);
    let want = interp(extra_src, &[Value::I32(6), Value::I32(7)]);
    assert!(matches!(out, JitOutcome::Returned(ref s) if s == &want));
}

#[test]
fn define_extra_unit_local_direct_calls() {
    let mut dom = compile(ADD);
    let extra_src = "func (i32) -> (i32) {\nblock 0 (v0: i32) {\n  v1 = call 1 (v0)\n  v2 = i32.add v1 v1\n  return v2\n  }\n}\nfunc (i32) -> (i32) {\nblock 0 (v0: i32) {\n  v1 = i32.const 10\n  v2 = i32.add v0 v1\n  return v2\n  }\n}\n";
    let extra = parse_module(extra_src).expect("parse");
    verify_module(&extra).expect("verify");
    let unit = dom.compile_unit(&extra);
    let out = dom.run_in(&unit, 0, &[5]);
    let want = interp(extra_src, &[Value::I32(5)]);
    assert!(matches!(out, JitOutcome::Returned(ref s) if s == &want));
}

#[test]
fn incremental_finalize_keeps_earlier_code_runnable() {
    let mut dom = compile(ADD);
    let unit1_src =
        "func (i32) -> (i32) {\nblock 0 (v0: i32) {\n  v1 = i32.const 1\n  v2 = i32.add v0 v1\n  return v2\n  }\n}\n";
    let unit2_src =
        "func (i32) -> (i32) {\nblock 0 (v0: i32) {\n  v1 = i32.const 2\n  v2 = i32.mul v0 v1\n  return v2\n  }\n}\n";
    let unit1 = parse_module(unit1_src).expect("parse");
    let unit2 = parse_module(unit2_src).expect("parse");
    verify_module(&unit1).expect("verify");
    verify_module(&unit2).expect("verify");

    let u1 = dom.compile_unit(&unit1);
    let u2 = dom.compile_unit(&unit2);

    assert!(matches!(dom.run_in(&u1, 0, &[41]), JitOutcome::Returned(ref s) if s == &[42]));
    assert!(matches!(dom.run_in(&u2, 0, &[21]), JitOutcome::Returned(ref s) if s == &[42]));
    assert!(matches!(dom.run_base(0, &[40, 2]), JitOutcome::Returned(ref s) if s == &[42]));
}

#[test]
fn define_extra_call_indirect_uses_parent_table_and_mask() {
    let mut dom = compile(ADD);
    let extra_src = concat!(
        "func (i32, i32) -> (i32) {\nblock 0 (v0: i32, v1: i32) {\n  v2 = i32.const 0\n  v3 = call.dyn (i32, i32) -> (i32) v2 (v0, v1)\n  return v3\n  }\n}\n",
        "func (i32, i32) -> (i32) {\nblock 0 (v0: i32, v1: i32) {\n  v2 = i32.const 3\n  v3 = call.dyn (i32, i32) -> (i32) v2 (v0, v1)\n  return v3\n  }\n}\n",
        "func () -> (i32) {\nblock 0 () {\n  v0 = i32.const 0\n  return v0\n  }\n}\n",
        "func () -> (i32) {\nblock 0 () {\n  v0 = i32.const 0\n  return v0\n  }\n}\n",
    );
    let extra = parse_module(extra_src).expect("parse");
    verify_module(&extra).expect("verify");
    let unit = dom.compile_unit(&extra);
    assert!(matches!(dom.run_in(&unit, 0, &[30, 12]), JitOutcome::Returned(ref s) if s == &[42]));
    assert!(matches!(dom.run_in(&unit, 1, &[40, 2]), JitOutcome::Returned(ref s) if s == &[42]));
}

#[test]
fn parent_call_indirect_cannot_reach_extra_code() {
    let parent_src = concat!(
        "func (i32, i32) -> (i32) {\nblock 0 (v0: i32, v1: i32) {\n  v2 = call.dyn (i32) -> (i32) v0 (v1)\n  return v2\n  }\n}\n",
        "func (i32) -> (i32) {\nblock 0 (v0: i32) {\n  v1 = i32.const 10\n  v2 = i32.add v0 v1\n  return v2\n  }\n}\n",
        "func (i32) -> (i32) {\nblock 0 (v0: i32) {\n  v1 = i32.const 2\n  v2 = i32.mul v0 v1\n  return v2\n  }\n}\n",
    );
    let mut dom = compile(parent_src);
    let sweep = |dom: &KernelDomain| -> Vec<JitOutcome> {
        (0..8).map(|idx| dom.run_base(0, &[idx, 100])).collect()
    };
    let before = sweep(&dom);
    assert!(matches!(before[1], JitOutcome::Returned(ref s) if s == &[110]));
    assert!(matches!(before[2], JitOutcome::Returned(ref s) if s == &[200]));
    assert!(matches!(
        before[3],
        JitOutcome::Trapped(TrapKind::IndirectCallType)
    ));

    let extra_src = "func (i32) -> (i32) {\nblock 0 (v0: i32) {\n  v1 = i32.const 1000\n  v2 = i32.add v0 v1\n  return v2\n  }\n}\n";
    let extra = parse_module(extra_src).expect("parse");
    verify_module(&extra).expect("verify");
    let unit = dom.compile_unit(&extra);
    assert!(matches!(dom.run_in(&unit, 0, &[100]), JitOutcome::Returned(ref s) if s == &[1100]));

    let after = sweep(&dom);
    assert_eq!(
        before, after,
        "extra code must be unreachable from the table"
    );
}

#[test]
fn define_extra_unknown_signature_traps_fail_closed() {
    let mut dom = compile(ADD);
    let extra_src = "func (i64) -> (i64) {\nblock 0 (v0: i64) {\n  v1 = i32.const 0\n  v2 = call.dyn (i64) -> (i64) v1 (v0)\n  return v2\n  }\n}\n";
    let extra = parse_module(extra_src).expect("parse");
    verify_module(&extra).expect("verify");
    let unit = dom.compile_unit(&extra);
    let out = dom.run_in(&unit, 0, &[7]);
    assert!(
        matches!(out, JitOutcome::Trapped(TrapKind::IndirectCallType)),
        "unknown signature must trap fail-closed, got {out:?}"
    );
}

const MEM_PARENT: &str = "memory 16\nfunc () -> (i32) {\nblock 0 () {\n  v0 = i64.const 16392\n  v1 = i32.load v0\n  return v1\n  }\n}\n";

#[test]
fn define_extra_masking_matches_interp_memory_effects() {
    let mut dom = compile(MEM_PARENT);
    let store_src = "memory 16\nfunc () -> (i32) {\nblock 0 () {\n  v0 = i64.const 16392\n  v1 = i32.const 171\n  i32.store8 v0 v1\n  v2 = i64.const 16392\n  v3 = i32.load8_u v2\n  return v3\n  }\n}\n";
    let extra = parse_module(store_src).expect("parse");
    verify_module(&extra).expect("verify");
    let mut fuel = 1_000_000u64;
    let want = run(&parse_module(store_src).expect("parse"), 0, &[], &mut fuel).expect("interp");
    assert_eq!(want, vec![Value::I32(171)]);

    let unit = dom.compile_unit(&extra);
    let out = dom.run_in(&unit, 0, &[]);
    assert!(
        matches!(out, JitOutcome::Returned(ref s) if s == &[171]),
        "{out:?}"
    );
    let final_mem = dom.snapshot_mem(1 << 16);
    assert_eq!(final_mem[16392], 0xab);
    assert!(final_mem[16384..16392].iter().all(|&b| b == 0));

    let fault_src = "memory 16\nfunc () -> (i32) {\nblock 0 () {\n  v0 = i64.const 1048584\n  v1 = i32.const 171\n  i32.store8 v0 v1\n  v2 = i32.const 0\n  return v2\n  }\n}\n";
    let extra = parse_module(fault_src).expect("parse");
    verify_module(&extra).expect("verify");
    let mut fuel = 1_000_000u64;
    assert_eq!(
        run(&parse_module(fault_src).expect("parse"), 0, &[], &mut fuel),
        Err(temen_interp::Trap::MemoryFault),
        "interp: a store past the backed extent must fault"
    );
    let unit = dom.compile_unit(&extra);
    let out = dom.run_in(&unit, 0, &[]);
    assert!(
        matches!(out, JitOutcome::Trapped(TrapKind::MemoryFault)),
        "jit: extra code past the backed extent must detect-and-kill, got {out:?}"
    );
}

#[test]
fn type_ids_are_structural_and_stable_across_units() {
    let mut dom = compile(ADD);
    let unit_a_src =
        "func (i64) -> (i64) {\nblock 0 (v0: i64) {\n  v1 = i64.const 1\n  v2 = i64.add v0 v1\n  return v2\n  }\n}\n";
    let unit_a = parse_module(unit_a_src).expect("parse");
    verify_module(&unit_a).expect("verify");
    let ua = dom.compile_unit(&unit_a);

    let unit_b_src = "func (i64) -> (i64) {\nblock 0 (v0: i64) {\n  v1 = i32.const 0\n  v2 = call.dyn (i64) -> (i64) v1 (v0)\n  return v2\n  }\n}\n";
    let unit_b = parse_module(unit_b_src).expect("parse");
    verify_module(&unit_b).expect("verify");
    let ub = dom.compile_unit(&unit_b);

    assert_eq!(
        ua.func_type_id(0),
        ub.func_type_id(0),
        "same signature -> same structural TypeId"
    );
    assert_ne!(
        ua.func_type_id(0),
        dom.base.func_type_id(0),
        "distinct signature -> distinct TypeId"
    );

    let out = dom.run_in(&ub, 0, &[7]);
    assert!(matches!(
        out,
        JitOutcome::Trapped(TrapKind::IndirectCallType)
    ));
}

#[test]
fn install_makes_unit_call_indirectable() {
    let parent_src = "func (i32, i32, i32) -> (i32) {\nblock 0 (v0: i32, v1: i32, v2: i32) {\n  v3 = call.dyn (i32, i32) -> (i32) v0 (v1, v2)\n  return v3\n  }\n}\n";
    let m = parse_module(parent_src).expect("parse");
    verify_module(&m).expect("verify");
    let mut dom = KernelDomain::new(&m, DEFAULT_RESERVED_LOG2, 4);

    let unit_src = "func (i32, i32) -> (i32) {\nblock 0 (v0: i32, v1: i32) {\n  v2 = i32.mul v0 v1\n  v3 = i32.const 100\n  v4 = i32.add v2 v3\n  return v4\n  }\n}\n";
    let unit = parse_module(unit_src).expect("parse");
    verify_module(&unit).expect("verify");
    let compiled = dom.compile_unit(&unit);
    let slot = dom.table.install(compiled, 0).expect("install");
    assert_eq!(
        slot, 1,
        "first padding slot is just past the parent's 1 function"
    );

    let out = dom.run_base(0, &[slot as i64, 6, 7]);
    assert!(
        matches!(out, JitOutcome::Returned(ref s) if s == &[142]),
        "{out:?}"
    );

    let out = dom.run_base(0, &[2, 6, 7]);
    assert!(matches!(
        out,
        JitOutcome::Trapped(TrapKind::IndirectCallType)
    ));
}

#[test]
fn install_full_table_returns_none() {
    let mut dom = compile(ADD);
    let unit = parse_module(ADD).expect("parse");
    let compiled = dom.compile_unit(&unit);
    assert!(
        dom.table.install(compiled, 0).is_none(),
        "no padding to install into"
    );
}

#[test]
fn concurrent_finalize_does_not_disturb_running_code() {
    let mut dom = compile(ADD);
    let leaf_src = "func () -> (i64) {\nblock 0 () {\n  v0 = i64.const 42\n  return v0\n  }\n}\n";
    let leaf = parse_module(leaf_src).expect("parse");
    verify_module(&leaf).expect("verify");
    let compiled_leaf = dom.compile_unit(&leaf);
    let mem = Arc::clone(&dom.mem);
    let table = Arc::clone(&dom.table);

    let stop = Arc::new(AtomicBool::new(false));
    let stop_w = Arc::clone(&stop);
    let worker = std::thread::spawn(move || {
        let poll = std::sync::atomic::AtomicU64::new(0);
        let mut fuel = temen_kernel::FuelCell::unlimited();
        let mut tls = 0i64;
        let bridge: Arc<dyn temen_jit::kernel_engine::KernelBridge> =
            Arc::new(support::kernel_unit::InertBridge);
        let mut calls = 0u64;
        while !stop_w.load(Ordering::Relaxed) {
            for _ in 0..1000 {
                let out = compiled_leaf.run_entry_with_table(
                    0,
                    &[],
                    &mem,
                    &poll,
                    &mut fuel,
                    &mut tls,
                    0,
                    Some(&table),
                    Arc::clone(&bridge),
                );
                assert_eq!(
                    out,
                    temen_jit::kernel_engine::KernelRunOutcome::Returned(vec![42]),
                    "running code corrupted by a concurrent compile"
                );
            }
            calls += 1000;
        }
        calls
    });

    for k in 0..200i64 {
        let src = format!(
            "func () -> (i64) {{\nblock 0 () {{\n  v0 = i64.const {k}\n  return v0\n  }}\n}}\n"
        );
        let m = parse_module(&src).expect("parse");
        verify_module(&m).expect("verify");
        let _u = compile_kernel_unit(&m, BoundMode::DynamicVmCtx, (k + 2) as u32, None)
            .expect("compile_kernel_unit under concurrent execution");
    }
    stop.store(true, Ordering::Relaxed);
    let calls = worker
        .join()
        .expect("worker thread panicked → finalize disturbed running code");
    assert!(
        calls > 0,
        "the worker must have executed during the finalizes"
    );
}
