//! A library (no `main`) that becomes a powerbox program only after translation — a separately
//! linked runtime given an entry by `synth_manifest_child_start` — keeps its globals clear of the
//! argument area, so a detached spawn's args payload never lands on them. Every translation lays
//! its globals out from `stack_page` (#1777); #1776 first made this an opt-in
//! `TranslateOptions::powerbox_layout`, and these were its tests. The translator cannot know a unit
//! will be wrapped, so the opt-in's off state was only ever the bug.

use temen_kernel::{ContextExit, Limits};
use temen_runtime::{compile_bytecode, run as runtime_run, GrantKind, InitialGrant, RunConfig};

/// The child: an initialized global array and an entry returning the payload's first word plus
/// `g[15]` (7 unless something overwrote it).
const CHILD: &str = r#"
@g = global [32 x i64] [i64 7, i64 7, i64 7, i64 7, i64 7, i64 7, i64 7, i64 7, i64 7, i64 7, i64 7, i64 7, i64 7, i64 7, i64 7, i64 7, i64 7, i64 7, i64 7, i64 7, i64 7, i64 7, i64 7, i64 7, i64 7, i64 7, i64 7, i64 7, i64 7, i64 7, i64 7, i64 7]

define i64 @entry() {
  %a = load volatile i64, ptr inttoptr (i64 16512 to ptr)
  %p = getelementptr [32 x i64], ptr @g, i64 0, i64 15
  %c = load volatile i64, ptr %p
  %r = add i64 %a, %c
  ret i64 %r
}
"#;

/// The parent: spawns the child detached with a 16-byte payload `{35, 0}` and joins it. The spawn
/// record (`temen_ir::SpawnRec`) is laid on its stack as eight words: the child's window and no
/// pager, the module and the budget, no grants, the payload, no region; every other word is 0, none.
fn parent(child_log2: u8) -> String {
    let window_no_pager = i64::from(child_log2) | (i64::from(u32::MAX) << 32);
    format!(
        r#"
declare i64 @__vm_instantiate_rec(i32, i64)
declare i64 @__vm_join(i32, i64, ptr)

define i64 @spawn(i32 %inst, i64 %budget, i64 %module) {{
  %buf = alloca [2 x i64]
  %rec = alloca [8 x i64]
  %st = alloca i64
  store i64 35, ptr %buf
  %hi = getelementptr i64, ptr %buf, i64 1
  store i64 0, ptr %hi
  %p = ptrtoint ptr %buf to i64
  store i64 {window_no_pager}, ptr %rec
  %m = and i64 %module, 4294967295
  %b = shl i64 %budget, 32
  %mb = or i64 %m, %b
  %w1 = getelementptr i64, ptr %rec, i64 1
  store i64 %mb, ptr %w1
  %w2 = getelementptr i64, ptr %rec, i64 2
  store i64 0, ptr %w2
  %w3 = getelementptr i64, ptr %rec, i64 3
  store i64 0, ptr %w3
  %w4 = getelementptr i64, ptr %rec, i64 4
  store i64 %p, ptr %w4
  %w5 = getelementptr i64, ptr %rec, i64 5
  store i64 16, ptr %w5
  %w6 = getelementptr i64, ptr %rec, i64 6
  store i64 4294967295, ptr %w6
  %w7 = getelementptr i64, ptr %rec, i64 7
  store i64 0, ptr %w7
  %ri = ptrtoint ptr %rec to i64
  %h = call i64 @__vm_instantiate_rec(i32 %inst, i64 %ri)
  %r = call i64 @__vm_join(i32 %inst, i64 %h, ptr %st)
  ret i64 %r
}}
"#
    )
}

fn child() -> temen_llvm::Translated {
    temen_llvm::translate_ll_str(CHILD).expect("translate the child")
}

fn g_addr(t: &temen_llvm::Translated) -> u64 {
    t.data_symbols
        .iter()
        .find(|d| d.name == "g")
        .expect("@g")
        .addr
}

/// Spawns `t` (as a synthesized child `_start`) from a translated parent on `temen-runtime`.
fn spawn(t: temen_llvm::Translated) -> i64 {
    let entry = t
        .exports
        .iter()
        .find(|(n, _)| n == "entry")
        .expect("entry")
        .1;
    let image = temen_ir::synth_manifest_child_start(t.module, entry, false).expect("synth");
    temen_verify::verify_module(&image).expect("verify the child");
    let log2 = image.memory.expect("a window").size_log2;
    let p = temen_llvm::translate_ll_str(&parent(log2)).expect("translate the parent");
    temen_verify::verify_module(&p.module).expect("verify the parent");
    let func = p
        .exports
        .iter()
        .find(|(n, _)| n == "spawn")
        .expect("spawn")
        .1;
    let sp = temen_ir::powerbox_entry_sp(&p.module);
    let child_eng = compile_bytecode(&image).expect("compile child");
    let parent_eng = compile_bytecode(&p.module).expect("compile parent");

    let mut cfg = RunConfig::default();
    cfg.limits.fuel = 10_000_000;
    cfg.initial_grants.push(InitialGrant {
        name: "instantiator".to_string(),
        kind: GrantKind::Instantiator,
    });
    cfg.initial_grants.push(InitialGrant {
        name: "child".to_string(),
        kind: GrantKind::Module(child_eng),
    });
    // The child's fuel is capped by the budget it is spawned with (#1944 slice 3).
    cfg.initial_grants.push(InitialGrant {
        name: "budget".to_string(),
        kind: GrantKind::BudgetLimits(Limits {
            fuel: 1_000_000,
            mem: u64::MAX,
            tasks: u64::MAX,
            lanes: u32::MAX,
        }),
    });
    let inst = temen_ir::handles::pack(0, 1);
    let module = temen_ir::handles::pack(1, 1);
    let budget = temen_ir::handles::pack(2, 1);
    let args = [sp as i64, inst as i64, budget as i64, module as i64];
    let out = runtime_run(parent_eng, func, &args, cfg);
    match out.exit {
        ContextExit::Returned(vals) => match vals.as_slice() {
            [v] => *v,
            other => panic!("unexpected result {other:?}"),
        },
        other => panic!("unexpected exit {other:?}"),
    }
}

#[test]
fn a_librarys_globals_sit_above_the_argument_area() {
    assert!(g_addr(&child()) >= temen_ir::module_args_end());
}

#[test]
fn a_detached_payload_leaves_the_globals_intact() {
    assert_eq!(spawn(child()), 35 + 7, "the payload must not land on @g");
}
