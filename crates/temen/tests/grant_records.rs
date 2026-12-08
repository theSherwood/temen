//! The §14 by-name grant list is guest data: `grants_n` records of 16 bytes
//! `{name_off: u32, name_len: u32, handle: i32, flags: u32}` read out of the spawner's window.
//! Every engine enforces the same reader and `MAX_SPAWN_GRANTS` bound (#1736, #2349): a longer
//! list is `CapFault`, and within the bound a record outside the window is `MemoryFault`.

#[path = "../../temen-runtime/tests/support/rec.rs"]
mod rec;

use temen_ir::{handles, SpawnRec, DEFAULT_RESERVED_LOG2};
use temen_kernel::{ContextExit, Limits, Trap};
use temen_runtime::{
    compile_bytecode, compile_cranelift, run, GrantKind, InitialGrant, RunConfig, RunMode,
};
use temen_text::parse_module;
use temen_verify::verify_module;

/// Spawns [`CHILD`] detached over `grants_n` records at `grants_ptr`, through a spawn record at 17408
/// paid from the root's `Budget`. Records 0 and 1 at 16640 (clear of the guarded low pages) are
/// written to grant the stream under an empty name, so a list there is well formed.
fn guest(grants_ptr: i64, grants_n: i64) -> temen_ir::Module {
    let spawn = SpawnRec {
        grants_ptr: grants_ptr as u64,
        grants_n: grants_n as u64,
        ..SpawnRec::default()
    };
    let src = format!(
        r#"memory 19
func (i32, i32, i32, i32) -> (i64) {{
block 0 (vi: i32, vm: i32, vs: i32, vb: i32) {{
  h0 = i64.const 16648
  i32.store h0 vs
  h1 = i64.const 16664
  i32.store h1 vs
  am = i64.const 17416
  i32.store am vm
  ab = i64.const 17420
  i32.store ab vb
  rp = i64.const 17408
  ch = call.cap 6 17 (i64) -> (i32) vi (rp)
  r = i64.extend_i32_s ch
  return r
  }}
}}
{rec}"#,
        rec = rec::segment(17408, &spawn)
    );
    let m = parse_module(&src).expect("parse guest");
    verify_module(&m).expect("verify guest");
    m
}

/// The spawned program: a 128 KiB window, returns 42.
const CHILD: &str = r#"memory 17
func (i64) -> (i64) {
block 0 (v0: i64) {
  r = i64.const 42
  return r
  }
}
"#;

fn run_on(m: &temen_ir::Module, cranelift: bool, mode: RunMode) -> ContextExit {
    let child = parse_module(CHILD).expect("parse child");
    verify_module(&child).expect("verify child");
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
    let module = handles::pack(1, 1) as i32 as i64;
    let out = handles::pack(2, 1) as i32 as i64;
    let budget = handles::pack(3, 1) as i32 as i64;
    let cfg = RunConfig {
        mode,
        reserved_size_log2: Some(DEFAULT_RESERVED_LOG2),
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
                name: "stdout".into(),
                kind: GrantKind::PipeEnd {
                    pipe_group: 1,
                    is_write: true,
                    cap: 0,
                },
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
    run(root_eng, 0, &[inst, module, out, budget], cfg).exit
}

/// A count past the bound is refused before anything is read, wherever the list starts.
#[test]
fn a_huge_grant_count_is_refused_on_every_engine() {
    let m = guest(-16, 1 << 60);
    assert_eq!(
        run_on(&m, false, RunMode::Cooperative),
        ContextExit::Trapped(Trap::CapFault),
        "bytecode cooperative"
    );
    assert_eq!(
        run_on(&m, false, RunMode::Parallel),
        ContextExit::Trapped(Trap::CapFault),
        "bytecode parallel"
    );
    if temen_jit::fiber_supported() {
        assert_eq!(
            run_on(&m, true, RunMode::Parallel),
            ContextExit::Trapped(Trap::CapFault),
            "cranelift"
        );
    }
}

/// Within the bound, a list starting past any window fails at record 0: the read's `MemoryFault`.
#[test]
fn a_record_outside_the_window_is_a_memory_fault_on_every_engine() {
    let m = guest(-16, handles::SLOTS as i64);
    assert_eq!(
        run_on(&m, false, RunMode::Cooperative),
        ContextExit::Trapped(Trap::MemoryFault),
        "bytecode cooperative"
    );
    assert_eq!(
        run_on(&m, false, RunMode::Parallel),
        ContextExit::Trapped(Trap::MemoryFault),
        "bytecode parallel"
    );
    if temen_jit::fiber_supported() {
        assert_eq!(
            run_on(&m, true, RunMode::Parallel),
            ContextExit::Trapped(Trap::MemoryFault),
            "cranelift"
        );
    }
}

/// Control: two well-formed records inside the window grant the stream, and the child spawns: its
/// handle is the first its spawner's child table issues, slot 0's first (#2043).
#[test]
fn a_grant_list_inside_the_window_spawns() {
    let m = guest(16640, 2);
    let first = i64::from(handles::pack(0, 1));
    assert_eq!(
        run_on(&m, false, RunMode::Cooperative),
        ContextExit::Returned(vec![first]),
        "bytecode cooperative: the first child's handle"
    );
    assert_eq!(
        run_on(&m, false, RunMode::Parallel),
        ContextExit::Returned(vec![first]),
        "bytecode parallel"
    );
    if temen_jit::fiber_supported() {
        assert_eq!(
            run_on(&m, true, RunMode::Parallel),
            ContextExit::Returned(vec![first]),
            "cranelift"
        );
    }
}
