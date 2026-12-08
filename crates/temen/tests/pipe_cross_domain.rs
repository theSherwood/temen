//! PROCESS.md §4 / S4 — a **cross-domain pipe**: a parent holds a pipe pair, keeps the read
//! end, and re-grants the **write end** into a §14 child via the spawn record's named-grant list — the
//! child resolves it as `"g"`. The child writes bytes to its granted end; after `join` the parent reads
//! them from its read end. The FIFO is `Arc`-shared, so the two domains see the same queue — the
//! substrate half of `cmd1 | cmd2`.

#[path = "../../temen-runtime/tests/support/rec.rs"]
mod rec;

use temen_ir::{handles, Module, SpawnRec};
use temen_kernel::{ContextExit, Limits};
use temen_runtime::{
    compile_bytecode, compile_cranelift, run, GrantKind, InitialGrant, RunConfig, RunMode,
};
use temen_text::parse_module;
use temen_verify::verify_module;

/// func 0 (parent, `(Instantiator, read_end, write_end, Budget, Module)`): spawn the child (the
/// `Module`, func 1's child image, #2219) detached through the spawn record at 20544, paid from the
/// `Budget` and re-granting the **write end** as `"g"`;
/// `join`; then read 2 bytes from the **read end** into window offset 16400 and encode
/// `read_count * 65536 + byte0 * 256 + byte1`. The child writes `"hi"` (`'h'=104`, `'i'=105`), so the
/// parent reads count `2` and those bytes → `2*65536 + 104*256 + 105` = `157801` — proving the bytes
/// crossed the domain boundary through the shared FIFO.
///
/// func 1 (child, `(Instantiator, AddressSpace)`): write `"hi"` into its own window above its NULL
/// guard, resolve the granted write end as `"g"`, `Stream.write` the two bytes through it, then
/// return 7.
const SRC: &str = "memory 17
func (i32, i32, i32, i32, i32) -> (i64) {
block 0 (vinst: i32, vread: i32, vwrite: i32, vbud: i32, vmod: i32) {
  vg = i32.const 103
  vnp1 = i64.const 20480
  i32.store8 vnp1 vg
  vgr0 = i64.const 20488
  vno = i32.const 20480
  i32.store vgr0 vno
  vgr1 = i64.const 20492
  vnl1 = i32.const 1
  i32.store vgr1 vnl1
  vgr2 = i64.const 20496
  i32.store vgr2 vwrite
  rrm = i64.const 20552
  i32.store rrm vmod
  rrb = i64.const 20556
  i32.store rrb vbud
  rra0 = i64.const 20544
  vch = call.cap 6 17 (i64) -> (i32) vinst (rra0)
  vcr_st, vcr = call.cap 6 1 (i32) -> (i64, i64) vinst (vch)
  a16 = i64.const 16400
  vlen = i64.const 2
  vrd = call.cap 0 0 (i64, i64) -> (i64) vread (a16, vlen)
  vb0 = i32.load8_u a16
  a17 = i64.const 16401
  vb1 = i32.load8_u a17
  k256 = i32.const 256
  k65536 = i32.const 65536
  vrdi = i32.wrap_i64 vrd
  t0 = i32.mul vrdi k65536
  t1 = i32.mul vb0 k256
  t2 = i32.add t0 t1
  t3 = i32.add t2 vb1
  vresult = i64.extend_i32_u t3
  return vresult
  }
}
func (i64, i64) -> (i64) {
block 0 (vci: i64, vca: i64) {
  a0 = i64.const 16640
  ch = i32.const 104
  i32.store8 a0 ch
  a1 = i64.const 16641
  ci = i32.const 105
  i32.store8 a1 ci
  vg = i32.const 103
  vnp = i64.const 16700
  i32.store8 vnp vg
  vnl = i64.const 1
  vwh = self.resolve vnp vnl
  vlen = i64.const 2
  vw = call.cap 0 1 (i64, i64) -> (i64) vwh (a0, vlen)
  v7 = i64.const 7
  return v7
  }
}
";

fn module() -> Module {
    let spawn = SpawnRec {
        grants_ptr: 20488,
        grants_n: 1,
        ..SpawnRec::default()
    };
    let m = parse_module(&format!("{SRC}{}", rec::segment(20544, &spawn))).expect("parse");
    verify_module(&m).expect("verify");
    m
}

fn run_on(m: &Module, cranelift: bool, mode: RunMode) -> ContextExit {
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
    let ih = handles::pack(0, 1) as i32 as i64;
    let w = handles::pack(1, 1) as i32 as i64;
    let r = handles::pack(2, 1) as i32 as i64;
    let budget = handles::pack(3, 1) as i32 as i64;
    let child_h = handles::pack(4, 1) as i32 as i64;
    let cfg = RunConfig {
        mode,
        initial_grants: vec![
            InitialGrant {
                name: "inst".into(),
                kind: GrantKind::Instantiator,
            },
            InitialGrant {
                name: "pipe_w".into(),
                kind: GrantKind::PipeEnd {
                    pipe_group: 1,
                    is_write: true,
                    cap: 0,
                },
            },
            InitialGrant {
                name: "pipe_r".into(),
                kind: GrantKind::PipeEnd {
                    pipe_group: 1,
                    is_write: false,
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
            InitialGrant {
                name: "child".into(),
                kind: GrantKind::Module(child_eng),
            },
        ],
        ..RunConfig::default()
    };
    run(root_eng, 0, &[ih, r, w, budget, child_h], cfg).exit
}

#[test]
fn child_writes_pipe_parent_reads_matches_interp() {
    let m = module();
    assert_eq!(
        run_on(&m, false, RunMode::Cooperative),
        ContextExit::Returned(vec![157_801]),
        "bytecode coop: parent read 'hi' the child wrote through the granted pipe end"
    );
    assert_eq!(
        run_on(&m, false, RunMode::Parallel),
        ContextExit::Returned(vec![157_801]),
        "bytecode parallel: cross-domain pipe"
    );
    if temen_jit::fiber_supported() {
        assert_eq!(
            run_on(&m, true, RunMode::Parallel),
            ContextExit::Returned(vec![157_801]),
            "jit: cross-domain pipe must match bytecode"
        );
    }
}
