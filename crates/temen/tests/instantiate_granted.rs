//! PROCESS.md S2 — a parent re-grants one of its own coordinate-free capabilities
//! (`Stream`/`Exit`/`Clock`) into a §14 child's powerbox, so the child is **not born destitute** —
//! it can do I/O. This is the load-bearing "children can hold capabilities" primitive the process
//! substrate needs (a shell hands its child stdout/stderr/stdin).
//!
//! §3d: the spelling is the op-17 **record** with a one-entry named-grant list: the parent lays the
//! name + 16-byte grant record in its window, the child resolves the cap **by name**
//! (`self.resolve`) instead of receiving a third entry arg. A forged / non-copyable handle (an
//! index-carrying or window-coordinate cap) still fails the whole spawn closed (`CapFault`) at the
//! record's grant-list validation.

#[path = "../../temen-runtime/tests/support/rec.rs"]
mod rec;

use std::sync::Arc;

use temen_ir::{cap_id, handles, Module, SpawnRec};
use temen_kernel::{ContextExit, Limits, Trap};
use temen_runtime::{
    compile_bytecode, compile_cranelift, run, GrantKind, InitialGrant, RunConfig, RunMode,
    StdPowerbox, STD_HANDLE_STDOUT,
};
use temen_text::parse_module;
use temen_verify::verify_module;

/// func 0 (parent, `(Instantiator, grant_handle, Budget, Module)`): spawn the child (the `Module`,
/// func 1's child image, #2219) detached through the spawn record at 20544, paid from the `Budget` and
/// re-granting the parent's `grant_handle` under
/// the name `"g"` (name at 20480, grant record at 20488), then `join` and return the child's result.
///
/// func 1 (child, `(Instantiator, AddressSpace)`): write the three bytes `"hi\n"` into its own
/// window above its NULL guard, resolve `"g"` by name, `Stream.write` them through it, then return
/// `100 * g + 7` — so the join also carries the handle the child was given.
const SRC: &str = "memory 17\n\
func (i32, i32, i32, i32) -> (i64) {\n\
block 0 (vinst: i32, vstream: i32, vbud: i32, vmod: i32) {\n\
  vg = i32.const 103\n\
  vnp1 = i64.const 20480\n\
  i32.store8 vnp1 vg\n\
  vgr0 = i64.const 20488\n\
  vno = i32.const 20480\n\
  i32.store vgr0 vno\n\
  vgr1 = i64.const 20492\n\
  vnl1 = i32.const 1\n\
  i32.store vgr1 vnl1\n\
  vgr2 = i64.const 20496\n\
  i32.store vgr2 vstream\n\
  vgr3 = i64.const 20500\n\
  vz32 = i32.const 0\n\
  i32.store vgr3 vz32\n\
  rrm = i64.const 20552\n\
  i32.store rrm vmod\n\
  rrb = i64.const 20556\n\
  i32.store rrb vbud\n\
  rra0 = i64.const 20544\n\
  vch = call.cap 6 17 (i64) -> (i32) vinst (rra0)\n\
  vres_st, vres = call.cap 6 1 (i32) -> (i64, i64) vinst (vch)\n\
  return vres\n\
  }\n\
}\n\
func (i64, i64) -> (i64) {\n\
block 0 (vcinst: i64, vcas: i64) {\n\
  v0 = i64.const 16640\n\
  vhb = i32.const 104\n\
  i32.store8 v0 vhb\n\
  v1 = i64.const 16641\n\
  vib = i32.const 105\n\
  i32.store8 v1 vib\n\
  v2 = i64.const 16642\n\
  vnb = i32.const 10\n\
  i32.store8 v2 vnb\n\
  vg = i32.const 103\n\
  vnp = i64.const 16700\n\
  i32.store8 vnp vg\n\
  vnl = i64.const 1\n\
  vsh = self.resolve vnp vnl\n\
  vlen = i64.const 3\n\
  vw = call.cap 0 1 (i64, i64) -> (i64) vsh (v0, vlen)\n\
  vsh64 = i64.extend_i32_s vsh\n\
  vhun = i64.const 100\n\
  vhs = i64.mul vsh64 vhun\n\
  v7 = i64.const 7\n\
  vr = i64.add vhs v7\n\
  return vr\n\
  }\n\
}\n";

/// [`SRC`] with its spawn record.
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

fn run_on(stream_grant: bool, cranelift: bool, mode: RunMode) -> (ContextExit, Vec<u8>) {
    let m = module();
    let child = temen_ir::child_image_at(&m, 1).expect("child image");
    let (root_eng, child_eng) = if cranelift {
        (
            compile_cranelift(&m).expect("compile root cranelift"),
            compile_cranelift(&child).expect("compile child cranelift"),
        )
    } else {
        (
            compile_bytecode(&m).expect("compile root bytecode"),
            compile_bytecode(&child).expect("compile child bytecode"),
        )
    };
    let pb = StdPowerbox::new(Vec::new());
    let ih = handles::pack(0, 1) as i32 as i64;
    let sh = handles::pack(1, 1) as i32 as i64;
    let budget = handles::pack(2, 1) as i32 as i64;
    let child_h = handles::pack(3, 1) as i32 as i64;
    let grant = if stream_grant { sh } else { ih };
    let cfg = RunConfig {
        mode,
        caps: Arc::clone(&pb) as Arc<dyn temen_runtime::CapHandler>,
        initial_grants: vec![
            InitialGrant {
                name: "inst".into(),
                kind: GrantKind::Instantiator,
            },
            InitialGrant {
                name: "stdout".into(),
                kind: GrantKind::Host {
                    type_id: cap_id::STREAM,
                    inner_handle: STD_HANDLE_STDOUT,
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
    let exit = run(root_eng, 0, &[ih, grant, budget, child_h], cfg).exit;
    (exit, pb.stdout())
}

#[test]
fn granted_child_writes_stdout_on_both() {
    let (bc, bout) = run_on(true, false, RunMode::Cooperative);
    let (bp, bpout) = run_on(true, false, RunMode::Parallel);
    let joined = match &bc {
        ContextExit::Returned(v) if v.len() == 1 && v[0] % 100 == 7 => v[0],
        other => panic!("bytecode coop: child ran and joined, got {other:?}"),
    };
    assert_eq!(
        bout, b"hi\n",
        "bytecode coop: child output through re-granted stdout"
    );
    assert_eq!(bp, ContextExit::Returned(vec![joined]), "bytecode parallel");
    assert_eq!(bpout, bout, "bytecode parallel stdout");
    if temen_jit::fiber_supported() {
        let (jo, jout) = run_on(true, true, RunMode::Parallel);
        assert_eq!(
            jo,
            ContextExit::Returned(vec![joined]),
            "jit: granted child must join with {joined}, as bytecode, got {jo:?}"
        );
        assert_eq!(
            jout, bout,
            "jit: granted child's stdout must match bytecode"
        );
    }
}

#[test]
fn non_copyable_grant_capfaults_on_both() {
    // Granting the Instantiator handle (a window-coordinate cap) is refused by the spawn's grant-list
    // validation, so the spawn is a `CapFault` on both backends — never a silent success.
    let (bc, bout) = run_on(false, false, RunMode::Cooperative);
    assert_eq!(
        bc,
        ContextExit::Trapped(Trap::CapFault),
        "bytecode: non-copyable grant faults"
    );
    assert!(bout.is_empty(), "bytecode: nothing written");
    if temen_jit::fiber_supported() {
        let (jo, jout) = run_on(false, true, RunMode::Parallel);
        assert_eq!(
            jo,
            ContextExit::Trapped(Trap::CapFault),
            "jit: non-copyable grant must fault, got {jo:?}"
        );
        assert!(jout.is_empty(), "jit: nothing written");
    }
}
