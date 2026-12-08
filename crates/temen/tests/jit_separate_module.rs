//! §14 **separate-module children on Bytecode and Cranelift JIT** — the "plugin-in-plugin" story
//! end to end. The host verifies a *different* module, grants an identical `Module` capability
//! (iface 8), and the parent guest spawns a child domain running that module through a spawn
//! record (op 17). Both engines must agree on the child's result (its data segments seeded into
//! its own window) and a forged module handle's `CapFault`.

#[path = "../../temen-runtime/tests/support/rec.rs"]
mod rec;

use temen_ir::{handles, SpawnRec};
use temen_kernel::{ContextExit, Limits, Trap};
use temen_runtime::{
    compile_bytecode, compile_cranelift, run, GrantKind, InitialGrant, RunConfig, RunMode,
};
use temen_text::parse_module;
use temen_verify::verify_module;

/// The child ("plugin") module [`both`] grants: a 64 KiB window, `data 16484 "VM"` (above the NULL
/// guard, #1206), and an entry that reads its data byte, stores a marker, and returns `byte + 1000`.
fn child_src() -> &'static str {
    "memory 16
data 16484 \"VM\"
func (i64) -> (i64) {
block 0 (v0: i64) {
  v1 = i64.const 16484
  v2 = i32.load8_u v1
  v3 = i64.const 16384
  v4 = i32.const 7
  i32.store8 v3 v4
  v5 = i64.extend_i32_u v2
  v6 = i64.const 1000
  v7 = i64.add v5 v6
  return v7
  }
}
"
}

fn both(parent_src: &str) -> (ContextExit, Vec<u8>, ContextExit, Vec<u8>) {
    both_with(parent_src, child_src())
}

fn both_with(parent_src: &str, child_src: &str) -> (ContextExit, Vec<u8>, ContextExit, Vec<u8>) {
    let parent = parse_module(parent_src).expect("parse parent");
    verify_module(&parent).expect("verify parent");
    let child = parse_module(child_src).expect("parse child");
    verify_module(&child).expect("verify child");
    const WIN: usize = 128 << 10;
    let mut init: Vec<u8> = (0..WIN)
        .map(|i| (i as u8).wrapping_mul(31) ^ 0xa5)
        .collect();
    for seg in &parent.data {
        let off = seg.offset as usize;
        init[off..off + seg.bytes.len()].copy_from_slice(&seg.bytes);
    }
    let ih = handles::pack(1, 1) as i32 as i64;
    let mh = handles::pack(2, 1) as i32 as i64;

    let make_cfg = |child_eng, mode: RunMode| RunConfig {
        mode,
        init_mem: Some(init.clone()),
        initial_grants: vec![
            InitialGrant {
                name: "budget".into(),
                kind: GrantKind::BudgetLimits(Limits {
                    mem: 1 << 20,
                    ..Limits::default()
                }),
            },
            InitialGrant {
                name: "inst".into(),
                kind: GrantKind::Instantiator,
            },
            InitialGrant {
                name: "child".into(),
                kind: GrantKind::Module(child_eng),
            },
        ],
        ..RunConfig::default()
    };

    let bc_out = run(
        compile_bytecode(&parent).expect("compile parent bytecode"),
        0,
        &[ih, mh],
        make_cfg(
            compile_bytecode(&child).expect("compile child bytecode"),
            RunMode::Cooperative,
        ),
    );
    let bc_mem = bc_out
        .memory
        .as_ref()
        .expect("bytecode memory")
        .read_vec(16384, (WIN - 16384) as u64)
        .expect("read bytecode window");
    let jit_out = run(
        compile_cranelift(&parent).expect("compile parent cranelift"),
        0,
        &[ih, mh],
        make_cfg(
            compile_cranelift(&child).expect("compile child cranelift"),
            RunMode::Parallel,
        ),
    );
    let jit_mem = jit_out
        .memory
        .as_ref()
        .expect("cranelift memory")
        .read_vec(16384, (WIN - 16384) as u64)
        .expect("read cranelift window");
    (bc_out.exit, bc_mem, jit_out.exit, jit_mem)
}

/// #1720 — a module nests **as built**: a powerbox `_start` (no params — how every program is built
/// to start) is a module child on the JIT exactly as on Bytecode. An `i32` status joins
/// sign-extended, and an empty result joins as `0`.
#[test]
fn jit_powerbox_entry_child_matches_interp() {
    if !temen_jit::fiber_supported() {
        return;
    }
    let parent = format!(
        "memory 17
data 16640 \"budget\"
func (i32, i32) -> (i64) {{
block 0 (v0: i32, v1: i32) {{
  rma = i64.const 17416
  i32.store rma v1
  vnp = i64.const 16640
  vnl = i64.const 6
  vb = self.resolve vnp vnl
  rba = i64.const 17420
  i32.store rba vb
  rp = i64.const 17408
  v6 = call.cap 6 17 (i64) -> (i32) v0 (rp)
  v7_st, v7 = call.cap 6 1 (i32) -> (i64, i64) v0 (v6)
  return v7
  }}
}}
{}",
        rec::segment(17408, &SpawnRec::default())
    );
    let status = "memory 16
export 0 func \"_start\" 0
func () -> (i32) {
block 0 () {
  v0 = i32.const -7
  return v0
  }
}
";
    let nothing = "memory 16
export 0 func \"_start\" 0
func () -> () {
block 0 () {
  return
  }
}
";
    for (child, want) in [(status, -7i64), (nothing, 0)] {
        let (bc, bmem, jo, jmem) = both_with(&parent, child);
        assert_eq!(
            bc,
            ContextExit::Returned(vec![want]),
            "bytecode, child:\n{child}"
        );
        assert_eq!(
            jo,
            ContextExit::Returned(vec![want]),
            "jit: {jo:?}, child:\n{child}"
        );
        assert_eq!(
            bmem, jmem,
            "bytecode/JIT parent windows diverge, child:\n{child}"
        );
    }
}

/// Validation parity: a forged module handle — the parent's `Instantiator` named as the record's
/// module — is a `CapFault` on both backends.
#[test]
fn a_forged_module_handle_faults_on_both_backends() {
    if !temen_jit::fiber_supported() {
        return;
    }
    let parent = format!(
        "memory 17
data 16640 \"budget\"
func (i32, i32) -> (i64) {{
block 0 (v0: i32, v1: i32) {{
  rma = i64.const 17416
  i32.store rma v0
  vnp = i64.const 16640
  vnl = i64.const 6
  vb = self.resolve vnp vnl
  rba = i64.const 17420
  i32.store rba vb
  rp = i64.const 17408
  v6 = call.cap 6 17 (i64) -> (i32) v0 (rp)
  v7 = i64.extend_i32_s v6
  return v7
  }}
}}
{}",
        rec::segment(17408, &SpawnRec::default())
    );
    let (bc, _bmem, jo, _jmem) = both(&parent);
    assert_eq!(
        bc,
        ContextExit::Trapped(Trap::CapFault),
        "bytecode: a forged module handle"
    );
    assert_eq!(jo, ContextExit::Trapped(Trap::CapFault), "jit");
}
