//! **#2384 — `Budget.close`** (op 3): a domain gives a `Budget` handle up. The slot closes as a
//! `Stream`'s does, so the handle answers `-EBADF` from then on, and the node stays in the run's
//! budget tree, where charges name it by id: a child spawned from it is capped by it still.
//!
//! A parent that splits a node per child, to cap each child's fuel at its endowment (theSherwood/unir's
//! binding does), would otherwise keep a handle per child it has ever spawned and fill its table.
//!
//! Every case runs on `temen-runtime` (`Engine::Bytecode` Cooperative & Parallel, and
//! `Engine::Cranelift`).

use temen_ir::errno::EBADF;
use temen_ir::trap_code::OUT_OF_FUEL;
use temen_ir::{handles, Module, SpawnRec};
use temen_kernel::Limits;
use temen_runtime::{
    compile_bytecode, compile_cranelift, exit_values, run, GrantKind, InitialGrant, RunConfig,
    RunMode,
};

#[path = "../../temen-runtime/tests/support/rec.rs"]
mod rec;

/// Splits and closes past the table's 1,024 slots (#2365).
const SPLITS: u64 = 1100;

/// The fuel ceiling of the node the child is spawned from: far less than its loop burns.
const CHILD_FUEL: i64 = 10_000;

fn module(src: &str) -> Module {
    let m = temen_text::parse_module(src).expect("parse");
    temen_verify::verify_module(&m).expect("verify");
    m
}

/// A root that splits a node from its `Budget` and closes its handle [`SPLITS`] times, counting the
/// splits that fail; then splits a node with a fuel ceiling of [`CHILD_FUEL`], spawns func 1's child
/// image from it (the record at 17408), closes the node's handle, reads the closed handle, and joins
/// the child, which loops past that ceiling. It returns `failed * 10^9 + closes * 10^6 + (read +
/// 100) * 10^3 + status`, where `closes` sums what every close answered and `status` is how the join
/// answers the child's end (#2066).
fn src() -> String {
    format!(
        "memory 16
func (i32, i32, i32) -> (i64) {{
block 0 (vinst: i32, vbud: i32, vmod: i32) {{
  vma = i64.const {module_at}
  i32.store vma vmod
  vn = i64.const {SPLITS}
  vz = i64.const 0
  br 1(vn, vz, vz, vinst, vbud)
}}
block 1 (vleft: i64, vfailed: i64, vcloses: i64, vi: i32, vb: i32) {{
  vm1 = i64.const -1
  vnode = call.cap 14 0 (i64, i64, i64) -> (i64) vb (vm1, vm1, vm1)
  vzero = i64.const 0
  vneg = i64.lt_s vnode vzero
  vneg64 = i64.extend_i32_u vneg
  vfailed2 = i64.add vfailed vneg64
  vh = i32.wrap_i64 vnode
  vc = call.cap 14 3 () -> (i64) vh ()
  vcloses2 = i64.add vcloses vc
  vone = i64.const 1
  vleft2 = i64.sub vleft vone
  vmore = i64.ne vleft2 vzero
  br_if vmore 1(vleft2, vfailed2, vcloses2, vi, vb) 2(vfailed2, vcloses2, vi, vb)
}}
block 2 (vf: i64, vcs: i64, vi2: i32, vb2: i32) {{
  vfuel = i64.const {CHILD_FUEL}
  vu = i64.const -1
  vcn = call.cap 14 0 (i64, i64, i64) -> (i64) vb2 (vfuel, vu, vu)
  vch32 = i32.wrap_i64 vcn
  vba = i64.const {budget_at}
  i32.store vba vch32
  vrp = i64.const 17408
  vkid = call.cap 6 17 (i64) -> (i32) vi2 (vrp)
  vcl = call.cap 14 3 () -> (i64) vch32 ()
  vcs2 = i64.add vcs vcl
  vfield = i64.const 0
  vread = call.cap 14 1 (i64) -> (i64) vch32 (vfield)
  vwait, vjv = call.cap 6 1 (i32) -> (i64, i64) vi2 (vkid)
  vg = i64.const 1000000000
  vm = i64.const 1000000
  vk = i64.const 1000
  vhundred = i64.const 100
  va = i64.mul vf vg
  vb3 = i64.mul vcs2 vm
  vr2 = i64.add vread vhundred
  vc3 = i64.mul vr2 vk
  vs1 = i64.add va vb3
  vs2 = i64.add vs1 vc3
  vs3 = i64.add vs2 vwait
  return vs3
}}
}}
func (i64, i64) -> (i64) {{
block 0 (vinst: i64, vas: i64) {{
  vn = i32.const 100000000
  br 1(vn)
}}
block 1 (vi: i32) {{
  vone = i32.const 1
  vj = i32.sub vi vone
  br_if vj 1(vj) 2()
}}
block 2 () {{
  vseven = i64.const 7
  return vseven
}}
}}
{rec}",
        module_at = 17408 + SpawnRec::MODULE_AT,
        budget_at = 17408 + SpawnRec::BUDGET_AT,
        rec = rec::segment(17408, &SpawnRec::default()),
    )
}

/// **A closed `Budget` handle frees its slot, and its node still caps a child.** The root splits and
/// closes [`SPLITS`] nodes, more than its table holds, and every split succeeds and every close
/// answers 0. Then it spawns a child from a node with a small fuel ceiling and closes that node's
/// handle at once: a read through it answers `-EBADF`, and the child still runs out of the node's
/// fuel (its `join` answers `OUT_OF_FUEL`).
#[test]
fn a_closed_budget_frees_its_slot_and_its_node_still_caps_a_child() {
    let m = module(&src());
    let child = temen_ir::child_image_at(&m, 1).expect("child image");
    let want = (EBADF + 100) * 1000 + OUT_OF_FUEL;
    let unbounded = Limits {
        mem: u64::MAX,
        fuel: u64::MAX,
        tasks: u64::MAX,
        lanes: u32::MAX,
    };

    for (label, cranelift, mode) in [
        ("bytecode-coop", false, RunMode::Cooperative),
        ("bytecode-par", false, RunMode::Parallel),
        ("cranelift", true, RunMode::Parallel),
    ] {
        let m_clone = m.clone();
        let child_clone = child.clone();
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let (root_eng, child_eng) = if cranelift {
                (
                    compile_cranelift(&m_clone).expect("compile root"),
                    compile_cranelift(&child_clone).expect("compile child"),
                )
            } else {
                (
                    compile_bytecode(&m_clone).expect("compile root"),
                    compile_bytecode(&child_clone).expect("compile child"),
                )
            };
            let grants = vec![
                InitialGrant {
                    name: "instantiator".into(),
                    kind: GrantKind::Instantiator,
                },
                InitialGrant {
                    name: "budget".into(),
                    kind: GrantKind::BudgetLimits(unbounded),
                },
                InitialGrant {
                    name: "child".into(),
                    kind: GrantKind::Module(child_eng),
                },
            ];
            let args = [
                handles::pack(0, 1) as i32 as i64,
                handles::pack(1, 1) as i32 as i64,
                handles::pack(2, 1) as i32 as i64,
            ];
            let cfg = RunConfig {
                mode,
                initial_grants: grants,
                ..RunConfig::default()
            };
            let out = run(root_eng, 0, &args, cfg);
            let _ = tx.send(out.exit);
        });
        let exit = rx
            .recv_timeout(std::time::Duration::from_secs(60))
            .unwrap_or_else(|_| panic!("Budget.close on {label} hung"));
        assert_eq!(
            exit_values(&exit),
            Some([want].as_slice()),
            "Budget.close on {label}: {exit:?}"
        );
    }
}
