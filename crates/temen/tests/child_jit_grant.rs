//! #1296 slice 1 — a §14 child holds a **`Jit` capability of its own**. A parent re-grants its `jit`
//! handle by name (op 11's grant list); the child gets a **fresh, empty unit table** — not an alias of
//! the parent's (units, installs and B2 dispatch slots are per-table artifacts) — with a compile quota
//! attenuated to at most the parent's remaining, and compiles + invokes a unit over its own window.
//! The memory-match precondition resolves against the child's *own* module at compile time (here the
//! same module as the parent, `memory 17`). Both interpreter engines must agree.
//!
//! Also pinned: the quota attenuates (a parent with one unit left hands the child one unit; the
//! child's second `compile` is `-ENOMEM`), and a child spawned **without** the grant has no `jit`
//! name to resolve (the resolve returns a negative errno, never a handle into the parent's table).
//!
//! #1296 slice 2 — the **native JIT** runs the same program (`run_jit`): a §14 child compiles to the
//! root's shape (`CompiledModule`), so its re-granted `Jit` table compiles units into the child's own
//! module and installs into the child's own dispatch table; the four outcomes must match the
//! interpreter's byte-for-byte.

#[path = "../../temen-runtime/tests/support/rec.rs"]
mod rec;

use temen_encode::encode_module;
use temen_interp::{Trap, Value};
use temen_ir::{handles, SpawnRec, DEFAULT_RESERVED_LOG2};
use temen_jit::{JitOutcome, TrapKind};
use temen_kernel::{ContextExit, Limits};
use temen_runtime::jit::JitGrantConfig;
use temen_runtime::{
    compile_bytecode, compile_cranelift, run as rt_run, GrantKind, InitialGrant, RunConfig, RunMode,
};
use temen_text::parse_module;
use temen_verify::verify_module;

/// Where the unit blob sits, a data segment above the NULL guard and the grant scratch: the child
/// runs the parent's child image, which keeps its data, so its own window holds the blob there too.
const BLOB_OFF: usize = 20480;

/// The unit the child compiles, declaring the module's memory (`memory 17`): `(a, b) -> a + b`, or for
/// the install probe a 0-arg `() -> 42` (an installed slot is `call.dyn`ed with no args).
fn blob(zero_arg: bool) -> Vec<u8> {
    let src = if zero_arg {
        "memory 17\nfunc () -> (i32) {\nblock 0 () {\n  v0 = i32.const 42\n  return v0\n  }\n}\n"
    } else {
        "memory 17\nfunc (i32, i32) -> (i32) {\nblock 0 (v0: i32, v1: i32) {\n  v2 = i32.add v0 v1\n  return v2\n  }\n}\n"
    };
    let m = parse_module(src).expect("parse blob");
    verify_module(&m).expect("verify blob");
    encode_module(&m)
}

/// func 0 (parent, `(Instantiator, Jit, Budget, Module)`): one grant record at 16384 naming the `Jit`
/// handle `"jit"` (the name a data segment at 16484 holds), spawn the child detached through a v1
/// record at 17536 (the `Module`, func 1's child image, #2219, paid from the `Budget`, grant list
/// `(16384, grants_n)`), join, return `status * 1000 + value` (#2066): its result, or its trap's wire
/// code times 1000.
/// func 1 (child, `(Instantiator)`): resolve `"jit"` by name (the same data in its own window),
/// compile the blob at `BLOB_OFF` `times` times (the last compile's code handle is what it invokes),
/// invoke `(3, 4)`, return the sum. `times == 2` is the quota probe: it returns the **second compile's**
/// result instead (`-ENOMEM` when the child's table has one unit). Modes 5/6: the child `install`s
/// its unit and returns the slot; in mode 5 the parent `call.dyn`s that slot (in its own table), in
/// mode 6 it returns the slot as is. Mode 7: the parent installs a unit of its own first; the child
/// installs one into its own table, at the same index, then uninstalls it; the parent returns
/// `its slot << 16` plus the child's uninstall result.
fn src(grants_n: u32, blob: &[u8], mode: u32) -> String {
    let blob_len = blob.len();
    let blob_data: String = blob.iter().map(|b| format!("\\x{b:02x}")).collect();
    let spawn = SpawnRec {
        grants_ptr: 16384,
        grants_n: u64::from(grants_n),
        ..SpawnRec::default()
    };
    let child_pre = format!(
        "  n0 = i64.const 16484\n  len3 = i64.const 3\n  hj = self.resolve n0 len3\n  vb = i64.const {}\n  vl = i64.const {}\n  vc = call.cap 9 0 (i64, i64) -> (i64) hj (vb, vl)\n",
        BLOB_OFF, blob_len
    );
    let child_tail = match mode {
        2 => "  vc2 = call.cap 9 0 (i64, i64) -> (i64) hj (vb, vl)\n  return vc2\n".to_string(),
        5 | 6 => "  vslot = call.cap 9 3 (i64) -> (i64) hj (vc)\n  return vslot\n".to_string(),
        7 => "  vslot = call.cap 9 3 (i64) -> (i64) hj (vc)\n  vu = call.cap 9 4 (i64) -> (i64) hj (vslot)\n  return vu\n".to_string(),
        _ => "  va = i32.const 3\n  vb4 = i32.const 4\n  vr = call.cap 9 1 (i64, i32, i32) -> (i32) hj (vc, va, vb4)\n  vr64 = i64.extend_i32_s vr\n  return vr64\n".to_string(),
    };
    // Mode 5: the parent `call.dyn`s the slot the child installed — in the PARENT's table, which the
    // child's install never touched, so it must trap (the child's units are its own).
    let parent_pre = if mode == 7 {
        format!(
            "  pb = i64.const {BLOB_OFF}\n  pl = i64.const {blob_len}\n  pc = call.cap 9 0 (i64, i64) -> (i64) vjit (pb, pl)\n  pslot = call.cap 9 3 (i64) -> (i64) vjit (pc)\n"
        )
    } else {
        String::new()
    };
    let parent_tail = match mode {
        5 => "  rs = i32.wrap_i64 r\n  rd = call.dyn () -> (i32) rs ()\n  rd64 = i64.extend_i32_s rd\n  return rd64\n",
        7 => "  k16 = i64.const 65536\n  ps = i64.mul pslot k16\n  out = i64.add ps r\n  return out\n",
        _ => "  k1000 = i64.const 1000\n  rs1000 = i64.mul r_st k1000\n  out = i64.add rs1000 r\n  return out\n",
    };
    format!(
        r#"memory 17
func (i32, i32, i32, i32) -> (i64) {{
block 0 (vinst: i32, vjit: i32, vbud: i32, vmod: i32) {{
{parent_pre}  a0 = i64.const 16384
  n100 = i32.const 16484
  i32.store a0 n100
  a4 = i64.const 16388
  n3 = i32.const 3
  i32.store a4 n3
  a8 = i64.const 16392
  i32.store a8 vjit
  a12 = i64.const 16396
  z0 = i32.const 0
  i32.store a12 z0
  qm = i64.const 17544
  i32.store qm vmod
  qb = i64.const 17548
  i32.store qb vbud
  q0a0 = i64.const 17536
  vch = call.cap 6 0 (i64) -> (i32) vinst (q0a0)
  r_st, r = call.cap 6 1 (i32) -> (i64, i64) vinst (vch)
{parent_tail}  }}
}}
func (i64) -> (i64) {{
block 0 (vci: i64) {{
{child_pre}{child_tail}  }}
}}
data 16484 "jit"
data {BLOB_OFF} "{blob_data}"
{rec}"#,
        rec = rec::segment(17536, &spawn),
    )
}

/// The `Jit` table reservation: 16 install slots for the install probes (modes 5–7).
fn table_log2(mode: u32) -> u8 {
    if mode >= 5 {
        4
    } else {
        0
    }
}

fn run_lane(
    m: &temen_ir::Module,
    mode: u32,
    units: u32,
    run_mode: RunMode,
    cranelift: bool,
) -> ContextExit {
    let child_mod = temen_ir::child_image_at(m, 1).expect("child image");
    let (eng, child_eng) = if cranelift {
        (
            compile_cranelift(m).expect("compile cranelift"),
            compile_cranelift(&child_mod).expect("compile child cranelift"),
        )
    } else {
        (
            compile_bytecode(m).expect("compile bytecode"),
            compile_bytecode(&child_mod).expect("compile child bytecode"),
        )
    };
    let mut jit_cfg = JitGrantConfig::new(table_log2(mode));
    jit_cfg.max_units = units;
    jit_cfg.max_blob_bytes = 1 << 20;
    let mut cfg = RunConfig {
        mode: run_mode,
        reserved_size_log2: Some(DEFAULT_RESERVED_LOG2),
        initial_grants: vec![
            InitialGrant {
                name: "inst".into(),
                kind: GrantKind::Instantiator,
            },
            InitialGrant {
                name: "jit".into(),
                kind: GrantKind::Jit(jit_cfg),
            },
            InitialGrant {
                name: "budget".into(),
                kind: GrantKind::BudgetLimits(Limits {
                    mem: 1 << 20,
                    fuel: u64::MAX,
                    tasks: u64::MAX,
                    lanes: u32::MAX,
                }),
            },
            InitialGrant {
                name: "child".into(),
                kind: GrantKind::Module(child_eng),
            },
        ],
        ..RunConfig::default()
    };
    cfg.limits.fuel = 5_000_000;
    let args = [
        i64::from(handles::pack(0, 1)),
        i64::from(handles::pack(1, 1)),
        i64::from(handles::pack(2, 1)),
        i64::from(handles::pack(3, 1)),
    ];
    rt_run(eng, 0, &args, cfg).exit
}

fn exit_to_val(exit: ContextExit) -> Result<Vec<Value>, Trap> {
    match exit {
        ContextExit::Returned(v) => Ok(v.into_iter().map(Value::I64).collect()),
        ContextExit::Exited(c) => Err(Trap::Exit(c)),
        ContextExit::Trapped(t) => Err(Trap::from_code(t.code()).unwrap_or(Trap::CapFault)),
    }
}

/// Run on Cooperative Bytecode and Parallel Bytecode with the same grant setup.
fn run_both(grants_n: u32, mode: u32, units: u32) -> [Result<Vec<Value>, Trap>; 2] {
    let b = blob(mode >= 5);
    let m = parse_module(&src(grants_n, &b, mode)).expect("parse");
    verify_module(&m).expect("verify");
    [
        exit_to_val(run_lane(&m, mode, units, RunMode::Cooperative, false)),
        exit_to_val(run_lane(&m, mode, units, RunMode::Parallel, false)),
    ]
}

/// The same program on the native Cranelift JIT via `temen-runtime`.
fn run_jit(grants_n: u32, mode: u32, units: u32) -> JitOutcome {
    let b = blob(mode >= 5);
    let m = parse_module(&src(grants_n, &b, mode)).expect("parse");
    verify_module(&m).expect("verify");
    match run_lane(&m, mode, units, RunMode::Parallel, true) {
        ContextExit::Returned(v) => JitOutcome::Returned(v),
        ContextExit::Exited(_) => JitOutcome::Trapped(TrapKind::Unreachable),
        ContextExit::Trapped(t) => JitOutcome::Trapped(
            TrapKind::from_code(t.code() as u32).unwrap_or(TrapKind::Unreachable),
        ),
    }
}

/// Interp `Ok([I64(x)])` ≡ JIT `Returned([x])`; any interp trap ≡ any JIT trap (the kind is not part
/// of the pinned contract here — the interp's `IndirectCallType` vs the JIT's `Trapped(..)`).
fn agrees(interp: &Result<Vec<Value>, Trap>, jit: &JitOutcome) -> bool {
    match (interp, jit) {
        (Ok(v), JitOutcome::Returned(r)) => {
            matches!((v.first(), r.first()), (Some(Value::I64(a)), Some(b)) if a == b)
        }
        (Err(_), JitOutcome::Trapped(_)) => true,
        _ => false,
    }
}

#[test]
fn a_child_compiles_and_invokes_a_unit_on_its_own_jit_table() {
    let [tw, bc] = run_both(1, 1, 4096);
    assert_eq!(
        tw,
        Ok(vec![Value::I64(7)]),
        "tree-walker: child invoked 3 + 4"
    );
    assert_eq!(bc, tw, "bytecode engine agrees");
    let jo = run_jit(1, 1, 4096);
    assert!(agrees(&tw, &jo), "native JIT agrees: {jo:?}");
}

#[test]
fn the_child_table_quota_is_at_most_the_parents_remaining() {
    // The parent has one unit left; the child inherits one, so its second compile is -ENOMEM.
    let [tw, bc] = run_both(1, 2, 1);
    assert_eq!(
        tw,
        Ok(vec![Value::I64(-12)]),
        "tree-walker: ENOMEM on the second compile"
    );
    assert_eq!(bc, tw, "bytecode engine agrees");
    let jo = run_jit(1, 2, 1);
    assert!(agrees(&tw, &jo), "native JIT agrees: {jo:?}");
}

#[test]
fn a_child_without_the_grant_cannot_reach_the_parents_table() {
    // No `jit` name resolves, so the child's compile goes through a negative handle and traps
    // `CapFault`, which its parent's join answers (#2066).
    let want = temen_ir::trap_code::CAP_FAULT * 1000;
    let [tw, bc] = run_both(0, 1, 4096);
    assert_eq!(tw, Ok(vec![Value::I64(want)]), "tree-walker");
    assert_eq!(bc, tw, "both engines refuse the same way");
    let jo = run_jit(0, 1, 4096);
    assert!(agrees(&tw, &jo), "native JIT agrees: {jo:?}");
}

#[test]
fn a_childs_install_is_invisible_to_the_parents_dispatch_table() {
    // The child installs its unit and reports the slot; the parent's `call.dyn` on that slot finds
    // nothing (its own table was never written) and traps — on both engines.
    let [tw, bc] = run_both(1, 5, 4096);
    assert!(
        tw.is_err(),
        "tree-walker: the parent's call.dyn must trap, got {tw:?}"
    );
    assert!(
        bc.is_err(),
        "bytecode: the parent's call.dyn must trap, got {bc:?}"
    );
    let jo = run_jit(1, 5, 4096);
    assert!(
        matches!(jo, JitOutcome::Trapped(_)),
        "native JIT: the parent's call.dyn must trap, got {jo:?}"
    );
}

#[test]
fn a_child_installs_into_its_own_reserved_table() {
    // The `Jit` grant carries the parent's table reservation (16 slots) into the child, so the
    // child's `install` lands in a padding slot of the CHILD's dispatch table: a non-negative slot
    // (never `-ENOSPC` from a natural, padding-free table), identical on every engine.
    let [tw, bc] = run_both(1, 6, 4096);
    assert!(
        matches!(tw.as_deref(), Ok([Value::I64(s)]) if *s >= 0),
        "tree-walker: the child's install must return a slot, got {tw:?}"
    );
    assert_eq!(bc, tw, "bytecode engine agrees on the slot");
    let jo = run_jit(1, 6, 4096);
    assert!(agrees(&tw, &jo), "native JIT agrees: {jo:?}");
}

#[test]
fn a_childs_uninstall_leaves_the_parents_slot_mirror_alone() {
    // Both tables fill slot 2 first (two natural functions); the child's uninstall clears its own.
    let [tw, bc] = run_both(1, 7, 4096);
    assert_eq!(
        tw,
        Ok(vec![Value::I64(2 << 16)]),
        "tree-walker: the parent installed at slot 2, the child's uninstall answered 0"
    );
    assert_eq!(bc, tw, "bytecode engine agrees");
    let jo = run_jit(1, 7, 4096);
    assert!(agrees(&tw, &jo), "native JIT agrees: {jo:?}");
}

/// #3158 — a whole-vCPU park made inside a `Jit.invoke`, on a pool task. The child [`joining_src`]
/// spawns a grandchild (function 4's image), then compiles a unit and invokes it. The unit
/// `call.dyn`s the child's function 2 (new→old), which makes a fiber over function 3 and resumes it,
/// and that fiber joins the grandchild. A join blocks the child's vCPU on every engine. The
/// grandchild waits with no deadline on a word nothing notifies. On the JIT a task cannot decide the
/// deadlock verdict: an OS vCPU's park decides it once the run is quiescent
/// (`ChildExec::wake_vcpus_if_quiescent`), and the run is not while the child runs to its join. So
/// the grandchild is live at the join, however slow the run, with no clock and no fuel in it. On
/// the oracle it reaches its verdict, which the oracle's answer does not read: the oracle's invoke
/// child refuses the join itself.
fn joining_src(blob: &[u8]) -> String {
    let blob_data: String = blob.iter().map(|b| format!("\\x{b:02x}")).collect();
    let spawn = SpawnRec {
        grants_ptr: 16384,
        grants_n: 2,
        ..SpawnRec::default()
    };
    let grand = SpawnRec::default();
    // One grant record: the name at `at`'s slot `name`, `len` bytes, and the handle `h`.
    let grant = |i: u32, name: u32, len: u32, h: &str| {
        let a = 16384 + 16 * i;
        format!("  g{i}a = i64.const {a}\n  g{i}n = i32.const {name}\n  i32.store g{i}a g{i}n\n  g{i}b = i64.const {}\n  g{i}l = i32.const {len}\n  i32.store g{i}b g{i}l\n  g{i}c = i64.const {}\n  i32.store g{i}c {h}\n  g{i}d = i64.const {}\n  g{i}z = i32.const 0\n  i32.store g{i}d g{i}z\n", a + 4, a + 8, a + 12)
    };
    format!(
        r#"memory 17
func (i32, i32, i32, i32, i32) -> (i64) {{
block 0 (vinst: i32, vjit: i32, vbud: i32, vmod: i32, vgmod: i32) {{
{g0}{g1}  qm = i64.const 17544
  i32.store qm vmod
  qb = i64.const 17548
  i32.store qb vbud
  q0a0 = i64.const 17536
  vch = call.cap 6 0 (i64) -> (i32) vinst (q0a0)
  r_st, r = call.cap 6 1 (i32) -> (i64, i64) vinst (vch)
  k1000 = i64.const 1000
  rs1000 = i64.mul r_st k1000
  out = i64.add rs1000 r
  return out
  }}
}}
func (i64) -> (i64) {{
block 0 (vci: i64) {{
  n0 = i64.const 16484
  len3 = i64.const 3
  hj = self.resolve n0 len3
  n1 = i64.const 16488
  hg = self.resolve n1 len3
  gm = i64.const 17672
  i32.store gm hg
  nb = i64.const 16496
  len6 = i64.const 6
  hb = self.resolve nb len6
  gb = i64.const 17676
  i32.store gb hb
  vinst = i32.wrap_i64 vci
  gr = i64.const 17664
  vg = call.cap 6 0 (i64) -> (i32) vinst (gr)
  vga = i64.const 70008
  i32.store vga vg
  vgi = i64.const 70012
  i32.store vgi vinst
  vb = i64.const {BLOB_OFF}
  vl = i64.const {len}
  vc = call.cap 9 0 (i64, i64) -> (i64) hj (vb, vl)
  vh = call.cap 9 1 (i64) -> (i64) hj (vc)
  v100 = i64.const 100
  vr = i64.add vh v100
  return vr
  }}
}}
func (i64, i64) -> (i64) {{
block 0 (vsp: i64, varg: i64) {{
  vf = i32.const 3
  vfsp = i64.const 32768
  vk = cont.new vf vfsp
  vz = i64.const 0
  vs, vv = cont.resume vk vz
  return vv
  }}
}}
func (i64, i64) -> (i64) {{
block 0 (vsp: i64, varg: i64) {{
  vga = i64.const 70008
  vg = i32.load vga
  vgi = i64.const 70012
  vinst = i32.load vgi
  vj_st, vj = call.cap 6 1 (i32) -> (i64, i64) vinst (vg)
  return vj
  }}
}}
func (i64) -> (i64) {{
block 0 (v0: i64) {{
  vp = i64.const 70000
  vw0 = i32.const 0
  vto = i64.const -1
  vw = i32.atomic.wait vp vw0 vto
  v7 = i64.const 7
  return v7
  }}
}}
data 16484 "jit"
data 16488 "gcm"
data 16496 "budget"
data {BLOB_OFF} "{blob_data}"
{rec}
{grec}"#,
        g0 = grant(0, 16484, 3, "vjit"),
        g1 = grant(1, 16488, 3, "vgmod"),
        len = blob.len(),
        rec = rec::segment(17536, &spawn),
        grec = rec::segment(17664, &grand),
    )
}

/// Decision 31 (#3155 / #3235) — the join of [`joining_src`]. With the legacy `strict_invoke_barrier`
/// retired, `Jit.invoke` runs directly in the caller's frames, so the child's `Instantiator.join`
/// inside `Jit.invoke` (and a fiber) enters the real join wait rather than trapping `CapFault` at
/// the door. Because root joins child, child joins grandchild, and grandchild waits forever on an
/// un-notified futex, global quiescence terminates the run with `Trap::ThreadFault` on both
/// Cooperative Bytecode and Parallel Cranelift (Invariant #9 parity, zero hang, zero fiber leak).
#[test]
fn a_join_inside_an_invoke_on_a_pool_task_completes_cleanly() {
    let unit = "memory 17\nfunc () -> (i64) {\nblock 0 () {\n  vf = i32.const 2\n  vz = i64.const 0\n  vr = call.dyn (i64, i64) -> (i64) vf (vz, vz)\n  return vr\n  }\n}\n";
    let b = encode_module(&parse_module(unit).expect("parse unit"));
    let m = parse_module(&joining_src(&b)).expect("parse");
    verify_module(&m).expect("verify");
    let run_one = |mode: RunMode, cranelift: bool| -> ContextExit {
        let m = m.clone();
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let child_mod = temen_ir::child_image_at(&m, 1).expect("child image");
            let grand_mod = temen_ir::child_image_at(&m, 4).expect("grandchild image");
            let (eng, child_eng, grand_eng) = if cranelift {
                (
                    compile_cranelift(&m).expect("compile cranelift"),
                    compile_cranelift(&child_mod).expect("compile child cranelift"),
                    compile_cranelift(&grand_mod).expect("compile grand cranelift"),
                )
            } else {
                (
                    compile_bytecode(&m).expect("compile bytecode"),
                    compile_bytecode(&child_mod).expect("compile child bytecode"),
                    compile_bytecode(&grand_mod).expect("compile grand bytecode"),
                )
            };
            let jit_cfg = JitGrantConfig::new(0);
            let mut cfg = RunConfig {
                mode,
                reserved_size_log2: Some(DEFAULT_RESERVED_LOG2),
                initial_grants: vec![
                    InitialGrant {
                        name: "inst".into(),
                        kind: GrantKind::Instantiator,
                    },
                    InitialGrant {
                        name: "jit".into(),
                        kind: GrantKind::Jit(jit_cfg),
                    },
                    InitialGrant {
                        name: "budget".into(),
                        kind: GrantKind::BudgetLimits(Limits {
                            mem: 1 << 20,
                            fuel: u64::MAX,
                            tasks: u64::MAX,
                            lanes: u32::MAX,
                        }),
                    },
                    InitialGrant {
                        name: "child".into(),
                        kind: GrantKind::Module(child_eng),
                    },
                    InitialGrant {
                        name: "grand".into(),
                        kind: GrantKind::Module(grand_eng),
                    },
                ],
                ..RunConfig::default()
            };
            cfg.limits.fuel = 50_000_000;
            let args = [
                i64::from(handles::pack(0, 1)),
                i64::from(handles::pack(1, 1)),
                i64::from(handles::pack(2, 1)),
                i64::from(handles::pack(3, 1)),
                i64::from(handles::pack(4, 1)),
            ];
            let _ = tx.send(rt_run(eng, 0, &args, cfg).exit);
        });
        rx.recv_timeout(std::time::Duration::from_secs(60))
            .expect("the run ends")
    };
    let coop = run_one(RunMode::Cooperative, false);
    let cl = run_one(RunMode::Parallel, true);
    assert_eq!(
        coop, cl,
        "Decision 31: bytecode coop and cranelift must agree on a deadlocked join inside Jit.invoke (coop={coop:?}, cl={cl:?})"
    );
    assert_eq!(
        coop,
        ContextExit::Trapped(temen_kernel::Trap::ThreadFault),
        "deadlocked root -> child (Jit.invoke + fiber join) -> grandchild (atomic.wait -1) detects deadlock cleanly with ThreadFault"
    );
}
