//! PROCESS.md §5 / #1287 — **the detached spawn (`instantiate_rec`, op 17) on `temen-runtime`**,
//! verified identically on both `Engine::Bytecode` and `Engine::Cranelift`. The parent spawns a
//! separate-module child DETACHED from a spawn record (`temen_ir::SpawnRec`), taking the
//! detached-spawn `Budget` quota, attesting `window_exposed = false` with starter caps over a
//! decoupled reservation window, seeding the module's data + argv payload into that window, and
//! running it on its own carrier — no carve, no copy-in, no copy-back.

use crate::detached;

use detached::{
    grant, grants, grants_with_limits, module, nester, parent_room_after_refusal, rec,
    returned_i64, run_on_reserved, within_a_minute, BackendKind,
};
use temen_ir::{handles, SpawnRec, SpawnRefusal};
use temen_kernel::{ContextExit, Limits};
use temen_runtime::{GrantKind, RunOutput};

/// What a refused spawn answers when its budget cannot pay (#2864).
const NO_ROOM: i64 = SpawnRefusal::Room.errno();
/// What a durable spawner's spawn of a module it cannot freeze answers (#2864).
const NO_FREEZE_AUTHORITY: i64 = SpawnRefusal::Authority.errno();

/// "hello-de" as a little-endian i64 — the word the child reads at `args_base + 8`.
const ARGV_WORD: i64 = i64::from_le_bytes(*b"hello-de");

/// The detached child (child-entry, `memory 16`, manifest `vm_map`): argv word at 16384+128+8, attest,
/// `vm_map [64 KiB, 80 KiB)`, store/load the word on the grown page, return `word + attest`.
const CHILD: &str = r#"memory 16
import 0 "vm_map" (i64, i64, i32) -> (i64)
func (i64) -> (i64) {
block 0 (v0: i64) {
  vab = i64.const 16520
  va = i64.load vab
  vz = i32.const 0
  vat = call.cap 4294967294 0 () -> (i64) vz ()
  voff = i64.const 65536
  vlen = i64.const 16384
  vprot = i32.const 3
  vg = call.import 0 (voff, vlen, vprot)
  vp = i64.const 65600
  i64.store vp va
  vld = i64.load vp
  vs = i64.add vld vat
  return vs
  }
}
"#;

/// The parent: `v0` Instantiator, `v1` the child `Module`, `v2` the detached-spawn `Budget`. Stores the args
/// blob (`argc 1`, `"hello-detached\0"`) as three words at 18432, spawns the child detached from the
/// record at 17408 (payload `(18432, 24)`, no grants, window 2^16), then joins it — or, in the refusal
/// probe, returns the spawn's own result.
fn parent(join: bool) -> String {
    parent_then(if join {
        "vr_st, vr = call.cap 6 1 (i32) -> (i64, i64) v0 (vh)\n  return vr"
    } else {
        "vr = i64.extend_i32_s vh\n  return vr"
    })
}

/// A [`parent_then`] tail that joins the child and returns `status * 1000 + value`: what the child
/// returned, or its trap's wire code times 1000 (#2066).
const JOIN_BOTH: &str = "vs, vv = call.cap 6 1 (i32) -> (i64, i64) v0 (vh)\n  \
                         vk = i64.const 1000\n  \
                         vsk = i64.mul vs vk\n  \
                         vr = i64.add vsk vv\n  \
                         return vr";

/// [`parent`], ending in `tail` (which sees `v0` and the child handle `vh`).
fn parent_then(tail: &str) -> String {
    let child = SpawnRec {
        size_log2: 16,
        args: (18432, 24),
        ..SpawnRec::default()
    };
    format!(
        r#"memory 17
func (i32, i32, i32) -> (i64) {{
block 0 (v0: i32, v1: i32, v2: i32) {{
  vb0 = i64.const 18432
  vw0 = i64.const 1
  i64.store vb0 vw0
  vb1 = i64.const 18440
  vw1 = i64.const {w1}
  i64.store vb1 vw1
  vb2 = i64.const 18448
  vw2 = i64.const {w2}
  i64.store vb2 vw2
  vma = i64.const {module_at}
  i32.store vma v1
  vba = i64.const {budget_at}
  i32.store vba v2
  vrp = i64.const 17408
  vh = call.cap 6 0 (i64) -> (i32) v0 (vrp)
  {tail}
  }}
}}
{rec}"#,
        w1 = ARGV_WORD,
        w2 = i64::from_le_bytes(*b"tached\0\0"),
        module_at = 17408 + SpawnRec::MODULE_AT,
        budget_at = 17408 + SpawnRec::BUDGET_AT,
        rec = rec::segment(17408, &child),
    )
}

fn run_with_limits(
    backend: BackendKind,
    parent: &temen_ir::Module,
    child: &temen_ir::Module,
    limits: Limits,
) -> RunOutput {
    let (g, h) = grants_with_limits(backend, child, limits);
    let args = [h[0] as i64, h[1] as i64, h[2] as i64];
    run_on_reserved(
        backend,
        parent,
        g,
        &args,
        Some(temen_ir::DEFAULT_RESERVED_LOG2),
        |_| {},
    )
}

fn run_quota(
    backend: BackendKind,
    parent: &temen_ir::Module,
    child: &temen_ir::Module,
    quota: u64,
) -> i64 {
    returned_i64(&run_with_limits(
        backend,
        parent,
        child,
        Limits {
            mem: quota,
            ..Limits::default()
        },
    ))
}

fn budget_used_mem(out: &RunOutput, slot: u32) -> u64 {
    out.powerbox
        .budget_usage
        .iter()
        .find(|&&(s, _, _)| s == slot)
        .map(|&(_, used_mem, _)| used_mem)
        .expect("budget slot in powerbox summary")
}

#[test]
fn a_detached_child_on_the_jit_matches_the_interpreter() {
    let p = module(&parent(true));
    let c = module(CHILD);
    let want = ARGV_WORD + 1; // argv landed; attest = 1 (tier 1, window_exposed = false)
                              // The budget holds the child's window and the 16 KiB it grows (#1909: growth spends it too).
    let quota = (1 << 16) + (1 << 14);
    assert_eq!(
        run_quota(BackendKind::Bytecode, &p, &c, quota),
        want,
        "bytecode"
    );

    let before = temen_jit::module_compiles();
    let got = run_quota(BackendKind::Cranelift, &p, &c, quota);
    assert_eq!(got, want, "the JIT-hosted detached child");
    let compiled = temen_jit::module_compiles() - before;
    assert!(
        compiled >= 2,
        "both parent and child were JIT-compiled, got {compiled}"
    );
}

/// A detached child that reads the room left in its own `"budget"`.
const CHILD_READS_ITS_BUDGET: &str = r#"memory 16
data 20000 "budget"
func (i64) -> (i64) {
block 0 (v0: i64) {
  vp = i64.const 20000
  vl = i64.const 6
  vb = self.resolve vp vl
  vf = i64.const 1
  vr = call.cap 10 1 (i64) -> (i64) vb (vf)
  return vr
  }
}
"#;

/// #1944 — the budget that pays for a detached child's window is the child's `"budget"`, on both
/// engines: the child reads its room with its own window already charged.
#[test]
fn a_detached_child_on_the_jit_holds_the_budget_that_paid_for_it() {
    let p = module(&parent(true));
    let c = module(CHILD_READS_ITS_BUDGET);
    let want = (1 << 20) - (1 << 16);
    for backend in BackendKind::ALL {
        assert_eq!(run_quota(backend, &p, &c, 1 << 20), want, "{backend:?}");
    }
}

/// A detached child (`memory 16`) that takes 1000 loop back-edges (one fuel each), then returns 7.
const CHILD_LOOPS: &str = r#"memory 16
func (i64) -> (i64) {
block 0 (v0: i64) {
  vn = i32.const 1000
  br 1(vn)
}
block 1 (vi: i32) {
  one = i32.const 1
  vj = i32.sub vi one
  br_if vj 1(vj) 2()
}
block 2 () {
  v = i64.const 7
  return v
  }
}
"#;

/// #1944 slice 3, #1705, #2066 — a detached child burns the fuel of the budget that paid for it, on
/// both engines, though the root runs with no fuel armed: a ceiling the child loops past ends it,
/// and the parent's join answers `OUT_OF_FUEL` while the parent runs on; a ceiling with room lets
/// the child finish.
#[test]
fn a_detached_childs_budget_bounds_its_fuel_under_an_unmetered_jit_root() {
    let p = module(&parent_then(JOIN_BOTH));
    let c = module(CHILD_LOOPS);
    for (fuel, want) in [(2000u64, 7), (500, temen_ir::trap_code::OUT_OF_FUEL * 1000)] {
        let limits = Limits {
            fuel,
            mem: 1 << 20,
            ..Limits::default()
        };
        for backend in BackendKind::ALL {
            let out = run_with_limits(backend, &p, &c, limits);
            assert_eq!(returned_i64(&out), want, "{backend:?}, ceiling {fuel}");
        }
    }
}

/// #2066 — the join that answers a child's `OUT_OF_FUEL` reaps it on both engines: joining it again
/// is a spent handle, which answers `-EBADF` (#2667).
#[test]
fn a_join_reaps_a_child_that_ran_out_of_fuel_on_the_jit() {
    let join_join = module(&parent_then(
        "vs, vv = call.cap 6 1 (i32) -> (i64, i64) v0 (vh)\n  \
         vs2, vv2 = call.cap 6 1 (i32) -> (i64, i64) v0 (vh)\n  \
         return vs2",
    ));
    let c = module(CHILD_LOOPS);
    let spent = temen_ir::errno::EBADF;
    let limits = Limits {
        fuel: 500,
        mem: 1 << 20,
        ..Limits::default()
    };
    for backend in BackendKind::ALL {
        let out = run_with_limits(backend, &join_join, &c, limits);
        assert_eq!(returned_i64(&out), spent, "{backend:?}");
    }
}

/// `v0` Instantiator, `v1` the child `Module`, `v2` the `Budget`: spawn the child detached from the
/// record at 17408 (window 2^16, no payload), join it, then spawn and join it again from the same
/// record, returning the two results' sum.
fn spawn_join_spawn() -> String {
    let child = SpawnRec {
        size_log2: 16,
        ..SpawnRec::default()
    };
    format!(
        r#"memory 17
func (i32, i32, i32) -> (i64) {{
block 0 (v0: i32, v1: i32, v2: i32) {{
  vma = i64.const {module_at}
  i32.store vma v1
  vba = i64.const {budget_at}
  i32.store vba v2
  vrp = i64.const 17408
  vh = call.cap 6 0 (i64) -> (i32) v0 (vrp)
  vj_st, vj = call.cap 6 1 (i32) -> (i64, i64) v0 (vh)
  vh2 = call.cap 6 0 (i64) -> (i32) v0 (vrp)
  vj2_st, vj2 = call.cap 6 1 (i32) -> (i64, i64) v0 (vh2)
  vr = i64.add vj vj2
  return vr
  }}
}}
{rec}"#,
        module_at = 17408 + SpawnRec::MODULE_AT,
        budget_at = 17408 + SpawnRec::BUDGET_AT,
        rec = rec::segment(17408, &child),
    )
}

/// #1944 slice 3 — a detached child is one `spawn` of the budget that pays for it while it lives, on
/// both engines: a spawn-0 budget funds no child, and a one-child budget funds a second once the
/// first is joined.
#[test]
fn a_detached_child_is_one_spawn_of_its_budget_on_the_jit() {
    let c = module(CHILD_LOOPS);
    let refused = module(&parent(false));
    let twice = module(&spawn_join_spawn());
    for backend in BackendKind::ALL {
        let out0 = run_with_limits(
            backend,
            &refused,
            &c,
            Limits {
                mem: 1 << 20,
                tasks: 0,
                ..Limits::default()
            },
        );
        assert_eq!(
            returned_i64(&out0),
            NO_ROOM,
            "{backend:?}, a spawn-0 budget"
        );
        let out1 = run_with_limits(
            backend,
            &twice,
            &c,
            Limits {
                mem: 1 << 20,
                tasks: 1,
                ..Limits::default()
            },
        );
        assert_eq!(
            returned_i64(&out1),
            14,
            "{backend:?}, a one-child budget in turn"
        );
    }
}

/// `v0` Instantiator, `v1` the child `Module`, `v2` the `Budget`: spawn the child detached from the
/// record at 17408 (window 2^16, no payload), join it, and return `status * 1000 + value` (#2066).
fn spawn_join() -> String {
    let child = SpawnRec {
        size_log2: 16,
        ..SpawnRec::default()
    };
    format!(
        r#"memory 17
func (i32, i32, i32) -> (i64) {{
block 0 (v0: i32, v1: i32, v2: i32) {{
  vma = i64.const {module_at}
  i32.store vma v1
  vba = i64.const {budget_at}
  i32.store vba v2
  vrp = i64.const 17408
  vh = call.cap 6 0 (i64) -> (i32) v0 (vrp)
  vj_st, vj = call.cap 6 1 (i32) -> (i64, i64) v0 (vh)
  vk = i64.const 1000
  vsk = i64.mul vj_st vk
  vr = i64.add vsk vj
  return vr
  }}
}}
{rec}"#,
        module_at = 17408 + SpawnRec::MODULE_AT,
        budget_at = 17408 + SpawnRec::BUDGET_AT,
        rec = rec::segment(17408, &child),
    )
}

/// [`spawn_join`], granting the child what the host named `name`, under that name.
fn parent_granting_by_name(name: &str) -> String {
    let child = SpawnRec {
        size_log2: 16,
        grants_ptr: 17664,
        grants_n: 1,
        ..SpawnRec::default()
    };
    format!(
        r#"memory 17
data 17920 "{name}"
func (i32, i32, i32) -> (i64) {{
block 0 (v0: i32, v1: i32, v2: i32) {{
  vnp = i64.const 17920
  vnl = i64.const {len}
  vg = self.resolve vnp vnl
{grant}  vma = i64.const {module_at}
  i32.store vma v1
  vba = i64.const {budget_at}
  i32.store vba v2
  vrp = i64.const 17408
  vh = call.cap 6 0 (i64) -> (i32) v0 (vrp)
  vj_st, vj = call.cap 6 1 (i32) -> (i64, i64) v0 (vh)
  return vj
  }}
}}
{rec}"#,
        len = name.len(),
        grant = rec::grant("g", 17664, 17920, name.len(), "vg"),
        module_at = 17408 + SpawnRec::MODULE_AT,
        budget_at = 17408 + SpawnRec::BUDGET_AT,
        rec = rec::segment(17408, &child),
    )
}

/// A detached child (`memory 16`) that spawns a thread, joins it, then spawns another and joins it,
/// returning the sum of their results: each thread returns its `arg` plus one, 11 and 21.
const CHILD_SPAWNS_THREADS_IN_TURN: &str = r#"memory 16
func (i64) -> (i64) {
block 0 (v0: i64) {
  vz = i64.const 0
  va = i64.const 10
  vt1 = thread.spawn 1 vz va
  vj1_st, vj1 = thread.join vt1
  vb = i64.const 20
  vt2 = thread.spawn 1 vz vb
  vj2_st, vj2 = thread.join vt2
  vr = i64.add vj1 vj2
  return vr
  }
}
func (i64, i64) -> (i64) {
block 0 (vsp: i64, varg: i64) {
  vone = i64.const 1
  vr = i64.add varg vone
  return vr
  }
}
"#;

/// #2001 — a detached child's threads are `spawn`s of the budget that pays for it while they live, on
/// both engines.
#[test]
fn a_detached_childs_threads_are_capped_by_its_budget_on_the_jit() {
    let p = module(&spawn_join());
    let c = module(CHILD_SPAWNS_THREADS_IN_TURN);
    let fault = temen_ir::trap_code::THREAD_FAULT * 1000;
    for (spawn, want) in [(1u64, fault), (2, 32)] {
        let limits = Limits {
            mem: 1 << 20,
            tasks: spawn,
            ..Limits::default()
        };
        for backend in BackendKind::ALL {
            let out = run_with_limits(backend, &p, &c, limits);
            assert_eq!(
                returned_i64(&out),
                want,
                "{backend:?}, a {spawn}-vCPU budget"
            );
        }
    }
}

/// A detached child (`memory 16`) importing `tick`, which no grant binds (`exit` is default-bound since `#2755`).
const CHILD_IMPORTS_EXIT: &str = r#"memory 16
import 0 "tick" (i32) -> ()
func (i64) -> (i64) {
block 0 (v0: i64) {
  vr = i64.const 42
  return vr
  }
}
"#;

/// #1975 — a spawn refused after its admission charges nothing.
#[test]
fn a_detached_spawn_refused_for_an_unbound_import_charges_nothing() {
    let p = module(&parent_room_after_refusal(0, 0));
    let c = module(CHILD_IMPORTS_EXIT);
    for backend in BackendKind::ALL {
        assert_eq!(run_quota(backend, &p, &c, 1 << 20), 1 << 20, "{backend:?}");
    }
}

/// #1975 — a detached spawn trapping on out-of-window grant records hands back its budget take.
#[test]
fn a_detached_spawn_trapping_on_its_grant_records_charges_nothing() {
    let p = module(&parent_room_after_refusal(1 << 40, 1));
    let c = module(CHILD);
    for backend in BackendKind::ALL {
        let out = run_with_limits(
            backend,
            &p,
            &c,
            Limits {
                mem: 1 << 20,
                ..Limits::default()
            },
        );
        assert!(
            matches!(out.exit, ContextExit::Trapped(_)),
            "{backend:?}: the record out of the window traps: {:?}",
            out.exit
        );
        assert_eq!(
            budget_used_mem(&out, 2),
            0,
            "{backend:?}: the trap handed the window back"
        );
    }
}

#[test]
fn an_exhausted_minter_refuses_probeably_on_both_backends() {
    let p = module(&parent(false));
    let c = module(CHILD);
    for backend in BackendKind::ALL {
        assert_eq!(
            run_quota(backend, &p, &c, (1 << 16) - 1),
            NO_ROOM,
            "{backend:?}"
        );
    }
}

/// #2268 / #3187 Decision 7 — guest-visible `Budget.split` has 3 dimensions (`fuel`, `mem`,
/// `tasks`) plus D66 `lanes` on `temen-runtime`, with `maps` moved to the internal process-wide
/// `HostMemCaps` cap (`RunConfig.max_mappings`). A 6-arg `split` parses cleanly without trapping
/// (ignoring the retired 6th `maps` arg) on both engines.
#[test]
fn a_detached_spawn_reserves_its_mappings_on_both_backends() {
    let c = module(CHILD);
    let lease = temen_kernel::MAPS_PER_DOMAIN
        + temen_kernel::MAPS_PER_VCPU
        + (temen_ir::window_runs_bound(&c.data, false) - temen_ir::WINDOW_RUNS);
    let parent = module(&format!(
        r#"memory 17
func (i32, i32, i32) -> (i64) {{
block 0 (v0: i32, v1: i32, v2: i32) {{
  vall = i64.const -1
  vmaps = i64.const {lease}
  vsub = call.cap 10 0 (i64, i64, i64, i64, i64, i64) -> (i32) v2 (vall, vall, vall, vall, vall, vmaps)
  vma = i64.const {module_at}
  i32.store vma v1
  vba = i64.const {budget_at}
  i32.store vba vsub
  vrp = i64.const 17408
  vs = call.cap 6 0 (i64) -> (i32) v0 (vrp)
  vr = i64.extend_i32_s vs
  return vr
  }}
}}
{rec}"#,
        module_at = 17408 + SpawnRec::MODULE_AT,
        budget_at = 17408 + SpawnRec::BUDGET_AT,
        rec = rec::segment(
            17408,
            &SpawnRec {
                size_log2: 16,
                ..SpawnRec::default()
            }
        ),
    ));
    let bc = run_quota(BackendKind::Bytecode, &parent, &c, 1 << 16);
    let jit = run_quota(BackendKind::Cranelift, &parent, &c, 1 << 16);
    assert!(bc >= 0, "bytecode admits it: {bc}");
    assert_eq!(bc, jit, "the JIT admits it under the same handle");
}

/// #2268 / #3187 Decision 7 — a detached child's `AddressSpace.protect` is bounded by the
/// process-wide `HostMemCaps` mappings ceiling on `temen-runtime` (`RunConfig.max_mappings`),
/// returning `-ENOMEM` once the split exceeds the cap.
#[test]
fn a_detached_childs_window_is_charged_past_its_lease_on_both_backends() {
    // Two pages well clear of each other and of the NULL guard: each RO split adds 2 runs.
    let c = module(
        r#"data ro 196608 "\xab"
memory 18
func (i64, i64) -> (i64) {
block 0 (vi: i64, vs: i64) {
  vh = i32.wrap_i64 vs
  vp = call.cap 3 3 () -> (i64) vh ()
  vr = i32.const 1
  va = i64.const 65536
  vq1 = call.cap 3 2 (i64, i64, i32) -> (i64) vh (va, vp, vr)
  vb = i64.const 131072
  vq2 = call.cap 3 2 (i64, i64, i32) -> (i64) vh (vb, vp, vr)
  vk = i64.const 1000
  vt = i64.mul vq1 vk
  vout = i64.add vt vq2
  return vout
  }
}
"#,
    );
    let p = module(&format!(
        r#"memory 17
func (i32, i32, i32) -> (i64) {{
block 0 (v0: i32, v1: i32, v2: i32) {{
  vma = i64.const {module_at}
  i32.store vma v1
  vba = i64.const {budget_at}
  i32.store vba v2
  vrp = i64.const 17408
  vh = call.cap 6 0 (i64) -> (i32) v0 (vrp)
  vr_st, vr = call.cap 6 1 (i32) -> (i64, i64) v0 (vh)
  return vr
  }}
}}
{rec}"#,
        module_at = 17408 + SpawnRec::MODULE_AT,
        budget_at = 17408 + SpawnRec::BUDGET_AT,
        rec = rec::segment(
            17408,
            &SpawnRec {
                size_log2: 18,
                ..SpawnRec::default()
            }
        ),
    ));
    const ENOMEM: i64 = -12;
    // Root's initial window holds 2 runs in `HostMemCaps`:
    // - `max_mappings = 4` (2 runs free): first protect (+2) fits (0), second (+2) => -ENOMEM.
    // - `max_mappings = 6` (4 runs free): both protects (+4) fit => 0.
    for backend in BackendKind::ALL {
        let (g_tight, h_tight) = grants(backend, &c, 1 << 18);
        let args = [h_tight[0] as i64, h_tight[1] as i64, h_tight[2] as i64];
        let out_tight = run_on_reserved(
            backend,
            &p,
            g_tight,
            &args,
            Some(temen_ir::DEFAULT_RESERVED_LOG2),
            |cfg| cfg.max_mappings = Some(4),
        );
        assert_eq!(
            returned_i64(&out_tight),
            ENOMEM,
            "{backend:?}: first split fits (0), second refused -ENOMEM under HostMemCaps"
        );
        let (g_room, h_room) = grants(backend, &c, 1 << 18);
        let args = [h_room[0] as i64, h_room[1] as i64, h_room[2] as i64];
        let out_room = run_on_reserved(
            backend,
            &p,
            g_room,
            &args,
            Some(temen_ir::DEFAULT_RESERVED_LOG2),
            |cfg| cfg.max_mappings = Some(6),
        );
        assert_eq!(
            returned_i64(&out_room),
            0,
            "{backend:?}: both splits fit under HostMemCaps"
        );
    }
}

/// A parent that only spawns from its record at 17408 (window 2^16, nothing else) and returns the
/// spawn's result.
fn spawn_only_parent() -> String {
    let child = SpawnRec {
        size_log2: 16,
        ..SpawnRec::default()
    };
    format!(
        r#"memory 17
func (i32, i32, i32) -> (i64) {{
block 0 (v0: i32, v1: i32, v2: i32) {{
  vma = i64.const {module_at}
  i32.store vma v1
  vba = i64.const {budget_at}
  i32.store vba v2
  vrp = i64.const 17408
  vs = call.cap 6 0 (i64) -> (i32) v0 (vrp)
  vr = i64.extend_i32_s vs
  return vr
  }}
}}
{rec}"#,
        module_at = 17408 + SpawnRec::MODULE_AT,
        budget_at = 17408 + SpawnRec::BUDGET_AT,
        rec = rec::segment(17408, &child),
    )
}

/// #1412 / #1501 / #3319 — under canonical `FrameSnap` every verified module is natively
/// freezable, so a durable detached spawn without `FreezeAuthority` declines identically
/// (`-EPERM`, charging nothing) on both engines, and succeeds when `FreezeAuthority` is granted.
#[test]
fn a_durable_detached_spawn_requires_freeze_authority_and_runs_uninstrumented_on_both_backends() {
    let p = module(&spawn_only_parent());
    let c = module(CHILD);

    for backend in BackendKind::ALL {
        let (g, h) = grants(backend, &c, 1 << 16);
        let args = [h[0] as i64, h[1] as i64, h[2] as i64];
        let out = run_on_reserved(
            backend,
            &p,
            g,
            &args,
            Some(temen_ir::DEFAULT_RESERVED_LOG2),
            |cfg| cfg.durable_run = Some(true),
        );
        assert_eq!(
            returned_i64(&out),
            NO_FREEZE_AUTHORITY,
            "{backend:?}: -EPERM without FreezeAuthority, not a trap"
        );
        assert_eq!(
            budget_used_mem(&out, 2),
            0,
            "{backend:?}: the refusal charged the budget nothing"
        );

        let (mut g_auth, h_auth) = grants(backend, &c, 1 << 16);
        g_auth.push(grant("freeze", GrantKind::FreezeAuthority));
        let args_auth = [h_auth[0] as i64, h_auth[1] as i64, h_auth[2] as i64];
        let out_auth = run_on_reserved(
            backend,
            &p,
            g_auth,
            &args_auth,
            Some(temen_ir::DEFAULT_RESERVED_LOG2),
            |cfg| cfg.durable_run = Some(true),
        );
        assert!(
            returned_i64(&out_auth) >= 0,
            "{backend:?}: plain un-instrumented child spawns cleanly with FreezeAuthority, got {}",
            returned_i64(&out_auth)
        );
    }
}

/// A spawn record's **pre-mapped region** on both engines.
const PREMAP_CHILD: &str = r#"memory 17
func (i64) -> (i64) {
block 0 (v0: i64) {
  va = i64.const 65536
  vin = i64.load va
  vtwo = i64.const 2
  vout = i64.mul vin vtwo
  vb = i64.const 65544
  i64.store vb vout
  vone = i64.const 1
  vr = i64.add vin vone
  return vr
  }
}
"#;

fn premap_parent(off: u64, join: bool, hand_off: bool) -> String {
    let unmap = if hand_off {
        "vu = call.cap 4 1 (i64, i64) -> (i64) vrh (vwo, vlen)"
    } else {
        ""
    };
    let tail = if hand_off {
        "vj_st, vj = call.cap 6 1 (i32) -> (i64, i64) v0 (vc)\n  return vj"
    } else if join {
        "vj_st, vj = call.cap 6 1 (i32) -> (i64, i64) v0 (vc)\n  vk = i64.const 1000\n  vm = i64.mul vj vk\n  vob = i64.const 65544\n  vo = i64.load vob\n  vr = i64.add vm vo\n  return vr"
    } else {
        "vr = i64.extend_i32_s vc\n  return vr"
    };
    let child = SpawnRec {
        size_log2: 17,
        child_off: off,
        ..SpawnRec::default()
    };
    format!(
        r#"memory 17
func (i32, i32, i32, i32) -> (i64) {{
block 0 (v0: i32, v1: i32, v2: i32, v3: i32) {{
  vlen = i64.const 65536
  vrh64 = call.cap 3 4 (i64) -> (i64) v1 (vlen)
  vrh = i32.wrap_i64 vrh64
  vwo = i64.const 65536
  vro = i64.const 0
  vprot = i32.const 3
  vm0 = call.cap 4 0 (i64, i64, i64, i32) -> (i64) vrh (vwo, vro, vlen, vprot)
  vin = i64.const 41
  i64.store vwo vin
  {unmap}
  vma = i64.const {module_at}
  i32.store vma v2
  vba = i64.const {budget_at}
  i32.store vba v3
  vra = i64.const {region_at}
  i32.store vra vrh
  vrp = i64.const 17408
  vc = call.cap 6 0 (i64) -> (i32) v0 (vrp)
  {tail}
  }}
}}
{rec}"#,
        module_at = 17408 + SpawnRec::MODULE_AT,
        budget_at = 17408 + SpawnRec::BUDGET_AT,
        region_at = 17408 + SpawnRec::REGION_AT,
        rec = rec::segment(17408, &child),
    )
}

fn run_premap(backend: BackendKind, parent: &temen_ir::Module, child: &temen_ir::Module) -> i64 {
    let grants = vec![
        grant("instantiator", GrantKind::Instantiator),
        grant(
            "addrspace",
            GrantKind::AddressSpace {
                base: 0,
                size: 1u64 << 17,
            },
        ),
        grant("child", GrantKind::Module(backend.compile(child))),
        grant(
            "budget",
            GrantKind::BudgetLimits(Limits {
                mem: 1u64 << 17,
                ..Limits::default()
            }),
        ),
    ];
    let args = [
        handles::pack(0, 1) as i32 as i64,
        handles::pack(1, 1) as i32 as i64,
        handles::pack(2, 1) as i32 as i64,
        handles::pack(3, 1) as i32 as i64,
    ];
    returned_i64(&run_on_reserved(
        backend,
        parent,
        grants,
        &args,
        Some(temen_ir::DEFAULT_RESERVED_LOG2),
        |_| {},
    ))
}

#[test]
fn a_pre_mapped_region_round_trips_bulk_data_on_the_jit_as_on_the_interpreter() {
    let parent = module(&premap_parent(65536, true, false));
    let child = module(PREMAP_CHILD);
    for backend in BackendKind::ALL {
        assert_eq!(run_premap(backend, &parent, &child), 42_082, "{backend:?}");
    }
}

/// #1707 — fill a region, unmap your own view of it, hand it on: the child reads what was written.
#[test]
fn a_region_handed_off_after_its_parent_unmaps_it_keeps_its_bytes() {
    let parent = module(&premap_parent(65536, true, true));
    let child = module(PREMAP_CHILD);
    for backend in BackendKind::ALL {
        assert_eq!(run_premap(backend, &parent, &child), 42, "{backend:?}");
    }
}

#[test]
fn a_pre_map_overrunning_the_child_window_refuses_probeably_on_both_backends() {
    let parent = module(&premap_parent(1 << 17, false, false));
    let child = module(PREMAP_CHILD);
    for backend in BackendKind::ALL {
        assert_eq!(run_premap(backend, &parent, &child), -22, "{backend:?}");
    }
}

fn nest_root(d: i64) -> String {
    let child = SpawnRec {
        size_log2: 16,
        grants_ptr: 20032,
        grants_n: 1,
        args: (18432, 8),
        ..SpawnRec::default()
    };
    format!(
        r#"memory 17
data 20016 "nester"
func (i32, i32, i32) -> (i64) {{
block 0 (v0: i32, v1: i32, v2: i32) {{
  vpp = i64.const 18432
  vd = i64.const {d}
  i64.store vpp vd
{grant}  vma = i64.const {module_at}
  i32.store vma v1
  vba = i64.const {budget_at}
  i32.store vba v2
  vrp = i64.const 17408
  vh = call.cap 6 0 (i64) -> (i32) v0 (vrp)
  vj_st, vj = call.cap 6 1 (i32) -> (i64, i64) v0 (vh)
  return vj
  }}
}}
{rec}"#,
        grant = rec::grant("g", 20032, 20016, 6, "v1"),
        module_at = 17408 + SpawnRec::MODULE_AT,
        budget_at = 17408 + SpawnRec::BUDGET_AT,
        rec = rec::segment(17408, &child),
    )
}

/// #1956 — a detached child spawns and joins detached children of its own at every depth.
#[test]
fn detached_children_nest_three_deep_on_the_jit_as_on_the_interpreter() {
    let c = module(&nester(false));
    for (d, want) in [(0, 7), (1, 71), (2, 712), (3, 7123)] {
        let p = module(&nest_root(d));
        for backend in BackendKind::ALL {
            assert_eq!(
                run_quota(backend, &p, &c, 1 << 20),
                want,
                "{backend:?}, depth {d}"
            );
        }
    }
}

/// #1956, #3240 — an unjoined grandchild ends with its parent (strict structured lifetimes,
/// INVARIANTS #6) and hands its window back to the child's budget.
#[test]
fn an_unjoined_grandchild_ends_with_its_parent_and_hands_its_window_back_on_the_jit() {
    let c = module(&nester(true));
    let p = module(&nest_root(1));
    for backend in BackendKind::ALL {
        let out = run_with_limits(
            backend,
            &p,
            &c,
            Limits {
                mem: 1 << 20,
                ..Limits::default()
            },
        );
        assert_eq!(returned_i64(&out), 5, "{backend:?}");
        assert_eq!(budget_used_mem(&out, 2), 0, "{backend:?}: all returned");
    }
}

/// #3240 — strict structured lifetimes: when a child ends (normal return OR own trap) after
/// spawning a grandchild that would otherwise stay parked forever (both unjoined and explicitly
/// `detach`ed via op 10), the grandchild is torn down immediately with its parent — BEFORE the
/// root's `join(child)` returns — so the root itself observes the full budget `mem` room
/// reclaimed while still running.
#[test]
fn a_parent_ending_tears_down_both_joinable_and_detached_grandchildren() {
    let root_src = {
        let child = SpawnRec {
            size_log2: 16,
            grants_ptr: 20032,
            grants_n: 1,
            ..SpawnRec::default()
        };
        format!(
            r#"memory 17
data 20016 "parker"
func (i32, i32, i32, i32) -> (i64) {{
block 0 (v0: i32, v1: i32, v2: i32, v3: i32) {{
{grant}  vma = i64.const {module_at}
  i32.store vma v1
  vba = i64.const {budget_at}
  i32.store vba v2
  vrp = i64.const 17408
  vh = call.cap 6 0 (i64) -> (i32) v0 (vrp)
  vj_st, vj = call.cap 6 1 (i32) -> (i64, i64) v0 (vh)
  vf = i64.const 1
  vroom = call.cap 10 1 (i64) -> (i64) v2 (vf)
  return vroom
  }}
}}
{rec}"#,
            grant = rec::grant("g", 20032, 20016, 6, "v3"),
            module_at = 17408 + SpawnRec::MODULE_AT,
            budget_at = 17408 + SpawnRec::BUDGET_AT,
            rec = rec::segment(17408, &child),
        )
    };
    let parker = module(
        r#"memory 16
func (i64) -> (i64) {
block 0 (v0: i64) {
  va = i64.const 32768
  ve = i32.const 0
  vinf = i64.const -1
  vw = i32.atomic.wait va ve vinf
  vr = i64.const 99
  return vr
  }
}
"#,
    );
    let make_child = |detach: bool, trap: bool| {
        let gc = SpawnRec {
            size_log2: 16,
            ..SpawnRec::default()
        };
        let detach_line = if detach {
            "  vd = call.cap 6 3 (i32) -> (i32) vinst (vg)\n"
        } else {
            ""
        };
        let end_lines = if trap {
            "  unreachable\n"
        } else {
            "  vr = i64.const 5\n  return vr\n"
        };
        module(&format!(
            r#"memory 16
data 20000 "budget"
data 20016 "parker"
func (i64) -> (i64) {{
block 0 (v0: i64) {{
  vbp = i64.const 20000
  vbl = i64.const 6
  vb = self.resolve vbp vbl
  vpp = i64.const 20016
  vpl = i64.const 6
  vp = self.resolve vpp vpl
  vma = i64.const {module_at}
  i32.store vma vp
  vba = i64.const {budget_at}
  i32.store vba vb
  vrec = i64.const 17408
  vinst = i32.wrap_i64 v0
  vg = call.cap 6 0 (i64) -> (i32) vinst (vrec)
{detach_line}{end_lines}  }}
}}
{rec}"#,
            module_at = 17408 + SpawnRec::MODULE_AT,
            budget_at = 17408 + SpawnRec::BUDGET_AT,
            rec = rec::segment(17408, &gc),
        ))
    };

    let root = module(&root_src);
    let cap_mem: i64 = 1 << 20;
    for (label, detach, trap) in [
        ("unjoined + return", false, false),
        ("detached + return", true, false),
        ("unjoined + trap", false, true),
        ("detached + trap", true, true),
    ] {
        let child = make_child(detach, trap);
        for backend in BackendKind::ALL {
            let grants = vec![
                grant("instantiator", GrantKind::Instantiator),
                grant("child", GrantKind::Module(backend.compile(&child))),
                grant(
                    "budget",
                    GrantKind::BudgetLimits(Limits {
                        mem: cap_mem as u64,
                        ..Limits::default()
                    }),
                ),
                grant("parker", GrantKind::Module(backend.compile(&parker))),
            ];
            let args = [
                handles::pack(0, 1) as i32 as i64,
                handles::pack(1, 1) as i32 as i64,
                handles::pack(2, 1) as i32 as i64,
                handles::pack(3, 1) as i32 as i64,
            ];
            let out = run_on_reserved(
                backend,
                &root,
                grants,
                &args,
                Some(temen_ir::DEFAULT_RESERVED_LOG2),
                |_| {},
            );
            assert_eq!(
                returned_i64(&out),
                cap_mem,
                "{backend:?} ({label}): root sees full budget room immediately after join(child)"
            );
        }
    }
}

/// #1956 — under a run lane cap of 1, a child that joins its own child must step aside for it.
#[test]
fn a_child_joining_its_child_under_a_lane_cap_of_one_steps_aside_on_the_jit() {
    let (bc, jit) = within_a_minute("depth 2 under a lane cap of 1", || {
        let c = module(&nester(false));
        let p = module(&nest_root(2));
        let run_one = |backend: BackendKind| {
            let (g, h) = grants(backend, &c, 1 << 20);
            let args = [h[0] as i64, h[1] as i64, h[2] as i64];
            let out = run_on_reserved(
                backend,
                &p,
                g,
                &args,
                Some(temen_ir::DEFAULT_RESERVED_LOG2),
                |cfg| {
                    cfg.mode = temen_runtime::RunMode::Parallel;
                    cfg.limits.lanes = 1;
                },
            );
            assert!(
                temen_runtime::exit_values(&out.exit).is_some(),
                "{backend:?}: exit={:?} vcpus={} notes={:?}",
                out.exit,
                out.vcpus_spawned,
                out.notes
            );
            returned_i64(&out)
        };
        (
            run_one(BackendKind::Bytecode),
            run_one(BackendKind::Cranelift),
        )
    });
    assert_eq!(bc, 712, "bytecode");
    assert_eq!(jit, 712, "cranelift");
}

/// A detached child (`memory 16`) whose thread spawns a grandchild (the image of func 2, which returns
/// 5, granted it as `"grandchild"`) from the child's `"budget"`, by the record at 17408, and joins it;
/// the child joins the thread, which returns the result plus 100.
fn child_thread_spawns() -> String {
    let grandchild = SpawnRec {
        size_log2: 16,
        ..SpawnRec::default()
    };
    format!(
        r#"memory 16
data 20000 "budget"
data 20016 "grandchild"
export 0 func "grandchild" 2
func (i64) -> (i64) {{
block 0 (v0: i64) {{
  vz = i64.const 0
  vt = thread.spawn 1 vz v0
  vj_st, vj = thread.join vt
  return vj
  }}
}}
func (i64, i64) -> (i64) {{
block 0 (vsp: i64, vi: i64) {{
  vnp = i64.const 20000
  vnl = i64.const 6
  vb = self.resolve vnp vnl
  vgp = i64.const 20016
  vgl = i64.const 10
  vg = self.resolve vgp vgl
  vma = i64.const {module_at}
  i32.store vma vg
  vba = i64.const {budget_at}
  i32.store vba vb
  vrp = i64.const 17408
  vinst = i32.wrap_i64 vi
  vh = call.cap 6 0 (i64) -> (i32) vinst (vrp)
  vj_st, vj = call.cap 6 1 (i32) -> (i64, i64) vinst (vh)
  vk = i64.const 100
  vr = i64.add vj vk
  return vr
  }}
}}
func (i64) -> (i64) {{
block 0 (v0: i64) {{
  v = i64.const 5
  return v
  }}
}}
{rec}"#,
        module_at = 17408 + SpawnRec::MODULE_AT,
        budget_at = 17408 + SpawnRec::BUDGET_AT,
        rec = rec::segment(17408, &grandchild),
    )
}

/// #1956 — a detached child's thread that joins a grandchild gives back its own lanes while it waits.
#[test]
fn a_childs_thread_joining_a_grandchild_gives_back_the_childs_lane_on_the_jit() {
    let (bc, jit) = within_a_minute("a child's thread joining a grandchild", || {
        let c = module(&child_thread_spawns());
        let grandchild = temen_ir::child_image_at(&c, 2).expect("grandchild image");
        let p = module(&parent_granting_by_name("grandchild"));
        let run_one = |backend: BackendKind| {
            let grants = vec![
                grant("instantiator", GrantKind::Instantiator),
                grant("child", GrantKind::Module(backend.compile(&c))),
                grant(
                    "budget",
                    GrantKind::BudgetLimits(Limits {
                        mem: 1 << 20,
                        lanes: 1,
                        ..Limits::default()
                    }),
                ),
                grant(
                    "grandchild",
                    GrantKind::Module(backend.compile(&grandchild)),
                ),
            ];
            let args = [
                handles::pack(0, 1) as i32 as i64,
                handles::pack(1, 1) as i32 as i64,
                handles::pack(2, 1) as i32 as i64,
            ];
            returned_i64(&run_on_reserved(
                backend,
                &p,
                grants,
                &args,
                Some(temen_ir::DEFAULT_RESERVED_LOG2),
                |_| {},
            ))
        };
        (
            run_one(BackendKind::Bytecode),
            run_one(BackendKind::Cranelift),
        )
    });
    assert_eq!(bc, 105, "bytecode");
    assert_eq!(jit, 105, "cranelift");
}

/// A child that spins forever.
const CHILD_SPINS: &str = r#"memory 16
func (i64) -> (i64) {
block 0 (v0: i64) {
  br 1()
}
block 1 () {
  br 1()
  }
}
"#;

/// A child parked forever on a word of its own window nobody notifies.
const CHILD_PARKS: &str = r#"memory 16
func (i64) -> (i64) {
block 0 (v0: i64) {
  br 1()
}
block 1 () {
  va = i64.const 40000
  ve = i32.const 0
  vt = i64.const -1
  vs = i32.atomic.wait va ve vt
  br 1()
  }
}
"#;

/// A child whose thread is parked forever while its main joins the thread.
const CHILD_THREAD_PARKS: &str = r#"memory 16
func (i64) -> (i64) {
block 0 (v0: i64) {
  vz = i64.const 0
  vt = thread.spawn 1 vz vz
  vr_st, vr = thread.join vt
  return vr
  }
}
func (i64, i64) -> (i64) {
block 0 (vsp: i64, varg: i64) {
  br 1()
}
block 1 () {
  va = i64.const 40000
  ve = i32.const 0
  vt = i64.const -1
  vs = i32.atomic.wait va ve vt
  br 1()
  }
}
"#;

/// #2074 — `kill` (op 12) ends a detached child however it is occupied, on both engines.
#[test]
fn kill_ends_a_detached_child_spinning_or_parked() {
    let p = module(&parent_then(
        "vsa = i64.const 20000\n  \
         vse = i32.const 0\n  \
         vst = i64.const 50000000\n  \
         vsl = i32.atomic.wait vsa vse vst\n  \
         vk = call.cap 6 4 (i32) -> (i32) v0 (vh)\n  \
         vs, vv = call.cap 6 1 (i32) -> (i64, i64) v0 (vh)\n  \
         return vs",
    ));
    let fault = temen_ir::trap_code::THREAD_FAULT;
    let children = [
        ("spinning", CHILD_SPINS),
        ("parked", CHILD_PARKS),
        ("thread parked", CHILD_THREAD_PARKS),
    ];
    for backend in BackendKind::ALL {
        for (name, child) in children {
            let (p, c) = (p.clone(), module(child));
            assert_eq!(
                within_a_minute(&format!("{backend:?}, {name}"), move || run_quota(
                    backend,
                    &p,
                    &c,
                    1 << 20
                )),
                fault,
                "{backend:?}, {name}"
            );
        }
    }
}

/// A child that reads its attestation (a host call) and then spins.
const CHILD_CALLS_THEN_SPINS: &str = r#"memory 16
func (i64) -> (i64) {
block 0 (v0: i64) {
  vz = i32.const 0
  vat = call.cap 4294967294 0 () -> (i64) vz ()
  br 1()
}
block 1 () {
  br 1()
  }
}
"#;

/// A child that makes a host call on every iteration of a loop that never ends.
const CHILD_SPINS_CALLING: &str = r#"memory 16
func (i64) -> (i64) {
block 0 (v0: i64) {
  br 1()
}
block 1 () {
  vz = i32.const 0
  vat = call.cap 4294967294 0 () -> (i64) vz ()
  br 1()
  }
}
"#;

/// #2088 — a kill on the JIT survives the child's host calls.
#[test]
fn a_kill_survives_the_childs_host_calls_on_the_jit() {
    let p = module(&parent_then(
        "vk = call.cap 6 4 (i32) -> (i32) v0 (vh)\n  \
         vs, vv = call.cap 6 1 (i32) -> (i64, i64) v0 (vh)\n  \
         return vs",
    ));
    let fault = temen_ir::trap_code::THREAD_FAULT;
    for (name, child) in [
        ("a host call, then a spin", CHILD_CALLS_THEN_SPINS),
        ("a host call every iteration", CHILD_SPINS_CALLING),
    ] {
        let (pb, cb) = (p.clone(), module(child));
        assert_eq!(
            within_a_minute(&format!("bytecode, {name}"), move || run_quota(
                BackendKind::Bytecode,
                &pb,
                &cb,
                1 << 20
            )),
            fault,
            "bytecode, {name}"
        );
        for round in 0..20 {
            let (pj, cj) = (p.clone(), module(child));
            assert_eq!(
                within_a_minute(&format!("cranelift, {name}"), move || run_quota(
                    BackendKind::Cranelift,
                    &pj,
                    &cj,
                    1 << 20
                )),
                fault,
                "cranelift, {name}, round {round}"
            );
        }
    }
}

/// #1978 — a detached child that mints a 64 KiB `SharedRegion` through its own `AddressSpace`,
/// maps it at 65536 of its window, stores 41 and loads it back.
const MINTING_CHILD: &str = r#"memory 17
data 20000 "addrspace"
func (i64) -> (i64) {
block 0 (v0: i64) {
  vnp = i64.const 20000
  vnl = i64.const 9
  vas = self.resolve vnp vnl
  vlen = i64.const 65536
  vrh64 = call.cap 3 4 (i64) -> (i64) vas (vlen)
  vrh = i32.wrap_i64 vrh64
  vwo = i64.const 65536
  vro = i64.const 0
  vprot = i32.const 3
  vm = call.cap 4 0 (i64, i64, i64, i32) -> (i64) vrh (vwo, vro, vlen, vprot)
  vin = i64.const 41
  vz = i64.const 0
  vok = i64.eq vm vz
  br_if vok 1() 2(vm)
}
block 1 () {
  vat = i64.const 65536
  vword = i64.const 41
  i64.store vat vword
  vback = i64.load vat
  return vback
}
block 2 (verr: i64) {
  return verr
  }
}
"#;

fn minting_parent() -> String {
    let child = SpawnRec {
        size_log2: 17,
        ..SpawnRec::default()
    };
    format!(
        r#"memory 17
func (i32, i32, i32) -> (i64) {{
block 0 (v0: i32, v1: i32, v2: i32) {{
  vma = i64.const {module_at}
  i32.store vma v1
  vba = i64.const {budget_at}
  i32.store vba v2
  vrp = i64.const 17408
  vh = call.cap 6 0 (i64) -> (i32) v0 (vrp)
  vj_st, vj = call.cap 6 1 (i32) -> (i64, i64) v0 (vh)
  return vj
  }}
}}
{rec}"#,
        module_at = 17408 + SpawnRec::MODULE_AT,
        budget_at = 17408 + SpawnRec::BUDGET_AT,
        rec = rec::segment(17408, &child),
    )
}

/// #1978 — a detached child maps a region it minted itself on both engines.
#[test]
fn a_detached_child_maps_a_region_it_minted_on_the_jit_as_on_the_interpreter() {
    let parent = module(&minting_parent());
    let child = module(MINTING_CHILD);
    for backend in BackendKind::ALL {
        assert_eq!(
            run_quota(backend, &parent, &child, 1 << 20),
            41,
            "{backend:?}"
        );
    }
}

fn parent_granting(grants: &[(&str, u32)]) -> String {
    const REC: u64 = 17536;
    const GRANTS: u64 = 17664;
    const NAMES: u64 = 17920;
    let seg = |at: u64, bytes: &[u8]| {
        let esc: String = bytes.iter().map(|b| format!("\\x{b:02x}")).collect();
        format!("data {at} \"{esc}\"\n")
    };
    let rec = temen_ir::SpawnRec {
        grants_ptr: GRANTS,
        grants_n: grants.len() as u64,
        ..temen_ir::SpawnRec::default()
    };
    let mut segments = seg(REC, &rec.encode());
    for (i, (name, handle)) in grants.iter().enumerate() {
        let name_at = NAMES + 32 * i as u64;
        let record = [
            (name_at as u32).to_le_bytes(),
            (name.len() as u32).to_le_bytes(),
            handle.to_le_bytes(),
            0u32.to_le_bytes(),
        ]
        .concat();
        segments += &seg(GRANTS + 16 * i as u64, &record);
        segments += &seg(name_at, name.as_bytes());
    }
    format!(
        r#"memory 17
func (i32, i32, i32) -> (i64) {{
block 0 (v0: i32, v1: i32, v2: i32) {{
  vma = i64.const {ma}
  i32.store vma v1
  vba = i64.const {ba}
  i32.store vba v2
  vrp = i64.const {REC}
  vh = call.cap 6 0 (i64) -> (i32) v0 (vrp)
  vz32 = i32.const 0
  vneg = i32.lt_s vh vz32
  br_if vneg 1(vh) 2(v0, vh)
}}
block 1 (ve: i32) {{
  vr = i64.extend_i32_s ve
  return vr
}}
block 2 (vi: i32, vc: i32) {{
  vr_st, vr = call.cap 6 1 (i32) -> (i64, i64) vi (vc)
  return vr
  }}
}}
{segments}"#,
        ma = REC + temen_ir::SpawnRec::MODULE_AT,
        ba = REC + temen_ir::SpawnRec::BUDGET_AT,
    )
}

/// #2219 — empty grants admit a child whose `tick` nothing grants, and unbound refusals record a
/// note naming `tick`, on both engines.
#[test]
fn an_empty_grant_admits_a_child_on_the_jit_as_on_the_interpreter() {
    let c = module(CHILD_IMPORTS_EXIT);
    let empty = temen_ir::GRANT_EMPTY;
    for (glist, want) in [
        (vec![], temen_ir::SpawnRefusal::Unbound.errno()),
        (vec![("tick", empty)], 42),
        (vec![("*", empty)], 42),
        (vec![("ti*", empty)], 42),
    ] {
        let p = module(&parent_granting(&glist));
        for backend in BackendKind::ALL {
            let out = run_with_limits(
                backend,
                &p,
                &c,
                Limits {
                    mem: 1 << 20,
                    ..Limits::default()
                },
            );
            assert_eq!(returned_i64(&out), want, "{backend:?}, {glist:?}");
            let noted = out.notes.iter().any(|n| n.contains("`tick`"));
            assert_eq!(noted, want < 0, "{backend:?} note, {glist:?}");
        }
    }
}
