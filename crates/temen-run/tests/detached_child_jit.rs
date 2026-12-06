//! PROCESS.md §5 / #1287 — **the detached spawn (`instantiate_rec`, op 17) on the native JIT**,
//! differential against the tree-walker. The parent (compiled by Cranelift) spawns a separate-module
//! child DETACHED from a spawn record (`temen_ir::SpawnRec`): the JIT's spawn thunk reads the record,
//! takes the detached-spawn `Budget` quota, builds the child powerbox through
//! `Host::spawn_detached_child` (attests `window_exposed = false`, starter caps over the reservation),
//! compiles the child over a **decoupled window** (its declared 64 KiB committed inside a root-sized lazy
//! reservation), seeds the module's data + the spawn-time argv payload into that window, and runs it on
//! its own OS thread — no carve, no copy-in, no copy-back. The child reads the argv word, `self.attest`s,
//! `vm_map`s past its declared window (committing a tail page of ITS reservation through its own
//! `AddressSpace`), stores/loads on the grown page and returns `word + attest`. Same result as the
//! interpreter's record spawn; an exhausted budget refuses `-EINVAL` on both.

#[path = "support/detached.rs"]
mod detached;

use detached::{
    host, interp_on_reserved, jit_on_reserved, module, nester, parent_room_after_refusal, rec,
    within_a_minute,
};
use temen_interp::{cap_id, run_with_host, Host, MemLayout, Trap, Value};
use temen_ir::{SpawnRec, SpawnRefusal};

/// What a refused spawn answers when its budget cannot pay (#2864).
const NO_ROOM: i64 = SpawnRefusal::Room.errno();
/// What a durable spawner's spawn of a module it cannot freeze answers (#2864).
const NOT_FREEZABLE: i64 = SpawnRefusal::Module.errno();
use temen_jit::JitOutcome;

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
  vat = call.cap 4294967295 4 () -> (i64) vz ()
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
  vh = call.cap 6 17 (i64) -> (i32) v0 (vrp)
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

fn run_jit(parent: &temen_ir::Module, child: &temen_ir::Module, quota: u64) -> i64 {
    match jit_outcome(parent, host(child, quota)) {
        JitOutcome::Returned(ref v) => v.first().copied().unwrap_or(-1),
        ref o => panic!("jit ended abnormally: {o:?}"),
    }
}

/// Run `parent` on the JIT over `(host, handles)`, with no fuel armed for the root.
fn jit_outcome(parent: &temen_ir::Module, (mut host, h): (Host, [i32; 3])) -> JitOutcome {
    jit_on(parent, &mut host, h)
}

/// [`jit_outcome`] over a host the caller keeps.
fn jit_on(parent: &temen_ir::Module, host: &mut Host, h: [i32; 3]) -> JitOutcome {
    jit_on_reserved(parent, host, h, temen_ir::DEFAULT_RESERVED_LOG2)
}

fn run_interp(parent: &temen_ir::Module, child: &temen_ir::Module, quota: u64) -> i64 {
    match interp_result(parent, host(child, quota))
        .expect("interp run")
        .first()
    {
        Some(Value::I64(x)) => *x,
        other => panic!("unexpected interp result {other:?}"),
    }
}

/// Run `parent` on the tree-walker over `(host, handles)`.
fn interp_result(
    parent: &temen_ir::Module,
    (mut host, h): (Host, [i32; 3]),
) -> Result<Vec<Value>, Trap> {
    interp_on(parent, &mut host, h)
}

/// [`interp_result`] over a host the caller keeps.
fn interp_on(parent: &temen_ir::Module, host: &mut Host, h: [i32; 3]) -> Result<Vec<Value>, Trap> {
    interp_on_reserved(parent, host, h, temen_ir::DEFAULT_RESERVED_LOG2)
}

#[test]
fn a_detached_child_on_the_jit_matches_the_interpreter() {
    let p = module(&parent(true));
    let c = module(CHILD);
    let want = ARGV_WORD + 1; // argv landed; attest = 1 (tier 1, window_exposed = false)
                              // The budget holds the child's window and the 16 KiB it grows (#1909: growth spends it too).
    let quota = (1 << 16) + (1 << 14);
    assert_eq!(run_interp(&p, &c, quota), want, "interpreter oracle");
    let cache = temen_run::JitCodeCache::new();
    let (mut host, h) = host(&c, quota);
    let args = [h[0] as i64, h[1] as i64, h[2] as i64];
    let opts = temen_run::JitCapOpts {
        reserved_log2: temen_ir::DEFAULT_RESERVED_LOG2,
        code_cache: Some(cache.clone()),
        ..temen_run::JitCapOpts::default()
    };
    let (jo, _) = temen_run::jit_cap_run_opts(
        &p,
        0,
        &args,
        &temen_interp::MemLayout::image(Vec::new()),
        &mut host,
        opts,
    )
    .expect("jit run");
    let got = match jo {
        JitOutcome::Returned(ref v) => v.first().copied().unwrap_or(-1),
        ref o => panic!("jit ended abnormally: {o:?}"),
    };
    assert_eq!(got, want, "the JIT-hosted detached child");
    assert!(
        cache.compiled() >= 2,
        "both parent and child were JIT-compiled (not served by the interpreter), got {}",
        cache.compiled()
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
  vr = call.cap 14 1 (i64) -> (i64) vb (vf)
  return vr
  }
}
"#;

/// #1944 — the budget that pays for a detached child's window is the child's `"budget"`, on the JIT
/// as on the interpreter: the child reads its room with its own window already charged.
#[test]
fn a_detached_child_on_the_jit_holds_the_budget_that_paid_for_it() {
    let p = module(&parent(true));
    let c = module(CHILD_READS_ITS_BUDGET);
    let want = (1 << 20) - (1 << 16);
    assert_eq!(run_interp(&p, &c, 1 << 20), want, "interpreter oracle");
    assert_eq!(run_jit(&p, &c, 1 << 20), want, "the JIT");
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

/// [`host`] whose `Budget` is a node split from the granted one with a `fuel` ceiling.
fn fuel_host(child: &temen_ir::Module, fuel: i64) -> (Host, [i32; 3]) {
    let (mut host, mut h) = host(child, 1 << 20);
    h[2] = host
        .cap_call(cap_id::BUDGET, 0, h[2], &[fuel, -1, -1], 1, None)
        .expect("split")[0] as i32;
    (host, h)
}

/// #1944 slice 3, #1705, #2066 — a detached child burns the fuel of the budget that paid for it, on
/// the JIT as on the interpreter, though the JIT's root runs with no fuel armed at all: a ceiling the
/// child loops past ends it, and the parent's join answers `OUT_OF_FUEL` while the parent runs on,
/// unmetered as its root is; a ceiling with room lets the child finish.
#[test]
fn a_detached_childs_budget_bounds_its_fuel_under_an_unmetered_jit_root() {
    let p = module(&parent_then(JOIN_BOTH));
    let c = module(CHILD_LOOPS);
    for (fuel, want) in [(2000, 7), (500, temen_ir::trap_code::OUT_OF_FUEL * 1000)] {
        assert_eq!(
            interp_result(&p, fuel_host(&c, fuel)),
            Ok(vec![Value::I64(want)]),
            "interpreter, ceiling {fuel}"
        );
        assert_eq!(
            jit_outcome(&p, fuel_host(&c, fuel)),
            JitOutcome::Returned(vec![want]),
            "the JIT, ceiling {fuel}"
        );
    }
}

/// #2066 — the join that answers a child's `OUT_OF_FUEL` reaps it, on the JIT as on the
/// interpreter: joining it again is a spent handle, which answers `-EBADF` (#2667).
#[test]
fn a_join_reaps_a_child_that_ran_out_of_fuel_on_the_jit() {
    let join_join = module(&parent_then(
        "vs, vv = call.cap 6 1 (i32) -> (i64, i64) v0 (vh)\n  \
         vs2, vv2 = call.cap 6 1 (i32) -> (i64, i64) v0 (vh)\n  \
         return vs2",
    ));
    let c = module(CHILD_LOOPS);
    let spent = temen_ir::errno::EBADF;
    assert_eq!(
        interp_result(&join_join, fuel_host(&c, 500)),
        Ok(vec![Value::I64(spent)])
    );
    assert_eq!(
        jit_outcome(&join_join, fuel_host(&c, 500)),
        JitOutcome::Returned(vec![spent])
    );
}

/// `v0` Instantiator, `v1` the child `Module`, `v2` the `Budget`: spawn the child detached from the
/// record at 17408 (window 2^16, no payload), join it, then spawn and join it again from the same
/// record, returning the two results' sum. A refused second spawn traps its join (a negative handle).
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
  vh = call.cap 6 17 (i64) -> (i32) v0 (vrp)
  vj_st, vj = call.cap 6 1 (i32) -> (i64, i64) v0 (vh)
  vh2 = call.cap 6 17 (i64) -> (i32) v0 (vrp)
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

/// [`host`] whose `Budget` funds `spawn` live children (1 MiB of window).
fn spawn_host(child: &temen_ir::Module, spawn: i64) -> (Host, [i32; 3]) {
    let (mut host, mut h) = host(child, 1 << 20);
    h[2] = host.grant_budget(-1, 1 << 20, spawn);
    (host, h)
}

/// #1944 slice 3 — a detached child is one `spawn` of the budget that pays for it while it lives, on
/// the JIT as on the interpreter: a spawn-0 budget funds no child, and a one-child budget funds a
/// second once the first is joined (the JIT hands the child back through its lease hook).
#[test]
fn a_detached_child_is_one_spawn_of_its_budget_on_the_jit() {
    let c = module(CHILD_LOOPS);
    let refused = module(&parent(false));
    assert_eq!(
        interp_result(&refused, spawn_host(&c, 0)),
        Ok(vec![Value::I64(NO_ROOM)]),
        "interpreter, a spawn-0 budget"
    );
    assert_eq!(
        jit_outcome(&refused, spawn_host(&c, 0)),
        JitOutcome::Returned(vec![NO_ROOM]),
        "the JIT, a spawn-0 budget"
    );
    let twice = module(&spawn_join_spawn());
    assert_eq!(
        interp_result(&twice, spawn_host(&c, 1)),
        Ok(vec![Value::I64(14)]),
        "interpreter, a one-child budget in turn"
    );
    assert_eq!(
        jit_outcome(&twice, spawn_host(&c, 1)),
        JitOutcome::Returned(vec![14]),
        "the JIT, a one-child budget in turn"
    );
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
  vh = call.cap 6 17 (i64) -> (i32) v0 (vrp)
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

/// [`spawn_join`], granting the child what the host named `name`, under that name: the root resolves
/// it and hands it on in the spawn record's grant list (one grant record, at 17664).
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
  vh = call.cap 6 17 (i64) -> (i32) v0 (vrp)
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
/// the JIT as on the interpreter: a child whose ceiling is one vCPU fills it itself, so its first
/// `thread.spawn` traps (its parent's join answers `THREAD_FAULT`), and one whose ceiling is two runs
/// a thread, joins it and runs another in its place (`Done::publish` hands the first one's charge
/// back).
#[test]
fn a_detached_childs_threads_are_capped_by_its_budget_on_the_jit() {
    let p = module(&spawn_join());
    let c = module(CHILD_SPAWNS_THREADS_IN_TURN);
    let fault = temen_ir::trap_code::THREAD_FAULT * 1000;
    for (spawn, want_interp, want_jit) in [
        (
            1,
            Ok(vec![Value::I64(fault)]),
            JitOutcome::Returned(vec![fault]),
        ),
        (2, Ok(vec![Value::I64(32)]), JitOutcome::Returned(vec![32])),
    ] {
        assert_eq!(
            interp_result(&p, spawn_host(&c, spawn)),
            want_interp,
            "interpreter, a {spawn}-vCPU budget"
        );
        assert_eq!(
            jit_outcome(&p, spawn_host(&c, spawn)),
            want_jit,
            "the JIT, a {spawn}-vCPU budget"
        );
    }
}

/// A detached child (`memory 16`) importing `exit`, which no grant binds.
const CHILD_IMPORTS_EXIT: &str = r#"memory 16
import 0 "exit" (i32) -> ()
func (i64) -> (i64) {
block 0 (v0: i64) {
  vr = i64.const 42
  return vr
  }
}
"#;

/// #1975 — a spawn refused after its admission charges nothing. The child's imports are bound after
/// the budget's take, and an unbound one refuses the spawn `-EINVAL`: the refusal hands the take
/// back, so the budget keeps all its room, on the JIT as on the interpreter.
#[test]
fn a_detached_spawn_refused_for_an_unbound_import_charges_nothing() {
    let p = module(&parent_room_after_refusal(0, 0));
    let c = module(CHILD_IMPORTS_EXIT);
    assert_eq!(run_interp(&p, &c, 1 << 20), 1 << 20, "interpreter oracle");
    assert_eq!(run_jit(&p, &c, 1 << 20), 1 << 20, "the JIT");
}

/// #1975 — on the JIT the builder reads the grant records after the budget's take, so a record out
/// of the window traps there: the trap hands the take back too. (The interpreter reads them before
/// its admission and traps the same way, having charged nothing.)
#[test]
fn a_detached_spawn_trapping_on_its_grant_records_charges_nothing() {
    let p = module(&parent_room_after_refusal(1 << 40, 1));
    let c = module(CHILD);
    let (mut host, h) = host(&c, 1 << 20);
    let args = [h[0] as i64, h[1] as i64, h[2] as i64];
    let (jo, _) = temen_run::jit_cap_run(
        &p,
        0,
        &args,
        &temen_interp::MemLayout::image(Vec::new()),
        temen_ir::DEFAULT_RESERVED_LOG2,
        0,
        &mut host,
        None,
    )
    .expect("jit run");
    assert!(
        matches!(jo, JitOutcome::Trapped(_)),
        "the record out of the window traps: {jo:?}"
    );
    let room = host
        .cap_call(cap_id::BUDGET, 1, h[2], &[1], 1, None)
        .expect("read")[0];
    assert_eq!(room, 1 << 20, "the trap handed the window back");
}

#[test]
fn an_exhausted_minter_refuses_probeably_on_both_backends() {
    let p = module(&parent(false));
    let c = module(CHILD);
    assert_eq!(run_interp(&p, &c, (1 << 16) - 1), NO_ROOM);
    assert_eq!(run_jit(&p, &c, (1 << 16) - 1), NO_ROOM);
}

/// #2268 — a detached spawn's admission reserves its child's mappings — its domain's, its first
/// #2268 / #3187 Decision 7 — guest-visible `Budget.split` has 3 dimensions (`fuel`, `mem`,
/// `tasks`) plus D66 `lanes` on `temen-runtime`, with `maps` moved to the internal process-wide
/// `HostMemCaps` cap (`RuntimeConfig.max_mappings`). A 6-arg `split` still parses cleanly on the
/// JIT without trapping (ignoring the retired 6th `maps` arg), while the legacy interpreter oracle
/// keeps its pre-Decision-7 behavior until Stage 3c-B retires `temen-interp`'s duplicate runtime.
#[test]
fn a_detached_spawn_reserves_its_mappings_on_both_backends() {
    let c = module(CHILD);
    let lease = temen_interp::MAPS_PER_DOMAIN
        + temen_interp::MAPS_PER_VCPU
        + (temen_ir::window_runs_bound(&c.data, false) - temen_ir::WINDOW_RUNS);
    let parent = |maps: u64| {
        module(&format!(
            r#"memory 17
func (i32, i32, i32) -> (i64) {{
block 0 (v0: i32, v1: i32, v2: i32) {{
  vall = i64.const -1
  vmaps = i64.const {maps}
  vsub = call.cap 14 0 (i64, i64, i64, i64, i64, i64) -> (i32) v2 (vall, vall, vall, vall, vall, vmaps)
  vma = i64.const {module_at}
  i32.store vma v1
  vba = i64.const {budget_at}
  i32.store vba vsub
  vrp = i64.const 17408
  vs = call.cap 6 17 (i64) -> (i32) v0 (vrp)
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
        ))
    };
    let short = parent(lease - 1);
    assert_eq!(
        run_interp(&short, &c, 1 << 16),
        NO_ROOM,
        "interp: one short"
    );
    let enough = parent(lease);
    let (i, j) = (
        run_interp(&enough, &c, 1 << 16),
        run_jit(&enough, &c, 1 << 16),
    );
    assert!(i >= 0, "interp admits it: {i}");
    assert_eq!(i, j, "the JIT admits it under the same handle");
}

/// #2268 / #3187 Decision 7 — a detached child's `AddressSpace.protect` is bounded by the
/// process-wide `HostMemCaps` mappings ceiling on `temen-runtime` (`RuntimeConfig.max_mappings`
/// via `Host::set_grant`), returning `-ENOMEM` once the split exceeds the cap.
#[test]
fn a_detached_childs_window_is_charged_past_its_lease_on_both_backends() {
    // Two pages well clear of each other and of the NULL guard: each RO split adds 2 runs.
    let c = module(
        r#"data ro 196608 "\xab"
memory 18
func (i64, i64) -> (i64) {
block 0 (vi: i64, vs: i64) {
  vh = i32.wrap_i64 vs
  vp = call.cap 5 3 () -> (i64) vh ()
  vr = i32.const 1
  va = i64.const 65536
  vq1 = call.cap 5 2 (i64, i64, i32) -> (i64) vh (va, vp, vr)
  vb = i64.const 131072
  vq2 = call.cap 5 2 (i64, i64, i32) -> (i64) vh (vb, vp, vr)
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
  vh = call.cap 6 17 (i64) -> (i32) v0 (vrp)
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
    let base_overhead = (temen_interp::MAPS_PER_DOMAIN + temen_interp::MAPS_PER_VCPU) as i64;
    // Root's initial window holds 2 runs in `HostMemCaps`, and `max_mappings = (maps - base_overhead) + WINDOW_RUNS`:
    // - `base_overhead + 1` => `max_mappings = 4` (2 runs free): first protect (+2) fits (0), second (+2) => -ENOMEM.
    // - `base_overhead + 3` => `max_mappings = 6` (4 runs free): both protects (+4) fit => 0.
    let (mut h_tight, hs_tight) = host(&c, 1 << 18);
    h_tight.set_grant(-1, -1, -1, base_overhead + 1);
    assert_eq!(
        jit_on(&p, &mut h_tight, hs_tight),
        JitOutcome::Returned(vec![ENOMEM]),
        "jit: first split fits (0), second refused -ENOMEM under HostMemCaps"
    );
    let (mut h_room, hs_room) = host(&c, 1 << 18);
    h_room.set_grant(-1, -1, -1, base_overhead + 3);
    assert_eq!(
        jit_on(&p, &mut h_room, hs_room),
        JitOutcome::Returned(vec![0]),
        "jit: both splits fit under HostMemCaps"
    );
}

/// A parent that only spawns from its record at 17408 (window 2^16, nothing else) and returns the
/// spawn's result. Its only window writes are the record's two handles, above the durable control
/// words, so it runs unchanged under a **durable** host.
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
  vs = call.cap 6 17 (i64) -> (i32) v0 (vrp)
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

/// #1412 / #1501 — **a durable detached spawn of an un-attested module declines identically on the
/// interpreter and the native JIT.**
///
/// INVARIANTS #9 has no transition state: the tree-walk interpreter defines guest-observable semantics
/// and the other engines match it or decline to it. Since #1361 step 4 a durable domain *does* spawn
/// detached children — when it holds freeze authority over its detached progeny (#1440) and the module
/// is attested freezable (#1501) — and its freeze captures them (`temen`'s `durable_detached_jit.rs`).
/// This pins the refusal half across the third engine: an **un-attested** module is refused on both,
/// probeably (`-ENOEXEC`, #2864), charging nothing. (The admission half, on the oracle and the resumable engine,
/// is `temen-interp`'s `durable_detached_parity.rs`.)
#[test]
fn a_durable_detached_spawn_of_an_unattested_module_declines_the_same_way_on_both_backends() {
    let p = module(&spawn_only_parent());
    let c = module(CHILD);

    // Native JIT tier, through the embedder's path (`jit_cap_run`, which installs the grant hooks): the
    // same `-ENOEXEC`, from the same rule — `mod_durable_ok` — before the budget is charged.
    {
        let (mut host, h) = host(&c, 1 << 16);
        host.set_durable(true);
        let args = [h[0] as i64, h[1] as i64, h[2] as i64];
        let (jo, _) = temen_run::jit_cap_run(
            &p,
            0,
            &args,
            &MemLayout::image(Vec::new()),
            temen_ir::DEFAULT_RESERVED_LOG2,
            0,
            &mut host,
            None,
        )
        .expect("jit run");
        let r = match jo {
            JitOutcome::Returned(ref v) => v.first().copied().unwrap_or(-1),
            ref o => panic!("jit ended abnormally: {o:?}"),
        };
        assert_eq!(r, NOT_FREEZABLE, "native jit: ENOEXEC, not a trap");
        assert!(
            host.budget_mem_take(h[2], 1 << 16),
            "native jit: the refusal charged the budget nothing"
        );
    }

    // Interpreter tier: the same answer, byte for byte, matching the native thunk above — and it is a
    // *value*, so the run completes and the guest could have handled it.
    {
        let (mut host, h) = host(&c, 1 << 16);
        host.set_durable(true);
        let mut fuel = 50_000_000u64;
        let r = run_with_host(
            &p,
            0,
            &[Value::I32(h[0]), Value::I32(h[1]), Value::I32(h[2])],
            &mut fuel,
            &mut host,
        )
        .expect("interp run: the refusal is a value, so the run still completes");
        let slot = match r.first() {
            Some(Value::I64(x)) => *x,
            other => panic!("unexpected interp result {other:?}"),
        };
        assert_eq!(
            slot, NOT_FREEZABLE,
            "interp must give the native JIT's answer for the same module (INVARIANTS #9): \
             -ENOEXEC, not an admission"
        );
        // And, like the native thunk, it charges nothing — the gate sits before the quota take, so the
        // guest keeps the budget for something it *is* allowed to do.
        assert!(
            host.budget_mem_take(h[2], 1 << 16),
            "interp: the refusal charged the budget nothing, exactly as the native thunk's does"
        );
    }
}

/// A spawn record's **pre-mapped region** on the native JIT, differential against the tree-walker:
/// the parent mints a 64 KiB `SharedRegion`, maps it at 65536 in its own window, stores the word 41
/// at region byte 0 and spawns the child detached with the region pre-mapped at 65536 of ITS window.
/// The child reads the word through the alias, writes `2 × 41` at region byte 8 and returns
/// `41 + 1`; the parent joins and reads the child's word back through its own mapping:
/// `1000 × 42 + 82`. On the JIT both mappings are real `MAP_SHARED` views of one memfd/section
/// (`Host::apply_premap` over the child's `MprotectWindow`, before its first instruction); on the
/// interpreter they are `PageProt::Backed` aliases — same bytes, same result.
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

/// `v0` Instantiator, `v1` AddressSpace, `v2` the child `Module`, `v3` the `Budget`; the spawn record
/// at 17408 names the region and `off`, the child-window offset it is pre-mapped at (`65536`
/// round-trips; `1 << 17` overruns the child's window and refuses `-EINVAL`, which the non-joining
/// form returns). `hand_off` unmaps the parent's own view after filling the region and before the
/// spawn (#1707), so the parent returns only the child's result.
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
  vrh64 = call.cap 5 5 (i64) -> (i64) v1 (vlen)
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
  vc = call.cap 6 17 (i64) -> (i32) v0 (vrp)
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

/// The pre-map parent's powerbox: the four handles, plus the OS shared-memory region factory the JIT's
/// real `MAP_SHARED` aliasing needs (a software `VecBacking` cannot be `mmap`ed).
fn premap_host(child: &temen_ir::Module) -> (Host, [i32; 4]) {
    let mut host = Host::new();
    host.set_region_factory(temen_run::new_shared_region);
    let inst = host.grant_instantiator();
    let aspace = host.grant_address_space(0, 1u64 << 17);
    let modh = host.grant_module(child);
    let budget = host.grant_budget(-1, 1i64 << 17, -1);
    (host, [inst, aspace, modh, budget])
}

fn run_premap_jit(parent: &temen_ir::Module, child: &temen_ir::Module) -> i64 {
    let (mut host, h) = premap_host(child);
    let args = [h[0] as i64, h[1] as i64, h[2] as i64, h[3] as i64];
    let (jo, _) = temen_run::jit_cap_run(
        parent,
        0,
        &args,
        &temen_interp::MemLayout::image(Vec::new()),
        temen_ir::DEFAULT_RESERVED_LOG2,
        0,
        &mut host,
        None,
    )
    .expect("jit run");
    match jo {
        JitOutcome::Returned(ref v) => v.first().copied().unwrap_or(-1),
        ref o => panic!("jit ended abnormally: {o:?}"),
    }
}

fn run_premap_interp(parent: &temen_ir::Module, child: &temen_ir::Module) -> i64 {
    let (mut host, h) = premap_host(child);
    let mut fuel = 50_000_000u64;
    let r = run_with_host(
        parent,
        0,
        &[
            Value::I32(h[0]),
            Value::I32(h[1]),
            Value::I32(h[2]),
            Value::I32(h[3]),
        ],
        &mut fuel,
        &mut host,
    )
    .expect("interp run");
    match r.first() {
        Some(Value::I64(x)) => *x,
        other => panic!("unexpected interp result {other:?}"),
    }
}

#[test]
fn a_pre_mapped_region_round_trips_bulk_data_on_the_jit_as_on_the_interpreter() {
    let parent = module(&premap_parent(65536, true, false));
    let child = module(PREMAP_CHILD);
    let interp = run_premap_interp(&parent, &child);
    assert_eq!(interp, 42_082, "the oracle's round trip");
    assert_eq!(
        run_premap_jit(&parent, &child),
        interp,
        "the JIT matches the oracle"
    );
}

/// #1707 — fill a region, unmap your own view of it, hand it on: the child reads what was written.
/// The JIT's `unmap` used to zero the region through the parent's view, so the child read 0.
#[test]
fn a_region_handed_off_after_its_parent_unmaps_it_keeps_its_bytes() {
    let parent = module(&premap_parent(65536, true, true));
    let child = module(PREMAP_CHILD);
    let interp = run_premap_interp(&parent, &child);
    assert_eq!(interp, 42, "the child reads the parent's 41");
    assert_eq!(
        run_premap_jit(&parent, &child),
        interp,
        "the JIT matches the oracle"
    );
}

#[test]
fn a_pre_map_overrunning_the_child_window_refuses_probeably_on_both_backends() {
    let parent = module(&premap_parent(1 << 17, false, false));
    let child = module(PREMAP_CHILD);
    assert_eq!(run_premap_interp(&parent, &child), -22);
    assert_eq!(
        run_premap_jit(&parent, &child),
        -22,
        "EINVAL, not a trap, on the JIT too"
    );
}

/// `v0` Instantiator, `v1` the [`nester`] module, `v2` the `Budget`: spawn it detached from the record
/// at 17408 with depth `d` as its payload and itself granted as `"nester"`, join it, and return its
/// result.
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
  vh = call.cap 6 17 (i64) -> (i32) v0 (vrp)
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

/// The `mem` room left along `budget`'s chain (Budget op 1, field 1).
fn mem_room(host: &mut Host, budget: i32) -> i64 {
    host.cap_call(cap_id::BUDGET, 1, budget, &[1], 1, None)
        .expect("read")[0]
}

/// #1956 — a detached child spawns and joins detached children of its own on the JIT, as on the
/// interpreter, at every depth: each level has a nursery of its own, which spawns through the
/// child's own powerbox and pays from its own budget.
#[test]
fn detached_children_nest_three_deep_on_the_jit_as_on_the_interpreter() {
    let c = module(&nester(false));
    for (d, want) in [(0, 7), (1, 71), (2, 712), (3, 7123)] {
        let p = module(&nest_root(d));
        assert_eq!(run_interp(&p, &c, 1 << 20), want, "interpreter, depth {d}");
        assert_eq!(run_jit(&p, &c, 1 << 20), want, "the JIT, depth {d}");
    }
}

/// #1956, #3240 — an unjoined grandchild ends with its parent (strict structured lifetimes,
/// INVARIANTS #6) and hands its window back to the child's budget, on the JIT as on the
/// interpreter, so every byte of the run's budget is free again after the run.
#[test]
fn an_unjoined_grandchild_ends_with_its_parent_and_hands_its_window_back_on_the_jit() {
    let c = module(&nester(true));
    let p = module(&nest_root(1));
    let (mut host, h) = host(&c, 1 << 20);
    assert_eq!(
        interp_on(&p, &mut host, h),
        Ok(vec![Value::I64(5)]),
        "interpreter"
    );
    assert_eq!(
        mem_room(&mut host, h[2]),
        1 << 20,
        "interpreter: all returned"
    );
    let (mut host, h) = self::host(&c, 1 << 20);
    assert_eq!(
        jit_on(&p, &mut host, h),
        JitOutcome::Returned(vec![5]),
        "the JIT"
    );
    assert_eq!(mem_room(&mut host, h[2]), 1 << 20, "the JIT: all returned");
}

/// #3240 — strict structured lifetimes: when a child ends (normal return OR own trap) after
/// spawning a grandchild that would otherwise stay parked forever (both unjoined and explicitly
/// `detach`ed via op 10), the grandchild is torn down immediately with its parent — BEFORE the
/// root's `join(child)` returns — so the root itself observes the full budget `mem` room
/// reclaimed while still running, on both `temen-interp` and `temen-runtime` (Cranelift JIT).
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
  vh = call.cap 6 17 (i64) -> (i32) v0 (vrp)
  vj_st, vj = call.cap 6 1 (i32) -> (i64, i64) v0 (vh)
  vf = i64.const 1
  vroom = call.cap 14 1 (i64) -> (i64) v2 (vf)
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
            "  vd = call.cap 6 10 (i32) -> (i32) vinst (vg)\n"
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
  vg = call.cap 6 17 (i64) -> (i32) vinst (vrec)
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
        let setup = || {
            let mut h = Host::new();
            let inst = h.grant_instantiator();
            let mc = h.grant_module(&child);
            let bud = h.grant_budget(-1, cap_mem, -1);
            let mp = h.grant_module(&parker);
            (h, [inst, mc, bud, mp])
        };
        let (mut ih, ia) = setup();
        let mut fuel = u64::MAX;
        let iargs: Vec<Value> = ia.iter().map(|&x| Value::I32(x)).collect();
        let ires = run_with_host(&root, 0, &iargs, &mut fuel, &mut ih).expect("interp");
        assert_eq!(
            ires,
            vec![Value::I64(cap_mem)],
            "interp ({label}): root sees full budget room immediately after join(child)"
        );

        let (mut jh, ja) = setup();
        let jargs: Vec<i64> = ja.iter().map(|&x| i64::from(x)).collect();
        let (jo, _) = temen_run::jit_cap_run(
            &root,
            0,
            &jargs,
            &temen_interp::MemLayout::image(Vec::new()),
            temen_ir::DEFAULT_RESERVED_LOG2,
            0,
            &mut jh,
            None,
        )
        .expect("jit");
        assert_eq!(
            jo,
            JitOutcome::Returned(vec![cap_mem]),
            "jit ({label}): root sees full budget room immediately after join(child)"
        );
    }
}

/// #1956 — under a run lane cap of 1, a child that joins its own child must step aside for it, on
/// the JIT as on the interpreter. The child runs as a task on the JIT's executor, so its `join`
/// parks the task (handing its worker and its lanes back) rather than blocking the worker, and the
/// grandchild, gated on every lane up to the root's, runs in its place.
#[test]
fn a_child_joining_its_child_under_a_lane_cap_of_one_steps_aside_on_the_jit() {
    let (interp, jit) = within_a_minute("depth 2 under a lane cap of 1", || {
        let c = module(&nester(false));
        let p = module(&nest_root(2));
        let capped = || {
            let (mut host, h) = host(&c, 1 << 20);
            host.set_lane_cap(1);
            (host, h)
        };
        (interp_result(&p, capped()), jit_outcome(&p, capped()))
    });
    assert_eq!(interp, Ok(vec![Value::I64(712)]), "interpreter");
    assert_eq!(jit, JitOutcome::Returned(vec![712]), "the JIT");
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
  vh = call.cap 6 17 (i64) -> (i32) vinst (vrp)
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

/// #1956 — a detached child's thread that joins a grandchild gives back its own lanes while it waits,
/// on the JIT as on the interpreter: the child's budget holds one lane, which the thread runs in and
/// the grandchild needs too.
#[test]
fn a_childs_thread_joining_a_grandchild_gives_back_the_childs_lane_on_the_jit() {
    let (interp, jit) = within_a_minute("a child's thread joining a grandchild", || {
        let c = module(&child_thread_spawns());
        let grandchild = temen_ir::child_image_at(&c, 2).expect("grandchild image");
        let p = module(&parent_granting_by_name("grandchild"));
        // The run's budget, narrowed to a node with one lane: the child's lane. The host names the
        // grandchild's image as the child program exports it, and the root grants it on.
        let one_lane = || {
            let (mut host, mut h) = host(&c, 1 << 20);
            let g = host.grant_module(&grandchild);
            host.register_cap_name("grandchild", g);
            h[2] = host
                .cap_call(cap_id::BUDGET, 0, h[2], &[-1, 1 << 20, -1, -1, 1], 1, None)
                .expect("split")[0] as i32;
            (host, h)
        };
        (interp_result(&p, one_lane()), jit_outcome(&p, one_lane()))
    });
    assert_eq!(interp, Ok(vec![Value::I64(105)]), "interpreter");
    assert_eq!(jit, JitOutcome::Returned(vec![105]), "the JIT");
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

/// #2074 — `kill` (op 12) ends a detached child however it is occupied, on the JIT as on the
/// interpreter: spinning, parked on a word of its own window, or with its thread parked while its main
/// joins it. The parent sleeps 50 ms so the child is spinning or parked first, kills it, and joins it:
/// each join answers `THREAD_FAULT` (#2066). A kill that only flags a parked child leaves the join
/// hanging (or, on the interpreter with nothing else alive, ends the run as a deadlock), so neither
/// stands in for it.
#[test]
fn kill_ends_a_detached_child_spinning_or_parked() {
    let p = module(&parent_then(
        "vsa = i64.const 20000\n  \
         vse = i32.const 0\n  \
         vst = i64.const 50000000\n  \
         vsl = i32.atomic.wait vsa vse vst\n  \
         vk = call.cap 6 12 (i32) -> (i32) v0 (vh)\n  \
         vs, vv = call.cap 6 1 (i32) -> (i64, i64) v0 (vh)\n  \
         return vs",
    ));
    let fault = temen_ir::trap_code::THREAD_FAULT;
    let children = [
        ("spinning", CHILD_SPINS),
        ("parked", CHILD_PARKS),
        ("thread parked", CHILD_THREAD_PARKS),
    ];
    for (name, child) in children {
        let (p, c) = (p.clone(), module(child));
        assert_eq!(
            within_a_minute(&format!("interpreter, {name}"), move || interp_result(
                &p,
                host(&c, 1 << 20)
            )),
            Ok(vec![Value::I64(fault)]),
            "interpreter, {name}"
        );
    }
    for (name, child) in children {
        let (p, c) = (p.clone(), module(child));
        assert_eq!(
            within_a_minute(&format!("the JIT, {name}"), move || jit_outcome(
                &p,
                host(&c, 1 << 20)
            )),
            JitOutcome::Returned(vec![fault]),
            "the JIT, {name}"
        );
    }
}

/// A child that reads its attestation (a host call) and then spins.
const CHILD_CALLS_THEN_SPINS: &str = r#"memory 16
func (i64) -> (i64) {
block 0 (v0: i64) {
  vz = i32.const 0
  vat = call.cap 4294967295 4 () -> (i64) vz ()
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
  vat = call.cap 4294967295 4 () -> (i64) vz ()
  br 1()
  }
}
"#;

/// #2088 — a kill on the JIT survives the child's host calls: each successful `call.cap` used to
/// reset the trap cell, which erased a kill that landed during (or before) one, so the child ran on
/// and its parent's join hung (#2499 made the cell write-once). The parent kills each child as soon
/// as it is spawned; both joins answer `THREAD_FAULT`, as on the interpreter.
#[test]
fn a_kill_survives_the_childs_host_calls_on_the_jit() {
    let p = module(&parent_then(
        "vk = call.cap 6 12 (i32) -> (i32) v0 (vh)\n  \
         vs, vv = call.cap 6 1 (i32) -> (i64, i64) v0 (vh)\n  \
         return vs",
    ));
    let fault = temen_ir::trap_code::THREAD_FAULT;
    for (name, child) in [
        ("a host call, then a spin", CHILD_CALLS_THEN_SPINS),
        ("a host call every iteration", CHILD_SPINS_CALLING),
    ] {
        let (pi, ci) = (p.clone(), module(child));
        assert_eq!(
            within_a_minute(&format!("interpreter, {name}"), move || interp_result(
                &pi,
                host(&ci, 1 << 20)
            )),
            Ok(vec![Value::I64(fault)]),
            "interpreter, {name}"
        );
        for round in 0..20 {
            let (pj, cj) = (p.clone(), module(child));
            assert_eq!(
                within_a_minute(&format!("the JIT, {name}"), move || jit_outcome(
                    &pj,
                    host(&cj, 1 << 20)
                )),
                JitOutcome::Returned(vec![fault]),
                "the JIT, {name}, round {round}"
            );
        }
    }
}

/// #1978 — a detached child that mints a 64 KiB `SharedRegion` through its own `AddressSpace`
/// (resolved by name), maps it at 65536 of its window, stores 41 through the mapping and loads it
/// back: it returns the map's status plus the word (41 when both work).
const MINTING_CHILD: &str = r#"memory 17
data 20000 "addrspace"
func (i64) -> (i64) {
block 0 (v0: i64) {
  vnp = i64.const 20000
  vnl = i64.const 9
  vas = self.resolve vnp vnl
  vlen = i64.const 65536
  vrh64 = call.cap 5 5 (i64) -> (i64) vas (vlen)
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

/// `v0` Instantiator, `v1` the [`MINTING_CHILD`] module, `v2` the `Budget`: spawn it detached from the
/// record at 17408, with a window of `2^17`, join it, and return its result.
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
  vh = call.cap 6 17 (i64) -> (i32) v0 (vrp)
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

/// #1978 — a detached child maps a region it minted itself on the JIT, as on the interpreter. Its
/// host inherits the embedder's OS shared-memory region factory (`Host::child_host`); before, it
/// minted a software `VecBacking` the JIT cannot `mmap`, and the map answered `-EINVAL`.
#[test]
fn a_detached_child_maps_a_region_it_minted_on_the_jit_as_on_the_interpreter() {
    let parent = module(&minting_parent());
    let child = module(MINTING_CHILD);
    let minting_host = || {
        let (mut host, h) = host(&child, 1 << 20);
        host.set_region_factory(temen_run::new_shared_region);
        (host, h)
    };
    let interp = match interp_result(&parent, minting_host())
        .expect("interp run")
        .first()
    {
        Some(Value::I64(x)) => *x,
        other => panic!("unexpected interp result {other:?}"),
    };
    assert_eq!(interp, 41, "the oracle maps the child's own region");
    let jit = match jit_outcome(&parent, minting_host()) {
        JitOutcome::Returned(ref v) => v.first().copied().unwrap_or(-1),
        ref o => panic!("jit ended abnormally: {o:?}"),
    };
    assert_eq!(jit, interp, "the JIT matches the oracle (was -22, #1978)");
}

/// #2219 — `v0` Instantiator, `v1` the child `Module`, `v2` the `Budget`: spawn the child's entry 0
/// detached by an op-17 record, with `grants` (each handle written as given) as its grant list. A
/// refused spawn returns its `-errno`; an admitted one is joined.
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
  vh = call.cap 6 17 (i64) -> (i32) v0 (vrp)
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

/// #2219 — the JIT honors an empty grant as the interpreter does: a child whose `exit` nothing grants
/// is refused, and noted by name, until the parent empties it, by name, by `*` or by a prefix.
#[test]
fn an_empty_grant_admits_a_child_on_the_jit_as_on_the_interpreter() {
    let c = module(CHILD_IMPORTS_EXIT);
    let empty = temen_interp::GRANT_EMPTY;
    for (grants, want) in [
        (vec![], temen_ir::SpawnRefusal::Unbound.errno()),
        (vec![("exit", empty)], 42),
        (vec![("*", empty)], 42),
        (vec![("ex*", empty)], 42),
    ] {
        let p = module(&parent_granting(&grants));
        let (mut ih, h) = host(&c, 1 << 20);
        let interp = interp_on(&p, &mut ih, h).expect("interp run");
        assert_eq!(
            interp,
            vec![Value::I64(want)],
            "interpreter oracle, {grants:?}"
        );
        let (mut jh, h) = host(&c, 1 << 20);
        let jit = jit_on(&p, &mut jh, h);
        assert!(
            matches!(jit, JitOutcome::Returned(ref v) if v == &[want]),
            "the JIT, {grants:?}: {jit:?}"
        );
        let noted = |h: &Host| h.take_notes().iter().any(|n| n.contains("`exit`"));
        assert_eq!(noted(&ih), want < 0, "the interpreter's note, {grants:?}");
        assert_eq!(noted(&jh), want < 0, "the JIT's note, {grants:?}");
    }
}
