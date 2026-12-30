//! The threads-tier gate (`BROWSER.md` § "wasm-JIT tier", per-Worker JIT). Unlike `differential.rs`
//! (which JITs a whole func-0-rooted kernel), a threaded guest keeps running on the resumable
//! interpreter and *tiers up* a direct `Call` to any emitted function. [`compile_module_tierup`]
//! decides that emit set: every in-subset function whose calls all route, **regardless** of func-0
//! reachability — so a pure compute leaf reachable only through `thread.spawn` still emits. These
//! tests pin the eligibility bitmap and differential-run each emitted `f{i}` against the bytecode
//! interpreter, the same MISCOMPILE-grade contract the whole-module path holds.

use crate::support;
use temen_interp::Value;
use temen_kernel::{ContextExit, Trap};
use temen_wasm_jit::{
    compile_module_tierup, compile_module_tierup_b2, compile_module_tierup_live, BounceHost,
    TRAP_MEMORY_FAULT, TRAP_OUT_OF_FUEL,
};
use wasmi::{Caller, Engine, Linker, Memory, MemoryType, Module as WModule, Store, Val};

const WIN_BASE: u32 = 0x1_0000;
const ENV_PTR: u32 = 1024;
const FUEL: u64 = 100_000_000;

#[derive(Debug, PartialEq)]
enum Outcome {
    Vals(Vec<Value>),
    Trap(TrapKind),
}
#[derive(Debug, PartialEq, Clone, Copy)]
enum TrapKind {
    DivByZero,
    OverflowOrConv,
    MemoryFault,
    Unreachable,
    OutOfFuel,
    Other,
}

/// Run Temen function `func` standalone on the bytecode interpreter (the oracle for what the emitted
/// `f{func}` region must compute).
fn oracle(m: &temen_ir::Module, func: u32, args: &[Value]) -> Outcome {
    let raw_args: Vec<i64> = args
        .iter()
        .map(|v| match *v {
            Value::I32(x) => x as u32 as i64,
            Value::I64(x) => x,
            Value::F32(x) => x.to_bits() as i64,
            Value::F64(x) => x.to_bits() as i64,
            _ => panic!("unexpected arg {v:?}"),
        })
        .collect();
    let mut cfg = temen_runtime::RunConfig::default();
    cfg.limits.fuel = FUEL;
    let out = temen_runtime::run_module(m, func, &raw_args, cfg).expect("bytecode compiles");
    let sig = &m.funcs[func as usize];
    match out.exit {
        ContextExit::Returned(vals) => Outcome::Vals(
            sig.results
                .iter()
                .zip(vals)
                .map(|(t, raw)| match t {
                    temen_ir::ValType::I32 => Value::I32(raw as i32),
                    temen_ir::ValType::I64 => Value::I64(raw),
                    temen_ir::ValType::F32 => Value::F32(f32::from_bits(raw as u32)),
                    temen_ir::ValType::F64 => Value::F64(f64::from_bits(raw as u64)),
                    _ => panic!("unexpected result type {t:?}"),
                })
                .collect(),
        ),
        ContextExit::Trapped(t) => Outcome::Trap(match t {
            Trap::DivByZero => TrapKind::DivByZero,
            Trap::IntOverflow | Trap::BadConversion => TrapKind::OverflowOrConv,
            Trap::MemoryFault => TrapKind::MemoryFault,
            Trap::Unreachable => TrapKind::Unreachable,
            Trap::OutOfFuel => TrapKind::OutOfFuel,
            _ => TrapKind::Other,
        }),
        other => panic!("unexpected exit: {other:?}"),
    }
}

/// Call the emitted `f{func}` under wasmi over the window at `WIN_BASE`. A cross-tier `call_interp`
/// runs the named leaf on the interpreter (so an emitted caller can reach an interp leaf), matching
/// the browser host's `temen_wasmjit_call_interp`.
fn wasm_run(m: &temen_ir::Module, wasm: &[u8], func: u32, args: &[Value]) -> Outcome {
    let engine = Engine::default();
    let module = WModule::new(&engine, wasm).expect("emitted wasm must validate");
    let mut store: Store<i32> = Store::new(&engine, 0);
    let pages = 2 + m.memory.map_or(0, |mc| (mc.size() >> 16) as u32);
    let memory = Memory::new(&mut store, MemoryType::new(pages, None)).unwrap();
    memory
        .write(&mut store, ENV_PTR as usize, &(FUEL as i64).to_le_bytes())
        .unwrap();
    let mut linker: Linker<i32> = Linker::new(&engine);
    linker.define("env", "memory", memory).unwrap();
    linker
        .func_wrap("env", "trap", |mut caller: Caller<'_, i32>, code: i32| {
            *caller.data_mut() = code;
        })
        .unwrap();
    // These tier-up leaves are pure (no cross-tier calls in the differential guests), so the import
    // is present but a call would be a bug — assert it never fires.
    linker
        .func_wrap::<_, ()>(
            "env",
            "call_interp",
            |_: Caller<'_, i32>, _f: i32, _a: i32| {
                unreachable!("no cross-tier call expected in these tier-up leaves");
            },
        )
        .unwrap();
    let instance = linker
        .instantiate(&mut store, &module)
        .unwrap()
        .start(&mut store)
        .unwrap();
    let mapped = m.memory.map_or(0, |mc| mc.size());
    support::seed_identity_pte(&mut store, &memory, &instance, WIN_BASE, mapped);
    let f = instance
        .get_func(&store, &format!("f{func}"))
        .unwrap_or_else(|| panic!("f{func} not exported"));

    let sig = &m.funcs[func as usize];
    let mut params = vec![Val::I32(WIN_BASE as i32), Val::I32(ENV_PTR as i32)];
    for (t, a) in sig.params.iter().zip(args) {
        params.push(match (t, a) {
            (temen_ir::ValType::I32, Value::I32(v)) => Val::I32(*v),
            (temen_ir::ValType::I64, Value::I64(v)) => Val::I64(*v),
            _ => panic!("arg/type mismatch"),
        });
    }
    let mut results: Vec<Val> = sig
        .results
        .iter()
        .map(|t| match t {
            temen_ir::ValType::I32 => Val::I32(0),
            _ => Val::I64(0),
        })
        .collect();

    match f.call(&mut store, &params, &mut results) {
        Ok(()) => Outcome::Vals(
            results
                .iter()
                .map(|v| match v {
                    Val::I32(x) => Value::I32(*x),
                    Val::I64(x) => Value::I64(*x),
                    _ => panic!("non-integer result"),
                })
                .collect(),
        ),
        Err(e) => {
            let host_code = *store.data();
            let kind = if host_code == TRAP_OUT_OF_FUEL {
                TrapKind::OutOfFuel
            } else if host_code == TRAP_MEMORY_FAULT {
                TrapKind::MemoryFault
            } else {
                use wasmi::core::TrapCode;
                match e.as_trap_code() {
                    Some(TrapCode::IntegerDivisionByZero) => TrapKind::DivByZero,
                    Some(TrapCode::IntegerOverflow | TrapCode::BadConversionToInteger) => {
                        TrapKind::OverflowOrConv
                    }
                    Some(TrapCode::UnreachableCodeReached) => TrapKind::Unreachable,
                    other => panic!("unexpected wasm trap: {other:?} ({e})"),
                }
            };
            Outcome::Trap(kind)
        }
    }
}

fn build(src: &str) -> temen_ir::Module {
    let m = temen_text::parse_module(src).expect("parse");
    temen_verify::verify_module(&m).expect("verify");
    m
}

/// Differential-run every emitted `f{i}` against the interpreter across an i64 arg sweep.
fn diff_eligible(m: &temen_ir::Module, eligible: &[bool], wasm: &[u8], sweep: &[i64]) {
    let mut ran = 0;
    for (i, &e) in eligible.iter().enumerate() {
        if !e {
            continue;
        }
        let f = &m.funcs[i];
        // All-i64 leaves only (what the browser tier-up ABI marshals); skip any i32/float/v128 sigs.
        if !f
            .params
            .iter()
            .chain(&f.results)
            .all(|t| *t == temen_ir::ValType::I64)
        {
            continue;
        }
        let arity = f.params.len();
        // Fill every param with the sweep value (a spawned worker body is `(sp, arg)` — 2 i64
        // params); both engines get identical args, so the differential stays exact.
        let sweeps: Vec<Vec<Value>> = if arity == 0 {
            vec![vec![]]
        } else {
            sweep.iter().map(|a| vec![Value::I64(*a); arity]).collect()
        };
        for args in &sweeps {
            let want = oracle(m, i as u32, args);
            let got = wasm_run(m, wasm, i as u32, args);
            assert_eq!(want, got, "tier-up MISCOMPILE: f{i} args {args:?}");
            ran += 1;
        }
    }
    assert!(
        ran > 0,
        "vacuous: no eligible all-i64 function was differential-run"
    );
}

const SWEEP: &[i64] = &[0, 1, 2, 5, 64, 1000, -1, -1000, 100_000, i64::MIN, i64::MAX];

/// The flagship shape: func 0 spawns worker vCPUs (concurrency — never JITs), the worker func 1
/// increments a shared counter through an atomic by an amount computed in the pure leaf func 2.
/// Funcs 1 and 2 are emitted + eligible, though they are reachable **only** through `thread.spawn`
/// from func 0. Func 1's atomic is a hardware atomic over a shared memory and the plain sequence over
/// this test's unshared one (#2608), which is what `wasmi` runs.
const SPAWN: &str = r#"
memory 16
func () -> (i64) {
block 0 () {
  v0 = i64.const 500
  v1 = thread.spawn 1 v0 v0
  v2_st, v2 = thread.join v1
  v3 = i64.const 0
  v4 = i64.atomic.load v3
  return v4
  }
}
func (i64, i64) -> (i64) {
block 0 (vsp: i64, v0: i64) {
  v1 = call 2 (v0)
  v2 = i64.const 0
  v3 = i64.atomic.rmw.add v2 v1
  v4 = i64.const 0
  return v4
  }
}
func (i64) -> (i64) {
block 0 (v0: i64) {
  v1 = i64.const 2
  v2 = i64.mul v0 v1
  v3 = i64.sub v2 v0
  return v3
  }
}
"#;

#[test]
fn spawn_only_leaf_is_eligible_and_matches() {
    let m = build(SPAWN);
    let (wasm, eligible) = compile_module_tierup(&m, false).expect("tier-up emit");
    // func 0 (thread.spawn) is concurrency → not in-subset → not emitted; func 1 (atomic.rmw) and
    // func 2 (a pure i64 leaf) are reachable only via spawn → emitted + eligible.
    assert_eq!(eligible, vec![false, true, true], "eligibility bitmap");
    diff_eligible(&m, &eligible, &wasm, SWEEP);
}

/// A pure leaf that itself calls a deeper pure leaf: the fixpoint must keep BOTH (an emitted caller's
/// direct call routes to an emitted target), so the tier-up module can run either as an entry.
const TRANSITIVE: &str = r#"
func (i64) -> (i64) {
block 0 (v0: i64) {
  v1 = thread.spawn 1 v0 v0
  v2_st, v2 = thread.join v1
  return v2
  }
}
func (i64, i64) -> (i64) {
block 0 (vsp: i64, v0: i64) {
  v1 = call 2 (v0)
  return v1
  }
}
func (i64) -> (i64) {
block 0 (v0: i64) {
  v1 = call 3 (v0)
  v2 = i64.const 7
  v3 = i64.add v1 v2
  return v3
  }
}
func (i64) -> (i64) {
block 0 (v0: i64) {
  v1 = i64.const 3
  v2 = i64.mul v0 v1
  return v2
  }
}
"#;

#[test]
fn transitive_pure_leaves_both_emitted() {
    let m = build(TRANSITIVE);
    let (wasm, eligible) = compile_module_tierup(&m, false).expect("tier-up emit");
    // func 0 (spawn) + func 1 (spawn worker via thread.spawn? no — func 1 is a plain worker body that
    // directly calls func 2). func 1 is in-subset (pure call), func 2 + func 3 pure. Only func 0 uses
    // concurrency. So funcs 1,2,3 are all emitted; func 0 is not.
    assert_eq!(
        eligible,
        vec![false, true, true, true],
        "eligibility bitmap"
    );
    diff_eligible(&m, &eligible, &wasm, SWEEP);
}

/// An in-subset function that calls a **non-leaf, non-subset** function (one using a concurrency op —
/// `memory.notify` — which forces the interpreter and is not a leaf) must be dropped: its emitted body
/// would carry an unroutable `Call`. The fixpoint removes it; the deeper pure leaf still emits.
/// (`memory.notify` — not an atomic — is the out-of-subset vehicle: atomics are emitted, so a
/// concurrency op is what a non-subset non-leaf needs here.)
const UNROUTABLE_CALLER: &str = r#"
memory 16
func (i64) -> (i64) {
block 0 (v0: i64) {
  v1 = call 1 (v0)
  return v1
  }
}
func (i64) -> (i64) {
block 0 (v0: i64) {
  v1 = i64.const 0
  v2 = i32.const 1
  v3 = atomic.notify v1 v2
  v4 = call 2 (v0)
  return v4
  }
}
func (i64) -> (i64) {
block 0 (v0: i64) {
  v1 = i64.const 11
  v2 = i64.add v0 v1
  return v2
  }
}
"#;

#[test]
fn caller_of_nonleaf_is_dropped() {
    let m = build(UNROUTABLE_CALLER);
    let (wasm, eligible) = compile_module_tierup(&m, false).expect("tier-up emit");
    // func 1 uses `memory.notify` (concurrency → not in-subset; and not a leaf — it has memory + a
    // call). func 0 is in-subset but calls func 1 (non-emitted, non-leaf) → dropped by the fixpoint.
    // func 2 is a pure leaf → emitted. Result: only func 2 eligible.
    assert_eq!(eligible, vec![false, false, true], "eligibility bitmap");
    diff_eligible(&m, &eligible, &wasm, SWEEP);
}

/// A fully in-subset module still tier-ups every function (the degenerate case — same emit set as
/// the whole-module path), so enabling tier-up never regresses a JITtable guest.
const ALL_SUBSET: &str = r#"
func (i64) -> (i64) {
block 0 (v0: i64) {
  v1 = call 1 (v0)
  v2 = i64.const 1
  v3 = i64.add v1 v2
  return v3
  }
}
func (i64) -> (i64) {
block 0 (v0: i64) {
  v1 = i64.const 10
  v2 = i64.mul v0 v1
  return v2
  }
}
"#;

#[test]
fn all_in_subset_all_eligible() {
    let m = build(ALL_SUBSET);
    let (wasm, eligible) = compile_module_tierup(&m, false).expect("tier-up emit");
    assert_eq!(eligible, vec![true, true], "eligibility bitmap");
    diff_eligible(&m, &eligible, &wasm, SWEEP);
}

/// #888 — the fixpoint cascade. `f1` is pure integer compute (in-subset, tier-up-eligible) whose
/// *only* disqualifier is a direct `Call` to `f2`, a `call.cap`-ing helper (out of subset). Under
/// the **local**-table emit (`compile_module_tierup`) `f2` is not a strict `interp_leaf`
/// (memory-free/call-free/cap-free), so the fixpoint drops `f1` — it cascades to the interpreter.
/// Under the **shared reserved table** (`compile_module_tierup_b2`, #888) `f2` is a marshallable
/// cross-tier callee (the reactor `cross` set — the host bounces it over the live window), so `f1`
/// stays emitted. This is the coverage lever measured in #887 (~30% → ~90% on the C-family cards),
/// proven here as one function flipping from interpreted to emitted purely from the widened set.
const CASCADE: &str = r#"
memory 16
func () -> (i64) {
block 0 () {
  vh = i32.const 0
  vp = i64.const 0
  vl = i64.const 8
  vw = call.cap 0 1 (i64, i64) -> (i64) vh (vp, vl)
  vx = i64.const 3
  vr = call 1 (vx)
  return vr
  }
}
func (i64) -> (i64) {
block 0 (v0: i64) {
  vk = i64.const 100
  vsum = i64.add v0 vk
  vr = call 2 (vsum)
  return vr
  }
}
func (i64) -> (i64) {
block 0 (v0: i64) {
  vh = i32.const 0
  vp = i64.const 0
  vl = i64.const 8
  vw = call.cap 0 1 (i64, i64) -> (i64) vh (vp, vl)
  return v0
  }
}
"#;

#[test]
fn widened_cross_tier_uncascades_the_caller() {
    let m = build(CASCADE);
    // f0 cap-calls (out of subset — interpreter-driven top frame); f2 cap-calls (out of subset);
    // f1 is pure integer compute that only calls f2.
    let (_, local) = compile_module_tierup(&m, false).expect("local tier-up emit");
    assert_eq!(
        local,
        vec![false, false, false],
        "local table: f1 cascades to the interpreter (f2 isn't a strict interp_leaf)"
    );
    let (_, widened) =
        compile_module_tierup_b2(&m, false, 10, BounceHost::default()).expect("B2 tier-up emit");
    assert_eq!(
        widened,
        vec![false, true, false],
        "#888 widened cross-tier: f1 now emits (f2 is a marshallable cross-tier callee)"
    );
}

/// #1370 — the counterpart to [`widened_cross_tier_uncascades_the_caller`]: the #888 widening must
/// **not** reach a callee the bounce cannot complete.
///
/// The B2 cross-tier set admits any `marshallable_sig` non-subset function because its host services
/// `env.call_interp` over the run's live window/powerbox — which covers memory and cap calls, the
/// axes #887 widened for. It does not cover the **§12 scheduling** axis: a bounce is a synchronous
/// nested drive (`temen-interp`'s `drive_nested`), and that loop has no arm for `thread.*` or
/// `memory.wait`/`notify`, so the first such op traps `CapFault` and the whole run declines to the
/// interpreter — even though the identical call made *inline* runs fine. That breaks the tier-up
/// contract that eligibility is "a pure acceleration, never a correctness gate".
///
/// This is the JACL shape: `f1` is `__jacl_entry` (a small all-i64 body whose only work is a direct
/// call), `f2` is `jacl_sched_run_main` (the language runtime's scheduler, futex-bearing). Before the
/// fix `f2` was a widened leaf, so `f1` stayed emitted and every run of it trapped. The gate excludes
/// `f2` from the leaf set instead, and the fixpoint cascades `f1` off the emitted set — the region is
/// never emitted into a bounce that cannot complete.
const FUTEX_CALLEE: &str = r#"
memory 16
func () -> (i64) {
block 0 () {
  vh = i32.const 0
  vp = i64.const 0
  vl = i64.const 8
  vw = call.cap 0 1 (i64, i64) -> (i64) vh (vp, vl)
  vx = i64.const 3
  vr = call 1 (vx)
  return vr
  }
}
func (i64) -> (i64) {
block 0 (v0: i64) {
  vk = i64.const 100
  vsum = i64.add v0 vk
  vr = call 2 (vsum)
  return vr
  }
}
func (i64) -> (i64) {
block 0 (v0: i64) {
  vaddr = i64.const 16384
  vexp = i32.const 1
  vto = i64.const -1
  vst = i32.atomic.wait vaddr vexp vto
  vcnt = i32.const 1
  vwk = atomic.notify vaddr vcnt
  return v0
  }
}
"#;

#[test]
fn futex_callee_is_not_a_widened_cross_tier_leaf() {
    let m = build(FUTEX_CALLEE);
    // Sanity: f2 really is the futex-bearing callee this gate is about.
    assert!(
        m.funcs[2].uses_futex(),
        "f2 must carry the futex ops for this test to mean anything"
    );
    // The local table never admitted it (`interp_leaf` excludes `uses_concurrency`) — unchanged.
    let (_, local) = compile_module_tierup(&m, false).expect("local tier-up emit");
    assert_eq!(
        local,
        vec![false, false, false],
        "local table: f1 cascades off (f2 isn't a strict interp_leaf)"
    );
    // B2 must now agree: f2 is not bounce-serviceable, so f1 cascades off rather than being emitted
    // into a bounce that CapFaults. Before #1370 this was `[false, true, false]`.
    let (_, widened) =
        compile_module_tierup_b2(&m, false, 10, BounceHost::default()).expect("B2 tier-up emit");
    assert_eq!(
        widened,
        vec![false, false, false],
        "#1370: a futex-bearing callee must not be a widened cross-tier leaf, so its caller cascades off"
    );
}

/// The gate is **surgical**, not a blanket retreat from #888: swapping the futex callee's body for a
/// `call.cap` (the memory/cap axis the widening was actually for) leaves `f1` emitted. Without this,
/// a regression that widened the gate to all of [`Func::uses_concurrency`] — or reverted #888
/// outright — would still satisfy the test above.
#[test]
fn the_futex_gate_does_not_narrow_the_888_widening() {
    let futex = build(FUTEX_CALLEE);
    let cap = build(CASCADE);
    // Identical shape (f0 interp-driven root, f1 pure compute calling f2); the ONLY difference is
    // what f2 does — futex ops vs a `call.cap`.
    let (_, futex_widened) =
        compile_module_tierup_b2(&futex, false, 10, BounceHost::default()).expect("B2 emit");
    let (_, cap_widened) =
        compile_module_tierup_b2(&cap, false, 10, BounceHost::default()).expect("B2 emit");
    assert_eq!(
        futex_widened,
        vec![false, false, false],
        "futex callee: f1 cascades off"
    );
    assert_eq!(
        cap_widened,
        vec![false, true, false],
        "cap callee: f1 still emits — the #888 widening is intact"
    );
}

/// #2443 — a host whose bounce can wait for its task (executor 2's) serves the futex callee there,
/// so its caller emits; a host that cannot keeps the #1370 cascade above.
#[test]
fn a_host_whose_bounce_parks_serves_the_futex_callee() {
    let m = build(FUTEX_CALLEE);
    let parks = BounceHost {
        spill: false,
        parks: true,
        ..BounceHost::default()
    };
    let (_, served) = compile_module_tierup_b2(&m, false, 10, parks).expect("B2 emit");
    assert_eq!(
        served,
        vec![false, true, false],
        "f1 emits, its futex callee f2 a cross-tier leaf whose wait parks the task"
    );
}

/// f1 spawns a thread of f2, sums `n..1` in a loop, joins the thread, and adds what it returned.
const SPAWN_AND_LOOP: &str = r#"
memory 16
func () -> (i64) {
block 0 () {
  vn = i64.const 1000
  vr = call 1 (vn)
  return vr
  }
}
func (i64) -> (i64) {
block 0 (vn: i64) {
  vz = i64.const 0
  vt = thread.spawn 2 vz vz
  v0 = i64.const 0
  br 1(vn, v0, vt)
}
block 1 (vm: i64, vacc: i64, vt1: i32) {
  vzero = i64.const 0
  vdone = i64.eq vm vzero
  br_if vdone 3(vacc, vt1) 2(vm, vacc, vt1)
}
block 2 (vk: i64, va: i64, vt2: i32) {
  vs = i64.add va vk
  v1 = i64.const 1
  vk1 = i64.sub vk v1
  br 1(vk1, vs, vt2)
}
block 3 (vsum: i64, vt3: i32) {
  vj_st, vj = thread.join vt3
  vr = i64.add vsum vj
  return vr
  }
}
func (i64, i64) -> (i64) {
block 0 (vsp: i64, varg: i64) {
  v5 = i64.const 5
  return v5
  }
}
"#;

/// #2443 — the outliner hoists a function's `thread.spawn` and `thread.join` into wrappers of their
/// own, so where the host's bounce can wait for them the function's loop emits and only the two ops
/// bounce. Where it cannot, the wrappers are seeds and the function stays interpreted, as before.
#[test]
fn outlined_scheduler_ops_keep_a_spawning_loop_emitted_where_bounces_park() {
    let m = build(SPAWN_AND_LOOP);
    let parks = BounceHost {
        spill: false,
        parks: true,
        ..BounceHost::default()
    };
    // Unoutlined, the spawner is outside the emitter's subset whatever the host.
    let (_, unoutlined) = compile_module_tierup_b2(&m, false, 10, parks).expect("B2 emit");
    assert!(!unoutlined[1], "an inline spawn keeps f1 interpreted");
    let mut outlined = m.clone();
    temen_wasm_jit::outline_cap_calls(&mut outlined);
    assert_eq!(
        outlined.funcs.len(),
        5,
        "a wrapper each for the spawn and the join, appended"
    );
    let (_, parked) = compile_module_tierup_b2(&outlined, false, 10, parks).expect("B2 emit");
    assert_eq!(
        parked,
        vec![true, true, true, false, false],
        "f1's loop emits; the spawn and join wrappers bounce"
    );
    let (_, pump) =
        compile_module_tierup_b2(&outlined, false, 10, BounceHost::default()).expect("B2 emit");
    assert_eq!(
        pump,
        vec![false, false, true, false, false],
        "a host that cannot wait: f1 and its caller cascade off, as unoutlined"
    );
}

/// f2 resumes a fiber running f3, which no call edge names: `cont.new` takes it as a funcref.
fn resume_into(body: &str) -> String {
    format!(
        r#"
memory 16
func () -> (i64) {{
block 0 () {{
  vh = i32.const 0
  vp = i64.const 0
  vl = i64.const 8
  vw = call.cap 0 1 (i64, i64) -> (i64) vh (vp, vl)
  vx = i64.const 3
  vr = call 1 (vx)
  return vr
  }}
}}
func (i64) -> (i64) {{
block 0 (v0: i64) {{
  vk = i64.const 100
  vsum = i64.add v0 vk
  vr = call 2 (vsum)
  return vr
  }}
}}
func (i64) -> (i64) {{
block 0 (v0: i64) {{
  vf = ref.func 3
  vsp = i64.const 0
  vk = cont.new vf vsp
  vs, vv = cont.resume vk v0
  return vv
  }}
}}
func (i64, i64) -> (i64) {{
block 0 (vsp: i64, varg: i64) {{
  {body}
  return varg
  }}
}}
"#
    )
}

/// #2443 / #1651 — a fiber the bounce's call resumes may run any function. When `!host.parks`
/// (cooperative pump), a module holding a scheduler op (like `atomic.notify`) keeps `cont.resume`
/// refused so `f1` cascades off. On a parking host (`host.parks = true`, Executor 2's
/// `run_parallel_bounce`), the bounce runs the full parallel carrier loop so `f1` emits even beside
/// futex/thread ops; only a server/serve op (`refused`) still cascades `f1` off. With nothing a
/// fiber could stop on, `f1` emits on both hosts.
#[test]
fn a_resume_is_a_seed_where_a_fiber_may_stop() {
    let notify = build(&resume_into(
        "vaddr = i64.const 16384\n  vc = i32.const 1\n  vn = atomic.notify vaddr vc",
    ));
    let pure = build(&resume_into("vk = i64.const 2\n  vm = i64.mul varg vk"));
    let server = build(&resume_into(
        "vh = i32.const 0\n  vr = call.cap 268435456 0 (i64) -> (i64) vh (varg)",
    ));
    let coop = BounceHost::default();
    let par = BounceHost {
        spill: false,
        parks: true,
        ..BounceHost::default()
    };

    // Coop (`!parks`): scheduler op in module cascades `cont.resume` callers off.
    let (_, coop_stops) = compile_module_tierup_b2(&notify, false, 10, coop).expect("B2 emit");
    assert_eq!(
        coop_stops,
        vec![false, false, false, false],
        "coop: f1 cascades off beside atomic.notify"
    );
    // Parallel (`parks`): unified `run_parallel_bounce` services futex/thread/fiber parks, so f1 emits.
    let (_, par_runs) = compile_module_tierup_b2(&notify, false, 10, par).expect("B2 emit");
    assert!(
        par_runs[1],
        "parallel: f1 emits beside atomic.notify: {par_runs:?}"
    );
    // Server op (`refused`): cascades `cont.resume` callers off on BOTH hosts.
    for host in [coop, par] {
        let (_, srv_stops) = compile_module_tierup_b2(&server, false, 10, host).expect("B2 emit");
        assert_eq!(
            srv_stops,
            vec![false, false, false, false],
            "{host:?}: f1 cascades off beside live server call"
        );
        let (_, runs) = compile_module_tierup_b2(&pure, false, 10, host).expect("B2 emit");
        assert!(
            runs[1],
            "{host:?}: nothing a fiber could stop on, so f1 emits: {runs:?}"
        );
    }
}

/// #1651 — `outline_cap_calls` hoists `cont.new`, `cont.resume`, and `cont.resume.block` into
/// single-instruction wrappers so fiber-hosting/scheduling functions stay emitted while only
/// `suspend` stays interpreted. Blocking `cont.resume.block` stays refused when `!host.parks` and
/// emits when `host.parks` is true.
#[test]
fn outlined_fiber_ops_keep_scheduler_emitted() {
    let nonblocking_src = r#"
memory 16
func () -> (i64) {
block 0 () {
  vf = ref.func 1
  vsp = i64.const 0
  vk = cont.new vf vsp
  varg = i64.const 7
  vs1, vv1 = cont.resume vk varg
  vs2, vv2 = cont.resume vk varg
  vr = i64.add vv1 vv2
  return vr
  }
}
func (i64, i64) -> (i64) {
block 0 (vsp: i64, varg: i64) {
  vk = i64.const 100
  vs = i64.add varg vk
  vv = suspend vs
  return vv
  }
}
"#;
    let mut nonblocking = build(nonblocking_src);
    temen_wasm_jit::outline_cap_calls(&mut nonblocking);
    for host in [
        BounceHost::default(),
        BounceHost {
            parks: true,
            ..BounceHost::default()
        },
    ] {
        let (_, emitted) = compile_module_tierup_b2(&nonblocking, false, 10, host).expect("B2");
        assert!(
            emitted[0],
            "{host:?}: fiber scheduler (func 0) emits after outlining: {emitted:?}"
        );
        assert!(
            !emitted[1],
            "{host:?}: suspending fiber body (func 1) stays interpreted: {emitted:?}"
        );
    }

    let blocking_src = r#"
memory 16
func () -> (i64) {
block 0 () {
  vf = ref.func 1
  vsp = i64.const 0
  vk = cont.new vf vsp
  varg = i64.const 7
  vs, vv = cont.resume.block vk varg
  return vv
  }
}
func (i64, i64) -> (i64) {
block 0 (vsp: i64, varg: i64) {
  vaddr = i64.const 16384
  vexp = i32.const 0
  vt = i64.const 0
  vw = i32.atomic.wait vaddr vexp vt
  return varg
  }
}
"#;
    let mut blocking = build(blocking_src);
    temen_wasm_jit::outline_cap_calls(&mut blocking);
    let (_, coop_emitted) =
        compile_module_tierup_b2(&blocking, false, 10, BounceHost::default()).expect("B2 coop");
    assert!(
        !coop_emitted[0],
        "coop (!parks): cont.resume.block scheduler must stay declined: {coop_emitted:?}"
    );
    let (_, par_emitted) = compile_module_tierup_b2(
        &blocking,
        false,
        10,
        BounceHost {
            parks: true,
            ..BounceHost::default()
        },
    )
    .expect("B2 par");
    assert!(
        par_emitted[0],
        "parallel (parks): cont.resume.block scheduler emits after outlining: {par_emitted:?}"
    );
}

/// #2248 — [`compile_module_tierup_live`], the cooperative driver's emit for a granted module a
/// child runs. Its host bounces over the live window, as B2's does, so the cross-tier set widens:
/// f1, pure compute calling the cap helper f2, emits. Its dispatch is the module's own, since the
/// driver's shared table mirrors only the run's own program (#2273), so an indirect caller keeps
/// the local table's rule: f3 `call.dyn`s and the module is not wholly in subset, so f3 stays
/// interpreted where B2 emits it.
const LIVE: &str = r#"
memory 16
func () -> (i64) {
block 0 () {
  vh = i32.const 0
  vp = i64.const 0
  vl = i64.const 8
  vw = call.cap 0 1 (i64, i64) -> (i64) vh (vp, vl)
  vx = i64.const 3
  vr = call 1 (vx)
  return vr
  }
}
func (i64) -> (i64) {
block 0 (v0: i64) {
  vk = i64.const 100
  vsum = i64.add v0 vk
  vr = call 2 (vsum)
  return vr
  }
}
func (i64) -> (i64) {
block 0 (v0: i64) {
  vh = i32.const 0
  vp = i64.const 0
  vl = i64.const 8
  vw = call.cap 0 1 (i64, i64) -> (i64) vh (vp, vl)
  return v0
  }
}
func (i64) -> (i64) {
block 0 (v0: i64) {
  vi = i32.wrap_i64 v0
  vr = call.dyn (i64) -> (i64) vi (v0)
  return vr
  }
}
"#;

#[test]
fn the_live_emit_widens_but_keeps_its_own_dispatch() {
    let m = build(LIVE);
    let (_, local) = compile_module_tierup(&m, false).expect("local tier-up emit");
    let (_, b2) =
        compile_module_tierup_b2(&m, false, 10, BounceHost::default()).expect("B2 tier-up emit");
    let (_, live) =
        compile_module_tierup_live(&m, false, None, BounceHost::default()).expect("live tier-up");
    let (_, paged) = compile_module_tierup_live(&m, false, Some(12), BounceHost::default())
        .expect("paged live emit");
    assert_eq!(
        local,
        vec![false, false, false, false],
        "local: f1 cascades off"
    );
    assert_eq!(
        b2,
        vec![false, true, false, true],
        "B2: f1 and the indirect caller emit"
    );
    assert_eq!(
        live,
        vec![false, true, false, true],
        "live: f1 and f3 emit (f2 is a bounceable leaf so the local table routes call.dyn via its trampoline)"
    );
    assert_eq!(paged, live, "paged, the same set");
    // The #1370 gate holds too: a callee a bounce cannot complete is no cross-tier leaf.
    let (_, futex) =
        compile_module_tierup_live(&build(FUTEX_CALLEE), false, None, BounceHost::default())
            .expect("live emit");
    assert_eq!(
        futex,
        vec![false, false, false],
        "a futex callee: f1 cascades off"
    );
}

/// [`CASCADE`]'s shape with f2's cap call replaced by `call`, which binds `vw`.
fn cascade_into(call: &str) -> String {
    format!(
        r#"
memory 16
func () -> (i64) {{
block 0 () {{
  vh = i32.const 0
  vp = i64.const 0
  vl = i64.const 8
  vw = call.cap 0 1 (i64, i64) -> (i64) vh (vp, vl)
  vx = i64.const 3
  vr = call 1 (vx)
  return vr
  }}
}}
func (i64) -> (i64) {{
block 0 (v0: i64) {{
  vk = i64.const 100
  vsum = i64.add v0 vk
  vr = call 2 (vsum)
  return vr
  }}
}}
func (i64) -> (i64) {{
block 0 (v0: i64) {{
  vh = i32.const 0
  {call}
  return v0
  }}
}}
"#
    )
}

/// #744: a callee that spawns or joins a child, serves, or calls through a guest interface (a live
/// offer may answer it) needs its task's scheduler, which this host's bounce cannot wait for.
/// So it is not a widened cross-tier leaf and its caller cascades off, as for a futex — while a
/// stream write, the control row, still leaves f1 emitted.
#[test]
fn a_callee_that_needs_its_task_is_not_a_widened_cross_tier_leaf() {
    for (what, call, f1_emits) in [
        (
            "a join",
            "vs, vw = call.cap 6 1 (i32) -> (i64, i64) vh (vh)",
            false,
        ),
        (
            "svc.wait",
            "vw = call.cap 4294967295 9 () -> (i64) vh ()",
            false,
        ),
        (
            "svc.wait(0)",
            "vw = call.cap 4294967295 9 (i64) -> (i64) vh (v0)",
            false,
        ),
        (
            "a guest-interface call",
            "vw = call.cap 268435456 0 (i64) -> (i64) vh (v0)",
            false,
        ),
        (
            "a stream write",
            "vw = call.cap 0 1 (i64, i64) -> (i64) vh (v0, v0)",
            true,
        ),
    ] {
        let m = build(&cascade_into(call));
        let (_, widened) =
            compile_module_tierup_b2(&m, false, 10, BounceHost::default()).expect("B2 emit");
        assert_eq!(widened, vec![false, f1_emits, false], "{what}");
    }
}

/// #1370, transitivity: inside a bounce every callee runs on the same nested drive, so it is not
/// enough for the leaf's own body to be clean. Here `f2` (the candidate leaf) is pure arithmetic and
/// only its *callee* `f3` touches the futex — before the closure was taken, `f2` was admitted as a
/// leaf and `f1` stayed emitted, so the bounce still trapped one frame deeper.
const FUTEX_TRANSITIVE: &str = r#"
memory 16
func () -> (i64) {
block 0 () {
  vh = i32.const 0
  vp = i64.const 0
  vl = i64.const 8
  vw = call.cap 0 1 (i64, i64) -> (i64) vh (vp, vl)
  vx = i64.const 3
  vr = call 1 (vx)
  return vr
  }
}
func (i64) -> (i64) {
block 0 (v0: i64) {
  vk = i64.const 100
  vsum = i64.add v0 vk
  vr = call 2 (vsum)
  return vr
  }
}
func (i64) -> (i64) {
block 0 (v0: i64) {
  vk = i64.const 7
  vsum = i64.add v0 vk
  vr = call 3 (vsum)
  return vr
  }
}
func (i64) -> (i64) {
block 0 (v0: i64) {
  vaddr = i64.const 16384
  vexp = i32.const 1
  vto = i64.const -1
  vst = i32.atomic.wait vaddr vexp vto
  return v0
  }
}
"#;

#[test]
fn a_futex_reaching_callee_closure_is_not_a_leaf() {
    let m = build(FUTEX_TRANSITIVE);
    // f2's own body is clean — only f3 carries the futex. The closure is what disqualifies it.
    assert!(!m.funcs[2].uses_futex(), "f2's own body must be clean");
    assert!(m.funcs[3].uses_futex(), "f3 carries the futex");
    let (_, widened) =
        compile_module_tierup_b2(&m, false, 10, BounceHost::default()).expect("B2 tier-up emit");
    assert_eq!(
        widened,
        vec![false, false, false, false],
        "#1370: an unserviceable op anywhere in the callee closure disqualifies the leaf, and the \
         emit fixpoint cascades its callers off"
    );
}

/// #1370, the `suspend` seed. `drive_nested` services `cont.new`/`cont.resume` — whoever runs them
/// owns both sides — but its `FiberSuspend` arm needs a resumer on the chain, and a bounce entry has
/// none. So a `suspend`-bearing callee is unserviceable for the same reason a futex one is, while a
/// callee that merely drives its *own* fiber to completion stays a perfectly good leaf.
const SUSPEND_CALLEE: &str = r#"
memory 16
func () -> (i64) {
block 0 () {
  vh = i32.const 0
  vp = i64.const 0
  vl = i64.const 8
  vw = call.cap 0 1 (i64, i64) -> (i64) vh (vp, vl)
  vx = i64.const 3
  vr = call 1 (vx)
  return vr
  }
}
func (i64) -> (i64) {
block 0 (v0: i64) {
  vk = i64.const 100
  vsum = i64.add v0 vk
  vr = call 2 (vsum)
  return vr
  }
}
func (i64) -> (i64) {
block 0 (v0: i64) {
  vs = suspend v0
  return vs
  }
}
"#;

#[test]
fn a_suspending_callee_is_not_a_widened_cross_tier_leaf() {
    let m = build(SUSPEND_CALLEE);
    assert!(m.funcs[2].uses_suspend(), "f2 must carry the suspend");
    let (_, widened) =
        compile_module_tierup_b2(&m, false, 10, BounceHost::default()).expect("B2 tier-up emit");
    assert_eq!(
        widened,
        vec![false, false, false],
        "#1370: a `suspend`-bearing callee CapFaults on the bounce's empty resume chain, so it must \
         not be a leaf"
    );
}

/// #1370, the indirect clause — the gate's most conservative rule, pinned in both directions.
///
/// A `call.dyn` inside a bounce resolves through the shared reserved table and can land on **any**
/// slot, so once the module contains an unserviceable op an indirect-calling candidate might reach
/// it. That is the same fail-closed posture `analyze_from` takes for indirect reachability. The
/// second half is what keeps the rule honest: with no unserviceable op anywhere, an indirect-calling
/// callee is still a perfectly good leaf, so the #888 widening is untouched on the C-family cards
/// (single-threaded guests carry no futex/thread/`suspend` op at all).
const INDIRECT_DISPATCH: &str = r#"
memory 16
func () -> (i64) {
block 0 () {
  vh = i32.const 0
  vp = i64.const 0
  vl = i64.const 8
  vw = call.cap 0 1 (i64, i64) -> (i64) vh (vp, vl)
  vx = i64.const 3
  vr = call 1 (vx)
  return vr
  }
}
func (i64) -> (i64) {
block 0 (v0: i64) {
  vk = i64.const 100
  vsum = i64.add v0 vk
  vr = call 2 (vsum)
  return vr
  }
}
func (i64) -> (i64) {
block 0 (v0: i64) {
  vh = i32.const 0
  vp = i64.const 0
  vl = i64.const 8
  vw = call.cap 0 1 (i64, i64) -> (i64) vh (vp, vl)
  vi = i32.wrap_i64 v0
  vr = call.dyn (i64) -> (i64) vi (v0)
  return vr
  }
}
func (i64) -> (i64) {
block 0 (v0: i64) {
  vaddr = i64.const 16384
  vexp = i32.const 1
  vto = i64.const -1
  vst = i32.atomic.wait vaddr vexp vto
  return v0
  }
}
"#;

/// The same module with the futex body (f3) replaced by pure arithmetic — nothing unserviceable
/// anywhere, so the indirect clause must stay dormant.
const INDIRECT_DISPATCH_CLEAN: &str = r#"
memory 16
func () -> (i64) {
block 0 () {
  vh = i32.const 0
  vp = i64.const 0
  vl = i64.const 8
  vw = call.cap 0 1 (i64, i64) -> (i64) vh (vp, vl)
  vx = i64.const 3
  vr = call 1 (vx)
  return vr
  }
}
func (i64) -> (i64) {
block 0 (v0: i64) {
  vk = i64.const 100
  vsum = i64.add v0 vk
  vr = call 2 (vsum)
  return vr
  }
}
func (i64) -> (i64) {
block 0 (v0: i64) {
  vh = i32.const 0
  vp = i64.const 0
  vl = i64.const 8
  vw = call.cap 0 1 (i64, i64) -> (i64) vh (vp, vl)
  vi = i32.wrap_i64 v0
  vr = call.dyn (i64) -> (i64) vi (v0)
  return vr
  }
}
func (i64) -> (i64) {
block 0 (v0: i64) {
  vk = i64.const 2
  vr = i64.mul v0 vk
  return vr
  }
}
"#;

#[test]
fn an_indirect_caller_is_gated_only_when_the_module_has_an_unserviceable_op() {
    // With a futex op in the module, the indirect-dispatching callee f2 could reach it → not a leaf,
    // so f1 cascades off.
    let dirty = build(INDIRECT_DISPATCH);
    let (_, widened) = compile_module_tierup_b2(&dirty, false, 10, BounceHost::default())
        .expect("B2 tier-up emit");
    assert!(
        !widened[1],
        "an indirect callee may dispatch to the futex function, so its caller must cascade off: \
         {widened:?}"
    );

    // Same module, nothing unserviceable: the indirect clause is dormant and f1 still emits.
    let clean = build(INDIRECT_DISPATCH_CLEAN);
    let (_, widened_clean) = compile_module_tierup_b2(&clean, false, 10, BounceHost::default())
        .expect("B2 tier-up emit");
    assert!(
        widened_clean[1],
        "with no unserviceable op anywhere the indirect clause must not fire — the #888 widening \
         stands: {widened_clean:?}"
    );
}

/// #2376 / #3510 — host-declared `non_bounceable_imports` (e.g. a personality's fork/exec)
/// rewrite the call stack or process image beneath a cross-tier bounce, so `bounce_serviceable`
/// refuses them and cascades their callers off even when `host.parks = true`, while keeping pure
/// siblings emitted. With `non_bounceable_imports = &[]` (the default), core `temen-wasm-jit`
/// stays personality-agnostic and does not inspect import names by POSIX convention.
#[test]
fn bounce_serviceable_refuses_stack_and_image_rewriters() {
    let src = r#"
memory 16
import 0 "__custom_clone" (i64) -> (i64)
import 1 "__custom_replace" (i64, i64, i64) -> (i64)

func (i64) -> (i64) {
block 0 (v0: i64) {
  vr = call 1 (v0)
  return vr
}
}
func (i64) -> (i64) {
block 0 (v0: i64) {
  vr = call.import 0 (v0)
  return vr
}
}
func (i64) -> (i64) {
block 0 (v0: i64) {
  vz = i64.const 0
  vr = call.import 1 (v0, vz, vz)
  return vr
}
}
func (i64) -> (i64) {
block 0 (v0: i64) {
  vk = i64.const 7
  vr = i64.add v0 vk
  return vr
}
}
"#;
    let mut m = build(src);
    temen_wasm_jit::outline_cap_calls(&mut m);
    let host = BounceHost {
        parks: true,
        non_bounceable_imports: &["__custom_clone", "__custom_replace"],
        ..BounceHost::default()
    };
    let (_, emitted) =
        temen_wasm_jit::compile_module_tierup_live(&m, false, None, host).expect("tierup_live");
    assert!(
        !emitted[0] && !emitted[1] && !emitted[2],
        "non_bounceable_imports callers must cascade off even with parks=true: {emitted:?}"
    );
    assert!(
        emitted[3],
        "pure sibling function must still emit: {emitted:?}"
    );

    // Without `non_bounceable_imports`, `temen-wasm-jit` must not hardcode POSIX import names.
    let posix_named = src
        .replace("__custom_clone", "__px_fork")
        .replace("__custom_replace", "__px_execve");
    let mut m_posix = build(&posix_named);
    temen_wasm_jit::outline_cap_calls(&mut m_posix);
    let default_parks = BounceHost {
        parks: true,
        ..BounceHost::default()
    };
    let (_, emitted_default) =
        temen_wasm_jit::compile_module_tierup_live(&m_posix, false, None, default_parks)
            .expect("default parks emit");
    assert!(
        emitted_default[0] && emitted_default[1] && emitted_default[2] && emitted_default[3],
        "core temen-wasm-jit must not hardcode POSIX import names when non_bounceable_imports is empty: {emitted_default:?}"
    );
}

/// #3482 — on shared memory (Worker driver), calls to outlined `i32.atomic.wait` / `i64.atomic.wait`
/// wrappers emit an inline SoftMMU + hardware `i32/i64.atomic.load` fast-path for `WAIT_NOT_EQUAL`
/// and `timeout == 0` before bouncing to `env.call_interp`, and validate cleanly under the wasm
/// threads proposal.
#[test]
fn shared_memory_outlined_memory_wait_inlines_atomic_fast_path() {
    let src = r#"
memory 16
func (i64, i32, i64) -> (i32) {
block 0 (va: i64, ve: i32, vt: i64) {
  vr = i32.atomic.wait va ve vt
  return vr
}
}
func (i64, i64, i64) -> (i32) {
block 0 (va: i64, ve: i64, vt: i64) {
  vr = i64.atomic.wait va ve vt
  return vr
}
}
"#;
    let mut m = build(src);
    temen_wasm_jit::outline_cap_calls(&mut m);
    let parks = BounceHost {
        parks: true,
        ..BounceHost::default()
    };
    let (wasm_shared, emitted_shared) =
        compile_module_tierup_b2(&m, true, 10, parks).expect("shared B2 emit");
    assert!(
        emitted_shared[0] && emitted_shared[1],
        "wait callers must emit on parks=true: {emitted_shared:?}"
    );
    let features = wasmparser::WasmFeatures::default() | wasmparser::WasmFeatures::THREADS;
    wasmparser::Validator::new_with_features(features)
        .validate_all(&wasm_shared)
        .expect("shared-memory MemoryWait fast-path must validate with threads enabled");

    let mut saw_i32_atomic_load = false;
    let mut saw_i64_atomic_load = false;
    for payload in wasmparser::Parser::new(0).parse_all(&wasm_shared) {
        if let Ok(wasmparser::Payload::CodeSectionEntry(body)) = payload {
            let mut ops = body.get_operators_reader().expect("ops");
            while !ops.eof() {
                match ops.read().expect("op") {
                    wasmparser::Operator::I32AtomicLoad { .. } => saw_i32_atomic_load = true,
                    wasmparser::Operator::I64AtomicLoad { .. } => saw_i64_atomic_load = true,
                    _ => {}
                }
            }
        }
    }
    assert!(
        saw_i32_atomic_load && saw_i64_atomic_load,
        "shared MemoryWait fast-path must emit I32AtomicLoad and I64AtomicLoad (i32={saw_i32_atomic_load}, i64={saw_i64_atomic_load})"
    );

    let (wasm_unshared, _) =
        compile_module_tierup_b2(&m, false, 10, parks).expect("unshared B2 emit");
    wasmparser::Validator::new()
        .validate_all(&wasm_unshared)
        .expect("unshared emit must validate without threads");
}
