//! The slice-1 gate: every kernel runs on the **tree-walk interpreter** (the root oracle) and on the
//! **emitted wasm** under `wasmi`, comparing results *and trap kinds* across an arg sweep. A
//! mismatch is a `MISCOMPILE`-grade failure — the emitter is escape-TCB-adjacent (its output
//! confines guest addresses), so this differential is the correctness contract, exactly like the
//! `temen-bytecode-wasm` bench row's cross-check.

use crate::support;
use temen_interp::{Trap, Value};
use temen_wasm_jit::{compile_module, with_dispatcher_only, TRAP_MEMORY_FAULT, TRAP_OUT_OF_FUEL};
use wasmi::{Caller, Engine, Linker, Memory, MemoryType, Module as WModule, Store, Val};

/// Where the guest window starts in the harness's linear memory (page 1 — page 0 holds the env
/// cell, so an emitter bug that misses the `win` rebase lands *outside* the window and diverges).
const WIN_BASE: u32 = 0x1_0000;
/// The engine-side env cell (the i64 fuel counter) — outside the window, in "engine memory".
const ENV_PTR: u32 = 1024;

/// What one engine produced: values, or a trap kind (the Temen taxonomy).
#[derive(Debug, PartialEq)]
enum Outcome {
    Vals(Vec<Value>),
    Trap(TrapKind),
}

/// The trap kinds both engines can express. wasm's own traps (div-by-zero, overflow,
/// unreachable) map from `wasmi::core::TrapCode`; the TEMEN-specific ones (guard fault, fuel)
/// arrive via the `env.trap` host call.
#[derive(Debug, PartialEq, Clone, Copy)]
enum TrapKind {
    DivByZero,
    /// Integer signed-overflow (`INT_MIN / -1`) **and** out-of-domain float→int trunc (NaN / ±inf /
    /// out-of-range) are one bucket: the two engines label these differently (the interpreter splits
    /// `IntOverflow` vs `BadConversion` where wasm merges them under `BadConversionToInteger` /
    /// `IntegerOverflow` on different inputs), and the exact label is an unobservable internal
    /// distinction — both simply trap. They can't collide across ops, so merging keeps the check
    /// meaningful (a non-trap vs trap, or the wrong bucket, still fails).
    OverflowOrConv,
    MemoryFault,
    Unreachable,
    OutOfFuel,
    /// A `call.dyn` fault: an empty (null) table slot **or** a signature mismatch. The
    /// interpreter labels both `IndirectCallType`; wasm splits them into `IndirectCallToNull` /
    /// `BadSignature` — an unobservable internal distinction, so they share one bucket (like
    /// `OverflowOrConv`). A non-trap or the wrong bucket still fails the differential.
    IndirectCall,
    Other,
}

fn oracle(m: &temen_ir::Module, args: &[Value], fuel: u64) -> Outcome {
    let mut fuel = fuel;
    // The tree-walk interpreter is the root oracle (INVARIANTS.md #9): the wasm-JIT is held against
    // it directly, like the Cranelift JIT. This is bit-identical to the bytecode engine this
    // previously anchored on (gated by `bytecode_diff`), so re-anchoring is a provenance change, not
    // a behavioral one — and the tree-walker never declines, so there is no "unsupported" arm.
    match temen_interp::run(m, 0, args, &mut fuel) {
        Ok(vals) => Outcome::Vals(vals),
        Err(t) => Outcome::Trap(match t {
            Trap::DivByZero => TrapKind::DivByZero,
            Trap::IntOverflow | Trap::BadConversion => TrapKind::OverflowOrConv,
            Trap::MemoryFault => TrapKind::MemoryFault,
            Trap::Unreachable => TrapKind::Unreachable,
            Trap::OutOfFuel => TrapKind::OutOfFuel,
            Trap::IndirectCallType => TrapKind::IndirectCall,
            _ => TrapKind::Other,
        }),
    }
}

/// Run the emitted wasm's `f0` under wasmi with the window at `WIN_BASE` and `fuel` in the env
/// cell. The host state is the last `env.trap` code (0 = none).
fn wasm_run(m: &temen_ir::Module, wasm: &[u8], args: &[Value], fuel: u64) -> Outcome {
    let engine = Engine::default();
    let module = WModule::new(&engine, wasm).expect("emitted wasm must validate");
    let mut store: Store<i32> = Store::new(&engine, 0);
    // Window size ≤ 64 KiB in these kernels: 2 pages (env page + window page) always suffice.
    let pages = 2 + m.memory.map_or(0, |mc| (mc.size() >> 16) as u32);
    let memory = Memory::new(&mut store, MemoryType::new(pages, None)).unwrap();
    memory
        .write(&mut store, ENV_PTR as usize, &(fuel as i64).to_le_bytes())
        .unwrap();
    let mut linker: Linker<i32> = Linker::new(&engine);
    linker.define("env", "memory", memory).unwrap();
    linker
        .func_wrap("env", "trap", |mut caller: Caller<'_, i32>, code: i32| {
            *caller.data_mut() = code;
        })
        .unwrap();
    // These pure kernels are all fully in-subset (no interp leaves), so `call_interp` is imported
    // but never called — a panicking stub asserts that (a mixed guest is exercised by `mixed.rs`).
    linker
        .func_wrap::<_, ()>(
            "env",
            "call_interp",
            |_: Caller<'_, i32>, _func: i32, _args: i32| {
                unreachable!("no cross-tier call in a fully in-subset kernel");
            },
        )
        .unwrap();
    let instance = linker
        .instantiate(&mut store, &module)
        .unwrap()
        .start(&mut store)
        .unwrap();
    // Fuel lives in the exported `"fuel"` global (the register-allocatable placement). Seed it to
    // this run's budget so the OutOfFuel differential bounds at the same point as the oracle; the
    // legacy `env`-cell write above is now moot (kept so the cross-tier scratch layout is intact).
    if let Some(g) = instance.get_global(&store, "fuel") {
        g.set(&mut store, Val::I64(fuel as i64)).unwrap();
    }
    let mapped = m.memory.map_or(0, |mc| mc.size());
    support::seed_identity_pte(&mut store, &memory, &instance, WIN_BASE, mapped);
    let f = instance.get_func(&store, "f0").expect("f0 exported");

    let mut params = vec![Val::I32(WIN_BASE as i32), Val::I32(ENV_PTR as i32)];
    for (t, a) in m.funcs[0].params.iter().zip(args) {
        params.push(match (t, a) {
            (temen_ir::ValType::I32, Value::I32(v)) => Val::I32(*v),
            (temen_ir::ValType::I64, Value::I64(v)) => Val::I64(*v),
            _ => panic!("arg/type mismatch"),
        });
    }
    let mut results: Vec<Val> = m.funcs[0]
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
                    Some(TrapCode::IndirectCallToNull | TrapCode::BadSignature) => {
                        TrapKind::IndirectCall
                    }
                    other => panic!("unexpected wasm trap: {other:?} ({e})"),
                }
            };
            Outcome::Trap(kind)
        }
    }
}

/// Parse + verify a kernel, then differential-run it over `args` (each as the single i64 param
/// unless the kernel takes none). Plenty of fuel by default; `fuel` overrides for the fuel test.
/// Both control-flow lowerings run: structured, and the dispatcher that irreducible control flow
/// and split functions fall back to.
fn diff(name: &str, src: &str, sweep: &[i64], fuel: u64) {
    let m = parse(name, src);
    let lowerings = [
        ("structured", compile_module(&m)),
        ("dispatcher", with_dispatcher_only(|| compile_module(&m))),
    ];
    let arity = m.funcs[0].params.len();
    let sweeps: Vec<Vec<Value>> = if arity == 0 {
        vec![vec![]]
    } else {
        sweep.iter().map(|a| vec![Value::I64(*a)]).collect()
    };
    for (lowering, wasm) in &lowerings {
        let wasm = wasm
            .as_ref()
            .unwrap_or_else(|e| panic!("{name}: emit ({lowering}): {e}"));
        for args in &sweeps {
            let want = oracle(&m, args, fuel);
            let got = wasm_run(&m, wasm, args, fuel);
            assert_eq!(
                want, got,
                "{name}: MISCOMPILE ({lowering}) for args {args:?}"
            );
        }
    }
}

/// [`diff`] over [`ARGS`] for a test of what memory holds, which first asserts that the oracle runs
/// `src` to the end: if every run trapped (say, on an address in the NULL guard), there would be no
/// data to compare.
fn diff_data(name: &str, src: &str) {
    let ran = oracle(&parse(name, src), &[Value::I64(1)], FUEL);
    assert!(
        matches!(ran, Outcome::Vals(_)),
        "{name} runs to the end: {ran:?}"
    );
    diff(name, src, ARGS, FUEL);
}

fn parse(name: &str, src: &str) -> temen_ir::Module {
    let m = temen_text::parse_module(src).unwrap_or_else(|e| panic!("{name}: {e}"));
    temen_verify::verify_module(&m).unwrap_or_else(|e| panic!("{name}: verify: {e:?}"));
    m
}

const ARGS: &[i64] = &[0, 1, 2, 5, 64, 1000, -1, -1000, 100_000, i64::MIN, i64::MAX];
const FUEL: u64 = 100_000_000;

/// The §ROI "alu" i64-LCG recurrence — loops, wrapping mul/add, branches, block args.
const ALU: &str = r#"
func (i64) -> (i64) {
block 0 (v0: i64) {
  v1 = i64.const 0
  v2 = i64.const 0
  br 1(v0, v1, v2)
}
block 1 (v3: i64, v4: i64, v5: i64) {
  v6 = i64.lt_s v5 v3
  br_if v6 2(v3, v4, v5) 3(v4)
}
block 2 (v7: i64, v8: i64, v9: i64) {
  v10 = i64.const 6364136223846793005
  v11 = i64.mul v8 v10
  v12 = i64.const 1442695040888963407
  v13 = i64.add v11 v12
  v14 = i64.add v13 v9
  v15 = i64.const 1
  v16 = i64.add v9 v15
  br 1(v7, v14, v16)
}
block 3 (v17: i64) {
  return v17
  }
}
"#;

#[test]
fn alu() {
    diff("alu", ALU, ARGS, FUEL);
}

/// #2454 / #3496: the ALU recurrence in flat-SSA dominance form. The loop bound and the LCG
/// multiplier are defined in the entry block and used directly by the blocks below it, which reuse
/// the pool slots around them, so a cross-block value needs a pinned local of its own.
const ALU_CAPTURED: &str = r#"
func (i64) -> (i64) {
block 0 (v0: i64) {
  v1 = i64.const 0
  v2 = i64.const 6364136223846793005
  br 1(v1, v1)
}
block 1 in 0 (v3: i64, v4: i64) {
  v6 = i64.lt_s v4 v0
  br_if v6 2() 3()
}
block 2 in 1 () {
  v10 = i64.mul v3 v2
  v11 = i64.const 1442695040888963407
  v12 = i64.add v10 v11
  v13 = i64.add v12 v4
  v14 = i64.const 1
  v15 = i64.add v4 v14
  br 1(v13, v15)
}
block 3 in 1 () {
  v18 = i64.add v3 v0
  return v18
  }
}
"#;

#[test]
fn alu_captured() {
    diff("alu_captured", ALU_CAPTURED, ARGS, FUEL);
}

/// A standalone `atomic.fence` is a pure ordering barrier — observably a no-op when no other agent
/// shares the memory. It must not perturb the surrounding computation (the result stays `arg + 1`),
/// and over an unshared memory the wasm-JIT emits nothing for it.
const FENCE: &str = r#"
func (i64) -> (i64) {
block 0 (v0: i64) {
  atomic.fence
  v1 = i64.const 1
  v2 = i64.add v0 v1
  return v2
  }
}
"#;

#[test]
fn atomic_fence() {
    diff("atomic_fence", FENCE, ARGS, FUEL);
}

/// Multi-function direct call in the loop body (the env threading + result plumbing).
const CALL: &str = r#"
func (i64) -> (i64) {
block 0 (v0: i64) {
  v1 = i64.const 0
  v2 = i64.const 0
  br 1(v0, v1, v2)
}
block 1 (v3: i64, v4: i64, v5: i64) {
  v6 = i64.lt_s v5 v3
  br_if v6 2(v3, v4, v5) 3(v4)
}
block 2 (v7: i64, v8: i64, v9: i64) {
  v10 = call 1 (v8, v9)
  v11 = i64.const 1
  v12 = i64.add v9 v11
  br 1(v7, v10, v12)
}
block 3 (v13: i64) {
  return v13
  }
}
func (i64, i64) -> (i64) {
block 0 (v0: i64, v1: i64) {
  v2 = i64.add v0 v1
  return v2
  }
}
"#;

#[test]
fn call() {
    diff("call", CALL, ARGS, FUEL);
}

/// **Tail calls** (`return_call`): the entry tail-calls a helper, which tail-**recurses** — exercising
/// both a same-tier tail call to another function and a tail call to self. Each lowers to a native
/// `return_call` (frame-reusing), so the emitted result must equal the interpreter's `sum(0..=n)`.
/// Positive sweep: a negative/huge `n` would spin the decrement forever (fuel-trap on both tiers —
/// parity, but vacuous); the positive values exercise the actual computation.
const TAILCALL: &str = r#"
func (i64) -> (i64) {
block 0 (v0: i64) {
  vacc = i64.const 0
  return_call 1 (v0, vacc)
  }
}
func (i64, i64) -> (i64) {
block 0 (vn: i64, vacc: i64) {
  vz = i64.const 0
  vcmp = i64.eq vn vz
  br_if vcmp 1(vacc) 2(vn, vacc)
}
block 1 (vr: i64) {
  return vr
}
block 2 (vn2: i64, vacc2: i64) {
  vsum = i64.add vacc2 vn2
  vone = i64.const 1
  vnm1 = i64.sub vn2 vone
  return_call 1 (vnm1, vsum)
  }
}
"#;

#[test]
fn tailcall() {
    diff("tailcall", TAILCALL, &[0, 1, 2, 3, 10, 50, 1000], FUEL);
}

/// **True TCO — the O(1)-stack proof.** Same recurrence, driven to a depth (1,000,000) far past any
/// non-tail-call wasm call stack: a `call` + `return` lowering would grow the frame per level and
/// **stack-overflow** here, but a native `return_call` reuses the frame, so it completes in constant
/// space — exactly like the interpreter's frame-reusing tail call. Parity at this depth is only
/// achievable with real TCO, so this fails closed if the lowering ever regresses to call + return.
#[test]
fn tailcall_deep_is_constant_stack() {
    // sum(0..=1_000_000) = 500000500000 — well within i64, so the result is exact (not a wrap).
    diff("tailcall_deep", TAILCALL, &[1_000_000], FUEL);
}

/// Store→load through the confined window every iteration (mask + guard on the hot path).
const MEM: &str = r#"
memory 16
func (i64) -> (i64) {
block 0 (v0: i64) {
  v1 = i64.const 0
  v2 = i64.const 0
  br 1(v0, v1, v2)
}
block 1 (v3: i64, v4: i64, v5: i64) {
  v6 = i64.lt_s v5 v3
  br_if v6 2(v3, v4, v5) 3(v4)
}
block 2 (v7: i64, v8: i64, v9: i64) {
  v10 = i64.const 8
  i64.store v10 v8
  v11 = i64.load v10
  v12 = i64.add v11 v9
  v13 = i64.const 1
  v14 = i64.add v9 v13
  br 1(v7, v12, v14)
}
block 3 (v15: i64) {
  return v15
  }
}
"#;

#[test]
fn mem() {
    diff("mem", MEM, ARGS, FUEL);
}

/// Narrow stores + sign/zero-extending narrow loads (every width through the confinement).
const MEM_NARROW: &str = r#"
memory 16
func (i64) -> (i64) {
block 0 (v0: i64) {
  v1 = i64.const 3
  i64.store8 v1 v0
  v2 = i64.const 40
  i64.store16 v2 v0
  v3 = i64.const 80
  i64.store32 v3 v0
  v4 = i64.load8_s v1
  v5 = i64.load8_u v1
  v6 = i64.load16_s v2
  v7 = i64.load16_u v2
  v8 = i64.load32_s v3
  v9 = i64.load32_u v3
  v10 = i64.add v4 v5
  v11 = i64.add v6 v7
  v12 = i64.add v8 v9
  v13 = i64.add v10 v11
  v14 = i64.add v13 v12
  return v14
  }
}
"#;

#[test]
fn mem_narrow() {
    diff("mem_narrow", MEM_NARROW, ARGS, FUEL);
}

/// A store far past the window: the mask folds it into the reserved domain and the guard check
/// faults it — both engines must agree on WHICH addresses fault (the §4 contract).
const MEM_OOB: &str = r#"
memory 16
func (i64) -> (i64) {
block 0 (v0: i64) {
  i64.store v0 v0
  v1 = i64.load v0
  return v1
  }
}
"#;

#[test]
fn mem_oob() {
    // In-window, boundary-straddling (65536-7..65536-1), past the reservation (2^40 + 8 — under
    // trap-confinement this faults; the old wrap model aliased it to byte 8), and far outside —
    // the sweep crosses the window bound on both sides.
    let probe: &[i64] = &[
        0,
        8,
        65528,
        65529,
        65535,
        65536,
        65537,
        1 << 20,
        (1i64 << 40) + 8,
        -1,
        -8,
        i64::MIN,
    ];
    diff("mem_oob", MEM_OOB, probe, FUEL);
}

// ---- bulk memory (D62): `mem.fill`/`mem.copy`/`mem.move` → `memory.fill`/`memory.copy` ------------
// The lowering's whole-span confinement is the security hinge, so these differentials cover both
// in-window correctness (the fill/copy actually happened, and only the intended bytes) and the
// out-of-window / zero-length trap agreement (both engines must fault on the SAME spans, §4).

/// `memset(G+16, arg&0xff, 40)` past the 16 KiB NULL guard `G`, then read the first + last filled byte
/// and the byte just past the span (which must stay 0): proves `memory.fill` wrote exactly
/// `[G+16, G+56)`.
const MEMFILL: &str = r#"
memory 16
func (i64) -> (i64) {
block 0 (v0: i64) {
  v1 = i64.const 16400
  v2 = i32.wrap_i64 v0
  v3 = i64.const 40
  mem.fill v1 v2 v3
  v4 = i64.const 16400
  v5 = i64.load8_u v4
  v6 = i64.const 16439
  v7 = i64.load8_u v6
  v8 = i64.const 16440
  v9 = i64.load8_u v8
  v10 = i64.add v5 v7
  v11 = i64.add v10 v9
  return v11
  }
}
"#;

#[test]
fn memfill() {
    diff_data("memfill", MEMFILL);
}

/// `memcpy(G+64, G, 8)` after seeding `mem[G..G+8] = arg`, past the NULL guard `G`: the copied i64
/// read back from the destination must equal `arg` (non-overlapping copy).
const MEMCOPY: &str = r#"
memory 16
func (i64) -> (i64) {
block 0 (v0: i64) {
  v1 = i64.const 16384
  i64.store v1 v0
  v2 = i64.const 16448
  v3 = i64.const 16384
  v4 = i64.const 8
  mem.copy v2 v3 v4
  v5 = i64.load v2
  return v5
  }
}
"#;

#[test]
fn memcopy() {
    diff_data("memcopy", MEMCOPY);
}

/// `memmove(G+4, G, 16)` over an **overlapping** source/dest (both spans seeded with `arg`), past the
/// NULL guard `G`: the read-back must match the overlap-safe result — `memory.copy` and the
/// interpreter's snapshotting copy agree.
const MEMMOVE: &str = r#"
memory 16
func (i64) -> (i64) {
block 0 (v0: i64) {
  v1 = i64.const 16384
  i64.store v1 v0
  v2 = i64.const 16392
  i64.store v2 v0
  v3 = i64.const 16388
  v4 = i64.const 16384
  v5 = i64.const 16
  mem.move v3 v4 v5
  v6 = i64.load v3
  return v6
  }
}
"#;

#[test]
fn memmove() {
    diff_data("memmove", MEMMOVE);
}

/// The span boundary for a bulk op: `memset(arg, 0xab, 8)` swept across the window edge. Both engines
/// must fault on exactly the spans that leave `[0, 65536)` — the whole-span analogue of `mem_oob`.
const MEMFILL_OOB: &str = r#"
memory 16
func (i64) -> (i64) {
block 0 (v0: i64) {
  v1 = i32.const 171
  v2 = i64.const 8
  mem.fill v0 v1 v2
  v3 = i64.const 0
  v4 = i64.load8_u v3
  return v4
  }
}
"#;

/// `memcpy(arg, 0, 8)` — the **destination** span swept across the edge (source fixed in-window).
const MEMCOPY_OOB_DST: &str = r#"
memory 16
func (i64) -> (i64) {
block 0 (v0: i64) {
  v1 = i64.const 0
  v2 = i64.const 8
  mem.copy v0 v1 v2
  v3 = i64.load8_u v1
  return v3
  }
}
"#;

/// `memcpy(0, arg, 8)` — the **source** span swept across the edge (dest fixed in-window): the copy
/// confines both spans, so an escaping source must fault too.
const MEMCOPY_OOB_SRC: &str = r#"
memory 16
func (i64) -> (i64) {
block 0 (v0: i64) {
  v1 = i64.const 0
  v2 = i64.const 8
  mem.copy v1 v0 v2
  v3 = i64.load8_u v1
  return v3
  }
}
"#;

/// The span probe: in-window, exactly touching the edge (`[65528, 65536)`), straddling it
/// (`[65529, 65537)`), and far past — plus negative wraps.
const SPAN_PROBE: &[i64] = &[
    0,
    8,
    100,
    65528,
    65529,
    65535,
    65536,
    65537,
    1 << 20,
    (1i64 << 40),
    -1,
    -8,
    i64::MIN,
];

#[test]
fn memfill_oob() {
    diff("memfill_oob", MEMFILL_OOB, SPAN_PROBE, FUEL);
}

#[test]
fn memcopy_oob() {
    diff("memcopy_oob_dst", MEMCOPY_OOB_DST, SPAN_PROBE, FUEL);
    diff("memcopy_oob_src", MEMCOPY_OOB_SRC, SPAN_PROBE, FUEL);
}

/// A **zero-length** bulk op touches no byte, so it must be a no-op even at a wild address — never a
/// fault — matching the interpreter's `len == 0` short-circuit. `arg` (the base) is swept across and
/// far past the window; both engines must return the sentinel `7` for every base, none trapping.
const MEMFILL_ZERO: &str = r#"
memory 16
func (i64) -> (i64) {
block 0 (v0: i64) {
  v1 = i32.const 255
  v2 = i64.const 0
  mem.fill v0 v1 v2
  v3 = i64.const 7
  return v3
  }
}
"#;

/// Same zero-length no-op contract for `memory.copy` (both spans wild, `len == 0`).
const MEMCOPY_ZERO: &str = r#"
memory 16
func (i64) -> (i64) {
block 0 (v0: i64) {
  v1 = i64.const 0
  mem.copy v0 v0 v1
  v2 = i64.const 7
  return v2
  }
}
"#;

#[test]
fn bulk_zero_len_never_traps() {
    diff("memfill_zero", MEMFILL_ZERO, SPAN_PROBE, FUEL);
    diff("memcopy_zero", MEMCOPY_ZERO, SPAN_PROBE, FUEL);
}

/// #2099 — bulk ops of a constant `n` bytes, past the NULL guard at `G`: seed `[G, G+80)` from the
/// argument, `mem.move` over spans that overlap forward and backward, `mem.copy` to a disjoint span,
/// `mem.fill` with a byte above `0xff`, then fold `[G, G+120)` (every byte the ops wrote, and those
/// around them) into the result.
fn short_bulk_src(n: u64) -> String {
    let at = |off: u64| temen_ir::module_null_guard() + off;
    let mut s = String::from("memory 16\nfunc (i64) -> (i64) {\nblock 0 (v0: i64) {\n");
    for k in 0..10 {
        s += &format!(
            "  vk{k} = i64.const {}\n  vm{k} = i64.mul v0 vk{k}\n  va{k} = i64.const {}\n  i64.store va{k} vm{k}\n",
            2 * k + 1,
            at(8 * k)
        );
    }
    s += &format!(
        "  vn = i64.const {n}
  vs0 = i64.const {}
  vd0 = i64.const {}
  mem.move vd0 vs0 vn
  vs1 = i64.const {}
  vd1 = i64.const {}
  mem.move vd1 vs1 vn
  vs2 = i64.const {}
  vd2 = i64.const {}
  mem.copy vd2 vs2 vn
  vf = i32.const 421
  vd3 = i64.const {}
  mem.fill vd3 vf vn
  vh0 = i64.const 0
",
        at(1),
        at(4),
        at(9),
        at(2),
        at(40),
        at(81),
        at(43)
    );
    for k in 0..15 {
        s += &format!(
            "  vp{k} = i64.const {}\n  vw{k} = i64.load vp{k}\n  vc{k} = i64.const 31\n  vx{k} = i64.mul vh{k} vc{k}\n  vh{} = i64.add vx{k} vw{k}\n",
            at(8 * k),
            k + 1
        );
    }
    s + "  return vh15\n  }\n}\n"
}

/// Every word shape of a short bulk op — 8-byte words, a 4/2/1-byte tail — and the first length past
/// the limit, which takes `memory.copy`/`memory.fill`.
const SHORT_BULK_LENS: [u64; 12] = [1, 2, 3, 4, 7, 8, 13, 16, 24, 31, 32, 33];

#[test]
fn short_bulk_ops_match_the_oracle() {
    for n in SHORT_BULK_LENS {
        diff_data(&format!("short_bulk_{n}"), &short_bulk_src(n));
    }
}

/// #3446 — under SoftMMU, bulk ops route through the shared `$softmmu_memcopy`/`$softmmu_memfill`
/// helpers (which handle non-contiguous physical frames and `repeat=2` mirrored circular queues),
/// so callers emit zero inline `MemoryCopy`/`MemoryFill` instructions regardless of length.
#[test]
fn short_bulk_ops_route_through_softmmu_helpers() {
    let f0_bulk_ops = |n: u64| {
        let wasm = compile_module(&parse("short_bulk", &short_bulk_src(n))).expect("emit");
        let mut ops = Vec::new();
        for payload in wasmparser::Parser::new(0).parse_all(&wasm) {
            if let wasmparser::Payload::CodeSectionEntry(body) = payload.expect("parses") {
                let mut r = body.get_operators_reader().expect("operators");
                while !r.eof() {
                    let op = format!("{:?}", r.read().expect("operator"));
                    let name = op.split([' ', '{']).next().unwrap_or_default().to_string();
                    if name.starts_with("Memory") {
                        ops.push(name);
                    }
                }
                break; // inspect f0 only (helpers follow after emitted funcs)
            }
        }
        ops
    };
    assert!(f0_bulk_ops(32).is_empty(), "32 bytes: calls SoftMMU helper");
    assert!(f0_bulk_ops(33).is_empty(), "33 bytes: calls SoftMMU helper");
}

/// The name of every operator in `wasm`'s code section, in order (`I64Load`, `MemoryCopy`, …).
fn op_names(wasm: &[u8]) -> Vec<String> {
    let mut ops = Vec::new();
    for payload in wasmparser::Parser::new(0).parse_all(wasm) {
        if let wasmparser::Payload::CodeSectionEntry(body) = payload.expect("parses") {
            let mut r = body.get_operators_reader().expect("operators");
            while !r.eof() {
                let op = format!("{:?}", r.read().expect("operator"));
                ops.push(op.split([' ', '{']).next().unwrap_or_default().to_string());
            }
        }
    }
    ops
}

/// `memset(base, 0xc8, len)` — both the base and the length are function params, so the sweep drives
/// the span confinement directly.
const MASK_FILL: &str = r#"
memory 16
func (i64, i64) -> (i64) {
block 0 (v0: i64, v1: i64) {
  v2 = i32.const 200
  mem.fill v0 v2 v1
  v3 = i64.const 12345
  return v3
  }
}
"#;

/// `memcpy(base, base, len)` — exercises the copy's *two* span checks (both anchored at `base`) over
/// the swept `(base, len)`.
const MASK_COPY: &str = r#"
memory 16
func (i64, i64) -> (i64) {
block 0 (v0: i64, v1: i64) {
  mem.copy v0 v0 v1
  v2 = i64.const 12345
  return v2
  }
}
"#;

/// A deterministic pseudo-random sweep of `(base, len)` over the bulk-op **span confinement** — the
/// security hinge fuzzed as its own unit (CLAUDE.md: "fuzz the confinement-masking lowering as its own
/// unit — it is the security hinge"). For every span the emitted `memory.fill`/`memory.copy` must
/// agree with the interpreter oracle: it faults **iff** the interpreter's `confine_span` faults, and
/// returns the sentinel otherwise. Bases and lengths cluster around the window edge (65536) and cross
/// it, with far-OOB and wrapped-negative values, so the trap boundary is probed from both sides.
#[test]
fn bulk_span_masking_sweep() {
    let fill = temen_text::parse_module(MASK_FILL).unwrap();
    temen_verify::verify_module(&fill).unwrap();
    let fill_wasm = compile_module(&fill).unwrap();
    let copy = temen_text::parse_module(MASK_COPY).unwrap();
    temen_verify::verify_module(&copy).unwrap();
    let copy_wasm = compile_module(&copy).unwrap();

    // Anchor points to jitter around; the backed window is `[0, 65536)`.
    const ANCHORS: &[i64] = &[
        0,
        1,
        8,
        4096,
        32768,
        65528,
        65536,
        65537,
        1 << 20,
        1 << 40,
        -1,
    ];
    // xorshift64 — deterministic, no external rng dependency.
    let mut s: u64 = 0x9E37_79B9_7F4A_7C15;
    let mut next = || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        s
    };
    let jitter = |a: i64, r: u64| a.wrapping_add((r % 33) as i64).wrapping_sub(16);

    for _ in 0..3000 {
        let base = jitter(ANCHORS[next() as usize % ANCHORS.len()], next());
        let len = jitter(ANCHORS[next() as usize % ANCHORS.len()], next());
        let args = [Value::I64(base), Value::I64(len)];
        for (name, m, wasm) in [
            ("mask_fill", &fill, &fill_wasm),
            ("mask_copy", &copy, &copy_wasm),
        ] {
            let want = oracle(m, &args, FUEL);
            let got = wasm_run(m, wasm, &args, FUEL);
            assert_eq!(want, got, "{name}: MISCOMPILE for base={base} len={len}");
        }
    }
}

/// div/rem for both signednesses: /0 traps, INT_MIN/-1 traps div_s but not rem_s.
const DIVREM: &str = r#"
func (i64) -> (i64) {
block 0 (v0: i64) {
  v1 = i64.const -1
  v2 = i64.div_s v0 v1
  v3 = i64.const 7
  v4 = i64.rem_s v2 v3
  v5 = i64.div_u v4 v3
  v6 = i64.rem_u v0 v3
  v7 = i64.add v5 v6
  return v7
  }
}
"#;

#[test]
fn divrem() {
    diff("divrem", DIVREM, ARGS, FUEL);
}

/// Division by an argument — zero and the overflow pair land in the sweep.
const DIVARG: &str = r#"
func (i64) -> (i64) {
block 0 (v0: i64) {
  v1 = i64.const -9223372036854775808
  v2 = i64.div_s v1 v0
  return v2
  }
}
"#;

#[test]
fn divarg() {
    diff("divarg", DIVARG, ARGS, FUEL);
}

/// Shifts/rotates (amounts mod bitwidth), bit ops, clz/ctz/popcnt, i32↔i64 conversions,
/// unsigned compares, select, eqz — the scalar long tail on both widths.
const BITS: &str = r#"
func (i64) -> (i64) {
block 0 (v0: i64) {
  v1 = i64.const 13
  v2 = i64.shl v0 v1
  v3 = i64.const 17
  v4 = i64.shr_u v0 v3
  v5 = i64.xor v2 v4
  v6 = i64.const 71
  v7 = i64.rotl v5 v6
  v8 = i64.rotr v0 v1
  v9 = i64.or v7 v8
  v10 = i64.clz v9
  v11 = i64.ctz v9
  v12 = i64.popcnt v9
  v13 = i32.wrap_i64 v9
  v14 = i32.clz v13
  v15 = i32.const 3
  v16 = i32.shr_s v14 v15
  v17 = i64.extend_i32_u v16
  v18 = i64.extend_i32_s v13
  v19 = i64.lt_u v18 v0
  v20 = i64.extend_i32_u v19
  v21 = i64.eqz v9
  v22 = i64.extend_i32_s v21
  v23 = i64.add v10 v11
  v24 = i64.add v23 v12
  v25 = i64.add v24 v17
  v26 = i64.add v25 v20
  v27 = i64.add v26 v22
  v28 = i64.ge_u v27 v0
  v29 = select v28 v27 v18
  v30 = i64.extend8_s v27
  v31 = i64.extend16_s v27
  v32 = i64.extend32_s v27
  v33 = i64.add v30 v31
  v34 = i64.add v33 v32
  v35 = i64.add v34 v29
  return v35
  }
}
"#;

#[test]
fn bits() {
    diff("bits", BITS, ARGS, FUEL);
}

/// br_table dispatch — each arm carries different block args (the per-edge landing blocks).
const BRTABLE: &str = r#"
func (i64) -> (i64) {
block 0 (v0: i64) {
  v1 = i32.wrap_i64 v0
  v2 = i64.const 100
  v3 = i64.const 200
  br_table v1 [1(v2), 2(v3), 1(v3)] 3(v0, v0)
}
block 1 (v4: i64) {
  v5 = i64.const 1
  v6 = i64.add v4 v5
  return v6
}
block 2 (v7: i64) {
  v8 = i64.const 2
  v9 = i64.add v7 v8
  return v9
}
block 3 (v10: i64, v11: i64) {
  v12 = i64.add v10 v11
  return v12
  }
}
"#;

#[test]
fn brtable() {
    diff("brtable", BRTABLE, &[0, 1, 2, 3, 100, -1, i64::MIN], FUEL);
}

/// A self-branch that PERMUTES its own params — the reverse-pop edge protocol's regression test
/// (naive in-order local.set would compute fib wrong).
const SWAP: &str = r#"
func (i64) -> (i64) {
block 0 (v0: i64) {
  v1 = i64.const 0
  v2 = i64.const 1
  br 1(v0, v1, v2)
}
block 1 (v3: i64, v4: i64, v5: i64) {
  v6 = i64.const 0
  v7 = i64.gt_s v3 v6
  br_if v7 2(v3, v4, v5) 3(v4)
}
block 2 (v8: i64, v9: i64, v10: i64) {
  v11 = i64.const -1
  v12 = i64.add v8 v11
  v13 = i64.add v9 v10
  br 1(v12, v10, v13)
}
block 3 (v14: i64) {
  return v14
  }
}
"#;

#[test]
fn swap_params() {
    diff("swap_params", SWAP, &[0, 1, 2, 3, 10, 50, 90], FUEL);
}

/// Two loops nested, the inner one leaving both ways: `continue` the outer loop from inside the
/// inner one, and `break` out of both to the exit, which the outer loop's own exit joins.
const NESTED_LOOPS: &str = r#"
func (i64) -> (i64) {
block 0 (v0: i64) {
  v1 = i64.const 31
  v2 = i64.and v0 v1
  v3 = i64.const 0
  br 1(v2, v3, v3)
}
block 1 (v4: i64, v5: i64, v6: i64) {
  v7 = i64.lt_s v5 v4
  v8 = i64.const 0
  br_if v7 2(v4, v5, v8, v6) 6(v6)
}
block 2 (v9: i64, v10: i64, v11: i64, v12: i64) {
  v13 = i64.lt_s v11 v10
  br_if v13 3(v9, v10, v11, v12) 5(v9, v10, v12)
}
block 3 (v14: i64, v15: i64, v16: i64, v17: i64) {
  v18 = i64.mul v15 v16
  v19 = i64.const 7
  v20 = i64.rem_u v18 v19
  v21 = i64.const 3
  v22 = i64.eq v20 v21
  v23 = i64.const 1
  v24 = i64.add v15 v23
  br_if v22 1(v14, v24, v17) 4(v14, v15, v16, v17)
}
block 4 (v25: i64, v26: i64, v27: i64, v28: i64) {
  v29 = i64.const 13
  v30 = i64.eq v27 v29
  v31 = i64.xor v26 v27
  v32 = i64.add v28 v31
  v33 = i64.const 1
  v34 = i64.add v27 v33
  br_if v30 6(v28) 2(v25, v26, v34, v32)
}
block 5 (v35: i64, v36: i64, v37: i64) {
  v38 = i64.const 3
  v39 = i64.mul v37 v38
  v40 = i64.add v39 v36
  v41 = i64.const 1
  v42 = i64.add v36 v41
  br 1(v35, v42, v40)
}
block 6 (v43: i64) {
  return v43
  }
}
"#;

#[test]
fn nested_loops() {
    diff(
        "nested_loops",
        NESTED_LOOPS,
        &[0, 1, 2, 5, 13, 14, 20, 31, -1],
        FUEL,
    );
}

/// A state machine: a loop whose header `br_table`s over the state, every arm retreating to it.
const STATE_MACHINE: &str = r#"
func (i64) -> (i64) {
block 0 (v0: i64) {
  v1 = i64.const 255
  v2 = i64.and v0 v1
  v3 = i64.const 0
  br 1(v2, v3, v3)
}
block 1 (v4: i64, v5: i64, v6: i64) {
  v7 = i64.const 0
  v8 = i64.eq v4 v7
  br_if v8 6(v6) 2(v4, v5, v6)
}
block 2 (v9: i64, v10: i64, v11: i64) {
  v12 = i32.wrap_i64 v10
  br_table v12 [3(v9, v11), 4(v9, v11), 5(v9, v11)] 5(v9, v11)
}
block 3 (v13: i64, v14: i64) {
  v15 = i64.const 1
  v16 = i64.sub v13 v15
  v17 = i64.add v14 v15
  br 1(v16, v15, v17)
}
block 4 (v18: i64, v19: i64) {
  v20 = i64.const 1
  v21 = i64.sub v18 v20
  v22 = i64.const 2
  v23 = i64.mul v19 v22
  br 1(v21, v22, v23)
}
block 5 (v24: i64, v25: i64) {
  v26 = i64.const 1
  v27 = i64.sub v24 v26
  v28 = i64.xor v25 v24
  v29 = i64.const 0
  br 1(v27, v29, v28)
}
block 6 (v30: i64) {
  return v30
  }
}
"#;

#[test]
fn state_machine() {
    diff(
        "state_machine",
        STATE_MACHINE,
        &[0, 1, 2, 3, 7, 100, 255, -1],
        FUEL,
    );
}

/// Irreducible: a loop of two blocks, each of which the entry can enter first. No nesting of
/// `block`s and `loop`s expresses it, so it runs under the dispatcher.
const IRREDUCIBLE: &str = r#"
func (i64) -> (i64) {
block 0 (v0: i64) {
  v1 = i64.const 63
  v2 = i64.and v0 v1
  v3 = i64.const 64
  v4 = i64.and v0 v3
  v5 = i64.const 0
  v6 = i64.ne v4 v5
  br_if v6 2(v2, v5) 1(v2, v5)
}
block 1 (v7: i64, v8: i64) {
  v9 = i64.const 0
  v10 = i64.eq v7 v9
  v11 = i64.const 1
  v12 = i64.sub v7 v11
  v13 = i64.const 3
  v14 = i64.mul v8 v13
  v15 = i64.add v14 v11
  br_if v10 3(v8) 2(v12, v15)
}
block 2 (v16: i64, v17: i64) {
  v18 = i64.const 0
  v19 = i64.eq v16 v18
  v20 = i64.const 1
  v21 = i64.sub v16 v20
  v22 = i64.const 5
  v23 = i64.add v17 v22
  br_if v19 3(v17) 1(v21, v23)
}
block 3 (v24: i64) {
  return v24
  }
}
"#;

#[test]
fn irreducible() {
    diff(
        "irreducible",
        IRREDUCIBLE,
        &[0, 1, 2, 7, 63, 64, 65, 127, -1, i64::MIN],
        FUEL,
    );
}

/// A block the entry cannot reach, branching into the live code: the function keeps the dispatcher.
const DEAD_BLOCK: &str = r#"
func (i64) -> (i64) {
block 0 (v0: i64) {
  br 2(v0)
}
block 1 (v1: i64) {
  br 2(v1)
}
block 2 (v2: i64) {
  v3 = i64.const 1
  v4 = i64.add v2 v3
  return v4
  }
}
"#;

#[test]
fn dead_block() {
    diff("dead_block", DEAD_BLOCK, ARGS, FUEL);
}

/// Irreducible control flow, or a block the entry cannot reach, emits the dispatcher whichever
/// lowering is asked for; control flow that nests emits differently.
#[test]
fn the_dispatcher_runs_what_does_not_nest() {
    let dispatches = |name, src| {
        let m = parse(name, src);
        let dispatched = with_dispatcher_only(|| compile_module(&m)).unwrap();
        compile_module(&m).unwrap() == dispatched
    };
    assert!(dispatches("irreducible", IRREDUCIBLE));
    assert!(dispatches("dead_block", DEAD_BLOCK));
    assert!(!dispatches("nested_loops", NESTED_LOOPS));
}

/// Guest `unreachable` → the same trap kind on both engines.
const UNREACH: &str = r#"
func (i64) -> (i64) {
block 0 (v0: i64) {
  unreachable
  }
}
"#;

#[test]
fn unreachable_traps() {
    diff("unreachable", UNREACH, &[0], FUEL);
}

/// An infinite loop must exhaust fuel on both tiers. The wasm tier debits per dispatcher
/// iteration (coarser than the interpreter's per-op debit — a §5 bound, not an observable), so
/// both trap `OutOfFuel`, at different instruction counts.
const SPIN: &str = r#"
func (i64) -> (i64) {
block 0 (v0: i64) {
  br 1(v0)
}
block 1 (v1: i64) {
  v2 = i64.const 1
  v3 = i64.add v1 v2
  br 1(v3)
  }
}
"#;

#[test]
fn out_of_fuel() {
    diff("out_of_fuel", SPIN, &[0], 100_000);
}

/// **A host that refills the fuel counter runs on** (#1954): emitted code calls `env.trap(OUT_OF_FUEL)`
/// when its counter goes negative and aborts only if the counter is *still* negative after the call,
/// so a host that refills the `"fuel"` export inside the call (a JSPI host giving its embedder a turn
/// there) gets the frame back, and the run ends as the oracle's does with ample fuel. With `b` units
/// per refill a run of `C` safepoints refills exactly `C / (b + 1)` times: the debit that went
/// negative is the slice's last. A host that only records the code still traps (`fuel_parity_exact`).
#[test]
fn a_host_that_refills_fuel_runs_on() {
    for (name, src, arg) in [("alu", ALU, 40i64), ("call", CALL, 25i64)] {
        let m = temen_text::parse_module(src).unwrap_or_else(|e| panic!("{name}: {e}"));
        temen_verify::verify_module(&m).unwrap_or_else(|e| panic!("{name}: verify: {e:?}"));
        let wasm = compile_module(&m).unwrap_or_else(|e| panic!("{name}: emit: {e}"));
        let args = vec![Value::I64(arg)];
        let want = oracle(&m, &args, FUEL);
        let mut fuel = FUEL;
        temen_interp::run(&m, 0, &args, &mut fuel).expect("the oracle completes");
        let consumed = FUEL - fuel;
        for b in [1u64, 3, 7] {
            let engine = Engine::default();
            let module = WModule::new(&engine, &wasm).expect("emitted wasm must validate");
            let mut store: Store<u64> = Store::new(&engine, 0);
            let pages = 2 + m.memory.map_or(0, |mc| (mc.size() >> 16) as u32);
            let memory = Memory::new(&mut store, MemoryType::new(pages, None)).unwrap();
            let mut linker: Linker<u64> = Linker::new(&engine);
            linker.define("env", "memory", memory).unwrap();
            linker
                .func_wrap("env", "trap", move |mut c: Caller<'_, u64>, code: i32| {
                    assert_eq!(code, TRAP_OUT_OF_FUEL, "only fuel runs out here");
                    *c.data_mut() += 1;
                    let g = c.get_export("fuel").and_then(|e| e.into_global()).unwrap();
                    g.set(&mut c, Val::I64(b as i64)).unwrap();
                })
                .unwrap();
            linker
                .func_wrap::<_, ()>(
                    "env",
                    "call_interp",
                    |_: Caller<'_, u64>, _: i32, _: i32| unreachable!("fully in-subset"),
                )
                .unwrap();
            let instance = linker
                .instantiate(&mut store, &module)
                .unwrap()
                .start(&mut store)
                .unwrap();
            let g = instance.get_global(&store, "fuel").expect("fuel exported");
            g.set(&mut store, Val::I64(b as i64)).unwrap();
            let f = instance.get_func(&store, "f0").expect("f0 exported");
            let params = [
                Val::I32(WIN_BASE as i32),
                Val::I32(ENV_PTR as i32),
                Val::I64(arg),
            ];
            let mut results = [Val::I64(0)];
            f.call(&mut store, &params, &mut results)
                .unwrap_or_else(|e| panic!("{name}: refilled every {b}: {e}"));
            let Val::I64(got) = results[0] else {
                panic!("{name}: non-i64 result")
            };
            assert_eq!(Outcome::Vals(vec![Value::I64(got)]), want, "{name}: b={b}");
            assert_eq!(
                *store.data(),
                consumed / (b + 1),
                "{name}: refills with {b} per refill over {consumed} safepoints"
            );
        }
    }
}

/// **Exact fuel parity** (INVARIANTS.md #9). The wasm tier charges at the *same* IR safepoints as
/// the tree-walk oracle — one per function entry, one per taken back-edge — so for *any* budget it
/// completes-or-traps identically, not merely "both eventually trap on an infinite loop". Measure
/// the oracle's exact consumption at a bounded arg, then pin the wasm's complete↔`OutOfFuel` boundary
/// to it (and check agreement across a window straddling the boundary). `alu` exercises back-edge
/// safepoints; `call` (a loop that calls a leaf every iteration) exercises function-entry safepoints
/// too — the two charge kinds that used to be metered as a coarser once-per-dispatch-iteration debit.
#[test]
fn fuel_parity_exact() {
    for (name, src, arg) in [("alu", ALU, 40i64), ("call", CALL, 25i64)] {
        let m = temen_text::parse_module(src).unwrap_or_else(|e| panic!("{name}: {e}"));
        temen_verify::verify_module(&m).unwrap_or_else(|e| panic!("{name}: verify: {e:?}"));
        let wasm = compile_module(&m).unwrap_or_else(|e| panic!("{name}: emit: {e}"));
        let args = vec![Value::I64(arg)];

        // The oracle's exact consumption at this arg (fuel is decremented in place).
        let mut fuel = FUEL;
        assert!(
            temen_interp::run(&m, 0, &args, &mut fuel).is_ok(),
            "{name}: oracle should complete with ample fuel"
        );
        let consumed = FUEL - fuel;
        assert!(
            consumed > 4,
            "{name}: consumption {consumed} too small to test a boundary"
        );

        // Straddle the boundary: oracle and wasm must agree exactly (complete vs OutOfFuel) at every
        // budget — the strong form of parity, impossible under the old per-dispatch-iteration metering.
        for b in (consumed - 3)..=(consumed + 3) {
            assert_eq!(
                oracle(&m, &args, b),
                wasm_run(&m, &wasm, &args, b),
                "{name}: fuel parity mismatch at budget {b} (oracle consumes {consumed})"
            );
        }
        // And the flip is at the identical budget on the wasm tier.
        assert!(
            matches!(wasm_run(&m, &wasm, &args, consumed), Outcome::Vals(_)),
            "{name}: wasm should complete at exactly {consumed}"
        );
        assert_eq!(
            wasm_run(&m, &wasm, &args, consumed - 1),
            Outcome::Trap(TrapKind::OutOfFuel),
            "{name}: wasm should trap OutOfFuel at {consumed}-1"
        );
    }
}

/// Multi-result returns end-to-end (wasm multi-value + reverse result pops at the call site).
const MULTI: &str = r#"
func (i64) -> (i64) {
block 0 (v0: i64) {
  v1, v2 = call 1 (v0)
  v3 = i64.sub v1 v2
  return v3
  }
}
func (i64) -> (i64, i64) {
block 0 (v0: i64) {
  v1 = i64.const 3
  v2 = i64.mul v0 v1
  v3 = i64.const 10
  v4 = i64.add v0 v3
  return v2, v4
  }
}
"#;

#[test]
fn multi_value() {
    diff("multi_value", MULTI, ARGS, FUEL);
}

/// i32-typed params/results across the call boundary (wrap/extend at the edges, i32 arithmetic).
const I32FN: &str = r#"
func (i64) -> (i64) {
block 0 (v0: i64) {
  v1 = i32.wrap_i64 v0
  v2 = call 1 (v1)
  v3 = i64.extend_i32_s v2
  return v3
  }
}
func (i32) -> (i32) {
block 0 (v0: i32) {
  v1 = i32.const 1103515245
  v2 = i32.mul v0 v1
  v3 = i32.const 12345
  v4 = i32.add v2 v3
  v5 = i32.const 16
  v6 = i32.shr_u v4 v5
  v7 = i32.xor v4 v6
  return v7
  }
}
"#;

#[test]
fn i32_fn() {
    diff("i32_fn", I32FN, ARGS, FUEL);
}

/// Interesting f64 bit patterns (fed as the i64 arg, reinterpreted to f64 inside): ±0, ±1, ±inf,
/// a quiet NaN, min/max subnormal + normal, and π-ish — the corners where a backend could diverge
/// (NaN propagation, rounding, min/max-of-NaN).
const F64_BITS: &[i64] = &[
    0x0000_0000_0000_0000u64 as i64, // +0.0
    0x8000_0000_0000_0000u64 as i64, // -0.0
    0x3FF0_0000_0000_0000u64 as i64, // 1.0
    0xBFF0_0000_0000_0000u64 as i64, // -1.0
    0x7FF0_0000_0000_0000u64 as i64, // +inf
    0xFFF0_0000_0000_0000u64 as i64, // -inf
    0x7FF8_0000_0000_0000u64 as i64, // quiet NaN
    0x0000_0000_0000_0001u64 as i64, // smallest subnormal
    0x4009_21FB_5444_2D18u64 as i64, // ~π
    0x4059_0000_0000_0000u64 as i64, // 100.0
];

/// f64 arithmetic / unary / compare / reinterpret cast: reinterpret the i64 arg to f64, run
/// `add`/`sub`/`mul`/`div`/`min`/`max`/`sqrt`/`abs`/`neg` + an `lt` compare, reinterpret the result
/// back to i64 **bits**, and fold in the compare — so the differential is exact (NaN payloads and
/// rounding must match wasm↔interpreter).
const F64_ARITH: &str = r#"
func (i64) -> (i64) {
block 0 (v0: i64) {
  vf = f64.reinterpret_i64 v0
  va = f64.add vf vf
  vb = f64.mul vf va
  vc = f64.div vb vf
  vd = f64.sub vc vf
  ve = f64.sqrt vd
  vg = f64.abs ve
  vh = f64.neg vg
  vi = f64.min vh vf
  vj = f64.max vi vf
  vk = f64.copysign vj vf
  vcmp = f64.lt vk vf
  vcmp64 = i64.extend_i32_u vcmp
  vbits = i64.reinterpret_f64 vk
  vr = i64.add vbits vcmp64
  return vr
  }
}
"#;

#[test]
fn f64_arith() {
    diff("f64_arith", F64_ARITH, F64_BITS, FUEL);
}

/// Conversions: i64→f64 (`convert`, signed+unsigned via the low/high halves), f64→i64 saturating
/// (`trunc_sat`) and f32 round-trip (`demote`/`promote`). Result is i64 bits, exact.
const F64_CONV: &str = r#"
func (i64) -> (i64) {
block 0 (v0: i64) {
  vs = f64.convert_i64_s v0
  vu = f64.convert_i64_u v0
  vsum = f64.add vs vu
  vf32 = f32.demote_f64 vsum
  vback = f64.promote_f32 vf32
  vsat = i64.trunc_sat_f64_s vback
  v32 = i32.wrap_i64 v0
  vc32 = f64.convert_i32_s v32
  vc32bits = i64.reinterpret_f64 vc32
  vr = i64.add vsat vc32bits
  return vr
  }
}
"#;

#[test]
fn f64_conv() {
    diff("f64_conv", F64_CONV, ARGS, FUEL);
}

/// f64→i64 **trapping** conversion (`i64.trunc_f64_s`): traps on NaN / out-of-range, so the JIT must
/// trap exactly where the interpreter does. Fed the same f64 bit patterns (inf/NaN trap).
const F64_TRUNC_TRAP: &str = r#"
func (i64) -> (i64) {
block 0 (v0: i64) {
  vf = f64.reinterpret_i64 v0
  vi = i64.trunc_f64_s vf
  return vi
  }
}
"#;

#[test]
fn f64_trunc_trap() {
    diff("f64_trunc_trap", F64_TRUNC_TRAP, F64_BITS, FUEL);
}

/// `call.dyn` through the identity funcref table: a loop dispatches to `func1` (double) or
/// `func2` (+100) by index parity, exercising `ref.func`-style integer funcrefs, the masked table
/// index, wasm's signature check, and env/arg/result threading through the indirect edge. Three
/// funcs ⇒ a 4-slot table (slot 3 null); the computed index is always 1 or 2, so it never traps.
const CALL_INDIRECT: &str = r#"
func (i64) -> (i64) {
block 0 (v0: i64) {
  v1 = i64.const 0
  v2 = i64.const 0
  br 1(v0, v1, v2)
}
block 1 (v3: i64, v4: i64, v5: i64) {
  v6 = i64.lt_s v5 v3
  br_if v6 2(v3, v4, v5) 3(v4)
}
block 2 (v7: i64, v8: i64, v9: i64) {
  v10 = i64.const 1
  v11 = i64.and v9 v10
  v12 = i64.const 1
  v13 = i64.add v11 v12
  v14 = i32.wrap_i64 v13
  v15 = call.dyn (i64) -> (i64) v14 (v9)
  v16 = i64.add v8 v15
  v17 = i64.const 1
  v18 = i64.add v9 v17
  br 1(v7, v16, v18)
}
block 3 (v19: i64) {
  return v19
  }
}
func (i64) -> (i64) {
block 0 (v0: i64) {
  v1 = i64.const 2
  v2 = i64.mul v0 v1
  return v2
  }
}
func (i64) -> (i64) {
block 0 (v0: i64) {
  v1 = i64.const 100
  v2 = i64.add v0 v1
  return v2
  }
}
"#;

#[test]
fn call_indirect() {
    diff(
        "call.dyn",
        CALL_INDIRECT,
        &[0, 1, 2, 5, 64, 1000, -1, 100_000],
        FUEL,
    );
}

/// The **null-slot** trap: the index (the arg) selects any of the 4 table slots; slot 3 is empty
/// padding (only 3 funcs), so an index masking to 3 must trap `IndirectCallType` on both engines —
/// exactly where the interpreter's `TABLE_EMPTY` check fires. Indices masking to 0 re-enter `func0`
/// with the fixed inner arg 5 (both engines recurse identically), so results still match.
const CALL_INDIRECT_NULL: &str = r#"
func (i64) -> (i64) {
block 0 (v0: i64) {
  v1 = i32.wrap_i64 v0
  v2 = i64.const 5
  v3 = call.dyn (i64) -> (i64) v1 (v2)
  return v3
  }
}
func (i64) -> (i64) {
block 0 (v0: i64) {
  v1 = i64.const 2
  v2 = i64.mul v0 v1
  return v2
  }
}
func (i64) -> (i64) {
block 0 (v0: i64) {
  v1 = i64.const 100
  v2 = i64.add v0 v1
  return v2
  }
}
"#;

#[test]
fn call_indirect_null_trap() {
    diff(
        "call_indirect_null_trap",
        CALL_INDIRECT_NULL,
        &[1, 2, 3, 5, 6, 7, -1],
        FUEL,
    );
}

/// The **signature-mismatch** trap: `call.dyn` declares `(i32) -> (i32)` but index 1 selects
/// `func1`, whose real signature is `(i64) -> (i64)`. wasm's built-in type check (the §3c type-id
/// check) traps `BadSignature`; the interpreter traps `IndirectCallType` — one bucket, both trap.
const CALL_INDIRECT_BADSIG: &str = r#"
func (i64) -> (i64) {
block 0 (v0: i64) {
  v1 = i64.const 1
  v2 = i32.wrap_i64 v1
  v3 = i32.wrap_i64 v0
  v4 = call.dyn (i32) -> (i32) v2 (v3)
  v5 = i64.extend_i32_s v4
  return v5
  }
}
func (i64) -> (i64) {
block 0 (v0: i64) {
  v1 = i64.const 2
  v2 = i64.mul v0 v1
  return v2
  }
}
"#;

#[test]
fn call_indirect_badsig_trap() {
    diff(
        "call_indirect_badsig_trap",
        CALL_INDIRECT_BADSIG,
        &[0, 1, 42],
        FUEL,
    );
}

/// Everything the tier must REFUSE (fail-closed): the op families a later slice will route to the
/// interpreter. A module containing any of them is Unsupported as a whole.
#[test]
fn fail_closed() {
    for (name, src) in [
        (
            // Core v128 ops (including synthesized `i16x8.dot_i8x16_s`, #3507) are in-subset;
            // relaxed-SIMD FMA (`f64x2.fma`) still fails closed.
            "simd_fma",
            "func (i64) -> (i64) {\nblock 0 (v0: i64) {\n  v1 = i64x2.splat v0\n  v2 = f64x2.fma v1 v1 v1\n  v3 = i64x2.extract_lane 0 v2\n  return v3\n  }\n}\n",
        ),
        (
            // scalar `fma` has no core-wasm opcode (relaxed-SIMD only), so it stays interpreter-tier.
            "fma",
            "func (f64) -> (f64) {\nblock 0 (v0: f64) {\n  v1 = f64.fma v0 v0 v0\n  return v1\n  }\n}\n",
        ),
        (
            "fiber",
            "func () -> (i64) {\nblock 0 () {\n  v0 = ref.func 1\n  v1 = i64.const 0\n  v2 = cont.new v0 v1\n  v3 = i64.const 7\n  v4, v5 = cont.resume v2 v3\n  return v5\n  }\n}\nfunc (i64, i64) -> (i64) {\nblock 0 (vsp: i64, varg: i64) {\n  return varg\n  }\n}\n",
        ),
        (
            "threads",
            "memory 16\nfunc () -> (i64) {\nblock 0 () {\n  v0 = i64.const 0\n  v1 = thread.spawn 1 v0 v0\n  v2_st, v2 = thread.join v1\n  return v2\n  }\n}\nfunc (i64, i64) -> (i64) {\nblock 0 (vsp: i64, v0: i64) {\n  v1 = i64.const 0\n  return v1\n  }\n}\n",
        ),
        // (`tailcall` was here — `return_call`/`return_call.dyn` are now lowered; see `fn tailcall`.)
    ] {
        let m = temen_text::parse_module(src).unwrap_or_else(|e| panic!("{name}: {e}"));
        temen_verify::verify_module(&m).unwrap_or_else(|e| panic!("{name}: verify: {e:?}"));
        assert!(
            compile_module(&m).is_err(),
            "{name}: must be Unsupported on the wasm tier (slice 1)"
        );
    }
}

// ---- §12 atomics over an unshared memory ---------------------------------------------------------
// No other agent can touch an unshared memory, so an atomic op is observably identical to its plain
// load/(rmw)/store sequence — which is exactly what the emitter lowers it to there (with the
// interpreter's natural-align trap). Over a shared memory it emits the hardware atomic, which `wasmi`
// cannot run; `shared_memory_atomics_are_hardware_ops` pins that encoding. These differentials pin
// the value semantics (old returned, new written) for load/store/rmw/cmpxchg, and the confinement +
// alignment trap boundary (the security hinge — atomics additionally trap on a misaligned effective
// address, which plain loads/stores do not).

/// Atomic address probe: aligned and **misaligned** offsets (for both the 4- and 8-byte widths),
/// exactly at / straddling / past the 64 KiB window edge, plus negative wraps. Both engines must trap
/// iff the effective address is out of `[0, mapped - width]` **or** not naturally aligned.
const ATOMIC_ADDR_PROBE: &[i64] = &[
    0,
    1,
    2,
    3,
    4,
    5,
    7,
    8,
    12,
    16,
    100,
    101,
    65528,
    65532,
    65535,
    65536,
    65537,
    65540,
    1 << 20,
    -1,
    -4,
    -8,
    i64::MIN,
];

/// `*(i32*)addr` as an atomic load — width 4, so it faults on `addr % 4 != 0` or `addr + 4 > 65536`.
const ATOMIC_LOAD32: &str = r#"
memory 16
func (i64) -> (i32) {
block 0 (v0: i64) {
  v1 = i32.atomic.load v0
  return v1
  }
}
"#;

/// `*(i64*)addr` as an atomic load — width 8, so it faults on `addr % 8 != 0` or `addr + 8 > 65536`.
const ATOMIC_LOAD64: &str = r#"
memory 16
func (i64) -> (i64) {
block 0 (v0: i64) {
  v1 = i64.atomic.load v0
  return v1
  }
}
"#;

/// A store then atomic load at the same swept address — confinement/alignment must match on the store
/// too (both faults surface identically), and the round-tripped value proves the store landed.
const ATOMIC_STORE_ROUNDTRIP: &str = r#"
memory 16
func (i64) -> (i64) {
block 0 (v0: i64) {
  v1 = i64.const 12345
  i64.atomic.store v0 v1
  v2 = i64.atomic.load v0
  return v2
  }
}
"#;

#[test]
fn atomic_confine_and_align() {
    diff("atomic_load32", ATOMIC_LOAD32, ATOMIC_ADDR_PROBE, FUEL);
    diff("atomic_load64", ATOMIC_LOAD64, ATOMIC_ADDR_PROBE, FUEL);
    diff(
        "atomic_store_roundtrip",
        ATOMIC_STORE_ROUNDTRIP,
        ATOMIC_ADDR_PROBE,
        FUEL,
    );
}

/// A sweep that includes the cmpxchg seed (100) so the compare-succeeds branch is exercised.
const ATOMIC_VAL_SWEEP: &[i64] = &[0, 1, 100, -1, 7, 255, i64::MIN, i64::MAX];

#[test]
fn atomic_rmw_value_semantics() {
    // For each RMW op: seed *8 = 100, rmw with the swept operand (returns the **old** value and writes
    // op(old, operand)), then read back the **new** value; return old + new. The interpreter oracle and
    // the emitted wasm must agree for every op and operand.
    for op in ["add", "sub", "and", "or", "xor", "xchg"] {
        let src = format!(
            "memory 16\n\
             func (i64) -> (i64) {{\n\
             block 0 (v0: i64) {{\n\
             \x20 v1 = i64.const 8\n\
             \x20 v2 = i64.const 100\n\
             \x20 i64.atomic.store v1 v2\n\
             \x20 v3 = i64.atomic.rmw.{op} v1 v0\n\
             \x20 v4 = i64.atomic.load v1\n\
             \x20 v5 = i64.add v3 v4\n\
             \x20 return v5\n\
               }}\n\
             }}\n"
        );
        diff(&format!("atomic_rmw_{op}"), &src, ATOMIC_VAL_SWEEP, FUEL);
    }
}

/// cmpxchg: seed *8 = 100; compare-exchange against the swept `expected` with replacement 999; read
/// back; return old + current. The compare-succeeds path (expected == 100) and the leave-unchanged
/// path must both match the oracle.
const ATOMIC_CMPXCHG: &str = r#"
memory 16
func (i64) -> (i64) {
block 0 (v0: i64) {
  v1 = i64.const 8
  v2 = i64.const 100
  i64.atomic.store v1 v2
  v3 = i64.const 999
  v4 = i64.atomic.cmpxchg v1 v0 v3
  v5 = i64.atomic.load v1
  v6 = i64.add v4 v5
  return v6
  }
}
"#;

#[test]
fn atomic_cmpxchg_value_semantics() {
    diff("atomic_cmpxchg", ATOMIC_CMPXCHG, ATOMIC_VAL_SWEEP, FUEL);
}

/// #2608 — over a **shared** memory each atomic is the threads proposal's own op, which `wasmi` cannot
/// run, so this pins the encoding instead: the emit validates with threads on, and the atomic
/// operators it holds are, in order, the ones the source names. Over an unshared memory it holds none.
#[test]
fn shared_memory_atomics_are_hardware_ops() {
    // Each width's atomics at address `v0`, with a value of that width, then a fence.
    let mut src = String::from(
        "memory 16\nfunc (i64) -> (i64) {\nblock 0 (v0: i64) {\n  v32 = i32.wrap_i64 v0\n",
    );
    let mut want = Vec::new();
    for (ty, val) in [("i32", "v32"), ("i64", "v0")] {
        let wide = ty.to_uppercase();
        let mut op = |text: String, name: &str| {
            src += &format!("  {text}\n");
            if name != "Load" {
                // #3547: SoftMMU write paths emit a cold `i32.atomic.rmw.or` on shared memory to
                // set `SOFTMMU_PTE_DIRTY` safely before mutating the target page.
                want.push("I32AtomicRmwOr".to_string());
            }
            want.push(format!("{wide}Atomic{name}"));
        };
        op(format!("v{ty}l = {ty}.atomic.load v0"), "Load");
        op(format!("{ty}.atomic.store v0 {val}"), "Store");
        for (rmw, name) in [
            ("add", "RmwAdd"),
            ("sub", "RmwSub"),
            ("and", "RmwAnd"),
            ("or", "RmwOr"),
            ("xor", "RmwXor"),
            ("xchg", "RmwXchg"),
        ] {
            op(format!("v{ty}{rmw} = {ty}.atomic.rmw.{rmw} v0 {val}"), name);
        }
        op(
            format!("v{ty}c = {ty}.atomic.cmpxchg v0 {val} {val}"),
            "RmwCmpxchg",
        );
        src += "  atomic.fence\n";
        want.push("AtomicFence".to_string());
    }
    src += "  return v0\n  }\n}\n";
    let m = parse("shared_atomics", &src);
    let atomics = |shared: bool| {
        let wasm = temen_wasm_jit::compile_module_with(&m, shared).expect("emit");
        let features = wasmparser::WasmFeatures::default() | wasmparser::WasmFeatures::THREADS;
        wasmparser::Validator::new_with_features(features)
            .validate_all(&wasm)
            .unwrap_or_else(|e| panic!("shared {shared}: the emit validates: {e}"));
        let mut ops = op_names(&wasm);
        ops.retain(|name| name.contains("Atomic"));
        ops
    };
    assert_eq!(
        atomics(true),
        want,
        "shared: each atomic is its hardware op"
    );
    assert!(atomics(false).is_empty(), "unshared: the plain sequence");
}

// ============================================================================================
// Slice 3 — confinement-check ELISION (WASM_AOT.md). When the address is provably in-window
// (`temen_ir::bounds::in_window` over the tracked upper bound), the emitter drops the bounds-trap
// branch but ALWAYS keeps the `& MASK` clamp. These kernels build addresses from the ops `ub_of`
// models — `& K` (bounded by K), `* W`, const, extend — so the elision path actually fires, and
// the differential proves it stays trap/value-identical to the interpreter oracle. (The other
// memory kernels use unbounded function-arg addresses, so they only exercise the un-elided path.)

/// `(v0 & 4095) * 8` — bounded by 32760; a width-8 access tops at 32768 ≤ 65536, so it ELIDES.
/// Store then load the same slot: returns `v0` for every input, matching the oracle.
const ELIDE_INDEX: &str = r#"
memory 16
func (i64) -> (i64) {
block 0 (v0: i64) {
  vk = i64.const 4095
  vi = i64.and v0 vk
  vw = i64.const 8
  va = i64.mul vi vw
  i64.store va v0
  vr = i64.load va
  return vr
  }
}
"#;

#[test]
fn elide_bounded_index_roundtrip() {
    // Huge / negative inputs still mask to an in-window slot; the elided access must read what the
    // oracle's (masked) access reads — never a fault, never a different byte.
    let probe: &[i64] = &[
        0,
        1,
        8,
        4095,
        4096,
        100_000,
        1 << 20,
        1 << 40,
        -1,
        i64::MIN,
        i64::MAX,
    ];
    diff("elide_index", ELIDE_INDEX, probe, FUEL);
}

/// `(v0 & 65535)` with a **1-byte** access tops at exactly 65536 == mapped → ELIDES at the very top
/// boundary (the off-by-one an unsound `in_window` would get wrong). Returns the low byte of `v0`.
const ELIDE_TOP_BYTE: &str = r#"
memory 16
func (i64) -> (i64) {
block 0 (v0: i64) {
  vk = i64.const 65535
  va = i64.and v0 vk
  i64.store8 va v0
  vr = i64.load8_u va
  return vr
  }
}
"#;

#[test]
fn elide_top_byte_boundary() {
    let probe: &[i64] = &[0, 255, 65534, 65535, 65536, 1 << 20, -1, i64::MIN, i64::MAX];
    diff("elide_top_byte", ELIDE_TOP_BYTE, probe, FUEL);
}

/// `(v0 & 65535)` with a **width-8** access tops at 65543 > 65536 → does NOT elide (the check stays).
/// Near the edge (masked addr in 65529..65535) both engines must fault; below, both succeed. This
/// pins that `in_window` accounts for `width` and does not wrongly elide.
const NOELIDE_WIDTH8_EDGE: &str = r#"
memory 16
func (i64) -> (i64) {
block 0 (v0: i64) {
  vk = i64.const 65535
  va = i64.and v0 vk
  i64.store va v0
  vr = i64.load va
  return vr
  }
}
"#;

#[test]
fn noelide_width8_at_edge_traps_like_oracle() {
    let probe: &[i64] = &[
        0,
        8,
        65527,
        65528,
        65529,
        65535,
        65536,
        1 << 40,
        -1,
        i64::MIN,
    ];
    diff("noelide_width8_edge", NOELIDE_WIDTH8_EDGE, probe, FUEL);
}

/// A block mixing an ELIDED bounded access (`v0 & 4095`) with a NON-elided arg access (`v0`): the
/// upper-bound map must keep the two straight — eliding the first must not touch the second's check,
/// which still faults for an out-of-window `v0`.
const ELIDE_MIX: &str = r#"
memory 16
func (i64) -> (i64) {
block 0 (v0: i64) {
  vk = i64.const 4095
  vi = i64.and v0 vk
  i64.store8 vi v0
  vld1 = i64.load8_u vi
  i64.store8 v0 vld1
  vld2 = i64.load8_u v0
  return vld2
  }
}
"#;

#[test]
fn elide_mixed_bounded_and_unbounded() {
    let probe: &[i64] = &[
        0,
        1,
        4095,
        4096,
        65535,
        65536,
        65537,
        1 << 40,
        -1,
        i64::MIN,
        i64::MAX,
    ];
    diff("elide_mix", ELIDE_MIX, probe, FUEL);
}

// Size proof that elision actually FIRES: two structurally identical kernels differing only in
// whether the address is provably bounded — `v0 & K` (bounded → elides) vs `v0 | K` (unbounded, since
// `ub_of` maps `Or` over an unknown to Top → no elide). The only codegen difference is the elided
// bounds-check, so the bounded kernel's emitted wasm must be strictly smaller.
#[test]
fn elision_actually_removes_bytes() {
    // Under SoftMMU (#3446), bounds and PTE checks are dynamic, while provably-aligned multi-byte
    // accesses (`& -8`) elide the cold page-crossing split branch and helper call.
    let aligned_src = r#"
memory 16
func (i64) -> (i64) {
block 0 (v0: i64) {
  vk = i64.const -8
  va = i64.and v0 vk
  i64.store va v0
  vr = i64.load va
  return vr
  }
}
"#;
    let unaligned_src = r#"
memory 16
func (i64) -> (i64) {
block 0 (v0: i64) {
  vk = i64.const 1
  va = i64.or v0 vk
  i64.store va v0
  vr = i64.load va
  return vr
  }
}
"#;
    let aligned = temen_text::parse_module(aligned_src).unwrap();
    temen_verify::verify_module(&aligned).unwrap();
    let unaligned = temen_text::parse_module(unaligned_src).unwrap();
    temen_verify::verify_module(&unaligned).unwrap();
    let aligned_wasm = compile_module(&aligned).unwrap();
    let unaligned_wasm = compile_module(&unaligned).unwrap();
    assert!(
        aligned_wasm.len() < unaligned_wasm.len(),
        "SoftMMU alignment split-check elision emitted no fewer bytes ({} vs {})",
        aligned_wasm.len(),
        unaligned_wasm.len()
    );
}

/// The elision path fuzzed as its own unit (CLAUDE.md: "fuzz the confinement-masking lowering as its
/// own unit … *or proven bounded*"). A deterministic sweep drives the mixed elided/non-elided kernel
/// and the width-8 edge kernel across inputs clustered around the window boundary; every one must
/// fault iff the oracle faults and return the oracle's value otherwise — so a mis-elision (wrong
/// bound, off-by-one width, or a desynced upper-bound map) is caught here, not in production.
#[test]
fn elision_boundary_sweep() {
    let mix = temen_text::parse_module(ELIDE_MIX).unwrap();
    temen_verify::verify_module(&mix).unwrap();
    let mix_wasm = compile_module(&mix).unwrap();
    let edge = temen_text::parse_module(NOELIDE_WIDTH8_EDGE).unwrap();
    temen_verify::verify_module(&edge).unwrap();
    let edge_wasm = compile_module(&edge).unwrap();

    const ANCHORS: &[i64] = &[
        0,
        1,
        255,
        4095,
        4096,
        32768,
        65528,
        65535,
        65536,
        65537,
        1 << 20,
        1 << 40,
        -1,
    ];
    let mut s: u64 = 0xD1B5_4A32_D192_ED03;
    let mut next = || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        s
    };
    let jitter = |a: i64, r: u64| a.wrapping_add((r % 33) as i64).wrapping_sub(16);
    for _ in 0..3000 {
        let v0 = jitter(ANCHORS[next() as usize % ANCHORS.len()], next());
        let args = [Value::I64(v0)];
        for (name, m, wasm) in [
            ("elide_mix", &mix, &mix_wasm),
            ("noelide_edge", &edge, &edge_wasm),
        ] {
            let want = oracle(m, &args, FUEL);
            let got = wasm_run(m, wasm, &args, FUEL);
            assert_eq!(want, got, "{name}: elision MISCOMPILE for v0={v0}");
        }
    }
}

/// Values whose live ranges are disjoint share a local (#2281): a block of thousands of short-lived
/// values needs a handful of locals, not one each. V8's baseline compiler walks every local at every
/// merge, so a nimsem function of 1,049 locals took 202 ms to compile, 40 KB of code. The block also
/// holds a value live across all of it, results nothing reads, and selects whose operands die at
/// them, and must still match the interpreter on both lowerings.
#[test]
fn a_long_block_reuses_its_locals() {
    let mut src = String::from("func (i64) -> (i64) {\nblock 0 (v0: i64) {\n  v1 = i64.const 7\n");
    let (mut prev, mut next) = (0, 2);
    for k in 0..2000 {
        let op = ["i64.add", "i64.mul", "i64.xor"][k % 3];
        src += &format!("  v{next} = {op} v{prev} v1\n");
        (prev, next) = (next, next + 1);
        if k % 7 == 0 {
            src += &format!("  v{next} = i64.const {k}\n"); // read by nothing
            next += 1;
        }
        if k % 11 == 0 {
            src += &format!("  v{next} = i64.lt_s v{prev} v0\n");
            src += &format!("  v{} = select v{next} v{prev} v1\n", next + 1);
            (prev, next) = (next + 1, next + 2);
        }
    }
    src += &format!("  v{next} = i64.add v{prev} v0\n  return v{next}\n}}\n}}\n");
    diff("long_block", &src, ARGS, FUEL);
    let m = parse("long_block", &src);
    for wasm in [
        compile_module(&m),
        with_dispatcher_only(|| compile_module(&m)),
    ] {
        let locals = max_declared_locals(&wasm.expect("emits"));
        assert!(locals < 32, "{locals} locals for a block of {next} values");
    }
}

/// The most locals any function body of `wasm` declares.
fn max_declared_locals(wasm: &[u8]) -> u64 {
    fn uleb(b: &[u8], i: &mut usize) -> u64 {
        let (mut r, mut s) = (0u64, 0);
        loop {
            let x = b[*i];
            *i += 1;
            r |= u64::from(x & 0x7f) << s;
            s += 7;
            if x < 0x80 {
                return r;
            }
        }
    }
    let (mut i, mut most) = (8, 0);
    while i < wasm.len() {
        let id = wasm[i];
        i += 1;
        let end = uleb(wasm, &mut i) as usize + i;
        if id == 10 {
            let mut j = i;
            for _ in 0..uleb(wasm, &mut j) {
                let body_end = uleb(wasm, &mut j) as usize + j;
                let mut k = j;
                let mut locals = 0;
                for _ in 0..uleb(wasm, &mut k) {
                    locals += uleb(wasm, &mut k);
                    k += 1; // the group's type
                }
                most = most.max(locals);
                j = body_end;
            }
        }
        i = end;
    }
    most
}
