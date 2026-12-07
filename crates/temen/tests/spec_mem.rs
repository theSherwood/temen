//! SPEC.md slice 5 — memory-op semantic vectors against the spec **window model**.
//! For every load/store/bulk row, run the window-boundary vector lattice on both
//! engines (native Bytecode via `temen-runtime` and Cranelift JIT via `temen-jit`)
//! and assert each matches the model: same loaded value, same trap kind, and
//! — on completing and faulting runs — a **byte-identical final window** (the spec-level
//! analogue of the §18 escape oracle, with the *expected* bytes computed by the model
//! rather than only cross-compared between backends).
//!
//! The model pins trap-confinement (§4): the whole access span,
//! computed without wraparound, must lie in `[NULL_GUARD, mapped)`; a wrapping effective
//! address faults rather than aliasing; zero-length bulk ops are no-ops even at wild
//! pointers; a faulting access mutates nothing.

use temen_jit::{compile, JitOutcome, TrapKind};
use temen_kernel::{ContextExit, Limits, Trap};
use temen_runtime::{compile_bytecode, run, Engine, RunConfig, RunMode};
use temen_spec::{
    mem_rows, mem_vectors_for, module_for_mem, MemRow, SpecTrap, SpecVal, MEM_LOG2, MEM_OFFSETS,
    MEM_SIZE,
};

const NULL_GUARD: u64 = temen_ir::POWERBOX_NULL_GUARD;

fn to_slot(v: SpecVal) -> i64 {
    match v {
        SpecVal::I32(x) => x as i64,
        SpecVal::I64(x) => x,
        SpecVal::F32(b) => b as i64,
        SpecVal::F64(b) => b as i64,
        SpecVal::V128(_) => unreachable!("no memory row takes a v128"),
    }
}

fn slot_matches(expected: SpecVal, slot: i64) -> bool {
    match expected {
        SpecVal::I32(e) => e == slot as i32,
        SpecVal::I64(e) => e == slot,
        // Pure moves — loads reproduce stored bits exactly, NaNs included.
        SpecVal::F32(e) => e == slot as u32,
        SpecVal::F64(e) => e == slot as u64,
        SpecVal::V128(_) => unreachable!("no memory row yields a v128"),
    }
}

/// The seeded window pattern (nonzero + varied, like the escape oracle's, so a wrong
/// or missing write shows up instead of hiding in zeroes).
fn init_window() -> Vec<u8> {
    (0..MEM_SIZE as usize)
        .map(|i| (i as u8).wrapping_mul(31) ^ 0xa5)
        .collect()
}

/// One vector on both engines against the model. `first_diff` keeps window
/// mismatch panics readable.
fn first_diff(a: &[u8], b: &[u8]) -> Option<usize> {
    if a.len() != b.len() {
        return Some(a.len().min(b.len()));
    }
    a.iter().zip(b).position(|(x, y)| x != y)
}

fn check_vector(
    row: &MemRow,
    bc_eng: &Engine,
    cm: &mut temen_jit::CompiledModule,
    offset: u64,
    vector: &[SpecVal],
    init: &[u8],
    model: &mut [u8], // scratch, reset from `init` here (reused to avoid re-alloc)
) {
    // The model outcome: expected value/trap + expected final window. Load rows never
    // mutate the window (`mutates == false`), so their per-backend window compares are
    // skipped — a load that corrupted memory would already fail the escape oracle.
    let mutates = row.result.is_none();
    model.copy_from_slice(init);
    let expected = (row.eval)(vector, offset, model);
    let ctx = |backend: &str, got: &dyn std::fmt::Debug| {
        format!(
            "spec-mem divergence [{backend}] op={} offset={offset:#x} vector={vector:?}\n \
             expected={expected:?}\n got={got:?}",
            row.id
        )
    };
    let win_ctx = |backend: &str, got: &[u8], want: &[u8]| {
        let i = first_diff(got, want).unwrap_or(0);
        format!(
            "spec-mem window mismatch [{backend}] op={} offset={offset:#x} vector={vector:?}\n \
             first diff at byte {i}: got {:?}, model {:?}",
            row.id,
            got.get(i),
            want.get(i)
        )
    };

    let slots: Vec<i64> = vector.iter().copied().map(to_slot).collect();

    // Native Bytecode via `temen-runtime`, fully-mapped 64 KiB window (`reserved_size_log2 = MEM_LOG2`).
    let cfg = RunConfig {
        mode: RunMode::Cooperative,
        reserved_size_log2: Some(MEM_LOG2),
        init_mem: Some(init.to_vec()),
        limits: Limits {
            fuel: 10_000,
            ..Limits::default()
        },
        ..RunConfig::default()
    };
    let bc_out = run(bc_eng.clone(), 0, &slots, cfg);
    match (&expected, &bc_out.exit) {
        (Ok(Some(e)), ContextExit::Returned(rs)) if rs.len() == 1 && slot_matches(*e, rs[0]) => {}
        (Ok(None), ContextExit::Returned(rs)) if rs.is_empty() => {}
        (Err(t), ContextExit::Trapped(tr)) if *tr == kernel_trap(*t) => {}
        _ => panic!("{}", ctx("bytecode", &bc_out.exit)),
    }
    if mutates {
        let bmem = bc_out
            .memory
            .as_ref()
            .expect("bytecode memory")
            .read_vec(NULL_GUARD, MEM_SIZE - NULL_GUARD)
            .expect("read bytecode window");
        assert!(
            bmem == model[NULL_GUARD as usize..],
            "{}",
            win_ctx("bytecode", &bmem, &model[NULL_GUARD as usize..])
        );
    }

    // Cranelift JIT. Bulk ops that overrun `mapped` inside the reservation now fault
    // up-front via the `probe_span` guard read (ISSUES.md I21, fixed) — including
    // `dst == src` and with no partial writes — so the JIT leg is pinned exactly like
    // the bytecode engine, no carve-out.
    let (out, jmem) = cm
        .run(&slots, Some(init), Some(0)) // the backed prefix
        .unwrap_or_else(|e| panic!("{}", ctx("jit", &e)));
    match (&expected, &out) {
        (Ok(Some(e)), JitOutcome::Returned(rs)) if rs.len() == 1 && slot_matches(*e, rs[0]) => {}
        (Ok(None), JitOutcome::Returned(rs)) if rs.is_empty() => {}
        (Err(t), JitOutcome::Trapped(k)) if *k == jit_trap(*t) => {}
        _ => panic!("{}", ctx("jit", &out)),
    }
    if mutates {
        assert!(
            jmem[NULL_GUARD as usize..model.len()] == model[NULL_GUARD as usize..],
            "{}",
            win_ctx(
                "jit",
                &jmem[NULL_GUARD as usize..model.len().min(jmem.len())],
                &model[NULL_GUARD as usize..]
            )
        );
    }
}

fn kernel_trap(t: SpecTrap) -> Trap {
    match t {
        SpecTrap::DivByZero => Trap::DivByZero,
        SpecTrap::IntOverflow => Trap::IntOverflow,
        SpecTrap::BadConversion => Trap::BadConversion,
        SpecTrap::MemoryFault => Trap::MemoryFault,
    }
}

fn jit_trap(t: SpecTrap) -> TrapKind {
    // The same trap on the shared wire code (#1735), not a second table.
    TrapKind::from_code(kernel_trap(t).code() as u32).expect("a trap kind")
}

#[test]
fn spec_mem_vectors_match_all_backends() {
    let init = init_window();
    // Work units = (row, offset) modules, spread over worker threads: each unit compiles once for
    // Bytecode and Cranelift and sweeps its full boundary lattice in parallel.
    let rows = mem_rows();
    let units: Vec<(usize, u64)> = rows
        .iter()
        .enumerate()
        .flat_map(|(i, row)| {
            let offsets: &[u64] = if row.has_offset { MEM_OFFSETS } else { &[0] };
            offsets.iter().map(move |&o| (i, o)).collect::<Vec<_>>()
        })
        .collect();
    let next = std::sync::atomic::AtomicUsize::new(0);
    let vectors_run = std::sync::atomic::AtomicUsize::new(0);
    let workers = std::thread::available_parallelism().map_or(4, |n| n.get().min(8));
    std::thread::scope(|s| {
        for _ in 0..workers {
            s.spawn(|| {
                // Rows carry non-Sync boxed closures; construction is cheap and
                // deterministic, so each worker builds its own copy and indexes it
                // with the shared unit list.
                let rows = mem_rows();
                let mut model = init.clone();
                loop {
                    let u = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    let Some(&(ri, offset)) = units.get(u) else {
                        return;
                    };
                    let row = &rows[ri];
                    let m = module_for_mem(row, offset);
                    temen::verify::verify_module(&m).unwrap_or_else(|e| {
                        panic!("spec mem module for {} fails verify: {e:?}", row.id)
                    });
                    let bc_eng = compile_bytecode(&m).unwrap_or_else(|e| {
                        panic!(
                            "spec mem module for {} fails bytecode compile: {e:?}",
                            row.id
                        )
                    });
                    let mut cm = compile(&m, 0).unwrap_or_else(|e| {
                        panic!("spec mem module for {} fails JIT compile: {e:?}", row.id)
                    });
                    for vector in mem_vectors_for(row) {
                        check_vector(row, &bc_eng, &mut cm, offset, &vector, &init, &mut model);
                        vectors_run.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    }
                }
            });
        }
    });
    let vectors_run = vectors_run.into_inner();
    assert!(
        vectors_run > 3_000,
        "suspiciously few spec memory vectors ran: {vectors_run}"
    );
}
