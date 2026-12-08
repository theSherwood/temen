//! #2486 — what a guest does once per operation allocates nothing, on any engine: a capability
//! call, a call to a guest function, a fiber switch, a fiber's whole life.
//!
//! A counting allocator stands in for the global one, and each path runs at two sizes. What the
//! larger run allocates beyond the smaller is what its extra operations allocated; compiling and
//! setting up cancel out. The count is the calling thread's own, so tests running alongside don't
//! add to it, and every path here runs on the thread that calls it.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::sync::Arc;

use temen_ir::{cap_id, handles};
use temen_kernel::{CapOutcome, ContextId, DomainId, GuestMem};
use temen_runtime::{
    compile_bytecode, compile_cranelift, exit_values, run,
    std_caps::{StdPowerbox, STD_HANDLE_CLOCK},
    CapHandler, CapResult, GrantKind, InitialGrant, RunConfig, RunMode,
};

struct Counting;

thread_local! {
    static ALLOCATIONS: Cell<u64> = const { Cell::new(0) };
}

fn count() {
    // `try_with`: the thread may be tearing its locals down.
    let _ = ALLOCATIONS.try_with(|n| n.set(n.get() + 1));
}

// SAFETY: every call goes straight to `System`. The count is a thread-local `Cell` with no
// destructor, which never allocates.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        count();
        System.alloc(layout)
    }
    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        count();
        System.alloc_zeroed(layout)
    }
    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        count();
        System.realloc(ptr, layout, size)
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        System.dealloc(ptr, layout)
    }
}

#[global_allocator]
static COUNTING: Counting = Counting;

fn allocations() -> u64 {
    ALLOCATIONS.with(Cell::get)
}

const SMALL: i64 = 1_000;
const BIG: i64 = 11_000;

/// Allocations per operation of `run(n)`, which performs `n` of them.
fn per_op(mut run: impl FnMut(i64)) -> f64 {
    let start = allocations();
    run(SMALL);
    let small = allocations() - start;
    let start = allocations();
    run(BIG);
    let big = allocations() - start;
    (big as f64 - small as f64) / (BIG - SMALL) as f64
}

/// No path here allocates per operation. Compiling and setting up allocate about the same on
/// both runs, not exactly, so a run's count may differ by a few.
fn assert_free(what: &str, per_op: f64) {
    assert!(
        per_op.abs() < 0.01,
        "{what}: {per_op:.3} allocations per operation"
    );
}

fn module(src: &str) -> temen_ir::Module {
    let m = temen_text::parse_module(src).expect("parse");
    temen_verify::verify_module(&m).expect("verify");
    m
}

/// A loop of `n` iterations taking a handle and `n`. Each iteration runs `body`, which makes `v13`
/// from the handle `v9` and the iteration's count `v12`. `rest` holds the functions it calls.
fn each(body: &str, rest: &str) -> temen_ir::Module {
    module(&format!(
        "memory 16
func (i32, i64) -> (i64) {{
block 0 (v0: i32, v1: i64) {{
  v2 = i64.const 0
  v3 = i64.const 0
  br 1(v0, v1, v2, v3)
}}
block 1 (v4: i32, v5: i64, v6: i64, v7: i64) {{
  v8 = i64.ge_s v7 v5
  br_if v8 3(v6) 2(v4, v5, v6, v7)
}}
block 2 (v9: i32, v10: i64, v11: i64, v12: i64) {{
{body}
  v14 = i64.add v11 v13
  v15 = i64.const 1
  v16 = i64.add v12 v15
  br 1(v9, v10, v14, v16)
}}
block 3 (v17: i64) {{
  return v17
}}
}}
{rest}"
    ))
}

/// `Clock.now`, on the handle the loop takes.
fn clock_calls() -> temen_ir::Module {
    each("  v13 = call.cap 2 0 () -> (i64) v9()", "")
}

/// A host procedure's op 0, on the handle the loop takes.
fn proc_calls() -> temen_ir::Module {
    each("  v13 = call.cap 268435456 0 (i64) -> (i64) v9(v12)", "")
}

/// A call to a guest leaf.
fn guest_calls() -> temen_ir::Module {
    each(
        "  v13 = call 1 (v12)",
        "func (i64) -> (i64) {
block 0 (v0: i64) {
  v1 = i64.const 1
  v2 = i64.add v0 v1
  return v2
}
}",
    )
}

/// A fiber started and run to its return.
fn fiber_lives() -> temen_ir::Module {
    each(
        "  v20 = ref.func 1
  v21 = i64.const 0
  v22 = cont.new v20 v21
  v23, v13 = cont.resume v22 v12",
        "func (i64, i64) -> (i64) {
block 0 (vsp: i64, varg: i64) {
  return varg
}
}",
    )
}

/// A root that resumes one fiber `n` times; the fiber suspends forever.
fn fiber_switches() -> temen_ir::Module {
    module(
        "memory 16
func (i32, i64) -> (i64) {
block 0 (v0: i32, v1: i64) {
  v2 = ref.func 1
  v3 = i64.const 0
  v4 = cont.new v2 v3
  v5 = i64.const 0
  br 1(v4, v1, v5, v3)
}
block 1 (v6: i64, v7: i64, v8: i64, v9: i64) {
  v10 = i64.ge_s v8 v7
  br_if v10 3(v9) 2(v6, v7, v8, v9)
}
block 2 (v11: i64, v12: i64, v13: i64, v14: i64) {
  v15, v16 = cont.resume v11 v13
  v17 = i64.add v14 v16
  v18 = i64.const 1
  v19 = i64.add v13 v18
  br 1(v11, v12, v19, v17)
}
block 3 (v20: i64) {
  return v20
}
}
func (i64, i64) -> (i64) {
block 0 (vsp: i64, varg: i64) {
  br 1(varg)
}
block 1 (v0: i64) {
  v1 = suspend v0
  br 1(v1)
}
}",
    )
}

/// Zero-allocation host procedure answering `x + 1` via `CapResult::ReadyInline`.
struct AddOneCap;

impl CapHandler for AddOneCap {
    fn call(
        &self,
        _domain: DomainId,
        _ctx: ContextId,
        _handle: i32,
        _type_id: u32,
        _op: u32,
        args: &[i64],
        _mem: Option<&dyn GuestMem>,
    ) -> CapOutcome {
        CapOutcome::Ready(vec![args.first().copied().unwrap_or(0).wrapping_add(1)])
    }

    fn call_ex(
        &self,
        _domain: DomainId,
        _ctx: ContextId,
        _handle: i32,
        _type_id: u32,
        _op: u32,
        args: &[i64],
        _mem: Option<&dyn GuestMem>,
    ) -> CapResult {
        CapResult::ReadyInline(
            [
                args.first().copied().unwrap_or(0).wrapping_add(1),
                0,
                0,
                0,
                0,
                0,
                0,
                0,
            ],
            1,
        )
    }
}

/// The engines, each running module `m`'s loop `n` times on `temen-runtime`.
#[derive(Clone, Copy, Debug)]
enum Engine {
    Jit,
    Bytecode,
}

const ENGINES: [Engine; 2] = [Engine::Jit, Engine::Bytecode];

impl Engine {
    fn run(self, m: &temen_ir::Module, proc: bool) -> impl FnMut(i64) + '_ {
        let compiled = match self {
            Engine::Jit => compile_cranelift(m).expect("compile cranelift"),
            Engine::Bytecode => compile_bytecode(m).expect("compile bytecode"),
        };
        move |n| {
            let (caps, grant): (Arc<dyn CapHandler>, InitialGrant) = if proc {
                (
                    Arc::new(AddOneCap),
                    InitialGrant {
                        name: "proc".into(),
                        kind: GrantKind::Host {
                            type_id: cap_id::GUEST_IMPL_BASE,
                            inner_handle: 0,
                        },
                    },
                )
            } else {
                (
                    StdPowerbox::new(Vec::new()),
                    InitialGrant {
                        name: "clock".into(),
                        kind: GrantKind::Host {
                            type_id: cap_id::CLOCK,
                            inner_handle: STD_HANDLE_CLOCK,
                        },
                    },
                )
            };
            let handle = handles::pack(0, 1) as i32 as i64;
            let cfg = RunConfig {
                mode: match self {
                    Engine::Jit => RunMode::Parallel,
                    Engine::Bytecode => RunMode::Cooperative,
                },
                caps,
                initial_grants: vec![grant],
                ..RunConfig::default()
            };
            let out = run(compiled.clone(), 0, &[handle, n], cfg);
            assert!(
                exit_values(&out.exit).is_some(),
                "{self:?} ran the loop to its end: {:?}",
                out.exit
            );
        }
    }
}

#[test]
fn a_capability_call_allocates_nothing() {
    let (clock, proc) = (clock_calls(), proc_calls());
    for e in ENGINES {
        assert_free(&format!("{e:?} Clock.now"), per_op(e.run(&clock, false)));
        assert_free(&format!("{e:?} host procedure"), per_op(e.run(&proc, true)));
    }
}

#[test]
fn a_guest_call_allocates_nothing() {
    let m = guest_calls();
    for e in ENGINES {
        assert_free(&format!("{e:?} guest call"), per_op(e.run(&m, false)));
    }
}

#[test]
fn a_fiber_switch_allocates_nothing() {
    let m = fiber_switches();
    for e in ENGINES {
        assert_free(&format!("{e:?} fiber switch"), per_op(e.run(&m, false)));
    }
}

/// A fiber's life, started and run to its return: what a finished fiber held (its slot, its `Vm`,
/// its frames) serves the next, and its stack comes from the arena.
#[test]
fn a_fiber_life_allocates_nothing() {
    let m = fiber_lives();
    for e in ENGINES {
        assert_free(&format!("{e:?} fiber life"), per_op(e.run(&m, false)));
    }
}
