//! STAGE1.md item 6 — the **JIT pipeline**: two children running CONCURRENTLY, piped through a
//! granted `SharedRegion` + canonical-key futex — running the same program (`support/pipeline.rs`)
//! on both Bytecode and Cranelift via native `temen-runtime`. The parent mints a region, spawns
//! producer and consumer detached (op 17, each granted the region by name), and joins both.
//!
//! What this pins:
//! - **detached children are async** (D66): each runs as a task in its own window. With a 1-slot
//!   ring and 4 items, run-to-completion order deadlocks — the producer MUST park mid-stream and be
//!   woken by the consumer.
//! - **real aliasing into separate child windows**: each child `map`s the region into its OWN
//!   window, so parent-minted bytes are the same physical pages in both children.
//! - **canonical futex keys across windows**: `atomic.wait`/`notify` in different windows key on
//!   the backing identity and rendezvous.

#[path = "../../temen-interp/tests/support/pipeline.rs"]
mod pipeline;

use temen_ir::{handles, Module, DEFAULT_RESERVED_LOG2};
use temen_kernel::{ContextExit, Limits};
use temen_runtime::{
    compile_bytecode, compile_cranelift, run, GrantKind, InitialGrant, RunConfig, RunMode,
};

fn run_pipeline(parent: &Module, stages: &Module, cranelift: bool, mode: RunMode) -> ContextExit {
    let consumer = temen_ir::child_image_at(stages, 1).expect("the consumer's image");
    let (p_eng, s_eng, c_eng) = if cranelift {
        (
            compile_cranelift(parent).expect("compile parent cranelift"),
            compile_cranelift(stages).expect("compile stages cranelift"),
            compile_cranelift(&consumer).expect("compile consumer cranelift"),
        )
    } else {
        (
            compile_bytecode(parent).expect("compile parent bytecode"),
            compile_bytecode(stages).expect("compile stages bytecode"),
            compile_bytecode(&consumer).expect("compile consumer bytecode"),
        )
    };
    let args: [i64; 5] = std::array::from_fn(|i| handles::pack(i as u32, 1) as i32 as i64);
    let cfg = RunConfig {
        mode,
        reserved_size_log2: Some(DEFAULT_RESERVED_LOG2),
        initial_grants: vec![
            InitialGrant {
                name: "inst".into(),
                kind: GrantKind::Instantiator,
            },
            InitialGrant {
                name: "as".into(),
                kind: GrantKind::AddressSpace {
                    base: 0,
                    size: 1u64 << 17,
                },
            },
            InitialGrant {
                name: "stages".into(),
                kind: GrantKind::Module(s_eng),
            },
            InitialGrant {
                name: "budget".into(),
                kind: GrantKind::BudgetLimits(Limits {
                    mem: 2 << 17,
                    ..Limits::default()
                }),
            },
            InitialGrant {
                name: "consumer".into(),
                kind: GrantKind::Module(c_eng),
            },
        ],
        ..RunConfig::default()
    };
    run(p_eng, 0, &args, cfg).exit
}

#[test]
fn two_concurrent_jit_children_pipe_through_a_shared_region_ring() {
    // Nesting requires the child runner (`fiber_rt`); where unsupported the JIT declines child
    // spawns.
    if !temen_jit::fiber_supported() {
        return;
    }
    let (parent, stages) = pipeline::modules();

    assert_eq!(
        run_pipeline(&parent, &stages, false, RunMode::Cooperative),
        ContextExit::Returned(vec![410]),
        "bytecode cooperative reference"
    );
    assert_eq!(
        run_pipeline(&parent, &stages, false, RunMode::Parallel),
        ContextExit::Returned(vec![410]),
        "bytecode parallel reference"
    );
    let jo = run_pipeline(&parent, &stages, true, RunMode::Parallel);
    assert_eq!(
        jo,
        ContextExit::Returned(vec![410]),
        "jit: producer published 4 (park while full), consumer summed 10 (park while empty), \
         zero timeouts — a 1-slot ring across two child tasks, aliased into both windows; got {jo:?}"
    );
}
