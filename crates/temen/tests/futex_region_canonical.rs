//! PROCESS.md S1b — **canonical-key futex** over a §13 `SharedRegion`. Two mappings of one region at
//! *different* window offsets alias the same bytes; the futex wait-queue must key on the region's
//! canonical `(backing, offset)` identity, not the window-absolute address, so a `notify` through one
//! alias wakes a waiter parked through the other. (Linux draws the same line: `FUTEX_PRIVATE` keys on
//! the virtual address, a shared futex on the backing page.)
//!
//! This isolates the **notify path** specifically — not the value path, which already works for
//! aliases (a store through one alias is visible through the other). The parent parks on the region
//! byte via **alias B** with the value left at its expected `0`, so *only* a `notify` can wake it; a
//! spawned child spin-`notify`s the *same region byte* via **alias A**. With canonical keys the two
//! aliases produce the same futex key and the parent is woken (`atomic.wait` → status `0`); without
//! them the notify misses, the parent never wakes, and the child spins to a fuel trap — so a
//! regression turns this from `Returned([0])` into a trap.

use temen_ir::handles;
use temen_kernel::{ContextExit, Limits, MemSpaceId};
use temen_runtime::{
    compile_bytecode, compile_cranelift, run, GrantKind, InitialGrant, RunConfig, RunMode,
    RuntimeSharedRegion,
};
use temen_text::parse_module;
use temen_verify::verify_module;

const SRC: &str = "memory 18\n\
func (i32) -> (i64) {\n\
block 0 (v0: i32) {\n\
  vps = call.cap 4 3 () -> (i64) v0 ()\n\
  vz = i64.const 0\n\
  vguard = i64.const 65536\n\
  vbo = i64.add vguard vps\n\
  vprot = i32.const 3\n\
  vm1 = call.cap 4 0 (i64, i64, i64, i32) -> (i64) v0 (vguard, vz, vps, vprot)\n\
  vm2 = call.cap 4 0 (i64, i64, i64, i32) -> (i64) v0 (vbo, vz, vps, vprot)\n\
  vchild = thread.spawn 1 vz vz\n\
  vexp = i32.const 0\n\
  vto = i64.const -1\n\
  vst = i32.atomic.wait vbo vexp vto\n\
  vjr_st, vjr = thread.join vchild\n\
  vst64 = i64.extend_i32_u vst\n\
  return vst64\n\
  }\n\
}\n\
func (i64, i64) -> (i64) {\n\
block 0 (vsp: i64, varg: i64) {\n\
  br 1()\n\
}\n\
block 1 () {\n\
  v0 = i64.const 65536\n\
  v1 = i32.const 1\n\
  vw = atomic.notify v0 v1\n\
  vzero = i32.const 0\n\
  vgt = i32.lt_u vzero vw\n\
  br_if vgt 2() 1()\n\
}\n\
block 2 () {\n\
  v7 = i64.const 7\n\
  return v7\n\
  }\n\
}\n";

#[test]
fn notify_through_alias_wakes_waiter_on_the_other() {
    let m = parse_module(SRC).expect("parse");
    verify_module(&m).expect("verify");

    let bc = compile_bytecode(&m).expect("compile bytecode");
    let jit =
        temen_jit::fiber_supported().then(|| compile_cranelift(&m).expect("compile cranelift"));
    let h = handles::pack(0, 1) as i32 as i64;

    // Run several times across Cooperative Bytecode, Parallel Bytecode, and Cranelift to exercise
    // different real-pool interleavings; every run must wake (status 0).
    for iter in 0..8 {
        for (label, eng, mode) in [
            ("bytecode-coop", bc.clone(), RunMode::Cooperative),
            ("bytecode-par", bc.clone(), RunMode::Parallel),
        ]
        .into_iter()
        .chain(jit.clone().map(|j| ("cranelift", j, RunMode::Parallel)))
        {
            let region = RuntimeSharedRegion::try_new_embedder(1 << 16, 1, MemSpaceId(1), false)
                .expect("region");
            let cfg = RunConfig {
                mode,
                limits: Limits {
                    fuel: 50_000_000,
                    ..Limits::default()
                },
                initial_grants: vec![InitialGrant {
                    name: "region".into(),
                    kind: GrantKind::SharedRegion(region),
                }],
                ..RunConfig::default()
            };
            let out = run(eng, 0, &[h], cfg);
            assert_eq!(
                out.exit,
                ContextExit::Returned(vec![0]),
                "{label} iter {iter}: a notify through alias A must wake the waiter parked through \
                 alias B (status 0 = woken); a trap/other status means the aliases keyed differently"
            );
        }
    }
}
