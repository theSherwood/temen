//! `vcpu.tls.get` / `vcpu.tls.set` — the per-vCPU thread-local register (§12).
//!
//! One i64 of temen per-vCPU state, read/written **at the execution point**, seeded at vCPU creation to
//! a dense id (root = 0, children sequential). In temen's M:N model a fiber migrates between vCPUs
//! (D57), so "which vCPU am I on now" is dynamic and only the runtime knows it — `get` returns the
//! *current* vCPU's word, correct across migration.

use temen_encode::{decode_module, encode_module};
use temen_kernel::ContextExit;
use temen_runtime::{compile_bytecode, compile_cranelift, run, RunConfig, RunMode};
use temen_text::{parse_module, print_module};
use temen_verify::verify_module;

fn run_i64s(m: &temen_ir::Module, cranelift: bool, mode: RunMode) -> Vec<i64> {
    let engine = if cranelift {
        compile_cranelift(m).expect("compile cranelift")
    } else {
        compile_bytecode(m).expect("compile bytecode")
    };
    match run(
        engine,
        0,
        &[],
        RunConfig {
            mode,
            ..RunConfig::default()
        },
    )
    .exit
    {
        ContextExit::Returned(s) => s,
        other => panic!("engine did not return: {other:?}"),
    }
}

/// `vcpu.tls.get`/`set` survive text + binary round-trips and read/write the root vCPU's word: the
/// root is seeded to 0, so the first `get` is 0; after `set 42` the second `get` is 42.
#[test]
fn vcpu_tls_round_trips_and_reads_write_on_the_root() {
    let src = "memory 16\n\
        func () -> (i64, i64) {\n\
        block 0 () {\n\
        \x20 g0 = vcpu.tls.get\n\
        \x20 f = i64.const 42\n\
        \x20 vcpu.tls.set f\n\
        \x20 g1 = vcpu.tls.get\n\
        \x20 return g0 g1\n\
          }\n\
        }\n";
    let m = parse_module(src).expect("parse");
    verify_module(&m).expect("verify");
    assert_eq!(
        parse_module(&print_module(&m)),
        Ok(m.clone()),
        "text round-trip"
    );
    assert_eq!(
        decode_module(&encode_module(&m)),
        Ok(m.clone()),
        "binary round-trip"
    );

    assert_eq!(
        run_i64s(&m, false, RunMode::Cooperative),
        vec![0, 42],
        "bytecode: root seed 0, then set 42"
    );

    #[cfg(any(
        all(unix, target_arch = "x86_64"),
        all(unix, target_arch = "aarch64"),
        all(windows, target_arch = "x86_64")
    ))]
    {
        assert_eq!(
            run_i64s(&m, true, RunMode::Parallel),
            vec![0, 42],
            "jit: root seed 0, then set 42"
        );
    }
}

// ---- Threaded behaviour (shared registry across vCPUs) — substrate-gated like gc_roots. ----------

#[cfg(any(
    all(unix, target_arch = "x86_64"),
    all(unix, target_arch = "aarch64"),
    all(windows, target_arch = "x86_64")
))]
mod threaded {
    use super::*;

    /// **Distinct seed per vCPU.** Three spawned vCPUs each store their own `vcpu.tls.get()` (the
    /// seed temen assigned) into `slot[idx]`; the root reads the three slots back. Each vCPU's seed must
    /// be distinct and non-zero (the root, seeded 0, is not among the children).
    #[test]
    fn vcpu_tls_seed_is_distinct_per_vcpu() {
        let src = "memory 16\n\
            func () -> (i64, i64, i64) {\n\
            block 0 () {\n\
            \x20 sp = i64.const 4096\n\
            \x20 a0 = i64.const 0\n\
            \x20 h0 = thread.spawn 1 sp a0\n\
            \x20 a1 = i64.const 1\n\
            \x20 h1 = thread.spawn 1 sp a1\n\
            \x20 a2 = i64.const 2\n\
            \x20 h2 = thread.spawn 1 sp a2\n\
            \x20 j0_st, j0 = thread.join h0\n\
            \x20 j1_st, j1 = thread.join h1\n\
            \x20 j2_st, j2 = thread.join h2\n\
            \x20 s0 = i64.const 17408\n\
            \x20 v0 = i64.load s0\n\
            \x20 s1 = i64.const 17416\n\
            \x20 v1 = i64.load s1\n\
            \x20 s2 = i64.const 17424\n\
            \x20 v2 = i64.load s2\n\
            \x20 return v0 v1 v2\n\
              }\n\
            }\n\
            func (i64, i64) -> (i64) {\n\
            block 0 (p0: i64, p1: i64) {\n\
            \x20 id = vcpu.tls.get\n\
            \x20 eight = i64.const 8\n\
            \x20 off = i64.mul p1 eight\n\
            \x20 base = i64.const 17408\n\
            \x20 addr = i64.add base off\n\
            \x20 i64.store addr id\n\
            \x20 z = i64.const 0\n\
            \x20 return z\n\
              }\n\
            }\n";
        let m = parse_module(src).unwrap_or_else(|e| panic!("parse: {e:?}"));
        verify_module(&m).expect("verify");

        let check = |seeds: &[i64], backend: &str| {
            assert!(
                seeds.iter().all(|&s| s != 0),
                "{backend}: every spawned vCPU's seed must be non-zero (root is 0); got {seeds:?}"
            );
            assert!(
                seeds[0] != seeds[1] && seeds[1] != seeds[2] && seeds[0] != seeds[2],
                "{backend}: vCPU seeds must be distinct; got {seeds:?}"
            );
        };
        check(&run_i64s(&m, false, RunMode::Cooperative), "bytecode coop");
        check(&run_i64s(&m, false, RunMode::Parallel), "bytecode par");
        check(&run_i64s(&m, true, RunMode::Parallel), "jit");
    }

    /// **Read at the execution point is correct across fiber migration.** vCPU A (the root)
    /// creates fiber F and resumes it once — F reads `vcpu.tls.get()` (= A's word, 0), records it,
    /// and `suspend`s. The root then spawns vCPU B, handing it F's handle; B `cont.resume`s the
    /// **same** fiber (a cross-vCPU resume = migration), so F continues on B's thread, reads
    /// `vcpu.tls.get()` again (= B's word, ≠ 0), and returns it.
    #[test]
    fn vcpu_tls_tracks_current_vcpu_across_migration() {
        let src = "memory 16\n\
            func () -> (i64, i64) {\n\
            block 0 () {\n\
            \x20 fref = ref.func 2\n\
            \x20 fsp = i64.const 4096\n\
            \x20 fh = cont.new fref fsp\n\
            \x20 a0 = i64.const 0\n\
            \x20 st0, val0 = cont.resume fh a0\n\
            \x20 bsp = i64.const 8192\n\
            \x20 bh = thread.spawn 1 bsp fh\n\
            \x20 bret_st, bret = thread.join bh\n\
            \x20 s1 = i64.const 17408\n\
            \x20 r1 = i64.load s1\n\
            \x20 return r1 bret\n\
              }\n\
            }\n\
            func (i64, i64) -> (i64) {\n\
            block 0 (p0: i64, p1: i64) {\n\
            \x20 ba = i64.const 0\n\
            \x20 bst, bval = cont.resume p1 ba\n\
            \x20 return bval\n\
              }\n\
            }\n\
            func (i64, i64) -> (i64) {\n\
            block 0 (q0: i64, q1: i64) {\n\
            \x20 r1 = vcpu.tls.get\n\
            \x20 s1 = i64.const 17408\n\
            \x20 i64.store s1 r1\n\
            \x20 z = i64.const 0\n\
            \x20 sv = suspend z\n\
            \x20 r2 = vcpu.tls.get\n\
            \x20 return r2\n\
              }\n\
            }\n";
        let m = parse_module(src).unwrap_or_else(|e| panic!("parse: {e:?}"));
        verify_module(&m).expect("verify");

        let check = |slots: &[i64], backend: &str| {
            let (read_a, read_b) = (slots[0], slots[1]);
            assert_eq!(
                read_a, 0,
                "{backend}: the first read ran on the root vCPU (seed 0); got {read_a}"
            );
            assert!(
                read_b != 0 && read_b != read_a,
                "{backend}: after migrating to vCPU B the same fiber must read B's word (≠ 0, ≠ A's); \
                 got read_a={read_a}, read_b={read_b}"
            );
        };
        check(&run_i64s(&m, false, RunMode::Cooperative), "bytecode coop");
        check(&run_i64s(&m, false, RunMode::Parallel), "bytecode par");
        check(&run_i64s(&m, true, RunMode::Parallel), "jit");
    }
}
