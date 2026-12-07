//! PROCESS.md S1b/S1c — **canonical-key futex** across aliased `SharedRegion` mappings on both
//! Bytecode and Cranelift JIT.
//!
//! One guest mints a §13 region, maps it at **two** window offsets (alias A at `65536`, alias B at
//! `65536 + G`), spawns a thread that spin-`notify`s the shared region byte through **alias A**,
//! and `atomic.wait`s on the *same region byte* through **alias B** with the value left at its
//! expected `0` (so only a `notify` can wake it). The two aliases are different window-absolute
//! addresses backed by the same region page: with canonical keys they produce the same futex key
//! and the waiter wakes (status `0`).
#![cfg(any(
    all(unix, target_arch = "x86_64"),
    all(unix, target_arch = "aarch64"),
    all(windows, target_arch = "x86_64")
))]

use temen_ir::handles;
use temen_kernel::ContextExit;
use temen_runtime::{
    compile_bytecode, compile_cranelift, run, GrantKind, InitialGrant, RunConfig, RunMode,
};
use temen_text::parse_module;
use temen_verify::verify_module;

/// func 0 (parent): `create_region` a 64 KiB region via the `AddressSpace` (arg `v0`), query its
/// granule `G` (op 3), map it at window offset `65536` (alias A — #1094: above the NULL guard and
/// aligned to the Windows 64 KiB allocation granularity `MapViewOfFile3` requires; an unaligned
/// 16384 EINVALs there) and again at `65536 + G` (alias B) — both covering
/// region byte 0 — spawn the notifier child, then `atomic.wait` on **alias B**, expected
/// `0`. A generous 3 s timeout keeps a *regression* (missed wakeup, keys not canonical) a clean
/// timed-out status (`2`) instead of a hang — on success the `notify` wakes it in microseconds and the
/// timeout never elapses. Returns the wait status: `0` iff a `notify` woke it.
///
/// func 1 (child): spin-`notify` **alias A** (window `65536`, region byte 0) until it reports a waiter woken
/// (return `7`), bounded to `LIM` iterations so it self-terminates on a regression (return `-1`).
const SRC: &str = "memory 18\n\
func (i32) -> (i64) {\n\
block 0 (v0: i32) {\n\
  vlen = i64.const 65536\n\
  vrh = call.cap 5 5 (i64) -> (i64) v0 (vlen)\n\
  vr = i32.wrap_i64 vrh\n\
  vps = call.cap 4 3 () -> (i64) vr ()\n\
  vz = i64.const 0\n\
  vwa = i64.const 65536\n\
  vwb = i64.add vwa vps\n\
  vprot = i32.const 3\n\
  vm1 = call.cap 4 0 (i64, i64, i64, i32) -> (i64) vr (vwa, vz, vlen, vprot)\n\
  vm2 = call.cap 4 0 (i64, i64, i64, i32) -> (i64) vr (vwb, vz, vlen, vprot)\n\
  vchild = thread.spawn 1 vz vz\n\
  vexp = i32.const 0\n\
  vto = i64.const 3000000000\n\
  vst = i32.atomic.wait vwb vexp vto\n\
  vjr_st, vjr = thread.join vchild\n\
  vst64 = i64.extend_i32_u vst\n\
  return vst64\n\
  }\n\
}\n\
func (i64, i64) -> (i64) {\n\
block 0 (vsp: i64, varg: i64) {\n\
  vz = i64.const 0\n\
  br 1(vz)\n\
}\n\
block 1 (cnt: i64) {\n\
  vlim = i64.const 20000000\n\
  vlt = i64.lt_u cnt vlim\n\
  br_if vlt 2(cnt) 3()\n\
}\n\
block 2 (cnt2: i64) {\n\
  va = i64.const 65536\n\
  vone = i32.const 1\n\
  vw = atomic.notify va vone\n\
  vzero = i32.const 0\n\
  vgt = i32.lt_u vzero vw\n\
  vinc = i64.const 1\n\
  vnext = i64.add cnt2 vinc\n\
  br_if vgt 4() 1(vnext)\n\
}\n\
block 3 () {\n\
  vneg = i64.const -1\n\
  return vneg\n\
}\n\
block 4 () {\n\
  v7 = i64.const 7\n\
  return v7\n\
  }\n\
}\n";

#[test]
fn notify_through_alias_wakes_waiter_on_the_other_jit() {
    let m = parse_module(SRC).expect("parse");
    verify_module(&m).expect("verify");
    const WIN: u64 = 256 << 10;
    let as_h = handles::pack(0, 1) as i32 as i64;

    for iter in 0..4 {
        let make_cfg = |mode: RunMode| RunConfig {
            mode,
            initial_grants: vec![InitialGrant {
                name: "as".into(),
                kind: GrantKind::AddressSpace { base: 0, size: WIN },
            }],
            ..RunConfig::default()
        };

        let bc = run(
            compile_bytecode(&m).expect("compile bytecode"),
            0,
            &[as_h],
            make_cfg(RunMode::Cooperative),
        )
        .exit;
        assert_eq!(
            bc,
            ContextExit::Returned(vec![0]),
            "iter {iter}: bytecode — notify through alias A must wake the waiter on alias B (status 0)"
        );

        let jit = run(
            compile_cranelift(&m).expect("compile cranelift"),
            0,
            &[as_h],
            make_cfg(RunMode::Parallel),
        )
        .exit;
        assert_eq!(
            jit,
            ContextExit::Returned(vec![0]),
            "iter {iter}: jit — notify through alias A must wake the waiter on alias B; got {jit:?}"
        );
    }
}
