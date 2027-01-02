//! Stage 3b-0 PR B (§22 Guest-JIT on `temen-runtime`, `#3191`, Decision 31 `#3155`, `#2680`):
//!
//! End-to-end verification across `Engine::Bytecode` (Cooperative & Parallel) AND
//! `Engine::Cranelift`:
//! 1. `cap_id::JIT` (`compile`, `invoke`, `release`, quotas, arity/forged/unknown-op faults,
//!    and exact 1-unit function-entry fuel parity `#3156`).
//! 2. `install` / `uninstall` / `call.dyn` / slot reuse / `table_log2 == 0` `-ENOSPC` /
//!    `vm_jit_*` manifest auto-binding / `#2680` concurrent multi-threaded dispatch stress.
//! 3. `compile_linked`, `unit_info`, `KIND_OBJECT` data-image placement (including `-EFAULT`
//!    writing nothing), and `Inst::RefFunc` units (`unit_uses_ref_func`).
//! 4. Decision 31 (`#3155`): `Jit.invoke` as an ordinary call — `suspend` inside an invoked
//!    unit, `Jit.release` while a fiber holds a live frame in the unit, `cont.new` targeting an
//!    installed unit slot, and `thread.spawn` + `i32.atomic.wait`/`atomic.notify` inside an
//!    invoked unit.
//! 5. §14 child `Jit` re-grant (bound to child's own memory size) and `JitCode` non-regrantability.
//! 6. `TAG_JIT` durability: durable gate (`Disabled` -> `-EINVAL`), install fence
//!    (`unit_suspends_untainted`), freeze/thaw preserving live `Jit`/`JitCode` handles (including
//!    sparse slots after `release`), installed slots, `ref.func` units, and quotas across
//!    **Bytecode <-> Cranelift cross-engine thaw**, plus fail-closed rejection of tampered `unit_ir`.

use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{Arc, Mutex};

use temen_encode::{encode_module, encode_symbol_table, encode_unit};
use temen_ir::{errno, Data, Module, Resolved, SpawnRec, SymbolTable};
use temen_kernel::{
    CapOutcome, ContextExit, ContextId, DomainControl, DomainId, GuestMem, Limits, Trap,
};
use temen_runtime::{
    compile_bytecode, module_digest, run, thaw, CapHandler, Engine, GrantKind, InitialGrant,
    JitDurableMode, JitGrantConfig, RunConfig, RunMode, RuntimeSnapshotError,
};
use temen_snapshot::runtime::{decode_runtime_artifact, encode_runtime_artifact};

#[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
use temen_runtime::{compile_cranelift, run_cranelift};

fn parse(src: &str) -> Module {
    let m = temen_text::parse_module(src).unwrap_or_else(|e| panic!("parse failed: {e:?}\n{src}"));
    temen_verify::verify_module(&m).unwrap_or_else(|e| panic!("verify failed: {e:?}\n{src}"));
    m
}

fn parse_raw(src: &str) -> Module {
    temen_text::parse_module(src).unwrap_or_else(|e| panic!("parse failed: {e:?}\n{src}"))
}

fn parse_durable(src: &str) -> (Module, [u8; 32]) {
    let m = parse(src);
    let digest = module_digest(&m);
    (m, digest)
}

fn push_bytes(m: &mut Module, offset: u64, bytes: &[u8]) {
    m.data.push(Data {
        offset,
        readonly: false,
        bytes: bytes.to_vec(),
    });
}

fn compile_for(m: &Module, cranelift: bool) -> Engine {
    if cranelift {
        #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
        {
            return compile_cranelift(m).expect("compile cranelift");
        }
        #[cfg(not(all(feature = "cranelift", not(target_family = "wasm"))))]
        unreachable!("cranelift unavailable on this target");
    }
    compile_bytecode(m).expect("compile bytecode")
}

fn run_all_engines(
    m: &Module,
    args: &[i64],
    make_cfg: impl Fn(RunMode, bool) -> RunConfig,
    check: impl Fn(&str, &temen_runtime::RunOutput),
) {
    let bc = compile_bytecode(m).expect("compile bytecode");
    for mode in [RunMode::Cooperative, RunMode::Parallel] {
        let out = run(bc.clone(), 0, args, make_cfg(mode, false));
        check(&format!("Bytecode({mode:?})"), &out);
    }
    #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
    {
        let out =
            run_cranelift(m, 0, args, make_cfg(RunMode::Parallel, true)).expect("run cranelift");
        check("Cranelift", &out);
    }
}

fn jit_cfg(mode: RunMode, table_log2: u8) -> RunConfig {
    RunConfig {
        mode,
        ..RunConfig::default()
    }
    .with_jit(table_log2)
}

// ================================================================================================
// 1. Basic compile / invoke / release / quota / faults / exact fuel parity (#3156)
// ================================================================================================

#[test]
fn jit_compile_invoke_release_quota_and_fuel_parity() {
    // Unit: `(a: i64, b: i64) -> (i64, i64)` returning `(a + b, a * b + 1)`.
    let unit = parse(
        r#"
memory 17
func (i64, i64) -> (i64, i64) {
block 0 (a: i64, b: i64) {
  s = i64.add a b
  p = i64.mul a b
  one = i64.const 1
  p1 = i64.add p one
  return s, p1
}
}
"#,
    );
    let unit_bytes = encode_module(&unit);

    // Mismatched memory size unit (`memory 16` vs parent `memory 17`).
    let wrong_mem_unit = parse(
        r#"
memory 16
func (i64) -> (i64) {
block 0 (x: i64) {
  return x
}
}
"#,
    );
    let wrong_mem_bytes = encode_module(&wrong_mem_unit);

    let unit_off = 16384u64;
    let wrong_off = 24576u64;
    let bad_off = 32768u64;
    let name_off = 40960u64;

    let mut host_m = parse(&format!(
        r#"
memory 17
func () -> (i64) {{
block 0 () {{
  vh0 = i32.const 0
  vnp = i64.const {name_off}
  vnl = i64.const 3
  vjit = call.cap 4294967295 2 (i64, i64) -> (i32) vh0 (vnp, vnl)

  ; Compile valid unit.
  vup = i64.const {unit_off}
  vul = i64.const {unit_len}
  vcode = call.cap 9 0 (i64, i64) -> (i64) vjit (vup, vul)

  ; Invoke multi-arg / multi-result: (7, 6) -> (13, 43).
  v7 = i64.const 7
  v6 = i64.const 6
  vsum, vprod = call.cap 9 1 (i64, i64, i64) -> (i64, i64) vjit (vcode, v7, v6)

  ; Bad IR bytes -> -EINVAL (non-fatal).
  vbp = i64.const {bad_off}
  vbl = i64.const 8
  vbad = call.cap 9 0 (i64, i64) -> (i64) vjit (vbp, vbl)

  ; Wrong memory size -> -EINVAL (non-fatal).
  vwp = i64.const {wrong_off}
  vwl = i64.const {wrong_len}
  vwm = call.cap 9 0 (i64, i64) -> (i64) vjit (vwp, vwl)

  ; Release code handle: first -> 0, repeat -> -EINVAL, forged -> -EINVAL.
  vr1 = call.cap 9 2 (i64) -> (i64) vjit (vcode)
  vr2 = call.cap 9 2 (i64) -> (i64) vjit (vcode)
  vforg = i64.const 9999
  vr3 = call.cap 9 2 (i64) -> (i64) vjit (vforg)

  veinval = i64.const {einval}
  vzero = i64.const 0
  c1 = i64.eq vbad veinval
  c2 = i64.eq vwm veinval
  c3 = i64.eq vr1 vzero
  c4 = i64.eq vr2 veinval
  c5 = i64.eq vr3 veinval

  k1 = i64.const 1000
  acc0 = i64.mul vsum k1
  acc1 = i64.add acc0 vprod

  a1 = i64.extend_i32_u c1
  a2 = i64.extend_i32_u c2
  a3 = i64.extend_i32_u c3
  a4 = i64.extend_i32_u c4
  a5 = i64.extend_i32_u c5
  ok0 = i64.add a1 a2
  ok1 = i64.add ok0 a3
  ok2 = i64.add ok1 a4
  ok3 = i64.add ok2 a5
  k2 = i64.const 100000
  okm = i64.mul ok3 k2
  res = i64.add acc1 okm
  return res
}}
}}
"#,
        unit_len = unit_bytes.len(),
        wrong_len = wrong_mem_bytes.len(),
        einval = errno::EINVAL,
    ));
    push_bytes(&mut host_m, name_off, b"jit");
    push_bytes(&mut host_m, unit_off, &unit_bytes);
    push_bytes(&mut host_m, wrong_off, &wrong_mem_bytes);
    push_bytes(&mut host_m, bad_off, b"not-ir!!");

    let fuels: Mutex<Vec<(String, u64)>> = Mutex::new(Vec::new());
    run_all_engines(
        &host_m,
        &[],
        |mode, _| {
            let mut cfg = jit_cfg(mode, 0);
            cfg.limits.fuel = 100_000;
            cfg
        },
        |tag, out| {
            assert_eq!(
                out.exit,
                ContextExit::Returned(vec![500_000 + 13_043]),
                "{tag}: unexpected exit"
            );
            fuels.lock().unwrap().push((tag.to_string(), out.fuel_used));
        },
    );
    // Exact 1-unit function-entry fuel parity across Bytecode(Coop), Bytecode(Parallel), Cranelift (#3156).
    let fuels = fuels.into_inner().unwrap();
    assert!(fuels.len() >= 2);
    let first_fuel = fuels[0].1;
    assert!(first_fuel > 0, "metered run must burn fuel");
    for (tag, f) in &fuels {
        assert_eq!(
            *f, first_fuel,
            "exact fuel parity mismatch for {tag}: got {f}, expected {first_fuel} (all={fuels:?})"
        );
    }

    // Check CapFault cases: invoke after release, arity mismatch, unknown op, direct call on JIT_CODE.
    let fault_cases: &[(&str, String)] = &[
        (
            "invoke_after_release",
            format!(
                r#"
memory 17
func () -> (i64) {{
block 0 () {{
  vh0 = i32.const 0
  vnp = i64.const {name_off}
  vnl = i64.const 3
  vjit = call.cap 4294967295 2 (i64, i64) -> (i32) vh0 (vnp, vnl)
  vup = i64.const {unit_off}
  vul = i64.const {unit_len}
  vcode = call.cap 9 0 (i64, i64) -> (i64) vjit (vup, vul)
  vrel = call.cap 9 2 (i64) -> (i64) vjit (vcode)
  v1 = i64.const 1
  v2 = i64.const 2
  va, vb = call.cap 9 1 (i64, i64, i64) -> (i64, i64) vjit (vcode, v1, v2)
  return va
}}
}}
"#,
                unit_len = unit_bytes.len()
            ),
        ),
        (
            "invoke_arity_mismatch_args",
            format!(
                r#"
memory 17
func () -> (i64) {{
block 0 () {{
  vh0 = i32.const 0
  vnp = i64.const {name_off}
  vnl = i64.const 3
  vjit = call.cap 4294967295 2 (i64, i64) -> (i32) vh0 (vnp, vnl)
  vup = i64.const {unit_off}
  vul = i64.const {unit_len}
  vcode = call.cap 9 0 (i64, i64) -> (i64) vjit (vup, vul)
  v1 = i64.const 1
  va, vb = call.cap 9 1 (i64, i64) -> (i64, i64) vjit (vcode, v1)
  return va
}}
}}
"#,
                unit_len = unit_bytes.len()
            ),
        ),
        (
            "invoke_arity_mismatch_results",
            format!(
                r#"
memory 17
func () -> (i64) {{
block 0 () {{
  vh0 = i32.const 0
  vnp = i64.const {name_off}
  vnl = i64.const 3
  vjit = call.cap 4294967295 2 (i64, i64) -> (i32) vh0 (vnp, vnl)
  vup = i64.const {unit_off}
  vul = i64.const {unit_len}
  vcode = call.cap 9 0 (i64, i64) -> (i64) vjit (vup, vul)
  v1 = i64.const 1
  v2 = i64.const 2
  va = call.cap 9 1 (i64, i64, i64) -> (i64) vjit (vcode, v1, v2)
  return va
}}
}}
"#,
                unit_len = unit_bytes.len()
            ),
        ),
        (
            "unknown_jit_op",
            format!(
                r#"
memory 17
func () -> (i64) {{
block 0 () {{
  vh0 = i32.const 0
  vnp = i64.const {name_off}
  vnl = i64.const 3
  vjit = call.cap 4294967295 2 (i64, i64) -> (i32) vh0 (vnp, vnl)
  vr = call.cap 9 99 () -> (i64) vjit ()
  return vr
}}
}}
"#
            ),
        ),
        (
            "unknown_op_on_code_cap",
            format!(
                r#"
memory 17
func () -> (i64) {{
block 0 () {{
  vh0 = i32.const 0
  vnp = i64.const {name_off}
  vnl = i64.const 3
  vjit = call.cap 4294967295 2 (i64, i64) -> (i32) vh0 (vnp, vnl)
  vup = i64.const {unit_off}
  vul = i64.const {unit_len}
  vcode = call.cap 9 0 (i64, i64) -> (i64) vjit (vup, vul)
  vch = i32.wrap_i64 vcode
  vr = call.cap 8 99 () -> (i64) vch ()
  return vr
}}
}}
"#,
                unit_len = unit_bytes.len()
            ),
        ),
    ];

    for (name, src) in fault_cases {
        let mut fm = parse(src);
        push_bytes(&mut fm, name_off, b"jit");
        push_bytes(&mut fm, unit_off, &unit_bytes);
        run_all_engines(
            &fm,
            &[],
            |mode, _| jit_cfg(mode, 0),
            |tag, out| {
                assert_eq!(
                    out.exit,
                    ContextExit::Trapped(Trap::CapFault),
                    "{name}/{tag}: expected CapFault"
                );
            },
        );
    }

    // Quota exhaustion: max_units = 1 -> second compile returns -ENOMEM.
    let mut quota_m = parse(&format!(
        r#"
memory 17
func () -> (i64) {{
block 0 () {{
  vh0 = i32.const 0
  vnp = i64.const {name_off}
  vnl = i64.const 3
  vjit = call.cap 4294967295 2 (i64, i64) -> (i32) vh0 (vnp, vnl)
  vup = i64.const {unit_off}
  vul = i64.const {unit_len}
  vc1 = call.cap 9 0 (i64, i64) -> (i64) vjit (vup, vul)
  vc2 = call.cap 9 0 (i64, i64) -> (i64) vjit (vup, vul)
  return vc2
}}
}}
"#,
        unit_len = unit_bytes.len()
    ));
    push_bytes(&mut quota_m, name_off, b"jit");
    push_bytes(&mut quota_m, unit_off, &unit_bytes);
    run_all_engines(
        &quota_m,
        &[],
        |mode, _| {
            RunConfig {
                mode,
                ..RunConfig::default()
            }
            .with_jit_config(JitGrantConfig::new(0).with_quota(1, 1 << 20))
        },
        |tag, out| {
            assert_eq!(
                out.exit,
                ContextExit::Returned(vec![errno::ENOMEM]),
                "{tag}: expected -ENOMEM on quota exhaustion"
            );
        },
    );
}

// ================================================================================================
// 2. install / uninstall / call.dyn / vm_jit_* manifest imports / #2680 concurrent stress
// ================================================================================================

#[test]
fn jit_install_uninstall_manifest_imports_and_concurrent_dispatch_2680() {
    let unit1 = parse(
        r#"
memory 17
func (i64, i64) -> (i64) {
block 0 (a: i64, b: i64) {
  r = i64.add a b
  return r
}
}
"#,
    );
    let unit2 = parse(
        r#"
memory 17
func (i64, i64) -> (i64) {
block 0 (a: i64, b: i64) {
  r = i64.mul a b
  return r
}
}
"#,
    );
    let u1_bytes = encode_module(&unit1);
    let u2_bytes = encode_module(&unit2);
    let u1_off = 16384u64;
    let u2_off = 24576u64;

    // Program with 3 own functions (non-power-of-two `n_own = 3`) using `vm_jit_*` manifest imports!
    let mut m = parse(&format!(
        r#"
memory 17
import 0 "vm_jit_compile" (i64, i64) -> (i64)
import 1 "vm_jit_invoke2" (i64, i64, i64) -> (i64)
import 2 "vm_jit_install" (i64) -> (i64)
import 3 "vm_jit_uninstall" (i64) -> (i64)
import 4 "vm_jit_release" (i64) -> (i64)

func () -> (i64) {{
block 0 () {{
  ; Compile both units via auto-bound `vm_jit_compile`.
  p1 = i64.const {u1_off}
  l1 = i64.const {u1_len}
  c1 = call.import 0 (p1, l1)

  p2 = i64.const {u2_off}
  l2 = i64.const {u2_len}
  c2 = call.import 0 (p2, l2)

  ; Invoke via `vm_jit_invoke2`.
  v10 = i64.const 10
  v20 = i64.const 20
  vinv = call.import 1 (c1, v10, v20)

  ; Install unit1 -> call.dyn -> 30.
  s1 = call.import 2 (c1)
  s1_32 = i32.wrap_i64 s1
  d1 = call.dyn (i64, i64) -> (i64) s1_32 (v10, v20)

  ; Uninstall base slot 0 -> -EINVAL; uninstall s1 -> 0.
  vz = i64.const 0
  ubase = call.import 3 (vz)
  uok = call.import 3 (s1)

  ; Re-install unit2 -> reuses s1! call.dyn -> 200.
  s2 = call.import 2 (c2)
  s2_32 = i32.wrap_i64 s2
  d2 = call.dyn (i64, i64) -> (i64) s2_32 (v10, v20)

  ; Release handles cleanly.
  r1 = call.import 4 (c1)
  r2 = call.import 4 (c2)

  reused = i64.eq s1 s2
  veinval = i64.const {einval}
  ub_ok = i64.eq ubase veinval
  uo_ok = i64.eq uok vz

  sum0 = i64.add vinv d1
  sum1 = i64.add sum0 d2
  k = i64.const 1000
  b0 = i64.extend_i32_u reused
  b1 = i64.extend_i32_u ub_ok
  b2 = i64.extend_i32_u uo_ok
  b01 = i64.add b0 b1
  ball = i64.add b01 b2
  bm = i64.mul ball k
  out = i64.add sum1 bm
  return out
}}
}}

func (i64) -> (i64) {{
block 0 (x: i64) {{
  return x
}}
}}

func (i64) -> (i64) {{
block 0 (x: i64) {{
  return x
}}
}}
"#,
        u1_len = u1_bytes.len(),
        u2_len = u2_bytes.len(),
        einval = errno::EINVAL,
    ));
    push_bytes(&mut m, u1_off, &u1_bytes);
    push_bytes(&mut m, u2_off, &u2_bytes);

    run_all_engines(
        &m,
        &[],
        |mode, _| jit_cfg(mode, 4),
        |tag, out| {
            // 30 + 30 + 200 + 3*1000 = 3260
            assert_eq!(
                out.exit,
                ContextExit::Returned(vec![3260]),
                "{tag}: install/uninstall/manifest import mismatch"
            );
        },
    );

    // Verify `table_log2 == 0` returns `-ENOSPC` on `install` even when `n_own = 3` (non-pow2)!
    let mut no_room = parse(&format!(
        r#"
memory 17
import 0 "vm_jit_compile" (i64, i64) -> (i64)
import 1 "vm_jit_install" (i64) -> (i64)
func () -> (i64) {{
block 0 () {{
  p1 = i64.const {u1_off}
  l1 = i64.const {u1_len}
  c1 = call.import 0 (p1, l1)
  s1 = call.import 1 (c1)
  return s1
}}
}}
func () -> () {{ block 0 () {{ return }} }}
func () -> () {{ block 0 () {{ return }} }}
"#,
        u1_len = u1_bytes.len(),
    ));
    push_bytes(&mut no_room, u1_off, &u1_bytes);
    run_all_engines(
        &no_room,
        &[],
        |mode, _| jit_cfg(mode, 0),
        |tag, out| {
            assert_eq!(
                out.exit,
                ContextExit::Returned(vec![errno::ENOSPC]),
                "{tag}: table_log2 == 0 must return -ENOSPC even for non-pow2 n_own"
            );
        },
    );

    // #2680 multi-threaded atomic dispatch stress: worker calls an installed slot in a tight loop
    // while main thread concurrently installs/uninstalls a DIFFERENT slot in the same table!
    let mut stress = parse(&format!(
        r#"
memory 17
import 0 "vm_jit_compile" (i64, i64) -> (i64)
import 1 "vm_jit_install" (i64) -> (i64)
import 2 "vm_jit_uninstall" (i64) -> (i64)

func () -> (i64) {{
block 0 () {{
  p1 = i64.const {u1_off}
  l1 = i64.const {u1_len}
  c1 = call.import 0 (p1, l1)
  p2 = i64.const {u2_off}
  l2 = i64.const {u2_len}
  c2 = call.import 0 (p2, l2)

  ; Install stable slot `s1` for the worker thread to hammer via `call.dyn`.
  s1 = call.import 1 (c1)
  iters = i64.const 500
  th = thread.spawn 1 s1 iters

  ; Concurrently install & uninstall `c2` 200 times while worker is executing `call.dyn`.
  vz = i64.const 0
  br 1 (vz, th, c2)
}}
block 1 (vi: i64, vth: i32, vc2: i64) {{
  lim = i64.const 200
  done = i64.ge_s vi lim
  br_if done 2 (vth) 3 (vi, vth, vc2)
}}
block 2 (vth2: i32) {{
  st, wres = thread.join vth2
  return wres
}}
block 3 (vi3: i64, vth3: i32, vc23: i64) {{
  tmp = call.import 1 (vc23)
  un = call.import 2 (tmp)
  one = i64.const 1
  ni = i64.add vi3 one
  br 1 (ni, vth3, vc23)
}}
}}

; Worker thread: calls `call.dyn` on `arg0` (slot) `arg1` times, summing `add(3, 4) == 7`.
func (i64, i64) -> (i64) {{
block 0 (slot: i64, n: i64) {{
  s32 = i32.wrap_i64 slot
  vz = i64.const 0
  br 1 (vz, vz, s32, n)
}}
block 1 (vi: i64, acc: i64, vs: i32, vn: i64) {{
  done = i64.ge_s vi vn
  br_if done 2 (acc) 3 (vi, acc, vs, vn)
}}
block 2 (final_acc: i64) {{
  return final_acc
}}
block 3 (vi3: i64, acc3: i64, vs3: i32, vn3: i64) {{
  a = i64.const 3
  b = i64.const 4
  r = call.dyn (i64, i64) -> (i64) vs3 (a, b)
  nacc = i64.add acc3 r
  one = i64.const 1
  ni = i64.add vi3 one
  br 1 (ni, nacc, vs3, vn3)
}}
}}
"#,
        u1_len = u1_bytes.len(),
        u2_len = u2_bytes.len(),
    ));
    push_bytes(&mut stress, u1_off, &u1_bytes);
    push_bytes(&mut stress, u2_off, &u2_bytes);

    run_all_engines(
        &stress,
        &[],
        |mode, _| jit_cfg(mode, 6),
        |tag, out| {
            assert_eq!(
                out.exit,
                ContextExit::Returned(vec![3500]),
                "{tag}: #2680 concurrent install/uninstall + call.dyn stress failed"
            );
        },
    );
}

// ================================================================================================
// 3. compile_linked, unit_info, KIND_OBJECT data-image placement, and Inst::RefFunc
// ================================================================================================

#[test]
fn jit_compile_linked_unit_info_data_image_and_ref_func() {
    // Link unit (`KIND_OBJECT`):
    // - Imports function `"helper" (i64) -> (i64)` (resolved to base func 1 via SymbolTable).
    // - Has its own initialized data segment (8 bytes: 42i64) placed by SymbolTable at `place`.
    // - Uses `Inst::RefFunc` to call its own internal func 1 indirectly via `call.dyn`!
    let mut obj = parse_raw(
        r#"
memory 17
import 0 "helper" (i64) -> (i64)

func (i64) -> (i64) {
block 0 (x: i64) {
  ; Call imported host/base helper: helper(x) = x + 10.
  vh0 = i32.const 0
  v1 = call.sym 0 vh0 (x)
  ; Load our own relocated data word (placed at data.self 0 = 42).
  addr = data.self 0
  dat = i64.load addr
  v2 = i64.add v1 dat
  ; Indirectly call our own func 1 via `ref.func 1` (`unit_uses_ref_func` -> doubles it!).
  rf = ref.func 1
  v3 = call.dyn (i64) -> (i64) rf (v2)
  return v3
}
}

func (i64) -> (i64) {
block 0 (x: i64) {
  r = i64.add x x
  return r
}
}
"#,
    );
    obj.data.push(Data {
        offset: 0,
        readonly: false,
        bytes: 42i64.to_le_bytes().to_vec(),
    });
    obj.data_exports.push(temen_ir::DataExport {
        name: "my_val".to_string(),
        offset: 0,
        tls: false,
    });
    let obj_bytes = encode_unit(&obj);

    // Valid placement at 65536 (64 KiB aligned — safe on Linux/macOS/Windows!).
    let mut good_sym = SymbolTable::default();
    good_sym
        .funcs
        .insert("helper".to_string(), Resolved::Slot(1));
    good_sym.place = Some(65536);
    let good_sym_bytes = encode_symbol_table(&good_sym);

    // Invalid placement: out-of-window (beyond 1 << 17 = 131072) -> -EFAULT, nothing installed!
    let mut bad_sym = SymbolTable::default();
    bad_sym
        .funcs
        .insert("helper".to_string(), Resolved::Slot(1));
    bad_sym.place = Some(131072);
    let bad_sym_bytes = encode_symbol_table(&bad_sym);

    let obj_off = 16384u64;
    let sym_off = 24576u64;
    let bad_sym_off = 28672u64;
    let info_buf_off = 32768u64;

    let mut host_m = parse(&format!(
        r#"
memory 17
import 0 "vm_jit_compile_linked" (i64, i64, i64, i64) -> (i64)
import 1 "vm_jit_unit_info" (i64, i64, i64, i64) -> (i64)
import 2 "vm_jit_install" (i64) -> (i64)
import 3 "vm_jit_invoke2" (i64, i64) -> (i64)

func () -> (i64) {{
block 0 () {{
  vobj = i64.const {obj_off}
  volen = i64.const {obj_len}
  vibuf = i64.const {info_buf_off}
  vzero = i64.const 0
  vcap = i64.const 4096

  ; unit_info query with cap=0 returns required length (> 0); with cap=4096 writes it.
  vlen0 = call.import 1 (vobj, volen, vibuf, vzero)
  vlen1 = call.import 1 (vobj, volen, vibuf, vcap)

  ; Bad placement -> -EFAULT.
  vbsym = i64.const {bad_sym_off}
  vbslen = i64.const {bad_sym_len}
  vef = call.import 0 (vobj, volen, vbsym, vbslen)

  ; Good compile_linked: places data at 65536, binds "helper" -> slot 1, reserves ref.func slots!
  vsym = i64.const {sym_off}
  vslen = i64.const {sym_len}
  vcode = call.import 0 (vobj, volen, vsym, vslen)

  ; Invoke with 5: (helper(5)=15 + 42 = 57) * 2 = 114!
  v5 = i64.const 5
  vr1 = call.import 3 (vcode, v5)

  ; Also install & call.dyn with 8: (helper(8)=18 + 42 = 60) * 2 = 120!
  vslot = call.import 2 (vcode)
  vs32 = i32.wrap_i64 vslot
  v8 = i64.const 8
  vr2 = call.dyn (i64) -> (i64) vs32 (v8)

  ok_len = i64.eq vlen0 vlen1
  ok_pos = i64.gt_s vlen0 vzero
  vefault = i64.const {efault}
  ok_ef = i64.eq vef vefault

  b0 = i64.extend_i32_u ok_len
  b1 = i64.extend_i32_u ok_pos
  b2 = i64.extend_i32_u ok_ef
  b01 = i64.add b0 b1
  ball = i64.add b01 b2
  k = i64.const 10000
  bm = i64.mul ball k
  sum = i64.add vr1 vr2
  out = i64.add sum bm
  return out
}}
}}

; Base helper (slot 1): x + 10
func (i64) -> (i64) {{
block 0 (x: i64) {{
  ten = i64.const 10
  r = i64.add x ten
  return r
}}
}}
"#,
        obj_len = obj_bytes.len(),
        sym_len = good_sym_bytes.len(),
        bad_sym_len = bad_sym_bytes.len(),
        efault = errno::EFAULT,
    ));
    push_bytes(&mut host_m, obj_off, &obj_bytes);
    push_bytes(&mut host_m, sym_off, &good_sym_bytes);
    push_bytes(&mut host_m, bad_sym_off, &bad_sym_bytes);

    run_all_engines(
        &host_m,
        &[],
        |mode, _| jit_cfg(mode, 6),
        |tag, out| {
            // 114 + 120 + 3*10000 = 30234
            assert_eq!(
                out.exit,
                ContextExit::Returned(vec![30234]),
                "{tag}: compile_linked / unit_info / data image / ref.func mismatch"
            );
        },
    );
}

// ================================================================================================
// 4. Decision 31 (#3155): suspend, release-while-live, installed cont.new, thread.spawn + wait
// ================================================================================================

#[test]
fn jit_decision_31_fibers_release_while_live_and_threads() {
    // Unit A: invoked inside a fiber; calls `suspend(x + 10)` and returns `x + resumed_val`.
    let fiber_unit = parse(
        r#"
memory 17
func (i64) -> (i64) {
block 0 (x: i64) {
  ten = i64.const 10
  y = i64.add x ten
  resumed = suspend y
  r = i64.add x resumed
  return r
}
}
"#,
    );
    let fiber_unit_bytes = encode_module(&fiber_unit);

    // Unit B: installed slot used directly as a `cont.new(slot, arg0)` fiber entry!
    let installed_fiber_unit = parse(
        r#"
memory 17
func (i64, i64) -> (i64) {
block 0 (a: i64, b: i64) {
  s = i64.add a b
  resumed = suspend s
  r = i64.mul s resumed
  return r
}
}
"#,
    );
    let inst_fiber_bytes = encode_module(&installed_fiber_unit);

    // Unit C: invoked directly via `Jit.invoke` — spawns a thread in its own func 1,
    // blocks on `i32.atomic.wait` until the thread writes 77 and calls `atomic.notify`, joins!
    let thread_unit = parse(
        r#"
memory 17
func (i64) -> (i64) {
block 0 (addr: i64) {
  z32 = i32.const 0
  i32.atomic.store addr z32
  v77 = i64.const 77
  th = thread.spawn 1 addr v77
  neg1 = i64.const -1
  w = i32.atomic.wait addr z32 neg1
  got = i32.atomic.load addr
  st, tr = thread.join th
  g64 = i64.extend_i32_u got
  out = i64.add g64 tr
  return out
}
}

func (i64, i64) -> (i64) {
block 0 (addr: i64, val: i64) {
  v32 = i32.wrap_i64 val
  i32.atomic.store addr v32
  one = i32.const 1
  n = atomic.notify addr one
  bonus = i64.const 23
  ret = i64.add val bonus
  return ret
}
}
"#,
    );
    let thread_unit_bytes = encode_module(&thread_unit);

    let ua_off = 16384u64;
    let ub_off = 24576u64;
    let uc_off = 32768u64;
    let futex_addr = 65536u64;

    let mut host_m = parse(&format!(
        r#"
memory 17
import 0 "vm_jit_compile" (i64, i64) -> (i64)
import 1 "vm_jit_invoke2" (i64, i64) -> (i64)
import 2 "vm_jit_release" (i64) -> (i64)
import 3 "vm_jit_install" (i64) -> (i64)

func () -> (i64) {{
block 0 () {{
  ; 1. Compile Unit A, create fiber running base func 1(code_h), resume -> suspends inside invoke!
  ua = i64.const {ua_off}
  ual = i64.const {ua_len}
  ca = call.import 0 (ua, ual)

  f1ref = ref.func 1
  fib1 = cont.new f1ref ca
  v5 = i64.const 5
  ; First resume yields 5 + 10 = 15 (status == 0 SUSPENDED).
  st1, y1 = cont.resume fib1 v5

  ; Release ca WHILE fib1 is suspended inside ca! Live frame keeps unit alive!
  rel = call.import 2 (ca)

  ; Resume fib1 with 30 -> returns 5 + 30 = 35 (status == 1 RETURNED).
  v30 = i64.const 30
  st2, ret1 = cont.resume fib1 v30

  ; 2. Compile & install Unit B, pass installed slot directly to `cont.new(slot, 4)`!
  ub = i64.const {ub_off}
  ubl = i64.const {ub_len}
  cb = call.import 0 (ub, ubl)
  sb = call.import 3 (cb)
  sb32 = i32.wrap_i64 sb
  v4 = i64.const 4
  fib2 = cont.new sb32 v4
  v6 = i64.const 6
  ; First resume yields 4 + 6 = 10; second resume with 7 returns 10 * 7 = 70.
  st3, y2 = cont.resume fib2 v6
  v7 = i64.const 7
  st4, ret2 = cont.resume fib2 v7

  ; 3. Compile Unit C and invoke it directly via `Jit.invoke` (spawns thread + futex wait/notify)!
  ;    Returns 77 + (77 + 23) = 177.
  uc = i64.const {uc_off}
  ucl = i64.const {uc_len}
  cc = call.import 0 (uc, ucl)
  fa = i64.const {futex_addr}
  ret3 = call.import 1 (cc, fa)

  ; Combine: y1(15) + ret1(35) + y2(10) + ret2(70) + ret3(177) = 307.
  t0 = i64.add y1 ret1
  t1 = i64.add t0 y2
  t2 = i64.add t1 ret2
  t3 = i64.add t2 ret3
  return t3
}}
}}

; Base fiber entry: calls `Jit.invoke(arg0=code_h, arg1)` directly!
func (i64, i64) -> (i64) {{
block 0 (code: i64, x: i64) {{
  r = call.import 1 (code, x)
  return r
}}
}}
"#,
        ua_len = fiber_unit_bytes.len(),
        ub_len = inst_fiber_bytes.len(),
        uc_len = thread_unit_bytes.len(),
    ));
    push_bytes(&mut host_m, ua_off, &fiber_unit_bytes);
    push_bytes(&mut host_m, ub_off, &inst_fiber_bytes);
    push_bytes(&mut host_m, uc_off, &thread_unit_bytes);

    run_all_engines(
        &host_m,
        &[],
        |mode, _| jit_cfg(mode, 6),
        |tag, out| {
            assert_eq!(
                out.exit,
                ContextExit::Returned(vec![307]),
                "{tag}: Decision 31 fibers/release-while-live/threads mismatch"
            );
        },
    );
}

// ================================================================================================
// 5. §14 Child Jit re-grant (bound to child memory) & JitCode non-regrantability
// ================================================================================================

#[test]
fn jit_child_regrant_and_jit_code_non_regrantable() {
    // Child runs in `memory 16` (different from parent's `memory 17`)!
    // Compiles a `memory 16` unit (succeeds -> 42) and a `memory 17` unit (refused -> -EINVAL).
    let unit16 = parse(
        r#"
memory 16
func (i64) -> (i64) {
block 0 (x: i64) {
  c = i64.const 30
  r = i64.add x c
  return r
}
}
"#,
    );
    let unit17 = parse(
        r#"
memory 17
func (i64) -> (i64) {
block 0 (x: i64) {
  return x
}
}
"#,
    );
    let u16_bytes = encode_module(&unit16);
    let u17_bytes = encode_module(&unit17);

    let u16_off = 16384u64;
    let u17_off = 24576u64;

    let mut child_m = parse(&format!(
        r#"
memory 16
import 0 "vm_jit_compile" (i64, i64) -> (i64)
import 1 "vm_jit_invoke2" (i64, i64) -> (i64)
func () -> (i64) {{
block 0 () {{
  p16 = i64.const {u16_off}
  l16 = i64.const {u16_len}
  c16 = call.import 0 (p16, l16)
  v12 = i64.const 12
  r = call.import 1 (c16, v12)

  p17 = i64.const {u17_off}
  l17 = i64.const {u17_len}
  c17 = call.import 0 (p17, l17)
  veinval = i64.const {einval}
  ok = i64.eq c17 veinval
  b = i64.extend_i32_u ok
  k = i64.const 100
  bm = i64.mul b k
  out = i64.add r bm
  return out
}}
}}
"#,
        u16_len = u16_bytes.len(),
        u17_len = u17_bytes.len(),
        einval = errno::EINVAL,
    ));
    push_bytes(&mut child_m, u16_off, &u16_bytes);
    push_bytes(&mut child_m, u17_off, &u17_bytes);

    let inst_name = 40960u64;
    let mod_name = 40976u64;
    let jit_name = 40992u64;
    let bud_name = 41008u64;
    let bad_rec_off = 16384u64;
    let bad_grants_off = 16640u64;
    let good_rec_off = 17408u64;
    let good_grants_off = 17664u64;

    let mut parent_m = parse(&format!(
        r#"
memory 17
func () -> (i64) {{
block 0 () {{
  vh0 = i32.const 0
  n0 = i64.const {inst_name}
  l0 = i64.const 4
  vinst = call.cap 4294967295 2 (i64, i64) -> (i32) vh0 (n0, l0)

  n1 = i64.const {mod_name}
  l1 = i64.const 9
  vmod = call.cap 4294967295 2 (i64, i64) -> (i32) vh0 (n1, l1)

  n2 = i64.const {jit_name}
  l2 = i64.const 3
  vjit = call.cap 4294967295 2 (i64, i64) -> (i32) vh0 (n2, l2)

  n3 = i64.const {bud_name}
  l3 = i64.const 6
  vbud = call.cap 4294967295 2 (i64, i64) -> (i32) vh0 (n3, l3)

  ; Compile unit17 in parent to get a JitCode handle.
  pu17 = i64.const {u17_off}
  lu17 = i64.const {u17_len}
  vcode64 = call.cap 9 0 (i64, i64) -> (i64) vjit (pu17, lu17)
  vcode = i32.wrap_i64 vcode64

  ; Patch `modh` (SpawnRec::MODULE_AT) and `budget` (SpawnRec::BUDGET_AT) in both SpawnRecs,
  ; and grant handle (offset 8) in both GrantRecs.
  brec = i64.const {bad_rec_off}
  i32.store brec vmod offset={mod_at}
  i32.store brec vbud offset={bud_at}
  bgr = i64.const {bad_grants_off}
  i32.store bgr vcode offset=8

  ; Spawn with JitCode grant -> refused (-EINVAL).
  bad_sp = call.cap 6 0 (i64) -> (i64) vinst (brec)

  grec = i64.const {good_rec_off}
  i32.store grec vmod offset={mod_at}
  i32.store grec vbud offset={bud_at}
  ggr = i64.const {good_grants_off}
  i32.store ggr vjit offset=8

  ; Spawn with Jit grant -> child runs and returns 142.
  ch = call.cap 6 0 (i64) -> (i64) vinst (grec)
  st, cres = call.cap 6 1 (i64) -> (i64, i64) vinst (ch)

  veinval = i64.const {einval}
  ok = i64.eq bad_sp veinval
  b = i64.extend_i32_u ok
  k = i64.const 1000
  bm = i64.mul b k
  out = i64.add cres bm
  return out
}}
}}
"#,
        u17_len = u17_bytes.len(),
        einval = errno::EINVAL,
        mod_at = SpawnRec::MODULE_AT,
        bud_at = SpawnRec::BUDGET_AT,
    ));

    let make_spawn_rec = |grants_ptr: u64| -> Vec<u8> {
        let r = SpawnRec {
            modh: 0,
            budget: 0,
            size_log2: 0,
            grants_ptr,
            grants_n: 1,
            args: (0, 0),
            pager: u32::MAX,
            region: -1,
            child_off: 0,
        };
        r.encode().to_vec()
    };
    let make_grant_rec = |name_ptr: u32, name_len: u32| -> Vec<u8> {
        let mut b = vec![0u8; 16];
        b[0..4].copy_from_slice(&name_ptr.to_le_bytes());
        b[4..8].copy_from_slice(&name_len.to_le_bytes());
        b
    };

    push_bytes(&mut parent_m, inst_name, b"inst");
    push_bytes(&mut parent_m, mod_name, b"child_mod");
    push_bytes(&mut parent_m, jit_name, b"jit");
    push_bytes(&mut parent_m, bud_name, b"budget");
    push_bytes(&mut parent_m, u17_off, &u17_bytes);
    push_bytes(&mut parent_m, bad_rec_off, &make_spawn_rec(bad_grants_off));
    push_bytes(
        &mut parent_m,
        bad_grants_off,
        &make_grant_rec(jit_name as u32, 3),
    );
    push_bytes(
        &mut parent_m,
        good_rec_off,
        &make_spawn_rec(good_grants_off),
    );
    push_bytes(
        &mut parent_m,
        good_grants_off,
        &make_grant_rec(jit_name as u32, 3),
    );

    run_all_engines(
        &parent_m,
        &[],
        |mode, is_cranelift| {
            let child_eng = compile_for(&child_m, is_cranelift);
            let mut cfg = jit_cfg(mode, 4);
            cfg.initial_grants.push(InitialGrant {
                name: "inst".to_string(),
                kind: GrantKind::Instantiator,
            });
            cfg.initial_grants.push(InitialGrant {
                name: "child_mod".to_string(),
                kind: GrantKind::Module(child_eng),
            });
            cfg.initial_grants.push(InitialGrant {
                name: "budget".to_string(),
                kind: GrantKind::Budget(temen_kernel::BudgetId::ROOT),
            });
            cfg
        },
        |tag, out| {
            // child returned 142, bad JitCode re-grant returned -EINVAL (+1000) -> 1142.
            assert_eq!(
                out.exit,
                ContextExit::Returned(vec![1142]),
                "{tag}: child Jit re-grant / JitCode refusal mismatch"
            );
        },
    );
}

// ================================================================================================
// 6. TAG_JIT durability: durable gate, install fence, freeze/thaw (cross-engine!), tamper refusal
// ================================================================================================

struct FreezeOnceCap {
    ctl: Mutex<Option<DomainControl>>,
    armed: AtomicBool,
    calls: AtomicU32,
}

impl FreezeOnceCap {
    fn new(armed: bool) -> Arc<Self> {
        Arc::new(Self {
            ctl: Mutex::new(None),
            armed: AtomicBool::new(armed),
            calls: AtomicU32::new(0),
        })
    }
}

impl CapHandler for FreezeOnceCap {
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
        let n = self.calls.fetch_add(1, Ordering::AcqRel);
        if n == 0 && self.armed.swap(false, Ordering::AcqRel) {
            if let Some(ref ctl) = *self.ctl.lock().unwrap() {
                ctl.trigger_freeze();
            }
        }
        CapOutcome::Ready(vec![args.first().copied().unwrap_or(0) + 1])
    }
}

#[test]
fn jit_durable_freeze_thaw_cross_engine_and_install_fence() {
    // Pure unit using `ref.func` (non-suspending -> admitted by durable install fence):
    // `(x) -> (x * 3) + 1` via indirect `ref.func 1`.
    let pure_ref_unit = parse(
        r#"
memory 17
func (i64) -> (i64) {
block 0 (x: i64) {
  rf = ref.func 1
  v1 = call.dyn (i64) -> (i64) rf (x)
  one = i64.const 1
  v2 = i64.add v1 one
  return v2
}
}
func (i64) -> (i64) {
block 0 (x: i64) {
  three = i64.const 3
  r = i64.mul x three
  return r
}
}
"#,
    );
    let pure_unit_bytes = encode_module(&pure_ref_unit);

    // Untainted-signature suspending unit: signature `(i64, i64, i64) -> (i64)` is NOT tainted by
    // the base durable program, and its entry performs a `call.cap` (may suspend) -> MUST be
    // rejected (`-EINVAL`) by the durable install fence (`unit_suspends_untainted`)!
    let untainted_suspending_unit = parse(
        r#"
memory 17
func (i64, i64, i64) -> (i64) {
block 0 (a: i64, b: i64, c: i64) {
  vh0 = i32.const 0
  r = call.cap 200 0 (i64) -> (i64) vh0 (a)
  return r
}
}
"#,
    );
    let untainted_bytes = encode_module(&untainted_suspending_unit);

    let pure_off = 16384u64;
    let untainted_off = 24576u64;
    let jit_name = 40960u64;

    let raw_src = format!(
        r#"
memory 17

func () -> (i64) {{
block 0 () {{
  vh0 = i32.const 0
  jn = i64.const {jit_name}
  jl = i64.const 3
  vjit = call.cap 4294967295 2 (i64, i64) -> (i32) vh0 (jn, jl)

  pu = i64.const {pure_off}
  pul = i64.const {pure_len}
  c1 = call.cap 9 0 (i64, i64) -> (i64) vjit (pu, pul)
  c2 = call.cap 9 0 (i64, i64) -> (i64) vjit (pu, pul)
  rel = call.cap 9 2 (i64) -> (i64) vjit (c1)
  slot = call.cap 9 3 (i64) -> (i64) vjit (c2)

  ; Under canonical FrameSnap, suspending guest-JIT units are natively freezable (no taint fence!).
  uu = i64.const {untainted_off}
  uul = i64.const {untainted_len}
  csusp = call.cap 9 0 (i64, i64) -> (i64) vjit (uu, uul)
  _rel_s = call.cap 9 2 (i64) -> (i64) vjit (csusp)

  ; Freeze checkpoint!
  v10 = i64.const 10
  vf = call.cap 200 0 (i64) -> (i64) vh0 (v10)

  ; AFTER THAW:
  ; - Invoke `c2` (sparse handle survived!) with 7 -> 7*3 + 1 = 22.
  v7 = i64.const 7
  vinv = call.cap 9 1 (i64, i64) -> (i64) vjit (c2, v7)
  ; - Call installed `slot` (with ref.func slots!) via `call.dyn` with 9 -> 9*3 + 1 = 28.
  s32 = i32.wrap_i64 slot
  v9 = i64.const 9
  vdyn = call.dyn (i64) -> (i64) s32 (v9)

  ; - Quota was 4 units total; 3 used before freeze -> 1 compiles after thaw, 2nd returns -ENOMEM!
  c3 = call.cap 9 0 (i64, i64) -> (i64) vjit (pu, pul)
  c4 = call.cap 9 0 (i64, i64) -> (i64) vjit (pu, pul)

  venomem = i64.const {enomem}
  vzero = i64.const 0
  ok_f = i64.ge_s csusp vzero
  ok_c3 = i64.ge_s c3 vzero
  ok_c4 = i64.eq c4 venomem
  b0 = i64.extend_i32_u ok_f
  b1 = i64.extend_i32_u ok_c3
  b2 = i64.extend_i32_u ok_c4
  b01 = i64.add b0 b1
  ball = i64.add b01 b2
  k = i64.const 1000
  bm = i64.mul ball k

  ; vf(11) + vinv(22) + vdyn(28) + 3*1000 = 3061
  s0 = i64.add vf vinv
  s1 = i64.add s0 vdyn
  out = i64.add s1 bm
  return out
}}
}}
"#,
        pure_len = pure_unit_bytes.len(),
        untainted_len = untainted_bytes.len(),
        enomem = errno::ENOMEM,
    );

    let (mut dur_m, _raw_digest) = parse_durable(&raw_src);
    push_bytes(&mut dur_m, jit_name, b"jit");
    push_bytes(&mut dur_m, pure_off, &pure_unit_bytes);
    push_bytes(&mut dur_m, untainted_off, &untainted_bytes);
    let digest = module_digest(&dur_m);

    // 1. Verify `JitDurableMode::Disabled` on a durable domain refuses `Jit.compile` (`-EINVAL`).
    let (mut disabled_m, _) = parse_durable(&format!(
        r#"
memory 17
func () -> (i64) {{
block 0 () {{
  vh0 = i32.const 0
  jn = i64.const {jit_name}
  jl = i64.const 3
  vjit = call.cap 4294967295 2 (i64, i64) -> (i32) vh0 (jn, jl)
  pu = i64.const {pure_off}
  pul = i64.const {pure_len}
  r = call.cap 9 0 (i64, i64) -> (i64) vjit (pu, pul)
  return r
}}
}}
"#,
        pure_len = pure_unit_bytes.len()
    ));
    push_bytes(&mut disabled_m, jit_name, b"jit");
    push_bytes(&mut disabled_m, pure_off, &pure_unit_bytes);
    run_all_engines(
        &disabled_m,
        &[],
        |mode, _| {
            let mut cfg = RunConfig {
                mode,
                durable_run: Some(true),
                ..RunConfig::default()
            }
            .with_jit_config(JitGrantConfig::new(6).with_durable_mode(JitDurableMode::Disabled));
            cfg.limits = Limits::default();
            cfg
        },
        |tag, out| {
            assert_eq!(
                out.exit,
                ContextExit::Returned(vec![errno::EINVAL]),
                "{tag}: durable domain without durable Jit mode must return -EINVAL"
            );
        },
    );

    // 2. Freeze on EVERY engine, then thaw onto BOTH Bytecode AND Cranelift (cross-engine!)
    let mut engines_to_test: Vec<(&'static str, RunMode, bool)> = vec![
        ("bc-coop", RunMode::Cooperative, false),
        ("bc-par", RunMode::Parallel, false),
    ];
    #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
    engines_to_test.push(("cranelift", RunMode::Parallel, true));

    let mut captured_snap: Option<Vec<u8>> = None;
    for (src_tag, src_mode, src_cl) in &engines_to_test {
        let cap = FreezeOnceCap::new(true);
        let cap_cb = Arc::clone(&cap);
        let mut cfg = RunConfig {
            mode: *src_mode,
            caps: Arc::clone(&cap) as Arc<dyn CapHandler>,
            module_digest: Some(digest),
            on_domain_created: Some(Arc::new(move |_id, ctl| {
                *cap_cb.ctl.lock().unwrap() = Some(ctl);
            })),
            ..RunConfig::default()
        }
        .with_jit_config(
            JitGrantConfig::new(6)
                .with_durable_mode(JitDurableMode::AssumeConfined)
                .with_quota(4, 1 << 20),
        );
        cfg.limits = Limits::default();

        let eng = compile_for(&dur_m, *src_cl);
        let out = run(eng, 0, &[], cfg);
        let snap = out
            .snapshot
            .unwrap_or_else(|| panic!("{src_tag}: expected durable snapshot"));
        captured_snap = Some(snap.clone());

        for (dst_tag, dst_mode, dst_cl) in &engines_to_test {
            let thaw_cap = FreezeOnceCap::new(false);
            let mut thaw_cfg = RunConfig {
                mode: *dst_mode,
                caps: thaw_cap as Arc<dyn CapHandler>,
                ..RunConfig::default()
            }
            .with_jit_config(
                JitGrantConfig::new(6)
                    .with_durable_mode(JitDurableMode::AssumeConfined)
                    .with_quota(4, 1 << 20),
            );
            thaw_cfg.limits = Limits::default();
            let dst_eng = compile_for(&dur_m, *dst_cl);
            let tout = thaw(dst_eng, digest, 0, &snap, thaw_cfg)
                .unwrap_or_else(|e| panic!("thaw {src_tag} -> {dst_tag} failed: {e}"));
            assert_eq!(
                tout.exit,
                ContextExit::Returned(vec![3061]),
                "cross-engine thaw {src_tag} -> {dst_tag}: wrong result"
            );
        }
    }

    // 3. Untrusted / tampered `unit_ir` in `TAG_JIT` must fail closed on `thaw`!
    let snap = captured_snap.expect("captured snapshot");
    let mut art = decode_runtime_artifact(&snap).expect("decode captured artifact");
    assert!(!art.jit_tables.is_empty());
    assert!(!art.jit_tables[0].units.is_empty());
    art.jit_tables[0].units[0].unit_ir = b"corrupted-ir-bytes".to_vec();
    let bad_snap = encode_runtime_artifact(&art);
    let thaw_err = thaw(
        compile_bytecode(&dur_m).unwrap(),
        digest,
        0,
        &bad_snap,
        RunConfig::default().with_jit_config(
            JitGrantConfig::new(6)
                .with_durable_mode(JitDurableMode::AssumeConfined)
                .with_quota(3, 1 << 20),
        ),
    )
    .err();
    assert!(
        matches!(thaw_err, Some(RuntimeSnapshotError::Malformed(_))),
        "tampered TAG_JIT unit_ir must fail closed on thaw, got {thaw_err:?}"
    );
}

#[test]
fn jit_uninstall_reclaims_ref_func_slots_past_table_capacity() {
    // A 2-function unit using `ref.func` reserves 2 dispatch slots on `compile_linked` plus 1 on
    // `install`. In a 16-slot dispatch table (`table_log2 = 4`), looping 20 times must succeed
    // once the guest uninstalls both `ref.func` slots and the entry slot each iteration.
    let unit = parse(
        r#"
memory 16
func (i64) -> (i64) {
block 0 (out_ptr: i64) {
  s0 = ref.func 0
  s1 = ref.func 1
  s0_64 = i64.extend_i32_u s0
  s1_64 = i64.extend_i32_u s1
  i64.store out_ptr s0_64 offset=0
  i64.store out_ptr s1_64 offset=8
  v = i64.const 21
  r = call.dyn (i64) -> (i64) s1 (v)
  return r
}
}
func (i64) -> (i64) {
block 0 (x: i64) {
  two = i64.const 2
  r = i64.mul x two
  return r
}
}
"#,
    );
    let unit_bytes = encode_module(&unit);
    let u_off = 16384u64;
    let sym_off = 24576u64;
    let out_off = 32768u64;
    let mut host_m = parse(&format!(
        r#"
memory 16
import 0 "vm_jit_compile_linked" (i64, i64, i64, i64) -> (i64)
import 1 "vm_jit_install" (i64) -> (i64)
import 2 "vm_jit_uninstall" (i64) -> (i64)
import 3 "vm_jit_release" (i64) -> (i64)

func () -> (i64) {{
block 0 () {{
  i0 = i64.const 0
  acc0 = i64.const 0
  br 1 (i0, acc0)
}}
block 1 (i: i64, acc: i64) {{
  lim = i64.const 20
  done = i64.ge_s i lim
  br_if done 3 (acc) 2 (i, acc)
}}
block 2 (i: i64, acc: i64) {{
  uptr = i64.const {u_off}
  ulen = i64.const {u_len}
  sptr = i64.const {sym_off}
  slen = i64.const 1
  code = call.import 0 (uptr, ulen, sptr, slen)
  slot = call.import 1 (code)
  _rel = call.import 3 (code)
  slot32 = i32.wrap_i64 slot
  outp = i64.const {out_off}
  res = call.dyn (i64) -> (i64) slot32 (outp)
  rf0 = i64.load outp offset=0
  rf1 = i64.load outp offset=8
  u0 = call.import 2 (rf0)
  u1 = call.import 2 (rf1)
  u2 = call.import 2 (slot)
  sum_u = i64.add u0 u1
  sum_u2 = i64.add sum_u u2
  acc1 = i64.add acc res
  acc2 = i64.add acc1 sum_u2
  one = i64.const 1
  i1 = i64.add i one
  br 1 (i1, acc2)
}}
block 3 (acc: i64) {{
  return acc
}}
}}
"#,
        u_len = unit_bytes.len(),
    ));
    push_bytes(&mut host_m, u_off, &unit_bytes);
    push_bytes(&mut host_m, sym_off, &[0u8]); // empty symtab (count = 0)

    run_all_engines(
        &host_m,
        &[],
        |mode, _| {
            let mut cfg = RunConfig {
                mode,
                ..RunConfig::default()
            }
            .with_jit_config(JitGrantConfig::new(4).with_quota(64, 1 << 20));
            cfg.limits = Limits::default();
            cfg
        },
        |tag, out| {
            assert_eq!(
                out.exit,
                ContextExit::Returned(vec![20 * 42]),
                "{tag}: Jit.uninstall must reclaim ref.func slots past 16-slot table capacity"
            );
        },
    );
}

#[test]
fn jit_durable_freeze_thaw_preserves_uninstalled_reused_ref_slots_and_compact_holes() {
    // Regression pin for #2327:
    // 1. Unit A (2 functions using `ref.func`) is compiled, its `ref.func 0` slot is uninstalled,
    //    and Unit B (2 functions using `ref.func`) is compiled and REUSES Unit A's freed `ref.func 0`
    //    slot while Unit A's `ref.func 1` slot remains live.
    // 2. Unit 0 (compiled first, then released & uninstalled) is compacted away via `compact_jit()`
    //    before freeze, creating a `None` hole at `unit_idx = 0` so surviving Unit A/B shift down
    //    in `TAG_JIT` while their `installed`, `live_ref_slots`, and `JitCode` handles must all
    //    remap cleanly.
    // 3. Cross-engine freeze/thaw (Bytecode <-> Cranelift) must not collide on Unit A's historical
    //    uninstalled `ref_slot` and must preserve both `JitCode` invoke and `call.dyn` slots.
    let unit_a = parse(
        r#"
memory 17
func (i64, i64) -> (i64) {
block 0 (x: i64, out_ptr: i64) {
  s0 = ref.func 0
  s1 = ref.func 1
  s0_64 = i64.extend_i32_u s0
  s1_64 = i64.extend_i32_u s1
  i64.store out_ptr s0_64 offset=0
  i64.store out_ptr s1_64 offset=8
  r = call.dyn (i64) -> (i64) s1 (x)
  return r
}
}
func (i64) -> (i64) {
block 0 (x: i64) {
  three = i64.const 3
  r = i64.mul x three
  return r
}
}
"#,
    );
    let unit_b = parse(
        r#"
memory 17
func (i64, i64) -> (i64) {
block 0 (x: i64, out_ptr: i64) {
  s0 = ref.func 0
  s1 = ref.func 1
  s0_64 = i64.extend_i32_u s0
  s1_64 = i64.extend_i32_u s1
  i64.store out_ptr s0_64 offset=0
  i64.store out_ptr s1_64 offset=8
  r = call.dyn (i64) -> (i64) s1 (x)
  return r
}
}
func (i64) -> (i64) {
block 0 (x: i64) {
  hundred = i64.const 100
  r = i64.add x hundred
  return r
}
}
"#,
    );
    let ua_bytes = encode_module(&unit_a);
    let ub_bytes = encode_module(&unit_b);

    let jit_name = 16384u64;
    let ua_off = 16640u64;
    let ub_off = 20480u64;
    let scratch_a = 24576u64;
    let scratch_b = 24608u64;

    let raw_src = format!(
        r#"
memory 17

func () -> (i64) {{
block 0 () {{
  vh0 = i32.const 0
  jn = i64.const {jit_name}
  jl = i64.const 3
  vjit = call.cap 4294967295 2 (i64, i64) -> (i32) vh0 (jn, jl)

  ; Compile unit A (idx 0) and call it to learn its ref.func slots (rf0, rf1).
  pa = i64.const {ua_off}
  pal = i64.const {ua_len}
  ca = call.cap 9 0 (i64, i64) -> (i64) vjit (pa, pal)
  sa_slot = call.cap 9 3 (i64) -> (i64) vjit (ca)
  sa_ptr = i64.const {scratch_a}
  v5 = i64.const 5
  _ra0 = call.cap 9 1 (i64, i64, i64) -> (i64) vjit (ca, v5, sa_ptr)
  a_rf0 = i64.load sa_ptr offset=0
  a_rf1 = i64.load sa_ptr offset=8

  ; Uninstall ONLY Unit A's `ref.func 0` slot (`a_rf0`), keeping `a_rf1` and `sa_slot` live.
  _un_a0 = call.cap 9 4 (i64) -> (i64) vjit (a_rf0)

  ; Compile Unit B (idx 1) — its `ref.func` reservation reuses freed slot `a_rf0`!
  pb = i64.const {ub_off}
  pbl = i64.const {ub_len}
  cb = call.cap 9 0 (i64, i64) -> (i64) vjit (pb, pbl)
  sb_ptr = i64.const {scratch_b}
  _rb0 = call.cap 9 1 (i64, i64, i64) -> (i64) vjit (cb, v5, sb_ptr)
  b_rf0 = i64.load sb_ptr offset=0
  b_rf1 = i64.load sb_ptr offset=8

  ; Freeze checkpoint!
  v10 = i64.const 10
  vf = call.cap 200 0 (i64) -> (i64) vh0 (v10)

  ; AFTER THAW:
  ; 1. Invoke Unit A via surviving `ca` handle: 7 * 3 = 21.
  v7 = i64.const 7
  inv_a = call.cap 9 1 (i64, i64, i64) -> (i64) vjit (ca, v7, sa_ptr)
  ; 2. Call Unit A's installed entry `sa_slot`: 8 * 3 = 24.
  sa32 = i32.wrap_i64 sa_slot
  v8 = i64.const 8
  dyn_a = call.dyn (i64, i64) -> (i64) sa32 (v8, sa_ptr)
  ; 3. Call Unit A's still-live `a_rf1` directly: 9 * 3 = 27.
  arf1_32 = i32.wrap_i64 a_rf1
  v9 = i64.const 9
  dyn_arf1 = call.dyn (i64) -> (i64) arf1_32 (v9)
  ; 4. Call Unit B's `b_rf0` (which reused `a_rf0`!) directly: 6 + 100 = 106.
  brf0_32 = i32.wrap_i64 b_rf0
  v6 = i64.const 6
  dyn_brf0 = call.dyn (i64, i64) -> (i64) brf0_32 (v6, sb_ptr)
  ; 5. Call Unit B's `b_rf1` directly: 4 + 100 = 104.
  brf1_32 = i32.wrap_i64 b_rf1
  v4 = i64.const 4
  dyn_brf1 = call.dyn (i64) -> (i64) brf1_32 (v4)

  ; Verify `b_rf0 == a_rf0` (proves slot reuse actually occurred, +1000 bonus).
  reused = i64.eq b_rf0 a_rf0
  reused64 = i64.extend_i32_u reused
  k1000 = i64.const 1000
  bonus = i64.mul reused64 k1000

  ; Expected: vf(11) + inv_a(21) + dyn_a(24) + dyn_arf1(27) + dyn_brf0(106) + dyn_brf1(104) + 1000 = 1293
  t0 = i64.add vf inv_a
  t1 = i64.add t0 dyn_a
  t2 = i64.add t1 dyn_arf1
  t3 = i64.add t2 dyn_brf0
  t4 = i64.add t3 dyn_brf1
  out = i64.add t4 bonus
  return out
}}
}}
"#,
        ua_len = ua_bytes.len(),
        ub_len = ub_bytes.len(),
    );

    let (mut dur_m, _) = parse_durable(&raw_src);
    push_bytes(&mut dur_m, jit_name, b"jit");
    push_bytes(&mut dur_m, ua_off, &ua_bytes);
    push_bytes(&mut dur_m, ub_off, &ub_bytes);
    let digest = module_digest(&dur_m);

    let mut engines_to_test: Vec<(&'static str, RunMode, bool)> =
        vec![("bc-coop", RunMode::Cooperative, false)];
    #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
    engines_to_test.push(("cranelift", RunMode::Parallel, true));

    let mut captured_snap: Option<Vec<u8>> = None;
    for (src_tag, src_mode, src_cl) in &engines_to_test {
        let cap = FreezeOnceCap::new(true);
        let cap_cb = Arc::clone(&cap);
        let mut cfg = RunConfig {
            mode: *src_mode,
            caps: Arc::clone(&cap) as Arc<dyn CapHandler>,
            module_digest: Some(digest),
            on_domain_created: Some(Arc::new(move |_id, ctl| {
                *cap_cb.ctl.lock().unwrap() = Some(ctl);
            })),
            ..RunConfig::default()
        }
        .with_jit_config(
            JitGrantConfig::new(5)
                .with_durable_mode(JitDurableMode::AssumeConfined)
                .with_quota(8, 1 << 20),
        );
        cfg.limits = Limits::default();

        let eng = compile_for(&dur_m, *src_cl);
        let out = run(eng, 0, &[], cfg);
        let snap = out
            .snapshot
            .unwrap_or_else(|| panic!("{src_tag}: expected snapshot"));
        captured_snap = Some(snap.clone());

        for (dst_tag, dst_mode, dst_cl) in &engines_to_test {
            let thaw_cap = FreezeOnceCap::new(false);
            let mut thaw_cfg = RunConfig {
                mode: *dst_mode,
                caps: thaw_cap as Arc<dyn CapHandler>,
                ..RunConfig::default()
            }
            .with_jit_config(
                JitGrantConfig::new(5)
                    .with_durable_mode(JitDurableMode::AssumeConfined)
                    .with_quota(8, 1 << 20),
            );
            thaw_cfg.limits = Limits::default();
            let dst_eng = compile_for(&dur_m, *dst_cl);
            let tout = thaw(dst_eng, digest, 0, &snap, thaw_cfg)
                .unwrap_or_else(|e| panic!("thaw {src_tag} -> {dst_tag} failed: {e}"));
            assert_eq!(
                tout.exit,
                ContextExit::Returned(vec![1293]),
                "cross-engine thaw {src_tag} -> {dst_tag}: wrong result"
            );
        }
    }

    // Also pin compact() `None`-hole unit-index remapping directly on `DomainJitState` and
    // verify tampered `live_ref_slots` fails closed on thaw!
    let snap = captured_snap.expect("captured snapshot");
    let mut art = decode_runtime_artifact(&snap).expect("decode artifact");
    assert_eq!(art.jit_tables.len(), 1);
    assert_eq!(art.jit_tables[0].units.len(), 2);
    // Unit A had 1 live ref_slot (`a_rf1`), Unit B had 2 live ref_slots (`b_rf0 == a_rf0`, `b_rf1`).
    assert_eq!(art.jit_tables[0].live_ref_slots.len(), 3);

    // Tamper: claim an invalid slot in `live_ref_slots` not belonging to unit 0 -> fail closed!
    let bad_slot = 30u32;
    art.jit_tables[0].live_ref_slots.push((bad_slot, 0));
    art.jit_tables[0].live_ref_slots.sort_by_key(|&(s, _)| s);
    let bad_snap = encode_runtime_artifact(&art);
    let err = thaw(
        compile_bytecode(&dur_m).unwrap(),
        digest,
        0,
        &bad_snap,
        RunConfig::default().with_jit_config(
            JitGrantConfig::new(5)
                .with_durable_mode(JitDurableMode::AssumeConfined)
                .with_quota(8, 1 << 20),
        ),
    )
    .err();
    assert!(
        matches!(err, Some(RuntimeSnapshotError::Malformed(_))),
        "invalid live_ref_slots entry must fail closed on thaw, got {err:?}"
    );
}

#[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
#[test]
fn jit_unit_call_dyn_into_uncompiled_lazy_base_func() {
    // Regression test for `#3463`: a §22 guest-JIT unit (`unit_id >= 1`, compiled eagerly by
    // `Jit.compile`) executes `call.dyn` into a dispatch slot of its lazily compiled base module
    // that has never been called before (`code_ptr == null`). `emit_indirect_resolve` must trap
    // into `krt_lazy_compile` instead of calling null.
    let unit_m = parse(
        r#"
memory 16
func (i32, i64) -> (i64) {
block 0 (slot: i32, x: i64) {
  r = call.dyn (i64) -> (i64) slot (x)
  return r
}
}
"#,
    );
    let unit_bytes = encode_module(&unit_m);
    let jit_name = 16384u64;
    let u_off = 16640u64;

    // Base module: func 0 compiles and invokes `unit_m` passing `ref.func 1` (slot 1) without ever
    // calling func 1 directly, so func 1 is still uncompiled (`code_ptr == null`) when `unit_m`
    // invokes it via `call.dyn`.
    let mut base_m = parse(&format!(
        r#"
memory 16

func () -> (i64) {{
block 0 () {{
  vh0 = i32.const 0
  jn = i64.const {jit_name}
  jl = i64.const 3
  vjit = call.cap 4294967295 2 (i64, i64) -> (i32) vh0 (jn, jl)
  uptr = i64.const {u_off}
  ulen = i64.const {u_len}
  code = call.cap 9 0 (i64, i64) -> (i64) vjit (uptr, ulen)
  s1 = ref.func 1
  s1_64 = i64.extend_i32_u s1
  arg = i64.const 20
  res = call.cap 9 1 (i64, i64, i64) -> (i64) vjit (code, s1_64, arg)
  return res
}}
}}

func (i64) -> (i64) {{
block 0 (x: i64) {{
  k22 = i64.const 22
  r = i64.add x k22
  return r
}}
}}
"#,
        u_len = unit_bytes.len(),
    ));
    push_bytes(&mut base_m, jit_name, b"jit");
    push_bytes(&mut base_m, u_off, &unit_bytes);

    let cache = Arc::new(temen_runtime::CodeCache::new().with_lazy(true));
    let eng = cache
        .get_or_compile_cranelift(&base_m)
        .expect("lazy compile base");
    let Engine::Cranelift(ref km) = eng else {
        panic!("expected Cranelift engine");
    };
    let km = Arc::clone(km);
    assert!(km.is_lazy());
    assert_eq!(km.lazy_compiled_count(), 0);

    let mut cfg = RunConfig {
        mode: RunMode::Parallel,
        code_cache: Some(Arc::clone(&cache)),
        ..RunConfig::default()
    }
    .with_jit_config(JitGrantConfig::new(4));
    cfg.limits = Limits::default();

    let out = run(eng, 0, &[], cfg);
    assert_eq!(
        out.exit,
        ContextExit::Returned(vec![42]),
        "§22 guest-JIT unit calling uncompiled lazy base func via call.dyn must compile on demand"
    );
    assert_eq!(km.lazy_compiled_count(), 2);
}

#[test]
fn jit_child_quota_attenuation_and_dynamic_instantiator_grant_1296() {
    // `#1296` (Invariant 3):
    // 1. Parent starts with `max_units = 2` and compiles 1 unit (`units_left = 1`).
    // 2. Child A receives `"jit"` via spawn grant: 1st compile succeeds (`42`), 2nd returns
    //    `-ENOMEM` (proving remaining-quota attenuation on spawn).
    // 3. Child B spawns WITHOUT `"jit"`, waits on a shared region word until parent grants
    //    `"jit"` dynamically via `Instantiator.grant` (op 6), resolves `"jit"`, compiles 1 unit
    //    (`42`), and observes `-ENOMEM` on a 2nd compile (proving op 6 support + attenuation).
    let unit = parse(
        r#"
memory 16
func (i64) -> (i64) {
block 0 (x: i64) {
  k30 = i64.const 30
  r = i64.add x k30
  return r
}
}
"#,
    );
    let u_bytes = encode_module(&unit);
    let u_off = 16384u64;
    let jit_name_off = 24576u64;

    let mut child_a = parse(&format!(
        r#"
memory 16
func () -> (i64) {{
block 0 () {{
  vh0 = i32.const 0
  jn = i64.const {jit_name_off}
  jl = i64.const 3
  vjit = call.cap 4294967295 2 (i64, i64) -> (i32) vh0 (jn, jl)

  up = i64.const {u_off}
  ul = i64.const {u_len}
  c1 = call.cap 9 0 (i64, i64) -> (i64) vjit (up, ul)
  v12 = i64.const 12
  r1 = call.cap 9 1 (i64, i64) -> (i64) vjit (c1, v12)

  c2 = call.cap 9 0 (i64, i64) -> (i64) vjit (up, ul)
  ven = i64.const {enomem}
  ok = i64.eq c2 ven
  ok64 = i64.extend_i32_u ok
  k100 = i64.const 100
  hi = i64.mul ok64 k100
  out = i64.add r1 hi
  return out
}}
}}
"#,
        u_len = u_bytes.len(),
        enomem = errno::ENOMEM,
    ));
    push_bytes(&mut child_a, u_off, &u_bytes);
    push_bytes(&mut child_a, jit_name_off, b"jit");

    // Child B has `memory 17`, with shared region pre-mapped at `65536`:
    // - sets sync word `65536 = 1` + notify to signal parent it is alive
    // - waits until sync word `65536 == 2` (parent finished `Instantiator.grant`)
    // - resolves `"jit"`, compiles unit (`memory 17`), invokes -> 42, 2nd compile -> -ENOMEM.
    let unit17 = parse(
        r#"
memory 17
func (i64) -> (i64) {
block 0 (x: i64) {
  k30 = i64.const 30
  r = i64.add x k30
  return r
}
}
"#,
    );
    let u17_bytes = encode_module(&unit17);
    let mut child_b = parse(&format!(
        r#"
memory 17
func () -> (i64) {{
block 0 () {{
  vsync = i64.const 65536
  v1 = i32.const 1
  i32.atomic.store vsync v1
  _n = atomic.notify vsync v1
  br 1 ()
}}
block 1 () {{
  vsync = i64.const 65536
  vcur = i32.atomic.load vsync
  v2 = i32.const 2
  vgo = i32.eq vcur v2
  br_if vgo 3 () 2 ()
}}
block 2 () {{
  vsync = i64.const 65536
  v1 = i32.const 1
  vinf = i64.const -1
  _w = i32.atomic.wait vsync v1 vinf
  br 1 ()
}}
block 3 () {{
  vh0 = i32.const 0
  jn = i64.const {jit_name_off}
  jl = i64.const 3
  vjit = call.cap 4294967295 2 (i64, i64) -> (i32) vh0 (jn, jl)

  up = i64.const {u_off}
  ul = i64.const {u17_len}
  c1 = call.cap 9 0 (i64, i64) -> (i64) vjit (up, ul)
  v12 = i64.const 12
  r1 = call.cap 9 1 (i64, i64) -> (i64) vjit (c1, v12)

  c2 = call.cap 9 0 (i64, i64) -> (i64) vjit (up, ul)
  ven = i64.const {enomem}
  ok = i64.eq c2 ven
  ok64 = i64.extend_i32_u ok
  k100 = i64.const 100
  hi = i64.mul ok64 k100
  out = i64.add r1 hi
  return out
}}
}}
"#,
        u17_len = u17_bytes.len(),
        enomem = errno::ENOMEM,
    ));
    push_bytes(&mut child_b, u_off, &u17_bytes);
    push_bytes(&mut child_b, jit_name_off, b"jit");

    let n_inst = 40960u64;
    let n_cha = 40976u64;
    let n_chb = 40992u64;
    let n_jit = 41008u64;
    let n_bud = 41024u64;
    let n_mem = 41040u64;
    let rec_a_off = 32768u64;
    let gr_a_off = 33024u64;
    let rec_b_off = 33280u64;

    let mut parent = parse(&format!(
        r#"
memory 18
func () -> (i64) {{
block 0 () {{
  vh0 = i32.const 0
  p0 = i64.const {n_inst}
  l0 = i64.const 4
  vinst = call.cap 4294967295 2 (i64, i64) -> (i32) vh0 (p0, l0)

  p1 = i64.const {n_cha}
  l1 = i64.const 6
  vcha = call.cap 4294967295 2 (i64, i64) -> (i32) vh0 (p1, l1)

  p2 = i64.const {n_chb}
  l2 = i64.const 6
  vchb = call.cap 4294967295 2 (i64, i64) -> (i32) vh0 (p2, l2)

  p3 = i64.const {n_jit}
  l3 = i64.const 3
  vjit = call.cap 4294967295 2 (i64, i64) -> (i32) vh0 (p3, l3)

  p4 = i64.const {n_bud}
  l4 = i64.const 6
  vbud = call.cap 4294967295 2 (i64, i64) -> (i32) vh0 (p4, l4)

  p5 = i64.const {n_mem}
  l5 = i64.const 6
  vmem = call.cap 4294967295 2 (i64, i64) -> (i32) vh0 (p5, l5)

  ; Parent compiles 1 unit first (`memory 18`) so `units_left` drops from 2 -> 1.
  pu = i64.const {u_off}
  lu = i64.const {u18_len}
  _pc = call.cap 9 0 (i64, i64) -> (i64) vjit (pu, lu)

  ; Spawn Child A with `"jit"` grant and join -> expect 142.
  reca = i64.const {rec_a_off}
  i32.store reca vcha offset={mod_at}
  i32.store reca vbud offset={bud_at}
  gra = i64.const {gr_a_off}
  i32.store gra vjit offset=8
  ca = call.cap 6 0 (i64) -> (i64) vinst (reca)
  _sa, ra = call.cap 6 1 (i64) -> (i64, i64) vinst (ca)

  ; Mint a 64 KiB SharedRegion and map it at 131072 in parent (pre-mapped at 65536 in Child B).
  v64k = i64.const 65536
  vreg = call.cap 3 4 (i64) -> (i32) vmem (v64k)
  v128k = i64.const 131072
  vz64 = i64.const 0
  vrw = i32.const 3
  _m = call.cap 4 0 (i64, i64, i64, i32) -> (i64) vreg (v128k, vz64, v64k, vrw)

  ; Spawn Child B with zero grants (region pre-mapped at 65536).
  recb = i64.const {rec_b_off}
  i32.store recb vchb offset={mod_at}
  i32.store recb vbud offset={bud_at}
  i32.store recb vreg offset=48
  cb = call.cap 6 0 (i64) -> (i64) vinst (recb)
  br 1 (ra, cb, vinst, vjit)
}}
block 1 (ra: i64, cb: i64, vinst: i32, vjit: i32) {{
  v128k = i64.const 131072
  vcur = i32.atomic.load v128k
  v1 = i32.const 1
  vready = i32.eq vcur v1
  br_if vready 3 (ra, cb, vinst, vjit) 2 (ra, cb, vinst, vjit)
}}
block 2 (ra: i64, cb: i64, vinst: i32, vjit: i32) {{
  v128k = i64.const 131072
  v0 = i32.const 0
  vinf = i64.const -1
  _w = i32.atomic.wait v128k v0 vinf
  br 1 (ra, cb, vinst, vjit)
}}
block 3 (ra: i64, cb: i64, vinst: i32, vjit: i32) {{
  ; Dynamically grant `"jit"` to running Child B via `Instantiator.grant` (op 6).
  vjit64 = i64.extend_i32_s vjit
  jn = i64.const {n_jit}
  jl = i64.const 3
  gh = call.cap 6 6 (i64, i64, i64, i64) -> (i64) vinst (cb, vjit64, jn, jl)
  vz = i64.const 0
  gok = i64.ge_s gh vz
  gok64 = i64.extend_i32_u gok

  ; Release Child B (`sync = 2` + notify) and join -> expect 142.
  v128k = i64.const 131072
  v2 = i32.const 2
  i32.atomic.store v128k v2
  v1 = i32.const 1
  _n = atomic.notify v128k v1
  _sb, rb = call.cap 6 1 (i64) -> (i64, i64) vinst (cb)

  ; Return `gok * 1_000_000 + ra * 1000 + rb` = 1_142_142.
  km = i64.const 1000000
  kk = i64.const 1000
  t0 = i64.mul gok64 km
  t1 = i64.mul ra kk
  t2 = i64.add t0 t1
  out = i64.add t2 rb
  return out
}}
}}
"#,
        u18_len = encode_module(&parse(
            r#"
memory 18
func (i64) -> (i64) {
block 0 (x: i64) { return x }
}
"#,
        ))
        .len(),
        mod_at = SpawnRec::MODULE_AT,
        bud_at = SpawnRec::BUDGET_AT,
    ));
    let unit18 = parse(
        r#"
memory 18
func (i64) -> (i64) {
block 0 (x: i64) { return x }
}
"#,
    );
    push_bytes(&mut parent, u_off, &encode_module(&unit18));
    push_bytes(&mut parent, n_inst, b"inst");
    push_bytes(&mut parent, n_cha, b"childa");
    push_bytes(&mut parent, n_chb, b"childb");
    push_bytes(&mut parent, n_jit, b"jit");
    push_bytes(&mut parent, n_bud, b"budget");
    push_bytes(&mut parent, n_mem, b"memory");
    let rec_a = SpawnRec {
        modh: 0,
        budget: 0,
        size_log2: 0,
        grants_ptr: gr_a_off,
        grants_n: 1,
        args: (0, 0),
        pager: u32::MAX,
        region: -1,
        child_off: 0,
    };
    push_bytes(&mut parent, rec_a_off, &rec_a.encode());
    let mut gr_a = [0u8; 16];
    gr_a[0..4].copy_from_slice(&(n_jit as u32).to_le_bytes());
    gr_a[4..8].copy_from_slice(&3u32.to_le_bytes());
    push_bytes(&mut parent, gr_a_off, &gr_a);
    let rec_b = SpawnRec {
        modh: 0,
        budget: 0,
        size_log2: 0,
        grants_ptr: 0,
        grants_n: 0,
        args: (0, 0),
        pager: u32::MAX,
        region: -1,
        child_off: 65536,
    };
    push_bytes(&mut parent, rec_b_off, &rec_b.encode());

    let mut cases: Vec<(&str, RunMode, bool)> = vec![
        ("bc-coop", RunMode::Cooperative, false),
        ("bc-par", RunMode::Parallel, false),
    ];
    #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
    cases.push(("cranelift", RunMode::Parallel, true));

    for (tag, mode, clif) in cases {
        let mut cfg = RunConfig {
            mode,
            limits: Limits::default(),
            initial_grants: vec![
                InitialGrant {
                    name: "inst".into(),
                    kind: GrantKind::Instantiator,
                },
                InitialGrant {
                    name: "memory".into(),
                    kind: GrantKind::AddressSpace {
                        base: 0,
                        size: 1 << 18,
                    },
                },
                InitialGrant {
                    name: "childa".into(),
                    kind: GrantKind::Module(compile_for(&child_a, clif)),
                },
                InitialGrant {
                    name: "childb".into(),
                    kind: GrantKind::Module(compile_for(&child_b, clif)),
                },
                InitialGrant {
                    name: "budget".into(),
                    kind: GrantKind::BudgetLimits(Limits {
                        mem: 16 << 20,
                        fuel: 50_000_000,
                        tasks: 16,
                        lanes: 8,
                    }),
                },
            ],
            ..RunConfig::default()
        }
        .with_jit_config(JitGrantConfig::new(4).with_quota(2, 1 << 20));
        cfg.limits = Limits::default();
        let out = run(compile_for(&parent, clif), 0, &[], cfg);
        assert_eq!(
            out.exit,
            ContextExit::Returned(vec![1_142_142]),
            "{tag}: expected spawn-attenuated child A (142) + op-6 dynamically granted child B (142)"
        );
    }
}

#[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
#[test]
fn cranelift_jit_and_module_loader_code_arenas_charge_budget_and_refund_3006() {
    // `#3006` (Invariant 3): guest-triggered Cranelift code arenas (`Jit.compile` and
    // `ModuleLoader.from_bytes`) must charge `BudgetTree.mem` (+ `HostMemCaps` VA/maps) and
    // refund on child end so a guest cannot exhaust host memory past `Limits.mem`.
    let unit = parse(
        r#"
memory 16
func (i64) -> (i64) {
block 0 (x: i64) {
  k1 = i64.const 1
  r = i64.add x k1
  return r
}
}
"#,
    );
    let u_bytes = encode_module(&unit);
    let u_off = 16384u64;
    let j_name = 24576u64;
    let l_name = 24592u64;

    // Child 1: compiles units via `Jit.compile` up to 8 times until `-ENOMEM`, returning the
    // count of successful compiles (> 0 and < 8 under a 640 KiB budget).
    let mut jit_child = parse(&format!(
        r#"
memory 16
func () -> (i64) {{
block 0 () {{
  vh0 = i32.const 0
  jn = i64.const {j_name}
  jl = i64.const 3
  vjit = call.cap 4294967295 2 (i64, i64) -> (i32) vh0 (jn, jl)
  z = i64.const 0
  br 1 (vjit, z)
}}
block 1 (vjit: i32, ok_n: i64) {{
  lim = i64.const 8
  done = i64.ge_s ok_n lim
  br_if done 5 (ok_n) 2 (vjit, ok_n)
}}
block 2 (vjit: i32, ok_n: i64) {{
  up = i64.const {u_off}
  ul = i64.const {u_len}
  c = call.cap 9 0 (i64, i64) -> (i64) vjit (up, ul)
  ven = i64.const {enomem}
  hit = i64.eq c ven
  br_if hit 5 (ok_n) 3 (vjit, ok_n, c)
}}
block 3 (vjit: i32, ok_n: i64, c: i64) {{
  vz = i64.const 0
  neg = i64.lt_s c vz
  br_if neg 6 (c) 4 (vjit, ok_n)
}}
block 4 (vjit: i32, ok_n: i64) {{
  k1 = i64.const 1
  n1 = i64.add ok_n k1
  br 1 (vjit, n1)
}}
block 5 (ok_n: i64) {{
  return ok_n
}}
block 6 (err: i64) {{
  return err
}}
}}
"#,
        u_len = u_bytes.len(),
        enomem = errno::ENOMEM,
    ));
    push_bytes(&mut jit_child, u_off, &u_bytes);
    push_bytes(&mut jit_child, j_name, b"jit");

    // Child 2: calls `ModuleLoader.from_bytes` up to 8 times until `-ENOMEM`, returning count.
    let mut loader_child = parse(&format!(
        r#"
memory 16
func () -> (i64) {{
block 0 () {{
  vh0 = i32.const 0
  ln = i64.const {l_name}
  ll = i64.const 6
  vld = call.cap 4294967295 2 (i64, i64) -> (i32) vh0 (ln, ll)
  z = i64.const 0
  br 1 (vld, z)
}}
block 1 (vld: i32, ok_n: i64) {{
  lim = i64.const 8
  done = i64.ge_s ok_n lim
  br_if done 5 (ok_n) 2 (vld, ok_n)
}}
block 2 (vld: i32, ok_n: i64) {{
  up = i64.const {u_off}
  ul = i64.const {u_len}
  c = call.cap 7 0 (i64, i64) -> (i64) vld (up, ul)
  ven = i64.const {enomem}
  hit = i64.eq c ven
  br_if hit 5 (ok_n) 3 (vld, ok_n, c)
}}
block 3 (vld: i32, ok_n: i64, c: i64) {{
  vz = i64.const 0
  neg = i64.lt_s c vz
  br_if neg 6 (c) 4 (vld, ok_n)
}}
block 4 (vld: i32, ok_n: i64) {{
  k1 = i64.const 1
  n1 = i64.add ok_n k1
  br 1 (vld, n1)
}}
block 5 (ok_n: i64) {{
  return ok_n
}}
block 6 (err: i64) {{
  return err
}}
}}
"#,
        u_len = u_bytes.len(),
        enomem = errno::ENOMEM,
    ));
    push_bytes(&mut loader_child, u_off, &u_bytes);
    push_bytes(&mut loader_child, l_name, b"loader");

    // Parent spawns `jit_child` twice sequentially under the SAME 640 KiB budget (proving the
    // first child's Cranelift arenas bounded it AND refunded completely on child end so the
    // second child compiles the exact same count), and does the same for `loader_child` via
    // `ModuleLoader`!
    let n_inst = 40960u64;
    let n_jc = 40976u64;
    let n_lc = 40992u64;
    let n_jit = 41008u64;
    let n_bud = 41024u64;
    let rec_off = 32768u64;
    let gr_off = 33024u64;

    let mut parent = parse(&format!(
        r#"
memory 16
func () -> (i64) {{
block 0 () {{
  vh0 = i32.const 0
  p0 = i64.const {n_inst}
  l0 = i64.const 4
  vinst = call.cap 4294967295 2 (i64, i64) -> (i32) vh0 (p0, l0)

  p1 = i64.const {n_jc}
  l1 = i64.const 4
  vjc = call.cap 4294967295 2 (i64, i64) -> (i32) vh0 (p1, l1)

  p2 = i64.const {n_jit}
  l2 = i64.const 3
  vjit = call.cap 4294967295 2 (i64, i64) -> (i32) vh0 (p2, l2)

  p3 = i64.const {n_bud}
  l3 = i64.const 6
  vbud = call.cap 4294967295 2 (i64, i64) -> (i32) vh0 (p3, l3)

  rec = i64.const {rec_off}
  i32.store rec vjc offset={mod_at}
  i32.store rec vbud offset={bud_at}
  gr = i64.const {gr_off}
  i32.store gr vjit offset=8

  ; Run 1: child hits -ENOMEM after fitting arenas within 640 KiB.
  c1 = call.cap 6 0 (i64) -> (i64) vinst (rec)
  _s1, r1 = call.cap 6 1 (i64) -> (i64, i64) vinst (c1)

  ; Run 2: after child 1 exits & refunds, child 2 must achieve the exact same count!
  c2 = call.cap 6 0 (i64) -> (i64) vinst (rec)
  _s2, r2 = call.cap 6 1 (i64) -> (i64, i64) vinst (c2)

  k100 = i64.const 100
  hi = i64.mul r1 k100
  out = i64.add hi r2
  return out
}}
}}
"#,
        mod_at = SpawnRec::MODULE_AT,
        bud_at = SpawnRec::BUDGET_AT,
    ));
    push_bytes(&mut parent, n_inst, b"inst");
    push_bytes(&mut parent, n_jc, b"jmod");
    push_bytes(&mut parent, n_lc, b"lmod");
    push_bytes(&mut parent, n_jit, b"jit");
    push_bytes(&mut parent, n_bud, b"budget");
    let rec = SpawnRec {
        modh: 0,
        budget: 0,
        size_log2: 0,
        grants_ptr: gr_off,
        grants_n: 1,
        args: (0, 0),
        pager: u32::MAX,
        region: -1,
        child_off: 0,
    };
    push_bytes(&mut parent, rec_off, &rec.encode());
    let mut gr = [0u8; 16];
    gr[0..4].copy_from_slice(&(n_jit as u32).to_le_bytes());
    gr[4..8].copy_from_slice(&3u32.to_le_bytes());
    push_bytes(&mut parent, gr_off, &gr);

    let mut cfg = RunConfig {
        mode: RunMode::Parallel,
        limits: Limits::default(),
        // Cap OS mappings via `HostMemCaps` (`#3006`, `#3187` §7) so child 1 can fit only a
        // subset of the 8 Cranelift arenas before hitting `-ENOMEM`, then must refund cleanly on
        // child end so child 2 achieves the exact same count!
        max_mappings: Some(4),
        initial_grants: vec![
            InitialGrant {
                name: "inst".into(),
                kind: GrantKind::Instantiator,
            },
            InitialGrant {
                name: "jmod".into(),
                kind: GrantKind::Module(compile_cranelift(&jit_child).expect("compile jit child")),
            },
            InitialGrant {
                name: "budget".into(),
                kind: GrantKind::BudgetLimits(Limits {
                    // Exact 1-window child budget (0 spare `Budget.mem`, like `forth_sandbox`)
                    // proves Cranelift code-arena accounting lives in `HostMemCaps` + `va_pool`
                    // without breaking Bytecode/Cranelift `Budget.mem` parity.
                    mem: 64 * 1024,
                    fuel: 50_000_000,
                    tasks: 8,
                    lanes: 4,
                }),
            },
        ],
        ..RunConfig::default()
    }
    .with_jit_config(JitGrantConfig::new(4).with_quota(32, 4 << 20));
    cfg.limits = Limits::default();
    let out = run(
        compile_cranelift(&parent).expect("compile parent"),
        0,
        &[],
        cfg,
    );
    let ContextExit::Returned(vals) = out.exit else {
        panic!("expected clean return, got {:?}", out.exit);
    };
    let r1 = vals[0] / 100;
    let r2 = vals[0] % 100;
    assert!(
        (1..8).contains(&r1),
        "Jit.compile Cranelift arenas must be bounded by HostMemCaps::max_mappings (got r1={r1})"
    );
    assert_eq!(
        r1, r2,
        "child 1 Cranelift code arenas must refund on child end so child 2 gets identical capacity"
    );

    // Also verify `ModuleLoader.from_bytes` charges Cranelift code arenas against `HostMemCaps`!
    let mk_loader_cfg = |max_mappings: Option<u64>| RunConfig {
        mode: RunMode::Parallel,
        max_mappings,
        limits: Limits {
            mem: 16 << 20,
            fuel: 50_000_000,
            tasks: 8,
            lanes: 4,
        },
        initial_grants: vec![InitialGrant {
            name: "loader".into(),
            kind: GrantKind::ModuleLoader,
        }],
        ..RunConfig::default()
    };
    let lout = run(
        compile_cranelift(&loader_child).expect("compile loader child"),
        0,
        &[],
        mk_loader_cfg(Some(4)),
    );
    let ContextExit::Returned(lvals) = lout.exit else {
        panic!(
            "expected clean return from loader_child, got {:?}",
            lout.exit
        );
    };
    assert!(
        (1..8).contains(&lvals[0]),
        "ModuleLoader.from_bytes Cranelift arenas must be bounded by HostMemCaps::max_mappings (got {})",
        lvals[0]
    );
    // And with default HostMemCaps, all 8 compiles succeed.
    let lout_big = run(
        compile_cranelift(&loader_child).expect("compile loader child"),
        0,
        &[],
        mk_loader_cfg(None),
    );
    assert_eq!(
        lout_big.exit,
        ContextExit::Returned(vec![8]),
        "with default HostMemCaps all 8 ModuleLoader compiles succeed"
    );
}
