//! The playground's **detached-child demo** (`browser/web/play.js`, the `detached` card), pinned on
//! every engine: a plain powerbox guest resolves `instantiator`, `addrspace`, `budget` and `child` by
//! name, mints a `SharedRegion`, maps it into its own window, and spawns **a copy of itself** (its
//! child image, which starts at its `_child` export) as a §5 detached child with the region
//! pre-mapped (`Instantiator` op 17, from a spawn record that names the region) — no grant list, no
//! `map` in the child. The child reads the parent's word through the alias, writes its answer beside
//! it, returns; the parent reads the answer back after `join`.

use temen_ir::Value;
use temen_run::{instantiate, run_powerbox, Backend, Outcome, RunConfig};

/// The card's source, verbatim.
const DEMO: &str = r#"memory 17
data 20480 "instantiator"
data 20496 "addrspace"
data 20512 "budget"
data 20528 "child"
export 0 func "_start" 0
export 1 func "_child" 1
func () -> (i64) {
block 0 () {
  vp0 = i64.const 20480
  vl0 = i64.const 12
  vinst = self.resolve vp0 vl0
  vp1 = i64.const 20496
  vl1 = i64.const 9
  vas = self.resolve vp1 vl1
  vp2 = i64.const 20512
  vl2 = i64.const 6
  vbud = self.resolve vp2 vl2
  vp3 = i64.const 20528
  vl3 = i64.const 5
  vchild = self.resolve vp3 vl3
  vlen = i64.const 65536
  vrh64 = call.cap 5 5 (i64) -> (i64) vas (vlen)
  vrh = i32.wrap_i64 vrh64
  vwo = i64.const 65536
  vro = i64.const 0
  vprot = i32.const 3
  vm0 = call.cap 4 0 (i64, i64, i64, i32) -> (i64) vrh (vwo, vro, vlen, vprot)
  vin = i64.const 41
  i64.store vwo vin
  ; the spawn record (op 17), 64 bytes at 20544; a field left 0 is none
  vrec = i64.const 20544
  vlog = i32.const 17
  i32.store vrec vlog ; @0 a 128 KiB window
  vnone = i32.const -1
  i32.store vrec vnone offset=4 ; @4 no pager
  i32.store vrec vchild offset=8 ; @8 the module: this program's child image
  i32.store vrec vbud offset=12 ; @12 the Budget its window spends
  i32.store vrec vrh offset=48 ; @48 the region, pre-mapped ...
  i64.store vrec vwo offset=56 ; @56 ... at 65536 of the child's window
  vc = call.cap 6 17 (i64) -> (i32) vinst (vrec)
  vj_st, vj = call.cap 6 1 (i32) -> (i64, i64) vinst (vc)
  vk = i64.const 1000
  vm = i64.mul vj vk
  vob = i64.const 65544
  vo = i64.load vob
  vr = i64.add vm vo
  return vr
  }
}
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

const EXPECT: i64 = 42 * 1000 + 82;

#[test]
fn self_spawned_detached_child_over_a_premapped_region_on_every_engine() {
    let m = temen_text::parse_module(DEMO).expect("parse");
    temen_verify::verify_module(&m).expect("verify");

    for backend in [Backend::Bytecode, Backend::Jit] {
        let out = instantiate(m.clone())
            .expect("instantiate")
            .run(backend, &RunConfig::default())
            .unwrap_or_else(|e| panic!("{backend:?} failed: {e}"))
            .outcome;
        assert_eq!(
            out,
            Outcome::Returned(vec![Value::I64(EXPECT)]),
            "{backend:?}"
        );
    }

    let run = run_powerbox(&m, b"").expect("CLI powerbox (JIT) runs");
    assert_eq!(
        run.outcome,
        Outcome::Returned(vec![Value::I64(EXPECT)]),
        "CLI powerbox on the JIT"
    );
}
