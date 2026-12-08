//! libFuzzer target for the §3.5 **coverage walk** (`temen_runtime::powerbox::coverage_remap`) —
//! the grouped-import binding hinge. On arbitrary requirement/provider `(name, sig)` lists the
//! walk must never panic, and a returned remap must actually witness coverage:
//!
//! * one remap entry per required op, each **in range** of the provider's op list;
//! * the mapped provider op's signature **equals** the required signature;
//! * the mapped provider op's name **equals** the required name.
//!
//! A violated invariant here is a mis-bind: a consumer-local op silently dispatching to the
//! wrong provider op — the exact bug class coverage binding exists to prevent.
//!
//! Run: `cargo +nightly fuzz run coverage_walk`
#![no_main]

use libfuzzer_sys::fuzz_target;
use temen_ir::{FuncType, ValType};

/// Decode a small `(name, sig)` pool from raw fuzz bytes: names from a tiny alphabet (so
/// requirement/provider names collide often — the interesting case), signatures from a small
/// shape pool (ditto).
fn ops(data: &mut &[u8]) -> Vec<(String, FuncType)> {
    let tys = [ValType::I32, ValType::I64, ValType::F32, ValType::F64];
    let mut out = Vec::new();
    let n = data.first().copied().unwrap_or(0) % 9;
    *data = data.get(1..).unwrap_or(&[]);
    for _ in 0..n {
        let b = data.first().copied().unwrap_or(0);
        *data = data.get(1..).unwrap_or(&[]);
        let name = format!("op{}", b % 5);
        let nparams = (b >> 3) % 4;
        let params = (0..nparams)
            .map(|i| tys[((b as usize) + i as usize) % tys.len()])
            .collect();
        let results = if b & 0x40 != 0 {
            vec![tys[(b as usize >> 1) % tys.len()]]
        } else {
            vec![]
        };
        out.push((name, FuncType { params, results }));
    }
    out
}

fuzz_target!(|data: &[u8]| {
    let mut d = data;
    let req = ops(&mut d);
    let prov = ops(&mut d);
    let Some(remap) = temen_runtime::powerbox::coverage_remap(&req, &prov) else {
        return;
    };
    assert_eq!(remap.len(), req.len(), "one remap entry per required op");
    for (i, &p) in remap.iter().enumerate() {
        let p = p as usize;
        assert!(p < prov.len(), "remap entry in provider range");
        assert_eq!(prov[p].1, req[i].1, "mapped signature equals requirement");
        assert_eq!(prov[p].0, req[i].0, "mapped name equals requirement");
    }
});
