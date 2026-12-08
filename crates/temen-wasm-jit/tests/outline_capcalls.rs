//! **Cap-call outlining** ([`temen_wasm_jit::outline_cap_calls`]) — the transform that lets a reactor
//! whose hot `tick` interleaves compute with an inline `call.cap` (a `display.present` / `keyboard.poll`
//! once per frame) emit to wasm without a source change. A `call.cap` is outside the emitter's compute
//! subset, and emittability is per whole function, so one inline cap call keeps the whole function
//! (its hot loop included) on the interpreter. Outlining hoists each `call.cap` into an integer-
//! signature wrapper — a cross-tier leaf — so the hot function becomes pure compute + a `Call` and emits.
//!
//! This proves the transform's two contracts at the interpreter level: it (1) **flips emittability**
//! (a `call.cap`-bearing entry goes from `Unsupported` to emittable, with the wrapper cross-tier), and
//! (2) **preserves semantics** (running the module before vs after outlining, with the same host
//! servicing the cap, yields the identical result) — and that the rewritten module still **verifies**.
//! (The emitted↔interpreter cross-tier bridge is proven by `cross_tier.rs`; the full end-to-end with a
//! real `display` cap on the f64 Mandelbrot guest is proven by the browser JIT-reactor test.)

use std::sync::Arc;
use temen_kernel::{CapOutcome, ContextId, DomainId, GuestMem};
use temen_runtime::{
    compile_bytecode,
    driver::DomainSession,
    powerbox::{GrantKind, InitialGrant},
    CapHandler, RunConfig,
};
use temen_wasm_jit::{compile_module_reactor, outline_cap_calls};

// The entry (`f0`) is otherwise-emittable integer compute, but makes one inline `call.cap` to a
// host-fn capability (`cap_id::GUEST_IMPL_BASE` = type_id 13, op 0) whose handle arrives as the arg: it computes
// `host_proc(10, 20) + 5`. The host-fn adds its two args, so the result is `10 + 20 + 5 = 35`.
const SRC: &str = r#"
memory 16
func (i32) -> (i64) {
block 0 (v0: i32) {
  v1 = i64.const 10
  v2 = i64.const 20
  vr = call.cap 268435456 0 (i64, i64) -> (i64) v0(v1, v2)
  v3 = i64.const 5
  vsum = i64.add vr v3
  return vsum
  }
}
"#;

fn parse(src: &str) -> temen_ir::Module {
    let m = temen_text::parse_module(src).expect("parse");
    temen_verify::verify_module(&m).expect("verify");
    m
}

struct AddCap;
impl CapHandler for AddCap {
    fn call(
        &self,
        _domain: DomainId,
        _ctx: ContextId,
        _handle: i32,
        _type_id: u32,
        op: u32,
        args: &[i64],
        _mem: Option<&dyn GuestMem>,
    ) -> CapOutcome {
        assert_eq!(op, 0, "the guest calls op 0");
        CapOutcome::Ready(vec![args[0] + args[1]])
    }
}

/// Run `f0` on the bytecode interpreter with a host-fn capability that adds its two args, passing the
/// granted handle as the arg. Services the module's `call.cap` (inline before outlining, in the wrapper
/// after) identically either way.
fn run(m: &temen_ir::Module) -> Vec<i64> {
    let cfg = RunConfig {
        caps: Arc::new(AddCap),
        initial_grants: vec![InitialGrant {
            name: "add".into(),
            kind: GrantKind::Host {
                type_id: 268435456,
                inner_handle: 0,
            },
        }],
        ..RunConfig::default()
    };
    let mut r = DomainSession::new(compile_bytecode(m).expect("compile"), cfg).expect("open");
    let handle = temen_ir::handles::pack(0, 1);
    let out = r.call_func(0, &[handle as i64]);
    temen_runtime::exit_values(&out.exit)
        .expect("run f0")
        .to_vec()
}

#[test]
fn outlining_flips_emittability_and_preserves_semantics() {
    let mut m = parse(SRC);

    // Before: the entry's inline `call.cap` puts it outside the compute subset, so the reactor emit
    // fails (the whole guest, hot loop included, would stay on the interpreter).
    assert!(
        compile_module_reactor(&m, 0, false).is_err(),
        "an inline call.cap in the entry blocks emit",
    );
    let before = run(&m);
    assert_eq!(before, vec![35], "10 + 20 (host_proc) + 5");

    // Outline the call.cap into a wrapper function.
    outline_cap_calls(&mut m);
    assert_eq!(m.funcs.len(), 2, "exactly one cap-call wrapper is appended");
    // The rewritten module must still be well-formed (the wrapper's signature, value numbering, and
    // the 1:1 call-site rewrite all check out).
    temen_verify::verify_module(&m).expect("the outlined module verifies");

    // After: the entry is now pure compute + a `Call`, so it emits; the wrapper (which holds the
    // call.cap, an all-integer signature) is a cross-tier leaf.
    let (_wasm, emitted) = compile_module_reactor(&m, 0, false).expect("emittable after outlining");
    assert_eq!(
        emitted,
        vec![true, false],
        "the entry emits to wasm; the call.cap wrapper stays cross-tier",
    );

    // And the transform is semantics-preserving: same host, same result.
    let after = run(&m);
    assert_eq!(after, before, "outlining preserves interpreter semantics");
}
