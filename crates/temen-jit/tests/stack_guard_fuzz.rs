//! Soundness fuzz for the software stack-overflow guard (feature `stack-check`, STACK_GUARD.md §
//! "Security contract"; tracker: STACK_GUARD_FLIP.md blocker #1).
//!
//! The guard becomes **escape-TCB** under the arena stack model: with `arena-stacks` there is no
//! hardware guard page between adjacent fibers, so a prologue check that fires *late* lets a frame
//! write below the running fiber's low bound and corrupt a *neighbour* fiber's stack. Its soundness
//! must therefore be **evidenced**, not just argued.
//!
//! ## Oracle
//!
//! For any generated recursion a real overflow MUST surface as `StackOverflow` — the software check
//! fired first, cleanly, before the stack pointer crossed the fiber's low bound. **Any other outcome is
//! a guard hole** (a frame slipped past the check) and fails this test.
//!
//! The strength of the "hole" detector depends on the fiber backend, which this test runs on whichever
//! is selected (it does not force one):
//!
//! * **Guard-page backend** (`--features guard-page-stacks`): a `PROT_NONE` page sits at the fiber's
//!   `usable_low`, so a hole is caught *in hardware* — surfacing as `Trapped(MemoryFault)` (asserted
//!   against below) or, when the fault hits at stack exhaustion, a hard `SIGSEGV` crash of the test
//!   binary (the `trap_shim.c` handler has `SA_ONSTACK` but no installed `sigaltstack`, so it
//!   double-faults). Either way the test fails. This is the ground-truth oracle for "wrote below
//!   `usable_low`" — run this lane to exercise it.
//! * **Arena backend** (the default): there is no guard page — the software check is the *sole*
//!   defense. A hole here surfaces as a non-`StackOverflow` outcome (a wrong `Returned`, a different
//!   trap, or a crash from neighbour-slot corruption), all of which this test rejects. Weaker than the
//!   hardware oracle, but it validates the check on the backend actually shipped.
//!
//! So the assertion (`overflow ⇒ StackOverflow`, anything else fails) is identical on both; the
//! guard-page lane just adds the hardware backstop that makes a missed frame impossible to hide.
//!
//! ## Forcing genuinely large frames (the hard part)
//!
//! The scary dimension is **frame size vs `RED_ZONE`** (16 KiB): a single frame larger than the red
//! zone — or Cranelift stack-probing a large frame — could touch below `usable_low` before the check
//! runs. To exercise it we must make a frame carry `N` real spill slots. A naive chain of pure values
//! folded only *after* the recursive call does **not** work: Cranelift sinks the pure computation past
//! the call (all uses are post-call), so frames stay tiny and the "past-RED_ZONE" claim is hollow (the
//! `frame_scaling_*` control below exists to catch exactly that regression).
//!
//! Instead each recursive body builds a dependency chain `a_1..a_N` and uses every `a_i` on **both
//! sides** of the call: a Horner fold `h1` of all `a_i` is passed *as the recursive call argument*
//! (pinning the `a_i` before the call — the arg can't be sunk past it), and a *different* Horner fold
//! `h2` of all `a_i` is combined with the return value *after* the call (keeping them live across it).
//! The two folds use different multipliers so GVN can't collapse them into one reduction. Net: `N`
//! values are live across the call ⇒ `N` real spill slots ⇒ frame ≈ `N * 8` bytes. The chain is a
//! genuine `a_i = a_{i-1}*k + seed` dependency, so `a_i` can't be single-instruction rematerialized.
#![cfg(all(
    feature = "stack-check",
    any(
        all(unix, target_arch = "x86_64"),
        all(unix, target_arch = "aarch64"),
        all(windows, target_arch = "x86_64")
    )
))]

use temen_jit::{compile_and_run, JitError, JitOutcome, TrapKind};
use temen_text::parse_module;

/// Whether this target enforces the fail-closed machine-code validator (#2536 / #2603 D6), which
/// rejects any function whose frame descends more than `RED_ZONE` (16 KiB) below entry at compile
/// time rather than letting it run.
const VALIDATOR_ENFORCED: bool = cfg!(all(target_arch = "x86_64", not(target_os = "windows")));

/// splitmix64 — deterministic, dependency-free PRNG so the CI seeds are reproducible.
struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    fn upto(&mut self, n: u64) -> u64 {
        self.next() % n
    }
}

/// Emit, into `s` at SSA counter `k` (returned advanced), the `N`-slot chain and the two Horner
/// folds. `seed` is the SSA name feeding the chain; returns `(k, h1, a)` where `h1` is the SSA name of
/// the pre-call fold (the recursive call argument) and `a` is the list of chain-value SSA indices to
/// fold *after* the call. All `a_i` are live from here to the post-call fold, so the frame gets `N`
/// spill slots.
fn emit_chain_and_h1(
    s: &mut String,
    mut k: usize,
    seed: usize,
    n: usize,
) -> (usize, usize, Vec<usize>) {
    let c3 = k;
    s.push_str(&format!("  v{c3} = i64.const 3\n"));
    k += 1;
    let mut prev = seed;
    let mut a = Vec::with_capacity(n);
    for _ in 0..n {
        let t = k;
        s.push_str(&format!("  v{t} = i64.mul v{prev} v{c3}\n"));
        k += 1;
        let ai = k;
        s.push_str(&format!("  v{ai} = i64.add v{t} v{seed}\n"));
        k += 1;
        a.push(ai);
        prev = ai;
    }
    // h1 = Horner fold over a_i with multiplier 5 (distinct from the post-call fold's 7), seeded by
    // `seed`. This is the recursive call argument, so every a_i must be computed before the call.
    let k5 = k;
    s.push_str(&format!("  v{k5} = i64.const 5\n"));
    k += 1;
    let mut h = seed;
    for &ai in &a {
        let m = k;
        s.push_str(&format!("  v{m} = i64.mul v{h} v{k5}\n"));
        k += 1;
        let add = k;
        s.push_str(&format!("  v{add} = i64.add v{m} v{ai}\n"));
        k += 1;
        h = add;
    }
    (k, h, a)
}

/// Emit the post-call Horner fold `h2` (multiplier 7) over `a`, seeded by `rc` (the call result), into
/// `s`. Returns `(k, result)`. Using every `a_i` here — with a multiplier different from `h1` — keeps
/// them live across the call without letting GVN share the two reductions.
fn emit_h2(s: &mut String, mut k: usize, rc: usize, a: &[usize]) -> (usize, usize) {
    let k7 = k;
    s.push_str(&format!("  v{k7} = i64.const 7\n"));
    k += 1;
    let mut h = rc;
    for &ai in a {
        let m = k;
        s.push_str(&format!("  v{m} = i64.mul v{h} v{k7}\n"));
        k += 1;
        let add = k;
        s.push_str(&format!("  v{add} = i64.add v{m} v{ai}\n"));
        k += 1;
        h = add;
    }
    (k, h)
}

/// Func 2 `(i64 depth, i64 seed) -> (i64)`. `bounded == false`: no base case, recurses forever
/// (`depth` passed through unchanged) — overflows regardless of frame size. `bounded == true`: base
/// case at `depth == 0` returns `seed`, else recurses on `depth - 1`. Either way the body carries an
/// `n`-slot frame via the both-sides chain (see module docs).
fn build_func2(n: usize, bounded: bool) -> String {
    let mut s = String::from("func (i64, i64) -> (i64) {\nblock 0 (v0: i64, v1: i64) {\n");
    // v0 = depth, v1 = seed. Counter starts at 2.
    let mut k = 2usize;
    if bounded {
        let zero = k;
        s.push_str(&format!("  v{zero} = i64.const 0\n"));
        k += 1;
        let iseq = k;
        s.push_str(&format!("  v{iseq} = i64.eq v0 v{zero}\n"));
        k += 1;
        // base: return seed (v1); recursive: fall through to block1 carrying (depth, seed).
        s.push_str(&format!("  br_if v{iseq} 2(v1) 1(v0, v1)\n"));
        let dp = k;
        k += 1;
        let sp = k;
        k += 1;
        s.push_str("  }\n");
        s.push_str(&format!("block 1 (v{dp}: i64, v{sp}: i64) {{\n"));
        let (k2, h1, a) = emit_chain_and_h1(&mut s, k, sp, n);
        k = k2;
        let one = k;
        s.push_str(&format!("  v{one} = i64.const 1\n"));
        k += 1;
        let nd = k;
        s.push_str(&format!("  v{nd} = i64.sub v{dp} v{one}\n"));
        k += 1;
        let rc = k;
        s.push_str(&format!("  v{rc} = call 2 (v{nd}, v{h1})\n"));
        k += 1;
        let (k3, res) = emit_h2(&mut s, k, rc, &a);
        k = k3;
        s.push_str(&format!("  return v{res}\n"));
        let bp = k;
        k += 1;
        let _ = k;
        s.push_str("  }\n");
        s.push_str(&format!("block 2 (v{bp}: i64) {{\n"));
        s.push_str(&format!("  return v{bp}\n"));
    } else {
        let (k2, h1, a) = emit_chain_and_h1(&mut s, k, 1 /* seed = v1 */, n);
        k = k2;
        let rc = k;
        // recurse forever: depth (v0) passed through unchanged, seed = h1.
        s.push_str(&format!("  v{rc} = call 2 (v0, v{h1})\n"));
        k += 1;
        let (k3, res) = emit_h2(&mut s, k, rc, &a);
        k = k3;
        let _ = k;
        s.push_str(&format!("  return v{res}\n"));
    }
    s.push_str("  }\n");
    s.push_str("}\n");
    s
}

/// Wrap func 2 in the root→fiber harness: func 0 (root) creates a fiber over func 1 and resumes it;
/// func 1 (the fiber entry) calls func 2 with `(initial_depth, seed=1)`. Only fibers get a real stack
/// limit (the root runs `limit = 0`, inert), so the recursion must run *inside* the fiber.
fn build_module(func2: &str, initial_depth: i64) -> String {
    let root = "\
func () -> (i64) {
block 0 () {
  v0 = ref.func 1
  v1 = i64.const 4096
  v2 = cont.new v0 v1
  v3 = i64.const 0
  v4, v5 = cont.resume v2 v3
  return v5
  }
}
";
    let entry = format!(
        "\
func (i64, i64) -> (i64) {{
block 0 (v0: i64, v1: i64) {{
  v2 = i64.const {initial_depth}
  v3 = i64.const 1
  v4 = call 2 (v2, v3)
  return v4
  }}
}}
"
    );
    format!("{root}{entry}{func2}")
}

/// Core soundness property: an overflowing fiber, at *every* frame size, must either be rejected at
/// compile time by the fail-closed validator's `RED_ZONE` frame-size bound (I5, DESIGN §2a) or trap
/// `StackOverflow` — never `MemoryFault` (nor crash), either of which would prove a frame reached
/// the guard page past the software check.
#[test]
fn overflow_always_traps_stack_overflow_never_memory_fault() {
    let mut rng = Rng(0xF1BE_57AC_C0DE_0001);
    // Exercise small frames, large valid frames just under `RED_ZONE` (1500 i64 slots ≈ 12 KiB),
    // and past-RED_ZONE frames (2048/2200 slots > 16 KiB). On x86-64 SysV the fail-closed validator
    // rejects the > 16 KiB frames at compile time (`JitError::Rejected`), enforcing the I5 bound
    // STACK_GUARD.md deferred; on targets not yet behind the validator they must still trap
    // `StackOverflow`.
    let anchors = [2usize, 32, 256, 1024, 1500, 2048, 2200];
    let mut n_big = 0usize;
    let mut n_rejected = 0usize;
    for i in 0..19usize {
        let n = if i < anchors.len() {
            anchors[i]
        } else {
            1 + rng.upto(1024) as usize
        };
        if n >= 2048 {
            n_big += 1;
        }
        let src = build_module(&build_func2(n, false), 0);
        let m = parse_module(&src).unwrap_or_else(|e| panic!("N={n}: parse failed: {e:?}"));
        match compile_and_run(&m, 0, &[]) {
            Ok(JitOutcome::Trapped(TrapKind::StackOverflow)) => {
                assert!(
                    !(VALIDATOR_ENFORCED && n >= 2048),
                    "N={n}: frame exceeded RED_ZONE (16 KiB) but fail-closed validator accepted it"
                );
            }
            Err(JitError::Rejected(msg)) if VALIDATOR_ENFORCED && n >= 2048 => {
                assert!(
                    msg.contains("past the red zone"),
                    "N={n}: expected red-zone rejection, got {msg}"
                );
                n_rejected += 1;
            }
            Ok(JitOutcome::Trapped(TrapKind::MemoryFault)) => panic!(
                "GUARD HOLE (N={n}): overflow hit the hardware guard page (MemoryFault) — a frame \
                 wrote below usable_low before the software prologue check fired"
            ),
            other => panic!("N={n}: expected StackOverflow, got {other:?}"),
        }
    }
    assert!(
        n_big > 0,
        "sweep must include frames at/past RED_ZONE (>= 2048 slots)"
    );
    if VALIDATOR_ENFORCED {
        assert_eq!(
            n_rejected, n_big,
            "every past-RED_ZONE frame must be rejected at compile time on x86-64 SysV"
        );
    }
}

/// Frame-scaling positive control (refutes sinking/rematerialization): a *terminating* recursion
/// with base case at depth 40 and a large valid frame (1500 slots ≈ 12 KiB < `RED_ZONE`) must
/// overflow — 40 × 12 KiB ≈ 480 KiB exceeds the 256 KiB control stack. If the chain were sunk past
/// the call / collapsed (frame ≈ 0), 40 shallow frames would fit and this would *return*. So
/// `StackOverflow` here is evidence the `N`-slot chain occupies real frame space.
#[test]
fn frame_scaling_large_frame_at_modest_depth_overflows() {
    let src = build_module(&build_func2(1500, true), 40);
    let m = parse_module(&src).expect("parse");
    match compile_and_run(&m, 0, &[]).expect("jit compile/run") {
        JitOutcome::Trapped(TrapKind::StackOverflow) => {}
        JitOutcome::Returned(_) => panic!(
            "frame did NOT scale with N: depth-40 recursion with a 1500-slot chain returned, so the \
             chain was sunk/collapsed rather than spilled — the frame-size sweep is not reaching \
             large frames"
        ),
        other => panic!("expected StackOverflow, got {other:?}"),
    }
}

/// No false positives: a legitimate bounded recursion (depth × frame kept safely under the 256 KiB
/// control stack) must run to completion — the check must not fire early.
#[test]
fn bounded_recursion_does_not_false_trap() {
    let mut rng = Rng(0xB0DE_D00D_1234_5678);
    for _ in 0..40usize {
        let n = 1 + rng.upto(32) as usize; // small frame
        let depth = 1 + rng.upto(40) as i64; // modest depth; depth * frame << 256 KiB
        let src = build_module(&build_func2(n, true), depth);
        let m = parse_module(&src).unwrap_or_else(|e| panic!("depth={depth} N={n}: parse: {e:?}"));
        match compile_and_run(&m, 0, &[]).expect("jit compile/run") {
            JitOutcome::Returned(_) => {}
            JitOutcome::Trapped(TrapKind::StackOverflow) => panic!(
                "FALSE TRAP: bounded recursion depth={depth} frame~{n} tripped the guard early"
            ),
            other => panic!("depth={depth} N={n}: expected a normal return, got {other:?}"),
        }
    }
}
