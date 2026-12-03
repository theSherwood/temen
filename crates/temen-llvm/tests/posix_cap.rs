//! The **POSIX personality reached from the LLVM on-ramp** — the bridge between the two worlds
//! (`POSIX.md` / `STAGE1.md` slice 4). A C guest translated by `temen-llvm` resolves the personality by
//! name (`__vm_cap_resolve("posix")`) and drives the process/fd ABI through `__vm_host_call`, exactly as
//! `fs_cap.rs` drives the `fs` cap. This proves the ops a real shell needs — `pipe`/`dup2` and
//! `posix_spawn`/`waitpid` with fd inheritance — are reachable under the on-ramp, not just from the
//! chibicc/name-binding world (`crates/temen/tests/c_posix.rs`).
//!
//! The embedder registers `/bin/up`, which uppercases its stdin and exits 42 ([`px_bin`]); spawned with
//! no file actions, it inherits the guest's preloaded stdin (`"hello"`) as its input and fd 1 as its
//! output, so the *personality's* captured stdout is `"HELLO"`. The guest's own `"posix probe ok"` marker
//! goes to the *powerbox* stdout (the run's stdout) via `printf` — the two host worlds side by side in one
//! program. Runs on all three engines.

use temen_run::{Backend, Outcome, RunConfig, Value};

#[path = "support/px_bin.rs"]
mod px_bin;

fn instance() -> temen_run::Instance {
    let bc = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/posix_probe.ll");
    let t = temen_llvm::translate_ll_path(bc).expect("translate posix probe");
    temen_run::instantiate(t.module).expect("instantiate")
}

/// Run `inst` on `backend` over a fresh `posix` cap (per backend, so state never leaks between runs)
/// with `stdin` preloaded and the [`px_bin`] programs registered, and return (exit outcome, the run's
/// powerbox stdout, the personality's captured stdout). Heap `0,0`: the guests use only static/stack
/// storage, no personality `malloc`.
fn run(inst: &temen_run::Instance, backend: Backend, stdin: &[u8]) -> (Outcome, Vec<u8>, Vec<u8>) {
    let (cap, posix) = temen_run::posix::posix_cap(0, 0, stdin.to_vec());
    px_bin::stage(&posix);
    let cut_before = temen_run::runtime_cutover_count();
    let out = inst
        .run_with_caps(backend, &RunConfig::default(), &[("posix", cap)])
        .expect("run");
    if !matches!(backend, Backend::TreeWalk) {
        assert!(
            temen_run::runtime_cutover_count() > cut_before,
            "posix_cap on {backend:?} must execute natively on temen-runtime"
        );
    }
    (out.outcome, out.stdout, posix.stdout())
}

fn run_probe(backend: Backend) -> (Outcome, Vec<u8>, Vec<u8>) {
    run(&instance(), backend, b"hello")
}

fn check(backend: Backend) {
    let (outcome, run_stdout, personality_stdout) = run_probe(backend);
    assert_eq!(
        outcome,
        Outcome::Returned(vec![Value::I32(0)]),
        "{backend:?}: posix probe failed (exit = failing step)",
    );
    assert_eq!(
        personality_stdout, b"HELLO",
        "{backend:?}: the spawned child's inherited-stdin output, routed to the personality's fd 1",
    );
    assert_eq!(
        String::from_utf8_lossy(&run_stdout),
        "posix probe ok\n",
        "{backend:?}: the guest's own marker on the powerbox stdout",
    );
}

#[test]
fn posix_probe_tree_walker() {
    check(Backend::TreeWalk);
}

#[test]
fn posix_probe_bytecode() {
    check(Backend::Bytecode);
}

#[test]
fn posix_probe_jit() {
    check(Backend::Jit);
}

// A real shell **pipeline** `gen | up` (`pipeline.c` over the libc-shaped `posix_shim.h`): the plumbing a
// shell does for `a | b` — wire stage 1's stdout to a pipe, run it, restore stdout, wire the pipe to
// stage 2's stdin, run that — all through `sh_spawn`, a `posix_spawn`. `/bin/gen` emits "hello",
// `/bin/up` uppercases it, so the personality's captured stdout is "HELLO".
fn pipeline_instance() -> temen_run::Instance {
    let bc = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/pipeline.ll");
    let t = temen_llvm::translate_ll_path(bc).expect("translate pipeline");
    temen_run::instantiate(t.module).expect("instantiate")
}

fn run_pipeline(backend: Backend) -> (Outcome, Vec<u8>, Vec<u8>) {
    run(&pipeline_instance(), backend, b"")
}

fn check_pipeline(backend: Backend) {
    let (outcome, run_stdout, personality_stdout) = run_pipeline(backend);
    assert_eq!(
        outcome,
        Outcome::Returned(vec![Value::I32(0)]),
        "{backend:?}: pipeline failed (exit = failing step)",
    );
    assert_eq!(
        personality_stdout, b"HELLO",
        "{backend:?}: `gen | up` — the piped \"hello\", uppercased by stage 2, on the real stdout",
    );
    assert_eq!(
        String::from_utf8_lossy(&run_stdout),
        "pipeline ok\n",
        "{backend:?}: the shell's marker on the powerbox stdout",
    );
}

#[test]
fn pipeline_tree_walker() {
    check_pipeline(Backend::TreeWalk);
}

#[test]
fn pipeline_bytecode() {
    check_pipeline(Backend::Bytecode);
}

#[test]
fn pipeline_jit() {
    check_pipeline(Backend::Jit);
}
