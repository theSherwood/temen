//! #2306 — host memory a guest causes through `temen-run`'s capabilities is charged to the domain
//! they were granted to (`BudgetTree` `mem` dimension via `CapPool`, `#3187` Decision 7), and
//! refused with an errno past its ceiling, never an abort: the output a host process writes to an
//! `exec` job, the listings a host-directory `opendir` holds, and (#2428) a fork/thaw copy of a
//! seeded store.
#![cfg(unix)]

use std::sync::Arc;
use temen_fs::{MemFsHandle, FS_CLOSEDIR, FS_OPENDIR, FS_READDIR};
use temen_ir::errno::{ENOMEM, ENOSPC};
use temen_kernel::{
    BudgetId, BudgetTree, CapOutcome, CapPool, ContextId, DomainId, Limits, SliceGuestMem,
    TABLE_ENTRY,
};
use temen_run::exec::{EXEC_CLOSE, EXEC_RUN};
use temen_runtime::CapHandler;

/// Build a `BudgetTree` + root `CapPool` whose `mem` ceiling is `ceiling`.
fn pool(ceiling: u64) -> (Arc<BudgetTree>, CapPool) {
    let limits = Limits {
        mem: ceiling,
        ..Limits::default()
    };
    let tree = Arc::new(BudgetTree::new(limits));
    let p = CapPool::new(Arc::clone(&tree), BudgetId::ROOT);
    (tree, p)
}

fn call_cap(h: &Arc<dyn CapHandler>, op: u32, args: &[i64], mem: Option<&SliceGuestMem>) -> i64 {
    let mem_arg = mem.map(|m| m as &dyn temen_kernel::GuestMem);
    match h.call(DomainId(0), ContextId(0), 0, 0, op, args, mem_arg) {
        CapOutcome::Ready(v) => v[0],
        other => panic!("unexpected CapOutcome: {other:?}"),
    }
}

/// A host process that writes more than its payer has room for is killed, and its run refused with
/// `-ENOMEM`: the output is charged as it arrives, so the host never holds more than the ceiling.
#[test]
fn an_exec_whose_output_does_not_fit_is_refused() {
    let (tree, p) = pool(1 << 20);
    let exec = temen_run::exec::host_exec_cap_handler(&["yes", "echo"]);
    exec.bind_pool(p).expect("bind pool");
    let run = |argv: &[u8]| {
        let mut buf = vec![0u8; 64];
        buf[..argv.len()].copy_from_slice(argv);
        let mem = SliceGuestMem::from_vec(buf);
        let args = [0, argv.len() as i64, 0, 0];
        call_cap(&exec, EXEC_RUN, &args, Some(&mem))
    };
    assert_eq!(run(b"yes"), ENOMEM, "`yes` writes forever");
    assert_eq!(
        tree.used_mem(BudgetId::ROOT),
        0,
        "and what it wrote was dropped"
    );
    let job = run(b"echo\0hi");
    assert!(job >= 0, "a run whose output fits goes through: {job}");
    assert!(tree.used_mem(BudgetId::ROOT) > 0, "its output is held");
    assert_eq!(call_cap(&exec, EXEC_CLOSE, &[job], None), 0);
    assert_eq!(
        tree.used_mem(BudgetId::ROOT),
        0,
        "closed, the job holds nothing"
    );
}

/// An `opendir` listing is held until it is closed, a [`TABLE_ENTRY`] and its name for each entry:
/// a directory the payer has no room to list is refused with `-ENOSPC`, before it is all in memory.
#[test]
fn a_listing_is_charged_until_it_is_closed() {
    let dir = std::env::temp_dir().join(format!("temen_listing_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(dir.join("d")).expect("temp dir");
    for i in 0..64 {
        std::fs::write(dir.join("d").join(format!("f{i:02}")), b"").expect("a file");
    }
    let (tree, p) = pool(16 << 10);
    let fs = temen_run::fs::host_fs_cap_handler(dir.clone());
    fs.bind_pool(p).expect("bind pool");
    let mut buf = vec![0u8; 64];
    buf[0] = b'd';
    let mem = SliceGuestMem::from_vec(buf);
    let dh = call_cap(&fs, FS_OPENDIR, &[0, 1], Some(&mem));
    assert!(dh >= 0, "64 names fit: {dh}");
    let held = tree.used_mem(BudgetId::ROOT);
    assert!(held >= 65 * TABLE_ENTRY, "an entry each: {held}");
    assert!(call_cap(&fs, FS_READDIR, &[dh, 32, 32], Some(&mem)) > 0);
    assert!(
        tree.used_mem(BudgetId::ROOT) < held,
        "a name read is handed back"
    );
    assert_eq!(
        call_cap(&fs, FS_OPENDIR, &[0, 1], Some(&mem)),
        ENOSPC,
        "no room for a second listing"
    );
    assert_eq!(call_cap(&fs, FS_CLOSEDIR, &[dh], Some(&mem)), 0);
    assert_eq!(
        tree.used_mem(BudgetId::ROOT),
        0,
        "closed, the listing holds nothing"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

/// #2428 — a copy of a seeded store (e.g. a fork twin or thaw) is charged within its grantee's
/// limits: a copy with no room for it is refused, charging nothing, and dropping the copy hands
/// its bytes back.
#[test]
fn a_twins_copy_of_a_seeded_store_is_charged_with_the_fork() {
    let seed = vec![("data".to_string(), vec![7u8; 64 << 10])];
    let (probe_tree, probe_pool) = pool(u64::MAX);
    let probe = MemFsHandle::seeded(&seed, &[]);
    assert!(probe.bind_within(&probe_pool));
    let held = probe_tree.used_mem(BudgetId::ROOT);
    assert!(held >= 64 << 10, "the grant is charged: {held}");
    let bytes = probe.capture_state();
    drop(probe);

    let (tree, root_pool) = pool(2 * held);
    let parent = MemFsHandle::seeded(&seed, &[]);
    assert!(parent.bind_within(&root_pool));
    assert_eq!(tree.used_mem(BudgetId::ROOT), held, "the grant is charged");

    let twin = MemFsHandle::from_state(&bytes).expect("decode");
    assert!(twin.bind_within(&root_pool), "room for one copy");
    assert_eq!(
        tree.used_mem(BudgetId::ROOT),
        2 * held,
        "the twin's copy is charged"
    );
    let third = MemFsHandle::from_state(&bytes).expect("decode");
    assert!(
        !third.bind_within(&root_pool),
        "no room for another refuses the copy"
    );
    drop(third);
    assert_eq!(tree.used_mem(BudgetId::ROOT), 2 * held, "charging nothing");
    drop(twin);
    assert_eq!(
        tree.used_mem(BudgetId::ROOT),
        held,
        "the twin's end hands its copy back"
    );
}

/// End-to-end check on `temen-runtime`: a guest granted `host_exec` under a `Limits.mem` ceiling
/// receives `-ENOMEM` when spawning `yes` because `DomainWorld` automatically binds `CapPool`.
#[test]
fn runtime_enforces_mem_limit_on_host_exec_output() {
    let m = temen_text::parse_module(
        r#"
memory 16
data 16384 "exec"
data 16392 "yes"
func () -> (i64) {
block 0 () {
  vep = i64.const 16384
  vel = i64.const 4
  vh = self.resolve vep vel
  vap = i64.const 16392
  val = i64.const 3
  vz = i64.const 0
  vr = call.cap 268435456 0 (i64, i64, i64, i64) -> (i64) vh (vap, val, vz, vz)
  return vr
  }
}
"#,
    )
    .expect("parse");
    let inst = temen_run::instantiate(m).expect("instantiate");
    let cfg = temen_run::RunConfig {
        limits: temen_run::Limits {
            mem: Some(1 << 20),
            ..temen_run::Limits::default()
        },
        ..temen_run::RunConfig::default()
    };
    for backend in [temen_run::Backend::Bytecode, temen_run::Backend::Jit] {
        let r = inst
            .run_with_caps(
                backend,
                &cfg,
                &[("exec", temen_run::exec::host_exec(&["yes"]))],
            )
            .unwrap_or_else(|e| panic!("{backend:?}: {e}"));
        assert_eq!(
            r.outcome,
            temen_run::Outcome::Returned(vec![temen_ir::Value::I64(ENOMEM)]),
            "{backend:?}: runaway `yes` must be killed with -ENOMEM under Limits.mem"
        );
    }
}
