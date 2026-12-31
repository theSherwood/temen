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
    let region = temen_run::new_runtime_shared_region(64 * 1024).expect("msg region");
    let exec = temen_run::exec::host_exec_cap_handler(&["yes", "echo"], Arc::clone(&region));
    exec.bind_pool(p).expect("bind pool");
    let run = |argv: &[u8]| {
        region.write_from(0, argv);
        let args = [0, argv.len() as i64, 0];
        call_cap(&exec, EXEC_RUN, &args, None)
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
    let region = temen_run::new_runtime_shared_region(64 * 1024).expect("msg region");
    let fs = temen_run::fs::host_fs_cap_handler(dir.clone(), Arc::clone(&region));
    fs.bind_pool(p).expect("bind pool");
    region.write_from(0, b"d");
    let dh = call_cap(&fs, FS_OPENDIR, &[0, 1], None);
    assert!(dh >= 0, "64 names fit: {dh}");
    let held = tree.used_mem(BudgetId::ROOT);
    assert!(held >= 65 * TABLE_ENTRY, "an entry each: {held}");
    assert!(call_cap(&fs, FS_READDIR, &[dh, 32, 32], None) > 0);
    assert!(
        tree.used_mem(BudgetId::ROOT) < held,
        "a name read is handed back"
    );
    assert_eq!(
        call_cap(&fs, FS_OPENDIR, &[0, 1], None),
        ENOSPC,
        "no room for a second listing"
    );
    assert_eq!(call_cap(&fs, FS_CLOSEDIR, &[dh], None), 0);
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
memory 18
data 16384 "exec.msg"
data 16416 "yes"
type 0 func (i64, i64, i64) -> (i64)
type 1 interface { run: 0 }
import 0 interface "exec" 1
func 0 () -> (i64) {
block 0 () {
  vmp = i64.const 16384
  vml = i64.const 8
  vmsg = self.resolve vmp vml
  vbase = i64.const 131072
  vz = i64.const 0
  vrlen = i64.const 65536
  vprot = i32.const 3
  vmr = call.cap 4 0 (i64, i64, i64, i32) -> (i64) vmsg (vbase, vz, vrlen, vprot)
  vsrc = i64.const 16416
  val = i64.const 3
  mem.copy vbase vsrc val
  vr = call.import 0.run (vz, val, vz)
  return vr
  }
}
export 0 func "_start" 0
"#,
    )
    .expect("parse");
    let inst = temen_run::instantiate_with_imports(
        m,
        temen_run::Imports::new().provide("exec", temen_run::exec::host_exec(&["yes"])),
    )
    .expect("instantiate");
    let cfg = temen_run::RunConfig {
        limits: temen_run::Limits {
            mem: Some(1 << 20),
            ..temen_run::Limits::default()
        },
        ..temen_run::RunConfig::default()
    };
    for backend in [temen_run::Backend::Bytecode, temen_run::Backend::Jit] {
        let r = inst
            .run(backend, &cfg)
            .unwrap_or_else(|e| panic!("{backend:?}: {e}"));
        assert_eq!(
            r.outcome,
            temen_run::Outcome::Returned(vec![temen_ir::Value::I64(ENOMEM)]),
            "{backend:?}: runaway `yes` must be killed with -ENOMEM under Limits.mem"
        );
    }
}

/// `#3567`: `self.pipe()` charges `DEFAULT_PIPE_CAP` (64 KiB) to `Budget.mem` up front, refuses
/// with `-ENOMEM` past the ceiling, and refunds immediately when both pipe ends are closed.
#[test]
fn self_pipe_charges_budget_mem_and_refunds_on_close() {
    let m = temen_text::parse_module(
        r#"
memory 18
func 0 () -> (i64) {
block 0 () {
  vh0 = i32.const 0
  vz = i64.const 0
  ven = i64.const -12
  vp1 = i64.const 16384
  vr1 = call.cap 4294967295 14 (i64) -> (i64) vh0 (vp1)
  vc1 = i64.ne vr1 vz
  br_if vc1 1 () 2 ()
  }
block 1 () {
  ve1 = i64.const -101
  return ve1
  }
block 2 () {
  vp2 = i64.const 16400
  vr2 = call.cap 4294967295 14 (i64) -> (i64) vh0 (vp2)
  vc2 = i64.ne vr2 vz
  br_if vc2 3 () 4 ()
  }
block 3 () {
  ve2 = i64.const -102
  return ve2
  }
block 4 () {
  ; Third pipe exceeds 128 KiB of headroom (window is 256 KiB; ceiling is 384 KiB).
  vp3 = i64.const 16416
  vr3 = call.cap 4294967295 14 (i64) -> (i64) vh0 (vp3)
  vc3 = i64.ne vr3 ven
  br_if vc3 5 (vr3) 6 (vp3)
  }
block 5 (verr3: i64) {
  return verr3
  }
block 6 (vp3_b: i64) {
  ; Close both ends of pipe 1 -> refunds 64 KiB immediately.
  vrh = i32.load vp1 offset=0
  vwh = i32.load vp1 offset=4
  vcr = call.cap 0 2 () -> (i64) vrh ()
  vcw = call.cap 0 2 () -> (i64) vwh ()
  ; Third pipe now succeeds.
  vr4 = call.cap 4294967295 14 (i64) -> (i64) vh0 (vp3_b)
  return vr4
  }
}
export 0 func "_start" 0
"#,
    )
    .expect("parse");
    let inst = temen_run::instantiate(m).expect("instantiate");
    // Declared window is 256 KiB (1 << 18); allow 128 KiB headroom (exactly two 64 KiB pipes).
    let cfg = temen_run::RunConfig {
        limits: temen_run::Limits {
            mem: Some((256 + 128) * 1024),
            ..temen_run::Limits::default()
        },
        ..temen_run::RunConfig::default()
    };
    for backend in [temen_run::Backend::Bytecode, temen_run::Backend::Jit] {
        let r = inst
            .run(backend, &cfg)
            .unwrap_or_else(|e| panic!("{backend:?}: {e}"));
        assert_eq!(
            r.outcome,
            temen_run::Outcome::Returned(vec![temen_ir::Value::I64(0)]),
            "{backend:?}: third pipe must fail with -ENOMEM and succeed after closing pipe 1"
        );
    }
}

/// `#3567`: `StdPowerbox` captured `stdout` and `stderr` buffers charge `Budget.mem` via
/// `HostBuffer` and refuse writes with `-ENOMEM` past the domain ceiling.
#[test]
fn std_powerbox_stdout_and_stderr_charge_budget_mem() {
    for (label, stream_name) in [("stdout", "stdout"), ("stderr", "stderr")] {
        let src = format!(
            r#"
memory 18
data 16384 "{stream_name}"
func 0 () -> (i64) {{
block 0 () {{
  vnp = i64.const 16384
  vnl = i64.const 6
  vh = self.resolve vnp vnl
  vbuf = i64.const 32768
  vchunk = i64.const 8192
  v0 = i64.const 0
  v1 = i64.const 1
  vlim = i64.const 32
  br 1 (v0)
  }}
block 1 (vi: i64) {{
  vw = call.cap 0 1 (i64, i64) -> (i64) vh (vbuf, vchunk)
  vneg = i64.lt_s vw v0
  br_if vneg 2 (vw) 3 (vi)
  }}
block 2 (verr: i64) {{
  return verr
  }}
block 3 (vi2: i64) {{
  vn = i64.add vi2 v1
  vdone = i64.ge_s vn vlim
  br_if vdone 4 () 1 (vn)
  }}
block 4 () {{
  return v0
  }}
}}
export 0 func "_start" 0
"#
        );
        let m = temen_text::parse_module(&src).expect("parse");
        let inst = temen_run::instantiate(m).expect("instantiate");
        // Declared window is 256 KiB; allow 32 KiB headroom so writing 32 * 8 KiB = 256 KiB hits -ENOMEM.
        let cfg = temen_run::RunConfig {
            limits: temen_run::Limits {
                mem: Some((256 + 32) * 1024),
                ..temen_run::Limits::default()
            },
            ..temen_run::RunConfig::default()
        };
        for backend in [temen_run::Backend::Bytecode, temen_run::Backend::Jit] {
            let r = inst
                .run(backend, &cfg)
                .unwrap_or_else(|e| panic!("{label}/{backend:?}: {e}"));
            assert_eq!(
                r.outcome,
                temen_run::Outcome::Returned(vec![temen_ir::Value::I64(ENOMEM)]),
                "{label}/{backend:?}: captured stream must refuse writes past Limits.mem with -ENOMEM"
            );
            let captured = if label == "stdout" {
                &r.stdout
            } else {
                &r.stderr
            };
            assert!(
                !captured.is_empty() && captured.len() <= 32 * 1024,
                "{label}/{backend:?}: captured len {} must be > 0 and <= 32 KiB",
                captured.len()
            );
        }
    }
}
