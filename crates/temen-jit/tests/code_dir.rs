//! temen#2452 — compiled code kept on disk ([`CodeDir`]). A later process's compile of a module
//! defines the code an earlier process kept, instead of compiling it, and the code runs the same.
//! Code that is not intact, or not its owner's alone, is compiled again and kept anew; and code is
//! kept only in a directory its owner alone can write.

#![cfg(unix)]

use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicU64;
use std::sync::Arc;
use temen_jit::kernel_engine::{
    compile_kernel_module_cached, BoundMode, BridgeCapOutcome, BridgeErr, KernelBridge,
    KernelMemory, PollOutcome,
};
use temen_jit::CodeDir;
use temen_kernel::{FuelCell, Trap};
use temen_text::parse_module;

/// Its `call.cap` answers 41, and function 1 adds one to that: its code calls the host and a
/// function of its own.
fn program() -> String {
    let mut s = String::from(
        "memory 16
func (i32) -> (i64) {
block 0 (v0: i32) {
  v1 = call.cap 2 0 () -> (i64) v0 ()
  v2 = call 1 (v1)
  return v2
  }
}
func (i64) -> (i64) {
block 0 (v0: i64) {
  v1 = i64.const 1
  v2 = i64.add v0 v1
  return v2
  }
}
",
    );
    for _ in 0..64 {
        s += "func (i64) -> (i64) {\nblock 0 (v0: i64) {\n  return v0\n  }\n}\n";
    }
    s
}

struct FortyOneBridge;

impl KernelBridge for FortyOneBridge {
    fn on_poll(&self, _: u64, _: u32, _: &mut FuelCell) -> Result<PollOutcome, Trap> {
        Ok(PollOutcome::Continue)
    }
    fn on_fuel_refill(&self, _: &mut FuelCell) -> Result<(), Trap> {
        Err(Trap::OutOfFuel)
    }
    fn futex_wait(
        &self,
        _: u64,
        _: i64,
        _: bool,
        _: i64,
        _: &mut FuelCell,
    ) -> Result<i32, BridgeErr> {
        Err(Trap::ThreadFault.into())
    }
    fn futex_notify(&self, _: u64, _: u32) -> Result<i32, Trap> {
        Err(Trap::ThreadFault)
    }
    fn thread_spawn(&self, _: u32, _: u32, _: i64, _: i64, _: &mut FuelCell) -> Result<i32, Trap> {
        Err(Trap::ThreadFault)
    }
    fn thread_join(&self, _: i32, _: &mut FuelCell) -> Result<(i64, i64), BridgeErr> {
        Err(Trap::ThreadFault.into())
    }
    fn fiber_new(&self, _: u32, _: i64) -> Result<i64, Trap> {
        Err(Trap::FiberFault)
    }
    fn fiber_resume(
        &self,
        _: i64,
        _: i64,
        _: bool,
        _: &mut FuelCell,
        _: &mut i64,
    ) -> Result<(i32, i64), BridgeErr> {
        Err(Trap::FiberFault.into())
    }
    fn fiber_suspend(&self, _: i64) -> Result<i64, BridgeErr> {
        Err(Trap::FiberFault.into())
    }
    fn cap_call(
        &self,
        _: i32,
        _: u32,
        _: u32,
        _: &[i64],
        results: &mut [i64],
        _: u32,
        _: &mut FuelCell,
        _: &mut i64,
    ) -> Result<BridgeCapOutcome, Trap> {
        results[0] = 41;
        Ok(BridgeCapOutcome::Ready)
    }
}

const DIR: &str = "TEMEN_JIT_CODE_DIR";
const OUT: &str = "TEMEN_JIT_CODE_DIR_OUT";
const PAGED: &str = "TEMEN_JIT_CODE_DIR_PAGED";

#[test]
#[ignore = "run in a process of its own by the tests below"]
fn compile_and_run_here() {
    let (Some(dir), Some(out)) = (std::env::var_os(DIR), std::env::var_os(OUT)) else {
        return;
    };
    let dir = CodeDir::open(PathBuf::from(dir)).expect("open the code directory");
    let program = program();
    let m = parse_module(&program).expect("parse");
    temen_verify::verify_module(&m).expect("verify");
    let demand_paged = std::env::var(PAGED).ok().is_some_and(|v| v == "1");
    let before = temen_jit::module_compiles();
    let km =
        compile_kernel_module_cached(&m, BoundMode::DynamicVmCtx, demand_paged, None, Some(&dir))
            .expect("compile");
    let compiled = temen_jit::module_compiles() - before;
    let mem =
        KernelMemory::try_new_growable(16, temen_ir::DEFAULT_RESERVED_LOG2, &[]).expect("mem");
    let poll = AtomicU64::new(0);
    let mut fuel = FuelCell::unlimited();
    let mut tls = 0i64;
    let answer = km
        .run_entry(
            0,
            &[0],
            &mem,
            &poll,
            &mut fuel,
            &mut tls,
            Arc::new(FortyOneBridge),
        )
        .expect("run")[0];
    std::fs::write(out, format!("{compiled} {answer}")).expect("write what this process saw");
}

fn in_a_process(dir: &Path) -> (u64, i64) {
    in_a_process_paged(dir, false)
}

fn in_a_process_paged(dir: &Path, paged: bool) -> (u64, i64) {
    let out = dir.with_extension("out");
    let mut cmd = std::process::Command::new(std::env::current_exe().expect("this test binary"));
    cmd.args(["--exact", "compile_and_run_here", "--ignored"])
        .env(DIR, dir)
        .env(OUT, &out)
        .env(PAGED, if paged { "1" } else { "0" });
    let run = cmd.output().expect("run this test binary");
    assert!(
        run.status.success(),
        "{}\n{}{}",
        run.status,
        String::from_utf8_lossy(&run.stdout),
        String::from_utf8_lossy(&run.stderr)
    );
    let saw = std::fs::read_to_string(&out).expect("what the process saw");
    let _ = std::fs::remove_file(&out);
    let (compiled, answer) = saw.split_once(' ').expect("two numbers");
    (compiled.parse().unwrap(), answer.parse().unwrap())
}

fn fresh(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("temen-jit-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    dir
}

fn kept_file(dir: &Path) -> PathBuf {
    let files: Vec<PathBuf> = std::fs::read_dir(dir)
        .expect("read the code directory")
        .map(|e| e.expect("an entry").path())
        .collect();
    assert_eq!(files.len(), 1, "{files:?}");
    files.into_iter().next().unwrap()
}

#[test]
fn a_later_process_defines_the_code_an_earlier_one_kept() {
    let dir = fresh("kept");
    assert_eq!(in_a_process(&dir), (1, 42), "the first process compiles");
    assert_eq!(
        in_a_process(&dir),
        (0, 42),
        "a later process defines the code the first kept"
    );

    // A file that is not intact is a miss: the process compiles, and keeps its code anew.
    let file = kept_file(&dir);
    let mut bytes = std::fs::read(&file).expect("read the kept code");
    let mid = bytes.len() / 2;
    bytes[mid] ^= 1;
    std::fs::write(&file, &bytes).expect("damage the kept code");
    assert_eq!(
        in_a_process(&dir),
        (1, 42),
        "damaged code is compiled again"
    );
    assert_eq!(in_a_process(&dir), (0, 42), "and kept anew");

    // So is a file others can write.
    let file = kept_file(&dir);
    std::fs::set_permissions(&file, std::fs::Permissions::from_mode(0o620)).expect("chmod");
    assert_eq!(
        in_a_process(&dir),
        (1, 42),
        "code others could have written is compiled again"
    );
    assert_eq!(
        in_a_process(&dir),
        (0, 42),
        "and kept anew, its owner's alone"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn code_is_kept_only_where_its_owner_alone_can_write() {
    let dir = fresh("perms");
    CodeDir::open(&dir).expect("a directory it makes is its owner's alone");
    let mode = std::fs::metadata(&dir).expect("made").permissions().mode();
    assert_eq!(mode & 0o077, 0, "made for its owner alone: {mode:o}");
    for others in [0o770, 0o707, 0o722] {
        std::fs::set_permissions(&dir, std::fs::Permissions::from_mode(others)).expect("chmod");
        let refused = CodeDir::open(&dir).map(|_| ()).unwrap_err();
        assert_eq!(
            refused.kind(),
            std::io::ErrorKind::PermissionDenied,
            "{others:o}"
        );
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn distinct_demand_paged_modes_never_alias_cached_code() {
    let dir = fresh("paged");
    assert_eq!(
        in_a_process_paged(&dir, false),
        (1, 42),
        "unpaged: compiled and kept"
    );
    assert_eq!(
        in_a_process_paged(&dir, true),
        (1, 42),
        "demand-paged: compiled anew under distinct key"
    );
    assert_eq!(
        in_a_process_paged(&dir, true),
        (0, 42),
        "and its own code is kept"
    );
    assert_eq!(in_a_process_paged(&dir, false), (0, 42), "beside the first");
    let _ = std::fs::remove_dir_all(&dir);
}
