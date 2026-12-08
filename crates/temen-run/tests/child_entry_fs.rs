//! **#1011 slice 3c — a §14 child-entry phase reads and writes files through a re-granted shared memfs.**
//!
//! The parent is [`temen_run::conductor`], which spawns the child detached through a spawn record.
//! Each test runs on `temen-runtime` (`Engine::Bytecode` Cooperative & Parallel, and
//! `Engine::Cranelift`).

use temen_fs::MemFsHandle;
use temen_ir::{cap_id, handles, Module};
use temen_kernel::Limits;
use temen_runtime::{
    compile_bytecode, compile_cranelift, exit_values, run, GrantKind, InitialGrant, RunConfig,
    RunMode,
};
use temen_text::parse_module;

/// Spawn `child` through [`temen_run::conductor`] on `temen-runtime`, re-granting a shared memfs
/// (seeded with `seed`) as `"fs"`.
fn spawn_child_over_memfs(
    cranelift: bool,
    mode: RunMode,
    child: &Module,
    seed: &[(String, Vec<u8>)],
) -> (i64, MemFsHandle) {
    temen_verify::verify_module(child).expect("child verifies");
    let parent = temen_run::conductor(&["fs"], &[]);
    let (parent_eng, child_eng) = if cranelift {
        (
            compile_cranelift(&parent).expect("compile parent"),
            compile_cranelift(child).expect("compile child"),
        )
    } else {
        (
            compile_bytecode(&parent).expect("compile parent"),
            compile_bytecode(child).expect("compile child"),
        )
    };
    let handle = MemFsHandle::seeded(seed, &[]);
    let grants = vec![
        InitialGrant {
            name: "instantiator".into(),
            kind: GrantKind::Instantiator,
        },
        InitialGrant {
            name: "child".into(),
            kind: GrantKind::Module(child_eng),
        },
        InitialGrant {
            name: "budget".into(),
            kind: GrantKind::BudgetLimits(Limits {
                mem: 1 << 24,
                fuel: u64::MAX,
                tasks: u64::MAX,
                lanes: u32::MAX,
            }),
        },
        InitialGrant {
            name: "fs".into(),
            kind: GrantKind::Host {
                type_id: cap_id::GUEST_IMPL_BASE,
                inner_handle: 0,
            },
        },
    ];
    let args = [
        handles::pack(0, 1) as i32 as i64,
        handles::pack(1, 1) as i32 as i64,
        handles::pack(2, 1) as i32 as i64,
        handles::pack(3, 1) as i32 as i64,
    ];
    let cfg = RunConfig {
        mode,
        caps: handle.cap_handler(),
        initial_grants: grants,
        ..RunConfig::default()
    };
    let out = run(parent_eng, 0, &args, cfg);
    let r = match exit_values(&out.exit) {
        Some([0, v]) => *v,
        _ => panic!("the child did not return cleanly: {:?}", out.exit),
    };
    (r, handle)
}

fn read_back(handle: &MemFsHandle, key: &str) -> Vec<u8> {
    let (files, _dirs) = handle.seed();
    files
        .into_iter()
        .find(|(name, _)| name == key)
        .map(|(_, bytes)| bytes)
        .unwrap_or_else(|| panic!("child wrote no `{key}` into the shared memfs"))
}

const WRITER: &str = r#"
memory 16
data 16384 "fs"
data 16392 "out.bin"
data 16416 "hello.nif"
func (i64) -> (i64) {
block 0 (vstarter: i64) {
  vfp = i64.const 16384
  vfl = i64.const 2
  vfs = self.resolve vfp vfl
  vpath = i64.const 16392
  vplen = i64.const 7
  vflags = i64.const 26
  vzero = i64.const 0
  vfd = call.cap 268435456 0 (i64, i64, i64, i64) -> (i64) vfs (vpath, vplen, vflags, vzero)
  vbuf = i64.const 16416
  vblen = i64.const 9
  vn = call.cap 268435456 2 (i64, i64, i64, i64) -> (i64) vfs (vfd, vbuf, vblen, vzero)
  vc = call.cap 268435456 4 (i64, i64, i64, i64) -> (i64) vfs (vfd, vzero, vzero, vzero)
  return vn
  }
}
"#;

#[test]
fn child_entry_writes_a_file_through_a_regranted_memfs() {
    let child = parse_module(WRITER).expect("parse writer");
    for (label, cranelift, mode) in [
        ("bytecode-coop", false, RunMode::Cooperative),
        ("bytecode-par", false, RunMode::Parallel),
        ("cranelift", true, RunMode::Parallel),
    ] {
        let (r, handle) = spawn_child_over_memfs(cranelift, mode, &child, &[]);
        assert_eq!(r, 9, "{label}: child wrote 9 bytes, joined back");
        assert_eq!(
            read_back(&handle, "out.bin"),
            b"hello.nif",
            "{label}: the child-entry guest wrote its payload through the re-granted memfs"
        );
    }
}

const COPIER: &str = r#"
memory 16
data 16384 "fs"
data 16392 "in.bin"
data 16400 "out.bin"
func (i64) -> (i64) {
block 0 (vstarter: i64) {
  vfp = i64.const 16384
  vfl = i64.const 2
  vfs = self.resolve vfp vfl
  vzero = i64.const 0
  vinp = i64.const 16392
  vinl = i64.const 6
  vrd = i64.const 1
  vfin = call.cap 268435456 0 (i64, i64, i64, i64) -> (i64) vfs (vinp, vinl, vrd, vzero)
  vbuf = i64.const 16640
  vcap = i64.const 256
  vn = call.cap 268435456 1 (i64, i64, i64, i64) -> (i64) vfs (vfin, vbuf, vcap, vzero)
  voutp = i64.const 16400
  voutl = i64.const 7
  vwr = i64.const 26
  vfout = call.cap 268435456 0 (i64, i64, i64, i64) -> (i64) vfs (voutp, voutl, vwr, vzero)
  vw = call.cap 268435456 2 (i64, i64, i64, i64) -> (i64) vfs (vfout, vbuf, vn, vzero)
  vc1 = call.cap 268435456 4 (i64, i64, i64, i64) -> (i64) vfs (vfin, vzero, vzero, vzero)
  vc2 = call.cap 268435456 4 (i64, i64, i64, i64) -> (i64) vfs (vfout, vzero, vzero, vzero)
  return vw
  }
}
"#;

#[test]
fn child_entry_copies_a_parent_seeded_file_through_a_regranted_memfs() {
    let child = parse_module(COPIER).expect("parse copier");
    let input = b"hello nifler".to_vec();
    let seed = [("in.bin".to_string(), input.clone())];
    for (label, cranelift, mode) in [
        ("bytecode-coop", false, RunMode::Cooperative),
        ("bytecode-par", false, RunMode::Parallel),
        ("cranelift", true, RunMode::Parallel),
    ] {
        let (r, handle) = spawn_child_over_memfs(cranelift, mode, &child, &seed);
        let n = input.len() as i64;
        assert_eq!(r, n, "{label}: child copied {n} bytes, status joined back");
        assert_eq!(
            read_back(&handle, "out.bin"),
            input,
            "{label}: the child read the parent-seeded `in.bin` and wrote it to `out.bin`"
        );
    }
}
