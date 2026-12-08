//! #2306 — the process's descriptor pool: each descriptor a guest causes holds one of the pool's
//! while it is open, and one the pool has no room for is refused with `-EMFILE` before the host asks
//! the OS for it, never a panic. Covered: a guest's region mint, on Bytecode and on Cranelift;
//! the directory a host-directory grant holds, and an open under it; and an `FS_MAP_REGION`. The
//! test lowers the soft limit first, so the pool is small on any host. Its own binary: the pool and
//! the limit are the process's.
#![cfg(unix)]

use std::sync::Arc;
use temen_fs::{FS_MAP_REGION, FS_OPEN, O_READ, O_WRITE};
use temen_ir::errno::EMFILE;
use temen_ir::{handles, Value};
use temen_run::{instantiate, Backend, Outcome, RunConfig as RunCfg};
use temen_runtime::{
    compile_bytecode, compile_cranelift, exit_values, run, GrantKind, InitialGrant, RunConfig,
    RunMode,
};

/// The soft limit the test runs under: a pool of 256 less the host's 64.
const SOFT_LIMIT: u64 = 256;

/// Mint a 64 KiB region through the `AddressSpace` handle it is passed, and return the handle, or
/// the errno.
const MINT: &str = r#"memory 16
func (i32) -> (i64) {
block 0 (vas: i32) {
  len = i64.const 65536
  h = call.cap 3 4 (i64) -> (i64) vas (len)
  return h
  }
}
"#;

/// Resolve `"fs"` by name, open `"data"`, and attempt `FS_MAP_REGION` on it.
/// Returns `open_res` if `open_res < 0`, else `map_res`.
fn fs_open_and_map_guest() -> temen_ir::Module {
    let src = format!(
        r#"memory 16
data 16384 "fs"
data 16392 "data"
func () -> (i64) {{
block 0 () {{
  vfp = i64.const 16384
  vfl = i64.const 2
  vfs = self.resolve vfp vfl
  vp = i64.const 16392
  vpl = i64.const 4
  vflags = i64.const {flags}
  vz = i64.const 0
  vfd = call.cap 268435456 {open} (i64, i64, i64, i64) -> (i64) vfs (vp, vpl, vflags, vz)
  vneg = i64.lt_s vfd vz
  br_if vneg 1(vfd) 2(vfs, vfd)
}}
block 1 (verr: i64) {{
  return verr
}}
block 2 (vfs2: i32, vfd2: i64) {{
  voff = i64.const 0
  vlen = i64.const 4096
  vm = call.cap 268435456 {map} (i64, i64, i64) -> (i64) vfs2 (vfd2, voff, vlen)
  return vm
  }}
}}
"#,
        flags = O_READ | O_WRITE,
        open = FS_OPEN,
        map = FS_MAP_REGION,
    );
    let m = temen_text::parse_module(&src).expect("parse");
    temen_verify::verify_module(&m).expect("verify");
    m
}

#[allow(clippy::unnecessary_cast)] // `rlim_t` is `u64` here, narrower on some hosts
fn lower_soft_limit(to: u64) {
    let mut lim = libc::rlimit {
        rlim_cur: 0,
        rlim_max: 0,
    };
    // SAFETY: `getrlimit` and `setrlimit` read and write a valid `rlimit`; only the soft limit drops.
    unsafe {
        assert_eq!(libc::getrlimit(libc::RLIMIT_NOFILE, &mut lim), 0);
        lim.rlim_cur = to.min(lim.rlim_max as u64) as libc::rlim_t;
        assert_eq!(libc::setrlimit(libc::RLIMIT_NOFILE, &lim), 0);
    }
}

/// The guest's mint on Bytecode (`jit` false) or Cranelift (`jit` true): the handle, or the errno.
fn mint(jit: bool) -> i64 {
    let m = temen_text::parse_module(MINT).expect("parse");
    let eng = if jit {
        compile_cranelift(&m).expect("compile cranelift")
    } else {
        compile_bytecode(&m).expect("compile bytecode")
    };
    let cfg = RunConfig {
        mode: if jit {
            RunMode::Parallel
        } else {
            RunMode::Cooperative
        },
        reserved_size_log2: Some(24),
        region_factory: Some(Arc::new(temen_run::new_runtime_shared_region)),
        initial_grants: vec![InitialGrant {
            name: "addrspace".into(),
            kind: GrantKind::AddressSpace {
                base: 0,
                size: 1 << 16,
            },
        }],
        ..RunConfig::default()
    };
    let a = handles::pack(0, 1) as i32 as i64;
    let out = run(eng, 0, &[a], cfg);
    match exit_values(&out.exit) {
        Some([h]) => *h,
        _ => panic!("unexpected exit (jit={jit}): {:?}", out.exit),
    }
}

#[test]
fn a_descriptor_the_pool_cannot_hold_is_refused_with_emfile() {
    lower_soft_limit(SOFT_LIMIT);
    let dir = std::env::temp_dir().join(format!("temen_fd_pool_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("temp dir");
    std::fs::write(dir.join("data"), [0u8; 4096]).expect("a file");

    // Regions the embedder holds, a descriptor each, until the pool is full.
    let mut held: Vec<_> =
        std::iter::from_fn(|| temen_run::new_runtime_shared_region(4096).ok()).collect();
    assert_eq!(
        held.len() as u64,
        SOFT_LIMIT - 64,
        "the pool is the soft limit less the host's"
    );
    assert_eq!(
        temen_run::new_runtime_shared_region(4096).err(),
        Some(EMFILE)
    );
    for jit in [false, true] {
        assert_eq!(mint(jit), EMFILE, "a guest's mint is refused (JIT: {jit})");
    }

    // The host-directory grant: its first path op opens its root (1 fd), `FS_OPEN` takes 1 more,
    // and `FS_MAP_REGION` takes 1 more (3 total). With 0, 1, or 2 free descriptors, the guest's
    // open+map sequence fails with -EMFILE; with 3 free, all three succeed and return a handle >= 0.
    let fs_mod = fs_open_and_map_guest();
    let run_fs = || -> i64 {
        let cap = temen_run::fs::host_fs_mmap(dir.clone());
        let res = instantiate(fs_mod.clone())
            .expect("inst")
            .run_with_caps(Backend::Bytecode, &RunCfg::default(), &[("fs", cap)])
            .expect("run");
        match res.outcome {
            Outcome::Returned(ref v) => match v.as_slice() {
                [Value::I64(x)] => *x,
                other => panic!("unexpected values: {other:?}"),
            },
            other => panic!("unexpected outcome: {other:?}"),
        }
    };
    assert_eq!(run_fs(), EMFILE, "0 free: open is refused");
    held.pop();
    assert_eq!(run_fs(), EMFILE, "1 free: root takes it, open is refused");
    held.pop();
    assert_eq!(
        run_fs(),
        EMFILE,
        "2 free: root + open take them, file region is refused"
    );
    held.pop();
    assert!(
        run_fs() >= 0,
        "3 free: root + open + file region all go through"
    );

    // Handed back, every use goes through.
    held.clear();
    for jit in [false, true] {
        assert!(mint(jit) >= 0, "a guest's mint goes through (JIT: {jit})");
    }
    let _ = std::fs::remove_dir_all(&dir);
}
