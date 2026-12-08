//! **#1025 — run-in-guest: `ModuleLoader.from_bytes` (iface 7).** The missing input side of the §14
//! nesting primitive. Every prior spawn test spawned a child from a module the *host* granted
//! (`Host::grant_module`) — but a compiler driver running *on* the sandbox produces its program itself
//! (the linker emits a module into guest memory) and must be able to run its own output without the
//! host pre-granting it. This proves the primitive that closes that gap: a guest hands the host a
//! wire-encoded module from its window, the host **decodes + verifies** it (the trusted floor — the
//! same `verify_module` a host-granted module passes; the decode is the copy, so no wire byte is ever
//! executed and the result never aliases the guest's mutable buffer) and mints a `Module` handle the
//! guest then spawns exactly like a host-granted one.
//!
//! Hand-written text-IR, so it needs **no toolchain**. The child is the same re-granted-memfs writer
//! `child_entry_fs.rs` proves; the only difference here is *where its module handle comes from* — the
//! parent's `from_bytes(ptr, len)` over the child's encoded bytes (seeded into the parent window as a
//! data segment), not a host grant. Window confinement (invariant 2) is untouched: the minted module's
//! code is host-owned and immutable, its data materializes into the child's own window, and the
//! child's I/O is masked to that window.

use temen_ir::{cap_id, handles, Data, Module};
use temen_kernel::{ContextExit, Limits};
use temen_run::fs::MemFsHandle;
use temen_runtime::{
    compile_bytecode, compile_cranelift, run, CapRouter, GrantKind, InitialGrant, RunConfig,
    RunMode,
};
use temen_text::parse_module;

/// Where the parent's `from_bytes` reads the child's encoded module from: above the grant record
/// (17408), the `"fs"` name (18432) and the spawn record (17600). A small module is well under the
/// ~108 KiB of headroom.
const CHILD_BYTES_OFF: u64 = 20480;

// The parent: `main(inst, loader, fs, blen, budget)`. It (1) `from_bytes(CHILD_BYTES_OFF, blen)` over
// the child's encoded module in its window — `call.cap MODULE_LOADER(=7) 0` — to mint a `Module`
// handle, then (2) spawns that handle through an op-17 record at 17600 — the child's own 64 KiB
// window, paid from `budget` — with a one-entry grant list `{"fs" -> fs}` (the grant record at 17408,
// the name at 18432), and (3) op-1 joins it.
const PARENT: &str = r#"
memory 17
data 18432 "fs"
func (i32, i32, i32, i32, i32) -> (i64) {
block 0 (v0: i32, v1: i32, v2: i32, v3: i32, v4: i32) {
  vptr = i64.const 20480
  vblen = i64.extend_i32_u v3
  vmh = call.cap 7 0 (i64, i64) -> (i64) v1 (vptr, vblen)
  vrec0 = i64.const 8589953024
  vrecoff = i64.const 17408
  i64.store vrecoff vrec0
  vsh = i64.extend_i32_u v2
  vrec1off = i64.const 17416
  i64.store vrec1off vsh
  vgptr = i64.const 17408
  vgn = i64.const 1
  vr0 = i64.const 17600
  vslp = i64.const -4294967280
  i64.store vr0 vslp
  vmh32 = i32.wrap_i64 vmh
  i32.store vr0 vmh32 offset=8
  i32.store vr0 v4 offset=12
  i64.store vr0 vgptr offset=16
  i64.store vr0 vgn offset=24
  vnone = i32.const -1
  i32.store vr0 vnone offset=48
  vh = call.cap 6 0 (i64) -> (i32) v0 (vr0)
  vr_st, vr = call.cap 6 1 (i32) -> (i64, i64) v0 (vh)
  return vr
  }
}
"#;

// The child (identical to `child_entry_fs.rs`'s WRITER): resolve `"fs"` by name, `open("out.bin",
// O_WRITE|O_CREATE|O_TRUNC = 26)`, `write` its 9-byte `"hello.nif"`, `close`, return the byte count.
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

/// Build the parent with `child_bytes` seeded at [`CHILD_BYTES_OFF`] as a data segment.
fn parent_with_child_bytes(child_bytes: &[u8]) -> Module {
    let mut parent = parse_module(PARENT).expect("parse parent");
    // `readonly: false` — the bytes are transient input to `from_bytes` (decode copies them out), so
    // they need no RO protection. It also matters for correctness on large-page platforms: `init_data`
    // RO-protects a readonly segment's whole *page*, and on macOS/arm64 (16 KiB pages) that page
    // (`[16384, 32768)`) also contains the parent's writable grant-record store targets (17408/17416) —
    // RO-protecting it would fault the parent's `i64.store` with a `MemoryFault` (4 KiB-page Linux
    // splits them across pages and hides the straddle).
    parent.data.push(Data {
        offset: CHILD_BYTES_OFF,
        readonly: false,
        bytes: child_bytes.to_vec(),
    });
    temen_verify::verify_module(&parent).expect("parent verifies");
    parent
}

/// Run [`PARENT`] over `child_bytes` with a native memfs granted as `"fs"`, a `ModuleLoader`, an
/// `Instantiator`, and a `Budget` for the child's 64 KiB window.
fn run_parent(child_bytes: &[u8], jit: bool) -> (i64, MemFsHandle) {
    let parent = parent_with_child_bytes(child_bytes);
    let handle = MemFsHandle::seeded(&[], &[]);
    let mut router = CapRouter::new();
    router.route_handle(cap_id::GUEST_IMPL_BASE, 1, handle.cap_handler());
    let eng = if jit {
        compile_cranelift(&parent).expect("compile jit")
    } else {
        compile_bytecode(&parent).expect("compile bytecode")
    };
    let cfg = RunConfig {
        mode: RunMode::Parallel,
        caps: std::sync::Arc::new(router),
        initial_grants: vec![
            InitialGrant {
                name: "inst".into(),
                kind: GrantKind::Instantiator,
            },
            InitialGrant {
                name: "loader".into(),
                kind: GrantKind::ModuleLoader,
            },
            InitialGrant {
                name: "fs".into(),
                kind: GrantKind::Host {
                    type_id: cap_id::GUEST_IMPL_BASE,
                    inner_handle: 1,
                },
            },
            InitialGrant {
                name: "budget".into(),
                kind: GrantKind::BudgetLimits(Limits {
                    fuel: u64::MAX,
                    mem: 1 << 16,
                    tasks: u64::MAX,
                    lanes: u32::MAX,
                }),
            },
        ],
        ..RunConfig::default()
    };
    let h = |slot: u32| i64::from(handles::pack(slot, 1));
    let out = run(
        eng,
        0,
        &[h(0), h(1), h(2), child_bytes.len() as i64, h(3)],
        cfg,
    );
    match out.exit {
        ContextExit::Returned(v) => (v[0], handle),
        other => panic!("parent run ended abnormally: {other:?}"),
    }
}

fn read_back(handle: &MemFsHandle, key: &str) -> Vec<u8> {
    let (files, _dirs) = handle.seed();
    files
        .into_iter()
        .find(|(name, _)| name == key)
        .map(|(_, bytes)| bytes)
        .unwrap_or_else(|| panic!("child wrote no `{key}` into the shared memfs"))
}

#[test]
fn guest_mints_a_module_from_bytes_then_spawns_and_runs_it() {
    // The child, encoded exactly as a host-granted module would be — the bytes a linker running
    // in-guest would emit.
    let child = parse_module(WRITER).expect("parse writer");
    temen_verify::verify_module(&child).expect("child verifies");
    assert_eq!(child.memory.expect("child window").size_log2, 16);
    let child_bytes = temen_encode::encode_module(&child);

    for jit in [false, true] {
        let (r, handle) = run_parent(&child_bytes, jit);
        assert_eq!(
            r, 9,
            "jit={jit}: child (minted from bytes) wrote 9 bytes, status joined back"
        );
        assert_eq!(
            read_back(&handle, "out.bin"),
            b"hello.nif",
            "jit={jit}: the child minted via `from_bytes` wrote its payload through the re-granted memfs"
        );
    }
}

// The parent-probe: `main(loader, blen)` returns the raw `from_bytes` result (the module handle, or a
// negative errno) so a caller can assert the fail-closed path without spawning.
const PROBE: &str = r#"
memory 17
func (i32, i32) -> (i64) {
block 0 (v0: i32, v1: i32) {
  vptr = i64.const 20480
  vblen = i64.extend_i32_u v1
  vmh = call.cap 7 0 (i64, i64) -> (i64) v0 (vptr, vblen)
  return vmh
  }
}
"#;

fn probe(bytes: &[u8], jit: bool) -> i64 {
    let mut m = parse_module(PROBE).expect("parse probe");
    // `readonly: false` — transient `from_bytes` input; see `parent_with_child_bytes` for why RO
    // protection is both unnecessary and, on large-page platforms, harmful.
    m.data.push(Data {
        offset: CHILD_BYTES_OFF,
        readonly: false,
        bytes: bytes.to_vec(),
    });
    temen_verify::verify_module(&m).expect("probe verifies");
    let eng = if jit {
        compile_cranelift(&m).expect("compile jit")
    } else {
        compile_bytecode(&m).expect("compile bytecode")
    };
    let cfg = RunConfig {
        initial_grants: vec![InitialGrant {
            name: "loader".into(),
            kind: GrantKind::ModuleLoader,
        }],
        ..RunConfig::default()
    };
    let loader = i64::from(handles::pack(0, 1));
    let out = run(eng, 0, &[loader, bytes.len() as i64], cfg);
    match out.exit {
        ContextExit::Returned(v) => v[0],
        other => panic!("probe ended abnormally: {other:?}"),
    }
}

#[test]
fn from_bytes_mints_a_handle_for_a_valid_module_and_fails_closed_on_garbage() {
    // A valid module decodes+verifies -> a non-negative `Module` handle.
    let good = temen_encode::encode_module(&parse_module(WRITER).expect("parse writer"));
    let garbage = vec![0xFFu8; good.len().max(64)];
    for jit in [false, true] {
        let h = probe(&good, jit);
        assert!(
            h >= 0,
            "jit={jit}: a valid module must mint a non-negative handle, got {h}"
        );
        let g = probe(&garbage, jit);
        assert!(
            g < 0,
            "jit={jit}: an unverifiable blob must fail closed to a negative errno, got {g}"
        );
    }
}
