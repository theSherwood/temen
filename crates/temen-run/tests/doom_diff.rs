//! Doom **headless frame-hash differential** (slice 3c) — the §18 oracle for the full renderer.
//!
//! Doom's renderer is pure fixed-point, so given the same WAD + a deterministic clock + input, the
//! guest (translated through the LLVM on-ramp) and a native `cc` build produce byte-identical
//! framebuffers. `doom_diff.c` makes that observable: its `DG_DrawFrame` prints an FNV hash of each
//! `DG_ScreenBuffer`, so the whole run's stdout is a frame-hash stream. This test runs the translated
//! guest over an in-memory WAD and asserts its frame hashes equal the native build's, byte-for-byte.
//!
//! `#[ignore]`d — it needs build artifacts produced by `crates/temen-run/demos/doom/{fetch,build,diff}.sh`
//! (the guest `.temen`, the native oracle's frame list, and the shareware WAD). Paths are overridable
//! via `DOOM_TEMEN` / `DOOM_WAD` / `DOOM_NATIVE_FRAMES`; the defaults match the demo scripts' cache.
//! Run:  `cargo test -p temen-run --test doom_diff -- --ignored --nocapture`

use std::sync::{Arc, Mutex};
use temen_ir::cap_id;
use temen_kernel::{CapOutcome, ContextExit, ContextId, DomainId, GuestMem};
use temen_runtime::{
    compile_bytecode, run,
    std_caps::{StdPowerbox, STD_HANDLE_EXIT, STD_HANDLE_STDIN, STD_HANDLE_STDOUT},
    CapHandler, CapRouter, GrantKind, InitialGrant, RunConfig, RunMode,
};

fn env_or(key: &str, default: &str) -> String {
    std::env::var(key).unwrap_or_else(|_| default.to_string())
}

struct WadFsCap {
    wad: Vec<u8>,
    cursors: Mutex<Vec<u64>>,
}

impl CapHandler for WadFsCap {
    fn call(
        &self,
        _domain: DomainId,
        _ctx: ContextId,
        _handle: i32,
        _type_id: u32,
        op: u32,
        a: &[i64],
        mem: Option<&dyn GuestMem>,
    ) -> CapOutcome {
        let mut cursors = self.cursors.lock().unwrap_or_else(|e| e.into_inner());
        let res = match op {
            0 => {
                let mut name = vec![0u8; a[1].max(0) as usize];
                let _ = mem.map(|m| m.read_bytes(a[0] as u64, &mut name));
                if String::from_utf8_lossy(&name).contains(".wad") {
                    cursors.push(0);
                    (cursors.len() - 1) as i64
                } else {
                    -2 // ENOENT → fopen NULL → Doom uses defaults
                }
            }
            1 => {
                let (fd, buf, len) = (a[0] as usize, a[1] as u64, a[2] as u64);
                let (cur, end) = (cursors[fd], (cursors[fd] + len).min(self.wad.len() as u64));
                if end > cur {
                    mem.expect("mem")
                        .write_bytes(buf, &self.wad[cur as usize..end as usize])
                        .unwrap();
                }
                cursors[fd] = end;
                (end - cur) as i64
            }
            3 => {
                let (fd, whence, off) = (a[0] as usize, a[1], a[2]);
                let base = match whence {
                    1 => cursors[fd] as i64,
                    2 => self.wad.len() as i64,
                    _ => 0,
                };
                cursors[fd] = (base + off).max(0) as u64;
                cursors[fd] as i64
            }
            2 => a[2], // write: discard-accept (config/savegame), non-fatal
            _ => 0,
        };
        CapOutcome::Ready(vec![res])
    }
}

#[test]
#[ignore = "needs demos/doom/{fetch,build,diff}.sh artifacts; slow"]
fn doom_frame_hashes_match_native() {
    let temen = std::fs::read(env_or(
        "DOOM_TEMEN",
        "/tmp/doomgeneric_cache/bcdiff/doom_diff.temen",
    ))
    .expect("guest doom_diff.temen — run demos/doom/diff.sh first");
    let wad = std::fs::read(env_or("DOOM_WAD", "/tmp/doomgeneric_cache/doom1.wad"))
        .expect("shareware doom1.wad");
    let native = std::fs::read_to_string(env_or(
        "DOOM_NATIVE_FRAMES",
        "/tmp/doomgeneric_cache/native/native_frames.txt",
    ))
    .expect("native frame list — run demos/doom/diff.sh first");
    assert!(&wad[..4] == b"IWAD", "shareware IWAD");

    let m = temen_encode::decode_module(&temen).unwrap();
    assert!(
        m.funcs.first().is_some_and(|f| f.params.is_empty()),
        "the committed fixture must carry the paramless manifest `_start`"
    );

    let std_pb = StdPowerbox::new(Vec::new());
    let wad_fs = Arc::new(WadFsCap {
        wad,
        cursors: Mutex::new(Vec::new()),
    });
    let mut router = CapRouter::new();
    router.route_type(cap_id::GUEST_IMPL_BASE, wad_fs);
    router.with_fallback(std_pb.clone());

    let eng = compile_bytecode(&m).expect("compile bytecode");
    let cfg = RunConfig {
        mode: RunMode::Cooperative,
        caps: Arc::new(router),
        initial_grants: vec![
            InitialGrant {
                name: "stdout".into(),
                kind: GrantKind::Host {
                    type_id: cap_id::STREAM,
                    inner_handle: STD_HANDLE_STDOUT,
                },
            },
            InitialGrant {
                name: "stdin".into(),
                kind: GrantKind::Host {
                    type_id: cap_id::STREAM,
                    inner_handle: STD_HANDLE_STDIN,
                },
            },
            InitialGrant {
                name: "exit".into(),
                kind: GrantKind::Host {
                    type_id: cap_id::EXIT,
                    inner_handle: STD_HANDLE_EXIT,
                },
            },
            InitialGrant {
                name: "memory".into(),
                kind: GrantKind::AddressSpace {
                    base: 0,
                    size: u64::MAX,
                },
            },
            InitialGrant {
                name: "fs".into(),
                kind: GrantKind::Host {
                    type_id: cap_id::GUEST_IMPL_BASE,
                    inner_handle: 0,
                },
            },
        ],
        grant_aliases: vec![("addrspace".into(), "memory".into())],
        ..RunConfig::default()
    };
    let out = run(eng, 0, &[], cfg);
    assert!(
        matches!(out.exit, ContextExit::Returned(_) | ContextExit::Exited(0)),
        "guest runs without trapping: {:?}",
        out.exit
    );

    let stdout_bytes = std_pb.take_stdout();
    let guest = String::from_utf8_lossy(&stdout_bytes);
    let guest_frames: String = guest
        .lines()
        .filter(|l| l.starts_with("frame "))
        .map(|l| format!("{l}\n"))
        .collect();
    let unique = guest_frames
        .lines()
        .map(|l| l.split(' ').nth(2).unwrap_or(""))
        .collect::<std::collections::HashSet<_>>()
        .len();
    eprintln!(
        "guest emitted {} frame lines ({unique} unique hashes)",
        guest_frames.lines().count()
    );
    assert!(!guest_frames.is_empty(), "guest produced frame hashes");
    assert_eq!(
        guest_frames, native,
        "guest frame hashes must match the native `cc` build byte-for-byte",
    );
}
