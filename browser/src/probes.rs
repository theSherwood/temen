//! Self-contained smoke and differential probes (`wasmtime --invoke run_*`, `run.mjs`,
//! `tests/runtime_cutover.rs`, `tests/fork.rs`).

use crate::*;

// ---- self-contained smoke probe (no host imports) --------------------------------------------

/// In-wasm roundtrip probe: parse → **encode** → **decode** → run, entirely inside the sandbox, so
/// the production `temen-encode` decode path (which `temen_run` relies on) is exercised on whatever
/// target this is built for — incl. wasm64 via `wasmtime --invoke run_roundtrip`. Returns the ALU
/// result for `arg = 1` (`1442695040888963407`), or `i64::MIN` on any failure.
#[no_mangle]
pub extern "C" fn run_roundtrip() -> i64 {
    let Ok(m) = temen_text::parse_module(ALU) else {
        return i64::MIN;
    };
    let bytes = temen_encode::encode_module(&m);
    let Ok(m2) = temen_encode::decode_module(&bytes) else {
        return i64::MIN;
    };
    match run_exec(&m2, &[1]) {
        (STATUS_OK, x) => x,
        _ => i64::MIN,
    }
}

/// The §ROI-spike "alu" hash recurrence: loops `n` times mixing an LCG, returns the accumulator.
const ALU: &str = r#"
func (i64) -> (i64) {
block 0 (v0: i64) {
  v1 = i64.const 0
  v2 = i64.const 0
  br 1(v0, v1, v2)
}
block 1 (v3: i64, v4: i64, v5: i64) {
  v6 = i64.lt_s v5 v3
  br_if v6 2(v3, v4, v5) 3(v4)
}
block 2 (v7: i64, v8: i64, v9: i64) {
  v10 = i64.const 6364136223846793005
  v11 = i64.mul v8 v10
  v12 = i64.const 1442695040888963407
  v13 = i64.add v11 v12
  v14 = i64.add v13 v9
  v15 = i64.const 1
  v16 = i64.add v9 v15
  br 1(v7, v14, v16)
}
block 3 (v17: i64) {
  return v17
  }
}
"#;

/// Parse the embedded guest, run it on `temen-runtime` with arg `n`, return its i64 result.
/// `i64::MIN` is the in-band failure sentinel (parse/compile/trap).
#[no_mangle]
pub extern "C" fn run_guest(n: i64) -> i64 {
    let Ok(m) = temen_text::parse_module(ALU) else {
        return i64::MIN;
    };
    match run_exec(&m, &[n]) {
        (STATUS_OK, x) => x,
        _ => i64::MIN,
    }
}

/// A self-contained **concurrency** smoke probe: 8 vCPUs each `atomic.rmw.add` a shared counter
/// 500× on `temen-runtime`'s cooperative scheduler, returning `4000` on every interleaving.
/// No host imports — usable via `wasmtime --invoke run_threads` to exercise the scheduler on wasm64.
/// Keeps its counter (`16384`) and handle table (`16400..`) above the `#1094` NULL guard.
const THREADS: &str = r#"
memory 16
func () -> (i64) {
block 0 () {
  v0 = i64.const 0
  br 1(v0)
}
block 1 (v1: i64) {
  v2 = i64.const 8
  v3 = i64.lt_u v1 v2
  br_if v3 2(v1) 3()
}
block 2 (v4: i64) {
  v5 = i64.const 500
  v6 = thread.spawn 1 v5 v5
  v7 = i64.const 4
  v8 = i64.mul v4 v7
  v9 = i64.const 16400
  v10 = i64.add v9 v8
  i32.store v10 v6
  v11 = i64.const 1
  v12 = i64.add v4 v11
  br 1(v12)
}
block 3 () {
  v13 = i64.const 0
  br 4(v13)
}
block 4 (v14: i64) {
  v15 = i64.const 8
  v16 = i64.lt_u v14 v15
  br_if v16 5(v14) 6()
}
block 5 (v17: i64) {
  v18 = i64.const 4
  v19 = i64.mul v17 v18
  v20 = i64.const 16400
  v21 = i64.add v20 v19
  v22 = i32.load v21
  v23_st, v23 = thread.join v22
  v24 = i64.const 1
  v25 = i64.add v17 v24
  br 4(v25)
}
block 6 () {
  v26 = i64.const 16384
  v27 = i64.atomic.load v26
  return v27
  }
}
func (i64, i64) -> (i64) {
block 0 (vsp: i64, v0: i64) {
  br 1(v0)
}
block 1 (v1: i64) {
  v2 = i64.const 0
  v3 = i64.eq v1 v2
  br_if v3 3() 2(v1)
}
block 2 (v4: i64) {
  v5 = i64.const 16384
  v6 = i64.const 1
  v7 = i64.atomic.rmw.add v5 v6
  v8 = i64.const -1
  v9 = i64.add v4 v8
  br 1(v9)
}
block 3 () {
  v10 = i64.const 0
  return v10
  }
}
"#;

/// Run the embedded concurrency probe; returns `4000`, or `i64::MIN` on any failure.
#[no_mangle]
pub extern "C" fn run_threads() -> i64 {
    let Ok(m) = temen_text::parse_module(THREADS) else {
        return i64::MIN;
    };
    match run_exec(&m, &[]) {
        (STATUS_OK, x) => x,
        _ => i64::MIN,
    }
}

/// A self-contained **fork** smoke probe (FORK.md §9 / OPS_PARITY.md `clone_caller`/`reap`): the
/// `SRC_TWIN` topology — a manager spawns a server + a guest, the guest `fork()`s (explicit-mode
/// `clone_caller(100, 200)`), the twin runs over a **private window** (`Mem::fork_private`) +
/// **duplicated powerbox** (`Host::fork_powerbox`), and the parent `wait`s it (`reap`). Confirms the
/// **browser fork story**: fork rides the portable bytecode cooperative `drive` (the path this crate
/// runs every multi-domain guest on), over primitives already exercised on wasm32 — the wasm-JIT
/// tier-up is orthogonal (a compute accelerator; cap/serve/fork ops leaf-fold to the interp). Returns `100` (the original's reply) **iff** both replies (`100` + `200`) reached the
/// shared stdout — i.e. the twin genuinely ran; `i64::MIN` on any failure. The three are three
/// programs (#2219): the manager spawns the server and the guest — modules the host grants it — through
/// op-17 records (#1864), each at its function 0 in a **detached 2^18 window of its own** paid from
/// the `Budget` arg, so each starts with its own data segments — the guest reads its "svc"/"o" names
/// there, and every scratch cell sits above the #1094 NULL guard.
const FORK_MANAGER: &str = r#"
memory 18
data 16684 "svc"
data 16694 "o"
; manager (inst, stdout, budget, server, guest): spawn the server, offer its "svc" to the guest with
; our stdout as "o", and return the guest's status
func (i32, i32, i32, i32, i32) -> (i64) {
block 0 (v0: i32, vout: i32, vbud: i32, vsrv: i32, vgst: i32) {
  ; the op-17 record for the server at 17600: size_log2 18 | no pager, the server module | budget,
  ; no grants, no args, region -1 (none); the rest is zero
  q1a0 = i64.const 17600
  q1v0 = i64.const -4294967278
  i64.store q1a0 q1v0
  q1a1 = i64.const 17608
  i32.store q1a1 vsrv
  q1a1b = i64.const 17612
  i32.store q1a1b vbud
  q1a6 = i64.const 17648
  vnone = i32.const -1
  i32.store q1a6 vnone
  vs = call.cap 6 0 (i64) -> (i32) v0 (q1a0)
  vz0 = i64.const 0
  vcap = call.cap 6 5 (i32, i64) -> (i32) v0 (vs, vz0)
  va0 = i64.const 16640
  vnp = i32.const 16684
  i32.store va0 vnp
  va1 = i64.const 16644
  vnl = i32.const 3
  i32.store va1 vnl
  va2 = i64.const 16648
  i32.store va2 vcap
  va3 = i64.const 16656
  vnp2 = i32.const 16694
  i32.store va3 vnp2
  va4 = i64.const 16660
  vnl2 = i32.const 1
  i32.store va4 vnl2
  va5 = i64.const 16664
  i32.store va5 vout
  ; the guest's record at 17696: the guest module, the two grants above, otherwise as the server's
  q2a0 = i64.const 17696
  i64.store q2a0 q1v0
  q2a1 = i64.const 17704
  i32.store q2a1 vgst
  q2a1b = i64.const 17708
  i32.store q2a1b vbud
  q2a2 = i64.const 17712
  q2v2 = i64.const 16640
  i64.store q2a2 q2v2
  q2a3 = i64.const 17720
  q2v3 = i64.const 2
  i64.store q2a3 q2v3
  q2a6 = i64.const 17744
  i32.store q2a6 vnone
  vc = call.cap 6 0 (i64) -> (i32) v0 (q2a0)
  vjc_st, vjc = call.cap 6 1 (i32) -> (i64, i64) v0 (vc)
  return vjc
  }
}
"#;

/// [`FORK_MANAGER`]'s server: serves `"svc"` — `fork` clones its caller, `wait` reaps the twin.
const FORK_SERVER: &str = r#"
memory 18
type 0 func (i64) -> (i64)
type 1 interface { fork: 0, wait: 0 }
export 0 interface "svc" 1 { fork: 1, wait: 2 }
func (i64) -> (i64) {
block 0 (v0: i64) {
  br 1()
  }
block 1 () {
  vz = i32.const 0
  vn = call.cap 4294967295 9 () -> (i64) vz ()
  br 1()
  }
}
func (i64) -> (i64) {
block 0 (vx: i64) {
  vz = i32.const 0
  vro = i64.const 100
  vrt = i64.const 200
  vt = call.cap 4294967295 10 (i64, i64) -> (i64) vz (vro, vrt)
  return vt
  }
}
func (i64) -> (i64) {
block 0 (vpid: i64) {
  vz = i32.const 0
  vt = call.cap 4294967295 11 (i64) -> (i64) vz (vpid)
  return vt
  }
}
"#;

/// [`FORK_MANAGER`]'s guest: forks through `"svc"`, and each copy writes its reply to `"o"`.
const FORK_GUEST: &str = r#"
memory 18
data 16684 "svc"
data 16694 "o"
func (i64) -> (i64) {
block 0 (v0: i64) {
  vp0 = i64.const 16684
  vl3 = i64.const 3
  vhsvc = self.resolve vp0 vl3
  vp8 = i64.const 16694
  vl1 = i64.const 1
  vho = self.resolve vp8 vl1
  br 1(vhsvc, vho)
  }
block 1 (vhsvc: i32, vho: i32) {
  varg = i64.const 7
  vr = call.cap 268435456 0 (i64) -> (i64) vhsvc (varg)
  v200 = i64.const 200
  vistwin = i64.eq vr v200
  br_if vistwin 4(vr, vho) 2(vr, vhsvc, vho)
  }
block 2 (vr: i64, vhsvc: i32, vho: i32) {
  vpid3 = i64.const 3
  vstatus = call.cap 268435456 1 (i64) -> (i64) vhsvc (vpid3)
  veagain = i64.const -11
  viseagain = i64.eq vstatus veagain
  br_if viseagain 2(vr, vhsvc, vho) 3(vr, vstatus, vhsvc, vho)
  }
block 3 (vr: i64, vstatus: i64, vhsvc: i32, vho: i32) {
  vechild = i64.const -10
  visechild = i64.eq vstatus vechild
  br_if visechild 1(vhsvc, vho) 4(vr, vho)
  }
block 4 (vr: i64, vho: i32) {
  vp16 = i64.const 16704
  i64.store vp16 vr
  vlen = i64.const 8
  vw = call.cap 0 1 (i64, i64) -> (i64) vho (vp16, vlen)
  return vr
  }
}
"#;

/// Run the embedded fork probe on the browser build; returns `100` (both copies wrote their reply to
/// the shared stdout — the twin genuinely ran), or `i64::MIN` on any failure. `wasmtime --invoke
/// run_fork` exercises the fork substrate on wasm.
#[no_mangle]
pub extern "C" fn run_fork() -> i64 {
    let parse = |src| temen_text::parse_module(src).ok();
    let (Some(m), Some(server), Some(guest)) =
        (parse(FORK_MANAGER), parse(FORK_SERVER), parse(FORK_GUEST))
    else {
        return i64::MIN;
    };
    let (Ok(eng), Ok(server_eng), Ok(guest_eng)) = (
        temen_runtime::compile_bytecode(&m),
        temen_runtime::compile_bytecode(&server),
        temen_runtime::compile_bytecode(&guest),
    ) else {
        return i64::MIN;
    };
    let pb = temen_runtime::StdPowerbox::new(Vec::new());
    let mut cfg = temen_runtime::RunConfig {
        caps: std::sync::Arc::clone(&pb) as std::sync::Arc<dyn temen_runtime::CapHandler>,
        initial_grants: vec![
            temen_runtime::InitialGrant {
                name: "instantiator".to_string(),
                kind: temen_runtime::GrantKind::Instantiator,
            },
            temen_runtime::InitialGrant {
                name: "stdout".to_string(),
                kind: temen_runtime::GrantKind::Host {
                    type_id: temen_ir::cap_id::STREAM,
                    inner_handle: temen_runtime::STD_HANDLE_STDOUT,
                },
            },
            // The server's and the guest's windows, and the twin's copy of the guest's (#2106).
            temen_runtime::InitialGrant {
                name: "budget".to_string(),
                kind: temen_runtime::GrantKind::BudgetLimits(temen_kernel::Limits {
                    mem: 3 << 18,
                    ..temen_kernel::Limits::default()
                }),
            },
            temen_runtime::InitialGrant {
                name: "server".to_string(),
                kind: temen_runtime::GrantKind::Module(server_eng),
            },
            temen_runtime::InitialGrant {
                name: "guest".to_string(),
                kind: temen_runtime::GrantKind::Module(guest_eng),
            },
        ],
        ..run_config(40_000_000)
    };
    pb.attach_domain_control(&mut cfg);
    let args: [i64; 5] = core::array::from_fn(|i| i64::from(temen_ir::handles::pack(i as u32, 1)));
    let out = temen_runtime::run(eng, 0, &args, cfg);
    let r = match out.exit {
        temen_kernel::ContextExit::Returned(vals) => match vals.first() {
            Some(&x) => x,
            None => return i64::MIN,
        },
        _ => return i64::MIN,
    };
    // The original resumed past the fork with reply_orig (100), and the shared sink carries BOTH
    // replies — proof the twin ran over its private window + duplicated powerbox.
    let bytes = pb.take_stdout();
    let mut vals: Vec<i64> = bytes
        .chunks_exact(8)
        .map(|c| i64::from_le_bytes(c.try_into().unwrap_or([0; 8])))
        .collect();
    vals.sort_unstable();
    if r == 100 && vals == [100, 200] {
        100
    } else {
        i64::MIN
    }
}

/// Self-contained powerbox probe (no host buffers, so usable via `wasmtime --invoke run_powerbox`):
/// run a greeting guest that writes 17 bytes to stdout, then an `exit(42)` guest, and return `17`
/// iff both the captured stdout length **and** the exit code are correct on this target — i.e. the
/// stream-write/capture and exit-trap paths work on wasm64. Returns `-1` on any mismatch.
#[no_mangle]
pub extern "C" fn run_powerbox() -> i64 {
    const HELLO: &str = r#"
memory 16
data 16384 "hello, powerbox!\n"
func (i32, i32, i32) -> (i32) {
block 0 (v0: i32, v1: i32, v2: i32) {
  v3 = i64.const 16384
  v4 = i64.const 17
  v5 = call.cap 0 1 (i64, i64) -> (i64) v0(v3, v4)
  v6 = i32.const 0
  return v6
  }
}
"#;
    const EXIT: &str = r#"
func (i32, i32, i32) -> (i32) {
block 0 (v0: i32, v1: i32, v2: i32) {
  v3 = i32.const 42
  call.cap 1 0 (i32) -> () v2(v3)
  v4 = i32.const 0
  return v4
  }
}
"#;
    let (Ok(hm), Ok(em)) = (
        temen_text::parse_module(HELLO),
        temen_text::parse_module(EXIT),
    ) else {
        return -1;
    };
    let h = powerbox_exec(&hm, &[]);
    let e = powerbox_exec(&em, &[]);
    if h.status == STATUS_OK
        && h.stdout == b"hello, powerbox!\n"
        && e.status == STATUS_EXIT
        && e.exit_code == 42
    {
        h.stdout.len() as i64
    } else {
        -1
    }
}

/// Self-contained capture probe (seeds its own window, so usable via `wasmtime --invoke run_capture`):
/// run an in-place "add `arg` to each i64 word" guest over a 16-word buffer above the 16 KiB NULL
/// guard whose first word is `1000`, with `arg = 7`, and return that word of the **captured final
/// image** — `1007` iff seeding, the in-place writes, and the snapshot all work on this target.
/// Returns `-1` on any mismatch.
#[no_mangle]
pub extern "C" fn run_capture() -> i64 {
    const BASE: usize = 16384;
    const ADDK: &str = r#"
memory 16
func (i64) -> (i64) {
block 0 (v0: i64) {
  v1 = i64.const 16384
  br 1(v0, v1)
}
block 1 (v2: i64, v3: i64) {
  v4 = i64.const 16512
  v5 = i64.lt_u v3 v4
  br_if v5 2(v2, v3) 3()
}
block 2 (v6: i64, v7: i64) {
  v8 = i64.load v7
  v9 = i64.add v8 v6
  i64.store v7 v9
  v10 = i64.const 8
  v11 = i64.add v7 v10
  br 1(v6, v11)
}
block 3 () {
  v12 = i64.const 16384
  v13 = i64.load v12
  return v13
  }
}
"#;
    let Ok(m) = temen_text::parse_module(ADDK) else {
        return -1;
    };
    // Seed 16 i64 words above the 16 KiB NULL guard: word 0 = 1000, the rest 0.
    let mut init = vec![0u8; BASE + 128];
    init[BASE..BASE + 8].copy_from_slice(&1000i64.to_le_bytes());
    let out = capture_exec(&m, &init, 7);
    if out.status != STATUS_OK || out.snapshot.len() != BASE + 128 {
        return -1;
    }
    // Word 0 at BASE of the captured image should be 1000 + 7 = 1007.
    i64::from_le_bytes(out.snapshot[BASE..BASE + 8].try_into().unwrap())
}

/// Self-contained SIMD probe (`wasmtime --invoke run_simd`): splat 21 into an `i64x2`, add lanewise,
/// extract lane 0 → `42`. Returns `-1` on any mismatch.
#[no_mangle]
pub extern "C" fn run_simd() -> i64 {
    const S: &str = r#"
func (i64) -> (i64) {
block 0 (v0: i64) {
  v1 = i64x2.splat v0
  v2 = i64x2.add v1 v1
  v3 = i64x2.extract_lane 0 v2
  return v3
  }
}
"#;
    let Ok(m) = temen_text::parse_module(S) else {
        return -1;
    };
    match run_exec(&m, &[21]) {
        (STATUS_OK, x) => x,
        _ => -1,
    }
}

/// Self-contained durability probe (`wasmtime --invoke run_durable`): instrument a single-fiber
/// program that reads the clock twice (each an unwind point), run it NORMAL over a fresh durable
/// window with the clock seeded to 1000 → `1000 + 1001 = 2001`. Proves the freeze/thaw transform's
/// emitted IR runs on this target. Returns `-1` on any mismatch.
#[no_mangle]
pub extern "C" fn run_durable() -> i64 {
    const SRC: &str = r#"memory 17
func (i32) -> (i64) {
block 0 (v0: i32) {
  v1 = call.cap 2 0 () -> (i64) v0 ()
  v2 = call.cap 2 0 () -> (i64) v0 ()
  v3 = i64.add v1 v2
  return v3
  }
}
"#;
    let Ok(m) = temen_text::parse_module(SRC) else {
        return -1;
    };
    let win = vec![0u8; 1 << 17];
    match durable_run(&m, &win, 1000) {
        (STATUS_OK, v, _, _) => v,
        _ => -1,
    }
}

/// Self-contained dynamic-linking probe (`wasmtime --invoke run_dynlink`): a unit's named import
/// `"clock"` is resolved by `compile_linked`'s symbol table to the Clock cap; the guest installs and
/// calls it → `clock.now (0) + 777 = 777`. Returns `-1` on any mismatch.
#[no_mangle]
pub extern "C" fn run_dynlink() -> i64 {
    const G: &str = r#"memory 16
func (i32, i32, i32) -> (i64) {
block 0 (v0: i32, v1: i32, v2: i32) {
  v3 = i64.extend_i32_u v1
  v4 = call.cap 9 3 (i64) -> (i64) v0 (v3)
  v5 = i32.wrap_i64 v4
  v6 = call.dyn (i32) -> (i64) v5 (v2)
  return v6
  }
}
"#;
    let Ok(m) = temen_text::parse_module(G) else {
        return -1;
    };
    match dynlink_exec(&m, true) {
        (STATUS_OK, v) => v,
        _ => -1,
    }
}

/// Self-contained guest-JIT probe (`wasmtime --invoke run_jit`): a guest installs a host-compiled
/// unit (`a*b+100`) into its dispatch table and `call.dyn`s it with `(6, 7)` → `142`. Proves
/// guest-driven code loading (validated + interpreted, no native backend) works. `-1` on mismatch.
#[no_mangle]
pub extern "C" fn run_jit() -> i64 {
    const G: &str = r#"memory 16
func (i32, i32, i32, i32) -> (i32) {
block 0 (v0: i32, v1: i32, v2: i32, v3: i32) {
  v4 = i64.extend_i32_u v1
  v5 = call.cap 9 3 (i64) -> (i64) v0 (v4)
  v6 = i32.wrap_i64 v5
  v7 = call.dyn (i32, i32) -> (i32) v6 (v2, v3)
  return v7
  }
}
"#;
    let Ok(m) = temen_text::parse_module(G) else {
        return -1;
    };
    match jit_exec(&m) {
        (STATUS_OK, v) => v,
        _ => -1,
    }
}

/// Self-contained SharedRegion probe (`wasmtime --invoke run_region`): map a host region at two
/// window offsets, store a marker through one and load it through the other → `0x0123456789abcdef`
/// (`81985529216486895`) iff the mappings alias the same backing. Returns `-1` on any mismatch.
#[no_mangle]
pub extern "C" fn run_region() -> i64 {
    const R: &str = r#"memory 18
func (i32) -> (i64) {
block 0 (v0: i32) {
  v1 = call.cap 4 3 () -> (i64) v0 ()
  v2 = call.cap 4 2 () -> (i64) v0 ()
  v3 = i64.const 0
  v4 = i32.const 3
  v5 = i64.add v2 v2
  v6 = call.cap 4 0 (i64, i64, i64, i32) -> (i64) v0 (v2, v3, v1, v4)
  v7 = call.cap 4 0 (i64, i64, i64, i32) -> (i64) v0 (v5, v3, v1, v4)
  v8 = i64.const 81985529216486895
  i64.store v2 v8
  v9 = i64.load v5
  return v9
  }
}
"#;
    let Ok(m) = temen_text::parse_module(R) else {
        return -1;
    };
    match region_exec(&m) {
        (STATUS_OK, v) => v,
        _ => -1,
    }
}

/// Self-contained reflection probe (`wasmtime --invoke run_reflect`): under the fixed 3-cap powerbox,
/// `self.count` reports `3`. Returns `-1` on any mismatch.
#[no_mangle]
pub extern "C" fn run_reflect() -> i64 {
    const R: &str = r#"
func () -> (i32) {
block 0 () {
  v0 = self.count
  return v0
  }
}
"#;
    let Ok(m) = temen_text::parse_module(R) else {
        return -1;
    };
    match reflect_exec(&m, 0) {
        (STATUS_OK, v) => v,
        _ => -1,
    }
}

/// Self-contained tail-call probe (`wasmtime --invoke run_tailcall`): a tail-recursive factorial via
/// `return_call` (O(1) window reuse) returns `5! = 120`. Returns `-1` on any mismatch.
#[no_mangle]
pub extern "C" fn run_tailcall() -> i64 {
    const T: &str = r#"
func (i64) -> (i64) {
block 0 (v0: i64) {
  v1 = i64.const 1
  return_call 1(v0, v1)
  }
}
func (i64, i64) -> (i64) {
block 0 (v0: i64, v1: i64) {
  v2 = i64.const 1
  v3 = i64.lt_s v0 v2
  br_if v3 1(v1) 2(v0, v1)
}
block 1 (v4: i64) {
  return v4
}
block 2 (v5: i64, v6: i64) {
  v7 = i64.mul v6 v5
  v8 = i64.const -1
  v9 = i64.add v5 v8
  return_call 1(v9, v7)
  }
}
"#;
    let Ok(m) = temen_text::parse_module(T) else {
        return -1;
    };
    match run_exec(&m, &[5]) {
        (STATUS_OK, x) => x,
        _ => -1,
    }
}

/// Self-contained fiber probe (`wasmtime --invoke run_fiber`): a §12 continuation (`cont.new`/
/// `cont.resume`) runs to completion, resumed with 7 and returning `7 + 100`. Returns `107` iff
/// cooperative continuation switching works on this target, else `-1`.
#[no_mangle]
pub extern "C" fn run_fiber() -> i64 {
    const FIB: &str = r#"
func () -> (i64) {
block 0 () {
  v0 = ref.func 1
  v1 = i64.const 0
  v2 = cont.new v0 v1
  v3 = i64.const 7
  v4, v5 = cont.resume v2 v3
  return v5
  }
}
func (i64, i64) -> (i64) {
block 0 (vsp: i64, varg: i64) {
  v0 = i64.const 100
  v1 = i64.add varg v0
  return v1
  }
}
"#;
    let Ok(m) = temen_text::parse_module(FIB) else {
        return -1;
    };
    match run_exec(&m, &[]) {
        (STATUS_OK, x) => x,
        _ => -1,
    }
}

/// Self-contained scalar-float probe (`wasmtime --invoke run_float`): reinterpret the f64 bits of
/// `4.0`, take `sqrt(|·|)`, and return the result's i64 bits — `4611686018427387904` (the bits of
/// `2.0`) iff f64 reinterpret/abs/sqrt round-trip bit-exactly on this target, else `-1`.
#[no_mangle]
pub extern "C" fn run_float() -> i64 {
    const SQRT: &str = r#"
func (i64) -> (i64) {
block 0 (v0: i64) {
  v1 = f64.reinterpret_i64 v0
  v2 = f64.abs v1
  v3 = f64.sqrt v2
  v4 = i64.reinterpret_f64 v3
  return v4
  }
}
"#;
    let Ok(m) = temen_text::parse_module(SQRT) else {
        return -1;
    };
    // arg = bits(4.0) = 0x4010000000000000; sqrt(4.0) = 2.0 = bits 0x4000000000000000.
    let arg = 0x4010000000000000u64 as i64;
    match run_exec(&m, &[arg]) {
        (STATUS_OK, x) => x,
        _ => -1,
    }
}
