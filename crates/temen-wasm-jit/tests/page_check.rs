//! **The #750 gated software page-check** — the differential + boundary proof for the opt-in paged
//! tier ([`compile_module_tierup_paged`]), the escalation past emit-nothing for self-page-managing
//! guests. Per AGENTS.md this lowering is fuzz/boundary-tested as its own masking-hinge unit.
//!
//! A paged guest `unmap`s / `protect`s its own pages (`call.cap 3 1/2` — interp-serviced; such
//! functions are never emitted), then a tiered-up leaf accesses the window on emitted wasm. The
//! driver contract: before each emitted call, refresh the byte-per-page state table (`0 = Unmapped`,
//! `1 = Rw`, `2 = Ro`) from the live page map ([`bytecode::CoopRun::mem_map_info`]), write its base to
//! the `"pagestate"` global and its **coverage** to `"mapped"` (the bound check traps everything
//! above the table, where `check_prot` — no entries above — faults too). The emitted check traps
//! exactly where the interpreter's `check_prot` does (INVARIANTS #9):
//!  - a load of an `Unmapped` page and a store to an `Ro` page trap on both tiers;
//!  - a load of an `Ro` page succeeds on both (reading the same window bytes);
//!  - a **straddling** store whose *last* byte lands on an `Unmapped` page traps on both — the
//!    width>1 second page consultation, which a first-page-only check would miss;
//!  - an **unsynced** table (defaults only, ignoring the guest's remaps) diverges — the negative
//!    pin for why the per-call refresh is the contract.
//!
//! The trap decision runs strictly inside the always-emitted `& MASK` clamp, so a wrong table is a
//! trap-parity divergence, never an escape (INVARIANTS #2) — same argument as the #717 live bound.

use std::sync::Arc;
use temen_kernel::{ContextExit, Trap};
use temen_mem::{host_page_size, Region};
use temen_runtime::{
    compile_bytecode,
    driver::{CoopPump, DomainSession, PumpStep},
    powerbox::{GrantKind, InitialGrant},
    tierup::{build_pte_table_from_info, ProgramEmit, TierUpConfig},
    RunConfig,
};
use temen_wasm_jit::{
    compile_module_tierup, compile_module_tierup_b2_paged, compile_module_tierup_paged, BounceHost,
    ENV_FAULT_OFF, TRAP_MEMORY_FAULT, TRAP_OUT_OF_FUEL,
};
use wasmi::{Caller, Engine, Linker, Memory, MemoryType, Module as WModule, Store, Val};

const WIN_BASE: u32 = 0x4_0000;
const ENV_PTR: u32 = 1024;
const FUEL: u64 = 100_000_000;

/// The window: 128 KiB, fully mapped (`mapped == reserved`) — big enough for a whole page even on
/// 16-KiB-page hosts (macOS), leaving ≥ 8 pages to manage.
const WIN_LOG2: u8 = 17;

/// Guest `(as, off, len, probe)`: `unmap` `[off, off+len)`, then call the **load** leaf at `probe`.
const UNMAP_LOAD: &str = r#"memory 17
func (i32, i64, i64, i64) -> (i64) {
block 0 (vas: i32, voff: i64, vlen: i64, vprobe: i64) {
  vr = call.cap 3 1 (i64, i64) -> (i64) vas (voff, vlen)
  v1 = call 1 (vprobe)
  return v1
  }
}
func (i64) -> (i64) {
block 0 (v0: i64) {
  vl = i64.load v0
  return vl
  }
}
"#;

/// As [`UNMAP_LOAD`], but the leaf loads at `probe + 20000`: an offset past the 16 KiB NULL guard, so
/// a `probe` that wraps that sum past `2^64` lands on an ordinary `Rw` page, not in the guard.
const UNMAP_LOAD_FAR: &str = r#"memory 17
func (i32, i64, i64, i64) -> (i64) {
block 0 (vas: i32, voff: i64, vlen: i64, vprobe: i64) {
  vr = call.cap 3 1 (i64, i64) -> (i64) vas (voff, vlen)
  v1 = call 1 (vprobe)
  return v1
  }
}
func (i64) -> (i64) {
block 0 (v0: i64) {
  vl = i64.load v0 offset=20000
  return vl
  }
}
"#;

/// Guest `(as, off, len, probe)`: `unmap` `[off, off+len)`, then call the **store** leaf at `probe`
/// (an 8-byte store — the straddle probe places its last byte on the unmapped page).
const UNMAP_STORE: &str = r#"memory 17
func (i32, i64, i64, i64) -> (i64) {
block 0 (vas: i32, voff: i64, vlen: i64, vprobe: i64) {
  vr = call.cap 3 1 (i64, i64) -> (i64) vas (voff, vlen)
  v1 = call 1 (vprobe)
  return v1
  }
}
func (i64) -> (i64) {
block 0 (v0: i64) {
  i64.store v0 v0
  vl = i64.load v0
  return vl
  }
}
"#;

/// Guest `(as, off, len, probe)`: store a marker at `probe`, `protect` `[off, off+len)` read-only,
/// then call the **load** leaf at `probe` — the load must still succeed on both tiers.
const PROTECT_LOAD: &str = r#"memory 17
func (i32, i64, i64, i64) -> (i64) {
block 0 (vas: i32, voff: i64, vlen: i64, vprobe: i64) {
  i64.store vprobe vprobe
  vp = i32.const 1
  vr = call.cap 3 2 (i64, i64, i32) -> (i64) vas (voff, vlen, vp)
  v1 = call 1 (vprobe)
  return v1
  }
}
func (i64) -> (i64) {
block 0 (v0: i64) {
  vl = i64.load v0
  return vl
  }
}
"#;

/// As [`PROTECT_LOAD`] but the leaf **stores** — a write to the `Ro` page traps on both tiers.
const PROTECT_STORE: &str = r#"memory 17
func (i32, i64, i64, i64) -> (i64) {
block 0 (vas: i32, voff: i64, vlen: i64, vprobe: i64) {
  vp = i32.const 1
  vr = call.cap 3 2 (i64, i64, i32) -> (i64) vas (voff, vlen, vp)
  v1 = call 1 (vprobe)
  return v1
  }
}
func (i64) -> (i64) {
block 0 (v0: i64) {
  i64.store v0 v0
  vl = i64.load v0
  return vl
  }
}
"#;

/// #1081 — bulk-memory straddle guests (paged per-page walk). `(as, off, len, probe)`: `unmap`
/// `[off, off+len)`, then the leaf **`mem.fill`s** `[probe, probe+16)` — a write span the harness places
/// straddling from the page before into the unmapped page, so the per-page walk must trap on both tiers.
const UNMAP_FILL: &str = r#"memory 17
func (i32, i64, i64, i64) -> (i64) {
block 0 (vas: i32, voff: i64, vlen: i64, vprobe: i64) {
  vr = call.cap 3 1 (i64, i64) -> (i64) vas (voff, vlen)
  v1 = call 1 (vprobe)
  return v1
  }
}
func (i64) -> (i64) {
block 0 (v0: i64) {
  vval = i32.const 0
  vn = i64.const 16
  mem.fill v0 vval vn
  return v0
  }
}
"#;

/// `(as, off, len, probe)`: `protect` `[off, off+len)` read-only, then the leaf **`mem.fill`s**
/// `[probe, probe+16)` — a write straddling into the `Ro` page must trap on both tiers.
const PROTECT_FILL: &str = r#"memory 17
func (i32, i64, i64, i64) -> (i64) {
block 0 (vas: i32, voff: i64, vlen: i64, vprobe: i64) {
  vp = i32.const 1
  vr = call.cap 3 2 (i64, i64, i32) -> (i64) vas (voff, vlen, vp)
  v1 = call 1 (vprobe)
  return v1
  }
}
func (i64) -> (i64) {
block 0 (v0: i64) {
  vval = i32.const 0
  vn = i64.const 16
  mem.fill v0 vval vn
  return v0
  }
}
"#;

/// `(as, off, len, probe)`: `unmap` `[off, off+len)`, then the leaf **`mem.copy`s** *from* the source
/// span `[probe, probe+16)` (straddling the unmapped page) to the plain-`Rw` dest `[17408, 17424)`
/// (above the #1094 NULL guard `[0, 16384)`) — the read side of the walk must trap on both tiers.
const UNMAP_COPY: &str = r#"memory 17
func (i32, i64, i64, i64) -> (i64) {
block 0 (vas: i32, voff: i64, vlen: i64, vprobe: i64) {
  vr = call.cap 3 1 (i64, i64) -> (i64) vas (voff, vlen)
  v1 = call 1 (vprobe)
  return v1
  }
}
func (i64) -> (i64) {
block 0 (v0: i64) {
  vdst = i64.const 17408
  vn = i64.const 16
  mem.copy vdst v0 vn
  return v0
  }
}
"#;

/// As [`UNMAP_COPY`] but `protect` (`Ro`): a **read** whose source straddles the `Ro` page must
/// **succeed** on both tiers — the walk admits a load of an `Ro` page (only `Unmapped` traps a read).
const PROTECT_COPY: &str = r#"memory 17
func (i32, i64, i64, i64) -> (i64) {
block 0 (vas: i32, voff: i64, vlen: i64, vprobe: i64) {
  vp = i32.const 1
  vr = call.cap 3 2 (i64, i64, i32) -> (i64) vas (voff, vlen, vp)
  v1 = call 1 (vprobe)
  return v1
  }
}
func (i64) -> (i64) {
block 0 (v0: i64) {
  vdst = i64.const 17408
  vn = i64.const 16
  mem.copy vdst v0 vn
  return v0
  }
}
"#;

#[derive(Debug, PartialEq, Clone)]
enum Outcome {
    Vals(Vec<i64>),
    Trap(TrapKind),
}
#[derive(Debug, PartialEq, Clone, Copy)]
enum TrapKind {
    MemoryFault,
    OutOfFuel,
    Other,
}

/// How the run is driven.
#[derive(Clone, Copy, PartialEq, Debug)]
enum Mode {
    /// Pure interpreter — the oracle.
    Interp,
    /// Paged tier-up with the full driver contract (table refreshed from the live map per call).
    PagedSynced,
    /// Paged tier-up with a defaults-only table (the guest's remaps never applied) — the pre-fix /
    /// broken-driver divergence pin.
    PagedUnsynced,
}

fn build(src: &str) -> temen_ir::Module {
    let m = temen_text::parse_module(src).expect("parse");
    temen_verify::verify_module(&m).expect("verify");
    m
}

fn shared_window(size: usize) -> (Arc<Region>, *mut u8, std::alloc::Layout) {
    let layout = std::alloc::Layout::from_size_align(size, 8).unwrap();
    // SAFETY: non-zero layout; `size` valid 8-aligned bytes owned here, used only as this window.
    let base = unsafe { std::alloc::alloc_zeroed(layout) };
    assert!(!base.is_null());
    // SAFETY: `base` is `size` valid 8-aligned bytes, exclusively this window's, freed only after.
    let back = Arc::new(unsafe { Region::shared(base, size as u64) });
    (back, base, layout)
}

// The driver-side table build is the engine-provided [`bytecode::build_pagestate_table`] — the
// per-emitted-call contract (table + the coverage to write to `"mapped"`), shared with the browser
// par flattening so no driver hand-rolls it.

/// Run the emitted `f{func}(win, env, probe)` under wasmi over a memory mirrored from the live
/// window, with the page-state `table` placed after the window and both driver globals written
/// (`"mapped"` = reserved, `"pagestate"` = the table's address). Copies emitted writes back.
///
/// SAFETY: `base` is the live window buffer, touched only while the run is paused (single-threaded).
fn run_emitted(
    wasm: &[u8],
    func: u32,
    argv: &[i64],
    base: *mut u8,
    win_size: usize,
    table: &[u8],
    cover: u64,
) -> Outcome {
    let engine = Engine::default();
    let module = WModule::new(&engine, wasm).expect("emitted wasm must validate");
    let mut store: Store<i32> = Store::new(&engine, 0);
    let table_base = WIN_BASE as usize + win_size;
    // The bytes past the table read `Rw`, so a check that indexes past it admits rather than meeting
    // the zero (`Unmapped`) of fresh memory: an off-by-one in the bound shows up as a divergence.
    const PAST_TABLE: usize = 64;
    let need = table_base + table.len() + PAST_TABLE;
    let pages = (need as u32).div_ceil(1 << 16) + 1;
    let memory = Memory::new(&mut store, MemoryType::new(pages, None)).unwrap();
    memory
        .write(&mut store, ENV_PTR as usize, &(FUEL as i64).to_le_bytes())
        .unwrap();
    // SAFETY: see fn doc.
    let live = unsafe { std::slice::from_raw_parts(base, win_size) };
    memory.write(&mut store, WIN_BASE as usize, live).unwrap();
    memory.write(&mut store, table_base, table).unwrap();
    let past_pte = (WIN_BASE | 3).to_le_bytes();
    let past_bytes: Vec<u8> = (0..PAST_TABLE / 4).flat_map(|_| past_pte).collect();
    memory
        .write(&mut store, table_base + table.len(), &past_bytes)
        .unwrap();

    let mut linker: Linker<i32> = Linker::new(&engine);
    linker.define("env", "memory", memory).unwrap();
    linker
        .func_wrap("env", "trap", |mut c: Caller<'_, i32>, code: i32| {
            *c.data_mut() = code;
        })
        .unwrap();
    linker
        .func_wrap::<_, ()>(
            "env",
            "call_interp",
            |_: Caller<'_, i32>, _f: i32, _a: i32| {
                unreachable!("no cross-tier call expected in these leaves");
            },
        )
        .unwrap();
    let instance = linker
        .instantiate(&mut store, &module)
        .unwrap()
        .start(&mut store)
        .unwrap();
    // The #750 driver contract: both globals written before the call.
    instance
        .get_global(&store, "mapped")
        .expect("paged module exports the live-mapped global")
        .set(&mut store, Val::I64(cover as i64))
        .unwrap();
    instance
        .get_global(&store, "pagestate")
        .expect("paged module exports the page-state base global")
        .set(&mut store, Val::I32(table_base as i32))
        .unwrap();
    let f = instance
        .get_func(&store, &format!("f{func}"))
        .unwrap_or_else(|| panic!("f{func} not exported"));

    let mut params = vec![Val::I32(WIN_BASE as i32), Val::I32(ENV_PTR as i32)];
    params.extend(argv.iter().map(|&a| Val::I64(a)));
    let mut results = vec![Val::I64(0)];

    let outcome = match f.call(&mut store, &params, &mut results) {
        Ok(()) => Outcome::Vals(
            results
                .iter()
                .map(|v| match v {
                    Val::I64(x) => *x,
                    Val::I32(x) => *x as i64,
                    _ => panic!("non-integer result"),
                })
                .collect(),
        ),
        Err(_) => {
            // #2126: the fault address the emitted guard left in the env cell (`-1`: none).
            let mut slot = [0u8; 8];
            memory
                .read(&store, ENV_PTR as usize + ENV_FAULT_OFF, &mut slot)
                .unwrap();
            let addr = i64::from_le_bytes(slot);
            LAST_FAULT.set((addr >= 0).then_some(addr as u64));
            Outcome::Trap(match *store.data() {
                TRAP_OUT_OF_FUEL => TrapKind::OutOfFuel,
                TRAP_MEMORY_FAULT => TrapKind::MemoryFault,
                _ => TrapKind::Other,
            })
        }
    };
    // SAFETY: see fn doc.
    let backs = unsafe { std::slice::from_raw_parts_mut(base, win_size) };
    let mut buf = vec![0u8; win_size];
    memory.read(&store, WIN_BASE as usize, &mut buf).unwrap();
    backs.copy_from_slice(&buf);
    outcome
}

/// A run's tier-up into `eligible`, emitted with the page check.
fn paged_tierup(eligible: Vec<bool>) -> TierUpConfig {
    TierUpConfig {
        root: ProgramEmit {
            eligible: Arc::from(eligible),
            page_checked: true,
            ..Default::default()
        },
        root_fallback: None,
        leaf: None,
        modules: None,
        linked: None,
    }
}

thread_local! {
    /// #2126 — the faulting address the emitted guard of this thread's last [`run_emitted`] that
    /// trapped left in the env cell.
    static LAST_FAULT: std::cell::Cell<Option<u64>> = const { std::cell::Cell::new(None) };
}

/// Drive `guest(as, off, len, probe)` in `mode`, servicing tier-ups on emitted wasm with the
/// page-check driver contract. Returns the outcome and how many tier-ups ran.
fn run_guest(guest_src: &str, off: u64, len: u64, probe: i64, mode: Mode) -> (Outcome, u32) {
    let m = build(guest_src);
    let win_size = 1usize << WIN_LOG2;
    let (back, base, layout) = shared_window(win_size);
    let asl = temen_ir::handles::pack(0, 1);
    let args = [asl as i64, off as i64, len as i64, probe];
    let (wasm, tierup) = if mode != Mode::Interp {
        let page_log2 = host_page_size().trailing_zeros() as u8;
        let (wasm, eligible) = compile_module_tierup_paged(&m, false, page_log2).expect("emit");
        assert_eq!(
            eligible,
            vec![false, true],
            "paged mode: the page-op entry stays interpreted, the pure leaf emits"
        );
        (wasm, paged_tierup(eligible))
    } else {
        (Vec::new(), TierUpConfig::default())
    };
    let mut cfg = RunConfig {
        external_region: Some(back),
        external_region_seed: true,
        reserved_size_log2: Some(WIN_LOG2),
        initial_grants: vec![InitialGrant {
            name: "memory".into(),
            kind: GrantKind::AddressSpace {
                base: 0,
                size: u64::MAX,
            },
        }],
        ..RunConfig::default()
    };
    cfg.limits.fuel = FUEL;
    let mut run = CoopPump::new_with_tierup(
        compile_bytecode(&m).expect("compile"),
        0,
        &args,
        cfg,
        tierup,
    )
    .expect("entry in range");
    let out = pump(&mut run, &wasm, base, win_size, mode);
    drop(run);
    // SAFETY: the run (and its `Mem` aliasing the region) is dropped; free the window buffer.
    unsafe { std::alloc::dealloc(base, layout) };
    out
}

/// Pump `run` to its end, servicing each tier-up on `wasm` over the live window at `base` with the
/// page-check driver contract `mode` names. Returns the outcome and how many tier-ups ran.
fn pump(
    run: &mut CoopPump,
    wasm: &[u8],
    base: *mut u8,
    win_size: usize,
    mode: Mode,
) -> (Outcome, u32) {
    let mut tierups = 0u32;
    let out = loop {
        match run.pump() {
            PumpStep::Done(o) => match o.exit {
                ContextExit::Returned(vals) => break Outcome::Vals(vals),
                ContextExit::Trapped(Trap::MemoryFault) => {
                    break Outcome::Trap(TrapKind::MemoryFault)
                }
                ContextExit::Trapped(Trap::OutOfFuel) => break Outcome::Trap(TrapKind::OutOfFuel),
                _ => break Outcome::Trap(TrapKind::Other),
            },
            PumpStep::TierUp {
                func, argv, mapped, ..
            } => {
                tierups += 1;
                let info = run.mem_map_info().expect("window");
                // #750: a page-checked run surfaces the RESERVED mask-domain size, never a decline
                // — the driver then narrows the global to its table coverage below.
                assert_eq!(mapped, info.2, "paged runs surface reserved");
                let backed = run.active_region().expect("a flat window").len();
                let (ptes, cover) = match mode {
                    Mode::PagedSynced => build_pte_table_from_info(&info, backed, WIN_BASE),
                    // The broken driver: region defaults only, the guest's remaps ignored.
                    Mode::PagedUnsynced => build_pte_table_from_info(
                        &(info.0, info.1, info.2, Vec::new()),
                        backed,
                        WIN_BASE,
                    ),
                    Mode::Interp => unreachable!("an interpreted run never tiers up"),
                };
                let table: Vec<u8> = ptes.iter().flat_map(|p| p.to_le_bytes()).collect();
                match run_emitted(wasm, func, &argv, base, win_size, &table, cover) {
                    Outcome::Vals(v) => run.deliver_tierup(&v),
                    Outcome::Trap(TrapKind::OutOfFuel) => run.deliver_tierup_trap(Trap::OutOfFuel),
                    Outcome::Trap(_) => run.deliver_tierup_trap(Trap::MemoryFault),
                }
            }
            // One task over one window, serviced only for tier-up.
            PumpStep::Paused
            | PumpStep::Idle { .. }
            | PumpStep::CapPark { .. }
            | PumpStep::Resume { .. }
            | PumpStep::JitInvoke { .. } => panic!("unexpected event on a one-task run"),
        }
    };
    (out, tierups)
}

/// The managed page: the window's last page (`[win - page, win)`), on every host page size.
fn last_page() -> (u64, u64) {
    let page = host_page_size();
    ((1u64 << WIN_LOG2) - page, page)
}

#[test]
fn unmapped_load_traps_on_both_tiers() {
    let (off, len) = last_page();
    let probe = (off + 16) as i64; // inside the unmapped page
    let (want, _) = run_guest(UNMAP_LOAD, off, len, probe, Mode::Interp);
    assert_eq!(want, Outcome::Trap(TrapKind::MemoryFault), "oracle sanity");
    let (got, tierups) = run_guest(UNMAP_LOAD, off, len, probe, Mode::PagedSynced);
    assert_eq!(tierups, 1, "the leaf must actually tier up");
    assert_eq!(want, got, "paged tier diverged on an unmapped load");
}

#[test]
fn ro_load_succeeds_store_traps_on_both_tiers() {
    let (off, len) = last_page();
    let probe = (off + 16) as i64; // inside the now-Ro page; the marker was stored pre-protect
    let (want, _) = run_guest(PROTECT_LOAD, off, len, probe, Mode::Interp);
    assert_eq!(
        want,
        Outcome::Vals(vec![probe]),
        "oracle sanity: Ro load reads the marker"
    );
    let (got, tierups) = run_guest(PROTECT_LOAD, off, len, probe, Mode::PagedSynced);
    assert_eq!(tierups, 1);
    assert_eq!(want, got, "paged tier diverged on an Ro load");

    let (want, _) = run_guest(PROTECT_STORE, off, len, probe, Mode::Interp);
    assert_eq!(
        want,
        Outcome::Trap(TrapKind::MemoryFault),
        "oracle sanity: Ro store faults"
    );
    let (got, tierups) = run_guest(PROTECT_STORE, off, len, probe, Mode::PagedSynced);
    assert_eq!(tierups, 1);
    assert_eq!(want, got, "paged tier diverged on an Ro store");
}

#[test]
fn straddling_store_traps_at_the_page_edge() {
    // The width>1 second consultation: an 8-byte store whose LAST byte lands on the unmapped page
    // ([off-4, off+4)) — a first-page-only check would admit it; the oracle walks both pages.
    let (off, len) = last_page();
    let straddle = (off - 4) as i64;
    let (want, _) = run_guest(UNMAP_STORE, off, len, straddle, Mode::Interp);
    assert_eq!(want, Outcome::Trap(TrapKind::MemoryFault), "oracle sanity");
    let (got, tierups) = run_guest(UNMAP_STORE, off, len, straddle, Mode::PagedSynced);
    assert_eq!(tierups, 1);
    assert_eq!(want, got, "paged tier diverged on a page-edge straddle");

    // Control: the same store fully inside the Rw neighbor ([off-8, off)) round-trips on both.
    let inside = (off - 8) as i64;
    let (want, _) = run_guest(UNMAP_STORE, off, len, inside, Mode::Interp);
    assert_eq!(want, Outcome::Vals(vec![inside]), "oracle sanity");
    let (got, tierups) = run_guest(UNMAP_STORE, off, len, inside, Mode::PagedSynced);
    assert_eq!(tierups, 1);
    assert_eq!(want, got, "paged tier diverged just inside the edge");
}

#[test]
fn paged_bulk_fill_straddling_unmapped_traps_on_both_tiers() {
    // #1081: the paged per-page walk for bulk memory. A `mem.fill [off-8, off+8)` straddles from the
    // Rw neighbor into the unmapped last page — a first-page-only check would admit the write; the walk
    // (like the oracle's `check_prot_span`) traps on the unmapped page. Both tiers must trap.
    let (off, len) = last_page();
    let straddle = (off - 8) as i64;
    let (want, _) = run_guest(UNMAP_FILL, off, len, straddle, Mode::Interp);
    assert_eq!(
        want,
        Outcome::Trap(TrapKind::MemoryFault),
        "oracle sanity: a fill straddling the unmapped page faults"
    );
    let (got, tierups) = run_guest(UNMAP_FILL, off, len, straddle, Mode::PagedSynced);
    assert_eq!(
        tierups, 1,
        "the bulk-mem leaf must tier up (no longer excluded from the paged subset)"
    );
    assert_eq!(
        want, got,
        "paged bulk walk diverged on a fill straddling an unmapped page"
    );

    // Control: the same fill fully inside the Rw neighbor round-trips on both tiers (no over-trap).
    let inside = (off - 64) as i64;
    let (want, _) = run_guest(UNMAP_FILL, off, len, inside, Mode::Interp);
    assert_eq!(
        want,
        Outcome::Vals(vec![inside]),
        "oracle sanity: an in-Rw fill succeeds"
    );
    let (got, _) = run_guest(UNMAP_FILL, off, len, inside, Mode::PagedSynced);
    assert_eq!(want, got, "paged bulk walk over-trapped an in-Rw fill");
}

#[test]
fn paged_bulk_fill_straddling_ro_traps_on_both_tiers() {
    // A write straddling into an `Ro` page faults on both tiers (a store admits only `Rw`).
    let (off, len) = last_page();
    let straddle = (off - 8) as i64;
    let (want, _) = run_guest(PROTECT_FILL, off, len, straddle, Mode::Interp);
    assert_eq!(
        want,
        Outcome::Trap(TrapKind::MemoryFault),
        "oracle sanity: a fill straddling an Ro page faults"
    );
    let (got, tierups) = run_guest(PROTECT_FILL, off, len, straddle, Mode::PagedSynced);
    assert_eq!(tierups, 1);
    assert_eq!(
        want, got,
        "paged bulk walk diverged on a fill straddling an Ro page"
    );
}

#[test]
fn paged_bulk_copy_read_ro_succeeds_unmapped_traps() {
    // The read side of the walk: a `mem.copy` whose SOURCE straddles the managed page. A load of an
    // `Ro` page is fine (succeeds on both tiers — the walk must NOT over-trap reads); a load of an
    // `Unmapped` page faults on both. This pins that the walk distinguishes read from write.
    let (off, len) = last_page();
    let straddle = (off - 8) as i64;
    let (want, _) = run_guest(PROTECT_COPY, off, len, straddle, Mode::Interp);
    assert_eq!(
        want,
        Outcome::Vals(vec![straddle]),
        "oracle sanity: a read whose source straddles an Ro page succeeds"
    );
    let (got, tierups) = run_guest(PROTECT_COPY, off, len, straddle, Mode::PagedSynced);
    assert_eq!(tierups, 1);
    assert_eq!(
        want, got,
        "paged bulk walk over-trapped a read straddling an Ro page"
    );

    let (off, len) = last_page();
    let straddle = (off - 8) as i64;
    let (want, _) = run_guest(UNMAP_COPY, off, len, straddle, Mode::Interp);
    assert_eq!(
        want,
        Outcome::Trap(TrapKind::MemoryFault),
        "oracle sanity: a read whose source straddles an unmapped page faults"
    );
    let (got, tierups) = run_guest(UNMAP_COPY, off, len, straddle, Mode::PagedSynced);
    assert_eq!(tierups, 1);
    assert_eq!(
        want, got,
        "paged bulk walk diverged on a read straddling an unmapped page"
    );
}

#[test]
fn unsynced_table_diverges() {
    // The negative pin: a driver that never applies the guest's remaps (defaults-only table)
    // admits the unmapped load the interpreter faults on. This divergence is why the per-call
    // table refresh is the contract, exactly like #717's unsynced-global pin.
    let (off, len) = last_page();
    let probe = (off + 16) as i64;
    let (got, tierups) = run_guest(UNMAP_LOAD, off, len, probe, Mode::PagedUnsynced);
    assert_eq!(tierups, 1);
    assert_eq!(
        got,
        Outcome::Vals(vec![0]),
        "an unsynced table admits the unmapped load (reads the zeroed mirror) — the divergence"
    );
}

/// #2105: under the page check the NULL guard is the table's. Its pages are `Unmapped` in the page
/// map the driver builds the table from, so the paged emit carries no guard compare of its own. A
/// NULL load and a NULL store trap on both tiers through the synced table; a defaults-only table,
/// which leaves the guard out, admits the load, since nothing else stands behind the table.
#[test]
fn the_null_guard_is_the_page_tables() {
    let (off, len) = last_page();
    for guest in [UNMAP_LOAD, UNMAP_STORE] {
        let (want, _) = run_guest(guest, off, len, 8, Mode::Interp);
        assert_eq!(
            want,
            Outcome::Trap(TrapKind::MemoryFault),
            "the oracle seeds the guard"
        );
        let (got, tierups) = run_guest(guest, off, len, 8, Mode::PagedSynced);
        assert_eq!(tierups, 1, "the leaf must actually tier up");
        assert_eq!(want, got, "paged tier diverged on a NULL access");
    }
    let (got, _) = run_guest(UNMAP_LOAD, off, len, 8, Mode::PagedUnsynced);
    assert_eq!(
        got,
        Outcome::Vals(vec![0]),
        "a table without the guard admits a NULL load: no compare stands behind the table"
    );
}

/// Both tiers agree on `guest(off, len, probe)`, and the oracle gives `want`.
fn agree(guest: &str, off: u64, len: u64, probe: i64, want: Outcome) {
    let (oracle, _) = run_guest(guest, off, len, probe, Mode::Interp);
    assert_eq!(oracle, want, "oracle sanity at probe {probe:#x}");
    let (got, tierups) = run_guest(guest, off, len, probe, Mode::PagedSynced);
    assert_eq!(tierups, 1, "the leaf must actually tier up");
    assert_eq!(got, want, "paged tier diverged at probe {probe:#x}");
}

/// #2117: the paged check consults the last byte's page first and the first byte's only when the
/// access crosses into it. An 8-byte load whose *first* bytes are on an unmapped page and whose last
/// are on the `Rw` page after it is that second consultation; the opposite straddle is
/// [`straddling_store_traps_at_the_page_edge`].
#[test]
fn a_straddle_starting_on_an_unmapped_page_traps() {
    let page = host_page_size();
    let win = 1u64 << WIN_LOG2;
    let (off, len) = (win - 2 * page, page); // the second-to-last page; the last stays Rw
    let fault = Outcome::Trap(TrapKind::MemoryFault);
    agree(UNMAP_LOAD, off, len, (off + page - 4) as i64, fault.clone());
    agree(UNMAP_LOAD, off, len, (off - 4) as i64, fault); // the other way across
    agree(
        UNMAP_LOAD,
        off,
        len,
        (off + page) as i64,
        Outcome::Vals(vec![0]),
    ); // just past it
}

/// #2117: the bound is the page-state table's coverage, which the driver writes to `"mapped"`, and
/// one compare of the access's last byte against it is the whole bounds check. The window's last 8
/// bytes load on both tiers; an access reaching one byte past the window faults on both.
#[test]
fn the_window_end_bounds_the_check() {
    let page = host_page_size();
    let win = 1u64 << WIN_LOG2;
    let (off, len) = (32768, page); // a page well clear of the window's end
    agree(
        UNMAP_LOAD,
        off,
        len,
        (win - 8) as i64,
        Outcome::Vals(vec![0]),
    );
    for probe in [win - 7, win - 1, win, win + page] {
        agree(
            UNMAP_LOAD,
            off,
            len,
            probe as i64,
            Outcome::Trap(TrapKind::MemoryFault),
        );
    }
}

/// #2117: an access whose address wraps past `2^64` faults on both tiers. With a small offset the
/// wrapped last byte lands in the NULL guard, whose pages the table holds `Unmapped`; with an offset
/// past the guard it lands on an ordinary page, and only the explicit overflow compare stops it.
#[test]
fn wrapping_addresses_trap_on_both_tiers() {
    let (off, len) = last_page();
    let fault = Outcome::Trap(TrapKind::MemoryFault);
    for probe in [-1i64, -4, -7, -8, -16] {
        agree(UNMAP_LOAD, off, len, probe, fault.clone());
    }
    // `probe + 20000` wraps to 19000: `Rw`, inside the window, past the guard.
    agree(UNMAP_LOAD_FAR, off, len, -1000, fault.clone());
    agree(UNMAP_LOAD_FAR, off, len, -20000, fault); // wraps to exactly 0
    agree(UNMAP_LOAD_FAR, off, len, 0, Outcome::Vals(vec![0])); // the control: 20000 itself
}

#[test]
fn every_check_in_a_function_shares_one_memory_fault_trap() {
    // #2134: a check branches to the function's fault block instead of carrying its own
    // `env.trap(MemoryFault)` call, so the function makes that call once, however many it checks.
    let m = build(
        r#"memory 17
func (i64) -> (i64) {
block 0 (v0: i64) {
  va = i64.load v0
  vb = i64.load v0 offset=12
  vc = i64.add va vb
  i64.store v0 vc
  return vc
  }
}
"#,
    );
    // i32.const MemoryFault; call env.trap; unreachable
    let trap_call = [0x41, TRAP_MEMORY_FAULT as u8, 0x10, 0x00, 0x00];
    for (mode, wasm) in [
        ("unpaged", compile_module_tierup(&m, false).expect("emit").0),
        (
            "paged",
            compile_module_tierup_paged(&m, false, 12).expect("emit").0,
        ),
    ] {
        let calls = wasm
            .windows(trap_call.len())
            .filter(|w| *w == trap_call)
            .count();
        // 1 shared fault block in f0 + 1 in each of the 4 module-internal SoftMMU helpers.
        assert_eq!(
            calls, 5,
            "{mode}: f0 shares one MemoryFault trap call (plus 4 shared SoftMMU helpers)"
        );
    }
}

#[test]
fn unified_softmmu_always_exports_pagestate() {
    // #3446: SoftMMU is the single unified lowering — every emitted module exports `"pagestate"`
    // and keeps pure leaves eligible even when a sibling function calls `vm_unmap`/`vm_protect`.
    let m = build(UNMAP_LOAD);
    let (_, eligible) = compile_module_tierup(&m, false).expect("softmmu emit");
    assert_eq!(
        eligible,
        vec![false, true],
        "unified SoftMMU keeps the pure leaf eligible on a page-op module"
    );

    let plain = build(
        r#"memory 16
func (i64) -> (i64) {
block 0 (v0: i64) {
  vl = i64.load v0
  return vl
  }
}
"#,
    );
    let (wasm, eligible) = compile_module_tierup(&plain, false).expect("softmmu emit");
    assert_eq!(eligible, vec![true]);
    let engine = Engine::default();
    let module = WModule::new(&engine, &wasm).expect("validates");
    let mut store: Store<i32> = Store::new(&engine, 0);
    let memory = Memory::new(&mut store, MemoryType::new(2, None)).unwrap();
    let mut linker: Linker<i32> = Linker::new(&engine);
    linker.define("env", "memory", memory).unwrap();
    linker
        .func_wrap("env", "trap", |_: Caller<'_, i32>, _c: i32| {})
        .unwrap();
    linker
        .func_wrap::<_, ()>(
            "env",
            "call_interp",
            |_: Caller<'_, i32>, _f: i32, _a: i32| {},
        )
        .unwrap();
    let instance = linker
        .instantiate(&mut store, &module)
        .unwrap()
        .start(&mut store)
        .unwrap();
    assert!(
        instance.get_global(&store, "pagestate").is_some(),
        "unified SoftMMU always exports the pagestate global"
    );
    assert!(instance.get_global(&store, "mapped").is_some());
}

#[test]
fn b2_paged_composes_the_shared_table_import_with_the_pagestate_global() {
    // #1009 pump shape: a rodata-bearing guest whose dispatch leaf `call.dyn`s. The composed
    // entry must emit a module that BOTH imports the B2 shared table (so indirect dispatch routes
    // through the host-populated table) AND exports the `"pagestate"` global (so the paged driver can
    // point the emitted page check at the live table) — the two features are orthogonal.
    let m = build(
        r#"memory 17
data ro 16384 "readonlybytes"
func (i64) -> (i64) {
block 0 (v0: i64) {
  vs = i32.wrap_i64 v0
  vr = call.dyn (i64) -> (i64) vs (v0)
  return vr
  }
}
func (i64) -> (i64) {
block 0 (v0: i64) {
  vl = i64.load v0
  return vl
  }
}
"#,
    );
    assert!(m.data.iter().any(|d| d.readonly), "guest carries rodata");
    let (wasm, emit) = compile_module_tierup_b2_paged(&m, false, 10, 16, BounceHost::default())
        .expect("emit b2+paged");
    assert!(emit.iter().any(|&e| e), "some function tiers up");

    let engine = Engine::default();
    let module = WModule::new(&engine, &wasm[..]).expect("b2+paged wasm must validate");
    assert!(
        module
            .imports()
            .any(|i| i.module() == "env" && i.name() == "__indirect_function_table"),
        "B2 mode imports the shared reserved table"
    );
    assert!(
        module.exports().any(|e| e.name() == "pagestate"),
        "paged mode exports the page-state base global"
    );
    assert!(
        module.exports().any(|e| e.name() == "mapped"),
        "the live-mapped bound global is present"
    );
}

/// The reactor guest: func 0 `_start(as, off, len)` unmaps `[off, off+len)` at open; func 1
/// `tick(probe)` calls the load leaf (func 2) — the frame's tier-up. The reactor shape of the
/// paged driver seam: a frame is a pump run over the reactor's live window
/// ([`bytecode::Reactor::coop_call`]).
const REACTOR_UNMAP: &str = r#"memory 17
func (i32, i64, i64) -> () {
block 0 (vas: i32, voff: i64, vlen: i64) {
  vr = call.cap 3 1 (i64, i64) -> (i64) vas (voff, vlen)
  return
  }
}
func (i64) -> (i64) {
block 0 (vp: i64) {
  v1 = call 2 (vp)
  return v1
  }
}
func (i64) -> (i64) {
block 0 (v0: i64) {
  vl = i64.load v0
  return vl
  }
}
"#;

/// Drive one `tick(probe)` frame on the reactor: `_start` unmaps the window's last page at open,
/// then the frame runs over the live window. Paged, each tier-up builds the table from the run's
/// live page map ([`bytecode::build_pagestate_table`]) and runs the emitted leaf over the live
/// window with the coverage as the bound. Returns the frame's outcome and how many tier-ups ran.
fn reactor_frame(probe: i64, paged: bool) -> (Outcome, u32) {
    let m = build(REACTOR_UNMAP);
    let win_size = 1usize << WIN_LOG2;
    let (back, base, layout) = shared_window(win_size);
    let page = host_page_size();
    let (off, len) = ((1u64 << WIN_LOG2) - page, page);
    let mut cfg = RunConfig {
        external_region: Some(back),
        external_region_seed: true,
        reserved_size_log2: Some(WIN_LOG2),
        initial_grants: vec![InitialGrant {
            name: "memory".into(),
            kind: GrantKind::AddressSpace {
                base: 0,
                size: u64::MAX,
            },
        }],
        ..RunConfig::default()
    };
    cfg.limits.fuel = FUEL;
    let mut reactor =
        DomainSession::new(compile_bytecode(&m).expect("compile"), cfg).expect("supported");
    let asl = temen_ir::handles::pack(0, 1);
    let start = [asl as i64, off as i64, len as i64];
    let start_out = reactor.call_func(0, &start);
    assert!(
        matches!(start_out.exit, ContextExit::Returned(_)),
        "_start: {:?}",
        start_out.exit
    );
    let (wasm, tierup) = if paged {
        let (wasm, eligible) =
            compile_module_tierup_paged(&m, false, page.trailing_zeros() as u8).expect("emit");
        assert!(eligible[2], "the load leaf must be paged-eligible");
        (wasm, paged_tierup(eligible))
    } else {
        (Vec::new(), TierUpConfig::default())
    };
    let mut run = reactor
        .begin_pump(1, &[probe], tierup)
        .expect("the frame starts");
    let out = pump(&mut run, &wasm, base, win_size, Mode::PagedSynced);
    drop((run, reactor));
    // SAFETY: the run and the reactor (and the `Mem` aliasing the region) are dropped; free the
    // window buffer.
    unsafe { std::alloc::dealloc(base, layout) };
    out
}

#[test]
fn paged_reactor_frame_matches_interpreter() {
    let win = 1i64 << WIN_LOG2;
    let page = host_page_size() as i64;

    // Inside the unmapped last page: the oracle (unpaged reactor, interpreted leaf) faults, and
    // the paged reactor's emitted leaf must fault identically through the table.
    let probe_unmapped = win - page + 16;
    let (want, t0) = reactor_frame(probe_unmapped, false);
    assert_eq!(want, Outcome::Trap(TrapKind::MemoryFault), "oracle sanity");
    assert_eq!(t0, 0, "unpaged reactor never tiers up");
    let (got, t1) = reactor_frame(probe_unmapped, true);
    assert_eq!(t1, 1, "the leaf must tier up through the reactor seam");
    assert_eq!(got, want, "paged reactor diverged on the unmapped page");

    // Inside the mapped prefix, above the #1094 NULL guard `[0, 16384)`: both succeed (zeroed window ⇒ 0).
    let probe_ok = 16384 + 8;
    let (want, _) = reactor_frame(probe_ok, false);
    assert_eq!(want, Outcome::Vals(vec![0]), "oracle sanity");
    let (got, t2) = reactor_frame(probe_ok, true);
    assert_eq!(t2, 1);
    assert_eq!(got, want, "paged reactor diverged inside the prefix");
}

/// Guest `(as, off, len, probe)`: `unmap` `[off, off+len)`, then the leaf does an **aligned atomic
/// load** at `probe` — the `align=true` confine path, whose paged check is first-page-only (an
/// aligned access can never straddle; the second consultation is elided).
const UNMAP_ATOMIC_LOAD: &str = r#"memory 17
func (i32, i64, i64, i64) -> (i64) {
block 0 (vas: i32, voff: i64, vlen: i64, vprobe: i64) {
  vr = call.cap 3 1 (i64, i64) -> (i64) vas (voff, vlen)
  v1 = call 1 (vprobe)
  return v1
  }
}
func (i64) -> (i64) {
block 0 (v0: i64) {
  vl = i64.atomic.load v0
  return vl
  }
}
"#;

#[test]
fn aligned_atomic_load_traps_on_unmapped_page() {
    // The align=true paged path: the (single) first-page consultation must still fire — an
    // aligned atomic load of the unmapped page traps on both tiers, and inside the prefix it
    // round-trips. Pins that eliding the redundant second consultation removed nothing needed.
    let (off, len) = last_page();
    let probe = (off + 16) as i64; // 8-aligned, inside the unmapped page
    let (want, _) = run_guest(UNMAP_ATOMIC_LOAD, off, len, probe, Mode::Interp);
    assert_eq!(want, Outcome::Trap(TrapKind::MemoryFault), "oracle sanity");
    let (got, tierups) = run_guest(UNMAP_ATOMIC_LOAD, off, len, probe, Mode::PagedSynced);
    assert_eq!(tierups, 1);
    assert_eq!(want, got, "paged tier diverged on an aligned atomic load");

    let inside = 16384 + 8; // aligned, inside the mapped prefix (above the #1094 NULL guard)
    let (want, _) = run_guest(UNMAP_ATOMIC_LOAD, off, len, inside, Mode::Interp);
    assert_eq!(want, Outcome::Vals(vec![0]), "oracle sanity");
    let (got, tierups) = run_guest(UNMAP_ATOMIC_LOAD, off, len, inside, Mode::PagedSynced);
    assert_eq!(tierups, 1);
    assert_eq!(
        want, got,
        "paged tier diverged on an in-prefix aligned atomic load"
    );
}

/// #2126 — a `MemoryFault` in page-checked emitted code reports the same faulting address as the
/// oracle: the access's first byte, for an unmapped load, a store to an `Ro` page, and a store whose
/// last byte straddles onto an unmapped page (the page that faults is not the one the address names).
#[test]
fn paged_faults_report_the_oracles_address() {
    for (src, delta) in [(UNMAP_LOAD, 16i64), (PROTECT_STORE, 16), (UNMAP_STORE, -4)] {
        let (off, len) = last_page();
        let probe = off as i64 + delta;
        let fault = |mode| {
            LAST_FAULT.set(None);
            let (out, _) = run_guest(src, off, len, probe, mode);
            assert_eq!(
                out,
                Outcome::Trap(TrapKind::MemoryFault),
                "{mode:?} at {probe:#x}"
            );
            LAST_FAULT.get()
        };
        let want = oracle_fault(src, off, len, probe);
        assert_eq!(want, Some(probe as u64), "oracle sanity at {probe:#x}");
        assert_eq!(
            fault(Mode::PagedSynced),
            want,
            "paged fault address at {probe:#x}"
        );
    }
}

/// The oracle's faulting address for `guest(as, off, len, probe)`: the interpreter run as a coop
/// session, whose `RunOutput::fault_addr` records it.
fn oracle_fault(guest_src: &str, off: u64, len: u64, probe: i64) -> Option<u64> {
    let m = build(guest_src);
    let asl = temen_ir::handles::pack(0, 1);
    let args = [asl as i64, off as i64, len as i64, probe];
    let mut cfg = RunConfig {
        initial_grants: vec![InitialGrant {
            name: "memory".into(),
            kind: GrantKind::AddressSpace {
                base: 0,
                size: u64::MAX,
            },
        }],
        ..RunConfig::default()
    };
    cfg.limits.fuel = FUEL;
    let mut run =
        CoopPump::new(compile_bytecode(&m).expect("compile"), 0, &args, cfg).expect("builds");
    match run.pump() {
        PumpStep::Done(out) => {
            assert_eq!(out.exit, ContextExit::Trapped(Trap::MemoryFault));
            out.fault_addr
        }
        _ => panic!("expected MemoryFault"),
    }
}

/// #2302 / #3446: under the unified SoftMMU lowering, both [`temen_wasm_jit::compile_jit`] and
/// [`temen_wasm_jit::compile_jit_page_checked`] enforce `data ro` page protections via `u32` PTEs,
/// so a module with a non-empty `readonly` data segment emits `WasmDriven` on both entries.
#[test]
fn softmmu_compile_jit_emits_readonly_data_segments() {
    let src = r#"memory 16
data ro 34816 "abcdefgh"
func () -> (i64) {
block 0 () {
  va = i64.const 34816
  vb = i64.const 42
  i64.store va vb
  vx = i64.load va
  return vx
  }
}
"#;
    let m = build(src);
    let default_art =
        temen_wasm_jit::compile_jit(&m, temen_wasm_jit::Shape::Batch { entry: 0 }, false)
            .expect("compile_jit succeeds");
    assert!(
        matches!(
            default_art.drive,
            temen_wasm_jit::DriveMode::WasmDriven { .. }
        ) && default_art.emitted == vec![true],
        "SoftMMU compile_jit must emit readonly-data module, got {:?} emitted={:?}",
        default_art.drive,
        default_art.emitted
    );
    let page_log2 = host_page_size().trailing_zeros() as u8;
    let paged = temen_wasm_jit::compile_jit_page_checked(
        &m,
        temen_wasm_jit::Shape::Batch { entry: 0 },
        false,
        page_log2,
    )
    .expect("compile_jit_page_checked succeeds");
    assert!(
        matches!(paged.drive, temen_wasm_jit::DriveMode::WasmDriven { .. }),
        "page-checked compile_jit must emit readonly-data module, got {:?}",
        paged.drive
    );
}
