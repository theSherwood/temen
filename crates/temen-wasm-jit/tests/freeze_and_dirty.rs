//! Cooperative wasm-JIT freeze preemption, multi-frame `FrameSnap` unwind, 3-way cross-engine
//! freeze/thaw parity (`Cranelift -> WasmJit -> Cranelift & Bytecode`), and SoftMMU dirty-page
//! tracking (`#3547`).

use std::sync::{
    atomic::{AtomicBool, Ordering},
    Arc, Mutex,
};
use temen_kernel::{CapOutcome, ContextExit, ContextId, DomainControl, DomainId};
use temen_mem::host_page_size;
use temen_runtime::{
    compile_bytecode, compile_cranelift,
    driver::{CoopPump, PumpStep},
    mem::{BytecodeMem, SOFTMMU_PTE_DIRTY},
    module_digest, run, thaw,
    tierup::{Hotness, ProgramEmit, TierUpConfig},
    CapHandler, GuestMem, RunConfig,
};
use temen_snapshot::runtime::{decode_runtime_artifact, FrameSnap, FrameVal};
use temen_wasm_jit::{
    compile_module_freezable, compile_module_tierup_b2_paged, BounceHost, RawCapturedFrame,
    RawCapturedVal, ENV_CELL_BYTES, ENV_FREEZE_CUR_OFF, ENV_FREEZE_END_OFF, ENV_FREEZE_STATE_OFF,
    FREEZE_STATE_NONE, FREEZE_STATE_OVERFLOW, FREEZE_STATE_UNWINDING, TRAP_MEMORY_FAULT,
    TRAP_OUT_OF_FUEL, TRAP_SPILL_OVERFLOW,
};
use wasmi::{
    core::ValType, Caller, Engine as WEngine, Linker, Memory, MemoryType, Module as WModule, Store,
    Val,
};

const WIN_BASE: u32 = 0x4_0000;
const ENV_PTR: u32 = 0x1000;
const FREEZE_BUF_PTR: u32 = 0x1_0000;
const FREEZE_BUF_BYTES: u32 = 0x1_0000; // 64 KiB
const PTE_PTR: u32 = 0x2_0000;

fn parse_verified(src: &str) -> temen_ir::Module {
    let m = temen_text::parse_module(src).unwrap_or_else(|e| panic!("parse failed: {e:?}"));
    temen_verify::verify_module(&m).unwrap_or_else(|e| panic!("verify failed: {e:?}"));
    m
}

fn raw_to_frame_snaps(raw: Vec<RawCapturedFrame>) -> Vec<FrameSnap> {
    raw.into_iter()
        .map(|rf| FrameSnap {
            unit_id: rf.unit_id,
            func: rf.func,
            block: rf.block,
            inst: rf.inst,
            invoke_flags: 0,
            values: rf
                .values
                .into_iter()
                .map(|(reg, v)| {
                    let fv = match v {
                        RawCapturedVal::I32(x) | RawCapturedVal::Cap(x) => FrameVal::I32(x),
                        RawCapturedVal::I64(x) => FrameVal::I64(x),
                        RawCapturedVal::Ref(x) => FrameVal::I64(x as i64),
                        RawCapturedVal::F32(b) => FrameVal::F32(b),
                        RawCapturedVal::F64(b) => FrameVal::F64(b),
                        RawCapturedVal::V128(b) => FrameVal::V128(b),
                    };
                    (reg, fv)
                })
                .collect(),
        })
        .collect()
}

/// Multi-frame cooperative unwind (`f0 -> f1 -> f2` back-edge loop):
/// triggers freeze after a small fuel slice, verifies all 3 frames are captured in canonical
/// `[f0, f1, f2]` bottom-to-top order with live SSA values, and verifies buffer-overflow fails
/// closed (`FREEZE_STATE_OVERFLOW` + `TRAP_SPILL_OVERFLOW`).
#[test]
fn multi_frame_cooperative_unwind_and_overflow_fail_closed() {
    let src = r#"memory 16
func (i64) -> (i64) {
block 0 (n: i64) {
  tag = i64.const 1000
  r = call 1 (n, tag)
  out = i64.add r tag
  return out
}
}
func (i64, i64) -> (i64) {
block 0 (n: i64, bonus: i64) {
  half = i64.const 7
  r = call 2 (n)
  s = i64.add r bonus
  t = i64.add s half
  return t
}
}
func (i64) -> (i64) {
block 0 (limit: i64) {
  z = i64.const 0
  br 1 (z, z)
}
block 1 (i: i64, acc: i64) {
  done = i64.ge_s i limit
  br_if done 2(acc) 3(i, acc)
}
block 2 (res: i64) {
  return res
}
block 3 (bi: i64, bacc: i64) {
  one = i64.const 1
  ni = i64.add bi one
  nacc = i64.add bacc ni
  br 1(ni, nacc)
}
}
"#;
    let m = parse_verified(src);
    let wasm = compile_module_freezable(&m, false).expect("compile_module_freezable");

    #[derive(Default)]
    struct Host {
        mem: Option<Memory>,
        arm_buf_bytes: u32,
        last_trap: Option<i32>,
    }

    let run_with_buf = |buf_bytes: u32| -> (Result<i64, wasmi::Error>, i32, Option<i32>, Vec<u8>) {
        let eng = WEngine::default();
        let wmod = WModule::new(&eng, &wasm).expect("wasmi module");
        let mut store = Store::new(
            &eng,
            Host {
                mem: None,
                arm_buf_bytes: buf_bytes,
                last_trap: None,
            },
        );
        let mem = Memory::new(&mut store, MemoryType::new(16, None)).expect("mem");
        store.data_mut().mem = Some(mem);
        let mut linker = Linker::new(&eng);
        linker.define("env", "memory", mem).unwrap();
        linker
            .func_wrap("env", "trap", |mut caller: Caller<'_, Host>, code: i32| {
                caller.data_mut().last_trap = Some(code);
                if code == TRAP_OUT_OF_FUEL {
                    let mem = caller.data().mem.unwrap();
                    let buf_bytes = caller.data().arm_buf_bytes;
                    let data = mem.data_mut(&mut caller);
                    let base = ENV_PTR as usize;
                    data[base + ENV_FREEZE_STATE_OFF..base + ENV_FREEZE_STATE_OFF + 4]
                        .copy_from_slice(&FREEZE_STATE_UNWINDING.to_le_bytes());
                    data[base + ENV_FREEZE_CUR_OFF..base + ENV_FREEZE_CUR_OFF + 4]
                        .copy_from_slice(&FREEZE_BUF_PTR.to_le_bytes());
                    data[base + ENV_FREEZE_END_OFF..base + ENV_FREEZE_END_OFF + 4]
                        .copy_from_slice(&(FREEZE_BUF_PTR + buf_bytes).to_le_bytes());
                }
            })
            .unwrap();
        linker
            .func_wrap(
                "env",
                "call_interp",
                |_c: Caller<'_, Host>, _t: i32, _a: i32| {},
            )
            .unwrap();

        let inst = linker
            .instantiate(&mut store, &wmod)
            .expect("instantiate")
            .start(&mut store)
            .expect("start");
        if let Some(g) = inst.get_global(&store, "fuel") {
            g.set(&mut store, Val::I64(25)).unwrap();
        }
        if let Some(g) = inst.get_global(&store, "mapped") {
            g.set(&mut store, Val::I64(1 << 16)).unwrap();
        }
        let f0 = inst
            .get_typed_func::<(i32, i32, i64), i64>(&store, "f0")
            .expect("f0");
        let res = f0.call(&mut store, (WIN_BASE as i32, ENV_PTR as i32, 100));
        let data = mem.data(&store);
        let base = ENV_PTR as usize;
        let state = i32::from_le_bytes(
            data[base + ENV_FREEZE_STATE_OFF..base + ENV_FREEZE_STATE_OFF + 4]
                .try_into()
                .unwrap(),
        );
        let cur = u32::from_le_bytes(
            data[base + ENV_FREEZE_CUR_OFF..base + ENV_FREEZE_CUR_OFF + 4]
                .try_into()
                .unwrap(),
        );
        let captured = if state == FREEZE_STATE_UNWINDING && cur > FREEZE_BUF_PTR {
            data[FREEZE_BUF_PTR as usize..cur as usize].to_vec()
        } else {
            Vec::new()
        };
        (res, state, store.data().last_trap, captured)
    };

    // Normal 64 KiB capture buffer: must return cleanly (dummy 0) with all 3 frames captured.
    let (res, state, _last_trap, bytes) = run_with_buf(FREEZE_BUF_BYTES);
    assert!(
        res.is_ok(),
        "cooperative unwind should return cleanly, got {res:?}"
    );
    assert_eq!(state, FREEZE_STATE_UNWINDING);
    let frames = temen_wasm_jit::decode_freeze_frames(&bytes).expect("decode_freeze_frames");
    assert_eq!(
        frames.len(),
        3,
        "expected 3 frames [f0, f1, f2], got {frames:#?}"
    );
    assert_eq!(frames[0].func, 0, "bottom frame must be f0");
    assert_eq!(frames[1].func, 1, "middle frame must be f1");
    assert_eq!(frames[2].func, 2, "top leaf frame must be f2");
    assert_eq!(
        frames[2].block, 1,
        "leaf loop should capture at block 1 header"
    );
    assert_eq!(frames[2].inst, 0, "leaf loop should capture at inst 0");
    assert!(
        !frames[2].values.is_empty(),
        "leaf loop must capture non-zero live SSA values (i, acc, limit)"
    );

    // Tiny 32-byte capture buffer: must fail closed with FREEZE_STATE_OVERFLOW + TRAP_SPILL_OVERFLOW.
    let (res_ovf, state_ovf, trap_ovf, _) = run_with_buf(32);
    assert!(res_ovf.is_err(), "overflow must trap fail-closed");
    assert_eq!(state_ovf, FREEZE_STATE_OVERFLOW);
    assert_eq!(trap_ovf, Some(TRAP_SPILL_OVERFLOW));
}

/// SoftMMU dirty-page tracking (`SOFTMMU_PTE_DIRTY == 4`):
/// verifies scalar store, unaligned cross-page split store, `memfill`, and `memcopy` set
/// `SOFTMMU_PTE_DIRTY` in the SoftMMU `u32` PTE table, while loads and faulted `PROT_RO` writes
/// NEVER set it, and `BytecodeMem::take_dirty_pages` merges and atomically clears the dirty bits.
#[test]
fn softmmu_dirty_tracking_stores_splits_bulk_and_ro_fault_isolation() {
    let page = host_page_size() as usize;
    let page_log2 = page.trailing_zeros() as u8;
    let win_log2 = page_log2 + 3; // 8 pages
    let win_bytes = 1usize << win_log2;

    let src = format!(
        r#"memory {win_log2}
func (i64, i64) -> (i64) {{
block 0 (addr: i64, val: i64) {{
  i64.store addr val
  z = i64.const 0
  return z
}}
}}
func (i64) -> (i64) {{
block 0 (addr: i64) {{
  v = i64.load addr
  return v
}}
}}
func (i64, i64, i64) -> (i64) {{
block 0 (dst: i64, byte: i64, len: i64) {{
  b32 = i32.wrap_i64 byte
  mem.fill dst b32 len
  z = i64.const 0
  return z
}}
}}
func (i64, i64, i64) -> (i64) {{
block 0 (dst: i64, src_p: i64, len: i64) {{
  mem.copy dst src_p len
  z = i64.const 0
  return z
}}
}}
"#
    );
    let m = parse_verified(&src);
    let host = BounceHost {
        freezable: true,
        ..BounceHost::default()
    };
    let (wasm, emitted) =
        compile_module_tierup_b2_paged(&m, false, 4, page_log2, host).expect("emit paged");
    assert!(emitted.iter().all(|&e| e), "all 4 functions should emit");

    let eng = WEngine::default();
    let wmod = WModule::new(&eng, &wasm).expect("wasmi module");
    let mut store = Store::new(&eng, Option::<i32>::None);
    let total_pages = ((WIN_BASE as usize + win_bytes) / 65536) + 4;
    let mem = Memory::new(&mut store, MemoryType::new(total_pages as u32, None)).unwrap();
    let table = wasmi::Table::new(
        &mut store,
        wasmi::TableType::new(ValType::FuncRef, 16, None),
        Val::FuncRef(wasmi::FuncRef::null()),
    )
    .unwrap();
    let mut linker = Linker::new(&eng);
    linker.define("env", "memory", mem).unwrap();
    linker
        .define("env", "__indirect_function_table", table)
        .unwrap();
    linker
        .func_wrap(
            "env",
            "trap",
            |mut caller: Caller<'_, Option<i32>>, code: i32| {
                *caller.data_mut() = Some(code);
            },
        )
        .unwrap();
    linker
        .func_wrap(
            "env",
            "call_interp",
            |_c: Caller<'_, Option<i32>>, _t: i32, _a: i32| {},
        )
        .unwrap();

    let inst = linker
        .instantiate(&mut store, &wmod)
        .expect("instantiate")
        .start(&mut store)
        .expect("start");
    inst.get_global(&store, "fuel")
        .unwrap()
        .set(&mut store, Val::I64(1_000_000))
        .unwrap();
    inst.get_global(&store, "mapped")
        .unwrap()
        .set(&mut store, Val::I64(win_bytes as i64))
        .unwrap();
    inst.get_global(&store, "pagestate")
        .unwrap()
        .set(&mut store, Val::I32(PTE_PTR as i32))
        .unwrap();

    // Build initial 8-page SoftMMU PTE table:
    // page 0 = unmapped (0), page 1 = RO (1), pages 2..8 = RW (3).
    let init_ptes = |store: &mut Store<Option<i32>>| {
        let data = mem.data_mut(store);
        for pg in 0..8usize {
            let pte: u32 = match pg {
                0 => 0,
                1 => 1, // PROT_RO
                _ => 3, // PROT_RW
            };
            let off = PTE_PTR as usize + pg * 4;
            data[off..off + 4].copy_from_slice(&pte.to_le_bytes());
        }
    };
    let read_pte = |store: &Store<Option<i32>>, pg: usize| -> u32 {
        let data = mem.data(store);
        let off = PTE_PTR as usize + pg * 4;
        u32::from_le_bytes(data[off..off + 4].try_into().unwrap())
    };
    init_ptes(&mut store);

    let f_store = inst
        .get_typed_func::<(i32, i32, i64, i64), i64>(&store, "f0")
        .unwrap();
    let f_load = inst
        .get_typed_func::<(i32, i32, i64), i64>(&store, "f1")
        .unwrap();
    let f_fill = inst
        .get_typed_func::<(i32, i32, i64, i64, i64), i64>(&store, "f2")
        .unwrap();
    let f_copy = inst
        .get_typed_func::<(i32, i32, i64, i64, i64), i64>(&store, "f3")
        .unwrap();

    // (a) Load on page 1 (RO) and page 2 (RW) must NOT set SOFTMMU_PTE_DIRTY.
    f_load
        .call(&mut store, (WIN_BASE as i32, ENV_PTR as i32, page as i64))
        .unwrap();
    f_load
        .call(
            &mut store,
            (WIN_BASE as i32, ENV_PTR as i32, (2 * page) as i64),
        )
        .unwrap();
    for pg in 0..8 {
        assert_eq!(
            read_pte(&store, pg) & SOFTMMU_PTE_DIRTY,
            0,
            "load must never dirty page {pg}"
        );
    }

    // (b) Store to PROT_RO page 1 must fault AND must NOT set SOFTMMU_PTE_DIRTY (#2677).
    *store.data_mut() = None;
    let ro_err = f_store.call(
        &mut store,
        (WIN_BASE as i32, ENV_PTR as i32, page as i64, 0x1234),
    );
    assert!(ro_err.is_err(), "store to RO page must trap");
    assert_eq!(*store.data(), Some(TRAP_MEMORY_FAULT));
    assert_eq!(
        read_pte(&store, 1) & SOFTMMU_PTE_DIRTY,
        0,
        "faulted store to RO page must NOT set dirty bit"
    );

    // (c) Aligned scalar store on page 2 sets dirty bit ONLY on page 2.
    f_store
        .call(
            &mut store,
            (
                WIN_BASE as i32,
                ENV_PTR as i32,
                (2 * page + 16) as i64,
                0xdeadbeef,
            ),
        )
        .unwrap();
    assert_ne!(read_pte(&store, 2) & SOFTMMU_PTE_DIRTY, 0);
    for pg in [0, 1, 3, 4, 5, 6, 7] {
        assert_eq!(read_pte(&store, pg) & SOFTMMU_PTE_DIRTY, 0);
    }

    // (d) Cross-page unaligned 8-byte split store straddling page 3 -> page 4 sets dirty on BOTH 3 & 4.
    init_ptes(&mut store);
    f_store
        .call(
            &mut store,
            (
                WIN_BASE as i32,
                ENV_PTR as i32,
                (4 * page - 4) as i64,
                0x1122334455667788,
            ),
        )
        .unwrap();
    assert_ne!(
        read_pte(&store, 3) & SOFTMMU_PTE_DIRTY,
        0,
        "split low page dirty"
    );
    assert_ne!(
        read_pte(&store, 4) & SOFTMMU_PTE_DIRTY,
        0,
        "split high page dirty"
    );
    for pg in [0, 1, 2, 5, 6, 7] {
        assert_eq!(read_pte(&store, pg) & SOFTMMU_PTE_DIRTY, 0);
    }

    // (e) memory.fill spanning page 4 + page 5 sets dirty on 4 & 5 only.
    init_ptes(&mut store);
    f_fill
        .call(
            &mut store,
            (
                WIN_BASE as i32,
                ENV_PTR as i32,
                (4 * page + 64) as i64,
                0xAB,
                (page + 128) as i64,
            ),
        )
        .unwrap();
    assert_ne!(
        read_pte(&store, 4) & SOFTMMU_PTE_DIRTY,
        0,
        "memfill page 4 dirty"
    );
    assert_ne!(
        read_pte(&store, 5) & SOFTMMU_PTE_DIRTY,
        0,
        "memfill page 5 dirty"
    );
    for pg in [0, 1, 2, 3, 6, 7] {
        assert_eq!(read_pte(&store, pg) & SOFTMMU_PTE_DIRTY, 0);
    }

    // (f) memory.copy from page 2 -> page 6..7 sets dirty on 6 & 7 (and NOT on source page 2).
    init_ptes(&mut store);
    f_copy
        .call(
            &mut store,
            (
                WIN_BASE as i32,
                ENV_PTR as i32,
                (6 * page + 32) as i64,
                (2 * page) as i64,
                (page + 64) as i64,
            ),
        )
        .unwrap();
    assert_eq!(
        read_pte(&store, 2) & SOFTMMU_PTE_DIRTY,
        0,
        "memcopy src must stay clean"
    );
    assert_ne!(
        read_pte(&store, 6) & SOFTMMU_PTE_DIRTY,
        0,
        "memcopy dst page 6 dirty"
    );
    assert_ne!(
        read_pte(&store, 7) & SOFTMMU_PTE_DIRTY,
        0,
        "memcopy dst page 7 dirty"
    );

    // (g) Verify BytecodeMem::take_dirty_pages merges SOFTMMU_PTE_DIRTY from live_pagestate()
    // and atomically clears the PTE dirty bits for the next DeltaArchive checkpoint.
    let bmem = BytecodeMem::new(win_log2, win_log2, &[]).expect("BytecodeMem::new");
    assert!(
        bmem.enable_dirty_tracking(),
        "enable_dirty_tracking must succeed"
    );
    bmem.clear_dirty_pages();
    let (pte_ptr, pte_len, _cover) = bmem.live_pagestate();
    assert!(pte_len >= 8 * 4);
    // Simulate SoftMMU emitted wasm ORing SOFTMMU_PTE_DIRTY into pages 3 and 6.
    unsafe {
        let ptes = pte_ptr as *mut u32;
        *ptes.add(3) |= SOFTMMU_PTE_DIRTY;
        *ptes.add(6) |= SOFTMMU_PTE_DIRTY;
    }
    let sub_pages = (page as u64 / 4096).max(1);
    let mut expected_dirty = Vec::new();
    for pg in [3u64, 6u64] {
        for s in 0..sub_pages {
            expected_dirty.push(pg * sub_pages + s);
        }
    }
    let dirty = bmem.take_dirty_pages();
    assert_eq!(
        dirty,
        Some(expected_dirty),
        "take_dirty_pages must merge SoftMMU dirty bits"
    );
    // Second call must be empty because take_dirty_pages clears SOFTMMU_PTE_DIRTY.
    assert_eq!(
        bmem.take_dirty_pages(),
        Some(Vec::new()),
        "SOFTMMU_PTE_DIRTY must be cleared after take_dirty_pages"
    );
}

/// 3. 3-way cross-engine freeze/thaw parity:
///    Freeze mid-loop on `Engine::Cranelift` -> thaw on `CoopPump::from_artifact` with
///    `wasm_freeze_unwind: true` + `wasmi` `WasmJit` driver -> verify `PumpStep::TierUp` fires
///    (non-vacuous proof that `#3343` decline is lifted!) -> trigger freeze mid-loop inside
///    `WasmJit` -> cooperative multi-frame unwind -> `deliver_tierup_freeze` -> capture canonical
///    `v61` artifact -> thaw on BOTH `Engine::Cranelift` AND `Engine::Bytecode` -> assert
///    bit-identical final return value and guest memory!
#[test]
fn three_way_cranelift_wasmjit_bytecode_freeze_thaw_parity() {
    // Guest: f0 calls cap 100 op 0 (used to trigger initial Cranelift freeze), then calls f1(120)
    // which calls f2(n) that loops 1..=n writing running checksums into linear memory and
    // accumulating a live SSA result across all 3 frames.
    let src = r#"memory 17
func () -> (i64) {
block 0 () {
  vh = i32.const 1
  _ = call.cap 100 0 () -> (i64) vh ()
  n = i64.const 120
  r = call 1 (n)
  base = i64.const 65536
  memv = i64.load base
  out = i64.add r memv
  return out
}
}
func (i64) -> (i64) {
block 0 (n: i64) {
  k = i64.const 37
  s = call 2 (n)
  out = i64.add s k
  return out
}
}
func (i64) -> (i64) {
block 0 (limit: i64) {
  z = i64.const 0
  br 1 (z, z)
}
block 1 (i: i64, acc: i64) {
  done = i64.ge_s i limit
  br_if done 2(acc) 3(i, acc)
}
block 2 (res: i64) {
  return res
}
block 3 (bi: i64, bacc: i64) {
  one = i64.const 1
  ni = i64.add bi one
  nacc = i64.add bacc ni
  base = i64.const 65536
  i64.store base nacc
  br 1(ni, nacc)
}
}
"#;
    let m = parse_verified(src);
    let digest = module_digest(&m);

    // Expected final result: sum(1..=120) = 7260; f1 returns 7260 + 37 = 7297;
    // mem[65536] = 7260; f0 returns 7297 + 7260 = 14557.
    let expected: i64 = 14557;

    struct FreezeOnFirstCap {
        fired: AtomicBool,
        ctl: Mutex<Option<DomainControl>>,
    }
    impl FreezeOnFirstCap {
        fn new(already_fired: bool) -> Arc<Self> {
            Arc::new(Self {
                fired: AtomicBool::new(already_fired),
                ctl: Mutex::new(None),
            })
        }
    }
    impl CapHandler for FreezeOnFirstCap {
        fn call(
            &self,
            _domain: DomainId,
            _ctx: ContextId,
            _handle: i32,
            _type_id: u32,
            _op: u32,
            _args: &[i64],
            _mem: Option<&dyn GuestMem>,
        ) -> CapOutcome {
            if !self.fired.swap(true, Ordering::AcqRel) {
                if let Some(ref ctl) = *self.ctl.lock().unwrap() {
                    ctl.trigger_freeze();
                }
            }
            CapOutcome::Ready(vec![0])
        }
    }

    // Step 1: Run on Engine::Cranelift and freeze at cap 100 op 0.
    let clif_cap = FreezeOnFirstCap::new(false);
    let clif_cap_cb = Arc::clone(&clif_cap);
    let clif_eng = compile_cranelift(&m).expect("compile_cranelift");
    let mut clif_cfg = RunConfig {
        durable_run: Some(true),
        module_digest: Some(digest),
        caps: clif_cap,
        on_domain_created: Some(Arc::new(move |_id, ctl| {
            *clif_cap_cb.ctl.lock().unwrap() = Some(ctl);
        })),
        ..RunConfig::default()
    };
    clif_cfg.limits.fuel = u64::MAX;
    let clif_out = run(clif_eng, 0, &[], clif_cfg);
    let clif_art_bytes = clif_out
        .snapshot
        .expect("Cranelift run must produce v61 freeze snapshot");
    let clif_art = decode_runtime_artifact(&clif_art_bytes).expect("decode Cranelift artifact");

    // Step 2: Thaw on CoopPump with wasm_freeze_unwind = true + wasmi WasmJit tier-up driver.
    let page_log2 = host_page_size().trailing_zeros() as u8;
    let host_opts = BounceHost {
        freezable: true,
        ..BounceHost::default()
    };
    let (wasm_bytes, emit_mask) =
        compile_module_tierup_b2_paged(&m, false, 4, page_log2, host_opts)
            .expect("emit freezable tierup module");
    assert!(
        emit_mask[1] && emit_mask[2],
        "f1 and f2 must emit for tierup"
    );

    let bc_eng = compile_bytecode(&m).expect("compile_bytecode");
    let win_size = 1usize << 17;
    let win_layout = std::alloc::Layout::from_size_align(win_size, 8).unwrap();
    // SAFETY: non-zero 8-aligned layout owned for the lifetime of `pump` and freed after `drop(pump)`.
    let win_ptr = unsafe { std::alloc::alloc_zeroed(win_layout) };
    assert!(!win_ptr.is_null());
    // SAFETY: `win_ptr` points to `win_size` exclusively-owned bytes valid until after `drop(pump)`.
    let back = Arc::new(unsafe { temen_mem::Region::shared(win_ptr, win_size as u64) });
    let mut coop_cfg = RunConfig {
        durable_run: Some(true),
        wasm_freeze_unwind: true,
        module_digest: Some(digest),
        caps: FreezeOnFirstCap::new(true),
        external_region: Some(back),
        external_region_seed: false,
        ..RunConfig::default()
    };
    coop_cfg.limits.fuel = u64::MAX;
    let tierup_cfg = TierUpConfig {
        root: ProgramEmit {
            eligible: Arc::from(emit_mask),
            page_checked: true,
            parks: false,
            hot: Hotness::default(),
        },
        root_fallback: None,
        leaf: None,
        modules: None,
        linked: None,
    };
    let mut pump = CoopPump::from_artifact(bc_eng, 0, &[], &clif_art, coop_cfg, tierup_cfg)
        .expect("CoopPump::from_artifact");

    // Pump until TierUp fires for f1 (non-vacuous proof that #3343 decline is lifted!).
    let mut tierup_hits = 0usize;
    let wasmjit_art_bytes: Vec<u8> = loop {
        match pump.pump_for(10_000) {
            PumpStep::Paused => continue,
            PumpStep::TierUp { func, argv, .. } => {
                tierup_hits += 1;
                assert_eq!(func, 1, "expected f1 to tier up onto WasmJit");
                // Execute f1(argv[0]) inside wasmi, armed with small fuel so it hits OUT_OF_FUEL
                // mid-loop inside f2 and cooperatively unwinds [f1, f2]!
                let weng = WEngine::default();
                let wmod = WModule::new(&weng, &wasm_bytes).unwrap();
                let mut store = Store::new(&weng, (Option::<Memory>::None, false));
                let mem = Memory::new(&mut store, MemoryType::new(16, None)).unwrap();
                store.data_mut().0 = Some(mem);
                // Copy guest window + SoftMMU PTEs (rebased to WIN_BASE) into wasmi memory.
                let cover = {
                    let info = pump.mem_map_info().expect("mem_map_info");
                    let region = pump.active_region().expect("active_region");
                    let (pte_bytes, cover) = temen_runtime::tierup::build_pte_table_from_info(
                        &info,
                        region.len(),
                        WIN_BASE,
                    );
                    let win_len = cover as usize;
                    let mut guest_win = vec![0u8; win_len];
                    region.read_into(0, &mut guest_win);
                    let data = mem.data_mut(&mut store);
                    data[WIN_BASE as usize..WIN_BASE as usize + win_len]
                        .copy_from_slice(&guest_win);
                    data[PTE_PTR as usize..PTE_PTR as usize + pte_bytes.len()]
                        .copy_from_slice(&pte_bytes);
                    cover
                };
                let table = wasmi::Table::new(
                    &mut store,
                    wasmi::TableType::new(ValType::FuncRef, 16, None),
                    Val::FuncRef(wasmi::FuncRef::null()),
                )
                .unwrap();
                let mut linker = Linker::new(&weng);
                linker.define("env", "memory", mem).unwrap();
                linker
                    .define("env", "__indirect_function_table", table)
                    .unwrap();
                let ctl_for_trap = pump.domain_ctl();
                linker
                    .func_wrap(
                        "env",
                        "trap",
                        move |mut caller: Caller<'_, (Option<Memory>, bool)>, code: i32| {
                            if code == TRAP_OUT_OF_FUEL {
                                // Request freeze on the domain and arm cooperative unwind!
                                ctl_for_trap.trigger_freeze();
                                caller.data_mut().1 = true;
                                let m = caller.data().0.unwrap();
                                let data = m.data_mut(&mut caller);
                                let base = ENV_PTR as usize;
                                data[base + ENV_FREEZE_STATE_OFF..base + ENV_FREEZE_STATE_OFF + 4]
                                    .copy_from_slice(&FREEZE_STATE_UNWINDING.to_le_bytes());
                                data[base + ENV_FREEZE_CUR_OFF..base + ENV_FREEZE_CUR_OFF + 4]
                                    .copy_from_slice(&FREEZE_BUF_PTR.to_le_bytes());
                                data[base + ENV_FREEZE_END_OFF..base + ENV_FREEZE_END_OFF + 4]
                                    .copy_from_slice(
                                        &(FREEZE_BUF_PTR + FREEZE_BUF_BYTES).to_le_bytes(),
                                    );
                            }
                        },
                    )
                    .unwrap();
                linker
                    .func_wrap(
                        "env",
                        "call_interp",
                        |_c: Caller<'_, (Option<Memory>, bool)>, _t: i32, _a: i32| {},
                    )
                    .unwrap();

                let inst = linker
                    .instantiate(&mut store, &wmod)
                    .unwrap()
                    .start(&mut store)
                    .unwrap();
                inst.get_global(&store, "fuel")
                    .unwrap()
                    .set(&mut store, Val::I64(40))
                    .unwrap();
                inst.get_global(&store, "mapped")
                    .unwrap()
                    .set(&mut store, Val::I64(cover as i64))
                    .unwrap();
                inst.get_global(&store, "pagestate")
                    .unwrap()
                    .set(&mut store, Val::I32(PTE_PTR as i32))
                    .unwrap();
                let f1 = inst
                    .get_typed_func::<(i32, i32, i64), i64>(&store, "f1")
                    .unwrap();
                let _dummy = f1
                    .call(&mut store, (WIN_BASE as i32, ENV_PTR as i32, argv[0]))
                    .expect("cooperative freeze unwind must return cleanly");
                assert!(store.data().1, "freeze trap must have fired inside WasmJit");
                assert!(
                    pump.freeze_requested(),
                    "CoopPump::freeze_requested() must report true"
                );

                // Sync modified guest window back from wasmi into CoopPump memory and verify the
                // SoftMMU dirty bit was set on the page written by f2 before freeze unwind.
                let captured_frames = {
                    let data = mem.data(&store);
                    let store_pg = (65536usize / (1usize << page_log2)) * 4;
                    let pte = u32::from_le_bytes(
                        data[PTE_PTR as usize + store_pg..PTE_PTR as usize + store_pg + 4]
                            .try_into()
                            .unwrap(),
                    );
                    assert_ne!(
                        pte & SOFTMMU_PTE_DIRTY,
                        0,
                        "SoftMMU PTE dirty bit must be set on page written by f2"
                    );
                    let mid_val = i64::from_le_bytes(
                        data[WIN_BASE as usize + 65536..WIN_BASE as usize + 65544]
                            .try_into()
                            .unwrap(),
                    );
                    assert!(
                        mid_val > 0 && mid_val < 7260,
                        "expected partial mid-loop store in [1, 7259], got {mid_val}"
                    );
                    let region = pump.active_region().expect("active_region");
                    region.write_from(
                        65536,
                        &data[WIN_BASE as usize + 65536..WIN_BASE as usize + 65544],
                    );
                    let base = ENV_PTR as usize;
                    let cur = u32::from_le_bytes(
                        data[base + ENV_FREEZE_CUR_OFF..base + ENV_FREEZE_CUR_OFF + 4]
                            .try_into()
                            .unwrap(),
                    );
                    let raw = temen_wasm_jit::decode_freeze_frames(
                        &data[FREEZE_BUF_PTR as usize..cur as usize],
                    )
                    .expect("decode WasmJit freeze frames");
                    assert_eq!(raw.len(), 2, "expected [f1, f2] unwound from WasmJit");
                    raw_to_frame_snaps(raw)
                };

                pump.deliver_tierup_freeze(captured_frames)
                    .expect("deliver_tierup_freeze");
            }
            PumpStep::Done(out) => {
                break out.snapshot.unwrap_or_else(|| {
                    panic!(
                        "CoopPump must emit v61 snapshot after WasmJit freeze (exit={:?}, tierup_hits={tierup_hits})",
                        out.exit
                    )
                });
            }
            PumpStep::Idle { .. }
            | PumpStep::CapPark { .. }
            | PumpStep::Resume { .. }
            | PumpStep::JitInvoke { .. } => panic!("unexpected PumpStep"),
        }
    };
    drop(pump);
    // SAFETY: `pump` (and its `Region::shared`) is dropped; free the window buffer.
    unsafe { std::alloc::dealloc(win_ptr, win_layout) };
    assert_eq!(
        tierup_hits, 1,
        "non-vacuous proof: durable CoopPump with wasm_freeze_unwind=true MUST tier up"
    );

    // Verify captured v61 artifact has all 3 frames [f0 (Bytecode), f1 (WasmJit), f2 (WasmJit)].
    let wj_art = decode_runtime_artifact(&wasmjit_art_bytes).expect("decode WasmJit v61 artifact");
    assert_eq!(
        wj_art.context_frames[0].frames.len(),
        3,
        "v61 artifact must merge Bytecode caller [f0] + WasmJit unwound [f1, f2]"
    );

    // Step 3: Thaw WasmJit's v61 artifact onto BOTH Engine::Cranelift AND Engine::Bytecode
    // and assert bit-identical return value and final memory!
    for (label, dst_eng) in [
        ("Cranelift", compile_cranelift(&m).expect("clif")),
        ("Bytecode", compile_bytecode(&m).expect("bc")),
    ] {
        let mut cfg = RunConfig {
            durable_run: Some(true),
            module_digest: Some(digest),
            caps: FreezeOnFirstCap::new(true),
            ..RunConfig::default()
        };
        cfg.limits.fuel = u64::MAX;
        let out = thaw(dst_eng, digest, 0, &wasmjit_art_bytes, cfg)
            .unwrap_or_else(|e| panic!("thaw WasmJit -> {label} failed: {e}"));
        assert_eq!(
            out.exit,
            ContextExit::Returned(vec![expected]),
            "WasmJit -> {label} final return value mismatch"
        );
        let mem = out.memory.expect("final memory");
        let mut buf = [0u8; 8];
        mem.read_bytes(65536, &mut buf).unwrap();
        assert_eq!(
            i64::from_le_bytes(buf),
            7260,
            "WasmJit -> {label} final memory checksum mismatch"
        );
    }
    let _ = ENV_CELL_BYTES;
    let _ = FREEZE_STATE_NONE;
}
