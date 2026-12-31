//! **Cooperative on-ramp tier-up** (#926 slice 2) — the native differential for the `temen_coop_*`
//! event-pump FFI. A genuinely threaded on-ramp guest (its `_start` `thread.spawn`s a worker, so the
//! single-vCPU `temen_onramp_tierup_*` driver would *decline* it at the spawn event) must run observably
//! identical to the plain bytecode path (`onramp_exec`, INVARIANTS.md #9) when its hot leaf is serviced
//! on the emitted wasm — with wasmi playing the browser's JS host (`driveCoopTierupRun`). The
//! cooperative driver multiplexes the root and the worker on one wasm thread and tiers up **both**
//! their calls to the eligible leaf; the non-vacuity count pins that two tier-ups (one per vCPU) fire.
//!
//! This proves the cooperative-driver FFI wiring end-to-end: open → pump → service → deliver → capture,
//! over a thread topology the single-vCPU pump cannot run at all. The engine seam itself (multi-task
//! resumable tier-up + `deliver` routing) is pinned natively in `temen-interp/tests/coop_tierup.rs`.

use std::collections::HashMap;
use std::sync::Mutex;
use temen_browser::{
    onramp_exec_root, temen_coop_argv_len, temen_coop_argv_ptr, temen_coop_bounce_slots,
    temen_coop_call_interp, temen_coop_close, temen_coop_deliver, temen_coop_deliver_jit,
    temen_coop_deliver_jit_trap, temen_coop_deliver_trap, temen_coop_func, temen_coop_jit_code,
    temen_coop_jit_param_types_ptr, temen_coop_jit_result_types_len,
    temen_coop_jit_result_types_ptr, temen_coop_jit_wasm_by_handle_ptr,
    temen_coop_jit_wasm_by_slot_len, temen_coop_jit_wasm_len, temen_coop_jit_wasm_ptr,
    temen_coop_mapped, temen_coop_mapped_now, temen_coop_nfuncs, temen_coop_open,
    temen_coop_open_fs, temen_coop_paged, temen_coop_pagestate_len, temen_coop_pagestate_ptr,
    temen_coop_program_leaf, temen_coop_region_emits, temen_coop_reset_hotness, temen_coop_run,
    temen_coop_set_emit_cap, temen_coop_set_emitted_work, temen_coop_set_hotness,
    temen_coop_set_tls, temen_coop_shim_ptr, temen_coop_shim_wasm, temen_coop_slot_func,
    temen_coop_slot_unit, temen_coop_spill_bytes, temen_coop_spill_ptr, temen_coop_table_gen,
    temen_coop_table_log2, temen_coop_tierup_win_len, temen_coop_tierup_win_ptr, temen_coop_tls,
    temen_coop_value, temen_coop_wasm_len, temen_coop_wasm_ptr, temen_coop_win_len,
    temen_coop_win_ptr, temen_framebuffer_height, temen_framebuffer_len, temen_framebuffer_ptr,
    temen_framebuffer_width, temen_onramp_artifact_ptr, temen_onramp_close,
    temen_onramp_frame_begin, temen_onramp_freeze, temen_onramp_key, temen_onramp_open,
    temen_onramp_open_fs, temen_onramp_set_grant_instantiator, temen_onramp_thaw,
    temen_onramp_timeline_begin_tick, temen_onramp_timeline_close, temen_onramp_timeline_end_tick,
    temen_onramp_timeline_key, temen_onramp_timeline_open, temen_onramp_timeline_seek_begin,
    temen_onramp_timeline_tick, temen_run_onramp_fs, temen_run_value, temen_status,
    temen_stdout_len, temen_stdout_ptr, temen_trap_len, temen_trap_ptr, temen_warm_close,
    temen_warm_coop_open, temen_warm_coop_prepare, temen_warm_eval, temen_warm_open,
    temen_wasmjit_spill_sp_off, temen_wasmjit_tls_off, COOP_RUN_DONE, COOP_RUN_JIT_INVOKE,
    COOP_RUN_TIERUP, COOP_RUN_TRAP, STATUS_OK, STATUS_TRAP, STATUS_UNSUPPORTED,
};
use temen_browser::{
    stage_child_program, temen_alloc, temen_coop_cap_len, temen_coop_cap_ptr,
    temen_coop_deliver_cap, temen_coop_idle_timer, temen_coop_module, temen_coop_pass_time,
    temen_coop_program_wasm_len, temen_coop_program_wasm_ptr, temen_coop_read, temen_coop_read_ptr,
    temen_coop_run_for, COOP_LEAF_OFF, COOP_LEAF_ROOT, COOP_LEAF_SUSPENDS, COOP_NO_REGIONS,
    COOP_RUN_CAP_PARK, COOP_RUN_IDLE, COOP_RUN_PAUSED, COOP_RUN_RESUME,
};
use wasmi::{
    AsContextMut, Caller, Engine, Func, FuncRef, Instance, Linker, Memory, MemoryType,
    Module as WModule, Store, Table, TableType, Val,
};

#[path = "support/pg_heap.rs"]
mod pg_heap;
#[path = "../../crates/temen-runtime/tests/support/rec.rs"]
mod rec;

/// The coop session statics are process-global (single-threaded wasm by design) — serialize the tests
/// in this binary across them.
static FFI_LOCK: Mutex<()> = Mutex::new(());

/// Acquire [`FFI_LOCK`] and tier up every eligible call at its start for this test (#2474). These
/// differentials exercise the emitted-tier **mechanism** with deliberately tiny synthetic leaves; the
/// **policy** (a call tiers up once the work it does repays the crossing) is pinned separately in
/// [`calls_tier_up_on_the_work_they_do`]. The guard restores the production default on drop so a
/// test that does *not* call this (the policy test) sees the real default even after one that did.
fn ffi_guard() -> HotnessGuard {
    let g = FFI_LOCK.lock().unwrap();
    temen_coop_set_hotness(0, 0);
    HotnessGuard(g)
}
// The `MutexGuard` is held purely for its lifetime/Drop (it keeps `FFI_LOCK` locked for the test and
// restores the default on drop), never read — so the field trips `dead_code` under `-D warnings`.
struct HotnessGuard(#[allow(dead_code)] std::sync::MutexGuard<'static, ()>);
impl Drop for HotnessGuard {
    fn drop(&mut self) {
        temen_coop_reset_hotness();
    }
}

/// Where the wasmi harness places the mirrored window / env cell in the emitted module's memory.
const WIN_BASE: u32 = 0x4_0000;
const ENV_PTR: u32 = 1024;
/// #1627: the harness's spill region — between the env cell and the window. Smaller than the run's
/// own buffer ([`temen_coop_spill_bytes`]); the emitted code bounds itself by the end this harness
/// arms, so only a prefix of the run's buffer is ever used.
const SPILL_BASE: u32 = 0x2000;
const SPILL_END: u32 = WIN_BASE;
/// Declared-prefix cell `_start` stages the summed result in before streaming it to stdout. It must
/// clear the #1094 unconditional NULL guard (`[0, POWERBOX_NULL_GUARD)` = `[0, 16 KiB)` faults on any
/// guest access) and the relocated args region above it — so it sits at `2 * POWERBOX_NULL_GUARD`
/// (32 KiB) plus its legacy offset, well below every guest's mapped window at 64 KiB.
const SLOT: i64 = 32768 + 2048;

/// The on-ramp powerbox's stdout handle (slot 0 in the deterministic grant order).
fn onramp_out_handle() -> i32 {
    temen_ir::handles::pack(0, 1)
}

/// The guest: `_start` (interp-driven — it `thread.spawn`s, so it stays on the interpreter) spawns a
/// worker (func 1), calls the pure all-i64 leaf (func 2) itself with `3`, joins the worker (which
/// called the leaf with `5`), sums the two results, stages the sum at `SLOT`, writes those 8 bytes to
/// stdout, and returns the sum. The leaf `f(x) = 3x + 7` is the tier-up target — **both** the root's
/// `call 2` and the worker's tier up. Sum = f(3) + f(5) = 16 + 22 = 38.
fn coop_guest_text() -> String {
    let out_h = onramp_out_handle();
    format!(
        r#"memory 16
func () -> (i64) {{
block 0 () {{
  vz = i64.const 0
  vt = thread.spawn 1 vz vz
  v3 = i64.const 3
  vlocal = call 2 (v3)
  vj_st, vj = thread.join vt
  vsum = i64.add vj vlocal
  vsl = i64.const {SLOT}
  i64.store vsl vsum
  vout = i32.const {out_h}
  vlen8 = i64.const 8
  vw = call.cap 0 1 (i64, i64) -> (i64) vout (vsl, vlen8)
  return vsum
  }}
}}
func (i64, i64) -> (i64) {{
block 0 (vsp: i64, varg: i64) {{
  v5 = i64.const 5
  vr = call 2 (v5)
  return vr
  }}
}}
func (i64) -> (i64) {{
block 0 (vx: i64) {{
  v3 = i64.const 3
  vm = i64.mul vx v3
  v7 = i64.const 7
  va = i64.add vm v7
  return va
  }}
}}
export 0 func "_start" 0
"#
    )
}

/// Service one cooperative TIERUP on wasmi (the browser JS host's `driveCoopTierupRun` role): mirror
/// the pending task's window into a fresh instance's memory, write the event's `"mapped"` sync
/// (#717), call `f{func}(win, env, ...argv)` of the program the event names, copy the window back,
/// and return the i64 results (or the `env.trap` code on a wasm trap — delivered as a trap to the
/// paused task). An `env.call_interp` bounce runs as the JS driver runs it ([`bounce_mirrored`]).
fn service_coop_on_wasmi(n_results: usize) -> Result<Vec<i64>, i32> {
    // SAFETY: the paused task is parked inside the TIERUP event; the session stash (wasm, argv,
    // window) is stable until the deliver call, and this thread is the only accessor (FFI_LOCK).
    // The pending event's program: one the run emitted on its own (a granted module a child runs,
    // #2248), else the run's own region emit.
    let module = temen_coop_module();
    let wasm = unsafe {
        match temen_coop_program_wasm_len(module) {
            0 => std::slice::from_raw_parts(temen_coop_wasm_ptr(), temen_coop_wasm_len()),
            n => std::slice::from_raw_parts(temen_coop_program_wasm_ptr(module), n),
        }
    };
    let func = temen_coop_func();
    let argv = unsafe { std::slice::from_raw_parts(temen_coop_argv_ptr(), temen_coop_argv_len()) };

    let engine = Engine::default();
    let module = WModule::new(&engine, wasm).expect("emitted wasm must validate");
    let mut store: Store<Mirror> = Store::new(&engine, Mirror::default());
    let memory = Memory::new(&mut store, MemoryType::new(1, None)).unwrap();
    memory
        .write(&mut store, ENV_PTR as usize, &i64::MAX.to_le_bytes())
        .unwrap();
    store.data_mut().mem = Some(memory);

    let mut linker: Linker<Mirror> = Linker::new(&engine);
    linker.define("env", "memory", memory).unwrap();
    // A shared-table (B2) emit imports the driver's table; its leaves never `call.dyn` here, so an
    // all-null one satisfies the import. A granted module's emit has none (#2248).
    let table = wasmi::Table::new(
        &mut store,
        wasmi::TableType::new(wasmi::core::ValType::FuncRef, 1 << 10, Some(1 << 10)),
        Val::FuncRef(wasmi::FuncRef::null()),
    )
    .unwrap();
    linker
        .define("env", "__indirect_function_table", table)
        .unwrap();
    linker
        .func_wrap("env", "trap", |mut c: Caller<'_, Mirror>, code: i32| {
            c.data_mut().trap = code;
        })
        .unwrap();
    linker
        .func_wrap("env", "call_interp", bounce_mirrored)
        .unwrap();
    let instance = linker
        .instantiate(&mut store, &module)
        .unwrap()
        .start(&mut store)
        .unwrap();
    // #717 driver contract: the event's committed-extent snapshot lands in the emitted `"mapped"`
    // global before the call (the fuel global self-initializes to the standard budget). #1151 paged
    // leaf: its accesses consult the page-state table (base in the exported `"pagestate"` global),
    // placed just after the mirror — the #750 driver contract, over the pending task's own window
    // (root OR a §14 child's).
    store.data_mut().mapped = Some(
        instance
            .get_global(&store, "mapped")
            .expect("emitted module exports the live-mapped global"),
    );
    store.data_mut().pagestate = instance.get_global(&store, "pagestate");
    mirror_in(&mut store, temen_coop_mapped());
    let entry = format!("f{func}");
    let f = instance
        .get_func(&store, &entry)
        .unwrap_or_else(|| panic!("{entry} not exported"));

    let mut params = vec![Val::I32(WIN_BASE as i32), Val::I32(ENV_PTR as i32)];
    params.extend(argv.iter().map(|a| Val::I64(*a)));
    let mut results: Vec<Val> = (0..n_results).map(|_| Val::I64(0)).collect();
    // #2474: the work the call does is the fuel its code burns, which the driver reports.
    let fuel = instance.get_global(&store, "fuel");
    let armed = fuel.map(|g| g.get(&store).i64().unwrap_or(0));
    let ran = f.call(&mut store, &params, &mut results);
    if let (Some(g), Some(armed)) = (fuel, armed) {
        let left = g.get(&store).i64().unwrap_or(armed);
        temen_coop_set_emitted_work(armed.saturating_sub(left).max(0) as u64);
    }

    // Copy emitted writes back into the live window before the task resumes.
    mirror_out(&store);

    match ran {
        Ok(()) => Ok(results
            .iter()
            .map(|v| match v {
                Val::I64(x) => *x,
                Val::I32(x) => *x as i64,
                _ => panic!("non-integer result"),
            })
            .collect()),
        // #1822 / #2409: `env.trap` code, else native wasm trap classification.
        Err(ref e) => Err(wasmi_trap_code(e, store.data().trap)),
    }
}

/// Mirror `coop-driver.js`'s `trapOf` (`#2126`, `#2409`): prefer the code emitted frames passed
/// to `env.trap`, else classify wasmi's native `TrapCode` into `temen_ir::trap_code`.
fn wasmi_trap_code(err: &wasmi::Error, last_trap: i32) -> i32 {
    if last_trap != 0 {
        return last_trap;
    }
    match err.as_trap_code() {
        Some(wasmi::core::TrapCode::IntegerDivisionByZero) => {
            temen_ir::trap_code::DIV_BY_ZERO as i32
        }
        Some(wasmi::core::TrapCode::IntegerOverflow) => temen_ir::trap_code::INT_OVERFLOW as i32,
        Some(wasmi::core::TrapCode::BadConversionToInteger) => {
            temen_ir::trap_code::BAD_CONVERSION as i32
        }
        Some(wasmi::core::TrapCode::IndirectCallToNull | wasmi::core::TrapCode::BadSignature) => {
            temen_ir::trap_code::INDIRECT_CALL_TYPE as i32
        }
        Some(wasmi::core::TrapCode::StackOverflow) => temen_ir::trap_code::STACK_OVERFLOW as i32,
        _ => 0,
    }
}

/// [`service_coop_on_wasmi`]'s store: the code the emitted frames last passed to `env.trap`, the
/// memory the pending window is mirrored into at [`WIN_BASE`], how much of the window it holds,
/// and the emitted module's `"mapped"` and `"pagestate"` globals.
#[derive(Default)]
struct Mirror {
    trap: i32,
    mem: Option<Memory>,
    len: usize,
    backed: Vec<(u64, usize, bool)>,
    mapped: Option<wasmi::Global>,
    pagestate: Option<wasmi::Global>,
}

/// Relocate a host-synthesized SoftMMU `u32` PTE table (base `0`) by adding `win_base` to every
/// non-zero PTE so it addresses the mirrored window at `win_base` inside `wasmi`'s linear memory.
fn relocate_ptes_for_wasmi(raw: &[u8], win_base: u32) -> Vec<u8> {
    let mut out = Vec::with_capacity(raw.len());
    for chunk in raw.chunks_exact(4) {
        let pte = u32::from_le_bytes(chunk.try_into().unwrap());
        let relocated = if pte == 0 {
            0
        } else {
            pte.wrapping_add(win_base)
        };
        out.extend_from_slice(&relocated.to_le_bytes());
    }
    out
}

/// Mirror `live` window bytes at [`WIN_BASE`] and overlay backed `SharedRegion` runs at
/// `WIN_BASE + off`, returning `(mirror_span, backed_meta)`.
fn sync_backed_in(
    mut store: impl AsContextMut,
    mem: Memory,
    live: &[u8],
) -> (usize, Vec<(u64, usize, bool)>) {
    let backed = temen_browser::coop_backed_runs_snapshot();
    let max_backed_end = backed
        .iter()
        .map(|(off, _, bytes)| *off as usize + bytes.len())
        .max()
        .unwrap_or(0);
    let mirror_span = live.len().max(max_backed_end);
    ensure_mirror(&mut store, mem, WIN_BASE as usize + mirror_span);
    mem.write(&mut store, WIN_BASE as usize, live).unwrap();
    let mut meta = Vec::with_capacity(backed.len());
    for (off, writable, bytes) in backed {
        mem.write(&mut store, WIN_BASE as usize + off as usize, &bytes)
            .unwrap();
        meta.push((off, bytes.len(), writable));
    }
    (mirror_span, meta)
}

/// Write back writable backed `SharedRegion` runs from `mem` into the active `GuestMem`.
fn sync_backed_out(store: impl wasmi::AsContext, mem: Memory, backed: &[(u64, usize, bool)]) {
    for &(off, blen, writable) in backed {
        if writable {
            let mut rbuf = vec![0u8; blen];
            mem.read(&store, WIN_BASE as usize + off as usize, &mut rbuf)
                .unwrap();
            temen_browser::coop_write_backed_run(off, &rbuf);
        }
    }
}

/// Mirror the pending window's first `mapped` bytes in at [`WIN_BASE`] — no emitted access reaches
/// past them, and a detached child's span is its whole native reservation — and sync `"mapped"` to
/// them, and on a paged event the SoftMMU PTE table just after them to `"pagestate"`.
fn mirror_in(mut store: impl AsContextMut<Data = Mirror>, mapped: i64) {
    let mem = store.as_context().data().mem.expect("memory set");
    let len = temen_coop_tierup_win_len().min(mapped as usize);
    // SAFETY: the paused task is parked inside the event; its window is exclusively ours.
    let live = unsafe { std::slice::from_raw_parts(temen_coop_tierup_win_ptr(), len) };
    let (mirror_span, backed_meta) = sync_backed_in(&mut store, mem, live);
    let paged = temen_coop_paged() != 0;
    let plen = if paged { temen_coop_pagestate_len() } else { 0 };
    let base = (WIN_BASE as usize + mirror_span).next_multiple_of(4);
    ensure_mirror(&mut store, mem, base + plen);
    store.as_context_mut().data_mut().len = len;
    store.as_context_mut().data_mut().backed = backed_meta;
    let global = store.as_context().data().mapped.expect("mapped set");
    global.set(&mut store, Val::I64(mapped)).unwrap();
    if paged {
        // SAFETY: the pending event's SoftMMU PTE table is stable until the deliver call.
        let raw = unsafe { std::slice::from_raw_parts(temen_coop_pagestate_ptr(), plen) };
        let table = relocate_ptes_for_wasmi(raw, WIN_BASE);
        mem.write(&mut store, base, &table).unwrap();
        let global = store.as_context().data().pagestate;
        let global = global.expect("paged emitted module exports the page-state base global");
        global.set(&mut store, Val::I32(base as i32)).unwrap();
    }
    mem.write(
        &mut store,
        ENV_PTR as usize + temen_wasmjit_tls_off(),
        &temen_coop_tls().to_le_bytes(),
    )
    .unwrap();
}

/// Copy the mirror back into the pending window.
fn mirror_out(store: impl wasmi::AsContext<Data = Mirror>) {
    let (mem, len, backed) = {
        let ctx = store.as_context();
        let d = ctx.data();
        (d.mem.unwrap(), d.len, d.backed.clone())
    };
    let mut tls_bytes = [0u8; 8];
    mem.read(
        &store,
        ENV_PTR as usize + temen_wasmjit_tls_off(),
        &mut tls_bytes,
    )
    .unwrap();
    temen_coop_set_tls(i64::from_le_bytes(tls_bytes));
    let mut buf = vec![0u8; len];
    mem.read(&store, WIN_BASE as usize, &mut buf).unwrap();
    // SAFETY: as in `mirror_in`.
    unsafe { std::slice::from_raw_parts_mut(temen_coop_tierup_win_ptr() as *mut u8, len) }
        .copy_from_slice(&buf);
    sync_backed_out(&store, mem, &backed);
}

/// `env.call_interp` for [`service_coop_on_wasmi`], as the JS driver serves it: the emitted frames'
/// writes go back to the pending window, the callee runs on the paused task
/// (`temen_coop_call_interp`), and the window, `"mapped"` and the page-state table come back in,
/// since the callee may have mapped or unmapped pages.
fn bounce_mirrored(
    mut c: Caller<'_, Mirror>,
    target: i32,
    args_ptr: i32,
) -> Result<(), wasmi::Error> {
    let mem = c.data().mem.unwrap();
    mirror_out(&c);
    let mut slots = [0u8; 512];
    mem.read(&c, args_ptr as usize, &mut slots).unwrap();
    let rc = temen_coop_call_interp(target as u32, slots.as_mut_ptr(), 0);
    let mapped = match temen_coop_paged() != 0 {
        true => temen_coop_mapped(),
        false => temen_coop_mapped_now(),
    };
    mirror_in(&mut c, mapped);
    mem.write(&mut c, args_ptr as usize, &slots).unwrap();
    match rc {
        0 => Ok(()),
        _ => Err(wasmi::Error::from(
            wasmi::core::TrapCode::UnreachableCodeReached,
        )),
    }
}

// ---- #926 slice 2e: the §22 `Jit.invoke` half — a threaded `vm_jit_*` guest ----------------------

/// Leaf probe, blob-staging base, and the unit's added constant — mirrors the single-vCPU jit test.
const PROBE: i64 = 65536 + 16;
const BLOB_BASE: i64 = 32768 + 4096;
const UNIT_K: i64 = 90909;

/// The on-ramp stdout + memory (`AddressSpace`) handles, for a guest that both `vm_map`-grows and
/// streams — replicated from `grant_onramp_caps`'s grant order.
fn onramp_out_mem_handles() -> (i32, i32) {
    (temen_ir::handles::pack(0, 1), temen_ir::handles::pack(3, 1))
}

/// The unit `vm_jit_compile` compiles: `f(x) = x + UNIT_K`, storing to the grown page `[x+8]` and
/// loading it back (so its emitted run exercises the grown-window `"mapped"` bound).
fn unit_blob() -> Vec<u8> {
    let src = format!(
        r#"memory 16
func (i64) -> (i64) {{
block 0 (v0: i64) {{
  vk = i64.const {UNIT_K}
  vsum = i64.add v0 vk
  vp = i64.const 8
  vaddr = i64.add v0 vp
  i64.store vaddr vsum
  vld = i64.load vaddr
  return vld
  }}
}}
"#
    );
    let m = temen_text::parse_module(&src).expect("unit parse");
    temen_verify::verify_module(&m).expect("unit verify");
    temen_encode::encode_module(&m)
}

/// A **threaded** `vm_jit_*` guest (the JACL-with-runtime-threads shape): `_start` (the root vCPU)
/// spawns a worker, `vm_map`-grows `[64 KiB, 80 KiB)`, stages `blob`, `vm_jit_compile`s it,
/// `vm_jit_invoke2`s the unit with the grown-page probe, joins the worker (which just returns 0), and
/// streams the sum. The `thread.spawn` is what routes it to the cooperative driver (the single-vCPU
/// pump declines it); the `vm_jit_invoke2` is what surfaces `COOP_RUN_JIT_INVOKE`.
fn coop_jit_guest_text(blob: &[u8]) -> String {
    let (out_h, mem_h) = onramp_out_mem_handles();
    let blob_len = blob.len();
    let mut stores = String::new();
    for (i, chunk) in blob.chunks(8).enumerate() {
        let mut word = [0u8; 8];
        word[..chunk.len()].copy_from_slice(chunk);
        let val = i64::from_le_bytes(word);
        let addr = BLOB_BASE + (i as i64) * 8;
        stores.push_str(&format!(
            "  va{i} = i64.const {addr}\n  vv{i} = i64.const {val}\n  i64.store va{i} vv{i}\n"
        ));
    }
    format!(
        r#"memory 16
import 0 "vm_jit_compile" (i64, i64) -> (i64)
import 1 "vm_jit_invoke2" (i64, i64) -> (i64)
func () -> (i64) {{
block 0 () {{
  vz = i64.const 0
  vt = thread.spawn 1 vz vz
  vas = i32.const {mem_h}
  voff = i64.const 65536
  vlen = i64.const 16384
  vprot = i32.const 3
  vr = call.cap 3 0 (i64, i64, i32) -> (i64) vas (voff, vlen, vprot)
{stores}  vbp = i64.const {BLOB_BASE}
  vbl = i64.const {blob_len}
  vcode = call.import 0 (vbp, vbl)
  vprobe = i64.const {PROBE}
  vres = call.import 1 (vcode, vprobe)
  vj_st, vj = thread.join vt
  vsum = i64.add vres vj
  vsl = i64.const {SLOT}
  i64.store vsl vsum
  vout = i32.const {out_h}
  vlen8 = i64.const 8
  vw = call.cap 0 1 (i64, i64) -> (i64) vout (vsl, vlen8)
  return vsum
  }}
}}
func (i64, i64) -> (i64) {{
block 0 (vsp: i64, varg: i64) {{
  vz = i64.const 0
  return vz
  }}
}}
export 0 func "_start" 0
"#
    )
}

/// Instantiate `wasm` over a mirrored window and run `entry(win, env, ...argv)` with the event's
/// `"mapped"` sync — the shared wasmi half reused by the JIT_INVOKE service (`f0`). Returns the i64
/// results, or `None` on a wasm trap.
fn run_emitted_coop(
    wasm: &[u8],
    entry: &str,
    argv: &[i64],
    mapped: i64,
    n_results: usize,
) -> Result<Vec<i64>, i32> {
    // #816: the pending task's window, per event, mirrored up to `mapped` (see
    // `service_coop_on_wasmi`).
    let win_len = temen_coop_tierup_win_len().min(mapped as usize);
    let win_ptr = temen_coop_tierup_win_ptr() as *mut u8;
    let engine = Engine::default();
    let module = WModule::new(&engine, wasm).expect("emitted wasm must validate");
    let mut store: Store<i32> = Store::new(&engine, 0);
    let paged = temen_coop_paged() != 0;
    let plen = if paged { temen_coop_pagestate_len() } else { 0 };
    let table_base = (WIN_BASE as usize + win_len).next_multiple_of(4);
    let pages = ((table_base + plen) as u32).div_ceil(1 << 16) + 1;
    let memory = Memory::new(&mut store, MemoryType::new(pages, None)).unwrap();
    memory
        .write(&mut store, ENV_PTR as usize, &i64::MAX.to_le_bytes())
        .unwrap();
    // SAFETY: the paused task is parked inside the event; this thread is the only accessor (FFI_LOCK).
    let live = unsafe { std::slice::from_raw_parts(win_ptr, win_len) };
    memory.write(&mut store, WIN_BASE as usize, live).unwrap();
    if paged {
        // SAFETY: pending-event SoftMMU PTE table, stable until the deliver.
        let raw = unsafe { std::slice::from_raw_parts(temen_coop_pagestate_ptr(), plen) };
        let table = relocate_ptes_for_wasmi(raw, WIN_BASE);
        memory.write(&mut store, table_base, &table).unwrap();
    }
    let mut linker: Linker<i32> = Linker::new(&engine);
    linker.define("env", "memory", memory).unwrap();
    let table = wasmi::Table::new(
        &mut store,
        wasmi::TableType::new(wasmi::core::ValType::FuncRef, 1 << 10, Some(1 << 10)),
        Val::FuncRef(wasmi::FuncRef::null()),
    )
    .unwrap();
    linker
        .define("env", "__indirect_function_table", table)
        .unwrap();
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
                unreachable!("no cross-tier call expected from this unit");
            },
        )
        .unwrap();
    let instance = linker
        .instantiate(&mut store, &module)
        .unwrap()
        .start(&mut store)
        .unwrap();
    instance
        .get_global(&store, "mapped")
        .expect("emitted module exports the live-mapped global")
        .set(&mut store, Val::I64(mapped))
        .unwrap();
    if paged {
        if let Some(g) = instance.get_global(&store, "pagestate") {
            g.set(&mut store, Val::I32(table_base as i32)).unwrap();
        }
    }
    let f = instance
        .get_func(&store, entry)
        .unwrap_or_else(|| panic!("{entry} not exported"));
    let mut params = vec![Val::I32(WIN_BASE as i32), Val::I32(ENV_PTR as i32)];
    params.extend(argv.iter().map(|a| Val::I64(*a)));
    let mut results: Vec<Val> = (0..n_results).map(|_| Val::I64(0)).collect();
    let ran = f.call(&mut store, &params, &mut results);
    let mut buf = vec![0u8; win_len];
    memory.read(&store, WIN_BASE as usize, &mut buf).unwrap();
    // SAFETY: exclusive mirror of the parked window.
    unsafe { std::slice::from_raw_parts_mut(win_ptr, win_len) }.copy_from_slice(&buf);
    match ran {
        Ok(()) => Ok(results
            .iter()
            .map(|v| match v {
                Val::I64(x) => *x,
                Val::I32(x) => *x as i64,
                _ => panic!("non-integer result"),
            })
            .collect()),
        // #1822 / #2409: the code the emitted frames passed to `env.trap` (or native wasm trap).
        Err(ref e) => Err(wasmi_trap_code(e, *store.data())),
    }
}

/// Service one cooperative JIT_INVOKE on wasmi: run the invoked unit's `f0`. All-i64 in this harness.
fn service_coop_jit_on_wasmi(n_results: usize) -> Result<Vec<i64>, i32> {
    // SAFETY: the JIT_INVOKE operand stash is stable until deliver; only accessor (FFI_LOCK).
    let wasm =
        unsafe { std::slice::from_raw_parts(temen_coop_jit_wasm_ptr(), temen_coop_jit_wasm_len()) };
    let argv = unsafe { std::slice::from_raw_parts(temen_coop_argv_ptr(), temen_coop_argv_len()) }
        .to_vec();
    run_emitted_coop(wasm, "f0", &argv, temen_coop_mapped(), n_results)
}

#[test]
fn coop_jit_invoke_pump_matches_the_bytecode_oracle() {
    let _g = ffi_guard();
    let m = temen_text::parse_module(&coop_jit_guest_text(&unit_blob())).expect("parse");
    temen_verify::verify_module(&m).expect("verify");
    let bytes = temen_encode::encode_module(&m);

    // The oracle services the invoke interpreted; the pump runs the unit on emitted wasm.
    let want = onramp_exec_root(&m, b"");
    assert_eq!(want.status, STATUS_OK, "oracle sanity");
    assert_eq!(
        want.value,
        PROBE + UNIT_K,
        "oracle: worker 0 + unit(probe) = probe + UNIT_K, through the grown page"
    );

    let opened = temen_coop_open(
        bytes.as_ptr(),
        bytes.len(),
        core::ptr::null(),
        0,
        0,
        core::ptr::null(),
        0,
        0,
    );
    assert_eq!(
        opened,
        0,
        "open must admit the threaded vm_jit_* guest (no eligible leaf, jit importer) (status {})",
        temen_status()
    );

    let (mut jit_invokes, mut entries) = (0u32, 0u32);
    loop {
        match temen_coop_run() {
            COOP_RUN_JIT_INVOKE => {
                jit_invokes += 1;
                assert!(jit_invokes < 50, "runaway invokes");
                // #717: the event's committed extent is the grown window (a declared-only bound would
                // refuse the unit's probe store and diverge from the oracle).
                assert_eq!(
                    temen_coop_mapped(),
                    65536 + 16384,
                    "the JIT_INVOKE mapped operand carries the grown extent"
                );
                let n = temen_coop_jit_result_types_len();
                match service_coop_jit_on_wasmi(n) {
                    Ok(res) => temen_coop_deliver_jit(res.as_ptr(), res.len()),
                    Err(code) => temen_coop_deliver_jit_trap(code),
                }
            }
            // The worker's entry, which returns 0 at once, is the one function that tiers up
            // (#1414 ED-1).
            COOP_RUN_TIERUP => {
                entries += 1;
                assert_eq!(temen_coop_func(), 1, "only the worker's entry tiers up");
                match service_coop_on_wasmi(1) {
                    Ok(res) => temen_coop_deliver(res.as_ptr(), res.len()),
                    Err(code) => temen_coop_deliver_trap(code),
                }
            }
            COOP_RUN_DONE => break,
            ev => panic!("unexpected pump event {ev} (status {})", temen_status()),
        }
    }
    // Non-vacuity: the unit ran on its emitted wasm on the cooperative driver (which also multiplexed
    // the spawned worker — a topology the single-vCPU vm_jit pump declines).
    assert_eq!(
        jit_invokes, 1,
        "expected exactly one emitted Jit.invoke, got {jit_invokes}"
    );
    assert_eq!(entries, 1, "the worker's entry tiered up");

    assert_eq!(temen_status(), want.status, "status parity with the oracle");
    assert_eq!(
        temen_coop_value(),
        want.value,
        "value parity with the oracle"
    );
    // SAFETY: capture slots staged by the DONE arm; this thread is the only accessor (FFI_LOCK).
    let got_out =
        unsafe { std::slice::from_raw_parts(temen_stdout_ptr(), temen_stdout_len()) }.to_vec();
    assert_eq!(got_out, want.stdout, "stdout parity with the oracle");
    temen_coop_close();
}

#[test]
fn coop_tierup_pump_matches_the_bytecode_oracle() {
    let _g = ffi_guard();
    let m = temen_text::parse_module(&coop_guest_text()).expect("parse");
    temen_verify::verify_module(&m).expect("verify");
    let bytes = temen_encode::encode_module(&m);

    // The oracle: the plain bytecode path the page falls back to today (multiplexes the threads
    // cooperatively on the interpreter — INVARIANTS.md #9).
    let want = onramp_exec_root(&m, b"");
    assert_eq!(want.status, STATUS_OK, "oracle sanity");
    assert_eq!(want.value, 38, "oracle: f(3) + f(5) = 16 + 22 = 38");
    assert_eq!(
        want.stdout,
        38i64.to_le_bytes().to_vec(),
        "oracle streams the staged sum"
    );

    // The cooperative tier-up pump under test.
    let opened = temen_coop_open(
        bytes.as_ptr(),
        bytes.len(),
        core::ptr::null(),
        0,
        0,
        core::ptr::null(),
        0,
        0,
    );
    assert_eq!(
        opened,
        0,
        "open must accept the threaded eligible-leaf guest (status {})",
        temen_status()
    );

    // The worker's entry f1 and the leaf f2 both return one value.
    let n_results = m.funcs[2].results.len();
    let mut funcs = Vec::new();
    loop {
        match temen_coop_run() {
            COOP_RUN_TIERUP => {
                assert!(funcs.len() < 50, "runaway tier-ups");
                funcs.push(temen_coop_func());
                match service_coop_on_wasmi(n_results) {
                    Ok(res) => temen_coop_deliver(res.as_ptr(), res.len()),
                    Err(code) => temen_coop_deliver_trap(code),
                }
            }
            COOP_RUN_DONE => break,
            ev => panic!("unexpected pump event {ev} (status {})", temen_status()),
        }
    }
    // Non-vacuity: exactly two tier-ups — the root's `call 2` and the worker's entry, which runs
    // its own call to the leaf in emitted code (#1414 ED-1) — proving the cooperative driver tiered
    // up across both vCPUs (the single-vCPU pump would have declined the spawn entirely).
    funcs.sort();
    assert_eq!(
        funcs,
        [1, 2],
        "the worker's entry and the root's leaf call tier up"
    );

    assert_eq!(temen_status(), want.status, "status parity with the oracle");
    assert_eq!(
        temen_coop_value(),
        want.value,
        "value parity with the oracle"
    );
    assert_eq!(
        temen_run_value(),
        want.value,
        "the page-facing `temen_run_value` slot is staged too"
    );
    // SAFETY: capture slots staged by the DONE arm; this thread is the only accessor (FFI_LOCK).
    let got_out =
        unsafe { std::slice::from_raw_parts(temen_stdout_ptr(), temen_stdout_len()) }.to_vec();
    assert_eq!(got_out, want.stdout, "stdout parity with the oracle");
    temen_coop_close();
}

/// A guest whose `_start` makes one call of function 1, which counts to 50 000 in a loop and returns
/// the sum of the counts, then writes it to stdout.
fn one_long_call_text() -> String {
    let out_h = onramp_out_handle();
    format!(
        r#"memory 16
func () -> (i64) {{
block 0 () {{
  vn = i64.const 50000
  vr = call 1 (vn)
  vsl = i64.const {SLOT}
  i64.store vsl vr
  vout = i32.const {out_h}
  vlen8 = i64.const 8
  vw = call.cap 0 1 (i64, i64) -> (i64) vout (vsl, vlen8)
  return vr
  }}
}}
func (i64) -> (i64) {{
block 0 (vn: i64) {{
  v0 = i64.const 0
  br 1(vn, v0, v0)
}}
block 1 (vm: i64, vk: i64, vs: i64) {{
  vlt = i64.lt_s vk vm
  br_if vlt 2(vm, vk, vs) 3(vs)
}}
block 2 (am: i64, ak: i64, as: i64) {{
  v1 = i64.const 1
  ak1 = i64.add ak v1
  as1 = i64.add as ak
  br 1(am, ak1, as1)
}}
block 3 (rs: i64) {{
  return rs
  }}
}}
export 0 func "_start" 0
"#
    )
}

/// A guest whose `_start` calls function 1 40 times in a loop, then writes the sum of the results to
/// stdout. Function 1 counts to `iters` in a loop and returns the sum of the counts.
fn many_calls_text(iters: u32) -> String {
    let out_h = onramp_out_handle();
    format!(
        r#"memory 16
func () -> (i64) {{
block 0 () {{
  v0 = i64.const 0
  br 1(v0, v0)
}}
block 1 (vk: i64, vs: i64) {{
  vn = i64.const 40
  vlt = i64.lt_s vk vn
  br_if vlt 2(vk, vs) 3(vs)
}}
block 2 (ak: i64, as: i64) {{
  vi = i64.const {iters}
  vr = call 1 (vi)
  v1 = i64.const 1
  ak1 = i64.add ak v1
  as1 = i64.add as vr
  br 1(ak1, as1)
}}
block 3 (rs: i64) {{
  vsl = i64.const {SLOT}
  i64.store vsl rs
  vout = i32.const {out_h}
  vlen8 = i64.const 8
  vw = call.cap 0 1 (i64, i64) -> (i64) vout (vsl, vlen8)
  return rs
  }}
}}
func (i64) -> (i64) {{
block 0 (vn: i64) {{
  v0 = i64.const 0
  br 1(vn, v0, v0)
}}
block 1 (vm: i64, vk: i64, vs: i64) {{
  vlt = i64.lt_s vk vm
  br_if vlt 2(vm, vk, vs) 3(vs)
}}
block 2 (am: i64, ak: i64, as: i64) {{
  v1 = i64.const 1
  ak1 = i64.add ak v1
  as1 = i64.add as ak
  br 1(am, ak1, as1)
}}
block 3 (rs: i64) {{
  return rs
  }}
}}
export 0 func "_start" 0
"#
    )
}

/// Open `src` on the coop driver and drive it to completion on wasmi, returning the functions its
/// tier-ups named. Parity with the oracle is asserted: the tier-up rule changes which tier runs,
/// never the result. The caller holds [`FFI_LOCK`].
fn drive_coop(src: &str, what: &str) -> Vec<i32> {
    let m = temen_text::parse_module(src).expect("parse");
    temen_verify::verify_module(&m).expect("verify");
    let bytes = temen_encode::encode_module(&m);
    let want = onramp_exec_root(&m, b"");
    assert_eq!(want.status, STATUS_OK, "oracle sanity ({what})");
    let opened = temen_coop_open(
        bytes.as_ptr(),
        bytes.len(),
        core::ptr::null(),
        0,
        0,
        core::ptr::null(),
        0,
        0,
    );
    assert_eq!(opened, 0, "open ({what}) status {}", temen_status());
    let mut tierups = Vec::new();
    loop {
        match temen_coop_run() {
            COOP_RUN_TIERUP => {
                tierups.push(temen_coop_func());
                assert!(tierups.len() < 50, "runaway tier-ups ({what})");
                match service_coop_on_wasmi(1) {
                    Ok(res) => temen_coop_deliver(res.as_ptr(), res.len()),
                    Err(code) => temen_coop_deliver_trap(code),
                }
            }
            COOP_RUN_DONE => break,
            ev => panic!("unexpected event {ev} ({what}, status {})", temen_status()),
        }
    }
    assert_eq!(temen_status(), want.status, "status parity ({what})");
    assert_eq!(temen_coop_value(), want.value, "value parity ({what})");
    // SAFETY: DONE-arm capture slots; sole accessor under FFI_LOCK.
    let got_out =
        unsafe { std::slice::from_raw_parts(temen_stdout_ptr(), temen_stdout_len()) }.to_vec();
    assert_eq!(got_out, want.stdout, "stdout parity ({what})");
    temen_coop_close();
    tierups
}

/// #2474 — a coop run's calls tier up on the work they do ([`temen_coop_set_hotness`]), with
/// **identical** guest-observable results whichever tier runs them (INVARIANTS.md #9):
/// - At the production default every eligible function starts tiering up: each of
///   [`coop_guest_text`]'s tasks tiers its one call up, and one long call tiers up at its start.
/// - A function whose calls turn out light backs off after one window of them: of 40 calls that each
///   count to 2, the first window's tier up and the rest interpret. Calls that each count to 1000
///   repay the crossing, as their host reports the fuel they burned, so all 40 tier up.
/// - At `0, 0` every eligible call tiers up, light or not.
#[test]
fn calls_tier_up_on_the_work_they_do() {
    // The guard restores the production default on drop.
    let _g = ffi_guard();
    let drive = drive_coop;
    let light = coop_guest_text();
    temen_coop_reset_hotness();
    let mut first = drive(&light, "light calls, the default");
    first.sort_unstable();
    assert_eq!(
        first,
        [1, 2],
        "the worker's entry and the root's call of the leaf, before either is seen"
    );
    assert_eq!(
        drive(&one_long_call_text(), "one long call, the default"),
        [1],
        "the long call tiers up at its start"
    );
    assert_eq!(
        drive(&many_calls_text(2), "many light calls, the default"),
        [1; 8],
        "the callee backs off after a window of calls too light to repay a crossing"
    );
    assert_eq!(
        drive(&many_calls_text(1000), "many heavy calls, the default"),
        [1; 40],
        "the callee's emitted calls repay the crossing, so it stays hot"
    );
    temen_coop_set_hotness(0, 0);
    assert_eq!(
        drive(&many_calls_text(2), "many light calls, every call"),
        [1; 40],
        "every call tiers up"
    );
}

/// #2503 — a Run of the program the last open ran reuses its region emit ([`temen_coop_region_emits`]
/// counts the ones made): another program, or another emitter cap, is emitted anew. A reused emit
/// tiers up by the rule as it is at its open, with the same results.
#[test]
fn a_reopened_program_reuses_its_region_emit() {
    let _g = ffi_guard();
    temen_coop_reset_hotness();
    // Programs no other test opens, so what an earlier test left in the cache is not one of them.
    let (a, b) = (many_calls_text(5), many_calls_text(6));
    let made = temen_coop_region_emits;
    let before = made();
    assert_eq!(drive_coop(&a, "a, first"), [1; 8]);
    assert_eq!(made(), before + 1, "the first open of a program emits it");
    temen_coop_set_hotness(0, 0);
    assert_eq!(
        drive_coop(&a, "a, again"),
        [1; 40],
        "the reused emit tiers up by the rule its open reads"
    );
    assert_eq!(made(), before + 1, "the next open of it reuses the emit");
    temen_coop_reset_hotness();
    assert_eq!(drive_coop(&b, "b"), [1; 8]);
    assert_eq!(made(), before + 2, "another program is emitted");
    assert_eq!(drive_coop(&a, "a, after b"), [1; 8]);
    assert_eq!(
        made(),
        before + 3,
        "only the program the last open ran is kept"
    );
    temen_coop_set_emit_cap(1 << 20);
    assert_eq!(drive_coop(&a, "a, another cap"), [1; 8]);
    temen_coop_set_emit_cap(0);
    assert_eq!(
        made(),
        before + 4,
        "the emitter's cap is part of what an emit is made from"
    );
}

// ============================================================================================
// #926 slice 2f: the B2 driver-table half — `call.dyn` tiers up on the cooperative path.
// A persistent driver (the Rust twin of `driveCoopTierupRun`) with **one shared funcref table**
// resynced from the engine's slot mirror (`temen_coop_nfuncs`/`temen_coop_slot_code`/…) at each event, so
// an emitted `call.dyn` dispatches natively (to a program `f{i}` or an installed unit's `f0`) or
// through a bounce shim, exactly as the browser would. The single-shot analogue is `tierup_driver.rs`.
// ============================================================================================

/// Per-store host state: the shared memory, every live instance's `"mapped"`/`"fuel"` globals (the
/// #717 fan-out set), and the bounce log (the edges that went through `env.call_interp`).
#[derive(Default)]
struct DriverData {
    mem: Option<Memory>,
    mapped_globals: Vec<wasmi::Global>,
    fuel_globals: Vec<wasmi::Global>,
    /// #1009 paged: the emitted `"pagestate"` globals (the coop twin of the pump driver's).
    pagestate_globals: Vec<wasmi::Global>,
    /// #1312: the emitted `"win"` globals — the live window base. This harness mirrors the window at
    /// a fixed `WIN_BASE`, so the value never changes; writing it after each bounce mirrors what the
    /// JS driver must do over the engine's own (relocating) backing, and pins that the emitted entry
    /// publish and the host write agree.
    win_globals: Vec<wasmi::Global>,
    bounces: Vec<u32>,
    /// The wasmi engine, dispatch table, main emitted module, installed-unit instances, and bounce
    /// shims live in the store data (not on [`CoopB2Driver`]) so the `env.call_interp` host function
    /// can rebuild the table from *inside* a bounce ([`sync_table_in`], #1233).
    engine: Option<Engine>,
    table: Option<Table>,
    main: Option<Instance>,
    unit_insts: HashMap<UnitKey, Instance>,
    /// Bounce shims keyed by `(slot, occupant code)` (`-2` = a program-function slot) so an
    /// uninstall/reinstall regenerates against the new occupant's signature.
    shims: HashMap<(u32, i64), Func>,
    /// #1009: the dispatch-table generation the shared table was last synced at (mirrors the JS
    /// driver's cache so an install re-syncs and a no-install run syncs once). `-1` = never.
    synced_gen: i64,
    /// #1233: bounces that found the slot mirror moved underneath the running emitted frame (a §22
    /// install/uninstall *during* an event) and re-synced the table before returning to it.
    bounce_syncs: u32,
    /// #1627 control: hand every bounce an empty spill, as a driver that forgot the cursor would.
    drop_spill: bool,
    /// #1954: the scratch of the leaf call that parked (`temen_coop_call_interp` returned `2`), whose
    /// results [`COOP_RUN_RESUME`] brings.
    parked_args: Option<i32>,
    /// #1822: the code the running emitted frames last passed to `env.trap`, handed to the trap
    /// deliver as the JS driver's `lastTrap` is (reset at each event's entry, in `prime`).
    last_trap: i32,
    /// Native 64-bit `wasmi` mirror metadata for aliased `SharedRegion` runs (`(win_off, len, writable)`).
    backed: Vec<(u64, usize, bool)>,
}

/// #1954: the host error a parked leaf call unwinds wasmi with — resumable, as JSPI suspends the
/// emitted frames on a promise.
#[derive(Debug)]
struct Parked;
impl std::fmt::Display for Parked {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("parked")
    }
}
impl wasmi::core::HostError for Parked {}

/// Key of an instantiated §22 unit: an **installed** slot's unit by its append-only `(domain, unit)`
/// identity (packed, [`temen_coop_slot_unit`]) — its code handle may be `release`d while the slot
/// lives on (#1233) — or a surfaced `Jit.invoke`'s unit by its (live) code handle.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum UnitKey {
    Unit(i64),
    Code(i32),
}

/// Widen the mirrored memory so `[0, need)` is addressable — the window can now **grow** mid-run
/// (#1312), and with it the page-state table that sits just past it.
fn ensure_mirror(store: impl wasmi::AsContextMut, mem: Memory, need: usize) {
    let mut store = store;
    let want = need.div_ceil(1 << 16) as u64;
    let have = mem.size(&store);
    if want > have {
        mem.grow(&mut store, want - have).expect("mirror grows");
    }
}

struct CoopB2Driver {
    store: Store<DriverData>,
    memory: Memory,
}

/// The live window right now — base **and** length re-read together. Never cache either across a
/// bounce or an event: a `vm_map` grow reallocates the engine's backing, moving the base and
/// extending the length (#1312).
fn live_win() -> (*mut u8, usize) {
    (temen_coop_win_ptr() as *mut u8, temen_coop_win_len())
}

/// The `env.call_interp` host function: bounce an interpreter-resident edge onto the paused vCPU
/// over the live window, then re-sync every emitted-side mirror the callback may have moved.
fn call_interp_host(
    mut c: Caller<'_, DriverData>,
    target: i32,
    args_ptr: i32,
) -> Result<(), wasmi::Error> {
    let mem = c.data().mem.unwrap();
    let (win_ptr, win_len) = live_win();
    // Make the emitted frames' window writes visible to the engine before the callback.
    let mut w = vec![0u8; win_len];
    mem.read(&c, WIN_BASE as usize, &mut w).unwrap();
    // SAFETY: the paused task is parked on the pending event; the window is exclusive.
    unsafe { std::slice::from_raw_parts_mut(win_ptr, win_len) }.copy_from_slice(&w);
    let backed_prev = c.data().backed.clone();
    sync_backed_out(&c, mem, &backed_prev);
    let mut slots = [0u8; 512];
    mem.read(&c, args_ptr as usize, &mut slots).unwrap();
    // #1627: the browser shares memory with the run's spill buffer; here the emitted frames pushed
    // into the mirror, so copy `[base, cursor)` into the buffer and pass its length.
    let mut spill_len = 0;
    if temen_coop_spill_bytes() != 0 && !c.data().drop_spill {
        let mut cur = [0u8; 4];
        mem.read(
            &c,
            ENV_PTR as usize + temen_wasmjit_spill_sp_off(),
            &mut cur,
        )
        .unwrap();
        let mut words = vec![0u8; (u32::from_le_bytes(cur) - SPILL_BASE) as usize];
        mem.read(&c, SPILL_BASE as usize, &mut words).unwrap();
        spill_len = words.len() / 8;
        // SAFETY: the run's buffer is `temen_coop_spill_bytes` long, far more than the mirror.
        unsafe { std::slice::from_raw_parts_mut(temen_coop_spill_ptr() as *mut u8, words.len()) }
            .copy_from_slice(&words);
    }
    let mut tls_bytes = [0u8; 8];
    mem.read(
        &c,
        ENV_PTR as usize + temen_wasmjit_tls_off(),
        &mut tls_bytes,
    )
    .unwrap();
    temen_coop_set_tls(i64::from_le_bytes(tls_bytes));
    let rc = temen_coop_call_interp(target as u32, slots.as_mut_ptr(), spill_len);
    if rc == 2 {
        // #1954: the call parked — suspend the leaf's frames (the JS driver's JSPI promise) until
        // `COOP_RUN_RESUME` brings its results.
        c.data_mut().parked_args = Some(args_ptr);
        c.data_mut().bounces.push(target as u32);
        return Err(wasmi::Error::host(Parked));
    }
    // #1312: the callback may have `vm_map`-grown the window, which reallocates and can relocate
    // the engine's backing — re-read BOTH base and length, and widen the mirror to match before
    // copying back.
    let (win_ptr, win_len) = live_win();
    let live = unsafe { std::slice::from_raw_parts(win_ptr, win_len) };
    let (mirror_span, backed_meta) = sync_backed_in(&mut c, mem, live);
    c.data_mut().backed = backed_meta;
    mem.write(&mut c, args_ptr as usize, &slots).unwrap();
    mem.write(
        &mut c,
        ENV_PTR as usize + temen_wasmjit_tls_off(),
        &temen_coop_tls().to_le_bytes(),
    )
    .unwrap();
    // #1233: the callback may have been a `vm_jit_install`/`uninstall` issued from the emitted frame
    // itself (Forth's outer interpreter defining a word) — the slot mirror moved mid-event, and the
    // frame's next `call.dyn` must find the new occupant. Re-sync the table now, before the globals
    // fan-out below so a unit instantiated here is primed with them too.
    if rc == 0 && sync_table_in(&mut c) {
        c.data_mut().bounce_syncs += 1;
    }
    // The mirror's base never moves, so this is a no-op here — but it is the write the JS driver
    // must make over the engine's relocating backing, so make it anyway.
    for g in c.data().win_globals.clone() {
        g.set(&mut c, Val::I32(WIN_BASE as i32)).unwrap();
    }
    // #717 fan-out: a bounced callback may have `vm_map`-grown the window. #1009 paged: the grow
    // refreshed the page-state table (`call_interp` rebuilt it) — fan the fresh coverage to
    // `"mapped"`, re-copy the table, re-point `"pagestate"`.
    if temen_coop_paged() != 0 {
        let cover = temen_coop_mapped();
        for g in c.data().mapped_globals.clone() {
            g.set(&mut c, Val::I64(cover)).unwrap();
        }
        let plen = temen_coop_pagestate_len();
        // SAFETY: pending-event SoftMMU PTE table, stable until the deliver.
        let raw = unsafe { std::slice::from_raw_parts(temen_coop_pagestate_ptr(), plen) };
        let table = relocate_ptes_for_wasmi(raw, WIN_BASE);
        let table_base = (WIN_BASE as usize + mirror_span).next_multiple_of(4);
        ensure_mirror(&mut c, mem, table_base + plen);
        mem.write(&mut c, table_base, &table).unwrap();
        for g in c.data().pagestate_globals.clone() {
            g.set(&mut c, Val::I32(table_base as i32)).unwrap();
        }
    } else {
        let now = temen_coop_mapped_now();
        for g in c.data().mapped_globals.clone() {
            g.set(&mut c, Val::I64(now)).unwrap();
        }
    }
    c.data_mut().bounces.push(target as u32);
    if rc != 0 {
        return Err(wasmi::Error::from(
            wasmi::core::TrapCode::UnreachableCodeReached,
        ));
    }
    Ok(())
}

/// Instantiate an emitted module (main, unit, or shim) against the shared memory/table and the
/// cooperative live-state bounce, registering its `"mapped"`/`"fuel"` globals for the fan-out set.
/// Generic over the store context so it also runs from inside [`call_interp_host`]: a unit installed
/// *during* an event is instantiated by the bounce that installed it (#1233).
fn instantiate_in(mut ctx: impl AsContextMut<Data = DriverData>, wasm: &[u8]) -> Instance {
    let engine = ctx.as_context().data().engine.clone().expect("engine set");
    let memory = ctx.as_context().data().mem.expect("memory set");
    let table = ctx.as_context().data().table.expect("table set");
    let module = WModule::new(&engine, wasm).expect("emitted wasm must validate");
    let mut linker: Linker<DriverData> = Linker::new(&engine);
    linker.define("env", "memory", memory).unwrap();
    linker
        .define("env", "__indirect_function_table", table)
        .unwrap();
    linker
        .func_wrap("env", "trap", |mut c: Caller<'_, DriverData>, code: i32| {
            c.data_mut().last_trap = code;
        })
        .unwrap();
    linker
        .func_wrap("env", "call_interp", call_interp_host)
        .unwrap();
    let instance = linker
        .instantiate(&mut ctx, &module)
        .unwrap()
        .start(&mut ctx)
        .unwrap();
    if let Some(g) = instance.get_global(&ctx, "mapped") {
        ctx.as_context_mut().data_mut().mapped_globals.push(g);
    }
    if let Some(g) = instance.get_global(&ctx, "fuel") {
        // A unit instantiated mid-event (from a bounce) never passes through `prime` — give it the
        // event's budget now; `prime` re-sets every registered global at the next event anyway.
        g.set(&mut ctx, Val::I64(1 << 61)).unwrap();
        ctx.as_context_mut().data_mut().fuel_globals.push(g);
    }
    if let Some(g) = instance.get_global(&ctx, "pagestate") {
        ctx.as_context_mut().data_mut().pagestate_globals.push(g);
    }
    if let Some(g) = instance.get_global(&ctx, "win") {
        ctx.as_context_mut().data_mut().win_globals.push(g);
    }
    instance
}

/// Get-or-build the bounce shim for `slot` (occupant `code`, `-2` = program function).
fn shim_in(mut ctx: impl AsContextMut<Data = DriverData>, slot: u32, code: i64) -> Option<Func> {
    if let Some(f) = ctx.as_context().data().shims.get(&(slot, code)) {
        return Some(*f);
    }
    let len = temen_coop_shim_wasm(slot);
    if len == 0 {
        return None;
    }
    let bytes = unsafe { std::slice::from_raw_parts(temen_coop_shim_ptr(), len) }.to_vec();
    let inst = instantiate_in(&mut ctx, &bytes);
    let f = inst.get_func(&ctx, "t").expect("shim exports t");
    ctx.as_context_mut()
        .data_mut()
        .shims
        .insert((slot, code), f);
    Some(f)
}

/// Rebuild the shared table from the engine's slot mirror whenever its generation moved; returns
/// whether it did. Called at each event boundary and — #1233 — from inside [`call_interp_host`]
/// after every bounce: a guest that `vm_jit_install`s from an *emitted* frame (Forth's outer
/// interpreter defining a word, then `call.dyn`ing it) bumps the generation mid-event, and the
/// frame's next `call_indirect` must find the new occupant, not a stale or empty slot. The install
/// itself is a host-serviced bounce, so re-syncing there makes the table exact again before emitted
/// code resumes — the dispatch-table twin of the post-bounce page-state / `"mapped"` re-sync.
fn sync_table_in(mut ctx: impl AsContextMut<Data = DriverData>) -> bool {
    let gen = temen_coop_table_gen() as i64;
    if gen == ctx.as_context().data().synced_gen {
        return false;
    }
    let main = ctx.as_context().data().main.expect("main instantiated");
    let table = ctx.as_context().data().table.expect("table set");
    let nfuncs = temen_coop_nfuncs();
    let tsize = 1usize << temen_coop_table_log2();
    for slot in 0..tsize {
        let entry: Option<Func> = if slot < nfuncs {
            match main.get_func(&ctx, &format!("f{slot}")) {
                Some(f) => Some(f),
                None => shim_in(&mut ctx, slot as u32, -2),
            }
        } else {
            let uid = temen_coop_slot_unit(slot as u32);
            if uid < 0 {
                None
            } else {
                // #1233: the unit is keyed and fetched by its `(domain, unit)` identity — by the time
                // of a later rebuild the guest has typically `release`d the code handle (compile →
                // install → release), which would make a by-handle fetch come back empty and null
                // the slot under a live installed unit.
                let key = UnitKey::Unit(uid);
                let cached = ctx.as_context().data().unit_insts.get(&key).copied();
                let inst = match cached {
                    Some(i) => Some(i),
                    None => {
                        let len = temen_coop_jit_wasm_by_slot_len(slot as u32);
                        (len > 0).then(|| {
                            let bytes = unsafe {
                                std::slice::from_raw_parts(temen_coop_jit_wasm_by_handle_ptr(), len)
                            }
                            .to_vec();
                            let i = instantiate_in(&mut ctx, &bytes);
                            ctx.as_context_mut().data_mut().unit_insts.insert(key, i);
                            i
                        })
                    }
                };
                let fn_idx = temen_coop_slot_func(slot as u32);
                let exp = format!("f{fn_idx}");
                match inst {
                    Some(i) => i
                        .get_func(&ctx, &exp)
                        .or_else(|| shim_in(&mut ctx, slot as u32, uid)),
                    // Interpreter-only unit ⇒ a bounce shim, keyed (like the unit cache) on the
                    // identity rather than the guest-revocable handle (#1339).
                    None => shim_in(&mut ctx, slot as u32, uid),
                }
            }
        };
        let fr = entry.map_or_else(FuncRef::null, FuncRef::new);
        table.set(&mut ctx, slot as u64, Val::FuncRef(fr)).unwrap();
    }
    ctx.as_context_mut().data_mut().synced_gen = gen;
    true
}

impl CoopB2Driver {
    /// Build the driver for the freshly opened coop session: memory sized for the mirrored window, the
    /// shared table (sized to the engine's `call.dyn` mask), and the main emitted module.
    fn new() -> CoopB2Driver {
        let engine = Engine::default();
        let mut store: Store<DriverData> = Store::new(
            &engine,
            DriverData {
                synced_gen: -1,
                ..DriverData::default()
            },
        );
        let pages = ((WIN_BASE as usize + temen_coop_win_len()) as u32).div_ceil(1 << 16) + 1;
        let memory = Memory::new(&mut store, MemoryType::new(pages, None)).unwrap();
        let tsize = 1u32 << temen_coop_table_log2();
        let table = Table::new(
            &mut store,
            TableType::new(wasmi::core::ValType::FuncRef, tsize, Some(tsize)),
            Val::FuncRef(FuncRef::null()),
        )
        .unwrap();
        {
            let d = store.data_mut();
            d.mem = Some(memory);
            d.engine = Some(engine);
            d.table = Some(table);
        }
        // #1954: a run whose root runs whole as a leaf has no region emit — its program 0 is the leaf;
        // an interpreted run (`COOP_NO_REGIONS`, root not a leaf) has nothing emitted at all.
        // SAFETY: the session's emitted bytes, live until it closes.
        let main_wasm = unsafe {
            match (temen_coop_wasm_len(), temen_coop_program_wasm_len(0)) {
                (0, 0) => Vec::new(),
                (0, n) => std::slice::from_raw_parts(temen_coop_program_wasm_ptr(0), n).to_vec(),
                (n, _) => std::slice::from_raw_parts(temen_coop_wasm_ptr(), n).to_vec(),
            }
        };
        if !main_wasm.is_empty() {
            let main = instantiate_in(&mut store, &main_wasm);
            store.data_mut().main = Some(main);
        }
        CoopB2Driver { store, memory }
    }

    /// Per-event table sync (see [`sync_table_in`]).
    fn sync_table(&mut self) {
        sync_table_in(&mut self.store);
    }

    /// Sync window + globals into the shared instances before running an emitted entry.
    fn prime(&mut self, mapped: i64) {
        self.store.data_mut().last_trap = 0;
        // #1312: read the window's base and length per event — a previous event's `vm_map` may have
        // grown (and relocated) it — and widen the mirror to whatever it is now.
        let (win_ptr, win_len) = live_win();
        // SAFETY: the paused task is parked on the pending event; the window is exclusive.
        let live = unsafe { std::slice::from_raw_parts(win_ptr, win_len) };
        let (mirror_span, backed_meta) = sync_backed_in(&mut self.store, self.memory, live);
        self.store.data_mut().backed = backed_meta;
        self.memory
            .write(&mut self.store, ENV_PTR as usize, &i64::MAX.to_le_bytes())
            .unwrap();
        // #1627: every event is an outermost entry — re-arm the spill cursor at the region's base.
        let mut cursor = SPILL_BASE.to_le_bytes().to_vec();
        cursor.extend_from_slice(&SPILL_END.to_le_bytes());
        let off = ENV_PTR as usize + temen_wasmjit_spill_sp_off();
        self.memory.write(&mut self.store, off, &cursor).unwrap();
        self.memory
            .write(
                &mut self.store,
                ENV_PTR as usize + temen_wasmjit_tls_off(),
                &temen_coop_tls().to_le_bytes(),
            )
            .unwrap();
        for g in self.store.data().mapped_globals.clone() {
            g.set(&mut self.store, Val::I64(mapped)).unwrap();
        }
        for g in self.store.data().fuel_globals.clone() {
            g.set(&mut self.store, Val::I64(1 << 61)).unwrap();
        }
        // #1312: the emitted entry publishes `win` itself, so this only pins that the two agree.
        for g in self.store.data().win_globals.clone() {
            g.set(&mut self.store, Val::I32(WIN_BASE as i32)).unwrap();
        }
        // #1009 paged: copy the page-state table in after the window and point `"pagestate"` at it
        // (the browser shares memory, zero-copy; here the emitted module has its own).
        if temen_coop_paged() != 0 {
            let plen = temen_coop_pagestate_len();
            // SAFETY: pending-event SoftMMU PTE table, stable until the deliver.
            let raw = unsafe { std::slice::from_raw_parts(temen_coop_pagestate_ptr(), plen) };
            let table = relocate_ptes_for_wasmi(raw, WIN_BASE);
            let table_base = (WIN_BASE as usize + mirror_span).next_multiple_of(4);
            ensure_mirror(&mut self.store, self.memory, table_base + plen);
            self.memory
                .write(&mut self.store, table_base, &table)
                .unwrap();
            for g in self.store.data().pagestate_globals.clone() {
                g.set(&mut self.store, Val::I32(table_base as i32)).unwrap();
            }
        }
    }

    /// Mirror the emitted writes back into the live window before the vCPU resumes.
    fn writeback(&mut self) {
        let mut tls_bytes = [0u8; 8];
        self.memory
            .read(
                &self.store,
                ENV_PTR as usize + temen_wasmjit_tls_off(),
                &mut tls_bytes,
            )
            .unwrap();
        temen_coop_set_tls(i64::from_le_bytes(tls_bytes));
        // #1312: re-read — the emitted region's bounces may have grown and relocated the window.
        let (win_ptr, win_len) = live_win();
        ensure_mirror(&mut self.store, self.memory, WIN_BASE as usize + win_len);
        let mut buf = vec![0u8; win_len];
        self.memory
            .read(&self.store, WIN_BASE as usize, &mut buf)
            .unwrap();
        // SAFETY: see above.
        unsafe { std::slice::from_raw_parts_mut(win_ptr, win_len) }.copy_from_slice(&buf);
        let backed = self.store.data().backed.clone();
        sync_backed_out(&self.store, self.memory, &backed);
    }

    /// Service the pending TIERUP through the shared table (#880): sync window/table/globals, run the
    /// main module's `f{func}` (whose `call.dyn` now dispatches through the table), deliver.
    fn service_tierup(&mut self, n_results: usize) {
        self.sync_table();
        self.prime(temen_coop_mapped());
        let func = temen_coop_func();
        let main = self.store.data().main.expect("main instantiated");
        let f = main
            .get_func(&self.store, &format!("f{func}"))
            .unwrap_or_else(|| panic!("f{func} not exported"));
        let n = temen_coop_argv_len();
        // SAFETY: pending-event operand stash, stable until the deliver.
        let argv = unsafe { std::slice::from_raw_parts(temen_coop_argv_ptr(), n) };
        let mut params = vec![Val::I32(WIN_BASE as i32), Val::I32(ENV_PTR as i32)];
        params.extend(argv.iter().map(|a| Val::I64(*a)));
        let mut results: Vec<Val> = (0..n_results).map(|_| Val::I64(0)).collect();
        let ran = f.call(&mut self.store, &params, &mut results);
        self.writeback();
        match ran {
            Ok(()) => {
                let slots: Vec<i64> = results
                    .iter()
                    .map(|v| match v {
                        Val::I64(x) => *x,
                        Val::I32(x) => *x as i64,
                        _ => panic!("non-integer TIERUP result"),
                    })
                    .collect();
                temen_coop_deliver(slots.as_ptr(), slots.len());
            }
            Err(ref e) => temen_coop_deliver_trap(wasmi_trap_code(e, self.store.data().last_trap)),
        }
    }

    /// Service the pending JIT_INVOKE: sync window/table/globals, run the invoked unit's `f0` (whose
    /// `call.dyn` dispatches through the shared table), deliver results or the trap.
    fn service_jit_invoke(&mut self) {
        self.sync_table();
        let code = temen_coop_jit_code();
        let key = UnitKey::Code(code);
        let inst = match self.store.data().unit_insts.get(&key).copied() {
            Some(i) => i,
            None => {
                let bytes = unsafe {
                    std::slice::from_raw_parts(temen_coop_jit_wasm_ptr(), temen_coop_jit_wasm_len())
                }
                .to_vec();
                let i = instantiate_in(&mut self.store, &bytes);
                self.store.data_mut().unit_insts.insert(key, i);
                i
            }
        };
        // Prime AFTER instantiating `inst` (matching `coop-driver.js`) so the freshly registered
        // unit's `mapped`/`pagestate`/`fuel`/`win` globals receive this event's values on invoke 1.
        self.prime(temen_coop_mapped());
        let f0 = inst.get_func(&self.store, "f0").expect("unit exports f0");
        let n = temen_coop_argv_len();
        // SAFETY: pending-event operand stash, stable until the deliver.
        let argv = unsafe { std::slice::from_raw_parts(temen_coop_argv_ptr(), n) };
        let ptypes = unsafe { std::slice::from_raw_parts(temen_coop_jit_param_types_ptr(), n) };
        let mut params = vec![Val::I32(WIN_BASE as i32), Val::I32(ENV_PTR as i32)];
        for (a, tc) in argv.iter().zip(ptypes) {
            params.push(match tc {
                0 => Val::I32(*a as i32),
                1 => Val::I64(*a),
                2 => Val::F32(f32::from_bits(*a as u32).into()),
                _ => Val::F64(f64::from_bits(*a as u64).into()),
            });
        }
        let rn = temen_coop_jit_result_types_len();
        let rtypes = unsafe { std::slice::from_raw_parts(temen_coop_jit_result_types_ptr(), rn) };
        let mut results: Vec<Val> = rtypes
            .iter()
            .map(|tc| match tc {
                0 => Val::I32(0),
                1 => Val::I64(0),
                2 => Val::F32(0f32.into()),
                _ => Val::F64(0f64.into()),
            })
            .collect();
        let ran = f0.call(&mut self.store, &params, &mut results);
        self.writeback();
        match ran {
            Ok(()) => {
                let slots: Vec<i64> = results
                    .iter()
                    .zip(rtypes)
                    .map(|(v, _)| match v {
                        Val::I32(x) => *x as i64,
                        Val::I64(x) => *x,
                        Val::F32(x) => f32::from(*x).to_bits() as i64,
                        Val::F64(x) => f64::from(*x).to_bits() as i64,
                        _ => panic!("non-scalar result"),
                    })
                    .collect();
                temen_coop_deliver_jit(slots.as_ptr(), slots.len());
            }
            Err(ref e) => {
                temen_coop_deliver_jit_trap(wasmi_trap_code(e, self.store.data().last_trap))
            }
        }
    }

    fn bounces(&self) -> &[u32] {
        &self.store.data().bounces
    }

    /// #1233: bounces that re-synced the table because the slot mirror moved mid-event.
    fn bounce_syncs(&self) -> u32 {
        self.store.data().bounce_syncs
    }

    /// Installed §22 units instantiated as real emitted wasm (not shims).
    fn unit_count(&self) -> usize {
        self.store.data().unit_insts.len()
    }
}

/// Drive an opened coop session to DONE with the full B2 driver. Returns the driver (for its bounce
/// log) and the `(tierups, invokes)` counters.
fn drive_coop_b2_session(m: &temen_ir::Module) -> (CoopB2Driver, u32, u32) {
    drive_coop_b2(m, CoopB2Driver::new())
}

/// [`drive_coop_b2_session`] over a driver the caller configured.
fn drive_coop_b2(m: &temen_ir::Module, mut d: CoopB2Driver) -> (CoopB2Driver, u32, u32) {
    let (mut tierups, mut invokes) = (0u32, 0u32);
    loop {
        match temen_coop_run() {
            COOP_RUN_JIT_INVOKE => {
                invokes += 1;
                assert!(invokes < 50, "runaway invokes");
                d.service_jit_invoke();
            }
            COOP_RUN_TIERUP => {
                tierups += 1;
                assert!(tierups < 50, "runaway tier-ups");
                let f = temen_coop_func() as usize;
                d.service_tierup(m.funcs[f].results.len());
            }
            COOP_RUN_DONE => break,
            ev => panic!("unexpected pump event {ev} (status {})", temen_status()),
        }
    }
    (d, tierups, invokes)
}

/// [`drive_coop_b2_session`] that tolerates a trap (an expected fault, e.g. an `Ro` store) instead of
/// panicking — drive to DONE or TRAP; the caller reads [`temen_status`] to assert trap-parity.
fn drive_coop_b2_session_allow_trap(m: &temen_ir::Module) -> (CoopB2Driver, u32) {
    let mut d = CoopB2Driver::new();
    let mut tierups = 0u32;
    loop {
        match temen_coop_run() {
            COOP_RUN_JIT_INVOKE => d.service_jit_invoke(),
            COOP_RUN_TIERUP => {
                tierups += 1;
                assert!(tierups < 100, "runaway tier-ups");
                let f = temen_coop_func() as usize;
                d.service_tierup(m.funcs[f].results.len());
            }
            COOP_RUN_DONE | COOP_RUN_TRAP => break,
            ev => panic!("unexpected pump event {ev} (status {})", temen_status()),
        }
    }
    (d, tierups)
}

// ---- #1312: a guest whose allocator grows the window past the declared size ---------------------

/// The `__temen_malloc` shape, reduced: a tier-up-eligible leaf calls a helper that `vm_map`s
/// `[off, off+len)` RW and returns `off`, then stores through the freshly mapped address and reads
/// it back. `declared` sets the module's `memory N`; `ro` adds a `readonly` segment (every real
/// on-ramp card lays its `.rodata` out that way). Either way the run opens **paged**: the helper
/// `vm_map`s, and a map can leave a hole below the page it commits, which one bound cannot describe
/// and a region cannot decline mid-flight at (#1919).
///
/// The interpreter oracle reserves `DEFAULT_RESERVED_LOG2` and grows on demand, so every case below
/// succeeds there. The cooperative tier used to clamp its reservation to the run window, making any
/// map past it `-EINVAL` — which this guest, like the real allocator, does not check, so the store
/// then faulted (#1312).
fn grow_guest_src(mem_h: i32, off: u64, len: u64, declared: u8, ro: bool) -> String {
    let data = if ro {
        "data ro 32768 \"temen-coop-grow-rodata!!\"\n"
    } else {
        ""
    };
    format!(
        r#"memory {declared}
{data}func () -> (i64) {{
block 0 () {{
  vx = i64.const 7
  vr = call 1 (vx)
  return vr
  }}
}}
func (i64) -> (i64) {{
block 0 (v0: i64) {{
  vp = call 2 (v0)
  i64.store vp v0
  vl = i64.load vp
  vs = i64.add vl v0
  return vs
  }}
}}
func (i64) -> (i64) {{
block 0 (v0: i64) {{
  vas = i32.const {mem_h}
  voff = i64.const {off}
  vlen = i64.const {len}
  vprot = i32.const 3
  vr = call.cap 3 0 (i64, i64, i32) -> (i64) vas (voff, vlen, vprot)
  return voff
  }}
}}
export 0 func "_start" 0
"#
    )
}

/// Run one grow case through the real coop FFI and assert full parity with `onramp_exec`.
/// `want_grown` says the run must end with a window larger than it opened with — the proof that the
/// map actually committed rather than being refused and papered over.
fn assert_grow_case(name: &str, off: u64, len: u64, declared: u8, ro: bool, want_grown: bool) {
    let (_out_h, mem_h) = onramp_out_mem_handles();
    let src = grow_guest_src(mem_h, off, len, declared, ro);
    let m = temen_text::parse_module(&src).expect("parse");
    temen_verify::verify_module(&m).expect("verify");
    let bytes = temen_encode::encode_module(&m);
    let want = onramp_exec_root(&m, b"");

    let opened = temen_coop_open(
        bytes.as_ptr(),
        bytes.len(),
        core::ptr::null(),
        0,
        0,
        core::ptr::null(),
        0,
        0,
    );
    assert_eq!(opened, 0, "[{name}] coop open (status {})", temen_status());
    assert!(
        temen_coop_paged() != 0,
        "[{name}] a guest that maps pages opens the run paged (#1919)"
    );
    let opened_len = temen_coop_win_len();
    let (_d, tierups) = drive_coop_b2_session_allow_trap(&m);
    assert_eq!(
        temen_status(),
        want.status,
        "[{name}] status parity with the oracle"
    );
    assert_eq!(
        temen_coop_value(),
        want.value,
        "[{name}] value parity with the oracle"
    );
    assert!(tierups >= 1, "[{name}] the leaf must actually tier up");
    if want_grown {
        assert!(
            temen_coop_win_len() > opened_len,
            "[{name}] the window must have grown past the {opened_len}-byte run window, got {}",
            temen_coop_win_len()
        );
    }
    temen_coop_close();
}

/// #1312 — the gap this issue is about: a `vm_map` whose end lands **past the coop run window**.
/// The run window opens at `max(JIT_RUN_WIN_LOG2, declared)` = 32 MiB; the oracle reserves 2^37 and
/// grows, so all three shapes below succeed there. Before the growable backing they all trapped on
/// the cooperative tier, with zero tier-ups (the fault landed in interpreted code, inside the
/// allocator, before the hot leaf was ever reached).
#[test]
fn coop_grow_past_the_run_window_matches_the_oracle() {
    let _g = ffi_guard();
    const WIN: u64 = 1 << 25; // JIT_RUN_WIN_LOG2 — the run window `temen_coop_open` opens with
    for &ro in &[false, true] {
        let tag = if ro { "rodata" } else { "plain" };
        // A grow that starts inside the window and runs past its end.
        assert_grow_case(
            &format!("{tag}/crosses-the-window"),
            65536,
            WIN - 65536 + 16384,
            16,
            ro,
            true,
        );
        // A first map placed entirely past the window (a heap based above it).
        assert_grow_case(
            &format!("{tag}/starts-past-the-window"),
            WIN,
            16384,
            16,
            ro,
            true,
        );
        // The worst shape: `memory 25` puts the synthesized heap base *at* the run window, so the
        // very first `malloc` grow lands past it — such a guest could not grow at all.
        assert_grow_case(
            &format!("{tag}/declared-at-the-window"),
            WIN,
            16384,
            25,
            ro,
            true,
        );
    }
    // A grow that stays inside the window keeps working, and does not grow the backing.
    assert_grow_case("plain/inside-the-window", 65536, 16384, 16, false, false);
}

/// Growth is bounded by the **reservation**, not by "whatever the allocator will give us": a map
/// past `1 << DEFAULT_RESERVED_LOG2` is `-EINVAL` on the cooperative tier exactly as on the oracle,
/// and the guest sees it as a value it can probe (invariant 5), not a trap. Without this the
/// growable backing would have turned a refusal into an unbounded allocation attempt.
#[test]
fn coop_grow_past_the_reservation_is_einval_on_both_tiers() {
    let _g = ffi_guard();
    let (_out_h, mem_h) = onramp_out_mem_handles();
    // `_start` returns the raw `vm_map` result, so the errno itself is the compared value.
    let src = format!(
        r#"memory 16
func () -> (i64) {{
block 0 () {{
  vas = i32.const {mem_h}
  voff = i64.const {off}
  vlen = i64.const 16384
  vprot = i32.const 3
  vr = call.cap 3 0 (i64, i64, i32) -> (i64) vas (voff, vlen, vprot)
  return vr
  }}
}}
func (i64) -> (i64) {{
block 0 (v0: i64) {{
  vk = i64.const 3
  vm = i64.mul v0 vk
  vs = i64.add vm vk
  return vs
  }}
}}
export 0 func "_start" 0
"#,
        off = 1u64 << temen_ir::DEFAULT_RESERVED_LOG2
    );
    let m = temen_text::parse_module(&src).expect("parse");
    temen_verify::verify_module(&m).expect("verify");
    let bytes = temen_encode::encode_module(&m);
    let want = onramp_exec_root(&m, b"");
    assert_eq!(want.status, STATUS_OK, "the oracle probes the refusal");
    assert!(want.value < 0, "the oracle refuses with a negative errno");

    let opened = temen_coop_open(
        bytes.as_ptr(),
        bytes.len(),
        core::ptr::null(),
        0,
        0,
        core::ptr::null(),
        0,
        0,
    );
    assert_eq!(opened, 0, "coop open (status {})", temen_status());
    let opened_len = temen_coop_win_len();
    let (_d, _tierups) = drive_coop_b2_session_allow_trap(&m);
    assert_eq!(temen_status(), want.status, "status parity");
    assert_eq!(
        temen_coop_value(),
        want.value,
        "the same errno on both tiers — a refusal, never a trap"
    );
    assert_eq!(
        temen_coop_win_len(),
        opened_len,
        "a refused map leaves the backing untouched"
    );
    temen_coop_close();
}

/// #1009 paged, on the cooperative path: a rodata guest whose eligible leaf accesses its `Ro` page
/// (load succeeds, store traps) and, in a second guest, a page grown mid-invoke through a bounce —
/// both matching the `onramp_exec` oracle. The coop twin of `tierup_driver`'s paged differentials:
/// exercises `temen_coop_open`'s paged flip, `CoopRun`'s `page_checked` + `mem_map_*`, and the coop
/// driver's `"pagestate"` wiring + mid-invoke refresh.
#[test]
fn coop_rodata_and_midinvoke_grow_match_the_oracle() {
    let _g = ffi_guard();
    let (_out_h, mem_h) = onramp_out_mem_handles();

    // Ro load succeeds; Ro store traps — through the paged coop tier.
    for (store, want_trap) in [(false, false), (true, true)] {
        let body = if store {
            "  i64.store v0 v0\n  vl = i64.load v0\n  return vl\n"
        } else {
            "  vl = i64.load v0\n  return vl\n"
        };
        let src = format!(
            "memory 17\ndata ro 65536 \"temen-coop-rodata-payload!!\"\nfunc () -> (i64) {{\nblock 0 () {{\n  vp = i64.const 65536\n  vr = call 1 (vp)\n  return vr\n  }}\n}}\nfunc (i64) -> (i64) {{\nblock 0 (v0: i64) {{\n{body}  }}\n}}\nexport 0 func \"_start\" 0\n"
        );
        let m = temen_text::parse_module(&src).expect("parse");
        temen_verify::verify_module(&m).expect("verify");
        let bytes = temen_encode::encode_module(&m);
        let want = onramp_exec_root(&m, b"");
        assert_eq!(
            want.status,
            if want_trap { STATUS_TRAP } else { STATUS_OK },
            "oracle sanity (store={store})"
        );
        let opened = temen_coop_open(
            bytes.as_ptr(),
            bytes.len(),
            core::ptr::null(),
            0,
            0,
            core::ptr::null(),
            0,
            0,
        );
        assert_eq!(opened, 0, "coop open (status {})", temen_status());
        assert_ne!(
            temen_coop_paged(),
            0,
            "the rodata guest opens the coop run paged"
        );
        let (_d, tierups) = drive_coop_b2_session_allow_trap(&m);
        assert!(tierups >= 1, "the leaf tiers up on the coop path");
        assert_eq!(
            temen_status(),
            want.status,
            "coop status parity (store={store})"
        );
        if !want_trap {
            assert_eq!(
                temen_coop_value(),
                want.value,
                "coop value parity (Ro load)"
            );
        }
        temen_coop_close();
    }

    // A page grown mid-invoke through a bounce round-trips (the pagestate is refreshed in the bounce).
    const X: i64 = 4321;
    let src = format!(
        "memory 16\ndata ro 32768 \"temen-coop-rodata-flip!!\"\nfunc () -> (i64) {{\nblock 0 () {{\n  vx = i64.const {X}\n  vr = call 1 (vx)\n  return vr\n  }}\n}}\nfunc (i64) -> (i64) {{\nblock 0 (v0: i64) {{\n  vg = call 2 (v0)\n  va = i64.const 65552\n  i64.store va v0\n  vl = i64.load va\n  return vl\n  }}\n}}\nfunc (i64) -> (i64) {{\nblock 0 (v0: i64) {{\n  vas = i32.const {mem_h}\n  voff = i64.const 65536\n  vlen = i64.const 16384\n  vprot = i32.const 3\n  vr = call.cap 3 0 (i64, i64, i32) -> (i64) vas (voff, vlen, vprot)\n  return v0\n  }}\n}}\nexport 0 func \"_start\" 0\n"
    );
    let m = temen_text::parse_module(&src).expect("parse");
    temen_verify::verify_module(&m).expect("verify");
    let bytes = temen_encode::encode_module(&m);
    let want = onramp_exec_root(&m, b"");
    assert_eq!(want.status, STATUS_OK, "oracle sanity (mid-invoke grow)");
    assert_eq!(want.value, X, "oracle value");
    let opened = temen_coop_open(
        bytes.as_ptr(),
        bytes.len(),
        core::ptr::null(),
        0,
        0,
        core::ptr::null(),
        0,
        0,
    );
    assert_eq!(opened, 0, "coop open (status {})", temen_status());
    assert_ne!(temen_coop_paged(), 0, "paged");
    let (d, tierups) = drive_coop_b2_session_allow_trap(&m);
    assert!(tierups >= 1, "the leaf tiers up");
    assert!(
        !d.bounces().is_empty(),
        "the grow helper bounces: {:?}",
        d.bounces()
    );
    assert_eq!(
        temen_status(),
        want.status,
        "coop status parity (mid-invoke grow)"
    );
    assert_eq!(
        temen_coop_value(),
        want.value,
        "coop value parity through the grown page"
    );
    temen_coop_close();
}

/// The paged-flip gap: a guest that `protect`s its own pages (`call.cap 3 2`) but carries **no**
/// `readonly` data segment. Keyed on rodata alone, `temen_coop_open` emitted it non-paged, the
/// emitter's window-remapping gate module-gated it to emit-nothing, and the open **declined** —
/// interpreter-only for a guest paged mode carries fine. Now the flip also keys on
/// `module_uses_addr_space_page_ops`: the guest opens paged, the leaf tiers up, and the access after the
/// page op matches the oracle (an Ro load succeeds; an Ro store, and a store to a page the guest
/// unmapped, trap) through the per-event `sync_pagestate` refresh.
#[test]
fn coop_unmap_protect_guest_without_rodata_opens_paged() {
    let _g = ffi_guard();
    let (_out_h, mem_h) = onramp_out_mem_handles();

    let protect = "  vprot = i32.const 1\n  vr = call.cap 3 2 (i64, i64, i32) -> (i64) vas (voff, vlen, vprot)\n";
    let unmap = "  vr = call.cap 3 1 (i64, i64) -> (i64) vas (voff, vlen)\n";
    let load = "  vl = i64.load v0\n  return vl\n";
    let store_load = "  i64.store v0 v0\n  vl = i64.load v0\n  return vl\n";
    for (case, page_op, body, want_trap) in [
        ("an Ro load", protect, load, false),
        ("an Ro store", protect, store_load, true),
        ("a store to an unmapped page", unmap, store_load, true),
    ] {
        // `_start` seeds the page while it is still Rw, `protect`s [64 KiB, 80 KiB) read-only or
        // unmaps it (interp-serviced — a call.cap-bearing function never emits), then calls the leaf.
        let src = format!(
            "memory 17\nfunc () -> (i64) {{\nblock 0 () {{\n  vp = i64.const 65536\n  i64.store vp vp\n  vas = i32.const {mem_h}\n  voff = i64.const 65536\n  vlen = i64.const 16384\n{page_op}  vres = call 1 (vp)\n  return vres\n  }}\n}}\nfunc (i64) -> (i64) {{\nblock 0 (v0: i64) {{\n{body}  }}\n}}\nexport 0 func \"_start\" 0\n"
        );
        let m = temen_text::parse_module(&src).expect("parse");
        temen_verify::verify_module(&m).expect("verify");
        let bytes = temen_encode::encode_module(&m);
        let want = onramp_exec_root(&m, b"");
        assert_eq!(
            want.status,
            if want_trap { STATUS_TRAP } else { STATUS_OK },
            "oracle sanity ({case})"
        );
        let opened = temen_coop_open(
            bytes.as_ptr(),
            bytes.len(),
            core::ptr::null(),
            0,
            0,
            core::ptr::null(),
            0,
            0,
        );
        assert_eq!(opened, 0, "coop open (status {})", temen_status());
        assert_ne!(
            temen_coop_paged(),
            0,
            "the unmap/protect guest opens the coop run paged (no rodata needed)"
        );
        let (_d, tierups) = drive_coop_b2_session_allow_trap(&m);
        assert!(tierups >= 1, "the leaf tiers up on the coop path");
        assert_eq!(temen_status(), want.status, "coop status parity ({case})");
        if !want_trap {
            assert_eq!(
                temen_coop_value(),
                want.value,
                "coop value parity (Ro load)"
            );
        }
        temen_coop_close();
    }
}

/// The added constant of the `call.dyn`-reached leaf (`f2`), distinct from the unit's `UNIT_K`.
const LEAF_K: i64 = 424242;

/// A **threaded** guest whose tiered-up leaf `call.dyn`s another **emitted** leaf (#880, the
/// native edge, on the cooperative path). `_start` (the root vCPU) spawns a worker (`f3`, returns 0),
/// `vm_map`-grows `[64 KiB, 80 KiB)`, calls `f1` (which tiers up and `call.dyn`s `f2` at table
/// slot 2 — dispatched natively through the synced shared table), joins the worker, sums, streams, and
/// returns. `f2` stores into the grown page, so the tier-up's `"mapped"` bound must admit the growth.
/// The `thread.spawn` routes it to the cooperative driver; the `call.dyn` is the B2 edge.
fn coop_indirect_guest_text() -> String {
    let (out_h, mem_h) = onramp_out_mem_handles();
    format!(
        r#"memory 16
func () -> (i64) {{
block 0 () {{
  vz = i64.const 0
  vt = thread.spawn 3 vz vz
  vas = i32.const {mem_h}
  voff = i64.const 65536
  vlen = i64.const 16384
  vprot = i32.const 3
  vr = call.cap 3 0 (i64, i64, i32) -> (i64) vas (voff, vlen, vprot)
  vprobe = i64.const {PROBE}
  vres = call 1 (vprobe)
  vj_st, vj = thread.join vt
  vsum = i64.add vres vj
  vsl = i64.const {SLOT}
  i64.store vsl vsum
  vout = i32.const {out_h}
  vlen8 = i64.const 8
  vw = call.cap 0 1 (i64, i64) -> (i64) vout (vsl, vlen8)
  return vsum
  }}
}}
func (i64) -> (i64) {{
block 0 (v0: i64) {{
  vs2 = i32.const 2
  vr = call.dyn (i64) -> (i64) vs2 (v0)
  vone = i64.const 1
  vsum = i64.add vr vone
  return vsum
  }}
}}
func (i64) -> (i64) {{
block 0 (v0: i64) {{
  vk = i64.const {LEAF_K}
  vsum = i64.add v0 vk
  vp = i64.const 8
  vaddr = i64.add v0 vp
  i64.store vaddr vsum
  vld = i64.load vaddr
  return vld
  }}
}}
func (i64, i64) -> (i64) {{
block 0 (vsp: i64, varg: i64) {{
  vz = i64.const 0
  return vz
  }}
}}
export 0 func "_start" 0
"#
    )
}

#[test]
fn coop_indirect_leaf_tiers_up_natively() {
    let _g = ffi_guard();
    let m = temen_text::parse_module(&coop_indirect_guest_text()).expect("parse");
    temen_verify::verify_module(&m).expect("verify");
    let bytes = temen_encode::encode_module(&m);

    // Oracle: the plain bytecode path. `f1(probe) = f2(probe) + 1 = (probe + LEAF_K) + 1`; worker 0.
    let want = onramp_exec_root(&m, b"");
    assert_eq!(want.status, STATUS_OK, "oracle sanity");
    assert_eq!(
        want.value,
        PROBE + LEAF_K + 1,
        "oracle: call_indirect(f2)(probe) + 1, through the grown page"
    );

    let opened = temen_coop_open(
        bytes.as_ptr(),
        bytes.len(),
        core::ptr::null(),
        0,
        0,
        core::ptr::null(),
        0,
        0,
    );
    assert_eq!(
        opened,
        0,
        "open must admit the threaded call.dyn guest (status {})",
        temen_status()
    );

    let (d, tierups, invokes) = drive_coop_b2_session(&m);
    // Non-vacuity: the `call.dyn`-bearing leaf `f1` tiered up (#880), and the indirect edge to
    // the emitted `f2` was **native** — never a bounce (an empty bounce log proves the shared-table
    // dispatch, not the interpreter, serviced it).
    assert!(tierups >= 1, "the call.dyn leaf must tier up (#880)");
    assert_eq!(invokes, 0, "no vm_jit units in this guest");
    assert!(
        d.bounces().is_empty(),
        "the indirect edge targets an emitted function — native, never bounced: {:?}",
        d.bounces()
    );
    assert_eq!(temen_status(), want.status, "status parity with the oracle");
    assert_eq!(
        temen_coop_value(),
        want.value,
        "value parity with the oracle"
    );
    // SAFETY: capture slots staged by the DONE arm; this thread is the only accessor (FFI_LOCK).
    let got_out =
        unsafe { std::slice::from_raw_parts(temen_stdout_ptr(), temen_stdout_len()) }.to_vec();
    assert_eq!(got_out, want.stdout, "stdout parity with the oracle");
    temen_coop_close();
}

/// The on-ramp powerbox's stdout + **jit** handles (grant order incl. the conditional `Jit` grant a
/// `vm_jit_*` importer gets — `grant_onramp_caps`), for the install-slot guest below.
fn onramp_out_jit_handles() -> (i32, i32) {
    (temen_ir::handles::pack(0, 1), temen_ir::handles::pack(5, 1))
}

/// A **threaded** `vm_jit_*` guest whose tiered-up leaf `call.dyn`s an **installed unit's**
/// emitted `f0` (#880 old→new native, on the cooperative path). `_start` (the root vCPU) spawns a
/// worker (`f2`, returns 0), `vm_jit_compile`s `f(x)=x+7`, installs it (getting a runtime slot past the
/// program's `f{i}` prefix), calls `f1(slot, X)` — which tiers up and `call.dyn`s the install slot
/// — joins the worker, sums, streams, returns. The install-slot edge exercises the coop `slot_code`
/// mirror + the by-handle unit wasm the driver syncs into the shared table.
fn coop_installed_unit_guest_text() -> String {
    let (out_h, jit_h) = onramp_out_jit_handles();
    let unit_src = r#"memory 16
func (i64) -> (i64) {
block 0 (v0: i64) {
  vk = i64.const 7
  vsum = i64.add v0 vk
  return vsum
  }
}
"#;
    let blob = {
        let u = temen_text::parse_module(unit_src).expect("parse unit");
        temen_verify::verify_module(&u).expect("verify unit");
        temen_encode::encode_module(&u)
    };
    let blob_len = blob.len();
    let mut stores = String::new();
    for (i, chunk) in blob.chunks(8).enumerate() {
        let mut word = [0u8; 8];
        word[..chunk.len()].copy_from_slice(chunk);
        let val = i64::from_le_bytes(word);
        let addr = BLOB_BASE + (i as i64) * 8;
        stores.push_str(&format!(
            "  va{i} = i64.const {addr}\n  vv{i} = i64.const {val}\n  i64.store va{i} vv{i}\n"
        ));
    }
    const X: i64 = 4000;
    format!(
        r#"memory 16
import 0 "vm_jit_compile" (i64, i64) -> (i64)
func () -> (i64) {{
block 0 () {{
  vz = i64.const 0
  vt = thread.spawn 2 vz vz
{stores}  vbp = i64.const {BLOB_BASE}
  vbl = i64.const {blob_len}
  vcode = call.import 0 (vbp, vbl)
  vjit = i32.const {jit_h}
  vslot = call.cap 9 3 (i64) -> (i64) vjit (vcode)
  vx = i64.const {X}
  vres = call 1 (vslot, vx)
  vj_st, vj = thread.join vt
  vfin = i64.add vres vj
  vsl = i64.const {SLOT}
  i64.store vsl vfin
  vout = i32.const {out_h}
  vlen8 = i64.const 8
  vw = call.cap 0 1 (i64, i64) -> (i64) vout (vsl, vlen8)
  return vfin
  }}
}}
func (i64, i64) -> (i64) {{
block 0 (vslot: i64, vx: i64) {{
  vs = i32.wrap_i64 vslot
  vr = call.dyn (i64) -> (i64) vs (vx)
  vk = i64.const 100
  vsum = i64.add vr vk
  return vsum
  }}
}}
func (i64, i64) -> (i64) {{
block 0 (vsp: i64, varg: i64) {{
  vz = i64.const 0
  return vz
  }}
}}
export 0 func "_start" 0
"#
    )
}

#[test]
fn coop_leaf_reaches_installed_unit_natively() {
    let _g = ffi_guard();
    let m = temen_text::parse_module(&coop_installed_unit_guest_text()).expect("parse");
    temen_verify::verify_module(&m).expect("verify");
    let bytes = temen_encode::encode_module(&m);

    // Oracle: `f1(slot, X) = unit(X) + 100 = (X + 7) + 100`; worker 0. (X = 4000.)
    let want = onramp_exec_root(&m, b"");
    assert_eq!(want.status, STATUS_OK, "oracle sanity");
    assert_eq!(
        want.value,
        4000 + 7 + 100,
        "oracle: leaf → installed unit → +100"
    );

    let opened = temen_coop_open(
        bytes.as_ptr(),
        bytes.len(),
        core::ptr::null(),
        0,
        0,
        core::ptr::null(),
        0,
        0,
    );
    assert_eq!(
        opened,
        0,
        "open must admit the threaded install-slot guest (status {})",
        temen_status()
    );

    let (d, tierups, _invokes) = drive_coop_b2_session(&m);
    // Non-vacuity: the dispatching leaf `f1` tiered up, and the install-slot edge reached the unit's
    // **emitted** `f0` natively (old→new) — never a bounce (the empty log proves the shared-table slot
    // the coop `slot_code` mirror populated dispatched, not an interpreter fallback).
    assert!(
        tierups >= 1,
        "the dispatching leaf must tier up (#880 old→new)"
    );
    assert!(
        d.bounces().is_empty(),
        "the install-slot edge reaches the unit's emitted f0 — native: {:?}",
        d.bounces()
    );
    assert_eq!(temen_status(), want.status, "status parity with the oracle");
    assert_eq!(
        temen_coop_value(),
        want.value,
        "value parity with the oracle"
    );
    // SAFETY: capture slots staged by the DONE arm; this thread is the only accessor (FFI_LOCK).
    let got_out =
        unsafe { std::slice::from_raw_parts(temen_stdout_ptr(), temen_stdout_len()) }.to_vec();
    assert_eq!(got_out, want.stdout, "stdout parity with the oracle");
    temen_coop_close();
}

// ---- #926 slice 2g: the invoke-confined bounce — an emitted `Jit.invoke` unit bounces cross-tier ----

/// What the bounce helper adds, and where the unit probes the page a bounced callback grew mid-invoke.
const BOUNCE_K: i64 = 1000;
const MID_GROW_PROBE: i64 = 81920 + 8;

/// A **threaded** `vm_jit_*` guest whose surfaced `Jit.invoke` unit **bounces** cross-tier (#926 slice
/// 2g — the invoke-confined registry path; the #846 `linked_unit_bounces` shape, on the cooperative
/// driver). `_start` (root vCPU) spawns a worker (`f3`, returns 0), `vm_map`-grows `[64 KiB, 80 KiB)`,
/// compiles + `invoke2`s a unit whose emitted `f0`: (1) `call.dyn`s slot 1 → the program's
/// cap-calling helper `f1` — interpreter-resident, so the edge **bounces** via `env.call_interp` (the
/// callback grows `[80 KiB, 96 KiB)` and streams); (2) stores into that just-grown page (correct only
/// if the post-bounce `"mapped"` fan-out admits the growth); (3) `call.dyn`s slot 2 → the pure leaf
/// `f2` — emitted, **native**. The bounce runs through the invoke-confined fiber registry, and must
/// match the interpreted oracle bit-for-bit.
fn coop_invoke_bounce_guest_text() -> String {
    let (out_h, mem_h) = onramp_out_mem_handles();
    let unit_src = format!(
        r#"memory 16
func (i64) -> (i64) {{
block 0 (v0: i64) {{
  vs1 = i32.const 1
  va = call.dyn (i64) -> (i64) vs1 (v0)
  vsum = i64.add v0 va
  vaddr = i64.const {MID_GROW_PROBE}
  i64.store vaddr vsum
  vld = i64.load vaddr
  vs2 = i32.const 2
  vc = call.dyn (i64) -> (i64) vs2 (vld)
  return vc
  }}
}}
"#
    );
    let unit = temen_text::parse_module(&unit_src).expect("unit parse");
    temen_verify::verify_module(&unit).expect("unit verify");
    let blob = temen_encode::encode_module(&unit);
    let blob_len = blob.len();
    let mut stores = String::new();
    for (i, chunk) in blob.chunks(8).enumerate() {
        let mut word = [0u8; 8];
        word[..chunk.len()].copy_from_slice(chunk);
        let val = i64::from_le_bytes(word);
        let addr = BLOB_BASE + (i as i64) * 8;
        stores.push_str(&format!(
            "  va{i} = i64.const {addr}\n  vv{i} = i64.const {val}\n  i64.store va{i} vv{i}\n"
        ));
    }
    format!(
        r#"memory 16
import 0 "vm_jit_compile" (i64, i64) -> (i64)
import 1 "vm_jit_invoke2" (i64, i64) -> (i64)
func () -> (i64) {{
block 0 () {{
  vz = i64.const 0
  vt = thread.spawn 3 vz vz
  vas = i32.const {mem_h}
  voff = i64.const 65536
  vlen = i64.const 16384
  vprot = i32.const 3
  vr = call.cap 3 0 (i64, i64, i32) -> (i64) vas (voff, vlen, vprot)
{stores}  vbp = i64.const {BLOB_BASE}
  vbl = i64.const {blob_len}
  vcode = call.import 0 (vbp, vbl)
  vprobe = i64.const {PROBE}
  vres = call.import 1 (vcode, vprobe)
  vj_st, vj = thread.join vt
  vsum = i64.add vres vj
  vsl = i64.const {SLOT}
  i64.store vsl vsum
  vout = i32.const {out_h}
  vlen8 = i64.const 8
  vw = call.cap 0 1 (i64, i64) -> (i64) vout (vsl, vlen8)
  return vsum
  }}
}}
func (i64) -> (i64) {{
block 0 (v0: i64) {{
  vas = i32.const {mem_h}
  voff = i64.const 81920
  vlen = i64.const 16384
  vprot = i32.const 3
  vr = call.cap 3 0 (i64, i64, i32) -> (i64) vas (voff, vlen, vprot)
  vout = i32.const {out_h}
  vzero = i64.const 0
  vlen8 = i64.const 8
  vw = call.cap 0 1 (i64, i64) -> (i64) vout (vzero, vlen8)
  vk = i64.const {BOUNCE_K}
  vsum = i64.add v0 vk
  return vsum
  }}
}}
func (i64) -> (i64) {{
block 0 (v0: i64) {{
  vk = i64.const 3
  vmul = i64.mul v0 vk
  return vmul
  }}
}}
func (i64, i64) -> (i64) {{
block 0 (vsp: i64, varg: i64) {{
  vz = i64.const 0
  return vz
  }}
}}
export 0 func "_start" 0
"#
    )
}

#[test]
fn coop_invoked_unit_bounces_and_native_edges_match_the_oracle() {
    let _g = ffi_guard();
    let m = temen_text::parse_module(&coop_invoke_bounce_guest_text()).expect("parse");
    temen_verify::verify_module(&m).expect("verify");
    let bytes = temen_encode::encode_module(&m);

    // Oracle: bounce (+K, grow), grown-page store/load, native ×3; worker 0.
    let want = onramp_exec_root(&m, b"");
    assert_eq!(want.status, STATUS_OK, "oracle sanity");
    assert_eq!(
        want.value,
        (2 * PROBE + BOUNCE_K) * 3,
        "oracle: bounce (+K, grow), grown-page store/load, native ×3"
    );

    let opened = temen_coop_open(
        bytes.as_ptr(),
        bytes.len(),
        core::ptr::null(),
        0,
        0,
        core::ptr::null(),
        0,
        0,
    );
    assert_eq!(
        opened,
        0,
        "open must admit the threaded bouncing-invoke guest (status {})",
        temen_status()
    );

    let (d, _tierups, invokes) = drive_coop_b2_session(&m);
    // Non-vacuity: the unit ran emitted (invoke), and — post-#889 outlining (#1026 slice 1: this
    // driver now outlines cap sites exactly like the pump) — the helper `f1` itself **emits** (its
    // cap sites hoist to wrappers), so BOTH program slots dispatch natively and the live-window
    // bounces are f1's outlined wrappers 10/11 (append order: f0's spawn/map/compile/invoke/join/
    // write = 4–9, the spawn and join since #2443; f1's grow/write = 10/11). The mid-invoke growth
    // now happens inside wrapper 10's bounce — same contract, the pump's `linked_unit_bounces`
    // shape on the cooperative driver.
    assert!(
        invokes >= 1,
        "the linked unit must run emitted (invoke non-vacuity)"
    );
    assert!(
        d.bounces().contains(&10) && d.bounces().contains(&11),
        "the helper's outlined wrappers must bounce during the invoke: {:?}",
        d.bounces()
    );
    assert!(
        !d.bounces().contains(&1) && !d.bounces().contains(&2),
        "the helper and the leaf both emit — program slots dispatch natively, never bounce: {:?}",
        d.bounces()
    );
    assert_eq!(temen_status(), want.status, "status parity with the oracle");
    assert_eq!(
        temen_coop_value(),
        want.value,
        "value parity (growth-mid-invoke visible post-bounce)"
    );
    // SAFETY: capture slots staged by the DONE arm; this thread is the only accessor (FFI_LOCK).
    let got_out =
        unsafe { std::slice::from_raw_parts(temen_stdout_ptr(), temen_stdout_len()) }.to_vec();
    assert_eq!(
        got_out, want.stdout,
        "stdout parity (bounce ordering included)"
    );
    temen_coop_close();
}

// ================================================================================================
// #1026 slice 1 — the single-vCPU pump's differentials, ported onto the cooperative driver.
//
// The pump (`temen_onramp_tierup_*`) is being collapsed into this driver (coop subsumes its admission
// set and is faster — see the issue). These ports establish equivalent coverage here BEFORE the
// pump and its harness are deleted: every pump differential without a coop twin gets one, run
// through the full `CoopB2Driver` against the same `onramp_exec` oracle. Guests are verbatim from
// `tierup_driver.rs` unless a comment says otherwise; the one semantic adjustment is the
// reachable-concurrency test — the pump DECLINES a runtime-reached `atomic.notify`, while this
// driver SERVICES it, so the port asserts full parity instead of a clean trap (strictly stronger).
// ================================================================================================

/// The ported guests' leaf constant (the pump file's `LEAF_K`; this file's own is 424242).
const PLEAF_K: i64 = 40404;
/// What the fiber-hosting unit adds inside its fiber (distinct from `UNIT_K`/`PLEAF_K`).
const FIBER_UNIT_K: i64 = 777;
/// What the direct-cross-tier helper adds.
const XT_K: i64 = 222;
/// Hot-loop constants: per-iteration multiplier, staging cell, iteration count (== bounce count).
const HOT_K: i64 = 77;
const SLOT2: i64 = 32768 + 2064;
const HOT_N: i64 = 4;

/// Stage `blob` into guest memory at `base` as i64 stores (`prefix` uniquifies the SSA names).
fn stage_blob(prefix: &str, base: i64, blob: &[u8]) -> String {
    let mut s = String::new();
    for (i, chunk) in blob.chunks(8).enumerate() {
        let mut word = [0u8; 8];
        word[..chunk.len()].copy_from_slice(chunk);
        let val = i64::from_le_bytes(word);
        let addr = base + (i as i64) * 8;
        s.push_str(&format!(
            "  v{prefix}a{i} = i64.const {addr}\n  v{prefix}v{i} = i64.const {val}\n  i64.store v{prefix}a{i} v{prefix}v{i}\n"
        ));
    }
    s
}

/// The pump's `jit_guest_text_with`, verbatim (single-vCPU — no `thread.spawn`; this driver admits
/// it the same way): `_start` grows `[64 KiB, 80 KiB)`, stages `blob`, `vm_jit_compile`s it,
/// `vm_jit_invoke2`s with the grown-page probe, streams. `extra_funcs` appends program functions
/// (e.g. a fiber body a unit names by raw slot — #845).
fn coop_jit_guest_text_with(blob: &[u8], extra_funcs: &str) -> String {
    let (out_h, mem_h) = onramp_out_mem_handles();
    let blob_len = blob.len();
    let stores = stage_blob("s", BLOB_BASE, blob);
    format!(
        r#"memory 16
import 0 "vm_jit_compile" (i64, i64) -> (i64)
import 1 "vm_jit_invoke2" (i64, i64) -> (i64)
func () -> (i64) {{
block 0 () {{
  vas = i32.const {mem_h}
  voff = i64.const 65536
  vlen = i64.const 16384
  vprot = i32.const 3
  vr = call.cap 3 0 (i64, i64, i32) -> (i64) vas (voff, vlen, vprot)
{stores}  vbp = i64.const {BLOB_BASE}
  vbl = i64.const {blob_len}
  vcode = call.import 0 (vbp, vbl)
  vprobe = i64.const {PROBE}
  vres = call.import 1 (vcode, vprobe)
  vsl = i64.const {SLOT}
  i64.store vsl vres
  vout = i32.const {out_h}
  vlen8 = i64.const 8
  vw = call.cap 0 1 (i64, i64) -> (i64) vout (vsl, vlen8)
  return vres
  }}
}}
{extra_funcs}export 0 func "_start" 0
"#
    )
}

/// Pump port (#835): a **fiber**-using guest (`cont.new`/`cont.resume`/`suspend` — the JACL
/// scheduler shape) is admitted, its fibers serviced in-engine, and its eligible leaf still tiers
/// up — parity with the oracle.
#[test]
fn coop_fiber_guest_is_admitted_and_matches_the_oracle() {
    let _g = ffi_guard();
    let src = r#"memory 16
func () -> (i64) {
block 0 () {
  v0 = ref.func 2
  v1 = i64.const 0
  v2 = cont.new v0 v1
  v3 = i64.const 7
  vs1, vv1 = cont.resume v2 v3
  vs2, vv2 = cont.resume v2 v3
  vprobe = i64.const 1234
  vres = call 1 (vprobe)
  va = i64.add vv1 vres
  vb = i64.add va vv2
  vs1e = i64.extend_i32_s vs1
  vk1 = i64.const 1000000
  vc = i64.mul vs1e vk1
  vs2e = i64.extend_i32_s vs2
  vk2 = i64.const 10000000
  vd = i64.mul vs2e vk2
  ve = i64.add vb vc
  vf = i64.add ve vd
  return vf
  }
}
func (i64) -> (i64) {
block 0 (v0: i64) {
  vk = i64.const 40404
  vsum = i64.add v0 vk
  return vsum
  }
}
func (i64, i64) -> (i64) {
block 0 (vsp: i64, varg: i64) {
  vk = i64.const 100
  vs = i64.add varg vk
  vv = suspend vs
  return vv
  }
}
export 0 func "_start" 0
"#;
    let m = temen_text::parse_module(src).expect("parse");
    temen_verify::verify_module(&m).expect("verify");
    let bytes = temen_encode::encode_module(&m);
    let want = onramp_exec_root(&m, b"");
    assert_eq!(want.status, STATUS_OK, "oracle sanity");

    let opened = temen_coop_open(
        bytes.as_ptr(),
        bytes.len(),
        core::ptr::null(),
        0,
        0,
        core::ptr::null(),
        0,
        0,
    );
    assert_eq!(
        opened,
        0,
        "a fiber guest must be admitted (status {})",
        temen_status()
    );
    let (_d, tierups, _invokes) = drive_coop_b2_session(&m);
    assert!(tierups >= 1, "the leaf still tiers up beside the fibers");
    assert_eq!(temen_status(), want.status, "status parity with the oracle");
    assert_eq!(
        temen_coop_value(),
        want.value,
        "value parity with the oracle"
    );
    temen_coop_close();
}

/// Pump port (#845): a guest-compiled **fiber-hosting** unit is admitted by the validator and runs
/// observably identical — on the **interpreter** on both paths: a fiber unit never emits, so the
/// driver surfaces **zero** JIT_INVOKE events (emitting one would run fiber ops on a wasm frame).
#[test]
fn coop_fiber_hosting_unit_is_admitted_and_matches_the_oracle() {
    let _g = ffi_guard();
    let fiber_unit_blob = {
        let src = r#"memory 16
func (i64) -> (i64) {
block 0 (v0: i64) {
  vf = i32.const 1
  vsp = i64.const 0
  vk = cont.new vf vsp
  vs1, vv1 = cont.resume vk v0
  vs2, vv2 = cont.resume vk v0
  vr = i64.add vv1 vv2
  return vr
  }
}
"#;
        let m = temen_text::parse_module(src).expect("parse fiber unit");
        temen_verify::verify_module(&m).expect("verify fiber unit");
        temen_encode::encode_module(&m)
    };
    let fiber_body = format!(
        r#"func (i64, i64) -> (i64) {{
block 0 (vsp: i64, varg: i64) {{
  vk = i64.const {FIBER_UNIT_K}
  vs = i64.add varg vk
  vv = suspend vs
  return vv
  }}
}}
"#
    );
    let m = temen_text::parse_module(&coop_jit_guest_text_with(&fiber_unit_blob, &fiber_body))
        .expect("parse");
    temen_verify::verify_module(&m).expect("verify");
    let bytes = temen_encode::encode_module(&m);

    let want = onramp_exec_root(&m, b"");
    assert_eq!(
        want.status, STATUS_OK,
        "the fiber-hosting unit compiles + invokes interpreted"
    );
    assert_eq!(
        want.value,
        2 * PROBE + FIBER_UNIT_K,
        "both yielded values arrive"
    );

    let opened = temen_coop_open(
        bytes.as_ptr(),
        bytes.len(),
        core::ptr::null(),
        0,
        0,
        core::ptr::null(),
        0,
        0,
    );
    assert_eq!(opened, 0, "open must admit (status {})", temen_status());
    let (_d, _tierups, invokes) = drive_coop_b2_session(&m);
    assert_eq!(
        invokes, 0,
        "a fiber unit never runs emitted (compile_jit declines it) — the invoke stays interpreted"
    );
    assert_eq!(temen_status(), want.status, "status parity with the oracle");
    assert_eq!(
        temen_coop_value(),
        want.value,
        "value parity with the oracle"
    );
    temen_coop_close();
}

/// Pump port (updated for Decision 31 `#3155`): a **futex**-using unit (`atomic.notify`)
/// compiles — the browser installs the same `Jit` gate as native (`#2183`), which admits threads
/// and the futex — and under `temen-runtime`'s Decision 31 (`#3155`) `Jit.invoke` pushes a real
/// frame on the caller's stack rather than running a seam-free leaf, so `atomic.notify` completes
/// cleanly (`STATUS_OK`) instead of faulting `CapFault`.
#[test]
fn coop_futex_unit_compiles_but_invoking_it_faults() {
    let _g = ffi_guard();
    let unit_src = r#"memory 16
func (i64) -> (i64) {
block 0 (v0: i64) {
  vaddr = i64.const 0
  vcnt = i32.const 0
  vw = atomic.notify vaddr vcnt
  return v0
  }
}
"#;
    let unit = temen_text::parse_module(unit_src).expect("parse futex unit");
    temen_verify::verify_module(&unit).expect("verify futex unit");
    let blob = temen_encode::encode_module(&unit);
    assert!(
        temen_runtime::validate_and_link_unit(&blob, Some(16), &[]).is_ok(),
        "the gate admits a futex unit"
    );
    let m = temen_text::parse_module(&coop_jit_guest_text_with(&blob, "")).expect("parse");
    temen_verify::verify_module(&m).expect("verify");
    let want = onramp_exec_root(&m, b"");
    assert_eq!(
        want.status, STATUS_OK,
        "Decision 31 (#3155): Jit.invoke runs on the caller's stack and admits futex ops"
    );
}

/// Pump port: a guest with **no** eligible leaf (`cont.resume.block` + `suspend` on coop `!parks`,
/// nothing emittable) must refuse the open (`STATUS_UNSUPPORTED`) so the page runs the plain
/// bytecode path — same fail-closed gate.
#[test]
fn coop_open_fails_closed_without_an_eligible_leaf() {
    let _g = ffi_guard();
    let src = r#"memory 16
func () -> (i64) {
block 0 () {
  vf = i32.const 1
  vsp = i64.const 0
  vk = cont.new vf vsp
  varg = i64.const 1
  vs1, vv1 = cont.resume.block vk varg
  return vv1
  }
}
func (i64, i64) -> (i64) {
block 0 (vsp: i64, varg: i64) {
  vv = suspend varg
  return vv
  }
}
export 0 func "_start" 0
"#;
    let m = temen_text::parse_module(src).expect("parse");
    temen_verify::verify_module(&m).expect("verify");
    let bytes = temen_encode::encode_module(&m);
    let opened = temen_coop_open(
        bytes.as_ptr(),
        bytes.len(),
        core::ptr::null(),
        0,
        0,
        core::ptr::null(),
        0,
        0,
    );
    assert_eq!(
        opened, -STATUS_UNSUPPORTED,
        "nothing for the emitted tier to run → clean refusal (bytecode fallback)"
    );
    temen_coop_close();
}

/// #1651 — a fiber-hosting scheduler (`cont.new` + non-blocking `cont.resume` over a suspending
/// fiber, with NO pure helper functions at all) now emits its scheduler function via outlined
/// wrappers on the cooperative pump and matches the oracle byte-for-byte.
#[test]
fn coop_outlined_fiber_scheduler_emits_and_matches_oracle() {
    let _g = ffi_guard();
    let src = r#"memory 16
func () -> (i64) {
block 0 () {
  v0 = i64.const 7
  vr = call 1 (v0)
  return vr
  }
}
func (i64) -> (i64) {
block 0 (varg: i64) {
  vf = ref.func 2
  vsp = i64.const 0
  vk = cont.new vf vsp
  vs1, vv1 = cont.resume vk varg
  vs2, vv2 = cont.resume vk vv1
  vr = i64.add vv1 vv2
  return vr
  }
}
func (i64, i64) -> (i64) {
block 0 (vsp: i64, varg: i64) {
  vk = i64.const 100
  vs = i64.add varg vk
  vv = suspend vs
  vr = i64.add vv varg
  return vr
  }
}
export 0 func "_start" 0
"#;
    let m = temen_text::parse_module(src).expect("parse");
    temen_verify::verify_module(&m).expect("verify");
    let bytes = temen_encode::encode_module(&m);
    let want = onramp_exec_root(&m, b"");
    assert_eq!(want.status, STATUS_OK, "oracle sanity");
    assert_eq!(want.value, (7 + 100) + (107 + 7), "expected generator sum");

    let opened = temen_coop_open(
        bytes.as_ptr(),
        bytes.len(),
        core::ptr::null(),
        0,
        0,
        core::ptr::null(),
        0,
        0,
    );
    assert_eq!(opened, 0, "outlined fiber scheduler must open");
    let (_d, tierups, _invokes) = drive_coop_b2_session(&m);
    assert!(
        tierups >= 1,
        "outlined fiber scheduler (func 1) must tier up and run emitted (got {tierups})"
    );
    assert_eq!(temen_status(), want.status);
    assert_eq!(temen_coop_value(), want.value);
    temen_coop_close();
}

/// Pump port (#846, unit→**unit** native): the guest compiles + `install`s pure unit A, then
/// compiles unit B whose `call.dyn` reaches A's install slot — both emitted, the edge
/// dispatches natively (zero bounces), matching the oracle.
#[test]
fn coop_installed_unit_edge_dispatches_natively() {
    let _g = ffi_guard();
    let (out_h, jit_h) = onramp_out_jit_handles();
    let unit_a_src = r#"memory 16
func (i64) -> (i64) {
block 0 (v0: i64) {
  vk = i64.const 7
  vsum = i64.add v0 vk
  return vsum
  }
}
"#;
    let unit_b_src = r#"memory 16
func (i64, i64) -> (i64) {
block 0 (vslot: i64, vx: i64) {
  vs = i32.wrap_i64 vslot
  vr = call.dyn (i64) -> (i64) vs (vx)
  vk = i64.const 100
  vsum = i64.add vr vk
  return vsum
  }
}
"#;
    let blob_a = {
        let u = temen_text::parse_module(unit_a_src).expect("parse A");
        temen_verify::verify_module(&u).expect("verify A");
        temen_encode::encode_module(&u)
    };
    let blob_b = {
        let u = temen_text::parse_module(unit_b_src).expect("parse B");
        temen_verify::verify_module(&u).expect("verify B");
        temen_encode::encode_module(&u)
    };
    // Blob-staging bases, above the #1094 NULL guard (`[0, 16 KiB)` faults on any guest access).
    const A_BASE: i64 = 32768 + 4096;
    const B_BASE: i64 = 32768 + 8192;
    let (sa, sb) = (
        stage_blob("a", A_BASE, &blob_a),
        stage_blob("c", B_BASE, &blob_b),
    );
    let (la, lb) = (blob_a.len(), blob_b.len());
    const X: i64 = 5000;
    let src = format!(
        r#"memory 16
import 0 "vm_jit_compile" (i64, i64) -> (i64)
import 1 "vm_jit_invoke2" (i64, i64, i64) -> (i64)
func () -> (i64) {{
block 0 () {{
{sa}{sb}  vap = i64.const {A_BASE}
  val = i64.const {la}
  vca = call.import 0 (vap, val)
  vjit = i32.const {jit_h}
  vslot = call.cap 9 3 (i64) -> (i64) vjit (vca)
  vbp = i64.const {B_BASE}
  vbl = i64.const {lb}
  vcb = call.import 0 (vbp, vbl)
  vx = i64.const {X}
  vres = call.import 1 (vcb, vslot, vx)
  vsl = i64.const {SLOT}
  i64.store vsl vres
  vout = i32.const {out_h}
  vlen8 = i64.const 8
  vw = call.cap 0 1 (i64, i64) -> (i64) vout (vsl, vlen8)
  return vres
  }}
}}
export 0 func "_start" 0
"#
    );
    let m = temen_text::parse_module(&src).expect("parse");
    temen_verify::verify_module(&m).expect("verify");
    let bytes = temen_encode::encode_module(&m);

    let want = onramp_exec_root(&m, b"");
    assert_eq!(want.status, STATUS_OK, "oracle sanity");
    assert_eq!(want.value, X + 7 + 100, "oracle: B → installed A → +100");

    let opened = temen_coop_open(
        bytes.as_ptr(),
        bytes.len(),
        core::ptr::null(),
        0,
        0,
        core::ptr::null(),
        0,
        0,
    );
    assert_eq!(opened, 0, "open must admit (status {})", temen_status());
    let (d, _tierups, invokes) = drive_coop_b2_session(&m);
    assert!(invokes >= 1, "unit B must run emitted (non-vacuity)");
    assert!(
        d.bounces().is_empty(),
        "both units are emitted — the installed edge must dispatch natively: {:?}",
        d.bounces()
    );
    assert_eq!(temen_status(), want.status, "status parity with the oracle");
    assert_eq!(
        temen_coop_value(),
        want.value,
        "value parity with the oracle"
    );
    temen_coop_close();
}

/// Pump port (#1009 Mechanism 1): a guest with **more than 1024 functions** whose tier-up-eligible
/// dispatch leaf `call.dyn`s a slot beyond the 1024-slot floor — the emitted table and the
/// interpreter's `SharedSlots` must both size to `next_power_of_two(n_funcs)` so the two tiers mask
/// identically (a fixed-1024 mask silently reached a wrong, identically-typed function).
#[test]
fn coop_high_index_dispatch_beyond_the_table_floor_matches_the_oracle() {
    let _g = ffi_guard();
    let out_h = onramp_out_handle();
    const TARGET: usize = 1050;
    const INPUT: i64 = 12345;
    const DISTINCT: i64 = 777;
    assert_eq!(
        TARGET & 1023,
        26,
        "the fixed-1024 mask lands on an identity slot"
    );
    let mut fns = format!(
        r#"func () -> (i64) {{
block 0 () {{
  vin = i64.const {INPUT}
  vres = call 1 (vin)
  vsl = i64.const {SLOT}
  i64.store vsl vres
  vout = i32.const {out_h}
  vlen8 = i64.const 8
  vw = call.cap 0 1 (i64, i64) -> (i64) vout (vsl, vlen8)
  return vres
  }}
}}
"#
    );
    fns.push_str(&format!(
        r#"func (i64) -> (i64) {{
block 0 (v0: i64) {{
  vs = i32.const {TARGET}
  vr = call.dyn (i64) -> (i64) vs (v0)
  return vr
  }}
}}
"#
    ));
    for i in 2..=TARGET {
        if i == TARGET {
            fns.push_str(&format!(
                "func (i64) -> (i64) {{\nblock 0 (v0: i64) {{\n  vk = i64.const {DISTINCT}\n  vr = i64.add v0 vk\n  return vr\n  }}\n}}\n"
            ));
        } else {
            fns.push_str("func (i64) -> (i64) {\nblock 0 (v0: i64) {\n  return v0\n  }\n}\n");
        }
    }
    let src = format!("memory 16\n{fns}export 0 func \"_start\" 0\n");
    let m = temen_text::parse_module(&src).expect("parse");
    temen_verify::verify_module(&m).expect("verify");
    assert!(
        m.funcs.len() > (1usize << 10),
        "the guest must exceed the 1024-slot floor"
    );
    let bytes = temen_encode::encode_module(&m);

    let want = onramp_exec_root(&m, b"");
    assert_eq!(want.status, STATUS_OK, "oracle sanity");
    assert_eq!(
        want.value,
        INPUT + DISTINCT,
        "oracle: the dispatch reaches slot {TARGET}"
    );

    let opened = temen_coop_open(
        bytes.as_ptr(),
        bytes.len(),
        core::ptr::null(),
        0,
        0,
        core::ptr::null(),
        0,
        0,
    );
    assert_eq!(opened, 0, "open must admit (status {})", temen_status());
    assert!(
        (1u32 << temen_coop_table_log2()) >= m.funcs.len() as u32,
        "the table must cover every function: 1<<{} < {}",
        temen_coop_table_log2(),
        m.funcs.len()
    );
    let (d, tierups, _invokes) = drive_coop_b2_session(&m);
    assert!(tierups >= 1, "the dispatch leaf must tier up");
    assert!(
        d.bounces().is_empty(),
        "the indirect edge reaches an emitted function natively: {:?}",
        d.bounces()
    );
    assert_eq!(temen_status(), want.status, "status parity with the oracle");
    assert_eq!(
        temen_coop_value(),
        want.value,
        "value parity — the emitted high-index dispatch must reach slot {TARGET}, not {}",
        TARGET & 1023
    );
    temen_coop_close();
}

/// Pump port (#880, TIERUP-region bounce + growth): a tiered-up leaf's `call.dyn` lands on a
/// **shim** (the target hosts a fiber, so it stays interpreter-resident), whose callback grows the
/// window and streams — the leaf then stores into the just-grown page, correct only through the
/// post-bounce `"mapped"` fan-out; the bounce's stdout interleaves exactly as interpreted.
#[test]
fn coop_tierup_region_bounce_grows_and_streams() {
    let _g = ffi_guard();
    let (out_h, mem_h) = onramp_out_mem_handles();
    const X: i64 = 1234;
    let src = format!(
        r#"memory 16
func () -> (i64) {{
block 0 () {{
  vx = i64.const {X}
  vres = call 1 (vx)
  vsl = i64.const {SLOT}
  i64.store vsl vres
  vout = i32.const {out_h}
  vlen8 = i64.const 8
  vw = call.cap 0 1 (i64, i64) -> (i64) vout (vsl, vlen8)
  return vres
  }}
}}
func (i64) -> (i64) {{
block 0 (v0: i64) {{
  vs2 = i32.const 2
  va = call.dyn (i64) -> (i64) vs2 (v0)
  vsum = i64.add v0 va
  vaddr = i64.const 65552
  i64.store vaddr vsum
  vld = i64.load vaddr
  return vld
  }}
}}
func (i64) -> (i64) {{
block 0 (v0: i64) {{
  vas = i32.const {mem_h}
  voff = i64.const 65536
  vlen = i64.const 16384
  vprot = i32.const 3
  vr = call.cap 3 0 (i64, i64, i32) -> (i64) vas (voff, vlen, vprot)
  vout = i32.const {out_h}
  vzero = i64.const 0
  vlen8 = i64.const 8
  vw = call.cap 0 1 (i64, i64) -> (i64) vout (vzero, vlen8)
  vf = i32.const 3
  vk2 = cont.new vf vzero
  vs1, vv1 = cont.resume vk2 vzero
  vk = i64.const {BOUNCE_K}
  vsum = i64.add v0 vk
  return vsum
  }}
}}
func (i64, i64) -> (i64) {{
block 0 (vsp: i64, varg: i64) {{
  return varg
  }}
}}
export 0 func "_start" 0
"#
    );
    let m = temen_text::parse_module(&src).expect("parse");
    temen_verify::verify_module(&m).expect("verify");
    let bytes = temen_encode::encode_module(&m);

    let want = onramp_exec_root(&m, b"");
    assert_eq!(want.status, STATUS_OK, "oracle sanity");
    assert_eq!(want.value, 2 * X + BOUNCE_K, "oracle value");

    let opened = temen_coop_open(
        bytes.as_ptr(),
        bytes.len(),
        core::ptr::null(),
        0,
        0,
        core::ptr::null(),
        0,
        0,
    );
    assert_eq!(opened, 0, "open must admit (status {})", temen_status());
    let (d, tierups, _invokes) = drive_coop_b2_session(&m);
    assert!(tierups >= 1, "the leaf must tier up");
    assert!(
        d.bounces().len() >= 4,
        "the outlined cap/fiber wrappers (grow, write, cont.new, cont.resume) must bounce: {:?}",
        d.bounces()
    );
    assert_eq!(temen_status(), want.status, "status parity with the oracle");
    assert_eq!(
        temen_coop_value(),
        want.value,
        "value parity (mid-region growth admitted post-bounce)"
    );
    // SAFETY: capture slots staged by the DONE arm; this thread is the only accessor (FFI_LOCK).
    let got_out =
        unsafe { std::slice::from_raw_parts(temen_stdout_ptr(), temen_stdout_len()) }.to_vec();
    assert_eq!(got_out, want.stdout, "stdout parity (bounce ordering)");
    temen_coop_close();
}

/// Pump port (#880, run-registry fiber persistence): a fiber created inside a TIERUP-region bounce
/// registers in the **run-level** registry — `_start` (interpreted) resumes it *after* the emitted
/// region returned. An invoke-confined registry would `FiberFault` where the interpreter succeeds;
/// pins the context split in the driver's bounce.
#[test]
fn coop_fiber_from_tierup_bounce_persists() {
    let _g = ffi_guard();
    let (out_h, _mem_h) = onramp_out_mem_handles();
    const X: i64 = 500;
    let src = format!(
        r#"memory 16
func () -> (i64) {{
block 0 () {{
  vx = i64.const {X}
  vr1 = call 1 (vx)
  vha = i64.const 34872
  vh = i64.load vha
  varg = i64.const 77
  vs2, vv2 = cont.resume vh varg
  vres = i64.add vr1 vv2
  vsl = i64.const {SLOT}
  i64.store vsl vres
  vout = i32.const {out_h}
  vlen8 = i64.const 8
  vw = call.cap 0 1 (i64, i64) -> (i64) vout (vsl, vlen8)
  return vres
  }}
}}
func (i64) -> (i64) {{
block 0 (v0: i64) {{
  vs2 = i32.const 2
  vr = call.dyn (i64) -> (i64) vs2 (v0)
  return vr
  }}
}}
func (i64) -> (i64) {{
block 0 (v0: i64) {{
  vf = i32.const 3
  vsp = i64.const 0
  vk = cont.new vf vsp
  vs1, vv1 = cont.resume vk v0
  vha = i64.const 34872
  i64.store vha vk
  return vv1
  }}
}}
func (i64, i64) -> (i64) {{
block 0 (vsp: i64, varg: i64) {{
  vk = i64.const 11
  vs = i64.add varg vk
  vv = suspend vs
  vk2 = i64.const 22
  vr = i64.add vv vk2
  return vr
  }}
}}
export 0 func "_start" 0
"#
    );
    let m = temen_text::parse_module(&src).expect("parse");
    temen_verify::verify_module(&m).expect("verify");
    let bytes = temen_encode::encode_module(&m);

    let want = onramp_exec_root(&m, b"");
    assert_eq!(want.status, STATUS_OK, "oracle sanity");
    assert_eq!(
        want.value,
        (X + 11) + (77 + 22),
        "oracle: bounce-created fiber + later resume"
    );

    let opened = temen_coop_open(
        bytes.as_ptr(),
        bytes.len(),
        core::ptr::null(),
        0,
        0,
        core::ptr::null(),
        0,
        0,
    );
    assert_eq!(opened, 0, "open must admit (status {})", temen_status());
    let (d, tierups, _invokes) = drive_coop_b2_session(&m);
    assert!(tierups >= 1, "the dispatching leaf must tier up");
    assert!(
        !d.bounces().is_empty(),
        "the outlined fiber-creating/resuming wrappers must bounce: {:?}",
        d.bounces()
    );
    assert_eq!(temen_status(), want.status, "status parity with the oracle");
    assert_eq!(
        temen_coop_value(),
        want.value,
        "value parity — the bounce-created fiber persisted into the run registry"
    );
    temen_coop_close();
}

/// #2443: a fiber resumed inside a bounce cannot stop its task, so where the module holds a
/// scheduler op a resume is a seed. Here f2 resumes a fiber whose `atomic.notify` is a scheduler
/// stop. Were f2 a cross-tier leaf, f1 would emit and the notify would fault inside f2's bounce;
/// as a seed it keeps f1 interpreted, and the run matches the oracle. f4 is the run's emitted
/// region, which the open needs.
#[test]
fn coop_a_fiber_that_stops_keeps_its_resumers_callers_interpreted() {
    let _g = ffi_guard();
    let (out_h, _mem_h) = onramp_out_mem_handles();
    let src = format!(
        r#"memory 16
func () -> (i64) {{
block 0 () {{
  vx = i64.const 500
  vr1 = call 1 (vx)
  vr4 = call 4 (vx)
  vr = i64.add vr1 vr4
  vsl = i64.const {SLOT}
  i64.store vsl vr
  vout = i32.const {out_h}
  vlen8 = i64.const 8
  vw = call.cap 0 1 (i64, i64) -> (i64) vout (vsl, vlen8)
  return vr
  }}
}}
func (i64) -> (i64) {{
block 0 (v0: i64) {{
  vk = i64.const 100
  vsum = i64.add v0 vk
  vr = call 2 (vsum)
  return vr
  }}
}}
func (i64) -> (i64) {{
block 0 (v0: i64) {{
  vf = ref.func 3
  vsp = i64.const 0
  vk = cont.new vf vsp
  vs, vv = cont.resume vk v0
  return vv
  }}
}}
func (i64, i64) -> (i64) {{
block 0 (vsp: i64, varg: i64) {{
  vaddr = i64.const 16384
  vc = i32.const 1
  vn = atomic.notify vaddr vc
  vk = i64.const 7
  vr = i64.add varg vk
  return vr
  }}
}}
func (i64) -> (i64) {{
block 0 (v0: i64) {{
  vk = i64.const 3
  vr = i64.mul v0 vk
  return vr
  }}
}}
export 0 func "_start" 0
"#
    );
    let m = temen_text::parse_module(&src).expect("parse");
    temen_verify::verify_module(&m).expect("verify");
    let bytes = temen_encode::encode_module(&m);

    let want = onramp_exec_root(&m, b"");
    assert_eq!(want.status, STATUS_OK, "oracle sanity");
    assert_eq!(
        want.value,
        (500 + 100 + 7) + 500 * 3,
        "oracle: the fiber notifies and returns"
    );

    let opened = temen_coop_open(
        bytes.as_ptr(),
        bytes.len(),
        core::ptr::null(),
        0,
        0,
        core::ptr::null(),
        0,
        0,
    );
    assert_eq!(opened, 0, "open must admit (status {})", temen_status());
    let (_d, tierups) = drive_coop_b2_session_allow_trap(&m);
    assert!(tierups >= 1, "f4 must tier up");
    assert_eq!(temen_status(), want.status, "status parity with the oracle");
    assert_eq!(temen_coop_value(), want.value, "value parity");
    temen_coop_close();
}

/// Pump port (#888/#889, direct cross-tier over the live window): an eligible leaf's **direct
/// `Call`** to a cap-calling helper — post-#889 the helper's cap sites are outlined, so the helper
/// itself emits and the live-window bounces are its wrappers 4/5 (grow + stream), with the leaf
/// storing into the just-grown page after the bounce.
#[test]
fn coop_direct_cross_tier_call_bounces_over_the_live_window() {
    let _g = ffi_guard();
    let (out_h, mem_h) = onramp_out_mem_handles();
    let src = format!(
        r#"memory 16
func () -> (i64) {{
block 0 () {{
  vx = i64.const 7
  vres = call 1 (vx)
  vsl = i64.const {SLOT}
  i64.store vsl vres
  vout = i32.const {out_h}
  vlen8 = i64.const 8
  vw = call.cap 0 1 (i64, i64) -> (i64) vout (vsl, vlen8)
  return vres
  }}
}}
func (i64) -> (i64) {{
block 0 (v0: i64) {{
  vk = i64.const {PLEAF_K}
  vsum = i64.add v0 vk
  vg = call 2 (vsum)
  vaddr = i64.const {PROBE}
  i64.store vaddr vg
  vld = i64.load vaddr
  return vld
  }}
}}
func (i64) -> (i64) {{
block 0 (v0: i64) {{
  vas = i32.const {mem_h}
  voff = i64.const 65536
  vlen = i64.const 16384
  vprot = i32.const 3
  vr = call.cap 3 0 (i64, i64, i32) -> (i64) vas (voff, vlen, vprot)
  vout = i32.const {out_h}
  vzero = i64.const 0
  vlen8 = i64.const 8
  vw = call.cap 0 1 (i64, i64) -> (i64) vout (vzero, vlen8)
  vk = i64.const {XT_K}
  vsum = i64.add v0 vk
  return vsum
  }}
}}
export 0 func "_start" 0
"#
    );
    let m = temen_text::parse_module(&src).expect("parse");
    temen_verify::verify_module(&m).expect("verify");
    let bytes = temen_encode::encode_module(&m);

    let want = onramp_exec_root(&m, b"");
    assert_eq!(want.status, STATUS_OK, "oracle sanity");
    assert_eq!(want.value, 7 + PLEAF_K + XT_K, "oracle value");

    let opened = temen_coop_open(
        bytes.as_ptr(),
        bytes.len(),
        core::ptr::null(),
        0,
        0,
        core::ptr::null(),
        0,
        0,
    );
    assert_eq!(
        opened,
        0,
        "#888: the leaf with a direct cross-tier call must be eligible (status {})",
        temen_status()
    );
    let (d, tierups, _invokes) = drive_coop_b2_session(&m);
    assert!(tierups >= 1, "the widened leaf must tier up (non-vacuity)");
    assert!(
        d.bounces().contains(&4) && d.bounces().contains(&5),
        "the cap-calling helper's outlined wrappers must bounce over the live window: {:?}",
        d.bounces()
    );
    assert!(
        !d.bounces().contains(&2),
        "#889: the helper itself must emit (its cap sites are outlined), not bounce: {:?}",
        d.bounces()
    );
    assert_eq!(temen_status(), want.status, "status parity with the oracle");
    assert_eq!(temen_coop_value(), want.value, "value parity");
    // SAFETY: capture slots staged by the DONE arm; this thread is the only accessor (FFI_LOCK).
    let got_out =
        unsafe { std::slice::from_raw_parts(temen_stdout_ptr(), temen_stdout_len()) }.to_vec();
    assert_eq!(
        got_out, want.stdout,
        "stdout parity (bounce ordering included)"
    );
    temen_coop_close();
}

/// Pump port (#926 slice 1): a guest whose concurrency op is **linked but dead** (unreachable) is
/// admitted, its dead op never reached, and its pure leaf tiers up — parity with the oracle.
#[test]
fn coop_dead_concurrency_op_is_admitted_and_tiers_up() {
    let _g = ffi_guard();
    let (out_h, mem_h) = onramp_out_mem_handles();
    let src = format!(
        r#"memory 16
func () -> (i64) {{
block 0 () {{
  vas = i32.const {mem_h}
  voff = i64.const 65536
  vlen = i64.const 16384
  vprot = i32.const 3
  vr = call.cap 3 0 (i64, i64, i32) -> (i64) vas (voff, vlen, vprot)
  vprobe = i64.const {PROBE}
  vres = call 1 (vprobe)
  vsl = i64.const {SLOT}
  i64.store vsl vres
  vout = i32.const {out_h}
  vlen8 = i64.const 8
  vw = call.cap 0 1 (i64, i64) -> (i64) vout (vsl, vlen8)
  return vres
  }}
}}
func (i64) -> (i64) {{
block 0 (v0: i64) {{
  vk = i64.const {PLEAF_K}
  vsum = i64.add v0 vk
  vp = i64.const 8
  vaddr = i64.add v0 vp
  i64.store vaddr vsum
  vld = i64.load vaddr
  return vld
  }}
}}
func () -> (i64) {{
block 0 () {{
  vaddr = i64.const 0
  vexp = i32.const 0
  vto = i64.const -1
  vst = i32.atomic.wait vaddr vexp vto
  vst64 = i64.extend_i32_s vst
  return vst64
  }}
}}
export 0 func "_start" 0
"#
    );
    let m = temen_text::parse_module(&src).expect("parse");
    temen_verify::verify_module(&m).expect("verify");
    let bytes = temen_encode::encode_module(&m);

    let want = onramp_exec_root(&m, b"");
    assert_eq!(want.status, STATUS_OK, "oracle sanity");
    assert_eq!(want.value, PROBE + PLEAF_K, "oracle value");

    let opened = temen_coop_open(
        bytes.as_ptr(),
        bytes.len(),
        core::ptr::null(),
        0,
        0,
        core::ptr::null(),
        0,
        0,
    );
    assert_eq!(
        opened,
        0,
        "a dead concurrency op must not refuse (status {})",
        temen_status()
    );
    let (_d, tierups, _invokes) = drive_coop_b2_session(&m);
    assert!(
        tierups >= 1,
        "the pure leaf must tier up beside the dead op"
    );
    assert_eq!(temen_status(), want.status, "status parity with the oracle");
    assert_eq!(temen_coop_value(), want.value, "value parity");
    // SAFETY: capture slots staged at DONE; this thread is the only accessor (FFI_LOCK).
    let got_out =
        unsafe { std::slice::from_raw_parts(temen_stdout_ptr(), temen_stdout_len()) }.to_vec();
    assert_eq!(got_out, want.stdout, "stdout parity");
    temen_coop_close();
}

/// Pump port (#926 slice 1), **adjusted**: a guest that actually reaches an `atomic.notify` — the
/// pump DECLINES it (`TIERUP_RUN_TRAP` → interpreter re-run); this driver **services** it (the
/// point of the cooperative scheduler), so the strictly stronger property holds: the guest runs to
/// DONE with full parity, its leaf having tiered up first.
#[test]
fn coop_reachable_concurrency_op_is_serviced_and_matches_the_oracle() {
    let _g = ffi_guard();
    let out_h = onramp_out_handle();
    let src = format!(
        r#"memory 16
func () -> (i64) {{
block 0 () {{
  vprobe = i64.const 7
  vres = call 1 (vprobe)
  vsl = i64.const {SLOT}
  i64.store vsl vres
  vout = i32.const {out_h}
  vlen8 = i64.const 8
  vw = call.cap 0 1 (i64, i64) -> (i64) vout (vsl, vlen8)
  vaddr = i64.const 0
  vcnt = i32.const 1
  vn = atomic.notify vaddr vcnt
  vn64 = i64.extend_i32_s vn
  return vn64
  }}
}}
func (i64) -> (i64) {{
block 0 (v0: i64) {{
  vk = i64.const {PLEAF_K}
  vsum = i64.add v0 vk
  return vsum
  }}
}}
export 0 func "_start" 0
"#
    );
    let m = temen_text::parse_module(&src).expect("parse");
    temen_verify::verify_module(&m).expect("verify");
    let bytes = temen_encode::encode_module(&m);

    let want = onramp_exec_root(&m, b"");
    assert_eq!(
        want.status, STATUS_OK,
        "oracle sanity (notify with no waiters returns 0)"
    );

    let opened = temen_coop_open(
        bytes.as_ptr(),
        bytes.len(),
        core::ptr::null(),
        0,
        0,
        core::ptr::null(),
        0,
        0,
    );
    assert_eq!(opened, 0, "admitted (status {})", temen_status());
    let (_d, tierups, _invokes) = drive_coop_b2_session(&m);
    assert!(tierups >= 1, "the leaf tiered up before the concurrency op");
    assert_eq!(
        temen_status(),
        want.status,
        "the reachable atomic.notify is SERVICED here (the pump declined it) — full parity"
    );
    assert_eq!(temen_coop_value(), want.value, "value parity");
    temen_coop_close();
}

/// Pump port (#889, the card shape): a hot loop with **one inline stdout `call.cap` per iteration**
/// — the site outlines, the loop emits and tiers up, and each iteration's cap write bounces to the
/// outlined wrapper (index 3), interleaving stdout exactly as interpreted.
#[test]
fn coop_hot_loop_with_inline_cap_write_emits_and_bounces_per_iteration() {
    let _g = ffi_guard();
    let out_h = onramp_out_handle();
    let src = format!(
        r#"memory 16
func () -> (i64) {{
block 0 () {{
  vn = i64.const {HOT_N}
  vres = call 1 (vn)
  vsl = i64.const {SLOT}
  i64.store vsl vres
  vout = i32.const {out_h}
  vlen8 = i64.const 8
  vw = call.cap 0 1 (i64, i64) -> (i64) vout (vsl, vlen8)
  return vres
  }}
}}
func (i64) -> (i64) {{
block 0 (v0: i64) {{
  vacc0 = i64.const 0
  br 1(v0, vacc0)
}}
block 1 (vi: i64, vacc: i64) {{
  vk = i64.const {HOT_K}
  vmul = i64.mul vi vk
  vacc2 = i64.add vacc vmul
  vsl2 = i64.const {SLOT2}
  i64.store vsl2 vacc2
  vout = i32.const {out_h}
  vlen8 = i64.const 8
  vw = call.cap 0 1 (i64, i64) -> (i64) vout (vsl2, vlen8)
  vone = i64.const -1
  vnext = i64.add vi vone
  vz = i64.const 0
  vgo = i64.ne vnext vz
  br_if vgo 1(vnext, vacc2) 2(vacc2)
}}
block 2 (vr: i64) {{
  return vr
  }}
}}
export 0 func "_start" 0
"#
    );
    let m = temen_text::parse_module(&src).expect("parse");
    temen_verify::verify_module(&m).expect("verify");
    let bytes = temen_encode::encode_module(&m);

    let want = onramp_exec_root(&m, b"");
    assert_eq!(want.status, STATUS_OK, "oracle sanity");
    let expect = HOT_K * (1..=HOT_N).sum::<i64>();
    assert_eq!(want.value, expect, "oracle value");

    let opened = temen_coop_open(
        bytes.as_ptr(),
        bytes.len(),
        core::ptr::null(),
        0,
        0,
        core::ptr::null(),
        0,
        0,
    );
    assert_eq!(
        opened,
        0,
        "#889: the cap-bearing hot loop must be admitted (status {})",
        temen_status()
    );
    let (d, tierups, _invokes) = drive_coop_b2_session(&m);
    assert!(tierups >= 1, "the hot loop must tier up (non-vacuity)");
    assert_eq!(
        d.bounces(),
        &vec![3u32; HOT_N as usize][..],
        "each iteration's cap write bounces to f1's outlined wrapper, nothing else bounces"
    );
    assert_eq!(temen_status(), want.status, "status parity with the oracle");
    assert_eq!(temen_coop_value(), want.value, "value parity");
    // SAFETY: capture slots staged by the DONE arm; this thread is the only accessor (FFI_LOCK).
    let got_out =
        unsafe { std::slice::from_raw_parts(temen_stdout_ptr(), temen_stdout_len()) }.to_vec();
    assert_eq!(
        got_out, want.stdout,
        "stdout parity — per-iteration writes interleave as interpreted"
    );
    temen_coop_close();
}

/// Pump port (#835 capstone, asset-gated): the real JACL self-hosted compiler-guest — `vm_jit_*`
/// imports + fiber scheduler — runs through this driver observably identical to the interpreter
/// oracle, emitted events serviced by the full B2 driver as they surface. Absent asset ⇒ SKIP.
#[test]
fn coop_jacl_compiler_runs_through_the_driver() {
    let _g = ffi_guard();
    // The sibling-repo layout, or `JACL_COMPILER_TEMEN` (#1334: built from jacl_impl against this
    // tree's `temen-llvm-translate`).
    let path = std::env::var("JACL_COMPILER_TEMEN").unwrap_or_else(|_| {
        concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../../codegen/selfhost/build/jacl_compiler.temen"
        )
        .to_string()
    });
    let Ok(bytes) = std::fs::read(&path) else {
        eprintln!(
            "SKIP: jacl_compiler.temen absent (run codegen/selfhost/build_compiler_temen.sh)"
        );
        return;
    };
    let compiler = temen_encode::decode_module(&bytes).expect("decode jacl_compiler.temen");
    const MACRO_SRC: &[u8] = b"defmacro unless {cond body} { syntax-quote [if ~cond {} ~body] }\n\
                               mut hit 0\nunless [== 1 2] { set hit 5 }\nhit\n";

    let want = onramp_exec_root(&compiler, MACRO_SRC);
    let opened = temen_coop_open(
        bytes.as_ptr(),
        bytes.len(),
        MACRO_SRC.as_ptr(),
        MACRO_SRC.len(),
        0,
        core::ptr::null(),
        0,
        0,
    );
    if opened != 0 {
        // The driver may still refuse the giant module (fail-closed); pin the refusal is clean.
        assert_eq!(opened, -STATUS_UNSUPPORTED, "refusal must be clean");
        eprintln!("SKIP: coop refused the compiler-guest (clean bytecode fallback)");
        return;
    }
    // Uncapped drive (the compiler fires many events — the session driver's runaway caps are for
    // the small synthetic guests).
    let mut d = CoopB2Driver::new();
    let mut tierups = 0u32;
    loop {
        match temen_coop_run() {
            COOP_RUN_JIT_INVOKE => d.service_jit_invoke(),
            COOP_RUN_TIERUP => {
                tierups += 1;
                let f = temen_coop_func() as usize;
                d.service_tierup(compiler.funcs[f].results.len());
            }
            // #1334: the macro program used to end here — the staging's `Jit.invoke` fired inside a
            // cross-tier bounce, which the nested drive `CapFault`ed. Drive to the end and compare.
            COOP_RUN_DONE | COOP_RUN_TRAP => break,
            ev => panic!("unexpected pump event {ev} (status {})", temen_status()),
        }
    }
    eprintln!(
        "jacl coop: status={} tierups={tierups} bounces={}",
        temen_status(),
        d.bounces().len()
    );
    assert_eq!(temen_status(), want.status, "status parity with the oracle");
    assert_eq!(
        temen_coop_value(),
        want.value,
        "value parity with the oracle"
    );
    // SAFETY: capture slots staged by the DONE arm; this thread is the only accessor (FFI_LOCK).
    let got_out =
        unsafe { std::slice::from_raw_parts(temen_stdout_ptr(), temen_stdout_len()) }.to_vec();
    assert_eq!(got_out, want.stdout, "stdout parity with the oracle");
    // #1334's acceptance: the macro expanded in-guest (`unless` → `if` → `br_if`) on a run that
    // really tiered up and bounced (the staging runs interpreted inside a bounce), never declined.
    assert!(
        String::from_utf8_lossy(&got_out).contains("br_if"),
        "the macro expanded in-guest"
    );
    assert!(tierups > 0, "the compiler-guest tiered up");
    assert!(
        !d.bounces().is_empty(),
        "the staging ran through a cross-tier bounce"
    );
    temen_coop_close();
}

/// #1233 — the **Forth kernel** on the cooperative tier (asset-gated). `process`, the outer
/// interpreter, tiers up as an emitted frame and, from *there*, `vm_jit_install`s each colon
/// definition and `call.dyn`s it — the install-mid-event shape the per-event table sync assumed never
/// happens ("installs only happen between events"): the emitted `call_indirect` hit a stale empty
/// slot and the session died `COOP_RUN_TRAP` on `process` (func 42). With the post-bounce re-sync
/// ([`sync_table_in`] from [`call_interp_host`]) the session runs to DONE observably identical to the
/// oracle, the words dispatched natively to their emitted units. Non-vacuity pins the exact shape:
/// ≥1 tier-up, ≥1 bounce that re-synced the table, ≥1 word instantiated as real emitted wasm.
#[test]
fn coop_forth_kernel_tiers_up_and_matches_the_oracle() {
    let _g = ffi_guard();
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/web/assets/forth.temen");
    let Ok(bytes) = std::fs::read(path) else {
        eprintln!("SKIP: forth.temen absent (bash scripts/rebuild-assets.sh)");
        return;
    };
    let kernel = temen_encode::decode_module(&bytes).expect("decode forth.temen");
    // Words defined then called from the same emitted `process` frame; `sumsq` is a hot loop over
    // `sq` so the word-to-word `call.dyn` edge is exercised natively, not just once.
    const PROGRAM: &[u8] = b": sq ( n -- n ) dup * ;\n\
                             : fact ( n -- n ) dup 1 > if dup 1- recurse * else drop 1 then ;\n\
                             5 sq . 10 fact . cr\n\
                             : sumsq ( n -- s ) 0 swap 0 do i sq + loop ;\n\
                             100 sumsq . cr\n";

    let want = onramp_exec_root(&kernel, PROGRAM);
    assert_eq!(want.status, STATUS_OK, "the oracle must run the program");
    let opened = temen_coop_open(
        bytes.as_ptr(),
        bytes.len(),
        PROGRAM.as_ptr(),
        PROGRAM.len(),
        0,
        core::ptr::null(),
        0,
        0,
    );
    assert_eq!(
        opened,
        0,
        "the Forth kernel must open on the coop tier (status {})",
        temen_status()
    );
    let mut d = CoopB2Driver::new();
    let mut tierups = 0u32;
    loop {
        match temen_coop_run() {
            COOP_RUN_JIT_INVOKE => d.service_jit_invoke(),
            COOP_RUN_TIERUP => {
                tierups += 1;
                let f = temen_coop_func() as usize;
                d.service_tierup(kernel.funcs[f].results.len());
            }
            COOP_RUN_DONE => break,
            ev => panic!(
                "unexpected pump event {ev} (status {}, func {})",
                temen_status(),
                temen_coop_func()
            ),
        }
    }
    assert_eq!(temen_status(), want.status, "status parity with the oracle");
    assert_eq!(
        temen_coop_value(),
        want.value,
        "value parity with the oracle"
    );
    // SAFETY: capture slots staged by the DONE arm; this thread is the only accessor (FFI_LOCK).
    let got_out =
        unsafe { std::slice::from_raw_parts(temen_stdout_ptr(), temen_stdout_len()) }.to_vec();
    assert_eq!(
        String::from_utf8_lossy(&got_out),
        String::from_utf8_lossy(&want.stdout),
        "stdout parity with the oracle"
    );
    assert!(tierups >= 1, "non-vacuity: the kernel must tier up");
    assert!(
        d.bounce_syncs() >= 1,
        "non-vacuity: a mid-event install must have re-synced the table from its bounce"
    );
    assert!(
        d.unit_count() >= 1,
        "non-vacuity: at least one word must run as real emitted wasm"
    );
    eprintln!(
        "forth coop: tierups={tierups} bounce_syncs={} units={} bounces={}",
        d.bounce_syncs(),
        d.unit_count(),
        d.bounces().len()
    );
    temen_coop_close();
}

/// #1233 — the declared frontier of the Forth-on-coop shape: a **thread word** (`spawn`/`join`)
/// reached from the emitted `process` frame. The kernel's `spawn` helper is interpreter-resident, so
/// the `thread.spawn` surfaces inside a *bounce* — where a nested drive owns no scheduler to create
/// the task in, and a `join` would park the emitted frame that is on the wasm stack. The nested drive
/// keeps it an inert `CapFault`, the region traps, and the session declines to the interpreter
/// (`COOP_RUN_TRAP`, status 3 — `play.js` logs the fallback and re-runs interpreted). If servicing
/// lands, this pin flips: move the program into the parity test above. Absent asset ⇒ SKIP.
#[test]
fn coop_forth_thread_words_decline_to_the_oracle() {
    let _g = ffi_guard();
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/web/assets/forth.temen");
    let Ok(bytes) = std::fs::read(path) else {
        eprintln!("SKIP: forth.temen absent (bash scripts/rebuild-assets.sh)");
        return;
    };
    let kernel = temen_encode::decode_module(&bytes).expect("decode forth.temen");
    const PROGRAM: &[u8] = b": work ( x -- y ) 1000 * ;\n' work 7 spawn join . cr\n";
    let want = onramp_exec_root(&kernel, PROGRAM);
    assert_eq!(want.status, STATUS_OK, "the oracle must run the program");
    let opened = temen_coop_open(
        bytes.as_ptr(),
        bytes.len(),
        PROGRAM.as_ptr(),
        PROGRAM.len(),
        0,
        core::ptr::null(),
        0,
        0,
    );
    assert_eq!(opened, 0, "the kernel must open on the coop tier");
    let (_d, tierups) = drive_coop_b2_session_allow_trap(&kernel);
    assert!(
        tierups >= 1,
        "non-vacuity: `process` must have tiered up first"
    );
    assert_eq!(
        temen_status(),
        STATUS_TRAP,
        "a spawn reached from the emitted frame must decline the run (the declared frontier)"
    );
    temen_coop_close();
}

// ---- #816 env-routed tier-up: a §14 confined child served over REAL emitted wasm ----------------

/// #816: opt the on-ramp powerbox into the `"instantiator"` grant for this test, resetting on drop
/// (panic-safe) so no other test's guest inherits spawn authority. Composes with [`ffi_guard`]
/// (holds the FFI lock + tiers up every eligible call first).
// The inner `HotnessGuard` is held purely for its Drop (resets the instantiator grant), never read.
struct InstantiatorGuard(#[allow(dead_code)] HotnessGuard);
fn instantiator_guard() -> InstantiatorGuard {
    let g = ffi_guard();
    temen_onramp_set_grant_instantiator(1);
    InstantiatorGuard(g)
}
impl Drop for InstantiatorGuard {
    fn drop(&mut self) {
        temen_onramp_set_grant_instantiator(0);
    }
}

/// The #816 guest: `_start` resolves its (knob-granted) `"instantiator"` and `"budget"` by name,
/// spawns its child image (f1) detached through a spawn record — a window of its own — joins it,
/// then calls the eligible leaf f2 itself. f2 stores marker 21 at offset 16384 of whichever window
/// runs it and returns x*3 + 7. The child adds the marker it reads back in its own window to its
/// result (f(5) = 22, + 21); the root reads its own 16384 before its leaf call (0) and after (21). A
/// mis-routed per-event `win` (the root's base for the child's event) would land the child's marker
/// in the root's window: the child would read 0 and the root 21 before its call, and the sum would
/// change. The marker offset clears the #1094 NULL guard (`[0, 16 KiB)`), as do the handle-stash
/// names (33792, 33808) and the record (34816).
/// Sum = child 43 + root f(3)=16 + 21 - 0 = 80.
/// The by-name `"budget"` (`grant_detached_spawn_caps`), packed into one word for `self.resolve`.
const BUDGET_NAME: i64 = i64::from_le_bytes(*b"budget\0\0");

/// The by-name `"child"` (`grant_child_image`, from the guest's `_child` export), packed into one
/// word for `self.resolve`.
const CHILD_NAME: i64 = i64::from_le_bytes(*b"child\0\0\0");

/// The stores that resolve `"budget"` and `"child"` (the guest's child image, which starts at its
/// bootstrap, function 0, which calls f1) and build a spawn record at 34816 spawning that image
/// detached — its declared window, no pager or pre-mapped region — paid from that budget. Leaves
/// the record's address in `vrec`.
fn record_f1() -> String {
    format!(
        "  vbw = i64.const {BUDGET_NAME}
  vba = i64.const 33808
  i64.store vba vbw
  vbl = i64.const 6
  vb = self.resolve vba vbl
  vcw = i64.const {CHILD_NAME}
  vca = i64.const 33824
  i64.store vca vcw
  vcl = i64.const 5
  vrm = self.resolve vca vcl
  vrec = i64.const 34816
  vrw0 = i64.const -4294967296
  i64.store vrec vrw0
  i32.store vrec vrm offset=8
  i32.store vrec vb offset=12
  vrw6 = i64.const 4294967295
  i64.store vrec vrw6 offset=48
"
    )
}

fn coop_child_guest_text() -> String {
    let out_h = onramp_out_handle();
    let name = b"instantiator";
    let mut w0 = [0u8; 8];
    w0.copy_from_slice(&name[0..8]);
    let mut w1 = [0u8; 8];
    w1[..4].copy_from_slice(&name[8..12]);
    let (w0, w1) = (i64::from_le_bytes(w0), i64::from_le_bytes(w1));
    format!(
        r#"memory 17
func () -> (i64) {{
block 0 () {{
  vw0 = i64.const {w0}
  va0 = i64.const 33792
  i64.store va0 vw0
  vw1 = i64.const {w1}
  va1 = i64.const 33800
  i64.store va1 vw1
  vnl = i64.const 12
  vh = self.resolve va0 vnl
{record}  vch = call.cap 6 0 (i64) -> (i32) vh (vrec)
  vj_st, vj = call.cap 6 1 (i32) -> (i64, i64) vh (vch)
  vma = i64.const 16384
  vpre = i32.load8_u vma
  vpree = i64.extend_i32_u vpre
  v3 = i64.const 3
  vlocal = call 2 (v3)
  vm0 = i32.load8_u vma
  vm0e = i64.extend_i32_u vm0
  vs1 = i64.add vj vlocal
  vs2 = i64.add vs1 vm0e
  vs3 = i64.sub vs2 vpree
  vslot = i64.const {SLOT}
  i64.store vslot vs3
  vout = i32.const {out_h}
  vlen8 = i64.const 8
  vwr = call.cap 0 1 (i64, i64) -> (i64) vout (vslot, vlen8)
  return vs3
  }}
}}
func (i64) -> (i64) {{
block 0 (v0: i64) {{
  v5 = i64.const 5
  vr = call 2 (v5)
  vma = i64.const 16384
  vm = i32.load8_u vma
  vme = i64.extend_i32_u vm
  vs = i64.add vr vme
  return vs
  }}
}}
func (i64) -> (i64) {{
block 0 (vx: i64) {{
  v21 = i32.const 21
  va = i64.const 16384
  i32.store8 va v21
  v3 = i64.const 3
  vm = i64.mul vx v3
  v7 = i64.const 7
  vad = i64.add vm v7
  return vad
  }}
}}
export 0 func "_start" 0
export 1 func "_child" 1
"#,
        record = record_f1()
    )
}

/// The child, the guest's child image, tiers up over its own window, at its entry (#1414 ED-1): the
/// image's bootstrap f0, through the image's own emit (#2248), which runs the child's call to the
/// leaf in emitted code too. The image is the first module the run compiles after the guest:
/// program 1.
#[test]
fn coop_tierup_serves_a_detached_child_over_its_own_window() {
    let _g = instantiator_guard();
    let m = temen_text::parse_module(&coop_child_guest_text()).expect("parse");
    temen_verify::verify_module(&m).expect("verify");
    let bytes = temen_encode::encode_module(&m);

    // Oracle: the plain bytecode path with the identical (knob-granted) powerbox.
    let want = onramp_exec_root(&m, b"");
    assert_eq!(want.status, STATUS_OK, "oracle sanity");
    assert_eq!(
        want.value, 80,
        "oracle: 43 + 16 + 21 - 0 (each marker landed in its own window)"
    );

    let opened = temen_coop_open(
        bytes.as_ptr(),
        bytes.len(),
        core::ptr::null(),
        0,
        0,
        core::ptr::null(),
        0,
        0,
    );
    assert_eq!(
        opened,
        0,
        "open must accept the instantiating eligible-leaf guest (status {})",
        temen_status()
    );

    // f1 and the leaf f2 both return one value.
    let n_results = m.funcs[2].results.len();
    // Per-event ((program, function), window base, mapped): the child's event serves its own
    // window with its own committed extent; the root's serves the run window with the root's.
    let mut events: Vec<((u32, i32), usize, i64)> = Vec::new();
    loop {
        match temen_coop_run() {
            COOP_RUN_TIERUP => {
                assert!(events.len() < 50, "runaway tier-ups");
                events.push((
                    (temen_coop_module(), temen_coop_func()),
                    temen_coop_tierup_win_ptr() as usize,
                    temen_coop_mapped(),
                ));
                match service_coop_on_wasmi(n_results) {
                    Ok(res) => temen_coop_deliver(res.as_ptr(), res.len()),
                    Err(code) => temen_coop_deliver_trap(code),
                }
            }
            COOP_RUN_DONE => break,
            ev => panic!("unexpected pump event {ev} (status {})", temen_status()),
        }
    }
    // The child's event first (the root is parked on the join), then the root's own leaf
    // call — each served over ITS task's window (#1117's env routing, here over real emitted
    // wasm).
    let [(child_call, child_win, child_mapped), (root_call, root_win, root_mapped)] = events[..]
    else {
        panic!("expected the child's event then the root's, got {events:?}");
    };
    assert_eq!(
        (child_call, root_call),
        ((1, 0), (0, 2)),
        "each event's (program, function): its task's program's"
    );
    assert_eq!(
        root_win,
        temen_coop_win_ptr() as usize,
        "the root's event serves the run window"
    );
    assert_ne!(
        child_win, root_win,
        "the child's event serves its own window, not the run window"
    );
    assert_eq!(
        (child_mapped, root_mapped),
        (131072, 131072),
        "each event's mapped is its own window's committed extent"
    );

    assert_eq!(temen_status(), want.status, "status parity with the oracle");
    assert_eq!(
        temen_coop_value(),
        want.value,
        "value parity with the oracle (both markers landed in the right windows)"
    );
    // SAFETY: capture slots staged by the DONE arm; this thread is the only accessor
    // (FFI_LOCK).
    let got_out =
        unsafe { std::slice::from_raw_parts(temen_stdout_ptr(), temen_stdout_len()) }.to_vec();
    assert_eq!(got_out, want.stdout, "stdout parity with the oracle");
    temen_coop_close();
}

/// #2398 — a detached child's emitted `call.dyn` resolves in the child's own dispatch table, as its
/// interpreted one does, never in the root's. The root installs a unit `u(a, b) = a + 7` into its own
/// table and calls it through its slot with 5 (12). It spawns `"worker"`, a separate program, with
/// the slot in its args payload, and joins it. The worker's entry `call.dyn`s the slot with 5. The
/// worker holds no `Jit`, so its table holds only its own four functions, and the slot, masked as
/// every `call.dyn` index is, lands on one of them: f1, f2 or f3 (105, 205 or 305), or the entry,
/// whose signature traps. The worker is wholly emittable, so its entry runs emitted (#1414 ED-1),
/// `call.dyn` included. While a child read the pump's one mirror of the root's table, its emitted
/// call ran the root's unit there. A child runs a granted module now (#2219), whose emit dispatches
/// through a table of the module's own functions.
#[test]
fn a_childs_emitted_call_dyn_resolves_in_its_own_table() {
    let _g = instantiator_guard();
    let unit = temen_text::parse_module(
        "memory 17\nfunc (i64, i64) -> (i64) {\nblock 0 (va: i64, vb: i64) {\n  vk = i64.const 7\n  \
         vr = i64.add va vk\n  return vr\n  }\n}\n",
    )
    .expect("parse unit");
    temen_verify::verify_module(&unit).expect("verify unit");
    let blob = temen_encode::encode_module(&unit);
    let mut install = String::new();
    for (i, chunk) in blob.chunks(8).enumerate() {
        let mut word = [0u8; 8];
        word[..chunk.len()].copy_from_slice(chunk);
        let (addr, val) = (BLOB_BASE + i as i64 * 8, i64::from_le_bytes(word));
        install.push_str(&format!(
            "  vba{i} = i64.const {addr}\n  vbv{i} = i64.const {val}\n  i64.store vba{i} vbv{i}\n"
        ));
    }
    let root = temen_text::parse_module(&format!(
        r#"memory 17
import 0 "vm_jit_compile" (i64, i64) -> (i64)
data ro 40960 "instantiator"
data ro 40976 "budget"
data ro 40984 "worker"
data ro 40992 "jit"
func () -> (i64) {{
block 0 () {{
  vjp = i64.const 40992
  vjl = i64.const 3
  vjit = self.resolve vjp vjl
{install}  vblp = i64.const {BLOB_BASE}
  vbll = i64.const {blob_len}
  vcode = call.import 0 (vblp, vbll)
  vslot = call.cap 9 3 (i64) -> (i64) vjit (vcode)
  vx = i64.const 5
  vown = call 1 (vslot, vx)
  vsa = i64.const 35840
  i64.store vsa vslot
  vip = i64.const 40960
  vil = i64.const 12
  vinst = self.resolve vip vil
  vbp = i64.const 40976
  vbl = i64.const 6
  vb = self.resolve vbp vbl
  vwp = i64.const 40984
  vwl = i64.const 6
  vw = self.resolve vwp vwl
  vrec = i64.const 34816
  vw0 = i64.const -4294967296
  i64.store vrec vw0
  i32.store vrec vw offset=8
  i32.store vrec vb offset=12
  i64.store vrec vsa offset=32
  vpl = i64.const 8
  i64.store vrec vpl offset=40
  vw6 = i64.const 4294967295
  i64.store vrec vw6 offset=48
  vh = call.cap 6 0 (i64) -> (i32) vinst (vrec)
  vj_st, vj = call.cap 6 1 (i32) -> (i64, i64) vinst (vh)
  vz = i64.const 0
  vtr = i64.ne vj_st vz
  vtrw = i64.extend_i32_u vtr
  vm = i64.const 1000000
  vtrm = i64.mul vtrw vm
  vk = i64.const 1000
  vjk = i64.mul vj vk
  vs1 = i64.add vjk vown
  vsum = i64.add vs1 vtrm
  return vsum
  }}
}}
func (i64, i64) -> (i64) {{
block 0 (vs: i64, vx: i64) {{
  vs32 = i32.wrap_i64 vs
  vr = call.dyn (i64, i64) -> (i64) vs32 (vx, vx)
  return vr
  }}
}}
export 0 func "_start" 0
"#,
        blob_len = blob.len()
    ))
    .expect("parse");
    let worker_fn = |k: i64| {
        format!(
            "func (i64, i64) -> (i64) {{\nblock 0 (va: i64, vb: i64) {{\n  vk = i64.const {k}\n  \
             vr = i64.add va vk\n  return vr\n  }}\n}}\n"
        )
    };
    let worker = temen_text::parse_module(&format!(
        r#"memory 17
func (i64) -> (i64) {{
block 0 (v0: i64) {{
  vap = i64.const {args}
  vs = i64.load vap
  vs32 = i32.wrap_i64 vs
  vx = i64.const 5
  vr = call.dyn (i64, i64) -> (i64) vs32 (vx, vx)
  return vr
  }}
}}
{f1}{f2}{f3}"#,
        args = temen_ir::module_args_base(),
        f1 = worker_fn(100),
        f2 = worker_fn(200),
        f3 = worker_fn(300),
    ))
    .expect("parse");
    temen_verify::verify_module(&root).expect("verify");
    temen_verify::verify_module(&worker).expect("verify");
    let bytes = temen_encode::encode_module(&root);

    // Each run takes the staged program, so stage it before each.
    stage_child_program("worker", worker.clone());
    let want = onramp_exec_root(&root, b"");
    assert_eq!(want.status, STATUS_OK, "oracle status");
    assert_eq!(
        want.value % 1000,
        12,
        "oracle: the root's call runs its unit, u(5, 5) = 12"
    );
    let child = want.value / 1000;
    assert!(
        matches!(child, 105 | 205 | 305 | 1000),
        "oracle: the worker's call runs one of its own functions, or traps (1000), never the \
         root's unit: {child}"
    );

    stage_child_program("worker", worker);
    let opened = temen_coop_open(
        bytes.as_ptr(),
        bytes.len(),
        core::ptr::null(),
        0,
        0,
        core::ptr::null(),
        0,
        0,
    );
    assert_eq!(opened, 0, "open (status {})", temen_status());
    // The root's events run its emit over the shared table, which the driver mirrors with the
    // unit (B2); the worker's emit dispatches through a table of its own.
    let mut root_tier = CoopB2Driver::new();
    let mut calls = Vec::new();
    loop {
        match temen_coop_run() {
            COOP_RUN_TIERUP => {
                assert!(calls.len() < 50, "runaway tier-ups");
                calls.push((temen_coop_module(), temen_coop_func()));
                if temen_coop_module() == 0 {
                    root_tier.service_tierup(1);
                } else {
                    match service_coop_on_wasmi(1) {
                        Ok(res) => temen_coop_deliver(res.as_ptr(), res.len()),
                        Err(code) => temen_coop_deliver_trap(code),
                    }
                }
            }
            COOP_RUN_DONE => break,
            ev => panic!("unexpected pump event {ev} (status {})", temen_status()),
        }
    }
    // The worker is program 1: `temen-runtime` stores §22 JIT units in `JitState` rather than in
    // `CoopPump`'s program table, so compiling the root's unit does not occupy a program slot.
    calls.sort();
    assert_eq!(
        calls,
        vec![(0, 1), (1, 0)],
        "the root's call to its `call.dyn` helper and the worker's entry run emitted, (program, \
         function)"
    );
    assert_eq!(
        (temen_status(), temen_coop_value()),
        (want.status, want.value),
        "parity with the oracle: the worker's emitted `call.dyn` resolved in its own table"
    );
    temen_coop_close();
}

/// #2248 — a child that runs a module the run did not build tiers up through that module's own
/// emit. The root spawns `"worker"`, a separate program staged as a card's `//// child:` program
/// is, and joins it, then calls its own f1. The worker's f1 computes 5x + 1 where the root's
/// computes 3x + 7, so a region served from the wrong program's emit answers the wrong value.
#[test]
fn coop_tierup_serves_a_granted_module_through_its_own_emit() {
    let _g = instantiator_guard();
    let out_h = onramp_out_handle();
    let root = temen_text::parse_module(&format!(
        r#"memory 17
data ro 40960 "instantiator"
data ro 40976 "budget"
data ro 40984 "worker"
func () -> (i64) {{
block 0 () {{
  vip = i64.const 40960
  vil = i64.const 12
  vinst = self.resolve vip vil
  vbp = i64.const 40976
  vbl = i64.const 6
  vb = self.resolve vbp vbl
  vwp = i64.const 40984
  vwl = i64.const 6
  vw = self.resolve vwp vwl
  vrec = i64.const 34816
  vw0 = i64.const -4294967296
  i64.store vrec vw0
  i32.store vrec vw offset=8
  i32.store vrec vb offset=12
  vw6 = i64.const 4294967295
  i64.store vrec vw6 offset=48
  vh = call.cap 6 0 (i64) -> (i32) vinst (vrec)
  vj_st, vj = call.cap 6 1 (i32) -> (i64, i64) vinst (vh)
  v3 = i64.const 3
  vlocal = call 1 (v3)
  vk = i64.const 1000
  vjk = i64.mul vj vk
  vsum = i64.add vjk vlocal
  vsl = i64.const 35840
  i64.store vsl vsum
  vout = i32.const {out_h}
  vlen8 = i64.const 8
  vwr = call.cap 0 1 (i64, i64) -> (i64) vout (vsl, vlen8)
  return vsum
  }}
}}
func (i64) -> (i64) {{
block 0 (vx: i64) {{
  v3 = i64.const 3
  vm = i64.mul vx v3
  v7 = i64.const 7
  va = i64.add vm v7
  return va
  }}
}}
export 0 func "_start" 0
"#
    ))
    .expect("parse");
    let worker = temen_text::parse_module(
        r#"memory 17
func (i64) -> (i64) {
block 0 (v0: i64) {
  v5 = i64.const 5
  vr = call 1 (v5)
  return vr
  }
}
func (i64) -> (i64) {
block 0 (vx: i64) {
  v5 = i64.const 5
  vm = i64.mul vx v5
  v1 = i64.const 1
  va = i64.add vm v1
  return va
  }
}
"#,
    )
    .expect("parse");
    temen_verify::verify_module(&root).expect("verify");
    temen_verify::verify_module(&worker).expect("verify");
    let bytes = temen_encode::encode_module(&root);

    // Each run takes the staged program, so stage it before each.
    stage_child_program("worker", worker.clone());
    let want = onramp_exec_root(&root, b"");
    assert_eq!(
        (want.status, want.value),
        (STATUS_OK, 26 * 1000 + 16),
        "oracle: the worker's f1(5) = 26, the root's f1(3) = 16"
    );

    stage_child_program("worker", worker);
    let opened = temen_coop_open(
        bytes.as_ptr(),
        bytes.len(),
        core::ptr::null(),
        0,
        0,
        core::ptr::null(),
        0,
        0,
    );
    assert_eq!(opened, 0, "open (status {})", temen_status());
    let mut calls = Vec::new();
    loop {
        match temen_coop_run() {
            COOP_RUN_TIERUP => {
                assert!(calls.len() < 50, "runaway tier-ups");
                calls.push((temen_coop_module(), temen_coop_func()));
                match service_coop_on_wasmi(1) {
                    Ok(res) => temen_coop_deliver(res.as_ptr(), res.len()),
                    Err(code) => temen_coop_deliver_trap(code),
                }
            }
            COOP_RUN_DONE => break,
            ev => panic!("unexpected pump event {ev} (status {})", temen_status()),
        }
    }
    // The worker's entry first (the root is parked on the join), which runs its f1 call in emitted
    // code (#1414 ED-1), then the root's f1 call.
    assert_eq!(
        calls,
        vec![(1, 0), (0, 1)],
        "each tiers up in its own program, (program, function)"
    );
    assert_eq!(
        (temen_status(), temen_coop_value()),
        (want.status, want.value),
        "parity with the oracle: each region ran its own program's f1"
    );
    // SAFETY: capture slots staged by the DONE arm; this thread is the only accessor (FFI_LOCK).
    let got_out =
        unsafe { std::slice::from_raw_parts(temen_stdout_ptr(), temen_stdout_len()) }.to_vec();
    assert_eq!(got_out, want.stdout, "stdout parity with the oracle");
    temen_coop_close();
}

// ---- #744: a parent serves its child's calls on the coop tier -----------------------------------

/// The #744 guest (EXEC.md row 4) on the coop tier. `_start` resolves `"instantiator"`, `"budget"`
/// and `"child"`, spawns its child image (#2219: f1 is its `_child`) through the spawn record at 17408,
/// granting it an `"exec"` capability backed by its own impl export (`GRANT_SERVE_LIVE_TAG`), serves
/// one call with `svc.wait`, joins the child and returns `join*100 + served`. The child calls `exec.run(40, 2)`
/// through the helper f3, then the leaf f4 on the reply. The handler f2 answers `f4(a) + b`. f4,
/// `3x + 7`, tiers up twice: from the parent's handler and from the child. f3 is never emitted: its
/// live call parks the child, and only the pump can park a task. Result: f4(f4(40) + 2) * 100 + 1 =
/// 394 * 100 + 1 = 39401.
fn coop_serve_guest_text() -> String {
    let child = temen_ir::SpawnRec {
        grants_ptr: 16640,
        grants_n: 1,
        ..temen_ir::SpawnRec::default()
    };
    format!(
        r#"memory 17
data 16384 "instantiator"
data 16400 "budget"
data 16416 "exec"
data 16432 "child"
{rec}type 0 func (i64, i64) -> (i64)
type 1 interface {{ run: 0 }}
export 0 interface "exec" 1 {{ run: 2 }}
func () -> (i64) {{
block 0 () {{
  vp = i64.const 16384
  vl = i64.const 12
  vh = self.resolve vp vl
  vbp = i64.const 16400
  vbl = i64.const 6
  vb = self.resolve vbp vbl
  vba = i64.const {budget_at}
  i32.store vba vb
  vcp = i64.const 16432
  vcl = i64.const 5
  vc = self.resolve vcp vcl
  vma = i64.const {module_at}
  i32.store vma vc
  vg = i64.const 16640
  vgn = i32.const 16416
  i32.store vg vgn
  vgl = i32.const 4
  i32.store vg vgl offset=4
  vgh = i32.const {tag}
  i32.store vg vgh offset=8
  vrp = i64.const 17408
  vch = call.cap 6 0 (i64) -> (i32) vh (vrp)
  vz = i32.const 0
  vneg = i32.lt_s vch vz
  br_if vneg 2(vch) 1(vh, vch)
}}
block 1 (vh1: i32, vch1: i32) {{
  vz1 = i32.const 0
  vn = svc.wait vz1
  vj_st, vj = call.cap 6 1 (i32) -> (i64, i64) vh1 (vch1)
  vk = i64.const 100
  vt = i64.mul vj vk
  vs = i64.add vt vn
  return vs
}}
block 2 (verr: i32) {{
  ve = i64.extend_i32_s verr
  return ve
  }}
}}
func (i64) -> (i64) {{
block 0 (v0: i64) {{
  va = i64.const 40
  vr = call 3 (va)
  vx = call 4 (vr)
  return vx
  }}
}}
func (i64, i64) -> (i64) {{
block 0 (va: i64, vb: i64) {{
  vl = call 4 (va)
  vs = i64.add vl vb
  return vs
  }}
}}
func (i64) -> (i64) {{
block 0 (va: i64) {{
  vnp = i64.const 16416
  vl4 = i64.const 4
  vexec = self.resolve vnp vl4
  vb = i64.const 2
  vr = call.cap 268435456 0 (i64, i64) -> (i64) vexec (va, vb)
  return vr
  }}
}}
func (i64) -> (i64) {{
block 0 (vx: i64) {{
  v3 = i64.const 3
  vm = i64.mul vx v3
  v7 = i64.const 7
  vr = i64.add vm v7
  return vr
  }}
}}
export 0 func "_start" 0
export 1 func "_child" 1
"#,
        rec = rec::segment(17408, &child),
        budget_at = 17408 + temen_ir::SpawnRec::BUDGET_AT,
        module_at = 17408 + temen_ir::SpawnRec::MODULE_AT,
        tag = temen_ir::GRANT_SERVE_LIVE_TAG as i32,
    )
}

/// #744 — the coop tier serves a parent's children, natively, with tier-up on. Each of f4's two
/// regions runs on its task's window: the parent's from inside a serve dispatch, the child's after
/// its live call has been answered. The spawn, the `svc.wait` and the live call all run on the
/// pump, so the run completes with the oracle's result instead of trapping in a bounce.
#[test]
fn coop_tierup_serves_a_parents_children() {
    let _g = instantiator_guard();
    let m = temen_text::parse_module(&coop_serve_guest_text()).expect("parse");
    temen_verify::verify_module(&m).expect("verify");
    let bytes = temen_encode::encode_module(&m);
    let want = onramp_exec_root(&m, b"");
    assert_eq!(
        (want.status, want.value),
        (STATUS_OK, 39401),
        "oracle: the handler answered 129, the child returned 394, one call was served"
    );

    let opened = temen_coop_open(
        bytes.as_ptr(),
        bytes.len(),
        core::ptr::null(),
        0,
        0,
        core::ptr::null(),
        0,
        0,
    );
    assert_eq!(opened, 0, "open (status {})", temen_status());
    let mut events: Vec<usize> = Vec::new();
    loop {
        match temen_coop_run() {
            COOP_RUN_TIERUP => {
                assert!(events.len() < 50, "runaway tier-ups");
                assert_eq!(
                    temen_coop_func(),
                    4,
                    "only the leaf tiers up: the live call's helper stays on the interpreter"
                );
                events.push(temen_coop_tierup_win_ptr() as usize);
                match service_coop_on_wasmi(1) {
                    Ok(res) => temen_coop_deliver(res.as_ptr(), res.len()),
                    Err(code) => temen_coop_deliver_trap(code),
                }
            }
            COOP_RUN_DONE => break,
            ev => panic!("unexpected pump event {ev} (status {})", temen_status()),
        }
    }
    // The handler's region first (the child is parked on its call), then the child's.
    let [handler_win, child_win] = events[..] else {
        panic!("expected the handler's tier-up then the child's, got {events:?}");
    };
    assert_eq!(
        handler_win,
        temen_coop_win_ptr() as usize,
        "the handler runs on the parent's window"
    );
    assert_ne!(
        child_win, handler_win,
        "the child's region runs on its own window"
    );
    assert_eq!(
        (temen_status(), temen_coop_value()),
        (want.status, want.value),
        "parity with the oracle"
    );
    temen_coop_close();

    // The interpreted session serves too, pumped one fuel unit at a time.
    let opened = temen_coop_open(
        bytes.as_ptr(),
        bytes.len(),
        core::ptr::null(),
        0,
        0,
        core::ptr::null(),
        0,
        COOP_NO_REGIONS,
    );
    assert_eq!(
        opened,
        0,
        "open with no regions (status {})",
        temen_status()
    );
    let mut pauses = 0u32;
    loop {
        match temen_coop_run_for(1) {
            COOP_RUN_PAUSED => {
                pauses += 1;
                assert!(pauses < 100_000, "runaway slices");
            }
            COOP_RUN_DONE => break,
            ev => panic!("unexpected pump event {ev} (status {})", temen_status()),
        }
    }
    assert!(pauses > 0, "non-vacuity: the run was sliced");
    assert_eq!(
        (temen_status(), temen_coop_value()),
        (want.status, want.value),
        "parity with the oracle, sliced"
    );
    temen_coop_close();
}

// ---- #1151: a §14 child page-op traps in REAL emitted wasm over its own window --------------------

/// The §14 child page-op guest. f0 (root): resolve the granted `Instantiator` and `"budget"`, spawn
/// a child at f1 (`child`) detached through a spawn record, join it, return the join's status: how the
/// child ended, its trap's wire code if it trapped (#2066). f1 (child
/// entry `(inst, as)`): `unmap` `[16384, 32768)` of its own window through its starter AddressSpace
/// (or, with `protect`, make it read-only), then call the eligible leaf f2. f2 (leaf): load `[16384]`
/// — a page the child just unmapped — or store to it, read-only, so the **emitted** leaf's paged
/// per-access check must trap `MemoryFault` over the child's window, exactly as the interpreter oracle
/// does, through the real coop FFI over a confined child's own window (#1151, INVARIANTS #14 nesting +
/// code-origin axes).
fn coop_child_paged_guest_text(protect: bool) -> String {
    let (page_op, access) = if protect {
        (
            "  vro = i32.const 1\n  vu = call.cap 3 2 (i64, i64, i32) -> (i64) vasi (voff, vlen, vro)\n",
            "  i64.store vaddr vx\n  vld = i64.load vaddr\n",
        )
    } else {
        (
            "  vu = call.cap 3 1 (i64, i64) -> (i64) vasi (voff, vlen)\n",
            "  vld = i64.load vaddr\n",
        )
    };
    let name = b"instantiator";
    let mut w0 = [0u8; 8];
    w0.copy_from_slice(&name[0..8]);
    let mut w1 = [0u8; 8];
    w1[..4].copy_from_slice(&name[8..12]);
    let (w0, w1) = (i64::from_le_bytes(w0), i64::from_le_bytes(w1));
    format!(
        r#"memory 17
func () -> (i64) {{
block 0 () {{
  vw0 = i64.const {w0}
  va0 = i64.const 33792
  i64.store va0 vw0
  vw1 = i64.const {w1}
  va1 = i64.const 33800
  i64.store va1 vw1
  vnl = i64.const 12
  vh = self.resolve va0 vnl
{record}  vch = call.cap 6 0 (i64) -> (i32) vh (vrec)
  vj_st, vj = call.cap 6 1 (i32) -> (i64, i64) vh (vch)
  return vj_st
  }}
}}
func (i64, i64) -> (i64) {{
block 0 (vinst: i64, vas: i64) {{
  vasi = i32.wrap_i64 vas
  voff = i64.const 16384
  vlen = i64.const 16384
{page_op}  v5 = i64.const 5
  vr = call 2 (v5)
  return vr
  }}
}}
func (i64) -> (i64) {{
block 0 (vx: i64) {{
  vaddr = i64.const 16384
{access}  return vld
  }}
}}
export 0 func "_start" 0
export 1 func "_child" 1
"#,
        record = record_f1()
    )
}

#[test]
fn coop_tierup_child_paged_traps_over_its_own_window() {
    let _g = instantiator_guard();
    for protect in [false, true] {
        child_paged_traps_over_its_own_window(protect);
    }
}

/// [`coop_tierup_child_paged_traps_over_its_own_window`] for one page op.
fn child_paged_traps_over_its_own_window(protect: bool) {
    let m = temen_text::parse_module(&coop_child_paged_guest_text(protect)).expect("parse");
    temen_verify::verify_module(&m).expect("verify");
    let bytes = temen_encode::encode_module(&m);

    // Oracle: the plain bytecode path with the identical powerbox — the child unmaps part of
    // its window then loads it, or protects it then stores to it, so it traps `MemoryFault`, which
    // the root's join answers.
    let want = onramp_exec_root(&m, b"");
    assert_eq!(
        (want.status, want.value),
        (STATUS_OK, temen_ir::trap_code::MEMORY_FAULT),
        "oracle (protect={protect}): the child's access to its own page traps"
    );

    let opened = temen_coop_open(
        bytes.as_ptr(),
        bytes.len(),
        core::ptr::null(),
        0,
        0,
        core::ptr::null(),
        0,
        0,
    );
    assert_eq!(
        opened,
        0,
        "open must accept the page-op child guest paged (status {})",
        temen_status()
    );

    // f1 and the leaf f2 both return one value.
    let n_results = m.funcs[2].results.len();
    let mut calls = Vec::new();
    loop {
        match temen_coop_run() {
            COOP_RUN_TIERUP => {
                assert!(calls.len() < 50, "runaway tier-ups");
                assert_ne!(temen_coop_paged(), 0, "the child's code is paged");
                calls.push((temen_coop_module(), temen_coop_func()));
                // The child's code runs paged over its window; its access to the page must
                // trap, so `service_coop_on_wasmi` returns the emitted `MemoryFault`'s code.
                match service_coop_on_wasmi(n_results) {
                    Ok(res) => temen_coop_deliver(res.as_ptr(), res.len()),
                    Err(code) => temen_coop_deliver_trap(code),
                }
            }
            COOP_RUN_DONE | COOP_RUN_TRAP => break,
            ev => panic!("unexpected pump event {ev} (status {})", temen_status()),
        }
    }

    // Non-vacuity: the child's paged code tiered up (and trapped) in emitted wasm, in its own
    // program's emit, at its entry (#1414 ED-1): the image's bootstrap f0, whose code bounces to the
    // `unmap` and calls the leaf in emitted code.
    assert_eq!(
        calls,
        vec![(1, 0)],
        "the child tiers up once, (program, function)"
    );
    // #1822: the child's trap is the oracle's — the emitted leaf's `env.trap(MEMORY_FAULT)` code
    // reaches the root's join, where it used to be delivered as `Unreachable`.
    assert_eq!(
        (temen_status(), temen_coop_value()),
        (want.status, want.value),
        "trap-kind parity with the interpreter oracle over the child's window (protect={protect})"
    );
    temen_coop_close();
}

/// A §14 child grows its own window past its declared size, and its emitted leaf uses the grown
/// page as the interpreter does. The root (`memory 18`, so the on-ramp's `"budget"` holds 256 KiB)
/// spawns `"worker"` (`memory 17`), whose window spends half of it and leaves the rest for growth.
/// The worker's entry `vm_map`s `[128 KiB, 144 KiB)` through its starter AddressSpace and calls its
/// leaf, which stores 5 there and loads it back on the emitted tier. The root passes the join's status plus the
/// worker's value to its own leaf, which adds 100: 105, where a refused map or a stale page state
/// would trap the worker (108).
#[test]
fn coop_tierup_child_grows_its_own_window() {
    let _g = instantiator_guard();
    let root = temen_text::parse_module(
        r#"memory 18
data ro 40960 "instantiator"
data ro 40976 "budget"
data ro 40984 "worker"
func () -> (i64) {
block 0 () {
  vip = i64.const 40960
  vil = i64.const 12
  vinst = self.resolve vip vil
  vbp = i64.const 40976
  vbl = i64.const 6
  vb = self.resolve vbp vbl
  vwp = i64.const 40984
  vwl = i64.const 6
  vw = self.resolve vwp vwl
  vrec = i64.const 34816
  vw0 = i64.const -4294967296
  i64.store vrec vw0
  i32.store vrec vw offset=8
  i32.store vrec vb offset=12
  vw6 = i64.const 4294967295
  i64.store vrec vw6 offset=48
  vh = call.cap 6 0 (i64) -> (i32) vinst (vrec)
  vj_st, vj = call.cap 6 1 (i32) -> (i64, i64) vinst (vh)
  vsum = i64.add vj_st vj
  vr = call 1 (vsum)
  return vr
  }
}
func (i64) -> (i64) {
block 0 (vx: i64) {
  v100 = i64.const 100
  va = i64.add vx v100
  return va
  }
}
export 0 func "_start" 0
"#,
    )
    .expect("parse");
    let worker = temen_text::parse_module(
        r#"memory 17
func (i64, i64) -> (i64) {
block 0 (vinst: i64, vas: i64) {
  vasi = i32.wrap_i64 vas
  voff = i64.const 131072
  vlen = i64.const 16384
  vrw = i32.const 3
  vu = call.cap 3 0 (i64, i64, i32) -> (i64) vasi (voff, vlen, vrw)
  v5 = i64.const 5
  vr = call 1 (v5)
  return vr
  }
}
func (i64) -> (i64) {
block 0 (vx: i64) {
  vaddr = i64.const 131080
  i64.store vaddr vx
  vld = i64.load vaddr
  return vld
  }
}
"#,
    )
    .expect("parse");
    temen_verify::verify_module(&root).expect("verify");
    temen_verify::verify_module(&worker).expect("verify");
    let bytes = temen_encode::encode_module(&root);

    // Each run takes the staged program, so stage it before each.
    stage_child_program("worker", worker.clone());
    let want = onramp_exec_root(&root, b"");
    assert_eq!(
        (want.status, want.value),
        (STATUS_OK, 105),
        "oracle: the worker reads back the 5 it stored in its grown page"
    );

    stage_child_program("worker", worker);
    let opened = temen_coop_open(
        bytes.as_ptr(),
        bytes.len(),
        core::ptr::null(),
        0,
        0,
        core::ptr::null(),
        0,
        0,
    );
    assert_eq!(opened, 0, "open (status {})", temen_status());
    let mut calls = Vec::new();
    loop {
        match temen_coop_run() {
            COOP_RUN_TIERUP => {
                assert!(calls.len() < 50, "runaway tier-ups");
                assert_ne!(temen_coop_paged(), 0, "the worker's code is paged");
                calls.push((temen_coop_module(), temen_coop_func()));
                match service_coop_on_wasmi(1) {
                    Ok(res) => temen_coop_deliver(res.as_ptr(), res.len()),
                    Err(code) => temen_coop_deliver_trap(code),
                }
            }
            COOP_RUN_DONE | COOP_RUN_TRAP => break,
            ev => panic!("unexpected pump event {ev} (status {})", temen_status()),
        }
    }
    // The worker is program 1. Its entry maps the page, interpreted, and its leaf tiers up over
    // the window the map grew, with the page state the map left. Then the root's own leaf.
    assert_eq!(
        calls,
        vec![(1, 1), (0, 1)],
        "the worker's leaf, then the root's, (program, function)"
    );
    assert_eq!(
        (temen_status(), temen_coop_value()),
        (want.status, want.value),
        "parity with the interpreter oracle over the worker's grown window"
    );
    temen_coop_close();
}

/// #2516 — a page-checked child whose parent pre-maps a region into its window reads the region as
/// the interpreter does. The root mints a 64 KiB region and spawns `"worker"` with it pre-mapped at
/// 65536 of the worker's window. The worker `protect`s a page of its own, which makes its code
/// page-checked, and its leaf stores 5 into the region and loads it back. Emitted code cannot reach
/// a region's bytes (its page-state table marks them unmapped), so the leaf declines and runs
/// interpreted. The root's leaf adds 100 to the join's status × 1000 plus the worker's value: 105,
/// where an emitted leaf traps on the region page (8100).
#[test]
fn coop_tierup_premapped_child_reads_its_region_interpreted() {
    let _g = instantiator_guard();
    let (_, mem_h) = onramp_out_mem_handles();
    let root = temen_text::parse_module(&format!(
        r#"memory 18
data ro 40960 "instantiator"
data ro 40976 "budget"
data ro 40984 "worker"
func () -> (i64) {{
block 0 () {{
  vip = i64.const 40960
  vil = i64.const 12
  vinst = self.resolve vip vil
  vbp = i64.const 40976
  vbl = i64.const 6
  vb = self.resolve vbp vbl
  vwp = i64.const 40984
  vwl = i64.const 6
  vw = self.resolve vwp vwl
  vas = i32.const {mem_h}
  vrlen = i64.const 65536
  vrh64 = call.cap 3 4 (i64) -> (i64) vas (vrlen)
  vrh = i32.wrap_i64 vrh64
  vrec = i64.const 34816
  vw0 = i64.const -4294967296
  i64.store vrec vw0
  i32.store vrec vw offset=8
  i32.store vrec vb offset=12
  i32.store vrec vrh offset=48
  vco = i64.const 65536
  i64.store vrec vco offset=56
  vh = call.cap 6 0 (i64) -> (i32) vinst (vrec)
  vj_st, vj = call.cap 6 1 (i32) -> (i64, i64) vinst (vh)
  vk = i64.const 1000
  vstk = i64.mul vj_st vk
  vsum = i64.add vstk vj
  vr = call 1 (vsum)
  return vr
  }}
}}
func (i64) -> (i64) {{
block 0 (vx: i64) {{
  v100 = i64.const 100
  va = i64.add vx v100
  return va
  }}
}}
export 0 func "_start" 0
"#
    ))
    .expect("parse");
    let worker = temen_text::parse_module(
        r#"memory 17
func (i64, i64) -> (i64) {
block 0 (vinst: i64, vas: i64) {
  vasi = i32.wrap_i64 vas
  voff = i64.const 16384
  vlen = i64.const 16384
  vrw = i32.const 3
  vu = call.cap 3 2 (i64, i64, i32) -> (i64) vasi (voff, vlen, vrw)
  v5 = i64.const 5
  vr = call 1 (v5)
  return vr
  }
}
func (i64) -> (i64) {
block 0 (vx: i64) {
  vaddr = i64.const 65544
  i64.store vaddr vx
  vld = i64.load vaddr
  return vld
  }
}
"#,
    )
    .expect("parse");
    temen_verify::verify_module(&root).expect("verify");
    temen_verify::verify_module(&worker).expect("verify");
    let bytes = temen_encode::encode_module(&root);

    // Each run takes the staged program, so stage it before each.
    stage_child_program("worker", worker.clone());
    let want = onramp_exec_root(&root, b"");
    assert_eq!(
        (want.status, want.value),
        (STATUS_OK, 105),
        "oracle: the worker reads back the 5 it stored in the region"
    );

    stage_child_program("worker", worker);
    let opened = temen_coop_open(
        bytes.as_ptr(),
        bytes.len(),
        core::ptr::null(),
        0,
        0,
        core::ptr::null(),
        0,
        0,
    );
    assert_eq!(opened, 0, "open (status {})", temen_status());
    let mut calls = Vec::new();
    loop {
        match temen_coop_run() {
            COOP_RUN_TIERUP => {
                assert!(calls.len() < 50, "runaway tier-ups");
                calls.push((temen_coop_module(), temen_coop_func()));
                match service_coop_on_wasmi(1) {
                    Ok(res) => temen_coop_deliver(res.as_ptr(), res.len()),
                    Err(code) => temen_coop_deliver_trap(code),
                }
            }
            COOP_RUN_DONE | COOP_RUN_TRAP => break,
            ev => panic!("unexpected pump event {ev} (status {})", temen_status()),
        }
    }
    // The worker is program 1: its leaf declines over the window holding the region, and only the
    // root's leaf tiers up.
    assert_eq!(
        calls,
        vec![(0, 1)],
        "the root's leaf alone, (program, function)"
    );
    assert_eq!(
        (temen_status(), temen_coop_value()),
        (want.status, want.value),
        "parity with the interpreter oracle over the worker's pre-mapped region"
    );
    temen_coop_close();
}

// ============================================================================================
// #816 item 4: the **warm-coop** tier — a warm session evaluates on the cooperative tier-up
// drive, including a page-managing eval (the QuickJS shape: the warmup `vm_map`-grows the heap
// AND `protect`s rodata). `temen_warm_coop_open` outlines and compiles the module once, and each
// Run's `temen_warm_coop_prepare` restores the warm image + re-establishes the captured page map +
// arms `eval_run` on the coop scheduler, after which the standard event pump (this harness's
// `CoopB2Driver`, wasmi playing `driveCoopTierupRun`) runs `eval_run` whole as a leaf (#1414
// S4-3c) or services its eligible leaves on emitted wasm.
// ============================================================================================

/// The page-managing two-phase guest (the QuickJS shape in miniature). `warmup(sp)`: plant a
/// rodata constant at 24584 then `protect` its page `[24 KiB, 28 KiB)` read-only, `vm_map`-grow
/// `[64 KiB, 80 KiB)` and plant a marker at 65552, and advance the on-ramp brk so the image
/// capture covers the growth. `eval_run(sp)`: read the marker (grown page) + the rodata constant
/// (`Ro` page) + the scratch at 65560 (fresh-per-Run: must be 0), call the eligible leaf f2 with
/// 3, dirty the scratch, stage the sum at `SLOT` and stream it to stdout, return the sum.
/// (The rodata page, brk word, and `SLOT` all clear the #1094 unconditional NULL guard `[0, 16 KiB)`.)
/// Sum = 424242 + 777 + 0 + f(3)=16 = 425035.
fn warm_coop_guest_text() -> String {
    let (out_h, mem_h) = onramp_out_mem_handles();
    // The on-ramp brk word sits one guard up on the #1094 marked layout — where the warm host
    // reads/seeds it (`warm_read_brk`: `scratch + POWERBOX_HEAP_BRK`, scratch = the module guard base).
    let brk = temen_ir::POWERBOX_NULL_GUARD + temen_ir::POWERBOX_HEAP_BRK;
    format!(
        r#"memory 16
func (i64) -> (i64) {{
block 0 (vsp: i64) {{
  vroaddr = i64.const 24584
  vroval = i64.const 777
  i64.store vroaddr vroval
  vas = i32.const {mem_h}
  vrooff = i64.const 24576
  vrolen = i64.const 4096
  vro = i32.const 1
  vp = call.cap 3 2 (i64, i64, i32) -> (i64) vas (vrooff, vrolen, vro)
  voff = i64.const 65536
  vlen = i64.const 16384
  vrw = i32.const 3
  vm = call.cap 3 0 (i64, i64, i32) -> (i64) vas (voff, vlen, vrw)
  vmaddr = i64.const 65552
  vmark = i64.const 424242
  i64.store vmaddr vmark
  vbrkaddr = i64.const {brk}
  vbrk = i64.const 81920
  i64.store vbrkaddr vbrk
  vr = i64.add vp vm
  return vr
  }}
}}
func (i64) -> (i64) {{
block 0 (vsp: i64) {{
  vmaddr = i64.const 65552
  vmark = i64.load vmaddr
  vroaddr = i64.const 24584
  vroval = i64.load vroaddr
  vsaddr = i64.const 65560
  vs = i64.load vsaddr
  v3 = i64.const 3
  vleaf = call 2 (v3)
  vseven = i64.const 7
  i64.store vsaddr vseven
  vs1 = i64.add vmark vroval
  vs2 = i64.add vs1 vs
  vsum = i64.add vs2 vleaf
  vsl = i64.const {SLOT}
  i64.store vsl vsum
  vout = i32.const {out_h}
  vlen8 = i64.const 8
  vw = call.cap 0 1 (i64, i64) -> (i64) vout (vsl, vlen8)
  return vsum
  }}
}}
func (i64) -> (i64) {{
block 0 (vx: i64) {{
  v3 = i64.const 3
  vm = i64.mul vx v3
  v7 = i64.const 7
  va = i64.add vm v7
  return va
  }}
}}
export 0 func "warmup" 0
export 1 func "eval_run" 1
"#
    )
}

/// #1312 — a **warm** guest whose eval `vm_map`s past the 64 MiB warm window (`WARM_MAPPED_LOG2`).
/// `warmup` seeds nothing unusual; `eval_run` grows a page at the window's end, stores a marker
/// through it, reads it back and streams it. This is the JACL playground's shape: a compiler-guest
/// whose heap outgrows the warm image's window while compiling.
fn warm_grow_guest_text(mem_h: i32, out_h: i32) -> String {
    const WARM_WIN: u64 = 1 << 26; // WARM_MAPPED_LOG2 — the session's opening window
    const PROBE: u64 = WARM_WIN + 16;
    // The on-ramp brk word sits one guard up on the #1094 marked layout (see `warm_coop_guest_text`).
    let brk = temen_ir::POWERBOX_NULL_GUARD + temen_ir::POWERBOX_HEAP_BRK;
    // A `readonly` segment arms the **paged** coop tier — the mode every real on-ramp card runs in
    // (they all lay `.rodata` out this way, and the JACL compiler-guest reports `PAGED=true`).
    //
    // Paged mode is also what keeps the leaf tiering up *in this test*, for a reason particular to
    // the guest below rather than to warm sessions: a warm module is **not** re-declared to the
    // session window (#816 — the heap `vm_map`-grows into `[declared, backing)` instead), so `mapped`
    // here is `1 << 16`, and mapping at `WARM_MAPPED_LOG2` leaves a hole between the two. That is a
    // **sparse** map, which the #717 one-bound `scalar_extent` cannot represent, so a non-paged run
    // would decline the tier-up and interpret the leaf — the documented fail-closed behavior
    // `tierup_grow_window.rs::sparse_map_declines_tierup_and_stays_correct` pins. The paged tier's
    // per-access page check carries it instead.
    //
    // A real allocator is not sparse: the synthesized `__temen_malloc` bases its heap at
    // `1 << declared_log2` — exactly `mapped` — and grows contiguously upward, so it stays
    // one-bound representable and tiers up non-paged too. Verified directly: the same guest with the
    // rodata dropped and the map moved to `65536` reports `tierups=1`.
    format!(
        r#"memory 16
data ro 24576 "temen-warm-grow-rodata!!"
func (i64) -> (i64) {{
block 0 (vsp: i64) {{
  vbrkaddr = i64.const {brk}
  vbrk = i64.const 40960
  i64.store vbrkaddr vbrk
  vz = i64.const 0
  return vz
  }}
}}
func (i64) -> (i64) {{
block 0 (vsp: i64) {{
  vas = i32.const {mem_h}
  voff = i64.const {WARM_WIN}
  vlen = i64.const 16384
  vrw = i32.const 3
  vm = call.cap 3 0 (i64, i64, i32) -> (i64) vas (voff, vlen, vrw)
  vprobe = i64.const {PROBE}
  vmark = i64.const 424242
  i64.store vprobe vmark
  vld = i64.load vprobe
  v3 = i64.const 3
  vleaf = call 2 (v3)
  vsum = i64.add vld vleaf
  vsl = i64.const {SLOT}
  i64.store vsl vsum
  vout = i32.const {out_h}
  vlen8 = i64.const 8
  vw = call.cap 0 1 (i64, i64) -> (i64) vout (vsl, vlen8)
  return vsum
  }}
}}
func (i64) -> (i64) {{
block 0 (vx: i64) {{
  v3 = i64.const 3
  vm = i64.mul vx v3
  v7 = i64.const 7
  va = i64.add vm v7
  return va
  }}
}}
export 0 func "warmup" 0
export 1 func "eval_run" 1
"#
    )
}

/// #1312 on the **warm** tier — the path the JACL playground runs, and the one whose fixed-arena
/// `malloc` shim exists to dodge this gap. The warm session's window opens at 64 MiB and the eval
/// maps past it: before the growable backing that map was `-EINVAL` (the reservation was clamped to
/// the window), the store through it faulted, and the eval trapped. Both warm tiers — the plain
/// interpreter eval and the coop tier-up eval — must now agree with each other and grow the window.
#[test]
fn warm_eval_grows_past_the_warm_window_on_both_tiers() {
    let _g = ffi_guard();

    let (out_h, mem_h) = onramp_out_mem_handles();
    let m = temen_text::parse_module(&warm_grow_guest_text(mem_h, out_h)).expect("parse");
    temen_verify::verify_module(&m).expect("verify");
    let bytes = temen_encode::encode_module(&m);

    let live = temen_warm_open(bytes.as_ptr(), bytes.len());
    assert!(live > 0, "warm open (status {})", temen_status());

    // The interpreter warm eval is the oracle here: it grows the window and reads its marker back.
    let want = temen_warm_eval(core::ptr::null(), 0);
    assert_eq!(temen_status(), STATUS_OK, "interp warm eval status");
    assert_eq!(
        want,
        424242 + 16,
        "marker through the grown page, plus the leaf"
    );
    // SAFETY: capture slots staged by the eval; sole accessor (FFI_LOCK).
    let want_out =
        unsafe { std::slice::from_raw_parts(temen_stdout_ptr(), temen_stdout_len()) }.to_vec();

    assert_eq!(
        temen_warm_coop_open(0, COOP_LEAF_OFF),
        0,
        "warm-coop open (status {})",
        temen_status()
    );
    // Two rounds: the second proves the restore still works over a window a prior eval grew (the
    // image is copied back and `[image, dirty_end)` re-zeroed across the larger backing).
    for round in 0..2 {
        assert_eq!(
            temen_warm_coop_prepare(core::ptr::null(), 0),
            0,
            "warm-coop prepare (round {round}, status {})",
            temen_status()
        );
        let win_before = temen_coop_win_len();
        let (_d, tierups) = drive_coop_b2_session_allow_trap(&m);
        assert_eq!(
            temen_status(),
            STATUS_OK,
            "warm-coop status (round {round}) — a trap here is the #1312 symptom"
        );
        assert_eq!(
            temen_coop_value(),
            want,
            "warm-coop value parity with the interpreter warm eval (round {round})"
        );
        assert!(tierups >= 1, "the leaf must tier up (round {round})");
        // SAFETY: capture slots staged by the DONE arm; sole accessor (FFI_LOCK).
        let out =
            unsafe { std::slice::from_raw_parts(temen_stdout_ptr(), temen_stdout_len()) }.to_vec();
        assert_eq!(out, want_out, "warm-coop stdout parity (round {round})");
        assert!(
            temen_coop_win_len() >= win_before,
            "the window never shrinks (round {round})"
        );
    }
    assert!(
        temen_coop_win_len() > (1usize << 26),
        "the eval grew the session window past its 64 MiB opening size, got {}",
        temen_coop_win_len()
    );

    // The interpreter warm path still agrees after the coop Runs — the grown window is shared state
    // the coop tier must leave restorable.
    let again = temen_warm_eval(core::ptr::null(), 0);
    assert_eq!(temen_status(), STATUS_OK, "post-coop interp eval status");
    assert_eq!(again, want, "post-coop interp eval parity");
    temen_warm_close();
}

/// #816 item 4 — the warm-coop differential: value/stdout parity with the interpreter warm path
/// across repeated Runs, a non-vacuous leaf tier-up per Run, the paged coop tier armed (the guest
/// both grows and protects), and fresh-per-Run isolation (the scratch an eval dirties never leaks
/// into the next — in the grown page, exactly the state the restored page map governs).
#[test]
fn warm_coop_evals_a_page_managing_guest_with_leaf_tierup() {
    let _g = ffi_guard();
    let m = temen_text::parse_module(&warm_coop_guest_text()).expect("parse");
    temen_verify::verify_module(&m).expect("verify");
    let bytes = temen_encode::encode_module(&m);

    let live = temen_warm_open(bytes.as_ptr(), bytes.len());
    assert!(
        live > 0,
        "warm open must succeed for the page-managing guest (status {})",
        temen_status()
    );

    // Oracle: the interpreter warm path (marker + rodata + fresh scratch + leaf = 425035).
    let v_interp = temen_warm_eval(core::ptr::null(), 0);
    assert_eq!(temen_status(), STATUS_OK, "interp warm eval status");
    assert_eq!(v_interp, 425035, "interp warm eval value");
    // SAFETY: capture slots staged by the eval; this thread is the only accessor (FFI_LOCK).
    let out_interp =
        unsafe { std::slice::from_raw_parts(temen_stdout_ptr(), temen_stdout_len()) }.to_vec();
    assert_eq!(out_interp, 425035i64.to_le_bytes(), "interp warm stdout");

    // Arm the warm-coop tier (idempotent: the second call reuses the cached emit).
    assert_eq!(
        temen_warm_coop_open(0, COOP_LEAF_OFF),
        0,
        "warm-coop open (status {})",
        temen_status()
    );
    assert_eq!(
        temen_warm_coop_open(0, COOP_LEAF_OFF),
        0,
        "idempotent re-open"
    );

    // Two coop Runs: parity + tier-up + isolation (round 2 must see the same fresh state).
    for round in 0..2 {
        assert_eq!(
            temen_warm_coop_prepare(core::ptr::null(), 0),
            0,
            "warm-coop prepare (round {round}, status {})",
            temen_status()
        );
        assert_ne!(
            temen_coop_paged(),
            0,
            "the grow+protect guest arms the PAGED coop tier (round {round})"
        );
        let (_d, tierups, invokes) = drive_coop_b2_session(&m);
        assert_eq!(invokes, 0, "no §22 units in this guest");
        assert_eq!(
            temen_status(),
            STATUS_OK,
            "warm-coop run status (round {round})"
        );
        assert_eq!(
            temen_coop_value(),
            v_interp,
            "warm-coop value parity with the interpreter warm path (round {round})"
        );
        assert!(
            tierups >= 1,
            "the eligible leaf must tier up (round {round})"
        );
        // SAFETY: capture slots staged by the DONE arm; sole accessor (FFI_LOCK).
        let out =
            unsafe { std::slice::from_raw_parts(temen_stdout_ptr(), temen_stdout_len()) }.to_vec();
        assert_eq!(out, out_interp, "warm-coop stdout parity (round {round})");
    }

    // The interpreter warm path still evaluates identically after the coop Runs — the session's
    // image/prots are shared state the coop tier must not perturb.
    let v_again = temen_warm_eval(core::ptr::null(), 0);
    assert_eq!(temen_status(), STATUS_OK, "post-coop interp eval status");
    assert_eq!(v_again, v_interp, "post-coop interp eval parity");

    // `temen_warm_close` tears down the session AND the armed warm-coop run (its window borrows
    // the session buffer); a subsequent prepare must refuse cleanly.
    temen_warm_close();
    assert_ne!(
        temen_warm_coop_prepare(core::ptr::null(), 0),
        0,
        "prepare after close must refuse"
    );
}

/// **A warm eval runs whole as a leaf** (#1414 S4-3c): with the root offered, the warm-coop open
/// takes `eval_run` whole. The page-managing guest's eval cannot park, so the emitter takes it,
/// page-checked over the rodata its warmup protected, and no region emit is made. Each Run restores
/// the image and runs the eval emitted from its entry: one tier-up, the interpreter warm path's value
/// and stdout, and the same fresh state on the second Run.
#[test]
fn warm_coop_runs_eval_run_whole_as_a_root_leaf() {
    let _g = ffi_guard();
    let m = temen_text::parse_module(&warm_coop_guest_text()).expect("parse");
    temen_verify::verify_module(&m).expect("verify");
    let bytes = temen_encode::encode_module(&m);
    assert!(
        temen_warm_open(bytes.as_ptr(), bytes.len()) > 0,
        "warm open (status {})",
        temen_status()
    );
    let v_interp = temen_warm_eval(core::ptr::null(), 0);
    assert_eq!(
        (temen_status(), v_interp),
        (STATUS_OK, 425035),
        "interp warm eval"
    );
    // SAFETY: capture slots staged by the eval; this thread is the only accessor (FFI_LOCK).
    let out_interp =
        unsafe { std::slice::from_raw_parts(temen_stdout_ptr(), temen_stdout_len()) }.to_vec();

    assert_eq!(temen_warm_coop_open(0, COOP_LEAF_ROOT), 0, "warm-coop open");
    for round in 0..2 {
        assert_eq!(
            temen_warm_coop_prepare(core::ptr::null(), 0),
            0,
            "warm-coop prepare (round {round}, status {})",
            temen_status()
        );
        assert!(
            temen_coop_program_wasm_len(0) > 0 && temen_coop_wasm_len() == 0,
            "eval_run runs whole as a leaf, with no region emit (round {round})"
        );
        let (run, _) = pump(&[], None, &mut |cap, _| panic!("no cap is declared: {cap}"));
        assert_eq!(
            (run.status, run.value, run.tierups),
            (STATUS_OK, v_interp, 1),
            "round {round}"
        );
        assert_eq!(run.stdout, out_interp, "stdout (round {round})");
    }
    assert_eq!(
        temen_warm_eval(core::ptr::null(), 0),
        v_interp,
        "the interpreter warm path after the leaf Runs"
    );
    temen_warm_close();
}

/// **A warm leaf traps a store to the rodata its warmup protected** (#2302, #1414 S4-3c): each Run
/// re-establishes the warm image's `Ro` page, the interpreter warm path traps the store, and the
/// leaf, page-checked over that page, ends the run with the same `MemoryFault`. The single-shot
/// warm emit this replaced ran `eval_run` mask-only, past the store.
#[test]
fn warm_root_leaf_traps_a_store_to_protected_rodata() {
    let _g = ffi_guard();
    let (_, mem_h) = onramp_out_mem_handles();
    let src = format!(
        r#"memory 16
func (i64) -> (i64) {{
block 0 (vsp: i64) {{
  va = i64.const 24584
  vv = i64.const 777
  i64.store va vv
  vas = i32.const {mem_h}
  voff = i64.const 24576
  vlen = i64.const 4096
  vro = i32.const 1
  vp = call.cap 3 2 (i64, i64, i32) -> (i64) vas (voff, vlen, vro)
  return vp
  }}
}}
func (i64) -> (i64) {{
block 0 (vsp: i64) {{
  va = i64.const 24584
  vb = i64.const 106
  i64.store va vb
  vx = i64.load va
  return vx
  }}
}}
export 0 func "warmup" 0
export 1 func "eval_run" 1
"#
    );
    let m = temen_text::parse_module(&src).expect("parse");
    temen_verify::verify_module(&m).expect("verify");
    let bytes = temen_encode::encode_module(&m);
    assert!(
        temen_warm_open(bytes.as_ptr(), bytes.len()) > 0,
        "warm open (status {})",
        temen_status()
    );
    temen_warm_eval(core::ptr::null(), 0);
    assert_eq!(
        temen_status(),
        STATUS_TRAP,
        "the interpreter warm path traps"
    );
    assert_eq!(temen_warm_coop_open(0, COOP_LEAF_ROOT), 0, "warm-coop open");
    assert_eq!(temen_warm_coop_prepare(core::ptr::null(), 0), 0, "prepare");
    assert!(
        temen_coop_program_wasm_len(0) > 0,
        "eval_run runs whole as a leaf"
    );
    let (run, _) = pump(&[], None, &mut |cap, _| panic!("no cap is declared: {cap}"));
    assert_eq!((run.status, run.tierups), (STATUS_TRAP, 1));
    // SAFETY: the end-of-run trap-name slot, read before anything else runs.
    let trap = unsafe { std::slice::from_raw_parts(temen_trap_ptr(), temen_trap_len()) };
    assert_eq!(std::str::from_utf8(trap).unwrap(), "MemoryFault");
    temen_warm_close();
}

// ---- #1334: a `compile_linked` unit invoked mid-run on the cooperative tier ---------------------
//
// A `compile_linked` unit (the JACL macro-staging shape: `vm_jit_compile_linked` against a symbol table
// binding its `call.sym` imports to program-function slots, then `vm_jit_invoke2`) has no wasm at compile
// time, but the pump re-emits it on demand (`Host::jit_unit_wasm_or_emit`, #1301) in B2 shape and
// surfaces it as a JIT_INVOKE whose `call.dyn` dispatches through the shared table — natively to an
// emitted program `f{i}`, or through a bounce shim to an interpreter-resident one. On a **paged** run
// (a rodata guest — every real on-ramp card) the session used to refresh its page-state table only at
// a TIERUP, so an emitted callee's page check read a stale or empty table, faulted, and declined the
// whole run to the interpreter. Pinned here over all four (callee tier × paged) shapes.

const LINK_SYMTAB_BASE: i64 = BLOB_BASE + 2048;
const LINK_PROBE: i64 = 21;

/// Store `bytes` into the guest window at `base` as i64 words (text-form seeding, as
/// [`coop_jit_guest_text`]). `prefix` keeps the value names unique per call site.
fn word_stores(prefix: &str, base: i64, bytes: &[u8]) -> String {
    let mut s = String::new();
    for (i, chunk) in bytes.chunks(8).enumerate() {
        let mut word = [0u8; 8];
        word[..chunk.len()].copy_from_slice(chunk);
        let val = i64::from_le_bytes(word);
        let addr = base + (i as i64) * 8;
        s.push_str(&format!(
            "  {prefix}a{i} = i64.const {addr}\n  {prefix}v{i} = i64.const {val}\n  i64.store {prefix}a{i} {prefix}v{i}\n"
        ));
    }
    s
}

/// A unit with an **unresolved** import `F` (`unit(x) = F(x) + UNIT_K`) — the `.so` the guest links
/// against its own function table. Declares the guest's memory (the Jit memory-match precondition).
fn linked_unit_blob() -> Vec<u8> {
    let src = format!(
        r#"memory 17
func (i64) -> (i64) {{
block 0 (v0: i64) {{
  v1 = i32.const 0
  v2 = call.sym "F" (i64) -> (i64) v1 (v0)
  vk = i64.const {UNIT_K}
  v3 = i64.add v2 vk
  return v3
  }}
}}
"#
    );
    temen_encode::encode_module(&temen_text::parse_module(&src).expect("unit parse"))
}

/// The threaded `vm_jit_compile_linked` + `vm_jit_invoke2` guest: `_start` spawns a worker, stages
/// the unit and a symbol table binding `"F"` to **slot 2** (its own `F(x) = 2x`, function 2, which
/// stores and reloads its result so an emitted `F` runs a page check), links, invokes
/// `unit(LINK_PROBE)`, joins, streams the sum. `interp_callee` makes `F` also write to stdout through
/// a cap — a `call.cap` keeps it off the emitted tier, so the unit's `call.dyn` must bounce. `paged`
/// adds a read-only segment, which flips the run into paged mode (the rodata-card shape).
fn coop_linked_guest_text(blob: &[u8], interp_callee: bool, paged: bool) -> String {
    let (out_h, _mem_h) = onramp_out_mem_handles();
    let data = if paged {
        "data ro 65536 \"temen-coop-link-rodata!!\"\n"
    } else {
        ""
    };
    // Canonical symbol-table wire form: `[count=1][namelen=1]['F'][kind=0 (Slot)][slot=2]`.
    let symtab: Vec<u8> = vec![1, 1, b'F', 0, 2];
    let blob_stores = word_stores("b", BLOB_BASE, blob);
    let st_stores = word_stores("s", LINK_SYMTAB_BASE, &symtab);
    let callee_side = if interp_callee {
        format!(
            "  vsl = i64.const {SLOT}\n  i64.store vsl v2\n  vout = i32.const {out_h}\n  vlen8 = i64.const 8\n  vw = call.cap 0 1 (i64, i64) -> (i64) vout (vsl, vlen8)\n"
        )
    } else {
        String::new()
    };
    format!(
        r#"memory 17
{data}import 0 "vm_jit_compile_linked" (i64, i64, i64, i64) -> (i64)
import 1 "vm_jit_invoke2" (i64, i64) -> (i64)
func () -> (i64) {{
block 0 () {{
  vz = i64.const 0
  vt = thread.spawn 1 vz vz
{blob_stores}{st_stores}  vbp = i64.const {BLOB_BASE}
  vbl = i64.const {blob_len}
  vsp = i64.const {LINK_SYMTAB_BASE}
  vsn = i64.const {st_len}
  vcode = call.import 0 (vbp, vbl, vsp, vsn)
  vprobe = i64.const {LINK_PROBE}
  vres = call.import 1 (vcode, vprobe)
  vj_st, vj = thread.join vt
  vsum = i64.add vres vj
  vsl = i64.const {SLOT}
  i64.store vsl vsum
  vout = i32.const {out_h}
  vlen8 = i64.const 8
  vw = call.cap 0 1 (i64, i64) -> (i64) vout (vsl, vlen8)
  return vsum
  }}
}}
func (i64, i64) -> (i64) {{
block 0 (vsp: i64, varg: i64) {{
  vz = i64.const 0
  return vz
  }}
}}
func (i64) -> (i64) {{
block 0 (v0: i64) {{
  v1 = i64.const 2
  vm = i64.mul v0 v1
  vs2 = i64.const {SLOT2}
  i64.store vs2 vm
  v2 = i64.load vs2
{callee_side}  return v2
  }}
}}
export 0 func "_start" 0
"#,
        blob_len = blob.len(),
        st_len = symtab.len(),
    )
}

#[test]
fn coop_compile_linked_invoke_matches_the_oracle() {
    for (interp_callee, paged) in [(false, false), (true, false), (false, true), (true, true)] {
        let _g = ffi_guard();
        let m = temen_text::parse_module(&coop_linked_guest_text(
            &linked_unit_blob(),
            interp_callee,
            paged,
        ))
        .expect("parse");
        temen_verify::verify_module(&m).expect("verify");
        let bytes = temen_encode::encode_module(&m);

        let want = onramp_exec_root(&m, b"");
        assert_eq!(
            want.status, STATUS_OK,
            "oracle sanity (interp_callee={interp_callee} paged={paged})"
        );
        assert_eq!(want.value, LINK_PROBE * 2 + UNIT_K, "oracle value");

        let opened = temen_coop_open(
            bytes.as_ptr(),
            bytes.len(),
            core::ptr::null(),
            0,
            0,
            core::ptr::null(),
            0,
            0,
        );
        assert_eq!(opened, 0, "open (status {})", temen_status());
        assert_ne!(
            temen_coop_paged(),
            0,
            "unified SoftMMU runs every emitted session with a PTE table (#3446)"
        );
        let (d, tierups, invokes) = drive_coop_b2_session_allow_trap_counting(&m);
        eprintln!(
            "interp_callee={interp_callee} paged={paged}: status={} value={} tierups={tierups} invokes={invokes} bounces={:?}",
            temen_status(),
            temen_coop_value(),
            d.bounces()
        );
        assert_eq!(
            temen_status(),
            want.status,
            "status parity (interp_callee={interp_callee} paged={paged})"
        );
        assert_eq!(
            temen_coop_value(),
            want.value,
            "value parity (interp_callee={interp_callee} paged={paged})"
        );
        // SAFETY: capture slots staged by the DONE arm; this thread is the only accessor (FFI_LOCK).
        let got_out =
            unsafe { std::slice::from_raw_parts(temen_stdout_ptr(), temen_stdout_len()) }.to_vec();
        assert_eq!(got_out, want.stdout, "stdout parity");
        // Non-vacuity: the linked unit ran on its (on-demand) emitted wasm, and an interpreter-resident
        // callee was reached through the bounce, not by declining the invoke.
        assert_eq!(invokes, 1, "exactly one emitted Jit.invoke");
        assert_eq!(
            !d.bounces().is_empty(),
            interp_callee,
            "bounce iff the callee is interp-resident"
        );
        temen_coop_close();
    }
}

// ---- #2167: a link unit with globals of its own, invoked on the emitted tier --------------------
//
// The guest names a room in its window for the unit's data (the symbol table's place row) and binds
// the unit's `base` to a global of its own (a data row). The host relocates the unit to the room and
// writes its data image there; the emitted wasm then reaches the unit's globals at their relocated
// addresses, and they keep their state from one invoke to the next — as on the oracle.

/// The guest's own global the unit references by name.
const DATA_BASE: i64 = 32768 + 3072;
/// The room the guest names for the unit's data.
const DATA_ROOM: i64 = 49152;

/// A link unit `bump(by)`: add `by` to its own `count` (initially 41) through a pointer-valued
/// initializer (`slot = &count`), and return it plus the guest's `base`.
fn data_unit_blob() -> Vec<u8> {
    let src = r#"memory 16
data 16 "\x29\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00"
data.ptr 24 self 16
func (i64) -> (i64) {
block 0 (v0: i64) {
  v1 = data.self 24
  v2 = i64.load v1
  v3 = i64.load v2
  v4 = i64.add v3 v0
  i64.store v2 v4
  v5 = data.sym "base" 0
  v6 = i64.load v5
  v7 = i64.add v4 v6
  return v7
  }
}
export 0 data "count" 16
"#;
    temen_encode::encode_unit(&temen_text::parse_module(src).expect("unit parse"))
}

/// The threaded `vm_jit_compile_linked` + `vm_jit_invoke2` guest (as [`coop_linked_guest_text`]):
/// stage the unit and a symbol table placing its data at [`DATA_ROOM`] and binding `base` to
/// [`DATA_BASE`] (= 1000), link, invoke `bump(1)` then `bump(2)`, and stream `r1 * 10000 + r2`.
fn coop_data_unit_guest_text(blob: &[u8]) -> String {
    let (out_h, _mem_h) = onramp_out_mem_handles();
    let mut table = temen_ir::SymbolTable {
        place: Some(DATA_ROOM as u64),
        ..temen_ir::SymbolTable::default()
    };
    table.data.insert("base".into(), DATA_BASE as u64);
    let symtab = temen_encode::encode_symbol_table(&table);
    let blob_stores = word_stores("b", BLOB_BASE, blob);
    let st_stores = word_stores("s", LINK_SYMTAB_BASE, &symtab);
    format!(
        r#"memory 17
import 0 "vm_jit_compile_linked" (i64, i64, i64, i64) -> (i64)
import 1 "vm_jit_invoke2" (i64, i64) -> (i64)
func () -> (i64) {{
block 0 () {{
  vz = i64.const 0
  vt = thread.spawn 1 vz vz
{blob_stores}{st_stores}  vba = i64.const {DATA_BASE}
  vbv = i64.const 1000
  i64.store vba vbv
  vbp = i64.const {BLOB_BASE}
  vbl = i64.const {blob_len}
  vsp = i64.const {LINK_SYMTAB_BASE}
  vsn = i64.const {st_len}
  vcode = call.import 0 (vbp, vbl, vsp, vsn)
  vone = i64.const 1
  vr1 = call.import 1 (vcode, vone)
  vtwo = i64.const 2
  vr2 = call.import 1 (vcode, vtwo)
  vj_st, vj = thread.join vt
  vk = i64.const 10000
  vm1 = i64.mul vr1 vk
  vs0 = i64.add vm1 vr2
  vsum = i64.add vs0 vj
  vsl = i64.const {SLOT}
  i64.store vsl vsum
  vout = i32.const {out_h}
  vlen8 = i64.const 8
  vw = call.cap 0 1 (i64, i64) -> (i64) vout (vsl, vlen8)
  return vsum
  }}
}}
func (i64, i64) -> (i64) {{
block 0 (vsp: i64, varg: i64) {{
  vz = i64.const 0
  return vz
  }}
}}
export 0 func "_start" 0
"#,
        blob_len = blob.len(),
        st_len = symtab.len(),
    )
}

#[test]
fn coop_link_unit_globals_match_the_oracle() {
    let _g = ffi_guard();
    let m = temen_text::parse_module(&coop_data_unit_guest_text(&data_unit_blob())).expect("parse");
    temen_verify::verify_module(&m).expect("verify");
    let bytes = temen_encode::encode_module(&m);

    let want = onramp_exec_root(&m, b"");
    assert_eq!(want.status, STATUS_OK, "oracle sanity");
    // count: 41 + 1 = 42, then + 2 = 44; each call adds base (1000).
    assert_eq!(want.value, 1042 * 10000 + 1044, "oracle value");

    let opened = temen_coop_open(
        bytes.as_ptr(),
        bytes.len(),
        core::ptr::null(),
        0,
        0,
        core::ptr::null(),
        0,
        0,
    );
    assert_eq!(opened, 0, "open (status {})", temen_status());
    let (_d, _tierups, invokes) = drive_coop_b2_session_allow_trap_counting(&m);
    assert_eq!(temen_status(), want.status, "status parity");
    assert_eq!(temen_coop_value(), want.value, "value parity");
    // SAFETY: capture slots staged by the DONE arm; this thread is the only accessor (FFI_LOCK).
    let got_out =
        unsafe { std::slice::from_raw_parts(temen_stdout_ptr(), temen_stdout_len()) }.to_vec();
    assert_eq!(got_out, want.stdout, "stdout parity");
    // Non-vacuity: both invokes ran the unit's emitted wasm.
    assert_eq!(invokes, 2, "two emitted Jit.invokes");
    temen_coop_close();
}

/// [`drive_coop_b2_session_allow_trap`] that also counts the JIT_INVOKE events it serviced.
fn drive_coop_b2_session_allow_trap_counting(m: &temen_ir::Module) -> (CoopB2Driver, u32, u32) {
    let mut d = CoopB2Driver::new();
    let (mut tierups, mut invokes) = (0u32, 0u32);
    loop {
        match temen_coop_run() {
            COOP_RUN_JIT_INVOKE => {
                invokes += 1;
                assert!(invokes < 50, "runaway invokes");
                d.service_jit_invoke();
            }
            COOP_RUN_TIERUP => {
                tierups += 1;
                assert!(tierups < 100, "runaway tier-ups");
                let f = temen_coop_func() as usize;
                d.service_tierup(m.funcs[f].results.len());
            }
            COOP_RUN_DONE | COOP_RUN_TRAP => break,
            ev => panic!("unexpected pump event {ev} (status {})", temen_status()),
        }
    }
    (d, tierups, invokes)
}

// ---- #1334 (asset-free pin): a `Jit.invoke` reached INSIDE a cross-tier bounce -------------------

const NEST_PROBE: i64 = 4321;

/// A closed unit `u(x) = x + UNIT_K` (declares the guest's memory).
fn plain_unit_blob() -> Vec<u8> {
    let src = format!(
        r#"memory 16
func (i64) -> (i64) {{
block 0 (v0: i64) {{
  vk = i64.const {UNIT_K}
  vr = i64.add v0 vk
  return vr
  }}
}}
"#
    );
    let m = temen_text::parse_module(&src).expect("unit parse");
    temen_verify::verify_module(&m).expect("unit verify");
    temen_encode::encode_module(&m)
}

/// The JACL macro-staging shape reduced to its mechanism: `_start` compiles the unit and calls the
/// tier-up-eligible leaf `f2`, which `call.dyn`s slot 3 → `f3`, an interpreter-resident helper (it
/// `call.import`s `vm_jit_invoke2`), so the emitted region **bounces** into it — and the `Jit.invoke`
/// then fires on the nested interpretation the bounce runs, not at the task level. The nested drive
/// used to have no arm for it (`CapFault` → the bounce trapped → the run declined).
fn coop_nested_invoke_guest_text(blob: &[u8]) -> String {
    let (out_h, _mem_h) = onramp_out_mem_handles();
    let stores = word_stores("b", BLOB_BASE, blob);
    format!(
        r#"memory 16
import 0 "vm_jit_compile" (i64, i64) -> (i64)
import 1 "vm_jit_invoke2" (i64, i64) -> (i64)
func () -> (i64) {{
block 0 () {{
  vz = i64.const 0
  vt = thread.spawn 1 vz vz
{stores}  vbp = i64.const {BLOB_BASE}
  vbl = i64.const {blob_len}
  vcode = call.import 0 (vbp, vbl)
  vprobe = i64.const {NEST_PROBE}
  vres = call 2 (vcode, vprobe)
  vj_st, vj = thread.join vt
  vsum = i64.add vres vj
  vsl = i64.const {SLOT}
  i64.store vsl vsum
  vout = i32.const {out_h}
  vlen8 = i64.const 8
  vw = call.cap 0 1 (i64, i64) -> (i64) vout (vsl, vlen8)
  return vsum
  }}
}}
func (i64, i64) -> (i64) {{
block 0 (vsp: i64, varg: i64) {{
  vz = i64.const 0
  return vz
  }}
}}
func (i64, i64) -> (i64) {{
block 0 (v0: i64, v1: i64) {{
  vs3 = i32.const 3
  vh = call.dyn (i64, i64) -> (i64) vs3 (v0, v1)
  vone = i64.const 1
  vr = i64.add vh vone
  return vr
  }}
}}
func (i64, i64) -> (i64) {{
block 0 (v0: i64, v1: i64) {{
  vr = call.import 1 (v0, v1)
  return vr
  }}
}}
export 0 func "_start" 0
"#,
        blob_len = blob.len(),
    )
}

#[test]
fn coop_jit_invoke_inside_a_bounce_matches_the_oracle() {
    let _g = ffi_guard();
    let m = temen_text::parse_module(&coop_nested_invoke_guest_text(&plain_unit_blob()))
        .expect("parse");
    temen_verify::verify_module(&m).expect("verify");
    let bytes = temen_encode::encode_module(&m);

    let want = onramp_exec_root(&m, b"");
    assert_eq!(want.status, STATUS_OK, "oracle sanity");
    assert_eq!(want.value, NEST_PROBE + UNIT_K + 1, "oracle value");

    let opened = temen_coop_open(
        bytes.as_ptr(),
        bytes.len(),
        core::ptr::null(),
        0,
        0,
        core::ptr::null(),
        0,
        0,
    );
    assert_eq!(opened, 0, "open (status {})", temen_status());
    let (d, tierups, invokes) = drive_coop_b2_session_allow_trap_counting(&m);
    eprintln!(
        "nested invoke: status={} value={} tierups={tierups} invokes={invokes} bounces={:?}",
        temen_status(),
        temen_coop_value(),
        d.bounces()
    );
    assert_eq!(temen_status(), want.status, "status parity with the oracle");
    assert_eq!(
        temen_coop_value(),
        want.value,
        "value parity with the oracle"
    );
    let got_out =
        unsafe { std::slice::from_raw_parts(temen_stdout_ptr(), temen_stdout_len()) }.to_vec();
    assert_eq!(got_out, want.stdout, "stdout parity");
    // Non-vacuity: the leaf tiered up and bounced into the helper; the invoke was serviced on that
    // nested interpretation (never surfaced as a JIT_INVOKE event). The worker's entry, which
    // returns 0 at once, tiers up too (#1414 ED-1).
    assert_eq!(tierups, 2, "the leaf and the worker's entry tiered up");
    // (The target is the outlined `call.import` wrapper's slot, not `f3`'s own index — #889 outlining
    // appends the wrapper — so pin the count, not the slot.)
    assert_eq!(
        d.bounces().len(),
        1,
        "the region bounced once, into the invoking helper"
    );
    assert_eq!(
        invokes, 0,
        "the nested invoke is serviced inside the bounce"
    );
    temen_coop_close();
}

// ---- #1345 (asset-free pin): `Jit.install`/`uninstall` reached INSIDE a cross-tier bounce -------

/// The #1334 shape with the helpers **installing** and **uninstalling** instead of invoking: `_start`
/// compiles the unit and calls the tier-up-eligible leaf `f2`, which `call.dyn`s slot 3 → `f3`, an
/// interpreter-resident helper (it `call.cap`s `Jit.install`), so the emitted region **bounces** into
/// it and the install lands on the nested interpretation (`drive_nested`'s #1233 arm) — moving the
/// slot mirror mid-event. Back on the emitted frame `f2` `call.dyn`s the slot it was handed (the
/// driver re-synced its table inside the bounce, so the edge reaches the unit's emitted `f0`
/// natively), then `call.dyn`s slot 4 → `f4`, which `uninstall`s it (the second mirror move).
fn coop_nested_install_guest_text(blob: &[u8]) -> String {
    let (out_h, jit_h) = onramp_out_jit_handles();
    let stores = word_stores("b", BLOB_BASE, blob);
    format!(
        r#"memory 16
import 0 "vm_jit_compile" (i64, i64) -> (i64)
func () -> (i64) {{
block 0 () {{
  vz = i64.const 0
  vt = thread.spawn 1 vz vz
{stores}  vbp = i64.const {BLOB_BASE}
  vbl = i64.const {blob_len}
  vcode = call.import 0 (vbp, vbl)
  vprobe = i64.const {NEST_PROBE}
  vres = call 2 (vcode, vprobe)
  vj_st, vj = thread.join vt
  vsum = i64.add vres vj
  vsl = i64.const {SLOT}
  i64.store vsl vsum
  vout = i32.const {out_h}
  vlen8 = i64.const 8
  vw = call.cap 0 1 (i64, i64) -> (i64) vout (vsl, vlen8)
  return vsum
  }}
}}
func (i64, i64) -> (i64) {{
block 0 (vsp: i64, varg: i64) {{
  vz = i64.const 0
  return vz
  }}
}}
func (i64, i64) -> (i64) {{
block 0 (vcode: i64, vprobe: i64) {{
  vs3 = i32.const 3
  vslot = call.dyn (i64) -> (i64) vs3 (vcode)
  vs = i32.wrap_i64 vslot
  vu = call.dyn (i64) -> (i64) vs (vprobe)
  vs4 = i32.const 4
  vrc = call.dyn (i64) -> (i64) vs4 (vslot)
  vr = i64.add vu vrc
  vone = i64.const 1
  vfin = i64.add vr vone
  return vfin
  }}
}}
func (i64) -> (i64) {{
block 0 (vcode: i64) {{
  vjit = i32.const {jit_h}
  vslot = call.cap 9 3 (i64) -> (i64) vjit (vcode)
  return vslot
  }}
}}
func (i64) -> (i64) {{
block 0 (vslot: i64) {{
  vjit = i32.const {jit_h}
  vrc = call.cap 9 4 (i64) -> (i64) vjit (vslot)
  return vrc
  }}
}}
export 0 func "_start" 0
"#,
        blob_len = blob.len(),
    )
}

#[test]
fn coop_jit_install_and_uninstall_inside_a_bounce_match_the_oracle() {
    let _g = ffi_guard();
    let m = temen_text::parse_module(&coop_nested_install_guest_text(&plain_unit_blob()))
        .expect("parse");
    temen_verify::verify_module(&m).expect("verify");
    let bytes = temen_encode::encode_module(&m);

    // Oracle: `unit(PROBE) + uninstall's 0 + 1`; worker 0.
    let want = onramp_exec_root(&m, b"");
    assert_eq!(want.status, STATUS_OK, "oracle sanity");
    assert_eq!(want.value, NEST_PROBE + UNIT_K + 1, "oracle value");

    let opened = temen_coop_open(
        bytes.as_ptr(),
        bytes.len(),
        core::ptr::null(),
        0,
        0,
        core::ptr::null(),
        0,
        0,
    );
    assert_eq!(opened, 0, "open (status {})", temen_status());
    let (d, tierups, invokes) = drive_coop_b2_session_allow_trap_counting(&m);
    eprintln!(
        "nested install: status={} value={} tierups={tierups} invokes={invokes} bounces={:?} syncs={}",
        temen_status(),
        temen_coop_value(),
        d.bounces(),
        d.bounce_syncs()
    );
    assert_eq!(temen_status(), want.status, "status parity with the oracle");
    assert_eq!(
        temen_coop_value(),
        want.value,
        "value parity with the oracle"
    );
    let got_out =
        unsafe { std::slice::from_raw_parts(temen_stdout_ptr(), temen_stdout_len()) }.to_vec();
    assert_eq!(got_out, want.stdout, "stdout parity");
    // Non-vacuity: the leaf tiered up; the region bounced exactly twice — into the installing helper
    // and the uninstalling one — and the installed slot's `call.dyn` between them was native (a third
    // bounce would mean the mirror move went unseen and the edge fell to a shim or trapped). The
    // worker's entry, which returns 0 at once, tiers up too (#1414 ED-1).
    assert_eq!(tierups, 2, "the leaf and the worker's entry tiered up");
    assert_eq!(
        invokes, 0,
        "no task-level JIT event: both ops ran inside bounces"
    );
    assert_eq!(
        d.bounces().len(),
        2,
        "two bounces (install, uninstall); the installed unit dispatched natively"
    );
    // Each op moved the slot mirror mid-event (#1233's `table_gen` bump inside the bounce), so the
    // driver re-synced its table inside that bounce — before the emitted frame resumed.
    assert_eq!(
        d.bounce_syncs(),
        2,
        "the table re-synced inside the install bounce and again inside the uninstall bounce"
    );
    temen_coop_close();
}

// ---- #1954: the root program run whole as a leaf, parking on declared host-completed caps ------

/// The ping guest: `_start` asks the embedder `ping(i)` for each `i` in `0..n` through the declared
/// cap `ping`, sums the answers, writes the sum to stdout through the `write` import, and returns it.
/// Both imports reach the host by name (the on-ramp binder), so the root can park only in `ping` —
/// a declared cap the embedder answers.
fn ping_guest(n: i64) -> Vec<u8> {
    let src = format!(
        r#"memory 16
import 0 "ping" (i64) -> (i64)
import 1 "write" (i64, i64) -> (i64)
func () -> (i64) {{
block 0 () {{
  vz = i64.const 0
  br 1(vz, vz)
}}
block 1 (vi: i64, vs: i64) {{
  vp = call.import 0 (vi)
  vs2 = i64.add vs vp
  vone = i64.const 1
  vi2 = i64.add vi vone
  vn = i64.const {n}
  vgo = i64.ne vi2 vn
  br_if vgo 1(vi2, vs2) 2(vs2)
}}
block 2 (vr: i64) {{
  vsl = i64.const {SLOT}
  i64.store vsl vr
  vlen8 = i64.const 8
  vw = call.import 1 (vsl, vlen8)
  return vr
  }}
}}
export 0 func "_start" 0
"#
    );
    let m = temen_text::parse_module(&src).expect("parse");
    temen_verify::verify_module(&m).expect("verify");
    temen_encode::encode_module(&m)
}

/// The embedder's answer to `ping(x)`.
fn pong(x: i64) -> i64 {
    2 * x + 1
}

/// What a tier-up session's run did: how it ended, its value and stdout, and the events it took.
#[derive(Debug, PartialEq)]
struct CapRun {
    /// [`STATUS_OK`], or [`STATUS_TRAP`] with the trap's name in `temen_trap_*`.
    status: i32,
    value: i64,
    stdout: Vec<u8>,
    parks: usize,
    tierups: usize,
    resumes: usize,
}

/// A leaf call the driver holds suspended: wasmi's resumable invocation (the JS driver's pending
/// JSPI promise) and the shape of the leaf entry's results.
struct Suspended(wasmi::ResumableCallHostTrap, Vec<Val>);

impl CoopB2Driver {
    /// #1954: run the pending TIERUP's `f{func}` resumably — as the JS driver runs a leaf under JSPI —
    /// until it returns (delivered) or a call in it parks (held, to resume at `COOP_RUN_RESUME`).
    fn enter_leaf(&mut self) -> Option<Suspended> {
        self.sync_table();
        self.prime(temen_coop_mapped());
        let func = temen_coop_func();
        let main = self.store.data().main.expect("main instantiated");
        let f = main
            .get_func(&self.store, &format!("f{func}"))
            .unwrap_or_else(|| panic!("f{func} not exported"));
        // SAFETY: pending-event operand stash, stable until the deliver.
        let argv =
            unsafe { std::slice::from_raw_parts(temen_coop_argv_ptr(), temen_coop_argv_len()) };
        let mut params = vec![Val::I32(WIN_BASE as i32), Val::I32(ENV_PTR as i32)];
        params.extend(argv.iter().map(|a| Val::I64(*a)));
        let shape: Vec<Val> = f
            .ty(&self.store)
            .results()
            .iter()
            .map(|t| Val::default(*t))
            .collect();
        let mut results = shape.clone();
        let ran = f.call_resumable(&mut self.store, &params, &mut results);
        self.settle_leaf(ran, shape, results)
    }

    /// #1954: `COOP_RUN_RESUME` — the parked call returned: its results go to the call's scratch, the
    /// window and globals are re-synced as after any bounce, and the leaf's frames run on.
    fn resume_leaf(&mut self, Suspended(call, shape): Suspended) -> Option<Suspended> {
        let args_ptr = self
            .store
            .data_mut()
            .parked_args
            .take()
            .expect("a parked call");
        self.sync_table();
        self.prime(temen_coop_mapped());
        // SAFETY: the RESUME's staged results, stable until the next pump.
        let words =
            unsafe { std::slice::from_raw_parts(temen_coop_argv_ptr(), temen_coop_argv_len()) };
        let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        self.memory
            .write(&mut self.store, args_ptr as usize, &bytes)
            .unwrap();
        let mut results = shape.clone();
        let ran = call.resume(&mut self.store, &[], &mut results);
        self.settle_leaf(ran, shape, results)
    }

    fn settle_leaf(
        &mut self,
        ran: Result<wasmi::ResumableCall, wasmi::Error>,
        shape: Vec<Val>,
        results: Vec<Val>,
    ) -> Option<Suspended> {
        match ran {
            Ok(wasmi::ResumableCall::HostTrap(t))
                if t.host_error().downcast_ref::<Parked>().is_some() =>
            {
                Some(Suspended(t, shape))
            }
            Ok(wasmi::ResumableCall::Finished) => {
                self.writeback();
                let slots: Vec<i64> = results
                    .iter()
                    .map(|v| match v {
                        Val::I64(x) => *x,
                        Val::I32(x) => *x as i64,
                        _ => panic!("non-integer leaf result"),
                    })
                    .collect();
                temen_coop_deliver(slots.as_ptr(), slots.len());
                None
            }
            Err(ref e) => {
                self.writeback();
                temen_coop_deliver_trap(wasmi_trap_code(e, self.store.data().last_trap));
                None
            }
            _ => {
                self.writeback();
                temen_coop_deliver_trap(self.store.data().last_trap);
                None
            }
        }
    }
}

/// Open `bytes` as a tier-up session with `caps` declared and root-leaf mode `leaf`, then pump it
/// to the end — in `budget`-op slices when given — answering each park with `answer(cap, args)`,
/// running each TIERUP as a leaf would run and holding it where it parks. Returns the run and how
/// many slices it paused at, or `None` when the open refuses.
fn drive_declared(
    bytes: &[u8],
    caps: &[&str],
    leaf: i32,
    budget: Option<u64>,
    answer: &mut dyn FnMut(&str, &[i64]) -> i64,
) -> Option<(CapRun, usize)> {
    let names = caps.join("\n");
    let cp = temen_alloc(names.len().max(1));
    // SAFETY: `temen_alloc` returned a live allocation at least that long.
    unsafe { core::ptr::copy_nonoverlapping(names.as_ptr(), cp, names.len()) };
    let opened = temen_coop_open(
        bytes.as_ptr(),
        bytes.len(),
        core::ptr::null(),
        0,
        0,
        cp,
        names.len(),
        leaf,
    );
    if opened != 0 {
        return None;
    }
    Some(pump(caps, budget, answer))
}

/// Pump the open tier-up session to its end ([`drive_declared`]'s loop, for any open): in
/// `budget`-op slices when given, answering each park on a declared cap in `caps` with
/// `answer(cap, args)`, running each TIERUP as a leaf would run and holding it where it parks.
/// Returns the run and how many slices it paused at, and closes the session.
fn pump(
    caps: &[&str],
    budget: Option<u64>,
    answer: &mut dyn FnMut(&str, &[i64]) -> i64,
) -> (CapRun, usize) {
    let mut d = CoopB2Driver::new();
    let mut run = CapRun {
        status: 0,
        value: 0,
        stdout: Vec::new(),
        parks: 0,
        tierups: 0,
        resumes: 0,
    };
    let mut held: Option<Suspended> = None;
    let mut pauses = 0;
    loop {
        let ev = match budget {
            Some(b) => temen_coop_run_for(b),
            None => temen_coop_run(),
        };
        // The stdout slot holds the whole run's output once it has ended, sliced or not.
        if matches!(ev, COOP_RUN_DONE | COOP_RUN_TRAP) {
            let (p, n) = (temen_stdout_ptr(), temen_stdout_len());
            if !p.is_null() && n > 0 {
                // SAFETY: the stash stays live until the next call that replaces it.
                run.stdout
                    .extend_from_slice(unsafe { std::slice::from_raw_parts(p, n) });
            }
        }
        match ev {
            COOP_RUN_TIERUP => {
                run.tierups += 1;
                assert!(held.is_none(), "one leaf, held at most once");
                assert_eq!(temen_coop_module(), 0, "the root's program");
                held = d.enter_leaf();
            }
            COOP_RUN_RESUME => {
                run.resumes += 1;
                held = d.resume_leaf(held.take().expect("a held leaf"));
            }
            COOP_RUN_CAP_PARK => {
                run.parks += 1;
                // SAFETY: the request words stay live until the next deliver/run/close.
                let words = unsafe {
                    std::slice::from_raw_parts(temen_coop_cap_ptr(), temen_coop_cap_len())
                }
                .to_vec();
                // `[id, cap index, op, args…]`
                let (id, value) = (
                    words[0] as u64,
                    answer(caps[words[1] as usize], &words[3..]),
                );
                assert_eq!(temen_coop_deliver_cap(id, value), 1);
                assert_eq!(temen_coop_deliver_cap(id, value), 0, "answered once");
            }
            COOP_RUN_PAUSED => {
                pauses += 1;
                assert!(pauses < 1_000_000, "runaway slices");
            }
            COOP_RUN_DONE | COOP_RUN_TRAP => break,
            ev => panic!("unexpected pump event {ev} (status {})", temen_status()),
        }
    }
    assert!(held.is_none(), "the leaf ended");
    run.status = temen_status();
    run.value = temen_coop_value();
    temen_coop_close();
    (run, pauses)
}

/// **The tier-up session runs a root whole as a leaf and parks it on declared caps** (#1954): with
/// `ping` declared and a host that suspends emitted frames, the root program tiers up once, as
/// program 0 with no region emit, and each `ping` parks it — `COOP_RUN_CAP_PARK`, answered with
/// `temen_coop_deliver_cap`, then `COOP_RUN_RESUME` resumes the held frames. The value, the stdout
/// and the parks are the interpreted run's: the same session where the root is not offered (a host
/// that cannot suspend) or with the leaf off, unsliced and in slices. Slices pause only interpreted
/// code: the leaf runs to its parks.
#[test]
fn coop_root_leaf_parks_on_declared_caps_and_matches_interpreted() {
    let _g = ffi_guard();
    const N: i64 = 40;
    let bytes = ping_guest(N);
    let sum: i64 = (0..N).map(pong).sum();
    let want = |tierups, resumes| CapRun {
        status: STATUS_OK,
        value: sum,
        stdout: sum.to_le_bytes().to_vec(),
        parks: N as usize,
        tierups,
        resumes,
    };
    let mut answer = |cap: &str, args: &[i64]| {
        assert_eq!(cap, "ping");
        pong(args[0])
    };
    let mut drive = |leaf, budget| drive_declared(&bytes, &["ping"], leaf, budget, &mut answer);

    for (mode, name) in [
        (COOP_LEAF_SUSPENDS, "leaf"),
        (COOP_LEAF_SUSPENDS | COOP_NO_REGIONS, "leaf, no regions"),
    ] {
        let (leaf, _) = drive(mode, None).expect("opens");
        assert_eq!(leaf, want(1, N as usize), "{name}");
        let (sliced, pauses) = drive(mode, Some(1)).expect("opens");
        assert_eq!(sliced, want(1, N as usize), "{name}, sliced");
        assert_eq!(pauses, 0, "{name}: nothing interpreted to pause");
    }

    // Not offered to a host that cannot suspend: the region run, or the interpreted one.
    for (mode, name) in [
        (COOP_LEAF_ROOT, "no suspension"),
        (COOP_LEAF_OFF, "leaf off"),
        (
            COOP_LEAF_ROOT | COOP_NO_REGIONS,
            "no suspension, no regions",
        ),
        (COOP_NO_REGIONS, "interpreted"),
    ] {
        assert_eq!(drive(mode, None).expect("opens").0, want(0, 0), "{name}");
        let (sliced, pauses) = drive(mode, Some(1)).expect("opens");
        assert_eq!(sliced, want(0, 0), "{name}, sliced");
        assert!(pauses > 0, "{name}: the interpreted run pauses");
    }

    // The open's decision, seen from the host: program 0 is the root's leaf, and there is no region
    // emit for a driver to instantiate.
    let cp = temen_alloc(4);
    unsafe { core::ptr::copy_nonoverlapping(b"ping".as_ptr(), cp, 4) };
    let open = |leaf| {
        temen_coop_open(
            bytes.as_ptr(),
            bytes.len(),
            core::ptr::null(),
            0,
            0,
            cp,
            4,
            leaf,
        )
    };
    assert_eq!(open(COOP_LEAF_SUSPENDS), 0);
    assert_eq!(
        (temen_coop_wasm_len(), temen_coop_program_wasm_len(0) > 0),
        (0, true)
    );
    assert_eq!(open(COOP_LEAF_ROOT), 0);
    assert_eq!(
        (temen_coop_wasm_len() > 0, temen_coop_program_wasm_len(0)),
        (true, 0)
    );
    temen_coop_close();
}

/// #2557 — the root waits 1 ms on a word nobody notifies while its thread asks the page `ping(7)`,
/// reads the flag the thread raises once answered, and joins it: `2` (timed out) * 10_000 + the
/// flag * 1000 + `pong(7)`.
const TIMER_WHILE_OWED: &str = r#"memory 16
import 0 "ping" (i64) -> (i64)
func () -> (i64) {
block 0 () {
  vz = i64.const 0
  vt = thread.spawn 1 vz vz
  vaddr = i64.const 36864
  vexp = i32.const 0
  vto = i64.const 1000000
  vst = i32.atomic.wait vaddr vexp vto
  vflagat = i64.const 40960
  vflag = i64.load vflagat
  vr_st, vr = thread.join vt
  vst64 = i64.extend_i32_s vst
  vk = i64.const 10000
  vs = i64.mul vst64 vk
  vk2 = i64.const 1000
  vf = i64.mul vflag vk2
  vsf = i64.add vs vf
  vsum = i64.add vsf vr
  return vsum
  }
}
func (i64, i64) -> (i64) {
block 0 (vsp: i64, varg: i64) {
  vseven = i64.const 7
  vr = call.import 0 (vseven)
  vaddr = i64.const 40960
  vone = i64.const 1
  i64.store vaddr vone
  return vr
  }
}
export 0 func "_start" 0
"#;

/// **While the page owes an answer, the run hands it the time to its next timer** (#2557). The
/// thread's `ping` is told (`COOP_RUN_CAP_PARK`) and left unanswered; the run is then
/// `COOP_RUN_IDLE` with the root's 1 ms timer (`temen_coop_idle_timer`), the same until the page lets
/// time pass (`temen_coop_pass_time`), and with none once it has: the root's wait timed out, and it
/// waits on the thread. The answer then ends the run, the flag still down when the root read it.
#[test]
fn coop_run_idles_with_its_timer_while_an_answer_is_owed() {
    let _g = ffi_guard();
    let m = temen_text::parse_module(TIMER_WHILE_OWED).expect("parse");
    temen_verify::verify_module(&m).expect("verify");
    let bytes = temen_encode::encode_module(&m);
    let cp = temen_alloc(4);
    // SAFETY: `temen_alloc` returned a live allocation at least that long.
    unsafe { core::ptr::copy_nonoverlapping(b"ping".as_ptr(), cp, 4) };
    let opened = temen_coop_open(
        bytes.as_ptr(),
        bytes.len(),
        core::ptr::null(),
        0,
        0,
        cp,
        4,
        COOP_NO_REGIONS,
    );
    assert_eq!(opened, 0, "opens");
    assert_eq!(
        temen_coop_run(),
        COOP_RUN_CAP_PARK,
        "the thread's call is told"
    );
    // SAFETY: the request words stay live until the next deliver/run/close.
    let words =
        unsafe { std::slice::from_raw_parts(temen_coop_cap_ptr(), temen_coop_cap_len()) }.to_vec();
    assert_eq!(words[1..], [0, 0, 7], "ping(7), a flat import at op 0");
    let idle = || {
        assert_eq!(temen_coop_run(), COOP_RUN_IDLE, "the run waits on the page");
        temen_coop_idle_timer()
    };
    assert_eq!(idle(), 1_000_000, "the root's timer");
    assert_eq!(idle(), 1_000_000, "no time has passed");
    temen_coop_pass_time(1_000_000);
    assert_eq!(
        idle(),
        -1,
        "the root's wait timed out: it waits on the thread"
    );
    assert_eq!(temen_coop_deliver_cap(words[0] as u64, pong(7)), 1);
    assert_eq!(temen_coop_run(), COOP_RUN_DONE, "status {}", temen_status());
    assert_eq!(temen_coop_value(), 20_000 + pong(7));
    temen_coop_close();
}

/// #2439 — a root that waits 1 ms on a word nobody notifies, and returns what the wait answered.
const LONE_WAIT: &str = r#"memory 16
func () -> (i64) {
block 0 () {
  vaddr = i64.const 36864
  vexp = i32.const 0
  vto = i64.const 1000000
  vst = i32.atomic.wait vaddr vexp vto
  vst64 = i64.extend_i32_s vst
  return vst64
  }
}
export 0 func "_start" 0
"#;

/// **A timed wait takes the page's time** (#2439). With the wait all that can wake the run, it is
/// `COOP_RUN_IDLE` with the wait's 1 ms (`temen_coop_idle_timer`), the same until the page lets time
/// pass (`temen_coop_pass_time`), and then times out: `WAIT_TIMED_OUT`. The run used to jump to the
/// deadline and end at once.
#[test]
fn coop_run_hands_the_page_the_time_to_a_lone_wait() {
    let _g = ffi_guard();
    let m = temen_text::parse_module(LONE_WAIT).expect("parse");
    temen_verify::verify_module(&m).expect("verify");
    let bytes = temen_encode::encode_module(&m);
    let opened = temen_coop_open(
        bytes.as_ptr(),
        bytes.len(),
        core::ptr::null(),
        0,
        0,
        core::ptr::null(),
        0,
        COOP_NO_REGIONS,
    );
    assert_eq!(opened, 0, "opens");
    let idle = || {
        assert_eq!(
            temen_coop_run(),
            COOP_RUN_IDLE,
            "the run waits on its timer"
        );
        temen_coop_idle_timer()
    };
    assert_eq!(idle(), 1_000_000, "the wait's timer");
    assert_eq!(idle(), 1_000_000, "no time has passed");
    temen_coop_pass_time(1_000_000);
    assert_eq!(temen_coop_run(), COOP_RUN_DONE, "status {}", temen_status());
    assert_eq!(temen_coop_value(), 2, "`WAIT_TIMED_OUT`");
    temen_coop_close();
}

/// **A root with read-only data runs whole as a leaf, though it never touches its page state**
/// (#2130). A `readonly` segment maps its pages `Ro` at instantiation, so the window starts past what
/// one bound describes: the leaf must be emitted page-checked, or it has no bound to run under and
/// the run stays interpreted, as a C program with string literals and no `printf` did. The guest
/// sums the bytes of its read-only segment and makes no host call; it tiers up once, and its value is
/// the interpreted run's.
#[test]
fn coop_root_leaf_with_readonly_data_runs_whole() {
    let _g = ffi_guard();
    let src = r#"memory 16
data ro 34816 "abcdefgh"
func () -> (i64) {
block 0 () {
  vz = i64.const 0
  br 1(vz, vz)
}
block 1 (vi: i64, vs: i64) {
  vb = i64.const 34816
  va = i64.add vb vi
  vx = i64.load8_u va
  vs2 = i64.add vs vx
  vone = i64.const 1
  vi2 = i64.add vi vone
  vn = i64.const 8
  vgo = i64.ne vi2 vn
  br_if vgo 1(vi2, vs2) 2(vs2)
}
block 2 (vr: i64) {
  return vr
  }
}
export 0 func "_start" 0
"#;
    let m = temen_text::parse_module(src).expect("parse");
    temen_verify::verify_module(&m).expect("verify");
    let bytes = temen_encode::encode_module(&m);
    let mut answer = |cap: &str, _: &[i64]| -> i64 { panic!("no caps: {cap}") };
    let (interpreted, _) =
        drive_declared(&bytes, &[], COOP_NO_REGIONS, None, &mut answer).expect("opens");
    assert_eq!((interpreted.value, interpreted.tierups), (804, 0)); // b'a' + … + b'h'
    for budget in [None, Some(1)] {
        let (leaf, _) = drive_declared(
            &bytes,
            &[],
            COOP_LEAF_SUSPENDS | COOP_NO_REGIONS,
            budget,
            &mut answer,
        )
        .expect("opens");
        assert_eq!(leaf.value, interpreted.value, "budget {budget:?}");
        assert_eq!(
            leaf.tierups, 1,
            "budget {budget:?}: the root ran whole as a leaf"
        );
    }
}

/// **A root leaf traps a store to its read-only data, as the interpreter does** (#2302). The
/// whole-program tier this replaces for a module run emitted such a root without the page check and
/// ran on past the store. The guest writes over its read-only segment and reads it back: interpreted
/// and as a leaf, the run ends `MemoryFault`, and the leaf tiers up once.
#[test]
fn coop_root_leaf_traps_a_store_to_readonly_data() {
    let _g = ffi_guard();
    let src = r#"memory 16
data ro 34816 "abcdefgh"
func () -> (i64) {
block 0 () {
  va = i64.const 34816
  vb = i64.const 106
  i64.store va vb
  vx = i64.load va
  return vx
  }
}
export 0 func "_start" 0
"#;
    let m = temen_text::parse_module(src).expect("parse");
    temen_verify::verify_module(&m).expect("verify");
    let bytes = temen_encode::encode_module(&m);
    let mut answer = |cap: &str, _: &[i64]| -> i64 { panic!("no caps: {cap}") };
    for (mode, tierups) in [(COOP_NO_REGIONS, 0), (COOP_LEAF_ROOT | COOP_NO_REGIONS, 1)] {
        let (run, _) = drive_declared(&bytes, &[], mode, None, &mut answer).expect("opens");
        assert_eq!(
            (run.status, run.tierups),
            (STATUS_TRAP, tierups),
            "mode {mode}"
        );
        // SAFETY: the end-of-run trap-name slot, read before anything else runs.
        let trap = unsafe { std::slice::from_raw_parts(temen_trap_ptr(), temen_trap_len()) };
        assert_eq!(
            std::str::from_utf8(trap).unwrap(),
            "MemoryFault",
            "mode {mode}"
        );
    }
}

/// **A module card runs whole as a root leaf, as the interpreter runs it**: the card's Run on the
/// emitted tier (`runJitModule`) offers hello_c's root whole, and it is taken. It tiers up once and
/// ends with the interpreter's status, value and output.
#[test]
fn coop_root_leaf_runs_hello_c_as_the_interpreter_does() {
    let _g = ffi_guard();
    let bytes = include_bytes!("../web/assets/hello_c.temen");
    let m = temen_encode::decode_module(bytes).expect("decode hello_c.temen");
    let want = onramp_exec_root(&m, b"");
    assert_eq!(want.status, STATUS_OK, "oracle sanity");
    let mut answer = |cap: &str, _: &[i64]| -> i64 { panic!("no caps: {cap}") };
    let (leaf, _) = drive_declared(
        bytes,
        &[],
        COOP_LEAF_ROOT | COOP_NO_REGIONS,
        None,
        &mut answer,
    )
    .expect("opens");
    assert_eq!(
        (leaf.status, leaf.value, leaf.stdout, leaf.tierups),
        (want.status, want.value, want.stdout, 1)
    );
}

/// **A C program that grows its heap runs whole as a root leaf** (#1153, #2212): its `malloc` maps
/// the heap arena from the window's mapped boundary, through a bounce, and the leaf prints what the
/// interpreter prints. Asset-gated.
#[test]
fn coop_root_leaf_runs_a_chibicc_program_that_grows_its_heap() {
    let _g = ffi_guard();
    let Ok(cc) = std::fs::read(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/web/assets/chibicc.temen"
    )) else {
        eprintln!("SKIP: browser/web/assets/chibicc.temen absent");
        return;
    };
    let chibicc = temen_encode::decode_module(&cc).expect("decode chibicc.temen");
    let src = "#include <stdio.h>\n#include <string.h>\n\
        int main(void){ char*d=strdup(\"libc\"); printf(\"%s\\n\", d); return 0; }\n";
    let mut files = temen_browser::playground_include_files();
    files.push(("in.c".to_string(), src.as_bytes().to_vec()));
    let image = temen_fs::encode_image(&files, &["include".to_string()]);
    let out = temen_browser::onramp_fs_exec(
        &chibicc,
        &image,
        &[
            b"chibicc",
            b"--data-page",
            b"65536",
            b"--emit-object",
            b"/in.c",
        ],
        b"",
    );
    let ir = String::from_utf8(out.stdout).expect("IR utf8");
    let m = pg_heap::link(&[], &temen_text::parse_module(&ir).expect("parse IR"));
    let bytes = temen_encode::encode_module(&m);
    let want = onramp_exec_root(&m, b"");
    assert_eq!(want.stdout, b"libc\n", "oracle sanity");
    let mut answer = |cap: &str, _: &[i64]| -> i64 { panic!("no caps: {cap}") };
    let (leaf, _) = drive_declared(
        &bytes,
        &[],
        COOP_LEAF_ROOT | COOP_NO_REGIONS,
        None,
        &mut answer,
    )
    .expect("opens");
    assert_eq!(
        (leaf.status, leaf.stdout, leaf.tierups),
        (want.status, want.stdout, 1)
    );
}

/// A chibicc C program that asks the embedder through two declared caps: `ping` for each of 300
/// values (printing as it goes) and `show` for a window read — c_interpret's graphics shape
/// (`fb_present` names its pixels by address).
const HOST_CAPS_C: &str = r#"#include <stdio.h>
long __vm_resolve(const char *name, long len);
__attribute__((temen_cap)) extern long ping(int h, long x);
__attribute__((temen_cap)) extern long show(int h, unsigned char *p, long n);
unsigned char buf[8] = {1, 2, 3, 4, 5, 6, 7, 8};
int main(void) {
  int hp = (int)__vm_resolve("ping", 4);
  int hs = (int)__vm_resolve("show", 4);
  long s = 0;
  for (long i = 0; i < 300; i++) {
    s += ping(hp, i);
    if (i % 100 == 0) printf("i %ld s %ld\n", i, s);
  }
  long t = show(hs, buf, 8);
  printf("sum %ld show %ld\n", s, t);
  return (int)(s % 97);
}
"#;

/// **A real C program's root runs whole as a leaf** (#1954): chibicc's output — libc's `printf`,
/// a `self.resolve`d handle per cap, the stdout stream — is offered and taken, and answers its
/// declared caps exactly as interpreted: the same output and exit value, and the same 301 parks.
/// `show` reads the window through `temen_coop_read` while the leaf is parked. Asset-gated.
#[test]
fn coop_root_leaf_runs_a_chibicc_program_with_declared_caps() {
    let _g = ffi_guard();
    let Ok(cc) = std::fs::read(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/web/assets/chibicc.temen"
    )) else {
        eprintln!("SKIP: browser/web/assets/chibicc.temen absent");
        return;
    };
    let chibicc = temen_encode::decode_module(&cc).expect("decode chibicc.temen");
    let mut files = temen_browser::playground_include_files();
    files.push(("in.c".to_string(), HOST_CAPS_C.as_bytes().to_vec()));
    let image = temen_fs::encode_image(&files, &["include".to_string()]);
    let out = temen_browser::onramp_fs_exec(
        &chibicc,
        &image,
        &[
            b"chibicc",
            b"--data-page",
            b"65536",
            b"--emit-object",
            b"/in.c",
        ],
        b"",
    );
    let ir = String::from_utf8(out.stdout).expect("IR utf8");
    let m = pg_heap::link(&[], &temen_text::parse_module(&ir).expect("parse IR"));
    let bytes = temen_encode::encode_module(&m);
    let mut answer = |cap: &str, args: &[i64]| match cap {
        "ping" => 2 * args[0] + 1,
        _ => {
            let n = temen_coop_read(args[0] as u64, args[1] as usize);
            // SAFETY: the read-back stays live until the next read.
            unsafe { std::slice::from_raw_parts(temen_coop_read_ptr(), n) }
                .iter()
                .map(|&b| b as i64)
                .sum()
        }
    };
    let caps = ["ping", "show"];
    let want = |tierups, resumes| CapRun {
        status: STATUS_OK,
        value: 90000 % 97,
        stdout: b"i 0 s 1\ni 100 s 10201\ni 200 s 40401\nsum 90000 show 36\n".to_vec(),
        parks: 301,
        tierups,
        resumes,
    };
    let (leaf, _) =
        drive_declared(&bytes, &caps, COOP_LEAF_SUSPENDS, None, &mut answer).expect("opens");
    assert_eq!(leaf, want(1, 301), "leaf");
    let (sliced, _) =
        drive_declared(&bytes, &caps, COOP_LEAF_SUSPENDS, Some(1_000), &mut answer).expect("opens");
    assert_eq!(sliced, want(1, 301), "leaf, sliced");
}

/// **The chibicc card compiles on the pump** (#1414 S4-3b): `temen_coop_open_fs` opens chibicc over
/// the card's memfs and argv with its root offered whole, and the emitter takes it: chibicc reaches
/// its file system through inline host-capability calls, and the one host capability it can reach
/// answers synchronously, so it cannot park. Run as a leaf, page-checked over its read-only data,
/// the compile ends as the interpreter's (`temen_run_onramp_fs`) does, with the same IR. Asset-gated.
#[test]
fn coop_open_fs_compiles_c_with_chibicc_as_a_root_leaf() {
    let _g = ffi_guard();
    let Ok(cc) = std::fs::read(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/web/assets/chibicc.temen"
    )) else {
        eprintln!("SKIP: browser/web/assets/chibicc.temen absent");
        return;
    };
    // No `#include`: preprocessing `<stdio.h>` on wasmi takes minutes in a debug build.
    let src =
        b"int printf(const char *, ...);\nint main(void) { printf(\"%d\\n\", 6 * 7); return 0; }\n";
    let stdout = || {
        // SAFETY: the stash stays live until the next call that replaces it.
        unsafe { std::slice::from_raw_parts(temen_stdout_ptr(), temen_stdout_len()) }.to_vec()
    };
    temen_run_onramp_fs(
        cc.as_ptr(),
        cc.len(),
        core::ptr::null(),
        0,
        src.as_ptr(),
        src.len(),
        0,
    );
    let (status, ir) = (temen_status(), stdout());
    assert!(ir.starts_with(b"memory "), "the interpreter compiled it");

    let opened = temen_coop_open_fs(
        cc.as_ptr(),
        cc.len(),
        core::ptr::null(),
        0,
        src.as_ptr(),
        src.len(),
        0,
        0,
    );
    assert_eq!(opened, 0, "the emitter takes chibicc's root");
    assert!(
        temen_coop_paged() != 0,
        "page-checked over its read-only data"
    );
    let (run, _) = pump(&[], None, &mut |cap, _| panic!("no cap is declared: {cap}"));
    assert_eq!((run.status, run.tierups, run.parks), (status, 1, 0));
    assert_eq!(
        String::from_utf8_lossy(&run.stdout),
        String::from_utf8_lossy(&ir),
        "the same IR as the interpreter's compile"
    );
}

// ---- #1414 S4-4: the reactor's frames on the emitted tier -----------------------------------------
//
// One reactor serves both tiers: each frame is a pump run of the guest's `tick` over the reactor's
// live window, interpreted or with `tick` offered whole to the emitted tier. These drive the FFI as
// the page does — `temen_onramp_frame_begin`, then `pump` playing `driveCoopTierupRun` on wasmi.

/// The `bounce` and `life` reactor fixtures the interactive cards run. `life` keeps its grids in a
/// heap it grows past the declared window.
const BOUNCE: &[u8] = include_bytes!("fixtures/bounce.temen");
const LIFE: &[u8] = include_bytes!("fixtures/life.temen");
/// The JS keyCodes `bounce` steers on.
const LEFT: i32 = 37;
const RIGHT: i32 = 39;

/// Open the FFI's reactor over `bytes`. `_start` runs interpreted, as on the page.
fn reactor_open(bytes: &[u8]) {
    assert_eq!(temen_onramp_open(bytes.as_ptr(), bytes.len()), 0, "open");
}

/// One frame of the open reactor — `tick` offered to the emitted tier when `jit` — and a hash of the
/// frame it presented. A frame on the emitted tier that kept going ran `tick` there whole.
fn reactor_frame(jit: bool) -> (i32, u64) {
    assert_eq!(
        temen_onramp_frame_begin(jit as i32, 0),
        0,
        "start the frame"
    );
    let (run, _) = pump(&[], None, &mut |cap, _| panic!("no caps: {cap}"));
    if jit && run.status == STATUS_OK {
        assert_eq!(run.tierups, 1, "tick ran whole on the emitted tier");
    }
    (run.status, presented_hash())
}

/// A hash of the frame the last run presented (dimensions and pixels).
fn presented_hash() -> u64 {
    use std::hash::{Hash, Hasher};
    let (w, h) = (temen_framebuffer_width(), temen_framebuffer_height());
    // SAFETY: the framebuffer slot stays live until the next run replaces it.
    let px =
        unsafe { std::slice::from_raw_parts(temen_framebuffer_ptr(), temen_framebuffer_len()) };
    let mut s = std::collections::hash_map::DefaultHasher::new();
    (w, h, px).hash(&mut s);
    s.finish()
}

/// `n` frames of the open reactor on one tier, each one's status `STATUS_OK`.
fn reactor_frames(jit: bool, n: usize) -> Vec<u64> {
    (0..n)
        .map(|i| {
            let (status, hash) = reactor_frame(jit);
            assert_eq!(status, STATUS_OK, "frame {i} (jit {jit})");
            hash
        })
        .collect()
}

/// **The reactor's emitted tier is its interpreter's twin** (#1414 S4-4): the same guest presents the
/// same frames whether `tick` runs whole on the emitted tier or interpreted. `life` is the grown-heap
/// case: its grids live past the declared window, which emitted code reaches through the reactor's
/// window as it grows.
#[test]
fn reactor_frames_on_the_emitted_tier_match_the_interpreter() {
    let _g = ffi_guard();
    for (name, fixture) in [("bounce", BOUNCE), ("life", LIFE)] {
        let on = |jit| {
            reactor_open(fixture);
            let hs = reactor_frames(jit, 12);
            temen_onramp_close();
            hs
        };
        let (interpreted, emitted) = (on(false), on(true));
        assert_eq!(
            emitted, interpreted,
            "{name}: the tiers present the same frames"
        );
        let distinct: std::collections::HashSet<_> = emitted.iter().collect();
        assert!(
            distinct.len() > 1,
            "{name} animates, so the check is not vacuous"
        );
    }
}

/// **Doom presents the same frames on either tier**: the guest the reactor's emitted tier is for, its
/// WAD served behind `fs`. `#[ignore]`d: it needs the built `doom.temen` (`demos/doom/build.sh`; not
/// vendored). Paths as `doom_reactor.rs` takes them: `DOOM_TEMEN`, and `DOOM_WAD`, which defaults to
/// the vendored shareware IWAD.
#[test]
#[ignore = "needs demos/doom/build.sh's doom.temen; slow"]
fn doom_frames_on_the_emitted_tier_match_the_interpreter() {
    let _g = ffi_guard();
    let var = |k: &str, d: &str| std::env::var(k).unwrap_or_else(|_| d.to_string());
    let doom = std::fs::read(var("DOOM_TEMEN", "/tmp/doomgeneric_cache/bc/doom.temen"))
        .expect("built doom.temen — run demos/doom/build.sh first");
    let wad_path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../crates/temen-run/demos/doom/doom1.wad"
    );
    let wad = std::fs::read(var("DOOM_WAD", wad_path)).expect("shareware doom1.wad");
    let name = b"doom1.wad";
    let on = |jit| {
        let opened = temen_onramp_open_fs(
            doom.as_ptr(),
            doom.len(),
            name.as_ptr(),
            name.len(),
            wad.as_ptr(),
            wad.len(),
        );
        assert_eq!(opened, 0, "open Doom");
        let hs = reactor_frames(jit, 3);
        // SAFETY: the framebuffer slot stays live until the next run replaces it.
        let px =
            unsafe { std::slice::from_raw_parts(temen_framebuffer_ptr(), temen_framebuffer_len()) };
        assert!(
            px.iter().any(|&b| b != 0),
            "Doom presented a picture (jit {jit})"
        );
        temen_onramp_close();
        hs
    };
    assert_eq!(on(true), on(false), "the tiers present the same frames");
}

/// **A checkpoint taken between emitted frames replays on either tier** (#1457, #3391): the window
/// is the whole of the guest on the emitted tier too — the env cell and the globals emitted code
/// reads outside it are rewritten every frame — so a rewound session presents the recorded frames
/// again, emitted or interpreted. A keypress queued before the checkpoint and not yet drained rides
/// it.
#[test]
fn a_moment_between_emitted_frames_replays_on_either_tier() {
    let _g = ffi_guard();
    reactor_open(BOUNCE);
    assert_eq!(temen_onramp_timeline_open(4, 4, 0), 0);
    let step = |jit: bool| {
        assert_eq!(temen_onramp_timeline_begin_tick(), 0);
        let (status, hash) = reactor_frame(jit);
        assert_eq!(status, STATUS_OK);
        temen_onramp_timeline_end_tick();
        hash
    };
    for _ in 0..4 {
        step(true);
    }
    // Queue LEFT directly on the session before tick 4's rung is captured so the undrained
    // keypress rides inside the checkpoint itself (not the timeline tape).
    temen_onramp_key(LEFT, 1);
    let recorded: Vec<u64> = (0..8).map(|_| step(true)).collect();
    for jit in [true, false] {
        assert_eq!(
            temen_onramp_timeline_seek_begin(4),
            0,
            "restore tick 4 (jit {jit})"
        );
        assert_eq!(temen_onramp_timeline_tick(), 4);
        let replayed: Vec<u64> = (0..8).map(|_| step(jit)).collect();
        assert_eq!(replayed, recorded, "replayed (jit {jit})");
    }
    temen_onramp_timeline_close();
    temen_onramp_close();
}

/// **A save-state serves both tiers** (#1458): frozen between frames on one tier, thawed into a fresh
/// reactor, it presents the frames the original went on to present, on the other tier too, without
/// `_start` running again. `life`'s grown heap rides the artifact.
#[test]
fn a_save_state_thaws_onto_either_tier() {
    let _g = ffi_guard();
    for (froze_jit, thaw_jit) in [(true, false), (false, true), (true, true)] {
        reactor_open(LIFE);
        reactor_frames(froze_jit, 5);
        let n = temen_onramp_freeze(LIFE.as_ptr(), LIFE.len());
        assert!(n > 0, "freeze (jit {froze_jit})");
        // SAFETY: the artifact slot stays live until the next freeze.
        let artifact =
            unsafe { std::slice::from_raw_parts(temen_onramp_artifact_ptr(), n) }.to_vec();
        let recorded = reactor_frames(froze_jit, 6);
        temen_onramp_close();
        let thawed = temen_onramp_thaw(
            artifact.as_ptr(),
            artifact.len(),
            LIFE.as_ptr(),
            LIFE.len(),
            core::ptr::null(),
            0,
            core::ptr::null(),
            0,
        );
        assert_eq!(thawed, 0, "thaw");
        assert_eq!(
            reactor_frames(thaw_jit, 6),
            recorded,
            "frozen with jit {froze_jit}, thawed with jit {thaw_jit}"
        );
        temen_onramp_close();
    }
}

/// **The scrub bar's timeline over emitted frames** (#1457): driven the page's way — `begin_tick`,
/// a frame on the emitted tier, `end_tick` — it records a steered run, and a seek to any recorded tick
/// replays the frame that tick presented.
#[test]
fn a_timeline_seeks_through_emitted_frames() {
    let _g = ffi_guard();
    reactor_open(BOUNCE);
    assert_eq!(temen_onramp_timeline_open(6, 4, 0), 0);
    let tick = |key: Option<i32>| {
        if let Some(k) = key {
            assert_eq!(temen_onramp_timeline_key(k, 1), 0);
        }
        assert_eq!(temen_onramp_timeline_begin_tick(), 0);
        let (status, hash) = reactor_frame(true);
        assert_eq!(status, STATUS_OK);
        temen_onramp_timeline_end_tick();
        hash
    };
    let recorded: Vec<u64> = (0..24)
        .map(|i| {
            tick(match i % 6 {
                0 => Some(RIGHT),
                3 => Some(LEFT),
                _ => None,
            })
        })
        .collect();
    for target in [21usize, 2, 13, 0, 23] {
        assert_eq!(
            temen_onramp_timeline_seek_begin(target as i32),
            0,
            "seek {target}"
        );
        while (temen_onramp_timeline_tick() as usize) < target {
            tick(None);
        }
        assert_eq!(tick(None), recorded[target], "tick {target} replays");
    }
    temen_onramp_timeline_close();
    temen_onramp_close();
}

/// **A `tick` that stores into its own read-only data traps on the emitted tier, as interpreted**
/// (#2302). The reactor's whole-`tick` tier this replaces emitted `tick` without the page check and
/// ran on past the store; offered as a leaf, `tick` is page-checked because its image has read-only
/// data, and the frame ends `MemoryFault` on both tiers.
#[test]
fn a_tick_storing_to_its_read_only_data_traps_on_either_tier() {
    let _g = ffi_guard();
    let src = r#"memory 16
data ro 34816 "abcdefgh"
func () -> (i64) {
block 0 () {
  vz = i64.const 0
  return vz
  }
}
func (i64) -> (i64) {
block 0 (vsp: i64) {
  va = i64.const 34816
  vb = i64.const 106
  i64.store va vb
  vx = i64.load va
  return vx
  }
}
export 0 func "_start" 0
export 1 func "tick" 1
"#;
    let m = temen_text::parse_module(src).expect("parse");
    temen_verify::verify_module(&m).expect("verify");
    let bytes = temen_encode::encode_module(&m);
    for (jit, tierups) in [(false, 0), (true, 1)] {
        reactor_open(&bytes);
        assert_eq!(temen_onramp_frame_begin(jit as i32, 0), 0);
        let (run, _) = pump(&[], None, &mut |cap, _| panic!("no caps: {cap}"));
        assert_eq!(
            (run.status, run.tierups),
            (STATUS_TRAP, tierups),
            "jit {jit}"
        );
        // SAFETY: the end-of-run trap-name slot, read before anything else runs.
        let trap = unsafe { std::slice::from_raw_parts(temen_trap_ptr(), temen_trap_len()) };
        assert_eq!(
            std::str::from_utf8(trap).unwrap(),
            "MemoryFault",
            "jit {jit}"
        );
        temen_onramp_close();
    }
}

/// #2302: a **non-shimmable** module (containing a function with a non-marshallable `cap` param)
/// with `data ro` must still emit **paged** (`compile_module_tierup_paged`) instead of falling into
/// unpaged `compile_module_tierup` and silently overwriting read-only data.
#[test]
fn non_shimmable_rodata_guest_opens_paged_and_traps_ro_store() {
    let _g = ffi_guard();
    let src = r#"memory 16
data ro 34816 "abcdefgh"
func () -> (i64) {
block 0 () {
  vx = call 1 ()
  return vx
  }
}
func () -> (i64) {
block 0 () {
  va = i64.const 34816
  vb = i64.const 99
  i64.store va vb
  vr = i64.load va
  return vr
  }
}
func (cap) -> () {
block 0 (vc: cap) {
  return
  }
}
"#;
    let m = temen_text::parse_module(src).expect("parse");
    temen_verify::verify_module(&m).expect("verify");
    let bytes = temen_encode::encode_module(&m);
    let want = onramp_exec_root(&m, b"");
    assert_eq!(want.status, STATUS_TRAP);
    assert_eq!(
        want.trap,
        Some(temen_runtime::temen_kernel::Trap::MemoryFault)
    );

    let opened = temen_coop_open(
        bytes.as_ptr(),
        bytes.len(),
        core::ptr::null(),
        0,
        0,
        core::ptr::null(),
        0,
        COOP_LEAF_OFF,
    );
    assert_eq!(opened, 0, "open (status {})", temen_status());
    assert_ne!(
        temen_coop_paged(),
        0,
        "non-shimmable rodata guest must still open paged (#2302)"
    );
    let (_, tierups, _) = drive_coop_b2_session_allow_trap_counting(&m);
    assert!(tierups >= 1, "store leaf must run emitted");
    assert_eq!(temen_status(), STATUS_TRAP);
    let trap = unsafe { std::slice::from_raw_parts(temen_trap_ptr(), temen_trap_len()) };
    assert_eq!(std::str::from_utf8(trap).unwrap(), "MemoryFault");
    temen_coop_close();
}

/// #2409: emitted `call.dyn` to an empty (null) slot or a mistyped slot must deliver
/// `Trap::IndirectCallType` (code 5) — matching the interpreter — never `Unreachable`.
#[test]
fn emitted_call_dyn_null_and_mistyped_slots_trap_indirect_call_type() {
    let _g = ffi_guard();
    // Slot 99 is empty/null in the 1024-slot B2 table; slot 2 has type () -> (i64), mismatching
    // the call site's (i64) -> (i64).
    let make_src = |slot: i32| {
        format!(
            r#"memory 16
func () -> (i64) {{
block 0 () {{
  vs = i64.const {slot}
  vr = call 1 (vs)
  return vr
  }}
}}
func (i64) -> (i64) {{
block 0 (vs64: i64) {{
  vs = i32.wrap_i64 vs64
  va = i64.const 7
  vr = call.dyn (i64) -> (i64) vs (va)
  return vr
  }}
}}
func () -> (i64) {{
block 0 () {{
  vz = i64.const 123
  return vz
  }}
}}
"#
        )
    };
    for (label, slot) in [("null slot", 99), ("mistyped slot", 2)] {
        let m = temen_text::parse_module(&make_src(slot)).expect("parse");
        temen_verify::verify_module(&m).expect("verify");
        let want = onramp_exec_root(&m, b"");
        assert_eq!(want.status, STATUS_TRAP, "oracle {label}");
        assert_eq!(
            want.trap,
            Some(temen_runtime::temen_kernel::Trap::IndirectCallType),
            "oracle {label}"
        );

        let bytes = temen_encode::encode_module(&m);
        let opened = temen_coop_open(
            bytes.as_ptr(),
            bytes.len(),
            core::ptr::null(),
            0,
            0,
            core::ptr::null(),
            0,
            COOP_LEAF_OFF,
        );
        assert_eq!(opened, 0, "open {label}");
        let (_, tierups, _) = drive_coop_b2_session_allow_trap_counting(&m);
        assert!(tierups >= 1, "{label}: call.dyn leaf must run emitted");
        assert_eq!(temen_status(), STATUS_TRAP, "{label} status");
        let trap = unsafe { std::slice::from_raw_parts(temen_trap_ptr(), temen_trap_len()) };
        assert_eq!(
            std::str::from_utf8(trap).unwrap(),
            "IndirectCallType",
            "{label}: emitted call.dyn must report IndirectCallType, not Unreachable (#2409)"
        );
        temen_coop_close();
    }
}

/// #2326: a §22 unit that takes a funcref to its own non-entry function (`ref.func 1`) must:
/// 1. lower `ref.func 1` to the unit's reserved dispatch-table slot (not base module decoy `func 1`),
/// 2. mirror that slot to the unit's exported `f1` (not `f0`) in the shared wasm table, so emitted
///    `call.dyn` from both inside the unit and from the host module dispatches `unit.f1` (`x + 42`),
///    not the host's decoy `f1` (`x + 1000`).
#[test]
fn unit_own_ref_func_and_non_entry_slot_dispatch_match_oracle() {
    let _g = ffi_guard();
    let unit_src = r#"memory 16
func () -> (i32) {
block 0 () {
  vf = ref.func 1
  return vf
  }
}
func (i64) -> (i64) {
block 0 (vx: i64) {
  vk = i64.const 42
  vr = i64.add vx vk
  return vr
  }
}
"#;
    let unit_m = temen_text::parse_module(unit_src).expect("parse unit");
    temen_verify::verify_module(&unit_m).expect("verify unit");
    let blob = temen_encode::encode_module(&unit_m);
    let blob_len = blob.len();

    let (_, jit_h) = onramp_out_jit_handles();
    // Host module: func 1 is a decoy (i64) -> (i64) returning x + 1000!
    // Entry compiles & installs the unit, calls its installed entry (which returns `ref.func 1`
    // from the unit) via emitted `call.dyn`, then calls THAT returned funcref (pointing at the
    // unit's `f1` slot!) via emitted `call.dyn` with argument 5 -> must return 47, never 1005.
    let guest_src = format!(
        r#"memory 16
import 0 "vm_jit_compile" (i64, i64) -> (i64)
func () -> (i64) {{
block 0 () {{
  vp = i64.const 20480
  vl = i64.const {blob_len}
  vh = call.import 0 (vp, vl)
  vjit = i32.const {jit_h}
  vs64 = call.cap 9 3 (i64) -> (i64) vjit (vh)
  vr = call 2 (vs64)
  return vr
  }}
}}
func (i64) -> (i64) {{
block 0 (vx: i64) {{
  vk = i64.const 1000
  vr = i64.add vx vk
  return vr
  }}
}}
func (i64) -> (i64) {{
block 0 (vs64: i64) {{
  vs = i32.wrap_i64 vs64
  vfn = call.dyn () -> (i32) vs ()
  vx = i64.const 5
  vr = call.dyn (i64) -> (i64) vfn (vx)
  return vr
  }}
}}
export 0 func "_start" 0
"#
    );
    let mut m = temen_text::parse_module(&guest_src).expect("parse guest");
    m.data.push(temen_ir::Data {
        offset: 20480,
        readonly: false,
        bytes: blob,
    });
    temen_verify::verify_module(&m).expect("verify guest");
    let want = onramp_exec_root(&m, b"");
    assert_eq!(want.status, STATUS_OK, "oracle status");
    assert_eq!(
        want.value, 47,
        "oracle must call unit.f1 (5 + 42), not decoy (1005)"
    );

    let bytes = temen_encode::encode_module(&m);
    let opened = temen_coop_open(
        bytes.as_ptr(),
        bytes.len(),
        core::ptr::null(),
        0,
        0,
        core::ptr::null(),
        0,
        COOP_LEAF_OFF,
    );
    assert_eq!(opened, 0, "open");
    let (d, tierups, invokes) = drive_coop_b2_session_allow_trap_counting(&m);
    assert_eq!(temen_status(), STATUS_OK, "emitted status");
    assert_eq!(
        temen_coop_value(),
        47,
        "emitted call.dyn through unit's ref.func 1 must return 47, not decoy 1005 (#2326)"
    );
    assert!(tierups >= 1, "func 2 must run emitted");
    assert_eq!(invokes, 0, "both calls ran via shared-table call.dyn");
    assert!(
        d.bounces().is_empty(),
        "unit f0 and unit f1 must dispatch natively in the shared table without bouncing, got {:?}",
        d.bounces()
    );
    temen_coop_close();
}

/// #2910: abandoning a reactor frame mid-run (driver throws or calls `temen_coop_close` before
/// DONE/TRAP) must finalize the abandoned frame cleanly and leave the reactor intact for subsequent
/// frames (never trapping `ThreadFault` or stranding the window).
#[test]
fn abandoned_reactor_frame_recovers_on_next_frame() {
    let _g = ffi_guard();
    reactor_open(BOUNCE);
    // Run frame 0 cleanly as baseline.
    let (st0, hash0) = reactor_frame(true);
    assert_eq!(st0, STATUS_OK);

    // Begin frame 1, pump once to surface its emitted TIERUP, then abandon it via temen_coop_close.
    assert_eq!(temen_onramp_frame_begin(1, 0), 0);
    let ev = temen_coop_run();
    assert_eq!(ev, COOP_RUN_TIERUP, "frame 1 should pause on emitted tick");
    temen_coop_close();

    // Frame 2 must start and finish cleanly with the reactor's window intact!
    let (st2, hash2) = reactor_frame(true);
    assert_eq!(st2, STATUS_OK, "frame after abandoned frame must succeed");
    assert_ne!(
        hash2, 0,
        "frame 2 presented valid pixels (baseline {hash0})"
    );

    // Also test abandoning by directly opening the next frame without explicit temen_coop_close.
    assert_eq!(temen_onramp_frame_begin(1, 0), 0);
    assert_eq!(temen_coop_run(), COOP_RUN_TIERUP);
    let (st3, _) = reactor_frame(true);
    assert_eq!(
        st3, STATUS_OK,
        "frame_begin replacing an abandoned frame must succeed"
    );
    temen_onramp_close();
}

/// #1773: `vcpu.tls.get` and `vcpu.tls.set` compile in `temen-wasm-jit` (`ENV_TLS_OFF`) and stay
/// synchronized across emitted entry, cross-tier bounces into interpreter functions, return, and
/// multiple cooperative threads.
#[test]
fn emitted_vcpu_tls_roundtrips_across_bounces_and_threads() {
    let _g = ffi_guard();
    let m = temen_text::parse_module(
        r#"
memory 16
func () -> (i64) {
block 0 () {
  vr = i64.const 555
  vcpu.tls.set vr
  vs1 = i64.const 10
  vs2 = i64.const 20
  vz = i64.const 0
  t1 = thread.spawn 1 vz vs1
  t2 = thread.spawn 1 vz vs2
  st1, r1 = thread.join t1
  st2, r2 = thread.join t2
  vr2 = vcpu.tls.get
  s1 = i64.add r1 r2
  s2 = i64.add s1 vr2
  return s2
}
}
func (i64, i64) -> (i64) {
block 0 (vsp: i64, vseed: i64) {
  vcpu.tls.set vseed
  ve = call 2 ()
  vt = vcpu.tls.get
  vr = i64.add ve vt
  return vr
}
}
func () -> (i64) {
block 0 () {
  v0 = vcpu.tls.get
  v3 = i64.const 3
  v1 = i64.add v0 v3
  vcpu.tls.set v1
  vb = call 3 ()
  v2 = vcpu.tls.get
  vk = i64.const 100
  v4 = i64.add v2 vk
  vcpu.tls.set v4
  v5 = i64.add v4 vb
  return v5
}
}
func () -> (i64) {
block 0 () {
  ; Force f3 to stay on the interpreter via thread.join-free? Use a trivial atomic.wait?
  ; Better: `fma` is interpreter-only in wasm-jit, so f2 (emitted) MUST bounce to f3!
  v0 = vcpu.tls.get
  vf1 = f64.const 1.0
  vf2 = f64.const 2.0
  vf3 = f64.const 3.0
  _vf = f64.fma vf1 vf2 vf3
  v2 = i64.const 2
  v1 = i64.mul v0 v2
  vcpu.tls.set v1
  return v0
}
}
"#,
    )
    .expect("parse");
    temen_verify::verify_module(&m).expect("verify");
    let bytes = temen_encode::encode_module(&m);
    let expected = onramp_exec_root(&m, &[]);
    // t1: seed=10 -> f2 sets 13 -> f3 returns 13 & sets 26 -> f2 sets 126 & returns 139 -> f1 returns 265
    // t2: seed=20 -> f2 sets 23 -> f3 returns 23 & sets 46 -> f2 sets 146 & returns 169 -> f1 returns 315
    // root: 265 + 315 + 555 = 1135
    assert_eq!(expected.status, STATUS_OK);
    assert_eq!(expected.value, 1135);

    temen_coop_set_hotness(0, 0);
    let opened = temen_coop_open(
        bytes.as_ptr(),
        bytes.len(),
        core::ptr::null(),
        0,
        0,
        core::ptr::null(),
        0,
        COOP_LEAF_OFF,
    );
    assert_eq!(opened, 0, "open");
    let (d, tierups, _invokes) = drive_coop_b2_session_allow_trap_counting(&m);
    temen_coop_reset_hotness();
    assert_eq!(temen_status(), STATUS_OK, "emitted status");
    assert_eq!(
        temen_coop_value(),
        1135,
        "emitted vcpu.tls across bounces and threads must match interpreter oracle"
    );
    assert!(tierups >= 2, "both threads must tier up f2, got {tierups}");
    assert!(
        d.bounces().contains(&3),
        "emitted f2 must bounce to interpreter-only f3, got {:?}",
        d.bounces()
    );
    temen_coop_close();
}

/// #2688: `temen_coop_bounce_slots(target)` packs `(in_slots << 16) | out_slots` for an active
/// TIERUP session so `windowTier` copies only the live argument/result slots instead of the full
/// `XCALL_MAX_SLOTS * 8` scratch buffer.
#[test]
fn coop_bounce_slots_packs_exact_counts() {
    let _g = ffi_guard();
    let m = temen_text::parse_module(
        r#"
memory 16
func () -> (i64) {
block 0 () {
  v0 = i64.const 7
  v1 = call 1 (v0)
  return v1
}
}
func (i64) -> (i64) {
block 0 (vx: i64) {
  va, vb = call 2 (vx, vx, vx)
  vr = i64.add va vb
  return vr
}
}
func (i64, i64, i64) -> (i64, i64) {
block 0 (a: i64, b: i64, c: i64) {
  vf1 = f64.const 1.0
  vf2 = f64.const 2.0
  vf3 = f64.const 3.0
  _vf = f64.fma vf1 vf2 vf3
  s = i64.add a b
  return s, c
}
}
"#,
    )
    .expect("parse");
    temen_verify::verify_module(&m).expect("verify");
    let bytes = temen_encode::encode_module(&m);
    temen_coop_set_hotness(0, 0);
    assert_eq!(
        temen_coop_open(
            bytes.as_ptr(),
            bytes.len(),
            core::ptr::null(),
            0,
            0,
            core::ptr::null(),
            0,
            COOP_LEAF_OFF,
        ),
        0
    );
    let ev = temen_coop_run();
    assert_eq!(ev, COOP_RUN_TIERUP);
    assert_eq!(temen_coop_func(), 1);
    assert_eq!(temen_coop_bounce_slots(0), 1);
    assert_eq!(temen_coop_bounce_slots(1), (1 << 16) | 1);
    assert_eq!(temen_coop_bounce_slots(2), (3 << 16) | 2);
    temen_coop_reset_hotness();
    temen_coop_close();
}

/// #2290: both a root-leaf coop session (`COOP_LEAF_ROOT | COOP_LEAF_SUSPENDS`) and a warm-coop
/// session (`temen_warm_coop_prepare`, region mode and leaf mode) must emit granted child modules
/// (`modules: Some(module_emitter(...))`) so children tier up into their own emitted wasm instead
/// of falling back to the interpreter.
#[test]
fn coop_root_leaf_and_warm_coop_emit_granted_child_modules() {
    let _g = instantiator_guard();
    let worker = temen_text::parse_module(
        r#"memory 17
func (i64) -> (i64) {
block 0 (v0: i64) {
  v5 = i64.const 5
  vr = call 1 (v5)
  return vr
}
}
func (i64) -> (i64) {
block 0 (vx: i64) {
  v5 = i64.const 5
  vm = i64.mul vx v5
  v1 = i64.const 1
  va = i64.add vm v1
  return va
}
}
"#,
    )
    .expect("parse worker");
    let root = temen_text::parse_module(
        r#"memory 17
data ro 40960 "instantiator"
data ro 40976 "budget"
data ro 40984 "worker"
func () -> (i64) {
block 0 () {
  vip = i64.const 40960
  vil = i64.const 12
  vinst = self.resolve vip vil
  vbp = i64.const 40976
  vbl = i64.const 6
  vb = self.resolve vbp vbl
  vwp = i64.const 40984
  vwl = i64.const 6
  vw = self.resolve vwp vwl
  vrec = i64.const 49152
  vw0 = i64.const -4294967296
  i64.store vrec vw0
  i32.store vrec vw offset=8
  i32.store vrec vb offset=12
  vw6 = i64.const 4294967295
  i64.store vrec vw6 offset=48
  vh = call.cap 6 0 (i64) -> (i32) vinst (vrec)
  _st, vj = call.cap 6 1 (i32) -> (i64, i64) vinst (vh)
  vh2 = call.cap 6 0 (i64) -> (i32) vinst (vrec)
  _st2, vj2 = call.cap 6 1 (i32) -> (i64, i64) vinst (vh2)
  vsum = i64.add vj vj2
  return vsum
}
}
"#,
    )
    .expect("parse root");
    temen_verify::verify_module(&worker).expect("verify worker");
    temen_verify::verify_module(&root).expect("verify root");
    let root_bytes = temen_encode::encode_module(&root);

    // 1. Root-leaf coop session (`COOP_LEAF_ROOT | COOP_LEAF_SUSPENDS`):
    //    Root is accepted as a suspending leaf (program 0, leaf=1); spawning `"worker"` twice
    //    emits program 1 and runs both child spawns emitted (also exercising the shared-Programs
    //    second-spawn lookup in `leaf_emitter`).
    stage_child_program("worker", worker.clone());
    assert_eq!(
        temen_coop_open(
            root_bytes.as_ptr(),
            root_bytes.len(),
            core::ptr::null(),
            0,
            0,
            core::ptr::null(),
            0,
            COOP_LEAF_ROOT | COOP_LEAF_SUSPENDS,
        ),
        0,
        "root-leaf open (status {})",
        temen_status()
    );
    assert!(
        temen_coop_program_wasm_len(0) > 0 && temen_coop_wasm_len() == 0,
        "root must open as a leaf"
    );
    let mut root_leaf_driver = CoopB2Driver::new();
    let mut suspended: Option<Suspended> = None;
    let mut child_tierups = 0usize;
    loop {
        match temen_coop_run() {
            COOP_RUN_TIERUP => {
                let m = temen_coop_module();
                if m == 0 {
                    assert_eq!(temen_coop_program_leaf(0), 1);
                    suspended = root_leaf_driver.enter_leaf();
                } else {
                    child_tierups += 1;
                    assert!(
                        temen_coop_program_wasm_len(m) > 0,
                        "granted child module {m} must have emitted wasm"
                    );
                    match service_coop_on_wasmi(1) {
                        Ok(res) => temen_coop_deliver(res.as_ptr(), res.len()),
                        Err(code) => temen_coop_deliver_trap(code),
                    }
                }
            }
            COOP_RUN_RESUME => {
                let s = suspended.take().expect("suspended root leaf");
                suspended = root_leaf_driver.resume_leaf(s);
            }
            COOP_RUN_DONE => break,
            ev => panic!(
                "unexpected root-leaf event {ev} (status {})",
                temen_status()
            ),
        }
    }
    assert_eq!((temen_status(), temen_coop_value()), (STATUS_OK, 52));
    assert_eq!(
        child_tierups, 2,
        "both spawns of granted child must tier up under root-leaf coop"
    );
    temen_coop_close();

    // 2. Warm-coop session (region mode `COOP_LEAF_OFF` AND leaf mode `COOP_LEAF_ROOT | COOP_LEAF_SUSPENDS`):
    let warm = temen_text::parse_module(
        r#"memory 17
data ro 40960 "instantiator"
data ro 40976 "budget"
data ro 40984 "worker"
func (i64) -> (i64) {
block 0 (vsp: i64) {
  vz = i64.const 0
  return vz
}
}
func (i64) -> (i64) {
block 0 (vsp: i64) {
  vip = i64.const 40960
  vil = i64.const 12
  vinst = self.resolve vip vil
  vbp = i64.const 40976
  vbl = i64.const 6
  vb = self.resolve vbp vbl
  vwp = i64.const 40984
  vwl = i64.const 6
  vw = self.resolve vwp vwl
  vrec = i64.const 49152
  vw0 = i64.const -4294967296
  i64.store vrec vw0
  i32.store vrec vw offset=8
  i32.store vrec vb offset=12
  vw6 = i64.const 4294967295
  i64.store vrec vw6 offset=48
  vh = call.cap 6 0 (i64) -> (i32) vinst (vrec)
  _st, vj = call.cap 6 1 (i32) -> (i64, i64) vinst (vh)
  v1 = call 2 (vj)
  return v1
}
}
func (i64) -> (i64) {
block 0 (vx: i64) {
  v10 = i64.const 10
  vr = i64.add vx v10
  return vr
}
}
export 0 func "warmup" 0
export 1 func "eval_run" 1
"#,
    )
    .expect("parse warm");
    temen_verify::verify_module(&warm).expect("verify warm");
    let warm_bytes = temen_encode::encode_module(&warm);

    for mode in [COOP_LEAF_OFF, COOP_LEAF_ROOT | COOP_LEAF_SUSPENDS] {
        assert!(
            temen_warm_open(warm_bytes.as_ptr(), warm_bytes.len()) > 0,
            "warm open"
        );
        assert_eq!(
            temen_warm_coop_open(0, mode),
            0,
            "warm coop open mode={mode}"
        );
        stage_child_program("worker", worker.clone());
        assert_eq!(
            temen_warm_coop_prepare(core::ptr::null(), 0),
            0,
            "warm coop prepare mode={mode} (status {})",
            temen_status()
        );
        let mut drv = CoopB2Driver::new();
        let mut susp: Option<Suspended> = None;
        let mut warm_child_tierups = 0usize;
        loop {
            match temen_coop_run() {
                COOP_RUN_TIERUP => {
                    let m = temen_coop_module();
                    if m == 0 && temen_coop_program_leaf(0) != 0 {
                        susp = drv.enter_leaf();
                    } else if m == 0 {
                        drv.service_tierup(1);
                    } else {
                        warm_child_tierups += 1;
                        assert!(
                            temen_coop_program_wasm_len(m) > 0,
                            "warm-coop mode={mode}: granted child module {m} must have emitted wasm"
                        );
                        match service_coop_on_wasmi(1) {
                            Ok(res) => temen_coop_deliver(res.as_ptr(), res.len()),
                            Err(code) => temen_coop_deliver_trap(code),
                        }
                    }
                }
                COOP_RUN_RESUME => {
                    let s = susp.take().expect("suspended warm leaf");
                    susp = drv.resume_leaf(s);
                }
                COOP_RUN_DONE => break,
                ev => panic!(
                    "unexpected warm-coop event {ev} mode={mode} (status {})",
                    temen_status()
                ),
            }
        }
        assert_eq!(
            (temen_status(), temen_coop_value()),
            (STATUS_OK, 36),
            "warm-coop mode={mode}: worker(26) + 10 = 36"
        );
        assert_eq!(
            warm_child_tierups, 1,
            "warm-coop mode={mode} must emit and tier up granted child module"
        );
        temen_warm_close();
    }
}

/// `#3357`: runs the exact portable `temen_parity::probes` matrix across `BrowserCoop`,
/// `BrowserWasmJit`, `BrowserFreezeWasmJit`, and `BrowserWarm` and enforces
/// `temen_parity::compat::browser_mechanic_exception` bidirectionally. The identical function also
/// runs compiled to `wasm32-unknown-unknown` inside Node (`wasm32 differential`) and Chromium
/// (`real-browser`) via `temen_compat_run_all`.
#[test]
fn browser_compat_suite_matches_manifest_3357() {
    match temen_browser::compat_runner::run_browser_compat_suite() {
        Ok(summary) => eprintln!("{summary}"),
        Err(msg) => panic!("{msg}"),
    }
}

/// `#3508`: real `wasmi` emitted-wasm verification over SoftMMU PTEs for a guest that grows its
/// window (`AddressSpace.map`), protects a page read-only (`AddressSpace.protect`), reads the RO
/// page and writes the grown page from an emitted leaf (non-vacuous `tierups >= 1`), and traps
/// `MemoryFault` if the emitted leaf writes the RO page.
#[test]
fn softmmu_grow_and_ro_guard_emitted_3508() {
    let _g = ffi_guard();
    let (_out_h, mem_h) = onramp_out_mem_handles();
    let make_src = |write_ro: bool| {
        let store_target = if write_ro { "32768" } else { "65552" };
        format!(
            r#"memory 16
data 32768 "ABCD"
func () -> (i64) {{
block 0 () {{
  vas = i32.const {mem_h}
  voff = i64.const 65536
  vlen = i64.const 65536
  vprot = i32.const 3
  vr0 = call.cap 3 0 (i64, i64, i32) -> (i64) vas (voff, vlen, vprot)
  vro_off = i64.const 32768
  vro_len = i64.const 16384
  vro = i32.const 1
  vr1 = call.cap 3 2 (i64, i64, i32) -> (i64) vas (vro_off, vro_len, vro)
  vaddr = i64.const {store_target}
  vgot = call 1 (vaddr, vro_off)
  vs = i64.add vr0 vr1
  vout = i64.add vs vgot
  return vout
  }}
}}
func (i64, i64) -> (i64) {{
block 0 (vdst: i64, vro: i64) {{
  vmark = i64.const 424242
  i64.store vdst vmark
  vl = i64.load vdst
  vr = i32.load8_u vro
  vr64 = i64.extend_i32_u vr
  vsum = i64.add vl vr64
  return vsum
  }}
}}
export 0 func "_start" 0
"#
        )
    };
    for &write_ro in &[false, true] {
        let src = make_src(write_ro);
        let m = temen_text::parse_module(&src).expect("parse");
        temen_verify::verify_module(&m).expect("verify");
        let bytes = temen_encode::encode_module(&m);
        let want = onramp_exec_root(&m, b"");
        let opened = temen_coop_open(
            bytes.as_ptr(),
            bytes.len(),
            core::ptr::null(),
            0,
            0,
            core::ptr::null(),
            0,
            0,
        );
        assert_eq!(opened, 0, "coop open failed (write_ro={write_ro})");
        let (_d, tierups) = drive_coop_b2_session_allow_trap(&m);
        assert!(
            tierups >= 1,
            "write_ro={write_ro}: leaf must actually execute emitted on wasmi SoftMMU"
        );
        assert_eq!(
            temen_status(),
            want.status,
            "write_ro={write_ro}: status parity with oracle"
        );
        if !write_ro {
            assert_eq!(
                temen_coop_value(),
                424242 + i64::from(b'A'),
                "grown write + RO read must return exact sum"
            );
            assert_eq!(temen_coop_value(), want.value);
        }
        temen_coop_close();
    }
}

/// `#1997`: emitted wasm-JIT draws, refills, and refunds fuel from the task's `FuelCell` /
/// `BudgetTree` across slices and cross-tier bounces (`emitted -> env.call_interp -> emitted`),
/// trapping `OutOfFuel` at the exact same safepoint as the bytecode interpreter oracle (including
/// for detached children under a tight `Budget` fuel ceiling).
#[test]
fn budget_chain_fuel_parity_and_reentrant_bounce_1997() {
    use temen_runtime::{
        compile_bytecode, CoopPump, Hotness, ProgramEmit, PumpStep, RunConfig, TierUpConfig,
    };

    // f0: calls f1(30). f1 loops 30 times, bouncing to interpreted helper f2 (which resolves a
    // name and runs an inner loop) every 6 iterations.
    let src = r#"memory 16
data ro 40960 "stdout"
func () -> (i64) {
block 0 () {
  vn = i64.const 30
  vr = call 1 (vn)
  return vr
  }
}
func (i64) -> (i64) {
block 0 (vn: i64) {
  vz = i64.const 0
  br 1 (vn, vz, vz)
  }
block 1 (vn1: i64, vi: i64, vacc: i64) {
  vdone = i64.ge_u vi vn1
  br_if vdone 5 (vacc) 2 (vn1, vi, vacc)
  }
block 2 (vn2: i64, vi2: i64, vacc2: i64) {
  v6 = i64.const 6
  vr = i64.rem_u vi2 v6
  vz = i64.const 0
  vis = i64.eq vr vz
  br_if vis 3 (vn2, vi2, vacc2) 4 (vn2, vi2, vacc2)
  }
block 3 (vn3: i64, vi3: i64, vacc3: i64) {
  vb = call 2 (vi3)
  va2 = i64.add vacc3 vb
  br 4 (vn3, vi3, va2)
  }
block 4 (vn4: i64, vi4: i64, va: i64) {
  v1 = i64.const 1
  vnext = i64.add vi4 v1
  va3 = i64.add va v1
  br 1 (vn4, vnext, va3)
  }
block 5 (vout: i64) {
  return vout
  }
}
func (i64) -> (i64) {
block 0 (vx: i64) {
  vp = i64.const 40960
  vl = i64.const 6
  _h = self.resolve vp vl
  v2 = i64.const 2
  vr = i64.add vx v2
  return vr
  }
}
"#;
    let m = temen_text::parse_module(src).expect("parse");
    temen_verify::verify_module(&m).expect("verify");
    let eng = compile_bytecode(&m).expect("compile");

    // Measure exact oracle fuel threshold by binary-searching the bytecode interpreter.
    let run_oracle = |fuel: u64| -> temen_kernel::ContextExit {
        let mut cfg = RunConfig::default();
        cfg.limits.fuel = fuel;
        let mut pump = CoopPump::new(eng.clone(), 0, &[], cfg).expect("oracle pump");
        match pump.run_clockless() {
            PumpStep::Done(out) => out.exit,
            _ => panic!("oracle must finish"),
        }
    };
    let full = run_oracle(10_000);
    let temen_kernel::ContextExit::Returned(ref want_vals) = full else {
        panic!("oracle must return cleanly: {full:?}");
    };
    let mut lo = 1u64;
    let mut hi = 500u64;
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        if matches!(run_oracle(mid), temen_kernel::ContextExit::Returned(_)) {
            hi = mid;
        } else {
            lo = mid + 1;
        }
    }
    let exact_fuel = lo;
    assert_eq!(
        run_oracle(exact_fuel - 1),
        temen_kernel::ContextExit::Trapped(temen_kernel::Trap::OutOfFuel),
        "oracle must trap OutOfFuel at exact_fuel - 1 = {}",
        exact_fuel - 1
    );
    assert_eq!(
        run_oracle(exact_fuel),
        temen_kernel::ContextExit::Returned(want_vals.clone()),
        "oracle must succeed at exact_fuel = {exact_fuel}"
    );

    // Compile module to real wasm-JIT with B2 cross-tier bounces and drive on wasmi using a tiny
    // slice cap (7 units) to force multiple refills + pre/post-bounce refunds!
    let page_log2 = temen_mem::host_page_size().trailing_zeros() as u8;
    let (wasm, eligible) = temen_wasm_jit::compile_module_tierup_b2_paged(
        &m,
        false,
        4,
        page_log2,
        temen_wasm_jit::BounceHost::default(),
    )
    .expect("emit B2 paged");
    assert!(
        eligible[1] && !eligible[2],
        "f1 emitted, f2 interpreted: {eligible:?}"
    );

    let run_emitted = |fuel: u64,
                       slice_cap: u64|
     -> (temen_kernel::ContextExit, usize, usize, usize) {
        let mut cfg = RunConfig::default();
        cfg.limits.fuel = fuel;
        let tierup = TierUpConfig {
            root_fallback: None,
            root: ProgramEmit {
                eligible: eligible.clone().into(),
                page_checked: true,
                parks: false,
                hot: Hotness {
                    per_call: 0,
                    window: 0,
                },
            },
            leaf: None,
            modules: None,
            linked: None,
        };
        let mut pump =
            CoopPump::new_with_tierup(eng.clone(), 0, &[], cfg, tierup).expect("emitted pump");

        struct Host {
            pump: *mut CoopPump,
            fuel_global: Option<wasmi::Global>,
            mem: Option<wasmi::Memory>,
            slice_cap: u64,
            armed: i64,
            active: bool,
            last_trap: Option<i32>,
            bounces: usize,
            refills: usize,
        }

        let engine = wasmi::Engine::default();
        let module = wasmi::Module::new(&engine, &wasm).expect("wasmi module");
        let mut store = wasmi::Store::new(
            &engine,
            Host {
                pump: core::ptr::null_mut(),
                fuel_global: None,
                mem: None,
                slice_cap,
                armed: 0,
                active: false,
                last_trap: None,
                bounces: 0,
                refills: 0,
            },
        );
        let mem = wasmi::Memory::new(&mut store, wasmi::MemoryType::new(16, None)).unwrap();
        let tbl = wasmi::Table::new(
            &mut store,
            wasmi::TableType::new(wasmi::core::ValType::FuncRef, 16, None),
            wasmi::Val::FuncRef(wasmi::FuncRef::null()),
        )
        .unwrap();
        store.data_mut().mem = Some(mem);

        let mut linker = wasmi::Linker::<Host>::new(&engine);
        linker.define("env", "memory", mem).unwrap();
        linker
            .define("env", "__indirect_function_table", tbl)
            .unwrap();
        linker
            .func_wrap(
                "env",
                "trap",
                |mut c: wasmi::Caller<'_, Host>, code: i32| {
                    if code == 11 {
                        let fg = c.data().fuel_global.unwrap();
                        let cap = c.data().slice_cap;
                        let pump = unsafe { &mut *c.data().pump };
                        c.data_mut().armed = 0;
                        c.data_mut().active = false;
                        if let Ok(Some(more)) = pump.refill_emitted_fuel(cap, 0) {
                            c.data_mut().refills += 1;
                            c.data_mut().armed = more as i64;
                            c.data_mut().active = true;
                            fg.set(&mut c, wasmi::Val::I64(more as i64)).unwrap();
                            return;
                        }
                    }
                    c.data_mut().last_trap = Some(code);
                },
            )
            .unwrap();
        linker
            .func_wrap(
                "env",
                "call_interp",
                |mut c: wasmi::Caller<'_, Host>,
                 target: i32,
                 args_ptr: i32|
                 -> Result<(), wasmi::Error> {
                    let fg = c.data().fuel_global.unwrap();
                    if c.data().active {
                        let cur = fg.get(&c).i64().unwrap_or(0);
                        let rem = cur.max(0) as u64;
                        c.data_mut().active = false;
                        c.data_mut().armed = 0;
                        let pump = unsafe { &mut *c.data().pump };
                        pump.refund_emitted_fuel(rem);
                    }
                    let mem = c.data().mem.unwrap();
                    let mut raw = [0u8; 64];
                    mem.read(&c, args_ptr as usize, &mut raw).unwrap();
                    let mut io = [0i64; 8];
                    for i in 0..8 {
                        io[i] = i64::from_le_bytes(raw[i * 8..(i + 1) * 8].try_into().unwrap());
                    }
                    let pump = unsafe { &mut *c.data().pump };
                    c.data_mut().bounces += 1;
                    match pump.bounce(target as u32, &mut io, None) {
                        Ok(Some(_)) => {
                            for i in 0..8 {
                                raw[i * 8..(i + 1) * 8].copy_from_slice(&io[i].to_le_bytes());
                            }
                            mem.write(&mut c, args_ptr as usize, &raw).unwrap();
                            let cap = c.data().slice_cap;
                            let drawn = pump.draw_emitted_fuel(cap).unwrap_or(-1i64 as u64) as i64;
                            c.data_mut().armed = drawn;
                            c.data_mut().active = drawn >= 0;
                            fg.set(&mut c, wasmi::Val::I64(drawn)).unwrap();
                            Ok(())
                        }
                        _ => Err(wasmi::Error::new("bounce trap")),
                    }
                },
            )
            .unwrap();

        let inst = linker
            .instantiate(&mut store, &module)
            .unwrap()
            .start(&mut store)
            .unwrap();
        let fg = inst.get_global(&store, "fuel").unwrap();
        let mg = inst.get_global(&store, "mapped").unwrap();
        let psg = inst.get_global(&store, "pagestate").unwrap();
        store.data_mut().fuel_global = Some(fg);

        let mut tier_hits = 0usize;
        let exit = loop {
            match pump.pump() {
                PumpStep::Done(out) => break out.exit,
                PumpStep::TierUp {
                    func, argv, mapped, ..
                } => {
                    tier_hits += 1;
                    store.data_mut().pump = &mut pump as *mut CoopPump;
                    store.data_mut().last_trap = None;
                    let (ptr, plen, cover) = pump.mem_live_pagestate().expect("pte table");
                    // SAFETY: `mem_live_pagestate` points into the active domain's live PTE table.
                    let raw = unsafe { std::slice::from_raw_parts(ptr, plen) };
                    let table = relocate_ptes_for_wasmi(raw, WIN_BASE);
                    let table_at = (WIN_BASE as usize + 65536).next_multiple_of(4);
                    mem.write(&mut store, table_at, &table).unwrap();
                    mg.set(&mut store, wasmi::Val::I64(cover.max(mapped) as i64))
                        .unwrap();
                    psg.set(&mut store, wasmi::Val::I32(table_at as i32))
                        .unwrap();
                    let drawn = pump.draw_emitted_fuel(slice_cap).unwrap() as i64;
                    store.data_mut().armed = drawn;
                    store.data_mut().active = true;
                    fg.set(&mut store, wasmi::Val::I64(drawn)).unwrap();
                    let f = inst
                        .get_func(&store, &format!("f{func}"))
                        .expect("emitted func");
                    let mut args = vec![
                        wasmi::Val::I32(WIN_BASE as i32),
                        wasmi::Val::I32(ENV_PTR as i32),
                    ];
                    for &a in argv.iter() {
                        args.push(wasmi::Val::I64(a));
                    }
                    let mut res = vec![wasmi::Val::I64(0)];
                    let call_res = f.call(&mut store, &args, &mut res);
                    if store.data().active {
                        let cur = fg.get(&store).i64().unwrap_or(0);
                        store.data_mut().active = false;
                        if cur > 0 {
                            pump.refund_emitted_fuel(cur as u64);
                        }
                    }
                    match call_res {
                        Ok(()) => {
                            let vals: Vec<i64> =
                                res.into_iter().map(|v| v.i64().unwrap()).collect();
                            pump.deliver_tierup(&vals);
                        }
                        Err(_) => {
                            let code = store.data().last_trap.unwrap_or(11);
                            let trap = temen_kernel::Trap::from_code(i64::from(code))
                                .unwrap_or(temen_kernel::Trap::OutOfFuel);
                            pump.deliver_tierup_trap(trap);
                        }
                    }
                }
                _ => panic!("unexpected pump step"),
            }
        };
        let bounces = store.data().bounces;
        let refills = store.data().refills;
        (exit, tier_hits, bounces, refills)
    };

    // Exact single-safepoint parity: exact_fuel - 1 traps OutOfFuel, exact_fuel succeeds!
    let (exit_short, hits_short, bounces_short, refills_short) = run_emitted(exact_fuel - 1, 7);
    assert_eq!(
        exit_short,
        temen_kernel::ContextExit::Trapped(temen_kernel::Trap::OutOfFuel),
        "emitted wasm-JIT must trap OutOfFuel at exact_fuel - 1 = {}",
        exact_fuel - 1
    );
    assert!(hits_short >= 1 && bounces_short >= 1 && refills_short >= 1);

    let (exit_exact, hits_exact, bounces_exact, refills_exact) = run_emitted(exact_fuel, 7);
    assert_eq!(
        exit_exact,
        temen_kernel::ContextExit::Returned(want_vals.clone()),
        "emitted wasm-JIT must succeed at exact_fuel = {exact_fuel}"
    );
    assert!(hits_exact >= 1 && bounces_exact >= 1 && refills_exact >= 1);
}

/// `#2280`: an emitted leaf (`LeafOffer { parks: true, .. }`) that busy-waits in a tight loop
/// without parking yields cleanly at its fuel slice checkpoint (`CoopPump::yield_emitted_leaf`) so
/// sibling tasks run, parks cleanly on `SIGSTOP` (`set_paused(true)`) and resumes on `SIGCONT`, and
/// terminates promptly on `SIGKILL` (`kill()`).
#[test]
fn emitted_leaf_slice_preemption_yield_pause_kill_2280() {
    use std::sync::{
        atomic::{AtomicUsize, Ordering},
        Arc,
    };
    use temen_runtime::{
        compile_bytecode, CapHandler, CoopPump, GrantKind, InitialGrant, OpParks, PumpStep,
        RunConfig, TierUpConfig,
    };

    struct PreemptCaps {
        sibling_calls: Arc<AtomicUsize>,
    }
    impl CapHandler for PreemptCaps {
        fn call(
            &self,
            _domain: temen_kernel::DomainId,
            _ctx: temen_kernel::ContextId,
            _handle: i32,
            _type_id: u32,
            op: u32,
            _args: &[i64],
            _mem: Option<&dyn temen_kernel::GuestMem>,
        ) -> temen_kernel::CapOutcome {
            if op == 1 {
                self.sibling_calls.fetch_add(1, Ordering::SeqCst);
            }
            temen_kernel::CapOutcome::Ready(vec![0])
        }
        fn host_procs_park(&self) -> OpParks {
            OpParks::OnHost
        }
    }

    // Leaf module with a non-builtin host cap call so `offer_leaf` marks `parks: true`.
    let leaf_src = r#"memory 16
data ro 40960 "ping"
func () -> (i64) {
block 0 () {
  vp = i64.const 40960
  vl = i64.const 4
  vh = self.resolve vp vl
  vr = call.cap 268435457 0 () -> (i64) vh ()
  v7 = i64.const 7
  vo = i64.add vr v7
  return vo
  }
}
"#;
    let leaf_m = temen_text::parse_module(leaf_src).expect("parse leaf");
    temen_verify::verify_module(&leaf_m).expect("verify leaf");
    let leaf_eng = compile_bytecode(&leaf_m).expect("compile leaf");

    // Part A: root `parks: true` leaf — alone fast-path (`Ok(false)`), SIGSTOP/SIGCONT, SIGKILL.
    {
        let sibling_calls = Arc::new(AtomicUsize::new(0));
        let cfg = RunConfig {
            caps: Arc::new(PreemptCaps {
                sibling_calls: Arc::clone(&sibling_calls),
            }),
            initial_grants: vec![InitialGrant {
                name: "ping".into(),
                kind: GrantKind::Host {
                    type_id: 268435457,
                    inner_handle: 1,
                },
            }],
            ..Default::default()
        };
        let tierup = TierUpConfig {
            root_fallback: None,
            root: Default::default(),
            leaf: Some(Arc::new(|o| o.module == 0 && o.parks)),
            modules: None,
            linked: None,
        };
        let mut pump =
            CoopPump::new_with_tierup(leaf_eng.clone(), 0, &[], cfg, tierup).expect("root pump");

        match pump.pump() {
            PumpStep::TierUp {
                module: 0, func: 0, ..
            } => {}
            _ => panic!("expected root leaf TierUp"),
        }
        // Fast path when alone and not paused: returns `Ok(false)` without suspending.
        assert!(
            !pump.yield_emitted_leaf().expect("alone fast-path"),
            "leaf with no peers and not paused must take zero-suspend fast path"
        );
        // SIGSTOP (`set_paused(true)`) + SIGCONT (`set_paused(false)`).
        let ctl = pump.domain_ctl();
        ctl.set_paused(true);
        assert!(
            pump.yield_emitted_leaf().expect("pause yield"),
            "paused leaf must park in `paused` queue"
        );
        assert!(
            matches!(pump.pump(), PumpStep::Idle { .. }),
            "paused leaf with no other runnable tasks must idle"
        );
        ctl.set_paused(false);
        match pump.pump() {
            PumpStep::Resume { results } => assert!(results.is_empty()),
            _ => panic!("expected PumpStep::Resume after SIGCONT"),
        }
        // SIGKILL (`ctl.kill()`) at the leaf checkpoint.
        ctl.kill();
        assert_eq!(
            pump.refill_emitted_fuel(32, 0),
            Err(temen_kernel::Trap::Killed),
            "SIGKILL must interrupt emitted leaf at its next fuel checkpoint with Trap::Killed"
        );
        pump.deliver_tierup_trap(temen_kernel::Trap::Killed);
        match pump.pump() {
            PumpStep::Done(out) => {
                assert_eq!(
                    out.exit,
                    temen_kernel::ContextExit::Trapped(temen_kernel::Trap::Killed)
                );
            }
            _ => panic!("expected Done(Killed)"),
        }
    }

    // Part B: multi-task cooperative leaf preemption — spinning child_a yields to runnable sibling
    // thread in parent!
    {
        let parent_src = r#"memory 16
data ro 40960 "instantiator"
data ro 40976 "budget"
data ro 40984 "child_a"
data ro 40992 "ping"
func () -> (i64) {
block 0 () {
  vip = i64.const 40960
  vil = i64.const 12
  vinst = self.resolve vip vil
  vbp = i64.const 40976
  vbl = i64.const 6
  vb = self.resolve vbp vbl
  vap = i64.const 40984
  val = i64.const 7
  vca = self.resolve vap val
  vrec = i64.const 49152
  vw0 = i64.const -4294967296
  i64.store vrec vw0
  i32.store vrec vca offset=8
  i32.store vrec vb offset=12
  vw6 = i64.const 4294967295
  i64.store vrec vw6 offset=48
  vha = call.cap 6 0 (i64) -> (i32) vinst (vrec)
  vz = i64.const 0
  vth = thread.spawn 1 vz vz
  _sa, vra = call.cap 6 1 (i32) -> (i64, i64) vinst (vha)
  _st, _rj = thread.join vth
  return vra
  }
}
func (i64, i64) -> (i64) {
block 0 (_sp: i64, _arg: i64) {
  vpp = i64.const 40992
  vpl = i64.const 4
  vp = self.resolve vpp vpl
  vn = i64.const 2000
  vz = i64.const 0
  br 1 (vp, vz, vn)
  }
block 1 (vp1: i32, vi: i64, vn1: i64) {
  vd = i64.ge_u vi vn1
  br_if vd 3 (vi) 2 (vp1, vi, vn1)
  }
block 2 (vp2: i32, vi2: i64, vn2: i64) {
  _r = call.cap 268435457 1 () -> (i64) vp2 ()
  v1 = i64.const 1
  vnext = i64.add vi2 v1
  br 1 (vp2, vnext, vn2)
  }
block 3 (vout: i64) {
  return vout
  }
}
"#;
        let parent_m = temen_text::parse_module(parent_src).expect("parse parent");
        temen_verify::verify_module(&parent_m).expect("verify parent");
        let parent_eng = compile_bytecode(&parent_m).expect("compile parent");

        let sibling_calls = Arc::new(AtomicUsize::new(0));
        let cfg = RunConfig {
            caps: Arc::new(PreemptCaps {
                sibling_calls: Arc::clone(&sibling_calls),
            }),
            initial_grants: vec![
                InitialGrant {
                    name: "instantiator".into(),
                    kind: GrantKind::Instantiator,
                },
                InitialGrant {
                    name: "budget".into(),
                    kind: GrantKind::Budget(temen_kernel::BudgetId::ROOT),
                },
                InitialGrant {
                    name: "ping".into(),
                    kind: GrantKind::Host {
                        type_id: 268435457,
                        inner_handle: 1,
                    },
                },
                InitialGrant {
                    name: "child_a".into(),
                    kind: GrantKind::Module(leaf_eng),
                },
            ],
            ..Default::default()
        };
        // Accept ONLY child_a (module 1, parks: true) as an emitted leaf.
        let tierup = TierUpConfig {
            root_fallback: None,
            root: Default::default(),
            leaf: Some(Arc::new(|o| o.module == 1 && o.parks)),
            modules: None,
            linked: None,
        };
        let mut pump =
            CoopPump::new_with_tierup(parent_eng, 0, &[], cfg, tierup).expect("multi pump");

        // Parent spawns child_a and sibling thread, then blocks on child_a -> child_a enters
        // TierUp while sibling thread sits in `pump.runnable`.
        match pump.pump() {
            PumpStep::TierUp {
                module: 1, func: 0, ..
            } => {}
            _ => panic!("expected child_a leaf TierUp"),
        }
        let before = sibling_calls.load(Ordering::SeqCst);
        let _ = pump.draw_emitted_fuel(32).expect("draw");
        let more = pump
            .refill_emitted_fuel(32, 0)
            .expect("refill")
            .expect("unlimited");
        assert_eq!(more, 31);
        pump.refund_emitted_fuel(more);
        assert!(
            pump.yield_emitted_leaf().expect("yield to sibling"),
            "spinning emitted leaf must yield when sibling thread is runnable"
        );

        // Next `pump.pump()` runs sibling thread (advancing `sibling_calls`), then surfaces
        // `PumpStep::Resume` for child_a!
        match pump.pump() {
            PumpStep::Resume { results } => assert!(results.is_empty()),
            _ => panic!("expected PumpStep::Resume for child_a after sibling ran"),
        }
        let after = sibling_calls.load(Ordering::SeqCst);
        assert!(
            after > before,
            "sibling thread must make progress during child_a's fuel-slice yield (before={before}, after={after})"
        );
        pump.deliver_tierup(&[7]);
        match pump.pump() {
            PumpStep::Done(out) => {
                assert_eq!(out.exit, temen_kernel::ContextExit::Returned(vec![7]));
            }
            _ => panic!("expected parent Done([7])"),
        }
    }
}
