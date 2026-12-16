//! `#3445` — 64 KiB-page, 1-level flat-PTE SoftMMU spike & benchmark emitter + `wasmi` timing.
//!
//! Emits 4 variants of a 7-kernel benchmark module (`flat`, `paged16`, `softmmu`,
//! `softmmu_aligned`), times all 4 on `wasmi` (with exact checksum parity + mirrored-ring
//! straddle & `PROT_RO`/`PROT_NONE` trap proofs), compiles real `.temen` assets (`chibicc`,
//! `lua_snapshot`, `temen-leng`) to measure `.wasm` binary size, and writes artifacts into
//! `target/softmmu_bench/` for `node browser/bench_softmmu.mjs target/softmmu_bench` (V8 TurboFan).

use std::path::Path;
use std::time::Instant;
use temen_wasm_jit::{
    compile_module_softmmu, compile_module_tierup, compile_module_tierup_paged, SOFTMMU_PAGE_SIZE,
    SOFTMMU_PTE_READ, SOFTMMU_PTE_RW,
};
use wasmi::{Caller, Engine, Linker, Memory, MemoryType, Module as WModule, Store, Val};

const WIN_LOG2: u8 = 24; // 16 MiB virtual window (256 × 64 KiB pages)
const WIN_SIZE: u64 = 1u64 << WIN_LOG2;
const NUM_PAGES: usize = (WIN_SIZE / SOFTMMU_PAGE_SIZE) as usize;
const ENV_PTR: u32 = 1024;
const WIN_BASE: u32 = 0x1_0000; // 64 KiB aligned
const TABLE_BASE: u32 = WIN_BASE + WIN_SIZE as u32; // PTE / pagestate table right after window

/// 8 benchmark kernels (all in-subset, trap-free when offset above 64 KiB guard page):
/// - f0(n, mask): compute-only arithmetic loop (zero memory ops)
/// - f1(n, mask): seq_load (sequential i64.load across [64 KiB .. 64 KiB + (mask+1)*8))
/// - f2(n, mask): seq_store (sequential i64.store)
/// - f3(n, base): struct_heap (64-byte 8-field struct loop over 4 MiB = 65536 nodes; 4 loads + 4 stores/iter)
/// - f4(n, base): bulk_stream (256 KiB mem.fill + 256 KiB mem.copy per iter)
/// - f5(n, mask): rand_load (LCG random i64.load across 8 MiB)
/// - f6(n, head): ptr_chase (dependent linked-list hop `cur = load(cur)` across 2 MiB)
/// - f7(addr, val): straddle_rw (unaligned i64.store + i64.load at arbitrary `addr`, for mirrored ring + fault tests)
const KERNELS_SRC: &str = r#"memory 24
func (i64, i64) -> (i64) {
block 0 (vn: i64, vseed: i64) {
  vz = i64.const 0
  br 1(vz, vseed, vn)
}
block 1 (vi: i64, vx: i64, vn1: i64) {
  vc = i64.lt_u vi vn1
  br_if vc 2(vi, vx, vn1) 3(vx)
}
block 2 (vi2: i64, vx2: i64, vn2: i64) {
  va = i64.const 6364136223846793005
  vcadd = i64.const 1442695040888963407
  vm = i64.mul vx2 va
  vx3 = i64.add vm vcadd
  vsh = i64.const 17
  vr = i64.shr_u vx3 vsh
  vx4 = i64.xor vx3 vr
  v1 = i64.const 1
  vi3 = i64.add vi2 v1
  br 1(vi3, vx4, vn2)
}
block 3 (vres: i64) {
  return vres
}
}
func (i64, i64) -> (i64) {
block 0 (vn: i64, vmask: i64) {
  vz = i64.const 0
  br 1(vz, vz, vn, vmask)
}
block 1 (vi: i64, vacc: i64, vn1: i64, vm1: i64) {
  vc = i64.lt_u vi vn1
  br_if vc 2(vi, vacc, vn1, vm1) 3(vacc)
}
block 2 (vi2: i64, vacc2: i64, vn2: i64, vm2: i64) {
  vidx = i64.and vi2 vm2
  v8192 = i64.const 8192
  vidx2 = i64.add vidx v8192
  v3 = i64.const 3
  vaddr = i64.shl vidx2 v3
  vv = i64.load vaddr
  vacc3 = i64.add vacc2 vv
  v1 = i64.const 1
  vi3 = i64.add vi2 v1
  br 1(vi3, vacc3, vn2, vm2)
}
block 3 (vres: i64) {
  return vres
}
}
func (i64, i64) -> (i64) {
block 0 (vn: i64, vmask: i64) {
  vz = i64.const 0
  br 1(vz, vz, vn, vmask)
}
block 1 (vi: i64, vacc: i64, vn1: i64, vm1: i64) {
  vc = i64.lt_u vi vn1
  br_if vc 2(vi, vacc, vn1, vm1) 3(vacc)
}
block 2 (vi2: i64, vacc2: i64, vn2: i64, vm2: i64) {
  vidx = i64.and vi2 vm2
  v8192 = i64.const 8192
  vidx2 = i64.add vidx v8192
  v3 = i64.const 3
  vaddr = i64.shl vidx2 v3
  i64.store vaddr vi2
  vacc3 = i64.add vacc2 vidx
  v1 = i64.const 1
  vi3 = i64.add vi2 v1
  br 1(vi3, vacc3, vn2, vm2)
}
block 3 (vres: i64) {
  return vres
}
}
func (i64, i64) -> (i64) {
block 0 (vn: i64, vbase: i64) {
  vz = i64.const 0
  br 1(vz, vz, vn, vbase)
}
block 1 (vi: i64, vacc: i64, vn1: i64, vb1: i64) {
  vc = i64.lt_u vi vn1
  br_if vc 2(vi, vacc, vn1, vb1) 3(vacc)
}
block 2 (vi2: i64, vacc2: i64, vn2: i64, vb2: i64) {
  vmask = i64.const 65535
  vidx = i64.and vi2 vmask
  v6 = i64.const 6
  voff = i64.shl vidx v6
  vp = i64.add vb2 voff
  vf0 = i64.load vp offset=0
  vf1 = i64.load vp offset=8
  vf2 = i64.load vp offset=16
  vf3 = i64.load vp offset=24
  vs0 = i64.add vf0 vf1
  vs1 = i64.add vf2 vf3
  vtot = i64.add vs0 vs1
  v1 = i64.const 1
  vn0 = i64.add vf0 v1
  i64.store vp vn0 offset=32
  i64.store vp vs0 offset=40
  i64.store vp vs1 offset=48
  i64.store vp vtot offset=56
  vacc3 = i64.add vacc2 vtot
  vi3 = i64.add vi2 v1
  br 1(vi3, vacc3, vn2, vb2)
}
block 3 (vres: i64) {
  return vres
}
}
func (i64, i64) -> (i64) {
block 0 (vn: i64, vbase: i64) {
  vz = i64.const 0
  br 1(vz, vz, vn, vbase)
}
block 1 (vi: i64, vacc: i64, vn1: i64, vb1: i64) {
  vc = i64.lt_u vi vn1
  br_if vc 2(vi, vacc, vn1, vb1) 3(vacc)
}
block 2 (vi2: i64, vacc2: i64, vn2: i64, vb2: i64) {
  vlen = i64.const 262144
  vdst = i64.add vb2 vlen
  vb32 = i32.wrap_i64 vi2
  mem.fill vb2 vb32 vlen
  mem.copy vdst vb2 vlen
  vlast = i64.const 262136
  vp = i64.add vdst vlast
  vv = i64.load vp
  vacc3 = i64.add vacc2 vv
  v1 = i64.const 1
  vi3 = i64.add vi2 v1
  br 1(vi3, vacc3, vn2, vb2)
}
block 3 (vres: i64) {
  return vres
}
}
func (i64, i64) -> (i64) {
block 0 (vn: i64, vmask: i64) {
  vz = i64.const 0
  v1 = i64.const 1
  vseed = i64.or vn v1
  br 1(vz, vz, vseed, vn, vmask)
}
block 1 (vi: i64, vacc: i64, vx: i64, vn1: i64, vm1: i64) {
  vc = i64.lt_u vi vn1
  br_if vc 2(vi, vacc, vx, vn1, vm1) 3(vacc)
}
block 2 (vi2: i64, vacc2: i64, vx2: i64, vn2: i64, vm2: i64) {
  va = i64.const 6364136223846793005
  vcadd = i64.const 1442695040888963407
  vxm = i64.mul vx2 va
  vx3 = i64.add vxm vcadd
  vsh = i64.const 33
  vhi = i64.shr_u vx3 vsh
  vidx = i64.and vhi vm2
  v8192 = i64.const 8192
  vidx2 = i64.add vidx v8192
  v3 = i64.const 3
  vaddr = i64.shl vidx2 v3
  vv = i64.load vaddr
  vacc3 = i64.add vacc2 vv
  v1 = i64.const 1
  vi3 = i64.add vi2 v1
  br 1(vi3, vacc3, vx3, vn2, vm2)
}
block 3 (vres: i64) {
  return vres
}
}
func (i64, i64) -> (i64) {
block 0 (vn: i64, vhead: i64) {
  vz = i64.const 0
  br 1(vz, vhead, vz, vn)
}
block 1 (vi: i64, vcur: i64, vacc: i64, vn1: i64) {
  vc = i64.lt_u vi vn1
  br_if vc 2(vi, vcur, vacc, vn1) 3(vacc)
}
block 2 (vi2: i64, vcur2: i64, vacc2: i64, vn2: i64) {
  vnext = i64.load vcur2
  vacc3 = i64.add vacc2 vnext
  v1 = i64.const 1
  vi3 = i64.add vi2 v1
  br 1(vi3, vnext, vacc3, vn2)
}
block 3 (vres: i64) {
  return vres
}
}
func (i64, i64) -> (i64) {
block 0 (vaddr: i64, vval: i64) {
  i64.store vaddr vval
  vgot = i64.load vaddr
  return vgot
}
}
"#;

#[derive(Clone, Copy)]
enum Mode {
    Flat,
    Paged16,
    SoftMmu,
    SoftMmuAligned,
}

struct WasmiInst {
    store: Store<()>,
    memory: Memory,
    instance: wasmi::Instance,
}

fn instantiate_wasmi(wasm: &[u8], mode: Mode) -> WasmiInst {
    let engine = Engine::default();
    let module = WModule::new(&engine, wasm).expect("valid wasm module");
    let mut store = Store::new(&engine, ());
    let pages = ((TABLE_BASE as usize + NUM_PAGES * 4 + 65536) / 65536) as u32;
    let memory = Memory::new(&mut store, MemoryType::new(pages, None)).unwrap();
    let mut linker = Linker::new(&engine);
    linker.define("env", "memory", memory).unwrap();
    linker
        .func_wrap(
            "env",
            "trap",
            |_c: Caller<'_, ()>, code: i32| -> Result<(), wasmi::Error> {
                Err(wasmi::Error::new(format!("trap {code}")))
            },
        )
        .unwrap();
    linker
        .func_wrap(
            "env",
            "call_interp",
            |_c: Caller<'_, ()>, _f: i32, _e: i32| -> Result<(), wasmi::Error> {
                Err(wasmi::Error::new("unexpected call_interp"))
            },
        )
        .unwrap();
    let instance = linker
        .instantiate(&mut store, &module)
        .expect("instantiate wasm")
        .start(&mut store)
        .expect("start wasm");

    // Seed linear memory with deterministic data + 2 MiB random pointer-chase cycle at 8 MiB..10 MiB.
    {
        let data = memory.data_mut(&mut store);
        // Seed [WIN_BASE + 64 KiB .. WIN_BASE + 8 MiB) with i64 pattern
        let start = WIN_BASE as usize + 65536;
        for i in 0..1_000_000usize {
            let off = start + i * 8;
            if off + 8 <= WIN_BASE as usize + WIN_SIZE as usize {
                let v = (i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
                data[off..off + 8].copy_from_slice(&v.to_le_bytes());
            }
        }
        // Build a single random permutation cycle of 262,144 i64 pointers over [10 MiB .. 12 MiB).
        let chase_base = 10 * 1024 * 1024u64;
        let n_nodes = 262_144usize; // 2 MiB
        let mut perm: Vec<usize> = (0..n_nodes).collect();
        let mut s = 0x1234_5678_9ABC_DEF1u64;
        for i in (1..n_nodes).rev() {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let j = ((s >> 33) as usize) % (i + 1);
            perm.swap(i, j);
        }
        for i in 0..n_nodes {
            let cur = perm[i];
            let nxt = perm[(i + 1) % n_nodes];
            let cur_va = chase_base + (cur as u64) * 8;
            let nxt_va = chase_base + (nxt as u64) * 8;
            let off = WIN_BASE as usize + cur_va as usize;
            data[off..off + 8].copy_from_slice(&nxt_va.to_le_bytes());
        }
        // Populate page table / pagestate table (page 0 = PROT_NONE guard, pages 1..NUM_PAGES = RW).
        match mode {
            Mode::Flat => {}
            Mode::Paged16 => {
                let tbl = &mut data[TABLE_BASE as usize..TABLE_BASE as usize + NUM_PAGES];
                tbl[0] = 0; // guard
                for b in &mut tbl[1..] {
                    *b = 1; // Rw
                }
            }
            Mode::SoftMmu | Mode::SoftMmuAligned => {
                for vpn in 0..NUM_PAGES {
                    let pte: u32 = if vpn == 0 {
                        0 // null guard PROT_NONE
                    } else {
                        (WIN_BASE + (vpn as u32) * (SOFTMMU_PAGE_SIZE as u32)) | SOFTMMU_PTE_RW
                    };
                    let off = TABLE_BASE as usize + vpn * 4;
                    data[off..off + 4].copy_from_slice(&pte.to_le_bytes());
                }
            }
        }
    }

    let mapped_g = instance.get_global(&store, "mapped").unwrap();
    mapped_g.set(&mut store, Val::I64(WIN_SIZE as i64)).unwrap();
    if let Some(pg) = instance.get_global(&store, "pagestate") {
        pg.set(&mut store, Val::I32(TABLE_BASE as i32)).unwrap();
    }
    WasmiInst {
        store,
        memory,
        instance,
    }
}

fn call_wasmi(inst: &mut WasmiInst, func: usize, a0: i64, a1: i64) -> Result<i64, wasmi::Error> {
    let fuel_g = inst.instance.get_global(&inst.store, "fuel").unwrap();
    fuel_g.set(&mut inst.store, Val::I64(1i64 << 61)).unwrap();
    let f = inst
        .instance
        .get_typed_func::<(i32, i32, i64, i64), i64>(&inst.store, &format!("f{func}"))
        .unwrap();
    f.call(&mut inst.store, (WIN_BASE as i32, ENV_PTR as i32, a0, a1))
}

fn verify_softmmu_semantics(wasm: &[u8]) {
    let mut inst = instantiate_wasmi(wasm, Mode::SoftMmu);
    // 1. Null-guard page 0 (PTE = 0) traps.
    assert!(
        call_wasmi(&mut inst, 7, 16, 42).is_err(),
        "page 0 PROT_NONE must trap"
    );
    // 2. Point VPN 200 and VPN 201 to the EXACT SAME physical frame (repeat=2 mirrored circular queue!).
    let phys_frame = WIN_BASE + 200 * (SOFTMMU_PAGE_SIZE as u32);
    {
        let data = inst.memory.data_mut(&mut inst.store);
        let pte = phys_frame | SOFTMMU_PTE_RW;
        data[TABLE_BASE as usize + 200 * 4..TABLE_BASE as usize + 200 * 4 + 4]
            .copy_from_slice(&pte.to_le_bytes());
        data[TABLE_BASE as usize + 201 * 4..TABLE_BASE as usize + 201 * 4 + 4]
            .copy_from_slice(&pte.to_le_bytes());
        // Mark VPN 202 as PROT_RO.
        let ro_pte = (WIN_BASE + 202 * (SOFTMMU_PAGE_SIZE as u32)) | SOFTMMU_PTE_READ;
        data[TABLE_BASE as usize + 202 * 4..TABLE_BASE as usize + 202 * 4 + 4]
            .copy_from_slice(&ro_pte.to_le_bytes());
    }
    let ring_base = 200 * SOFTMMU_PAGE_SIZE;
    let straddle = (ring_base + SOFTMMU_PAGE_SIZE - 4) as i64;
    let pat = 0x1122_3344_5566_7788i64;
    let got = call_wasmi(&mut inst, 7, straddle, pat).expect("mirrored straddle store+load");
    assert_eq!(got, pat, "mirrored 64 KiB straddle round-trip mismatch");
    // Verify the upper 4 bytes wrapped into ring_base + 0!
    {
        let data = inst.memory.data(&inst.store);
        let hi = u32::from_le_bytes(
            data[phys_frame as usize..phys_frame as usize + 4]
                .try_into()
                .unwrap(),
        );
        assert_eq!(hi, 0x1122_3344, "mirrored wrap into ring+0 failed");
    }
    // 3. Straddling write from RW page 201 into RO page 202 MUST trap with zero mutation of page 201!
    let ro_straddle = (202 * SOFTMMU_PAGE_SIZE - 4) as i64;
    {
        let data = inst.memory.data_mut(&mut inst.store);
        let tail = phys_frame as usize + SOFTMMU_PAGE_SIZE as usize - 4;
        data[tail..tail + 4].copy_from_slice(&0xDEAD_BEEFu32.to_le_bytes());
    }
    assert!(
        call_wasmi(&mut inst, 7, ro_straddle, 0x1234_5678_9ABC_DEF0).is_err(),
        "straddling write into PROT_RO page 202 must trap"
    );
    {
        let data = inst.memory.data(&inst.store);
        let tail = phys_frame as usize + SOFTMMU_PAGE_SIZE as usize - 4;
        let still = u32::from_le_bytes(data[tail..tail + 4].try_into().unwrap());
        assert_eq!(
            still, 0xDEAD_BEEF,
            "faulting straddle write must not partially mutate page 0"
        );
    }
    println!("SoftMMU semantic proofs (PROT_NONE, PROT_RO fault-before-write, repeat=2 mirrored ring straddle): OK");
}

fn main() {
    let m = temen_text::parse_module(KERNELS_SRC).expect("parse kernels");
    temen_verify::verify_module(&m).expect("verify kernels");

    let (w_flat, _) = compile_module_tierup(&m, false).expect("compile flat");
    let (w_paged, _) = compile_module_tierup_paged(&m, false, 16).expect("compile paged16");
    let (w_soft, _) = compile_module_softmmu(&m, false, false).expect("compile softmmu");
    let (w_soft_al, _) = compile_module_softmmu(&m, false, true).expect("compile softmmu_aligned");

    verify_softmmu_semantics(&w_soft);

    let out_dir = Path::new("target/softmmu_bench");
    std::fs::create_dir_all(out_dir).unwrap();
    std::fs::write(out_dir.join("flat.wasm"), &w_flat).unwrap();
    std::fs::write(out_dir.join("paged16.wasm"), &w_paged).unwrap();
    std::fs::write(out_dir.join("softmmu.wasm"), &w_soft).unwrap();
    std::fs::write(out_dir.join("softmmu_aligned.wasm"), &w_soft_al).unwrap();

    // Time all 4 variants in `wasmi` and verify exact parity!
    let cases: &[(&str, usize, i64, i64)] = &[
        ("compute", 0, 500_000, 12345),
        ("seq_load_8m", 1, 500_000, 1_048_575),
        ("seq_store_8m", 2, 500_000, 1_048_575),
        ("struct_8fld", 3, 100_000, 65536),
        ("struct_unalign", 3, 100_000, 65536 + 3),
        ("bulk_256k", 4, 200, 65536),
        ("rand_load_8m", 5, 500_000, 1_048_575),
        ("ptr_chase_2m", 6, 500_000, 10 * 1024 * 1024),
    ];
    let mut i_flat = instantiate_wasmi(&w_flat, Mode::Flat);
    let mut i_paged = instantiate_wasmi(&w_paged, Mode::Paged16);
    let mut i_soft = instantiate_wasmi(&w_soft, Mode::SoftMmu);
    let mut i_soft_al = instantiate_wasmi(&w_soft_al, Mode::SoftMmuAligned);

    println!("\n=== wasmi benchmark (ns/iter, min of 3) ===");
    println!(
        "{:<16} {:>9} {:>9} {:>7} {:>9} {:>7} {:>9} {:>7}",
        "kernel", "flat", "paged16", "p/f", "softmmu", "s/f", "soft_al", "sa/f"
    );
    for &(name, func, n, arg1) in cases {
        let run_min = |inst: &mut WasmiInst| -> (f64, i64) {
            let mut best = f64::INFINITY;
            let mut res = 0;
            for _ in 0..3 {
                let t0 = Instant::now();
                res = call_wasmi(inst, func, n, arg1).unwrap();
                best = best.min(t0.elapsed().as_secs_f64() * 1e9 / n as f64);
            }
            (best, res)
        };
        let (tf, rf) = run_min(&mut i_flat);
        let (tp, rp) = run_min(&mut i_paged);
        let (ts, rs) = run_min(&mut i_soft);
        let (ta, ra) = run_min(&mut i_soft_al);
        assert_eq!(rf, rp, "{name}: paged16 checksum mismatch");
        assert_eq!(rf, rs, "{name}: softmmu checksum mismatch");
        assert_eq!(rf, ra, "{name}: softmmu_aligned checksum mismatch");
        println!(
            "{:<16} {:>7.1}ns {:>7.1}ns {:>6.2}x {:>7.1}ns {:>6.2}x {:>7.1}ns {:>6.2}x",
            name,
            tf,
            tp,
            tp / tf,
            ts,
            ts / tf,
            ta,
            ta / tf
        );
    }

    // Real production `.temen` binary size measurements (emit flat vs paged16 vs softmmu).
    println!("\n=== Real .temen asset emitted .wasm sizes ===");
    println!(
        "{:<18} {:>10} {:>10} {:>7} {:>10} {:>7} {:>10} {:>7}",
        "asset", "flat_B", "paged16_B", "p/f", "softmmu_B", "s/f", "soft_al_B", "sa/f"
    );
    let mut asset_list = Vec::new();
    for asset in ["chibicc", "lua_snapshot", "temen-leng", "forth"] {
        let p = Path::new("browser/web/assets").join(format!("{asset}.temen"));
        let Ok(raw) = std::fs::read(&p) else {
            continue;
        };
        let Ok(mut am) = temen_encode::decode_module(&raw) else {
            continue;
        };
        temen_wasm_jit::outline_cap_calls(&mut am);
        let Ok((bf, _)) = compile_module_tierup(&am, false) else {
            continue;
        };
        let Ok((bp, _)) = compile_module_tierup_paged(&am, false, 16) else {
            continue;
        };
        let Ok((bs, _)) = compile_module_softmmu(&am, false, false) else {
            continue;
        };
        let Ok((ba, _)) = compile_module_softmmu(&am, false, true) else {
            continue;
        };
        if bf.len() < 1024 {
            continue;
        }
        std::fs::write(out_dir.join(format!("{asset}_flat.wasm")), &bf).unwrap();
        std::fs::write(out_dir.join(format!("{asset}_paged16.wasm")), &bp).unwrap();
        std::fs::write(out_dir.join(format!("{asset}_softmmu.wasm")), &bs).unwrap();
        std::fs::write(out_dir.join(format!("{asset}_softmmu_al.wasm")), &ba).unwrap();
        asset_list.push(asset);
        println!(
            "{:<18} {:>10} {:>10} {:>6.2}x {:>10} {:>6.2}x {:>10} {:>6.2}x",
            asset,
            bf.len(),
            bp.len(),
            bp.len() as f64 / bf.len() as f64,
            bs.len(),
            bs.len() as f64 / bf.len() as f64,
            ba.len(),
            ba.len() as f64 / bf.len() as f64,
        );
    }
    let manifest = format!(
        "{{\"win_log2\":{},\"assets\":[{}]}}\n",
        WIN_LOG2,
        asset_list
            .iter()
            .map(|a| format!("\"{a}\""))
            .collect::<Vec<_>>()
            .join(",")
    );
    std::fs::write(out_dir.join("manifest.json"), manifest).unwrap();
    println!("\nWrote target/softmmu_bench/ — run `node browser/bench_softmmu.mjs target/softmmu_bench` for V8 TurboFan numbers.");
}
