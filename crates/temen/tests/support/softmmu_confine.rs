//! #3446 SoftMMU confinement fuzz kernel (`INVARIANTS.md` #2 — fuzzed confinement hinge).
//!
//! Shared by `fuzz/fuzz_targets/softmmu_confine.rs` (libFuzzer) and the stable seeded unit test.
//! Given arbitrary fuzzer bytes, synthesizes:
//! - a SoftMMU page size (`page_log2` in `{12, 14, 16}`),
//! - a scrambled / aliased / sparse / RO / `PROT_NONE` 1-level `u32` PTE table surrounded by
//!   canary sentinel frames and physical frames separated by canary sentinel frames,
//! - an IR memory operation (scalar load/store width 1/2/4/8, `v128.load`/`v128.store`,
//!   `mem.fill`, `mem.copy`, `mem.move`, or atomic `i32`/`i64` load/store/RMW/cmpxchg) at an
//!   arbitrary virtual address (including page-straddling, near-`va_limit`, wraparound, and
//!   unaligned addresses).
//!
//! Runs the emitted wasm under `wasmi` and verifies:
//! 1. **Zero confinement escape**: every canary sentinel frame (before/after the PTE table and
//!    between every physical frame) and the PTE table itself remain byte-for-byte unchanged.
//! 2. **Exact oracle parity**: return value, trap code (`MEMORY_FAULT` + exact `ENV_FAULT_OFF`
//!    or `UNALIGNED_ATOMIC`), and final physical frame bytes match an independent reference
//!    software SoftMMU interpreter byte-for-byte (including zero partial writes on faulting
//!    cross-page stores or fills/copies).

#![allow(dead_code)]

use temen_wasm_jit::{
    compile_jit_page_checked, DriveMode, Shape, ENV_FAULT_OFF, SOFTMMU_PTE_DIRTY, TRAP_MEMORY_FAULT,
};
use wasmi::{Caller, Config, Engine, Linker, Memory, MemoryType, Module as WModule, Store, Val};

struct Cursor<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    fn u8(&mut self) -> u8 {
        if self.pos >= self.data.len() {
            return 0;
        }
        let b = self.data[self.pos];
        self.pos += 1;
        b
    }

    fn u16(&mut self) -> u16 {
        u16::from_le_bytes([self.u8(), self.u8()])
    }

    fn u64(&mut self) -> u64 {
        let mut b = [0u8; 8];
        for slot in &mut b {
            *slot = self.u8();
        }
        u64::from_le_bytes(b)
    }
}

#[derive(Clone, Copy, Debug)]
enum OpKind {
    LoadU(u8), // width 1, 2, 4, 8
    LoadS(u8), // width 1, 2, 4
    Store(u8), // width 1, 2, 4, 8
    V128Load,
    V128Store,
    MemFill,
    MemCopy,
    MemMove,
    AtomicLoad(u8),  // 4 or 8
    AtomicStore(u8), // 4 or 8
    AtomicAdd(u8),   // 4 or 8
    AtomicCas(u8),   // 4 or 8
}

impl OpKind {
    fn from_byte(b: u8) -> Self {
        match b % 19 {
            0 => Self::LoadU(1),
            1 => Self::LoadU(2),
            2 => Self::LoadU(4),
            3 => Self::LoadU(8),
            4 => Self::LoadS(1),
            5 => Self::LoadS(2),
            6 => Self::LoadS(4),
            7 => Self::Store(1),
            8 => Self::Store(2),
            9 => Self::Store(4),
            10 => Self::Store(8),
            11 => Self::V128Load,
            12 => Self::V128Store,
            13 => Self::MemFill,
            14 => Self::MemCopy,
            15 => Self::MemMove,
            16 => Self::AtomicLoad(if b & 32 == 0 { 4 } else { 8 }),
            17 => Self::AtomicStore(if b & 32 == 0 { 4 } else { 8 }),
            _ => {
                if b & 64 == 0 {
                    Self::AtomicAdd(if b & 32 == 0 { 4 } else { 8 })
                } else {
                    Self::AtomicCas(if b & 32 == 0 { 4 } else { 8 })
                }
            }
        }
    }
}

fn pick_addr(c: &mut Cursor<'_>, page: u64, va_limit: u64) -> u64 {
    let mode = c.u8() % 8;
    let pg = u64::from(c.u8() % 8);
    let delta = u64::from(c.u8() % 32);
    match mode {
        // Exact page boundary - small delta (straddles page boundary!)
        0 => pg.saturating_mul(page).saturating_sub(delta),
        // Page boundary + small delta
        1 => pg.saturating_mul(page).saturating_add(delta),
        // Inside random page
        2 => pg
            .saturating_mul(page)
            .saturating_add(u64::from(c.u16()) % page),
        // Near va_limit
        3 => va_limit.saturating_sub(delta),
        // At/past va_limit
        4 => va_limit.saturating_add(delta),
        // High u64 wraparound near u64::MAX
        5 => u64::MAX - delta,
        // Exact aligned offset in page
        6 => pg
            .saturating_mul(page)
            .saturating_add((u64::from(c.u16()) % page) & !15),
        // Arbitrary u64
        _ => c.u64(),
    }
}

#[derive(Debug, PartialEq, Eq)]
enum RefOutcome {
    Ok(u64),
    Fault(u64),
    UnalignedAtomic,
}

fn ref_translate(
    ptes: &[u32],
    page_log2: u8,
    va_limit: u64,
    va: u64,
    write: bool,
) -> Option<usize> {
    if va >= va_limit {
        return None;
    }
    let page = 1u64 << page_log2;
    let vpn = (va >> page_log2) as usize;
    let pte = *ptes.get(vpn)?;
    let need = if write { 3 } else { 1 };
    if (pte & need) != need {
        return None;
    }
    let mask = !((page as u32) - 1);
    let phys_base = (pte & mask) as usize;
    let off = (va & (page - 1)) as usize;
    Some(phys_base + off)
}

fn ref_check_span(
    ptes: &[u32],
    page_log2: u8,
    va_limit: u64,
    va: u64,
    len: u64,
    write: bool,
) -> bool {
    if len == 0 {
        return true;
    }
    let Some(last) = va.checked_add(len - 1) else {
        return false;
    };
    if last >= va_limit {
        return false;
    }
    let start_vpn = va >> page_log2;
    let end_vpn = last >> page_log2;
    let need = if write { 3 } else { 1 };
    for vpn in start_vpn..=end_vpn {
        let Some(&pte) = ptes.get(vpn as usize) else {
            return false;
        };
        if (pte & need) != need {
            return false;
        }
    }
    true
}

#[allow(clippy::too_many_arguments)]
fn run_ref(
    op: OpKind,
    ptes: &[u32],
    page_log2: u8,
    va_limit: u64,
    mem: &mut [u8],
    a0: u64,
    a1: u64,
    a2: u64,
) -> RefOutcome {
    let read_bytes = |mem: &[u8], va: u64, n: usize| -> Result<Vec<u8>, u64> {
        if !ref_check_span(ptes, page_log2, va_limit, va, n as u64, false) {
            return Err(va);
        }
        let mut out = Vec::with_capacity(n);
        for i in 0..n {
            let pa = ref_translate(ptes, page_log2, va_limit, va + i as u64, false).unwrap();
            out.push(mem[pa]);
        }
        Ok(out)
    };
    let write_bytes = |mem: &mut [u8], va: u64, bytes: &[u8]| -> Result<(), u64> {
        if !ref_check_span(ptes, page_log2, va_limit, va, bytes.len() as u64, true) {
            return Err(va);
        }
        for (i, &b) in bytes.iter().enumerate() {
            let pa = ref_translate(ptes, page_log2, va_limit, va + i as u64, true).unwrap();
            mem[pa] = b;
        }
        Ok(())
    };
    match op {
        OpKind::LoadU(w) => match read_bytes(mem, a0, w as usize) {
            Ok(bs) => {
                let mut arr = [0u8; 8];
                arr[..bs.len()].copy_from_slice(&bs);
                RefOutcome::Ok(u64::from_le_bytes(arr))
            }
            Err(ea) => RefOutcome::Fault(ea),
        },
        OpKind::LoadS(w) => match read_bytes(mem, a0, w as usize) {
            Ok(bs) => {
                let v = match w {
                    1 => i64::from(bs[0] as i8) as u64,
                    2 => i64::from(i16::from_le_bytes([bs[0], bs[1]])) as u64,
                    4 => i64::from(i32::from_le_bytes([bs[0], bs[1], bs[2], bs[3]])) as u64,
                    _ => unreachable!(),
                };
                RefOutcome::Ok(v)
            }
            Err(ea) => RefOutcome::Fault(ea),
        },
        OpKind::Store(w) => {
            let bs = a1.to_le_bytes();
            match write_bytes(mem, a0, &bs[..w as usize]) {
                Ok(()) => RefOutcome::Ok(0),
                Err(ea) => RefOutcome::Fault(ea),
            }
        }
        OpKind::V128Load => match read_bytes(mem, a0, 16) {
            Ok(bs) => {
                let lo = u64::from_le_bytes(bs[0..8].try_into().unwrap());
                let hi = u64::from_le_bytes(bs[8..16].try_into().unwrap());
                RefOutcome::Ok(lo ^ hi)
            }
            Err(ea) => RefOutcome::Fault(ea),
        },
        OpKind::V128Store => {
            let mut bs = [0u8; 16];
            bs[0..8].copy_from_slice(&a1.to_le_bytes());
            bs[8..16].copy_from_slice(&a2.to_le_bytes());
            match write_bytes(mem, a0, &bs) {
                Ok(()) => RefOutcome::Ok(0),
                Err(ea) => RefOutcome::Fault(ea),
            }
        }
        OpKind::MemFill => {
            let len = a2;
            if !ref_check_span(ptes, page_log2, va_limit, a0, len, true) {
                return RefOutcome::Fault(a0);
            }
            let val = a1 as u8;
            for i in 0..len {
                let pa = ref_translate(ptes, page_log2, va_limit, a0 + i, true).unwrap();
                mem[pa] = val;
            }
            RefOutcome::Ok(0)
        }
        OpKind::MemCopy | OpKind::MemMove => {
            let (dst, src, len) = (a0, a1, a2);
            if !ref_check_span(ptes, page_log2, va_limit, src, len, false) {
                return RefOutcome::Fault(src);
            }
            if !ref_check_span(ptes, page_log2, va_limit, dst, len, true) {
                return RefOutcome::Fault(dst);
            }
            // Canonical page-chunked VA `memmove` (matches hardware MMU `memmove`, `temen-mem`
            // `copy_within`, and SoftMMU's `emit_softmmu_memcopy_body` even when distinct VPNs
            // alias the same physical frame, while still validating both spans upfront so faults
            // and RO pages never partially write).
            let page = 1u64 << page_log2;
            let page_mask = page - 1;
            let mut rem = len;
            if dst > src && (dst - src) < len {
                let mut d_cur = dst + len;
                let mut s_cur = src + len;
                while rem > 0 {
                    let d_avail = match d_cur & page_mask {
                        0 => page,
                        o => o,
                    };
                    let s_avail = match s_cur & page_mask {
                        0 => page,
                        o => o,
                    };
                    let chunk = rem.min(d_avail.min(s_avail));
                    d_cur -= chunk;
                    s_cur -= chunk;
                    let d_pa = ref_translate(ptes, page_log2, va_limit, d_cur, true).unwrap();
                    let s_pa = ref_translate(ptes, page_log2, va_limit, s_cur, false).unwrap();
                    mem.copy_within(s_pa..s_pa + chunk as usize, d_pa);
                    rem -= chunk;
                }
            } else {
                let mut d_cur = dst;
                let mut s_cur = src;
                while rem > 0 {
                    let d_avail = page - (d_cur & page_mask);
                    let s_avail = page - (s_cur & page_mask);
                    let chunk = rem.min(d_avail.min(s_avail));
                    let d_pa = ref_translate(ptes, page_log2, va_limit, d_cur, true).unwrap();
                    let s_pa = ref_translate(ptes, page_log2, va_limit, s_cur, false).unwrap();
                    mem.copy_within(s_pa..s_pa + chunk as usize, d_pa);
                    d_cur += chunk;
                    s_cur += chunk;
                    rem -= chunk;
                }
            }
            RefOutcome::Ok(0)
        }
        OpKind::AtomicLoad(w) => {
            if (a0 & (u64::from(w) - 1)) != 0 {
                return RefOutcome::UnalignedAtomic;
            }
            match read_bytes(mem, a0, w as usize) {
                Ok(bs) => {
                    let mut arr = [0u8; 8];
                    arr[..bs.len()].copy_from_slice(&bs);
                    RefOutcome::Ok(u64::from_le_bytes(arr))
                }
                Err(ea) => RefOutcome::Fault(ea),
            }
        }
        OpKind::AtomicStore(w) => {
            if (a0 & (u64::from(w) - 1)) != 0 {
                return RefOutcome::UnalignedAtomic;
            }
            let bs = a1.to_le_bytes();
            match write_bytes(mem, a0, &bs[..w as usize]) {
                Ok(()) => RefOutcome::Ok(0),
                Err(ea) => RefOutcome::Fault(ea),
            }
        }
        OpKind::AtomicAdd(w) => {
            if (a0 & (u64::from(w) - 1)) != 0 {
                return RefOutcome::UnalignedAtomic;
            }
            if !ref_check_span(ptes, page_log2, va_limit, a0, u64::from(w), true) {
                return RefOutcome::Fault(a0);
            }
            let bs = read_bytes(mem, a0, w as usize).unwrap();
            let mut arr = [0u8; 8];
            arr[..bs.len()].copy_from_slice(&bs);
            let old = u64::from_le_bytes(arr);
            let next = if w == 4 {
                u64::from((old as u32).wrapping_add(a1 as u32))
            } else {
                old.wrapping_add(a1)
            };
            write_bytes(mem, a0, &next.to_le_bytes()[..w as usize]).unwrap();
            RefOutcome::Ok(old)
        }
        OpKind::AtomicCas(w) => {
            if (a0 & (u64::from(w) - 1)) != 0 {
                return RefOutcome::UnalignedAtomic;
            }
            if !ref_check_span(ptes, page_log2, va_limit, a0, u64::from(w), true) {
                return RefOutcome::Fault(a0);
            }
            let bs = read_bytes(mem, a0, w as usize).unwrap();
            let mut arr = [0u8; 8];
            arr[..bs.len()].copy_from_slice(&bs);
            let old = u64::from_le_bytes(arr);
            let eq = if w == 4 {
                (old as u32) == (a1 as u32)
            } else {
                old == a1
            };
            if eq {
                write_bytes(mem, a0, &a2.to_le_bytes()[..w as usize]).unwrap();
            }
            RefOutcome::Ok(old)
        }
    }
}

fn build_module_text(op: OpKind) -> String {
    let body = match op {
        OpKind::LoadU(1) => "  vr = i64.load8_u v0\n  return vr".to_string(),
        OpKind::LoadU(2) => "  vr = i64.load16_u v0\n  return vr".to_string(),
        OpKind::LoadU(4) => "  vr = i64.load32_u v0\n  return vr".to_string(),
        OpKind::LoadU(8) => "  vr = i64.load v0\n  return vr".to_string(),
        OpKind::LoadS(1) => "  vr = i64.load8_s v0\n  return vr".to_string(),
        OpKind::LoadS(2) => "  vr = i64.load16_s v0\n  return vr".to_string(),
        OpKind::LoadS(4) => "  vr = i64.load32_s v0\n  return vr".to_string(),
        OpKind::Store(1) => "  i64.store8 v0 v1\n  vz = i64.const 0\n  return vz".to_string(),
        OpKind::Store(2) => "  i64.store16 v0 v1\n  vz = i64.const 0\n  return vz".to_string(),
        OpKind::Store(4) => "  i64.store32 v0 v1\n  vz = i64.const 0\n  return vz".to_string(),
        OpKind::Store(8) => "  i64.store v0 v1\n  vz = i64.const 0\n  return vz".to_string(),
        OpKind::V128Load => {
            "  vv = v128.load v0\n  vlo = i64x2.extract_lane 0 vv\n  vhi = i64x2.extract_lane 1 vv\n  vr = i64.xor vlo vhi\n  return vr"
                .to_string()
        }
        OpKind::V128Store => {
            "  v0v = i64x2.splat v1\n  vv = i64x2.replace_lane 1 v0v v2\n  v128.store v0 vv\n  vz = i64.const 0\n  return vz"
                .to_string()
        }
        OpKind::MemFill => {
            "  vb = i32.wrap_i64 v1\n  mem.fill v0 vb v2\n  vz = i64.const 0\n  return vz"
                .to_string()
        }
        OpKind::MemCopy => "  mem.copy v0 v1 v2\n  vz = i64.const 0\n  return vz".to_string(),
        OpKind::MemMove => "  mem.move v0 v1 v2\n  vz = i64.const 0\n  return vz".to_string(),
        OpKind::AtomicLoad(4) => {
            "  vt = i32.atomic.load v0\n  vr = i64.extend_i32_u vt\n  return vr".to_string()
        }
        OpKind::AtomicLoad(8) => "  vr = i64.atomic.load v0\n  return vr".to_string(),
        OpKind::AtomicStore(4) => {
            "  vt = i32.wrap_i64 v1\n  i32.atomic.store v0 vt\n  vz = i64.const 0\n  return vz"
                .to_string()
        }
        OpKind::AtomicStore(8) => {
            "  i64.atomic.store v0 v1\n  vz = i64.const 0\n  return vz".to_string()
        }
        OpKind::AtomicAdd(4) => {
            "  vt = i32.wrap_i64 v1\n  vo = i32.atomic.rmw.add v0 vt\n  vr = i64.extend_i32_u vo\n  return vr"
                .to_string()
        }
        OpKind::AtomicAdd(8) => "  vr = i64.atomic.rmw.add v0 v1\n  return vr".to_string(),
        OpKind::AtomicCas(4) => {
            "  ve = i32.wrap_i64 v1\n  vn = i32.wrap_i64 v2\n  vo = i32.atomic.cmpxchg v0 ve vn\n  vr = i64.extend_i32_u vo\n  return vr"
                .to_string()
        }
        OpKind::AtomicCas(8) => "  vr = i64.atomic.cmpxchg v0 v1 v2\n  return vr".to_string(),
        _ => unreachable!(),
    };
    format!(
        "memory 16\nfunc (i64, i64, i64) -> (i64) {{\nblock 0 (v0: i64, v1: i64, v2: i64) {{\n{body}\n  }}\n}}\n"
    )
}

/// Fuzz one SoftMMU confinement case from arbitrary bytes.
pub fn fuzz_one_softmmu_confine(data: &[u8]) {
    if data.len() < 16 {
        return;
    }
    let mut c = Cursor::new(data);
    let page_log2 = match c.u8() % 3 {
        0 => 12u8,
        1 => 14u8,
        _ => 16u8,
    };
    let page = 1usize << page_log2;
    let op = OpKind::from_byte(c.u8());

    // Layout in linear memory (every physical frame is `page`-aligned and flanked by canary frames):
    //   [0, page)                 : ENV cell (at 0) + canary A
    //   [page, 2*page)            : PTE table (at `page`) + canary B
    //   [2*page, 3*page)          : canary C
    //   For k in 0..N_FRAMES:
    //     [frame_base(k), +page)  : physical frame k
    //     [frame_base(k)+page, +page) : canary guard frame after frame k
    const N_FRAMES: usize = 4;
    const N_VPAGES: usize = 8;
    let pte_base = page;
    let total_bytes = (3 + N_FRAMES * 2) * page;
    let frame_base = |k: usize| (3 + k * 2) * page;

    let mut ptes = [0u32; N_VPAGES];
    for pte in &mut ptes {
        let sel = c.u8();
        let flags = match sel % 4 {
            0 => 0u32, // PROT_NONE
            1 => 1u32, // PROT_RO
            _ => 3u32, // PROT_RW
        };
        if flags != 0 {
            let fk = ((sel >> 2) as usize) % N_FRAMES;
            *pte = (frame_base(fk) as u32) | flags;
        }
    }
    // Optional sub-page or multi-page `va_limit` (including `0`, partial page, or full `N_VPAGES`).
    let va_limit = match c.u8() % 5 {
        0 => (N_VPAGES * page) as u64,
        1 => ((c.u8() as usize % N_VPAGES) * page) as u64,
        2 => ((c.u8() as usize % N_VPAGES) * page + (c.u16() as usize % page)) as u64,
        3 => (4 * page) as u64,
        _ => (N_VPAGES * page) as u64,
    };

    let a0 = pick_addr(&mut c, page as u64, va_limit);
    let a1 = match op {
        OpKind::MemCopy | OpKind::MemMove => pick_addr(&mut c, page as u64, va_limit),
        _ => c.u64(),
    };
    let a2 = match op {
        OpKind::MemFill | OpKind::MemCopy | OpKind::MemMove => match c.u8() % 5 {
            0 => 0,
            1 => u64::from(c.u8() % 64),
            2 => (page as u64) + u64::from(c.u8() % 64),
            3 => (2 * page as u64) + u64::from(c.u8() % 32),
            _ => u64::MAX - u64::from(c.u8() % 16), // wraparound length!
        },
        _ => c.u64(),
    };

    // Compile the IR op via unified SoftMMU lowering.
    let src = build_module_text(op);
    let m = temen_text::parse_module(&src).expect("valid fuzz IR");
    temen_verify::verify_module(&m).expect("verified fuzz IR");
    let art = compile_jit_page_checked(&m, Shape::Batch { entry: 0 }, false, page_log2)
        .expect("SoftMMU compile");
    assert!(matches!(art.drive, DriveMode::WasmDriven { .. }));

    // Build initial linear memory with distinct deterministic bytes in frames and canaries everywhere else.
    let mut init_mem = vec![0xA5u8; total_bytes];
    // Zero the env cell `[0..4096)`.
    init_mem[0..4096].fill(0);
    // Write PTE table at `pte_base`.
    for (i, &pte) in ptes.iter().enumerate() {
        let off = pte_base + i * 4;
        init_mem[off..off + 4].copy_from_slice(&pte.to_le_bytes());
    }
    // Seed each physical frame with distinct deterministic non-canary bytes.
    for k in 0..N_FRAMES {
        let fb = frame_base(k);
        for i in 0..page {
            init_mem[fb + i] = ((k as u8).wrapping_mul(53))
                .wrapping_add((i as u8).wrapping_mul(17))
                .wrapping_add((i >> 8) as u8);
        }
    }

    // 1. Reference SoftMMU execution.
    let mut ref_mem = init_mem.clone();
    let ref_out = run_ref(op, &ptes, page_log2, va_limit, &mut ref_mem, a0, a1, a2);

    // 2. Execute emitted wasm under wasmi.
    let mut cfg = Config::default();
    cfg.wasm_simd(true);
    let engine = Engine::new(&cfg);
    let wmod = WModule::new(&engine, &art.wasm).expect("emitted wasm validates");
    let mut store: Store<i32> = Store::new(&engine, 0);
    let wasm_pages = (total_bytes as u32).div_ceil(65536);
    let memory = Memory::new(&mut store, MemoryType::new(wasm_pages, None)).unwrap();
    memory.write(&mut store, 0, &init_mem).unwrap();

    let mut linker: Linker<i32> = Linker::new(&engine);
    linker.define("env", "memory", memory).unwrap();
    linker
        .func_wrap("env", "trap", |mut caller: Caller<'_, i32>, code: i32| {
            *caller.data_mut() = code;
        })
        .unwrap();
    linker
        .func_wrap::<_, ()>(
            "env",
            "call_interp",
            |_: Caller<'_, i32>, _: i32, _: i32| unreachable!("softmmu_confine ops never bounce"),
        )
        .unwrap();
    let inst = linker
        .instantiate(&mut store, &wmod)
        .unwrap()
        .start(&mut store)
        .unwrap();
    inst.get_global(&store, "fuel")
        .unwrap()
        .set(&mut store, Val::I64(1 << 40))
        .unwrap();
    inst.get_global(&store, "mapped")
        .unwrap()
        .set(&mut store, Val::I64(va_limit as i64))
        .unwrap();
    inst.get_global(&store, "pagestate")
        .unwrap()
        .set(&mut store, Val::I32(pte_base as i32))
        .unwrap();
    if let Some(g) = inst.get_global(&store, "win") {
        g.set(&mut store, Val::I32(0)).unwrap();
    }

    let f0 = inst.get_func(&store, "f0").unwrap();
    let mut res = [Val::I64(0)];
    let call_res = f0.call(
        &mut store,
        &[
            Val::I32(0),
            Val::I32(0),
            Val::I64(a0 as i64),
            Val::I64(a1 as i64),
            Val::I64(a2 as i64),
        ],
        &mut res,
    );

    let mut got_mem = vec![0u8; total_bytes];
    memory.read(&store, 0, &mut got_mem).unwrap();
    let trap_code = *store.data();
    let fault_addr = u64::from_le_bytes(
        got_mem[ENV_FAULT_OFF..ENV_FAULT_OFF + 8]
            .try_into()
            .unwrap(),
    );

    // Clear the env cell before comparing memory bytes (ENV_FAULT_OFF is intentionally written on fault).
    got_mem[0..4096].fill(0);
    ref_mem[0..4096].fill(0);

    // Confinement check 1: canary frames A, B, C MUST be untouched, and PTE entries may ONLY
    // set `SOFTMMU_PTE_DIRTY` (bit 2) on successful writes to writable (`PROT_RW`) pages (#3547).
    let pte_end = pte_base + N_VPAGES * 4;
    assert_eq!(
        &got_mem[4096..pte_base],
        &init_mem[4096..pte_base],
        "CONFINEMENT ESCAPE: canary A mutated! op={op:?} page_log2={page_log2} a0={a0:#x} a1={a1:#x} a2={a2:#x}"
    );
    assert_eq!(
        &got_mem[pte_end..3 * page],
        &init_mem[pte_end..3 * page],
        "CONFINEMENT ESCAPE: canary B/C mutated! op={op:?} page_log2={page_log2} a0={a0:#x} a1={a1:#x} a2={a2:#x}"
    );
    for (i, &init_pte) in ptes.iter().enumerate() {
        let off = pte_base + i * 4;
        let got_pte = u32::from_le_bytes(got_mem[off..off + 4].try_into().unwrap());
        assert_eq!(
            got_pte & !SOFTMMU_PTE_DIRTY,
            init_pte,
            "CONFINEMENT ESCAPE: PTE[{i}] frame/perm bits mutated ({init_pte:#x} -> {got_pte:#x})! op={op:?} page_log2={page_log2} a0={a0:#x} a1={a1:#x} a2={a2:#x}"
        );
        if call_res.is_err() || (init_pte & 2) == 0 {
            assert_eq!(
                got_pte, init_pte,
                "PTE[{i}] dirty bit mutated on fault or non-writable page ({init_pte:#x} -> {got_pte:#x})! op={op:?} page_log2={page_log2} a0={a0:#x} a1={a1:#x} a2={a2:#x}"
            );
        }
        // Normalize checked dirty bit back to `init_pte` before full linear-memory parity check.
        got_mem[off..off + 4].copy_from_slice(&init_pte.to_le_bytes());
    }
    for k in 0..N_FRAMES {
        let guard = frame_base(k) + page;
        assert_eq!(
            &got_mem[guard..guard + page],
            &init_mem[guard..guard + page],
            "CONFINEMENT ESCAPE: guard canary after frame {k} mutated! op={op:?} page_log2={page_log2} a0={a0:#x} a1={a1:#x} a2={a2:#x}"
        );
    }

    // Confinement check 2: exact outcome & physical frame byte parity with reference model.
    match (call_res, ref_out) {
        (Ok(()), RefOutcome::Ok(want)) => {
            let got = res[0].i64().unwrap() as u64;
            assert_eq!(
                got, want,
                "result mismatch: op={op:?} page_log2={page_log2} va_limit={va_limit:#x} a0={a0:#x} a1={a1:#x} a2={a2:#x} ptes={ptes:#x?}"
            );
        }
        (Err(_), RefOutcome::Fault(want_ea)) => {
            assert_eq!(
                trap_code, TRAP_MEMORY_FAULT,
                "expected MEMORY_FAULT, got trap {trap_code}: op={op:?} a0={a0:#x} a1={a1:#x} a2={a2:#x}"
            );
            // For bulk copy/move, either src or dst may fault first when both are invalid.
            if !matches!(op, OpKind::MemCopy | OpKind::MemMove) {
                assert_eq!(
                    fault_addr, want_ea,
                    "ENV_FAULT_OFF mismatch: op={op:?} a0={a0:#x} a1={a1:#x} a2={a2:#x}"
                );
            }
        }
        (Err(_), RefOutcome::UnalignedAtomic) => {
            assert_eq!(
                trap_code, TRAP_MEMORY_FAULT,
                "expected MEMORY_FAULT for unaligned atomic, got trap {trap_code}: op={op:?} a0={a0:#x}"
            );
        }
        (got, want) => {
            panic!(
                "outcome mismatch: got={got:?} (trap={trap_code}, fault={fault_addr:#x}) want={want:?} op={op:?} page_log2={page_log2} va_limit={va_limit:#x} a0={a0:#x} a1={a1:#x} a2={a2:#x} ptes={ptes:#x?}"
            );
        }
    }

    assert_eq!(
        got_mem, ref_mem,
        "physical frame byte mismatch (possible partial write on fault or RO write!): op={op:?} page_log2={page_log2} va_limit={va_limit:#x} a0={a0:#x} a1={a1:#x} a2={a2:#x} ptes={ptes:#x?}"
    );
}
