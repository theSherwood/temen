//! Dedicated Software MMU tests (`#3446`): non-contiguous physical frames, `PROT_RO`/`PROT_NONE`
//! fault-before-write on cross-page scalar/SIMD/bulk ops, and `repeat=2` mirrored circular queues
//! across 4 KiB (`page_log2 = 12`), 16 KiB (`page_log2 = 14`), and 64 KiB (`page_log2 = 16`) pages.

use temen_wasm_jit::{
    compile_module_tierup_paged, ENV_FAULT_OFF, SOFTMMU_PTE_READ, SOFTMMU_PTE_RW, TRAP_MEMORY_FAULT,
};
use wasmi::{Caller, Config, Engine, Linker, Memory, MemoryType, Module as WModule, Store, Val};

const ENV_PTR: u32 = 1024;
const PT_BASE: u32 = 0x4000;
const FRAME_BASE: u32 = 0x1_0000;

fn parse(src: &str) -> temen_ir::Module {
    let m = temen_text::parse_module(src).expect("parse");
    temen_verify::verify_module(&m).expect("verify");
    m
}

struct SoftMmuHarness {
    store: Store<i32>,
    memory: Memory,
    instance: wasmi::Instance,
}

impl SoftMmuHarness {
    fn new(src: &str, page_log2: u8, ptes: &[u32], frame_pages: u32) -> Self {
        let m = parse(src);
        let (wasm, emitted) = compile_module_tierup_paged(&m, false, page_log2).expect("emit");
        assert!(emitted.iter().all(|&e| e), "all funcs emit: {emitted:?}");
        let mut config = Config::default();
        config.wasm_simd(true);
        let engine = Engine::new(&config);
        let module = WModule::new(&engine, &wasm).expect("validates");
        let mut store: Store<i32> = Store::new(&engine, 0);
        let page_size = 1u32 << page_log2;
        let need = FRAME_BASE + frame_pages * page_size;
        let wasm_pages = need.div_ceil(1 << 16) + 1;
        let memory = Memory::new(&mut store, MemoryType::new(wasm_pages, None)).unwrap();
        let pt_bytes: Vec<u8> = ptes.iter().flat_map(|p| p.to_le_bytes()).collect();
        memory
            .write(&mut store, PT_BASE as usize, &pt_bytes)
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
                |_: Caller<'_, i32>, _: i32, _: i32| unreachable!("pure"),
            )
            .unwrap();
        let instance = linker
            .instantiate(&mut store, &module)
            .unwrap()
            .start(&mut store)
            .unwrap();
        let va_limit = (ptes.len() as u64) << page_log2;
        instance
            .get_global(&store, "mapped")
            .unwrap()
            .set(&mut store, Val::I64(va_limit as i64))
            .unwrap();
        instance
            .get_global(&store, "pagestate")
            .unwrap()
            .set(&mut store, Val::I32(PT_BASE as i32))
            .unwrap();
        Self {
            store,
            memory,
            instance,
        }
    }

    fn call(&mut self, func: &str, args: &[i64]) -> Result<i64, (i32, i64)> {
        *self.store.data_mut() = 0;
        let f = self.instance.get_func(&self.store, func).expect("export");
        let mut params = vec![Val::I32(FRAME_BASE as i32), Val::I32(ENV_PTR as i32)];
        params.extend(args.iter().map(|&a| Val::I64(a)));
        let mut out = [Val::I64(0)];
        match f.call(&mut self.store, &params, &mut out) {
            Ok(()) => Ok(out[0].i64().unwrap()),
            Err(_) => {
                let mut slot = [0u8; 8];
                self.memory
                    .read(&self.store, ENV_PTR as usize + ENV_FAULT_OFF, &mut slot)
                    .unwrap();
                Err((*self.store.data(), i64::from_le_bytes(slot)))
            }
        }
    }
}

const OPS: &str = r#"memory 20
func (i64, i64) -> (i64) {
block 0 (va: i64, vv: i64) {
  i64.store va vv
  vr = i64.load va
  return vr
  }
}
func (i64, i64, i64) -> (i64) {
block 0 (va: i64, vlo: i64, vhi: i64) {
  v0 = i64x2.splat vlo
  v1 = i64x2.replace_lane 1 v0 vhi
  v128.store va v1
  v2 = v128.load va
  r0 = i64x2.extract_lane 0 v2
  r1 = i64x2.extract_lane 1 v2
  rx = i64.xor r0 r1
  return rx
  }
}
func (i64, i64, i64) -> (i64) {
block 0 (vdst: i64, vsrc: i64, vlen: i64) {
  mem.move vdst vsrc vlen
  vr = i64.load vdst
  return vr
  }
}
func (i64, i64, i64) -> (i64) {
block 0 (vdst: i64, vbyte: i64, vlen: i64) {
  vb = i32.wrap_i64 vbyte
  mem.fill vdst vb vlen
  vr = i64.load vdst
  return vr
  }
}
"#;

#[test]
fn softmmu_non_contiguous_frames_scalar_v128_and_bulk() {
    for page_log2 in [12u8, 14, 16] {
        let pg = 1u32 << page_log2;
        let p = |frame: u32| (FRAME_BASE + frame * pg) | SOFTMMU_PTE_RW;
        // Scramble physical frames: vpn 0 = NULL guard, vpn 1 -> frame 5, vpn 2 -> frame 1, vpn 3 -> frame 7.
        let ptes = [0u32, p(5), p(1), p(7)];
        let mut h = SoftMmuHarness::new(OPS, page_log2, &ptes, 10);

        // 1. Cross-page i64 store/load across vpn 1 -> vpn 2 (non-contiguous frames 5 and 1!).
        let boundary = (2 * pg) as i64;
        let val = 0x1122_3344_5566_7788u64 as i64;
        assert_eq!(h.call("f0", &[boundary - 3, val]), Ok(val));
        // Verify exact physical bytes landed in frame 5 tail and frame 1 head.
        let mut tail = [0u8; 3];
        let mut head = [0u8; 5];
        h.memory
            .read(&h.store, (FRAME_BASE + 5 * pg + pg - 3) as usize, &mut tail)
            .unwrap();
        h.memory
            .read(&h.store, (FRAME_BASE + pg) as usize, &mut head)
            .unwrap();
        let mut combined = [0u8; 8];
        combined[..3].copy_from_slice(&tail);
        combined[3..].copy_from_slice(&head);
        assert_eq!(i64::from_le_bytes(combined), val);

        // 2. Cross-page v128 store/load across vpn 2 -> vpn 3 (frames 1 and 7).
        let b2 = (3 * pg) as i64;
        let lo = 0x0102_0304_0506_0708i64;
        let hi = 0x090a_0b0c_0d0e_0f10i64;
        assert_eq!(h.call("f1", &[b2 - 5, lo, hi]), Ok(lo ^ hi));

        // 3. Multi-page mem.fill + overlapping forward & backward mem.move across all 3 scrambled pages.
        let start = pg as i64;
        assert_eq!(
            h.call("f3", &[start, 0xAB, (2 * pg) as i64]),
            Ok(0xABAB_ABAB_ABAB_ABABu64 as i64)
        );
        // Write a distinct pattern at start + 0..16, overlap-move forward across page boundary.
        assert_eq!(
            h.call("f0", &[start, 0x0123_4567_89AB_CDEF]),
            Ok(0x0123_4567_89AB_CDEF)
        );
        let move_len = (pg + 64) as i64;
        assert_eq!(
            h.call("f2", &[start + 16, start, move_len]),
            Ok(0x0123_4567_89AB_CDEF)
        );
        // Overlap-move backward from start + 16 back to start + 8.
        assert_eq!(
            h.call("f2", &[start + 8, start + 16, move_len]),
            Ok(0x0123_4567_89AB_CDEF)
        );
    }
}

#[test]
fn softmmu_ro_fault_before_write_on_cross_page_ops() {
    for page_log2 in [12u8, 14, 16] {
        let pg = 1u32 << page_log2;
        let rw = |frame: u32| (FRAME_BASE + frame * pg) | SOFTMMU_PTE_RW;
        let ro = |frame: u32| (FRAME_BASE + frame * pg) | SOFTMMU_PTE_READ;
        // vpn 0 = NULL, vpn 1 = RW (frame 0), vpn 2 = RO (frame 1), vpn 3 = PROT_NONE (0).
        let ptes = [0u32, rw(0), ro(1), 0u32];
        let mut h = SoftMmuHarness::new(OPS, page_log2, &ptes, 4);

        let sentinel = 0x55u8;
        let frame0 = FRAME_BASE as usize;
        h.memory
            .write(&mut h.store, frame0, &vec![sentinel; pg as usize])
            .unwrap();

        let b_ro = (2 * pg) as i64;
        // Cross-page i64.store into RO vpn 2 must trap with exact `ea` and leave frame 0 untouched!
        assert_eq!(
            h.call("f0", &[b_ro - 4, 0xDEAD_BEEF]),
            Err((TRAP_MEMORY_FAULT, b_ro - 4))
        );
        let mut check = vec![0u8; pg as usize];
        h.memory.read(&h.store, frame0, &mut check).unwrap();
        assert!(
            check.iter().all(|&b| b == sentinel),
            "page_log2={page_log2}: cross-page i64.store mutated RW page before RO fault"
        );

        // Cross-page v128.store into RO vpn 2 must trap with exact `ea` and leave frame 0 untouched!
        assert_eq!(
            h.call("f1", &[b_ro - 12, 0x1111, 0x2222]),
            Err((TRAP_MEMORY_FAULT, b_ro - 12))
        );
        h.memory.read(&h.store, frame0, &mut check).unwrap();
        assert!(
            check.iter().all(|&b| b == sentinel),
            "page_log2={page_log2}: cross-page v128.store mutated RW page before RO fault"
        );

        // Cross-page mem.fill into RO vpn 2 must trap with exact `dst` and leave frame 0 untouched!
        assert_eq!(
            h.call("f3", &[b_ro - 32, 0xFF, 64]),
            Err((TRAP_MEMORY_FAULT, b_ro - 32))
        );
        h.memory.read(&h.store, frame0, &mut check).unwrap();
        assert!(
            check.iter().all(|&b| b == sentinel),
            "page_log2={page_log2}: cross-page mem.fill mutated RW page before RO fault"
        );
    }
}

#[test]
fn softmmu_repeat2_mirrored_circular_queue() {
    for page_log2 in [12u8, 14, 16] {
        let pg = 1u32 << page_log2;
        let ring_frame = (FRAME_BASE + 2 * pg) | SOFTMMU_PTE_RW;
        // vpn 1 and vpn 2 BOTH map to `ring_frame` — a `repeat=2` mirrored circular queue!
        let ptes = [0u32, ring_frame, ring_frame];
        let mut h = SoftMmuHarness::new(OPS, page_log2, &ptes, 4);

        // Write an 8-byte word straddling the end of vpn 1 into vpn 2 -> wraps seamlessly to offset 0!
        let wrap_va = (2 * pg - 3) as i64;
        let word = 0x1020_3040_5060_7080i64;
        assert_eq!(h.call("f0", &[wrap_va, word]), Ok(word));

        // Reading at vpn 1 offset 0 must see the upper 5 bytes written across the wrap boundary!
        let mut head = [0u8; 5];
        h.memory
            .read(&h.store, (FRAME_BASE + 2 * pg) as usize, &mut head)
            .unwrap();
        assert_eq!(head, word.to_le_bytes()[3..]);

        // v128 store straddling the mirror boundary wraps seamlessly too.
        let lo = 0xAAAA_BBBB_CCCC_DDDDu64 as i64;
        let hi = 0x1111_2222_3333_4444u64 as i64;
        assert_eq!(h.call("f1", &[(2 * pg - 6) as i64, lo, hi]), Ok(lo ^ hi));
    }
}
