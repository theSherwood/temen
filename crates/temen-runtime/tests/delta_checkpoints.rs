//! Cranelift native write-protect dirty-page tracking (`DirtyBitmap`) and incremental on-disk
//! `PageImage` delta artifacts with bounded run folding (`#3314`).

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Barrier, Mutex};

use temen_ir::Module;
use temen_kernel::{
    CapOutcome, ContextExit, ContextId, DomainControl, DomainId, FuelCell, GuestMem, MemSpaceId,
    PageProt, Trap,
};
use temen_runtime::mem::BytecodeMem;
use temen_runtime::page_image::{PageEntry, PageImage, PAGE_SIZE};
use temen_runtime::region::RuntimeSharedRegion;
use temen_runtime::{
    apply_page_delta, artifact_digest, compile_bytecode, decode_runtime_artifact,
    decode_runtime_artifact_or_delta, diff_page_snaps, encode_delta_artifact,
    encode_runtime_artifact, materialize_artifact_chain, module_digest, run, thaw, CapHandler,
    DeltaArchive, DeltaEmitKind, DeltaFoldPolicy, Engine, RunConfig, RunMode, RuntimeArtifact,
    RuntimeSnapshotError,
};
use temen_snapshot::runtime::{DeltaBaseSnap, PageSnap, PageSnapState, RegionSnap};
use temen_snapshot::PAGE;

#[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
use temen_jit::kernel_engine::{
    BridgeCapOutcome, BridgeErr, KernelBridge, KernelInitialData, KernelMemory, PollOutcome,
};
#[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
use temen_runtime::compile_cranelift;

struct XorShift64(u64);

impl XorShift64 {
    fn new(seed: u64) -> Self {
        Self(seed.max(1))
    }

    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
}

fn parse(src: &str) -> (Module, [u8; 32]) {
    let m = temen_text::parse_module(src).unwrap_or_else(|e| panic!("parse failed: {e:?}\n{src}"));
    temen_verify::verify_module(&m).unwrap_or_else(|e| panic!("verify failed: {e:?}\n{src}"));
    let digest = module_digest(&m);
    (m, digest)
}

fn minimal_artifact(
    mapped_bytes: u64,
    pages: Vec<PageSnap>,
    regions: Vec<RegionSnap>,
) -> RuntimeArtifact {
    let reserved_log2 = mapped_bytes
        .max(1 << 16)
        .next_power_of_two()
        .trailing_zeros() as u8;
    RuntimeArtifact {
        module_digest: [0x42; 32],
        reserved_log2,
        mapped_bytes,
        root_tls: 0,
        attestation: 0,
        pages,
        threads: vec![],
        fibers: vec![],
        serve_handlers: vec![],
        budgets: vec![],
        regions,
        pipes: vec![],
        detached_children: vec![],
        twins: vec![],
        handles: vec![],
        jit_table_log2: 0,
        jit_tables: vec![],
        host_caps: vec![],
        context_frames: vec![],
        delta_base: None,
        passive_domains: vec![],
        svc_notify: None,
        pending_svc_reqs: vec![],
        pending_calls: vec![],
        pending_passive: vec![],
        va_reservations: vec![],
        fiber_notify: None,
        demand_pager: None,
    }
}

#[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
#[test]
fn cranelift_wp_dirty_tracking_inertness_and_protect_faults() {
    let hp = temen_mem::host_page_size();
    let null_guard = temen_ir::module_null_guard();
    let initial_log2 = 20u8; // 1 MiB
    let reserved_log2 = 22u8; // 4 MiB

    let init = vec![
        KernelInitialData {
            offset: null_guard + hp,
            readonly: true,
            bytes: vec![0xAA; hp as usize],
        },
        KernelInitialData {
            offset: null_guard + 2 * hp,
            readonly: false,
            bytes: vec![0xBB; 128],
        },
    ];

    let unarmed = KernelMemory::try_new_growable(initial_log2, reserved_log2, &init).unwrap();
    let armed = KernelMemory::try_new_growable(initial_log2, reserved_log2, &init).unwrap();
    assert!(!armed.is_dirty_tracking_enabled());
    assert!(armed.enable_dirty_tracking());
    assert!(armed.is_dirty_tracking_enabled());

    // Invariant #9b: `page_runs()` and `page_prot()` must be identical armed vs unarmed.
    assert_eq!(armed.page_runs(), unarmed.page_runs());
    for pg in 0..16 {
        assert_eq!(armed.page_prot(pg), unarmed.page_prot(pg));
    }

    // Reads on WP-protected RW pages must not dirty anything and must return identical bytes.
    let mut b_u = [0u8; 64];
    let mut b_a = [0u8; 64];
    unarmed.read_bytes(null_guard + 2 * hp, &mut b_u).unwrap();
    armed.read_bytes(null_guard + 2 * hp, &mut b_a).unwrap();
    assert_eq!(b_u, b_a);
    assert_eq!(armed.take_dirty_pages_and_rearm(), Some(vec![]));

    // Real guest `PageProt::Ro` write MUST still fail with `Trap::MemoryFault` even with WP armed.
    assert_eq!(
        unarmed.write_bytes(null_guard + hp, &[1, 2, 3, 4]),
        Err(Trap::MemoryFault)
    );
    assert_eq!(
        armed.write_bytes(null_guard + hp, &[1, 2, 3, 4]),
        Err(Trap::MemoryFault)
    );
    // And a real guest `PageProt::None` (NULL guard) read/write MUST fail identically.
    if null_guard > 0 {
        assert_eq!(armed.read_bytes(0, &mut b_a[..4]), Err(Trap::MemoryFault));
        assert_eq!(armed.write_bytes(0, &[1, 2, 3, 4]), Err(Trap::MemoryFault));
    }

    // Writes to logical RW pages succeed transparently and report exact 4 KiB dirty pages.
    let rw_off = null_guard + 5 * hp;
    unarmed
        .write_bytes(rw_off + 17, &[0x11, 0x22, 0x33])
        .unwrap();
    armed.write_bytes(rw_off + 17, &[0x11, 0x22, 0x33]).unwrap();
    let dirty = armed.take_dirty_pages_and_rearm().unwrap();
    let first_4k = rw_off / PAGE_SIZE;
    let sub_4k = hp / PAGE_SIZE;
    let expected: Vec<u64> = (first_4k..first_4k + sub_4k).collect();
    assert_eq!(dirty, expected);

    // Dynamic `protect(Ro)` must clear WP eligibility BEFORE downgrading OS protection so a write
    // to that page immediately faults with `Trap::MemoryFault`!
    unarmed.protect(rw_off, hp, PageProt::Ro).unwrap();
    armed.protect(rw_off, hp, PageProt::Ro).unwrap();
    assert_eq!(armed.page_runs(), unarmed.page_runs());
    assert_eq!(armed.write_bytes(rw_off, &[0xFF]), Err(Trap::MemoryFault));

    // Re-protecting back to `Rw` restores writability and marks dirty cleanly.
    unarmed.protect(rw_off, hp, PageProt::Rw).unwrap();
    armed.protect(rw_off, hp, PageProt::Rw).unwrap();
    assert_eq!(armed.page_runs(), unarmed.page_runs());
    unarmed.write_bytes(rw_off, &[0x5A]).unwrap();
    armed.write_bytes(rw_off, &[0x5A]).unwrap();

    // `unmap_range` -> `MemoryFault`; `map_anon(Rw)` -> writable; `grow` -> writable.
    let hole_off = null_guard + 8 * hp;
    unarmed.unmap_range(hole_off, hp).unwrap();
    armed.unmap_range(hole_off, hp).unwrap();
    assert_eq!(armed.page_runs(), unarmed.page_runs());
    assert_eq!(armed.write_bytes(hole_off, &[1]), Err(Trap::MemoryFault));
    assert_eq!(
        armed.read_bytes(hole_off, &mut b_a[..4]),
        Err(Trap::MemoryFault)
    );

    unarmed.map_anon(hole_off, hp, PageProt::Rw).unwrap();
    armed.map_anon(hole_off, hp, PageProt::Rw).unwrap();
    unarmed.write_bytes(hole_off + 8, &[0x77; 8]).unwrap();
    armed.write_bytes(hole_off + 8, &[0x77; 8]).unwrap();

    let new_sz = (1u64 << initial_log2) + 4 * hp;
    unarmed.grow(new_sz).unwrap();
    armed.grow(new_sz).unwrap();
    assert_eq!(armed.page_runs(), unarmed.page_runs());
    let tail_off = 1u64 << initial_log2;
    unarmed.write_bytes(tail_off + 16, &[0x99; 16]).unwrap();
    armed.write_bytes(tail_off + 16, &[0x99; 16]).unwrap();

    // §13 SharedRegion alias must stay inert (never WP-protected) and match byte-for-byte.
    let gran = unarmed.region_page_size();
    let reg = RuntimeSharedRegion::try_new_embedder(gran, 9001, MemSpaceId(9001), false)
        .expect("shared region");
    let alias_off = ((null_guard + 10 * hp).div_ceil(gran)) * gran;
    unarmed
        .map_region(alias_off, 0, gran, true, Arc::clone(&reg) as _)
        .unwrap();
    armed
        .map_region(alias_off, 0, gran, true, Arc::clone(&reg) as _)
        .unwrap();
    armed.write_bytes(alias_off + 4, &[0xDE, 0xAD]).unwrap();
    assert_eq!(armed.page_runs(), unarmed.page_runs());

    let img_u = PageImage::capture_guest_mem(unarmed.as_ref(), &[]);
    let img_a = PageImage::capture_guest_mem(armed.as_ref(), &[]);
    assert_eq!(img_a.mapped_bytes(), img_u.mapped_bytes());
    assert_eq!(img_a.pages(), img_u.pages());

    armed.disable_dirty_tracking();
    assert!(!armed.is_dirty_tracking_enabled());
}

#[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
#[test]
fn cranelift_wp_dirty_tracking_matches_full_scan_and_multithreaded_stores() {
    let hp = temen_mem::host_page_size();
    let null_guard = temen_ir::module_null_guard();
    let kmem = KernelMemory::try_new_growable(20, 22, &[]).unwrap(); // 1 MiB mapped, 4 MiB res
    assert!(kmem.enable_dirty_tracking());

    let mut prev = PageImage::capture_kernel_mem_tracked(&kmem, &[], None);
    let mut rng = XorShift64::new(0x00C0_FFEE_3314);
    let min_pg = (null_guard / PAGE_SIZE) as usize;

    // 1. Randomized sequential checkpoints: writes, zeroing back to 0, protect transitions, grow.
    for step in 0..24u64 {
        let mapped = kmem.window_size();
        let max_pg = (mapped / PAGE_SIZE) as usize;
        let n_ops = 1 + (rng.next() % 8) as usize;
        for _ in 0..n_ops {
            let pg = min_pg + (rng.next() as usize % (max_pg - min_pg));
            let off = (pg as u64) * PAGE_SIZE;
            if kmem.page_prot(off / hp) != PageProt::Rw {
                continue;
            }
            if rng.next().is_multiple_of(5) {
                // Zero the whole 4 KiB page to test zero-elision + tombstones.
                let zeros = [0u8; PAGE];
                kmem.write_bytes(off, &zeros).unwrap();
            } else {
                let in_pg = rng.next() % (PAGE_SIZE - 8);
                let val = rng.next().to_le_bytes();
                kmem.write_bytes(off + in_pg, &val).unwrap();
            }
        }
        if step == 7 {
            let prot_off = ((null_guard + 4 * hp) / hp) * hp;
            kmem.protect(prot_off, hp, PageProt::Ro).unwrap();
        } else if step == 14 {
            kmem.grow(mapped + 4 * hp).unwrap();
        } else if step == 19 {
            let prot_off = ((null_guard + 4 * hp) / hp) * hp;
            kmem.protect(prot_off, hp, PageProt::Rw).unwrap();
        }

        let tracked = PageImage::capture_kernel_mem_tracked(&kmem, &[], Some(&prev));
        let oracle = PageImage::capture_guest_mem(kmem.as_ref(), &[]);
        assert_eq!(
            tracked.mapped_bytes(),
            oracle.mapped_bytes(),
            "step {step} mapped_bytes mismatch"
        );
        assert_eq!(
            tracked.pages(),
            oracle.pages(),
            "step {step} pages mismatch between WP tracked capture and full compare-by-page"
        );

        // Clean pages must share Arc pointers across adjacent incremental captures.
        if step > 0 && step != 7 && step != 14 && step != 19 {
            let mut shared = 0usize;
            for (pg, entry) in tracked.pages() {
                if let (Some(PageEntry::ReadWrite(p)), PageEntry::ReadWrite(n)) =
                    (prev.pages().get(pg), entry)
                {
                    if Arc::ptr_eq(p, n) {
                        shared += 1;
                    }
                }
            }
            if prev.pages().len() > 16 {
                assert!(shared > 0, "step {step} failed to Arc-share clean pages");
            }
        }
        prev = tracked;
    }

    // 2. Multi-threaded concurrent native stores racing on BOTH the same host page and distinct
    //    host pages simultaneously while write-protect tracking is armed.
    let nthreads = 4usize;
    let barrier = Arc::new(Barrier::new(nthreads));
    let shared_page_off = null_guard + 16 * hp;
    let mut handles = Vec::new();
    for tid in 0..nthreads {
        let m = Arc::clone(&kmem);
        let b = Arc::clone(&barrier);
        let priv_off = null_guard + (20 + tid as u64) * hp;
        handles.push(std::thread::spawn(move || {
            b.wait();
            // All threads race to store into the SAME write-protected host page at disjoint offsets.
            let payload = (0xABCD_0000u64 + tid as u64).to_le_bytes();
            m.write_bytes(shared_page_off + (tid as u64) * 16, &payload)
                .expect("concurrent store to shared WP page must never MemoryFault");
            // Each thread also writes its own distinct host page.
            m.write_bytes(priv_off + 8, &payload)
                .expect("concurrent store to private WP page must succeed");
        }));
    }
    for h in handles {
        h.join().unwrap();
    }

    let tracked = PageImage::capture_kernel_mem_tracked(&kmem, &[], Some(&prev));
    let oracle = PageImage::capture_guest_mem(kmem.as_ref(), &[]);
    assert_eq!(tracked.mapped_bytes(), oracle.mapped_bytes());
    assert_eq!(tracked.pages(), oracle.pages());
    for tid in 0..nthreads {
        let mut got = [0u8; 8];
        kmem.read_bytes(shared_page_off + (tid as u64) * 16, &mut got)
            .unwrap();
        assert_eq!(u64::from_le_bytes(got), 0xABCD_0000u64 + tid as u64);
    }
}

#[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
struct NoopKernelBridge;

#[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
impl KernelBridge for NoopKernelBridge {
    fn on_poll(
        &self,
        _flags: u64,
        _upcall_depth: u32,
        _fuel: &mut FuelCell,
    ) -> Result<PollOutcome, Trap> {
        Ok(PollOutcome::Continue)
    }
    fn on_fuel_refill(&self, _fuel: &mut FuelCell) -> Result<(), Trap> {
        Err(Trap::OutOfFuel)
    }
    fn futex_wait(
        &self,
        _addr: u64,
        _expected: i64,
        _width64: bool,
        _timeout_ns: i64,
        _fuel: &mut FuelCell,
    ) -> Result<i32, BridgeErr> {
        Err(Trap::MemoryFault.into())
    }
    fn futex_notify(&self, _addr: u64, _count: u32) -> Result<i32, Trap> {
        Err(Trap::MemoryFault)
    }
    fn thread_spawn(
        &self,
        _unit_id: u32,
        _func_idx: u32,
        _arg0: i64,
        _arg1: i64,
        _fuel: &mut FuelCell,
    ) -> Result<i32, Trap> {
        Err(Trap::ThreadFault)
    }
    fn thread_join(&self, _handle: i32, _fuel: &mut FuelCell) -> Result<(i64, i64), BridgeErr> {
        Err(Trap::ThreadFault.into())
    }
    fn fiber_new(&self, _func_idx: u32, _arg0: i64) -> Result<i64, Trap> {
        Err(Trap::FiberFault)
    }
    fn fiber_resume(
        &self,
        _handle: i64,
        _val: i64,
        _block: bool,
        _fuel: &mut FuelCell,
        _carrier_tls: &mut i64,
    ) -> Result<(i32, i64), BridgeErr> {
        Err(Trap::FiberFault.into())
    }
    fn fiber_suspend(&self, _val: i64) -> Result<i64, BridgeErr> {
        Err(Trap::FiberFault.into())
    }
    fn cap_call(
        &self,
        _handle: i32,
        _type_id: u32,
        _op: u32,
        _args: &[i64],
        _results: &mut [i64],
        _upcall_depth: u32,
        _fuel: &mut FuelCell,
        _carrier_tls: &mut i64,
    ) -> Result<BridgeCapOutcome, Trap> {
        Err(Trap::CapFault)
    }
}

#[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
#[test]
fn cranelift_jit_native_stores_feed_dirty_bitmap_and_ro_still_traps() {
    // Compile a real Cranelift module that stores directly into linear memory (via JIT-emitted
    // machine code, bypassing host `write_bytes`) and verifies:
    // (a) native JIT stores to WP-protected RW pages transparently fault -> upgrade -> mark DirtyBitmap,
    // (b) native JIT stores to a real guest RO page STILL trap `Trap::MemoryFault` with WP armed!
    let hp = temen_mem::host_page_size();
    let null_guard = temen_ir::module_null_guard();
    let ro_off = null_guard + hp;
    let rw_a = null_guard + 2 * hp;
    let rw_b = null_guard + 6 * hp;

    let src = format!(
        r#"
memory 18
func (i64) -> (i64) {{
block 0 (vmode: i64) {{
  vone = i64.const 1
  vis_ro = i64.eq vmode vone
  br_if vis_ro 2 () 1 ()
}}
block 1 () {{
  vp1 = i64.const {rw_a}
  vv1 = i64.const 123456789012345678
  i64.store vp1 vv1
  vp2 = i64.const {rw_b}
  vv2 = i64.const 987654321098765432
  i64.store vp2 vv2
  vret = i64.const 42
  return vret
}}
block 2 () {{
  vpro = i64.const {ro_off}
  vvbad = i64.const 99
  i64.store vpro vvbad
  vz = i64.const 0
  return vz
}}
}}
"#
    );
    let (m, _) = parse(&src);
    let Engine::Cranelift(compiled) = compile_cranelift(&m).unwrap() else {
        panic!("expected Cranelift engine");
    };
    let kmem = KernelMemory::try_new_growable(
        18,
        20,
        &[KernelInitialData {
            offset: ro_off,
            readonly: true,
            bytes: vec![0x11, 0x22, 0x33, 0x44],
        }],
    )
    .unwrap();
    assert!(kmem.enable_dirty_tracking());
    let base_img = PageImage::capture_kernel_mem_tracked(&kmem, &[], None);

    // Run native JIT stores to `rw_a` and `rw_b` (no host write_bytes — pure JIT machine stores!).
    let poll = AtomicU64::new(0);
    let mut fuel = FuelCell::unlimited();
    let mut tls = 0i64;
    let res = compiled.run_entry(
        0,
        &[0],
        &kmem,
        &poll,
        &mut fuel,
        &mut tls,
        Arc::new(NoopKernelBridge),
    );
    assert_eq!(
        res,
        Ok(vec![42]),
        "JIT stores to WP-protected RW pages must not trap"
    );

    // Dirty tracking must have captured the exact JIT-written pages and match full scan!
    let next_img = PageImage::capture_kernel_mem_tracked(&kmem, &[], Some(&base_img));
    let oracle_img = PageImage::capture_guest_mem(kmem.as_ref(), &[]);
    assert_eq!(next_img.pages(), oracle_img.pages());
    assert!(next_img.pages().contains_key(&(rw_a / PAGE_SIZE)));
    assert!(next_img.pages().contains_key(&(rw_b / PAGE_SIZE)));
    assert!(!next_img
        .pages()
        .contains_key(&((null_guard + 4 * hp) / PAGE_SIZE)));

    // Now run mode = 1: native JIT store into the real guest `PageProt::Ro` segment MUST trap!
    let ro_res = compiled.run_entry(
        0,
        &[1],
        &kmem,
        &poll,
        &mut fuel,
        &mut tls,
        Arc::new(NoopKernelBridge),
    );
    assert_eq!(
        ro_res,
        Err(Trap::MemoryFault),
        "native JIT store to real guest PageProt::Ro page MUST still trap MemoryFault with WP armed"
    );
}

#[test]
fn delta_archive_50_checkpoint_differential_equivalence_across_policies() {
    let policies = [
        DeltaFoldPolicy::default(), // max_chain_len = 8, max_delta_ratio_pct = 50
        DeltaFoldPolicy {
            max_chain_len: 4,
            max_delta_ratio_pct: 0, // always fold to full Base
        },
        DeltaFoldPolicy {
            max_chain_len: 3,
            max_delta_ratio_pct: 80,
        },
        DeltaFoldPolicy {
            max_chain_len: 1,
            max_delta_ratio_pct: 50,
        },
    ];

    for (p_idx, policy) in policies.into_iter().enumerate() {
        let mut rng = XorShift64::new(0x000D_E17A_0001 + p_idx as u64);
        let mut archive = DeltaArchive::new(policy);
        let mut full_history: Vec<(RuntimeArtifact, [u8; 32], DeltaEmitKind)> = Vec::new();

        let region_bytes = vec![0x5E; 4 * PAGE];
        let regions = vec![RegionSnap {
            id: 7,
            bytes: region_bytes,
            sealed_write: false,
        }];
        let mut mapped_bytes = 64 * PAGE_SIZE; // 256 KiB initial
        let mut live_pages: BTreeMap<u64, PageSnapState> = BTreeMap::new();
        // Seed initial non-zero pages + NULL guard.
        live_pages.insert(0, PageSnapState::Unmapped);
        live_pages.insert(1, PageSnapState::Unmapped);
        for pg in 4..20u64 {
            let mut buf = vec![0u8; PAGE];
            buf[0..8].copy_from_slice(&(pg * 17 + 1).to_le_bytes());
            live_pages.insert(pg, PageSnapState::ReadWrite(Some(buf)));
        }

        let mut full_total_bytes = 0usize;
        let mut saw_fold = false;

        for step in 0..50usize {
            // Mutate mapped_bytes (grow and occasional shrink) and randomized page states.
            if step == 15 {
                mapped_bytes += 16 * PAGE_SIZE;
            } else if step == 33 {
                mapped_bytes -= 8 * PAGE_SIZE;
                let max_pg = mapped_bytes / PAGE_SIZE;
                live_pages.retain(|&pg, _| pg < max_pg);
            } else if step == 41 {
                mapped_bytes += 12 * PAGE_SIZE;
            }

            let max_pg = mapped_bytes / PAGE_SIZE;
            let n_muts = 1 + (rng.next() % 5) as usize;
            for _ in 0..n_muts {
                let pg = 2 + (rng.next() % (max_pg - 2));
                match rng.next() % 6 {
                    0 | 1 => {
                        let mut buf = vec![0u8; PAGE];
                        buf[0..8].copy_from_slice(&rng.next().to_le_bytes());
                        buf[PAGE - 8..].copy_from_slice(&(step as u64).to_le_bytes());
                        live_pages.insert(pg, PageSnapState::ReadWrite(Some(buf)));
                    }
                    2 => {
                        // Zero back to canonical all-zero ReadWrite (tombstone test!).
                        live_pages.remove(&pg);
                    }
                    3 => {
                        if rng.next().is_multiple_of(2) {
                            live_pages.insert(pg, PageSnapState::ReadOnly(None));
                        } else {
                            let mut buf = vec![0u8; PAGE];
                            buf[0] = (step as u8).wrapping_add(1);
                            live_pages.insert(pg, PageSnapState::ReadOnly(Some(buf)));
                        }
                    }
                    4 => {
                        live_pages.insert(pg, PageSnapState::Unmapped);
                    }
                    _ => {
                        live_pages.insert(
                            pg,
                            PageSnapState::Backed {
                                region_idx: 0,
                                offset: (rng.next() % 4) * PAGE_SIZE,
                                writable: rng.next().is_multiple_of(2),
                            },
                        );
                    }
                }
            }

            let pages: Vec<PageSnap> = live_pages
                .iter()
                .map(|(&page_idx, state)| PageSnap {
                    page_idx,
                    state: state.clone(),
                })
                .collect();
            let full_art = minimal_artifact(mapped_bytes, pages, regions.clone());
            let full_wire = encode_runtime_artifact(&full_art);
            full_total_bytes += full_wire.len();

            let rec = archive.append(&full_art).expect("archive append");
            if matches!(
                rec.kind,
                DeltaEmitKind::FoldedDelta | DeltaEmitKind::FoldedBase
            ) {
                saw_fold = true;
            }
            // Read amplification invariant: chain length NEVER exceeds `max_chain_len + 1`.
            let chain = archive.chain_for(rec.digest).expect("chain_for");
            assert!(
                chain.len() <= (policy.max_chain_len + 1) as usize,
                "policy {policy:?} step {step}: chain len {} exceeded bound {}",
                chain.len(),
                policy.max_chain_len + 1
            );

            // Resolved artifact must match full artifact structurally AND wire-byte-for-byte!
            let resolved = archive.resolve(rec.digest).expect("resolve tip");
            assert_eq!(resolved, full_art, "policy {policy:?} step {step} mismatch");
            assert_eq!(encode_runtime_artifact(&resolved), full_wire);

            full_history.push((full_art, rec.digest, rec.kind));
        }

        assert!(
            saw_fold,
            "50-checkpoint chain must trigger bounded run folding"
        );
        assert!(
            archive.total_bytes() < full_total_bytes,
            "policy {policy:?}: delta archive ({}) should be smaller than 50 full snapshots ({})",
            archive.total_bytes(),
            full_total_bytes
        );

        // Verify historical checkpoints remain resolvable AND restore identically onto BytecodeMem
        // (and KernelMemory on native)!
        for idx in [0usize, 8, 15, 25, 33, 49] {
            let (ref expected_art, digest, _) = full_history[idx];
            let resolved = archive.resolve(digest).unwrap();
            assert_eq!(&resolved, expected_art);

            let img_delta =
                PageImage::from_page_snaps(resolved.mapped_bytes, &resolved.pages).unwrap();
            let img_full =
                PageImage::from_page_snaps(expected_art.mapped_bytes, &expected_art.pages).unwrap();
            assert_eq!(img_delta.pages(), img_full.pages());

            let bmem_d = BytecodeMem::new(16, 20, &[]).unwrap();
            let bmem_f = BytecodeMem::new(16, 20, &[]).unwrap();
            img_delta
                .restore_guest_mem_with_regions(bmem_d.as_ref(), &resolved.regions, None)
                .unwrap();
            img_full
                .restore_guest_mem_with_regions(bmem_f.as_ref(), &expected_art.regions, None)
                .unwrap();
            assert_eq!(
                PageImage::capture_bytecode_mem(&bmem_d, None).pages(),
                PageImage::capture_bytecode_mem(&bmem_f, None).pages()
            );

            #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
            {
                let kmem_d = KernelMemory::try_new_growable(16, 20, &[]).unwrap();
                let kmem_f = KernelMemory::try_new_growable(16, 20, &[]).unwrap();
                img_delta
                    .restore_guest_mem_with_regions(kmem_d.as_ref(), &resolved.regions, None)
                    .unwrap();
                img_full
                    .restore_guest_mem_with_regions(kmem_f.as_ref(), &expected_art.regions, None)
                    .unwrap();
                assert_eq!(
                    PageImage::capture_guest_mem(kmem_d.as_ref(), &[]).pages(),
                    PageImage::capture_guest_mem(kmem_f.as_ref(), &[]).pages()
                );
            }
        }
    }
}

#[test]
fn delta_artifact_fail_closed_validation() {
    let mut p4 = vec![0u8; PAGE];
    p4[0] = 0x11;
    let base = minimal_artifact(
        16 * PAGE_SIZE,
        vec![PageSnap {
            page_idx: 4,
            state: PageSnapState::ReadWrite(Some(p4)),
        }],
        vec![],
    );
    let mut p5 = vec![0u8; PAGE];
    p5[0] = 0x22;
    let next = minimal_artifact(
        16 * PAGE_SIZE,
        vec![
            PageSnap {
                page_idx: 4,
                state: PageSnapState::ReadWrite(Some(vec![0x11; PAGE])),
            },
            PageSnap {
                page_idx: 5,
                state: PageSnapState::ReadWrite(Some(p5)),
            },
        ],
        vec![],
    );
    let base_bytes = encode_runtime_artifact(&base);
    let delta_bytes = encode_delta_artifact(&base_bytes, &base, &next).unwrap();

    // 1. Plain `decode_runtime_artifact` MUST fail closed on a delta artifact.
    assert_eq!(
        decode_runtime_artifact(&delta_bytes),
        Err(RuntimeSnapshotError::DeltaRequiresParent(Box::new(
            artifact_digest(&base_bytes)
        )))
    );
    assert!(decode_runtime_artifact_or_delta(&delta_bytes)
        .unwrap()
        .is_delta());

    // 2. Tampering any byte of the parent blob fails `ParentDigestMismatch`.
    let mut wrong_base = base.clone();
    wrong_base.root_tls = 999;
    let wrong_base_bytes = encode_runtime_artifact(&wrong_base);
    assert_eq!(
        materialize_artifact_chain(&[&wrong_base_bytes, &delta_bytes]),
        Err(RuntimeSnapshotError::ParentDigestMismatch)
    );

    // 3. Passing a delta as chain[0] fails closed.
    assert_eq!(
        materialize_artifact_chain(&[&delta_bytes]),
        Err(RuntimeSnapshotError::DeltaRequiresParent(Box::new(
            artifact_digest(&base_bytes)
        )))
    );

    // 4. Non-contiguous chain_depth fails closed.
    let mut bad_depth = decode_runtime_artifact_or_delta(&delta_bytes).unwrap();
    bad_depth.delta_base = Some(DeltaBaseSnap {
        parent_digest: artifact_digest(&base_bytes),
        chain_depth: 2, // expected 1 after base!
    });
    let bad_depth_bytes = encode_runtime_artifact(&bad_depth);
    assert_eq!(
        materialize_artifact_chain(&[&base_bytes, &bad_depth_bytes]),
        Err(RuntimeSnapshotError::Malformed(
            "non-contiguous delta chain_depth"
        ))
    );

    // 5. chain_depth == 0 in TAG_DELTA_BASE fails decode.
    bad_depth.delta_base = Some(DeltaBaseSnap {
        parent_digest: artifact_digest(&base_bytes),
        chain_depth: 0,
    });
    assert_eq!(
        decode_runtime_artifact_or_delta(&encode_runtime_artifact(&bad_depth)),
        Err(RuntimeSnapshotError::Malformed("invalid delta chain_depth"))
    );

    // 6. Out-of-bounds page_idx in apply_page_delta fails closed.
    let oob_delta = vec![PageSnap {
        page_idx: 16,
        state: PageSnapState::Unmapped,
    }];
    assert_eq!(
        apply_page_delta(16 * PAGE_SIZE, &base.pages, 16 * PAGE_SIZE, &oob_delta),
        Err(RuntimeSnapshotError::Malformed(
            "delta page_idx past mapped_bytes"
        ))
    );

    // 7. PageImage::diff_against matches diff_page_snaps identically.
    let img_a = PageImage::from_page_snaps(base.mapped_bytes, &base.pages).unwrap();
    let img_b = PageImage::from_page_snaps(next.mapped_bytes, &next.pages).unwrap();
    assert_eq!(
        img_b.diff_against(&img_a),
        diff_page_snaps(
            base.mapped_bytes,
            &base.pages,
            next.mapped_bytes,
            &next.pages
        )
    );
}

struct PeriodicFreezeCap {
    ctl: Mutex<Option<DomainControl>>,
    freeze_on_call: u32,
    calls: AtomicU32,
}

impl PeriodicFreezeCap {
    fn new(freeze_on_call: u32) -> Arc<Self> {
        Arc::new(Self {
            ctl: Mutex::new(None),
            freeze_on_call,
            calls: AtomicU32::new(0),
        })
    }
}

impl CapHandler for PeriodicFreezeCap {
    fn bind_control(&self, _domain: DomainId, ctl: DomainControl) {
        *self.ctl.lock().unwrap() = Some(ctl);
    }

    fn call(
        &self,
        _domain: DomainId,
        _ctx: ContextId,
        _handle: i32,
        _type_id: u32,
        _op: u32,
        args: &[i64],
        _mem: Option<&dyn GuestMem>,
    ) -> CapOutcome {
        let n = self.calls.fetch_add(1, Ordering::AcqRel);
        if n == self.freeze_on_call {
            if let Some(ref ctl) = *self.ctl.lock().unwrap() {
                ctl.trigger_freeze();
            }
        }
        CapOutcome::Ready(vec![args.first().copied().unwrap_or(0) + 1])
    }
}

#[test]
fn delta_archive_end_to_end_freeze_thaw_chain() {
    let null_guard = temen_ir::module_null_guard();
    let base_off = null_guard + 65_536;
    let src = format!(
        r#"
memory 18
func () -> (i64) {{
block 0 () {{
  vz = i64.const 0
  br 1 (vz, vz)
}}
block 1 (vi: i64, vacc: i64) {{
  vlim = i64.const 8
  vdone = i64.ge_s vi vlim
  br_if vdone 3 (vacc) 2 (vi, vacc)
}}
block 2 (vi2: i64, vacc2: i64) {{
  vstride = i64.const 4096
  vpg = i64.mul vi2 vstride
  vbase = i64.const {base_off}
  vaddr = i64.add vbase vpg
  vval = i64.add vi2 vstride
  i64.store vaddr vval
  vh = i32.const 1
  vr = call.cap 100 0 (i64) -> (i64) vh (vacc2)
  vone = i64.const 1
  vni = i64.add vi2 vone
  br 1 (vni, vr)
}}
block 3 (vfin: i64) {{
  vbase3 = i64.const {base_off}
  vfirst = i64.load vbase3
  vsum = i64.add vfin vfirst
  return vsum
}}
}}
"#
    );
    let (m, digest) = parse(&src);

    let mut engines = vec![compile_bytecode(&m).unwrap()];
    #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
    engines.push(compile_cranelift(&m).unwrap());

    for engine in engines {
        let mut archive = DeltaArchive::new(DeltaFoldPolicy {
            max_chain_len: 2,
            max_delta_ratio_pct: 60,
        });
        // Run sequential freeze -> delta-archive -> resolve -> thaw hops until completion!
        let mut current_tip: Option<[u8; 32]> = None;
        let mut final_val = None;
        for step in 0..12 {
            let cap = PeriodicFreezeCap::new(0); // freeze after 1 tick each hop
            let cfg = RunConfig {
                mode: RunMode::Cooperative,
                caps: cap,
                ..RunConfig::default()
            };
            let out = if let Some(tip) = current_tip {
                let resolved = archive.resolve(tip).expect("resolve tip from DeltaArchive");
                let wire = encode_runtime_artifact(&resolved);
                thaw(engine.clone(), digest, 0, &wire, cfg).expect("thaw resolved delta")
            } else {
                run(engine.clone(), 0, &[], cfg)
            };
            if let Some(art_bytes) = out.snapshot {
                let full_art = decode_runtime_artifact(&art_bytes).unwrap();
                let rec = archive.append(&full_art).unwrap();
                current_tip = Some(rec.digest);
            } else {
                assert_eq!(out.exit, ContextExit::Returned(vec![4104]), "hop {step}");
                final_val = Some(4104);
                break;
            }
        }
        assert_eq!(final_val, Some(4104));
        assert!(
            archive.len() >= 3,
            "expected multi-hop delta archive (got {} records)",
            archive.len()
        );
    }
}

/// `#3314` acceptance benchmark:
/// - 64 MiB and 256 MiB sparse `KernelMemory` windows with 1, 16, and 64 dirty pages:
///   compare-by-page (`capture_guest_mem`) vs. Cranelift WP dirty tracking (`capture_kernel_mem_tracked`).
/// - Full `v61` snapshots vs. `DeltaArchive` (`max_chain_len = 8, max_delta_ratio_pct = 50`) across
///   a 50-checkpoint chain: total wire bytes written + resolve latency.
///
/// Run with:
/// `cargo test -p temen-runtime --release --test delta_checkpoints bench_3314 -- --ignored --nocapture`
#[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
#[test]
#[ignore]
fn bench_3314_cranelift_wp_and_delta_chain() {
    use std::time::Instant;

    let hp = temen_mem::host_page_size();
    let null_guard = temen_ir::module_null_guard();

    for &(label, size_log2) in &[("64 MiB", 26u8), ("256 MiB", 28u8)] {
        let kmem = KernelMemory::try_new_growable(size_log2, size_log2, &[]).unwrap();
        // Seed 1,024 live sparse non-zero pages (4 MiB active working set) across the window.
        let stride = ((1u64 << size_log2) - null_guard) / 1024;
        for i in 0..1024u64 {
            let off = ((null_guard + i * stride) / hp) * hp;
            kmem.write_bytes(off, &(i + 1).to_le_bytes()).unwrap();
        }

        // Baseline: compare-by-page full scan.
        let t0 = Instant::now();
        let full_rounds = 5;
        let mut sink = 0usize;
        for _ in 0..full_rounds {
            let img = PageImage::capture_guest_mem(kmem.as_ref(), &[]);
            sink += img.pages().len();
        }
        let full_ms = t0.elapsed().as_secs_f64() * 1000.0 / full_rounds as f64;
        println!("\n=== {label} sparse window (1024 live pages, sink={sink}) ===");
        println!("  compare-by-page (capture_guest_mem): {full_ms:.2} ms / capture");

        // Armed: Cranelift write-protect dirty tracking into DirtyBitmap.
        let t_arm = Instant::now();
        assert!(kmem.enable_dirty_tracking());
        let arm_ms = t_arm.elapsed().as_secs_f64() * 1000.0;
        let mut prev = PageImage::capture_kernel_mem_tracked(&kmem, &[], None);
        println!("  enable_dirty_tracking (initial mprotect): {arm_ms:.3} ms");

        for &dirty_n in &[1usize, 16, 64] {
            let iters = 20;
            let mut fault_us_total = 0.0;
            let mut capture_us_total = 0.0;
            for it in 0..iters {
                let tf = Instant::now();
                for d in 0..dirty_n {
                    let off = null_guard + ((d as u64 + 1) * 17) * hp;
                    let val = ((it * 1000 + d) as u64 + 1).to_le_bytes();
                    kmem.write_bytes(off, &val).unwrap();
                }
                fault_us_total += tf.elapsed().as_secs_f64() * 1e6;

                let tc = Instant::now();
                let next = PageImage::capture_kernel_mem_tracked(&kmem, &[], Some(&prev));
                capture_us_total += tc.elapsed().as_secs_f64() * 1e6;
                prev = next;
            }
            let fault_us = fault_us_total / iters as f64;
            let cap_us = capture_us_total / iters as f64;
            let speedup = (full_ms * 1000.0) / (cap_us + fault_us).max(0.001);
            println!(
                "  WP tracked ({dirty_n:>2} dirty pages): write+fault = {fault_us:7.1} us, capture+rearm = {cap_us:7.1} us ({speedup:.1}x faster than compare-by-page)"
            );
        }

        // 50-checkpoint incremental delta chain with bounded run folding (`max_chain_len = 8`).
        let mut archive = DeltaArchive::new(DeltaFoldPolicy::default());
        let mut tips = Vec::with_capacity(50);
        let mut prev_img = PageImage::capture_kernel_mem_tracked(&kmem, &[], None);
        let base_art = minimal_artifact(prev_img.mapped_bytes(), prev_img.to_page_snaps(), vec![]);
        let full_base_len = encode_runtime_artifact(&base_art).len();
        let r0 = archive.append(&base_art).unwrap();
        tips.push(r0.digest);

        let t_chain = Instant::now();
        for step in 1..50usize {
            for d in 0..16usize {
                let off = null_guard + ((step * 3 + d) as u64 * 7 + 1) * hp;
                kmem.write_bytes(off, &(step as u64 + d as u64 + 1).to_le_bytes())
                    .unwrap();
            }
            let next_img = PageImage::capture_kernel_mem_tracked(&kmem, &[], Some(&prev_img));
            let delta_pages = next_img.diff_against(&prev_img);
            // Pass empty `pages` metadata — `append_with_tip_delta` runs in O(|dirty|)!
            let next_meta = minimal_artifact(next_img.mapped_bytes(), vec![], vec![]);
            let rec = archive
                .append_with_tip_delta(&next_meta, delta_pages)
                .unwrap();
            tips.push(rec.digest);
            prev_img = next_img;
        }
        let chain_ms = t_chain.elapsed().as_secs_f64() * 1000.0;

        let t_res = Instant::now();
        let last_tip = *tips.last().unwrap();
        let chain_len = archive.chain_for(last_tip).unwrap().len();
        let resolved = archive.resolve(last_tip).unwrap();
        let resolve_ms = t_res.elapsed().as_secs_f64() * 1000.0;
        let full_last_len = encode_runtime_artifact(&resolved).len();
        let est_full_bytes = (full_base_len + full_last_len) / 2 * 50;
        let ratio = est_full_bytes as f64 / archive.total_bytes().max(1) as f64;
        println!(
            "  50-checkpoint chain (16 dirty/step): full ≈ {:.2} MiB, delta+fold = {:.2} MiB ({ratio:.1}x smaller), 49 incremental checkpoints = {chain_ms:.1} ms ({:.2} ms/ckpt), resolve tip (chain_len={chain_len}, pages={}) = {resolve_ms:.2} ms",
            est_full_bytes as f64 / (1024.0 * 1024.0),
            archive.total_bytes() as f64 / (1024.0 * 1024.0),
            chain_ms / 49.0,
            resolved.pages.len(),
        );
    }
}
