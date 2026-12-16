//! Stage 4 (`#3271`): Standard compile-once PIC guest allocator library (`libtemen_alloc`)
//! integration, differential, reclamation, `-EEXIST` `SharedRegion` resilience, and concurrency
//! tests across `Engine::Bytecode` (Cooperative + Parallel) and `Engine::Cranelift`.

use temen_ir::{LinkUnit, Module, ValType};
use temen_kernel::Limits;
#[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
use temen_runtime::compile_library_cranelift;
use temen_runtime::{
    alloc_library_unit, compile_library_bytecode, exit_values, link_libraries, run_linked,
    CodeCache, CompiledLibrary, GrantKind, InitialGrant, RunConfig, RunMode, LIBTEMEN_ALLOC_BYTES,
};
use temen_text::parse_module;

fn unit(src: &str) -> LinkUnit {
    let m = parse_module(src).unwrap_or_else(|e| panic!("parse_module failed: {e:?}\n{src}"));
    unit_from_module(m)
}

fn unit_from_module(m: Module) -> LinkUnit {
    let exports = m.exports.iter().map(|e| (e.name.clone(), e.func)).collect();
    let data_exports = m.data_exports.clone();
    LinkUnit {
        module: m,
        exports,
        data_exports,
    }
}

fn run_with_alloc_all_engines(
    app_ir: &str,
    entry: &str,
    args: &[i64],
    make_cfg: impl Fn(RunMode) -> RunConfig,
) -> Vec<(&'static str, temen_runtime::RunOutput)> {
    let app = unit(app_ir);
    let cache = CodeCache::new();
    let bc_alloc = cache
        .get_or_compile_alloc_library_bytecode()
        .expect("compile libtemen_alloc bytecode");
    let bc_app = compile_library_bytecode(&app).expect("compile app bytecode");
    let bc_prog = link_libraries(&[bc_app, bc_alloc], Some(entry)).expect("link bytecode");

    let mut results = vec![
        (
            "bytecode-coop",
            run_linked(&bc_prog, args, make_cfg(RunMode::Cooperative)),
        ),
        (
            "bytecode-par",
            run_linked(&bc_prog, args, make_cfg(RunMode::Parallel)),
        ),
    ];

    #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
    {
        let cr_alloc = cache
            .get_or_compile_alloc_library_cranelift()
            .expect("compile libtemen_alloc cranelift");
        let cr_app = compile_library_cranelift(&app).expect("compile app cranelift");
        let cr_prog = link_libraries(&[cr_app, cr_alloc], Some(entry)).expect("link cranelift");
        results.push((
            "cranelift-coop",
            run_linked(&cr_prog, args, make_cfg(RunMode::Cooperative)),
        ));
        results.push((
            "cranelift-par",
            run_linked(&cr_prog, args, make_cfg(RunMode::Parallel)),
        ));
    }

    results
}

fn memory_grant(base: u64, size: u64) -> InitialGrant {
    InitialGrant {
        name: "memory".into(),
        kind: GrantKind::AddressSpace { base, size },
    }
}

fn budget_grant() -> InitialGrant {
    InitialGrant {
        name: "budget".into(),
        kind: GrantKind::Budget(temen_kernel::BudgetId::ROOT),
    }
}

/// 1. Export/import/data hygiene, exact C-ABI `(sp, ...)` signatures, and compile-once `CodeCache`
///    sharing across engines.
#[test]
fn libtemen_alloc_surface_and_compile_once_sharing() {
    assert!(!LIBTEMEN_ALLOC_BYTES.is_empty());
    let u = alloc_library_unit();
    temen_verify::verify_link_unit_module(&u.module)
        .expect("libtemen_alloc verifies as object-dialect link unit");

    let mut exports: Vec<&str> = u.exports.iter().map(|(n, _)| n.as_str()).collect();
    exports.sort_unstable();
    assert_eq!(
        exports,
        [
            "aligned_alloc",
            "calloc",
            "free",
            "malloc",
            "malloc_trim",
            "malloc_usable_size",
            "realloc",
            "temen_alloc_init",
        ]
    );
    assert!(
        u.data_exports.is_empty(),
        "libtemen_alloc must keep all internal state private: {:?}",
        u.data_exports
    );

    // Pin exact C-ABI (sp: i64, ...) signatures so callers can link fail-closed across units.
    let sig_of = |name: &str| {
        let idx = u
            .exports
            .iter()
            .find(|(n, _)| n == name)
            .map(|(_, i)| *i)
            .unwrap();
        let f = &u.module.funcs[idx as usize];
        (f.params.clone(), f.results.clone())
    };
    use ValType::{I32, I64};
    assert_eq!(sig_of("malloc"), (vec![I64, I64], vec![I64]));
    assert_eq!(sig_of("free"), (vec![I64, I64], vec![]));
    assert_eq!(sig_of("calloc"), (vec![I64, I64, I64], vec![I64]));
    assert_eq!(sig_of("realloc"), (vec![I64, I64, I64], vec![I64]));
    assert_eq!(sig_of("aligned_alloc"), (vec![I64, I64, I64], vec![I64]));
    assert_eq!(sig_of("malloc_trim"), (vec![I64, I64], vec![I32]));
    assert_eq!(sig_of("malloc_usable_size"), (vec![I64, I64], vec![I64]));
    assert_eq!(sig_of("temen_alloc_init"), (vec![I64, I64, I64], vec![I32]));

    let mut imports: Vec<&str> = u.module.imports.iter().map(|i| i.name.as_str()).collect();
    imports.sort_unstable();
    imports.dedup();
    assert_eq!(
        imports,
        ["vm_map", "vm_map_any", "vm_page_size", "vm_unmap"],
        "libtemen_alloc must depend only on AddressSpace ops 0/1/3/5"
    );

    let scratch_end = temen_ir::module_args_end();
    for d in &u.module.data {
        assert!(
            d.offset >= scratch_end,
            "libtemen_alloc data segment at {} overlaps powerbox scratch (< {scratch_end})",
            d.offset
        );
    }

    // Compile-once sharing through CodeCache (zero recompilation on repeated lookups).
    let cache = CodeCache::new();
    let bc1 = cache
        .get_or_compile_alloc_library_bytecode()
        .expect("bytecode compile 1");
    let bc2 = cache
        .get_or_compile_alloc_library_bytecode()
        .expect("bytecode compile 2");
    assert!(bc1.shares_code(&bc2));
    assert_eq!(cache.compiled_libraries(), 1);

    #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
    {
        let cr1 = cache
            .get_or_compile_alloc_library_cranelift()
            .expect("cranelift compile 1");
        let cr2 = cache
            .get_or_compile_alloc_library_cranelift()
            .expect("cranelift compile 2");
        assert!(cr1.shares_code(&cr2));
        assert_eq!(cache.compiled_libraries(), 2);
    }
}

/// 2. Full mechanism surface: `malloc`, `free`, memory reuse under tight budget, `calloc` zeroing
///    of dirtied recycled blocks, `realloc` growth/shrink preserving data, `aligned_alloc`
///    (power-of-two + invalid rejection), `malloc_usable_size`, and `free(NULL)`.
#[test]
fn libtemen_alloc_reuse_calloc_realloc_aligned_alloc_and_usable_size() {
    let app_ir = r#"
memory 20
type 0 func (i64, i64) -> (i64)
type 1 func (i64, i64) -> ()
type 2 func (i64, i64, i64) -> (i64)
import 0 func "malloc" 0
import 1 func "free" 1
import 2 func "calloc" 2
import 3 func "realloc" 2
import 4 func "aligned_alloc" 2
import 5 func "malloc_usable_size" 0
export 0 func "main" 0

func () -> (i64) {
block 0 () {
  vsp = data.top
  vz = i64.const 0
  vdummy = i32.const 0
  call.sym 1 vdummy (vsp, vz)
  vn = i64.const 400
  br 1 (vn)
}
block 1 (vrem: i64) {
  vdone = i64.eqz vrem
  br_if vdone 5 () 2 (vrem)
}
block 2 in 1 (vc: i64) {
  vsp = data.top
  vdummy = i32.const 0
  v4k = i64.const 4096
  vp = call.sym 0 vdummy (vsp, v4k)
  vnull = i64.eqz vp
  br_if vnull 13 () 3 (vp, vc)
}
block 3 in 2 (vp: i64, vc: i64) {
  vsp = data.top
  vdummy = i32.const 0
  vpat = i64.const -6148914691236517206
  i64.store vp vpat offset=0
  i64.store vp vpat offset=4088
  vusable = call.sym 5 vdummy (vsp, vp)
  v4k = i64.const 4096
  vbad_u = i64.lt_u vusable v4k
  br_if vbad_u 13 () 4 (vp, vc)
}
block 4 in 3 (vp: i64, vc: i64) {
  vsp = data.top
  vdummy = i32.const 0
  call.sym 1 vdummy (vsp, vp)
  v1 = i64.const 1
  vnext = i64.sub vc v1
  br 1 (vnext)
}
block 5 in 1 () {
  vsp = data.top
  vdummy = i32.const 0
  v512 = i64.const 512
  v8 = i64.const 8
  vcp = call.sym 2 vdummy (vsp, v512, v8)
  vcnull = i64.eqz vcp
  br_if vcnull 13 () 6 (vcp)
}
block 6 in 5 (vcp: i64) {
  vz = i64.const 0
  vc0 = i64.load vcp offset=0
  vc1 = i64.load vcp offset=4088
  vsum_c = i64.or vc0 vc1
  vdirty = i64.ne vsum_c vz
  br_if vdirty 13 () 7 (vcp)
}
block 7 in 6 (vcp: i64) {
  vsp = data.top
  vdummy = i32.const 0
  v64 = i64.const 64
  vrp = call.sym 0 vdummy (vsp, v64)
  vsent1 = i64.const 123456789012345
  vsent2 = i64.const 987654321098765
  i64.store vrp vsent1 offset=0
  i64.store vrp vsent2 offset=56
  v8k = i64.const 8192
  vrp2 = call.sym 3 vdummy (vsp, vrp, v8k)
  vrnull = i64.eqz vrp2
  br_if vrnull 13 () 8 (vcp, vrp2)
}
block 8 in 7 (vcp: i64, vrp2: i64) {
  vr1 = i64.load vrp2 offset=0
  vr2 = i64.load vrp2 offset=56
  vsent1 = i64.const 123456789012345
  vsent2 = i64.const 987654321098765
  vok1 = i64.eq vr1 vsent1
  vok2 = i64.eq vr2 vsent2
  vok_r = i32.and vok1 vok2
  vbad_r = i32.eqz vok_r
  br_if vbad_r 13 () 9 (vcp, vrp2)
}
block 9 in 8 (vcp: i64, vrp2: i64) {
  vsp = data.top
  vdummy = i32.const 0
  v128 = i64.const 128
  vrp3 = call.sym 3 vdummy (vsp, vrp2, v128)
  vr3_1 = i64.load vrp3 offset=0
  vsent1 = i64.const 123456789012345
  vbad_s = i64.ne vr3_1 vsent1
  br_if vbad_s 13 () 10 (vcp, vrp3)
}
block 10 in 9 (vcp: i64, vrp3: i64) {
  vsp = data.top
  vdummy = i32.const 0
  vz = i64.const 0
  v64 = i64.const 64
  vbad0 = call.sym 4 vdummy (vsp, vz, v64)
  v48 = i64.const 48
  vbad48 = call.sym 4 vdummy (vsp, v48, v64)
  vbad_inv = i64.or vbad0 vbad48
  vinv_nz = i64.ne vbad_inv vz
  br_if vinv_nz 13 () 11 (vcp, vrp3)
}
block 11 in 10 (vcp: i64, vrp3: i64) {
  vsp = data.top
  vdummy = i32.const 0
  vz = i64.const 0
  va64_sz = i64.const 128
  va64_al = i64.const 64
  va64 = call.sym 4 vdummy (vsp, va64_al, va64_sz)
  va4k_al = i64.const 4096
  va4k = call.sym 4 vdummy (vsp, va4k_al, va4k_al)
  va64k_al = i64.const 65536
  va64k = call.sym 4 vdummy (vsp, va64k_al, va64k_al)

  vm63 = i64.const 63
  vm4k = i64.const 4095
  vm64k = i64.const 65535
  vr64 = i64.and va64 vm63
  vr4k = i64.and va4k vm4k
  vr64k = i64.and va64k vm64k
  vany_mis = i64.or vr64 vr4k
  vany_mis2 = i64.or vany_mis vr64k
  vany_null1 = i64.eqz va64
  vany_null2 = i64.eqz va4k
  vany_null3 = i64.eqz va64k
  vnull_any = i32.or vany_null1 vany_null2
  vnull_any2 = i32.or vnull_any vany_null3
  vmis_i32 = i64.ne vany_mis2 vz
  vfail = i32.or vnull_any2 vmis_i32

  call.sym 1 vdummy (vsp, va64)
  call.sym 1 vdummy (vsp, va4k)
  call.sym 1 vdummy (vsp, va64k)
  call.sym 1 vdummy (vsp, vcp)
  call.sym 1 vdummy (vsp, vrp3)
  br_if vfail 13 () 12 ()
}
block 12 in 11 () {
  vok = i64.const 42
  return vok
}
block 13 () {
  verr = i64.const -1
  return verr
}
}
"#;

    // `data.top` + 1 MiB stack reserve rounds initial window to 2 MiB (`1 << 21`).
    let initial = 1u64 << 21;
    let outcomes = run_with_alloc_all_engines(app_ir, "main", &[], |mode| RunConfig {
        mode,
        reserved_size_log2: Some(24),
        limits: Limits {
            fuel: 100_000_000,
            mem: initial + 512 * 1024, // tight +512 KiB budget proves reuse!
            ..Limits::default()
        },
        initial_grants: vec![memory_grant(0, 1u64 << 24)],
        ..RunConfig::default()
    });
    for (label, out) in outcomes {
        assert_eq!(
            exit_values(&out.exit),
            Some(&[42][..]),
            "{label}: unexpected exit {:?}",
            out.exit
        );
    }
}

/// 3. Page reclamation & `Budget.mem` refund via `AddressSpace.unmap` for BOTH:
///    - Path A: large direct-mmapped blocks (>= 128 KiB), immediately unmapped on `free()`
///    - Path B: small/medium blocks (4 KiB × 64 = 256 KiB), trimmed via `malloc_trim(0)`
#[test]
fn libtemen_alloc_reclaims_pages_and_refunds_budget_mem() {
    let app_ir = r#"
memory 20
data 65536 "budget"
type 0 func (i64, i64) -> (i64)
type 1 func (i64, i64) -> ()
type 2 func (i64, i64) -> (i32)
import 0 func "malloc" 0
import 1 func "free" 1
import 2 func "malloc_trim" 2
export 0 func "main" 0

func () -> (i64) {
block 0 () {
  vsp = data.top
  vdummy = i32.const 0
  ; Warm dlmalloc's single initial 64 KiB segment so subsequent >=128 KiB allocations take the
  ; direct mmap/munmap path and refund 100% back to steady-state Budget.mem on free().
  v16 = i64.const 16
  vwarm = call.sym 0 vdummy (vsp, v16)
  call.sym 1 vdummy (vsp, vwarm)

  vh0 = i32.const 0
  vp_name = data.self 65536
  vl_name = i64.const 6
  vbh = call.cap 4294967295 2 (i64, i64) -> (i32) vh0 (vp_name, vl_name)
  vf_mem = i64.const 1
  vmem_base = call.cap 10 1 (i64) -> (i64) vbh (vf_mem)
  vrounds = i64.const 8
  br 1 (vbh, vmem_base, vrounds)
}
block 1 (vbh: i32, vmem_base: i64, vr: i64) {
  vdone = i64.eqz vr
  br_if vdone 6 (vbh, vmem_base) 2 (vbh, vmem_base, vr)
}
block 2 in 1 (vbh: i32, vmem_base: i64, vr: i64) {
  vsp = data.top
  vdummy = i32.const 0
  v256k = i64.const 262144
  vp = call.sym 0 vdummy (vsp, v256k)
  vnull = i64.eqz vp
  br_if vnull 18 () 3 (vbh, vmem_base, vp, vr)
}
block 3 in 2 (vbh: i32, vmem_base: i64, vp: i64, vr: i64) {
  vtag = i64.const 777
  i64.store vp vtag offset=0
  voff_end = i64.const 262136
  vpend = i64.add vp voff_end
  i64.store vpend vtag offset=0

  vf_mem = i64.const 1
  vmem_during = call.cap 10 1 (i64) -> (i64) vbh (vf_mem)
  vspent = i64.sub vmem_base vmem_during
  v256k = i64.const 262144
  vtoo_little = i64.lt_u vspent v256k
  br_if vtoo_little 19 () 4 (vbh, vmem_base, vp, vr)
}
block 4 in 3 (vbh: i32, vmem_base: i64, vp: i64, vr: i64) {
  vsp = data.top
  vdummy = i32.const 0
  call.sym 1 vdummy (vsp, vp)
  vf_mem = i64.const 1
  vmem_after = call.cap 10 1 (i64) -> (i64) vbh (vf_mem)
  vnot_refunded = i64.ne vmem_after vmem_base
  br_if vnot_refunded 20 () 5 (vbh, vmem_base, vr)
}
block 5 in 4 (vbh: i32, vmem_base: i64, vr: i64) {
  v1 = i64.const 1
  vnext = i64.sub vr v1
  br 1 (vbh, vmem_base, vnext)
}
block 6 in 1 (vbh: i32, vmem_base: i64) {
  vi0 = i64.const 0
  br 7 (vbh, vmem_base, vi0)
}
block 7 (vbh: i32, vmem_base: i64, vi: i64) {
  v64 = i64.const 64
  vdone = i64.eq vi v64
  br_if vdone 10 (vbh, vmem_base) 8 (vbh, vmem_base, vi)
}
block 8 in 7 (vbh: i32, vmem_base: i64, vi: i64) {
  vsp = data.top
  vdummy = i32.const 0
  v4k = i64.const 4096
  vp = call.sym 0 vdummy (vsp, v4k)
  vnull = i64.eqz vp
  br_if vnull 21 () 9 (vbh, vmem_base, vi, vp)
}
block 9 in 8 (vbh: i32, vmem_base: i64, vi: i64, vp: i64) {
  i64.store vp vi offset=0
  vp_base = data.self 65536
  varr_off = i64.const 256
  varr = i64.add vp_base varr_off
  vsh = i64.const 3
  voff = i64.shl vi vsh
  vslot = i64.add varr voff
  i64.store vslot vp offset=0
  v1 = i64.const 1
  vni = i64.add vi v1
  br 7 (vbh, vmem_base, vni)
}
block 10 in 7 (vbh: i32, vmem_base: i64) {
  vf_mem = i64.const 1
  vmem_mid = call.cap 10 1 (i64) -> (i64) vbh (vf_mem)
  vused_mid = i64.sub vmem_base vmem_mid
  v192k = i64.const 196608
  vbad_mid = i64.lt_u vused_mid v192k
  br_if vbad_mid 22 () 11 (vbh, vmem_mid)
}
block 11 in 10 (vbh: i32, vmem_mid: i64) {
  vj0 = i64.const 0
  br 12 (vbh, vmem_mid, vj0)
}
block 12 (vbh: i32, vmem_mid: i64, vj: i64) {
  v64 = i64.const 64
  vdone = i64.eq vj v64
  br_if vdone 14 (vbh, vmem_mid) 13 (vbh, vmem_mid, vj)
}
block 13 in 12 (vbh: i32, vmem_mid: i64, vj: i64) {
  vsp = data.top
  vdummy = i32.const 0
  vp_base = data.self 65536
  varr_off = i64.const 256
  varr = i64.add vp_base varr_off
  vsh = i64.const 3
  voff = i64.shl vj vsh
  vslot = i64.add varr voff
  vp = i64.load vslot offset=0
  call.sym 1 vdummy (vsp, vp)
  v1 = i64.const 1
  vnj = i64.add vj v1
  br 12 (vbh, vmem_mid, vnj)
}
block 14 in 12 (vbh: i32, vmem_mid: i64) {
  vsp = data.top
  vdummy = i32.const 0
  vz = i64.const 0
  vtrimmed = call.sym 2 vdummy (vsp, vz)
  vf_mem = i64.const 1
  vmem_post_trim = call.cap 10 1 (i64) -> (i64) vbh (vf_mem)
  vreclaimed = i64.sub vmem_post_trim vmem_mid
  v192k = i64.const 196608
  vbad_reclaim = i64.lt_u vreclaimed v192k
  br_if vbad_reclaim 23 () 15 ()
}
block 15 in 14 () {
  vsp = data.top
  vdummy = i32.const 0
  v384k = i64.const 393216
  vbig = call.sym 0 vdummy (vsp, v384k)
  vbig_null = i64.eqz vbig
  br_if vbig_null 24 () 16 (vbig)
}
block 16 in 15 (vbig: i64) {
  vsp = data.top
  vdummy = i32.const 0
  call.sym 1 vdummy (vsp, vbig)
  br 17 ()
}
block 17 in 16 () {
  vok = i64.const 100
  return vok
}
block 18 () { v = i64.const -90 return v }
block 19 () { v = i64.const -91 return v }
block 20 () { v = i64.const -92 return v }
block 21 () { v = i64.const -93 return v }
block 22 () { v = i64.const -94 return v }
block 23 () { v = i64.const -95 return v }
block 24 () { v = i64.const -96 return v }
}
"#;

    let initial = 1u64 << 21; // 2 MiB (covers data.top + 1 MiB stack reserve)
    let outcomes = run_with_alloc_all_engines(app_ir, "main", &[], |mode| RunConfig {
        mode,
        reserved_size_log2: Some(24),
        limits: Limits {
            fuel: 100_000_000,
            mem: initial + 512 * 1024, // only +512 KiB above initial window
            ..Limits::default()
        },
        initial_grants: vec![memory_grant(0, 1u64 << 24), budget_grant()],
        ..RunConfig::default()
    });
    for (label, out) in outcomes {
        assert_eq!(
            exit_values(&out.exit),
            Some(&[100][..]),
            "{label}: unexpected exit {:?}",
            out.exit
        );
    }
}

/// 4. `#3173` `-EEXIST` `SharedRegion` resilience: map a `SharedRegion` directly at `__heap_base`
///    (`2 MiB`), then allocate both small/medium and large blocks through `libtemen_alloc`.
///    The allocator must skip past the `SharedRegion`, never overwrite it, and leave it intact
///    after freeing the allocated heap blocks.
#[test]
fn libtemen_alloc_skips_eexist_shared_region_collisions() {
    let app_ir = r#"
memory 20
data 65536 "memory"
type 0 func (i64, i64) -> (i64)
type 1 func (i64, i64) -> ()
type 2 func (i64, i64) -> (i32)
import 0 func "malloc" 0
import 1 func "free" 1
import 2 func "malloc_trim" 2
export 0 func "main" 0

func () -> (i64) {
block 0 () {
  vh0 = i32.const 0
  vp_name = data.self 65536
  vl_name = i64.const 6
  vmh = call.cap 4294967295 2 (i64, i64) -> (i32) vh0 (vp_name, vl_name)
  v64k = i64.const 65536
  vreg = call.cap 3 4 (i64) -> (i32) vmh (v64k)
  vbad_reg = i32.lt_s vreg vh0
  br_if vbad_reg 7 () 1 (vreg)
}
block 1 in 0 (vreg: i32) {
  v2m = i64.const 2097152
  vz = i64.const 0
  v64k = i64.const 65536
  vrw = i32.const 3
  vmap_res = call.cap 4 0 (i64, i64, i64, i32) -> (i64) vreg (v2m, vz, v64k, vrw)
  vbad_map = i64.ne vmap_res vz
  br_if vbad_map 8 () 2 (vreg)
}
block 2 in 1 (vreg: i32) {
  vsp = data.top
  v2m = i64.const 2097152
  vsent = i64.const -2401053088876216593
  i64.store v2m vsent offset=0
  i64.store v2m vsent offset=4096

  vdummy = i32.const 0
  v32k = i64.const 32768
  vp1 = call.sym 0 vdummy (vsp, v32k)
  v256k = i64.const 262144
  vp2 = call.sym 0 vdummy (vsp, v256k)
  vn1 = i64.eqz vp1
  vn2 = i64.eqz vp2
  vany_n = i32.or vn1 vn2
  br_if vany_n 9 () 3 (vreg, vp1, vp2)
}
block 3 in 2 (vreg: i32, vp1: i64, vp2: i64) {
  v2m_end = i64.const 2162688
  vbad1 = i64.lt_u vp1 v2m_end
  vbad2 = i64.lt_u vp2 v2m_end
  vbad_pos = i32.or vbad1 vbad2
  br_if vbad_pos 10 () 4 (vreg, vp1, vp2)
}
block 4 in 3 (vreg: i32, vp1: i64, vp2: i64) {
  v2m = i64.const 2097152
  vsent = i64.const -2401053088876216593
  vheap_pat = i64.const 1234605616436508552
  i64.store vp1 vheap_pat offset=0
  i64.store vp2 vheap_pat offset=0

  vr0 = i64.load v2m offset=0
  vr1 = i64.load v2m offset=4096
  vok0 = i64.eq vr0 vsent
  vok1 = i64.eq vr1 vsent
  vok_sr = i32.and vok0 vok1
  vbad_sr = i32.eqz vok_sr
  br_if vbad_sr 11 () 5 (vreg, vp1, vp2)
}
block 5 in 4 (vreg: i32, vp1: i64, vp2: i64) {
  vsp = data.top
  vdummy = i32.const 0
  vz = i64.const 0
  v2m = i64.const 2097152
  vsent = i64.const -2401053088876216593
  call.sym 1 vdummy (vsp, vp1)
  call.sym 1 vdummy (vsp, vp2)
  vtrim = call.sym 2 vdummy (vsp, vz)
  vr0_after = i64.load v2m offset=0
  vbad_after = i64.ne vr0_after vsent
  br_if vbad_after 12 () 6 (vreg)
}
block 6 in 5 (vreg: i32) {
  v2m = i64.const 2097152
  v64k = i64.const 65536
  vunmap = call.cap 4 1 (i64, i64) -> (i64) vreg (v2m, v64k)
  vclose = call.cap 4 4 () -> (i64) vreg ()
  vok = i64.const 77
  return vok
}
block 7 () { v = i64.const -90 return v }
block 8 () { v = i64.const -91 return v }
block 9 () { v = i64.const -92 return v }
block 10 () { v = i64.const -93 return v }
block 11 () { v = i64.const -94 return v }
block 12 () { v = i64.const -95 return v }
}
"#;

    let outcomes = run_with_alloc_all_engines(app_ir, "main", &[], |mode| RunConfig {
        mode,
        reserved_size_log2: Some(24),
        limits: Limits {
            fuel: 100_000_000,
            mem: 8 * 1024 * 1024,
            ..Limits::default()
        },
        initial_grants: vec![memory_grant(0, 1u64 << 24)],
        ..RunConfig::default()
    });
    for (label, out) in outcomes {
        assert_eq!(
            exit_values(&out.exit),
            Some(&[77][..]),
            "{label}: unexpected exit {:?}",
            out.exit
        );
    }
}

/// 5. Explicit `temen_alloc_init(base, limit)` arena confinement and re-init rejection.
#[test]
fn libtemen_alloc_explicit_init_bounds_and_oom_returns_null() {
    let app_ir = r#"
memory 20
type 0 func (i64, i64) -> (i64)
type 1 func (i64, i64) -> ()
type 2 func (i64, i64, i64) -> (i32)
import 0 func "malloc" 0
import 1 func "free" 1
import 2 func "temen_alloc_init" 2
export 0 func "main" 0

func () -> (i64) {
block 0 () {
  vsp = data.top
  vdummy = i32.const 0
  vbase = i64.const 3145728
  vlim = i64.const 4194304
  vr1 = call.sym 2 vdummy (vsp, vbase, vlim)
  vbad1 = i32.ne vr1 vdummy
  br_if vbad1 5 () 1 ()
}
block 1 in 0 () {
  vsp = data.top
  vdummy = i32.const 0
  vbase = i64.const 3145728
  vlim = i64.const 4194304
  vr2 = call.sym 2 vdummy (vsp, vbase, vlim)
  vm1 = i32.const -1
  vbad2 = i32.ne vr2 vm1
  br_if vbad2 6 () 2 ()
}
block 2 in 1 () {
  vsp = data.top
  vdummy = i32.const 0
  vbase = i64.const 3145728
  vlim = i64.const 4194304
  v4k = i64.const 4096
  vp = call.sym 0 vdummy (vsp, v4k)
  vlo = i64.lt_u vp vbase
  vhi = i64.ge_u vp vlim
  vout = i32.or vlo vhi
  br_if vout 7 () 3 (vp)
}
block 3 in 2 (vp: i64) {
  vsp = data.top
  vdummy = i32.const 0
  v2m = i64.const 2097152
  vbig = call.sym 0 vdummy (vsp, v2m)
  vz = i64.const 0
  vnot_null = i64.ne vbig vz
  call.sym 1 vdummy (vsp, vp)
  br_if vnot_null 8 () 4 ()
}
block 4 in 3 () {
  vok = i64.const 55
  return vok
}
block 5 () { v = i64.const -90 return v }
block 6 () { v = i64.const -91 return v }
block 7 () { v = i64.const -92 return v }
block 8 () { v = i64.const -93 return v }
}
"#;

    let outcomes = run_with_alloc_all_engines(app_ir, "main", &[], |mode| RunConfig {
        mode,
        reserved_size_log2: Some(24),
        limits: Limits {
            fuel: 100_000_000,
            mem: 8 * 1024 * 1024,
            ..Limits::default()
        },
        initial_grants: vec![memory_grant(0, 4 * 1024 * 1024)],
        ..RunConfig::default()
    });
    for (label, out) in outcomes {
        assert_eq!(
            exit_values(&out.exit),
            Some(&[55][..]),
            "{label}: unexpected exit {:?}",
            out.exit
        );
    }
}

/// 6. Multi-vCPU concurrent `malloc` / write / verify / `free` in one domain (`USE_LOCKS 1` /
///    `USE_SPIN_LOCKS 1` + `temen_va_lock`) on `RunMode::Parallel` (Bytecode & Cranelift).
#[test]
fn libtemen_alloc_multithreaded_concurrent_malloc_free() {
    let app_ir = r#"
memory 20
data 65536 "\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00"
type 0 func (i64, i64) -> (i64)
type 1 func (i64, i64) -> ()
import 0 func "malloc" 0
import 1 func "free" 1
export 0 func "main" 0

func () -> (i64) {
block 0 () {
  vsp_base = data.top
  v64k = i64.const 65536
  vsp1 = i64.add vsp_base v64k
  v128k = i64.const 131072
  vsp2 = i64.add vsp_base v128k
  vtag2 = i64.const 2
  vtid = thread.spawn 1 vsp2 vtag2
  vtag1 = i64.const 1
  vr1 = call 1 (vsp1, vtag1)
  br 1 (vr1)
}
block 1 (vr1: i64) {
  vslot = data.self 65536
  vdone = i64.atomic.load vslot
  vz = i64.const 0
  vis0 = i64.eq vdone vz
  br_if vis0 2 (vr1) 3 (vr1, vdone)
}
block 2 in 1 (vr1: i64) {
  br 1 (vr1)
}
block 3 in 1 (vr1: i64, vr2: i64) {
  vsum = i64.add vr1 vr2
  return vsum
}
}

func (i64, i64) -> (i64) {
block 0 (vsp: i64, vtag: i64) {
  vn = i64.const 150
  br 1 (vsp, vtag, vn)
}
block 1 (vsp: i64, vtag: i64, vrem: i64) {
  vdone = i64.eqz vrem
  br_if vdone 5 (vtag) 2 (vsp, vtag, vrem)
}
block 2 in 1 (vsp: i64, vtag: i64, vr: i64) {
  vdummy = i32.const 0
  v256 = i64.const 256
  vp = call.sym 0 vdummy (vsp, v256)
  vnull = i64.eqz vp
  br_if vnull 8 (vtag) 3 (vsp, vtag, vp, vr)
}
block 3 in 2 (vsp: i64, vtag: i64, vp: i64, vr: i64) {
  vdummy = i32.const 0
  vsh = i64.const 32
  vhi = i64.shl vtag vsh
  vval = i64.or vhi vr
  i64.store vp vval offset=0
  i64.store vp vval offset=128
  i64.store vp vval offset=248
  vr0 = i64.load vp offset=0
  vr1 = i64.load vp offset=128
  vr2 = i64.load vp offset=248
  ve0 = i64.eq vr0 vval
  ve1 = i64.eq vr1 vval
  ve2 = i64.eq vr2 vval
  va01 = i32.and ve0 ve1
  vall = i32.and va01 ve2
  vbad = i32.eqz vall
  call.sym 1 vdummy (vsp, vp)
  br_if vbad 8 (vtag) 4 (vsp, vtag, vr)
}
block 4 in 3 (vsp: i64, vtag: i64, vr: i64) {
  v1 = i64.const 1
  vnext = i64.sub vr v1
  br 1 (vsp, vtag, vnext)
}
block 5 in 1 (vtag: i64) {
  v2 = i64.const 2
  vis_bg = i64.eq vtag v2
  br_if vis_bg 6 () 7 ()
}
block 6 in 5 () {
  vok = i64.const 1000
  vslot = data.self 65536
  i64.atomic.store vslot vok
  return vok
}
block 7 in 5 () {
  vok = i64.const 1000
  return vok
}
block 8 (vtag: i64) {
  v2 = i64.const 2
  vis_bg = i64.eq vtag v2
  br_if vis_bg 9 () 10 ()
}
block 9 in 8 () {
  verr = i64.const -1
  vslot = data.self 65536
  i64.atomic.store vslot verr
  return verr
}
block 10 in 8 () {
  verr = i64.const -1
  return verr
}
}
"#;

    let app = unit(app_ir);
    let cache = CodeCache::new();
    let bc_alloc = cache
        .get_or_compile_alloc_library_bytecode()
        .expect("bc alloc");
    let bc_app = compile_library_bytecode(&app).expect("bc app");
    let bc_prog = link_libraries(&[bc_app, bc_alloc], Some("main")).expect("link bc");
    let cfg = || RunConfig {
        mode: RunMode::Parallel,
        reserved_size_log2: Some(24),
        limits: Limits {
            fuel: 100_000_000,
            mem: 8 * 1024 * 1024,
            tasks: 8,
            ..Limits::default()
        },
        initial_grants: vec![memory_grant(0, 1u64 << 24)],
        ..RunConfig::default()
    };
    let bc_out = run_linked(&bc_prog, &[], cfg());
    assert_eq!(
        exit_values(&bc_out.exit),
        Some(&[2000][..]),
        "bytecode-par: {:?}",
        bc_out.exit
    );

    #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
    {
        let cr_alloc = cache
            .get_or_compile_alloc_library_cranelift()
            .expect("cr alloc");
        let cr_app = compile_library_cranelift(&app).expect("cr app");
        let cr_prog = link_libraries(&[cr_app, cr_alloc], Some("main")).expect("link cr");
        let cr_out = run_linked(&cr_prog, &[], cfg());
        assert_eq!(
            exit_values(&cr_out.exit),
            Some(&[2000][..]),
            "cranelift-par: {:?}",
            cr_out.exit
        );
    }
}

/// 7. Compile-once `libtemen_alloc` shared across 4 concurrent domains with full memory isolation.
#[test]
fn libtemen_alloc_multi_domain_isolation_and_zero_recompile() {
    let app_ir = r#"
memory 20
type 0 func (i64, i64) -> (i64)
type 1 func (i64, i64) -> ()
import 0 func "malloc" 0
import 1 func "free" 1
export 0 func "main" 0

func (i64) -> (i64) {
block 0 (vseed: i64) {
  vsp = data.top
  vdummy = i32.const 0
  v128 = i64.const 128
  vp1 = call.sym 0 vdummy (vsp, v128)
  vp2 = call.sym 0 vdummy (vsp, v128)
  i64.store vp1 vseed offset=0
  v2 = i64.const 2
  vseed2 = i64.mul vseed v2
  i64.store vp2 vseed2 offset=0
  va = i64.load vp1 offset=0
  vb = i64.load vp2 offset=0
  call.sym 1 vdummy (vsp, vp1)
  call.sym 1 vdummy (vsp, vp2)
  vsum = i64.add va vb
  return vsum
}
}
"#;

    let app = unit(app_ir);
    let cache = CodeCache::new();
    let run_4_domains = |alloc_lib: CompiledLibrary, app_lib: CompiledLibrary| {
        let prog = link_libraries(&[app_lib, alloc_lib], Some("main")).expect("link");
        let handles: Vec<_> = (1i64..=4)
            .map(|seed| {
                let p = prog.clone();
                std::thread::spawn(move || {
                    let out = run_linked(
                        &p,
                        &[seed * 11],
                        RunConfig {
                            mode: RunMode::Cooperative,
                            reserved_size_log2: Some(23),
                            limits: Limits {
                                fuel: 50_000_000,
                                mem: 4 * 1024 * 1024,
                                ..Limits::default()
                            },
                            initial_grants: vec![memory_grant(0, 1u64 << 23)],
                            ..RunConfig::default()
                        },
                    );
                    (seed, out)
                })
            })
            .collect();
        for h in handles {
            let (seed, out) = h.join().expect("thread join");
            assert_eq!(
                exit_values(&out.exit),
                Some(&[seed * 33][..]),
                "domain {seed}: {:?}",
                out.exit
            );
        }
    };

    let bc_alloc = cache
        .get_or_compile_alloc_library_bytecode()
        .expect("bc alloc");
    let bc_app = compile_library_bytecode(&app).expect("bc app");
    run_4_domains(bc_alloc, bc_app);
    assert_eq!(cache.compiled_libraries(), 1);

    #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
    {
        let cr_alloc = cache
            .get_or_compile_alloc_library_cranelift()
            .expect("cr alloc");
        let cr_app = compile_library_cranelift(&app).expect("cr app");
        run_4_domains(cr_alloc, cr_app);
        assert_eq!(cache.compiled_libraries(), 2);
    }
}

/// 8. `HEAP_BASE_SYM` (`__heap_base`) resolves to the exact initial mapped window boundary
///    (`1 << memory_size_log2`) identically under both static `temen_ir::link_with_manifest` and
///    Stage 4 PIC `link_libraries`, and rejects user units that try to export `__heap_base`.
#[test]
fn heap_base_sym_static_and_pic_parity_and_duplicate_rejection() {
    let reader = unit(
        r#"
memory 20
export 0 func "read_heap_base" 0

func () -> (i64) {
block 0 () {
  v0 = data.sym "__heap_base" 0
  return v0
}
}
"#,
    );

    // Static link (`temen_ir::link_with_manifest`)
    let static_mod = temen_ir::link_with_manifest(std::slice::from_ref(&reader))
        .expect("static link __heap_base");
    assert_eq!(static_mod.memory.map(|m| m.size_log2), Some(20));
    let bc_static = temen_runtime::compile_bytecode(&static_mod).expect("compile static");
    let static_out = temen_runtime::run(bc_static, 0, &[], RunConfig::default());
    assert_eq!(exit_values(&static_out.exit), Some(&[1i64 << 20][..]));

    // Stage 4 PIC link (`temen_runtime::link_libraries`)
    let pic_lib = compile_library_bytecode(&reader).expect("compile pic");
    let pic_prog = link_libraries(&[pic_lib], Some("read_heap_base")).expect("link pic");
    assert_eq!(pic_prog.memory_size_log2(), Some(20));
    let pic_out = run_linked(&pic_prog, &[], RunConfig::default());
    assert_eq!(exit_values(&pic_out.exit), Some(&[1i64 << 20][..]));

    // Duplicate-symbol rejection in both linkers when a unit attempts to export `__heap_base`.
    let dup = unit(
        r#"
memory 20
data 65536 "\x00\x00\x00\x00\x00\x00\x00\x00"
export 0 func "f" 0
export 0 data "__heap_base" 65536

func () -> (i64) {
block 0 () {
  v0 = i64.const 0
  return v0
}
}
"#,
    );
    assert!(matches!(
        temen_ir::link_with_manifest(std::slice::from_ref(&dup)),
        Err(temen_ir::LinkError::DuplicateSymbol(s)) if s == temen_ir::HEAP_BASE_SYM
    ));
    let dup_lib = compile_library_bytecode(&dup).expect("compile dup");
    assert!(matches!(
        link_libraries(&[dup_lib], Some("f")),
        Err(temen_runtime::LibraryLinkError::DuplicateSymbol(s)) if s == temen_ir::HEAP_BASE_SYM
    ));
}
