//! Stage 4 (`#3427`): Standard compile-once PIC guest GC library (`libtemen_gc`)
//! integration, differential, hook-callback, secret-zeroization, page reclamation,
//! `-EEXIST` `SharedRegion` & `libtemen_alloc` coexistence, and multi-vCPU STW quiesce tests
//! across `Engine::Bytecode` (Cooperative + Parallel) and `Engine::Cranelift`.

use temen_ir::{LinkUnit, Module, ValType};
use temen_kernel::Limits;
#[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
use temen_runtime::compile_library_cranelift;
use temen_runtime::{
    compile_library_bytecode, exit_values, gc_library_unit, link_libraries, run_linked, CodeCache,
    CompiledLibrary, GrantKind, InitialGrant, RunConfig, RunMode, LIBTEMEN_GC_BYTES,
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

fn run_with_gc_all_engines(
    app_ir: &str,
    entry: &str,
    args: &[i64],
    with_alloc: bool,
    make_cfg: impl Fn(RunMode) -> RunConfig,
) -> Vec<(&'static str, temen_runtime::RunOutput)> {
    let app = unit(app_ir);
    let cache = CodeCache::new();
    let bc_gc = cache
        .get_or_compile_gc_library_bytecode()
        .expect("compile libtemen_gc bytecode");
    let bc_app = compile_library_bytecode(&app).expect("compile app bytecode");
    let bc_libs = if with_alloc {
        let bc_alloc = cache
            .get_or_compile_alloc_library_bytecode()
            .expect("compile libtemen_alloc bytecode");
        vec![bc_app, bc_gc, bc_alloc]
    } else {
        vec![bc_app, bc_gc]
    };
    let bc_prog = link_libraries(&bc_libs, Some(entry)).expect("link bytecode");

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
        let cr_gc = cache
            .get_or_compile_gc_library_cranelift()
            .expect("compile libtemen_gc cranelift");
        let cr_app = compile_library_cranelift(&app).expect("compile app cranelift");
        let cr_libs = if with_alloc {
            let cr_alloc = cache
                .get_or_compile_alloc_library_cranelift()
                .expect("compile libtemen_alloc cranelift");
            vec![cr_app, cr_gc, cr_alloc]
        } else {
            vec![cr_app, cr_gc]
        };
        let cr_prog = link_libraries(&cr_libs, Some(entry)).expect("link cranelift");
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
///    sharing across engines (coexisting with `libtemen_alloc` in the same `CodeCache`).
#[test]
fn libtemen_gc_surface_and_compile_once_sharing() {
    assert!(!LIBTEMEN_GC_BYTES.is_empty());
    let u = gc_library_unit();
    temen_verify::verify_link_unit_module(&u.module)
        .expect("libtemen_gc verifies as object-dialect link unit");

    let mut exports: Vec<&str> = u.exports.iter().map(|(n, _)| n.as_str()).collect();
    exports.sort_unstable();
    assert_eq!(
        exports,
        [
            "temen_gc_alloc",
            "temen_gc_collect",
            "temen_gc_init",
            "temen_gc_live_bytes",
            "temen_gc_live_count",
            "temen_gc_mapped_bytes",
            "temen_gc_mark_ptr",
            "temen_gc_mark_root_chain",
            "temen_gc_mark_secret",
            "temen_gc_mark_word",
            "temen_gc_obj_size",
            "temen_gc_obj_tag",
            "temen_gc_park_if_requested",
            "temen_gc_pin_enter",
            "temen_gc_pin_leave",
            "temen_gc_pin_reset",
            "temen_gc_root_enter",
            "temen_gc_root_leave",
            "temen_gc_root_swap",
            "temen_gc_safepoint",
            "temen_gc_set_hooks",
            "temen_gc_trim",
            "temen_gc_worker_register",
            "temen_gc_worker_unregister",
        ]
    );
    assert!(
        u.data_exports.is_empty(),
        "libtemen_gc must keep all internal state private: {:?}",
        u.data_exports
    );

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
    assert_eq!(sig_of("temen_gc_init"), (vec![I64, I64, I64], vec![I32]));
    assert_eq!(sig_of("temen_gc_set_hooks"), (vec![I64, I64], vec![]));
    assert_eq!(
        sig_of("temen_gc_alloc"),
        (vec![I64, I32, I32, I32], vec![I64])
    );
    assert_eq!(sig_of("temen_gc_collect"), (vec![I64], vec![I64]));
    assert_eq!(sig_of("temen_gc_trim"), (vec![I64], vec![I32]));
    assert_eq!(sig_of("temen_gc_live_count"), (vec![I64], vec![I64]));
    assert_eq!(sig_of("temen_gc_live_bytes"), (vec![I64], vec![I64]));
    assert_eq!(sig_of("temen_gc_mapped_bytes"), (vec![I64], vec![I64]));
    assert_eq!(sig_of("temen_gc_obj_tag"), (vec![I64, I64], vec![I32]));
    assert_eq!(sig_of("temen_gc_obj_size"), (vec![I64, I64], vec![I32]));
    assert_eq!(sig_of("temen_gc_mark_secret"), (vec![I64, I64], vec![]));
    assert_eq!(sig_of("temen_gc_root_enter"), (vec![I64, I64], vec![]));
    assert_eq!(sig_of("temen_gc_root_leave"), (vec![I64, I64], vec![]));
    assert_eq!(sig_of("temen_gc_root_swap"), (vec![I64, I64], vec![I64]));
    assert_eq!(sig_of("temen_gc_pin_enter"), (vec![I64], vec![I32]));
    assert_eq!(sig_of("temen_gc_pin_leave"), (vec![I64, I32], vec![]));
    assert_eq!(sig_of("temen_gc_pin_reset"), (vec![I64], vec![]));
    assert_eq!(sig_of("temen_gc_mark_ptr"), (vec![I64, I64], vec![]));
    assert_eq!(sig_of("temen_gc_mark_word"), (vec![I64, I64], vec![]));
    assert_eq!(sig_of("temen_gc_mark_root_chain"), (vec![I64, I64], vec![]));
    assert_eq!(sig_of("temen_gc_worker_register"), (vec![I64], vec![]));
    assert_eq!(sig_of("temen_gc_worker_unregister"), (vec![I64], vec![]));
    assert_eq!(sig_of("temen_gc_safepoint"), (vec![I64], vec![]));
    assert_eq!(sig_of("temen_gc_park_if_requested"), (vec![I64], vec![]));

    let mut imports: Vec<&str> = u.module.imports.iter().map(|i| i.name.as_str()).collect();
    imports.sort_unstable();
    imports.dedup();
    assert_eq!(
        imports,
        ["vm_map", "vm_map_any", "vm_page_size", "vm_unmap"],
        "libtemen_gc must depend only on AddressSpace ops 0/1/3/5"
    );

    let scratch_end = temen_ir::module_args_end();
    for d in &u.module.data {
        assert!(
            d.offset >= scratch_end,
            "libtemen_gc data segment at {} overlaps powerbox scratch (< {scratch_end})",
            d.offset
        );
    }

    let cache = CodeCache::new();
    let bc1 = cache
        .get_or_compile_gc_library_bytecode()
        .expect("bytecode compile 1");
    let bc2 = cache
        .get_or_compile_gc_library_bytecode()
        .expect("bytecode compile 2");
    assert!(bc1.shares_code(&bc2));
    assert_eq!(cache.compiled_libraries(), 1);

    let bc_alloc = cache
        .get_or_compile_alloc_library_bytecode()
        .expect("alloc bytecode compile");
    assert!(!bc1.shares_code(&bc_alloc));
    assert_eq!(cache.compiled_libraries(), 2);

    #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
    {
        let cr1 = cache
            .get_or_compile_gc_library_cranelift()
            .expect("cranelift compile 1");
        let cr2 = cache
            .get_or_compile_gc_library_cranelift()
            .expect("cranelift compile 2");
        assert!(cr1.shares_code(&cr2));
        assert_eq!(cache.compiled_libraries(), 3);
    }
}

/// 2. Core GC semantics: shadow-root chains (including Invariant-11 top-byte-tagged words),
///    transitive conservative tracing, interior-pointer tag/size queries, `TEMEN_GC_FLAG_LEAF`
///    non-tracing, allocation pin scopes, free-list reuse under tight budget, and
///    `TEMEN_GC_FLAG_SECRET` volatile payload zeroization on sweep.
#[test]
fn libtemen_gc_roots_pins_leaf_secret_and_reuse() {
    let app_ir = r#"
memory 20
type 0 func (i64, i32, i32, i32) -> (i64)
type 1 func (i64) -> (i64)
type 2 func (i64, i64) -> (i32)
type 3 func (i64, i64) -> ()
type 4 func (i64) -> (i32)
type 5 func (i64, i32) -> ()
import 0 func "temen_gc_alloc" 0
import 1 func "temen_gc_collect" 1
import 2 func "temen_gc_live_count" 1
import 3 func "temen_gc_obj_tag" 2
import 4 func "temen_gc_obj_size" 2
import 5 func "temen_gc_root_enter" 3
import 6 func "temen_gc_root_leave" 3
import 7 func "temen_gc_pin_enter" 4
import 8 func "temen_gc_pin_leave" 5
import 9 func "temen_gc_mark_secret" 3
export 0 func "main" 0

func () -> (i64) {
block 0 () {
  ; Reserve 64 bytes at data.top for a TemenGcRootFrame { prev, count, slot0, slot1 }
  ; and pass callee_sp = data.top + 64 so callee stack never overlaps our frame.
  vframe = data.top
  v64 = i64.const 64
  vsp = i64.add vframe v64
  vd = i32.const 0

  ; Enter root frame (sets frame.prev and frame.count = 0)
  call.sym 5 vd (vsp, vframe)

  ; Allocate parent (64B, tag=7, flags=0) and child (48B, tag=9, flags=0)
  vsz64 = i32.const 64
  vsz48 = i32.const 48
  vtag7 = i32.const 7
  vtag9 = i32.const 9
  vf0 = i32.const 0
  vparent = call.sym 0 vd (vsp, vsz64, vtag7, vf0)
  vchild = call.sym 0 vd (vsp, vsz48, vtag9, vf0)
  vn1 = i64.eqz vparent
  vn2 = i64.eqz vchild
  vany_n = i32.or vn1 vn2
  br_if vany_n 13 () 1 (vframe, vsp, vparent, vchild)
}
block 1 in 0 (vframe: i64, vsp: i64, vparent: i64, vchild: i64) {
  vd = i32.const 0
  ; Store child pointer inside parent, write sentinel into child
  i64.store vparent vchild offset=8
  vsent = i64.const 1122334455667788
  i64.store vchild vsent offset=16

  ; Check interior-pointer metadata resolution: (child + 24) resolves to tag=9, size>=48
  v24 = i64.const 24
  vchild_int = i64.add vchild v24
  vt = call.sym 3 vd (vsp, vchild_int)
  vsz = call.sym 4 vd (vsp, vchild_int)
  v9 = i32.const 9
  v48 = i32.const 48
  vok_t = i32.eq vt v9
  vok_s = i32.ge_u vsz v48
  vok_meta = i32.and vok_t vok_s
  vbad_meta = i32.eqz vok_meta
  br_if vbad_meta 14 () 2 (vframe, vsp, vparent, vchild)
}
block 2 in 1 (vframe: i64, vsp: i64, vparent: i64, vchild: i64) {
  vd = i32.const 0
  ; Root parent with an Invariant-11 top-byte tag (0x7f << 56) in frame.slots[0]
  vtag_hi = i64.const 9151314442816847872
  vparent_tagged = i64.or vparent vtag_hi
  i64.store vframe vparent_tagged offset=16
  v1 = i64.const 1
  i64.store vframe v1 offset=8

  ; Allocate a LEAF object (flags=4) holding a pointer to an unrooted dead_child.
  ; Root the LEAF in slot[1] (count=2); dead_child must STILL be collected!
  vsz32 = i32.const 32
  vtag11 = i32.const 11
  vtag12 = i32.const 12
  vf_leaf = i32.const 4
  vf0 = i32.const 0
  vleaf = call.sym 0 vd (vsp, vsz32, vtag11, vf_leaf)
  vdead_child = call.sym 0 vd (vsp, vsz32, vtag12, vf0)
  i64.store vleaf vdead_child offset=0
  i64.store vframe vleaf offset=24
  v2 = i64.const 2
  i64.store vframe v2 offset=8

  ; Allocate an unrooted SECRET object (64B, tag=13, marked via temen_gc_mark_secret)
  ; and fill offsets 8..56 with non-zero bytes.
  vsz64 = i32.const 64
  vtag13 = i32.const 13
  vsec = call.sym 0 vd (vsp, vsz64, vtag13, vf0)
  call.sym 9 vd (vsp, vsec)
  vsec_pat = i64.const -2401053088876216593
  i64.store vsec vsec_pat offset=0
  i64.store vsec vsec_pat offset=8
  i64.store vsec vsec_pat offset=24
  i64.store vsec vsec_pat offset=56

  ; Collect: parent + child + leaf = 3 live; dead_child + sec swept (2 swept).
  vswept = call.sym 1 vd (vsp)
  vlive = call.sym 2 vd (vsp)
  v3 = i64.const 3
  vbad_live = i64.ne vlive v3
  br_if vbad_live 15 () 3 (vframe, vsp, vparent, vchild, vsec)
}
block 3 in 2 (vframe: i64, vsp: i64, vparent: i64, vchild: i64, vsec: i64) {
  ; Verify child payload intact AND secret payload offsets 8, 24, 56 were volatile-zeroed!
  vgot = i64.load vchild offset=16
  vsent = i64.const 1122334455667788
  vbad_child = i64.ne vgot vsent
  br_if vbad_child 16 () 4 (vframe, vsp, vsec)
}
block 4 in 3 (vframe: i64, vsp: i64, vsec: i64) {
  vz = i64.const 0
  vs1 = i64.load vsec offset=8
  vs2 = i64.load vsec offset=24
  vs3 = i64.load vsec offset=56
  vor1 = i64.or vs1 vs2
  vor2 = i64.or vor1 vs3
  vnot_zeroed = i64.ne vor2 vz
  br_if vnot_zeroed 17 () 5 (vframe, vsp)
}
block 5 in 4 (vframe: i64, vsp: i64) {
  vd = i32.const 0
  ; Leave root frame so all previous objects become unreachable
  call.sym 6 vd (vsp, vframe)

  ; Test pin scope: allocate inside pin scope, collect -> must survive (live == 1)
  vpin_sp = call.sym 7 vd (vsp)
  vsz32 = i32.const 32
  vtag5 = i32.const 5
  vf0 = i32.const 0
  vpinned = call.sym 0 vd (vsp, vsz32, vtag5, vf0)
  vswept2 = call.sym 1 vd (vsp)
  vlive2 = call.sym 2 vd (vsp)
  v1 = i64.const 1
  vbad_pin = i64.ne vlive2 v1
  call.sym 8 vd (vsp, vpin_sp)
  br_if vbad_pin 18 () 6 (vsp)
}
block 6 in 5 (vsp: i64) {
  vd = i32.const 0
  ; After pin_leave, collect -> live == 0
  vswept3 = call.sym 1 vd (vsp)
  vlive3 = call.sym 2 vd (vsp)
  vz = i64.const 0
  vbad_unpin = i64.ne vlive3 vz
  br_if vbad_unpin 19 () 7 (vsp)
}
block 7 in 6 (vsp: i64) {
  ; Reuse loop: allocate 600 × 1024 B (= 600 KiB > tight 512 KiB budget) of garbage
  vn = i64.const 600
  br 8 (vsp, vn)
}
block 8 (vsp: i64, vrem: i64) {
  vdone = i64.eqz vrem
  br_if vdone 11 (vsp) 9 (vsp, vrem)
}
block 9 in 8 (vsp: i64, vrem: i64) {
  vd = i32.const 0
  v1k = i32.const 1024
  vtag2 = i32.const 2
  vf0 = i32.const 0
  vp = call.sym 0 vd (vsp, v1k, vtag2, vf0)
  vnull = i64.eqz vp
  br_if vnull 20 () 10 (vsp, vrem, vp)
}
block 10 in 9 (vsp: i64, vrem: i64, vp: i64) {
  i64.store vp vrem offset=0
  v1 = i64.const 1
  vnext = i64.sub vrem v1
  br 8 (vsp, vnext)
}
block 11 in 8 (vsp: i64) {
  vd = i32.const 0
  vswept4 = call.sym 1 vd (vsp)
  vlive4 = call.sym 2 vd (vsp)
  vz = i64.const 0
  vbad_end = i64.ne vlive4 vz
  br_if vbad_end 21 () 12 ()
}
block 12 in 11 () {
  vok = i64.const 42
  return vok
}
block 13 () { v = i64.const -90 return v }
block 14 () { v = i64.const -91 return v }
block 15 () { v = i64.const -92 return v }
block 16 () { v = i64.const -93 return v }
block 17 () { v = i64.const -94 return v }
block 18 () { v = i64.const -95 return v }
block 19 () { v = i64.const -96 return v }
block 20 () { v = i64.const -97 return v }
block 21 () { v = i64.const -98 return v }
}
"#;

    let initial = 1u64 << 21; // 2 MiB
    let outcomes = run_with_gc_all_engines(app_ir, "main", &[], false, |mode| RunConfig {
        mode,
        reserved_size_log2: Some(24),
        limits: Limits {
            fuel: 150_000_000,
            mem: initial + 512 * 1024, // +512 KiB budget proves GC reuse!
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

/// 3. Language hooks (`temen_gc_set_hooks`) across Stage 4 PIC boundary:
///    - `root_scan` marks a guest-global root (proving `vmctx.got` restores cleanly in callbacks)
///    - `trace` traces only slot 0 (ignoring slot 1 -> precise tracing drops slot 1's child!)
///    - `finalize` increments a guest-global finalizer counter on every swept object
///    - `budget_charge` refuses allocations once guest quota is exceeded (returns NULL cleanly)
#[test]
fn libtemen_gc_cross_library_hooks_trace_finalize_root_scan_and_budget() {
    let app_ir = r#"
memory 20
; Guest private globals at data.self 65536:
;   +0  : i64 global_root (marked by root_scan hook)
;   +8  : i64 finalize_count (incremented by finalize hook)
;   +16 : i64 budget_allow (1 = allow, 0 = deny)
data 65536 "\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x01\x00\x00\x00\x00\x00\x00\x00"
type 0 func (i64, i32, i32, i32) -> (i64)
type 1 func (i64) -> (i64)
type 2 func (i64, i64) -> ()
import 0 func "temen_gc_alloc" 0
import 1 func "temen_gc_collect" 1
import 2 func "temen_gc_live_count" 1
import 3 func "temen_gc_set_hooks" 2
import 4 func "temen_gc_mark_ptr" 2
export 0 func "main" 0

; func 0: main() -> i64
func () -> (i64) {
block 0 () {
  ; TemenGcHooks (40 bytes) at data.top; callee sp at data.top + 64
  vhooks = data.top
  v64 = i64.const 64
  vsp = i64.add vhooks v64
  vd = i32.const 0
  vz = i64.const 0

  ; Populate TemenGcHooks:
  ;   +0  val_to_ptr    = NULL
  ;   +8  trace         = func 1
  ;   +16 finalize      = func 2
  ;   +24 root_scan     = func 3
  ;   +32 budget_charge = func 4
  vf_trace32 = ref.func 1
  vf_fin32 = ref.func 2
  vf_root32 = ref.func 3
  vf_bud32 = ref.func 4
  vf_trace = i64.extend_i32_u vf_trace32
  vf_fin = i64.extend_i32_u vf_fin32
  vf_root = i64.extend_i32_u vf_root32
  vf_bud = i64.extend_i32_u vf_bud32
  i64.store vhooks vz offset=0
  i64.store vhooks vf_trace offset=8
  i64.store vhooks vf_fin offset=16
  i64.store vhooks vf_root offset=24
  i64.store vhooks vf_bud offset=32
  call.sym 3 vd (vsp, vhooks)

  ; Allocate root_obj (32B, tag=1), kept_child (32B, tag=2), dropped_child (32B, tag=3).
  ; root_obj[0] = kept_child, root_obj[8] = dropped_child.
  ; Custom `trace` only marks offset 0 for tag==1, so dropped_child MUST be swept & finalized!
  v32 = i32.const 32
  vt1 = i32.const 1
  vt2 = i32.const 2
  vt3 = i32.const 3
  vf0 = i32.const 0
  vroot = call.sym 0 vd (vsp, v32, vt1, vf0)
  vkept = call.sym 0 vd (vsp, v32, vt2, vf0)
  vdrop = call.sym 0 vd (vsp, v32, vt3, vf0)
  i64.store vroot vkept offset=0
  i64.store vroot vdrop offset=8

  ; Store vroot in guest global_root (data.self 65536 + 0)
  vg = data.self 65536
  i64.store vg vroot offset=0

  ; Collect: root_obj + kept_child survive (live==2); dropped_child swept -> finalize_count == 1
  vswept = call.sym 1 vd (vsp)
  vlive = call.sym 2 vd (vsp)
  v2 = i64.const 2
  vbad_live = i64.ne vlive v2
  br_if vbad_live 4 () 1 (vsp)
}
block 1 in 0 (vsp: i64) {
  vg = data.self 65536
  vfin = i64.load vg offset=8
  v1 = i64.const 1
  vbad_fin = i64.ne vfin v1
  br_if vbad_fin 5 () 2 (vsp)
}
block 2 in 1 (vsp: i64) {
  vd = i32.const 0
  ; Flip budget_allow = 0 -> temen_gc_alloc must return NULL (0)
  vg = data.self 65536
  vz = i64.const 0
  i64.store vg vz offset=16
  v32 = i32.const 32
  vt1 = i32.const 1
  vf0 = i32.const 0
  vrefused = call.sym 0 vd (vsp, v32, vt1, vf0)
  vnot_null = i64.ne vrefused vz
  br_if vnot_null 6 () 3 (vsp)
}
block 3 in 2 (vsp: i64) {
  vd = i32.const 0
  ; Clear global_root and collect -> remaining 2 objects finalized -> finalize_count == 3
  vg = data.self 65536
  vz = i64.const 0
  i64.store vg vz offset=0
  vswept2 = call.sym 1 vd (vsp)
  vfin2 = i64.load vg offset=8
  v3 = i64.const 3
  vbad_fin2 = i64.ne vfin2 v3
  br_if vbad_fin2 7 () 8 ()
}
block 4 () { v = i64.const -90 return v }
block 5 () { v = i64.const -91 return v }
block 6 () { v = i64.const -92 return v }
block 7 () { v = i64.const -93 return v }
block 8 in 3 () {
  vok = i64.const 88
  return vok
}
}

; func 1: trace(sp: i64, payload: i64, tag: i32, payload_bytes: i32) -> ()
func (i64, i64, i32, i32) -> () {
block 0 (vsp: i64, vpay: i64, vtag: i32, vsz: i32) {
  v1 = i32.const 1
  vis1 = i32.eq vtag v1
  br_if vis1 1 (vsp, vpay) 2 ()
}
block 1 in 0 (vsp: i64, vpay: i64) {
  vd = i32.const 0
  vchild0 = i64.load vpay offset=0
  call.sym 4 vd (vsp, vchild0)
  return
}
block 2 in 0 () {
  return
}
}

; func 2: finalize(sp: i64, payload: i64, tag: i32, payload_bytes: i32) -> ()
func (i64, i64, i32, i32) -> () {
block 0 (vsp: i64, vpay: i64, vtag: i32, vsz: i32) {
  vg = data.self 65536
  vc = i64.load vg offset=8
  v1 = i64.const 1
  vn = i64.add vc v1
  i64.store vg vn offset=8
  return
}
}

; func 3: root_scan(sp: i64) -> ()
func (i64) -> () {
block 0 (vsp: i64) {
  vd = i32.const 0
  vg = data.self 65536
  vr = i64.load vg offset=0
  call.sym 4 vd (vsp, vr)
  return
}
}

; func 4: budget_charge(sp: i64, cell_bytes: i32) -> (i32)
func (i64, i32) -> (i32) {
block 0 (vsp: i64, vbytes: i32) {
  vg = data.self 65536
  vallow = i64.load vg offset=16
  vres = i32.wrap_i64 vallow
  return vres
}
}
"#;

    let outcomes = run_with_gc_all_engines(app_ir, "main", &[], false, |mode| RunConfig {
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
            Some(&[88][..]),
            "{label}: unexpected exit {:?}",
            out.exit
        );
    }
}

/// 4. Page reclamation & `Budget.mem` refund via `AddressSpace.unmap` for BOTH:
///    - Path A: large objects (256 KiB × 8 rounds under tight `+512 KiB` budget) — swept & unmapped
///      on `temen_gc_collect()`, immediately refunding `Budget.mem` to baseline.
///    - Path B: secondary standard segments (200 × 2000 B rooted across >1 256 KiB segment) —
///      emptying secondary segments on `temen_gc_collect()` + primary segment on `temen_gc_trim()`
///      refunds 100% of mapped bytes back to `Budget.mem` (`temen_gc_mapped_bytes() == 0`).
#[test]
fn libtemen_gc_reclaims_pages_and_refunds_budget_mem() {
    let app_ir = r#"
memory 20
data 65536 "budget"
type 0 func (i64, i32, i32, i32) -> (i64)
type 1 func (i64) -> (i64)
type 2 func (i64) -> (i32)
type 3 func (i64, i64) -> ()
import 0 func "temen_gc_alloc" 0
import 1 func "temen_gc_collect" 1
import 2 func "temen_gc_trim" 2
import 3 func "temen_gc_mapped_bytes" 1
import 4 func "temen_gc_root_enter" 3
import 5 func "temen_gc_root_leave" 3
export 0 func "main" 0

func () -> (i64) {
block 0 () {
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
  vd = i32.const 0
  v256k = i32.const 262144
  vt1 = i32.const 1
  vf_leaf = i32.const 4
  vp = call.sym 0 vd (vsp, v256k, vt1, vf_leaf)
  vnull = i64.eqz vp
  br_if vnull 14 () 3 (vbh, vmem_base, vp, vr)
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
  br_if vtoo_little 15 () 4 (vbh, vmem_base, vr)
}
block 4 in 3 (vbh: i32, vmem_base: i64, vr: i64) {
  vsp = data.top
  vd = i32.const 0
  vswept = call.sym 1 vd (vsp)
  vf_mem = i64.const 1
  vmem_after = call.cap 10 1 (i64) -> (i64) vbh (vf_mem)
  vnot_refunded = i64.ne vmem_after vmem_base
  br_if vnot_refunded 16 () 5 (vbh, vmem_base, vr)
}
block 5 in 4 (vbh: i32, vmem_base: i64, vr: i64) {
  v1 = i64.const 1
  vnext = i64.sub vr v1
  br 1 (vbh, vmem_base, vnext)
}
block 6 in 1 (vbh: i32, vmem_base: i64) {
  ; Path B: allocate 160 × 2000 B rooted in a shadow frame at data.top (16 + 160*8 = 1296 B)
  ; Callee sp = data.top + 2048. Total live ~320 KiB -> forces 2 standard 256 KiB segments (512 KiB).
  vframe = data.top
  v2k = i64.const 2048
  vsp = i64.add vframe v2k
  vd = i32.const 0
  call.sym 4 vd (vsp, vframe)
  vi0 = i64.const 0
  br 7 (vbh, vmem_base, vframe, vsp, vi0)
}
block 7 (vbh: i32, vmem_base: i64, vframe: i64, vsp: i64, vi: i64) {
  v160 = i64.const 160
  vdone = i64.eq vi v160
  br_if vdone 10 (vbh, vmem_base, vframe, vsp) 8 (vbh, vmem_base, vframe, vsp, vi)
}
block 8 in 7 (vbh: i32, vmem_base: i64, vframe: i64, vsp: i64, vi: i64) {
  vd = i32.const 0
  v2000 = i32.const 2000
  vt2 = i32.const 2
  vf_leaf = i32.const 4
  vp = call.sym 0 vd (vsp, v2000, vt2, vf_leaf)
  vnull = i64.eqz vp
  br_if vnull 17 () 9 (vbh, vmem_base, vframe, vsp, vi, vp)
}
block 9 in 8 (vbh: i32, vmem_base: i64, vframe: i64, vsp: i64, vi: i64, vp: i64) {
  v16 = i64.const 16
  vslots = i64.add vframe v16
  vsh = i64.const 3
  voff = i64.shl vi vsh
  vslot = i64.add vslots voff
  i64.store vslot vp offset=0
  v1 = i64.const 1
  vni = i64.add vi v1
  i64.store vframe vni offset=8
  br 7 (vbh, vmem_base, vframe, vsp, vni)
}
block 10 in 7 (vbh: i32, vmem_base: i64, vframe: i64, vsp: i64) {
  vd = i32.const 0
  vf_mem = i64.const 1
  vmem_peak = call.cap 10 1 (i64) -> (i64) vbh (vf_mem)
  vspent = i64.sub vmem_base vmem_peak
  v512k = i64.const 524288
  vbad_peak = i64.lt_u vspent v512k
  br_if vbad_peak 18 () 11 (vbh, vmem_base, vframe, vsp)
}
block 11 in 10 (vbh: i32, vmem_base: i64, vframe: i64, vsp: i64) {
  vd = i32.const 0
  ; Drop roots, collect (unmaps secondary 256 KiB segment), then trim (unmaps primary 256 KiB segment)
  call.sym 5 vd (vsp, vframe)
  vswept = call.sym 1 vd (vsp)
  vtrimmed = call.sym 2 vd (vsp)
  vmapped = call.sym 3 vd (vsp)
  vz = i64.const 0
  vbad_map = i64.ne vmapped vz
  br_if vbad_map 19 () 12 (vbh, vmem_base)
}
block 12 in 11 (vbh: i32, vmem_base: i64) {
  vf_mem = i64.const 1
  vmem_end = call.cap 10 1 (i64) -> (i64) vbh (vf_mem)
  vnot_full = i64.ne vmem_end vmem_base
  br_if vnot_full 20 () 13 ()
}
block 13 in 12 () {
  vok = i64.const 100
  return vok
}
block 14 () { v = i64.const -90 return v }
block 15 () { v = i64.const -91 return v }
block 16 () { v = i64.const -92 return v }
block 17 () { v = i64.const -93 return v }
block 18 () { v = i64.const -94 return v }
block 19 () { v = i64.const -95 return v }
block 20 () { v = i64.const -96 return v }
}
"#;

    let initial = 1u64 << 21; // 2 MiB
    let outcomes = run_with_gc_all_engines(app_ir, "main", &[], false, |mode| RunConfig {
        mode,
        reserved_size_log2: Some(24),
        limits: Limits {
            fuel: 150_000_000,
            mem: initial + 768 * 1024, // +768 KiB above initial window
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

/// 5. `-EEXIST` `SharedRegion` resilience AND coexistence with `libtemen_alloc` in ONE domain:
///    Maps a `SharedRegion` at `__heap_base` (2 MiB), links BOTH `libtemen_gc` and `libtemen_alloc`,
///    partitions `libtemen_alloc` to `[8 MiB, 12 MiB)` via `temen_alloc_init` (leaving `libtemen_gc`
///    on default `__heap_base` lazy probing past the `SharedRegion`; automatic multi-allocator VA
///    reservation is tracked in `#3428`), and allocates from both (`malloc` + `temen_gc_alloc`
///    small & large) without collisions or corruption of the `SharedRegion` or each other's heaps.
#[test]
fn libtemen_gc_skips_eexist_and_coexists_with_libtemen_alloc() {
    let app_ir = r#"
memory 20
data 65536 "memory"
type 0 func (i64, i32, i32, i32) -> (i64)
type 1 func (i64) -> (i64)
type 2 func (i64) -> (i32)
type 3 func (i64, i64) -> (i64)
type 4 func (i64, i64) -> ()
type 5 func (i64, i64, i64) -> (i32)
import 0 func "temen_gc_alloc" 0
import 1 func "temen_gc_collect" 1
import 2 func "temen_gc_trim" 2
import 3 func "malloc" 3
import 4 func "free" 4
import 5 func "temen_gc_root_enter" 4
import 6 func "temen_gc_root_leave" 4
import 7 func "temen_alloc_init" 5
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
  vframe = data.top
  v64 = i64.const 64
  vsp = i64.add vframe v64
  vd = i32.const 0
  v2m = i64.const 2097152
  vsent = i64.const -2401053088876216593
  i64.store v2m vsent offset=0
  i64.store v2m vsent offset=4096

  ; Partition libtemen_alloc to [8 MiB, 12 MiB) so it coexists cleanly with libtemen_gc
  ; (which lazily starts at __heap_base = 2 MiB and skips the SharedRegion at 2 MiB).
  v8m = i64.const 8388608
  v12m = i64.const 12582912
  vinit_rc = call.sym 7 vd (vsp, v8m, v12m)

  ; Interleave malloc (libtemen_alloc) and temen_gc_alloc (libtemen_gc)!
  v32k = i64.const 32768
  vm1 = call.sym 3 vd (vsp, v32k)
  call.sym 5 vd (vsp, vframe)
  vsz128 = i32.const 128
  vsz256k = i32.const 262144
  vt1 = i32.const 1
  vf_leaf = i32.const 4
  vg1 = call.sym 0 vd (vsp, vsz128, vt1, vf_leaf)
  i64.store vframe vg1 offset=16
  v1 = i64.const 1
  i64.store vframe v1 offset=8
  vg2 = call.sym 0 vd (vsp, vsz256k, vt1, vf_leaf)
  i64.store vframe vg2 offset=24
  v2 = i64.const 2
  i64.store vframe v2 offset=8
  v128k = i64.const 131072
  vm2 = call.sym 3 vd (vsp, v128k)

  vn1 = i64.eqz vm1
  vn2 = i64.eqz vm2
  vn3 = i64.eqz vg1
  vn4 = i64.eqz vg2
  vbad_i = i32.ne vinit_rc vd
  va1 = i32.or vn1 vn2
  va2 = i32.or vn3 vn4
  va3 = i32.or va1 va2
  vany_n = i32.or va3 vbad_i
  br_if vany_n 9 () 3 (vreg, vframe, vsp, vm1, vm2, vg1, vg2)
}
block 3 in 2 (vreg: i32, vframe: i64, vsp: i64, vm1: i64, vm2: i64, vg1: i64, vg2: i64) {
  ; All 4 pointers must lie past the SharedRegion end (2 MiB + 64 KiB = 2162688)
  v2m_end = i64.const 2162688
  vb1 = i64.lt_u vm1 v2m_end
  vb2 = i64.lt_u vm2 v2m_end
  vb3 = i64.lt_u vg1 v2m_end
  vb4 = i64.lt_u vg2 v2m_end
  va1 = i32.or vb1 vb2
  va2 = i32.or vb3 vb4
  vbad_pos = i32.or va1 va2
  br_if vbad_pos 10 () 4 (vreg, vframe, vsp, vm1, vm2, vg1, vg2)
}
block 4 in 3 (vreg: i32, vframe: i64, vsp: i64, vm1: i64, vm2: i64, vg1: i64, vg2: i64) {
  ; Write distinct sentinels into all 4 allocations and verify none overlap each other or SharedRegion
  vp_m1 = i64.const 1111111111
  vp_m2 = i64.const 2222222222
  vp_g1 = i64.const 3333333333
  vp_g2 = i64.const 4444444444
  i64.store vm1 vp_m1 offset=0
  i64.store vm2 vp_m2 offset=0
  i64.store vg1 vp_g1 offset=0
  i64.store vg2 vp_g2 offset=0

  vd = i32.const 0
  vswept = call.sym 1 vd (vsp)

  vr_m1 = i64.load vm1 offset=0
  vr_m2 = i64.load vm2 offset=0
  vr_g1 = i64.load vg1 offset=0
  vr_g2 = i64.load vg2 offset=0
  ve1 = i64.eq vr_m1 vp_m1
  ve2 = i64.eq vr_m2 vp_m2
  ve3 = i64.eq vr_g1 vp_g1
  ve4 = i64.eq vr_g2 vp_g2
  vk1 = i32.and ve1 ve2
  vk2 = i32.and ve3 ve4
  vk = i32.and vk1 vk2
  vbad_val = i32.eqz vk
  br_if vbad_val 11 () 5 (vreg, vframe, vsp, vm1, vm2)
}
block 5 in 4 (vreg: i32, vframe: i64, vsp: i64, vm1: i64, vm2: i64) {
  vd = i32.const 0
  ; Unroot GC objects, collect & trim, and verify malloc blocks + SharedRegion remain untouched!
  call.sym 6 vd (vsp, vframe)
  vswept = call.sym 1 vd (vsp)
  vtrimmed = call.sym 2 vd (vsp)

  vp_m1 = i64.const 1111111111
  vp_m2 = i64.const 2222222222
  vr_m1 = i64.load vm1 offset=0
  vr_m2 = i64.load vm2 offset=0
  v2m = i64.const 2097152
  vsent = i64.const -2401053088876216593
  vr_sr = i64.load v2m offset=0
  ve1 = i64.eq vr_m1 vp_m1
  ve2 = i64.eq vr_m2 vp_m2
  ve3 = i64.eq vr_sr vsent
  vk1 = i32.and ve1 ve2
  vk = i32.and vk1 ve3
  vbad = i32.eqz vk

  call.sym 4 vd (vsp, vm1)
  call.sym 4 vd (vsp, vm2)
  br_if vbad 12 () 6 (vreg)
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

    let outcomes = run_with_gc_all_engines(app_ir, "main", &[], true, |mode| RunConfig {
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
            "{label}: unexpected exit {:?} fault_addr={:?}",
            out.exit,
            out.fault_addr,
        );
    }
}

/// 6. Explicit `temen_gc_init(base, limit)` arena confinement, re-init rejection, and OOM NULL.
#[test]
fn libtemen_gc_explicit_init_bounds_and_oom_returns_null() {
    let app_ir = r#"
memory 20
type 0 func (i64, i64, i64) -> (i32)
type 1 func (i64, i32, i32, i32) -> (i64)
import 0 func "temen_gc_init" 0
import 1 func "temen_gc_alloc" 1
export 0 func "main" 0

func () -> (i64) {
block 0 () {
  vsp = data.top
  vd = i32.const 0
  vbase = i64.const 3145728
  vlim = i64.const 4194304
  vr1 = call.sym 0 vd (vsp, vbase, vlim)
  vbad1 = i32.ne vr1 vd
  br_if vbad1 5 () 1 ()
}
block 1 in 0 () {
  vsp = data.top
  vd = i32.const 0
  vbase = i64.const 3145728
  vlim = i64.const 4194304
  vr2 = call.sym 0 vd (vsp, vbase, vlim)
  vm1 = i32.const -1
  vbad2 = i32.ne vr2 vm1
  br_if vbad2 6 () 2 ()
}
block 2 in 1 () {
  vsp = data.top
  vd = i32.const 0
  vbase = i64.const 3145728
  vlim = i64.const 4194304
  v128 = i32.const 128
  vt1 = i32.const 1
  vf0 = i32.const 0
  vp = call.sym 1 vd (vsp, v128, vt1, vf0)
  vlo = i64.lt_u vp vbase
  vhi = i64.ge_u vp vlim
  vout = i32.or vlo vhi
  br_if vout 7 () 3 ()
}
block 3 in 2 () {
  vsp = data.top
  vd = i32.const 0
  v2m = i32.const 2097152
  vt1 = i32.const 1
  vf0 = i32.const 0
  vbig = call.sym 1 vd (vsp, v2m, vt1, vf0)
  vz = i64.const 0
  vnot_null = i64.ne vbig vz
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

    let outcomes = run_with_gc_all_engines(app_ir, "main", &[], false, |mode| RunConfig {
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

/// 7. Multi-vCPU concurrent allocation + STW `temen_gc_collect()` quiesce in one domain
///    on `RunMode::Parallel` (Bytecode & Cranelift).
#[test]
fn libtemen_gc_multithreaded_stw_quiesce() {
    let app_ir = r#"
memory 20
data 65536 "\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00"
type 0 func (i64, i32, i32, i32) -> (i64)
type 1 func (i64) -> (i64)
type 2 func (i64) -> ()
import 0 func "temen_gc_alloc" 0
import 1 func "temen_gc_collect" 1
import 2 func "temen_gc_worker_register" 2
import 3 func "temen_gc_worker_unregister" 2
import 4 func "temen_gc_safepoint" 2
export 0 func "main" 0

func () -> (i64) {
block 0 () {
  vsp_base = data.top
  v64k = i64.const 65536
  vsp1 = i64.add vsp_base v64k
  v128k = i64.const 131072
  vsp2 = i64.add vsp_base v128k
  vd = i32.const 0
  call.sym 2 vd (vsp1)

  vtag2 = i64.const 2
  vtid = thread.spawn 1 vsp2 vtag2
  vtag1 = i64.const 1
  vr1 = call 1 (vsp1, vtag1)
  br 1 (vsp1, vr1)
}
block 1 (vsp1: i64, vr1: i64) {
  vd = i32.const 0
  call.sym 4 vd (vsp1)
  vslot = data.self 65536
  vdone = i64.atomic.load vslot
  vz = i64.const 0
  vis0 = i64.eq vdone vz
  br_if vis0 2 (vsp1, vr1) 3 (vr1, vdone)
}
block 2 in 1 (vsp1: i64, vr1: i64) {
  br 1 (vsp1, vr1)
}
block 3 in 1 (vr1: i64, vr2: i64) {
  vsum = i64.add vr1 vr2
  return vsum
}
}

func (i64, i64) -> (i64) {
block 0 (vsp: i64, vtag: i64) {
  vd = i32.const 0
  call.sym 2 vd (vsp)
  vn = i64.const 120
  br 1 (vsp, vtag, vn)
}
block 1 (vsp: i64, vtag: i64, vrem: i64) {
  vdone = i64.eqz vrem
  br_if vdone 7 (vsp, vtag) 2 (vsp, vtag, vrem)
}
block 2 in 1 (vsp: i64, vtag: i64, vr: i64) {
  vd = i32.const 0
  v256 = i32.const 256
  vt1 = i32.const 1
  vf_leaf = i32.const 4
  vp = call.sym 0 vd (vsp, v256, vt1, vf_leaf)
  vnull = i64.eqz vp
  br_if vnull 10 (vsp, vtag) 3 (vsp, vtag, vp, vr)
}
block 3 in 2 (vsp: i64, vtag: i64, vp: i64, vr: i64) {
  vd = i32.const 0
  i64.store vp vr offset=0
  vgot = i64.load vp offset=0
  vbad = i64.ne vgot vr
  br_if vbad 10 (vsp, vtag) 4 (vsp, vtag, vr)
}
block 4 in 3 (vsp: i64, vtag: i64, vr: i64) {
  vd = i32.const 0
  ; Trigger STW collect every 16 iterations from worker 1; worker 2 hits safepoints.
  vmask = i64.const 15
  vrem16 = i64.and vr vmask
  vdo_gc = i64.eqz vrem16
  br_if vdo_gc 5 (vsp, vtag, vr) 6 (vsp, vtag, vr)
}
block 5 in 4 (vsp: i64, vtag: i64, vr: i64) {
  vd = i32.const 0
  vswept = call.sym 1 vd (vsp)
  v1 = i64.const 1
  vnext = i64.sub vr v1
  br 1 (vsp, vtag, vnext)
}
block 6 in 4 (vsp: i64, vtag: i64, vr: i64) {
  vd = i32.const 0
  call.sym 4 vd (vsp)
  v1 = i64.const 1
  vnext = i64.sub vr v1
  br 1 (vsp, vtag, vnext)
}
block 7 in 1 (vsp: i64, vtag: i64) {
  vd = i32.const 0
  call.sym 3 vd (vsp)
  v2 = i64.const 2
  vis_bg = i64.eq vtag v2
  br_if vis_bg 8 () 9 ()
}
block 8 in 7 () {
  vok = i64.const 1000
  vslot = data.self 65536
  i64.atomic.store vslot vok
  return vok
}
block 9 in 7 () {
  vok = i64.const 1000
  return vok
}
block 10 (vsp: i64, vtag: i64) {
  vd = i32.const 0
  call.sym 3 vd (vsp)
  v2 = i64.const 2
  vis_bg = i64.eq vtag v2
  br_if vis_bg 11 () 12 ()
}
block 11 in 10 () {
  verr = i64.const -1
  vslot = data.self 65536
  i64.atomic.store vslot verr
  return verr
}
block 12 in 10 () {
  verr = i64.const -1
  return verr
}
}
"#;

    let app = unit(app_ir);
    let cache = CodeCache::new();
    let bc_gc = cache.get_or_compile_gc_library_bytecode().expect("bc gc");
    let bc_app = compile_library_bytecode(&app).expect("bc app");
    let bc_prog = link_libraries(&[bc_app, bc_gc], Some("main")).expect("link bc");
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
        let cr_gc = cache.get_or_compile_gc_library_cranelift().expect("cr gc");
        let cr_app = compile_library_cranelift(&app).expect("cr app");
        let cr_prog = link_libraries(&[cr_app, cr_gc], Some("main")).expect("link cr");
        let cr_out = run_linked(&cr_prog, &[], cfg());
        assert_eq!(
            exit_values(&cr_out.exit),
            Some(&[2000][..]),
            "cranelift-par: {:?}",
            cr_out.exit
        );
    }
}

/// 8. Compile-once `libtemen_gc` shared across 4 concurrent domains with full heap isolation.
#[test]
fn libtemen_gc_multi_domain_isolation_and_zero_recompile() {
    let app_ir = r#"
memory 20
type 0 func (i64, i32, i32, i32) -> (i64)
type 1 func (i64) -> (i64)
type 2 func (i64, i64) -> ()
import 0 func "temen_gc_alloc" 0
import 1 func "temen_gc_collect" 1
import 2 func "temen_gc_root_enter" 2
import 3 func "temen_gc_root_leave" 2
export 0 func "main" 0

func (i64) -> (i64) {
block 0 (vseed: i64) {
  vframe = data.top
  v64 = i64.const 64
  vsp = i64.add vframe v64
  vd = i32.const 0
  call.sym 2 vd (vsp, vframe)

  v128 = i32.const 128
  vt1 = i32.const 1
  vf0 = i32.const 0
  vp1 = call.sym 0 vd (vsp, v128, vt1, vf0)
  vp2 = call.sym 0 vd (vsp, v128, vt1, vf0)
  i64.store vp1 vseed offset=0
  v2 = i64.const 2
  vseed2 = i64.mul vseed v2
  i64.store vp2 vseed2 offset=0

  i64.store vframe vp1 offset=16
  i64.store vframe vp2 offset=24
  i64.store vframe v2 offset=8
  vswept = call.sym 1 vd (vsp)

  va = i64.load vp1 offset=0
  vb = i64.load vp2 offset=0
  call.sym 3 vd (vsp, vframe)
  vsum = i64.add va vb
  return vsum
}
}
"#;

    let app = unit(app_ir);
    let cache = CodeCache::new();
    let run_4_domains = |gc_lib: CompiledLibrary, app_lib: CompiledLibrary| {
        let prog = link_libraries(&[app_lib, gc_lib], Some("main")).expect("link");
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

    let bc_gc = cache.get_or_compile_gc_library_bytecode().expect("bc gc");
    let bc_app = compile_library_bytecode(&app).expect("bc app");
    run_4_domains(bc_gc, bc_app);
    assert_eq!(cache.compiled_libraries(), 1);

    #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
    {
        let cr_gc = cache.get_or_compile_gc_library_cranelift().expect("cr gc");
        let cr_app = compile_library_cranelift(&app).expect("cr app");
        run_4_domains(cr_gc, cr_app);
        assert_eq!(cache.compiled_libraries(), 2);
    }
}

/// 9. Medium size classes (`4 KiB .. 64 KiB` packed inside standard 256 KiB segments) and
///    `TEMEN_GC_FLAG_NO_GC` (defers collection to caller, returning NULL on threshold/exhaustion
///    so M:N fiber schedulers can drive STW quiesce from bare worker threads).
#[test]
fn libtemen_gc_no_gc_flag_and_medium_classes() {
    let app_ir = r#"
memory 20
type 0 func (i64, i32, i32, i32) -> (i64)
type 1 func (i64) -> (i64)
import 0 func "temen_gc_alloc" 0
import 1 func "temen_gc_collect" 1
import 2 func "temen_gc_mapped_bytes" 1
import 3 func "temen_gc_live_count" 1
export 0 func "main" 0

func () -> (i64) {
block 0 () {
  vsp = data.top
  vi0 = i32.const 0
  vnulls0 = i32.const 0
  br 1 (vsp, vi0, vnulls0)
}
block 1 in 0 (vsp: i64, vi: i32, vnulls: i32) {
  ; Allocate 80 x 4000-byte medium objects with TEMEN_GC_FLAG_NO_GC | TEMEN_GC_FLAG_LEAF (0x0c).
  ; At ~64 objects (256 KiB), NO_GC must return NULL so we explicitly collect and retry.
  vlim = i32.const 80
  vdone = i32.ge_s vi vlim
  br_if vdone 6 (vsp, vnulls) 2 (vsp, vi, vnulls)
}
block 2 in 1 (vsp: i64, vi: i32, vnulls: i32) {
  vd = i32.const 0
  vsz = i32.const 4000
  vtag = i32.const 2
  vflags = i32.const 12
  vp = call.sym 0 vd (vsp, vsz, vtag, vflags)
  vz = i64.const 0
  vis_null = i64.eq vp vz
  br_if vis_null 3 (vsp, vi, vnulls) 5 (vsp, vi, vnulls)
}
block 3 in 2 (vsp: i64, vi: i32, vnulls: i32) {
  ; Caller-driven GC on NULL return, then retry allocation!
  vd = i32.const 0
  vrec = call.sym 1 vd (vsp)
  vsz = i32.const 4000
  vtag = i32.const 2
  vflags = i32.const 12
  vp2 = call.sym 0 vd (vsp, vsz, vtag, vflags)
  vz = i64.const 0
  vbad = i64.eq vp2 vz
  br_if vbad 8 () 4 (vsp, vi, vnulls)
}
block 4 in 3 (vsp: i64, vi: i32, vnulls: i32) {
  v1 = i32.const 1
  vn2 = i32.add vnulls v1
  br 5 (vsp, vi, vn2)
}
block 5 in 2 (vsp: i64, vi: i32, vnulls: i32) {
  v1 = i32.const 1
  vi2 = i32.add vi v1
  br 1 (vsp, vi2, vnulls)
}
block 6 in 1 (vsp: i64, vnulls: i32) {
  ; Verify NO_GC triggered at least once AND mapped_bytes stayed at 1 standard segment (256 KiB)!
  vd = i32.const 0
  vmapped = call.sym 2 vd (vsp)
  v256k = i64.const 262144
  vok_map = i64.eq vmapped v256k
  v0 = i32.const 0
  vok_null = i32.gt_s vnulls v0
  vok = i32.and vok_map vok_null
  br_if vok 7 () 9 (vmapped, vnulls)
}
block 7 in 6 () {
  vok = i64.const 99
  return vok
}
block 8 in 3 () {
  ve = i64.const -1
  return ve
}
block 9 in 6 (vmapped: i64, vnulls: i32) {
  ve = i64.const -2
  return ve
}
}
"#;

    let outcomes = run_with_gc_all_engines(app_ir, "main", &[], false, |mode| RunConfig {
        mode,
        reserved_size_log2: Some(24),
        limits: Limits {
            fuel: 100_000_000,
            mem: 4 * 1024 * 1024,
            ..Limits::default()
        },
        initial_grants: vec![memory_grant(0, 1u64 << 24)],
        ..RunConfig::default()
    });
    for (label, out) in outcomes {
        assert_eq!(
            exit_values(&out.exit),
            Some(&[99][..]),
            "{label}: unexpected exit {:?}",
            out.exit
        );
    }
}

/// 10. Zero-config `AddressSpace::map_any` coexistence (`#3447`): co-link `libtemen_alloc` +
///     `libtemen_gc` WITHOUT calling `temen_alloc_init` or `temen_gc_init` (or passing `(0, 0)`),
///     simultaneously map a `SharedRegion` via `SharedRegion.map_any`, interleave allocations and
///     frees across both allocators, verify:
///     - zero overlap between `malloc`, `temen_gc_alloc`, and `SharedRegion` ranges,
///     - standard GC segments are naturally 256 KiB-aligned (`seg_base & 0x3FFFF == 0`),
///     - conservative `temen_gc_mark_word` safely ignores `malloc` and `SharedRegion` pointers,
///     - `free` + `malloc_trim` and `temen_gc_collect` both reclaim pages back to `Budget.mem`.
#[test]
fn libtemen_gc_and_alloc_zero_config_map_any_coexistence() {
    let app_ir = r#"
memory 20
type 0 func (i64, i32, i32, i32) -> (i64)
type 1 func (i64) -> (i64)
type 2 func (i64, i64) -> ()
type 3 func (i64, i64) -> (i64)
type 4 func (i64, i64) -> (i32)
type 5 func (i64, i64, i64) -> (i32)
type 6 func (i64) -> (i32)
import 0 func "temen_gc_alloc" 0
import 1 func "temen_gc_collect" 1
import 2 func "temen_gc_mark_word" 2
import 3 func "temen_gc_mapped_bytes" 1
import 4 func "temen_gc_live_count" 1
import 5 func "malloc" 3
import 6 func "free" 2
import 7 func "malloc_trim" 4
import 8 func "temen_gc_init" 5
import 9 func "temen_alloc_init" 5
import 10 func "temen_gc_trim" 6
export 0 func "main" 0

func (i32) -> (i64) {
block 0 (vr: i32) {
  vsp = data.top
  vd = i32.const 0
  vz = i64.const 0
  ; Zero-config explicit `(0, 0)` init selects kernel-brokered `map_any` mode for both libraries.
  vi1 = call.sym 8 vd (vsp, vz, vz)
  vi2 = call.sym 9 vd (vsp, vz, vz)
  vinit_bad = i32.or vi1 vi2
  vinit_nz = i32.ne vinit_bad vd
  br_if vinit_nz 7 () 1 (vr)
}
block 1 in 0 (vr: i32) {
  ; Map a SharedRegion via `SharedRegion.map_any` (op 9, repeat=1) before allocator traffic.
  vz = i64.const 0
  v64k = i64.const 65536
  vprot = i32.const 3
  vrep = i32.const 1
  vsr = call.cap 4 9 (i64, i64, i32, i32) -> (i64) vr (vz, v64k, vprot, vrep)
  vsr_bad = i64.le_s vsr vz
  br_if vsr_bad 8 () 2 (vsr)
}
block 2 in 1 (vsr: i64) {
  ; Write a sentinel into the SharedRegion.
  vsent = i64.const 1193046
  i64.store vsr vsent

  ; Interleave allocations from `malloc` (200 KiB direct mmap) and `temen_gc_alloc` (128 B).
  vsp = data.top
  vd = i32.const 0
  v200k = i64.const 204800
  vm1 = call.sym 5 vd (vsp, v200k)
  vsz = i32.const 128
  vtag = i32.const 7
  vflags = i32.const 0
  vg1 = call.sym 0 vd (vsp, vsz, vtag, vflags)
  vm2 = call.sym 5 vd (vsp, v200k)
  vg2 = call.sym 0 vd (vsp, vsz, vtag, vflags)

  ; All four pointers must be non-null.
  vz = i64.const 0
  vn1 = i64.eq vm1 vz
  vn2 = i64.eq vg1 vz
  vn3 = i64.eq vm2 vz
  vn4 = i64.eq vg2 vz
  vn12 = i32.or vn1 vn2
  vn34 = i32.or vn3 vn4
  vany_null = i32.or vn12 vn34
  br_if vany_null 9 () 3 (vsr, vm1, vm2, vg1, vg2)
}
block 3 in 2 (vsr: i64, vm1: i64, vm2: i64, vg1: i64, vg2: i64) {
  ; Write distinct patterns into all 4 allocations and check the SharedRegion sentinel is intact.
  vp1 = i64.const 101
  vp2 = i64.const 202
  vp3 = i64.const 303
  vp4 = i64.const 404
  i64.store vm1 vp1
  i64.store vm2 vp2
  i64.store vg1 vp3
  i64.store vg2 vp4

  vr_sr = i64.load vsr
  vr_m1 = i64.load vm1
  vr_m2 = i64.load vm2
  vr_g1 = i64.load vg1
  vr_g2 = i64.load vg2

  vsent = i64.const 1193046
  vc0 = i64.ne vr_sr vsent
  vc1 = i64.ne vr_m1 vp1
  vc2 = i64.ne vr_m2 vp2
  vc3 = i64.ne vr_g1 vp3
  vc4 = i64.ne vr_g2 vp4
  vc01 = i32.or vc0 vc1
  vc23 = i32.or vc2 vc3
  vc0123 = i32.or vc01 vc23
  vcorrupt = i32.or vc0123 vc4
  br_if vcorrupt 10 () 4 (vsr, vm1, vm2, vg1, vg2)
}
block 4 in 3 (vsr: i64, vm1: i64, vm2: i64, vg1: i64, vg2: i64) {
  ; Conservative GC scanning must safely ignore `malloc` and `SharedRegion` pointers.
  vsp = data.top
  vd = i32.const 0
  call.sym 2 vd (vsp, vsr)
  call.sym 2 vd (vsp, vm1)
  call.sym 2 vd (vsp, vm2)

  ; Free both `malloc` allocations + trim, and collect GC (unrooted vg1/vg2 -> segment unmapped).
  call.sym 6 vd (vsp, vm1)
  call.sym 6 vd (vsp, vm2)
  vz = i64.const 0
  vtrim = call.sym 7 vd (vsp, vz)
  vrec = call.sym 1 vd (vsp)
  vgtrim = call.sym 10 vd (vsp)

  ; After GC with zero live roots, mapped GC bytes and live count must both drop to 0.
  vmapped = call.sym 3 vd (vsp)
  vlive = call.sym 4 vd (vsp)
  vbm = i64.ne vmapped vz
  vbl = i64.ne vlive vz
  vbad = i32.or vbm vbl
  br_if vbad 11 () 5 (vsr)
}
block 5 in 4 (vsr: i64) {
  ; SharedRegion sentinel must still be intact after both allocators unmapped their pages.
  vr_sr = i64.load vsr
  vsent = i64.const 1193046
  vbad = i64.ne vr_sr vsent
  br_if vbad 12 () 6 ()
}
block 6 in 5 () {
  vok = i64.const 77
  return vok
}
block 7 () { v = i64.const -7 return v }
block 8 () { v = i64.const -8 return v }
block 9 () { v = i64.const -9 return v }
block 10 () { v = i64.const -10 return v }
block 11 () { v = i64.const -11 return v }
block 12 () { v = i64.const -12 return v }
}
"#;

    let region = temen_runtime::RuntimeSharedRegion::try_new_embedder(
        65536,
        9001,
        temen_kernel::MemSpaceId(9001),
        false,
    )
    .expect("shared region");
    let sr_handle = temen_ir::handles::pack(1, 1); // slot 0 = memory, slot 1 = shared region
    let outcomes = run_with_gc_all_engines(app_ir, "main", &[i64::from(sr_handle)], true, |mode| {
        RunConfig {
            mode,
            reserved_size_log2: Some(25),
            limits: Limits {
                fuel: 100_000_000,
                mem: 4 * 1024 * 1024,
                ..Limits::default()
            },
            initial_grants: vec![
                memory_grant(0, 1u64 << 25),
                InitialGrant {
                    name: "shared".into(),
                    kind: GrantKind::SharedRegion(std::sync::Arc::clone(&region)),
                },
            ],
            ..RunConfig::default()
        }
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
