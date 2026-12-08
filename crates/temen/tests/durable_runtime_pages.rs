//! #2426 — a durable module's runtime keeps words in its window that the host reads and writes
//! outside the guest's guarded code, all in the shadow arena the module declared (#2518): its control
//! words (a freeze request rings the freeze word) and its regions (a freeze flattens each parked fiber
//! into its region). A guest that re-protected one of their pages made the host fault: a SIGSEGV in
//! the embedder. So every engine refuses a page op over those pages, as it refuses the NULL guard
//! (`temen_ir::durable_abi::ShadowArena::fences`).
#![cfg(any(
    all(unix, target_arch = "x86_64"),
    all(unix, target_arch = "aarch64"),
    all(windows, target_arch = "x86_64")
))]

use std::sync::{mpsc, Arc};
use std::time::Duration;
use temen_durable::{init_durable_window, transform_module};
use temen_ir::durable_abi::ShadowArena;
use temen_ir::errno::EINVAL;
use temen_ir::handles;
use temen_kernel::{ContextExit, DomainControl};
use temen_runtime::{
    compile_bytecode, compile_cranelift, host_page_size, run, GrantKind, InitialGrant, RunConfig,
    RunMode,
};

/// The arena the guests here declare: page-aligned on every host page size, past a gap above the
/// NULL guard.
const ARENA: ShadowArena = ShadowArena::new(1 << 17, 1 << 18);

/// `memory 19` with `ARENA` declared, or none.
fn memory(arena: bool) -> String {
    match arena {
        true => format!("memory 19 shadow {} {}\n", ARENA.base, ARENA.end),
        false => "memory 19\n".to_string(),
    }
}

/// The page ops below, as `(op, offset, len, prot)`, on a host of `page` bytes: three over the
/// arena's first page, which holds its control words; one over the first page above the NULL guard,
/// where the control words sat until #2518 and which is the guest's now; two more over the arena (its
/// last page, and one straddling into it from below); and one just past it.
fn ops(page: u64) -> [(u32, u64, u64, i64); 7] {
    let words = ARENA.freeze_word().expect("the arena's control words") / page * page;
    let above_guard = temen_ir::module_null_guard().next_multiple_of(page);
    [
        (2, words, page, 1),
        (0, words, page, 3),
        (1, words, page, 0),
        (2, above_guard, page, 1),
        (2, ARENA.end - page, page, 1),
        (2, ARENA.base - page, 2 * page, 1),
        (2, ARENA.end, page, 1),
    ]
}

/// A guest that makes each of [`ops`] through its `AddressSpace` (`v0`) and returns a mask: bit `i`
/// set when op `i` was refused with `-EINVAL`, and `1 << 8` when another op answered anything but 0.
fn page_ops(arena: bool) -> temen_ir::Module {
    let mut src =
        memory(arena) + "func (i32) -> (i64) {\nblock 0 (v0: i32) {\n  vm0 = i64.const 0\n";
    for (i, (op, off, len, prot)) in ops(host_page_size()).into_iter().enumerate() {
        let sig = match op {
            1 => format!("(i64, i64) -> (i64) v0 (vo{i}, vl{i})"),
            _ => format!("(i64, i64, i64) -> (i64) v0 (vo{i}, vl{i}, vp{i})"),
        };
        let bit = 1i64 << i;
        src += &format!(
            "  vo{i} = i64.const {off}\n  vl{i} = i64.const {len}\n  vp{i} = i64.const {prot}\n  \
             vr{i} = call.cap 3 {op} {sig}\n  ve{i} = i64.const {EINVAL}\n  \
             vq{i} = i64.eq vr{i} ve{i}\n  vz{i} = i64.eqz vr{i}\n  vok{i} = i32.or vq{i} vz{i}\n  \
             vb{i} = i64.const {bit}\n  vn{i} = i64.const 0\n  vbe{i} = i64.const 256\n  \
             vs{i} = select vq{i} vb{i} vn{i}\n  vbad{i} = select vok{i} vn{i} vbe{i}\n  \
             vmi{i} = i64.or vm{i} vs{i}\n  vm{j} = i64.or vmi{i} vbad{i}\n",
            j = i + 1,
        );
    }
    src += &format!("  return vm{}\n  }}\n}}\n", ops(1).len());
    let m = temen_text::parse_module(&src).expect("parse");
    temen_verify::verify_module(&m).expect("verify");
    m
}

/// `m`'s entry on Cooperative Bytecode, Parallel Bytecode, and Cranelift, given its `AddressSpace`.
fn on_every_engine(m: &temen_ir::Module) -> [(&'static str, i64); 3] {
    let space = handles::pack(0, 1) as i32 as i64;
    let run_one = |eng, mode| {
        let cfg = RunConfig {
            mode,
            reserved_size_log2: Some(temen_ir::DEFAULT_RESERVED_LOG2),
            initial_grants: vec![InitialGrant {
                name: "memory".into(),
                kind: GrantKind::AddressSpace {
                    base: 0,
                    size: u64::MAX,
                },
            }],
            ..RunConfig::default()
        };
        match run(eng, 0, &[space], cfg).exit {
            ContextExit::Returned(v) => v[0],
            other => panic!("the guest ended {other:?}"),
        }
    };
    [
        (
            "bytecode-coop",
            run_one(compile_bytecode(m).expect("bytecode"), RunMode::Cooperative),
        ),
        (
            "bytecode-par",
            run_one(compile_bytecode(m).expect("bytecode"), RunMode::Parallel),
        ),
        (
            "cranelift",
            run_one(compile_cranelift(m).expect("cranelift"), RunMode::Parallel),
        ),
    ]
}

/// A module that declares an arena has its arena fenced, the page holding its control words with
/// the rest, on every engine; a page below it, or past it, takes page ops as before, the one above
/// the NULL guard included (#2518). One that declares none fences nothing past the NULL guard.
#[test]
fn every_engine_refuses_page_ops_over_a_durable_modules_runtime_pages() {
    let fenced = 0b0011_0111;
    for (arena, want) in [(true, fenced), (false, 0)] {
        for (engine, got) in on_every_engine(&page_ops(arena)) {
            assert_eq!(got, want, "{engine}, arena declared: {arena}");
        }
    }
}

/// A durable guest that, through its `AddressSpace` (`v0`), protects `[at, at + page)` to `prot`
/// once its fiber (context 1, whose region starts at `ARENA.region_base(1)`) is parked, then polls
/// in a long loop a freeze cuts.
fn guest(at: u64, prot: i64) -> temen_ir::Module {
    let src = format!(
        "{}func (i32) -> (i64) {{
block 0 (v0: i32) {{
  vf = ref.func 1
  vsp = i64.const 400000
  vk = cont.new vf vsp
  vz = i64.const 0
  vs, vx = cont.resume vk vz
  va = i64.const {at}
  vl = i64.const {page}
  vp = i64.const {prot}
  vr = call.cap 3 2 (i64, i64, i64) -> (i64) v0 (va, vl, vp)
  br 1(vz, vr)
}}
block 1 (vi: i64, vr1: i64) {{
  vn = i64.const 3000000000
  vc = i64.lt_s vi vn
  br_if vc 2(vi, vr1) 3(vr1)
}}
block 2 (vj: i64, vr2: i64) {{
  vo = i64.const 1
  vk2 = i64.add vj vo
  br 1(vk2, vr2)
}}
block 3 (vx3: i64) {{
  return vx3
  }}
}}
func (i64, i64) -> (i64) {{
block 0 (v0: i64, v1: i64) {{
  br 1(v1)
}}
block 1 (va: i64) {{
  vn = suspend va
  br 1(vn)
  }}
}}
",
        memory(true),
        page = host_page_size(),
    );
    let m = temen_text::parse_module(&src).expect("parse");
    let m = transform_module(&m).expect("transform");
    temen_verify::verify_module(&m).expect("verify");
    m
}

/// Run `m` durably on Cranelift (and Bytecode) while the embedder requests a freeze from another
/// thread, and return how it ended: before #2426 the host faulted on the page the guest
/// re-protected, killing this process with SIGSEGV.
fn freeze_on_both_engines(m: &temen_ir::Module) {
    let space = handles::pack(1, 1) as i32 as i64;
    for (label, eng, mode) in [
        (
            "bytecode",
            compile_bytecode(m).expect("compile bytecode"),
            RunMode::Cooperative,
        ),
        (
            "cranelift",
            compile_cranelift(m).expect("compile cranelift"),
            RunMode::Parallel,
        ),
    ] {
        let win = init_durable_window(1 << 19, ARENA);
        let (ctl_tx, ctl_rx) = mpsc::channel::<DomainControl>();
        let ctl_thread = std::thread::spawn(move || {
            if let Ok(ctl) = ctl_rx.recv_timeout(Duration::from_secs(30)) {
                std::thread::sleep(Duration::from_millis(100));
                ctl.request_freeze();
            }
        });
        let cfg = RunConfig {
            mode,
            reserved_size_log2: Some(19),
            init_mem: Some(win),
            initial_grants: vec![
                InitialGrant {
                    name: "freeze".into(),
                    kind: GrantKind::FreezeAuthority,
                },
                InitialGrant {
                    name: "memory".into(),
                    kind: GrantKind::AddressSpace {
                        base: 0,
                        size: u64::MAX,
                    },
                },
            ],
            on_domain_created: Some(Arc::new(move |_, ctl| {
                let _ = ctl_tx.send(ctl);
            })),
            ..RunConfig::default()
        };
        let out = run(eng, 0, &[space], cfg);
        ctl_thread.join().expect("controller");
        assert!(
            matches!(out.exit, ContextExit::Returned(_)),
            "{label}: expected clean freeze/return, got {:?}",
            out.exit
        );
    }
}

/// The freeze request rings the freeze word: it reaches a guest that tried to make its page
/// read-only, which the guest's own run freezes under.
#[test]
fn a_freeze_rings_the_freeze_word_of_a_guest_that_tried_to_protect_it() {
    let page = host_page_size();
    let words = ARENA.freeze_word().expect("the arena's control words") / page * page;
    freeze_on_both_engines(&guest(words, 1));
}

/// The freeze flattens the parked fiber into its region: it reaches a guest that tried to make that
/// region inaccessible.
#[test]
fn a_freeze_flattens_a_fiber_whose_region_the_guest_tried_to_close() {
    freeze_on_both_engines(&guest(ARENA.region_base(1), 0));
}
