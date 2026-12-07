//! §13 SharedRegion — end-to-end through the real `call.cap` dispatch (iface 4) on both Bytecode
//! and Cranelift: a host-granted shared region mapped into the window at *two* offsets aliases the
//! same bytes, so a store at one offset is visible at a load from the other — including the **magic
//! ring buffer** (adjacent mappings + a single access *straddling the seam*, which wraps tail→head
//! as one contiguous access; tested differentially below). The guest queries the region's `page_size`
//! (op 3) and works in whole granules, so it is host-agnostic (4 KiB / 16 KiB on unix, the 64 KiB
//! allocation granularity on Windows — what `MapViewOfFile3` requires).

use temen_ir::handles;
use temen_kernel::{ContextExit, MemSpaceId};
use temen_runtime::{
    compile_bytecode, compile_cranelift, run, GrantKind, InitialGrant, RunConfig, RunMode,
    RuntimeSharedRegion,
};
use temen_text::parse_module;
use temen_verify::verify_module;

const MARKER: i64 = 0x0123_4567_89ab_cdef;
const NULL_GUARD: u64 = temen_ir::POWERBOX_NULL_GUARD;

/// Map the region at window offset 65536 and again at window offset `65536 + page_size`, store
/// `MARKER` at 65536, then return the i64 loaded from `65536 + page_size` — which must read back
/// `MARKER` *iff* the two mappings alias the same backing.
fn alias_probe_src() -> String {
    format!(
        // `memory 18` (256 KiB) so two whole granules fit at window offsets `65536` and
        // `65536 + page_size` — on Windows that granule is the 64 KiB allocation granularity, which
        // `MapViewOfFile3` requires the placement address to align to, so the base must be a multiple
        // of 64 KiB (16384 would EINVAL there). #1094: the mappings also sit above the `[0, 16384)`
        // NULL guard (Region-map pattern: window_off = 65536 — granule-aligned and guard-clearing,
        // region_off = 0).
        "memory 18\n\
         func (i32) -> (i64) {{\n\
         block 0 (v0: i32) {{\n\
         \x20 v1 = call.cap 4 3 () -> (i64) v0 ()\n\
         \x20 v2 = i64.const 0\n\
         \x20 v3 = i32.const 3\n\
         \x20 vg = i64.const 65536\n\
         \x20 vg2 = i64.add vg v1\n\
         \x20 v4 = call.cap 4 0 (i64, i64, i64, i32) -> (i64) v0 (vg, v2, v1, v3)\n\
         \x20 v5 = call.cap 4 0 (i64, i64, i64, i32) -> (i64) v0 (vg2, v2, v1, v3)\n\
         \x20 v6 = i64.const {MARKER}\n\
         \x20 i64.store vg v6\n\
         \x20 v7 = i64.load vg2\n\
         \x20 return v7\n\
           }}\n\
         }}\n"
    )
}

#[test]
fn shared_region_two_offsets_alias_through_cap_call() {
    let src = alias_probe_src();
    let m = parse_module(&src).expect("parse");
    verify_module(&m).expect("verify");

    let h = handles::pack(0, 1) as i32 as i64;
    for (label, eng, mode) in [
        (
            "bytecode",
            compile_bytecode(&m).expect("bytecode"),
            RunMode::Cooperative,
        ),
        (
            "cranelift",
            compile_cranelift(&m).expect("cranelift"),
            RunMode::Parallel,
        ),
    ] {
        // A region comfortably larger than any host page (covers 16 KiB / 64 KiB granules too).
        let region = RuntimeSharedRegion::try_new_embedder(1 << 16, 1, MemSpaceId(1), false)
            .expect("region");
        let cfg = RunConfig {
            mode,
            initial_grants: vec![InitialGrant {
                name: "region".into(),
                kind: GrantKind::SharedRegion(region),
            }],
            ..RunConfig::default()
        };
        let out = run(eng, 0, &[h], cfg);
        assert_eq!(
            out.exit,
            ContextExit::Returned(vec![MARKER]),
            "{label}: the second mapping must alias the first: a store at 65536 must be visible at 65536+page_size"
        );
    }
}

#[test]
fn shared_region_without_second_mapping_is_not_aliased() {
    // Control: map the region only at offset 65536, store MARKER there, and read at 65536+page_size
    // — which is an ordinary (unmapped/zero) window page, *not* aliased. Proves the positive test is
    // non-vacuous.
    let src = format!(
        "memory 18\n\
         func (i32) -> (i64) {{\n\
         block 0 (v0: i32) {{\n\
         \x20 v1 = call.cap 4 3 () -> (i64) v0 ()\n\
         \x20 v2 = i64.const 0\n\
         \x20 v3 = i32.const 3\n\
         \x20 vg = i64.const 65536\n\
         \x20 vg2 = i64.add vg v1\n\
         \x20 v4 = call.cap 4 0 (i64, i64, i64, i32) -> (i64) v0 (vg, v2, v1, v3)\n\
         \x20 v6 = i64.const {MARKER}\n\
         \x20 i64.store vg v6\n\
         \x20 v7 = i64.load vg2\n\
         \x20 return v7\n\
           }}\n\
         }}\n"
    );
    let m = parse_module(&src).expect("parse");
    verify_module(&m).expect("verify");

    let h = handles::pack(0, 1) as i32 as i64;
    for (label, eng, mode) in [
        (
            "bytecode",
            compile_bytecode(&m).expect("bytecode"),
            RunMode::Cooperative,
        ),
        (
            "cranelift",
            compile_cranelift(&m).expect("cranelift"),
            RunMode::Parallel,
        ),
    ] {
        let region = RuntimeSharedRegion::try_new_embedder(1 << 16, 1, MemSpaceId(1), false)
            .expect("region");
        let cfg = RunConfig {
            mode,
            initial_grants: vec![InitialGrant {
                name: "region".into(),
                kind: GrantKind::SharedRegion(region),
            }],
            ..RunConfig::default()
        };
        let out = run(eng, 0, &[h], cfg);
        assert_eq!(
            out.exit,
            ContextExit::Returned(vec![0]),
            "{label}: an un-aliased window page must read zero, not the marker"
        );
    }
}

/// #2109: a host call's buffer copies go through the alias on every engine. The guest maps the
/// region at two window offsets and stores `MARKER` through the first. It writes those 8 bytes into
/// a pipe from the second mapping (the host reads the guest's buffer), reads them back into the
/// second mapping 8 bytes further on (the host fills the guest's buffer), and loads that word
/// through the first mapping: `MARKER` only if both copies resolved the alias.
#[test]
fn host_buffer_copies_go_through_the_alias_on_both_interpreters() {
    let src = format!(
        "memory 18\n\
         func (i32, i32, i32) -> (i64) {{\n\
         block 0 (vr: i32, vw: i32, vrd: i32) {{\n\
         \x20 vg = call.cap 4 3 () -> (i64) vr ()\n\
         \x20 v0 = i64.const 0\n\
         \x20 vp = i32.const 3\n\
         \x20 va = i64.const 65536\n\
         \x20 vb = i64.add va vg\n\
         \x20 vm1 = call.cap 4 0 (i64, i64, i64, i32) -> (i64) vr (va, v0, vg, vp)\n\
         \x20 vm2 = call.cap 4 0 (i64, i64, i64, i32) -> (i64) vr (vb, v0, vg, vp)\n\
         \x20 vmark = i64.const {MARKER}\n\
         \x20 i64.store va vmark\n\
         \x20 v8 = i64.const 8\n\
         \x20 vwn = call.cap 0 1 (i64, i64) -> (i64) vw (vb, v8)\n\
         \x20 vb8 = i64.add vb v8\n\
         \x20 vrn = call.cap 0 0 (i64, i64) -> (i64) vrd (vb8, v8)\n\
         \x20 va8 = i64.add va v8\n\
         \x20 vx = i64.load va8\n\
         \x20 return vx\n\
           }}\n\
         }}\n"
    );
    let m = parse_module(&src).expect("parse");
    verify_module(&m).expect("verify");

    let args = [0u32, 1, 2].map(|s| handles::pack(s, 1) as i32 as i64);
    for (label, eng, mode) in [
        (
            "bytecode-coop",
            compile_bytecode(&m).expect("bytecode"),
            RunMode::Cooperative,
        ),
        (
            "bytecode-par",
            compile_bytecode(&m).expect("bytecode"),
            RunMode::Parallel,
        ),
        (
            "cranelift",
            compile_cranelift(&m).expect("cranelift"),
            RunMode::Parallel,
        ),
    ] {
        let region = RuntimeSharedRegion::try_new_embedder(1 << 16, 1, MemSpaceId(1), false)
            .expect("region");
        let cfg = RunConfig {
            mode,
            initial_grants: vec![
                InitialGrant {
                    name: "region".into(),
                    kind: GrantKind::SharedRegion(region),
                },
                InitialGrant {
                    name: "pw".into(),
                    kind: GrantKind::PipeEnd {
                        pipe_group: 1,
                        is_write: true,
                        cap: 0,
                    },
                },
                InitialGrant {
                    name: "pr".into(),
                    kind: GrantKind::PipeEnd {
                        pipe_group: 1,
                        is_write: false,
                        cap: 0,
                    },
                },
            ],
            ..RunConfig::default()
        };
        let out = run(eng, 0, &args, cfg);
        assert_eq!(
            out.exit,
            ContextExit::Returned(vec![MARKER]),
            "{label}: the pipe's write must read the region through the second mapping, \
             and its read must fill the region through it"
        );
    }
}

/// The **magic ring buffer** (§13's headline use of multi-offset aliasing), differentially on both
/// engines: map the region at two *adjacent* window offsets `[65536, 65536+g)` and
/// `[65536+g, 65536+2g)` (both aliasing region `[0, g)`), then issue a single 8-byte store at
/// `65536 + g - 4` — **straddling the seam**. Its low 4 bytes land at the region's *tail* (via
/// mapping 1) and its high 4 bytes wrap to the region's *head* (via mapping 2): a wrap-around write
/// as one contiguous access, the whole point of the layout. The guest then recombines the marker
/// from the *other* mapping's views — an i32 load at `65536` (the head, via mapping 1) and at
/// `65536 + 2g - 4` (the tail, via mapping 2) — and adds a round-trip check of the straddling load
/// itself; the result equals the marker **iff** the wrap is exact.
#[test]
fn ring_buffer_straddling_access_wraps_differential() {
    const RING_MARKER: i64 = 0x1122_3344_5566_7788;
    let src = format!(
        "memory 18\n\
         func (i32) -> (i64) {{\n\
         block 0 (v0: i32) {{\n\
         \x20 v1 = call.cap 4 3 () -> (i64) v0 ()\n\
         \x20 v2 = i64.const 0\n\
         \x20 v3 = i32.const 3\n\
         \x20 vg = i64.const 65536\n\
         \x20 vg1 = i64.add vg v1\n\
         \x20 v4 = call.cap 4 0 (i64, i64, i64, i32) -> (i64) v0 (vg, v2, v1, v3)\n\
         \x20 v5 = call.cap 4 0 (i64, i64, i64, i32) -> (i64) v0 (vg1, v2, v1, v3)\n\
         \x20 v6 = i64.const 4\n\
         \x20 v7 = i64.sub vg1 v6\n\
         \x20 v8 = i64.const {RING_MARKER}\n\
         \x20 i64.store v7 v8\n\
         \x20 v9 = i64.load v7\n\
         \x20 v10 = i32.load vg\n\
         \x20 v11 = i64.const 2\n\
         \x20 v12 = i64.mul v1 v11\n\
         \x20 v12b = i64.add vg v12\n\
         \x20 v13 = i64.sub v12b v6\n\
         \x20 v14 = i32.load v13\n\
         \x20 v15 = i64.extend_i32_u v10\n\
         \x20 v16 = i64.const 4294967296\n\
         \x20 v17 = i64.mul v15 v16\n\
         \x20 v18 = i64.extend_i32_u v14\n\
         \x20 v19 = i64.add v17 v18\n\
         \x20 v20 = i64.sub v9 v8\n\
         \x20 v21 = i64.add v19 v20\n\
         \x20 return v21\n\
           }}\n\
         }}\n"
    );
    let m = parse_module(&src).expect("parse");
    verify_module(&m).expect("verify");

    const WIN: u64 = 1 << 18;
    let h = handles::pack(0, 1) as i32 as i64;
    let run_one = |eng, mode| {
        let region = RuntimeSharedRegion::try_new_embedder(1 << 16, 1, MemSpaceId(1), false)
            .expect("region");
        let cfg = RunConfig {
            mode,
            initial_grants: vec![InitialGrant {
                name: "region".into(),
                kind: GrantKind::SharedRegion(region),
            }],
            ..RunConfig::default()
        };
        let out = run(eng, 0, &[h], cfg);
        let mem = out
            .memory
            .as_ref()
            .expect("memory")
            .read_vec(NULL_GUARD, WIN - NULL_GUARD)
            .expect("read window");
        (out.exit, mem)
    };

    let (bc, bmem) = run_one(
        compile_bytecode(&m).expect("bytecode"),
        RunMode::Cooperative,
    );
    let (jit, jmem) = run_one(compile_cranelift(&m).expect("cranelift"), RunMode::Parallel);

    assert_eq!(
        bc,
        ContextExit::Returned(vec![RING_MARKER]),
        "bytecode: the straddling store must wrap tail→head through the ring mappings"
    );
    assert_eq!(
        jit,
        ContextExit::Returned(vec![RING_MARKER]),
        "jit: the straddling store must wrap tail→head through the ring mappings"
    );
    assert_eq!(
        bmem, jmem,
        "bytecode/JIT windows diverge across the ring seam"
    );
}
