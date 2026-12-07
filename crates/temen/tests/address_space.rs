//! §14 `AddressSpace` capability + **attenuation** (iface 5), end-to-end through the real
//! `call.cap` dispatch on **both** engines (Bytecode and Cranelift). An `AddressSpace` is the
//! memory half of the `Instantiator`: a power-of-two window sub-range whose `map`/`unmap`/`protect`
//! are confined to it, and whose `sub` op mints a *further-attenuated* child range (a parent can only
//! sub-allocate what it holds). These tests pin two properties: the attenuated ops take effect (and
//! agree Bytecode↔Cranelift) *and* an op reaching outside the holder's sub-range is rejected
//! (`-EINVAL`) without touching a byte the holder doesn't own — confinement of the authority, not
//! just of the access.

use temen_ir::errno::{EINVAL, EMFILE};
use temen_ir::handles;
use temen_kernel::ContextExit;
use temen_runtime::{
    compile_bytecode, compile_cranelift, run, GrantKind, InitialGrant, RunConfig, RunMode,
};
use temen_text::parse_module;
use temen_verify::verify_module;

const NULL_GUARD: u64 = temen_ir::POWERBOX_NULL_GUARD;

fn snapshot_window(mem: &dyn temen_runtime::GuestMem, start: u64, end: u64) -> Vec<u8> {
    let page = mem.page_size().max(4096);
    let mut out = vec![0u8; (end - start) as usize];
    let mut off = start;
    while off < end {
        let len = page.min(end - off);
        if let Ok(chunk) = mem.read_vec(off, len) {
            let dst = (off - start) as usize;
            out[dst..dst + chunk.len()].copy_from_slice(&chunk);
        }
        off += len;
    }
    out
}

/// Parse+verify `src`, grant **both** Bytecode and Cranelift an identical root `AddressSpace` over
/// `[0, 1<<size_log2)`, run entry 0 with the granted handle as `v0` over a window seeded with
/// `init`, and return both exits and both `[NULL_GUARD, win)` snapshots.
fn both(src: &str, size_log2: u8, init: &[u8]) -> (ContextExit, Vec<u8>, ContextExit, Vec<u8>) {
    let m = parse_module(src).expect("parse");
    verify_module(&m).expect("verify");
    let win = 1u64 << size_log2;
    let handle = handles::pack(0, 1) as i32 as i64;

    let make_cfg = |mode: RunMode| RunConfig {
        mode,
        init_mem: Some(init.to_vec()),
        initial_grants: vec![InitialGrant {
            name: "memory".into(),
            kind: GrantKind::AddressSpace { base: 0, size: win },
        }],
        ..RunConfig::default()
    };

    let bc_out = run(
        compile_bytecode(&m).expect("compile bytecode"),
        0,
        &[handle],
        make_cfg(RunMode::Cooperative),
    );
    let bc_mem = snapshot_window(
        bc_out.memory.as_deref().expect("bytecode memory"),
        NULL_GUARD,
        win,
    );

    let jit_out = run(
        compile_cranelift(&m).expect("compile cranelift"),
        0,
        &[handle],
        make_cfg(RunMode::Parallel),
    );
    let jit_mem = snapshot_window(
        jit_out.memory.as_deref().expect("cranelift memory"),
        NULL_GUARD,
        win,
    );

    (bc_out.exit, bc_mem, jit_out.exit, jit_mem)
}

/// A 128 KiB window with a non-zero seed so an `unmap` (which makes a page read back as zero) is
/// observable against the seed, and an *escaped* effect would perturb a byte the seed pins.
fn seed_128k() -> Vec<u8> {
    (0..(128u64 << 10))
        .map(|i| (i as u8).wrapping_mul(31) ^ 0xa5)
        .collect()
}

/// Attenuate the root `AddressSpace` to a 64 KiB child at window offset 64 KiB, then through the
/// **child** unmap its first 16 KiB (child-relative `[0, 16 KiB)` → window `[64 KiB, 80 KiB)`). A
/// 16 KiB span is a whole multiple of every host page size (4 KiB / 16 KiB), so the unmap fully
/// decommits it on either engine. It must succeed (return 0) and zero exactly that span, leaving
/// the rest as seeded — so the attenuated, base-shifted op took effect identically Bytecode↔JIT.
#[test]
fn attenuated_unmap_takes_effect_and_matches() {
    let src = "\
memory 17
func (i32) -> (i64) {
block 0 (v0: i32) {
  v2 = i64.const 65536
  v3 = i64.const 16
  v4 = call.cap 5 4 (i64, i64) -> (i32) v0 (v2, v3)
  v5 = i64.const 0
  v7 = i64.const 16384
  v6 = call.cap 5 1 (i64, i64) -> (i64) v4 (v5, v7)
  return v6
  }
}
";
    let init = seed_128k();
    let (bc, bmem, jo, jmem) = both(src, 17, &init);
    assert_eq!(
        bc,
        ContextExit::Returned(vec![0]),
        "bytecode: attenuated unmap should succeed"
    );
    assert_eq!(
        jo,
        ContextExit::Returned(vec![0]),
        "jit: attenuated unmap should succeed"
    );
    assert_eq!(
        bmem, jmem,
        "bytecode/JIT windows diverge after attenuated unmap"
    );

    let (base, span) = (64u64 << 10, 16u64 << 10);
    for addr in NULL_GUARD..(128u64 << 10) {
        let idx = (addr - NULL_GUARD) as usize;
        if (base..base + span).contains(&addr) {
            assert_eq!(bmem[idx], 0, "child's unmapped byte {addr} not zeroed");
        } else {
            assert_eq!(
                bmem[idx], init[addr as usize],
                "byte {addr} outside the unmap changed"
            );
        }
    }
}

/// Confinement of the *authority*: a child attenuated to the low 4 KiB cannot reach a window page
/// outside its sub-range. Through that child, `unmap(4096, 16384)` (child-relative — starting just
/// past its 4 KiB range) must be rejected `-EINVAL` and leave the window *entirely* as seeded, even
/// though those underlying window pages exist and the root holder could have unmapped them.
#[test]
fn attenuated_op_outside_subrange_is_rejected() {
    let src = "\
memory 17
func (i32) -> (i64) {
block 0 (v0: i32) {
  v2 = i64.const 0
  v3 = i64.const 12
  v4 = call.cap 5 4 (i64, i64) -> (i32) v0 (v2, v3)
  v5 = i64.const 4096
  v7 = i64.const 16384
  v6 = call.cap 5 1 (i64, i64) -> (i64) v4 (v5, v7)
  return v6
  }
}
";
    let init = seed_128k();
    let (bc, bmem, jo, jmem) = both(src, 17, &init);
    assert_eq!(
        bc,
        ContextExit::Returned(vec![EINVAL]),
        "bytecode: out-of-subrange unmap must be -EINVAL"
    );
    assert_eq!(
        jo,
        ContextExit::Returned(vec![EINVAL]),
        "jit: out-of-subrange unmap must be -EINVAL"
    );
    assert_eq!(bmem, jmem, "bytecode/JIT windows diverge");
    // A rejected op touches nothing — the whole guarded window stays exactly as seeded.
    assert_eq!(
        bmem,
        &init[NULL_GUARD as usize..],
        "a rejected attenuated op perturbed the window"
    );
}

/// Attenuation is itself confined: `sub` only carves a power-of-two-aligned sub-range that lies
/// **within** the holder's range. A child over a 4 KiB range cannot mint a grandchild that is
/// larger than it, unaligned, or spilling past its end — each is `-EINVAL`.
#[test]
fn sub_rejects_ranges_outside_the_holder() {
    let src = "\
memory 16
func (i32) -> (i64, i64, i64, i64, i64, i64, i64) {
block 0 (v0: i32) {
  c4k = i64.const 4096
  l12 = i64.const 12
  child = call.cap 5 4 (i64, i64) -> (i32) v0 (c4k, l12)
  r0 = i64.extend_i32_s child

  z = i64.const 0
  l17 = i64.const 17
  e1 = call.cap 5 4 (i64, i64) -> (i32) v0 (z, l17)
  r1 = i64.extend_i32_s e1

  one = i64.const 1
  e2 = call.cap 5 4 (i64, i64) -> (i32) v0 (one, l12)
  r2 = i64.extend_i32_s e2

  c32k = i64.const 32768
  l16 = i64.const 16
  e3 = call.cap 5 4 (i64, i64) -> (i32) v0 (c32k, l16)
  r3 = i64.extend_i32_s e3

  l64 = i64.const 64
  e4 = call.cap 5 4 (i64, i64) -> (i32) v0 (z, l64)
  r4 = i64.extend_i32_s e4

  e5 = call.cap 5 4 (i64, i64) -> (i32) child (z, l16)
  r5 = i64.extend_i32_s e5

  l11 = i64.const 11
  gc = call.cap 5 4 (i64, i64) -> (i32) child (z, l11)
  r6 = i64.extend_i32_s gc

  return r0, r1, r2, r3, r4, r5, r6
  }
}
";
    let init = vec![0u8; 64 << 10];
    let (bc, _bmem, jo, _jmem) = both(src, 16, &init);
    assert_eq!(bc, jo, "bytecode and cranelift must agree");
    let ContextExit::Returned(vals) = bc else {
        panic!("expected return, got {bc:?}");
    };
    let root = handles::pack(0, 1) as i32 as i64;
    assert!(
        vals[0] >= 0 && vals[0] != root,
        "legal sub should mint a fresh child handle: {}",
        vals[0]
    );
    assert_eq!(vals[1], EINVAL, "child larger than holder");
    assert_eq!(vals[2], EINVAL, "unaligned child offset");
    assert_eq!(vals[3], EINVAL, "child spills past holder end");
    assert_eq!(vals[4], EINVAL, "out-of-range size_log2");
    assert_eq!(vals[5], EINVAL, "grandchild can't exceed its parent");
    assert!(
        vals[6] >= 0,
        "a 2 KiB grandchild within the child is fine: {}",
        vals[6]
    );
}

/// Audit #1 — a guest must not be able to crash the host by exhausting the handle table.
/// `AddressSpace.sub` mints a handle each call; this loops it 1,100 times (past `CAP` = 1,024). Once the
/// table fills, `sub` must return **-EMFILE** (-24), and the run must complete normally on **both**
/// backends — in particular the JIT path routes `call.cap` through the `extern "C"` thunk, where a
/// panic would unwind across the FFI boundary and **abort the host process**. Reaching `block2`
/// with -24 proves the table-full path is a clean errno, not a crash.
#[test]
fn minting_past_table_capacity_returns_emfile_not_panic() {
    let src = "\
memory 17
func (i32) -> (i64) {
block 0 (v0: i32) {
  v1 = i64.const 1100
  v2 = i64.const 0
  br 1(v0, v1, v2)
}
block 1 (v3: i32, v4: i64, v5: i64) {
  v6 = i64.const 0
  v7 = i64.const 12
  v8 = call.cap 5 4 (i64, i64) -> (i32) v3 (v6, v7)
  v9 = i64.extend_i32_s v8
  v10 = i64.const -1
  v11 = i64.add v4 v10
  v12 = i64.const 0
  v13 = i64.gt_s v11 v12
  br_if v13 1(v3, v11, v9) 2(v9)
}
block 2 (v14: i64) {
  return v14
  }
}
";
    let (bc, _bmem, jo, _jmem) = both(src, 17, &seed_128k());
    assert_eq!(
        bc,
        ContextExit::Returned(vec![EMFILE]),
        "bytecode: an over-capacity mint must return -EMFILE"
    );
    assert_eq!(
        jo,
        ContextExit::Returned(vec![EMFILE]),
        "jit: an over-capacity mint must return -EMFILE (not abort across the cap thunk)"
    );
}
