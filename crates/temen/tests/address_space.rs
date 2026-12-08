//! §14 `AddressSpace` capability (iface 3, ops `0..=4`), end-to-end through the real `call.cap`
//! dispatch on **both** engines (Bytecode and Cranelift). An `AddressSpace` is the memory half of
//! the `Instantiator`: a window range whose `map`/`unmap`/`protect` are confined to the host-granted
//! `[base, base + size)`. These tests pin two properties: the ops take effect (and agree
//! Bytecode↔Cranelift), an op reaching outside the granted sub-range is rejected (`-EINVAL`)
//! without touching a byte outside it, and unknown op numbers trap `CapFault`.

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

/// Parse+verify `src`, grant **both** Bytecode and Cranelift an identical `AddressSpace` over
/// `[base, base + size)`, run entry 0 with the granted handle as `v0` over a window seeded with
/// `init`, and return both exits and both `[NULL_GUARD, win)` snapshots.
fn both_range(
    src: &str,
    size_log2: u8,
    base: u64,
    size: u64,
    init: &[u8],
) -> (ContextExit, Vec<u8>, ContextExit, Vec<u8>) {
    let m = parse_module(src).expect("parse");
    verify_module(&m).expect("verify");
    let win = 1u64 << size_log2;
    let handle = handles::pack(0, 1) as i32 as i64;

    let make_cfg = |mode: RunMode| RunConfig {
        mode,
        init_mem: Some(init.to_vec()),
        initial_grants: vec![InitialGrant {
            name: "memory".into(),
            kind: GrantKind::AddressSpace { base, size },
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

/// Grant a host-attenuated 64 KiB `AddressSpace` at window offset 64 KiB, then unmap its first
/// 16 KiB (sub-range-relative `[0, 16 KiB)` → window `[64 KiB, 80 KiB)`). A 16 KiB span is a whole
/// multiple of every host page size (4 KiB / 16 KiB), so the unmap fully decommits it on either
/// engine. It must succeed (return 0) and zero exactly that span, leaving the rest as seeded — so
/// the base-shifted op took effect identically Bytecode↔JIT.
#[test]
fn host_subrange_unmap_takes_effect_and_matches() {
    let src = "\
memory 17
func (i32) -> (i64) {
block 0 (v0: i32) {
  v5 = i64.const 0
  v7 = i64.const 16384
  v6 = call.cap 3 1 (i64, i64) -> (i64) v0 (v5, v7)
  return v6
  }
}
";
    let init = seed_128k();
    let (bc, bmem, jo, jmem) = both_range(src, 17, 65536, 65536, &init);
    assert_eq!(
        bc,
        ContextExit::Returned(vec![0]),
        "bytecode: sub-range unmap should succeed"
    );
    assert_eq!(
        jo,
        ContextExit::Returned(vec![0]),
        "jit: sub-range unmap should succeed"
    );
    assert_eq!(
        bmem, jmem,
        "bytecode/JIT windows diverge after sub-range unmap"
    );

    let (base, span) = (64u64 << 10, 16u64 << 10);
    for addr in NULL_GUARD..(128u64 << 10) {
        let idx = (addr - NULL_GUARD) as usize;
        if (base..base + span).contains(&addr) {
            assert_eq!(bmem[idx], 0, "unmapped byte {addr} not zeroed");
        } else {
            assert_eq!(
                bmem[idx], init[addr as usize],
                "byte {addr} outside the unmap changed"
            );
        }
    }
}

/// Confinement of the *authority*: an `AddressSpace` bounded to `[0, 4 KiB)` cannot reach a window
/// page outside its range. `unmap(4096, 16384)` must be rejected `-EINVAL` and leave the window
/// *entirely* as seeded, even though those underlying window pages exist.
#[test]
fn op_outside_granted_subrange_is_rejected() {
    let src = "\
memory 17
func (i32) -> (i64) {
block 0 (v0: i32) {
  v5 = i64.const 4096
  v7 = i64.const 16384
  v6 = call.cap 3 1 (i64, i64) -> (i64) v0 (v5, v7)
  return v6
  }
}
";
    let init = seed_128k();
    let (bc, bmem, jo, jmem) = both_range(src, 17, 0, 4096, &init);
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
    assert_eq!(
        bmem,
        &init[NULL_GUARD as usize..],
        "a rejected op perturbed the window"
    );
}

/// `#3263`: `AddressSpace` is compacted to ops `0..=4` (`sub` retired). Calling op `5` returns
/// `-EINVAL` on both Bytecode and Cranelift.
#[test]
fn address_space_unknown_op_returns_einval() {
    let src = "\
memory 16
func (i32) -> (i64) {
block 0 (v0: i32) {
  v1 = i64.const 0
  v2 = call.cap 3 5 (i64) -> (i64) v0 (v1)
  return v2
  }
}
";
    let init = vec![0u8; 64 << 10];
    let (bc, _, jo, _) = both_range(src, 16, 0, 64 << 10, &init);
    assert_eq!(bc, ContextExit::Returned(vec![EINVAL]));
    assert_eq!(jo, ContextExit::Returned(vec![EINVAL]));
}

/// Audit #1 — a guest must not be able to crash the host by exhausting the handle table.
/// `Budget.split` mints a handle each call; this loops it 1,100 times (past `CAP` = 1,024). Once
/// the table fills, `split` must return **-EMFILE** (-24), and the run must complete normally on
/// **both** backends — in particular the JIT path routes `call.cap` through the `extern "C"` thunk,
/// where a panic would unwind across the FFI boundary and **abort the host process**.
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
  va = i64.const -1
  v8 = call.cap 10 0 (i64, i64, i64) -> (i32) v3 (va, va, va)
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
    let m = parse_module(src).expect("parse");
    verify_module(&m).expect("verify");
    let handle = handles::pack(0, 1) as i32 as i64;
    let make_cfg = |mode: RunMode| RunConfig {
        mode,
        initial_grants: vec![InitialGrant {
            name: "budget".into(),
            kind: GrantKind::BudgetLimits(temen_kernel::Limits::default()),
        }],
        ..RunConfig::default()
    };
    let bc = run(
        compile_bytecode(&m).expect("compile bytecode"),
        0,
        &[handle],
        make_cfg(RunMode::Cooperative),
    )
    .exit;
    let jo = run(
        compile_cranelift(&m).expect("compile cranelift"),
        0,
        &[handle],
        make_cfg(RunMode::Parallel),
    )
    .exit;
    assert_eq!(
        bc,
        ContextExit::Returned(vec![EMFILE]),
        "bytecode: an over-capacity mint must return -EMFILE"
    );
    assert_eq!(
        jo,
        ContextExit::Returned(vec![EMFILE]),
        "jit: an over-capacity mint must return -EMFILE"
    );
}
