//! **Memory-access instrumentation** (hooks): rewrite a module so that every guest linear-memory
//! access is announced to a host capability *before* it executes.
//!
//! The pass inserts, ahead of each memory op, a `call.cap` to an embedder-bound hook capability
//! carrying the event kind (the cap-call `op`) and the access coordinates (effective address +
//! width, or span operands for bulk ops). The engines are untouched: an instrumented module is an
//! ordinary module, so all three backends run it — and, by the §3 parity invariant, produce the
//! same event stream — with zero cost to modules that are not instrumented (they are byte-for-byte
//! unchanged and never see this pass).
//!
//! Like the rest of this crate, the pass is **untrusted for escape** (§2a/§20a): callers re-verify
//! the output (`temen_verify::verify_module`) before running it, so a bug here is a clean verify
//! error, never an escape.
//!
//! Event contract (the hook fires **pre-access, pre-confinement-check**, so the final event of a
//! faulting run is the *attempted* faulting access):
//! - scalar / v128 / atomic ops: `op = kind`, `args = [effective_addr, width]` — the effective
//!   address is the base operand plus the op's immediate offset (materialized as a wrapping i64
//!   add, matching both backends' address fold);
//! - `mem.copy` / `mem.move`: `op = COPY`, `args = [dst, src, len]` (one event per bulk op —
//!   consumers expand the span themselves);
//! - `mem.fill`: `op = FILL`, `args = [dst, len]`.
//!
//! Deliberately **not** hooked (runtime-internal or host-side accesses, not guest data ops):
//! futex `wait`/`notify` word touches, `setjmp`/`longjmp` jmp_buf traffic, `gc.roots` scans,
//! `self.resolve`/`label` name/label buffers, and host-side `GuestMem` access from other
//! capability handlers. Accesses removed by a frontend's SSA promotion never reach the IR, so no
//! hook design can see them; the trace is of the post-promotion module.
//!
//! Fuel note: the inserted instructions consume fuel like any others, so an instrumented module's
//! fuel consumption differs from the pristine module's. [`MemHookStats::inserted_insts`] lets an
//! embedder scale its fuel limit. `debug_info` is dropped (its `(func, block, inst)` positions
//! would be stale after insertion).

use alloc::boxed::Box;
use alloc::vec;
use alloc::vec::Vec;

use crate::{map_operands, map_term_operands};
use temen_ir::{BinOp, Func, FuncType, Inst, IntTy, Module, ValIdx, ValType};

/// The hook capability's event kinds — the `op` immediate of each inserted `call.cap`. An
/// embedder's handler dispatches on these (the first argument of the `HostProc` ABI).
pub mod mem_hook_op {
    /// `[addr, width]` — plain and v128 loads (v128 is width 16).
    pub const LOAD: u32 = 0;
    /// `[addr, width]` — plain and v128 stores.
    pub const STORE: u32 = 1;
    /// `[addr, width]`.
    pub const ATOMIC_LOAD: u32 = 2;
    /// `[addr, width]`.
    pub const ATOMIC_STORE: u32 = 3;
    /// `[addr, width]` — read-modify-write (one event, not a load + store pair).
    pub const ATOMIC_RMW: u32 = 4;
    /// `[addr, width]` — compare-exchange (one event; fires whether or not the swap happens).
    pub const ATOMIC_CMPXCHG: u32 = 5;
    /// `[dst, src, len]` — `mem.copy` and `mem.move`.
    pub const COPY: u32 = 6;
    /// `[dst, len]` — `mem.fill`.
    pub const FILL: u32 = 7;
}

/// Where the inserted `call.cap`s point: the hook capability's interface `type_id` (the embedder's
/// host-fn interface) and the concrete `handle` the host will have granted by the time the module
/// runs. The handle is baked as a constant, so the granting side must mint exactly this value
/// (grants are deterministic; temen-run grants the hook first on a fresh host and asserts).
#[derive(Clone, Copy, Debug)]
pub struct MemHookSpec {
    pub type_id: u32,
    pub handle: i32,
}

/// What the pass did — [`inserted_insts`](MemHookStats::inserted_insts) is the extra per-run op
/// count an embedder can use to scale fuel limits.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MemHookStats {
    /// Memory ops that got a hook call.
    pub hooked_ops: usize,
    /// Total instructions inserted (consts + address adds + call.cap calls).
    pub inserted_insts: usize,
}

/// Instrument every guest memory access of `m` with a pre-access `call.cap` to the hook capability
/// described by `spec`. Pure `Module -> Module`; the input is untouched. Callers must re-verify
/// the result before running it (fail-closed, like every pass in this crate).
pub fn instrument_mem_hooks(m: &Module, spec: MemHookSpec) -> (Module, MemHookStats) {
    let local = crate::block_local(m);
    let m: &Module = &local;
    let fn_results: Vec<usize> = m.funcs.iter().map(|f| f.results.len()).collect();
    let mut out = m.clone();
    // Positions key on (func, block, inst) — stale after insertion, so drop rather than mislead.
    out.debug_info = None;
    let mut stats = MemHookStats::default();
    // The inserted hook `call.cap`s need their signatures in the type section (FuncType interning,
    // #922); intern into a growing copy and write it back (appending never moves existing indices).
    let mut types = m.types.clone();
    for f in &mut out.funcs {
        instrument_func(f, &fn_results, &mut types, spec, &mut stats);
    }
    out.types = types;
    (out, stats)
}

/// Intern a signature into `types`, returning its index (dedup) — the instrumentation pass's
/// local mirror of the parser's `intern_func_type` (FuncType interning, #922).
fn intern_ft(types: &mut Vec<temen_ir::TypeEntry>, ft: temen_ir::FuncType) -> u32 {
    if let Some(i) = types
        .iter()
        .position(|t| matches!(t, temen_ir::TypeEntry::Func(g) if *g == ft))
    {
        return i as u32;
    }
    types.push(temen_ir::TypeEntry::Func(ft));
    (types.len() - 1) as u32
}

/// The hook event a memory op announces, with operands still as **old** (pre-renumbering)
/// block-local indices.
enum Ev {
    Access {
        kind: u32,
        addr: ValIdx,
        offset: u64,
        width: u32,
    },
    Copy {
        dst: ValIdx,
        src: ValIdx,
        len: ValIdx,
    },
    Fill {
        dst: ValIdx,
        len: ValIdx,
    },
}

fn int_width(ty: IntTy) -> u32 {
    match ty {
        IntTy::I32 => 4,
        IntTy::I64 => 8,
    }
}

/// Classify a memory op into its hook event, or `None` for every other instruction. Exhaustive on
/// the memory-op set on purpose — the excluded runtime-internal accesses are listed in the module
/// docs; a *new* guest data-memory op must be added here (see the `classification_is_exhaustive`
/// test, which cross-checks against [`Inst::effects`]).
fn mem_event_of(inst: &Inst) -> Option<Ev> {
    use mem_hook_op as k;
    Some(match *inst {
        Inst::Load {
            op, addr, offset, ..
        } => Ev::Access {
            kind: k::LOAD,
            addr,
            offset,
            width: op.info().2,
        },
        Inst::Store {
            op, addr, offset, ..
        } => Ev::Access {
            kind: k::STORE,
            addr,
            offset,
            width: op.info().2,
        },
        Inst::V128Load { addr, offset, .. } => Ev::Access {
            kind: k::LOAD,
            addr,
            offset,
            width: 16,
        },
        Inst::V128Store { addr, offset, .. } => Ev::Access {
            kind: k::STORE,
            addr,
            offset,
            width: 16,
        },
        Inst::AtomicLoad {
            ty, addr, offset, ..
        } => Ev::Access {
            kind: k::ATOMIC_LOAD,
            addr,
            offset,
            width: int_width(ty),
        },
        Inst::AtomicStore {
            ty, addr, offset, ..
        } => Ev::Access {
            kind: k::ATOMIC_STORE,
            addr,
            offset,
            width: int_width(ty),
        },
        Inst::AtomicRmw {
            ty, addr, offset, ..
        } => Ev::Access {
            kind: k::ATOMIC_RMW,
            addr,
            offset,
            width: int_width(ty),
        },
        Inst::AtomicCmpxchg {
            ty, addr, offset, ..
        } => Ev::Access {
            kind: k::ATOMIC_CMPXCHG,
            addr,
            offset,
            width: int_width(ty),
        },
        Inst::MemCopy { dst, src, len } | Inst::MemMove { dst, src, len } => {
            Ev::Copy { dst, src, len }
        }
        Inst::MemFill { dst, len, .. } => Ev::Fill { dst, len },
        _ => return None,
    })
}

fn instrument_func(
    f: &mut Func,
    fn_results: &[usize],
    types: &mut Vec<temen_ir::TypeEntry>,
    spec: MemHookSpec,
    stats: &mut MemHookStats,
) {
    for blk in &mut f.blocks {
        if !blk.insts.iter().any(|i| mem_event_of(i).is_some()) {
            continue;
        }
        // Rebuild the block with hook calls inserted. The wire form is block-local SSA (params
        // first, then one index per instruction result), so insertion shifts every later index:
        // `remap[old] = new` carries the fixup, applied through the exhaustive operand remapper.
        let params = blk.params.len() as u32;
        let old_insts = core::mem::take(&mut blk.insts);
        let mut insts: Vec<Inst> = Vec::with_capacity(old_insts.len());
        let mut remap: Vec<ValIdx> = (0..params).collect();
        let mut next: ValIdx = params;

        // Push a single-result instruction, returning its new value index.
        let push1 = |insts: &mut Vec<Inst>, next: &mut ValIdx, i: Inst| -> ValIdx {
            insts.push(i);
            let v = *next;
            *next += 1;
            v
        };

        for inst in old_insts {
            if let Some(ev) = mem_event_of(&inst) {
                let before = insts.len();
                let handle = push1(&mut insts, &mut next, Inst::ConstI32(spec.handle));
                let (op, args): (u32, Vec<ValIdx>) = match ev {
                    Ev::Access {
                        kind,
                        addr,
                        offset,
                        width,
                    } => {
                        // The effective address the access will attempt: base + immediate offset,
                        // as a wrapping i64 add (the same fold both backends confine).
                        let base = remap[addr as usize];
                        let eff = if offset == 0 {
                            base
                        } else {
                            let off = push1(&mut insts, &mut next, Inst::ConstI64(offset as i64));
                            push1(
                                &mut insts,
                                &mut next,
                                Inst::IntBin {
                                    ty: IntTy::I64,
                                    op: BinOp::Add,
                                    a: base,
                                    b: off,
                                },
                            )
                        };
                        let w = push1(&mut insts, &mut next, Inst::ConstI64(width as i64));
                        (kind, vec![eff, w])
                    }
                    Ev::Copy { dst, src, len } => (
                        mem_hook_op::COPY,
                        vec![
                            remap[dst as usize],
                            remap[src as usize],
                            remap[len as usize],
                        ],
                    ),
                    Ev::Fill { dst, len } => (
                        mem_hook_op::FILL,
                        vec![remap[dst as usize], remap[len as usize]],
                    ),
                };
                let sig = intern_ft(
                    types,
                    FuncType {
                        params: vec![ValType::I64; args.len()],
                        results: vec![],
                    },
                );
                insts.push(Inst::CapCall(Box::new(temen_ir::CapCall {
                    type_id: spec.type_id,
                    op,
                    sig,
                    handle,
                    args: args.into(),
                })));
                stats.hooked_ops += 1;
                stats.inserted_insts += insts.len() - before;
            }
            let n = inst.result_count(fn_results, types);
            let mut ni = inst;
            map_operands(&mut ni, &mut |v| remap[v as usize]);
            insts.push(ni);
            for _ in 0..n {
                remap.push(next);
                next += 1;
            }
        }
        map_term_operands(&mut blk.term, &mut |v| remap[v as usize]);
        blk.insts = insts;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use temen_ir::{Block, LoadOp, Memory, StoreOp, Terminator};

    // `handle` = what the first grant on a fresh `Host` mints (generation 1 << CAP_LOG2, slot 0).
    // Embedders discover it with a scratch grant rather than hard-coding; this pins the test's host
    // setup below.
    const SPEC: MemHookSpec = MemHookSpec {
        type_id: temen_ir::cap_id::GUEST_IMPL_BASE,
        handle: 1 << 10,
    };

    /// `func() -> i64 { store i64 7 at 16400+8; load i64 at 16400+8 }` — one store, one load, both
    /// with a non-zero immediate offset, plus a bulk fill; exercises renumbering across insertions.
    /// The base is one #1094 NULL guard up (`POWERBOX_NULL_GUARD + 16`) so the accesses land in
    /// mapped memory rather than the unconditionally-unmapped `[0, 16384)` guard.
    fn sample() -> Module {
        let insts = vec![
            Inst::ConstI64(16400), // v0 = POWERBOX_NULL_GUARD + 16
            Inst::ConstI64(7),     // v1
            Inst::Store {
                op: StoreOp::I64,
                addr: 0,
                value: 1,
                offset: 8,
            },
            Inst::ConstI32(0),  // v2
            Inst::ConstI64(32), // v3
            Inst::MemFill {
                dst: 0,
                val: 2,
                len: 3,
            },
            Inst::Load {
                op: LoadOp::I64,
                addr: 0,
                offset: 8,
            }, // v4
        ];
        Module {
            data_ptrs: Vec::new(),
            data_funcrefs: Vec::new(),
            data_funcref_slots: Vec::new(),
            tls: Vec::new(),
            types: vec![],
            funcs: vec![Func {
                params: vec![],
                results: vec![ValType::I64],
                blocks: vec![Block {
                    parent: 0,
                    captures: vec![],
                    params: vec![],
                    insts,
                    term: Terminator::Return(vec![4]),
                }],
            }],
            memory: Some(Memory {
                size_log2: 16,
                shadow: None,
            }),
            data: vec![],
            imports: vec![],
            exports: vec![],
            data_exports: vec![],
            impl_exports: vec![],
            debug_info: None,
        }
    }

    #[test]
    fn inserts_one_capcall_per_memory_op_and_reverifies() {
        let m = sample();
        temen_verify::verify_module(&m).expect("sample verifies");
        let (out, stats) = instrument_mem_hooks(&m, SPEC);
        assert_eq!(stats.hooked_ops, 3);
        let caps = out.funcs[0].blocks[0]
            .insts
            .iter()
            .filter(|i| matches!(i, Inst::CapCall(_)))
            .count();
        assert_eq!(caps, 3);
        temen_verify::verify_module(&out).expect("instrumented module re-verifies");
        // The original module is untouched (pure transform).
        assert_eq!(m, sample());
    }

    #[test]
    fn instrumented_module_computes_the_same_result_and_reports_the_accesses() {
        use std::sync::{Arc, Mutex};
        use temen_kernel::{CapOutcome, ContextExit, ContextId, DomainId, GuestMem, Limits};
        use temen_runtime::{
            compile_bytecode, run, CapHandler, CapRouter, GrantKind, InitialGrant, RunConfig,
            RunMode,
        };

        type HookEvents = Arc<Mutex<Vec<(u32, Vec<i64>)>>>;
        struct HookRecorder(HookEvents);
        impl CapHandler for HookRecorder {
            fn call(
                &self,
                _domain: DomainId,
                _ctx: ContextId,
                _handle: i32,
                _type_id: u32,
                op: u32,
                args: &[i64],
                _mem: Option<&dyn GuestMem>,
            ) -> CapOutcome {
                self.0.lock().unwrap().push((op, args.to_vec()));
                CapOutcome::Ready(Vec::new())
            }
        }

        let m = sample();
        let (out, _) = instrument_mem_hooks(&m, SPEC);
        temen_verify::verify_module(&out).expect("re-verify");

        // Reference run of the pristine module.
        let r0 = run(
            compile_bytecode(&m).expect("compile pristine"),
            0,
            &[],
            RunConfig {
                mode: RunMode::Cooperative,
                limits: Limits {
                    fuel: 1_000_000,
                    ..Limits::default()
                },
                ..RunConfig::default()
            },
        )
        .exit;

        // Instrumented run: grant the recording hook at slot 0 so its handle matches `SPEC.handle`.
        let events = Arc::new(Mutex::new(Vec::<(u32, Vec<i64>)>::new()));
        let handle = temen_ir::handles::pack(0, 1);
        assert_eq!(
            handle, SPEC.handle,
            "first grant on a fresh powerbox mints the baked handle"
        );
        let mut router = CapRouter::new();
        router.route_handle(
            temen_ir::cap_id::GUEST_IMPL_BASE,
            1,
            Arc::new(HookRecorder(Arc::clone(&events))),
        );
        let r = run(
            compile_bytecode(&out).expect("compile instrumented"),
            0,
            &[],
            RunConfig {
                mode: RunMode::Cooperative,
                limits: Limits {
                    fuel: 1_000_000,
                    ..Limits::default()
                },
                caps: Arc::new(router),
                initial_grants: vec![InitialGrant {
                    name: "hook".into(),
                    kind: GrantKind::Host {
                        type_id: temen_ir::cap_id::GUEST_IMPL_BASE,
                        inner_handle: 1,
                    },
                }],
                ..RunConfig::default()
            },
        )
        .exit;

        assert!(matches!(r0, ContextExit::Returned(_)));
        assert_eq!(
            r0, r,
            "instrumentation must not perturb the guest-visible result"
        );
        let got = events.lock().unwrap().clone();
        assert_eq!(
            got,
            vec![
                (mem_hook_op::STORE, vec![16408, 8]),
                (mem_hook_op::FILL, vec![16400, 32]),
                (mem_hook_op::LOAD, vec![16408, 8]),
            ]
        );
    }

    /// Every instruction [`Inst::effects`] classifies as touching guest memory is either hooked by
    /// [`mem_event_of`] or on the documented exclusion list — so a future guest data-memory op
    /// can't silently go untraced.
    #[test]
    fn classification_is_exhaustive() {
        let excluded = |i: &Inst| {
            matches!(
                i,
                // Runtime-internal / control accesses, not guest data ops (module docs).
                Inst::MemoryWait { .. }
                    | Inst::MemoryNotify { .. }
                    | Inst::SetJmp { .. }
                    | Inst::LongJmp { .. }
                    // Calls clobber conservatively; the callee's own ops carry the hooks.
                    // (`self.resolve`/`label` are now `call.cap CAP_SELF`, covered by `CapCall`.)
                    | Inst::Call { .. }
                    | Inst::CallIndirect(_)
                    | Inst::CallImport(_)
                    | Inst::CapCall(_)
                    // Stack switches clobber conservatively, like calls.
                    | Inst::ContResume { .. }
                    | Inst::Suspend { .. }
                    | Inst::ThreadSpawn { .. }
                    | Inst::ThreadJoin { .. }
            )
        };
        // A representative of every memory-effect instruction; `effects()` is the oracle.
        for inst in representative_insts() {
            let fx = inst.effects();
            if (fx.reads_mem || fx.writes_mem) && !excluded(&inst) {
                assert!(
                    mem_event_of(&inst).is_some(),
                    "memory-effect inst not hooked and not excluded: {inst:?}"
                );
            }
        }
    }

    /// One value of each `Inst` variant that reads or writes guest memory per [`Inst::effects`]
    /// (plus the excluded ones), so `classification_is_exhaustive` exercises the full set.
    fn representative_insts() -> Vec<Inst> {
        use temen_ir::AtomicRmwOp;
        vec![
            Inst::Load {
                op: LoadOp::I32,
                addr: 0,
                offset: 0,
            },
            Inst::Store {
                op: StoreOp::I32,
                addr: 0,
                value: 1,
                offset: 0,
            },
            Inst::V128Load { addr: 0, offset: 0 },
            Inst::V128Store {
                addr: 0,
                value: 1,
                offset: 0,
            },
            Inst::MemCopy {
                dst: 0,
                src: 1,
                len: 2,
            },
            Inst::MemMove {
                dst: 0,
                src: 1,
                len: 2,
            },
            Inst::MemFill {
                dst: 0,
                val: 1,
                len: 2,
            },
            Inst::AtomicLoad {
                ty: IntTy::I32,
                addr: 0,
                offset: 0,
            },
            Inst::AtomicStore {
                ty: IntTy::I32,
                addr: 0,
                value: 1,
                offset: 0,
            },
            Inst::AtomicRmw {
                ty: IntTy::I32,
                op: AtomicRmwOp::Add,
                addr: 0,
                value: 1,
                offset: 0,
            },
            Inst::AtomicCmpxchg {
                ty: IntTy::I32,
                addr: 0,
                expected: 1,
                replacement: 2,
                offset: 0,
            },
            Inst::MemoryWait {
                ty: IntTy::I32,
                addr: 0,
                expected: 1,
                timeout: 2,
            },
            Inst::MemoryNotify { addr: 0, count: 1 },
            Inst::SetJmp { buf: 0 },
            Inst::LongJmp { buf: 0, val: 1 },
            // `self.resolve`/`label` (guest-memory-touching reflection) are now `call.cap
            // CAP_SELF` — represented by the generic `CapCall` in the excluded list.
            Inst::CapCall(Box::new(temen_ir::CapCall {
                type_id: temen_ir::CAP_SELF_TYPE_ID,
                op: 2,
                sig: 0, // #922: only `effects()` classification is tested here, sig is never resolved
                handle: 0,
                args: vec![1, 2].into(),
            })),
        ]
    }
}
