//! W3 run-mode memory profiler (`temen_mem_profile*`, `INTERACTIVE_EMBEDDING.md` slice 4, `#3361`).
//!
//! Instruments a compute guest with `temen_opt::instrument::instrument_mem_hooks`, re-verifies,
//! runs on `Engine::Bytecode` feeding [`temen_dap::models::MemModel`], and stashes the stats JSON.

use std::sync::{Arc, Mutex};

use crate::{run_config, stash};

/// The stashed stats JSON of the most recent [`temen_mem_profile`] run.
static mut MEMPROF: (*mut u8, usize) = (core::ptr::null_mut(), 0);

/// Decode a `temen_opt::instrument::mem_hook_op` call into a [`temen_runtime::debug::MemEvent`].
fn decode_mem_event(op: u32, args: &[i64]) -> Option<temen_runtime::debug::MemEvent> {
    use temen_opt::instrument::mem_hook_op as k;
    use temen_runtime::debug::MemEvent as E;
    let a = |i: usize| args.get(i).copied().map(|v| v as u64);
    Some(match (op, args.len()) {
        (k::LOAD, 2) => E::Load {
            addr: a(0)?,
            width: args[1] as u8,
        },
        (k::STORE, 2) => E::Store {
            addr: a(0)?,
            width: args[1] as u8,
        },
        (k::ATOMIC_LOAD, 2) => E::AtomicLoad {
            addr: a(0)?,
            width: args[1] as u8,
        },
        (k::ATOMIC_STORE, 2) => E::AtomicStore {
            addr: a(0)?,
            width: args[1] as u8,
        },
        (k::ATOMIC_RMW, 2) => E::AtomicRmw {
            addr: a(0)?,
            width: args[1] as u8,
        },
        (k::ATOMIC_CMPXCHG, 2) => E::AtomicCmpxchg {
            addr: a(0)?,
            width: args[1] as u8,
        },
        (k::COPY, 3) => E::Copy {
            dst: a(0)?,
            src: a(1)?,
            len: a(2)?,
        },
        (k::FILL, 2) => E::Fill {
            dst: a(0)?,
            len: a(1)?,
        },
        _ => return None,
    })
}

/// Profile `[ptr, len)`'s module (function 0, deny-all plus the hook grant — a compute guest):
/// instrument with the W3 pass, re-verify (fail-closed), run on the bytecode engine feeding a
/// [`temen_dap::models::MemModel`] (geometry from the args; `0` = teaching default), and stash the
/// stats JSON for [`temen_mem_profile_stats_ptr`]. Returns `0` on a clean run, `1` on a guest trap,
/// `-1` undecodable, `-2` manifest-carrying, `-3` failed re-verification, `-4` outside bytecode.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn temen_mem_profile(
    ptr: *const u8,
    len: usize,
    l1_sets: u32,
    l1_ways: u32,
    l1_line: u32,
    l2_sets: u32,
    l2_ways: u32,
    l2_line: u32,
    page_size: u32,
) -> i32 {
    let put = |data: Vec<u8>| unsafe { stash(&mut *core::ptr::addr_of_mut!(MEMPROF), data) };
    // SAFETY: the host guarantees `[ptr, len)` is a live allocation it just filled.
    let bytes: &[u8] = unsafe { core::slice::from_raw_parts(ptr, len) };
    let Ok(m) = temen_encode::decode_module(bytes) else {
        put(Vec::new());
        return -1;
    };
    if !m.imports.is_empty() {
        put(Vec::new());
        return -2;
    }
    let handle = temen_ir::handles::pack(0, 1);
    let spec = temen_opt::instrument::MemHookSpec {
        type_id: temen_ir::cap_id::GUEST_IMPL_BASE,
        handle,
    };
    let (im, _stats) = temen_opt::instrument::instrument_mem_hooks(&m, spec);
    if let Err(e) = temen_verify::verify_module(&im) {
        put(format!("{e:?}").into_bytes());
        return -3;
    }
    let d = temen_dap::models::MemModelCfg::default();
    let dim = |v: u32, def: u64| if v == 0 { def } else { v as u64 };
    let cfg = temen_dap::models::MemModelCfg {
        l1: temen_dap::models::CacheCfg {
            sets: dim(l1_sets, d.l1.sets),
            ways: if l1_ways == 0 {
                d.l1.ways
            } else {
                l1_ways as usize
            },
            line: dim(l1_line, d.l1.line),
        },
        l2: temen_dap::models::CacheCfg {
            sets: dim(l2_sets, d.l2.sets),
            ways: if l2_ways == 0 {
                d.l2.ways
            } else {
                l2_ways as usize
            },
            line: dim(l2_line, d.l2.line),
        },
        page_size: dim(page_size, d.page_size),
    };
    let model = Arc::new(Mutex::new(temen_dap::models::MemModel::new(cfg)));
    model
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .set_snapshots(false);

    struct MemHookCap {
        model: Arc<Mutex<temen_dap::models::MemModel>>,
        clock: std::sync::atomic::AtomicU64,
    }
    impl temen_runtime::CapHandler for MemHookCap {
        fn call(
            &self,
            _domain: temen_kernel::DomainId,
            _ctx: temen_kernel::ContextId,
            _handle: i32,
            _type_id: u32,
            op: u32,
            args: &[i64],
            _mem: Option<&dyn temen_kernel::GuestMem>,
        ) -> temen_kernel::CapOutcome {
            if let Some(ev) = decode_mem_event(op, args) {
                let n = self
                    .clock
                    .fetch_add(1, std::sync::atomic::Ordering::Relaxed)
                    + 1;
                self.model
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .observe(n, 0, ev);
            }
            temen_kernel::CapOutcome::Ready(Vec::new())
        }
    }

    let Ok(eng) = temen_runtime::compile_bytecode(&im) else {
        put(Vec::new());
        return -4;
    };
    let mut run_cfg = temen_runtime::RunConfig {
        caps: Arc::new(MemHookCap {
            model: Arc::clone(&model),
            clock: std::sync::atomic::AtomicU64::new(0),
        }),
        initial_grants: vec![temen_runtime::InitialGrant {
            name: "mem_hook".to_string(),
            kind: temen_runtime::GrantKind::Host {
                type_id: temen_ir::cap_id::GUEST_IMPL_BASE,
                inner_handle: 0,
            },
        }],
        ..run_config(u64::MAX)
    };
    if let Some(mc) = im.memory {
        if let Some(declared) = 1u64.checked_shl(u32::from(mc.size_log2)) {
            run_cfg.limits.mem = run_cfg.limits.mem.max(declared);
        }
    }
    let out = temen_runtime::run(eng, 0, &[], run_cfg);
    let status = match out.exit {
        temen_kernel::ContextExit::Returned(_) => 0,
        temen_kernel::ContextExit::Trapped(_) | temen_kernel::ContextExit::Exited(_) => 1,
    };
    let json = model
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .stats_json()
        .to_string();
    put(json.into_bytes());
    status
}

/// Pointer / length of the most recent [`temen_mem_profile`] stats JSON.
#[no_mangle]
pub extern "C" fn temen_mem_profile_stats_ptr() -> *const u8 {
    unsafe { (*core::ptr::addr_of!(MEMPROF)).0 }
}

#[no_mangle]
pub extern "C" fn temen_mem_profile_stats_len() -> usize {
    unsafe { (*core::ptr::addr_of!(MEMPROF)).1 }
}
