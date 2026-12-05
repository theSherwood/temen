//! Shared JIT code cache (`JitCodeCache`) and powerbox static-analysis helpers (`may_reach`,
//! `host_calls`, `drives_jit`, `hosts_fibers`, `units_make_fibers`, `serves`, `locked`, `trap_of`).
//!
//! Stage 3b-9 (`#3234`) retired the legacy `Tree` / `run_root` process-tree runner now that every
//! `Instance::run*` / `run_powerbox*` / POSIX process run executes natively on `temen-runtime`.

use std::collections::BTreeSet;
use std::sync::Arc;

use temen_interp::{Host, Trap};
use temen_ir::{cap_id, Inst, Module};
use temen_jit::TrapKind;

/// Whether a call handing the host's dispatch entry `(type_id, op)` ([`Inst::host_dispatch`]) can
/// reach an op `pred` names over `host`'s import bindings. A `call.cap` names its op; an import call
/// reaches its slot's binding — or anything, when `import.attach` may retarget the slot; a
/// dynamic-mode call's interface is interned at run time, so it may reach anything.
pub(crate) fn may_reach(
    type_id: u32,
    op: u32,
    host: &Host,
    pred: impl Fn(u32, u32) -> bool,
) -> bool {
    match type_id {
        temen_ir::CAP_IMPORT_TYPE_ID => {
            host.import_rebindable(op & 0xFFFF)
                || host.import_target(op).is_ok_and(|(t, o, _)| pred(t, o))
        }
        temen_ir::CAP_DYN_TYPE_ID => true,
        _ => pred(type_id, op),
    }
}

/// The distinct dispatch pairs ([`Inst::host_dispatch`]) of `m`'s calls out of the window — all a
/// powerbox's reading of the program looks at.
pub(crate) fn host_calls(m: &Module) -> BTreeSet<(u32, u32)> {
    m.funcs
        .iter()
        .flat_map(|f| f.blocks.iter().flat_map(|b| &b.insts))
        .filter_map(Inst::host_dispatch)
        .collect()
}

/// Whether a program making `calls` can drive the §22 `Jit` interface over `host`: define code of its
/// own at run time, into its own code arena — which then holds more than the code it shares.
pub(crate) fn drives_jit(calls: &BTreeSet<(u32, u32)>, host: &Host) -> bool {
    calls
        .iter()
        .any(|&(t, o)| may_reach(t, o, host, |t, _| t == cap_id::JIT))
}

/// #3080 — whether `m`'s compile under `host` hosts fibers (`CompiledModule::compile`'s
/// `hosts_fibers`): its host lets submitted units host them, and `m` can reach `Jit` to submit one.
pub(crate) fn hosts_fibers(m: &Module, host: &Host) -> bool {
    host.jit_hosts_fibers() && drives_jit(&host_calls(m), host)
}

/// #3080 (review H1) — whether a unit `m` submits under `host` may make fibers: `m` can reach `Jit`,
/// and its compile stands a fiber runtime up.
pub(crate) fn units_make_fibers(m: &Module, host: &Host) -> bool {
    hosts_fibers(m, host)
        || temen_ir::thaw::CodeFacts::of(m).uses_fibers() && drives_jit(&host_calls(m), host)
}

/// #2695 — whether a program making `calls` can serve its offers in a serve loop over `host`: reach
/// `svc.poll` or `svc.wait` ([`temen_ir::durable_abi::is_serve_op`]).
pub(crate) fn serves(calls: &BTreeSet<(u32, u32)>, host: &Host) -> bool {
    calls
        .iter()
        .any(|&(t, o)| may_reach(t, o, host, temen_ir::durable_abi::is_serve_op))
}

/// Compiled native code kept across runs (`RunConfig::jit_code`, `#2145`, `#2452`), backed by
/// `temen-runtime`'s [`temen_runtime::CodeCache`].
#[derive(Clone, Default)]
pub struct JitCodeCache {
    runtime: Arc<temen_runtime::CodeCache>,
}

impl JitCodeCache {
    /// A cache that keeps the code it compiles in the directory at `dir` too, made if it does not
    /// exist: a later process handed a cache over the same directory defines the code of the
    /// programs and children this one compiled, instead of compiling them (`#2452`).
    pub fn kept_in(dir: impl Into<std::path::PathBuf>) -> std::io::Result<JitCodeCache> {
        let dir = temen_jit::CodeDir::open(dir)?;
        Ok(JitCodeCache {
            runtime: Arc::new(temen_runtime::CodeCache::with_disk_dir(dir)),
        })
    }

    pub(crate) fn runtime_cache(&self) -> &Arc<temen_runtime::CodeCache> {
        &self.runtime
    }

    /// How many §14 children it holds a compile of.
    pub fn children_compiled(&self) -> usize {
        self.runtime.compiled()
    }

    /// How many programs it holds a compile of.
    pub fn compiled(&self) -> usize {
        self.runtime.compiled()
    }

    /// How many modules this cache replayed from its on-disk [`temen_jit::CodeDir`] without
    /// running Cranelift compilation.
    pub fn disk_replays(&self) -> u64 {
        self.runtime.disk_replays()
    }
}

impl std::fmt::Debug for JitCodeCache {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("JitCodeCache")
            .field("compiled", &self.compiled())
            .finish()
    }
}

/// Whether `m` needs the locked-powerbox JIT shape (uses fibers/threads, serves offers, or can
/// hand detached children a live offer back into the root's cell).
pub(crate) fn locked(m: &Module) -> bool {
    m.funcs.iter().any(|f| f.uses_fibers_or_threads())
        || crate::has_service_point(m)
        || (!m.impl_exports.is_empty() && crate::builds_detached_children(m))
}

/// The interpreters' [`Trap`] for a JIT trap kind: the same trap wire code (`#1735`).
pub(crate) fn trap_of(kind: TrapKind) -> Trap {
    Trap::from_code(kind.code()).expect("every trap kind is a trap")
}
