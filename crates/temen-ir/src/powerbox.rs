//! Powerbox ABI constants, reservation policy, spawn record layout, and entry synthesis (`#3490`).
//!
//! Re-exported at the crate root so callers continue to use `temen_ir::*`.

use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec;
use alloc::vec::Vec;

use crate::{
    data_funcref_targets, errno, offset_func_indices, ConvOp, Data, Export, Func, FuncIdx,
    FuncType, Import, ImportMode, ImportShape, Inst, LinkUnit, Memory, Module, StoreOp, Terminator,
    TypeEntry, ValIdx, ValType, HEAP_BASE_SYM,
};

/// Sentinel handle in a §14 spawn grant record (`VM_EMPTY`, #2219) that intentionally leaves an
/// import (or trailing-`*` prefix) unbound: satisfies strict manifest binding while leaving the
/// slot empty so calling it traps `CapFault`.
pub const GRANT_EMPTY: u32 = 0xC000_0000;

/// The **op-17 spawn config record** (CONSOLIDATION.md §3/§3c/§3d): the little-endian layout every
/// `instantiate_rec` driver decodes — the tree-walker's op-17 arm, the bytecode tier's
/// `Op::InstantiateRec`, and the Cranelift `instantiate_rec` thunk. One record subsumes every §14
/// spawn shape as data. Hoisted here (temen-ir is the common dependency of all three) so the byte
/// layout has **one** definition instead of three hand-decoded copies (#911). Only the *field
/// extraction* is shared: each tier keeps its own pager / budget / grant handling and error order.
///
/// The record is the one spawn form (INVARIANTS #13). It carries no version word: the layout
/// changes only with every producer, in one change (#2091). A child runs a module the spawner holds,
/// from its function 0, the module's child bootstrap (#2219).
///
/// | off | field | |
/// |---|---|---|
/// | 0 | `u32` size_log2 | the child's own window |
/// | 4 | `u32` pager | impl export / `u32::MAX` |
/// | 8 | `i32` module | the `Module` handle the child runs |
/// | 12 | `i32` budget | `Budget` handle whose `mem` the window spends |
/// | 16, 24 | `u64` grants ptr, count | named-grant list |
/// | 32, 40 | `u64` args ptr, len | spawn-time args payload (len 0 = none) |
/// | 48 | `i32` region | pre-mapped `SharedRegion` (−1 = none) |
/// | 52 | `u32` | padding, must be 0 |
/// | 56 | `u64` child_off | where the region maps in the child |
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct SpawnRec {
    /// Window size as a power-of-two shift count; the driver validates it against `0..64` (offset 0).
    pub size_log2: i64,
    /// Pager impl-export index, or `u32::MAX` for none (offset 4).
    pub pager: u32,
    /// The `Module` handle the child runs ([`Self::MODULE_AT`]).
    pub modh: i32,
    /// `Budget` handle, or `0` for none ([`Self::BUDGET_AT`]).
    pub budget: i32,
    /// Named-grant list pointer (offset 16).
    pub grants_ptr: u64,
    /// Named-grant list count (offset 24).
    pub grants_n: u64,
    /// The spawn-time args payload `(ptr, len)` (offsets 32, 40).
    pub args: (u64, u64),
    /// The pre-mapped region handle ([`Self::REGION_AT`]), `-1` for none.
    pub region: i32,
    /// The region's offset in the child's window (offset 56).
    pub child_off: u64,
}

/// #744 — a grant record's `handle` naming the spawner's **own** impl-export `i` as a live offer
/// served by the spawner's serve loop: `GRANT_SERVE_LIVE_TAG | i`. Part of the record ABI a guest
/// writes, so it lives beside [`SpawnRec`]; `temen_interp::GRANT_SERVE_LIVE_TAG` documents how each
/// engine honors it.
pub const GRANT_SERVE_LIVE_TAG: u32 = 0x8000_0000;

/// The byte length of a [`SpawnRec`].
pub const SPAWN_REC_LEN: usize = 64;

impl SpawnRec {
    /// Where the `module` handle sits in the record. A spawner learns its handles at run time, so
    /// it lays the rest of the record as data and stores these three fields before the spawn.
    pub const MODULE_AT: u64 = 8;
    /// Where the `budget` handle sits in the record.
    pub const BUDGET_AT: u64 = 12;
    /// Where the pre-mapped `region` handle sits in the record.
    pub const REGION_AT: u64 = 48;

    /// Decode a record of exactly [`SPAWN_REC_LEN`] bytes. `None` on any other length or a nonzero
    /// padding word (offset 52) — every driver fails that closed. Pure layout decode: no
    /// handle/window/geometry validation, all of which stays tier-local.
    pub fn parse(rec: &[u8]) -> Option<SpawnRec> {
        if rec.len() != SPAWN_REC_LEN {
            return None;
        }
        let u32_at = |o: usize| u32::from_le_bytes([rec[o], rec[o + 1], rec[o + 2], rec[o + 3]]);
        let u64_at = |o: usize| u64::from_le_bytes(rec[o..o + 8].try_into().unwrap());
        if u32_at(52) != 0 {
            return None;
        }
        Some(SpawnRec {
            size_log2: u32_at(0) as i64,
            pager: u32_at(4),
            modh: u32_at(8) as i32,
            budget: u32_at(12) as i32,
            grants_ptr: u64_at(16),
            grants_n: u64_at(24),
            args: (u64_at(32), u64_at(40)),
            region: u32_at(48) as i32,
            child_off: u64_at(56),
        })
    }

    /// The record's [`SPAWN_REC_LEN`] bytes, the inverse of [`Self::parse`].
    pub fn encode(&self) -> Vec<u8> {
        let mut b = Vec::with_capacity(SPAWN_REC_LEN);
        b.extend_from_slice(&(self.size_log2 as u32).to_le_bytes());
        b.extend_from_slice(&self.pager.to_le_bytes());
        b.extend_from_slice(&self.modh.to_le_bytes());
        b.extend_from_slice(&self.budget.to_le_bytes());
        b.extend_from_slice(&self.grants_ptr.to_le_bytes());
        b.extend_from_slice(&self.grants_n.to_le_bytes());
        b.extend_from_slice(&self.args.0.to_le_bytes());
        b.extend_from_slice(&self.args.1.to_le_bytes());
        b.extend_from_slice(&self.region.to_le_bytes());
        b.extend_from_slice(&0u32.to_le_bytes());
        b.extend_from_slice(&self.child_off.to_le_bytes());
        b
    }
}

/// A record with every field at its "none" value: the module's declared window (`size_log2` 0),
/// no pager, no module (`0` names none, so a spawner sets `modh`), no budget, no grants, no args,
/// no region. Producers set the fields they use.
impl Default for SpawnRec {
    fn default() -> SpawnRec {
        SpawnRec {
            size_log2: 0,
            pager: u32::MAX,
            modh: 0,
            budget: 0,
            grants_ptr: 0,
            grants_n: 0,
            args: (0, 0),
            region: -1,
            child_off: 0,
        }
    }
}

/// The reference host's **default reservation policy** (§4): the size (`log2`) of the reserved
/// virtual range a window's `mapped` bytes live inside, 128 GiB, unless the embedder chooses
/// smaller windows for its process ([`set_default_reserved_log2`]). It is *policy*, not verified
/// semantics — every engine reads the one [`default_reserved_log2`] so they stay in differential
/// lockstep, and the masking unit (`temen-mask`) never hard-codes a reservation. The reserved range
/// is `PROT_NONE` + lazily paged, so a large value costs virtual address space, not committed
/// memory, but every window spends it: the process's pool of it (`temen_interp::reserved_pool`,
/// half the host's address space) holds 512 windows of this size on a 47-bit host (#2305). A guest
/// maps nothing past it.
pub const DEFAULT_RESERVED_LOG2: u8 = 37;

/// #2517 — the log2 of the mask domain each window of this process reserves when what builds it
/// names none: the root of every entry point that takes no reservation, and every detached child,
/// on every engine (raised to the window's size, [`window_reserved_log2`]). The embedder's choice
/// ([`set_default_reserved_log2`]), else [`DEFAULT_RESERVED_LOG2`]. The first read fixes it, so
/// every window and every charge to the process's pool of address space sees one value.
pub fn default_reserved_log2() -> u8 {
    use core::sync::atomic::Ordering::Relaxed;
    match CHOSEN_RESERVED_LOG2.load(Relaxed) {
        UNCHOSEN => match CHOSEN_RESERVED_LOG2.compare_exchange(
            UNCHOSEN,
            DEFAULT_RESERVED_LOG2,
            Relaxed,
            Relaxed,
        ) {
            Ok(_) => DEFAULT_RESERVED_LOG2,
            Err(chosen) => chosen,
        },
        chosen => chosen,
    }
}

/// #2517 — choose [`default_reserved_log2`] for a host with less address space than the default
/// spends: a 39-bit phone's pool of it holds two windows of 128 GiB, and 64 of 4 GiB (`32`). It only
/// lowers the default, and only before anything has read it: `false`, changing nothing, otherwise.
#[must_use]
pub fn set_default_reserved_log2(log2: u8) -> bool {
    use core::sync::atomic::Ordering::Relaxed;
    log2 <= DEFAULT_RESERVED_LOG2
        && CHOSEN_RESERVED_LOG2
            .compare_exchange(UNCHOSEN, log2, Relaxed, Relaxed)
            .is_ok()
}

/// #2517 — the log2 of the mask domain a window of `1 << mapped_log2` bytes reserves when what
/// builds it names none: [`default_reserved_log2`], raised to the window as every engine raises it.
pub fn window_reserved_log2(mapped_log2: u8) -> u8 {
    default_reserved_log2().max(mapped_log2)
}

/// No choice read or made yet: larger than any reservation's log2.
const UNCHOSEN: u8 = u8::MAX;
static CHOSEN_RESERVED_LOG2: core::sync::atomic::AtomicU8 =
    core::sync::atomic::AtomicU8::new(UNCHOSEN);

/// The §3e powerbox **args-buffer** window offset: where a host seeds the program-arguments blob so
/// the frontend's `_start` can hand `argc`/`argv` to a C `main(int, char**)`. This is the
/// "borrowed buffer at a known window offset" of DESIGN §3e / D44, realized as a *fixed* offset (not
/// an extra entry parameter) so the powerbox entry signature stays the language-neutral handle
/// vector — the C-specific `argv[]` marshalling lives entirely in the on-ramp's `_start`.
///
/// Layout at `[POWERBOX_ARGS_BASE, POWERBOX_ARGS_END)`:
/// `{ argc: u32-LE, envc: u32-LE }` then `argc` + `envc` NUL-terminated UTF-8 strings, packed
/// (the argv strings first, then the envp strings). A guest that never reads it (e.g. `main(void)`)
/// is unaffected. The region sits below the frontend's globals base, so it never overlaps a data
/// segment; a host must reject a blob that would reach `POWERBOX_ARGS_END`.
pub const POWERBOX_ARGS_BASE: u64 = 128;
/// The end of the powerbox args-buffer region (exclusive) — the frontend's globals/data-stack base
/// for a powerbox program (`temen-llvm`'s `STACK_PAGE`). The args blob must fit in
/// `[POWERBOX_ARGS_BASE, POWERBOX_ARGS_END)` so it never collides with a data segment.
pub const POWERBOX_ARGS_END: u64 = 16384;

/// The canonical **names** of the fixed §3e powerbox capabilities, in `VM_CAP_*` / grant order (the
/// same order/names `temen_run` grants + registers). A powerbox guest's manifest imports resolve
/// against this vocabulary (and `self.resolve` re-finds them by name); `[..n]` is the prefix a
/// program granted `n` capabilities uses. (`"stderr"` is appended last — a second write-only
/// `Stream`, distinct from `"stdout"` so `eprintln!`/fd 2 capture separately; grant order keeps the
/// earlier indices stable.) (`"blocking"` left this vocabulary with CONSOLIDATION §5a
/// — the mock `Blocking` cap is test-only wiring now; a test harness that grants it registers the
/// name itself, and an unregistered resolve fails closed. `"ioring"` left with the §12
/// parking-on-blocking re-measure, 2026-08-07 — blocking host calls park instead; the retired
/// ring's iface id 9 stays reserved.)
pub const POWERBOX_CAP_NAMES: [&str; 7] = [
    "stdout",
    "stdin",
    "exit",
    "memory",
    "addrspace",
    "jit",
    "stderr",
];
/// The guest heap's bump-pointer word (`i64`) at window offset 32 (page 0 is reserved scratch).
/// Seeded by a frontend's `_start` (to the window's mapped boundary) when the program allocates.
pub const POWERBOX_HEAP_BRK: u64 = 32;
/// The guest heap's committed-boundary word (`i64`), just above [`POWERBOX_HEAP_BRK`]. The allocator
/// `Memory.map`-commits upward from here into the reserved tail (§1a sparse address space).
pub const POWERBOX_HEAP_TOP: u64 = 40;
/// An **empty, NUL-terminated `argv`** (one null word) at window offset 48, and its `envp` twin at
/// 56. A C `main(argc, argv, envp)` is never handed a *null* `argv`/`envp` — it is handed a pointer
/// to an array whose first entry is NULL. A frontend's `_start` that has no arguments to pass must
/// therefore point them here, not at 0: a runtime that walks `envp` until it sees NULL (nim's
/// `getEnvVarsC`, and every C `environ` scan) dereferences the pointer before it can discover there
/// is nothing there, and a null one faults against the #1094 NULL guard (#1422).
///
/// Both sit in page 0's reserved scratch, in the gap between the heap-state words above and the
/// args buffer at [`POWERBOX_ARGS_BASE`], so they collide with neither (`page0_words_are_disjoint`
/// pins it).
pub const POWERBOX_EMPTY_ARGV: u64 = 48;
/// The `envp` twin of [`POWERBOX_EMPTY_ARGV`]; see it for why an empty vector is a pointer to NULL
/// rather than NULL itself.
pub const POWERBOX_EMPTY_ENVP: u64 = 56;
/// The powerbox globals / data-stack base (= [`POWERBOX_ARGS_END`]): page 0 is the writable
/// stash + heap state + format scratch + args buffer, so a frontend's globals and the data stack
/// live at/above this page — a read-only global never shares page 0 with the writable stash, and
/// `_start`'s handle stores never fault on a read-only page (D40 page isolation).
pub const POWERBOX_STACK_PAGE: u64 = POWERBOX_ARGS_END; // 16384

/// The **powerbox entry shape** (IMPORTS.md phase 4): a paramless func 0 exported as `_start`. An
/// import-bearing module must carry this shape for its manifest slots to bind at instantiation (the
/// runtime never rewrites); the `_start` export is also the powerbox-entry *marker*. The one
/// definition every host shares — `temen-run`'s front door, the browser on-ramp, and the DAP backend
/// all key off the identical predicate so a module accepted as an entry by one host is by all
/// (guest-ABI shape must not drift per host — #912).
/// Whether `module` can spawn a §5 **detached** child: a static `call.cap 6 17` in any function
/// (the only spelling — an executor op reaches its seam through a static `call.cap`, never a
/// manifest-bound `call.sym`; chibicc's and temen-llvm's `__vm_instantiate_rec` emit exactly that). The two
/// reference powerboxes grant the by-name spawn set (`"budget"`, and `"child"` for a program that
/// exports `_child`) **only** to such a guest: least authority.
pub fn spawns_detached(module: &Module) -> bool {
    module.funcs.iter().any(Func::spawns_detached)
}

/// Whether `module` imports `"freeze_authority"`, issues a `FreezeAuthority` cap call, or issues
/// `Instantiator::freeze_child` (op 7).
pub fn uses_freeze(module: &Module) -> bool {
    module
        .imports
        .iter()
        .any(|im| im.name == "freeze_authority")
        || module.funcs.iter().any(Func::uses_freeze)
}

/// The window a detached spawn asks for, `log2`: `0` means "the module's declared window" (owner,
/// 2026-09-29) — a spawner holding a module it did not build cannot know that size. Any other value
/// is passed through, and every tier still refuses it unless it equals the declared memory (§14
/// transparency). The one reading every tier's detached admission applies.
pub fn detached_size_log2(requested: i64, declared: Option<u8>) -> i64 {
    match (requested, declared) {
        (0, Some(d)) => d as i64,
        _ => requested,
    }
}

/// A §14 child module's **entry signature** must be `(i64) -> (i64)` (an instantiator handle),
/// `(i64, i64) -> (i64)` (also an address-space handle, so the child manages its own pages), or —
/// #1720 — a **powerbox entry**: no params, returning nothing or an integer status. That is how every
/// program is built to start (`_start`, [`is_named_powerbox_entry`]), so a module nests exactly as
/// built: it finds its capabilities by name, as exec's #1668 rule already lets it. The single
/// definition every tier's spawn arms share — the interpreters and the Cranelift JIT (#911);
/// [`child_entry_handles`] is what each shape takes.
pub fn child_entry_ok(params: &[ValType], results: &[ValType]) -> bool {
    (results == [ValType::I64]
        && (params == [ValType::I64] || params == [ValType::I64, ValType::I64]))
        || (params.is_empty() && matches!(results, [] | [ValType::I32] | [ValType::I64]))
}

/// The handles an admitted child entry takes, one per param in order: its starter `Instantiator`,
/// then its `AddressSpace`. A powerbox entry (arity 0) takes none — it binds its manifest and resolves
/// names against the same powerbox. A join reads the entry's result as an interpreter `Reg` holds it,
/// so an `i32` status sign-extends and an empty result reads `0` — on every tier (the Cranelift
/// trampoline stores an `i32` result the same way).
pub fn child_entry_handles(arity: usize, inst: i32, space: i32) -> impl Iterator<Item = i64> {
    [inst, space].into_iter().take(arity).map(i64::from)
}

/// #2864 — why the Instantiator refused a spawn record (op 17). Each cause answers its own code, the
/// same on every engine (INVARIANTS #14), so a spawner can say why its child did not start, and a
/// refused spawn charges nothing. Every engine checks in one order: [`check_spawn_record`], then the
/// pre-mapped region, then durability, then the admission (`Host::admit_detached_spawn`), then the
/// child's imports. So a record with two causes answers the first on every engine. A trap (a forged
/// handle, a record or payload outside the window) comes before them all.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum SpawnRefusal {
    /// `-EINVAL`: a window the module does not declare, a payload longer than the args region, or a
    /// pre-mapped region the window does not hold.
    Record,
    /// `-ENOEXEC`: the module cannot run as this child. Its function 0 is no child entry
    /// ([`child_entry_ok`]), or the spawner is durable and the module cannot be frozen.
    Module,
    /// `-EPERM`: a durable spawner that lacks freeze authority over its detached children (#1440).
    Authority,
    /// `-EBADF`: the record's budget is not a `Budget`.
    Budget,
    /// `-EAGAIN`: the spawner's lanes cannot cover the budget's lane (D66).
    Lanes,
    /// `-ENOMEM`: no room for the window and the child's first vCPU. The budget cannot pay, or the
    /// engine cannot map the window.
    Room,
    /// `-ENOENT`: an import of the module that no grant binds. The spawner holds the module and the
    /// grants, so it can name the import.
    Unbound,
}

impl SpawnRefusal {
    /// The `-errno` op 17 answers for this refusal.
    pub const fn errno(self) -> i64 {
        match self {
            SpawnRefusal::Record => errno::EINVAL,
            SpawnRefusal::Module => errno::ENOEXEC,
            SpawnRefusal::Authority => errno::EPERM,
            SpawnRefusal::Budget => errno::EBADF,
            SpawnRefusal::Lanes => errno::EAGAIN,
            SpawnRefusal::Room => errno::ENOMEM,
            SpawnRefusal::Unbound => errno::ENOENT,
        }
    }
}

/// Whether a spawn's args payload of `len` bytes fits the args region. The length is the guest's,
/// so an engine checks it before it reads a byte of the payload (#2338).
pub fn spawn_args_fit(len: u64) -> bool {
    len <= module_args_end() - module_args_base()
}

/// #2864 — what every engine checks first of a spawn record against the module it names, in this
/// order:
/// - the entry: `entry` is the module's function 0's params and results ([`child_entry_ok`]);
/// - the window: the record's `size_log2` must be the module's `declared` memory
///   ([`detached_size_log2`], §14 transparency);
/// - the payload: `args_len` must fit the args region ([`spawn_args_fit`]).
///
/// `Ok` is the window's `log2`.
pub fn check_spawn_record(
    entry: Option<(&[ValType], &[ValType])>,
    declared: Option<u8>,
    size_log2: i64,
    args_len: u64,
) -> Result<u8, SpawnRefusal> {
    if !entry.is_some_and(|(p, r)| child_entry_ok(p, r)) {
        return Err(SpawnRefusal::Module);
    }
    let log2 = detached_size_log2(size_log2, declared);
    if !(0..64).contains(&log2) || declared != Some(log2 as u8) {
        return Err(SpawnRefusal::Record);
    }
    if !spawn_args_fit(args_len) {
        return Err(SpawnRefusal::Record);
    }
    Ok(log2 as u8)
}

pub fn is_named_powerbox_entry(module: &Module) -> bool {
    module.funcs.first().is_some_and(|f| f.params.is_empty())
        && module
            .exports
            .iter()
            .any(|e| e.name == "_start" && e.func == 0)
}

/// Encode the powerbox **args buffer** layout (§3e / D44): `argc` and `envc` as little-endian `u32`,
/// then each arg string followed by each env string, every string NUL-terminated. The exact bytes a
/// frontend's `_start` parses into `argc`/`argv`; the one definition of the wire shape every host
/// emits (an argv-only host passes `env = &[]`). Pure layout — callers own their own validation
/// (embedded-NUL rejection, the `[POWERBOX_ARGS_BASE, POWERBOX_ARGS_END)` bound) since host policies
/// differ. (#912)
pub fn write_args_blob(args: &[&[u8]], env: &[&[u8]]) -> Vec<u8> {
    let mut blob = Vec::new();
    blob.extend_from_slice(&(args.len() as u32).to_le_bytes());
    blob.extend_from_slice(&(env.len() as u32).to_le_bytes());
    for s in args.iter().chain(env.iter()) {
        blob.extend_from_slice(s);
        blob.push(0);
    }
    blob
}

/// **Trap-on-NULL** (#964): the byte extent of the reserved NULL region for a guard-marked powerbox
/// module — `[0, POWERBOX_NULL_GUARD)` holds *nothing*, so a NULL dereference (any offset below the
/// guard) traps like native platforms instead of silently touching low scratch. 16 KiB = the **max
/// host page** (macOS), which keeps three enforcement mechanisms exactly aligned: the interpreter's
/// host-granular page map, native `mprotect`, and the wasm tier's baked compare (a smaller guard
/// diverges on 16 KiB-page hosts — proven by the #965 macOS CI catch). A marked module's writable
/// low scratch (handle stash, heap words, format buffer, args blob) relocates to
/// `[POWERBOX_NULL_GUARD, POWERBOX_NULL_GUARD + POWERBOX_ARGS_END)` — the legacy layout shifted up
/// by exactly one guard — and its globals/stack base sits at or above `2 * POWERBOX_NULL_GUARD`.
pub const POWERBOX_NULL_GUARD: u64 = 16384;

/// The NULL-guard extent: always `POWERBOX_NULL_GUARD` (#1094). The guard is **unconditional** —
/// every module reserves `[0, POWERBOX_NULL_GUARD)` so a NULL dereference traps on every one, the
/// one canonical layout (INVARIANTS #13). (A host still no-ops the seed for a window smaller than
/// the guard — see `Mem::seed_null_guard` — so tiny sub-windows are unaffected.) This is the single
/// chokepoint every tier reads the extent from; the per-module `Option<u64>` form it once had (the
/// retired `__null_guard` marker resolution, whose `…unwrap_or(0)` legacy branch was the last
/// dual-mode residue) is deleted — #1094.
pub fn module_null_guard() -> u64 {
    POWERBOX_NULL_GUARD
}

/// Where a host seeds the args blob (and where a `_start` reads it): the guarded base,
/// `POWERBOX_NULL_GUARD + POWERBOX_ARGS_BASE`, unconditionally (#1094).
pub fn module_args_base() -> u64 {
    POWERBOX_NULL_GUARD + POWERBOX_ARGS_BASE
}

/// The exclusive end of the args region — the bound a host must reject a blob at: the guarded
/// `POWERBOX_NULL_GUARD + POWERBOX_ARGS_END`, unconditionally (#1094).
pub fn module_args_end() -> u64 {
    POWERBOX_NULL_GUARD + POWERBOX_ARGS_END
}

/// The alignment of the powerbox **data-stack base** ([`powerbox_entry_sp`]). It must be **≥ the
/// largest host page any artifact may run on** — 64 KiB (the wasm linear-memory page) — because the
/// D40 read-only const-segment protection is applied at *host-page* granularity: the runtime rounds a
/// read-only segment's end **up to the host page**, so a stack base that shared that page with the
/// read-only region would have its first store faulted. A guest large enough that its data end lands
/// in the same 64 KiB page as its read-only globals (Doom) hit exactly this on a 64 KiB host while a
/// finer host page (4 KiB native) masked it. Aligning the stack base to 64 KiB guarantees it begins on
/// a fresh host page **above** the read-only region on every host — the `_start` layout (`temen-llvm`'s
/// `stack_page`, 64 KiB for wasm builds) already does this; this keeps the reactor's per-frame `tick`
/// `sp` consistent with it. Over-alignment is free (a few KiB of window) and only ever adds clearance.
pub const POWERBOX_STACK_ALIGN: u64 = 65536;
/// The data-stack reserve a frontend's `_start` layout leaves above the globals when sizing the
/// window (`temen-llvm`'s `STACK_RESERVE`): a faulting guard region lies beyond the mapped window (§5).
pub const POWERBOX_STACK_RESERVE: u64 = 1 << 20;
/// Hard anti-bomb ceiling on the fibers (`cont.new`) a single run may create (§12/§15). Bounds the
/// fiber table so a fiber-bomb yields a clean `FiberFault` instead of unbounded host allocation. A
/// domain's `Budget.mem` bounds its live fibers below this ([`FIBER_STACK`] each, #2112). `1 << 24`
/// (~16.7M) — the ceiling equals the cross-backend fiber-handle index width (`FIBER_GEN_SHIFT`), raised
/// from `1 << 16` once the arena stack backend removed the `vm.max_map_count` VMA wall that used to
/// bind concurrency lower.
pub const MAX_FIBERS: usize = 1 << 24;

/// #2112 — what a live fiber holds of its domain's `Budget.mem`: the JIT's fiber stack, 256 KiB. Every
/// engine charges it for each fiber `cont.new` makes, whatever the fiber's real footprint there (an
/// interpreter's continuation is smaller), so a budget reads the same on every engine.
pub const FIBER_STACK: u64 = 1 << 18;

/// #1944 slice 3 — the most fuel one draw takes: a vCPU refills its counter this much at a time, so
/// only one safepoint in this many walks the chain.
pub const FUEL_CHUNK: u64 = 1 << 16;

/// How many ops a vCPU runs on a worker before it yields it to the next runnable vCPU: the real
/// pool's preemption quantum. Without it a vCPU kept its worker until it parked, so guest threads
/// that spin on each other livelocked once they outnumbered the workers: the spinners held every
/// worker, and the thread they waited for never ran (#2202, nimony's `tallocpool` on four workers).
/// A vCPU in a bounded lane keeps its lanes across the yield (#2237, `temen_interp`'s `dispatch`).
/// The Cranelift JIT hands an unmetered vCPU this much fuel per refill, so its pool tasks yield alike.
///
/// Its size is the price of one preemption at a bad moment: a thread that spins on one that lost
/// its worker (a lock holder, or the next in a fair ticket lock's queue) burns up to a quantum
/// before that thread runs again. Measured on nimony's thread pool, five vCPUs on two workers:
/// `1 << 20` ran it in 0.16 s or 35 s depending on where preemptions landed, `1 << 16` in 3.3 s
/// every time. A vCPU running alone yields too, and the round trip costs nothing measurable: a
/// 20M-iteration loop took ~1 s at `u64::MAX`, `1 << 20` and `1 << 16` alike. The bytecode
/// engine's cooperative quantum is a separate knob, sized for its deterministic interleaving.
pub const POOL_QUANTUM: u64 = 1 << 16;

/// #1944 slice 3 — what one draw takes from a chain with `room` fuel left: up to [`FUEL_CHUNK`], never
/// more than half of the room (rounded up). Taking at most half keeps one consumer from holding all of
/// a small budget while its siblings starve; a lone consumer still spends it to the last unit. The one
/// rule every budget a vCPU draws from follows, the Cranelift JIT's fixed allowance included (#3069).
pub fn fuel_draw(room: u64) -> u64 {
    room.div_ceil(2).min(FUEL_CHUNK)
}

/// #2268 — the runs of page state every fresh window counts as, whatever its geometry: a NULL guard,
/// the declared prefix, the reserved tail. A window's runs are its mappings where it is real hardware
/// (the JIT's), and every engine counts them alike (`Budget.maps`).
pub const WINDOW_RUNS: u64 = 3;

/// #2355 — the smallest host page temen runs on, in which [`window_runs_bound`] counts runs: a larger
/// page only merges them, so the bound holds on every host and reads the same on each.
const MIN_HOST_PAGE: u64 = 1 << 12;

/// #2268 — the most runs of page state a fresh window of a module whose data is `data` starts with:
/// [`WINDOW_RUNS`], and two more for each run of read-only pages, which splits the declared prefix
/// around it, and for a spawn record's pre-map (`premap`), which aliases a region into it. A `readonly`
/// segment is protected over every host page it touches, so segments that share or adjoin pages make
/// one run (#2355): a unit translated from LLVM, a segment per constant, makes one or a few, not two
/// per segment. A detached child's admission reserves its window's mappings by it before the window
/// is built, on every engine alike.
pub fn window_runs_bound(data: &[Data], premap: bool) -> u64 {
    let mut pages: Vec<(u64, u64)> = data
        .iter()
        .filter(|d| d.readonly && !d.bytes.is_empty())
        .map(|d| {
            let end = d.offset.saturating_add(d.bytes.len() as u64);
            (d.offset / MIN_HOST_PAGE, end.div_ceil(MIN_HOST_PAGE))
        })
        .collect();
    pages.sort_unstable();
    let (mut runs, mut end) = (0u64, 0u64);
    for (lo, hi) in pages {
        if runs == 0 || lo > end {
            runs += 1;
        }
        end = end.max(hi);
    }
    WINDOW_RUNS + 2 * (runs + u64::from(premap))
}

/// Hard anti-bomb ceiling on the vCPUs (`thread.spawn`) a single run may create (§12/§15) — a clean
/// `ThreadFault` past it. Every engine bounds the run's *concurrently live* vCPUs, the root among
/// them, so a spawn-join loop never trips it. A domain's `Budget.spawn` bounds its live vCPUs below
/// this (#2001, #2113).
pub const MAX_VCPUS: usize = 1 << 16;

/// D66 — the **lane arithmetic** every scheduler's dispatch calls (INVARIANTS #3 ruling 2026-09-21):
/// parallelism is a granted resource bounded at dispatch. A task carries a *lane chain* — `(domain,
/// cap)` for its own domain and every ancestor, innermost first — and may be on a worker only while
/// every bounded cap in the chain has room; it holds those lanes exactly while on the worker. Shared
/// by the interpreter's two drivers and the JIT's child-domain executor, so the 6/2/2 answer is one
/// function, not three (INVARIANTS #15). Pure over a running-count map; no locking policy here.
pub mod lanes {
    use alloc::collections::BTreeMap;

    /// Whether `chain` has any bounded cap at all. `false` for every run that sets no lane cap —
    /// the hot-path gate: such a task takes no scheduler lock around its run.
    pub fn bounded(chain: &[(usize, i64)]) -> bool {
        chain.iter().any(|&(_, cap)| cap >= 0)
    }

    /// Whether every bounded lane in `chain` has room right now — the admission predicate. A
    /// dispatcher scanning its queue for a runnable task asks this without taking anything, then
    /// takes with [`enter`] under the *same* lock, so the answer cannot go stale in between.
    pub fn bounded_fits(running: &BTreeMap<usize, usize>, chain: &[(usize, i64)]) -> bool {
        chain.iter().all(|&(domain, cap)| {
            cap < 0 || running.get(&domain).copied().unwrap_or(0) < cap as usize
        })
    }

    /// Take every lane in `chain` for a task about to run: [`bounded_fits`] must hold, and then
    /// every entry's count rises. All-or-nothing, so a task never holds a child lane without the
    /// enclosing ones — which is what makes "a task counts against its own lane and every
    /// ancestor's" a single check.
    pub fn enter(running: &mut BTreeMap<usize, usize>, chain: &[(usize, i64)]) -> bool {
        if !bounded_fits(running, chain) {
            return false;
        }
        for &(d, _) in chain {
            *running.entry(d).or_insert(0) += 1;
        }
        true
    }

    /// Release every lane in `chain` (the task parked or finished; a preempted task keeps them).
    /// Exact inverse of [`enter`]; a zero entry is removed so the map stays the size of the live
    /// domain set.
    pub fn leave(running: &mut BTreeMap<usize, usize>, chain: &[(usize, i64)]) {
        for &(d, _) in chain {
            if let Some(n) = running.get_mut(&d) {
                *n = n.saturating_sub(1);
                if *n == 0 {
                    running.remove(&d);
                }
            }
        }
    }
}

/// The powerbox data-stack base for `module`: the page-aligned offset just above its globals/data
/// segments (and never below [`POWERBOX_STACK_PAGE`]) — the `sp` a frontend's `_start` passes to
/// the entry. Exposed so an embedder driving exports directly (the reactor / `Session` model) can
/// synthesize the same `sp` per call that `_start` would.
pub fn powerbox_entry_sp(module: &Module) -> u64 {
    let data_end = module
        .data
        .iter()
        .map(|d| d.offset + d.bytes.len() as u64)
        .max()
        .unwrap_or(0);
    // Align to [`POWERBOX_STACK_ALIGN`] (64 KiB, the max host page), not merely `POWERBOX_STACK_PAGE`
    // (16 KiB): the D40 read-only protection rounds a const segment's end up to the *host* page, so the
    // stack base must start on a fresh 64 KiB page above the read-only region or its first store faults
    // on a 64 KiB host (the Doom-in-the-browser bug — a finer native page masked it).
    data_end
        .max(POWERBOX_STACK_ALIGN)
        .div_ceil(POWERBOX_STACK_ALIGN)
        * POWERBOX_STACK_ALIGN
}

/// Wrap `entry` in a synthesized **paramless powerbox `_start`** (function 0, `export "_start" 0`
/// — the §3e manifest-module entry shape) so a frontend that emits TEMEN-IR directly (e.g. the
/// [`link_with_manifest`] output of a separately-compiled runtime + program) becomes a runnable
/// powerbox module without reimplementing the linker's func-index reshuffle. Capabilities are
/// **manifest slots the host binds at instantiation** (IMPORTS.md phases 3–4): the synthesized
/// entry has no capability prologue and the module's import manifest travels through untouched —
/// nothing here is the retired resolve-and-rewrite bootstrap.
///
/// The entry must take **either a single `i64`** (the data-stack pointer, which `_start` passes as
/// [`powerbox_entry_sp`]) **or nothing at all**, and return 0 or 1 values; its result becomes
/// `_start`'s result. The paramless form is what lets a separately-compiled program keep its *own*
/// frontend-emitted `_start` as the entry (#1536): that bootstrap already establishes `sp` itself and
/// knows how to call the program's `main` — including a `main(argc, argv)`, whose arguments it reads
/// from the §3e args buffer. Re-deriving the entry call here instead would mean duplicating the
/// frontend's calling convention in the linker, and getting it wrong silently for any `main` shape
/// beyond `main(void)`. `_start` optionally seeds the guest heap words
/// ([`POWERBOX_HEAP_BRK`]/[`POWERBOX_HEAP_TOP`], to the window's mapped boundary) when
/// `seed_heap`, then calls the entry with `sp` = [`powerbox_entry_sp`]. The declared memory grows
/// (never shrinks) to cover the data stack reserve. Every existing funcidx — in code, exports,
/// impl-export ops, debug info, and the data image's recorded funcref slots
/// ([`Module::data_funcref_slots`]) — shifts up by one as `_start` becomes function 0. (A funcref
/// value in a patched constant is the caller's to fix; synthesize before any
/// [`Resolved::Slot`]-style patching.)
pub fn synth_manifest_start(
    module: Module,
    entry: FuncIdx,
    seed_heap: bool,
) -> Result<Module, String> {
    synth_start(module, entry, seed_heap, false)
}

/// [`synth_manifest_start`] with the **§14 child-entry ABI** instead: `_start` takes the one `i64`
/// starter capability an `instantiate_module` (Instantiator op 13) child receives, ignores it (the
/// child reaches its capabilities through its re-granted, name-bound manifest), and returns an `i64`
/// status the parent reads back through `join`: the entry's `i64` verbatim, an `i32` zero-extended,
/// or `0` for an entry with no result. The same shape `temen-llvm`'s `TranslateOptions::child_entry`
/// gives a translated `main`, for a module a frontend links itself — e.g. a separately-compiled
/// runtime plus a program (`link_with_manifest`) that should run as a confined child.
pub fn synth_manifest_child_start(
    module: Module,
    entry: FuncIdx,
    seed_heap: bool,
) -> Result<Module, String> {
    synth_start(module, entry, seed_heap, true)
}

/// The export a program names its **child entry** under (#2219): the function a copy of the program
/// starts at when it runs as a §14 child. A host builds the program's [`child_image`] from it.
pub const CHILD_EXPORT: &str = "_child";

/// #2219 — a program's **child image**: the program with its root entry, function 0, replaced by a
/// bootstrap that passes its starter handles to the function the program exports as [`CHILD_EXPORT`]
/// and returns that function's status. A §14 child starts at its module's function 0, so this is the
/// module a host grants a program that spawns copies of itself.
///
/// Every other function keeps its index, so the program's calls mean the same in the image, its
/// `call.dyn` slot numbers included. The image also keeps the program's memory (its window and shadow
/// arena) and data, so a child runs in the window the program declares. It exports neither `_child`
/// nor anything naming function 0.
///
/// `None` when the program exports no `_child`, else [`child_image_at`] for the function it names.
pub fn child_image(program: &Module) -> Option<Result<Module, String>> {
    let entry = program
        .exports
        .iter()
        .find(|e| e.name == CHILD_EXPORT)?
        .func;
    Some(child_image_at(program, entry).map_err(|e| format!("`{CHILD_EXPORT}`: {e}")))
}

/// #2219 — [`child_image`] for any function `entry` of the program, for a host that chooses which of a
/// program's functions start its children: one image per function.
///
/// `Err` when `entry` is function 0 itself, has no §14 child-entry shape ([`child_entry_ok`]), or when
/// the program references function 0 anywhere but an export: replacing it must not change what the
/// rest of the program calls.
pub fn child_image_at(program: &Module, entry: FuncIdx) -> Result<Module, String> {
    let ef = program
        .funcs
        .get(entry as usize)
        .ok_or_else(|| format!("function {entry} does not exist"))?;
    if entry == 0 {
        return Err("function 0 is the root entry the child bootstrap replaces".into());
    }
    if !child_entry_ok(&ef.params, &ef.results) {
        return Err(format!(
            "function {entry} has no §14 child-entry shape: {:?} -> {:?}",
            ef.params, ef.results
        ));
    }
    if references_func(program, 0) {
        return Err("the program references function 0, which the child bootstrap replaces".into());
    }
    let mut image = program.clone();
    let n = ef.params.len() as ValIdx;
    let mut boot = Func::new(ef.params.clone(), ef.results.clone());
    let call_args: Vec<ValIdx> = (0..n).collect();
    let ret_vals: Vec<ValIdx> = (n..n + ef.results.len() as ValIdx).collect();
    let call = boot.call(entry, &call_args);
    let term = boot.ret(&ret_vals);
    boot.push_block(0, &ef.params, &[call], term);
    image.funcs[0] = boot;
    image
        .exports
        .retain(|e| e.func != 0 && e.name != CHILD_EXPORT);
    if let Some(di) = &mut image.debug_info {
        di.locs.retain(|l| l.func != 0);
        di.vars.retain(|v| v.func != 0);
        di.func_names.retain(|n| n.func != 0);
    }
    Ok(image)
}

/// Whether anything in `m` other than an export names function `f` statically: a `call`, `ref.func`,
/// `thread.spawn` or `return_call`, an impl-export op, or a recorded data funcref slot — the places
/// `offset_func_indices` rewrites.
fn references_func(m: &Module, f: FuncIdx) -> bool {
    let in_code = m.funcs.iter().any(|func| {
        func.iter_insts().any(|i| {
            matches!(
                i,
                Inst::Call { func, .. } | Inst::RefFunc { func } | Inst::ThreadSpawn { func, .. }
                    if *func == f
            )
        }) || func
            .blocks
            .iter()
            .any(|b| matches!(&b.term, Terminator::ReturnCall { func, .. } if *func == f))
    });
    in_code
        || m.impl_exports.iter().any(|e| e.ops.contains(&f))
        || data_funcref_targets(m).contains(&Some(f))
}

fn synth_start(
    mut module: Module,
    entry: FuncIdx,
    seed_heap: bool,
    child: bool,
) -> Result<Module, String> {
    let ef = module.funcs.get(entry as usize).ok_or_else(|| {
        format!(
            "entry funcidx {entry} out of range ({} funcs)",
            module.funcs.len()
        )
    })?;
    let entry_takes_sp = match ef.params.as_slice() {
        [ValType::I64] => true,
        [] => false,
        other => {
            return Err(format!(
                "powerbox entry must take a single i64 (the data-stack pointer) or nothing, got params {other:?}"
            ));
        }
    };
    if ef.results.len() > 1 {
        return Err(format!(
            "powerbox entry must return 0 or 1 value, got {:?}",
            ef.results
        ));
    }
    if child && !matches!(ef.results.as_slice(), [] | [ValType::I64] | [ValType::I32]) {
        return Err(format!(
            "a child entry's result must widen to the i64 status: got {:?}",
            ef.results
        ));
    }
    if module.exports.iter().any(|e| e.name == "_start") {
        return Err("module already exports `_start` — it already has an entry bootstrap".into());
    }
    let results = ef.results.clone();

    let entry_sp = powerbox_entry_sp(&module);
    let top = entry_sp + POWERBOX_STACK_RESERVE;
    let need_log2 = (64 - (top - 1).leading_zeros()) as u8;
    let size_log2 = module
        .memory
        .map_or(need_log2, |m| m.size_log2.max(need_log2));
    module.memory = Some(Memory { size_log2 });
    let heap_base = seed_heap.then(|| 1u64 << size_log2);

    offset_func_indices(&mut module, 1);
    let mut insts: Vec<Inst> = Vec::new();
    let params = if child {
        vec![ValType::I64]
    } else {
        Vec::new()
    };
    let mut start_fn = Func::new(params.clone(), Vec::new());
    let mut next: ValIdx = params.len() as ValIdx;
    if let Some(hb) = heap_base {
        for off in [POWERBOX_HEAP_BRK, POWERBOX_HEAP_TOP] {
            insts.push(Inst::ConstI64((POWERBOX_NULL_GUARD + off) as i64));
            let addr = next;
            next += 1;
            insts.push(Inst::ConstI64(hb as i64));
            let value = next;
            next += 1;
            insts.push(Inst::Store {
                op: StoreOp::I64,
                addr,
                value,
                offset: 0,
            });
        }
    }
    let args = if entry_takes_sp {
        insts.push(Inst::ConstI64(entry_sp as i64));
        let sp = next;
        next += 1;
        vec![sp]
    } else {
        Vec::new()
    };
    let call = start_fn.call(entry + 1, &args);
    insts.push(call);
    let (results, term) = match (child, results.as_slice()) {
        (false, []) => (results, start_fn.ret(&[])),
        (false, _) | (true, [ValType::I64]) => (results, start_fn.ret(&[next])),
        (true, []) => {
            insts.push(Inst::ConstI64(0));
            (vec![ValType::I64], start_fn.ret(&[next]))
        }
        (true, _) => {
            insts.push(Inst::Convert {
                op: ConvOp::ExtendI32U,
                a: next,
            });
            (vec![ValType::I64], start_fn.ret(&[next + 1]))
        }
    };
    start_fn.results = results;
    start_fn.push_block(0, &params, &insts, term);
    module.funcs.insert(0, start_fn);
    // Expose the bootstrap as a named export so an embedder reaches it by name (`call("_start")`),
    // not by a magic funcidx. The frontend's own entry export (e.g. "main") survives, shifted.
    module.exports.push(Export {
        name: "_start".to_string(),
        func: 0,
    });
    Ok(module)
}

/// Synthesizes a Stage 4 PIC §14 child-entry `_start` [`LinkUnit`] (`(i64) -> (i64)`, func 0)
/// that computes the post-link data-stack base via [`Inst::DataTop`] and calls `entry_sym` via
/// [`Inst::CallSym`] (`#3522`).
///
/// When `seed_heap_base` is true, also initializes `POWERBOX_HEAP_BRK` and `POWERBOX_HEAP_TOP`
/// from [`HEAP_BASE_SYM`] so guest `sbrk` starts cleanly above the linked static data + stack.
/// `entry_ft` must take `()` or `(i64)` and return `()`, `i32`, or `i64` (widened to `i64`).
pub fn synth_pic_child_start_unit(
    entry_sym: &str,
    entry_ft: &FuncType,
    seed_heap_base: bool,
    min_memory_log2: Option<u8>,
) -> Result<LinkUnit, String> {
    synth_pic_child_start_unit_named(
        "_start",
        entry_sym,
        entry_ft,
        seed_heap_base,
        min_memory_log2,
    )
}

/// Like [`synth_pic_child_start_unit`], exporting the synthesized trampoline under `export_name`
/// (e.g. a custom child-entry symbol when wrapping an existing library unit).
pub fn synth_pic_child_start_unit_named(
    export_name: &str,
    entry_sym: &str,
    entry_ft: &FuncType,
    seed_heap_base: bool,
    min_memory_log2: Option<u8>,
) -> Result<LinkUnit, String> {
    let entry_takes_sp = match entry_ft.params.as_slice() {
        [ValType::I64] => true,
        [] => false,
        other => {
            return Err(format!(
                "PIC child entry `{entry_sym}` must take () or (i64), got {other:?}"
            ));
        }
    };
    if !matches!(
        entry_ft.results.as_slice(),
        [] | [ValType::I32] | [ValType::I64]
    ) {
        return Err(format!(
            "PIC child entry `{entry_sym}` result must widen to i64, got {:?}",
            entry_ft.results
        ));
    }

    let mut func = Func::new(vec![ValType::I64], vec![ValType::I64]);
    let mut insts: Vec<Inst> = Vec::new();
    let mut next: ValIdx = 1; // v0 is the §14 starter cap (i64)

    if seed_heap_base {
        let heap_base_sym = func.push_sym(HEAP_BASE_SYM.as_bytes());
        insts.push(Inst::DataSym {
            name: heap_base_sym,
            addend: 0,
            tls: false,
        });
        let hb = next;
        next += 1;
        for off in [POWERBOX_HEAP_BRK, POWERBOX_HEAP_TOP] {
            insts.push(Inst::ConstI64((POWERBOX_NULL_GUARD + off) as i64));
            let addr = next;
            next += 1;
            insts.push(Inst::Store {
                op: StoreOp::I64,
                addr,
                value: hb,
                offset: 0,
            });
        }
    }

    let args = if entry_takes_sp {
        insts.push(Inst::DataTop);
        let sp = next;
        next += 1;
        func.push_vals(&[sp])
    } else {
        func.push_vals(&[])
    };
    insts.push(Inst::ConstI32(0));
    let dummy_handle = next;
    next += 1;
    insts.push(Inst::CallSym {
        import: 0,
        handle: dummy_handle,
        args,
    });

    let ret_val = match entry_ft.results.as_slice() {
        [] => {
            insts.push(Inst::ConstI64(0));
            next
        }
        [ValType::I64] => next,
        [ValType::I32] => {
            let call_res = next;
            insts.push(Inst::Convert {
                op: ConvOp::ExtendI32U,
                a: call_res,
            });
            call_res + 1
        }
        _ => unreachable!(),
    };
    let ret = func.ret(&[ret_val]);
    func.push_block(0, &[ValType::I64], &insts, ret);

    let module = Module {
        memory: min_memory_log2.map(|size_log2| Memory { size_log2 }),
        types: vec![TypeEntry::Func(entry_ft.clone())],
        imports: vec![Import {
            name: entry_sym.to_string(),
            shape: ImportShape::Func(0),
            mode: ImportMode::Required,
        }],
        funcs: vec![func],
        exports: vec![Export {
            name: export_name.to_string(),
            func: 0,
        }],
        ..Module::default()
    };
    Ok(LinkUnit {
        exports: vec![(export_name.to_string(), 0)],
        data_exports: Vec::new(),
        module,
    })
}

#[cfg(test)]
mod window_runs_tests {
    use super::*;

    fn seg(offset: u64, len: usize, readonly: bool) -> Data {
        Data {
            offset,
            readonly,
            bytes: vec![1; len],
        }
    }

    /// #2355: read-only segments are protected over whole host pages, so the bound counts the runs
    /// of pages they make, not the segments.
    #[test]
    fn readonly_segments_count_by_the_runs_of_pages_they_make() {
        let p = MIN_HOST_PAGE;
        // None: the window's own runs; a pre-map two more.
        assert_eq!(window_runs_bound(&[], false), WINDOW_RUNS);
        assert_eq!(window_runs_bound(&[], true), WINDOW_RUNS + 2);
        // A thousand small constants packed together, as LLVM lays them out: one run.
        let packed: Vec<Data> = (0..1000).map(|i| seg(p + i * 56, 50, true)).collect();
        assert_eq!(window_runs_bound(&packed, false), WINDOW_RUNS + 2);
        // Segments that share a page, or adjoin across a page boundary, in any order: one run.
        let adjoin = [seg(3 * p, 10, true), seg(p, (2 * p) as usize, true)];
        assert_eq!(window_runs_bound(&adjoin, false), WINDOW_RUNS + 2);
        // A page between them that neither touches: two runs.
        let apart = [seg(p, 10, true), seg(3 * p, 10, true)];
        assert_eq!(window_runs_bound(&apart, true), WINDOW_RUNS + 2 * 3);
        // Writable and empty segments protect nothing.
        let none = [seg(p, 10, false), seg(2 * p, 0, true)];
        assert_eq!(window_runs_bound(&none, false), WINDOW_RUNS);
    }
}

#[cfg(test)]
mod page0_tests {
    use super::*;

    /// #1851: page 0's scratch (one guard up) holds the powerbox's heap words, empty argv/envp and
    /// args buffer, each clear of the others.
    #[test]
    fn page0_words_are_disjoint() {
        let g = POWERBOX_NULL_GUARD;
        let words: [(&str, u64, u64); 5] = [
            ("heap brk", g + POWERBOX_HEAP_BRK, 8),
            ("heap top", g + POWERBOX_HEAP_TOP, 8),
            ("empty argv", g + POWERBOX_EMPTY_ARGV, 8),
            ("empty envp", g + POWERBOX_EMPTY_ENVP, 8),
            (
                "args buffer",
                g + POWERBOX_ARGS_BASE,
                POWERBOX_ARGS_END - POWERBOX_ARGS_BASE,
            ),
        ];
        for (i, &(a, ao, al)) in words.iter().enumerate() {
            for &(b, bo, bl) in &words[i + 1..] {
                assert!(ao + al <= bo || bo + bl <= ao, "{a} overlaps {b}");
            }
        }
    }
}

#[cfg(test)]
mod spawn_rec_tests {
    use super::*;

    fn every_field() -> SpawnRec {
        SpawnRec {
            size_log2: 17,
            pager: 3,
            modh: 5,
            budget: 9,
            grants_ptr: 17536,
            grants_n: 2,
            args: (18432, 24),
            region: 7,
            child_off: 65536,
        }
    }

    #[test]
    fn encode_is_the_inverse_of_parse() {
        let rec = every_field();
        let b = rec.encode();
        assert_eq!(b.len(), SPAWN_REC_LEN);
        assert_eq!(SpawnRec::parse(&b), Some(rec));
        assert_eq!(
            SpawnRec::parse(&SpawnRec::default().encode()),
            Some(SpawnRec::default())
        );
    }

    /// The handles a spawner stores at run time sit where the constants say.
    #[test]
    fn the_run_time_handles_sit_at_their_offsets() {
        let b = every_field().encode();
        let at = |o: u64| i32::from_le_bytes(b[o as usize..o as usize + 4].try_into().unwrap());
        assert_eq!(at(SpawnRec::MODULE_AT), 5);
        assert_eq!(at(SpawnRec::BUDGET_AT), 9);
        assert_eq!(at(SpawnRec::REGION_AT), 7);
    }

    /// The padding word fails closed, as does a record of any other length: a short one (a
    /// retired 56-byte carve record) or a long one (a retired 88-byte versioned record).
    #[test]
    fn only_a_whole_record_with_zero_padding_parses() {
        let b = SpawnRec::default().encode();
        let mut padded = b.clone();
        padded[52] = 1;
        assert_eq!(SpawnRec::parse(&padded), None, "the padding word");
        assert_eq!(SpawnRec::parse(&b[..56]), None, "a 56-byte record");
        assert_eq!(
            SpawnRec::parse(&[b.as_slice(), &[0; 24]].concat()),
            None,
            "an 88-byte record"
        );
        assert_eq!(
            SpawnRec::parse(&[b.as_slice(), &[0]].concat()),
            None,
            "one byte long"
        );
    }
}
