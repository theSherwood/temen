//! Core IR: block-local typed SSA over a CFG of basic blocks.
//!
//! See `DESIGN.md` §3/§3a/§3b. Key disciplines encoded here:
//! - Values are **block-local**: within a block, indices run `0..k` for the block
//!   parameters, then one per capture, then one more per instruction result. Operands
//!   reference *earlier* same-block indices only.
//! - A value crosses blocks as a block parameter, or as a **capture**: a block names a value
//!   of a block that dominates it. Each block names its parent in a dominator tree the
//!   producer supplies, so the verifier checks dominance without computing it (#2454).
//! - Every block ends in exactly one terminator.
//!
//! Phase-1 integer core: `i32`/`i64` constants, the full integer arithmetic /
//! bitwise / shift / comparison set, `i32`↔`i64` conversions, `select`, and the
//! `br`/`br_if`/`br_table`/`return` terminators. Float, memory, calls, and
//! capabilities come in later batches per §3b.
#![forbid(unsafe_code)]
#![cfg_attr(not(test), no_std)]

extern crate alloc;
#[cfg(any(feature = "std", feature = "clock"))]
extern crate std;
use alloc::string::String;
use alloc::vec; // the `vec!` macro
use alloc::vec::Vec;

/// Block-local value index (parameters first, then instruction results in order).
pub type ValIdx = u32;
/// Index of a block within a function (`0` = entry).
pub type BlockIdx = u32;
/// Index of a function within a module.
pub type FuncIdx = u32;

/// Reserved pseudo-`type_id` for §7 capability **reflection** (`self.*`). It is not a real
/// capability (no handle ever carries it): both backends lower `self.count`/`self.get` to a
/// host `call.cap` with this `type_id` (op 0 = count, op 1 = get), which the host's dispatch services
/// directly — read-only over the calling domain's own table — instead of resolving a handle. Sharing
/// one host entry point keeps the interpreter and JIT in lockstep. (Equivalent to issuing the
/// intrinsic, since reflection is ambient/authority-neutral; `u32::MAX` collides with no interface.)
pub const CAP_SELF_TYPE_ID: u32 = u32::MAX;

/// Reserved non-interposable pseudo-`type_id` for **platform attestation & trust queries**
/// (`#3263`, Invariants #3 & #10). Never a handle-table entry — always platform-terminated so a
/// hostile parent domain cannot interpose or spoof it, while preserving root-indistinguishability:
/// - op 0 [`attest_op::SELF_EXPOSURE`]: `() -> i32` (`tier | window_exposed<<8 | freeze_exposed<<9`)
/// - op 1 [`attest_op::IS_TRUSTED`]: `(handle, path_ptr, path_len) -> 0 | 1 | -errno`
/// - op 2 [`attest_op::IMPORT_TRUSTED`]: `(import_idx) -> 0 | 1 | -errno`
pub const CAP_ATTEST_TYPE_ID: u32 = u32::MAX - 1;

/// Reserved pseudo-`type_id` for **executable named imports** (IMPORTS.md phase 1). A verified
/// [`Inst::CallImport`] dispatches as a host `call.cap` with this `type_id` and the **import index**
/// as the `op`; the host translates it through the domain's instantiation-time import-binding table
/// (import `i` → the bound `(type_id, op)` + granted handle — the powerbox-prefix slot) and
/// re-dispatches. Like [`CAP_SELF_TYPE_ID`], sharing one host entry point keeps the interpreter,
/// bytecode engine, and JIT in lockstep over one implementation, and the module bytes are **never
/// rewritten** (the `resolve_imports` lowering becomes a linker-only concern). Not a real capability:
/// no handle ever carries it, and a table entry can never bind to it.
pub const CAP_IMPORT_TYPE_ID: u32 = u32::MAX - 2;

/// #2534 — the most parameters, and the most results, a host-dispatched call ([`Inst::host_call`]:
/// `call.cap`, `call.import`, `call.sym`, `call.import.dyn`) may have. A JIT passes a call's
/// arguments and results through a buffer of this many words in its context, never through a
/// pointer the code computes, so the verifier holds every call to it, on every tier. Sixteen is far
/// past what any interface needs (a syscall takes seven words).
pub const CAP_MAX_ARITY: usize = 16;

/// Maximum live `setjmp` checkpoints per Context activation stack across every engine
/// (`OpOracle`, `Engine::Bytecode`, `Engine::Cranelift`) and snapshot thaw (`#2938`,
/// `INVARIANTS.md` #9 / #15). Exceeding this cap traps `Trap::StackOverflow`.
pub const MAX_SETJMPS: usize = 1024;

/// Initial per-Context `setjmp` token counter shared across every engine so post-run memory is
/// deterministic and zero cross-domain counter state leaks into guest memory (`#3042`).
pub const SETJMP_INITIAL_TOKEN: u64 = 0x5E71_0001;

/// Reserved pseudo-`type_id` for **`import.attach`** (IMPORTS.md phase 2): rebinding a
/// [`ImportMode::Rebindable`] import slot to a capability the domain already holds. Dispatched like
/// [`CAP_IMPORT_TYPE_ID`] — the `op` carries the import index, the single argument the handle value
/// to attach — and serviced host-side against the instantiation-time binding table: the handle must
/// resolve **live** under the slot's declared interface `type_id` (mask + type + generation, §3c),
/// then the slot's bound handle is swapped. Authority-neutral: it aliases a held capability into a
/// named slot (no new grant-graph edge, the D37 argument). Returns `0` ok / `-errno`.
pub const CAP_IMPORT_ATTACH_TYPE_ID: u32 = u32::MAX - 3;

/// Reserved pseudo-`type_id` for **dynamic-mode dispatch by type-section reference**
/// ([`Inst::CallImportDyn`], IMPORTS.md §3.5). The `op` packs `(type_idx | op << 16)`; the handle
/// operand is the live handle value. Serviced host-side: the domain's registered self-module
/// interface shape at `type_idx` is interned to its structural `type_id` and the dispatch
/// re-enters with `(that id, op, handle)` — the ordinary §3c use-site check does the rest. One
/// shared entry keeps the three backends in lockstep, like [`CAP_IMPORT_TYPE_ID`].
pub const CAP_DYN_TYPE_ID: u32 = u32::MAX - 4;

/// Canonical op indices on [`CAP_SELF_TYPE_ID`] (`u32::MAX`, `#3263`).
///
/// Compact contiguous numbering: `0..=5` reflection, `6..=8` packed `(idx << 8) | tag` reflection
/// & export handles, `9..=15` serving / fork / exec / pipe / runtime readouts.
pub mod self_op {
    pub const COUNT: u32 = 0;
    pub const GET: u32 = 1;
    pub const RESOLVE: u32 = 2;
    pub const LABEL: u32 = 3;
    pub const LIST: u32 = 4;
    pub const SCHEMA: u32 = 5;
    /// Packed low-byte op tags (`(type_or_export_idx << 8) | tag`).
    pub const TYPE_ID: u32 = 6;
    pub const COVERS: u32 = 7;
    pub const EXPORT_HANDLE: u32 = 8;
    /// `svc.wait([timeout_ns])` — `0` = non-blocking poll (subsumes retired `svc.poll`).
    pub const SVC_WAIT: u32 = 9;
    pub const CLONE_CALLER: u32 = 10;
    pub const REAP: u32 = 11;
    pub const FUEL_REMAINING: u32 = 12;
    pub const EXEC_MODULE: u32 = 13;
    pub const PIPE: u32 = 14;
    pub const PARALLELISM: u32 = 15;
    /// `self.svc_notify(post_handle) -> 0 | -errno` (`#3270`): register (or clear with `-1`) a
    /// `cap_id::POST` doorbell signalled whenever the domain's live-serve inbox becomes ready.
    pub const SVC_NOTIFY: u32 = 16;
    /// `self.fiber_notify(post_handle) -> 0 | -errno` (`#2497`): register (or clear with `-1`) a
    /// `cap_id::POST` doorbell signalled whenever any parked guest fiber transitions to `WakeReady`.
    pub const FIBER_NOTIFY: u32 = 17;
    /// `self.fiber_ready_pop() -> fiber_handle | -1` (`#2497`): pop one deduplicated `WakeReady`
    /// guest-fiber handle (returns `-1` when empty, since handle `0` is valid `(slot=0, gen=0)`).
    pub const FIBER_READY_POP: u32 = 18;
}

/// Canonical op indices on [`CAP_ATTEST_TYPE_ID`] (`u32::MAX - 1`, `#3263`).
pub mod attest_op {
    /// `() -> i32` (`tier | window_exposed<<8 | freeze_exposed<<9`).
    pub const SELF_EXPOSURE: u32 = 0;
    /// `(handle, path_ptr, path_len) -> 0 | 1 | -errno`.
    pub const IS_TRUSTED: u32 = 1;
    /// `(import_idx) -> 0 | 1 | -errno`.
    pub const IMPORT_TRUSTED: u32 = 2;
}

/// Built-in capability **interface ids** — the `type_id` a `call.cap` names (`#3263`, compact
/// contiguous `0..=12`, zero holes). `STREAM`, `EXIT`, and `CLOCK` are pre-seeded in `intern_iface`
/// so a parent's guest `impl` of those canonical shapes receives the identical `type_id` (`0/1/2`).
pub mod cap_id {
    /// `Stream` — byte stream: op 0 `read`, op 1 `write`, op 2 `close` (§3e D43).
    pub const STREAM: u32 = 0;
    /// `Exit` — lifecycle: op 0 `exit(code)` (noreturn).
    pub const EXIT: u32 = 1;
    /// `Clock` — op 0 `now(clock_id) -> i64` nanoseconds.
    pub const CLOCK: u32 = 2;
    /// `AddressSpace` — window memory management (§3e/§4/§13):
    /// op 0 `map(off, len, prot)`, op 1 `unmap(off, len)`, op 2 `protect(off, len, prot)`,
    /// op 3 `page_size() -> i64`, op 4 `create_region(len) -> shared_region | -errno`.
    pub const ADDRESS_SPACE: u32 = 3;
    /// `SharedRegion` — host-backed memory object aliased into the window (§13):
    /// op 0 `map(win_off, region_off, len, prot)`, op 1 `unmap(win_off, len)`, op 2 `len() -> i64`,
    /// op 3 `page_size() -> i64`, op 4 `close() -> 0 | -EBUSY`,
    /// op 5 `post(off, badge) -> post_handle | -errno` (mints a [`POST`] doorbell),
    /// op 6 `readonly() -> ro_region_handle | -errno` (attenuates to read-only, `#3272`),
    /// op 7 `seal_write() -> 0 | -EACCES | -EBUSY` (`F_SEAL_WRITE` semantics, `#3272`).
    pub const SHARED_REGION: u32 = 4;
    /// `Post` — write-only notification doorbell backed by a `(u64 bits, u32 seq)` slot in a
    /// [`SHARED_REGION`] (`#1936`, split into its own interface in `#3263`):
    /// op 0 `signal() -> 0`, op 1 `close() -> 0`.
    pub const POST: u32 = 5;
    /// `Instantiator` — the §14 nesting primitive (`0..=6`, zero holes, `#3263`):
    /// op 0 `spawn(rec_ptr) -> child`, op 1 `join(child) -> (status, value)`,
    /// op 2 `poll(child) -> 0|1|2|-EBADF`, op 3 `detach(child) -> 0|-EBADF`,
    /// op 4 `kill(child) -> 0|-EBADF`, op 5 `child_offer(child, export_idx) -> handle|-errno`,
    /// op 6 `grant(child, handle) -> child_handle|-errno`.
    pub const INSTANTIATOR: u32 = 6;
    /// `ModuleLoader` — promote guest bytes to a verified [`CODE`] handle:
    /// op 0 `from_bytes(ptr, len) -> code_handle | -errno`.
    pub const MODULE_LOADER: u32 = 7;
    /// `Code` — unified inert verified code handle (`#1231`, `#3263`, merging `Module` + `JitCode`,
    /// plus Stage 4 `CompiledLibrary` `#3273`):
    /// op 0 `window() -> size_log2 | -EINVAL`,
    /// op 1 `unbound(grants_ptr, grants_n, buf, cap) -> len | 0 | -errno`.
    pub const CODE: u32 = 8;
    /// `Jit` — guest-driven JIT capability (§22):
    /// op 0 `compile(ptr, len) -> code_handle`, op 1 `invoke(code_handle, args...) -> results...`,
    /// op 2 `release(code_handle) -> 0`, op 3 `install(code_handle) -> slot`,
    /// op 4 `uninstall(slot) -> 0`, op 5 `compile_linked(ir, ir_len, sym, sym_len) -> code_handle`,
    /// op 6 `unit_info(ir, ir_len, buf, cap) -> len`,
    /// op 7 `link_library(code_handle, sym, sym_len) -> code_handle` (`#3273`),
    /// op 8 `compact() -> reclaimed_units` (`#3325`).
    pub const JIT: u32 = 9;
    /// `Budget` — 3-dimension durable budget tree node + D66 lanes (`0`=fuel, `1`=mem, `2`=tasks,
    /// `3`=lanes; `#3187` decision 7, `#3263`):
    /// op 0 `split(fuel, mem, tasks[, lanes]) -> handle`,
    /// op 1 `read(field) -> room`,
    /// op 2 `transfer(dst, fuel, mem, tasks[, lanes]) -> 0`,
    /// op 3 `close() -> 0`.
    pub const BUDGET: u32 = 10;
    /// `FreezeAuthority` — inert capability authorizing snapshot/freeze over detached children
    /// (INVARIANTS #14 R1).
    pub const FREEZE_AUTHORITY: u32 = 11;
    /// `Attester` — delegated path-scoped interface trust authority (`#3263`, Invariants #3 & #10):
    /// op 0 `attest(handle, path_ptr, path_len) -> attested_handle | -errno`,
    /// op 1 `narrow(patterns_ptr, patterns_len) -> sub_attester | -errno`,
    /// op 2 `patterns(buf_ptr, buf_cap) -> len | -EFAULT`,
    /// op 3 `covers(path_ptr, path_len) -> 0 | 1 | -errno`.
    pub const ATTESTER: u32 = 12;
    /// Base of the unified **non-builtin / structural interface id space** (IMPORTS.md §3.2,
    /// D59, `#3263`). Both host-provided and parent-provided non-builtin interfaces live here so
    /// a domain cannot distinguish host vs parent origin by `type_id`:
    /// - `GUEST_IMPL_BASE` (`0x1000_0000`) is the generic dynamic-dispatch id used by
    ///   `__vm_host_call` and un-vtabled host capabilities;
    /// - structurally interned interfaces (`IfaceInterner`, both host `HostVtable` and guest
    ///   `PureOffer`/`AnimatedOffer`/`LiveOffer`) are assigned ids starting at
    ///   `GUEST_IMPL_BASE + 1`.
    pub const GUEST_IMPL_BASE: u32 = 0x1000_0000;
}

/// True when `type_id` belongs to the unified non-builtin / structural interface id space
/// (`[cap_id::GUEST_IMPL_BASE, CAP_DYN_TYPE_ID)`), shared identically by host-provided and
/// parent-provided interfaces (`#3263`).
#[inline]
pub const fn is_non_builtin_iface(type_id: u32) -> bool {
    type_id >= cap_id::GUEST_IMPL_BASE && type_id < CAP_DYN_TYPE_ID
}

/// Bitmask flags for `Instantiator` op 7 (`freeze_child`, `#3548`).
pub mod instantiator_freeze_flags {
    /// Terminal freeze: quiesce, capture, write artifact, and stop/reap the child domain.
    /// When cleared, captures a live checkpoint and resumes the child cleanly.
    pub const STOP: u64 = 1 << 0;
    /// Incremental delta checkpoint (`TAG_DELTA_BASE`): `base_digest_ptr` points to the 32-byte
    /// BLAKE3 digest of the child's previous checkpoint. Returns `-ENOENT` if no matching base
    /// checkpoint is tracked for this child.
    pub const DELTA: u64 = 1 << 1;
    /// Revoke cut-external `SharedRegion`s (`Arc::strong_count > cut_refs`) instead of refusing
    /// the cut with `NonDurable`: their handles thaw as spent (`-EBADF`) and their mapped VA pages
    /// are serialized as unmapped (`PageSnapState::Unmapped`).
    pub const REVOKE_EXTERNAL_REGIONS: u64 = 1 << 2;
    /// Mask of all valid flag bits (any unknown bit returns `-EINVAL` fail-closed).
    pub const VALID_MASK: u64 = STOP | DELTA | REVOKE_EXTERNAL_REGIONS;
}

/// The shape of each op an engine serves in its own arm rather than through the host's dispatch:
/// the scalar-int argument prefix it reads and the results it answers. Every engine checks the
/// declared signature against this table before running the op ([`served_shape_ok`]), and a call
/// that doesn't match traps `CapFault`, as a call on an unknown `Instantiator` op does (#2066,
/// #2361, `#3263`).
///
/// | type | op | | args | results |
/// |---|---|---|---|---|
/// | Instantiator | 0 | `spawn` | record pointer ([`SpawnRec`]) | child or `-errno` |
/// | Instantiator | 1 | `join` | child | status, value: `(0, first result)`, `(trap_code, 0)`, or `(-EBADF, 0)` |
/// | Instantiator | 2, 3, 4 | `poll`, `detach`, `kill` | child | i32, or `-EBADF` for a spent child |
/// | Instantiator | 5 | `child_offer` | child, export | handle or `-errno` |
/// | Instantiator | 6 | `grant` | child, handle, name_ptr, name_len | handle or `-errno` |
/// | Instantiator | 7 | `freeze_child` | child, flags, base_digest_ptr, out_region_h, out_off, out_cap | bytes_written or `-errno` |
/// | Instantiator | 8 | `thaw_child` | record pointer ([`SpawnRec`]), artifact_region_h, artifact_off, artifact_len | child or `-errno` |
/// | Instantiator | 9 | `pause_child` | child, paused | `0` or `-errno` |
/// | Jit | 3, 4 | `install`, `uninstall` | code handle, or slot | slot or `-errno`, or `0` or `-EINVAL` |
/// | Jit | 8 | `compact` | | reclaimed unit count |
/// | Code | 1 | `unbound` | grants ptr and count, buf, cap | name length, `0`, or `-EFAULT` |
/// | self | 9..=12, 14 | `svc.wait`, `clone_caller`, `reap`, `fuel.remaining`, `pipe` | | i64 |
/// | self | 13 | `exec_module` | code, grants ptr and count, entry, size_log2 | `-errno` |
/// | self | 16 | `svc_notify` | post handle (or `-1` to clear) | `0` or `-errno` |
/// | self | 17 | `fiber_notify` | post handle (or `-1` to clear) | `0` or `-errno` |
/// | self | 18 | `fiber_ready_pop` | | fiber handle or `-1` |
#[inline]
pub fn served_contract(type_id: u32, op: u32) -> Option<(&'static [ValType], &'static [ValType])> {
    use ValType::{I32, I64};
    match (type_id, op) {
        (cap_id::INSTANTIATOR, 0) => Some((&[I64], &[I32])),
        (cap_id::INSTANTIATOR, 1) => Some((&[I32], &[I64, I64])),
        (cap_id::INSTANTIATOR, 2..=4) => Some((&[I32], &[I32])),
        (cap_id::INSTANTIATOR, 5) => Some((&[I32, I64], &[I32])),
        (cap_id::INSTANTIATOR, 6) => Some((&[I32, I64, I64, I64], &[I32])),
        (cap_id::INSTANTIATOR, 7) => Some((&[I32, I64, I64, I32, I64, I64], &[I64])),
        (cap_id::INSTANTIATOR, 8) => Some((&[I64, I32, I64, I64], &[I32])),
        (cap_id::INSTANTIATOR, 9) => Some((&[I32, I32], &[I32])),
        (cap_id::JIT, 3 | 4) => Some((&[I64], &[I64])),
        (cap_id::JIT, 8) => Some((&[], &[I64])),
        (cap_id::CODE, 1) => Some((&[I64; 4], &[I64])),
        (
            CAP_SELF_TYPE_ID,
            self_op::SVC_WAIT
            | self_op::CLONE_CALLER
            | self_op::REAP
            | self_op::FUEL_REMAINING
            | self_op::PIPE
            | self_op::FIBER_READY_POP,
        ) => Some((&[], &[I64])),
        (CAP_SELF_TYPE_ID, self_op::EXEC_MODULE) => Some((&[I64; 5], &[I64])),
        (CAP_SELF_TYPE_ID, self_op::SVC_NOTIFY | self_op::FIBER_NOTIFY) => Some((&[I32], &[I32])),
        _ => None,
    }
}

/// Whether every engine lets a `call.cap` of `(type_id, op)` declared as `sig` run. One of an op
/// [`served_contract`] names must match its contract. Any other runs on the host's dispatch, which
/// takes any shape, save an Instantiator op: none but the named ones is live. Width-tolerant: an
/// `i32` or an `i64` matches either, since every engine reads an arg as an `i64` and coerces a
/// result to its declared type (a chibicc guest widens every scalar to `i64`). Args past the
/// contract's prefix are tolerated: an op reads some only when present.
pub fn served_shape_ok(type_id: u32, op: u32, sig: &FuncType) -> bool {
    let int = |t: &ValType| matches!(t, ValType::I32 | ValType::I64);
    match served_contract(type_id, op) {
        Some((args, results)) => {
            sig.params.len() >= args.len()
                && sig.params[..args.len()].iter().all(int)
                && sig.results.len() == results.len()
                && sig.results.iter().all(int)
        }
        None => type_id != cap_id::INSTANTIATOR,
    }
}

/// Guest-facing **errno values** — the negative `-errno` a fallible capability op returns on its
/// own error path (INVARIANTS #5: "errors are values"). **One definition** here, in the wire-IR
/// crate every host crate already depends on, so the values and their **sign** cannot drift between
/// the servicers (temen-fs, temen-exec, temen-posix), the runtime (temen-interp), the embedder (temen-run),
/// and the JIT thunks (temen-jit). The convention is **negative**: this is what crosses the ABI, since
/// the runtime sign-tests a result as `handle | -errno` (a negative i64 is an error, a non-negative
/// one a value — the invariant-11 packing). Standard Linux numeric values, negated. Moved here from
/// the six crates that each defined their own copy, 2026-08-18 (#905). The guest-side mirrors in
/// `temen-llvm/rust-temen/*-imp.rs` are a separate compilation universe (guest code cannot link this
/// crate) and keep their own copies, citing this module as the authority.
pub mod errno {
    /// Operation not permitted.
    pub const EPERM: i64 = -1;
    /// No such file or directory.
    pub const ENOENT: i64 = -2;
    /// No such process (a pid the table does not know).
    pub const ESRCH: i64 = -3;
    /// Interrupted by a delivered signal (#796 — a blocking op woken by a signal).
    pub const EINTR: i64 = -4;
    /// Argument list too long: `execve`'s argv+envp do not fit the powerbox args region (#1609), or
    /// the image declares a window larger than the caller's — checked and refused, never truncated.
    pub const E2BIG: i64 = -7;
    /// Exec format error: `execve` of a file that is not a module the loader accepts (#763 — the
    /// bytes do not decode and verify).
    pub const ENOEXEC: i64 = -8;
    /// Bad file descriptor / handle.
    pub const EBADF: i64 = -9;
    /// No child processes (`wait`/`reap` for a pid that is not a live child).
    pub const ECHILD: i64 = -10;
    /// Try again — would block a cooperative guest (empty socket/pipe read, etc.).
    pub const EAGAIN: i64 = -11;
    /// Out of memory — a resource quota was exhausted (e.g. the JIT compile budget).
    pub const ENOMEM: i64 = -12;
    /// Permission denied.
    pub const EACCES: i64 = -13;
    /// Bad address — a buffer not fully within the guest window.
    pub const EFAULT: i64 = -14;
    /// Device or resource busy — a `SharedRegion` closed while the caller's window still maps it
    /// (#2358).
    pub const EBUSY: i64 = -16;
    /// File exists (`mkdir`/`rename` onto an existing path).
    pub const EEXIST: i64 = -17;
    /// Not a directory (`opendir`/dir op on a regular file).
    pub const ENOTDIR: i64 = -20;
    /// Is a directory: an op that writes a file was given a directory (`replace`, #2510).
    pub const EISDIR: i64 = -21;
    /// Invalid argument.
    pub const EINVAL: i64 = -22;
    /// Too many open files — the handle table is full (§3c).
    pub const EMFILE: i64 = -24;
    /// Inappropriate ioctl for device — a `tc*` op on a non-terminal fd (#798).
    pub const ENOTTY: i64 = -25;
    /// No space left — no free table slot (e.g. the JIT install table is full).
    pub const ENOSPC: i64 = -28;
    /// Illegal seek (`lseek` on a pipe/stdio fd).
    pub const ESPIPE: i64 = -29;
    /// Too many links: `replace` refuses a file with other hard links, which replacing it would
    /// part from them (#2510).
    pub const EMLINK: i64 = -31;
    /// Broken pipe — write to a pipe whose read end is fully closed (FORK.md §8.6).
    pub const EPIPE: i64 = -32;
    /// Result too large for the caller's buffer (`getcwd`).
    pub const ERANGE: i64 = -34;
    /// Function not implemented — no embedder-wired delegate (fail closed).
    pub const ENOSYS: i64 = -38;
    /// Directory not empty (`rmdir` on a non-empty directory).
    pub const ENOTEMPTY: i64 = -39;
    /// Too many levels of symbolic links: a path's links chain past the limit (40, Linux's).
    pub const ELOOP: i64 = -40;
    /// Socket operation on a non-socket fd.
    pub const ENOTSOCK: i64 = -88;
    /// Address already in use (loopback port another listener holds).
    pub const EADDRINUSE: i64 = -98;
    /// Connection refused (no listener, or no delegate beyond loopback).
    pub const ECONNREFUSED: i64 = -111;
}

/// One entry of a JIT window's **page map** (`temen_interp::CapPageMap`): host page index → its
/// state, absent ⇒ the region default (read-write in the backed prefix, unmapped in the reserved
/// tail). One definition for the readers: the flat-window backend that writes them
/// (`temen_run::MprotectWindow`), the durable capture that turns them into a snapshot's page map
/// (`temen_interp::Host::capture_window_layout`), and the JIT's fork copy (`temen_jit`).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum PageState {
    /// Committed read-write.
    Rw,
    /// Committed read-only.
    Ro,
    /// Inaccessible — an `unmap` (zeroed) or a `protect(none)` (contents kept). In the reserved tail
    /// only the latter: an unmapped tail page is absent, so a tail `Unmapped` page is memory the
    /// window still holds, which its budget pays for (#1909).
    Unmapped,
    /// A §13 `SharedRegion` alias: the page *is* the bytes at `off` in the host's region `region`,
    /// so it cannot be copied into a private duplicate (a fork refuses the window, as the
    /// interpreter's does), and a freeze names the region rather than taking the page's bytes
    /// (#2025).
    Backed {
        region: u32,
        off: u64,
        writable: bool,
    },
}

impl PageState {
    /// The page's entry in a demand-paged JIT child's access table (#2164): [`PAGE_READ`] when
    /// guest code may load from the page, with [`PAGE_WRITE`] when it may store to it too.
    pub fn access(self) -> u8 {
        match self {
            PageState::Rw | PageState::Backed { writable: true, .. } => PAGE_READ | PAGE_WRITE,
            PageState::Ro
            | PageState::Backed {
                writable: false, ..
            } => PAGE_READ,
            PageState::Unmapped => 0,
        }
    }
}

/// #2164 — a demand-paged Cranelift JIT child's **access table**: one byte per page of its declared
/// window, which its code tests before each access, and which mirrors the window's page map. The
/// bit a load needs.
pub const PAGE_READ: u8 = 1;
/// The bit a store needs (see [`PAGE_READ`]).
pub const PAGE_WRITE: u8 = 2;

/// The **trap wire code** (#1735): how every engine, thunk and embedder status says *which* trap
/// ended a run. One numbering, here — the wire-IR crate every engine already depends on — as
/// [`errno`] is for error values: the interpreters' `Trap::code`/`Trap::from_code`, the Cranelift
/// JIT's `TrapKind` and trap cell, the host thunks that carry a `Trap` into that cell, the wasm-JIT's
/// `env.trap` codes, the snapshot codec (#1674) and the browser's run status all use these values,
/// so a trap crosses any of those boundaries unchanged. They were four encodings before, two of which
/// collided (the wasm-JIT's 1/2/3 meant DivByZero/IntOverflow/BadConversion to the JIT), and the
/// Cranelift cap thunk collapsed every host trap to `CAP_FAULT` (#1573).
///
/// A code is an `i64`: the kind in the low 32 bits and, for [`EXIT`] alone, the guest's exit status
/// in the high 32 ([`exit`]). `0` is "no trap". Values are append-only (they ride artifacts).
pub mod trap_code {
    /// Integer division or remainder by zero.
    pub const DIV_BY_ZERO: i64 = 1;
    /// Signed division overflow (`MIN / -1`).
    pub const INT_OVERFLOW: i64 = 2;
    /// A float→int conversion out of range (or NaN).
    pub const BAD_CONVERSION: i64 = 3;
    /// An `unreachable` terminator was executed.
    pub const UNREACHABLE: i64 = 4;
    /// A `call.dyn` whose callee's type does not match.
    pub const INDIRECT_CALL_TYPE: i64 = 5;
    /// A forged, closed or wrong-type capability handle (§3c).
    pub const CAP_FAULT: i64 = 6;
    /// The guest chose to exit; the status rides the high 32 bits ([`exit`]).
    pub const EXIT: i64 = 7;
    /// A memory access outside the window or against its protection (§4/§5).
    pub const MEMORY_FAULT: i64 = 8;
    /// A §12 fiber operation failed (forged/dead handle, root `suspend`, fiber bomb).
    pub const FIBER_FAULT: i64 = 9;
    /// A §12 thread operation failed (forged/joined handle, thread bomb), or a domain deadlock.
    pub const THREAD_FAULT: i64 = 10;
    /// The host bounded the run (fuel exhausted, or the kill-path interrupt).
    pub const OUT_OF_FUEL: i64 = 11;
    /// Structurally invalid in a way a verified module never is (a stale `longjmp` token).
    pub const MALFORMED: i64 = 12;
    /// The guest's control stack overflowed.
    pub const STACK_OVERFLOW: i64 = 13;
    /// Reserved, JIT-internal: the root completed and the domain is being torn down. Never surfaced.
    pub const DOMAIN_DONE: i64 = 14;
    /// Reserved, JIT-internal: a host thunk unwound the run on the host's behalf (`execve`).
    pub const HOST_UNWIND: i64 = 15;
    /// Reserved, JIT-internal: a function the Cranelift JIT compiled during the run failed to
    /// compile (#2594). The run returns the compile's error. Never surfaced to a guest.
    pub const COMPILE_FAILED: i64 = 16;
    /// Terminated externally by a fatal signal or `DomainControl::kill()` (distinct from `OUT_OF_FUEL`).
    pub const KILLED: i64 = 17;
    /// Reserved, JIT-internal: cold-path freeze/fork unwind capturing canonical `FrameSnap` frames
    /// (`#3319`). Never surfaced to a guest as a trap.
    pub const FREEZE: i64 = 18;

    /// The code for an exit with guest status `status`.
    pub const fn exit(status: i32) -> i64 {
        EXIT | ((status as u32 as i64) << 32)
    }
}

/// SSA value types. `i8`/`i16` are memory access *widths*, not value types (§3a).
/// `v128` is the fixed-128 SIMD vector (§17/D58): a first-class value carrying 16
/// raw bytes whose lane interpretation is per-op, never per-value.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug, Hash)]
pub enum ValType {
    I32,
    I64,
    F32,
    F64,
    V128,
    /// An opaque 64-bit **reference** (§GC.md §6 forward-compat reservation). Reserved now so
    /// future *precise* GC (stack maps + value-location metadata) can name pointer-typed slots
    /// without a format break. Today it is a pure reservation: no instruction produces a `ref`
    /// literal, and wherever a `ref` value does flow (a `ref`-typed param/result/block-arg) it is
    /// indistinguishable from an `i64` — it lowers as `i64` in the JIT and as the opaque
    /// `Value::Ref` in the interp. Conservative GC needs none of this; it scans raw words.
    Ref,
    /// A **capability handle** slot (IMPORTS.md §3.5, wire v7 reservation). In guest code it is
    /// indistinguishable from an `i32` (the packed `(generation, slot)` handle value) and lowers
    /// exactly as `i32` everywhere. The marker exists for *boundaries*: a `cap`-declared
    /// parameter or result tells the host to translate the handle between domains (resolve in
    /// the sender's table, re-grant into the receiver's) — the guest↔guest half of "objects are
    /// arguments". Translation machinery is the recorded follow-up; today this is a pure
    /// reservation, like [`ValType::Ref`].
    Cap,
}

/// A runtime value. Mirrors [`ValType`].
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Value {
    I32(i32),
    I64(i64),
    F32(f32),
    F64(f64),
    /// A `v128` SIMD vector (§17/D58): 16 raw little-endian bytes. Lane interpretation is
    /// per-op, never per-value — so the value carries only the bytes.
    V128([u8; 16]),
    /// An opaque 64-bit `ref` (GC.md §6 forward-compat reservation). Operationally identical to
    /// `I64` — a distinct variant only so type confusion is compile-caught; it carries raw bits.
    Ref(u64),
}

/// A guest memory access event reported by memory-access hooks (`temen-opt` W3 instrumentation
/// pass / `Instance::with_mem_hooks`). Carries raw pre-confinement addresses.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum MemEvent {
    Load { addr: u64, width: u32 },
    Store { addr: u64, width: u32 },
    AtomicLoad { addr: u64, width: u32 },
    AtomicStore { addr: u64, width: u32 },
    AtomicRmw { addr: u64, width: u32 },
    AtomicCmpxchg { addr: u64, width: u32 },
    Copy { dst: u64, src: u64, len: u64 },
    Fill { dst: u64, len: u64 },
}

impl ValType {
    /// Stable text token (the text form is 1:1 with the binary, §3a).
    pub fn as_str(self) -> &'static str {
        match self {
            ValType::I32 => "i32",
            ValType::I64 => "i64",
            ValType::F32 => "f32",
            ValType::F64 => "f64",
            ValType::V128 => "v128",
            ValType::Ref => "ref",
            ValType::Cap => "cap",
        }
    }

    /// Parse a type token, if recognized.
    #[allow(clippy::should_implement_trait)] // `Option` return, not `FromStr`'s `Result`
    pub fn from_str(s: &str) -> Option<ValType> {
        Some(match s {
            "i32" => ValType::I32,
            "i64" => ValType::I64,
            "f32" => ValType::F32,
            "f64" => ValType::F64,
            "v128" => ValType::V128,
            "ref" => ValType::Ref,
            "cap" => ValType::Cap,
            _ => return None,
        })
    }
}

/// A `v128` **lane shape** (§17/D58): how a 16-byte vector is split into typed lanes
/// for one op. The shape is carried by the op, never by the `v128` value itself — the
/// same bytes are reinterpreted per instruction, exactly like hardware SIMD.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum VShape {
    I8x16,
    I16x8,
    I32x4,
    I64x2,
    F32x4,
    F64x2,
}

impl VShape {
    pub const ALL: [VShape; 6] = [
        VShape::I8x16,
        VShape::I16x8,
        VShape::I32x4,
        VShape::I64x2,
        VShape::F32x4,
        VShape::F64x2,
    ];
    /// Number of lanes.
    pub fn lanes(self) -> u8 {
        match self {
            VShape::I8x16 => 16,
            VShape::I16x8 => 8,
            VShape::I32x4 | VShape::F32x4 => 4,
            VShape::I64x2 | VShape::F64x2 => 2,
        }
    }
    /// Lane width in bytes.
    pub fn lane_bytes(self) -> u32 {
        match self {
            VShape::I8x16 => 1,
            VShape::I16x8 => 2,
            VShape::I32x4 | VShape::F32x4 => 4,
            VShape::I64x2 | VShape::F64x2 => 8,
        }
    }
    /// Whether the lanes are floating-point.
    pub fn is_float(self) -> bool {
        matches!(self, VShape::F32x4 | VShape::F64x2)
    }
    /// The **scalar** value type a lane extracts to / splats from / replaces with.
    /// Narrow integer lanes (`i8`/`i16`) widen to `i32` (the lane scalar is an `i32`),
    /// matching the wasm/hardware convention.
    pub fn lane_val(self) -> ValType {
        match self {
            VShape::I8x16 | VShape::I16x8 | VShape::I32x4 => ValType::I32,
            VShape::I64x2 => ValType::I64,
            VShape::F32x4 => ValType::F32,
            VShape::F64x2 => ValType::F64,
        }
    }
    pub fn name(self) -> &'static str {
        match self {
            VShape::I8x16 => "i8x16",
            VShape::I16x8 => "i16x8",
            VShape::I32x4 => "i32x4",
            VShape::I64x2 => "i64x2",
            VShape::F32x4 => "f32x4",
            VShape::F64x2 => "f64x2",
        }
    }
    pub fn index(self) -> u8 {
        Self::ALL.iter().position(|&o| o == self).unwrap() as u8
    }
    pub fn from_index(i: u8) -> Option<VShape> {
        Self::ALL.get(i as usize).copied()
    }
    pub fn from_name(s: &str) -> Option<VShape> {
        Self::ALL.iter().copied().find(|o| o.name() == s)
    }

    /// The integer shape with **half** the lane width (and twice the lanes): `i16x8`→`i8x16`,
    /// `i32x4`→`i16x8`, `i64x2`→`i32x4`. `None` for `i8x16` and the float shapes. The source of a
    /// widen / the result of a narrow.
    pub fn narrower(self) -> Option<VShape> {
        match self {
            VShape::I16x8 => Some(VShape::I8x16),
            VShape::I32x4 => Some(VShape::I16x8),
            VShape::I64x2 => Some(VShape::I32x4),
            _ => None,
        }
    }

    /// The integer shape with **double** the lane width: `i8x16`→`i16x8`, `i16x8`→`i32x4`,
    /// `i32x4`→`i64x2`. `None` for `i64x2` and the float shapes. The result of a widen / the source
    /// of a narrow.
    pub fn wider(self) -> Option<VShape> {
        match self {
            VShape::I8x16 => Some(VShape::I16x8),
            VShape::I16x8 => Some(VShape::I32x4),
            VShape::I32x4 => Some(VShape::I64x2),
            _ => None,
        }
    }
}

/// Lane-wise binary integer ops on a `v128` (§17). Defined for every integer [`VShape`]
/// (the JIT may lower a shape to several instructions — e.g. `i64x2.mul` — but the lane
/// semantics are always total). Wrapping arithmetic; shifts take the scalar amount mod
/// the lane bit-width.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum VIntBinOp {
    Add,
    Sub,
    Mul,
    MinS,
    MinU,
    MaxS,
    MaxU,
}

impl VIntBinOp {
    pub const ALL: [VIntBinOp; 7] = [
        VIntBinOp::Add,
        VIntBinOp::Sub,
        VIntBinOp::Mul,
        VIntBinOp::MinS,
        VIntBinOp::MinU,
        VIntBinOp::MaxS,
        VIntBinOp::MaxU,
    ];
    pub fn name(self) -> &'static str {
        match self {
            VIntBinOp::Add => "add",
            VIntBinOp::Sub => "sub",
            VIntBinOp::Mul => "mul",
            VIntBinOp::MinS => "min_s",
            VIntBinOp::MinU => "min_u",
            VIntBinOp::MaxS => "max_s",
            VIntBinOp::MaxU => "max_u",
        }
    }
    pub fn index(self) -> u8 {
        Self::ALL.iter().position(|&o| o == self).unwrap() as u8
    }
    pub fn from_index(i: u8) -> Option<VIntBinOp> {
        Self::ALL.get(i as usize).copied()
    }
    pub fn from_name(s: &str) -> Option<VIntBinOp> {
        Self::ALL.iter().copied().find(|o| o.name() == s)
    }
}

/// Lane-wise integer **comparison** ops on a `v128` (§17): each lane yields an all-ones (true) or
/// all-zeros (false) mask of the lane width, so the result is a `v128`. `s`/`u` select signed vs
/// unsigned lane ordering (`Eq`/`Ne` are sign-agnostic). Defined for every integer [`VShape`] — the
/// wasm spec omits unsigned `i64x2` compares, but the op set is total and the transpiler only emits
/// the shapes wasm defines.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum VICmpOp {
    Eq,
    Ne,
    LtS,
    LtU,
    GtS,
    GtU,
    LeS,
    LeU,
    GeS,
    GeU,
}

impl VICmpOp {
    pub const ALL: [VICmpOp; 10] = [
        VICmpOp::Eq,
        VICmpOp::Ne,
        VICmpOp::LtS,
        VICmpOp::LtU,
        VICmpOp::GtS,
        VICmpOp::GtU,
        VICmpOp::LeS,
        VICmpOp::LeU,
        VICmpOp::GeS,
        VICmpOp::GeU,
    ];
    pub fn name(self) -> &'static str {
        match self {
            VICmpOp::Eq => "eq",
            VICmpOp::Ne => "ne",
            VICmpOp::LtS => "lt_s",
            VICmpOp::LtU => "lt_u",
            VICmpOp::GtS => "gt_s",
            VICmpOp::GtU => "gt_u",
            VICmpOp::LeS => "le_s",
            VICmpOp::LeU => "le_u",
            VICmpOp::GeS => "ge_s",
            VICmpOp::GeU => "ge_u",
        }
    }
    pub fn index(self) -> u8 {
        Self::ALL.iter().position(|&o| o == self).unwrap() as u8
    }
    pub fn from_index(i: u8) -> Option<VICmpOp> {
        Self::ALL.get(i as usize).copied()
    }
    pub fn from_name(s: &str) -> Option<VICmpOp> {
        Self::ALL.iter().copied().find(|o| o.name() == s)
    }
}

/// Lane-wise **float** comparison ops on a `v128` (§17): each lane yields an all-ones (true) or
/// all-zeros (false) mask of the lane width → result `v128`. Defined for the float [`VShape`]s
/// (`f32x4`/`f64x2`). `eq`/`lt`/`gt`/`le`/`ge` are **ordered** (a NaN operand ⇒ false); `ne` is the
/// **unordered** negation (a NaN operand ⇒ true) — exactly the wasm (and Rust `==`/`!=`/`<`/…) rule.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum VFCmpOp {
    Eq,
    Ne,
    Lt,
    Gt,
    Le,
    Ge,
}

impl VFCmpOp {
    pub const ALL: [VFCmpOp; 6] = [
        VFCmpOp::Eq,
        VFCmpOp::Ne,
        VFCmpOp::Lt,
        VFCmpOp::Gt,
        VFCmpOp::Le,
        VFCmpOp::Ge,
    ];
    pub fn name(self) -> &'static str {
        match self {
            VFCmpOp::Eq => "eq",
            VFCmpOp::Ne => "ne",
            VFCmpOp::Lt => "lt",
            VFCmpOp::Gt => "gt",
            VFCmpOp::Le => "le",
            VFCmpOp::Ge => "ge",
        }
    }
    pub fn index(self) -> u8 {
        Self::ALL.iter().position(|&o| o == self).unwrap() as u8
    }
    pub fn from_index(i: u8) -> Option<VFCmpOp> {
        Self::ALL.get(i as usize).copied()
    }
    pub fn from_name(s: &str) -> Option<VFCmpOp> {
        Self::ALL.iter().copied().find(|o| o.name() == s)
    }
}

/// Lane-wise integer **shift** ops on a `v128` (§17): every lane is shifted by the **same** scalar
/// `i32` amount, taken **modulo the lane bit-width** (the wasm rule). `ShrS` is arithmetic
/// (sign-replicating); `Shl`/`ShrU` are logical. Defined for every integer [`VShape`].
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum VShiftOp {
    Shl,
    ShrS,
    ShrU,
}

impl VShiftOp {
    pub const ALL: [VShiftOp; 3] = [VShiftOp::Shl, VShiftOp::ShrS, VShiftOp::ShrU];
    pub fn name(self) -> &'static str {
        match self {
            VShiftOp::Shl => "shl",
            VShiftOp::ShrS => "shr_s",
            VShiftOp::ShrU => "shr_u",
        }
    }
    pub fn index(self) -> u8 {
        Self::ALL.iter().position(|&o| o == self).unwrap() as u8
    }
    pub fn from_index(i: u8) -> Option<VShiftOp> {
        Self::ALL.get(i as usize).copied()
    }
    pub fn from_name(s: &str) -> Option<VShiftOp> {
        Self::ALL.iter().copied().find(|o| o.name() == s)
    }
}

/// Lane-wise **unary** integer ops on a `v128` (§17): `Abs` (`|x|`, two's-complement, so
/// `abs(INT_MIN) == INT_MIN`, the wasm/hardware wrap) and `Neg` (`0 - x`, wrapping). `a`/result are
/// `v128`. Defined for every integer [`VShape`].
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum VIntUnOp {
    Abs,
    Neg,
}

impl VIntUnOp {
    pub const ALL: [VIntUnOp; 2] = [VIntUnOp::Abs, VIntUnOp::Neg];
    pub fn name(self) -> &'static str {
        match self {
            VIntUnOp::Abs => "abs",
            VIntUnOp::Neg => "neg",
        }
    }
    pub fn index(self) -> u8 {
        Self::ALL.iter().position(|&o| o == self).unwrap() as u8
    }
    pub fn from_index(i: u8) -> Option<VIntUnOp> {
        Self::ALL.get(i as usize).copied()
    }
    pub fn from_name(s: &str) -> Option<VIntUnOp> {
        Self::ALL.iter().copied().find(|o| o.name() == s)
    }
}

/// Lane-wise **saturating** add/sub on a `v128` (§17): a lane that would overflow clamps to the
/// lane's signed/unsigned min or max instead of wrapping. Defined **only for `i8x16`/`i16x8`** (the
/// wasm spec has no wider saturating add/sub) — the verifier rejects any other [`VShape`].
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum VSatBinOp {
    AddS,
    AddU,
    SubS,
    SubU,
}

impl VSatBinOp {
    pub const ALL: [VSatBinOp; 4] = [
        VSatBinOp::AddS,
        VSatBinOp::AddU,
        VSatBinOp::SubS,
        VSatBinOp::SubU,
    ];
    pub fn name(self) -> &'static str {
        match self {
            VSatBinOp::AddS => "add_sat_s",
            VSatBinOp::AddU => "add_sat_u",
            VSatBinOp::SubS => "sub_sat_s",
            VSatBinOp::SubU => "sub_sat_u",
        }
    }
    pub fn index(self) -> u8 {
        Self::ALL.iter().position(|&o| o == self).unwrap() as u8
    }
    pub fn from_index(i: u8) -> Option<VSatBinOp> {
        Self::ALL.get(i as usize).copied()
    }
    pub fn from_name(s: &str) -> Option<VSatBinOp> {
        Self::ALL.iter().copied().find(|o| o.name() == s)
    }
}

/// Lane **widening** (`extend`): take the low or high half of the source lanes and sign/zero-extend
/// each to twice the width. The result [`VShape`] is the wider one; the source is its [`VShape::narrower`].
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum VWidenOp {
    LowS,
    LowU,
    HighS,
    HighU,
}

impl VWidenOp {
    pub const ALL: [VWidenOp; 4] = [
        VWidenOp::LowS,
        VWidenOp::LowU,
        VWidenOp::HighS,
        VWidenOp::HighU,
    ];
    pub fn name(self) -> &'static str {
        match self {
            VWidenOp::LowS => "extend_low_s",
            VWidenOp::LowU => "extend_low_u",
            VWidenOp::HighS => "extend_high_s",
            VWidenOp::HighU => "extend_high_u",
        }
    }
    /// `(low_half, signed)`.
    pub fn parts(self) -> (bool, bool) {
        match self {
            VWidenOp::LowS => (true, true),
            VWidenOp::LowU => (true, false),
            VWidenOp::HighS => (false, true),
            VWidenOp::HighU => (false, false),
        }
    }
    pub fn index(self) -> u8 {
        Self::ALL.iter().position(|&o| o == self).unwrap() as u8
    }
    pub fn from_index(i: u8) -> Option<VWidenOp> {
        Self::ALL.get(i as usize).copied()
    }
    pub fn from_name(s: &str) -> Option<VWidenOp> {
        Self::ALL.iter().copied().find(|o| o.name() == s)
    }
}

/// Lane **narrowing**: take two source vectors (each the wider shape), saturate every lane to the
/// narrow width, and concatenate (`a`'s lanes then `b`'s). `S`/`U` pick the *saturation* range; the
/// source is always read as **signed** (the wasm rule). `i8x16`/`i16x8` results only.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum VNarrowOp {
    S,
    U,
}

impl VNarrowOp {
    pub const ALL: [VNarrowOp; 2] = [VNarrowOp::S, VNarrowOp::U];
    pub fn name(self) -> &'static str {
        match self {
            VNarrowOp::S => "narrow_s",
            VNarrowOp::U => "narrow_u",
        }
    }
    pub fn index(self) -> u8 {
        Self::ALL.iter().position(|&o| o == self).unwrap() as u8
    }
    pub fn from_index(i: u8) -> Option<VNarrowOp> {
        Self::ALL.get(i as usize).copied()
    }
    pub fn from_name(s: &str) -> Option<VNarrowOp> {
        Self::ALL.iter().copied().find(|o| o.name() == s)
    }
}

/// Lane **int↔float / float↔float conversions** (§17). Each is a whole-instruction mnemonic (the
/// source and result lane shapes differ, so unlike the lane-op families these don't share a
/// `shape.suffix` form). `a`/result are `v128`. `trunc_sat` is the non-trapping float→int (NaN→0,
/// clamp to the integer range); `demote`/`promote` change float width (low 2 lanes, high zeroed).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum VCvtOp {
    /// `f32x4.convert_i32x4_s`: each `i32` lane → `f32`.
    F32x4ConvertI32x4S,
    /// `f32x4.convert_i32x4_u`: each `u32` lane → `f32`.
    F32x4ConvertI32x4U,
    /// `i32x4.trunc_sat_f32x4_s`: each `f32` lane → saturating `i32`.
    I32x4TruncSatF32x4S,
    /// `i32x4.trunc_sat_f32x4_u`: each `f32` lane → saturating `u32`.
    I32x4TruncSatF32x4U,
    /// `f32x4.demote_f64x2_zero`: the two `f64` lanes → `f32` (lanes 0/1); lanes 2/3 = 0.
    F32x4DemoteF64x2Zero,
    /// `f64x2.promote_low_f32x4`: the low two `f32` lanes → `f64`.
    F64x2PromoteLowF32x4,
    /// `f64x2.convert_low_i32x4_s`: the low two `i32` lanes → `f64` (lanes 0/1).
    F64x2ConvertLowI32x4S,
    /// `f64x2.convert_low_i32x4_u`: the low two `u32` lanes → `f64` (lanes 0/1).
    F64x2ConvertLowI32x4U,
    /// `i32x4.trunc_sat_f64x2_s_zero`: the two `f64` lanes → saturating `i32` (lanes 0/1); 2/3 = 0.
    I32x4TruncSatF64x2SZero,
    /// `i32x4.trunc_sat_f64x2_u_zero`: the two `f64` lanes → saturating `u32` (lanes 0/1); 2/3 = 0.
    I32x4TruncSatF64x2UZero,
}

impl VCvtOp {
    pub const ALL: [VCvtOp; 10] = [
        VCvtOp::F32x4ConvertI32x4S,
        VCvtOp::F32x4ConvertI32x4U,
        VCvtOp::I32x4TruncSatF32x4S,
        VCvtOp::I32x4TruncSatF32x4U,
        VCvtOp::F32x4DemoteF64x2Zero,
        VCvtOp::F64x2PromoteLowF32x4,
        VCvtOp::F64x2ConvertLowI32x4S,
        VCvtOp::F64x2ConvertLowI32x4U,
        VCvtOp::I32x4TruncSatF64x2SZero,
        VCvtOp::I32x4TruncSatF64x2UZero,
    ];
    pub fn name(self) -> &'static str {
        match self {
            VCvtOp::F32x4ConvertI32x4S => "f32x4.convert_i32x4_s",
            VCvtOp::F32x4ConvertI32x4U => "f32x4.convert_i32x4_u",
            VCvtOp::I32x4TruncSatF32x4S => "i32x4.trunc_sat_f32x4_s",
            VCvtOp::I32x4TruncSatF32x4U => "i32x4.trunc_sat_f32x4_u",
            VCvtOp::F32x4DemoteF64x2Zero => "f32x4.demote_f64x2_zero",
            VCvtOp::F64x2PromoteLowF32x4 => "f64x2.promote_low_f32x4",
            VCvtOp::F64x2ConvertLowI32x4S => "f64x2.convert_low_i32x4_s",
            VCvtOp::F64x2ConvertLowI32x4U => "f64x2.convert_low_i32x4_u",
            VCvtOp::I32x4TruncSatF64x2SZero => "i32x4.trunc_sat_f64x2_s_zero",
            VCvtOp::I32x4TruncSatF64x2UZero => "i32x4.trunc_sat_f64x2_u_zero",
        }
    }
    pub fn index(self) -> u8 {
        Self::ALL.iter().position(|&o| o == self).unwrap() as u8
    }
    pub fn from_index(i: u8) -> Option<VCvtOp> {
        Self::ALL.get(i as usize).copied()
    }
    pub fn from_name(s: &str) -> Option<VCvtOp> {
        Self::ALL.iter().copied().find(|o| o.name() == s)
    }
}

/// Lane-wise **pseudo** min/max on a float `v128` (§17). Unlike the IEEE [`VFloatBinOp::Min`]/`Max`,
/// these are the wasm `pmin`/`pmax`: a plain compare-and-select — `pmin(a,b) = b < a ? b : a`,
/// `pmax(a,b) = a < b ? b : a` — so a NaN operand (and `±0`) follow the select, not IEEE rules.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum VPMinMaxOp {
    Pmin,
    Pmax,
}

impl VPMinMaxOp {
    pub const ALL: [VPMinMaxOp; 2] = [VPMinMaxOp::Pmin, VPMinMaxOp::Pmax];
    pub fn name(self) -> &'static str {
        match self {
            VPMinMaxOp::Pmin => "pmin",
            VPMinMaxOp::Pmax => "pmax",
        }
    }
    pub fn index(self) -> u8 {
        Self::ALL.iter().position(|&o| o == self).unwrap() as u8
    }
    pub fn from_index(i: u8) -> Option<VPMinMaxOp> {
        Self::ALL.get(i as usize).copied()
    }
    pub fn from_name(s: &str) -> Option<VPMinMaxOp> {
        Self::ALL.iter().copied().find(|o| o.name() == s)
    }
}

/// Lane-wise binary float ops on a `v128` (§17, IEEE 754, no traps). `Min`/`Max` are the
/// IEEE `minimum`/`maximum` (NaN-propagating, `-0 < +0`) matching the scalar [`FBinOp`].
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum VFloatBinOp {
    Add,
    Sub,
    Mul,
    Div,
    Min,
    Max,
}

impl VFloatBinOp {
    pub const ALL: [VFloatBinOp; 6] = [
        VFloatBinOp::Add,
        VFloatBinOp::Sub,
        VFloatBinOp::Mul,
        VFloatBinOp::Div,
        VFloatBinOp::Min,
        VFloatBinOp::Max,
    ];
    pub fn name(self) -> &'static str {
        match self {
            VFloatBinOp::Add => "add",
            VFloatBinOp::Sub => "sub",
            VFloatBinOp::Mul => "mul",
            VFloatBinOp::Div => "div",
            VFloatBinOp::Min => "min",
            VFloatBinOp::Max => "max",
        }
    }
    pub fn index(self) -> u8 {
        Self::ALL.iter().position(|&o| o == self).unwrap() as u8
    }
    pub fn from_index(i: u8) -> Option<VFloatBinOp> {
        Self::ALL.get(i as usize).copied()
    }
    pub fn from_name(s: &str) -> Option<VFloatBinOp> {
        Self::ALL.iter().copied().find(|o| o.name() == s)
    }
}

/// Lane-wise unary float ops on a `v128` (§17, IEEE 754, no traps).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum VFloatUnOp {
    Abs,
    Neg,
    Sqrt,
    Ceil,
    Floor,
    Trunc,
    Nearest,
}

impl VFloatUnOp {
    // Appended (not reordered) so the binary `index` of Abs/Neg/Sqrt stays stable.
    pub const ALL: [VFloatUnOp; 7] = [
        VFloatUnOp::Abs,
        VFloatUnOp::Neg,
        VFloatUnOp::Sqrt,
        VFloatUnOp::Ceil,
        VFloatUnOp::Floor,
        VFloatUnOp::Trunc,
        VFloatUnOp::Nearest,
    ];
    pub fn name(self) -> &'static str {
        match self {
            VFloatUnOp::Abs => "abs",
            VFloatUnOp::Neg => "neg",
            VFloatUnOp::Sqrt => "sqrt",
            VFloatUnOp::Ceil => "ceil",
            VFloatUnOp::Floor => "floor",
            VFloatUnOp::Trunc => "trunc",
            VFloatUnOp::Nearest => "nearest",
        }
    }
    pub fn index(self) -> u8 {
        Self::ALL.iter().position(|&o| o == self).unwrap() as u8
    }
    pub fn from_index(i: u8) -> Option<VFloatUnOp> {
        Self::ALL.get(i as usize).copied()
    }
    pub fn from_name(s: &str) -> Option<VFloatUnOp> {
        Self::ALL.iter().copied().find(|o| o.name() == s)
    }
}

/// Whole-vector bitwise binary ops on a `v128` (§17). Shape-agnostic — they operate on
/// all 128 bits regardless of lane interpretation. `AndNot` is `a & !b`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum VBitBinOp {
    And,
    Or,
    Xor,
    AndNot,
}

impl VBitBinOp {
    pub const ALL: [VBitBinOp; 4] = [
        VBitBinOp::And,
        VBitBinOp::Or,
        VBitBinOp::Xor,
        VBitBinOp::AndNot,
    ];
    pub fn name(self) -> &'static str {
        match self {
            VBitBinOp::And => "and",
            VBitBinOp::Or => "or",
            VBitBinOp::Xor => "xor",
            VBitBinOp::AndNot => "andnot",
        }
    }
    pub fn index(self) -> u8 {
        Self::ALL.iter().position(|&o| o == self).unwrap() as u8
    }
    pub fn from_index(i: u8) -> Option<VBitBinOp> {
        Self::ALL.get(i as usize).copied()
    }
    pub fn from_name(s: &str) -> Option<VBitBinOp> {
        Self::ALL.iter().copied().find(|o| o.name() == s)
    }
}

/// Consolidated unary `v128 -> v128` SIMD op (`#3491`).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum VUnOp {
    /// Lane-wise integer unary op (`abs`, `neg`). Integer shapes only.
    Int(VShape, VIntUnOp),
    /// Lane-wise float unary op (`abs`, `neg`, `sqrt`, `ceil`, `floor`, `trunc`, `nearest`). Float shapes only.
    Float(VShape, VFloatUnOp),
    /// Lane widening (`extend_low/high_s/u`). `shape` is the wide result (`i16x8`/`i32x4`/`i64x2`).
    Widen(VShape, VWidenOp),
    /// Lane int↔float / float↔float conversion (`VCvtOp`).
    Convert(VCvtOp),
    /// `i8x16.popcnt`.
    Popcnt,
    /// Extended pairwise add (`shape` is `i16x8` or `i32x4`).
    ExtAddPairwise { shape: VShape, signed: bool },
    /// `v128.not`: bitwise complement of all 128 bits.
    Not,
}

impl VUnOp {
    /// Whether this op's lane shape is valid (the verifier's single source of truth).
    pub fn shape_ok(self) -> bool {
        match self {
            VUnOp::Int(s, _) => !s.is_float(),
            VUnOp::Float(s, _) => s.is_float(),
            VUnOp::Widen(s, _) => s.narrower().is_some(),
            VUnOp::Convert(_) | VUnOp::Popcnt | VUnOp::Not => true,
            VUnOp::ExtAddPairwise { shape, .. } => {
                matches!(shape, VShape::I16x8 | VShape::I32x4)
            }
        }
    }
}

/// Consolidated binary `(v128, v128) -> v128` SIMD op (`#3491`).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum VBinOp {
    /// Lane-wise wrapping binary integer op. Integer shapes only.
    Int(VShape, VIntBinOp),
    /// Lane-wise integer comparison (all-ones/all-zeros mask). Integer shapes only.
    IntCmp(VShape, VICmpOp),
    /// Lane-wise binary float op (IEEE 754). Float shapes only.
    Float(VShape, VFloatBinOp),
    /// Lane-wise float comparison (all-ones/all-zeros mask). Float shapes only.
    FloatCmp(VShape, VFCmpOp),
    /// Lane-wise saturating add/sub. `i8x16`/`i16x8` only.
    Sat(VShape, VSatBinOp),
    /// Lane narrowing (`i8x16`/`i16x8` result only).
    Narrow(VShape, VNarrowOp),
    /// Lane-wise float pseudo-min/max (`pmin`/`pmax`). Float shapes only.
    PMinMax(VShape, VPMinMaxOp),
    /// Lane-wise unsigned rounding average `avgr_u`. `i8x16`/`i16x8` only.
    Avgr(VShape),
    /// `i32x4.dot_i16x8_s`.
    Dot,
    /// `i16x8.dot_i8x16_s` (deterministic signed×signed).
    DotI8,
    /// Extended (widening) multiply (`shape` is the wide result: `i16x8`/`i32x4`/`i64x2`).
    ExtMul(VShape, VWidenOp),
    /// `i16x8.q15mulr_sat_s`.
    Q15MulrSat,
    /// Whole-vector bitwise binary op (`and`/`or`/`xor`/`andnot`).
    Bit(VBitBinOp),
    /// `i8x16.swizzle`: dynamic byte select.
    Swizzle,
}

impl VBinOp {
    /// Whether this op's lane shape is valid (the verifier's single source of truth).
    pub fn shape_ok(self) -> bool {
        match self {
            VBinOp::Int(s, _) | VBinOp::IntCmp(s, _) => !s.is_float(),
            VBinOp::Float(s, _) | VBinOp::FloatCmp(s, _) | VBinOp::PMinMax(s, _) => s.is_float(),
            VBinOp::Sat(s, _) | VBinOp::Narrow(s, _) | VBinOp::Avgr(s) => {
                matches!(s, VShape::I8x16 | VShape::I16x8)
            }
            VBinOp::ExtMul(s, _) => s.narrower().is_some(),
            VBinOp::Dot | VBinOp::DotI8 | VBinOp::Q15MulrSat | VBinOp::Bit(_) | VBinOp::Swizzle => {
                true
            }
        }
    }
}

/// Consolidated ternary `(v128, v128, v128) -> v128` SIMD op (`#3491`).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum VTernaryOp {
    /// `v128.bitselect`: per-bit `(a & c) | (b & !c)`.
    Bitselect,
    /// Lane-wise IEEE-754 fused multiply-add: `a·b + c` (`neg == false`) or `-a·b + c` (`neg == true`). Float shapes only.
    Fma { shape: VShape, neg: bool },
}

impl VTernaryOp {
    /// Whether this op's lane shape is valid (the verifier's single source of truth).
    pub fn shape_ok(self) -> bool {
        match self {
            VTernaryOp::Bitselect => true,
            VTernaryOp::Fma { shape, .. } => shape.is_float(),
        }
    }
}

/// Consolidated SIMD-to-scalar `v128 -> i32` reduction op (`#3491`).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum VReduceOp {
    /// `v128.any_true`: `1` if any bit is set, else `0`.
    AnyTrue,
    /// `<shape>.all_true`: `1` if every integer lane is non-zero, else `0`. Integer shapes only.
    AllTrue(VShape),
    /// `<shape>.bitmask`: gather high (sign) bit of each integer lane into `i32`. Integer shapes only.
    Bitmask(VShape),
}

impl VReduceOp {
    /// Whether this op's lane shape is valid (the verifier's single source of truth).
    pub fn shape_ok(self) -> bool {
        match self {
            VReduceOp::AnyTrue => true,
            VReduceOp::AllTrue(s) | VReduceOp::Bitmask(s) => !s.is_float(),
        }
    }
}

/// The integer width an op operates at. Maps to the `i32`/`i64` text prefix.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum IntTy {
    I32,
    I64,
}

impl IntTy {
    pub fn val(self) -> ValType {
        match self {
            IntTy::I32 => ValType::I32,
            IntTy::I64 => ValType::I64,
        }
    }
    pub fn prefix(self) -> &'static str {
        match self {
            IntTy::I32 => "i32",
            IntTy::I64 => "i64",
        }
    }
}

/// Binary integer ops (same type in, same type out). Wrapping arithmetic; `div`/`rem`
/// trap on `/0` and on `INT_MIN/-1` (signed); shifts take the amount mod bitwidth.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum BinOp {
    Add,
    Sub,
    Mul,
    DivS,
    DivU,
    RemS,
    RemU,
    And,
    Or,
    Xor,
    Shl,
    ShrS,
    ShrU,
    Rotl,
    Rotr,
}

impl BinOp {
    pub const ALL: [BinOp; 15] = [
        BinOp::Add,
        BinOp::Sub,
        BinOp::Mul,
        BinOp::DivS,
        BinOp::DivU,
        BinOp::RemS,
        BinOp::RemU,
        BinOp::And,
        BinOp::Or,
        BinOp::Xor,
        BinOp::Shl,
        BinOp::ShrS,
        BinOp::ShrU,
        BinOp::Rotl,
        BinOp::Rotr,
    ];

    /// Whether `a op b == b op a`, so a constant left operand can move right ([`Inst::IntBinImm`]).
    pub fn commutes(self) -> bool {
        matches!(
            self,
            BinOp::Add | BinOp::Mul | BinOp::And | BinOp::Or | BinOp::Xor
        )
    }

    pub fn name(self) -> &'static str {
        match self {
            BinOp::Add => "add",
            BinOp::Sub => "sub",
            BinOp::Mul => "mul",
            BinOp::DivS => "div_s",
            BinOp::DivU => "div_u",
            BinOp::RemS => "rem_s",
            BinOp::RemU => "rem_u",
            BinOp::And => "and",
            BinOp::Or => "or",
            BinOp::Xor => "xor",
            BinOp::Shl => "shl",
            BinOp::ShrS => "shr_s",
            BinOp::ShrU => "shr_u",
            BinOp::Rotl => "rotl",
            BinOp::Rotr => "rotr",
        }
    }

    pub fn index(self) -> u8 {
        Self::ALL.iter().position(|&o| o == self).unwrap() as u8
    }
    pub fn from_index(i: u8) -> Option<BinOp> {
        Self::ALL.get(i as usize).copied()
    }
    pub fn from_name(s: &str) -> Option<BinOp> {
        Self::ALL.iter().copied().find(|o| o.name() == s)
    }
}

/// Integer comparisons (same type in, `i32` 0/1 out).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum CmpOp {
    Eq,
    Ne,
    LtS,
    LtU,
    LeS,
    LeU,
    GtS,
    GtU,
    GeS,
    GeU,
}

impl CmpOp {
    pub const ALL: [CmpOp; 10] = [
        CmpOp::Eq,
        CmpOp::Ne,
        CmpOp::LtS,
        CmpOp::LtU,
        CmpOp::LeS,
        CmpOp::LeU,
        CmpOp::GtS,
        CmpOp::GtU,
        CmpOp::GeS,
        CmpOp::GeU,
    ];

    /// The compare with its operands swapped: `a op b == b op.swapped() a`.
    pub fn swapped(self) -> CmpOp {
        match self {
            CmpOp::Eq => CmpOp::Eq,
            CmpOp::Ne => CmpOp::Ne,
            CmpOp::LtS => CmpOp::GtS,
            CmpOp::LtU => CmpOp::GtU,
            CmpOp::LeS => CmpOp::GeS,
            CmpOp::LeU => CmpOp::GeU,
            CmpOp::GtS => CmpOp::LtS,
            CmpOp::GtU => CmpOp::LtU,
            CmpOp::GeS => CmpOp::LeS,
            CmpOp::GeU => CmpOp::LeU,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            CmpOp::Eq => "eq",
            CmpOp::Ne => "ne",
            CmpOp::LtS => "lt_s",
            CmpOp::LtU => "lt_u",
            CmpOp::LeS => "le_s",
            CmpOp::LeU => "le_u",
            CmpOp::GtS => "gt_s",
            CmpOp::GtU => "gt_u",
            CmpOp::GeS => "ge_s",
            CmpOp::GeU => "ge_u",
        }
    }

    pub fn index(self) -> u8 {
        Self::ALL.iter().position(|&o| o == self).unwrap() as u8
    }
    pub fn from_index(i: u8) -> Option<CmpOp> {
        Self::ALL.get(i as usize).copied()
    }
    pub fn from_name(s: &str) -> Option<CmpOp> {
        Self::ALL.iter().copied().find(|o| o.name() == s)
    }
}

/// Unary integer ops (same type in and out). `clz`/`ctz`/`popcnt` are bit counts;
/// `extendN_s` sign-extends the low N bits. (`extend32_s` on `i32` is the identity.)
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum IntUnOp {
    Clz,
    Ctz,
    Popcnt,
    Extend8S,
    Extend16S,
    Extend32S,
}

impl IntUnOp {
    pub const ALL: [IntUnOp; 6] = [
        IntUnOp::Clz,
        IntUnOp::Ctz,
        IntUnOp::Popcnt,
        IntUnOp::Extend8S,
        IntUnOp::Extend16S,
        IntUnOp::Extend32S,
    ];
    pub fn name(self) -> &'static str {
        match self {
            IntUnOp::Clz => "clz",
            IntUnOp::Ctz => "ctz",
            IntUnOp::Popcnt => "popcnt",
            IntUnOp::Extend8S => "extend8_s",
            IntUnOp::Extend16S => "extend16_s",
            IntUnOp::Extend32S => "extend32_s",
        }
    }
    pub fn index(self) -> u8 {
        Self::ALL.iter().position(|&o| o == self).unwrap() as u8
    }
    pub fn from_index(i: u8) -> Option<IntUnOp> {
        Self::ALL.get(i as usize).copied()
    }
    pub fn from_name(s: &str) -> Option<IntUnOp> {
        Self::ALL.iter().copied().find(|o| o.name() == s)
    }
}

/// Width-changing integer conversions between `i32` and `i64`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum ConvOp {
    /// `i64.extend_i32_s`: sign-extend `i32` → `i64`.
    ExtendI32S,
    /// `i64.extend_i32_u`: zero-extend `i32` → `i64`.
    ExtendI32U,
    /// `i32.wrap_i64`: truncate `i64` → `i32`.
    WrapI64,
}

impl ConvOp {
    /// `(text name, source type, result type)`.
    pub fn sig(self) -> (&'static str, ValType, ValType) {
        match self {
            ConvOp::ExtendI32S => ("i64.extend_i32_s", ValType::I32, ValType::I64),
            ConvOp::ExtendI32U => ("i64.extend_i32_u", ValType::I32, ValType::I64),
            ConvOp::WrapI64 => ("i32.wrap_i64", ValType::I64, ValType::I32),
        }
    }
    pub fn from_name(s: &str) -> Option<ConvOp> {
        [ConvOp::ExtendI32S, ConvOp::ExtendI32U, ConvOp::WrapI64]
            .into_iter()
            .find(|o| o.sig().0 == s)
    }
}

/// Float width. Maps to the `f32`/`f64` text prefix.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum FloatTy {
    F32,
    F64,
}

impl FloatTy {
    pub fn val(self) -> ValType {
        match self {
            FloatTy::F32 => ValType::F32,
            FloatTy::F64 => ValType::F64,
        }
    }
    pub fn prefix(self) -> &'static str {
        match self {
            FloatTy::F32 => "f32",
            FloatTy::F64 => "f64",
        }
    }
}

/// Binary float ops (IEEE 754, no traps; same type in and out).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum FBinOp {
    Add,
    Sub,
    Mul,
    Div,
    Min,
    Max,
    Copysign,
}

impl FBinOp {
    pub const ALL: [FBinOp; 7] = [
        FBinOp::Add,
        FBinOp::Sub,
        FBinOp::Mul,
        FBinOp::Div,
        FBinOp::Min,
        FBinOp::Max,
        FBinOp::Copysign,
    ];
    pub fn name(self) -> &'static str {
        match self {
            FBinOp::Add => "add",
            FBinOp::Sub => "sub",
            FBinOp::Mul => "mul",
            FBinOp::Div => "div",
            FBinOp::Min => "min",
            FBinOp::Max => "max",
            FBinOp::Copysign => "copysign",
        }
    }
    pub fn index(self) -> u8 {
        Self::ALL.iter().position(|&o| o == self).unwrap() as u8
    }
    pub fn from_index(i: u8) -> Option<FBinOp> {
        Self::ALL.get(i as usize).copied()
    }
    pub fn from_name(s: &str) -> Option<FBinOp> {
        Self::ALL.iter().copied().find(|o| o.name() == s)
    }
}

/// Unary float ops (IEEE 754, no traps).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum FUnOp {
    Abs,
    Neg,
    Sqrt,
    Ceil,
    Floor,
    Trunc,
    Nearest,
}

impl FUnOp {
    pub const ALL: [FUnOp; 7] = [
        FUnOp::Abs,
        FUnOp::Neg,
        FUnOp::Sqrt,
        FUnOp::Ceil,
        FUnOp::Floor,
        FUnOp::Trunc,
        FUnOp::Nearest,
    ];
    pub fn name(self) -> &'static str {
        match self {
            FUnOp::Abs => "abs",
            FUnOp::Neg => "neg",
            FUnOp::Sqrt => "sqrt",
            FUnOp::Ceil => "ceil",
            FUnOp::Floor => "floor",
            FUnOp::Trunc => "trunc",
            FUnOp::Nearest => "nearest",
        }
    }
    pub fn index(self) -> u8 {
        Self::ALL.iter().position(|&o| o == self).unwrap() as u8
    }
    pub fn from_index(i: u8) -> Option<FUnOp> {
        Self::ALL.get(i as usize).copied()
    }
    pub fn from_name(s: &str) -> Option<FUnOp> {
        Self::ALL.iter().copied().find(|o| o.name() == s)
    }
}

/// Float comparisons (same type in, `i32` 0/1 out).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum FCmpOp {
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
}

impl FCmpOp {
    pub const ALL: [FCmpOp; 6] = [
        FCmpOp::Eq,
        FCmpOp::Ne,
        FCmpOp::Lt,
        FCmpOp::Le,
        FCmpOp::Gt,
        FCmpOp::Ge,
    ];
    pub fn name(self) -> &'static str {
        match self {
            FCmpOp::Eq => "eq",
            FCmpOp::Ne => "ne",
            FCmpOp::Lt => "lt",
            FCmpOp::Le => "le",
            FCmpOp::Gt => "gt",
            FCmpOp::Ge => "ge",
        }
    }
    pub fn index(self) -> u8 {
        Self::ALL.iter().position(|&o| o == self).unwrap() as u8
    }
    pub fn from_index(i: u8) -> Option<FCmpOp> {
        Self::ALL.get(i as usize).copied()
    }
    pub fn from_name(s: &str) -> Option<FCmpOp> {
        Self::ALL.iter().copied().find(|o| o.name() == s)
    }
}

/// Saturating float→int conversions (`trunc_sat`): NaN→0, out-of-range saturates.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum FToI {
    F32I32S,
    F32I32U,
    F32I64S,
    F32I64U,
    F64I32S,
    F64I32U,
    F64I64S,
    F64I64U,
}

impl FToI {
    pub const ALL: [FToI; 8] = [
        FToI::F32I32S,
        FToI::F32I32U,
        FToI::F32I64S,
        FToI::F32I64U,
        FToI::F64I32S,
        FToI::F64I32U,
        FToI::F64I64S,
        FToI::F64I64U,
    ];
    /// `(from float, to int, signed)`.
    pub fn parts(self) -> (FloatTy, IntTy, bool) {
        match self {
            FToI::F32I32S => (FloatTy::F32, IntTy::I32, true),
            FToI::F32I32U => (FloatTy::F32, IntTy::I32, false),
            FToI::F32I64S => (FloatTy::F32, IntTy::I64, true),
            FToI::F32I64U => (FloatTy::F32, IntTy::I64, false),
            FToI::F64I32S => (FloatTy::F64, IntTy::I32, true),
            FToI::F64I32U => (FloatTy::F64, IntTy::I32, false),
            FToI::F64I64S => (FloatTy::F64, IntTy::I64, true),
            FToI::F64I64U => (FloatTy::F64, IntTy::I64, false),
        }
    }
    pub fn name(self) -> &'static str {
        match self {
            FToI::F32I32S => "i32.trunc_sat_f32_s",
            FToI::F32I32U => "i32.trunc_sat_f32_u",
            FToI::F32I64S => "i64.trunc_sat_f32_s",
            FToI::F32I64U => "i64.trunc_sat_f32_u",
            FToI::F64I32S => "i32.trunc_sat_f64_s",
            FToI::F64I32U => "i32.trunc_sat_f64_u",
            FToI::F64I64S => "i64.trunc_sat_f64_s",
            FToI::F64I64U => "i64.trunc_sat_f64_u",
        }
    }
    pub fn index(self) -> u8 {
        Self::ALL.iter().position(|&o| o == self).unwrap() as u8
    }
    pub fn from_index(i: u8) -> Option<FToI> {
        Self::ALL.get(i as usize).copied()
    }
    pub fn from_name(s: &str) -> Option<FToI> {
        Self::ALL.iter().copied().find(|o| o.name() == s)
    }
    /// The **trapping** spelling (`trunc`, no `_sat`) of the same conversion — NaN
    /// and out-of-range inputs trap instead of saturating.
    pub fn trap_name(self) -> &'static str {
        match self {
            FToI::F32I32S => "i32.trunc_f32_s",
            FToI::F32I32U => "i32.trunc_f32_u",
            FToI::F32I64S => "i64.trunc_f32_s",
            FToI::F32I64U => "i64.trunc_f32_u",
            FToI::F64I32S => "i32.trunc_f64_s",
            FToI::F64I32U => "i32.trunc_f64_u",
            FToI::F64I64S => "i64.trunc_f64_s",
            FToI::F64I64U => "i64.trunc_f64_u",
        }
    }
    pub fn from_trap_name(s: &str) -> Option<FToI> {
        Self::ALL.iter().copied().find(|o| o.trap_name() == s)
    }
}

/// Int→float conversions (`convert`).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum IToF {
    I32F32S,
    I32F32U,
    I64F32S,
    I64F32U,
    I32F64S,
    I32F64U,
    I64F64S,
    I64F64U,
}

impl IToF {
    pub const ALL: [IToF; 8] = [
        IToF::I32F32S,
        IToF::I32F32U,
        IToF::I64F32S,
        IToF::I64F32U,
        IToF::I32F64S,
        IToF::I32F64U,
        IToF::I64F64S,
        IToF::I64F64U,
    ];
    /// `(from int, to float, signed)`.
    pub fn parts(self) -> (IntTy, FloatTy, bool) {
        match self {
            IToF::I32F32S => (IntTy::I32, FloatTy::F32, true),
            IToF::I32F32U => (IntTy::I32, FloatTy::F32, false),
            IToF::I64F32S => (IntTy::I64, FloatTy::F32, true),
            IToF::I64F32U => (IntTy::I64, FloatTy::F32, false),
            IToF::I32F64S => (IntTy::I32, FloatTy::F64, true),
            IToF::I32F64U => (IntTy::I32, FloatTy::F64, false),
            IToF::I64F64S => (IntTy::I64, FloatTy::F64, true),
            IToF::I64F64U => (IntTy::I64, FloatTy::F64, false),
        }
    }
    pub fn name(self) -> &'static str {
        match self {
            IToF::I32F32S => "f32.convert_i32_s",
            IToF::I32F32U => "f32.convert_i32_u",
            IToF::I64F32S => "f32.convert_i64_s",
            IToF::I64F32U => "f32.convert_i64_u",
            IToF::I32F64S => "f64.convert_i32_s",
            IToF::I32F64U => "f64.convert_i32_u",
            IToF::I64F64S => "f64.convert_i64_s",
            IToF::I64F64U => "f64.convert_i64_u",
        }
    }
    pub fn index(self) -> u8 {
        Self::ALL.iter().position(|&o| o == self).unwrap() as u8
    }
    pub fn from_index(i: u8) -> Option<IToF> {
        Self::ALL.get(i as usize).copied()
    }
    pub fn from_name(s: &str) -> Option<IToF> {
        Self::ALL.iter().copied().find(|o| o.name() == s)
    }
}

/// Float width-change (`demote`/`promote`) and bit-`reinterpret` casts.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum CastOp {
    Demote,  // f64 -> f32
    Promote, // f32 -> f64
    ReinterpI32F32,
    ReinterpF32I32,
    ReinterpI64F64,
    ReinterpF64I64,
}

impl CastOp {
    pub const ALL: [CastOp; 6] = [
        CastOp::Demote,
        CastOp::Promote,
        CastOp::ReinterpI32F32,
        CastOp::ReinterpF32I32,
        CastOp::ReinterpI64F64,
        CastOp::ReinterpF64I64,
    ];
    /// `(text name, source type, result type)`.
    pub fn sig(self) -> (&'static str, ValType, ValType) {
        match self {
            CastOp::Demote => ("f32.demote_f64", ValType::F64, ValType::F32),
            CastOp::Promote => ("f64.promote_f32", ValType::F32, ValType::F64),
            CastOp::ReinterpI32F32 => ("f32.reinterpret_i32", ValType::I32, ValType::F32),
            CastOp::ReinterpF32I32 => ("i32.reinterpret_f32", ValType::F32, ValType::I32),
            CastOp::ReinterpI64F64 => ("f64.reinterpret_i64", ValType::I64, ValType::F64),
            CastOp::ReinterpF64I64 => ("i64.reinterpret_f64", ValType::F64, ValType::I64),
        }
    }
    pub fn index(self) -> u8 {
        Self::ALL.iter().position(|&o| o == self).unwrap() as u8
    }
    pub fn from_index(i: u8) -> Option<CastOp> {
        Self::ALL.get(i as usize).copied()
    }
    pub fn from_name(s: &str) -> Option<CastOp> {
        Self::ALL.iter().copied().find(|o| o.sig().0 == s)
    }
}

/// Memory load ops. Each reads `width` little-endian bytes at the confined effective
/// address and produces `result`; narrow integer loads sign- or zero-extend per
/// `signed` into the (i32/i64) result type.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum LoadOp {
    I32,
    I64,
    F32,
    F64,
    I32_8S,
    I32_8U,
    I32_16S,
    I32_16U,
    I64_8S,
    I64_8U,
    I64_16S,
    I64_16U,
    I64_32S,
    I64_32U,
    /// `v128.load`: 16 little-endian bytes into a `v128` (`#3491`).
    V128,
}

impl LoadOp {
    pub const ALL: [LoadOp; 15] = [
        LoadOp::I32,
        LoadOp::I64,
        LoadOp::F32,
        LoadOp::F64,
        LoadOp::I32_8S,
        LoadOp::I32_8U,
        LoadOp::I32_16S,
        LoadOp::I32_16U,
        LoadOp::I64_8S,
        LoadOp::I64_8U,
        LoadOp::I64_16S,
        LoadOp::I64_16U,
        LoadOp::I64_32S,
        LoadOp::I64_32U,
        LoadOp::V128,
    ];
    /// `(text name, result type, access width in bytes, sign-extended)`.
    pub fn info(self) -> (&'static str, ValType, u32, bool) {
        match self {
            LoadOp::I32 => ("i32.load", ValType::I32, 4, false),
            LoadOp::I64 => ("i64.load", ValType::I64, 8, false),
            LoadOp::F32 => ("f32.load", ValType::F32, 4, false),
            LoadOp::F64 => ("f64.load", ValType::F64, 8, false),
            LoadOp::I32_8S => ("i32.load8_s", ValType::I32, 1, true),
            LoadOp::I32_8U => ("i32.load8_u", ValType::I32, 1, false),
            LoadOp::I32_16S => ("i32.load16_s", ValType::I32, 2, true),
            LoadOp::I32_16U => ("i32.load16_u", ValType::I32, 2, false),
            LoadOp::I64_8S => ("i64.load8_s", ValType::I64, 1, true),
            LoadOp::I64_8U => ("i64.load8_u", ValType::I64, 1, false),
            LoadOp::I64_16S => ("i64.load16_s", ValType::I64, 2, true),
            LoadOp::I64_16U => ("i64.load16_u", ValType::I64, 2, false),
            LoadOp::I64_32S => ("i64.load32_s", ValType::I64, 4, true),
            LoadOp::I64_32U => ("i64.load32_u", ValType::I64, 4, false),
            LoadOp::V128 => ("v128.load", ValType::V128, 16, false),
        }
    }
    pub fn index(self) -> u8 {
        Self::ALL.iter().position(|&o| o == self).unwrap() as u8
    }
    pub fn from_index(i: u8) -> Option<LoadOp> {
        Self::ALL.get(i as usize).copied()
    }
    pub fn from_name(s: &str) -> Option<LoadOp> {
        Self::ALL.iter().copied().find(|o| o.info().0 == s)
    }
}

/// Memory store ops. Each writes the low `width` little-endian bytes of the value.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum StoreOp {
    I32,
    I64,
    F32,
    F64,
    I32_8,
    I32_16,
    I64_8,
    I64_16,
    I64_32,
    /// `v128.store`: write 16 little-endian bytes from a `v128` (`#3491`).
    V128,
}

impl StoreOp {
    pub const ALL: [StoreOp; 10] = [
        StoreOp::I32,
        StoreOp::I64,
        StoreOp::F32,
        StoreOp::F64,
        StoreOp::I32_8,
        StoreOp::I32_16,
        StoreOp::I64_8,
        StoreOp::I64_16,
        StoreOp::I64_32,
        StoreOp::V128,
    ];
    /// `(text name, value type, access width in bytes)`.
    pub fn info(self) -> (&'static str, ValType, u32) {
        match self {
            StoreOp::I32 => ("i32.store", ValType::I32, 4),
            StoreOp::I64 => ("i64.store", ValType::I64, 8),
            StoreOp::F32 => ("f32.store", ValType::F32, 4),
            StoreOp::F64 => ("f64.store", ValType::F64, 8),
            StoreOp::I32_8 => ("i32.store8", ValType::I32, 1),
            StoreOp::I32_16 => ("i32.store16", ValType::I32, 2),
            StoreOp::I64_8 => ("i64.store8", ValType::I64, 1),
            StoreOp::I64_16 => ("i64.store16", ValType::I64, 2),
            StoreOp::I64_32 => ("i64.store32", ValType::I64, 4),
            StoreOp::V128 => ("v128.store", ValType::V128, 16),
        }
    }
    pub fn index(self) -> u8 {
        Self::ALL.iter().position(|&o| o == self).unwrap() as u8
    }
    pub fn from_index(i: u8) -> Option<StoreOp> {
        Self::ALL.get(i as usize).copied()
    }
    pub fn from_name(s: &str) -> Option<StoreOp> {
        Self::ALL.iter().copied().find(|o| o.info().0 == s)
    }
}

/// §12 atomic read-modify-write operation. Each atomically loads the operand, applies the op with
/// the argument, stores the result, and yields the **old** value (`Xchg` just swaps the argument in).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum AtomicRmwOp {
    Add,
    Sub,
    And,
    Or,
    Xor,
    Xchg,
}

impl AtomicRmwOp {
    pub const ALL: [AtomicRmwOp; 6] = [
        AtomicRmwOp::Add,
        AtomicRmwOp::Sub,
        AtomicRmwOp::And,
        AtomicRmwOp::Or,
        AtomicRmwOp::Xor,
        AtomicRmwOp::Xchg,
    ];
    /// The text suffix in `<ty>.atomic.rmw.<suffix>`.
    pub fn name(self) -> &'static str {
        match self {
            AtomicRmwOp::Add => "add",
            AtomicRmwOp::Sub => "sub",
            AtomicRmwOp::And => "and",
            AtomicRmwOp::Or => "or",
            AtomicRmwOp::Xor => "xor",
            AtomicRmwOp::Xchg => "xchg",
        }
    }
    pub fn index(self) -> u8 {
        Self::ALL.iter().position(|&o| o == self).unwrap() as u8
    }
    pub fn from_index(i: u8) -> Option<AtomicRmwOp> {
        Self::ALL.get(i as usize).copied()
    }
    pub fn from_name(s: &str) -> Option<AtomicRmwOp> {
        Self::ALL.iter().copied().find(|o| o.name() == s)
    }
}

/// C11/§12 memory ordering for atomic ops and fences. The IR carries the full lattice so a frontend
/// can express it and the verifier can reject impossible op/ordering pairs; **both backends currently
/// execute every atomic sequentially-consistent** (a sound strengthening — Cranelift atomics are
/// seq-cst only, and it keeps the interpreter↔JIT oracle exact). Honoring weaker orderings in
/// execution awaits a backend that can, and the concurrent-oracle story (§18).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Ordering {
    Relaxed,
    Acquire,
    Release,
    AcqRel,
    SeqCst,
}

impl Ordering {
    pub const ALL: [Ordering; 5] = [
        Ordering::Relaxed,
        Ordering::Acquire,
        Ordering::Release,
        Ordering::AcqRel,
        Ordering::SeqCst,
    ];
    /// The text suffix; the default [`Ordering::SeqCst`] is rendered by omitting the suffix entirely
    /// (so existing `.atomic.` text round-trips unchanged).
    pub fn name(self) -> &'static str {
        match self {
            Ordering::Relaxed => "relaxed",
            Ordering::Acquire => "acquire",
            Ordering::Release => "release",
            Ordering::AcqRel => "acqrel",
            Ordering::SeqCst => "seqcst",
        }
    }
    /// Whether this ordering is legal on an [`Inst::AtomicLoad`] (C11: relaxed, acquire, seqcst).
    #[inline]
    pub const fn valid_for_load(self) -> bool {
        matches!(
            self,
            Ordering::Relaxed | Ordering::Acquire | Ordering::SeqCst
        )
    }
    /// Whether this ordering is legal on an [`Inst::AtomicStore`] (C11: relaxed, release, seqcst).
    #[inline]
    pub const fn valid_for_store(self) -> bool {
        matches!(
            self,
            Ordering::Relaxed | Ordering::Release | Ordering::SeqCst
        )
    }
    pub fn index(self) -> u8 {
        Self::ALL.iter().position(|&o| o == self).unwrap() as u8
    }
    pub fn from_index(i: u8) -> Option<Ordering> {
        Self::ALL.get(i as usize).copied()
    }
    pub fn from_name(s: &str) -> Option<Ordering> {
        Self::ALL.iter().copied().find(|o| o.name() == s)
    }
}

/// Non-terminator instructions. Each produces exactly one result — appended at the
/// Contiguous `(start, len)` span into a flat `Vec<ValIdx>` pool (`#3473`, `#3495`).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub struct ValSpan {
    pub start: u32,
    pub len: u32,
}

impl ValSpan {
    pub const EMPTY: Self = Self { start: 0, len: 0 };

    #[inline]
    pub const fn len(self) -> usize {
        self.len as usize
    }

    #[inline]
    pub const fn is_empty(self) -> bool {
        self.len == 0
    }

    #[inline]
    pub const fn range(self) -> core::ops::Range<usize> {
        let lo = self.start as usize;
        lo..lo + self.len as usize
    }

    #[inline]
    pub fn slice(self, buf: &[ValIdx]) -> &[ValIdx] {
        &buf[self.range()]
    }

    #[inline]
    pub fn slice_mut(self, buf: &mut [ValIdx]) -> &mut [ValIdx] {
        &mut buf[self.range()]
    }
}

/// Contiguous `(start, len)` span into [`Func::types`] (`#3495`).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub struct TypeSpan {
    pub start: u32,
    pub len: u32,
}

impl TypeSpan {
    pub const EMPTY: Self = Self { start: 0, len: 0 };

    #[inline]
    pub const fn len(self) -> usize {
        self.len as usize
    }

    #[inline]
    pub const fn is_empty(self) -> bool {
        self.len == 0
    }

    #[inline]
    pub const fn range(self) -> core::ops::Range<usize> {
        let lo = self.start as usize;
        lo..lo + self.len as usize
    }

    #[inline]
    pub fn slice(self, buf: &[ValType]) -> &[ValType] {
        &buf[self.range()]
    }

    #[inline]
    pub fn slice_mut(self, buf: &mut [ValType]) -> &mut [ValType] {
        &mut buf[self.range()]
    }
}

/// Contiguous `(start, len)` span into [`Func::insts`] (`#3495`).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub struct InstSpan {
    pub start: u32,
    pub len: u32,
}

impl InstSpan {
    pub const EMPTY: Self = Self { start: 0, len: 0 };

    #[inline]
    pub const fn len(self) -> usize {
        self.len as usize
    }

    #[inline]
    pub const fn is_empty(self) -> bool {
        self.len == 0
    }

    #[inline]
    pub const fn range(self) -> core::ops::Range<usize> {
        let lo = self.start as usize;
        lo..lo + self.len as usize
    }

    #[inline]
    pub fn slice(self, buf: &[Inst]) -> &[Inst] {
        &buf[self.range()]
    }

    #[inline]
    pub fn slice_mut(self, buf: &mut [Inst]) -> &mut [Inst] {
        &mut buf[self.range()]
    }
}

/// Contiguous `(start, len)` span into [`Func::edges`] (`#3495`).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub struct EdgeSpan {
    pub start: u32,
    pub len: u32,
}

impl EdgeSpan {
    pub const EMPTY: Self = Self { start: 0, len: 0 };

    #[inline]
    pub const fn len(self) -> usize {
        self.len as usize
    }

    #[inline]
    pub const fn is_empty(self) -> bool {
        self.len == 0
    }

    #[inline]
    pub const fn range(self) -> core::ops::Range<usize> {
        let lo = self.start as usize;
        lo..lo + self.len as usize
    }

    #[inline]
    pub fn slice(self, buf: &[Edge]) -> &[Edge] {
        &buf[self.range()]
    }

    #[inline]
    pub fn slice_mut(self, buf: &mut [Edge]) -> &mut [Edge] {
        &mut buf[self.range()]
    }
}

/// Contiguous `(start, len)` byte span into [`Func::syms`] or a wire symbol blob (`#3495`).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub struct ByteSpan {
    pub start: u32,
    pub len: u32,
}

impl ByteSpan {
    pub const EMPTY: Self = Self { start: 0, len: 0 };

    #[inline]
    pub const fn len(self) -> usize {
        self.len as usize
    }

    #[inline]
    pub const fn is_empty(self) -> bool {
        self.len == 0
    }

    #[inline]
    pub const fn range(self) -> core::ops::Range<usize> {
        let lo = self.start as usize;
        lo..lo + self.len as usize
    }

    #[inline]
    pub fn slice(self, buf: &[u8]) -> &[u8] {
        &buf[self.range()]
    }
}

/// Borrowed read-only view over the flat pools referenced by [`Inst`] and [`Terminator`] spans
/// (`#3495`). Shared identically by [`Func::pools`] and streaming wire decoders (`FuncStream`), so
/// verification and analysis run one canonical code path (Invariant #15).
#[derive(Clone, Copy, Default)]
pub struct FuncPools<'a> {
    pub vals: &'a [ValIdx],
    pub edges: &'a [Edge],
    pub cap_calls: &'a [CapCall],
    pub shuffles: &'a [[u8; 16]],
    pub syms: &'a [u8],
}

impl<'a> FuncPools<'a> {
    #[inline]
    pub fn vals(self, span: ValSpan) -> &'a [ValIdx] {
        span.slice(self.vals)
    }

    #[inline]
    pub fn edges(self, span: EdgeSpan) -> &'a [Edge] {
        span.slice(self.edges)
    }

    #[inline]
    pub fn cap_call(self, idx: u32) -> &'a CapCall {
        &self.cap_calls[idx as usize]
    }

    #[inline]
    pub fn shuffle(self, idx: u32) -> &'a [u8; 16] {
        &self.shuffles[idx as usize]
    }

    #[inline]
    pub fn sym(self, span: ByteSpan) -> &'a [u8] {
        span.slice(self.syms)
    }
}

/// next block-local value index — **except `Store`, which produces no value** (see
/// [`Inst::produces_value`]).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Inst {
    ConstI32(i32),
    ConstI64(i64),
    /// Binary integer op; operands and result are `ty`.
    IntBin {
        ty: IntTy,
        op: BinOp,
        a: ValIdx,
        b: ValIdx,
    },
    /// Integer compare; operands are `ty`, result is `i32` 0/1.
    IntCmp {
        ty: IntTy,
        op: CmpOp,
        a: ValIdx,
        b: ValIdx,
    },
    /// [`Inst::IntBin`] whose right operand is the immediate `imm` (#2585). An `i32` immediate is
    /// the constant sign-extended to 64 bits, as [`Inst::ConstI32`] would hold it.
    IntBinImm {
        ty: IntTy,
        op: BinOp,
        a: ValIdx,
        imm: i64,
    },
    /// [`Inst::IntCmp`] whose right operand is the immediate `imm`, held as in [`Inst::IntBinImm`].
    IntCmpImm {
        ty: IntTy,
        op: CmpOp,
        a: ValIdx,
        imm: i64,
    },
    /// Unary integer op; operand and result are `ty`.
    IntUn {
        ty: IntTy,
        op: IntUnOp,
        a: ValIdx,
    },
    /// Width conversion (see `ConvOp`).
    Convert {
        op: ConvOp,
        a: ValIdx,
    },
    /// Branchless choice: `cond` is `i32`; `a`/`b` share a type `T`; result `T`.
    Select {
        cond: ValIdx,
        a: ValIdx,
        b: ValIdx,
    },
    /// `f32`/`f64` constants, stored as raw bits for exact (NaN-safe) round-tripping.
    ConstF32(u32),
    ConstF64(u64),
    /// Binary float op; operands and result are `ty`.
    FBin {
        ty: FloatTy,
        op: FBinOp,
        a: ValIdx,
        b: ValIdx,
    },
    /// Unary float op; operand and result are `ty`.
    FUn {
        ty: FloatTy,
        op: FUnOp,
        a: ValIdx,
    },
    /// Scalar **fused multiply-add** `a·b + c` with a single rounding (IEEE-754 FMA) — the scalar
    /// sibling of [`VTernaryOp::Fma`], emitted for `llvm.fma`/`fmuladd`. Cranelift `fma` and the
    /// `libm` crate's, which the interpreters compute with (#2519), are both correctly-rounded, so
    /// interp and JIT agree. Operands/result are `ty`.
    Fma {
        ty: FloatTy,
        a: ValIdx,
        b: ValIdx,
        c: ValIdx,
    },
    /// Float compare; operands are `ty`, result is `i32` 0/1.
    FCmp {
        ty: FloatTy,
        op: FCmpOp,
        a: ValIdx,
        b: ValIdx,
    },
    /// Saturating float→int conversion.
    FToISat {
        op: FToI,
        a: ValIdx,
    },
    /// Trapping float→int conversion: NaN or out-of-range input traps (vs the
    /// saturating [`Inst::FToISat`] default).
    FToITrap {
        op: FToI,
        a: ValIdx,
    },
    /// Int→float conversion.
    IToFConv {
        op: IToF,
        a: ValIdx,
    },
    /// `demote`/`promote`/`reinterpret` cast.
    Cast {
        op: CastOp,
        a: ValIdx,
    },
    /// Load `op`'s width from the confined effective address `addr + offset`.
    /// Unaligned access is allowed; confinement masking is implicit.
    Load {
        op: LoadOp,
        addr: ValIdx,
        offset: u64,
    },
    /// Store `value` (`op`'s width) at the confined effective address. Produces no
    /// SSA result.
    Store {
        op: StoreOp,
        addr: ValIdx,
        value: ValIdx,
        offset: u64,
    },
    /// Overlap-safe bulk copy of `len` bytes from the confined span `[src, src+len)` to
    /// `[dst, dst+len)` (lowered from both `llvm.memcpy` and `llvm.memmove`; `#3491` unified the
    /// retired `MemMove` into `MemCopy`). Both spans are confined **as a whole** to `[0, reserved)`
    /// — a *single* range check instead of one per byte — then an overlap-safe bulk copy. All
    /// operands `i64`; no SSA result.
    MemCopy {
        dst: ValIdx,
        src: ValIdx,
        len: ValIdx,
    },
    /// Fill the confined span `[dst, dst+len)` with `val`'s low byte (lowered from `llvm.memset`).
    /// `val` is an `i32` (the fill byte, carried zero/sign-extended). Same whole-span confinement
    /// as [`Inst::MemCopy`]. No SSA result.
    MemFill {
        dst: ValIdx,
        val: ValIdx,
        len: ValIdx,
    },
    /// §12 atomic load — a naturally-aligned read of `ty` from the confined effective address
    /// `addr + offset` with memory ordering `order` (`Relaxed`/`Acquire`/`SeqCst`, `#3494`); a
    /// misaligned effective address **traps**.
    AtomicLoad {
        ty: IntTy,
        order: Ordering,
        addr: ValIdx,
        offset: u64,
    },
    /// §12 atomic store — a naturally-aligned write of `value` (`ty`) to `addr + offset` with
    /// memory ordering `order` (`Relaxed`/`Release`/`SeqCst`, `#3494`); a misaligned effective
    /// address **traps**. Produces no SSA result (like [`Inst::Store`]).
    AtomicStore {
        ty: IntTy,
        order: Ordering,
        addr: ValIdx,
        value: ValIdx,
        offset: u64,
    },
    /// §12 atomic read-modify-write: atomically apply `op` with `value` to `*(addr+offset)`
    /// (`ty`-wide, naturally aligned ⇒ else **traps**) with memory ordering `order` (`#3494`) and
    /// yield the **old** value.
    AtomicRmw {
        ty: IntTy,
        op: AtomicRmwOp,
        order: Ordering,
        addr: ValIdx,
        value: ValIdx,
        offset: u64,
    },
    /// §12 atomic compare-exchange: if `*(addr+offset) == expected`, store `replacement` with
    /// memory ordering `order` (`#3494`); always yield the **old** value (`ty`-wide, naturally
    /// aligned ⇒ else **traps**).
    AtomicCmpxchg {
        ty: IntTy,
        order: Ordering,
        addr: ValIdx,
        expected: ValIdx,
        replacement: ValIdx,
        offset: u64,
    },
    /// Direct call to a function by index (fully static; the verifier checks the
    /// index and argument types). Appends the callee's result values — **0, 1, or
    /// many** — at the next flat SSA indices.
    Call {
        func: FuncIdx,
        args: ValSpan,
    },
    /// `ref.func`: materialize a function reference — just the function index as an
    /// `i32` (a `funcref` is a forgeable integer, §3c). The verifier checks the index
    /// is in range; the *value* is plain data.
    RefFunc {
        func: FuncIdx,
    },
    /// A **link-form function reference** (#2203): `ref.func` of the function another unit
    /// exports as `name`, for code that takes the address of a function its unit does not define
    /// (passing `sin` where a function pointer goes). The code twin of a named `data.funcref`, and
    /// the function twin of [`Inst::DataSym`]. [`link`] rewrites it **1:1** to [`Inst::RefFunc`]
    /// at the function's merged index; an unexported name fails the link
    /// ([`LinkError::Unresolved`]), and a unit a guest loads into its running window refuses it
    /// ([`place_loaded_unit`]). Object dialect only, like the data link forms: a runnable module
    /// never carries one, and a backend that meets one fails closed. Result is one `i32`.
    RefSym {
        name: ByteSpan,
    },
    /// Indirect call through the function table (§3c): mask `idx` into the table,
    /// runtime-check the selected function's signature against `ty`, then call.
    /// `idx` is an `i32` table index; results are `ty.results`.
    CallIndirect {
        /// Index into [`Module::types`] naming the [`TypeEntry::Func`] signature to runtime-check
        /// the selected function against (FuncType interning, #922).
        ty: u32,
        idx: ValIdx,
        args: ValSpan,
    },
    /// Capability call (§3c): invoke operation `op` of the interface identified by
    /// `type_id` on the capability named by `handle` — a forgeable `i32` index into
    /// the **host-owned** handle table. Payload lives in [`Func::cap_calls`]`[idx]`;
    /// `sig` is kept inline so result-type derivation and type-index remapping never
    /// touch the side-pool (`#3495`).
    CapCall {
        /// Index into [`Module::types`] naming the operation's [`TypeEntry::Func`] signature.
        sig: u32,
        /// Index into [`Func::cap_calls`] holding `(type_id, op, handle, args)`.
        idx: u32,
    },
    /// Call a host capability through an **import slot** — the §7 late-binding import,
    /// reshaped by IMPORTS.md §3.5 (wire v7). `import` indexes [`Module::imports`]; `op` is
    /// the **consumer-local op index** into the import's declared interface (always `0` for a
    /// flat [`ImportShape::Func`] import). Its signature is derived canonically from
    /// `imports[import]` / `op` via [`import_op_sig_idx`] (`#3492`).
    CallImport {
        import: u32,
        op: u32,
        args: ValSpan,
    },
    /// §7/§22 **link-form symbolic call** — the loader ABI's placeholder, never executable.
    /// `import` names an entry of the unit's import section (its symbol list);
    /// [`resolve_imports_with`] rewrites every `CallSym` 1:1 by what the name resolves to.
    CallSym {
        import: u32,
        handle: ValIdx,
        args: ValSpan,
    },
    /// A **link-form data-symbol address** — the data-side analogue of [`Inst::CallSym`] (D-LINK):
    /// the window address of the exported data symbol `name` (in [`Func::syms`]), plus `addend`,
    /// materialized as a value. With `tls` the symbol is a thread-local export (#1715).
    DataSym {
        name: ByteSpan,
        addend: i64,
        tls: bool,
    },
    /// A **link-form own-data address**: this unit's assigned data base plus `offset` (a unit-local
    /// data offset), materialized as a value — the self-relative counterpart of [`Inst::DataSym`],
    /// for a reference to the unit's *own* global whose final window placement the frontend did not
    /// know at emit time (it is the linker that assigns each unit's data region). [`link`] rewrites
    /// it to [`Inst::ConstI64`]; surviving into a runnable module is a verify error. Result is `i64`.
    ///
    /// With `tls`, `offset` is within the unit's thread-local template ([`Module::tls`]) and the
    /// result is that byte's offset within the program's per-thread block (#1715) — the unit's
    /// template base in the merged block plus `offset` — not a window address.
    DataSelf {
        offset: u64,
        tls: bool,
    },
    /// A **link-form data-stack base**: the address just above *all* of the linked program's data
    /// (the post-link top-of-data, [`powerbox_entry_sp`]-aligned), materialized as a value. A
    /// separately-compiled entry unit cannot bake its data-stack pointer as a constant — its own
    /// `data_end` is only this unit's top, but the linker stacks every unit's data into one window,
    /// so the true stack base is not known until link time. A frontend emits `data.top` where a
    /// whole-program build would emit `i64.const data_end` (the `_start` data-SP, and the argv/scratch
    /// scratch it builds there). [`link`] rewrites it to [`Inst::ConstI64`] once the window layout is
    /// fixed and grows the merged window to reserve the data stack above it; surviving into a runnable
    /// module is a verify error. Result is `i64`. (Order-independent — the value is the whole
    /// program's, not any one unit's — so the entry unit still links wherever `_start` needs it.)
    DataTop,
    /// **Dynamic-mode** interface dispatch by type-section reference (IMPORTS.md §3.5): drive
    /// the capability behind a runtime `handle` value as interface `ty` (an index into
    /// [`Module::types`] naming a [`TypeEntry::Interface`]), op `op`. The use-site check is
    /// exact-id: the entry's `type_id` must equal the intern of `types[ty]` (resolved once at
    /// instantiation), plus the §3c generation check. This closes the recorded encoding gap —
    /// `call.cap` needs a compile-time `type_id` immediate a guest cannot know for a wired
    /// offer; a type-section reference is resolvable at instantiation. `sig` is the
    /// self-describing copy; the verifier checks it equals `types[ty]`'s op-`op` signature.
    /// Costs the manifest-complete bit, like every dynamic-mode site.
    CallImportDyn {
        ty: u32,
        op: u32,
        handle: ValIdx,
        args: ValSpan,
    },
    /// `export.handle` (IMPORTS.md §3.5): reify **this module's own** impl export `export`
    /// (an index into [`Module::impl_exports`]) as an ordinary capability handle — the only
    /// guest-reachable source of offer wiring rights (offer exposure is consent-based: bytes
    /// are ambient, instances are consensual). All offers a domain reifies share its one
    /// service state; re-reifying the same export returns a handle to the same backing.
    /// Result is `i32` (the packed handle), or `-errno` on an out-of-range index.
    ExportHandle {
        export: u32,
    },
    /// `import.attach` (IMPORTS.md phase 2): (re)bind **rebindable** import slot `import` to the
    /// capability behind `handle` — an `i32` handle value the domain already holds (typically
    /// discovered via `self.get`/`resolve`). The handle must resolve live under the slot's
    /// declared interface `type_id` (the §3c mask + type + generation check); on success the slot's
    /// binding swaps and subsequent `call.import <import>` dispatch through it. Authority-neutral
    /// (aliases a held capability into a named slot — no new grant-graph edge). The verifier checks
    /// `import` is in range and names a [`ImportMode::Rebindable`] declaration — attaching to a
    /// `Required` slot is a verify error, keeping required bindings immutable-per-instance. Result
    /// is `i32`: `0` ok, `-errno` (wrong-type / dead handle) — a guest may probe and fall back.
    ImportAttach {
        import: u32,
        handle: ValIdx,
    },
    // §7 capability **reflection** — `self.count` / `.get` / `.resolve` / `.label` / `.attest`
    // are no longer first-class IR ops. Every backend lowered them to `call.cap CAP_SELF_TYPE_ID op N`
    // (op 0/1/2/3/4), so the wire rev retired the typed fronts to that generic `CapCall` form (temen-llvm
    // builds it, temen-text spells the `self.*` sugar over it, and the runtime CAP_SELF handler
    // dispatches on `op`). `self.type_id`/`covers` stay typed ops below: they carry a type-section
    // index, not expressible as a plain `call.cap` immediate.
    /// `self.type_id <ty>` (IMPORTS.md §3.5): intern **this module's** type-section entry
    /// `ty` (a [`TypeEntry::Interface`]) in the domain's host and return the runtime `type_id`
    /// as `i32`. Authority-neutral pure reflection — the shape is already the module's own
    /// declaration. Enables shape-indexed discovery: iterate `self.get`, compare ids.
    /// Out-of-range / non-interface `ty` is a verify error, not a runtime probe.
    CapSelfTypeId {
        ty: u32,
    },
    /// `self.covers v<h>, <ty>` (IMPORTS.md §3.5): does the live capability behind `handle`
    /// **cover** this module's interface `types[ty]` (every required op present by name with an
    /// equal signature)? Result `i32`: `1` covers, `0` does not, `-errno` for a dead/forged
    /// handle. Authority-neutral subset discovery — the probe form of coverage binding (a
    /// failed `import.attach` is the probe without it).
    CapSelfCovers {
        handle: ValIdx,
        ty: u32,
    },
    /// §12 per-vCPU **thread-local register** read (`vcpu.tls.get`): the `i64` TLS word of the vCPU
    /// **currently executing** this op. temen carries one i64 of per-vCPU state; it is read *at the
    /// execution point*, so after a fiber migrates between vCPUs (D57: any vCPU may resume any
    /// resumable fiber) `get` returns the *new* vCPU's word — the correct per-CPU value, which the
    /// guest cannot otherwise name (the `thread.spawn` handle is the parent's view, not "which vCPU am
    /// I on now"). Seeded at vCPU creation to a **dense id** within its domain (the domain's root = 0,
    /// its threads sequential in spawn order; a §14 child's root is 0 again), so before any `set` it
    /// doubles as a `vcpu.id`; the guest may overwrite it (e.g. a pointer to its per-CPU block) for
    /// full thread-local storage. Authority-neutral, ambient (the
    /// `cap.self`/`gc.roots` family). Result is `i64`. (Determinism: program *output* must not depend
    /// on *which* vCPU runs you, only on per-CPU state being self-consistent — GC.md §3.2.)
    VcpuTlsGet,
    /// §12 per-vCPU **thread-local register** write (`vcpu.tls.set`): set the executing vCPU's `i64`
    /// TLS word to `val`. No result (like `store`). See [`Inst::VcpuTlsGet`].
    VcpuTlsSet {
        val: ValIdx,
    },
    /// §12 fiber create (`cont.new`): allocate a new suspended fiber, with the out-of-band control
    /// stack the runtime owns, that will run the function referenced by `func`. `func` is an `i32`
    /// funcref, resolved through the function table with the fixed entry signature
    /// `(i64, i64) -> i64` at first resume (a bad ref traps there, like [`Inst::CallIndirect`]).
    /// The first resume calls `func(arg0, arg)`: the creator binds `arg0` (`i64`) here, and the
    /// resume delivers `arg`. The VM carries both words and never reads them. A frontend with a data
    /// stack passes the fiber's base as `arg0` (§3d). Yields an `i64` **fiber handle**: a forgeable
    /// index into the runtime-owned fiber table, masked + generation-checked at use like a
    /// capability handle (§3c), so a forged handle is inert (it traps or selects one of this
    /// domain's own fibers, never host state). The fiber does not run yet.
    ContNew {
        func: ValIdx,
        arg0: ValIdx,
    },
    /// §12 fiber resume (`cont.resume` / `cont.resume.block`): switch to fiber `k` (an `i64`
    /// handle), delivering `arg` (`i64`) — the argument to the fiber's function on the first
    /// resume, or the result of the fiber's `suspend` on later resumes. Runs the fiber until it
    /// suspends or returns, then yields `(status: i32, value: i64)`: `status` 0 = **suspended**
    /// (the fiber stays resumable), 1 = **returned** (the fiber is done). A handle whose fiber
    /// already returned is **spent**: nothing runs, and the resume yields `(-EBADF, 0)`
    /// (INVARIANTS #5, #2667). A handle carrying a generation its slot never issued is forged
    /// and traps. A **call-clobbering** control op — like a call it switches stacks, but it
    /// does not end the block.
    ///
    /// The `block: true` form (`cont.resume.block`, ISSUES.md I48) is an advisory scheduling
    /// hint — returning `FIBER_PARKED (3)` is always conforming, so a guest still loops for
    /// completion; it issues this form only when it has nothing else to run, to avoid
    /// busy-polling a lone parked fiber. After the parity commits the bytecode scheduling
    /// core (the cooperative and the parallel driver) genuinely idles the resumer
    /// (`TaskState::BlockedOnFiber`, zero fuel), the wasm-JIT inherits that via its
    /// `DriveMode::InterpDriven` fold, and the Cranelift JIT parks the resumer's OS thread on
    /// `Domain.futex_cv` via the `fiber_resume_block` thunk; the bytecode debug scheduler and a
    /// nested interpretation take the advisory `FIBER_PARKED` downgrade. `block: false` never idles.
    /// Advisory only — no new semantics, invariant 9 preserved.
    ContResume {
        k: ValIdx,
        arg: ValIdx,
        block: bool,
    },
    /// §12 fiber suspend (`suspend`): from within a running fiber, suspend back to the
    /// resumer delivering `value` (`i64`); evaluates to the `i64` `arg` of the next resume.
    /// Suspending when no fiber is running (the root computation) **traps**. Like
    /// [`Inst::ContResume`] this is a call-clobbering control op.
    Suspend {
        value: ValIdx,
    },
    /// `setjmp` (the `<setjmp.h>` non-local-jump save). Captures the **current frame's resume point**
    /// — a checkpoint of (this call-stack depth, the data-stack pointer, this frame's continuation just
    /// after the `setjmp`) — into a runtime-owned checkpoint table, writing an opaque token into the
    /// guest `jmp_buf` at byte offset `buf` (`i64`). Evaluates to `i32` **0** on the direct call; a
    /// later [`Terminator::LongJmp`] re-enters the frame *here* (returns "twice") with the long-jump
    /// value. Like `cont.*` it is a **call-clobbering** control op (the live state is captured), but
    /// it does not switch stacks and falls through normally on the direct call. The `jmp_buf` token
    /// is **backend-internal** (the interpreter stores a checkpoint index) and opaque to the guest,
    /// so observable behavior matches across engines though the bytes differ; it is transient (not
    /// snapshot-portable). Lowers from the recognized external `setjmp`/`_setjmp`/`sigsetjmp` call.
    SetJmp {
        buf: ValIdx,
    },
    /// §12 thread spawn (`thread.spawn`): start a new vCPU — **one real OS thread** (1:1; the VM
    /// provides the thread + futex as *primitives*, not a scheduler — any M:N model is built by the
    /// guest runtime over `thread.spawn` + `cont.*`, D22) — running `funcs[func](arg0, arg1)` over the
    /// **same** guest memory (anonymous `Region` bytes and §13 aliases are shared; post-spawn mapping
    /// changes are thread-local for now). `func` must have the fixed entry type `(i64, i64) -> i64`
    /// (verifier-checked), a fiber's, so one frontend function serves as either. The VM carries the
    /// creator's two words and never reads them. A frontend with a data stack passes the thread's
    /// base as `arg0` (§3d).
    /// Yields an `i32` **thread handle**: a forgeable index into the runtime-owned thread table,
    /// masked + generation-checked at [`Inst::ThreadJoin`] like a fiber/capability handle (§3c), so a
    /// forged handle is inert (it traps).
    ThreadSpawn {
        func: FuncIdx,
        arg0: ValIdx,
        arg1: ValIdx,
    },
    /// §12 thread join (`thread.join`): block until the vCPU named by `handle` (an `i32` thread
    /// handle) finishes, then yield `(status: i64, value: i64)`, the shape of `Instantiator.join`
    /// (op 1): `(0, its result)`. A **spent** handle — one that named a slot since joined, or a
    /// §14 child's since detached — yields `(-EBADF, 0)` without blocking (INVARIANTS #5, #2667).
    /// A handle that names no slot is forged and **traps**. If the joined vCPU itself trapped,
    /// that trap is the domain's (INVARIANTS #6) and propagates here.
    ThreadJoin {
        handle: ValIdx,
    },
    /// §12 futex wait (`<ty>.atomic.wait`): if the `ty`-wide value at the confined, naturally-aligned
    /// address `addr` still equals `expected`, block this vCPU until a [`Inst::MemoryNotify`] on the
    /// same address wakes it or `timeout` nanoseconds (`i64`) elapse. Yields an `i32` status: `0` =
    /// woken by a notify, `1` = the value did not equal `expected` (no wait), `2` = timed out. A
    /// misaligned address **traps** (like the other atomics).
    MemoryWait {
        ty: IntTy,
        addr: ValIdx,
        expected: ValIdx,
        timeout: ValIdx,
    },
    /// §12 futex notify (`atomic.notify`): wake up to `count` vCPUs waiting on the confined address
    /// `addr`. The count is the **unsigned** "wake up to N" bound (wasm's `memory.atomic.notify` count
    /// is u32; the wake-all idiom is `-1` = `u32::MAX`), so the runtime reinterprets the `i32` bits as
    /// u32 and caps the result at the real waiter count. Yields an `i32`: the number woken. Accesses no
    /// memory, so it never faults on protection — only the address is confined.
    MemoryNotify {
        addr: ValIdx,
        count: ValIdx,
    },
    /// §12 standalone memory fence (`atomic.fence <order>`): orders this vCPU's accesses without
    /// touching memory. Produces no SSA result. Honored by the interpreter; the JIT does not yet
    /// lower it (interp-only, like fibers).
    AtomicFence {
        order: Ordering,
    },

    // ----- §17 SIMD: fixed-128 `v128` (D58, consolidated `#3491`) -----
    /// `v128.const`: materialize a 16-byte vector constant (little-endian byte order).
    ConstV128([u8; 16]),
    /// `<shape>.splat`: broadcast a scalar (the shape's [`VShape::lane_val`] type) into
    /// every lane, producing a `v128`.
    Splat {
        shape: VShape,
        a: ValIdx,
    },
    /// `<shape>.extract_lane <lane>`: read lane `lane` of `a` as the shape's scalar type.
    /// For narrow integer shapes (`i8x16`/`i16x8`) `signed` selects sign- vs zero-extension
    /// into the `i32` result; it is ignored for the other shapes.
    ExtractLane {
        shape: VShape,
        lane: u8,
        signed: bool,
        a: ValIdx,
    },
    /// `<shape>.replace_lane <lane>`: `a` with lane `lane` set to scalar `b` (the shape's
    /// [`VShape::lane_val`] type); result `v128`.
    ReplaceLane {
        shape: VShape,
        lane: u8,
        a: ValIdx,
        b: ValIdx,
    },
    /// Lane-wise integer shift by a scalar amount (see [`VShiftOp`]): `a`/result are `v128`, `amt`
    /// is an `i32` (taken modulo the lane bit-width).
    VShift {
        shape: VShape,
        op: VShiftOp,
        a: ValIdx,
        amt: ValIdx,
    },
    /// `i8x16.shuffle`: a constant byte shuffle. `lanes` indexes [`Func::shuffles`], where each
    /// byte (0..32) selects byte `i` of the result from `a ++ b`. Out-of-range indices (≥32) are
    /// verifier-rejected.
    Shuffle {
        /// Index into [`Func::shuffles`] holding `[u8; 16]` (`#3495`).
        lanes: u32,
        a: ValIdx,
        b: ValIdx,
    },
    /// Consolidated unary `v128 -> v128` SIMD op (see [`VUnOp`], `#3491`).
    VUn {
        op: VUnOp,
        a: ValIdx,
    },
    /// Consolidated binary `(v128, v128) -> v128` SIMD op (see [`VBinOp`], `#3491`).
    VBin {
        op: VBinOp,
        a: ValIdx,
        b: ValIdx,
    },
    /// Consolidated ternary `(v128, v128, v128) -> v128` SIMD op (see [`VTernaryOp`], `#3491`).
    VTernary {
        op: VTernaryOp,
        a: ValIdx,
        b: ValIdx,
        c: ValIdx,
    },
    /// Consolidated `v128 -> i32` SIMD reduction op (see [`VReduceOp`], `#3491`).
    VReduce {
        op: VReduceOp,
        a: ValIdx,
    },
    /// Widening 64×64→128 integer multiply (`i64.mul_wide_u` / `i64.mul_wide_s`, `#3528`):
    /// multiplies two `i64` operands (unsigned when `!signed`, signed when `signed`) and yields
    /// `(lo: i64, hi: i64)` (pure, never traps).
    WideMul {
        signed: bool,
        a: ValIdx,
        b: ValIdx,
    },
    /// 128-bit wrapping add/sub (`i64.add128` / `i64.sub128`, `#3528`): computes
    /// `(a_lo, a_hi) ± (b_lo, b_hi) mod 2^128` over four `i64` operands and yields
    /// `(lo: i64, hi: i64)` (pure, never traps).
    WideAddSub {
        sub: bool,
        a_lo: ValIdx,
        a_hi: ValIdx,
        b_lo: ValIdx,
        b_hi: ValIdx,
    },
}

// Every instruction is 24 bytes, `Copy`, and zero-allocation (`#2713`, `#3495`).
const _: () = {
    assert!(core::mem::size_of::<Inst>() == 24);
};

/// Side-pool payload for [`Inst::CapCall`] in [`Func::cap_calls`] (`#3495`).
/// `sig` is stored inline on [`Inst::CapCall`] so result-type derivation and type-index remapping
/// never touch this side-pool.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct CapCall {
    pub type_id: u32,
    pub op: u32,
    pub handle: ValIdx,
    pub args: ValSpan,
}

/// What an instruction can do **besides** producing its SSA result(s) — the single source of truth
/// the optimizer (`temen-opt`) consults for legality (see `OPT.md`, "the equivalence contract"). The
/// four axes are orthogonal; a **pure** value op (register-to-register, always the same result, no
/// fault) has all four `false`. Built by [`Inst::effects`], whose match is exhaustive on purpose (no
/// wildcard): a new `Inst` variant must fail to compile until it is classified there, so the optimizer
/// can never silently treat an unknown effect as pure.
///
/// Conservative by construction — when in doubt an axis is set (a spurious effect only forgoes an
/// optimization; a missed one would miscompile). `reads_mem`/`writes_mem` mean **guest linear
/// memory**; every other kind of runtime state (the handle table via `cap.self`, the per-vCPU TLS
/// word, fiber/thread tables, fences) is folded into `side_effect`.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct Effects {
    /// May raise a deterministic trap: an out-of-window / misaligned access, div/rem by zero or
    /// signed `INT_MIN/-1`, a trapping float→int, an out-of-range table/handle index, or a
    /// noreturn-class fault. A trapping op is observable — it may not be deleted, and two trapping
    /// ops may not be reordered past one another.
    pub can_trap: bool,
    /// Reads guest linear memory.
    pub reads_mem: bool,
    /// Writes guest linear memory (or other in-window state the "same final memory window" invariant
    /// pins).
    pub writes_mem: bool,
    /// Any **other** effect that bars removal and reordering: a call or host `call.cap` (arbitrary
    /// host-visible effect), a stack switch / non-falling-through control transfer
    /// (`cont.*`/`suspend`/`setjmp`/`longjmp`), a thread spawn/join or futex wait/notify, a fence, or
    /// a read/write of mutable runtime state outside linear memory (`vcpu.tls`, `cap.self`,
    /// `gc.roots`, the durable shadow base).
    pub side_effect: bool,
}

impl Effects {
    /// A **pure** value op: no trap, no memory access, no other effect. Freely removable when dead,
    /// reorderable, and CSE-able.
    pub fn is_pure(&self) -> bool {
        !self.can_trap && !self.reads_mem && !self.writes_mem && !self.side_effect
    }
    /// Safe to delete when **all** of its results are unused: it cannot trap, cannot write memory, and
    /// has no other side effect. A dead *read* is removable (reading has no observable effect), so
    /// `reads_mem` alone does not block removal.
    pub fn removable_if_dead(&self) -> bool {
        !self.can_trap && !self.writes_mem && !self.side_effect
    }
}

/// Resolve `types[ty]` as a [`TypeEntry::Func`] signature (`#3492`).
#[inline]
pub fn func_sig(types: &[TypeEntry], ty: u32) -> Option<&FuncType> {
    match types.get(ty as usize)? {
        TypeEntry::Func(ft) => Some(ft),
        TypeEntry::Interface(_) => None,
    }
}

/// Resolve op `op` of interface `types[ty]` to `(sig_type_idx, &FuncType)` (`#3492`).
#[inline]
pub fn iface_op_sig_idx(types: &[TypeEntry], ty: u32, op: u32) -> Option<(u32, &FuncType)> {
    match types.get(ty as usize)? {
        TypeEntry::Interface(elems) => {
            let elem = elems.get(op as usize)?;
            let ft = func_sig(types, elem.ty)?;
            Some((elem.ty, ft))
        }
        TypeEntry::Func(_) => None,
    }
}

/// Resolve op `op` of `imports[import]` through `types` to `(sig_type_idx, &FuncType)` (`#3492`).
/// A [`ImportShape::Func`] import has exactly op `0`; a [`ImportShape::Interface`] import resolves
/// element `op`.
#[inline]
pub fn import_op_sig_idx<'a>(
    imports: &[Import],
    types: &'a [TypeEntry],
    import: u32,
    op: u32,
) -> Option<(u32, &'a FuncType)> {
    match imports.get(import as usize)?.shape {
        ImportShape::Func(t) if op == 0 => Some((t, func_sig(types, t)?)),
        ImportShape::Func(_) => None,
        ImportShape::Interface(t) => iface_op_sig_idx(types, t, op),
    }
}

/// The operands of an instruction, visited by `$f` (a `&mut ValIdx` or `&ValIdx` sink):
/// the one exhaustive match behind [`Inst::for_each_operand_mut`] and [`Inst::for_each_operand`].
macro_rules! inst_operands {
    ($inst:expr, $vals:expr, $cap_calls:expr, $f:ident, $slice:ident) => {
        match $inst {
            // No value operands.
            Inst::ConstI32(_)
            | Inst::ConstI64(_)
            | Inst::ConstF32(_)
            | Inst::ConstF64(_)
            | Inst::ConstV128(_)
            | Inst::DataSym { .. }
            | Inst::DataSelf { .. }
            | Inst::DataTop
            | Inst::RefFunc { .. }
            | Inst::RefSym { .. }
            | Inst::CapSelfTypeId { .. }
            | Inst::ExportHandle { .. }
            | Inst::VcpuTlsGet
            | Inst::AtomicFence { .. } => {}

            // Exactly one operand, named `a`.
            Inst::IntUn { a, .. }
            | Inst::Convert { a, .. }
            | Inst::FUn { a, .. }
            | Inst::FToISat { a, .. }
            | Inst::FToITrap { a, .. }
            | Inst::IToFConv { a, .. }
            | Inst::Cast { a, .. }
            | Inst::Load { addr: a, .. }
            | Inst::AtomicLoad { addr: a, .. }
            | Inst::VcpuTlsSet { val: a }
            | Inst::Suspend { value: a }
            | Inst::SetJmp { buf: a }
            | Inst::ThreadJoin { handle: a }
            | Inst::Splat { a, .. }
            | Inst::ExtractLane { a, .. }
            | Inst::VUn { a, .. }
            | Inst::VReduce { a, .. }
            | Inst::IntBinImm { a, .. }
            | Inst::IntCmpImm { a, .. }
            | Inst::CapSelfCovers { handle: a, .. }
            | Inst::ImportAttach { handle: a, .. } => {
                $f(a);
            }

            // Exactly two operands, named `a` and `b`.
            Inst::IntBin { a, b, .. }
            | Inst::IntCmp { a, b, .. }
            | Inst::FBin { a, b, .. }
            | Inst::FCmp { a, b, .. }
            | Inst::Store {
                addr: a, value: b, ..
            }
            | Inst::AtomicStore {
                addr: a, value: b, ..
            }
            | Inst::AtomicRmw {
                addr: a, value: b, ..
            }
            | Inst::MemoryNotify {
                addr: a, count: b, ..
            }
            | Inst::ContNew { func: a, arg0: b }
            | Inst::ContResume { k: a, arg: b, .. }
            | Inst::ThreadSpawn {
                arg0: a, arg1: b, ..
            }
            | Inst::ReplaceLane { a, b, .. }
            | Inst::VShift { a, amt: b, .. }
            | Inst::Shuffle { a, b, .. }
            | Inst::VBin { a, b, .. }
            | Inst::WideMul { a, b, .. } => {
                $f(a);
                $f(b);
            }

            // Three operands.
            Inst::Select { cond, a, b } => {
                $f(cond);
                $f(a);
                $f(b);
            }
            Inst::MemCopy { dst, src, len } => {
                $f(dst);
                $f(src);
                $f(len);
            }
            Inst::MemFill { dst, val, len } => {
                $f(dst);
                $f(val);
                $f(len);
            }
            Inst::Fma { a, b, c, .. } | Inst::VTernary { a, b, c, .. } => {
                $f(a);
                $f(b);
                $f(c);
            }
            Inst::WideAddSub {
                a_lo,
                a_hi,
                b_lo,
                b_hi,
                ..
            } => {
                $f(a_lo);
                $f(a_hi);
                $f(b_lo);
                $f(b_hi);
            }
            Inst::AtomicCmpxchg {
                addr,
                expected,
                replacement,
                ..
            } => {
                $f(addr);
                $f(expected);
                $f(replacement);
            }
            Inst::MemoryWait {
                addr,
                expected,
                timeout,
                ..
            } => {
                $f(addr);
                $f(expected);
                $f(timeout);
            }

            // Variable-length operand lists stored in flat `vals` pool.
            Inst::Call { args, .. } | Inst::CallImport { args, .. } => {
                for v in args.$slice($vals) {
                    $f(v);
                }
            }
            Inst::CallIndirect { idx, args, .. }
            | Inst::CallImportDyn {
                handle: idx, args, ..
            }
            | Inst::CallSym {
                handle: idx, args, ..
            } => {
                $f(idx);
                for v in args.$slice($vals) {
                    $f(v);
                }
            }
            Inst::CapCall { idx, .. } => {
                let c = &mut $cap_calls[*idx as usize];
                $f(&mut c.handle);
                for v in c.args.$slice($vals) {
                    $f(v);
                }
            }
        }
    };
}

/// Read-only twin of `inst_operands!` (handles `&[CapCall]` cleanly without `&mut`).
macro_rules! inst_operands_ref {
    ($inst:expr, $vals:expr, $cap_calls:expr, $f:ident) => {
        match $inst {
            Inst::ConstI32(_)
            | Inst::ConstI64(_)
            | Inst::ConstF32(_)
            | Inst::ConstF64(_)
            | Inst::ConstV128(_)
            | Inst::DataSym { .. }
            | Inst::DataSelf { .. }
            | Inst::DataTop
            | Inst::RefFunc { .. }
            | Inst::RefSym { .. }
            | Inst::CapSelfTypeId { .. }
            | Inst::ExportHandle { .. }
            | Inst::VcpuTlsGet
            | Inst::AtomicFence { .. } => {}

            Inst::IntUn { a, .. }
            | Inst::Convert { a, .. }
            | Inst::FUn { a, .. }
            | Inst::FToISat { a, .. }
            | Inst::FToITrap { a, .. }
            | Inst::IToFConv { a, .. }
            | Inst::Cast { a, .. }
            | Inst::Load { addr: a, .. }
            | Inst::AtomicLoad { addr: a, .. }
            | Inst::VcpuTlsSet { val: a }
            | Inst::Suspend { value: a }
            | Inst::SetJmp { buf: a }
            | Inst::ThreadJoin { handle: a }
            | Inst::Splat { a, .. }
            | Inst::ExtractLane { a, .. }
            | Inst::VUn { a, .. }
            | Inst::VReduce { a, .. }
            | Inst::IntBinImm { a, .. }
            | Inst::IntCmpImm { a, .. }
            | Inst::CapSelfCovers { handle: a, .. }
            | Inst::ImportAttach { handle: a, .. } => {
                $f(a);
            }

            Inst::IntBin { a, b, .. }
            | Inst::IntCmp { a, b, .. }
            | Inst::FBin { a, b, .. }
            | Inst::FCmp { a, b, .. }
            | Inst::Store {
                addr: a, value: b, ..
            }
            | Inst::AtomicStore {
                addr: a, value: b, ..
            }
            | Inst::AtomicRmw {
                addr: a, value: b, ..
            }
            | Inst::MemoryNotify {
                addr: a, count: b, ..
            }
            | Inst::ContNew { func: a, arg0: b }
            | Inst::ContResume { k: a, arg: b, .. }
            | Inst::ThreadSpawn {
                arg0: a, arg1: b, ..
            }
            | Inst::ReplaceLane { a, b, .. }
            | Inst::VShift { a, amt: b, .. }
            | Inst::Shuffle { a, b, .. }
            | Inst::VBin { a, b, .. }
            | Inst::WideMul { a, b, .. } => {
                $f(a);
                $f(b);
            }

            Inst::Select { cond, a, b } => {
                $f(cond);
                $f(a);
                $f(b);
            }
            Inst::MemCopy { dst, src, len } => {
                $f(dst);
                $f(src);
                $f(len);
            }
            Inst::MemFill { dst, val, len } => {
                $f(dst);
                $f(val);
                $f(len);
            }
            Inst::Fma { a, b, c, .. } | Inst::VTernary { a, b, c, .. } => {
                $f(a);
                $f(b);
                $f(c);
            }
            Inst::WideAddSub {
                a_lo,
                a_hi,
                b_lo,
                b_hi,
                ..
            } => {
                $f(a_lo);
                $f(a_hi);
                $f(b_lo);
                $f(b_hi);
            }
            Inst::AtomicCmpxchg {
                addr,
                expected,
                replacement,
                ..
            } => {
                $f(addr);
                $f(expected);
                $f(replacement);
            }
            Inst::MemoryWait {
                addr,
                expected,
                timeout,
                ..
            } => {
                $f(addr);
                $f(expected);
                $f(timeout);
            }

            Inst::Call { args, .. } | Inst::CallImport { args, .. } => {
                for v in args.slice($vals) {
                    $f(v);
                }
            }
            Inst::CallIndirect { idx, args, .. }
            | Inst::CallImportDyn {
                handle: idx, args, ..
            }
            | Inst::CallSym {
                handle: idx, args, ..
            } => {
                $f(idx);
                for v in args.slice($vals) {
                    $f(v);
                }
            }
            Inst::CapCall { idx, .. } => {
                let c = &$cap_calls[*idx as usize];
                $f(&c.handle);
                for v in c.args.slice($vals) {
                    $f(v);
                }
            }
        }
    };
}

/// The operands of a terminator, visited by `$f`: the one exhaustive match behind
/// [`Terminator::for_each_operand_mut`] and [`Terminator::for_each_operand`].
macro_rules! term_operands {
    ($term:expr, $vals:expr, $edges:expr, $f:ident, $slice:ident) => {
        match $term {
            Terminator::Br { args, .. } => {
                for v in args.$slice($vals) {
                    $f(v);
                }
            }
            Terminator::BrIf {
                cond,
                then_args,
                else_args,
                ..
            } => {
                $f(cond);
                for v in then_args.$slice($vals) {
                    $f(v);
                }
                for v in else_args.$slice($vals) {
                    $f(v);
                }
            }
            Terminator::BrTable {
                idx,
                targets,
                default: (_, default_args),
            } => {
                $f(idx);
                for &(_, args) in targets.slice($edges) {
                    for v in args.$slice($vals) {
                        $f(v);
                    }
                }
                for v in default_args.$slice($vals) {
                    $f(v);
                }
            }
            Terminator::Return(vals) | Terminator::ReturnCall { args: vals, .. } => {
                for v in vals.$slice($vals) {
                    $f(v);
                }
            }
            Terminator::ReturnCallIndirect { idx, args, .. } => {
                $f(idx);
                for v in args.$slice($vals) {
                    $f(v);
                }
            }
            Terminator::LongJmp { buf, val } => {
                $f(buf);
                $f(val);
            }
            Terminator::Unreachable => {}
        }
    };
}

impl Inst {
    /// The `(type_id, op)` this instruction hands the host's shared `call.cap` dispatch entry, when it
    /// calls a capability op: a `call.cap`'s own pair, and the reserved packings of the import forms —
    /// [`CAP_IMPORT_TYPE_ID`] with `slot | consumer_op << 16` (a `call.sym` is a flat import, consumer
    /// op `0`) and [`CAP_DYN_TYPE_ID`] with `type_idx | op << 16`. `None` for every other instruction.
    pub fn host_dispatch(&self, cap_calls: &[CapCall]) -> Option<(u32, u32)> {
        match *self {
            Inst::CapCall { idx, .. } => {
                let c = &cap_calls[idx as usize];
                Some((c.type_id, c.op))
            }
            Inst::CallImport { import, op, .. } => Some((CAP_IMPORT_TYPE_ID, import | (op << 16))),
            Inst::CallSym { import, .. } => Some((CAP_IMPORT_TYPE_ID, import)),
            Inst::CallImportDyn { ty, op, .. } => Some((CAP_DYN_TYPE_ID, ty | (op << 16))),
            _ => None,
        }
    }

    /// The resolved signature index (into `types`) and argument [`ValSpan`] of each call
    /// [`Inst::host_dispatch`] names: `call.cap`, `call.import`, `call.sym`, and `call.import.dyn`
    /// (`#3492`, `#3495`).
    pub fn host_call_span(
        &self,
        cap_calls: &[CapCall],
        imports: &[Import],
        types: &[TypeEntry],
    ) -> Option<(u32, ValSpan)> {
        match *self {
            Inst::CapCall { sig, idx } => Some((sig, cap_calls[idx as usize].args)),
            Inst::CallImport { import, op, args } => {
                Some((import_op_sig_idx(imports, types, import, op)?.0, args))
            }
            Inst::CallSym { import, args, .. } => {
                Some((import_op_sig_idx(imports, types, import, 0)?.0, args))
            }
            Inst::CallImportDyn { ty, op, args, .. } => {
                Some((iface_op_sig_idx(types, ty, op)?.0, args))
            }
            _ => None,
        }
    }

    /// Like [`Inst::host_call_span`], resolving the argument slice against `pools`.
    pub fn host_call<'a>(
        &self,
        pools: FuncPools<'a>,
        imports: &[Import],
        types: &[TypeEntry],
    ) -> Option<(u32, &'a [ValIdx])> {
        let (sig, span) = self.host_call_span(pools.cap_calls, imports, types)?;
        Some((sig, pools.vals(span)))
    }

    /// The import-table index this instruction carries, read: the forms [`import_slot_mut`]
    /// rewrites (`call.sym`, `call.import`, `import.attach`). `None` for every other instruction.
    pub fn import_slot(&self) -> Option<u32> {
        match *self {
            Inst::CallSym { import, .. }
            | Inst::CallImport { import, .. }
            | Inst::ImportAttach { import, .. } => Some(import),
            _ => None,
        }
    }

    /// This instruction's [`Effects`] — the optimizer's legality oracle. Exhaustive by design (no
    /// wildcard arm) so adding an `Inst` variant forces a classification decision here.
    pub fn effects(&self) -> Effects {
        let fx = |can_trap, reads_mem, writes_mem, side_effect| Effects {
            can_trap,
            reads_mem,
            writes_mem,
            side_effect,
        };
        match self {
            Inst::ConstI32(_)
            | Inst::ConstI64(_)
            | Inst::ConstF32(_)
            | Inst::ConstF64(_)
            | Inst::ConstV128(_)
            | Inst::IntCmp { .. }
            | Inst::IntCmpImm { .. }
            | Inst::IntUn { .. }
            | Inst::Convert { .. }
            | Inst::Select { .. }
            | Inst::FBin { .. }
            | Inst::FUn { .. }
            | Inst::FCmp { .. }
            | Inst::FToISat { .. }
            | Inst::IToFConv { .. }
            | Inst::Cast { .. }
            | Inst::Fma { .. }
            | Inst::WideMul { .. }
            | Inst::WideAddSub { .. }
            | Inst::RefFunc { .. }
            | Inst::RefSym { .. }
            | Inst::DataSym { .. }
            | Inst::DataSelf { .. }
            | Inst::DataTop
            | Inst::Splat { .. }
            | Inst::ExtractLane { .. }
            | Inst::ReplaceLane { .. }
            | Inst::VShift { .. }
            | Inst::Shuffle { .. }
            | Inst::VUn { .. }
            | Inst::VBin { .. }
            | Inst::VTernary { .. }
            | Inst::VReduce { .. } => Effects::default(),

            Inst::IntBin { op, .. } | Inst::IntBinImm { op, .. } => fx(
                matches!(op, BinOp::DivS | BinOp::DivU | BinOp::RemS | BinOp::RemU),
                false,
                false,
                false,
            ),
            Inst::FToITrap { .. } => fx(true, false, false, false),

            Inst::Load { .. } => fx(true, true, false, false),
            Inst::Store { .. } | Inst::MemFill { .. } => fx(true, false, true, false),
            Inst::MemCopy { .. } => fx(true, true, true, false),

            Inst::AtomicLoad { .. } => fx(true, true, false, true),
            Inst::AtomicStore { .. } => fx(true, false, true, true),
            Inst::AtomicRmw { .. } | Inst::AtomicCmpxchg { .. } => fx(true, true, true, true),
            Inst::AtomicFence { .. } => fx(false, false, false, true),
            Inst::MemoryWait { .. } => fx(true, true, false, true),
            Inst::MemoryNotify { .. } => fx(false, false, false, true),

            Inst::Call { .. }
            | Inst::CallIndirect { .. }
            | Inst::CallImport { .. }
            | Inst::CallImportDyn { .. }
            | Inst::CallSym { .. }
            | Inst::CapCall { .. } => fx(true, true, true, true),
            Inst::ExportHandle { .. } => fx(false, false, false, true),
            Inst::ImportAttach { .. } => fx(true, true, true, true),

            Inst::ContNew { .. } => fx(false, false, false, true),
            Inst::ContResume { .. } | Inst::Suspend { .. } => fx(true, true, true, true),
            Inst::SetJmp { .. } => fx(true, false, true, true),
            Inst::ThreadSpawn { .. } => fx(false, true, true, true),
            Inst::ThreadJoin { .. } => fx(true, true, true, true),

            Inst::VcpuTlsGet | Inst::VcpuTlsSet { .. } => fx(false, false, false, true),
            Inst::CapSelfTypeId { .. } | Inst::CapSelfCovers { .. } => {
                fx(false, false, false, true)
            }
        }
    }

    /// Apply `f` to **every value operand** of this instruction, in place, resolving span/side-pool
    /// operands in `vals` and `cap_calls`. Exhaustive on purpose (no wildcard arm).
    pub fn for_each_operand_mut(
        &mut self,
        vals: &mut [ValIdx],
        cap_calls: &mut [CapCall],
        f: &mut impl FnMut(&mut ValIdx),
    ) {
        inst_operands!(self, vals, cap_calls, f, slice_mut)
    }

    /// [`Inst::for_each_operand_mut`], reading against `vals` and `cap_calls`.
    pub fn for_each_operand(
        &self,
        vals: &[ValIdx],
        cap_calls: &[CapCall],
        f: &mut impl FnMut(&ValIdx),
    ) {
        inst_operands_ref!(self, vals, cap_calls, f)
    }

    /// Derive the SSA result types appended by this instruction — the single source of truth shared
    /// by [`frame_layout::compute_func_regs_into`], [`Inst::result_count`], `temen-verify`, and
    /// `temen-wasm-jit` (`#3489`, Invariant #15).
    ///
    /// Returns `None` only when a dynamic lookup (`func_results`, `imports`, `types`, or
    /// `select_ty`) fails to resolve.
    pub fn result_types<'a>(
        &self,
        func_results: impl FnOnce(FuncIdx) -> Option<&'a [ValType]>,
        imports: &'a [Import],
        types: &'a [TypeEntry],
        select_ty: impl FnOnce(ValIdx) -> Option<ValType>,
    ) -> Option<InstResultTypes<'a>> {
        let sig_results = |t: u32| Some(InstResultTypes::Row(&func_sig(types, t)?.results));
        Some(match self {
            Inst::Store { .. }
            | Inst::MemCopy { .. }
            | Inst::MemFill { .. }
            | Inst::AtomicStore { .. }
            | Inst::AtomicFence { .. }
            | Inst::VcpuTlsSet { .. } => InstResultTypes::None,
            Inst::ConstI32(_)
            | Inst::IntCmp { .. }
            | Inst::IntCmpImm { .. }
            | Inst::FCmp { .. }
            | Inst::RefFunc { .. }
            | Inst::RefSym { .. }
            | Inst::ExportHandle { .. }
            | Inst::ImportAttach { .. }
            | Inst::CapSelfTypeId { .. }
            | Inst::CapSelfCovers { .. }
            | Inst::SetJmp { .. }
            | Inst::ThreadSpawn { .. }
            | Inst::MemoryWait { .. }
            | Inst::MemoryNotify { .. }
            | Inst::VReduce { .. } => InstResultTypes::One(ValType::I32),
            Inst::ConstI64(_)
            | Inst::DataSym { .. }
            | Inst::DataSelf { .. }
            | Inst::DataTop
            | Inst::VcpuTlsGet
            | Inst::ContNew { .. }
            | Inst::Suspend { .. } => InstResultTypes::One(ValType::I64),
            Inst::ConstF32(_) => InstResultTypes::One(ValType::F32),
            Inst::ConstF64(_) => InstResultTypes::One(ValType::F64),
            Inst::IntBin { ty, .. }
            | Inst::IntBinImm { ty, .. }
            | Inst::IntUn { ty, .. }
            | Inst::AtomicLoad { ty, .. }
            | Inst::AtomicRmw { ty, .. }
            | Inst::AtomicCmpxchg { ty, .. } => InstResultTypes::One(ty.val()),
            Inst::FBin { ty, .. } | Inst::FUn { ty, .. } | Inst::Fma { ty, .. } => {
                InstResultTypes::One(ty.val())
            }
            Inst::Convert { op, .. } => InstResultTypes::One(op.sig().2),
            Inst::Cast { op, .. } => InstResultTypes::One(op.sig().2),
            Inst::FToISat { op, .. } | Inst::FToITrap { op, .. } => {
                InstResultTypes::One(op.parts().1.val())
            }
            Inst::IToFConv { op, .. } => InstResultTypes::One(op.parts().1.val()),
            Inst::Load { op, .. } => InstResultTypes::One(op.info().1),
            Inst::Select { a, .. } => InstResultTypes::One(select_ty(*a)?),
            Inst::ExtractLane { shape, .. } => InstResultTypes::One(shape.lane_val()),
            Inst::ConstV128(_)
            | Inst::Splat { .. }
            | Inst::ReplaceLane { .. }
            | Inst::VShift { .. }
            | Inst::Shuffle { .. }
            | Inst::VUn { .. }
            | Inst::VBin { .. }
            | Inst::VTernary { .. } => InstResultTypes::One(ValType::V128),
            Inst::Call { func, .. } => InstResultTypes::Row(func_results(*func)?),
            Inst::CallIndirect { ty, .. } => sig_results(*ty)?,
            Inst::CapCall { sig, .. } => sig_results(*sig)?,
            Inst::CallImport { import, op, .. } => {
                InstResultTypes::Row(&import_op_sig_idx(imports, types, *import, *op)?.1.results)
            }
            Inst::CallSym { import, .. } => {
                InstResultTypes::Row(&import_op_sig_idx(imports, types, *import, 0)?.1.results)
            }
            Inst::CallImportDyn { ty, op, .. } => {
                InstResultTypes::Row(&iface_op_sig_idx(types, *ty, *op)?.1.results)
            }
            Inst::ContResume { .. } => InstResultTypes::Two(ValType::I32, ValType::I64),
            Inst::ThreadJoin { .. } | Inst::WideMul { .. } | Inst::WideAddSub { .. } => {
                InstResultTypes::Two(ValType::I64, ValType::I64)
            }
        })
    }

    /// How many values this instruction appends at the next flat SSA indices.
    ///
    /// Derived from [`Inst::result_types`] (Invariant #15); malformed indices report `0`.
    pub fn result_count(
        &self,
        fn_results: &[usize],
        imports: &[Import],
        types: &[TypeEntry],
    ) -> usize {
        if let Inst::Call { func, .. } = self {
            return fn_results.get(*func as usize).copied().unwrap_or(0);
        }
        self.result_types(|_| Some(&[]), imports, types, |_| Some(ValType::I32))
            .map_or(0, |r| r.len())
    }
}

/// The SSA result types an instruction appends to the running block-local value vector (`#3489`).
/// Alloc-free for the common 0/1/2-result cases; call results borrow directly from `funcs`/`types`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum InstResultTypes<'a> {
    /// No value (`store`, bulk memory, `longjmp`, `vcpu.tls.set`, `atomic.fence`).
    None,
    /// One result — the vast majority of ops.
    One(ValType),
    /// A `(status, value)` pair (`cont.resume`, `thread.join`).
    Two(ValType, ValType),
    /// A call's result row (`callee.results` / `types[sig].results`).
    Row(&'a [ValType]),
}

impl InstResultTypes<'_> {
    /// Number of result values in this row.
    #[inline]
    pub fn len(&self) -> usize {
        match self {
            Self::None => 0,
            Self::One(_) => 1,
            Self::Two(_, _) => 2,
            Self::Row(r) => r.len(),
        }
    }

    /// True if this instruction produces no values.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Append these result types to `out`, in order.
    #[inline]
    pub fn append_to(&self, out: &mut Vec<ValType>) {
        match self {
            Self::None => {}
            Self::One(t) => out.push(*t),
            Self::Two(a, b) => {
                out.push(*a);
                out.push(*b);
            }
            Self::Row(r) => out.extend_from_slice(r),
        }
    }
}

/// A function signature — the immediate carried by `call.dyn` and (later) the
/// function-table type ids. Equality is structural (the runtime "type_id" check).
#[derive(Clone, PartialEq, Eq, Hash, Debug, Default)]
pub struct FuncType {
    pub params: Vec<ValType>,
    pub results: Vec<ValType>,
}

/// One branch edge: a target block plus the span of argument values in [`Func::vals`].
pub type Edge = (BlockIdx, ValSpan);

/// Block terminators. Exactly one per block; only at the block end. `Copy`, 32 bytes, zero heap
/// allocations (`#3495`).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Terminator {
    /// Unconditional branch with block arguments.
    Br { target: BlockIdx, args: ValSpan },
    /// Two-target conditional branch (no implicit fallthrough, §3b). `cond` is `i32`.
    BrIf {
        cond: ValIdx,
        then_blk: BlockIdx,
        then_args: ValSpan,
        else_blk: BlockIdx,
        else_args: ValSpan,
    },
    /// Indexed multi-way branch. `idx` (`i32`) selects `targets[idx]`, or `default`
    /// when out of range. Each edge carries its own block arguments.
    BrTable {
        idx: ValIdx,
        targets: EdgeSpan,
        default: Edge,
    },
    /// Return values matching the function's result signature.
    Return(ValSpan),
    /// Tail call (`return_call`): replace the current frame with a direct callee
    /// whose results are this function's results. Args match the callee's params.
    ReturnCall { func: FuncIdx, args: ValSpan },
    /// Indirect tail call (`return_call.dyn`): like [`Terminator::ReturnCall`]
    /// but dispatched through the function table (masked + signature-checked, §3c).
    ReturnCallIndirect {
        /// Index into [`Module::types`] naming the [`TypeEntry::Func`] signature to
        /// runtime-check the selected function against (FuncType interning, #922).
        ty: u32,
        idx: ValIdx,
        args: ValSpan,
    },
    /// `longjmp` (the `<setjmp.h>` non-local jump, `#3494`). Reads the checkpoint token from the
    /// guest `jmp_buf` at byte offset `buf` (`i64`), **unwinds** the call stack back to the
    /// captured [`Inst::SetJmp`] frame, restores the data-stack pointer, and re-enters at the
    /// `setjmp` continuation, making *that* `setjmp` evaluate to `val` (`i32`; a `0` `val` becomes
    /// `1`, per C). Never falls through, so it is a block terminator. A stale/forged token, or a
    /// checkpoint whose frame has already returned, **traps** (in-sandbox; §3b totality).
    LongJmp { buf: ValIdx, val: ValIdx },
    /// Abort: control must not reach here. Delivers a trap to the host (§3b/§5).
    /// Covers both `unreachable` and language-level `trap`/`assert` failure.
    Unreachable,
}

const _: () = {
    assert!(core::mem::size_of::<Terminator>() <= 32);
};

impl Terminator {
    /// Edge `k` of this terminator as `(target, ValSpan)` (in `br_table` order, default last).
    #[inline]
    pub fn edge_span(&self, edges: &[Edge], k: usize) -> Option<Edge> {
        match *self {
            Terminator::Br { target, args } if k == 0 => Some((target, args)),
            Terminator::BrIf {
                then_blk,
                then_args,
                ..
            } if k == 0 => Some((then_blk, then_args)),
            Terminator::BrIf {
                else_blk,
                else_args,
                ..
            } if k == 1 => Some((else_blk, else_args)),
            Terminator::BrTable {
                targets, default, ..
            } => {
                let ts = targets.slice(edges);
                if k < ts.len() {
                    Some(ts[k])
                } else if k == ts.len() {
                    Some(default)
                } else {
                    None
                }
            }
            _ => None,
        }
    }

    /// Edge `k` resolved against `vals` and `edges`.
    #[inline]
    pub fn edge<'a>(
        &self,
        vals: &'a [ValIdx],
        edges: &[Edge],
        k: usize,
    ) -> Option<(BlockIdx, &'a [ValIdx])> {
        let (b, span) = self.edge_span(edges, k)?;
        Some((b, span.slice(vals)))
    }

    /// All edges of this terminator resolved against `vals` and `edges`.
    pub fn edges<'a>(&self, vals: &'a [ValIdx], edges: &[Edge]) -> Vec<(BlockIdx, &'a [ValIdx])> {
        (0..).map_while(|k| self.edge(vals, edges, k)).collect()
    }

    /// Apply `f` to every **value operand** of this terminator, in place.
    pub fn for_each_operand_mut(
        &mut self,
        vals: &mut [ValIdx],
        edges: &[Edge],
        f: &mut impl FnMut(&mut ValIdx),
    ) {
        term_operands!(self, vals, edges, f, slice_mut)
    }

    /// [`Terminator::for_each_operand_mut`], reading.
    pub fn for_each_operand(&self, vals: &[ValIdx], edges: &[Edge], f: &mut impl FnMut(&ValIdx)) {
        term_operands!(self, vals, edges, f, slice)
    }

    /// Apply `f` to every branch target of this terminator, in place, in `edge` order.
    pub fn for_each_target_mut(&mut self, edges: &mut [Edge], f: &mut impl FnMut(&mut BlockIdx)) {
        match self {
            Terminator::Br { target, .. } => f(target),
            Terminator::BrIf {
                then_blk, else_blk, ..
            } => {
                f(then_blk);
                f(else_blk);
            }
            Terminator::BrTable {
                targets, default, ..
            } => {
                for (t, _) in targets.slice_mut(edges) {
                    f(t);
                }
                f(&mut default.0);
            }
            Terminator::Return(_)
            | Terminator::ReturnCall { .. }
            | Terminator::ReturnCallIndirect { .. }
            | Terminator::LongJmp { .. }
            | Terminator::Unreachable => {}
        }
    }

    /// Apply `f` to every branch target of this terminator, reading, in `edge` order.
    pub fn for_each_target(&self, edges: &[Edge], f: &mut impl FnMut(BlockIdx)) {
        match *self {
            Terminator::Br { target, .. } => f(target),
            Terminator::BrIf {
                then_blk, else_blk, ..
            } => {
                f(then_blk);
                f(else_blk);
            }
            Terminator::BrTable {
                targets, default, ..
            } => {
                for &(t, _) in targets.slice(edges) {
                    f(t);
                }
                f(default.0);
            }
            Terminator::Return(_)
            | Terminator::ReturnCall { .. }
            | Terminator::ReturnCallIndirect { .. }
            | Terminator::LongJmp { .. }
            | Terminator::Unreachable => {}
        }
    }
}

/// A basic block descriptor inside a flat-pool [`Func`] (`#3495`): a dominance-certificate parent,
/// spans into [`Func::types`] and [`Func::insts`], and one inline terminator.
///
/// SSA values are numbered function-flat in block order (`#3496`): block 0's params start at `0`,
/// followed by block 0's instruction results, then block 1's params, block 1's instruction results,
/// and so on. An operand may directly reference any earlier value defined in this block or any
/// proper ancestor in the `parent` dominance certificate.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Block {
    /// This block's parent in the function's dominance certificate (DESIGN.md §3a): an earlier
    /// block that dominates it. The entry block has none and holds `0`.
    pub parent: BlockIdx,
    /// Span into [`Func::types`] for this block's parameter types.
    pub params: TypeSpan,
    /// Span into [`Func::insts`] for this block's straight-line instructions.
    pub insts: InstSpan,
    pub term: Terminator,
}

const _: () = {
    assert!(core::mem::size_of::<Block>() <= 56);
};

/// A function: signature plus flat per-function pools (`#3495`).
///
/// `blocks[0]` is the entry block, whose parameter types must equal `params` (§3b). Every
/// non-empty span stored in `Block` / `Inst` / `Terminator` owns a disjoint slice of its pool so
/// in-place operand/target rewrites never alias.
#[derive(Clone, Debug, Default)]
pub struct Func {
    pub params: Vec<ValType>,
    pub results: Vec<ValType>,
    pub blocks: Vec<Block>,
    /// Flat pool of block parameter types (`Block::params` spans).
    pub types: Vec<ValType>,
    /// Flat pool of instructions (`Block::insts` spans).
    pub insts: Vec<Inst>,
    /// Flat pool of SSA value operands (`ValSpan` in `Inst` and `Terminator`).
    pub vals: Vec<ValIdx>,
    /// Flat pool of `BrTable` target edges (`EdgeSpan` in `Terminator::BrTable`).
    pub edges: Vec<Edge>,
    /// Flat side-pool for [`Inst::CapCall`] payloads (empty unless `call.cap` is present).
    pub cap_calls: Vec<CapCall>,
    /// Flat side-pool for [`Inst::Shuffle`] 16-byte lane masks (empty unless `shuffle` is present).
    pub shuffles: Vec<[u8; 16]>,
    /// Flat byte pool for object-dialect [`Inst::DataSym`]/[`Inst::RefSym`] symbol names.
    pub syms: Vec<u8>,
}

/// Semantic equality over two [`Inst`]s resolved against their respective [`FuncPools`].
pub fn inst_eq(a: &Inst, pa: FuncPools<'_>, b: &Inst, pb: FuncPools<'_>) -> bool {
    match (*a, *b) {
        (Inst::Call { func: fa, args: aa }, Inst::Call { func: fb, args: ab }) => {
            fa == fb && pa.vals(aa) == pb.vals(ab)
        }
        (Inst::RefSym { name: na }, Inst::RefSym { name: nb }) => pa.sym(na) == pb.sym(nb),
        (
            Inst::CallIndirect {
                ty: ta,
                idx: ia,
                args: aa,
            },
            Inst::CallIndirect {
                ty: tb,
                idx: ib,
                args: ab,
            },
        ) => ta == tb && ia == ib && pa.vals(aa) == pb.vals(ab),
        (Inst::CapCall { sig: sa, idx: ia }, Inst::CapCall { sig: sb, idx: ib }) => {
            if sa != sb {
                return false;
            }
            let ca = pa.cap_call(ia);
            let cb = pb.cap_call(ib);
            ca.type_id == cb.type_id
                && ca.op == cb.op
                && ca.handle == cb.handle
                && pa.vals(ca.args) == pb.vals(cb.args)
        }
        (
            Inst::CallImport {
                import: ia,
                op: oa,
                args: aa,
            },
            Inst::CallImport {
                import: ib,
                op: ob,
                args: ab,
            },
        ) => ia == ib && oa == ob && pa.vals(aa) == pb.vals(ab),
        (
            Inst::CallSym {
                import: ia,
                handle: ha,
                args: aa,
            },
            Inst::CallSym {
                import: ib,
                handle: hb,
                args: ab,
            },
        ) => ia == ib && ha == hb && pa.vals(aa) == pb.vals(ab),
        (
            Inst::DataSym {
                name: na,
                addend: aa,
                tls: ta,
            },
            Inst::DataSym {
                name: nb,
                addend: ab,
                tls: tb,
            },
        ) => aa == ab && ta == tb && pa.sym(na) == pb.sym(nb),
        (
            Inst::CallImportDyn {
                ty: ta,
                op: oa,
                handle: ha,
                args: aa,
            },
            Inst::CallImportDyn {
                ty: tb,
                op: ob,
                handle: hb,
                args: ab,
            },
        ) => ta == tb && oa == ob && ha == hb && pa.vals(aa) == pb.vals(ab),
        (
            Inst::Shuffle {
                lanes: la,
                a: aa,
                b: ba,
            },
            Inst::Shuffle {
                lanes: lb,
                a: ab,
                b: bb,
            },
        ) => aa == ab && ba == bb && pa.shuffle(la) == pb.shuffle(lb),
        (x, y) => x == y,
    }
}

/// Semantic equality over two [`Terminator`]s resolved against their respective [`FuncPools`].
pub fn term_eq(a: &Terminator, pa: FuncPools<'_>, b: &Terminator, pb: FuncPools<'_>) -> bool {
    match (*a, *b) {
        (
            Terminator::Br {
                target: ta,
                args: aa,
            },
            Terminator::Br {
                target: tb,
                args: ab,
            },
        ) => ta == tb && pa.vals(aa) == pb.vals(ab),
        (
            Terminator::BrIf {
                cond: ca,
                then_blk: tba,
                then_args: taa,
                else_blk: eba,
                else_args: eaa,
            },
            Terminator::BrIf {
                cond: cb,
                then_blk: tbb,
                then_args: tab,
                else_blk: ebb,
                else_args: eab,
            },
        ) => {
            ca == cb
                && tba == tbb
                && eba == ebb
                && pa.vals(taa) == pb.vals(tab)
                && pa.vals(eaa) == pb.vals(eab)
        }
        (
            Terminator::BrTable {
                idx: ia,
                targets: ta,
                default: da,
            },
            Terminator::BrTable {
                idx: ib,
                targets: tb,
                default: db,
            },
        ) => {
            if ia != ib || da.0 != db.0 || pa.vals(da.1) != pb.vals(db.1) {
                return false;
            }
            let esa = pa.edges(ta);
            let esb = pb.edges(tb);
            esa.len() == esb.len()
                && esa
                    .iter()
                    .zip(esb)
                    .all(|(&(xa, xas), &(xb, xbs))| xa == xb && pa.vals(xas) == pb.vals(xbs))
        }
        (Terminator::Return(aa), Terminator::Return(ab)) => pa.vals(aa) == pb.vals(ab),
        (
            Terminator::ReturnCall { func: fa, args: aa },
            Terminator::ReturnCall { func: fb, args: ab },
        ) => fa == fb && pa.vals(aa) == pb.vals(ab),
        (
            Terminator::ReturnCallIndirect {
                ty: ta,
                idx: ia,
                args: aa,
            },
            Terminator::ReturnCallIndirect {
                ty: tb,
                idx: ib,
                args: ab,
            },
        ) => ta == tb && ia == ib && pa.vals(aa) == pb.vals(ab),
        (x, y) => x == y,
    }
}

impl PartialEq for Func {
    fn eq(&self, other: &Self) -> bool {
        if self.params != other.params
            || self.results != other.results
            || self.blocks.len() != other.blocks.len()
        {
            return false;
        }
        let pa = self.pools();
        let pb = other.pools();
        self.blocks.iter().zip(&other.blocks).all(|(ba, bb)| {
            if ba.parent != bb.parent || self.params_of(ba) != other.params_of(bb) {
                return false;
            }
            let ia = self.insts_of(ba);
            let ib = other.insts_of(bb);
            ia.len() == ib.len()
                && ia.iter().zip(ib).all(|(x, y)| inst_eq(x, pa, y, pb))
                && term_eq(&ba.term, pa, &bb.term, pb)
        })
    }
}

impl Func {
    /// Construct an empty function with the given signature and empty flat pools.
    pub fn new(params: Vec<ValType>, results: Vec<ValType>) -> Self {
        Self {
            params,
            results,
            ..Self::default()
        }
    }

    /// Borrow a read-only [`FuncPools`] view over this function's flat pools.
    #[inline]
    pub fn pools(&self) -> FuncPools<'_> {
        FuncPools {
            vals: &self.vals,
            edges: &self.edges,
            cap_calls: &self.cap_calls,
            shuffles: &self.shuffles,
            syms: &self.syms,
        }
    }

    // ---- Pool read accessors ----

    #[inline]
    pub fn params_of(&self, b: &Block) -> &[ValType] {
        b.params.slice(&self.types)
    }

    #[inline]
    pub fn block_params(&self, bi: usize) -> &[ValType] {
        self.blocks[bi].params.slice(&self.types)
    }

    #[inline]
    pub fn insts_of(&self, b: &Block) -> &[Inst] {
        b.insts.slice(&self.insts)
    }

    #[inline]
    pub fn block_insts(&self, bi: usize) -> &[Inst] {
        self.blocks[bi].insts.slice(&self.insts)
    }

    #[inline]
    pub fn block_insts_mut(&mut self, bi: usize) -> &mut [Inst] {
        self.blocks[bi].insts.slice_mut(&mut self.insts)
    }

    #[inline]
    pub fn vals(&self, span: ValSpan) -> &[ValIdx] {
        span.slice(&self.vals)
    }

    #[inline]
    pub fn vals_mut(&mut self, span: ValSpan) -> &mut [ValIdx] {
        span.slice_mut(&mut self.vals)
    }

    #[inline]
    pub fn edges(&self, span: EdgeSpan) -> &[Edge] {
        span.slice(&self.edges)
    }

    #[inline]
    pub fn edges_mut(&mut self, span: EdgeSpan) -> &mut [Edge] {
        span.slice_mut(&mut self.edges)
    }

    #[inline]
    pub fn cap_call(&self, idx: u32) -> &CapCall {
        &self.cap_calls[idx as usize]
    }

    #[inline]
    pub fn cap_call_mut(&mut self, idx: u32) -> &mut CapCall {
        &mut self.cap_calls[idx as usize]
    }

    #[inline]
    pub fn shuffle(&self, idx: u32) -> &[u8; 16] {
        &self.shuffles[idx as usize]
    }

    #[inline]
    pub fn sym(&self, span: ByteSpan) -> &[u8] {
        span.slice(&self.syms)
    }

    #[inline]
    pub fn term_edge(&self, term: Terminator, k: usize) -> Option<(BlockIdx, &[ValIdx])> {
        term.edge(&self.vals, &self.edges, k)
    }

    #[inline]
    pub fn term_edges(&self, term: Terminator) -> Vec<(BlockIdx, &[ValIdx])> {
        term.edges(&self.vals, &self.edges)
    }

    #[inline]
    pub fn host_dispatch(&self, inst: &Inst) -> Option<(u32, u32)> {
        inst.host_dispatch(&self.cap_calls)
    }

    #[inline]
    pub fn host_call<'a>(
        &'a self,
        inst: &Inst,
        imports: &[Import],
        types: &[TypeEntry],
    ) -> Option<(u32, &'a [ValIdx])> {
        inst.host_call(self.pools(), imports, types)
    }

    // ---- Pool append & IR constructors ----

    #[inline]
    pub fn push_vals(&mut self, slice: &[ValIdx]) -> ValSpan {
        if slice.is_empty() {
            return ValSpan::EMPTY;
        }
        let start = self.vals.len() as u32;
        self.vals.extend_from_slice(slice);
        ValSpan {
            start,
            len: slice.len() as u32,
        }
    }

    #[inline]
    pub fn push_types(&mut self, slice: &[ValType]) -> TypeSpan {
        if slice.is_empty() {
            return TypeSpan::EMPTY;
        }
        let start = self.types.len() as u32;
        self.types.extend_from_slice(slice);
        TypeSpan {
            start,
            len: slice.len() as u32,
        }
    }

    #[inline]
    pub fn push_insts(&mut self, slice: &[Inst]) -> InstSpan {
        if slice.is_empty() {
            return InstSpan::EMPTY;
        }
        let start = self.insts.len() as u32;
        self.insts.extend_from_slice(slice);
        InstSpan {
            start,
            len: slice.len() as u32,
        }
    }

    #[inline]
    pub fn push_edges(&mut self, slice: &[Edge]) -> EdgeSpan {
        if slice.is_empty() {
            return EdgeSpan::EMPTY;
        }
        let start = self.edges.len() as u32;
        self.edges.extend_from_slice(slice);
        EdgeSpan {
            start,
            len: slice.len() as u32,
        }
    }

    #[inline]
    pub fn push_cap_call(&mut self, c: CapCall) -> u32 {
        let idx = self.cap_calls.len() as u32;
        self.cap_calls.push(c);
        idx
    }

    #[inline]
    pub fn push_shuffle(&mut self, lanes: [u8; 16]) -> u32 {
        let idx = self.shuffles.len() as u32;
        self.shuffles.push(lanes);
        idx
    }

    #[inline]
    pub fn push_sym(&mut self, name: &[u8]) -> ByteSpan {
        if name.is_empty() {
            return ByteSpan::EMPTY;
        }
        let start = self.syms.len() as u32;
        self.syms.extend_from_slice(name);
        ByteSpan {
            start,
            len: name.len() as u32,
        }
    }

    /// Append a complete basic block and return its [`BlockIdx`].
    pub fn push_block(
        &mut self,
        parent: BlockIdx,
        params: &[ValType],
        insts: &[Inst],
        term: Terminator,
    ) -> BlockIdx {
        let bi = self.blocks.len() as BlockIdx;
        let params = self.push_types(params);
        let insts = self.push_insts(insts);
        self.blocks.push(Block {
            parent,
            params,
            insts,
            term,
        });
        bi
    }

    #[inline]
    pub fn call(&mut self, func: FuncIdx, args: &[ValIdx]) -> Inst {
        let args = self.push_vals(args);
        Inst::Call { func, args }
    }

    #[inline]
    pub fn call_indirect(&mut self, ty: u32, idx: ValIdx, args: &[ValIdx]) -> Inst {
        let args = self.push_vals(args);
        Inst::CallIndirect { ty, idx, args }
    }

    #[inline]
    pub fn cap_call_inst(
        &mut self,
        type_id: u32,
        op: u32,
        sig: u32,
        handle: ValIdx,
        args: &[ValIdx],
    ) -> Inst {
        let args = self.push_vals(args);
        let idx = self.push_cap_call(CapCall {
            type_id,
            op,
            handle,
            args,
        });
        Inst::CapCall { sig, idx }
    }

    #[inline]
    pub fn call_import(&mut self, import: u32, op: u32, args: &[ValIdx]) -> Inst {
        let args = self.push_vals(args);
        Inst::CallImport { import, op, args }
    }

    #[inline]
    pub fn call_sym(&mut self, import: u32, handle: ValIdx, args: &[ValIdx]) -> Inst {
        let args = self.push_vals(args);
        Inst::CallSym {
            import,
            handle,
            args,
        }
    }

    #[inline]
    pub fn call_import_dyn(&mut self, ty: u32, op: u32, handle: ValIdx, args: &[ValIdx]) -> Inst {
        let args = self.push_vals(args);
        Inst::CallImportDyn {
            ty,
            op,
            handle,
            args,
        }
    }

    #[inline]
    pub fn data_sym(&mut self, name: &[u8], addend: i64, tls: bool) -> Inst {
        let name = self.push_sym(name);
        Inst::DataSym { name, addend, tls }
    }

    #[inline]
    pub fn ref_sym(&mut self, name: &[u8]) -> Inst {
        let name = self.push_sym(name);
        Inst::RefSym { name }
    }

    #[inline]
    pub fn shuffle_inst(&mut self, lanes: [u8; 16], a: ValIdx, b: ValIdx) -> Inst {
        let lanes = self.push_shuffle(lanes);
        Inst::Shuffle { lanes, a, b }
    }

    #[inline]
    pub fn br(&mut self, target: BlockIdx, args: &[ValIdx]) -> Terminator {
        let args = self.push_vals(args);
        Terminator::Br { target, args }
    }

    #[inline]
    pub fn br_if(
        &mut self,
        cond: ValIdx,
        then_blk: BlockIdx,
        then_args: &[ValIdx],
        else_blk: BlockIdx,
        else_args: &[ValIdx],
    ) -> Terminator {
        let then_args = self.push_vals(then_args);
        let else_args = self.push_vals(else_args);
        Terminator::BrIf {
            cond,
            then_blk,
            then_args,
            else_blk,
            else_args,
        }
    }

    pub fn br_table(
        &mut self,
        idx: ValIdx,
        targets: &[(BlockIdx, &[ValIdx])],
        default: (BlockIdx, &[ValIdx]),
    ) -> Terminator {
        let start = self.edges.len() as u32;
        for &(t, args) in targets {
            let span = self.push_vals(args);
            self.edges.push((t, span));
        }
        let targets = EdgeSpan {
            start,
            len: targets.len() as u32,
        };
        let default = (default.0, self.push_vals(default.1));
        Terminator::BrTable {
            idx,
            targets,
            default,
        }
    }

    #[inline]
    pub fn ret(&mut self, vals: &[ValIdx]) -> Terminator {
        Terminator::Return(self.push_vals(vals))
    }

    #[inline]
    pub fn return_call(&mut self, func: FuncIdx, args: &[ValIdx]) -> Terminator {
        let args = self.push_vals(args);
        Terminator::ReturnCall { func, args }
    }

    #[inline]
    pub fn return_call_indirect(&mut self, ty: u32, idx: ValIdx, args: &[ValIdx]) -> Terminator {
        let args = self.push_vals(args);
        Terminator::ReturnCallIndirect { ty, idx, args }
    }

    // ---- Deep-copy helpers (guarantee non-aliasing spans across functions or within a func) ----

    /// Copy an [`Inst`] whose spans live in `src` into `self`'s pools, producing a fresh owned
    /// [`Inst`] with non-aliasing spans.
    pub fn copy_inst_from(&mut self, inst: Inst, src: FuncPools<'_>) -> Inst {
        match inst {
            Inst::Call { func, args } => Inst::Call {
                func,
                args: self.push_vals(src.vals(args)),
            },
            Inst::RefSym { name } => Inst::RefSym {
                name: self.push_sym(src.sym(name)),
            },
            Inst::CallIndirect { ty, idx, args } => Inst::CallIndirect {
                ty,
                idx,
                args: self.push_vals(src.vals(args)),
            },
            Inst::CapCall { sig, idx } => {
                let c = *src.cap_call(idx);
                let args = self.push_vals(src.vals(c.args));
                let idx = self.push_cap_call(CapCall { args, ..c });
                Inst::CapCall { sig, idx }
            }
            Inst::CallImport { import, op, args } => Inst::CallImport {
                import,
                op,
                args: self.push_vals(src.vals(args)),
            },
            Inst::CallSym {
                import,
                handle,
                args,
            } => Inst::CallSym {
                import,
                handle,
                args: self.push_vals(src.vals(args)),
            },
            Inst::DataSym { name, addend, tls } => Inst::DataSym {
                name: self.push_sym(src.sym(name)),
                addend,
                tls,
            },
            Inst::CallImportDyn {
                ty,
                op,
                handle,
                args,
            } => Inst::CallImportDyn {
                ty,
                op,
                handle,
                args: self.push_vals(src.vals(args)),
            },
            Inst::Shuffle { lanes, a, b } => Inst::Shuffle {
                lanes: self.push_shuffle(*src.shuffle(lanes)),
                a,
                b,
            },
            other => other,
        }
    }

    /// Copy a [`Terminator`] whose spans live in `src` into `self`'s pools, producing a fresh
    /// [`Terminator`] with non-aliasing spans.
    pub fn copy_term_from(&mut self, term: Terminator, src: FuncPools<'_>) -> Terminator {
        match term {
            Terminator::Br { target, args } => Terminator::Br {
                target,
                args: self.push_vals(src.vals(args)),
            },
            Terminator::BrIf {
                cond,
                then_blk,
                then_args,
                else_blk,
                else_args,
            } => Terminator::BrIf {
                cond,
                then_blk,
                then_args: self.push_vals(src.vals(then_args)),
                else_blk,
                else_args: self.push_vals(src.vals(else_args)),
            },
            Terminator::BrTable {
                idx,
                targets,
                default,
            } => {
                let ts = src.edges(targets);
                let start = self.edges.len() as u32;
                for &(t, args) in ts {
                    let span = self.push_vals(src.vals(args));
                    self.edges.push((t, span));
                }
                let targets = EdgeSpan {
                    start,
                    len: ts.len() as u32,
                };
                let default = (default.0, self.push_vals(src.vals(default.1)));
                Terminator::BrTable {
                    idx,
                    targets,
                    default,
                }
            }
            Terminator::Return(args) => Terminator::Return(self.push_vals(src.vals(args))),
            Terminator::ReturnCall { func, args } => Terminator::ReturnCall {
                func,
                args: self.push_vals(src.vals(args)),
            },
            Terminator::ReturnCallIndirect { ty, idx, args } => Terminator::ReturnCallIndirect {
                ty,
                idx,
                args: self.push_vals(src.vals(args)),
            },
            other => other,
        }
    }

    /// Duplicate an [`Inst`] already in `self` with freshly allocated non-aliasing spans.
    pub fn clone_inst(&mut self, inst: Inst) -> Inst {
        match inst {
            Inst::Call { func, args } => Inst::Call {
                func,
                args: self.dup_vals(args),
            },
            Inst::RefSym { name } => Inst::RefSym {
                name: self.dup_sym(name),
            },
            Inst::CallIndirect { ty, idx, args } => Inst::CallIndirect {
                ty,
                idx,
                args: self.dup_vals(args),
            },
            Inst::CapCall { sig, idx } => {
                let c = self.cap_calls[idx as usize];
                let args = self.dup_vals(c.args);
                let idx = self.push_cap_call(CapCall { args, ..c });
                Inst::CapCall { sig, idx }
            }
            Inst::CallImport { import, op, args } => Inst::CallImport {
                import,
                op,
                args: self.dup_vals(args),
            },
            Inst::CallSym {
                import,
                handle,
                args,
            } => Inst::CallSym {
                import,
                handle,
                args: self.dup_vals(args),
            },
            Inst::DataSym { name, addend, tls } => Inst::DataSym {
                name: self.dup_sym(name),
                addend,
                tls,
            },
            Inst::CallImportDyn {
                ty,
                op,
                handle,
                args,
            } => Inst::CallImportDyn {
                ty,
                op,
                handle,
                args: self.dup_vals(args),
            },
            Inst::Shuffle { lanes, a, b } => Inst::Shuffle {
                lanes: self.push_shuffle(self.shuffles[lanes as usize]),
                a,
                b,
            },
            other => other,
        }
    }

    /// Duplicate a [`Terminator`] already in `self` with freshly allocated non-aliasing spans.
    pub fn clone_term(&mut self, term: Terminator) -> Terminator {
        match term {
            Terminator::Br { target, args } => Terminator::Br {
                target,
                args: self.dup_vals(args),
            },
            Terminator::BrIf {
                cond,
                then_blk,
                then_args,
                else_blk,
                else_args,
            } => Terminator::BrIf {
                cond,
                then_blk,
                then_args: self.dup_vals(then_args),
                else_blk,
                else_args: self.dup_vals(else_args),
            },
            Terminator::BrTable {
                idx,
                targets,
                default,
            } => {
                let start = self.edges.len() as u32;
                for i in targets.range() {
                    let (t, args) = self.edges[i];
                    let span = self.dup_vals(args);
                    self.edges.push((t, span));
                }
                let targets = EdgeSpan {
                    start,
                    len: targets.len,
                };
                let default = (default.0, self.dup_vals(default.1));
                Terminator::BrTable {
                    idx,
                    targets,
                    default,
                }
            }
            Terminator::Return(args) => Terminator::Return(self.dup_vals(args)),
            Terminator::ReturnCall { func, args } => Terminator::ReturnCall {
                func,
                args: self.dup_vals(args),
            },
            Terminator::ReturnCallIndirect { ty, idx, args } => Terminator::ReturnCallIndirect {
                ty,
                idx,
                args: self.dup_vals(args),
            },
            other => other,
        }
    }

    fn dup_vals(&mut self, span: ValSpan) -> ValSpan {
        if span.is_empty() {
            return ValSpan::EMPTY;
        }
        let start = self.vals.len() as u32;
        self.vals.extend_from_within(span.range());
        ValSpan {
            start,
            len: span.len,
        }
    }

    fn dup_sym(&mut self, span: ByteSpan) -> ByteSpan {
        if span.is_empty() {
            return ByteSpan::EMPTY;
        }
        let start = self.syms.len() as u32;
        self.syms.extend_from_within(span.range());
        ByteSpan {
            start,
            len: span.len,
        }
    }

    // ---- In-place block / terminator mutation helpers ----

    /// Replace block `bi`'s parameter list with `params`.
    pub fn replace_block_params(&mut self, bi: usize, params: &[ValType]) {
        self.blocks[bi].params = self.push_types(params);
    }

    /// Replace block `bi`'s instruction list with `insts`.
    pub fn replace_block_insts(&mut self, bi: usize, insts: &[Inst]) {
        self.blocks[bi].insts = self.push_insts(insts);
    }

    /// Keep block `bi`'s parameter `j` iff `keep(j)` is true (in-place compaction of its span).
    pub fn retain_block_params(&mut self, bi: usize, mut keep: impl FnMut(usize) -> bool) {
        let span = self.blocks[bi].params;
        let lo = span.start as usize;
        let mut write = lo;
        for j in 0..span.len() {
            if keep(j) {
                self.types[write] = self.types[lo + j];
                write += 1;
            }
        }
        self.blocks[bi].params.len = (write - lo) as u32;
    }

    /// Keep an edge argument in block `bi`'s terminator iff `keep(successor, position)` is true
    /// (in-place compaction of each argument span).
    pub fn retain_term_edge_args(
        &mut self,
        bi: usize,
        mut keep: impl FnMut(BlockIdx, usize) -> bool,
    ) {
        let trim = |vals: &mut [ValIdx],
                    target: BlockIdx,
                    span: &mut ValSpan,
                    keep: &mut dyn FnMut(BlockIdx, usize) -> bool| {
            let lo = span.start as usize;
            let mut write = lo;
            for j in 0..span.len() {
                if keep(target, j) {
                    vals[write] = vals[lo + j];
                    write += 1;
                }
            }
            span.len = (write - lo) as u32;
        };
        let vals = &mut self.vals;
        let edges = &mut self.edges;
        match &mut self.blocks[bi].term {
            Terminator::Br { target, args } => trim(vals, *target, args, &mut keep),
            Terminator::BrIf {
                then_blk,
                then_args,
                else_blk,
                else_args,
                ..
            } => {
                trim(vals, *then_blk, then_args, &mut keep);
                trim(vals, *else_blk, else_args, &mut keep);
            }
            Terminator::BrTable {
                targets, default, ..
            } => {
                for (t, args) in targets.slice_mut(edges) {
                    trim(vals, *t, args, &mut keep);
                }
                trim(vals, default.0, &mut default.1, &mut keep);
            }
            Terminator::Return(_)
            | Terminator::ReturnCall { .. }
            | Terminator::ReturnCallIndirect { .. }
            | Terminator::LongJmp { .. }
            | Terminator::Unreachable => {}
        }
    }

    /// Repack every flat pool tightly in block order, dropping any dead spans left by mutations.
    pub fn compact(&mut self) {
        let mut out = Func {
            params: core::mem::take(&mut self.params),
            results: core::mem::take(&mut self.results),
            blocks: Vec::with_capacity(self.blocks.len()),
            types: Vec::with_capacity(self.types.len()),
            insts: Vec::with_capacity(self.insts.len()),
            vals: Vec::with_capacity(self.vals.len()),
            edges: Vec::with_capacity(self.edges.len()),
            cap_calls: Vec::with_capacity(self.cap_calls.len()),
            shuffles: Vec::with_capacity(self.shuffles.len()),
            syms: Vec::with_capacity(self.syms.len()),
        };
        let pools = self.pools();
        for b in &self.blocks {
            let params = out.push_types(b.params.slice(&self.types));
            let inst_lo = out.insts.len() as u32;
            for &inst in b.insts.slice(&self.insts) {
                let copied = out.copy_inst_from(inst, pools);
                out.insts.push(copied);
            }
            let insts = InstSpan {
                start: inst_lo,
                len: (out.insts.len() as u32) - inst_lo,
            };
            let term = out.copy_term_from(b.term, pools);
            out.blocks.push(Block {
                parent: b.parent,
                params,
                insts,
                term,
            });
        }
        *self = out;
    }

    /// Iterate every live instruction across all blocks in order.
    #[inline]
    pub fn iter_insts(&self) -> impl Iterator<Item = &Inst> {
        self.blocks.iter().flat_map(|b| self.insts_of(b))
    }

    /// Whether this function uses any §12 fiber/thread/futex op (`cont.*`, `thread.*`,
    /// `atomic.wait`/`notify`).
    pub fn uses_concurrency(&self) -> bool {
        self.iter_insts().any(|i| {
            matches!(
                i,
                Inst::ContNew { .. }
                    | Inst::ContResume { .. }
                    | Inst::Suspend { .. }
                    | Inst::ThreadSpawn { .. }
                    | Inst::ThreadJoin { .. }
                    | Inst::MemoryWait { .. }
                    | Inst::MemoryNotify { .. }
            )
        })
    }

    /// Whether this function contains a **fiber** op (`cont.new`/`cont.resume`/`suspend`).
    pub fn uses_fibers(&self) -> bool {
        self.iter_insts().any(|i| {
            matches!(
                i,
                Inst::ContNew { .. } | Inst::ContResume { .. } | Inst::Suspend { .. }
            )
        })
    }

    /// Whether this function contains a **vCPU/thread** op (`thread.spawn`/`thread.join`).
    pub fn uses_threads(&self) -> bool {
        self.iter_insts()
            .any(|i| matches!(i, Inst::ThreadSpawn { .. } | Inst::ThreadJoin { .. }))
    }

    /// Whether this function names a function of its own module by index (`ref.func` or
    /// `thread.spawn`).
    pub fn names_own_funcs(&self) -> bool {
        self.iter_insts()
            .any(|i| matches!(i, Inst::RefFunc { .. } | Inst::ThreadSpawn { .. }))
    }

    /// Whether this function contains a fiber or thread **scheduling** op (`cont.*`, `suspend`,
    /// `thread.spawn`/`join`).
    pub fn uses_fibers_or_threads(&self) -> bool {
        self.iter_insts().any(|i| {
            matches!(
                i,
                Inst::ContNew { .. }
                    | Inst::ContResume { .. }
                    | Inst::Suspend { .. }
                    | Inst::ThreadSpawn { .. }
                    | Inst::ThreadJoin { .. }
            )
        })
    }

    /// Whether this function issues a static `Instantiator.instantiate_rec` or `thaw_child`.
    pub fn spawns_detached(&self) -> bool {
        self.issues_instantiator(&[0, 8])
    }

    /// Whether this function issues a static `Instantiator` op among `ops`.
    fn issues_instantiator(&self, ops: &[u32]) -> bool {
        self.iter_insts().any(|i| match *i {
            Inst::CapCall { idx, .. } => {
                let c = &self.cap_calls[idx as usize];
                c.type_id == cap_id::INSTANTIATOR && ops.contains(&c.op)
            }
            _ => false,
        })
    }

    /// Whether this function issues `Instantiator::freeze_child` (op 7) or any `FreezeAuthority` op.
    pub fn uses_freeze(&self) -> bool {
        self.iter_insts().any(|i| match *i {
            Inst::CapCall { idx, .. } => {
                let c = &self.cap_calls[idx as usize];
                c.type_id == cap_id::FREEZE_AUTHORITY
                    || (c.type_id == cap_id::INSTANTIATOR && c.op == 7)
            }
            _ => false,
        })
    }

    /// Whether this function uses a §12 op other than `atomic.wait`.
    pub fn uses_concurrency_besides_wait(&self) -> bool {
        self.uses_fibers_or_threads()
            || self
                .iter_insts()
                .any(|i| matches!(i, Inst::MemoryNotify { .. }))
    }

    /// Whether this function contains a futex op (`atomic.wait`/`notify`).
    pub fn uses_futex(&self) -> bool {
        self.iter_insts()
            .any(|i| matches!(i, Inst::MemoryWait { .. } | Inst::MemoryNotify { .. }))
    }

    /// Whether this function contains a `suspend` op ([`Inst::Suspend`]).
    pub fn uses_suspend(&self) -> bool {
        self.iter_insts().any(|i| matches!(i, Inst::Suspend { .. }))
    }

    /// #2877 — whether this function takes `setjmp` checkpoints (it contains an [`Inst::SetJmp`]).
    pub fn takes_checkpoints(&self) -> bool {
        self.iter_insts().any(|i| matches!(i, Inst::SetJmp { .. }))
    }

    /// Whether this function contains any `setjmp`/`longjmp` op.
    pub fn uses_setjmp(&self) -> bool {
        self.blocks.iter().any(|b| {
            matches!(b.term, Terminator::LongJmp { .. })
                || self
                    .insts_of(b)
                    .iter()
                    .any(|i| matches!(i, Inst::SetJmp { .. }))
        })
    }
}

/// The block params of a function that only forward a value (#2448).
pub struct Forwards {
    /// Each block's first param's place in `src`, then one past the last block's last.
    first: Vec<u32>,
    /// Per param, the flat [`ValIdx`] it forwards, or [`Forwards::OWN`].
    src: Vec<u32>,
}

impl Forwards {
    const OWN: u32 = u32::MAX;
    const UNKNOWN: u32 = u32::MAX - 1;
    const PASSES: usize = 32;

    /// The flat [`ValIdx`] block `b`'s param `i` forwards, or `None` if it is its own.
    pub fn source(&self, b: usize, i: usize) -> Option<ValIdx> {
        let (lo, hi) = (
            *self.first.get(b)? as usize,
            *self.first.get(b + 1)? as usize,
        );
        match *self.src[lo..hi].get(i)? {
            Self::OWN => None,
            v => Some(v),
        }
    }
}

impl Func {
    /// Starting flat [`ValIdx`] of each block, plus the function's total value count as the final
    /// sentinel (`starts.len() == self.blocks.len() + 1`).
    pub fn block_val_starts(
        &self,
        fn_results: &[usize],
        imports: &[Import],
        types: &[TypeEntry],
    ) -> Vec<ValIdx> {
        let mut starts = Vec::with_capacity(self.blocks.len() + 1);
        let mut next = 0u32;
        for b in &self.blocks {
            starts.push(next);
            next += b.params.len() as u32;
            for inst in self.insts_of(b) {
                next += inst.result_count(fn_results, imports, types) as u32;
            }
        }
        starts.push(next);
        starts
    }

    /// Defining block of each flat [`ValIdx`] plus `block_val_starts` (`def_blk.len() == total_vals`,
    /// `starts.len() == self.blocks.len() + 1`).
    pub fn def_blocks(
        &self,
        fn_results: &[usize],
        imports: &[Import],
        types: &[TypeEntry],
    ) -> (Vec<BlockIdx>, Vec<ValIdx>) {
        let mut starts = Vec::with_capacity(self.blocks.len() + 1);
        let mut def_blk = Vec::new();
        for (bi, b) in self.blocks.iter().enumerate() {
            let bi = bi as BlockIdx;
            starts.push(def_blk.len() as ValIdx);
            def_blk.resize(def_blk.len() + b.params.len(), bi);
            for inst in self.insts_of(b) {
                let n = inst.result_count(fn_results, imports, types);
                def_blk.resize(def_blk.len() + n, bi);
            }
        }
        starts.push(def_blk.len() as ValIdx);
        (def_blk, starts)
    }

    /// This function's block params that only forward a value ([`Forwards`]).
    pub fn forwards(
        &self,
        fn_results: &[usize],
        imports: &[Import],
        types: &[TypeEntry],
    ) -> Forwards {
        let starts = self.block_val_starts(fn_results, imports, types);
        self.forwards_with_starts(&starts)
    }

    /// Like [`Func::forwards`], reusing a precomputed [`Func::block_val_starts`] slice.
    pub fn forwards_with_starts(&self, starts: &[ValIdx]) -> Forwards {
        let n = self.blocks.len();
        let mut first = Vec::with_capacity(n + 1);
        let mut total_params = 0usize;
        for b in &self.blocks {
            first.push(total_params as u32);
            total_params += b.params.len();
        }
        first.push(total_params as u32);
        let total_vals = starts.last().copied().unwrap_or(0) as usize;
        if self.blocks.iter().skip(1).all(|b| b.params.is_empty())
            || self.none_forward(&first, starts)
        {
            return Forwards {
                first,
                src: vec![Forwards::OWN; total_params],
            };
        }
        let mut param_slot = vec![u32::MAX; total_vals];
        for (b, blk) in self.blocks.iter().enumerate() {
            let v0 = starts[b] as usize;
            let p0 = first[b];
            for i in 0..blk.params.len() {
                if v0 + i < total_vals {
                    param_slot[v0 + i] = p0 + i as u32;
                }
            }
        }
        let mut reach = vec![false; n];
        let mut post = Vec::with_capacity(n);
        let mut into: Vec<(BlockIdx, &[ValIdx])> = Vec::new();
        let mut stack: Vec<(usize, usize)> = vec![(0, 0)];
        reach[0] = true;
        while let Some(top) = stack.last_mut() {
            let (b, k) = *top;
            match self.blocks[b].term.edge(&self.vals, &self.edges, k) {
                Some((t, args)) => {
                    top.1 += 1;
                    let t = t as usize;
                    if self.blocks.get(t).is_some_and(|tb| !tb.params.is_empty()) {
                        into.push((t as BlockIdx, args));
                    }
                    if t < n && !reach[t] {
                        reach[t] = true;
                        stack.push((t, 0));
                    }
                }
                None => {
                    post.push(b);
                    stack.pop();
                }
            }
        }
        let order: Vec<usize> = post
            .into_iter()
            .rev()
            .filter(|&b| b != 0 && !self.blocks[b].params.is_empty())
            .collect();
        into.sort_unstable_by_key(|&(t, _)| t);
        let mut edge_starts = vec![0u32; n + 1];
        for &(t, _) in &into {
            edge_starts[t as usize + 1] += 1;
        }
        for t in 0..n {
            edge_starts[t + 1] += edge_starts[t];
        }
        let mut src = vec![Forwards::OWN; total_params];
        for &t in &order {
            let lo = first[t] as usize;
            src[lo..lo + self.blocks[t].params.len()].fill(Forwards::UNKNOWN);
        }
        let mut settled = false;
        for _ in 0..Forwards::PASSES {
            let mut changed = false;
            for &t in &order {
                let tv0 = starts[t];
                for i in 0..self.blocks[t].params.len() {
                    let at = first[t] as usize + i;
                    if src[at] == Forwards::OWN {
                        continue;
                    }
                    let me = tv0 + i as ValIdx;
                    let mut val = Forwards::UNKNOWN;
                    for &(_, args) in &into[edge_starts[t] as usize..edge_starts[t + 1] as usize] {
                        let Some(&a) = args.get(i) else {
                            val = Forwards::OWN;
                            break;
                        };
                        let mut v = a;
                        if let Some(&ps) = param_slot.get(a as usize) {
                            if ps != u32::MAX {
                                v = match src[ps as usize] {
                                    Forwards::OWN => v,
                                    Forwards::UNKNOWN => continue,
                                    w => w,
                                };
                            }
                        }
                        if v == me || v == val {
                            continue;
                        }
                        if val != Forwards::UNKNOWN {
                            val = Forwards::OWN;
                            break;
                        }
                        val = v;
                    }
                    if val != src[at] {
                        src[at] = val;
                        changed = true;
                    }
                }
            }
            if !changed {
                let mut forced = false;
                for &t in &order {
                    let at = first[t] as usize;
                    for s in &mut src[at..at + self.blocks[t].params.len()] {
                        if *s == Forwards::UNKNOWN {
                            *s = Forwards::OWN;
                            forced = true;
                        }
                    }
                }
                if !forced {
                    settled = true;
                    break;
                }
            }
        }
        if !settled {
            src.fill(Forwards::OWN);
        }
        Forwards { first, src }
    }

    /// Fast path for [`Func::forwards`]: checks in one pass whether no param past entry meets
    /// fewer than two distinct arguments.
    fn none_forward(&self, first: &[u32], starts: &[ValIdx]) -> bool {
        const TWO: u32 = u32::MAX;
        const NONE: u32 = u32::MAX - 1;
        let mut one = vec![NONE; first.last().map_or(0, |&f| f as usize)];
        let mut reached = vec![false; self.blocks.len()];
        reached[0] = true;
        for (b, blk) in self.blocks.iter().enumerate() {
            if !reached[b] {
                continue;
            }
            let mut k = 0;
            while let Some((t, args)) = blk.term.edge(&self.vals, &self.edges, k) {
                k += 1;
                let Some(tb) = self.blocks.get(t as usize) else {
                    continue;
                };
                reached[t as usize] = true;
                let at = first[t as usize] as usize;
                let tv0 = starts[t as usize];
                for (i, s) in one[at..at + tb.params.len()].iter_mut().enumerate() {
                    let me = tv0 + i as ValIdx;
                    let v = match args.get(i) {
                        Some(&a) if a == me => continue,
                        Some(&a) => a,
                        None => TWO,
                    };
                    *s = if *s == NONE || *s == v { v } else { TWO };
                }
            }
        }
        self.blocks.iter().enumerate().skip(1).all(|(b, blk)| {
            let at = first[b] as usize;
            blk.params.is_empty()
                || (reached[b] && one[at..at + blk.params.len()].iter().all(|&s| s == TWO))
        })
    }
}

/// A linear-memory window declaration (§4). The window is `1 << size_log2` bytes —
/// a power of two, so confinement is a single `addr & (size − 1)` mask. The window
/// is a reserved virtual range; guest pointers are offsets into it.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Memory {
    pub size_log2: u8,
}

impl Memory {
    /// Window size in bytes (`1 << size_log2`). `size_log2` is verified `< 64`.
    pub fn size(self) -> u64 {
        1u64 << self.size_log2
    }
    /// The confinement mask (`size − 1`).
    pub fn mask(self) -> u64 {
        self.size() - 1
    }
}

/// A module: a flat list of functions plus an optional linear-memory window.
#[derive(Clone, PartialEq, Debug, Default)]
pub struct Module {
    pub funcs: Vec<Func>,
    pub memory: Option<Memory>,
    /// Initialized data segments placed in the window at instantiation (§3a): each writes
    /// `bytes` at `offset`, and a `readonly` segment is then mapped read-only (D40 — a write
    /// to it faults, §4/§5). Like an ELF loader laying out `.data`/`.rodata`; replaces the
    /// frontend's per-byte `_start` init stores.
    pub data: Vec<Data>,
    /// The import **manifest** (§7 "Host-defined capabilities & discoverability" / IMPORTS.md):
    /// the named capability slots this module expects the host to bind. Each is a `name` + op
    /// `sig` + [`ImportMode`]; a [`Inst::CallImport`] references one by index and dispatches
    /// through the domain's instantiation-time binding table ([`CAP_IMPORT_TYPE_ID`]) — the
    /// module bytes are never rewritten. The linker ([`resolve_imports_with`]) is the one pass
    /// that lowers `CallImport`s away, resolving names as link-time symbols. Empty for modules
    /// that inline their capability calls (`call.cap` on a live handle — dynamic mode).
    pub imports: Vec<Import>,
    /// Named function **exports** (name → funcidx): the host-addressable entry points, the
    /// runtime-`Module` analogue of [`LinkUnit::exports`]. Populated by [`link`] from each unit's
    /// exports, or declared directly by a frontend (`export "name" <funcidx>` in the text IR). Lets
    /// an embedder reach a function by name ([`resolve_export`]) instead of tracking funcidxs. The
    /// verifier checks each `func` is in range and names are unique; both backends ignore the table
    /// (they execute a funcidx). Empty for a module with no named entry points.
    pub exports: Vec<Export>,
    /// Named **data exports** (name → window offset): the data-symbol counterpart of
    /// [`Module::exports`], the runtime-`Module` analogue of [`LinkUnit::data_exports`]. A
    /// separately-compiled unit publishes its external-linkage globals here so another unit's
    /// [`Inst::DataSym`] / `data.ptr` can bind to them at [`link`] time. Declared in the text IR as
    /// `export <k> data "<name>" <offset>`. Backends ignore it (a data symbol resolves to a plain
    /// address before anything runs); empty for a module with no exported data. Names share the
    /// export namespace with [`Module::exports`].
    pub data_exports: Vec<DataExport>,
    /// **Data-image pointer relocations** (D-LINK, the data→data case): pointers baked into a
    /// global's own initializer whose target address the frontend cannot know at emit time because
    /// the linker assigns each unit's data base — `int *p = &g;`, `static char *kw[] = {…}`,
    /// chibicc's `Type *ty_int = &(Type){…}`. Each [`DataPtr`] names a byte offset in this module's
    /// data image and the data address to write there; [`link`] resolves and writes it once the
    /// window layout is fixed, then clears the list. The code→data case rides the instruction stream
    /// ([`Inst::DataSelf`]/[`Inst::DataSym`]) — a data pointer has no instruction to carry it, so it
    /// rides a data-offset-keyed slot instead. Unlike the retired `(func,block,inst)` `DataReloc`,
    /// the key is a **data** offset, and data images are never instrumented or reordered by a pass
    /// (only instruction streams are), so it cannot desync. Empty for a runnable module (a survivor
    /// is a verify error, since nothing would patch the placeholder bytes before they are read).
    pub data_ptrs: Vec<DataPtr>,
    /// **Data-image funcref relocations** (D-LINK, the data→code case): a **function index** baked
    /// into a global's initializer whose value the frontend cannot know at emit time because the
    /// linker assigns each unit's function base — a `proctype` gvar with a static proc initializer
    /// (`var oomHandler = continueAfterOutOfMem`, `var gExitFlush = nimNoopFlush`). Each
    /// [`DataFuncref`] names a byte offset in this module's data image and the exported function it
    /// refers to; [`link`] resolves the name to the merged funcidx and writes it as a 4-byte
    /// little-endian `i32` — the value `ref.func` would yield — then clears the list. The funcref
    /// twin of [`data_ptrs`](Module::data_ptrs): `ref.func` rides the instruction stream, but a
    /// funcref stored in static data has no instruction to carry it. A pointer to one of the unit's
    /// own functions (a `static` one included) needs no name: the frontend writes the function's
    /// index in the unit and records a [`data_funcref_slots`](Module::data_funcref_slots) entry
    /// (#2194). Empty for a runnable module.
    pub data_funcrefs: Vec<DataFuncref>,
    /// The unit's **thread-local template** (#1715, D-LINK): the initial bytes of its thread-local
    /// variables (C `_Thread_local`), as segments at offsets within the unit's own per-thread block
    /// rather than the window. Every thread gets a private copy of the block; a TLS variable is
    /// addressed as `thread block + offset` through [`Inst::DataSelf`]/[`Inst::DataSym`] with
    /// `tls: true`. [`link`] stacks every unit's template into one per-program template, places it
    /// in the window (a read-only pristine image plus the root thread's writable block, published as
    /// the data symbols [`TLS_IMAGE_SYM`], [`TLS_END_SYM`] and [`TLS_ROOT_SYM`]), and clears this
    /// list. A frontend covers the whole block, zero bytes included — a gap between segments or
    /// after the last one is not part of the block. Empty for a runnable module (a survivor is a
    /// verify error: nothing places it).
    pub tls: Vec<Data>,
    /// **Data-image funcref slots** (#1830): the offsets, ascending, at which the data image holds a
    /// function index — a 4-byte little-endian `i32`, the value `ref.func` would yield. [`link`]
    /// records one for every [`DataFuncref`] it bakes, so a linked module keeps what its bytes cannot
    /// show: which of them are function indices. A function a slot names is *taken* just as one a
    /// `ref.func` names is ([`taken_funcs`]), which every analysis of the functions a `call.dyn` can
    /// reach must know. The verifier checks each slot's four bytes are laid down by the data image
    /// and name a function of the module, so the record cannot name a function the image does not
    /// hold. Empty for a module whose data holds no function index.
    ///
    /// A link unit holds slots too: a module linked before, or a frontend's pointer to one of the
    /// unit's own functions (#2194). Such a slot names the function by its index in the unit, and
    /// [`link`] adds the unit's function base, as it does for `ref.func`.
    pub data_funcref_slots: Vec<u64>,
    /// Provider-side interface **offers** (IMPORTS.md §3.2): interfaces this module implements,
    /// one function per op ([`ImplExport`]). Declaring one confers nothing — the host wires an
    /// offer into an importer's slot, checking signatures structurally, fail-closed. Names share
    /// a namespace with [`Module::exports`]; backends ignore the table. Empty for the common
    /// consumer-only module.
    pub impl_exports: Vec<ImplExport>,
    /// The module-level **type section** (IMPORTS.md OQ3, wire v6): the one place shapes are
    /// declared. A [`TypeEntry::Func`] entry is a function signature; a [`TypeEntry::Interface`]
    /// entry is a *tuple of indices to `Func` entries* — a capability interface — so each
    /// signature is written once and shared. Identity is structural per D59 (the host interns
    /// shapes to runtime `type_id`s at wiring; two modules declaring the same shape mean the
    /// same interface). Referenced today by [`ImplExport::iface`]; interface-grouped imports
    /// and type-referencing call sites (§2.1) are the recorded next consumers. Declarations
    /// only — no code, no funcidxs; backends ignore the section.
    pub types: Vec<TypeEntry>,
    /// **Debug info — the frontend-neutral waist** (`DEBUGGING.md` §6 / D-DBG-7). Strippable
    /// tooling, **untrusted for escape** (§2a): the verifier never reads it and neither backend's
    /// safety depends on it; `None` ⇒ no debug info, zero cost. Populated by a frontend *during
    /// lowering* (only it knows which source produced which op); consumed host-side by the
    /// interpreter debugger and (later) DWARF/DAP. Slice 1 carries the neutral core (source
    /// locations + variables); the per-producer rich blob is a later field.
    pub debug_info: Option<DebugInfo>,
}

impl Module {
    /// Resolve a named [export](Module::exports) to its function index, or `None` if no export
    /// carries `name`. The verifier guarantees export names are unique, so the first match is the
    /// only match.
    pub fn resolve_export(&self, name: &str) -> Option<FuncIdx> {
        self.exports.iter().find(|e| e.name == name).map(|e| e.func)
    }

    /// Resolve a named [impl export](Module::impl_exports) (an interface offer, IMPORTS.md §3.2),
    /// or `None` if no offer carries `name`. Verifier-unique, so the first match is the only match.
    pub fn resolve_impl_export(&self, name: &str) -> Option<&ImplExport> {
        self.impl_exports.iter().find(|e| e.name == name)
    }

    /// Resolve type-section entry `idx` as an interface: the ordered op signatures it names,
    /// or `None` if `idx` is out of range, not a [`TypeDef::Interface`], or any element fails
    /// to name a [`TypeDef::Func`] entry. The verifiers' and hosts' one lookup.
    pub fn interface_ops(&self, idx: u32) -> Option<Vec<&FuncType>> {
        match self.types.get(idx as usize)? {
            TypeEntry::Interface(elems) => elems
                .iter()
                .map(|e| match self.types.get(e.ty as usize)? {
                    TypeEntry::Func(ft) => Some(ft),
                    TypeEntry::Interface(_) => None,
                })
                .collect(),
            TypeEntry::Func(_) => None,
        }
    }

    /// CONSOLIDATION.md §2.2 — whether impl export `idx` can be a spawn record's **pager**: its
    /// interface is exactly `{ page: (i64) -> (i64) }`, the one shape a page fault's dispatch can
    /// serve (it sends op 0 the fault address and reads back where the page is). Spawn validation
    /// checks it, and the native tiers' folds key on [`Module::declares_pager`], so a module with no
    /// such export provably builds no pager record (#744).
    pub fn is_pager_export(&self, idx: u32) -> bool {
        let Some(e) = self.impl_exports.get(idx as usize) else {
            return false;
        };
        let i64_ = [ValType::I64];
        matches!(
            self.interface_named_ops(e.interface).as_deref(),
            Some([("page", ft)]) if ft.params == i64_ && ft.results == i64_
        )
    }

    /// Whether any impl export can be a spawn record's pager ([`Module::is_pager_export`]).
    pub fn declares_pager(&self) -> bool {
        (0..self.impl_exports.len() as u32).any(|i| self.is_pager_export(i))
    }

    /// Resolve interface entry `idx` to its **named** op list `(name, signature)`, or `None`
    /// if `idx` is out of range, names a `Func`, or any element reference is not a `Func`
    /// entry. The coverage-binding view (IMPORTS.md §3.5).
    pub fn interface_named_ops(&self, idx: u32) -> Option<Vec<(&str, &FuncType)>> {
        match self.types.get(idx as usize)? {
            TypeEntry::Interface(elems) => elems
                .iter()
                .map(|e| match self.types.get(e.ty as usize)? {
                    TypeEntry::Func(ft) => Some((e.name.as_str(), ft)),
                    TypeEntry::Interface(_) => None,
                })
                .collect(),
            TypeEntry::Func(_) => None,
        }
    }

    /// The signature of op `op` of import `i`, resolved through the type section: a
    /// [`ImportShape::Func`] import has exactly op `0`; a grouped import resolves the
    /// interface element. `None` for out-of-range indices or non-well-formed references.
    pub fn import_op_sig(&self, i: u32, op: u32) -> Option<&FuncType> {
        match self.imports.get(i as usize)?.shape {
            ImportShape::Func(t) => match (op, self.types.get(t as usize)?) {
                (0, TypeEntry::Func(ft)) => Some(ft),
                _ => None,
            },
            ImportShape::Interface(t) => {
                let ops = self.interface_named_ops(t)?;
                ops.get(op as usize).map(|&(_, ft)| ft)
            }
        }
    }

    /// The full requirement set of import `i` as named ops: a flat import is the singleton
    /// `[(name, sig)]` (its op name is the import's second-level name); a grouped import is
    /// its interface's named op list.
    pub fn import_named_ops(&self, i: u32) -> Option<Vec<(&str, &FuncType)>> {
        let im = self.imports.get(i as usize)?;
        match im.shape {
            ImportShape::Func(t) => match self.types.get(t as usize)? {
                TypeEntry::Func(ft) => Some(vec![(im.name.as_str(), ft)]),
                TypeEntry::Interface(_) => None,
            },
            ImportShape::Interface(t) => self.interface_named_ops(t),
        }
    }

    /// Intern `ft` into the type section (linear-scan dedup — sections are small), returning
    /// its index. The builder-side helper that keeps each signature written once.
    pub fn intern_func_type(&mut self, ft: FuncType) -> u32 {
        if let Some(i) = self
            .types
            .iter()
            .position(|t| matches!(t, TypeEntry::Func(f) if *f == ft))
        {
            return i as u32;
        }
        self.types.push(TypeEntry::Func(ft));
        (self.types.len() - 1) as u32
    }

    /// Push a flat func import (interning its signature), returning the import index. The
    /// mechanical migration path from the v6 inline-signature shape.
    pub fn add_func_import(
        &mut self,
        name: impl Into<String>,
        sig: FuncType,
        mode: ImportMode,
    ) -> u32 {
        let t = self.intern_func_type(sig);
        self.imports.push(Import {
            name: name.into(),
            shape: ImportShape::Func(t),
            mode,
        });
        (self.imports.len() - 1) as u32
    }
}

/// The neutral core of the debug-info waist (`DEBUGGING.md` §6): everything the interpreter
/// stepper and backtraces need, in a form **every** frontend can populate (chibicc tokens, LLVM
/// `!DILocation`/`dbg.value`, wasm DWARF). Positions key on `(func, block, inst)` — module 0, the
/// guest's own program (installed §22 units have no source). Format-specific richness (full DWARF
/// DIEs / LLVM DI) is a later opaque per-producer blob the middle never parses.
#[derive(Clone, PartialEq, Eq, Debug, Default)]
pub struct DebugInfo {
    /// Source file paths, referenced by index from [`Loc::file`].
    pub files: Vec<String>,
    /// Source location of individual ops. An op with no entry inherits nothing (unmapped).
    pub locs: Vec<Loc>,
    /// Structured source types, referenced by index ([`TypeId`]) from [`VarInfo::type_id`] and
    /// [`Field::ty`]. The §6 `TypeRef` enriched with the field offsets / element strides that
    /// aggregate inspection needs (struct/array expansion, `a.b` / `arr[i]`). Optional: a module
    /// can carry `vars` with only render-name `ty` strings and no `types` table at all.
    pub types: Vec<TypeDef>,
    /// Source variables and where their value lives (the §6 neutral `VarLoc` = S2).
    pub vars: Vec<VarInfo>,
    /// Opaque per-producer debug blobs (the §6 / D-DBG-7 "rich blob"): a frontend's native debug
    /// info (DWARF sections, LLVM DI metadata) carried through the IR verbatim. The middle never
    /// parses it — only a future DWARF/DI re-emitter (W5) does — and the verifier ignores it (§2a,
    /// strippable / untrusted-for-escape). Empty for the common case.
    pub blobs: Vec<ProducerBlob>,
    /// Source **function names** (the §6 waist's function-name table): a sparse `func → name`, so a
    /// backtrace / DWARF subprogram / kill message reads `compute` instead of `fn3`. Module 0 only
    /// (installed §22 units have no source). Empty ⇒ no names — consumers fall back to the
    /// synthesized `fn{N}`. Frontend-emitted under `-g`; strippable / untrusted-for-escape (§2a).
    pub func_names: Vec<FuncName>,
    /// The window address of the **root thread's thread-local block** (#1715) — where a
    /// [`VarLoc::Tls`] variable lives for a thread whose `vcpu.tls` word is still 0. Set by [`link`]
    /// (the [`TLS_ROOT_SYM`] address it placed) or by a whole-program frontend that laid the block out
    /// itself; `None` for a module with no thread-locals. See [`DebugInfo::tls_addr`].
    pub tls_root: Option<u64>,
    /// The [`files`](Self::files) (indices, ascending) that hold a **library's** code rather than the
    /// program's own: a unit linked *into* a program, never debugged as one (#2341). A debugger marks
    /// their frames as library frames, and steps past them under just-my-code. Set where a unit
    /// becomes a library (the cdylib's resident libraries) and relocated by [`link`] like every file
    /// reference, so it holds per module — a child's own libraries included. A header compiled into
    /// the program's own unit is the program's code, not a library's.
    pub lib_files: Vec<u32>,
}

impl DebugInfo {
    /// True when every table is empty. Such a `DebugInfo` says nothing: [`tls_root`](Self::tls_root)
    /// only locates [`VarLoc::Tls`] variables and [`lib_files`](Self::lib_files) only classifies
    /// files, so on their own nothing reads them. The decoder, the text
    /// printer and parser, and the linker all treat a vacuous `DebugInfo` as none, so "no debug info"
    /// has one form (`None`) and every round trip keeps it.
    pub fn is_vacuous(&self) -> bool {
        // Destructured exhaustively: a new field fails to compile here until it is classified as a
        // table or, like `tls_root`, as context for one. A field this test missed (#1715's
        // `tls_root`) broke the text round-trip (fuzz `roundtrip`, 2026-09-25).
        let DebugInfo {
            files,
            locs,
            types,
            vars,
            blobs,
            func_names,
            tls_root: _,
            lib_files: _,
        } = self;
        files.is_empty()
            && locs.is_empty()
            && types.is_empty()
            && vars.is_empty()
            && blobs.is_empty()
            && func_names.is_empty()
    }

    /// The window address of byte `off` of a thread's thread-local block ([`VarLoc::Tls`], #1715),
    /// given that thread's `vcpu.tls` word: the word itself once the thread has installed its block,
    /// or [`tls_root`](DebugInfo::tls_root) while it is 0 (the root thread). `None` for word 0 in a
    /// module with no root block.
    pub fn tls_addr(&self, word: i64, off: u64) -> Option<u64> {
        let block = if word != 0 {
            word as u64
        } else {
            self.tls_root?
        };
        Some(block.wrapping_add(off))
    }

    /// Whether file `file` holds a library's code ([`lib_files`](Self::lib_files)).
    pub fn is_lib_file(&self, file: u32) -> bool {
        self.lib_files.contains(&file)
    }
}

/// One source function name (DEBUGGING.md §6): the symbolic `name` of function index `func`.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct FuncName {
    pub func: u32,
    pub name: String,
}

/// An opaque per-producer debug blob (DEBUGGING.md §6 rich blob). `producer` tags the format so a
/// consumer can dispatch (e.g. `".debug_info"`, `".debug_str"`, `"llvm-di"`); `bytes` is verbatim.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct ProducerBlob {
    pub producer: String,
    pub bytes: Vec<u8>,
}

/// An index into [`DebugInfo::types`].
pub type TypeId = u32;

/// How to interpret the bytes of a [`TypeDef::Base`] scalar (the §6 neutral encoding).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Encoding {
    Signed,
    Unsigned,
    Float,
    Bool,
}

/// A structured source type (`DEBUGGING.md` §6 `TypeRef`, enriched for aggregate inspection). The
/// `name` each variant carries is the neutral render name; aggregates additionally carry the
/// layout (field offsets, element count) a debugger needs to expand them. The middle never reads
/// this — it is host-side tooling, strippable and untrusted-for-escape (§2a).
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum TypeDef {
    /// A scalar primitive: `int`, `char`, `_Bool`, `double`, …
    Base {
        name: String,
        encoding: Encoding,
        size: u32,
    },
    /// `T *` — `pointee` indexes the pointed-to type; `size` is the pointer width.
    Pointer {
        name: String,
        pointee: TypeId,
        size: u32,
    },
    /// `T[count]` — `elem` indexes the element type; the stride is the element's size.
    Array {
        name: String,
        elem: TypeId,
        count: u32,
    },
    /// A `struct` (distinct field offsets) or `union` (overlapping offsets); `size` is `sizeof`.
    Aggregate {
        name: String,
        size: u32,
        fields: Vec<Field>,
    },
    /// A type whose structure isn't carried (function, VLA, …): render name + `sizeof` only.
    Opaque { name: String, size: u32 },
}

impl TypeDef {
    /// The `sizeof` of this type (the array stride for [`TypeDef::Array`] is `elem`'s size, which
    /// the consumer resolves through the table).
    pub fn size(&self) -> u32 {
        match self {
            TypeDef::Base { size, .. }
            | TypeDef::Pointer { size, .. }
            | TypeDef::Opaque { size, .. }
            | TypeDef::Aggregate { size, .. } => *size,
            // An array's size isn't stored; it's `count * elem.size`, resolved by the consumer.
            TypeDef::Array { .. } => 0,
        }
    }
}

/// One member of a [`TypeDef::Aggregate`]: its source name, byte `offset` from the aggregate's
/// base, and the [`TypeId`] of its type.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Field {
    pub name: String,
    pub offset: u32,
    pub ty: TypeId,
}

/// A source location for one op (`DEBUGGING.md` §6 neutral core). `col == 0` means "no column"
/// (wasm DWARF often omits columns).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Loc {
    pub func: u32,
    pub block: u32,
    pub inst: u32,
    pub file: u32,
    pub line: u32,
    pub col: u32,
}

/// A source variable and its value location (`DEBUGGING.md` §6 / S2). Carries a neutral render
/// name (`ty`) and, when known, a [`TypeId`] into [`DebugInfo::types`] for its structured layout
/// (`type_id`). A **module-scoped global** (source-level `static`/global variable) uses `func ==
/// `[`GLOBAL_SCOPE`] — visible in every frame — and a [`VarLoc::Fixed`] absolute window address.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct VarInfo {
    pub func: u32,
    pub name: String,
    /// Neutral render name (e.g. `"int"`, `"struct"`). Kept for the scalar common case and
    /// as the always-present human label; aggregate *layout* lives in [`VarInfo::type_id`].
    pub ty: String,
    pub loc: VarLoc,
    /// The structured type ([`DebugInfo::types`] index) when this var's layout is carried — set for
    /// aggregates (and, when emitted, scalars). `None` ⇒ render via `ty` only (no expansion).
    pub type_id: Option<TypeId>,
    /// The variable's **lexical scope** as an inclusive source-line range `(start_line, end_line)`,
    /// for resolving C shadowing (an inner-block redeclaration, or a local shadowing a global):
    /// among same-name variables, the consumer picks the one whose scope covers the stopped source
    /// line, innermost (largest `start_line`) winning. `None` ⇒ function-wide (the outermost scope;
    /// the back-compatible default). Line-based rather than `IrPc`-based because a frontend knows
    /// source spans at parse time and the consumer already maps a stopped pc to a source line.
    pub scope: Option<(u32, u32)>,
}

/// Where a source variable's value lives at runtime (the S2 value-location model, IR form). The
/// `Machine` (Cranelift register/stack) variant for debugging JIT-optimized code is a later field.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum VarLoc {
    /// An address-taken / aggregate / narrow local: window data-stack slot at `data-SP + off`.
    Window { off: i64 },
    /// A promoted scalar with a single function-wide SSA value index (resolved directly from the
    /// frame's values by the interpreter — no debug-build mode needed). Valid when the holding value
    /// never changes (e.g. a parameter, or chibicc `-Og` window-free scalars).
    Ssa { value: u32 },
    /// A promoted scalar whose holding SSA value **varies through the function** — the DWARF
    /// location-list case (S2). Each [`SsaLoc`] says "from this `(block, inst)` onward (within the
    /// block) the var is held by this block-local value index"; resolution is nearest-preceding
    /// within the stopped block (a block with no covering entry ⇒ the var is not live there). This
    /// is what lets promoted scalars — and wasm/LLVM SSA-valued locals, which change per block — be
    /// inspected without a window slot.
    SsaList(Vec<SsaLoc>),
    /// A variable in **window memory at a runtime base address + offset**: the base is an SSA value
    /// that varies per pc (a location list, `base`), so `read = window[resolve(base) + off ..]`.
    /// This is the wasm/DWARF case — clang describes a C local as `DW_OP_fbreg <off>` relative to a
    /// frame base held in a wasm local (an SSA value here), not as a fixed `data-SP + off` window
    /// slot. ([`Window`] is the special case where the base is always frame value 0, the data-SP.)
    ///
    /// [`Window`]: VarLoc::Window
    WindowVia { base: Vec<SsaLoc>, off: i64 },
    /// A variable at a **fixed absolute window address** — a module-scoped global (source-level
    /// `static`/global): `read = window[addr ..]`, frame-independent. Paired with `func ==
    /// `[`GLOBAL_SCOPE`] so it is visible in every frame. (Unlike [`Window`], which is `data-SP +
    /// off`, this is an absolute address — globals live low in the window, below the data stack.)
    Fixed { addr: u64 },
    /// A **thread-local** variable (C `_Thread_local`, #1715): byte `off` of the program's per-thread
    /// block, so each thread reads its own copy — `read = window[tls_addr(thread's vcpu.tls word, off)
    /// ..]` ([`DebugInfo::tls_addr`]). Paired with `func == `[`GLOBAL_SCOPE`] like [`Fixed`]. In an
    /// object unit `off` is within the unit's own template; [`link`] rebases it into the merged block.
    ///
    /// [`Fixed`]: VarLoc::Fixed
    Tls { off: u64 },
}

/// The sentinel [`VarInfo::func`] of a **module-scoped global** (no owning function): it resolves in
/// every frame, not just one function's. Real function indices are `0..funcs.len()`, so `u32::MAX`
/// never collides.
pub const GLOBAL_SCOPE: u32 = u32::MAX;

/// One entry of a [`VarLoc::SsaList`] location list: within block `block`, from instruction `inst`
/// onward (until a later entry in the same block), the variable is held by block-local SSA value
/// index `value`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct SsaLoc {
    pub block: u32,
    pub inst: u32,
    pub value: u32,
}

/// A named capability import (§7, reshaped by IMPORTS.md §3.5; single-string names at v8).
/// The `name` is **one string the core only compares for equality** — namespacing is a dotted
/// convention inside it (`posix.fs`, `app.log`; `temen.` reserved for platform interfaces), and
/// prefix-based policy is wirer code, never a core concept. Resolver vocabulary, never
/// identity. The signature lives in the module's type section: [`ImportShape::Func`] is a flat
/// one-op import referencing a [`TypeEntry::Func`]; [`ImportShape::Interface`] is a **grouped**
/// import — one slot binding a whole interface, referencing a [`TypeEntry::Interface`] that
/// states the *requirement set* the binding must cover (coverage binding: name-keyed,
/// signature-equal, extra provider ops ignored). Declared in [`Module::imports`] and referenced
/// by index from [`Inst::CallImport`]. Listing a module's imports is the up-front, fail-closed
/// "what capabilities does this need?" check (a missing binding never silently no-ops).
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Import {
    pub name: String,
    /// What this import requires, as a type-section reference.
    pub shape: ImportShape,
    /// How the slot binds (IMPORTS.md phase 2): [`ImportMode::Required`] is bound fail-closed at
    /// instantiation and immutable for the instance's lifetime; [`ImportMode::Rebindable`] is
    /// declared and typed but may start empty and be (re)bound at runtime via
    /// [`Inst::ImportAttach`]. Calling through an empty slot traps (`CapFault`).
    pub mode: ImportMode,
}

/// An import's requirement, by type-section index (IMPORTS.md §3.5). `Func(t)` must name a
/// [`TypeEntry::Func`] (a flat one-op import — the singleton requirement set); `Interface(t)`
/// must name a [`TypeEntry::Interface`] (a grouped import — the whole requirement set behind
/// one slot). The verifier checks the reference kind; binding checks coverage.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum ImportShape {
    Func(u32),
    Interface(u32),
}

/// A declared import's binding mode (IMPORTS.md §2.1). `Required` is the wasm-like default: a
/// missing binding refuses instantiation, and the binding is immutable-per-instance (always legal
/// to devirtualize). `Rebindable` supports the reflect-then-attach discovery pattern: the slot is
/// declared with its interface up front, filled or re-filled at runtime with a held capability.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum ImportMode {
    #[default]
    Required,
    Rebindable,
}

/// A named function **export**: a `name` the host (or a linker) addresses a function by, mapping to
/// its index in [`Module::funcs`]. The runtime-`Module` analogue of [`LinkUnit::exports`] — wasm-like
/// name-addressable entry points, so an embedder can `call("main")` without tracking funcidxs. The
/// verifier checks `func` is in range and names are unique; backends ignore exports (they run a
/// funcidx). Empty for a module with no named entry points (e.g. a bare kernel run by index).
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Export {
    pub name: String,
    pub func: FuncIdx,
}

/// A named **data export**: a `name` a linker binds a cross-unit data reference to, mapping to a
/// byte `offset` in this unit's (un-relocated) data window — the data-symbol counterpart of
/// [`Export`], and the in-`Module` form of a [`LinkUnit::data_exports`] entry. Declared in the text
/// IR as `export <k> data "<name>" <offset>`. [`link`] adds each unit's base to `offset` to place
/// the symbol in the merged window, then resolves every [`Inst::DataSym`] / `data.ptr` naming it.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct DataExport {
    pub name: String,
    pub offset: u64,
    /// A **thread-local** symbol (#1715): `offset` is within the unit's thread-local template
    /// ([`Module::tls`]), and a reference resolves to an offset within the per-thread block. A linked
    /// module carries no thread-local exports (a thread-local has no one window address).
    pub tls: bool,
}

/// The data symbol [`link`] defines as the window address of the program's **pristine thread-local
/// image** (#1715): the merged [`Module::tls`] templates, read-only. A new thread's block is a copy
/// of `[TLS_IMAGE_SYM, TLS_END_SYM)`.
pub const TLS_IMAGE_SYM: &str = "__tls_image";
/// The data symbol [`link`] defines as the end of the pristine thread-local image; the per-thread
/// block size is `TLS_END_SYM - TLS_IMAGE_SYM` (0 for a program with no thread-locals).
pub const TLS_END_SYM: &str = "__tls_end";
/// The data symbol [`link`] defines as the window address of the **root thread's** writable
/// thread-local block (#1715), initialized like the pristine image. The root vCPU's `vcpu.tls` word
/// is seeded to 0, so thread-local access uses this block when the word is 0.
pub const TLS_ROOT_SYM: &str = "__tls_root";
/// The data symbol [`link`] (and Stage 4 PIC `link_libraries`) defines as the initial mapped window
/// boundary (`1 << memory.size_log2`, or `entry_sp` when no memory is declared) above all linked
/// static data, TLS, and stack reserve (#3271). Compile-once PIC guest allocators (`libtemen_alloc`)
/// start mapping anonymous pages at this address so heap growth lands in the reserved tail where
/// `AddressSpace.map`/`unmap` charges and refunds `Budget.mem`.
pub const HEAP_BASE_SYM: &str = "__heap_base";

/// A **data-image pointer relocation** ([`Module::data_ptrs`], D-LINK): write the 8-byte
/// little-endian window address of `target` into this unit's data image at byte offset `at`. Models
/// a pointer stored inside a global's initializer (`int *p = &g;`) — the data→data counterpart of
/// the code→data [`Inst::DataSelf`]/[`Inst::DataSym`] forms, for the case where the pointer lives in
/// static data rather than in an instruction. The frontend emits placeholder bytes (any 8 bytes) in
/// a `data` segment covering `[at, at+8)` and one of these to fix them up; [`link`] overwrites the
/// full 8 bytes with the resolved absolute address (the addend rides `target`, not the placeholder).
/// Pointers are 8 bytes because window addresses are `i64` (the width `DataSym`/`DataSelf` yield).
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct DataPtr {
    /// Byte offset within this unit's (un-relocated) data image where the 8-byte pointer sits —
    /// within its thread-local template ([`Module::tls`]) when `tls` (a `_Thread_local` whose
    /// initializer holds an address, #1715).
    pub at: u64,
    pub tls: bool,
    /// The data address the pointer resolves to, once the linker has placed the units' data.
    pub target: DataPtrTarget,
}

/// A **data-image funcref relocation** ([`Module::data_funcrefs`], D-LINK, data→code): write the
/// 4-byte little-endian merged **function index** of the exported func `name` into this unit's data
/// image at byte offset `at`. Models a function pointer stored in a global's static initializer
/// (`void (*f)() = g;` — nimony's `var oomHandler = continueAfterOutOfMem`). The value written is the
/// one `ref.func name` would yield after the merge (module-0 funcref = its funcidx, §22), so loading
/// the slot and `call.dyn`-ing through it dispatches to `name`. The frontend emits placeholder
/// bytes in a `data` segment covering `[at, at+4)` and one of these to fix them up; [`link`]
/// overwrites the 4 bytes and fails closed ([`LinkError::Unresolved`]) if no unit exports `name`.
/// A pointer to a function of the unit itself is a [`Module::data_funcref_slots`] entry instead.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct DataFuncref {
    /// Byte offset within this unit's (un-relocated) data image where the 4-byte funcidx sits.
    pub at: u64,
    /// The exported function whose merged index is written — resolved via the link func-symbol table.
    pub name: String,
}

/// What a [`DataPtr`] points at — the data-image twin of the code→data link forms.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum DataPtrTarget {
    /// This unit's own data at `offset` → `dbase + offset` (self-relative; the twin of
    /// [`Inst::DataSelf`]). Any `&g + k` arithmetic is folded into `offset` by the frontend.
    SelfOff(u64),
    /// An exported data symbol `name` plus `addend` → `addr(name) + addend` (cross-unit; the twin of
    /// [`Inst::DataSym`]). Fail-closed at link if no unit exports `name` ([`LinkError::Unresolved`]).
    Sym { name: String, addend: i64 },
}

/// One entry in the module-level type section ([`Module::types`]): every declared shape is
/// either a function signature or an interface built from them. One index space, so imports,
/// call sites, and impl exports can all reference the same entries (D59: identity is the
/// shape, so an index is pure interning — never a nominal type). Distinct from the
/// debug-info [`TypeDef`] (DEBUGGING.md's source-type table), which is strippable tooling.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum TypeEntry {
    /// A function signature.
    Func(FuncType),
    /// A capability interface: an ordered tuple of **named** ops, each referencing a
    /// [`TypeEntry::Func`] entry for its signature. Op names are required (wire v7) and are the
    /// binding-time contract (coverage matching is name-keyed). They are **part of the intern
    /// key**: runtime `type_id` identity is `(names, shape)` equality (owner decision 2026-08-25,
    /// #1109, superseding the shape-only D59 reading), so a same-shaped interface under different
    /// names is a distinct interface. Interfaces never nest.
    Interface(Vec<IfaceOp>),
}

/// One named op of a [`TypeEntry::Interface`]: `name` is the coverage-matching key and half the
/// intern key (#1109); `ty` indexes the [`TypeEntry::Func`] carrying the op's signature.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct IfaceOp {
    pub name: String,
    pub ty: u32,
}

/// A provider-side interface **offer** (IMPORTS.md §3.2): this module declares it *implements*
/// the interface named by `iface`, one function per operation — `ops[i]` is the funcidx
/// implementing op `i`.
///
/// Declaring an offer confers nothing: authority moves only when a wiring party (the host, or a
/// parent holding both ends) connects the offer to an importer's slot, minting a table entry that
/// trampolines into these functions in *this* module's domain — the signature check at wiring is
/// structural and fail-closed. The verifier checks each funcidx is in range, `ops` is non-empty,
/// and the name is unique across both export namespaces; backends ignore the table (dispatch goes
/// through the host-owned handle table, never through the offer).
///
/// (Amendment to the §3.2 sketch, which drew a single `(op, args…)` dispatch func: guest functions
/// have fixed signatures, so one-func-per-op is what keeps the check exact — no padded marshaling
/// convention, and the trampoline invokes the op's function directly with the call's arguments.)
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct ImplExport {
    pub name: String,
    /// The declared interface — an index into [`Module::types`] that must name a
    /// [`TypeEntry::Interface`]. The verifier checks the offer *implements* it exactly:
    /// `ops.len()` equals the interface's op count and each `funcs[ops[i]]`'s declared type
    /// equals the interface's op-`i` signature — so "implemented the wrong interface" is a
    /// verify error, not a wiring surprise.
    pub interface: u32,
    pub ops: Vec<FuncIdx>,
    /// CALLS.md increment 7 (7.4) — the provider's own **concurrency-policy declaration**
    /// (§10.1: policy is a declaration by the provider, never an inference): `true` ⇒ when this
    /// offer is wired as an instance, handlers admit **concurrently** with no gate (the
    /// `Threaded` policy) and the module synchronizes its own state with atomics/futexes (§12).
    /// `false` (default, text omits it) ⇒ `single`: run-to-park atomicity, admissions serialized.
    /// Text: the `threaded` keyword between the offer name and its interface index. Like the rest
    /// of this declaration it confers nothing by itself — the wiring party mints the entry.
    pub threaded: bool,
}

/// An initialized data segment (§3a / D40). Placed in the window `[offset, offset+bytes.len())`
/// at instantiation; `readonly` ones are protected after the copy so guest writes fault.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Data {
    pub offset: u64,
    pub readonly: bool,
    pub bytes: Vec<u8>,
}

/// #3034 — the largest `call.dyn` dispatch-table reservation (`log2` slots) a `Jit` grant may carry:
/// 1,048,576 slots. Every engine builds its table `1 << log2` slots eagerly, so the grant setters
/// refuse past it (an embedder precondition), a restore refuses an artifact that names more, and an
/// embedder that would need more for a module declines it.
pub const MAX_TABLE_LOG2: u8 = 20;

pub mod cfg;
pub mod gc;
pub mod link;
pub mod powerbox;
pub use gc::*;
pub use link::*;
pub use powerbox::*;
pub mod dominance;
pub mod frame_layout;
pub mod handles;
pub mod immediates;
pub mod msg_slab;
pub mod par;
pub mod seams;
pub use dominance::{Captured, Moves};

/// **Compile-time confinement bound analysis** (§1a "guard-when-bounded", D36–D38/D63) — the shared,
/// single-definition proof both native and wasm JITs use to decide when a memory access is *provably*
/// in-window and its bounds check is therefore redundant. Lifted here (from the native JIT's private
/// copy) so there is **one** audited copy of the veto predicate rather than a per-backend copy that
/// could diverge (INVARIANTS #9); kept dependency-free and structural so it stays auditable.
///
/// **Soundness contract (escape-critical in the native JIT):** [`ub_of`] never *under*-estimates the
/// real maximum (unknown ⇒ [`UB_TOP`]), and [`in_window`] is checked/saturating so an overflow can
/// only make it return `false` (fall back to the runtime check), never `true`. The native JIT drops
/// the confinement mask on an `in_window` proof, so a *wrong* proof there is a confinement escape
/// (caught by the escape-oracle differential); the wasm JIT keeps its `& MASK` clamp regardless and
/// only elides the trap branch, so there a wrong proof is at worst a trap-parity divergence (caught
/// by the interpreter differential), never an escape.
pub mod bounds {
    use super::{BinOp, ConvOp, Inst, IntTy, ValIdx};

    /// The "unknown / no useful bound" element of the upper-bound lattice (`u64::MAX`): any value
    /// annotated `UB_TOP` forces the runtime check (never elided).
    pub const UB_TOP: u64 = u64::MAX;

    /// Look up the tracked upper bound of SSA value `i`, defaulting to [`UB_TOP`] when out of range
    /// (e.g. a block parameter, whose bound does not cross the block boundary).
    #[inline]
    pub fn ub_at(ubs: &[u64], i: ValIdx) -> u64 {
        ubs.get(i as usize).copied().unwrap_or(UB_TOP)
    }

    /// The bound of `a op b` from the bounds of `a` (`x`) and `b` (`y`).
    fn ub_bin(op: BinOp, x: u64, y: u64) -> u64 {
        match op {
            // a & b ≤ min(a, b); a|b, a^b, a+b ≤ a + b; a*b ≤ a * b (wrap ⇒ Top).
            BinOp::And => x.min(y),
            BinOp::Add | BinOp::Or | BinOp::Xor => x.checked_add(y).unwrap_or(UB_TOP),
            BinOp::Mul => x.checked_mul(y).unwrap_or(UB_TOP),
            _ => UB_TOP,
        }
    }

    /// A **sound, conservative upper bound** on an SSA value's unsigned (`u64`) magnitude, used only
    /// to decide mask/check elision. Every rule must never under-estimate the real maximum; anything
    /// not modelled returns [`UB_TOP`]. Lower bounds are irrelevant (a `u64` is `≥ 0`), so only the
    /// upper bound is tracked. `ubs` is indexed like the value map (block params = [`UB_TOP`]); the
    /// caller must keep `ubs` in lockstep with the SSA value numbering (a misalignment could
    /// mis-elide).
    pub fn ub_of(inst: &Inst, ubs: &[u64]) -> u64 {
        let ub = |i: ValIdx| ub_at(ubs, i);
        match inst {
            Inst::ConstI64(c) => *c as u64,
            Inst::ConstI32(c) => *c as u32 as u64,
            Inst::IntBin { op, a, b, .. } => ub_bin(*op, ub(*a), ub(*b)),
            // The immediate bounds itself, as the `ConstI32`/`ConstI64` it was would.
            Inst::IntBinImm { ty, op, a, imm } => {
                let y = match ty {
                    IntTy::I32 => *imm as u32 as u64,
                    IntTy::I64 => *imm as u64,
                };
                ub_bin(*op, ub(*a), y)
            }
            // Zero-extend: the i64 value is the (≤ u32::MAX) source, no wider.
            Inst::Convert {
                op: ConvOp::ExtendI32U,
                a,
            } => ub(*a).min(0xFFFF_FFFF),
            Inst::Convert {
                op: ConvOp::WrapI64,
                ..
            } => 0xFFFF_FFFF,
            _ => UB_TOP,
        }
    }

    /// True iff every access `[addr+offset, addr+offset+width)` is provably within `[0, size)` given
    /// `addr ≤ addr_ub` — i.e. the runtime confinement check is redundant and may be elided.
    /// Saturating/checked throughout so an overflow can only make this *false* (fall back to the
    /// check), never escape.
    #[inline]
    pub fn in_window(addr_ub: u64, offset: u64, width: u32, size: u64) -> bool {
        match addr_ub
            .checked_add(offset)
            .and_then(|s| s.checked_add(width as u64))
        {
            Some(top) => top <= size,
            None => false,
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        #[test]
        fn in_window_is_fail_closed_on_overflow() {
            // An addr upper bound near u64::MAX must never prove in-window (overflow ⇒ false).
            assert!(!in_window(UB_TOP, 0, 1, u64::MAX));
            assert!(!in_window(u64::MAX - 4, 8, 4, u64::MAX));
            // Exactly touching the top byte is in-window; one past is not.
            assert!(in_window(0, 0, 8, 8));
            assert!(!in_window(1, 0, 8, 8));
            assert!(in_window(100, 4, 4, 108));
            assert!(!in_window(100, 4, 4, 107));
        }

        #[test]
        fn ub_of_masks_and_extends_bound() {
            // (v0 & 0xFFFF) is bounded by 0xFFFF regardless of v0's (unknown) bound.
            let insts = [
                Inst::ConstI64(0xFFFF), // v-? const K
            ];
            // Model: ubs = [UB_TOP (v0 block param), K's bound]
            let ubs = [UB_TOP, ub_of(&insts[0], &[UB_TOP])];
            // v2 = v0 & K  → min(UB_TOP, 0xFFFF) = 0xFFFF
            let band = Inst::IntBin {
                ty: crate::IntTy::I64,
                op: BinOp::And,
                a: 0,
                b: 1,
            };
            assert_eq!(ub_of(&band, &ubs), 0xFFFF);
            // ExtendI32U caps at u32::MAX.
            let ext = Inst::Convert {
                op: ConvOp::ExtendI32U,
                a: 0,
            };
            assert_eq!(ub_of(&ext, &[UB_TOP]), 0xFFFF_FFFF);
            // An unmodelled op is Top (fail-closed).
            let cmp = Inst::IntCmp {
                ty: crate::IntTy::I64,
                op: crate::CmpOp::Eq,
                a: 0,
                b: 1,
            };
            assert_eq!(ub_of(&cmp, &ubs), UB_TOP);
        }
    }
}

#[cfg(test)]
mod effects_tests {
    use super::*;

    #[test]
    fn pure_ops_have_no_effects_and_are_removable() {
        for inst in [
            Inst::ConstI32(0),
            Inst::ConstI64(0),
            Inst::ConstF64(0),
            Inst::ConstV128([0; 16]),
            Inst::IntBin {
                ty: IntTy::I32,
                op: BinOp::Add,
                a: 0,
                b: 1,
            },
            Inst::IntCmp {
                ty: IntTy::I32,
                op: CmpOp::Eq,
                a: 0,
                b: 1,
            },
            Inst::Select {
                cond: 0,
                a: 1,
                b: 2,
            },
            Inst::FToISat {
                op: FToI::F64I32S,
                a: 0,
            },
            Inst::RefFunc { func: 0 },
            Inst::Splat {
                shape: VShape::I32x4,
                a: 0,
            },
        ] {
            let e = inst.effects();
            assert!(e.is_pure(), "{inst:?} should be pure: {e:?}");
            assert!(e.removable_if_dead(), "{inst:?} should be removable");
        }
    }

    #[test]
    fn div_rem_trap_but_add_does_not() {
        for op in [BinOp::DivS, BinOp::DivU, BinOp::RemS, BinOp::RemU] {
            let e = Inst::IntBin {
                ty: IntTy::I32,
                op,
                a: 0,
                b: 1,
            }
            .effects();
            assert!(e.can_trap, "{op:?} traps");
            assert!(!e.removable_if_dead(), "{op:?} not removable (can trap)");
        }
        let add = Inst::IntBin {
            ty: IntTy::I32,
            op: BinOp::Add,
            a: 0,
            b: 1,
        }
        .effects();
        assert!(!add.can_trap && add.is_pure());
    }

    #[test]
    fn loads_read_and_trap_stores_write_and_trap() {
        let load = Inst::Load {
            op: LoadOp::I64,
            addr: 0,
            offset: 0,
        }
        .effects();
        assert!(load.can_trap && load.reads_mem && !load.writes_mem && !load.side_effect);
        assert!(!load.removable_if_dead(), "a load can trap → kept");

        let store = Inst::Store {
            op: StoreOp::I64,
            addr: 0,
            value: 1,
            offset: 0,
        }
        .effects();
        assert!(store.can_trap && store.writes_mem && !store.reads_mem);
        assert!(!store.removable_if_dead(), "a store writes memory → kept");
    }

    #[test]
    fn atomics_are_barriers() {
        let al = Inst::AtomicLoad {
            ty: IntTy::I32,
            order: Ordering::SeqCst,
            addr: 0,
            offset: 0,
        }
        .effects();
        assert!(al.reads_mem && al.side_effect && !al.removable_if_dead());
        let rmw = Inst::AtomicRmw {
            ty: IntTy::I32,
            op: AtomicRmwOp::Add,
            order: Ordering::SeqCst,
            addr: 0,
            value: 1,
            offset: 0,
        }
        .effects();
        assert!(rmw.reads_mem && rmw.writes_mem && rmw.side_effect && rmw.can_trap);
        let fence = Inst::AtomicFence {
            order: Ordering::SeqCst,
        }
        .effects();
        assert!(fence.side_effect && !fence.reads_mem && !fence.writes_mem && !fence.can_trap);
    }

    #[test]
    fn calls_and_control_ops_are_full_clobbers() {
        for inst in [
            Inst::Call {
                func: 0,
                args: ValSpan::EMPTY,
            },
            Inst::CallIndirect {
                ty: 0,
                idx: 0,
                args: ValSpan::EMPTY,
            },
            Inst::CapCall { sig: 0, idx: 0 },
            Inst::ContResume {
                k: 0,
                arg: 1,
                block: false,
            },
            Inst::ThreadJoin { handle: 0 },
        ] {
            let e = inst.effects();
            assert!(e.side_effect, "{inst:?} must be a barrier: {e:?}");
            assert!(!e.removable_if_dead(), "{inst:?} must be kept");
            assert!(!e.is_pure());
        }
    }

    #[test]
    fn ambient_intrinsics_carry_a_side_effect_but_no_guest_memory() {
        let tls = Inst::VcpuTlsGet.effects();
        assert!(tls.side_effect && !tls.reads_mem && !tls.writes_mem && !tls.can_trap);
        assert!(!tls.removable_if_dead());
    }

    #[test]
    fn pure_implies_removable_for_every_representative() {
        for inst in [
            Inst::ConstI32(1),
            Inst::IntUn {
                ty: IntTy::I64,
                op: IntUnOp::Clz,
                a: 0,
            },
            Inst::Cast {
                op: CastOp::ReinterpF64I64,
                a: 0,
            },
            Inst::VUn {
                op: VUnOp::Not,
                a: 0,
            },
        ] {
            let e = inst.effects();
            assert_eq!(
                e.is_pure(),
                e.is_pure() && e.removable_if_dead(),
                "pure ⇒ removable for {inst:?}"
            );
        }
    }
}

#[cfg(test)]
mod forwards_tests {
    use super::*;

    enum TermSpec<'a> {
        Br(BlockIdx, &'a [ValIdx]),
        BrIf(ValIdx, (BlockIdx, &'a [ValIdx]), (BlockIdx, &'a [ValIdx])),
        Ret(&'a [ValIdx]),
    }

    fn build_func(specs: &[(usize, usize, TermSpec<'_>)]) -> Func {
        let mut f = Func::new(vec![ValType::I32; specs[0].0], Vec::new());
        for &(np, nc, ref ts) in specs {
            let params = vec![ValType::I32; np];
            let insts = vec![Inst::ConstI32(0); nc];
            let term = match *ts {
                TermSpec::Br(t, a) => f.br(t, a),
                TermSpec::BrIf(c, t, e) => f.br_if(c, t.0, t.1, e.0, e.1),
                TermSpec::Ret(v) => f.ret(v),
            };
            f.push_block(0, &params, &insts, term);
        }
        f
    }

    #[test]
    fn a_chain_forwards_to_the_value_and_the_entry_param() {
        let f = build_func(&[
            (1, 1, TermSpec::Br(1, &[1, 0])),
            (2, 0, TermSpec::Br(2, &[2, 3])),
            (2, 0, TermSpec::Ret(&[])),
        ]);
        let w = f.forwards(&[], &[], &[]);
        assert_eq!(w.source(0, 0), None, "an entry param is its own");
        assert_eq!(w.source(1, 0), Some(1));
        assert_eq!(w.source(1, 1), Some(0));
        assert_eq!(w.source(2, 0), Some(1));
        assert_eq!(w.source(2, 1), Some(0));
        assert_eq!(w.source(1, 2), None, "a param the block does not have");
        assert_eq!(w.source(3, 0), None, "a block the function does not have");
    }

    #[test]
    fn a_function_of_phis_forwards_nothing() {
        let f = build_func(&[
            (1, 1, TermSpec::BrIf(0, (1, &[1]), (1, &[0]))),
            (1, 1, TermSpec::BrIf(2, (1, &[3]), (2, &[]))),
            (0, 0, TermSpec::Ret(&[])),
        ]);
        assert_eq!(
            f.forwards(&[], &[], &[]).source(1, 0),
            None,
            "a phi of two values"
        );
    }

    #[test]
    fn a_cycle_whose_params_each_meet_two_arguments_is_its_own() {
        let f = build_func(&[
            (1, 1, TermSpec::BrIf(0, (1, &[1]), (2, &[1]))),
            (1, 0, TermSpec::Br(2, &[2])),
            (1, 0, TermSpec::BrIf(3, (1, &[3]), (3, &[]))),
            (0, 0, TermSpec::Ret(&[])),
        ]);
        let w = f.forwards(&[], &[], &[]);
        assert_eq!(w.source(1, 0), None);
        assert_eq!(w.source(2, 0), None);
    }

    #[test]
    fn a_loop_forwards_its_invariant_and_keeps_its_counter() {
        let f = build_func(&[
            (1, 1, TermSpec::Br(1, &[1, 0])),
            (2, 0, TermSpec::BrIf(3, (2, &[2, 3]), (3, &[2]))),
            (2, 1, TermSpec::Br(1, &[4, 6])),
            (1, 0, TermSpec::Ret(&[7])),
        ]);
        let w = f.forwards(&[], &[], &[]);
        assert_eq!(w.source(1, 0), Some(1));
        assert_eq!(w.source(1, 1), None, "the counter is a phi");
        assert_eq!(w.source(2, 0), Some(1));
        assert_eq!(w.source(2, 1), Some(3), "the counter forwards the phi");
        assert_eq!(w.source(3, 0), Some(1));
    }

    #[test]
    fn a_join_of_two_values_is_its_own_and_is_forwarded_on() {
        let f = build_func(&[
            (1, 2, TermSpec::BrIf(0, (1, &[1]), (2, &[2]))),
            (1, 0, TermSpec::Br(3, &[3])),
            (1, 0, TermSpec::Br(3, &[4])),
            (1, 0, TermSpec::Br(4, &[5])),
            (1, 0, TermSpec::Ret(&[6])),
        ]);
        let w = f.forwards(&[], &[], &[]);
        assert_eq!(w.source(1, 0), Some(1));
        assert_eq!(w.source(2, 0), Some(2));
        assert_eq!(w.source(3, 0), None);
        assert_eq!(w.source(4, 0), Some(5));
    }

    #[test]
    fn edges_from_unreachable_blocks_do_not_count() {
        let f = build_func(&[
            (1, 0, TermSpec::Br(1, &[0])),
            (1, 0, TermSpec::Ret(&[1])),
            (1, 1, TermSpec::Br(1, &[3])),
        ]);
        let w = f.forwards(&[], &[], &[]);
        assert_eq!(w.source(1, 0), Some(0));
        assert_eq!(
            w.source(2, 0),
            None,
            "a param of an unreachable block is its own"
        );
    }

    #[test]
    fn self_loops_and_cycles_of_params_forward_what_enters_them() {
        let f = build_func(&[
            (1, 0, TermSpec::Br(1, &[0])),
            (1, 0, TermSpec::BrIf(1, (1, &[1]), (2, &[1]))),
            (1, 0, TermSpec::BrIf(2, (1, &[2]), (3, &[2]))),
            (1, 0, TermSpec::Ret(&[3])),
        ]);
        let w = f.forwards(&[], &[], &[]);
        for b in 1..4 {
            assert_eq!(w.source(b, 0), Some(0), "block {b}");
        }
    }

    #[test]
    fn a_branch_back_to_the_entry_keeps_its_params() {
        let f = build_func(&[
            (1, 1, TermSpec::BrIf(0, (0, &[1]), (1, &[0]))),
            (1, 0, TermSpec::Ret(&[2])),
        ]);
        let w = f.forwards(&[], &[], &[]);
        assert_eq!(w.source(0, 0), None);
        assert_eq!(w.source(1, 0), Some(0));
    }

    /// A small deterministic generator (xorshift), so the test needs no crate.
    struct Rng(u64);
    impl Rng {
        fn below(&mut self, n: usize) -> usize {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            (self.0 % n as u64) as usize
        }
    }

    /// A random function: blocks with random params and constants, each ending in a branch to
    /// random blocks with random arguments from its own flat values, or a return.
    fn random_func(r: &mut Rng) -> Func {
        let n = 2 + r.below(10);
        let params: Vec<usize> = (0..n)
            .map(|b| if b == 0 { 1 } else { r.below(5) })
            .collect();
        let consts: Vec<usize> = (0..n).map(|_| r.below(3)).collect();
        let mut starts = Vec::with_capacity(n + 1);
        let mut next = 0u32;
        for b in 0..n {
            starts.push(next);
            next += (params[b] + consts[b]) as u32;
        }
        starts.push(next);
        let mut f = Func::new(vec![ValType::I32; params[0]], Vec::new());
        for b in 0..n {
            let locals = params[b] + consts[b];
            let base = starts[b];
            let args = |r: &mut Rng, t: usize| -> Vec<ValIdx> {
                (0..params[t])
                    .map(|_| {
                        if locals == 0 {
                            0
                        } else {
                            base + r.below(locals) as ValIdx
                        }
                    })
                    .collect()
            };
            let term = match (locals, r.below(4)) {
                (0, _) | (_, 0) => Terminator::Return(ValSpan::EMPTY),
                (_, 1) => {
                    let t = r.below(n);
                    if locals == 0 && params[t] > 0 {
                        Terminator::Return(ValSpan::EMPTY)
                    } else {
                        let a = args(r, t);
                        f.br(t as BlockIdx, &a)
                    }
                }
                _ => {
                    let (t, e) = (r.below(n), r.below(n));
                    let (ta, ea) = (args(r, t), args(r, e));
                    f.br_if(base, t as BlockIdx, &ta, e as BlockIdx, &ea)
                }
            };
            let p = vec![ValType::I32; params[b]];
            let ins = vec![Inst::ConstI32(0); consts[b]];
            f.push_block(0, &p, &ins, term);
        }
        f
    }

    /// Each block's dominators among the reachable blocks (the iterative definition).
    fn dominators(f: &Func) -> Vec<Option<Vec<bool>>> {
        let n = f.blocks.len();
        let mut reach = vec![false; n];
        let mut stack = vec![0];
        reach[0] = true;
        while let Some(b) = stack.pop() {
            for (t, _) in f.term_edges(f.blocks[b].term) {
                if !reach[t as usize] {
                    reach[t as usize] = true;
                    stack.push(t as usize);
                }
            }
        }
        let mut dom: Vec<Option<Vec<bool>>> = (0..n)
            .map(|b| reach[b].then(|| (0..n).map(|d| b != 0 || d == 0).collect()))
            .collect();
        loop {
            let mut changed = false;
            for b in 1..n {
                if !reach[b] {
                    continue;
                }
                let mut meet = vec![true; n];
                for (u, blk) in f.blocks.iter().enumerate() {
                    if reach[u] && f.term_edges(blk.term).iter().any(|&(t, _)| t as usize == b) {
                        let du = dom[u].as_ref().unwrap();
                        for d in 0..n {
                            meet[d] &= du[d];
                        }
                    }
                }
                meet[b] = true;
                if dom[b].as_ref() != Some(&meet) {
                    dom[b] = Some(meet);
                    changed = true;
                }
            }
            if !changed {
                return dom;
            }
        }
    }

    #[test]
    fn a_forwarded_value_dominates_its_param_and_is_its_value_on_every_path() {
        let mut r = Rng(0x2448_5eed);
        let (mut forwarded, mut checked) = (0, 0);
        for _ in 0..3000 {
            let f = random_func(&mut r);
            let (def_blk, starts) = f.def_blocks(&[], &[], &[]);
            let w = f.forwards_with_starts(&starts);
            let dom = dominators(&f);
            for (b, blk) in f.blocks.iter().enumerate() {
                for i in 0..blk.params.len() {
                    let Some(sv) = w.source(b, i) else {
                        continue;
                    };
                    let sb = def_blk[sv as usize] as usize;
                    let si = (sv - starts[sb]) as usize;
                    forwarded += 1;
                    assert!(dom[b].as_ref().is_some_and(|d| d[sb]), "{f:?}: ({b}, {i})");
                    assert!(sb != b, "{f:?}: ({b}, {i}) forwards its own block's value");
                    let own = si >= f.blocks[sb].params.len() || w.source(sb, si).is_none();
                    assert!(own, "{f:?}: ({b}, {i}) forwards a param that forwards");
                }
            }
            let total = *starts.last().unwrap() as usize;
            let mut next = 0u64;
            for _ in 0..8 {
                let mut cur: Vec<Option<u64>> = vec![None; total];
                let (mut b, mut incoming) = (0usize, vec![Some(u64::MAX)]);
                for _ in 0..64 {
                    let blk = &f.blocks[b];
                    let base = starts[b] as usize;
                    for (i, v) in incoming.iter().enumerate() {
                        cur[base + i] = *v;
                    }
                    for i in 0..blk.params.len() {
                        if let Some(sv) = w.source(b, i) {
                            checked += 1;
                            assert_eq!(cur[base + i], cur[sv as usize], "{f:?}: ({b}, {i})");
                        }
                    }
                    for k in 0..blk.insts.len() {
                        next += 1;
                        cur[base + blk.params.len() + k] = Some(next);
                    }
                    let edges = f.term_edges(blk.term);
                    if edges.is_empty() {
                        break;
                    }
                    let (t, args) = edges[r.below(edges.len())];
                    incoming = args.iter().map(|a| cur[*a as usize]).collect();
                    b = t as usize;
                }
            }
        }
        assert!(
            forwarded > 1000 && checked > 1000,
            "{forwarded} forwarded, {checked} checked"
        );
    }
}

#[cfg(test)]
mod flat_func_tests {
    use super::*;

    #[test]
    fn compact_preserves_semantic_eq_and_reclaims_dead_pool_slots() {
        let mut f = Func::new(vec![ValType::I32], vec![ValType::I32]);
        // Push dead garbage into every pool first so live spans sit at non-zero offsets.
        let _ = f.push_vals(&[99, 98, 97]);
        let _ = f.push_types(&[ValType::F64, ValType::V128]);
        let _ = f.push_sym(b"dead_sym");
        let _ = f.push_shuffle([7; 16]);
        let _ = f.push_cap_call(CapCall {
            type_id: 9,
            op: 9,
            handle: 0,
            args: ValSpan::EMPTY,
        });
        let _ = f.push_edges(&[(0, ValSpan::EMPTY)]);

        let c = f.call(1, &[0]);
        let cap = f.cap_call_inst(2, 3, 4, 0, &[0]);
        let sh = f.shuffle_inst([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15], 0, 0);
        let ds = f.data_sym(b"live_sym", 12, false);
        let term = f.br_table(0, &[(0, &[0][..]), (0, &[0][..])], (0, &[0][..]));
        f.push_block(0, &[ValType::I32], &[c, cap, sh, ds], term);

        let before = f.clone();
        assert!(f.vals.len() > 6);
        assert!(f.syms.len() > b"live_sym".len());
        f.compact();
        assert_eq!(f, before);
        assert_eq!(f.syms, b"live_sym");
        assert_eq!(f.shuffles.len(), 1);
        assert_eq!(f.cap_calls.len(), 1);
        assert_eq!(f.types, vec![ValType::I32]);
    }

    #[test]
    fn clone_inst_and_term_produce_disjoint_spans() {
        let mut f = Func::new(vec![ValType::I32], vec![ValType::I32]);
        let c1 = f.call(0, &[0, 0]);
        let c2 = f.clone_inst(c1);
        let t1 = f.br(0, &[0]);
        let t2 = f.clone_term(t1);
        let Inst::Call { args: a1, .. } = c1 else {
            unreachable!()
        };
        let Inst::Call { args: a2, .. } = c2 else {
            unreachable!()
        };
        assert_ne!(a1.start, a2.start);
        // Mutating c1's operands must not affect c2.
        f.vals_mut(a1)[0] = 42;
        assert_eq!(f.vals(a2), &[0, 0]);

        let Terminator::Br { args: ta1, .. } = t1 else {
            unreachable!()
        };
        let Terminator::Br { args: ta2, .. } = t2 else {
            unreachable!()
        };
        assert_ne!(ta1.start, ta2.start);
        f.vals_mut(ta1)[0] = 7;
        assert_eq!(f.vals(ta2), &[0]);
    }
}
