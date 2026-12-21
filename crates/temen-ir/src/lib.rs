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
use alloc::boxed::Box;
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
/// | Jit | 3, 4 | `install`, `uninstall` | code handle, or slot | slot or `-errno`, or `0` or `-EINVAL` |
/// | Jit | 8 | `compact` | | reclaimed unit count |
/// | Code | 1 | `unbound` | grants ptr and count, buf, cap | name length, `0`, or `-EFAULT` |
/// | self | 9..=12, 14 | `svc.wait`, `clone_caller`, `reap`, `fuel.remaining`, `pipe` | | i64 |
/// | self | 13 | `exec_module` | code, grants ptr and count, entry, size_log2 | `-errno` |
/// | self | 16 | `svc_notify` | post handle (or `-1` to clear) | `0` or `-errno` |
#[inline]
pub fn served_contract(type_id: u32, op: u32) -> Option<(&'static [ValType], &'static [ValType])> {
    use ValType::{I32, I64};
    match (type_id, op) {
        (cap_id::INSTANTIATOR, 0) => Some((&[I64], &[I32])),
        (cap_id::INSTANTIATOR, 1) => Some((&[I32], &[I64, I64])),
        (cap_id::INSTANTIATOR, 2..=4) => Some((&[I32], &[I32])),
        (cap_id::INSTANTIATOR, 5) => Some((&[I32, I64], &[I32])),
        (cap_id::INSTANTIATOR, 6) => Some((&[I32, I64, I64, I64], &[I32])),
        (cap_id::JIT, 3 | 4) => Some((&[I64], &[I64])),
        (cap_id::JIT, 8) => Some((&[], &[I64])),
        (cap_id::CODE, 1) => Some((&[I64; 4], &[I64])),
        (
            CAP_SELF_TYPE_ID,
            self_op::SVC_WAIT
            | self_op::CLONE_CALLER
            | self_op::REAP
            | self_op::FUEL_REMAINING
            | self_op::PIPE,
        ) => Some((&[], &[I64])),
        (CAP_SELF_TYPE_ID, self_op::EXEC_MODULE) => Some((&[I64; 5], &[I64])),
        (CAP_SELF_TYPE_ID, self_op::SVC_NOTIFY) => Some((&[I32], &[I32])),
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
#[derive(Clone, Copy, PartialEq, Eq, Debug, Hash)]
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
}

impl LoadOp {
    pub const ALL: [LoadOp; 14] = [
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
}

impl StoreOp {
    pub const ALL: [StoreOp; 9] = [
        StoreOp::I32,
        StoreOp::I64,
        StoreOp::F32,
        StoreOp::F64,
        StoreOp::I32_8,
        StoreOp::I32_16,
        StoreOp::I64_8,
        StoreOp::I64_16,
        StoreOp::I64_32,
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
/// next block-local value index — **except `Store`, which produces no value** (see
/// [`Inst::produces_value`]).
#[derive(Clone, PartialEq, Debug)]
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
    /// `T.eqz`: 1 if the operand is zero else 0; result `i32`.
    Eqz {
        ty: IntTy,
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
    /// sibling of [`Inst::VFma`], emitted for `llvm.fma`/`fmuladd`. Cranelift `fma` and the `libm`
    /// crate's, which the interpreters compute with (#2519), are both correctly-rounded, so interp
    /// and JIT agree. Operands/result are `ty`.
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
    /// Bulk copy `len` bytes from the confined span `[src, src+len)` to `[dst, dst+len)`
    /// (**non-overlapping**; lowered from `llvm.memcpy`). Both spans are confined **as a whole**
    /// to `[0, reserved)` — a *single* range check instead of one per byte — then a bulk copy
    /// (JIT: the platform `memcpy` libcall; interp: a checked span copy). The security hinge for
    /// memory-copy-dense kernels (D62): identical confinement to per-byte `Store` (the whole span
    /// is proven in-bounds before any access), checked once. All operands `i64`; no SSA result.
    MemCopy {
        dst: ValIdx,
        src: ValIdx,
        len: ValIdx,
    },
    /// Overlap-safe bulk copy (lowered from `llvm.memmove`): the source span is fully read before
    /// the destination is written, so overlapping `[src, src+len)`/`[dst, dst+len)` are correct.
    /// Same whole-span confinement as [`Inst::MemCopy`]. All operands `i64`; no SSA result.
    MemMove {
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
    /// `addr + offset`; a misaligned effective address **traps**. Single-threaded value semantics
    /// equal a plain [`Inst::Load`]; the distinct op makes the JIT emit a hardware atomic
    /// (sequentially consistent), so it stays correct once threads exist (§12).
    AtomicLoad {
        ty: IntTy,
        addr: ValIdx,
        offset: u64,
    },
    /// §12 atomic store — a naturally-aligned write of `value` (`ty`) to `addr + offset`; a
    /// misaligned effective address **traps**. Produces no SSA result (like [`Inst::Store`]).
    AtomicStore {
        ty: IntTy,
        addr: ValIdx,
        value: ValIdx,
        offset: u64,
    },
    /// §12 atomic read-modify-write: atomically apply `op` with `value` to `*(addr+offset)`
    /// (`ty`-wide, naturally aligned ⇒ else **traps**) and yield the **old** value.
    AtomicRmw {
        ty: IntTy,
        op: AtomicRmwOp,
        addr: ValIdx,
        value: ValIdx,
        offset: u64,
    },
    /// §12 atomic compare-exchange: if `*(addr+offset) == expected`, store `replacement`; always
    /// yield the **old** value (`ty`-wide, naturally aligned ⇒ else **traps**).
    AtomicCmpxchg {
        ty: IntTy,
        addr: ValIdx,
        expected: ValIdx,
        replacement: ValIdx,
        offset: u64,
    },
    /// Direct call to a function by index (fully static; the verifier checks the
    /// index and argument types). Appends the callee's result values — **0, 1, or
    /// many** — at the next block-local indices.
    Call {
        func: FuncIdx,
        /// A boxed slice, not a `Vec`, so the variant fits an [`Inst`]'s 24 bytes (#2713).
        args: Box<[ValIdx]>,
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
    /// never carries one, and a backend that meets one fails closed. Result is one `i32`. The
    /// name is bytes for the reason [`DataSym::name`] is.
    RefSym {
        name: Box<[u8]>,
    },
    /// Indirect call through the function table (§3c): mask `idx` into the table,
    /// runtime-check the selected function's signature against `ty`, then call.
    /// `idx` is an `i32` table index; results are `ty.results`.
    CallIndirect(Box<CallIndirect>),
    /// Capability call (§3c): invoke operation `op` of the interface identified by
    /// `type_id` on the capability named by `handle` — a forgeable `i32` index into
    /// the **host-owned** handle table. At this use site the index is masked into the
    /// table and the entry's `type_id`/generation are re-checked, so a forged index is
    /// **inert**: it traps (wrong type / dead generation) or selects one of this
    /// domain's own granted `type_id` capabilities — never host memory or arbitrary
    /// code (§3c). `sig` is the operation's static signature; its results are appended.
    ///
    /// Phase-1 simplification: `type_id`/`op`/`sig` are inlined immediates (mirroring
    /// `call.dyn`'s inlined `FuncType`). A module-level interface/type section —
    /// which would let the verifier also bound `op` and cross-check `sig` against the
    /// canonical interface — is deferred to §13 linking. Safety does **not** depend on
    /// it: the host-owned table's use-site checks carry it, and the host handler
    /// treats all guest inputs as hostile (§2a authority-TCB).
    CapCall(Box<CapCall>),
    /// Call a host capability through an **import slot** — the §7 late-binding import,
    /// reshaped by IMPORTS.md §3.5 (wire v7). `import` indexes [`Module::imports`]; `op` is
    /// the **consumer-local op index** into the import's declared interface (always `0` for a
    /// flat [`ImportShape::Func`] import) — dispatch remaps it to the provider's op through
    /// the slot's bind-time remap; `args` are the op arguments; `sig` is a self-describing
    /// copy of the op's signature (mirroring `call.cap`/`call.dyn`, so result counting
    /// needs no module context — the verifier checks it equals the type-section resolution).
    /// It deliberately carries **no** `type_id` and **no** handle operand (retired at v8):
    /// bound at instantiation through the domain's import-binding table
    /// ([`CAP_IMPORT_TYPE_ID`]) — the module bytes are never rewritten. Link-form symbolic
    /// calls are a different instruction ([`Inst::CallSym`]).
    CallImport(Box<CallImport>),
    /// §7/§22 **link-form symbolic call** — the loader ABI's placeholder, never executable.
    /// `import` names an entry of the unit's import section (its symbol list);
    /// [`resolve_imports_with`] rewrites every `CallSym` 1:1 by what the name resolves to —
    /// [`Resolved::Func`] → a direct [`Inst::Call`] (`handle` unused), [`Resolved::Slot`] →
    /// [`Inst::CallIndirect`] (the `ConstI32` defining `handle` is patched to the table slot
    /// and `handle` becomes the index), [`Resolved::Cap`] → [`Inst::CapCall`] (`handle` is the
    /// live runtime handle value — link-form cap calls are per-call-site-handle *dynamic*
    /// dispatch; a manifest slot could never carry them). A `CallSym` that survives to
    /// verification is an unresolved symbol and is rejected unconditionally — resolve is
    /// source-to-source *before* `verify_module`, so a mis-link fails closed.
    ///
    /// CONSOLIDATION §7: the always-present `handle` operand (meaningful only for the
    /// `Resolved::Cap` outcome; dead weight for `Func`/`Slot`) is the last special case in the
    /// call encodings — the v7 `ns` field's sibling. It leaves the instruction and the wire at
    /// the **next wire rev** (whenever one happens for its own reasons); no rev is spent on it.
    CallSym(Box<CallSym>),
    /// A **link-form data-symbol address** — the data-side analogue of [`Inst::CallSym`] (D-LINK):
    /// the window address of the exported data symbol `name`, plus `addend`, materialized as a
    /// value. Emitted by a separately-compiled unit that references a global it does **not** define
    /// (a cross-unit `extern`); [`link`] rewrites it **1:1** into a [`Inst::ConstI64`] holding the
    /// resolved address once it has placed the defining unit's data. Fail-closed: an unresolved name
    /// fails the link ([`LinkError::Unresolved`]), and a `DataSym` that *survives* into a runnable
    /// module is a verify error (an object is not executable — the same guarantee as a surviving
    /// `CallSym`). The name rides in the instruction, so instruction insertion/reordering never
    /// desyncs it — there is no position-keyed relocation table. Result is one `i64`.
    ///
    /// With `tls` the symbol is a **thread-local** export (#1715) and the result is its offset within
    /// the program's per-thread block (see [`Module::tls`]), not a window address: code adds it to the
    /// running thread's block address. Resolving a `tls` reference to a plain data export, or the
    /// reverse, fails the link ([`LinkError::TlsMismatch`]).
    DataSym(Box<DataSym>),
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
    CallImportDyn(Box<CallImportDyn>),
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
    /// later [`Inst::LongJmp`] re-enters the frame *here* (returns "twice") with the long-jump value.
    /// Like `cont.*` it is a **call-clobbering** control op (the live state is captured), but it does
    /// not switch stacks and falls through normally on the direct call. The `jmp_buf` token is
    /// **backend-internal** (the interpreter stores a checkpoint index) and opaque to the guest, so
    /// observable behavior matches across engines though the bytes differ; it is transient (not
    /// snapshot-portable). Lowers from the recognized external `setjmp`/`_setjmp`/`sigsetjmp` call.
    SetJmp {
        buf: ValIdx,
    },
    /// `longjmp` (the `<setjmp.h>` non-local jump). Reads the checkpoint token from the guest `jmp_buf`
    /// at byte offset `buf` (`i64`), **unwinds** the call stack back to the captured [`Inst::SetJmp`]
    /// frame (the intervening frames discarded with no per-frame work — C has no cleanups), restores the
    /// data-stack pointer, and re-enters at the `setjmp` continuation, making *that* `setjmp` evaluate
    /// to `val` (`i32`; a `0` `val` becomes `1`, per C). **Never returns** to the next instruction (a
    /// `noreturn` control op; the trailing `unreachable` is dead). A stale/forged token, or a checkpoint
    /// whose frame has already returned, **traps** (in-sandbox; §3b totality). Lowers from the
    /// recognized external `longjmp`/`siglongjmp` call.
    LongJmp {
        buf: ValIdx,
        val: ValIdx,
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

    // ----- §17 SIMD: fixed-128 `v128` (D58) -----
    /// `v128.const`: materialize a 16-byte vector constant (little-endian byte order).
    ConstV128([u8; 16]),
    /// `v128.load`: read 16 little-endian bytes from the confined effective address
    /// `addr + offset` into a `v128`. The single widened (16-byte) masked access — the
    /// only escape-TCB delta SIMD adds (§17/D58); confinement masking is implicit, as for
    /// [`Inst::Load`].
    V128Load {
        addr: ValIdx,
        offset: u64,
    },
    /// `v128.store`: write the 16 little-endian bytes of `value` at the confined effective
    /// address. Produces no SSA result (like [`Inst::Store`]).
    V128Store {
        addr: ValIdx,
        value: ValIdx,
        offset: u64,
    },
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
    /// Lane-wise binary integer op (see [`VIntBinOp`]); `a`/`b`/result are `v128`.
    VIntBin {
        shape: VShape,
        op: VIntBinOp,
        a: ValIdx,
        b: ValIdx,
    },
    /// Lane-wise integer comparison (see [`VICmpOp`]); `a`/`b`/result are `v128` (per-lane all-ones
    /// or all-zeros mask of the lane width).
    VIntCmp {
        shape: VShape,
        op: VICmpOp,
        a: ValIdx,
        b: ValIdx,
    },
    /// Lane-wise float comparison (see [`VFCmpOp`]); `a`/`b`/result are `v128` (per-lane all-ones or
    /// all-zeros mask of the lane width).
    VFloatCmp {
        shape: VShape,
        op: VFCmpOp,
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
    /// Lane-wise unary integer op (see [`VIntUnOp`]); `a`/result are `v128`.
    VIntUn {
        shape: VShape,
        op: VIntUnOp,
        a: ValIdx,
    },
    /// Lane-wise saturating add/sub (see [`VSatBinOp`]); `a`/`b`/result are `v128`. `i8x16`/`i16x8`
    /// only (verifier-enforced).
    VSatBin {
        shape: VShape,
        op: VSatBinOp,
        a: ValIdx,
        b: ValIdx,
    },
    /// Lane **widen** (`extend`, see [`VWidenOp`]); `shape` is the **result** (wider) shape, the
    /// source is its [`VShape::narrower`]. `a`/result are `v128`.
    VWiden {
        shape: VShape,
        op: VWidenOp,
        a: ValIdx,
    },
    /// Lane **narrow** (see [`VNarrowOp`]); `shape` is the **result** (narrow) shape, the source is
    /// its [`VShape::wider`]. `a`/`b`/result are `v128`. `i8x16`/`i16x8` only (verifier-enforced).
    VNarrow {
        shape: VShape,
        op: VNarrowOp,
        a: ValIdx,
        b: ValIdx,
    },
    /// Lane int↔float / float↔float conversion (see [`VCvtOp`]); `a`/result are `v128`.
    VConvert {
        op: VCvtOp,
        a: ValIdx,
    },
    /// Lane-wise float pseudo-min/max (see [`VPMinMaxOp`]); `a`/`b`/result are `v128`. Float shapes.
    VPMinMax {
        shape: VShape,
        op: VPMinMaxOp,
        a: ValIdx,
        b: ValIdx,
    },
    /// `i8x16.popcnt`: per-byte population count. `a`/result are `v128`. Shape is always `i8x16`
    /// (the only shape wasm defines), so no shape field — the verifier needs no lane rule.
    VPopcnt {
        a: ValIdx,
    },
    /// Lane-wise unsigned rounding average `(a + b + 1) >> 1` (computed wide, no overflow).
    /// `a`/`b`/result are `v128`. `i8x16`/`i16x8` only (verifier-enforced — the only shapes wasm
    /// defines `avgr_u` for), so like [`Inst::VSatBin`] there is no JIT bail list.
    VAvgr {
        shape: VShape,
        a: ValIdx,
        b: ValIdx,
    },
    /// `i32x4.dot_i16x8_s`: signed dot product of adjacent `i16` pairs into `i32` lanes —
    /// `result[i] = a[2i]·b[2i] + a[2i+1]·b[2i+1]`. Source `i16x8`, result `i32x4` (the only dot
    /// wasm defines), so no shape field. `a`/`b`/result are `v128`.
    VDot {
        a: ValIdx,
        b: ValIdx,
    },
    /// Signed `i8` dot product of adjacent pairs into `i16` lanes — `result[j] = a[2j]·b[2j] +
    /// a[2j+1]·b[2j+1]` (wrapping at `i16`), both operands read as signed `i8`. Source `i8x16`,
    /// result `i16x8`. The **deterministic** lowering of the relaxed `relaxed_dot_i8x16_i7x16_s`
    /// (the spec-allowed signed-×-signed behavior, not the x86 `pmaddubsw` unsigned-×-signed one).
    VDotI8 {
        a: ValIdx,
        b: ValIdx,
    },
    /// Extended (widening) multiply: widen the low/high half of both `i8x16`/`i16x8`/`i32x4`
    /// operands (sign- or zero-, per [`VWidenOp`]) to the next wider shape, then multiply lane-wise.
    /// `shape` is the **wide result** (`i16x8`/`i32x4`/`i64x2`); `a`/`b`/result are `v128`.
    VExtMul {
        shape: VShape,
        op: VWidenOp,
        a: ValIdx,
        b: ValIdx,
    },
    /// Extended pairwise add: widen every lane of an `i8x16`/`i16x8` source (sign- or zero-, per
    /// `signed`) and sum adjacent pairs into the next wider shape — `out[i] = w(a[2i]) + w(a[2i+1])`.
    /// `shape` is the **wide result** (`i16x8`/`i32x4`); `a`/result are `v128`.
    VExtAddPairwise {
        shape: VShape,
        signed: bool,
        a: ValIdx,
    },
    /// `i16x8.q15mulr_sat_s`: signed Q15 fixed-point multiply with rounding and saturation —
    /// `out[i] = sat_i16((a[i]·b[i] + 0x4000) >> 15)`. Fixed `i16x8` (the only shape wasm defines),
    /// so no shape field. `a`/`b`/result are `v128`.
    VQ15MulrSat {
        a: ValIdx,
        b: ValIdx,
    },
    /// Lane-wise **fused multiply-add** (the relaxed-SIMD `relaxed_madd`/`relaxed_nmadd`): each lane
    /// is `a·b + c` (`neg == false`) or `−a·b + c` (`neg == true`), computed with a **single rounding**
    /// (IEEE-754 FMA). Float shapes (`f32x4`/`f64x2`); `a`/`b`/`c`/result are `v128`. Temen picks the
    /// fused behavior (one of the two the relaxed proposal permits) consistently in both backends —
    /// Cranelift `fma` and the interpreters' `libm` `fma` are both correctly-rounded, so the
    /// differential holds.
    VFma {
        shape: VShape,
        neg: bool,
        a: ValIdx,
        b: ValIdx,
        c: ValIdx,
    },
    /// `v128.any_true`: `i32` `1` if **any** bit of the 128-bit vector is set, else `0`
    /// (shape-agnostic). `a` is `v128`, result `i32`.
    VAnyTrue {
        a: ValIdx,
    },
    /// `<shape>.all_true`: `i32` `1` if **every** lane (of `shape`) is non-zero, else `0`. `a` is
    /// `v128`, result `i32`.
    VAllTrue {
        shape: VShape,
        a: ValIdx,
    },
    /// `<shape>.bitmask`: gather the **high (sign) bit** of each lane into the low bits of an `i32`
    /// (lane `i` → bit `i`). `a` is `v128`, result `i32`.
    VBitmask {
        shape: VShape,
        a: ValIdx,
    },
    /// Lane-wise binary float op (see [`VFloatBinOp`]); `a`/`b`/result are `v128`.
    VFloatBin {
        shape: VShape,
        op: VFloatBinOp,
        a: ValIdx,
        b: ValIdx,
    },
    /// Lane-wise unary float op (see [`VFloatUnOp`]); `a`/result are `v128`.
    VFloatUn {
        shape: VShape,
        op: VFloatUnOp,
        a: ValIdx,
    },
    /// Whole-vector bitwise binary op (see [`VBitBinOp`]); `a`/`b`/result are `v128`.
    VBitBin {
        op: VBitBinOp,
        a: ValIdx,
        b: ValIdx,
    },
    /// `v128.not`: bitwise complement of all 128 bits.
    VNot {
        a: ValIdx,
    },
    /// `v128.bitselect`: per-bit `(a & mask) | (b & !mask)`. All three operands `v128`.
    Bitselect {
        a: ValIdx,
        b: ValIdx,
        mask: ValIdx,
    },
    /// `i8x16.shuffle`: a constant byte shuffle. Each `lanes[i]` (0..32) selects byte `i`
    /// of the result from the 32-byte concatenation `a ++ b` (indices 0..16 = `a`, 16..32
    /// = `b`). Out-of-range indices (≥32) are verifier-rejected.
    Shuffle {
        /// Boxed, so the variant fits an [`Inst`]'s 24 bytes (#2713).
        lanes: Box<[u8; 16]>,
        a: ValIdx,
        b: ValIdx,
    },
    /// `i8x16.swizzle`: dynamic byte select — result byte `i` is `a[b[i]]` when `b[i] < 16`,
    /// else `0`. Both operands and result `v128`.
    Swizzle {
        a: ValIdx,
        b: ValIdx,
    },
}

// Every instruction is 24 bytes (#2713). Instruction arrays are most of a decoded module, and decode,
// verify, every compile and the tree-walker walk them, so a variant whose fields would make it larger
// boxes them: the call variants below, and `DataSym`.
#[cfg(target_pointer_width = "64")]
const _: () = {
    assert!(core::mem::size_of::<Inst>() == 24);
};

/// [`Inst::CallIndirect`]'s fields.
#[derive(Clone, PartialEq, Debug)]
pub struct CallIndirect {
    /// Index into [`Module::types`] naming the [`TypeEntry::Func`] signature to runtime-check the
    /// selected function against (FuncType interning, #922).
    pub ty: u32,
    pub idx: ValIdx,
    pub args: Box<[ValIdx]>,
}

/// [`Inst::CapCall`]'s fields.
#[derive(Clone, PartialEq, Debug)]
pub struct CapCall {
    pub type_id: u32,
    pub op: u32,
    /// Index into [`Module::types`] naming the operation's [`TypeEntry::Func`] signature (FuncType
    /// interning, #922); its results are appended.
    pub sig: u32,
    pub handle: ValIdx,
    pub args: Box<[ValIdx]>,
}

/// [`Inst::CallImport`]'s fields.
#[derive(Clone, PartialEq, Debug)]
pub struct CallImport {
    pub import: u32,
    pub op: u32,
    /// Index into [`Module::types`] naming the op's [`TypeEntry::Func`] signature (FuncType
    /// interning, #922). The verifier resolves the op's signature through the import's declared
    /// interface and checks `types[sig]` equals it.
    pub sig: u32,
    pub args: Box<[ValIdx]>,
}

/// [`Inst::CallSym`]'s fields.
#[derive(Clone, PartialEq, Debug)]
pub struct CallSym {
    pub import: u32,
    /// Index into [`Module::types`] naming the call's [`TypeEntry::Func`] signature (FuncType
    /// interning, #922).
    pub sig: u32,
    pub handle: ValIdx,
    pub args: Box<[ValIdx]>,
}

/// [`Inst::DataSym`]'s fields.
#[derive(Clone, PartialEq, Debug)]
pub struct DataSym {
    /// Bytes, not a `String`, so `Inst: Clone` monomorphizes to a `Copy`-element clone, like a
    /// call's `args`, and never pulls in the concrete `alloc` `String::clone`. That keeps every
    /// `Inst`-manipulating crate (e.g. `temen-peval`) translatable by the strict LLVM on-ramp (the
    /// data-oriented IR invariant that keeps the partial evaluator self-hostable).
    pub name: Box<[u8]>,
    pub addend: i64,
    pub tls: bool,
}

/// [`Inst::CallImportDyn`]'s fields.
#[derive(Clone, PartialEq, Debug)]
pub struct CallImportDyn {
    pub ty: u32,
    pub op: u32,
    /// Index into [`Module::types`] naming the op's [`TypeEntry::Func`] signature (FuncType
    /// interning, #922); the verifier checks `types[sig]` equals the op-`op` signature of the
    /// interface `types[ty]`.
    pub sig: u32,
    pub handle: ValIdx,
    pub args: Box<[ValIdx]>,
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

/// The operands of an instruction, visited by `$f` (a `&mut ValIdx` or `&ValIdx` sink, as `$inst` is
/// `&mut Inst` or `&Inst`): the one exhaustive match behind [`Inst::for_each_operand_mut`] and
/// [`Inst::for_each_operand`], whose bindings take the instruction's mutability.
macro_rules! inst_operands {
    // `$m` is `mut` for the mutable walk: a boxed payload (#2713) is reborrowed through it.
    ($inst:expr, $f:ident $(, $m:ident)?) => {
        match $inst {
            // No value operands.
            Inst::ConstI32(_)
            | Inst::ConstI64(_)
            | Inst::ConstF32(_)
            | Inst::ConstF64(_)
            | Inst::ConstV128(_)
            // Link-form data addresses carry only immediates (a name+addend, or an offset) — no value
            // operands to renumber.
            | Inst::DataSym(_)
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
            | Inst::Eqz { a, .. }
            | Inst::Convert { a, .. }
            | Inst::FUn { a, .. }
            | Inst::FToISat { a, .. }
            | Inst::FToITrap { a, .. }
            | Inst::IToFConv { a, .. }
            | Inst::Cast { a, .. }
            | Inst::Load { addr: a, .. }
            | Inst::AtomicLoad { addr: a, .. }
            | Inst::V128Load { addr: a, .. }
            | Inst::VcpuTlsSet { val: a }
            | Inst::Suspend { value: a }
            | Inst::SetJmp { buf: a }
            | Inst::ThreadJoin { handle: a }
            | Inst::Splat { a, .. }
            | Inst::ExtractLane { a, .. }
            | Inst::VIntUn { a, .. }
            | Inst::VWiden { a, .. }
            | Inst::VConvert { a, .. }
            | Inst::VPopcnt { a, .. }
            | Inst::VExtAddPairwise { a, .. }
            | Inst::VAnyTrue { a, .. }
            | Inst::VAllTrue { a, .. }
            | Inst::VBitmask { a, .. }
            | Inst::VFloatUn { a, .. }
            | Inst::VNot { a, .. }
            | Inst::IntBinImm { a, .. }
            | Inst::IntCmpImm { a, .. } => {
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
            | Inst::V128Store {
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
            | Inst::LongJmp { buf: a, val: b }
            | Inst::ThreadSpawn {
                arg0: a, arg1: b, ..
            }
            | Inst::ReplaceLane { a, b, .. }
            | Inst::VIntBin { a, b, .. }
            | Inst::VIntCmp { a, b, .. }
            | Inst::VFloatCmp { a, b, .. }
            | Inst::VShift { a, amt: b, .. }
            | Inst::VSatBin { a, b, .. }
            | Inst::VNarrow { a, b, .. }
            | Inst::VPMinMax { a, b, .. }
            | Inst::VAvgr { a, b, .. }
            | Inst::VDot { a, b }
            | Inst::VDotI8 { a, b }
            | Inst::VExtMul { a, b, .. }
            | Inst::VQ15MulrSat { a, b }
            | Inst::VFloatBin { a, b, .. }
            | Inst::VBitBin { a, b, .. }
            | Inst::Shuffle { a, b, .. }
            | Inst::Swizzle { a, b } => {
                $f(a);
                $f(b);
            }

            // Three operands.
            Inst::Select { cond, a, b } => {
                $f(cond);
                $f(a);
                $f(b);
            }
            // Bulk-memory ops (D62): dst, src/val, len — all value operands.
            Inst::MemCopy { dst, src, len } | Inst::MemMove { dst, src, len } => {
                $f(dst);
                $f(src);
                $f(len);
            }
            Inst::MemFill { dst, val, len } => {
                $f(dst);
                $f(val);
                $f(len);
            }
            Inst::Bitselect { a, b, mask } => {
                $f(a);
                $f(b);
                $f(mask);
            }
            // Scalar / vector fused multiply-add: `a·b + c`.
            Inst::Fma { a, b, c, .. } | Inst::VFma { a, b, c, .. } => {
                $f(a);
                $f(b);
                $f(c);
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

            // Variable-length operand lists.
            Inst::Call { args, .. } => {
                for v in args {
                    $f(v);
                }
            }
            Inst::CallIndirect(c) => {
                let CallIndirect { idx, args, .. } = &$($m)? **c;
                $f(idx);
                for v in args {
                    $f(v);
                }
            }
            Inst::CapSelfCovers { handle, .. } => $f(handle),
            Inst::CapCall(c) => {
                let CapCall { handle, args, .. } = &$($m)? **c;
                $f(handle);
                for v in args {
                    $f(v);
                }
            }
            Inst::CallImportDyn(c) => {
                let CallImportDyn { handle, args, .. } = &$($m)? **c;
                $f(handle);
                for v in args {
                    $f(v);
                }
            }
            Inst::CallSym(c) => {
                let CallSym { handle, args, .. } = &$($m)? **c;
                $f(handle);
                for v in args {
                    $f(v);
                }
            }
            Inst::CallImport(c) => {
                for v in &$($m)? c.args {
                    $f(v);
                }
            }
            // Phase-2 attach (IMPORTS.md): the handle is its one value operand (`import` is an
            // immediate index into the manifest, not a value).
            Inst::ImportAttach { handle, .. } => $f(handle),
        }
    };
}

/// The operands of a terminator, visited by `$f`: the one exhaustive match behind
/// [`Terminator::for_each_operand_mut`] and [`Terminator::for_each_operand`] (see `inst_operands`).
macro_rules! term_operands {
    ($term:expr, $f:ident) => {
        match $term {
            Terminator::Br { args, .. } => {
                for v in args {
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
                for v in then_args {
                    $f(v);
                }
                for v in else_args {
                    $f(v);
                }
            }
            Terminator::BrTable {
                idx,
                targets,
                default: (_, default_args),
            } => {
                $f(idx);
                for (_, args) in targets {
                    for v in args {
                        $f(v);
                    }
                }
                for v in default_args {
                    $f(v);
                }
            }
            Terminator::Return(vals) => {
                for v in vals {
                    $f(v);
                }
            }
            Terminator::ReturnCall { args, .. } => {
                for v in args {
                    $f(v);
                }
            }
            Terminator::ReturnCallIndirect { idx, args, .. } => {
                $f(idx);
                for v in args {
                    $f(v);
                }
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
    /// One definition: the JIT lowers these calls with it, and whatever must know ahead of a call what
    /// the entry will be handed (the JIT's fork sites, #1768) reads the same pair.
    pub fn host_dispatch(&self) -> Option<(u32, u32)> {
        match self {
            Inst::CapCall(c) => Some((c.type_id, c.op)),
            Inst::CallImport(c) => Some((CAP_IMPORT_TYPE_ID, c.import | (c.op << 16))),
            Inst::CallSym(c) => Some((CAP_IMPORT_TYPE_ID, c.import)),
            Inst::CallImportDyn(c) => Some((CAP_DYN_TYPE_ID, c.ty | (c.op << 16))),
            _ => None,
        }
    }

    /// The signature (an index into [`Module::types`]) and arguments of each call
    /// [`Inst::host_dispatch`] names: `call.cap`, `call.import`, `call.sym` and `call.import.dyn`.
    /// `None` for every other instruction.
    pub fn host_call(&self) -> Option<(u32, &[ValIdx])> {
        match self {
            Inst::CapCall(c) => Some((c.sig, &c.args)),
            Inst::CallImport(c) => Some((c.sig, &c.args)),
            Inst::CallSym(c) => Some((c.sig, &c.args)),
            Inst::CallImportDyn(c) => Some((c.sig, &c.args)),
            _ => None,
        }
    }

    /// The import-table index this instruction carries, read: the forms [`import_slot_mut`]
    /// rewrites (`call.sym`, `call.import`, `import.attach`). `None` for every other instruction.
    pub fn import_slot(&self) -> Option<u32> {
        match self {
            Inst::CallSym(c) => Some(c.import),
            Inst::CallImport(c) => Some(c.import),
            Inst::ImportAttach { import, .. } => Some(*import),
            _ => None,
        }
    }

    /// This instruction's [`Effects`] — the optimizer's legality oracle. Exhaustive by design (no
    /// wildcard arm) so adding an `Inst` variant forces a classification decision here.
    pub fn effects(&self) -> Effects {
        // Terse constructor for the non-pure arms: (can_trap, reads_mem, writes_mem, side_effect).
        let fx = |can_trap, reads_mem, writes_mem, side_effect| Effects {
            can_trap,
            reads_mem,
            writes_mem,
            side_effect,
        };
        match self {
            // ---- Pure value ops: consts, integer/float/SIMD arithmetic, compares, conversions,
            // lane ops, pointer casts. Always the same result, no fault, no memory, no effect. ----
            Inst::ConstI32(_)
            | Inst::ConstI64(_)
            | Inst::ConstF32(_)
            | Inst::ConstF64(_)
            | Inst::ConstV128(_)
            | Inst::IntCmp { .. }
            | Inst::IntCmpImm { .. }
            | Inst::IntUn { .. }
            | Inst::Eqz { .. }
            | Inst::Convert { .. }
            | Inst::Select { .. }
            | Inst::FBin { .. }
            | Inst::FUn { .. }
            | Inst::FCmp { .. }
            // saturating float→int does not trap (the trapping variant is `FToITrap`, below)
            | Inst::FToISat { .. }
            | Inst::IToFConv { .. }
            | Inst::Cast { .. }
            | Inst::Fma { .. }
            | Inst::RefFunc { .. }
            // A link-form function reference: pure (a to-be-`ref.func`), like `ref.func` itself.
            | Inst::RefSym { .. }
            // Link-form address materialization: pure (a to-be-`ConstI64`), no fault/mem/effect.
            // CSE/DCE on them is sound (same name+addend ⇒ same address); the linker rewrites them
            // to real consts before any backend runs.
            | Inst::DataSym(_)
            | Inst::DataSelf { .. }
            | Inst::DataTop
            | Inst::Splat { .. }
            | Inst::ExtractLane { .. }
            | Inst::ReplaceLane { .. }
            | Inst::VIntBin { .. }
            | Inst::VIntCmp { .. }
            | Inst::VFloatCmp { .. }
            | Inst::VShift { .. }
            | Inst::VIntUn { .. }
            | Inst::VSatBin { .. }
            | Inst::VWiden { .. }
            | Inst::VNarrow { .. }
            | Inst::VConvert { .. }
            | Inst::VPMinMax { .. }
            | Inst::VPopcnt { .. }
            | Inst::VAvgr { .. }
            | Inst::VDot { .. }
            | Inst::VDotI8 { .. }
            | Inst::VFma { .. }
            | Inst::VExtMul { .. }
            | Inst::VExtAddPairwise { .. }
            | Inst::VQ15MulrSat { .. }
            | Inst::VAnyTrue { .. }
            | Inst::VAllTrue { .. }
            | Inst::VBitmask { .. }
            | Inst::VFloatBin { .. }
            | Inst::VFloatUn { .. }
            | Inst::VBitBin { .. }
            | Inst::VNot { .. }
            | Inst::Bitselect { .. }
            | Inst::Shuffle { .. }
            | Inst::Swizzle { .. } => Effects::default(),

            // `div`/`rem` trap on a zero (or signed-overflow) divisor; the rest of `IntBin` is pure.
            Inst::IntBin { op, .. } | Inst::IntBinImm { op, .. } => fx(
                matches!(op, BinOp::DivS | BinOp::DivU | BinOp::RemS | BinOp::RemU),
                false,
                false,
                false,
            ),
            // Trapping float→int: NaN / out-of-range input traps. Pure otherwise.
            Inst::FToITrap { .. } => fx(true, false, false, false),

            // ---- Guest linear-memory access. Every one can trap (out-of-window / misaligned). ----
            Inst::Load { .. } | Inst::V128Load { .. } => fx(true, true, false, false),
            Inst::Store { .. } | Inst::V128Store { .. } | Inst::MemFill { .. } => {
                fx(true, false, true, false)
            }
            Inst::MemCopy { .. } | Inst::MemMove { .. } => fx(true, true, true, false),

            // ---- Atomics: memory access **plus** a synchronization barrier (`side_effect`), so they
            // are never removed, duplicated, or reordered across. ----
            Inst::AtomicLoad { .. } => fx(true, true, false, true),
            Inst::AtomicStore { .. } => fx(true, false, true, true),
            Inst::AtomicRmw { .. } | Inst::AtomicCmpxchg { .. } => fx(true, true, true, true),
            Inst::AtomicFence { .. } => fx(false, false, false, true),
            // futex wait reads the compared word and blocks; notify touches no memory and cannot fault.
            Inst::MemoryWait { .. } => fx(true, true, false, true),
            Inst::MemoryNotify { .. } => fx(false, false, false, true),

            // ---- Calls: a guest callee or host handler may read, write, trap, or do anything — the
            // conservative full clobber. (`CallImport` is resolved to `CapCall` before a backend, but
            // is classified for completeness.) ----
            Inst::Call { .. }
            | Inst::CallIndirect(_)
            | Inst::CallImport(_)
            | Inst::CallImportDyn(_)
            | Inst::CallSym(_)
            | Inst::CapCall(_) => fx(true, true, true, true),
            // `export.handle` mints/aliases host capability state (a grant into the own table).
            Inst::ExportHandle { .. } => fx(false, false, false, true),
            // `import.attach` mutates host binding state (no guest-memory access, but ordering
            // against every `call.import` matters) — conservative full clobber, like the calls.
            Inst::ImportAttach { .. } => fx(true, true, true, true),

            // ---- Fibers, threads, and non-local control transfer. ----
            Inst::ContNew { .. } => fx(false, false, false, true), // allocates a fiber; runs nothing yet
            Inst::ContResume { .. } | Inst::Suspend { .. } => {
                fx(true, true, true, true) // stack switch → clobber
            }
            Inst::SetJmp { .. } => fx(true, false, true, true), // writes an opaque token into the guest jmp_buf
            Inst::LongJmp { .. } => fx(true, true, false, true), // reads the jmp_buf; noreturn unwind
            Inst::ThreadSpawn { .. } => fx(false, true, true, true), // shares memory with the new vCPU
            Inst::ThreadJoin { .. } => fx(true, true, true, true), // blocks; joined writes + trap propagate

            // ---- Ambient runtime-state intrinsics (`vcpu.tls`). Authority-neutral
            // and read-only over guest memory, but they touch mutable runtime state (the per-vCPU TLS
            // word), so they carry `side_effect` — never CSE'd across a clobber, never removed. The
            // `self.count`/`get`/`resolve`/`label`/`attest` reflection ops are now `call.cap
            // CAP_SELF` and take the generic `CapCall` effects. ----
            Inst::VcpuTlsGet | Inst::VcpuTlsSet { .. } => fx(false, false, false, true),
            // §3.5 reflection: `type_id` interns into the host table (mutable runtime state);
            // `covers` probes a handle (dead handle → -errno, no trap).
            Inst::CapSelfTypeId { .. } | Inst::CapSelfCovers { .. } => fx(false, false, false, true),
        }
    }

    /// Apply `f` to **every value operand** of this instruction, in place. Exhaustive on purpose
    /// (no wildcard arm): adding an `Inst` variant that carries a [`ValIdx`] must fail to compile
    /// here rather than silently skip an operand and miscompile after a renumbering pass. `FuncIdx`
    /// immediates (`RefFunc`/`ThreadSpawn::func`) are *not* value operands and are left alone.
    ///
    /// This lives beside [`Inst::effects`] so temen-ir is the single source of truth for both "what
    /// effect does this op have" and "what are its operands"; the optimizer's `map_operands` /
    /// `each_operand` are thin adapters over it (#913).
    pub fn for_each_operand_mut(&mut self, f: &mut impl FnMut(&mut ValIdx)) {
        inst_operands!(self, f, mut)
    }

    /// [`Inst::for_each_operand_mut`], reading: the same operands in the same order, without a
    /// copy of the instruction to visit.
    pub fn for_each_operand(&self, f: &mut impl FnMut(&ValIdx)) {
        inst_operands!(self, f)
    }

    /// Derive the SSA result types appended by this instruction — the single source of truth shared
    /// by [`frame_layout::compute_func_regs_into`], [`Inst::result_count`], `temen-verify`, and
    /// `temen-wasm-jit` (`#3489`, Invariant #15).
    ///
    /// Returns `None` only when a dynamic lookup (`func_results`, `types`, or `select_ty`) fails to
    /// resolve.
    pub fn result_types<'a>(
        &self,
        func_results: impl FnOnce(FuncIdx) -> Option<&'a [ValType]>,
        types: &'a [TypeEntry],
        select_ty: impl FnOnce(ValIdx) -> Option<ValType>,
    ) -> Option<InstResultTypes<'a>> {
        let sig_results = |t: u32| match types.get(t as usize) {
            Some(TypeEntry::Func(ft)) => Some(InstResultTypes::Row(&ft.results)),
            _ => None,
        };
        Some(match self {
            Inst::Store { .. }
            | Inst::MemCopy { .. }
            | Inst::MemMove { .. }
            | Inst::MemFill { .. }
            | Inst::AtomicStore { .. }
            | Inst::AtomicFence { .. }
            | Inst::VcpuTlsSet { .. }
            | Inst::LongJmp { .. }
            | Inst::V128Store { .. } => InstResultTypes::None,
            Inst::ConstI32(_)
            | Inst::IntCmp { .. }
            | Inst::IntCmpImm { .. }
            | Inst::Eqz { .. }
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
            | Inst::VAnyTrue { .. }
            | Inst::VAllTrue { .. }
            | Inst::VBitmask { .. } => InstResultTypes::One(ValType::I32),
            Inst::ConstI64(_)
            | Inst::DataSym(_)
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
            | Inst::V128Load { .. }
            | Inst::Splat { .. }
            | Inst::ReplaceLane { .. }
            | Inst::VIntBin { .. }
            | Inst::VIntCmp { .. }
            | Inst::VFloatCmp { .. }
            | Inst::VShift { .. }
            | Inst::VIntUn { .. }
            | Inst::VSatBin { .. }
            | Inst::VWiden { .. }
            | Inst::VNarrow { .. }
            | Inst::VConvert { .. }
            | Inst::VPMinMax { .. }
            | Inst::VPopcnt { .. }
            | Inst::VAvgr { .. }
            | Inst::VDot { .. }
            | Inst::VDotI8 { .. }
            | Inst::VExtMul { .. }
            | Inst::VExtAddPairwise { .. }
            | Inst::VQ15MulrSat { .. }
            | Inst::VFma { .. }
            | Inst::VFloatBin { .. }
            | Inst::VFloatUn { .. }
            | Inst::VBitBin { .. }
            | Inst::VNot { .. }
            | Inst::Bitselect { .. }
            | Inst::Shuffle { .. }
            | Inst::Swizzle { .. } => InstResultTypes::One(ValType::V128),
            Inst::Call { func, .. } => InstResultTypes::Row(func_results(*func)?),
            Inst::CallIndirect(c) => sig_results(c.ty)?,
            Inst::CapCall(c) => sig_results(c.sig)?,
            Inst::CallImport(c) => sig_results(c.sig)?,
            Inst::CallSym(c) => sig_results(c.sig)?,
            Inst::CallImportDyn(c) => sig_results(c.sig)?,
            Inst::ContResume { .. } => InstResultTypes::Two(ValType::I32, ValType::I64),
            Inst::ThreadJoin { .. } => InstResultTypes::Two(ValType::I64, ValType::I64),
        })
    }

    /// How many values this instruction appends at the next block-local indices.
    ///
    /// Derived from [`Inst::result_types`] (Invariant #15); malformed indices report `0`.
    pub fn result_count(&self, fn_results: &[usize], types: &[TypeEntry]) -> usize {
        if let Inst::Call { func, .. } = self {
            return fn_results.get(*func as usize).copied().unwrap_or(0);
        }
        self.result_types(|_| Some(&[]), types, |_| Some(ValType::I32))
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

/// One branch edge: a target block plus the argument values for its parameters.
pub type Edge = (BlockIdx, Vec<ValIdx>);

/// Block terminators. Exactly one per block; only at the block end.
#[derive(Clone, PartialEq, Debug)]
pub enum Terminator {
    /// Unconditional branch with block arguments.
    Br { target: BlockIdx, args: Vec<ValIdx> },
    /// Two-target conditional branch (no implicit fallthrough, §3b). `cond` is `i32`.
    BrIf {
        cond: ValIdx,
        then_blk: BlockIdx,
        then_args: Vec<ValIdx>,
        else_blk: BlockIdx,
        else_args: Vec<ValIdx>,
    },
    /// Indexed multi-way branch. `idx` (`i32`) selects `targets[idx]`, or `default`
    /// when out of range. Each edge carries its own block arguments.
    BrTable {
        idx: ValIdx,
        targets: Vec<Edge>,
        default: Edge,
    },
    /// Return values matching the function's result signature.
    Return(Vec<ValIdx>),
    /// Tail call (`return_call`): replace the current frame with a direct callee
    /// whose results are this function's results. Args match the callee's params.
    ReturnCall { func: FuncIdx, args: Vec<ValIdx> },
    /// Indirect tail call (`return_call.dyn`): like [`Terminator::ReturnCall`]
    /// but dispatched through the function table (masked + signature-checked, §3c).
    ReturnCallIndirect {
        /// Index into [`Module::types`] naming the [`TypeEntry::Func`] signature to
        /// runtime-check the selected function against (FuncType interning, #922).
        ty: u32,
        idx: ValIdx,
        args: Vec<ValIdx>,
    },
    /// Abort: control must not reach here. Delivers a trap to the host (§3b/§5).
    /// Covers both `unreachable` and language-level `trap`/`assert` failure.
    Unreachable,
}

impl Terminator {
    /// Each edge of this terminator: its successor and the arguments it passes (in `br_table`
    /// order, the default last). A return or tail call has none.
    pub fn edges(&self) -> Vec<(BlockIdx, &[ValIdx])> {
        (0..).map_while(|k| self.edge(k)).collect()
    }

    /// Edge `k` of [`Terminator::edges`], without building the list.
    pub fn edge(&self, k: usize) -> Option<(BlockIdx, &[ValIdx])> {
        let (b, args) = match self {
            Terminator::Br { target, args } if k == 0 => (target, args),
            Terminator::BrIf {
                then_blk,
                then_args,
                ..
            } if k == 0 => (then_blk, then_args),
            Terminator::BrIf {
                else_blk,
                else_args,
                ..
            } if k == 1 => (else_blk, else_args),
            Terminator::BrTable {
                targets, default, ..
            } => {
                let (b, args) = targets.get(k).or((k == targets.len()).then_some(default))?;
                (b, args)
            }
            _ => return None,
        };
        Some((*b, args.as_slice()))
    }

    /// Keep an edge argument only where `keep(successor, position)` says so.
    pub fn retain_edge_args(&mut self, mut keep: impl FnMut(BlockIdx, usize) -> bool) {
        let mut trim = |target: BlockIdx, args: &mut Vec<ValIdx>| {
            let mut j = 0;
            args.retain(|_| {
                j += 1;
                keep(target, j - 1)
            });
        };
        match self {
            Terminator::Br { target, args } => trim(*target, args),
            Terminator::BrIf {
                then_blk,
                then_args,
                else_blk,
                else_args,
                ..
            } => {
                trim(*then_blk, then_args);
                trim(*else_blk, else_args);
            }
            Terminator::BrTable {
                targets, default, ..
            } => {
                for (t, args) in targets.iter_mut() {
                    trim(*t, args);
                }
                trim(default.0, &mut default.1);
            }
            Terminator::Return(_)
            | Terminator::ReturnCall { .. }
            | Terminator::ReturnCallIndirect { .. }
            | Terminator::Unreachable => {}
        }
    }

    /// Apply `f` to every **value operand** of this terminator, in place — the branch condition /
    /// table index, all edge block-arguments, and return / tail-call arguments. Block-index
    /// *targets* are **not** value operands and are left untouched (the optimizer remaps those
    /// separately). Exhaustive on purpose (no wildcard arm), the sibling of
    /// [`Inst::for_each_operand_mut`], so temen-ir owns terminator operand traversal too (#913).
    pub fn for_each_operand_mut(&mut self, f: &mut impl FnMut(&mut ValIdx)) {
        term_operands!(self, f)
    }

    /// [`Terminator::for_each_operand_mut`], reading: the same operands in the same order, without
    /// a copy of the terminator to visit.
    pub fn for_each_operand(&self, f: &mut impl FnMut(&ValIdx)) {
        term_operands!(self, f)
    }

    /// Apply `f` to every branch target of this terminator, in place, in [`Terminator::edges`]
    /// order. A return or tail call has none.
    pub fn for_each_target_mut(&mut self, f: &mut impl FnMut(&mut BlockIdx)) {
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
                for (t, _) in targets.iter_mut() {
                    f(t);
                }
                f(&mut default.0);
            }
            Terminator::Return(_)
            | Terminator::ReturnCall { .. }
            | Terminator::ReturnCallIndirect { .. }
            | Terminator::Unreachable => {}
        }
    }
}

/// A basic block: a typed parameter list, a straight-line body, one terminator.
#[derive(Clone, PartialEq, Debug)]
pub struct Block {
    /// This block's parent in the function's dominance certificate (DESIGN.md §3a): an earlier
    /// block that dominates it. The entry block has none and holds `0`.
    pub parent: BlockIdx,
    pub params: Vec<ValType>,
    /// The values of ancestor blocks this block uses, each as `(block, value)`. They take the
    /// block-local indices after the params, in order, before the instruction results.
    pub captures: Vec<(BlockIdx, ValIdx)>,
    pub insts: Vec<Inst>,
    pub term: Terminator,
}

impl Block {
    /// How many values the block has before its first instruction result: its params, then its
    /// captures.
    pub fn inputs(&self) -> usize {
        self.params.len() + self.captures.len()
    }
}

/// A function: signature plus its blocks (`blocks[0]` is the entry block, whose
/// parameter types must equal the function's parameter types — §3b).
#[derive(Clone, PartialEq, Debug)]
pub struct Func {
    pub params: Vec<ValType>,
    pub results: Vec<ValType>,
    pub blocks: Vec<Block>,
}

impl Func {
    /// Whether this function uses any §12 fiber/thread/futex op (`cont.*`, `thread.*`,
    /// `atomic.wait`/`notify`). The single source of truth for backends that must agree on
    /// rejecting concurrency in a context that cannot host it — e.g. a §14 JIT child (no
    /// per-child runtimes). A guest-submitted `Jit`-capability unit is now a *finer* gate — it
    /// admits fibers and rejects only threads/futex ([`uses_threads`](Func::uses_threads) `||`
    /// [`uses_futex`](Func::uses_futex)), DESIGN.md §22 "Concurrency" (renegotiated 2026-07-30) —
    /// so this whole-set predicate is no longer what that path uses.
    pub fn uses_concurrency(&self) -> bool {
        self.blocks.iter().any(|b| {
            b.insts.iter().any(|i| {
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
        })
    }

    /// Whether this function contains a **fiber** op (`cont.new`/`cont.resume`/`suspend`) — the
    /// scheduling primitives a guest-submitted `Jit` unit **may** host: they switch stacks *within*
    /// the domain, on the caller's thread, so a unit that runs its own scheduler to completion never
    /// parks across the synchronous `call.cap` it runs inside (DESIGN.md §22 "Concurrency"). Split
    /// out of [`uses_concurrency`](Func::uses_concurrency) so the submitted-unit gate can admit
    /// fibers while still rejecting threads/futex.
    pub fn uses_fibers(&self) -> bool {
        self.blocks.iter().any(|b| {
            b.insts.iter().any(|i| {
                matches!(
                    i,
                    Inst::ContNew { .. } | Inst::ContResume { .. } | Inst::Suspend { .. }
                )
            })
        })
    }

    /// Whether this function contains a **vCPU/thread** op (`thread.spawn`/`thread.join`) — real OS
    /// threads (§12 vCPUs). A submitted `Jit` unit **may** host these once **installed** into a
    /// thread-hosting domain (CONSOLIDATION.md §11 — installed code runs in the caller's frames on the
    /// scheduler seam); an **invoked** unit still may not (its sealed `run_invoke` is seam-free, so a
    /// thread op CapFaults). Split out for the submitted-unit gate (`define_extra`'s null-thunk check /
    /// the invoke-dispatch seam gate).
    pub fn uses_threads(&self) -> bool {
        self.blocks.iter().any(|b| {
            b.insts
                .iter()
                .any(|i| matches!(i, Inst::ThreadSpawn { .. } | Inst::ThreadJoin { .. }))
        })
    }

    /// Whether this function names a function of its own module by index: `ref.func`, or the entry
    /// of a `thread.spawn`. A §22 unit with such a function has its functions installed into the
    /// domain's `call.dyn` table, so the index reaches the unit's function rather than module 0's
    /// (DESIGN.md §22 "Unit-own funcrefs"). Every engine installs on this one test, so they fill the
    /// same slots.
    pub fn names_own_funcs(&self) -> bool {
        self.blocks.iter().any(|b| {
            b.insts
                .iter()
                .any(|i| matches!(i, Inst::RefFunc { .. } | Inst::ThreadSpawn { .. }))
        })
    }

    /// Whether this function contains a fiber or thread **scheduling** op (`cont.*`, `suspend`,
    /// `thread.spawn`/`join`) — [`uses_concurrency`](Func::uses_concurrency) minus the futex ops
    /// (`atomic.wait`/`notify`). A §14 JIT child gets no per-child fiber/thread runtime (rejected),
    /// but *can* wait/notify against its parent domain's shared futex — the granted-children
    /// pipeline rendezvous — so the child compile distinguishes the two.
    pub fn uses_fibers_or_threads(&self) -> bool {
        self.blocks.iter().any(|b| {
            b.insts.iter().any(|i| {
                matches!(
                    i,
                    Inst::ContNew { .. }
                        | Inst::ContResume { .. }
                        | Inst::Suspend { .. }
                        | Inst::ThreadSpawn { .. }
                        | Inst::ThreadJoin { .. }
                )
            })
        })
    }

    /// Whether this function issues a static `Instantiator.instantiate_rec` (`call.cap 6 17` — the
    /// one spawn form, placed detached, #1863). See [`Module::spawns_detached`].
    pub fn spawns_detached(&self) -> bool {
        self.issues_instantiator(&[0])
    }

    /// Whether this function issues a static `Instantiator` op among `ops`.
    fn issues_instantiator(&self, ops: &[u32]) -> bool {
        self.blocks.iter().any(|b| {
            b.insts.iter().any(|i| {
                matches!(i, Inst::CapCall(c) if c.type_id == cap_id::INSTANTIATOR && ops.contains(&c.op))
            })
        })
    }

    /// Whether this function uses a §12 op other than `atomic.wait`: a fiber or thread op, or
    /// `notify` ([`uses_concurrency`](Func::uses_concurrency) minus the wait). A process image whose
    /// only §12 op is the wait runs on one vCPU, and its waits only park it: a host whose cross-tier
    /// bounces can park runs them in one (#2050), as it runs a pipe read.
    pub fn uses_concurrency_besides_wait(&self) -> bool {
        self.uses_fibers_or_threads()
            || self.blocks.iter().any(|b| {
                b.insts
                    .iter()
                    .any(|i| matches!(i, Inst::MemoryNotify { .. }))
            })
    }

    /// Whether this function contains a futex op (`atomic.wait`/`notify`). Split out of
    /// [`uses_concurrency`](Func::uses_concurrency) for the §14 JIT child compile: waits/notifies
    /// are allowed when the child shares its parent domain's futex, rejected otherwise.
    pub fn uses_futex(&self) -> bool {
        self.blocks.iter().any(|b| {
            b.insts
                .iter()
                .any(|i| matches!(i, Inst::MemoryWait { .. } | Inst::MemoryNotify { .. }))
        })
    }

    /// Whether this function contains a `suspend` op ([`Inst::Suspend`]) — the *yielding* half of
    /// the fiber family, split out of [`uses_fibers`](Func::uses_fibers) the way
    /// [`uses_futex`](Func::uses_futex) is split out of
    /// [`uses_concurrency`](Func::uses_concurrency).
    ///
    /// `cont.new`/`cont.resume` create and drive a fiber and are self-contained: whoever runs them
    /// owns both sides. `suspend` is the one that needs a *resumer already on the stack* — so a
    /// function reached where no fiber is active (a cross-tier bounce entry, whose nested drive has
    /// an empty resume chain) can run the other two but not this one. #1370.
    pub fn uses_suspend(&self) -> bool {
        self.blocks
            .iter()
            .any(|b| b.insts.iter().any(|i| matches!(i, Inst::Suspend { .. })))
    }

    /// #2877 — whether this function takes `setjmp` checkpoints (it contains an [`Inst::SetJmp`]):
    /// each of its activations owns the checkpoints it took, which die when it exits. The engines drop
    /// them at each of its exits, and the inliner keeps it whole, since inlining it would move its
    /// checkpoints into its caller's activation and so outlive its return.
    pub fn takes_checkpoints(&self) -> bool {
        self.blocks
            .iter()
            .any(|b| b.insts.iter().any(|i| matches!(i, Inst::SetJmp { .. })))
    }

    /// Whether this function contains any `setjmp`/`longjmp` op ([`Inst::SetJmp`]/[`Inst::LongJmp`]).
    /// Used to reject a §14 JIT child that uses `setjmp` (no per-child `setjmp` runtime yet — like
    /// `uses_concurrency` for fibers/threads).
    pub fn uses_setjmp(&self) -> bool {
        self.blocks.iter().any(|b| {
            b.insts
                .iter()
                .any(|i| matches!(i, Inst::SetJmp { .. } | Inst::LongJmp { .. }))
        })
    }
}

/// The block params of a function that only forward a value (#2448).
///
/// Block-local SSA (D1, D32) makes every value live across a block one of its params, so most of a
/// large function's params only pass on a value that a block dominating theirs defined: every edge
/// into such a param passes it that value, or the param itself. A backend may take the param as the
/// value, with no phi and no copy. That is sound for the reason trivial-phi removal is: the value's
/// block dominates the param's. Cranelift's `remove_constant_phis` finds the same set. Only edges
/// from reachable blocks count. A param of the entry block, or of a block nothing reaches, is its own.
pub struct Forwards {
    /// Each block's first param's place in `src`, then one past the last block's last.
    first: Vec<u32>,
    /// Per param, the value it forwards (`block << 32 | index`), or [`Forwards::OWN`].
    src: Vec<u64>,
}

impl Forwards {
    /// A param that is its own value.
    const OWN: u64 = u64::MAX;
    /// A param no edge has spoken for yet (only while [`Func::forwards`] runs).
    const UNKNOWN: u64 = u64::MAX - 1;
    /// Passes over a function before the analysis gives up and calls every param its own. A pass
    /// costs one look at each edge argument; real code settles in a few.
    const PASSES: usize = 32;

    /// The value block `b`'s param `i` forwards, as its block and its index there (a param of
    /// that block that is its own, or a result in it), or `None` for a param that is its own or
    /// that the block does not have (an edge's extra argument stays an argument).
    pub fn source(&self, b: usize, i: usize) -> Option<(BlockIdx, ValIdx)> {
        let (lo, hi) = (
            *self.first.get(b)? as usize,
            *self.first.get(b + 1)? as usize,
        );
        match *self.src[lo..hi].get(i)? {
            Self::OWN => None,
            v => Some(((v >> 32) as BlockIdx, v as ValIdx)),
        }
    }
}

impl Func {
    /// This function's block params that only forward a value ([`Forwards`]).
    ///
    /// A fixpoint over the edges from reachable blocks, in reverse postorder. A value is
    /// `block << 32 | index`. An argument that names a param stands for what that param forwards,
    /// or for the param once it is its own. A param whose arguments, its own aside, all stand for
    /// one value forwards it; two values make it its own.
    pub fn forwards(&self) -> Forwards {
        let n = self.blocks.len();
        let mut first = Vec::with_capacity(n + 1);
        let mut total = 0usize;
        for b in &self.blocks {
            first.push(total as u32);
            total += b.params.len();
        }
        first.push(total as u32);
        // Only a param past the entry's can forward, so a function with none has nothing to settle.
        // Nor can a function whose every param meets two distinct arguments (its own aside), as
        // they stand and unresolved, on the edges into it: the fixpoint needs a param that meets
        // one to start from. That is a raised function's shape (#2586), so it is the common case,
        // and `none_forward` finds it in one pass. Every param its own is correct for any
        // function; it is what the fixpoint itself falls back to.
        if self.blocks.iter().skip(1).all(|b| b.params.is_empty()) || self.none_forward(&first) {
            return Forwards {
                first,
                src: vec![Forwards::OWN; total],
            };
        }
        // An edge into a block from a reachable one: its source block (a value's high half), where
        // that block's params start in `src`, how many it has, and the arguments.
        #[derive(Clone, Copy)]
        struct In<'a> {
            from: u64,
            at: usize,
            np: usize,
            args: &'a [ValIdx],
        }
        // The blocks reachable from the entry, in reverse postorder. The walk sees each edge of a
        // reachable block once, and keeps those into a block with params.
        let mut reach = vec![false; n];
        let mut post = Vec::with_capacity(n);
        let mut into: Vec<(BlockIdx, In)> = Vec::new();
        let mut stack: Vec<(usize, usize)> = vec![(0, 0)];
        reach[0] = true;
        while let Some(top) = stack.last_mut() {
            let (b, k) = *top;
            match self.blocks[b].term.edge(k) {
                Some((t, args)) => {
                    top.1 += 1;
                    let t = t as usize;
                    if self.blocks.get(t).is_some_and(|tb| !tb.params.is_empty()) {
                        let e = In {
                            from: (b as u64) << 32,
                            at: first[b] as usize,
                            np: self.blocks[b].params.len(),
                            args,
                        };
                        into.push((t as BlockIdx, e));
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
        // The blocks with params to settle: reachable, past the entry, with params.
        let order: Vec<usize> = post
            .into_iter()
            .rev()
            .filter(|&b| b != 0 && !self.blocks[b].params.is_empty())
            .collect();
        // Each block's edges in, as one run: block `t`'s are `into[starts[t]..starts[t + 1]]`.
        into.sort_unstable_by_key(|&(t, _)| t);
        let mut starts = vec![0u32; n + 1];
        for &(t, _) in &into {
            starts[t as usize + 1] += 1;
        }
        for t in 0..n {
            starts[t + 1] += starts[t];
        }
        let mut src = vec![Forwards::OWN; total];
        for &t in &order {
            let lo = first[t] as usize;
            src[lo..lo + self.blocks[t].params.len()].fill(Forwards::UNKNOWN);
        }
        let mut settled = false;
        for _ in 0..Forwards::PASSES {
            let mut changed = false;
            for &t in &order {
                for i in 0..self.blocks[t].params.len() {
                    let at = first[t] as usize + i;
                    if src[at] == Forwards::OWN {
                        continue;
                    }
                    let me = (t as u64) << 32 | i as u64;
                    let mut val = Forwards::UNKNOWN;
                    for (_, e) in &into[starts[t] as usize..starts[t + 1] as usize] {
                        let Some(&a) = e.args.get(i) else {
                            val = Forwards::OWN;
                            break;
                        };
                        let mut v = e.from | a as u64;
                        if (a as usize) < e.np {
                            v = match src[e.at + a as usize] {
                                Forwards::OWN => v,
                                Forwards::UNKNOWN => continue,
                                w => w,
                            };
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
                // A param no edge spoke for (a cycle of params that never meets a value) is its
                // own, and whatever counted on it looks again.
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

    /// Whether one pass over the blocks in index order shows that no param past the entry meets
    /// fewer than two distinct arguments ([`Func::forwards`]'s fast path, #2586). The pass walks a
    /// block's edges only once an edge already walked reaches it, so it sees just edges from
    /// reachable blocks, as the fixpoint does. A raised function numbers its blocks in reverse
    /// postorder, so the pass reaches all of them; where it misses one, it cannot tell, and says
    /// so. Seeing fewer edges only makes a param look more like one that forwards, so a `true`
    /// here holds for the full analysis too, save for a cycle of params that all forward one value
    /// while each meets two arguments, which `raise` leaves no function.
    fn none_forward(&self, first: &[u32]) -> bool {
        const TWO: u64 = u64::MAX;
        const NONE: u64 = u64::MAX - 1;
        let mut one = vec![NONE; first.last().map_or(0, |&f| f as usize)];
        let mut reached = vec![false; self.blocks.len()];
        reached[0] = true;
        for (b, blk) in self.blocks.iter().enumerate() {
            if !reached[b] {
                continue;
            }
            let mut k = 0;
            while let Some((t, args)) = blk.term.edge(k) {
                k += 1;
                let Some(tb) = self.blocks.get(t as usize) else {
                    continue;
                };
                reached[t as usize] = true;
                let at = first[t as usize] as usize;
                for (i, s) in one[at..at + tb.params.len()].iter_mut().enumerate() {
                    let v = match args.get(i) {
                        Some(&a) if b == t as usize && a as usize == i => continue,
                        Some(&a) => (b as u64) << 32 | a as u64,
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
            addr: 0,
            offset: 0,
        }
        .effects();
        assert!(al.reads_mem && al.side_effect && !al.removable_if_dead());
        let rmw = Inst::AtomicRmw {
            ty: IntTy::I32,
            op: AtomicRmwOp::Add,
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
                args: vec![].into(),
            },
            Inst::CallIndirect(Box::new(CallIndirect {
                ty: 0, // #922: only effects() is tested here; the sig is never resolved
                idx: 0,
                args: vec![].into(),
            })),
            Inst::CapCall(Box::new(CapCall {
                type_id: 0,
                op: 0,
                sig: 0, // #922: only effects() is tested here; the sig is never resolved
                handle: 0,
                args: vec![].into(),
            })),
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
        // `vcpu.tls` reads or writes *runtime* state, not guest memory. (The `self.*`
        // reflection ops are now `call.cap CAP_SELF` and take the generic full-clobber `CapCall`
        // effects.)
        let tls = Inst::VcpuTlsGet.effects();
        assert!(tls.side_effect && !tls.reads_mem && !tls.writes_mem && !tls.can_trap);
        assert!(!tls.removable_if_dead());
    }

    #[test]
    fn pure_implies_removable_for_every_representative() {
        // The load-bearing invariant every pass leans on: a pure op is always removable-if-dead.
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
            Inst::VNot { a: 0 },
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

    fn blk(params: usize, consts: usize, term: Terminator) -> Block {
        Block {
            parent: 0,
            captures: vec![],
            params: vec![ValType::I32; params],
            insts: (0..consts).map(|_| Inst::ConstI32(0)).collect(),
            term,
        }
    }

    fn br(target: BlockIdx, args: &[ValIdx]) -> Terminator {
        Terminator::Br {
            target,
            args: args.to_vec(),
        }
    }

    fn br_if(cond: ValIdx, t: (BlockIdx, &[ValIdx]), e: (BlockIdx, &[ValIdx])) -> Terminator {
        Terminator::BrIf {
            cond,
            then_blk: t.0,
            then_args: t.1.to_vec(),
            else_blk: e.0,
            else_args: e.1.to_vec(),
        }
    }

    fn func(blocks: Vec<Block>) -> Func {
        Func {
            params: blocks[0].params.clone(),
            results: Vec::new(),
            blocks,
        }
    }

    #[test]
    fn a_chain_forwards_to_the_value_and_the_entry_param() {
        // b0(x): c; br b1(c, x) — b1(p, q): br b2(p, q) — b2(r, s): return
        let f = func(vec![
            blk(1, 1, br(1, &[1, 0])),
            blk(2, 0, br(2, &[0, 1])),
            blk(2, 0, Terminator::Return(Vec::new())),
        ]);
        let w = f.forwards();
        assert_eq!(w.source(0, 0), None, "an entry param is its own");
        assert_eq!(w.source(1, 0), Some((0, 1)));
        assert_eq!(w.source(1, 1), Some((0, 0)));
        assert_eq!(w.source(2, 0), Some((0, 1)));
        assert_eq!(w.source(2, 1), Some((0, 0)));
        assert_eq!(w.source(1, 2), None, "a param the block does not have");
        assert_eq!(w.source(3, 0), None, "a block the function does not have");
    }

    #[test]
    fn a_function_of_phis_forwards_nothing() {
        // A raised function's params are phis (#2586): each meets two values, so the tally alone
        // settles the function, every param its own.
        // b0(x): c; br_if x b1(c) b1(x)
        // b1(p): d; br_if p b1(d) b2()
        // b2(): return
        let f = func(vec![
            blk(1, 1, br_if(0, (1, &[1]), (1, &[0]))),
            blk(1, 1, br_if(0, (1, &[1]), (2, &[]))),
            blk(0, 0, Terminator::Return(Vec::new())),
        ]);
        assert_eq!(f.forwards().source(1, 0), None, "a phi of two values");
    }

    #[test]
    fn a_cycle_whose_params_each_meet_two_arguments_is_its_own() {
        // The tally's blind spot (#2586): b1 and b2 each enter the other and are each entered
        // from b0 with the same value, so both always hold `c`, yet each meets two arguments as
        // they stand. Every param its own is still correct, and `raise` leaves no such cycle.
        // b0(x): c; br_if x b1(c) b2(c)
        // b1(p): br b2(p)
        // b2(q): br_if q b1(q) b3()
        let f = func(vec![
            blk(1, 1, br_if(0, (1, &[1]), (2, &[1]))),
            blk(1, 0, br(2, &[0])),
            blk(1, 0, br_if(0, (1, &[0]), (3, &[]))),
            blk(0, 0, Terminator::Return(Vec::new())),
        ]);
        let w = f.forwards();
        assert_eq!(w.source(1, 0), None);
        assert_eq!(w.source(2, 0), None);
    }

    #[test]
    fn a_loop_forwards_its_invariant_and_keeps_its_counter() {
        // b0(x): c; br b1(c, x)
        // b1(inv, n): br_if n b2(inv, n) b3(inv)
        // b2(inv, n): m; br b1(inv, m)
        // b3(inv): return inv
        let f = func(vec![
            blk(1, 1, br(1, &[1, 0])),
            blk(2, 0, br_if(1, (2, &[0, 1]), (3, &[0]))),
            blk(2, 1, br(1, &[0, 2])),
            blk(1, 0, Terminator::Return(vec![0])),
        ]);
        let w = f.forwards();
        assert_eq!(w.source(1, 0), Some((0, 1)));
        assert_eq!(w.source(1, 1), None, "the counter is a phi");
        assert_eq!(w.source(2, 0), Some((0, 1)));
        assert_eq!(w.source(2, 1), Some((1, 1)), "the counter forwards the phi");
        assert_eq!(w.source(3, 0), Some((0, 1)));
    }

    #[test]
    fn a_join_of_two_values_is_its_own_and_is_forwarded_on() {
        // b0(x): c1 c2; br_if x b1(c1) b2(c2) — b1(a): br b3(a) — b2(b): br b3(b)
        // b3(m): br b4(m) — b4(k): return k
        let f = func(vec![
            blk(1, 2, br_if(0, (1, &[1]), (2, &[2]))),
            blk(1, 0, br(3, &[0])),
            blk(1, 0, br(3, &[0])),
            blk(1, 0, br(4, &[0])),
            blk(1, 0, Terminator::Return(vec![0])),
        ]);
        let w = f.forwards();
        assert_eq!(w.source(1, 0), Some((0, 1)));
        assert_eq!(w.source(2, 0), Some((0, 2)));
        assert_eq!(w.source(3, 0), None);
        assert_eq!(w.source(4, 0), Some((3, 0)));
    }

    #[test]
    fn edges_from_unreachable_blocks_do_not_count() {
        // b0(x): br b1(x) — b1(y): return y — b2(z) (unreachable): c; br b1(c)
        let f = func(vec![
            blk(1, 0, br(1, &[0])),
            blk(1, 0, Terminator::Return(vec![0])),
            blk(1, 1, br(1, &[1])),
        ]);
        let w = f.forwards();
        assert_eq!(w.source(1, 0), Some((0, 0)));
        assert_eq!(
            w.source(2, 0),
            None,
            "a param of an unreachable block is its own"
        );
    }

    #[test]
    fn self_loops_and_cycles_of_params_forward_what_enters_them() {
        // b0(x): br b1(x)
        // b1(p): br_if p b1(p) b2(p) — b2(q): br_if q b1(q) b3(q) — b3(r): return r
        let f = func(vec![
            blk(1, 0, br(1, &[0])),
            blk(1, 0, br_if(0, (1, &[0]), (2, &[0]))),
            blk(1, 0, br_if(0, (1, &[0]), (3, &[0]))),
            blk(1, 0, Terminator::Return(vec![0])),
        ]);
        let w = f.forwards();
        for b in 1..4 {
            assert_eq!(w.source(b, 0), Some((0, 0)), "block {b}");
        }
    }

    #[test]
    fn a_branch_back_to_the_entry_keeps_its_params() {
        // b0(x): c; br_if x b0(c) b1(x) — b1(y): return y
        let f = func(vec![
            blk(1, 1, br_if(0, (0, &[1]), (1, &[0]))),
            blk(1, 0, Terminator::Return(vec![0])),
        ]);
        let w = f.forwards();
        assert_eq!(w.source(0, 0), None);
        assert_eq!(w.source(1, 0), Some((0, 0)));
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
    /// random blocks with random arguments from its own values, or a return.
    fn random_func(r: &mut Rng) -> Func {
        let n = 2 + r.below(10);
        let params: Vec<usize> = (0..n)
            .map(|b| if b == 0 { 1 } else { r.below(5) })
            .collect();
        let blocks = (0..n)
            .map(|b| {
                let consts = r.below(3);
                let locals = params[b] + consts;
                let args = |r: &mut Rng, t: usize| -> Vec<ValIdx> {
                    (0..params[t])
                        .map(|_| {
                            if locals == 0 {
                                0
                            } else {
                                r.below(locals) as ValIdx
                            }
                        })
                        .collect()
                };
                // A block with no values has nothing to pass or test: it returns.
                let term = match (locals, r.below(4)) {
                    (0, _) | (_, 0) => Terminator::Return(Vec::new()),
                    (_, 1) => {
                        let t = r.below(n);
                        let a = args(r, t);
                        Terminator::Br {
                            target: t as BlockIdx,
                            args: a,
                        }
                    }
                    _ => {
                        let (t, e) = (r.below(n), r.below(n));
                        let (ta, ea) = (args(r, t), args(r, e));
                        Terminator::BrIf {
                            cond: 0,
                            then_blk: t as BlockIdx,
                            then_args: ta,
                            else_blk: e as BlockIdx,
                            else_args: ea,
                        }
                    }
                };
                // A target with params needs a block that has values to pass.
                let term = match &term {
                    Terminator::Br { target, .. }
                        if locals == 0 && params[*target as usize] > 0 =>
                    {
                        Terminator::Return(Vec::new())
                    }
                    _ => term,
                };
                blk(params[b], consts, term)
            })
            .collect();
        func(blocks)
    }

    /// Each block's dominators among the reachable blocks (the iterative definition).
    fn dominators(f: &Func) -> Vec<Option<Vec<bool>>> {
        let n = f.blocks.len();
        let mut reach = vec![false; n];
        let mut stack = vec![0];
        reach[0] = true;
        while let Some(b) = stack.pop() {
            for (t, _) in f.blocks[b].term.edges() {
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
                    if reach[u] && blk.term.edges().iter().any(|&(t, _)| t as usize == b) {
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
            let w = f.forwards();
            let dom = dominators(&f);
            for (b, blk) in f.blocks.iter().enumerate() {
                for i in 0..blk.params.len() {
                    let Some((sb, si)) = w.source(b, i) else {
                        continue;
                    };
                    let (sb, si) = (sb as usize, si as usize);
                    forwarded += 1;
                    assert!(dom[b].as_ref().is_some_and(|d| d[sb]), "{f:?}: ({b}, {i})");
                    assert!(sb != b, "{f:?}: ({b}, {i}) forwards its own block's value");
                    let own = si >= f.blocks[sb].params.len() || w.source(sb, si).is_none();
                    assert!(own, "{f:?}: ({b}, {i}) forwards a param that forwards");
                }
            }
            // Walk random paths: every value an instruction defines is fresh each time it runs, a
            // param takes its argument's value, and a forwarded param must hold its value's
            // latest definition whenever its block is entered.
            let mut next = 0u64;
            for _ in 0..8 {
                let mut cur: Vec<Vec<Option<u64>>> = f
                    .blocks
                    .iter()
                    .map(|b| vec![None; b.params.len() + b.insts.len()])
                    .collect();
                let (mut b, mut incoming) = (0usize, vec![Some(u64::MAX)]);
                for _ in 0..64 {
                    let blk = &f.blocks[b];
                    for (i, v) in incoming.iter().enumerate() {
                        cur[b][i] = *v;
                    }
                    for i in 0..blk.params.len() {
                        if let Some((sb, si)) = w.source(b, i) {
                            checked += 1;
                            assert_eq!(
                                cur[b][i], cur[sb as usize][si as usize],
                                "{f:?}: ({b}, {i})"
                            );
                        }
                    }
                    for k in 0..blk.insts.len() {
                        next += 1;
                        cur[b][blk.params.len() + k] = Some(next);
                    }
                    let edges = blk.term.edges();
                    if edges.is_empty() {
                        break;
                    }
                    let (t, args) = edges[r.below(edges.len())];
                    incoming = args.iter().map(|a| cur[b][*a as usize]).collect();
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
