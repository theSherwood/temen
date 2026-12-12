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
use alloc::format;
use alloc::string::{String, ToString};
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
/// | Instantiator | 5, 6 | `child_offer`, `grant` | child, export or handle | handle or `-errno` |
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
        (cap_id::INSTANTIATOR, 5 | 6) => Some((&[I32, I64], &[I32])),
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

/// The **durable (freeze/thaw) ABI layout** (DURABILITY.md §12) — the byte offsets and state-word
/// values the transform emits and every backend (temen-durable, temen-interp, temen-jit) plus the durable
/// runtime must agree on. Hoisted here (temen-ir is the common dependency of all three) so the layout
/// has **one definition** instead of three hand-synced copies gated by a partial pin test (#915).
pub mod durable_abi {
    /// Byte length of the in-region shadow-SP word (before the per-context thaw state word).
    pub const SHADOW_SP_WORD_LEN: u64 = 8;
    /// §12.8 concurrent-thaw: byte offset of a context's **per-context thaw state** word
    /// (`REWINDING`/`NORMAL`) within its region — just past the [`SHADOW_SP_WORD_LEN`]-byte in-region
    /// SP word. Each frozen vCPU rewinds against its own word, so thaw can run them as concurrent
    /// threads; the stop-the-world freeze state stays in the arena's one freeze word
    /// ([`ShadowArena::freeze_word`]).
    pub const STATE_IN_REGION_OFF: u64 = SHADOW_SP_WORD_LEN;
    /// #1672: byte offset of a context's `i32` **re-issue** word within its region, just past the thaw
    /// word. The runtime sets it to `1` when it abandons a host call that would have parked while a
    /// freeze is landing: the call took no effect, so the thaw must re-issue it rather than reload a
    /// result. The call's unwind spills the word into its shadow frame and clears it.
    pub const REISSUE_IN_REGION_OFF: u64 = STATE_IN_REGION_OFF + 4;
    /// #2518: the arena's own control words, in context 0's region header past that context's words
    /// (see [`ShadowArena::freeze_word`] and its siblings, which are how every engine reaches them).
    const FREEZE_IN_REGION_OFF: u64 = REISSUE_IN_REGION_OFF + 4;
    const QUIESCE_IN_REGION_OFF: u64 = FREEZE_IN_REGION_OFF + 4;
    const FIBER_ARM_IN_REGION_OFF: u64 = FREEZE_IN_REGION_OFF + 8;
    const BACKEDGE_ARM_IN_REGION_OFF: u64 = FIBER_ARM_IN_REGION_OFF + 8;
    /// §12.8: bytes reserved at a context region's base before its shadow frames: the SP word, the
    /// thaw state word at [`STATE_IN_REGION_OFF`], the re-issue word at [`REISSUE_IN_REGION_OFF`], and
    /// the arena's control words (#2518). Context 0's region holds those; every other context's
    /// leaves the bytes unused, so that every region's frames start at the same offset.
    pub const REGION_HEADER_LEN: u64 = 48;
    const _: () = assert!(BACKEDGE_ARM_IN_REGION_OFF + 8 <= REGION_HEADER_LEN);
    /// The shadow-region stride an arena declares unless it names its own
    /// ([`ShadowArena::stride`]): 4 KiB. A deep call chain needs a wider one (#1872).
    pub const DEFAULT_SHADOW_STRIDE: u64 = 1 << 12;
    /// The most shadow contexts a declared arena may hold (`(end - base) / stride`): one
    /// machine word of allocator occupancy bits, and far above any fiber count a test makes. The
    /// verifier holds a declared arena to it; a producer that *places* an arena (the LLVM on-ramp's
    /// `--shadow-arena`, #1534) sizes against the same number rather than a copy of it.
    pub const MAX_SHADOW_CONTEXTS: usize = 64;
    /// Freeze/thaw **state-word values** ([`ShadowArena::freeze_word`] / [`STATE_IN_REGION_OFF`]).
    pub const STATE_NORMAL: i32 = 0;
    /// A stop-the-world freeze is in progress (unwinding shadow frames).
    pub const STATE_UNWINDING: i32 = 1;
    /// A thaw is in progress (rewinding into shadow frames).
    pub const STATE_REWINDING: i32 = 2;
    /// The run is armed to begin a freeze once a countdown / quiesce trigger fires.
    pub const STATE_ARMED: i32 = 3;

    /// The status a `memory.wait` returns when a **freeze**, not the wait's own event, ended it
    /// (#1769). Distinct from every status a guest can observe (`0` woken, `1` not-equal, `2` timed
    /// out), and never observed itself: the wait's trailing poll unwinds first. The durable
    /// transform spills the status, and its thaw re-issues only a wait that ended so; any other
    /// status completed before the cut and is delivered as it was.
    pub const WAIT_FROZEN: i32 = -1;

    /// The status a `cont.resume` returns when its fiber **unwound for a freeze** rather than
    /// suspending or returning (#1835). Like [`WAIT_FROZEN`] it is never observed: the resume's
    /// trailing poll unwinds first. The durable transform spills a resume's `(status, value)`; its
    /// thaw reloads them when the fiber returned (1), whose slot is free, and re-issues the resume
    /// otherwise, so a suspended or frozen fiber rewinds.
    pub const FIBER_FROZEN: i32 = -1;

    /// `svc.wait([timeout_ns])` op index on [`CAP_SELF_TYPE_ID`] (§13.4, `#3263`) — the service
    /// op that quiesce-freeze arming ([`ShadowArena::quiesce_flag`]) keys on (`timeout_ns = 0` is
    /// the non-blocking poll form).
    pub const SVC_WAIT_OP: u32 = crate::self_op::SVC_WAIT;

    /// Whether a host call `(type_id, op)` is a **serve op** (`svc.wait`): the one host call the
    /// durable transform re-issues unconditionally on thaw (§13.4 slice 4b) rather than modelling
    /// as a leaf whose result reloads.
    pub const fn is_serve_op(type_id: u32, op: u32) -> bool {
        type_id == crate::CAP_SELF_TYPE_ID && op == SVC_WAIT_OP
    }

    /// The **shadow arena**: the window byte range `[base, end)` holding every word a durable domain's
    /// runtime keeps in its window — its per-context shadow regions (context `i` owns
    /// `[base + i*stride, +stride)`) and, in context 0's region header, the arena's control words: the
    /// freeze word every poll reads, the quiesce flag and the two arm countdowns (#2518). Its
    /// *placement* is the module's, not the substrate's — the instrumented IR addresses the regions
    /// through `durable.shadow_base` and the freeze word at the constant the transform reads off the
    /// declaration (INVARIANTS.md #16). So is the region size ([`Self::stride`], #1872); the layout of a
    /// region header ([`REGION_HEADER_LEN`]) stays ABI.
    ///
    /// **One definition of placement.** Every consumer — the transform's polls, overflow guard and
    /// window seed, both interpreter tiers, the Cranelift runtime, the snapshot codec — computes a
    /// word or a region through these methods, replacing the hand-synced copies that used to have to
    /// "MUST match" each other.
    #[repr(C)]
    #[derive(Clone, Copy, PartialEq, Eq, Debug)]
    pub struct ShadowArena {
        /// First byte of the arena (context 0's region base). 8-aligned, and clear of the NULL guard
        /// of a window large enough to hold one (the verifier's rule).
        pub base: u64,
        /// One past the last byte.
        pub end: u64,
        /// Bytes per context region, a power of two `>=` [`DEFAULT_SHADOW_STRIDE`]. A context's
        /// unwound call chain must fit its region: a push past it traps the freeze.
        pub stride: u64,
    }

    impl ShadowArena {
        /// An arena of [`DEFAULT_SHADOW_STRIDE`] regions.
        pub const fn new(base: u64, end: u64) -> Self {
            ShadowArena {
                base,
                end,
                stride: DEFAULT_SHADOW_STRIDE,
            }
        }

        /// Bytes in the arena (mirrors [`Memory::size`]).
        pub const fn size(self) -> u64 {
            self.end - self.base
        }

        /// The shadow-region base (window offset) of context `ctx` (root = 0; a fiber in registry
        /// slot `s` is context `s + 1`).
        pub const fn region_base(self, ctx: usize) -> u64 {
            self.base + ctx as u64 * self.stride
        }

        /// Whether context `ctx`'s whole region lies inside the arena — the capacity bound a fiber
        /// or vCPU allocator checks before handing the context out.
        pub const fn region_fits(self, ctx: usize) -> bool {
            self.region_base(ctx) + self.stride <= self.end
        }

        /// The empty shadow-SP / frame base of context `ctx`: just past its in-region SP + thaw
        /// words. Frames grow upward from here.
        pub const fn frame_base(self, ctx: usize) -> u64 {
            self.region_base(ctx) + REGION_HEADER_LEN
        }

        /// Window offset of context `ctx`'s per-context **thaw** state word.
        pub const fn thaw_state_off(self, ctx: usize) -> u64 {
            self.region_base(ctx) + STATE_IN_REGION_OFF
        }

        /// Window offset of the **reply slot** of context `ctx`'s deepest frozen frame — where a
        /// host **injects** the reply a thaw resumes with, in place of what the call returned
        /// (FORK.md §3: fork is reply-injection, never re-issue; #1768).
        ///
        /// An unwind pushes the innermost frame first, so the deepest frame sits at the empty
        /// frame base; and a **leaf** frame (a capability call's) lays its call's results out
        /// first, in declaration order, each naturally aligned — the transform's one leaf layout.
        /// So result 0 is here. Meaningful only for a context frozen at a leaf.
        pub const fn leaf_reply(self, ctx: usize) -> u64 {
            self.frame_base(ctx)
        }

        /// A module that declared **no** arena: zero regions, so no context ([`Self::region_fits`] is
        /// false for every one) and no control words ([`Self::freeze_word`] is `None`). Nothing in such a
        /// module polls a freeze, so nothing can freeze it mid-run, and no engine reads or writes its
        /// window for one (#2518). The transform refuses to instrument it rather than default a
        /// placement (INVARIANTS.md #16).
        pub const EMPTY: ShadowArena = ShadowArena::new(0, 0);

        /// How many whole regions the arena holds (context indices `0..contexts()`).
        pub const fn contexts(self) -> usize {
            (self.size() / self.stride) as usize
        }

        /// The highest context index an allocator may hand out — the top of the spawned-vCPU
        /// pool, which grows down from here while fibers grow up from 1. `contexts() - 1`, so
        /// every index up to it fits ([`Self::region_fits`]); 0 (root only) for [`Self::EMPTY`].
        pub const fn ctx_ceiling(self) -> usize {
            self.contexts().saturating_sub(1)
        }

        /// #2518 — window offset of the arena's `i32` **freeze** word (`NORMAL`/`UNWINDING`/`ARMED`):
        /// the stop-the-world broadcast every poll reads and a freeze request rings. A thaw's
        /// `REWINDING` is per-context ([`Self::thaw_state_off`]). `None` for an arena with no regions
        /// ([`Self::EMPTY`]): such a module has no control words, so nothing may read or write one.
        pub const fn freeze_word(self) -> Option<u64> {
            self.control_word(FREEZE_IN_REGION_OFF)
        }

        /// The `i8` **freeze-on-quiesce** flag: non-zero arms the runtime to freeze when the run would
        /// otherwise block only on scheduler-owned parks (an idle server no countdown can reach).
        /// `None` as for [`Self::freeze_word`].
        pub const fn quiesce_flag(self) -> Option<u64> {
            self.control_word(QUIESCE_IN_REGION_OFF)
        }

        /// The `i64` **fiber-safepoint arm countdown**: safepoints (`cont.resume`/`suspend`) still to
        /// pass before an `ARMED` run promotes to `UNWINDING`. Inert unless armed, so an unarmed run is
        /// byte-identical. `None` as for [`Self::freeze_word`].
        pub const fn fiber_countdown(self) -> Option<u64> {
            self.control_word(FIBER_ARM_IN_REGION_OFF)
        }

        /// The `i64` **back-edge arm countdown**: loop back-edges still to pass before an `ARMED` run
        /// promotes to `UNWINDING` (the Phase-4 Slice A back-edge-poll trigger, separate from
        /// [`Self::fiber_countdown`]). `None` as for [`Self::freeze_word`].
        pub const fn backedge_countdown(self) -> Option<u64> {
            self.control_word(BACKEDGE_ARM_IN_REGION_OFF)
        }

        /// The control word at `off` in context 0's region header, when the arena has a context 0.
        const fn control_word(self, off: u64) -> Option<u64> {
            if self.region_fits(0) {
                Some(self.region_base(0) + off)
            } else {
                None
            }
        }

        /// #2426 — whether a page op over the host pages `first..=last` (of `page` bytes) would
        /// change the protection of a page of the arena, which holds every word a durable run's host
        /// reads and writes outside the guest's guarded code (a freeze request rings the freeze word,
        /// and a freeze flattens each parked fiber into its region). A page the guest made read-only or
        /// inaccessible there would fault in the host, so every engine refuses such an op, as it
        /// refuses the NULL guard. A module that declared no arena is not freezable, and fences nothing.
        pub fn fences(self, first: u64, last: u64, page: u64) -> bool {
            self.size() > 0 && self.base / page <= last && first <= (self.end - 1) / page
        }
    }

    /// The **shadow contexts** a durable domain's spawned vCPUs hold (bit `c` set ⇒ context `c`), and
    /// the one rule every engine hands contexts out by (#2878; INVARIANTS.md #15). The root is
    /// context 0. Fibers grow **up** from context 1 (registry slot `s` is context `s + 1`); a spawned
    /// vCPU takes the **highest free** context above every fiber slot, so the two pools only meet when
    /// the arena is full. Nothing is handed out past the arena or into the other pool: a refusal is a
    /// clean `FiberFault` / `ThreadFault`, never a region another context owns or one outside the
    /// arena (the host writes a context's words with raw stores). A freed context is reused, so the
    /// bound is *peak concurrent* vCPUs, not the lifetime total.
    #[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
    pub struct ShadowContexts(u64);

    impl ShadowContexts {
        /// The highest context the vCPU pool may use: the arena's ceiling, held to the 64 bits of the
        /// mask (the verifier already holds a declared arena to [`MAX_SHADOW_CONTEXTS`]).
        fn ceiling(arena: ShadowArena) -> usize {
            arena.ctx_ceiling().min(MAX_SHADOW_CONTEXTS - 1)
        }

        /// The bits a vCPU may hold: contexts `1..=ceiling`.
        fn pool(arena: ShadowArena) -> u64 {
            let top = Self::ceiling(arena);
            if top == 0 {
                0
            } else {
                (u64::MAX >> (63 - top)) & !1
            }
        }

        /// Reserve the highest free context above `fiber_slots` fiber slots (they hold contexts
        /// `1..=fiber_slots`, live or freed). `None` when the vCPU pool growing down would meet them.
        pub fn reserve(&mut self, arena: ShadowArena, fiber_slots: usize) -> Option<usize> {
            let mut c = Self::ceiling(arena);
            while c > fiber_slots {
                if self.0 & (1 << c) == 0 {
                    self.0 |= 1 << c;
                    return Some(c);
                }
                c -= 1;
            }
            None
        }

        /// Free a vCPU's context when it genuinely finishes (a freeze-unwound vCPU keeps its region
        /// for the thaw). A no-op for the root and for a context no vCPU can hold.
        pub fn free(&mut self, ctx: usize) {
            if (1..64).contains(&ctx) {
                self.0 &= !(1 << ctx);
            }
        }

        /// Add the contexts a thaw re-establishes: the re-spawned vCPUs reclaim exactly the contexts
        /// they held at the freeze (with recycling, a sparse set). Bits outside the pool are ignored.
        pub fn seed(&mut self, arena: ShadowArena, mask: u64) {
            self.0 |= mask & Self::pool(arena);
        }

        /// #2878 — the context a thawed vCPU's restored shadow-SP `sp` lies in, when it is one a vCPU
        /// may hold ([`Self::pool`]): the checked inverse of [`ShadowArena::region_base`]. `None`
        /// below the arena, past the pool, or for an arena with no regions. A thaw residue is
        /// untrusted (DURABILITY.md §4), and the context names the region a runtime writes.
        ///
        /// An extent lies in `(region_base, region_base + stride]`: never at a region's base (its SP
        /// word sits there), and exactly at its end when the unwound chain fills the region, which
        /// the transform's push check (`newsp > region_end` traps) admits. So the inverse floors
        /// `sp - 1`, not `sp` (#3034).
        pub fn vcpu_of_sp(arena: ShadowArena, sp: u64) -> Option<usize> {
            let off = sp.checked_sub(arena.base)?.checked_sub(1)?;
            let ctx = usize::try_from(off.checked_div(arena.stride)?).ok()?;
            (1..=Self::ceiling(arena)).contains(&ctx).then_some(ctx)
        }

        /// Whether a durable fiber in registry slot `slot` may take its context `slot + 1`: the
        /// region lies inside the arena and below every live vCPU's.
        pub fn fiber_fits(self, arena: ShadowArena, slot: usize) -> bool {
            let ctx = slot.saturating_add(1);
            ctx <= Self::ceiling(arena) && (self.0.trailing_zeros() as usize) > ctx
        }
    }
}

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
    /// **Durable-runtime-internal** (DURABILITY.md §12.8, Phase 4 Slice A.5): read the **current
    /// durable context's shadow region base** — a window byte offset. Emitted only by the durable
    /// transform (`temen-durable`) to address that context's *own* per-context shadow-SP word, so
    /// concurrent vCPUs each spill against their own region with no shared word. Like
    /// [`Inst::VcpuTlsGet`] it is a per-OS-thread runtime register read (no window/trap context, cannot
    /// fault), but **runtime-private**: the runtime seeds it per dispatch / per child and there is no
    /// guest write op, so a guest cannot clobber it (unlike the guest-overwritable `vcpu.tls`). Result
    /// is `i64`.
    DurableShadowBase,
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
const _: () = assert!(core::mem::size_of::<Inst>() == 24);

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
            | Inst::DurableShadowBase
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

            // ---- Ambient runtime-state intrinsics (`vcpu.tls`, durable shadow base). Authority-neutral
            // and read-only over guest memory, but they touch mutable runtime state (the per-vCPU TLS
            // word), so they carry `side_effect` — never CSE'd across a clobber, never removed. The
            // `self.count`/`get`/`resolve`/`label`/`attest` reflection ops are now `call.cap
            // CAP_SELF` and take the generic `CapCall` effects. ----
            Inst::VcpuTlsGet | Inst::VcpuTlsSet { .. } | Inst::DurableShadowBase => {
                fx(false, false, false, true)
            }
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

    /// How many values this instruction appends at the next block-local indices.
    ///
    /// Most instructions append exactly one; `Store` appends none; a `Call` appends
    /// its callee's result count, so it needs the per-function result arities
    /// (indexed by [`FuncIdx`]) to answer; the call variants name their signature by a
    /// `types` index (FuncType interning, #922), so `types` is needed to resolve the arity.
    pub fn result_count(&self, fn_results: &[usize], types: &[TypeEntry]) -> usize {
        // Resolve the result arity of an interned signature (a `types` index naming a
        // `TypeEntry::Func`). A malformed index/kind reports 0 — the verifier is what
        // rejects it; this stays total (used to trace SSA slot layout, `gc.roots` masks).
        let sig_results = |t: u32| match types.get(t as usize) {
            Some(TypeEntry::Func(ft)) => ft.results.len(),
            _ => 0,
        };
        match self {
            Inst::Store { .. }
            | Inst::MemCopy { .. }
            | Inst::MemMove { .. }
            | Inst::MemFill { .. }
            | Inst::AtomicStore { .. }
            | Inst::AtomicFence { .. }
            | Inst::VcpuTlsSet { .. }
            | Inst::LongJmp { .. }
            | Inst::V128Store { .. } => 0,
            // `vcpu.tls.get` appends one `i64`; `durable.shadow_base` likewise (a window byte offset).
            Inst::VcpuTlsGet | Inst::DurableShadowBase => 1,
            // The multi-result non-call ops, each `(status, value)`: `cont.resume` (in both its
            // blocking and non-blocking forms) and `thread.join`.
            Inst::ContResume { .. } | Inst::ThreadJoin { .. } => 2,
            // `self.type_id`/`covers` append one `i32`. (The `self.count`/`get`/`resolve`/
            // `label`/`attest` reflection ops are now `call.cap CAP_SELF` — counted by their `sig`.)
            Inst::CapSelfTypeId { .. } | Inst::CapSelfCovers { .. } | Inst::ExportHandle { .. } => {
                1
            }
            Inst::Call { func, .. } => fn_results.get(*func as usize).copied().unwrap_or(0),
            Inst::CallIndirect(c) => sig_results(c.ty),
            Inst::CapCall(c) => sig_results(c.sig),
            Inst::CallImport(c) => sig_results(c.sig),
            Inst::CallImportDyn(c) => sig_results(c.sig),
            Inst::CallSym(c) => sig_results(c.sig),
            _ => 1,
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
    /// The durable **shadow arena** (`durable_abi::ShadowArena`): where a freeze/thaw run keeps
    /// its per-context shadow regions inside this window. Declared by the module — placement is
    /// the guest's (INVARIANTS.md #16) — and verified (`temen-verify`): above the always-live
    /// control words, 8-aligned, at least one region, inside the window, overlapping no data
    /// segment. `None` means the module is **not freezable**: the durable transform fails closed.
    pub shadow: Option<durable_abi::ShadowArena>,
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

/// Operations that can suspend a frame to the host or another stack (`DURABILITY.md`). Shared by
/// `temen-durable` and [`module_is_durable`] (INVARIANTS.md #15).
pub fn is_suspendable_op(x: &Inst) -> bool {
    matches!(
        x,
        Inst::CapCall(_)
            | Inst::CallImport(_)
            | Inst::CallImportDyn(_)
            | Inst::CallSym(_)
            | Inst::ContResume { .. }
            | Inst::Suspend { .. }
            | Inst::ThreadJoin { .. }
            | Inst::MemoryWait { .. }
    )
}

/// True if `m` is a freezable/durable module: it declares a shadow arena (`Memory::shadow`), and
/// either carries durable instrumentation (`Inst::DurableShadowBase`) or contains no suspendable
/// operations at all (`temen_durable::transform_module` returns pure leaf modules unchanged because
/// they can never suspend).
pub fn module_is_durable(m: &Module) -> bool {
    if m.memory.as_ref().and_then(|mem| mem.shadow).is_none() {
        return false;
    }
    let mut has_shadow_base = false;
    let mut has_suspendable = false;
    for f in &m.funcs {
        for b in &f.blocks {
            for inst in &b.insts {
                if matches!(inst, Inst::DurableShadowBase) {
                    has_shadow_base = true;
                } else if is_suspendable_op(inst) {
                    has_suspendable = true;
                }
            }
        }
    }
    has_shadow_base || !has_suspendable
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
    image.funcs[0] = Func {
        params: ef.params.clone(),
        results: ef.results.clone(),
        blocks: vec![Block {
            parent: 0,
            captures: vec![],
            params: ef.params.clone(),
            insts: vec![Inst::Call {
                func: entry,
                args: (0..n).collect(),
            }],
            term: Terminator::Return((n..n + ef.results.len() as ValIdx).collect()),
        }],
    };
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
    let in_code = m.funcs.iter().flat_map(|func| &func.blocks).any(|b| {
        b.insts.iter().any(|i| {
            matches!(
                i,
                Inst::Call { func, .. } | Inst::RefFunc { func } | Inst::ThreadSpawn { func, .. }
                    if *func == f
            )
        }) || matches!(&b.term, Terminator::ReturnCall { func, .. } if *func == f)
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

    // Globals/data live at/above STACK_PAGE; the data stack starts page-aligned above the highest
    // segment. The window must cover it plus the data-stack reserve — grow the declared memory to
    // fit (never shrink); beyond the mapped window is the faulting guard region (§5).
    let entry_sp = powerbox_entry_sp(&module);
    let top = entry_sp + POWERBOX_STACK_RESERVE;
    let need_log2 = (64 - (top - 1).leading_zeros()) as u8;
    let size_log2 = module
        .memory
        .map_or(need_log2, |m| m.size_log2.max(need_log2));
    module.memory = Some(Memory {
        size_log2,
        shadow: None,
    });
    // The guest heap (when the program allocates) begins at the window's mapped boundary and grows
    // up into the reserved tail via `Memory.map`.
    let heap_base = seed_heap.then(|| 1u64 << size_log2);

    // Every existing funcidx (code, exports, impl-export ops, debug info) shifts up by one — the
    // prepended `_start` becomes function 0.
    offset_func_indices(&mut module, 1);
    let mut insts: Vec<Inst> = Vec::new();
    // A child `_start`'s one param (the ignored starter capability) is value 0.
    let params = if child {
        vec![ValType::I64]
    } else {
        Vec::new()
    };
    let mut next: ValIdx = params.len() as ValIdx;
    if let Some(hb) = heap_base {
        // #1094: the heap bump words live in the guard's scratch page at `guard + BRK`/`TOP`
        // (the whole page-0 scratch relocated up one NULL guard, as temen-leng/-dap/-llvm read it),
        // so seed them there — a raw `[32, 40]` store would fault in the unmapped `[0, guard)`.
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
    // A paramless entry establishes its own `sp` (it is a frontend `_start`), so don't materialize
    // one — an unused const would be dead weight in the bootstrap and `next` must stay in step with
    // the values actually pushed, since the call's result is read back as `next`.
    let args = if entry_takes_sp {
        insts.push(Inst::ConstI64(entry_sp as i64));
        let sp = next;
        next += 1;
        vec![sp]
    } else {
        Vec::new()
    };
    insts.push(Inst::Call {
        func: entry + 1,
        args: args.into(),
    });
    // The entry's single result (if any) is value `next`, appended by the call. A child returns it
    // as the i64 status `join` reads: widened from i32, or 0 for an entry with none.
    let (results, term) = match (child, results.as_slice()) {
        (false, []) => (results, Terminator::Return(vec![])),
        (false, _) | (true, [ValType::I64]) => (results, Terminator::Return(vec![next])),
        (true, []) => {
            insts.push(Inst::ConstI64(0));
            (vec![ValType::I64], Terminator::Return(vec![next]))
        }
        (true, _) => {
            insts.push(Inst::Convert {
                op: ConvOp::ExtendI32U,
                a: next,
            });
            (vec![ValType::I64], Terminator::Return(vec![next + 1]))
        }
    };
    module.funcs.insert(
        0,
        Func {
            params: params.clone(),
            results,
            blocks: vec![Block {
                parent: 0,
                captures: vec![],
                params,
                insts,
                term,
            }],
        },
    );
    // Expose the bootstrap as a named export so an embedder reaches it by name (`call("_start")`),
    // not by a magic funcidx. The frontend's own entry export (e.g. "main") survives, shifted.
    module.exports.push(Export {
        name: "_start".to_string(),
        func: 0,
    });
    Ok(module)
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

/// A capability binding resolved from an import name at link time (§7 / DESIGN.md §22): the
/// concrete interface `type_id` and operation `op` a name bound to. Returned by the resolver
/// passed to [`resolve_imports_with`] (as [`Resolved::Cap`]).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct ResolvedCap {
    pub type_id: u32,
    pub op: u32,
}

/// The reference **powerbox ABI**: the standard `name → (type_id, op)` binding an import name
/// resolves to when a host binds a manifest module's slots (IMPORTS.md §2.1). One definition, shared
/// by every host that offers the §3e powerbox — the native runner, the browser cdylib and the
/// debugger used to keep hand-written twins of this table, and a divergence between them meant the
/// *same guest* bound different capabilities per host (#912; the class INVARIANTS #9 bans).
///
/// Names are the bare operation names (no `__vm_` prefix); the capability **handle** is chosen by
/// the host from what it actually granted ([`PowerboxHandles::bind`]), never by this policy — so two
/// names can share an interface and differ only by which handle their slots bind (`write`/`read` are
/// both `Stream`, bound to stdout vs stdin). This is the vocabulary the bundled toolchain agrees on;
/// a *different* host binds these (or entirely new) names to its own capabilities through the §7
/// late binding instead.
pub fn default_cap_resolver(name: &str) -> Option<ResolvedCap> {
    let (type_id, op): (u32, u32) = match name {
        // Stream — the *handle* (stdout/stdin/stderr) selects the endpoint. `write` and `stderr` are
        // both write (op 1); the binding uses the name to pick stdout vs the stderr handle.
        "write" => (cap_id::STREAM, 1),
        "read" => (cap_id::STREAM, 0),
        "stderr" => (cap_id::STREAM, 1),
        // The frontend's *raw*-stream builtins (`__vm_stream_write`/`__vm_stream_read` →
        // `call.sym "stream_write"/"stream_read"`, chibicc `codegen_ir.c`). Exact aliases of
        // `write`/`read`: same interface, same op, same stdout/stdin handle (`PowerboxHandles::bind`
        // keys off `(type_id, op)`), so they carry no authority those two don't already have. They
        // exist because a libc that *defines* fd-dispatching `write`/`read` shadows the fd-less
        // builtins of those names, and then needs a distinct spelling to reach stdout/stdin without
        // recursing into its own definition.
        "stream_write" => (cap_id::STREAM, 1),
        "stream_read" => (cap_id::STREAM, 0),
        // Exit (noreturn).
        "exit" => (cap_id::EXIT, 0),
        // Memory management (§3e/§4).
        "vm_map" => (cap_id::ADDRESS_SPACE, 0),
        "vm_unmap" => (cap_id::ADDRESS_SPACE, 1),
        "vm_protect" => (cap_id::ADDRESS_SPACE, 2),
        "vm_page_size" => (cap_id::ADDRESS_SPACE, 3),
        // AddressSpace / SharedRegion aliasing (§13/§14).
        "vm_region_create" => (cap_id::ADDRESS_SPACE, 4),
        "vm_region_map" => (cap_id::SHARED_REGION, 0),
        "vm_region_unmap" => (cap_id::SHARED_REGION, 1),
        "vm_region_page_size" => (cap_id::SHARED_REGION, 3),
        "vm_region_close" => (cap_id::SHARED_REGION, 4),
        // Guest-driven JIT (§22).
        "vm_jit_compile" => (cap_id::JIT, 0),
        "vm_jit_compile_linked" => (cap_id::JIT, 5),
        "vm_jit_invoke2" => (cap_id::JIT, 1),
        "vm_jit_release" => (cap_id::JIT, 2),
        "vm_jit_install" => (cap_id::JIT, 3),
        "vm_jit_uninstall" => (cap_id::JIT, 4),
        "vm_jit_unit_info" => (cap_id::JIT, 6),
        "vm_jit_compact" => (cap_id::JIT, 8),
        _ => return None,
    };
    Some(ResolvedCap { type_id, op })
}

/// The handles a host granted for the canonical powerbox, in [`POWERBOX_CAP_NAMES`] order. The five
/// of the §3e prefix are mandatory (`temen_interp::Host::grant_powerbox_prefix` grants exactly
/// those); `jit` and `stderr` are `None` for a host that does not grant them, and an import naming
/// one it did not grant is left **unbound** — fail-closed at dispatch, never silently bound to the
/// wrong endpoint.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct PowerboxHandles {
    pub stdout: i32,
    pub stdin: i32,
    pub exit: i32,
    pub memory: i32,
    pub addrspace: i32,
    pub jit: Option<i32>,
    pub stderr: Option<i32>,
}

impl PowerboxHandles {
    /// The §3e prefix alone (`[stdout, stdin, exit, memory, addrspace]`, the grant order of
    /// `POWERBOX_CAP_NAMES[..5]`), with no `jit`/`stderr`.
    pub fn prefix([stdout, stdin, exit, memory, addrspace]: [i32; 5]) -> PowerboxHandles {
        PowerboxHandles {
            stdout,
            stdin,
            exit,
            memory,
            addrspace,
            jit: None,
            stderr: None,
        }
    }

    /// Bind one manifest import: the capability `name` denotes **and** the handle this host granted
    /// for it. `None` ⇒ leave the slot unbound (a dispatch through it is a fail-closed `CapFault`):
    /// an unknown name, a dynamic-mode-only interface (`SharedRegion` is minted at runtime, never a
    /// manifest slot), or a capability this host chose not to grant.
    pub fn bind(&self, name: &str) -> Option<(ResolvedCap, i32)> {
        let cap = default_cap_resolver(name)?;
        // `write` and `stderr` are both `Stream` write (op 1), so op alone cannot break the tie —
        // only the name can.
        let handle = if name == "stderr" {
            self.stderr?
        } else {
            match (cap.type_id, cap.op) {
                (cap_id::STREAM, 1) => self.stdout,
                (cap_id::STREAM, _) => self.stdin,
                (cap_id::EXIT, _) => self.exit,
                // One kind post-§4 (op-keyed like Stream): the vm_map family (ops 0–3) binds the
                // whole-window grant; sub/region_create bind the sized one.
                (cap_id::ADDRESS_SPACE, 0..=3) => self.memory,
                (cap_id::ADDRESS_SPACE, _) => self.addrspace,
                (cap_id::JIT, _) => self.jit?,
                _ => return None,
            }
        };
        Some((cap, handle))
    }
}

/// What an import **name** binds to when [`resolve_imports_with`] lowers it — **link-time symbol
/// resolution** (IMPORTS.md §2.5: the linker legitimately produces new module bytes; the runtime
/// never rewrites — a manifest module's imports bind to slots at instantiation instead). The §7
/// capability case (`Cap`) is the host-ABI binding a guest loader's symbol table can deliver;
/// `Func` is the **compile-time (static) linking** case — the name resolved to a concrete
/// function index, so the call lowers to a direct [`Inst::Call`]. (A data-symbol binding —
/// lowering to a constant window offset — is a natural follow-up.)
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Resolved {
    /// A host capability: lower to a `call.cap` on the import's handle operand (§7).
    Cap(ResolvedCap),
    /// Another function in the **same** linked module (by index): lower to a direct `call`. The
    /// static-linking case — a symbol resolved to a function merged into this module at link time.
    Func(FuncIdx),
    /// A function reached through the shared `call.dyn` **table slot** (the *dynamic*-linking
    /// case): lower to `call.dyn <slot>`, so a separately-compiled unit can call a function it
    /// doesn't share an index space with (e.g. a plugin calling the host program it was loaded into).
    /// The import's handle operand must be a `ConstI32` placeholder — it is patched to `slot` and
    /// reused as the `call.dyn` index (a 1:1 rewrite, no value renumbering).
    Slot(u32),
}

impl From<ResolvedCap> for Resolved {
    fn from(c: ResolvedCap) -> Self {
        Resolved::Cap(c)
    }
}

/// Why [`resolve_imports_with`] failed (fail-closed: a missing/garbled import never silently
/// becomes a no-op or a wrong call).
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum ImportError {
    /// The resolver returned no binding for this import name.
    Unresolved(String),
    /// A `CallImport` referenced an import index past the module's [`Module::imports`].
    BadImportIndex(u32),
    /// A [`Resolved::Slot`] binding had a handle operand that is **not** a `ConstI32` placeholder
    /// (the frontend must emit one for these imports, since resolution patches it to the
    /// `call.dyn` slot index).
    SlotHandleNotConst,
}

/// The **link-time** §7 symbol-resolution pass (IMPORTS.md §2.5: this survives in the linker
/// only — [`link`], `compile_linked` — which legitimately produces new module bytes;
/// instantiation never rewrites). A name may bind to a host capability ([`Resolved::Cap`] →
/// `call.cap` on the placeholder's handle operand — per-call-site-handle *dynamic* dispatch),
/// another function in the linked module ([`Resolved::Func`] → a direct `call`), or a
/// `call.dyn` table slot ([`Resolved::Slot`]). `Func` is the compile-time (static)
/// linking step the in-window loader builds on. Each [`Inst::CallSym`] rewrites **1:1** (no
/// value renumbering) — a `Func` binding drops the unused handle operand. Fails closed on an
/// unresolved name, so a missing symbol surfaces at link, never as a silent miscompile. The
/// result is symbol-free (verifier/both backends accept it; the linked module is re-verified —
/// and a surviving `CallSym` is itself a verify error, so nothing unresolved slips through).
pub fn resolve_imports_with(
    module: &Module,
    mut resolve: impl FnMut(&str) -> Option<Resolved>,
) -> Result<Module, ImportError> {
    // Resolve each declared import once, up front (so a name binds consistently and a
    // missing one fails before any rewriting).
    let bound: Vec<Resolved> = module
        .imports
        .iter()
        .map(|imp| resolve(&imp.name).ok_or_else(|| ImportError::Unresolved(imp.name.clone())))
        .collect::<Result<_, _>>()?;
    let mut out = module.clone();
    let fn_results: Vec<usize> = out.funcs.iter().map(|f| f.results.len()).collect();
    // The call variants name their signature by a `types` index now (#922); snapshot the type
    // section so `result_count` can resolve arities while `out.funcs` is mutably borrowed below.
    let types = out.types.clone();
    for f in &mut out.funcs {
        for b in &mut f.blocks {
            // Map each value index to its defining instruction (block params and captures → `None`)
            // — a `Slot` import patches the `ConstI32` that defines its handle operand, so we may need
            // to reach a *different* instruction than the `CallSym` we're rewriting.
            let mut def_of: Vec<Option<usize>> = vec![None; b.inputs()];
            for (p, inst) in b.insts.iter().enumerate() {
                for _ in 0..inst.result_count(&fn_results, &types) {
                    def_of.push(Some(p));
                }
            }
            for i in 0..b.insts.len() {
                let (import, handle) = match &b.insts[i] {
                    Inst::CallSym(c) => (c.import, c.handle),
                    _ => continue,
                };
                let bind = *bound
                    .get(import as usize)
                    .ok_or(ImportError::BadImportIndex(import))?;
                // Pull the call's pieces out of the placeholder so we can rebuild it.
                let (sig, args) = match &mut b.insts[i] {
                    // `sig` is now an interned `types` index (Copy); the rewritten call reuses
                    // the same index for `CapCall.sig` / `CallIndirect.ty` (FuncType interning, #922).
                    Inst::CallSym(c) => (c.sig, core::mem::take(&mut c.args)),
                    _ => unreachable!(),
                };
                b.insts[i] = match bind {
                    Resolved::Cap(cap) => Inst::CapCall(Box::new(CapCall {
                        type_id: cap.type_id,
                        op: cap.op,
                        sig,
                        handle,
                        args,
                    })),
                    // Static-link a function symbol → a direct call (handle unused; sig re-checked).
                    Resolved::Func(func) => Inst::Call { func, args },
                    // Dynamic-link a function symbol → a `call.dyn` through the table slot: patch
                    // the handle's `ConstI32` placeholder to `slot` and reuse it as the index.
                    Resolved::Slot(slot) => {
                        patch_placeholder(&mut b.insts, &def_of, handle, slot as i32)?;
                        Inst::CallIndirect(Box::new(CallIndirect {
                            ty: sig,
                            idx: handle,
                            args,
                        }))
                    }
                };
            }
        }
    }
    out.imports.clear();
    Ok(out)
}

/// Patch the `ConstI32` placeholder defining value `handle` to `value` — the [`Resolved::Slot`]
/// rewrite. Fails closed if the operand's defining instruction is not a `ConstI32` in the same
/// block (a block param, or hoisted).
fn patch_placeholder(
    insts: &mut [Inst],
    def_of: &[Option<usize>],
    handle: u32,
    value: i32,
) -> Result<(), ImportError> {
    let def = def_of
        .get(handle as usize)
        .copied()
        .flatten()
        .ok_or(ImportError::SlotHandleNotConst)?;
    match &mut insts[def] {
        Inst::ConstI32(c) => {
            *c = value;
            Ok(())
        }
        _ => Err(ImportError::SlotHandleNotConst),
    }
}

/// One unit to statically link: a module plus the symbols it **exports**. Function symbols
/// (`exports`) and the unit's named `Module::imports` (`call.sym`) resolve against the other units
/// by [`link`]; `data_exports` name window offsets within the unit's (un-relocated) data, which the
/// unit's [`Inst::DataSym`] / `data.ptr` references bind to. A unit's own data addresses ride in the
/// instruction stream ([`Inst::DataSelf`] / [`Inst::DataSym`]) and in `data.ptr` slots, not in a
/// side table — the linker rewrites them in place once it has placed the unit's data.
#[derive(Clone, Debug, Default)]
pub struct LinkUnit {
    pub module: Module,
    /// Function symbols this unit provides: `name → local function index`.
    pub exports: Vec<(String, FuncIdx)>,
    /// Data symbols this unit provides: a name and a byte offset within the unit's (un-relocated)
    /// data — or, for a thread-local ([`DataExport::tls`]), within its thread-local template.
    pub data_exports: Vec<DataExport>,
}

/// Why [`link`] failed (fail-closed; the linked module is also re-verified before it runs).
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum LinkError {
    /// Two units export the same symbol.
    DuplicateSymbol(String),
    /// An export names a function index past its unit's `funcs`.
    BadExport { symbol: String, index: FuncIdx },
    /// A unit imports a symbol no unit exports.
    Unresolved(String),
    /// A `data.ptr` slot (`at`) does not lie within any of the unit's data segments — the frontend
    /// must emit an 8-byte placeholder in a `data` segment covering `[at, at+8)`. A malformed unit.
    BadDataPtr { at: u64 },
    /// A `CallImport` referenced an out-of-range import (a malformed unit).
    BadImportIndex(u32),
    /// Retained-manifest linking ([`link_with_manifest`]) found units disagreeing on a shared
    /// import's structural shape or mode, a malformed shape reference, or a grouped
    /// (interface-shaped) call site whose name resolved to a single exported function. The
    /// message names the import and the disagreement.
    ImportShapeMismatch(String),
    /// An `import.attach` targeted an import whose name resolved to an exported **function** —
    /// a statically-linked call has no slot to rebind (the unit meant a runtime-bound name).
    AttachResolved(String),
    /// A thread-local reference named a plain data export, or a plain data reference named a
    /// thread-local export (#1715) — the units disagree on whether the variable is `_Thread_local`.
    TlsMismatch(String),
    /// A unit placed into a running window ([`place_loaded_unit`]) carries something only a
    /// whole-program link can lay out; the payload names it.
    NotLoadable(&'static str),
}

/// The reason in a C linker's words where one applies, so an embedder can show it as it stands (#2297).
impl core::fmt::Display for LinkError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            LinkError::DuplicateSymbol(name) => write!(f, "multiple definition of `{name}`"),
            LinkError::BadExport { symbol, index } => {
                write!(
                    f,
                    "export `{symbol}` names function {index}, past the unit's functions"
                )
            }
            LinkError::Unresolved(name) => write!(f, "undefined reference to `{name}`"),
            LinkError::BadDataPtr { at } => {
                write!(
                    f,
                    "a data pointer slot at {at:#x} lies outside the unit's data segments"
                )
            }
            LinkError::BadImportIndex(i) => {
                write!(
                    f,
                    "a call names import {i}, which the unit does not declare"
                )
            }
            LinkError::ImportShapeMismatch(why) => f.write_str(why),
            LinkError::AttachResolved(name) => {
                write!(
                    f,
                    "`{name}` is attached at run time but names an exported function"
                )
            }
            LinkError::TlsMismatch(name) => {
                write!(f, "`{name}` is thread-local in one unit and not in another")
            }
            LinkError::NotLoadable(what) => write!(f, "a loaded unit cannot carry {what}"),
        }
    }
}

/// **Statically link** units into one module — the compile-time loader (dynamic-linking milestones
/// 1–2). Concatenate the units' functions into one list, **reindexing** each unit's internal function
/// references by its base offset; place each unit's **data** in a non-overlapping window region and
/// rewrite its link-form data addresses ([`Inst::DataSelf`]/[`Inst::DataSym`], `data.ptr`) to
/// concrete `ConstI64`s so they follow the data; build function + data symbol tables from all
/// exports; and resolve every unit's named imports — a `call` symbol to a **direct call**, a data
/// symbol to a **constant address** — against them. The result is one import-free, relocated module —
/// re-verify it before running, since a unit is untrusted like any frontend output (a cross-unit
/// signature mismatch is caught there).
pub fn link(units: &[LinkUnit]) -> Result<Module, LinkError> {
    let refs: Vec<LinkUnitRef<'_>> = units.iter().map(LinkUnitRef::from).collect();
    link_impl(&refs, false, false)
}

/// [`link`], for **separate-artifact frontends** (a runtime library carrying live §7 capability
/// imports, linked against program units — the jacl shape): cross-unit symbols resolve exactly as
/// [`link`] does, but an import **no unit exports is retained** in the merged module's manifest
/// instead of failing the link — the host binds it at instantiation, per DESIGN §7 ("the same
/// named-import mechanism generalizes to cross-unit linking"). Same-named retained imports dedup
/// to one slot when their structural shape and mode agree (D59 — meaning, not type indices);
/// disagreement fails closed ([`LinkError::ImportShapeMismatch`]). Slot references
/// (`call.import`, `call.sym`, `import.attach`) reindex into the merged manifest; a `call.sym`
/// to a retained name stays symbolic (executable slot dispatch at wire v8). Fail-closed moves to
/// instantiation for retained names (an unregistered name still cannot run); data symbols are
/// unaffected (an unresolved one is still [`LinkError::Unresolved`]). Feed the result to
/// [`synth_manifest_start`] for a runnable powerbox module, and re-verify like any linked output.
pub fn link_with_manifest(units: &[LinkUnit]) -> Result<Module, LinkError> {
    let refs: Vec<LinkUnitRef<'_>> = units.iter().map(LinkUnitRef::from).collect();
    link_impl(&refs, true, false)
}

/// A [`LinkUnit`] by reference — the unit's module and symbol tables **borrowed** for one link.
/// The linker only ever reads a unit (it clones each unit's functions into the merged module as
/// it relocates them), so an embedder that links the *same* library against many programs — the
/// browser's live-editing path (#1373: decode the runtime once, re-link only each program) — keeps
/// one decoded `Module` resident and links through this without cloning it into a `LinkUnit` first.
#[derive(Clone, Copy)]
pub struct LinkUnitRef<'a> {
    pub module: &'a Module,
    /// See [`LinkUnit::exports`].
    pub exports: &'a [(String, FuncIdx)],
    /// See [`LinkUnit::data_exports`].
    pub data_exports: &'a [DataExport],
    /// Which of the unit's functions the caller knows something can reach, by local index (#1373).
    /// The link copies a trap in place of each `false` one — the body [`stub_unreachable_funcs`]
    /// leaves — so a resident library's unreached bodies are never copied into each program linked
    /// against it. `None` (and an index past the mask) copies the function. A function the mask
    /// wrongly marks unreached traps when called; nothing else changes.
    pub live: Option<&'a [bool]>,
}

impl<'a> From<&'a LinkUnit> for LinkUnitRef<'a> {
    fn from(u: &'a LinkUnit) -> Self {
        LinkUnitRef {
            module: &u.module,
            exports: &u.exports,
            data_exports: &u.data_exports,
            live: None,
        }
    }
}

/// [`link_with_manifest`] over **borrowed** units ([`LinkUnitRef`]) — byte-for-byte the same merged
/// module; only the ownership of the inputs differs.
pub fn link_with_manifest_ref(units: &[LinkUnitRef<'_>]) -> Result<Module, LinkError> {
    link_impl(units, true, false)
}

/// [`link`] over **borrowed** units ([`LinkUnitRef`]), as [`link_with_manifest_ref`] is to
/// [`link_with_manifest`].
pub fn link_ref(units: &[LinkUnitRef<'_>]) -> Result<Module, LinkError> {
    link_impl(units, false, false)
}

/// Merge several units into one **Stage 4 PIC [`LinkUnit`]** (`KIND_OBJECT`, #3294): resolves
/// intra-bundle functions, data pointers, and symbols across `units`, while keeping the merged
/// artifact position-independent (`data.self`, `data.top`, `data.ptr`, `tls`, and unresolved
/// cross-library `call.sym`/`ref.sym`/`data.sym`/`data.funcref` imports intact) so
/// `compile_library_*` + `link_libraries` can bind it against shared compile-once PIC libraries
/// via per-domain GOTs.
pub fn link_pic_unit_ref(units: &[LinkUnitRef<'_>]) -> Result<LinkUnit, LinkError> {
    let module = link_impl(units, true, true)?;
    let exports = module
        .exports
        .iter()
        .map(|e| (e.name.clone(), e.func))
        .collect();
    let data_exports = module.data_exports.clone();
    Ok(LinkUnit {
        module,
        exports,
        data_exports,
    })
}

/// [`link_pic_unit_ref`] over owned [`LinkUnit`]s.
pub fn link_pic_unit(units: &[LinkUnit]) -> Result<LinkUnit, LinkError> {
    let refs: Vec<LinkUnitRef<'_>> = units.iter().map(LinkUnitRef::from).collect();
    link_pic_unit_ref(&refs)
}

/// **Lay library units out once** (#1373): [`link_with_manifest_ref`] over them alone, as a base
/// that every program linked against the same libraries starts from as unit 0. Linking the base and
/// a program gives the module linking the libraries and the program together would: the base sits at
/// function, type and data base 0 either way, so nothing in it moves, and an import it kept resolves
/// against the program then as it would have before.
///
/// `None` when a later unit could change what the base resolved: a thread-local (the per-thread
/// block is placed above *all* data), `data.top` (the top of all data), a reference to the
/// thread-local symbols (placed with the block), or a reference only a later unit can satisfy (the
/// link fails). Such libraries link with each program instead.
pub fn link_base(units: &[LinkUnitRef<'_>]) -> Option<Module> {
    let synthetic_sym = |name: &[u8]| {
        [TLS_IMAGE_SYM, TLS_END_SYM, TLS_ROOT_SYM, HEAP_BASE_SYM]
            .iter()
            .any(|s| s.as_bytes() == name)
    };
    let placed_alone = units.iter().all(|u| {
        let m = u.module;
        m.tls.is_empty()
            && u.data_exports.iter().all(|e| !e.tls)
            && m.data_ptrs.iter().all(|p| match &p.target {
                DataPtrTarget::SelfOff(_) => !p.tls,
                DataPtrTarget::Sym { name, .. } => !p.tls && !synthetic_sym(name.as_bytes()),
            })
            && !m
                .funcs
                .iter()
                .flat_map(|f| &f.blocks)
                .flat_map(|b| &b.insts)
                .any(|i| match i {
                    Inst::DataTop => true,
                    Inst::DataSym(d) => d.tls || synthetic_sym(&d.name),
                    Inst::DataSelf { tls, .. } => *tls,
                    _ => false,
                })
    });
    placed_alone
        .then(|| link_impl(units, true, false).ok())
        .flatten()
}

fn link_impl(units: &[LinkUnitRef<'_>], retain: bool, pic_unit: bool) -> Result<Module, LinkError> {
    // Function and data layout: each unit's functions occupy `[fbase, fbase + n_funcs)` in the merged
    // list, and its data occupies the window region `[dbase, dbase + data_span)`. `data_span` is the
    // high-water mark of the unit's own (un-relocated) data.
    //
    // `dbase` is aligned to the **max host page** ([`POWERBOX_STACK_ALIGN`], 64 KiB), not merely 16
    // bytes. The confinement runtime applies the D40 read-only-segment protection at *host-page*
    // granularity — it rounds a read-only segment's end **up to the host page** and marks the page
    // `PROT_READ`. A frontend lays each unit out so its own read-only and writable data never share a
    // host page (rodata last, page-aligned), but stacking units 16-byte-tight reintroduces the hazard
    // *across* units: one unit's read-only tail lands on the same host page as the next unit's writable
    // head, and that writable data's first store faults. Page-aligning every unit's base keeps each
    // unit on its own host pages (no cross-unit sharing) **and** preserves each unit's internal
    // offset-mod-page coloring (the shift is a page multiple), so the intra-unit separation survives
    // the relocation. The padding is a few reserved (`PROT_NONE`, lazily paged) KiB per unit — free in
    // the sparse window (§1a), and load-bearing for confinement, not cosmetic.
    let page_align = |x: u64| (x + (POWERBOX_STACK_ALIGN - 1)) & !(POWERBOX_STACK_ALIGN - 1);
    let mut fbases = Vec::with_capacity(units.len());
    let mut dbases = Vec::with_capacity(units.len());
    let (mut ftotal, mut dtotal): (u32, u64) = (0, 0);
    for u in units {
        fbases.push(ftotal);
        ftotal += u.module.funcs.len() as u32;
        let dbase = page_align(dtotal);
        dbases.push(dbase);
        dtotal = dbase + unit_data_span(u.module);
    }
    // Thread-local layout (#1715): each unit's template ([`Module::tls`]) takes `[tbase, tbase +
    // span)` of the one per-thread block, 16-byte aligned so every unit keeps its own alignment.
    // The merged template is placed twice above all unit data, each copy on its own host pages (the
    // same page rule as a unit's `dbase`): a read-only pristine image a new thread's block is copied
    // from, then the root thread's writable block. With no thread-locals nothing is placed, and the
    // three symbols name the (empty) range at the data top.
    let tls_bases: Vec<u64> = units
        .iter()
        .scan(0u64, |acc, u| {
            let base = (*acc + 15) & !15;
            *acc = base + tls_span(u.module);
            Some(base)
        })
        .collect();
    let tls_size = units
        .iter()
        .zip(&tls_bases)
        .map(|(u, b)| b + tls_span(u.module))
        .max()
        .unwrap_or(0);
    let (tls_image, tls_root) = if tls_size == 0 {
        (dtotal, dtotal)
    } else {
        let image = page_align(dtotal);
        let root = page_align(image + tls_size);
        dtotal = root + tls_size;
        (image, root)
    };
    // Symbol tables: exported name → global function index, and exported data name → window address.
    let mut funcs_tab: alloc::collections::BTreeMap<String, FuncIdx> =
        alloc::collections::BTreeMap::new();
    let mut data_tab: alloc::collections::BTreeMap<String, u64> =
        alloc::collections::BTreeMap::new();
    // Exported thread-local name → offset within the per-thread block (#1715).
    let mut tls_tab: alloc::collections::BTreeMap<String, u64> =
        alloc::collections::BTreeMap::new();
    // The merged module's first-class export table — every unit's function exports, in declaration
    // order (deterministic, unlike a by-name map walk), at their reindexed global funcidxs.
    let mut exports: Vec<Export> = Vec::new();
    // The merged module's first-class data-export table — every unit's data exports at their
    // reindexed (base-added) window offsets, in declaration order. Symmetric with `exports`.
    let mut data_exports: Vec<DataExport> = Vec::new();
    for ((u, (&fbase, &dbase)), &tbase) in
        units.iter().zip(fbases.iter().zip(&dbases)).zip(&tls_bases)
    {
        for (name, local) in u.exports {
            if *local as usize >= u.module.funcs.len() {
                return Err(LinkError::BadExport {
                    symbol: name.clone(),
                    index: *local,
                });
            }
            if funcs_tab.insert(name.clone(), fbase + local).is_some()
                || data_tab.contains_key(name)
                || tls_tab.contains_key(name)
            {
                return Err(LinkError::DuplicateSymbol(name.clone()));
            }
            exports.push(Export {
                name: name.clone(),
                func: fbase + local,
            });
        }
        for e in u.data_exports {
            let (tab, addr) = if e.tls {
                (&mut tls_tab, tbase + e.offset)
            } else {
                (&mut data_tab, dbase + e.offset)
            };
            if tab.insert(e.name.clone(), addr).is_some() {
                return Err(LinkError::DuplicateSymbol(e.name.clone()));
            }
            // A thread-local has no one window address in a linked module, so only plain data joins
            // the merged table; a PIC link unit keeps TLS exports at their merged TLS offsets (#3294).
            if !e.tls || pic_unit {
                data_exports.push(DataExport {
                    name: e.name.clone(),
                    offset: addr,
                    tls: e.tls,
                });
            }
        }
    }
    let entry_sp = dtotal
        .max(POWERBOX_STACK_ALIGN)
        .div_ceil(POWERBOX_STACK_ALIGN)
        * POWERBOX_STACK_ALIGN;
    let has_data_top = units.iter().any(|u| {
        u.module.funcs.iter().enumerate().any(|(i, f)| {
            u.live.is_none_or(|l| l.get(i).copied().unwrap_or(true))
                && f.blocks
                    .iter()
                    .flat_map(|b| &b.insts)
                    .any(|inst| matches!(inst, Inst::DataTop))
        })
    });
    let merged_memory = units
        .iter()
        .filter_map(|u| u.module.memory)
        .map(|m| m.size_log2)
        .max()
        .map(|declared| {
            let cover = if has_data_top {
                entry_sp + POWERBOX_STACK_RESERVE
            } else {
                dtotal
            };
            let need = if cover <= 1 {
                0
            } else {
                (64 - (cover - 1).leading_zeros()) as u8
            };
            Memory {
                size_log2: declared.max(need),
                shadow: None,
            }
        });
    let heap_base = merged_memory.map_or(entry_sp, |m| 1u64 << m.size_log2);
    for (name, addr) in [
        (TLS_IMAGE_SYM, tls_image),
        (TLS_END_SYM, tls_image + tls_size),
        (TLS_ROOT_SYM, tls_root),
        (HEAP_BASE_SYM, heap_base),
    ] {
        if pic_unit {
            if data_tab.contains_key(name)
                || tls_tab.contains_key(name)
                || funcs_tab.contains_key(name)
            {
                return Err(LinkError::DuplicateSymbol(name.into()));
            }
        } else if data_tab.insert(name.into(), addr).is_some() {
            return Err(LinkError::DuplicateSymbol(name.into()));
        }
    }
    // One namespace across functions, data and thread-locals.
    if let Some(name) = data_tab
        .keys()
        .chain(tls_tab.keys())
        .find(|n| funcs_tab.contains_key(*n))
        .or_else(|| tls_tab.keys().find(|n| data_tab.contains_key(*n)))
    {
        return Err(LinkError::DuplicateSymbol(name.clone()));
    }
    // Per-unit type-section bases (prefix sums), so instruction-level type references
    // (`call.import` dynamic mode, `self.type_id`/`covers`) reindex alongside funcidxs.
    let tbases: Vec<u32> = units
        .iter()
        .scan(0u32, |acc, u| {
            let b = *acc;
            *acc += u.module.types.len() as u32;
            Some(b)
        })
        .collect();
    // Partition every unit's imports (DESIGN §7: "the same named-import mechanism generalizes to
    // cross-unit linking"): a name some unit exports is link-time resolved to a direct call; any
    // other name is a host-bound slot — retained in the merged manifest when `retain`
    // ([`link_with_manifest`]), fail-closed otherwise ([`link`]). Retained same-named imports
    // dedup to one merged slot iff their **resolved** shapes and modes agree (D59: structural
    // identity — compare meaning, never raw type indices).
    let mut merged_imports: Vec<Import> = Vec::new();
    let mut merged_shapes: Vec<ResolvedShape> = Vec::new();
    let mut merged_by_name: alloc::collections::BTreeMap<String, u32> =
        alloc::collections::BTreeMap::new();
    let mut disps: Vec<Vec<ImportDisp>> = Vec::with_capacity(units.len());
    for (u, &tbase) in units.iter().zip(&tbases) {
        let mut d = Vec::with_capacity(u.module.imports.len());
        for imp in &u.module.imports {
            if let Some(&f) = funcs_tab.get(&imp.name) {
                d.push(ImportDisp::Func(f));
                continue;
            }
            if !retain {
                return Err(LinkError::Unresolved(imp.name.clone()));
            }
            let shape = resolved_import_shape(u.module, imp.shape).ok_or_else(|| {
                LinkError::ImportShapeMismatch(format!(
                    "import `{}` has a malformed type-section reference",
                    imp.name
                ))
            })?;
            if let Some(&j) = merged_by_name.get(&imp.name) {
                let prev = &merged_imports[j as usize];
                if prev.mode != imp.mode || merged_shapes[j as usize] != shape {
                    return Err(LinkError::ImportShapeMismatch(format!(
                        "units disagree on import `{}` (structural shape or mode)",
                        imp.name
                    )));
                }
                d.push(ImportDisp::Keep(j));
            } else {
                let j = merged_imports.len() as u32;
                merged_imports.push(Import {
                    name: imp.name.clone(),
                    // The shape's type reference follows its unit's entries into the merged
                    // type section (concatenated at `tbase`, below).
                    shape: match imp.shape {
                        ImportShape::Func(t) => ImportShape::Func(tbase + t),
                        ImportShape::Interface(t) => ImportShape::Interface(tbase + t),
                    },
                    mode: imp.mode,
                });
                merged_shapes.push(shape);
                merged_by_name.insert(imp.name.clone(), j);
                d.push(ImportDisp::Keep(j));
            }
        }
        disps.push(d);
    }
    // Per unit: place its data, apply its relocations, reindex its functions, resolve its imports.
    let mut funcs: Vec<Func> = Vec::with_capacity(ftotal as usize);
    let mut data: Vec<Data> = Vec::new();
    let mut merged_tls: Vec<Data> = Vec::new();
    let mut merged_data_ptrs: Vec<DataPtr> = Vec::new();
    let mut merged_data_funcrefs: Vec<DataFuncref> = Vec::new();
    let mut data_funcref_slots: Vec<u64> = Vec::new();
    for (((u, ((&fbase, &dbase), &tbase)), disp), &tls_base) in units
        .iter()
        .zip(fbases.iter().zip(&dbases).zip(&tbases))
        .zip(&disps)
        .zip(&tls_bases)
    {
        // The unit's working copy: what the steps below read and rewrite — its functions (a trap
        // for each its `live` mask says nothing reaches) and its data image with the forms that
        // patch it. Its exports, impl surface and debug info merge from the unit itself below, so
        // they are not copied.
        let live = |i: usize| u.live.is_none_or(|l| l.get(i).copied().unwrap_or(true));
        let mut m = Module {
            funcs: u
                .module
                .funcs
                .iter()
                .enumerate()
                .map(|(i, f)| {
                    if live(i) {
                        f.clone()
                    } else {
                        Func {
                            params: f.params.clone(),
                            results: f.results.clone(),
                            blocks: trap_body(&f.params),
                        }
                    }
                })
                .collect(),
            data: u.module.data.clone(),
            data_ptrs: u.module.data_ptrs.clone(),
            data_funcrefs: u.module.data_funcrefs.clone(),
            data_funcref_slots: u.module.data_funcref_slots.clone(),
            tls: u.module.tls.clone(),
            imports: u.module.imports.clone(),
            ..Module::default()
        };
        offset_type_indices(&mut m, tbase);
        // Place this unit's data in its assigned window region (or rebase relative to the merged
        // PIC unit when `pic_unit` is true, #3294).
        let env = DataEnv {
            data: &data_tab,
            tls: &tls_tab,
            funcs: &funcs_tab,
            fbase,
            tls_base,
            entry_sp,
        };
        if pic_unit {
            let rebased = rebase_unit_data_for_pic(&mut m, dbase, &env)?;
            merged_data_ptrs.extend(rebased.data_ptrs);
            merged_data_funcrefs.extend(rebased.data_funcrefs);
            data_funcref_slots.extend(rebased.data_funcref_slots);
            for mut t in core::mem::take(&mut m.tls) {
                t.offset += tls_base;
                merged_tls.push(t);
            }
        } else {
            let (_data_top, slots) = place_unit_data(&mut m, dbase, &env)?;
            data_funcref_slots.extend(slots);
            // …and its thread-local template into both copies of the merged block (#1715).
            for t in core::mem::take(&mut m.tls) {
                let at = tls_base + t.offset;
                m.data.push(Data {
                    offset: tls_root + at,
                    readonly: false,
                    bytes: t.bytes.clone(),
                });
                m.data.push(Data {
                    offset: tls_image + at,
                    readonly: true,
                    bytes: t.bytes,
                });
            }
        }
        offset_func_indices(&mut m, fbase);
        resolve_unit_func_syms(&mut m, &funcs_tab, pic_unit)?;
        rewrite_unit_imports(&mut m, disp)?;
        funcs.extend(m.funcs);
        data.extend(m.data);
    }
    // Merge the units' impl surfaces (offers + the type section, IMPORTS.md §3.2/OQ3): type
    // entries concatenate with a per-unit index offset (declarations only — identity is
    // structural, so cross-unit duplicates are harmless; the host intern canonicalizes at
    // wiring), interface entries reindex their element references, and each offer reindexes
    // its interface reference and its op funcidxs. Offer names share the export namespace,
    // so a collision is the same `DuplicateSymbol` a function export would raise.
    let mut merged_types: Vec<TypeEntry> = Vec::new();
    let mut merged_impls: Vec<ImplExport> = Vec::new();
    for (u, &fbase) in units.iter().zip(&fbases) {
        let tbase = merged_types.len() as u32;
        merged_types.extend(u.module.types.iter().map(|t| {
            match t {
                TypeEntry::Func(ft) => TypeEntry::Func(ft.clone()),
                TypeEntry::Interface(elems) => TypeEntry::Interface(
                    elems
                        .iter()
                        .map(|e| IfaceOp {
                            name: e.name.clone(),
                            ty: tbase + e.ty,
                        })
                        .collect(),
                ),
            }
        }));
        for e in &u.module.impl_exports {
            if funcs_tab.contains_key(&e.name)
                || data_tab.contains_key(&e.name)
                || merged_impls.iter().any(|o| o.name == e.name)
            {
                return Err(LinkError::DuplicateSymbol(e.name.clone()));
            }
            merged_impls.push(ImplExport {
                name: e.name.clone(),
                interface: tbase + e.interface,
                ops: e.ops.iter().map(|&f| fbase + f).collect(),
                threaded: e.threaded,
            });
        }
    }
    Ok(Module {
        funcs,
        // The merged window (one shared linear memory) must (a) be at least as large as any unit
        // declared, (b) cover every relocated data segment — the units' data is **stacked** into
        // non-overlapping windows, so the top (`dtotal`) can exceed any single unit's 64 KiB — and
        // (c) when the program has a `data.top` data stack, reserve [`POWERBOX_STACK_RESERVE`] above
        // `entry_sp` for the stack (as [`synth_manifest_start`] does for the on-ramp entry), since
        // the entry unit sized its own window for a stack that has since been pushed up by the other
        // units' data. Grow to the smallest power-of-two window that holds the max of these — never
        // shrinking a unit's request. No heap is reserved: a program's allocator starts in what the
        // rounding leaves above the stack and commits the window's reserved tail with `vm_map` as it
        // grows, so a heap floor here would only be window an exec'd process zeroes and never touches
        // (#2346). No unit declaring memory ⇒ no data segments, so `None` stays `None`.
        memory: merged_memory,
        data,
        // Empty for [`link`]; the deduped host-bound / cross-library slots for manifest & PIC links.
        imports: merged_imports,
        exports,
        // Every unit's data symbols at their merged window/TLS offsets (symmetric with `exports`).
        data_exports,
        // Empty for runnable modules; rebased relocations for a Stage 4 PIC link unit (#3294).
        data_ptrs: merged_data_ptrs,
        data_funcrefs: merged_data_funcrefs,
        // …and each baked funcref is recorded where it sits (#1830). Units are stacked in window
        // order, so the record ascends unit by unit; within a unit it is sorted where it is made.
        data_funcref_slots,
        // Empty for runnable modules; merged TLS templates for a Stage 4 PIC link unit (#3294).
        tls: merged_tls,
        // Interfaces + impl exports (offers, §3.2) merge across units below — see
        // `merge_impl_surfaces`; a link unit's own module may carry both.
        impl_exports: merged_impls,
        types: merged_types,
        // Per-unit debug info merges like every other index space (#1392): see `merge_debug_info`.
        debug_info: merge_debug_info(
            units,
            &fbases,
            &dbases,
            &tls_bases,
            (!pic_unit && tls_size > 0).then_some(tls_root),
        ),
    })
}

/// Merge every unit's [`DebugInfo`] into one table set for the linked module (#1392), reindexing each
/// unit's entries exactly as the linker reindexes its code:
///
/// * **function indices** (`locs`, `vars`, `func_names`) shift by the unit's `fbase` — the same shift
///   the unit's functions took. A [`GLOBAL_SCOPE`] var is a sentinel, not a funcidx, so it is left
///   alone (matching `offset_func_indices`).
/// * **file and type indices** shift by the running length of the merged tables, since each unit's
///   `files`/`types` are appended. Nested type references ([`TypeDef::Pointer::pointee`],
///   [`TypeDef::Array::elem`], [`Field::ty`]) shift with them. Identical file paths in two units stay
///   two entries — consumers key on the string, and deduping would buy nothing but a map.
/// * a global's absolute [`VarLoc::Fixed`] window address shifts by the unit's `dbase`, exactly as its
///   data segments did, and a thread-local's [`VarLoc::Tls`] offset by the unit's base in the merged
///   per-thread block; [`DebugInfo::tls_root`] is the root block the linker placed (#1715). Every
///   other [`VarLoc`] is **frame**-relative (`Window` is `data-SP + off`) or
///   value-indexed (`Ssa`/`SsaList`/`WindowVia`), so it survives relocation unchanged.
///
/// `None` when the merged tables would be empty — no unit carried debug info, or each carried only a
/// vacuous one (`parse_module_debug` yields an empty `DebugInfo` for a module with no `debug.*`
/// directives) — so a stripped release link still produces exactly what it did before this merge.
/// [`ProducerBlob`]s pass through verbatim: they are opaque to the middle (§6 / D-DBG-7) and nothing
/// parses them yet, but note that indices *inside* a blob remain unit-relative — a future DWARF/DI
/// re-emitter linking multiple units must relocate them itself.
fn merge_debug_info(
    units: &[LinkUnitRef<'_>],
    fbases: &[u32],
    dbases: &[u64],
    tls_bases: &[u64],
    tls_root: Option<u64>,
) -> Option<DebugInfo> {
    let mut out = DebugInfo {
        tls_root,
        ..DebugInfo::default()
    };
    for (((u, &fbase), &dbase), &tls_base) in units.iter().zip(fbases).zip(dbases).zip(tls_bases) {
        let Some(di) = &u.module.debug_info else {
            continue;
        };
        let file_base = out.files.len() as u32;
        let type_base = out.types.len() as TypeId;
        out.files.extend(di.files.iter().cloned());
        out.types
            .extend(di.types.iter().map(|t| offset_type_def(t, type_base)));
        out.locs.extend(di.locs.iter().map(|l| Loc {
            func: l.func + fbase,
            file: l.file + file_base,
            ..*l
        }));
        out.vars.extend(di.vars.iter().map(|v| VarInfo {
            func: if v.func == GLOBAL_SCOPE {
                GLOBAL_SCOPE
            } else {
                v.func + fbase
            },
            type_id: v.type_id.map(|t| t + type_base),
            loc: match &v.loc {
                VarLoc::Fixed { addr } => VarLoc::Fixed { addr: addr + dbase },
                VarLoc::Tls { off } => VarLoc::Tls {
                    off: off + tls_base,
                },
                other => other.clone(),
            },
            ..v.clone()
        }));
        out.func_names
            .extend(di.func_names.iter().map(|n| FuncName {
                func: n.func + fbase,
                name: n.name.clone(),
            }));
        out.lib_files
            .extend(di.lib_files.iter().map(|f| f + file_base));
        out.blobs.extend(di.blobs.iter().cloned());
    }
    // Vacuous in ⇒ nothing out.
    if out.is_vacuous() {
        return None;
    }
    Some(out)
}

/// One [`TypeDef`] with its nested [`TypeId`] references shifted by `base` (see `merge_debug_info`).
fn offset_type_def(t: &TypeDef, base: TypeId) -> TypeDef {
    match t {
        TypeDef::Pointer {
            name,
            pointee,
            size,
        } => TypeDef::Pointer {
            name: name.clone(),
            pointee: pointee + base,
            size: *size,
        },
        TypeDef::Array { name, elem, count } => TypeDef::Array {
            name: name.clone(),
            elem: elem + base,
            count: *count,
        },
        TypeDef::Aggregate { name, size, fields } => TypeDef::Aggregate {
            name: name.clone(),
            size: *size,
            fields: fields
                .iter()
                .map(|f| Field {
                    name: f.name.clone(),
                    offset: f.offset,
                    ty: f.ty + base,
                })
                .collect(),
        },
        // No nested type references.
        TypeDef::Base { .. } | TypeDef::Opaque { .. } => t.clone(),
    }
}

/// How one unit-local import is handled by [`link`]/[`link_with_manifest`]: statically resolved
/// to a merged function index, or kept as a host-bound slot at its merged-manifest index.
enum ImportDisp {
    Func(FuncIdx),
    Keep(u32),
}

/// An [`ImportShape`] with its type reference **resolved** — what the shape *means*, so cross-unit
/// dedup compares structure (D59 identity), never unit-local type indices. `None`-producing
/// references (out of range, wrong entry kind) fail the link closed before any merge.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum ResolvedShape {
    Func(FuncType),
    Interface(Vec<(String, FuncType)>),
}

/// Resolve an [`ImportShape`] against a module's `types` table into structural meaning (D59).
pub fn resolve_import_shape_from_types(
    types: &[TypeEntry],
    shape: ImportShape,
) -> Option<ResolvedShape> {
    match shape {
        ImportShape::Func(t) => match types.get(t as usize)? {
            TypeEntry::Func(ft) => Some(ResolvedShape::Func(ft.clone())),
            TypeEntry::Interface(_) => None,
        },
        ImportShape::Interface(t) => {
            let TypeEntry::Interface(ops) = types.get(t as usize)? else {
                return None;
            };
            let mut out = Vec::with_capacity(ops.len());
            for op in ops {
                let TypeEntry::Func(ft) = types.get(op.ty as usize)? else {
                    return None;
                };
                out.push((op.name.clone(), ft.clone()));
            }
            Some(ResolvedShape::Interface(out))
        }
    }
}

fn resolved_import_shape(m: &Module, shape: ImportShape) -> Option<ResolvedShape> {
    resolve_import_shape_from_types(&m.types, shape)
}

/// Rewrite one unit's import references per its dispositions — the [`link_impl`] counterpart of
/// Resolve a unit's [`Inst::RefSym`]s to [`Inst::RefFunc`] at the merged index the function
/// exported as `name` sits at (`funcs_tab`, the table a named `data.funcref` resolves through).
/// Runs after [`offset_func_indices`] has shifted the unit's own indices, so a resolved index is
/// not shifted again. Fail-closed on an unexported name ([`LinkError::Unresolved`]).
fn resolve_unit_func_syms(
    m: &mut Module,
    funcs_tab: &alloc::collections::BTreeMap<String, FuncIdx>,
    retain_unresolved: bool,
) -> Result<(), LinkError> {
    let insts = m
        .funcs
        .iter_mut()
        .flat_map(|f| &mut f.blocks)
        .flat_map(|b| &mut b.insts);
    for inst in insts {
        if let Inst::RefSym { name } = inst {
            if let Some(&func) = core::str::from_utf8(name)
                .ok()
                .and_then(|name| funcs_tab.get(name))
            {
                *inst = Inst::RefFunc { func };
            } else if !retain_unresolved {
                return Err(LinkError::Unresolved(
                    String::from_utf8_lossy(name).into_owned(),
                ));
            }
        }
    }
    Ok(())
}

/// [`resolve_imports_with`]'s `Func` case, extended with slot **retention**. A link-resolved name
/// lowers 1:1 to a direct [`Inst::Call`] (`call.sym`'s unused handle operand is dropped, no value
/// renumbering — the same rewrite [`resolve_imports_with`] does; a manifest-form `call.import`
/// must be flat, op 0). A retained name's references reindex into the merged manifest: `call.sym`
/// stays symbolic (executable slot dispatch at wire v8), `call.import`/`import.attach` follow
/// their slot. Fail-closed on an out-of-range index; `import.attach` to a link-resolved function
/// is [`LinkError::AttachResolved`] (there is no slot to rebind). Clears the unit manifest — the
/// retained entries live in the merged module's.
fn rewrite_unit_imports(m: &mut Module, disps: &[ImportDisp]) -> Result<(), LinkError> {
    let names: Vec<String> = m.imports.iter().map(|i| i.name.clone()).collect();
    for f in &mut m.funcs {
        for b in &mut f.blocks {
            for inst in &mut b.insts {
                let slot = match import_slot_mut(inst) {
                    Some(slot) => *slot,
                    None => continue,
                };
                let disp = disps
                    .get(slot as usize)
                    .ok_or(LinkError::BadImportIndex(slot))?;
                match (disp, &mut *inst) {
                    (ImportDisp::Func(func), Inst::CallSym(c)) => {
                        let args = core::mem::take(&mut c.args);
                        *inst = Inst::Call { func: *func, args };
                    }
                    (ImportDisp::Func(func), Inst::CallImport(c)) => {
                        if c.op != 0 {
                            return Err(LinkError::ImportShapeMismatch(format!(
                                "grouped `call.import` op {} of `{}` cannot resolve to a single \
                                 exported function",
                                c.op, names[slot as usize]
                            )));
                        }
                        let args = core::mem::take(&mut c.args);
                        *inst = Inst::Call { func: *func, args };
                    }
                    (ImportDisp::Func(_), Inst::ImportAttach { .. }) => {
                        return Err(LinkError::AttachResolved(names[slot as usize].clone()));
                    }
                    (ImportDisp::Keep(j), inst) => {
                        *import_slot_mut(inst).expect("an import-bearing instruction") = *j
                    }
                    _ => unreachable!("slot extraction and rewrite match the same instructions"),
                }
            }
        }
    }
    m.imports.clear();
    Ok(())
}

/// The high-water mark of a unit's own (un-relocated) data: the end of its last data segment. A
/// frontend that ends its data in zero-initialized globals marks the top with a segment, so this is
/// the room the unit's data needs wherever it is placed.
pub fn unit_data_span(m: &Module) -> u64 {
    m.data
        .iter()
        .map(|d| d.offset.saturating_add(d.bytes.len() as u64))
        .max()
        .unwrap_or(0)
}

/// What a unit's link-form data references resolve against when its data is placed: data symbols
/// (window addresses), thread-locals (per-thread block offsets), the exported functions a
/// `data.funcref` names (at their merged indices, the unit's own shifted by `fbase`), and where the
/// unit's thread-locals and a `data.top` sit.
struct DataEnv<'a> {
    data: &'a alloc::collections::BTreeMap<String, u64>,
    tls: &'a alloc::collections::BTreeMap<String, u64>,
    funcs: &'a alloc::collections::BTreeMap<String, FuncIdx>,
    fbase: FuncIdx,
    tls_base: u64,
    entry_sp: u64,
}

/// Place one unit's data at window address `dbase`: patch its `data.ptr` and `data.funcref` slots
/// (while segment offsets are still unit-local, so a slot and its covering segment share one frame),
/// shift its segments into place, and rewrite its `data.self`/`data.sym`/`data.top` to constant
/// addresses — the data twin of the `call.sym → call` rewrite, 1:1 and position-independent. [`link`]
/// takes this step for every unit it lays out, and [`place_loaded_unit`] for a unit a guest places
/// in its own window (#2167), so a unit's data is relocated by one path wherever it lands. Returns
/// whether the unit uses `data.top`, and the window offsets of the funcrefs it baked, ascending.
fn place_unit_data(
    m: &mut Module,
    dbase: u64,
    env: &DataEnv<'_>,
) -> Result<(bool, Vec<u64>), LinkError> {
    apply_unit_data_ptrs(m, dbase, env.data, env.tls)?;
    let slots = apply_unit_data_funcrefs(m, env.funcs, env.fbase)?;
    for d in &mut m.data {
        d.offset += dbase;
    }
    let data_top =
        resolve_unit_data_addrs(m, dbase, env.tls_base, env.entry_sp, env.data, env.tls)?;
    Ok((data_top, slots.into_iter().map(|at| at + dbase).collect()))
}

struct RebasedPicData {
    data_ptrs: Vec<DataPtr>,
    data_funcrefs: Vec<DataFuncref>,
    data_funcref_slots: Vec<u64>,
}

/// Rebase one unit's data, relocations, and code data-address instructions into a merged Stage 4
/// PIC [`LinkUnit`] (#3294): intra-bundle symbols resolve to `SelfOff`/`DataSelf` offsets relative
/// to the merged unit's own data/TLS base, while external or synthetic symbols (`__heap_base`,
/// `__tls_*`, or another PIC library's exports) remain symbolic for `link_libraries`.
fn rebase_unit_data_for_pic(
    m: &mut Module,
    dbase: u64,
    env: &DataEnv<'_>,
) -> Result<RebasedPicData, LinkError> {
    // 1. Rebase `data_ptrs`: keep every slot relative to the merged unit (do not bake window addrs).
    let mut out_ptrs = Vec::with_capacity(m.data_ptrs.len());
    for p in core::mem::take(&mut m.data_ptrs) {
        let base_off = if p.tls { env.tls_base } else { dbase };
        let at = base_off
            .checked_add(p.at)
            .ok_or(LinkError::BadDataPtr { at: p.at })?;
        let target = match p.target {
            DataPtrTarget::SelfOff(off) => DataPtrTarget::SelfOff(dbase.wrapping_add(off)),
            DataPtrTarget::Sym { name, addend } => {
                if let Some(&base) = env.data.get(&name) {
                    DataPtrTarget::SelfOff(base.wrapping_add(addend as u64))
                } else {
                    DataPtrTarget::Sym { name, addend }
                }
            }
        };
        out_ptrs.push(DataPtr {
            at,
            tls: p.tls,
            target,
        });
    }

    // 2. Shift already-baked unit-local funcref slots by `fbase`; resolve intra-bundle
    //    `data_funcrefs` into baked slots and keep external PIC library `data_funcrefs` symbolic.
    let held: Vec<(u64, FuncIdx)> = m
        .data_funcref_slots
        .iter()
        .zip(data_funcref_targets(m))
        .map(|(&at, f)| Ok((at, f.ok_or(LinkError::BadDataPtr { at })? + env.fbase)))
        .collect::<Result<_, LinkError>>()?;
    let mut bakes = held;
    let mut out_funcrefs = Vec::new();
    for r in core::mem::take(&mut m.data_funcrefs) {
        if let Some(&func) = env.funcs.get(r.name.as_str()) {
            bakes.push((r.at, func));
        } else {
            out_funcrefs.push(DataFuncref {
                at: r.at + dbase,
                name: r.name,
            });
        }
    }
    let mut slots = Vec::with_capacity(bakes.len());
    for (at, func) in bakes {
        let end = at.checked_add(4).ok_or(LinkError::BadDataPtr { at })?;
        let seg = m
            .data
            .iter_mut()
            .rev()
            .find(|d| {
                d.offset <= at
                    && d.offset
                        .checked_add(d.bytes.len() as u64)
                        .is_some_and(|seg_end| end <= seg_end)
            })
            .ok_or(LinkError::BadDataPtr { at })?;
        let lo = (at - seg.offset) as usize;
        seg.bytes[lo..lo + 4].copy_from_slice(&func.to_le_bytes());
        slots.push(at + dbase);
    }
    m.data_funcref_slots.clear();
    slots.sort_unstable();
    slots.dedup();

    // 3. Shift data segments by `dbase`.
    for d in &mut m.data {
        d.offset += dbase;
    }

    // 4. Rebase code data-address instructions without baking constants.
    for f in &mut m.funcs {
        for b in &mut f.blocks {
            for inst in &mut b.insts {
                match inst {
                    Inst::DataSelf { offset, tls } => {
                        let base = if *tls { env.tls_base } else { dbase };
                        *offset = base.wrapping_add(*offset);
                    }
                    Inst::DataTop => {}
                    Inst::DataSym(d) => {
                        if let Ok(key) = core::str::from_utf8(&d.name) {
                            let tab = if d.tls { env.tls } else { env.data };
                            if let Some(&base) = tab.get(key) {
                                *inst = Inst::DataSelf {
                                    offset: base.wrapping_add(d.addend as u64),
                                    tls: d.tls,
                                };
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
    }

    Ok(RebasedPicData {
        data_ptrs: out_ptrs,
        data_funcrefs: out_funcrefs,
        data_funcref_slots: slots,
    })
}

/// Place a unit a guest loads into its **running** window (DESIGN.md §22, #2167): the guest chose
/// `base`, an address in its window with [`unit_data_span`] bytes of room, and the unit's data is
/// relocated there by the same step [`link`] takes for every unit ([`place_unit_data`]). A
/// `data.sym` resolves to the unit's own data export first (at `base + offset`), else to `data_syms`
/// — the window addresses the guest names, such as another loaded unit's data. On success the unit
/// carries no link form: its data segments sit at window offsets in `[base, base + span)`, ready to
/// be written there, and its code holds their addresses as constants.
///
/// Refused ([`LinkError::NotLoadable`]) is what only a whole-program link can lay out: thread-locals
/// (the program has one per-thread block), function indices baked into data (the unit's functions
/// have no table slots until an engine installs them), a `ref.sym` (likewise, a function index in
/// code — #2182), and `data.top` (the program's data stack).
/// The caller checks that `[base, base + span)` does not wrap, so nothing here overflows.
pub fn place_loaded_unit(
    m: &mut Module,
    base: u64,
    data_syms: &alloc::collections::BTreeMap<String, u64>,
) -> Result<(), LinkError> {
    let tls_inst = m
        .funcs
        .iter()
        .flat_map(|f| &f.blocks)
        .flat_map(|b| &b.insts)
        .any(|i| {
            matches!(i, Inst::DataSelf { tls: true, .. }) || matches!(i, Inst::DataSym(d) if d.tls)
        });
    if tls_inst
        || !m.tls.is_empty()
        || m.data_ptrs.iter().any(|p| p.tls)
        || m.data_exports.iter().any(|e| e.tls)
    {
        return Err(LinkError::NotLoadable("thread-local data"));
    }
    if !m.data_funcrefs.is_empty() || !m.data_funcref_slots.is_empty() {
        return Err(LinkError::NotLoadable("function indices in data"));
    }
    let insts = || {
        m.funcs
            .iter()
            .flat_map(|f| &f.blocks)
            .flat_map(|b| &b.insts)
    };
    if insts().any(|i| matches!(i, Inst::RefSym { .. })) {
        return Err(LinkError::NotLoadable("ref.sym"));
    }
    if insts().any(|i| matches!(i, Inst::DataTop)) {
        return Err(LinkError::NotLoadable("data.top"));
    }
    let mut data = data_syms.clone();
    for e in &m.data_exports {
        data.insert(e.name.clone(), base.wrapping_add(e.offset));
    }
    let none = alloc::collections::BTreeMap::new();
    let env = DataEnv {
        data: &data,
        tls: &none,
        funcs: &alloc::collections::BTreeMap::new(),
        fbase: 0,
        tls_base: 0,
        entry_sp: 0,
    };
    place_unit_data(m, base, &env)?;
    m.data_exports.clear();
    Ok(())
}

/// A guest's **symbol table** for a unit it loads into its running window (DESIGN.md §22,
/// `compile_linked`): everything the unit links against. The guest builds it and the host decodes it
/// (`temen_encode::decode_symbol_table`), then links the unit against it before verifying
/// ([`load_unit`]). Every value is guest-chosen and confers no authority: a slot is masked and
/// type-checked at the call, a data address is confined at every access, and the place names room the
/// guest could write itself.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SymbolTable {
    /// Function symbols: a name → a `call.dyn` table slot or a host capability.
    pub funcs: alloc::collections::BTreeMap<String, Resolved>,
    /// Data symbols: a name → the window address of a datum the guest placed (another loaded unit's
    /// global, or one of the program's own).
    pub data: alloc::collections::BTreeMap<String, u64>,
    /// Where the unit's own data goes: a window address with [`unit_data_span`] bytes of room.
    pub place: Option<u64>,
}

/// A loaded unit's data, relocated to the window: it occupies `[base, base + span)`, which starts out
/// zero (its zero-initialized data) under `data`, each segment at its window offset. Written whole, so
/// the unit starts from its initial image whatever the guest's allocator left in the room.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DataImage {
    pub base: u64,
    pub span: u64,
    pub data: Vec<Data>,
}

/// Why [`load_unit`] refused a unit. Fail-closed: the host reports `-EFAULT` for
/// [`LoadError::OutOfWindow`] and `-EINVAL` for the rest, and nothing is installed.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum LoadError {
    /// A §7 import found no binding, or a malformed one.
    Import(ImportError),
    /// The unit's data could not be placed ([`place_loaded_unit`]).
    Link(LinkError),
    /// The unit has data of its own, and the symbol table names no place for it.
    Unplaced,
    /// The room `[base, base + span)` runs past the end of the address space, so no window holds it.
    OutOfWindow,
    /// A runnable module (not a link unit) carries data: its offsets are fixed window addresses,
    /// which a unit joining a running window would write over.
    ModuleData,
    /// A link unit declares more memory than the window it joins.
    Memory,
}

/// Link a unit a guest submits to its running window (DESIGN.md §22): bind its §7 imports against
/// `table.funcs`, and for a **link unit** (`object`, the pre-link dialect) place its data at
/// `table.place` ([`place_loaded_unit`]). A runnable module may carry no data, since its data offsets
/// are absolute. `mem_log2` is the window's declared memory. A link unit's own declaration is only
/// what it needs, as [`link`] reads it when it merges units into one window, so it must fit and the
/// unit takes the window's; a runnable module's must equal it (the caller checks, after verify).
///
/// Returns the unit, now with no import, link form or data, ready to verify; and its data image, if
/// it has data. Whether the image's room lies inside the window is the host's check, made when it
/// writes the image through the window's own accessor. The host runs this the same way for every
/// engine, so a unit is linked by one path wherever it runs (invariant 15).
pub fn load_unit(
    m: &Module,
    object: bool,
    table: &SymbolTable,
    mem_log2: Option<u8>,
) -> Result<(Module, Option<DataImage>), LoadError> {
    let mut m = resolve_imports_with(m, |name| table.funcs.get(name).copied())
        .map_err(LoadError::Import)?;
    if !object {
        return if m.data.is_empty() {
            Ok((m, None))
        } else {
            Err(LoadError::ModuleData)
        };
    }
    if m.memory.map(|mc| mc.size_log2) > mem_log2 {
        return Err(LoadError::Memory);
    }
    let shadow = m.memory.and_then(|mc| mc.shadow);
    m.memory = mem_log2.map(|size_log2| Memory { size_log2, shadow });
    let span = unit_data_span(&m);
    let own_data = span > 0
        || !m.data_exports.is_empty()
        || m.data_ptrs
            .iter()
            .any(|p| matches!(p.target, DataPtrTarget::SelfOff(_)))
        || m.funcs
            .iter()
            .flat_map(|f| &f.blocks)
            .flat_map(|b| &b.insts)
            .any(|i| matches!(i, Inst::DataSelf { .. }));
    let base = match table.place {
        Some(base) => base,
        None if !own_data => 0,
        None => return Err(LoadError::Unplaced),
    };
    if base.checked_add(span).is_none() {
        return Err(LoadError::OutOfWindow);
    }
    place_loaded_unit(&mut m, base, &table.data).map_err(LoadError::Link)?;
    let data = core::mem::take(&mut m.data);
    Ok((m, (span > 0).then_some(DataImage { base, span, data })))
}

/// Resolve a unit's **link-form data addresses** to concrete `ConstI64`s, now that the linker has
/// fixed the window layout (the data twin of [`resolve_imports_with`]'s `call.sym → call` rewrite).
/// [`Inst::DataSelf`] `{offset}` → `ConstI64(dbase + offset)` (own data). [`Inst::DataSym`]
/// `{name, addend}` → `ConstI64(addr(name) + addend)`, where `addr` comes from the merged
/// `data_tab`; an unexported name is fail-closed ([`LinkError::Unresolved`], like a missing function
/// symbol). Rewrites **1:1** in place (the result value index is unchanged), so no value
/// renumbering — the same discipline the call-symbol rewrite follows.
/// `data.top` resolves to `entry_sp` (the whole program's post-link data-stack base, the same for
/// every unit). Returns `true` if any `data.top` was rewritten, so [`link`] knows to reserve the
/// data stack above it in the merged window.
fn resolve_unit_data_addrs(
    m: &mut Module,
    dbase: u64,
    tls_base: u64,
    entry_sp: u64,
    data_tab: &alloc::collections::BTreeMap<String, u64>,
    tls_tab: &alloc::collections::BTreeMap<String, u64>,
) -> Result<bool, LinkError> {
    let mut saw_data_top = false;
    for f in &mut m.funcs {
        for b in &mut f.blocks {
            for inst in &mut b.insts {
                let addr = match inst {
                    Inst::DataSelf { offset, tls } => {
                        let base = if *tls { tls_base } else { dbase };
                        base.wrapping_add(*offset)
                    }
                    Inst::DataTop => {
                        saw_data_top = true;
                        entry_sp
                    }
                    Inst::DataSym(d) => {
                        // The name is stored as raw bytes (Copy-clone friendly); resolve it against
                        // the string-keyed symbol table. Non-UTF-8 or unexported ⇒ fail closed.
                        let key = core::str::from_utf8(&d.name).map_err(|_| {
                            LinkError::Unresolved(String::from_utf8_lossy(&d.name).into_owned())
                        })?;
                        let base = lookup_data_sym(key, d.tls, data_tab, tls_tab)?;
                        base.wrapping_add(d.addend as u64)
                    }
                    _ => continue,
                };
                *inst = Inst::ConstI64(addr as i64);
            }
        }
    }
    Ok(saw_data_top)
}

/// Apply a unit's **data-image pointer relocations** ([`Module::data_ptrs`], the data→data case):
/// for each [`DataPtr`], resolve its `target` to an absolute window address — `SelfOff(off)` →
/// `dbase + off` (own data), `Sym { name, addend }` → `addr(name) + addend` (fail-closed on an
/// unexported name) — and overwrite the 8 little-endian bytes at slot `at` in the covering data
/// segment. Called with segment offsets still **unit-local**, so `at` indexes directly into the
/// segment whose `[offset, offset+len)` contains `[at, at+8)`; a slot with no covering segment (or
/// one whose tail would run past the segment end) is fail-closed ([`LinkError::BadDataPtr`]). Clears
/// `data_ptrs` on success — the linked module carries none, mirroring the `data.sym`/`data.self`
/// rewrite that leaves no link form behind.
fn apply_unit_data_ptrs(
    m: &mut Module,
    dbase: u64,
    data_tab: &alloc::collections::BTreeMap<String, u64>,
    tls_tab: &alloc::collections::BTreeMap<String, u64>,
) -> Result<(), LinkError> {
    for p in &m.data_ptrs {
        let addr: u64 = match &p.target {
            DataPtrTarget::SelfOff(off) => dbase.wrapping_add(*off),
            DataPtrTarget::Sym { name, addend } => {
                let base = lookup_data_sym(name, false, data_tab, tls_tab)?;
                base.wrapping_add(*addend as u64)
            }
        };
        // Find the segment covering `[at, at+8)` and overwrite those 8 bytes (little-endian).
        // Untrusted unit: use checked arithmetic so a bogus offset fails closed, never panics.
        let end =
            p.at.checked_add(8)
                .ok_or(LinkError::BadDataPtr { at: p.at })?;
        // A thread-local's initializer lives in the unit's template, not its data (#1715).
        let segs = if p.tls { &mut m.tls } else { &mut m.data };
        let seg = segs.iter_mut().find(|d| {
            d.offset <= p.at
                && d.offset
                    .checked_add(d.bytes.len() as u64)
                    .is_some_and(|seg_end| end <= seg_end)
        });
        let seg = seg.ok_or(LinkError::BadDataPtr { at: p.at })?;
        let lo = (p.at - seg.offset) as usize;
        seg.bytes[lo..lo + 8].copy_from_slice(&addr.to_le_bytes());
    }
    m.data_ptrs.clear();
    Ok(())
}

/// Resolve an exported data symbol for a link-form reference: a window address from `data_tab`, or
/// for a thread-local reference (`tls`) a per-thread block offset from `tls_tab` (#1715). A name
/// exported only in the other table is [`LinkError::TlsMismatch`]; one in neither is
/// [`LinkError::Unresolved`].
pub fn lookup_data_sym(
    name: &str,
    tls: bool,
    data_tab: &alloc::collections::BTreeMap<String, u64>,
    tls_tab: &alloc::collections::BTreeMap<String, u64>,
) -> Result<u64, LinkError> {
    let (tab, other) = if tls {
        (tls_tab, data_tab)
    } else {
        (data_tab, tls_tab)
    };
    match tab.get(name) {
        Some(&v) => Ok(v),
        None if other.contains_key(name) => Err(LinkError::TlsMismatch(name.into())),
        None => Err(LinkError::Unresolved(name.into())),
    }
}

/// The byte span of a unit's thread-local template ([`Module::tls`]): the end of its last segment.
pub fn tls_span(m: &Module) -> u64 {
    m.tls
        .iter()
        .map(|d| d.offset.saturating_add(d.bytes.len() as u64))
        .max()
        .unwrap_or(0)
}

/// Deterministic per-library Global Offset Table (GOT) layout for Stage 4 compile-once PIC shared
/// libraries (`#3192`).
///
/// Computed once from a `LinkUnit`'s `Module` so `Engine::Cranelift`, `Engine::Bytecode`, and
/// `temen-jit`'s x86-64 machine-code validator agree on every GOT offset and slot index.
///
/// Flat 8-byte-aligned `[u64]` layout:
/// - `+0`  (word 0): `data_base` (`Inst::DataSelf { tls: false }`)
/// - `+8`  (word 1): `tls_base` (`Inst::DataSelf { tls: true }`)
/// - `+16` (word 2): `data_top` (`Inst::DataTop`)
/// - `+24` (word 3): `ref_func_base` (`Inst::RefFunc`, `Inst::ThreadSpawn`)
/// - `+32` (word 4): `type_base` (`CapSelfTypeId`, `CapSelfCovers`, `CallImportDyn`)
/// - `data_syms`: `[u64; data_syms.len()]` (window/TLS address per `Inst::DataSym`)
/// - `ref_syms`: `[u64; ref_syms.len()]` (`fn_table` slot per `Inst::RefSym`)
/// - `call_syms`: `[(u64, u64); call_syms.len()]` (`(code_ptr, callee_got)` per `Inst::CallSym`)
/// - `import_slots`: `[u64; num_imports]` (domain merged manifest slot per `Module::imports` entry)
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PicLayout {
    pub data_syms: Vec<(String, bool)>,
    pub ref_syms: Vec<String>,
    /// Distinct `Module::imports` indices referenced by `Inst::CallSym`, in encounter order.
    pub call_syms: Vec<u32>,
    /// Total `Module::imports.len()`.
    pub num_imports: u32,
    /// True if any function executes `Inst::DataTop`.
    pub uses_data_top: bool,
}

impl PicLayout {
    pub const OFF_DATA_BASE: i32 = 0;
    pub const OFF_TLS_BASE: i32 = 8;
    pub const OFF_DATA_TOP: i32 = 16;
    pub const OFF_REF_FUNC_BASE: i32 = 24;
    pub const OFF_TYPE_BASE: i32 = 32;
    pub const HEADER_WORDS: usize = 5;
    pub const HEADER_BYTES: usize = Self::HEADER_WORDS * 8;

    /// Build the canonical deterministic GOT layout for `m`.
    pub fn from_module(m: &Module) -> Self {
        let mut data_syms: Vec<(String, bool)> = Vec::new();
        let mut data_seen: alloc::collections::BTreeSet<(String, bool)> =
            alloc::collections::BTreeSet::new();
        let mut ref_syms: Vec<String> = Vec::new();
        let mut ref_seen: alloc::collections::BTreeSet<String> =
            alloc::collections::BTreeSet::new();
        let mut call_syms: Vec<u32> = Vec::new();
        let mut call_seen: alloc::collections::BTreeSet<u32> = alloc::collections::BTreeSet::new();
        let mut uses_data_top = false;

        for f in &m.funcs {
            for b in &f.blocks {
                for inst in &b.insts {
                    match inst {
                        Inst::DataSym(d) => {
                            let name = core::str::from_utf8(&d.name)
                                .unwrap_or_default()
                                .to_string();
                            let key = (name.clone(), d.tls);
                            if data_seen.insert(key) {
                                data_syms.push((name, d.tls));
                            }
                        }
                        Inst::RefSym { name } => {
                            let name = core::str::from_utf8(name).unwrap_or_default().to_string();
                            if ref_seen.insert(name.clone()) {
                                ref_syms.push(name);
                            }
                        }
                        Inst::CallSym(c) => {
                            if call_seen.insert(c.import) {
                                call_syms.push(c.import);
                            }
                        }
                        Inst::DataTop => uses_data_top = true,
                        _ => {}
                    }
                }
            }
        }

        Self {
            data_syms,
            ref_syms,
            call_syms,
            num_imports: m.imports.len() as u32,
            uses_data_top,
        }
    }

    #[inline]
    pub fn data_sym_word(&self, idx: usize) -> usize {
        Self::HEADER_WORDS + idx
    }

    #[inline]
    pub fn ref_sym_word(&self, idx: usize) -> usize {
        Self::HEADER_WORDS + self.data_syms.len() + idx
    }

    #[inline]
    pub fn call_sym_word(&self, idx: usize) -> usize {
        Self::HEADER_WORDS + self.data_syms.len() + self.ref_syms.len() + idx * 2
    }

    #[inline]
    pub fn import_slot_word(&self, import_idx: u32) -> usize {
        Self::HEADER_WORDS
            + self.data_syms.len()
            + self.ref_syms.len()
            + self.call_syms.len() * 2
            + import_idx as usize
    }

    #[inline]
    pub fn total_words(&self) -> usize {
        Self::HEADER_WORDS
            + self.data_syms.len()
            + self.ref_syms.len()
            + self.call_syms.len() * 2
            + self.num_imports as usize
    }

    #[inline]
    pub fn total_bytes(&self) -> u64 {
        (self.total_words() as u64) * 8
    }

    #[inline]
    pub fn data_sym_off(&self, idx: usize) -> i32 {
        (self.data_sym_word(idx) * 8) as i32
    }

    #[inline]
    pub fn ref_sym_off(&self, idx: usize) -> i32 {
        (self.ref_sym_word(idx) * 8) as i32
    }

    #[inline]
    pub fn call_sym_off(&self, idx: usize) -> i32 {
        (self.call_sym_word(idx) * 8) as i32
    }

    #[inline]
    pub fn import_slot_off(&self, import_idx: u32) -> i32 {
        (self.import_slot_word(import_idx) * 8) as i32
    }

    #[inline]
    pub fn call_syms_byte_start(&self) -> u64 {
        ((Self::HEADER_WORDS + self.data_syms.len() + self.ref_syms.len()) as u64) * 8
    }
}

/// Bitflags summarizing per-unit IR properties carried on Stage 4 PIC metadata so a pre-compiled
/// `CompiledLibrary` can be linked into any domain's `Jit` table without re-decoding IR (`#3273`).
pub mod pic_flag {
    pub const USES_REF_FUNC: u8 = 1 << 0;
    pub const USES_THREADS: u8 = 1 << 1;
    pub const USES_FIBERS: u8 = 1 << 2;
    pub const USES_SETJMP: u8 = 1 << 3;
    pub const USES_DATA_SELF: u8 = 1 << 4;
    pub const USES_TLS_SELF: u8 = 1 << 5;
}

/// Scan `m`'s function bodies once and summarize its [`pic_flag`] properties.
pub fn pic_unit_flags(m: &Module) -> u8 {
    let mut flags = 0u8;
    for f in &m.funcs {
        for b in &f.blocks {
            for inst in &b.insts {
                match inst {
                    Inst::RefFunc { .. } => flags |= pic_flag::USES_REF_FUNC,
                    Inst::ThreadSpawn { .. } => {
                        flags |= pic_flag::USES_REF_FUNC | pic_flag::USES_THREADS;
                    }
                    Inst::ContNew { .. } | Inst::ContResume { .. } | Inst::Suspend { .. } => {
                        flags |= pic_flag::USES_FIBERS;
                    }
                    Inst::SetJmp { .. } | Inst::LongJmp { .. } => {
                        flags |= pic_flag::USES_SETJMP;
                    }
                    Inst::DataSelf { tls: true, .. } => {
                        flags |= pic_flag::USES_DATA_SELF | pic_flag::USES_TLS_SELF;
                    }
                    Inst::DataSelf { tls: false, .. } => flags |= pic_flag::USES_DATA_SELF,
                    _ => {}
                }
            }
        }
    }
    flags
}

/// Relocate one compiled PIC library's initial `data` and `tls` segments for a domain link without
/// touching any code (the code reads `LibraryGot` instead of baked constants). Reuses the exact
/// `apply_unit_data_ptrs` and `apply_unit_data_funcrefs` rules as [`link`] (Invariant 15).
#[allow(clippy::too_many_arguments)]
pub fn relocate_pic_data(
    data: &[Data],
    tls: &[Data],
    data_ptrs: &[DataPtr],
    data_funcrefs: &[DataFuncref],
    data_funcref_slots: &[u64],
    dbase: u64,
    fbase: FuncIdx,
    data_tab: &alloc::collections::BTreeMap<String, u64>,
    tls_tab: &alloc::collections::BTreeMap<String, u64>,
    funcs_tab: &alloc::collections::BTreeMap<String, FuncIdx>,
) -> Result<(Vec<Data>, Vec<Data>), LinkError> {
    let mut scratch = Module {
        data: data.to_vec(),
        tls: tls.to_vec(),
        data_ptrs: data_ptrs.to_vec(),
        data_funcrefs: data_funcrefs.to_vec(),
        data_funcref_slots: data_funcref_slots.to_vec(),
        ..Module::default()
    };
    apply_unit_data_ptrs(&mut scratch, dbase, data_tab, tls_tab)?;
    let _ = apply_unit_data_funcrefs(&mut scratch, funcs_tab, fbase)?;
    for d in &mut scratch.data {
        d.offset += dbase;
    }
    Ok((scratch.data, scratch.tls))
}

/// Apply a unit's **data-image funcref relocations** ([`Module::data_funcrefs`], the data→code
/// case): for each [`DataFuncref`], resolve `name` to its merged funcidx via `funcs_tab` (fail-closed
/// [`LinkError::Unresolved`] if unexported) and write it as a 4-byte little-endian `i32` into the
/// covering data segment — the value `ref.func name` yields. A slot the unit already holds
/// ([`Module::data_funcref_slots`]: a module linked before, or a pointer to one of the unit's own
/// functions) is rewritten shifted by the unit's `fbase`. A slot not covered by a segment (or one
/// whose 4 bytes run past a segment end) fails closed ([`LinkError::BadDataPtr`]). Clears both
/// lists and returns every slot written, unit-local and ascending — the linked module records them
/// (#1830) where `data_ptrs` leaves nothing.
fn apply_unit_data_funcrefs(
    m: &mut Module,
    funcs_tab: &alloc::collections::BTreeMap<String, FuncIdx>,
    fbase: FuncIdx,
) -> Result<Vec<u64>, LinkError> {
    // A slot the unit already holds names one of its own functions: it shifts with the unit's
    // functions, as `offset_func_indices` shifts its code.
    let held: Vec<(u64, FuncIdx)> = m
        .data_funcref_slots
        .iter()
        .zip(data_funcref_targets(m))
        .map(|(&at, f)| Ok((at, f.ok_or(LinkError::BadDataPtr { at })? + fbase)))
        .collect::<Result<_, LinkError>>()?;
    let resolved = m.data_funcrefs.iter().map(|r| {
        let func = *funcs_tab
            .get(r.name.as_str())
            .ok_or_else(|| LinkError::Unresolved(r.name.clone()))?;
        Ok((r.at, func))
    });
    let mut slots = Vec::with_capacity(held.len() + m.data_funcrefs.len());
    for bake in held.into_iter().map(Ok).chain(resolved) {
        let (at, func) = bake?;
        let end = at.checked_add(4).ok_or(LinkError::BadDataPtr { at })?;
        let seg = m
            .data
            .iter_mut()
            .rev() // the last segment laid over the slot is the one its bytes come from
            .find(|d| {
                d.offset <= at
                    && d.offset
                        .checked_add(d.bytes.len() as u64)
                        .is_some_and(|seg_end| end <= seg_end)
            })
            .ok_or(LinkError::BadDataPtr { at })?;
        let lo = (at - seg.offset) as usize;
        seg.bytes[lo..lo + 4].copy_from_slice(&func.to_le_bytes());
        slots.push(at);
    }
    m.data_funcrefs.clear();
    m.data_funcref_slots.clear();
    slots.sort_unstable();
    slots.dedup();
    Ok(slots)
}

/// Add `offset` to every **static function index** in `m` (the merged-module reindex): `call`,
/// `ref.func`, `thread.spawn`, and the `return_call` terminator. `call.dyn`/`cont.*` dispatch on
/// runtime funcref *values*, not static indices, so they are untouched. `call.import` carries an
/// import index (not a function index) and is likewise untouched — it is resolved separately.
/// Add `offset` to every **type-section index** carried by an instruction (`call.import`
/// dynamic mode, `self.type_id`, `self.covers`) — the merged-module type reindex.
/// Section-level references (`ImportShape`, `ImplExport::interface`, interface elements) are
/// remapped where their sections merge, not here.
fn offset_type_indices(m: &mut Module, offset: u32) {
    if offset == 0 {
        return;
    }
    for f in &mut m.funcs {
        for b in &mut f.blocks {
            for inst in &mut b.insts {
                match inst {
                    Inst::CapSelfTypeId { ty } | Inst::CapSelfCovers { ty, .. } => *ty += offset,
                    // FuncType interning (#922): a call variant's `sig`/`ty` names an entry in the
                    // unit's own type section, which the linker concatenates at `offset` — reindex
                    // it alongside the interface refs so it resolves in the merged type section.
                    Inst::CallIndirect(c) => c.ty += offset,
                    Inst::CapCall(c) => c.sig += offset,
                    Inst::CallImport(c) => c.sig += offset,
                    Inst::CallSym(c) => c.sig += offset,
                    // `call.import.dyn` carries both an interface ref (`ty`) and the interned sig.
                    Inst::CallImportDyn(c) => {
                        c.ty += offset;
                        c.sig += offset;
                    }
                    _ => {}
                }
            }
            if let Terminator::ReturnCallIndirect { ty, .. } = &mut b.term {
                *ty += offset;
            }
        }
    }
}

fn offset_func_indices(m: &mut Module, offset: u32) {
    if offset == 0 {
        return;
    }
    for f in &mut m.funcs {
        for b in &mut f.blocks {
            for inst in &mut b.insts {
                match inst {
                    Inst::Call { func, .. }
                    | Inst::RefFunc { func }
                    | Inst::ThreadSpawn { func, .. } => *func += offset,
                    _ => {}
                }
            }
            if let Terminator::ReturnCall { func, .. } = &mut b.term {
                *func += offset;
            }
        }
    }
    // Named exports, impl-export ops, and function-indexed debug info point at funcidxs too, so
    // they shift with the functions. ([`link`] merges impl surfaces and debug info from the
    // *original* unit modules, so this only serves whole-module shifts like
    // [`synth_manifest_start`]'s prepend — never double-applies there.)
    for e in &mut m.exports {
        e.func += offset;
    }
    for e in &mut m.impl_exports {
        for f in &mut e.ops {
            *f += offset;
        }
    }
    if let Some(di) = &mut m.debug_info {
        for l in &mut di.locs {
            l.func += offset;
        }
        for v in &mut di.vars {
            if v.func != GLOBAL_SCOPE {
                v.func += offset;
            }
        }
        for n in &mut di.func_names {
            n.func += offset;
        }
    }
    // A function index the data image holds at a slot [`link`] recorded (#1830) is a funcidx too: it
    // shifts like `ref.func`, rewritten in every segment that lays the slot's bytes down. (Inside
    // `link` the unit's list is empty by now; its slots were written already global.)
    let targets = data_funcref_targets(m);
    for (&at, target) in m.data_funcref_slots.iter().zip(targets) {
        let Some(func) = target else {
            continue; // an unlaid slot, which the verifier rejects
        };
        for (b, byte) in (func + offset).to_le_bytes().into_iter().enumerate() {
            let x = at + b as u64;
            for d in &mut m.data {
                if x >= d.offset && x < d.offset + d.bytes.len() as u64 {
                    d.bytes[(x - d.offset) as usize] = byte;
                }
            }
        }
    }
}

/// What [`stub_unreachable_funcs`] did.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct StubbedFuncs {
    /// How many function bodies were replaced by a trap (`0` ⇒ the module is unchanged).
    pub stubbed: usize,
}

/// Why [`stub_unreachable_funcs`] declined.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum GcError {
    /// The module still carries unresolved data-image funcref relocations ([`Module::data_funcrefs`]):
    /// a unit, not a linked module, whose data will name functions this pass cannot see yet. Declines,
    /// changing nothing. A [`link`]ed module records the functions its data image names
    /// ([`Module::data_funcref_slots`]), and they are roots.
    DataFuncrefs,
    /// A root, or a call target, was out of range — the verifier's job, not this pass's.
    BadRoot(FuncIdx),
    /// A [`Module::data_funcref_slots`] entry the data image does not lay down — likewise the
    /// verifier's.
    BadDataFuncref,
}

/// The function index each of `m`'s [`Module::data_funcref_slots`] holds in its initial image: the
/// four bytes at the slot as instantiation lays the data segments down, in order, each over the
/// last. `None` for a slot whose bytes the segments do not all cover.
pub fn data_funcref_targets(m: &Module) -> Vec<Option<FuncIdx>> {
    let slots = &m.data_funcref_slots;
    let mut bytes = alloc::vec![[0u8; 4]; slots.len()];
    let mut laid = alloc::vec![0u8; slots.len()]; // which of each slot's bytes a segment wrote
    for d in &m.data {
        let end = d.offset.saturating_add(d.bytes.len() as u64);
        // The slots this segment overlaps, `[at, at + 4)` against `[offset, end)`: they start at the
        // first slot ending past `offset` (slots ascend; an unsorted list reads as unlaid).
        let first = slots.partition_point(|&at| at.saturating_add(4) <= d.offset);
        for (k, &at) in slots.iter().enumerate().skip(first) {
            if at >= end {
                break;
            }
            for (b, byte) in bytes[k].iter_mut().enumerate() {
                let x = at.saturating_add(b as u64);
                if x >= d.offset && x < end {
                    *byte = d.bytes[(x - d.offset) as usize];
                    laid[k] |= 1 << b;
                }
            }
        }
    }
    bytes
        .iter()
        .zip(&laid)
        .map(|(b, &l)| (l == 0b1111).then(|| u32::from_le_bytes(*b)))
        .collect()
}

/// The functions `m` hands out as values: every `ref.func` operand, and every index its data image
/// holds ([`Module::data_funcref_slots`]). These are the functions a `call.dyn` can select without a
/// forged index (§3c), so an analysis of indirect calls reads this set, never `ref.func` alone.
pub fn taken_funcs(m: &Module) -> Vec<bool> {
    let mut taken = alloc::vec![false; m.funcs.len()];
    let refs = m
        .funcs
        .iter()
        .flat_map(|f| f.blocks.iter().flat_map(|b| &b.insts))
        .filter_map(|x| match x {
            Inst::RefFunc { func } => Some(*func),
            _ => None,
        });
    for f in refs.chain(data_funcref_targets(m).into_iter().flatten()) {
        if let Some(t) = taken.get_mut(f as usize) {
            *t = true;
        }
    }
    taken
}

/// The functions reachable from `roots`: `out[f]` is whether a direct edge path leads from a root
/// to `f`. The edges are [`Inst::Call`], [`Inst::RefFunc`], [`Inst::ThreadSpawn`] and
/// [`Terminator::ReturnCall`] — the set [`offset_func_indices`] rewrites, and the two must stay in
/// step. An indirect call names no function, so it is no edge: a caller asking what code can run
/// treats one as reaching anything. Link-time dead-code elimination ([`stub_unreachable_funcs`])
/// and the bytecode engine's serve-handler closure (#744) both walk this. `Err(BadRoot)` for a root
/// or target out of range — the verifier's job, not this walk's.
pub fn reachable_funcs(
    m: &Module,
    roots: impl IntoIterator<Item = FuncIdx>,
) -> Result<Vec<bool>, GcError> {
    reachable_in(&m.funcs, roots)
}

/// [`reachable_funcs`] over `funcs` alone: what a caller holding a module's functions without the
/// module asks (the JIT's child compile, [`seams::handler_never_parks`]).
pub fn reachable_in(
    funcs: &[Func],
    roots: impl IntoIterator<Item = FuncIdx>,
) -> Result<Vec<bool>, GcError> {
    fn push(f: FuncIdx, live: &mut [bool], work: &mut Vec<FuncIdx>) -> Result<(), GcError> {
        let seen = live.get_mut(f as usize).ok_or(GcError::BadRoot(f))?;
        if !*seen {
            *seen = true;
            work.push(f);
        }
        Ok(())
    }
    let mut live = alloc::vec![false; funcs.len()];
    let mut work: Vec<FuncIdx> = Vec::new();
    for f in roots {
        push(f, &mut live, &mut work)?;
    }
    while let Some(f) = work.pop() {
        for b in &funcs[f as usize].blocks {
            for inst in &b.insts {
                if let Inst::Call { func, .. }
                | Inst::RefFunc { func }
                | Inst::ThreadSpawn { func, .. } = inst
                {
                    push(*func, &mut live, &mut work)?;
                }
            }
            if let Terminator::ReturnCall { func, .. } = &b.term {
                push(*func, &mut live, &mut work)?;
            }
        }
    }
    Ok(live)
}

/// **Replace the body of every function nothing can reach with a trap** — link-time dead-code
/// elimination (#1407).
///
/// [`link`] merges whole modules: every function of a library unit lands in the linked program
/// whether or not anything reaches it. A program that calls only `printf` still carries the seeded
/// libc's `<string.h>` and the whole series-based libm — weight every launch pays to verify and
/// bytecode-compile. This is the reachability walk that empties them: the cross-unit twin of what
/// chibicc's own `mark_live` does *within* a translation unit.
///
/// # Why it stubs instead of removing
///
/// **Function indices are observable.** `call.indirect` masks an `i32` into the domain's dispatch
/// table, whose slot `i` *is* funcidx `i` ([`DomainTable::new`]'s natural prefix), padded to a power
/// of two. A `funcref` is "just the function index as an `i32`" and deliberately forgeable (§3c), so
/// an index can arrive from arithmetic or a literal, not only from [`Inst::RefFunc`]. Removing
/// functions would renumber the table *and shrink the mask*: an index that selected one function
/// would select another. Safety would survive — the slot's signature re-check and the trapping
/// padding are what make a forged index inert — but **behaviour would not**, and a program whose
/// indirect call silently retargets is exactly the failure this pass must not introduce.
///
/// Keeping every index and emptying the dead bodies preserves the table exactly: a `ref.func`-derived
/// call lands where it always did, and a forged index that happens to select an unreachable function
/// now traps rather than executing code nothing could reach — strictly safer than before. It also
/// means there is no renumbering at all: no index map, nothing for a caller to remap, and no way for
/// an unhandled funcidx-bearing form to cause a silent miscompile.
///
/// The saving is the bodies, which is where the cost was: verify and bytecode-compile walk a
/// one-block trap instead of a function.
///
/// # Roots and edges
///
/// Roots are the module's addressable surface — every [`Module::exports`] entry and every
/// [`ImplExport`] op — the functions its data image names ([`data_funcref_targets`], a static
/// initializer's function pointer: live from the start, like the data), plus `extra_roots`, for a
/// funcidx the caller invokes directly (the entry it is about to hand [`synth_manifest_start`], say).
/// Edges are [`reachable_funcs`]'. A [`Inst::CallImport`] names an import slot, not a function, so
/// it is not an edge; a [`Inst::CallIndirect`] names no function at all, which is the whole reason
/// indices are preserved.
pub fn stub_unreachable_funcs(
    m: &mut Module,
    extra_roots: &[FuncIdx],
) -> Result<StubbedFuncs, GcError> {
    if !m.data_funcrefs.is_empty() {
        return Err(GcError::DataFuncrefs);
    }
    // --- mark ---------------------------------------------------------------------------------
    let data_roots: Vec<FuncIdx> = data_funcref_targets(m)
        .into_iter()
        .collect::<Option<_>>()
        .ok_or(GcError::BadDataFuncref)?;
    let roots = m
        .exports
        .iter()
        .map(|e| e.func)
        .chain(m.impl_exports.iter().flat_map(|e| e.ops.iter().copied()))
        .chain(data_roots)
        .chain(extra_roots.iter().copied());
    let live = reachable_funcs(m, roots)?;
    // --- stub ---------------------------------------------------------------------------------
    let mut stubbed = 0;
    for (i, f) in m.funcs.iter_mut().enumerate() {
        if live[i] {
            continue;
        }
        f.blocks = trap_body(&f.params);
        stubbed += 1;
    }
    if stubbed == 0 {
        return Ok(StubbedFuncs { stubbed: 0 });
    }
    // A stubbed function's debug info describes instructions that no longer exist: a stepper would
    // resolve a stop inside it to a stale line, and a variable to a stale slot. Drop it. Indices do
    // not move, so nothing else is rewritten — the surviving entries are already correct.
    if let Some(di) = &mut m.debug_info {
        di.locs.retain(|l| live[l.func as usize]);
        di.vars
            .retain(|v| v.func == GLOBAL_SCOPE || live[v.func as usize]);
        di.func_names.retain(|nm| live[nm.func as usize]);
    }
    Ok(StubbedFuncs { stubbed })
}

/// **Demote** non-entry-point exports to diagnostic names (#907, the `.dynsym`/`.symtab` split — the
/// `temen-strip` packaging step). Translate exports *every* defined function by its symbol name, so a
/// shipped `.temen` carries thousands of export entries nothing ever resolves; only the ones in `keep`
/// (plus, always, `_start`, the powerbox-entry *marker* ([`is_named_powerbox_entry`]), and
/// `_child`, where the host's child image of the program starts ([`CHILD_EXPORT`])) are semantic.
/// Each export not kept is removed from [`Module::exports`] and its name recorded in
/// [`DebugInfo::func_names`] instead — the strippable, verifier-ignored §6 name waist that
/// backtraces and the wasm-JIT emitter's name section already read — so demotion changes **no**
/// diagnostic output, only what [`Module::resolve_export`] can reach. An existing `func_names` entry
/// (a `-g` source name) is never overwritten. Returns the number of exports demoted.
///
/// Only sound as an explicit **per-artifact** choice: an embedder that calls a function by its
/// export name (a reactor's `tick`, say) names it in `keep`, and a linking artifact must keep
/// everything it publishes.
pub fn demote_exports(module: &mut Module, keep: &[&str]) -> usize {
    // `_start` (the powerbox-entry marker) and `_child` (#2219: the host builds the program's child
    // image from it) are semantics the host resolves — always kept, never demotable to a diagnostic
    // name. (#1094: the `__null_guard` marker is retired; the NULL guard is unconditional now, so
    // no export needs preserving for it — a stale one in an old asset is inert.)
    let semantic = |name: &str| name == "_start" || name == CHILD_EXPORT;
    let kept: Vec<Export> = module
        .exports
        .iter()
        .filter(|e| semantic(&e.name) || keep.contains(&e.name.as_str()))
        .cloned()
        .collect();
    let demoted: Vec<FuncName> = module
        .exports
        .iter()
        .filter(|e| !semantic(&e.name) && !keep.contains(&e.name.as_str()))
        .map(|e| FuncName {
            func: e.func,
            name: e.name.clone(),
        })
        .collect();
    let n = demoted.len();
    if n == 0 {
        return 0;
    }
    module.exports = kept;
    let di = module.debug_info.get_or_insert_with(Default::default);
    let named: alloc::collections::BTreeSet<u32> = di.func_names.iter().map(|f| f.func).collect();
    di.func_names
        .extend(demoted.into_iter().filter(|f| !named.contains(&f.func)));
    n
}

/// What [`keep_entries`] did.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct KeptEntries {
    /// Exports moved to diagnostic names ([`demote_exports`]).
    pub demoted: usize,
    /// Function bodies emptied, because nothing kept can reach them ([`stub_unreachable_funcs`]).
    pub stubbed: usize,
}

/// A shipped image's **entry points, and only the code they reach** (#2790): [`demote_exports`]
/// keeps the exports named in `keep` (with `_start` and `_child`, always), then
/// [`stub_unreachable_funcs`] empties every function that those, the data image's function pointers
/// and the module's `ref.func`s cannot reach. Function 0 is a root too: a host that names no entry
/// runs it.
///
/// Translate exports every function it defines, so every function is a root and no code is ever
/// dead; demoting first is what lets the reachability walk find the code nothing calls. Indices do
/// not move ([`stub_unreachable_funcs`] says why), so a function pointer keeps selecting the function
/// it did. Only sound per artifact, as [`demote_exports`] is: `keep` names every export a host
/// looks up (a reactor's `tick`, a warm snapshot's `warmup` and `eval_run`).
pub fn keep_entries(m: &mut Module, keep: &[&str]) -> Result<KeptEntries, GcError> {
    let demoted = demote_exports(m, keep);
    let entry: &[FuncIdx] = if m.funcs.is_empty() { &[] } else { &[0] };
    let StubbedFuncs { stubbed } = stub_unreachable_funcs(m, entry)?;
    Ok(KeptEntries { demoted, stubbed })
}

/// The body of a function nothing reaches: one diverging block with the function's parameters. The
/// signature stays (the table's slot check reads it), so the only way to arrive is a forged index,
/// and arriving traps. What [`stub_unreachable_funcs`] leaves, and what [`link`] copies in place of
/// a function a unit's `live` mask excludes ([`LinkUnitRef::live`]).
fn trap_body(params: &[ValType]) -> Vec<Block> {
    alloc::vec![Block {
        parent: 0,
        captures: vec![],
        params: params.to_vec(),
        insts: Vec::new(),
        term: Terminator::Unreachable,
    }]
}

/// The [`Module::imports`] slot an instruction names, if it names one.
///
/// The **single definition** of "which IR forms carry an index into the import table" — the import
/// twin of the edge set [`offset_func_indices`] and [`reachable_funcs`] share. Every pass that
/// renumbers or counts import references goes through here, so adding an import-bearing form is one
/// edit rather than a hunt (INVARIANTS #15): miss a site and the failure is a silently mis-dispatched
/// capability call, the #1524 shape.
fn import_slot_mut(inst: &mut Inst) -> Option<&mut u32> {
    match inst {
        Inst::CallSym(c) => Some(&mut c.import),
        Inst::CallImport(c) => Some(&mut c.import),
        Inst::ImportAttach { import, .. } => Some(import),
        _ => None,
    }
}

/// What [`prune_unused_imports`] did.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct PrunedImports {
    /// How many manifest slots were dropped (`0` ⇒ the module is unchanged).
    pub pruned: usize,
}

/// **Drop every manifest import nothing reaches, and renumber the rest** (#1629) — the import-table
/// twin of [`stub_unreachable_funcs`], and the pass that makes a linked program's manifest describe
/// *the program* rather than the libraries it happened to link against.
///
/// [`link`] publishes every unit's imports in the merged table whether or not anything in the linked
/// program can reach them. [`stub_unreachable_funcs`] then empties the dead *bodies* — but the import
/// rows those bodies were the only users of survive, so a program that links a graphics library it
/// never calls still declares `fb_present`/`fb_poll` in its manifest. That is the opposite of what the
/// powerbox is for: [`Module::imports`] is the answer to "what capabilities does this need", and an
/// embedder reading it cannot tell "wants a framebuffer" from "linked against something that has one".
/// Downstream it is load-bearing, not cosmetic — c_interpret routes a program to its fast release
/// runner only when every declared cap is served, so one unreachable row silently took the fast path
/// away from every lesson (theSherwood/c_interpret#35).
///
/// # Why it renumbers where the function DCE would not
///
/// [`stub_unreachable_funcs`] keeps dead functions precisely because a funcidx is **forgeable**: it
/// can arrive at `call.indirect` from arithmetic, so renumbering would silently retarget a call. An
/// import index is the opposite — it is an **immediate**, never a value. No instruction computes one,
/// there is no indirect dispatch through the manifest, and nothing bakes one into the data image (the
/// data→code case is funcidx-only, [`Module::data_funcrefs`]). So the complete set of references is
/// the one [`import_slot_mut`] names, the remap is exact, and the table can actually shrink. That is
/// also why this needs no `data_funcrefs` gate, unlike the function pass.
///
/// # Order
///
/// Run it **after** [`stub_unreachable_funcs`]: a dead function's body still names its imports until
/// the body is emptied, so pruning first would keep every row the DCE is about to orphan. Run alone
/// on a module that has not been DCE'd and it is very nearly a no-op, which is the honest outcome —
/// every row really is reachable.
///
/// Declines (changing nothing) if any reference is out of range — renumbering around a broken index
/// is the verifier's problem to report, not this pass's to paper over.
pub fn prune_unused_imports(m: &mut Module) -> PrunedImports {
    let n = m.imports.len();
    if n == 0 {
        return PrunedImports { pruned: 0 };
    }
    let mut used = alloc::vec![false; n];
    for f in &mut m.funcs {
        for b in &mut f.blocks {
            for inst in &mut b.insts {
                if let Some(slot) = import_slot_mut(inst) {
                    match used.get_mut(*slot as usize) {
                        Some(u) => *u = true,
                        // Out of range: fail closed, leave the module exactly as it was.
                        None => return PrunedImports { pruned: 0 },
                    }
                }
            }
        }
    }
    let pruned = used.iter().filter(|u| !**u).count();
    if pruned == 0 {
        return PrunedImports { pruned: 0 };
    }
    // Survivors keep their relative order, so a host that binds by position sees the same sequence
    // with the dead rows removed — and one that binds by name (the manifest's own contract) is
    // unaffected either way.
    let mut remap = alloc::vec![0u32; n];
    let mut next = 0u32;
    for (i, &u) in used.iter().enumerate() {
        if u {
            remap[i] = next;
            next += 1;
        }
    }
    for f in &mut m.funcs {
        for b in &mut f.blocks {
            for inst in &mut b.insts {
                if let Some(slot) = import_slot_mut(inst) {
                    *slot = remap[*slot as usize];
                }
            }
        }
    }
    let mut i = 0;
    m.imports.retain(|_| {
        let keep = used[i];
        i += 1;
        keep
    });
    PrunedImports { pruned }
}

/// **Drop every block parameter no path carries to a use**, in every function of `m`, with the
/// matching argument on every edge into it (#1831).
///
/// A parameter is **live** when an instruction or its block's terminator uses it — a branch
/// condition, a table index, a return or tail-call operand — or when an edge passes it into a live
/// parameter of a successor: a backward fixpoint over the CFG, so a value threaded around a loop and
/// never read dies with the loop. The entry block's parameters are the function signature and are
/// never dropped.
///
/// Values are block-local, so a value used far from its definition must be threaded through every
/// block between; that much is the form. But the "locals as block parameters" frontends (temen-leng,
/// chibicc's `codegen_ir`) thread **every** local through **every** block, and most of what they
/// thread is dead where it is threaded — 90% of nimony's 3.8M parameters. Every engine pays for the
/// dead ones: the interpreters copy them on each branch, and Cranelift's register allocator spent two
/// minutes on one lexer that carried 576,689 of them, 14,349 live.
///
/// Semantics-preserving: nothing dropped is read. The output verifies wherever the input did.
/// Instructions don't move, so line locations stay put, and value-keyed debug locations follow
/// their values (a variable dead in a block loses its entry there).
pub fn prune_block_params(m: &mut Module) {
    for (i, f) in m.funcs.iter_mut().enumerate() {
        let live = live_block_params(&mut f.blocks);
        if live.iter().all(|l| l.iter().all(|&x| x)) {
            continue;
        }
        let moves = dropped_params_moves(&f.blocks, &live);
        f.blocks = drop_block_params(core::mem::take(&mut f.blocks), &live);
        if let Some(di) = &mut m.debug_info {
            moves.remap_debug(di, i as FuncIdx);
        }
    }
}

/// [`prune_block_params`] for one function's blocks, debug info aside — the form an optimizer's
/// fixpoint runs (temen-opt drops debug info anyway).
pub fn prune_dead_block_params(mut blocks: Vec<Block>) -> Vec<Block> {
    let live = live_block_params(&mut blocks);
    drop_block_params(blocks, &live)
}

/// Which block parameters are live (see [`prune_block_params`]): `live[b][p]` for parameter `p` of
/// block `b`. Takes the blocks mutably only to read their operands through the one exhaustive
/// visitor ([`Inst::for_each_operand_mut`]); nothing is changed.
fn live_block_params(blocks: &mut [Block]) -> Vec<Vec<bool>> {
    let mut live: Vec<Vec<bool>> = blocks.iter().map(|b| vec![false; b.params.len()]).collect();
    // A param another block captures is read there.
    for blk in blocks.iter() {
        for &(a, v) in &blk.captures {
            if let Some(l) = live.get_mut(a as usize).and_then(|l| l.get_mut(v as usize)) {
                *l = true;
            }
        }
    }
    for (b, blk) in blocks.iter_mut().enumerate() {
        let np = blk.params.len() as ValIdx;
        let mut mark = |v: &mut ValIdx| {
            if *v < np {
                live[b][*v as usize] = true;
            }
        };
        for inst in &mut blk.insts {
            inst.for_each_operand_mut(&mut mark);
        }
        match &mut blk.term {
            Terminator::Br { .. } => {}
            Terminator::BrIf { cond, .. } => mark(cond),
            Terminator::BrTable { idx, .. } => mark(idx),
            t => t.for_each_operand_mut(&mut mark),
        }
    }
    if let Some(entry) = live.first_mut() {
        entry.fill(true);
    }
    let mut changed = true;
    while changed {
        changed = false;
        for (b, blk) in blocks.iter().enumerate() {
            let np = blk.params.len() as ValIdx;
            for (succ, args) in blk.term.edges() {
                for (j, &a) in args.iter().enumerate() {
                    let flows = live.get(succ as usize).and_then(|s| s.get(j)) == Some(&true);
                    if a < np && flows && !live[b][a as usize] {
                        live[b][a as usize] = true;
                        changed = true;
                    }
                }
            }
        }
    }
    live
}

/// Drop the parameters `live` does not mark, and their arguments on every edge into them.
fn drop_block_params(blocks: Vec<Block>, live: &[Vec<bool>]) -> Vec<Block> {
    blocks
        .into_iter()
        .zip(live)
        .map(|(mut blk, keep)| {
            // Edge arguments first: one can be a dead parameter of this very block, passed on to a
            // dead one; once they are gone nothing references a dead parameter.
            blk.term.retain_edge_args(|succ, j| live[succ as usize][j]);
            // A capture follows its value down past the dropped params of its block.
            for (a, v) in &mut blk.captures {
                *v = moved_value(&live[*a as usize], *v).expect("a captured parameter is live");
            }
            if keep.iter().all(|&k| k) {
                return blk;
            }
            let mut params = Vec::with_capacity(blk.params.len());
            for (&t, &k) in blk.params.iter().zip(keep) {
                if k {
                    params.push(t);
                }
            }
            blk.params = params;
            let mut to = |v: &mut ValIdx| {
                *v = moved_value(keep, *v).expect("a dropped parameter is never read");
            };
            for inst in &mut blk.insts {
                inst.for_each_operand_mut(&mut to);
            }
            blk.term.for_each_operand_mut(&mut to);
            blk
        })
        .collect()
}

/// Where block-local value `v` went when [`drop_block_params`] dropped the block's dead
/// parameters (`keep`): a kept parameter moves down past the dropped ones before it, an instruction
/// result down by all of them, and a dropped parameter is gone (`None`).
fn moved_value(keep: &[bool], v: ValIdx) -> Option<ValIdx> {
    match keep.get(v as usize) {
        Some(true) => Some(keep[..v as usize].iter().filter(|&&k| k).count() as ValIdx),
        Some(false) => None,
        None => Some(v - keep.iter().filter(|&&k| !k).count() as ValIdx),
    }
}

/// Where [`drop_block_params`] moves each block's values, so debug info can follow them
/// ([`Moves::remap_debug`]): a kept parameter down past the dropped ones before it, a capture and
/// an instruction result down by all of them.
fn dropped_params_moves(blocks: &[Block], live: &[Vec<bool>]) -> Moves {
    Moves::new(
        blocks
            .iter()
            .zip(live)
            .enumerate()
            .map(|(b, (blk, keep))| {
                let inputs = (0..blk.inputs() as ValIdx)
                    .map(|v| moved_value(keep, v))
                    .collect();
                let kept = keep.iter().filter(|&&k| k).count() + blk.captures.len();
                (Some(b as BlockIdx), inputs, kept as ValIdx)
            })
            .collect(),
    )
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
pub mod dominance;
pub mod frame_layout;
pub mod handles;
pub mod immediates;
pub mod par;
pub mod seams;
pub mod thaw;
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
    use super::durable_abi as d;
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

    /// #2518: a region header holds its context's own words and, in context 0's, the arena's control
    /// words, each naturally aligned, clear of the others and below the frames; an arena with no
    /// regions has no control words.
    #[test]
    fn a_region_header_holds_its_words_apart() {
        let a = d::ShadowArena::new(1 << 13, 1 << 14);
        let words: [(&str, Option<u64>, u64); 7] = [
            ("shadow SP", Some(a.region_base(0)), d::SHADOW_SP_WORD_LEN),
            ("thaw state", Some(a.thaw_state_off(0)), 4),
            (
                "re-issue",
                Some(a.region_base(0) + d::REISSUE_IN_REGION_OFF),
                4,
            ),
            ("freeze", a.freeze_word(), 4),
            ("quiesce", a.quiesce_flag(), 1),
            ("fiber countdown", a.fiber_countdown(), 8),
            ("back-edge countdown", a.backedge_countdown(), 8),
        ];
        let words = words.map(|(n, o, l)| (n, o.expect("a one-region arena has every word"), l));
        for (i, &(n, o, l)) in words.iter().enumerate() {
            assert_eq!(o % l, 0, "{n} is aligned");
            assert!(o + l <= a.frame_base(0), "{n} runs into the frames");
            for &(m, p, k) in &words[i + 1..] {
                assert!(o + l <= p || p + k <= o, "{n} overlaps {m}");
            }
        }
        let e = d::ShadowArena::EMPTY;
        assert_eq!(
            (
                e.freeze_word(),
                e.quiesce_flag(),
                e.fiber_countdown(),
                e.backedge_countdown()
            ),
            (None, None, None, None),
            "no arena, no control words"
        );
    }

    /// #2426: a declared arena fences the pages it lies on, at any host page size, and nothing else
    /// (#2518: the control words are in it); an undeclared one fences nothing.
    #[test]
    fn an_arena_fences_its_runtimes_pages() {
        let arena = d::ShadowArena::new(1 << 17, 1 << 18);
        let fenced =
            |page: u64, at: u64, len: u64| arena.fences(at / page, (at + len - 1) / page, page);
        let g = POWERBOX_NULL_GUARD;
        for page in [1 << 12, 1 << 14] {
            assert!(fenced(page, 1 << 17, page) && fenced(page, (1 << 18) - page, page));
            assert!(
                fenced(page, (1 << 17) - page, 2 * page),
                "a span straddling into the arena"
            );
            assert!(!fenced(page, (1 << 17) - page, page) && !fenced(page, 1 << 18, page));
            assert!(
                !fenced(page, g, page),
                "the page above the NULL guard is the guest's"
            );
            assert!(!d::ShadowArena::EMPTY.fences(0, u64::MAX / page, page));
        }
        assert!(fenced(1 << 16, 1 << 17, 1 << 16) && !fenced(1 << 16, 1 << 16, 1 << 16));
    }

    /// #2878: fibers take contexts up from 1, vCPUs the highest free one above every fiber slot, and
    /// neither pool is handed a region past the arena or one the other pool holds.
    #[test]
    fn shadow_contexts_keep_the_pools_apart_and_inside_the_arena() {
        // Eight regions: the root's (0) and contexts 1..=7.
        let arena = d::ShadowArena::new(1 << 16, (1 << 16) + 8 * d::DEFAULT_SHADOW_STRIDE);
        assert_eq!(arena.ctx_ceiling(), 7);
        let mut c = d::ShadowContexts::default();
        // With no vCPU live, fiber slots 0..=6 (contexts 1..=7) fit and slot 7 (context 8) is past
        // the arena.
        assert!((0..7).all(|s| c.fiber_fits(arena, s)));
        assert!(!c.fiber_fits(arena, 7) && !c.fiber_fits(arena, usize::MAX));
        // vCPUs grow down, above the fiber slots already handed out.
        assert_eq!(c.reserve(arena, 2), Some(7));
        assert_eq!(c.reserve(arena, 2), Some(6));
        // A fiber must stay below the lowest live vCPU context (6): slots 0..=4 fit, slot 5 does not.
        assert!(c.fiber_fits(arena, 4) && !c.fiber_fits(arena, 5));
        // The pools meet: contexts 3..=5 are left above two fiber slots, then none.
        assert_eq!(c.reserve(arena, 2), Some(5));
        assert_eq!(c.reserve(arena, 2), Some(4));
        assert_eq!(c.reserve(arena, 2), Some(3));
        assert_eq!(c.reserve(arena, 2), None);
        // Freeing recycles; the root and out-of-pool contexts are no-ops.
        c.free(6);
        c.free(0);
        c.free(63);
        c.free(usize::MAX);
        assert_eq!(c.reserve(arena, 2), Some(6));
        // A seed adds (a thaw's re-attached set) and ignores bits no vCPU can hold.
        let mut t = d::ShadowContexts::default();
        t.seed(arena, (1 << 7) | (1 << 3) | 1 | (1 << 9));
        assert_eq!(t, {
            let mut want = d::ShadowContexts::default();
            want.seed(arena, (1 << 7) | (1 << 3));
            want
        });
        assert_eq!(t.reserve(arena, 0), Some(6));
        assert!(t.fiber_fits(arena, 1) && !t.fiber_fits(arena, 2));
        // An arena with no regions hands nothing out.
        let mut e = d::ShadowContexts::default();
        assert_eq!(e.reserve(d::ShadowArena::EMPTY, 0), None);
        assert!(!e.fiber_fits(d::ShadowArena::EMPTY, 0));
    }
}

#[cfg(test)]
mod import_tests {
    use super::*;

    // Build a one-function module whose body issues two link-form CallSyms ("write", "exit").
    fn module_with_imports() -> Module {
        let sig_write = FuncType {
            params: vec![ValType::I64, ValType::I64],
            results: vec![ValType::I64],
        };
        let sig_exit = FuncType {
            params: vec![ValType::I32],
            results: vec![],
        };
        let block = Block {
            parent: 0,
            captures: vec![],
            params: vec![ValType::I32], // v0 = a capability handle
            insts: vec![
                Inst::ConstI64(0), // v1 = buf
                Inst::ConstI64(3), // v2 = len
                Inst::CallSym(Box::new(CallSym {
                    // v3 = write(handle=v0, v1, v2)
                    import: 0,
                    sig: 0, // #922: sig_write, interned by add_func_import at type index 0
                    handle: 0,
                    args: vec![1, 2].into(),
                })),
                Inst::ConstI32(0), // v4 = exit code
                Inst::CallSym(Box::new(CallSym {
                    // exit(handle=v0, v4)
                    import: 1,
                    sig: 1, // #922: sig_exit, interned by add_func_import at type index 1
                    handle: 0,
                    args: vec![4].into(),
                })),
            ],
            term: Terminator::Unreachable,
        };
        let mut m = Module {
            data_ptrs: Vec::new(),
            data_funcrefs: Vec::new(),
            data_funcref_slots: Vec::new(),
            tls: Vec::new(),
            types: vec![],
            funcs: vec![Func {
                params: vec![ValType::I32],
                results: vec![],
                blocks: vec![block],
            }],
            memory: None,
            data: vec![],
            imports: vec![],
            exports: vec![],
            data_exports: vec![],
            impl_exports: vec![],
            debug_info: None,
        };
        m.add_func_import("write", sig_write, ImportMode::Required);
        m.add_func_import("exit", sig_exit, ImportMode::Required);
        m
    }

    // The host policy under test: "write" → (Stream=0, op 1), "exit" → (Exit=1, op 0).
    fn policy(name: &str) -> Option<ResolvedCap> {
        match name {
            "write" => Some(ResolvedCap { type_id: 0, op: 1 }),
            "exit" => Some(ResolvedCap { type_id: 1, op: 0 }),
            _ => None,
        }
    }

    #[test]
    fn resolves_callsyms_to_capcalls() {
        let m = module_with_imports();
        let r = resolve_imports_with(&m, |n| policy(n).map(Resolved::Cap)).expect("resolve");
        // Import section is gone; the module is now backend-ready.
        assert!(r.imports.is_empty());
        let insts = &r.funcs[0].blocks[0].insts;
        // No CallSym survives.
        assert!(
            !insts.iter().any(|i| matches!(i, Inst::CallSym(_))),
            "all symbols must be lowered"
        );
        // "write" became call.cap 0 1 on handle v0 with args [1,2].
        match &insts[2] {
            Inst::CapCall(c) => {
                assert_eq!((c.type_id, c.op, c.handle), (0, 1, 0));
                assert_eq!(*c.args, [1, 2]);
                // #922: the resolved call.cap carries an interned type index into `r.types`.
                let TypeEntry::Func(ft) = &r.types[c.sig as usize] else {
                    panic!("call.cap sig must name a func type");
                };
                assert_eq!(ft.results.len(), 1);
            }
            other => panic!("expected CapCall, got {other:?}"),
        }
        // "exit" became call.cap 1 0.
        match &insts[4] {
            Inst::CapCall(c) => {
                assert_eq!((c.type_id, c.op), (1, 0));
                assert_eq!(*c.args, [4]);
            }
            other => panic!("expected CapCall, got {other:?}"),
        }
    }

    #[test]
    fn unresolved_import_fails_closed() {
        let m = module_with_imports();
        // A policy that knows "write" but not "exit" must error, not silently drop it.
        let err = resolve_imports_with(&m, |n| {
            (n == "write").then_some(Resolved::Cap(ResolvedCap { type_id: 0, op: 1 }))
        })
        .expect_err("must fail closed");
        assert_eq!(err, ImportError::Unresolved("exit".into()));
    }

    #[test]
    fn module_without_imports_is_unchanged() {
        let mut m = module_with_imports();
        // Replace the import calls with a plain return so there's nothing to resolve.
        m.imports.clear();
        m.funcs[0].blocks[0].insts.clear();
        m.funcs[0].blocks[0].term = Terminator::Return(vec![]);
        let r = resolve_imports_with(&m, |n| policy(n).map(Resolved::Cap)).expect("resolve");
        assert_eq!(r, m, "a no-import module round-trips identically");
    }
}

#[cfg(test)]
mod link_layout_tests {
    use super::*;

    /// A minimal link unit: one linear-memory window and a single data segment (no funcs/exports),
    /// enough to exercise the linker's data-stacking layout.
    fn data_unit(seg_offset: u64, len: usize, readonly: bool) -> LinkUnit {
        LinkUnit {
            module: Module {
                data_ptrs: Vec::new(),
                data_funcrefs: Vec::new(),
                data_funcref_slots: Vec::new(),
                tls: Vec::new(),
                types: vec![],
                funcs: vec![],
                memory: Some(Memory {
                    size_log2: 16,
                    shadow: None,
                }),
                data: vec![Data {
                    offset: seg_offset,
                    readonly,
                    bytes: vec![0u8; len],
                }],
                imports: vec![],
                exports: vec![],
                data_exports: vec![],
                impl_exports: vec![],
                debug_info: None,
            },
            exports: vec![],
            data_exports: vec![],
        }
    }

    /// The confinement property the linker must preserve when it stacks units: the runtime applies the
    /// read-only-segment protection at **host-page** granularity (it rounds a read-only segment up to
    /// the host page and marks the whole page `PROT_READ`), so **no host page may hold bytes from both
    /// a read-only and a writable segment** — otherwise the writable data's first store faults. A
    /// frontend guarantees this within one unit; the linker must not break it *across* units by packing
    /// one unit's writable head onto the same page as the previous unit's read-only tail. Regression
    /// guard for the emit-object self-host libc, whose writable arena landed on the entry unit's
    /// read-only symbol page under the old 16-byte-tight stacking (task #20).
    /// #1373: the borrowed-unit entry ([`link_with_manifest_ref`]) is the same linker — an embedder
    /// holding one decoded library resident and re-linking programs against it must get exactly the
    /// module the owned entry produces (the browser's live-editing path relies on this equality).
    #[test]
    fn borrowed_units_link_identically_to_owned() {
        let a = data_unit(0, 4096 + 32, true);
        let b = data_unit(32, 64, false);
        let owned = link_with_manifest(&[a.clone(), b.clone()]).expect("owned link");
        let refs = [LinkUnitRef::from(&a), LinkUnitRef::from(&b)];
        let borrowed = link_with_manifest_ref(&refs).expect("borrowed link");
        assert_eq!(owned, borrowed);
        // The inputs are untouched (borrowed, not consumed): linking again is possible.
        assert_eq!(link_with_manifest_ref(&refs).unwrap(), owned);
    }

    #[test]
    fn stacked_units_never_share_a_host_page_between_ro_and_rw() {
        // Unit A ends in read-only data whose tail spills into a second 4 KiB page; unit B begins with
        // writable data at a low in-unit offset. 16-byte-tight, B's store page would coincide with A's
        // read-only page; page-aligned unit bases keep them apart.
        let a = data_unit(0, 4096 + 32, true); // read-only
        let b = data_unit(32, 64, false); // writable, low offset
        let linked = link_with_manifest(&[a, b]).expect("link ro-provider + rw-consumer");

        // No 64 KiB host page (the max host page, [`POWERBOX_STACK_ALIGN`]) mixes ro and rw bytes.
        let page = POWERBOX_STACK_ALIGN;
        let mut ro_pages = alloc::collections::BTreeSet::new();
        let mut rw_pages = alloc::collections::BTreeSet::new();
        for d in &linked.data {
            if d.bytes.is_empty() {
                continue;
            }
            let first = d.offset / page;
            let last = (d.offset + d.bytes.len() as u64 - 1) / page;
            for p in first..=last {
                if d.readonly {
                    ro_pages.insert(p);
                } else {
                    rw_pages.insert(p);
                }
            }
        }
        let shared: Vec<_> = ro_pages.intersection(&rw_pages).collect();
        assert!(
            shared.is_empty(),
            "no host page may mix read-only and writable data; shared pages: {shared:?}"
        );

        // Concretely: unit B was relocated onto its own page-aligned base (the mechanism), so its
        // writable segment keeps its in-unit offset (32) modulo the page and sits above unit A.
        let rw = linked
            .data
            .iter()
            .find(|d| !d.readonly)
            .expect("writable segment present");
        assert_eq!(
            rw.offset % page,
            32,
            "unit base page-aligned; seg keeps in-unit offset 32"
        );
        assert!(
            rw.offset >= page,
            "unit B relocated to a fresh host page above unit A"
        );
    }

    /// A link unit with a `data.top` stack and a data segment — enough to make [`link`] take the
    /// powerbox-window-sizing branch.
    fn data_top_unit(data_len: usize) -> LinkUnit {
        LinkUnit {
            module: Module {
                data_ptrs: Vec::new(),
                data_funcrefs: Vec::new(),
                data_funcref_slots: Vec::new(),
                tls: Vec::new(),
                types: vec![],
                funcs: vec![Func {
                    params: vec![],
                    results: vec![],
                    blocks: vec![Block {
                        parent: 0,
                        captures: vec![],
                        params: vec![],
                        insts: vec![Inst::DataTop], // v0 = data.top (dead; marks has_data_top)
                        term: Terminator::Return(vec![]),
                    }],
                }],
                memory: Some(Memory {
                    size_log2: 16,
                    shadow: None,
                }), // small declared window (64 KiB)
                data: vec![Data {
                    offset: 0,
                    readonly: false,
                    bytes: vec![0u8; data_len],
                }],
                imports: vec![],
                exports: vec![],
                data_exports: vec![],
                impl_exports: vec![],
                debug_info: None,
            },
            exports: vec![],
            data_exports: vec![],
        }
    }

    /// A powerbox program's merged window is the smallest power of two that covers its data and the
    /// data stack above it, whatever window its units declared. It reserves no heap (#2346): the
    /// heap grows past the window's top with `vm_map`, so room for it here is window an exec'd
    /// process zeroes for nothing.
    #[test]
    fn powerbox_window_covers_the_stack_and_no_more() {
        let linked = link(&[data_top_unit(4096)]).expect("link data.top unit");
        let mem = linked.memory.expect("has a window");
        let win = 1u64 << mem.size_log2;
        let cover = powerbox_entry_sp(&linked) + POWERBOX_STACK_RESERVE;
        assert!(
            win >= cover,
            "window {win:#x} must cover the stack's top {cover:#x}"
        );
        assert!(
            win / 2 < cover,
            "window {win:#x} is the smallest that covers the stack's top {cover:#x}"
        );
        // And it grew past the unit's small declared window to do so (the stack is load-bearing).
        assert!(
            mem.size_log2 > 16,
            "window grew past the declared 64 KiB to hold the stack (got 2^{})",
            mem.size_log2
        );
    }
}

#[cfg(test)]
mod load_unit_tests {
    //! [`load_unit`]: a link unit a guest loads into its running window is placed and relocated by the
    //! linker's own per-unit step, and refused when it carries what only a whole-program link can lay
    //! out (#2167).
    use super::*;

    const ROOM: u64 = 0x1_0000;

    /// A link unit with two data segments (`[16, 24)`: a pointer slot, `[40, 48)`: an exported
    /// global `g`) and one function returning the addresses it names: `data.self 40`, its own `g`,
    /// and the guest's `ext + 4`.
    fn unit() -> Module {
        Module {
            memory: Some(Memory {
                size_log2: 17,
                shadow: None,
            }),
            data: vec![
                Data {
                    offset: 16,
                    readonly: false,
                    bytes: vec![0; 8],
                },
                Data {
                    offset: 40,
                    readonly: false,
                    bytes: vec![7, 0, 0, 0, 0, 0, 0, 0],
                },
            ],
            data_ptrs: vec![DataPtr {
                at: 16,
                tls: false,
                target: DataPtrTarget::SelfOff(40),
            }],
            data_exports: vec![DataExport {
                name: "g".into(),
                offset: 40,
                tls: false,
            }],
            funcs: vec![Func {
                params: vec![],
                results: vec![ValType::I64, ValType::I64, ValType::I64],
                blocks: vec![Block {
                    parent: 0,
                    captures: vec![],
                    params: vec![],
                    insts: vec![
                        Inst::DataSelf {
                            offset: 40,
                            tls: false,
                        },
                        Inst::DataSym(Box::new(DataSym {
                            name: b"g".to_vec().into(),
                            addend: 0,
                            tls: false,
                        })),
                        Inst::DataSym(Box::new(DataSym {
                            name: b"ext".to_vec().into(),
                            addend: 4,
                            tls: false,
                        })),
                    ],
                    term: Terminator::Return(vec![0, 1, 2]),
                }],
            }],
            ..Module::default()
        }
    }

    fn table(place: Option<u64>) -> SymbolTable {
        let mut t = SymbolTable {
            place,
            ..SymbolTable::default()
        };
        t.data.insert("ext".into(), 0x5000);
        t
    }

    fn consts(m: &Module) -> Vec<i64> {
        m.funcs[0].blocks[0]
            .insts
            .iter()
            .map(|i| match i {
                Inst::ConstI64(v) => *v,
                other => panic!("a link form survived: {other:?}"),
            })
            .collect()
    }

    #[test]
    fn a_link_unit_is_relocated_to_its_room() {
        let (m, image) = load_unit(&unit(), true, &table(Some(ROOM)), Some(20)).expect("loads");
        let g = (ROOM + 40) as i64;
        assert_eq!(consts(&m), [g, g, 0x5004]);
        assert!(m.data.is_empty() && m.data_ptrs.is_empty() && m.data_exports.is_empty());
        // It runs in the window it joins: its declared 2^17 fits the 2^20 window, which it takes.
        assert_eq!(m.memory.map(|mc| mc.size_log2), Some(20));
        let image = image.expect("the unit has data");
        assert_eq!((image.base, image.span), (ROOM, 48));
        // The segments sit at their window offsets, and the pointer slot holds `&g`.
        let at: Vec<u64> = image.data.iter().map(|d| d.offset).collect();
        assert_eq!(at, [ROOM + 16, ROOM + 40]);
        assert_eq!(image.data[0].bytes, (ROOM + 40).to_le_bytes());
    }

    #[test]
    fn the_units_own_export_wins_over_the_guests_name() {
        let mut t = table(Some(ROOM));
        t.data.insert("g".into(), 0x9000);
        let (m, _) = load_unit(&unit(), true, &t, Some(20)).expect("loads");
        assert_eq!(consts(&m)[1], (ROOM + 40) as i64);
    }

    #[test]
    fn a_unit_without_data_needs_no_room() {
        let mut m = unit();
        m.data.clear();
        m.data_ptrs.clear();
        m.data_exports.clear();
        m.funcs[0].blocks[0].insts.clear();
        m.funcs[0].blocks[0].term = Terminator::Return(vec![]);
        m.funcs[0].results.clear();
        let (_, image) = load_unit(&m, true, &table(None), Some(20)).expect("loads");
        assert_eq!(image, None);
    }

    #[test]
    fn what_a_running_window_cannot_take_is_refused() {
        let t = table(Some(ROOM));
        // No room named for the unit's data.
        assert_eq!(
            load_unit(&unit(), true, &table(None), Some(20)).err(),
            Some(LoadError::Unplaced)
        );
        // A room that wraps the address space.
        let wraps = table(Some(u64::MAX - 8));
        assert_eq!(
            load_unit(&unit(), true, &wraps, Some(20)).err(),
            Some(LoadError::OutOfWindow)
        );
        // A unit declaring more memory than the window.
        assert_eq!(
            load_unit(&unit(), true, &t, Some(16)).err(),
            Some(LoadError::Memory)
        );
        // A runnable module's data offsets are absolute: it may carry none.
        assert_eq!(
            load_unit(&unit(), false, &t, Some(17)).err(),
            Some(LoadError::ModuleData)
        );
        // A data symbol nobody defines.
        let mut no_ext = t.clone();
        no_ext.data.clear();
        assert_eq!(
            load_unit(&unit(), true, &no_ext, Some(20)).err(),
            Some(LoadError::Link(LinkError::Unresolved("ext".into())))
        );
        // Only a whole-program link lays out thread-locals, function indices in data and `data.top`.
        let mut tls = unit();
        tls.tls.push(Data {
            offset: 0,
            readonly: false,
            bytes: vec![1],
        });
        let mut funcref = unit();
        funcref.data_funcrefs.push(DataFuncref {
            at: 16,
            name: "f".into(),
        });
        let mut top = unit();
        top.funcs[0].blocks[0].insts[0] = Inst::DataTop;
        for (m, what) in [
            (tls, "thread-local data"),
            (funcref, "function indices in data"),
            (top, "data.top"),
        ] {
            assert_eq!(
                load_unit(&m, true, &t, Some(20)).err(),
                Some(LoadError::Link(LinkError::NotLoadable(what)))
            );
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
        // `vcpu.tls`/durable-shadow read or write *runtime* state, not guest memory. (The `self.*`
        // reflection ops are now `call.cap CAP_SELF` and take the generic full-clobber `CapCall`
        // effects.)
        let tls = Inst::VcpuTlsGet.effects();
        assert!(tls.side_effect && !tls.reads_mem && !tls.writes_mem && !tls.can_trap);
        assert!(!tls.removable_if_dead());
        let shadow = Inst::DurableShadowBase.effects();
        assert!(shadow.side_effect && !shadow.can_trap);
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
